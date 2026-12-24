#!/usr/bin/env python3
"""Pure-NumPy + ONNXRuntime CPU Live Video Inference for Shipped MeguvizCAC-Omni v4.0.4 Pack-1 ZIP.

Zero PyTorch / zero `onnx` package dependency — unpacks & wire-rehydrates the shipped
`meguviz_omni_av_*.zip` (`<= 15.00 MiB`), extracts exact causal AGC + Log-Mel + 8-d Prosody + V0/V1 frames,
runs sliding 60s windows (`stride=15s`) through ORT CPU, and decodes sponsor cut-points via the exact
shipped `v402_cutpoint_decoder` (3-vote weighted median + Viterbi + calibrated Clopper-Pearson thresholds)!
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meguviz_cac.v402_cutpoint_decoder import (  # noqa: E402
    CutPointDecoderCfg,
    decode_viterbi_events,
    merge_window_consensus,
)

DEFAULT_ZIP = REPO_ROOT / "exports" / "v404_omni_av_champion_arm_b2" / "meguviz_omni_av_av_145_w8_p1b.zip"
V400_LOGMEL_MEAN = -5.5
V400_LOGMEL_STD = 3.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
NF4_LUT = np.array(
    [
        -1.0, -0.6961928, -0.52507305, -0.39491749, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    ],
    dtype=np.float32,
)


# --- 1. Pure-NumPy MGVZ12 Unpacker & Protobuf Wire ONNX Skeleton Rehydrator ---

def unpack_mgvz12_bytes(raw: bytes) -> Dict[str, np.ndarray]:
    assert raw[:6] == b"MGVZ12", f"Bad magic: {raw[:8]!r}"
    hlen = struct.unpack("<I", raw[8:12])[0]
    hdr = json.loads(raw[12 : 12 + hlen].decode("utf-8"))
    base = 12 + hlen
    sd: Dict[str, np.ndarray] = {}
    for e in hdr["tensors"]:
        name = e["name"]
        shape = tuple(e["shape"])
        n = int(np.prod(shape)) if shape else 1
        mode = e["codec"]
        gs = int(e["gs"])
        buf = raw[base + e["offset"] : base + e["offset"] + e["nbytes"]]
        if mode == "fp16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape)
        elif mode == "w8_cout":
            c_out = int(shape[0])
            sc = np.frombuffer(buf[: c_out * 2], dtype=np.float16).astype(np.float32).reshape(c_out, 1)
            q = np.frombuffer(buf[c_out * 2 :], dtype=np.int8).astype(np.float32).reshape(c_out, -1)
            arr = (q * sc).reshape(shape)
        elif mode == "w8":
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[: n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            q = np.frombuffer(buf[n_g * 2 :], dtype=np.int8).astype(np.float32).reshape(n_g, gs)
            arr = (q * sc).reshape(-1)[:n].reshape(shape)
        elif mode == "u4":
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[: n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            pk = np.frombuffer(buf[n_g * 2 :], dtype=np.uint8)
            lo = (pk & 0xF).astype(np.int32) - 7
            hi = ((pk >> 4) & 0xF).astype(np.int32) - 7
            q = np.stack([lo, hi], axis=1).reshape(n_g, gs).astype(np.float32)
            arr = ((q / 7.0) * sc).reshape(-1)[:n].reshape(shape)
        elif mode in ("nf4", "any4"):
            pos = 0
            if mode == "any4":
                lut = np.frombuffer(buf[:32], dtype=np.float16).astype(np.float32)
                pos = 32
            else:
                lut = NF4_LUT
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[pos : pos + n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            pk = np.frombuffer(buf[pos + n_g * 2 :], dtype=np.uint8)
            idx = np.stack([pk & 0xF, (pk >> 4) & 0xF], axis=1).reshape(n_g, gs)
            arr = (lut[idx] * sc).reshape(-1)[:n].reshape(shape)
        else:
            raise ValueError(f"Unsupported codec: {mode}")
        sd[name] = np.ascontiguousarray(arr, dtype=np.float32) if shape else np.array(float(arr.item()), dtype=np.float32)
    return sd


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _encode_varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _iter_pb_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        f_start = pos
        tag, pos = _read_varint(buf, pos)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            val, pos = _read_varint(buf, pos)
            yield fnum, wtype, val, f_start, pos
        elif wtype == 1:
            val = buf[pos : pos + 8]
            pos += 8
            yield fnum, wtype, val, f_start, pos
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            val = buf[pos : pos + ln]
            pos += ln
            yield fnum, wtype, val, f_start, pos
        elif wtype == 5:
            val = buf[pos : pos + 4]
            pos += 4
            yield fnum, wtype, val, f_start, pos
        else:
            raise ValueError(f"Unsupported wire type {wtype}")


def _extract_tensor_name(tp_bytes: bytes) -> str:
    for fnum, wtype, val, _, _ in _iter_pb_fields(tp_bytes):
        if fnum == 8 and wtype == 2:
            return val.decode("utf-8")
    return ""


def _build_tensor_proto_f32(name: str, arr: np.ndarray) -> bytes:
    out = bytearray()
    if arr.ndim > 0:
        dims_b = b"".join(_encode_varint(int(d)) for d in arr.shape)
        out.extend(_encode_varint((1 << 3) | 2))
        out.extend(_encode_varint(len(dims_b)))
        out.extend(dims_b)
    out.extend(_encode_varint((2 << 3) | 0))
    out.extend(_encode_varint(1))
    nb = name.encode("utf-8")
    out.extend(_encode_varint((8 << 3) | 2))
    out.extend(_encode_varint(len(nb)))
    out.extend(nb)
    rb = np.asarray(arr, dtype="<f4").tobytes()
    out.extend(_encode_varint((9 << 3) | 2))
    out.extend(_encode_varint(len(rb)))
    out.extend(rb)
    return bytes(out)


def rehydrate_skel_pure_py(
    skel_bytes: bytes, mgvz_sd: Dict[str, np.ndarray], bind_map: Dict[str, Dict[str, Any]]
) -> Tuple[bytes, int]:
    rehydrated_cnt = 0
    model_out = bytearray()
    for fnum, wtype, val, f_start, f_end in _iter_pb_fields(skel_bytes):
        if fnum == 7 and wtype == 2:
            graph_out = bytearray()
            for gfnum, gwtype, gval, gs, ge in _iter_pb_fields(val):
                if gfnum == 5 and gwtype == 2:
                    tname = _extract_tensor_name(gval)
                    if tname in bind_map:
                        spec = bind_map[tname]
                        arr = mgvz_sd[spec["key"]]
                        if spec.get("transform") == "T":
                            arr = np.ascontiguousarray(arr.T)
                        shp = tuple(spec["shape"])
                        arr = arr.reshape(shp) if shp else np.array(float(arr.item()), dtype=np.float32)
                        tp = _build_tensor_proto_f32(tname, arr)
                        graph_out.extend(_encode_varint((5 << 3) | 2))
                        graph_out.extend(_encode_varint(len(tp)))
                        graph_out.extend(tp)
                        rehydrated_cnt += 1
                        continue
                graph_out.extend(val[gs:ge])
            model_out.extend(_encode_varint((7 << 3) | 2))
            model_out.extend(_encode_varint(len(graph_out)))
            model_out.extend(graph_out)
        else:
            model_out.extend(skel_bytes[f_start:f_end])
    return bytes(model_out), rehydrated_cnt


# --- 2. Exact Pure-NumPy Causal AGC + Log-Mel + 8-d Prosody + Visual Feature Extractors ---

def build_mel_fb(sample_rate: int = 16000, n_fft: int = 400, n_mels: int = 80, fmin: float = 20.0, fmax: float = 7600.0) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    hz2mel = lambda h: 2595.0 * np.log10(1.0 + h / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    hz_pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - fl) / max(1e-6, fc - fl)
        dn = (fr - fft_freqs) / max(1e-6, fr - fc)
        fb[:, m] = np.maximum(0.0, np.minimum(up, dn)).astype(np.float32)
    return fb


MEL_FB = build_mel_fb()
HANN_WIN = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float64) / 400.0)).astype(np.float32)
FREQ_BINS = np.linspace(0.0, 1.0, 201, dtype=np.float32)


def apply_causal_agc_wav_np(
    wav: np.ndarray,
    target_rms: float = 0.125,
    sample_rate: int = 16000,
    block_sec: float = 0.5,
    tau_rms_sec: float = 8.0,
    tau_gain_sec: float = 2.0,
    gate_dbfs: float = -45.0,
    min_gain_db: float = -18.0,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return x.copy()
    ax = np.abs(x)
    x0 = np.where(ax <= 0.90, x, np.sign(x) * (0.90 + 0.10 * np.tanh((ax - 0.90) / 0.10))).astype(np.float32)
    hop = max(160, int(round(block_sec * sample_rate)))
    n_blk = (n + hop - 1) // hop
    target_p = float(target_rms * target_rms)
    gate_p = float(10.0 ** (gate_dbfs / 10.0))
    alpha_p = float(1.0 - math.exp(-block_sec / max(0.1, tau_rms_sec)))
    alpha_g = float(1.0 - math.exp(-block_sec / max(0.1, tau_gain_sec)))
    g_min = float(10.0 ** (min_gain_db / 20.0))
    g_max = float(10.0 ** (max_gain_db / 20.0))
    out = np.empty_like(x0)
    ema_p = target_p
    g_cur = 1.0
    inited = False
    for i in range(n_blk):
        s0 = i * hop
        s1 = min(n, s0 + hop)
        seg = x0[s0:s1]
        p_blk = float(np.mean(seg * seg))
        if p_blk > gate_p:
            if not inited:
                ema_p = p_blk
                g_cur = min(g_max, max(g_min, math.sqrt(target_p / max(ema_p, 1e-8))))
                inited = True
            else:
                ema_p = (1.0 - alpha_p) * ema_p + alpha_p * p_blk
                g_tgt = min(g_max, max(g_min, math.sqrt(target_p / max(ema_p, 1e-8))))
                g_cur = (1.0 - alpha_g) * g_cur + alpha_g * g_tgt
        y = seg * np.float32(g_cur)
        ay = np.abs(y)
        out[s0:s1] = np.where(ay <= 0.95, y, np.sign(y) * (0.95 + 0.05 * np.tanh((ay - 0.95) / 0.05))).astype(np.float32)
    return out


def extract_logmel_prosody5_np(wav: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = apply_causal_agc_wav_np(wav)
    n_fft, hop = 400, 160
    t_exact = max(1, len(x) // hop)
    pad_left = n_fft - hop
    pad_right = max(0, hop - len(x))
    x_pad = np.pad(x, (pad_left, pad_right))
    n_frames = min(t_exact, (len(x_pad) - n_fft) // hop + 1)
    idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = x_pad[idx] * HANN_WIN[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.clip(power @ MEL_FB, 1e-6, None)
    log_mel = ((np.log(mel) - V400_LOGMEL_MEAN) / V400_LOGMEL_STD).astype(np.float32)

    n_half = max(1, n_frames // 50)
    t_use = n_half * 50
    p_use = power[:t_use].reshape(n_half, 50, -1)
    rms = np.log(np.clip(p_use.mean(axis=(-1, -2)), 1e-7, None))
    p_sum = np.clip(p_use.sum(axis=-1), 1e-7, None)
    centroid = ((p_use * FREQ_BINS[None, None, :]).sum(axis=-1) / p_sum).mean(axis=-1)
    geo = np.exp(np.log(np.clip(p_use, 1e-7, None)).mean(axis=-1))
    flatness = (geo / np.clip(p_use.mean(axis=-1), 1e-7, None)).mean(axis=-1)

    n_samp_use = min(len(x), n_half * 8000)
    if n_samp_use >= 8000:
        w_chunks = x[: (n_samp_use // 8000) * 8000].reshape(-1, 8000)
        zc = ((w_chunks[:, 1:] * w_chunks[:, :-1]) < 0).astype(np.float32).mean(axis=-1)
        if len(zc) < n_half:
            zc = np.pad(zc, (0, n_half - len(zc)))
    else:
        zc = np.zeros_like(rms)
    d_rms = np.zeros_like(rms)
    if n_half > 1:
        d_rms[1:] = rms[1:] - rms[:-1]
    pros5 = np.stack([rms, zc, centroid, flatness, d_rms], axis=-1).astype(np.float32)
    return log_mel[None, :, :], pros5[None, :, :]


def merge_pros5_vad3_np(pros5: np.ndarray, vad_probs: np.ndarray) -> np.ndarray:
    n_half = pros5.shape[1]
    l_in = vad_probs.shape[1]
    vad_2hz = np.zeros((1, n_half, 3), dtype=np.float32)
    for i in range(n_half):
        s = int(math.floor(i * l_in / n_half))
        e = max(s + 1, int(math.ceil((i + 1) * l_in / n_half)))
        vad_2hz[0, i] = vad_probs[0, s:e].mean(axis=0)
    return np.concatenate([pros5, vad_2hz], axis=-1).astype(np.float32)


def build_2d_coord_grid_np(h: int, w: int) -> np.ndarray:
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([gx, gy], axis=-1).reshape(1, h * w, 2)


def extract_media_ffmpeg(video_path: pathlib.Path, fps_vis: float = 0.40, out_h: int = 90, out_w: int = 160) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_aud = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    wav = np.frombuffer(r_aud.stdout, dtype=np.float32).copy()
    r_vid = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", f"fps={fps_vis},scale={out_w}:{out_h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    )
    frame_bytes = out_w * out_h * 3
    n_f = len(r_vid.stdout) // frame_bytes
    rgb = np.frombuffer(r_vid.stdout[: n_f * frame_bytes], dtype=np.uint8).reshape(n_f, out_h, out_w, 3)
    imgs = (rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255.0 - IMAGENET_MEAN[None]) / IMAGENET_STD[None]
    ts = np.arange(n_f, dtype=np.float32) / float(fps_vis)
    return wav, imgs.astype(np.float32), ts


def run_window(
    s_vis: ort.InferenceSession,
    s_aud: ort.InferenceSession,
    s_ft: ort.InferenceSession,
    wav_full: np.ndarray,
    vis_imgs_all: np.ndarray,
    vis_ts_all: np.ndarray,
    win_start: float,
    win_sec: int,
    res_tier: int,
    mode: str = "av",
    live_causal: bool = False,
) -> Dict[str, Any]:
    sr = 16000
    st_s = int(round(win_start * sr))
    ed_s = min(len(wav_full), st_s + win_sec * sr)
    wav_seg = wav_full[st_s:ed_s]
    raw_len = len(wav_seg)
    target_samp = win_sec * sr
    valid_mel = min(win_sec * 100, max(8, raw_len // 160))
    if raw_len < target_samp:
        wav_seg = np.pad(wav_seg, (0, target_samp - raw_len))
    else:
        wav_seg = wav_seg[:target_samp]

    mel, pros5 = extract_logmel_prosody5_np(wav_seg)
    mel_mask = np.zeros((1, win_sec * 100), dtype=np.float32)
    mel_mask[:, :valid_mel] = 1.0
    t_12 = int(math.ceil((win_sec * 100) / 8.0))
    aud_pos = (np.arange(t_12, dtype=np.int64) * 4)[None, :]

    qa, qm, vad_p = s_aud.run(None, {"mel": mel, "mel_mask": mel_mask, "aud_pos_ids": aud_pos})
    pros8 = merge_pros5_vad3_np(pros5, vad_p)
    n_pros = win_sec * 2
    valid_pros = min(n_pros, max(1, int(math.ceil(valid_mel / 50.0))))
    pros_mask = np.zeros((1, n_pros), dtype=np.float32)
    pros_mask[:, :valid_pros] = 1.0
    pros_pos = ((np.arange(n_pros, dtype=np.int64) + 1) * 25)[None, :]

    max_f = 24
    fh, fw = (5, 8) if res_tier == 1 else (3, 5)
    cands = [i for i, t in enumerate(vis_ts_all) if win_start <= float(t) <= win_start + win_sec]
    if not cands:
        before = [i for i, t in enumerate(vis_ts_all) if float(t) <= win_start + win_sec]
        if before:
            cands = [before[-1]]
    if len(cands) > max_f:
        pick = np.linspace(0, len(cands) - 1, max_f).round().astype(int)
        cands = [cands[j] for j in pick]

    _, _, H, W = vis_imgs_all.shape
    v_imgs = np.zeros((max_f, 3, H, W), dtype=np.float32)
    v_mask = np.zeros((max_f,), dtype=np.float32)
    v_pos = np.zeros((max_f,), dtype=np.int64)
    for slot, fi in enumerate(cands):
        v_imgs[slot] = vis_imgs_all[fi]
        v_mask[slot] = 1.0
        v_pos[slot] = int(round(max(0.0, float(vis_ts_all[fi]) - win_start) * 50.0))

    v_crd = np.broadcast_to(build_2d_coord_grid_np(fh, fw), (max_f, fh * fw, 2)).copy()
    v_tier = np.full((max_f,), res_tier, dtype=np.int64)
    q4 = s_vis.run(None, {"images": v_imgs, "coords_2d": v_crd, "res_tier_id": v_tier, "vis_mask": v_mask})[0]
    vis_tok = q4.reshape(1, max_f * 4, 256)
    vis_tok_mask = np.repeat(v_mask, 4)[None, :]
    vis_tok_pos = np.repeat(v_pos, 4)[None, :]

    t_q = qa.shape[1]
    q_pos = (np.arange(t_q, dtype=np.int64) * 8)[None, :]

    if mode == "a_only":
        vis_tok = np.zeros_like(vis_tok)
        vis_tok_mask = np.zeros_like(vis_tok_mask)
    elif mode == "v_only":
        qa = np.zeros_like(qa)
        pros8 = np.zeros_like(pros8)
        pros_mask = np.zeros_like(pros_mask)

    la_ticks = np.array([0 if live_causal else 600], dtype=np.int64)
    la_sec = np.array([0 if live_causal else 60], dtype=np.int64)
    lp, lc, ls, le, dte, m1 = s_ft.run(
        None,
        {
            "q_aud": qa, "q_aud_mask": qm, "q_aud_pos": q_pos,
            "vis_tok": vis_tok, "vis_mask": vis_tok_mask, "vis_pos": vis_tok_pos,
            "pros_feat": pros8, "pros_mask": pros_mask, "pros_pos": pros_pos,
            "lookahead_ticks": la_ticks, "temporal_lookahead_sec": la_sec,
        },
    )
    return {"ws": win_start, "lp": lp[0], "lc": lc[0], "ls": ls[0], "le": le[0], "dt_e": dte[0], "m1": m1[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU ONNX v4.0.4 Live Video Sponsor Detector")
    ap.add_argument("--zip-path", type=pathlib.Path, default=DEFAULT_ZIP)
    ap.add_argument("--video-path", type=pathlib.Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--zoom-start", type=int, default=105)
    ap.add_argument("--zoom-end", type=int, default=205)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with zipfile.ZipFile(args.zip_path, "r") as zf:
        mf = json.loads(zf.read("manifest_av.json"))
        bmaps = json.loads(zf.read("av_skel_bind_map.json"))
        mgvz_sd = unpack_mgvz12_bytes(zf.read("bundle_v12_omni_av.mgvz"))
        vis_b, nv = rehydrate_skel_pure_py(zf.read("v400_vision_fp32.skel.onnx"), mgvz_sd, bmaps["v400_vision_fp32.skel.onnx"])
        aud_b, na = rehydrate_skel_pure_py(zf.read("v400_audio_fp32.skel.onnx"), mgvz_sd, bmaps["v400_audio_fp32.skel.onnx"])
        ft_b, nf = rehydrate_skel_pure_py(zf.read("v400_fusion_temporal_fp32.skel.onnx"), mgvz_sd, bmaps["v400_fusion_temporal_fp32.skel.onnx"])

    exp_n = int(mf["binding_verify"]["mgvz_total"])
    assert nv + na + nf == exp_n, f"Rehydrated {nv}+{na}+{nf} != {exp_n}"

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    s_vis = ort.InferenceSession(vis_b, sess_options=so, providers=["CPUExecutionProvider"])
    s_aud = ort.InferenceSession(aud_b, sess_options=so, providers=["CPUExecutionProvider"])
    s_ft = ort.InferenceSession(ft_b, sess_options=so, providers=["CPUExecutionProvider"])
    t_load = time.perf_counter() - t0

    vod_cal = mf["event_calibration"]
    live_cal = mf["live_event_calibration"]
    vod_cfg = CutPointDecoderCfg(**vod_cal["best_cfg"])
    live_cfg = CutPointDecoderCfg(**live_cal["best_cfg"])
    thr_vod_5ucb = float(vod_cal["thr_5fpr_ucb"])
    thr_vod_2p5 = float(vod_cal["thr_2p5fpr_ucb"])
    thr_live_5ucb = float(live_cal["thr_5fpr_ucb"])

    print(
        f"Loaded {args.zip_path.name} ({args.zip_path.stat().st_size/(1024*1024):.4f} MiB) | "
        f"rehydrated {nv}+{na}+{nf}={exp_n} tensors in {t_load:.2f}s (threads={args.threads})"
    )
    print(f"Calibrated EVT thresholds: VOD_5ucb={thr_vod_5ucb:.4f}, VOD_2p5ucb={thr_vod_2p5:.4f}, Live_5ucb={thr_live_5ucb:.4f}")

    fmt = lambda s: f"{int(s)//60}:{int(s)%60:02d}"
    for tag, res_tier, h, w, mode, live_causal, dec_cfg, thr_use in (
        ("VOD V1 (256x144, Preload Bidir)", 1, 144, 256, "av", False, vod_cfg, thr_vod_5ucb),
        ("VOD V0 (160x90,  Preload Bidir)", 0, 90, 160, "av", False, vod_cfg, thr_vod_5ucb),
        ("Live (0,0) Causal (160x90)",      0, 90, 160, "av", True, live_cfg, thr_live_5ucb),
        ("Audio-Only (Preload Bidir)",      0, 90, 160, "a_only", False, vod_cfg, thr_vod_5ucb),
    ):
        wav, vis_imgs, vis_ts = extract_media_ffmpeg(args.video_path, fps_vis=0.40, out_h=h, out_w=w)
        dur = len(wav) / 16000.0
        n_sec = int(math.ceil(dur))
        starts = list(range(0, max(1, n_sec - 45), 15))
        if not starts or starts[-1] + 60 < n_sec:
            starts.append(max(0, n_sec - 60))

        t_inf0 = time.perf_counter()
        wins = []
        for idx_w, ws in enumerate(starts):
            w_out = run_window(s_vis, s_aud, s_ft, wav, vis_imgs, vis_ts, float(ws), 60, res_tier, mode=mode, live_causal=live_causal)
            w_out["is_eof"] = (idx_w == len(starts) - 1) or (ws + 60 >= n_sec)
            wins.append(w_out)
        t_inf = time.perf_counter() - t_inf0

        tl = merge_window_consensus(wins, n_sec, dec_cfg)
        evts = decode_viterbi_events(tl["lp"], tl["lc"], tl["ls"], tl["le"], tl["dt_e"], tl["valid"], dec_cfg)
        fired = [e for e in evts if float(e["s_seg"]) >= thr_use]
        fired_2p5 = [e for e in evts if float(e["s_seg"]) >= (thr_vod_2p5 if not live_causal else float(live_cal["thr_2p5fpr_ucb"]))]
        pk_s = int(np.argmax(tl["lp"]))
        print(f"\n=== [{tag}] {len(starts)} wins | {dur:.1f}s video | ORT CPU={t_inf*1000:.0f}ms ({t_inf*1000/len(starts):.1f}ms/win) ===")
        print(f"  Global promo peak: t={pk_s}s ({fmt(pk_s)}) lp={tl['lp'][pk_s]:+.2f} lc={tl['lc'][pk_s]:+.2f}")
        print(f"  Events @ 5% UCB ({thr_use:.3f}):")
        if not fired:
            print("    (none)")
        for e in fired:
            st_s, ed_s = float(e["start_s"]), float(e["end_s"])
            print(
                f"    [{fmt(st_s)} -> {fmt(ed_s)}] ({st_s:.2f}s -> {ed_s:.2f}s, dur={ed_s-st_s:.1f}s) | "
                f"s_seg={e['s_seg']:.3f} | s_core={e['s_seg_core']:.2f} | peak_p={e['peak_promo']:+.2f} | pass_2p5ucb={e in fired_2p5}"
            )

        if res_tier == 1 and mode == "av":
            print("\n  [5s Timeline Overview (VOD V1 max promo_logit)]:")
            row = []
            for b in range(0, n_sec, 5):
                mx = float(tl["lp"][b : min(n_sec, b + 5)].max())
                mark = "**" if mx > thr_use else ("+" if mx > 0.0 else " ")
                row.append(f"{fmt(b)}:{mx:+5.1f}{mark}")
            for i in range(0, len(row), 6):
                print("   ", " | ".join(row[i : i + 6]))
            print(f"\n  [1s Cut-Point Zoom ({fmt(args.zoom_start)} - {fmt(args.zoom_end)})]:")
            for sec in range(max(0, args.zoom_start), min(n_sec, args.zoom_end + 1)):
                flag = "<<< SPONSOR" if tl["lp"][sec] > 0.0 else ""
                print(
                    f"    t={sec:3d}s ({fmt(sec)}): promo={tl['lp'][sec]:+6.2f} | core={tl['lc'][sec]:+6.2f} | "
                    f"start={tl['ls'][sec]:+5.2f} | end={tl['le'][sec]:+5.2f} {flag}"
                )


if __name__ == "__main__":
    main()
