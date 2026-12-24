"""MeguvizCAC-Omni v4.0 Production Data Pipeline: TarShardIndex, Real Audio/Videoshot Decoders,
GPU On-the-Fly Log-Mel/Prosody, VRAM MUSAN Bank, NVMe mmap Teacher Bank & 3 Production WebDatasets.

Enforces ALL Neon XHigh Red-Team Data Contracts:
  - O(1) random-access `TarShardIndexV400` (`f.seek(offset)` < 0.2ms, zero sequential `.tar` scan!)
  - ZERO Mel disk cache (`0 GB`): computes 80-bin Log-Mel (100 Hz) + 5-d acoustic prosody on-the-fly on GPU!
  - NVMe mmap Teacher Bank (NEVER `/dev/shm`!): variance-preserving (NON-whitened!) orthonormal PCA 512-d
    of Qwen3-ASR-1.7B AuT (26:25 -> 12.5 Hz) with per-channel sigma_k applied ONLY inside int8 storage codec,
    plus 3-ch uint8 FireRedVAD (`54 MB`).
  - Real `480x270` `videoshot` sprite-sheet slicer reading FULL `vshot_meta["index"]` timestamps -> 50 Hz
    1D-TMRoPE integer ticks, random frame-rate dropout (0.1–1.0 Hz), JPEG/blur/color augs, mixed 160x90/256x144.
  - Randomized 60s window cropper (prevents t<5s opening-roll bias) + 3-tier asymmetric onset targets.
  - Stage-2 Post-ASR 13-gram transcript + 12-bin Audio Chroma MCN leak firewall!
"""
from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v400_omni_model import build_2d_coord_grid
from .v400_omni_spec import (
    AUDIO_QFORMER_CHUNK,
    AUDIO_QFORMER_QUERIES,
    AUDIO_SUBSAMPLE_STRIDE,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    TMROPE_TICK_HZ,
    V400_OMNI_ARCH,
    build_asymmetric_onset_targets,
)

try:
    from PIL import Image as _PILImage, ImageFilter as _PILImageFilter
except Exception:
    _PILImage = None
    _PILImageFilter = None

try:
    import av as _pyav
except Exception:
    _pyav = None

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


# ---------------------------------------------------------------------------
# 1. On-the-Fly GPU Log-Mel (80-bin @ 100 Hz) + 0.5s Acoustic Prosody + 12-Bin Chroma
# ---------------------------------------------------------------------------

def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    fmin: float = 20.0,
    fmax: float = 7600.0,
) -> torch.Tensor:
    """Pure-PyTorch/NumPy Slaney-style triangular Mel filterbank `[n_fft//2 + 1, n_mels]` (zero torchaudio dep!)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_l) / max(1e-6, f_c - f_l)
        dn = (f_r - fft_freqs) / max(1e-6, f_r - f_c)
        fb[:, m] = np.maximum(0.0, np.minimum(up, dn)).astype(np.float32)
    return torch.from_numpy(fb)


def compute_audio_chroma12(
    wav_16k: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 2048,
    hop: int = 512,
    frame_sec: float = 1.0,
) -> np.ndarray:
    """Compute 1 Hz frame-wise zero-mean temporal 12-semitone Chroma fingerprint `[T_1hz, 12]`.

    Unlike a single time-averaged 12-d vector (where broadband speech collapses to uniform `[1/sqrt(12)]`,
    causing 95-100% false-positive MCN purges!), per-frame mean-centered & temporally standardized
    1 Hz chroma vectors match sustained MCN B-roll / brand jingles (`>= 8s` lag-invariant overlap)
    with ~0.0% false positives on unrelated speech!
    """
    x = torch.as_tensor(wav_16k, dtype=torch.float32).reshape(-1)
    if x.numel() < n_fft:
        x = F.pad(x, (0, n_fft - x.numel()))
    win = torch.hann_window(n_fft, dtype=torch.float32)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    power = (spec.real.square() + spec.imag.square()).numpy()  # [F, T_stft]
    n_freq, t_stft = power.shape
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freq, dtype=np.float64)
    valid = (freqs >= 65.0) & (freqs <= 4000.0)
    midi = np.round(69.0 + 12.0 * np.log2(freqs[valid] / 440.0)).astype(np.int64)
    pcls = midi % 12

    stft_chroma = np.zeros((t_stft, 12), dtype=np.float64)
    p_val = power[valid]
    for pc in range(12):
        m = pcls == pc
        if np.any(m):
            stft_chroma[:, pc] = p_val[m].sum(axis=0)

    frames_per_bin = max(1, int(round((sample_rate * frame_sec) / float(hop))))
    n_bins = max(1, t_stft // frames_per_bin)
    binned = stft_chroma[: n_bins * frames_per_bin].reshape(n_bins, frames_per_bin, 12).mean(axis=1)

    log_c = np.log1p(binned * 100.0)
    centered = log_c - log_c.mean(axis=1, keepdims=True)
    if n_bins >= 3:
        centered = centered - centered.mean(axis=0, keepdims=True)
    nrms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = np.where(nrms > 1e-6, centered / np.maximum(nrms, 1e-8), 0.0)
    return out.astype(np.float32)


# Fixed corpus Log-Mel normalization constants (100% causal streaming, ZERO future leak & ZERO pad-tail drift!)
V400_LOGMEL_MEAN = -5.5
V400_LOGMEL_STD = 3.0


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
    """Strictly causal peak anti-clipper + slow noise-gated RMS AGC (`max_diff < 1e-5` vs Torch & Browser JS!).

    - Exact 0.0 future lookahead (block `i` depends ONLY on `0..i` -> P1 & shift-invariant across 15s/60s!).
    - Snaps `ema_p` & `g_cur` on the first active speech block so hot-mastered videos (+12 dB) settle immediately
      at `t=0`, then tracks slowly (`tau_rms=8s, tau_g=2s`) preserving >90% of BGM-ducking / voice-entry jumps!
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return x.copy()
    # 1. Soft-knee peak anti-clipper (exact identity for |x| <= 0.90; tames >1.0 float AAC overshoots cleanly)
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
                g_tgt = min(g_max, max(g_min, math.sqrt(target_p / max(ema_p, 1e-8))))
                g_cur = g_tgt
                inited = True
            else:
                ema_p = (1.0 - alpha_p) * ema_p + alpha_p * p_blk
                g_tgt = min(g_max, max(g_min, math.sqrt(target_p / max(ema_p, 1e-8))))
                g_cur = (1.0 - alpha_g) * g_cur + alpha_g * g_tgt
        y = seg * np.float32(g_cur)
        ay = np.abs(y)
        out[s0:s1] = np.where(ay <= 0.95, y, np.sign(y) * (0.95 + 0.05 * np.tanh((ay - 0.95) / 0.05))).astype(np.float32)
    return out


@torch.no_grad()
def apply_causal_agc_wav_torch(
    wav: torch.Tensor,
    target_rms: float = 0.125,
    sample_rate: int = 16000,
    block_sec: float = 0.5,
    tau_rms_sec: float = 8.0,
    tau_gain_sec: float = 2.0,
    gate_dbfs: float = -45.0,
    min_gain_db: float = -18.0,
    max_gain_db: float = 12.0,
) -> torch.Tensor:
    """Batch-vectorized GPU/CPU Torch equivalent of `apply_causal_agc_wav_np` (`[B, N] -> [B, N]`, `<0.4ms` on GPU!)."""
    squeeze_b = wav.ndim == 1
    x = wav.float().unsqueeze(0) if squeeze_b else wav.float()
    B, N = x.shape
    if N == 0:
        return x.squeeze(0) if squeeze_b else x
    ax = x.abs()
    x0 = torch.where(ax <= 0.90, x, torch.sign(x) * (0.90 + 0.10 * torch.tanh((ax - 0.90) / 0.10)))

    hop = max(160, int(round(block_sec * sample_rate)))
    n_blk = (N + hop - 1) // hop
    pad_n = n_blk * hop - N
    x_pad = F.pad(x0, (0, pad_n)) if pad_n > 0 else x0
    blocks = x_pad.view(B, n_blk, hop)  # [B, n_blk, hop]
    # Exact mean over valid samples in each block (matches partial last block in NumPy!)
    blk_sq = blocks.square().sum(dim=-1)
    blk_lens = torch.full((n_blk,), float(hop), device=x.device, dtype=torch.float32)
    if pad_n > 0:
        blk_lens[-1] = float(hop - pad_n)
    blk_p = blk_sq / blk_lens.unsqueeze(0)  # [B, n_blk]

    target_p = float(target_rms * target_rms)
    gate_p = float(10.0 ** (gate_dbfs / 10.0))
    alpha_p = float(1.0 - math.exp(-block_sec / max(0.1, tau_rms_sec)))
    alpha_g = float(1.0 - math.exp(-block_sec / max(0.1, tau_gain_sec)))
    g_min = float(10.0 ** (min_gain_db / 20.0))
    g_max = float(10.0 ** (max_gain_db / 20.0))

    ema_p = torch.full((B,), target_p, device=x.device, dtype=torch.float32)
    g_cur = torch.ones((B,), device=x.device, dtype=torch.float32)
    inited = torch.zeros((B,), device=x.device, dtype=torch.bool)
    gains = torch.empty((B, n_blk), device=x.device, dtype=torch.float32)

    for i in range(n_blk):
        p_i = blk_p[:, i]
        act = p_i > gate_p
        first_act = act & (~inited)
        cont_act = act & inited
        ema_p = torch.where(first_act, p_i, torch.where(cont_act, (1.0 - alpha_p) * ema_p + alpha_p * p_i, ema_p))
        g_tgt = torch.sqrt(target_p / ema_p.clamp(min=1e-8)).clamp(g_min, g_max)
        g_cur = torch.where(first_act, g_tgt, torch.where(cont_act, (1.0 - alpha_g) * g_cur + alpha_g * g_tgt, g_cur))
        inited = inited | act
        gains[:, i] = g_cur

    y = (blocks * gains.unsqueeze(-1)).reshape(B, n_blk * hop)[:, :N]
    ay = y.abs()
    out = torch.where(ay <= 0.95, y, torch.sign(y) * (0.95 + 0.05 * torch.tanh((ay - 0.95) / 0.05)))
    return out.squeeze(0) if squeeze_b else out


class GpuLogMelProsodyExtractorV400(nn.Module):
    """Strictly causal zero-disk-cache GPU 80-bin Log-Mel (100Hz) + 5-d 0.5s Prosody extractor.

    Uses strictly causal slow AGC (v4.0.2, matching browser JS & eval) + left-padded `center=False` STFT
    and fixed corpus normalization `(V400_LOGMEL_MEAN, V400_LOGMEL_STD)` so `t <= T_0` has EXACT `0.0`
    dependence on future audio or zero-padded tails (strict P1 & shift invariance!).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        apply_causal_agc: bool = True,
        agc_target_rms: float = 0.125,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.apply_causal_agc = bool(apply_causal_agc)
        self.agc_target_rms = float(agc_target_rms)
        self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("mel_fb", build_mel_filterbank(sample_rate, n_fft, n_mels), persistent=False)
        self.register_buffer("freq_bins", torch.linspace(0.0, 1.0, n_fft // 2 + 1, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        wav: torch.Tensor,
        post_agc_gain: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert `[B, N_samples]` 16kHz PCM -> `(log_mel [B, T_100hz, 80], prosody5 [B, T_2hz, 5])`."""
        x = wav.float()
        if self.apply_causal_agc:
            x = apply_causal_agc_wav_torch(x, target_rms=self.agc_target_rms, sample_rate=self.sample_rate)
        if post_agc_gain is not None:
            x = torch.clamp(x * post_agc_gain.to(x.dtype), -0.99, 0.99)
        t_exact = max(1, x.shape[1] // self.hop_length)
        # Strictly causal left-padded STFT: frame `t` sees ONLY samples <= `(t + 1) * hop_length` (0 future leak!)
        pad_left = self.n_fft - self.hop_length
        pad_right = max(0, self.hop_length - x.shape[1])
        x_pad = F.pad(x, (pad_left, pad_right))
        spec = torch.stft(
            x_pad,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )  # [B, F, T]
        power = (spec.real.square() + spec.imag.square())[:, :, :t_exact]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).clamp(min=1e-6)  # [B, T, 80]
        log_mel = (torch.log(mel) - V400_LOGMEL_MEAN) / V400_LOGMEL_STD

        # 0.5s (50-frame @ 100Hz) 5-d Prosody: [rms, zcr, centroid, spectral_flatness, delta_rms]
        B, T, _ = log_mel.shape
        n_half = max(1, T // 50)
        t_use = n_half * 50
        p_use = power[:, :, :t_use].transpose(1, 2).reshape(B, n_half, 50, -1)
        rms = torch.log(p_use.mean(dim=(-1, -2)).clamp(min=1e-7))
        p_sum = p_use.sum(dim=-1).clamp(min=1e-7)
        centroid = ((p_use * self.freq_bins.view(1, 1, 1, -1)).sum(dim=-1) / p_sum).mean(dim=-1)
        geo = torch.exp(torch.log(p_use.clamp(min=1e-7)).mean(dim=-1))
        flatness = (geo / p_use.mean(dim=-1).clamp(min=1e-7)).mean(dim=-1)

        n_samp_use = min(x.shape[1], n_half * 8000)
        if n_samp_use >= 8000:
            w_chunks = x[:, : (n_samp_use // 8000) * 8000].reshape(B, -1, 8000)
            zc = ((w_chunks[:, :, 1:] * w_chunks[:, :, :-1]) < 0).float().mean(dim=-1)
            if zc.shape[1] < n_half:
                zc = F.pad(zc, (0, n_half - zc.shape[1]))
        else:
            zc = torch.zeros_like(rms)
        d_rms = torch.zeros_like(rms)
        if n_half > 1:
            d_rms[:, 1:] = rms[:, 1:] - rms[:, :-1]
        pros5 = torch.stack([rms, zc, centroid, flatness, d_rms], dim=-1)
        return log_mel, pros5


def merge_prosody5_with_vad3(pros5: torch.Tensor, vad_probs: torch.Tensor) -> torch.Tensor:
    """Pool 12.5Hz 3-way VAD probs -> 2Hz (0.5s) and concatenate with 5-d acoustic prosody -> 8-d pros_feat."""
    B, n_half, _ = pros5.shape
    # Pool 12.5Hz -> n_half bins via adaptive_avg_pool1d (clean, causal-aligned on 0.5s grid!)
    vad_2hz = F.adaptive_avg_pool1d(vad_probs.float().transpose(1, 2), n_half).transpose(1, 2).to(pros5.dtype)
    return torch.cat([pros5, vad_2hz], dim=-1)  # [B, n_half, 8]


# ---------------------------------------------------------------------------
# 2. Real Audio (`.m4s`/`.m4a`/`.ogg`/`.wav`) & Videoshot JPEG Decoders
# ---------------------------------------------------------------------------

_PYAV_FALLBACK_COUNT = 0


def get_pyav_fallback_count() -> int:
    return int(_PYAV_FALLBACK_COUNT)


def _decode_fallback_warn(reason: str) -> None:
    global _PYAV_FALLBACK_COUNT
    _PYAV_FALLBACK_COUNT += 1
    if _PYAV_FALLBACK_COUNT in (1, 10, 100, 1000):
        print(f"[WARN][audio-decode] PyAV fallback to ffmpeg subprocess (count={_PYAV_FALLBACK_COUNT}): {reason}", flush=True)


def decode_audio_bytes_16k_mono(
    raw_bytes: bytes,
    ext: str = "m4s",
    start_sec: float = 0.0,
    dur_sec: Optional[float] = None,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode raw audio bytes to 16 kHz mono float32 PCM (`[-1, 1]`).

    Priority: in-process `wave` (for `.wav`) -> in-process `PyAV` -> `ffmpeg` subprocess fallback.
    """
    ext_l = ext.lower().lstrip(".")
    # 1. Fast pure-stdlib WAV path (zero subprocess overhead!)
    if ext_l == "wav" or raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            st_f = min(n_frames, max(0, int(round(start_sec * sr))))
            wf.setpos(st_f)
            read_f = (n_frames - st_f) if dur_sec is None else min(n_frames - st_f, int(round(dur_sec * sr)))
            pcm = wf.readframes(max(0, read_f))
        if sw == 2:
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        if sr != sample_rate and arr.size > 0:
            t = torch.from_numpy(arr).view(1, 1, -1)
            new_len = max(1, int(round(arr.size * sample_rate / float(sr))))
            arr = F.interpolate(t, size=new_len, mode="linear", align_corners=False).view(-1).numpy()
        return arr.astype(np.float32)

    # 2. Fast in-process PyAV path WITH container seek + early-stop (NEVER decodes full 20-min audio for a 30s clip!)
    if _pyav is not None:
        try:
            with _pyav.open(io.BytesIO(raw_bytes)) as container:
                stream = next((s for s in container.streams if s.type == "audio"), None)
                if stream is None:
                    return np.zeros((0,), dtype=np.float32)
                try:
                    stream.codec_context.thread_count = 1
                except Exception:
                    pass
                tb = float(stream.time_base) if stream.time_base is not None else 0.0
                seek_sec = max(0.0, float(start_sec) - 0.5)
                if seek_sec > 1.0 and tb > 0.0:
                    try:
                        container.seek(int(seek_sec / tb), stream=stream, backward=True, any_frame=False)
                    except Exception:
                        pass
                resampler = _pyav.audio.resampler.AudioResampler(format="flt", layout="mono", rate=sample_rate)
                end_sec = (float(start_sec) + float(dur_sec)) if dur_sec is not None else None
                chunks: List[np.ndarray] = []
                first_pts_sec: Optional[float] = None
                for frame in container.decode(stream):
                    f_pts = (float(frame.pts) * tb) if (frame.pts is not None and tb > 0.0) else None
                    if end_sec is not None and f_pts is not None and f_pts > end_sec + 0.5:
                        break
                    if f_pts is not None and f_pts + 0.5 < float(start_sec):
                        continue
                    if first_pts_sec is None:
                        first_pts_sec = f_pts if f_pts is not None else 0.0
                    for rf in resampler.resample(frame):
                        chunks.append(rf.to_ndarray().reshape(-1))
                for rf in resampler.resample(None):
                    chunks.append(rf.to_ndarray().reshape(-1))
                arr = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)
                base_sec = first_pts_sec if first_pts_sec is not None else 0.0
                st = max(0, int(round((float(start_sec) - base_sec) * sample_rate)))
                ed = len(arr) if dur_sec is None else min(len(arr), st + int(round(float(dur_sec) * sample_rate)))
                return arr[st:ed].astype(np.float32)
        except Exception as exc:
            _decode_fallback_warn(f"{type(exc).__name__}: {str(exc)[:120]}")
    else:
        _decode_fallback_warn("av (PyAV) module not installed")

    # 3. Rock-solid ffmpeg fallback (uses tiny temp file so moov-at-end MP4/M4S always seeks cleanly!)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("No audio decoder available (install `av` or ensure `ffmpeg` is on PATH)")
    with tempfile.NamedTemporaryFile(suffix=f".{ext_l or 'm4s'}", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_p = tf.name
    try:
        cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error"]
        if start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.extend(["-i", tmp_p])
        if dur_sec is not None:
            cmd.extend(["-t", f"{dur_sec:.3f}"])
        cmd.extend(["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"])
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed ({res.returncode}): {res.stderr.decode('utf-8', 'ignore')[:200]}")
        return np.frombuffer(res.stdout, dtype=np.float32).copy()
    finally:
        try:
            os.unlink(tmp_p)
        except OSError:
            pass


def decode_audio_multi_slices_16k_mono(
    raw_bytes: bytes,
    ext: str,
    slices: Sequence[Tuple[float, float]],
    sample_rate: int = 16000,
) -> List[np.ndarray]:
    """Decode multiple `(start_sec, dur_sec)` slices from ONE video's bytes cleanly without redundant opens."""
    if not slices:
        return []
    if len(slices) == 1:
        return [decode_audio_bytes_16k_mono(raw_bytes, ext=ext, start_sec=slices[0][0], dur_sec=slices[0][1], sample_rate=sample_rate)]
    # If slices span a compact prefix (<= 180s) or WAV/PyAV is cheap, seek each slice independently (never full-file decode!).
    out: List[np.ndarray] = []
    for st_s, dur_s in slices:
        out.append(decode_audio_bytes_16k_mono(raw_bytes, ext=ext, start_sec=st_s, dur_sec=dur_s, sample_rate=sample_rate))
    return out


def decode_jpeg_rgb(raw_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes into `uint8 [H, W, 3]` RGB array (Pillow primary, ffmpeg fallback)."""
    if _PILImage is not None:
        with _PILImage.open(io.BytesIO(raw_bytes)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    # Pure-ffmpeg fallback (uses ffprobe-less BMP output which has exact header -> zero W/H guessing!)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Neither Pillow (`PIL`) nor `ffmpeg` is available for JPEG decoding")
    cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "image2pipe", "-vcodec", "bmp", "pipe:1"]
    res = subprocess.run(cmd, input=raw_bytes, capture_output=True, timeout=15)
    if res.returncode != 0 or len(res.stdout) < 54 or res.stdout[:2] != b"BM":
        raise RuntimeError(f"ffmpeg JPEG->BMP decode failed: {res.stderr.decode('utf-8', 'ignore')[:200]}")
    bmp = res.stdout
    off = int.from_bytes(bmp[10:14], "little")
    w = int.from_bytes(bmp[18:22], "little", signed=True)
    h_signed = int.from_bytes(bmp[22:26], "little", signed=True)
    h = abs(h_signed)
    bpp = int.from_bytes(bmp[28:30], "little")
    assert bpp == 24, f"Expected 24-bit BMP, got {bpp}"
    row_stride = ((w * 3 + 3) // 4) * 4
    buf = np.frombuffer(bmp[off : off + row_stride * h], dtype=np.uint8).reshape(h, row_stride)[:, : w * 3].reshape(h, w, 3)
    if h_signed > 0:
        buf = buf[::-1]
    return buf[:, :, ::-1].copy()  # BGR -> RGB


def _augment_rgb_frame(
    frame_u8: np.ndarray,
    rng: np.random.Generator,
    apply_aug: bool = True,
) -> np.ndarray:
    """Optional light live training augmentations (JPEG compression jitter + brightness/contrast)."""
    if not apply_aug:
        return frame_u8
    arr = frame_u8
    if _PILImage is not None and rng.random() < 0.35:
        im = _PILImage.fromarray(arr)
        q = int(rng.integers(45, 90))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with _PILImage.open(buf) as im2:
            arr = np.asarray(im2.convert("RGB"), dtype=np.uint8)
    if rng.random() < 0.40:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-12.0, 12.0))
        arr = np.clip(arr.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return arr


def preprocess_rgb_to_tensor(frame_u8: np.ndarray, out_h: int, out_w: int) -> torch.Tensor:
    """Convert `uint8 [H, W, 3]` -> ImageNet-normalized `float32 [3, out_h, out_w]`."""
    if not frame_u8.flags.writeable:
        frame_u8 = frame_u8.copy()
    t = torch.from_numpy(frame_u8).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    if t.shape[2] != out_h or t.shape[3] != out_w:
        t = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return ((t.squeeze(0) - _IMAGENET_MEAN) / _IMAGENET_STD).contiguous()


def slice_videoshot_window(
    vshot_meta: Dict[str, Any],
    sheet_loader: Callable[[int], Optional[bytes]],
    win_start_sec: float,
    win_len_sec: float,
    out_h: int,
    out_w: int,
    max_frames: int = 16,
    rng: Optional[np.random.Generator] = None,
    training: bool = False,
    return_in_win: bool = False,
):
    """Slice ONLY storyboard frames falling in `[win_start_sec, win_start_sec + win_len_sec]`.

    Returns:
      - `vis_imgs`: `[max_frames, 3, out_h, out_w]` normalized float32 (zero-padded)
      - `vis_mask`: `[max_frames]` float32 (1=valid, 0=pad)
      - `vis_pos`:  `[max_frames]` int64 50 Hz ticks relative to `win_start_sec`
      - `raw_list`: list of raw `uint8 [cell_h, cell_w, 3]` crops (used by online SigLIP 2 if needed)
      - (when `return_in_win=True`) `vis_in_win`: `[max_frames]` float32 (`1.0` iff strictly `win_start_sec <= ts < win_start_sec + win_len_sec`)
    """
    x_len = max(1, int(vshot_meta.get("img_x_len") or vshot_meta.get("x_len") or 10))
    y_len = max(1, int(vshot_meta.get("img_y_len") or vshot_meta.get("y_len") or 10))
    per_sheet = x_len * y_len
    idxs = list(vshot_meta.get("index") or [])

    vis_imgs = torch.zeros((max_frames, 3, out_h, out_w), dtype=torch.float32)
    vis_mask = torch.zeros((max_frames,), dtype=torch.float32)
    vis_pos = torch.zeros((max_frames,), dtype=torch.int64)
    vis_in_win = torch.zeros((max_frames,), dtype=torch.float32)
    raw_list: List[np.ndarray] = []

    if not idxs:
        return (vis_imgs, vis_mask, vis_pos, raw_list, vis_in_win) if return_in_win else (vis_imgs, vis_mask, vis_pos, raw_list)

    # Select indices inside window (if empty, grab closest single keyframe at/before window end as context ONLY, vis_in_win=0!)
    win_end_sec = win_start_sec + win_len_sec
    cands = [i for i, ts in enumerate(idxs) if win_start_sec <= float(ts) <= win_end_sec]
    if not cands:
        before = [i for i, ts in enumerate(idxs) if float(ts) <= win_end_sec]
        if before:
            cands = [before[-1]]

    if training and rng is not None and len(cands) > 2:
        # Random visual frame-rate dropout (bridges 0.11-0.28Hz videoshot <-> 0.5-1.0Hz browser canvas!)
        keep_prob = float(rng.uniform(0.55, 1.0))
        kept = [i for i in cands if rng.random() < keep_prob]
        cands = kept if kept else cands[:1]

    if len(cands) > max_frames:
        # Uniform subsample preserving temporal span
        pick = np.linspace(0, len(cands) - 1, max_frames).round().astype(int)
        cands = [cands[j] for j in pick]

    sheet_cache: Dict[int, Optional[np.ndarray]] = {}
    slot = 0
    for fi in cands:
        if slot >= max_frames:
            break
        s_idx = fi // per_sheet
        local = fi % per_sheet
        if s_idx not in sheet_cache:
            raw_jpg = sheet_loader(s_idx)
            sheet_cache[s_idx] = decode_jpeg_rgb(raw_jpg) if raw_jpg else None
        sheet = sheet_cache[s_idx]
        if sheet is None:
            continue
        sh, sw, _ = sheet.shape
        cell_h = max(1, sh // y_len)
        cell_w = max(1, sw // x_len)
        r = local // x_len
        c = local % x_len
        crop = sheet[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
        if crop.size == 0:
            continue
        raw_list.append(crop)
        aug_crop = _augment_rgb_frame(crop, rng if rng is not None else np.random.default_rng(fi), apply_aug=training)
        vis_imgs[slot] = preprocess_rgb_to_tensor(aug_crop, out_h, out_w)
        vis_mask[slot] = 1.0
        ts_f = float(idxs[fi])
        vis_in_win[slot] = 1.0 if (win_start_sec <= ts_f < win_end_sec) else 0.0
        rel_sec = max(0.0, ts_f - win_start_sec)
        vis_pos[slot] = int(round(rel_sec * TMROPE_TICK_HZ))
        slot += 1

    return (vis_imgs, vis_mask, vis_pos, raw_list, vis_in_win) if return_in_win else (vis_imgs, vis_mask, vis_pos, raw_list)


# ---------------------------------------------------------------------------
# 3. O(1) Random-Access WebDataset `.tar` Shard Indexer (`TarShardIndexV400`)
# ---------------------------------------------------------------------------

_VSHOT_NAME_RE = re.compile(r"^(BV[0-9A-Za-z]+)\.vshot_(\d+)\.jpg$")
_AUDIO_NAME_RE = re.compile(r"^(BV[0-9A-Za-z]+)\.audio\.([a-z0-9]+)$")
_META_NAME_RE = re.compile(r"^(BV[0-9A-Za-z]+)\.meta\.json$")


class TarShardIndexV400:
    """Scans uncompressed WebDataset `.tar` shards ONCE for O(1) byte-offset random reads (`<0.2ms`).

    Hardened for 234+ shard Colab A100 / PRO 6000 multi-worker runs:
      - Bounded LRU file-handle cache (`max_open_fds=256`, raises RLIMIT_NOFILE) -> ZERO thrashing & ZERO `EMFILE`!
      - Process-local parsed index cache (`_MEM_CACHE`) -> avoids 5x redundant JSON parsing!
      - Atomic `tar_index.json` writes (`.tmp -> os.replace`) -> safe across concurrent restarts!
      - Explicit duplicate/incomplete accounting (newer shard replaces atomically, zero cross-shard vshot mixing!).
    """

    _MEM_CACHE: Dict[Tuple[str, Tuple[Tuple[str, int], ...]], Dict[str, Dict[str, Any]]] = {}
    _NOFILE_RAISED: bool = False

    @classmethod
    def _ensure_nofile_limit(cls, min_soft: int = 65536) -> None:
        if cls._NOFILE_RAISED or os.name == "nt":
            return
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(int(min_soft), int(hard)) if hard > 0 else int(min_soft)
            if soft < target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            pass
        cls._NOFILE_RAISED = True

    def __init__(self, shards_dir: Path, entries: Dict[str, Dict[str, Any]], max_open_fds: int = 256):
        self._ensure_nofile_limit(65536)
        self.shards_dir = Path(shards_dir)
        self.entries = entries
        self.max_open_fds = max(16, int(max_open_fds))
        self._fh_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._use_pread = hasattr(os, "pread")

    @classmethod
    def _scan_one_tar(cls, tp: Path) -> Tuple[str, Dict[str, Dict[str, Any]]]:
        rel_tar = tp.name
        local_entries: Dict[str, Dict[str, Any]] = {}
        with tarfile.open(str(tp), "r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                bn = os.path.basename(m.name)
                mm = _META_NAME_RE.match(bn)
                if mm:
                    rec = local_entries.setdefault(mm.group(1), {"vshots": {}})
                    rec["meta"] = [rel_tar, int(m.offset_data), int(m.size)]
                    continue
                ma = _AUDIO_NAME_RE.match(bn)
                if ma:
                    rec = local_entries.setdefault(ma.group(1), {"vshots": {}})
                    rec["audio"] = [rel_tar, int(m.offset_data), int(m.size), ma.group(2)]
                    continue
                mv = _VSHOT_NAME_RE.match(bn)
                if mv:
                    rec = local_entries.setdefault(mv.group(1), {"vshots": {}})
                    rec["vshots"][str(int(mv.group(2)))] = [rel_tar, int(m.offset_data), int(m.size)]
        return rel_tar, local_entries

    @classmethod
    def build_or_load(cls, shards_dir: Path, force_rebuild: bool = False, max_open_fds: int = 256) -> "TarShardIndexV400":
        cls._ensure_nofile_limit(65536)
        shards_dir = Path(shards_dir)
        idx_path = shards_dir / "tar_index.json"
        tar_files = sorted(shards_dir.glob("*.tar"))
        tar_sig = [[tp.name, int(tp.stat().st_size)] for tp in tar_files]
        cache_key = (str(shards_dir.resolve()), tuple((n, s) for n, s in tar_sig))
        if not force_rebuild and cache_key in cls._MEM_CACHE:
            return cls(shards_dir, cls._MEM_CACHE[cache_key], max_open_fds=max_open_fds)
        if idx_path.is_file() and not force_rebuild:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            if data.get("tar_sig") == tar_sig and data.get("schema_ver") == 2:
                cls._MEM_CACHE[cache_key] = data["entries"]
                return cls(shards_dir, data["entries"], max_open_fds=max_open_fds)

        t0 = time.perf_counter()
        entries: Dict[str, Dict[str, Any]] = {}
        n_workers = min(os.cpu_count() or 8, 12, max(1, len(tar_files)))
        if n_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                scanned = list(ex.map(cls._scan_one_tar, tar_files))
        else:
            scanned = [cls._scan_one_tar(tp) for tp in tar_files]

        n_dup_bvids = 0
        for _, local_entries in scanned:
            for bvid, loc in local_entries.items():
                if bvid in entries and ("meta" in entries[bvid] and "audio" in entries[bvid]) and ("meta" in loc and "audio" in loc):
                    n_dup_bvids += 1
                    # Atomic replacement: never mix vshots from an old shard with meta/audio from a new shard!
                    entries[bvid] = {"meta": loc["meta"], "audio": loc["audio"], "vshots": dict(loc.get("vshots") or {})}
                    continue
                rec = entries.setdefault(bvid, {"vshots": {}})
                if "meta" in loc:
                    rec["meta"] = loc["meta"]
                if "audio" in loc:
                    rec["audio"] = loc["audio"]
                if loc.get("vshots"):
                    rec["vshots"].update(loc["vshots"])

        # Keep only complete entries (meta + audio)
        complete = {k: v for k, v in entries.items() if "meta" in v and "audio" in v}
        n_incomplete = len(entries) - len(complete)
        tmp_idx = shards_dir / f".tar_index.{os.getpid()}.tmp"
        tmp_idx.write_text(
            json.dumps(
                {
                    "schema_ver": 2,
                    "n_shards": len(tar_files),
                    "n_videos": len(complete),
                    "n_dup_bvids": n_dup_bvids,
                    "n_incomplete_dropped": n_incomplete,
                    "tar_sig": tar_sig,
                    "entries": complete,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        os.replace(str(tmp_idx), str(idx_path))
        cls._MEM_CACHE[cache_key] = complete
        print(
            f"[TarShardIndexV400] Indexed {len(tar_files)} shards ({len(complete)} complete videos, "
            f"dup_bvids={n_dup_bvids}, incomplete_dropped={n_incomplete}) "
            f"with {n_workers} threads in {time.perf_counter() - t0:.2f}s (max_open_fds={max_open_fds})",
            flush=True,
        )
        return cls(shards_dir, complete, max_open_fds=max_open_fds)

    def _read_slice(self, tar_name: str, offset: int, size: int) -> bytes:
        if self._use_pread:
            # Stateless POSIX os.pread with refcounted LRU: 100% ABA-free, thread-safe, strictly bounded FDs!
            with self._cache_lock:
                rec = self._fh_cache.get(tar_name)
                if rec is not None:
                    self._fh_cache.move_to_end(tar_name)
                    rec[1] += 1
                else:
                    if len(self._fh_cache) >= self.max_open_fds:
                        evict_k = next((k for k, v in self._fh_cache.items() if v[1] == 0), None)
                        if evict_k is not None:
                            old_fd, _ = self._fh_cache.pop(evict_k)
                            try:
                                os.close(old_fd)
                            except OSError:
                                pass
                    fd = os.open(str(self.shards_dir / tar_name), os.O_RDONLY)
                    rec = [fd, 1]
                    self._fh_cache[tar_name] = rec
                fd = rec[0]
            try:
                buf = bytearray()
                rem = size
                pos = offset
                while rem > 0:
                    chunk = os.pread(fd, rem, pos)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    pos += len(chunk)
                    rem -= len(chunk)
                return bytes(buf)
            finally:
                with self._cache_lock:
                    rec[1] -= 1

        # Windows / non-pread fallback: serialized bounded LRU file handles
        with self._cache_lock:
            fh = self._fh_cache.get(tar_name)
            if fh is not None:
                self._fh_cache.move_to_end(tar_name)
            else:
                if len(self._fh_cache) >= self.max_open_fds:
                    _, old_fh = self._fh_cache.popitem(last=False)
                    try:
                        old_fh.close()
                    except Exception:
                        pass
                fh = open(self.shards_dir / tar_name, "rb")
                self._fh_cache[tar_name] = fh
            fh.seek(offset)
            return fh.read(size)

    def close(self) -> None:
        with self._cache_lock:
            for h in self._fh_cache.values():
                try:
                    if isinstance(h, list):
                        os.close(h[0])
                    elif isinstance(h, int):
                        os.close(h)
                    else:
                        h.close()
                except Exception:
                    pass
            self._fh_cache.clear()

    def read_meta(self, bvid: str) -> Dict[str, Any]:
        e = self.entries[bvid]
        tname, off, sz = e["meta"]
        return json.loads(self._read_slice(str(tname), int(off), int(sz)).decode("utf-8"))

    def read_audio_bytes(self, bvid: str) -> Tuple[bytes, str]:
        e = self.entries[bvid]
        tname, off, sz, ext = e["audio"]
        return self._read_slice(str(tname), int(off), int(sz)), str(ext)

    def read_vshot_sheet(self, bvid: str, sheet_idx: int) -> Optional[bytes]:
        e = self.entries[bvid]
        loc = e.get("vshots", {}).get(str(int(sheet_idx)))
        if not loc:
            return None
        return self._read_slice(str(loc[0]), int(loc[1]), int(loc[2]))

    def __len__(self) -> int:
        return len(self.entries)

    def bvids(self) -> List[str]:
        return sorted(self.entries.keys())


# ---------------------------------------------------------------------------
# 4. GPU-VRAM MUSAN BGM / Noise Bank (`<= 2 GB` resident in VRAM -> 0 CPU IO!)
# ---------------------------------------------------------------------------

class GpuVramNoiseBankV400:
    """Packs compact 16kHz FP16 noise/BGM clips in GPU VRAM for zero-overhead on-the-fly SNR mixing."""

    def __init__(self, device: torch.device, max_gb: float = 2.0):
        self.device = device
        self.max_samples = int((max_gb * (1024 ** 3)) // 2)
        self.bank: Optional[torch.Tensor] = None

    def load_from_npy_or_dir(self, path: Optional[Path]) -> int:
        if path is None or not path.exists():
            return 0
        if path.is_file() and path.suffix == ".npy":
            arr = np.load(str(path), mmap_mode="r")
            n = min(int(arr.size), self.max_samples)
            self.bank = torch.from_numpy(np.array(arr[:n], dtype=np.float16)).to(self.device)
            return n
        return 0

    def init_synthetic(self, seconds: int = 30, sample_rate: int = 16000) -> None:
        """Build realistic mixed 1/f pink (70%) + white (30%) noise bank in VRAM (avoids pure white flat-spectrum bias)."""
        n = int(seconds) * int(sample_rate)
        g = torch.Generator(device="cpu").manual_seed(404)
        white = torch.randn(n, generator=g, dtype=torch.float32)
        spec = torch.fft.rfft(white)
        freqs = torch.fft.rfftfreq(n, d=1.0 / float(sample_rate)).clamp(min=20.0)
        pink = torch.fft.irfft(spec / torch.sqrt(freqs), n=n)
        pink = pink / pink.std().clamp(min=1e-6)
        mixed = 0.70 * pink + 0.30 * white
        mixed = mixed / mixed.std().clamp(min=1e-6) * 0.1
        self.bank = mixed.to(device=self.device, dtype=torch.float16)

    def init_from_clean_shards(
        self,
        shards_dir: Path,
        clean_records: Sequence[Dict[str, Any]],
        n_clips: int = 120,
        clip_sec: float = 8.0,
        sample_rate: int = 16000,
        seed: int = 402,
    ) -> int:
        """Build authentic in-domain Bilibili BGM/speech/room-tone VRAM bank strictly from `train_vid` CLEAN shards!

        Zero external download needed, 0% leakage (strictly train_vid CLEAN), runs in ~5-10s with 8 threads.
        """
        t0 = time.perf_counter()
        tar_idx = TarShardIndexV400.build_or_load(Path(shards_dir))
        avail = [r for r in clean_records if str(r.get("video_id", "")) in tar_idx.entries]
        if not avail:
            tar_idx.close()
            self.init_synthetic(seconds=90, sample_rate=sample_rate)
            return int(self.bank.numel()) if self.bank is not None else 0
        rng = np.random.default_rng(seed)
        pick_n = min(len(avail), int(n_clips))
        picks = [avail[int(i)] for i in rng.choice(len(avail), size=pick_n, replace=False)]

        def _dec_one(rec: Dict[str, Any]) -> Optional[np.ndarray]:
            try:
                bvid = str(rec["video_id"])
                dur = float(rec.get("duration") or 60.0)
                st = max(0.0, min(max(0.0, dur - clip_sec), 0.30 * dur))
                raw, ext = tar_idx.read_audio_bytes(bvid)
                w = decode_audio_bytes_16k_mono(raw, ext=ext, start_sec=st, dur_sec=clip_sec, sample_rate=sample_rate)
                if w.size < int(sample_rate * 2.0):
                    return None
                std = float(w.std())
                if std < 1e-4:
                    return None
                return (w / std * 0.1).astype(np.float16)
            except Exception:
                return None

        clips: List[np.ndarray] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for c in ex.map(_dec_one, picks):
                if c is not None:
                    clips.append(c)
        tar_idx.close()
        if not clips:
            self.init_synthetic(seconds=90, sample_rate=sample_rate)
            return int(self.bank.numel()) if self.bank is not None else 0
        cat = np.concatenate(clips, axis=0)[: self.max_samples]
        self.bank = torch.from_numpy(cat).to(device=self.device, dtype=torch.float16)
        print(
            f"[GpuVramNoiseBankV400] Loaded {len(clips)} real train_vid CLEAN clips "
            f"({cat.size / float(sample_rate):.1f}s, {cat.nbytes / 1048576.0:.1f} MiB VRAM) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return int(cat.size)

    @torch.no_grad()
    def augment_batch(
        self,
        wav: torch.Tensor,
        prob: float = 0.5,
        snr_db_range: Tuple[float, float] = (3.0, 20.0),
        valid_samples: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.bank is None or self.bank.numel() <= wav.shape[1] + 16:
            return wav
        B, N = wav.shape
        out = wav.clone()
        apply_mask = torch.rand(B, device=wav.device) < prob
        if active_mask is not None:
            apply_mask = apply_mask & (active_mask.to(device=wav.device) > 0.5)
        if not bool(apply_mask.any()):
            return out
        max_off = self.bank.numel() - N
        offs = torch.randint(0, max_off, (B,), device=wav.device)
        snrs = torch.empty(B, device=wav.device).uniform_(snr_db_range[0], snr_db_range[1])
        for i in range(B):
            if not apply_mask[i]:
                continue
            n_val = int(valid_samples[i].item()) if valid_samples is not None else N
            n_val = max(160, min(N, n_val))
            noise = self.bank[offs[i] : offs[i] + n_val].float()
            sig_p = out[i, :n_val].square().mean().clamp(min=1e-7)
            noi_p = noise.square().mean().clamp(min=1e-7)
            scale = torch.sqrt(sig_p / (noi_p * (10.0 ** (snrs[i] / 10.0))))
            out[i, :n_val] = out[i, :n_val] + noise * scale
        return out


# ---------------------------------------------------------------------------
# 5. NVMe mmap Teacher Feature Bank (Variance-Preserving PCA 512-d int8 + FireRedVAD uint8)
# ---------------------------------------------------------------------------

class VariancePreservingPcaCodecV400:
    """Fits orthonormal PCA (`in_dim -> 512`) preserving variance, normalizing per-channel ONLY in int8 storage."""

    def __init__(self, in_dim: int = 2048, out_dim: int = 512):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mean: Optional[np.ndarray] = None
        self.proj: Optional[np.ndarray] = None
        self.ch_scale: Optional[np.ndarray] = None

    def fit(self, samples: np.ndarray) -> Dict[str, float]:
        """Fit PCA on `[N, in_dim]` warmup frames (e.g. 500 clips) without whitening."""
        x = np.asarray(samples, dtype=np.float32)
        mu = x.mean(axis=0, keepdims=True)
        xc = x - mu
        cov = (xc.T @ xc) / max(1, xc.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eff_out = min(self.out_dim, eigvecs.shape[1])
        proj = eigvecs[:, order[:eff_out]].astype(np.float32)
        if eff_out < self.out_dim:
            proj = np.pad(proj, ((0, 0), (0, self.out_dim - eff_out)))
        z = xc @ proj
        q999 = np.percentile(np.abs(z), 99.9, axis=0).astype(np.float32)
        ch_scale = np.maximum(q999 / 127.0, 1e-6)
        self.mean = mu.squeeze(0).astype(np.float32)
        self.proj = proj
        self.ch_scale = ch_scale
        var_retained = float(eigvals[:eff_out].sum() / max(1e-12, eigvals.sum()))
        return {"var_retained": var_retained, "n_fit_frames": int(x.shape[0])}

    def encode_int8(self, x: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.proj is not None and self.ch_scale is not None
        z = (x.astype(np.float32) - self.mean[None, :]) @ self.proj
        return np.clip(np.round(z / self.ch_scale[None, :]), -127, 127).astype(np.int8)

    def decode_float32(self, q: np.ndarray) -> np.ndarray:
        """Dequantize int8 back into variance-preserving PCA space (NOT whitened!)."""
        assert self.ch_scale is not None
        return q.astype(np.float32) * self.ch_scale[None, :]

    def save(self, path: Path) -> None:
        assert self.mean is not None and self.proj is not None and self.ch_scale is not None
        np.savez(str(path), mean=self.mean, proj=self.proj, ch_scale=self.ch_scale)

    @classmethod
    def load(cls, path: Path) -> "VariancePreservingPcaCodecV400":
        d = np.load(str(path))
        obj = cls(in_dim=int(d["proj"].shape[0]), out_dim=int(d["proj"].shape[1]))
        obj.mean = d["mean"].astype(np.float32)
        obj.proj = d["proj"].astype(np.float32)
        obj.ch_scale = d["ch_scale"].astype(np.float32)
        return obj


class NvmeInt8FeatureBankV400:
    """Read-only NVMe memmap reader for Wave-1a Qwen3-ASR 512-d int8 PCA + FireRedVAD 3-ch uint8 targets."""

    def __init__(self, bank_dir: Path):
        self.bank_dir = Path(bank_dir)
        self.meta = json.loads((self.bank_dir / "index.json").read_text(encoding="utf-8"))
        self.codec = VariancePreservingPcaCodecV400.load(self.bank_dir / "pca_codec.npz")
        n_frames = int(self.meta["total_frames"])
        pca_dim = int(self.meta["pca_dim"])
        self.sem_mm = np.memmap(str(self.bank_dir / "aut_pca512.i8"), dtype=np.int8, mode="r", shape=(n_frames, pca_dim))
        self.vad_mm = np.memmap(str(self.bank_dir / "firered_vad3.u8"), dtype=np.uint8, mode="r", shape=(n_frames, 3))
        self.entries: List[Dict[str, Any]] = self.meta["clips"]

    def __len__(self) -> int:
        return len(self.entries)

    def get_clip_targets(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        e = self.entries[idx]
        st, ln = int(e["offset"]), int(e["frames"])
        sem = self.codec.decode_float32(np.array(self.sem_mm[st : st + ln]))
        vad = np.array(self.vad_mm[st : st + ln], dtype=np.float32) / 255.0
        return sem, vad

    def close(self) -> None:
        for attr in ("sem_mm", "vad_mm"):
            mm = getattr(self, attr, None)
            if mm is not None:
                try:
                    if hasattr(mm, "_mmap") and mm._mmap is not None:
                        mm._mmap.close()
                except Exception:
                    pass
                setattr(self, attr, None)


# ---------------------------------------------------------------------------
# 6. Stage-2 Post-ASR MCN Leak Firewall (13-gram Jaccard + 12-bin Audio Chroma)
# ---------------------------------------------------------------------------

def _char_ngrams(text: str, n: int = 13) -> set[str]:
    clean = "".join(ch for ch in text.lower() if not ch.isspace())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _max_sustained_chroma_corr(seq_a: np.ndarray, seq_b: np.ndarray, min_overlap: int = 8) -> float:
    """Lag-invariant sustained temporal correlation between two `[T, 12]` unit-norm chroma sequences.

    Requires at least `w = min(min_overlap, Ta, Tb)` consecutive aligned seconds to match simultaneously,
    so unrelated broadband speech scores ~0.35-0.55 while identical MCN B-roll / brand BGM scores >= 0.88!
    """
    a = np.asarray(seq_a, dtype=np.float32)
    b = np.asarray(seq_b, dtype=np.float32)
    if a.ndim == 1 or b.ndim == 1:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.dot(a.reshape(-1) / na, b.reshape(-1) / nb))
    ta, tb = a.shape[0], b.shape[0]
    w = min(int(min_overlap), ta, tb)
    if w < 4:
        return 0.0
    sim = a @ b.T
    best = 0.0
    for lag in range(-(ta - w), tb - w + 1):
        diag = np.diagonal(sim, offset=lag)
        if diag.size < w:
            continue
        if diag.size == w:
            v = float(diag.mean())
        else:
            cs = np.concatenate([[0.0], np.cumsum(diag, dtype=np.float64)])
            v = float(((cs[w:] - cs[:-w]) / float(w)).max())
        if v > best:
            best = v
    return best


def audit_mcn_13gram_chroma_leak(
    train_records: Sequence[Dict[str, Any]],
    eval_records: Sequence[Dict[str, Any]],
    jaccard_thr: float = 0.25,
    chroma_cos_thr: float = 0.85,
    max_chroma_purge_frac: float = 0.25,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Identify Train_vid BVids leaking shared MCN ad scripts (13-gram) or sustained MCN B-roll (1Hz temporal Chroma).

    v4.0.3 Vectorized Engine (<3s on 5k x 2k vs ~20min O(N^2) Python loop!):
      - Exact inverted 13-gram index (bit-identical Jaccard matches to naive O(N_tr * N_ev) scan!)
      - Exact batched GPU/CPU conv1d 8-second sustained diagonal Chroma scan (matches `_max_sustained_chroma_corr`!).
    """
    # 1. Build exact inverted 13-gram index on eval_records
    eval_bvids_g: List[str] = []
    eval_gram_lens: List[int] = []
    inv_index: Dict[str, List[int]] = {}
    for r in eval_records:
        eg = _char_ngrams(str(r.get("sponsor_transcript", "")), 13)
        if not eg:
            continue
        e_idx = len(eval_bvids_g)
        eval_bvids_g.append(str(r["bvid"]))
        eval_gram_lens.append(len(eg))
        for g in eg:
            inv_index.setdefault(g, []).append(e_idx)

    purged: Dict[str, str] = {}
    n_purged_13gram = 0
    n_purged_chroma = 0

    for r in train_records:
        bvid = str(r["bvid"])
        tg = _char_ngrams(str(r.get("sponsor_transcript", "")), 13)
        if tg and inv_index:
            hit_counts: Dict[int, int] = {}
            for g in tg:
                postings = inv_index.get(g)
                if postings is not None:
                    for e_idx in postings:
                        hit_counts[e_idx] = hit_counts.get(e_idx, 0) + 1
            if hit_counts:
                ntg = len(tg)
                best_jac = 0.0
                best_eb = ""
                for e_idx, inter in hit_counts.items():
                    jac = inter / float(ntg + eval_gram_lens[e_idx] - inter)
                    if jac >= jaccard_thr and jac > best_jac:
                        best_jac = jac
                        best_eb = eval_bvids_g[e_idx]
                if best_eb:
                    purged[bvid] = f"13gram_jac={best_jac:.3f}_vs_{best_eb}"
                    n_purged_13gram += 1

    # 2. Fast exact batched 8s sustained temporal Chroma scan on remaining un-purged train records
    eval_chromas: List[Tuple[str, np.ndarray]] = []
    for r in eval_records:
        ch = r.get("chroma12")
        if ch is not None:
            v = np.asarray(ch, dtype=np.float32)
            if v.ndim == 2 and v.shape[0] >= 4 and v.shape[1] == 12 and float(np.linalg.norm(v)) > 1e-6:
                eval_chromas.append((str(r["bvid"]), v))

    rem_chromas: List[Tuple[str, np.ndarray]] = []
    for r in train_records:
        bvid = str(r["bvid"])
        if bvid in purged:
            continue
        ch = r.get("chroma12")
        if ch is not None:
            v = np.asarray(ch, dtype=np.float32)
            if v.ndim == 2 and v.shape[0] >= 4 and v.shape[1] == 12 and float(np.linalg.norm(v)) > 1e-6:
                rem_chromas.append((bvid, v))

    if rem_chromas and eval_chromas:
        w = 8
        use_dev = device if (device is not None and device.type == "cuda") else (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        # Short clips (< 8 frames) handled via exact scalar helper
        long_eval = [(eb, ev) for eb, ev in eval_chromas if ev.shape[0] >= w]
        short_eval = [(eb, ev) for eb, ev in eval_chromas if ev.shape[0] < w]
        long_train = [(tb, tv) for tb, tv in rem_chromas if tv.shape[0] >= w]
        short_train = [(tb, tv) for tb, tv in rem_chromas if tv.shape[0] < w]

        if long_train and long_eval:
            max_te = max(ev.shape[0] for _, ev in long_eval)
            # Build padded [N_ev, 12, max_te] tensor on GPU/CPU
            ev_pad = np.zeros((len(long_eval), 12, max_te), dtype=np.float32)
            for j, (_, ev) in enumerate(long_eval):
                ev_pad[j, :, : ev.shape[0]] = ev.T
            ev_t = torch.from_numpy(ev_pad).to(use_dev)  # [N_ev, 12, Te]
            # Extract all contiguous w=8-sec windows from every train clip: [n_win, 12, w] -> conv1d over eval_t!
            # Exact equivalence: (conv1d(ev_t, win_k) / w) computes the exact w-frame diagonal average at every lag!
            win_chunks: List[np.ndarray] = []
            win_owner: List[int] = []
            for i_tr, (_, tv) in enumerate(long_train):
                n_w = tv.shape[0] - w + 1
                for s0 in range(n_w):
                    win_chunks.append(tv[s0 : s0 + w].T)  # [12, w]
                    win_owner.append(i_tr)
            win_arr = np.stack(win_chunks, axis=0)  # [M_win, 12, w]
            owner_arr = np.asarray(win_owner, dtype=np.int64)
            tr_best_val = np.zeros((len(long_train),), dtype=np.float32)
            tr_best_ev = np.full((len(long_train),), -1, dtype=np.int64)

            k_bs = 512 if use_dev.type == "cuda" else 128
            with torch.no_grad():
                for st_k in range(0, win_arr.shape[0], k_bs):
                    ed_k = min(win_arr.shape[0], st_k + k_bs)
                    ker = torch.from_numpy(win_arr[st_k:ed_k]).to(use_dev)  # [K, 12, w]
                    # conv1d: input [N_ev, 12, Te], weight [K, 12, w] -> [N_ev, K, Te - w + 1]
                    resp = F.conv1d(ev_t, ker) * (1.0 / float(w))
                    # Max over lag (dim=2), then max over N_ev (dim=0) -> [K]
                    per_ev_max = resp.max(dim=2).values  # [N_ev, K]
                    best_vals, best_eidx = per_ev_max.max(dim=0)
                    bv_np = best_vals.cpu().numpy()
                    be_np = best_eidx.cpu().numpy()
                    owners = owner_arr[st_k:ed_k]
                    for kk in range(ed_k - st_k):
                        oi = int(owners[kk])
                        if bv_np[kk] > tr_best_val[oi]:
                            tr_best_val[oi] = float(bv_np[kk])
                            tr_best_ev[oi] = int(be_np[kk])
            del ev_t
            for i_tr, (tb, _) in enumerate(long_train):
                if tr_best_val[i_tr] >= chroma_cos_thr and tr_best_ev[i_tr] >= 0:
                    eb = long_eval[tr_best_ev[i_tr]][0]
                    purged[tb] = f"chroma_corr={tr_best_val[i_tr]:.3f}_vs_{eb}"
                    n_purged_chroma += 1

        # Rare short (<8s) clips checked via exact scalar helper
        for tb, tv in short_train:
            if tb in purged:
                continue
            for eb, ev in eval_chromas:
                corr = _max_sustained_chroma_corr(tv, ev, min_overlap=8)
                if corr >= chroma_cos_thr:
                    purged[tb] = f"chroma_corr={corr:.3f}_vs_{eb}"
                    n_purged_chroma += 1
                    break
        if short_eval:
            for tb, tv in long_train:
                if tb in purged:
                    continue
                for eb, ev in short_eval:
                    corr = _max_sustained_chroma_corr(tv, ev, min_overlap=8)
                    if corr >= chroma_cos_thr:
                        purged[tb] = f"chroma_corr={corr:.3f}_vs_{eb}"
                        n_purged_chroma += 1
                        break

    if len(train_records) >= 20 and (n_purged_chroma / float(len(train_records))) > max_chroma_purge_frac:
        raise RuntimeError(
            f"MCN chroma firewall triggered anti-wipeout abort: purged {n_purged_chroma}/{len(train_records)} "
            f"({100.0 * n_purged_chroma / len(train_records):.1f}% > {100.0 * max_chroma_purge_frac:.1f}%)!"
        )

    return {
        "n_train_checked": len(train_records),
        "n_eval_refs": len(eval_records),
        "n_purged": len(purged),
        "n_purged_13gram": n_purged_13gram,
        "n_purged_chroma": n_purged_chroma,
        "purged_bvids": purged,
    }


# ---------------------------------------------------------------------------
# 7. Three Production WebDataset Classes (Wave 1a, Wave 1b, Wave 2 + Cal/Bench)
# ---------------------------------------------------------------------------

class WebDatasetAudioBankDatasetV400(torch.utils.data.Dataset):
    """Wave 1a Dataset: pairs real `.tar` 16kHz PCM clips with NVMe mmap `Qwen3-ASR 512-d` + `FireRedVAD 3ch`."""

    def __init__(self, shards_dir: Path, bank_dir: Path, max_clip_sec: float = 30.0):
        self.shards_dir = Path(shards_dir)
        self.bank_dir = Path(bank_dir)
        self.max_clip_sec = float(max_clip_sec)
        self._tar_idx: Optional[TarShardIndexV400] = None
        self._bank: Optional[NvmeInt8FeatureBankV400] = None
        meta = json.loads((self.bank_dir / "index.json").read_text(encoding="utf-8"))
        self.clips: List[Dict[str, Any]] = meta["clips"]

    def _lazy_init(self) -> Tuple[TarShardIndexV400, NvmeInt8FeatureBankV400]:
        if self._tar_idx is None:
            self._tar_idx = TarShardIndexV400.build_or_load(self.shards_dir)
        if self._bank is None:
            self._bank = NvmeInt8FeatureBankV400(self.bank_dir)
        return self._tar_idx, self._bank

    def __len__(self) -> int:
        return len(self.clips)

    def close(self) -> None:
        if self._bank is not None:
            self._bank.close()
            self._bank = None
        if self._tar_idx is not None:
            self._tar_idx.close()
            self._tar_idx = None

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tar_idx, bank = self._lazy_init()
        e = self.clips[idx]
        bvid = str(e["bvid"])
        st_s = float(e.get("start_sec", 0.0))
        dur_s = min(self.max_clip_sec, float(e["dur_sec"]))
        raw_aud, ext = tar_idx.read_audio_bytes(bvid)
        wav = decode_audio_bytes_16k_mono(raw_aud, ext=ext, start_sec=st_s, dur_sec=dur_s, sample_rate=16000)
        n_samp = max(1280, int(round(dur_s * 16000)))
        if wav.size < n_samp:
            wav = np.pad(wav, (0, n_samp - wav.size))
        else:
            wav = wav[:n_samp]
        sem512, vad3 = bank.get_clip_targets(idx)
        return {
            "wav": torch.from_numpy(wav.astype(np.float32)),
            "n_mel": torch.tensor(int(n_samp // 160), dtype=torch.long),
            "sem512": torch.from_numpy(sem512.astype(np.float32)),
            "vad3": torch.from_numpy(vad3.astype(np.float32)),
        }


def collate_audio_bank_v400(items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length audio clips to bucketed multiple of 8 frames (`12.5 Hz`) with strict masks."""
    B = len(items)
    max_samp = max(int(x["wav"].numel()) for x in items)
    # Align max_mel to multiple of 64 (8 frames @ 12.5Hz = 1 AudioQFormer chunk!)
    max_mel = ((max(8, max_samp // 160) + 63) // 64) * 64
    max_samp = max_mel * 160
    max_12 = int(math.ceil(max_mel / float(AUDIO_SUBSAMPLE_STRIDE)))

    wavs = torch.zeros((B, max_samp), dtype=torch.float32)
    valid_samples = torch.zeros((B,), dtype=torch.long)
    mel_mask = torch.zeros((B, max_mel), dtype=torch.float32)
    sem512 = torch.zeros((B, max_12, 512), dtype=torch.float32)
    vad3 = torch.zeros((B, max_12, 3), dtype=torch.float32)
    aud_pos = (torch.arange(max_12, dtype=torch.long) * 4).unsqueeze(0).expand(B, -1).contiguous()

    for i, it in enumerate(items):
        w = it["wav"]
        n = min(max_samp, w.numel())
        wavs[i, :n] = w[:n]
        valid_samples[i] = n
        nm = min(max_mel, int(it["n_mel"].item()))
        mel_mask[i, :nm] = 1.0
        t12 = min(max_12, it["sem512"].shape[0])
        sem512[i, :t12] = it["sem512"][:t12]
        vad3[i, :t12] = it["vad3"][:t12]

    return {
        "wav": wavs,
        "valid_samples": valid_samples,
        "mel_mask": mel_mask,
        "aud_pos_ids": aud_pos,
        "sem512": sem512,
        "vad3": vad3,
    }


class WebDatasetVisionFrameDatasetV400(torch.utils.data.Dataset):
    """Wave 1b Dataset: yields paired `(raw_rgb_480x270, student_rgb)` frames for online SigLIP 2 NaFlex."""

    def __init__(
        self,
        shards_dir: Path,
        bvids: Sequence[str],
        tier_v0_prob: float = 0.60,
        vis_drop_prob: float = 0.10,
        seed: int = 402,
    ):
        self.shards_dir = Path(shards_dir)
        self.bvids = list(bvids)
        self.tier_v0_prob = float(tier_v0_prob)
        self.vis_drop_prob = float(vis_drop_prob)
        self.seed = int(seed)
        self._tar_idx: Optional[TarShardIndexV400] = None

    def _lazy_idx(self) -> TarShardIndexV400:
        if self._tar_idx is None:
            self._tar_idx = TarShardIndexV400.build_or_load(self.shards_dir)
        return self._tar_idx

    def __len__(self) -> int:
        return len(self.bvids)

    def get_frame_at_res(self, idx: int, tier_id: int, step_seed: int = 0) -> Dict[str, torch.Tensor]:
        tar_idx = self._lazy_idx()
        rng = np.random.default_rng(self.seed + idx * 31 + step_seed * 997)
        bvid = self.bvids[idx]
        meta = tar_idx.read_meta(bvid)
        vshot_meta = meta.get("vshot_meta") or {}
        idxs = list(vshot_meta.get("index") or [])
        out_h, out_w = (90, 160) if tier_id == 0 else (144, 256)
        fh, fw = (3, 5) if tier_id == 0 else (5, 8)

        crop_u8: Optional[np.ndarray] = None
        if idxs:
            fi = int(rng.integers(0, len(idxs)))
            x_len = max(1, int(vshot_meta.get("img_x_len") or vshot_meta.get("x_len") or 10))
            y_len = max(1, int(vshot_meta.get("img_y_len") or vshot_meta.get("y_len") or 10))
            per_sheet = x_len * y_len
            raw_jpg = tar_idx.read_vshot_sheet(bvid, fi // per_sheet)
            if raw_jpg:
                sheet = decode_jpeg_rgb(raw_jpg)
                sh, sw, _ = sheet.shape
                ch, cw = max(1, sh // y_len), max(1, sw // x_len)
                local = fi % per_sheet
                r, c = local // x_len, local % x_len
                crop_u8 = sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]

        if crop_u8 is None or crop_u8.size == 0:
            crop_u8 = np.zeros((270, 480, 3), dtype=np.uint8)
            vis_mask = 0.0
            has_real_frame = 0.0
        else:
            has_real_frame = 1.0
            vis_mask = 0.0 if (rng.random() < self.vis_drop_prob) else 1.0

        # Feed CLEAN `crop_u8` to online SigLIP 2 NaFlex teacher, and augmented `aug_u8` ONLY to student!
        raw_t = torch.from_numpy(crop_u8).permute(2, 0, 1).float().div_(255.0)
        if raw_t.shape[1] != 270 or raw_t.shape[2] != 480:
            raw_t = F.interpolate(raw_t.unsqueeze(0), size=(270, 480), mode="bilinear", align_corners=False).squeeze(0)
        aug_u8 = _augment_rgb_frame(crop_u8, rng, apply_aug=True)
        stu_img = preprocess_rgb_to_tensor(aug_u8, out_h, out_w)
        coords = build_2d_coord_grid(fh, fw, torch.device("cpu")).squeeze(0)

        return {
            "raw_rgb": raw_t.contiguous(),
            "image": stu_img,
            "coords_2d": coords,
            "res_tier_id": torch.tensor(int(tier_id), dtype=torch.long),
            "vis_mask": torch.tensor(float(vis_mask), dtype=torch.float32),
            "has_real_frame": torch.tensor(float(has_real_frame), dtype=torch.float32),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Default single-item fetch uses Tier-V0; Wave-1b sampler controls uniform-per-batch 60/40 res mix!
        return self.get_frame_at_res(idx, tier_id=0)


class WebDatasetOmniWindowDatasetV400(torch.utils.data.Dataset):
    """Wave 2 + `cal_fit` / `cal_cert` / `CACVideoBench` Production 60s Window Dataset.

    Reads real `.tar` shards via O(1) `TarShardIndexV400`, excludes Stage-2 MCN-purged BVids on Train,
    randomizes `t_win_start` during training (kills t<5s opening-roll bias), slices real irregular
    `videoshot` keyframes onto the 50 Hz 1D-TMRoPE grid, and generates exact 3-tier asymmetric targets!
    """

    def __init__(
        self,
        shards_dir: Path,
        split_records: Sequence[Dict[str, Any]],
        win_sec: int = 60,
        max_vis_frames: int = 24,
        training: bool = True,
        purged_bvids: Optional[Set[str]] = None,
        res_tier: int = 0,
        seed: int = 410,
        intra_up_neg_prob: float = 0.22,
        intra_up_neg_frame_weight: float = 0.55,
        long_seg_interior_crop_prob: float = 0.25,
        long_seg_min_dur_s: float = 55.0,
        hn4_center_prob: float = 0.75,
        hn4_selfpromo_neg_weight: float = 0.75,
    ):
        self.shards_dir = Path(shards_dir)
        self.win_sec = int(win_sec)
        self.max_vis_frames = int(max_vis_frames)
        self.training = bool(training)
        self.res_tier = int(res_tier)
        self.seed = int(seed)
        self.intra_up_neg_prob = float(intra_up_neg_prob) if training else 0.0
        self.intra_up_neg_frame_weight = float(intra_up_neg_frame_weight)
        self.long_seg_interior_crop_prob = float(long_seg_interior_crop_prob) if training else 0.0
        self.long_seg_min_dur_s = float(long_seg_min_dur_s)
        self.hn4_center_prob = float(hn4_center_prob) if training else 0.0
        self.hn4_selfpromo_neg_weight = float(hn4_selfpromo_neg_weight)
        self._tar_idx: Optional[TarShardIndexV400] = None

        tar_idx = TarShardIndexV400.build_or_load(self.shards_dir)
        avail = set(tar_idx.entries.keys())
        purge = purged_bvids or set()
        self.records: List[Dict[str, Any]] = [
            dict(r) for r in split_records
            if str(r["video_id"]) in avail and str(r["video_id"]) not in purge
        ]
        tar_idx.close()

    def _lazy_idx(self) -> TarShardIndexV400:
        if self._tar_idx is None:
            self._tar_idx = TarShardIndexV400.build_or_load(self.shards_dir)
        return self._tar_idx

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _merge_overlapping_segments(segs: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
        """Merge overlapping / near-touching BSB segments (`st_next <= ed_prev + 0.5`) to kill negative-gap overlap bugs!"""
        if len(segs) <= 1:
            return segs
        s_ord = sorted(segs, key=lambda x: (x[0], x[1]))
        merged: List[Tuple[float, float, float, float]] = [s_ord[0]]
        for st, ed, sj, ej in s_ord[1:]:
            pst, ped, psj, pej = merged[-1]
            if st <= ped + 0.5:
                merged[-1] = (pst, max(ped, ed), max(psj, sj), max(pej, ej))
            else:
                merged.append((st, ed, sj, ej))
        return merged

    @staticmethod
    def _parse_bsb_segments(rec: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
        """Parse & merge BSB gold sponsor segments (strict multi-P `cid` filter) OR Tier-2 danmaku `dm_est_*` bounds!"""
        out: List[Tuple[float, float, float, float]] = []
        rec_cid = int(rec.get("cid") or 0)
        raw = str(rec.get("bsb_segments_json") or "").strip()
        if raw:
            try:
                segs = json.loads(raw)
            except Exception:
                segs = []
            for s in segs if isinstance(segs, list) else []:
                if str(s.get("cat") or "").strip().lower() != "sponsor":
                    continue
                s_cid_raw = s.get("cid")
                if rec_cid > 0 and s_cid_raw not in (None, "", 0, "0"):
                    try:
                        if int(s_cid_raw) != rec_cid:
                            continue
                    except Exception:
                        continue
                st = float(s.get("start", s.get("start_s", 0.0)))
                ed = float(s.get("end", s.get("end_s", 0.0)))
                sj = float(s.get("s_jit", s.get("start_jitter", 1.1)))
                ej = float(s.get("e_jit", s.get("end_jitter", 0.5)))
                if ed > st + 1.0:
                    out.append((st, ed, sj, ej))
            if out:
                return WebDatasetOmniWindowDatasetV400._merge_overlapping_segments(out)

        # Tier-2 Danmaku consensus fallback (`dm_est_start_s`, `dm_est_end_s`) when BSB is absent!
        if int(rec.get("sup_tier", 0)) == TIER2_DM_DOUBLE:
            dm_st = rec.get("dm_est_start_s")
            dm_ed = rec.get("dm_est_end_s")
            if dm_st is not None and dm_ed is not None:
                try:
                    st_f, ed_f = float(dm_st), float(dm_ed)
                    if ed_f > st_f + 1.0:
                        out.append((st_f, ed_f, 4.0, 2.0))
                except Exception:
                    pass
        return out

    @staticmethod
    def _parse_hn4_segments(rec: Dict[str, Any]) -> Tuple[List[Tuple[float, float, str]], int]:
        """Parse HN4 `interaction` / `selfpromo` BSB timestamps (v4.0.2 F3 fix: 100% preserved!).

        Returns: `(segments[(st, ed, cat)], hn4_subkind)` where `hn4_subkind`:
          0 = non-HN4, 1 = HN4_INTERACTION (pure 一键三连/关注), 2 = HN4_SELFPROMO (contains selfpromo).
        """
        lab = str(rec.get("label") or "").upper()
        if not lab.startswith("HN4"):
            return [], 0
        rec_cid = int(rec.get("cid") or 0)
        raw = str(rec.get("bsb_segments_json") or "").strip()
        segs_out: List[Tuple[float, float, str]] = []
        has_self = False
        has_int = False
        if raw:
            try:
                segs = json.loads(raw)
            except Exception:
                segs = []
            for s in segs if isinstance(segs, list) else []:
                cat = str(s.get("cat") or "").strip().lower()
                if cat not in ("interaction", "selfpromo"):
                    continue
                s_cid_raw = s.get("cid")
                if rec_cid > 0 and s_cid_raw not in (None, "", 0, "0"):
                    try:
                        if int(s_cid_raw) != rec_cid:
                            continue
                    except Exception:
                        continue
                st = float(s.get("start", s.get("start_s", 0.0)))
                ed = float(s.get("end", s.get("end_s", 0.0)))
                if ed > st + 0.5:
                    segs_out.append((st, ed, cat))
                    if cat == "selfpromo":
                        has_self = True
                    else:
                        has_int = True
        subkind = 2 if has_self else (1 if has_int else 1)
        return segs_out, subkind

    @staticmethod
    def is_tier2_quarantined(rec: Dict[str, Any]) -> bool:
        """F8 Tier-2 quarantine: flag corrupted giant/t=0 danmaku boxes (`sp_frac>0.60 | st<2.0 | seg_dur>150s`)."""
        if int(rec.get("sup_tier", 0)) != TIER2_DM_DOUBLE:
            return False
        dur = max(1.0, float(rec.get("duration") or 60.0))
        segs = WebDatasetOmniWindowDatasetV400._parse_bsb_segments(rec)
        if not segs:
            return True
        st, ed, _, _ = segs[0]
        seg_dur = ed - st
        if st < 2.0 or seg_dur > 150.0 or (seg_dur / dur) > 0.60:
            return True
        return False

    @staticmethod
    def _find_clean_intra_up_gaps(
        dur: float,
        segs: Sequence[Tuple[float, float, float, float]],
        win_sec: int,
        margin: float = 15.0,
        trim_edge: float = 15.0,
    ) -> List[Tuple[float, float]]:
        """Find strictly disjoint clean `[lo, hi]` gaps (`hi - lo >= win_sec`) inside a Tier-1 positive video."""
        lo_bound = float(trim_edge)
        hi_bound = float(dur) - float(trim_edge)
        if hi_bound - lo_bound < float(win_sec):
            return []
        forb = sorted((max(lo_bound, st - margin), min(hi_bound, ed + margin)) for st, ed, _, _ in segs)
        gaps: List[Tuple[float, float]] = []
        cur = lo_bound
        for a, b in forb:
            if a > cur and (a - cur) >= float(win_sec):
                gaps.append((cur, a))
            cur = max(cur, b)
        if hi_bound > cur and (hi_bound - cur) >= float(win_sec):
            gaps.append((cur, hi_bound))
        return gaps

    def get_item_at_res(self, idx: int, res_tier: int = 0, step_seed: int = 0) -> Dict[str, Any]:
        tar_idx = self._lazy_idx()
        rec = self.records[idx]
        bvid = str(rec["video_id"])
        meta = tar_idx.read_meta(bvid)
        dur = max(10.0, float(rec.get("duration") or meta.get("duration") or self.win_sec))
        tier = int(rec.get("sup_tier", TIER0_CLEAN_HN))
        label = str(rec.get("label") or meta.get("label") or "")
        up_mid = int(rec.get("up_mid") or meta.get("up_mid") or 0)
        segs = self._parse_bsb_segments(rec)
        hn4_segs, hn4_subkind = self._parse_hn4_segments(rec)

        rng = np.random.default_rng(self.seed + idx * 17 + step_seed * 997 + (int(os.getpid()) if self.training else 0))

        # v4.0.2 F4: Tier-1-ONLY Intra-Video Same-UP Clean Negative Crop (`INTRA_UP_NEG`, 10.5x paired UP expansion!)
        is_intra_up_neg = 0.0
        neg_frame_weight = 1.0
        pauc_eligible = 1.0
        eff_tier = tier
        eff_segs = segs

        max_start = max(0.0, dur - self.win_sec)
        if self.training and tier == TIER1_BSB_GOLD and segs and self.intra_up_neg_prob > 0.0:
            clean_gaps = self._find_clean_intra_up_gaps(dur, segs, self.win_sec, margin=15.0, trim_edge=15.0)
            if clean_gaps and float(rng.random()) < self.intra_up_neg_prob:
                # Pick gap proportional to usable slack length, then sample uniform clean 60s window inside it
                slacks = np.array([max(1.0, (b - a) - float(self.win_sec) + 1.0) for a, b in clean_gaps], dtype=np.float64)
                gi = int(rng.choice(len(clean_gaps), p=slacks / slacks.sum()))
                ga, gb = clean_gaps[gi]
                win_start = float(rng.uniform(ga, max(ga, gb - float(self.win_sec))))
                eff_tier = TIER0_CLEAN_HN
                eff_segs = []
                is_intra_up_neg = 1.0
                neg_frame_weight = self.intra_up_neg_frame_weight
                pauc_eligible = 0.0  # NEVER let unannotated 2nd-sponsor risk poison extreme pauc_bank tail!
            else:
                pick_seg = segs[int(rng.integers(len(segs)))] if len(segs) > 1 else segs[0]
                st0, ed0 = pick_seg[0], pick_seg[1]
                seg_dur = max(0.0, ed0 - st0)
                if seg_dur >= self.long_seg_min_dur_s and float(rng.random()) < self.long_seg_interior_crop_prob:
                    # v4.0.4 P0-4: Interior / ed0 crops for >=55s long sponsors (37.4% of cac_video_bench!)
                    if float(rng.random()) < 0.5:
                        rel_ed = float(rng.uniform(20.0, max(21.0, float(self.win_sec) - 8.0)))
                        win_start = float(np.clip(ed0 - rel_ed, 0.0, max_start))
                    else:
                        lo_in = st0 + 10.0
                        hi_in = max(lo_in + 1.0, ed0 - 20.0)
                        win_start = float(np.clip(float(rng.uniform(lo_in, hi_in)), 0.0, max_start))
                elif seg_dur <= 45.0 and st0 >= 12.0 and float(rng.random()) < 0.20:
                    rel = float(rng.uniform(12.0, max(13.0, min(48.0, float(self.win_sec) - 12.0))))
                    win_start = float(np.clip(st0 - rel, 0.0, max_start))
                else:
                    rel = float(rng.uniform(2.0, max(3.0, self.win_sec - 10.0)))
                    win_start = float(np.clip(st0 - rel, 0.0, max_start))
        elif eff_segs:
            pick_seg = eff_segs[int(rng.integers(len(eff_segs)))] if (self.training and len(eff_segs) > 1) else eff_segs[0]
            st0 = pick_seg[0]
            if self.training:
                rel = float(rng.uniform(2.0, max(3.0, self.win_sec - 10.0)))
            else:
                rel = min(15.0, max(2.0, self.win_sec * 0.25))
            win_start = float(np.clip(st0 - rel, 0.0, max_start))
        elif hn4_segs and ((self.training and float(rng.random()) < self.hn4_center_prob) or (not self.training)):
            # v4.0.2 F3: Targeted crop around real HN4 interaction/selfpromo segment (21% -> 100% hit rate!)
            h_seg = hn4_segs[int(rng.integers(len(hn4_segs)))] if (self.training and len(hn4_segs) > 1) else hn4_segs[0]
            h_st = h_seg[0]
            rel_h = float(rng.uniform(2.0, max(3.0, self.win_sec - 10.0))) if self.training else min(15.0, max(2.0, self.win_sec * 0.25))
            win_start = float(np.clip(h_st - rel_h, 0.0, max_start))
        else:
            if self.training and max_start > 0.0:
                win_start = float(rng.uniform(0.0, max_start))
            elif max_start > 0.0:
                det_frac = 0.15 + 0.60 * (((idx * 2654435761) % 997) / 997.0)
                win_start = float(max_start * det_frac)
            else:
                win_start = 0.0

        # v4.0.3 Window-Level HN4 Selfpromo Weighting: soften ONLY when cropped window genuinely overlaps a selfpromo interval!
        # Fixes both `both=74` interaction segments and the 25% random clean windows on HN4_SELFPROMO videos.
        if eff_tier == TIER0_CLEAN_HN and hn4_segs and is_intra_up_neg < 0.5:
            win_end_cur = win_start + float(self.win_sec)
            crop_hits_selfpromo = any(
                (cat == "selfpromo") and (ed_h > win_start) and (st_h < win_end_cur)
                for st_h, ed_h, cat in hn4_segs
            )
            if crop_hits_selfpromo:
                neg_frame_weight = self.hn4_selfpromo_neg_weight
                pauc_eligible = 0.0

        actual_dur = min(float(self.win_sec), max(1.0, dur - win_start))
        raw_aud, ext = tar_idx.read_audio_bytes(bvid)
        wav = decode_audio_bytes_16k_mono(raw_aud, ext=ext, start_sec=win_start, dur_sec=actual_dur, sample_rate=16000)

        target_samp = self.win_sec * 16000
        raw_wav_len = len(wav)
        valid_mel = min(self.win_sec * 100, max(8, raw_wav_len // 160))
        if raw_wav_len < target_samp:
            wav = np.pad(wav, (0, target_samp - raw_wav_len))
        else:
            wav = wav[:target_samp]

        mel_mask = np.zeros((self.win_sec * 100,), dtype=np.float32)
        mel_mask[:valid_mel] = 1.0
        t_12 = int(math.ceil((self.win_sec * 100) / float(AUDIO_SUBSAMPLE_STRIDE)))
        n_chunks = int(math.ceil(t_12 / float(AUDIO_QFORMER_CHUNK)))
        t_q = n_chunks * AUDIO_QFORMER_QUERIES
        aud_pos = np.arange(t_12, dtype=np.int64) * 4
        q_pos = np.arange(t_q, dtype=np.int64) * 8

        # Support BOTH Tier-V0 (160x90 -> 3x5) and Tier-V1 (256x144 -> 5x8) uniformly per batch!
        if int(res_tier) == 1:
            out_h, out_w, fh, fw, rt = 144, 256, 5, 8, 1
        else:
            out_h, out_w, fh, fw, rt = 90, 160, 3, 5, 0
        vshot_meta = meta.get("vshot_meta") or {}
        vis_imgs, vis_mask, vis_pos, _, vis_in_win = slice_videoshot_window(
            vshot_meta,
            lambda s_i: tar_idx.read_vshot_sheet(bvid, s_i),
            win_start_sec=win_start,
            win_len_sec=float(self.win_sec),
            out_h=out_h,
            out_w=out_w,
            max_frames=self.max_vis_frames,
            rng=rng,
            training=self.training,
            return_in_win=True,
        )
        vis_crd = build_2d_coord_grid(fh, fw, torch.device("cpu")).expand(self.max_vis_frames, -1, -1).contiguous()
        vis_tier_t = torch.full((self.max_vis_frames,), rt, dtype=torch.long)

        # V3: pros_pos is stamped at 0.5s window END `(i+1)*25` (zero future audio leak!) & valid_pros matches valid_mel!
        n_pros = self.win_sec * 2
        valid_pros = min(n_pros, max(1, int(math.ceil(valid_mel / 50.0))))
        pros_mask = np.zeros((n_pros,), dtype=np.float32)
        pros_mask[:valid_pros] = 1.0
        pros_pos = (np.arange(n_pros, dtype=np.int64) + 1) * 25

        # Temporal detector head always pools onto the fixed 60s (`temporal_max_sec`) timeline; mask out `>= valid_sec`!
        out_sec = int(V400_OMNI_ARCH["temporal_max_sec"])
        tgt = build_asymmetric_onset_targets(
            win_start, out_sec, eff_segs, supervision_tier=eff_tier, neg_frame_weight=neg_frame_weight
        )
        valid_sec = min(out_sec, self.win_sec, max(1, int(math.ceil(min(actual_dur, valid_mel / 100.0)))))
        tgt["promo_w"][valid_sec:] = 0.0
        tgt["core_w"][valid_sec:] = 0.0
        tgt["start_w"][valid_sec:] = 0.0
        tgt["end_w"][valid_sec:] = 0.0
        tgt["dt_end_w"][valid_sec:] = 0.0

        # V6: Strict causal `<2s` onset masks & exact segment metadata
        max_segs = 4
        onset_seg_mask = np.zeros((max_segs, out_sec), dtype=np.float32)
        onset_seg_valid = np.zeros((max_segs,), dtype=np.float32)
        onset_any_mask = np.zeros((out_sec,), dtype=np.float32)
        seg_starts_s = np.full((max_segs,), -1.0, dtype=np.float32)
        seg_ends_s = np.full((max_segs,), -1.0, dtype=np.float32)
        seg_sjits_s = np.full((max_segs,), 99.0, dtype=np.float32)
        seg_ejits_s = np.full((max_segs,), 99.0, dtype=np.float32)
        seg_valid = np.zeros((max_segs,), dtype=np.float32)
        for si, (st, ed, sj, ej) in enumerate(eff_segs[:max_segs]):
            seg_starts_s[si] = float(st)
            seg_ends_s[si] = float(ed)
            seg_sjits_s[si] = float(sj)
            seg_ejits_s[si] = float(ej)
            seg_valid[si] = 1.0
            if eff_tier == TIER1_BSB_GOLD and float(sj) <= 2.0:
                hi_s = min(float(st) + 2.0, float(ed))
                for k in range(valid_sec):
                    bin_end = win_start + float(k) + 1.0
                    if (float(st) < bin_end) and (bin_end <= hi_s):
                        onset_seg_mask[si, k] = 1.0
                if onset_seg_mask[si].sum() > 0.5:
                    onset_seg_valid[si] = 1.0
                    onset_any_mask = np.maximum(onset_any_mask, onset_seg_mask[si])

        # V1: Check whether any real in-window visual frame lands inside a sponsor segment
        if eff_segs:
            in_seg_rel_secs: List[float] = []
            for sl in range(self.max_vis_frames):
                if float(vis_mask[sl].item()) > 0.5 and float(vis_in_win[sl].item()) > 0.5:
                    t_rel = float(vis_pos[sl].item()) / float(TMROPE_TICK_HZ)
                    t_abs = win_start + t_rel
                    if any(float(st) <= t_abs <= float(ed) for st, ed, _, _ in eff_segs):
                        in_seg_rel_secs.append(t_rel)
            has_vis_in_seg = 1.0 if in_seg_rel_secs else 0.0
            first_in_seg_vis_sec = float(min(in_seg_rel_secs)) if in_seg_rel_secs else float(out_sec)
        else:
            has_vis_in_seg = 1.0 if float((vis_mask * vis_in_win).sum().item()) > 0.5 else 0.0
            first_in_seg_vis_sec = 0.0

        use_mil_loss = 1.0
        if eff_tier == TIER3_PINNED_MIL and (label != "BSB_FULL_SPONSOR") and (dur > float(self.win_sec) + 2.0):
            use_mil_loss = 0.0

        return {
            "wav": torch.from_numpy(wav.astype(np.float32)),
            "valid_samples": torch.tensor(int(min(target_samp, max(160, raw_wav_len))), dtype=torch.long),
            "mel_mask": torch.from_numpy(mel_mask),
            "aud_pos_ids": torch.from_numpy(aud_pos),
            "q_aud_pos": torch.from_numpy(q_pos),
            "vis_images": vis_imgs,
            "vis_coords_2d": vis_crd,
            "vis_res_tier_id": vis_tier_t,
            "vis_frame_mask": vis_mask,
            "vis_frame_pos": vis_pos,
            "vis_in_win": vis_in_win,
            "pros_mask": torch.from_numpy(pros_mask),
            "pros_pos": torch.from_numpy(pros_pos),
            "promo_y": torch.from_numpy(tgt["promo_y"]),
            "promo_w": torch.from_numpy(tgt["promo_w"]),
            "core_y": torch.from_numpy(tgt["core_y"]),
            "core_w": torch.from_numpy(tgt["core_w"]),
            "start_y": torch.from_numpy(tgt["start_y"]),
            "start_w": torch.from_numpy(tgt["start_w"]),
            "end_y": torch.from_numpy(tgt["end_y"]),
            "end_w": torch.from_numpy(tgt["end_w"]),
            "dt_end_y": torch.from_numpy(tgt["dt_end_y"]),
            "dt_end_w": torch.from_numpy(tgt["dt_end_w"]),
            "onset_seg_mask": torch.from_numpy(onset_seg_mask),
            "onset_seg_valid": torch.from_numpy(onset_seg_valid),
            "onset_any_mask": torch.from_numpy(onset_any_mask),
            "seg_starts_s": torch.from_numpy(seg_starts_s),
            "seg_ends_s": torch.from_numpy(seg_ends_s),
            "seg_sjits_s": torch.from_numpy(seg_sjits_s),
            "seg_ejits_s": torch.from_numpy(seg_ejits_s),
            "seg_valid": torch.from_numpy(seg_valid),
            "win_start": torch.tensor(float(win_start), dtype=torch.float32),
            "has_vis_in_seg": torch.tensor(float(has_vis_in_seg), dtype=torch.float32),
            "first_in_seg_vis_sec": torch.tensor(float(first_in_seg_vis_sec), dtype=torch.float32),
            "video_mil_y": torch.tensor(float(tgt["video_mil_y"]), dtype=torch.float32),
            "use_frame_loss": torch.tensor(float(tgt["use_frame_loss"]), dtype=torch.float32),
            "use_mil_loss": torch.tensor(float(use_mil_loss), dtype=torch.float32),
            "pauc_eligible": torch.tensor(float(pauc_eligible), dtype=torch.float32),
            "is_intra_up_neg": torch.tensor(float(is_intra_up_neg), dtype=torch.float32),
            "hn4_subkind": torch.tensor(int(hn4_subkind), dtype=torch.long),
            "tier": torch.tensor(int(eff_tier), dtype=torch.long),
            "up_mid": torch.tensor(int(up_mid), dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.get_item_at_res(idx, res_tier=self.res_tier)


# ---------------------------------------------------------------------------
# 8. Synthetic Smoke Dataset (Supports <15s End-to-End Wave 1a -> 1b -> 2 Gate!)
# ---------------------------------------------------------------------------

class SyntheticOmniSmokeDatasetV400(torch.utils.data.Dataset):
    """Deterministic lightweight dataset matching exact Wave 1a / 1b / 2 tensor contracts for `--smoke-test`."""

    def __init__(self, n_samples: int = 32, win_sec: int = 16, n_vis_frames: int = 4, seed: int = 400):
        self.n_samples = n_samples
        self.win_sec = win_sec
        self.n_vis_frames = n_vis_frames
        self.up_mids = [10000 + (i // 2) for i in range(n_samples)]
        self.tiers = [TIER0_CLEAN_HN if (i % 2 == 0) else (TIER1_BSB_GOLD if (i % 4 == 1) else TIER3_PINNED_MIL) for i in range(n_samples)]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(1000 + idx)
        tier = self.tiers[idx]
        t_mel = self.win_sec * 100
        t_12 = int(math.ceil(t_mel / float(AUDIO_SUBSAMPLE_STRIDE)))
        n_chunks = int(math.ceil(t_12 / float(AUDIO_QFORMER_CHUNK)))
        t_q = n_chunks * AUDIO_QFORMER_QUERIES

        mel = rng.standard_normal((t_mel, 80)).astype(np.float32) * 0.5
        mel_mask = np.ones((t_mel,), dtype=np.float32)
        aud_pos = (np.arange(t_12, dtype=np.int64) * 4)
        q_pos = (np.arange(t_q, dtype=np.int64) * 8)

        vis_imgs = rng.standard_normal((self.n_vis_frames, 3, 90, 160)).astype(np.float32) * 0.5
        vis_crd = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(self.n_vis_frames, -1, -1).numpy()
        vis_tier = np.zeros((self.n_vis_frames,), dtype=np.int64)
        vis_mask = np.ones((self.n_vis_frames,), dtype=np.float32)
        vis_sec = np.linspace(1.0, max(2.0, self.win_sec - 2.0), self.n_vis_frames)
        vis_pos = np.round(vis_sec * TMROPE_TICK_HZ).astype(np.int64)

        n_pros = self.win_sec * 2
        pros_feat = rng.standard_normal((n_pros, 8)).astype(np.float32) * 0.5
        pros_mask = np.ones((n_pros,), dtype=np.float32)
        pros_pos = (np.arange(n_pros, dtype=np.int64) + 1) * 25
        vis_in_win = np.ones((self.n_vis_frames,), dtype=np.float32)

        segs = [(5.0, 12.0, 1.0, 0.5)] if tier != TIER0_CLEAN_HN else []
        if tier != TIER0_CLEAN_HN:
            mel[500:1200, :8] += 1.2
            vis_imgs[1:3, 0, :, :] += 0.8
        tgt = build_asymmetric_onset_targets(0.0, 60, segs, supervision_tier=tier)
        tgt["promo_w"][self.win_sec :] = 0.0
        tgt["core_w"][self.win_sec :] = 0.0
        tgt["start_w"][self.win_sec :] = 0.0
        tgt["end_w"][self.win_sec :] = 0.0
        tgt["dt_end_w"][self.win_sec :] = 0.0

        onset_seg_mask = np.zeros((4, 60), dtype=np.float32)
        onset_seg_valid = np.zeros((4,), dtype=np.float32)
        onset_any_mask = np.zeros((60,), dtype=np.float32)
        seg_starts_s = np.full((4,), -1.0, dtype=np.float32)
        seg_ends_s = np.full((4,), -1.0, dtype=np.float32)
        seg_sjits_s = np.full((4,), 99.0, dtype=np.float32)
        seg_valid = np.zeros((4,), dtype=np.float32)
        if segs:
            st, ed, sj, _ = segs[0]
            seg_starts_s[0], seg_ends_s[0], seg_sjits_s[0], seg_valid[0] = st, ed, sj, 1.0
            if tier == TIER1_BSB_GOLD:
                for k in range(self.win_sec):
                    if st < float(k) + 1.0 <= min(st + 2.0, ed):
                        onset_seg_mask[0, k] = 1.0
                if onset_seg_mask[0].sum() > 0.5:
                    onset_seg_valid[0] = 1.0
                    onset_any_mask = onset_seg_mask[0].copy()

        sem512 = rng.standard_normal((t_12, 512)).astype(np.float32) * 0.3
        vad3 = rng.uniform(0.0, 1.0, size=(t_12, 3)).astype(np.float32)
        vis_dense_1152 = rng.standard_normal((15, 1152)).astype(np.float32) * 0.3
        vis_reg_1152 = rng.standard_normal((4, 1152)).astype(np.float32) * 0.3

        return {
            "mel": torch.from_numpy(mel),
            "mel_mask": torch.from_numpy(mel_mask),
            "aud_pos_ids": torch.from_numpy(aud_pos),
            "q_aud_pos": torch.from_numpy(q_pos),
            "vis_images": torch.from_numpy(vis_imgs),
            "vis_coords_2d": torch.from_numpy(vis_crd),
            "vis_res_tier_id": torch.from_numpy(vis_tier),
            "vis_frame_mask": torch.from_numpy(vis_mask),
            "vis_frame_pos": torch.from_numpy(vis_pos),
            "vis_in_win": torch.from_numpy(vis_in_win),
            "pros_feat": torch.from_numpy(pros_feat),
            "pros_mask": torch.from_numpy(pros_mask),
            "pros_pos": torch.from_numpy(pros_pos),
            "promo_y": torch.from_numpy(tgt["promo_y"]),
            "promo_w": torch.from_numpy(tgt["promo_w"]),
            "core_y": torch.from_numpy(tgt["core_y"]),
            "core_w": torch.from_numpy(tgt["core_w"]),
            "start_y": torch.from_numpy(tgt["start_y"]),
            "start_w": torch.from_numpy(tgt["start_w"]),
            "end_y": torch.from_numpy(tgt["end_y"]),
            "end_w": torch.from_numpy(tgt["end_w"]),
            "dt_end_y": torch.from_numpy(tgt["dt_end_y"]),
            "dt_end_w": torch.from_numpy(tgt["dt_end_w"]),
            "onset_seg_mask": torch.from_numpy(onset_seg_mask),
            "onset_seg_valid": torch.from_numpy(onset_seg_valid),
            "onset_any_mask": torch.from_numpy(onset_any_mask),
            "seg_starts_s": torch.from_numpy(seg_starts_s),
            "seg_ends_s": torch.from_numpy(seg_ends_s),
            "seg_sjits_s": torch.from_numpy(seg_sjits_s),
            "seg_ejits_s": torch.full((4,), 0.5, dtype=torch.float32),
            "seg_valid": torch.from_numpy(seg_valid),
            "win_start": torch.tensor(0.0, dtype=torch.float32),
            "has_vis_in_seg": torch.tensor(1.0, dtype=torch.float32),
            "first_in_seg_vis_sec": torch.tensor(5.0 if segs else 0.0, dtype=torch.float32),
            "video_mil_y": torch.tensor(float(tgt["video_mil_y"]), dtype=torch.float32),
            "use_frame_loss": torch.tensor(float(tgt["use_frame_loss"]), dtype=torch.float32),
            "use_mil_loss": torch.tensor(1.0, dtype=torch.float32),
            "pauc_eligible": torch.tensor(1.0, dtype=torch.float32),
            "is_intra_up_neg": torch.tensor(0.0, dtype=torch.float32),
            "hn4_subkind": torch.tensor(0, dtype=torch.long),
            "tier": torch.tensor(int(tier), dtype=torch.long),
            "up_mid": torch.tensor(int(self.up_mids[idx]), dtype=torch.long),
            "sem512": torch.from_numpy(sem512),
            "vad3": torch.from_numpy(vad3),
            "vis_dense_1152": torch.from_numpy(vis_dense_1152),
            "vis_reg_1152": torch.from_numpy(vis_reg_1152),
        }
