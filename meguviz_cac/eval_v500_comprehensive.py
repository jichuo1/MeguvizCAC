# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 ("OmniPrism-V5") Comprehensive Release & Parity Evaluator.

Layer-3 DAG-pure evaluator (imports `v500_omni_spec`, `v500_omni_model`,
`v500_firewall_and_data`, and `tensorleap_backbone` only; never imports the
trainer). Verifies an exported `18`-file `DEFLATE-9` bootable bundle against all
immutable v5.0.0 shipping gates:
  - Counted-writer safe unzip (`<= 85.00 MiB`, `<= 20:1` ratio >= 1 MiB, zero
    path traversal / symlinks, exact `18`-file allowlist, `ZERO U4`, full
    tensor finiteness, `0` FP16 subnormal scales).
  - Atomic `/tmp/cacbench_ro` read-only staging (`.tmp.<pid> -> os.replace`)
    and summary-key-only verification (`passed_all_veto_gates`, `core_all_ai`;
    never reads, samples, or prints raw benchmark comment texts).
  - Dual PyTorch vs fresh-ORT parity across `fp32`, `fp16_mixed`, and
    `dyn_int8_tier_a` rehydration (`Forb(21)==={}`, `Where===0`,
    `Cast(to=INT64)===0`, `max_rank<=4`, `P1<1e-5`, `F6_u32_xor===0`,
    `CBM R00..R05` pre-fusion `u32_xor===0`, Live `(0,0)` `causal_diff===0.0`,
    and direct exported `meta_v500_triad.bin` `drift0===0.0` + `Q11` fallback).
  - URL/BV-stripped template-deduped `Q3` EVT, 3-State/2-State Viterbi
    (`min_dur_s=5`, `sponsor_ignore` exemption), strict causal
    `onset_{2s,2.64s,5s,10s}`, `Event-F1@0.5`, `Median TTD`, `pos_oog_fp`,
    `steal_gt3s`, UP-clustered paired bootstrap, and 1T CPU latency.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import time
import unicodedata
import zipfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from . import tensorleap_backbone as _tl_bb  # noqa: F401 - Layer-3 contract check
from .v500_firewall_and_data import (
    SyntheticOmniSmokeDatasetV500,
    SyntheticTextSmokeDatasetV500,
    TarShardIndexV500,
    TextCommentDatasetV500,
    OmniWindowDatasetV500,
    collate_omni_v500,
    collate_text_v500,
    load_splits_json_v500,
    load_v320_jsonl_gz,
)
from .v500_omni_model import (
    MeguvizOmniV500Model,
    OmniMetaV500Head,
    _AudExportWrap,
    _OmniTempExportWrap,
    _R0ExportWrap,
    _Sys2ExportWrap,
    _TextExportWrap,
    _VisExportWrap,
    export_v500_bootable_bundle,
    rehydrate_v500_onnx,
)
from .v500_omni_spec import (
    BOOTABLE_FILE_ALLOWLIST_V500,
    BOOTABLE_FILE_RAW_CAPS_V500,
    CBM_V5_14D,
    CODEC_ID_TO_NAME,
    FP16_MIN_NORMAL,
    MAX_PLUGIN_ZIP_BYTES,
    MAX_ZIP_ENTRY_RATIO_1MIB,
    NON_MGVZ_OVERHEAD_MIB,
    OPT2_D9_MAX_MIB,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    Crf3ConfigV5,
    IvapLutF32,
    V500OmniConfig,
    unpack_mgvz12a_v21,
    validate_v500_onnx_graph,
)
from . import v500_firewall_and_data as _fw_data
from . import v500_omni_model as _omni_model_mod
from . import v500_omni_spec as _omni_spec_mod

_BANNED_CODEC_IDS: frozenset[int] = frozenset({7, 8, 9, 10})
_BANNED_CODEC_NAMES: frozenset[str] = frozenset({"u4", "nf4", "any4", "u3", "w4"})
_TEMPLATE_URL_RE = re.compile(r"https?://\S+|www\.\S+|b23\.tv/\S+", re.IGNORECASE)
_TEMPLATE_VID_RE = re.compile(r"\b(?:BV[0-9A-Za-z]{10}|av\d{1,12})\b", re.IGNORECASE)
_TEMPLATE_WS_RE = re.compile(r"\s+")
_REQUIRED_SUMMARY_KEYS: Tuple[str, ...] = ("passed_all_veto_gates", "core_all_ai")
_V500_TEXT_SKEL = "v500_text_fp32.skel.onnx"
_V500_R0_SKEL = "v500_r0_fp32.skel.onnx"
_V500_AUD_SKEL = "v500_aud_fp32.skel.onnx"
_V500_VIS_SKEL = "v500_vis_fp32.skel.onnx"
_V500_OMNI_SKEL = "v500_omni_temp_fp32.skel.onnx"
_V500_SYS2_SKEL = "v500_sys2_fp32.skel.onnx"


def _canonical_q3_key(text: str) -> str:
    fn = getattr(_omni_spec_mod, "canonical_q3_template_key_v500", None)
    if callable(fn):
        return str(fn(text))
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = _TEMPLATE_URL_RE.sub("<url>", t)
    t = _TEMPLATE_VID_RE.sub("<vid>", t)
    t = _TEMPLATE_WS_RE.sub(" ", t).strip().lower()
    return hashlib.blake2b(t[:96].encode("utf-8"), digest_size=12).hexdigest()


def _canonical_vid_sys1(
    promo_logit_1hz: torch.Tensor,
    valid_1hz: Optional[torch.Tensor],
    video_mil_logit: torch.Tensor,
) -> torch.Tensor:
    fn = getattr(_omni_model_mod, "compute_canonical_vid_sys1_v500", None)
    if callable(fn):
        return fn(promo_logit_1hz, valid_1hz, video_mil_logit)
    p = promo_logit_1hz.float()
    if valid_1hz is not None:
        m = valid_1hz.to(device=p.device, dtype=torch.bool)
        if m.shape == p.shape:
            has_any = m.any(dim=-1, keepdim=True).to(dtype=p.dtype).squeeze(-1)
            masked = p.masked_fill(~m, -1e4)
            p_max = masked.amax(dim=-1)
            raw_max = p.amax(dim=-1)
            p_max = p_max * has_any + raw_max * (1.0 - has_any)
        else:
            p_max = p.amax(dim=-1)
    else:
        p_max = p.amax(dim=-1)
    return 0.5 * p_max + 0.5 * video_mil_logit.float().reshape(-1)


def _get_peak_rss_mib() -> Optional[float]:
    try:
        import resource  # type: ignore[import-not-found]
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return round(rss / (1024.0 * 1024.0), 2)
        return round(rss / 1024.0, 2)
    except Exception:
        pass
    try:
        import psutil  # type: ignore[import-not-found]
        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _derive_up_group_key(batch: Mapping[str, Any], idx: int) -> Any:
    for key in ("up_mid", "up_id", "up_hmac16"):
        if key not in batch:
            continue
        val = batch[key]
        if isinstance(val, torch.Tensor):
            elem = val[idx].item()
            if isinstance(elem, (int, float)):
                iv = int(elem)
                if iv >= 0:
                    return iv
        elif isinstance(val, (list, tuple)) and idx < len(val):
            elem = val[idx]
            if isinstance(elem, (bytes, bytearray)):
                if elem:
                    return elem.hex()
            elif elem is not None:
                s = str(elem).strip()
                if s and s != "-1":
                    return s
    return -1


def _load_vid_id_set(path: Optional[Union[str, Path]]) -> Optional[Set[str]]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    import gzip as _gzip
    op = _gzip.open if p.name.endswith(".gz") else open
    out: Set[str] = set()
    name_l = p.name.lower()
    if name_l.endswith(".json") or name_l.endswith(".json.gz"):
        with op(p, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for x in data:
                if isinstance(x, str) and x.strip():
                    out.add(x.strip())
                elif isinstance(x, Mapping):
                    vid = x.get("video_id") or x.get("bvid")
                    if vid:
                        out.add(str(vid).strip())
        elif isinstance(data, Mapping):
            for k in ("video_ids", "train_vids", "t_tr_vids", "bvids"):
                seq = data.get(k)
                if isinstance(seq, list):
                    out.update(str(x).strip() for x in seq if x)
            if not out:
                out.update(str(k).strip() for k in data.keys() if k)
    elif name_l.endswith(".jsonl") or name_l.endswith(".jsonl.gz"):
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if isinstance(obj, Mapping):
                    vid = obj.get("video_id") or obj.get("bvid")
                    if vid:
                        out.add(str(vid).strip())
    else:
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    out.add(s)
    return out


def _canon_vid_str(raw: Any) -> str:
    fn = getattr(_fw_data, "canonicalize_bvid", None)
    if callable(fn):
        try:
            return str(fn(str(raw or ""))).strip()
        except Exception:
            pass
    return str(raw or "").strip()


def _parse_crf3_mode_dict(manifest: Mapping[str, Any], key: str, default_thr: float) -> Dict[str, Any]:
    blk = manifest.get(key)
    out: Dict[str, Any] = {
        "thr": float(default_thr),
        "alpha_core": 0.0,
        "c_01": 2.0,
        "c_12": 2.5,
        "c_02": 4.0,
        "c_20": 4.0,
        "gap_merge_s": 4,
        "min_dur_s": 5,
        "beta_sys2": 0.0,
        "beta_def": 0.0,
        "source": f"default_{key}",
    }
    if isinstance(blk, Mapping):
        if "params" in blk and isinstance(blk["params"], Mapping):
            blk = blk["params"]
        for fk in ("thr", "alpha_core", "c_01", "c_12", "c_02", "c_20", "beta_sys2", "beta_def"):
            if blk.get(fk) is not None:
                try:
                    fv = float(blk[fk])
                    if math.isfinite(fv):
                        out[fk] = fv
                except (TypeError, ValueError):
                    pass
        if blk.get("z_thr") is not None and blk.get("thr") is None:
            try:
                fv = float(blk["z_thr"])
                if math.isfinite(fv):
                    out["thr"] = fv
            except (TypeError, ValueError):
                pass
        for ik in ("gap_merge_s", "min_dur_s"):
            if blk.get(ik) is not None:
                try:
                    out[ik] = max(1, int(round(float(blk[ik]))))
                except (TypeError, ValueError):
                    pass
        out["source"] = f"manifest.{key}"
    elif isinstance(blk, (bytes, bytearray)) and len(blk) >= 196:
        try:
            cfg_c = Crf3ConfigV5.from_bytes(bytes(blk))
            if hasattr(cfg_c, "to_dict"):
                d = cfg_c.to_dict()
                if isinstance(d, Mapping):
                    out.update({k: d[k] for k in out if k in d and d[k] is not None})
                    out["source"] = f"manifest.{key}.bytes"
        except Exception:
            pass
    return out


def _load_ivap_lut_from_manifest(manifest: Mapping[str, Any]) -> Optional[IvapLutF32]:
    for k in ("ivap_f32_b64", "ivap", "ivap_f32", "ivap_lut_f32", "ivap_b64", "ivap_hex"):
        if k not in manifest:
            continue
        v = manifest[k]
        if isinstance(v, Mapping):
            if all(x in v for x in ("knots_x", "p0", "p1")):
                kx = np.asarray(v["knots_x"], dtype=np.float32)
                p0 = np.asarray(v["p0"], dtype=np.float32)
                p1 = np.asarray(v["p1"], dtype=np.float32)
                if kx.size == 256 and p0.size == 256 and p1.size == 256:
                    return IvapLutF32(knots_x=kx, p0=p0, p1=p1)
            for sk in ("b64", "lut_b64", "ivap_b64"):
                if isinstance(v.get(sk), str):
                    try:
                        raw = base64.b64decode(v[sk])
                        if len(raw) == 3072:
                            return IvapLutF32.from_bytes(raw)
                    except Exception:
                        pass
            for sk in ("hex", "lut_hex", "ivap_hex"):
                if isinstance(v.get(sk), str):
                    try:
                        raw = bytes.fromhex(v[sk])
                        if len(raw) == 3072:
                            return IvapLutF32.from_bytes(raw)
                    except Exception:
                        pass
        elif isinstance(v, str):
            try:
                raw = bytes.fromhex(v) if len(v) == 6144 else base64.b64decode(v)
                if len(raw) == 3072:
                    return IvapLutF32.from_bytes(raw)
            except Exception:
                pass
    return None


def _eval_ivap_mid_np(z_bin: np.ndarray, lut: IvapLutF32) -> np.ndarray:
    zb = np.asarray(z_bin, dtype=np.float64)
    kx = np.asarray(lut.knots_x, dtype=np.float64)
    p0 = np.interp(zb, kx, np.asarray(lut.p0, dtype=np.float64))
    p1 = np.interp(zb, kx, np.asarray(lut.p1, dtype=np.float64))
    denom = np.maximum(1.0 - p0 + p1, 1e-8)
    return np.clip(p1 / denom, 0.0, 1.0)


def _slice_text_batch_to_bucket(
    batch: Mapping[str, torch.Tensor],
    max_len: int,
    *,
    fixed_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice padded text batch down to the smallest dynamic bucket covering active tokens (P1-safe)."""
    cur_l = int(batch["token_ids"].shape[1])
    if fixed_len is not None and fixed_len > 0:
        b_len = min(cur_l, int(fixed_len))
    else:
        eff_max = min(cur_l, int(max_len))
        max_tok = max(1, int(batch["attn_mask"].sum(dim=-1).max().item()))
        buckets = tuple(b for b in (64, 128, 256, 512) if b <= eff_max)
        b_len = next((b for b in buckets if b >= max_tok), eff_max)
    return (
        batch["token_ids"][:, :b_len],
        batch["attn_mask"][:, :b_len],
        batch["eg_ids"][:, :, :b_len],
        batch["tok_side20"][:, :b_len, :],
    )


def _extract_cal_params(cal_obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(cal_obj, Mapping):
        return None
    mode = str(cal_obj.get("mode") or "")
    if mode in ("v240_3zone_monotonic", "monotonic_lut") and isinstance(cal_obj.get("lut_z"), Sequence) and isinstance(cal_obj.get("lut_p"), Sequence):
        lz = [float(v) for v in cal_obj["lut_z"]]
        lp = [float(v) for v in cal_obj["lut_p"]]
        if len(lz) >= 2 and len(lz) == len(lp):
            out: Dict[str, Any] = {"mode": mode, "lut_z": lz, "lut_p": lp}
            p_sub = cal_obj.get("params") if isinstance(cal_obj.get("params"), Mapping) else cal_obj
            for k in ("z_thr", "s_lo", "s_mid", "s_hi", "w_mid"):
                if k in p_sub and p_sub[k] is not None:
                    out[k] = float(p_sub[k])
            return out
    p = cal_obj.get("params") if isinstance(cal_obj.get("params"), Mapping) else cal_obj
    req = ("z_thr", "s_lo", "s_mid", "s_hi", "w_mid")
    if all(k in p and p[k] is not None for k in req):
        return {k: float(p[k]) for k in req}
    return None


def _apply_promo_cal_np(z_pr: np.ndarray, cal_promo: Optional[Mapping[str, Any]]) -> np.ndarray:
    zp = np.asarray(z_pr, dtype=np.float64)
    if isinstance(cal_promo, Mapping):
        if str(cal_promo.get("mode") or "") in ("v240_3zone_monotonic", "monotonic_lut") and isinstance(cal_promo.get("lut_z"), Sequence) and isinstance(cal_promo.get("lut_p"), Sequence):
            kz = np.asarray(cal_promo["lut_z"], dtype=np.float64)
            kp = np.asarray(cal_promo["lut_p"], dtype=np.float64)
            if kz.size >= 2 and kz.size == kp.size:
                return np.clip(np.interp(zp, kz, kp), 0.0, 1.0)
        t_pr = cal_promo.get("temp_promo", cal_promo.get("temp"))
        b_pr = cal_promo.get("bias_promo", cal_promo.get("bias", 0.0))
        if t_pr is not None:
            t_eff = max(0.05, float(t_pr))
            return 1.0 / (1.0 + np.exp(-np.clip((zp + float(b_pr)) / t_eff, -30.0, 30.0)))
    return 1.0 / (1.0 + np.exp(-np.clip(zp, -30.0, 30.0)))


def _apply_ebah_np(
    model_cpu: Optional[MeguvizOmniV500Model],
    key: str,
    z_r0: np.ndarray,
    z_deep: np.ndarray,
    params_fallback: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Bit-identical FP32 post-skeleton EBAHFusionV500 arbitration shared across CUDA & ONNX (supports standalone manifest params)."""
    if model_cpu is not None and hasattr(model_cpu, "b0_r0") and key in model_cpu.b0_r0:
        eba_mod = model_cpu.b0_r0[key]
        dev = next(eba_mod.parameters()).device
        with torch.no_grad():
            a_t = torch.from_numpy(np.asarray(z_r0, dtype=np.float32)).to(dev)
            b_t = torch.from_numpy(np.asarray(z_deep, dtype=np.float32)).to(dev)
            out = eba_mod(a_t, b_t)  # type: ignore[operator]
            return out.detach().cpu().numpy().astype(np.float64).reshape(-1)
    if isinstance(params_fallback, Mapping) and "r_raw" in params_fallback:
        a = np.asarray(z_r0, dtype=np.float32).reshape(-1)
        b = np.asarray(z_deep, dtype=np.float32).reshape(-1)
        r_raw = float(params_fallback.get("r_raw", -30.0))
        theta = float(min(1.25, max(0.75, float(params_fallback.get("theta", 1.0)))))
        bias = float(params_fallback.get("bias", 0.0))
        mp = float(min(1.80, max(0.25, float(params_fallback.get("m_pos", 1.2)))))
        mn = float(min(1.80, max(0.25, float(params_fallback.get("m_neg", 1.2)))))
        w_r0 = np.float32(0.22 / (1.0 + math.exp(-max(-40.0, min(40.0, r_raw)))))
        lin = np.float32(theta) * b + w_r0 * a + np.float32(bias)
        out_np = np.minimum(b + np.float32(mp), np.maximum(b - np.float32(mn), lin))
        return out_np.astype(np.float64).reshape(-1)
    return np.asarray(z_deep, dtype=np.float64)


def _tokenize_with_byte_fallback_offsets_v500(tok_o: Any, clean_text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Match `_encode_head_tail_side20_v500` token IDs and char offsets (incl. UTF-8 byte fallback)."""
    raw_ids, raw_offs = tok_o.encode_with_offsets(clean_text)
    unk_id = getattr(tok_o, "unk_id", -1)
    byte_off = getattr(tok_o, "byte_offset", None)
    if byte_off is None or unk_id < 0:
        return [int(x) for x in raw_ids], [(int(a), int(b)) for a, b in raw_offs]
    out_ids: List[int] = []
    out_offs: List[Tuple[int, int]] = []
    for tid, (a, b) in zip(raw_ids, raw_offs):
        ti = int(tid)
        ai, bi = int(a), int(b)
        if ti == int(unk_id) and 0 <= ai < bi <= len(clean_text):
            raw_b = clean_text[ai:bi].encode("utf-8", errors="replace")
            for bv in raw_b:
                out_ids.append(int(byte_off) + int(bv))
                out_offs.append((ai, bi))
        else:
            out_ids.append(ti)
            out_offs.append((ai, bi))
    return out_ids, out_offs


def _map_span_ai_to_peak_rel_v500(
    span_ai: np.ndarray,
    mask_np: np.ndarray,
    sub_offs_batch: Sequence[Optional[Tuple[int, List[Tuple[int, int]]]]],
) -> np.ndarray:
    """Map R0 `tok_span_ai` argmax indices back to true clean_text relative char position `[0.0, 1.0]`."""
    bs_p = int(span_ai.shape[0])
    out_p = np.full((bs_p,), float("nan"), dtype=np.float64)
    for bi in range(bs_p):
        vlen = int(np.sum(mask_np[bi] > 0.5))
        if vlen < 2:
            continue
        # Exclude [CLS] (0) & [SEP] (vlen-1) so boundary tokens never steal A3 peak argmax!
        pk_i = (1 + int(np.argmax(span_ai[bi, 1 : vlen - 1]))) if vlen > 2 else int(np.argmax(span_ai[bi, :vlen]))
        meta = sub_offs_batch[bi] if bi < len(sub_offs_batch) else None
        if meta is not None:
            clen_i, sub_offs_i = meta
            if clen_i > 0 and sub_offs_i:
                ti_sub = max(0, min(len(sub_offs_i) - 1, pk_i - 1))
                a_c, b_c = sub_offs_i[ti_sub]
                out_p[bi] = min(1.0, max(0.0, float(0.5 * (float(a_c) + float(b_c))) / float(max(1, clen_i))))
                continue
        out_p[bi] = min(1.0, max(0.0, float(pk_i) / float(max(1, vlen - 1))))
    return out_p


def _select_3zone_or_head_tail_indices_v500(
    n_raw: int,
    budget: int,
    *,
    r0_ai_peak_rel: Optional[float] = None,
) -> List[int]:
    """Mirror `_encode_head_tail_side20_v500` foveated 3-zone (or head/tail) index selection."""
    if n_raw <= budget:
        return list(range(n_raw))
    sel3_fn = getattr(_fw_data, "select_foveated_3zone_indices_v500", None)
    if budget >= 16 and callable(sel3_fn):
        h_n = max(1, int(round(budget * 224.0 / 510.0)))
        m_n = max(1, int(round(budget * 160.0 / 510.0)))
        t_n = max(1, budget - h_n - m_n)
        return [
            int(j)
            for j in sel3_fn(
                n_raw, max_len=budget, head_len=h_n, mid_len=m_n, tail_len=t_n, r0_ai_peak_rel=r0_ai_peak_rel
            )
        ]
    h_n = (budget + 1) // 2
    t_n = budget - h_n
    return (list(range(h_n)) + list(range(n_raw - t_n, n_raw))) if t_n > 0 else list(range(h_n))


def compute_r0_focal_peak_rel_v500(
    clean_texts: Sequence[str],
    *,
    vocab_path: Optional[Union[str, Path]] = None,
    max_len: int = 512,
    r0_max_len: int = 1024,
    min_chars: int = 260,
    engram_prime_mod: int = 16381,
    model_r0: Optional[nn.Module] = None,
    sess_r0: Any = None,
    r0_inp_names: Optional[Set[str]] = None,
    device: Optional[torch.device] = None,
    packed_peak_rel: Optional[np.ndarray] = None,
    batch_size: int = 64,
    return_stats: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, int]]:
    """Unified [ARB-4] untruncated `L<=1024` R0 focal-peak scanner (CUDA === ONNX === m3b === cal_cert).

    Reuses `packed_peak_rel` for comments fitting within `max_len - 2` tokens, and runs an
    untruncated `L <= r0_max_len` R0 pass strictly on focal candidates (`len(ct) >= min_chars`
    AND `n_raw > max_len - 2`, typically `<2%` of traffic) so late-inserted AI spans beyond
    token 510 are never missed by 3-zone truncation.
    """
    n = len(clean_texts)
    out = (
        np.asarray(packed_peak_rel, dtype=np.float64).copy()
        if (packed_peak_rel is not None and len(packed_peak_rel) == n)
        else np.full((n,), float("nan"), dtype=np.float64)
    )
    if n == 0 or (model_r0 is None and sess_r0 is None):
        return (out, 0) if return_stats else out
    tok_fn = getattr(_fw_data, "_load_v500_tokenizer", None)
    engram_fn = getattr(_fw_data, "compute_engram_ids_v500", None)
    tok_o = tok_fn(vocab_path) if (callable(tok_fn) and vocab_path is not None) else None
    if tok_o is None or not callable(engram_fn):
        return (out, 0) if return_stats else out

    # Respect static sequence length if an older non-dynamic ONNX R0 session is ever supplied.
    eff_r0_max = int(r0_max_len)
    inp_names = set(r0_inp_names) if r0_inp_names is not None else set()
    if sess_r0 is not None:
        inps_info = sess_r0.get_inputs()
        if not inp_names:
            inp_names = {i.name for i in inps_info}
        for ii in inps_info:
            if ii.name == "token_ids" and len(ii.shape) > 1 and isinstance(ii.shape[1], int) and ii.shape[1] > 0:
                eff_r0_max = min(eff_r0_max, int(ii.shape[1]))
    doc_budget = max(0, int(max_len) - 2)
    r0_budget = max(0, eff_r0_max - 2)
    if r0_budget <= doc_budget:
        return (out, 0) if return_stats else out

    pad_id = int(getattr(tok_o, "pad_id", 0))
    bos_id = int(getattr(tok_o, "bos_id", 1))
    eos_id = int(getattr(tok_o, "eos_id", 2))

    cands: List[Tuple[int, int, List[int], List[Tuple[int, int]]]] = []
    for i, raw_ct in enumerate(clean_texts):
        ct = str(raw_ct or "")
        clen = len(ct)
        if clen < int(min_chars):
            continue
        t_ids_raw, t_offs_raw = _tokenize_with_byte_fallback_offsets_v500(tok_o, ct)
        n_raw = len(t_ids_raw)
        if n_raw <= doc_budget:
            continue
        k_idx = _select_3zone_or_head_tail_indices_v500(n_raw, r0_budget)
        sub_ids = [t_ids_raw[j] for j in k_idx]
        sub_offs = [t_offs_raw[j] for j in k_idx]
        cands.append((i, clen, sub_ids, sub_offs))

    if not cands:
        return (out, 0) if return_stats else out

    bs_step = max(1, int(batch_size))
    ev_dev = device if device is not None else torch.device("cpu")
    for st in range(0, len(cands), bs_step):
        chunk = cands[st : st + bs_step]
        max_l = max(len(x[2]) + 2 for x in chunk)
        b_len = min(eff_r0_max, max(64, ((max_l + 63) // 64) * 64))
        b_sz = len(chunk)
        t_ids_t = torch.full((b_sz, b_len), pad_id, dtype=torch.int32)
        t_msk_t = torch.zeros((b_sz, b_len), dtype=torch.float32)
        sub_meta: List[Optional[Tuple[int, List[Tuple[int, int]]]]] = []
        for bi, (_orig_i, clen_i, s_ids, s_offs) in enumerate(chunk):
            seq = [bos_id] + s_ids[: b_len - 2] + [eos_id]
            sl = len(seq)
            t_ids_t[bi, :sl] = torch.tensor(seq, dtype=torch.int32)
            t_msk_t[bi, :sl] = 1.0
            sub_meta.append((clen_i, s_offs[: max(0, sl - 2)]))
        eg_ids_t = engram_fn(t_ids_t, vocab_mod=int(engram_prime_mod)).to(dtype=torch.int32)

        if sess_r0 is not None:
            feeds: Dict[str, np.ndarray] = {
                "token_ids": np.ascontiguousarray(t_ids_t.numpy(), dtype=np.int32),
                "attn_mask": np.ascontiguousarray(t_msk_t.numpy(), dtype=np.float32),
            }
            if "eg_ids" in inp_names:
                feeds["eg_ids"] = np.ascontiguousarray(eg_ids_t.numpy(), dtype=np.int32)
            r0_o = sess_r0.run(None, feeds)
            if len(r0_o) < 3:
                break
            span_np = np.asarray(r0_o[2], dtype=np.float64)
        else:
            assert model_r0 is not None
            with torch.no_grad():
                r0_o = model_r0(
                    t_ids_t.to(ev_dev, dtype=torch.int32),
                    t_msk_t.to(ev_dev, dtype=torch.float32),
                    eg_ids_t.to(ev_dev, dtype=torch.int32),
                    return_full=True,
                )
            if len(r0_o) < 3:
                break
            span_np = r0_o[2].detach().cpu().numpy().astype(np.float64)

        pk_chunk = _map_span_ai_to_peak_rel_v500(span_np, t_msk_t.numpy(), sub_meta)
        for bi, (orig_i, _cl, _si, _so) in enumerate(chunk):
            if math.isfinite(float(pk_chunk[bi])):
                out[orig_i] = float(pk_chunk[bi])

    return (out, len(cands)) if return_stats else out


def _select_focal_window_v500(clean_text: str, win_c: int = 160, r0_peak_rel: Optional[float] = None) -> str:
    """Native DAG-pure v500 focal window selector (R0 neural peak with center fallback, CUDA==ONNX)."""
    n = len(clean_text)
    if n <= win_c:
        return clean_text.strip()
    if r0_peak_rel is not None and math.isfinite(float(r0_peak_rel)):
        center = int(round(float(min(1.0, max(0.0, float(r0_peak_rel)))) * n))
        fs = max(0, min(n - win_c, center - win_c // 2))
        return clean_text[fs : min(n, fs + win_c)].strip()
    mid_s = max(0, (n - win_c) // 2)
    return clean_text[mid_s : mid_s + win_c].strip()


def _apply_focal_blend_v500(
    z_doc: float,
    z_f: float,
    text_len: int,
    z_thr_raw: float,
    fr: Mapping[str, Any],
) -> Optional[float]:
    """Conservative smooth-ramp focal blend (zero E1 step jump, CUDA==ONNX bit-identical)."""
    min_c = int(fr.get("min_chars", 260))
    ramp_c = max(1, int(fr.get("ramp_chars", 60)))
    blend_w = float(fr.get("blend_w", 0.45))
    z_gate = float(fr.get("focal_gate", float(z_thr_raw) + float(fr.get("z_gate_margin", 0.35))))
    if z_f < z_gate or z_f <= z_doc or text_len < min_c:
        return None
    ramp = min(1.0, max(0.0, float(text_len - min_c) / float(ramp_c)))
    w_eff = blend_w * (0.25 + 0.75 * ramp)
    return float(w_eff * z_f + (1.0 - w_eff) * z_doc)


# ---------------------------------------------------------------------------
# 1. Atomic Read-Only Staging & Summary-Key-Only Verification (L15 / L16)
# ---------------------------------------------------------------------------

def atomic_stage_readonly_dir(
    src_dir: Union[str, Path],
    dst_dir: Union[str, Path] = "/tmp/cacbench_ro",
) -> Path:
    """Atomically copy `src_dir` into `dst_dir` using temp sibling + `os.replace`.

    Safe for concurrent evaluator processes (never exposes a partially copied
    destination tree). Never reads or logs raw file contents.
    """
    src = Path(src_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Staging source directory not found: {src}")
    dst = Path(dst_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}.{time.time_ns()}"
    tmp_stage = dst.parent / f".{dst.name}.tmp.{nonce}"
    old_stage = dst.parent / f".{dst.name}.old.{nonce}"
    def _chmod_and_rmtree(target: Path) -> None:
        if not target.exists():
            return
        try:
            os.chmod(target, 0o700)
        except OSError:
            pass
        for root, dirs, files in os.walk(target, topdown=True):
            for dn in dirs:
                try:
                    os.chmod(Path(root) / dn, 0o700)
                except OSError:
                    pass
            for fn in files:
                try:
                    os.chmod(Path(root) / fn, 0o600)
                except OSError:
                    pass
        shutil.rmtree(target, ignore_errors=True)

    try:
        shutil.copytree(src, tmp_stage, symlinks=False)
        for root, dirs, files in os.walk(tmp_stage):
            for fn in files:
                fp = Path(root) / fn
                try:
                    os.chmod(fp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                except OSError:
                    pass
            for dn in dirs:
                dp = Path(root) / dn
                try:
                    os.chmod(dp, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
                except OSError:
                    pass
        if dst.exists():
            os.replace(dst, old_stage)
        os.replace(tmp_stage, dst)
        return dst
    finally:
        _chmod_and_rmtree(tmp_stage)
        _chmod_and_rmtree(old_stage)


def extract_cacbench_summary_keys(summary_json_path: Union[str, Path]) -> Dict[str, Any]:
    """Read aggregate veto/score metrics from a benchmark summary JSON only.

    Strictly validates required L16 keys (`passed_all_veto_gates`, `core_all_ai`)
    and forbids propagating any raw text fields.
    """
    p = Path(summary_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Summary JSON root must be a dict")
    missing = [k for k in _REQUIRED_SUMMARY_KEYS if k not in raw]
    if missing:
        raise KeyError(f"Summary JSON missing required L16 keys: {missing}")

    def _sanitize_agg(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float)):
            return obj
        if isinstance(obj, str):
            return obj if len(obj) <= 64 else None
        if isinstance(obj, Mapping):
            clean: Dict[str, Any] = {}
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in ("text", "texts", "raw_text", "comment", "comments", "rows", "items", "examples", "samples"):
                    continue
                sv = _sanitize_agg(v)
                if sv is not None:
                    clean[str(k)] = sv
            return clean
        return None

    out: Dict[str, Any] = {
        "passed_all_veto_gates": bool(raw["passed_all_veto_gates"]),
        "core_all_ai": _sanitize_agg(raw["core_all_ai"]),
    }
    score_val = raw.get("CACScore_v1", raw.get("cac_score_v1"))
    if isinstance(score_val, (int, float)):
        out["cac_score_v1"] = float(score_val)
    score_v2 = raw.get("CACScore_v2", raw.get("cac_score_v2"))
    if isinstance(score_v2, (int, float)):
        out["cac_score_v2"] = float(score_v2)
    if isinstance(raw.get("release_veto_gates"), Mapping):
        out["release_veto_gates"] = {str(k): bool(v) for k, v in raw["release_veto_gates"].items()}
    if isinstance(raw.get("dim_B1_prellm_500"), Mapping):
        out["b1"] = _sanitize_agg(raw["dim_B1_prellm_500"])
    q3_val = raw.get("dim_C_Q3_all_ai_fpr05", raw.get("dim_C_Q3_hu_promo_ai_fpr05"))
    if isinstance(q3_val, (int, float)):
        out["q3"] = float(q3_val)
    if isinstance(raw.get("dim_C_Q4_brand_hn_pr_fpr05"), (int, float)):
        out["q4_brand_hn_pr_fpr05"] = float(raw["dim_C_Q4_brand_hn_pr_fpr05"])
    if isinstance(raw.get("dim_B3_ood_10k"), Mapping):
        out["b3"] = _sanitize_agg(raw["dim_B3_ood_10k"])
    if isinstance(raw.get("core_all_ai"), Mapping) and isinstance(raw["core_all_ai"].get("ece"), (int, float)):
        out["ece"] = float(raw["core_all_ai"]["ece"])
    for pb_k in ("dim_C_promobench_v3_promo", "dim_C_promobench_v2_promo"):
        if isinstance(raw.get(pb_k), Mapping):
            pv = raw[pb_k].get("pr_auc")
            if isinstance(pv, (int, float)):
                out["promo_pr"] = float(pv)
                break
    for opt_k in (
        "benchmark",
        "rubric",
        "version",
        "backend",
        "profile",
        "dim_C_Q3_all_ai_fpr05",
        "dim_C_Q4_brand_hn_pr_fpr05",
        "overall_auc",
        "overall_f1",
        "q3_fpr",
        "dim_A1_stealth_vs_coreHU",
        "dim_A2_leak_persona_vs_coreHU",
        "dim_A2_leak_physical_vs_coreHU",
        "dim_A3_long_hybrid_vs_coreHU",
        "dim_B2_modern_hard_hu",
        "dim_C_promobench_v2_promo",
        "dim_C_promobench_v3_promo",
        "dim_C_promobench_v3_ai",
        "dim_D_section_meta_fullpage",
        "dim_E1_perturbation",
        "dim_E1_perturbation_v2",
        "diagnostic_slices",
        "elapsed_sec",
    ):
        if opt_k in raw:
            sv = _sanitize_agg(raw[opt_k])
            if sv is not None:
                out[opt_k] = sv
    return out


class V500DualBackendPredictor:
    """Zero-text-logging CACBench v1.0 & v2.0 predictor for v5.0.0 CUDA & ONNX backends."""

    def __init__(
        self,
        model_cpu: MeguvizOmniV500Model,
        cfg: V500OmniConfig,
        manifest: Mapping[str, Any],
        *,
        backend: str = "cuda",
        batch_size: int = 256,
        vocab_path: Optional[Union[str, Path]] = None,
        charlm_path: Optional[Union[str, Path]] = None,
        meta_head: Optional[OmniMetaV500Head] = None,
        text_onnx_path: Optional[Union[str, Path]] = None,
        r0_onnx_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if backend not in ("cuda", "onnx"):
            raise ValueError(f"Unsupported CACBench backend={backend!r}")
        self.model_cpu = model_cpu
        self.cfg = cfg
        self.manifest = dict(manifest)
        self.backend = backend
        self.batch_size = max(1, int(batch_size))
        self.vocab_path = Path(vocab_path) if vocab_path else None
        self.charlm_path = Path(charlm_path) if charlm_path else None
        self.meta_head = meta_head
        self.device = torch.device("cuda:0" if (backend == "cuda" and torch.cuda.is_available()) else "cpu")
        self.cal_params = _extract_cal_params(
            manifest.get("cal_3zone") if isinstance(manifest.get("cal_3zone"), Mapping) else manifest.get("cal")
        )
        self.cal_promo = manifest.get("cal_promo") if isinstance(manifest.get("cal_promo"), Mapping) else None
        self.focal_cfg = manifest.get("long_focal_router") if isinstance(manifest.get("long_focal_router"), Mapping) else {}
        evt_m = manifest.get("evt") if isinstance(manifest.get("evt"), Mapping) else {}
        self.z_thr_raw = float(evt_m.get("z_thr", 0.0)) if evt_m.get("z_thr") is not None else 0.0
        self.r0_cfg = manifest.get("r0_routing") if isinstance(manifest.get("r0_routing"), Mapping) else {}
        self.r0_active = bool(self.r0_cfg.get("active", False))
        self.r0_thr_ai = float(self.r0_cfg.get("thr_ai", self.r0_cfg.get("r0_thr_ai", -1e4)))
        self.r0_thr_pr = float(self.r0_cfg.get("thr_pr", self.r0_cfg.get("r0_thr_pr", -1e4)))
        self.eba_ai_params = self.r0_cfg.get("eba_ai_params") if isinstance(self.r0_cfg.get("eba_ai_params"), Mapping) else (
            self.r0_cfg.get("eba_ai", {}).get("params") if isinstance(self.r0_cfg.get("eba_ai"), Mapping) else None
        )
        self.eba_pr_params = self.r0_cfg.get("eba_pr_params") if isinstance(self.r0_cfg.get("eba_pr_params"), Mapping) else (
            self.r0_cfg.get("eba_pr", {}).get("params") if isinstance(self.r0_cfg.get("eba_pr"), Mapping) else None
        )
        self.sess_text = None
        self.sess_r0 = None
        self._r0_inp_names: Set[str] = set()
        if backend == "onnx":
            import onnxruntime as ort
            if text_onnx_path is None or not Path(text_onnx_path).is_file():
                raise FileNotFoundError(f"Missing rehydrated v500_text ONNX: {text_onnx_path}")
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
            so.inter_op_num_threads = 1
            self.sess_text = ort.InferenceSession(str(text_onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            if r0_onnx_path is not None and Path(r0_onnx_path).is_file():
                self.sess_r0 = ort.InferenceSession(str(r0_onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
                self._r0_inp_names = {i.name for i in self.sess_r0.get_inputs()}
        self._last_logits_cache: Optional[Tuple[int, Tuple[str, ...], np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = None

    def _to_prob(self, z_raw: np.ndarray) -> np.ndarray:
        z_bin = np.clip(np.asarray(z_raw, dtype=np.float64) + math.log(2.0), -30.0, 30.0)
        if self.cal_params is not None:
            return _apply_plateau_3zone_np(z_bin, self.cal_params)
        return 1.0 / (1.0 + np.exp(-z_bin))

    def _run_pass_logits(
        self,
        texts: List[str],
        *,
        allow_bypass: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
        n = len(texts)
        rows = [{"text": t, "cal_role": "cert"} for t in texts]
        has_r0_mod = bool(hasattr(self.model_cpu, "b0_r0") and "r0" in self.model_cpu.b0_r0)
        use_r0_cuda = (self.backend == "cuda") and has_r0_mod
        use_r0_onnx = (self.backend == "onnx") and (self.sess_r0 is not None)
        # 0-ABI R0-guided 3-zone foveation on n_raw > 510 (<2% traffic; CUDA == ONNX identical!)
        if (use_r0_cuda or use_r0_onnx) and n > 0 and any(len(str(t or "")) >= 260 for t in texts):
            if use_r0_cuda:
                self.model_cpu.to(self.device).eval()
            try:
                canon_fn_fv = getattr(_fw_data, "canonicalize_text_v500", None)
                ct_fv = [str(canon_fn_fv(t)[0]) if callable(canon_fn_fv) else str(t or "") for t in texts]
                pk_fv = compute_r0_focal_peak_rel_v500(
                    ct_fv,
                    vocab_path=self.vocab_path,
                    max_len=self.cfg.max_len,
                    r0_max_len=1024,
                    min_chars=260,
                    engram_prime_mod=self.cfg.engram_prime_mod,
                    model_r0=(self.model_cpu.b0_r0["r0"] if use_r0_cuda else None),
                    sess_r0=(self.sess_r0 if use_r0_onnx else None),
                    r0_inp_names=self._r0_inp_names,
                    device=(self.device if use_r0_cuda else None),
                    batch_size=64,
                )
                for _i_fv in range(n):
                    if math.isfinite(float(pk_fv[_i_fv])):
                        rows[_i_fv]["r0_ai_peak_rel"] = float(pk_fv[_i_fv])
            finally:
                if use_r0_cuda:
                    self.model_cpu.to("cpu")
        ds = TextCommentDatasetV500(
            rows,
            max_len=self.cfg.max_len,
            engram_prime_mod=self.cfg.engram_prime_mod,
            tokenizer_path=self.vocab_path,
            charlm_path=self.charlm_path,
            emit_e1=False,
        )
        z_ai = np.zeros((n,), dtype=np.float64)
        z_pr = np.zeros((n,), dtype=np.float64)
        z_r0_ai = np.zeros((n,), dtype=np.float64) if (use_r0_cuda or use_r0_onnx) else None
        z_r0_pr = np.zeros((n,), dtype=np.float64) if (use_r0_cuda or use_r0_onnx) else None
        r0_peak_rel = np.full((n,), float("nan"), dtype=np.float64)

        def _extract_peak_rel_np(span_ai: np.ndarray, mask_np: np.ndarray, start_idx: int) -> np.ndarray:
            bs_p = int(span_ai.shape[0])
            tok_fn = getattr(_fw_data, "_load_v500_tokenizer", None)
            tok_o = tok_fn(self.vocab_path) if (callable(tok_fn) and self.vocab_path) else None
            canon_fn = getattr(_fw_data, "canonicalize_text_v500", None)
            budget = max(0, int(self.cfg.max_len) - 2)
            sub_meta: List[Optional[Tuple[int, List[Tuple[int, int]]]]] = []
            for bi in range(bs_p):
                meta_i: Optional[Tuple[int, List[Tuple[int, int]]]] = None
                if tok_o is not None and (start_idx + bi) < n:
                    try:
                        ct_i = str(canon_fn(texts[start_idx + bi])[0]) if callable(canon_fn) else str(texts[start_idx + bi] or "")
                        clen_i = len(ct_i)
                        if clen_i > 0:
                            raw_ids_i, raw_offs_i = _tokenize_with_byte_fallback_offsets_v500(tok_o, ct_i)
                            if raw_offs_i:
                                pk_row_i = rows[start_idx + bi].get("r0_ai_peak_rel")
                                k_idx = _select_3zone_or_head_tail_indices_v500(
                                    len(raw_offs_i),
                                    budget,
                                    r0_ai_peak_rel=(float(pk_row_i) if pk_row_i is not None else None),
                                )
                                meta_i = (clen_i, [raw_offs_i[j] for j in k_idx])
                    except Exception:
                        meta_i = None
                sub_meta.append(meta_i)
            return _map_span_ai_to_peak_rel_v500(span_ai, mask_np, sub_meta)

        if self.backend == "cuda":
            self.model_cpu.to(self.device).eval()
            try:
                loader = torch.utils.data.DataLoader(
                    ds, batch_size=self.batch_size, shuffle=False, num_workers=0, collate_fn=collate_text_v500,
                )
                offset = 0
                with torch.no_grad():
                    for batch in loader:
                        bs = int(batch["token_ids"].shape[0])
                        tb_ids, tb_msk, tb_eg, tb_ts = _slice_text_batch_to_bucket(batch, self.cfg.max_len)
                        t_ids = tb_ids.to(self.device, dtype=torch.int32)
                        t_msk = tb_msk.to(self.device, dtype=torch.float32)
                        eg_ids = tb_eg.to(self.device, dtype=torch.int32)
                        ts20 = tb_ts.to(self.device, dtype=torch.float32)
                        if use_r0_cuda and z_r0_ai is not None and z_r0_pr is not None:
                            r0_o = self.model_cpu.b0_r0["r0"](t_ids, t_msk, eg_ids, return_full=True)  # type: ignore[operator]
                            ra = r0_o[0].detach().cpu().numpy().astype(np.float64).reshape(-1)
                            rp = r0_o[1].detach().cpu().numpy().astype(np.float64).reshape(-1)
                            z_r0_ai[offset : offset + bs] = ra
                            z_r0_pr[offset : offset + bs] = rp
                            if len(r0_o) >= 3:
                                r0_peak_rel[offset : offset + bs] = _extract_peak_rel_np(
                                    r0_o[2].detach().cpu().numpy().astype(np.float64),
                                    tb_msk.numpy().astype(np.float32),
                                    offset,
                                )
                            bypass = (ra <= self.r0_thr_ai) & (rp <= self.r0_thr_pr) if (allow_bypass and self.r0_active) else np.zeros((bs,), dtype=bool)
                        else:
                            bypass = np.zeros((bs,), dtype=bool)
                        if bool(bypass.all()) and z_r0_ai is not None and z_r0_pr is not None:
                            za_b = z_r0_ai[offset : offset + bs]
                            zp_b = z_r0_pr[offset : offset + bs]
                        else:
                            out = self.model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)
                            za_b = out["z_ai"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                            zp_b = out["z_pr"].detach().cpu().numpy().astype(np.float64).reshape(-1)
                            if z_r0_ai is not None and z_r0_pr is not None:
                                za_b = _apply_ebah_np(self.model_cpu, "eba_ai", z_r0_ai[offset : offset + bs], za_b, self.eba_ai_params)
                                zp_b = _apply_ebah_np(self.model_cpu, "eba_pr", z_r0_pr[offset : offset + bs], zp_b, self.eba_pr_params)
                                if bool(bypass.any()):
                                    za_b = np.where(bypass, z_r0_ai[offset : offset + bs], za_b)
                                    zp_b = np.where(bypass, z_r0_pr[offset : offset + bs], zp_b)
                        z_ai[offset : offset + bs] = za_b
                        z_pr[offset : offset + bs] = zp_b
                        offset += bs
            finally:
                self.model_cpu.to("cpu")
        else:
            assert self.sess_text is not None
            inp_map = {i.name: list(i.shape) for i in self.sess_text.get_inputs()}
            ts_sh = inp_map.get("token_ids", [None, None])
            fixed_l = int(ts_sh[1]) if (len(ts_sh) > 1 and isinstance(ts_sh[1], int) and ts_sh[1] > 0) else None
            loader = torch.utils.data.DataLoader(
                ds, batch_size=min(self.batch_size, 64), shuffle=False, num_workers=0, collate_fn=collate_text_v500,
            )
            offset = 0
            for batch in loader:
                bs = int(batch["token_ids"].shape[0])
                tb_ids, tb_msk, tb_eg, tb_ts = _slice_text_batch_to_bucket(batch, self.cfg.max_len, fixed_len=fixed_l)
                t_np = np.ascontiguousarray(tb_ids.numpy(), dtype=np.int32)
                m_np = np.ascontiguousarray(tb_msk.numpy(), dtype=np.float32)
                e_np = np.ascontiguousarray(tb_eg.numpy(), dtype=np.int32)
                s_np = np.ascontiguousarray(tb_ts.numpy(), dtype=np.float32)
                if use_r0_onnx and self.sess_r0 is not None and z_r0_ai is not None and z_r0_pr is not None:
                    r0_feeds: Dict[str, np.ndarray] = {"token_ids": t_np, "attn_mask": m_np}
                    if "eg_ids" in self._r0_inp_names:
                        r0_feeds["eg_ids"] = e_np
                    r0_o = self.sess_r0.run(None, r0_feeds)
                    ra = np.asarray(r0_o[0], dtype=np.float64).reshape(-1)
                    rp = np.asarray(r0_o[1], dtype=np.float64).reshape(-1)
                    z_r0_ai[offset : offset + bs] = ra
                    z_r0_pr[offset : offset + bs] = rp
                    if len(r0_o) >= 3:
                        r0_peak_rel[offset : offset + bs] = _extract_peak_rel_np(
                            np.asarray(r0_o[2], dtype=np.float64), m_np, offset,
                        )
                    bypass = (ra <= self.r0_thr_ai) & (rp <= self.r0_thr_pr) if (allow_bypass and self.r0_active) else np.zeros((bs,), dtype=bool)
                else:
                    bypass = np.zeros((bs,), dtype=bool)
                if bool(bypass.all()) and z_r0_ai is not None and z_r0_pr is not None:
                    za_b = z_r0_ai[offset : offset + bs]
                    zp_b = z_r0_pr[offset : offset + bs]
                else:
                    o_t = self.sess_text.run(
                        None,
                        {"token_ids": t_np, "attn_mask": m_np, "eg_ids": e_np, "tok_side20": s_np},
                    )
                    za_b = np.asarray(o_t[2], dtype=np.float64).reshape(-1)
                    zp_b = np.asarray(o_t[3], dtype=np.float64).reshape(-1)
                    if z_r0_ai is not None and z_r0_pr is not None:
                        za_b = _apply_ebah_np(self.model_cpu, "eba_ai", z_r0_ai[offset : offset + bs], za_b, self.eba_ai_params)
                        zp_b = _apply_ebah_np(self.model_cpu, "eba_pr", z_r0_pr[offset : offset + bs], zp_b, self.eba_pr_params)
                        if bool(bypass.any()):
                            za_b = np.where(bypass, z_r0_ai[offset : offset + bs], za_b)
                            zp_b = np.where(bypass, z_r0_pr[offset : offset + bs], zp_b)
                z_ai[offset : offset + bs] = za_b
                z_pr[offset : offset + bs] = zp_b
                offset += bs
        return z_ai, z_pr, z_r0_ai, z_r0_pr, r0_peak_rel

    def _predict_logits(
        self, texts: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], float]:
        t0 = time.perf_counter()
        n = len(texts)
        if n == 0:
            z0 = np.zeros((0,), dtype=np.float64)
            return z0, z0, None, None, 0.0
        cache_key = tuple(texts)
        if self._last_logits_cache is not None and self._last_logits_cache[0] == n and self._last_logits_cache[1] == cache_key:
            _, _, cz_ai, cz_pr, cz_r0a, cz_r0p = self._last_logits_cache
            return (
                cz_ai.copy(),
                cz_pr.copy(),
                cz_r0a.copy() if cz_r0a is not None else None,
                cz_r0p.copy() if cz_r0p is not None else None,
                t0,
            )
        z_ai, z_pr, z_r0_ai, z_r0_pr, r0_peak_rel = self._run_pass_logits(texts, allow_bypass=True)

        # Smooth R0-guided focal router (CUDA & ONNX identical, gated strictly by manifest.long_focal_router.enabled)
        if bool(self.focal_cfg.get("enabled", False)):
            fr_min = int(self.focal_cfg.get("min_chars", 260))
            fr_win = int(self.focal_cfg.get("win_chars", 160))
            fr_r0_max = int(self.focal_cfg.get("r0_max_len", 1024))
            canon_fn = getattr(_fw_data, "canonicalize_text_v500", None)
            clean_texts = [str(canon_fn(raw_t)[0]) if callable(canon_fn) else str(raw_t or "") for raw_t in texts]
            # [ARB-4] Unified untruncated L<=1024 R0 peak scan on comments exceeding max_len - 2 tokens.
            has_r0_mod = bool(hasattr(self.model_cpu, "b0_r0") and "r0" in self.model_cpu.b0_r0)
            if self.backend == "cuda" and has_r0_mod:
                self.model_cpu.to(self.device).eval()
                try:
                    r0_peak_rel = compute_r0_focal_peak_rel_v500(
                        clean_texts,
                        vocab_path=self.vocab_path,
                        max_len=self.cfg.max_len,
                        r0_max_len=fr_r0_max,
                        min_chars=fr_min,
                        engram_prime_mod=self.cfg.engram_prime_mod,
                        model_r0=self.model_cpu.b0_r0["r0"],
                        device=self.device,
                        packed_peak_rel=r0_peak_rel,
                        batch_size=self.batch_size,
                    )
                finally:
                    self.model_cpu.to("cpu")
            elif self.backend == "onnx" and self.sess_r0 is not None:
                r0_peak_rel = compute_r0_focal_peak_rel_v500(
                    clean_texts,
                    vocab_path=self.vocab_path,
                    max_len=self.cfg.max_len,
                    r0_max_len=fr_r0_max,
                    min_chars=fr_min,
                    engram_prime_mod=self.cfg.engram_prime_mod,
                    sess_r0=self.sess_r0,
                    r0_inp_names=self._r0_inp_names,
                    packed_peak_rel=r0_peak_rel,
                    batch_size=min(self.batch_size, 64),
                )
            cand_idx: List[int] = []
            cand_txts: List[str] = []
            cand_lens: List[int] = []
            for i, ct in enumerate(clean_texts):
                if len(ct) >= fr_min:
                    pk_r = float(r0_peak_rel[i]) if math.isfinite(float(r0_peak_rel[i])) else None
                    ftxt = _select_focal_window_v500(ct, win_c=fr_win, r0_peak_rel=pk_r)
                    if len(ftxt) >= 36:
                        q_c = sum(1 for ch in ftxt if ch in "「」『』“”\"'《》【】")
                        if min(1.0, float(q_c) / max(4.0, len(ftxt) * 0.08)) < 0.65:
                            cand_idx.append(i)
                            cand_txts.append(ftxt)
                            cand_lens.append(len(ct))
            if cand_txts:
                z_ai_f, _, _, _, _ = self._run_pass_logits(cand_txts, allow_bypass=False)
                for idx_c, z_f, c_len in zip(cand_idx, z_ai_f, cand_lens):
                    zn = _apply_focal_blend_v500(float(z_ai[idx_c]), float(z_f), c_len, self.z_thr_raw, self.focal_cfg)
                    if zn is not None:
                        z_ai[idx_c] = max(float(z_ai[idx_c]), zn)

        self._last_logits_cache = (
            n,
            cache_key,
            z_ai.copy(),
            z_pr.copy(),
            z_r0_ai.copy() if z_r0_ai is not None else None,
            z_r0_pr.copy() if z_r0_pr is not None else None,
        )
        return z_ai, z_pr, z_r0_ai, z_r0_pr, t0

    def predict(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        z_ai, z_pr, z_r0_ai, _z_r0_pr, t0 = self._predict_logits(texts)
        n = len(texts)
        if n == 0:
            z0 = np.zeros((0,), dtype=np.float64)
            return z0, z0, z0, 0.0
        meta_ai_active = bool(self.meta_head is not None and float(self.meta_head.meta_t_ai.alpha_active.item()) > 0.5)
        meta_pr_active = bool(self.meta_head is not None and float(self.meta_head.meta_t_promo.alpha_active.item()) > 0.5)

        # Apply exported Meta head with explicit zero mask on text-only rows (exact drift0 === 0.0!)
        if self.meta_head is not None and (meta_ai_active or meta_pr_active):
            with torch.no_grad():
                if meta_ai_active:
                    z_t = torch.from_numpy(z_ai.astype(np.float32))
                    x48 = torch.zeros((n, 48), dtype=torch.float32)
                    m7 = torch.zeros((n, 7), dtype=torch.float32)
                    z_ai = self.meta_head.forward_ai(z_t, x48, m7).numpy().astype(np.float64)
                if meta_pr_active:
                    zp_t = torch.from_numpy(z_pr.astype(np.float32))
                    x20 = torch.zeros((n, 20), dtype=torch.float32)
                    m5 = torch.zeros((n, 5), dtype=torch.float32)
                    z_pr = self.meta_head.forward_promo(zp_t, x20, m5).numpy().astype(np.float64)

        p_ai = self._to_prob(z_ai)
        p_pr = _apply_promo_cal_np(z_pr, self.cal_promo)
        p_r0 = (1.0 / (1.0 + np.exp(-np.clip(z_r0_ai, -30.0, 30.0)))) if z_r0_ai is not None else p_ai.copy()
        ms = (time.perf_counter() - t0) * 1000.0 / float(max(1, n))
        return p_ai, p_pr, p_r0, round(ms, 3)


def _run_cacbench_dual_backend(
    ro_dir: Path,
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    manifest: Mapping[str, Any],
    *,
    vocab_path: Optional[Union[str, Path]],
    charlm_path: Optional[Union[str, Path]],
    meta_head: Optional[OmniMetaV500Head],
    text_onnx_path: Optional[Path],
    r0_onnx_path: Optional[Path],
    out_dir: Path,
    profile: str = "full",
    backends: Sequence[str] = ("cuda", "onnx"),
    suite: str = "v1",
) -> Dict[str, Any]:
    """Run frozen eval_cac_bench[_v2].py from atomic read-only staging on BOTH CUDA & ONNX (0 raw text logged)."""
    is_v2 = str(suite).lower() == "v2"
    eval_py = ro_dir / ("eval_cac_bench_v2.py" if is_v2 else "eval_cac_bench.py")
    if not eval_py.is_file():
        raise FileNotFoundError(f"Missing frozen {eval_py.name} in {ro_dir}")
    # Import frozen evaluator without modifying source tree (never prints raw text).
    ro_str = str(ro_dir)
    repo_root_str = str(Path(__file__).resolve().parents[1])
    added_ro = False
    added_repo = False
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
        added_repo = True
    if ro_str not in sys.path:
        sys.path.insert(0, ro_str)
        added_ro = True
    try:
        mod_name = "_mvz_cacbench_v2_frozen" if is_v2 else "_mvz_cacbench_frozen"
        spec = importlib.util.spec_from_file_location(mod_name, str(eval_py))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load spec for {eval_py}")
        ecb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ecb)
        ecb.ROOT = ro_dir
        if is_v2:
            ecb.CAC2_DIR = ro_dir
            ecb.CORE_TEXT_P = ro_dir / "cacbench_v2_core_text.jsonl"
            ecb.PERT_P = ro_dir / "cacbench_v2_perturbation_pairs.jsonl"
        else:
            ecb.CAC_DIR = ro_dir
            ecb.CORE_TEXT_P = ro_dir / "cacbench_v1_core_text.jsonl"
            ecb.PERT_P = ro_dir / "cacbench_v1_perturbation_pairs.jsonl"
        ecb.ASSETS_DIR = ro_dir / "assets"
        ecb.B1_P = ecb.ASSETS_DIR / "b1_prellm_500_c0.jsonl"
        ecb.B3_P = ecb.ASSETS_DIR / "b3_ood_cal_10k.jsonl.gz"
        ecb.DIMD_P = ecb.ASSETS_DIR / "d_section_meta_fullpage.jsonl.gz"

        def _make_predictor(_model_dir: Path, backend: str = "cuda", batch_size: int = 128) -> V500DualBackendPredictor:
            return V500DualBackendPredictor(
                model_cpu,
                cfg,
                manifest,
                backend=backend,
                batch_size=batch_size,
                vocab_path=vocab_path,
                charlm_path=charlm_path,
                meta_head=meta_head,
                text_onnx_path=text_onnx_path,
                r0_onnx_path=r0_onnx_path,
            )

        if is_v2:
            ecb.V230DualBackendPredictor = _make_predictor
        else:
            ecb.DualBackendPredictor = _make_predictor
        orig_eval_dim_d = getattr(ecb, "eval_section_meta_d", None)
        if callable(orig_eval_dim_d) and meta_head is not None and float(meta_head.meta_t_ai.alpha_active.item()) > 0.5:
            def _eval_dim_d_with_meta(pred: V500DualBackendPredictor, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
                out_d = orig_eval_dim_d(pred, rows)
                if not rows:
                    return out_d
                ext_fn = getattr(_fw_data, "extract_meta_features_v500", None)
                if callable(ext_fn):
                    mf_d = ext_fn(rows, head="ai")
                    if isinstance(mf_d, Mapping) and "meta_x48" in mf_d and "meta_m7" in mf_d:
                        z_raw, _zp, _zr0a, _zr0p, _t0 = pred._predict_logits([r["text"] for r in rows])
                        with torch.no_grad():
                            z_f = meta_head.forward_ai(
                                torch.from_numpy(z_raw.astype(np.float32)),
                                mf_d["meta_x48"].to(torch.float32),
                                mf_d["meta_m7"].to(torch.float32),
                            ).numpy().astype(np.float64)
                        p_f = pred._to_prob(z_f)
                        y_d = np.array([int(r["y_ai"]) for r in rows], dtype=np.int32)
                        d1_m = np.array([r.get("dim") == "D1_mixed_raid" for r in rows])
                        d2_m = np.array([r.get("dim") == "D2_clean_section_guard" for r in rows])
                        fused_all = ecb.compute_binary_block(y_d, p_f)
                        out_d["meta_fused_all"] = fused_all
                        t_rec = out_d.get("text_only_all", {}).get("recall_at_05") if isinstance(out_d.get("text_only_all"), Mapping) else None
                        f_rec = fused_all.get("recall_at_05") if isinstance(fused_all, Mapping) else None
                        if isinstance(t_rec, (int, float)) and isinstance(f_rec, (int, float)):
                            out_d["meta_fused_delta_recall_05"] = round(float(f_rec) - float(t_rec), 5)
                        if d1_m.any():
                            out_d["meta_fused_d1_mixed"] = ecb.compute_binary_block(y_d[d1_m], p_f[d1_m])
                        if d2_m.any():
                            out_d["meta_fused_d2_clean_guard"] = ecb.compute_binary_block(y_d[d2_m], p_f[d2_m])
                return out_d
            ecb.eval_section_meta_d = _eval_dim_d_with_meta
        results: Dict[str, Any] = {}
        orig_argv = list(sys.argv)
        try:
            for bk in backends:
                tag_pfx = "cacbench_v2_v500" if is_v2 else "cacbench_v500"
                out_json = out_dir / f"{tag_pfx}_{bk}.json"
                sys.argv = [
                    str(eval_py),
                    "--model-dir",
                    str(out_dir),
                    "--tag",
                    f"v500_{suite}_{bk}",
                    "--profile",
                    profile,
                    "--backend",
                    bk,
                    "--batch-size",
                    "256" if bk == "cuda" else "64",
                    "--out-json",
                    str(out_json),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    ecb.main()
                results[bk] = extract_cacbench_summary_keys(out_json)
        finally:
            sys.argv = orig_argv
    finally:
        if added_ro and ro_str in sys.path:
            sys.path.remove(ro_str)
        if added_repo and repo_root_str in sys.path:
            sys.path.remove(repo_root_str)

    meta_d2_ok = True
    for v in results.values():
        dd = v.get("dim_D_section_meta_fullpage")
        if isinstance(dd, Mapping) and isinstance(dd.get("meta_fused_d2_clean_guard"), Mapping):
            mf_d2_fpr = dd["meta_fused_d2_clean_guard"].get("fpr_at_05")
            if isinstance(mf_d2_fpr, (int, float)) and float(mf_d2_fpr) > 0.001:
                meta_d2_ok = False
    all_passed = bool(results) and all(bool(v.get("passed_all_veto_gates", False)) for v in results.values()) and meta_d2_ok
    primary = results.get("cuda") or results.get("onnx") or {}
    onnx_res = results.get("onnx") or {}
    out_sum: Dict[str, Any] = {
        "suite": suite,
        "passed_all_veto_gates": bool(all_passed),
        "meta_d2_gate_pass": bool(meta_d2_ok),
        "core_all_ai": primary.get("core_all_ai"),
        "onnx_ece": onnx_res.get("ece"),
        "onnx_passed_all_veto_gates": onnx_res.get("passed_all_veto_gates"),
        "b1": primary.get("b1"),
        "q3": primary.get("q3"),
        "b3": primary.get("b3"),
        "ece": primary.get("ece"),
        "promo_pr": primary.get("promo_pr"),
        "backends": results,
    }
    if is_v2:
        out_sum["cac_score_v2"] = primary.get("cac_score_v2")
        out_sum["cuda_cac_score_v2"] = (results.get("cuda") or {}).get("cac_score_v2")
        out_sum["onnx_cac_score_v2"] = onnx_res.get("cac_score_v2")
        out_sum["q4_brand_hn_pr_fpr05"] = primary.get("q4_brand_hn_pr_fpr05")
    else:
        out_sum["cac_score_v1"] = primary.get("cac_score_v1")
        out_sum["cuda_cac_score_v1"] = (results.get("cuda") or {}).get("cac_score_v1")
        out_sum["onnx_cac_score_v1"] = onnx_res.get("cac_score_v1")
    return out_sum


# ---------------------------------------------------------------------------
# 2. Safe Counted-Writer Unzip, 18-File Allowlist & MGVZ12-A v2.1 Audit
# ---------------------------------------------------------------------------

def _is_safe_zip_member(name: str, info: zipfile.ZipInfo) -> bool:
    if not name or "\\" in name or name.startswith("/") or "\x00" in name:
        return False
    mode = (info.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(mode):
        return False
    pp = PurePosixPath(name)
    if pp.is_absolute() or ".." in pp.parts or len(pp.parts) != 1:
        return False
    return True


def audit_zip_security_and_allowlist(
    zip_path: Union[str, Path],
    unpack_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Stream-extract bootable ZIP with strict allowlist, bomb cap & finiteness checks."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Bootable ZIP not found: {zp}")
    zip_bytes = int(zp.stat().st_size)
    zip_mib = zip_bytes / (1024.0 * 1024.0)
    out_dir = Path(unpack_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    allow_set = set(BOOTABLE_FILE_ALLOWLIST_V500)
    total_written = 0
    entry_sizes: Dict[str, int] = {}

    with zipfile.ZipFile(zp, "r") as zf:
        infos = zf.infolist()
        names = [zi.filename for zi in infos]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP entry names detected")
        for zi in infos:
            if not _is_safe_zip_member(zi.filename, zi):
                raise ValueError(f"Unsafe ZIP member rejected: {zi.filename!r}")
        if set(names) != allow_set:
            extra = sorted(set(names) - allow_set)
            missing = sorted(allow_set - set(names))
            raise ValueError(f"Bootable allowlist mismatch: extra={extra} missing={missing}")

        for zi in infos:
            cap = int(BOOTABLE_FILE_RAW_CAPS_V500[zi.filename])
            dst = out_dir / zi.filename
            written = 0
            with zf.open(zi, "r") as src_f, dst.open("wb") as dst_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    total_written += len(chunk)
                    if written > cap:
                        raise ValueError(f"Entry {zi.filename} exceeded raw cap ({written} > {cap})")
                    if total_written > MAX_PLUGIN_ZIP_BYTES:
                        raise ValueError(f"ZIP bomb cap exceeded ({total_written} > {MAX_PLUGIN_ZIP_BYTES})")
                    dst_f.write(chunk)
            if written >= 1024 * 1024:
                csize = max(1, int(zi.compress_size))
                ratio = float(written) / float(csize)
                if ratio > MAX_ZIP_ENTRY_RATIO_1MIB:
                    raise ValueError(f"Compression ratio cap exceeded on {zi.filename}: {ratio:.2f}x > {MAX_ZIP_ENTRY_RATIO_1MIB:.1f}x")
            entry_sizes[zi.filename] = written

    mgvz_path = out_dir / "bundle_v12a_omni_v5.mgvz"
    mgvz_meta, tensors = unpack_mgvz12a_v21(mgvz_path, return_torch=True)
    non_finite_keys: List[str] = []
    banned_codecs: List[str] = []
    subnormal_scales = 0
    for k, t in tensors.items():
        if not bool(torch.isfinite(t).all().item()):
            non_finite_keys.append(k)
    for rec in mgvz_meta.get("toc", mgvz_meta.get("records", [])) or []:
        cid = rec.get("codec_id")
        cname = str(rec.get("codec", CODEC_ID_TO_NAME.get(cid, "") if isinstance(cid, int) else "")).lower()
        if (isinstance(cid, int) and cid in _BANNED_CODEC_IDS) or cname in _BANNED_CODEC_NAMES:
            banned_codecs.append(str(rec.get("name", cname)))
    if "subnormal_scales" in mgvz_meta:
        subnormal_scales = int(mgvz_meta["subnormal_scales"])

    if non_finite_keys:
        raise ValueError(f"Non-finite tensors inside MGVZ: {non_finite_keys[:8]}")
    if banned_codecs:
        raise ValueError(f"ZERO U4 violation - banned codec tensors: {banned_codecs[:8]}")
    if subnormal_scales != 0:
        raise ValueError(f"FP16 subnormal scales detected: {subnormal_scales} (< {FP16_MIN_NORMAL})")

    triad_bytes = (out_dir / "meta_v500_triad.bin").read_bytes()
    triad_info = OmniMetaV500Head.verify_triad_bytes(triad_bytes)

    manifest = json.loads((out_dir / "manifest_v500.json").read_text(encoding="utf-8"))
    est_non_mgvz_mib = float(total_written - entry_sizes["bundle_v12a_omni_v5.mgvz"]) / (1024.0 * 1024.0)
    return {
        "zip_mib": round(zip_mib, 4),
        "zip_lte_80mib_pass": bool(zip_mib <= OPT2_D9_MAX_MIB),
        "total_raw_bytes": int(total_written),
        "total_raw_lte_85mib_pass": bool(total_written <= MAX_PLUGIN_ZIP_BYTES),
        "allowlist_count": len(entry_sizes),
        "n_tensors": len(tensors),
        "non_finite_count": 0,
        "zero_u4_pass": True,
        "subnormal_scales": int(subnormal_scales),
        "est_non_mgvz_raw_mib": round(est_non_mgvz_mib, 4),
        "non_mgvz_overhead_budget_mib": NON_MGVZ_OVERHEAD_MIB,
        "spine_sha256": mgvz_meta.get("spine_sha256"),
        "block234_sha256": mgvz_meta.get("block234_sha256"),
        "meta_triad_info": triad_info,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# 3. Statistical, EVT Template-Dedup, Viterbi-3S, Onset, Event-F1 & Bootstrap
# ---------------------------------------------------------------------------

def _u32_xor_max(a: np.ndarray, b: np.ndarray) -> int:
    fa = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    fb = np.ascontiguousarray(b, dtype=np.float32).view(np.uint32)
    if fa.shape != fb.shape:
        raise ValueError(f"u32_xor shape mismatch: {fa.shape} vs {fb.shape}")
    if fa.size == 0:
        return 0
    return int(np.bitwise_xor(fa, fb).max())


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _auroc_pr_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y_true, dtype=np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1, dtype=np.float64)
    fp = np.cumsum(ys == 0, dtype=np.float64)
    tpr = np.concatenate(([0.0], tp / float(n_pos), [1.0]))
    fpr = np.concatenate(([0.0], fp / float(n_neg), [1.0]))
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = tp / np.maximum(1.0, tp + fp)
    ap = float(np.sum(prec * (ys == 1)) / float(n_pos))
    return auroc, ap


def strip_url_bv_template(text: str) -> str:
    """Normalize text for Q3 template deduplication (strip URLs, BV/av IDs, ws)."""
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    t = _TEMPLATE_URL_RE.sub("<url>", t)
    t = _TEMPLATE_VID_RE.sub("<vid>", t)
    t = _TEMPLATE_WS_RE.sub(" ", t).strip()
    return t


def template_dedup_q3_evt(
    texts: Sequence[str],
    scores: Sequence[float],
    labels: Sequence[int],
    thr: float,
) -> Dict[str, Any]:
    """Compute URL/BV-stripped template-deduped Q3 FPR (L25-L27 anti-inflation)."""
    buckets: Dict[str, Tuple[int, float]] = {}
    for txt, sc, lab in zip(texts, scores, labels):
        h = _canonical_q3_key(txt)
        fv = float(sc)
        yv = int(lab)
        if h not in buckets:
            buckets[h] = (yv, fv)
        else:
            prev_y, prev_s = buckets[h]
            # Keep worst-case negative score / conservative max label within template
            buckets[h] = (max(prev_y, yv), max(prev_s, fv))
    dedup_y = np.array([v[0] for v in buckets.values()], dtype=np.int32)
    dedup_s = np.array([v[1] for v in buckets.values()], dtype=np.float64)
    neg_mask = dedup_y == 0
    n_neg = int(neg_mask.sum())
    n_fp = int((dedup_s[neg_mask] > float(thr)).sum()) if n_neg > 0 else 0
    fpr = (float(n_fp) / float(n_neg)) if n_neg > 0 else 0.0
    raw_neg = sum(1 for y in labels if int(y) == 0)
    raw_fp = sum(1 for s, y in zip(scores, labels) if int(y) == 0 and float(s) > float(thr))
    return {
        "n_raw": len(texts),
        "n_templates": len(buckets),
        "n_dedup_neg": n_neg,
        "n_dedup_fp": n_fp,
        "dedup_q3_fpr": round(fpr, 6),
        "raw_q3_fpr": round((float(raw_fp) / float(raw_neg)) if raw_neg > 0 else 0.0, 6),
        "dedup_ratio": round(float(len(buckets)) / float(max(1, len(texts))), 4),
    }


def viterbi_3state_decode_v500(
    scores_1hz: np.ndarray,
    valid_mask: np.ndarray,
    *,
    thr: float = 0.0,
    min_dur_s: int = 5,
    gap_merge_s: int = 4,
    c_01: float = 2.0,
    c_12: float = 2.5,
    c_02: float = 4.0,
    c_20: float = 4.0,
    core_1hz: Optional[np.ndarray] = None,
    alpha_core: float = 0.0,
    z_sys2_delta: float = 0.0,
    beta_sys2: float = 0.0,
    cbm14_def_max: float = 0.0,
    beta_def: float = 0.0,
    two_state_fallback: bool = False,
) -> List[Tuple[int, int]]:
    """Semi-Markov 3-State (S0=clean, S1=pre-segue, S2=core) multi-head Viterbi decoder.

    `S1` emits from `promo_logit_1hz`; `S2` emits from `(1 - alpha_core)*promo + alpha_core*core - thr_eff`,
    with VOD `z_sys2_delta` and defensive `cbm14[7..13]` gating. When `two_state_fallback=True`,
    sets `c_01 = +inf` reducing exactly to 2-State.
    """
    sc_promo = np.asarray(scores_1hz, dtype=np.float64)
    val = np.asarray(valid_mask, dtype=bool)
    n = int(sc_promo.shape[0])
    if n == 0 or not bool(val.any()):
        return []

    a_c = max(0.0, min(1.0, float(alpha_core)))
    if core_1hz is not None and a_c > 0.0:
        sc_core = np.asarray(core_1hz, dtype=np.float64)
        sc_s2 = (1.0 - a_c) * sc_promo + a_c * sc_core
    else:
        sc_s2 = sc_promo

    s2_clamped = max(-2.0, min(2.0, float(z_sys2_delta)))
    def_pos = max(0.0, float(cbm14_def_max))
    eff_thr = float(thr) - float(beta_sys2) * s2_clamped + float(beta_def) * def_pos

    eff_c01 = math.inf if two_state_fallback else float(c_01)
    emit_s2 = sc_s2 - eff_thr
    emit_s1 = 0.45 * (sc_promo - (eff_thr - 0.8))
    neg_inf = -1e18

    dp = np.full((n, 3), neg_inf, dtype=np.float64)
    bp = np.zeros((n, 3), dtype=np.int32)
    if val[0]:
        dp[0, 0] = 0.0
        dp[0, 1] = (emit_s1[0] - eff_c01) if math.isfinite(eff_c01) else neg_inf
        dp[0, 2] = emit_s2[0] - float(c_02)
    else:
        dp[0, 0] = 0.0

    for t in range(1, n):
        if not val[t]:
            dp[t] = dp[t - 1]
            bp[t] = [0, 1, 2]
            continue
        # State 0 (clean)
        cand0 = (dp[t - 1, 0], dp[t - 1, 1] - 1.0, dp[t - 1, 2] - float(c_20))
        b0 = int(np.argmax(cand0))
        dp[t, 0] = cand0[b0]
        bp[t, 0] = b0
        # State 1 (pre-segue)
        if math.isfinite(eff_c01):
            cand1 = (dp[t - 1, 0] - eff_c01, dp[t - 1, 1], neg_inf)
            b1 = int(np.argmax(cand1))
            dp[t, 1] = cand1[b1] + emit_s1[t]
            bp[t, 1] = b1
        # State 2 (core sponsor)
        cand2 = (
            dp[t - 1, 0] - float(c_02),
            (dp[t - 1, 1] - float(c_12)) if math.isfinite(eff_c01) else neg_inf,
            dp[t - 1, 2],
        )
        b2 = int(np.argmax(cand2))
        dp[t, 2] = cand2[b2] + emit_s2[t]
        bp[t, 2] = b2

    states = np.zeros(n, dtype=np.int32)
    states[n - 1] = int(np.argmax(dp[n - 1]))
    for t in range(n - 2, -1, -1):
        states[t] = bp[t + 1, states[t + 1]]

    raw_segs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if val[i] and states[i] == 2:
            i0 = i
            while i < n and (not val[i] or states[i] == 2):
                i += 1
            i1 = i
            while i1 > i0 and not val[i1 - 1]:
                i1 -= 1
            if i1 > i0:
                raw_segs.append((i0, i1))
        else:
            i += 1

    # Merge gaps <= gap_merge_s, then filter dur < min_dur_s
    merged: List[Tuple[int, int]] = []
    for s, e in raw_segs:
        if merged and (s - merged[-1][1]) <= int(gap_merge_s):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s) >= int(min_dur_s)]


def compute_onset_metrics(
    scores_list: Sequence[np.ndarray],
    valid_list: Sequence[np.ndarray],
    tiers: Sequence[int],
    win_starts: Sequence[float],
    seg_starts: Sequence[np.ndarray],
    seg_ends: Sequence[np.ndarray],
    seg_valid: Sequence[np.ndarray],
    s_jitters: Sequence[np.ndarray],
    thr: float,
    *,
    pred_segs_list: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
    ignore_masks: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, float]:
    """Strict causal onset hit rates at 2s, 2.64s, 5s, and 10s (aligned with Viterbi segments when supplied)."""
    hits: Dict[str, List[int]] = {
        "onset_2s_all": [],
        "onset_2s_lowjit": [],
        "onset_2p64s": [],
        "onset_5s": [],
        "onset_10s": [],
    }
    for i, (sc, val, tier, ws, sst, sed, sva, sj) in enumerate(zip(
        scores_list, valid_list, tiers, win_starts, seg_starts, seg_ends, seg_valid, s_jitters
    )):
        if int(tier) != TIER1_BSB_GOLD:
            continue
        val_b = np.asarray(val, dtype=bool)
        n = int(val_b.shape[0])
        ign = np.asarray(ignore_masks[i], dtype=bool) if (ignore_masks is not None and i < len(ignore_masks)) else np.zeros(n, dtype=bool)
        if pred_segs_list is not None and i < len(pred_segs_list):
            psegs = [
                (ps, pe)
                for ps, pe in pred_segs_list[i]
                if not (ign[max(0, ps) : min(len(ign), pe)].size > 0 and bool(ign[max(0, ps) : min(len(ign), pe)].all()))
            ]
        else:
            psegs = None
            fired = val_b & (~ign) & (np.asarray(sc, dtype=np.float64) > float(thr))
            bin_ends = float(ws) + np.arange(n, dtype=np.float64) + 1.0
            bin_starts = bin_ends - 1.0
        for idx in range(int(sva.shape[0])):
            if float(sva[idx]) < 0.5:
                continue
            st = float(sst[idx])
            ed = float(sed[idx])
            jit = float(sj[idx]) if idx < len(sj) else 99.0
            first_ttd = math.inf
            if psegs is not None:
                for ps, pe in psegs:
                    p_start = float(ws) + float(ps)
                    p_end = float(ws) + float(pe)
                    if p_end > st and p_start < ed:
                        cand_ttd = max(0.0, p_start + 1.0 - st)
                        if cand_ttd < first_ttd:
                            first_ttd = cand_ttd
            else:
                active = fired & (bin_ends > st) & (bin_starts < ed)
                if active.any():
                    first_ttd = max(0.0, float(bin_ends[int(np.where(active)[0][0])] - st))
            hits["onset_2s_all"].append(1 if first_ttd <= 2.0 else 0)
            if jit <= 2.0:
                hits["onset_2s_lowjit"].append(1 if first_ttd <= 2.0 else 0)
            hits["onset_2p64s"].append(1 if first_ttd <= 2.64 else 0)
            hits["onset_5s"].append(1 if first_ttd <= 5.0 else 0)
            hits["onset_10s"].append(1 if first_ttd <= 10.0 else 0)
    return {
        k: round(float(np.mean(v)), 6) if v else float("nan")
        for k, v in hits.items()
    }


def compute_event_f1_ttd_and_oog(
    pred_segs_list: Sequence[Sequence[Tuple[int, int]]],
    valid_list: Sequence[np.ndarray],
    tiers: Sequence[int],
    win_starts: Sequence[float],
    seg_starts: Sequence[np.ndarray],
    seg_ends: Sequence[np.ndarray],
    seg_valid: Sequence[np.ndarray],
    ignore_masks: Optional[Sequence[np.ndarray]] = None,
    iou_thr: float = 0.5,
) -> Dict[str, Any]:
    """Compute Event-F1@IoU=0.5, Median TTD, `pos_oog_fp`, and `steal_gt3s`."""
    tp = fp = fn = pos_oog_fp = steal_gt3s = 0
    ttds: List[float] = []
    ttds_signed: List[float] = []
    for i, (psegs, val, tier, ws, sst, sed, sva) in enumerate(
        zip(pred_segs_list, valid_list, tiers, win_starts, seg_starts, seg_ends, seg_valid)
    ):
        v_idx = np.where(np.asarray(val, dtype=bool))[0]
        if v_idx.size == 0:
            continue
        win_end = float(ws) + float(int(v_idx[-1]) + 1)
        ign = np.asarray(ignore_masks[i], dtype=bool) if ignore_masks is not None else np.zeros(len(val), dtype=bool)

        gt_segs: List[Tuple[float, float]] = []
        if int(tier) == TIER1_BSB_GOLD:
            for si in range(int(sva.shape[0])):
                if float(sva[si]) < 0.5:
                    continue
                st_c = max(float(ws), float(sst[si]))
                ed_c = min(win_end, float(sed[si]))
                if ed_c > st_c + 0.5:
                    gt_segs.append((st_c, ed_c))

        if int(tier) == TIER0_CLEAN_HN:
            for ps, pe in psegs:
                sl = ign[max(0, ps) : min(len(ign), pe)]
                if sl.size > 0 and bool(sl.all()):
                    continue
                fp += 1
            continue

        if int(tier) == TIER1_BSB_GOLD:
            matched: Set[int] = set()
            for ps, pe in psegs:
                p_start = float(ws) + float(ps)
                p_end = float(ws) + float(pe)
                sl = ign[max(0, ps) : min(len(ign), pe)]
                if sl.size > 0 and bool(sl.all()):
                    continue
                if not gt_segs:
                    fp += 1
                    pos_oog_fp += 1
                    continue
                best_j, best_iou = -1, 0.0
                overlaps_any = False
                for j, (gs, ge) in enumerate(gt_segs):
                    inter = max(0.0, min(p_end, ge) - max(p_start, gs))
                    if inter > 0.0:
                        overlaps_any = True
                    if j in matched:
                        continue
                    union = max(1e-6, max(p_end, ge) - min(p_start, gs))
                    iou = inter / union
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= iou_thr:
                    tp += 1
                    matched.add(best_j)
                    gs, ge = gt_segs[best_j]
                    # Compute non-ignored boundary steal strictly on matched GT segment.
                    left_bleed = 0.0
                    right_bleed = 0.0
                    gs_sec = int(max(0, math.floor(gs - float(ws))))
                    ge_sec = int(min(len(ign), math.ceil(ge - float(ws))))
                    if ps < gs_sec:
                        l_sl = ign[max(0, ps) : min(len(ign), gs_sec)]
                        left_bleed = float(np.sum(~l_sl)) if l_sl.size > 0 else max(0.0, gs - p_start)
                    if pe > ge_sec:
                        r_sl = ign[max(0, ge_sec) : min(len(ign), pe)]
                        right_bleed = float(np.sum(~r_sl)) if r_sl.size > 0 else max(0.0, p_end - ge)
                    if left_bleed + right_bleed > 3.0:
                        steal_gt3s += 1
                    ttd_signed = p_start + 1.0 - gs
                    ttds.append(max(0.0, ttd_signed))
                    ttds_signed.append(ttd_signed)
                else:
                    fp += 1
                    if not overlaps_any:
                        pos_oog_fp += 1
            fn += len(gt_segs) - len(matched)

    prec = float(tp) / float(max(1, tp + fp))
    rec = float(tp) / float(max(1, tp + fn))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "event_f1_iou05": round(f1, 6),
        "median_ttd_s": round(float(np.median(ttds)), 4) if ttds else float("nan"),
        "median_ttd_signed_s": round(float(np.median(ttds_signed)), 4) if ttds_signed else float("nan"),
        "pos_oog_fp": int(pos_oog_fp),
        "steal_gt3s": int(steal_gt3s),
    }


def up_clustered_paired_bootstrap(
    cand_by_up: Mapping[Any, float],
    ref_by_up: Mapping[Any, float],
    *,
    n_boot: int = 2000,
    seed: int = 20260500,
) -> Dict[str, Any]:
    """Deterministic UP-clustered paired bootstrap CI & two-sided p-value."""
    keys = sorted(set(cand_by_up.keys()) & set(ref_by_up.keys()), key=str)
    if not keys:
        return {"n_ups": 0, "mean_delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_two_sided": 1.0}
    diffs = np.array([float(cand_by_up[k]) - float(ref_by_up[k]) for k in keys], dtype=np.float64)
    n = int(diffs.shape[0])
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)
    p_hi = float((boot_means >= 0.0).mean())
    p_lo = float((boot_means <= 0.0).mean())
    return {
        "n_ups": n,
        "mean_delta": round(float(diffs.mean()), 6),
        "ci95_lo": round(float(np.quantile(boot_means, 0.025)), 6),
        "ci95_hi": round(float(np.quantile(boot_means, 0.975)), 6),
        "p_two_sided": round(min(1.0, 2.0 * min(p_hi, p_lo)), 6),
    }


# ---------------------------------------------------------------------------
# 4. Dual-Target Rehydration, Fresh-ORT Parity & Direct Exported Meta Checks
# ---------------------------------------------------------------------------

def _measure_ort_1t_latency(sess: Any, feeds: Mapping[str, np.ndarray], iters: int = 12) -> Dict[str, float]:
    for _ in range(3):
        sess.run(None, dict(feeds))
    dts: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, dict(feeds))
        dts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(float(np.median(dts)), 3),
        "p95_ms": round(float(np.quantile(dts, 0.95)), 3),
    }


def _audit_meta_triad_direct(triad_bytes: bytes) -> Dict[str, Any]:
    """Verify Meta drift0===0.0, monotonicity, and Q11 identity fallback on exported bytes."""
    triad_info = OmniMetaV500Head.verify_triad_bytes(triad_bytes)
    if hasattr(OmniMetaV500Head, "from_triad_bytes"):
        head = OmniMetaV500Head.from_triad_bytes(triad_bytes).eval()
        loaded_from_triad = True
    else:
        head = OmniMetaV500Head().eval()
        loaded_from_triad = False
    head.meta_t_ai.set_active(True)
    head.meta_t_promo.set_active(True)
    head.meta_av.set_active(True)

    z = torch.linspace(-6.0, 6.0, 241, dtype=torch.float32)
    x48 = torch.rand(241, 48, dtype=torch.float32)
    x20 = torch.rand(241, 20, dtype=torch.float32)
    x37 = torch.rand(241, 37, dtype=torch.float32)
    with torch.no_grad():
        # Exact zero-drift when masks are all-zero
        ai_d0 = _u32_xor_max(head.forward_ai(z, x48, torch.zeros(241, 7)).numpy(), z.numpy())
        pr_d0 = _u32_xor_max(head.forward_promo(z, x20, torch.zeros(241, 5)).numpy(), z.numpy())
        av_d0 = _u32_xor_max(head.forward_av(z, x37, torch.zeros(241, 6)).numpy(), z.numpy())
        # Strict finite-diff check holding x fixed
        x48_fix = x48[:1].expand(241, 48)
        zf_fix = head.forward_ai(z, x48_fix, torch.ones(241, 7))
        if not bool((zf_fix[1:] > zf_fix[:-1]).all().item()):
            raise AssertionError("Meta forward_ai not strictly increasing for fixed x48")
    # Exact autograd dual-tail monotonicity ∂z_fused/∂z >= 1.0 across all 3 heads at random (z, x)
    min_dz_heads: Dict[str, float] = {}
    for hname, fn, x_in, m_in in (
        ("ai", head.forward_ai, x48, torch.ones(241, 7)),
        ("promo", head.forward_promo, x20, torch.ones(241, 5)),
        ("av", head.forward_av, x37, torch.ones(241, 6)),
    ):
        zg = z.clone().detach().requires_grad_(True)
        zo = fn(zg, x_in, m_in)
        grad_z = torch.autograd.grad(zo.sum(), zg, retain_graph=False)[0]
        min_dz_heads[hname] = float(grad_z.min().item())
    min_dz = min(min_dz_heads.values())
    with torch.no_grad():
        # Q11 exact identity fallback (alpha=0)
        head.set_identity_fallback()
        q11_ai = _u32_xor_max(head.forward_ai(z, x48, torch.ones(241, 7)).numpy(), z.numpy())
        q11_pr = _u32_xor_max(head.forward_promo(z, x20, torch.ones(241, 5)).numpy(), z.numpy())
        q11_av = _u32_xor_max(head.forward_av(z, x37, torch.ones(241, 6)).numpy(), z.numpy())

    drift0 = max(ai_d0, pr_d0, av_d0)
    q11_xor = max(q11_ai, q11_pr, q11_av)
    if drift0 != 0:
        raise AssertionError(f"Meta zero-mask drift0_u32_xor={drift0}")
    if q11_xor != 0:
        raise AssertionError(f"Q11 identity fallback u32_xor={q11_xor}")
    if min_dz < 1.0:
        raise AssertionError(f"Meta autograd monotonicity violated: {min_dz_heads}")
    return {
        "triad_crc_verified": True,
        "loaded_from_triad": loaded_from_triad,
        "triad_sections": triad_info.get("sections", triad_info),
        "meta_drift0_u32_xor": int(drift0),
        "meta_q11_identity_u32_xor": int(q11_xor),
        "meta_ai_min_dz": round(min_dz_heads["ai"], 6),
        "meta_min_dz_all": {k: round(v, 6) for k, v in min_dz_heads.items()},
    }


def _build_skel_ort_feeds(
    sname: str,
    sess: Any,
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    *,
    batch_size: int = 2,
    seq_len: Optional[int] = None,
    mel_len: Optional[int] = None,
    out_sec: Optional[int] = None,
    live_flag: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Tuple[torch.Tensor, ...]]:
    """Build deterministic numpy ORT feeds and matching PyTorch reference outputs for any of 6/6 skeletons."""
    inps = {i.name: list(i.shape) for i in sess.get_inputs()}

    def _dim(shape: Sequence[Any], idx: int, default: int) -> int:
        if idx < len(shape) and isinstance(shape[idx], int) and shape[idx] > 0:
            return int(shape[idx])
        return int(default)

    def _is_dyn(shape: Sequence[Any], idx: int) -> bool:
        return idx < len(shape) and (not isinstance(shape[idx], int) or shape[idx] <= 0)

    def _pick_len(shape: Sequence[Any], idx: int, desired: int, cap: int) -> int:
        if not _is_dyn(shape, idx):
            return _dim(shape, idx, desired)
        return max(1, min(int(desired), int(cap)))

    if sname == _V500_R0_SKEL:
        ts = inps["token_ids"]
        b = _dim(ts, 0, batch_size) if not _is_dyn(ts, 0) else int(batch_size)
        l = _pick_len(ts, 1, seq_len or 16, cfg.max_len)
        t_ids = torch.randint(1, min(64, cfg.vocab_size), (b, l), dtype=torch.int32)
        t_msk = torch.ones(b, l, dtype=torch.float32)
        feeds = {"token_ids": t_ids.numpy(), "attn_mask": t_msk.numpy()}
        if "eg_ids" in inps:
            eg_ids = torch.randint(0, cfg.engram_prime_mod, (b, cfg.engram_heads, l), dtype=torch.int32)
            feeds["eg_ids"] = eg_ids.numpy()
            with torch.no_grad():
                pt_out = _R0ExportWrap(model_cpu)(t_ids, t_msk, eg_ids)
        else:
            with torch.no_grad():
                pt_out = _R0ExportWrap(model_cpu)(t_ids, t_msk)
        return feeds, tuple(pt_out)

    if sname == _V500_TEXT_SKEL:
        ts = inps["token_ids"]
        b = _dim(ts, 0, batch_size) if not _is_dyn(ts, 0) else int(batch_size)
        l = _pick_len(ts, 1, seq_len or 64, cfg.max_len)
        t_ids = torch.randint(1, min(64, cfg.vocab_size), (b, l), dtype=torch.int32)
        t_msk = torch.ones(b, l, dtype=torch.float32)
        eg_ids = torch.randint(0, cfg.engram_prime_mod, (b, cfg.engram_heads, l), dtype=torch.int32)
        ts20 = torch.randn(b, l, cfg.tok_side_dim, dtype=torch.float32)
        feeds = {"token_ids": t_ids.numpy(), "attn_mask": t_msk.numpy(), "eg_ids": eg_ids.numpy(), "tok_side20": ts20.numpy()}
        with torch.no_grad():
            pt_out = _TextExportWrap(model_cpu)(t_ids, t_msk, eg_ids, ts20)
        return feeds, tuple(pt_out)

    if sname == _V500_AUD_SKEL:
        ms = inps["mel"]
        b = _dim(ms, 0, batch_size) if not _is_dyn(ms, 0) else int(batch_size)
        ml = _pick_len(ms, 1, mel_len or (6000 if cfg.dim == 384 else 592), 6000)
        n_mels = _dim(ms, 2, cfg.n_mels)
        mel = torch.randn(b, ml, n_mels, dtype=torch.float32)
        feeds = {"mel": mel.numpy()}
        if "ring_state" in inps:
            rs = inps["ring_state"]
            ring_len = _dim(rs, 1, max(1, cfg.dim))
            ring_c = _dim(rs, 2, cfg.dim) if len(rs) >= 3 else None
            if ring_c is not None:
                ring = torch.zeros(b, ring_len, ring_c, dtype=torch.float32)
            else:
                ring = torch.zeros(b, ring_len, dtype=torch.float32)
            feeds["ring_state"] = ring.numpy()
        else:
            ring = torch.zeros(b, 0, cfg.dim, dtype=torch.float32)
        with torch.no_grad():
            pt_out = _AudExportWrap(model_cpu)(mel, ring)
        return feeds, tuple(pt_out)

    if sname == _V500_VIS_SKEL:
        fs = inps["frames"]
        b = _dim(fs, 0, batch_size) if not _is_dyn(fs, 0) else int(batch_size)
        if len(fs) == 5:
            nf = _dim(fs, 1, 2)
            ch = _dim(fs, 2, 3)
            h = _dim(fs, 3, 192 if cfg.dim == 384 else 64)
            w = _dim(fs, 4, 320 if cfg.dim == 384 else 64)
            frames = torch.randn(b, nf, ch, h, w, dtype=torch.float32)
        else:
            ch = _dim(fs, 1, 3)
            h = _dim(fs, 2, 192 if cfg.dim == 384 else 64)
            w = _dim(fs, 3, 320 if cfg.dim == 384 else 64)
            frames = torch.randn(b, ch, h, w, dtype=torch.float32)
        feeds = {"frames": frames.numpy()}
        with torch.no_grad():
            pt_out = _VisExportWrap(model_cpu)(frames)
        return feeds, tuple(pt_out)

    if sname == _V500_OMNI_SKEL:
        a_s = inps["aud_tok"]
        v_s = inps["vis_tok"]
        p_s = inps["page_h6"]
        b = _dim(a_s, 0, batch_size) if not _is_dyn(a_s, 0) else int(batch_size)
        na = _dim(a_s, 1, 16)
        nv = _dim(v_s, 1, 8)
        np_ = _dim(p_s, 1, 4)
        d = _dim(a_s, 2, cfg.dim)
        aud_tok = torch.randn(b, na, d, dtype=torch.float32)
        aud_mask = torch.ones(b, na, dtype=torch.float32)
        aud_pos = torch.arange(na, dtype=torch.float32).unsqueeze(0).expand(b, -1) * 16.0
        vis_tok = torch.randn(b, nv, d, dtype=torch.float32)
        vis_mask = torch.ones(b, nv, dtype=torch.float32)
        vis_pos = torch.arange(nv, dtype=torch.float32).unsqueeze(0).expand(b, -1) * 16.0
        page_h6 = torch.randn(b, np_, d, dtype=torch.float32)
        page_mask = torch.ones(b, np_, dtype=torch.float32)
        cbm_vis2 = torch.randn(b, _dim(inps["cbm_vis2"], 1, 2), dtype=torch.float32)
        cbm_aud2 = torch.randn(b, _dim(inps["cbm_aud2"], 1, 2), dtype=torch.float32)
        feeds = {
            "aud_tok": aud_tok.numpy(),
            "aud_mask": aud_mask.numpy(),
            "aud_pos": aud_pos.numpy(),
            "vis_tok": vis_tok.numpy(),
            "vis_mask": vis_mask.numpy(),
            "vis_pos": vis_pos.numpy(),
            "page_h6": page_h6.numpy(),
            "page_mask": page_mask.numpy(),
            "cbm_vis2": cbm_vis2.numpy(),
            "cbm_aud2": cbm_aud2.numpy(),
        }
        wrap = _OmniTempExportWrap(model_cpu)
        call_args: List[torch.Tensor] = [aud_tok, aud_mask, aud_pos, vis_tok, vis_mask, vis_pos, page_h6, page_mask, cbm_vis2, cbm_aud2]
        if "live_flag" in inps:
            lf_t = torch.tensor([float(live_flag)], dtype=torch.float32)
            feeds["live_flag"] = lf_t.numpy()
            call_args.append(lf_t)
        if "sec_grid" in inps:
            sg_s = inps["sec_grid"]
            t_sec = _pick_len(sg_s, 1, out_sec or (60 if cfg.dim == 384 else 8), 120)
            sg_t = torch.arange(t_sec, dtype=torch.float32).unsqueeze(0)
            feeds["sec_grid"] = sg_t.numpy()
            call_args.append(sg_t)
        with torch.no_grad():
            pt_out = wrap(*call_args)
        return feeds, tuple(pt_out)

    if sname == _V500_SYS2_SKEL:
        hs = inps["h_1hz"]
        rs = inps["feat_roi"]
        b = _dim(hs, 0, batch_size) if not _is_dyn(hs, 0) else int(batch_size)
        t_sec = _pick_len(hs, 1, out_sec or (60 if cfg.dim == 384 else 8), 120)
        d = _dim(hs, 2, cfg.dim)
        k_roi = _dim(rs, 1, 4)
        dr = _dim(rs, 2, d)
        h_1hz = torch.randn(b, t_sec, d, dtype=torch.float32)
        feat_roi = torch.randn(b, k_roi, dr, dtype=torch.float32)
        feeds = {"h_1hz": h_1hz.numpy(), "feat_roi": feat_roi.numpy()}
        call_args = [h_1hz, feat_roi]
        if "sec_mask" in inps:
            sm = torch.ones(b, t_sec, dtype=torch.float32)
            if t_sec >= 4:
                sm[:, -2:] = 0.0
            feeds["sec_mask"] = sm.numpy()
            call_args.append(sm)
        if "roi_mask" in inps:
            rm = torch.ones(b, k_roi, dtype=torch.float32)
            if k_roi >= 2:
                rm[:, -1:] = 0.0
            feeds["roi_mask"] = rm.numpy()
            call_args.append(rm)
        with torch.no_grad():
            pt_out = _Sys2ExportWrap(model_cpu)(*call_args)
        if not isinstance(pt_out, (tuple, list)):
            pt_out = (pt_out,)
        return feeds, tuple(pt_out)

    raise ValueError(f"Unsupported skeleton name: {sname!r}")


def audit_rehydrated_onnx_suite(
    unpack_dir: Union[str, Path],
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    *,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Rehydrate ALL 6/6 skeletons across fp32, fp16_mixed & dyn_int8_tier_a and verify ALL parity gates."""
    import onnxruntime as ort

    udir = Path(unpack_dir)
    mgvz_path = udir / "bundle_v12a_omni_v5.mgvz"
    bmap_path = udir / "v500_bind_map.bin"
    skel_names = [fn for fn in BOOTABLE_FILE_ALLOWLIST_V500 if fn.endswith("_fp32.skel.onnx")]
    skel_reports: Dict[str, Any] = {}
    rehyd_dir = udir / "_rehyd_eval"
    rehyd_dir.mkdir(parents=True, exist_ok=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1

    text_fp32_path: Optional[Path] = None
    r0_fp32_path: Optional[Path] = None
    all_pt_ort_diffs: Dict[str, float] = {}
    rehyd_targets_by_skel: Dict[str, Dict[str, Any]] = {}
    bucket_checks: Dict[str, Any] = {}

    torch.manual_seed(20260501)
    # 1. Rehydrate, validate, and ORT-verify ALL 6/6 skeletons (FP32 + fp16_mixed + dyn_int8_tier_a)
    for sname in skel_names:
        out_p = rehyd_dir / sname.replace(".skel.onnx", ".rehyd.onnx")
        rehydrate_v500_onnx(udir / sname, mgvz_path, bmap_path, target_mode="fp32", out_path=out_p)
        vr = validate_v500_onnx_graph(out_p, max_rank=4, forbid_cast_int64=True, allow_dyn_int8=False)
        forb = sorted(vr.get("forb", ()))
        if (not bool(vr.get("ok", False))) or forb or int(vr.get("max_rank", 0)) > 4 or int(vr.get("cast_to_int64", 0)) > 0:
            raise AssertionError(f"ONNX gate failed on {sname}: {vr}")

        sess_s = ort.InferenceSession(str(out_p), sess_options=so, providers=["CPUExecutionProvider"])
        base_bs = 1 if sname == _V500_AUD_SKEL else 2
        feeds_s, pt_out_s = _build_skel_ort_feeds(
            sname, sess_s, model_cpu, cfg,
            batch_size=base_bs,
            seq_len=(12 if smoke_test else 64),
            mel_len=(592 if smoke_test else 6000),
            out_sec=(8 if smoke_test else 60),
            live_flag=1.0,
        )
        ort_out_s = sess_s.run(None, feeds_s)
        if len(ort_out_s) != len(pt_out_s):
            raise AssertionError(f"Output arity mismatch on {sname}: ort={len(ort_out_s)} pt={len(pt_out_s)}")
        s_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out_s, ort_out_s))
        s_rel = max(
            float(np.max(np.abs(p.numpy() - o))) / max(1.0, float(np.max(np.abs(p.numpy()))))
            for p, o in zip(pt_out_s, ort_out_s)
        )
        s_mean = max(float(np.mean(np.abs(p.numpy() - o))) for p, o in zip(pt_out_s, ort_out_s))
        all_pt_ort_diffs[sname] = round(s_diff, 8)
        if sname in (_V500_VIS_SKEL, _V500_OMNI_SKEL):
            anc_idx = -1 if sname == _V500_VIS_SKEL else 2
            anc_d = float(np.max(np.abs(pt_out_s[anc_idx].numpy() - ort_out_s[anc_idx])))
            if anc_d >= 1e-5 or s_rel >= 2.5e-5 or s_mean >= 5e-5 or s_diff >= 1e-4:
                raise AssertionError(
                    f"P1 PT vs ORT mismatch on {sname}: abs={s_diff:.3e} rel={s_rel:.3e} "
                    f"mean={s_mean:.3e} anchor={anc_d:.3e}"
                )
        elif s_rel >= 1e-5 or s_mean >= 1e-5 or s_diff >= 2e-5:
            raise AssertionError(
                f"P1 PT vs ORT mismatch on {sname}: abs={s_diff:.3e} rel={s_rel:.3e} mean={s_mean:.3e}"
            )

        # Dynamic bucket shape parity across B∈{1,4}, L∈{64,128,256,512}, out_sec=60, live_flag∈{0,1}, odd T6=375
        s_buckets: Dict[str, float] = {}
        inp_map = {i.name: list(i.shape) for i in sess_s.get_inputs()}
        if sname in (_V500_R0_SKEL, _V500_TEXT_SKEL):
            ts = inp_map["token_ids"]
            b_list = (1, 2) if smoke_test else (1, 4)
            l_list = [x for x in ((16, 64) if smoke_test else (64, 128, 256, 512)) if x <= cfg.max_len]
            if not isinstance(ts[0], int) or ts[0] <= 0:
                if not isinstance(ts[1], int) or ts[1] <= 0:
                    for bb in b_list:
                        for ll in l_list:
                            fb, pb = _build_skel_ort_feeds(sname, sess_s, model_cpu, cfg, batch_size=bb, seq_len=ll)
                            ob = sess_s.run(None, fb)
                            db = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                            db_rel = max(
                                float(np.max(np.abs(p.numpy() - o))) / max(1.0, float(np.max(np.abs(p.numpy()))))
                                for p, o in zip(pb, ob)
                            )
                            db_mean = max(float(np.mean(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                            s_buckets[f"B{bb}_L{ll}"] = round(db, 8)
                            if db_rel >= 1e-5 or db_mean >= 1e-5 or db >= 2e-5:
                                raise AssertionError(
                                    f"Dynamic bucket P1 fail on {sname} B{bb}_L{ll}: "
                                    f"abs={db:.3e} rel={db_rel:.3e} mean={db_mean:.3e}"
                                )
        elif sname == _V500_VIS_SKEL:
            fs = inp_map["frames"]
            if not isinstance(fs[0], int) or fs[0] <= 0:
                for bb in (1, 4):
                    fb, pb = _build_skel_ort_feeds(sname, sess_s, model_cpu, cfg, batch_size=bb)
                    ob = sess_s.run(None, fb)
                    db = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                    db_rel = max(
                        float(np.max(np.abs(p.numpy() - o))) / max(1.0, float(np.max(np.abs(p.numpy()))))
                        for p, o in zip(pb, ob)
                    )
                    db_mean = max(float(np.mean(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                    db_cbm = float(np.max(np.abs(pb[-1].numpy() - ob[-1])))
                    s_buckets[f"B{bb}"] = round(db, 8)
                    s_buckets[f"B{bb}_rel"] = round(db_rel, 8)
                    if db_cbm >= 1e-5 or db_mean >= 2e-5 or db >= 1e-4:
                        raise AssertionError(
                            f"Dynamic bucket P1 fail on {sname} B{bb}: abs={db:.3e} rel={db_rel:.3e} "
                            f"mean={db_mean:.3e} cbm={db_cbm:.3e}"
                        )
        elif sname == _V500_OMNI_SKEL and "live_flag" in inp_map:
            for lf in (1.0, 0.0):
                fb, pb = _build_skel_ort_feeds(
                    sname, sess_s, model_cpu, cfg, batch_size=1, out_sec=(8 if smoke_test else 60), live_flag=lf,
                )
                ob = sess_s.run(None, fb)
                db = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                db_rel = max(
                    float(np.max(np.abs(p.numpy() - o))) / max(1.0, float(np.max(np.abs(p.numpy()))))
                    for p, o in zip(pb, ob)
                )
                db_mean = max(float(np.mean(np.abs(p.numpy() - o))) for p, o in zip(pb, ob))
                db_anc = float(np.max(np.abs(pb[2].numpy() - ob[2])))
                s_buckets[f"live{int(lf)}"] = round(db, 8)
                s_buckets[f"live{int(lf)}_mean"] = round(db_mean, 8)
                if db_anc >= 1e-5 or db_rel >= 2.5e-5 or db_mean >= 5e-5 or db >= 1e-4:
                    raise AssertionError(
                        f"omni_temp P1 fail live={lf}: abs={db:.3e} rel={db_rel:.3e} mean={db_mean:.3e} anchor={db_anc:.3e}"
                    )
        elif sname == _V500_AUD_SKEL:
            s_buckets["odd_T6_mel"] = float(feeds_s["mel"].shape[1])
        bucket_checks[sname] = s_buckets

        skel_reports[sname] = {
            "forbidden_ops": forb,
            "max_rank": int(vr.get("max_rank", 0)),
            "cast_to_int64": int(vr.get("cast_to_int64", 0)),
            "pt_ort_max_diff": round(s_diff, 8),
            "pt_ort_rel_diff": round(s_rel, 8),
            "n_outputs": len(ort_out_s),
            "buckets": s_buckets,
        }

        # Rehydrate fp16_mixed & dyn_int8_tier_a on ALL 6/6 skeletons (strict assertions!)
        per_skel_t: Dict[str, Any] = {}
        for tmode, allow_d8 in (("fp16_mixed", False), ("dyn_int8_tier_a", True)):
            tgt_p = rehyd_dir / sname.replace("_fp32.skel.onnx", f".{tmode}.onnx")
            rehydrate_v500_onnx(udir / sname, mgvz_path, bmap_path, target_mode=tmode, out_path=tgt_p)
            vr_t = validate_v500_onnx_graph(tgt_p, max_rank=4, forbid_cast_int64=True, allow_dyn_int8=allow_d8)
            forb_t = sorted(vr_t.get("forb", ()))
            entry_info: Dict[str, Any] = {
                "ok": bool(vr_t.get("ok", False)) and (not forb_t) and int(vr_t.get("max_rank", 0)) <= 4 and int(vr_t.get("cast_to_int64", 0)) == 0,
                "forbidden_ops": forb_t,
                "max_rank": int(vr_t.get("max_rank", 0)),
                "cast_to_int64": int(vr_t.get("cast_to_int64", 0)),
                "size_kib": round(tgt_p.stat().st_size / 1024.0, 2),
            }
            if not entry_info["ok"]:
                raise AssertionError(f"Rehydrated {tmode} gate failed on {sname}: {entry_info}")
            s_t = ort.InferenceSession(str(tgt_p), sess_options=so, providers=["CPUExecutionProvider"])
            o_t = s_t.run(None, feeds_s)
            entry_info["finite"] = all(bool(np.isfinite(x).all()) for x in o_t)
            if not entry_info["finite"]:
                raise AssertionError(f"Non-finite output on {sname} ({tmode})")
            entry_info["cos_vs_fp32"] = round(min(_cosine_sim(a, b) for a, b in zip(ort_out_s[:2], o_t[:2])), 6)
            per_skel_t[tmode] = entry_info
        rehyd_targets_by_skel[sname] = per_skel_t

        if sname == _V500_TEXT_SKEL:
            text_fp32_path = out_p
        elif sname == _V500_R0_SKEL:
            r0_fp32_path = out_p

    assert text_fp32_path is not None

    # 2. Fresh-ORT 1T CPU determinism, P1 pad invariance, and latency sweep L∈{64,128,256,512} on text
    sess_fp32 = ort.InferenceSession(str(text_fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp_shapes = {i.name: list(i.shape) for i in sess_fp32.get_inputs()}
    tok_shape = inp_shapes.get("token_ids", [1, 16])
    b_ort = tok_shape[0] if isinstance(tok_shape[0], int) and tok_shape[0] > 0 else 2
    seq_len = tok_shape[1] if len(tok_shape) > 1 and isinstance(tok_shape[1], int) and tok_shape[1] > 0 else (12 if smoke_test else 64)
    t_ids = torch.randint(1, min(64, cfg.vocab_size), (b_ort, seq_len), dtype=torch.int32)
    t_msk = torch.ones(b_ort, seq_len, dtype=torch.float32)
    eg_ids = torch.randint(0, cfg.engram_prime_mod, (b_ort, cfg.engram_heads, seq_len), dtype=torch.int32)
    ts20 = torch.randn(b_ort, seq_len, cfg.tok_side_dim, dtype=torch.float32)
    feeds = {
        "token_ids": t_ids.numpy(),
        "attn_mask": t_msk.numpy(),
        "eg_ids": eg_ids.numpy(),
        "tok_side20": ts20.numpy(),
    }

    ort_out_1 = sess_fp32.run(None, feeds)
    ort_out_2 = sess_fp32.run(None, feeds)
    ort_det_xor = max(_u32_xor_max(a, b) for a, b in zip(ort_out_1, ort_out_2))
    with torch.no_grad():
        pt_out = _TextExportWrap(model_cpu)(t_ids, t_msk, eg_ids, ts20)
    pt_ort_max_diff = max(all_pt_ort_diffs.values())
    text_pt_ort_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out, ort_out_1))

    # P1 pad invariance (append 4 zero-masked pad tokens)
    pad_k = 4
    t_ids_p = torch.cat([t_ids, torch.zeros(b_ort, pad_k, dtype=torch.int32)], dim=1)
    t_msk_p = torch.cat([t_msk, torch.zeros(b_ort, pad_k, dtype=torch.float32)], dim=1)
    eg_ids_p = torch.cat([eg_ids, torch.zeros(b_ort, cfg.engram_heads, pad_k, dtype=torch.int32)], dim=2)
    ts20_p = torch.cat([ts20, torch.zeros(b_ort, pad_k, cfg.tok_side_dim, dtype=torch.float32)], dim=1)
    with torch.no_grad():
        pt_pad = _TextExportWrap(model_cpu)(t_ids_p, t_msk_p, eg_ids_p, ts20_p)
    p1_max_diff = max(float(np.max(np.abs(a.numpy() - b.numpy()))) for a, b in zip(pt_out[:2], pt_pad[:2]))

    lat_1t = _measure_ort_1t_latency(sess_fp32, feeds, iters=6 if smoke_test else 20)
    lat_1t_by_len: Dict[str, Dict[str, float]] = {}
    if not isinstance(tok_shape[1], int) or tok_shape[1] <= 0:
        sweep_lens = [x for x in ((16, 64) if smoke_test else (64, 128, 256, 512)) if x <= cfg.max_len]
        for ll in sweep_lens:
            fl, _ = _build_skel_ort_feeds(_V500_TEXT_SKEL, sess_fp32, model_cpu, cfg, batch_size=1, seq_len=ll)
            lat_1t_by_len[f"L{ll}"] = _measure_ort_1t_latency(sess_fp32, fl, iters=4 if smoke_test else 12)
    rehyd_targets = rehyd_targets_by_skel[_V500_TEXT_SKEL]
    peak_rss_mib = _get_peak_rss_mib()

    # 3. F6_u32_xor === 0 (promo head perturbation must NOT touch AI logits)
    saved_pr = model_cpu.b1_text.pr_cls3.weight.detach().clone()
    with torch.no_grad():
        ai_base = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"].numpy().copy()
        model_cpu.b1_text.pr_cls3.weight.add_(1.5)
        ai_pert = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"].numpy().copy()
        model_cpu.b1_text.pr_cls3.weight.copy_(saved_pr)
    f6_xor = _u32_xor_max(ai_base, ai_pert)

    # 4. Pre-fusion CBM R00..R05 zero-crosstalk & Live (0,0) causal_diff === 0.0 (perturb t >= 1.0s!)
    frames = torch.randn(2, 2, 3, 64, 64)
    mel = torch.randn(2, 160, cfg.n_mels)
    batch_live = {
        "mel": mel,
        "frames": frames,
        "page_input_ids": torch.randint(1, min(64, cfg.vocab_size), (2, 4), dtype=torch.int32),
        "page_attn_mask": torch.ones(2, 4, dtype=torch.float32),
        "out_sec": 8,
    }
    with torch.no_grad():
        lo_base = model_cpu.forward_omni(batch_live, live_causal=True)
        mel_future = mel.clone()
        mel_future[:, 100:, :] += 25.0
        lo_aud = model_cpu.forward_omni(dict(batch_live, mel=mel_future), live_causal=True)
        frames_pert = frames.clone()
        frames_pert += 12.0
        lo_vis = model_cpu.forward_omni(dict(batch_live, frames=frames_pert), live_causal=True)

    pre_vis_xor = _u32_xor_max(lo_base["cbm14_pre_6"][:, 0:2].numpy(), lo_aud["cbm14_pre_6"][:, 0:2].numpy())
    pre_aud_xor = _u32_xor_max(lo_base["cbm14_pre_6"][:, 2:4].numpy(), lo_vis["cbm14_pre_6"][:, 2:4].numpy())
    pre_page_xor = max(
        _u32_xor_max(lo_base["cbm14_pre_6"][:, 4:6].numpy(), lo_aud["cbm14_pre_6"][:, 4:6].numpy()),
        _u32_xor_max(lo_base["cbm14_pre_6"][:, 4:6].numpy(), lo_vis["cbm14_pre_6"][:, 4:6].numpy()),
    )
    live_early_causal_diff = float(
        np.max(np.abs(lo_base["promo_logit_1hz"][:, :1].numpy() - lo_aud["promo_logit_1hz"][:, :1].numpy()))
    )
    live_sys2_max = float(lo_base["z_sys2_delta"].abs().max().item())

    # 5. Direct exported meta_v500_triad.bin verification
    meta_rep = _audit_meta_triad_direct((udir / "meta_v500_triad.bin").read_bytes())

    assert ort_det_xor == 0, f"ORT non-determinism u32_xor={ort_det_xor}"
    assert text_pt_ort_diff < 1e-5, f"Text PT vs ORT mismatch={text_pt_ort_diff:.3e} >= 1e-5"
    strict_skel_diff = max(
        (v for k, v in all_pt_ort_diffs.items() if k not in (_V500_VIS_SKEL, _V500_OMNI_SKEL)),
        default=0.0,
    )
    deep_skel_diff = max(
        (v for k, v in all_pt_ort_diffs.items() if k in (_V500_VIS_SKEL, _V500_OMNI_SKEL)),
        default=0.0,
    )
    assert strict_skel_diff < 1e-5, f"Strict skeleton PT vs ORT mismatch={strict_skel_diff:.3e} >= 1e-5"
    assert deep_skel_diff < 1e-4, f"Deep multimodal skeleton FP32 ULP diff={deep_skel_diff:.3e} >= 1e-4"
    assert p1_max_diff < 1e-5, f"P1 pad invariance failed={p1_max_diff}"
    assert f6_xor == 0, f"F6_u32_xor={f6_xor}"
    assert pre_vis_xor == 0 and pre_aud_xor == 0 and pre_page_xor == 0, (
        f"Pre-fusion CBM crosstalk: vis={pre_vis_xor}, aud={pre_aud_xor}, page={pre_page_xor}"
    )
    assert live_sys2_max == 0.0, f"Sys2 leaked into Live mode: {live_sys2_max}"

    return {
        "skeletons": skel_reports,
        "rehydrate_targets": rehyd_targets,
        "rehydrate_targets_all_6": rehyd_targets_by_skel,
        "pt_ort_max_diff_by_skel": all_pt_ort_diffs,
        "pt_ort_max_diff": round(pt_ort_max_diff, 8),
        "ort_det_u32_xor": int(ort_det_xor),
        "p1_pad_max_diff": round(p1_max_diff, 8),
        "f6_u32_xor": int(f6_xor),
        "cbm_pre_vis_u32_xor": int(pre_vis_xor),
        "cbm_pre_aud_u32_xor": int(pre_aud_xor),
        "cbm_pre_page_u32_xor": int(pre_page_xor),
        "live_early_causal_diff": round(live_early_causal_diff, 8),
        "live_sys2_max": round(live_sys2_max, 8),
        "latency_1t_text": lat_1t,
        "latency_1t_text_by_len": lat_1t_by_len,
        "peak_rss_mib": peak_rss_mib,
        "bucket_checks": bucket_checks,
        "meta_direct": meta_rep,
        "cbm14_len": len(CBM_V5_14D),
        "_text_fp32_onnx_path": str(text_fp32_path),
        "_r0_fp32_onnx_path": str(r0_fp32_path) if r0_fp32_path is not None else "",
    }


# ---------------------------------------------------------------------------
# 5. Main Bundle Evaluation Entrypoint (Exact Gate-A + Wave P1-B Contract)
# ---------------------------------------------------------------------------

def _verify_nonstub_assets(unpack_dir: Path, *, strict: bool = False) -> Dict[str, Any]:
    """Verify real 12,288-token WordPiece JSON and MGLM140 CharLM inside unpacked ZIP."""
    vp = unpack_dir / "bili_zero_unk_wp_v500_12k.json"
    cp = unpack_dir / "charlm_v500.bin"
    vocab_size = 0
    if vp.is_file():
        try:
            vd = json.loads(vp.read_text(encoding="utf-8"))
            if isinstance(vd, dict):
                mv = vd.get("model", {})
                if isinstance(mv, dict) and isinstance(mv.get("vocab"), (dict, list)):
                    vocab_size = len(mv["vocab"])
                elif isinstance(vd.get("vocab"), (dict, list)):
                    vocab_size = len(vd["vocab"])
        except Exception:
            vocab_size = 0
    charlm_bytes = cp.stat().st_size if cp.is_file() else 0
    charlm_magic_ok = False
    if charlm_bytes >= 8:
        with cp.open("rb") as f:
            charlm_magic_ok = (f.read(8) == b"MGLM140\x00")
    vocab_ok = (vocab_size == 12288)
    nonstub_ok = bool(vocab_ok and charlm_magic_ok and charlm_bytes > 64)
    if strict and not nonstub_ok:
        raise AssertionError(
            f"Bundle contains stub/invalid tokenizer or CharLM: "
            f"vocab_size={vocab_size} (need 12288), charlm_magic_ok={charlm_magic_ok}, charlm_bytes={charlm_bytes}"
        )
    return {
        "vocab_size": int(vocab_size),
        "vocab_ok": bool(vocab_ok),
        "charlm_bytes": int(charlm_bytes),
        "charlm_magic_ok": bool(charlm_magic_ok),
        "nonstub_ok": bool(nonstub_ok),
    }


def _check_lora_text_isolation(model_cpu: MeguvizOmniV500Model, cfg: V500OmniConfig) -> Dict[str, Any]:
    """Verify perturbing Block-3 Omni-LoRA leaves pure-text forward_text bit-exact (u32_xor===0)."""
    lora_params = [(n, p) for n, p in model_cpu.named_parameters() if ".lora_" in n]
    if not lora_params:
        return {"has_lora": False, "lora_param_count": 0, "lora_text_u32_xor": 0}
    torch.manual_seed(20260511)
    t_ids = torch.randint(1, min(64, cfg.vocab_size), (2, 16), dtype=torch.int32)
    t_msk = torch.ones(2, 16, dtype=torch.float32)
    eg_ids = torch.randint(0, cfg.engram_prime_mod, (2, cfg.engram_heads, 16), dtype=torch.int32)
    ts20 = torch.randn(2, 16, cfg.tok_side_dim, dtype=torch.float32)
    saved = [(p, p.detach().clone()) for _n, p in lora_params]
    try:
        with torch.no_grad():
            o0 = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)
            for _n, p in lora_params:
                p.add_(5.0)
            o1 = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)
    finally:
        with torch.no_grad():
            for p, orig in saved:
                p.copy_(orig)
    xor_max = max(
        _u32_xor_max(o0[k].numpy(), o1[k].numpy())
        for k in ("logit_ai_3", "logit_pr_3", "z_ai", "z_pr")
        if k in o0 and k in o1
    )
    if xor_max != 0:
        raise AssertionError(f"Omni-LoRA leaked into pure forward_text: lora_text_u32_xor={xor_max}")
    return {"has_lora": True, "lora_param_count": len(lora_params), "lora_text_u32_xor": int(xor_max)}


def _compute_brier_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0 or y.size == 0:
        return float("nan"), float("nan")
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        msk = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if not bool(msk.any()):
            continue
        ece += (float(msk.sum()) / n) * abs(float(p[msk].mean()) - float(y[msk].mean()))
    return brier, float(ece)


def _apply_plateau_3zone_np(z_bin: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    """Exact mirror of train_v500_omni calibration on unified z_bin (supports v240_3zone_monotonic LUT & legacy 5-key)."""
    if str(params.get("mode") or "") in ("v240_3zone_monotonic", "monotonic_lut") and "lut_z" in params and "lut_p" in params:
        kz = np.asarray(params["lut_z"], dtype=np.float64)
        kp = np.asarray(params["lut_p"], dtype=np.float64)
        return np.clip(np.interp(np.asarray(z_bin, dtype=np.float64), kz, kp), 0.0, 1.0)
    z0 = float(params["z_thr"])
    s_lo = float(params["s_lo"])
    s_mid = float(params["s_mid"])
    s_hi = float(params["s_hi"])
    w_mid = float(params["w_mid"])
    d = np.asarray(z_bin, dtype=np.float64) - z0
    s = np.where(
        d < -w_mid,
        s_lo * (d + w_mid) - s_mid * w_mid,
        np.where(d > w_mid, s_hi * (d - w_mid) + s_mid * w_mid, s_mid * d),
    )
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


def _eval_text_cal_cert(
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    rows: Sequence[Dict[str, Any]],
    *,
    vocab_path: Optional[Union[str, Path]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    thr_ai: float = 0.0,
    cal_3zone: Optional[Mapping[str, Any]] = None,
    cal_3zone_posterior: Optional[Mapping[str, Any]] = None,
    cal_promo: Optional[Mapping[str, Any]] = None,
    ivap_lut: Optional[IvapLutF32] = None,
    meta_head: Optional[OmniMetaV500Head] = None,
    r0_routing: Optional[Mapping[str, Any]] = None,
    long_focal_router: Optional[Mapping[str, Any]] = None,
    strict_cert_only: bool = True,
    max_items: int = 0,
) -> Dict[str, Any]:
    """Run real pure-text evaluation strictly on cal_cert rows (base + focal + Meta + dual-layer cal + L6 r0)."""
    allowed_roles = ("cert", 2, "2") if strict_cert_only else (None, "cert", 2, "2")
    cert_rows = [dict(r) for r in rows if r.get("cal_role") in allowed_roles]
    if max_items > 0:
        cert_rows = cert_rows[:max_items]
    if not cert_rows:
        return {"n_eval_text": 0, "status": "empty_cert_rows"}

    ev_dev = torch.device("cuda:0" if (torch.cuda.is_available() and len(cert_rows) >= 64) else "cpu")
    model_cpu.to(ev_dev).eval()
    try:
        if hasattr(model_cpu, "b0_r0") and "r0" in model_cpu.b0_r0 and any(len(str(r.get("text") or "")) >= 260 for r in cert_rows):
            canon_fn_c = getattr(_fw_data, "canonicalize_text_v500", None)
            ct_c = [str(canon_fn_c(str(r.get("text") or ""))[0]) if callable(canon_fn_c) else str(r.get("text") or "") for r in cert_rows]
            pk_c = compute_r0_focal_peak_rel_v500(
                ct_c,
                vocab_path=vocab_path,
                max_len=cfg.max_len,
                r0_max_len=1024,
                min_chars=260,
                engram_prime_mod=cfg.engram_prime_mod,
                model_r0=model_cpu.b0_r0["r0"],
                device=ev_dev,
                batch_size=64,
            )
            for _ic in range(len(cert_rows)):
                if math.isfinite(float(pk_c[_ic])):
                    cert_rows[_ic]["r0_ai_peak_rel"] = float(pk_c[_ic])
    except Exception:
        model_cpu.to("cpu")
        raise

    ds = TextCommentDatasetV500(
        cert_rows,
        max_len=cfg.max_len,
        engram_prime_mod=cfg.engram_prime_mod,
        tokenizer_path=vocab_path,
        charlm_path=charlm_path,
    )
    z_ai_all: List[np.ndarray] = []
    z_pr_all: List[np.ndarray] = []
    z_r0_ai_all: List[np.ndarray] = []
    z_r0_pr_all: List[np.ndarray] = []
    z_ai_full_all: List[np.ndarray] = []
    r0_peak_rel_all: List[np.ndarray] = []
    y_ai_all: List[np.ndarray] = []
    has_ai_all: List[np.ndarray] = []
    y_pr_all: List[np.ndarray] = []
    has_pr_all: List[np.ndarray] = []
    is_q3_all: List[np.ndarray] = []
    raw_texts: List[str] = []

    focal_cfg = long_focal_router if isinstance(long_focal_router, Mapping) else {}
    focal_enabled = bool(focal_cfg.get("enabled", False))
    r0_active = bool(isinstance(r0_routing, Mapping) and r0_routing.get("active", False))
    r0_thr_ai = float(r0_routing.get("thr_ai", r0_routing.get("r0_thr_ai", -1e4))) if isinstance(r0_routing, Mapping) else -1e4
    r0_thr_pr = float(r0_routing.get("thr_pr", r0_routing.get("r0_thr_pr", -1e4))) if isinstance(r0_routing, Mapping) else -1e4

    bs = 256 if ev_dev.type == "cuda" else 64
    n_w = min(4, os.cpu_count() or 1) if (ev_dev.type == "cuda" and len(ds) >= 512) else 0
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=n_w, collate_fn=collate_text_v500, pin_memory=(ev_dev.type == "cuda"),
    )
    tok_fn_cert = getattr(_fw_data, "_load_v500_tokenizer", None)
    tok_o_cert = tok_fn_cert(vocab_path) if (focal_enabled and callable(tok_fn_cert) and vocab_path is not None) else None
    doc_budget_cert = max(0, int(cfg.max_len) - 2)
    try:
        cert_row_offset = 0
        with torch.no_grad():
            for batch in loader:
                tb_ids, tb_msk, tb_eg, tb_ts = _slice_text_batch_to_bucket(batch, cfg.max_len)
                t_ids = tb_ids.to(ev_dev, dtype=torch.int32)
                t_msk = tb_msk.to(ev_dev, dtype=torch.float32)
                eg_ids = tb_eg.to(ev_dev, dtype=torch.int32)
                ts20 = tb_ts.to(ev_dev, dtype=torch.float32)
                out = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)
                za_t = out["z_ai"].float()
                zp_t = out["z_pr"].float()
                rt = batch.get("raw_text", [])
                rt_list = [str(x) for x in rt]
                r0_o = model_cpu.b0_r0["r0"](t_ids, t_msk, eg_ids, return_full=True) if "r0" in model_cpu.b0_r0 else None  # type: ignore[operator]
                if r0_o is not None:
                    if "eba_ai" in model_cpu.b0_r0:
                        za_t = model_cpu.b0_r0["eba_ai"](r0_o[0].float(), za_t).float()  # type: ignore[operator]
                    if "eba_pr" in model_cpu.b0_r0:
                        zp_t = model_cpu.b0_r0["eba_pr"](r0_o[1].float(), zp_t).float()  # type: ignore[operator]
                    if focal_enabled and len(r0_o) >= 3:
                        sub_meta_b: List[Optional[Tuple[int, List[Tuple[int, int]]]]] = []
                        for bi_c, ct_i in enumerate(rt_list):
                            meta_i: Optional[Tuple[int, List[Tuple[int, int]]]] = None
                            if tok_o_cert is not None and ct_i:
                                try:
                                    _, ro_i = _tokenize_with_byte_fallback_offsets_v500(tok_o_cert, ct_i)
                                    if ro_i:
                                        cr_idx = cert_row_offset + bi_c
                                        pk_ci = cert_rows[cr_idx].get("r0_ai_peak_rel") if cr_idx < len(cert_rows) else None
                                        k_idx = _select_3zone_or_head_tail_indices_v500(
                                            len(ro_i),
                                            doc_budget_cert,
                                            r0_ai_peak_rel=(float(pk_ci) if pk_ci is not None else None),
                                        )
                                        meta_i = (len(ct_i), [ro_i[j] for j in k_idx])
                                except Exception:
                                    meta_i = None
                            sub_meta_b.append(meta_i)
                        r0_peak_rel_all.append(
                            _map_span_ai_to_peak_rel_v500(
                                r0_o[2].detach().cpu().numpy().astype(np.float64),
                                tb_msk.numpy().astype(np.float32),
                                sub_meta_b,
                            )
                        )
                    z_ai_full_all.append(za_t.detach().cpu().numpy().astype(np.float64).ravel())
                    if r0_active:
                        ra_t = r0_o[0].float()
                        rp_t = r0_o[1].float()
                        bypass_t = (ra_t <= float(r0_thr_ai)) & (rp_t <= float(r0_thr_pr))
                        za_t = torch.where(bypass_t, ra_t, za_t)
                        zp_t = torch.where(bypass_t, rp_t, zp_t)
                        z_r0_ai_all.append(ra_t.detach().cpu().numpy().astype(np.float64).ravel())
                        z_r0_pr_all.append(rp_t.detach().cpu().numpy().astype(np.float64).ravel())
                else:
                    z_ai_full_all.append(za_t.detach().cpu().numpy().astype(np.float64).ravel())
                z_ai_all.append(za_t.detach().cpu().numpy().astype(np.float64).ravel())
                z_pr_all.append(zp_t.detach().cpu().numpy().astype(np.float64).ravel())
                y_ai_b = batch["y_ai"].detach().cpu().numpy().astype(np.float64).ravel()
                y_ai_all.append(y_ai_b)
                if "has_ai" in batch:
                    has_ai_all.append(batch["has_ai"].detach().cpu().numpy().astype(np.float64).ravel())
                else:
                    has_ai_all.append((y_ai_b >= 0.0).astype(np.float64))
                y_pr_all.append(batch["y_pr"].detach().cpu().numpy().astype(np.float64).ravel())
                has_pr_all.append(batch["has_pr"].detach().cpu().numpy().astype(np.float64).ravel())
                is_q3_all.append(batch["is_q3"].detach().cpu().numpy().astype(np.float64).ravel())
                raw_texts.extend(rt_list)
                cert_row_offset += int(tb_ids.shape[0])
    finally:
        model_cpu.to("cpu")

    z_ai = np.concatenate(z_ai_all)
    z_ai_unbypassed = np.concatenate(z_ai_full_all) if z_ai_full_all else z_ai.copy()
    z_pr = np.concatenate(z_pr_all)
    y_ai_raw = np.concatenate(y_ai_all)
    has_ai = np.concatenate(has_ai_all) > 0.5
    y_ai_bin = (y_ai_raw >= 0.5).astype(np.int32)
    y_pr_bin = (np.concatenate(y_pr_all) >= 0.5).astype(np.int32)
    has_pr = np.concatenate(has_pr_all) > 0.5
    is_q3 = np.concatenate(is_q3_all) > 0.5

    # [ARB-4] Mirror manifest.long_focal_router identically BEFORE Meta / Q3 EVT / cal_3zone / IVAP!
    focal_eval_rep: Dict[str, Any] = {"enabled": focal_enabled, "n_r0_long_over_maxlen": 0, "n_candidates": 0, "n_blended": 0}
    if focal_enabled and len(raw_texts) == len(z_ai):
        fr_min = int(focal_cfg.get("min_chars", 260))
        fr_win = int(focal_cfg.get("win_chars", 160))
        fr_r0_max = int(focal_cfg.get("r0_max_len", 1024))
        pk_arr = np.concatenate(r0_peak_rel_all) if r0_peak_rel_all else np.full((len(z_ai),), float("nan"), dtype=np.float64)
        model_cpu.to(ev_dev).eval()
        try:
            n_r0_long = 0
            if "r0" in model_cpu.b0_r0:
                pk_arr, n_r0_long = compute_r0_focal_peak_rel_v500(  # type: ignore[misc]
                    raw_texts,
                    vocab_path=vocab_path,
                    max_len=cfg.max_len,
                    r0_max_len=fr_r0_max,
                    min_chars=fr_min,
                    engram_prime_mod=cfg.engram_prime_mod,
                    model_r0=model_cpu.b0_r0["r0"],
                    device=ev_dev,
                    packed_peak_rel=pk_arr,
                    batch_size=bs,
                    return_stats=True,
                )
            focal_eval_rep["n_r0_long_over_maxlen"] = int(n_r0_long)
            cand_idx: List[int] = []
            cand_rows_f: List[Dict[str, Any]] = []
            cand_lens: List[int] = []
            for i, ct in enumerate(raw_texts):
                if len(ct) >= fr_min:
                    pk_r = float(pk_arr[i]) if (i < len(pk_arr) and math.isfinite(float(pk_arr[i]))) else None
                    ftxt = _select_focal_window_v500(ct, win_c=fr_win, r0_peak_rel=pk_r)
                    if len(ftxt) >= 36:
                        q_c = sum(1 for ch in ftxt if ch in "「」『』“”\"'《》【】")
                        if min(1.0, float(q_c) / max(4.0, len(ftxt) * 0.08)) < 0.65:
                            cand_idx.append(i)
                            cand_rows_f.append({"text": ftxt, "cal_role": "cert"})
                            cand_lens.append(len(ct))
            focal_eval_rep["n_candidates"] = len(cand_rows_f)
            if cand_rows_f:
                ds_f = TextCommentDatasetV500(
                    cand_rows_f,
                    max_len=cfg.max_len,
                    engram_prime_mod=cfg.engram_prime_mod,
                    tokenizer_path=vocab_path,
                    charlm_path=charlm_path,
                    emit_e1=False,
                )
                ld_f = torch.utils.data.DataLoader(ds_f, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate_text_v500)
                zf_parts: List[np.ndarray] = []
                with torch.no_grad():
                    for bf in ld_f:
                        tbf_ids, tbf_msk, tbf_eg, tbf_ts = _slice_text_batch_to_bucket(bf, cfg.max_len)
                        tf_ids = tbf_ids.to(ev_dev, dtype=torch.int32)
                        tf_msk = tbf_msk.to(ev_dev, dtype=torch.float32)
                        tf_eg = tbf_eg.to(ev_dev, dtype=torch.int32)
                        tf_ts = tbf_ts.to(ev_dev, dtype=torch.float32)
                        of = model_cpu.forward_text(tf_ids, tf_msk, tf_eg, tf_ts)
                        zaf_t = of["z_ai"].float()
                        if "r0" in model_cpu.b0_r0 and "eba_ai" in model_cpu.b0_r0:
                            r0_of = model_cpu.b0_r0["r0"](tf_ids, tf_msk, tf_eg, return_full=True)  # type: ignore[operator]
                            zaf_t = model_cpu.b0_r0["eba_ai"](r0_of[0].float(), zaf_t).float()  # type: ignore[operator]
                        zf_parts.append(zaf_t.detach().cpu().numpy().astype(np.float64).ravel())
                z_ai_f = np.concatenate(zf_parts)
                n_blended = 0
                for idx_c, z_f, c_len in zip(cand_idx, z_ai_f, cand_lens):
                    zn = _apply_focal_blend_v500(float(z_ai[idx_c]), float(z_f), c_len, float(thr_ai), focal_cfg)
                    if zn is not None and zn > float(z_ai[idx_c]):
                        z_ai[idx_c] = zn
                        n_blended += 1
                    zn_u = _apply_focal_blend_v500(float(z_ai_unbypassed[idx_c]), float(z_f), c_len, float(thr_ai), focal_cfg)
                    if zn_u is not None and zn_u > float(z_ai_unbypassed[idx_c]):
                        z_ai_unbypassed[idx_c] = zn_u
                focal_eval_rep["n_blended"] = n_blended
        finally:
            model_cpu.to("cpu")

    # Extract real Meta features when extractor exists; absent groups stay 0-masked (drift0 === 0.0).
    meta_active_ai = bool(meta_head is not None and float(meta_head.meta_t_ai.alpha_active.item()) > 0.5)
    meta_active_pr = bool(meta_head is not None and float(meta_head.meta_t_promo.alpha_active.item()) > 0.5)
    z_ai_meta = z_ai.copy()
    z_pr_meta = z_pr.copy()
    meta_nonzero_rows = 0
    if meta_head is not None and (meta_active_ai or meta_active_pr):
        n_rows = len(cert_rows)
        x48_arr = np.zeros((n_rows, 48), dtype=np.float32)
        m7_arr = np.zeros((n_rows, 7), dtype=np.float32)
        x20_arr = np.zeros((n_rows, 20), dtype=np.float32)
        m5_arr = np.zeros((n_rows, 5), dtype=np.float32)
        ext_fn = getattr(_fw_data, "extract_meta_features_v500", None)
        if callable(ext_fn):
            mf_d = ext_fn(cert_rows, head="all")
            if isinstance(mf_d, Mapping):
                if "meta_x48" in mf_d and "meta_m7" in mf_d:
                    x48_arr = np.asarray(mf_d["meta_x48"], dtype=np.float32).reshape(n_rows, 48)
                    m7_arr = np.asarray(mf_d["meta_m7"], dtype=np.float32).reshape(n_rows, 7)
                if "meta_x20" in mf_d and "meta_m5" in mf_d:
                    x20_arr = np.asarray(mf_d["meta_x20"], dtype=np.float32).reshape(n_rows, 20)
                    m5_arr = np.asarray(mf_d["meta_m5"], dtype=np.float32).reshape(n_rows, 5)
        meta_nonzero_rows = int((m7_arr.sum(axis=1) > 0.0).sum())
        with torch.no_grad():
            if meta_active_ai:
                z_ai_meta = meta_head.forward_ai(
                    torch.from_numpy(z_ai.astype(np.float32)),
                    torch.from_numpy(x48_arr),
                    torch.from_numpy(m7_arr),
                ).numpy().astype(np.float64)
            if meta_active_pr:
                z_pr_meta = meta_head.forward_promo(
                    torch.from_numpy(z_pr.astype(np.float32)),
                    torch.from_numpy(x20_arr),
                    torch.from_numpy(m5_arr),
                ).numpy().astype(np.float64)

    def _bin_ai_stats(scores_arr: np.ndarray) -> Dict[str, Any]:
        if not bool(has_ai.any()):
            return {"auroc": None, "ap": None, "f1_at_thr": 0.0, "tp": 0, "fp": 0, "fn": 0}
        ys = y_ai_bin[has_ai]
        zs = scores_arr[has_ai]
        auc, ap = _auroc_pr_np(ys, zs)
        preds_a = (zs > float(thr_ai)).astype(np.int32)
        tp_a = int(((preds_a == 1) & (ys == 1)).sum())
        fp_a = int(((preds_a == 1) & (ys == 0)).sum())
        fn_a = int(((preds_a == 0) & (ys == 1)).sum())
        p_a = float(tp_a) / float(max(1, tp_a + fp_a))
        r_a = float(tp_a) / float(max(1, tp_a + fn_a))
        f1_a = (2.0 * p_a * r_a / (p_a + r_a)) if (p_a + r_a) > 0.0 else 0.0
        return {
            "auroc": round(auc, 6) if math.isfinite(auc) else None,
            "ap": round(ap, 6) if math.isfinite(ap) else None,
            "f1_at_thr": round(f1_a, 6),
            "tp": tp_a,
            "fp": fp_a,
            "fn": fn_a,
        }

    base_stats = _bin_ai_stats(z_ai)
    meta_stats = _bin_ai_stats(z_ai_meta)

    promo_auroc = float("nan")
    promo_auroc_meta = float("nan")
    promo_brier = float("nan")
    promo_ece = float("nan")
    promo_calibrated = bool(isinstance(cal_promo, Mapping) and str(cal_promo.get("mode") or "") in ("v240_3zone_monotonic", "monotonic_lut"))
    if bool(has_pr.any()):
        promo_auroc, _ = _auroc_pr_np(y_pr_bin[has_pr], z_pr[has_pr])
        promo_auroc_meta, _ = _auroc_pr_np(y_pr_bin[has_pr], z_pr_meta[has_pr])
        probs_pr_cal = _apply_promo_cal_np(z_pr_meta[has_pr], cal_promo)
        promo_brier, promo_ece = _compute_brier_ece(probs_pr_cal, y_pr_bin[has_pr])

    z_bin_all = np.clip(z_ai_meta + math.log(2.0), -30.0, 30.0)
    z_bin = z_bin_all[has_ai] if bool(has_ai.any()) else np.zeros((0,), dtype=np.float64)
    y_cal = y_ai_bin[has_ai] if bool(has_ai.any()) else np.zeros((0,), dtype=np.int32)

    cal_params = _extract_cal_params(cal_3zone)
    if cal_params is not None:
        probs_dec = _apply_plateau_3zone_np(z_bin, cal_params)
        cal_applied = True
    else:
        probs_dec = 1.0 / (1.0 + np.exp(-z_bin))
        cal_applied = False
    brier, ece = _compute_brier_ece(probs_dec, y_cal)

    post_params = _extract_cal_params(cal_3zone_posterior)
    post_brier = post_ece = ivap_brier = ivap_ece = float("nan")
    post_vs_ivap_mean_abs = float("nan")
    post_applied = False
    if post_params is not None:
        probs_post = _apply_plateau_3zone_np(z_bin, post_params)
        post_brier, post_ece = _compute_brier_ece(probs_post, y_cal)
        post_applied = True
    else:
        probs_post = None
    if ivap_lut is not None and z_bin.size > 0:
        probs_ivap = _eval_ivap_mid_np(z_bin, ivap_lut)
        ivap_brier, ivap_ece = _compute_brier_ece(probs_ivap, y_cal)
        if probs_post is not None:
            post_vs_ivap_mean_abs = float(np.mean(np.abs(probs_post - probs_ivap)))

    q3_mask = has_ai & is_q3 & (y_ai_bin == 0)
    if bool(q3_mask.any()) and len(raw_texts) == len(z_ai):
        q3_rep = template_dedup_q3_evt(
            [raw_texts[i] for i in range(len(raw_texts)) if q3_mask[i]],
            z_ai_meta[q3_mask].tolist(),
            [0] * int(q3_mask.sum()),
            thr=float(thr_ai),
        )
    else:
        q3_rep = {"n_raw": 0, "n_templates": 0, "dedup_q3_fpr": float("nan")}

    r0_rep: Optional[Dict[str, Any]] = None
    if r0_active and z_r0_ai_all:
        z_r0_a = np.concatenate(z_r0_ai_all)
        z_r0_p = np.concatenate(z_r0_pr_all)
        bypass = (z_r0_a <= r0_thr_ai) & (z_r0_p <= r0_thr_pr)
        full_ai_pos = has_ai & (z_ai_unbypassed > float(thr_ai))
        true_ai_pos = has_ai & (y_ai_bin == 1)
        true_pr_pos = has_pr & (y_pr_bin == 1)
        ai_fn_vs_full = int((bypass & full_ai_pos).sum())
        ai_fn_true = int((bypass & true_ai_pos).sum())
        pr_fn_true = int((bypass & true_pr_pos).sum())
        r0_rep = {
            "active": True,
            "thr_ai": r0_thr_ai,
            "thr_pr": r0_thr_pr,
            "bypass_rate": round(float(bypass.mean()), 6),
            "ai_fn_vs_full": ai_fn_vs_full,
            "ai_fn_true": ai_fn_true,
            "pr_fn_true": pr_fn_true,
            "l6_zero_fn_pass": bool(ai_fn_vs_full == 0 and ai_fn_true == 0 and pr_fn_true == 0),
        }

    return {
        "n_eval_text": int(len(ds)),
        "n_has_ai": int(has_ai.sum()),
        "n_unannotated_ai_masked": int((~has_ai).sum()),
        "max_len": int(cfg.max_len),
        "thr_ai": float(thr_ai),
        "ai_auroc": base_stats["auroc"],
        "ai_ap": base_stats["ap"],
        "ai_f1_at_thr": base_stats["f1_at_thr"],
        "ai_auroc_base": base_stats["auroc"],
        "ai_ap_base": base_stats["ap"],
        "ai_f1_base": base_stats["f1_at_thr"],
        "ai_auroc_meta": meta_stats["auroc"],
        "ai_ap_meta": meta_stats["ap"],
        "ai_f1_meta": meta_stats["f1_at_thr"],
        "meta_active_ai": meta_active_ai,
        "meta_active_promo": meta_active_pr,
        "meta_rows_nonzero_mask": meta_nonzero_rows,
        "promo_auroc": round(promo_auroc, 6) if math.isfinite(promo_auroc) else None,
        "promo_auroc_meta": round(promo_auroc_meta, 6) if math.isfinite(promo_auroc_meta) else None,
        "promo_brier": round(promo_brier, 6) if math.isfinite(promo_brier) else None,
        "promo_ece": round(promo_ece, 6) if math.isfinite(promo_ece) else None,
        "promo_calibrated": promo_calibrated,
        "q3_template_dedup": q3_rep,
        "brier": round(brier, 6) if math.isfinite(brier) else None,
        "ece": round(ece, 6) if math.isfinite(ece) else None,
        "brier_ece_calibrated": bool(cal_applied),
        "post_brier": round(post_brier, 6) if math.isfinite(post_brier) else None,
        "post_ece": round(post_ece, 6) if math.isfinite(post_ece) else None,
        "post_calibrated": bool(post_applied),
        "ivap_brier": round(ivap_brier, 6) if math.isfinite(ivap_brier) else None,
        "ivap_ece": round(ivap_ece, 6) if math.isfinite(ivap_ece) else None,
        "post_vs_ivap_mean_abs": round(post_vs_ivap_mean_abs, 6) if math.isfinite(post_vs_ivap_mean_abs) else None,
        "long_focal_router_eval": focal_eval_rep,
        "r0_routing_eval": r0_rep,
    }


def _extract_valid_1hz(batch: Mapping[str, Any], t_len: int, idx: int = 0) -> np.ndarray:
    """Derive real 1 Hz non-pad validity mask from mel_mask or valid_samples (never evaluates padded garbage)."""
    if "mel_mask" in batch:
        mm = batch["mel_mask"][idx].detach().cpu().numpy().astype(np.float32)
        n_full = min(t_len, mm.shape[0] // 100)
        val = np.zeros(t_len, dtype=bool)
        if n_full > 0:
            val[:n_full] = (mm[: n_full * 100].reshape(n_full, 100).mean(axis=1) > 0.5)
        return val
    if "valid_samples" in batch:
        vs = int(batch["valid_samples"][idx].item())
        n_sec = max(0, min(t_len, vs // 16000))
        val = np.zeros(t_len, dtype=bool)
        if n_sec > 0:
            val[:n_sec] = True
        return val
    val = np.ones(t_len, dtype=bool)
    if "promo_w" in batch:
        pw = batch["promo_w"][idx].detach().cpu().numpy()[:t_len]
        if pw.size == t_len and bool((pw > 0.0).any()):
            if "sponsor_ignore_mask_1hz" in batch:
                ign = (batch["sponsor_ignore_mask_1hz"][idx].detach().cpu().numpy()[:t_len] > 0.5)
                val = (pw > 0.0) | ign
            else:
                val = (pw > 0.0)
    return val


def _eval_video_cal_cert(
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    video_shards_dir: Union[str, Path],
    video_splits_json: Union[str, Path],
    *,
    vocab_path: Optional[Union[str, Path]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    video_meta_backfill: Optional[Union[str, Path]] = None,
    thr_vid: float = 0.0,
    thr_vid_source: str = "default_0.0",
    sys2_vid_weight: float = 0.0,
    crf3_live: Optional[Mapping[str, Any]] = None,
    crf3_vod: Optional[Mapping[str, Any]] = None,
    overlap_vids: Optional[Set[str]] = None,
    ref_by_up: Optional[Mapping[Any, float]] = None,
    max_items: int = 0,
    _ds_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run real cal_cert video evaluation (Live + VOD) with multi-head Viterbi, canonical Sys1, Onset & stratification."""
    live_cfg = dict(crf3_live) if isinstance(crf3_live, Mapping) else {}
    vod_cfg = dict(crf3_vod) if isinstance(crf3_vod, Mapping) else {}
    live_thr = float(live_cfg.get("thr", thr_vid))
    vod_thr = float(vod_cfg.get("thr", thr_vid))

    if _ds_override is not None:
        split_keys = ["smoke_override"]
        ds: Any = _ds_override
    else:
        sp = load_splits_json_v500(video_splits_json)
        split_keys = sorted(sp.keys()) if isinstance(sp, dict) else []
        cert_recs = list(sp.get("cal_cert") or []) if isinstance(sp, dict) else []
        if max_items > 0:
            cert_recs = cert_recs[:max_items]
        if not cert_recs:
            return {"n_eval_videos": 0, "split_keys": split_keys, "status": "no_cal_cert_records"}

        # Explicitly merge video_meta_backfill into records when helper exists.
        if video_meta_backfill is not None and Path(video_meta_backfill).is_file():
            merge_fn = getattr(_fw_data, "merge_video_meta_backfill_v500", None)
            if callable(merge_fn):
                import gzip as _gzip
                bf_p = Path(video_meta_backfill)
                bf_map: Dict[str, Dict[str, Any]] = {}
                op = _gzip.open if bf_p.name.endswith(".gz") else open
                with op(bf_p, "rt", encoding="utf-8") as bf_f:
                    for ln in bf_f:
                        ln = ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        if isinstance(obj, Mapping):
                            vid = _canon_vid_str(obj.get("video_id") or obj.get("bvid"))
                            if vid:
                                bf_map[vid] = dict(obj)
                if bf_map:
                    cert_recs = merge_fn(cert_recs, bf_map)

        ds = OmniWindowDatasetV500(
            [video_shards_dir],
            cert_recs,
            win_sec=60,
            max_vis_frames=4 if cfg.dim == 64 else 16,
            training=False,
            tokenizer_path=vocab_path,
            charlm_path=charlm_path,
            video_meta_backfill_path=video_meta_backfill,
            k_q=cfg.ssvvp_k,
            engram_prime_mod=cfg.engram_prime_mod,
        )

    def _empty_acc() -> Dict[str, Any]:
        return {
            "scores": [], "valid": [], "pred_segs": [], "tiers": [], "win_starts": [],
            "seg_starts": [], "seg_ends": [], "seg_valid": [], "s_jitters": [], "ignore_masks": [],
            "mil_scores": [], "mil_scores_sys1": [], "sys2_deltas": [], "mil_labels": [],
            "cand_by_up": {}, "video_ids": [],
        }

    def _collect_batch(acc: Dict[str, Any], batch: Mapping[str, Any], out: Mapping[str, torch.Tensor], is_live_mode: bool) -> None:
        sc_b = out["promo_logit_1hz"].detach().cpu().numpy().astype(np.float64)
        core_b = out["core_logit_1hz"].detach().cpu().numpy().astype(np.float64) if "core_logit_1hz" in out else None
        cbm_b = out["cbm14_logits"].detach().cpu().numpy().astype(np.float64) if "cbm14_logits" in out else None
        s2_b = (
            out["z_sys2_delta"].detach().cpu().numpy().astype(np.float64).reshape(-1)
            if ((not is_live_mode) and ("z_sys2_delta" in out))
            else None
        )
        b_sz = int(sc_b.shape[0])
        t_len_all = int(sc_b.shape[1])
        val_mat = np.stack([_extract_valid_1hz(batch, t_len_all, idx=bi) for bi in range(b_sz)], axis=0)
        # Single canonical Sys1 base score across m3b / OOF / m4b / eval (#690 lock)!
        sys1_b = _canonical_vid_sys1(
            out["promo_logit_1hz"].detach().cpu(),
            torch.from_numpy(val_mat.astype(np.float32)),
            out["video_mil_logit"].detach().cpu(),
        ).numpy().astype(np.float64).reshape(-1)

        mode_cfg = live_cfg if is_live_mode else vod_cfg
        m_thr = live_thr if is_live_mode else vod_thr
        m_alpha = float(mode_cfg.get("alpha_core", 0.0))
        m_c01 = float(mode_cfg.get("c_01", 2.0))
        m_c12 = float(mode_cfg.get("c_12", 2.5))
        m_c02 = float(mode_cfg.get("c_02", 4.0))
        m_c20 = float(mode_cfg.get("c_20", 4.0))
        m_gap = int(mode_cfg.get("gap_merge_s", 4))
        m_min_d = int(mode_cfg.get("min_dur_s", 5))
        m_bs2 = float(mode_cfg.get("beta_sys2", 0.0)) if not is_live_mode else 0.0
        m_bdef = float(mode_cfg.get("beta_def", 0.0)) if not is_live_mode else 0.0

        vids_raw = batch.get("video_id", batch.get("bvid", []))
        for bi in range(b_sz):
            sc = sc_b[bi]
            core_s = core_b[bi] if core_b is not None else None
            t_len = int(sc.shape[0])
            val = val_mat[bi, :t_len]
            if "sponsor_ignore_mask_1hz" in batch:
                ign = (batch["sponsor_ignore_mask_1hz"][bi].detach().cpu().numpy()[:t_len] > 0.5)
            else:
                ign = np.zeros(t_len, dtype=bool)
            sys2_d = float(s2_b[bi]) if s2_b is not None else 0.0
            def_max = float(np.max(cbm_b[bi, 7:14])) if (cbm_b is not None and cbm_b.shape[-1] >= 14) else 0.0
            segs = viterbi_3state_decode_v500(
                sc, val,
                thr=m_thr,
                min_dur_s=m_min_d,
                gap_merge_s=m_gap,
                c_01=m_c01,
                c_12=m_c12,
                c_02=m_c02,
                c_20=m_c20,
                core_1hz=core_s,
                alpha_core=m_alpha,
                z_sys2_delta=sys2_d,
                beta_sys2=m_bs2,
                cbm14_def_max=def_max,
                beta_def=m_bdef,
            )
            acc["scores"].append(sc)
            acc["valid"].append(val)
            acc["pred_segs"].append(segs)
            acc["ignore_masks"].append(ign)
            acc["tiers"].append(int(batch["tier"][bi].item()))
            acc["win_starts"].append(float(batch["win_start"][bi].item()))
            acc["seg_starts"].append(batch["seg_starts_s"][bi].detach().cpu().numpy().astype(np.float64))
            acc["seg_ends"].append(batch["seg_ends_s"][bi].detach().cpu().numpy().astype(np.float64))
            acc["seg_valid"].append(batch["seg_valid"][bi].detach().cpu().numpy().astype(np.float64))
            acc["s_jitters"].append(batch["seg_sjits_s"][bi].detach().cpu().numpy().astype(np.float64))
            ms_sys1 = float(sys1_b[bi])
            # RC-08 decoupling: gate video Sys2 delta strictly by manifest evt_vid.sys2_vid_weight (decoupled from crf3_vod.beta_sys2)!
            ms = ms_sys1 + (float(sys2_vid_weight) * sys2_d if not is_live_mode else 0.0)
            ml = int(batch["video_mil_y"][bi].item() >= 0.5)
            acc["mil_scores"].append(ms)
            acc["mil_scores_sys1"].append(ms_sys1)
            acc["sys2_deltas"].append(sys2_d)
            acc["mil_labels"].append(ml)
            up_key = _derive_up_group_key(batch, bi)
            acc["cand_by_up"].setdefault(up_key, []).append(float(ml == int(ms > m_thr)))
            vid_s = _canon_vid_str(vids_raw[bi]) if isinstance(vids_raw, (list, tuple)) and bi < len(vids_raw) else ""
            acc["video_ids"].append(vid_s)

    def _subset_acc(acc: Dict[str, Any], indices: Sequence[int]) -> Dict[str, Any]:
        sub = _empty_acc()
        for lk in (
            "scores", "valid", "pred_segs", "tiers", "win_starts", "seg_starts", "seg_ends",
            "seg_valid", "s_jitters", "ignore_masks", "mil_scores", "mil_scores_sys1",
            "sys2_deltas", "mil_labels", "video_ids",
        ):
            sub[lk] = [acc[lk][idx] for idx in indices]
        return sub

    def _finalize_acc(acc: Dict[str, Any], mode_thr: float, *, include_bootstrap: bool = True) -> Dict[str, Any]:
        ev_rep = compute_event_f1_ttd_and_oog(
            acc["pred_segs"], acc["valid"], acc["tiers"], acc["win_starts"],
            acc["seg_starts"], acc["seg_ends"], acc["seg_valid"],
            ignore_masks=acc["ignore_masks"], iou_thr=0.5,
        )
        on_rep = compute_onset_metrics(
            acc["scores"], acc["valid"], acc["tiers"], acc["win_starts"],
            acc["seg_starts"], acc["seg_ends"], acc["seg_valid"], acc["s_jitters"],
            thr=float(mode_thr),
            pred_segs_list=acc["pred_segs"],
            ignore_masks=acc["ignore_masks"],
        )
        vid_auroc, vid_ap = _auroc_pr_np(np.array(acc["mil_labels"], dtype=np.int32), np.array(acc["mil_scores"], dtype=np.float64))
        vid_auroc_s1, vid_ap_s1 = _auroc_pr_np(np.array(acc["mil_labels"], dtype=np.int32), np.array(acc["mil_scores_sys1"], dtype=np.float64))
        s2_arr = np.asarray(acc["sys2_deltas"], dtype=np.float64) if acc["sys2_deltas"] else np.zeros((0,), dtype=np.float64)
        ml_arr = np.asarray(acc["mil_labels"], dtype=np.int32) if acc["mil_labels"] else np.zeros((0,), dtype=np.int32)
        s2_pos_m = float(np.mean(s2_arr[ml_arr == 1])) if bool((ml_arr == 1).any()) and s2_arr.size == ml_arr.size else 0.0
        s2_neg_m = float(np.mean(s2_arr[ml_arr == 0])) if bool((ml_arr == 0).any()) and s2_arr.size == ml_arr.size else 0.0
        out_d: Dict[str, Any] = {
            "n_eval_videos": int(len(acc["mil_labels"])),
            "event_f1_at_0_5": ev_rep["event_f1_iou05"],
            "median_ttd_s": ev_rep["median_ttd_s"] if math.isfinite(ev_rep["median_ttd_s"]) else None,
            "median_ttd_signed_s": ev_rep["median_ttd_signed_s"] if math.isfinite(ev_rep["median_ttd_signed_s"]) else None,
            "pos_oog_fp": ev_rep["pos_oog_fp"],
            "steal_gt3s": ev_rep["steal_gt3s"],
            "onset_2s": on_rep["onset_2s_all"] if math.isfinite(on_rep["onset_2s_all"]) else None,
            "onset_2_64s": on_rep["onset_2p64s"] if math.isfinite(on_rep["onset_2p64s"]) else None,
            "onset_5s": on_rep["onset_5s"] if math.isfinite(on_rep["onset_5s"]) else None,
            "onset_10s": on_rep["onset_10s"] if math.isfinite(on_rep["onset_10s"]) else None,
            "onset_detail": {k: (v if math.isfinite(v) else None) for k, v in on_rep.items()},
            "video_auroc": round(vid_auroc, 6) if math.isfinite(vid_auroc) else None,
            "video_ap": round(vid_ap, 6) if math.isfinite(vid_ap) else None,
            "video_auroc_sys1": round(vid_auroc_s1, 6) if math.isfinite(vid_auroc_s1) else None,
            "video_ap_sys1": round(vid_ap_s1, 6) if math.isfinite(vid_ap_s1) else None,
            "sys2_vid_weight": float(sys2_vid_weight),
            "sys2_delta_mean": round(float(np.mean(s2_arr)), 6) if s2_arr.size else 0.0,
            "sys2_delta_pos_mean": round(s2_pos_m, 6),
            "sys2_delta_neg_mean": round(s2_neg_m, 6),
        }
        if include_bootstrap:
            up_means = {u: float(np.mean(vs)) for u, vs in acc["cand_by_up"].items()}
            if ref_by_up is not None and len(up_means) >= 2:
                common = {u: float(ref_by_up[u]) for u in up_means if u in ref_by_up}
                bs_rep: Dict[str, Any] = (
                    up_clustered_paired_bootstrap({u: up_means[u] for u in common}, common, n_boot=2000)
                    if len(common) >= 2
                    else {"n_ups": len(common), "status": "insufficient_matched_ref_ups"}
                )
            else:
                bs_rep = {"n_ups": len(up_means), "status": "no_ref_baseline_provided"}
            out_d["up_bootstrap"] = {k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in bs_rep.items()}
        return out_d

    ev_dev = torch.device("cuda:0" if (torch.cuda.is_available() and len(ds) >= 8 and _ds_override is None) else "cpu")
    acc_live = _empty_acc()
    acc_vod = _empty_acc()
    if ev_dev.type == "cuda":
        n_w = min(10, os.cpu_count() or 4) if len(ds) >= 32 else 0
        v_loader: Any = torch.utils.data.DataLoader(
            ds, batch_size=24, shuffle=False, num_workers=n_w, collate_fn=collate_omni_v500, pin_memory=True,
        )
    else:
        v_loader = [collate_omni_v500([ds[i]]) for i in range(len(ds))]

    model_cpu.to(ev_dev).eval()
    try:
        with torch.no_grad():
            for batch in v_loader:
                b_dev = {k: (v.to(ev_dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                out_l = model_cpu.forward_omni(b_dev, is_live=True, run_sys2=False)
                out_v = model_cpu.forward_omni(b_dev, is_live=False, run_sys2=True)
                _collect_batch(acc_live, batch, out_l, is_live_mode=True)
                _collect_batch(acc_vod, batch, out_v, is_live_mode=False)
    finally:
        model_cpu.to("cpu")

    live_rep = _finalize_acc(acc_live, live_thr, include_bootstrap=True)
    vod_rep = _finalize_acc(acc_vod, vod_thr, include_bootstrap=True)

    stratified: Optional[Dict[str, Any]] = None
    if overlap_vids is not None:
        clean_idx = [i for i, vid in enumerate(acc_live["video_ids"]) if (not vid) or (vid not in overlap_vids)]
        ov_idx = [i for i, vid in enumerate(acc_live["video_ids"]) if vid and (vid in overlap_vids)]
        stratified = {
            "n_overlap_ref_vids": int(len(overlap_vids)),
            "clean_live": _finalize_acc(_subset_acc(acc_live, clean_idx), live_thr, include_bootstrap=False) if clean_idx else {"n_eval_videos": 0},
            "clean_vod": _finalize_acc(_subset_acc(acc_vod, clean_idx), vod_thr, include_bootstrap=False) if clean_idx else {"n_eval_videos": 0},
            "overlap_live": _finalize_acc(_subset_acc(acc_live, ov_idx), live_thr, include_bootstrap=False) if ov_idx else {"n_eval_videos": 0},
            "overlap_vod": _finalize_acc(_subset_acc(acc_vod, ov_idx), vod_thr, include_bootstrap=False) if ov_idx else {"n_eval_videos": 0},
        }

    out_rep: Dict[str, Any] = {
        "split_keys": split_keys,
        "n_eval_videos": int(len(ds)),
        "thr_vid": float(live_thr),
        "thr_vid_vod": float(vod_thr),
        "thr_vid_source": thr_vid_source,
        "crf3_live_applied": live_cfg if crf3_live else None,
        "crf3_vod_applied": vod_cfg if crf3_vod else None,
        **live_rep,
        "vod_metrics": vod_rep,
        "clean_vs_overlap_stratification": stratified,
    }
    return out_rep


def evaluate_v500_bundle(
    zip_path: Union[str, Path],
    *,
    cal_cert_path: Optional[Union[str, Path]] = None,
    text_cal_jsonl: Optional[Union[str, Path]] = None,
    vocab_path: Optional[Union[str, Path]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    video_meta_backfill: Optional[Union[str, Path]] = None,
    cacbench_src: Optional[Union[str, Path]] = None,
    cacbench_v2_src: Optional[Union[str, Path]] = None,
    video_shards_dir: Optional[Union[str, Path]] = None,
    video_splits_json: Optional[Union[str, Path]] = None,
    text_train_vids: Optional[Union[str, Path]] = None,
    ref_by_up_json: Optional[Union[str, Path]] = None,
    max_eval_items: int = 0,
    backend: str = "both",
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Evaluate a shipped v5.0.0 18-file bootable ZIP end-to-end without oracle tuning."""
    t0 = time.perf_counter()
    if backend not in ("both", "pytorch", "onnx"):
        raise ValueError(f"Unsupported backend={backend!r}")

    with tempfile.TemporaryDirectory(prefix="mvz_v500_eval_") as td:
        unpack_dir = Path(td)
        zip_audit = audit_zip_security_and_allowlist(zip_path, unpack_dir)
        manifest = zip_audit["manifest"]
        is_smoke_bundle = bool(smoke_test or manifest.get("is_smoke", False))

        # Verify non-stub WordPiece (V==12288) & MGLM140 CharLM on production bundles
        assets_audit = _verify_nonstub_assets(unpack_dir, strict=not is_smoke_bundle)

        cfg = V500OmniConfig.smoke_d64() if (is_smoke_bundle or int(manifest.get("dim", 384)) == 64) else V500OmniConfig.opt2_full()
        model_cpu = MeguvizOmniV500Model(cfg).eval()
        mgvz_file = unpack_dir / "bundle_v12a_omni_v5.mgvz"
        mgvz_sha256 = hashlib.sha256(mgvz_file.read_bytes()).hexdigest()
        _meta, tensors = unpack_mgvz12a_v21(mgvz_file, return_torch=True)

        # Verify zero-drift OOF SHA matches shipped MGVZ whenever present
        oof_mgvz_sha256 = manifest.get("oof_mgvz_sha256")
        oof_sha_match: Optional[bool] = None
        if oof_mgvz_sha256:
            oof_sha_match = (str(oof_mgvz_sha256).lower() == mgvz_sha256.lower())
            if (not is_smoke_bundle) and (not oof_sha_match):
                raise AssertionError(
                    f"Zero-drift OOF violation: oof_mgvz_sha256={oof_mgvz_sha256} != shipped={mgvz_sha256}"
                )

        # #621 §3: Auto-attach Block-3 Omni-LoRA BEFORE load_state_dict (freeze_base=False + sync Plan A+ rev quant_mode!)
        lora_a_keys = [k for k in tensors if ".lora_a" in k]
        if lora_a_keys:
            lora_r = int(tensors[lora_a_keys[0]].shape[0])
            lora_cfg = manifest.get("omni_lora") if isinstance(manifest.get("omni_lora"), Mapping) else {}
            lora_alpha = float(lora_cfg.get("alpha", 2 * lora_r))
            model_cpu.attach_omni_lora(rank=lora_r, alpha=lora_alpha, freeze_base=False)
        plan_fn = getattr(_omni_spec_mod, "build_v500_opt2_lardo_plans", None)
        sync_q_fn = getattr(_omni_model_mod, "apply_plan_quant_modes_inplace", None)
        if callable(plan_fn) and callable(sync_q_fn):
            default_plan = str(getattr(_omni_spec_mod, "DEFAULT_LARDO_PLAN_V500", "opt2_v500_z5"))
            plan_nm = str(manifest.get("plan_name", default_plan))
            plans_d = plan_fn(model_cpu)
            plan_sel = plans_d.get(plan_nm) or plans_d.get(default_plan) or plans_d.get("opt2_b6m_9m") or {}
            sync_q_fn(model_cpu, plan_sel)

        # Strict non-buffer missing_keys == [] and unexpected_keys == [] check!
        incompat = model_cpu.load_state_dict(tensors, strict=False)
        buf_names = {n for n, _ in model_cpu.named_buffers()}
        nonbuf_missing = [k for k in incompat.missing_keys if k not in buf_names]
        unexpected_keys = list(incompat.unexpected_keys)
        if nonbuf_missing or unexpected_keys:
            raise AssertionError(
                f"Strict MGVZ load failed: nonbuf_missing={nonbuf_missing[:12]} unexpected={unexpected_keys[:12]}"
            )
        model_cpu.invalidate_eval_caches()
        model_cpu.eval()
        loaded = len(tensors)

        # Load exported Meta head directly from meta_v500_triad.bin
        triad_bytes = (unpack_dir / "meta_v500_triad.bin").read_bytes()
        meta_head: Optional[OmniMetaV500Head] = None
        if hasattr(OmniMetaV500Head, "from_triad_bytes"):
            meta_head = OmniMetaV500Head.from_triad_bytes(triad_bytes).eval()

        # Verify Block-3 Omni-LoRA cannot perturb pure-text forward_text (u32_xor === 0)
        lora_iso_audit = _check_lora_text_isolation(model_cpu, cfg)

        # Verify manifest carries calibrated deployment sections on non-smoke bundles (#562/#563/#568)
        m_has_evt = any(k in manifest for k in ("evt", "evt_threshold", "q3_evt"))
        m_has_cal = any(k in manifest for k in ("cal", "calibrator", "plateau_cal", "cal_3zone"))
        m_has_ivap = any(k in manifest for k in ("ivap", "ivap_f32", "ivap_lut_f32", "ivap_b64", "ivap_hex", "ivap_knots_sha256", "ivap_f32_sha256"))
        m_has_meta = any(k in manifest for k in ("meta", "meta_head", "meta_summary", "meta_triad_sha256"))
        manifest_calib_ok = bool(m_has_evt and m_has_cal and m_has_ivap and m_has_meta)
        if (not is_smoke_bundle) and (not manifest_calib_ok):
            raise AssertionError(
                f"Production manifest_v500.json missing calibration keys: "
                f"evt={m_has_evt}, cal={m_has_cal}, ivap={m_has_ivap}, meta={m_has_meta}"
            )

        parity_report: Optional[Dict[str, Any]] = None
        text_fp32_onnx_p: Optional[Path] = None
        r0_fp32_onnx_p: Optional[Path] = None
        if backend in ("both", "onnx"):
            parity_report = audit_rehydrated_onnx_suite(unpack_dir, model_cpu, cfg, smoke_test=smoke_test)
            tf_str = parity_report.pop("_text_fp32_onnx_path", "")
            rf_str = parity_report.pop("_r0_fp32_onnx_path", "")
            if tf_str:
                text_fp32_onnx_p = Path(tf_str)
            if rf_str:
                r0_fp32_onnx_p = Path(rf_str)

        # Resolve tokenizer/charlm paths for real cal_cert eval (prefer explicit CLI, else unpacked bundle)
        eff_vocab: Optional[Path] = Path(vocab_path) if vocab_path else (unpack_dir / "bili_zero_unk_wp_v500_12k.json" if assets_audit["vocab_ok"] else None)
        eff_charlm: Optional[Path] = Path(charlm_path) if charlm_path else (unpack_dir / "charlm_v500.bin" if assets_audit["charlm_magic_ok"] else None)

        # Pull frozen threshold if persisted in manifest (never tuned on cal_cert/CACBench!)
        thr_ai = 0.0
        evt_blk = manifest.get("evt") if isinstance(manifest.get("evt"), dict) else {}
        if "z_thr" in evt_blk and evt_blk["z_thr"] is not None:
            try:
                v_thr = float(evt_blk["z_thr"])
                if math.isfinite(v_thr):
                    thr_ai = v_thr
            except (TypeError, ValueError):
                pass

        # Real dual-backend CACBench v1.0 & v2.0 evaluation via atomic disjoint read-only staging (L15 / L16)
        def _ensure_cb_backends() -> List[str]:
            nonlocal text_fp32_onnx_p, r0_fp32_onnx_p
            cb_b: List[str] = []
            if backend in ("both", "pytorch"):
                cb_b.append("cuda")
            if backend in ("both", "onnx"):
                if text_fp32_onnx_p is None:
                    text_fp32_onnx_p = unpack_dir / "_cb_text.rehyd.onnx"
                    rehydrate_v500_onnx(
                        unpack_dir / _V500_TEXT_SKEL, mgvz_file, unpack_dir / "v500_bind_map.bin",
                        target_mode="fp32", out_path=text_fp32_onnx_p,
                    )
                if r0_fp32_onnx_p is None and (unpack_dir / _V500_R0_SKEL).is_file():
                    r0_fp32_onnx_p = unpack_dir / "_cb_r0.rehyd.onnx"
                    rehydrate_v500_onnx(
                        unpack_dir / _V500_R0_SKEL, mgvz_file, unpack_dir / "v500_bind_map.bin",
                        target_mode="fp32", out_path=r0_fp32_onnx_p,
                    )
                cb_b.append("onnx")
            return cb_b

        cacbench_summary: Optional[Dict[str, Any]] = None
        if cacbench_src is not None:
            ro_dir = atomic_stage_readonly_dir(cacbench_src, "/tmp/cacbench_ro")
            if (ro_dir / "eval_cac_bench.py").is_file():
                cb_backends = _ensure_cb_backends()
                cacbench_summary = _run_cacbench_dual_backend(
                    ro_dir, model_cpu, cfg, manifest,
                    vocab_path=eff_vocab, charlm_path=eff_charlm, meta_head=meta_head,
                    text_onnx_path=text_fp32_onnx_p, r0_onnx_path=r0_fp32_onnx_p,
                    out_dir=unpack_dir, profile="full", backends=cb_backends, suite="v1",
                )
            else:
                for cand in ("summary.json", "eval_summary.json", "cacbench_summary.json"):
                    cp = ro_dir / cand
                    if cp.is_file():
                        cacbench_summary = extract_cacbench_summary_keys(cp)
                        break

        cacbench_v2_summary: Optional[Dict[str, Any]] = None
        if cacbench_v2_src is not None:
            ro_dir_v2 = atomic_stage_readonly_dir(cacbench_v2_src, "/tmp/cacbench_v2_ro")
            if (ro_dir_v2 / "eval_cac_bench_v2.py").is_file():
                cb_backends_v2 = _ensure_cb_backends()
                cacbench_v2_summary = _run_cacbench_dual_backend(
                    ro_dir_v2, model_cpu, cfg, manifest,
                    vocab_path=eff_vocab, charlm_path=eff_charlm, meta_head=meta_head,
                    text_onnx_path=text_fp32_onnx_p, r0_onnx_path=r0_fp32_onnx_p,
                    out_dir=unpack_dir, profile="full", backends=cb_backends_v2, suite="v2",
                )
            else:
                for cand in ("summary.json", "eval_summary.json", "cacbench_v2_summary.json"):
                    cp = ro_dir_v2 / cand
                    if cp.is_file():
                        cacbench_v2_summary = extract_cacbench_summary_keys(cp)
                        break

        # Independently populate cal_cert_info AND text_src (fixed if/elif bug!)
        text_eval_report: Optional[Dict[str, Any]] = None
        cal_cert_info: Optional[Dict[str, Any]] = None
        text_src: Optional[Path] = None
        if text_cal_jsonl is not None and Path(text_cal_jsonl).is_file():
            text_src = Path(text_cal_jsonl)
        if cal_cert_path is not None and Path(cal_cert_path).is_file():
            cc_p = Path(cal_cert_path)
            cp_str = str(cc_p).lower()
            if cp_str.endswith(".jsonl") or cp_str.endswith(".jsonl.gz"):
                cal_cert_info = {"path_name": cc_p.name, "format": "jsonl"}
                if text_src is None:
                    text_src = cc_p
            else:
                cc = json.loads(cc_p.read_text(encoding="utf-8"))
                if isinstance(cc, dict):
                    cal_cert_info = {
                        "keys": sorted(cc.keys()),
                        "n_items": len(cc.get("rows", [])) if isinstance(cc.get("rows"), list) else None,
                    }

        cal_3zone_manifest = manifest.get("cal_3zone") if isinstance(manifest.get("cal_3zone"), Mapping) else manifest.get("cal")
        cal_post_manifest = (
            manifest.get("cal_3zone_posterior")
            if isinstance(manifest.get("cal_3zone_posterior"), Mapping)
            else manifest.get("cal_posterior")
        )
        ivap_lut = _load_ivap_lut_from_manifest(manifest)
        r0_routing = manifest.get("r0_routing") if isinstance(manifest.get("r0_routing"), Mapping) else None

        thr_vid, thr_vid_src = 0.0, "default_0.0"
        sys2_vid_weight_m = 0.0
        for _vk in ("evt_vid", "video_evt"):
            _vb = manifest.get(_vk)
            if isinstance(_vb, Mapping):
                if _vb.get("sys2_vid_weight") is not None:
                    try:
                        _sw = float(_vb["sys2_vid_weight"])
                        if math.isfinite(_sw):
                            sys2_vid_weight_m = 1.0 if _sw >= 0.5 else 0.0
                    except (TypeError, ValueError):
                        pass
                if _vb.get("z_thr") is not None and thr_vid_src == "default_0.0":
                    try:
                        _vv = float(_vb["z_thr"])
                        if math.isfinite(_vv):
                            thr_vid, thr_vid_src = _vv, f"manifest.{_vk}.z_thr"
                    except (TypeError, ValueError):
                        pass
        if thr_vid_src == "default_0.0" and manifest.get("video_thr") is not None:
            try:
                _vv = float(manifest["video_thr"])
                if math.isfinite(_vv):
                    thr_vid, thr_vid_src = _vv, "manifest.video_thr"
            except (TypeError, ValueError):
                pass
        crf3_live = _parse_crf3_mode_dict(manifest, "crf3_live", thr_vid)
        crf3_vod = _parse_crf3_mode_dict(manifest, "crf3_vod", thr_vid)
        if thr_vid_src == "default_0.0" and crf3_live["source"] != "default_crf3_live":
            thr_vid = float(crf3_live["thr"])
            thr_vid_src = crf3_live["source"]

        if text_src is not None:
            cert_rows = load_v320_jsonl_gz(text_src, cal_role="cert", max_rows=max_eval_items if max_eval_items > 0 else None)
            text_eval_report = _eval_text_cal_cert(
                model_cpu, cfg, cert_rows,
                vocab_path=eff_vocab, charlm_path=eff_charlm, thr_ai=thr_ai,
                cal_3zone=cal_3zone_manifest if isinstance(cal_3zone_manifest, Mapping) else None,
                cal_3zone_posterior=cal_post_manifest if isinstance(cal_post_manifest, Mapping) else None,
                cal_promo=manifest.get("cal_promo") if isinstance(manifest.get("cal_promo"), Mapping) else None,
                ivap_lut=ivap_lut,
                meta_head=meta_head,
                r0_routing=r0_routing,
                long_focal_router=manifest.get("long_focal_router") if isinstance(manifest.get("long_focal_router"), Mapping) else None,
                strict_cert_only=True, max_items=max_eval_items,
            )

        # Optional real cal_cert video evaluation (no raw comment inspection)
        video_eval_info: Optional[Dict[str, Any]] = None
        if video_shards_dir is not None and video_splits_json is not None:
            overlap_vids = _load_vid_id_set(text_train_vids)
            ref_by_up: Optional[Dict[Any, float]] = None
            if ref_by_up_json is not None and Path(ref_by_up_json).is_file():
                raw_ref = json.loads(Path(ref_by_up_json).read_text(encoding="utf-8"))
                if isinstance(raw_ref, Mapping):
                    ref_by_up = {k: float(v) for k, v in raw_ref.items()}
            video_eval_info = _eval_video_cal_cert(
                model_cpu, cfg, video_shards_dir, video_splits_json,
                vocab_path=eff_vocab, charlm_path=eff_charlm, video_meta_backfill=video_meta_backfill,
                thr_vid=thr_vid, thr_vid_source=thr_vid_src,
                sys2_vid_weight=sys2_vid_weight_m,
                crf3_live=crf3_live if "crf3_live" in manifest else None,
                crf3_vod=crf3_vod if "crf3_vod" in manifest else None,
                overlap_vids=overlap_vids,
                ref_by_up=ref_by_up,
                max_items=max_eval_items,
            )

    elapsed = time.perf_counter() - t0
    overall_ok = True
    if not is_smoke_bundle:
        if oof_sha_match is False:
            overall_ok = False
        if cacbench_src is not None:
            overall_ok = overall_ok and bool(isinstance(cacbench_summary, Mapping) and cacbench_summary.get("passed_all_veto_gates", False))
        elif cacbench_summary is not None:
            overall_ok = overall_ok and bool(cacbench_summary.get("passed_all_veto_gates", False))
        if cacbench_v2_src is not None:
            overall_ok = overall_ok and bool(isinstance(cacbench_v2_summary, Mapping) and cacbench_v2_summary.get("passed_all_veto_gates", False))
        elif cacbench_v2_summary is not None:
            overall_ok = overall_ok and bool(cacbench_v2_summary.get("passed_all_veto_gates", False))
        if isinstance(text_eval_report, Mapping) and isinstance(text_eval_report.get("r0_routing_eval"), Mapping):
            overall_ok = overall_ok and bool(text_eval_report["r0_routing_eval"].get("l6_zero_fn_pass", False))
    return {
        "status": "PASS" if overall_ok else "FAIL",
        "backend": backend,
        "smoke_test": bool(smoke_test),
        "zip_path": str(zip_path),
        "loaded_tensors": int(loaded),
        "nonbuf_missing_keys": 0,
        "unexpected_keys": 0,
        "mgvz_sha256": mgvz_sha256,
        "oof_mgvz_sha256": oof_mgvz_sha256,
        "oof_mgvz_sha256_match": oof_sha_match,
        "assets_audit": assets_audit,
        "lora_isolation": lora_iso_audit,
        "manifest_calib_audit": {
            "evt": m_has_evt,
            "cal": m_has_cal,
            "ivap": m_has_ivap,
            "meta": m_has_meta,
            "crf3_live": "crf3_live" in manifest,
            "crf3_vod": "crf3_vod" in manifest,
            "ok": manifest_calib_ok,
        },
        "zip_audit": {k: v for k, v in zip_audit.items() if k != "manifest"},
        "parity_and_onnx": parity_report,
        "cacbench_summary": cacbench_summary,
        "cacbench_v2_summary": cacbench_v2_summary,
        "text_eval_report": text_eval_report,
        "video_eval_info": video_eval_info,
        "cal_cert_info": cal_cert_info,
        "elapsed_sec": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------
# 6. Lightweight `<5s` CPU Smoke-Test & CLI
# ---------------------------------------------------------------------------

def _smoke_test() -> int:
    t0 = time.perf_counter()
    torch.manual_seed(20260500)

    # 1. Build temp smoke_d64 18-file bootable ZIP (reparam + LoRA fold)
    cfg = V500OmniConfig.smoke_d64()
    m = MeguvizOmniV500Model(cfg).eval()
    m.reparameterize_inplace()
    m.attach_omni_lora(rank=4, alpha=8.0, freeze_base=False)
    _plans_sm = _omni_spec_mod.build_v500_opt2_lardo_plans(m)
    _def_plan_sm = str(getattr(_omni_spec_mod, "DEFAULT_LARDO_PLAN_V500", "opt2_v500_z5"))
    _omni_model_mod.apply_plan_quant_modes_inplace(m, _plans_sm.get(_def_plan_sm, _plans_sm.get("opt2_b6m_9m", {})))
    m.fold_lora_weff_inplace()

    with tempfile.TemporaryDirectory(prefix="mvz_eval500_smoke_") as td:
        td_p = Path(td)
        exp = export_v500_bootable_bundle(
            m,
            td_p / "bundle",
            manifest={"is_smoke": True, "dim": cfg.dim, "version": "v5.0.0-smoke"},
            verify_rehydrate=False,
        )
        rep = evaluate_v500_bundle(exp["zip_path"], backend="both", smoke_test=True)
        assert rep["status"] == "PASS" and rep["zip_audit"]["allowlist_count"] == 18

        # 1a. Verify TIER1_BSB_GOLD empty-GT clean-window FP/OOG accounting & positive cal_cert_info co-existence
        _ev_empty = compute_event_f1_ttd_and_oog(
            [[(10, 18)]], [np.ones(60, dtype=bool)], [TIER1_BSB_GOLD], [0.0],
            [np.zeros((1,), dtype=np.float64)], [np.zeros((1,), dtype=np.float64)], [np.zeros((1,), dtype=np.float64)],
        )
        assert _ev_empty["fp"] == 1 and _ev_empty["pos_oog_fp"] == 1, f"Empty-GT TIER1 FP dropped: {_ev_empty}"
        src_ro = td_p / "mock_sum_src"
        src_ro.mkdir()
        (src_ro / "summary.json").write_text(
            json.dumps({"passed_all_veto_gates": True, "core_all_ai": 0.9412, "q3_fpr": 0.005}),
            encoding="utf-8",
        )
        staged = atomic_stage_readonly_dir(src_ro, td_p / "mock_ro_dst")
        sk = extract_cacbench_summary_keys(staged / "summary.json")
        assert sk["passed_all_veto_gates"] is True and sk["core_all_ai"] == 0.9412

    # 3. Template-deduped Q3 EVT, Viterbi min_dur_s=5, Onset, Event-F1/TTD & Bootstrap
    q3 = template_dedup_q3_evt(
        ["快看 https://x.cn/a BV1AbCdEfGhJ 领券", "快看 https://y.cn/b BV1ZzYyXxWwV 领券", "纯正常评论"],
        [2.5, 2.1, -3.0],
        [0, 0, 0],
        thr=1.0,
    )
    assert q3["n_raw"] == 3 and q3["n_templates"] == 2 and q3["n_dedup_fp"] == 1

    sc = np.full(40, -3.0, dtype=np.float64)
    sc[5:11] = 4.0     # 6s real short ad -> MUST survive min_dur_s=5!
    sc[25:29] = 4.0    # 4s brief flash -> MUST be dropped!
    val = np.ones(40, dtype=bool)
    segs_3s = viterbi_3state_decode_v500(sc, val, thr=0.0, min_dur_s=5)
    segs_2s = viterbi_3state_decode_v500(sc, val, thr=0.0, min_dur_s=5, two_state_fallback=True)
    assert len(segs_3s) == 1 and (segs_3s[0][1] - segs_3s[0][0]) >= 5, f"3S Viterbi failed: {segs_3s}"
    assert len(segs_2s) == 1, f"2S fallback failed: {segs_2s}"

    on = compute_onset_metrics(
        [sc], [val], [TIER1_BSB_GOLD], [0.0],
        [np.array([5.0])], [np.array([11.0])], [np.array([1.0])], [np.array([0.5])],
        thr=0.0,
    )
    assert on["onset_2s_all"] == 1.0 and on["onset_2s_lowjit"] == 1.0
    assert "onset_2p64s" in on and "onset_5s" in on and "onset_10s" in on
    _cp = _apply_plateau_3zone_np(np.array([-3.0, 1.0, 5.0]), {"z_thr": 1.0, "s_lo": 2.0, "s_mid": 0.25, "s_hi": 1.5, "w_mid": 0.5})
    assert _cp[0] < 0.01 and _cp[2] > 0.99

    ev = compute_event_f1_ttd_and_oog(
        [[(5, 11), (30, 34)]], [val], [TIER1_BSB_GOLD], [0.0],
        [np.array([5.0])], [np.array([11.0])], [np.array([1.0])],
        ignore_masks=[np.array([i >= 30 and i < 34 for i in range(40)])],
    )
    assert ev["event_f1_iou05"] == 1.0 and ev["pos_oog_fp"] == 0 and ev["steal_gt3s"] == 0

    bs = up_clustered_paired_bootstrap({"u1": 0.90, "u2": 0.92, "u3": 0.91}, {"u1": 0.85, "u2": 0.88, "u3": 0.86}, n_boot=500)
    assert bs["n_ups"] == 3 and bs["mean_delta"] > 0.0

    # Confirm Dataset collator imports remain wired cleanly (no train_v500_omni dependency)
    _tb = collate_text_v500([SyntheticTextSmokeDatasetV500(2, 16)[0]])
    _ob = collate_omni_v500([SyntheticOmniSmokeDatasetV500(2, win_sec=60, max_vis_frames=2)[0]])
    assert _tb["token_ids"].dtype == torch.int32 and _ob["ctc_top14_ids"].dtype == torch.int32
    assert rep["lora_isolation"]["has_lora"] is True and rep["lora_isolation"]["lora_text_u32_xor"] == 0

    # Verify non-stub asset checker rejects synthetic stubs & accepts real v500_prepared assets when present
    assert rep["assets_audit"]["nonstub_ok"] is False

    _m_ev = MeguvizOmniV500Model(cfg).eval()
    # Exercise exact _eval_video_cal_cert Live+VOD+onset_2p64s path on synthetic batches (no regression!)
    _v_ev = _eval_video_cal_cert(
        _m_ev, cfg, ".", ".",
        thr_vid=0.0, thr_vid_source="smoke",
        _ds_override=SyntheticOmniSmokeDatasetV500(2, win_sec=60, max_vis_frames=2),
    )
    assert _v_ev["n_eval_videos"] == 2 and "onset_2_64s" in _v_ev and "vod_metrics" in _v_ev
    assert _v_ev["up_bootstrap"]["status"] == "no_ref_baseline_provided"

    # Verify real cal_cert text evaluator pipeline on tiny synthetic cert rows
    _cert_rows = [
        {"text": f"测试评论示例 {i} 正常观看", "y_ai": 1.0 if i % 2 == 0 else 0.0, "y_pr": 1.0 if i == 0 else 0.0, "has_pr": 1.0, "is_q3": 1.0 if i % 2 == 1 else 0.0, "cal_role": "cert"}
        for i in range(6)
    ]
    _mh_ev = OmniMetaV500Head().eval()
    _mh_ev.meta_t_ai.set_active(True)
    _mh_ev.meta_t_promo.set_active(True)
    _tr = _eval_text_cal_cert(
        _m_ev, cfg, _cert_rows, thr_ai=0.0,
        cal_3zone={"params": {"z_thr": 1.0, "s_lo": 2.0, "s_mid": 0.25, "s_hi": 1.5, "w_mid": 0.5}},
        meta_head=_mh_ev,
        strict_cert_only=True,
    )
    assert _tr["n_eval_text"] == 6 and _tr["meta_active_ai"] is True and _tr["brier"] is not None and _tr["brier_ece_calibrated"] is True
    # Exercise ivap_f32_b64 decoding key + V500DualBackendPredictor alpha_active path
    _lut_sm = IvapLutF32()
    _ivap_b64 = base64.b64encode(_lut_sm.pack_bytes()).decode("ascii")
    assert _load_ivap_lut_from_manifest({"ivap_f32_b64": _ivap_b64}) is not None
    _pred_sm = V500DualBackendPredictor(_m_ev, cfg, {"cal_3zone": {"z_thr": 1.0, "s_lo": 2.0, "s_mid": 0.25, "s_hi": 1.5, "w_mid": 0.5}}, backend="cuda", meta_head=_mh_ev)
    _pa, _pp, _pr0, _ms = _pred_sm.predict(["测试评论示例 0 正常观看", "测试评论示例 1 正常观看"])
    assert _pa.shape == (2,) and _pp.shape == (2,) and np.all(np.isfinite(_pa))
    # Confirm strict_cert_only rejects cal_role=None rows
    assert _eval_text_cal_cert(_m_ev, cfg, [{"text": "普通评论", "y_ai": 0.0}], strict_cert_only=True)["n_eval_text"] == 0

    dt = time.perf_counter() - t0
    print(json.dumps({
        "status": "PASS",
        "elapsed_sec": round(dt, 3),
        "zip_mib": rep["zip_audit"]["zip_mib"],
        "f6_u32_xor": rep["parity_and_onnx"]["f6_u32_xor"],
        "lora_text_u32_xor": rep["lora_isolation"]["lora_text_u32_xor"],
        "p1_pad_max_diff": rep["parity_and_onnx"]["p1_pad_max_diff"],
        "meta_drift0_u32_xor": rep["parity_and_onnx"]["meta_direct"]["meta_drift0_u32_xor"],
        "rehydrate_fp16_ok": rep["parity_and_onnx"]["rehydrate_targets"]["fp16_mixed"]["ok"],
        "rehydrate_d8_ok": rep["parity_and_onnx"]["rehydrate_targets"]["dyn_int8_tier_a"]["ok"],
        "q3_templates": q3["n_templates"],
        "event_f1": ev["event_f1_iou05"],
        "bootstrap_delta": bs["mean_delta"],
        "n_eval_text_smoke": _tr["n_eval_text"],
    }, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Comprehensive Bundle Evaluator")
    ap.add_argument("--zip-path", type=Path, default=None)
    ap.add_argument("--cal-cert", type=Path, default=None)
    ap.add_argument("--text-cal-jsonl", type=Path, default=None)
    ap.add_argument("--vocab-path", type=Path, default=None)
    ap.add_argument("--charlm-path", type=Path, default=None)
    ap.add_argument("--video-meta-backfill", type=Path, default=None)
    ap.add_argument("--cacbench-src", type=Path, default=None)
    ap.add_argument("--cacbench-v2-src", type=Path, default=None)
    ap.add_argument("--video-shards-dir", type=Path, default=None)
    ap.add_argument("--video-splits-json", type=Path, default=None)
    ap.add_argument("--text-train-vids", type=Path, default=None)
    ap.add_argument("--ref-by-up-json", type=Path, default=None)
    ap.add_argument("--max-eval-items", type=int, default=0)
    ap.add_argument("--backend", choices=("both", "pytorch", "onnx"), default="both")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)

    if args.smoke_test:
        return _smoke_test()
    if args.zip_path is None:
        ap.error("--zip-path is required unless --smoke-test is set")
    rep = evaluate_v500_bundle(
        args.zip_path,
        cal_cert_path=args.cal_cert,
        text_cal_jsonl=args.text_cal_jsonl,
        vocab_path=args.vocab_path,
        charlm_path=args.charlm_path,
        video_meta_backfill=args.video_meta_backfill,
        cacbench_src=args.cacbench_src,
        cacbench_v2_src=args.cacbench_v2_src,
        video_shards_dir=args.video_shards_dir,
        video_splits_json=args.video_splits_json,
        text_train_vids=args.text_train_vids,
        ref_by_up_json=args.ref_by_up_json,
        max_eval_items=args.max_eval_items,
        backend=args.backend,
        smoke_test=False,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": rep["status"], "zip_mib": rep["zip_audit"]["zip_mib"], "elapsed_sec": rep["elapsed_sec"]}))
    return 0 if rep.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
