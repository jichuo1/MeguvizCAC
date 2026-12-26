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
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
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
    _TextExportWrap,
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
    V500OmniConfig,
    unpack_mgvz12a_v21,
    validate_v500_onnx_graph,
)

_BANNED_CODEC_IDS: frozenset[int] = frozenset({7, 8, 9, 10})
_BANNED_CODEC_NAMES: frozenset[str] = frozenset({"u4", "nf4", "any4", "u3", "w4"})
_TEMPLATE_URL_RE = re.compile(r"https?://\S+|www\.\S+|b23\.tv/\S+", re.IGNORECASE)
_TEMPLATE_VID_RE = re.compile(r"\b(?:BV[0-9A-Za-z]{10}|av\d{1,12})\b", re.IGNORECASE)
_TEMPLATE_WS_RE = re.compile(r"\s+")
_REQUIRED_SUMMARY_KEYS: Tuple[str, ...] = ("passed_all_veto_gates", "core_all_ai")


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
    out: Dict[str, Any] = {
        "passed_all_veto_gates": bool(raw["passed_all_veto_gates"]),
        "core_all_ai": raw["core_all_ai"] if isinstance(raw["core_all_ai"], (int, float, dict)) else None,
    }
    for opt_k in ("version", "dim_C_Q3_all_ai_fpr05", "overall_auc", "overall_f1", "q3_fpr"):
        if opt_k in raw and isinstance(raw[opt_k], (str, int, float, bool)):
            out[opt_k] = raw[opt_k]
    return out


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
        norm = strip_url_bv_template(txt)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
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
    c_02: float = 5.5,
    c_20: float = 4.0,
    two_state_fallback: bool = False,
) -> List[Tuple[int, int]]:
    """Semi-Markov 3-State (S0=clean, S1=pre-segue, S2=core) Viterbi decoder.

    When `two_state_fallback=True`, sets `c_01 = +inf` reducing exactly to 2-State.
    Returns half-open contiguous integer-second intervals `[st_s, ed_s)` where
    `S2` (or sustained `S1->S2` core) is active, enforcing `min_dur_s` and merging
    short gaps `<= gap_merge_s`.
    """
    sc = np.asarray(scores_1hz, dtype=np.float64)
    val = np.asarray(valid_mask, dtype=bool)
    n = int(sc.shape[0])
    if n == 0 or not bool(val.any()):
        return []

    eff_c01 = math.inf if two_state_fallback else float(c_01)
    emit_s2 = sc - float(thr)
    emit_s1 = 0.45 * (sc - (float(thr) - 0.8))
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
) -> Dict[str, float]:
    """Strict causal onset hit rates at 2s, 2.64s, 5s, and 10s."""
    hits: Dict[str, List[int]] = {
        "onset_2s_all": [],
        "onset_2s_lowjit": [],
        "onset_2p64s": [],
        "onset_5s": [],
        "onset_10s": [],
    }
    for sc, val, tier, ws, sst, sed, sva, sj in zip(
        scores_list, valid_list, tiers, win_starts, seg_starts, seg_ends, seg_valid, s_jitters
    ):
        if int(tier) != TIER1_BSB_GOLD:
            continue
        fired = np.asarray(val, dtype=bool) & (np.asarray(sc, dtype=np.float64) > float(thr))
        n = int(fired.shape[0])
        bin_ends = float(ws) + np.arange(n, dtype=np.float64) + 1.0
        bin_starts = bin_ends - 1.0
        for idx in range(int(sva.shape[0])):
            if float(sva[idx]) < 0.5:
                continue
            st = float(sst[idx])
            ed = float(sed[idx])
            jit = float(sj[idx]) if idx < len(sj) else 99.0
            active = fired & (bin_ends > st) & (bin_starts < ed)
            if active.any():
                first_ttd = max(0.0, float(bin_ends[int(np.where(active)[0][0])] - st))
            else:
                first_ttd = math.inf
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

        if int(tier) == TIER1_BSB_GOLD and gt_segs:
            matched: Set[int] = set()
            for ps, pe in psegs:
                p_start = float(ws) + float(ps)
                p_end = float(ws) + float(pe)
                sl = ign[max(0, ps) : min(len(ign), pe)]
                if sl.size > 0 and bool(sl.all()):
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
                if overlaps_any:
                    for gs, ge in gt_segs:
                        if max(0.0, min(p_end, ge) - max(p_start, gs)) > 0.0:
                            if max(0.0, gs - p_start) + max(0.0, p_end - ge) > 3.0:
                                steal_gt3s += 1
                                break
                if best_j >= 0 and best_iou >= iou_thr:
                    tp += 1
                    matched.add(best_j)
                    gs, _ge = gt_segs[best_j]
                    ttds.append(max(0.0, p_start + 1.0 - gs))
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


def audit_rehydrated_onnx_suite(
    unpack_dir: Union[str, Path],
    model_cpu: MeguvizOmniV500Model,
    cfg: V500OmniConfig,
    *,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Rehydrate base FP32 + fp16_mixed + dyn_int8_tier_a and verify ALL parity gates."""
    import onnxruntime as ort

    udir = Path(unpack_dir)
    mgvz_path = udir / "bundle_v12a_omni_v5.mgvz"
    bmap_path = udir / "v500_bind_map.bin"
    skel_names = [fn for fn in BOOTABLE_FILE_ALLOWLIST_V500 if fn.endswith("_fp32.skel.onnx")]
    skel_reports: Dict[str, Any] = {}

    # 1. Validate every base FP32 skeleton rehydrated cleanly (Forb(21)==={}, Cast(INT64)===0, max_rank<=4)
    rehyd_dir = udir / "_rehyd_eval"
    rehyd_dir.mkdir(parents=True, exist_ok=True)
    text_fp32_path: Optional[Path] = None
    for sname in skel_names:
        out_p = rehyd_dir / sname.replace(".skel.onnx", ".rehyd.onnx")
        rehydrate_v500_onnx(udir / sname, mgvz_path, bmap_path, target_mode="fp32", out_path=out_p)
        vr = validate_v500_onnx_graph(out_p, max_rank=4, forbid_cast_int64=True, allow_dyn_int8=False)
        forb = sorted(vr.get("forb", ()))
        if (not bool(vr.get("ok", False))) or forb or int(vr.get("max_rank", 0)) > 4 or int(vr.get("cast_to_int64", 0)) > 0:
            raise AssertionError(f"ONNX gate failed on {sname}: {vr}")
        skel_reports[sname] = {
            "forbidden_ops": forb,
            "max_rank": int(vr.get("max_rank", 0)),
            "cast_to_int64": int(vr.get("cast_to_int64", 0)),
        }
        if sname == "v500_text_fp32.skel.onnx":
            text_fp32_path = out_p

    assert text_fp32_path is not None

    # 2. Fresh-ORT 1T CPU session on rehydrated FP32 text model
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(text_fp32_path), sess_options=so, providers=["CPUExecutionProvider"])

    torch.manual_seed(20260501)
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
    pt_ort_max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out, ort_out_1))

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

    # 3. Dual-Target Rehydration probes: fp16_mixed (allow_dyn_int8=False) & dyn_int8_tier_a (allow_dyn_int8=True)
    rehyd_targets: Dict[str, Any] = {}
    for tmode, allow_d8 in (("fp16_mixed", False), ("dyn_int8_tier_a", True)):
        tgt_p = rehyd_dir / f"v500_text.{tmode}.onnx"
        try:
            rehydrate_v500_onnx(
                udir / "v500_text_fp32.skel.onnx",
                mgvz_path,
                bmap_path,
                target_mode=tmode,
                out_path=tgt_p,
            )
            vr_t = validate_v500_onnx_graph(tgt_p, max_rank=4, forbid_cast_int64=True, allow_dyn_int8=allow_d8)
            forb_t = sorted(vr_t.get("forb", ()))
            entry_info: Dict[str, Any] = {
                "ok": bool(vr_t.get("ok", False)) and (not forb_t) and int(vr_t.get("max_rank", 0)) <= 4 and int(vr_t.get("cast_to_int64", 0)) == 0,
                "forbidden_ops": forb_t,
                "max_rank": int(vr_t.get("max_rank", 0)),
                "cast_to_int64": int(vr_t.get("cast_to_int64", 0)),
                "size_kib": round(tgt_p.stat().st_size / 1024.0, 2),
            }
            if entry_info["ok"]:
                try:
                    s_t = ort.InferenceSession(str(tgt_p), sess_options=so, providers=["CPUExecutionProvider"])
                    o_t = s_t.run(None, feeds)
                    entry_info["finite"] = all(bool(np.isfinite(x).all()) for x in o_t)
                    entry_info["cos_vs_fp32"] = round(min(_cosine_sim(a, b) for a, b in zip(ort_out_1[:2], o_t[:2])), 6)
                except Exception as exc:
                    entry_info["ort_cpu_note"] = str(exc)[:160]
            rehyd_targets[tmode] = entry_info
        except Exception as exc:
            rehyd_targets[tmode] = {"ok": False, "error": str(exc)[:200]}

    # 4. F6_u32_xor === 0 (promo head perturbation must NOT touch AI logits)
    saved_pr = model_cpu.b1_text.pr_cls3.weight.detach().clone()
    with torch.no_grad():
        ai_base = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"].numpy().copy()
        model_cpu.b1_text.pr_cls3.weight.add_(1.5)
        ai_pert = model_cpu.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"].numpy().copy()
        model_cpu.b1_text.pr_cls3.weight.copy_(saved_pr)
    f6_xor = _u32_xor_max(ai_base, ai_pert)

    # 5. Pre-fusion CBM R00..R05 zero-crosstalk & Live (0,0) causal_diff === 0.0
    frames = torch.randn(2, 2, 3, 64, 64)
    mel = torch.randn(2, 64, cfg.n_mels)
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
        mel_future[:, 32:, :] += 25.0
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

    # 6. Direct exported meta_v500_triad.bin verification
    meta_rep = _audit_meta_triad_direct((udir / "meta_v500_triad.bin").read_bytes())

    assert ort_det_xor == 0, f"ORT non-determinism u32_xor={ort_det_xor}"
    assert pt_ort_max_diff < 1e-4, f"PT vs ORT mismatch={pt_ort_max_diff}"
    assert p1_max_diff < 1e-5, f"P1 pad invariance failed={p1_max_diff}"
    assert f6_xor == 0, f"F6_u32_xor={f6_xor}"
    assert pre_vis_xor == 0 and pre_aud_xor == 0 and pre_page_xor == 0, (
        f"Pre-fusion CBM crosstalk: vis={pre_vis_xor}, aud={pre_aud_xor}, page={pre_page_xor}"
    )
    assert live_sys2_max == 0.0, f"Sys2 leaked into Live mode: {live_sys2_max}"

    return {
        "skeletons": skel_reports,
        "rehydrate_targets": rehyd_targets,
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
        "meta_direct": meta_rep,
        "cbm14_len": len(CBM_V5_14D),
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
    """Exact mirror of train_v500_omni._eval_plateau_3zone on unified z_bin."""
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
    strict_cert_only: bool = True,
    max_items: int = 0,
) -> Dict[str, Any]:
    """Run real pure-text evaluation strictly on cal_cert rows."""
    allowed_roles = ("cert", 2, "2") if strict_cert_only else (None, "cert", 2, "2")
    cert_rows = [r for r in rows if r.get("cal_role") in allowed_roles]
    if max_items > 0:
        cert_rows = cert_rows[:max_items]
    if not cert_rows:
        return {"n_eval_text": 0, "status": "empty_cert_rows"}

    ds = TextCommentDatasetV500(
        cert_rows,
        max_len=128,
        engram_prime_mod=cfg.engram_prime_mod,
        tokenizer_path=vocab_path,
        charlm_path=charlm_path,
    )
    z_ai_all: List[np.ndarray] = []
    z_pr_all: List[np.ndarray] = []
    y_ai_all: List[np.ndarray] = []
    y_pr_all: List[np.ndarray] = []
    has_pr_all: List[np.ndarray] = []
    is_q3_all: List[np.ndarray] = []
    raw_texts: List[str] = []

    ev_dev = torch.device("cuda:0" if (torch.cuda.is_available() and len(ds) >= 64) else "cpu")
    bs = 256 if ev_dev.type == "cuda" else 64
    n_w = min(4, os.cpu_count() or 1) if (ev_dev.type == "cuda" and len(ds) >= 512) else 0
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=n_w, collate_fn=collate_text_v500, pin_memory=(ev_dev.type == "cuda"),
    )
    model_cpu.to(ev_dev).eval()
    try:
        with torch.no_grad():
            for batch in loader:
                out = model_cpu.forward_text(
                    batch["token_ids"].to(ev_dev, dtype=torch.int32),
                    batch["attn_mask"].to(ev_dev, dtype=torch.float32),
                    batch["eg_ids"].to(ev_dev, dtype=torch.int32),
                    batch["tok_side20"].to(ev_dev, dtype=torch.float32),
                )
                z_ai_all.append(out["z_ai"].detach().cpu().numpy().astype(np.float64).ravel())
                z_pr_all.append(out["z_pr"].detach().cpu().numpy().astype(np.float64).ravel())
                y_ai_all.append(batch["y_ai"].detach().cpu().numpy().astype(np.float64).ravel())
                y_pr_all.append(batch["y_pr"].detach().cpu().numpy().astype(np.float64).ravel())
                has_pr_all.append(batch["has_pr"].detach().cpu().numpy().astype(np.float64).ravel())
                is_q3_all.append(batch["is_q3"].detach().cpu().numpy().astype(np.float64).ravel())
                rt = batch.get("raw_text", [])
                raw_texts.extend(str(x) for x in rt)
    finally:
        model_cpu.to("cpu")

    z_ai = np.concatenate(z_ai_all)
    z_pr = np.concatenate(z_pr_all)
    y_ai_bin = (np.concatenate(y_ai_all) >= 0.5).astype(np.int32)
    y_pr_bin = (np.concatenate(y_pr_all) >= 0.5).astype(np.int32)
    has_pr = np.concatenate(has_pr_all) > 0.5
    is_q3 = np.concatenate(is_q3_all) > 0.5

    ai_auroc, ai_ap = _auroc_pr_np(y_ai_bin, z_ai)
    preds = (z_ai >= float(thr_ai)).astype(np.int32)
    tp = int(((preds == 1) & (y_ai_bin == 1)).sum())
    fp = int(((preds == 1) & (y_ai_bin == 0)).sum())
    fn = int(((preds == 0) & (y_ai_bin == 1)).sum())
    prec = float(tp) / float(max(1, tp + fp))
    rec = float(tp) / float(max(1, tp + fn))
    ai_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    promo_auroc = float("nan")
    if bool(has_pr.any()):
        promo_auroc, _ = _auroc_pr_np(y_pr_bin[has_pr], z_pr[has_pr])

    z_bin = np.clip(z_ai + math.log(2.0), -30.0, 30.0)
    cal_params = cal_3zone.get("params") if isinstance(cal_3zone, Mapping) and isinstance(cal_3zone.get("params"), Mapping) else cal_3zone
    req_cal = ("z_thr", "s_lo", "s_mid", "s_hi", "w_mid")
    if isinstance(cal_params, Mapping) and all(k in cal_params for k in req_cal):
        probs = _apply_plateau_3zone_np(z_bin, cal_params)
        cal_applied = True
    else:
        probs = 1.0 / (1.0 + np.exp(-z_bin))
        cal_applied = False
    brier, ece = _compute_brier_ece(probs, y_ai_bin)

    q3_mask = is_q3 & (y_ai_bin == 0)
    if bool(q3_mask.any()) and len(raw_texts) == len(z_ai):
        q3_rep = template_dedup_q3_evt(
            [raw_texts[i] for i in range(len(raw_texts)) if q3_mask[i]],
            z_ai[q3_mask].tolist(),
            [0] * int(q3_mask.sum()),
            thr=float(thr_ai),
        )
    else:
        q3_rep = {"n_raw": 0, "n_templates": 0, "dedup_q3_fpr": float("nan")}

    return {
        "n_eval_text": int(len(ds)),
        "thr_ai": float(thr_ai),
        "ai_auroc": round(ai_auroc, 6) if math.isfinite(ai_auroc) else None,
        "ai_ap": round(ai_ap, 6) if math.isfinite(ai_ap) else None,
        "ai_f1_at_thr": round(ai_f1, 6),
        "promo_auroc": round(promo_auroc, 6) if math.isfinite(promo_auroc) else None,
        "q3_template_dedup": q3_rep,
        "brier": round(brier, 6) if math.isfinite(brier) else None,
        "ece": round(ece, 6) if math.isfinite(ece) else None,
        "brier_ece_calibrated": bool(cal_applied),
    }


def _extract_valid_1hz(batch: Mapping[str, Any], t_len: int, idx: int = 0) -> np.ndarray:
    """Derive real 1 Hz non-pad validity mask from mel_mask or valid_samples (never leaks ignore_segments!)."""
    if "mel_mask" in batch:
        mm = batch["mel_mask"][idx].detach().cpu().numpy().astype(np.float32)
        n_full = min(t_len, mm.shape[0] // 100)
        val = np.zeros(t_len, dtype=bool)
        if n_full > 0:
            val[:n_full] = (mm[: n_full * 100].reshape(n_full, 100).mean(axis=1) > 0.5)
        if not val.any():
            val[:] = True
        return val
    if "valid_samples" in batch:
        vs = int(batch["valid_samples"][idx].item())
        n_sec = max(1, min(t_len, vs // 16000))
        val = np.zeros(t_len, dtype=bool)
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
    ref_by_up: Optional[Mapping[int, float]] = None,
    max_items: int = 0,
    _ds_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run real cal_cert video evaluation (Live + VOD) with 3-State Viterbi, Onset & Event-F1/TTD."""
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
            "mil_scores": [], "mil_scores_sys1": [], "sys2_deltas": [], "mil_labels": [], "cand_by_up": {},
        }

    def _collect_batch(acc: Dict[str, Any], batch: Mapping[str, Any], out: Mapping[str, torch.Tensor], is_live_mode: bool) -> None:
        sc_b = out["promo_logit_1hz"].detach().cpu().numpy().astype(np.float64)
        mil_b = out["video_mil_logit"].detach().cpu().numpy().astype(np.float64)
        s2_b = (
            out["z_sys2_delta"].detach().cpu().numpy().astype(np.float64).reshape(-1)
            if ((not is_live_mode) and ("z_sys2_delta" in out))
            else None
        )
        b_sz = int(sc_b.shape[0])
        for bi in range(b_sz):
            sc = sc_b[bi]
            t_len = int(sc.shape[0])
            val = _extract_valid_1hz(batch, t_len, idx=bi)
            if "sponsor_ignore_mask_1hz" in batch:
                ign = (batch["sponsor_ignore_mask_1hz"][bi].detach().cpu().numpy()[:t_len] > 0.5)
            else:
                ign = np.zeros(t_len, dtype=bool)
            segs = viterbi_3state_decode_v500(sc, val, thr=float(thr_vid), min_dur_s=5)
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
            ms_sys1 = float(mil_b[bi])
            sys2_d = float(s2_b[bi]) if s2_b is not None else 0.0
            ms = ms_sys1 + sys2_d
            ml = int(batch["video_mil_y"][bi].item() >= 0.5)
            acc["mil_scores"].append(ms)
            acc["mil_scores_sys1"].append(ms_sys1)
            acc["sys2_deltas"].append(sys2_d)
            acc["mil_labels"].append(ml)
            up_id = int(batch["up_mid"][bi].item())
            acc["cand_by_up"].setdefault(up_id, []).append(float(ml == int(ms >= float(thr_vid))))

    def _finalize_acc(acc: Dict[str, Any]) -> Dict[str, Any]:
        ev_rep = compute_event_f1_ttd_and_oog(
            acc["pred_segs"], acc["valid"], acc["tiers"], acc["win_starts"],
            acc["seg_starts"], acc["seg_ends"], acc["seg_valid"],
            ignore_masks=acc["ignore_masks"], iou_thr=0.5,
        )
        on_rep = compute_onset_metrics(
            acc["scores"], acc["valid"], acc["tiers"], acc["win_starts"],
            acc["seg_starts"], acc["seg_ends"], acc["seg_valid"], acc["s_jitters"], thr=float(thr_vid),
        )
        vid_auroc, vid_ap = _auroc_pr_np(np.array(acc["mil_labels"], dtype=np.int32), np.array(acc["mil_scores"], dtype=np.float64))
        vid_auroc_s1, vid_ap_s1 = _auroc_pr_np(np.array(acc["mil_labels"], dtype=np.int32), np.array(acc["mil_scores_sys1"], dtype=np.float64))
        up_means = {u: float(np.mean(vs)) for u, vs in acc["cand_by_up"].items()}
        if ref_by_up is not None and len(up_means) >= 2:
            common = {u: float(ref_by_up[u]) for u in up_means if u in ref_by_up}
            bs_rep: Dict[str, Any] = (
                up_clustered_paired_bootstrap({u: up_means[u] for u in common}, common, n_boot=200)
                if len(common) >= 2
                else {"n_ups": len(common), "status": "insufficient_matched_ref_ups"}
            )
        else:
            bs_rep = {"n_ups": len(up_means), "status": "no_ref_baseline_provided"}
        return {
            "event_f1_at_0_5": ev_rep["event_f1_iou05"],
            "median_ttd_s": ev_rep["median_ttd_s"] if math.isfinite(ev_rep["median_ttd_s"]) else None,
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
            "sys2_delta_mean": round(float(np.mean(acc["sys2_deltas"])), 6) if acc["sys2_deltas"] else 0.0,
            "up_bootstrap": {k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in bs_rep.items()},
        }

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

    live_rep = _finalize_acc(acc_live)
    vod_rep = _finalize_acc(acc_vod)
    out_rep = {
        "split_keys": split_keys,
        "n_eval_videos": int(len(ds)),
        "thr_vid": float(thr_vid),
        "thr_vid_source": thr_vid_source,
        **live_rep,
        "vod_metrics": {
            "event_f1_at_0_5": vod_rep["event_f1_at_0_5"],
            "median_ttd_s": vod_rep["median_ttd_s"],
            "pos_oog_fp": vod_rep["pos_oog_fp"],
            "steal_gt3s": vod_rep["steal_gt3s"],
            "video_auroc": vod_rep["video_auroc"],
            "video_ap": vod_rep["video_ap"],
            "video_auroc_sys1": vod_rep["video_auroc_sys1"],
            "video_ap_sys1": vod_rep["video_ap_sys1"],
            "sys2_delta_mean": vod_rep["sys2_delta_mean"],
        },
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
    video_shards_dir: Optional[Union[str, Path]] = None,
    video_splits_json: Optional[Union[str, Path]] = None,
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
        _meta, tensors = unpack_mgvz12a_v21(unpack_dir / "bundle_v12a_omni_v5.mgvz", return_torch=True)

        # #621 §3: Auto-attach Block-3 Omni-LoRA BEFORE load_state_dict so LoRA tensors are NOT silently dropped!
        lora_a_keys = [k for k in tensors if ".lora_a" in k]
        if lora_a_keys:
            lora_r = int(tensors[lora_a_keys[0]].shape[0])
            model_cpu.attach_omni_lora(rank=lora_r, alpha=float(2 * lora_r), freeze_base=True)

        incompat = model_cpu.load_state_dict(tensors, strict=False)
        model_cpu.eval()
        loaded = len(tensors) - len(incompat.unexpected_keys)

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
        if backend in ("both", "onnx"):
            parity_report = audit_rehydrated_onnx_suite(unpack_dir, model_cpu, cfg, smoke_test=smoke_test)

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

        # Optional summary-key-only verification from atomic read-only staging (L15 / L16)
        cacbench_summary: Optional[Dict[str, Any]] = None
        if cacbench_src is not None:
            ro_dir = atomic_stage_readonly_dir(cacbench_src, "/tmp/cacbench_ro")
            for cand in ("summary.json", "eval_summary.json", "cacbench_summary.json"):
                cp = ro_dir / cand
                if cp.is_file():
                    cacbench_summary = extract_cacbench_summary_keys(cp)
                    break

        # Optional real cal_cert text evaluation (.jsonl / .jsonl.gz)
        text_eval_report: Optional[Dict[str, Any]] = None
        cal_cert_info: Optional[Dict[str, Any]] = None
        text_src: Optional[Path] = None
        if text_cal_jsonl is not None and Path(text_cal_jsonl).is_file():
            text_src = Path(text_cal_jsonl)
        elif cal_cert_path is not None and Path(cal_cert_path).is_file():
            cp_str = str(cal_cert_path).lower()
            if cp_str.endswith(".jsonl") or cp_str.endswith(".jsonl.gz"):
                text_src = Path(cal_cert_path)
            else:
                cc = json.loads(Path(cal_cert_path).read_text(encoding="utf-8"))
                if isinstance(cc, dict):
                    cal_cert_info = {
                        "keys": sorted(cc.keys()),
                        "n_items": len(cc.get("rows", [])) if isinstance(cc.get("rows"), list) else None,
                    }
        cal_3zone_manifest = manifest.get("cal_3zone") if isinstance(manifest.get("cal_3zone"), Mapping) else manifest.get("cal")
        thr_vid, thr_vid_src = 0.0, "default_0.0"
        for _vk in ("evt_vid", "video_evt"):
            _vb = manifest.get(_vk)
            if isinstance(_vb, Mapping) and _vb.get("z_thr") is not None:
                try:
                    _vv = float(_vb["z_thr"])
                    if math.isfinite(_vv):
                        thr_vid, thr_vid_src = _vv, f"manifest.{_vk}.z_thr"
                        break
                except (TypeError, ValueError):
                    pass
        if thr_vid_src == "default_0.0" and manifest.get("video_thr") is not None:
            try:
                _vv = float(manifest["video_thr"])
                if math.isfinite(_vv):
                    thr_vid, thr_vid_src = _vv, "manifest.video_thr"
            except (TypeError, ValueError):
                pass
        if text_src is not None:
            cert_rows = load_v320_jsonl_gz(text_src, cal_role="cert", max_rows=max_eval_items if max_eval_items > 0 else None)
            text_eval_report = _eval_text_cal_cert(
                model_cpu, cfg, cert_rows,
                vocab_path=eff_vocab, charlm_path=eff_charlm, thr_ai=thr_ai,
                cal_3zone=cal_3zone_manifest if isinstance(cal_3zone_manifest, Mapping) else None,
                strict_cert_only=True, max_items=max_eval_items,
            )

        # Optional real cal_cert video evaluation (no raw comment inspection)
        video_eval_info: Optional[Dict[str, Any]] = None
        if video_shards_dir is not None and video_splits_json is not None:
            video_eval_info = _eval_video_cal_cert(
                model_cpu, cfg, video_shards_dir, video_splits_json,
                vocab_path=eff_vocab, charlm_path=eff_charlm, video_meta_backfill=video_meta_backfill,
                thr_vid=thr_vid, thr_vid_source=thr_vid_src, max_items=max_eval_items,
            )

    elapsed = time.perf_counter() - t0
    return {
        "status": "PASS",
        "backend": backend,
        "smoke_test": bool(smoke_test),
        "zip_path": str(zip_path),
        "loaded_tensors": int(loaded),
        "assets_audit": assets_audit,
        "lora_isolation": lora_iso_audit,
        "manifest_calib_audit": {
            "evt": m_has_evt,
            "cal": m_has_cal,
            "ivap": m_has_ivap,
            "meta": m_has_meta,
            "ok": manifest_calib_ok,
        },
        "zip_audit": {k: v for k, v in zip_audit.items() if k != "manifest"},
        "parity_and_onnx": parity_report,
        "cacbench_summary": cacbench_summary,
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
    m.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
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

        # 2. Atomic staging + L16 summary-key verifier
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
    _tr = _eval_text_cal_cert(
        _m_ev, cfg, _cert_rows, thr_ai=0.0,
        cal_3zone={"params": {"z_thr": 1.0, "s_lo": 2.0, "s_mid": 0.25, "s_hi": 1.5, "w_mid": 0.5}},
        strict_cert_only=True,
    )
    assert _tr["n_eval_text"] == 6 and _tr["brier"] is not None and _tr["brier_ece_calibrated"] is True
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
    ap.add_argument("--video-shards-dir", type=Path, default=None)
    ap.add_argument("--video-splits-json", type=Path, default=None)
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
        video_shards_dir=args.video_shards_dir,
        video_splits_json=args.video_splits_json,
        max_eval_items=args.max_eval_items,
        backend=args.backend,
        smoke_test=False,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": rep["status"], "zip_mib": rep["zip_audit"]["zip_mib"], "elapsed_sec": rep["elapsed_sec"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
