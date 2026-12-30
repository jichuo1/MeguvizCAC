# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 ("OmniPrism-V5") Single-GPU Adaptive Training Pipeline.

Implements the complete 8-stage single-GPU execution graph (`PRO 6000 96GB sm_120`
primary, `A100 80G/40G sm_80` secondary, `T4` / CPU graceful fallback):
  stage0-pretrain -> m1-text -> m2a-audio -> m2b-vision ->
  m3a-omni -> m4a-lardo-qat -> m3b-sys2 -> m4b-calib-meta

Enforces project-wide preflight and release invariants (`Q1-Q18`, `L1-L27`):
  - Single-GPU adaptive hardware config reading `hw["micro_bs"]` from
    `tensorleap_backbone.auto_configure_backbone_for_gpu`.
  - `sm_120` `bias=316.0` BF16 numerical canary + `NVIDIA_TF32_OVERRIDE=0` during
    two-stage FP32 QARepVGG BN-fold and `m4b-calib-meta`.
  - `Engram` `row 0 === +0.0f` and zero pre-clip grad, `wd=0.0` on depthwise
    convs (excluding `Canon-k4`, which keeps `wd=0.01`), norms, biases, gates.
  - Pre-AGC `i16` PCM ring -> zero-sync mutually-exclusive `p_clean=0.55` GPU
    waveform aug -> causal AGC -> causal `center=False` STFT -> zero-sync
    vectorized SpecAugment (clean rows exempted).
  - OOB-safe `5,377`-logit student / `17`-bucket FP32 `xlogy` Soft-CTC RB-KL
    (`mean(p_rem) > 0.35 -> 0.25x`), `hu_nonq3`-only TopPush pAUC (`L1`),
    `--min-save-step >= 200` (`L3`), post-Stage3b `*_fp16_master.pt` Block-Soup
    (`L11`), FP16 self-distill guarded W8-QAT (`L7`) recording `post_qat_fit_sel`
    and `qat_adopted` (`L13`), alternating two-slot atomic checkpointing (`L24`),
    and URL/BV-stripped template-deduped Q3 EVT (`L25/L27`) + Plateau 3-Zone
    (`p(-3) < 0.018`, `L5/L9`) + Host `K=256` FP32 IVAP LUT (`3,072 B`) +
    `OmniMetaV500Head` (`Q11` exact `0.0`-delta fallback) + 18-file ZIP export.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import zipfile
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import tensorleap_backbone as _tl
from . import v500_firewall_and_data as _fd
from . import v500_omni_spec as _spec
from .v500_firewall_and_data import (
    OmniWindowDatasetV500,
    PreAgcAudioEpochRingV5,
    SyntheticOmniSmokeDatasetV500,
    SyntheticTextSmokeDatasetV500,
    TarShardIndexV500,
    TextCommentDatasetV500,
    _derive_up_id_int32_v500,
    _encode_head_tail_side20_v500,
    _extract_b6_hangate_ch48_v500,
    _load_v500_charlm,
    _load_v500_tokenizer,
    _load_video_meta_backfill_v500,
    backfill_and_quarantine_cf_pairs_v500,
    canonicalize_bvid,
    canonicalize_text_v500,
    collate_omni_v500,
    collate_text_v500,
    collect_cacbench_id_holdouts_v500,
    compute_engram_ids_v500,
    extract_meta_features_v500,
    load_splits_json_v500,
    load_v320_jsonl_gz,
)
from .v500_omni_model import (
    MeguvizOmniV500Model,
    apply_plan_quant_modes_inplace,
    collect_v500_dw_param_ids,
    compute_canonical_vid_sys1_v500,
    export_v500_bootable_bundle,
    is_v500_decay_matrix_weight,
    rehydrate_v500_onnx,
    set_v500_qat_mode,
)
from .v500_omni_spec import (
    AUDIO_MEL_HZ,
    AUDIO_SAMPLE_RATE,
    BOOTABLE_FILE_ALLOWLIST_V500,
    CBM_V5_14D,
    CBM_V5_14D_IDX,
    CTC_BLANK_IDX,
    CTC_SPECIAL_PREFIX_LEN,
    CTC_STUDENT_LOGITS,
    DEFAULT_LARDO_PLAN_V500,
    Crf3ConfigV5,
    FP16_MASK_NEG,
    FP16_MIN_NORMAL,
    IvapLutF32,
    MAX_PLUGIN_ZIP_MIB,
    NON_MGVZ_OVERHEAD_MIB,
    OPT2_D9_MAX_MIB,
    OPT2_L32_MAX_MIB,
    OPT2_M1_FP16_BUDGET,
    OPT2_M4_FP16_BUDGET,
    OPT2_TARGET_PARAMS,
    STAGE_NAMES_V500,
    SUBKIND_PAUC_ELIGIBLE,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    V500OmniConfig,
    V500_VERSION_TAG,
    build_v500_opt2_lardo_plans,
    estimate_v500_bootable_budget,
    infer_block_id,
    pack_mgvz12a_v21,
    soft_ctc_rb_kl_fp32,
    unpack_mgvz12a_v21,
)
from .v500_teacher_factory import (
    M1TextTeacherBridgeConfigV500,
    M2aAudioTeacherFactoryV500,
    OnlineDualVisionTeacherV500,
    SequentialTeacherWorkspaceV500,
    TeacherCacheReaderV500,
    compute_irepa_spatial_loss_v500,
    plan_single_gpu_teacher_execution_v500,
)

# ---------------------------------------------------------------------------
# 1. Precision, Determinism, Canaries & Atomic I/O Helpers
# ---------------------------------------------------------------------------

_URL_STRIP_RE = re.compile(r"https?://[^\s<>\"']+|b23\.tv/\S+", re.IGNORECASE)
_BV_STRIP_RE = re.compile(r"\b(BV[0-9A-Za-z]{10}|av\d{1,12})\b")
_WS_COLLAPSE_RE = re.compile(r"\s+")

STAGE_ORDER_V500: Tuple[str, ...] = (
    "stage0-pretrain",
    "m1-text",
    "r0-distill",
    "m2a-audio",
    "m2b-vision",
    "m3a-omni",
    "m4a-lardo-qat",
    "m3b-sys2",
    "m4b-calib-meta",
)
STAGE_CHOICES_V500: Tuple[str, ...] = tuple(
    list(STAGE_ORDER_V500) + [s for s in STAGE_NAMES_V500 if s not in STAGE_ORDER_V500]
)


def _roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = (y[m] > 0.5).astype(np.int64), s[m]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def _average_precision_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = (y[m] > 0.5).astype(np.int64), s[m]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / float(n_pos))


def _hash_fallback_group_id_v500(key: Any) -> int:
    s = str(key or "").strip()
    if not s:
        return 1
    h = hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=4).digest()
    return (int.from_bytes(h, "little") & 0x7FFFFFFF) or 1


def _resolve_group_id_v500(rec: Any, backfill: Optional[Mapping[str, Any]] = None, fallback_idx: int = 0) -> int:
    if isinstance(rec, Mapping):
        uid = int(_derive_up_id_int32_v500(dict(rec), dict(backfill) if isinstance(backfill, Mapping) else None))
        if uid > 0:
            return uid
        for k in ("bvid", "video_id", "window_id", "bv"):
            rv = rec.get(k)
            if rv:
                cb = canonicalize_bvid(str(rv)) or str(rv)
                return _hash_fallback_group_id_v500(f"vid:{cb}")
    return _hash_fallback_group_id_v500(f"row:{fallback_idx}")


def _build_l2sp_anchors(
    model: nn.Module,
    rules: Sequence[Tuple[str, float]],
    *,
    exclude_substrings: Tuple[str, ...] = (),
) -> List[Tuple[nn.Parameter, torch.Tensor, float]]:
    """Build GPU-resident L2-SP reference anchors `(param, ref_fp32, lambda)` matching first prefix rule."""
    anchors: List[Tuple[nn.Parameter, torch.Tensor, float]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if exclude_substrings and any(sub in name for sub in exclude_substrings):
            continue
        lam = 0.0
        for pref, w in rules:
            if name.startswith(pref):
                lam = float(w)
                break
        if lam > 0.0:
            anchors.append((p, p.detach().float().clone(), lam))
    return anchors


def _compute_l2sp_loss(
    anchors: Sequence[Tuple[nn.Parameter, torch.Tensor, float]],
    device: torch.device,
) -> torch.Tensor:
    if not anchors:
        return torch.zeros((), device=device, dtype=torch.float32)
    tot = torch.zeros((), device=device, dtype=torch.float32)
    for p, ref, lam in anchors:
        if p.requires_grad:
            tot = tot + (0.5 * lam) * (p.float() - ref.to(device=p.device)).square().sum()
    return tot


def _unwrap_plan_codec_overrides(
    model: nn.Module,
    plan_name: str = DEFAULT_LARDO_PLAN_V500,
) -> Dict[str, str]:
    plans = build_v500_opt2_lardo_plans(model)
    plan_cfg = plans.get(plan_name, plans.get(DEFAULT_LARDO_PLAN_V500, plans.get("opt2_v500", {})))
    if isinstance(plan_cfg, Mapping):
        if "codec_overrides" in plan_cfg and isinstance(plan_cfg["codec_overrides"], Mapping):
            return {str(k): str(v) for k, v in plan_cfg["codec_overrides"].items()}
        if "codec_map" in plan_cfg and isinstance(plan_cfg["codec_map"], Mapping):
            return {str(k): str(v) for k, v in plan_cfg["codec_map"].items()}
        return {str(k): str(v) for k, v in plan_cfg.items() if isinstance(v, str)}
    return {}


def _build_deploy_sd_for_mgvz(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd_raw = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    return {k: v for k, v in sd_raw.items() if "train_aux_" not in k and not k.startswith(("rope_cos", "rope_sin"))}


def _apply_true_mgvz_roundtrip_to_sd(
    model: MeguvizOmniV500Model,
    src_sd_cpu: Mapping[str, torch.Tensor],
    codec_overrides: Optional[Mapping[str, str]] = None,
    *,
    scope_blocks: Optional[Set[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], str, Dict[str, Any]]:
    """Run exact in-memory `pack_mgvz12a_v21 -> unpack_mgvz12a_v21` roundtrip (`L13` / zero-drift OOF)."""
    c_ov = dict(codec_overrides) if codec_overrides is not None else _unwrap_plan_codec_overrides(model)
    deploy_sd = {
        k: v.detach().cpu().float()
        for k, v in src_sd_cpu.items()
        if "train_aux_" not in k and not k.startswith(("rope_cos", "rope_sin"))
    }
    mgvz_meta = pack_mgvz12a_v21(deploy_sd, out_path=None, codec_overrides=c_ov, align_log2=8, canon_ver=5)
    blob = mgvz_meta["blob"]
    assert isinstance(blob, (bytes, bytearray)), "pack_mgvz12a_v21(out_path=None) must return bytes blob"
    mgvz_sha = _sha256_bytes(bytes(blob))
    _hdr, unpacked = unpack_mgvz12a_v21(blob, return_torch=True)
    out_sd: Dict[str, torch.Tensor] = {}
    for k, orig in src_sd_cpu.items():
        if k in unpacked and (scope_blocks is None or infer_block_id(k) in scope_blocks):
            out_sd[k] = unpacked[k].to(dtype=orig.dtype).clone()
        else:
            out_sd[k] = orig.detach().cpu().clone()
    return out_sd, mgvz_sha, mgvz_meta


def _estimate_plan_budget_v500(model: nn.Module, codec_overrides: Mapping[str, str]) -> Dict[str, Any]:
    """Compute real Plan A+ rev byte budget directly from `deploy_sd` and `codec_overrides`."""
    deploy_sd = _build_deploy_sd_for_mgvz(model)
    dw_weight_names: Set[str] = set()
    for mname, mod in model.named_modules():
        if int(getattr(mod, "groups", 1)) > 1 and hasattr(mod, "weight"):
            dw_weight_names.add(f"{mname}.weight" if mname else "weight")
    w8_p, w8c_p, w8c_rows, fp16_p, f32_p = 0, 0, 0, 0, 0
    for k, t in deploy_sd.items():
        n = int(t.numel())
        if n <= 0:
            continue
        c = str(codec_overrides.get(k, "")).lower()
        if k in dw_weight_names:
            c = "fp16"
        if c == "f32_exact":
            f32_p += n
        elif c in ("fp16", "fp16_bp2"):
            fp16_p += n
        elif c in ("w8_cout", "w8_cout_sc_bp2"):
            w8c_p += n
            w8c_rows += int(t.shape[0]) if t.ndim >= 1 else 1
        elif c in ("w8", "w8_sc_bp2"):
            w8_p += n
        else:
            if ".lora_" in k or t.ndim < 2 or n < 4096:
                fp16_p += n
            elif t.ndim == 2 and (t.shape[1] % 64 == 0):
                w8_p += n
            else:
                w8c_p += n
                w8c_rows += int(t.shape[0])
    return estimate_v500_bootable_budget(
        w8_params=w8_p,
        w8_cout_params=w8c_p,
        w8_cout_rows=w8c_rows,
        fp16_params=fp16_p,
        f32_params=f32_p,
        non_mgvz_mib=NON_MGVZ_OVERHEAD_MIB,
    )


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _state_dict_prefix_sha256(
    model: nn.Module,
    prefixes: Tuple[str, ...],
    *,
    exclude_substrings: Tuple[str, ...] = (),
) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if not k.startswith(prefixes):
            continue
        if exclude_substrings and any(sub in k for sub in exclude_substrings):
            continue
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(str(t.dtype).encode("ascii"))
        if t.numel() > 0:
            if t.dtype == torch.bfloat16:
                h.update(t.view(torch.uint16).numpy().tobytes())
            else:
                h.update(t.numpy().tobytes())
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


@contextmanager
def _tf32_disabled_scope() -> Iterator[None]:
    prev_env = os.environ.get("NVIDIA_TF32_OVERRIDE")
    prev_mm = bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False
    prev_cd = bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        if prev_env is None:
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = prev_env
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cd


def run_sm120_bias316_bf16_canary(device: torch.device, *, strict: bool = True) -> Dict[str, Any]:
    """Run the `#7165099` `bias=316.0, 4608x3584, M=32` BF16 `F.linear` canary on `sm_120`."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"ran": False, "reason": "cpu", "passed": True}
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major != 12:
        return {"ran": False, "sm": f"sm_{major}{minor}", "passed": True}
    gen = torch.Generator(device=device).manual_seed(7165099)
    with torch.no_grad():
        x_f32 = torch.randn((32, 3584), generator=gen, device=device, dtype=torch.float32)
        w_f32 = torch.randn((4608, 3584), generator=gen, device=device, dtype=torch.float32)
        b_f32 = torch.full((4608,), 316.0, device=device, dtype=torch.float32)
        y_ref = F.linear(x_f32, w_f32, b_f32) - b_f32
        y_bf = F.linear(x_f32.to(torch.bfloat16), w_f32.to(torch.bfloat16), b_f32.to(torch.bfloat16)).float() - b_f32
        dr = (y_ref - y_ref.mean()).reshape(-1)
        db = (y_bf - y_bf.mean()).reshape(-1)
        denom = (dr.norm() * db.norm()).clamp_min(1e-12)
        corr = float((torch.dot(dr, db) / denom).item())
        finite = bool(torch.isfinite(y_bf).all().item())
    passed = finite and (corr >= 0.80)
    rec = {
        "ran": True,
        "sm": f"sm_{major}{minor}",
        "corr": round(corr, 6),
        "finite": finite,
        "prefer_cuda12": os.environ.get("TENSORLEAP_PREFER_CUDA12", ""),
        "passed": passed,
    }
    if strict and not passed:
        raise RuntimeError(
            f"sm_120 bias=316.0 BF16 canary FAILED: corr={corr:.5f}, finite={finite}. "
            "Set TENSORLEAP_PREFER_CUDA12=1 and verify CUDA 12.8u1+ runtime."
        )
    return rec


def query_hw_config(
    device: torch.device,
    stage: str,
    cfg: V500OmniConfig,
    *,
    has_lora: bool = False,
    is_qat: bool = False,
    base_frozen: bool = False,
    allow_fp8_plateau: bool = False,
    dataset_bytes: int = 0,
) -> Dict[str, Any]:
    """Query `tensorleap_backbone.auto_configure_backbone_for_gpu` reading `hw['micro_bs']`."""
    seq_len = 512 if stage in ("stage0-pretrain", "m1-text") else 192
    param_count = OPT2_TARGET_PARAMS if cfg.dim >= 384 else 500_000
    hw = _tl.auto_configure_backbone_for_gpu(
        device if device.type == "cuda" else None,
        stage=stage,
        param_count=param_count,
        seq_len=seq_len,
        hidden_dim=cfg.dim,
        n_layers=cfg.text_n_layers,
        n_heads=cfg.text_n_heads,
        n_kv_heads=cfg.text_n_kv_heads,
        ffn_dim=cfg.text_ffn_dim,
        has_lora=has_lora,
        is_qat=is_qat,
        base_frozen=base_frozen,
        allow_fp8_plateau=allow_fp8_plateau,
        dataset_bytes=dataset_bytes,
    )
    out = dict(hw)
    if "micro_bs" not in out:
        out["micro_bs"] = int(out.get("micro_batch_size", 32))
    out["micro_bs"] = max(1, int(out["micro_bs"]))
    if stage == "m1-text" and device.type == "cuda" and torch.cuda.is_available():
        try:
            tot_gib = float(torch.cuda.get_device_properties(device).total_memory) / float(1024 ** 3)
            if tot_gib >= 75.0:
                # Native eff_bs=256 (micro_bs=256, grad_accum=1) on A100-80G / Pro 6000 96G for maximum throughput!
                out["micro_bs"] = 256
                out["grad_accum"] = 1
            elif tot_gib >= 38.0:
                # VRAM-safe eff_bs=256 (micro_bs=128, grad_accum=2) on A100-40G!
                out["micro_bs"] = 128
                out["grad_accum"] = max(2, int(out.get("grad_accum", 1)))
        except Exception:
            pass
    out["grad_accum"] = max(1, int(out.get("grad_accum", 1)))
    return out


# ---------------------------------------------------------------------------
# 2. WSD Schedule, Zero-Alloc Snapshots, Engram Row-0 & Decay-Aware Optimizer
# ---------------------------------------------------------------------------

class WsdLrScheduleV500:
    """Uses native `tensorleap_py.WsdSchedule`/`PyWsdSchedule` with exact Python fallback."""

    def __init__(
        self,
        peak_lr: float,
        min_lr: float,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        decay_kind: str = "linear",
    ):
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = max(0, int(warmup_steps))
        self.stable_steps = max(0, int(stable_steps))
        self.decay_steps = max(0, int(decay_steps))
        self.decay_kind = str(decay_kind).lower()
        self.total_steps = max(1, self.warmup_steps + self.stable_steps + self.decay_steps)
        self._native = None
        tl_mod = getattr(_tl, "_tensorleap_py", None)
        sched_cls = getattr(tl_mod, "WsdSchedule", getattr(tl_mod, "PyWsdSchedule", None)) if tl_mod is not None else None
        if sched_cls is not None:
            try:
                self._native = sched_cls(
                    self.peak_lr, self.min_lr, self.warmup_steps,
                    self.stable_steps, self.decay_steps, self.decay_kind,
                )
            except Exception:
                self._native = None

    def phase_at(self, step_1based: int) -> str:
        s = max(1, int(step_1based))
        if s <= self.warmup_steps:
            return "warmup"
        if s <= self.warmup_steps + self.stable_steps:
            return "stable"
        return "decay"

    def lr_at(self, step_1based: int) -> float:
        s = max(1, int(step_1based))
        if self._native is not None and hasattr(self._native, "lr_at"):
            try:
                return float(self._native.lr_at(s))
            except Exception:
                pass
        if self.warmup_steps > 0 and s <= self.warmup_steps:
            return self.peak_lr * (float(s) / float(self.warmup_steps))
        if s <= self.warmup_steps + self.stable_steps:
            return self.peak_lr
        if self.decay_steps <= 0:
            return self.min_lr
        p = min(1.0, max(0.0, float(s - self.warmup_steps - self.stable_steps) / float(self.decay_steps)))
        if self.decay_kind == "cosine":
            w = 0.5 * (1.0 + math.cos(math.pi * p))
        elif self.decay_kind == "sqrt":
            w = 1.0 - math.sqrt(p)
        else:
            w = 1.0 - p
        return self.min_lr + (self.peak_lr - self.min_lr) * w


class PreallocatedSnapshotPoolV500:
    """Zero-allocation state-dict snapshot ring for same-basin Soup (`L11`)."""

    def __init__(self, model: nn.Module, max_slots: int = 4, *, pin_on_cpu: bool = False):
        self.max_slots = max(1, int(max_slots))
        self.pin_on_cpu = bool(pin_on_cpu)
        self._slots: List[Dict[str, torch.Tensor]] = []
        self._meta: List[Dict[str, Any]] = []
        sd = model.state_dict()
        for _ in range(self.max_slots):
            slot: Dict[str, torch.Tensor] = {}
            for k, v in sd.items():
                if self.pin_on_cpu and v.is_cuda:
                    slot[k] = torch.empty(v.shape, dtype=v.dtype, device="cpu").pin_memory()
                else:
                    slot[k] = torch.empty_like(v)
            self._slots.append(slot)
            self._meta.append({"valid": False, "tag": "", "step": 0, "score": float("-inf")})

    @torch.no_grad()
    def save_into(self, slot_idx: int, model: nn.Module, *, tag: str = "", step: int = 0, score: float = 0.0) -> None:
        idx = int(slot_idx) % self.max_slots
        slot = self._slots[idx]
        for k, v in model.state_dict().items():
            slot[k].copy_(v, non_blocking=False)
        self._meta[idx] = {"valid": True, "tag": tag, "step": int(step), "score": float(score)}

    @torch.no_grad()
    def restore_from(self, slot_idx: int, model: nn.Module) -> None:
        idx = int(slot_idx) % self.max_slots
        if not self._meta[idx]["valid"]:
            raise ValueError(f"Snapshot slot {idx} is empty")
        slot = self._slots[idx]
        sd = model.state_dict()
        for k, dst in sd.items():
            dst.copy_(slot[k], non_blocking=False)
        _invalidate_model_caches(model)

    @torch.no_grad()
    def apply_soup(
        self,
        model: nn.Module,
        weighted_slots: Sequence[Tuple[int, float]],
        *,
        only_trainable: bool = False,
    ) -> Dict[str, Any]:
        pairs = [(int(i) % self.max_slots, float(w)) for i, w in weighted_slots if self._meta[int(i) % self.max_slots]["valid"] and float(w) > 0.0]
        if not pairs:
            raise ValueError("No valid snapshots for Soup")
        w_sum = sum(w for _, w in pairs)
        norm_pairs = [(i, w / w_sum) for i, w in pairs]
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad} if only_trainable else None
        param_names = {n for n, _ in model.named_parameters()}
        sd = model.state_dict()
        n_merged = 0
        for k, dst in sd.items():
            if trainable_names is not None:
                if k not in trainable_names:
                    continue
            elif k not in param_names:
                # Never round-trip frozen buffers (zca_*, rope_*, group_map) through weighted float sums!
                continue
            if dst.is_floating_point():
                acc = torch.zeros(dst.shape, dtype=torch.float32, device=dst.device)
                for si, wi in norm_pairs:
                    acc.add_(self._slots[si][k].to(device=dst.device, dtype=torch.float32), alpha=wi)
                dst.copy_(acc.to(dtype=dst.dtype))
                n_merged += 1
            else:
                dst.copy_(self._slots[norm_pairs[0][0]][k].to(device=dst.device))
                n_merged += 1
        _invalidate_model_caches(model)
        return {"slots": norm_pairs, "n_merged": n_merged}

    def valid_indices(self) -> List[int]:
        return [i for i, m in enumerate(self._meta) if m["valid"]]


def _invalidate_model_caches(model: nn.Module) -> None:
    inv_fn = getattr(_tl, "invalidate_scoped_eval_cache", None)
    if callable(inv_fn):
        inv_fn(model)
    for attr in ("invalidate_eval_caches", "invalidate_caches"):
        fn = getattr(model, attr, None)
        if callable(fn):
            fn()


def zero_engram_row0_and_grads(model: nn.Module) -> int:
    """Enforce `engram.emb_*.data[0] === +0.0f` AND `r0.emb_eg*.data[0] === +0.0f` and zero `grad[0]` pre-clip."""
    n_touched = 0
    for name, p in model.named_parameters():
        low = name.lower()
        if (("engram" in low and "emb" in low) or ("emb_eg" in low)) and p.ndim == 2:
            with torch.no_grad():
                p.data[0].zero_()
            if p.grad is not None:
                p.grad.data[0].zero_()
            n_touched += 1
    return n_touched


def freeze_prefixes(model: nn.Module, freeze: Sequence[str], unfreeze: Optional[Sequence[str]] = None) -> None:
    fr = tuple(freeze)
    un = tuple(unfreeze) if unfreeze is not None else ()
    for name, p in model.named_parameters():
        if un and name.startswith(un):
            p.requires_grad_(True)
        elif fr and name.startswith(fr):
            p.requires_grad_(False)
        elif un:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)


def build_decay_aware_optimizer_v500(
    model: nn.Module,
    *,
    peak_lr: float,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    lr_multipliers: Optional[Sequence[Tuple[str, float]]] = None,
    group_tag_rules: Optional[Sequence[Tuple[str, str]]] = None,
    wd_overrides: Optional[Sequence[Tuple[str, float]]] = None,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Build AdamW mirroring `collect_v500_dw_param_ids(exclude_canon=True)` with optional prefix `wd_overrides`."""
    dw_ids = collect_v500_dw_param_ids(model, exclude_canon=True)
    mult_rules = list(lr_multipliers or ())
    tag_rules = list(group_tag_rules or ())
    wd_rules = list(wd_overrides or ())
    grouped: Dict[Tuple[float, float, str], List[nn.Parameter]] = {}
    n_decay = 0
    n_nodecay = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_dec = is_v500_decay_matrix_weight(name, p, dw_ids)
        wd = float(weight_decay) if is_dec else 0.0
        for pref, wd_val in wd_rules:
            if name.startswith(pref):
                wd = float(wd_val)
                break
        lr_m = 1.0
        for pref, mult in mult_rules:
            if name.startswith(pref):
                lr_m = float(mult)
                break
        g_tag = "default"
        for pref, t_lbl in tag_rules:
            if name.startswith(pref):
                g_tag = str(t_lbl)
                break
        key = (round(peak_lr * lr_m, 12), wd, g_tag)
        grouped.setdefault(key, []).append(p)
        if wd > 0.0:
            n_decay += p.numel()
        else:
            n_nodecay += p.numel()
    param_groups = [
        {"params": ps, "lr": lr_val, "base_lr": lr_val, "weight_decay": wd_val, "group_tag": g_tag}
        for (lr_val, wd_val, g_tag), ps in grouped.items()
    ]
    if not param_groups:
        raise ValueError("Optimizer received zero trainable parameters")
    use_fused = bool(torch.cuda.is_available() and any(p.is_cuda for g in param_groups for p in g["params"]))
    try:
        opt = torch.optim.AdamW(param_groups, lr=peak_lr, betas=betas, eps=eps, fused=use_fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(param_groups, lr=peak_lr, betas=betas, eps=eps)
    return opt, {"n_decay_params": n_decay, "n_nodecay_params": n_nodecay, "n_dw_no_decay": len(dw_ids), "n_groups": len(param_groups)}


def _set_optimizer_lr_ratio(
    opt: torch.optim.Optimizer,
    ratio: float,
    tag_ratios: Optional[Mapping[str, float]] = None,
) -> None:
    r = max(0.0, float(ratio))
    for g in opt.param_groups:
        base = float(g.get("base_lr", g["lr"]))
        t_mult = float(tag_ratios.get(str(g.get("group_tag", "default")), 1.0)) if tag_ratios else 1.0
        g["lr"] = base * r * max(0.0, t_mult)


def _try_build_qat_row_spans(
    model: nn.Module,
    codec_map: Mapping[str, str],
    *,
    trainable_only: bool = False,
) -> Optional[List[Tuple[int, int, int, int, int, int, int]]]:
    """Build packed `build_v500_qat_row_spans(..., forbid_sub8=True)` 7-tuples (ZERO silent swallow).

    Matches `tensorleap_backbone.build_v500_qat_row_spans` exact entry contract:
    `(param_name, tuple(param.shape), base_elem_offset, quant_mode)`.
    Modes: `0=FP32/FP16 no-quant`, `1=W8_gs64`, `5=W8PerRow` (sub-8 `2/3/4` forbidden).
    """
    builder = getattr(_tl, "build_v500_qat_row_spans", None)
    if not callable(builder):
        return None
    specs: List[Tuple[str, Tuple[int, ...], int, int]] = []
    offset = 0
    for name, p in model.named_parameters():
        if trainable_only and (not p.requires_grad):
            continue
        shp = tuple(int(d) for d in p.shape)
        numel = int(p.numel())
        if numel <= 0:
            continue
        if (len(shp) < 2) or (".lora_" in name):
            mode = 0
        else:
            cols = 1
            for d in shp[1:]:
                cols *= d
            c = codec_map.get(name, "w8" if (len(shp) == 2 and cols % 64 == 0) else "w8_cout")
            if c in ("fp16", "fp16_bp2", "f32_exact"):
                mode = 0
            elif c in ("w8_cout", "w8_cout_sc_bp2") or (cols % 64 != 0) or (len(shp) > 2):
                mode = 5
            else:
                mode = 1
        specs.append((name, shp, offset, mode))
        offset += numel
    if not specs:
        return None
    return builder(specs, forbid_sub8=True)


def build_fused_optim_params_v500(
    *,
    lr: float,
    step: int,
    max_grad_norm: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    ema_decay: float = 0.999,
    use_ema: bool = False,
    skip_update: bool = False,
    grad_scale: float = 1.0,
) -> Dict[str, Any]:
    """Build & validate the exact 12-key `adamw_fused_step_qat_w8row` parameter dict."""
    s = max(1, int(step))
    raw = {
        "lr": float(lr),
        "beta1": float(beta1),
        "beta2": float(beta2),
        "eps": float(eps),
        "weight_decay": float(weight_decay),
        "inv_bias_corr1": 1.0 / (1.0 - (float(beta1) ** s)),
        "inv_bias_corr2": 1.0 / (1.0 - (float(beta2) ** s)),
        "max_grad_norm": float(max_grad_norm),
        "ema_decay": float(ema_decay),
        "use_ema": bool(use_ema),
        "skip_update": bool(skip_update),
        "grad_scale": float(grad_scale),
    }
    validator = getattr(_tl, "validate_optim_params_dict", None)
    return validator(raw) if callable(validator) else raw


def _optimizer_step_with_guards(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    *,
    max_grad_norm: float = 1.0,
    scaler: Optional[torch.amp.GradScaler] = None,
    qat_spans: Optional[List[Any]] = None,
    fused_state: Optional[Mapping[str, Any]] = None,
) -> float:
    """Zero Engram row-0 grad, clip, and step (explicit native fused slab OR PyTorch AdamW)."""
    if scaler is not None:
        scaler.unscale_(opt)
    zero_engram_row0_and_grads(model)
    fused_fn = getattr(_tl, "fused_adamw_w8_per_row_step", None)
    if fused_state is not None and scaler is None:
        if not callable(fused_fn):
            raise RuntimeError("fused_state supplied but tensorleap_backbone.fused_adamw_w8_per_row_step is unavailable.")
        spans_use = fused_state.get("spans_host", qat_spans)
        if not spans_use:
            raise ValueError("fused_state requires non-empty spans_host (build via _try_build_qat_row_spans).")
        step_next = int(fused_state.get("step", 0)) + 1
        op_dict = build_fused_optim_params_v500(
            lr=float(opt.param_groups[0]["lr"]),
            step=step_next,
            max_grad_norm=float(max_grad_norm),
            beta1=float(fused_state.get("beta1", 0.9)),
            beta2=float(fused_state.get("beta2", 0.95)),
            eps=float(fused_state.get("eps", 1e-8)),
            weight_decay=float(fused_state.get("weight_decay", opt.param_groups[0].get("weight_decay", 0.01))),
            ema_decay=float(fused_state.get("ema_decay", 0.999)),
            use_ema=bool(fused_state.get("use_ema", False)),
            skip_update=bool(fused_state.get("skip_update", False)),
            grad_scale=float(fused_state.get("grad_scale", 1.0)),
        )
        out_gn, _ec = fused_fn(
            fused_state["bridge"],
            fused_state["master_fp32"],
            fused_state["grad_fp32"],
            fused_state["m_fp32"],
            fused_state["v_fp32"],
            fused_state["work_weights"],
            spans_use,
            op_dict,
            n_decay=int(fused_state["n_decay"]),
            total_params=int(fused_state.get("total_params", fused_state["master_fp32"].numel())),
            work_dtype=str(fused_state.get("work_dtype", "bf16")),
            forbid_sub8=True,
            ema_fp32=fused_state.get("ema_fp32"),
            spans_dev=fused_state.get("spans_dev"),
            norm_sq=fused_state.get("norm_sq"),
            out_grad_norm=fused_state.get("out_grad_norm"),
            err_flag=fused_state.get("err_flag"),
            model=model,
        )
        if isinstance(fused_state, dict):
            fused_state["step"] = step_next
        zero_engram_row0_and_grads(model)
        _invalidate_model_caches(model)
        return float(out_gn[0].item()) if (out_gn is not None and out_gn.numel() >= 1) else 0.0

    all_opt_params = [
        p for g in opt.param_groups for p in g.get("params", ())
        if isinstance(p, torch.Tensor) and p.requires_grad and p.grad is not None
    ]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        all_opt_params,
        max_norm=float(max_grad_norm),
    ).item()) if all_opt_params else 0.0
    if not math.isfinite(grad_norm):
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        return grad_norm
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    zero_engram_row0_and_grads(model)
    _invalidate_model_caches(model)
    return grad_norm


# ---------------------------------------------------------------------------
# 3. Alternating Two-Slot Atomic Checkpointing (`L24` + Deterministic WSD Resume)
# ---------------------------------------------------------------------------

class AsyncTwoSlotCheckpointerV500:
    """Depth-1 background daemon checkpointer alternating `ckpt_slot_{0,1}.pt`."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._slot_idx = 0
        self._worker: Optional[threading.Thread] = None
        self._last_err: Optional[BaseException] = None

    def save_async(
        self,
        model: nn.Module,
        opt: Optional[torch.optim.Optimizer],
        meta: Mapping[str, Any],
        *,
        sync: bool = False,
    ) -> Path:
        self.join()
        slot = self._slot_idx
        self._slot_idx = 1 - self._slot_idx
        target = self.ckpt_dir / f"ckpt_slot_{slot}.pt"
        cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_sd = copy.deepcopy(opt.state_dict()) if opt is not None else None
        payload = {
            "schema": "MEGUVIZ_WSD_CKPT_V5",
            "model_state": cpu_sd,
            "optimizer_state": opt_sd,
            "meta": dict(meta),
        }

        def _write() -> None:
            try:
                tmp = target.with_suffix(f".{os.getpid()}.tmp")
                with open(tmp, "wb") as f:
                    torch.save(payload, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(tmp), str(target))
                digest = _sha256_file(target)
                _write_json_atomic(
                    self.ckpt_dir / "latest_slot.json",
                    {
                        "slot": slot,
                        "file": target.name,
                        "sha256": digest,
                        "step": int(meta.get("step", 0)),
                        "branch_id": str(meta.get("branch_id", "main")),
                        "spine_sha256": str(meta.get("spine_sha256", "")),
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
            except BaseException as exc:
                self._last_err = exc

        if sync:
            _write()
            if self._last_err is not None:
                err = self._last_err
                self._last_err = None
                raise err
        else:
            t = threading.Thread(target=_write, daemon=True, name=f"ckpt_slot_{slot}")
            self._worker = t
            t.start()
        return target

    def join(self) -> None:
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        if self._last_err is not None:
            err = self._last_err
            self._last_err = None
            raise err

    def load_latest(self, model: nn.Module, opt: Optional[torch.optim.Optimizer] = None) -> Optional[Dict[str, Any]]:
        ptr = self.ckpt_dir / "latest_slot.json"
        candidates: List[Tuple[Path, Optional[str]]] = []
        if ptr.is_file():
            try:
                info = json.loads(ptr.read_text(encoding="utf-8"))
                slot = int(info.get("slot", 0))
                candidates.append((self.ckpt_dir / f"ckpt_slot_{slot}.pt", str(info.get("sha256", ""))))
                candidates.append((self.ckpt_dir / f"ckpt_slot_{1 - slot}.pt", None))
            except Exception:
                pass
        if not candidates:
            candidates = [(self.ckpt_dir / "ckpt_slot_0.pt", None), (self.ckpt_dir / "ckpt_slot_1.pt", None)]
        for p, expected_sha in candidates:
            if not p.is_file():
                continue
            if expected_sha and _sha256_file(p) != expected_sha:
                continue
            try:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
            except Exception:
                continue
            if not isinstance(ckpt, dict) or "model_state" not in ckpt:
                continue
            model.load_state_dict(ckpt["model_state"], strict=True)
            _invalidate_model_caches(model)
            if opt is not None and ckpt.get("optimizer_state") is not None:
                opt.load_state_dict(ckpt["optimizer_state"])
            return dict(ckpt.get("meta") or {})
        return None


def _atomic_sync_file_to_drive(src: Path, drive_dir: Optional[Path]) -> bool:
    """Best-effort atomic mirror of a checkpoint/artifact to Google Drive (never aborts training)."""
    if drive_dir is None or (not src.is_file()):
        return False
    try:
        if not drive_dir.parent.is_dir():
            return False
        drive_dir.mkdir(parents=True, exist_ok=True)
        tmp = drive_dir / f"{src.name}.tmp.{os.getpid()}"
        shutil.copy2(str(src), str(tmp))
        os.replace(str(tmp), str(drive_dir / src.name))
        return True
    except Exception as exc:
        print(f"[drive-sync] WARNING: failed to mirror {src.name} -> {drive_dir}: {exc}", flush=True)
        return False


def _save_fp16_master(model: nn.Module, path: Path, meta: Mapping[str, Any]) -> str:
    """Persist clean post-Stage3b FP16 master weights (`L11`) with SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sd_fp16 = {
        k: (v.detach().cpu().half() if (v.is_floating_point() and v.dtype != torch.float32) else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"schema": "MEGUVIZ_V500_FP16_MASTER", "state_dict": sd_fp16, "meta": dict(meta)}, str(tmp))
    os.replace(str(tmp), str(path))
    env_drive = os.environ.get("MEGUVIZ_DRIVE_SYNC_DIR", "").strip()
    if env_drive:
        _atomic_sync_file_to_drive(path, Path(env_drive))
    return _sha256_file(path)


# ---------------------------------------------------------------------------
# 4. Zero-Sync Pre-AGC GPU Audio Aug -> Fused Causal AGC -> Causal Mel + SpecAug
# ---------------------------------------------------------------------------

def _build_slaney_mel_fb(sample_rate: int = 16000, n_fft: int = 400, n_mels: int = 80) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    f_lo = 2595.0 * np.log10(1.0 + 20.0 / 700.0)
    f_hi = 2595.0 * np.log10(1.0 + 7600.0 / 700.0)
    hz_pts = 700.0 * (10.0 ** (np.linspace(f_lo, f_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - fl) / max(1e-6, fc - fl)
        dn = (fr - freqs) / max(1e-6, fr - fc)
        fb[:, m] = np.maximum(0.0, np.minimum(up, dn)).astype(np.float32)
    return torch.from_numpy(fb)


def pre_agc_waveform_aug_gpu_v500(
    wav: torch.Tensor,
    *,
    stage: str = "m3a-omni",
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync mutually-exclusive categorical pre-AGC aug (`p_clean === 0.55`, sum `1.00`)."""
    B, N = wav.shape
    dev = wav.device
    u = torch.rand((B,), generator=generator, device=dev, dtype=torch.float32)
    is_clean = u < 0.55
    is_m2a = stage == "m2a-audio"
    hi_bgm = 0.73 if is_m2a else 0.69
    m_bgm_norm = (u >= 0.55) & (u < hi_bgm)
    m_bgm_hvy = (u >= hi_bgm) & (u < hi_bgm + 0.06)
    m_whisper = (u >= hi_bgm + 0.06) & (u < hi_bgm + 0.11)
    m_codec = (u >= hi_bgm + 0.11) & (u < hi_bgm + 0.17)
    m_tts = (u >= hi_bgm + 0.17) & (u < hi_bgm + 0.22)
    m_tail = u >= hi_bgm + 0.22

    noise = torch.randn((B, N), generator=generator, device=dev, dtype=torch.float32)
    t_idx = torch.linspace(0.0, 1.0, N, device=dev, dtype=torch.float32).unsqueeze(0)
    tone = torch.sin(2.0 * math.pi * (180.0 + 90.0 * torch.rand((B, 1), generator=generator, device=dev)) * t_idx)
    x = wav.float()
    sig_rms = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)

    # 1. Normal BGM (SNR 8..25 dB)
    snr_n = 8.0 + 17.0 * torch.rand((B, 1), generator=generator, device=dev)
    g_n = sig_rms / (10.0 ** (snr_n / 20.0))
    x_bgm_n = x + g_n * (0.7 * tone + 0.3 * noise)

    # 2. Heavy jingle/BGM (SNR 0..8 dB)
    snr_h = 8.0 * torch.rand((B, 1), generator=generator, device=dev)
    g_h = sig_rms / (10.0 ** (snr_h / 20.0))
    x_bgm_h = x + g_h * (0.8 * tone + 0.2 * noise)

    # 3. Whisper/ASMR (-24..-38 dBFS + gentle HP diff + breath noise)
    att = 10.0 ** ((-24.0 - 14.0 * torch.rand((B, 1), generator=generator, device=dev)) / 20.0)
    dx = F.pad(x[:, 1:] - 0.85 * x[:, :-1], (1, 0))
    x_whisp = dx * (att / sig_rms) + (0.002 * noise)

    # 4. Clip / EQ / codec tilt
    x_clip = torch.tanh(x * 3.0) * 0.55

    # 5. AI-TTS vocoder spectral tilt surrogate (high-shelf blend)
    x_tts = 0.82 * x + 0.18 * dx

    # 6. Tail (M2a: pitch-proxy jitter preserving length; M3a: mild harmonic shift)
    x_tail = 0.90 * x + 0.10 * torch.roll(x, shifts=2, dims=-1)

    out = x
    out = torch.where(m_bgm_norm.unsqueeze(-1), x_bgm_n, out)
    out = torch.where(m_bgm_hvy.unsqueeze(-1), x_bgm_h, out)
    out = torch.where(m_whisper.unsqueeze(-1), x_whisp, out)
    out = torch.where(m_codec.unsqueeze(-1), x_clip, out)
    out = torch.where(m_tts.unsqueeze(-1), x_tts, out)
    out = torch.where(m_tail.unsqueeze(-1), x_tail, out)
    out = out.clamp(-1.0, 1.0)
    out = torch.where(is_clean.unsqueeze(-1), x, out)
    return out + 0.0, is_clean


@torch.jit.script
def _causal_agc_gain_scan_jit(
    blk_p: torch.Tensor,
    target_p: float,
    gate_p: float,
    a_r_slow: float,
    a_g_slow: float,
    a_fast: float,
    g_min: float,
    g_max: float,
    route_changed: bool,
) -> torch.Tensor:
    B = blk_p.size(0)
    n_blk = blk_p.size(1)
    ema_p = torch.zeros((B,), device=blk_p.device, dtype=torch.float64)
    g_cur = torch.ones((B,), device=blk_p.device, dtype=torch.float64)
    settled = torch.zeros((B,), device=blk_p.device, dtype=torch.bool)
    gains = torch.empty((B, n_blk), device=blk_p.device, dtype=torch.float32)
    for i in range(n_blk):
        p_i = blk_p[:, i]
        act = p_i >= gate_p
        first_act = act & (~settled)
        cont_act = act & settled
        use_fast = route_changed and (i < 2)
        ar = a_fast if use_fast else a_r_slow
        ag = a_fast if use_fast else a_g_slow
        ema_p = torch.where(first_act, p_i, torch.where(cont_act, ar * ema_p + (1.0 - ar) * p_i, ema_p))
        g_tgt = torch.sqrt(target_p / ema_p.clamp_min(1e-12)).clamp(g_min, g_max)
        g_cur = torch.where(first_act, g_tgt, torch.where(cont_act, ag * g_cur + (1.0 - ag) * g_tgt, g_cur))
        settled = settled | act
        gains[:, i] = g_cur.to(torch.float32)
    return gains


def causal_agc_batch_torch_v500(
    wav: torch.Tensor,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    target_rms: float = 0.125,
    block_sec: float = 0.5,
    tau_rms_sec: float = 8.0,
    tau_gain_sec: float = 2.0,
    tau_fast_sec: float = 0.5,
    route_changed: bool = True,
    gate_dbfs: float = -45.0,
    min_gain_db: float = -18.0,
    max_gain_db: float = 12.0,
) -> torch.Tensor:
    """Strictly causal soft-knee AGC matching CPU `apply_causal_agc_v500` (< 1e-5 parity)."""
    squeeze_1d = wav.ndim == 1
    x = wav.float().unsqueeze(0) if squeeze_1d else wav.float()
    B, N = x.shape
    if N == 0:
        return x.squeeze(0) if squeeze_1d else x
    ax = x.abs()
    x0 = torch.where(ax <= 0.90, x, torch.sign(x) * (0.90 + 0.10 * torch.tanh((ax - 0.90) / 0.10)))
    hop = max(1, int(round(block_sec * sample_rate)))
    n_blk = (N + hop - 1) // hop
    pad_n = n_blk * hop - N
    xp = F.pad(x0, (0, pad_n)) if pad_n > 0 else x0
    blocks = xp.view(B, n_blk, hop)
    lens = torch.full((1, n_blk), float(hop), device=x.device, dtype=torch.float64)
    if pad_n > 0:
        lens[0, -1] = float(hop - pad_n)
    blk_p = blocks.square().sum(dim=-1, dtype=torch.float64) / lens

    target_p = float(target_rms * target_rms)
    gate_p = float(10.0 ** (gate_dbfs / 10.0))
    a_r_slow = float(math.exp(-block_sec / max(1e-3, tau_rms_sec)))
    a_g_slow = float(math.exp(-block_sec / max(1e-3, tau_gain_sec)))
    a_fast = float(math.exp(-block_sec / max(1e-3, tau_fast_sec)))
    g_min = float(10.0 ** (min_gain_db / 20.0))
    g_max = float(10.0 ** (max_gain_db / 20.0))

    gains = _causal_agc_gain_scan_jit(
        blk_p, target_p, gate_p, a_r_slow, a_g_slow, a_fast, g_min, g_max, bool(route_changed),
    )
    y = (blocks * gains.unsqueeze(-1)).reshape(B, n_blk * hop)[:, :N]
    out = y.clamp(-1.0, 1.0) + 0.0
    return out.squeeze(0) if squeeze_1d else out


class GpuLogMelSpecAugExtractorV500(nn.Module):
    """Causal `center=False` 80-bin Log-Mel (100Hz) + zero-sync vectorized SpecAugment."""

    def __init__(self, sample_rate: int = AUDIO_SAMPLE_RATE, n_fft: int = 400, hop: int = 160, n_mels: int = 80):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.n_mels = int(n_mels)
        self.register_buffer("window", torch.hann_window(n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("mel_fb", _build_slaney_mel_fb(sample_rate, n_fft, n_mels), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        wav: torch.Tensor,
        *,
        apply_specaug: bool = False,
        clean_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        x = F.pad(wav.float(), (self.n_fft - self.hop, 0))
        spec = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft,
            window=self.window, center=False, return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()  # [B, F, T]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb)  # [B, T, n_mels]
        log_mel = (torch.log(mel.clamp_min(1e-7)) + 5.5) / 3.0
        if apply_specaug and log_mel.shape[1] >= 16:
            B, T, Fdim = log_mel.shape
            dev = log_mel.device
            f_idx = torch.arange(Fdim, device=dev).view(1, 1, Fdim)
            t_idx = torch.arange(T, device=dev).view(1, T, 1)
            f0 = torch.randint(0, max(1, Fdim - 10), (B, 1, 1), generator=generator, device=dev)
            wf = torch.randint(2, 11, (B, 1, 1), generator=generator, device=dev)
            t0 = torch.randint(0, max(1, T - 12), (B, 1, 1), generator=generator, device=dev)
            wt = torch.randint(2, 13, (B, 1, 1), generator=generator, device=dev)
            drop_f = (f_idx >= f0) & (f_idx < f0 + wf)
            drop_t = (t_idx >= t0) & (t_idx < t0 + wt)
            drop = drop_f | drop_t
            if clean_mask is not None:
                drop = drop & (~clean_mask.view(B, 1, 1))
            log_mel = torch.where(drop, torch.zeros_like(log_mel), log_mel)
        return log_mel


# ---------------------------------------------------------------------------
# 4b. Native 8-Teacher `sha16` Bridge Loader (4x v300 9B-35B + 4x v320), Procrustes emb128 & CSR Speedups
# ---------------------------------------------------------------------------

_VETOED_TEACHER_PATTERNS_V500: Tuple[str, ...] = ("crossbasin6", "cb6")

_V300_FLIPPED_ACTIONS_V500: frozenset = frozenset({
    "reassigned_ai_to_non_ai_promo_H5",
    "reassigned_ai_to_non_ai_promo_H6",
    "flipped_ai_to_human",
    "flipped_q3_to_human",
    "flipped_to_q2_ai_promo",
    "flipped_q2_to_pure_ai",
    "flipped_hu_to_ai",
})

_EIGHT_TEACHER_SPECS_V500: Tuple[Dict[str, Any], ...] = (
    {
        "name": "glm4_9b",
        "filename": "v300_bridge_glm4_9b_oof_bridge_cache.npz",
        "w_ai": 0.2432,
        "w_pr": 0.2248,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "gemma2_9b",
        "filename": "v300_bridge_gemma2_9b_oof_bridge_cache.npz",
        "w_ai": 0.2128,
        "w_pr": 0.1894,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "qwen4_35b_a3b",
        "filename": "v300_bridge_qwen4_35b_a3b_oof_bridge_cache.npz",
        "w_ai": 0.1661,
        "w_pr": 0.1921,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "mdeberta_v3",
        "filename": "v300_bridge_mdeberta_v3_oof_bridge_cache.npz",
        "w_ai": 0.0562,
        "w_pr": 0.0262,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "zenith",
        "filename": "v320_zenith_teacher_cache.npz",
        "w_ai": 0.1400,
        "w_pr": 0.0000,
        "min_t": 1.00,
        "train_soft_mult": 1.25,
        "is_external_oof": False,
        "use_sub8": False,
        "use_emb": False,
    },
    {
        "name": "qwen3_8b",
        "filename": "v320_bridge_qwen3_8b_oof_bridge_cache.npz",
        "w_ai": 0.0750,
        "w_pr": 0.1450,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "bge_large_zh",
        "filename": "v320_bridge_bge_large_zh_oof_bridge_cache.npz",
        "w_ai": 0.0667,
        "w_pr": 0.1425,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
    {
        "name": "bge_m3",
        "filename": "v320_bridge_bge_m3_oof_bridge_cache.npz",
        "w_ai": 0.0400,
        "w_pr": 0.0800,
        "min_t": 0.80,
        "train_soft_mult": 1.0,
        "is_external_oof": True,
        "use_sub8": True,
        "use_emb": True,
    },
)

# Preserve symbol name for preflight/legacy callers
_FOUR_TEACHER_SPECS_V500: Tuple[Dict[str, Any], ...] = tuple(
    sp for sp in _EIGHT_TEACHER_SPECS_V500 if str(sp.get("filename", "")).startswith("v320_")
)


def _text_sha16_v500(text: str) -> str:
    """Native 16-hex SHA1 key matching v320 bridge caches (0 v140/v230/v320 imports!)."""
    norm = " ".join(str(text or "").lower().split())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _record_sha16_candidates_v500(rec: Mapping[str, Any]) -> Tuple[str, ...]:
    out: List[str] = []
    sh = str(rec.get("sha16") or rec.get("text_sha16") or "").strip()
    if sh:
        out.append(sh)
    raw = str(rec.get("text") or rec.get("raw_text") or "")
    if raw:
        h_raw = _text_sha16_v500(raw)
        if h_raw not in out:
            out.append(h_raw)
        cl, _ = canonicalize_text_v500(raw)
        if cl and cl != raw:
            h_cl = _text_sha16_v500(cl)
            if h_cl not in out:
                out.append(h_cl)
    return tuple(out)


def _fit_scalar_temp_np_v500(
    logits: np.ndarray,
    y_bin: np.ndarray,
    *,
    min_t: float = 1.00,
    candidates: Sequence[float] = (1.0, 1.15, 1.25, 1.40, 1.60, 1.85, 2.15, 2.50),
) -> Tuple[float, float]:
    m = np.isfinite(logits) & np.isfinite(y_bin)
    if int(m.sum()) < 16:
        return max(float(min_t), 1.25), float("nan")
    z = np.clip(logits[m].astype(np.float64), -16.0, 16.0)
    y = (y_bin[m] > 0.5).astype(np.float64)
    best_t = max(float(min_t), 1.25)
    best_nll = float("inf")
    for tc in candidates:
        t_val = float(tc)
        if t_val < float(min_t) - 1e-9:
            continue
        zt = z / t_val
        # Numerically stable binary cross-entropy: logaddexp(0, zt) - y * zt
        nll = float(np.mean(np.logaddexp(0.0, zt) - y * zt))
        if math.isfinite(nll) and nll < best_nll:
            best_nll = nll
            best_t = t_val
    return best_t, best_nll


def _r_at_fpr_np_v500(y_bin: np.ndarray, scores: np.ndarray, fpr: float = 0.01) -> float:
    m = np.isfinite(y_bin) & np.isfinite(scores)
    y = (y_bin[m] > 0.5)
    s = scores[m]
    pos = s[y]
    neg = s[~y]
    if pos.size == 0 or neg.size < 10:
        return 0.0
    thr = float(np.quantile(neg, 1.0 - float(fpr)))
    return float((pos > thr).mean())


def load_eight_teacher_bridge_v500(
    teacher_npz_dir: Optional[Union[str, Path]],
    train_records: Sequence[Mapping[str, Any]],
    cal_records: Sequence[Mapping[str, Any]],
    *,
    strict_veto_cb6: bool = True,
    cache_dir: Optional[Union[str, Path]] = None,
    zenith_row_cap: float = 0.28,
) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Load approved 8-Teacher NPZ caches (4x v300 9B-35B + 4x v320) post-quarantine by `sha16` dict (HARD VETO `cb6`!).

    Enforces Plan-B 3-rule per-row consensus:
      1. `min_t=0.65` for 7 OOF bridges, `min_t=1.00` + `train_soft_mult=1.25` (train only) for `zenith`, `w_pr_zen=0.0`.
      2. Dynamic per-row renormalization with strict `w_i[zenith] <= 0.28` cap (`>= 72%` external OOF on every row)
         and `cal_fit`-fitted `gamma_4to8` cross-pack std alignment for rows lacking `v300` bridges.
      3. `cal_fit`-fitted `128x128` SVD Orthogonal Procrustes `emb128` consensus + raw weighted `t_sub8_logits` for RLD.
    """
    audit: Dict[str, Any] = {
        "teacher_npz_dir": str(teacher_npz_dir) if teacher_npz_dir else "",
        "n_teachers_loaded": 0,
        "loaded_teachers": [],
        "vetoed_files": [],
        "per_teacher_cal": {},
        "consensus_cal": {},
        "zenith_row_cap": float(zenith_row_cap),
        "gamma_4to8": 1.0,
    }
    if teacher_npz_dir is None:
        return None, audit
    raw_dirs = [Path(p.strip()) for p in str(teacher_npz_dir).split(",") if p.strip()]
    roots: List[Path] = []
    for r in raw_dirs:
        if r.is_dir():
            roots.append(r)
        elif r.is_file() and r.suffix.lower() == ".zip":
            ext_root = (
                Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir())
            ) / f"_npz_zip_{r.stem}_{int(r.stat().st_size)}"
            ok_marker = ext_root / ".extracted_ok"
            if not ok_marker.is_file():
                ext_root.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(str(r), "r") as zf:
                    for zi in zf.infolist():
                        if zi.is_dir():
                            continue
                        norm_m = zi.filename.replace("\\", "/")
                        if norm_m.startswith("/") or ".." in norm_m.split("/"):
                            continue
                        bn = Path(norm_m).name
                        if not bn.lower().endswith(".npz"):
                            continue
                        if any(pat in bn.lower() for pat in _VETOED_TEACHER_PATTERNS_V500):
                            audit["vetoed_files"].append(f"{r.name}:{bn}")
                            continue
                        dst_f = ext_root / bn
                        tmp_f = ext_root / f".{bn}.{os.getpid()}.tmp"
                        with zf.open(zi, "r") as src_s, open(tmp_f, "wb") as dst_s:
                            while True:
                                chunk_b = src_s.read(1048576)
                                if not chunk_b:
                                    break
                                dst_s.write(chunk_b)
                        os.replace(str(tmp_f), str(dst_f))
                ok_marker.write_text("ok\n", encoding="utf-8")
            roots.append(ext_root)
        else:
            raise FileNotFoundError(
                f"teacher_npz_dir entry not found or unsupported (expect dir or .zip): {r}"
            )
    if not roots:
        return None, audit

    # Explicitly record & forbid crossbasin6 / cb6 caches across all dirs
    for r_d in roots:
        for npz_p in sorted(r_d.glob("*.npz")):
            low_nm = npz_p.name.lower()
            if any(pat in low_nm for pat in _VETOED_TEACHER_PATTERNS_V500):
                audit["vetoed_files"].append(npz_p.name)

    found_specs: List[Tuple[Dict[str, Any], Path]] = []
    for sp in _EIGHT_TEACHER_SPECS_V500:
        cand: Optional[Path] = None
        for r_d in roots:
            p_try = r_d / str(sp["filename"])
            if p_try.is_file():
                cand = p_try
                break
        if cand is not None:
            if strict_veto_cb6 and any(pat in cand.name.lower() for pat in _VETOED_TEACHER_PATTERNS_V500):
                raise ValueError(f"Hard Veto: forbidden cb6/crossbasin6 teacher path {cand}")
            found_specs.append((sp, cand))

    if not found_specs:
        return None, audit

    # Optional pre-aligned int8 emb128 delta for new 169k v320 rows (strictly Procrustes-aligned on cal_fit)
    emb_delta_path: Optional[Path] = None
    search_delta_dirs = list(roots) + [r.parent for r in roots]
    if cache_dir is not None:
        search_delta_dirs.extend([Path(cache_dir), Path(cache_dir).parent])
    for d_d in search_delta_dirs:
        cand_d = d_d / "v320_new169k_emb128_procrustes_i8.npz"
        if cand_d.is_file():
            emb_delta_path = cand_d
            break

    # Verify effective post-cap external OOF weight >= 70% whenever zenith + externals are present
    # (note: `_blend_ext_zen` enforces per-row `zenith_row_cap=0.28` -> >= 72% external OOF even on 4T-only rows!)
    sum_w_ai = sum(float(sp["w_ai"]) for sp, _ in found_specs)
    sum_w_pr = sum(float(sp["w_pr"]) for sp, _ in found_specs)
    ext_w_ai = sum(float(sp["w_ai"]) for sp, _ in found_specs if sp["is_external_oof"]) / max(sum_w_ai, 1e-8)
    ext_w_pr = sum(float(sp["w_pr"]) for sp, _ in found_specs if sp["is_external_oof"]) / max(sum_w_pr, 1e-8)
    has_ext = any(sp["is_external_oof"] for sp, _ in found_specs)
    has_zen = any(not sp["is_external_oof"] for sp, _ in found_specs)
    eff_ext_w_ai = max(ext_w_ai, 1.0 - float(zenith_row_cap)) if (has_ext and has_zen) else ext_w_ai
    if has_ext and has_zen and (eff_ext_w_ai < 0.70 - 1e-6 or (sum_w_pr > 0.0 and ext_w_pr < 0.70 - 1e-6)):
        raise ValueError(f"External OOF teacher share must be >= 0.70 (got ai_eff={eff_ext_w_ai:.3f}, raw={ext_w_ai:.3f}, pr={ext_w_pr:.3f})")

    n_tr = len(train_records)
    n_cal = len(cal_records)

    # Atomic disk cache check (saves ~12s on restarts / r0-distill while keying exact files + n_tr + n_cal)
    cache_npz_p: Optional[Path] = None
    cache_aud_p: Optional[Path] = None
    if cache_dir is not None and n_tr >= 1000:
        h_c = hashlib.sha256()
        h_c.update(f"v500_8t_v4|ntr={n_tr}|ncal={n_cal}|zcap={zenith_row_cap:.3f}|v300flip=1".encode("utf-8"))
        for sp, p_f in found_specs:
            st = p_f.stat()
            h_c.update(f"|{sp['name']}:{st.st_size}:{int(st.st_mtime)}:mint={float(sp['min_t']):.2f}".encode("utf-8"))
        if emb_delta_path is not None:
            st_d = emb_delta_path.stat()
            h_c.update(f"|emb_delta:{st_d.st_size}:{int(st_d.st_mtime)}".encode("utf-8"))
        c_tag = f"bridge_8t_aligned_{n_tr}_{h_c.hexdigest()[:12]}"
        cache_npz_p = Path(cache_dir) / f"{c_tag}.npz"
        cache_aud_p = Path(cache_dir) / f"{c_tag}.audit.json"
        if cache_npz_p.is_file() and cache_aud_p.is_file():
            try:
                with np.load(str(cache_npz_p), allow_pickle=False) as zc:
                    if int(zc["has_bridge_ai"].shape[0]) == n_tr and "t_sub8_logits" in zc.files and "t_emb128" in zc.files:
                        br_cached = {k: np.asarray(zc[k]) for k in zc.files}
                        aud_cached = json.loads(cache_aud_p.read_text(encoding="utf-8"))
                        aud_cached["reloaded_from_disk"] = True
                        return br_cached, aud_cached
            except Exception:
                pass

    # Precompute candidate sha16 keys ONCE across train & cal_fit + v300 rubric-flip mask (v3.2.0 parity!)
    tr_keys = [_record_sha16_candidates_v500(r) for r in train_records]
    cal_keys = [_record_sha16_candidates_v500(r) for r in cal_records]
    tr_v300_flipped: Set[int] = {
        i for i, r in enumerate(train_records)
        if str(r.get("v300_clean_action") or "").strip() in _V300_FLIPPED_ACTIONS_V500
    }

    # Cal labels for per-teacher temp calibration & L29 quality audit (STRICTLY gated by `has_ai`/`has_pr`!)
    cal_y_ai = np.full((n_cal,), -1.0, dtype=np.float64)
    cal_y_pr = np.full((n_cal,), -1.0, dtype=np.float64)
    cal_long300 = np.zeros((n_cal,), dtype=bool)
    for i, r in enumerate(cal_records):
        has_ai_r = True
        if r.get("has_ai") is not None:
            try:
                has_ai_r = float(r.get("has_ai")) > 0.5
            except Exception:
                has_ai_r = True
        ya = r.get("y_ai")
        if has_ai_r and ya is not None:
            try:
                yaf = float(ya)
                if math.isfinite(yaf) and yaf >= 0.0:
                    cal_y_ai[i] = 1.0 if yaf > 0.5 else 0.0
            except Exception:
                pass
        has_pr_r = True
        if r.get("has_pr") is not None:
            try:
                has_pr_r = float(r.get("has_pr")) > 0.5
            except Exception:
                has_pr_r = True
        yp = r.get("y_pr") if r.get("y_pr") is not None else r.get("y_promo")
        if has_pr_r and yp is not None:
            try:
                ypf = float(yp)
                if math.isfinite(ypf) and ypf >= 0.0:
                    cal_y_pr[i] = 1.0 if ypf > 0.5 else 0.0
            except Exception:
                pass
        cal_long300[i] = len(str(r.get("text") or r.get("raw_text") or "")) >= 300

    # Separate external-OOF vs zenith accumulators so per-row zenith <= 0.28 cap is exact!
    ext_ai_num = np.zeros((n_tr,), dtype=np.float64)
    ext_ai_den = np.zeros((n_tr,), dtype=np.float64)
    zen_ai_val = np.zeros((n_tr,), dtype=np.float64)
    zen_ai_w = np.zeros((n_tr,), dtype=np.float64)
    ext_cnt_ai = np.zeros((n_tr,), dtype=np.int32)
    ext_p_ai_m1 = np.zeros((n_tr,), dtype=np.float64)
    ext_p_ai_m2 = np.zeros((n_tr,), dtype=np.float64)
    zen_p_ai = np.zeros((n_tr,), dtype=np.float64)

    pr_num = np.zeros((n_tr,), dtype=np.float64)
    pr_den = np.zeros((n_tr,), dtype=np.float64)
    p_pr_m1 = np.zeros((n_tr,), dtype=np.float64)
    p_pr_m2 = np.zeros((n_tr,), dtype=np.float64)
    cnt_pr = np.zeros((n_tr,), dtype=np.int32)

    sub8_logit_num = np.zeros((n_tr, 8), dtype=np.float64)
    sub8_prob_num = np.zeros((n_tr, 8), dtype=np.float64)
    sub8_den = np.zeros((n_tr,), dtype=np.float64)

    emb_num = np.zeros((n_tr, 128), dtype=np.float32)
    emb_den = np.zeros((n_tr,), dtype=np.float32)
    ref_cal_emb: Optional[np.ndarray] = None
    ref_cal_emb_valid: Optional[np.ndarray] = None

    cal_ext_ai_num = np.zeros((n_cal,), dtype=np.float64)
    cal_ext_ai_den = np.zeros((n_cal,), dtype=np.float64)
    cal_zen_ai_val = np.zeros((n_cal,), dtype=np.float64)
    cal_zen_ai_w = np.zeros((n_cal,), dtype=np.float64)
    cal_v320_ai_num = np.zeros((n_cal,), dtype=np.float64)
    cal_v320_ai_den = np.zeros((n_cal,), dtype=np.float64)
    cal_ext_cnt = np.zeros((n_cal,), dtype=np.int32)
    cal_pr_num = np.zeros((n_cal,), dtype=np.float64)
    cal_pr_den = np.zeros((n_cal,), dtype=np.float64)

    for sp, npz_path in found_specs:
        t_name = str(sp["name"])
        w_ai = float(sp["w_ai"])
        w_pr = float(sp["w_pr"])
        min_t = float(sp["min_t"])
        tr_soft_mult = float(sp.get("train_soft_mult", 1.0))
        is_ext = bool(sp["is_external_oof"])
        use_sub8 = bool(sp["use_sub8"])
        use_emb = bool(sp.get("use_emb", False))
        is_v320_fam = str(sp["filename"]).startswith("v320_")
        is_v300_fam = str(sp["filename"]).startswith("v300_")
        with np.load(str(npz_path), allow_pickle=False) as z:
            # 1. Cal-fit alignment by cal_sha16 (STRICTLY dict lookup, NEVER positional!)
            cal_z_ai = np.full((n_cal,), np.nan, dtype=np.float64)
            cal_z_pr = np.full((n_cal,), np.nan, dtype=np.float64)
            cal_emb_al = np.zeros((n_cal, 128), dtype=np.float32) if (use_emb and "cal_emb128" in z.files) else None
            cal_emb_ok = np.zeros((n_cal,), dtype=bool)
            if "cal_sha16" in z.files and "cal_logit_ai" in z.files:
                c_shas = z["cal_sha16"]
                c_ai = np.asarray(z["cal_logit_ai"], dtype=np.float64)
                c_pr = np.asarray(z["cal_logit_pr"], dtype=np.float64) if "cal_logit_pr" in z.files else None
                c_em = np.asarray(z["cal_emb128"], dtype=np.float32) if cal_emb_al is not None else None
                c_map = {str(sh): j for j, sh in enumerate(c_shas)}
                for i, cands in enumerate(cal_keys):
                    for ck in cands:
                        j = c_map.get(ck)
                        if j is not None:
                            if math.isfinite(float(c_ai[j])):
                                cal_z_ai[i] = float(c_ai[j])
                            if c_pr is not None and math.isfinite(float(c_pr[j])):
                                cal_z_pr[i] = float(c_pr[j])
                            if c_em is not None and cal_emb_al is not None:
                                ev = c_em[j]
                                if np.all(np.isfinite(ev)):
                                    nrm = float(np.linalg.norm(ev))
                                    if nrm > 1e-6:
                                        cal_emb_al[i] = ev / nrm
                                        cal_emb_ok[i] = True
                            break
            ai_cal_m = (cal_y_ai >= 0.0) & np.isfinite(cal_z_ai)
            pr_cal_m = (cal_y_pr >= 0.0) & np.isfinite(cal_z_pr)
            t_ai_cal, nll_ai = _fit_scalar_temp_np_v500(cal_z_ai[ai_cal_m], cal_y_ai[ai_cal_m], min_t=min_t)
            t_pr_cal, nll_pr = _fit_scalar_temp_np_v500(cal_z_pr[pr_cal_m], cal_y_pr[pr_cal_m], min_t=min_t) if w_pr > 0.0 else (1.0, float("nan"))
            t_ai_tr = float(t_ai_cal) * tr_soft_mult

            # Procrustes Q_k (128x128) strictly on quarantined cal_fit into reference teacher emb128 frame!
            q_emb: Optional[np.ndarray] = None
            procrustes_cos = None
            if cal_emb_al is not None and int(cal_emb_ok.sum()) >= 32:
                if ref_cal_emb is None:
                    ref_cal_emb = cal_emb_al.copy()
                    ref_cal_emb_valid = cal_emb_ok.copy()
                    q_emb = np.eye(128, dtype=np.float32)
                    procrustes_cos = 1.0
                else:
                    assert ref_cal_emb_valid is not None
                    both_m = cal_emb_ok & ref_cal_emb_valid
                    if int(both_m.sum()) >= 32:
                        A_e = cal_emb_al[both_m]
                        B_e = ref_cal_emb[both_m]
                        U_e, _, Vt_e = np.linalg.svd(A_e.T @ B_e, full_matrices=False)
                        q_emb = (U_e @ Vt_e).astype(np.float32)
                        procrustes_cos = round(float(np.mean(np.sum((A_e @ q_emb) * B_e, axis=1))), 5)

            # Accumulate cal consensus
            cal_sc_ai = np.clip(cal_z_ai[ai_cal_m] / t_ai_cal, -16.0, 16.0)
            if is_ext:
                cal_ext_ai_num[ai_cal_m] += w_ai * cal_sc_ai
                cal_ext_ai_den[ai_cal_m] += w_ai
                cal_ext_cnt[ai_cal_m] += 1
            else:
                cal_zen_ai_val[ai_cal_m] = cal_sc_ai
                cal_zen_ai_w[ai_cal_m] = w_ai
            if is_v320_fam:
                cal_v320_ai_num[ai_cal_m] += w_ai * cal_sc_ai
                cal_v320_ai_den[ai_cal_m] += w_ai
            if w_pr > 0.0 and int(pr_cal_m.sum()) > 0:
                cal_pr_num[pr_cal_m] += w_pr * np.clip(cal_z_pr[pr_cal_m] / t_pr_cal, -16.0, 16.0)
                cal_pr_den[pr_cal_m] += w_pr

            t_cal_stat: Dict[str, Any] = {
                "T_ai": round(t_ai_cal, 4),
                "T_ai_train": round(t_ai_tr, 4),
                "T_pr": round(t_pr_cal, 4),
                "cal_hits_ai": int(ai_cal_m.sum()),
                "cal_hits_pr": int(pr_cal_m.sum()),
                "ai_auc": round(_roc_auc_np(cal_y_ai[ai_cal_m], cal_z_ai[ai_cal_m]), 6) if int(ai_cal_m.sum()) >= 16 else None,
                "ai_ap": round(_average_precision_np(cal_y_ai[ai_cal_m], cal_z_ai[ai_cal_m]), 6) if int(ai_cal_m.sum()) >= 16 else None,
                "ai_r1": round(_r_at_fpr_np_v500(cal_y_ai[ai_cal_m], cal_z_ai[ai_cal_m], 0.01), 6) if int(ai_cal_m.sum()) >= 16 else None,
                "pr_ap": round(_average_precision_np(cal_y_pr[pr_cal_m], cal_z_pr[pr_cal_m]), 6) if int(pr_cal_m.sum()) >= 16 else None,
                "nll_ai": round(nll_ai, 6) if math.isfinite(nll_ai) else None,
                "nll_pr": round(nll_pr, 6) if math.isfinite(nll_pr) else None,
                "emb_procrustes_cos": procrustes_cos,
            }

            # 2. Train alignment strictly by `sha16` dict (NEVER positional index!)
            tr_hits = 0
            tr_emb_hits = 0
            if "sha16" in z.files and "logit_ai" in z.files:
                tr_shas = z["sha16"]
                tr_ai = np.asarray(z["logit_ai"], dtype=np.float32)
                tr_pr = np.asarray(z["logit_pr"], dtype=np.float32) if (w_pr > 0.0 and "logit_pr" in z.files) else None
                tr_s8 = np.asarray(z["logit_sub8"], dtype=np.float32) if (use_sub8 and "logit_sub8" in z.files) else None
                tr_em = np.asarray(z["emb128"], dtype=np.float16) if (q_emb is not None and "emb128" in z.files) else None
                tr_map = {str(sh): j for j, sh in enumerate(tr_shas)}
                em_dst_idx: List[int] = []
                em_src_idx: List[int] = []
                for i, cands in enumerate(tr_keys):
                    if is_v300_fam and (i in tr_v300_flipped):
                        continue
                    j = None
                    for ck in cands:
                        j = tr_map.get(ck)
                        if j is not None:
                            break
                    if j is None:
                        continue
                    za_v = float(tr_ai[j])
                    if math.isfinite(za_v):
                        za_sc = max(-16.0, min(16.0, za_v / t_ai_tr))
                        pa_v = 1.0 / (1.0 + math.exp(-za_sc))
                        if is_ext:
                            ext_ai_num[i] += w_ai * za_sc
                            ext_ai_den[i] += w_ai
                            ext_p_ai_m1[i] += w_ai * pa_v
                            ext_p_ai_m2[i] += w_ai * (pa_v * pa_v)
                            ext_cnt_ai[i] += 1
                        else:
                            zen_ai_val[i] = za_sc
                            zen_ai_w[i] = w_ai
                            zen_p_ai[i] = pa_v
                        tr_hits += 1
                    if tr_pr is not None:
                        zp_v = float(tr_pr[j])
                        if math.isfinite(zp_v):
                            zp_sc = max(-16.0, min(16.0, zp_v / t_pr_cal))
                            pp_v = 1.0 / (1.0 + math.exp(-zp_sc))
                            pr_num[i] += w_pr * zp_sc
                            pr_den[i] += w_pr
                            p_pr_m1[i] += w_pr * pp_v
                            p_pr_m2[i] += w_pr * (pp_v * pp_v)
                            cnt_pr[i] += 1
                    if tr_s8 is not None:
                        s8_row = tr_s8[j]
                        if np.all(np.isfinite(s8_row)):
                            s8_c = np.clip(s8_row.astype(np.float64), -20.0, 20.0)
                            sub8_logit_num[i] += w_ai * s8_c
                            s8_sc = np.clip(s8_c / 1.5, -20.0, 20.0)
                            s8_sc = s8_sc - float(np.max(s8_sc))
                            s8_ex = np.exp(s8_sc)
                            s8_p = s8_ex / max(float(s8_ex.sum()), 1e-12)
                            sub8_prob_num[i] += w_ai * s8_p
                            sub8_den[i] += w_ai
                    if tr_em is not None:
                        em_dst_idx.append(i)
                        em_src_idx.append(j)
                # Vectorized Procrustes rotation & accumulation for emb128 (~0.2s for 343k rows!)
                if tr_em is not None and q_emb is not None and em_dst_idx:
                    E_blk = tr_em[em_src_idx].astype(np.float32)
                    fin_m = np.all(np.isfinite(E_blk), axis=1)
                    nrms = np.linalg.norm(E_blk, axis=1, keepdims=True)
                    ok_m = fin_m & (nrms[:, 0] > 1e-6)
                    if bool(ok_m.any()):
                        dst_a = np.asarray(em_dst_idx, dtype=np.int64)[ok_m]
                        E_ok = (E_blk[ok_m] / nrms[ok_m]) @ q_emb
                        emb_num[dst_a] += float(w_ai) * E_ok
                        emb_den[dst_a] += float(w_ai)
                        tr_emb_hits = int(ok_m.sum())

            t_cal_stat["train_hits"] = tr_hits
            t_cal_stat["train_cov"] = round(float(tr_hits) / float(max(1, n_tr)), 5)
            t_cal_stat["train_emb_hits"] = tr_emb_hits
            audit["per_teacher_cal"][t_name] = t_cal_stat
            audit["loaded_teachers"].append(t_name)

    # Optional delta overlay for 169k new v320 rows missing emb128 (already Procrustes-aligned to glm4_9b on cal_fit!)
    delta_emb_hits = 0
    if emb_delta_path is not None:
        try:
            with np.load(str(emb_delta_path), allow_pickle=False) as zd:
                if "sha16" in zd.files and "emb128_i8" in zd.files and "emb128_scale" in zd.files:
                    d_shas = zd["sha16"]
                    d_i8 = np.asarray(zd["emb128_i8"], dtype=np.int8)
                    d_sc = np.asarray(zd["emb128_scale"], dtype=np.float32).reshape(-1, 1)
                    d_map = {str(sh): j for j, sh in enumerate(d_shas)}
                    dst_l: List[int] = []
                    src_l: List[int] = []
                    for i, cands in enumerate(tr_keys):
                        if emb_den[i] > 0.0:
                            continue
                        for ck in cands:
                            j = d_map.get(ck)
                            if j is not None:
                                dst_l.append(i)
                                src_l.append(j)
                                break
                    if dst_l:
                        E_d = d_i8[src_l].astype(np.float32) * (d_sc[src_l] / 127.0)
                        nrm_d = np.maximum(np.linalg.norm(E_d, axis=1, keepdims=True), 1e-6)
                        emb_num[dst_l] = E_d / nrm_d
                        emb_den[dst_l] = 1.0
                        delta_emb_hits = len(dst_l)
        except Exception as _exc_de:
            audit["emb_delta_error"] = str(_exc_de)
    audit["emb_delta_hits"] = int(delta_emb_hits)

    audit["n_teachers_loaded"] = len(audit["loaded_teachers"])
    audit["ext_oof_weight_ai"] = round(ext_w_ai, 4)
    audit["ext_oof_weight_pr"] = round(ext_w_pr, 4)
    if audit["n_teachers_loaded"] == 0:
        return None, audit

    # Helper: exact per-row zenith <= zenith_row_cap blend (0 NaN, >= 72% OOF whenever any OOF hits)
    def _blend_ext_zen(
        e_num: np.ndarray,
        e_den: np.ndarray,
        z_val: np.ndarray,
        z_w: np.ndarray,
        cap_z: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        has_e = e_den > 0.0
        has_z = z_w > 0.0
        z_ext = np.where(has_e, e_num / np.maximum(e_den, 1e-8), 0.0)
        raw_share_z = np.where(has_e & has_z, z_w / np.maximum(e_den + z_w, 1e-8), np.where(has_z, 1.0, 0.0))
        eff_share_z = np.where(has_e & has_z, np.minimum(float(cap_z), raw_share_z), np.where(has_z, 1.0, 0.0))
        z_out = np.where(has_e & has_z, (1.0 - eff_share_z) * z_ext + eff_share_z * z_val, np.where(has_e, z_ext, np.where(has_z, z_val, 0.0)))
        has_any = has_e | has_z
        return z_out, has_any, eff_share_z

    # Fit gamma_4to8 cross-pack std sync strictly on cal_fit (prevents -5.7% 4T-row Rank-KD margin skew!)
    cal_z8, cal_has8, _ = _blend_ext_zen(cal_ext_ai_num, cal_ext_ai_den, cal_zen_ai_val, cal_zen_ai_w, zenith_row_cap)
    c_ai_ok = (cal_y_ai >= 0.0) & cal_has8
    gamma_4to8 = 1.0
    full8_cal_m = c_ai_ok & (cal_ext_cnt >= 5) & (cal_v320_ai_den > 0.0)
    if int(full8_cal_m.sum()) >= 64:
        z_full = cal_z8[full8_cal_m]
        z_v320 = cal_v320_ai_num[full8_cal_m] / np.maximum(cal_v320_ai_den[full8_cal_m], 1e-8)
        s_full = float(np.std(z_full))
        s_v320 = float(np.std(z_v320))
        if s_full > 1e-4 and s_v320 > 1e-4:
            gamma_4to8 = float(max(0.95, min(1.15, s_full / s_v320)))
    audit["gamma_4to8"] = round(gamma_4to8, 5)

    # Consensus L29 quality report on cal_fit (with gamma_4to8 applied to partial rows)
    cal_z_final = np.where((cal_ext_cnt > 0) & (cal_ext_cnt < 5), cal_z8 * gamma_4to8, cal_z8)
    c_pr_ok = (cal_y_pr >= 0.0) & (cal_pr_den > 0.0)
    if int(c_ai_ok.sum()) >= 16:
        c_za = cal_z_final[c_ai_ok]
        c_ya = cal_y_ai[c_ai_ok]
        l300_ok = c_ai_ok & cal_long300
        audit["consensus_cal"]["ai_auc"] = round(_roc_auc_np(c_ya, c_za), 6)
        audit["consensus_cal"]["ai_ap"] = round(_average_precision_np(c_ya, c_za), 6)
        audit["consensus_cal"]["ai_r1"] = round(_r_at_fpr_np_v500(c_ya, c_za, 0.01), 6)
        audit["consensus_cal"]["ai_r05"] = round(_r_at_fpr_np_v500(c_ya, c_za, 0.005), 6)
        if int(l300_ok.sum()) >= 20:
            audit["consensus_cal"]["ai_long300_r1"] = round(
                _r_at_fpr_np_v500(cal_y_ai[l300_ok], cal_z_final[l300_ok], 0.01), 6
            )
    if int(c_pr_ok.sum()) >= 16:
        c_zp = cal_pr_num[c_pr_ok] / cal_pr_den[c_pr_ok]
        c_yp = cal_y_pr[c_pr_ok]
        audit["consensus_cal"]["pr_auc"] = round(_roc_auc_np(c_yp, c_zp), 6)
        audit["consensus_cal"]["pr_ap"] = round(_average_precision_np(c_yp, c_zp), 6)
        audit["consensus_cal"]["pr_r1"] = round(_r_at_fpr_np_v500(c_yp, c_zp, 0.01), 6)

    # L29 teacher-ensemble quality sanity check against strongest single teacher on cal_fit
    single_ai_aucs = [float(v["ai_auc"]) for v in audit["per_teacher_cal"].values() if v.get("ai_auc") is not None]
    single_pr_aps = [float(v["pr_ap"]) for v in audit["per_teacher_cal"].values() if v.get("pr_ap") is not None]
    if single_ai_aucs and "ai_auc" in audit["consensus_cal"]:
        best_s_ai = max(single_ai_aucs)
        audit["consensus_cal"]["max_single_ai_auc"] = round(best_s_ai, 6)
        audit["consensus_cal"]["l29_ai_ok"] = bool(float(audit["consensus_cal"]["ai_auc"]) >= best_s_ai - 0.005)
    if single_pr_aps and "pr_ap" in audit["consensus_cal"]:
        best_s_pr = max(single_pr_aps)
        audit["consensus_cal"]["max_single_pr_ap"] = round(best_s_pr, 6)
        audit["consensus_cal"]["l29_pr_ok"] = bool(float(audit["consensus_cal"]["pr_ap"]) >= best_s_pr - 0.005)

    t_ai_raw, has_br_ai_b, eff_z_share = _blend_ext_zen(ext_ai_num, ext_ai_den, zen_ai_val, zen_ai_w, zenith_row_cap)
    # Apply gamma_4to8 to partial-teacher (<5 OOF) rows so 4T-only rows match 8T std!
    partial_m = (ext_cnt_ai > 0) & (ext_cnt_ai < 5)
    t_ai_4t = np.clip(np.where(partial_m, t_ai_raw * gamma_4to8, t_ai_raw), -16.0, 16.0).astype(np.float32)
    has_br_ai = has_br_ai_b.astype(np.float32)
    has_br_pr = (pr_den > 0.0).astype(np.float32)
    t_pr_4t = np.where(pr_den > 0.0, pr_num / np.maximum(pr_den, 1e-8), 0.0).astype(np.float32)

    # Exact capped-weight variance across external OOF + zenith
    mu_e = np.where(ext_ai_den > 0.0, ext_p_ai_m1 / np.maximum(ext_ai_den, 1e-8), 0.0)
    ex2_e = np.where(ext_ai_den > 0.0, ext_p_ai_m2 / np.maximum(ext_ai_den, 1e-8), 0.0)
    mu_ai = (1.0 - eff_z_share) * mu_e + eff_z_share * zen_p_ai
    ex2_ai = (1.0 - eff_z_share) * ex2_e + eff_z_share * (zen_p_ai * zen_p_ai)
    tot_cnt_ai = ext_cnt_ai + (zen_ai_w > 0.0).astype(np.int32)
    t_ev_var_ai = np.where(tot_cnt_ai >= 2, np.maximum(0.0, ex2_ai - mu_ai * mu_ai), 0.0).astype(np.float32)
    mu_pr = np.where(pr_den > 0.0, p_pr_m1 / np.maximum(pr_den, 1e-8), 0.0)
    ex2_pr = np.where(pr_den > 0.0, p_pr_m2 / np.maximum(pr_den, 1e-8), 0.0)
    t_ev_var_pr = np.where(cnt_pr >= 2, np.maximum(0.0, ex2_pr - mu_pr * mu_pr), 0.0).astype(np.float32)

    has_s8 = (sub8_den > 0.0).astype(np.float32)
    t_sub8 = np.where(sub8_den[:, None] > 0.0, sub8_prob_num / np.maximum(sub8_den[:, None], 1e-8), 1.0 / 8.0).astype(np.float32)
    t_sub8_logits = np.where(sub8_den[:, None] > 0.0, sub8_logit_num / np.maximum(sub8_den[:, None], 1e-8), 0.0).astype(np.float16)

    has_emb = (emb_den > 0.0).astype(np.float32)
    t_emb_f32 = np.where(emb_den[:, None] > 0.0, emb_num / np.maximum(emb_den[:, None], 1e-8), 0.0)
    emb_nrm = np.maximum(np.linalg.norm(t_emb_f32, axis=1, keepdims=True), 1e-6)
    t_emb128 = np.where(emb_den[:, None] > 0.0, t_emb_f32 / emb_nrm, 0.0).astype(np.float16)

    audit["train_bridge_cov"] = round(float(has_br_ai.mean()) if n_tr > 0 else 0.0, 5)
    audit["train_bridge_pr_cov"] = round(float(has_br_pr.mean()) if n_tr > 0 else 0.0, 5)
    audit["train_sub8_cov"] = round(float(has_s8.mean()) if n_tr > 0 else 0.0, 5)
    audit["train_emb128_cov"] = round(float(has_emb.mean()) if n_tr > 0 else 0.0, 5)
    audit["max_zenith_row_share"] = round(float(eff_z_share[ext_ai_den > 0.0].max()) if bool((ext_ai_den > 0.0).any()) else 0.0, 4)
    audit["reloaded_from_disk"] = False

    bridge = {
        "has_bridge": has_br_ai,
        "has_bridge_ai": has_br_ai,
        "has_bridge_pr": has_br_pr,
        "t_ai_4t": t_ai_4t,
        "t_pr_4t": t_pr_4t,
        "t_ev_var_ai": t_ev_var_ai,
        "t_ev_var_pr": t_ev_var_pr,
        "has_sub8_bridge": has_s8,
        "t_sub8_3oof": t_sub8,
        "t_sub8_logits": t_sub8_logits,
        "has_emb128": has_emb,
        "t_emb128": t_emb128,
    }
    if cache_npz_p is not None and cache_aud_p is not None and n_tr >= 1000:
        try:
            cache_npz_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_np = cache_npz_p.with_name(cache_npz_p.stem + f".{os.getpid()}.tmp.npz")
            with open(tmp_np, "wb") as fn:
                np.savez(fn, **bridge)
            os.replace(str(tmp_np), str(cache_npz_p))
            _write_json_atomic(cache_aud_p, audit)
        except Exception:
            pass
    return bridge, audit


def load_four_teacher_bridge_v500(
    teacher_npz_dir: Optional[Union[str, Path]],
    train_records: Sequence[Mapping[str, Any]],
    cal_records: Sequence[Mapping[str, Any]],
    *,
    strict_veto_cb6: bool = True,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Backwards-compatible entry point delegating to Plan-B `load_eight_teacher_bridge_v500`."""
    return load_eight_teacher_bridge_v500(
        teacher_npz_dir,
        train_records,
        cal_records,
        strict_veto_cb6=strict_veto_cb6,
        cache_dir=cache_dir,
    )


def _evidential_teacher_weight_v510(
    t_var: torch.Tensor,
    *,
    alpha: float = 2.5,
    min_w: float = 0.70,
) -> torch.Tensor:
    """EvidentialTeacherRouterV510: gently attenuate high-disagreement teacher rows without starving hard cases."""
    return (1.0 / (1.0 + float(alpha) * t_var.float().clamp(0.0, 0.5))).clamp(float(min_w), 1.0)


def _is_clean_full_ai_span_row_v500(r: Any) -> bool:
    """True iff clean hard full-AI row without explicit ai_char_spans (restores 1:1.5 l_span balance vs v3.2.0)."""
    if not isinstance(r, Mapping):
        return False
    if r.get("ai_char_spans"):
        return False
    try:
        if float(r.get("is_soft_t2") or 0.0) > 0.5:
            return False
        if r.get("has_ai") is not None and float(r.get("has_ai")) <= 0.5:
            return False
        ya = r.get("y_ai")
        if ya is None:
            return False
        yaf = float(ya)
        return math.isfinite(yaf) and yaf >= 0.85
    except Exception:
        return False


def _csr_encode_chunk_worker_v500(
    task: Tuple[List[Tuple[str, Any, bool]], str, str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Top-level multiprocess worker for fast parallel CSR pre-tokenization (v6_o4_clean + train-only b6_g9_f16 sidecar)."""
    items, vocab_path_s, charlm_path_s, max_len = task
    tok = _load_v500_tokenizer(Path(vocab_path_s)) if vocab_path_s else None
    charlm = _load_v500_charlm(Path(charlm_path_s)) if charlm_path_s else None
    n = len(items)
    lens = np.zeros((n,), dtype=np.int32)
    b6_g9 = np.zeros((n, 2), dtype=np.float16)
    ids_chunks: List[np.ndarray] = []
    side_chunks: List[np.ndarray] = []
    span_chunks: List[np.ndarray] = []
    clean_texts: List[str] = [""] * n
    for i, item_t in enumerate(items):
        raw_t = item_t[0]
        raw_spans = item_t[1]
        is_full_ai = bool(item_t[2]) if len(item_t) >= 3 else False
        if not raw_t or tok is None:
            continue
        tid, msk, side, cl_txt, sub_offs = _encode_head_tail_side20_v500(
            raw_t, max_len, tok, charlm, return_char_offsets=True
        )
        n_v = int(msk.sum().item())
        clean_texts[i] = cl_txt
        lens[i] = n_v
        c4_b6, c8_b6 = _extract_b6_hangate_ch48_v500(cl_txt, charlm)
        b6_g9[i, 0] = np.float16(c4_b6)
        b6_g9[i, 1] = np.float16(c8_b6)
        if n_v > 0:
            ids_chunks.append(tid[:n_v].numpy().astype(np.int32, copy=False))
            side_chunks.append(side[:n_v].numpy().astype(np.float16, copy=False))
            sp_arr = np.zeros((n_v,), dtype=np.uint8)
            if isinstance(raw_spans, list) and raw_spans and sub_offs:
                char_spans: List[Tuple[int, int]] = []
                raw_len = len(raw_t)
                for sp in raw_spans:
                    if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                        try:
                            a_sp, b_sp = int(sp[0]), int(sp[1])
                            if b_sp > a_sp:
                                if cl_txt != raw_t and 0 <= a_sp < b_sp <= raw_len:
                                    c_sp, _ = canonicalize_text_v500(raw_t[a_sp:b_sp])
                                    if c_sp:
                                        p_hit = cl_txt.find(c_sp[: min(len(c_sp), 24)])
                                        if p_hit >= 0:
                                            char_spans.append((p_hit, min(len(cl_txt), p_hit + len(c_sp))))
                                            continue
                                char_spans.append((a_sp, b_sp))
                        except Exception:
                            pass
                if char_spans:
                    for k_sp, (a_t, b_t) in enumerate(sub_offs):
                        if 1 + k_sp < n_v and b_t > a_t and any((sa < b_t and sb > a_t) for sa, sb in char_spans):
                            sp_arr[1 + k_sp] = 1
            elif is_full_ai:
                if n_v > 2:
                    sp_arr[1 : n_v - 1] = 1
                else:
                    sp_arr[:n_v] = 1
            span_chunks.append(sp_arr)
    return (
        lens,
        np.concatenate(ids_chunks, axis=0) if ids_chunks else np.zeros((0,), dtype=np.int32),
        np.concatenate(side_chunks, axis=0) if side_chunks else np.zeros((0, 20), dtype=np.float16),
        np.concatenate(span_chunks, axis=0) if span_chunks else np.zeros((0,), dtype=np.uint8),
        b6_g9,
        clean_texts,
    )


def _build_text_csr_feature_cache_v500(
    records: Sequence[Mapping[str, Any]],
    tok: Any,
    charlm: Any,
    max_len: int,
    *,
    vocab_path: Optional[Union[str, Path]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build (or disk-reload in <1s) compact in-RAM CSR token+side20+fullspan+b6_g9 cache w/ multiprocess build."""
    import gzip as _gzip_csr
    n = len(records)
    cache_npz: Optional[Path] = None
    cache_txt: Optional[Path] = None
    if cache_dir is not None and n > 0:
        h_rec = hashlib.sha256()
        h_rec.update(f"n={n}|L={max_len}|v5_z3_s20_seg_fullspan_v6_o4_clean_b6g9".encode("utf-8"))
        for rr_p in records:
            sh_p = str(rr_p.get("sha16") or _text_sha16_v500(str(rr_p.get("text") if rr_p.get("text") is not None else (rr_p.get("raw_text") or ""))))
            sp_p = rr_p.get("ai_char_spans")
            if sp_p:
                h_rec.update(f"{sh_p}:{sp_p}|".encode("utf-8"))
            else:
                h_rec.update(sh_p.encode("utf-8"))
        if vocab_path and Path(vocab_path).is_file():
            h_rec.update(_sha256_file(Path(vocab_path))[:12].encode("utf-8"))
        else:
            h_rec.update(b"no_vocab")
        if charlm_path and Path(charlm_path).is_file():
            h_rec.update(_sha256_file(Path(charlm_path))[:12].encode("utf-8"))
        else:
            h_rec.update(b"no_charlm")
        tag = f"csr_v5_{n}_{max_len}_{h_rec.hexdigest()[:12]}"
        cache_npz = Path(cache_dir) / f"{tag}.npz"
        cache_txt = Path(cache_dir) / f"{tag}_texts.json.gz"
        if cache_npz.is_file() and cache_txt.is_file():
            try:
                with np.load(str(cache_npz), allow_pickle=False) as zc:
                    offs_c = np.asarray(zc["offsets"], dtype=np.int64)
                    if offs_c.shape == (n + 1,) and ("b6_g9_f16" in zc):
                        with _gzip_csr.open(str(cache_txt), "rt", encoding="utf-8") as ft:
                            ct_c = json.load(ft)
                        if isinstance(ct_c, list) and len(ct_c) == n:
                            return {
                                "offsets": offs_c,
                                "ids": np.asarray(zc["ids"], dtype=np.int32),
                                "side_f16": np.asarray(zc["side_f16"], dtype=np.float16),
                                "span_u8": np.asarray(zc["span_u8"], dtype=np.uint8),
                                "b6_g9_f16": np.asarray(zc["b6_g9_f16"], dtype=np.float16),
                                "clean_texts": ct_c,
                                "reloaded_from_disk": True,
                            }
            except Exception:
                pass

    n_procs = min(8, max(1, (os.cpu_count() or 2) // 2))
    vp_s = str(vocab_path) if (vocab_path and Path(vocab_path).is_file()) else ""
    cp_s = str(charlm_path) if (charlm_path and Path(charlm_path).is_file()) else ""
    if n >= 4000 and n_procs >= 2 and vp_s:
        from concurrent.futures import ProcessPoolExecutor
        items_all = [
            (
                str(r.get("text") or r.get("raw_text") or "") if isinstance(r, Mapping) else "",
                r.get("ai_char_spans") if isinstance(r, Mapping) else None,
                _is_clean_full_ai_span_row_v500(r),
            )
            for r in records
        ]
        chunk_sz = max(512, (n + n_procs * 2 - 1) // (n_procs * 2))
        tasks = [
            (items_all[i0 : i0 + chunk_sz], vp_s, cp_s, int(max_len))
            for i0 in range(0, n, chunk_sz)
        ]
        lens_parts: List[np.ndarray] = []
        ids_parts: List[np.ndarray] = []
        side_parts: List[np.ndarray] = []
        span_parts: List[np.ndarray] = []
        b6_g9_parts: List[np.ndarray] = []
        clean_texts: List[str] = []
        with ProcessPoolExecutor(max_workers=n_procs) as ex:
            for l_p, i_p, s_p, sp_p, g9_p, ct_p in ex.map(_csr_encode_chunk_worker_v500, tasks):
                lens_parts.append(l_p)
                b6_g9_parts.append(g9_p)
                if i_p.size > 0:
                    ids_parts.append(i_p)
                    side_parts.append(s_p)
                    span_parts.append(sp_p)
                clean_texts.extend(ct_p)
        lens_all = np.concatenate(lens_parts, axis=0) if lens_parts else np.zeros((0,), dtype=np.int32)
        offsets = np.zeros((n + 1,), dtype=np.int64)
        if n > 0:
            np.cumsum(lens_all, dtype=np.int64, out=offsets[1:])
        res: Dict[str, Any] = {
            "offsets": offsets,
            "ids": np.concatenate(ids_parts, axis=0) if ids_parts else np.zeros((0,), dtype=np.int32),
            "side_f16": np.concatenate(side_parts, axis=0) if side_parts else np.zeros((0, 20), dtype=np.float16),
            "span_u8": np.concatenate(span_parts, axis=0) if span_parts else np.zeros((0,), dtype=np.uint8),
            "b6_g9_f16": np.concatenate(b6_g9_parts, axis=0) if b6_g9_parts else np.zeros((n, 2), dtype=np.float16),
            "clean_texts": clean_texts,
            "reloaded_from_disk": False,
        }
    else:
        offsets = np.zeros((n + 1,), dtype=np.int64)
        ids_chunks: List[np.ndarray] = []
        side_chunks: List[np.ndarray] = []
        span_chunks: List[np.ndarray] = []
        b6_g9_arr = np.zeros((n, 2), dtype=np.float16)
        clean_texts = [""] * n
        tot = 0
        for i, r in enumerate(records):
            raw_t = str(r.get("text") or r.get("raw_text") or "") if isinstance(r, Mapping) else ""
            if not raw_t:
                offsets[i + 1] = tot
                continue
            tid, msk, side, cl_txt, sub_offs = _encode_head_tail_side20_v500(
                raw_t, max_len, tok, charlm, return_char_offsets=True
            )
            n_v = int(msk.sum().item())
            clean_texts[i] = cl_txt
            c4_b6, c8_b6 = _extract_b6_hangate_ch48_v500(cl_txt, charlm)
            b6_g9_arr[i, 0] = np.float16(c4_b6)
            b6_g9_arr[i, 1] = np.float16(c8_b6)
            if n_v > 0:
                ids_chunks.append(tid[:n_v].numpy().astype(np.int32, copy=False))
                side_chunks.append(side[:n_v].numpy().astype(np.float16, copy=False))
                sp_arr = np.zeros((n_v,), dtype=np.uint8)
                raw_spans = r.get("ai_char_spans") if isinstance(r, Mapping) else None
                if isinstance(raw_spans, list) and raw_spans and sub_offs:
                    char_spans_l: List[Tuple[int, int]] = []
                    raw_len = len(raw_t)
                    for sp in raw_spans:
                        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                            try:
                                a_sp, b_sp = int(sp[0]), int(sp[1])
                                if b_sp > a_sp:
                                    if cl_txt != raw_t and 0 <= a_sp < b_sp <= raw_len:
                                        c_sp, _ = canonicalize_text_v500(raw_t[a_sp:b_sp])
                                        if c_sp:
                                            p_hit = cl_txt.find(c_sp[: min(len(c_sp), 24)])
                                            if p_hit >= 0:
                                                char_spans_l.append((p_hit, min(len(cl_txt), p_hit + len(c_sp))))
                                                continue
                                    char_spans_l.append((a_sp, b_sp))
                            except Exception:
                                pass
                    if char_spans_l:
                        for k_sp, (a_t, b_t) in enumerate(sub_offs):
                            if 1 + k_sp < n_v and b_t > a_t and any((sa < b_t and sb > a_t) for sa, sb in char_spans_l):
                                sp_arr[1 + k_sp] = 1
                elif _is_clean_full_ai_span_row_v500(r):
                    if n_v > 2:
                        sp_arr[1 : n_v - 1] = 1
                    else:
                        sp_arr[:n_v] = 1
                span_chunks.append(sp_arr)
                tot += n_v
            offsets[i + 1] = tot
        res = {
            "offsets": offsets,
            "ids": np.concatenate(ids_chunks, axis=0) if ids_chunks else np.zeros((0,), dtype=np.int32),
            "side_f16": np.concatenate(side_chunks, axis=0) if side_chunks else np.zeros((0, 20), dtype=np.float16),
            "span_u8": np.concatenate(span_chunks, axis=0) if span_chunks else np.zeros((0,), dtype=np.uint8),
            "b6_g9_f16": b6_g9_arr,
            "clean_texts": clean_texts,
            "reloaded_from_disk": False,
        }

    if cache_npz is not None and cache_txt is not None and n >= 1000:
        try:
            cache_npz.parent.mkdir(parents=True, exist_ok=True)
            tmp_n = cache_npz.with_name(cache_npz.stem + f".{os.getpid()}.tmp.npz")
            with open(tmp_n, "wb") as fn:
                np.savez(
                    fn,
                    offsets=res["offsets"],
                    ids=res["ids"],
                    side_f16=res["side_f16"],
                    span_u8=res["span_u8"],
                    b6_g9_f16=res["b6_g9_f16"],
                )
            os.replace(str(tmp_n), str(cache_npz))
            tmp_t = cache_txt.with_name(cache_txt.name + f".{os.getpid()}.tmp")
            with _gzip_csr.open(str(tmp_t), "wt", encoding="utf-8") as ft:
                json.dump(res["clean_texts"], ft, ensure_ascii=False)
            os.replace(str(tmp_t), str(cache_txt))
        except Exception:
            pass
    return res


def _trim_text_batch_leff_v500(
    t_ids: torch.Tensor,
    t_msk: torch.Tensor,
    eg: torch.Tensor,
    ts20: torch.Tensor,
    span_mask: Optional[torch.Tensor] = None,
    *,
    align: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync CPU-side dynamic `L_eff` pad trimming (exact `P1===0` equivalence, 3x faster SDPA)."""
    l_full = int(t_ids.shape[1])
    if l_full <= align or t_msk.is_cuda:
        return t_ids, t_msk, eg, ts20, span_mask
    # Last non-zero position on CPU (zero GPU->CPU sync!)
    nz = (t_msk > 0.5).any(dim=0).nonzero(as_tuple=False)
    max_pos = (int(nz[-1].item()) + 1) if nz.numel() > 0 else align
    l_eff = min(l_full, max(align, ((max_pos + align - 1) // align) * align))
    if l_eff >= l_full:
        return t_ids, t_msk, eg, ts20, span_mask
    sp_t = span_mask[:, :l_eff] if (span_mask is not None and span_mask.ndim == 2) else span_mask
    return (
        t_ids[:, :l_eff].contiguous(),
        t_msk[:, :l_eff].contiguous(),
        eg[:, :, :l_eff].contiguous(),
        ts20[:, :l_eff, :].contiguous(),
        sp_t.contiguous() if sp_t is not None else None,
    )


def _adapt_ts20_to_b4_schema_v500(ts20: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    """Plan-B.7 (#902): 100% Exact GPU adapter from `v6_o4_clean` `ts20` -> `B4` `v2` schema (`ch0..11`/`ch17..19` already bit-exact; recomputes `ch12..16` from `ch0` ONLY!)."""
    _b, l_seq, _c = ts20.shape
    dev = ts20.device
    n_val = (attn_mask > 0.5).sum(dim=-1, keepdim=True)
    idx = torch.arange(l_seq, device=dev).unsqueeze(0)
    v_sub = (idx >= 1) & (idx < (n_val - 1))
    vf = v_sub.to(dtype=ts20.dtype)
    out = ts20.clone()
    # ch12..16: B4 Order-1 ch0 kinematics (vel, acc, std5, ptp5, centered) strictly over valid sub-tokens
    ppl = ts20[:, :, 0] * vf
    vel = torch.zeros_like(ppl)
    if l_seq >= 2:
        v_prev = v_sub[:, :-1] & v_sub[:, 1:]
        vel[:, 1:] = torch.where(v_prev, ppl[:, 1:] - ppl[:, :-1], torch.zeros_like(ppl[:, 1:]))
    acc = torch.zeros_like(ppl)
    if l_seq >= 3:
        v_mid = v_sub[:, :-2] & v_sub[:, 1:-1] & v_sub[:, 2:]
        acc[:, 1:-1] = torch.where(v_mid, ppl[:, 2:] - 2.0 * ppl[:, 1:-1] + ppl[:, :-2], torch.zeros_like(ppl[:, 1:-1]))
    n_sub = (n_val - 2).clamp(min=1)
    max_g = max(0, l_seq - 1)
    c_idx = idx.clamp(min=1, max=max_g).minimum(n_sub.clamp(max=max_g))
    ws = [torch.gather(ppl, 1, (c_idx + off).clamp(min=1, max=max_g).minimum(n_sub.clamp(max=max_g))) for off in (-2, -1, 0, 1, 2)]
    w_stk = torch.stack(ws, dim=-1)
    w_mu = w_stk.mean(dim=-1)
    w_std = torch.sqrt(((w_stk - w_mu.unsqueeze(-1)) ** 2).mean(dim=-1).clamp(min=0.0))
    w_ptp = w_stk.max(dim=-1).values - w_stk.min(dim=-1).values
    has_ge2 = (n_sub >= 2).to(dtype=ts20.dtype)
    sub_mu = ppl.sum(dim=-1, keepdim=True) / n_sub.to(dtype=ts20.dtype)
    out[:, :, 12] = vel.clamp(-8.0, 8.0) * vf * has_ge2
    out[:, :, 13] = acc.clamp(-10.0, 10.0) * vf * (n_sub >= 3).to(dtype=ts20.dtype)
    out[:, :, 14] = w_std.clamp(0.0, 8.0) * vf * has_ge2
    out[:, :, 15] = w_ptp.clamp(0.0, 10.0) * vf * has_ge2
    out[:, :, 16] = (ppl - sub_mu).clamp(-8.0, 8.0) * vf
    return out


def _adapt_ts20_to_b6_schema_v500(
    ts20: torch.Tensor,
    attn_mask: torch.Tensor,
    b6_g9_ch48: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Plan-B.7 (#902 + [P1-OMNI-3]): 100% Exact GPU adapter from `v6_o4_clean` -> `B6` `v5_o4_g9_hangate` for `dual_b6_model` ONLY (`P1===0.0`)."""
    if b6_g9_ch48 is None:
        return ts20
    _b, l_seq, _c = ts20.shape
    dev = ts20.device
    g48 = b6_g9_ch48.to(device=dev, dtype=ts20.dtype, non_blocking=True)
    if g48.ndim != 2 or g48.shape[0] != _b or g48.shape[1] < 2:
        return ts20
    n_val = (attn_mask > 0.5).sum(dim=-1, keepdim=True)
    idx = torch.arange(l_seq, device=dev).unsqueeze(0)
    vf = ((idx >= 1) & (idx < (n_val - 1))).to(dtype=ts20.dtype)
    out = ts20.clone()
    out[:, :, 4] = g48[:, 0:1] * vf
    out[:, :, 8] = g48[:, 1:2] * vf
    return out


def _pgeo_logit_v500(z4: torch.Tensor, z6: torch.Tensor) -> torch.Tensor:
    """Plan-B.6e (#890/#893/#894): Exact overflow/underflow-free FP32 logit(sqrt(sigmoid(z4) * sigmoid(z6)))."""
    z4_f = z4.float().clamp(-30.0, 30.0)
    z6_f = z6.float().clamp(-30.0, 30.0)
    sp4 = F.softplus(-z4_f)
    sp6 = F.softplus(-z6_f)
    half_sp = 0.5 * (sp4 + sp6)
    lse3 = torch.logaddexp(torch.logaddexp(-z4_f, -z6_f), -(z4_f + z6_f))
    return half_sp - lse3 + torch.log1p(torch.exp(-half_sp))


def _ts20_for_dual_init_v500(
    ts20: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    legacy_b4: bool = False,
) -> torch.Tensor:
    """Plan-B.8.5 ([P0-NEON-B85-1]): Pass raw v6_o4_clean `ts20` to native B8 init; use Order-1 adapter only if --dual-init-legacy-b4."""
    return _adapt_ts20_to_b4_schema_v500(ts20, attn_mask) if legacy_b4 else ts20


def _compute_dual_basin_kd_loss_v500(
    out: Mapping[str, torch.Tensor],
    out_b4: Mapping[str, torch.Tensor],
    out_b6: Mapping[str, torch.Tensor],
    tb_l: Mapping[str, Any],
    *,
    include_gt_q3: bool = True,
    include_pr_kd: bool = True,
    pauc_bank: Optional[Any] = None,
    pauc_bank_w: float = 0.0,
    blend_pr_b4: bool = False,
    feat_cos_w: float = 0.0,
) -> torch.Tensor:
    """Plan-B.8.5 (#928-#932): Asymmetric 8T-Gated Dual-Basin KD across ALL 500K rows (B8+B6ad + pAUC bank + feat cos + Promo KD)."""
    z_ai = out["z_ai"].float()
    dev = z_ai.device
    z_b4 = out_b4["z_ai"].detach().float()
    z_b6 = out_b6["z_ai"].detach().float()
    lg3_stu = out["logit_ai_3"].float()
    lg3_b4 = out_b4["logit_ai_3"].detach().float()
    lg3_b6 = out_b6["logit_ai_3"].detach().float()

    y_ai = tb_l["y_ai"].to(dev, dtype=torch.float32, non_blocking=True)
    has_ai = tb_l.get("has_ai", (y_ai >= 0).float()).to(dev, dtype=torch.float32, non_blocking=True)
    is_soft = tb_l.get("is_soft_t2", torch.zeros_like(has_ai)).to(dev, dtype=torch.float32, non_blocking=True)
    is_q3 = tb_l.get("is_q3", torch.zeros_like(has_ai)).to(dev, dtype=torch.float32, non_blocking=True)
    has_br_ai = tb_l.get("has_bridge_ai", tb_l.get("has_bridge", torch.zeros_like(has_ai))).to(dev, dtype=torch.float32, non_blocking=True)
    t_ai_8t = tb_l.get("t_ai_4t", torch.zeros_like(has_ai)).to(dev, dtype=torch.float32, non_blocking=True)

    # [P0-NEON-3 / #930] External 8T-gated AI positives (incl. 8T-confirmed soft/hybrid >260c AI!) vs negatives/Q3/213K Promo rows
    pos_hard = (has_ai > 0.5) & (y_ai >= 0.5) & ((is_soft < 0.5) | (t_ai_8t > 0.0)) & ((has_br_ai < 0.5) | (t_ai_8t > -0.5))
    neg_clean = (has_ai > 0.5) & (y_ai < 0.5) & (is_soft < 0.5)

    # Branch A (~pos_hard, incl. all 213K has_ai==0 commercial Promo rows): z_pgeo + disagreement/Q3 veto!
    z_pgeo = _pgeo_logit_v500(z_b4, z_b6)
    neg_veto = neg_clean & (((z_b6 - z_b4).abs() > 1.0) | (is_q3 > 0.5))
    z_neg = torch.where(neg_veto, torch.minimum(z_pgeo, torch.minimum(z_b4, z_b6) + 0.20), z_pgeo)

    # Branch B (pos_hard): anti-g9[8] spike damper + 0.58*B8+0.42*B6ad + 0.16*pos_gate (0 upward pull if both teachers < 0!)
    z4_p = torch.minimum(z_b4, torch.maximum(z_b6 + 3.5, torch.full_like(z_b4, 3.8)))
    z6_p = torch.minimum(z_b6, torch.maximum(z_b4 + 3.5, torch.full_like(z_b6, 3.8)))
    z_max_p, z_min_p = torch.maximum(z4_p, z6_p), torch.minimum(z4_p, z6_p)
    pos_gate = torch.sigmoid((z_max_p - 0.25) / 0.50)
    z_pos = 0.58 * z4_p + 0.42 * z6_p + 0.16 * pos_gate * (z_max_p - z_min_p)
    z_dual = torch.where(pos_hard, z_pos, z_neg)

    # Branch-consistent shift-matched 3-way lg3_dual (0.000000 log-odds mismatch!)
    w4_neg = torch.sigmoid(F.softplus(z_b6.clamp(-30.0, 30.0)) - F.softplus(z_b4.clamp(-30.0, 30.0)))
    w4_pos = torch.where(z4_p >= z6_p, 0.58 + 0.16 * pos_gate, 0.58 - 0.16 * pos_gate)
    w4 = torch.where(pos_hard, w4_pos, w4_neg).unsqueeze(-1)
    lg3_mix = w4 * lg3_b4 + (1.0 - w4) * lg3_b6
    z_mix3 = torch.logsumexp(lg3_mix[:, 1:], dim=-1) - lg3_mix[:, 0] - _LN2
    lg3_dual = torch.cat([lg3_mix[:, :1], lg3_mix[:, 1:] + (z_dual - z_mix3).unsqueeze(-1)], dim=-1)

    # Asymmetric disagreement weighting: 4.0x on negative/Q3/Promo armor vs 1.75x on gated positive rescue!
    corridor_w = 1.0 + 1.5 * ((z_dual > -1.5) & (z_dual < 3.5)).float()
    dis_m = ((z_b6 - z_b4).abs() > 1.0).float()
    disagree_w = torch.where(pos_hard, 1.0 + 0.75 * dis_m * pos_gate, 1.0 + 3.0 * dis_m)
    l_hub = F.smooth_l1_loss(z_ai.clamp(-14.0, 14.0), z_dual.clamp(-14.0, 14.0), beta=0.35, reduction="none") * disagree_w
    l_cor = F.smooth_l1_loss(z_ai, z_dual, beta=0.8, reduction="none") * 2.0 * corridor_w * disagree_w
    l_bce = F.binary_cross_entropy_with_logits(z_ai / 2.0, torch.sigmoid(z_dual / 2.0), reduction="none") * 4.0 * disagree_w
    l_kl3 = _fp32_xlogy_kl(
        F.softmax(lg3_dual / 1.5, dim=-1),
        F.log_softmax(lg3_stu / 1.5, dim=-1),
    ) * 2.25
    l_dual_exact = (0.35 * l_hub + 0.25 * l_cor + 0.25 * l_bce + 0.15 * l_kl3).mean()

    # [P0-NEON-4 / B85] Stage-P1 Joint Promo KD (0.50*(0.5*B8+0.5*B6 or B6) + 0.20*GT/8T Promo; disabled in QAT via include_pr_kd=False!)
    l_pr_total = z_ai.new_tensor(0.0)
    if include_pr_kd:
        if blend_pr_b4 and ("z_pr" in out_b4):
            z_pr_tgt = 0.50 * out_b4["z_pr"].detach().float() + 0.50 * out_b6["z_pr"].detach().float()
        else:
            z_pr_tgt = out_b6["z_pr"].detach().float()
        l_pr_b6 = F.smooth_l1_loss(out["z_pr"].float(), z_pr_tgt, beta=0.4)
        if "logit_pr_3" in out and "logit_pr_3" in out_b6:
            if blend_pr_b4 and ("logit_pr_3" in out_b4):
                lg3_pr_tgt = 0.50 * out_b4["logit_pr_3"].detach().float() + 0.50 * out_b6["logit_pr_3"].detach().float()
            else:
                lg3_pr_tgt = out_b6["logit_pr_3"].detach().float()
            l_pr_b6 = l_pr_b6 + 0.35 * (
                _fp32_xlogy_kl(
                    F.softmax(lg3_pr_tgt / 1.5, dim=-1),
                    F.log_softmax(out["logit_pr_3"].float() / 1.5, dim=-1),
                ).mean()
                * 2.25
            )
        l_pr_gt_8t = z_ai.new_tensor(0.0)
        if "logit_pr_3" in out and "y_pr" in tb_l:
            y_pr_raw = tb_l["y_pr"].to(dev, non_blocking=True)
            y_pr_i = y_pr_raw.long().clamp(0, 2)
            y_promo_int = tb_l["y_promo"].to(dev, dtype=torch.long, non_blocking=True).clamp(0, 2) if "y_promo" in tb_l else y_pr_i
            y_pr_bin = ((y_promo_int > 0) | (y_pr_raw.float() > 0.5)).float()
            has_pr = tb_l.get("has_pr", (y_pr_raw.float() >= 0.0).float()).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            sw_p = tb_l.get("sample_weight", torch.ones_like(has_pr)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.1, 10.0)
            lp_f = out["logit_pr_3"].float()
            l_pr_ce_v = F.cross_entropy(lp_f, y_promo_int, label_smoothing=0.01, reduction="none")
            w_pr_c = sw_p * has_pr * (1.0 + 1.8 * y_pr_bin)
            l_pr_ce = (l_pr_ce_v * w_pr_c).sum() / w_pr_c.sum().clamp_min(1.0)
            l_kd_pr_8t = z_ai.new_tensor(0.0)
            if "t_pr_4t" in tb_l:
                has_br_pr = tb_l.get("has_bridge_pr", tb_l.get("has_bridge", torch.zeros_like(has_pr))).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
                t_pr_8t = tb_l["t_pr_4t"].to(dev, dtype=torch.float32, non_blocking=True).clamp(-12.0, 12.0)
                ev_w_pr = _evidential_teacher_weight_v510(tb_l.get("t_ev_var_pr", torch.zeros_like(has_pr)).to(dev, non_blocking=True))
                z_pr_bin = (out["z_pr"].float() + _LN2).clamp(-14.0, 14.0)
                p_t4_pr = torch.sigmoid(t_pr_8t / 1.5)
                ent_t4_pr = -(torch.special.xlogy(p_t4_pr, p_t4_pr.clamp_min(1e-7)) + torch.special.xlogy(1.0 - p_t4_pr, (1.0 - p_t4_pr).clamp_min(1e-7)))
                kl_4t_pr = (F.binary_cross_entropy_with_logits(z_pr_bin / 1.5, p_t4_pr, reduction="none") - ent_t4_pr).clamp_min(0.0) * 2.25
                w_4t_pr = has_br_pr * has_pr * ev_w_pr * sw_p
                l_kd_pr_8t = (kl_4t_pr * w_4t_pr).sum() / w_4t_pr.sum().clamp_min(1.0)
            l_pr_gt_8t = l_pr_ce + 0.50 * l_kd_pr_8t
        l_pr_total = 0.50 * l_pr_b6 + 0.20 * l_pr_gt_8t

    # Asymmetric token-level span KD (0.12): pgeo on ~pos_hard (0 OOD/D2 focal FP!), damped max-tilt on pos_hard (transfers B6 A3!)
    l_span_dual = z_ai.new_tensor(0.0)
    if "z_span" in out and "z_span" in out_b4 and "z_span" in out_b6 and "attn_mask" in tb_l:
        am_sp = tb_l["attn_mask"].to(dev, dtype=torch.float32, non_blocking=True)
        sp4 = out_b4["z_span"].detach().float()
        sp6 = out_b6["z_span"].detach().float()
        sp_neg = _pgeo_logit_v500(sp4, sp6)
        sp4_p = torch.minimum(sp4, torch.maximum(sp6 + 3.5, torch.full_like(sp4, 3.8)))
        sp6_p = torch.minimum(sp6, torch.maximum(sp4 + 3.5, torch.full_like(sp6, 3.8)))
        sp_pos = 0.58 * sp4_p + 0.42 * sp6_p + 0.16 * pos_gate.unsqueeze(-1) * (torch.maximum(sp4_p, sp6_p) - torch.minimum(sp4_p, sp6_p))
        z_sp_t = torch.where(pos_hard.unsqueeze(-1), sp_pos, sp_neg)
        l_span_dual = (F.smooth_l1_loss(out["z_span"].float(), z_sp_t, beta=0.5, reduction="none") * am_sp).sum() / am_sp.sum().clamp(min=1.0)

    # Plan-B.8.5 ([P0-TRAIN-B85-2]): Live 16K-bank TopPush pAUC in _LN2-aligned log-odds + same-manifold feature cosine anchor!
    l_pauc_d = z_ai.new_tensor(0.0)
    if pauc_bank_w > 0.0 and pauc_bank is not None and hasattr(pauc_bank, "compute_loss"):
        z_ai_bin_d = (z_ai + _LN2).clamp(-14.0, 14.0)
        y_bin_d = (y_ai >= 0.5).float()
        is_hu_d = tb_l.get("is_hu_clean", (y_ai < 0.5).float()).to(dev, dtype=torch.float32, non_blocking=True)
        hu_bank_d = neg_clean & (is_q3 < 0.5) & (is_hu_d > 0.5) & ((has_br_ai < 0.5) | (t_ai_8t < 0.65))
        l_pauc_d = pauc_bank.compute_loss(z_ai_bin_d, y_bin_d, hu_bank_d, ai_valid_mask=(has_ai > 0.5) & (is_soft < 0.5))
    l_feat_d = z_ai.new_tensor(0.0)
    if feat_cos_w > 0.0 and "h_last_pool" in out and "h_last_pool" in out_b4 and "h_last_pool" in out_b6:
        h_t_d = F.normalize(
            0.55 * F.normalize(out_b4["h_last_pool"].detach().float(), dim=-1)
            + 0.45 * F.normalize(out_b6["h_last_pool"].detach().float(), dim=-1),
            dim=-1,
        )
        l_feat_d = (1.0 - F.cosine_similarity(out["h_last_pool"].float(), h_t_d, dim=-1)).mean()

    l_base_d = l_dual_exact + l_pr_total + 0.12 * l_span_dual + float(pauc_bank_w) * l_pauc_d + float(feat_cos_w) * l_feat_d
    if not include_gt_q3:
        return l_base_d

    # Pure teacher AI KD (l_gt_bce = 0.0 -> zero noisy hard-label overfitting!) + gentle Q3 ceiling cap (> +0.10)
    q3_m = (has_ai > 0.5) & (is_q3 > 0.5) & (y_ai < 0.5)
    l_q3_cap = (F.relu(z_ai - 0.10) ** 2)[q3_m].mean() if bool(q3_m.any()) else z_ai.new_tensor(0.0)
    return l_base_d + 0.08 * l_q3_cap


# ---------------------------------------------------------------------------
# 5. Losses (`L1` `hu_nonq3`-only TopPush pAUC, 4T Rank-KD, Span/JEPA, Omni Loss)
# ---------------------------------------------------------------------------

def _hu_nonq3_toppush_pauc(
    z_ai: torch.Tensor,
    y_ai: torch.Tensor,
    is_q3: torch.Tensor,
    *,
    bank: Optional[torch.Tensor] = None,
    margin: float = 2.6,
    top_q: float = 0.10,
    k_min: int = 4,
    k_max: Optional[int] = None,
    bank_only: bool = False,
    is_soft_t2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync branchless L1-compliant TopPush pAUC strictly on non-soft `hu_nonq3` rows."""
    z_f = z_ai.float().clamp(-10.0, 10.0).reshape(-1)
    y_r = y_ai.reshape(-1)
    q3_r = is_q3.reshape(-1)
    not_soft = (is_soft_t2.reshape(-1) < 0.5) if is_soft_t2 is not None else torch.ones_like(y_r, dtype=torch.bool)
    pos_m = (y_r >= 0.5) & not_soft
    neg_m = (y_r < 0.5) & (q3_r < 0.5) & not_soft
    neg_fill = z_f.new_full((), -1e4)
    if bank_only:
        if bank is None or bank.numel() == 0:
            return z_ai.new_tensor(0.0)
        z_neg = bank.detach().float().reshape(-1).clamp(-1e4, 10.0)
    else:
        z_neg = torch.where(neg_m, z_f, neg_fill)
        if bank is not None and bank.numel() > 0:
            z_neg = torch.cat([z_neg, bank.detach().float().reshape(-1).clamp(-1e4, 10.0)], dim=0)
    n_tot = int(z_neg.numel())
    if n_tot == 0:
        return z_ai.new_tensor(0.0)
    k_est = max(int(k_min), int(round(n_tot * float(top_q))))
    if k_max is not None:
        k_est = min(k_est, int(k_max))
    k = max(1, min(n_tot, k_est))
    z_top = torch.topk(z_neg, k=k).values
    top_valid = (z_top > -500.0).float()
    pair_w = pos_m.float()[:, None] * top_valid[None, :]
    diff = z_f[:, None] - z_top[None, :]
    return (F.softplus(float(margin) - diff) * pair_w).sum() / pair_w.sum().clamp_min(1.0)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    tgt = targets.float()
    w = weights.float()
    inter = (probs * tgt * w).sum(dim=-1)
    denom = ((probs + tgt) * w).sum(dim=-1).clamp_min(1e-5)
    has_pos = ((tgt * w).sum(dim=-1) > 0.5).float()
    per_dice = (1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)) * has_pos
    return per_dice.sum() / has_pos.sum().clamp_min(1.0)


def _fp32_xlogy_kl(p_tgt: torch.Tensor, log_p_stu: torch.Tensor) -> torch.Tensor:
    """Strict FP32 `xlogy` KL divergence (avoids FP16 log underflow)."""
    p = p_tgt.float().clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (torch.special.xlogy(p, p.clamp_min(1e-12)) - p * log_p_stu.float()).sum(dim=-1)


def _fp32_jsd_3c(p_a: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
    """Normalized `ln(3)` Jensen-Shannon divergence in strict FP32."""
    pa = p_a.float().clamp_min(1e-7)
    pb = p_b.float().clamp_min(1e-7)
    m = 0.5 * (pa + pb)
    js = 0.5 * (_fp32_xlogy_kl(pa, torch.log(m)) + _fp32_xlogy_kl(pb, torch.log(m)))
    return js / math.log(3.0)


def _st_raw_to_probs3(
    raw: torch.Tensor,
    temp: float = 1.25,
    has_3c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convert super-teacher raw logit(s) to 3-class probs via `sigmoid(raw/T)` (1D) or `softmax(raw/T)` (3D)."""
    t_eff = max(1e-3, float(temp))
    r = raw.float().clamp(-16.0, 16.0) / t_eff
    if r.ndim == 1:
        s = torch.sigmoid(r)
        return torch.stack([1.0 - s, s * 0.5, s * 0.5], dim=-1)
    if r.ndim == 2 and int(r.shape[-1]) == 3:
        p3 = F.softmax(r, dim=-1)
        if has_3c is not None:
            # Scalar rows promoted by collate_text_v500 have [0.0, s - ln(2), s - ln(2)]
            raw_s = raw[:, 1].float() + math.log(2.0)
            s1 = torch.sigmoid(raw_s.clamp(-16.0, 16.0) / t_eff)
            p1 = torch.stack([1.0 - s1, s1 * 0.5, s1 * 0.5], dim=-1)
            return torch.where((has_3c.to(r.device, dtype=torch.float32) > 0.5).unsqueeze(-1), p3, p1)
        return p3
    s = torch.sigmoid(r.reshape(-1))
    return torch.stack([1.0 - s, s * 0.5, s * 0.5], dim=-1)


def _calibrate_st_temp_v500(
    t_cal_eval: Sequence[Mapping[str, Any]],
    candidates: Sequence[float] = (1.0, 1.25, 1.5, 2.0),
) -> Tuple[float, Dict[str, Any]]:
    """Sweep super-teacher logit temperature `T ∈ {1.0, 1.25, 1.5, 2.0}` by NLL strictly on quarantined `t_ft`."""
    ta_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    h3_list: List[torch.Tensor] = []
    has_any_3c = False
    for b in t_cal_eval:
        if "t_ai_s012" not in b:
            continue
        hs = b.get("has_st")
        ha = b.get("has_ai")
        y_raw = b["y_ai"]
        if hs is None:
            continue
        m = (hs.float() > 0.5) & ((ha.float() > 0.5) if ha is not None else (y_raw >= 0))
        if not bool(m.any()):
            continue
        ta = b["t_ai_s012"][m].float().cpu()
        yy = (y_raw[m].float().cpu() > 0.5).float()
        ta_list.append(ta)
        y_list.append(yy)
        if "has_st_3class" in b and ta.ndim == 2:
            has_any_3c = True
            h3_list.append(b["has_st_3class"][m].float().cpu())
        elif ta.ndim == 2:
            has_any_3c = True
            h3_list.append(torch.ones((ta.shape[0],), dtype=torch.float32))
        else:
            h3_list.append(torch.zeros((ta.shape[0],), dtype=torch.float32))
    if not ta_list:
        return 1.25, {"best_temp": 1.25, "n_st_rows": 0, "nll_by_temp": {}, "reason": "no_st_rows_on_cal_fit"}
    # Normalize shapes across batches (handle mixed 1D/2D matching collate_text_v500: [0, t - ln2, t - ln2])
    if has_any_3c:
        ln2 = math.log(2.0)
        ta_norm = [
            t if t.ndim == 2 else torch.stack([torch.zeros_like(t), t - ln2, t - ln2], dim=-1)
            for t in ta_list
        ]
        ta_all = torch.cat(ta_norm, dim=0)
        h3_all: Optional[torch.Tensor] = torch.cat(h3_list, dim=0)
    else:
        ta_all = torch.cat([t.reshape(-1) for t in ta_list], dim=0)
        h3_all = None
    y_all = torch.cat(y_list, dim=0)
    if int(y_all.numel()) < 16:
        return 1.25, {"best_temp": 1.25, "n_st_rows": int(y_all.numel()), "nll_by_temp": {}, "reason": "too_few_st_rows"}
    nll_map: Dict[str, float] = {}
    best_t = 1.25
    best_nll = float("inf")
    for cand_t in candidates:
        probs3 = _st_raw_to_probs3(ta_all, temp=float(cand_t), has_3c=h3_all)
        p_pos = (probs3[:, 1] + probs3[:, 2]).clamp(1e-6, 1.0 - 1e-6)
        nll = float(F.binary_cross_entropy(p_pos, y_all).item())
        nll_map[f"{float(cand_t):.2f}"] = round(nll, 6)
        if math.isfinite(nll) and nll < best_nll:
            best_nll = nll
            best_t = float(cand_t)
    return best_t, {"best_temp": best_t, "n_st_rows": int(y_all.numel()), "nll_by_temp": nll_map, "best_nll": round(best_nll, 6)}


_LN2: float = math.log(2.0)


def _gram_and_resim_loss_v500(
    z_s: torch.Tensor,
    e_t: torch.Tensor,
    has_emb: torch.Tensor,
    *,
    margin: float = 0.015,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native G01-pure Bhattarai'25 Normalized Gram Frobenius + Jasper/Stella'24 Relative Similarity Ranking Loss."""
    m = has_emb.reshape(-1) > 0.5
    if int(m.sum().item()) < 6:
        z0 = z_s.new_tensor(0.0)
        return z0, z0
    zs = F.normalize(z_s[m].float(), dim=-1, eps=1e-6)
    et = F.normalize(e_t[m].float(), dim=-1, eps=1e-6)
    g_s = zs @ zs.transpose(0, 1)
    g_t = (et @ et.transpose(0, 1)).detach()
    l_gram = F.mse_loss(g_s, g_t)
    B = int(zs.shape[0])
    eye = torch.eye(B, device=zs.device, dtype=torch.bool)
    gt_flat = g_t[~eye]
    gs_flat = g_s[~eye]
    m_len = int(gt_flat.numel())
    if m_len < 2:
        return l_gram, zs.new_tensor(0.0)
    n_pairs = min(2048, m_len)
    idx1 = torch.randint(0, m_len, (n_pairs,), device=zs.device)
    idx2 = torch.randint(0, m_len, (n_pairs,), device=zs.device)
    diff_t = gt_flat[idx1] - gt_flat[idx2]
    valid = diff_t > 0.05
    if bool(valid.any()):
        l_resim = F.relu(gs_flat[idx2[valid]] - gs_flat[idx1[valid]] + float(margin)).mean()
    else:
        l_resim = zs.new_tensor(0.0)
    return l_gram, l_resim


def _rld_multiclass_kd_v500(
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    temp: float = 2.0,
) -> torch.Tensor:
    """Native G01-pure RLD (ICCV 2025) for C=8 subtype head using FP32 `_fp32_xlogy_kl` (never `kl_div`)."""
    m = valid_mask.reshape(-1) > 0.5
    if int(m.sum().item()) < 4:
        return logits_s.new_tensor(0.0)
    ls = logits_s[m].float()
    lt = logits_t[m].float().clamp(-20.0, 20.0)
    C = int(ls.shape[-1])
    y_idx = targets[m].long().clamp(0, C - 1).unsqueeze(1)
    z_y_t = lt.gather(1, y_idx)
    wrong_ge = lt >= z_y_t
    wrong_ge.scatter_(1, y_idx, False)
    zt_ref = lt.masked_fill(wrong_ge, -1e4)
    t_f = max(0.5, float(temp))
    p_t = F.softmax(zt_ref / t_f, dim=-1)
    log_p_s = F.log_softmax(ls / t_f, dim=-1)
    return _fp32_xlogy_kl(p_t, log_p_s).mean() * (t_f * t_f)


def _detective_multilevel_contrastive_v500(
    emb: torch.Tensor,
    y_sub8: torch.Tensor,
    y_ai_bin: torch.Tensor,
    *,
    temp: float = 0.14,
) -> torch.Tensor:
    """Native G01-pure DeTeCtive (NeurIPS 2024) 2-level hierarchical SupCon loss on L2-normalized emb128."""
    valid = (y_sub8.reshape(-1) != 7) & (y_sub8.reshape(-1) >= 0)
    if int(valid.sum().item()) < 8:
        return emb.new_tensor(0.0)
    z = F.normalize(emb[valid].float(), dim=-1, eps=1e-6)
    s8 = y_sub8.reshape(-1)[valid].long()
    yb = y_ai_bin.reshape(-1)[valid].long()
    B = int(z.shape[0])
    sim = (z @ z.transpose(0, 1)) / max(0.02, float(temp))
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim_masked = sim.masked_fill(eye, -1e4)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    loss_total = emb.new_tensor(0.0)
    m1 = (s8.unsqueeze(0) == s8.unsqueeze(1)) & (~eye)
    cnt1 = m1.sum(dim=1)
    has1 = cnt1 > 0
    if bool(has1.any()):
        l1 = -(log_prob[has1] * m1[has1].float()).sum(dim=1) / cnt1[has1].float()
        loss_total = loss_total + 0.65 * l1.mean()
    m2 = (yb.unsqueeze(0) == yb.unsqueeze(1)) & (~eye)
    cnt2 = m2.sum(dim=1)
    has2 = cnt2 > 0
    if bool(has2.any()):
        l2 = -(log_prob[has2] * m2[has2].float()).sum(dim=1) / cnt2[has2].float()
        loss_total = loss_total + 0.35 * l2.mean()
    return loss_total


def _unbiased_hsic_linear_v500(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Centered linear cross-covariance proxy for conditional AI/Promo HSIC (mini-batch safe, zero NaN)."""
    if int(u.shape[0]) < 6 or int(v.shape[0]) < 6:
        return u.new_tensor(0.0)
    u_c = u.float() - u.float().mean(dim=0, keepdim=True)
    v_c = v.float() - v.float().mean(dim=0, keepdim=True)
    u_n = F.normalize(u_c, dim=-1, eps=1e-6)
    v_n = F.normalize(v_c, dim=-1, eps=1e-6)
    cov = (u_n.transpose(0, 1) @ v_n) / float(u.shape[0])
    return (cov * cov).mean()


class PromoHardNegQueueV500:
    """Rolling detached 1024-slot FIFO Promo negative logit queue in `z_pr_bin = z_pr + ln(2)` space."""

    def __init__(self, cap: int = 1024, device: Optional[torch.device] = None):
        self.cap = max(32, int(cap))
        self.device = device
        self._buf = torch.empty((0,), dtype=torch.float32, device=device)

    def get_bank(self, device: torch.device) -> Optional[torch.Tensor]:
        if int(self._buf.numel()) == 0:
            return None
        if self._buf.device != device:
            self._buf = self._buf.to(device)
        return self._buf

    @torch.no_grad()
    def push(self, z_pr_bin: torch.Tensor, clean_neg_mask: torch.Tensor) -> None:
        m = clean_neg_mask.reshape(-1) > 0.5
        if not bool(m.any()):
            return
        vals = z_pr_bin.detach().float().reshape(-1)[m].clamp(-12.0, 10.0)
        if int(self._buf.numel()) == 0:
            self._buf = vals[-self.cap :].clone()
        else:
            if self._buf.device != vals.device:
                self._buf = self._buf.to(vals.device)
            cat = torch.cat([self._buf, vals], dim=0)
            self._buf = cat[-self.cap :].clone()

    def clone(self) -> "PromoHardNegQueueV500":
        q = PromoHardNegQueueV500(cap=self.cap, device=self.device)
        q._buf = self._buf.clone()
        return q


def _select_stratified_e1_indices_v500(batch: Mapping[str, Any], k_e1: int) -> Optional[torch.Tensor]:
    """Select stratified `k_e1` indices (`~50% AI + 50% HU`) for fast E1 perturbation consistency."""
    y_t = batch.get("y_ai")
    if not isinstance(y_t, torch.Tensor):
        return None
    B = int(y_t.shape[0])
    k = int(k_e1)
    if k <= 0 or k >= B:
        return None
    y_flat = y_t.detach().cpu().float().reshape(-1)
    pos_idx = torch.nonzero(y_flat > 0.5, as_tuple=False).reshape(-1)
    neg_idx = torch.nonzero(y_flat <= 0.5, as_tuple=False).reshape(-1)
    k_pos = min(int(pos_idx.numel()), k // 2)
    k_neg = min(int(neg_idx.numel()), k - k_pos)
    rem = k - k_pos - k_neg
    if rem > 0:
        if int(pos_idx.numel()) - k_pos >= rem:
            k_pos += rem
        elif int(neg_idx.numel()) - k_neg >= rem:
            k_neg += rem
    parts: List[torch.Tensor] = []
    if k_pos > 0:
        perm_p = torch.randperm(int(pos_idx.numel()))[:k_pos]
        parts.append(pos_idx[perm_p])
    if k_neg > 0:
        perm_n = torch.randperm(int(neg_idx.numel()))[:k_neg]
        parts.append(neg_idx[perm_n])
    if not parts:
        return torch.arange(min(B, k), dtype=torch.long)
    return torch.cat(parts, dim=0).sort().values


def _compute_cf_pair_loss_v500(
    model: MeguvizOmniV500Model,
    cb: Mapping[str, Any],
    device: torch.device,
    *,
    margin_ai: float = 2.2,
    margin_pr: float = 1.5,
    promo_only: bool = False,
) -> torch.Tensor:
    """Axis-routed pairwise counterfactual margin + 0.45*BCE loss in aligned `z_bin = z + ln(2)` space (`_LN2` Site 2)."""
    hu_key = "human_token_ids" if "human_token_ids" in cb else ("hu_token_ids" if "hu_token_ids" in cb else None)
    if "ai_token_ids" in cb and hu_key is not None:
        hu_pref = "human_" if hu_key.startswith("human_") else "hu_"
        ai_ids, ai_msk, ai_eg, ai_s20, _ = _trim_text_batch_leff_v500(
            cb["ai_token_ids"], cb["ai_attn_mask"], cb["ai_eg_ids"], cb["ai_tok_side20"]
        )
        hu_ids, hu_msk, hu_eg, hu_s20, _ = _trim_text_batch_leff_v500(
            cb[f"{hu_pref}token_ids"], cb[f"{hu_pref}attn_mask"], cb[f"{hu_pref}eg_ids"], cb[f"{hu_pref}tok_side20"]
        )
        out_ai = model.forward_text(
            ai_ids.to(device, dtype=torch.int32, non_blocking=True),
            ai_msk.to(device, dtype=torch.float32, non_blocking=True),
            ai_eg.to(device, dtype=torch.int32, non_blocking=True),
            ai_s20.to(device, dtype=torch.float32, non_blocking=True),
        )
        out_hu = model.forward_text(
            hu_ids.to(device, dtype=torch.int32, non_blocking=True),
            hu_msk.to(device, dtype=torch.float32, non_blocking=True),
            hu_eg.to(device, dtype=torch.int32, non_blocking=True),
            hu_s20.to(device, dtype=torch.float32, non_blocking=True),
        )
        B = int(out_ai["z_ai"].shape[0])
        pw = cb.get("pair_weight", torch.ones((B,), dtype=torch.float32)).to(device, dtype=torch.float32, non_blocking=True).clamp(0.1, 10.0)
        if "target_axis_id" in cb and isinstance(cb["target_axis_id"], torch.Tensor):
            ax_id = cb["target_axis_id"].to(device, dtype=torch.long, non_blocking=True).reshape(-1)
        else:
            axis_raw = cb.get("target_axis", cb.get("is_promo_axis"))
            if isinstance(axis_raw, torch.Tensor):
                ax_id = axis_raw.to(device, dtype=torch.long, non_blocking=True).reshape(-1)
            elif isinstance(axis_raw, (list, tuple)):
                ax_vals: List[int] = []
                for a in axis_raw:
                    al = str(a).strip().lower()
                    if al in ("both", "ai_promo", "all", "2"):
                        ax_vals.append(2)
                    elif "pr" in al or al == "1":
                        ax_vals.append(1)
                    else:
                        ax_vals.append(0)
                ax_id = torch.tensor(ax_vals, device=device, dtype=torch.long)
            else:
                ax_id = torch.zeros((B,), device=device, dtype=torch.long)
        # `_LN2` Site 2: shift binary log-odds by +ln(2) so 0.45*BCE aligns with 0.0-centered log(P_pos/P_0)!
        za_p = (out_ai["z_ai"].float() + _LN2).clamp(-12.0, 12.0)
        za_n = (out_hu["z_ai"].float() + _LN2).clamp(-12.0, 12.0)
        zp_p = (out_ai["z_pr"].float() + _LN2).clamp(-12.0, 12.0)
        zp_n = (out_hu["z_pr"].float() + _LN2).clamp(-12.0, 12.0)
        l_ai_bce = 0.5 * (F.softplus(-za_p) + F.softplus(za_n))
        l_pr_bce = 0.5 * (F.softplus(-zp_p) + F.softplus(zp_n))
        l_ai_p = F.softplus(float(margin_ai) - (za_p - za_n)) + 0.45 * l_ai_bce
        l_pr_p = F.softplus(float(margin_pr) - (zp_p - zp_n)) + 0.45 * l_pr_bce
        if promo_only:
            pr_mask_cf = ((ax_id == 1) | (ax_id == 2)).float() * pw
            return (l_pr_p * pr_mask_cf).sum() / pr_mask_cf.sum().clamp_min(1.0)
        loss_vec = torch.where(
            ax_id == 2,
            0.5 * (l_ai_p + l_pr_p),
            torch.where(ax_id == 1, l_pr_p, l_ai_p),
        )
        return (loss_vec * pw).sum() / pw.sum().clamp_min(1.0)
    # Legacy single-sided CF fallback (aligned by +ln(2))
    cf_out = model.forward_text(
        cb["token_ids"].to(device, dtype=torch.int32),
        cb["attn_mask"].to(device, dtype=torch.float32),
        cb["eg_ids"].to(device, dtype=torch.int32),
        cb["tok_side20"].to(device, dtype=torch.float32),
    )
    cf_y = (cb["y_ai"].to(device) > 0).float()
    cf_sgn = torch.where(cf_y > 0.5, torch.ones_like(cf_y), -torch.ones_like(cf_y))
    return F.softplus(0.5 - cf_sgn * (cf_out["z_ai"].float() + _LN2)).mean()


def _pairwise_rank_kd_v500(
    z_stu: torch.Tensor,
    t_val: torch.Tensor,
    pos_m: torch.Tensor,
    neg_m: torch.Tensor,
    ev_w: torch.Tensor,
    *,
    dt_min: float = 0.50,
    top_q: float = 0.12,
    k_min: int = 4,
    k_max: int = 16,
) -> torch.Tensor:
    """Zero-sync L1-compliant Pos-vs-TopK-Neg capped Rank-KD (`smooth_l1(min(ds, dt), dt)`, 0 Q3 pullback!)."""
    z_f = z_stu.float().clamp(-12.0, 12.0).reshape(-1)
    t_f = t_val.float().clamp(-12.0, 12.0).reshape(-1)
    pm = (pos_m.reshape(-1) > 0.5)
    nm = (neg_m.reshape(-1) > 0.5)
    ew = ev_w.float().reshape(-1).clamp(0.1, 2.0)
    n_tot = int(z_f.numel())
    if n_tot < 2:
        return z_stu.new_tensor(0.0)
    # Branchless Top-K hardest negatives (scored by student+teacher blend) so Q3/T2_soft are NEVER paired upward!
    neg_score = torch.where(nm, 0.5 * (z_f.detach() + t_f), z_f.new_full((), -1e4))
    k = max(1, min(n_tot, max(int(k_min), min(int(k_max), int(round(n_tot * float(top_q)))))))
    top_idx = torch.topk(neg_score, k=k).indices
    neg_ok = nm[top_idx]
    z_neg = z_f[top_idx]
    t_neg = t_f[top_idx]
    ew_neg = ew[top_idx]
    dt = (t_f[:, None] - t_neg[None, :]).clamp(-16.0, 16.0)
    ds = (z_f[:, None] - z_neg[None, :]).clamp(-16.0, 16.0)
    pair_ok = pm[:, None] & neg_ok[None, :] & (dt > float(dt_min))
    pw = pair_ok.float() * (ew[:, None] * ew_neg[None, :])
    dt_tgt = dt.clamp(float(dt_min), 6.0)
    # Capped smooth_l1: exact 0.0 gradient once student margin ds >= teacher margin dt_tgt!
    l_pair = F.smooth_l1_loss(torch.minimum(ds, dt_tgt), dt_tgt, beta=1.0, reduction="none")
    return (l_pair * pw).sum() / pw.sum().clamp_min(1.0)


def _compute_extreme_tail_loss_v500(
    z_ai: torch.Tensor,
    y_pos_hard: torch.Tensor,
    neg_clean_m: torch.Tensor,
    has_bridge: torch.Tensor,
    t_ai_4t: torch.Tensor,
    *,
    k_ext: int = 2,
    margin: float = 3.1,
) -> torch.Tensor:
    """Zero-sync in-batch v3.2.0 Sovereign Extreme Top-K Hard-Human Tail Margin + Teacher Margin-KD + Clean-Human Cap."""
    z_f = z_ai.float().clamp(-10.0, 10.0).reshape(-1)
    t_f = t_ai_4t.float().clamp(-10.0, 10.0).reshape(-1)
    pm = y_pos_hard.reshape(-1) > 0.5
    nm = neg_clean_m.reshape(-1) > 0.5
    hb = has_bridge.reshape(-1) > 0.5
    n_tot = int(z_f.numel())
    if n_tot < 2:
        return z_ai.new_tensor(0.0)
    k = max(1, min(int(k_ext), max(1, n_tot // 8)))
    neg_score = torch.where(nm, z_f, z_f.new_full((), -1e4))
    ext_idx = torch.topk(neg_score, k=k).indices
    ext_ok = nm[ext_idx]
    z_hu_ext = z_f[ext_idx]
    t_hu_ext = t_f[ext_idx]
    hb_h = hb[ext_idx] & ext_ok

    pair_ok = pm[:, None] & ext_ok[None, :]
    ds = (z_f[:, None] - z_hu_ext[None, :]).clamp(-10.0, 10.0)
    l_sep = (F.softplus(float(margin) - ds) * pair_ok.float()).sum() / pair_ok.float().sum().clamp_min(1.0)

    dt = (t_f[:, None] - t_hu_ext[None, :]).clamp(-10.0, 10.0)
    tkd_ok = (pm & hb)[:, None] & hb_h[None, :] & (dt > 0.75)
    dt_tgt = dt.clamp(0.75, 6.0)
    l_tkd_mat = F.smooth_l1_loss(torch.minimum(ds, dt_tgt), dt_tgt, beta=1.0, reduction="none")
    l_tkd = (l_tkd_mat * tkd_ok.float()).sum() / tkd_ok.float().sum().clamp_min(1.0)

    v_clean_h = hb_h & (t_hu_ext < -0.5)
    cap_vec = F.relu(z_hu_ext - t_hu_ext.clamp(-4.0, -0.5)).clamp(max=5.0) ** 2
    l_cap = (cap_vec * v_clean_h.float()).sum() / v_clean_h.float().sum().clamp_min(1.0)

    return 0.55 * l_sep + 0.30 * l_tkd + 0.15 * l_cap


def _compute_text_loss_v500(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pauc_bank: Optional[Any] = None,
    pauc_w: float = 0.30,
    e1_out: Optional[Mapping[str, torch.Tensor]] = None,
    e1_w: float = 0.20,
    e1_sub_idx: Optional[torch.Tensor] = None,
    st_temp: float = 1.25,
    sub8_logits: Optional[torch.Tensor] = None,
    aux_emb128: Optional[torch.Tensor] = None,
    aux_t1_logits: Optional[torch.Tensor] = None,
    promo_neg_queue: Optional[Any] = None,
    loss_overrides: Optional[Mapping[str, float]] = None,
    collect_metrics: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Unified Plan-B text loss (aligned `z_bin = z + ln(2)` across all binary terms, 5 restored v3.2.0 aux losses, 0 student PoE)."""
    ov = loss_overrides or {}
    dev = out["logit_ai_3"].device
    y_ai_raw = batch["y_ai"].to(dev, non_blocking=True)
    has_ai = batch.get("has_ai", (y_ai_raw >= 0).float()).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    y_ai = y_ai_raw.long().clamp(0, 2)
    y_ai_cls = batch["y_ai_cls"].to(dev, dtype=torch.long, non_blocking=True).clamp(0, 2) if "y_ai_cls" in batch else y_ai
    y_pr_raw = batch["y_pr"].to(dev, non_blocking=True)
    y_pr = y_pr_raw.long().clamp(0, 2)
    y_promo_int = batch["y_promo"].to(dev, dtype=torch.long, non_blocking=True).clamp(0, 2) if "y_promo" in batch else y_pr
    is_q2 = batch.get("is_q2", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    is_q3 = batch.get("is_q3", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    is_hu = batch.get("is_hu_clean", ((y_ai_raw == 0).float())).to(dev, dtype=torch.float32, non_blocking=True)
    has_quoted_ai = batch.get("has_quoted_ai", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    y_sub8 = batch.get("sub8_cls", batch.get("y_sub8", torch.full_like(y_ai, -1, dtype=torch.long))).to(dev, dtype=torch.long, non_blocking=True)
    sw = batch.get("sample_weight", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.1, 10.0)
    has_pr = batch.get("has_pr", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    has_st = batch.get("has_st", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    is_soft_t2 = batch.get("is_soft_t2", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True)

    la_f = out["logit_ai_3"].float()
    lp_f = out["logit_pr_3"].float()
    # `_LN2` Site 1: model emits z_raw = log(P_pos/P_0) - ln(2); align ALL binary log-odds losses to z_bin = z_raw + ln(2)!
    z_ai_bin = (out["z_ai"].float() + _LN2).clamp(-14.0, 14.0)
    z_pr_bin = (out["z_pr"].float() + _LN2).clamp(-14.0, 14.0)
    log_pa = F.log_softmax(la_f, dim=-1)
    log_pp = F.log_softmax(lp_f, dim=-1)
    pa = log_pa.exp()

    # 1. Primary AI sharp binary+3-class loss (0.5*BCE + 0.5*CE3(ls=0.0) removes ls=0.01 4.6-logit ceiling!)
    y_bin = ((y_ai > 0) | (y_ai_cls > 0)).float()
    l_ai_ce3 = F.cross_entropy(la_f, y_ai_cls, label_smoothing=0.0, reduction="none")
    l_ai_bce = F.binary_cross_entropy_with_logits(z_ai_bin, y_bin, reduction="none")
    l_ai_hard = 0.50 * l_ai_bce + 0.50 * l_ai_ce3
    if "y_ai_soft" in batch and batch["y_ai_soft"].ndim == 1 and batch["y_ai_soft"].shape[0] == y_ai.shape[0]:
        s_ai = batch["y_ai_soft"].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
        p_t2 = is_soft_t2 * 0.5
        p_tgt_ai = torch.stack([(1.0 - s_ai).clamp_min(0.0), (s_ai * (1.0 - p_t2)).clamp_min(0.0), (s_ai * p_t2).clamp_min(0.0)], dim=-1)
        p_tgt_ai = p_tgt_ai / p_tgt_ai.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        l_ai_soft = -(p_tgt_ai * log_pa).sum(dim=-1)
        is_truly_soft = (is_soft_t2 > 0.5) | ((s_ai > 1e-4) & (s_ai < (1.0 - 1e-4)))
        l_ai_vec = torch.where(is_truly_soft & (y_ai_cls != 2), l_ai_soft, l_ai_hard)
        s_ai_ref = s_ai
    else:
        l_ai_vec = l_ai_hard
        s_ai_ref = y_bin
    w_ai = sw * has_ai * (1.0 + 0.6 * is_q2 + 1.8 * is_q3) * torch.where(is_soft_t2 > 0.5, 0.85, 1.0)
    l_ai = (l_ai_vec * w_ai).sum() / w_ai.sum().clamp_min(1.0)

    # 2. Primary Promo 3-class loss (restores v3.2.0 2.8x positive Promo weighting `1.0 + 1.8 * y_pr_bin`!)
    y_pr_bin = ((y_promo_int > 0) | (y_pr_raw.float() > 0.5)).float()
    l_pr_hard = F.cross_entropy(lp_f, y_promo_int, label_smoothing=0.01, reduction="none")
    if y_pr_raw.is_floating_point() and y_pr_raw.ndim == 1:
        y_pr_f = y_pr_raw.float()
        p_pr = y_pr_f.clamp(0.0, 1.0)
        tgt_pr = torch.stack([1.0 - p_pr, p_pr * 0.5, p_pr * 0.5], dim=-1)
        l_pr_soft = -(tgt_pr * log_pp).sum(dim=-1)
        if "y_promo" in batch:
            row_soft_pr = (y_pr_f > 0.0) & (y_pr_f < 1.0) & (y_promo_int != 2)
        else:
            row_soft_pr = (y_pr_f >= 0.0) & (y_pr_f <= 1.0)
        l_pr_vec = torch.where(row_soft_pr, l_pr_soft, l_pr_hard)
    else:
        l_pr_vec = l_pr_hard
    w_pr = sw * has_pr * (1.0 + 1.8 * y_pr_bin)
    l_pr = (l_pr_vec * w_pr).sum() / w_pr.sum().clamp_min(1.0)

    # 3. 8-Teacher Evidential KD (`T=1.5 * 2.25` in aligned `z_bin` space + `t_agrees_t2 tol=0.18`, ZERO Q3 pullback!)
    has_bridge = batch.get("has_bridge", torch.zeros_like(has_ai)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    has_bridge_pr = batch.get("has_bridge_pr", has_bridge).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    t_ai_4t = batch.get("t_ai_4t", torch.zeros_like(z_ai_bin)).to(dev, dtype=torch.float32, non_blocking=True).clamp(-12.0, 12.0)
    t_pr_4t = batch.get("t_pr_4t", torch.zeros_like(z_pr_bin)).to(dev, dtype=torch.float32, non_blocking=True).clamp(-12.0, 12.0)
    ev_w_ai = _evidential_teacher_weight_v510(batch.get("t_ev_var_ai", torch.zeros_like(z_ai_bin)).to(dev, non_blocking=True))
    ev_w_pr = _evidential_teacher_weight_v510(batch.get("t_ev_var_pr", torch.zeros_like(z_pr_bin)).to(dev, non_blocking=True))

    t_p_ai_1 = torch.sigmoid(t_ai_4t)
    t_agrees_t0 = ((y_bin >= 0.5) & (t_ai_4t >= 0.0)) | ((y_bin < 0.5) & (t_ai_4t <= 0.0))
    t_agrees_t2 = (t_p_ai_1 - s_ai_ref).abs() <= 0.18
    t_valid_ai = torch.where(is_soft_t2 > 0.5, t_agrees_t2, t_agrees_t0).float() * has_bridge
    t_bce_ai = F.binary_cross_entropy_with_logits(t_ai_4t, s_ai_ref, reduction="none")
    s_bce_ai = F.binary_cross_entropy_with_logits(z_ai_bin.detach(), s_ai_ref, reduction="none")
    # L1 ow_gate: NEVER let teachers pull Q3 human-promo rows upward into AI FP!
    ow_gate_ai = torch.where(is_soft_t2 > 0.5, torch.ones_like(t_valid_ai), (t_bce_ai <= s_bce_ai + 0.35).float()) * t_valid_ai * (1.0 - is_q3)
    p_t4_ai = torch.sigmoid(t_ai_4t / 1.5)
    ent_t4_ai = -(torch.special.xlogy(p_t4_ai, p_t4_ai.clamp_min(1e-7)) + torch.special.xlogy(1.0 - p_t4_ai, (1.0 - p_t4_ai).clamp_min(1e-7)))
    kl_4t_ai = (F.binary_cross_entropy_with_logits(z_ai_bin / 1.5, p_t4_ai, reduction="none") - ent_t4_ai).clamp_min(0.0) * 2.25
    w_4t_ai = ow_gate_ai * has_ai * ev_w_ai * sw
    l_kd_4t_ai = (kl_4t_ai * w_4t_ai).sum() / w_4t_ai.sum().clamp_min(1.0)

    p_t4_pr = torch.sigmoid(t_pr_4t / 1.5)
    ent_t4_pr = -(torch.special.xlogy(p_t4_pr, p_t4_pr.clamp_min(1e-7)) + torch.special.xlogy(1.0 - p_t4_pr, (1.0 - p_t4_pr).clamp_min(1e-7)))
    kl_4t_pr = (F.binary_cross_entropy_with_logits(z_pr_bin / 1.5, p_t4_pr, reduction="none") - ent_t4_pr).clamp_min(0.0) * 2.25
    w_4t_pr = has_bridge_pr * has_pr * ev_w_pr * sw
    l_kd_4t_pr = (kl_4t_pr * w_4t_pr).sum() / w_4t_pr.sum().clamp_min(1.0)
    l_kd_4t = l_kd_4t_ai + 1.05 * l_kd_4t_pr

    # Fallback pure-teacher KL on rows without NPZ bridge (separate AI/Promo bridge gates; NEVER student PoE!)
    l_st_fb = l_ai.new_tensor(0.0)
    if "t_ai_s012" in batch:
        ta_raw = batch["t_ai_s012"].to(dev, dtype=torch.float32, non_blocking=True)
        has_3c_ai = batch["has_st_3class"].to(dev, dtype=torch.float32, non_blocking=True) if "has_st_3class" in batch else None
        p_ta = _st_raw_to_probs3(ta_raw, temp=st_temp, has_3c=has_3c_ai)
        w_st_ai = (1.0 - has_bridge) * has_ai * has_st * sw
        l_st_fb = (_fp32_xlogy_kl(p_ta, log_pa) * w_st_ai).sum() / w_st_ai.sum().clamp_min(1.0)
        if "t_pr_s012" in batch:
            tp_raw = batch["t_pr_s012"].to(dev, dtype=torch.float32, non_blocking=True)
            has_3c_pr = batch["has_st_pr_3class"].to(dev, dtype=torch.float32, non_blocking=True) if "has_st_pr_3class" in batch else has_3c_ai
            p_tp = _st_raw_to_probs3(tp_raw, temp=st_temp, has_3c=has_3c_pr)
            w_st_pr = (1.0 - has_bridge_pr) * has_pr * has_st * sw
            l_st_fb = l_st_fb + 0.50 * ((_fp32_xlogy_kl(p_tp, log_pp) * w_st_pr).sum() / w_st_pr.sum().clamp_min(1.0))

    # 4. Restored 5 v3.2.0 Trainer-Only Aux Losses (`0` shipped bytes, `0` G56 params!)
    # 4a. Subtype-8 CE + ICCV'25 RLD Multiclass KD
    l_sub8_ce = l_ai.new_tensor(0.0)
    l_sub8_rld = l_ai.new_tensor(0.0)
    if sub8_logits is not None:
        s8_f = sub8_logits.float()
        s8_valid = (y_sub8 >= 0) & (y_sub8 < int(s8_f.shape[-1]))
        if bool(s8_valid.any()):
            l_sub8_ce = F.cross_entropy(s8_f[s8_valid], y_sub8[s8_valid], label_smoothing=0.03)
        if "t_sub8_logits" in batch and "has_sub8_bridge" in batch:
            hs8 = batch["has_sub8_bridge"].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            t_s8_lg = batch["t_sub8_logits"].to(dev, dtype=torch.float32, non_blocking=True)
            rld_m = (hs8 > 0.5) & s8_valid
            l_sub8_rld = _rld_multiclass_kd_v500(s8_f, t_s8_lg, y_sub8.clamp(0, 7), rld_m.float(), temp=2.0)
        elif "t_sub8_3oof" in batch and "has_sub8_bridge" in batch:
            hs8 = batch["has_sub8_bridge"].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            p_s8 = batch["t_sub8_3oof"].to(dev, dtype=torch.float32, non_blocking=True)
            w_s8 = hs8 * sw
            l_sub8_rld = (_fp32_xlogy_kl(p_s8, F.log_softmax(s8_f, dim=-1)) * w_s8).sum() / w_s8.sum().clamp_min(1.0)

    # 4b. Normalized Gram + ReSim + Point-Wise Cosine Geometry KD + DeTeCtive 2-Level Hierarchical Contrastive (`emb128`)
    l_gram = l_ai.new_tensor(0.0)
    l_resim = l_ai.new_tensor(0.0)
    l_cos_emb = l_ai.new_tensor(0.0)
    l_con = l_ai.new_tensor(0.0)
    if aux_emb128 is not None:
        emb_s = F.normalize(aux_emb128.float(), dim=-1, eps=1e-6)
        if "t_emb128" in batch and "has_emb128" in batch:
            t_e128 = batch["t_emb128"].to(dev, dtype=torch.float32, non_blocking=True)
            h_e128 = batch["has_emb128"].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            l_gram, l_resim = _gram_and_resim_loss_v500(emb_s, t_e128, h_e128, margin=0.015)
            t_e128_n = F.normalize(t_e128, dim=-1, eps=1e-6)
            l_cos_emb = ((1.0 - (emb_s * t_e128_n).sum(dim=-1)) * h_e128).sum() / h_e128.sum().clamp_min(1.0)
        l_con = _detective_multilevel_contrastive_v500(emb_s, y_sub8, (y_bin >= 0.5).long(), temp=0.14)

    # 4c. Quadrant-Balanced Conditional Unbiased HSIC (`u_ai` vs `u_pr` conditioned on `y_bin ∈ {0, 1}`)
    l_hsic = l_ai.new_tensor(0.0)
    if "u_ai" in out and "u_pr" in out:
        u_ai_f = out["u_ai"].float()
        u_pr_f = out["u_pr"].float()
        m0_h = (is_soft_t2 < 0.5) & (y_bin < 0.5) & (has_ai > 0.5)
        m1_h = (is_soft_t2 < 0.5) & (y_bin >= 0.5) & (has_ai > 0.5)
        l_hsic = 0.5 * (
            _unbiased_hsic_linear_v500(u_ai_f[m0_h], u_pr_f[m0_h])
            + _unbiased_hsic_linear_v500(u_ai_f[m1_h], u_pr_f[m1_h])
        )

    # 4d. Tier-1 Meso-Exit Self-Distillation (`h_t1_pool -> [z_t1_ai, z_t1_pr]` in `z_bin` space)
    l_t1 = l_ai.new_tensor(0.0)
    if aux_t1_logits is not None and int(aux_t1_logits.shape[-1]) >= 2:
        zt1_ai = aux_t1_logits[:, 0].float()
        zt1_pr = aux_t1_logits[:, 1].float()
        l_t1_kd_ai = (F.smooth_l1_loss(zt1_ai.clamp(-7.0, 7.0), z_ai_bin.detach().clamp(-7.0, 7.0), reduction="none") * has_ai).sum() / has_ai.sum().clamp_min(1.0)
        l_t1_bce_ai = (F.binary_cross_entropy_with_logits(zt1_ai, s_ai_ref, reduction="none") * has_ai).sum() / has_ai.sum().clamp_min(1.0)
        l_t1_kd_pr = (F.smooth_l1_loss(zt1_pr.clamp(-7.0, 7.0), z_pr_bin.detach().clamp(-7.0, 7.0), reduction="none") * has_pr).sum() / has_pr.sum().clamp_min(1.0)
        l_t1 = l_t1_kd_ai + 0.45 * l_t1_bce_ai + 0.40 * l_t1_kd_pr

    # 5. Strict `is_soft_t2 < 0.5` & 3-tier teacher-guarded clean-human TopPush pAUC + Q3 Barrier + Extreme Tail + Logit-Norm Cap
    mislabeled_hu_m = (y_bin < 0.5) & (has_bridge > 0.5) & (t_ai_4t > 1.25)
    inelig_neg = (((y_bin < 0.5) & ((is_q3 > 0.5) | (is_hu < 0.5) | (has_ai < 0.5) | (is_soft_t2 > 0.5) | mislabeled_hu_m)) | (has_ai < 0.5)).float()
    y_pos_hard = y_bin * has_ai * (is_soft_t2 < 0.5).float()
    hu_nonq3_m = (y_bin < 0.5) & (has_ai > 0.5) & (is_q3 < 0.5) & (is_hu > 0.5) & (is_soft_t2 < 0.5) & (~mislabeled_hu_m)

    w_pauc_batch = float(ov.get("pauc_batch_w", pauc_w))
    w_pauc_bank = float(ov.get("pauc_bank_w", 0.0))
    w_ext_tail = float(ov.get("ext_tail_w", 0.16 if pauc_w > 0.0 else 0.0))
    w_q3 = float(ov.get("q3_w", 0.55))
    w_hu_tail = float(ov.get("hu_tail_w", 0.16 if pauc_w > 0.0 else 0.0))
    w_hu_cap = float(ov.get("hu_cap_w", 0.10 if pauc_w > 0.0 else 0.0))

    l_pauc_batch = (
        _hu_nonq3_toppush_pauc(z_ai_bin, y_pos_hard, inelig_neg, bank=None, margin=2.6, top_q=0.10, k_min=4, k_max=16, is_soft_t2=is_soft_t2)
        if w_pauc_batch > 0.0 else l_ai.new_tensor(0.0)
    )
    if w_pauc_bank > 0.0 and pauc_bank is not None and hasattr(pauc_bank, "compute_loss"):
        # Decoupled teacher-verified hard-human bank (`t_ai_4t < 0.65`: keeps borderline clean humans, blocks >1.25 mislabels!)
        hu_bank_m = hu_nonq3_m & ((has_bridge < 0.5) | (t_ai_4t < 0.65))
        l_pauc_bank = pauc_bank.compute_loss(z_ai_bin, y_bin, hu_bank_m, ai_valid_mask=(has_ai > 0.5) & (is_soft_t2 < 0.5))
    elif w_pauc_bank > 0.0 and isinstance(pauc_bank, torch.Tensor) and pauc_bank.numel() > 0:
        l_pauc_bank = _hu_nonq3_toppush_pauc(z_ai_bin, y_pos_hard, inelig_neg, bank=pauc_bank, margin=2.2, top_q=0.02, k_min=16, k_max=64, bank_only=True, is_soft_t2=is_soft_t2)
    else:
        l_pauc_bank = l_ai.new_tensor(0.0)
    l_ext_tail = (
        _compute_extreme_tail_loss_v500(z_ai_bin, y_pos_hard, hu_nonq3_m, has_bridge, t_ai_4t, k_ext=2, margin=3.1)
        if w_ext_tail > 0.0 else l_ai.new_tensor(0.0)
    )
    # v3.2.0 explicit Q3 human-promo negative-AI barrier (branchless, zero sync!)
    la_q3c = z_ai_bin.clamp(-6.0, 6.0)
    q3_m = (is_q3 > 0.5) & (has_ai > 0.5)
    l_q3 = (
        ((0.65 * F.softplus(1.90 + la_q3c) + 0.25 * (F.relu(la_q3c + 0.90).clamp(max=2.5) ** 2)) * q3_m.float()).sum()
        / q3_m.float().sum().clamp_min(1.0)
    )
    # v3.2.0 non-Q3 clean-human tail barrier (`1.8x (sub8==1)` formal human + `1.2x has_quoted_ai` multiplier!)
    hu_lg_c = z_ai_bin.clamp(-6.0, 8.0)
    hu_tail_mult = 1.0 + 0.8 * (y_sub8 == 1).float() + 0.2 * has_quoted_ai
    per_hu_all = torch.where(hu_nonq3_m, F.softplus(1.35 + hu_lg_c) * hu_tail_mult, z_ai_bin.new_zeros(()))
    ext_pen_all = torch.where(hu_nonq3_m, (F.relu(hu_lg_c + 0.85).clamp(max=3.0) ** 2) * hu_tail_mult, z_ai_bin.new_zeros(()))
    n_b_tot = int(z_ai_bin.numel())
    k_top_hu = max(1, min(n_b_tot, max(3, int(round(n_b_tot * 0.16)))))
    k_ext_hu = max(1, min(n_b_tot, max(3, int(round(n_b_tot * 0.06)))))
    valid_hu_top = torch.topk(hu_nonq3_m.float(), k=k_top_hu).values.sum().clamp_min(1.0)
    valid_hu_ext = torch.topk(hu_nonq3_m.float(), k=k_ext_hu).values.sum().clamp_min(1.0)
    l_hu_tail = (
        0.45 * (torch.topk(per_hu_all, k=k_top_hu).values.sum() / valid_hu_top)
        + 0.65 * (torch.topk(ext_pen_all, k=k_ext_hu).values.sum() / valid_hu_ext)
    )
    neg_hu_cap_m = hu_nonq3_m
    l_hu_cap_neg = (F.relu(z_ai_bin - 1.0).clamp(max=6.0).square() * neg_hu_cap_m.float()).sum() / neg_hu_cap_m.float().sum().clamp_min(1.0)
    # Global logit-norm soft-cap (tightened wall 5.0 prevents +6..+10 OOD/B2 tail spikes!)
    l_logit_norm = (F.relu(z_ai_bin.abs() - 5.0).clamp(max=6.0).square() * has_ai).sum() / has_ai.sum().clamp_min(1.0)
    l_logit_norm_pr = (F.relu(z_pr_bin.abs() - 5.0).clamp(max=6.0).square() * has_pr).sum() / has_pr.sum().clamp_min(1.0)
    l_hu_cap = l_hu_cap_neg + 0.40 * l_logit_norm + 0.15 * l_logit_norm_pr

    # 5b. Full-scan mined quadratic barriers (`l_hi_fp`, `l_hard_fn`, `l_pr_fp`, active in m1b specialists!)
    w_mined_bar = float(ov.get("mined_barrier_w", 0.0))
    l_mined_bar = l_ai.new_tensor(0.0)
    if w_mined_bar > 0.0:
        if "is_mined_ai_fp" in batch:
            m_afp = (batch["is_mined_ai_fp"].to(dev, dtype=torch.float32, non_blocking=True) > 0.5) & (y_bin < 0.5) & (has_ai > 0.5)
            l_mined_bar = l_mined_bar + (F.relu(z_ai_bin + 0.5).clamp(max=5.0).square() * m_afp.float()).sum() / m_afp.float().sum().clamp_min(1.0)
        if "is_mined_ai_fn" in batch:
            m_afn = (batch["is_mined_ai_fn"].to(dev, dtype=torch.float32, non_blocking=True) > 0.5) & (y_bin > 0.5) & (has_ai > 0.5)
            l_mined_bar = l_mined_bar + 0.70 * ((F.relu(1.5 - z_ai_bin).clamp(max=5.0).square() * m_afn.float()).sum() / m_afn.float().sum().clamp_min(1.0))
        if "is_mined_pr_fp" in batch:
            m_pfp = (batch["is_mined_pr_fp"].to(dev, dtype=torch.float32, non_blocking=True) > 0.5) & (y_pr_bin < 0.5) & (has_pr > 0.5)
            l_mined_bar = l_mined_bar + 0.85 * ((F.relu(z_pr_bin + 0.5).clamp(max=5.0).square() * m_pfp.float()).sum() / m_pfp.float().sum().clamp_min(1.0))

    # 6. L1-compliant AI Pairwise Rank-KD (`pos_hard` vs top-K clean `hu_nonq3`, `dt > 0.50`, 0 Q3 pullback!)
    rkd_ai_pos = (y_bin > 0.5) & (has_ai > 0.5) & (is_soft_t2 < 0.5) & (has_bridge > 0.5)
    rkd_ai_neg = (y_bin < 0.5) & (has_ai > 0.5) & (is_q3 < 0.5) & (is_hu > 0.5) & (is_soft_t2 < 0.5) & (has_bridge > 0.5) & (~mislabeled_hu_m)
    l_rank_kd = _pairwise_rank_kd_v500(z_ai_bin, t_ai_4t, rkd_ai_pos, rkd_ai_neg, ev_w_ai, dt_min=0.50)

    # 7. Promo Precision Shield (`0.28 * l_pr_pauc` w/ 1024-slot detached queue + `0.22 * l_pr_rkd` + `0.14 * l_pr_hn_cap`)
    pr_inelig = (has_pr < 0.5).float()
    pr_q_bank = promo_neg_queue.get_bank(dev) if (promo_neg_queue is not None and hasattr(promo_neg_queue, "get_bank")) else None
    l_pr_pauc = _hu_nonq3_toppush_pauc(z_pr_bin, y_pr_bin * has_pr, pr_inelig, bank=pr_q_bank, margin=2.5, top_q=0.10, k_min=4, k_max=16)
    rkd_pr_pos = (y_pr_bin > 0.5) & (has_pr > 0.5) & (has_bridge_pr > 0.5)
    rkd_pr_neg = (y_pr_bin < 0.5) & (has_pr > 0.5) & (has_bridge_pr > 0.5)
    l_pr_rkd = _pairwise_rank_kd_v500(z_pr_bin, t_pr_4t, rkd_pr_pos, rkd_pr_neg, ev_w_pr, dt_min=0.60)
    pr_hn_m = (y_pr_bin < 0.5) & (has_pr > 0.5) & ((has_bridge_pr < 0.5) | (t_pr_4t < -0.5))
    l_pr_hn_cap = (F.relu(z_pr_bin - 0.35).clamp(max=6.0).square() * pr_hn_m.float()).sum() / pr_hn_m.float().sum().clamp_min(1.0)
    if promo_neg_queue is not None and hasattr(promo_neg_queue, "push"):
        pr_q_push_m = (y_pr_bin < 0.5) & (has_pr > 0.5) & ((has_bridge_pr < 0.5) | (t_pr_4t < -0.25))
        promo_neg_queue.push(z_pr_bin, pr_q_push_m)

    # 8. Gold D2a + HAH + Clean Full-AI + Clean-Human Span Supervision (`0.18 * l_span`) & Block-JEPA (`0.12 * l_blk_jepa`)
    l_span = l_ai.new_tensor(0.0)
    l_blk_jepa = l_ai.new_tensor(0.0)
    has_span = batch.get("has_span", torch.zeros_like(has_ai)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    if "z_span" in out and "span_mask" in batch:
        z_sp = out["z_span"].float().clamp(-14.0, 14.0)
        l_t = int(z_sp.shape[1])
        sp_tgt = batch["span_mask"][:, :l_t].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
        tm = batch["attn_mask"][:, :l_t].to(dev, dtype=torch.float32, non_blocking=True)
        tok_bce = F.binary_cross_entropy_with_logits(z_sp, sp_tgt, reduction="none") * tm
        row_tok_span = tok_bce.sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
        l_tok_span = (row_tok_span * has_span).sum() / has_span.sum().clamp_min(1.0)
        if "z_blk" in out and "w_blk" in out:
            y_blk = torch.bmm(out["w_blk"].float(), sp_tgt.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
            row_blk_span = F.binary_cross_entropy_with_logits(out["z_blk"].float().clamp(-14.0, 14.0), y_blk, reduction="none").mean(dim=-1)
            l_blk_span = (row_blk_span * has_span).sum() / has_span.sum().clamp_min(1.0)
            l_span = 0.65 * l_tok_span + 0.35 * l_blk_span
            if "jepa_e1" in out and "jepa_e2" in out:
                je1 = out["jepa_e1"].float().clamp(0.0, 4.0)
                je2 = out["jepa_e2"].float().clamp(0.0, 4.0)
                l_jepa_base = 0.10 * (
                    F.smooth_l1_loss(je1, torch.zeros_like(je1))
                    + 0.5 * F.smooth_l1_loss(je2, torch.zeros_like(je2))
                )
                seam_str = (y_blk[:, 1:] - y_blk[:, :-1]).abs().clamp(0.0, 1.0)
                has_seam_r = ((has_span > 0.5) & (seam_str.amax(dim=-1) > 0.25)).float()
                seam_w = (seam_str > 0.25).float()
                non_w = (seam_str <= 0.15).float()
                seam_m = (je1 * seam_w).sum(dim=-1) / seam_w.sum(dim=-1).clamp_min(1.0)
                non_m = (je1 * non_w).sum(dim=-1) / non_w.sum(dim=-1).clamp_min(1.0)
                l_jepa_seam = (0.35 * F.relu(0.35 - (seam_m - non_m)) * has_seam_r).sum() / has_seam_r.sum().clamp_min(1.0)
                l_blk_jepa = l_jepa_base + l_jepa_seam
        else:
            l_span = l_tok_span

    # 9. Stratified E1 Perturbation Consistency (`JSD_3c + 0.15 * MSE_z_bin`)
    l_e1 = l_ai.new_tensor(0.0)
    w_e1 = float(ov.get("e1_w", e1_w))
    if e1_out is not None and w_e1 > 0.0:
        if e1_sub_idx is not None:
            e_idx = e1_sub_idx.to(dev, dtype=torch.long)
            pa_e = pa[e_idx]
            za_e = z_ai_bin[e_idx]
            pp_e = log_pp[e_idx].exp().clamp_min(1e-7)
            zp_e = z_pr_bin[e_idx]
        else:
            pa_e = pa
            za_e = z_ai_bin
            pp_e = log_pp.exp().clamp_min(1e-7)
            zp_e = z_pr_bin
        pb = F.softmax(e1_out["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
        e1_za_bin = (e1_out["z_ai"].float() + _LN2).clamp(-14.0, 14.0)
        l_e1 = _fp32_jsd_3c(pa_e, pb).mean() + 0.15 * F.mse_loss(za_e, e1_za_bin)
        if "logit_pr_3" in e1_out:
            pb_pr = F.softmax(e1_out["logit_pr_3"].float(), dim=-1).clamp_min(1e-7)
            e1_zp_bin = (e1_out["z_pr"].float() + _LN2).clamp(-14.0, 14.0)
            l_e1 = l_e1 + 0.5 * (_fp32_jsd_3c(pp_e, pb_pr).mean() + 0.15 * F.mse_loss(zp_e, e1_zp_bin))

    w_pr_ce = float(ov.get("pr_w", 1.45))
    w_kd_4t = float(ov.get("kd_4t_w", 0.85))
    w_sub8_ce = float(ov.get("sub8_ce_w", 0.15))
    w_sub8_rld = float(ov.get("sub8_rld_w", ov.get("sub8_w", 0.10)))
    w_gram_resim = float(ov.get("gram_resim_w", 0.15))
    w_con = float(ov.get("con_w", 0.04))
    w_hsic = float(ov.get("hsic_w", 0.08))
    w_t1 = float(ov.get("t1_w", 0.20))
    w_rkd = float(ov.get("rank_kd_w", 0.24))
    w_pr_pauc = float(ov.get("pr_pauc_w", 0.28))
    w_pr_rkd = float(ov.get("pr_rkd_w", 0.22))
    w_pr_hn = float(ov.get("pr_hn_cap_w", 0.14))
    w_span = float(ov.get("span_w", 0.18))
    w_jepa = float(ov.get("jepa_w", 0.12))

    loss = (
        l_ai
        + w_pr_ce * l_pr
        + w_kd_4t * (l_kd_4t + 0.80 * l_st_fb)
        + w_sub8_ce * l_sub8_ce
        + w_sub8_rld * l_sub8_rld
        + w_gram_resim * (l_gram + l_resim + 0.35 * l_cos_emb)
        + w_con * l_con
        + w_hsic * l_hsic
        + w_t1 * l_t1
        + w_pauc_batch * l_pauc_batch
        + w_pauc_bank * l_pauc_bank
        + w_rkd * l_rank_kd
        + w_ext_tail * l_ext_tail
        + w_q3 * l_q3
        + w_hu_tail * l_hu_tail
        + w_hu_cap * l_hu_cap
        + w_mined_bar * l_mined_bar
        + w_pr_pauc * l_pr_pauc
        + w_pr_rkd * l_pr_rkd
        + w_pr_hn * l_pr_hn_cap
        + w_span * l_span
        + w_jepa * l_blk_jepa
        + w_e1 * l_e1
    )
    if not collect_metrics:
        return loss, {}
    return loss, {
        "loss": float(loss.detach().item()),
        "l_ai": float(l_ai.detach().item()),
        "l_pr": float(l_pr.detach().item()),
        "l_kd_4t": float(l_kd_4t.detach().item()),
        "l_q3": float(l_q3.detach().item()),
        "l_hu_tail": float(l_hu_tail.detach().item()),
        "l_sub8_ce": float(l_sub8_ce.detach().item()),
        "l_sub8_rld": float(l_sub8_rld.detach().item()),
        "l_gram": float(l_gram.detach().item()),
        "l_resim": float(l_resim.detach().item()),
        "l_con": float(l_con.detach().item()),
        "l_hsic": float(l_hsic.detach().item()),
        "l_t1": float(l_t1.detach().item()),
        "l_mined": float(l_mined_bar.detach().item()),
        "l_pauc": float(l_pauc_batch.detach().item()),
        "l_pauc_bank": float(l_pauc_bank.detach().item()),
        "l_rkd": float(l_rank_kd.detach().item()),
        "l_ext": float(l_ext_tail.detach().item()),
        "l_span": float(l_span.detach().item()),
        "l_jepa": float(l_blk_jepa.detach().item()),
        "l_e1": float(l_e1.detach().item()),
    }


def _apply_real_e1_batch_v500(
    batch: Mapping[str, Any],
    *,
    tok: Any,
    charlm: Any,
    max_len: int,
    engram_prime_mod: int,
    rng: random.Random,
    device: torch.device,
    sub_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use worker-precomputed real E1 tensors (optionally sliced by `sub_idx`), else re-tokenize `e1_raw_text`."""
    if "e1_token_ids" in batch and isinstance(batch["e1_token_ids"], torch.Tensor):
        e1_tid = batch["e1_token_ids"][sub_idx] if sub_idx is not None else batch["e1_token_ids"]
        e1_msk = batch["e1_attn_mask"][sub_idx] if sub_idx is not None else batch["e1_attn_mask"]
        e1_eg = batch["e1_eg_ids"][sub_idx] if sub_idx is not None else batch["e1_eg_ids"]
        e1_s20 = batch["e1_tok_side20"][sub_idx] if sub_idx is not None else batch["e1_tok_side20"]
        e_ids, e_msk, e_eg, e_s20, _ = _trim_text_batch_leff_v500(e1_tid, e1_msk, e1_eg, e1_s20)
        return (
            e_ids.to(device, dtype=torch.int32, non_blocking=True),
            e_msk.to(device, dtype=torch.float32, non_blocking=True),
            e_eg.to(device, dtype=torch.int32, non_blocking=True),
            e_s20.to(device, dtype=torch.float32, non_blocking=True),
        )
    # Fix RC-03/Q7: prefer pre-canonicalization `e1_raw_text` over post-canon `raw_text`!
    raw_texts = batch.get("e1_raw_text") or batch.get("raw_text")
    if tok is None or not isinstance(raw_texts, (list, tuple)) or not raw_texts:
        b_tid = batch["token_ids"][sub_idx] if sub_idx is not None else batch["token_ids"]
        b_msk = batch["attn_mask"][sub_idx] if sub_idx is not None else batch["attn_mask"]
        b_eg = batch["eg_ids"][sub_idx] if sub_idx is not None else batch["eg_ids"]
        b_s20 = batch["tok_side20"][sub_idx] if sub_idx is not None else batch["tok_side20"]
        t_ids, t_msk, eg, ts20, _ = _trim_text_batch_leff_v500(b_tid, b_msk, b_eg, b_s20)
        return (
            t_ids.to(device, dtype=torch.int32, non_blocking=True),
            t_msk.to(device, dtype=torch.float32, non_blocking=True),
            eg.to(device, dtype=torch.int32, non_blocking=True),
            torch.clamp(ts20.to(device, dtype=torch.float32, non_blocking=True) + 0.01, -5.0, 5.0),
        )
    if sub_idx is not None:
        raw_texts = [raw_texts[int(i)] for i in sub_idx.tolist()]
    ids_l, msk_l, s20_l, eg_l = [], [], [], []
    for txt in raw_texts:
        aug_txt = _apply_e1_text_aug_v500(str(txt), rng)
        tid, msk, s20, _ = _encode_head_tail_side20_v500(aug_txt, max_len, tok, charlm)
        eg = compute_engram_ids_v500(tid, vocab_mod=engram_prime_mod, n_heads=4)
        ids_l.append(tid)
        msk_l.append(msk)
        s20_l.append(s20)
        eg_l.append(eg)
    e_ids, e_msk, e_eg, e_s20, _ = _trim_text_batch_leff_v500(
        torch.stack(ids_l, dim=0), torch.stack(msk_l, dim=0), torch.stack(eg_l, dim=0), torch.stack(s20_l, dim=0)
    )
    return (
        e_ids.to(device, dtype=torch.int32, non_blocking=True),
        e_msk.to(device, dtype=torch.float32, non_blocking=True),
        e_eg.to(device, dtype=torch.int32, non_blocking=True),
        e_s20.to(device, dtype=torch.float32, non_blocking=True),
    )


def _compute_wwm_mlm_loss_v500(
    model: MeguvizOmniV500Model,
    mlm_proj: nn.Module,
    batch: Mapping[str, Any],
    device: torch.device,
    *,
    mask_prob: float = 0.15,
    mask_token_id: int = 3,
    special_prefix: int = CTC_SPECIAL_PREFIX_LEN,
    emb_proj: Optional[nn.Module] = None,
    emb_kd_w: float = 0.0,
) -> torch.Tensor:
    """L_eff-trimmed VarLen WWM-MLM + optional 8T emb128 geometry KD (0 extra fwd pass, 0 `model.state_dict()` pollution)."""
    t_ids_c, t_msk_c, eg_c, ts20_c, _ = _trim_text_batch_leff_v500(
        batch["token_ids"], batch["attn_mask"], batch["eg_ids"], batch["tok_side20"], None
    )
    t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
    t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
    eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
    ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
    eligible = (t_msk > 0.5) & (t_ids >= int(special_prefix))
    if not bool(eligible.any()):
        eligible = (t_msk > 0.5) & (t_ids > 0)
    rand = torch.rand_like(t_msk)
    m_pos = eligible & (rand < float(mask_prob))
    if not bool(m_pos.any()) and bool(eligible.any()):
        first_idx = eligible.float().argmax(dim=-1)
        row_ok = eligible.any(dim=-1)
        m_pos[torch.arange(t_ids.shape[0], device=device)[row_ok], first_idx[row_ok]] = True
    masked_ids = torch.where(m_pos, torch.full_like(t_ids, int(mask_token_id)), t_ids)
    # Zero all Engram n-grams touching masked positions (row 0 === +0.0f) & tok_side20 at m_pos to prevent MLM leakage!
    m_p1 = F.pad(m_pos[:, :-1], (1, 0), value=False)
    m_p2 = F.pad(m_pos[:, :-2], (2, 0), value=False) if t_ids.shape[1] >= 2 else torch.zeros_like(m_pos)
    eg_leak = torch.cat(
        [
            (m_pos | m_p1).unsqueeze(1).expand(-1, 2, -1),
            (m_pos | m_p1 | m_p2).unsqueeze(1).expand(-1, 2, -1),
        ],
        dim=1,
    )
    eg_masked = eg.masked_fill(eg_leak, 0)
    ts20_masked = ts20.masked_fill(m_pos.unsqueeze(-1), 0.0)
    out = model.forward_text(masked_ids, t_msk, eg_masked, ts20_masked, return_features=True)
    h_sel = out["h_last"][m_pos].float()
    if h_sel.shape[0] == 0:
        return out["logit_ai_3"].sum() * 0.0
    proj_e = mlm_proj(h_sel).float()
    emb_w = model.b1_text.word_emb_a.weight.float()
    logits = F.linear(proj_e, emb_w)
    targets = t_ids[m_pos].long().clamp(0, int(emb_w.shape[0]) - 1)
    l_mlm = F.cross_entropy(logits, targets)
    if emb_proj is not None and float(emb_kd_w) > 0.0 and "h_last_pool" in out and "t_emb128" in batch and "has_emb128" in batch:
        t_e128 = batch["t_emb128"].to(device, dtype=torch.float32, non_blocking=True)
        h_e128 = batch["has_emb128"].to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
        emb_s = F.normalize(emb_proj(out["h_last_pool"].float()), dim=-1, eps=1e-6)
        l_gr, l_rs = _gram_and_resim_loss_v500(emb_s, t_e128, h_e128, margin=0.015)
        t_e128_n = F.normalize(t_e128, dim=-1, eps=1e-6)
        l_cs = ((1.0 - (emb_s * t_e128_n).sum(dim=-1)) * h_e128).sum() / h_e128.sum().clamp_min(1.0)
        l_mlm = l_mlm + float(emb_kd_w) * (l_gr + l_rs + 0.40 * l_cs)
    return l_mlm


def _compute_lex_drop_loss_v500(
    model: MeguvizOmniV500Model,
    t_ids: torch.Tensor,
    t_msk: torch.Tensor,
    eg: torch.Tensor,
    ts20: torch.Tensor,
    z_ai_ref: torch.Tensor,
    *,
    mask_prob: float = 0.08,
    k_lex: int = 32,
    mask_token_id: int = 3,
    special_prefix: int = CTC_SPECIAL_PREFIX_LEN,
) -> torch.Tensor:
    """Plan-B.6 (#850/#851 Guard #3): Mask 8% content IDs + touching Engram IDs while keeping tok_side20 intact."""
    bsz = int(t_ids.shape[0])
    k = min(bsz, max(1, int(k_lex)))
    if k < bsz:
        idx = torch.randperm(bsz, device=t_ids.device)[:k]
        ids_s, msk_s, eg_s, ts_s, z_ref = t_ids[idx], t_msk[idx], eg[idx], ts20[idx], z_ai_ref[idx].detach().float()
    else:
        ids_s, msk_s, eg_s, ts_s, z_ref = t_ids, t_msk, eg, ts20, z_ai_ref.detach().float()
    elig = (msk_s > 0.5) & (ids_s >= int(special_prefix))
    m_pos = elig & (torch.rand_like(msk_s) < float(mask_prob))
    ids_m = torch.where(m_pos, torch.full_like(ids_s, int(mask_token_id)), ids_s)
    m_p1 = F.pad(m_pos[:, :-1], (1, 0), value=False)
    m_p2 = F.pad(m_pos[:, :-2], (2, 0), value=False) if ids_s.shape[1] >= 2 else torch.zeros_like(m_pos)
    eg_leak = torch.cat(
        [
            (m_pos | m_p1).unsqueeze(1).expand(-1, 2, -1),
            (m_pos | m_p1 | m_p2).unsqueeze(1).expand(-1, 2, -1),
        ],
        dim=1,
    )
    eg_m = eg_s.masked_fill(eg_leak, 0)
    # Plan-B.8 ([P0-ARCH-B8-1]): Mask tok_side20 on masked positions so lex_drop regularizes mmBERT context (zero CharLM shortcut!)
    ts_m = ts_s.masked_fill(m_pos.unsqueeze(-1), 0.0)
    out_lex = model.forward_text(ids_m, msk_s, eg_m, ts_m)
    return F.smooth_l1_loss(out_lex["z_ai"].float().clamp(-10.0, 10.0), z_ref.clamp(-10.0, 10.0))


def _compute_omni_loss_v500(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pauc_bank: Optional[torch.Tensor] = None,
    pauc_w: float = 0.12,
    cbm_w: float = 0.20,
    surv_w: float = 0.15,
    collect_metrics: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = out["promo_logit_1hz"].device
    T_out = int(out["promo_logit_1hz"].shape[1])

    def _sl(key: str, default: float = 0.0) -> torch.Tensor:
        if key not in batch:
            return torch.full((out["promo_logit_1hz"].shape[0], T_out), default, device=dev, dtype=torch.float32)
        t = batch[key].to(dev, dtype=torch.float32, non_blocking=True)
        if t.ndim == 2:
            return t[:, :T_out]
        return t[:, :T_out, :]

    promo_y = _sl("promo_y")
    promo_w = _sl("promo_w", 1.0)
    ignore = _sl("sponsor_ignore_mask", 0.0)
    eff_w = promo_w * (1.0 - ignore.clamp(0.0, 1.0))
    core_y = _sl("core_y")
    core_w = _sl("core_w", 0.0) * (1.0 - ignore.clamp(0.0, 1.0))
    start_y = _sl("start_y")
    start_w = _sl("start_w", 0.0)
    end_y = _sl("end_y")
    end_w = _sl("end_w", 0.0)

    def _wbce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        per = F.binary_cross_entropy_with_logits(logits.float(), y.clamp(0.0, 1.0), reduction="none")
        return (per * w).sum() / w.sum().clamp_min(1.0)

    l_promo = _wbce(out["promo_logit_1hz"], promo_y, eff_w)
    l_core = _wbce(out["core_logit_1hz"], core_y, core_w)
    l_start = _wbce(out["start_logit_1hz"], start_y, start_w)
    l_end = _wbce(out["end_logit_1hz"], end_y, end_w)
    l_dice = _soft_dice_loss(out["promo_logit_1hz"], promo_y, eff_w)
    l_core_dice = _soft_dice_loss(out["core_logit_1hz"], core_y, core_w)

    # `dt_end_1hz` SmoothL1 boundary offset supervision masked by `dt_end_w` (branchless zero-sync)
    l_dt_end = l_promo.new_tensor(0.0)
    if "dt_end_1hz" in out and "dt_end_y" in batch:
        dt_y = _sl("dt_end_y", 0.0)
        dt_w = _sl("dt_end_w", 0.0).clamp_min(0.0)
        dt_pred = 0.5 * torch.tanh(out["dt_end_1hz"][:, :T_out].float())
        per_dt = F.smooth_l1_loss(dt_pred, dt_y, beta=0.05, reduction="none")
        l_dt_end = (per_dt * dt_w).sum() / dt_w.sum().clamp_min(1.0)

    # Pre-onset overshoot hinge (`relu(promo_logit_1hz + 0.5)`) masked by `pre_onset_hinge_mask` (branchless)
    l_pre_hinge = l_promo.new_tensor(0.0)
    if "pre_onset_hinge_mask" in batch:
        ph_m = _sl("pre_onset_hinge_mask", 0.0).clamp(0.0, 1.0)
        per_ph = F.relu(out["promo_logit_1hz"][:, :T_out].float() + 0.5)
        l_pre_hinge = (per_ph * ph_m).sum() / ph_m.sum().clamp_min(1.0)

    # `head_mil` (`video_mil_logit`) BCE masked by `use_mil_loss` + `0.08 * TopPush` (branchless)
    l_mil = l_promo.new_tensor(0.0)
    l_mil_pauc = l_promo.new_tensor(0.0)
    vid_y = batch.get("video_mil_y", (promo_y.amax(dim=-1) > 0.5).float()).to(dev, dtype=torch.float32, non_blocking=True).reshape(-1)
    use_mil = batch.get("use_mil_loss", torch.ones_like(vid_y)).to(dev, dtype=torch.float32, non_blocking=True).reshape(-1).clamp(0.0, 1.0)
    elig = batch.get("pauc_eligible", torch.ones_like(vid_y)).to(dev, dtype=torch.float32, non_blocking=True).reshape(-1)
    if "video_mil_logit" in out:
        mil_logit = out["video_mil_logit"].float().reshape(-1)
        per_mil = F.binary_cross_entropy_with_logits(mil_logit, vid_y.clamp(0.0, 1.0), reduction="none")
        l_mil = (per_mil * use_mil).sum() / use_mil.sum().clamp_min(1.0)
        mil_inelig = ((vid_y < 0.5) & ((elig < 0.5) | (use_mil < 0.5))) | (use_mil < 0.5)
        l_mil_pauc = _hu_nonq3_toppush_pauc(mil_logit, vid_y * use_mil, mil_inelig.float(), bank=pauc_bank)

    # SurvNAM monotonicity-safe masked event probability BCE (branchless)
    l_surv = l_promo.new_tensor(0.0)
    if surv_w > 0.0 and "surv_hazard_y" in batch and "surv_hazard_1hz" in out:
        sy = batch["surv_hazard_y"].to(dev, dtype=torch.float32, non_blocking=True)
        cm = batch.get("surv_censor_mask", torch.ones_like(sy)).to(dev, dtype=torch.float32, non_blocking=True)
        sp = out["surv_hazard_1hz"].float()
        if sy.ndim == 3 and sp.ndim == 3:
            if sy.shape[1] == sp.shape[2] and sy.shape[2] != sp.shape[2]:
                sy = sy.transpose(1, 2)
                if cm.ndim == 3:
                    cm = cm.transpose(1, 2)
            m_t = min(sy.shape[1], sp.shape[1])
            if cm.ndim == 2:
                cm_base = cm[:, :m_t].unsqueeze(-1)
            else:
                cm_base = cm[:, :m_t, :]
            if sy.shape[2] >= 4 and sp.shape[2] == 3:
                h_idx = [0, 1, 3]
                sy_sel = sy[:, :m_t, h_idx]
                cm_sel = cm_base[:, :, h_idx] if cm_base.shape[2] >= 4 else cm_base.expand(-1, -1, 3)
                horizons = (1, 2, 4)
            else:
                m_k = min(sy.shape[2], sp.shape[2])
                sy_sel = sy[:, :m_t, :m_k]
                cm_sel = cm_base[:, :, :m_k] if cm_base.shape[2] >= m_k else cm_base.expand(-1, -1, m_k)
                horizons = (1, 2, 4) if m_k == 3 else tuple(i + 1 for i in range(m_k))
            rc = torch.ones_like(cm_sel)
            t_vec = torch.arange(m_t, device=dev)
            for ki, hk in enumerate(horizons):
                rc[:, :, ki] = ((t_vec + hk) <= m_t).float().unsqueeze(0)
            eff_cm = (cm_sel * rc * (1.0 - ignore[:, :m_t].clamp(0.0, 1.0)).unsqueeze(-1)).clamp(0.0, 1.0)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                p_evt = (1.0 - torch.exp(-sp[:, :m_t, : len(horizons)].float().clamp_min(0.0))).clamp(1e-6, 1.0 - 1e-6)
                per_el = F.binary_cross_entropy(p_evt, sy_sel.float().clamp(0.0, 1.0), reduction="none")
            l_surv = (per_el * eff_cm).sum() / eff_cm.sum().clamp_min(1.0)

    # CBM-14 multi-label supervision (respecting `cbm14_mask`)
    l_cbm = l_promo.new_tensor(0.0)
    if cbm_w > 0.0 and "cbm14_target" in batch and "cbm14_logits" in out:
        ct = batch["cbm14_target"].to(dev, dtype=torch.float32, non_blocking=True)
        cm = batch.get("cbm14_mask", torch.ones_like(ct)).to(dev, dtype=torch.float32, non_blocking=True)
        per_c = F.binary_cross_entropy_with_logits(out["cbm14_logits"].float(), ct.clamp(0.0, 1.0), reduction="none")
        l_cbm = (per_c * cm).sum() / cm.sum().clamp_min(1.0)

    # Window-level HN4_SP barrier strictly masked by `hn4_sp_in_win` (branchless)
    l_hn4 = l_promo.new_tensor(0.0)
    if "hn4_sp_in_win" in batch:
        hn_m = (batch["hn4_sp_in_win"].to(dev, dtype=torch.float32, non_blocking=True).reshape(-1) > 0.5).float()
        sp_max = out["core_logit_1hz"].float().amax(dim=-1)
        l_hn4 = (F.softplus(sp_max + 0.5) * hn_m).sum() / hn_m.sum().clamp_min(1.0)

    # Window-peak TopPush pAUC strictly on `pauc_eligible` clean negatives (L1!)
    l_pauc = l_promo.new_tensor(0.0)
    if pauc_w > 0.0:
        vid_score = out["promo_logit_1hz"].float().amax(dim=-1)
        is_inelig_neg = (vid_y < 0.5) & (elig < 0.5)
        l_pauc = _hu_nonq3_toppush_pauc(vid_score, vid_y, is_inelig_neg.float(), bank=pauc_bank)

    # Soft logit ceiling (prevents runaway tail spikes)
    z_hinge = (F.relu(out["promo_logit_1hz"].float().abs() - 8.0) ** 2).mean()
    loss = (
        l_promo + 0.80 * l_core + 0.40 * l_dice + 0.25 * l_core_dice
        + 0.25 * (l_start + l_end) + 0.20 * l_dt_end + 0.20 * l_pre_hinge
        + 0.35 * l_mil + 0.08 * l_mil_pauc
        + surv_w * l_surv + cbm_w * l_cbm + 0.35 * l_hn4 + pauc_w * l_pauc + 2e-3 * z_hinge
    )
    if not collect_metrics:
        return loss, {}
    return loss, {
        "loss": float(loss.detach().item()),
        "l_promo": float(l_promo.detach().item()),
        "l_core": float(l_core.detach().item()),
        "l_dice": float(l_dice.detach().item()),
        "l_core_dice": float(l_core_dice.detach().item()),
        "l_dt_end": float(l_dt_end.detach().item()),
        "l_pre_hinge": float(l_pre_hinge.detach().item()),
        "l_mil": float(l_mil.detach().item()),
        "l_cbm": float(l_cbm.detach().item()),
        "l_surv": float(l_surv.detach().item()),
        "l_pauc": float(l_pauc.detach().item()),
    }


def _e1_non_identity_rate(texts: Sequence[str], aug_fn: Callable[[str], str]) -> float:
    """Q7 gate: verify post-canonicalization perturbation rate >= 85% (target >= 92%)."""
    if not texts:
        return 1.0
    changed = 0
    for t in texts:
        c0, _ = canonicalize_text_v500(t)
        c1, _ = canonicalize_text_v500(aug_fn(t))
        if c0 != c1:
            changed += 1
    return float(changed) / float(len(texts))


def _apply_e1_text_aug_v500(text: str, rng: random.Random) -> str:
    """Pre-canon E1 perturbations preserving CanonMeta9 and achieving >= 92% post-canon non-identity (`Q7`)."""
    s = str(text or "")
    r = rng.random()
    if r < 0.24:
        replaced = re.sub(r"[，,。!！?？、;；]+", " ", s).strip()
        if replaced != s.strip():
            return replaced
        return s.rstrip() + " [doge]"
    if r < 0.48:
        tag = rng.choice((" [doge]", " [笑哭]", " [赞]", " [支持]", " [吃瓜]"))
        return s.rstrip() + tag
    if r < 0.72:
        em = rng.choice((" ✨", " 👍", " 🔥", " 😂"))
        return s.rstrip() + em
    if r < 0.88:
        if s.endswith(("。", "！", "!", ".", "？", "?")):
            return s[:-1] + rng.choice(("...", "！", "～"))
        return s.rstrip() + rng.choice(("。", "！", "～"))
    prefix = rng.choice(("确实 ", "哈哈 ", "感觉 "))
    return prefix + s.lstrip()


# ---------------------------------------------------------------------------
# 6. `M4b` Calibration (`L5/L9/L25/L27`), Host `K=256` FP32 IVAP & `Q11` Meta
# ---------------------------------------------------------------------------

def _dedup_q3_template_key(text: str) -> str:
    fn = getattr(_spec, "canonical_q3_template_key_v500", None)
    if callable(fn):
        return str(fn(text))
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = _URL_STRIP_RE.sub("", t)
    t = _BV_STRIP_RE.sub("", t)
    t, _ = canonicalize_text_v500(t)
    t = _WS_COLLAPSE_RE.sub(" ", t).strip().lower()
    return hashlib.blake2b(t[:96].encode("utf-8"), digest_size=12).hexdigest()


def _binom_cdf_le(n: int, p: float, k: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    q = 1.0 - p
    return float(min(1.0, max(0.0, sum(math.comb(n, i) * (p ** i) * (q ** (n - i)) for i in range(k + 1)))))


def _tr_tokenize_with_byte_fallback_offsets_v500(tok_o: Any, clean_text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """[ARB-4] Identical byte-fallback offset tokenizer matching `eval_v500_comprehensive` bit-for-bit."""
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


def _tr_map_span_ai_to_peak_rel_v500(
    span_ai: np.ndarray,
    mask_np: np.ndarray,
    sub_offs_batch: Sequence[Optional[Tuple[int, List[Tuple[int, int]]]]],
) -> np.ndarray:
    """[ARB-4] Map R0 `tok_span_ai` argmax back to true clean_text relative char position `[0.0, 1.0]`."""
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


def _tr_select_3zone_or_head_tail_indices_v500(
    n_raw: int,
    budget: int,
    *,
    r0_ai_peak_rel: Optional[float] = None,
) -> List[int]:
    """[ARB-4] Mirror `_encode_head_tail_side20_v500` foveated 3-zone (or head/tail) index selection."""
    if n_raw <= budget:
        return list(range(n_raw))
    sel3_fn = getattr(_fd, "select_foveated_3zone_indices_v500", None)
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


def _tr_compute_r0_focal_peak_rel_v500(
    clean_texts: Sequence[str],
    *,
    tok_o: Any,
    max_len: int = 512,
    r0_max_len: int = 1024,
    min_chars: int = 260,
    engram_prime_mod: int = 16381,
    model_r0: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    packed_peak_rel: Optional[np.ndarray] = None,
    batch_size: int = 64,
) -> np.ndarray:
    """[ARB-4] G01-pure untruncated `L<=1024` R0 focal-peak scanner (bit-identical to `eval_v500_comprehensive`)."""
    n = len(clean_texts)
    out = (
        np.asarray(packed_peak_rel, dtype=np.float64).copy()
        if (packed_peak_rel is not None and len(packed_peak_rel) == n)
        else np.full((n,), float("nan"), dtype=np.float64)
    )
    if n == 0 or model_r0 is None or tok_o is None:
        return out
    doc_budget = max(0, int(max_len) - 2)
    r0_budget = max(0, int(r0_max_len) - 2)
    if r0_budget <= doc_budget:
        return out
    pad_id = int(getattr(tok_o, "pad_id", 0))
    bos_id = int(getattr(tok_o, "bos_id", 1))
    eos_id = int(getattr(tok_o, "eos_id", 2))
    cands: List[Tuple[int, int, List[int], List[Tuple[int, int]]]] = []
    for i, raw_ct in enumerate(clean_texts):
        ct = str(raw_ct or "")
        clen = len(ct)
        if clen < int(min_chars):
            continue
        t_ids_raw, t_offs_raw = _tr_tokenize_with_byte_fallback_offsets_v500(tok_o, ct)
        n_raw = len(t_ids_raw)
        if n_raw <= doc_budget:
            continue
        k_idx = _tr_select_3zone_or_head_tail_indices_v500(n_raw, r0_budget)
        cands.append((i, clen, [t_ids_raw[j] for j in k_idx], [t_offs_raw[j] for j in k_idx]))
    if not cands:
        return out
    ev_dev = device if device is not None else torch.device("cpu")
    bs_step = max(1, int(batch_size))
    for st in range(0, len(cands), bs_step):
        chunk = cands[st : st + bs_step]
        max_l = max(len(x[2]) + 2 for x in chunk)
        b_len = min(int(r0_max_len), max(64, ((max_l + 63) // 64) * 64))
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
        eg_ids_t = compute_engram_ids_v500(t_ids_t, vocab_mod=int(engram_prime_mod)).to(dtype=torch.int32)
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
        pk_chunk = _tr_map_span_ai_to_peak_rel_v500(span_np, t_msk_t.numpy(), sub_meta)
        for bi, (orig_i, _cl, _si, _so) in enumerate(chunk):
            if math.isfinite(float(pk_chunk[bi])):
                out[orig_i] = float(pk_chunk[bi])
    return out


def _tr_select_focal_window_v500(clean_text: str, win_c: int = 160, r0_peak_rel: Optional[float] = None) -> str:
    """[ARB-4] Focal window selector matching `eval_v500_comprehensive._select_focal_window_v500` bit-for-bit."""
    n = len(clean_text)
    if n <= win_c:
        return clean_text.strip()
    if r0_peak_rel is not None and math.isfinite(float(r0_peak_rel)):
        center = int(round(float(min(1.0, max(0.0, float(r0_peak_rel)))) * n))
        fs = max(0, min(n - win_c, center - win_c // 2))
        return clean_text[fs : min(n, fs + win_c)].strip()
    mid_s = max(0, (n - win_c) // 2)
    return clean_text[mid_s : mid_s + win_c].strip()


def _tr_apply_focal_blend_v500(
    z_doc: float,
    z_f: float,
    text_len: int,
    z_thr_raw: float,
    fr: Mapping[str, Any],
) -> Optional[float]:
    """[ARB-4] Smooth-ramp focal blend matching `eval_v500_comprehensive._apply_focal_blend_v500` bit-for-bit."""
    min_c = int(fr.get("min_chars", 260))
    ramp_c = max(1, int(fr.get("ramp_chars", 60)))
    blend_w = float(fr.get("blend_w", 0.45))
    z_gate = float(fr.get("focal_gate", float(z_thr_raw) + float(fr.get("z_gate_margin", 0.35))))
    if (not math.isfinite(z_f)) or z_f < z_gate or z_f <= z_doc or text_len < min_c:
        return None
    ramp = min(1.0, max(0.0, float(text_len - min_c) / float(ramp_c)))
    w_eff = blend_w * (0.25 + 0.75 * ramp)
    return float(w_eff * z_f + (1.0 - w_eff) * z_doc)


def _tr_route_array_focal_v500(
    z_arr: np.ndarray,
    zf_arr: Optional[np.ndarray],
    clen_arr: Optional[np.ndarray],
    z_thr_raw: float,
    fr: Mapping[str, Any],
) -> np.ndarray:
    """Apply `_tr_apply_focal_blend_v500` elementwise to an OOF array (exact deploy parity!)."""
    out = np.asarray(z_arr, dtype=np.float64).copy()
    if (not bool(fr.get("enabled", False))) or zf_arr is None or clen_arr is None:
        return out
    n = min(out.size, len(zf_arr), len(clen_arr))
    for i in range(n):
        zv_f = float(zf_arr[i])
        if not math.isfinite(zv_f):
            continue
        zn = _tr_apply_focal_blend_v500(float(out[i]), zv_f, int(clen_arr[i]), float(z_thr_raw), fr)
        if zn is not None:
            out[i] = max(float(out[i]), zn)
    return out


def _tr_fit_long_focal_router_v500(
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    z_focal_fit: Optional[np.ndarray],
    clen_fit: Optional[np.ndarray],
    z_thr_base: float,
    *,
    neg_slices: Sequence[Tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = (),
    min_chars: int = 260,
    ramp_chars: int = 60,
    win_chars: int = 160,
) -> Dict[str, Any]:
    """Plan-B.6 (#848) 1-DOF Negative-Tail Envelope `focal_gate` (`blend_w=0.55`): 0 new curated FPs, <=0.002% OOD / <=0.001% CS."""
    base_cfg: Dict[str, Any] = {
        "enabled": False,
        "mode": "neg_tail_envelope_1dof",
        "min_chars": int(min_chars),
        "ramp_chars": int(ramp_chars),
        "win_chars": int(win_chars),
        "r0_max_len": 1024,
        "blend_w": 0.55,
        "z_gate_margin": 0.60,
    }
    if z_focal_fit is None or clen_fit is None or z_fit.size == 0 or (not math.isfinite(z_thr_base)):
        return base_cfg
    pos_m = y_fit > 0.5
    neg_m = ~pos_m
    long_pos_m = pos_m & (clen_fit >= int(min_chars))
    long_pos_n = int(np.sum(long_pos_m))
    if long_pos_n < 25:
        base_cfg["reason"] = f"too_few_long_pos({long_pos_n})"
        return base_cfg

    def _finite_long_zf(
        zf_a: Optional[np.ndarray],
        cl_a: Optional[np.ndarray],
        extra_m: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if zf_a is None or cl_a is None or zf_a.size == 0:
            return np.zeros((0,), dtype=np.float64)
        zf_f = np.asarray(zf_a, dtype=np.float64).reshape(-1)
        cl_i = np.asarray(cl_a, dtype=np.int64).reshape(-1)
        m = (cl_i >= int(min_chars)) & np.isfinite(zf_f)
        if extra_m is not None:
            m = m & np.asarray(extra_m, dtype=bool).reshape(-1)
        return zf_f[m]

    base_ai_tp = int(np.sum(z_fit[pos_m] >= z_thr_base))
    base_neg_fp = int(np.sum(z_fit[neg_m] >= z_thr_base))
    base_slice_fps: Dict[str, int] = {}
    for s_name, s_z, _s_zf, _s_cl in neg_slices:
        if s_z.size > 0:
            base_slice_fps[s_name] = int(np.sum(s_z >= z_thr_base))

    zf_pos = _finite_long_zf(z_focal_fit, clen_fit, pos_m)
    zf_neg = _finite_long_zf(z_focal_fit, clen_fit, neg_m)
    if zf_pos.size < 5:
        base_cfg["reason"] = f"too_few_finite_long_pos({int(zf_pos.size)})"
        return base_cfg

    # 1. Closed-form negative-tail envelope floor (0 fires on cal_fit neg/Q3/prellm; <=0.002% OOD, <=0.001% clean_sec)
    g_floor = float(z_thr_base) + 0.60
    if zf_neg.size > 0:
        g_floor = max(g_floor, float(np.max(zf_neg)) + 0.05)
    for s_name, s_z, s_zf, s_cl in neg_slices:
        if s_z.size == 0 or s_zf is None or s_cl is None:
            continue
        zf_s = _finite_long_zf(s_zf, s_cl)
        if zf_s.size == 0:
            continue
        if s_name == "q3":
            g_floor = max(g_floor, float(np.max(zf_s)) + 0.15)
        elif s_name == "prellm":
            g_floor = max(g_floor, float(np.max(zf_s)) + 0.10)
        elif s_name == "ood":
            k_ood = max(1, int(np.floor(0.00002 * float(s_z.size))))
            if zf_s.size > k_ood:
                g_floor = max(g_floor, float(np.sort(zf_s)[::-1][k_ood]) + 0.02)
        elif s_name == "clean_sec":
            k_cs = max(1, int(np.floor(0.00001 * float(s_z.size))))
            if zf_s.size > k_cs:
                g_floor = max(g_floor, float(np.sort(zf_s)[::-1][k_cs]) + 0.02)
        else:
            g_floor = max(g_floor, float(np.max(zf_s)) + 0.05)

    # 2. 1-DOF ascending verification sweep (+0.05 steps up to g_floor + 1.50); pick FIRST (lowest) passing g
    pos_fire_min = max(5, int(0.15 * int(zf_pos.size)))
    last_reason = "neg_tail_sweep_exhausted"
    for step_i in range(31):
        g_cand = round(float(g_floor) + 0.05 * float(step_i), 6)
        pos_fire_n = int(np.sum(zf_pos >= g_cand))
        if pos_fire_n < pos_fire_min:
            last_reason = f"pos_fire_below_min({pos_fire_n}<{pos_fire_min}@g={g_cand:.3f})"
            break
        cand = {
            "enabled": True,
            "mode": "neg_tail_envelope_1dof",
            "min_chars": int(min_chars),
            "ramp_chars": int(ramp_chars),
            "win_chars": int(win_chars),
            "r0_max_len": 1024,
            "blend_w": 0.55,
            "z_gate_margin": round(g_cand - float(z_thr_base), 6),
            "focal_gate": g_cand,
            "g_floor": round(float(g_floor), 6),
        }
        z_fit_r = _tr_route_array_focal_v500(z_fit, z_focal_fit, clen_fit, z_thr_base, cand)
        if int(np.sum(z_fit_r[neg_m] >= z_thr_base)) > base_neg_fp:
            last_reason = "cal_fit_neg_fp_exceeded"
            continue
        slices_ok = True
        for s_name, s_z, s_zf, s_cl in neg_slices:
            if s_z.size == 0 or s_zf is None or s_cl is None:
                continue
            s_zr = _tr_route_array_focal_v500(s_z, s_zf, s_cl, z_thr_base, cand)
            if s_name == "ood":
                ood_cap = max(base_slice_fps.get("ood", 0), int(np.floor(float(s_z.size) * 0.00025)))
                ood_q9996 = float(np.quantile(s_zr, 1.0 - 0.00025)) if s_zr.size >= 50 else float(z_thr_base)
                if int(np.sum(s_zr >= z_thr_base)) > ood_cap or (ood_q9996 - float(z_thr_base)) > 0.15:
                    slices_ok = False
                    last_reason = "ood_tail_guard_exceeded"
                    break
            elif int(np.sum(s_zr >= z_thr_base)) > base_slice_fps.get(s_name, 0):
                slices_ok = False
                last_reason = f"slice_{s_name}_fp_exceeded"
                break
        if not slices_ok:
            continue
        new_tp = int(np.sum(z_fit_r[pos_m] >= z_thr_base))
        cand["cal_fit_base_tp"] = base_ai_tp
        cand["cal_fit_new_tp"] = new_tp
        cand["cal_fit_tp_gain"] = new_tp - base_ai_tp
        cand["cal_fit_long_pos"] = long_pos_n
        cand["cal_fit_long_pos_fire"] = pos_fire_n
        cand["cal_fit_long_pos_fire_rate"] = round(float(pos_fire_n) / float(max(1, int(zf_pos.size))), 4)
        return cand

    base_cfg["reason"] = last_reason
    base_cfg["g_floor"] = round(float(g_floor), 6)
    base_cfg["cal_fit_base_tp"] = base_ai_tp
    base_cfg["cal_fit_long_pos"] = long_pos_n
    return base_cfg


def fit_q3_dedup_evt_threshold(
    z_q3: Sequence[Any],
    texts_q3: Sequence[Any],
    *,
    max_q3_fpr: float = 0.0040,
    confidence: float = 0.95,
    bonferroni_m: int = 1,
    z_prellm: Optional[Sequence[float]] = None,
    z_ood_clean_hu: Optional[Sequence[float]] = None,
    z_clean_sec: Optional[Sequence[float]] = None,
    l37_mad_mult: float = 4.0,
    l37_gap_max: float = 0.75,
) -> Dict[str, Any]:
    """L25/L27/L37 URL/BV-stripped template-deduped Clopper-Pearson + 4.0*MAD outlier audit + 4-Veto-Gate safety floor."""
    # Support both (z_q3, texts_q3) and (texts_q3, z_q3) call orders seamlessly
    if len(z_q3) > 0 and isinstance(z_q3[0], str) and (len(texts_q3) == 0 or not isinstance(texts_q3[0], str)):
        z_q3, texts_q3 = texts_q3, z_q3
    best_by_tpl: Dict[str, float] = {}
    for z, txt in zip(z_q3, texts_q3):
        zf = float(z)
        if not math.isfinite(zf):
            continue
        txt_s = str(txt or "")
        key = _dedup_q3_template_key(txt_s)
        # Short-text collision guard: avoid merging unrelated <8-char comments while preserving URL/BV dedup
        stripped_chk = _WS_COLLAPSE_RE.sub("", _BV_STRIP_RE.sub("", _URL_STRIP_RE.sub("", unicodedata.normalize("NFKC", txt_s))))
        if len(stripped_chk) < 8:
            raw_salt = hashlib.blake2b(txt_s.strip().encode("utf-8", errors="ignore"), digest_size=6).hexdigest()
            key = f"{key}:s:{raw_salt}"
        if (key not in best_by_tpl) or (zf > best_by_tpl[key]):
            best_by_tpl[key] = zf
    vals = sorted(best_by_tpl.values(), reverse=True)
    n = len(vals)
    m_eff = max(1, int(bonferroni_m))
    alpha_eff = (1.0 - float(confidence)) / float(m_eff)
    if n == 0:
        return {
            "z_thr": float("inf"),
            "z_thr_q3_cp95": float("inf"),
            "z_thr_q3_raw": float("inf"),
            "z_thr_q3_l37": float("inf"),
            "z_thr_prellm_015pct": None,
            "z_thr_ood_clean_hu_004pct": None,
            "z_thr_clean_sec_008pct": None,
            "active_floor": "empty",
            "n_raw": len(z_q3),
            "n_dedup": 0,
            "k_exceed": 0,
            "k_cp": -1,
            "k_cp_95": -1,
            "feasible": False,
            "alpha_eff": round(alpha_eff, 6),
            "bonferroni_m": m_eff,
            "l37_trimmed": 0,
            "l37_gap_top": 0.0,
            "l37_gap_le_075": True,
            "l37_upper_fence": None,
            "emp_q3_fpr": 0.0,
            "pred_zero_fp_prob_81": 1.0,
            "pred_zero_fp_prob_81_laplace": 1.0,
        }
    k_cp = -1
    for k in range(n):
        if _binom_cdf_le(n, max_q3_fpr, k) <= alpha_eff:
            k_cp = k
        else:
            break
    feasible = k_cp >= 0
    k_eff = min(max(0, k_cp), max(0, n - 1)) if feasible else 0
    if k_eff == 0:
        # Plan-B.6e (#893/#894): Zero-clamp data-driven Q3 margin (never artificially forces 1.25 above z_thr_ood!)
        z_thr_q3_raw = float(vals[0]) + (
            min(0.08, max(1e-3, 0.15 * max(0.0, float(vals[0] - vals[1])))) if n >= 2 else 1e-3
        )
    else:
        gap_k = max(0.0, float(vals[k_eff - 1]) - float(vals[k_eff]))
        z_thr_q3_raw = float(vals[k_eff]) + min(1e-2, 0.5 * gap_k)

    # Plan-B.7 (#903): Compute non-Q3 safety floors BEFORE L37 so Relative L37 is 100% affine shift-equivariant (`z -> z + b`)!
    z_thr_prellm: Optional[float] = None
    if z_prellm is not None:
        zp_a = np.asarray(z_prellm, dtype=np.float64)
        zp_a = zp_a[np.isfinite(zp_a)]
        if zp_a.size >= 20:
            z_thr_prellm = float(np.quantile(zp_a, 1.0 - 0.0004))
    z_thr_ood: Optional[float] = None
    if z_ood_clean_hu is not None:
        zo_a = np.asarray(z_ood_clean_hu, dtype=np.float64)
        zo_a = zo_a[np.isfinite(zo_a)]
        if zo_a.size >= 50:
            # Plan-B.8.5 ([P0-CALIB-13-B85r]): 0.00035 (#42/121k) clears meta_quar's ~35 mislabeled AI raid rows while keeping 30% margin < 0.05% B3!
            z_thr_ood = float(np.quantile(zo_a, 1.0 - 0.00035))
    z_thr_clean_sec: Optional[float] = None
    if z_clean_sec is not None:
        zc_a = np.asarray(z_clean_sec, dtype=np.float64)
        zc_a = zc_a[np.isfinite(zc_a)]
        if zc_a.size >= 50:
            z_thr_clean_sec = float(np.quantile(zc_a, 1.0 - 0.00035))

    # L37 Scale-Invariant Relative EVT (`ZERO` hardcoded 2.25/1.05/0.88 floors -> exact `z_thr(z+b) === z_thr(z)+b`!)
    vals_arr = np.asarray(vals, dtype=np.float64)
    med_v = float(np.median(vals_arr))
    mad_v = max(0.15, float(np.median(np.abs(vals_arr - med_v))))
    sigma_mad = 1.4826 * mad_v
    upper_fence = med_v + float(l37_mad_mult) * sigma_mad
    non_q3_floors = [v for v in (z_thr_ood, z_thr_prellm, z_thr_clean_sec) if v is not None]
    ref_clean_thr = max(non_q3_floors) if non_q3_floors else upper_fence
    gap_top = float(vals[0] - vals[1]) if n >= 2 else 0.0
    z_thr_q3_l37 = z_thr_q3_raw
    l37_trimmed = 0
    if n >= 80:
        l37_floor_v = max(upper_fence, ref_clean_thr + 0.15 * sigma_mad)
        l37_gap_req = max(float(l37_gap_max), min(1.15, 1.25 * sigma_mad))
        for m_tr in (2, 1):
            if (
                (k_eff + m_tr) < n
                and float(vals[k_eff + m_tr - 1]) > l37_floor_v
                and (float(vals[k_eff + m_tr - 1]) - float(vals[k_eff + m_tr])) > l37_gap_req
                and (float(k_eff + m_tr) / float(n)) <= float(max_q3_fpr) + 1e-9
            ):
                gap_trim = float(vals[k_eff + m_tr - 1]) - float(vals[k_eff + m_tr])
                z_thr_q3_l37 = float(vals[k_eff + m_tr]) + max(0.35 * sigma_mad, min(0.75, 0.50 * gap_trim))
                l37_trimmed = int(m_tr)
                break

    z_thr = z_thr_q3_l37
    active_floor = "q3_cp95_l37" if l37_trimmed > 0 else "q3_cp95"
    if z_thr_prellm is not None and z_thr_prellm > z_thr:
        z_thr = z_thr_prellm
        active_floor = "prellm_015pct"
    if z_thr_ood is not None and z_thr_ood > z_thr:
        z_thr = z_thr_ood
        active_floor = "ood_clean_hu_004pct"
    if z_thr_clean_sec is not None and z_thr_clean_sec > z_thr:
        z_thr = z_thr_clean_sec
        active_floor = "clean_sec_008pct"

    k_above = sum(1 for v in vals if v > z_thr)
    emp_fpr = float(k_above) / float(n)
    p_lap = float(k_above + 0.5) / float(n + 1.0)
    pred_0fp_81 = float((1.0 - emp_fpr) ** 81)
    pred_0fp_81_lap = float((1.0 - p_lap) ** 81)
    eff_gap_chk = float(vals[k_eff + l37_trimmed] - vals[k_eff + l37_trimmed + 1]) if (k_eff + l37_trimmed + 1) < n else 0.0
    ood_gap_val = float(z_thr - z_thr_ood) if z_thr_ood is not None else 0.0
    l37_gap_ok = bool(
        (eff_gap_chk <= float(l37_gap_max) + 1e-6)
        and (z_thr_ood is None or ood_gap_val <= float(l37_gap_max) + 1e-6)
    )
    return {
        "z_thr": round(float(z_thr), 5),
        "z_thr_q3_cp95": round(float(z_thr_q3_l37), 5),
        "z_thr_q3_raw": round(float(z_thr_q3_raw), 5),
        "z_thr_q3_l37": round(float(z_thr_q3_l37), 5),
        "z_thr_prellm_015pct": round(float(z_thr_prellm), 5) if z_thr_prellm is not None else None,
        "z_thr_ood_clean_hu_004pct": round(float(z_thr_ood), 5) if z_thr_ood is not None else None,
        "z_thr_clean_sec_008pct": round(float(z_thr_clean_sec), 5) if z_thr_clean_sec is not None else None,
        "z_thr_minus_q_ood": round(float(z_thr - z_thr_ood), 5) if z_thr_ood is not None else None,
        "active_floor": active_floor,
        "n_raw": len(z_q3),
        "n_dedup": n,
        "k_exceed": int(k_eff),
        "k_above_final": int(k_above),
        "k_cp": int(k_cp),
        "k_cp_95": int(k_cp),
        "feasible": bool(feasible),
        "alpha_eff": round(alpha_eff, 6),
        "bonferroni_m": m_eff,
        "l37_trimmed": int(l37_trimmed),
        "l37_gap_top": round(float(gap_top), 5),
        "l37_gap_le_075": l37_gap_ok,
        "l37_upper_fence": round(float(upper_fence), 5),
        "emp_q3_fpr": round(emp_fpr, 6),
        "pred_zero_fp_prob_81": round(pred_0fp_81, 6),
        "pred_zero_fp_prob_81_laplace": round(pred_0fp_81_lap, 6),
    }


def _eval_plateau_3zone(z: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    if str(params.get("mode") or "") in ("v240_3zone_monotonic", "monotonic_lut") and "lut_z" in params and "lut_p" in params:
        kz = np.asarray(params["lut_z"], dtype=np.float64)
        kp = np.asarray(params["lut_p"], dtype=np.float64)
        return np.clip(np.interp(np.asarray(z, dtype=np.float64), kz, kp), 0.0, 1.0)
    z0 = float(params["z_thr"])
    s_lo = float(params["s_lo"])
    s_mid = float(params["s_mid"])
    s_hi = float(params["s_hi"])
    w_mid = float(params["w_mid"])
    d = np.asarray(z, dtype=np.float64) - z0
    s = np.where(d < -w_mid, s_lo * (d + w_mid) - s_mid * w_mid, np.where(d > w_mid, s_hi * (d - w_mid) + s_mid * w_mid, s_mid * d))
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


def _eval_asym_3zone_np(
    z: np.ndarray,
    z0: float,
    s_lo: float,
    s_mid_lo: float,
    s_mid_hi: float,
    s_hi: float,
    w_lo: float,
    w_hi: float,
) -> np.ndarray:
    d = np.asarray(z, dtype=np.float64) - float(z0)
    s = np.where(
        d < -w_lo,
        s_lo * (d + w_lo) - s_mid_lo * w_lo,
        np.where(
            d < 0.0,
            s_mid_lo * d,
            np.where(d <= w_hi, s_mid_hi * d, s_hi * (d - w_hi) + s_mid_hi * w_hi),
        ),
    )
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


def _ece_brier_np(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0, 0.0
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if bool(m.any()):
            ece += (float(m.sum()) / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece), brier


def _prior_weighted_ece_brier_np(
    probs: np.ndarray,
    labels: np.ndarray,
    pos_prior: float = 0.50,
    n_bins: int = 10,
) -> Tuple[float, float]:
    """Class-reweighted 10-bin ECE & Brier at target positive prevalence `pos_prior`."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0, 0.0
    pos_m = y > 0.5
    neg_m = ~pos_m
    n_pos = int(pos_m.sum())
    n_neg = int(neg_m.sum())
    pi = float(min(max(pos_prior, 1e-4), 1.0 - 1e-4))
    if n_pos > 0 and n_neg > 0:
        w = np.where(pos_m, pi / float(n_pos), (1.0 - pi) / float(n_neg))
    else:
        w = np.full(p.size, 1.0 / float(p.size), dtype=np.float64)
    brier = float(np.sum(w * ((p - y) ** 2)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if bool(m.any()):
            wm = float(w[m].sum())
            if wm > 1e-12:
                p_bar = float(np.sum(w[m] * p[m]) / wm)
                y_bar = float(np.sum(w[m] * y[m]) / wm)
                ece += wm * abs(p_bar - y_bar)
    return float(ece), brier


def _balanced_ece_brier_np(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Class-balanced 50/50 pos/neg 10-bin ECE & Brier (eliminates 13.9%-AI cal_fit prevalence bias vs CACBench Core)."""
    return _prior_weighted_ece_brier_np(probs, labels, pos_prior=0.50, n_bins=n_bins)


def _make_group_folds_np(n: int, group_ids: Optional[Sequence[int]], k_max: int = 5) -> Tuple[np.ndarray, int]:
    if n < 10:
        return np.zeros((n,), dtype=np.int64), 1
    if group_ids is not None and len(group_ids) == n:
        uniq = sorted(set(int(g) for g in group_ids))
        if len(uniq) >= 2:
            k = min(int(k_max), len(uniq))
            g2f = {g: (i % k) for i, g in enumerate(uniq)}
            return np.array([g2f[int(g)] for g in group_ids], dtype=np.int64), k
    k = min(int(k_max), max(1, n // 4))
    return np.arange(n, dtype=np.int64) % max(1, k), max(1, k)


def fit_plateau_3zone_calibrator(
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    z_thr: float,
    *,
    z_bin_offset: float = 0.0,
    max_p_neg3: float = 0.018,
    max_p_neg7: float = 0.045,
    max_slope_ratio: Optional[float] = None,
    group_ids: Optional[Sequence[int]] = None,
    ivap_lut: Optional[IvapLutF32] = None,
    z_clean_hu: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """L5/L9 Layer-2 Decision-Aligned `v240_3zone_monotonic` asymmetric 256-knot LUT anchored at `p(z0)=0.50`."""
    del max_slope_ratio  # Unlocked L5 grid: allow flat plateau s_mid down to 0.015 without ratio clamp
    zf = np.asarray(z_fit, dtype=np.float64) + float(z_bin_offset)
    yf = np.asarray(y_fit, dtype=np.float64)
    z0 = float(z_thr) + float(z_bin_offset)
    n = int(zf.size)
    fold_ids, k_folds = _make_group_folds_np(n, group_ids, k_max=5)
    fold_slices = [(zf[fold_ids == fi], yf[fold_ids == fi]) for fi in range(k_folds)] if k_folds > 1 else [(zf, yf)]

    # True z_raw L9 negative-tail probes converted into z_bin space (`z_raw + z_bin_offset`)!
    z_raw_neg7_bin = -7.0 + float(z_bin_offset)
    z_raw_neg3_bin = -3.0 + float(z_bin_offset)
    probe_neg = np.array([z_raw_neg7_bin, z_raw_neg3_bin], dtype=np.float64)
    if z_clean_hu is not None:
        zc_hu = np.asarray(z_clean_hu, dtype=np.float64).ravel()
        zc_hu = zc_hu[np.isfinite(zc_hu)] + float(z_bin_offset)
        neg_all = zc_hu if zc_hu.size >= 200 else zf[yf < 0.5]
    else:
        neg_all = zf[yf < 0.5]
    has_hu_q = int(neg_all.size) >= 200
    probe_hu = np.asarray(np.quantile(neg_all, [0.95, 0.99]), dtype=np.float64) if has_hu_q else None
    probe_shelf = np.array([z0 - 2.0], dtype=np.float64)

    best_feas: Optional[Tuple[float, float, float, float, float, float]] = None
    best_feas_obj = float("inf")
    best_feas_stats = (float("inf"), 1.0, 1.0, 1.0)
    # Plan-B.8 ([P0-CALIB-14]): Keep 0.015 (G71!) while unlocking upper s_mid_lo up to 0.90 + 15-bin CACBench-aligned ECE + anti-flat-shelf!
    for w_lo in (0.85, 1.50, 2.25, 3.00, 3.60, 4.20):
        for s_lo in (1.20, 1.60, 2.00, 2.60, 3.20):
            for s_mid_lo in (0.015, 0.03, 0.06, 0.12, 0.22, 0.40, 0.65, 0.90):
                # Fast true-z_raw L9 pre-check on negative tail (leave 1e-3 headroom for strict-rank guard)
                p_neg = _eval_asym_3zone_np(probe_neg, z0, s_lo, s_mid_lo, 1.0, 2.0, w_lo, 0.0)
                if float(p_neg[0]) >= (max_p_neg7 - 1e-3) or float(p_neg[1]) >= (max_p_neg3 - 1e-3):
                    continue
                for w_hi in (0.0, 0.25):
                    s_mid_hi_grid = (1.0,) if w_hi == 0.0 else (0.50, 1.20)
                    for s_mid_hi in s_mid_hi_grid:
                        # Plan-B.8.5 ([P0-CALIB-15]): Unlock natural Bayes right-slope s_hi >= 1.25 + 15-bin prior-balanced ECE!
                        for s_hi in (1.25, 1.85, 2.75, 4.0, 6.5):
                            fnlls, feces, fbriers, fe1s = [], [], [], []
                            for z_va, y_va in fold_slices:
                                if z_va.size == 0:
                                    continue
                                pv = np.clip(_eval_asym_3zone_np(z_va, z0, s_lo, s_mid_lo, s_mid_hi, s_hi, w_lo, w_hi), 1e-6, 1.0 - 1e-6)
                                pos_m = y_va > 0.5
                                neg_m = ~pos_m
                                n_pv = int(pos_m.sum())
                                n_nv = int(neg_m.sum())
                                if n_pv > 0 and n_nv > 0:
                                    w_bal = np.where(pos_m, 0.5 / float(n_pv), 0.5 / float(n_nv))
                                else:
                                    w_bal = np.full((z_va.size,), 1.0 / float(max(1, z_va.size)), dtype=np.float64)
                                row_nll = -(y_va * np.log(pv) + (1.0 - y_va) * np.log(1.0 - pv))
                                fnlls.append(float(np.sum(w_bal * row_nll)))
                                ece_50, br_f = _prior_weighted_ece_brier_np(pv, y_va, pos_prior=0.50, n_bins=15)
                                ec_15, _ = _ece_brier_np(pv, y_va, n_bins=15)
                                feces.append(0.70 * ece_50 + 0.30 * ec_15)
                                fbriers.append(br_f)
                                p_hi_e = _eval_asym_3zone_np(z_va + 0.15, z0, s_lo, s_mid_lo, s_mid_hi, s_hi, w_lo, w_hi)
                                p_lo_e = _eval_asym_3zone_np(z_va - 0.15, z0, s_lo, s_mid_lo, s_mid_hi, s_hi, w_lo, w_hi)
                                fe1s.append(float(np.sum(w_bal * np.abs(p_hi_e - p_lo_e))))
                            nll_v = float(np.mean(fnlls)) if fnlls else float("inf")
                            ece_v = float(np.mean(feces)) if feces else 1.0
                            br_v = float(np.mean(fbriers)) if fbriers else 1.0
                            e1_v = float(np.mean(fe1s)) if fe1s else 1.0
                            base_obj = (
                                2.40 * ece_v
                                + 0.60 * br_v
                                + 0.15 * nll_v
                                + 0.08 * e1_v
                                + 0.015 * max(0.0, s_lo - 2.2)
                                + 0.025 * max(0.0, 0.08 - s_mid_lo) / 0.08
                            )
                            if base_obj < best_feas_obj:
                                best_feas_obj = base_obj
                                best_feas = (s_lo, s_mid_lo, s_mid_hi, s_hi, w_lo, w_hi)
                                best_feas_stats = (nll_v, ece_v, br_v, e1_v)

    best_asym = best_feas
    best_stats = best_feas_stats

    if best_asym is None:
        target_logit = math.log(max_p_neg3 / max(1e-6, 1.0 - max_p_neg3)) - 0.20
        w_l = 0.25
        dist_lo = max(0.25, (z0 - w_l) - z_raw_neg3_bin)
        s_lo_req = max(1.6, (-target_logit) / dist_lo)
        best_asym = (float(s_lo_req), 0.03, 0.85, 2.0, w_l, 0.35)
        best_stats = (0.0, 0.0, 0.0, 0.0)

    s_lo_b, s_mid_lo_b, s_mid_hi_b, s_hi_b, w_lo_b, w_hi_b = best_asym
    # Build exact 256-knot strictly increasing z_bin grid containing z0 explicitly (widen lo_edge for w_lo_b <= 5.0)!
    z_min_g = min(-14.0, z_raw_neg7_bin - 2.0, z0 - max(8.0, w_lo_b + 3.0))
    z_max_g = max(14.0, z0 + 8.0)
    lo_edge = max(z_min_g + 0.5, min(z_raw_neg3_bin - 1.5, z0 - max(5.0, w_lo_b + 1.0)))
    hi_edge = min(z_max_g - 0.5, z0 + 5.0)
    g_left_far = np.linspace(z_min_g, lo_edge, 32, endpoint=False)
    g_left_mid = np.linspace(lo_edge, z0, 96, endpoint=False)
    g_right_mid = np.linspace(z0, hi_edge, 96, endpoint=False)
    g_right_far = np.linspace(hi_edge, z_max_g, 32, endpoint=True)
    lut_z = np.concatenate([g_left_far, g_left_mid, g_right_mid, g_right_far]).astype(np.float64)
    idx_z0 = int(np.argmin(np.abs(lut_z - z0)))
    lut_z[idx_z0] = z0
    for ii in range(idx_z0 - 1, -1, -1):
        if lut_z[ii] >= lut_z[ii + 1] - 1e-5:
            lut_z[ii] = lut_z[ii + 1] - 1e-4
    for ii in range(idx_z0 + 1, lut_z.size):
        if lut_z[ii] <= lut_z[ii - 1] + 1e-5:
            lut_z[ii] = lut_z[ii - 1] + 1e-4
    assert lut_z.size == 256 and bool(np.all(np.diff(lut_z) > 0.0))

    lut_p_base = _eval_asym_3zone_np(lut_z, z0, s_lo_b, s_mid_lo_b, s_mid_hi_b, s_hi_b, w_lo_b, w_hi_b)
    lut_p_base[idx_z0] = 0.50
    # Strictly increasing 256-knot LUT (NO 0.492 flat-shelf clamp & NO piecewise-constant IVAP overwrite -> 0 rank ties!)
    del ivap_lut
    eps_rank = 8e-4
    u_lo = np.linspace(0.0, 0.5, idx_z0 + 1, dtype=np.float64)
    u_hi = np.linspace(0.5, 1.0, lut_z.size - idx_z0, dtype=np.float64)
    lut_p = lut_p_base.copy()
    lut_p[: idx_z0 + 1] = (1.0 - eps_rank) * lut_p[: idx_z0 + 1] + eps_rank * u_lo
    lut_p[idx_z0:] = (1.0 - eps_rank) * lut_p[idx_z0:] + eps_rank * u_hi
    lut_p = np.round(np.clip(lut_p, 0.0, 1.0), 6)
    lut_p[idx_z0] = 0.50
    for ii in range(1, idx_z0):
        if lut_p[ii] <= lut_p[ii - 1]:
            lut_p[ii] = round(min(0.499999 - 1e-6 * (idx_z0 - 1 - ii), lut_p[ii - 1] + 2e-6), 6)
    for ii in range(idx_z0 - 1, -1, -1):
        if lut_p[ii] >= lut_p[ii + 1]:
            lut_p[ii] = round(max(0.0, lut_p[ii + 1] - 2e-6), 6)
    for ii in range(idx_z0 + 1, lut_z.size):
        if lut_p[ii] <= lut_p[ii - 1]:
            lut_p[ii] = round(min(1.0, lut_p[ii - 1] + 2e-6), 6)
    for ii in range(lut_z.size - 2, idx_z0, -1):
        if lut_p[ii] >= lut_p[ii + 1]:
            lut_p[ii] = round(max(0.500001, lut_p[ii + 1] - 2e-6), 6)
    assert bool(np.all(np.diff(lut_p) > 0.0)), "Non-strict LUT probabilities detected!"
    best_iv_blend = 0.0

    p_chk = np.interp(np.array([z_raw_neg7_bin, z_raw_neg3_bin, z0], dtype=np.float64), lut_z, lut_p)
    assert float(p_chk[0]) < max_p_neg7, f"L5/L9 violated at true z_raw=-7: p={p_chk[0]}"
    assert float(p_chk[1]) < max_p_neg3, f"L5/L9 violated at true z_raw=-3: p={p_chk[1]}"
    assert abs(float(p_chk[2]) - 0.50) < 1e-6, f"LUT decision anchor drift: p(z0)={p_chk[2]}"
    legacy_params = {
        "z_thr": round(float(z0), 6),
        "s_lo": round(float(s_lo_b), 6),
        "s_mid": round(float(s_mid_lo_b), 6),
        "s_hi": round(float(s_hi_b), 6),
        "w_mid": round(float(w_lo_b), 6),
    }
    return {
        "mode": "v240_3zone_monotonic",
        "lut_z": [round(float(v), 6) for v in lut_z.tolist()],
        "lut_p": [round(float(v), 6) for v in lut_p.tolist()],
        "params": legacy_params,
        "asym_params": {
            "z_thr": round(float(z0), 6),
            "s_lo": round(float(s_lo_b), 6),
            "s_mid_lo": round(float(s_mid_lo_b), 6),
            "s_mid_hi": round(float(s_mid_hi_b), 6),
            "s_hi": round(float(s_hi_b), 6),
            "w_lo": round(float(w_lo_b), 6),
            "w_hi": round(float(w_hi_b), 6),
        },
        "ivap_blend": round(float(best_iv_blend), 4),
        "z_bin_offset": round(float(z_bin_offset), 6),
        "cv_folds": int(k_folds),
        "nll": round(best_stats[0] if math.isfinite(best_stats[0]) else 0.0, 6),
        "cv_ece": round(best_stats[1], 6),
        "cv_brier": round(best_stats[2], 6),
        "cv_e1_proxy": round(best_stats[3], 6),
        "p_neg7": round(float(p_chk[0]), 6),
        "p_neg3": round(float(p_chk[1]), 6),
        "p_zthr": round(float(p_chk[2]), 6),
    }


def fit_promo_calibrator_v500(
    z_promo: Optional[np.ndarray],
    y_promo: Optional[np.ndarray],
    *,
    group_ids: Optional[Sequence[int]] = None,
    max_hn_fpr: float = 0.0030,
) -> Dict[str, Any]:
    """[ARB-7] Zero-coupling Promo true asymmetric 2-zone monotonic 128-knot LUT in raw `z_pr` space (`[-1.50, 3.50]`, 0 AI touch!)."""
    if z_promo is None or y_promo is None:
        return {"mode": "identity", "params": {"z_thr": 0.0, "s_lo": 1.0, "s_hi": 1.0}, "temp_promo": 1.0, "bias_promo": 0.0, "adopted": False}
    zp = np.asarray(z_promo, dtype=np.float64).ravel()
    yp = np.asarray(y_promo, dtype=np.float64).ravel()
    fin = np.isfinite(zp) & np.isfinite(yp)
    zp, yp = zp[fin], (yp[fin] >= 0.5).astype(np.float64)
    if zp.size < 32 or int((yp > 0.5).sum()) < 8 or int((yp < 0.5).sum()) < 16:
        return {"mode": "identity", "params": {"z_thr": 0.0, "s_lo": 1.0, "s_hi": 1.0}, "temp_promo": 1.0, "bias_promo": 0.0, "adopted": False, "n": int(zp.size)}

    fold_ids, k_folds = _make_group_folds_np(int(zp.size), group_ids, k_max=5)
    fold_slices = [(zp[fold_ids == fi], yp[fold_ids == fi]) for fi in range(k_folds)] if k_folds > 1 else [(zp, yp)]
    neg_z = zp[yp < 0.5]
    q_floor = float(np.quantile(neg_z, 1.0 - max_hn_fpr)) if neg_z.size >= 50 else 0.0

    # [ARB-7 / Plan-B.7 (#903)] Strictly enforce z_thr_pr >= q_floor(1 - 0.0030) (drop -0.04 sub-floor -> locks Q4 <= 0.055!)
    if neg_z.size >= 50:
        raw_cands: List[float] = [q_floor + dz for dz in (0.0, 0.04, 0.08, 0.14, 0.20, 0.28)]
    else:
        raw_cands = [0.0, -_LN2]
    z_hi_cap = max(3.50, float(q_floor) + 0.60)
    z_thr_cands = sorted({round(min(z_hi_cap, max(-1.50, float(v))), 5) for v in raw_cands})

    def _eval_asym_2zone_pr(z_in: np.ndarray, z_t: float, s_l: float, s_h: float) -> np.ndarray:
        dz = z_in - z_t
        z_cal = np.where(dz < 0.0, s_l * dz, s_h * dz)
        return 1.0 / (1.0 + np.exp(-np.clip(z_cal, -30.0, 30.0)))

    best_feas_cfg: Optional[Tuple[float, float, float]] = None
    best_feas_obj = float("inf")
    best_feas_diag = (1.0, 1.0, 1.0, 0.0, 0.0)
    best_fb_cfg: Optional[Tuple[float, float, float]] = None
    best_fb_obj = float("inf")
    best_fb_diag = (1.0, 1.0, 1.0, 0.0, 1.0)
    for z_t in z_thr_cands:
        for s_l in (0.50, 0.55, 0.65, 0.85, 1.05):
            # L9-style far-negative guard at z_raw = -7.0
            p_neg7 = 1.0 / (1.0 + math.exp(min(30.0, max(-30.0, s_l * (7.0 + z_t)))))
            if p_neg7 >= 0.045:
                continue
            for s_h in (1.60, 2.35, 3.25):
                feces, freces, fbriers, fnlls, fr50s, fprs, fp99s = [], [], [], [], [], [], []
                for zv, yv in fold_slices:
                    if zv.size == 0:
                        continue
                    pv = np.clip(_eval_asym_2zone_pr(zv, z_t, s_l, s_h), 1e-6, 1.0 - 1e-6)
                    pm = yv > 0.5
                    nm = ~pm
                    n_pv = int(pm.sum())
                    n_nv = int(nm.sum())
                    if n_pv > 0 and n_nv > 0:
                        w_bal = np.where(pm, 0.5 / float(n_pv), 0.5 / float(n_nv))
                    else:
                        w_bal = np.full((zv.size,), 1.0 / float(max(1, zv.size)), dtype=np.float64)
                    row_nll = -(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))
                    fnlls.append(float(np.sum(w_bal * row_nll)))
                    ec_b, br_b = _balanced_ece_brier_np(pv, yv, n_bins=10)
                    ec_r, _ = _ece_brier_np(pv, yv, n_bins=10)
                    feces.append(ec_b)
                    freces.append(ec_r)
                    fbriers.append(br_b)
                    if n_pv > 0:
                        fr50s.append(float((pv[pm] >= 0.5).mean()))
                    if n_nv > 0:
                        fprs.append(float((pv[nm] >= 0.5).mean()))
                        fp99s.append(float(np.quantile(pv[nm], 0.99)))
                ece_v = float(np.mean(feces)) if feces else 1.0
                rece_v = float(np.mean(freces)) if freces else 1.0
                br_v = float(np.mean(fbriers)) if fbriers else 1.0
                nll_v = float(np.mean(fnlls)) if fnlls else 1.0
                r50_v = float(np.mean(fr50s)) if fr50s else 0.0
                fpr_v = float(np.mean(fprs)) if fprs else 0.0
                p99_v = float(np.mean(fp99s)) if fp99s else 0.0
                base_obj = 1.60 * ece_v + 0.50 * br_v + 0.10 * nll_v - 1.00 * r50_v
                if fpr_v <= max_hn_fpr + 1e-9:
                    if base_obj < best_feas_obj:
                        best_feas_obj = base_obj
                        best_feas_cfg = (float(z_t), float(s_l), float(s_h))
                        best_feas_diag = (ece_v, br_v, nll_v, r50_v, fpr_v)
                fb_obj = base_obj + 100.0 * max(0.0, fpr_v - max_hn_fpr)
                if fb_obj < best_fb_obj:
                    best_fb_obj = fb_obj
                    best_fb_cfg = (float(z_t), float(s_l), float(s_h))
                    best_fb_diag = (ece_v, br_v, nll_v, r50_v, fpr_v)

    best_cfg = best_feas_cfg if best_feas_cfg is not None else best_fb_cfg
    best_diag = best_feas_diag if best_feas_cfg is not None else best_fb_diag

    if best_cfg is None:
        best_cfg = (0.0, 1.0, 1.0)
    z_thr_b, s_lo_b, s_hi_b = best_cfg
    # 128 strictly increasing knots in [-14.0, 14.0] with explicit snap at z_thr_b -> p=0.50!
    lut_z = np.linspace(-14.0, 14.0, 128, dtype=np.float64)
    idx_0 = int(np.argmin(np.abs(lut_z - z_thr_b)))
    lut_z[idx_0] = z_thr_b
    for ii in range(idx_0 - 1, -1, -1):
        if lut_z[ii] >= lut_z[ii + 1] - 1e-5:
            lut_z[ii] = lut_z[ii + 1] - 1e-4
    for ii in range(idx_0 + 1, lut_z.size):
        if lut_z[ii] <= lut_z[ii - 1] + 1e-5:
            lut_z[ii] = lut_z[ii - 1] + 1e-4
    lut_p_raw = _eval_asym_2zone_pr(lut_z, z_thr_b, s_lo_b, s_hi_b)
    lut_p_raw[idx_0] = 0.50
    eps_r = 4e-4
    u_lo = np.linspace(0.0, 0.5, idx_0 + 1, dtype=np.float64)
    u_hi = np.linspace(0.5, 1.0, lut_z.size - idx_0, dtype=np.float64)
    lut_p = lut_p_raw.copy()
    lut_p[: idx_0 + 1] = (1.0 - eps_r) * lut_p[: idx_0 + 1] + eps_r * u_lo
    lut_p[idx_0:] = (1.0 - eps_r) * lut_p[idx_0:] + eps_r * u_hi
    lut_p = np.round(np.clip(lut_p, 0.0, 1.0), 6)
    lut_p[idx_0] = 0.50
    for ii in range(1, idx_0):
        if lut_p[ii] <= lut_p[ii - 1]:
            lut_p[ii] = round(min(0.499999 - 1e-6 * (idx_0 - 1 - ii), lut_p[ii - 1] + 2e-6), 6)
    for ii in range(idx_0 - 1, -1, -1):
        if lut_p[ii] >= lut_p[ii + 1]:
            lut_p[ii] = round(max(0.0, lut_p[ii + 1] - 2e-6), 6)
    for ii in range(idx_0 + 1, lut_p.size):
        if lut_p[ii] <= lut_p[ii - 1]:
            lut_p[ii] = round(min(1.0, lut_p[ii - 1] + 2e-6), 6)
    for ii in range(lut_p.size - 2, idx_0, -1):
        if lut_p[ii] >= lut_p[ii + 1]:
            lut_p[ii] = round(max(0.500001, lut_p[ii + 1] - 2e-6), 6)
    assert bool(np.all(np.diff(lut_z) > 0.0)) and bool(np.all(np.diff(lut_p) > 0.0))
    return {
        "mode": "v240_3zone_monotonic",
        "submode": "v230_asym_2zone_monotonic",
        "lut_z": [round(float(v), 6) for v in lut_z.tolist()],
        "lut_p": [round(float(v), 6) for v in lut_p.tolist()],
        "params": {"z_thr": round(z_thr_b, 6), "s_lo": round(s_lo_b, 6), "s_hi": round(s_hi_b, 6)},
        "temp_promo": round(1.0 / max(1e-6, s_lo_b), 5),
        "bias_promo": round(-z_thr_b, 5),
        "q_hn_floor": round(q_floor, 5),
        "cv_bal_ece": round(best_diag[0], 6),
        "cv_bal_brier": round(best_diag[1], 6),
        "cv_pos_r50": round(best_diag[3], 6),
        "cv_nonpr_fpr": round(best_diag[4], 6),
        "n": int(zp.size),
        "adopted": True,
    }


def _eval_ivap_mid_np(z: np.ndarray, lut: IvapLutF32) -> np.ndarray:
    zf = np.asarray(z, dtype=np.float64)
    kx = np.asarray(lut.knots_x, dtype=np.float64)
    p0 = np.interp(zf, kx, np.asarray(lut.p0, dtype=np.float64))
    p1 = np.interp(zf, kx, np.asarray(lut.p1, dtype=np.float64))
    return np.clip(p1 / np.maximum(1e-9, 1.0 - p0 + p1), 0.0, 1.0)


def fit_plateau_3zone_posterior_calibrator(
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    z_bin_offset: float = 0.0,
    group_ids: Optional[Sequence[int]] = None,
    ivap_lut: Optional[IvapLutF32] = None,
) -> Dict[str, Any]:
    """Dual-Layer true posterior calibrator with free `z_p50` center (5-fold group-disjoint CV)."""
    zf = np.asarray(z_fit, dtype=np.float64) + float(z_bin_offset)
    yf = np.asarray(y_fit, dtype=np.float64)
    n = int(zf.size)
    fold_ids, k_folds = _make_group_folds_np(n, group_ids, k_max=5)
    fold_slices = [(zf[fold_ids == fi], yf[fold_ids == fi]) for fi in range(k_folds)] if k_folds > 1 else [(zf, yf)]

    raw_p = np.clip(1.0 / (1.0 + np.exp(-np.clip(zf, -30.0, 30.0))), 1e-6, 1.0 - 1e-6)
    raw_bce = float(-np.mean(yf * np.log(raw_p) + (1.0 - yf) * np.log(1.0 - raw_p))) if n > 0 else 0.0

    # Candidate free z_p50 centers around empirical 50% crossing
    z_cands: List[float] = [0.0]
    if n >= 8:
        q_pts = np.quantile(zf, np.linspace(0.15, 0.95, 9))
        z_cands.extend(float(v) for v in q_pts)
        if ivap_lut is not None:
            iv_mid = _eval_ivap_mid_np(np.asarray(ivap_lut.knots_x, dtype=np.float64), ivap_lut)
            idx50 = int(np.argmin(np.abs(iv_mid - 0.5)))
            z_cands.append(float(ivap_lut.knots_x[idx50]))
    z_cands = sorted(set(round(v, 3) for v in z_cands if math.isfinite(v)))

    iv_ref_grid: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if ivap_lut is not None and n >= 8:
        q01, q99 = float(np.quantile(zf, 0.01)), float(np.quantile(zf, 0.99))
        zg = np.linspace(q01, max(q01 + 1e-3, q99), 128, dtype=np.float64)
        iv_ref_grid = (zg, _eval_ivap_mid_np(zg, ivap_lut))

    best_cfg: Dict[str, float] = {"z_thr": 0.0, "s_lo": 1.0, "s_mid": 1.0, "s_hi": 1.0, "w_mid": 0.5}
    best_obj = float("inf")
    best_nll = raw_bce
    for z0 in z_cands:
        for w_mid in (0.25, 0.75, 1.50):
            for s_mid in (0.4, 0.8, 1.2, 1.8):
                for s_lo in (0.5, 1.0, 1.6, 2.5):
                    for s_hi in (0.5, 1.0, 1.6, 2.5):
                        cand = {"z_thr": z0, "s_lo": s_lo, "s_mid": s_mid, "s_hi": s_hi, "w_mid": w_mid}
                        fnlls = []
                        for z_va, y_va in fold_slices:
                            if z_va.size == 0:
                                continue
                            pv = np.clip(_eval_plateau_3zone(z_va, cand), 1e-6, 1.0 - 1e-6)
                            fnlls.append(float(-np.mean(y_va * np.log(pv) + (1.0 - y_va) * np.log(1.0 - pv))))
                        nll = float(np.mean(fnlls)) if fnlls else float("inf")
                        iv_pen = 0.0
                        if iv_ref_grid is not None:
                            p_g = _eval_plateau_3zone(iv_ref_grid[0], cand)
                            iv_pen = 0.15 * float(np.mean((p_g - iv_ref_grid[1]) ** 2))
                        obj = nll + iv_pen
                        if obj < best_obj:
                            best_obj = obj
                            best_nll = nll
                            best_cfg = cand

    # Continuous polish of (z_thr, s_lo, s_mid, s_hi, w_mid) via L-BFGS to tighten NLL & IVAP match
    if n >= 16:
        z_t = torch.from_numpy(zf).float()
        y_t = torch.from_numpy(yf).float()
        p_z0 = nn.Parameter(torch.tensor(float(best_cfg["z_thr"]), dtype=torch.float32))
        p_slo = nn.Parameter(torch.tensor(math.log(max(0.05, float(best_cfg["s_lo"]))), dtype=torch.float32))
        p_smid = nn.Parameter(torch.tensor(math.log(max(0.05, float(best_cfg["s_mid"]))), dtype=torch.float32))
        p_shi = nn.Parameter(torch.tensor(math.log(max(0.05, float(best_cfg["s_hi"]))), dtype=torch.float32))
        p_wm = nn.Parameter(torch.tensor(math.log(max(0.05, float(best_cfg["w_mid"]))), dtype=torch.float32))
        zg_t = torch.from_numpy(iv_ref_grid[0]).float() if iv_ref_grid is not None else None
        iv_t = torch.from_numpy(iv_ref_grid[1]).float() if iv_ref_grid is not None else None
        opt_p = torch.optim.LBFGS([p_z0, p_slo, p_smid, p_shi, p_wm], lr=0.5, max_iter=30, line_search_fn="strong_wolfe")

        def _eval_t(zt: torch.Tensor) -> torch.Tensor:
            slo = torch.exp(p_slo).clamp(0.05, 8.0)
            smid = torch.exp(p_smid).clamp(0.05, 8.0)
            shi = torch.exp(p_shi).clamp(0.05, 8.0)
            wm = torch.exp(p_wm).clamp(0.05, 4.0)
            d = zt - p_z0
            return torch.where(d < -wm, slo * (d + wm) - smid * wm, torch.where(d > wm, shi * (d - wm) + smid * wm, smid * d))

        def _closure() -> torch.Tensor:
            opt_p.zero_grad()
            logits = _eval_t(z_t)
            loss = F.binary_cross_entropy_with_logits(logits, y_t)
            if zg_t is not None and iv_t is not None:
                loss = loss + 1.50 * F.mse_loss(torch.sigmoid(_eval_t(zg_t)), iv_t)
            loss.backward()
            return loss

        with torch.enable_grad():
            try:
                opt_p.step(_closure)
            except Exception:
                pass
        cand_pol = {
            "z_thr": float(p_z0.detach().item()),
            "s_lo": float(torch.exp(p_slo).clamp(0.05, 8.0).detach().item()),
            "s_mid": float(torch.exp(p_smid).clamp(0.05, 8.0).detach().item()),
            "s_hi": float(torch.exp(p_shi).clamp(0.05, 8.0).detach().item()),
            "w_mid": float(torch.exp(p_wm).clamp(0.05, 4.0).detach().item()),
        }
        if all(math.isfinite(v) for v in cand_pol.values()):
            fnlls_p = []
            for z_va, y_va in fold_slices:
                if z_va.size == 0:
                    continue
                pv = np.clip(_eval_plateau_3zone(z_va, cand_pol), 1e-6, 1.0 - 1e-6)
                fnlls_p.append(float(-np.mean(y_va * np.log(pv) + (1.0 - y_va) * np.log(1.0 - pv))))
            nll_p = float(np.mean(fnlls_p)) if fnlls_p else float("inf")
            if math.isfinite(nll_p) and nll_p <= min(best_nll + 0.01, raw_bce + 0.01):
                best_cfg = cand_pol
                best_nll = nll_p

    iv_mean_abs, iv_max_abs = float("nan"), float("nan")
    if iv_ref_grid is not None:
        diff = np.abs(_eval_plateau_3zone(iv_ref_grid[0], best_cfg) - iv_ref_grid[1])
        iv_mean_abs = float(np.mean(diff))
        iv_max_abs = float(np.max(diff))
    p_chk = _eval_plateau_3zone(np.array([-7.0, -3.0, float(best_cfg["z_thr"])], dtype=np.float64), best_cfg)
    return {
        "params": {k: round(float(v), 6) for k, v in best_cfg.items()},
        "z_bin_offset": round(float(z_bin_offset), 6),
        "cv_folds": int(k_folds),
        "nll": round(best_nll if math.isfinite(best_nll) else 0.0, 6),
        "raw_bce": round(raw_bce, 6),
        "p_neg7": round(float(p_chk[0]), 6),
        "p_neg3": round(float(p_chk[1]), 6),
        "p_z50": round(float(p_chk[2]), 6),
        "ivap_mean_abs": round(iv_mean_abs, 6) if math.isfinite(iv_mean_abs) else None,
        "ivap_max_abs": round(iv_max_abs, 6) if math.isfinite(iv_max_abs) else None,
    }


def fit_host_fp32_ivap_lut_v500(z_fit: np.ndarray, y_fit: np.ndarray) -> IvapLutF32:
    """Fast exact inductive Venn-Abers (IVAP) FP32 monotonic LUT (`3,072 B`) w/ Laplace tail smoothing."""
    zf = np.asarray(z_fit, dtype=np.float64)
    yf = np.asarray(y_fit, dtype=np.float64)
    K = 256
    if zf.size < 4:
        edges = np.linspace(-8.0, 8.0, K, dtype=np.float32)
        p0 = 1.0 / (1.0 + np.exp(-edges.astype(np.float64)))
        return IvapLutF32(
            knots_x=edges,
            p0=np.clip(p0 - 0.05, 0.0, 1.0).astype(np.float32),
            p1=np.clip(p0 + 0.05, 0.0, 1.0).astype(np.float32),
        )

    # Quantile-adaptive knots blending empirical mass + [-3.0, +4.5] boundary/tail focus
    q_grid = np.linspace(0.0, 1.0, K - 64)
    k_q = np.quantile(zf, q_grid)
    k_bnd = np.linspace(-3.0, 4.5, 64)
    edges = np.sort(np.concatenate([k_q, k_bnd])).astype(np.float32)
    if edges.size != K:
        edges = np.linspace(float(edges[0]), float(edges[-1]), K, dtype=np.float32)

    order = np.argsort(zf, kind="mergesort")
    zs = zf[order]
    ys = np.clip(yf[order], 0.0, 1.0)
    n = int(ys.size)

    # Exact O(N) prefix PAV + suffix PAV stacks for O(n_blocks) exact IVAP evaluation at all K=256 knots!
    positions = [int(np.searchsorted(zs, float(xk), side="left")) for xk in edges.astype(np.float64)]
    uniq_pos = sorted(set(positions))
    pref_at: Dict[int, List[Tuple[float, float]]] = {}
    blocks: List[List[float]] = []
    p_cursor = 0
    for idx in range(n + 1):
        while p_cursor < len(uniq_pos) and uniq_pos[p_cursor] == idx:
            pref_at[idx] = [(b[0], b[1]) for b in blocks]
            p_cursor += 1
        if idx == n:
            break
        blocks.append([float(ys[idx]), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b1 = blocks.pop()
            blocks[-1][0] += b1[0]
            blocks[-1][1] += b1[1]

    # Backward suffix PAV (maintains non-decreasing means from left to right = reversed non-increasing)
    suff_at: Dict[int, List[Tuple[float, float]]] = {}
    s_blocks: List[List[float]] = []
    rev_pos = list(reversed(uniq_pos))
    s_cursor = 0
    for idx in range(n, -1, -1):
        while s_cursor < len(rev_pos) and rev_pos[s_cursor] == idx:
            suff_at[idx] = [(b[0], b[1]) for b in reversed(s_blocks)]
            s_cursor += 1
        if idx == 0:
            break
        s_blocks.append([float(ys[idx - 1]), 1.0])
        while len(s_blocks) >= 2 and (s_blocks[-1][0] / s_blocks[-1][1]) > (s_blocks[-2][0] / s_blocks[-2][1]):
            b1 = s_blocks.pop()
            s_blocks[-1][0] += b1[0]
            s_blocks[-1][1] += b1[1]

    def _merge_eval(pos: int, xk: float, y_pseudo: float) -> float:
        st: List[List[float]] = [[sy, cn, 0.0] for sy, cn in pref_at[pos]]
        st.append([y_pseudo, 1.0, 1.0])
        while len(st) >= 2 and (st[-2][0] / st[-2][1]) > (st[-1][0] / st[-1][1]):
            b1 = st.pop()
            st[-1][0] += b1[0]
            st[-1][1] += b1[1]
            st[-1][2] += b1[2]
        for sy, cn in suff_at[pos]:
            st.append([sy, cn, 0.0])
            while len(st) >= 2 and (st[-2][0] / st[-2][1]) > (st[-1][0] / st[-1][1]):
                b1 = st.pop()
                st[-1][0] += b1[0]
                st[-1][1] += b1[1]
                st[-1][2] += b1[2]
        for sy, cn, hq in st:
            if hq > 0.5:
                # Gentle Laplace tail smoothing so sparse negative tails keep ivap_mid(-3) < 0.018
                if xk <= -2.0 and cn < 120.0:
                    w_lap = max(0.0, (120.0 - cn) * 0.08)
                    p_prior = 1.0 / (1.0 + math.exp(-min(max(xk - 1.5, -20.0), 20.0)))
                    return float((sy + w_lap * p_prior) / max(1.0, cn + w_lap))
                return float(sy / max(1.0, cn))
        return float(y_pseudo)

    p0_arr = np.empty(K, dtype=np.float64)
    p1_arr = np.empty(K, dtype=np.float64)
    for ki, xk in enumerate(edges.astype(np.float64)):
        pos = positions[ki]
        p0_arr[ki] = _merge_eval(pos, float(xk), 0.0)
        p1_arr[ki] = _merge_eval(pos, float(xk), 1.0)
    p0_f = np.maximum.accumulate(np.clip(p0_arr, 0.0, 1.0)).astype(np.float32)
    p1_f = np.maximum(p0_f, np.maximum.accumulate(np.clip(p1_arr, 0.0, 1.0)).astype(np.float32))
    lut = IvapLutF32(knots_x=edges, p0=p0_f, p1=p1_f)
    assert len(lut.pack_bytes()) == 3072
    return lut


def _select_meta_top_cols_inside_fold(
    head: nn.Module,
    zf_tr: torch.Tensor,
    xf_tr: torch.Tensor,
    mf_tr: torch.Tensor,
    yf_tr: torch.Tensor,
) -> Optional[List[int]]:
    """Inside-fold polarity-aligned top-K column selector for capped Meta heads (`meta_av`: 5 risk + 3 prot)."""
    max_cols = getattr(head, "max_active_cols", None)
    if max_cols is None:
        return None
    in_dim = int(getattr(head, "in_dim", xf_tr.shape[1]))
    if int(max_cols) >= in_dim:
        return None
    with torch.no_grad():
        gm = torch.nan_to_num(mf_tr.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        feat_m = torch.matmul(gm, head.group_map.float()).clamp(0.0, 1.0) > 0.5  # type: ignore[operator]
        resid = (yf_tr.float() - torch.sigmoid(zf_tr.float())).cpu().numpy()
        x_np = torch.nan_to_num(xf_tr.float(), nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy()
        obs_np = feat_m.cpu().numpy()
        is_risk_np = head.is_risk.detach().cpu().numpy() >= 0.5  # type: ignore[union-attr]
        y_neg_np = yf_tr.detach().cpu().numpy() < 0.5

        risk_scores: List[Tuple[float, int]] = []
        prot_scores: List[Tuple[float, int]] = []
        for j in range(in_dim):
            obs = obs_np[:, j]
            if int(obs.sum()) < 8:
                sc = -1e9
            else:
                neg_obs = obs & y_neg_np
                mu_j = float(np.median(x_np[neg_obs, j])) if int(neg_obs.sum()) >= 4 else float(np.median(x_np[obs, j]))
                u = np.maximum(0.0, x_np[obs, j] - mu_j)
                r_o = resid[obs]
                u_std = float(np.std(u))
                r_std = float(np.std(r_o))
                if u_std < 1e-7 or r_std < 1e-7:
                    sc = 0.0
                else:
                    corr = float(np.mean((u - np.mean(u)) * (r_o - np.mean(r_o))) / (u_std * r_std))
                    sc = corr if bool(is_risk_np[j]) else (-corr)
            if bool(is_risk_np[j]):
                risk_scores.append((sc, j))
            else:
                prot_scores.append((sc, j))
        risk_scores.sort(key=lambda t: (-t[0], t[1]))
        prot_scores.sort(key=lambda t: (-t[0], t[1]))
        k_tot = int(max_cols)
        n_risk = min(len(risk_scores), max(1, (k_tot * 5 + 4) // 8))
        n_prot = min(len(prot_scores), k_tot - n_risk)
        chosen = [j for _, j in risk_scores[:n_risk]] + [j for _, j in prot_scores[:n_prot]]
        rem = [j for _, j in (risk_scores[n_risk:] + prot_scores[n_prot:])]
        for j in rem:
            if len(chosen) >= k_tot:
                break
            chosen.append(j)
        return sorted(chosen[:k_tot])


META_AI_R2_MASKED_COLS_V500: Tuple[int, ...] = (35, 38, 42, 45, 46)


def _apply_meta_r2_col_mask_v500(head: nn.Module) -> None:
    """Mask Rubric v3.0 R2 non-causal protective confounders `[35,38,42,45,46]` on `meta_t_ai` (48-d)."""
    if int(getattr(head, "in_dim", 0)) == 48 and hasattr(head, "active_col_mask"):
        with torch.no_grad():
            for ci in META_AI_R2_MASKED_COLS_V500:
                if 0 <= ci < int(head.active_col_mask.numel()):
                    head.active_col_mask[ci] = 0.0  # type: ignore[index]


def _fit_meta_empirical_buffers_inside_fold(
    head: nn.Module,
    zf_tr: torch.Tensor,
    xf_tr: torch.Tensor,
    mf_tr: torch.Tensor,
    yf_tr: torch.Tensor,
) -> None:
    """Populate `mu_hu` (prot q=0.75), empirical quantile `knots`/`inv_w`, top-K & Rubric v3.0 R2 mask inside fold."""
    top_cols = _select_meta_top_cols_inside_fold(head, zf_tr, xf_tr, mf_tr, yf_tr)
    neg_mask = yf_tr < 0.5
    x_neg = xf_tr[neg_mask] if int(neg_mask.sum().item()) >= 4 else xf_tr
    m_neg = mf_tr[neg_mask] if int(neg_mask.sum().item()) >= 4 else mf_tr
    fit_fn = getattr(head, "fit_empirical_stats", None)
    if callable(fit_fn):
        try:
            fit_fn(x_neg, top_k_cols=top_cols, group_mask=m_neg)
            _apply_meta_r2_col_mask_v500(head)
            return
        except Exception:
            pass
    # Clean fallback when model head doesn't expose fit_empirical_stats
    with torch.no_grad():
        dev = head.mu_hu.device  # type: ignore[union-attr]
        in_d = int(head.in_dim)  # type: ignore[arg-type]
        n_k = int(head.n_knots)  # type: ignore[arg-type]
        gm = torch.nan_to_num(mf_tr.float(), nan=0.0).clamp(0.0, 1.0)
        feat_m = (torch.matmul(gm, head.group_map.float()).clamp(0.0, 1.0) > 0.5).cpu().numpy()  # type: ignore[operator]
        x_np = torch.nan_to_num(xf_tr.float(), nan=0.0).cpu().numpy()
        y_neg_np = (yf_tr.detach().cpu().numpy() < 0.5)
        is_risk_np = head.is_risk.detach().cpu().numpy() if hasattr(head, "is_risk") else np.ones(in_d, dtype=np.float32)  # type: ignore[union-attr]
        mu_v = np.zeros(in_d, dtype=np.float32)
        kn_v = np.zeros((in_d, n_k), dtype=np.float32)
        iw_v = np.ones((in_d, n_k), dtype=np.float32)
        for j in range(in_d):
            obs = feat_m[:, j]
            neg_o = obs & y_neg_np
            col_mu = x_np[neg_o, j] if int(neg_o.sum()) >= 4 else (x_np[obs, j] if int(obs.sum()) > 0 else np.zeros(1))
            q_c = 0.50 if float(is_risk_np[j]) >= 0.5 else 0.75
            mu_v[j] = float(np.quantile(col_mu, q_c))
            u = np.maximum(0.0, (x_np[obs, j] if int(obs.sum()) > 0 else col_mu) - mu_v[j])
            if n_k == 3:
                qs = np.quantile(u, [0.10, 0.50, 0.85, 0.95])
                kn_v[j] = qs[:3]
                spans = np.maximum(1e-3, np.diff(qs))
                iw_v[j] = 1.0 / spans
            else:
                q15, q90 = np.quantile(u, [0.15, 0.90])
                kn_v[j, 0] = q15
                iw_v[j, 0] = 1.0 / max(1e-3, float(q90 - q15))
        head.mu_hu.copy_(torch.from_numpy(mu_v).to(dev))  # type: ignore[union-attr]
        head.knots.copy_(torch.from_numpy(kn_v).to(dev))  # type: ignore[union-attr]
        head.inv_w.copy_(torch.from_numpy(iw_v).to(dev))  # type: ignore[union-attr]
        if top_cols is not None and hasattr(head, "active_col_mask"):
            act = torch.zeros((in_d,), dtype=torch.float32, device=dev)
            for idx_c in top_cols:
                if 0 <= int(idx_c) < in_d:
                    act[int(idx_c)] = 1.0
            head.active_col_mask.copy_(act)  # type: ignore[union-attr]
        _apply_meta_r2_col_mask_v500(head)


def _check_meta_4corner_min_dz(head: nn.Module, dev: torch.device) -> float:
    """Certify worst-case `dz_fused/dz >= 1.0` across all 4 extreme `(d_pos, d_neg)` corners on `[-15, 15]`."""
    z_grid = torch.linspace(-15.0, 15.0, 301, device=dev, dtype=torch.float32)
    z_thr = float(head.z_thr.item()) if hasattr(head, "z_thr") else 0.0  # type: ignore[union-attr]
    z_off = (float(head.z_add_ln2.item()) * math.log(2.0)) if hasattr(head, "z_add_ln2") else 0.0  # type: ignore[union-attr]
    k_neg = float(getattr(head, "k_neg", 0.25))
    k_pos = float(getattr(head, "k_pos", 0.25))
    m_pos = float(getattr(head, "m_pos", 4.0))
    m_neg = float(getattr(head, "m_neg", 2.0))
    min_dz = float("inf")
    for dp, dn in ((0.0, 0.0), (m_pos, 0.0), (0.0, m_neg), (m_pos, m_neg)):
        z_r = z_grid.detach().clone().requires_grad_(True)
        z_rel = z_r + z_off - z_thr
        g_pos = 1.0 / (1.0 + k_neg * F.relu(-z_rel).pow(2))
        g_neg = 1.0 / (1.0 + k_pos * F.relu(z_rel - 1.5).pow(2))
        zf = z_r + (g_pos * dp - g_neg * dn)
        dz = float(torch.autograd.grad(zf.sum(), z_r)[0].min().item())
        if dz < min_dz:
            min_dz = dz
    return float(min_dz)


def _fit_single_meta_head(
    head: nn.Module,
    z_fit: Union[torch.Tensor, np.ndarray],
    x_fit: Union[torch.Tensor, np.ndarray],
    m_fit: Union[torch.Tensor, np.ndarray],
    y_fit: Union[torch.Tensor, np.ndarray],
    up_ids: Sequence[int],
    *,
    video_ids: Optional[Sequence[Any]] = None,
    clean_sec_neg_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    n_folds: int = 5,
    min_gain: float = 1e-4,
    slope_l2_grid: Optional[Sequence[float]] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Meta-V5 single-head UP/video-disjoint fit: R2 mask + m_neg=0.85 + fold-only b_prior + 4x prot L2 + Q11 recall/clean-sec gate."""
    dev = next(head.parameters()).device
    zf = torch.as_tensor(z_fit, dtype=torch.float32, device=dev).reshape(-1)
    xf = torch.as_tensor(x_fit, dtype=torch.float32, device=dev)
    mf = torch.as_tensor(m_fit, dtype=torch.float32, device=dev)
    yf = torch.as_tensor(y_fit, dtype=torch.float32, device=dev).reshape(-1)
    n = int(zf.numel())
    is_meta_ai = int(getattr(head, "in_dim", 0)) == 48
    if is_meta_ai and hasattr(head, "m_neg"):
        head.m_neg = 0.85  # type: ignore[assignment]

    head.set_identity_fallback()  # type: ignore[operator]
    with torch.no_grad():
        drift_init = float((head(zf, xf, mf) - zf).abs().max().item()) if n > 0 else 0.0
    base_loss = float(F.binary_cross_entropy_with_logits(zf, yf).item()) if n > 0 else 0.0
    base_auroc = _roc_auc_np(yf.detach().cpu().numpy(), zf.detach().cpu().numpy()) if n > 0 else 0.5
    z_thr_eval = (
        float(head.z_thr.item()) - (float(head.z_add_ln2.item()) * math.log(2.0) if hasattr(head, "z_add_ln2") else 0.0)
        if hasattr(head, "z_thr")
        else 0.0
    )
    y_np_all = yf.detach().cpu().numpy() if n > 0 else np.zeros((0,), dtype=np.float32)
    z_np_all = zf.detach().cpu().numpy() if n > 0 else np.zeros((0,), dtype=np.float32)
    pos_m_all = y_np_all > 0.5
    n_pos_all = int(pos_m_all.sum())
    base_pos_rec = float((z_np_all[pos_m_all] >= z_thr_eval).mean()) if n_pos_all > 0 else 1.0
    cs_mask_np: Optional[np.ndarray] = None
    if clean_sec_neg_mask is not None:
        csm = np.asarray(clean_sec_neg_mask, dtype=bool).reshape(-1)
        if csm.size == n:
            cs_mask_np = csm & (y_np_all < 0.5)
    n_clean_sec_neg = int(cs_mask_np.sum()) if cs_mask_np is not None else 0
    base_clean_sec_fpr = float((z_np_all[cs_mask_np] >= z_thr_eval).mean()) if (cs_mask_np is not None and n_clean_sec_neg > 0) else 0.0

    # Resolve UP/video-disjoint group IDs (fallback to video_ids hash whenever up_id <= 0!)
    resolved_groups: List[int] = []
    for i in range(n):
        u_raw = int(up_ids[i]) if i < len(up_ids) else -1
        if u_raw > 0:
            resolved_groups.append(u_raw)
        elif video_ids is not None and i < len(video_ids) and str(video_ids[i]).strip():
            resolved_groups.append(_hash_fallback_group_id_v500(f"vid:{video_ids[i]}"))
        else:
            resolved_groups.append(-1)

    uniq_groups = sorted(set(g for g in resolved_groups if g > 0))
    if len(uniq_groups) < 2 or n < 16:
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift_init,
            "base_loss": round(base_loss, 6),
            "meta_loss": round(base_loss, 6),
            "base_auroc": round(base_auroc, 6),
            "meta_auroc": round(base_auroc, 6),
            "base_pos_recall": round(base_pos_rec, 6),
            "meta_pos_recall": round(base_pos_rec, 6),
            "m_neg": float(getattr(head, "m_neg", 2.0)),
            "r2_masked_cols": list(META_AI_R2_MASKED_COLS_V500) if is_meta_ai else [],
        }

    k_folds = max(2, min(int(n_folds), len(uniq_groups)))
    g_to_fold = {g: (i % k_folds) for i, g in enumerate(uniq_groups)}
    folds = np.array([g_to_fold.get(g, i % k_folds) for i, g in enumerate(resolved_groups)], dtype=np.int64)

    for p in head.parameters():
        p.requires_grad_(True)
    head.set_active(True)  # type: ignore[operator]

    l2_grid = (
        tuple(float(v) for v in slope_l2_grid)
        if slope_l2_grid is not None
        else ((1e-3, 1e-2) if (fast_mode or n < 64) else (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1))
    )
    lbfgs_iters = 15 if (fast_mode or n < 64) else 35
    adam_steps = 40 if (fast_mode or n < 64) else 160

    def _slope_l2() -> torch.Tensor:
        pen = zf.new_tensor(0.0)
        is_risk_b = getattr(head, "is_risk", None)
        for pn, pp in head.named_parameters():
            if "slope" in pn.lower() or "w_pos" in pn.lower() or "w_neg" in pn.lower():
                sp2 = F.softplus(pp.float()) ** 2
                if is_risk_b is not None and sp2.shape[0] == is_risk_b.shape[0]:
                    # 4x asymmetric L2 on protective columns to prevent base-rate drift suppression!
                    w_asym = torch.where(is_risk_b.to(sp2.device) >= 0.5, 1.0, 4.0)
                    while w_asym.ndim < sp2.ndim:
                        w_asym = w_asym.unsqueeze(-1)
                    pen = pen + (w_asym * sp2).sum()
                else:
                    pen = pen + sp2.sum()
        return pen

    def _meta_train_loss(pred: torch.Tensor, z_s: torch.Tensor, y_s: torch.Tensor, b_prior: torch.Tensor, l2_lam: float) -> torch.Tensor:
        # Fold-internal b_prior absorbs dataset base-rate shift during BCE (NEVER deployed!)
        loss = F.binary_cross_entropy_with_logits(pred + b_prior, y_s) + float(l2_lam) * _slope_l2() + 1e-3 * (b_prior ** 2)
        pos_m = y_s > 0.5
        neg_m = y_s < 0.5
        n_p = int(pos_m.sum().item())
        n_n = int(neg_m.sum().item())
        if n_p >= 2 and n_n >= 2:
            p_pos = pred[pos_m]
            p_neg = pred[neg_m]
            if n_p > 128:
                p_pos = p_pos[torch.linspace(0, n_p - 1, 128, device=pred.device).long()]
            if n_n > 128:
                p_neg = p_neg[torch.linspace(0, n_n - 1, 128, device=pred.device).long()]
            l_rank = F.softplus(1.0 - (p_pos.unsqueeze(1) - p_neg.unsqueeze(0))).mean()
            loss = loss + 0.25 * l_rank
        if n_p >= 1:
            # Positive-recall non-negative regularizer: penalize downward Meta shift on true positives!
            dz_pos = pred[pos_m] - z_s[pos_m]
            loss = loss + 0.35 * F.relu(-dz_pos).pow(2).mean()
        return loss

    def _fit_scalar_prior_np(z_tr_t: torch.Tensor, y_tr_t: torch.Tensor) -> float:
        """Fit 1-DOF fold-internal prior shift on (z_tr, y_tr) strictly for shift-invariant OOF BCE comparison (NEVER deployed)."""
        b_s = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        opt_b = torch.optim.LBFGS([b_s], lr=1.0, max_iter=15, line_search_fn="strong_wolfe")

        def _cl_b() -> torch.Tensor:
            opt_b.zero_grad(set_to_none=True)
            lb = F.binary_cross_entropy_with_logits(z_tr_t + b_s, y_tr_t) + 1e-3 * (b_s ** 2)
            lb.backward()
            return lb

        with torch.enable_grad():
            try:
                opt_b.step(_cl_b)
            except Exception:
                pass
        val_b = float(b_s.detach().item())
        return val_b if math.isfinite(val_b) else 0.0

    def _optimize_on_split(
        z_s: torch.Tensor,
        x_s: torch.Tensor,
        m_s: torch.Tensor,
        y_s: torch.Tensor,
        l2_lam: float,
        *,
        warm_start: bool = False,
    ) -> float:
        # Init w_slope_raw=-4.0 (softplus=0.018, grad sigmoid=0.018 avoids -8.0 flat-saddle lock!)
        with torch.no_grad():
            if hasattr(head, "w_slope_raw"):
                if warm_start:
                    head.w_slope_raw.clamp_(min=-4.5, max=2.0)  # type: ignore[union-attr]
                else:
                    head.w_slope_raw.fill_(-4.0)  # type: ignore[union-attr]
        b_prior = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        with torch.no_grad():
            init_pred = head(z_s, x_s, m_s)
            init_obj = float(_meta_train_loss(init_pred, z_s, y_s, b_prior, l2_lam).item())
        params = [p for p in head.parameters() if p.requires_grad]
        opt_params = params + [b_prior]
        ok_lbfgs = False
        if params:
            opt_lb = torch.optim.LBFGS(
                opt_params, lr=1.0, max_iter=lbfgs_iters,
                tolerance_grad=1e-5, tolerance_change=1e-8, line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                opt_lb.zero_grad(set_to_none=True)
                pred = head(z_s, x_s, m_s)
                loss = _meta_train_loss(pred, z_s, y_s, b_prior, l2_lam)
                loss.backward()
                return loss

            with torch.enable_grad():
                try:
                    opt_lb.step(_closure)
                    with torch.no_grad():
                        post_p = head(z_s, x_s, m_s)
                        post_obj = float(_meta_train_loss(post_p, z_s, y_s, b_prior, l2_lam).item())
                    params_fin = all(bool(torch.isfinite(p).all().item()) for p in opt_params)
                    max_grad = max(
                        (float(p.grad.detach().abs().max().item()) for p in params if p.grad is not None),
                        default=0.0,
                    )
                    ok_lbfgs = (
                        params_fin
                        and math.isfinite(post_obj)
                        and (post_obj <= init_obj + 1e-6)
                        and ((post_obj < init_obj - 1e-5) or (max_grad < 2e-3))
                    )
                except Exception:
                    ok_lbfgs = False
        if not ok_lbfgs and params:
            with torch.no_grad():
                if hasattr(head, "w_slope_raw"):
                    head.w_slope_raw.fill_(-4.0)  # type: ignore[union-attr]
                b_prior.zero_()
            opt_a = torch.optim.AdamW(opt_params, lr=5e-2, weight_decay=0.0)
            with torch.enable_grad():
                for st in range(adam_steps):
                    prog = float(st) / float(max(1, adam_steps - 1))
                    lr_cur = 1e-3 + (5e-2 - 1e-3) * 0.5 * (1.0 + math.cos(math.pi * prog))
                    for pg in opt_a.param_groups:
                        pg["lr"] = lr_cur
                    opt_a.zero_grad(set_to_none=True)
                    pred = head(z_s, x_s, m_s)
                    if not pred.requires_grad:
                        break
                    loss = _meta_train_loss(pred, z_s, y_s, b_prior, l2_lam)
                    loss.backward()
                    opt_a.step()
        bp_v = float(b_prior.detach().item())
        return bp_v if math.isfinite(bp_v) else 0.0

    # Descending regularization continuation path (strongest -> weakest l2) with per-fold warm-start & OOF prior-shift alignment
    l2_desc = sorted(l2_grid, reverse=True)
    oof_by_l2: List[torch.Tensor] = [zf.clone() for _ in l2_desc]
    oof_b_by_l2: List[torch.Tensor] = [torch.zeros_like(zf) for _ in l2_desc]
    oof_b_base = torch.zeros_like(zf)
    for fi in range(k_folds):
        tr = torch.from_numpy(folds != fi).to(dev)
        va = torch.from_numpy(folds == fi).to(dev)
        if (not bool(tr.any())) or (not bool(va.any())):
            continue
        z_tr, x_tr, m_tr, y_tr = zf[tr], xf[tr], mf[tr], yf[tr]
        z_va, x_va, m_va = zf[va], xf[va], mf[va]
        oof_b_base[va] = _fit_scalar_prior_np(z_tr, y_tr)
        _fit_meta_empirical_buffers_inside_fold(head, z_tr, x_tr, m_tr, y_tr)
        head.set_active(True)  # type: ignore[operator]
        for li, l2_lam in enumerate(l2_desc):
            b_fold = _optimize_on_split(z_tr, x_tr, m_tr, y_tr, l2_lam, warm_start=(li > 0))
            with torch.no_grad():
                oof_by_l2[li][va] = head(z_va, x_va, m_va)
                oof_b_by_l2[li][va] = b_fold

    base_loss_aligned = float(F.binary_cross_entropy_with_logits(zf + oof_b_base, yf).item())
    best_l2: Optional[float] = None
    best_util = float("-inf")
    best_oof_loss = float("inf")
    best_oof_auroc = base_auroc
    best_oof_rec = base_pos_rec
    best_oof_cs_fpr = base_clean_sec_fpr
    rec_tol = max(0.005, 1.0 / float(max(1, n_pos_all))) if n_pos_all < 200 else 0.005
    # D2-safe clean-sec FPR budget (`<= 0.45x` of 0.001 D2 veto ceiling, eliminates `+1e-6` single-FP cliff!)
    cs_fpr_cap = min(0.00045, max(base_clean_sec_fpr + 0.00010, 0.00025))
    l2_grid_diagnostics: List[Dict[str, Any]] = []
    for li, l2_lam in enumerate(l2_desc):
        oof_zf = oof_by_l2[li]
        oof_np = oof_zf.detach().cpu().numpy()
        # Compare shift-aligned OOF BCE (fold b_prior absorbed, NEVER deployed!) so base-rate shift neither corrupts weights nor falsely vetoes gain
        cand_loss = float(F.binary_cross_entropy_with_logits(oof_zf + oof_b_by_l2[li], yf).item())
        cand_auroc = _roc_auc_np(y_np_all, oof_np)
        cand_rec = float((oof_np[pos_m_all] >= z_thr_eval).mean()) if n_pos_all > 0 else 1.0
        cand_cs_fpr = float((oof_np[cs_mask_np] >= z_thr_eval).mean()) if (cs_mask_np is not None and n_clean_sec_neg > 0) else 0.0
        rec_ok = cand_rec >= (base_pos_rec - rec_tol)
        cs_ok = (cand_cs_fpr <= cs_fpr_cap) if n_clean_sec_neg > 0 else True
        auc_ok = cand_auroc >= base_auroc - 1e-4
        rej: List[str] = []
        if not math.isfinite(cand_loss):
            rej.append("nonfinite_loss")
        if not auc_ok:
            rej.append("auroc")
        if not rec_ok:
            rej.append("pos_recall")
        if not cs_ok:
            rej.append("cs_fpr")
        l2_grid_diagnostics.append({
            "l2": float(l2_lam),
            "oof_loss": round(cand_loss, 6) if math.isfinite(cand_loss) else None,
            "oof_auroc": round(cand_auroc, 6),
            "oof_rec": round(cand_rec, 6),
            "oof_cs_fpr": round(cand_cs_fpr, 6),
            "reject_reasons": rej,
        })
        if math.isfinite(cand_loss) and auc_ok and rec_ok and cs_ok:
            cand_util = (base_loss_aligned - cand_loss) + 0.35 * (cand_auroc - base_auroc) + 0.15 * (cand_rec - base_pos_rec)
            if cand_util > best_util:
                best_util = cand_util
                best_oof_loss = cand_loss
                best_oof_auroc = cand_auroc
                best_oof_rec = cand_rec
                best_oof_cs_fpr = cand_cs_fpr
                best_l2 = l2_lam

    loss_win = bool(math.isfinite(best_oof_loss) and (best_oof_loss + min_gain < base_loss_aligned))
    pareto_win = bool(
        math.isfinite(best_oof_loss)
        and (best_oof_auroc >= base_auroc + 0.0015)
        and (best_oof_rec >= base_pos_rec + 0.005)
        and (best_oof_loss <= base_loss_aligned + 0.0015)
    )
    adopted = bool(best_l2 is not None and (loss_win or pareto_win))
    if not adopted:
        head.set_identity_fallback()  # type: ignore[operator]
        with torch.no_grad():
            drift0 = float((head(zf, xf, mf) - zf).abs().max().item())
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift0,
            "base_loss": round(base_loss, 6),
            "base_loss_aligned": round(base_loss_aligned, 6),
            "meta_loss": round(best_oof_loss if math.isfinite(best_oof_loss) else base_loss, 6),
            "base_auroc": round(base_auroc, 6),
            "meta_auroc": round(best_oof_auroc, 6),
            "base_pos_recall": round(base_pos_rec, 6),
            "meta_pos_recall": round(best_oof_rec, 6),
            "n_clean_sec_neg": n_clean_sec_neg,
            "base_clean_sec_fpr": round(base_clean_sec_fpr, 6),
            "meta_clean_sec_fpr": round(best_oof_cs_fpr, 6),
            "cs_fpr_cap": round(cs_fpr_cap, 6),
            "m_neg": float(getattr(head, "m_neg", 2.0)),
            "r2_masked_cols": list(META_AI_R2_MASKED_COLS_V500) if is_meta_ai else [],
            "best_slope_l2": best_l2,
            "l2_grid_diagnostics": l2_grid_diagnostics,
        }

    # Refit on 100% of fit split with CV-winning slope_l2, then verify worst-case 4-corner min_dz >= 1.0
    _fit_meta_empirical_buffers_inside_fold(head, zf, xf, mf, yf)
    head.set_active(True)  # type: ignore[operator]
    _optimize_on_split(zf, xf, mf, yf, float(best_l2))
    min_dz = _check_meta_4corner_min_dz(head, dev)
    if min_dz < 1.0:
        head.set_identity_fallback()  # type: ignore[operator]
        with torch.no_grad():
            drift0 = float((head(zf, xf, mf) - zf).abs().max().item())
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift0,
            "min_dz": round(min_dz, 6),
            "base_loss": round(base_loss, 6),
            "base_loss_aligned": round(base_loss_aligned, 6),
            "meta_loss": round(best_oof_loss, 6),
            "base_auroc": round(base_auroc, 6),
            "meta_auroc": round(best_oof_auroc, 6),
            "base_pos_recall": round(base_pos_rec, 6),
            "meta_pos_recall": round(best_oof_rec, 6),
            "cs_fpr_cap": round(cs_fpr_cap, 6),
            "m_neg": float(getattr(head, "m_neg", 2.0)),
            "r2_masked_cols": list(META_AI_R2_MASKED_COLS_V500) if is_meta_ai else [],
            "best_slope_l2": best_l2,
            "l2_grid_diagnostics": l2_grid_diagnostics,
        }
    return {
        "adopted": True,
        "fallback_zero_used": False,
        "drift0": 0.0,
        "min_dz": round(min_dz, 6),
        "refit_100pct": True,
        "base_loss": round(base_loss, 6),
        "base_loss_aligned": round(base_loss_aligned, 6),
        "meta_loss": round(best_oof_loss, 6),
        "base_auroc": round(base_auroc, 6),
        "meta_auroc": round(best_oof_auroc, 6),
        "base_pos_recall": round(base_pos_rec, 6),
        "meta_pos_recall": round(best_oof_rec, 6),
        "n_clean_sec_neg": n_clean_sec_neg,
        "base_clean_sec_fpr": round(base_clean_sec_fpr, 6),
        "meta_clean_sec_fpr": round(best_oof_cs_fpr, 6),
        "cs_fpr_cap": round(cs_fpr_cap, 6),
        "m_neg": float(getattr(head, "m_neg", 2.0)),
        "r2_masked_cols": list(META_AI_R2_MASKED_COLS_V500) if is_meta_ai else [],
        "best_slope_l2": float(best_l2),
        "l2_grid_diagnostics": l2_grid_diagnostics,
        "n_groups": len(uniq_groups),
    }


def fit_up_disjoint_meta_v500(
    model: MeguvizOmniV500Model,
    z_fit: Union[torch.Tensor, np.ndarray],
    x48_fit: Union[torch.Tensor, np.ndarray],
    m7_fit: Union[torch.Tensor, np.ndarray],
    y_fit: Union[torch.Tensor, np.ndarray],
    up_ids: Sequence[int],
    *,
    n_folds: int = 5,
    min_gain: float = 1e-4,
    ai_video_ids: Optional[Sequence[Any]] = None,
    ai_clean_sec_neg_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    z_promo_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    x20_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    m5_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    y_promo_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    promo_up_ids: Optional[Sequence[int]] = None,
    promo_video_ids: Optional[Sequence[Any]] = None,
    z_av_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    x37_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    m6_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    y_av_fit: Optional[Union[torch.Tensor, np.ndarray]] = None,
    av_up_ids: Optional[Sequence[int]] = None,
    av_video_ids: Optional[Sequence[Any]] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """5-fold UP/video-disjoint fit across all 3 isolated `OmniMetaV500Head` heads with `Q11` 0.0-delta fallback."""
    model.meta_head.set_identity_fallback()
    res_ai = _fit_single_meta_head(
        model.meta_head.meta_t_ai, z_fit, x48_fit, m7_fit, y_fit, up_ids,
        video_ids=ai_video_ids, clean_sec_neg_mask=ai_clean_sec_neg_mask,
        n_folds=n_folds, min_gain=min_gain, fast_mode=fast_mode,
    )
    if z_promo_fit is not None and x20_fit is not None and m5_fit is not None and y_promo_fit is not None and len(z_promo_fit) > 0:
        pr_ups = promo_up_ids if (promo_up_ids is not None and len(promo_up_ids) == len(z_promo_fit)) else up_ids
        res_promo = _fit_single_meta_head(
            model.meta_head.meta_t_promo, z_promo_fit, x20_fit, m5_fit, y_promo_fit, pr_ups,
            video_ids=promo_video_ids, n_folds=n_folds, min_gain=min_gain, fast_mode=fast_mode,
        )
    else:
        model.meta_head.meta_t_promo.set_identity_fallback()
        res_promo = {"adopted": False, "fallback_zero_used": True, "drift0": 0.0, "reason": "no_promo_oof"}
    if z_av_fit is not None and x37_fit is not None and m6_fit is not None and y_av_fit is not None and len(z_av_fit) > 0:
        av_ups = av_up_ids if (av_up_ids is not None and len(av_up_ids) == len(z_av_fit)) else up_ids
        res_av = _fit_single_meta_head(
            model.meta_head.meta_av, z_av_fit, x37_fit, m6_fit, y_av_fit, av_ups,
            video_ids=av_video_ids, n_folds=n_folds, min_gain=min_gain, fast_mode=fast_mode,
        )
    else:
        model.meta_head.meta_av.set_identity_fallback()
        res_av = {"adopted": False, "fallback_zero_used": True, "drift0": 0.0, "reason": "no_av_oof"}
    out = dict(res_ai)
    out["heads"] = {"meta_t_ai": res_ai, "meta_t_promo": res_promo, "meta_av": res_av}
    return out


def _viterbi_3state_multihead_v500(
    promo_1hz: np.ndarray,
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
) -> List[Tuple[int, int]]:
    """Multi-head 3-state Viterbi matching `eval_v500_comprehensive.viterbi_3state_decode_v500` bit-for-bit."""
    sc_promo = np.asarray(promo_1hz, dtype=np.float64)
    val = np.asarray(valid_mask, dtype=bool)
    n = int(sc_promo.shape[0])
    if n == 0 or not bool(val.any()):
        return []
    a_c = max(0.0, min(1.0, float(alpha_core)))
    if core_1hz is not None and a_c > 0.0:
        sc_s2 = (1.0 - a_c) * sc_promo + a_c * np.asarray(core_1hz, dtype=np.float64)
    else:
        sc_s2 = sc_promo
    eff_c02 = min(float(c_02), float(c_01) + float(c_12))
    s2_cl = max(-2.0, min(2.0, float(z_sys2_delta)))
    def_p = max(0.0, float(cbm14_def_max))
    eff_thr = float(thr) - float(beta_sys2) * s2_cl + float(beta_def) * def_p
    emit_s2 = sc_s2 - eff_thr
    emit_s1 = 0.45 * (sc_promo - (eff_thr - 0.8))
    neg_inf = -1e18

    dp = np.full((n, 3), neg_inf, dtype=np.float64)
    bp = np.zeros((n, 3), dtype=np.int32)
    if val[0]:
        dp[0, 0] = 0.0
        dp[0, 1] = emit_s1[0] - float(c_01)
        dp[0, 2] = emit_s2[0] - eff_c02
    else:
        dp[0, 0] = 0.0
    for t in range(1, n):
        if not val[t]:
            dp[t] = dp[t - 1]
            bp[t] = (0, 1, 2)
            continue
        p0, p1, p2 = dp[t - 1, 0], dp[t - 1, 1], dp[t - 1, 2]
        # S0
        v00, v10, v20 = p0, p1 - 1.0, p2 - float(c_20)
        if v00 >= v10 and v00 >= v20:
            dp[t, 0], bp[t, 0] = v00, 0
        elif v10 >= v20:
            dp[t, 0], bp[t, 0] = v10, 1
        else:
            dp[t, 0], bp[t, 0] = v20, 2
        # S1
        v01, v11 = p0 - float(c_01), p1
        if v01 >= v11:
            dp[t, 1], bp[t, 1] = v01 + emit_s1[t], 0
        else:
            dp[t, 1], bp[t, 1] = v11 + emit_s1[t], 1
        # S2
        v02, v12, v22 = p0 - eff_c02, p1 - float(c_12), p2
        if v02 >= v12 and v02 >= v22:
            dp[t, 2], bp[t, 2] = v02 + emit_s2[t], 0
        elif v12 >= v22:
            dp[t, 2], bp[t, 2] = v12 + emit_s2[t], 1
        else:
            dp[t, 2], bp[t, 2] = v22 + emit_s2[t], 2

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
    merged: List[Tuple[int, int]] = []
    for s, e in raw_segs:
        if merged and (s - merged[-1][1]) <= int(gap_merge_s):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s) >= int(min_dur_s)]


def _extract_gt_segs_1hz(y_1hz: np.ndarray, valid_1hz: np.ndarray) -> List[Tuple[int, int]]:
    y = (np.asarray(y_1hz) > 0.5) & (np.asarray(valid_1hz) > 0.5)
    segs: List[Tuple[int, int]] = []
    n = int(y.size)
    i = 0
    while i < n:
        if y[i]:
            i0 = i
            while i < n and y[i]:
                i += 1
            if i - i0 >= 2:
                segs.append((i0, i))
        else:
            i += 1
    return segs


def _score_crf3_subset(
    indices: np.ndarray,
    promo_arr: np.ndarray,
    core_arr: np.ndarray,
    valid_arr: np.ndarray,
    gt_segs_all: Sequence[List[Tuple[int, int]]],
    cbm_def_arr: np.ndarray,
    sys2_arr: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    return_rates: bool = False,
) -> Union[float, Tuple[float, float, float]]:
    tp = fp = fn = 0
    sec_tp = sec_fp = sec_fn = 0
    o5_hits = steal_cnt = total_gt = 0
    neg_vids = neg_oog_fp = 0
    for idx in indices:
        i = int(idx)
        pred_segs = _viterbi_3state_multihead_v500(
            promo_arr[i],
            valid_arr[i],
            thr=float(cfg["thr"]),
            min_dur_s=int(cfg["min_dur_s"]),
            gap_merge_s=int(cfg["gap_merge_s"]),
            c_01=float(cfg["c_01"]),
            c_12=float(cfg["c_12"]),
            c_02=float(cfg["c_02"]),
            c_20=float(cfg["c_20"]),
            core_1hz=core_arr[i],
            alpha_core=float(cfg["alpha_core"]),
            z_sys2_delta=float(sys2_arr[i]),
            beta_sys2=float(cfg["beta_sys2"]),
            cbm14_def_max=float(cbm_def_arr[i]),
            beta_def=float(cfg["beta_def"]),
        )
        gt = gt_segs_all[i]
        total_gt += len(gt)
        if len(gt) == 0:
            neg_vids += 1
            if len(pred_segs) > 0:
                neg_oog_fp += 1
        matched_gt: Set[int] = set()
        for ps, pe in pred_segs:
            hit_j = -1
            best_iou = 0.0
            for j, (gs, ge) in enumerate(gt):
                if j in matched_gt:
                    continue
                inter = max(0, min(pe, ge) - max(ps, gs))
                union = max(1, max(pe, ge) - min(ps, gs))
                iou = float(inter) / float(union)
                if iou >= 0.50 and iou > best_iou:
                    best_iou = iou
                    hit_j = j
            if hit_j >= 0:
                matched_gt.add(hit_j)
                tp += 1
                gs, _ge = gt[hit_j]
                if abs(ps - gs) <= 5:
                    o5_hits += 1
                if ps < gs - 3:
                    steal_cnt += 1
            else:
                fp += 1
        fn += len(gt) - len(matched_gt)
        # 1Hz mask overlap secondary tie-breaker
        T = int(promo_arr.shape[1])
        p_m = np.zeros(T, dtype=bool)
        for ps, pe in pred_segs:
            p_m[ps:pe] = True
        g_m = np.zeros(T, dtype=bool)
        for gs, ge in gt:
            g_m[gs:ge] = True
        v_m = valid_arr[i] > 0.5
        sec_tp += int((p_m & g_m & v_m).sum())
        sec_fp += int((p_m & (~g_m) & v_m).sum())
        sec_fn += int(((~p_m) & g_m & v_m).sum())
    ev_f1 = (2.0 * tp) / float(max(1, 2 * tp + fp + fn))
    s_f1 = (2.0 * sec_tp) / float(max(1, 2 * sec_tp + sec_fp + sec_fn))
    o5_rate = float(o5_hits) / float(max(1, total_gt))
    steal_rate = float(steal_cnt) / float(max(1, total_gt))
    oog_fp_rate = float(neg_oog_fp) / float(max(1, neg_vids))
    score = float(0.75 * ev_f1 + 0.15 * s_f1 + 0.10 * o5_rate - 0.08 * steal_rate - 0.06 * oog_fp_rate)
    if return_rates:
        return score, steal_rate, oog_fp_rate
    return score


def _crf3_dict_to_spec(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    out = {
        "thr": round(float(cfg["thr"]), 5),
        "alpha_core": round(float(cfg["alpha_core"]), 5),
        "c_01": round(float(cfg["c_01"]), 5),
        "c_12": round(float(cfg["c_12"]), 5),
        "c_02": round(float(min(float(cfg["c_02"]), float(cfg["c_01"]) + float(cfg["c_12"]))), 5),
        "c_20": round(float(cfg["c_20"]), 5),
        "gap_merge_s": int(cfg["gap_merge_s"]),
        "min_dur_s": int(cfg["min_dur_s"]),
        "beta_sys2": round(float(cfg["beta_sys2"]), 5),
        "beta_def": round(float(cfg["beta_def"]), 5),
    }
    if hasattr(Crf3ConfigV5, "from_dict"):
        try:
            obj = Crf3ConfigV5.from_dict(out)  # type: ignore[attr-defined]
            out["packed_b64"] = base64.b64encode(obj.pack_bytes()).decode("ascii")
        except Exception:
            pass
    return out


def fit_up_disjoint_crf3_v500(
    promo_live: np.ndarray,
    core_live: np.ndarray,
    promo_vod: np.ndarray,
    core_vod: np.ndarray,
    valid_1hz: np.ndarray,
    promo_y_1hz: np.ndarray,
    cbm14_vod: np.ndarray,
    z_sys2_delta: np.ndarray,
    z_vid_vod: np.ndarray,
    y_vid: np.ndarray,
    av_up_ids: Sequence[int],
    *,
    clean_mask_682: Optional[np.ndarray] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """5-fold UP-disjoint cross-fitting of separate Live & VOD `Crf3ConfigV5` (<=5 free params/mode) + 682 diagnostic."""
    n = int(promo_vod.shape[0])
    default_live = {"thr": 0.0, "alpha_core": 0.25, "c_01": 2.0, "c_12": 2.5, "c_02": 4.0, "c_20": 4.0, "gap_merge_s": 4, "min_dur_s": 5, "beta_sys2": 0.0, "beta_def": 0.0}
    default_vod = {"thr": 0.0, "alpha_core": 0.30, "c_01": 2.0, "c_12": 2.5, "c_02": 4.0, "c_20": 4.0, "gap_merge_s": 4, "min_dur_s": 5, "beta_sys2": 0.25, "beta_def": 0.0}
    if n < 8:
        return {
            "crf3_live": _crf3_dict_to_spec(default_live),
            "crf3_vod": _crf3_dict_to_spec(default_vod),
            "evt_vid": {"z_thr": 0.0, "z_thr_vod": 0.0, "z_thr_live": 0.0, "n_videos": n, "method": "fallback_small_n"},
            "diag_682": {"ran": False},
        }

    gt_segs_all = [_extract_gt_segs_1hz(promo_y_1hz[i], valid_1hz[i]) for i in range(n)]
    cbm_def = np.maximum(0.0, np.max(cbm14_vod[:, 7:14], axis=1)) if (cbm14_vod.ndim == 2 and cbm14_vod.shape[1] >= 14) else np.zeros((n,), dtype=np.float64)
    zeros_n = np.zeros((n,), dtype=np.float64)

    def _fit_one_mode(
        sub_idx: np.ndarray,
        p_arr: np.ndarray,
        c_arr: np.ndarray,
        s2_arr: np.ndarray,
        def_arr: np.ndarray,
        is_vod: bool,
    ) -> Tuple[Dict[str, Any], float, float]:
        sub_ups = [av_up_ids[int(i)] if int(i) < len(av_up_ids) else int(i) for i in sub_idx]
        f_ids, k_f = _make_group_folds_np(len(sub_idx), sub_ups, k_max=5)
        fold_idxs = [sub_idx[f_ids == fi] for fi in range(k_f)] if k_f > 1 else [sub_idx]

        # Build compact candidate grid (<= 5 free params/mode; Live thr floor stays >= -2.4; VOD beta_sys2 widened to 0.75!)
        thr_grid = (-1.6, -0.8, 0.0, 0.8) if fast_mode else (-2.4, -2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4)
        alpha_grid = (0.0, 0.35) if fast_mode else (0.0, 0.20, 0.35, 0.50)
        c02_grid = (2.5, 3.8) if fast_mode else (2.0, 2.5, 3.2, 4.0)
        c20_grid = (2.5, 4.0) if fast_mode else (2.0, 2.8, 4.0)
        fifth_grid = ((0.0, 0.20) if is_vod else (4, 6)) if fast_mode else ((0.0, 0.15, 0.35, 0.55, 0.75) if is_vod else (3, 4, 6))

        # Stage 1: coarse sweep over (thr, alpha_core, coarse beta_sys2 for VOD) -> Stage 2: refine (c_02, c_20, fifth) + fine thr
        def _eval_cv(cand: Mapping[str, Any]) -> Tuple[float, float]:
            scores = [float(_score_crf3_subset(fidx, p_arr, c_arr, valid_1hz, gt_segs_all, def_arr, s2_arr, cand)) for fidx in fold_idxs if fidx.size > 0]
            mean_s = float(np.mean(scores)) if scores else 0.0
            se_s = float(np.std(scores, ddof=1) / math.sqrt(max(1, len(scores)))) if len(scores) >= 2 else 0.01
            return mean_s, se_s

        coarse_recs: List[Tuple[float, float, Dict[str, Any]]] = []
        coarse_b_grid = (0.0, 0.35) if (is_vod and not fast_mode) else (0.0,)
        for thr in thr_grid:
            for ac in alpha_grid:
                for b_s2 in coarse_b_grid:
                    cand = {
                        "thr": thr, "alpha_core": ac, "c_01": 1.5, "c_12": 2.0, "c_02": 2.5, "c_20": 2.5,
                        "gap_merge_s": 4 if is_vod else 6, "min_dur_s": 5, "beta_sys2": float(b_s2), "beta_def": 0.0,
                    }
                    m_s, se_s = _eval_cv(cand)
                    coarse_recs.append((m_s, se_s, cand))
        coarse_recs.sort(key=lambda r: (-r[0], -r[2]["thr"]))
        top_seeds = coarse_recs[:4]

        all_recs: List[Tuple[float, float, Dict[str, Any]]] = list(coarse_recs)
        seen_keys: Set[Tuple[Any, ...]] = set()
        for _, _, seed_c in top_seeds:
            t_fine = (seed_c["thr"] - 0.2, seed_c["thr"], seed_c["thr"] + 0.2) if not fast_mode else (seed_c["thr"],)
            for thr in t_fine:
                for c02 in c02_grid:
                    c01_eff = 1.5 if c02 <= 2.6 else 2.0
                    c12_eff = 2.0 if c02 <= 2.6 else 2.5
                    for c20 in c20_grid:
                        for p5 in fifth_grid:
                            cand = {
                                "thr": round(float(thr), 3),
                                "alpha_core": float(seed_c["alpha_core"]),
                                "c_01": c01_eff,
                                "c_12": c12_eff,
                                "c_02": float(min(c02, c01_eff + c12_eff)),
                                "c_20": float(c20),
                                "gap_merge_s": 4 if is_vod else int(p5),
                                "min_dur_s": 5,
                                "beta_sys2": float(p5) if is_vod else 0.0,
                                "beta_def": 0.0,
                            }
                            ck = (cand["thr"], cand["alpha_core"], cand["c_01"], cand["c_02"], cand["c_20"], cand["gap_merge_s"], cand["beta_sys2"])
                            if ck in seen_keys:
                                continue
                            seen_keys.add(ck)
                            m_s, se_s = _eval_cv(cand)
                            all_recs.append((m_s, se_s, cand))

        best_m, best_se, _ = max(all_recs, key=lambda r: r[0])
        # Tight 0.25-SE conservative high-thr tie-break (prevents 1-SE from discarding +3% Event-F1 & +2s onset)
        elig = [r for r in all_recs if r[0] >= (best_m - 0.25 * best_se)]
        elig.sort(key=lambda r: (-float(r[2]["thr"]), -r[0]))
        chosen_m, chosen_se, chosen_cfg = elig[0]
        return chosen_cfg, chosen_m, chosen_se

    all_idx = np.arange(n, dtype=np.int64)
    live_959, live_m959, live_se959 = _fit_one_mode(all_idx, promo_live, core_live, zeros_n, zeros_n, is_vod=False)
    vod_959, vod_m959, vod_se959 = _fit_one_mode(all_idx, promo_vod, core_vod, z_sys2_delta, cbm_def, is_vod=True)

    # 682-clean diagnostic check (#692 tightened AND rule: switch ONLY if |d_thr| >= 0.15 AND clean OOF gain > 1 SE)
    diag_682: Dict[str, Any] = {"ran": False, "n_total": n}
    chosen_live, chosen_vod = live_959, vod_959
    if clean_mask_682 is not None and len(clean_mask_682) == n:
        c_idx = np.where(np.asarray(clean_mask_682, dtype=bool))[0]
        if c_idx.size >= 32 and c_idx.size < n:
            live_682, lm_682, lse_682 = _fit_one_mode(c_idx, promo_live, core_live, zeros_n, zeros_n, is_vod=False)
            vod_682, vm_682, vse_682 = _fit_one_mode(c_idx, promo_vod, core_vod, z_sys2_delta, cbm_def, is_vod=True)
            live_959_on_clean, l_st_959, l_oog_959 = _score_crf3_subset(
                c_idx, promo_live, core_live, valid_1hz, gt_segs_all, zeros_n, zeros_n, live_959, return_rates=True,
            )  # type: ignore[misc]
            vod_959_on_clean, v_st_959, v_oog_959 = _score_crf3_subset(
                c_idx, promo_vod, core_vod, valid_1hz, gt_segs_all, cbm_def, z_sys2_delta, vod_959, return_rates=True,
            )  # type: ignore[misc]
            _, l_st_682, l_oog_682 = _score_crf3_subset(
                c_idx, promo_live, core_live, valid_1hz, gt_segs_all, zeros_n, zeros_n, live_682, return_rates=True,
            )  # type: ignore[misc]
            _, v_st_682, v_oog_682 = _score_crf3_subset(
                c_idx, promo_vod, core_vod, valid_1hz, gt_segs_all, cbm_def, z_sys2_delta, vod_682, return_rates=True,
            )  # type: ignore[misc]
            d_thr_live = abs(float(live_959["thr"]) - float(live_682["thr"]))
            d_thr_vod = abs(float(vod_959["thr"]) - float(vod_682["thr"]))
            live_rate_ok = (l_st_682 <= l_st_959 + 0.025) and (l_oog_682 <= l_oog_959 + 0.025)
            vod_rate_ok = (v_st_682 <= v_st_959 + 0.025) and (v_oog_682 <= v_oog_959 + 0.025)
            sw_live = bool(d_thr_live >= 0.15 and (lm_682 - live_959_on_clean) > lse_682 and live_rate_ok)
            sw_vod = bool(d_thr_vod >= 0.15 and (vm_682 - vod_959_on_clean) > vse_682 and vod_rate_ok)
            if sw_live:
                chosen_live = live_682
            if sw_vod:
                chosen_vod = vod_682
            diag_682 = {
                "ran": True,
                "n_total": n,
                "n_clean": int(c_idx.size),
                "thr_live_959": round(float(live_959["thr"]), 4),
                "thr_live_682": round(float(live_682["thr"]), 4),
                "delta_thr_live": round(d_thr_live, 4),
                "clean_oof_live_959": round(live_959_on_clean, 5),
                "clean_oof_live_682": round(lm_682, 5),
                "clean_se_live": round(lse_682, 5),
                "switched_live_to_682": sw_live,
                "thr_vod_959": round(float(vod_959["thr"]), 4),
                "thr_vod_682": round(float(vod_682["thr"]), 4),
                "delta_thr_vod": round(d_thr_vod, 4),
                "clean_oof_vod_959": round(vod_959_on_clean, 5),
                "clean_oof_vod_682": round(vm_682, 5),
                "clean_se_vod": round(vse_682, 5),
                "switched_vod_to_682": sw_vod,
            }

    # Video-level `evt_vid` operating threshold on canonical `z_vid = z_vid_sys1 + z_sys2_delta` (L14 high-thr tie-break)
    yv = (np.asarray(y_vid, dtype=np.float64) > 0.5)
    zv = np.asarray(z_vid_vod, dtype=np.float64)
    z_thr_vid = float(chosen_vod["thr"])
    if int(yv.sum()) >= 4 and int((~yv).sum()) >= 4:
        cands_v = np.unique(np.quantile(zv[np.isfinite(zv)], np.linspace(0.05, 0.98, 48)))
        best_vf1 = -1.0
        best_vthr = z_thr_vid
        for tv in cands_v:
            p = zv > float(tv)
            tp_v = int((p & yv).sum())
            fp_v = int((p & (~yv)).sum())
            fn_v = int(((~p) & yv).sum())
            f1_v = (2.0 * tp_v) / float(max(1, 2 * tp_v + fp_v + fn_v))
            if f1_v > best_vf1 + 1e-4 or (abs(f1_v - best_vf1) <= 1e-4 and float(tv) > best_vthr):
                best_vf1 = f1_v
                best_vthr = float(tv)
        z_thr_vid = best_vthr

    return {
        "crf3_live": _crf3_dict_to_spec(chosen_live),
        "crf3_vod": _crf3_dict_to_spec(chosen_vod),
        "cv_live_score": round(live_m959, 6),
        "cv_live_se": round(live_se959, 6),
        "cv_vod_score": round(vod_m959, 6),
        "cv_vod_se": round(vod_se959, 6),
        "evt_vid": {
            "z_thr": round(float(z_thr_vid), 5),
            "z_thr_vod": round(float(chosen_vod["thr"]), 5),
            "z_thr_live": round(float(chosen_live["thr"]), 5),
            "n_videos": n,
            "n_pos": int(yv.sum()),
            "n_neg": int((~yv).sum()),
            "method": "cal_fit_v5_5fold_up_disjoint",
        },
        "diag_682": diag_682,
    }


# ---------------------------------------------------------------------------
# 7. Real-Eval Helpers, Stage Execution Engine & Smoke Driver
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_text_fit_metrics(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate `has_ai`/`has_pr`-masked True-Peak text metrics on `cal_fit` (`r@0.5%`, `r@1%`, `long300_r1`, `promo_ap`, `q3_dedup_fpr`)."""
    was_train = model.training
    model.eval()
    correct = 0
    total = 0
    nll_sum = 0.0
    z_ai_l: List[np.ndarray] = []
    y_ai_l: List[np.ndarray] = []
    q3_l: List[np.ndarray] = []
    txt_l: List[str] = []
    z_pr_l: List[np.ndarray] = []
    y_pr_l: List[np.ndarray] = []
    tl_ctx = getattr(_tl, "tensorleap_frozen_eval_weights", None)
    ctx_mgr = tl_ctx(model) if callable(tl_ctx) else _null_ctx()
    with ctx_mgr:
        for b in batches:
            t_ids_c, t_msk_c, eg_c, ts20_c, _ = _trim_text_batch_leff_v500(
                b["token_ids"], b["attn_mask"], b["eg_ids"], b["tok_side20"]
            )
            t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
            t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
            eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
            ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
            y_raw = b["y_ai"].to(device, non_blocking=True)
            has_ai = b.get("has_ai", (y_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True) > 0.5
            y_pr_raw = b.get("y_pr", b.get("y_promo", torch.zeros_like(y_raw))).to(device, non_blocking=True)
            has_pr = b.get("has_pr", (y_pr_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True) > 0.5
            is_q3 = b.get("is_q3", torch.zeros_like(y_raw, dtype=torch.float32)).to(device, dtype=torch.float32, non_blocking=True)
            out = model.forward_text(t_ids, t_msk, eg, ts20)
            la = out["logit_ai_3"].float()
            zai = out["z_ai"].float()
            zpr = out["z_pr"].float()
            raw_b = b.get("raw_text", [""] * int(y_raw.shape[0]))
            if bool(has_ai.any()):
                y_m = y_raw[has_ai].long().clamp(0, 2)
                la_m = la[has_ai]
                nll_sum += float(F.cross_entropy(la_m, y_m, reduction="sum").item())
                correct += int((la_m.argmax(dim=-1) == y_m).sum().item())
                total += int(y_m.numel())
                z_ai_l.append(zai[has_ai].detach().cpu().numpy().astype(np.float64).reshape(-1))
                y_ai_l.append((y_m.detach().cpu().numpy() > 0).astype(np.float64).reshape(-1))
                q3_l.append(is_q3[has_ai].detach().cpu().numpy().astype(np.float64).reshape(-1))
                ha_cpu = has_ai.detach().cpu().numpy().reshape(-1)
                for ri, ok_i in enumerate(ha_cpu):
                    if ok_i:
                        txt_l.append(str(raw_b[ri]) if ri < len(raw_b) else "")
            if bool(has_pr.any()):
                z_pr_l.append(zpr[has_pr].detach().cpu().numpy().astype(np.float64).reshape(-1))
                y_pr_l.append((y_pr_raw[has_pr].detach().cpu().float().numpy() > 0.5).astype(np.float64).reshape(-1))
    if was_train:
        model.train()
    if total == 0:
        return {
            "ai_auroc": 0.5, "ai_ap": 0.0, "promo_auroc": 0.5, "promo_ap": 0.0,
            "promo_r_at_1pct": 0.0, "sel_promo": 0.0,
            "r_at_05pct_fpr": 0.0, "r_at_1pct_fpr": 0.0, "long300_r1": 0.0,
            "q3_k1_recall": 0.0, "q3_k1_f1": 0.0, "q3_dedup_fpr": 0.0,
            "acc": 0.0, "nll": 0.0, "n_has_ai": 0, "composite": 0.0, "s2_long_sel": 0.0,
        }
    acc = float(correct) / float(total)
    nll = nll_sum / float(total)
    za = np.concatenate(z_ai_l)
    ya = np.concatenate(y_ai_l)
    q3a = np.concatenate(q3_l)
    n_pos = int((ya > 0.5).sum())
    n_neg = int((ya <= 0.5).sum())
    ai_auroc = _roc_auc_np(ya, za) if (n_pos > 0 and n_neg > 0) else 0.5
    ai_ap = _average_precision_np(ya, za) if n_pos > 0 else 0.0

    # Recall at 0.2%, 0.5% and 1.0% FPR on clean non-Q3 human negatives + 15-45c R@0.5% + Long>=300c R@1%
    nonq3_neg = za[(ya <= 0.5) & (q3a <= 0.5)]
    if nonq3_neg.size >= 10 and n_pos > 0:
        thr_02pct = float(np.quantile(nonq3_neg, 0.998))
        thr_05pct = float(np.quantile(nonq3_neg, 0.995))
        thr_1pct = float(np.quantile(nonq3_neg, 0.99))
        r_at_02pct = float((za[ya > 0.5] > thr_02pct).mean())
        r_at_05pct = float((za[ya > 0.5] > thr_05pct).mean())
        r_at_1pct = float((za[ya > 0.5] > thr_1pct).mean())
    else:
        thr_02pct = 0.0
        thr_05pct = 0.0
        thr_1pct = 0.0
        r_at_02pct = 0.0
        r_at_05pct = 0.0
        r_at_1pct = 0.0

    short15_45_m = np.asarray([15 <= len(t) <= 45 for t in txt_l], dtype=bool)
    short_pos = za[(ya > 0.5) & short15_45_m]
    if short_pos.size >= 10 and nonq3_neg.size >= 10:
        short15_45_r05 = float((short_pos > thr_05pct).mean())
    else:
        short15_45_r05 = r_at_05pct

    mid120_300_m = np.asarray([121 <= len(t) <= 300 for t in txt_l], dtype=bool)
    mid_pos = za[(ya > 0.5) & mid120_300_m]
    if mid_pos.size >= 10 and nonq3_neg.size >= 10:
        mid120_300_r05 = float((mid_pos > thr_05pct).mean())
    else:
        mid120_300_r05 = r_at_05pct

    long300_m = np.asarray([len(t) >= 300 for t in txt_l], dtype=bool)
    long_pos = za[(ya > 0.5) & long300_m]
    if long_pos.size >= 10 and nonq3_neg.size >= 10:
        long300_r1 = float((long_pos > thr_1pct).mean())
    else:
        long300_r1 = r_at_1pct

    # Deduped Q3 k_cp=1 operating threshold + deduped Q3 FPR + scale/shift-invariant Q3 top-1 norm excess (#903)
    q3_neg_m = (ya <= 0.5) & (q3a > 0.5)
    q3_z = za[q3_neg_m].tolist()
    q3_t = [txt_l[i] for i in range(len(txt_l)) if bool(q3_neg_m[i])]
    q3_dedup_fpr = 0.0
    q3_norm_excess = 0.0
    q3_top1_over_thr05 = 0.0
    q3_fpr_at_evt = 0.0
    q3_k2_over_evt_iqr = 0.0
    iqr_sep = max(1.5, float(np.median(za[ya > 0.5]) - np.median(nonq3_neg))) if (nonq3_neg.size >= 10 and n_pos > 0) else 2.0
    if len(q3_z) >= 2 and n_pos > 0:
        best_by_tpl: Dict[str, float] = {}
        for zv, tv in zip(q3_z, q3_t):
            k = _dedup_q3_template_key(tv)
            if k not in best_by_tpl or zv > best_by_tpl[k]:
                best_by_tpl[k] = zv
        vals_q3 = sorted(best_by_tpl.values(), reverse=True)
        if nonq3_neg.size >= 10 and vals_q3:
            q3_dedup_fpr = float(np.mean(np.asarray(vals_q3, dtype=np.float64) > thr_1pct))
            q3_norm_excess = max(0.0, (float(vals_q3[0]) - (float(thr_1pct) - 0.20 * iqr_sep)) / iqr_sep)
            q3_top1_over_thr05 = float(vals_q3[0]) - float(thr_05pct)
            thr_evt_proxy = float(np.quantile(nonq3_neg, 1.0 - 0.0004))
            evt_q3_m = fit_q3_dedup_evt_threshold(
                q3_z, q3_t, max_q3_fpr=0.010, bonferroni_m=1, z_ood_clean_hu=nonq3_neg
            )
            q3_fpr_at_evt = float(np.mean(np.asarray(vals_q3, dtype=np.float64) > float(evt_q3_m["z_thr"])))
            q3_k2_val = float(vals_q3[1]) if len(vals_q3) >= 2 else float(vals_q3[0])
            q3_k2_over_evt_iqr = (q3_k2_val - thr_evt_proxy) / iqr_sep
        thr_k1 = (0.5 * (vals_q3[0] + vals_q3[1])) if len(vals_q3) >= 2 else (vals_q3[0] + 1e-3)
        pred_k1 = za > thr_k1
        tp = int((pred_k1 & (ya > 0.5)).sum())
        fp = int((pred_k1 & (ya <= 0.5)).sum())
        fn = int(((~pred_k1) & (ya > 0.5)).sum())
        q3_k1_recall = float(tp) / float(max(1, tp + fn))
        q3_k1_f1 = float(2 * tp) / float(max(1, 2 * tp + fp + fn))
    else:
        thr_k1 = 0.0
        pred_0 = za > 0.0
        tp = int((pred_0 & (ya > 0.5)).sum())
        fp = int((pred_0 & (ya <= 0.5)).sum())
        fn = int(((~pred_0) & (ya > 0.5)).sum())
        q3_k1_recall = float(tp) / float(max(1, tp + fn)) if n_pos > 0 else 0.0
        q3_k1_f1 = float(2 * tp) / float(max(1, 2 * tp + fp + fn)) if n_pos > 0 else 0.0

    if z_pr_l:
        zp = np.concatenate(z_pr_l)
        yp = np.concatenate(y_pr_l)
        promo_auroc = _roc_auc_np(yp, zp) if (int((yp > 0.5).sum()) > 0 and int((yp <= 0.5).sum()) > 0) else 0.5
        promo_ap = _average_precision_np(yp, zp) if int((yp > 0.5).sum()) > 0 else 0.0
        promo_r_at_1pct = _r_at_fpr_np_v500(yp, zp, 0.01)
    else:
        promo_auroc, promo_ap, promo_r_at_1pct = 0.5, 0.0, 0.0
    sel_promo = 0.55 * promo_ap + 0.25 * promo_r_at_1pct + 0.20 * promo_auroc

    # Plan-B.7 (#903): 100% shift- & scale-invariant composite targeting B4's V1 r@1%/L300/mid120/Promo gaps while locking 0/92 Q3!
    hu_p998_bin = float(np.quantile(nonq3_neg + _LN2, 0.998)) if nonq3_neg.size >= 50 else 0.0
    if n_pos > 0 and n_neg > 0 and total >= 16:
        composite = (
            0.24 * r_at_05pct
            + 0.16 * r_at_1pct
            + 0.08 * r_at_02pct
            + 0.08 * short15_45_r05
            + 0.06 * mid120_300_r05
            + 0.14 * long300_r1
            + 0.11 * ai_ap
            + 0.05 * ai_auroc
            + 0.08 * sel_promo
            - 0.015 * min(nll, 5.0)
            - 0.14 * q3_dedup_fpr
            - 0.35 * max(0.0, q3_dedup_fpr - 0.005)
            - 0.08 * min(q3_norm_excess, 1.5)
        )
    else:
        composite = acc - 0.15 * nll
    return {
        "ai_auroc": round(ai_auroc, 6),
        "ai_ap": round(ai_ap, 6),
        "promo_auroc": round(promo_auroc, 6),
        "promo_ap": round(promo_ap, 6),
        "promo_r_at_1pct": round(promo_r_at_1pct, 6),
        "sel_promo": round(float(sel_promo), 6),
        "r_at_02pct_fpr": round(r_at_02pct, 6),
        "r_at_05pct_fpr": round(r_at_05pct, 6),
        "short15_45_r05": round(short15_45_r05, 6),
        "mid120_300_r05": round(mid120_300_r05, 6),
        "r_at_1pct_fpr": round(r_at_1pct, 6),
        "long300_r1": round(long300_r1, 6),
        "q3_k1_recall": round(q3_k1_recall, 6),
        "q3_k1_f1": round(q3_k1_f1, 6),
        "q3_dedup_fpr": round(q3_dedup_fpr, 6),
        "q3_top1_over_thr05": round(float(q3_top1_over_thr05), 5),
        "q3_fpr_at_evt": round(float(q3_fpr_at_evt), 6),
        "q3_k2_over_evt_iqr": round(float(q3_k2_over_evt_iqr), 5),
        "q3_k1_thr": round(float(thr_k1), 5),
        "hu_p998_bin": round(float(hu_p998_bin), 5),
        "acc": round(acc, 6),
        "nll": round(nll, 6),
        "n_has_ai": int(total),
        "composite": round(float(composite), 6),
        "s2_long_sel": round(float(0.50 * long300_r1 + 0.30 * ai_ap + 0.20 * r_at_1pct), 6),
    }


@torch.no_grad()
def _eval_text_fit_sel(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    return_dict: bool = False,
) -> Union[float, Dict[str, float]]:
    m = _eval_text_fit_metrics(model, batches, device)
    return m if return_dict else float(m["composite"])


def _extract_valid_1hz_tensor(batch: Mapping[str, Any], t_out: int, device: torch.device) -> torch.Tensor:
    B = int(batch["promo_y"].shape[0]) if "promo_y" in batch else int(batch["mel"].shape[0])
    if "mel_mask" in batch and isinstance(batch["mel_mask"], torch.Tensor):
        mm = batch["mel_mask"].to(device, dtype=torch.float32)
        n_full = min(t_out, int(mm.shape[1]) // 100)
        val = torch.zeros((B, t_out), device=device, dtype=torch.float32)
        if n_full > 0:
            val[:, :n_full] = (mm[:, : n_full * 100].reshape(B, n_full, 100).mean(dim=-1) > 0.5).float()
        if bool((val.sum(dim=-1) > 0).all()):
            return val
    if "promo_w" in batch and isinstance(batch["promo_w"], torch.Tensor):
        pw = batch["promo_w"][:, :t_out].to(device, dtype=torch.float32)
        if bool((pw > 0.0).any()):
            return (pw > 0.0).float()
    return torch.ones((B, t_out), device=device, dtype=torch.float32)


@torch.no_grad()
def _eval_omni_fit_metrics(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    mel_ext: Optional[GpuLogMelSpecAugExtractorV500] = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Dual-mode (`0.5 * sel_live + 0.5 * sel_vod`) single-pass eval incl. 1Hz AP/Soft-F1, onset@2s & canonical `video_mil` AUROC."""
    was_train = model.training
    model.eval()
    acc: Dict[str, Dict[str, Any]] = {
        tag: {
            "loss_acc": 0.0, "n_b": 0,
            "p1_scores": [], "p1_labels": [],
            "mil_scores": [], "mil_labels": [],
            "onset_hits": 0, "onset_total": 0,
        }
        for tag in ("live", "vod")
    }
    for b in batches:
        wb = _move_omni_batch_for_model(b, device)
        if mel_ext is not None:
            wb["mel"] = _mel_from_omni_batch(b, mel_ext, device, stage="eval", training=False)
        for mode_tag, live_flag in (("live", True), ("vod", False)):
            st = acc[mode_tag]
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_omni(wb, is_live=live_flag)
                loss, _ = _compute_omni_loss_v500(out, wb, pauc_w=0.0)
            st["loss_acc"] += float(loss.item())
            st["n_b"] += 1
            pl = out["promo_logit_1hz"].float()
            T_out = int(pl.shape[1])
            py = wb["promo_y"][:, :T_out].float()
            ig = wb.get("sponsor_ignore_mask", torch.zeros_like(py))[:, :T_out].float()
            v1 = _extract_valid_1hz_tensor(wb, T_out, device)
            eff_m = (v1 > 0.5) & (ig < 0.5)
            if bool(eff_m.any()):
                st["p1_scores"].append(pl[eff_m].detach().cpu().numpy().astype(np.float64))
                st["p1_labels"].append((py[eff_m] > 0.5).detach().cpu().numpy().astype(np.float64))
            vid_sys1 = compute_canonical_vid_sys1_v500(pl, v1, out["video_mil_logit"])
            vid_y = wb.get("video_mil_y", (py.amax(dim=-1) > 0.5).float()).float().reshape(-1)
            use_m = wb.get("use_mil_loss", torch.ones_like(vid_y)).float().reshape(-1) > 0.5
            if bool(use_m.any()):
                st["mil_scores"].append(vid_sys1[use_m].detach().cpu().numpy().astype(np.float64))
                st["mil_labels"].append((vid_y[use_m] > 0.5).detach().cpu().numpy().astype(np.float64))
            pl_np = pl.detach().cpu().numpy()
            py_np = py.detach().cpu().numpy()
            v1_np = v1.detach().cpu().numpy()
            for bi in range(pl_np.shape[0]):
                pos_idx = np.where((py_np[bi] > 0.5) & (v1_np[bi] > 0.5))[0]
                if pos_idx.size < 2:
                    continue
                st["onset_total"] += 1
                t0 = int(pos_idx[0])
                lo_pre = max(0, t0 - 5)
                pre_ok = True if t0 <= 1 else (float(np.max(pl_np[bi, lo_pre : max(lo_pre + 1, t0 - 1)])) <= 0.5)
                hi_on = min(T_out, t0 + 3)
                on_ok = float(np.max(pl_np[bi, max(0, t0 - 1) : hi_on])) > 0.0
                if pre_ok and on_ok:
                    st["onset_hits"] += 1

    mode_res: Dict[str, float] = {}
    for mode_tag in ("live", "vod"):
        st = acc[mode_tag]
        mean_loss = float(st["loss_acc"]) / float(max(1, int(st["n_b"])))
        p1_scores = st["p1_scores"]
        p1_labels = st["p1_labels"]
        mil_scores = st["mil_scores"]
        mil_labels = st["mil_labels"]
        onset_hits = int(st["onset_hits"])
        onset_total = int(st["onset_total"])
        if p1_scores:
            ps = np.concatenate(p1_scores)
            yl = np.concatenate(p1_labels)
            ap_1hz = _average_precision_np(yl, ps) if int((yl > 0.5).sum()) > 0 else 0.0
            prob_1hz = 1.0 / (1.0 + np.exp(-np.clip(ps, -20.0, 20.0)))
            soft_f1 = float((2.0 * np.sum(prob_1hz * yl) + 1e-4) / (np.sum(prob_1hz) + np.sum(yl) + 1e-4))
        else:
            ap_1hz, soft_f1 = 0.0, 0.0
        if mil_scores:
            ms = np.concatenate(mil_scores)
            my = np.concatenate(mil_labels)
            mil_auroc = _roc_auc_np(my, ms) if (int((my > 0.5).sum()) > 0 and int((my <= 0.5).sum()) > 0) else 0.5
        else:
            mil_auroc = 0.5
        onset_2s = float(onset_hits) / float(max(1, onset_total)) if onset_total > 0 else 0.0
        if onset_total > 0 and p1_scores and int((np.concatenate(p1_labels) > 0.5).sum()) > 0:
            sel_m = 0.35 * ap_1hz + 0.25 * soft_f1 + 0.20 * onset_2s + 0.20 * mil_auroc - 0.15 * min(mean_loss, 5.0)
        else:
            sel_m = -mean_loss
        mode_res[f"sel_{mode_tag}"] = round(float(sel_m), 6)
        mode_res[f"ap1hz_{mode_tag}"] = round(float(ap_1hz), 6)
        mode_res[f"softf1_{mode_tag}"] = round(float(soft_f1), 6)
        mode_res[f"onset2s_{mode_tag}"] = round(float(onset_2s), 6)
        mode_res[f"mil_auroc_{mode_tag}"] = round(float(mil_auroc), 6)
        mode_res[f"loss_{mode_tag}"] = round(float(mean_loss), 6)
    if was_train:
        model.train()
    mode_res["composite"] = round(0.5 * mode_res["sel_live"] + 0.5 * mode_res["sel_vod"], 6)
    return mode_res


@torch.no_grad()
def _eval_omni_fit_sel(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    mel_ext: Optional[GpuLogMelSpecAugExtractorV500] = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    return_dict: bool = False,
) -> Union[float, Dict[str, float]]:
    m = _eval_omni_fit_metrics(model, batches, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
    return m if return_dict else float(m["composite"])


@contextmanager
def _null_ctx() -> Iterator[None]:
    yield


_OMNI_SKIP_H2D_KEYS = frozenset(
    ("wav", "pcm_i16", "wav_i16", "mel", "pros_feat", "pros_mask", "pros_pos", "ctc_top14_ids", "ctc_buckets17_p")
)


def _move_omni_batch_for_model(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """Adapt `collate_omni_v500` canonical keys into `MeguvizOmniV500Model.forward_omni` with async H2D."""
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if k in _OMNI_SKIP_H2D_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    if "vis_images" in out and "frames" not in out:
        out["frames"] = out["vis_images"]
    if "out_sec" not in out and "promo_y" in out:
        out["out_sec"] = int(out["promo_y"].shape[1])
    return out


def _mel_from_omni_batch(
    batch: Mapping[str, Any],
    extractor: GpuLogMelSpecAugExtractorV500,
    device: torch.device,
    *,
    stage: str,
    training: bool,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """ALWAYS route `pcm_i16`/`wav` through `causal_agc_batch_torch_v500 -> GpuLogMelSpecAugExtractorV500` (clean on eval!)."""
    if "pcm_i16" in batch and isinstance(batch["pcm_i16"], torch.Tensor):
        wav = batch["pcm_i16"].to(device, dtype=torch.float32, non_blocking=True) * (1.0 / 32768.0)
    elif "wav" in batch and isinstance(batch["wav"], torch.Tensor):
        wav = batch["wav"].to(device, dtype=torch.float32, non_blocking=True)
    elif "mel" in batch and isinstance(batch["mel"], torch.Tensor):
        return batch["mel"].to(device, dtype=torch.float32, non_blocking=True)
    else:
        B = int(batch["page_input_ids"].shape[0])
        return torch.zeros((B, 64, extractor.n_mels), device=device, dtype=torch.float32)
    if training:
        wav, is_clean = pre_agc_waveform_aug_gpu_v500(wav, stage=stage, generator=generator)
        wav = causal_agc_batch_torch_v500(wav, route_changed=True)
        return extractor(wav, apply_specaug=True, clean_mask=is_clean, generator=generator)
    wav = causal_agc_batch_torch_v500(wav, route_changed=True)
    return extractor(wav, apply_specaug=False)


def _check_dead_init_v500(model: nn.Module, prefixes: Tuple[str, ...]) -> Dict[str, Any]:
    """`G_DEAD_INIT` diagnostic: flag tensors with uniform excess kurtosis `< -0.75`."""
    flagged: List[str] = []
    checked = 0
    for name, p in model.named_parameters():
        if not name.startswith(prefixes) or p.ndim < 2 or p.numel() < 1024:
            continue
        checked += 1
        w = p.detach().float().reshape(-1)
        std = w.std().clamp_min(1e-8)
        ek = float((((w - w.mean()) / std) ** 4).mean().item()) - 3.0
        if ek < -0.75:
            flagged.append(f"{name}:ek={ek:.2f}")
    return {"checked": checked, "n_flagged": len(flagged), "flagged": flagged[:8]}


def _run_lardo_and_guarded_qat(
    model: MeguvizOmniV500Model,
    *,
    stage_name: str,
    prefix_scope: Tuple[str, ...],
    eval_fn: Callable[[], float],
    step_fn: Callable[..., float],
    qat_steps: int,
    work_dir: Path,
    plan_name: str = DEFAULT_LARDO_PLAN_V500,
    scope_blocks: Optional[Set[int]] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    qat_peak_lr: Optional[float] = None,
    l2sp_lambda: float = 1e-4,
    build_ref_teacher: bool = True,
    eval_metrics_fn: Optional[Callable[[], Dict[str, float]]] = None,
    eval_mode_qat: bool = False,
    min_lr_ratio: float = 0.15,
    no_plateau: bool = False,
    qat_eval_every: int = 0,
) -> Dict[str, Any]:
    """Execute `L7` frozen-FP16 self-distill W8-QAT (optional `eval`-mode QAT + periodic ratchet) + `L13`/`L34` true `pack->unpack` MGVZ PTQ vs QAT Pareto ratchet."""
    dev = next(model.parameters()).device
    model.eval()
    pre_qat_fp32_sel = float(eval_fn())
    master_path = work_dir / f"{stage_name}_fp16_master.pt"
    master_sha = _save_fp16_master(model, master_path, {"stage": stage_name, "pre_qat_fit_sel": pre_qat_fp32_sel})
    master_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Unwrap real `codec_overrides` & filter strictly by `infer_block_id(k) in scope_blocks` (includes ALL 72 LoRA!)
    if scope_blocks is None:
        if any(pf.startswith(("b0_r0", "b1_text")) for pf in prefix_scope):
            eff_blocks: Set[int] = {0, 1}
        else:
            eff_blocks = {2, 3, 4}
    else:
        eff_blocks = set(scope_blocks)

    full_codec_map = _unwrap_plan_codec_overrides(model, plan_name=plan_name)
    filtered_map: Dict[str, str] = {
        k: v for k, v in full_codec_map.items()
        if infer_block_id(k) in eff_blocks
    }
    apply_plan_quant_modes_inplace(model, full_codec_map)

    # 1. L13 True PTQ baseline via real `pack_mgvz12a_v21 -> unpack_mgvz12a_v21` roundtrip of `master_sd`!
    set_v500_qat_mode(model, False)
    ptq_rt_sd, _ptq_sha, _ = _apply_true_mgvz_roundtrip_to_sd(model, master_sd_cpu, full_codec_map, scope_blocks=eff_blocks)
    model.load_state_dict({k: v.to(dev) for k, v in ptq_rt_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    model.eval()
    ptq_metrics: Optional[Dict[str, float]] = eval_metrics_fn() if callable(eval_metrics_fn) else None
    ptq_mgvz_sel = float(ptq_metrics["composite"]) if (ptq_metrics and "composite" in ptq_metrics) else float(eval_fn())
    del ptq_rt_sd

    def _check_l34_pareto(cand_m: Optional[Dict[str, float]]) -> bool:
        if not (ptq_metrics and cand_m):
            return True
        if "r_at_05pct_fpr" in ptq_metrics and "r_at_05pct_fpr" in cand_m:
            if float(cand_m["r_at_05pct_fpr"]) < float(ptq_metrics["r_at_05pct_fpr"]) - 0.005:
                return False
        if "r_at_1pct_fpr" in ptq_metrics and "r_at_1pct_fpr" in cand_m:
            if float(cand_m["r_at_1pct_fpr"]) < float(ptq_metrics["r_at_1pct_fpr"]) - 0.005:
                return False
        if "long300_r1" in ptq_metrics and "long300_r1" in cand_m:
            if float(cand_m["long300_r1"]) < float(ptq_metrics["long300_r1"]) - 0.008:
                return False
        if "promo_ap" in ptq_metrics and "promo_ap" in cand_m:
            if float(cand_m["promo_ap"]) < float(ptq_metrics["promo_ap"]) - 0.005:
                return False
        if "q3_dedup_fpr" in ptq_metrics and "q3_dedup_fpr" in cand_m:
            if float(cand_m["q3_dedup_fpr"]) > float(ptq_metrics["q3_dedup_fpr"]) + 0.008:
                return False
        return True

    # Restore clean FP16/FP32 master weights & build frozen-FP16 L7 teacher + L2-SP anchor
    model.load_state_dict({k: v.to(dev) for k, v in master_sd_cpu.items()}, strict=True)
    _invalidate_model_caches(model)
    ref_model: Optional[MeguvizOmniV500Model] = None
    if build_ref_teacher:
        ref_model = copy.deepcopy(model).to(dev).eval()
        set_v500_qat_mode(ref_model, False)
        for rp in ref_model.parameters():
            rp.requires_grad_(False)
    l2sp_anchors = (
        [(p, p.detach().float().clone(), float(l2sp_lambda)) for _n, p in model.named_parameters() if p.requires_grad]
        if float(l2sp_lambda) > 0.0
        else []
    )

    n_q = max(1, int(qat_steps))
    qat_sched: Optional[WsdLrScheduleV500] = None
    if opt is not None and qat_peak_lr is not None and qat_peak_lr > 0.0:
        if no_plateau:
            w_q = max(1, min(40, n_q // 16))
            st_q = 0
            dc_q = max(1, n_q - w_q)
        else:
            w_q = max(1, n_q // 10)
            st_q = max(0, n_q // 3)
            dc_q = max(1, n_q - w_q - st_q)
        qat_sched = WsdLrScheduleV500(float(qat_peak_lr), float(qat_peak_lr) * float(min_lr_ratio), w_q, st_q, dc_q, decay_kind="cosine")

    set_v500_qat_mode(model, True, codec_map=filtered_map or None)
    if eval_mode_qat:
        model.eval()
    else:
        model.train()
    best_mid_ste_sd: Optional[Dict[str, torch.Tensor]] = None
    best_mid_sel = float("-inf")
    best_mid_step = 0
    best_mid_pareto = False
    t_q0 = time.perf_counter()
    q_log = max(1, min(50, n_q // 6))
    sig_params = len(inspect.signature(step_fn).parameters)
    for st in range(1, n_q + 1):
        if qat_sched is not None and opt is not None and qat_peak_lr is not None:
            _set_optimizer_lr_ratio(opt, qat_sched.lr_at(st) / max(float(qat_peak_lr), 1e-12))
        if sig_params >= 3:
            ql = step_fn(st, ref_model, l2sp_anchors)
        elif sig_params == 2:
            ql = step_fn(st, ref_model)
        else:
            ql = step_fn(st)
        if n_q >= 10 and (st == 1 or st % q_log == 0 or st == n_q):
            dt = max(1e-3, time.perf_counter() - t_q0)
            sps = st / dt
            eta_m = (n_q - st) / max(sps, 1e-6) / 60.0
            print(f"[qat:{stage_name}] step {st}/{n_q} | loss={float(ql):.4f} | ptq_sel={ptq_mgvz_sel:.5f} | eval_mode={eval_mode_qat} | {sps:.2f} st/s | ETA={eta_m:.1f}m", flush=True)
        if int(qat_eval_every) > 0 and st < n_q and (st % int(qat_eval_every) == 0):
            set_v500_qat_mode(model, False)
            model.eval()
            mid_ste_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mid_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, mid_ste_sd, full_codec_map, scope_blocks=eff_blocks)
            model.load_state_dict({k: v.to(dev) for k, v in mid_rt_sd.items()}, strict=True)
            _invalidate_model_caches(model)
            mid_m = eval_metrics_fn() if callable(eval_metrics_fn) else None
            mid_sel = float(mid_m["composite"]) if (mid_m and "composite" in mid_m) else float(eval_fn())
            mid_ok = _check_l34_pareto(mid_m)
            print(f"[qat:{stage_name}:ratchet@{st}] mgvz_sel={mid_sel:.5f} (ptq={ptq_mgvz_sel:.5f}) l34_pareto={mid_ok}", flush=True)
            # Restore exact pre-eval STE weights to continue QAT smoothly (never reload quantized RT weights!)
            model.load_state_dict({k: v.to(dev) for k, v in mid_ste_sd.items()}, strict=True)
            _invalidate_model_caches(model)
            if math.isfinite(mid_sel) and mid_ok and mid_sel > best_mid_sel:
                best_mid_sel = mid_sel
                best_mid_step = st
                best_mid_pareto = True
                best_mid_ste_sd = mid_ste_sd
            else:
                del mid_ste_sd
            del mid_rt_sd
            set_v500_qat_mode(model, True, codec_map=filtered_map or None)
            if eval_mode_qat:
                model.eval()
            else:
                model.train()
    set_v500_qat_mode(model, False)
    if ref_model is not None:
        del ref_model
    del l2sp_anchors

    # 2. L13/L34 True post-QAT MGVZ roundtrip evaluation vs PTQ roundtrip (Pareto-monotonic 0-downside ratchet!)
    model.eval()
    post_qat_ste_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    post_rt_sd, _post_sha, _ = _apply_true_mgvz_roundtrip_to_sd(model, post_qat_ste_sd_cpu, full_codec_map, scope_blocks=eff_blocks)
    model.load_state_dict({k: v.to(dev) for k, v in post_rt_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    post_metrics: Optional[Dict[str, float]] = eval_metrics_fn() if callable(eval_metrics_fn) else None
    post_qat_mgvz_sel = float(post_metrics["composite"]) if (post_metrics and "composite" in post_metrics) else float(eval_fn())
    l34_pareto_ok = _check_l34_pareto(post_metrics)
    best_qat_step = n_q
    if best_mid_ste_sd is not None and best_mid_pareto and ((not l34_pareto_ok) or (best_mid_sel > post_qat_mgvz_sel)):
        post_qat_ste_sd_cpu = best_mid_ste_sd
        post_qat_mgvz_sel = best_mid_sel
        l34_pareto_ok = True
        best_qat_step = best_mid_step
    qat_adopted = bool(math.isfinite(post_qat_mgvz_sel) and (post_qat_mgvz_sel > ptq_mgvz_sel) and l34_pareto_ok)
    if not qat_adopted:
        model.load_state_dict({k: v.to(dev) for k, v in master_sd_cpu.items()}, strict=True)
        _invalidate_model_caches(model)
    else:
        # Keep trained STE master weights cleanly; save updated FP16 master for downstream stage/export
        model.load_state_dict({k: v.to(dev) for k, v in post_qat_ste_sd_cpu.items()}, strict=True)
        _invalidate_model_caches(model)
    del post_rt_sd, post_qat_ste_sd_cpu
    print(
        f"[qat:{stage_name}] DONE | pre_fp32={pre_qat_fp32_sel:.5f} | ptq_mgvz={ptq_mgvz_sel:.5f} "
        f"| post_qat_mgvz={post_qat_mgvz_sel:.5f}@{best_qat_step} | l34_pareto={l34_pareto_ok} | qat_adopted={qat_adopted}",
        flush=True,
    )
    return {
        "stage": stage_name,
        "master_path": str(master_path),
        "master_sha256": master_sha,
        "pre_qat_fit_sel": round(pre_qat_fp32_sel, 6),
        "ptq_mgvz_sel": round(ptq_mgvz_sel, 6),
        "post_qat_fit_sel": round(post_qat_mgvz_sel, 6),
        "post_qat_mgvz_sel": round(post_qat_mgvz_sel, 6),
        "best_qat_step": int(best_qat_step),
        "eval_mode_qat": bool(eval_mode_qat),
        "l34_pareto_ok": l34_pareto_ok,
        "qat_adopted": qat_adopted,
        "qat_steps": int(qat_steps),
        "plan_name": plan_name,
        "scope_blocks": sorted(eff_blocks),
        "n_scoped_codecs": len(filtered_map),
    }


def _attach_lora_if_present_in_sd(model: MeguvizOmniV500Model, sd: Mapping[str, Any]) -> int:
    """Auto-attach unfolded Block-3 `Omni-LoRA` before `load_state_dict(..., strict=True)` (#621 §2)."""
    for k, v in sd.items():
        if ".lora_a" in k and hasattr(v, "shape") and len(v.shape) == 2:
            r = int(v.shape[0])
            return model.attach_omni_lora(rank=r, alpha=float(2 * r), freeze_base=True)
    return 0


class _CyclicLoaderV500:
    """Streaming infinite cyclic iterator over a PyTorch `DataLoader` (zero single-batch pinning)."""

    def __init__(self, loader: DataLoader):
        self.loader = loader
        self._it: Optional[Iterator[Dict[str, Any]]] = None

    def next_batch(self) -> Dict[str, Any]:
        if self._it is None:
            self._it = iter(self.loader)
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self.loader)
            return next(self._it)


def _build_real_or_smoke_bundle(
    args: argparse.Namespace,
    cfg: V500OmniConfig,
    batch_size: int,
    *,
    stages_to_run: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Construct streaming train + independent `cal_fit` + quarantined `meta` loaders (zero `cal_cert` access!)."""
    tok_obj = _load_v500_tokenizer(args.vocab_path) if (args.vocab_path and Path(args.vocab_path).is_file()) else None
    clm_obj = _load_v500_charlm(args.charlm_path) if (args.charlm_path and Path(args.charlm_path).is_file()) else None
    st_list = list(stages_to_run) if stages_to_run else [str(getattr(args, "stage", "all"))]

    if args.smoke_test:
        n_items = max(batch_size * 2, 4)
        ds_t = SyntheticTextSmokeDatasetV500(n_items, max_len=16)
        t_batches: List[Dict[str, Any]] = []
        for s0 in (0, min(batch_size, n_items - 1)):
            items = [ds_t[i] for i in range(s0, min(s0 + batch_size, n_items))]
            tb = collate_text_v500(items)
            bs = int(tb["token_ids"].shape[0])
            t_raw = tb["token_ids"].to(torch.int32)
            tb["token_ids"] = torch.where(t_raw == 0, t_raw, (t_raw.remainder(cfg.vocab_size - 1) + 1)).to(torch.int32)
            e_raw = tb["eg_ids"].to(torch.int32)
            tb["eg_ids"] = torch.where(e_raw == 0, e_raw, (e_raw.remainder(cfg.engram_prime_mod) + 1)).to(torch.int32)
            if "y_ai" not in tb:
                tb["y_ai"] = torch.tensor([i % 3 for i in range(bs)], dtype=torch.long)
            if "y_pr" not in tb:
                tb["y_pr"] = torch.tensor([i % 3 for i in range(bs)], dtype=torch.long)
            if "is_q3" not in tb:
                tb["is_q3"] = torch.tensor([1.0 if (i == 0 and s0 > 0) else 0.0 for i in range(bs)], dtype=torch.float32)
            t_batches.append(tb)

        win_sec = 8
        max_f = 2
        ds_o = SyntheticOmniSmokeDatasetV500(n_items, win_sec=win_sec, max_vis_frames=max_f)
        o_batches: List[Dict[str, Any]] = []
        for s0 in (0, min(batch_size, n_items - 1)):
            items = [ds_o[i] for i in range(s0, min(s0 + batch_size, n_items))]
            if not items:
                continue
            ob = collate_omni_v500(items)
            # Keep smoke fast (<15s) while exercising real pcm_i16 -> causal_agc -> LogMel path at T_mel=64!
            if "pcm_i16" in ob and isinstance(ob["pcm_i16"], torch.Tensor):
                ob["pcm_i16"] = ob["pcm_i16"][:, : 64 * 160].contiguous()
                if "wav_i16" in ob:
                    ob["wav_i16"] = ob["pcm_i16"]
            if "mel_mask" in ob and isinstance(ob["mel_mask"], torch.Tensor):
                ob["mel_mask"] = ob["mel_mask"][:, :64].contiguous()
            ob.pop("mel", None)
            ob["vis_images"] = torch.randn((len(items), max_f, 3, 64, 64), dtype=torch.float32)
            ob["frames"] = ob["vis_images"]
            ob["vis_frames"] = ob["vis_images"]
            p_raw = ob["page_input_ids"].to(torch.int32)
            ob["page_input_ids"] = torch.where(p_raw == 0, p_raw, (p_raw.remainder(cfg.vocab_size - 1) + 1)).to(torch.int32)
            ob["token_ids"] = ob["page_input_ids"]
            pe_raw = ob["page_engram_ids"].to(torch.int32)
            ob["page_engram_ids"] = torch.where(pe_raw == 0, pe_raw, (pe_raw.remainder(cfg.engram_prime_mod) + 1)).to(torch.int32)
            ob["eg_ids"] = ob["page_engram_ids"]
            o_batches.append(ob)

        sample_texts = [
            "今天分享一个超好用的开源工具，大家可以在评论区交流讨论。",
            "这视频节奏太好了，[doge] 看完直接关注了！",
            "关于模型量化误差分析，这里给出三个关键实验结论。",
            "欢迎一键三连支持一下UP主，下期继续更新进阶教程！",
        ]
        dl_o_smoke = DataLoader(o_batches, batch_size=None, shuffle=False)
        return {
            "t_train_cyc": _CyclicLoaderV500(DataLoader(t_batches, batch_size=None, shuffle=False)),
            "t_cal_eval": t_batches,
            "t_meta_eval": None,
            "t_cf_cyc": None,
            "o_train_cyc": _CyclicLoaderV500(dl_o_smoke),
            "o_train_loader": dl_o_smoke,
            "o_cal_eval": o_batches,
            "ds_t_tr": None,
            "text_train_recs": [],
            "t_base_weights": None,
            "t_bridge": None,
            "t_bridge_audit": {"n_teachers_loaded": 0, "smoke_test": True},
            "t_feat_cache": None,
            "cal_text_recs": [],
            "meta_text_recs": [],
            "cal_omni_recs": [],
            "backfill_map": {},
            "text_train_vids_set": set(),
            "quarantine_stats": {},
            "sample_texts": sample_texts,
            "tok": tok_obj,
            "charlm": clm_obj,
            "text_max_len": 16,
            "n_train_text": n_items,
            "n_cal_text": n_items,
            "n_meta_text": 0,
            "n_train_omni": n_items,
            "n_cal_omni": n_items,
        }

    # Production shard-backed & real `v320` streaming loaders (strictly `train` + `cal_fit` + quarantined `meta` ONLY!)
    if tok_obj is None:
        raise ValueError(
            "Non-smoke execution requires valid --vocab-path (bili_zero_unk_wp_v500_12k.json); "
            "refusing silent all-zero tokenization / fake E1 degrade (#640 §3)."
        )
    if clm_obj is None:
        raise ValueError(
            "Non-smoke execution requires valid --charlm-path (charlm_v500.bin); "
            "refusing silent CharLM bypass (#640 §3)."
        )
    nw = max(0, int(args.num_workers))
    sp: Dict[str, Any] = {}
    if args.splits_json and Path(args.splits_json).is_file():
        sp = load_splits_json_v500(args.splits_json)
    backfill_map: Dict[str, Dict[str, Any]] = {}
    if args.video_meta_backfill and Path(args.video_meta_backfill).is_file():
        backfill_map = _load_video_meta_backfill_v500(args.video_meta_backfill)

    train_vids = list(sp.get("train_vid", sp.get("train", [])))
    cal_fit_vids = list(sp.get("cal_fit_v5", sp.get("cal_fit", [])))
    cal_cert_vids = list(sp.get("cal_cert_v5", sp.get("cal_cert", [])))
    cacbench_vids = list(
        sp.get(
            "cac_video_bench",
            sp.get(
                "cac_video_bench_ids_only",
                sp.get("cacbench_vid", sp.get("cac_bench_vid", sp.get("eval_frozen", []))),
            ),
        )
    )
    if (not args.smoke_test) and any(k in sp for k in ("cac_video_bench", "cac_video_bench_ids_only")):
        assert len(cacbench_vids) > 0, "Non-smoke splits-json has cac_video_bench* key but 0 IDs loaded!"

    # Cross-modal 0/0/0 video- and creator-disjoint quarantine (`V_hold = v_ft ∪ v_ct ∪ v_cb`, `UP_hold = up_mid(V_hold)`)
    collect_fn = getattr(_fd, "collect_holdout_vids_and_ups_v500", None)
    quar_fn = getattr(_fd, "filter_cross_modal_quarantine_v500", None)
    merge_bf_fn = getattr(_fd, "merge_video_meta_backfill_v500", None)
    if callable(collect_fn):
        v_hold, up_hold = collect_fn([cal_fit_vids, cal_cert_vids, cacbench_vids], backfill_map=backfill_map)
        v_tr_ct_cb, up_tr_ct_cb = collect_fn([train_vids, cal_cert_vids, cacbench_vids], backfill_map=backfill_map)
    else:
        v_hold = {
            canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or "")) if isinstance(r, Mapping) else canonicalize_bvid(str(r))
            for grp in (cal_fit_vids, cal_cert_vids, cacbench_vids) for r in grp
        } - {""}
        up_hold = set()
        v_tr_ct_cb = {
            canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or "")) if isinstance(r, Mapping) else canonicalize_bvid(str(r))
            for grp in (train_vids, cal_cert_vids, cacbench_vids) for r in grp
        } - {""}
        up_tr_ct_cb = set()

    # Seal Quarantine Gap B: collect CACBench v1/v2 ID-only holdouts (strict fail-closed on explicit CLI paths!)
    explicit_cb_paths: List[Path] = []
    raw_cb_arg = str(getattr(args, "cacbench_id_holdout", "") or "").strip()
    if raw_cb_arg:
        for part in raw_cb_arg.split(","):
            ps = part.strip()
            if ps:
                explicit_cb_paths.append(Path(ps))
    auto_cb_paths: List[Path] = []
    if args.text_train_jsonl and Path(args.text_train_jsonl).is_file():
        par_tt = Path(args.text_train_jsonl).parent
        for pat_cb in ("v320_final_pack_cert*.json", "cacbench*_ids_only*.json", "cac_bench*_ids*.json"):
            for cand_cb in sorted(par_tt.glob(pat_cb)):
                if cand_cb.is_file() and cand_cb not in explicit_cb_paths and cand_cb not in auto_cb_paths:
                    auto_cb_paths.append(cand_cb)
    cb_id_paths: List[Path] = list(explicit_cb_paths) + list(auto_cb_paths)
    if explicit_cb_paths:
        cb_v_ids, cb_u_ids = collect_cacbench_id_holdouts_v500(explicit_cb_paths, strict=True)
        v_hold = set(v_hold) | cb_v_ids
        up_hold = set(up_hold) | cb_u_ids
        v_tr_ct_cb = set(v_tr_ct_cb) | cb_v_ids
        up_tr_ct_cb = set(up_tr_ct_cb) | cb_u_ids
    if auto_cb_paths:
        cb_v_ids, cb_u_ids = collect_cacbench_id_holdouts_v500(auto_cb_paths, strict=False)
        v_hold = set(v_hold) | cb_v_ids
        up_hold = set(up_hold) | cb_u_ids
        v_tr_ct_cb = set(v_tr_ct_cb) | cb_v_ids
        up_tr_ct_cb = set(up_tr_ct_cb) | cb_u_ids

    # Stage-gated lazy loading (PERF-4): skip 512K text/cf/meta parsing on pure video stages & m4b-calib-meta!
    needs_text_train = any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill") for s in st_list)
    needs_text_cf = any(s in ("all", "m1-text") for s in st_list)
    needs_text_cal = any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill", "m3a-omni", "m3b-sys2") for s in st_list)
    is_text_only_oof = bool(getattr(args, "text_only_oof", False))
    needs_text_meta = any(s in ("all", "m3b-sys2") for s in st_list)
    needs_text_vids_scan = (not is_text_only_oof) and any(s in ("all", "m3b-sys2") for s in st_list)
    needs_omni_train = (
        any(s in ("all", "m2a-audio", "m2b-vision", "m3a-omni", "m4a-lardo-qat") for s in st_list)
        or ((not is_text_only_oof) and ("m3b-sys2" in st_list))
    )
    needs_omni_cal = (
        any(s in ("all", "m2a-audio", "m2b-vision", "m3a-omni", "m4a-lardo-qat") for s in st_list)
        or ((not is_text_only_oof) and ("m3b-sys2" in st_list))
    )

    pin_mem = torch.cuda.is_available()
    pw_kw = {"persistent_workers": True, "prefetch_factor": 2} if nw > 0 else {}
    quarantine_stats: Dict[str, Any] = {}
    if cb_id_paths:
        quarantine_stats["cacbench_id_holdout_files"] = [str(p) for p in cb_id_paths]

    # 1. Load & quarantine `cal_fit` text FIRST so 4T calibration & CF 13-gram scrub can reference it cleanly
    text_cal_recs: List[Dict[str, Any]] = []
    t_cal_eval_loader: Optional[DataLoader] = None
    if needs_text_cal:
        if args.text_cal_jsonl and Path(args.text_cal_jsonl).is_file():
            text_cal_recs = load_v320_jsonl_gz(args.text_cal_jsonl, cal_role="fit")
        else:
            text_cal_recs = [r for r in cal_fit_vids if isinstance(r, dict) and r.get("text")]
        # Pass `up_tr_ct_cb` (NOT None!) so creator-level leakage into `cal_fit` is sealed!
        if callable(quar_fn) and text_cal_recs and (v_tr_ct_cb or up_tr_ct_cb):
            cal_q, q_st = quar_fn(text_cal_recs, v_tr_ct_cb, up_tr_ct_cb, backfill_map=backfill_map, return_stats=True)
            if len(cal_q) >= 100:
                text_cal_recs = cal_q
                quarantine_stats["text_cal_fit"] = q_st
        if callable(merge_bf_fn) and text_cal_recs and backfill_map:
            text_cal_recs = merge_bf_fn(text_cal_recs, backfill_map)
        if not text_cal_recs:
            raise ValueError(
                "Non-smoke execution requires independent cal_fit text records (--text-cal-jsonl with cal_role='fit' "
                "or cal_fit_v5 text rows); refusing in-sample train fallback."
            )
        ds_t_ca = TextCommentDatasetV500(
            text_cal_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
            tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
        )
        t_cal_eval_loader = DataLoader(ds_t_ca, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_text_v500, **pw_kw)

    # 2. Real text train split + post-quarantine 4-Teacher sha16 bridge + fast in-RAM CSR feature_cache
    text_train_recs: List[Dict[str, Any]] = []
    raw_train_for_cf: Optional[List[Dict[str, Any]]] = None
    text_train_vids_set: Set[str] = set()
    dl_t_tr: Optional[DataLoader] = None
    ds_t_tr: Optional[TextCommentDatasetV500] = None
    t_base_weights: Optional[np.ndarray] = None
    t_bridge: Optional[Dict[str, np.ndarray]] = None
    t_bridge_audit: Dict[str, Any] = {"n_teachers_loaded": 0}
    t_feat_cache: Optional[Dict[str, Any]] = None
    if needs_text_train:
        if args.text_train_jsonl and Path(args.text_train_jsonl).is_file():
            text_train_recs = load_v320_jsonl_gz(args.text_train_jsonl)
        else:
            text_train_recs = [r for r in train_vids if isinstance(r, dict) and r.get("text")]
        # P0-2 (#691/#692): Capture raw text_train video IDs BEFORE quarantine so 682-clean diagnostic sees true overlap!
        text_train_vids_set = {
            canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or ""))
            for r in text_train_recs if isinstance(r, Mapping)
        } - {""}
        if needs_text_cf and args.text_cf_jsonl and Path(args.text_cf_jsonl).is_file():
            # Preserve true `orig_v230_idx` for exact Gap-A CF backfill BEFORE quarantine removes rows!
            raw_train_for_cf = [
                {
                    "orig_v230_idx": r.get("orig_v230_idx"),
                    "video_id": r.get("video_id") or r.get("bvid") or "",
                    "up_mid": r.get("up_mid") or r.get("mid") or r.get("author_id") or "",
                }
                for r in text_train_recs
            ]
        if callable(quar_fn) and text_train_recs and (v_hold or up_hold):
            text_train_recs, quarantine_stats["text_train"] = quar_fn(
                text_train_recs, v_hold, up_hold, backfill_map=backfill_map, return_stats=True,
            )
        if not text_train_recs:
            raise ValueError("No text training records found (provide --text-train-jsonl or text rows in --splits-json).")

        # Load approved 8-Teacher NPZ bridge caches post-quarantine by `sha16` dict (cb6 HARD-VETOED! comma-separated dirs/zips supported)
        t_npz_spec: Optional[str] = None
        raw_t_npz = getattr(args, "teacher_npz_dir", None)
        if raw_t_npz is not None and str(raw_t_npz).strip():
            t_npz_spec = str(raw_t_npz).strip()
        else:
            auto_dirs: List[str] = []
            cand_dirs = [Path("scratch/v320_bridges"), Path("scratch/v300_lab/bridges")]
            if args.text_train_jsonl and Path(args.text_train_jsonl).is_file():
                cand_dirs.insert(0, Path(args.text_train_jsonl).parent / "v320_bridges")
                cand_dirs.insert(1, Path(args.text_train_jsonl).parent / "v300_bridges")
                cand_dirs.insert(2, Path(args.text_train_jsonl).parent)
            seen_cd: Set[str] = set()
            for cd in cand_dirs:
                cd_s = str(cd)
                if cd_s in seen_cd:
                    continue
                seen_cd.add(cd_s)
                if cd.is_dir() and any((cd / str(sp["filename"])).is_file() for sp in _EIGHT_TEACHER_SPECS_V500):
                    auto_dirs.append(cd_s)
            if auto_dirs:
                t_npz_spec = ",".join(auto_dirs)
        if t_npz_spec is not None:
            br_cdir = Path(args.work_dir) if getattr(args, "work_dir", None) else None
            t_bridge, t_bridge_audit = load_eight_teacher_bridge_v500(
                t_npz_spec, text_train_recs, text_cal_recs, cache_dir=br_cdir,
            )
            print(
                f"[8T-bridge] loaded={t_bridge_audit.get('loaded_teachers')} cov={t_bridge_audit.get('train_bridge_cov')} "
                f"sub8_cov={t_bridge_audit.get('train_sub8_cov')} emb128_cov={t_bridge_audit.get('train_emb128_cov')} "
                f"gamma_4to8={t_bridge_audit.get('gamma_4to8')} vetoed={t_bridge_audit.get('vetoed_files')} "
                f"cal_consensus={t_bridge_audit.get('consensus_cal')}",
                flush=True,
            )

        # Build (or disk-reload in <1s) compact in-RAM CSR `feature_cache` ONCE for stage0-pretrain / m1-text / r0-distill!
        if (not bool(getattr(args, "skip_feature_cache", False))) and tok_obj is not None and any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill") for s in st_list):
            t_fc0 = time.perf_counter()
            csr_cdir = Path(args.work_dir) if getattr(args, "work_dir", None) else None
            t_feat_cache = _build_text_csr_feature_cache_v500(
                text_train_recs, tok_obj, clm_obj, cfg.max_len,
                vocab_path=args.vocab_path, charlm_path=args.charlm_path, cache_dir=csr_cdir,
            )
            fc_mb = (
                t_feat_cache["ids"].nbytes
                + t_feat_cache["side_f16"].nbytes
                + t_feat_cache["span_u8"].nbytes
                + t_feat_cache["offsets"].nbytes
            ) / float(1024 ** 2)
            src_lbl = "disk-cache" if t_feat_cache.get("reloaded_from_disk") else "built"
            print(f"[feature_cache] {src_lbl} CSR for {len(text_train_recs)} rows in {time.perf_counter() - t_fc0:.1f}s ({fc_mb:.1f} MiB)", flush=True)

        emit_e1_tr = any(s in ("all", "m1-text") for s in st_list)
        t_ds_kw: Dict[str, Any] = {
            "max_len": cfg.max_len,
            "engram_prime_mod": cfg.engram_prime_mod,
            "tokenizer_path": args.vocab_path,
            "charlm_path": args.charlm_path,
            "emit_e1": emit_e1_tr,
        }
        t_sig = inspect.signature(TextCommentDatasetV500.__init__).parameters
        if "training" in t_sig:
            t_ds_kw["training"] = True
        if "seed" in t_sig:
            t_ds_kw["seed"] = int(args.seed)
        if "enable_hah_splice" in t_sig:
            t_ds_kw["enable_hah_splice"] = bool(emit_e1_tr)
        if "hah_splice_p" in t_sig:
            t_ds_kw["hah_splice_p"] = 0.10
        if "teacher_bridge" in t_sig and t_bridge is not None:
            t_ds_kw["teacher_bridge"] = t_bridge
        if "feature_cache" in t_sig and t_feat_cache is not None:
            t_ds_kw["feature_cache"] = t_feat_cache
        ds_t_tr = TextCommentDatasetV500(text_train_recs, **t_ds_kw)
        t_weight_fn = getattr(_fd, "build_text_sample_weights_v500", None)
        if callable(t_weight_fn) and len(text_train_recs) > 0:
            t_base_weights = np.asarray(t_weight_fn(text_train_recs), dtype=np.float64)
            t_samp_gen = torch.Generator().manual_seed(int(args.seed) + 17)
            t_sampler = WeightedRandomSampler(torch.from_numpy(t_base_weights), num_samples=len(text_train_recs), replacement=True, generator=t_samp_gen)
            dl_t_tr = DataLoader(ds_t_tr, batch_size=batch_size, sampler=t_sampler, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_text_v500, drop_last=False, **pw_kw)
        else:
            dl_t_tr = DataLoader(ds_t_tr, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_text_v500, drop_last=False, **pw_kw)
    elif needs_text_vids_scan:
        # Lightweight streaming video-ID-only scan of raw text_train JSONL/GZ (no 512K dict/dataset RAM!)
        if args.text_train_jsonl and Path(args.text_train_jsonl).is_file():
            import gzip as _gzip_scan
            p_tt = Path(args.text_train_jsonl)
            opener = _gzip_scan.open if str(p_tt).endswith(".gz") else open
            _bv_re = re.compile(r'"(?:video_id|bvid)"\s*:\s*"([^"]+)"')
            with opener(str(p_tt), "rt", encoding="utf-8", errors="ignore") as _fh:
                for _ln in _fh:
                    _m = _bv_re.search(_ln)
                    if _m:
                        _bv = canonicalize_bvid(_m.group(1))
                        if _bv:
                            text_train_vids_set.add(_bv)
        else:
            text_train_vids_set = {
                canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or ""))
                for r in train_vids if isinstance(r, Mapping) and r.get("text")
            } - {""}

    # 3. Optional pairwise counterfactual dataset (`v320_cf_pairs_21k_clean.jsonl.gz`), sealed by Gap-A backfill + 13-gram scrub!
    t_cf_cyc: Optional[_CyclicLoaderV500] = None
    if needs_text_cf and args.text_cf_jsonl and Path(args.text_cf_jsonl).is_file():
        cf_recs = load_v320_jsonl_gz(args.text_cf_jsonl)
        if cf_recs:
            cal_hold_texts = [str(r.get("text") or r.get("raw_text") or "") for r in text_cal_recs if isinstance(r, Mapping)]
            cf_recs, quarantine_stats["text_cf_gap_a"] = backfill_and_quarantine_cf_pairs_v500(
                cf_recs,
                train_records=raw_train_for_cf,
                holdout_vids=v_hold,
                holdout_ups=up_hold,
                holdout_texts=cal_hold_texts,
                backfill_map=backfill_map,
            )
            if callable(quar_fn) and cf_recs and (v_hold or up_hold):
                cf_recs, quarantine_stats["text_cf"] = quar_fn(cf_recs, v_hold, up_hold, backfill_map=backfill_map, return_stats=True)
        raw_train_for_cf = None
        if cf_recs:
            cf_cls = getattr(_fd, "CounterfactualPairDatasetV500", None)
            cf_col = getattr(_fd, "collate_cf_pairs_v500", collate_text_v500)
            is_pairwise = isinstance(cf_recs[0], Mapping) and ("ai_text" in cf_recs[0] and "human_text" in cf_recs[0])
            if is_pairwise and cf_cls is not None:
                ds_cf = cf_cls(
                    cf_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
                    tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
                )
            else:
                ds_cf = TextCommentDatasetV500(
                    cf_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
                    tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
                )
            t_cf_cyc = _CyclicLoaderV500(DataLoader(ds_cf, batch_size=max(1, batch_size // 2), shuffle=True, num_workers=nw, pin_memory=pin_mem, collate_fn=cf_col, **pw_kw))

    # Optional quarantined Meta text dataset (`v320_meta_v25_train_unseen_clean.jsonl.gz`)
    meta_text_recs: List[Dict[str, Any]] = []
    t_meta_eval_loader: Optional[DataLoader] = None
    if needs_text_meta and args.text_meta_jsonl and Path(args.text_meta_jsonl).is_file():
        meta_text_recs = load_v320_jsonl_gz(args.text_meta_jsonl)
        if callable(quar_fn) and meta_text_recs and v_hold:
            meta_text_recs, quarantine_stats["text_meta"] = quar_fn(
                meta_text_recs, v_hold, up_hold, backfill_map=backfill_map, return_stats=True,
            )
        if callable(merge_bf_fn) and meta_text_recs and backfill_map:
            meta_text_recs = merge_bf_fn(meta_text_recs, backfill_map)
        if meta_text_recs:
            ds_t_mt = TextCommentDatasetV500(
                meta_text_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
                tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
            )
            t_meta_eval_loader = DataLoader(ds_t_mt, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_text_v500, **pw_kw)

    # Real video-audio shard loaders (`cal_fit_v5` kept strictly independent; skipped on text-only / m4b-calib-meta!)
    omni_bs_arg = int(getattr(args, "omni_bs", 0) or 0)
    omni_bs = omni_bs_arg if omni_bs_arg > 0 else max(1, batch_size // 4)
    is_m2a_only = (st_list == ["m2a-audio"])
    is_m2b_only = (st_list == ["m2b-vision"])
    dl_o_tr: Optional[DataLoader] = None
    o_train_seq_loader: Optional[DataLoader] = None
    o_cal_eval_loader: Optional[DataLoader] = None
    if needs_omni_train or needs_omni_cal:
        if args.shards_dir and Path(args.shards_dir).is_dir() and train_vids:
            ds_o_tr = OmniWindowDatasetV500(
                [args.shards_dir], train_vids, win_sec=60, max_vis_frames=16, training=True,
                tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
                video_meta_backfill_path=args.video_meta_backfill,
                engram_prime_mod=cfg.engram_prime_mod,
                skip_vision=is_m2a_only,
                skip_audio=is_m2b_only,
                anchor_start_zero=is_m2a_only,
                gpu_audio_aug=True,
            )
            if not cal_fit_vids:
                raise ValueError(
                    "Non-smoke execution requires independent cal_fit_v5 video records in --splits-json; "
                    "refusing in-sample train fallback."
                )
            ds_o_ca = OmniWindowDatasetV500(
                [args.shards_dir], cal_fit_vids, win_sec=60, max_vis_frames=16, training=False,
                tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
                video_meta_backfill_path=args.video_meta_backfill,
                engram_prime_mod=cfg.engram_prime_mod,
                skip_vision=is_m2a_only,
                skip_audio=is_m2b_only,
                anchor_start_zero=is_m2a_only,
                gpu_audio_aug=True,
            )
            # Pre-warm fork-safe TarShardIndexV500 ONCE in parent for video stages (zero N-worker rescan!)
            ds_o_ca._idx = ds_o_tr._lazy_idx()
            ds_o_ca._backfill = ds_o_tr._lazy_backfill()
            is_m3b_only = (st_list == ["m3b-sys2"])
            if not is_m3b_only:
                v_weight_fn = getattr(_fd, "build_video_sample_weights_v500", None)
                if callable(v_weight_fn) and (not is_m2a_only) and (not is_m2b_only) and len(train_vids) > 0:
                    v_w = np.asarray(v_weight_fn(train_vids, backfill_map or ds_o_tr._lazy_backfill()), dtype=np.float64)
                    v_samp_gen = torch.Generator().manual_seed(int(args.seed) + 31)
                    v_sampler = WeightedRandomSampler(torch.from_numpy(v_w), num_samples=len(train_vids), replacement=True, generator=v_samp_gen)
                    dl_o_tr = DataLoader(ds_o_tr, batch_size=omni_bs, sampler=v_sampler, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500, **pw_kw)
                else:
                    dl_o_tr = DataLoader(ds_o_tr, batch_size=omni_bs, shuffle=True, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500, **pw_kw)
            if any(s in ("all", "m3b-sys2") for s in st_list):
                o_train_seq_loader = DataLoader(ds_o_tr, batch_size=omni_bs, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500)
            o_cal_eval_loader = DataLoader(ds_o_ca, batch_size=omni_bs, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500, **pw_kw)
        else:
            raise ValueError("Non-smoke execution requires valid --shards-dir and train_vid records in --splits-json.")

    sample_texts = [str(r.get("text", "")) for r in text_train_recs[:64] if r.get("text")]
    return {
        "t_train_cyc": _CyclicLoaderV500(dl_t_tr) if dl_t_tr is not None else None,
        "t_cal_eval": t_cal_eval_loader,
        "t_meta_eval": t_meta_eval_loader,
        "t_cf_cyc": t_cf_cyc,
        "o_train_cyc": _CyclicLoaderV500(dl_o_tr) if dl_o_tr is not None else None,
        "o_train_loader": o_train_seq_loader,
        "o_cal_eval": o_cal_eval_loader,
        "ds_t_tr": ds_t_tr,
        "text_train_recs": text_train_recs,
        "t_base_weights": t_base_weights,
        "t_bridge": t_bridge,
        "t_bridge_audit": t_bridge_audit,
        "t_feat_cache": t_feat_cache,
        "cal_text_recs": text_cal_recs,
        "meta_text_recs": meta_text_recs,
        "cal_omni_recs": cal_fit_vids,
        "backfill_map": backfill_map,
        "text_train_vids_set": text_train_vids_set,
        "quarantine_stats": quarantine_stats,
        "sample_texts": sample_texts,
        "tok": tok_obj,
        "charlm": clm_obj,
        "text_max_len": cfg.max_len,
        "n_train_text": len(text_train_recs),
        "n_cal_text": len(text_cal_recs),
        "n_meta_text": len(meta_text_recs),
        "n_train_omni": len(train_vids),
        "n_cal_omni": len(cal_fit_vids),
    }


def _build_m3_window_weights_batch(
    ob: Mapping[str, Any],
    B: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute `[B, 14]` window-overlap M3 teacher weights via `compute_m3_window_weights_14d`."""
    w_fn = getattr(_fd, "compute_m3_window_weights_14d", None)
    if not callable(w_fn):
        return torch.ones((B, 14), device=device, dtype=torch.float32)
    ws_raw = ob.get("win_start")
    if ws_raw is None:
        # Parse `_t<sec>` from window_id if win_start tensor wasn't collated
        wids = ob.get("window_id", [])
        ws_vals: List[float] = []
        for i in range(B):
            wid = str(wids[i]) if i < len(wids) else ""
            m_t = re.search(r"_(?:t|w)(\d+(?:\.\d+)?)$", wid)
            ws_vals.append(float(m_t.group(1)) if m_t else 0.0)
        ws_in: Any = np.asarray(ws_vals, dtype=np.float32)
    else:
        ws_in = ws_raw
    intra_in = ob.get("is_intra_vid_neg", np.zeros((B,), dtype=np.float32))
    pdrop_in = ob.get("page_dropped", np.zeros((B,), dtype=np.float32))
    w_np = np.asarray(w_fn(ws_in, is_intra_vid_neg=intra_in, page_dropped=pdrop_in), dtype=np.float32)
    if w_np.ndim == 1:
        w_np = np.broadcast_to(w_np[None, :], (B, 14)).copy()
    return torch.from_numpy(w_np).to(device=device, dtype=torch.float32)


@torch.no_grad()
def _eval_m2a_cal_loss_v500(
    model: MeguvizOmniV500Model,
    o_cal_eval: Sequence[Mapping[str, Any]],
    mel_ext: GpuLogMelSpecAugExtractorV500,
    teacher_reader: TeacherCacheReaderV500,
    device: torch.device,
    *,
    smoke_test: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Evaluate `cal_fit_v5` `soft_ctc_rb_kl + 0.35 * vad_kl` with clean causal AGC (`training=False`)."""
    was_train = model.training
    model.eval()
    kl_sum = 0.0
    vad_sum = 0.0
    n_b = 0
    for ob in o_cal_eval:
        mel = _mel_from_omni_batch(ob, mel_ext, device, stage="m2a-audio", training=False)
        mel_mask_in: Optional[torch.Tensor] = None
        if "mel_mask" in ob and isinstance(ob["mel_mask"], torch.Tensor):
            mm_raw = ob["mel_mask"].to(device, dtype=torch.float32)
            t_mel = int(mel.shape[1])
            if mm_raw.shape[1] == t_mel:
                mel_mask_in = mm_raw
            elif mm_raw.shape[1] > t_mel:
                mel_mask_in = F.adaptive_max_pool1d(mm_raw.unsqueeze(1), t_mel).squeeze(1)
            else:
                mel_mask_in = F.pad(mm_raw, (0, t_mel - int(mm_raw.shape[1])), value=0.0)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            ao = model.forward_audio(mel, mel_mask=mel_mask_in)
        ctc_logits = ao["ctc_logits_12hz"].float()
        vad_logits = ao["vad_logits_12hz"].float()
        B_a, T12, V_stu = int(ctc_logits.shape[0]), int(ctc_logits.shape[1]), int(ctc_logits.shape[2])
        if mel_mask_in is not None and int(mel_mask_in.shape[1]) >= 8:
            m12_pool = F.avg_pool1d(mel_mask_in.unsqueeze(1), kernel_size=8, stride=8).squeeze(1)
            if int(m12_pool.shape[1]) < T12:
                m12_pool = F.pad(m12_pool, (0, T12 - int(m12_pool.shape[1])), value=0.0)
            mask_12hz = (m12_pool[:, :T12] > 0.5).float()
        else:
            mask_12hz = torch.ones((B_a, T12), device=device, dtype=torch.float32)
        w_ids = [f"w{i}" for i in range(B_a)] if (smoke_test or "window_id" not in ob) else [str(x) for x in ob["window_id"]]
        try:
            tb_c = teacher_reader.fetch_batch(w_ids, t12=T12, device=device)
        except FileNotFoundError:
            continue
        top14_ids = tb_c["ctc_top14_ids"][:, :T12, :].to(device, dtype=torch.long)
        blank_slot = V_stu - 1
        rem_slot = V_stu
        if V_stu != CTC_STUDENT_LOGITS:
            top14_ids = top14_ids.remainder(max(1, blank_slot))
        loss_kl = soft_ctc_rb_kl_fp32(
            ctc_logits, top14_ids, tb_c["ctc_buckets17_p"][:, :T12, :].to(device, dtype=torch.float32),
            mask_12hz, tb_c["w_ctc_gate"].to(device, dtype=torch.float32),
            blank_idx=blank_slot, rem_idx=rem_slot,
        )
        m12_den = mask_12hz.sum().clamp_min(1.0)
        vad_tgt = tb_c["vad_probs3"][:, :T12, :].to(device, dtype=torch.float32)
        loss_vad = (_fp32_xlogy_kl(vad_tgt, F.log_softmax(vad_logits, dim=-1)) * mask_12hz).sum() / m12_den
        kl_sum += float(loss_kl.item())
        vad_sum += float(loss_vad.item())
        n_b += 1
    if was_train:
        model.train()
    if n_b == 0:
        return {"ctc_kl": 0.0, "vad_kl": 0.0, "val_loss": 0.0, "val_score": 0.0, "n_batches": 0}
    kl_m = kl_sum / float(n_b)
    vad_m = vad_sum / float(n_b)
    tot = kl_m + 0.35 * vad_m
    return {"ctc_kl": round(kl_m, 6), "vad_kl": round(vad_m, 6), "val_loss": round(tot, 6), "val_score": round(-tot, 6), "n_batches": n_b}


def _load_init_ckpt_sd_v500(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load state_dict from `.pt`, `.mgvz`, or Peak bootable `.zip` safely (`weights_only=True`)."""
    p = Path(path)
    meta: Dict[str, Any] = {"source": str(p), "format": p.suffix.lower()}
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            mgvz_names = [nm for nm in zf.namelist() if nm.endswith(".mgvz")]
            if not mgvz_names:
                raise ValueError(f"No .mgvz payload inside bootable zip {p}")
            _hdr, sd = unpack_mgvz12a_v21(zf.read(mgvz_names[0]), return_torch=True)
            meta["mgvz_member"] = mgvz_names[0]
            return dict(sd), meta
    if p.suffix.lower() == ".mgvz":
        _hdr, sd = unpack_mgvz12a_v21(p.read_bytes(), return_torch=True)
        return dict(sd), meta
    ck = torch.load(str(p), map_location="cpu", weights_only=True)
    if isinstance(ck, Mapping):
        sd = ck.get("state_dict", ck.get("model_state", ck))
        if isinstance(ck.get("lardo_plan_name"), str):
            meta["lardo_plan_name"] = str(ck["lardo_plan_name"])
        return dict(sd), meta
    return dict(ck), meta


def _renorm_class_mass_56_36_8_v500(weights: np.ndarray, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Re-normalize sampling weights to preserve exact `56% HU / 36% AI / 8% T2_soft` class mass (`L8/L33`)."""
    w = np.maximum(np.asarray(weights, dtype=np.float64).copy(), 1e-8)
    n = len(records)
    if n == 0 or w.size != n:
        return w
    cls_id = np.zeros((n,), dtype=np.int32)
    for i, r in enumerate(records):
        if not isinstance(r, Mapping):
            continue
        is_soft = float(r.get("is_soft_t2") or 0.0) > 0.5
        s8_v = r.get("y_sub8")
        try:
            s8_i = int(round(float(s8_v))) if s8_v is not None else -1
        except Exception:
            s8_i = -1
        ya_v = r.get("y_ai")
        try:
            ya_f = float(ya_v) if ya_v is not None else 0.0
        except Exception:
            ya_f = 0.0
        if is_soft or s8_i == 7:
            cls_id[i] = 2
        elif ya_f >= 0.5:
            cls_id[i] = 1
        else:
            cls_id[i] = 0
    tgt_mass = {0: 0.56, 1: 0.36, 2: 0.08}
    present_mass = sum(m_v for c_i, m_v in tgt_mass.items() if bool((cls_id == c_i).any()))
    if present_mass > 0.0:
        for c_i, m_v in tgt_mass.items():
            cm = cls_id == c_i
            if bool(cm.any()):
                s_c = float(w[cm].sum())
                if s_c > 0.0:
                    w[cm] *= (m_v / present_mass) / s_c
    tot = float(w.sum())
    if tot > 0.0:
        w *= float(n) / tot
    return w


@torch.no_grad()
def _run_full_scan_hard_mining_v500(
    model: MeguvizOmniV500Model,
    records: Sequence[Mapping[str, Any]],
    base_weights: np.ndarray,
    *,
    feature_cache: Optional[Mapping[str, Any]],
    teacher_bridge: Optional[Mapping[str, np.ndarray]],
    tokenizer_path: Optional[Union[str, Path]],
    charlm_path: Optional[Union[str, Path]],
    max_len: int,
    engram_prime_mod: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    batch_size: int = 128,
    max_boost: float = 2.0,
    dual_b4_model: Optional[MeguvizOmniV500Model] = None,
    dual_init_legacy_b4: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """100% single-pass teacher-verified dual-task hard-error mining (`has_ai`/`has_pr`-gated, top-K capped, 56/36/8 renormed)."""
    n = len(records)
    if n == 0 or base_weights.size != n:
        bw = np.asarray(base_weights, dtype=np.float64).copy()
        return {"ai": bw, "pr": bw}, {"n_scanned": 0, "n_boosted_ai_fp": 0, "n_boosted_ai_fn": 0, "n_boosted_pr_fp": 0}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    was_train = model.training
    model.eval()
    if dual_b4_model is not None:
        dual_b4_model.eval()
    t0 = time.perf_counter()
    fc_off = feature_cache.get("offsets") if isinstance(feature_cache, Mapping) else None
    fc_ids = feature_cache.get("ids") if isinstance(feature_cache, Mapping) else None
    fc_side = feature_cache.get("side_f16") if isinstance(feature_cache, Mapping) else None
    use_fast_csr_scan = bool(
        fc_off is not None
        and fc_ids is not None
        and fc_side is not None
        and len(fc_off) >= n + 1
        and all((not isinstance(r, Mapping)) or (r.get("token_ids") is None) for r in records)
    )
    if use_fast_csr_scan:
        # Plan-B.8 ([P0-SPEED-B8-1] / [P0-NEON-B8-2]): Length-sorted direct CSR mining (~22s vs 808s, bit-exact parity!)
        off_np = np.asarray(fc_off[: n + 1], dtype=np.int64)
        lens_np = np.minimum(int(max_len), np.maximum(0, off_np[1:] - off_np[:-1])).astype(np.int32)
        order = np.argsort(lens_np, kind="stable")
        z_ai_gpu = torch.zeros((n,), device=device, dtype=torch.float32)
        z_pr_gpu = torch.zeros((n,), device=device, dtype=torch.float32)
        z_b4_gpu = torch.zeros((n,), device=device, dtype=torch.float32) if dual_b4_model is not None else None
        pos = 0
        with torch.no_grad():
            while pos < n:
                end_512 = min(n, pos + 512)
                if int(lens_np[order[end_512 - 1]]) <= 128:
                    end_p = end_512
                else:
                    end_256 = min(n, pos + 256)
                    if int(lens_np[order[end_256 - 1]]) <= 256:
                        end_p = end_256
                    else:
                        end_p = min(n, pos + max(32, min(128, int(batch_size))))
                b_idx = order[pos:end_p]
                b_n = int(b_idx.size)
                l_max = int(lens_np[b_idx[-1]]) if b_n > 0 else 1
                l_pad = min(int(max_len), max(16, ((max(1, l_max) + 15) // 16) * 16))
                t_ids_np = np.zeros((b_n, l_pad), dtype=np.int32)
                t_msk_np = np.zeros((b_n, l_pad), dtype=np.float32)
                ts20_np = np.zeros((b_n, l_pad, 20), dtype=np.float32)
                for bi, ri in enumerate(b_idx.tolist()):
                    nc = int(lens_np[ri])
                    if nc > 0:
                        sc = int(off_np[ri])
                        t_ids_np[bi, :nc] = fc_ids[sc : sc + nc]
                        t_msk_np[bi, :nc] = 1.0
                        ts20_np[bi, :nc] = fc_side[sc : sc + nc]
                t_ids_t = torch.from_numpy(t_ids_np)
                eg_t = compute_engram_ids_v500(t_ids_t, vocab_mod=int(engram_prime_mod))
                t_ids_d = t_ids_t.to(device, dtype=torch.int32, non_blocking=True)
                t_msk_d = torch.from_numpy(t_msk_np).to(device, dtype=torch.float32, non_blocking=True)
                eg_d = eg_t.to(device, dtype=torch.int32, non_blocking=True)
                ts20_d = torch.from_numpy(ts20_np).to(device, dtype=torch.float32, non_blocking=True)
                idx_d = torch.from_numpy(b_idx.astype(np.int64)).to(device, dtype=torch.long, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(t_ids_d, t_msk_d, eg_d, ts20_d)
                    out_b4_s = dual_b4_model.forward_text(
                        t_ids_d, t_msk_d, eg_d, _ts20_for_dual_init_v500(ts20_d, t_msk_d, legacy_b4=dual_init_legacy_b4)
                    ) if dual_b4_model is not None else None
                z_ai_gpu.index_copy_(0, idx_d, out["z_ai"].float().reshape(-1))
                z_pr_gpu.index_copy_(0, idx_d, out["z_pr"].float().reshape(-1))
                if z_b4_gpu is not None and out_b4_s is not None:
                    z_b4_gpu.index_copy_(0, idx_d, out_b4_s["z_ai"].float().reshape(-1))
                pos = end_p
        z_ai_all = z_ai_gpu.cpu().numpy()
        z_pr_all = z_pr_gpu.cpu().numpy()
        z_b4_all = z_b4_gpu.cpu().numpy() if z_b4_gpu is not None else None
        cursor = n
    else:
        ds_scan = TextCommentDatasetV500(
            list(records),
            max_len=max_len,
            engram_prime_mod=engram_prime_mod,
            tokenizer_path=tokenizer_path,
            charlm_path=charlm_path,
            emit_e1=False,
            training=False,
            enable_hah_splice=False,
            teacher_bridge=teacher_bridge,
            feature_cache=feature_cache,
        )
        dl_scan = DataLoader(ds_scan, batch_size=max(32, int(batch_size)), shuffle=False, num_workers=0, collate_fn=collate_text_v500)
        z_ai_all = np.zeros((n,), dtype=np.float32)
        z_pr_all = np.zeros((n,), dtype=np.float32)
        z_b4_all = np.zeros((n,), dtype=np.float32) if dual_b4_model is not None else None
        cursor = 0
        with torch.no_grad():
            for tb in dl_scan:
                t_ids, t_msk, eg, ts20, _ = _trim_text_batch_leff_v500(
                    tb["token_ids"], tb["attn_mask"], tb["eg_ids"], tb["tok_side20"]
                )
                t_ids_d = t_ids.to(device, dtype=torch.int32, non_blocking=True)
                t_msk_d = t_msk.to(device, dtype=torch.float32, non_blocking=True)
                eg_d = eg.to(device, dtype=torch.int32, non_blocking=True)
                ts20_d = ts20.to(device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(t_ids_d, t_msk_d, eg_d, ts20_d)
                    out_b4_s = dual_b4_model.forward_text(
                        t_ids_d, t_msk_d, eg_d, _ts20_for_dual_init_v500(ts20_d, t_msk_d, legacy_b4=dual_init_legacy_b4)
                    ) if dual_b4_model is not None else None
                b_n = int(out["z_ai"].shape[0])
                end_i = min(n, cursor + b_n)
                take = end_i - cursor
                z_ai_all[cursor:end_i] = out["z_ai"][:take].float().cpu().numpy()
                z_pr_all[cursor:end_i] = out["z_pr"][:take].float().cpu().numpy()
                if z_b4_all is not None and out_b4_s is not None:
                    z_b4_all[cursor:end_i] = out_b4_s["z_ai"][:take].float().cpu().numpy()
                cursor = end_i
    if was_train:
        model.train()

    has_br = teacher_bridge.get("has_bridge_ai", teacher_bridge.get("has_bridge")) if teacher_bridge is not None else None
    has_br_pr = teacher_bridge.get("has_bridge_pr", has_br) if teacher_bridge is not None else None
    t_ai_br = teacher_bridge.get("t_ai_4t") if teacher_bridge is not None else None
    t_pr_br = teacher_bridge.get("t_pr_4t") if teacher_bridge is not None else None
    ai_fp_cands: List[Tuple[float, int]] = []
    ai_fn_cands: List[Tuple[float, int]] = []
    pr_fp_cands: List[Tuple[float, int]] = []
    cap = float(max(1.0, max_boost))
    for i, r in enumerate(records):
        if not isinstance(r, Mapping):
            continue
        if float(r.get("is_soft_t2") or 0.0) > 0.5:
            continue
        br_ok = bool(has_br is not None and i < len(has_br) and float(has_br[i]) > 0.5)
        br_pr_ok = bool(has_br_pr is not None and i < len(has_br_pr) and float(has_br_pr[i]) > 0.5)
        # Strict `has_ai` gating
        has_ai_r = True
        if r.get("has_ai") is not None:
            try:
                has_ai_r = float(r.get("has_ai")) > 0.5
            except Exception:
                has_ai_r = True
        ya_raw = r.get("y_ai")
        if has_ai_r and ya_raw is not None:
            try:
                yaf = float(ya_raw)
                if math.isfinite(yaf) and yaf >= 0.0:
                    # `_LN2` Site 4: mine in aligned binary log-odds space z_bin = z_raw + ln(2)!
                    za_i = float(z_ai_all[i]) + _LN2
                    if yaf < 0.5 and za_i > 0.2:
                        if (not br_ok) or float(t_ai_br[i]) <= -0.5:
                            ai_fp_cands.append((za_i, i))
                    elif yaf >= 0.5 and za_i < 0.8:
                        if (not br_ok) or float(t_ai_br[i]) >= 0.0:
                            ai_fn_cands.append((-za_i, i))
            except Exception:
                pass
        # Strict `has_pr` gating (protects 213,395 unlabeled `has_pr==0` rows!)
        has_pr_r = True
        if r.get("has_pr") is not None:
            try:
                has_pr_r = float(r.get("has_pr")) > 0.5
            except Exception:
                has_pr_r = True
        yp_raw = r.get("y_pr") if r.get("y_pr") is not None else r.get("y_promo")
        if has_pr_r and yp_raw is not None:
            try:
                ypf = float(yp_raw)
                if math.isfinite(ypf) and ypf >= 0.0:
                    zp_i = float(z_pr_all[i]) + _LN2
                    if ypf < 0.5 and zp_i > -0.5:
                        if (not br_pr_ok) or float(t_pr_br[i]) <= -0.5:
                            pr_fp_cands.append((zp_i, i))
            except Exception:
                pass

    # Cap top-K hard errors (`ai_fp <= 900`, `ai_fn <= 3200`, `promo_fp <= 400`, max boost `<= 2.0x`) + binary flags for quadratic barriers
    ai_fp_cands.sort(reverse=True)
    ai_fn_cands.sort(reverse=True)
    pr_fp_cands.sort(reverse=True)
    top_ai_fp = ai_fp_cands[:900]
    top_ai_fn = ai_fn_cands[:3200]
    top_pr_fp = pr_fp_cands[:400]

    boost_ai = np.ones((n,), dtype=np.float64)
    mined_ai_fp = np.zeros((n,), dtype=np.uint8)
    mined_ai_fn = np.zeros((n,), dtype=np.uint8)
    mined_pr_fp = np.zeros((n,), dtype=np.uint8)
    for sev, idx_h in top_ai_fp:
        boost_ai[idx_h] = max(boost_ai[idx_h], min(cap, 1.40 + 0.25 * min(2.4, sev)))
        mined_ai_fp[idx_h] = 1
    for sev, idx_h in top_ai_fn:
        boost_ai[idx_h] = max(boost_ai[idx_h], min(cap, 1.35 + 0.20 * min(3.2, sev)))
        mined_ai_fn[idx_h] = 1
    boost_pr = np.ones((n,), dtype=np.float64)
    for sev, idx_h in top_pr_fp:
        boost_pr[idx_h] = max(boost_pr[idx_h], min(cap, 1.45 + 0.25 * min(2.2, sev)))
        mined_pr_fp[idx_h] = 1

    bw = np.asarray(base_weights, dtype=np.float64)
    dual_disagree_neg = np.zeros((n,), dtype=np.uint8)
    if z_b4_all is not None:
        for i_d, r_d in enumerate(records):
            if not isinstance(r_d, Mapping):
                continue
            if float(r_d.get("is_soft_t2") or 0.0) > 0.5:
                continue
            if r_d.get("has_ai") is not None:
                try:
                    if float(r_d.get("has_ai")) <= 0.5:
                        continue
                except Exception:
                    pass
            ya_d = r_d.get("y_ai")
            if ya_d is None:
                continue
            try:
                if float(ya_d) >= 0.5:
                    continue
            except Exception:
                continue
            if has_br is not None and t_ai_br is not None and i_d < len(has_br) and float(has_br[i_d]) > 0.5 and float(t_ai_br[i_d]) >= 0.5:
                continue
            if float(z_ai_all[i_d]) > 0.0 and (float(z_ai_all[i_d]) - float(z_b4_all[i_d])) > 0.75:
                dual_disagree_neg[i_d] = 1
    w_ai_mined = _renorm_class_mass_56_36_8_v500(bw * boost_ai, records)
    w_pr_mined = _renorm_class_mass_56_36_8_v500(bw * boost_pr, records)
    return {
        "ai": w_ai_mined,
        "pr": w_pr_mined,
        "mined_ai_fp": mined_ai_fp,
        "mined_ai_fn": mined_ai_fn,
        "mined_pr_fp": mined_pr_fp,
        "dual_disagree_neg": dual_disagree_neg,
    }, {
        "n_scanned": cursor,
        "n_boosted_ai_fp": len(top_ai_fp),
        "n_boosted_ai_fn": len(top_ai_fn),
        "n_boosted_pr_fp": len(top_pr_fp),
        "n_dual_disagree_neg": int(dual_disagree_neg.sum()),
        "mean_boost_ai": round(float(boost_ai.mean()), 4),
        "mean_boost_pr": round(float(boost_pr.mean()), 4),
        "scan_sec": round(time.perf_counter() - t0, 2),
    }


def _block_soup_group_of_key_v500(k: str) -> Optional[str]:
    """5 strictly disjoint orthogonal Block-Soup groups (`G4_Promo` isolated for `F6_u32_xor===0`!)."""
    if ".lora_" in k:
        return None
    if k.startswith(("b1_text.pr_norm.", "b1_text.pr_fc.", "b1_text.pr_cls3.", "b1_text.pr_span_holo.")):
        return "G4_Promo"
    if k.startswith((
        "b1_text.ai_norm.", "b1_text.ai_fc.", "b1_text.ai_cls3.", "b1_text.ai_raid32.",
        "b1_text.ai_depth_router.", "b1_text.ai_cadence.", "b1_text.ai_span_holo.",
    )):
        return "G3_AI_Heads"
    if k.startswith(("b0_r0.engram.", "b1_text.word_emb_a.", "b1_text.word_proj.", "b1_text.tok_side_")):
        return "G0_Embed_Engram"
    if k.startswith("b1_text.blocks."):
        parts = k.split(".")
        if len(parts) >= 3 and parts[2].isdigit():
            idx = int(parts[2])
            return "G1_LowBlocks" if idx < 6 else "G2_HighBlocks"
    if k.startswith("b1_text.final_norm."):
        return "G2_HighBlocks"
    return None


@torch.no_grad()
def _check_l36_same_basin_v500(
    model: MeguvizOmniV500Model,
    anchor_sd: Mapping[str, torch.Tensor],
    cand_sd: Mapping[str, torch.Tensor],
    anchor_sel: float,
    cand_sel: float,
    t_cal_eval: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    max_barrier: float = 0.015,
) -> Dict[str, Any]:
    """L36 Same-Basin Gate: check midpoint linear interpolation `0.5*anchor + 0.5*cand` on `cal_fit`."""
    mid_sd: Dict[str, torch.Tensor] = {}
    sq_diff = 0.0
    sq_anc = 0.0
    for k, a_v in anchor_sd.items():
        if _block_soup_group_of_key_v500(k) is not None and k in cand_sd and a_v.is_floating_point():
            c_v = cand_sd[k]
            mid_sd[k] = (0.5 * a_v.float() + 0.5 * c_v.float()).to(dtype=a_v.dtype)
            d = (c_v.float() - a_v.float())
            sq_diff += float(d.square().sum().item())
            sq_anc += float(a_v.float().square().sum().item())
        else:
            mid_sd[k] = a_v
    model.load_state_dict({k: v.to(device) for k, v in mid_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    mid_sel = float(_eval_text_fit_metrics(model, t_cal_eval, device)["composite"])
    rel_l2 = math.sqrt(sq_diff / max(sq_anc, 1e-12))
    barrier = min(float(anchor_sel), float(cand_sel)) - mid_sel
    ok = bool(math.isfinite(mid_sel) and barrier <= float(max_barrier))
    return {
        "passed": ok,
        "mid_sel": round(mid_sel, 6),
        "barrier": round(barrier, 6),
        "rel_l2": round(rel_l2, 5),
    }


@torch.no_grad()
def _run_5group_block_soup_v500(
    model: MeguvizOmniV500Model,
    anchor_sd: Mapping[str, torch.Tensor],
    cand_sds: Mapping[str, Mapping[str, torch.Tensor]],
    t_cal_eval: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    fast_smoke: bool = False,
    ties_ref_sd: Optional[Mapping[str, torch.Tensor]] = None,
    allow_solo: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """5-Group Orthogonal Block-Soup + Gated TIES (`G4_Promo` solved FIRST independently for `F6===0`; `[P0-NEON-5]` clean `ties_ref_sd` & `allow_solo`)."""
    cur_sd: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in anchor_sd.items()}
    ties_ref = ties_ref_sd if ties_ref_sd is not None else anchor_sd
    cand_names = [nm for nm in cand_sds.keys()]
    group_keys: Dict[str, List[str]] = {g: [] for g in ("G4_Promo", "G3_AI_Heads", "G2_HighBlocks", "G1_LowBlocks", "G0_Embed_Engram")}
    for k, v in cur_sd.items():
        grp = _block_soup_group_of_key_v500(k)
        if grp is not None and v.is_floating_point():
            group_keys[grp].append(k)

    def _eval_sd(sd_in: Mapping[str, torch.Tensor]) -> Dict[str, float]:
        model.load_state_dict({k: v.to(device) for k, v in sd_in.items()}, strict=True)
        _invalidate_model_caches(model)
        return _eval_text_fit_metrics(model, t_cal_eval, device)

    def _blend_group(
        base_sd: Mapping[str, torch.Tensor],
        grp: str,
        weights: Sequence[Tuple[str, float]],
        *,
        ties: bool = False,
        ties_top_p: float = 0.80,
    ) -> Dict[str, torch.Tensor]:
        out = dict(base_sd)
        keys = group_keys[grp]
        if not keys or not weights:
            return out
        w_sum = sum(float(w) for _, w in weights if float(w) > 0.0)
        if w_sum <= 1e-12:
            return out
        norm_w = [(nm, float(w) / w_sum) for nm, w in weights if float(w) > 0.0]
        trim_q = max(0.0, min(0.95, 1.0 - float(ties_top_p)))
        for k in keys:
            a0 = ties_ref[k].float() if (ties and k in ties_ref) else anchor_sd[k].float()
            if ties and len(norm_w) >= 2:
                # TIES: magnitude trim (`top_p ∈ {0.65, 0.80, 1.00}`) -> elect majority sign -> disjoint mean!
                deltas_t: List[Tuple[torch.Tensor, float]] = []
                for nm, w in norm_w:
                    d_raw = cand_sds[nm][k].float() - a0
                    if trim_q > 1e-6 and d_raw.numel() >= 8:
                        thr_m = torch.quantile(d_raw.abs().reshape(-1), trim_q)
                        d_trim = torch.where(d_raw.abs() >= thr_m, d_raw, torch.zeros_like(d_raw))
                    else:
                        d_trim = d_raw
                    deltas_t.append((d_trim, w))
                sgn_sum = torch.zeros_like(a0)
                for d_t, w in deltas_t:
                    sgn_sum = sgn_sum + w * d_t
                maj_sgn = torch.sign(sgn_sum)
                acc = torch.zeros_like(a0)
                w_acc = torch.zeros_like(a0)
                for d_t, w in deltas_t:
                    agree = ((torch.sign(d_t) * maj_sgn) > 0).float()
                    acc = acc + (w * agree) * d_t
                    w_acc = w_acc + (w * agree)
                blended = a0 + acc / w_acc.clamp_min(1e-6) * (w_acc > 0).float()
            else:
                blended = torch.zeros_like(a0)
                for nm, w in norm_w:
                    blended = blended + w * cand_sds[nm][k].float()
            out[k] = blended.to(dtype=anchor_sd[k].dtype)
        return out

    cur_m = _eval_sd(cur_sd)
    rep: Dict[str, Any] = {
        "candidates": cand_names,
        "init_composite": cur_m["composite"],
        "init_sel_promo": cur_m["sel_promo"],
        "groups": {},
    }
    if len(cand_names) <= 1:
        return cur_sd, rep

    # Strict order: G4_Promo FIRST on `sel_promo` (0 AI tensors touched -> F6===0!), then G3 -> G2 -> G1 -> G0 on `composite`!
    group_specs = (
        ("G4_Promo", "sel_promo"),
        ("G3_AI_Heads", "composite"),
        ("G2_HighBlocks", "composite"),
        ("G1_LowBlocks", "composite"),
        ("G0_Embed_Engram", "composite"),
    )
    m_c = len(cand_names)

    def _tenths_to_weights(tenths: Sequence[int]) -> List[Tuple[str, float]]:
        return [(cand_names[i], float(t) / 10.0) for i, t in enumerate(tenths) if t > 0]

    def _is_valid_simplex(tenths: Sequence[int], grp: str) -> bool:
        if sum(tenths) != 10 or any(t < 0 for t in tenths):
            return False
        if grp == "G4_Promo" or allow_solo:
            return True
        if max(tenths) > 5:
            return False
        if m_c >= 4 and sum(1 for t in tenths if t > 0) < 3:
            return False
        return True

    def _make_uniform_tenths() -> List[int]:
        base = [10 // m_c] * m_c
        for idx_r in range(10 - sum(base)):
            base[idx_r] += 1
        return base

    for grp, metric_key in group_specs:
        best_val = float(cur_m[metric_key])
        best_choice = "anchor"
        best_sd_g = cur_sd
        best_m_g = cur_m
        best_tenths: Optional[List[int]] = None
        seen_t: Set[Tuple[int, ...]] = set()

        def _try_candidate(p_name: str, p_w: Sequence[Tuple[str, float]], *, use_ties: bool = False, ties_top_p: float = 0.80, tenths_opt: Optional[List[int]] = None) -> bool:
            nonlocal best_val, best_choice, best_sd_g, best_m_g, best_tenths
            trial_sd = _blend_group(cur_sd, grp, p_w, ties=use_ties, ties_top_p=ties_top_p)
            tm = _eval_sd(trial_sd)
            tv = float(tm[metric_key])
            safe = (float(tm["composite"]) >= float(cur_m["composite"]) - 1e-4) if grp == "G4_Promo" else (float(tm["promo_ap"]) >= float(cur_m["promo_ap"]) - 0.004)
            if safe and math.isfinite(tv) and tv > best_val + 1e-6:
                best_val = tv
                best_choice = p_name
                best_sd_g = trial_sd
                best_m_g = tm
                if tenths_opt is not None:
                    best_tenths = list(tenths_opt)
                return True
            return False

        # 1. Seed proposals: uniform 0.10-simplex, anchor-tilted seeds, isolated single-cand for G4_Promo, + TIES {0.65, 0.80, 1.00}
        uni_t = _make_uniform_tenths()
        if not fast_smoke:
            if grp == "G4_Promo" or allow_solo:
                for ci, nm in enumerate(cand_names):
                    t_one = [10 if j == ci else 0 for j in range(m_c)]
                    seen_t.add(tuple(t_one))
                    _try_candidate(f"solo_{nm}", _tenths_to_weights(t_one), tenths_opt=t_one)
            if _is_valid_simplex(uni_t, grp):
                seen_t.add(tuple(uni_t))
                _try_candidate("simplex_uniform", _tenths_to_weights(uni_t), tenths_opt=uni_t)
            # Dominant-0.4/0.5 seeds around each candidate while respecting max_w<=0.50 & >=3 active!
            for dom_i in range(m_c):
                rem = 6
                t_seed = [0] * m_c
                t_seed[dom_i] = 4
                others = [j for j in range(m_c) if j != dom_i]
                for oi, oj in enumerate(others):
                    t_seed[oj] = rem // len(others) + (1 if oi < (rem % len(others)) else 0)
                tk = tuple(t_seed)
                if tk not in seen_t and _is_valid_simplex(t_seed, grp):
                    seen_t.add(tk)
                    _try_candidate(f"simplex_seed_{cand_names[dom_i]}", _tenths_to_weights(t_seed), tenths_opt=t_seed)

            # 2. Two-round 0.10-simplex coordinate ascent from best simplex seed (or uniform)
            cur_t = list(best_tenths) if best_tenths is not None else list(uni_t)
            if _is_valid_simplex(cur_t, grp):
                for rd in range(2):
                    improved_rd = False
                    for i_inc in range(m_c):
                        for j_dec in range(m_c):
                            if i_inc == j_dec or cur_t[j_dec] <= 0:
                                continue
                            cand_t = list(cur_t)
                            cand_t[i_inc] += 1
                            cand_t[j_dec] -= 1
                            tk = tuple(cand_t)
                            if tk in seen_t or (not _is_valid_simplex(cand_t, grp)):
                                continue
                            seen_t.add(tk)
                            w_lbl = "_".join(f"{cand_names[k]}:{cand_t[k]}" for k in range(m_c) if cand_t[k] > 0)
                            if _try_candidate(f"simplex_r{rd+1}_{w_lbl}", _tenths_to_weights(cand_t), tenths_opt=cand_t):
                                cur_t = list(cand_t)
                                improved_rd = True
                    if not improved_rd:
                        break

        # 3. Gated TIES sweep across trim levels `{0.65, 0.80, 1.00}` on uniform & best simplex weights!
        ties_base_w = _tenths_to_weights(best_tenths) if (best_tenths is not None and sum(1 for t in best_tenths if t > 0) >= 2) else [(nm, 1.0 / float(m_c)) for nm in cand_names]
        trim_grid = (0.80,) if fast_smoke else (0.65, 0.80, 1.00)
        for tp in trim_grid:
            _try_candidate(f"ties_p{int(round(tp*100))}", ties_base_w, use_ties=True, ties_top_p=tp)

        cur_sd = best_sd_g
        cur_m = best_m_g
        rep["groups"][grp] = {"chosen": best_choice, "metric": metric_key, "val": round(best_val, 6)}

    model.load_state_dict({k: v.to(device) for k, v in cur_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    rep["final_composite"] = cur_m["composite"]
    rep["final_sel_promo"] = cur_m["sel_promo"]
    rep["final_metrics"] = cur_m
    return cur_sd, rep


def _run_r0_distill_stage_v500(
    model: MeguvizOmniV500Model,
    t_train_cyc: _CyclicLoaderV500,
    t_cal_eval: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    work_dir: Path,
    n_steps: int,
    peak_lr: float,
    micro_bs: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    smoke_test: bool,
    plan_name: str = DEFAULT_LARDO_PLAN_V500,
    cal_group_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Freeze `b1_text`, unfuse `[ARB-2]` `RepConv17`, distill `R0StarRepASPV500` (`BCE(z+_LN2)`), fold, fit 5-fold UP-CV `EBA-H` + `[ARB-6]` `r0_routing`."""
    pre_b1_sha = _state_dict_prefix_sha256(model, ("b1_text",), exclude_substrings=(".lora_",))
    # [ARB-2] Unfuse RepConv17 with exact kernel subtraction (0 step-0 jump, live 5-branch grads on tpv3 warm-start!)
    unfuse_fn = getattr(model.b0_r0["r0"], "unfuse_repconv_for_distill_inplace", None)
    n_unfused = int(unfuse_fn()) if callable(unfuse_fn) else 0
    _invalidate_model_caches(model)
    freeze_prefixes(model, ("b1_text", "b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b0_r0.r0",))
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("b0_r0.r0."))
    r0_opt, r0_opt_info = build_decay_aware_optimizer_v500(model, peak_lr=peak_lr, weight_decay=0.01)
    n_st = max(1, int(n_steps))
    w_r0 = max(1, n_st // 12)
    st_r0 = max(0, n_st // 4)
    dc_r0 = max(1, n_st - w_r0 - st_r0)
    wsd_r0 = WsdLrScheduleV500(peak_lr, peak_lr * 0.05, w_r0, st_r0, dc_r0, decay_kind="cosine")
    grad_accum = 1 if smoke_test else max(1, (256 + max(1, micro_bs) - 1) // max(1, micro_bs))

    model.eval()
    model.b0_r0["r0"].train()
    last_loss = 0.0
    t0 = time.perf_counter()
    log_every = max(1, min(60, n_st // 10))
    for s in range(1, n_st + 1):
        _set_optimizer_lr_ratio(r0_opt, wsd_r0.lr_at(s) / max(peak_lr, 1e-12))
        r0_opt.zero_grad(set_to_none=True)
        is_r0_log = (s == 1 or s % log_every == 0 or s == n_st)
        step_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        for _ga in range(grad_accum):
            tb = t_train_cyc.next_batch()
            t_ids_c, t_msk_c, eg_c, ts20_c, sp_c = _trim_text_batch_leff_v500(
                tb["token_ids"], tb["attn_mask"], tb["eg_ids"], tb["tok_side20"], tb.get("span_mask")
            )
            t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
            t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
            eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
            ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
            y_ai_raw = tb["y_ai"].to(device, non_blocking=True)
            has_ai = tb.get("has_ai", (y_ai_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            y_ai_bin = (y_ai_raw.float() > 0.5).float()
            y_pr_raw = tb.get("y_pr", tb.get("y_promo", torch.zeros_like(y_ai_raw))).to(device, non_blocking=True)
            has_pr = tb.get("has_pr", (y_pr_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            y_pr_bin = (y_pr_raw.float() > 0.5).float()
            has_sp = tb.get("has_span", torch.zeros_like(has_ai)).to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            sp_tgt = sp_c.to(device, dtype=torch.float32, non_blocking=True) if isinstance(sp_c, torch.Tensor) else torch.zeros_like(t_msk)
            with torch.no_grad():
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    t_out = model.forward_text(t_ids, t_msk, eg, ts20, return_features=True)
                z_ai_t = t_out["z_ai"].float().detach()
                z_pr_t = t_out["z_pr"].float().detach()
                z_sp_t = t_out["z_span"].float().detach() if "z_span" in t_out else None
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                z_r0_ai, z_r0_pr, r0_sp_ai, r0_sp_pr, p_apd_safe = model.b0_r0["r0"](t_ids, t_msk, eg, return_full=True)  # type: ignore[operator]
                l_kd_ai = F.smooth_l1_loss(z_r0_ai.float(), z_ai_t, beta=0.5)
                l_kd_pr = F.smooth_l1_loss(z_r0_pr.float(), z_pr_t, beta=0.5)
                # `_LN2` Site 5a: keep z_r0 in raw z_ai space while shifting binary BCE by +ln(2)!
                l_bce_ai = (
                    (F.binary_cross_entropy_with_logits(z_r0_ai.float() + _LN2, y_ai_bin, reduction="none") * has_ai).sum()
                    / has_ai.sum().clamp_min(1.0)
                )
                l_bce_pr = (
                    (F.binary_cross_entropy_with_logits(z_r0_pr.float() + _LN2, y_pr_bin, reduction="none") * has_pr).sum()
                    / has_pr.sum().clamp_min(1.0)
                )
                # Token-level span distillation + gold/HAH span BCE
                sp_bce_row = (F.binary_cross_entropy_with_logits(r0_sp_ai.float().clamp(-14.0, 14.0), sp_tgt.clamp(0.0, 1.0), reduction="none") * t_msk).sum(dim=1) / t_msk.sum(dim=1).clamp_min(1.0)
                l_span_r0 = (sp_bce_row * has_sp).sum() / has_sp.sum().clamp_min(1.0)
                if z_sp_t is not None:
                    sp_kd_row = (F.smooth_l1_loss(r0_sp_ai.float(), z_sp_t, beta=0.5, reduction="none") * t_msk).sum(dim=1) / t_msk.sum(dim=1).clamp_min(1.0)
                    l_span_r0 = l_span_r0 + 0.35 * sp_kd_row.mean()
                # Promo token span anchor (keeps r0_span_pr finite & aligned with doc promo logit)
                pr_sp_pool = (r0_sp_pr.float() * t_msk).sum(dim=1) / t_msk.sum(dim=1).clamp_min(1.0)
                l_pr_sp = 0.08 * F.smooth_l1_loss(pr_sp_pool, z_pr_t, beta=0.5)
                # Detached APD safe-skip supervision in aligned z_bin space (`1.0` when confidently neither AI nor Promo)
                y_safe = ((y_ai_bin < 0.5) & (y_pr_bin < 0.5) & ((z_ai_t + _LN2) < -1.0) & ((z_pr_t + _LN2) < -1.0)).float()
                w_safe = (has_ai * has_pr).clamp(0.0, 1.0)
                with torch.amp.autocast(device.type, enabled=False):
                    p_apd_c = p_apd_safe.float().clamp(1e-5, 1.0 - 1e-5)
                    l_apd = (F.binary_cross_entropy(p_apd_c, y_safe.float(), reduction="none") * w_safe.float()).sum() / w_safe.float().sum().clamp_min(1.0)
                loss_r0 = (l_kd_ai + 0.80 * l_kd_pr + 0.25 * l_bce_ai + 0.20 * l_bce_pr + 0.15 * l_span_r0 + l_pr_sp + 0.15 * l_apd) / float(grad_accum)
            (scaler.scale(loss_r0) if scaler else loss_r0).backward()
            if is_r0_log:
                step_loss_acc = step_loss_acc + loss_r0.detach().float()
        _optimizer_step_with_guards(model, r0_opt, scaler=scaler)
        if is_r0_log:
            last_loss = float(step_loss_acc.item())
        if (not smoke_test) and is_r0_log:
            dt = max(1e-3, time.perf_counter() - t0)
            sps = s / dt
            eta_m = (n_st - s) / max(sps, 1e-6) / 60.0
            print(f"[r0-distill] step {s}/{n_st} | loss={last_loss:.4f} | unfused={n_unfused} | lr={wsd_r0.lr_at(s):.2e} | {sps:.2f} st/s | ETA={eta_m:.1f}m", flush=True)

    assert _state_dict_prefix_sha256(model, ("b1_text",), exclude_substrings=(".lora_",)) == pre_b1_sha, "r0-distill mutated frozen b1_text!"

    # Fold DilatedRepConv17V500 via real `fuse_repconv_inplace()` & verify exact L1.1 fold parity (< 5e-5)!
    model.eval()
    zero_engram_row0_and_grads(model)
    r0_m = model.b0_r0["r0"]
    fuse_fn = getattr(r0_m, "fuse_repconv_inplace", getattr(r0_m, "reparameterize_inplace", None))
    r0_fold_diff = 0.0
    chk_b = next(iter(t_cal_eval)) if t_cal_eval else None
    if callable(fuse_fn):
        if chk_b is not None:
            with torch.no_grad(), _tf32_disabled_scope():
                c_ids, c_msk, c_eg, _, _ = _trim_text_batch_leff_v500(chk_b["token_ids"][:2], chk_b["attn_mask"][:2], chk_b["eg_ids"][:2], chk_b["tok_side20"][:2])
                # Verify exact IEEE-FP32 fold parity on CPU (immune to process-level NVIDIA_TF32_OVERRIDE=1 cuDNN rounding!)
                r0_cpu = r0_m.cpu().float()
                c_ids_c = c_ids.cpu().to(dtype=torch.int32)
                c_msk_c = c_msk.cpu().to(dtype=torch.float32)
                c_eg_c = c_eg.cpu().to(dtype=torch.int32)
                pre_o = r0_cpu(c_ids_c, c_msk_c, c_eg_c, return_full=True)  # type: ignore[operator]
                fuse_fn()
                _invalidate_model_caches(model)
                post_o = r0_cpu(c_ids_c, c_msk_c, c_eg_c, return_full=True)  # type: ignore[operator]
                r0_fold_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(pre_o, post_o))
                r0_m.to(device)
                if hasattr(r0_m, "rep1") and hasattr(r0_m, "rep2"):
                    assert bool(r0_m.rep1.fused and r0_m.rep2.fused), "R0StarRepASPV500 RepConv17 failed to fuse!"
                assert r0_fold_diff < 5e-5, f"R0 RepConv17 fold parity failed: {r0_fold_diff}"
        else:
            fuse_fn()
            _invalidate_model_caches(model)
            if hasattr(r0_m, "rep1") and hasattr(r0_m, "rep2"):
                assert bool(r0_m.rep1.fused and r0_m.rep2.fused), "R0StarRepASPV500 RepConv17 failed to fuse!"

    # Apply true Block-0 `W8` MGVZ roundtrip BEFORE calibrating EBA-H & L6 Zero-FN so thresholds match shipped W8 R0!
    r0_pre_pack_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    r0_plan_ov = _unwrap_plan_codec_overrides(model, plan_name=plan_name)
    apply_plan_quant_modes_inplace(model, r0_plan_ov)
    r0_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, r0_pre_pack_sd, r0_plan_ov, scope_blocks={0})
    model.load_state_dict({k: v.to(device) for k, v in r0_rt_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    del r0_rt_sd

    # Collect cal_fit predictions from BOTH R0 and frozen Deep b1_text for 5-fold CV EBA-H fitting & [ARB-6] Zero-FN
    r0_ai_l: List[np.ndarray] = []
    r0_pr_l: List[np.ndarray] = []
    dp_ai_l: List[np.ndarray] = []
    dp_pr_l: List[np.ndarray] = []
    y_ai_l: List[np.ndarray] = []
    ha_l: List[np.ndarray] = []
    y_pr_l: List[np.ndarray] = []
    hp_l: List[np.ndarray] = []
    with torch.no_grad():
        for b in t_cal_eval:
            t_ids_c, t_msk_c, eg_c, ts20_c, _ = _trim_text_batch_leff_v500(
                b["token_ids"], b["attn_mask"], b["eg_ids"], b["tok_side20"]
            )
            t_ids = t_ids_c.to(device, dtype=torch.int32)
            t_msk = t_msk_c.to(device, dtype=torch.float32)
            eg = eg_c.to(device, dtype=torch.int32)
            ts20 = ts20_c.to(device, dtype=torch.float32)
            dp_out = model.forward_text(t_ids, t_msk, eg, ts20)
            r0_ai_l.append(dp_out["z_r0"].float().cpu().numpy().reshape(-1))
            r0_pr_l.append(dp_out["z_r0_pr"].float().cpu().numpy().reshape(-1))
            dp_ai_l.append(dp_out["z_ai"].float().cpu().numpy().reshape(-1))
            dp_pr_l.append(dp_out["z_pr"].float().cpu().numpy().reshape(-1))
            yr = b["y_ai"].cpu().numpy().reshape(-1)
            ha = b.get("has_ai", (b["y_ai"] >= 0).float()).cpu().numpy().reshape(-1)
            ypr = b.get("y_pr", b.get("y_promo", torch.zeros_like(b["y_ai"]))).cpu().numpy().reshape(-1)
            hp = b.get("has_pr", (b.get("y_pr", b["y_ai"]) >= 0).float()).cpu().numpy().reshape(-1)
            y_ai_l.append((yr > 0.5).astype(np.float64))
            ha_l.append((ha > 0.5).astype(np.float64))
            y_pr_l.append((ypr > 0.5).astype(np.float64))
            hp_l.append((hp > 0.5).astype(np.float64))
    z_ai_c = np.concatenate(r0_ai_l) if r0_ai_l else np.zeros((0,), dtype=np.float64)
    z_pr_c = np.concatenate(r0_pr_l) if r0_pr_l else np.zeros((0,), dtype=np.float64)
    d_ai_c = np.concatenate(dp_ai_l) if dp_ai_l else np.zeros((0,), dtype=np.float64)
    d_pr_c = np.concatenate(dp_pr_l) if dp_pr_l else np.zeros((0,), dtype=np.float64)
    y_ai_c = np.concatenate(y_ai_l) if y_ai_l else np.zeros((0,), dtype=np.float64)
    ha_c = np.concatenate(ha_l) if ha_l else np.zeros((0,), dtype=np.float64)
    y_pr_c = np.concatenate(y_pr_l) if y_pr_l else np.zeros((0,), dtype=np.float64)
    hp_c = np.concatenate(hp_l) if hp_l else np.zeros((0,), dtype=np.float64)
    g_all = (
        np.asarray(cal_group_ids, dtype=np.int64)[: z_ai_c.size]
        if (cal_group_ids is not None and len(cal_group_ids) >= z_ai_c.size)
        else np.arange(z_ai_c.size, dtype=np.int64)
    )

    # Fit EBAHFusionV500 (`eba_ai` & `eba_pr`) via 5-fold UP-disjoint CV with fold-only `b_prior`, `+ _LN2`, & `theta ∈ [0.90, 1.12]`!
    def _eba_params_dict(eba_mod: nn.Module) -> Dict[str, float]:
        return {
            "r_raw": round(float(eba_mod.r_raw.detach().item()), 6),
            "theta": round(float(eba_mod.theta.detach().item()), 6),
            "bias": round(float(eba_mod.bias.detach().item()), 6),
            "m_pos": round(float(eba_mod.m_pos.detach().item()), 6),
            "m_neg": round(float(eba_mod.m_neg.detach().item()), 6),
        }

    def _fit_eba_split(eba_mod: nn.Module, r0_t: torch.Tensor, dp_t: torch.Tensor, y_t: torch.Tensor) -> None:
        with torch.no_grad():
            eba_mod.r_raw.fill_(-1.2)
            eba_mod.theta.fill_(1.0)
            eba_mod.bias.fill_(0.0)
            eba_mod.m_pos.fill_(1.2)
            eba_mod.m_neg.fill_(1.2)
        for p in eba_mod.parameters():
            p.requires_grad_(True)
        b_prior = nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        eba_opt = torch.optim.Adam(list(eba_mod.parameters()) + [b_prior], lr=0.04)
        pos_m_t = y_t > 0.5
        neg_m_t = ~pos_m_t
        k_hn = max(4, min(64, int(neg_m_t.sum().item()) // 20)) if bool(neg_m_t.any()) else 0
        for _ in range(120):
            eba_opt.zero_grad(set_to_none=True)
            zf = eba_mod(r0_t, dp_t)
            # `_LN2` Site 5b: align binary BCE with `+ _LN2` + fold-only `b_prior` (discarded at deploy!)
            l_bce = F.binary_cross_entropy_with_logits(zf + _LN2 + b_prior, y_t)
            if bool(pos_m_t.any()) and k_hn > 0:
                z_pos_s = zf[pos_m_t]
                if int(z_pos_s.numel()) > 256:
                    z_pos_s = z_pos_s[torch.linspace(0, int(z_pos_s.numel()) - 1, 256, device=device).long()]
                z_neg_top = torch.topk(zf[neg_m_t], k=min(k_hn, int(neg_m_t.sum().item()))).values
                l_rank = F.softplus(1.5 - (z_pos_s[:, None] - z_neg_top[None, :])).mean()
            else:
                l_rank = zf.new_tensor(0.0)
            w_r0 = 0.22 * torch.sigmoid(eba_mod.r_raw)
            l_reg = 0.08 * ((eba_mod.theta - 1.0).square() + w_r0.square())
            l_e = l_bce + 0.25 * l_rank + l_reg
            l_e.backward()
            eba_opt.step()
            with torch.no_grad():
                eba_mod.theta.data.clamp_(0.90, 1.12)
        for p in eba_mod.parameters():
            p.requires_grad_(False)

    def _fit_eba_head(eba_mod: nn.Module, r0_arr: np.ndarray, dp_arr: np.ndarray, y_arr: np.ndarray, h_arr: np.ndarray) -> Dict[str, Any]:
        m_ok = h_arr > 0.5
        if (not smoke_test) and int(m_ok.sum()) >= 64 and int((y_arr[m_ok] > 0.5).sum()) >= 10:
            r0_ok = r0_arr[m_ok]
            dp_ok = dp_arr[m_ok]
            y_ok = y_arr[m_ok]
            g_ok = g_all[m_ok] if g_all.size == h_arr.size else np.arange(r0_ok.size, dtype=np.int64)
            base_ap = _average_precision_np(y_ok, dp_ok)
            base_r1 = _r_at_fpr_np_v500(y_ok, dp_ok, 0.01)
            base_r05 = _r_at_fpr_np_v500(y_ok, dp_ok, 0.005)
            f_ids, k_f = _make_group_folds_np(int(r0_ok.size), g_ok, k_max=5)
            oof_zf = dp_ok.copy()
            for fi in range(k_f):
                tr_m = (f_ids != fi) if k_f > 1 else np.ones_like(y_ok, dtype=bool)
                va_m = (f_ids == fi) if k_f > 1 else np.ones_like(y_ok, dtype=bool)
                if int((y_ok[tr_m] > 0.5).sum()) < 5 or int(va_m.sum()) == 0:
                    continue
                _fit_eba_split(
                    eba_mod,
                    torch.from_numpy(r0_ok[tr_m]).to(device, dtype=torch.float32),
                    torch.from_numpy(dp_ok[tr_m]).to(device, dtype=torch.float32),
                    torch.from_numpy(y_ok[tr_m]).to(device, dtype=torch.float32),
                )
                with torch.no_grad():
                    oof_zf[va_m] = eba_mod(
                        torch.from_numpy(r0_ok[va_m]).to(device, dtype=torch.float32),
                        torch.from_numpy(dp_ok[va_m]).to(device, dtype=torch.float32),
                    ).float().cpu().numpy().astype(np.float64)
            oof_ap = _average_precision_np(y_ok, oof_zf)
            oof_r1 = _r_at_fpr_np_v500(y_ok, oof_zf, 0.01)
            oof_r05 = _r_at_fpr_np_v500(y_ok, oof_zf, 0.005)
            if (oof_r1 >= base_r1 + 5e-4) and (oof_r05 >= base_r05 - 1e-4) and (oof_ap >= base_ap + 1e-4):
                _fit_eba_split(
                    eba_mod,
                    torch.from_numpy(r0_ok).to(device, dtype=torch.float32),
                    torch.from_numpy(dp_ok).to(device, dtype=torch.float32),
                    torch.from_numpy(y_ok).to(device, dtype=torch.float32),
                )
                return {
                    "active": True,
                    "cv_folds": int(k_f),
                    "base_ap": round(base_ap, 6),
                    "oof_ap": round(oof_ap, 6),
                    "base_r1": round(base_r1, 6),
                    "oof_r1": round(oof_r1, 6),
                    "base_r05": round(base_r05, 6),
                    "oof_r05": round(oof_r05, 6),
                    "params": _eba_params_dict(eba_mod),
                }
        # Identity fallback: r_raw=-30 => w_r0 ~ 0, theta=1, bias=0 => exact identity!
        with torch.no_grad():
            eba_mod.r_raw.fill_(-30.0)
            eba_mod.theta.fill_(1.0)
            eba_mod.bias.fill_(0.0)
            eba_mod.m_pos.fill_(1.2)
            eba_mod.m_neg.fill_(1.2)
        return {"active": False, "identity_fallback": True, "params": _eba_params_dict(eba_mod)}

    eba_ai_rep = _fit_eba_head(model.b0_r0["eba_ai"], z_ai_c, d_ai_c, y_ai_c, ha_c) if "eba_ai" in model.b0_r0 else {"active": False}
    eba_pr_rep = _fit_eba_head(model.b0_r0["eba_pr"], z_pr_c, d_pr_c, y_pr_c, hp_c) if "eba_pr" in model.b0_r0 else {"active": False}

    # Restore pre-pack FP32 `b0_r0.r0` weights (avoid double-quant at m3b) while preserving fitted FP32 `eba_ai`/`eba_pr`!
    eba_fitted_sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith(("b0_r0.eba_ai.", "b0_r0.eba_pr."))
    }
    restored_r0_sd = dict(r0_pre_pack_sd)
    restored_r0_sd.update(eba_fitted_sd)
    model.load_state_dict({k: v.to(device) for k, v in restored_r0_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    del r0_pre_pack_sd, restored_r0_sd

    # [ARB-6] Hardened L6 Zero-FN dual-task thresholds: protect BOTH GT positives AND high-deep-score rows + wide bottom-10% IQR margin!
    ai_prot_m = (ha_c > 0.5) & ((y_ai_c > 0.5) | (d_ai_c > 0.5))
    pr_prot_m = (hp_c > 0.5) & ((y_pr_c > 0.5) | (d_pr_c > -0.5))
    ai_pos = z_ai_c[(ha_c > 0.5) & (y_ai_c > 0.5)]
    pr_pos = z_pr_c[(hp_c > 0.5) & (y_pr_c > 0.5)]
    ai_prot = z_ai_c[ai_prot_m]
    pr_prot = z_pr_c[pr_prot_m]

    def _arb6_lower_thr(prot_arr: np.ndarray) -> float:
        if prot_arr.size < 10:
            return -1e4
        s_arr = np.sort(prot_arr)
        bot10 = s_arr[: max(2, int(s_arr.size // 10))]
        iqr_b10 = float(np.percentile(bot10, 75) - np.percentile(bot10, 25))
        margin = max(0.65, 1.0 * iqr_b10)
        return math.floor((float(s_arr[0]) - margin) * 1e5) / 1e5

    thr_ai = _arb6_lower_thr(ai_prot)
    thr_pr = _arb6_lower_thr(pr_prot)
    bypass = (z_ai_c <= thr_ai) & (z_pr_c <= thr_pr) if z_ai_c.size > 0 else np.zeros((0,), dtype=bool)
    ai_rec = float(1.0 - np.mean(bypass[(ha_c > 0.5) & (y_ai_c > 0.5)])) if ai_pos.size > 0 else 0.0
    pr_rec = float(1.0 - np.mean(bypass[(hp_c > 0.5) & (y_pr_c > 0.5)])) if pr_pos.size > 0 else 0.0
    deep_pos_m = ((ha_c > 0.5) & (d_ai_c > 0.5)) | ((hp_c > 0.5) & (d_pr_c > -0.5))
    deep_pos_rec = float(1.0 - np.mean(bypass[deep_pos_m])) if bool(deep_pos_m.any()) else 1.0
    skip_rate = float(np.mean(bypass)) if bypass.size > 0 else 0.0
    certified = bool(
        (not smoke_test)
        and ai_pos.size >= 50
        and pr_pos.size >= 20
        and ai_rec >= 1.0 - 1e-9
        and pr_rec >= 1.0 - 1e-9
        and deep_pos_rec >= 1.0 - 1e-9
        and skip_rate >= 0.05
    )

    r0_routing = {
        "active": certified,
        "certified_cal_fit": certified,
        "thr_ai": float(thr_ai),
        "thr_pr": float(thr_pr),
        "r0_thr_ai": float(thr_ai),
        "r0_thr_pr": float(thr_pr),
        "ai_recall_cal_fit": round(ai_rec, 6),
        "pr_recall_cal_fit": round(pr_rec, 6),
        "deep_pos_recall_cal_fit": round(deep_pos_rec, 6),
        "skip_rate_cal_fit": round(skip_rate, 6),
        "r0_unfused_modules": int(n_unfused),
        "r0_fold_diff": round(r0_fold_diff, 8),
        "eba_ai": eba_ai_rep,
        "eba_pr": eba_pr_rep,
        "eba_ai_params": eba_ai_rep.get("params"),
        "eba_pr_params": eba_pr_rep.get("params"),
        "distill_steps": int(n_st),
        "distill_loss": round(last_loss, 6),
        "opt": r0_opt_info,
    }
    _write_json_atomic(work_dir / "r0_routing.json", r0_routing)
    return r0_routing


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    t_start = time.perf_counter()
    _seed_everything(args.seed)
    device = torch.device("cpu" if args.smoke_test or not torch.cuda.is_available() else "cuda:0")
    cfg = V500OmniConfig.smoke_d64() if args.smoke_test else V500OmniConfig.opt2_full()
    eff_plan = str(getattr(args, "lardo_plan", DEFAULT_LARDO_PLAN_V500) or DEFAULT_LARDO_PLAN_V500).strip()
    cfg.lardo_plan_name = eff_plan

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    canary = run_sm120_bias316_bf16_canary(device, strict=not args.smoke_test)
    raw_stages_arg = str(getattr(args, "stages", "") or "").strip()
    if raw_stages_arg:
        stages_to_run = [s.strip() for s in raw_stages_arg.split(",") if s.strip()]
        for st_i in stages_to_run:
            if st_i not in STAGE_CHOICES_V500:
                raise ValueError(f"Unknown stage in --stages: {st_i!r} (valid: {STAGE_CHOICES_V500})")
        if "all" in stages_to_run:
            stages_to_run = list(STAGE_ORDER_V500)
    elif args.stage == "all":
        stages_to_run = list(STAGE_ORDER_V500)
    else:
        stages_to_run = [args.stage]
        if args.stage == "m1-text" and bool(getattr(args, "auto_r0_distill", False)):
            stages_to_run.append("r0-distill")

    # Scope intra-stage checkpointer per stage so RESUME=1 NEVER loads stale stage0 weights into downstream stages!
    ckpt_mgr = AsyncTwoSlotCheckpointerV500(work_dir / "ckpts" / str(stages_to_run[0]))

    hw = query_hw_config(
        device, stages_to_run[0], cfg,
        allow_fp8_plateau=bool(args.allow_fp8_plateau),
    )
    micro_bs = int(args.batch_size) if int(args.batch_size) > 0 else int(hw["micro_bs"])
    if args.smoke_test:
        micro_bs = 2
    min_save_step = 1 if args.smoke_test else max(200, int(args.min_save_step))

    receipt: Dict[str, Any] = {
        "version": V500_VERSION_TAG,
        "lardo_plan_name": eff_plan,
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "hw_micro_bs": int(hw["micro_bs"]),
        "used_batch_size": micro_bs,
        "min_save_step": min_save_step,
        "sm120_canary": canary,
        "stages_requested": list(stages_to_run),
        "stages": {},
    }

    model = MeguvizOmniV500Model(cfg).to(device)
    handoff_latest = work_dir / "handoff_latest.pt"
    handoff_meta_p = work_dir / "handoff_meta.json"
    e_old_zca_path = work_dir / "e_old_zca_basis.pt"
    e_old_zca_basis: Optional[torch.Tensor] = None
    init_ckpt_loaded = False
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        sd, init_meta = _load_init_ckpt_sd_v500(Path(args.init_ckpt))
        _attach_lora_if_present_in_sd(model, sd)
        incompat = model.load_state_dict(sd, strict=False)
        _invalidate_model_caches(model)
        init_ckpt_loaded = True
        # Expected Peak v5.0.0 schema diff keys: old r0, old ai_holo/pr_holo, old b5_sys2.delta_head.bias
        unexpected_l = list(incompat.unexpected_keys)
        missing_l = list(incompat.missing_keys)
        if "b5_sys2.delta_head.bias" in unexpected_l:
            with torch.no_grad():
                model.b5_sys2.delta_head.weight.zero_()
            receipt["zeroed_sys2_delta_on_warm_start"] = True
        # CRITICAL [P0-4]: Snapshot whitened CJK basis BEFORE m1-text mutates word_emb_a!
        e_old_zca_basis = model.snapshot_whitened_cjk_basis()
        if not args.smoke_test:
            tmp_ez = e_old_zca_path.with_suffix(f".{os.getpid()}.tmp")
            torch.save(e_old_zca_basis, str(tmp_ez))
            os.replace(str(tmp_ez), str(e_old_zca_path))
        # [ARB-3] Auto-zero tok_side_fc1[:, 8:20] ONLY on legacy Peak checkpoints (`b1_text.ai_holo.*` unexpected) or explicit flag!
        is_legacy_peak_ckpt = any(k.startswith("b1_text.ai_holo.") for k in unexpected_l)
        if ("m1-text" in stages_to_run) and (is_legacy_peak_ckpt or bool(getattr(args, "reset_tok_side_8_19", False))):
            with torch.no_grad():
                if int(model.b1_text.tok_side_fc1.weight.shape[1]) >= 20:
                    model.b1_text.tok_side_fc1.weight[:, 8:20].zero_()
            receipt["preserved_tok_side_0_7"] = True
            receipt["zeroed_reassigned_8_19"] = True
        receipt["init_ckpt"] = str(args.init_ckpt)
        receipt["init_ckpt_compat"] = {
            "format": init_meta.get("format", ""),
            "n_missing": len(missing_l),
            "n_unexpected": len(unexpected_l),
            "unexpected_keys": unexpected_l[:32],
        }
        print(
            f"[init-ckpt] loaded {args.init_ckpt} | missing={len(missing_l)} unexpected={len(unexpected_l)} "
            f"| preserved_tok_side_0_7={receipt.get('preserved_tok_side_0_7', False)} "
            f"| zeroed_reassigned_8_19={receipt.get('zeroed_reassigned_8_19', False)} "
            f"| e_old_zca={tuple(e_old_zca_basis.shape)}",
            flush=True,
        )
    elif (not args.smoke_test) and (stages_to_run[0] != "stage0-pretrain"):
        order = list(STAGE_ORDER_V500)
        cur_idx = order.index(stages_to_run[0]) if stages_to_run[0] in order else -1
        chosen_handoff: Optional[Path] = None
        if cur_idx > 0:
            for pi in range(cur_idx - 1, -1, -1):
                cand_h = work_dir / f"handoff_{order[pi]}.pt"
                if cand_h.is_file():
                    chosen_handoff = cand_h
                    break
        if chosen_handoff is None and handoff_latest.is_file():
            chosen_handoff = handoff_latest
        if chosen_handoff is not None and chosen_handoff.is_file():
            ck = torch.load(str(chosen_handoff), map_location="cpu", weights_only=True)
            sd = ck.get("state_dict", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
            _attach_lora_if_present_in_sd(model, sd)
            model.load_state_dict(sd, strict=True)
            _invalidate_model_caches(model)
            receipt["auto_loaded_handoff"] = str(chosen_handoff)
            if isinstance(ck, Mapping) and isinstance(ck.get("lardo_plan_name"), str) and ck["lardo_plan_name"]:
                if eff_plan == DEFAULT_LARDO_PLAN_V500:
                    eff_plan = str(ck["lardo_plan_name"])
                    cfg.lardo_plan_name = eff_plan
                    receipt["lardo_plan_name"] = eff_plan
            if e_old_zca_path.is_file():
                e_old_zca_basis = torch.load(str(e_old_zca_path), map_location="cpu", weights_only=True)
        else:
            prev_hint = (work_dir / f"handoff_{order[cur_idx - 1]}.pt") if cur_idx > 0 else handoff_latest
            raise FileNotFoundError(
                f"Single-stage --stage {stages_to_run[0]} requires --init-ckpt or existing "
                f"{prev_hint}; refusing silent random-weight execution (even under --resume)."
            )

    # Immutable ZCA anchor override (`--zca-ref-ckpt`, pinned to tpv3 ZIP/pt so multi-wave m1 NEVER drifts `E_old`!)
    zca_ref_p = getattr(args, "zca_ref_ckpt", None)
    if (not args.smoke_test) and zca_ref_p and Path(zca_ref_p).is_file():
        ref_sd_z, _ = _load_init_ckpt_sd_v500(Path(zca_ref_p))
        ref_m_z = MeguvizOmniV500Model(cfg)
        _attach_lora_if_present_in_sd(ref_m_z, ref_sd_z)
        ref_m_z.load_state_dict(ref_sd_z, strict=False)
        e_old_zca_basis = ref_m_z.snapshot_whitened_cjk_basis()
        if any(s in stages_to_run for s in ("stage0-pretrain", "m1-text")):
            # [P0-NEON-1 / P0-OMNI-B8-2] Guarantee tpv3 trained b2..b5 donor weights (excl. .lora_) on both stage0 & m1-text!
            ref_b4_folded = any(bool(getattr(m_b, "fused", False)) for m_b in ref_m_z.b4_vis.modules())
            if ref_b4_folded:
                model.b4_vis.reparameterize_inplace()
            cur_m_sd = model.state_dict()
            ref_m_sd = ref_m_z.state_dict()
            n_graft_b25 = 0
            n_nonfin_b25 = 0
            for k_z, v_z in ref_m_sd.items():
                if (
                    k_z.startswith(("b2_aud.", "b3_omni_tmp.", "b4_vis.", "b5_sys2."))
                    and (".lora_" not in k_z)
                    and (k_z in ref_sd_z)
                    and (k_z in cur_m_sd)
                    and (v_z.shape == cur_m_sd[k_z].shape)
                ):
                    if v_z.is_floating_point() and (not bool(torch.isfinite(v_z).all().item())):
                        n_nonfin_b25 += 1
                    cur_m_sd[k_z] = v_z.to(device=cur_m_sd[k_z].device, dtype=cur_m_sd[k_z].dtype).clone()
                    n_graft_b25 += 1
            assert n_nonfin_b25 == 0, f"[P0-NEON-1] Non-finite b2..b5 donor tensor in {zca_ref_p}!"
            model.load_state_dict(cur_m_sd, strict=True)
            _invalidate_model_caches(model)
            print(
                f"[zca-ref-ckpt] [P0-NEON-1] grafted {n_graft_b25} b2..b5 donor tensors from {zca_ref_p} "
                f"(b4_vis_folded={ref_b4_folded}, nonfin=0)",
                flush=True,
            )
        del ref_m_z, ref_sd_z
        tmp_ez = e_old_zca_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(e_old_zca_basis, str(tmp_ez))
        os.replace(str(tmp_ez), str(e_old_zca_path))
        receipt["zca_ref_ckpt"] = str(zca_ref_p)
        print(f"[zca-ref-ckpt] pinned immutable E_old_zca_basis from {zca_ref_p} shape={tuple(e_old_zca_basis.shape)}", flush=True)

    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and bool(hw.get("requires_grad_scaler", False))) else None
    amp_dtype = torch.float16 if bool(hw.get("requires_grad_scaler", False)) else torch.bfloat16
    use_amp = bool(device.type == "cuda" and hw.get("precision") in ("bf16", "fp16"))

    data_b = _build_real_or_smoke_bundle(args, cfg, micro_bs, stages_to_run=stages_to_run)
    t_train_cyc: _CyclicLoaderV500 = data_b["t_train_cyc"]
    t_cal_eval = data_b["t_cal_eval"]
    t_meta_eval = data_b["t_meta_eval"]
    t_cf_cyc: Optional[_CyclicLoaderV500] = data_b["t_cf_cyc"]
    o_train_cyc: _CyclicLoaderV500 = data_b["o_train_cyc"]
    o_train_loader = data_b["o_train_loader"]
    o_cal_eval = data_b["o_cal_eval"]
    cal_text_recs: List[Dict[str, Any]] = data_b["cal_text_recs"]
    meta_text_recs: List[Dict[str, Any]] = data_b["meta_text_recs"]
    cal_omni_recs: List[Dict[str, Any]] = data_b["cal_omni_recs"]
    backfill_map: Dict[str, Dict[str, Any]] = data_b["backfill_map"]
    text_train_vids_set: Set[str] = data_b["text_train_vids_set"]
    sample_texts: List[str] = data_b["sample_texts"]
    tok_obj = data_b["tok"]
    clm_obj = data_b["charlm"]
    text_max_len: int = int(data_b["text_max_len"])
    receipt["data_counts"] = {
        "n_train_text": int(data_b["n_train_text"]),
        "n_cal_text": int(data_b["n_cal_text"]),
        "n_meta_text": int(data_b.get("n_meta_text", 0)),
        "n_train_omni": int(data_b["n_train_omni"]),
        "n_cal_omni": int(data_b["n_cal_omni"]),
        "quarantine": data_b.get("quarantine_stats", {}),
    }
    mel_ext = GpuLogMelSpecAugExtractorV500(n_mels=cfg.n_mels).to(device)
    teacher_reader = TeacherCacheReaderV500(
        cache_dir=Path(args.teacher_cache_dir) if args.teacher_cache_dir else None,
        mock=bool(args.smoke_test or args.mock_teachers),
        max_han_id=cfg.cjk_vocab_end,
        cfg=cfg,
    )
    gen = torch.Generator(device=device).manual_seed(args.seed)

    spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
    block234_sha = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
    e1_rng = random.Random(args.seed + 101)
    eval_every = max(1, int(args.eval_every)) if not args.smoke_test else 1

    if args.resume:
        restored = ckpt_mgr.load_latest(model)
        if restored is not None:
            receipt["resumed_from_step"] = int(restored.get("step", 0))
            spine_sha = str(restored.get("spine_sha256", spine_sha))

    n_steps = 2 if args.smoke_test else max(0, int(args.steps))
    n_qat = 1 if args.smoke_test else max(1, int(args.qat_steps))

    # Pre-allocated snapshot pool (reused across same-basin Soup forks, zero alloc)
    snap_pool = PreallocatedSnapshotPoolV500(model, max_slots=3)

    for st_name in stages_to_run:
        if st_name == "stage0-pretrain":
            is_fresh_s0 = bool(getattr(args, "fresh_text_basin", False))
            if is_fresh_s0 and (not args.smoke_test):
                if not (args.mmbert_dir and Path(args.mmbert_dir).is_dir()):
                    raise FileNotFoundError(
                        f"--fresh-text-basin stage0-pretrain requires valid --mmbert-dir, got: {args.mmbert_dir!r}"
                    )
                if not (args.vocab_path and Path(args.vocab_path).is_file()):
                    raise FileNotFoundError(
                        f"--fresh-text-basin stage0-pretrain requires valid --vocab-path, got: {args.vocab_path!r}"
                    )
            mmbert_info: Optional[Dict[str, Any]] = None
            if args.mmbert_dir and Path(args.mmbert_dir).is_dir():
                mmbert_info = model.init_from_mmbert_small(
                    args.mmbert_dir,
                    vocab_path=args.vocab_path,
                    reinit_text_adapters=is_fresh_s0,
                )
                _invalidate_model_caches(model)
                if not args.smoke_test:
                    print(f"[stage0:mmbert_init] {mmbert_info}", flush=True)
            e1_rate = _e1_non_identity_rate(sample_texts, lambda s: _apply_e1_text_aug_v500(s, e1_rng))
            assert e1_rate >= 0.85, f"Q7 E1 non-identity rate {e1_rate:.3f} < 0.85"
            # Freeze b0_r0.r0 & all AV/Sys2 modules; train b0_r0.engram + b1_text (never .lora_!)
            freeze_prefixes(model, ("b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b0_r0.engram", "b1_text"))
            for _n0, _p0 in model.named_parameters():
                if _n0.startswith("b0_r0.r0.") or ".lora_" in _n0:
                    _p0.requires_grad_(False)
            # Standalone local WWM-MLM + 8T emb128 geometry projection heads (NEVER attached to model -> 0 shipped bytes!)
            mlm_proj = nn.Linear(cfg.dim, cfg.emb_dim, bias=False).to(device)
            s0_emb_proj = nn.Sequential(nn.Linear(cfg.dim, 256), nn.GELU(), nn.Linear(256, 128)).to(device)
            if hasattr(model, "b1_text"):
                model.b1_text.engram_drop_p = float(getattr(args, "engram_drop", 0.20))
            s0_wd_ov = [("b0_r0.engram.emb_", 0.05), ("b1_text.word_emb_a", 0.0), ("b1_text.word_proj", 0.0)]
            opt, opt_info = build_decay_aware_optimizer_v500(
                model, peak_lr=args.lr, weight_decay=0.01,
                lr_multipliers=[("b0_r0.engram", 0.30)],
                wd_overrides=s0_wd_ov,
            )
            opt.add_param_group({
                "params": list(mlm_proj.parameters()) + list(s0_emb_proj.parameters()),
                "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0,
            })
            wsd = WsdLrScheduleV500(args.lr, args.lr * 0.05, max(1, n_steps // 10), max(1, (n_steps * 6) // 10), max(1, (n_steps * 3) // 10))
            s0_diag_init: Dict[str, float] = {}
            s0_diag_end: Dict[str, float] = {}
            if not args.smoke_test:
                _db0 = next(iter(t_cal_eval)) if t_cal_eval is not None else t_train_cyc.next_batch()
                _t0, _m0, _e0, _s0, _ = _trim_text_batch_leff_v500(_db0["token_ids"][:16], _db0["attn_mask"][:16], _db0["eg_ids"][:16], _db0["tok_side20"][:16])
                s0_diag_init = model.b1_text.measure_collapse_diag(
                    _t0.to(device, dtype=torch.int32), _m0.to(device, dtype=torch.float32),
                    _e0.to(device, dtype=torch.int32), _s0.to(device, dtype=torch.float32),
                )
                print(f"[stage0:collapse_diag@0] {s0_diag_init}", flush=True)
            model.train()
            mlm_proj.train()
            s0_emb_proj.train()
            last_mlm = 0.0
            t_st0 = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                _set_optimizer_lr_ratio(opt, wsd.lr_at(s) / max(args.lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                tb = t_train_cyc.next_batch()
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = _compute_wwm_mlm_loss_v500(model, mlm_proj, tb, device, emb_proj=s0_emb_proj, emb_kd_w=0.45)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                last_mlm = float(loss.detach().item())
                if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_st0)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[stage0-pretrain] step {s}/{n_steps} | mlm={last_mlm:.4f} | lr={wsd.lr_at(s):.2e} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
            if not args.smoke_test:
                s0_diag_end = model.b1_text.measure_collapse_diag(
                    _t0.to(device, dtype=torch.int32), _m0.to(device, dtype=torch.float32),
                    _e0.to(device, dtype=torch.int32), _s0.to(device, dtype=torch.float32),
                )
                print(f"[stage0:collapse_diag@end] {s0_diag_end}", flush=True)
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            ckpt_mgr.save_async(model, opt, {"step": n_steps, "branch_id": "plateau", "spine_sha256": spine_sha, "min_save_step": min_save_step}, sync=args.smoke_test)
            receipt["stages"][st_name] = {
                "e1_non_id_rate": round(e1_rate, 4),
                "mmbert_init": mmbert_info,
                "collapse_diag_init": s0_diag_init,
                "collapse_diag_end": s0_diag_end,
                "opt": opt_info,
                "wwm_mlm_loss": round(last_mlm, 6),
            }

        elif st_name == "m1-text":
            # Sweep fallback JSONL super-teacher temp T ∈ {1.0, 1.25, 1.5, 2.0} strictly on quarantined `t_ft`
            st_temp, st_temp_info = _calibrate_st_temp_v500(t_cal_eval, candidates=(1.0, 1.25, 1.5, 2.0))
            is_fresh_basin = bool(getattr(args, "fresh_text_basin", False))
            is_track_b = bool((not args.smoke_test) and init_ckpt_loaded and (not is_fresh_basin))
            track_a_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
            track_a_rt_m: Optional[Dict[str, float]] = None
            m1_plan_ov = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
            apply_plan_quant_modes_inplace(model, m1_plan_ov)
            if is_track_b:
                track_a_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ta_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, track_a_sd_cpu, m1_plan_ov, scope_blocks={0, 1})
                model.load_state_dict({k: v.to(device) for k, v in ta_rt_sd.items()}, strict=True)
                _invalidate_model_caches(model)
                track_a_rt_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                model.load_state_dict({k: v.to(device) for k, v in track_a_sd_cpu.items()}, strict=True)
                _invalidate_model_caches(model)
                snap_pool.save_into(2, model, tag="track_a", step=0, score=float(track_a_rt_m["composite"]))
                del ta_rt_sd
                print(f"[m1-text] Track-B warm-start | plan={eff_plan} | st_temp={st_temp:.2f} | Track-A RT metrics={track_a_rt_m}", flush=True)
            elif is_fresh_basin and (not args.smoke_test):
                print(f"[m1-text] Plan-B.4 FRESH-TEXT-BASIN active (L2-SP=0.0, mmBERT-SVD + _pf_ln + SubLN=0.35 + Engram wd=0.05/drop=0.25) | plan={eff_plan} | st_temp={st_temp:.2f}", flush=True)

            # Plan-B.8.5 ([P0-NEON-B85-1]): Dual-Basin KD (`--init-ckpt = B8` native v6_o4_clean by default; `--dual-init-legacy-b4` for Order-1 B4!)
            dual_b4_model: Optional[MeguvizOmniV500Model] = None
            dual_b6_model: Optional[MeguvizOmniV500Model] = None
            dual_kd_p = getattr(args, "dual_kd_ckpt", None)
            dual_init_legacy_b4 = bool(getattr(args, "dual_init_legacy_b4", False))
            # Plan-B.8 ([P0-TRAIN-B8-1]): Never run dual_kd_active under --fresh-text-basin (model at :8574 is stage0 MLM, not B4/B8!)
            dual_kd_active = bool((not args.smoke_test) and (not is_fresh_basin) and dual_kd_p is not None and Path(dual_kd_p).is_file())
            if dual_kd_active:
                dual_b4_model = MeguvizOmniV500Model(cfg)
                sd_b4_d = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                _attach_lora_if_present_in_sd(dual_b4_model, sd_b4_d)
                dual_b4_model.load_state_dict(sd_b4_d, strict=True)
                dual_b4_model.to(device).eval()
                for p_d4 in dual_b4_model.parameters():
                    p_d4.requires_grad_(False)
                dual_b6_model = MeguvizOmniV500Model(cfg)
                sd_b6_d, _ = _load_init_ckpt_sd_v500(Path(dual_kd_p))
                _attach_lora_if_present_in_sd(dual_b6_model, sd_b6_d)
                dual_b6_model.load_state_dict(sd_b6_d, strict=True)
                dual_b6_model.to(device).eval()
                for p_d6 in dual_b6_model.parameters():
                    p_d6.requires_grad_(False)
                del sd_b4_d, sd_b6_d
                # Quick cal_fit ceiling + [P0-NEON-2 / P0-NEON-B85-1] fail-fast teacher schema & role sanity assert!
                _dz4, _dz6, _dy, _dq3, _dpr6, _ypr, _hpr = [], [], [], [], [], [], []
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    for _tb_c in t_cal_eval:
                        _ti, _tm, _eg, _ts, _ = _trim_text_batch_leff_v500(
                            _tb_c["token_ids"], _tb_c["attn_mask"], _tb_c["eg_ids"], _tb_c["tok_side20"]
                        )
                        _ti = _ti.to(device, dtype=torch.int32, non_blocking=True)
                        _tm = _tm.to(device, dtype=torch.float32, non_blocking=True)
                        _eg = _eg.to(device, dtype=torch.int32, non_blocking=True)
                        _ts = _ts.to(device, dtype=torch.float32, non_blocking=True)
                        _ts_b6 = _adapt_ts20_to_b6_schema_v500(_ts, _tm, _tb_c.get("b6_g9_ch48"))
                        _o4_c = dual_b4_model.forward_text(_ti, _tm, _eg, _ts20_for_dual_init_v500(_ts, _tm, legacy_b4=dual_init_legacy_b4))
                        _o6_c = dual_b6_model.forward_text(_ti, _tm, _eg, _ts_b6)
                        _dz4.append(_o4_c["z_ai"].float().cpu().numpy())
                        _dz6.append(_o6_c["z_ai"].float().cpu().numpy())
                        _dpr6.append(_o6_c["z_pr"].float().cpu().numpy())
                        _dy.append(_tb_c["y_ai"].numpy())
                        _dq3.append(_tb_c["is_q3"].numpy())
                        _ypr.append((_tb_c["y_pr"].float().numpy() > 0.5).astype(np.float64))
                        _hpr.append(_tb_c.get("has_pr", (_tb_c["y_pr"].float() >= 0.0).float()).numpy())
                _dz4a = np.concatenate(_dz4); _dz6a = np.concatenate(_dz6); _dya = np.concatenate(_dy); _dq3a = np.concatenate(_dq3)
                _dpr6a = np.concatenate(_dpr6); _ypra = np.concatenate(_ypr); _hpra = np.concatenate(_hpr)
                _dm_p = _dya > 0.5; _dm_n = _dya < 0.5
                _dm_v = _dm_p | _dm_n
                _b4_auc = _roc_auc_np((_dya[_dm_v] > 0.5).astype(np.float64), _dz4a[_dm_v]) if (bool(_dm_p.any()) and bool(_dm_n.any())) else 0.0
                _dens = _pgeo_logit_v500(torch.from_numpy(_dz4a), torch.from_numpy(_dz6a)).numpy()
                _dq995 = float(np.quantile(_dens[_dm_n], 0.995)) if _dm_n.any() else 0.0
                _dq990 = float(np.quantile(_dens[_dm_n], 0.990)) if _dm_n.any() else 0.0
                _dr05 = float(np.mean(_dens[_dm_p] >= _dq995)) if _dm_p.any() else 0.0
                _dr10 = float(np.mean(_dens[_dm_p] >= _dq990)) if _dm_p.any() else 0.0
                _dq3_top = np.round(np.sort(_dens[(_dq3a > 0.5) & _dm_n])[::-1][:3], 2).tolist() if ((_dq3a > 0.5) & _dm_n).any() else []
                _b4_q3_top1 = float(np.max(_dz4a[(_dq3a > 0.5) & _dm_n])) if ((_dq3a > 0.5) & _dm_n).any() else -9.0
                _b6_q3_top1 = float(np.max(_dz6a[(_dq3a > 0.5) & _dm_n])) if ((_dq3a > 0.5) & _dm_n).any() else -9.0
                _hp_m = _hpra > 0.5
                _b6_pr_ap = _average_precision_np(_ypra[_hp_m], _dpr6a[_hp_m]) if (bool(_hp_m.any()) and int((_ypra[_hp_m] > 0.5).sum()) > 0) else 0.0
                print(
                    f"[m1-text] Plan-B.8.5 DUAL-BASIN KD ACTIVE (mode={'LEGACY_B4' if dual_init_legacy_b4 else 'V6_NATIVE_B8'}, dual_b6={dual_kd_p}) | "
                    f"b4_auc={_b4_auc:.5f} b4_q3_top1={_b4_q3_top1:.3f} b6_q3_top1={_b6_q3_top1:.3f} b6_pr_ap={_b6_pr_ap:.5f} | "
                    f"cal_fit z_pgeo ceiling: r05={_dr05:.5f} r10={_dr10:.5f} q3_top3={_dq3_top}",
                    flush=True,
                )
                assert _b4_auc >= 0.985, (
                    f"[P0-NEON-B85-1] Teacher schema guard FAILED: dual_b4_model cal_fit auc={_b4_auc:.5f} < 0.985 (check --dual-init-legacy-b4)!"
                )
                assert _b4_q3_top1 < 0.80, (
                    f"[P0-NEON-2] Teacher role swap guard FAILED: dual_b4_model q3_top1={_b4_q3_top1:.3f} >= 0.80 (expected < 0.80)!"
                )
                assert _b6_pr_ap > 0.90, (
                    f"[P0-NEON-2] Teacher role swap guard FAILED: dual_b6_model cal_fit promo_ap={_b6_pr_ap:.5f} <= 0.90 (expected B6 > 0.90)!"
                )

            # Freeze b0_r0.r0 & all AV/Sys2 modules; train b0_r0.engram + b1_text (never .lora_!; optional --freeze-promo-g4 locks G4_Promo!)
            freeze_promo_g4 = bool(getattr(args, "freeze_promo_g4", False)) and (not args.smoke_test)
            freeze_prefixes(model, ("b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b0_r0.engram", "b1_text"))
            for n, p in model.named_parameters():
                if n.startswith("b0_r0.r0.") or ".lora_" in n or (freeze_promo_g4 and n.startswith("b1_text.pr_")):
                    p.requires_grad_(False)
            if freeze_promo_g4:
                print("[m1-text] --freeze-promo-g4 ACTIVE: b1_text.pr_* bit-locked (F6_u32_xor === 0, S3_PromoE1 skipped!)", flush=True)
            m1_master_p = work_dir / "m1_fp16_master.pt"
            resumed_m1_master = bool(
                getattr(args, "resume_m1_master", False)
                and (not args.smoke_test)
                and m1_master_p.is_file()
            )
            m1a_resume_p = work_dir / "m1a_resume_ckpt.pt"
            drive_sync_raw = getattr(args, "drive_sync_dir", None)
            if not drive_sync_raw and os.environ.get("MEGUVIZ_DRIVE_SYNC_DIR", "").strip():
                drive_sync_raw = Path(os.environ["MEGUVIZ_DRIVE_SYNC_DIR"].strip())
            drive_sync_dir: Optional[Path] = Path(drive_sync_raw) if drive_sync_raw else None
            has_m1a_resume = bool(
                args.resume
                and (not args.smoke_test)
                and (not resumed_m1_master)
                and m1a_resume_p.is_file()
            )
            # Standalone local trainer-only aux heads (NEVER attached to model -> 0 shipped bytes, 0 G56 params!)
            sub8_head = nn.Linear(cfg.dim, 8).to(device)
            aux_emb_proj = nn.Sequential(nn.Linear(cfg.dim, 256), nn.GELU(), nn.Linear(256, 128)).to(device)
            aux_t1_head = nn.Linear(cfg.dim, 2).to(device)
            # Corrected WD overrides (Neon Catch #2: engram.emb_ wd=0.05 anti-memorization; word_emb_a/word_proj wd=0.0!)
            m1_wd_ov = [
                ("b0_r0.engram.emb_", 0.05),
                ("b1_text.word_emb_a", 0.0),
                ("b1_text.word_proj", 0.0),
            ]
            if is_fresh_basin:
                m1_lr_mults = [
                    ("b1_text.word_emb_a", 1.0),
                    ("b1_text.word_proj", 1.0),
                    ("b1_text.ai_depth_router", 2.0),
                    ("b1_text.ai_cadence", 1.8),
                    ("b1_text.ai_span_holo", 1.8),
                    ("b1_text.pr_span_holo", 1.8),
                    ("b1_text.tok_side_", 1.8),
                    ("b0_r0.engram", 0.30),
                    ("b1_text.ai_", 2.0),
                    ("b1_text.pr_", 2.0),
                ]
            else:
                m1_lr_mults = [
                    ("b1_text.word_emb_a", 0.35),
                    ("b1_text.ai_depth_router", 1.6),
                    ("b1_text.ai_cadence", 1.6),
                    ("b1_text.ai_span_holo", 1.6),
                    ("b1_text.pr_span_holo", 1.6),
                    ("b1_text.tok_side_", 1.6),
                    ("b0_r0.engram", 0.30),
                    ("b1_text.ai_", 1.6),
                    ("b1_text.pr_", 1.6),
                ]
            m1_tag_rules = [
                ("b1_text.ai_depth_router", "head"),
                ("b1_text.ai_cadence", "head"),
                ("b1_text.ai_span_holo", "head"),
                ("b1_text.pr_span_holo", "head"),
                ("b1_text.tok_side_", "head"),
                ("b1_text.ai_", "head"),
                ("b1_text.pr_", "head"),
                ("b0_r0.engram", "trunk"),
                ("b1_text.", "trunk"),
            ]
            opt, opt_info = build_decay_aware_optimizer_v500(
                model, peak_lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98),
                lr_multipliers=m1_lr_mults, group_tag_rules=m1_tag_rules,
                wd_overrides=m1_wd_ov,
            )
            aux_params_all = list(sub8_head.parameters()) + list(aux_emb_proj.parameters()) + list(aux_t1_head.parameters())
            opt.add_param_group({
                "params": aux_params_all,
                "lr": args.lr * (2.3 if is_fresh_basin else 1.6),
                "base_lr": args.lr * (2.3 if is_fresh_basin else 1.6),
                "weight_decay": 0.0, "group_tag": "head",
            })
            # Plan-B.4: L2-SP is STRICTLY 0.0 on --fresh-text-basin (never tether to stage0 MLM or collapsed tpv3!)
            m1_l2sp = (
                _build_l2sp_anchors(
                    model,
                    [
                        ("b1_text.word_emb_a", 3e-5),
                        ("b1_text.ai_depth_router", 0.0),
                        ("b1_text.ai_cadence", 0.0),
                        ("b1_text.ai_span_holo", 0.0),
                        ("b1_text.pr_span_holo", 0.0),
                        ("b1_text.tok_side_", 0.0),
                        ("b0_r0.engram", 1e-5),
                        ("b1_text.blocks.", 1.2e-5),
                        ("b1_text.", 5e-6),
                    ],
                    exclude_substrings=(".lora_",),
                )
                if is_track_b else []
            )
            # Isolated head/tok_side/aux pre-warm (300-st frozen-trunk warmup on fresh basin; 200-st aux warmup on Track-B)
            if (is_track_b or is_fresh_basin) and (not args.smoke_test) and (not resumed_m1_master) and (not has_m1a_resume) and n_steps >= 600:
                if is_fresh_basin:
                    head_pw_prefixes = ("b1_text.ai_", "b1_text.pr_", "b1_text.tok_side_")
                    saved_req_grad: Dict[str, bool] = {}
                    pw_head_params: List[nn.Parameter] = []
                    for nm_p, pm_p in model.named_parameters():
                        saved_req_grad[nm_p] = bool(pm_p.requires_grad)
                        if pm_p.requires_grad:
                            if nm_p.startswith(head_pw_prefixes):
                                pw_head_params.append(pm_p)
                            else:
                                pm_p.requires_grad_(False)
                    opt_head_pw = torch.optim.AdamW(pw_head_params + aux_params_all, lr=6.0e-4, weight_decay=0.0)
                    model.train()
                    sub8_head.train()
                    aux_emb_proj.train()
                    aux_t1_head.train()
                    pw_steps = 250
                    for pw_s in range(1, pw_steps + 1):
                        opt_head_pw.zero_grad(set_to_none=True)
                        tb_pw = t_train_cyc.next_batch()
                        t_ids_p, t_msk_p, eg_p, ts20_p, sp_p = _trim_text_batch_leff_v500(
                            tb_pw["token_ids"], tb_pw["attn_mask"], tb_pw["eg_ids"], tb_pw["tok_side20"], tb_pw.get("span_mask")
                        )
                        tb_pw_l = dict(tb_pw)
                        tb_pw_l["attn_mask"] = t_msk_p
                        if sp_p is not None:
                            tb_pw_l["span_mask"] = sp_p
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            out_pw = model.forward_text(
                                t_ids_p.to(device, dtype=torch.int32, non_blocking=True),
                                t_msk_p.to(device, dtype=torch.float32, non_blocking=True),
                                eg_p.to(device, dtype=torch.int32, non_blocking=True),
                                ts20_p.to(device, dtype=torch.float32, non_blocking=True),
                                return_features=True,
                            )
                            s8_p = sub8_head(out_pw["h_last_pool"].float())
                            emb_p = aux_emb_proj(out_pw["h_last_pool"].float())
                            t1_p = aux_t1_head(out_pw["h_t1_pool"].float())
                            loss_pw, m_pw = _compute_text_loss_v500(
                                out_pw, tb_pw_l, pauc_bank=None, pauc_w=0.0, e1_out=None, e1_w=0.0,
                                st_temp=st_temp, sub8_logits=s8_p, aux_emb128=emb_p, aux_t1_logits=t1_p,
                                loss_overrides={"pauc_bank_w": 0.0, "con_w": 0.02, "gram_resim_w": 0.10, "sub8_ce_w": 0.15, "sub8_rld_w": 0.05},
                                collect_metrics=(pw_s in (1, pw_steps)),
                            )
                        (scaler.scale(loss_pw) if scaler else loss_pw).backward()
                        if scaler is not None:
                            scaler.unscale_(opt_head_pw)
                        torch.nn.utils.clip_grad_norm_(pw_head_params + aux_params_all, 1.0)
                        if scaler is not None:
                            scaler.step(opt_head_pw)
                            scaler.update()
                        else:
                            opt_head_pw.step()
                        if pw_s in (1, pw_steps):
                            print(f"[m1a:fresh-head-warmup] step {pw_s}/{pw_steps} | loss={float(loss_pw.detach().item()):.4f} ai={m_pw.get('l_ai',0):.3f} pr={m_pw.get('l_pr',0):.3f} kd={m_pw.get('l_kd_4t',0):.3f} gr={m_pw.get('l_gram',0):.3f} con={m_pw.get('l_con',0):.2f}", flush=True)
                    for nm_p, pm_p in model.named_parameters():
                        pm_p.requires_grad_(saved_req_grad[nm_p])
                    del opt_head_pw
                else:
                    model.eval()
                    sub8_head.train()
                    aux_emb_proj.train()
                    aux_t1_head.train()
                    opt_aux_pw = torch.optim.AdamW(aux_params_all, lr=3.0e-4, weight_decay=0.0)
                    pw_steps = 200
                    pw_last_m: Dict[str, float] = {}
                    for pw_s in range(1, pw_steps + 1):
                        opt_aux_pw.zero_grad(set_to_none=True)
                        tb_pw = t_train_cyc.next_batch()
                        t_ids_p, t_msk_p, eg_p, ts20_p, _ = _trim_text_batch_leff_v500(
                            tb_pw["token_ids"], tb_pw["attn_mask"], tb_pw["eg_ids"], tb_pw["tok_side20"], None
                        )
                        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            out_pw = model.forward_text(
                                t_ids_p.to(device, dtype=torch.int32, non_blocking=True),
                                t_msk_p.to(device, dtype=torch.float32, non_blocking=True),
                                eg_p.to(device, dtype=torch.int32, non_blocking=True),
                                ts20_p.to(device, dtype=torch.float32, non_blocking=True),
                                return_features=True,
                            )
                        h_lp = out_pw["h_last_pool"].detach().float()
                        h_t1p = out_pw["h_t1_pool"].detach().float()
                        z_ai_ref = (out_pw["z_ai"].detach().float() + _LN2).clamp(-7.0, 7.0)
                        z_pr_ref = (out_pw["z_pr"].detach().float() + _LN2).clamp(-7.0, 7.0)
                        y_ai_p = tb_pw["y_ai"].to(device, dtype=torch.float32, non_blocking=True)
                        has_ai_p = tb_pw.get("has_ai", (y_ai_p >= 0).float()).to(device, dtype=torch.float32, non_blocking=True)
                        has_pr_p = tb_pw.get("has_pr", (tb_pw["y_pr"] >= 0).float()).to(device, dtype=torch.float32, non_blocking=True)
                        y_s8_p = tb_pw.get("y_sub8", torch.full((h_lp.shape[0],), -1, dtype=torch.long)).to(device, dtype=torch.long, non_blocking=True)
                        s8_p = sub8_head(h_lp)
                        emb_p = F.normalize(aux_emb_proj(h_lp), dim=-1, eps=1e-6)
                        t1_p = aux_t1_head(h_t1p)
                        loss_pw = h_lp.new_tensor(0.0)
                        s8_val = (y_s8_p >= 0) & (y_s8_p < 8)
                        if bool(s8_val.any()):
                            l_s8c = F.cross_entropy(s8_p[s8_val], y_s8_p[s8_val], label_smoothing=0.03)
                            loss_pw = loss_pw + l_s8c
                        else:
                            l_s8c = h_lp.new_tensor(0.0)
                        if "t_sub8_logits" in tb_pw and "has_sub8_bridge" in tb_pw:
                            hs8_p = tb_pw["has_sub8_bridge"].to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
                            t_s8_p = tb_pw["t_sub8_logits"].to(device, dtype=torch.float32, non_blocking=True)
                            l_s8r = _rld_multiclass_kd_v500(s8_p, t_s8_p, y_s8_p.clamp(0, 7), ((hs8_p > 0.5) & s8_val).float(), temp=2.0)
                            loss_pw = loss_pw + 0.5 * l_s8r
                        else:
                            l_s8r = h_lp.new_tensor(0.0)
                        if "t_emb128" in tb_pw and "has_emb128" in tb_pw:
                            lg_p, lr_p = _gram_and_resim_loss_v500(
                                emb_p,
                                tb_pw["t_emb128"].to(device, dtype=torch.float32, non_blocking=True),
                                tb_pw["has_emb128"].to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0),
                                margin=0.015,
                            )
                            loss_pw = loss_pw + (lg_p + lr_p)
                        else:
                            lg_p = h_lp.new_tensor(0.0)
                        l_con_p = _detective_multilevel_contrastive_v500(emb_p, y_s8_p, (y_ai_p > 0.5).long(), temp=0.14)
                        l_t1_p = (
                            (F.smooth_l1_loss(t1_p[:, 0].clamp(-7.0, 7.0), z_ai_ref, reduction="none") * has_ai_p).sum() / has_ai_p.sum().clamp_min(1.0)
                            + 0.40 * (F.smooth_l1_loss(t1_p[:, 1].clamp(-7.0, 7.0), z_pr_ref, reduction="none") * has_pr_p).sum() / has_pr_p.sum().clamp_min(1.0)
                        )
                        loss_pw = loss_pw + 0.25 * l_con_p + l_t1_p
                        loss_pw.backward()
                        torch.nn.utils.clip_grad_norm_(aux_params_all, 1.0)
                        opt_aux_pw.step()
                        if pw_s in (1, pw_steps):
                            pw_last_m = {
                                "s8c": round(float(l_s8c.detach().item()), 3),
                                "s8r": round(float(l_s8r.detach().item()), 3),
                                "gr": round(float(lg_p.detach().item()), 3),
                                "con": round(float(l_con_p.detach().item()), 3),
                                "t1": round(float(l_t1_p.detach().item()), 3),
                            }
                            print(f"[m1a:aux-prewarm] step {pw_s}/{pw_steps} | {pw_last_m}", flush=True)
                    del opt_aux_pw
            # Schedule: fresh-basin WSD (200 warm -> 20% stable -> cosine to 5e-6); Track-B pure cosine
            head_warm_steps = min(200, max(1, n_steps // 20)) if ((is_track_b or is_fresh_basin) and n_steps >= 400) else 0
            w_m1 = min(200, max(1, n_steps // 20))
            st_m1 = int(0.15 * n_steps) if (is_fresh_basin and n_steps >= 1000) else 0
            dc_m1 = max(1, n_steps - w_m1 - st_m1)
            min_lr_m1 = 4.0e-6 if is_fresh_basin else max(1e-6, float(args.lr) * (2.0 / 40.0))
            wsd_m1 = WsdLrScheduleV500(args.lr, min_lr_m1, w_m1, st_m1, dc_m1, decay_kind="cosine")
            # [ARB-5] True eff_bs=256 grad_accum (1 on A100-80G micro_bs=256, 2 on A100-40G micro_bs=128)
            m1_grad_accum = 1 if args.smoke_test else max(1, (256 + max(1, micro_bs) - 1) // max(1, micro_bs))
            k_e1_m1a = 0 if args.smoke_test else max(4, int(round(micro_bs * 48.0 / 128.0)))
            k_e1_cool = 0 if args.smoke_test else max(4, int(round(micro_bs * 64.0 / 128.0)))
            qat_spans = _try_build_qat_row_spans(model, m1_plan_ov, trainable_only=True)
            best_sel = float("-inf")
            best_step = 0
            m1_bank_cap = 512 if args.smoke_test else 16384
            pauc_bank_obj = _tl.VramHardNegBankPaucV320(
                device=device, bank_cap=m1_bank_cap, margin=1.5, neg_margin=0.5, top_q=0.01,
                min_fill=16 if args.smoke_test else 512, hard_neg_topk_frac=0.25,
                tau_clamp=(-4.0, 5.0), read_before_push=True,
            )
            promo_neg_q = PromoHardNegQueueV500(cap=1024, device=device)
            max_bank_batches = max(16, m1_bank_cap // max(1, micro_bs))
            # Bias-corrected GPU Multi-EMA `(0.992, 0.996, 0.9985)` over trainable text/engram tensors (~130 MiB VRAM total)
            ema_decays = (0.992, 0.996, 0.9985)
            ema_keys = [k for k, v in model.state_dict().items() if _block_soup_group_of_key_v500(k) is not None and v.is_floating_point()]
            multi_ema_gpu: Dict[float, Dict[str, torch.Tensor]] = (
                {d: {k: torch.zeros_like(model.state_dict()[k], dtype=torch.float32, device=device) for k in ema_keys} for d in ema_decays}
                if not args.smoke_test else {}
            )
            multi_ema_steps = 0
            model.train()
            sub8_head.train()
            aux_emb_proj.train()
            aux_t1_head.train()
            last_m_t: Dict[str, float] = {}
            l28_canaries: Dict[str, Any] = {}
            t_m1 = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            # Plan-B.6: Engram dropout annealed (base 0.20 in main -> 0.05 in cooldown & specialists); pAUC bank active from step 201!
            base_eg_drop = float(getattr(args, "engram_drop", 0.20))
            if hasattr(model, "b1_text"):
                model.b1_text.engram_drop_p = base_eg_drop
            m1a_ov = (
                {"pauc_bank_w": 0.24, "con_w": 0.02}
                if is_fresh_basin
                else {
                    "pauc_bank_w": 0.26, "con_w": 0.02, "kd_4t_w": 0.55,
                    "q3_w": 1.00, "hu_tail_w": 0.28, "ext_tail_w": 0.28, "hu_cap_w": 0.20,
                }
            )
            m1a_geom_ov = {"pauc_bank_w": 0.0, "con_w": 0.02, "gram_resim_w": 0.10, "sub8_ce_w": 0.15, "sub8_rld_w": 0.05}
            m1a_cool_ov = {
                "pauc_bank_w": 0.24,
                "kd_4t_w": 0.45,
                "con_w": 0.0,
                "gram_resim_w": 0.0,
                "sub8_ce_w": 0.0,
                "sub8_rld_w": 0.0,
                "t1_w": 0.0,
                "rank_kd_w": 0.18,
                "q3_w": 1.00 if is_track_b else 0.90,
                "hu_tail_w": 0.28 if is_track_b else 0.24,
                "ext_tail_w": 0.28 if is_track_b else 0.24,
                "hu_cap_w": 0.20 if is_track_b else 0.18,
            }
            ds_m1a_ref = data_b.get("ds_t_tr")
            m1_loop_steps = 0 if resumed_m1_master else n_steps
            m1a_hah_decay_st = int(0.64 * m1_loop_steps)
            m1a_cool_st = (m1_loop_steps - 1400) if (is_fresh_basin and m1_loop_steps >= 3000) else int(0.80 * m1_loop_steps)
            m1a_start_step = 0
            m1a_ckpt_every = max(0, int(getattr(args, "m1a_ckpt_every", 1000)))
            m1a_chunk_steps = max(0, int(getattr(args, "m1a_chunk_steps", 0)))
            m1a_best_keys = [k for k in model.state_dict().keys() if k.startswith(("b0_r0.engram.", "b1_text.")) and ".lora_" not in k]

            def _save_m1a_resume_ckpt(cur_step: int) -> None:
                best_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
                if 0 in snap_pool.valid_indices():
                    cur_live = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    snap_pool.restore_from(0, model)
                    msd_best = model.state_dict()
                    best_sd_cpu = {k: msd_best[k].detach().cpu().clone() for k in m1a_best_keys if k in msd_best}
                    model.load_state_dict({k: v.to(device) for k, v in cur_live.items()}, strict=True)
                    _invalidate_model_caches(model)
                    del cur_live
                ema_payload = (
                    {str(d_ema): {ek: sh_dict[ek].detach().cpu().clone() for ek in ema_keys} for d_ema, sh_dict in multi_ema_gpu.items()}
                    if multi_ema_gpu else {}
                )
                payload = {
                    "schema": "MEGUVIZ_V500_M1A_RESUME",
                    "step": int(cur_step),
                    "n_steps": int(m1_loop_steps),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "sub8_head": {k: v.detach().cpu() for k, v in sub8_head.state_dict().items()},
                    "aux_emb_proj": {k: v.detach().cpu() for k, v in aux_emb_proj.state_dict().items()},
                    "aux_t1_head": {k: v.detach().cpu() for k, v in aux_t1_head.state_dict().items()},
                    "scaler": (scaler.state_dict() if scaler is not None else None),
                    "best_sel": float(best_sel),
                    "best_step": int(best_step),
                    "best_sd": best_sd_cpu,
                    "multi_ema": ema_payload,
                    "multi_ema_steps": int(multi_ema_steps),
                    "l28_canaries": json.loads(json.dumps(l28_canaries, default=float)),
                }
                tmp_p = m1a_resume_p.with_suffix(f".{os.getpid()}.tmp")
                torch.save(payload, str(tmp_p))
                os.replace(str(tmp_p), str(m1a_resume_p))
                synced = _atomic_sync_file_to_drive(m1a_resume_p, drive_sync_dir)
                print(
                    f"[m1a:ckpt] saved step={cur_step}/{m1_loop_steps} -> {m1a_resume_p.name} "
                    f"({m1a_resume_p.stat().st_size / 1e6:.1f} MB, best={best_sel:.5f}@{best_step}, drive_synced={synced})",
                    flush=True,
                )

            if has_m1a_resume:
                ck_m1a = torch.load(str(m1a_resume_p), map_location="cpu", weights_only=True)
                m1a_start_step = min(int(ck_m1a.get("step", 0)), int(m1_loop_steps))
                model.load_state_dict({k: v.to(device) for k, v in ck_m1a["model"].items()}, strict=True)
                _invalidate_model_caches(model)
                if ck_m1a.get("opt") is not None:
                    opt.load_state_dict(ck_m1a["opt"])
                if ck_m1a.get("sub8_head") is not None:
                    sub8_head.load_state_dict({k: v.to(device) for k, v in ck_m1a["sub8_head"].items()}, strict=True)
                if ck_m1a.get("aux_emb_proj") is not None:
                    aux_emb_proj.load_state_dict({k: v.to(device) for k, v in ck_m1a["aux_emb_proj"].items()}, strict=True)
                if ck_m1a.get("aux_t1_head") is not None:
                    aux_t1_head.load_state_dict({k: v.to(device) for k, v in ck_m1a["aux_t1_head"].items()}, strict=True)
                if scaler is not None and ck_m1a.get("scaler") is not None:
                    scaler.load_state_dict(ck_m1a["scaler"])
                best_sel = float(ck_m1a.get("best_sel", float("-inf")))
                best_step = int(ck_m1a.get("best_step", 0))
                l28_canaries = dict(ck_m1a.get("l28_canaries", {}))
                if ck_m1a.get("best_sd"):
                    cur_live = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_full = dict(cur_live)
                    for bk, bv in ck_m1a["best_sd"].items():
                        if bk in best_full:
                            best_full[bk] = bv.to(dtype=best_full[bk].dtype)
                    model.load_state_dict({k: v.to(device) for k, v in best_full.items()}, strict=True)
                    snap_pool.save_into(0, model, tag="m1_best", step=best_step, score=best_sel)
                    model.load_state_dict({k: v.to(device) for k, v in cur_live.items()}, strict=True)
                    _invalidate_model_caches(model)
                    del cur_live, best_full
                if multi_ema_gpu and ck_m1a.get("multi_ema"):
                    multi_ema_steps = int(ck_m1a.get("multi_ema_steps", m1a_start_step))
                    for d_ema, sh_dict in multi_ema_gpu.items():
                        saved_sh = ck_m1a["multi_ema"].get(str(d_ema)) or ck_m1a["multi_ema"].get(d_ema) or {}
                        for ek in ema_keys:
                            if ek in saved_sh:
                                sh_dict[ek].copy_(saved_sh[ek].to(device=device, dtype=torch.float32))
                print(
                    f"[m1a:resume] RESTORED step={m1a_start_step}/{m1_loop_steps} "
                    f"(best={best_sel:.5f}@{best_step}, ema_steps={multi_ema_steps}) from {m1a_resume_p}",
                    flush=True,
                )
                del ck_m1a
                t_m1 = time.perf_counter()

            for s in range(m1a_start_step + 1, m1_loop_steps + 1):
                is_m1_log = (s == 1 or s % log_every == 0 or s == n_steps)
                in_m1a_cool = (not args.smoke_test) and (m1_loop_steps >= 400) and (s > m1a_cool_st)
                if hasattr(model, "b1_text"):
                    model.b1_text.engram_drop_p = 0.05 if in_m1a_cool else base_eg_drop
                if ds_m1a_ref is not None and hasattr(ds_m1a_ref, "_hah_splice_p_buf") and (not args.smoke_test):
                    if in_m1a_cool:
                        ds_m1a_ref._hah_splice_p_buf.fill_(0.0)
                    elif m1_loop_steps >= 400 and s > m1a_hah_decay_st:
                        ds_m1a_ref._hah_splice_p_buf.fill_(0.02)
                    else:
                        ds_m1a_ref._hah_splice_p_buf.fill_(0.07 if is_fresh_basin else 0.10)
                if in_m1a_cool:
                    ov_m1a_step = m1a_cool_ov
                elif is_fresh_basin and s <= 200:
                    ov_m1a_step = m1a_geom_ov
                else:
                    ov_m1a_step = dict(m1a_ov)
                    if is_fresh_basin and m1a_cool_st > 0:
                        prog_kd = min(1.0, float(s) / float(m1a_cool_st))
                        ov_m1a_step["kd_4t_w"] = 0.85 - 0.30 * prog_kd
                # Plan-B.5: keep k_e1_cool active during cooldown (v3.2.0 --e1-in-cool parity; prevents E1 & tail drift!)
                eff_k_e1_m1a = k_e1_cool if in_m1a_cool else k_e1_m1a
                # Smooth linear trunk ramp 0.15x -> 1.0x over head_warm_steps (zero warmup exit shock!)
                if head_warm_steps > 0 and s <= head_warm_steps:
                    t_ramp = 0.15 + 0.85 * (float(s) / float(head_warm_steps))
                    tr_ratio: Optional[Dict[str, float]] = {"trunk": t_ramp, "head": 1.0}
                else:
                    tr_ratio = None
                _set_optimizer_lr_ratio(opt, wsd_m1.lr_at(s) / max(args.lr, 1e-12), tag_ratios=tr_ratio)
                opt.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                for ga_i in range(m1_grad_accum):
                    tb = t_train_cyc.next_batch()
                    t_ids_c, t_msk_c, eg_c, ts20_c, sp_c = _trim_text_batch_leff_v500(
                        tb["token_ids"], tb["attn_mask"], tb["eg_ids"], tb["tok_side20"], tb.get("span_mask")
                    )
                    t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
                    t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
                    eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
                    ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
                    if is_track_b and (not in_m1a_cool) and (not args.smoke_test):
                        # Plan-B.6b (#857): training-only 25% per-sample dropout on g9 scalar channels (ch4, ch8) to break single-feature CharLM FPs!
                        g9_drop_m = (torch.rand((ts20.shape[0], 1), device=device) < 0.25)
                        if bool(g9_drop_m.any()):
                            ts20 = ts20.clone()
                            ts20[:, :, 4] = ts20[:, :, 4].masked_fill(g9_drop_m, 0.0)
                            ts20[:, :, 8] = ts20[:, :, 8].masked_fill(g9_drop_m, 0.0)
                    tb_loss = dict(tb)
                    tb_loss["attn_mask"] = t_msk_c
                    if sp_c is not None:
                        tb_loss["span_mask"] = sp_c
                    if eff_k_e1_m1a > 0:
                        e1_idx = _select_stratified_e1_indices_v500(tb, eff_k_e1_m1a)
                        e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                            tb, tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                            engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng, device=device, sub_idx=e1_idx,
                        )
                    else:
                        e1_idx = None
                        e_ids = e_msk = e_eg = e_ts20 = None
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model.forward_text(t_ids, t_msk, eg, ts20, return_features=True)
                        out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20) if (eff_k_e1_m1a > 0) else None
                        s8_lg = sub8_head(out["h_last_pool"].float()) if "h_last_pool" in out else None
                        a_emb = aux_emb_proj(out["h_last_pool"].float()) if "h_last_pool" in out else None
                        a_t1 = aux_t1_head(out["h_t1_pool"].float()) if "h_t1_pool" in out else None
                        eff_e1_w = (0.32 if is_fresh_basin else 0.20) if out_e1 is not None else 0.0
                        loss_m, m_t_cur = _compute_text_loss_v500(
                            out, tb_loss, pauc_bank=pauc_bank_obj, pauc_w=0.30, e1_out=out_e1, e1_w=eff_e1_w, e1_sub_idx=e1_idx,
                            st_temp=st_temp, sub8_logits=s8_lg, aux_emb128=a_emb, aux_t1_logits=a_t1,
                            promo_neg_queue=promo_neg_q, loss_overrides=ov_m1a_step,
                            collect_metrics=(is_m1_log and ga_i == 0),
                        )
                        if is_m1_log and ga_i == 0:
                            last_m_t = m_t_cur
                        loss_sc = loss_m / float(m1_grad_accum)
                        if is_fresh_basin and (not args.smoke_test) and (not in_m1a_cool) and s >= 1800 and (s % 4 == 0) and ga_i == 0:
                            loss_lex = _compute_lex_drop_loss_v500(model, t_ids, t_msk, eg, ts20, out["z_ai"], mask_prob=0.08, k_lex=32)
                            loss_sc = loss_sc + 0.04 * loss_lex
                        if t_cf_cyc is not None and ga_i == 0:
                            cf_w_m1a = 0.11 if in_m1a_cool else 0.22
                            cb = t_cf_cyc.next_batch()
                            loss_cf = _compute_cf_pair_loss_v500(model, cb, device, margin_ai=2.2, margin_pr=1.5)
                            loss_sc = loss_sc + cf_w_m1a * loss_cf
                            if is_m1_log:
                                last_m_t["l_cf"] = float(loss_cf.detach().item())
                        if m1_l2sp and ga_i == 0:
                            loss_sc = loss_sc + _compute_l2sp_loss(m1_l2sp, device)
                    (scaler.scale(loss_sc) if scaler else loss_sc).backward()
                    step_loss_val += float(loss_sc.detach().item())
                _optimizer_step_with_guards(model, opt, scaler=scaler, qat_spans=qat_spans)
                if multi_ema_gpu:
                    with torch.no_grad():
                        multi_ema_steps += 1
                        msd = model.state_dict()
                        for d_ema, sh_dict in multi_ema_gpu.items():
                            a_ema = 1.0 - float(d_ema)
                            for ek in ema_keys:
                                sh_dict[ek].mul_(d_ema).add_(msd[ek].detach().float(), alpha=a_ema)
                if (not args.smoke_test) and is_m1_log:
                    dt = max(1e-3, time.perf_counter() - t_m1)
                    sps = max(1, s - m1a_start_step) / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(
                        f"[m1a] step {s}/{n_steps} (ga={m1_grad_accum},k_e1={k_e1_m1a}) | loss={step_loss_val:.4f} "
                        f"(ai={last_m_t.get('l_ai',0):.2f} pr={last_m_t.get('l_pr',0):.2f} kd={last_m_t.get('l_kd_4t',0):.2f} "
                        f"s8={last_m_t.get('l_sub8_rld',0):.2f} gr={last_m_t.get('l_gram',0):.3f} con={last_m_t.get('l_con',0):.2f} "
                        f"t1={last_m_t.get('l_t1',0):.2f} q3={last_m_t.get('l_q3',0):.2f}) "
                        f"| lr={wsd_m1.lr_at(s):.2e} | best_sel={best_sel:.5f} | {sps:.2f} st/s | VRAM={vram:.1f}G | ETA={eta_m:.1f}m",
                        flush=True,
                    )
                is_canary_step = (not args.smoke_test) and (s in (800, 1600, 2000, 3200))
                if (s >= min_save_step and (s % eval_every == 0 or s == n_steps)) or is_canary_step:
                    cur_m_ev = _eval_text_fit_metrics(model, t_cal_eval, device)
                    cur_sel = float(cur_m_ev["composite"])
                    if is_canary_step:
                        l28_canaries[f"step_{s}"] = cur_m_ev
                    if s >= min_save_step and cur_sel > best_sel:
                        best_sel = cur_sel
                        best_step = s
                        snap_pool.save_into(0, model, tag="m1_best", step=s, score=cur_sel)
                    if not args.smoke_test:
                        print(
                            f"[m1a:eval@{s}] comp={cur_sel:.5f} (auc={cur_m_ev['ai_auroc']:.5f}, ap={cur_m_ev['ai_ap']:.5f}, "
                            f"r05={cur_m_ev['r_at_05pct_fpr']:.4f}, r1={cur_m_ev['r_at_1pct_fpr']:.4f}, "
                            f"L300={cur_m_ev['long300_r1']:.4f}, prAP={cur_m_ev['promo_ap']:.4f}, q3FPR={cur_m_ev['q3_dedup_fpr']:.4f}, "
                            f"hu998={cur_m_ev.get('hu_p998_bin', 0.0):.2f}) best={best_sel:.5f}@{best_step}",
                            flush=True,
                        )
                    # Plan-B.4 15-min Hard Anti-Collapse Canary at step 2000!
                    if (not args.smoke_test) and is_fresh_basin and s == 2000:
                        _dbc = next(iter(t_cal_eval))
                        _tc, _mc, _ec, _sc, _ = _trim_text_batch_leff_v500(_dbc["token_ids"][:16], _dbc["attn_mask"][:16], _dbc["eg_ids"][:16], _dbc["tok_side20"][:16])
                        c_diag = model.b1_text.measure_collapse_diag(
                            _tc.to(device, dtype=torch.int32), _mc.to(device, dtype=torch.float32),
                            _ec.to(device, dtype=torch.int32), _sc.to(device, dtype=torch.float32),
                        )
                        l28_canaries["step_2000_collapse_diag"] = c_diag
                        print(f"[m1a:canary@2000] collapse_diag={c_diag} | ai_auroc={cur_m_ev['ai_auroc']:.5f} r1={cur_m_ev['r_at_1pct_fpr']:.4f} r05={cur_m_ev['r_at_05pct_fpr']:.4f}", flush=True)
                        if (c_diag["cos_l11"] >= 0.80) or (c_diag["l0_ent_ratio"] >= 0.85) or (cur_m_ev["ai_auroc"] < 0.985):
                            raise RuntimeError(
                                f"Plan-B.4 Step-2000 Hard Canary FAILED (fast-aborting before wasting GPU): "
                                f"diag={c_diag}, ai_auroc={cur_m_ev['ai_auroc']:.5f} (need cos_l11<0.80, l0_ent_ratio<0.85, ai_auroc>=0.985)"
                            )
                hit_chunk_boundary = (
                    (not args.smoke_test)
                    and m1a_chunk_steps > 0
                    and (((s - m1a_start_step) >= m1a_chunk_steps) or (s == m1_loop_steps and m1a_start_step < m1_loop_steps))
                )
                hit_periodic_ckpt = (
                    (not args.smoke_test)
                    and m1a_ckpt_every > 0
                    and (s % m1a_ckpt_every == 0 or s == m1_loop_steps)
                )
                if hit_chunk_boundary or hit_periodic_ckpt:
                    _save_m1a_resume_ckpt(s)
                if hit_chunk_boundary:
                    print(
                        f"[m1a:chunk] clean boundary at step={s}/{m1_loop_steps} -> exiting rc=42 for fresh Colab token renewal",
                        flush=True,
                    )
                    raise SystemExit(42)
            del m1_l2sp

            mining_rep: Dict[str, Any] = {"skipped": True}
            l36_rep: Dict[str, Any] = {}
            soup_rep: Dict[str, Any] = {}
            if resumed_m1_master:
                ck_m1m = torch.load(str(m1_master_p), map_location="cpu", weights_only=True)
                sd_m1m = ck_m1m.get("state_dict", ck_m1m) if isinstance(ck_m1m, dict) else ck_m1m
                model.load_state_dict({k: v.to(device) for k, v in sd_m1m.items()}, strict=True)
                _invalidate_model_caches(model)
                meta_m1m = ck_m1m.get("meta", {}) if isinstance(ck_m1m, dict) else {}
                best_sel = float(meta_m1m.get("pre_qat_fit_sel", float("-inf")))
                mining_rep = {"resumed_from_m1_master": True}
                soup_rep = {"resumed_from_m1_master": True, "pre_qat_fit_sel": best_sel}
                multi_ema_gpu.clear()
                print(f"[m1-text] RESUMED from saved 5-Group Block-Soup master {m1_master_p} (pre_qat_fit_sel={best_sel:.5f}) -> m1d eval-QAT", flush=True)
                run_specs = False
                spec_steps_cfg = 0
                anchor_sd = {}
                soup_pool_sds = {}
                m1a_cands = {}
                m1a_aux_sds: Dict[str, Dict[str, torch.Tensor]] = {}
                init_b4_sd = None
            else:
                # Select m1a anchor among best / tail / 3 bias-corrected GPU EMAs on `cal_fit`
                m1a_cands: Dict[str, Dict[str, torch.Tensor]] = {}
                m1a_tail_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                m1a_cands["m1a_tail"] = m1a_tail_sd
                if 0 in snap_pool.valid_indices():
                    snap_pool.restore_from(0, model)
                    m1a_cands["m1a_best"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if multi_ema_gpu and multi_ema_steps > 0:
                    for d_ema, sh_dict in multi_ema_gpu.items():
                        bc = 1.0 - (float(d_ema) ** int(multi_ema_steps))
                        bc = max(bc, 1e-6)
                        ema_lbl = f"m1a_ema_{str(d_ema).replace('0.', '')}"
                        ema_full = {
                            k: ((sh_dict[k] / bc).detach().cpu().to(dtype=v.dtype) if k in sh_dict else v.clone())
                            for k, v in m1a_tail_sd.items()
                        }
                        m1a_cands[ema_lbl] = ema_full
                    multi_ema_gpu.clear()
                anchor_name = "m1a_tail"
                anchor_sel = float("-inf")
                anchor_sd = m1a_tail_sd
                m1a_cand_scores: Dict[str, float] = {}
                for cname, csd in m1a_cands.items():
                    model.load_state_dict({k: v.to(device) for k, v in csd.items()}, strict=True)
                    _invalidate_model_caches(model)
                    cs = float(_eval_text_fit_metrics(model, t_cal_eval, device)["composite"])
                    m1a_cand_scores[cname] = round(cs, 6)
                    if cs > anchor_sel:
                        anchor_sel = cs
                        anchor_name = cname
                        anchor_sd = csd
                if not args.smoke_test:
                    print(f"[m1a:anchor] chosen={anchor_name} ({anchor_sel:.5f}) all={m1a_cand_scores}", flush=True)
                model.load_state_dict({k: v.to(device) for k, v in anchor_sd.items()}, strict=True)
                _invalidate_model_caches(model)

                # 100% 500K Teacher-Verified Full-Scan Mining + 3 Same-Basin Specialists (m1b+m1c) + L36 Basin Gate + Clean 5G Simplex Block-Soup!
                init_b4_sd: Optional[Dict[str, torch.Tensor]] = anchor_sd if (dual_kd_active and n_steps == 0) else None
                # Plan-B.8.5 ([P0-TRAIN-B85-3]): Keep native v6_o4_clean B8 anchor INSIDE soup_pool_sds (only exclude legacy Order-1 B4!)
                soup_pool_sds: Dict[str, Dict[str, torch.Tensor]] = {} if (dual_kd_active and n_steps == 0 and dual_init_legacy_b4) else {anchor_name: anchor_sd}
                # Add best non-anchor EMA (if distinct) so Block-Soup can blend smooth EMA + sharp specialists!
                ema_ranked = sorted(
                    [(sc, nm) for nm, sc in m1a_cand_scores.items() if nm.startswith("m1a_ema_") and nm != anchor_name],
                    reverse=True,
                )
                if ema_ranked and not (dual_kd_active and n_steps == 0):
                    soup_pool_sds[ema_ranked[0][1]] = m1a_cands[ema_ranked[0][1]]
                run_specs = not bool(getattr(args, "skip_specialists", False))
                spec_steps_cfg = 1 if args.smoke_test else max(0, int(getattr(args, "specialist_steps", 1000)))
                m1a_aux_sds = {
                    "sub8": {k: v.detach().cpu().clone() for k, v in sub8_head.state_dict().items()},
                    "emb": {k: v.detach().cpu().clone() for k, v in aux_emb_proj.state_dict().items()},
                    "t1": {k: v.detach().cpu().clone() for k, v in aux_t1_head.state_dict().items()},
                }
            warm_qat_bank = pauc_bank_obj
            warm_qat_pr_q = promo_neg_q
            if (not resumed_m1_master) and run_specs and spec_steps_cfg > 0:
                if dual_kd_active and n_steps == 0 and device.type == "cuda":
                    import gc as _gc_m1
                    del opt
                    _gc_m1.collect()
                    torch.cuda.empty_cache()
                mined_w_map: Optional[Dict[str, np.ndarray]] = None
                if (not args.smoke_test) and (not dual_kd_active) and data_b.get("text_train_recs") and data_b.get("t_base_weights") is not None:
                    mined_w_map, mining_rep = _run_full_scan_hard_mining_v500(
                        model,
                        data_b["text_train_recs"],
                        data_b["t_base_weights"],
                        feature_cache=data_b.get("t_feat_cache"),
                        teacher_bridge=data_b.get("t_bridge"),
                        tokenizer_path=args.vocab_path,
                        charlm_path=args.charlm_path,
                        max_len=text_max_len,
                        engram_prime_mod=cfg.engram_prime_mod,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        batch_size=min(128, max(64, micro_bs)),
                        max_boost=2.0,
                        dual_b4_model=dual_b4_model,
                        dual_init_legacy_b4=dual_init_legacy_b4,
                    )
                    # Attach mined error masks onto BOTH `data_b["t_bridge"]` AND `ds_t_tr.teacher_bridge`
                    # (`TextCommentDatasetV500.__init__` shallow-copies `teacher_bridge` -> must update dataset dict too!)
                    ds_tr_for_mine = data_b.get("ds_t_tr")
                    if ds_tr_for_mine is not None and getattr(ds_tr_for_mine, "teacher_bridge", None) is None:
                        ds_tr_for_mine.teacher_bridge = {}
                    for _br_tgt in (data_b.get("t_bridge"), getattr(ds_tr_for_mine, "teacher_bridge", None)):
                        if isinstance(_br_tgt, dict):
                            for mk in ("mined_ai_fp", "mined_ai_fn", "mined_pr_fp"):
                                if mk in mined_w_map:
                                    _br_tgt[mk] = mined_w_map[mk]
                    print(f"[m1-mining] {mining_rep}", flush=True)

                if dual_kd_active:
                    spec_defs: List[Tuple[str, Dict[str, float], float, str]] = [
                        (
                            "S1_TailShield",
                            {
                                "pauc_batch_w": 0.38, "pauc_bank_w": 0.24, "ext_tail_w": 0.24,
                                "q3_w": 1.10, "hu_tail_w": 0.22, "hu_cap_w": 0.18, "mined_barrier_w": 0.25,
                                "kd_4t_w": 0.45, "con_w": 0.0, "gram_resim_w": 0.0,
                                "sub8_ce_w": 0.0, "sub8_rld_w": 0.0, "t1_w": 0.0,
                            },
                            0.10,
                            "composite",
                        ),
                    ]
                else:
                    spec_defs = [
                        (
                            "S1_TailShield",
                            {"pauc_batch_w": 0.38, "pauc_bank_w": 0.24, "ext_tail_w": 0.24, "q3_w": 0.70, "hu_tail_w": 0.24, "hu_cap_w": 0.15, "mined_barrier_w": 0.25},
                            0.22,
                            "composite",
                        ),
                    ]
                    if not args.smoke_test:
                        spec_defs.append(
                            ("S2_LongSpanA3", {"pauc_bank_w": 0.18, "span_w": 0.35, "jepa_w": 0.20, "rank_kd_w": 0.32}, 0.22, "s2_long_sel")
                        )
                        # Plan-B.8 ([P0-TRAIN-B8-4]): S3_PromoE1 moved unconditionally post-Soup on frozen soup_sd (35% pos labeled sampler, F6_u32_xor === 0!)
                ds_tr_ref = data_b.get("ds_t_tr")
                tr_recs_ref = data_b.get("text_train_recs") or []
                base_w_ref = data_b.get("t_base_weights")
                cool_start_st = int(spec_steps_cfg * 0.60)
                for sp_idx, (sp_name, sp_ov, sp_cf_w, sp_sel_key) in enumerate(spec_defs):
                    model.load_state_dict({k: v.to(device) for k, v in anchor_sd.items()}, strict=True)
                    _invalidate_model_caches(model)
                    sub8_head.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["sub8"].items()}, strict=True)
                    aux_emb_proj.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["emb"].items()}, strict=True)
                    aux_t1_head.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["t1"].items()}, strict=True)
                    is_promo_g4_only = (sp_name == "S3_PromoE1") and (not args.smoke_test)
                    saved_rg_sp: Dict[str, bool] = {n_p: p_p.requires_grad for n_p, p_p in model.named_parameters()}
                    if is_promo_g4_only:
                        # Plan-B.5: Freeze trunk + AI heads cleanly -> 100% G4_Promo (`b1_text.pr_*`, F6_u32_xor === 0!)
                        for n_p, p_p in model.named_parameters():
                            p_p.requires_grad_(n_p.startswith("b1_text.pr_"))
                    sp_cyc = t_train_cyc
                    owns_sp_cyc = False
                    if (not args.smoke_test) and ds_tr_ref is not None and base_w_ref is not None and len(tr_recs_ref) == base_w_ref.size:
                        if sp_name == "S1_TailShield" and (mined_w_map is not None or dual_kd_active):
                            w_sp = mined_w_map["ai"].copy() if (mined_w_map is not None) else base_w_ref.copy()
                            # Plan-B.7 (#904): Fast 0.3s static sampler when dual_kd_active (skips 808s mining; boosts 15..45c AI, >=260c AI, pos Promo!)
                            t_br_s1 = data_b.get("t_bridge") or {}
                            t_ai_s1 = t_br_s1.get("t_ai_4t") if isinstance(t_br_s1, Mapping) else None
                            for ri_s, rr_s in enumerate(tr_recs_ref):
                                orig_s = str(rr_s.get("eff_origin_6way") or rr_s.get("origin_6way") or rr_s.get("origin") or "")
                                if orig_s in ("Script-Plugin-Bot", "Automated-Script-Bot"):
                                    w_sp[ri_s] *= (2.5 if dual_kd_active else 3.5)
                                    continue
                                is_s_t2 = int(rr_s.get("is_soft_t2", 0) or 0) == 1 or str(rr_s.get("tier") or "") == "T2"
                                y_ai_s = int(rr_s.get("y_ai", -1) if rr_s.get("y_ai") is not None else -1)
                                txt_s1 = str(rr_s.get("text") or rr_s.get("raw_text") or "")
                                l_rs = len(txt_s1)
                                if int(rr_s.get("is_q3", 0) or 0) >= 1 and y_ai_s == 0:
                                    w_sp[ri_s] *= (3.0 if dual_kd_active else 2.0)
                                if dual_kd_active and mined_w_map is not None and "dual_disagree_neg" in mined_w_map:
                                    if ri_s < len(mined_w_map["dual_disagree_neg"]) and int(mined_w_map["dual_disagree_neg"][ri_s]) >= 1:
                                        w_sp[ri_s] *= 3.50
                                if (not is_s_t2) and y_ai_s == 0 and l_rs >= 8:
                                    n_vis_s1 = sum(1 for c_s in txt_s1 if not c_s.isspace())
                                    n_han_s1 = sum(1 for c_s in txt_s1 if (0x4E00 <= ord(c_s) <= 0x9FFF) or (0x3400 <= ord(c_s) <= 0x4DBF))
                                    if float(n_han_s1) / float(max(1, n_vis_s1)) < 0.65:
                                        if t_ai_s1 is None or (ri_s < len(t_ai_s1) and float(t_ai_s1[ri_s]) < 0.25):
                                            w_sp[ri_s] *= (2.0 if dual_kd_active else 2.50)
                                if (not is_s_t2) and y_ai_s in (0, 1) and (15 <= l_rs <= (55 if dual_kd_active else 45)):
                                    if y_ai_s == 0:
                                        if t_ai_s1 is None or (ri_s < len(t_ai_s1) and float(t_ai_s1[ri_s]) < 0.35):
                                            w_sp[ri_s] *= 1.80
                                    elif l_rs <= 45:
                                        if t_ai_s1 is None or (ri_s < len(t_ai_s1) and float(t_ai_s1[ri_s]) > -0.35):
                                            w_sp[ri_s] *= (1.60 if dual_kd_active else 1.80)
                                if dual_kd_active and (not is_s_t2) and y_ai_s == 1 and l_rs >= 260:
                                    w_sp[ri_s] *= 1.80
                                if dual_kd_active:
                                    hp_s1 = float(rr_s.get("has_pr", 1.0) if rr_s.get("has_pr") is not None else 1.0)
                                    yp_s1_v = rr_s.get("y_pr") if rr_s.get("y_pr") is not None else rr_s.get("y_promo")
                                    if hp_s1 > 0.5 and yp_s1_v is not None and float(yp_s1_v) >= 0.5:
                                        w_sp[ri_s] *= 1.35
                            w_sp = _renorm_class_mass_56_36_8_v500(w_sp, tr_recs_ref)
                        elif sp_name == "S3_PromoE1":
                            w_sp = mined_w_map["pr"].copy() if (mined_w_map is not None and "pr" in mined_w_map) else base_w_ref.copy()
                            # Plan-B.7 ([P0-TRAIN-C1]): Works even when mined_w_map is None! Zero unlabeled, boost Q4 brand/tech HN 1.8x, 35% pos mass!
                            t_br_s3 = data_b.get("t_bridge") or {}
                            t_pr_s3 = t_br_s3.get("t_pr_4t") if isinstance(t_br_s3, Mapping) else None
                            pr_pos_idx: List[int] = []
                            pr_unlab_idx: List[int] = []
                            for ri_s, rr_s in enumerate(tr_recs_ref):
                                hp_s = float(rr_s.get("has_pr", 1.0) if rr_s.get("has_pr") is not None else 1.0)
                                yp_v = rr_s.get("y_pr") if rr_s.get("y_pr") is not None else rr_s.get("y_promo")
                                yp_f = float(yp_v) if yp_v is not None else -1.0
                                if hp_s <= 0.5 or yp_f < 0.0:
                                    pr_unlab_idx.append(ri_s)
                                elif yp_f >= 0.5:
                                    pr_pos_idx.append(ri_s)
                                elif t_pr_s3 is not None and ri_s < len(t_pr_s3) and float(t_pr_s3[ri_s]) > -0.8:
                                    w_sp[ri_s] *= 1.80
                            if pr_unlab_idx and len(pr_unlab_idx) < len(tr_recs_ref):
                                w_sp[pr_unlab_idx] = 0.0
                            if pr_pos_idx:
                                pos_sum = float(w_sp[pr_pos_idx].sum())
                                neg_sum = max(1e-9, float(w_sp.sum()) - pos_sum)
                                if pos_sum > 1e-9:
                                    w_sp[pr_pos_idx] *= (0.35 / 0.65) * (neg_sum / pos_sum)
                            if int((w_sp > 0).sum()) < 100:
                                w_sp = base_w_ref.copy()
                        elif sp_name == "S2_LongSpanA3":
                            w_sp = base_w_ref.copy()
                            # Plan-B.5: AI-only >=260c 2.6x vs HU >=260c 1.35x (fixes 3.48:1 HU:AI long-comment skew!)
                            for ri_s, rr_s in enumerate(tr_recs_ref):
                                l_rs = len(str(rr_s.get("text") or rr_s.get("raw_text") or ""))
                                if l_rs >= 260:
                                    if int(rr_s.get("y_ai", 0) or 0) >= 1:
                                        w_sp[ri_s] *= 2.60
                                    else:
                                        w_sp[ri_s] *= 1.35
                                elif l_rs >= 200:
                                    w_sp[ri_s] *= 1.25
                            w_sp = _renorm_class_mass_56_36_8_v500(w_sp, tr_recs_ref)
                        else:
                            w_sp = base_w_ref.copy()
                        sp_gen = torch.Generator().manual_seed(int(args.seed) + 700 + sp_idx)
                        sp_samp = WeightedRandomSampler(torch.from_numpy(w_sp), num_samples=len(tr_recs_ref), replacement=True, generator=sp_gen)
                        sp_nw = min(2, max(0, int(args.num_workers)))
                        sp_cyc = _CyclicLoaderV500(DataLoader(
                            ds_tr_ref, batch_size=micro_bs, sampler=sp_samp, shuffle=False,
                            num_workers=sp_nw, pin_memory=torch.cuda.is_available(), collate_fn=collate_text_v500,
                            persistent_workers=False,
                        ))
                        owns_sp_cyc = True
                    # Plan-B.8.5 ([P0-TRAIN-B85-3]): Same-basin dual-KD schedule (4.5e-5 -> 2.5e-6, 1.5x side/1.8x pr, light L2-SP=1e-5 to B8!)
                    if dual_kd_active:
                        sp_lr = min(4.5e-5, max(1.0e-5, float(args.lr)))
                        sp_min_lr = 1.5e-6 if dual_init_legacy_b4 else 2.5e-6
                        if dual_init_legacy_b4:
                            dual_lr_mults = [
                                ("b1_text.tok_side_", 2.0),
                                ("b1_text.ai_span_holo.side_proj", 2.0),
                                ("b1_text.ai_depth_router", 2.0),
                                ("b1_text.ai_cadence", 2.0),
                                ("b1_text.pr_", 2.0),
                                ("b1_text.ai_", 1.5),
                                ("b1_text.word_", 0.5),
                                ("b0_r0.engram", 0.5),
                            ]
                        else:
                            dual_lr_mults = [
                                ("b1_text.tok_side_", 1.5),
                                ("b1_text.ai_span_holo.side_proj", 1.5),
                                ("b1_text.ai_depth_router", 1.5),
                                ("b1_text.ai_cadence", 1.5),
                                ("b1_text.pr_", 1.8),
                                ("b1_text.ai_", 1.5),
                                ("b1_text.word_", 0.80),
                                ("b0_r0.engram", 0.70),
                            ]
                    else:
                        sp_lr = 6.0e-5 if is_promo_g4_only else min(2.0e-5, max(1.2e-5, float(args.lr) * 0.60))
                        sp_min_lr = 5.0e-6 if is_promo_g4_only else max(1.5e-6, sp_lr * 0.075)
                        dual_lr_mults = []
                    sp_opt, _ = build_decay_aware_optimizer_v500(
                        model, peak_lr=sp_lr, weight_decay=0.01, betas=(0.9, 0.98),
                        lr_multipliers=(dual_lr_mults if dual_kd_active else ([] if is_promo_g4_only else m1_lr_mults)),
                        wd_overrides=m1_wd_ov,
                    )
                    if (not is_promo_g4_only) and (not dual_kd_active):
                        sp_opt.add_param_group({
                            "params": list(sub8_head.parameters()) + list(aux_emb_proj.parameters()) + list(aux_t1_head.parameters()),
                            "lr": sp_lr * 1.6, "base_lr": sp_lr * 1.6, "weight_decay": 0.0, "group_tag": "head",
                        })
                    sp_l2 = (
                        _build_l2sp_anchors(model, [("b1_text.pr_", 1e-5)], exclude_substrings=(".lora_",))
                        if is_promo_g4_only
                        else (
                            (
                                []
                                if dual_init_legacy_b4
                                else _build_l2sp_anchors(model, [("b1_text.", 1.0e-5), ("b0_r0.engram", 5.0e-6)], exclude_substrings=(".lora_",))
                            )
                            if dual_kd_active
                            else _build_l2sp_anchors(model, [("b1_text.", 4e-5), ("b0_r0.engram", 1.5e-5)], exclude_substrings=(".lora_",))
                        )
                    )
                    w_sp_st = min(120, max(1, spec_steps_cfg // 20)) if dual_kd_active else min(80, max(1, spec_steps_cfg // 20))
                    dc_sp_st = max(1, spec_steps_cfg - w_sp_st)
                    wsd_sp = WsdLrScheduleV500(sp_lr, sp_min_lr, w_sp_st, 0, dc_sp_st, decay_kind="cosine")
                    sp_bank_obj = _tl.VramHardNegBankPaucV320(
                        device=device, bank_cap=m1_bank_cap, margin=1.5, neg_margin=0.5, top_q=0.01,
                        min_fill=16 if args.smoke_test else 512, hard_neg_topk_frac=0.25,
                        tau_clamp=(-4.0, 5.0), read_before_push=True,
                    )
                    # Warm-load m1a's populated pAUC hard-negative bank via state_dict() (never reset empty!)
                    sp_bank_obj.load_state_dict(pauc_bank_obj.state_dict())
                    sp_pr_q = promo_neg_q.clone()
                    if args.smoke_test:
                        sp_eval_steps: Set[int] = {spec_steps_cfg}
                    elif dual_kd_active:
                        ev_stride = max(100, min(int(getattr(args, "eval_every", 300) or 300), max(250, spec_steps_cfg // 8)))
                        sp_eval_steps = {st_e for st_e in range(ev_stride, spec_steps_cfg + 1, ev_stride)} | {spec_steps_cfg}
                    else:
                        sp_eval_steps = {
                            st_e for st_e in (spec_steps_cfg // 2, (3 * spec_steps_cfg) // 4, spec_steps_cfg) if st_e >= 150
                        } or {spec_steps_cfg}
                    best_sp_score = float("-inf")
                    best_sp_sd: Optional[Dict[str, torch.Tensor]] = None
                    best_sp_m: Optional[Dict[str, float]] = None
                    best_sp_step = spec_steps_cfg
                    s1_snap_steps: Set[int] = (
                        {int(round(spec_steps_cfg * 0.60)), int(round(spec_steps_cfg * 0.80))}
                        if (dual_kd_active and sp_name == "S1_TailShield" and (not args.smoke_test) and spec_steps_cfg >= 600)
                        else set()
                    )
                    s1_mid_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
                    s1_ema_start = int(round(spec_steps_cfg * 0.40))
                    s1_ema_decay = 0.995
                    s1_ema_n = 0
                    s1_ema_buf: Dict[str, torch.Tensor] = {}
                    s1_ema_params: List[Tuple[str, nn.Parameter]] = (
                        [(k_e, p_e) for k_e, p_e in model.named_parameters() if p_e.requires_grad and p_e.is_floating_point()]
                        if (dual_kd_active and sp_name == "S1_TailShield" and (not args.smoke_test))
                        else []
                    )
                    if dual_kd_active:
                        model.eval()
                        if hasattr(model, "b1_text"):
                            model.b1_text.engram_drop_p = 0.0
                        sub8_head.eval()
                        aux_emb_proj.eval()
                        aux_t1_head.eval()
                    else:
                        model.train()
                        if hasattr(model, "b1_text"):
                            model.b1_text.engram_drop_p = 0.05
                        sub8_head.train()
                        aux_emb_proj.train()
                        aux_t1_head.train()
                    try:
                        for st_i in range(1, spec_steps_cfg + 1):
                            in_cooldown = (not args.smoke_test) and (st_i > cool_start_st)
                            if ds_tr_ref is not None and hasattr(ds_tr_ref, "_hah_splice_p_buf") and (not args.smoke_test):
                                if dual_kd_active:
                                    ds_tr_ref._hah_splice_p_buf.fill_(0.0)
                                elif sp_name == "S2_LongSpanA3":
                                    ds_tr_ref._hah_splice_p_buf.fill_(0.0 if st_i > int(spec_steps_cfg * 0.78) else 0.12)
                                else:
                                    ds_tr_ref._hah_splice_p_buf.fill_(0.0 if in_cooldown else 0.10)
                            ov_cur = dict(sp_ov)
                            eff_cf_w = (0.0 if dual_init_legacy_b4 else 0.10) if dual_kd_active else ((sp_cf_w if is_promo_g4_only else (0.5 * sp_cf_w)) if in_cooldown else sp_cf_w)
                            eff_k_e1 = 0 if dual_kd_active else (k_e1_cool if in_cooldown else k_e1_m1a)
                            if in_cooldown and (not is_promo_g4_only):
                                # Plan-B.5: keep kd_4t_w=0.45 + hu_cap_w=0.14 + pauc_bank_w=0.18 + 0.5x CF to prevent tail creep!
                                ov_cur["kd_4t_w"] = 0.45
                                ov_cur["pauc_bank_w"] = 0.18
                                ov_cur["hu_cap_w"] = max(0.14, float(ov_cur.get("hu_cap_w", 0.12)))
                                ov_cur["con_w"] = 0.0
                                ov_cur["gram_resim_w"] = 0.0
                                ov_cur["sub8_ce_w"] = 0.0
                                ov_cur["sub8_rld_w"] = 0.0
                                ov_cur["t1_w"] = 0.0
                                ov_cur["span_w"] = 0.16 if sp_name == "S2_LongSpanA3" else 0.0
                                ov_cur["jepa_w"] = 0.10 if sp_name == "S2_LongSpanA3" else 0.0
                                ov_cur["rank_kd_w"] = float(ov_cur.get("rank_kd_w", 0.24)) * 0.75
                                ov_cur["ext_tail_w"] = max(0.16, float(ov_cur.get("ext_tail_w", 0.16)))
                            _set_optimizer_lr_ratio(sp_opt, wsd_sp.lr_at(st_i) / max(sp_lr, 1e-12))
                            sp_opt.zero_grad(set_to_none=True)
                            for ga_i in range(m1_grad_accum):
                                tb = sp_cyc.next_batch()
                                t_ids_c, t_msk_c, eg_c, ts20_c, sp_c = _trim_text_batch_leff_v500(
                                    tb["token_ids"], tb["attn_mask"], tb["eg_ids"], tb["tok_side20"], tb.get("span_mask")
                                )
                                t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
                                t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
                                eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
                                ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
                                tb_l = dict(tb)
                                tb_l["attn_mask"] = t_msk_c
                                if sp_c is not None:
                                    tb_l["span_mask"] = sp_c
                                eff_k_e1_cur = ((8 if dual_init_legacy_b4 else 16) if (dual_kd_active and (not args.smoke_test) and (st_i % 2 == 0) and (ga_i == 0)) else eff_k_e1)
                                if eff_k_e1_cur > 0:
                                    e1_idx = _select_stratified_e1_indices_v500(tb, eff_k_e1_cur)
                                    e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                                        tb, tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                                        engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng, device=device, sub_idx=e1_idx,
                                    )
                                else:
                                    e1_idx = None
                                    e_ids = e_msk = e_eg = e_ts20 = None
                                out_b4_sp = out_b6_sp = None
                                if dual_kd_active and dual_b4_model is not None and dual_b6_model is not None:
                                    with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                        out_b4_sp = dual_b4_model.forward_text(
                                            t_ids, t_msk, eg,
                                            _ts20_for_dual_init_v500(ts20, t_msk, legacy_b4=dual_init_legacy_b4),
                                            return_features=True,
                                        )
                                        out_b6_sp = dual_b6_model.forward_text(
                                            t_ids, t_msk, eg,
                                            _adapt_ts20_to_b6_schema_v500(ts20, t_msk, tb_l.get("b6_g9_ch48")),
                                            return_features=True,
                                        )
                                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                    out = model.forward_text(t_ids, t_msk, eg, ts20, return_features=True)
                                    if dual_kd_active and out_b4_sp is not None and out_b6_sp is not None:
                                        # Plan-B.8.5 (#928-#932): Asymmetric 8T-gated Dual-Basin KD + 0.12*pauc_bank + 0.06*feat_cos + 0.50*B8+0.50*B6 Promo!
                                        loss_s = _compute_dual_basin_kd_loss_v500(
                                            out, out_b4_sp, out_b6_sp, tb_l,
                                            include_gt_q3=True, include_pr_kd=(not freeze_promo_g4),
                                            pauc_bank=(None if dual_init_legacy_b4 else sp_bank_obj),
                                            pauc_bank_w=(0.0 if dual_init_legacy_b4 else 0.12),
                                            blend_pr_b4=(not dual_init_legacy_b4),
                                            feat_cos_w=(0.0 if dual_init_legacy_b4 else 0.06),
                                        )
                                    else:
                                        out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20) if (eff_k_e1_cur > 0) else None
                                        use_sp_aux = (not is_promo_g4_only) and (not dual_kd_active)
                                        s8_lg = sub8_head(out["h_last_pool"].float()) if (use_sp_aux and "h_last_pool" in out) else None
                                        a_emb = aux_emb_proj(out["h_last_pool"].float()) if (use_sp_aux and "h_last_pool" in out) else None
                                        a_t1 = aux_t1_head(out["h_t1_pool"].float()) if (use_sp_aux and "h_t1_pool" in out) else None
                                        loss_s, _ = _compute_text_loss_v500(
                                            out, tb_l, pauc_bank=sp_bank_obj, pauc_w=0.30, e1_out=out_e1, e1_w=(0.20 if out_e1 is not None else 0.0), e1_sub_idx=e1_idx,
                                            st_temp=st_temp, sub8_logits=s8_lg, aux_emb128=a_emb, aux_t1_logits=a_t1,
                                            promo_neg_queue=sp_pr_q, loss_overrides=ov_cur,
                                        )
                                    loss_s_sc = loss_s / float(m1_grad_accum)
                                    if dual_kd_active and eff_k_e1_cur > 0 and e1_idx is not None and e_ids is not None:
                                        # Plan-B.7 (#904): Throttled detached real E1 (`+27s`, 0 teacher E1 forwards, 0 logit-bias shift!)
                                        out_e1_d = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
                                        e_idx_t = e1_idx.to(device, dtype=torch.long)
                                        pa_b_d = F.softmax(out["logit_ai_3"][e_idx_t].detach().float(), dim=-1).clamp_min(1e-7)
                                        pa_e1_d = F.softmax(out_e1_d["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
                                        l_e1_s1 = _fp32_jsd_3c(pa_b_d, pa_e1_d).mean() + 0.20 * F.smooth_l1_loss(
                                            out_e1_d["z_ai"].float(), out["z_ai"][e_idx_t].detach().float(), beta=0.3
                                        )
                                        if (not freeze_promo_g4) and ("logit_pr_3" in out) and ("logit_pr_3" in out_e1_d):
                                            pp_b_d = F.softmax(out["logit_pr_3"][e_idx_t].detach().float(), dim=-1).clamp_min(1e-7)
                                            pp_e1_d = F.softmax(out_e1_d["logit_pr_3"].float(), dim=-1).clamp_min(1e-7)
                                            l_e1_s1 = l_e1_s1 + 0.50 * (
                                                _fp32_jsd_3c(pp_b_d, pp_e1_d).mean()
                                                + 0.20 * F.smooth_l1_loss(out_e1_d["z_pr"].float(), out["z_pr"][e_idx_t].detach().float(), beta=0.3)
                                            )
                                        loss_s_sc = loss_s_sc + 0.15 * l_e1_s1
                                    if t_cf_cyc is not None and eff_cf_w > 0.0 and ga_i == 0:
                                        loss_s_sc = loss_s_sc + eff_cf_w * _compute_cf_pair_loss_v500(model, t_cf_cyc.next_batch(), device, margin_ai=2.2, margin_pr=1.5)
                                    if sp_l2 and ga_i == 0:
                                        loss_s_sc = loss_s_sc + _compute_l2sp_loss(sp_l2, device)
                                (scaler.scale(loss_s_sc) if scaler else loss_s_sc).backward()
                            _optimizer_step_with_guards(model, sp_opt, scaler=scaler, qat_spans=qat_spans)
                            if s1_ema_params and st_i >= s1_ema_start:
                                with torch.no_grad():
                                    s1_ema_n += 1
                                    if s1_ema_n == 1:
                                        for k_e, p_e in s1_ema_params:
                                            s1_ema_buf[k_e] = p_e.detach().float().mul(1.0 - s1_ema_decay)
                                    else:
                                        for k_e, p_e in s1_ema_params:
                                            s1_ema_buf[k_e].mul_(s1_ema_decay).add_(p_e.detach().float(), alpha=(1.0 - s1_ema_decay))
                            if st_i in s1_snap_steps:
                                s1_mid_snaps[st_i] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            if st_i in sp_eval_steps:
                                m_ev_s = _eval_text_fit_metrics(model, t_cal_eval, device)
                                sc_ev_s = float(m_ev_s[sp_sel_key])
                                if dual_kd_active:
                                    # Measure exact cal_fit convergence to z_pgeo(B4, B6) target!
                                    _mae_d = _corr_d = 0.0
                                    if dual_b4_model is not None and dual_b6_model is not None:
                                        _zs_l, _ze_l = [], []
                                        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                            for _tc in t_cal_eval:
                                                _ti, _tm, _eg, _ts, _ = _trim_text_batch_leff_v500(
                                                    _tc["token_ids"], _tc["attn_mask"], _tc["eg_ids"], _tc["tok_side20"]
                                                )
                                                _ti = _ti.to(device, dtype=torch.int32, non_blocking=True)
                                                _tm = _tm.to(device, dtype=torch.float32, non_blocking=True)
                                                _eg = _eg.to(device, dtype=torch.int32, non_blocking=True)
                                                _ts = _ts.to(device, dtype=torch.float32, non_blocking=True)
                                                _zs_l.append(model.forward_text(_ti, _tm, _eg, _ts)["z_ai"].float().cpu().numpy())
                                                _zb4_c = dual_b4_model.forward_text(
                                                    _ti, _tm, _eg, _ts20_for_dual_init_v500(_ts, _tm, legacy_b4=dual_init_legacy_b4)
                                                )["z_ai"].float()
                                                _zb6_c = dual_b6_model.forward_text(
                                                    _ti, _tm, _eg, _adapt_ts20_to_b6_schema_v500(_ts, _tm, _tc.get("b6_g9_ch48"))
                                                )["z_ai"].float()
                                                _ze_l.append(_pgeo_logit_v500(_zb4_c, _zb6_c).cpu().numpy())
                                        _zsa = np.concatenate(_zs_l); _zea = np.concatenate(_ze_l)
                                        _mae_d = float(np.mean(np.abs(_zsa - _zea)))
                                        _corr_d = float(np.corrcoef(_zsa, _zea)[0, 1]) if _zsa.size > 2 else 0.0
                                    print(
                                        f"[m1:dual_kd@{st_i}/{spec_steps_cfg}] comp={m_ev_s['composite']:.5f} "
                                        f"(auc={m_ev_s['ai_auroc']:.5f}, ap={m_ev_s['ai_ap']:.5f}, "
                                        f"r02={m_ev_s.get('r_at_02pct_fpr',0):.4f}, r05={m_ev_s['r_at_05pct_fpr']:.4f}, "
                                        f"s15={m_ev_s.get('short15_45_r05',0):.4f}, mid={m_ev_s.get('mid120_300_r05',0):.4f}, "
                                        f"r1={m_ev_s['r_at_1pct_fpr']:.4f}, L300={m_ev_s['long300_r1']:.4f}, "
                                        f"prAP={m_ev_s['promo_ap']:.4f}, selPr={m_ev_s['sel_promo']:.4f}, "
                                        f"q3FPR={m_ev_s['q3_dedup_fpr']:.4f}, q3top={m_ev_s.get('q3_top1_over_thr05',0):.2f}, "
                                        f"mae_pgeo={_mae_d:.3f}, corr_pgeo={_corr_d:.5f})",
                                        flush=True,
                                    )
                                _min_best_st = 1 if (args.smoke_test or not dual_kd_active) else max(1, spec_steps_cfg // 2)
                                if (st_i >= _min_best_st) and (sc_ev_s > best_sp_score):
                                    best_sp_score = sc_ev_s
                                    best_sp_step = st_i
                                    best_sp_m = m_ev_s
                                    best_sp_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                                if dual_kd_active:
                                    model.eval()
                                else:
                                    model.train()
                                    sub8_head.train()
                                    aux_emb_proj.train()
                                    aux_t1_head.train()
                    finally:
                        if is_promo_g4_only:
                            for n_p, p_p in model.named_parameters():
                                p_p.requires_grad_(saved_rg_sp.get(n_p, p_p.requires_grad))
                    del sp_l2
                    if owns_sp_cyc:
                        del sp_cyc
                    if sp_name == "S1_TailShield":
                        # Keep S1's warm populated pAUC bank & Promo queue alive for m1d eval-mode QAT!
                        warm_qat_bank = sp_bank_obj
                        warm_qat_pr_q = sp_pr_q
                    last_sp_sd = (
                        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        if (dual_kd_active and best_sp_step != spec_steps_cfg)
                        else None
                    )
                    sp_sd = best_sp_sd if best_sp_sd is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    sp_m = best_sp_m if best_sp_m is not None else _eval_text_fit_metrics(model, t_cal_eval, device)
                    l36_chk = _check_l36_same_basin_v500(
                        model, anchor_sd, sp_sd, anchor_sel, float(sp_m["composite"]), t_cal_eval, device
                    )
                    l36_rep[sp_name] = {
                        **l36_chk,
                        "best_step": best_sp_step,
                        "sel_key": sp_sel_key,
                        "cand_sel": sp_m["composite"],
                        "cand_s2_long_sel": sp_m.get("s2_long_sel", 0.0),
                        "cand_sel_promo": sp_m["sel_promo"],
                    }
                    admit_sp = bool(l36_chk["passed"] or args.smoke_test or (dual_kd_active and float(sp_m["composite"]) >= anchor_sel))
                    if dual_kd_active and sp_name == "S1_TailShield":
                        # [P0-NEON-5] Pure converged late-basin pool ONLY (ZERO raw B4 or raw B6 init in soup_pool_sds!)
                        soup_pool_sds["S1_best"] = sp_sd
                        for _st_m, _sd_m in sorted(s1_mid_snaps.items()):
                            if _st_m != best_sp_step:
                                soup_pool_sds[f"S1_st{_st_m}"] = _sd_m
                        if last_sp_sd is not None:
                            soup_pool_sds[f"S1_st{spec_steps_cfg}"] = last_sp_sd
                        if s1_ema_n > 0 and s1_ema_buf:
                            _bc_ema = 1.0 / max(1e-6, 1.0 - (s1_ema_decay ** s1_ema_n))
                            _ema_sd = {k: v.clone() for k, v in sp_sd.items()}
                            for k_e, v_e in s1_ema_buf.items():
                                if k_e in _ema_sd:
                                    _ema_sd[k_e] = (v_e * _bc_ema).detach().cpu().to(dtype=_ema_sd[k_e].dtype)
                            soup_pool_sds["S1_ema"] = _ema_sd
                            del s1_ema_buf
                        if dual_init_legacy_b4 or (float(sp_m["composite"]) >= anchor_sel):
                            anchor_sd = sp_sd
                            anchor_sel = float(sp_m["composite"])
                    else:
                        if admit_sp:
                            soup_pool_sds[sp_name] = sp_sd
                        if last_sp_sd is not None and admit_sp:
                            soup_pool_sds[f"{sp_name}_last"] = last_sp_sd
                        if dual_kd_active and float(sp_m["composite"]) > anchor_sel:
                            anchor_sd = sp_sd
                            anchor_sel = float(sp_m["composite"])
                    if not args.smoke_test:
                        print(f"[m1:{sp_name}@{best_sp_step}] sel={sp_m['composite']:.5f} L300={sp_m['long300_r1']:.4f} promo={sp_m['sel_promo']:.5f} L36={l36_chk}", flush=True)

            # Native 5-Group Full-Simplex Orthogonal Block-Soup (`G4_Promo` FIRST -> F6===0!) -> pure FP16 `m1_fp16_master.pt`
            if not resumed_m1_master:
                soup_sd, soup_rep = _run_5group_block_soup_v500(
                    model, anchor_sd, soup_pool_sds, t_cal_eval, device,
                    fast_smoke=bool(args.smoke_test),
                    ties_ref_sd=init_b4_sd,
                    allow_solo=bool(dual_kd_active),
                )
                # Plan-B.8 ([P0-TRAIN-B8-4]): Post-Soup 800-st Frozen-Trunk `S3_PromoE1` runs unconditionally (G4_Promo ONLY -> F6_u32_xor === 0!)
                if (not freeze_promo_g4) and (not args.smoke_test):
                    post_soup_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                    best_s3_sel_pr = float(post_soup_m["sel_promo"])
                    best_s3_m = dict(post_soup_m)
                    best_s3_g4: Dict[str, torch.Tensor] = {
                        k_p: v_p.detach().cpu().clone()
                        for k_p, v_p in model.state_dict().items()
                        if _block_soup_group_of_key_v500(k_p) == "G4_Promo"
                    }
                    saved_rg_s3: Dict[str, bool] = {n_p: p_p.requires_grad for n_p, p_p in model.named_parameters()}
                    for n_p, p_p in model.named_parameters():
                        p_p.requires_grad_(n_p.startswith("b1_text.pr_"))
                    s3_steps = 800
                    s3_lr = 6.5e-5
                    s3_min_lr = 4.0e-6
                    s3_opt, _ = build_decay_aware_optimizer_v500(
                        model, peak_lr=s3_lr, weight_decay=0.01, betas=(0.9, 0.98), wd_overrides=m1_wd_ov,
                    )
                    s3_wsd = WsdLrScheduleV500(s3_lr, s3_min_lr, 40, 0, max(1, s3_steps - 40), decay_kind="cosine")
                    s3_cyc = t_train_cyc
                    owns_s3_cyc = False
                    ds_tr_s3 = data_b.get("ds_t_tr")
                    tr_recs_s3 = data_b.get("text_train_recs") or []
                    base_w_s3 = data_b.get("t_base_weights")
                    if ds_tr_s3 is not None and base_w_s3 is not None and len(tr_recs_s3) == base_w_s3.size:
                        w_s3 = base_w_s3.copy()
                        t_br_s3 = data_b.get("t_bridge") or {}
                        t_pr_s3 = t_br_s3.get("t_pr_4t") if isinstance(t_br_s3, Mapping) else None
                        pr_pos_s3: List[int] = []
                        pr_unlab_s3: List[int] = []
                        for ri_s, rr_s in enumerate(tr_recs_s3):
                            hp_s = float(rr_s.get("has_pr", 1.0) if rr_s.get("has_pr") is not None else 1.0)
                            yp_v = rr_s.get("y_pr") if rr_s.get("y_pr") is not None else rr_s.get("y_promo")
                            yp_f = float(yp_v) if yp_v is not None else -1.0
                            if hp_s <= 0.5 or yp_f < 0.0:
                                pr_unlab_s3.append(ri_s)
                            elif yp_f >= 0.5:
                                pr_pos_s3.append(ri_s)
                            elif t_pr_s3 is not None and ri_s < len(t_pr_s3) and float(t_pr_s3[ri_s]) > -0.8:
                                w_s3[ri_s] *= 1.80
                        if pr_unlab_s3 and len(pr_unlab_s3) < len(tr_recs_s3):
                            w_s3[pr_unlab_s3] = 0.0
                        if pr_pos_s3:
                            pos_sum_s3 = float(w_s3[pr_pos_s3].sum())
                            neg_sum_s3 = max(1e-9, float(w_s3.sum()) - pos_sum_s3)
                            if pos_sum_s3 > 1e-9:
                                w_s3[pr_pos_s3] *= (0.35 / 0.65) * (neg_sum_s3 / pos_sum_s3)
                        if int((w_s3 > 0).sum()) < 100:
                            w_s3 = base_w_s3.copy()
                        s3_gen = torch.Generator().manual_seed(int(args.seed) + 799)
                        s3_samp = WeightedRandomSampler(torch.from_numpy(w_s3), num_samples=len(tr_recs_s3), replacement=True, generator=s3_gen)
                        s3_nw = min(2, max(0, int(args.num_workers)))
                        s3_cyc = _CyclicLoaderV500(DataLoader(
                            ds_tr_s3, batch_size=micro_bs, sampler=s3_samp, shuffle=False,
                            num_workers=s3_nw, pin_memory=torch.cuda.is_available(), collate_fn=collate_text_v500,
                            persistent_workers=False,
                        ))
                        owns_s3_cyc = True
                    s3_pr_q = warm_qat_pr_q.clone()
                    s3_ov = {
                        "pauc_batch_w": 0.0, "pauc_bank_w": 0.0, "ext_tail_w": 0.0,
                        "q3_w": 0.0, "hu_tail_w": 0.0, "hu_cap_w": 0.0, "rank_kd_w": 0.0,
                        "span_w": 0.0, "jepa_w": 0.0, "hsic_w": 0.0, "con_w": 0.0,
                        "gram_resim_w": 0.0, "sub8_ce_w": 0.0, "sub8_rld_w": 0.0, "t1_w": 0.0,
                        "pr_w": 1.80, "kd_4t_w": 0.55, "pr_pauc_w": 0.48, "pr_rkd_w": 0.36, "pr_hn_cap_w": 0.24,
                    }
                    model.eval()
                    if hasattr(model, "b1_text"):
                        model.b1_text.engram_drop_p = 0.0
                    s3_best_step = 0
                    try:
                        for st_s3 in range(1, s3_steps + 1):
                            _set_optimizer_lr_ratio(s3_opt, s3_wsd.lr_at(st_s3) / max(s3_lr, 1e-12))
                            s3_opt.zero_grad(set_to_none=True)
                            for ga_i in range(m1_grad_accum):
                                tb_s3 = s3_cyc.next_batch()
                                ti_c, tm_c, eg_c, ts_c, _ = _trim_text_batch_leff_v500(
                                    tb_s3["token_ids"], tb_s3["attn_mask"], tb_s3["eg_ids"], tb_s3["tok_side20"]
                                )
                                ti_3 = ti_c.to(device, dtype=torch.int32, non_blocking=True)
                                tm_3 = tm_c.to(device, dtype=torch.float32, non_blocking=True)
                                eg_3 = eg_c.to(device, dtype=torch.int32, non_blocking=True)
                                ts_3 = ts_c.to(device, dtype=torch.float32, non_blocking=True)
                                tb_3l = dict(tb_s3)
                                tb_3l["attn_mask"] = tm_c
                                out_b4_3 = None
                                out_b6_3 = None
                                if dual_b6_model is not None:
                                    with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                        if dual_b4_model is not None and (not dual_init_legacy_b4):
                                            out_b4_3 = dual_b4_model.forward_text(ti_3, tm_3, eg_3, ts_3)
                                        out_b6_3 = dual_b6_model.forward_text(
                                            ti_3, tm_3, eg_3,
                                            _adapt_ts20_to_b6_schema_v500(ts_3, tm_3, tb_3l.get("b6_g9_ch48")),
                                        )
                                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                                    out_3 = model.forward_text(ti_3, tm_3, eg_3, ts_3)
                                    l_pr_task_3, _ = _compute_text_loss_v500(
                                        out_3, tb_3l, pauc_bank=None, pauc_w=0.0, e1_out=None, e1_w=0.0,
                                        st_temp=st_temp, promo_neg_queue=s3_pr_q, loss_overrides=s3_ov,
                                    )
                                    if out_b6_3 is not None:
                                        z_pr_3t = (
                                            0.50 * out_b4_3["z_pr"].detach().float() + 0.50 * out_b6_3["z_pr"].detach().float()
                                            if out_b4_3 is not None
                                            else out_b6_3["z_pr"].detach().float()
                                        )
                                        l_pr_b6_3 = F.smooth_l1_loss(out_3["z_pr"].float(), z_pr_3t, beta=0.4)
                                        if "logit_pr_3" in out_3 and "logit_pr_3" in out_b6_3:
                                            lg3_pr_3t = (
                                                0.50 * out_b4_3["logit_pr_3"].detach().float() + 0.50 * out_b6_3["logit_pr_3"].detach().float()
                                                if (out_b4_3 is not None and "logit_pr_3" in out_b4_3)
                                                else out_b6_3["logit_pr_3"].detach().float()
                                            )
                                            l_pr_b6_3 = l_pr_b6_3 + 0.35 * (
                                                _fp32_xlogy_kl(
                                                    F.softmax(lg3_pr_3t / 1.5, dim=-1),
                                                    F.log_softmax(out_3["logit_pr_3"].float() / 1.5, dim=-1),
                                                ).mean()
                                                * 2.25
                                            )
                                        loss_s3 = (0.50 * l_pr_b6_3 + 0.50 * l_pr_task_3) / float(m1_grad_accum)
                                    else:
                                        loss_s3 = l_pr_task_3 / float(m1_grad_accum)
                                    if t_cf_cyc is not None and ga_i == 0:
                                        loss_s3 = loss_s3 + 0.20 * _compute_cf_pair_loss_v500(
                                            model, t_cf_cyc.next_batch(), device, margin_ai=2.2, margin_pr=1.5, promo_only=True,
                                        )
                                (scaler.scale(loss_s3) if scaler else loss_s3).backward()
                            _optimizer_step_with_guards(model, s3_opt, scaler=scaler, qat_spans=qat_spans)
                            if st_s3 in (200, 400, 600, s3_steps):
                                m_s3 = _eval_text_fit_metrics(model, t_cal_eval, device)
                                print(
                                    f"[m1:postSoup_S3_PromoE1@{st_s3}/{s3_steps}] sel_promo={m_s3['sel_promo']:.5f} "
                                    f"(prAP={m_s3['promo_ap']:.5f}, prR1={m_s3['promo_r_at_1pct']:.4f}, prAUC={m_s3['promo_auroc']:.5f}, "
                                    f"comp={m_s3['composite']:.5f})",
                                    flush=True,
                                )
                                if float(m_s3["sel_promo"]) > best_s3_sel_pr + 1e-6:
                                    best_s3_sel_pr = float(m_s3["sel_promo"])
                                    best_s3_m = dict(m_s3)
                                    s3_best_step = st_s3
                                    best_s3_g4 = {
                                        k_p: v_p.detach().cpu().clone()
                                        for k_p, v_p in model.state_dict().items()
                                        if _block_soup_group_of_key_v500(k_p) == "G4_Promo"
                                    }
                                model.eval()
                    finally:
                        for n_p, p_p in model.named_parameters():
                            p_p.requires_grad_(saved_rg_s3.get(n_p, p_p.requires_grad))
                        if owns_s3_cyc:
                            del s3_cyc
                    # Load bit-exact soup_sd with ONLY winning G4_Promo keys updated (`F6_u32_xor === 0`!)
                    for k_p, v_p in best_s3_g4.items():
                        soup_sd[k_p] = v_p
                    model.load_state_dict({k: v.to(device) for k, v in soup_sd.items()}, strict=True)
                    _invalidate_model_caches(model)
                    warm_qat_pr_q = s3_pr_q
                    soup_rep["post_soup_s3_promo"] = {
                        "best_step": s3_best_step,
                        "init_sel_promo": round(float(post_soup_m["sel_promo"]), 6),
                        "final_sel_promo": round(float(best_s3_sel_pr), 6),
                        "final_promo_ap": round(float(best_s3_m["promo_ap"]), 6),
                    }
                    print(
                        f"[m1:postSoup_S3_PromoE1] FINAL@{s3_best_step}: sel_promo {post_soup_m['sel_promo']:.5f} -> {best_s3_sel_pr:.5f} "
                        f"(prAP {post_soup_m['promo_ap']:.5f} -> {best_s3_m['promo_ap']:.5f}, F6_u32_xor===0!)",
                        flush=True,
                    )
                # Restore m1a aux heads before eval-mode m1d QAT ([ARB-5]: keep sub8/emb/t1 alive!)
                if m1a_aux_sds:
                    sub8_head.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["sub8"].items()}, strict=True)
                    aux_emb_proj.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["emb"].items()}, strict=True)
                    aux_t1_head.load_state_dict({k: v.to(device) for k, v in m1a_aux_sds["t1"].items()}, strict=True)
                del soup_pool_sds, m1a_cands, anchor_sd, m1a_aux_sds
                if init_b4_sd is not None:
                    del init_b4_sd
            else:
                del soup_pool_sds, m1a_cands, anchor_sd, m1a_aux_sds
                if init_b4_sd is not None:
                    del init_b4_sd

            # [ARB-5] `eval`-mode 800x256 Guarded QAT (`3e-6 -> 5e-7`, 0.65*task + 0.35*fp16_kd, warm pAUC/Promo banks + aux heads, L13/L34 ratchet @200!)
            m1_qat_steps = 1 if args.smoke_test else max(int(n_qat), 800 if (int(n_qat) == 400 and not dual_kd_active) else int(n_qat))
            m1_qat_lr = 3.0e-6 if not args.smoke_test else max(1e-6, args.lr * 0.05)
            opt_m1_qat, _ = build_decay_aware_optimizer_v500(
                model, peak_lr=m1_qat_lr, weight_decay=0.01, betas=(0.9, 0.98), wd_overrides=m1_wd_ov,
            )
            qat_use_aux = not (dual_kd_active and n_steps == 0)
            if qat_use_aux:
                opt_m1_qat.add_param_group({
                    "params": list(sub8_head.parameters()) + list(aux_emb_proj.parameters()) + list(aux_t1_head.parameters()),
                    "lr": m1_qat_lr * 2.0, "base_lr": m1_qat_lr * 2.0, "weight_decay": 0.0, "group_tag": "head",
                })
            sub8_head.eval()
            aux_emb_proj.eval()
            aux_t1_head.eval()
            qat_rep = _run_lardo_and_guarded_qat(
                model,
                stage_name="m1",
                prefix_scope=("b0_r0", "b1_text"),
                scope_blocks={0, 1},
                plan_name=eff_plan,
                eval_fn=lambda: float(_eval_text_fit_sel(model, t_cal_eval, device)),
                eval_metrics_fn=lambda: _eval_text_fit_metrics(model, t_cal_eval, device),
                step_fn=lambda _st, _ref, _anc: _text_single_step(
                    model, opt_m1_qat, None, device, amp_dtype, use_amp, scaler,
                    ref_model=_ref, l2sp_anchors=_anc, st_temp=st_temp,
                    tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                    engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng,
                    pauc_bank_buf=warm_qat_bank, max_bank_batches=max_bank_batches,
                    t_cf_cyc=(None if (dual_kd_active and dual_init_legacy_b4) else t_cf_cyc), t_train_cyc=t_train_cyc, grad_accum=m1_grad_accum,
                    sub8_head=(sub8_head if qat_use_aux else None),
                    aux_emb_proj=(aux_emb_proj if qat_use_aux else None),
                    aux_t1_head=(aux_t1_head if qat_use_aux else None),
                    promo_neg_queue=warm_qat_pr_q,
                    k_e1=(0 if (dual_kd_active and dual_init_legacy_b4) else (16 if (dual_kd_active and (not args.smoke_test)) else k_e1_cool)),
                    pauc_bank_w=0.12, qat_spans=qat_spans,
                    dual_b4_model=dual_b4_model, dual_b6_model=dual_b6_model,
                    dual_init_legacy_b4=dual_init_legacy_b4, step_idx=_st,
                ),
                qat_steps=m1_qat_steps,
                work_dir=work_dir,
                opt=opt_m1_qat,
                qat_peak_lr=m1_qat_lr,
                l2sp_lambda=1e-4,
                eval_mode_qat=True,
                min_lr_ratio=(5.0 / 30.0),
                no_plateau=True,
                qat_eval_every=0 if args.smoke_test else 200,
            )
            del sub8_head, aux_emb_proj, aux_t1_head
            if dual_b4_model is not None or dual_b6_model is not None:
                del dual_b4_model, dual_b6_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Decoupled Track-B adoption gate (`G0..G3` AI vs isolated `G4_Promo`, `F6_u32_xor===0`!)
            track_b_gate: Dict[str, Any] = {"warm_start": is_track_b, "adopted": True, "promo_adopted": True}
            if is_track_b and track_a_sd_cpu is not None and track_a_rt_m is not None:
                tb_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                tb_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, tb_sd_cpu, m1_plan_ov, scope_blocks={0, 1})
                model.load_state_dict({k: v.to(device) for k, v in tb_rt_sd.items()}, strict=True)
                _invalidate_model_caches(model)
                track_b_rt_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                del tb_rt_sd
                c_auroc = track_b_rt_m["ai_auroc"] >= track_a_rt_m["ai_auroc"] - 0.002
                c_ap = (track_b_rt_m["ai_ap"] >= track_a_rt_m["ai_ap"] - 0.0035) and (track_b_rt_m["composite"] >= track_a_rt_m["composite"])
                c_r05 = track_b_rt_m["r_at_05pct_fpr"] >= track_a_rt_m["r_at_05pct_fpr"] - 0.005
                c_r1 = track_b_rt_m["r_at_1pct_fpr"] >= track_a_rt_m["r_at_1pct_fpr"] - 0.005
                c_l300 = track_b_rt_m["long300_r1"] >= track_a_rt_m["long300_r1"] - 0.012
                c_q3 = (
                    (track_b_rt_m.get("q3_fpr_at_evt", 0.0) <= max(0.0065, track_a_rt_m.get("q3_fpr_at_evt", 0.0) + 0.0035))
                    and (track_b_rt_m["q3_dedup_fpr"] <= max(0.0065, track_a_rt_m["q3_dedup_fpr"] + 0.0035))
                    and (track_b_rt_m.get("q3_k2_over_evt_iqr", 0.0) <= max(0.05, track_a_rt_m.get("q3_k2_over_evt_iqr", 0.0) + 0.15))
                )
                c_pr = (
                    (track_b_rt_m["promo_ap"] >= track_a_rt_m["promo_ap"] - 0.002)
                    and (track_b_rt_m["sel_promo"] >= track_a_rt_m["sel_promo"] - 0.003)
                )
                ai_adopted_tb = bool(c_auroc and c_ap and c_r05 and c_r1 and c_l300 and c_q3)
                promo_adopted_tb = bool(c_pr)
                track_b_gate = {
                    "warm_start": True,
                    "adopted": ai_adopted_tb,
                    "promo_adopted": promo_adopted_tb,
                    "checks": {
                        "ai_auroc": c_auroc, "ai_ap": c_ap, "r_at_05pct_fpr": c_r05,
                        "r_at_1pct_fpr": c_r1, "long300_r1": c_l300, "q3_dedup_fpr": c_q3, "promo_ap": c_pr,
                    },
                    "track_a": track_a_rt_m,
                    "track_b": track_b_rt_m,
                }
                if ai_adopted_tb and promo_adopted_tb:
                    model.load_state_dict({k: v.to(device) for k, v in tb_sd_cpu.items()}, strict=True)
                    _invalidate_model_caches(model)
                    print(f"[m1-text] Track-B FULLY ADOPTED (AI+Promo PASS): {track_b_rt_m}", flush=True)
                elif ai_adopted_tb and (not promo_adopted_tb):
                    # Independent G4_Promo rollback verified on MGVZ roundtrip (apples-to-apples vs track_b_rt_m!)
                    merged_sd = dict(tb_sd_cpu)
                    for k_g, v_g in track_a_sd_cpu.items():
                        if _block_soup_group_of_key_v500(k_g) == "G4_Promo":
                            merged_sd[k_g] = v_g
                    merged_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, merged_sd, m1_plan_ov, scope_blocks={0, 1})
                    model.load_state_dict({k: v.to(device) for k, v in merged_rt_sd.items()}, strict=True)
                    _invalidate_model_caches(model)
                    merged_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                    del merged_rt_sd
                    if merged_m["promo_ap"] > track_b_rt_m["promo_ap"]:
                        # Reload pure FP32 master merged_sd (NOT the RT dict!)
                        model.load_state_dict({k: v.to(device) for k, v in merged_sd.items()}, strict=True)
                        _invalidate_model_caches(model)
                        track_b_gate["partial_promo_merged_ap"] = round(float(merged_m["promo_ap"]), 6)
                        print(f"[m1-text] Track-B PARTIAL ADOPT (AI adopted, isolated G4_Promo rolled back to Track-A: promo_ap={merged_m['promo_ap']:.5f} > {track_b_rt_m['promo_ap']:.5f})", flush=True)
                    else:
                        model.load_state_dict({k: v.to(device) for k, v in tb_sd_cpu.items()}, strict=True)
                        _invalidate_model_caches(model)
                        track_b_gate["partial_promo_reverted_to_tb"] = True
                        print(f"[m1-text] Track-B PARTIAL REVERTED to full Track-B (merged promo_ap={merged_m['promo_ap']:.5f} <= {track_b_rt_m['promo_ap']:.5f})", flush=True)
                elif (not ai_adopted_tb) and promo_adopted_tb and (track_b_rt_m["promo_ap"] > track_a_rt_m["promo_ap"] + 0.0005):
                    # [P1-CALIB-11] Verify cross-trunk G4_Promo graft via true MGVZ-RT eval before adopting!
                    graft_sd = dict(track_a_sd_cpu)
                    for k_g, v_g in tb_sd_cpu.items():
                        if _block_soup_group_of_key_v500(k_g) == "G4_Promo":
                            graft_sd[k_g] = v_g
                    graft_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, graft_sd, m1_plan_ov, scope_blocks={0, 1})
                    model.load_state_dict({k: v.to(device) for k, v in graft_rt_sd.items()}, strict=True)
                    _invalidate_model_caches(model)
                    graft_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                    del graft_rt_sd
                    if graft_m["promo_ap"] > track_a_rt_m["promo_ap"] + 0.001:
                        model.load_state_dict({k: v.to(device) for k, v in graft_sd.items()}, strict=True)
                        _invalidate_model_caches(model)
                        track_b_gate["promo_only_grafted"] = True
                        track_b_gate["promo_only_graft_rt_ap"] = round(float(graft_m["promo_ap"]), 6)
                        print(f"[m1-text] Track-B AI ROLLED BACK, G4_Promo GRAFTED (verified RT promo_ap {track_a_rt_m['promo_ap']:.5f} -> {graft_m['promo_ap']:.5f})", flush=True)
                    else:
                        model.load_state_dict({k: v.to(device) for k, v in track_a_sd_cpu.items()}, strict=True)
                        _invalidate_model_caches(model)
                        track_b_gate["promo_only_graft_rejected"] = round(float(graft_m["promo_ap"]), 6)
                        print(f"[m1-text] Track-B ROLLED BACK to Track-A (cross-trunk G4 graft RT promo_ap={graft_m['promo_ap']:.5f} <= {track_a_rt_m['promo_ap'] + 0.001:.5f})", flush=True)
                else:
                    model.load_state_dict({k: v.to(device) for k, v in track_a_sd_cpu.items()}, strict=True)
                    _invalidate_model_caches(model)
                    print(f"[m1-text] Track-B ROLLED BACK to Track-A (checks={track_b_gate['checks']})", flush=True)

            # TRULY UNCONDITIONAL Procrustes-Shrinkage-ZCA BEFORE sealing spine_sha256 (syncs b1/b2/b4 CJK basis & persists receipt!)
            zca_info = model.fit_and_set_shrinkage_zca(shrinkage_lambda=0.05, ref_whitened_emb=e_old_zca_basis)
            if not args.smoke_test:
                _write_json_atomic(work_dir / "zca_align_receipt.json", zca_info)
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            receipt["stages"][st_name] = {
                "lardo_plan_name": eff_plan,
                "best_step": best_step,
                "best_sel": round(best_sel, 6) if math.isfinite(best_sel) else round(float(qat_rep["pre_qat_fit_sel"]), 6),
                "st_temp": st_temp_info,
                "teacher_bridge": data_b.get("t_bridge_audit", {}),
                "l28_canaries": l28_canaries,
                "mining": mining_rep,
                "l36_basin_gate": l36_rep,
                "block_soup_5g": soup_rep,
                "track_b_gate": track_b_gate,
                "opt": opt_info,
                "qat": qat_rep,
                "zca": zca_info,
                "metrics": last_m_t,
                "spine_sha256": spine_sha,
            }

        elif st_name == "r0-distill":
            r0_n_steps = 2 if args.smoke_test else (
                int(args.steps) if (len(stages_to_run) == 1 and int(args.steps) > 0 and int(args.steps) != 1600) else int(getattr(args, "r0_steps", 800))
            )
            r0_lr_use = float(getattr(args, "r0_lr", 1e-3))
            if (not args.smoke_test) and len(stages_to_run) == 1 and abs(float(args.lr) - 2e-4) > 1e-12:
                r0_lr_use = float(args.lr)
            r0_cal_gids = [
                _resolve_group_id_v500(rr, backfill_map.get(canonicalize_bvid(str(rr.get("video_id") or rr.get("bvid") or ""))), fallback_idx=gi)
                for gi, rr in enumerate(cal_text_recs)
            ] if cal_text_recs else None
            r0_rep = _run_r0_distill_stage_v500(
                model, t_train_cyc, t_cal_eval,
                device=device, work_dir=work_dir,
                n_steps=r0_n_steps, peak_lr=r0_lr_use, micro_bs=micro_bs,
                amp_dtype=amp_dtype, use_amp=use_amp, scaler=scaler, smoke_test=bool(args.smoke_test),
                plan_name=eff_plan, cal_group_ids=r0_cal_gids,
            )
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            r0_rep["spine_sha256"] = spine_sha
            receipt["stages"][st_name] = r0_rep

        elif st_name == "m2a-audio":
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == spine_sha, "spine_sha256 drifted before M2a!"
            _b2_zero_init_biases = ("sub1_pw.bias", "sub2_pw.bias", "sub3_pw.bias", "ctc_blank_proj.bias", "vad_head.0.bias", "vad_head.2.bias")
            _b2_named = dict(model.b2_aud.named_parameters())
            _b2_has_trained_weights = any(
                (_b2_named.get(pn) is not None and float(_b2_named[pn].detach().abs().max().item()) > 1e-6)
                for pn in _b2_zero_init_biases
            )
            is_m2a_warm = bool(
                (not args.smoke_test)
                and (
                    getattr(args, "warm_start", False)
                    or init_ckpt_loaded
                    or (("auto_loaded_handoff" in receipt) and _b2_has_trained_weights)
                )
            )
            freeze_prefixes(model, ("b0_r0", "b1_text", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b2_aud",))
            # Standalone local 512-d audio alignment projection (outside model per #621 §1 / #635 §4)
            aut_proj = nn.Linear(cfg.dim, 512, bias=False).to(device)
            snap_m2a = PreallocatedSnapshotPoolV500(model, max_slots=2)
            m2a_l2sp = _build_l2sp_anchors(model, [("b2_aud.", 2e-4)]) if is_m2a_warm else []
            m2a_eval_src: Sequence[Mapping[str, Any]] = o_cal_eval
            pre_m2a_val = _eval_m2a_cal_loss_v500(
                model, m2a_eval_src, mel_ext, teacher_reader, device,
                smoke_test=bool(args.smoke_test), amp_dtype=amp_dtype, use_amp=use_amp,
            )
            if int(pre_m2a_val.get("n_batches", 0)) == 0 and (not args.smoke_test):
                # Production m2a_qwen3asr/m2a_firered caches cover train_vid only (0 on cal_fit_v5):
                # pin 8 fixed deterministic batches under clean causal AGC for consistent rollback guarding.
                m2a_eval_src = [o_train_cyc.next_batch() for _ in range(8)]
                pre_m2a_val = _eval_m2a_cal_loss_v500(
                    model, m2a_eval_src, mel_ext, teacher_reader, device,
                    smoke_test=False, amp_dtype=amp_dtype, use_amp=use_amp,
                )
                print(f"[m2a-audio] cal_fit_v5 has 0 m2a teacher shards -> pinned {len(m2a_eval_src)} fixed AGC eval batches (pre_val={pre_m2a_val})", flush=True)
            snap_m2a.save_into(0, model, tag="m2a_pre_polish", step=0, score=float(pre_m2a_val["val_score"]))
            best_m2a_score = float(pre_m2a_val["val_score"])
            best_m2a_step = 0

            m2a_peak_lr = float(args.lr) if is_m2a_warm else float(args.lr * 0.8)
            warmup_aut = min(50, max(1, n_steps // 5)) if is_m2a_warm else 0
            ctc_bot_params = [p for n, p in model.named_parameters() if n.startswith("b2_aud.ctc_bot.")]
            opt_aut = torch.optim.AdamW(
                [{"params": list(aut_proj.parameters()), "lr": 1e-3, "weight_decay": 0.0}]
                + ([{"params": ctc_bot_params, "lr": min(5e-4, m2a_peak_lr * 2.0), "weight_decay": 0.0}] if ctc_bot_params else []),
            )
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=m2a_peak_lr, weight_decay=0.01)
            opt.add_param_group({"params": list(aut_proj.parameters()), "lr": m2a_peak_lr * 3.0, "base_lr": m2a_peak_lr * 3.0, "weight_decay": 0.0})
            n_m2a_main = max(1, n_steps - warmup_aut)
            w_m2a = max(1, n_m2a_main // 12)
            st_m2a = max(1, int(n_m2a_main * 0.45))
            dc_m2a = max(1, n_m2a_main - w_m2a - st_m2a)
            wsd_m2a = WsdLrScheduleV500(m2a_peak_lr, m2a_peak_lr * 0.05, w_m2a, st_m2a, dc_m2a, decay_kind="cosine")
            min_save_m2a = 1 if args.smoke_test else min(100, max(1, n_steps // 3))

            plan_m2a = plan_single_gpu_teacher_execution_v500(
                96.0 if device.type == "cuda" else 16.0,
                12 if device.type == "cuda" else 0,
                0,
            )
            model.train()
            aut_proj.train()
            last_kl, last_aut, last_vad = 0.0, 0.0, 0.0
            t_m2a = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                in_aut_warmup = s <= warmup_aut
                if in_aut_warmup:
                    # 50-st ZCA alignment warmup: unfreeze ONLY `b2_aud.ctc_bot` + `aut_proj`!
                    freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b2_aud.ctc_bot",))
                    opt_aut.zero_grad(set_to_none=True)
                else:
                    if s == warmup_aut + 1 and warmup_aut > 0:
                        freeze_prefixes(model, ("b0_r0", "b1_text", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b2_aud",))
                    _set_optimizer_lr_ratio(opt, wsd_m2a.lr_at(s - warmup_aut) / max(m2a_peak_lr, 1e-12))
                    opt.zero_grad(set_to_none=True)
                ob = o_train_cyc.next_batch()
                mel = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                mel_mask_in: Optional[torch.Tensor] = None
                if "mel_mask" in ob and isinstance(ob["mel_mask"], torch.Tensor):
                    mm_raw = ob["mel_mask"].to(device, dtype=torch.float32, non_blocking=True)
                    t_mel = int(mel.shape[1])
                    if mm_raw.shape[1] == t_mel:
                        mel_mask_in = mm_raw
                    elif mm_raw.shape[1] > t_mel:
                        mel_mask_in = F.adaptive_max_pool1d(mm_raw.unsqueeze(1), t_mel).squeeze(1)
                    else:
                        mel_mask_in = F.pad(mm_raw, (0, t_mel - int(mm_raw.shape[1])), value=0.0)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    ao = model.forward_audio(mel, mel_mask=mel_mask_in)
                ctc_logits = ao["ctc_logits_12hz"].float()
                vad_logits = ao["vad_logits_12hz"].float()
                aud_tok = ao["aud_tok"].float()
                B_a, T12, V_stu = int(ctc_logits.shape[0]), int(ctc_logits.shape[1]), int(ctc_logits.shape[2])
                if mel_mask_in is not None and int(mel_mask_in.shape[1]) >= 8:
                    m12_pool = F.avg_pool1d(mel_mask_in.unsqueeze(1), kernel_size=8, stride=8).squeeze(1)
                    if int(m12_pool.shape[1]) < T12:
                        m12_pool = F.pad(m12_pool, (0, T12 - int(m12_pool.shape[1])), value=0.0)
                    mask_12hz = (m12_pool[:, :T12] > 0.5).float()
                else:
                    mask_12hz = torch.ones((B_a, T12), device=device, dtype=torch.float32)
                w_ids = (
                    [f"w{i}" for i in range(B_a)]
                    if (args.smoke_test or "window_id" not in ob)
                    else [str(x) for x in ob["window_id"]]
                )
                tb_c = teacher_reader.fetch_batch(w_ids, t12=T12, device=device)
                m12_den = mask_12hz.sum().clamp_min(1.0)
                aut_tgt = tb_c["aut_feat"][:, :T12, :].to(device, dtype=torch.float32)
                aud_up = F.interpolate(aud_tok.transpose(1, 2), size=T12, mode="linear", align_corners=False).transpose(1, 2)
                aut_pred = aut_proj(aud_up).float()
                aut_cos_t = 1.0 - F.cosine_similarity(aut_pred, aut_tgt, dim=-1)
                aut_l1_t = F.smooth_l1_loss(aut_pred, aut_tgt, reduction="none").mean(dim=-1)
                loss_aut = ((aut_cos_t + 0.25 * aut_l1_t) * mask_12hz).sum() / m12_den
                top14_ids = tb_c["ctc_top14_ids"][:, :T12, :].to(device, dtype=torch.long)
                blank_slot = V_stu - 1
                rem_slot = V_stu
                if V_stu != CTC_STUDENT_LOGITS:
                    top14_ids = top14_ids.remainder(max(1, blank_slot))
                loss_kl = soft_ctc_rb_kl_fp32(
                    ctc_logits, top14_ids, tb_c["ctc_buckets17_p"][:, :T12, :].to(device, dtype=torch.float32),
                    mask_12hz, tb_c["w_ctc_gate"].to(device, dtype=torch.float32),
                    blank_idx=blank_slot, rem_idx=rem_slot,
                )
                if in_aut_warmup:
                    loss_warm = loss_kl + 0.50 * loss_aut
                    (scaler.scale(loss_warm) if scaler else loss_warm).backward()
                    _optimizer_step_with_guards(model, opt_aut, scaler=scaler)
                    last_kl = float(loss_kl.detach().item())
                    last_aut = float(loss_aut.detach().item())
                else:
                    vad_tgt = tb_c["vad_probs3"][:, :T12, :].to(device, dtype=torch.float32)
                    vad_kl_t = _fp32_xlogy_kl(vad_tgt, F.log_softmax(vad_logits, dim=-1))
                    loss_vad = (vad_kl_t * mask_12hz).sum() / m12_den
                    loss_m2a = loss_kl + 0.50 * loss_aut + 0.35 * loss_vad
                    if m2a_l2sp:
                        loss_m2a = loss_m2a + _compute_l2sp_loss(m2a_l2sp, device)
                    (scaler.scale(loss_m2a) if scaler else loss_m2a).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    last_kl = float(loss_kl.detach().item())
                    last_aut = float(loss_aut.detach().item())
                    last_vad = float(loss_vad.detach().item())
                if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_m2a)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    ph = "aut_warmup" if in_aut_warmup else "wsd"
                    print(f"[m2a-audio:{ph}] step {s}/{n_steps} | ctc_kl={last_kl:.4f} aut={last_aut:.4f} vad={last_vad:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                if (not in_aut_warmup) and s >= min_save_m2a and (s % max(1, min(eval_every, 150)) == 0 or s == n_steps):
                    cur_v = _eval_m2a_cal_loss_v500(
                        model, m2a_eval_src, mel_ext, teacher_reader, device,
                        smoke_test=bool(args.smoke_test), amp_dtype=amp_dtype, use_amp=use_amp,
                    )
                    if float(cur_v["val_score"]) > best_m2a_score:
                        best_m2a_score = float(cur_v["val_score"])
                        best_m2a_step = s
                        snap_m2a.save_into(1, model, tag="m2a_best", step=s, score=best_m2a_score)
                    if not args.smoke_test:
                        print(f"[m2a-audio:eval@{s}] val_loss={cur_v['val_loss']:.5f} (best_loss={-best_m2a_score:.5f} @{best_m2a_step})", flush=True)
            del m2a_l2sp
            # SnapshotPool rollback guard on soft_ctc_rb_kl + 0.35*vad_kl
            m2a_rolled_back = False
            post_m2a_val = _eval_m2a_cal_loss_v500(
                model, m2a_eval_src, mel_ext, teacher_reader, device,
                smoke_test=bool(args.smoke_test), amp_dtype=amp_dtype, use_amp=use_amp,
            )
            if is_m2a_warm:
                if 1 in snap_m2a.valid_indices() and best_m2a_score > float(post_m2a_val["val_score"]):
                    snap_m2a.restore_from(1, model)
                    post_m2a_val = {"val_score": best_m2a_score, "val_loss": -best_m2a_score, "restored_step": best_m2a_step}
                elif float(post_m2a_val["val_score"]) < float(pre_m2a_val["val_score"]):
                    snap_m2a.restore_from(0, model)
                    m2a_rolled_back = True
                    print(f"[m2a-audio] Rollback guard restored pre-polish b2_aud (pre={pre_m2a_val['val_loss']:.5f} < post={post_m2a_val['val_loss']:.5f})", flush=True)
            receipt["stages"][st_name] = {
                "soft_ctc_rb_kl": round(last_kl, 6), "aut_loss": round(last_aut, 6), "vad_kl": round(last_vad, 6),
                "warm_start": is_m2a_warm, "warmup_aut_steps": warmup_aut,
                "pre_val": pre_m2a_val, "post_val": post_m2a_val,
                "best_step": best_m2a_step, "rolled_back": m2a_rolled_back,
                "opt": opt_info, "plan_tp": plan_m2a["tp"], "dead_init": _check_dead_init_v500(model, ("b2_aud",)),
            }

        elif st_name == "m2b-vision":
            if bool(getattr(args, "ocr_adapter_only", False)):
                # Safe folded-QARepVGG OCR-adapter-only warmup: freeze stem/s1..s4, load 0 vision teachers, NEVER re-fold!
                freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b5_sys2", "meta_head", "b4_vis"), ())
                _ocr_ad_prefixes = (
                    "b4_vis.ocr_proj.", "b4_vis.ocr_blank.", "b4_vis.w_ord.",
                    "b4_vis.pre_l6_vis.", "b4_vis.pre_cbm_vis2.",
                )
                for n, p in model.named_parameters():
                    p.requires_grad_(n.startswith(_ocr_ad_prefixes))
                n_ad_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                ocr_steps = 2 if args.smoke_test else (int(args.steps) if (len(stages_to_run) == 1 and int(args.steps) > 0 and int(args.steps) != 1600) else 150)
                ocr_lr = min(1e-4, float(args.lr))
                opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=ocr_lr, weight_decay=0.01)
                ocr_l2sp = _build_l2sp_anchors(model, [("b4_vis.", 1e-4)])
                snap_ocr = PreallocatedSnapshotPoolV500(model, max_slots=2)
                snap_ocr.save_into(0, model, tag="m2b_ocr_pre", step=0, score=0.0)
                # Build frozen pre-adaptation reference vis_tok / ocr_p_han teacher from pre-Phase-A basis (NEVER no-op or double-whiten!)
                if (not args.smoke_test) and zca_ref_p and Path(zca_ref_p).is_file():
                    ref_sd_o, _ = _load_init_ckpt_sd_v500(Path(zca_ref_p))
                    ref_m_o = MeguvizOmniV500Model(cfg)
                    _attach_lora_if_present_in_sd(ref_m_o, ref_sd_o)
                    ref_m_o.load_state_dict(ref_sd_o, strict=False)
                    ref_vis_ad = ref_m_o.b4_vis.to(device).eval()
                    ref_tie_emb = ref_m_o.b1_text.word_emb_a.weight.detach().to(device, dtype=torch.float32)
                    del ref_m_o, ref_sd_o
                else:
                    ref_vis_ad = copy.deepcopy(model.b4_vis).to(device).eval()
                    if e_old_zca_basis is not None and int(e_old_zca_basis.shape[0]) == int(cfg.cjk_vocab_end) - 8:
                        pad8_z = torch.zeros((8, int(e_old_zca_basis.shape[1])), dtype=torch.float32)
                        ref_tie_emb = torch.cat([pad8_z, e_old_zca_basis.detach().cpu().float()], dim=0).to(device)
                        ref_vis_ad.zca_active.zero_()
                    elif e_old_zca_basis is not None and int(e_old_zca_basis.shape[0]) == int(cfg.cjk_vocab_end):
                        ref_tie_emb = e_old_zca_basis.detach().to(device, dtype=torch.float32)
                        ref_vis_ad.zca_active.zero_()
                    else:
                        ref_tie_emb = model.b1_text.word_emb_a.weight.detach().clone()
                for rp in ref_vis_ad.parameters():
                    rp.requires_grad_(False)
                wsd_ocr = WsdLrScheduleV500(ocr_lr, ocr_lr * 0.1, max(1, ocr_steps // 10), 0, max(1, ocr_steps - max(1, ocr_steps // 10)), decay_kind="cosine")

                @torch.no_grad()
                def _eval_ocr_adapt_loss() -> float:
                    model.eval()
                    tot_l = 0.0
                    cnt_b = 0
                    for bi_o, ob_e in enumerate(o_cal_eval):
                        if bi_o >= (1 if args.smoke_test else 8):
                            break
                        fr_e = ob_e["vis_images"].to(device, dtype=torch.float32)
                        Bv_e, Fv_e, Cv_e, Hv_e, Wv_e = fr_e.shape
                        fl_e = fr_e.reshape(Bv_e * Fv_e, Cv_e, Hv_e, Wv_e)
                        vo_s = model.forward_vision(fl_e)
                        vo_t = ref_vis_ad(fl_e, tie_word_emb=ref_tie_emb)
                        l_tok = 1.0 - F.cosine_similarity(vo_s["vis_tok"].float(), vo_t["vis_tok"].float(), dim=-1).mean()
                        tot_l += float(l_tok.item())
                        cnt_b += 1
                    return tot_l / float(max(1, cnt_b))

                pre_ocr_val = _eval_ocr_adapt_loss()
                best_ocr_val = pre_ocr_val
                best_ocr_step = 0
                last_ocr_loss = pre_ocr_val
                model.train()
                for s in range(1, ocr_steps + 1):
                    _set_optimizer_lr_ratio(opt, wsd_ocr.lr_at(s) / max(ocr_lr, 1e-12))
                    opt.zero_grad(set_to_none=True)
                    ob = o_train_cyc.next_batch()
                    frames = ob["vis_images"].to(device, dtype=torch.float32)
                    Bv, Fv, Cv, Hv, Wv = frames.shape
                    flat = frames.reshape(Bv * Fv, Cv, Hv, Wv)
                    with torch.no_grad():
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            vo_ref = ref_vis_ad(flat, tie_word_emb=ref_tie_emb)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        vo_cur = model.forward_vision(flat)
                        l_cos = 1.0 - F.cosine_similarity(vo_cur["vis_tok"].float(), vo_ref["vis_tok"].float().detach(), dim=-1).mean()
                        p_han_s = vo_cur["ocr_p_han"].float()
                        p_han_t = vo_ref["ocr_p_han"].float().detach()
                        l_ocr_mse = F.mse_loss(p_han_s, p_han_t)
                        l_svvp = l_cos.new_tensor(0.0)
                        if p_han_s.ndim == 4 and p_han_s.shape[2] >= 2:
                            p_n = F.normalize(p_han_s, dim=-1, eps=1e-6)
                            gram = torch.matmul(p_n, p_n.transpose(-1, -2))
                            eye = torch.eye(gram.shape[-1], device=device, dtype=torch.float32)
                            l_svvp = ((gram - eye) ** 2).mean()
                        l_tot = l_cos + 0.50 * l_ocr_mse + 0.05 * l_svvp + _compute_l2sp_loss(ocr_l2sp, device)
                    (scaler.scale(l_tot) if scaler else l_tot).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    last_ocr_loss = float(l_tot.detach().item())
                    if (s % max(1, ocr_steps // 3) == 0) or s == ocr_steps:
                        cv = _eval_ocr_adapt_loss()
                        if cv < best_ocr_val:
                            best_ocr_val = cv
                            best_ocr_step = s
                            snap_ocr.save_into(1, model, tag="m2b_ocr_best", step=s, score=-cv)
                        model.train()
                ocr_rolled_back = False
                post_ocr_val = _eval_ocr_adapt_loss()
                del ref_vis_ad, ocr_l2sp
                if 1 in snap_ocr.valid_indices() and best_ocr_val < post_ocr_val:
                    snap_ocr.restore_from(1, model)
                    post_ocr_val = best_ocr_val
                elif post_ocr_val > pre_ocr_val + 1e-5:
                    snap_ocr.restore_from(0, model)
                    ocr_rolled_back = True
                    post_ocr_val = pre_ocr_val
                print(
                    f"[m2b-vision:ocr-adapter-only] steps={ocr_steps} params={n_ad_params} "
                    f"pre={pre_ocr_val:.5f} post={post_ocr_val:.5f} best@{best_ocr_step} rolled_back={ocr_rolled_back}",
                    flush=True,
                )
                receipt["stages"][st_name] = {
                    "ocr_adapter_only": True,
                    "n_adapter_params": int(n_ad_params),
                    "steps": int(ocr_steps),
                    "pre_val": round(pre_ocr_val, 6),
                    "post_val": round(post_ocr_val, 6),
                    "best_step": int(best_ocr_step),
                    "rolled_back": ocr_rolled_back,
                    "last_loss": round(last_ocr_loss, 6),
                    "opt": opt_info,
                }
            else:
                freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud"), ("b4_vis",))
                vis_teacher = OnlineDualVisionTeacherV500(
                    device=device,
                    radio_path=args.radio_v4_dir if args.radio_v4_dir else None,
                    siglip2_path=args.siglip2_dir if args.siglip2_dir else None,
                    mock=bool(args.smoke_test or args.mock_teachers),
                )
                # Standalone local channel-last iREPA 1152-d projectors (outside model per #621 §1 / #624 §1)
                irepa_radio_proj = nn.Linear(cfg.dim, 1152, bias=False).to(device)
                irepa_siglip_proj = nn.Linear(cfg.dim, 1152, bias=False).to(device)
                m2b_peak_lr = args.lr * 0.8
                opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=m2b_peak_lr, weight_decay=0.01)
                opt.add_param_group({
                    "params": list(irepa_radio_proj.parameters()) + list(irepa_siglip_proj.parameters()),
                    "lr": m2b_peak_lr, "base_lr": m2b_peak_lr, "weight_decay": 0.01,
                })
                w_m2b = max(1, n_steps // 10)
                st_m2b = max(1, n_steps // 2)
                dc_m2b = max(1, n_steps - w_m2b - st_m2b)
                wsd_m2b = WsdLrScheduleV500(m2b_peak_lr, m2b_peak_lr * 0.05, w_m2b, st_m2b, dc_m2b, decay_kind="cosine")
                snap_m2b = PreallocatedSnapshotPoolV500(model, max_slots=1)
                best_m2b_ema = float("inf")
                best_m2b_step = 0
                ema_irepa: Optional[float] = None
                model.train()
                irepa_radio_proj.train()
                irepa_siglip_proj.train()
                last_loss, last_svvp = 0.0, 0.0
                t_m2b = time.perf_counter()
                log_every = max(1, min(50, n_steps // 10))
                for s in range(1, n_steps + 1):
                    _set_optimizer_lr_ratio(opt, wsd_m2b.lr_at(s) / max(m2b_peak_lr, 1e-12))
                    opt.zero_grad(set_to_none=True)
                    ob = o_train_cyc.next_batch()
                    frames = ob["vis_images"].to(device, dtype=torch.float32)
                    Bv, Fv, Cv, Hv, Wv = frames.shape
                    flat = frames.reshape(Bv * Fv, Cv, Hv, Wv)
                    if "vis_frame_mask" in ob and isinstance(ob["vis_frame_mask"], torch.Tensor):
                        vmask = ob["vis_frame_mask"].to(device).reshape(-1) > 0.5
                        if int(vmask.sum().item()) >= 4:
                            flat = flat[vmask]
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        v_out = model.forward_vision(flat)
                    fmap = v_out["fused_map"].float()  # [Bv*Fv, D, Hf, Wf]
                    fmap_hwc = fmap.permute(0, 2, 3, 1)
                    stu_r = irepa_radio_proj(fmap_hwc).float()
                    stu_s = irepa_siglip_proj(fmap_hwc).float()
                    # Un-normalize ImageNet frames -> true [0, 1] RGB for C-RADIOv4 & SigLIP2-NaFlex!
                    im_mean = flat.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    im_std = flat.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    flat_rgb = (flat * im_std + im_mean).clamp(0.0, 1.0)
                    t_out = vis_teacher.forward_targets(flat_rgb, (Hv, Wv))
                    tr_sp = t_out["radio_spatial"].to(device, dtype=torch.float32)
                    ts_sp = t_out["siglip_spatial"].to(device, dtype=torch.float32)
                    if stu_r.shape[1:3] != tr_sp.shape[1:3]:
                        stu_r = F.interpolate(stu_r.permute(0, 3, 1, 2), size=tuple(tr_sp.shape[1:3]), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
                        stu_s = F.interpolate(stu_s.permute(0, 3, 1, 2), size=tuple(ts_sp.shape[1:3]), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
                    loss_v = compute_irepa_spatial_loss_v500(stu_r, tr_sp, stu_s, ts_sp)
                    # S-SVVP head orthogonality reg: ||P_k P_k^T - I||_F^2 across OCR heads
                    p_han = v_out["ocr_p_han"].float()
                    if p_han.ndim == 4 and p_han.shape[2] >= 2:
                        p_n = F.normalize(p_han, dim=-1)
                        gram = torch.matmul(p_n, p_n.transpose(-1, -2))
                        eye = torch.eye(gram.shape[-1], device=device, dtype=torch.float32)
                        l_svvp = ((gram - eye) ** 2).mean()
                    else:
                        l_svvp = loss_v.new_tensor(0.0)
                    loss_tot = loss_v + 0.05 * l_svvp
                    # V1-320 <- V2-384.detach() scale-invariant cosine self-distillation (zero radial blowup!)
                    if (not args.smoke_test) and Hv >= 64 and Wv >= 64:
                        lo_hw = (max(32, (Hv * 5 // 6) // 32 * 32), max(32, (Wv * 5 // 6) // 32 * 32))
                        flat_lo = F.interpolate(flat, size=lo_hw, mode="bilinear", align_corners=False)
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                            v_lo = model.forward_vision(flat_lo)["vis_tok"].float()
                        v_hi = v_out["vis_tok"].float().detach()
                        if v_lo.shape == v_hi.shape:
                            loss_tot = loss_tot + 0.25 * (1.0 - F.cosine_similarity(v_lo, v_hi, dim=-1).mean())
                    (scaler.scale(loss_tot) if scaler else loss_tot).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    last_loss = float(loss_v.detach().item())
                    last_svvp = float(l_svvp.detach().item())
                    if math.isfinite(last_loss):
                        ema_irepa = last_loss if ema_irepa is None else (0.95 * ema_irepa + 0.05 * last_loss)
                        if (s >= min_save_step or s == n_steps) and (s % 50 == 0 or s == n_steps) and ema_irepa < best_m2b_ema:
                            best_m2b_ema = ema_irepa
                            best_m2b_step = s
                            snap_m2b.save_into(0, model, tag="m2b_best", step=s, score=-ema_irepa)
                    if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                        dt = max(1e-3, time.perf_counter() - t_m2b)
                        sps = s / dt
                        eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                        vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                        print(f"[m2b-vision] step {s}/{n_steps} | irepa={last_loss:.4f} ema={ema_irepa or last_loss:.4f} svvp={last_svvp:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                m2b_rolled_back = False
                if snap_m2b.valid_indices() and ema_irepa is not None and ema_irepa > best_m2b_ema * 1.15:
                    snap_m2b.apply_soup(model, [(0, 1.0)], only_trainable=True)
                    m2b_rolled_back = True
                    print(f"[m2b-vision] Guard restored best snapshot from step {best_m2b_step} (best_ema={best_m2b_ema:.4f} vs final_ema={ema_irepa:.4f})", flush=True)
                # Mandatory two-stage strict IEEE-754 FP32 QARepVGG BN-fold (CPU FP32 immune to NVIDIA_TF32_OVERRIDE=1!)
                if not args.smoke_test:
                    _pre_p = work_dir / "m2b_pre_fold.pt"
                    _pre_tmp = _pre_p.with_suffix(".pt.tmp")
                    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, str(_pre_tmp))
                    os.replace(str(_pre_tmp), str(_pre_p))
                with _tf32_disabled_scope():
                    model.eval()
                    sample_ob = next(iter(o_cal_eval))
                    f_chk_cpu = sample_ob["vis_images"][:1, :1].cpu().float().reshape(1, 3, *sample_ob["vis_images"].shape[-2:])
                    model_cpu_fold = model.b4_vis.cpu().float()
                    tie_cpu = model.b1_text.word_emb_a.weight.detach().cpu().float()
                    with torch.no_grad():
                        v_pre = model_cpu_fold(f_chk_cpu, tie_word_emb=tie_cpu)["vis_tok"].float()
                    model_cpu_fold.reparameterize_inplace()
                    _invalidate_model_caches(model)
                    with torch.no_grad():
                        v_post = model_cpu_fold(f_chk_cpu, tie_word_emb=tie_cpu)["vis_tok"].float()
                    fold_diff = float((v_pre - v_post).abs().max().item())
                    n_bn = sum(1 for mod in model_cpu_fold.modules() if isinstance(mod, nn.BatchNorm2d))
                    model.b4_vis.to(device)
                    assert fold_diff < 5e-5 and n_bn == 0, f"QARepVGG fold failed: diff={fold_diff}, n_bn={n_bn}"
                receipt["stages"][st_name] = {
                    "irepa_loss": round(last_loss, 6), "best_irepa_ema": round(best_m2b_ema, 6) if math.isfinite(best_m2b_ema) else None,
                    "best_step": best_m2b_step, "rolled_back": m2b_rolled_back, "svvp_ortho": round(last_svvp, 6),
                    "bn_fold_diff": round(fold_diff, 8), "residual_bn": n_bn,
                    "opt": opt_info, "dead_init": _check_dead_init_v500(model, ("b4_vis",)),
                }

        elif st_name == "m3a-omni":
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == spine_sha, "spine_sha256 drifted before M3a!"
            # Pre-m3a Quant-Mode Sync to SSOT `eff_plan` BEFORE attaching/running Omni-LoRA!
            plan_m3a_ov = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
            apply_plan_quant_modes_inplace(model, plan_m3a_ov)
            # Snapshot pure-text baseline output BEFORE attaching Block-3 Omni-LoRA
            chk_tb = next(iter(t_cal_eval))
            model.eval()
            with torch.no_grad():
                ref_txt_z = model.forward_text(
                    chk_tb["token_ids"][:1].to(device, dtype=torch.int32),
                    chk_tb["attn_mask"][:1].to(device, dtype=torch.float32),
                    chk_tb["eg_ids"][:1].to(device, dtype=torch.int32),
                    chk_tb["tok_side20"][:1].to(device, dtype=torch.float32),
                )["z_ai"].detach().cpu().float().contiguous()
            has_lora_already = any(".lora_a" in n for n, _ in model.named_parameters())
            if has_lora_already:
                n_lora = sum(1 for n, _ in model.named_parameters() if ".lora_a" in n)
                if bool(getattr(args, "reset_omni_lora", False)):
                    with torch.no_grad():
                        for n_lr, p_lr in model.named_parameters():
                            if ".lora_b" in n_lr:
                                p_lr.zero_()
                            elif ".lora_a" in n_lr:
                                nn.init.kaiming_uniform_(p_lr, a=math.sqrt(5.0))
                    _invalidate_model_caches(model)
                    print(f"[m3a-omni] Reset {n_lora} Omni-LoRA adapters cleanly (lora_b=0, W_base untouched)", flush=True)
            else:
                n_lora = model.attach_omni_lora(rank=4 if args.smoke_test else 16, alpha=8.0 if args.smoke_test else 32.0, freeze_base=True)
            plan_m3a_ov = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
            apply_plan_quant_modes_inplace(model, plan_m3a_ov)

            # Freeze spine, b5_sys2, meta_head, AND b2_aud.{ctc_bot, ctc_blank_proj, vad_head, ctc_han_proj}!
            freeze_prefixes(model, ("b0_r0", "b1_text", "b5_sys2", "meta_head"), ("b2_aud", "b3_omni_tmp", "b4_vis"))
            _m3a_b2_frozen = ("b2_aud.ctc_bot", "b2_aud.ctc_blank_proj", "b2_aud.vad_head", "b2_aud.ctc_han_proj")
            for n, p in model.named_parameters():
                if ".lora_" in n:
                    p.requires_grad_(True)
                elif n.startswith(_m3a_b2_frozen):
                    p.requires_grad_(False)
            # Standalone local CoT 256-d projector (outside model per #621 §1)
            cot_proj = nn.Linear(cfg.dim, 256, bias=False).to(device)
            m3a_peak_lr = float(args.lr) if ((not args.smoke_test) and len(stages_to_run) == 1 and float(args.lr) <= 1.5e-4) else float(args.lr * 0.5)
            m3a_lr_mults = [
                ("b2_aud.pair_proj", 0.80),
                ("b2_aud.pre_l6_aud", 0.80),
                ("b2_aud.pre_cbm_aud2", 0.80),
                ("b2_aud.", 0.15),
                ("b4_vis.", 0.30),
            ]
            opt, opt_info = build_decay_aware_optimizer_v500(
                model, peak_lr=m3a_peak_lr, weight_decay=0.01, lr_multipliers=m3a_lr_mults,
            )
            opt.add_param_group({"params": list(cot_proj.parameters()), "lr": m3a_peak_lr, "base_lr": m3a_peak_lr, "weight_decay": 0.01})
            m3a_l2sp = _build_l2sp_anchors(
                model,
                [
                    ("b2_aud.pair_proj", 0.0),
                    ("b2_aud.pre_l6_aud", 0.0),
                    ("b2_aud.pre_cbm_aud2", 0.0),
                    ("b2_aud.", 3e-4),
                    ("b4_vis.", 1e-4),
                ],
                exclude_substrings=(".lora_",),
            )
            w_m3a = min(150, max(1, n_steps // 12))
            st_m3a = max(1, int(n_steps * 0.475))
            dc_m3a = max(1, n_steps - w_m3a - st_m3a)
            wsd_m3a = WsdLrScheduleV500(m3a_peak_lr, m3a_peak_lr * 0.05, w_m3a, st_m3a, dc_m3a, decay_kind="cosine")
            m3a_best_sel = float("-inf")
            m3a_best_step = 0
            snap_m3a = PreallocatedSnapshotPoolV500(model, max_slots=2)
            omni_pauc_bank: List[torch.Tensor] = []
            model.train()
            cot_proj.train()
            last_m_o: Dict[str, float] = {}
            t_m3a = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                is_m3a_log = (s == 1 or s % log_every == 0 or s == n_steps)
                _set_optimizer_lr_ratio(opt, wsd_m3a.lr_at(s) / max(m3a_peak_lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                ob = o_train_cyc.next_batch()
                wb = _move_omni_batch_for_model(ob, device)
                wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                # 50/50 Live/VOD training balance!
                is_live = (s % 2 == 0)
                B_o = int(wb["mel"].shape[0])
                w_ids = (
                    [f"w{i}" for i in range(B_o)]
                    if (args.smoke_test or "window_id" not in ob)
                    else [str(x) for x in ob["window_id"]]
                )
                tb_m3 = teacher_reader.fetch_batch(w_ids, t12=max(1, int(wb["mel"].shape[1]) // 8), device=device, m3_only=True)
                w_m3_14d = _build_m3_window_weights_batch(ob, B_o, device)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_omni(wb, is_live=is_live)
                    bank_o = torch.cat(omni_pauc_bank, dim=0) if omni_pauc_bank else None
                    loss, m_o_cur = _compute_omni_loss_v500(
                        out, wb, pauc_bank=bank_o, pauc_w=0.12, collect_metrics=is_m3a_log,
                    )
                    if is_m3a_log:
                        last_m_o = m_o_cur
                    # Masked M3 CBM-14 soft teacher distillation (`cbm14_teacher_valid * w_m3_14d`, branchless zero-sync)
                    if "cbm14_logits" in out and "cbm14_teacher_logits" in tb_m3:
                        cbm_raw_t = tb_m3["cbm14_teacher_logits"].to(device, dtype=torch.float32, non_blocking=True)
                        cbm_valid = tb_m3.get(
                            "cbm14_teacher_valid",
                            (cbm_raw_t.abs().amax(dim=-1) > 1e-6).to(dtype=torch.float32),
                        ).to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
                        cbm_kd_m = (cbm_valid.unsqueeze(-1) * w_m3_14d).clamp(0.0, 1.0)
                        cbm_t = torch.sigmoid(cbm_raw_t)
                        per_cbm_kd = F.binary_cross_entropy_with_logits(out["cbm14_logits"].float(), cbm_t, reduction="none")
                        l_cbm_kd = (per_cbm_kd * cbm_kd_m).sum() / cbm_kd_m.sum().clamp_min(1.0)
                        loss = loss + 0.30 * l_cbm_kd
                        if is_m3a_log:
                            last_m_o["l_cbm_kd"] = float(l_cbm_kd.detach().item())
                    # M3 CoT 256-d cosine distillation (masked by `cot_valid_mask * w_m3_vis`, branchless zero-sync)
                    if "cot_slots_m4" in out and "cot_valid_mask" in tb_m3:
                        c_pred = cot_proj(out["cot_slots_m4"].float().mean(dim=1))
                        c_msk = tb_m3["cot_valid_mask"].to(device, dtype=torch.float32, non_blocking=True)
                        cot_win_w = w_m3_14d[:, 0].clamp(0.0, 1.0)
                        c_loss = loss.new_tensor(0.0)
                        c_cnt = loss.new_tensor(0.0)
                        for ci, ck in enumerate(("cot_emb_vl", "cot_emb_omni", "cot_emb_gemma")):
                            if ck in tb_m3 and c_msk.shape[-1] > ci:
                                cm_i = c_msk[:, ci].clamp(0.0, 1.0) * cot_win_w
                                c_tgt = tb_m3[ck].to(device, dtype=torch.float32, non_blocking=True)
                                c_loss = c_loss + ((1.0 - F.cosine_similarity(c_pred, c_tgt, dim=-1)) * cm_i).sum()
                                c_cnt = c_cnt + cm_i.sum()
                        l_cot = c_loss / c_cnt.clamp_min(1.0)
                        loss = loss + 0.25 * l_cot
                        if is_m3a_log:
                            last_m_o["l_cot"] = float(l_cot.detach().item())
                    if m3a_l2sp:
                        loss = loss + _compute_l2sp_loss(m3a_l2sp, device)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                with torch.no_grad():
                    vid_y_b = wb.get("video_mil_y", (wb["promo_y"].float().amax(dim=-1) > 0.5).float()).reshape(-1)
                    elig_b = wb.get("pauc_eligible", torch.ones_like(vid_y_b)).reshape(-1)
                    use_m_b = wb.get("use_mil_loss", torch.ones_like(vid_y_b)).reshape(-1)
                    neg_o_m = (vid_y_b < 0.5) & (elig_b > 0.5) & (use_m_b > 0.5)
                    if "video_mil_logit" in out:
                        o_z = out["video_mil_logit"].detach().float().reshape(-1).clamp(-10.0, 10.0)
                        omni_pauc_bank.append(torch.where(neg_o_m, o_z, o_z.new_full((), -1e4)))
                        if len(omni_pauc_bank) > 16:
                            omni_pauc_bank.pop(0)
                if (not args.smoke_test) and is_m3a_log:
                    dt = max(1e-3, time.perf_counter() - t_m3a)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[m3a-omni] step {s}/{n_steps} | loss={float(loss.detach().item()):.4f} | lr={wsd_m3a.lr_at(s):.2e} | best_sel={m3a_best_sel:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                if s >= min_save_step and (s % eval_every == 0 or s == n_steps):
                    cur_o_m = _eval_omni_fit_metrics(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
                    cur_o_sel = float(cur_o_m["composite"])
                    if cur_o_sel > m3a_best_sel:
                        m3a_best_sel = cur_o_sel
                        m3a_best_step = s
                        snap_m3a.save_into(0, model, tag="m3a_best", step=s, score=cur_o_sel)
                    if not args.smoke_test:
                        print(f"[m3a-omni:eval@{s}] comp={cur_o_sel:.5f} (live={cur_o_m['sel_live']:.4f}, vod={cur_o_m['sel_vod']:.4f}, mil_auc={cur_o_m['mil_auroc_vod']:.4f}) best={m3a_best_sel:.5f} @{m3a_best_step}", flush=True)
            m3a_floor_sel = float(getattr(args, "m3a_floor_sel", 0.0) or 0.0)
            m3a_ref_sel: Optional[float] = None
            m3a_ref_p = getattr(args, "m3a_ref_ckpt", None)
            if (not args.smoke_test) and m3a_ref_p and Path(m3a_ref_p).is_file():
                ref_sd_m3, _ = _load_init_ckpt_sd_v500(Path(m3a_ref_p))
                ref_m3 = MeguvizOmniV500Model(cfg).to(device)
                _attach_lora_if_present_in_sd(ref_m3, ref_sd_m3)
                ref_m3.load_state_dict({k: v.to(device) for k, v in ref_sd_m3.items()}, strict=False)
                ref_m3.eval()
                ref_o_m = _eval_omni_fit_metrics(ref_m3, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
                m3a_ref_sel = float(ref_o_m["composite"])
                eff_floor = max(m3a_floor_sel, m3a_ref_sel - 0.001)
                print(f"[m3a-omni] ref_ckpt={m3a_ref_p} sel_ref={m3a_ref_sel:.5f} -> eff_floor_sel={eff_floor:.5f}", flush=True)
                m3a_floor_sel = eff_floor
                del ref_m3, ref_sd_m3
            m3a_max_steps = int(getattr(args, "m3a_max_steps", 2200) or 2200)
            m3a_extended = False
            m3a_final_step = int(n_steps)
            if (not args.smoke_test) and (not math.isfinite(m3a_best_sel)) and n_steps > 0:
                cur_o_m = _eval_omni_fit_metrics(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
                m3a_best_sel = float(cur_o_m["composite"])
                m3a_best_step = int(n_steps)
                snap_m3a.save_into(0, model, tag="m3a_best", step=n_steps, score=m3a_best_sel)
            if (not args.smoke_test) and m3a_floor_sel > 0.0 and m3a_best_sel < m3a_floor_sel and m3a_max_steps > n_steps:
                extra_st = m3a_max_steps - n_steps
                m3a_extended = True
                m3a_final_step = int(m3a_max_steps)
                print(f"[m3a-omni] best_sel={m3a_best_sel:.5f} < floor={m3a_floor_sel:.5f} -> extending +{extra_st} steps (up to {m3a_max_steps})", flush=True)
                wsd_ext = WsdLrScheduleV500(m3a_peak_lr * 0.35, m3a_peak_lr * 0.03, max(1, extra_st // 15), max(1, extra_st // 3), max(1, extra_st - max(1, extra_st // 15) - max(1, extra_st // 3)), decay_kind="cosine")
                model.train()
                cot_proj.train()
                for s_ext in range(1, extra_st + 1):
                    s_tot = n_steps + s_ext
                    _set_optimizer_lr_ratio(opt, wsd_ext.lr_at(s_ext) / max(m3a_peak_lr, 1e-12))
                    opt.zero_grad(set_to_none=True)
                    ob = o_train_cyc.next_batch()
                    wb = _move_omni_batch_for_model(ob, device)
                    wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                    is_live = (s_tot % 2 == 0)
                    B_o = int(wb["mel"].shape[0])
                    w_ids = [str(x) for x in ob["window_id"]] if "window_id" in ob else [f"w{i}" for i in range(B_o)]
                    tb_m3 = teacher_reader.fetch_batch(w_ids, t12=max(1, int(wb["mel"].shape[1]) // 8), device=device, m3_only=True)
                    w_m3_14d = _build_m3_window_weights_batch(ob, B_o, device)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model.forward_omni(wb, is_live=is_live)
                        bank_o = torch.cat(omni_pauc_bank, dim=0) if omni_pauc_bank else None
                        loss, _ = _compute_omni_loss_v500(out, wb, pauc_bank=bank_o, pauc_w=0.12, collect_metrics=False)
                        if "cbm14_logits" in out and "cbm14_teacher_logits" in tb_m3:
                            cbm_raw_t = tb_m3["cbm14_teacher_logits"].to(device, dtype=torch.float32, non_blocking=True)
                            cbm_valid = tb_m3.get("cbm14_teacher_valid", (cbm_raw_t.abs().amax(dim=-1) > 1e-6).to(dtype=torch.float32)).to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
                            cbm_kd_m = (cbm_valid.unsqueeze(-1) * w_m3_14d).clamp(0.0, 1.0)
                            loss = loss + 0.30 * ((F.binary_cross_entropy_with_logits(out["cbm14_logits"].float(), torch.sigmoid(cbm_raw_t), reduction="none") * cbm_kd_m).sum() / cbm_kd_m.sum().clamp_min(1.0))
                        if m3a_l2sp:
                            loss = loss + _compute_l2sp_loss(m3a_l2sp, device)
                    (scaler.scale(loss) if scaler else loss).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    if s_tot % eval_every == 0 or s_ext == extra_st:
                        cur_o_m = _eval_omni_fit_metrics(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
                        cur_o_sel = float(cur_o_m["composite"])
                        if cur_o_sel > m3a_best_sel:
                            m3a_best_sel = cur_o_sel
                            m3a_best_step = s_tot
                            snap_m3a.save_into(0, model, tag="m3a_best", step=s_tot, score=cur_o_sel)
                        print(f"[m3a-omni:ext@{s_tot}] comp={cur_o_sel:.5f} best={m3a_best_sel:.5f}@{m3a_best_step}", flush=True)
            del m3a_l2sp

            # Gated dual-mode Soup (`best`, `tail`, `0.6*best + 0.4*tail`) on `cal_fit_v5`!
            m3a_soup_chosen = "final"
            m3a_soup_scores: Dict[str, float] = {}
            if 0 in snap_m3a.valid_indices():
                tail_o_sel = float(_eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp))
                snap_m3a.save_into(1, model, tag="m3a_tail", step=m3a_final_step, score=tail_o_sel)
                best_os_name = "best"
                best_os_val = float("-inf")
                best_os_pairs = [(0, 1.0)]
                for cname, cpairs in (("best", [(0, 1.0)]), ("tail", [(1, 1.0)]), ("soup_60_40", [(0, 0.6), (1, 0.4)])):
                    snap_m3a.apply_soup(model, cpairs, only_trainable=True)
                    sc_v = float(_eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp))
                    m3a_soup_scores[cname] = round(sc_v, 6)
                    if sc_v > best_os_val:
                        best_os_val = sc_v
                        best_os_name = cname
                        best_os_pairs = cpairs
                snap_m3a.apply_soup(model, best_os_pairs, only_trainable=True)
                m3a_soup_chosen = best_os_name
            # DO NOT fold b1_text Omni-LoRA into W_base! Keep Block-3 LoRA pure & unfolded (#607/#613).
            _invalidate_model_caches(model)
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == spine_sha, "M3a mutated pure Block-1 W_base!"
            model.eval()
            with torch.no_grad():
                post_txt_z = model.forward_text(
                    chk_tb["token_ids"][:1].to(device, dtype=torch.int32),
                    chk_tb["attn_mask"][:1].to(device, dtype=torch.float32),
                    chk_tb["eg_ids"][:1].to(device, dtype=torch.int32),
                    chk_tb["tok_side20"][:1].to(device, dtype=torch.float32),
                )["z_ai"].detach().cpu().float().contiguous()
            lora_txt_xor = int(np.bitwise_xor(ref_txt_z.view(torch.int32).numpy(), post_txt_z.view(torch.int32).numpy()).max())
            assert lora_txt_xor == 0, f"M3a Omni-LoRA drifted pure forward_text: xor={lora_txt_xor}"
            if not args.smoke_test:
                _save_fp16_master(model, work_dir / "m3a_fp16_master.pt", {"stage": "m3a-omni", "best_sel": m3a_best_sel, "soup": m3a_soup_chosen})
            receipt["stages"][st_name] = {
                "n_lora_layers": n_lora, "best_step": m3a_best_step, "best_sel": round(m3a_best_sel, 6) if math.isfinite(m3a_best_sel) else None,
                "soup": {"chosen": m3a_soup_chosen, "scores": m3a_soup_scores},
                "lora_text_u32_xor": lora_txt_xor, "metrics": last_m_o, "opt": opt_info,
                "dead_init": _check_dead_init_v500(model, ("b3_omni_tmp",)),
            }

        elif st_name == "m4a-lardo-qat":
            plan_m4a_ov = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
            apply_plan_quant_modes_inplace(model, plan_m4a_ov)
            freeze_prefixes(model, ("b0_r0", "b1_text", "b4_vis", "b5_sys2", "meta_head"), ("b2_aud", "b3_omni_tmp"))
            _m4a_b2_frozen = ("b2_aud.ctc_bot", "b2_aud.ctc_blank_proj", "b2_aud.vad_head", "b2_aud.ctc_han_proj")
            for n, p in model.named_parameters():
                if ".lora_" in n:
                    p.requires_grad_(True)
                elif n.startswith(_m4a_b2_frozen):
                    p.requires_grad_(False)
            m4a_qat_lr = float(args.lr) if ((not args.smoke_test) and len(stages_to_run) == 1 and float(args.lr) <= 5e-5) else max(1e-6, float(args.lr) * 0.08)
            opt, _ = build_decay_aware_optimizer_v500(model, peak_lr=m4a_qat_lr, weight_decay=0.01)
            qat_rep = _run_lardo_and_guarded_qat(
                model,
                stage_name="m4a",
                prefix_scope=("b2_aud", "b3_omni_tmp", "b4_vis"),
                scope_blocks={2, 3, 4},
                plan_name=eff_plan,
                eval_fn=lambda: float(_eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=False)),
                step_fn=lambda st_i, _ref, _anc: _omni_single_step(
                    model, opt, o_train_cyc.next_batch(), mel_ext, device, amp_dtype, use_amp, scaler, gen,
                    step_idx=st_i, ref_model=_ref, l2sp_anchors=_anc,
                ),
                qat_steps=n_qat,
                work_dir=work_dir,
                opt=opt,
                qat_peak_lr=m4a_qat_lr,
                l2sp_lambda=1e-4,
            )
            block234_sha = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            est = _estimate_plan_budget_v500(model, plan_m4a_ov)
            receipt["stages"][st_name] = {"lardo_plan_name": eff_plan, "qat": qat_rep, "block234_sha256": block234_sha, "budget_est": est}

        elif st_name == "m3b-sys2":
            # Step 1: Apply TRUE `pack_mgvz12a_v21 -> unpack_mgvz12a_v21` roundtrip to frozen b0..b4 under SSOT `eff_plan`!
            plan_s2_ov = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
            apply_plan_quant_modes_inplace(model, plan_s2_ov)
            b04_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            b04_rt_sd, _b04_sha, _ = _apply_true_mgvz_roundtrip_to_sd(model, b04_sd_cpu, plan_s2_ov, scope_blocks={0, 1, 2, 3, 4})
            model.load_state_dict({k: v.to(device) for k, v in b04_rt_sd.items()}, strict=True)
            _invalidate_model_caches(model)
            del b04_sd_cpu, b04_rt_sd

            pre_spine = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            pre_b234 = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis", "meta_head"), ("b5_sys2",))
            for n, p in model.named_parameters():
                if not n.startswith("b5_sys2."):
                    p.requires_grad_(False)
            # RC-08 clean start: guarantee zero residual delta at step 0 before cached FP32 training!
            with torch.no_grad():
                model.b5_sys2.delta_head.weight.zero_()

            # Step 2: Single-pass memmap-backed FP32 feature cache (`run_sys2=False`, 0 FP16 cache noise!)
            sys2_cache_td = tempfile.TemporaryDirectory(prefix="v500_sys2_cache_")

            def _extract_sys2_cache(loader: Any, split_tag: str) -> Dict[str, Any]:
                n_est = len(loader.dataset) if hasattr(loader, "dataset") and hasattr(loader.dataset, "__len__") else 0
                use_memmap = (not args.smoke_test) and (n_est > 256)
                mm_dir = Path(sys2_cache_td.name)
                arrs: Dict[str, Any] = {}
                h_l: List[torch.Tensor] = []
                roi_l: List[torch.Tensor] = []
                vs_l: List[torch.Tensor] = []
                rm_l: List[torch.Tensor] = []
                z1_l: List[torch.Tensor] = []
                ym_l: List[torch.Tensor] = []
                um_l: List[torch.Tensor] = []
                cursor = 0
                model.eval()
                with torch.no_grad(), _tf32_disabled_scope():
                    for ob in loader:
                        wb = _move_omni_batch_for_model(ob, device)
                        wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                        # Pure IEEE FP32 (TF32=0, autocast=False) matching Step-4 OOF & FP32 b5_sys2 training!
                        out = model.forward_omni(wb, is_live=False, run_sys2=False)
                        h_t = out.get("h_1hz")
                        roi_t = out.get("feat_roi")
                        if h_t is None or roi_t is None:
                            continue
                        T_out = int(out["promo_logit_1hz"].shape[1])
                        v1 = _extract_valid_1hz_tensor(wb, T_out, device)
                        z_sys1 = compute_canonical_vid_sys1_v500(out["promo_logit_1hz"], v1, out["video_mil_logit"])
                        vid_y = wb.get("video_mil_y", (wb["promo_y"].float().amax(dim=-1) > 0.5).float()).to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
                        use_m = wb.get("use_mil_loss", torch.ones_like(vid_y)).to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
                        B_c = int(h_t.shape[0])
                        n_roi = int(roi_t.shape[1])
                        vm_raw = out.get("roi_mask", wb.get("vis_frame_mask", wb.get("vis_mask")))
                        if isinstance(vm_raw, torch.Tensor):
                            vm = vm_raw.to(device, dtype=torch.float32, non_blocking=True)
                            if vm.ndim == 2 and int(vm.shape[1]) != n_roi:
                                if n_roi % max(1, int(vm.shape[1])) == 0:
                                    vm = vm.unsqueeze(-1).expand(-1, -1, n_roi // int(vm.shape[1])).reshape(B_c, n_roi)
                                else:
                                    vm = F.interpolate(vm.unsqueeze(1), size=n_roi, mode="nearest").squeeze(1)
                        else:
                            vm = torch.ones((B_c, n_roi), device=device, dtype=torch.float32)
                        h_cpu = h_t.to(device="cpu", dtype=torch.float32)
                        roi_cpu = roi_t.to(device="cpu", dtype=torch.float32)
                        vs_cpu = v1.to(device="cpu", dtype=torch.float32)
                        rm_cpu = vm.to(device="cpu", dtype=torch.float32)
                        z1_cpu = z_sys1.to(device="cpu", dtype=torch.float32)
                        ym_cpu = vid_y.to(device="cpu", dtype=torch.float32)
                        um_cpu = use_m.to(device="cpu", dtype=torch.float32)
                        if use_memmap:
                            if not arrs:
                                cap_n = max(n_est, B_c)
                                arrs["h_1hz"] = np.memmap(str(mm_dir / f"sys2_{split_tag}_h.fp32"), dtype="float32", mode="w+", shape=(cap_n, int(h_cpu.shape[1]), int(h_cpu.shape[2])))
                                arrs["feat_roi"] = np.memmap(str(mm_dir / f"sys2_{split_tag}_roi.fp32"), dtype="float32", mode="w+", shape=(cap_n, int(roi_cpu.shape[1]), int(roi_cpu.shape[2])))
                                arrs["valid_sec"] = np.empty((cap_n, int(vs_cpu.shape[1])), dtype=np.float32)
                                arrs["roi_mask"] = np.empty((cap_n, int(rm_cpu.shape[1])), dtype=np.float32)
                                arrs["z_vid_sys1"] = np.empty((cap_n,), dtype=np.float32)
                                arrs["video_mil_y"] = np.empty((cap_n,), dtype=np.float32)
                                arrs["use_mil_loss"] = np.empty((cap_n,), dtype=np.float32)
                            end_i = min(int(arrs["z_vid_sys1"].shape[0]), cursor + B_c)
                            take_n = end_i - cursor
                            if take_n > 0:
                                arrs["h_1hz"][cursor:end_i] = h_cpu[:take_n].numpy()
                                arrs["feat_roi"][cursor:end_i] = roi_cpu[:take_n].numpy()
                                arrs["valid_sec"][cursor:end_i] = vs_cpu[:take_n].numpy()
                                arrs["roi_mask"][cursor:end_i] = rm_cpu[:take_n].numpy()
                                arrs["z_vid_sys1"][cursor:end_i] = z1_cpu[:take_n].numpy()
                                arrs["video_mil_y"][cursor:end_i] = ym_cpu[:take_n].numpy()
                                arrs["use_mil_loss"][cursor:end_i] = um_cpu[:take_n].numpy()
                                cursor = end_i
                        else:
                            h_l.append(h_cpu)
                            roi_l.append(roi_cpu)
                            vs_l.append(vs_cpu)
                            rm_l.append(rm_cpu)
                            z1_l.append(z1_cpu)
                            ym_l.append(ym_cpu)
                            um_l.append(um_cpu)
                if use_memmap and arrs:
                    arrs["h_1hz"].flush()
                    arrs["feat_roi"].flush()
                    return {
                        "h_1hz": arrs["h_1hz"][:cursor],
                        "feat_roi": arrs["feat_roi"][:cursor],
                        "valid_sec": torch.from_numpy(arrs["valid_sec"][:cursor]),
                        "roi_mask": torch.from_numpy(arrs["roi_mask"][:cursor]),
                        "z_vid_sys1": torch.from_numpy(arrs["z_vid_sys1"][:cursor]),
                        "video_mil_y": torch.from_numpy(arrs["video_mil_y"][:cursor]),
                        "use_mil_loss": torch.from_numpy(arrs["use_mil_loss"][:cursor]),
                    }
                return {
                    "h_1hz": torch.cat(h_l, dim=0) if h_l else torch.zeros((0, 8, cfg.dim), dtype=torch.float32),
                    "feat_roi": torch.cat(roi_l, dim=0) if roi_l else torch.zeros((0, 4, cfg.dim), dtype=torch.float32),
                    "valid_sec": torch.cat(vs_l, dim=0) if vs_l else torch.zeros((0, 8), dtype=torch.float32),
                    "roi_mask": torch.cat(rm_l, dim=0) if rm_l else torch.zeros((0, 4), dtype=torch.float32),
                    "z_vid_sys1": torch.cat(z1_l, dim=0) if z1_l else torch.zeros((0,), dtype=torch.float32),
                    "video_mil_y": torch.cat(ym_l, dim=0) if ym_l else torch.zeros((0,), dtype=torch.float32),
                    "use_mil_loss": torch.cat(um_l, dim=0) if um_l else torch.zeros((0,), dtype=torch.float32),
                }

            def _slice_sys2_arr(arr: Any, idx: Any) -> torch.Tensor:
                if isinstance(arr, torch.Tensor):
                    return arr[idx].to(device, dtype=torch.float32, non_blocking=True)
                return torch.from_numpy(np.array(arr[idx], copy=True)).to(device, dtype=torch.float32, non_blocking=True)

            text_only_oof = bool(getattr(args, "text_only_oof", False))
            sys2_adopted = False
            sys2_vid_weight = 0.0
            base_s2_bce = 0.0
            best_s2_bce = 0.0
            base_s2_auc = 0.0
            best_s2_auc = 0.0
            base_s2_ap = 0.0
            best_s2_ap = 0.0
            best_pos_dz = 0.0
            best_neg_dz = 0.0
            best_s2_step = 0
            last_sys2 = 0.0
            cache_sec = 0.0
            n_tr_c = 0
            n_va_c = 0
            opt_info = {"skipped_text_only_oof": True} if text_only_oof else {}
            if text_only_oof:
                try:
                    sys2_cache_td.cleanup()
                except Exception:
                    pass
                print("[m3b-sys2] --text-only-oof active: skipping video Sys2 caching/training -> direct TF32=0 full-MGVZ text OOF!", flush=True)
            else:
              try:
                t_cache0 = time.perf_counter()
                tr_cache = _extract_sys2_cache(o_train_loader, "tr")
                va_cache = _extract_sys2_cache(o_cal_eval, "va")
                cache_sec = time.perf_counter() - t_cache0
                n_tr_c = int(tr_cache["z_vid_sys1"].shape[0])
                n_va_c = int(va_cache["z_vid_sys1"].shape[0])

                # Step 3: RC-08 FP32 cached training w/ pre-fit frozen Platt + PairwiseRank + 0.02*E[dz^2] + 0.10*mean(dz)^2!
                s2_steps = 2 if args.smoke_test else (int(args.steps) if (len(stages_to_run) == 1 and int(args.steps) > 0 and int(args.steps) != 1600) else 1200)
                s2_peak_lr = float(args.lr) if ((not args.smoke_test) and len(stages_to_run) == 1 and float(args.lr) <= 2e-4) else float(args.lr * 0.5)
                opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=s2_peak_lr, weight_decay=0.02)
                # Pre-fit frozen 1D Platt (platt_a, platt_b) on tr_cache["z_vid_sys1"] (<3ms) so step-1 has zero intercept lag!
                platt_a = nn.Parameter(torch.tensor(1.0, device=device, dtype=torch.float32))
                platt_b = nn.Parameter(torch.tensor(0.0, device=device, dtype=torch.float32))
                if n_tr_c >= 4:
                    z1_tr_all = tr_cache["z_vid_sys1"].to(device, dtype=torch.float32)
                    ym_tr_all = tr_cache["video_mil_y"].to(device, dtype=torch.float32).clamp(0.0, 1.0)
                    um_tr_all = tr_cache["use_mil_loss"].to(device, dtype=torch.float32) > 0.5
                    if bool(um_tr_all.any()):
                        z1_fit = z1_tr_all[um_tr_all]
                        ym_fit = ym_tr_all[um_tr_all]
                        opt_pl = torch.optim.Adam([platt_a, platt_b], lr=0.25)
                        for _ in range(150):
                            opt_pl.zero_grad(set_to_none=True)
                            l_pl = F.binary_cross_entropy_with_logits(platt_a.clamp(0.25, 4.0) * z1_fit + platt_b, ym_fit)
                            l_pl.backward()
                            opt_pl.step()
                        del opt_pl
                platt_a.requires_grad_(False)
                platt_b.requires_grad_(False)
                w_s2 = max(1, s2_steps // 12)
                st_s2 = max(1, int(s2_steps * 0.45))
                dc_s2 = max(1, s2_steps - w_s2 - st_s2)
                wsd_s2 = WsdLrScheduleV500(s2_peak_lr, s2_peak_lr * 0.05, w_s2, st_s2, dc_s2, decay_kind="cosine")
                b5_sig = inspect.signature(model.b5_sys2.forward).parameters
                has_b5_masks = ("sec_mask" in b5_sig) and ("roi_mask" in b5_sig)

                def _call_b5(h_in: torch.Tensor, r_in: torch.Tensor, sm_in: torch.Tensor, rm_in: torch.Tensor) -> torch.Tensor:
                    if has_b5_masks:
                        return model.b5_sys2(h_in, r_in, sec_mask=sm_in, roi_mask=rm_in)
                    return model.b5_sys2(h_in, r_in)

                @torch.no_grad()
                def _eval_cached_sys2_val() -> Tuple[float, float, float, float, float]:
                    if n_va_c == 0:
                        return 0.0, 0.5, 0.0, 0.0, 0.0
                    model.b5_sys2.eval()
                    preds_v: List[torch.Tensor] = []
                    dzs_v: List[torch.Tensor] = []
                    bs_v = 64
                    for i0 in range(0, n_va_c, bs_v):
                        i1 = min(n_va_c, i0 + bs_v)
                        sl_v = slice(i0, i1)
                        h_b = _slice_sys2_arr(va_cache["h_1hz"], sl_v)
                        r_b = _slice_sys2_arr(va_cache["feat_roi"], sl_v)
                        sm_b = va_cache["valid_sec"][i0:i1].to(device, dtype=torch.float32, non_blocking=True)
                        rm_b = va_cache["roi_mask"][i0:i1].to(device, dtype=torch.float32, non_blocking=True)
                        z1_b = va_cache["z_vid_sys1"][i0:i1].to(device, dtype=torch.float32, non_blocking=True)
                        dz_b = _call_b5(h_b, r_b, sm_b, rm_b).float().reshape(-1)
                        preds_v.append((z1_b + dz_b).cpu())
                        dzs_v.append(dz_b.cpu())
                    pred_all = torch.cat(preds_v, dim=0)
                    dz_all = torch.cat(dzs_v, dim=0)
                    ym_v = va_cache["video_mil_y"]
                    um_v = va_cache["use_mil_loss"]
                    m_v = um_v > 0.5
                    if not bool(m_v.any()):
                        return 0.0, 0.5, 0.0, 0.0, 0.0
                    pm = pred_all[m_v]
                    ym = ym_v[m_v].clamp(0.0, 1.0)
                    dm = dz_all[m_v]
                    bce_v = float(F.binary_cross_entropy_with_logits(pm, ym).item())
                    yn_np = ym.numpy()
                    pm_np = pm.numpy()
                    auc_v = _roc_auc_np(yn_np, pm_np)
                    ap_v = _average_precision_np(yn_np, pm_np)
                    pos_m = yn_np > 0.5
                    neg_m = ~pos_m
                    pos_dz = float(dm.numpy()[pos_m].mean()) if bool(pos_m.any()) else 0.0
                    neg_dz = float(dm.numpy()[neg_m].mean()) if bool(neg_m.any()) else 0.0
                    return bce_v, auc_v, ap_v, pos_dz, neg_dz

                # Baseline with exact zero delta_head.weight (pure Sys1!)
                base_s2_bce, base_s2_auc, base_s2_ap, _, _ = _eval_cached_sys2_val()
                best_s2_sd = {k: v.detach().cpu().clone() for k, v in model.b5_sys2.state_dict().items()}
                best_s2_bce = base_s2_bce
                best_s2_auc = base_s2_auc
                best_s2_ap = base_s2_ap
                best_s2_rank_obj = base_s2_auc + 0.5 * base_s2_ap
                best_s2_step = 0
                s2_bs = min(max(2, n_tr_c), 64 if not args.smoke_test else 2)
                s2_rng = np.random.default_rng(args.seed + 303)
                last_sys2 = base_s2_bce
                t_s2 = time.perf_counter()
                s2_eval_every = 1 if args.smoke_test else max(25, s2_steps // 12)
                for s in range(1, s2_steps + 1):
                    if n_tr_c == 0:
                        break
                    model.b5_sys2.train()
                    _set_optimizer_lr_ratio(opt, wsd_s2.lr_at(s) / max(s2_peak_lr, 1e-12))
                    opt.zero_grad(set_to_none=True)
                    idx_b = s2_rng.integers(0, n_tr_c, size=s2_bs)
                    h_b = F.dropout(_slice_sys2_arr(tr_cache["h_1hz"], idx_b), p=0.1, training=True)
                    r_b = F.dropout(_slice_sys2_arr(tr_cache["feat_roi"], idx_b), p=0.1, training=True)
                    sm_b = tr_cache["valid_sec"][idx_b].to(device, dtype=torch.float32, non_blocking=True)
                    rm_b = tr_cache["roi_mask"][idx_b].to(device, dtype=torch.float32, non_blocking=True)
                    z1_b = tr_cache["z_vid_sys1"][idx_b].to(device, dtype=torch.float32, non_blocking=True)
                    ym_b = tr_cache["video_mil_y"][idx_b].to(device, dtype=torch.float32, non_blocking=True)
                    um_b = tr_cache["use_mil_loss"][idx_b].to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
                    dz_b = _call_b5(h_b, r_b, sm_b, rm_b).float().reshape(-1)
                    s_sum = z1_b + dz_b
                    # Joint-Sum Platt BCE + PairwiseRank + 0.02 * E[dz^2] zero-centering reg!
                    pred_cal = platt_a.clamp(0.25, 4.0) * s_sum + platt_b
                    per_bce = F.binary_cross_entropy_with_logits(pred_cal, ym_b.clamp(0.0, 1.0), reduction="none")
                    l_bce = (per_bce * um_b).sum() / um_b.sum().clamp_min(1.0)
                    pm_s2 = (ym_b > 0.5) & (um_b > 0.5)
                    nm_s2 = (ym_b <= 0.5) & (um_b > 0.5)
                    pw_s2 = pm_s2.float()[:, None] * nm_s2.float()[None, :]
                    l_rank = (F.softplus(1.0 - (s_sum[:, None] - s_sum[None, :])) * pw_s2).sum() / pw_s2.sum().clamp_min(1.0)
                    l_dz_reg = (dz_b.square() * um_b).sum() / um_b.sum().clamp_min(1.0)
                    l_dz_mean = ((dz_b * um_b).sum() / um_b.sum().clamp_min(1.0)).square()
                    loss_s2 = l_bce + 0.50 * l_rank + 0.02 * l_dz_reg + 0.10 * l_dz_mean
                    (scaler.scale(loss_s2) if scaler else loss_s2).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    if s % s2_eval_every == 0 or s == s2_steps:
                        last_sys2 = float(loss_s2.detach().item())
                        vbce, vauc, vap, pdz, ndz = _eval_cached_sys2_val()
                        rank_obj = vauc + 0.5 * vap
                        if math.isfinite(rank_obj) and (pdz > ndz) and (rank_obj > best_s2_rank_obj):
                            best_s2_rank_obj = rank_obj
                            best_s2_bce = vbce
                            best_s2_auc = vauc
                            best_s2_ap = vap
                            best_pos_dz = pdz
                            best_neg_dz = ndz
                            best_s2_step = s
                            best_s2_sd = {k: v.detach().cpu().clone() for k, v in model.b5_sys2.state_dict().items()}
                        if (not args.smoke_test) and (s == s2_eval_every or s % max(1, s2_steps // 6) == 0 or s == s2_steps):
                            print(
                                f"[m3b-sys2:cached] step {s}/{s2_steps} | tr={last_sys2:.4f} va_auc={vauc:.4f} va_ap={vap:.4f} "
                                f"dz(pos={pdz:+.3f},neg={ndz:+.3f}) (best_auc={best_s2_auc:.4f} @{best_s2_step})",
                                flush=True,
                            )
                # Hard cal_fit_v5 Ratchet: adopt ONLY if AUROC >= base+1e-4 AND AP >= base AND pos_mean(dz) > neg_mean(dz)!
                sys2_adopted = bool(
                    (not args.smoke_test)
                    and best_s2_step > 0
                    and (best_s2_auc >= base_s2_auc + 1e-4)
                    and (best_s2_ap >= base_s2_ap)
                    and (best_pos_dz > best_neg_dz)
                )
                if sys2_adopted:
                    model.b5_sys2.load_state_dict({k: v.to(device) for k, v in best_s2_sd.items()}, strict=True)
                    sys2_vid_weight = 1.0
                else:
                    # Guaranteed 0-regression fallback: zero delta_head.weight & decouple sys2_vid_weight=0.0!
                    with torch.no_grad():
                        model.b5_sys2.delta_head.weight.zero_()
                    sys2_vid_weight = 0.0
                _invalidate_model_caches(model)
                _write_json_atomic(work_dir / "sys2_gate.json", {
                    "sys2_adopted": sys2_adopted,
                    "sys2_vid_weight": sys2_vid_weight,
                    "base_val_auc": round(base_s2_auc, 6),
                    "best_val_auc": round(best_s2_auc, 6),
                    "base_val_ap": round(base_s2_ap, 6),
                    "best_val_ap": round(best_s2_ap, 6),
                    "best_pos_dz_mean": round(best_pos_dz, 6),
                    "best_neg_dz_mean": round(best_neg_dz, 6),
                })
                del tr_cache, va_cache, platt_a, platt_b
              finally:
                try:
                    sys2_cache_td.cleanup()
                except Exception:
                    pass
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == pre_spine, "M3b mutated frozen spine!"
            assert _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis")) == pre_b234, "M3b mutated frozen b2..b4!"

            # Step 4: True FULL-MGVZ (b0..b5) roundtrip & Zero-Drift OOF emission under TF32=0!
            oof_written: Optional[str] = None
            oof_mgvz_sha256: str = ""
            n_q3_clean: int = 0
            n_q3_meta: int = 0
            omni_meta_match_rate: float = 0.0
            with _tf32_disabled_scope():
                model.eval()
                model.fold_lora_weff_inplace(include_b1_text=False)
                model.reparameterize_inplace()
                model.zero_engram_row0_and_grads()
                # Snapshot exact pre-pack FP32 state_dict (saved to handoff_m3b-sys2.pt so m4b export matches BIT-FOR-BIT!)
                pre_pack_sd_cpu = {
                    k: (v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone())
                    for k, v in model.state_dict().items()
                }
                full_ov_s2 = _unwrap_plan_codec_overrides(model, plan_name=eff_plan)
                unpacked_sd_cpu, oof_mgvz_sha256, _ = _apply_true_mgvz_roundtrip_to_sd(
                    model, pre_pack_sd_cpu, full_ov_s2, scope_blocks=None,
                )
                (work_dir / "oof_mgvz_sha256.txt").write_text(oof_mgvz_sha256 + "\n", encoding="utf-8")

                if not args.smoke_test:
                    # Load EXACT MGVZ-unpacked b0..b5 weights for zero-drift OOF emission!
                    model.load_state_dict({k: v.to(device) for k, v in unpacked_sd_cpu.items()}, strict=True)
                    _invalidate_model_caches(model)
                    model.eval()

                    def _collect_text_oof(loader: Any, recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                        z_ai_l, y_ai_l, up_ai_l, vid_ai_l, idx_ai_l = [], [], [], [], []
                        z_pr_l, y_pr_l, up_pr_l, vid_pr_l, idx_pr_l = [], [], [], [], []
                        zq3_l, tq3_l, zpre_l, zood_l, zcs_l, is_cs_ai_l = [], [], [], [], [], []
                        # Row-aligned packed R0 peak_rel & clean texts for [ARB-4] L<=1024 focal OOF capture
                        row_pk_l: List[float] = []
                        row_ct_l: List[str] = []
                        q3_gidx_l, pre_gidx_l, ood_gidx_l, cs_gidx_l = [], [], [], []
                        canon_fn = getattr(_fd, "canonicalize_text_v500", None)
                        eff_loader = loader
                        pk_fv_o: Optional[np.ndarray] = None
                        # 0-ABI R0-guided 3-zone foveation on n_raw > 510 (exact parity with eval CUDA & ONNX!)
                        if (
                            tok_obj is not None
                            and "r0" in model.b0_r0
                            and recs
                            and any(len(str(r.get("text") or "")) >= 260 for r in recs)
                        ):
                            ct_fv_o = [
                                str(canon_fn(str(r.get("text") or ""))[0]) if callable(canon_fn) else str(r.get("text") or "")
                                for r in recs
                            ]
                            pk_fv_o = _tr_compute_r0_focal_peak_rel_v500(
                                ct_fv_o,
                                tok_o=tok_obj,
                                max_len=cfg.max_len,
                                r0_max_len=1024,
                                min_chars=260,
                                engram_prime_mod=cfg.engram_prime_mod,
                                model_r0=model.b0_r0["r0"],
                                device=device,
                                batch_size=64,
                            )
                            if bool(np.any(np.isfinite(pk_fv_o))):
                                recs_fv_o = [dict(r) for r in recs]
                                for _ifv, _pkv in enumerate(pk_fv_o):
                                    if math.isfinite(float(_pkv)):
                                        recs_fv_o[_ifv]["r0_ai_peak_rel"] = float(_pkv)
                                ds_fv_o = TextCommentDatasetV500(
                                    recs_fv_o,
                                    max_len=cfg.max_len,
                                    engram_prime_mod=cfg.engram_prime_mod,
                                    tokenizer_path=args.vocab_path,
                                    charlm_path=args.charlm_path,
                                    emit_e1=False,
                                )
                                _nw_fv = int(getattr(loader, "num_workers", 0) or 0)
                                eff_loader = DataLoader(
                                    ds_fv_o,
                                    batch_size=int(getattr(loader, "batch_size", micro_bs) or micro_bs),
                                    shuffle=False,
                                    num_workers=_nw_fv,
                                    pin_memory=torch.cuda.is_available(),
                                    collate_fn=collate_text_v500,
                                    persistent_workers=False,
                                )
                        row_cursor = 0
                        with torch.no_grad():
                            for tb in eff_loader:
                                t_ids_c, t_msk_c, eg_c, ts20_c, _ = _trim_text_batch_leff_v500(
                                    tb["token_ids"], tb["attn_mask"], tb["eg_ids"], tb["tok_side20"]
                                )
                                out_t = model.forward_text(
                                    t_ids_c.to(device, dtype=torch.int32),
                                    t_msk_c.to(device, dtype=torch.float32),
                                    eg_c.to(device, dtype=torch.int32),
                                    ts20_c.to(device, dtype=torch.float32),
                                )
                                z_ai_t_out = out_t["z_ai"].float()
                                z_pr_t_out = out_t["z_pr"].float()
                                # Match deployed EBA-H post-skeleton arbitration bit-for-bit (exact identity when inactive!)
                                if "eba_ai" in model.b0_r0 and "z_r0" in out_t:
                                    z_ai_t_out = model.b0_r0["eba_ai"](out_t["z_r0"].float(), z_ai_t_out).float()  # type: ignore[operator]
                                if "eba_pr" in model.b0_r0 and "z_r0_pr" in out_t:
                                    z_pr_t_out = model.b0_r0["eba_pr"](out_t["z_r0_pr"].float(), z_pr_t_out).float()  # type: ignore[operator]
                                zai = z_ai_t_out.detach().cpu().numpy().reshape(-1)
                                zpr = z_pr_t_out.detach().cpu().numpy().reshape(-1)
                                # Capture packed R0 span peak_rel for <=510-token rows
                                r0_sp_np = out_t["r0_span_ai"].detach().cpu().numpy().astype(np.float64) if "r0_span_ai" in out_t else None
                                msk_np = t_msk_c.numpy()
                                raw_l = tb.get("raw_text", [""] * zai.size)
                                for ri in range(zai.size):
                                    g_idx = row_cursor + ri
                                    rr_t = recs[g_idx] if g_idx < len(recs) else {}
                                    raw_s = str(raw_l[ri]) if ri < len(raw_l) else (str(rr_t.get("text") or rr_t.get("raw_text") or "") if isinstance(rr_t, Mapping) else "")
                                    ct_s = str(canon_fn(raw_s)[0]) if callable(canon_fn) else raw_s
                                    row_ct_l.append(ct_s)
                                    pk_v = float("nan")
                                    if r0_sp_np is not None:
                                        vlen_i = int(np.sum(msk_np[ri] > 0.5))
                                        if vlen_i >= 2:
                                            if len(ct_s) >= 260 and tok_obj is not None:
                                                t_ids_r, t_offs_r = _tr_tokenize_with_byte_fallback_offsets_v500(tok_obj, ct_s)
                                                pk_fv_i: Optional[float] = None
                                                if pk_fv_o is not None and g_idx < len(pk_fv_o) and math.isfinite(float(pk_fv_o[g_idx])):
                                                    pk_fv_i = float(pk_fv_o[g_idx])
                                                k_idx_r = _tr_select_3zone_or_head_tail_indices_v500(
                                                    len(t_ids_r), max(0, int(cfg.max_len) - 2), r0_ai_peak_rel=pk_fv_i
                                                )
                                                sub_offs_r = [t_offs_r[j] for j in k_idx_r[: max(0, vlen_i - 2)]]
                                                pk_arr_r = _tr_map_span_ai_to_peak_rel_v500(
                                                    r0_sp_np[ri : ri + 1, :vlen_i],
                                                    msk_np[ri : ri + 1, :vlen_i],
                                                    [(len(ct_s), sub_offs_r)],
                                                )
                                                pk_v = float(pk_arr_r[0])
                                            else:
                                                if vlen_i > 2:
                                                    pk_i = 1 + int(np.argmax(r0_sp_np[ri, 1 : vlen_i - 1]))
                                                else:
                                                    pk_i = int(np.argmax(r0_sp_np[ri, :vlen_i]))
                                                pk_v = min(1.0, max(0.0, float(pk_i) / float(max(1, vlen_i - 1))))
                                    row_pk_l.append(pk_v)
                                yai_raw = tb["y_ai"].detach().cpu().numpy().reshape(-1)
                                has_ai_b = tb.get("has_ai", (tb["y_ai"] >= 0).float()).detach().cpu().numpy().reshape(-1)
                                ypr_raw = tb.get("y_pr", tb.get("y_promo", torch.zeros_like(tb["y_ai"]))).detach().cpu().numpy().reshape(-1)
                                has_pr_b = tb.get("has_pr", (tb.get("y_pr", tb["y_ai"]) >= 0).float()).detach().cpu().numpy().reshape(-1)
                                is_q3_b = tb.get("is_q3", torch.zeros(zai.size)).detach().cpu().numpy().reshape(-1)
                                is_hu_b = tb.get("is_hu_clean", (tb["y_ai"] == 0).float()).detach().cpu().numpy().reshape(-1)
                                for ri in range(zai.size):
                                    g_idx = row_cursor + ri
                                    rr = recs[g_idx] if g_idx < len(recs) else {}
                                    bv_s = canonicalize_bvid(str(rr.get("video_id") or rr.get("bvid") or "")) if isinstance(rr, Mapping) else ""
                                    bf_r = backfill_map.get(bv_s) if bv_s else None
                                    uid_i = _resolve_group_id_v500(rr, bf_r, fallback_idx=g_idx)
                                    vid_s = bv_s or str(rr.get("video_id") or rr.get("bvid") or f"row_{g_idx}") if isinstance(rr, Mapping) else f"row_{g_idx}"
                                    if float(has_ai_b[ri]) > 0.5:
                                        ya_bin = 1.0 if float(yai_raw[ri]) > 0.5 else 0.0
                                        z_ai_l.append(float(zai[ri]))
                                        y_ai_l.append(ya_bin)
                                        up_ai_l.append(uid_i)
                                        vid_ai_l.append(vid_s)
                                        idx_ai_l.append(g_idx)
                                        is_cs_flag = 0
                                        if ya_bin < 0.5:
                                            if float(is_q3_b[ri]) > 0.5:
                                                zq3_l.append(float(zai[ri]))
                                                tq3_l.append(str(raw_l[ri]))
                                                q3_gidx_l.append(g_idx)
                                            else:
                                                sl_s = str(
                                                    rr.get("slice_tag") or rr.get("slice") or rr.get("source_bucket") or rr.get("pack_id") or ""
                                                ).lower() if isinstance(rr, Mapping) else ""
                                                if (
                                                    "pre_llm" in sl_s
                                                    or "prellm" in sl_s
                                                    or (isinstance(rr, Mapping) and bool(rr.get("is_pre_llm_comment") or rr.get("is_pre_llm")))
                                                ):
                                                    zpre_l.append(float(zai[ri]))
                                                    pre_gidx_l.append(g_idx)
                                                _ood_clean_flag = bool(rr.get("is_ood_clean_hu", True)) if isinstance(rr, Mapping) else True
                                                if (float(is_hu_b[ri]) > 0.5) and _ood_clean_flag:
                                                    zood_l.append(float(zai[ri]))
                                                    ood_gidx_l.append(g_idx)
                                                if (
                                                    "clean_sec" in sl_s
                                                    or "d2_clean" in sl_s
                                                    or "section_clean" in sl_s
                                                    or (isinstance(rr, Mapping) and bool(rr.get("is_clean_section")))
                                                ):
                                                    zcs_l.append(float(zai[ri]))
                                                    cs_gidx_l.append(g_idx)
                                                    is_cs_flag = 1
                                        is_cs_ai_l.append(is_cs_flag)
                                    if float(has_pr_b[ri]) > 0.5:
                                        yp_bin = 1.0 if float(ypr_raw[ri]) > 0.5 else 0.0
                                        z_pr_l.append(float(zpr[ri]))
                                        y_pr_l.append(yp_bin)
                                        up_pr_l.append(uid_i)
                                        vid_pr_l.append(vid_s)
                                        idx_pr_l.append(g_idx)
                                row_cursor += int(zai.size)
                        # [ARB-4] Unified L<=1024 R0 focal peak + focal-window forward_text (+ EBA-H) strictly on len>=260 & quote<0.25!
                        n_rows_tot = len(row_ct_l)
                        row_zfocal = np.full((n_rows_tot,), float("nan"), dtype=np.float64)
                        row_clen = np.asarray([len(s) for s in row_ct_l], dtype=np.int32)
                        if n_rows_tot > 0 and tok_obj is not None and hasattr(model, "b0_r0") and "r0" in model.b0_r0:
                            r0_pk_full = _tr_compute_r0_focal_peak_rel_v500(
                                row_ct_l,
                                tok_o=tok_obj,
                                max_len=cfg.max_len,
                                r0_max_len=1024,
                                min_chars=260,
                                engram_prime_mod=cfg.engram_prime_mod,
                                model_r0=model.b0_r0["r0"],
                                device=device,
                                packed_peak_rel=np.asarray(row_pk_l, dtype=np.float64),
                                batch_size=64,
                            )
                            f_cand_idx: List[int] = []
                            f_cand_txts: List[str] = []
                            for gi_f, ct_f in enumerate(row_ct_l):
                                if len(ct_f) >= 260:
                                    pk_r = float(r0_pk_full[gi_f]) if math.isfinite(float(r0_pk_full[gi_f])) else None
                                    ftxt = _tr_select_focal_window_v500(ct_f, win_c=160, r0_peak_rel=pk_r)
                                    if len(ftxt) >= 36:
                                        q_c = sum(1 for ch in ftxt if ch in "「」『』“”\"'《》【】")
                                        if min(1.0, float(q_c) / max(4.0, len(ftxt) * 0.08)) < 0.65:
                                            f_cand_idx.append(gi_f)
                                            f_cand_txts.append(ftxt)
                            if f_cand_txts:
                                bs_f = 64
                                with torch.no_grad():
                                    for st_f in range(0, len(f_cand_txts), bs_f):
                                        ch_txts = f_cand_txts[st_f : st_f + bs_f]
                                        ch_idxs = f_cand_idx[st_f : st_f + bs_f]
                                        ids_l_f, msk_l_f, s20_l_f, eg_l_f = [], [], [], []
                                        for ft_i in ch_txts:
                                            tid_f, msk_f, s20_f, _ = _encode_head_tail_side20_v500(ft_i, cfg.max_len, tok_obj, clm_obj)
                                            eg_f = compute_engram_ids_v500(tid_f, vocab_mod=cfg.engram_prime_mod, n_heads=4)
                                            ids_l_f.append(tid_f)
                                            msk_l_f.append(msk_f)
                                            s20_l_f.append(s20_f)
                                            eg_l_f.append(eg_f)
                                        f_ids_c, f_msk_c, f_eg_c, f_s20_c, _ = _trim_text_batch_leff_v500(
                                            torch.stack(ids_l_f, dim=0), torch.stack(msk_l_f, dim=0),
                                            torch.stack(eg_l_f, dim=0), torch.stack(s20_l_f, dim=0),
                                        )
                                        out_f = model.forward_text(
                                            f_ids_c.to(device, dtype=torch.int32),
                                            f_msk_c.to(device, dtype=torch.float32),
                                            f_eg_c.to(device, dtype=torch.int32),
                                            f_s20_c.to(device, dtype=torch.float32),
                                        )
                                        zf_t = out_f["z_ai"].float()
                                        if "eba_ai" in model.b0_r0 and "z_r0" in out_f:
                                            zf_t = model.b0_r0["eba_ai"](out_f["z_r0"].float(), zf_t).float()  # type: ignore[operator]
                                        zf_np = zf_t.detach().cpu().numpy().reshape(-1)
                                        for bi_f, orig_g in enumerate(ch_idxs):
                                            row_zfocal[orig_g] = float(zf_np[bi_f])
                        # Empirical clean-section video grouping: all-negative real videos (count >= 5, sum(y_ai) == 0)!
                        # Activates 4th L37 EVT gate & Meta-V5 Q11 clean-section guard on real cal_fit & meta_quar data.
                        vid_stats_cs: Dict[str, List[int]] = {}
                        for k_i, (vs_k, yv_k) in enumerate(zip(vid_ai_l, y_ai_l)):
                            if vs_k and not vs_k.startswith("row_"):
                                st_cs = vid_stats_cs.get(vs_k)
                                if st_cs is None:
                                    vid_stats_cs[vs_k] = [1, 1 if yv_k >= 0.5 else 0]
                                else:
                                    st_cs[0] += 1
                                    if yv_k >= 0.5:
                                        st_cs[1] += 1
                        clean_vids_emp = {vk for vk, (cnt_v, pos_v) in vid_stats_cs.items() if cnt_v >= 5 and pos_v == 0}
                        if clean_vids_emp:
                            for k_i, vs_k in enumerate(vid_ai_l):
                                if vs_k in clean_vids_emp and is_cs_ai_l[k_i] == 0:
                                    is_cs_ai_l[k_i] = 1
                                    zcs_l.append(float(z_ai_l[k_i]))
                                    cs_gidx_l.append(int(idx_ai_l[k_i]))
                        ai_recs_m = [recs[i] for i in idx_ai_l] if idx_ai_l else []
                        pr_recs_m = [recs[i] for i in idx_pr_l] if idx_pr_l else []
                        mt_ai = extract_meta_features_v500(ai_recs_m, head="ai") if ai_recs_m else {}
                        mt_pr = extract_meta_features_v500(pr_recs_m, head="promo") if pr_recs_m else {}
                        x48_np = mt_ai["meta_x48"].numpy().astype(np.float32) if "meta_x48" in mt_ai else np.zeros((0, 48), dtype=np.float32)
                        m7_np = mt_ai["meta_m7"].numpy().astype(np.float32) if "meta_m7" in mt_ai else np.zeros((0, 7), dtype=np.float32)
                        x20_np = mt_pr["meta_x20"].numpy().astype(np.float32) if "meta_x20" in mt_pr else np.zeros((0, 20), dtype=np.float32)
                        m5_np = mt_pr["meta_m5"].numpy().astype(np.float32) if "meta_m5" in mt_pr else np.zeros((0, 5), dtype=np.float32)

                        def _gather_f(gidxs: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
                            if not gidxs:
                                return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int32)
                            ii = np.asarray(gidxs, dtype=np.int64)
                            return row_zfocal[ii], row_clen[ii]

                        zf_ai, cl_ai = _gather_f(idx_ai_l)
                        zf_q3, cl_q3 = _gather_f(q3_gidx_l)
                        zf_pre, cl_pre = _gather_f(pre_gidx_l)
                        zf_ood, cl_ood = _gather_f(ood_gidx_l)
                        zf_cs, cl_cs = _gather_f(cs_gidx_l)
                        return {
                            "z_ai": np.asarray(z_ai_l, dtype=np.float64),
                            "y_ai": np.asarray(y_ai_l, dtype=np.float64),
                            "up_ai": np.asarray(up_ai_l, dtype=np.int64),
                            "vid_ai": np.asarray(vid_ai_l),
                            "x48": x48_np,
                            "m7": m7_np,
                            "z_focal_ai": zf_ai,
                            "clean_len_ai": cl_ai,
                            "z_pr": np.asarray(z_pr_l, dtype=np.float64),
                            "y_pr": np.asarray(y_pr_l, dtype=np.float64),
                            "up_pr": np.asarray(up_pr_l, dtype=np.int64),
                            "vid_pr": np.asarray(vid_pr_l),
                            "x20": x20_np,
                            "m5": m5_np,
                            "z_q3": np.asarray(zq3_l, dtype=np.float64),
                            "texts_q3": np.asarray(tq3_l),
                            "z_focal_q3": zf_q3,
                            "clean_len_q3": cl_q3,
                            "z_prellm": np.asarray(zpre_l, dtype=np.float64),
                            "z_focal_prellm": zf_pre,
                            "clean_len_prellm": cl_pre,
                            "z_ood_clean_hu": np.asarray(zood_l, dtype=np.float64),
                            "z_focal_ood": zf_ood,
                            "clean_len_ood": cl_ood,
                            "z_clean_sec": np.asarray(zcs_l, dtype=np.float64),
                            "z_focal_cs": zf_cs,
                            "clean_len_cs": cl_cs,
                            "is_clean_sec_ai": np.asarray(is_cs_ai_l, dtype=np.int8),
                        }

                    cal_oof = _collect_text_oof(t_cal_eval, cal_text_recs)
                    meta_oof = _collect_text_oof(t_meta_eval, meta_text_recs) if (t_meta_eval is not None and meta_text_recs) else None

                    # 2. Independent Video `cal_fit_v5` OOF (skipped when `--text-only-oof` is set!)
                    av_z_l, av_y_l, av_up_l, av_vid_l, av_ov_l = [], [], [], [], []
                    av_pv_l, av_cv_l, av_pl_l, av_cl_l, av_val_l, av_py_l, av_cbm_l, av_s2_l = [], [], [], [], [], [], [], []
                    o_meta_recs: List[Dict[str, Any]] = []
                    omni_meta_matched = 0
                    omni_meta_total = 0
                    if not text_only_oof:
                        merge_bf_fn = getattr(_fd, "merge_video_meta_backfill_v500", None)
                        cal_omni_merged = merge_bf_fn(cal_omni_recs, backfill_map) if (callable(merge_bf_fn) and backfill_map) else list(cal_omni_recs)
                        omni_rec_by_key: Dict[str, Dict[str, Any]] = {}
                        for rr in cal_omni_merged:
                            if not isinstance(rr, dict):
                                continue
                            for rk in ("window_id", "bvid", "video_id"):
                                rv = rr.get(rk)
                                if rv:
                                    omni_rec_by_key[str(rv)] = rr
                                    cb = canonicalize_bvid(str(rv))
                                    if cb:
                                        omni_rec_by_key[cb] = rr
                        with torch.no_grad():
                            for ob in o_cal_eval:
                                wb = _move_omni_batch_for_model(ob, device)
                                wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                                out_vod = model.forward_omni(wb, is_live=False, run_sys2=True)
                                out_live = model.forward_omni(wb, is_live=True, run_sys2=False)
                                T_o = int(out_vod["promo_logit_1hz"].shape[1])
                                v1 = _extract_valid_1hz_tensor(wb, T_o, device)
                                z_sys1 = compute_canonical_vid_sys1_v500(out_vod["promo_logit_1hz"], v1, out_vod["video_mil_logit"])
                                z_s2_d = out_vod["z_sys2_delta"].float().reshape(-1)
                                # RC-08 decoupling: gate video Sys2 delta strictly by `sys2_vid_weight ∈ {0.0, 1.0}`!
                                z_v = (z_sys1 + float(sys2_vid_weight) * z_s2_d).detach().cpu().numpy().astype(np.float64).reshape(-1)
                                # Fix TIER2/3 positive target using video_mil_y!
                                ym_raw = wb.get("video_mil_y", (wb["promo_y"].float().amax(dim=-1) > 0.5).float())
                                y_v = (ym_raw.detach().cpu().float().numpy().reshape(-1) > 0.5).astype(np.float64)
                                av_z_l.append(z_v)
                                av_y_l.append(y_v)
                                av_pv_l.append(out_vod["promo_logit_1hz"].float().cpu().numpy().astype(np.float32))
                                av_cv_l.append(out_vod["core_logit_1hz"].float().cpu().numpy().astype(np.float32))
                                av_pl_l.append(out_live["promo_logit_1hz"].float().cpu().numpy().astype(np.float32))
                                av_cl_l.append(out_live["core_logit_1hz"].float().cpu().numpy().astype(np.float32))
                                av_val_l.append(v1.float().cpu().numpy().astype(np.float32))
                                av_py_l.append(wb["promo_y"][:, :T_o].float().cpu().numpy().astype(np.float32))
                                av_cbm_l.append(out_vod["cbm14_logits"].float().cpu().numpy().astype(np.float32))
                                av_s2_l.append(z_s2_d.cpu().numpy().astype(np.float32))
                                w_ids_o = ob.get("window_id", [])
                                for ri in range(z_v.size):
                                    wid_s = str(w_ids_o[ri]) if ri < len(w_ids_o) else ""
                                    base_vid = re.sub(r"(?:_c\d+)?_(?:t|w)\d+$", "", wid_s)
                                    cb = canonicalize_bvid(base_vid) or base_vid
                                    matched_rec = omni_rec_by_key.get(wid_s) or omni_rec_by_key.get(base_vid) or omni_rec_by_key.get(cb)
                                    omni_meta_total += 1
                                    if matched_rec is not None:
                                        omni_meta_matched += 1
                                        o_meta_recs.append(matched_rec)
                                        bf_r = backfill_map.get(cb) if cb else None
                                        av_up_l.append(_resolve_group_id_v500(matched_rec, bf_r, fallback_idx=omni_meta_total))
                                    else:
                                        o_meta_recs.append({"video_id": cb})
                                        bf_r = backfill_map.get(cb) if cb else None
                                        av_up_l.append(_resolve_group_id_v500({"video_id": cb}, bf_r, fallback_idx=omni_meta_total))
                                    av_vid_l.append(cb or wid_s)
                                    av_ov_l.append(1 if (cb and cb in text_train_vids_set) else 0)
                        omni_meta_match_rate = float(omni_meta_matched) / float(max(1, omni_meta_total))
                        if omni_meta_total > 0 and omni_meta_matched == 0:
                            raise ValueError(
                                f"m3b-sys2: 0/{omni_meta_total} video OOF windows matched cal_omni_recs for meta_av features."
                            )
                        if callable(merge_bf_fn) and backfill_map and o_meta_recs:
                            o_meta_recs = merge_bf_fn(o_meta_recs, backfill_map)
                    za_arr = np.concatenate(av_z_l) if av_z_l else np.zeros((0,), dtype=np.float64)
                    ya_arr = np.concatenate(av_y_l) if av_y_l else np.zeros((0,), dtype=np.float64)
                    mo_feats = extract_meta_features_v500(o_meta_recs, head="av") if za_arr.size > 0 else {}

                    n_q3_clean = int(cal_oof["z_q3"].size)
                    n_q3_meta = int(meta_oof["z_q3"].size) if meta_oof is not None else 0
                    if cal_oof["z_ai"].size == 0 or (n_q3_clean + n_q3_meta) == 0:
                        raise ValueError(
                            f"m3b-sys2: cannot emit calib_oof_v500.npz (z_fit={cal_oof['z_ai'].size}, n_q3={n_q3_clean + n_q3_meta})."
                        )
                    oof_payload: Dict[str, Any] = {
                        "oof_mgvz_sha256": np.asarray(oof_mgvz_sha256),
                        "z_q3": cal_oof["z_q3"],
                        "texts_q3": cal_oof["texts_q3"],
                        "z_focal_q3": cal_oof["z_focal_q3"],
                        "clean_len_q3": cal_oof["clean_len_q3"],
                        "z_fit": cal_oof["z_ai"],
                        "y_fit": cal_oof["y_ai"],
                        "z_focal_fit": cal_oof["z_focal_ai"],
                        "clean_len_fit": cal_oof["clean_len_ai"],
                        "meta_x48_fit": cal_oof["x48"],
                        "meta_m7_fit": cal_oof["m7"],
                        "up_ids": cal_oof["up_ai"],
                        "video_ids": cal_oof["vid_ai"],
                        "z_promo_fit": cal_oof["z_pr"],
                        "y_promo_fit": cal_oof["y_pr"],
                        "meta_x20_fit": cal_oof["x20"],
                        "meta_m5_fit": cal_oof["m5"],
                        "promo_up_ids": cal_oof["up_pr"],
                        "promo_video_ids": cal_oof["vid_pr"],
                        "z_prellm_fit": np.concatenate([cal_oof["z_prellm"], meta_oof["z_prellm"]]) if meta_oof is not None else cal_oof["z_prellm"],
                        "z_focal_prellm_fit": np.concatenate([cal_oof["z_focal_prellm"], meta_oof["z_focal_prellm"]]) if meta_oof is not None else cal_oof["z_focal_prellm"],
                        "clean_len_prellm_fit": np.concatenate([cal_oof["clean_len_prellm"], meta_oof["clean_len_prellm"]]) if meta_oof is not None else cal_oof["clean_len_prellm"],
                        "z_ood_clean_hu_fit": np.concatenate([cal_oof["z_ood_clean_hu"], meta_oof["z_ood_clean_hu"]]) if meta_oof is not None else cal_oof["z_ood_clean_hu"],
                        "z_focal_ood_fit": np.concatenate([cal_oof["z_focal_ood"], meta_oof["z_focal_ood"]]) if meta_oof is not None else cal_oof["z_focal_ood"],
                        "clean_len_ood_fit": np.concatenate([cal_oof["clean_len_ood"], meta_oof["clean_len_ood"]]) if meta_oof is not None else cal_oof["clean_len_ood"],
                        "z_clean_sec_fit": np.concatenate([cal_oof["z_clean_sec"], meta_oof["z_clean_sec"]]) if meta_oof is not None else cal_oof["z_clean_sec"],
                        "z_focal_cs_fit": np.concatenate([cal_oof["z_focal_cs"], meta_oof["z_focal_cs"]]) if meta_oof is not None else cal_oof["z_focal_cs"],
                        "clean_len_cs_fit": np.concatenate([cal_oof["clean_len_cs"], meta_oof["clean_len_cs"]]) if meta_oof is not None else cal_oof["clean_len_cs"],
                        "is_clean_sec_ai_fit": cal_oof["is_clean_sec_ai"],
                        "z_av_fit": za_arr,
                        "y_av_fit": ya_arr,
                        "meta_x37_fit": mo_feats["meta_x37"].numpy().astype(np.float32) if "meta_x37" in mo_feats else np.zeros((0, 37), dtype=np.float32),
                        "meta_m6_fit": mo_feats["meta_m6"].numpy().astype(np.float32) if "meta_m6" in mo_feats else np.zeros((0, 6), dtype=np.float32),
                        "av_up_ids": np.asarray(av_up_l, dtype=np.int64),
                        "av_video_ids": np.asarray(av_vid_l),
                        "av_overlap_t_tr": np.asarray(av_ov_l, dtype=np.int8),
                        "av_promo_vod_1hz": np.concatenate(av_pv_l, axis=0) if av_pv_l else np.zeros((0, 60), dtype=np.float32),
                        "av_core_vod_1hz": np.concatenate(av_cv_l, axis=0) if av_cv_l else np.zeros((0, 60), dtype=np.float32),
                        "av_promo_live_1hz": np.concatenate(av_pl_l, axis=0) if av_pl_l else np.zeros((0, 60), dtype=np.float32),
                        "av_core_live_1hz": np.concatenate(av_cl_l, axis=0) if av_cl_l else np.zeros((0, 60), dtype=np.float32),
                        "av_valid_1hz": np.concatenate(av_val_l, axis=0) if av_val_l else np.zeros((0, 60), dtype=np.float32),
                        "av_promo_y_1hz": np.concatenate(av_py_l, axis=0) if av_py_l else np.zeros((0, 60), dtype=np.float32),
                        "av_cbm14_vod": np.concatenate(av_cbm_l, axis=0) if av_cbm_l else np.zeros((0, 14), dtype=np.float32),
                        "av_z_sys2_delta": np.concatenate(av_s2_l, axis=0) if av_s2_l else np.zeros((0,), dtype=np.float32),
                        "sys2_vid_weight": np.asarray(float(sys2_vid_weight), dtype=np.float32),
                    }
                    if meta_oof is not None:
                        oof_payload.update({
                            "z_q3_meta": meta_oof["z_q3"],
                            "texts_q3_meta": meta_oof["texts_q3"],
                            "z_focal_q3_meta": meta_oof["z_focal_q3"],
                            "clean_len_q3_meta": meta_oof["clean_len_q3"],
                            "z_meta_ai": meta_oof["z_ai"],
                            "y_meta_ai": meta_oof["y_ai"],
                            "z_focal_meta": meta_oof["z_focal_ai"],
                            "clean_len_meta": meta_oof["clean_len_ai"],
                            "meta_x48_meta": meta_oof["x48"],
                            "meta_m7_meta": meta_oof["m7"],
                            "meta_ai_up_ids": meta_oof["up_ai"],
                            "meta_ai_video_ids": meta_oof["vid_ai"],
                            "meta_ai_clean_sec_neg": meta_oof["is_clean_sec_ai"],
                            "z_meta_pr": meta_oof["z_pr"],
                            "y_meta_pr": meta_oof["y_pr"],
                            "meta_x20_meta": meta_oof["x20"],
                            "meta_m5_meta": meta_oof["m5"],
                            "meta_pr_up_ids": meta_oof["up_pr"],
                            "meta_pr_video_ids": meta_oof["vid_pr"],
                        })
                    oof_p = work_dir / "calib_oof_v500.npz"
                    tmp_oof = oof_p.with_name(oof_p.stem + f".{os.getpid()}.tmp.npz")
                    with open(tmp_oof, "wb") as f_oof:
                        np.savez(f_oof, **oof_payload)
                        f_oof.flush()
                        os.fsync(f_oof.fileno())
                    os.replace(str(tmp_oof), str(oof_p))
                    oof_written = str(oof_p)

                # Restore exact `pre_pack_sd_cpu` so m4b export packs the BIT-IDENTICAL `oof_mgvz_sha256`!
                model.load_state_dict({k: v.to(device) for k, v in pre_pack_sd_cpu.items()}, strict=True)
                _invalidate_model_caches(model)
                del pre_pack_sd_cpu, unpacked_sd_cpu

            receipt["stages"][st_name] = {
                "lardo_plan_name": eff_plan,
                "loss": round(last_sys2, 6),
                "base_val_bce": round(base_s2_bce, 6),
                "best_val_bce": round(best_s2_bce, 6),
                "base_val_auc": round(base_s2_auc, 6),
                "best_val_auc": round(best_s2_auc, 6),
                "base_val_ap": round(base_s2_ap, 6),
                "best_val_ap": round(best_s2_ap, 6),
                "best_pos_dz_mean": round(best_pos_dz, 6),
                "best_neg_dz_mean": round(best_neg_dz, 6),
                "sys2_adopted": sys2_adopted,
                "sys2_vid_weight": sys2_vid_weight,
                "best_step": best_s2_step,
                "cache_sec": round(cache_sec, 3),
                "n_cached_train": n_tr_c,
                "n_cached_val": n_va_c,
                "opt": opt_info,
                "frozen_hashes_intact": True,
                "calib_oof_npz": oof_written,
                "oof_mgvz_sha256": oof_mgvz_sha256,
                "n_q3_clean": n_q3_clean,
                "n_q3_meta": n_q3_meta,
                "omni_meta_match_rate": round(omni_meta_match_rate, 6),
            }

        elif st_name == "m4b-calib-meta":
            with _tf32_disabled_scope():
                cpu_model = model.cpu().eval()
                # Option (A) Zero-Drift MGVZ Guard: snapshot meta_head before fitting so raw `.mgvz` SHA matches `oof_mgvz_sha256`!
                meta_sd_before = copy.deepcopy(cpu_model.meta_head.state_dict())
                zp_t: Optional[torch.Tensor] = None
                x20_t: Optional[torch.Tensor] = None
                m5_t: Optional[torch.Tensor] = None
                yp_t: Optional[torch.Tensor] = None
                za_t: Optional[torch.Tensor] = None
                x37_t: Optional[torch.Tensor] = None
                m6_t: Optional[torch.Tensor] = None
                ya_t: Optional[torch.Tensor] = None
                ai_vids_m: Optional[List[str]] = None
                pr_ups_m: Optional[List[int]] = None
                pr_vids_m: Optional[List[str]] = None
                av_vids_m: Optional[List[str]] = None
                z_prellm_evt: Optional[np.ndarray] = None
                z_ood_evt: Optional[np.ndarray] = None
                z_clean_sec_evt: Optional[np.ndarray] = None
                ai_clean_sec_m: Optional[np.ndarray] = None
                z_promo_cal_np: Optional[np.ndarray] = None
                y_promo_cal_np: Optional[np.ndarray] = None
                pr_cal_ups_m: Optional[List[int]] = None
                oof_sha_recorded: str = ""
                crf3_inputs: Optional[Dict[str, Any]] = None

                if args.smoke_test:
                    # Synthetic calibration fixture strictly scoped to --smoke-test only
                    z_q3 = [-2.5, -1.8, -0.9, -1.1, -0.9]
                    t_q3 = [
                        "推荐看看官方链接 https://b23.tv/BV1aaa111111",
                        "推荐看看官方链接 https://b23.tv/BV1bbb222222",
                        "普通测评体验总结",
                        "另一个正常种草感受",
                        "普通测评体验总结",
                    ]
                    rng_c = np.random.default_rng(args.seed)
                    zf = np.concatenate([rng_c.normal(-3.0, 1.0, 64), rng_c.normal(2.5, 1.0, 64)])
                    yf = np.concatenate([np.zeros(64), np.ones(64)])
                    x48_t = torch.rand((128, 48), dtype=torch.float32)
                    m7_t = torch.ones((128, 7), dtype=torch.float32)
                    z_meta_ai_t = torch.from_numpy(zf).float()
                    y_meta_ai_t = torch.from_numpy(yf).float()
                    zp_t = torch.from_numpy(zf).float()
                    yp_t = torch.from_numpy(yf).float()
                    x20_t = torch.rand((128, 20), dtype=torch.float32)
                    m5_t = torch.ones((128, 5), dtype=torch.float32)
                    za_t = torch.from_numpy(zf).float()
                    ya_t = torch.from_numpy(yf).float()
                    x37_t = torch.rand((128, 37), dtype=torch.float32)
                    m6_t = torch.ones((128, 6), dtype=torch.float32)
                    up_ids_m = [i % 10 + 1 for i in range(128)]
                    meta_ai_ups_m = up_ids_m
                    av_up_ids_m = up_ids_m
                    sha_f = work_dir / "oof_mgvz_sha256.txt"
                    if sha_f.is_file():
                        oof_sha_recorded = sha_f.read_text(encoding="utf-8").strip()
                    # Compact synthetic 1Hz video arrays to exercise Crf3ConfigV5 fitting in smoke!
                    n_sv, t_sv = 12, 16
                    p_sv = rng_c.normal(-1.5, 0.5, (n_sv, t_sv)).astype(np.float32)
                    y_sv = np.zeros((n_sv, t_sv), dtype=np.float32)
                    p_sv[:6, 4:10] += 3.5
                    y_sv[:6, 4:10] = 1.0
                    crf3_inputs = {
                        "promo_live": p_sv, "core_live": p_sv, "promo_vod": p_sv, "core_vod": p_sv,
                        "valid_1hz": np.ones((n_sv, t_sv), dtype=np.float32),
                        "promo_y_1hz": y_sv, "cbm14_vod": np.zeros((n_sv, 14), dtype=np.float32),
                        "z_sys2_delta": np.zeros((n_sv,), dtype=np.float32),
                        "z_vid_vod": p_sv.max(axis=1), "y_vid": (y_sv.max(axis=1) > 0.5).astype(np.float64),
                        "av_up_ids": [i % 6 + 1 for i in range(n_sv)], "clean_mask_682": None,
                    }
                else:
                    auto_oof = work_dir / "calib_oof_v500.npz"
                    oof_src = Path(args.calib_oof_npz) if args.calib_oof_npz else auto_oof
                    if not oof_src.is_file():
                        raise ValueError(
                            "m4b-calib-meta requires real --calib-oof-npz (or m3b-generated "
                            f"{auto_oof}) for non-smoke calibration; refusing synthetic fallback."
                        )
                    oof_npz = np.load(str(oof_src), allow_pickle=False)
                    if "oof_mgvz_sha256" in oof_npz.files:
                        oof_sha_recorded = str(oof_npz["oof_mgvz_sha256"].item()).strip()
                    elif (work_dir / "oof_mgvz_sha256.txt").is_file():
                        oof_sha_recorded = (work_dir / "oof_mgvz_sha256.txt").read_text(encoding="utf-8").strip()

                    # Curated cal_fit-only Q3 EVT (v3.2.0 parity: append uncurated meta_quar Q3 ONLY if cal_fit has < 120 deduped Q3 templates!)
                    z_q3 = np.asarray(oof_npz["z_q3"], dtype=np.float64).tolist()
                    t_q3 = [str(s) for s in oof_npz["texts_q3"].tolist()]
                    n_q3_cal_dedup = len({_dedup_q3_template_key(t) for t in t_q3})
                    used_q3_meta = bool(n_q3_cal_dedup < 120 and "z_q3_meta" in oof_npz.files and "texts_q3_meta" in oof_npz.files)
                    if used_q3_meta:
                        z_q3 = z_q3 + np.asarray(oof_npz["z_q3_meta"], dtype=np.float64).tolist()
                        t_q3 = t_q3 + [str(s) for s in oof_npz["texts_q3_meta"].tolist()]
                    if "z_prellm_fit" in oof_npz.files:
                        z_prellm_evt = np.asarray(oof_npz["z_prellm_fit"], dtype=np.float64)
                    if "z_ood_clean_hu_fit" in oof_npz.files:
                        z_ood_evt = np.asarray(oof_npz["z_ood_clean_hu_fit"], dtype=np.float64)
                    if "z_clean_sec_fit" in oof_npz.files:
                        z_clean_sec_evt = np.asarray(oof_npz["z_clean_sec_fit"], dtype=np.float64)
                    if "z_promo_fit" in oof_npz.files and "y_promo_fit" in oof_npz.files:
                        z_promo_cal_np = np.asarray(oof_npz["z_promo_fit"], dtype=np.float64)
                        y_promo_cal_np = np.asarray(oof_npz["y_promo_fit"], dtype=np.float64)
                        pr_cal_ups_m = np.asarray(oof_npz["promo_up_ids"], dtype=np.int64).tolist() if "promo_up_ids" in oof_npz.files else None

                    zf = np.asarray(oof_npz["z_fit"], dtype=np.float64)
                    yf = np.asarray(oof_npz["y_fit"], dtype=np.float64)
                    up_ids_m = np.asarray(oof_npz["up_ids"], dtype=np.int64).tolist()

                    # Use quarantined `meta_quar` for Meta text heads when present (else cal_fit)
                    if all(k in oof_npz.files for k in ("z_meta_ai", "y_meta_ai", "meta_x48_meta", "meta_m7_meta")) and int(oof_npz["z_meta_ai"].size) >= 64:
                        z_meta_ai_t = torch.from_numpy(np.asarray(oof_npz["z_meta_ai"], dtype=np.float32))
                        y_meta_ai_t = torch.from_numpy(np.asarray(oof_npz["y_meta_ai"], dtype=np.float32))
                        x48_t = torch.from_numpy(np.asarray(oof_npz["meta_x48_meta"], dtype=np.float32))
                        m7_t = torch.from_numpy(np.asarray(oof_npz["meta_m7_meta"], dtype=np.float32))
                        meta_ai_ups_m = np.asarray(oof_npz["meta_ai_up_ids"], dtype=np.int64).tolist() if "meta_ai_up_ids" in oof_npz.files else [-1] * int(z_meta_ai_t.numel())
                        ai_vids_m = [str(s) for s in oof_npz["meta_ai_video_ids"].tolist()] if "meta_ai_video_ids" in oof_npz.files else None
                        if "meta_ai_clean_sec_neg" in oof_npz.files:
                            ai_clean_sec_m = np.asarray(oof_npz["meta_ai_clean_sec_neg"], dtype=np.int8) > 0
                    else:
                        z_meta_ai_t = torch.from_numpy(zf).float()
                        y_meta_ai_t = torch.from_numpy(yf).float()
                        x48_t = torch.from_numpy(np.asarray(oof_npz["meta_x48_fit"], dtype=np.float32))
                        m7_t = torch.from_numpy(np.asarray(oof_npz["meta_m7_fit"], dtype=np.float32))
                        meta_ai_ups_m = up_ids_m
                        ai_vids_m = [str(s) for s in oof_npz["video_ids"].tolist()] if "video_ids" in oof_npz.files else None
                        if "is_clean_sec_ai_fit" in oof_npz.files:
                            ai_clean_sec_m = np.asarray(oof_npz["is_clean_sec_ai_fit"], dtype=np.int8) > 0

                    if all(k in oof_npz.files for k in ("z_meta_pr", "y_meta_pr", "meta_x20_meta", "meta_m5_meta")) and int(oof_npz["z_meta_pr"].size) >= 64:
                        zp_t = torch.from_numpy(np.asarray(oof_npz["z_meta_pr"], dtype=np.float32))
                        yp_t = torch.from_numpy(np.asarray(oof_npz["y_meta_pr"], dtype=np.float32))
                        x20_t = torch.from_numpy(np.asarray(oof_npz["meta_x20_meta"], dtype=np.float32))
                        m5_t = torch.from_numpy(np.asarray(oof_npz["meta_m5_meta"], dtype=np.float32))
                        pr_ups_m = np.asarray(oof_npz["meta_pr_up_ids"], dtype=np.int64).tolist() if "meta_pr_up_ids" in oof_npz.files else None
                        pr_vids_m = [str(s) for s in oof_npz["meta_pr_video_ids"].tolist()] if "meta_pr_video_ids" in oof_npz.files else None
                    elif all(k in oof_npz.files for k in ("z_promo_fit", "meta_x20_fit", "meta_m5_fit", "y_promo_fit")):
                        zp_t = torch.from_numpy(np.asarray(oof_npz["z_promo_fit"], dtype=np.float32))
                        x20_t = torch.from_numpy(np.asarray(oof_npz["meta_x20_fit"], dtype=np.float32))
                        m5_t = torch.from_numpy(np.asarray(oof_npz["meta_m5_fit"], dtype=np.float32))
                        yp_t = torch.from_numpy(np.asarray(oof_npz["y_promo_fit"], dtype=np.float32))
                        pr_ups_m = np.asarray(oof_npz["promo_up_ids"], dtype=np.int64).tolist() if "promo_up_ids" in oof_npz.files else up_ids_m
                        pr_vids_m = [str(s) for s in oof_npz["promo_video_ids"].tolist()] if "promo_video_ids" in oof_npz.files else None

                    av_up_ids_m = np.asarray(oof_npz["av_up_ids"], dtype=np.int64).tolist() if "av_up_ids" in oof_npz.files else None
                    av_vids_m = [str(s) for s in oof_npz["av_video_ids"].tolist()] if "av_video_ids" in oof_npz.files else None
                    if all(k in oof_npz.files for k in ("z_av_fit", "meta_x37_fit", "meta_m6_fit", "y_av_fit")):
                        za_t = torch.from_numpy(np.asarray(oof_npz["z_av_fit"], dtype=np.float32))
                        x37_t = torch.from_numpy(np.asarray(oof_npz["meta_x37_fit"], dtype=np.float32))
                        m6_t = torch.from_numpy(np.asarray(oof_npz["meta_m6_fit"], dtype=np.float32))
                        ya_t = torch.from_numpy(np.asarray(oof_npz["y_av_fit"], dtype=np.float32))
                    if all(k in oof_npz.files for k in ("av_promo_vod_1hz", "av_core_vod_1hz", "av_promo_live_1hz", "av_core_live_1hz", "av_valid_1hz", "av_promo_y_1hz")):
                        ov_arr = np.asarray(oof_npz["av_overlap_t_tr"], dtype=np.int8) if "av_overlap_t_tr" in oof_npz.files else None
                        crf3_inputs = {
                            "promo_live": np.asarray(oof_npz["av_promo_live_1hz"], dtype=np.float32),
                            "core_live": np.asarray(oof_npz["av_core_live_1hz"], dtype=np.float32),
                            "promo_vod": np.asarray(oof_npz["av_promo_vod_1hz"], dtype=np.float32),
                            "core_vod": np.asarray(oof_npz["av_core_vod_1hz"], dtype=np.float32),
                            "valid_1hz": np.asarray(oof_npz["av_valid_1hz"], dtype=np.float32),
                            "promo_y_1hz": np.asarray(oof_npz["av_promo_y_1hz"], dtype=np.float32),
                            "cbm14_vod": np.asarray(oof_npz["av_cbm14_vod"], dtype=np.float32) if "av_cbm14_vod" in oof_npz.files else np.zeros((int(oof_npz["av_promo_vod_1hz"].shape[0]), 14), dtype=np.float32),
                            "z_sys2_delta": np.asarray(oof_npz["av_z_sys2_delta"], dtype=np.float32) if "av_z_sys2_delta" in oof_npz.files else np.zeros((int(oof_npz["av_promo_vod_1hz"].shape[0]),), dtype=np.float32),
                            "z_vid_vod": np.asarray(oof_npz["z_av_fit"], dtype=np.float64) if "z_av_fit" in oof_npz.files else np.zeros((int(oof_npz["av_promo_vod_1hz"].shape[0]),), dtype=np.float64),
                            "y_vid": np.asarray(oof_npz["y_av_fit"], dtype=np.float64) if "y_av_fit" in oof_npz.files else np.zeros((int(oof_npz["av_promo_vod_1hz"].shape[0]),), dtype=np.float64),
                            "av_up_ids": av_up_ids_m if av_up_ids_m is not None else list(range(int(oof_npz["av_promo_vod_1hz"].shape[0]))),
                            "clean_mask_682": (ov_arr == 0) if (ov_arr is not None and ov_arr.size == int(oof_npz["av_promo_vod_1hz"].shape[0])) else None,
                        }
                    if zf.size == 0 or len(z_q3) == 0 or len(z_q3) != len(t_q3):
                        raise ValueError("Invalid/empty --calib-oof-npz arrays for m4b-calib-meta")

                # 0. Pre-EVT / Pre-LUT / Pre-Meta `long_focal_router` zero-leakage L14 search on `cal_fit`!
                evt_base = fit_q3_dedup_evt_threshold(
                    z_q3, t_q3, max_q3_fpr=0.0040, bonferroni_m=1,
                    z_prellm=z_prellm_evt, z_ood_clean_hu=z_ood_evt, z_clean_sec=z_clean_sec_evt,
                )
                long_focal_router_man: Dict[str, Any] = {
                    "enabled": False,
                    "min_chars": 260,
                    "ramp_chars": 60,
                    "win_chars": 160,
                    "r0_max_len": 1024,
                    "blend_w": 0.45,
                    "z_gate_margin": 0.65,
                }
                if (not args.smoke_test) and ("z_focal_fit" in oof_npz.files) and ("clean_len_fit" in oof_npz.files):
                    zf_foc_fit = np.asarray(oof_npz["z_focal_fit"], dtype=np.float64)
                    cl_foc_fit = np.asarray(oof_npz["clean_len_fit"], dtype=np.int32)
                    zf_foc_q3 = np.asarray(oof_npz["z_focal_q3"], dtype=np.float64) if "z_focal_q3" in oof_npz.files else None
                    cl_foc_q3 = np.asarray(oof_npz["clean_len_q3"], dtype=np.int32) if "clean_len_q3" in oof_npz.files else None
                    if used_q3_meta and zf_foc_q3 is not None and cl_foc_q3 is not None and "z_focal_q3_meta" in oof_npz.files and "clean_len_q3_meta" in oof_npz.files:
                        zf_foc_q3 = np.concatenate([zf_foc_q3, np.asarray(oof_npz["z_focal_q3_meta"], dtype=np.float64)])
                        cl_foc_q3 = np.concatenate([cl_foc_q3, np.asarray(oof_npz["clean_len_q3_meta"], dtype=np.int32)])
                    zf_foc_pre = np.asarray(oof_npz["z_focal_prellm_fit"], dtype=np.float64) if "z_focal_prellm_fit" in oof_npz.files else None
                    cl_foc_pre = np.asarray(oof_npz["clean_len_prellm_fit"], dtype=np.int32) if "clean_len_prellm_fit" in oof_npz.files else None
                    zf_foc_ood = np.asarray(oof_npz["z_focal_ood_fit"], dtype=np.float64) if "z_focal_ood_fit" in oof_npz.files else None
                    cl_foc_ood = np.asarray(oof_npz["clean_len_ood_fit"], dtype=np.int32) if "clean_len_ood_fit" in oof_npz.files else None
                    zf_foc_cs = np.asarray(oof_npz["z_focal_cs_fit"], dtype=np.float64) if "z_focal_cs_fit" in oof_npz.files else None
                    cl_foc_cs = np.asarray(oof_npz["clean_len_cs_fit"], dtype=np.int32) if "clean_len_cs_fit" in oof_npz.files else None
                    neg_sl_focal: List[Tuple[str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = [
                        ("q3", np.asarray(z_q3, dtype=np.float64), zf_foc_q3, cl_foc_q3),
                    ]
                    if z_prellm_evt is not None:
                        neg_sl_focal.append(("prellm", z_prellm_evt, zf_foc_pre, cl_foc_pre))
                    if z_ood_evt is not None:
                        neg_sl_focal.append(("ood", z_ood_evt, zf_foc_ood, cl_foc_ood))
                    if z_clean_sec_evt is not None:
                        neg_sl_focal.append(("clean_sec", z_clean_sec_evt, zf_foc_cs, cl_foc_cs))
                    long_focal_router_man = _tr_fit_long_focal_router_v500(
                        zf, yf, zf_foc_fit, cl_foc_fit, float(evt_base["z_thr"]), neg_slices=neg_sl_focal,
                    )
                    if bool(long_focal_router_man.get("enabled", False)):
                        zt_b = float(evt_base["z_thr"])
                        zf = _tr_route_array_focal_v500(zf, zf_foc_fit, cl_foc_fit, zt_b, long_focal_router_man)
                        if zf_foc_q3 is not None and cl_foc_q3 is not None:
                            z_q3 = _tr_route_array_focal_v500(np.asarray(z_q3, dtype=np.float64), zf_foc_q3, cl_foc_q3, zt_b, long_focal_router_man).tolist()
                        if z_prellm_evt is not None and zf_foc_pre is not None and cl_foc_pre is not None:
                            z_prellm_evt = _tr_route_array_focal_v500(z_prellm_evt, zf_foc_pre, cl_foc_pre, zt_b, long_focal_router_man)
                        if z_ood_evt is not None and zf_foc_ood is not None and cl_foc_ood is not None:
                            z_ood_evt = _tr_route_array_focal_v500(z_ood_evt, zf_foc_ood, cl_foc_ood, zt_b, long_focal_router_man)
                        if z_clean_sec_evt is not None and zf_foc_cs is not None and cl_foc_cs is not None:
                            z_clean_sec_evt = _tr_route_array_focal_v500(z_clean_sec_evt, zf_foc_cs, cl_foc_cs, zt_b, long_focal_router_man)
                        if ("z_focal_meta" in oof_npz.files) and ("clean_len_meta" in oof_npz.files) and int(oof_npz["z_focal_meta"].size) == int(z_meta_ai_t.numel()):
                            z_m_routed = _tr_route_array_focal_v500(
                                z_meta_ai_t.numpy().astype(np.float64),
                                np.asarray(oof_npz["z_focal_meta"], dtype=np.float64),
                                np.asarray(oof_npz["clean_len_meta"], dtype=np.int32),
                                zt_b,
                                long_focal_router_man,
                            )
                            z_meta_ai_t = torch.from_numpy(z_m_routed.astype(np.float32))
                        elif int(zf_foc_fit.size) == int(z_meta_ai_t.numel()):
                            z_meta_ai_t = torch.from_numpy(zf.astype(np.float32))
                        print(f"[m4b:long_focal_router] ENABLED pre-EVT: {long_focal_router_man}", flush=True)
                    else:
                        print(f"[m4b:long_focal_router] kept disabled: {long_focal_router_man}", flush=True)

                # 1. Final Zero-leak L37 4-Gate Robust EVT (re-fitted on exact post-router OOF when router active!)
                evt = (
                    fit_q3_dedup_evt_threshold(
                        z_q3, t_q3, max_q3_fpr=0.0040, bonferroni_m=1,
                        z_prellm=z_prellm_evt, z_ood_clean_hu=z_ood_evt, z_clean_sec=z_clean_sec_evt,
                    )
                    if bool(long_focal_router_man.get("enabled", False))
                    else evt_base
                )
                # 2. Dual-Layer Calibration:
                #    (a) Layer 1: Exact inductive Venn-Abers K=256 FP32 IVAP LUT (`ivap_f32_b64`) + `cal_3zone_posterior`
                #    (b) Layer 2: Decision-Aligned `v240_3zone_monotonic` 256-knot LUT anchored at `z0 = evt.z_thr + ln(2)` (true z_raw L9!)
                #    (c) Zero-Coupling Promo Asymmetric 2-Zone Calibration `cal_promo` (`[ARB-7]`, 0 AI touch)
                ivap = fit_host_fp32_ivap_lut_v500(zf + math.log(2.0), yf)
                ivap_raw = ivap.pack_bytes()
                ivap_sha = _sha256_bytes(ivap_raw)
                cal_post = fit_plateau_3zone_posterior_calibrator(
                    zf, yf, z_bin_offset=math.log(2.0), group_ids=up_ids_m, ivap_lut=ivap,
                )
                cal = fit_plateau_3zone_calibrator(
                    zf, yf, z_thr=evt["z_thr"], z_bin_offset=math.log(2.0), group_ids=up_ids_m, ivap_lut=ivap, z_clean_hu=z_ood_evt,
                )
                cal_promo = fit_promo_calibrator_v500(
                    z_promo_cal_np if z_promo_cal_np is not None else (zp_t.numpy() if zp_t is not None else None),
                    y_promo_cal_np if y_promo_cal_np is not None else (yp_t.numpy() if yp_t is not None else None),
                    group_ids=pr_cal_ups_m if pr_cal_ups_m is not None else pr_ups_m,
                )

                # 3. Meta-V5 Double-Reinforced 5-Fold UP/Video-Disjoint 3-Head Fit (`[ARB-1]` R2 mask, `[ARB-7]` Promo anchor sync!)
                z_thr_bin = float(cal["params"]["z_thr"])
                z_thr_pr_anchor = float(cal_promo.get("params", {}).get("z_thr", 0.0))
                assert math.isfinite(z_thr_bin), f"Non-finite cal['params']['z_thr']: {z_thr_bin}"
                assert math.isfinite(z_thr_pr_anchor), f"Non-finite cal_promo['params']['z_thr']: {z_thr_pr_anchor}"
                if hasattr(cpu_model.meta_head.meta_t_ai, "set_threshold_anchor"):
                    cpu_model.meta_head.meta_t_ai.set_threshold_anchor(z_thr_bin, z_is_centered_3c=True)
                    cpu_model.meta_head.meta_t_promo.set_threshold_anchor(z_thr_pr_anchor, z_is_centered_3c=False)
                    cpu_model.meta_head.meta_av.set_threshold_anchor(0.0, z_is_centered_3c=False)
                meta_res = fit_up_disjoint_meta_v500(
                    cpu_model,
                    z_meta_ai_t,
                    x48_t,
                    m7_t,
                    y_meta_ai_t,
                    meta_ai_ups_m,
                    ai_video_ids=ai_vids_m,
                    ai_clean_sec_neg_mask=ai_clean_sec_m,
                    z_promo_fit=zp_t,
                    x20_fit=x20_t,
                    m5_fit=m5_t,
                    y_promo_fit=yp_t,
                    promo_up_ids=pr_ups_m,
                    promo_video_ids=pr_vids_m,
                    z_av_fit=za_t,
                    x37_fit=x37_t,
                    m6_fit=m6_t,
                    y_av_fit=ya_t,
                    av_up_ids=av_up_ids_m,
                    av_video_ids=av_vids_m,
                    fast_mode=bool(args.smoke_test),
                )
                meta_triad_bytes = cpu_model.meta_head.pack_triad_bytes()
                meta_cls = cpu_model.meta_head.__class__
                meta_verify = meta_cls.verify_triad_bytes(meta_triad_bytes)
                meta_reloaded = meta_cls.from_triad_bytes(meta_triad_bytes).eval() if hasattr(meta_cls, "from_triad_bytes") else cpu_model.meta_head
                # Direct post-pack 4-corner monotonicity & Q11 zero-drift audit on serialized triad
                z_chk = torch.linspace(-15.0, 15.0, 201, dtype=torch.float32, requires_grad=True)
                triad_min_dz: Dict[str, float] = {}
                triad_drift0: Dict[str, float] = {}
                for h_name, h_mod, h_dim, h_grp in (
                    ("meta_t_ai", meta_reloaded.meta_t_ai, 48, 7),
                    ("meta_t_promo", meta_reloaded.meta_t_promo, 20, 5),
                    ("meta_av", meta_reloaded.meta_av, 37, 6),
                ):
                    dz_min = _check_meta_4corner_min_dz(h_mod, torch.device("cpu"))
                    assert dz_min >= 1.0, f"{h_name} violated 4-corner dz/dz >= 1.0: {dz_min}"
                    triad_min_dz[h_name] = round(dz_min, 6)
                    if bool(meta_res["heads"][h_name].get("fallback_zero_used", False)):
                        with torch.no_grad():
                            x_fix = torch.full((201, h_dim), 1.0, dtype=torch.float32)
                            m_fix = torch.ones((201, h_grp), dtype=torch.float32)
                            d0 = float((h_mod(z_chk.detach(), x_fix, m_fix) - z_chk.detach()).abs().max().item())
                        assert d0 == 0.0, f"{h_name} Q11 fallback non-zero drift: {d0}"
                        triad_drift0[h_name] = d0
                meta_res["triad_bytes"] = len(meta_triad_bytes)
                meta_res["triad_verified"] = meta_verify
                meta_res["triad_min_dz"] = triad_min_dz
                meta_res["triad_drift0"] = triad_drift0

                # 4. 5-Fold UP-Disjoint Separate Live & VOD `Crf3ConfigV5` + `evt_vid` + 682-clean diagnostic
                if crf3_inputs is not None:
                    crf3_res = fit_up_disjoint_crf3_v500(**crf3_inputs, fast_mode=bool(args.smoke_test))
                else:
                    crf3_res = fit_up_disjoint_crf3_v500(
                        np.zeros((0, 60)), np.zeros((0, 60)), np.zeros((0, 60)), np.zeros((0, 60)),
                        np.zeros((0, 60)), np.zeros((0, 60)), np.zeros((0, 14)), np.zeros((0,)),
                        np.zeros((0,)), np.zeros((0,)), [], fast_mode=True,
                    )
                evt_vid = dict(crf3_res["evt_vid"])
                # RC-08 decoupling: persist independent `sys2_vid_weight ∈ {0.0, 1.0}` into `evt_vid`!
                s2_w_man = 0.0
                s2_gate_p = work_dir / "sys2_gate.json"
                if not args.smoke_test and "sys2_vid_weight" in oof_npz.files:
                    s2_w_man = float(oof_npz["sys2_vid_weight"].item())
                elif s2_gate_p.is_file():
                    s2_w_man = float(json.loads(s2_gate_p.read_text(encoding="utf-8")).get("sys2_vid_weight", 0.0))
                evt_vid["sys2_vid_weight"] = 1.0 if s2_w_man >= 0.5 else 0.0
                crf3_live = crf3_res["crf3_live"]
                crf3_vod = crf3_res["crf3_vod"]

                # Load persisted L6 `r0_routing.json` if produced by `r0-distill`
                r0_routing_p = work_dir / "r0_routing.json"
                if r0_routing_p.is_file():
                    r0_routing_man = json.loads(r0_routing_p.read_text(encoding="utf-8"))
                else:
                    r0_routing_man = {"active": False, "certified_cal_fit": False, "thr_ai": -1e4, "thr_pr": -1e4, "r0_thr_ai": -1e4, "r0_thr_pr": -1e4}

                # 5. Compact zero-PII 32-bin negative baseline histogram for drift canary (version=5)
                z_neg = zf[yf < 0.5]
                hist_counts, _ = np.histogram(z_neg if z_neg.size else np.zeros(1), bins=32, range=(-8.0, 8.0))
                drift_h0 = (hist_counts.astype(np.float64) / max(1.0, float(hist_counts.sum()))).tolist()
                bundle_manifest: Dict[str, Any] = {
                    "version": V500_VERSION_TAG,
                    "plan_name": eff_plan,
                    "evt": evt,
                    "evt_vid": evt_vid,
                    "crf3_live": crf3_live,
                    "crf3_vod": crf3_vod,
                    "crf3_diag_682": crf3_res.get("diag_682", {}),
                    "cal_3zone": cal,
                    "cal": cal,
                    "cal_3zone_posterior": cal_post,
                    "cal_posterior": cal_post,
                    "cal_promo": cal_promo,
                    "long_focal_router": long_focal_router_man,
                    "r0_routing": r0_routing_man,
                    "z_bin_convention": "z_ai + ln(2)",
                    "ivap_space": "z_bin",
                    "ivap_f32_bytes": len(ivap_raw),
                    "ivap_f32_sha256": ivap_sha,
                    "ivap_knots_sha256": ivap_sha,
                    "ivap_f32_b64": base64.b64encode(ivap_raw).decode("ascii"),
                    "ivap": {"bytes": len(ivap_raw), "sha256": ivap_sha, "space": "z_bin"},
                    "meta_head": meta_res,
                    "meta": meta_res,
                    "meta_triad_sha256": _sha256_bytes(meta_triad_bytes),
                    "oof_mgvz_sha256": oof_sha_recorded,
                    "drift_canary_version": 5,
                    "drift_h0": [round(float(x), 6) for x in drift_h0],
                    "spine_sha256": spine_sha,
                    "block234_sha256": block234_sha,
                }
                bundle_manifest["calib_sha256"] = _sha256_bytes(
                    json.dumps(
                        {
                            k: bundle_manifest[k]
                            for k in (
                                "evt",
                                "evt_vid",
                                "cal_3zone",
                                "cal_3zone_posterior",
                                "cal_promo",
                                "long_focal_router",
                                "r0_routing",
                                "crf3_live",
                                "crf3_vod",
                                "ivap_f32_sha256",
                                "meta_triad_sha256",
                            )
                        },
                        sort_keys=True,
                    ).encode("utf-8")
                )
                # 6. Export 18-file bootable bundle under Option (A): restore pre-fit meta_head so raw `.mgvz` SHA === `oof_mgvz_sha256`!
                if not args.smoke_test:
                    if (not args.vocab_path) or (not Path(args.vocab_path).is_file()):
                        raise ValueError("Non-smoke m4b-calib-meta requires real --vocab-path (never ship stub vocab!).")
                    if (not args.charlm_path) or (not Path(args.charlm_path).is_file()):
                        raise ValueError("Non-smoke m4b-calib-meta requires real --charlm-path (never ship stub charlm!).")
                meta_sd_fitted = copy.deepcopy(cpu_model.meta_head.state_dict())
                cpu_model.meta_head.load_state_dict(meta_sd_before, strict=True)
                out_bundle_dir = Path(args.out_dir) if args.out_dir else (work_dir / "release_pack_v500")
                exp_rep = export_v500_bootable_bundle(
                    cpu_model, out_bundle_dir, plan_name=eff_plan, manifest=bundle_manifest,
                    charlm_path=args.charlm_path, vocab_path=args.vocab_path,
                    meta_triad_bytes=meta_triad_bytes, verify_rehydrate=True,
                )
                shipped_zip_p = out_bundle_dir / "meguviz_cac_v500_bootable.zip"
                shipped_mgvz_sha = ""
                if shipped_zip_p.is_file():
                    with zipfile.ZipFile(shipped_zip_p, "r") as zf_chk:
                        shipped_mgvz_sha = _sha256_bytes(zf_chk.read("bundle_v12a_omni_v5.mgvz"))
                if (not args.smoke_test) and oof_sha_recorded and shipped_mgvz_sha:
                    assert shipped_mgvz_sha.lower() == oof_sha_recorded.lower(), (
                        f"Zero-drift OOF violation at export: oof_mgvz_sha256={oof_sha_recorded} != shipped={shipped_mgvz_sha}"
                    )
                cpu_model.meta_head.load_state_dict(meta_sd_fitted, strict=True)
                model.to(device)
            receipt["stages"][st_name] = {
                "evt": evt,
                "evt_vid": evt_vid,
                "crf3_live": crf3_live,
                "crf3_vod": crf3_vod,
                "crf3_diag_682": crf3_res.get("diag_682", {}),
                "cal": cal,
                "cal_posterior": cal_post,
                "r0_routing": r0_routing_man,
                "ivap_bytes": len(ivap_raw),
                "ivap_sha256": ivap_sha,
                "calib_sha256": bundle_manifest["calib_sha256"],
                "oof_mgvz_sha256": oof_sha_recorded,
                "shipped_mgvz_sha256": shipped_mgvz_sha,
                "meta": meta_res,
                "export": {
                    "zip_mib": exp_rep["zip_mib"],
                    "allowlist_count": exp_rep["allowlist_count"],
                    "rehydrate_verified": exp_rep["rehydrate_verified"],
                },
            }

        # Persist canonical stage handoff checkpoint for multi-process shell stage chaining (#563 §1)
        if not args.smoke_test:
            handoff_payload = {
                "schema": "MEGUVIZ_V500_HANDOFF",
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "stage": st_name,
                "lardo_plan_name": eff_plan,
                "spine_sha256": spine_sha,
                "block234_sha256": block234_sha,
            }
            per_stage_h = work_dir / f"handoff_{st_name}.pt"
            for dst_h in (per_stage_h, handoff_latest):
                tmp_h = dst_h.with_suffix(f".{os.getpid()}.tmp")
                with open(tmp_h, "wb") as f_h:
                    torch.save(handoff_payload, f_h)
                    f_h.flush()
                    os.fsync(f_h.fileno())
                os.replace(str(tmp_h), str(dst_h))
            _write_json_atomic(handoff_meta_p, {"last_stage": st_name, "lardo_plan_name": eff_plan, "spine_sha256": spine_sha, "block234_sha256": block234_sha})

    ckpt_mgr.join()
    elapsed = time.perf_counter() - t_start
    receipt["elapsed_s"] = round(elapsed, 3)
    _write_json_atomic(work_dir / "train_v500_receipt.json", receipt)
    return receipt


def _text_single_step(
    model: MeguvizOmniV500Model,
    opt: torch.optim.Optimizer,
    tb: Optional[Mapping[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    *,
    ref_model: Optional[MeguvizOmniV500Model] = None,
    l2sp_anchors: Optional[Sequence[Tuple[nn.Parameter, torch.Tensor, float]]] = None,
    st_temp: float = 1.25,
    tok: Any = None,
    charlm: Any = None,
    max_len: int = 512,
    engram_prime_mod: int = 16381,
    rng: Optional[random.Random] = None,
    pauc_bank_buf: Optional[Any] = None,
    max_bank_batches: int = 64,
    t_cf_cyc: Optional[_CyclicLoaderV500] = None,
    t_train_cyc: Optional[_CyclicLoaderV500] = None,
    grad_accum: int = 1,
    sub8_head: Optional[nn.Module] = None,
    aux_emb_proj: Optional[nn.Module] = None,
    aux_t1_head: Optional[nn.Module] = None,
    promo_neg_queue: Optional[Any] = None,
    k_e1: int = 0,
    pauc_bank_w: float = 0.16,
    qat_spans: Optional[Any] = None,
    dual_b4_model: Optional[MeguvizOmniV500Model] = None,
    dual_b6_model: Optional[MeguvizOmniV500Model] = None,
    dual_init_legacy_b4: bool = False,
    step_idx: int = 0,
) -> float:
    """`L7`/`Q5`/`[ARB-5]` text QAT step: true `grad_accum`, aux heads + warm banks, `0.65*task + 0.35*fp16_kd`, aligned `+ _LN2`."""
    ga_n = max(1, int(grad_accum)) if t_train_cyc is not None else 1
    opt.zero_grad(set_to_none=True)
    is_sym_bank = pauc_bank_buf is not None and hasattr(pauc_bank_buf, "compute_loss")
    loss_acc = 0.0
    ov_qat = {
        "pauc_bank_w": float(pauc_bank_w),
        "kd_4t_w": 0.45,
        "con_w": 0.0,
        "gram_resim_w": 0.0,
        "sub8_ce_w": 0.0,
        "sub8_rld_w": 0.0,
        "t1_w": 0.0,
    }
    for ga_i in range(ga_n):
        tb_cur = t_train_cyc.next_batch() if (t_train_cyc is not None and (ga_i > 0 or tb is None)) else tb
        assert tb_cur is not None
        t_ids_c, t_msk_c, eg_c, ts20_c, sp_c = _trim_text_batch_leff_v500(
            tb_cur["token_ids"], tb_cur["attn_mask"], tb_cur["eg_ids"], tb_cur["tok_side20"], tb_cur.get("span_mask")
        )
        t_ids = t_ids_c.to(device, dtype=torch.int32, non_blocking=True)
        t_msk = t_msk_c.to(device, dtype=torch.float32, non_blocking=True)
        eg = eg_c.to(device, dtype=torch.int32, non_blocking=True)
        ts20 = ts20_c.to(device, dtype=torch.float32, non_blocking=True)
        tb_l = dict(tb_cur)
        tb_l["attn_mask"] = t_msk_c
        if sp_c is not None:
            tb_l["span_mask"] = sp_c
        q_dual_pure = (dual_b4_model is not None and dual_b6_model is not None and ref_model is not None)
        if q_dual_pure:
            q_do_e1 = (not dual_init_legacy_b4) and int(k_e1) > 0 and (int(step_idx) % 2 == 0) and (ga_i == 0)
            if q_do_e1:
                e1_idx = _select_stratified_e1_indices_v500(tb_cur, int(k_e1))
                e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                    tb_cur, tok=tok, charlm=charlm, max_len=max_len,
                    engram_prime_mod=engram_prime_mod, rng=rng or random.Random(500), device=device, sub_idx=e1_idx,
                )
            else:
                e1_idx = None
                e_ids = e_msk = e_eg = e_ts20 = None
        else:
            e1_idx = _select_stratified_e1_indices_v500(tb_cur, int(k_e1)) if int(k_e1) > 0 else None
            e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                tb_cur, tok=tok, charlm=charlm, max_len=max_len,
                engram_prime_mod=engram_prime_mod, rng=rng or random.Random(500), device=device, sub_idx=e1_idx,
            )
        ref_out: Optional[Dict[str, torch.Tensor]] = None
        if ref_model is not None:
            with torch.no_grad():
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    ref_out = ref_model.forward_text(t_ids, t_msk, eg, ts20)
        q_b4_out: Optional[Dict[str, torch.Tensor]] = None
        q_b6_out: Optional[Dict[str, torch.Tensor]] = None
        if dual_b4_model is not None and dual_b6_model is not None:
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                q_b4_out = dual_b4_model.forward_text(
                    t_ids, t_msk, eg,
                    _ts20_for_dual_init_v500(ts20, t_msk, legacy_b4=dual_init_legacy_b4),
                    return_features=True,
                )
                q_b6_out = dual_b6_model.forward_text(
                    t_ids, t_msk, eg,
                    _adapt_ts20_to_b6_schema_v500(ts20, t_msk, tb_cur.get("b6_g9_ch48")),
                    return_features=True,
                )
        bank_arg = pauc_bank_buf if is_sym_bank else (
            torch.cat(pauc_bank_buf, dim=0) if (pauc_bank_buf is not None and len(pauc_bank_buf) > 0) else None
        )
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_text(t_ids, t_msk, eg, ts20, return_features=True)
            if q_dual_pure and ref_out is not None and q_b4_out is not None and q_b6_out is not None:
                # Plan-B.8.5 ([P0-NEON-B85-2]): Scale-locked eval-QAT (0.70*ref_out + 0.30*dual_q + 0.10*pauc_bank + throttled E1!)
                l_kd = (
                    1.6 * F.smooth_l1_loss(out["z_ai"].float(), ref_out["z_ai"].float(), beta=0.5)
                    + 0.9 * F.smooth_l1_loss(out["z_pr"].float(), ref_out["z_pr"].float(), beta=0.5)
                    + 0.5 * _fp32_xlogy_kl(
                        F.softmax(ref_out["logit_ai_3"].float(), dim=-1),
                        F.log_softmax(out["logit_ai_3"].float(), dim=-1),
                    ).mean()
                )
                if "logit_pr_3" in out and "logit_pr_3" in ref_out:
                    l_kd = l_kd + 0.35 * (
                        _fp32_xlogy_kl(
                            F.softmax(ref_out["logit_pr_3"].float() / 1.5, dim=-1),
                            F.log_softmax(out["logit_pr_3"].float() / 1.5, dim=-1),
                        ).mean()
                        * 2.25
                    )
                l_dual_q = _compute_dual_basin_kd_loss_v500(
                    out, q_b4_out, q_b6_out, tb_l, include_gt_q3=False, include_pr_kd=False,
                    pauc_bank=(None if dual_init_legacy_b4 else bank_arg),
                    pauc_bank_w=(0.0 if dual_init_legacy_b4 else 0.10),
                )
                loss_scaled = ((0.55 * l_kd + 0.45 * l_dual_q) if dual_init_legacy_b4 else (0.70 * l_kd + 0.30 * l_dual_q)) / float(ga_n)
                if (not dual_init_legacy_b4) and e1_idx is not None and e_ids is not None:
                    out_e1_q = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
                    e_idx_q = e1_idx.to(device, dtype=torch.long)
                    pa_b_q = F.softmax(out["logit_ai_3"][e_idx_q].detach().float(), dim=-1).clamp_min(1e-7)
                    pa_e1_q = F.softmax(out_e1_q["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
                    l_e1_q = _fp32_jsd_3c(pa_b_q, pa_e1_q).mean() + 0.20 * F.smooth_l1_loss(
                        out_e1_q["z_ai"].float(), out["z_ai"][e_idx_q].detach().float(), beta=0.3
                    )
                    if "logit_pr_3" in out and "logit_pr_3" in out_e1_q:
                        pp_b_q = F.softmax(out["logit_pr_3"][e_idx_q].detach().float(), dim=-1).clamp_min(1e-7)
                        pp_e1_q = F.softmax(out_e1_q["logit_pr_3"].float(), dim=-1).clamp_min(1e-7)
                        l_e1_q = l_e1_q + 0.50 * (
                            _fp32_jsd_3c(pp_b_q, pp_e1_q).mean()
                            + 0.20 * F.smooth_l1_loss(out_e1_q["z_pr"].float(), out["z_pr"][e_idx_q].detach().float(), beta=0.3)
                        )
                    loss_scaled = loss_scaled + 0.15 * l_e1_q
            else:
                out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
                s8_lg = sub8_head(out["h_last_pool"].float()) if (sub8_head is not None and "h_last_pool" in out) else None
                a_emb = aux_emb_proj(out["h_last_pool"].float()) if (aux_emb_proj is not None and "h_last_pool" in out) else None
                a_t1 = aux_t1_head(out["h_t1_pool"].float()) if (aux_t1_head is not None and "h_t1_pool" in out) else None
                task_loss, _ = _compute_text_loss_v500(
                    out, tb_l, pauc_bank=bank_arg, pauc_w=0.30, e1_out=out_e1, e1_w=0.20, e1_sub_idx=e1_idx,
                    st_temp=st_temp, sub8_logits=s8_lg, aux_emb128=a_emb, aux_t1_logits=a_t1,
                    promo_neg_queue=promo_neg_queue, loss_overrides=ov_qat,
                )
                if ref_out is not None:
                    l_kd = (
                        1.6 * F.smooth_l1_loss(out["z_ai"].float(), ref_out["z_ai"].float(), beta=0.5)
                        + 0.9 * F.smooth_l1_loss(out["z_pr"].float(), ref_out["z_pr"].float(), beta=0.5)
                        + 0.5 * _fp32_xlogy_kl(
                            F.softmax(ref_out["logit_ai_3"].float(), dim=-1),
                            F.log_softmax(out["logit_ai_3"].float(), dim=-1),
                        ).mean()
                    )
                    if "logit_pr_3" in out and "logit_pr_3" in ref_out:
                        l_kd = l_kd + 0.35 * (
                            _fp32_xlogy_kl(
                                F.softmax(ref_out["logit_pr_3"].float() / 1.5, dim=-1),
                                F.log_softmax(out["logit_pr_3"].float() / 1.5, dim=-1),
                            ).mean()
                            * 2.25
                        )
                    loss_scaled = (0.65 * task_loss + 0.35 * l_kd) / float(ga_n)
                else:
                    loss_scaled = task_loss / float(ga_n)
            if t_cf_cyc is not None and ga_i == 0:
                cf_w = (0.65 * 0.15) if ref_out is not None else 0.15
                loss_scaled = loss_scaled + cf_w * _compute_cf_pair_loss_v500(model, t_cf_cyc.next_batch(), device, margin_ai=2.2, margin_pr=1.5)
            if l2sp_anchors and ga_i == 0:
                loss_scaled = loss_scaled + _compute_l2sp_loss(l2sp_anchors, device)
        (scaler.scale(loss_scaled) if scaler else loss_scaled).backward()
        loss_acc += float(loss_scaled.detach().item())
        if pauc_bank_buf is not None and (not is_sym_bank):
            with torch.no_grad():
                y_ai_b = tb_cur["y_ai"].to(device, non_blocking=True)
                has_ai_b = tb_cur.get("has_ai", (y_ai_b >= 0).float()).to(device, non_blocking=True)
                is_q3_b = tb_cur.get("is_q3", torch.zeros_like(has_ai_b)).to(device, non_blocking=True)
                is_hu_b = tb_cur.get("is_hu_clean", (y_ai_b == 0).float()).to(device, non_blocking=True)
                is_sf_b = tb_cur.get("is_soft_t2", torch.zeros_like(has_ai_b)).to(device, non_blocking=True)
                hb_q = tb_cur.get("has_bridge", torch.zeros_like(has_ai_b)).to(device, non_blocking=True)
                ta_q = tb_cur.get("t_ai_4t", torch.zeros_like(has_ai_b)).to(device, non_blocking=True)
                mislabeled_q = (hb_q > 0.5) & (ta_q > 1.25)
                cb_q = (hb_q < 0.5) | (ta_q < 0.35)
                hm_q = (has_ai_b > 0.5) & (y_ai_b <= 0) & (is_q3_b < 0.5) & (is_hu_b > 0.5) & (is_sf_b < 0.5) & (~mislabeled_q) & cb_q
                # `_LN2` Site 3: list fallback bank MUST also store aligned z_ai + ln(2)!
                pauc_bank_buf.append(torch.where(hm_q, (out["z_ai"].detach().float() + _LN2).clamp(-8.0, 4.0), out["z_ai"].new_full((), -1e4)))
                if len(pauc_bank_buf) > max(1, int(max_bank_batches)):
                    pauc_bank_buf.pop(0)
    _optimizer_step_with_guards(model, opt, scaler=scaler, qat_spans=qat_spans)
    return float(loss_acc)


def _omni_single_step(
    model: MeguvizOmniV500Model,
    opt: torch.optim.Optimizer,
    ob: Mapping[str, Any],
    mel_ext: GpuLogMelSpecAugExtractorV500,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    gen: torch.Generator,
    *,
    step_idx: int = 1,
    ref_model: Optional[MeguvizOmniV500Model] = None,
    l2sp_anchors: Optional[Sequence[Tuple[nn.Parameter, torch.Tensor, float]]] = None,
) -> float:
    """`L7` omni QAT step: 50/50 Live/VOD + frozen-FP16 self-distill + `L2-SP`."""
    opt.zero_grad(set_to_none=True)
    wb = _move_omni_batch_for_model(ob, device)
    wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage="m4a-lardo-qat", training=False, generator=gen)
    is_live = (int(step_idx) % 2 == 0)
    ref_out: Optional[Dict[str, torch.Tensor]] = None
    if ref_model is not None:
        with torch.no_grad():
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                ref_out = ref_model.forward_omni(wb, is_live=is_live)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.forward_omni(wb, is_live=is_live)
        task_loss, _ = _compute_omni_loss_v500(out, wb, pauc_w=0.08)
        if ref_out is not None:
            l_kd = (
                1.5 * F.smooth_l1_loss(out["promo_logit_1hz"].float(), ref_out["promo_logit_1hz"].float(), beta=0.5)
                + 1.0 * F.smooth_l1_loss(out["core_logit_1hz"].float(), ref_out["core_logit_1hz"].float(), beta=0.5)
                + 1.0 * F.smooth_l1_loss(out["video_mil_logit"].float(), ref_out["video_mil_logit"].float(), beta=0.5)
                + 0.5 * F.smooth_l1_loss(out["cbm14_logits"].float(), ref_out["cbm14_logits"].float(), beta=0.5)
            )
            loss = 0.5 * l_kd + 0.5 * task_loss
        else:
            loss = task_loss
        if l2sp_anchors:
            loss = loss + _compute_l2sp_loss(l2sp_anchors, device)
    (scaler.scale(loss) if scaler else loss).backward()
    _optimizer_step_with_guards(model, opt, scaler=scaler)
    return float(loss.detach().item())


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Single-GPU Adaptive Trainer")
    ap.add_argument("--stage", choices=STAGE_CHOICES_V500, default="all")
    ap.add_argument("--stages", type=str, default="", help="Optional comma-separated stage list (e.g. m1-text,r0-distill)")
    ap.add_argument("--auto-r0-distill", action="store_true", help="Automatically run r0-distill after standalone --stage m1-text")
    ap.add_argument("--r0-steps", type=int, default=800, help="b0_r0.r0 distillation steps (default 800)")
    ap.add_argument("--r0-lr", type=float, default=1e-3, help="b0_r0.r0 distillation peak LR (default 1e-3)")
    ap.add_argument("--work-dir", type=Path, default=Path("work_v500"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--teacher-cache-dir", type=Path, default=None)
    ap.add_argument("--teacher-npz-dir", type=str, default="", help="Comma-separated dirs/zips with approved 8-Teacher NPZ bridge caches (cb6 hard-vetoed)")
    ap.add_argument("--lardo-plan", type=str, default=DEFAULT_LARDO_PLAN_V500, help=f"SSOT LARDO codec plan name (default {DEFAULT_LARDO_PLAN_V500})")
    ap.add_argument("--cacbench-id-holdout", type=str, default="", help="Comma-separated ID-only CACBench v1/v2 pack_cert JSON paths (0 text reads)")
    ap.add_argument("--skip-feature-cache", action="store_true", help="Disable in-RAM CSR text pre-tokenization cache")
    ap.add_argument("--skip-specialists", action="store_true", help="Skip post-m1a full-scan mining & 3 same-basin specialists")
    ap.add_argument("--resume-m1-master", action="store_true", help="Resume m1-text directly from existing work_dir/m1_fp16_master.pt into m1d guarded QAT + ZCA")
    ap.add_argument("--specialist-steps", type=int, default=1000, help="Steps per m1b/m1c same-basin specialist (default 1000)")
    ap.add_argument("--reset-tok-side-8-19", action="store_true", help="Explicitly zero tok_side_fc1[:, 8:20] on warm-start into m1-text")
    ap.add_argument("--reset-omni-lora", action="store_true", help="Re-initialize existing Omni-LoRA adapters cleanly at m3a-omni start")
    ap.add_argument("--zca-ref-ckpt", type=Path, default=None, help="Immutable tpv3 reference ckpt/ZIP pinning e_old_zca_basis across multi-wave runs")
    ap.add_argument("--m3a-ref-ckpt", type=Path, default=None, help="Reference tpv3 ckpt/ZIP measuring dynamic cal_fit_v5 composite floor for m3a-omni")
    ap.add_argument("--text-only-oof", action="store_true", help="Phase-A fast text-only m3b-sys2 OOF pass (TF32=0 full-MGVZ RT, 0 video shards required)")
    ap.add_argument("--ocr-adapter-only", action="store_true", help="Safe folded-QARepVGG m2b-vision OCR-adapter-only warmup (freezes stem/s1..s4)")
    ap.add_argument("--m3a-floor-sel", type=float, default=0.0, help="Optional cal_fit_v5 composite floor triggering auto-extend up to --m3a-max-steps")
    ap.add_argument("--m3a-max-steps", type=int, default=2200, help="Maximum m3a-omni steps if auto-extension triggers (default 2200)")
    ap.add_argument("--calib-oof-npz", type=Path, default=None, help="Real cal_fit OOF NPZ (required for non-smoke m4b-calib-meta)")
    ap.add_argument("--text-train-jsonl", type=Path, default=None, help="Real v320 text training JSONL/JSONL.GZ")
    ap.add_argument("--text-cal-jsonl", type=Path, default=None, help="Real v320 text cal JSONL/JSONL.GZ (loaded with cal_role='fit')")
    ap.add_argument("--text-cf-jsonl", type=Path, default=None, help="Optional counterfactual text JSONL/JSONL.GZ")
    ap.add_argument("--text-meta-jsonl", type=Path, default=None, help="Optional text Meta sidecar JSONL/JSONL.GZ")
    ap.add_argument("--vocab-path", type=Path, default=None, help="Real bili_zero_unk_wp_v500_12k.json")
    ap.add_argument("--charlm-path", type=Path, default=None, help="Real charlm_v500.bin")
    ap.add_argument("--video-meta-backfill", type=Path, default=None, help="Real v500_all_video_metadata_backfill.jsonl.gz")
    ap.add_argument("--mmbert-dir", type=Path, default=None, help="Offline jhu-clsp/mmBERT-small directory")
    ap.add_argument("--radio-v4-dir", type=Path, default=None, help="Offline C-RADIOv4 weights directory")
    ap.add_argument("--siglip2-dir", type=Path, default=None, help="Offline SigLIP2 weights directory")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--warm-start", action="store_true", help="Explicitly enable warm-start polish (e.g. m2a 50-st aut_proj warmup + L2-SP)")
    ap.add_argument("--fresh-text-basin", action="store_true", help="Plan-B.4 fresh text basin (mmBERT-SVD + SubLN=0.35 + L2-SP=0.0, decoupled from Track-B rollback)")
    ap.add_argument("--engram-drop", type=float, default=0.20, help="Training-only per-token Engram dropout probability (0.20 main -> 0.05 cooldown/specialists)")
    ap.add_argument("--freeze-promo-g4", action="store_true", help="Bit-lock G4_Promo (b1_text.pr_*) during m1-text warm-polish (F6_u32_xor === 0, skips S3_PromoE1)")
    ap.add_argument("--dual-kd-ckpt", type=Path, default=None, help="Optional frozen second-basin checkpoint (e.g. Plan-B.6) for Born-Again Dual-Basin Self-Distillation")
    ap.add_argument("--dual-init-legacy-b4", action="store_true", help="Adapt dual_b4_model inputs with legacy Order-1 ch0 schema (only for Plan-B.4 init; default False = native v6_o4_clean B8)")
    ap.add_argument("--min-save-step", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--qat-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto from hw['micro_bs']")
    ap.add_argument("--omni-bs", type=int, default=0, help="0 = auto max(1, batch_size // 4)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=20260500)
    ap.add_argument("--allow-fp8-plateau", action="store_true")
    ap.add_argument("--m1a-ckpt-every", type=int, default=1000, help="Atomically save resumable m1a checkpoint every N steps (0=off)")
    ap.add_argument("--m1a-chunk-steps", type=int, default=0, help="Optional max m1a steps per invocation; saves m1a_resume_ckpt.pt and exits code 42 for fresh Colab token renewal")
    ap.add_argument("--drive-sync-dir", type=Path, default=None, help="Optional Drive directory to atomically mirror mid-stage checkpoints immediately upon save")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock-teachers", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(prefix="v500_train_smoke_") as td:
            args.stage = "all"
            args.work_dir = Path(td) / "work"
            args.out_dir = Path(td) / "bundle"
            args.mock_teachers = True
            rec = run_pipeline(args)
        assert rec["stages"]["m1-text"]["qat"]["post_qat_fit_sel"] is not None
        assert rec["stages"]["m4a-lardo-qat"]["qat"]["post_qat_fit_sel"] is not None
        assert rec["stages"]["m3b-sys2"]["frozen_hashes_intact"] is True
        assert rec["stages"]["m4b-calib-meta"]["export"]["allowlist_count"] == 18
        assert rec["stages"]["m4b-calib-meta"]["export"]["rehydrate_verified"] is True
        assert rec["stages"]["m4b-calib-meta"]["ivap_bytes"] == 3072
        assert rec["elapsed_s"] < 30.0, f"Smoke test too slow: {rec['elapsed_s']}s"
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0
    rec = run_pipeline(args)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
