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
    _load_v500_charlm,
    _load_v500_tokenizer,
    _load_video_meta_backfill_v500,
    canonicalize_bvid,
    canonicalize_text_v500,
    collate_omni_v500,
    collate_text_v500,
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
    plan_name: str = "opt2_b6m_9m",
) -> Dict[str, str]:
    plans = build_v500_opt2_lardo_plans(model)
    plan_cfg = plans.get(plan_name, plans.get("opt2_v500", {}))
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
    """Enforce `engram.emb_*.data[0] === +0.0f` and zero `grad[0]` pre-clip."""
    n_touched = 0
    for name, p in model.named_parameters():
        low = name.lower()
        if "engram" in low and "emb" in low and p.ndim == 2:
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
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Build AdamW mirroring `collect_v500_dw_param_ids(exclude_canon=True)` (`wd=0` on DW/norms/gates)."""
    dw_ids = collect_v500_dw_param_ids(model, exclude_canon=True)
    mult_rules = list(lr_multipliers or ())
    grouped: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    n_decay = 0
    n_nodecay = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_dec = is_v500_decay_matrix_weight(name, p, dw_ids)
        wd = float(weight_decay) if is_dec else 0.0
        lr_m = 1.0
        for pref, mult in mult_rules:
            if name.startswith(pref):
                lr_m = float(mult)
                break
        key = (round(peak_lr * lr_m, 12), wd)
        grouped.setdefault(key, []).append(p)
        if is_dec:
            n_decay += p.numel()
        else:
            n_nodecay += p.numel()
    param_groups = [
        {"params": ps, "lr": lr_val, "base_lr": lr_val, "weight_decay": wd_val}
        for (lr_val, wd_val), ps in grouped.items()
    ]
    if not param_groups:
        raise ValueError("Optimizer received zero trainable parameters")
    use_fused = bool(torch.cuda.is_available() and any(p.is_cuda for g in param_groups for p in g["params"]))
    try:
        opt = torch.optim.AdamW(param_groups, lr=peak_lr, betas=betas, eps=eps, fused=use_fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(param_groups, lr=peak_lr, betas=betas, eps=eps)
    return opt, {"n_decay_params": n_decay, "n_nodecay_params": n_nodecay, "n_dw_no_decay": len(dw_ids), "n_groups": len(param_groups)}


def _set_optimizer_lr_ratio(opt: torch.optim.Optimizer, ratio: float) -> None:
    r = max(0.0, float(ratio))
    for g in opt.param_groups:
        base = float(g.get("base_lr", g["lr"]))
        g["lr"] = base * r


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
# 5. Losses (`L1` `hu_nonq3`-only TopPush pAUC, Soft-CTC RB-KL, Omni Loss)
# ---------------------------------------------------------------------------

def _hu_nonq3_toppush_pauc(
    z_ai: torch.Tensor,
    y_ai: torch.Tensor,
    is_q3: torch.Tensor,
    *,
    bank: Optional[torch.Tensor] = None,
    margin: float = 1.2,
    top_q: float = 0.05,
) -> torch.Tensor:
    """Zero-sync branchless L1-compliant TopPush pAUC strictly on `hu_nonq3` clean human rows."""
    z_f = z_ai.float().clamp(-10.0, 10.0).reshape(-1)
    pos_m = (y_ai.reshape(-1) >= 0.5)
    neg_m = (y_ai.reshape(-1) < 0.5) & (is_q3.reshape(-1) < 0.5)
    neg_fill = z_f.new_full((), -1e4)
    z_neg = torch.where(neg_m, z_f, neg_fill)
    if bank is not None and bank.numel() > 0:
        z_neg = torch.cat([z_neg, bank.detach().float().reshape(-1).clamp(-1e4, 10.0)], dim=0)
    n_tot = int(z_neg.numel())
    if n_tot == 0:
        return z_ai.new_tensor(0.0)
    k = max(1, min(n_tot, max(4, int(round(n_tot * top_q)))))
    z_top = torch.topk(z_neg, k=k).values
    top_valid = (z_top > -500.0).float()
    pair_w = pos_m.float()[:, None] * top_valid[None, :]
    diff = z_f[:, None] - z_top[None, :]
    return (F.softplus(margin - diff) * pair_w).sum() / pair_w.sum().clamp_min(1.0)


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


def _compute_cf_pair_loss_v500(
    model: MeguvizOmniV500Model,
    cb: Mapping[str, Any],
    device: torch.device,
    *,
    margin_ai: float = 1.5,
    margin_pr: float = 1.2,
) -> torch.Tensor:
    """Axis-routed pairwise counterfactual margin loss (`m_ai=1.5`, `m_pr=1.2`, supports `both`) with fallback."""
    hu_key = "human_token_ids" if "human_token_ids" in cb else ("hu_token_ids" if "hu_token_ids" in cb else None)
    if "ai_token_ids" in cb and hu_key is not None:
        hu_pref = "human_" if hu_key.startswith("human_") else "hu_"
        out_ai = model.forward_text(
            cb["ai_token_ids"].to(device, dtype=torch.int32),
            cb["ai_attn_mask"].to(device, dtype=torch.float32),
            cb["ai_eg_ids"].to(device, dtype=torch.int32),
            cb["ai_tok_side20"].to(device, dtype=torch.float32),
        )
        out_hu = model.forward_text(
            cb[f"{hu_pref}token_ids"].to(device, dtype=torch.int32),
            cb[f"{hu_pref}attn_mask"].to(device, dtype=torch.float32),
            cb[f"{hu_pref}eg_ids"].to(device, dtype=torch.int32),
            cb[f"{hu_pref}tok_side20"].to(device, dtype=torch.float32),
        )
        B = int(out_ai["z_ai"].shape[0])
        pw = cb.get("pair_weight", torch.ones((B,), dtype=torch.float32)).to(device, dtype=torch.float32).clamp(0.1, 10.0)
        if "target_axis_id" in cb and isinstance(cb["target_axis_id"], torch.Tensor):
            ax_id = cb["target_axis_id"].to(device, dtype=torch.long).reshape(-1)
        else:
            axis_raw = cb.get("target_axis", cb.get("is_promo_axis"))
            if isinstance(axis_raw, torch.Tensor):
                ax_id = axis_raw.to(device, dtype=torch.long).reshape(-1)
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
        l_ai_p = F.softplus(float(margin_ai) - (out_ai["z_ai"].float() - out_hu["z_ai"].float()))
        l_pr_p = F.softplus(float(margin_pr) - (out_ai["z_pr"].float() - out_hu["z_pr"].float()))
        loss_vec = torch.where(
            ax_id == 2,
            0.5 * (l_ai_p + l_pr_p),
            torch.where(ax_id == 1, l_pr_p, l_ai_p),
        )
        return (loss_vec * pw).sum() / pw.sum().clamp_min(1.0)
    # Legacy single-sided CF fallback
    cf_out = model.forward_text(
        cb["token_ids"].to(device, dtype=torch.int32),
        cb["attn_mask"].to(device, dtype=torch.float32),
        cb["eg_ids"].to(device, dtype=torch.int32),
        cb["tok_side20"].to(device, dtype=torch.float32),
    )
    cf_y = (cb["y_ai"].to(device) > 0).float()
    cf_sgn = torch.where(cf_y > 0.5, torch.ones_like(cf_y), -torch.ones_like(cf_y))
    return F.softplus(0.5 - cf_sgn * cf_out["z_ai"].float()).mean()


def _compute_text_loss_v500(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pauc_bank: Optional[torch.Tensor] = None,
    pauc_w: float = 0.15,
    e1_out: Optional[Mapping[str, torch.Tensor]] = None,
    e1_w: float = 0.25,
    st_temp: float = 1.25,
    collect_metrics: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = out["logit_ai_3"].device
    y_ai_raw = batch["y_ai"].to(dev, non_blocking=True)
    has_ai = batch.get("has_ai", (y_ai_raw >= 0).float()).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
    y_ai = y_ai_raw.long().clamp(0, 2)
    y_ai_cls = batch["y_ai_cls"].to(dev, dtype=torch.long, non_blocking=True).clamp(0, 2) if "y_ai_cls" in batch else y_ai
    y_pr_raw = batch["y_pr"].to(dev, non_blocking=True)
    y_pr = y_pr_raw.long().clamp(0, 2)
    y_promo_int = batch["y_promo"].to(dev, dtype=torch.long, non_blocking=True).clamp(0, 2) if "y_promo" in batch else y_pr
    is_q3 = batch.get("is_q3", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True)
    is_hu = batch.get("is_hu_clean", ((y_ai_raw == 0).float())).to(dev, dtype=torch.float32, non_blocking=True)
    sw = batch.get("sample_weight", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True).clamp(0.1, 10.0)
    has_pr = batch.get("has_pr", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True)
    has_st = batch.get("has_st", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True)
    is_soft_t2 = batch.get("is_soft_t2", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32, non_blocking=True)

    la_f = out["logit_ai_3"].float()
    lp_f = out["logit_pr_3"].float()
    log_pa = F.log_softmax(la_f, dim=-1)
    log_pp = F.log_softmax(lp_f, dim=-1)
    pa = log_pa.exp()

    # Soft AI label preserving true hard class-2 AI rows (`y_ai_cls == 2` never erased!)
    l_ai_hard = F.cross_entropy(la_f, y_ai_cls, label_smoothing=0.01, reduction="none")
    if "y_ai_soft" in batch and batch["y_ai_soft"].ndim == 1 and batch["y_ai_soft"].shape[0] == y_ai.shape[0]:
        s_ai = batch["y_ai_soft"].to(dev, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
        p_t2 = is_soft_t2 * 0.5
        p_tgt_ai = torch.stack([(1.0 - s_ai).clamp_min(0.0), (s_ai * (1.0 - p_t2)).clamp_min(0.0), (s_ai * p_t2).clamp_min(0.0)], dim=-1)
        p_tgt_ai = p_tgt_ai / p_tgt_ai.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        l_ai_soft = -(p_tgt_ai * log_pa).sum(dim=-1)
        keep_hard_cls2 = (y_ai_cls == 2) & (is_soft_t2 < 0.5)
        l_ai_vec = torch.where(keep_hard_cls2, l_ai_hard, l_ai_soft)
    else:
        l_ai_vec = l_ai_hard
    w_ai = sw * has_ai
    l_ai = (l_ai_vec * w_ai).sum() / w_ai.sum().clamp_min(1.0)

    # Row-wise mixed-batch Promo loss masked by `has_pr` (preserves hard class-2 & fractional soft rows simultaneously!)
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
    w_pr = sw * has_pr.clamp(0.0, 1.0)
    l_pr = (l_pr_vec * w_pr).sum() / w_pr.sum().clamp_min(1.0)

    # 5-family super-teacher distillation (`sigmoid(raw/T)` / `softmax(raw/T)`): branchless zero-sync
    l_st = l_ai.new_tensor(0.0)
    if "t_ai_s012" in batch:
        ta_raw = batch["t_ai_s012"].to(dev, dtype=torch.float32, non_blocking=True)
        has_3c_ai = batch["has_st_3class"].to(dev, dtype=torch.float32, non_blocking=True) if "has_st_3class" in batch else None
        p_ta = _st_raw_to_probs3(ta_raw, temp=st_temp, has_3c=has_3c_ai)
        poe_logit = 0.7 * torch.log(p_ta.clamp_min(1e-6)) + 0.3 * torch.tanh(la_f * 0.25) * 4.0
        p_poe = F.softmax(poe_logit, dim=-1)
        fkl_ai = _fp32_xlogy_kl(p_ta, log_pa)
        jsd_ai = _fp32_jsd_3c(pa, p_poe)
        st_vec = (0.65 * fkl_ai + 0.35 * jsd_ai) * has_ai
        if "t_pr_s012" in batch:
            tp_raw = batch["t_pr_s012"].to(dev, dtype=torch.float32, non_blocking=True)
            has_3c_pr = batch["has_st_pr_3class"].to(dev, dtype=torch.float32, non_blocking=True) if "has_st_pr_3class" in batch else has_3c_ai
            p_tp = _st_raw_to_probs3(tp_raw, temp=st_temp, has_3c=has_3c_pr)
            st_vec = st_vec + 0.5 * _fp32_xlogy_kl(p_tp, log_pp) * has_pr.clamp(0.0, 1.0)
        w_st = has_st.clamp(0.0, 1.0) * sw
        l_st = (st_vec * w_st).sum() / w_st.sum().clamp_min(1.0)

    y_bin = ((y_ai > 0) | (y_ai_cls > 0)).float()
    inelig_neg = (((y_bin < 0.5) & ((is_q3 > 0.5) | (is_hu < 0.5) | (has_ai < 0.5))) | (has_ai < 0.5)).float()
    l_pauc = _hu_nonq3_toppush_pauc(out["z_ai"], y_bin * has_ai, inelig_neg, bank=pauc_bank) if pauc_w > 0.0 else l_ai.new_tensor(0.0)
    l_e1 = l_ai.new_tensor(0.0)
    if e1_out is not None and e1_w > 0.0:
        pb = F.softmax(e1_out["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
        l_e1 = _fp32_jsd_3c(pa, pb).mean()
        if "logit_pr_3" in e1_out:
            pp_a = log_pp.exp().clamp_min(1e-7)
            pb_pr = F.softmax(e1_out["logit_pr_3"].float(), dim=-1).clamp_min(1e-7)
            l_e1 = l_e1 + 0.5 * _fp32_jsd_3c(pp_a, pb_pr).mean()
    loss = l_ai + 1.15 * l_pr + 0.45 * l_st + pauc_w * l_pauc + e1_w * l_e1
    if not collect_metrics:
        return loss, {}
    return loss, {
        "loss": float(loss.detach().item()),
        "l_ai": float(l_ai.detach().item()),
        "l_pr": float(l_pr.detach().item()),
        "l_st": float(l_st.detach().item()),
        "l_pauc": float(l_pauc.detach().item()),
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use worker-precomputed real E1 tensors when present, else re-tokenize `_apply_e1_text_aug_v500`."""
    if "e1_token_ids" in batch and isinstance(batch["e1_token_ids"], torch.Tensor):
        return (
            batch["e1_token_ids"].to(device, dtype=torch.int32, non_blocking=True),
            batch["e1_attn_mask"].to(device, dtype=torch.float32, non_blocking=True),
            batch["e1_eg_ids"].to(device, dtype=torch.int32, non_blocking=True),
            batch["e1_tok_side20"].to(device, dtype=torch.float32, non_blocking=True),
        )
    raw_texts = batch.get("raw_text")
    if tok is None or not isinstance(raw_texts, (list, tuple)) or not raw_texts:
        return (
            batch["token_ids"].to(device, dtype=torch.int32),
            batch["attn_mask"].to(device, dtype=torch.float32),
            batch["eg_ids"].to(device, dtype=torch.int32),
            torch.clamp(batch["tok_side20"].to(device, dtype=torch.float32) + 0.01, -5.0, 5.0),
        )
    ids_l, msk_l, s20_l, eg_l = [], [], [], []
    for txt in raw_texts:
        aug_txt = _apply_e1_text_aug_v500(str(txt), rng)
        tid, msk, s20, _ = _encode_head_tail_side20_v500(aug_txt, max_len, tok, charlm)
        eg = compute_engram_ids_v500(tid, vocab_mod=engram_prime_mod, n_heads=4)
        ids_l.append(tid)
        msk_l.append(msk)
        s20_l.append(s20)
        eg_l.append(eg)
    return (
        torch.stack(ids_l, dim=0).to(device, dtype=torch.int32),
        torch.stack(msk_l, dim=0).to(device, dtype=torch.float32),
        torch.stack(eg_l, dim=0).to(device, dtype=torch.int32),
        torch.stack(s20_l, dim=0).to(device, dtype=torch.float32),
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
) -> torch.Tensor:
    """VarLen WWM-MLM loss using standalone local `mlm_proj` (zero `model.state_dict()` pollution)."""
    t_ids = batch["token_ids"].to(device, dtype=torch.int32)
    t_msk = batch["attn_mask"].to(device, dtype=torch.float32)
    eg = batch["eg_ids"].to(device, dtype=torch.int32)
    ts20 = batch["tok_side20"].to(device, dtype=torch.float32)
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
    out = model.forward_text(masked_ids, t_msk, eg, ts20, return_features=True)
    h_sel = out["h_last"][m_pos].float()
    if h_sel.shape[0] == 0:
        return out["logit_ai_3"].sum() * 0.0
    proj_e = mlm_proj(h_sel).float()
    emb_w = model.b1_text.word_emb_a.weight.float()
    logits = F.linear(proj_e, emb_w)
    targets = t_ids[m_pos].long().clamp(0, int(emb_w.shape[0]) - 1)
    return F.cross_entropy(logits, targets)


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


def fit_q3_dedup_evt_threshold(
    z_q3: Sequence[Any],
    texts_q3: Sequence[Any],
    *,
    max_q3_fpr: float = 0.008,
    confidence: float = 0.95,
    bonferroni_m: int = 1,
    z_prellm: Optional[Sequence[float]] = None,
    z_ood_clean_hu: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """L25/L27 URL/BV-stripped template-deduped Clopper-Pearson EVT + Joint 3-Veto-Gate safety floor."""
    # Support both (z_q3, texts_q3) and (texts_q3, z_q3) call orders seamlessly
    if len(z_q3) > 0 and isinstance(z_q3[0], str) and (len(texts_q3) == 0 or not isinstance(texts_q3[0], str)):
        z_q3, texts_q3 = texts_q3, z_q3
    best_by_tpl: Dict[str, float] = {}
    for z, txt in zip(z_q3, texts_q3):
        zf = float(z)
        if not math.isfinite(zf):
            continue
        key = _dedup_q3_template_key(str(txt))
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
            "z_thr_prellm_015pct": None,
            "z_thr_ood_clean_hu_004pct": None,
            "active_floor": "empty",
            "n_raw": len(z_q3),
            "n_dedup": 0,
            "k_exceed": 0,
            "k_cp": -1,
            "k_cp_95": -1,
            "feasible": False,
            "alpha_eff": round(alpha_eff, 6),
            "bonferroni_m": m_eff,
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
        z_thr_q3 = float(vals[0]) + 1e-3
    else:
        gap = max(0.0, float(vals[k_eff - 1]) - float(vals[k_eff]))
        z_thr_q3 = float(vals[k_eff]) + min(1e-2, 0.5 * gap)

    z_thr_prellm: Optional[float] = None
    if z_prellm is not None:
        zp_a = np.asarray(z_prellm, dtype=np.float64)
        zp_a = zp_a[np.isfinite(zp_a)]
        if zp_a.size >= 20:
            z_thr_prellm = float(np.quantile(zp_a, 1.0 - 0.0015))
    z_thr_ood: Optional[float] = None
    if z_ood_clean_hu is not None:
        zo_a = np.asarray(z_ood_clean_hu, dtype=np.float64)
        zo_a = zo_a[np.isfinite(zo_a)]
        if zo_a.size >= 50:
            z_thr_ood = float(np.quantile(zo_a, 1.0 - 0.0004))

    z_thr = z_thr_q3
    active_floor = "q3_cp95"
    if z_thr_prellm is not None and z_thr_prellm > z_thr:
        z_thr = z_thr_prellm
        active_floor = "prellm_015pct"
    if z_thr_ood is not None and z_thr_ood > z_thr:
        z_thr = z_thr_ood
        active_floor = "ood_clean_hu_004pct"

    k_above = sum(1 for v in vals if v > z_thr)
    emp_fpr = float(k_above) / float(n)
    p_lap = float(k_above + 0.5) / float(n + 1.0)
    pred_0fp_81 = float((1.0 - emp_fpr) ** 81)
    pred_0fp_81_lap = float((1.0 - p_lap) ** 81)
    return {
        "z_thr": round(float(z_thr), 5),
        "z_thr_q3_cp95": round(float(z_thr_q3), 5),
        "z_thr_prellm_015pct": round(float(z_thr_prellm), 5) if z_thr_prellm is not None else None,
        "z_thr_ood_clean_hu_004pct": round(float(z_thr_ood), 5) if z_thr_ood is not None else None,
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
        "emp_q3_fpr": round(emp_fpr, 6),
        "pred_zero_fp_prob_81": round(pred_0fp_81, 6),
        "pred_zero_fp_prob_81_laplace": round(pred_0fp_81_lap, 6),
    }


def _eval_plateau_3zone(z: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
    z0 = float(params["z_thr"])
    s_lo = float(params["s_lo"])
    s_mid = float(params["s_mid"])
    s_hi = float(params["s_hi"])
    w_mid = float(params["w_mid"])
    d = z - z0
    s = np.where(d < -w_mid, s_lo * (d + w_mid) - s_mid * w_mid, np.where(d > w_mid, s_hi * (d - w_mid) + s_mid * w_mid, s_mid * d))
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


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
) -> Dict[str, Any]:
    """L5/L9 decision-aligned Plateau 3-Zone calibrator anchored at `z0 = z_thr + z_bin_offset`."""
    del max_slope_ratio  # Unlocked L5 grid: allow flat plateau s_mid down to 0.015 without ratio clamp
    zf = np.asarray(z_fit, dtype=np.float64) + float(z_bin_offset)
    yf = np.asarray(y_fit, dtype=np.float64)
    z0 = float(z_thr) + float(z_bin_offset)
    n = int(zf.size)
    fold_ids, k_folds = _make_group_folds_np(n, group_ids, k_max=5)
    fold_slices = [(zf[fold_ids == fi], yf[fold_ids == fi]) for fi in range(k_folds)] if k_folds > 1 else [(zf, yf)]

    best_cfg: Optional[Dict[str, float]] = None
    best_nll = float("inf")
    probe_neg = np.array([-7.0, -3.0], dtype=np.float64)
    for w_mid in (0.15, 0.25, 0.50, 0.85, 1.25):
        for s_lo in (0.6, 0.9, 1.2, 1.6, 2.2, 3.0, 4.0, 5.5):
            for s_mid in (0.015, 0.03, 0.05, 0.12, 0.25, 0.50):
                # Fast L9 pre-check on negative tail (independent of s_hi when z0 > -3 + w_mid)
                cand_lo = {"z_thr": z0, "s_lo": s_lo, "s_mid": s_mid, "s_hi": 1.6, "w_mid": w_mid}
                p_neg = _eval_plateau_3zone(probe_neg, cand_lo)
                if float(p_neg[0]) >= max_p_neg7 or float(p_neg[1]) >= max_p_neg3:
                    continue
                for s_hi in (1.0, 1.6, 2.4, 3.5, 5.0):
                    cand = {"z_thr": z0, "s_lo": s_lo, "s_mid": s_mid, "s_hi": s_hi, "w_mid": w_mid}
                    fnlls = []
                    for z_va, y_va in fold_slices:
                        if z_va.size == 0:
                            continue
                        pv = np.clip(_eval_plateau_3zone(z_va, cand), 1e-6, 1.0 - 1e-6)
                        fnlls.append(float(-np.mean(y_va * np.log(pv) + (1.0 - y_va) * np.log(1.0 - pv))))
                    nll = float(np.mean(fnlls)) if fnlls else float("inf")
                    if nll < best_nll:
                        best_nll = nll
                        best_cfg = cand
    if best_cfg is None:
        target_logit = math.log(max_p_neg3 / max(1e-6, 1.0 - max_p_neg3)) - 0.15
        w_m = 0.25
        dist_lo = max(0.25, (z0 - w_m) - (-3.0))
        s_lo_req = max(1.6, (-target_logit) / dist_lo)
        best_cfg = {"z_thr": z0, "s_lo": float(s_lo_req), "s_mid": 0.03, "s_hi": 1.6, "w_mid": w_m}
    p_chk = _eval_plateau_3zone(np.array([-7.0, -3.0, z0], dtype=np.float64), best_cfg)
    assert float(p_chk[0]) < max_p_neg7, f"L5/L9 violated: p(-7)={p_chk[0]}"
    assert float(p_chk[1]) < max_p_neg3, f"L5/L9 violated: p(-3)={p_chk[1]}"
    return {
        "params": best_cfg,
        "z_bin_offset": round(float(z_bin_offset), 6),
        "cv_folds": int(k_folds),
        "nll": round(best_nll if math.isfinite(best_nll) else 0.0, 6),
        "p_neg7": round(float(p_chk[0]), 6),
        "p_neg3": round(float(p_chk[1]), 6),
        "p_zthr": round(float(p_chk[2]), 6),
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


def _fit_meta_empirical_buffers_inside_fold(
    head: nn.Module,
    zf_tr: torch.Tensor,
    xf_tr: torch.Tensor,
    mf_tr: torch.Tensor,
    yf_tr: torch.Tensor,
) -> None:
    """Populate `mu_hu`, empirical quantile `knots`/`inv_w`, and optional top-K `active_col_mask` inside fold."""
    top_cols = _select_meta_top_cols_inside_fold(head, zf_tr, xf_tr, mf_tr, yf_tr)
    neg_mask = yf_tr < 0.5
    x_neg = xf_tr[neg_mask] if int(neg_mask.sum().item()) >= 4 else xf_tr
    m_neg = mf_tr[neg_mask] if int(neg_mask.sum().item()) >= 4 else mf_tr
    fit_fn = getattr(head, "fit_empirical_stats", None)
    if callable(fit_fn):
        try:
            fit_fn(x_neg, top_k_cols=top_cols, group_mask=m_neg)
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
        mu_v = np.zeros(in_d, dtype=np.float32)
        kn_v = np.zeros((in_d, n_k), dtype=np.float32)
        iw_v = np.ones((in_d, n_k), dtype=np.float32)
        for j in range(in_d):
            obs = feat_m[:, j]
            neg_o = obs & y_neg_np
            col_mu = x_np[neg_o, j] if int(neg_o.sum()) >= 4 else (x_np[obs, j] if int(obs.sum()) > 0 else np.zeros(1))
            mu_v[j] = float(np.median(col_mu))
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
    n_folds: int = 5,
    min_gain: float = 1e-4,
    slope_l2_grid: Optional[Sequence[float]] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Single-head UP/video-disjoint PWL-GAM fit (inside-CV buffers/top-8, L-BFGS + cosine fallback, 4-corner min_dz>=1.0)."""
    dev = next(head.parameters()).device
    zf = torch.as_tensor(z_fit, dtype=torch.float32, device=dev).reshape(-1)
    xf = torch.as_tensor(x_fit, dtype=torch.float32, device=dev)
    mf = torch.as_tensor(m_fit, dtype=torch.float32, device=dev)
    yf = torch.as_tensor(y_fit, dtype=torch.float32, device=dev).reshape(-1)
    n = int(zf.numel())

    head.set_identity_fallback()  # type: ignore[operator]
    with torch.no_grad():
        drift_init = float((head(zf, xf, mf) - zf).abs().max().item()) if n > 0 else 0.0
    base_loss = float(F.binary_cross_entropy_with_logits(zf, yf).item()) if n > 0 else 0.0
    base_auroc = _roc_auc_np(yf.detach().cpu().numpy(), zf.detach().cpu().numpy()) if n > 0 else 0.5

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
        for pn, pp in head.named_parameters():
            if "slope" in pn.lower() or "w_pos" in pn.lower() or "w_neg" in pn.lower():
                pen = pen + (F.softplus(pp.float()) ** 2).sum()
        return pen

    def _optimize_on_split(
        z_s: torch.Tensor,
        x_s: torch.Tensor,
        m_s: torch.Tensor,
        y_s: torch.Tensor,
        l2_lam: float,
        *,
        warm_start: bool = False,
    ) -> None:
        # Init w_slope_raw=-4.0 (softplus=0.018, grad sigmoid=0.018 avoids -8.0 flat-saddle lock!)
        with torch.no_grad():
            if hasattr(head, "w_slope_raw"):
                if warm_start:
                    head.w_slope_raw.clamp_(min=-4.5, max=2.0)  # type: ignore[union-attr]
                else:
                    head.w_slope_raw.fill_(-4.0)  # type: ignore[union-attr]
        base_tr = float(F.binary_cross_entropy_with_logits(z_s, y_s).item())
        with torch.no_grad():
            init_pred = head(z_s, x_s, m_s)
            init_obj = float((F.binary_cross_entropy_with_logits(init_pred, y_s) + float(l2_lam) * _slope_l2()).item())
        params = [p for p in head.parameters() if p.requires_grad]
        ok_lbfgs = False
        if params:
            opt_lb = torch.optim.LBFGS(
                params, lr=1.0, max_iter=lbfgs_iters,
                tolerance_grad=1e-5, tolerance_change=1e-8, line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                opt_lb.zero_grad(set_to_none=True)
                pred = head(z_s, x_s, m_s)
                loss = F.binary_cross_entropy_with_logits(pred, y_s) + float(l2_lam) * _slope_l2()
                loss.backward()
                return loss

            with torch.enable_grad():
                try:
                    opt_lb.step(_closure)
                    with torch.no_grad():
                        post_p = head(z_s, x_s, m_s)
                        post_tr = float(F.binary_cross_entropy_with_logits(post_p, y_s).item())
                        post_obj = float(post_tr + float(l2_lam) * float(_slope_l2().item()))
                    params_fin = all(bool(torch.isfinite(p).all().item()) for p in params)
                    max_grad = max(
                        (float(p.grad.detach().abs().max().item()) for p in params if p.grad is not None),
                        default=0.0,
                    )
                    ok_lbfgs = (
                        params_fin
                        and math.isfinite(post_obj)
                        and (post_obj <= init_obj + 1e-6)
                        and ((post_tr < base_tr - 1e-5) or (max_grad < 2e-3))
                    )
                except Exception:
                    ok_lbfgs = False
        if not ok_lbfgs and params:
            with torch.no_grad():
                if hasattr(head, "w_slope_raw"):
                    head.w_slope_raw.fill_(-4.0)  # type: ignore[union-attr]
            opt_a = torch.optim.AdamW(params, lr=5e-2, weight_decay=0.0)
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
                    loss = F.binary_cross_entropy_with_logits(pred, y_s) + float(l2_lam) * _slope_l2()
                    loss.backward()
                    opt_a.step()

    # Descending regularization continuation path (strongest -> weakest l2) with per-fold warm-start
    l2_desc = sorted(l2_grid, reverse=True)
    oof_by_l2: List[torch.Tensor] = [zf.clone() for _ in l2_desc]
    for fi in range(k_folds):
        tr = torch.from_numpy(folds != fi).to(dev)
        va = torch.from_numpy(folds == fi).to(dev)
        if (not bool(tr.any())) or (not bool(va.any())):
            continue
        z_tr, x_tr, m_tr, y_tr = zf[tr], xf[tr], mf[tr], yf[tr]
        z_va, x_va, m_va = zf[va], xf[va], mf[va]
        _fit_meta_empirical_buffers_inside_fold(head, z_tr, x_tr, m_tr, y_tr)
        head.set_active(True)  # type: ignore[operator]
        for li, l2_lam in enumerate(l2_desc):
            _optimize_on_split(z_tr, x_tr, m_tr, y_tr, l2_lam, warm_start=(li > 0))
            with torch.no_grad():
                oof_by_l2[li][va] = head(z_va, x_va, m_va)

    best_l2: Optional[float] = None
    best_oof_loss = float("inf")
    best_oof_auroc = base_auroc
    y_np = yf.detach().cpu().numpy()
    for li, l2_lam in enumerate(l2_desc):
        oof_zf = oof_by_l2[li]
        cand_loss = float(F.binary_cross_entropy_with_logits(oof_zf, yf).item())
        cand_auroc = _roc_auc_np(y_np, oof_zf.detach().cpu().numpy())
        if math.isfinite(cand_loss) and cand_loss < best_oof_loss and cand_auroc >= base_auroc - 1e-4:
            best_oof_loss = cand_loss
            best_oof_auroc = cand_auroc
            best_l2 = l2_lam

    adopted = bool(best_l2 is not None and math.isfinite(best_oof_loss) and (best_oof_loss + min_gain < base_loss))
    if not adopted:
        head.set_identity_fallback()  # type: ignore[operator]
        with torch.no_grad():
            drift0 = float((head(zf, xf, mf) - zf).abs().max().item())
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift0,
            "base_loss": round(base_loss, 6),
            "meta_loss": round(best_oof_loss if math.isfinite(best_oof_loss) else base_loss, 6),
            "base_auroc": round(base_auroc, 6),
            "meta_auroc": round(best_oof_auroc, 6),
            "best_slope_l2": best_l2,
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
            "meta_loss": round(best_oof_loss, 6),
            "base_auroc": round(base_auroc, 6),
            "meta_auroc": round(best_oof_auroc, 6),
            "best_slope_l2": best_l2,
        }
    return {
        "adopted": True,
        "fallback_zero_used": False,
        "drift0": 0.0,
        "min_dz": round(min_dz, 6),
        "refit_100pct": True,
        "base_loss": round(base_loss, 6),
        "meta_loss": round(best_oof_loss, 6),
        "base_auroc": round(base_auroc, 6),
        "meta_auroc": round(best_oof_auroc, 6),
        "best_slope_l2": float(best_l2),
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
        video_ids=ai_video_ids, n_folds=n_folds, min_gain=min_gain, fast_mode=fast_mode,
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
) -> float:
    tp = fp = fn = 0
    sec_tp = sec_fp = sec_fn = 0
    o5_hits = steal_cnt = total_gt = 0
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
    return float(0.75 * ev_f1 + 0.15 * s_f1 + 0.10 * o5_rate - 0.05 * steal_rate)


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

        # Build compact candidate grid (<= 5 free params/mode; c_02 <= c_01 + c_12; min_dur_s = 5 fixed)
        thr_grid = (-1.6, -0.8, 0.0, 0.8) if fast_mode else (-2.4, -2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4)
        alpha_grid = (0.0, 0.35) if fast_mode else (0.0, 0.20, 0.35, 0.50)
        c02_grid = (2.5, 3.8) if fast_mode else (2.0, 2.5, 3.2, 4.0)
        c20_grid = (2.5, 4.0) if fast_mode else (2.0, 2.8, 4.0)
        fifth_grid = ((0.0, 0.20) if is_vod else (4, 6)) if fast_mode else ((0.0, 0.15, 0.35) if is_vod else (3, 4, 6))

        # Stage 1: coarse sweep over (thr, alpha_core) -> Stage 2: refine (c_02, c_20, beta_sys2/gap_merge_s) + fine thr
        def _eval_cv(cand: Mapping[str, Any]) -> Tuple[float, float]:
            scores = [_score_crf3_subset(fidx, p_arr, c_arr, valid_1hz, gt_segs_all, def_arr, s2_arr, cand) for fidx in fold_idxs if fidx.size > 0]
            mean_s = float(np.mean(scores)) if scores else 0.0
            se_s = float(np.std(scores, ddof=1) / math.sqrt(max(1, len(scores)))) if len(scores) >= 2 else 0.01
            return mean_s, se_s

        coarse_recs: List[Tuple[float, float, Dict[str, Any]]] = []
        for thr in thr_grid:
            for ac in alpha_grid:
                cand = {
                    "thr": thr, "alpha_core": ac, "c_01": 1.5, "c_12": 2.0, "c_02": 2.5, "c_20": 2.5,
                    "gap_merge_s": 4 if is_vod else 6, "min_dur_s": 5, "beta_sys2": 0.0, "beta_def": 0.0,
                }
                m_s, se_s = _eval_cv(cand)
                coarse_recs.append((m_s, se_s, cand))
        coarse_recs.sort(key=lambda r: (-r[0], -r[2]["thr"]))
        top_seeds = coarse_recs[:3]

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
            live_959_on_clean = _score_crf3_subset(c_idx, promo_live, core_live, valid_1hz, gt_segs_all, zeros_n, zeros_n, live_959)
            vod_959_on_clean = _score_crf3_subset(c_idx, promo_vod, core_vod, valid_1hz, gt_segs_all, cbm_def, z_sys2_delta, vod_959)
            d_thr_live = abs(float(live_959["thr"]) - float(live_682["thr"]))
            d_thr_vod = abs(float(vod_959["thr"]) - float(vod_682["thr"]))
            sw_live = bool(d_thr_live >= 0.15 and (lm_682 - live_959_on_clean) > lse_682)
            sw_vod = bool(d_thr_vod >= 0.15 and (vm_682 - vod_959_on_clean) > vse_682)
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
    """Evaluate `has_ai`/`has_pr`-masked text selection metrics on `cal_fit` (`ai_auroc`, `ai_ap`, `promo_auroc`, `q3_k1_f1`, `q3_k1_recall`)."""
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
            t_ids = b["token_ids"].to(device, dtype=torch.int32)
            t_msk = b["attn_mask"].to(device, dtype=torch.float32)
            eg = b["eg_ids"].to(device, dtype=torch.int32)
            ts20 = b["tok_side20"].to(device, dtype=torch.float32)
            y_raw = b["y_ai"].to(device)
            has_ai = b.get("has_ai", (y_raw >= 0).float()).to(device, dtype=torch.float32) > 0.5
            y_pr_raw = b.get("y_pr", b.get("y_promo", torch.zeros_like(y_raw))).to(device)
            has_pr = b.get("has_pr", (y_pr_raw >= 0).float()).to(device, dtype=torch.float32) > 0.5
            is_q3 = b.get("is_q3", torch.zeros_like(y_raw, dtype=torch.float32)).to(device, dtype=torch.float32)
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
            "r_at_1pct_fpr": 0.0, "q3_k1_recall": 0.0, "q3_k1_f1": 0.0,
            "acc": 0.0, "nll": 0.0, "n_has_ai": 0, "composite": 0.0,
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

    # Recall at 1% FPR on clean non-Q3 human negatives
    nonq3_neg = za[(ya <= 0.5) & (q3a <= 0.5)]
    if nonq3_neg.size >= 10 and n_pos > 0:
        thr_1pct = float(np.quantile(nonq3_neg, 0.99))
        r_at_1pct = float((za[ya > 0.5] > thr_1pct).mean())
    else:
        r_at_1pct = 0.0

    # Deduped Q3 k_cp=1 operating threshold recall & F1
    q3_neg_m = (ya <= 0.5) & (q3a > 0.5)
    q3_z = za[q3_neg_m].tolist()
    q3_t = [txt_l[i] for i in range(len(txt_l)) if bool(q3_neg_m[i])]
    if len(q3_z) >= 2 and n_pos > 0:
        best_by_tpl: Dict[str, float] = {}
        for zv, tv in zip(q3_z, q3_t):
            k = _dedup_q3_template_key(tv)
            if k not in best_by_tpl or zv > best_by_tpl[k]:
                best_by_tpl[k] = zv
        vals_q3 = sorted(best_by_tpl.values(), reverse=True)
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
    else:
        promo_auroc, promo_ap = 0.5, 0.0

    if n_pos > 0 and n_neg > 0 and total >= 16:
        composite = (
            0.35 * ai_ap
            + 0.25 * ai_auroc
            + 0.20 * q3_k1_f1
            + 0.15 * promo_auroc
            + 0.05 * r_at_1pct
            - 0.05 * min(nll, 5.0)
        )
    else:
        composite = acc - 0.15 * nll
    return {
        "ai_auroc": round(ai_auroc, 6),
        "ai_ap": round(ai_ap, 6),
        "promo_auroc": round(promo_auroc, 6),
        "promo_ap": round(promo_ap, 6),
        "r_at_1pct_fpr": round(r_at_1pct, 6),
        "q3_k1_recall": round(q3_k1_recall, 6),
        "q3_k1_f1": round(q3_k1_f1, 6),
        "q3_k1_thr": round(float(thr_k1), 5),
        "acc": round(acc, 6),
        "nll": round(nll, 6),
        "n_has_ai": int(total),
        "composite": round(float(composite), 6),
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
    plan_name: str = "opt2_b6m_9m",
    scope_blocks: Optional[Set[int]] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    qat_peak_lr: Optional[float] = None,
    l2sp_lambda: float = 1e-4,
    build_ref_teacher: bool = True,
) -> Dict[str, Any]:
    """Execute `L7` frozen-FP16 self-distill W8-QAT + `L13` true `pack->unpack` MGVZ PTQ vs QAT 0-downside ratchet."""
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
    ptq_mgvz_sel = float(eval_fn())
    del ptq_rt_sd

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
        w_q = max(1, n_q // 10)
        st_q = max(0, n_q // 3)
        dc_q = max(1, n_q - w_q - st_q)
        qat_sched = WsdLrScheduleV500(float(qat_peak_lr), float(qat_peak_lr) * 0.15, w_q, st_q, dc_q, decay_kind="cosine")

    set_v500_qat_mode(model, True, codec_map=filtered_map or None)
    model.train()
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
            print(f"[qat:{stage_name}] step {st}/{n_q} | loss={float(ql):.4f} | ptq_sel={ptq_mgvz_sel:.5f} | {sps:.2f} st/s | ETA={eta_m:.1f}m", flush=True)
    set_v500_qat_mode(model, False)
    if ref_model is not None:
        del ref_model
    del l2sp_anchors

    # 2. L13 True post-QAT MGVZ roundtrip evaluation vs PTQ roundtrip (0-downside ratchet!)
    model.eval()
    post_qat_ste_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    post_rt_sd, _post_sha, _ = _apply_true_mgvz_roundtrip_to_sd(model, post_qat_ste_sd_cpu, full_codec_map, scope_blocks=eff_blocks)
    model.load_state_dict({k: v.to(dev) for k, v in post_rt_sd.items()}, strict=True)
    _invalidate_model_caches(model)
    post_qat_mgvz_sel = float(eval_fn())
    qat_adopted = bool(math.isfinite(post_qat_mgvz_sel) and (post_qat_mgvz_sel > ptq_mgvz_sel))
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
        f"| post_qat_mgvz={post_qat_mgvz_sel:.5f} | qat_adopted={qat_adopted}",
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
        v_tr_ct_cb, _ = collect_fn([train_vids, cal_cert_vids, cacbench_vids], backfill_map=backfill_map)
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

    # Stage-gated lazy loading (PERF-4): skip 512K text/cf/meta parsing on pure video stages & m4b-calib-meta!
    needs_text_train = any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill") for s in st_list)
    needs_text_cf = any(s in ("all", "m1-text") for s in st_list)
    needs_text_cal = any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill", "m3a-omni", "m3b-sys2") for s in st_list)
    needs_text_meta = any(s in ("all", "m3b-sys2") for s in st_list)
    needs_text_vids_scan = any(s in ("all", "m3b-sys2") for s in st_list)
    needs_omni_train = any(s in ("all", "m2a-audio", "m2b-vision", "m3a-omni", "m4a-lardo-qat", "m3b-sys2") for s in st_list)
    needs_omni_cal = any(s in ("all", "m2a-audio", "m2b-vision", "m3a-omni", "m4a-lardo-qat", "m3b-sys2") for s in st_list)

    pin_mem = torch.cuda.is_available()
    pw_kw = {"persistent_workers": True, "prefetch_factor": 2} if nw > 0 else {}
    quarantine_stats: Dict[str, Any] = {}

    # Real text JSONL / JSONL.GZ splits (strictly `cal_role="fit"`, NEVER `"cert"`!)
    text_train_recs: List[Dict[str, Any]] = []
    text_cal_recs: List[Dict[str, Any]] = []
    text_train_vids_set: Set[str] = set()
    dl_t_tr: Optional[DataLoader] = None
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
        if callable(quar_fn) and text_train_recs and v_hold:
            text_train_recs, quarantine_stats["text_train"] = quar_fn(
                text_train_recs, v_hold, up_hold, backfill_map=backfill_map, return_stats=True,
            )
        if not text_train_recs:
            raise ValueError("No text training records found (provide --text-train-jsonl or text rows in --splits-json).")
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
        ds_t_tr = TextCommentDatasetV500(text_train_recs, **t_ds_kw)
        t_weight_fn = getattr(_fd, "build_text_sample_weights_v500", None)
        if callable(t_weight_fn) and len(text_train_recs) > 0:
            t_w = np.asarray(t_weight_fn(text_train_recs), dtype=np.float64)
            t_samp_gen = torch.Generator().manual_seed(int(args.seed) + 17)
            t_sampler = WeightedRandomSampler(torch.from_numpy(t_w), num_samples=len(text_train_recs), replacement=True, generator=t_samp_gen)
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

    t_cal_eval_loader: Optional[DataLoader] = None
    if needs_text_cal:
        if args.text_cal_jsonl and Path(args.text_cal_jsonl).is_file():
            text_cal_recs = load_v320_jsonl_gz(args.text_cal_jsonl, cal_role="fit")
        else:
            text_cal_recs = [r for r in cal_fit_vids if isinstance(r, dict) and r.get("text")]
        if callable(quar_fn) and text_cal_recs and v_tr_ct_cb:
            cal_q, q_st = quar_fn(text_cal_recs, v_tr_ct_cb, None, backfill_map=backfill_map, return_stats=True)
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

    # Optional pairwise counterfactual dataset (`v320_cf_pairs_21k_clean.jsonl.gz`), quarantined vs V_hold ∪ UP_hold
    t_cf_cyc: Optional[_CyclicLoaderV500] = None
    if needs_text_cf and args.text_cf_jsonl and Path(args.text_cf_jsonl).is_file():
        cf_recs = load_v320_jsonl_gz(args.text_cf_jsonl)
        if callable(quar_fn) and cf_recs and v_hold:
            cf_recs, quarantine_stats["text_cf"] = quar_fn(cf_recs, v_hold, up_hold, backfill_map=backfill_map, return_stats=True)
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
) -> Dict[str, Any]:
    """Freeze `b1_text`, distill `b0_r0.r0` (`600 st @ bs=256`, cosine `lr=1e-3`), and calibrate `L6` Zero-FN `r0_thr`."""
    pre_b1_sha = _state_dict_prefix_sha256(model, ("b1_text",), exclude_substrings=(".lora_",))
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
            t_ids = tb["token_ids"].to(device, dtype=torch.int32, non_blocking=True)
            t_msk = tb["attn_mask"].to(device, dtype=torch.float32, non_blocking=True)
            eg = tb["eg_ids"].to(device, dtype=torch.int32, non_blocking=True)
            ts20 = tb["tok_side20"].to(device, dtype=torch.float32, non_blocking=True)
            y_ai_raw = tb["y_ai"].to(device, non_blocking=True)
            has_ai = tb.get("has_ai", (y_ai_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            y_ai_bin = (y_ai_raw.float() > 0.5).float()
            y_pr_raw = tb.get("y_pr", tb.get("y_promo", torch.zeros_like(y_ai_raw))).to(device, non_blocking=True)
            has_pr = tb.get("has_pr", (y_pr_raw >= 0).float()).to(device, dtype=torch.float32, non_blocking=True).clamp(0.0, 1.0)
            y_pr_bin = (y_pr_raw.float() > 0.5).float()
            with torch.no_grad():
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    t_out = model.forward_text(t_ids, t_msk, eg, ts20)
                z_ai_t = t_out["z_ai"].float().detach()
                z_pr_t = t_out["z_pr"].float().detach()
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                z_r0_ai, z_r0_pr = model.b0_r0["r0"](t_ids, t_msk)  # type: ignore[operator]
                l_kd_ai = F.smooth_l1_loss(z_r0_ai.float(), z_ai_t, beta=0.5)
                l_kd_pr = F.smooth_l1_loss(z_r0_pr.float(), z_pr_t, beta=0.5)
                l_bce_ai = (
                    (F.binary_cross_entropy_with_logits(z_r0_ai.float(), y_ai_bin, reduction="none") * has_ai).sum()
                    / has_ai.sum().clamp_min(1.0)
                )
                l_bce_pr = (
                    (F.binary_cross_entropy_with_logits(z_r0_pr.float(), y_pr_bin, reduction="none") * has_pr).sum()
                    / has_pr.sum().clamp_min(1.0)
                )
                loss_r0 = (l_kd_ai + 0.80 * l_kd_pr + 0.25 * l_bce_ai + 0.20 * l_bce_pr) / float(grad_accum)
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
            print(f"[r0-distill] step {s}/{n_st} | loss={last_loss:.4f} | lr={wsd_r0.lr_at(s):.2e} | {sps:.2f} st/s | ETA={eta_m:.1f}m", flush=True)

    assert _state_dict_prefix_sha256(model, ("b1_text",), exclude_substrings=(".lora_",)) == pre_b1_sha, "r0-distill mutated frozen b1_text!"

    # Calibrate L6 Zero-FN dual-task thresholds strictly on cal_fit (only mark active if certified!)
    model.eval()
    r0_ai_l: List[np.ndarray] = []
    r0_pr_l: List[np.ndarray] = []
    y_ai_l: List[np.ndarray] = []
    ha_l: List[np.ndarray] = []
    y_pr_l: List[np.ndarray] = []
    hp_l: List[np.ndarray] = []
    with torch.no_grad():
        for b in t_cal_eval:
            t_ids = b["token_ids"].to(device, dtype=torch.int32)
            t_msk = b["attn_mask"].to(device, dtype=torch.float32)
            zai, zpr = model.b0_r0["r0"](t_ids, t_msk)  # type: ignore[operator]
            r0_ai_l.append(zai.float().cpu().numpy().reshape(-1))
            r0_pr_l.append(zpr.float().cpu().numpy().reshape(-1))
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
    y_ai_c = np.concatenate(y_ai_l) if y_ai_l else np.zeros((0,), dtype=np.float64)
    ha_c = np.concatenate(ha_l) if ha_l else np.zeros((0,), dtype=np.float64)
    y_pr_c = np.concatenate(y_pr_l) if y_pr_l else np.zeros((0,), dtype=np.float64)
    hp_c = np.concatenate(hp_l) if hp_l else np.zeros((0,), dtype=np.float64)

    ai_pos = z_ai_c[(ha_c > 0.5) & (y_ai_c > 0.5)]
    pr_pos = z_pr_c[(hp_c > 0.5) & (y_pr_c > 0.5)]
    if ai_pos.size >= 10:
        thr_ai = float(np.quantile(ai_pos, 0.002) if ai_pos.size >= 500 else np.min(ai_pos)) - 0.15
    else:
        thr_ai = -1e4
    if pr_pos.size >= 10:
        thr_pr = float(np.quantile(pr_pos, 0.002) if pr_pos.size >= 500 else np.min(pr_pos)) - 0.15
    else:
        thr_pr = -1e4
    bypass = (z_ai_c < thr_ai) & (z_pr_c < thr_pr) if z_ai_c.size > 0 else np.zeros((0,), dtype=bool)
    ai_rec = float(1.0 - np.mean(bypass[(ha_c > 0.5) & (y_ai_c > 0.5)])) if ai_pos.size > 0 else 0.0
    pr_rec = float(1.0 - np.mean(bypass[(hp_c > 0.5) & (y_pr_c > 0.5)])) if pr_pos.size > 0 else 0.0
    skip_rate = float(np.mean(bypass)) if bypass.size > 0 else 0.0
    certified = bool((not smoke_test) and ai_pos.size >= 50 and pr_pos.size >= 20 and ai_rec >= 0.998 and pr_rec >= 0.998 and skip_rate >= 0.05)

    r0_routing = {
        "active": certified,
        "certified_cal_fit": certified,
        "thr_ai": round(thr_ai, 5),
        "thr_pr": round(thr_pr, 5),
        "r0_thr_ai": round(thr_ai, 5),
        "r0_thr_pr": round(thr_pr, 5),
        "ai_recall_cal_fit": round(ai_rec, 6),
        "pr_recall_cal_fit": round(pr_rec, 6),
        "skip_rate_cal_fit": round(skip_rate, 6),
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

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AsyncTwoSlotCheckpointerV500(work_dir / "ckpts")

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
    init_ckpt_loaded = False
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=True)
        sd = ck.get("state_dict", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
        _attach_lora_if_present_in_sd(model, sd)
        model.load_state_dict(sd, strict=False)
        _invalidate_model_caches(model)
        init_ckpt_loaded = True
        receipt["init_ckpt"] = str(args.init_ckpt)
    elif (not args.smoke_test) and (not args.resume) and (stages_to_run[0] != "stage0-pretrain"):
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
        else:
            prev_hint = (work_dir / f"handoff_{order[cur_idx - 1]}.pt") if cur_idx > 0 else handoff_latest
            raise FileNotFoundError(
                f"Single-stage --stage {stages_to_run[0]} requires --init-ckpt, --resume, or existing "
                f"{prev_hint}; refusing silent random-weight execution."
            )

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
            mmbert_info: Optional[Dict[str, Any]] = None
            if args.mmbert_dir and Path(args.mmbert_dir).is_dir():
                mmbert_info = model.init_from_mmbert_small(args.mmbert_dir)
                _invalidate_model_caches(model)
            e1_rate = _e1_non_identity_rate(sample_texts, lambda s: _apply_e1_text_aug_v500(s, e1_rng))
            assert e1_rate >= 0.85, f"Q7 E1 non-identity rate {e1_rate:.3f} < 0.85"
            freeze_prefixes(model, (), ("b0_r0", "b1_text"))
            # Standalone local WWM-MLM projection head (NEVER attached to model per #621 §1)
            mlm_proj = nn.Linear(cfg.dim, cfg.emb_dim, bias=False).to(device)
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr, weight_decay=0.01)
            opt.add_param_group({"params": list(mlm_proj.parameters()), "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0})
            wsd = WsdLrScheduleV500(args.lr, args.lr * 0.05, max(1, n_steps // 4), max(1, n_steps // 2), max(1, n_steps // 4))
            model.train()
            mlm_proj.train()
            last_mlm = 0.0
            t_st0 = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                _set_optimizer_lr_ratio(opt, wsd.lr_at(s) / max(args.lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                tb = t_train_cyc.next_batch()
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = _compute_wwm_mlm_loss_v500(model, mlm_proj, tb, device)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                last_mlm = float(loss.detach().item())
                if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_st0)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[stage0-pretrain] step {s}/{n_steps} | mlm={last_mlm:.4f} | lr={wsd.lr_at(s):.2e} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            ckpt_mgr.save_async(model, opt, {"step": n_steps, "branch_id": "plateau", "spine_sha256": spine_sha, "min_save_step": min_save_step}, sync=args.smoke_test)
            receipt["stages"][st_name] = {"e1_non_id_rate": round(e1_rate, 4), "mmbert_init": mmbert_info, "opt": opt_info, "wwm_mlm_loss": round(last_mlm, 6)}

        elif st_name == "m1-text":
            # Sweep super-teacher logit temperature T ∈ {1.0, 1.25, 1.5, 2.0} by NLL strictly on quarantined t_ft!
            st_temp, st_temp_info = _calibrate_st_temp_v500(t_cal_eval, candidates=(1.0, 1.25, 1.5, 2.0))
            is_track_b = bool((not args.smoke_test) and init_ckpt_loaded)
            track_a_sd_cpu: Optional[Dict[str, torch.Tensor]] = None
            track_a_rt_m: Optional[Dict[str, float]] = None
            m1_plan_ov = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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
                print(f"[m1-text] Track-B warm-start | st_temp={st_temp:.2f} | Track-A RT metrics={track_a_rt_m}", flush=True)

            # Freeze b0_r0.r0 & all AV/Sys2 modules; train b0_r0.engram + b1_text (never .lora_!)
            freeze_prefixes(model, ("b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"), ("b0_r0.engram", "b1_text"))
            for n, p in model.named_parameters():
                if n.startswith("b0_r0.r0.") or ".lora_" in n:
                    p.requires_grad_(False)
            m1_lr_mults = (
                [("b1_text.word_emb_a", 0.15), ("b1_text.head_", 1.25), ("b1_text.ai_", 1.25), ("b1_text.pr_", 1.25)]
                if is_track_b else None
            )
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr, weight_decay=0.01, lr_multipliers=m1_lr_mults)
            m1_l2sp = (
                _build_l2sp_anchors(
                    model,
                    [("b1_text.word_emb_a", 2e-4), ("b1_text.head_", 0.0), ("b1_text.ai_", 0.0), ("b1_text.pr_", 0.0), ("b1_text.", 2e-5), ("b0_r0.engram.", 2e-5)],
                    exclude_substrings=(".lora_",),
                )
                if is_track_b else []
            )
            w_m1 = min(200, max(1, n_steps // 15))
            st_m1 = max(1, int(n_steps * 0.45))
            dc_m1 = max(1, n_steps - w_m1 - st_m1)
            wsd_m1 = WsdLrScheduleV500(args.lr, args.lr * 0.05, w_m1, st_m1, dc_m1, decay_kind="cosine")
            qat_spans = _try_build_qat_row_spans(model, m1_plan_ov, trainable_only=True)
            best_sel = float("-inf")
            best_step = 0
            pauc_bank_buf: List[torch.Tensor] = []
            model.train()
            last_m_t: Dict[str, float] = {}
            t_m1 = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                is_m1_log = (s == 1 or s % log_every == 0 or s == n_steps)
                _set_optimizer_lr_ratio(opt, wsd_m1.lr_at(s) / max(args.lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                tb = t_train_cyc.next_batch()
                t_ids = tb["token_ids"].to(device, dtype=torch.int32, non_blocking=True)
                t_msk = tb["attn_mask"].to(device, dtype=torch.float32, non_blocking=True)
                eg = tb["eg_ids"].to(device, dtype=torch.int32, non_blocking=True)
                ts20 = tb["tok_side20"].to(device, dtype=torch.float32, non_blocking=True)
                e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                    tb, tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                    engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng, device=device,
                )
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(t_ids, t_msk, eg, ts20)
                    out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
                    bank_t = torch.cat(pauc_bank_buf, dim=0) if pauc_bank_buf else None
                    loss, m_t_cur = _compute_text_loss_v500(
                        out, tb, pauc_bank=bank_t, pauc_w=0.15, e1_out=out_e1, e1_w=0.20, st_temp=st_temp,
                        collect_metrics=is_m1_log,
                    )
                    if is_m1_log:
                        last_m_t = m_t_cur
                    if t_cf_cyc is not None:
                        cb = t_cf_cyc.next_batch()
                        loss_cf = _compute_cf_pair_loss_v500(model, cb, device, margin_ai=1.5, margin_pr=1.2)
                        loss = loss + 0.15 * loss_cf
                        if is_m1_log:
                            last_m_t["l_cf"] = float(loss_cf.detach().item())
                    if m1_l2sp:
                        loss = loss + _compute_l2sp_loss(m1_l2sp, device)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler, qat_spans=qat_spans)
                # Update L1-compliant `hu_nonq3`-only bank branchlessly (zero GPU->CPU sync!)
                with torch.no_grad():
                    y_ai_b = tb["y_ai"].to(device, non_blocking=True)
                    has_ai_b = tb.get("has_ai", (y_ai_b >= 0).float()).to(device, non_blocking=True)
                    y_bin = (y_ai_b > 0).float()
                    is_q3 = tb.get("is_q3", torch.zeros_like(y_bin)).to(device, non_blocking=True)
                    is_hu = tb.get("is_hu_clean", (y_ai_b == 0).float()).to(device, non_blocking=True)
                    hn_m = (has_ai_b > 0.5) & (y_bin < 0.5) & (is_q3 < 0.5) & (is_hu > 0.5)
                    z_bank_row = torch.where(hn_m, out["z_ai"].detach().float().clamp(-10.0, 10.0), out["z_ai"].new_full((), -1e4))
                    pauc_bank_buf.append(z_bank_row)
                    if len(pauc_bank_buf) > 16:
                        pauc_bank_buf.pop(0)
                if (not args.smoke_test) and is_m1_log:
                    dt = max(1e-3, time.perf_counter() - t_m1)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[m1-text] step {s}/{n_steps} | loss={float(loss.detach().item()):.4f} | lr={wsd_m1.lr_at(s):.2e} | best_sel={best_sel:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                if s >= min_save_step and (s % eval_every == 0 or s == n_steps):
                    cur_sel = float(_eval_text_fit_sel(model, t_cal_eval, device))
                    if cur_sel > best_sel:
                        best_sel = cur_sel
                        best_step = s
                        snap_pool.save_into(0, model, tag="m1_best", step=s, score=cur_sel)
                    if not args.smoke_test:
                        print(f"[m1-text:eval@{s}] cur_sel={cur_sel:.5f} best_sel={best_sel:.5f} (step {best_step})", flush=True)
            del m1_l2sp

            # Gated same-basin Soup: re-evaluate on cal_fit vs m1_best / tail / Track-A blend!
            soup_chosen = "final"
            soup_scores: Dict[str, float] = {}
            if 0 in snap_pool.valid_indices():
                tail_sel = float(_eval_text_fit_sel(model, t_cal_eval, device))
                snap_pool.save_into(1, model, tag="m1_tail", step=n_steps, score=tail_sel)
                soup_cands: List[Tuple[str, List[Tuple[int, float]]]] = [
                    ("best", [(0, 1.0)]),
                    ("tail", [(1, 1.0)]),
                    ("soup_60_40", [(0, 0.6), (1, 0.4)]),
                ]
                if is_track_b and 2 in snap_pool.valid_indices():
                    soup_cands.append(("soup_70_30_trackA", [(0, 0.7), (2, 0.3)]))
                best_sc_name = "best"
                best_sc_val = float("-inf")
                best_sc_pairs = [(0, 1.0)]
                for cname, cpairs in soup_cands:
                    snap_pool.apply_soup(model, cpairs, only_trainable=True)
                    sc_v = float(_eval_text_fit_sel(model, t_cal_eval, device))
                    soup_scores[cname] = round(sc_v, 6)
                    if sc_v > best_sc_val:
                        best_sc_val = sc_v
                        best_sc_name = cname
                        best_sc_pairs = cpairs
                snap_pool.apply_soup(model, best_sc_pairs, only_trainable=True)
                soup_chosen = best_sc_name

            # Fixed L7/L13 guarded QAT on Blocks {0, 1} with frozen-FP16 self-distill + L2-SP + restored pauc/e1!
            m1_qat_lr = max(1e-6, args.lr * 0.08)
            opt_m1_qat, _ = build_decay_aware_optimizer_v500(model, peak_lr=m1_qat_lr, weight_decay=0.01)
            qat_rep = _run_lardo_and_guarded_qat(
                model,
                stage_name="m1",
                prefix_scope=("b0_r0", "b1_text"),
                scope_blocks={0, 1},
                eval_fn=lambda: float(_eval_text_fit_sel(model, t_cal_eval, device)),
                step_fn=lambda _st, _ref, _anc: _text_single_step(
                    model, opt_m1_qat, t_train_cyc.next_batch(), device, amp_dtype, use_amp, scaler,
                    ref_model=_ref, l2sp_anchors=_anc, st_temp=st_temp,
                    tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                    engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng,
                ),
                qat_steps=n_qat,
                work_dir=work_dir,
                opt=opt_m1_qat,
                qat_peak_lr=m1_qat_lr,
                l2sp_lambda=1e-4,
            )

            # 4-way cal_fit Track-B adoption gate (zero-risk automatic rollback to Track-A!)
            track_b_gate: Dict[str, Any] = {"warm_start": is_track_b, "adopted": True}
            if is_track_b and track_a_sd_cpu is not None and track_a_rt_m is not None:
                tb_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                tb_rt_sd, _, _ = _apply_true_mgvz_roundtrip_to_sd(model, tb_sd_cpu, m1_plan_ov, scope_blocks={0, 1})
                model.load_state_dict({k: v.to(device) for k, v in tb_rt_sd.items()}, strict=True)
                _invalidate_model_caches(model)
                track_b_rt_m = _eval_text_fit_metrics(model, t_cal_eval, device)
                del tb_rt_sd
                c_auroc = track_b_rt_m["ai_auroc"] >= track_a_rt_m["ai_auroc"] - 0.002
                c_ap = track_b_rt_m["ai_ap"] >= track_a_rt_m["ai_ap"]
                c_pr = track_b_rt_m["promo_auroc"] >= track_a_rt_m["promo_auroc"] - 0.002
                c_q3 = track_b_rt_m["q3_k1_recall"] >= track_a_rt_m["q3_k1_recall"]
                adopted_tb = bool(c_auroc and c_ap and c_pr and c_q3)
                track_b_gate = {
                    "warm_start": True,
                    "adopted": adopted_tb,
                    "checks": {"ai_auroc": c_auroc, "ai_ap": c_ap, "promo_auroc": c_pr, "q3_k1_recall": c_q3},
                    "track_a": track_a_rt_m,
                    "track_b": track_b_rt_m,
                }
                if adopted_tb:
                    model.load_state_dict({k: v.to(device) for k, v in tb_sd_cpu.items()}, strict=True)
                    _invalidate_model_caches(model)
                    print(f"[m1-text] Track-B ADOPTED (4/4 gates PASS): {track_b_rt_m}", flush=True)
                else:
                    model.load_state_dict({k: v.to(device) for k, v in track_a_sd_cpu.items()}, strict=True)
                    _invalidate_model_caches(model)
                    print(f"[m1-text] Track-B ROLLED BACK to Track-A (checks={track_b_gate['checks']})", flush=True)

            # Fit FP64 shrinkage-ZCA across b1/b2/b4 strictly on word_emb_a[8:cjk_end] BEFORE sealing spine_sha256!
            zca_info = model.fit_and_set_shrinkage_zca(shrinkage_lambda=0.05) if track_b_gate["adopted"] else {"skipped_rollback": True}
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            receipt["stages"][st_name] = {
                "best_step": best_step,
                "best_sel": round(best_sel, 6) if math.isfinite(best_sel) else round(float(qat_rep["pre_qat_fit_sel"]), 6),
                "st_temp": st_temp_info,
                "soup": {"chosen": soup_chosen, "scores": soup_scores},
                "track_b_gate": track_b_gate,
                "opt": opt_info,
                "qat": qat_rep,
                "zca": zca_info,
                "metrics": last_m_t,
                "spine_sha256": spine_sha,
            }

        elif st_name == "r0-distill":
            r0_n_steps = 2 if args.smoke_test else (
                int(args.steps) if (len(stages_to_run) == 1 and int(args.steps) > 0 and int(args.steps) != 1600) else int(getattr(args, "r0_steps", 600))
            )
            r0_lr_use = float(getattr(args, "r0_lr", 1e-3))
            if (not args.smoke_test) and len(stages_to_run) == 1 and abs(float(args.lr) - 2e-4) > 1e-12:
                r0_lr_use = float(args.lr)
            r0_rep = _run_r0_distill_stage_v500(
                model, t_train_cyc, t_cal_eval,
                device=device, work_dir=work_dir,
                n_steps=r0_n_steps, peak_lr=r0_lr_use, micro_bs=micro_bs,
                amp_dtype=amp_dtype, use_amp=use_amp, scaler=scaler, smoke_test=bool(args.smoke_test),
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
            warmup_aut = min(50, max(1, n_steps // 10)) if is_m2a_warm else 0
            opt_aut = torch.optim.AdamW(list(aut_proj.parameters()), lr=1e-3, weight_decay=0.0)
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=m2a_peak_lr, weight_decay=0.01)
            opt.add_param_group({"params": list(aut_proj.parameters()), "lr": m2a_peak_lr * 3.0, "base_lr": m2a_peak_lr * 3.0, "weight_decay": 0.0})
            n_m2a_main = max(1, n_steps - warmup_aut)
            w_m2a = max(1, n_m2a_main // 12)
            st_m2a = max(1, int(n_m2a_main * 0.45))
            dc_m2a = max(1, n_m2a_main - w_m2a - st_m2a)
            wsd_m2a = WsdLrScheduleV500(m2a_peak_lr, m2a_peak_lr * 0.05, w_m2a, st_m2a, dc_m2a, decay_kind="cosine")
            min_save_m2a = 1 if args.smoke_test else min(150, min_save_step)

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
                    freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2", "meta_head"))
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
                    if in_aut_warmup:
                        with torch.no_grad():
                            ao = model.forward_audio(mel, mel_mask=mel_mask_in)
                    else:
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
                if in_aut_warmup:
                    (scaler.scale(loss_aut) if scaler else loss_aut).backward()
                    _optimizer_step_with_guards(model, opt_aut, scaler=scaler)
                    last_aut = float(loss_aut.detach().item())
                else:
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
            # Pre-m3a Quant-Mode Sync to Plan A+ rev BEFORE attaching/running Omni-LoRA!
            plan_m3a_ov = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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
            else:
                n_lora = model.attach_omni_lora(rank=4 if args.smoke_test else 16, alpha=8.0 if args.smoke_test else 32.0, freeze_base=True)
            plan_m3a_ov = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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
            del m3a_l2sp

            # Gated dual-mode Soup (`best`, `tail`, `0.6*best + 0.4*tail`) on `cal_fit_v5`!
            m3a_soup_chosen = "final"
            m3a_soup_scores: Dict[str, float] = {}
            if 0 in snap_m3a.valid_indices():
                tail_o_sel = float(_eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp))
                snap_m3a.save_into(1, model, tag="m3a_tail", step=n_steps, score=tail_o_sel)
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
            plan_m4a_ov = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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
            receipt["stages"][st_name] = {"qat": qat_rep, "block234_sha256": block234_sha, "budget_est": est}

        elif st_name == "m3b-sys2":
            # Step 1: Apply TRUE `pack_mgvz12a_v21 -> unpack_mgvz12a_v21` roundtrip to frozen b0..b4!
            plan_s2_ov = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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

            # Step 2: Single-pass memmap-backed feature cache (`<4 GiB` peak RAM vs 48 GiB + `run_sys2=False`!)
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
                with torch.no_grad():
                    for ob in loader:
                        wb = _move_omni_batch_for_model(ob, device)
                        wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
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
                        h_cpu = h_t.to(device="cpu", dtype=torch.float16)
                        roi_cpu = roi_t.to(device="cpu", dtype=torch.float16)
                        vs_cpu = v1.to(device="cpu", dtype=torch.float32)
                        rm_cpu = vm.to(device="cpu", dtype=torch.float32)
                        z1_cpu = z_sys1.to(device="cpu", dtype=torch.float32)
                        ym_cpu = vid_y.to(device="cpu", dtype=torch.float32)
                        um_cpu = use_m.to(device="cpu", dtype=torch.float32)
                        if use_memmap:
                            if not arrs:
                                cap_n = max(n_est, B_c)
                                arrs["h_1hz"] = np.memmap(str(mm_dir / f"sys2_{split_tag}_h.fp16"), dtype="float16", mode="w+", shape=(cap_n, int(h_cpu.shape[1]), int(h_cpu.shape[2])))
                                arrs["feat_roi"] = np.memmap(str(mm_dir / f"sys2_{split_tag}_roi.fp16"), dtype="float16", mode="w+", shape=(cap_n, int(roi_cpu.shape[1]), int(roi_cpu.shape[2])))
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
                    "h_1hz": torch.cat(h_l, dim=0) if h_l else torch.zeros((0, 8, cfg.dim), dtype=torch.float16),
                    "feat_roi": torch.cat(roi_l, dim=0) if roi_l else torch.zeros((0, 4, cfg.dim), dtype=torch.float16),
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

            try:
                t_cache0 = time.perf_counter()
                tr_cache = _extract_sys2_cache(o_train_loader, "tr")
                va_cache = _extract_sys2_cache(o_cal_eval, "va")
                cache_sec = time.perf_counter() - t_cache0
                n_tr_c = int(tr_cache["z_vid_sys1"].shape[0])
                n_va_c = int(va_cache["z_vid_sys1"].shape[0])

                # Step 3: Fast 100%-FP16 cached training of b5_sys2 (`1,200 st` in <15s, dropout=0.1, wd=0.02, cal_fit_v5 selection!)
                s2_steps = 2 if args.smoke_test else (int(args.steps) if (len(stages_to_run) == 1 and int(args.steps) > 0 and int(args.steps) != 1600) else 1200)
                s2_peak_lr = float(args.lr) if ((not args.smoke_test) and len(stages_to_run) == 1 and float(args.lr) <= 2e-4) else float(args.lr * 0.5)
                opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=s2_peak_lr, weight_decay=0.02)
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
                def _eval_cached_sys2_val() -> Tuple[float, float]:
                    if n_va_c == 0:
                        return 0.0, 0.5
                    model.b5_sys2.eval()
                    preds_v: List[torch.Tensor] = []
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
                    pred_all = torch.cat(preds_v, dim=0)
                    ym_v = va_cache["video_mil_y"]
                    um_v = va_cache["use_mil_loss"]
                    m_v = um_v > 0.5
                    if not bool(m_v.any()):
                        return 0.0, 0.5
                    bce_v = float(F.binary_cross_entropy_with_logits(pred_all[m_v], ym_v[m_v].clamp(0.0, 1.0)).item())
                    auc_v = _roc_auc_np(ym_v[m_v].numpy(), pred_all[m_v].numpy())
                    return bce_v, auc_v

                base_s2_bce, base_s2_auc = _eval_cached_sys2_val()
                best_s2_sd = {k: v.detach().cpu().clone() for k, v in model.b5_sys2.state_dict().items()}
                best_s2_bce = base_s2_bce
                best_s2_auc = base_s2_auc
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
                    pred_b = z1_b + dz_b
                    per_bce = F.binary_cross_entropy_with_logits(pred_b, ym_b.clamp(0.0, 1.0), reduction="none")
                    loss_s2 = (per_bce * um_b).sum() / um_b.sum().clamp_min(1.0)
                    (scaler.scale(loss_s2) if scaler else loss_s2).backward()
                    _optimizer_step_with_guards(model, opt, scaler=scaler)
                    if s % s2_eval_every == 0 or s == s2_steps:
                        last_sys2 = float(loss_s2.detach().item())
                        vbce, vauc = _eval_cached_sys2_val()
                        if math.isfinite(vbce) and vbce < best_s2_bce:
                            best_s2_bce = vbce
                            best_s2_auc = vauc
                            best_s2_step = s
                            best_s2_sd = {k: v.detach().cpu().clone() for k, v in model.b5_sys2.state_dict().items()}
                        if (not args.smoke_test) and (s == s2_eval_every or s % max(1, s2_steps // 6) == 0 or s == s2_steps):
                            print(f"[m3b-sys2:cached] step {s}/{s2_steps} | tr={last_sys2:.4f} va_bce={vbce:.4f} va_auc={vauc:.4f} (best={best_s2_bce:.4f} @{best_s2_step})", flush=True)
                model.b5_sys2.load_state_dict({k: v.to(device) for k, v in best_s2_sd.items()}, strict=True)
                _invalidate_model_caches(model)
                del tr_cache, va_cache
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
                full_ov_s2 = _unwrap_plan_codec_overrides(model, plan_name="opt2_b6m_9m")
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
                        zq3_l, tq3_l, zpre_l, zood_l = [], [], [], []
                        row_cursor = 0
                        with torch.no_grad():
                            for tb in loader:
                                out_t = model.forward_text(
                                    tb["token_ids"].to(device, dtype=torch.int32),
                                    tb["attn_mask"].to(device, dtype=torch.float32),
                                    tb["eg_ids"].to(device, dtype=torch.int32),
                                    tb["tok_side20"].to(device, dtype=torch.float32),
                                )
                                zai = out_t["z_ai"].float().detach().cpu().numpy().reshape(-1)
                                zpr = out_t["z_pr"].float().detach().cpu().numpy().reshape(-1)
                                yai_raw = tb["y_ai"].detach().cpu().numpy().reshape(-1)
                                has_ai_b = tb.get("has_ai", (tb["y_ai"] >= 0).float()).detach().cpu().numpy().reshape(-1)
                                ypr_raw = tb.get("y_pr", tb.get("y_promo", torch.zeros_like(tb["y_ai"]))).detach().cpu().numpy().reshape(-1)
                                has_pr_b = tb.get("has_pr", (tb.get("y_pr", tb["y_ai"]) >= 0).float()).detach().cpu().numpy().reshape(-1)
                                is_q3_b = tb.get("is_q3", torch.zeros(zai.size)).detach().cpu().numpy().reshape(-1)
                                is_hu_b = tb.get("is_hu_clean", (tb["y_ai"] == 0).float()).detach().cpu().numpy().reshape(-1)
                                raw_l = tb.get("raw_text", [""] * zai.size)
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
                                        if ya_bin < 0.5:
                                            if float(is_q3_b[ri]) > 0.5:
                                                zq3_l.append(float(zai[ri]))
                                                tq3_l.append(str(raw_l[ri]))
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
                                                if (float(is_hu_b[ri]) > 0.5) or (isinstance(rr, Mapping) and bool(rr.get("is_ood_clean_hu"))):
                                                    zood_l.append(float(zai[ri]))
                                    if float(has_pr_b[ri]) > 0.5:
                                        yp_bin = 1.0 if float(ypr_raw[ri]) > 0.5 else 0.0
                                        z_pr_l.append(float(zpr[ri]))
                                        y_pr_l.append(yp_bin)
                                        up_pr_l.append(uid_i)
                                        vid_pr_l.append(vid_s)
                                        idx_pr_l.append(g_idx)
                                row_cursor += int(zai.size)
                        ai_recs_m = [recs[i] for i in idx_ai_l] if idx_ai_l else []
                        pr_recs_m = [recs[i] for i in idx_pr_l] if idx_pr_l else []
                        mt_ai = extract_meta_features_v500(ai_recs_m, head="ai") if ai_recs_m else {}
                        mt_pr = extract_meta_features_v500(pr_recs_m, head="promo") if pr_recs_m else {}
                        x48_np = mt_ai["meta_x48"].numpy().astype(np.float32) if "meta_x48" in mt_ai else np.zeros((0, 48), dtype=np.float32)
                        m7_np = mt_ai["meta_m7"].numpy().astype(np.float32) if "meta_m7" in mt_ai else np.zeros((0, 7), dtype=np.float32)
                        x20_np = mt_pr["meta_x20"].numpy().astype(np.float32) if "meta_x20" in mt_pr else np.zeros((0, 20), dtype=np.float32)
                        m5_np = mt_pr["meta_m5"].numpy().astype(np.float32) if "meta_m5" in mt_pr else np.zeros((0, 5), dtype=np.float32)
                        return {
                            "z_ai": np.asarray(z_ai_l, dtype=np.float64),
                            "y_ai": np.asarray(y_ai_l, dtype=np.float64),
                            "up_ai": np.asarray(up_ai_l, dtype=np.int64),
                            "vid_ai": np.asarray(vid_ai_l),
                            "x48": x48_np,
                            "m7": m7_np,
                            "z_pr": np.asarray(z_pr_l, dtype=np.float64),
                            "y_pr": np.asarray(y_pr_l, dtype=np.float64),
                            "up_pr": np.asarray(up_pr_l, dtype=np.int64),
                            "vid_pr": np.asarray(vid_pr_l),
                            "x20": x20_np,
                            "m5": m5_np,
                            "z_q3": np.asarray(zq3_l, dtype=np.float64),
                            "texts_q3": np.asarray(tq3_l),
                            "z_prellm": np.asarray(zpre_l, dtype=np.float64),
                            "z_ood_clean_hu": np.asarray(zood_l, dtype=np.float64),
                        }

                    cal_oof = _collect_text_oof(t_cal_eval, cal_text_recs)
                    meta_oof = _collect_text_oof(t_meta_eval, meta_text_recs) if (t_meta_eval is not None and meta_text_recs) else None

                    # 2. Independent Video `cal_fit_v5` OOF (BOTH VOD + Live 1Hz for Crf3ConfigV5 + canonical z_vid_sys1 + 959/959 backfill!)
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
                    av_z_l, av_y_l, av_up_l, av_vid_l, av_ov_l = [], [], [], [], []
                    av_pv_l, av_cv_l, av_pl_l, av_cl_l, av_val_l, av_py_l, av_cbm_l, av_s2_l = [], [], [], [], [], [], [], []
                    o_meta_recs: List[Dict[str, Any]] = []
                    omni_meta_matched = 0
                    omni_meta_total = 0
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
                            z_v = (z_sys1 + z_s2_d).detach().cpu().numpy().astype(np.float64).reshape(-1)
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
                        "z_fit": cal_oof["z_ai"],
                        "y_fit": cal_oof["y_ai"],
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
                        "z_ood_clean_hu_fit": np.concatenate([cal_oof["z_ood_clean_hu"], meta_oof["z_ood_clean_hu"]]) if meta_oof is not None else cal_oof["z_ood_clean_hu"],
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
                    }
                    if meta_oof is not None:
                        oof_payload.update({
                            "z_q3_meta": meta_oof["z_q3"],
                            "texts_q3_meta": meta_oof["texts_q3"],
                            "z_meta_ai": meta_oof["z_ai"],
                            "y_meta_ai": meta_oof["y_ai"],
                            "meta_x48_meta": meta_oof["x48"],
                            "meta_m7_meta": meta_oof["m7"],
                            "meta_ai_up_ids": meta_oof["up_ai"],
                            "meta_ai_video_ids": meta_oof["vid_ai"],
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
                "loss": round(last_sys2, 6),
                "base_val_bce": round(base_s2_bce, 6),
                "best_val_bce": round(best_s2_bce, 6),
                "base_val_auc": round(base_s2_auc, 6),
                "best_val_auc": round(best_s2_auc, 6),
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

                    # Zero-leak Q3 pool: `cal_fit ∪ meta_quar` (n_dedup=618 -> k_cp=1, 0 cal_cert touch!)
                    z_q3 = np.asarray(oof_npz["z_q3"], dtype=np.float64).tolist()
                    t_q3 = [str(s) for s in oof_npz["texts_q3"].tolist()]
                    if "z_q3_meta" in oof_npz.files and "texts_q3_meta" in oof_npz.files:
                        z_q3 = z_q3 + np.asarray(oof_npz["z_q3_meta"], dtype=np.float64).tolist()
                        t_q3 = t_q3 + [str(s) for s in oof_npz["texts_q3_meta"].tolist()]
                    if "z_prellm_fit" in oof_npz.files:
                        z_prellm_evt = np.asarray(oof_npz["z_prellm_fit"], dtype=np.float64)
                    if "z_ood_clean_hu_fit" in oof_npz.files:
                        z_ood_evt = np.asarray(oof_npz["z_ood_clean_hu_fit"], dtype=np.float64)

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
                    else:
                        z_meta_ai_t = torch.from_numpy(zf).float()
                        y_meta_ai_t = torch.from_numpy(yf).float()
                        x48_t = torch.from_numpy(np.asarray(oof_npz["meta_x48_fit"], dtype=np.float32))
                        m7_t = torch.from_numpy(np.asarray(oof_npz["meta_m7_fit"], dtype=np.float32))
                        meta_ai_ups_m = up_ids_m
                        ai_vids_m = [str(s) for s in oof_npz["video_ids"].tolist()] if "video_ids" in oof_npz.files else None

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

                # 1. Zero-leak EVT (`bonferroni_m=1`, `n=618 -> k_cp=1`, Joint 3-Veto-Gate safety floor)
                evt = fit_q3_dedup_evt_threshold(
                    z_q3, t_q3, max_q3_fpr=0.008, bonferroni_m=1,
                    z_prellm=z_prellm_evt, z_ood_clean_hu=z_ood_evt,
                )
                # 2. Dual-Layer Calibration:
                #    (a) Exact inductive Venn-Abers K=256 FP32 IVAP LUT w/ Laplace tail smoothing (`ivap_mid(-3) < 0.018`)
                #    (b) True Posterior `cal_3zone_posterior` (free z_p50, 5-fold group-disjoint CV, |post - ivap_mid| < 0.02)
                #    (c) Decision-Aligned `cal_3zone` anchored at `z0 = evt.z_thr + ln(2)` (`s_mid` down to 0.015, p(-3) < 0.018)
                ivap = fit_host_fp32_ivap_lut_v500(zf + math.log(2.0), yf)
                ivap_raw = ivap.pack_bytes()
                ivap_sha = _sha256_bytes(ivap_raw)
                cal_post = fit_plateau_3zone_posterior_calibrator(
                    zf, yf, z_bin_offset=math.log(2.0), group_ids=up_ids_m, ivap_lut=ivap,
                )
                cal = fit_plateau_3zone_calibrator(
                    zf, yf, z_thr=evt["z_thr"], z_bin_offset=math.log(2.0), group_ids=up_ids_m,
                )

                # 3. Unlocked 5-Fold UP/Video-Disjoint 3-Head Meta (L-BFGS + cosine fallback, inside-CV buffers/top-8, 4-corner min_dz>=1.0)
                z_thr_bin = float(cal["params"]["z_thr"])
                assert math.isfinite(z_thr_bin), f"Non-finite cal['params']['z_thr']: {z_thr_bin}"
                if hasattr(cpu_model.meta_head.meta_t_ai, "set_threshold_anchor"):
                    cpu_model.meta_head.meta_t_ai.set_threshold_anchor(z_thr_bin, z_is_centered_3c=True)
                    cpu_model.meta_head.meta_t_promo.set_threshold_anchor(0.0, z_is_centered_3c=False)
                    cpu_model.meta_head.meta_av.set_threshold_anchor(0.0, z_is_centered_3c=False)
                meta_res = fit_up_disjoint_meta_v500(
                    cpu_model,
                    z_meta_ai_t,
                    x48_t,
                    m7_t,
                    y_meta_ai_t,
                    meta_ai_ups_m,
                    ai_video_ids=ai_vids_m,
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
                evt_vid = crf3_res["evt_vid"]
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
                    "evt": evt,
                    "evt_vid": evt_vid,
                    "crf3_live": crf3_live,
                    "crf3_vod": crf3_vod,
                    "crf3_diag_682": crf3_res.get("diag_682", {}),
                    "cal_3zone": cal,
                    "cal": cal,
                    "cal_3zone_posterior": cal_post,
                    "cal_posterior": cal_post,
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
                        {k: bundle_manifest[k] for k in ("evt", "evt_vid", "cal_3zone", "cal_3zone_posterior", "crf3_live", "crf3_vod", "ivap_f32_sha256", "meta_triad_sha256")},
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
                    cpu_model, out_bundle_dir, manifest=bundle_manifest,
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
            _write_json_atomic(handoff_meta_p, {"last_stage": st_name, "spine_sha256": spine_sha, "block234_sha256": block234_sha})

    ckpt_mgr.join()
    elapsed = time.perf_counter() - t_start
    receipt["elapsed_s"] = round(elapsed, 3)
    _write_json_atomic(work_dir / "train_v500_receipt.json", receipt)
    return receipt


def _text_single_step(
    model: MeguvizOmniV500Model,
    opt: torch.optim.Optimizer,
    tb: Mapping[str, Any],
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
) -> float:
    """`L7` text QAT step: frozen-FP16 self-distill + restored `pauc_w`/`e1_w` + `L2-SP`."""
    opt.zero_grad(set_to_none=True)
    t_ids = tb["token_ids"].to(device, dtype=torch.int32, non_blocking=True)
    t_msk = tb["attn_mask"].to(device, dtype=torch.float32, non_blocking=True)
    eg = tb["eg_ids"].to(device, dtype=torch.int32, non_blocking=True)
    ts20 = tb["tok_side20"].to(device, dtype=torch.float32, non_blocking=True)
    e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
        tb, tok=tok, charlm=charlm, max_len=max_len,
        engram_prime_mod=engram_prime_mod, rng=rng or random.Random(500), device=device,
    )
    ref_out: Optional[Dict[str, torch.Tensor]] = None
    if ref_model is not None:
        with torch.no_grad():
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                ref_out = ref_model.forward_text(t_ids, t_msk, eg, ts20)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.forward_text(t_ids, t_msk, eg, ts20)
        out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
        task_loss, _ = _compute_text_loss_v500(out, tb, pauc_w=0.15, e1_out=out_e1, e1_w=0.20, st_temp=st_temp)
        if ref_out is not None:
            l_kd = (
                1.6 * F.smooth_l1_loss(out["z_ai"].float(), ref_out["z_ai"].float(), beta=0.5)
                + 0.9 * F.smooth_l1_loss(out["z_pr"].float(), ref_out["z_pr"].float(), beta=0.5)
                + 0.5 * _fp32_xlogy_kl(
                    F.softmax(ref_out["logit_ai_3"].float(), dim=-1),
                    F.log_softmax(out["logit_ai_3"].float(), dim=-1),
                ).mean()
            )
            loss = 0.5 * l_kd + 0.5 * task_loss
        else:
            loss = task_loss
        if l2sp_anchors:
            loss = loss + _compute_l2sp_loss(l2sp_anchors, device)
    (scaler.scale(loss) if scaler else loss).backward()
    _optimizer_step_with_guards(model, opt, scaler=scaler)
    return float(loss.detach().item())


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
    ap.add_argument("--r0-steps", type=int, default=600, help="b0_r0.r0 distillation steps (default 600)")
    ap.add_argument("--r0-lr", type=float, default=1e-3, help="b0_r0.r0 distillation peak LR (default 1e-3)")
    ap.add_argument("--work-dir", type=Path, default=Path("work_v500"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--teacher-cache-dir", type=Path, default=None)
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
    ap.add_argument("--min-save-step", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--qat-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto from hw['micro_bs']")
    ap.add_argument("--omni-bs", type=int, default=0, help="0 = auto max(1, batch_size // 4)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=20260500)
    ap.add_argument("--allow-fp8-plateau", action="store_true")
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
        assert rec["elapsed_s"] < 15.0, f"Smoke test too slow: {rec['elapsed_s']}s"
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0
    rec = run_pipeline(args)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
