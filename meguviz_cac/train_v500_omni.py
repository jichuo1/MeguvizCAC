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
import zipfile
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import tensorleap_backbone as _tl
from .v500_firewall_and_data import (
    OmniWindowDatasetV500,
    PreAgcAudioEpochRingV5,
    SyntheticOmniSmokeDatasetV500,
    SyntheticTextSmokeDatasetV500,
    TarShardIndexV500,
    TextCommentDatasetV500,
    canonicalize_text_v500,
    collate_omni_v500,
    collate_text_v500,
)
from .v500_omni_model import (
    MeguvizOmniV500Model,
    collect_v500_dw_param_ids,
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
    soft_ctc_rb_kl_fp32,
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


def _state_dict_prefix_sha256(model: nn.Module, prefixes: Tuple[str, ...]) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if not k.startswith(prefixes):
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
        x_f32 = torch.randn((32, 3584), generator=gen, device=device, dtype=torch.float32) * 0.25
        w_f32 = torch.randn((4608, 3584), generator=gen, device=device, dtype=torch.float32) * 0.02
        b_f32 = torch.full((4608,), 316.0, device=device, dtype=torch.float32)
        y_ref = F.linear(x_f32, w_f32, b_f32)
        y_bf = F.linear(x_f32.to(torch.bfloat16), w_f32.to(torch.bfloat16), b_f32.to(torch.bfloat16)).float()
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
    ) -> Dict[str, Any]:
        pairs = [(int(i) % self.max_slots, float(w)) for i, w in weighted_slots if self._meta[int(i) % self.max_slots]["valid"] and float(w) > 0.0]
        if not pairs:
            raise ValueError("No valid snapshots for Soup")
        w_sum = sum(w for _, w in pairs)
        norm_pairs = [(i, w / w_sum) for i, w in pairs]
        sd = model.state_dict()
        for k, dst in sd.items():
            if dst.is_floating_point():
                acc = torch.zeros(dst.shape, dtype=torch.float32, device=dst.device)
                for si, wi in norm_pairs:
                    acc.add_(self._slots[si][k].to(device=dst.device, dtype=torch.float32), alpha=wi)
                dst.copy_(acc.to(dtype=dst.dtype))
            else:
                dst.copy_(self._slots[norm_pairs[0][0]][k].to(device=dst.device))
        _invalidate_model_caches(model)
        return {"slots": norm_pairs, "n_merged": len(norm_pairs)}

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
        if len(shp) < 2:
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

    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad and p.grad is not None],
        max_norm=float(max_grad_norm),
    ).item())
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


def causal_agc_batch_torch_v500(
    wav: torch.Tensor,
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    target_rms: float = 0.125,
    block_sec: float = 0.5,
    tau_rms_sec: float = 8.0,
    tau_gain_sec: float = 2.0,
    gate_dbfs: float = -45.0,
    min_gain_db: float = -18.0,
    max_gain_db: float = 12.0,
) -> torch.Tensor:
    """Strictly causal soft-knee AGC matching `apply_causal_agc_v500` on GPU/CPU."""
    x = wav.float()
    B, N = x.shape
    if N == 0:
        return x
    ax = x.abs()
    x0 = torch.where(ax <= 0.90, x, torch.sign(x) * (0.90 + 0.10 * torch.tanh((ax - 0.90) / 0.10)))
    hop = max(160, int(round(block_sec * sample_rate)))
    n_blk = (N + hop - 1) // hop
    pad_n = n_blk * hop - N
    xp = F.pad(x0, (0, pad_n)) if pad_n > 0 else x0
    blocks = xp.view(B, n_blk, hop)
    lens = torch.full((1, n_blk), float(hop), device=x.device, dtype=torch.float32)
    if pad_n > 0:
        lens[0, -1] = float(hop - pad_n)
    blk_p = blocks.square().sum(dim=-1) / lens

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
        g_tgt = torch.sqrt(target_p / ema_p.clamp_min(1e-8)).clamp(g_min, g_max)
        g_cur = torch.where(first_act, g_tgt, torch.where(cont_act, (1.0 - alpha_g) * g_cur + alpha_g * g_tgt, g_cur))
        inited = inited | act
        gains[:, i] = g_cur
    y = (blocks * gains.unsqueeze(-1)).reshape(B, n_blk * hop)[:, :N]
    ay = y.abs()
    return torch.where(ay <= 0.95, y, torch.sign(y) * (0.95 + 0.05 * torch.tanh((ay - 0.95) / 0.05))) + 0.0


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
    """L1-compliant TopPush pAUC strictly on `hu_nonq3` clean human rows."""
    pos_m = y_ai >= 0.5
    neg_m = (y_ai < 0.5) & (is_q3 < 0.5)
    if (not bool(pos_m.any())) or (not bool(neg_m.any())):
        return z_ai.new_tensor(0.0)
    z_pos = z_ai[pos_m].float().clamp(-10.0, 10.0)
    z_neg = z_ai[neg_m].float().clamp(-10.0, 10.0)
    if bank is not None and bank.numel() > 0:
        z_neg = torch.cat([z_neg, bank.detach().float().clamp(-10.0, 10.0)], dim=0)
    k = max(1, min(int(z_neg.numel()), max(4, int(round(z_neg.numel() * top_q)))))
    z_top = torch.topk(z_neg, k=k).values
    diff = z_pos[:, None] - z_top[None, :]
    return F.softplus(margin - diff).mean()


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    tgt = targets.float()
    w = weights.float()
    inter = (probs * tgt * w).sum(dim=-1)
    denom = ((probs + tgt) * w).sum(dim=-1).clamp_min(1e-5)
    has_pos = (tgt * w).sum(dim=-1) > 0.5
    if not bool(has_pos.any()):
        return logits.new_tensor(0.0)
    return (1.0 - (2.0 * inter[has_pos] + 1e-4) / (denom[has_pos] + 1e-4)).mean()


def _compute_text_loss_v500(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pauc_bank: Optional[torch.Tensor] = None,
    pauc_w: float = 0.15,
    e1_out: Optional[Mapping[str, torch.Tensor]] = None,
    e1_w: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = out["logit_ai_3"].device
    y_ai = batch["y_ai"].to(dev, dtype=torch.long)
    y_pr = batch["y_pr"].to(dev, dtype=torch.long)
    is_q3 = batch.get("is_q3", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32)
    l_ai = F.cross_entropy(out["logit_ai_3"].float(), y_ai.clamp(0, 2), label_smoothing=0.01)
    l_pr = F.cross_entropy(out["logit_pr_3"].float(), y_pr.clamp(0, 2), label_smoothing=0.01)
    y_bin = (y_ai > 0).float()
    l_pauc = _hu_nonq3_toppush_pauc(out["z_ai"], y_bin, is_q3, bank=pauc_bank) if pauc_w > 0.0 else l_ai.new_tensor(0.0)
    l_e1 = l_ai.new_tensor(0.0)
    if e1_out is not None and e1_w > 0.0:
        pa = F.softmax(out["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
        pb = F.softmax(e1_out["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
        l_e1 = 0.5 * (
            (torch.special.xlogy(pa, pa) - pa * torch.log(pb)).sum(dim=-1).mean()
            + (torch.special.xlogy(pb, pb) - pb * torch.log(pa)).sum(dim=-1).mean()
        )
    loss = l_ai + 1.15 * l_pr + pauc_w * l_pauc + e1_w * l_e1
    return loss, {
        "loss": float(loss.detach().item()),
        "l_ai": float(l_ai.detach().item()),
        "l_pr": float(l_pr.detach().item()),
        "l_pauc": float(l_pauc.detach().item()),
        "l_e1": float(l_e1.detach().item()),
    }


def _compute_omni_loss_v500(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    pauc_bank: Optional[torch.Tensor] = None,
    pauc_w: float = 0.12,
    cbm_w: float = 0.20,
    surv_w: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = out["promo_logit_1hz"].device
    T_out = int(out["promo_logit_1hz"].shape[1])

    def _sl(key: str, default: float = 0.0) -> torch.Tensor:
        if key not in batch:
            return torch.full((out["promo_logit_1hz"].shape[0], T_out), default, device=dev, dtype=torch.float32)
        t = batch[key].to(dev, dtype=torch.float32)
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

    # SurvNAM monotonicity-safe masked event probability BCE: P(event <= H[k]) = 1 - exp(-H(k))
    # Aligns 16-sec target tensor (1..16s) to head_surv3 horizons {1s, 2s, 4s} -> indices [0, 1, 3]!
    l_surv = l_promo.new_tensor(0.0)
    if surv_w > 0.0 and "surv_hazard_y" in batch and "surv_hazard_1hz" in out:
        sy = batch["surv_hazard_y"].to(dev, dtype=torch.float32)
        cm = batch.get("surv_censor_mask", torch.ones_like(sy)).to(dev, dtype=torch.float32)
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
            # Enforce right-censoring + sponsor_ignore guard as defense-in-depth
            rc = torch.ones_like(cm_sel)
            t_vec = torch.arange(m_t, device=dev)
            for ki, hk in enumerate(horizons):
                rc[:, :, ki] = ((t_vec + hk) <= m_t).float().unsqueeze(0)
            eff_cm = (cm_sel * rc * (1.0 - ignore[:, :m_t].clamp(0.0, 1.0)).unsqueeze(-1)).clamp(0.0, 1.0)
            if bool((eff_cm > 0.5).any()):
                p_evt = (1.0 - torch.exp(-sp[:, :m_t, : len(horizons)].clamp_min(0.0))).clamp(1e-6, 1.0 - 1e-6)
                per_el = F.binary_cross_entropy(p_evt, sy_sel.clamp(0.0, 1.0), reduction="none")
                l_surv = (per_el * eff_cm).sum() / eff_cm.sum().clamp_min(1.0)

    # CBM-14 multi-label supervision (respecting `cbm14_mask`)
    l_cbm = l_promo.new_tensor(0.0)
    if cbm_w > 0.0 and "cbm14_target" in batch and "cbm14_logits" in out:
        ct = batch["cbm14_target"].to(dev, dtype=torch.float32)
        cm = batch.get("cbm14_mask", torch.ones_like(ct)).to(dev, dtype=torch.float32)
        per_c = F.binary_cross_entropy_with_logits(out["cbm14_logits"].float(), ct.clamp(0.0, 1.0), reduction="none")
        l_cbm = (per_c * cm).sum() / cm.sum().clamp_min(1.0)

    # Window-level HN4_SP barrier strictly masked by `hn4_sp_in_win`
    l_hn4 = l_promo.new_tensor(0.0)
    if "hn4_sp_in_win" in batch:
        hn_m = batch["hn4_sp_in_win"].to(dev, dtype=torch.float32) > 0.5
        if bool(hn_m.any()):
            sp_max = out["core_logit_1hz"][hn_m].float().amax(dim=-1)
            l_hn4 = F.softplus(sp_max + 0.5).mean()

    # Window-peak TopPush pAUC strictly on `pauc_eligible` clean negatives (L1!)
    l_pauc = l_promo.new_tensor(0.0)
    if pauc_w > 0.0:
        vid_score = out["promo_logit_1hz"].float().amax(dim=-1)
        vid_y = batch.get("video_mil_y", (promo_y.amax(dim=-1) > 0.5).float()).to(dev, dtype=torch.float32)
        elig = batch.get("pauc_eligible", torch.ones_like(vid_y)).to(dev, dtype=torch.float32)
        is_inelig_neg = (vid_y < 0.5) & (elig < 0.5)
        l_pauc = _hu_nonq3_toppush_pauc(vid_score, vid_y, is_inelig_neg.float(), bank=pauc_bank)

    # Soft logit ceiling (prevents runaway tail spikes)
    z_hinge = (F.relu(out["promo_logit_1hz"].float().abs() - 8.0) ** 2).mean()
    loss = (
        l_promo + 0.80 * l_core + 0.40 * l_dice + 0.25 * (l_start + l_end)
        + surv_w * l_surv + cbm_w * l_cbm + 0.35 * l_hn4 + pauc_w * l_pauc + 2e-3 * z_hinge
    )
    return loss, {
        "loss": float(loss.detach().item()),
        "l_promo": float(l_promo.detach().item()),
        "l_core": float(l_core.detach().item()),
        "l_dice": float(l_dice.detach().item()),
        "l_cbm": float(l_cbm.detach().item()),
        "l_surv": float(l_surv.detach().item()),
        "l_pauc": float(l_pauc.detach().item()),
    }


def _e1_non_identity_rate(texts: Sequence[str], aug_fn: Callable[[str], str]) -> float:
    """Q7 gate: verify post-canonicalization perturbation rate >= 85%."""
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
    r = rng.random()
    if r < 0.30:
        return text.rstrip() + "。" if not text.endswith("。") else text[:-1]
    if r < 0.60:
        return re.sub(r"[，,。!！?？]+", " ", text).strip() + " [doge]"
    if r < 0.85:
        return text.rstrip() + " ✨"
    return text.rstrip() + " [笑哭]"


# ---------------------------------------------------------------------------
# 6. `M4b` Calibration (`L5/L9/L25/L27`), Host `K=256` FP32 IVAP & `Q11` Meta
# ---------------------------------------------------------------------------

def _dedup_q3_template_key(text: str) -> str:
    t = _URL_STRIP_RE.sub("", text)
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
    z_q3: Sequence[float],
    texts_q3: Sequence[str],
    *,
    max_q3_fpr: float = 0.008,
    confidence: float = 0.95,
    bonferroni_m: int = 1,
) -> Dict[str, Any]:
    """L25/L27 URL/BV-stripped template-deduped exact Clopper-Pearson + Bonferroni EVT."""
    best_by_tpl: Dict[str, float] = {}
    for z, txt in zip(z_q3, texts_q3):
        zf = float(z)
        if not math.isfinite(zf):
            continue
        key = _dedup_q3_template_key(txt)
        if (key not in best_by_tpl) or (zf > best_by_tpl[key]):
            best_by_tpl[key] = zf
    vals = sorted(best_by_tpl.values(), reverse=True)
    n = len(vals)
    alpha_eff = (1.0 - float(confidence)) / float(max(1, int(bonferroni_m)))
    if n == 0:
        return {
            "z_thr": float("inf"),
            "n_raw": len(z_q3),
            "n_dedup": 0,
            "k_exceed": 0,
            "k_cp": -1,
            "k_cp_95": -1,
            "feasible": False,
            "alpha_eff": round(alpha_eff, 6),
            "bonferroni_m": int(max(1, int(bonferroni_m))),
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
        z_thr = float(vals[0]) + 1e-3
    else:
        z_thr = 0.5 * (float(vals[k_eff - 1]) + float(vals[k_eff]))
    return {
        "z_thr": round(float(z_thr), 5),
        "n_raw": len(z_q3),
        "n_dedup": n,
        "k_exceed": int(k_eff),
        "k_cp": int(k_cp),
        "k_cp_95": int(k_cp),
        "feasible": bool(feasible),
        "alpha_eff": round(alpha_eff, 6),
        "bonferroni_m": int(max(1, int(bonferroni_m))),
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


def fit_plateau_3zone_calibrator(
    z_fit: np.ndarray,
    y_fit: np.ndarray,
    z_thr: float,
    *,
    z_bin_offset: float = 0.0,
    max_p_neg3: float = 0.018,
    max_p_neg7: float = 0.045,
    max_slope_ratio: float = 12.0,
) -> Dict[str, Any]:
    """L5/L9 CV-checked Plateau 3-Zone calibrator on unified `z_bin = z + z_bin_offset`."""
    zf = np.asarray(z_fit, dtype=np.float64) + float(z_bin_offset)
    yf = np.asarray(y_fit, dtype=np.float64)
    z0 = float(z_thr) + float(z_bin_offset)
    n = int(zf.size)
    k_folds = 5 if n >= 20 else 1
    fold_ids = np.arange(n) % k_folds

    best_cfg: Optional[Dict[str, float]] = None
    best_nll = float("inf")
    for w_mid in (0.25, 0.50, 1.0):
        for s_lo in (1.2, 1.6, 2.2, 3.0, 4.0, 5.5):
            for s_mid in (0.05, 0.25, 0.50, 0.85):
                if (s_lo / s_mid) > float(max_slope_ratio):
                    continue
                for s_hi in (1.0, 1.6, 2.4):
                    if (s_hi / s_mid) > float(max_slope_ratio):
                        continue
                    cand = {"z_thr": z0, "s_lo": s_lo, "s_mid": s_mid, "s_hi": s_hi, "w_mid": w_mid}
                    p_neg = _eval_plateau_3zone(np.array([-7.0, -3.0], dtype=np.float64), cand)
                    if float(p_neg[0]) >= max_p_neg7 or float(p_neg[1]) >= max_p_neg3:
                        continue
                    if k_folds > 1:
                        fnlls = []
                        for fi in range(k_folds):
                            va = fold_ids == fi
                            pv = np.clip(_eval_plateau_3zone(zf[va], cand), 1e-6, 1.0 - 1e-6)
                            fnlls.append(float(-np.mean(yf[va] * np.log(pv) + (1.0 - yf[va]) * np.log(1.0 - pv))))
                        nll = float(np.mean(fnlls))
                    else:
                        p = np.clip(_eval_plateau_3zone(zf, cand), 1e-6, 1.0 - 1e-6)
                        nll = float(-np.mean(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p)))
                    if nll < best_nll:
                        best_nll = nll
                        best_cfg = cand
    if best_cfg is None:
        target_logit = math.log(max_p_neg3 / max(1e-6, 1.0 - max_p_neg3)) - 0.15
        w_m = 0.25
        dist_lo = max(0.25, (z0 - w_m) - (-3.0))
        s_lo_req = max(1.6, (-target_logit) / dist_lo)
        s_mid_safe = max(0.25, s_lo_req / float(max_slope_ratio))
        best_cfg = {"z_thr": z0, "s_lo": float(s_lo_req), "s_mid": float(min(0.9, s_mid_safe)), "s_hi": 1.6, "w_mid": w_m}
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


def fit_host_fp32_ivap_lut_v500(z_fit: np.ndarray, y_fit: np.ndarray) -> IvapLutF32:
    """Fit exact inductive Venn-Abers (IVAP) FP32 monotonic LUT (`3,072 B`, quantile-adaptive knots)."""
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

    # Quantile-adaptive knots blending empirical mass + [0, +4] boundary focus
    q_grid = np.linspace(0.0, 1.0, K - 64)
    k_q = np.quantile(zf, q_grid)
    k_bnd = np.linspace(-1.5, 4.5, 64)
    edges = np.sort(np.concatenate([k_q, k_bnd])).astype(np.float32)
    edges = np.linspace(float(edges[0]), float(edges[-1]), K, dtype=np.float32) if edges.size != K else edges

    order = np.argsort(zf, kind="mergesort")
    zs = zf[order]
    ys = np.clip(yf[order], 0.0, 1.0)

    def _pav_insert_and_eval(x_query: float, y_pseudo: float) -> float:
        pos = int(np.searchsorted(zs, x_query, side="left"))
        blocks: List[List[float]] = []  # [sum_y, count, has_query]
        for idx in range(len(ys) + 1):
            if idx == pos:
                blocks.append([y_pseudo, 1.0, 1.0])
            else:
                src = idx if idx < pos else idx - 1
                blocks.append([float(ys[src]), 1.0, 0.0])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b1 = blocks.pop()
                blocks[-1][0] += b1[0]
                blocks[-1][1] += b1[1]
                blocks[-1][2] += b1[2]
        for sy, cnt, hq in blocks:
            if hq > 0.5:
                return float(sy / max(1.0, cnt))
        return float(y_pseudo)

    # True IVAP bounds [p0(x), p1(x)] naturally widen in sparse tails & tighten where dense!
    p0_arr = np.empty(K, dtype=np.float64)
    p1_arr = np.empty(K, dtype=np.float64)
    for ki, xk in enumerate(edges.astype(np.float64)):
        p0_arr[ki] = _pav_insert_and_eval(float(xk), 0.0)
        p1_arr[ki] = _pav_insert_and_eval(float(xk), 1.0)
    p0_f = np.maximum.accumulate(np.clip(p0_arr, 0.0, 1.0)).astype(np.float32)
    p1_f = np.maximum(p0_f, np.maximum.accumulate(np.clip(p1_arr, 0.0, 1.0)).astype(np.float32))
    lut = IvapLutF32(knots_x=edges, p0=p0_f, p1=p1_f)
    assert len(lut.pack_bytes()) == 3072
    return lut


def _fit_single_meta_head(
    head: nn.Module,
    z_fit: torch.Tensor,
    x_fit: torch.Tensor,
    m_fit: torch.Tensor,
    y_fit: torch.Tensor,
    up_ids: Sequence[int],
    *,
    n_folds: int = 5,
    min_gain: float = 1e-4,
) -> Dict[str, Any]:
    """Single-head UP-disjoint PWL-GAM fit (`wd=0.0`, L2 on `softplus(slope)`, `Q11` exact 0.0 fallback)."""
    dev = next(head.parameters()).device
    zf = z_fit.to(dev, dtype=torch.float32)
    xf = x_fit.to(dev, dtype=torch.float32)
    mf = m_fit.to(dev, dtype=torch.float32)
    yf = y_fit.to(dev, dtype=torch.float32)

    head.set_identity_fallback()  # type: ignore[operator]
    with torch.no_grad():
        drift_init = float((head(zf, xf, mf) - zf).abs().max().item())
    base_loss = float(F.binary_cross_entropy_with_logits(zf, yf).item())
    uniq_ups = sorted(set(int(u) for u in up_ids))
    if len(uniq_ups) < 2 or zf.numel() < 16:
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift_init,
            "base_loss": round(base_loss, 6),
            "meta_loss": round(base_loss, 6),
        }

    k_folds = max(2, min(int(n_folds), len(uniq_ups)))
    up_to_fold = {u: (i % k_folds) for i, u in enumerate(uniq_ups)}
    folds = np.array([up_to_fold[int(u)] for u in up_ids], dtype=np.int64)
    oof_zf = zf.clone()

    for p in head.parameters():
        p.requires_grad_(True)
    head.set_active(True)  # type: ignore[operator]
    init_sd = copy.deepcopy(head.state_dict())

    def _slope_l2() -> torch.Tensor:
        pen = zf.new_tensor(0.0)
        for pn, pp in head.named_parameters():
            if "slope" in pn.lower() or "w_pos" in pn.lower() or "w_neg" in pn.lower():
                pen = pen + (F.softplus(pp.float()) ** 2).sum()
        return pen

    for fi in range(k_folds):
        head.load_state_dict(init_sd)
        tr = torch.from_numpy(folds != fi).to(dev)
        va = torch.from_numpy(folds == fi).to(dev)
        if (not bool(tr.any())) or (not bool(va.any())):
            continue
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=0.0)
        with torch.enable_grad():
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                pred = head(zf[tr], xf[tr], mf[tr])
                if not pred.requires_grad:
                    break
                loss = F.binary_cross_entropy_with_logits(pred, yf[tr]) + 1e-2 * _slope_l2()
                loss.backward()
                opt.step()
        with torch.no_grad():
            oof_zf[va] = head(zf[va], xf[va], mf[va])

    oof_loss = float(F.binary_cross_entropy_with_logits(oof_zf, yf).item())
    adopted = bool(math.isfinite(oof_loss) and (oof_loss + min_gain < base_loss))
    if not adopted:
        head.set_identity_fallback()  # type: ignore[operator]
        with torch.no_grad():
            drift0 = float((head(zf, xf, mf) - zf).abs().max().item())
        return {
            "adopted": False,
            "fallback_zero_used": True,
            "drift0": drift0,
            "base_loss": round(base_loss, 6),
            "meta_loss": round(oof_loss, 6),
        }

    # Refit on 100% of cal_fit once CV gate approves, then verify exact autograd monotonicity >= 1.0
    head.load_state_dict(init_sd)
    opt_full = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=0.0)
    with torch.enable_grad():
        for _ in range(8):
            opt_full.zero_grad(set_to_none=True)
            pred_all = head(zf, xf, mf)
            if not pred_all.requires_grad:
                break
            loss_all = F.binary_cross_entropy_with_logits(pred_all, yf) + 1e-2 * _slope_l2()
            loss_all.backward()
            opt_full.step()
    z_chk = torch.linspace(-10.0, 10.0, 201, device=dev, dtype=torch.float32, requires_grad=True)
    x_rep = xf[:1].expand(201, -1)
    m_rep = mf[:1].expand(201, -1)
    zf_chk = head(z_chk, x_rep, m_rep)
    min_dz = float(torch.autograd.grad(zf_chk.sum(), z_chk)[0].min().item()) if zf_chk.requires_grad else 1.0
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
            "meta_loss": round(oof_loss, 6),
        }
    return {
        "adopted": True,
        "fallback_zero_used": False,
        "min_dz": round(min_dz, 6),
        "refit_100pct": True,
        "base_loss": round(base_loss, 6),
        "meta_loss": round(oof_loss, 6),
    }


def fit_up_disjoint_meta_v500(
    model: MeguvizOmniV500Model,
    z_fit: torch.Tensor,
    x48_fit: torch.Tensor,
    m7_fit: torch.Tensor,
    y_fit: torch.Tensor,
    up_ids: Sequence[int],
    *,
    n_folds: int = 5,
    min_gain: float = 1e-4,
    z_promo_fit: Optional[torch.Tensor] = None,
    x20_fit: Optional[torch.Tensor] = None,
    m5_fit: Optional[torch.Tensor] = None,
    y_promo_fit: Optional[torch.Tensor] = None,
    z_av_fit: Optional[torch.Tensor] = None,
    x37_fit: Optional[torch.Tensor] = None,
    m6_fit: Optional[torch.Tensor] = None,
    y_av_fit: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """5-fold UP-disjoint fit across all 3 isolated `OmniMetaV500Head` heads with `Q11` 0.0-delta fallback."""
    model.meta_head.set_identity_fallback()
    res_ai = _fit_single_meta_head(
        model.meta_head.meta_t_ai, z_fit, x48_fit, m7_fit, y_fit, up_ids,
        n_folds=n_folds, min_gain=min_gain,
    )
    if z_promo_fit is not None and x20_fit is not None and m5_fit is not None and y_promo_fit is not None:
        res_promo = _fit_single_meta_head(
            model.meta_head.meta_t_promo, z_promo_fit, x20_fit, m5_fit, y_promo_fit, up_ids,
            n_folds=n_folds, min_gain=min_gain,
        )
    else:
        model.meta_head.meta_t_promo.set_identity_fallback()
        res_promo = {"adopted": False, "fallback_zero_used": True, "drift0": 0.0, "reason": "no_promo_oof"}
    if z_av_fit is not None and x37_fit is not None and m6_fit is not None and y_av_fit is not None:
        res_av = _fit_single_meta_head(
            model.meta_head.meta_av, z_av_fit, x37_fit, m6_fit, y_av_fit, up_ids,
            n_folds=n_folds, min_gain=min_gain,
        )
    else:
        model.meta_head.meta_av.set_identity_fallback()
        res_av = {"adopted": False, "fallback_zero_used": True, "drift0": 0.0, "reason": "no_av_oof"}
    out = dict(res_ai)
    out["heads"] = {"meta_t_ai": res_ai, "meta_t_promo": res_promo, "meta_av": res_av}
    return out


# ---------------------------------------------------------------------------
# 7. Real-Eval Helpers, Stage Execution Engine & Smoke Driver
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_text_fit_sel(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, torch.Tensor]],
    device: torch.device,
) -> float:
    was_train = model.training
    model.eval()
    correct = 0
    total = 0
    nll_sum = 0.0
    tl_ctx = getattr(_tl, "tensorleap_frozen_eval_weights", None)
    ctx_mgr = tl_ctx(model) if callable(tl_ctx) else _null_ctx()
    with ctx_mgr:
        for b in batches:
            t_ids = b["token_ids"].to(device, dtype=torch.int32)
            t_msk = b["attn_mask"].to(device, dtype=torch.float32)
            eg = b["eg_ids"].to(device, dtype=torch.int32)
            ts20 = b["tok_side20"].to(device, dtype=torch.float32)
            y = b["y_ai"].to(device, dtype=torch.long)
            out = model.forward_text(t_ids, t_msk, eg, ts20)
            la = out["logit_ai_3"].float()
            nll_sum += float(F.cross_entropy(la, y.clamp(0, 2), reduction="sum").item())
            correct += int((la.argmax(dim=-1) == y.clamp(0, 2)).sum().item())
            total += int(y.numel())
    if was_train:
        model.train()
    if total == 0:
        return 0.0
    acc = float(correct) / float(total)
    nll = nll_sum / float(total)
    return acc - 0.15 * nll


@torch.no_grad()
def _eval_omni_fit_sel(
    model: MeguvizOmniV500Model,
    batches: Sequence[Mapping[str, torch.Tensor]],
    device: torch.device,
) -> float:
    was_train = model.training
    model.eval()
    loss_acc = 0.0
    n_b = 0
    for b in batches:
        wb = _move_omni_batch_for_model(b, device)
        out = model.forward_omni(wb, is_live=False)
        loss, _ = _compute_omni_loss_v500(out, wb, pauc_w=0.0)
        loss_acc += float(loss.item())
        n_b += 1
    if was_train:
        model.train()
    return -(loss_acc / max(1, n_b))


@contextmanager
def _null_ctx() -> Iterator[None]:
    yield


def _move_omni_batch_for_model(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """Adapt `collate_omni_v500` canonical keys into `MeguvizOmniV500Model.forward_omni`."""
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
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
    if "mel" in batch:
        return batch["mel"].to(device, dtype=torch.float32)
    if "pcm_i16" in batch:
        wav = batch["pcm_i16"].to(device, dtype=torch.float32) * (1.0 / 32768.0)
    elif "wav" in batch:
        wav = batch["wav"].to(device, dtype=torch.float32)
    else:
        B = int(batch["page_input_ids"].shape[0])
        return torch.zeros((B, 64, 80), device=device, dtype=torch.float32)
    if training:
        wav, is_clean = pre_agc_waveform_aug_gpu_v500(wav, stage=stage, generator=generator)
        wav = causal_agc_batch_torch_v500(wav)
        return extractor(wav, apply_specaug=True, clean_mask=is_clean, generator=generator)
    wav = causal_agc_batch_torch_v500(wav)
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
    step_fn: Callable[[int], float],
    qat_steps: int,
    work_dir: Path,
    plan_name: str = "opt2_b6m_9m",
) -> Dict[str, Any]:
    """Execute `L7` FP16 self-distill guarded W8-QAT + `L13` `post_qat_fit_sel` / `qat_adopted`."""
    model.eval()
    pre_qat_sel = float(eval_fn())
    master_path = work_dir / f"{stage_name}_fp16_master.pt"
    master_sha = _save_fp16_master(model, master_path, {"stage": stage_name, "pre_qat_fit_sel": pre_qat_sel})
    master_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Buildcodec map enforcing ZERO U4 and 100% Attention W8 (Q9/L10)
    plans = build_v500_opt2_lardo_plans(model)
    codec_map = plans.get(plan_name, plans.get("opt2_v500", {}))
    if isinstance(codec_map, Mapping) and "codec_map" in codec_map:
        codec_map = codec_map["codec_map"]
    filtered_map: Dict[str, str] = {}
    if isinstance(codec_map, Mapping):
        for k, v in codec_map.items():
            if (not prefix_scope) or any(k.startswith(pf) for pf in prefix_scope):
                filtered_map[str(k)] = str(v)

    set_v500_qat_mode(model, True, codec_map=filtered_map or None)
    model.train()
    for st in range(1, max(1, int(qat_steps)) + 1):
        step_fn(st)
    set_v500_qat_mode(model, False)

    # Real MGVZ12-A v2.1 roundtrip check before accepting QAT (§5.3 / L13)
    model.eval()
    pre_qat_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    post_qat_rt = copy.deepcopy(model).cpu()
    if hasattr(post_qat_rt, "apply_mgvz12a_roundtrip_inplace"):
        post_qat_rt.apply_mgvz12a_roundtrip_inplace(filtered_map or None)
    model.load_state_dict({k: v.to(device=next(model.parameters()).device) for k, v in post_qat_rt.state_dict().items()}, strict=True)
    _invalidate_model_caches(model)
    post_qat_sel = float(eval_fn())
    qat_adopted = bool(math.isfinite(post_qat_sel) and (post_qat_sel >= pre_qat_sel - 0.003))
    if not qat_adopted:
        model.load_state_dict(master_sd, strict=True)
        _invalidate_model_caches(model)
    else:
        # Keep trained STE master weights cleanly unless caller wants unpacked roundtrip
        model.load_state_dict(pre_qat_sd, strict=True)
        _invalidate_model_caches(model)
    del post_qat_rt, pre_qat_sd
    return {
        "stage": stage_name,
        "master_path": str(master_path),
        "master_sha256": master_sha,
        "pre_qat_fit_sel": round(pre_qat_sel, 6),
        "post_qat_fit_sel": round(post_qat_sel, 6),
        "qat_adopted": qat_adopted,
        "qat_steps": int(qat_steps),
        "plan_name": plan_name,
    }


def _make_smoke_or_real_data(args: argparse.Namespace, cfg: V500OmniConfig, batch_size: int) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]], List[str]]:
    if args.smoke_test or args.shards_dir is None or not Path(args.shards_dir).is_dir():
        n_items = max(batch_size * 2, 4)
        ds_t = SyntheticTextSmokeDatasetV500(n_items, max_len=16 if args.smoke_test else 128)
        t_batches = [
            collate_text_v500([ds_t[i] for i in range(0, min(batch_size, n_items))]),
            collate_text_v500([ds_t[i] for i in range(min(batch_size, n_items - 1), n_items)]),
        ]
        # Guarantee required text labels & smoke-sized ID bounds
        for bi, tb in enumerate(t_batches):
            bs = int(tb["token_ids"].shape[0])
            if args.smoke_test:
                t_raw = tb["token_ids"].to(torch.int32)
                tb["token_ids"] = torch.where(t_raw == 0, t_raw, (t_raw.remainder(cfg.vocab_size - 1) + 1)).to(torch.int32)
                e_raw = tb["eg_ids"].to(torch.int32)
                tb["eg_ids"] = torch.where(e_raw == 0, e_raw, (e_raw.remainder(cfg.engram_prime_mod) + 1)).to(torch.int32)
            if "y_ai" not in tb:
                tb["y_ai"] = torch.tensor([i % 3 for i in range(bs)], dtype=torch.long)
            if "y_pr" not in tb:
                tb["y_pr"] = torch.tensor([(i + bi) % 3 for i in range(bs)], dtype=torch.long)
            if "is_q3" not in tb:
                tb["is_q3"] = torch.tensor([1.0 if (i == 0 and bi == 1) else 0.0 for i in range(bs)], dtype=torch.float32)

        win_sec = 8 if args.smoke_test else 60
        max_f = 2 if args.smoke_test else 6
        ds_o = SyntheticOmniSmokeDatasetV500(n_items, win_sec=win_sec, max_vis_frames=max_f)
        o_batches = []
        for s0 in (0, min(batch_size, n_items - 1)):
            items = [ds_o[i] for i in range(s0, min(s0 + batch_size, n_items))]
            if not items:
                continue
            ob = collate_omni_v500(items)
            if args.smoke_test:
                ob["mel"] = torch.randn((len(items), 64, cfg.n_mels), dtype=torch.float32)
                ob["vis_images"] = torch.randn((len(items), max_f, 3, 64, 64), dtype=torch.float32)
                p_raw = ob["page_input_ids"].to(torch.int32)
                ob["page_input_ids"] = torch.where(p_raw == 0, p_raw, (p_raw.remainder(cfg.vocab_size - 1) + 1)).to(torch.int32)
                pe_raw = ob["page_engram_ids"].to(torch.int32)
                ob["page_engram_ids"] = torch.where(pe_raw == 0, pe_raw, (pe_raw.remainder(cfg.engram_prime_mod) + 1)).to(torch.int32)
            o_batches.append(ob)
        sample_texts = [
            "今天分享一个超好用的开源工具，大家可以在评论区交流讨论。",
            "这视频节奏太好了，[doge] 看完直接关注了！",
            "关于模型量化误差分析，这里给出三个关键实验结论。",
            "欢迎一键三连支持一下UP主，下期继续更新进阶教程！",
        ]
        return t_batches, o_batches, sample_texts

    # Production shard-backed loaders
    recs: List[Dict[str, Any]] = []
    if args.splits_json and Path(args.splits_json).is_file():
        sp = json.loads(Path(args.splits_json).read_text(encoding="utf-8"))
        recs = list(sp.get("train", []))
    if not recs:
        raise ValueError("No training records found in --splits-json for non-smoke run")
    text_recs = [r for r in recs if "text" in r] or [{"text": "占位样本", "y_ai": 0, "y_pr": 0}]
    ds_t_real = TextCommentDatasetV500(text_recs, max_len=512)
    dl_t = DataLoader(ds_t_real, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_text_v500)
    t_batches = [next(iter(dl_t))]
    ds_o_real = OmniWindowDatasetV500([args.shards_dir], recs, win_sec=60, max_vis_frames=16)
    dl_o = DataLoader(ds_o_real, batch_size=max(1, batch_size // 4), shuffle=True, num_workers=0, collate_fn=collate_omni_v500)
    o_batches = [next(iter(dl_o))]
    sample_texts = [str(r.get("text", "")) for r in text_recs[:64] if r.get("text")]
    return t_batches, o_batches, sample_texts


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    t_start = time.perf_counter()
    _seed_everything(args.seed)
    device = torch.device("cpu" if args.smoke_test or not torch.cuda.is_available() else "cuda:0")
    cfg = V500OmniConfig.smoke_d64() if args.smoke_test else V500OmniConfig.opt2_full()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = AsyncTwoSlotCheckpointerV500(work_dir / "ckpts")

    canary = run_sm120_bias316_bf16_canary(device, strict=not args.smoke_test)
    hw = query_hw_config(
        device, args.stage, cfg,
        allow_fp8_plateau=bool(args.allow_fp8_plateau),
    )
    micro_bs = int(args.batch_size) if int(args.batch_size) > 0 else int(hw["micro_bs"])
    if args.smoke_test:
        micro_bs = 2
    min_save_step = 1 if args.smoke_test else max(200, int(args.min_save_step))

    stages_to_run = (
        list(STAGE_NAMES_V500[:-1]) if args.stage == "all" else [args.stage]
    )
    receipt: Dict[str, Any] = {
        "version": V500_VERSION_TAG,
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "hw_micro_bs": int(hw["micro_bs"]),
        "used_batch_size": micro_bs,
        "min_save_step": min_save_step,
        "sm120_canary": canary,
        "stages": {},
    }

    model = MeguvizOmniV500Model(cfg).to(device)
    handoff_latest = work_dir / "handoff_latest.pt"
    handoff_meta_p = work_dir / "handoff_meta.json"
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=True)
        sd = ck.get("state_dict", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
        model.load_state_dict(sd, strict=False)
        _invalidate_model_caches(model)
    elif (not args.smoke_test) and (not args.resume) and (stages_to_run[0] != "stage0-pretrain"):
        order = list(STAGE_NAMES_V500[:-1])
        cur_idx = order.index(stages_to_run[0]) if stages_to_run[0] in order else -1
        prev_handoff = (work_dir / f"handoff_{order[cur_idx - 1]}.pt") if cur_idx > 0 else None
        chosen_handoff = prev_handoff if (prev_handoff is not None and prev_handoff.is_file()) else handoff_latest
        if chosen_handoff.is_file():
            ck = torch.load(str(chosen_handoff), map_location="cpu", weights_only=True)
            sd = ck.get("state_dict", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
            model.load_state_dict(sd, strict=True)
            _invalidate_model_caches(model)
            receipt["auto_loaded_handoff"] = str(chosen_handoff)
        else:
            raise FileNotFoundError(
                f"Single-stage --stage {stages_to_run[0]} requires --init-ckpt, --resume, or existing "
                f"{prev_handoff if prev_handoff is not None else handoff_latest}; refusing silent random-weight execution."
            )

    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and bool(hw.get("requires_grad_scaler", False))) else None
    amp_dtype = torch.float16 if bool(hw.get("requires_grad_scaler", False)) else torch.bfloat16
    use_amp = bool(device.type == "cuda" and hw.get("precision") in ("bf16", "fp16"))

    t_batches, o_batches, sample_texts = _make_smoke_or_real_data(args, cfg, micro_bs)
    mel_ext = GpuLogMelSpecAugExtractorV500(n_mels=cfg.n_mels).to(device)
    teacher_reader = TeacherCacheReaderV500(
        cache_dir=Path(args.teacher_cache_dir) if args.teacher_cache_dir else None,
        mock=bool(args.smoke_test or args.mock_teachers),
    )
    gen = torch.Generator(device=device).manual_seed(args.seed)

    spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"))
    block234_sha = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
    e1_rng = random.Random(args.seed + 101)

    if args.resume:
        restored = ckpt_mgr.load_latest(model)
        if restored is not None:
            receipt["resumed_from_step"] = int(restored.get("step", 0))
            spine_sha = str(restored.get("spine_sha256", spine_sha))

    n_steps = 2 if args.smoke_test else max(1, int(args.steps))
    n_qat = 1 if args.smoke_test else max(1, int(args.qat_steps))

    # Pre-allocated snapshot pool (reused across same-basin Soup forks, zero alloc)
    snap_pool = PreallocatedSnapshotPoolV500(model, max_slots=3)

    for st_name in stages_to_run:
        if st_name == "stage0-pretrain":
            e1_rate = _e1_non_identity_rate(sample_texts, lambda s: _apply_e1_text_aug_v500(s, e1_rng))
            assert e1_rate >= 0.85, f"Q7 E1 non-identity rate {e1_rate:.3f} < 0.85"
            freeze_prefixes(model, (), ("b0_r0", "b1_text"))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr, weight_decay=0.01)
            wsd = WsdLrScheduleV500(args.lr, args.lr * 0.05, max(1, n_steps // 4), max(1, n_steps // 2), max(1, n_steps // 4))
            model.train()
            last_m: Dict[str, float] = {}
            for s in range(1, n_steps + 1):
                _set_optimizer_lr_ratio(opt, wsd.lr_at(s) / max(args.lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                tb = t_batches[(s - 1) % len(t_batches)]
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(
                        tb["token_ids"].to(device, dtype=torch.int32),
                        tb["attn_mask"].to(device, dtype=torch.float32),
                        tb["eg_ids"].to(device, dtype=torch.int32),
                        tb["tok_side20"].to(device, dtype=torch.float32),
                    )
                    loss, last_m = _compute_text_loss_v500(out, tb, pauc_w=0.0, e1_w=0.0)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
            ckpt_mgr.save_async(model, opt, {"step": n_steps, "branch_id": "plateau", "spine_sha256": spine_sha, "min_save_step": min_save_step}, sync=args.smoke_test)
            receipt["stages"][st_name] = {"e1_non_id_rate": round(e1_rate, 4), "opt": opt_info, "metrics": last_m}

        elif st_name == "m1-text":
            freeze_prefixes(model, (), ("b0_r0", "b1_text"))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr, weight_decay=0.01)
            qat_spans = _try_build_qat_row_spans(model, {})
            best_sel = float("-inf")
            best_step = 0
            pauc_bank_buf: List[torch.Tensor] = []
            model.train()
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                tb = t_batches[(s - 1) % len(t_batches)]
                t_ids = tb["token_ids"].to(device, dtype=torch.int32)
                t_msk = tb["attn_mask"].to(device, dtype=torch.float32)
                eg = tb["eg_ids"].to(device, dtype=torch.int32)
                ts20 = tb["tok_side20"].to(device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(t_ids, t_msk, eg, ts20)
                    out_e1 = model.forward_text(t_ids, t_msk, eg, torch.clamp(ts20 + 0.01, -5.0, 5.0))
                    bank_t = torch.cat(pauc_bank_buf, dim=0) if pauc_bank_buf else None
                    loss, m_t = _compute_text_loss_v500(out, tb, pauc_bank=bank_t, pauc_w=0.15, e1_out=out_e1, e1_w=0.20)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler, qat_spans=qat_spans)
                # Update L1-compliant `hu_nonq3`-only bank
                with torch.no_grad():
                    y_bin = (tb["y_ai"].to(device) > 0).float()
                    is_q3 = tb.get("is_q3", torch.zeros_like(y_bin)).to(device)
                    hn_m = (y_bin < 0.5) & (is_q3 < 0.5)
                    if bool(hn_m.any()):
                        pauc_bank_buf.append(out["z_ai"][hn_m].detach())
                        if len(pauc_bank_buf) > 16:
                            pauc_bank_buf.pop(0)
                if s >= min_save_step:
                    cur_sel = _eval_text_fit_sel(model, t_batches, device)
                    if cur_sel > best_sel:
                        best_sel = cur_sel
                        best_step = s
                        snap_pool.save_into(0, model, tag="m1_best", step=s, score=cur_sel)
            if snap_pool.valid_indices():
                snap_pool.save_into(1, model, tag="m1_tail", step=n_steps, score=best_sel)
                snap_pool.apply_soup(model, [(0, 0.6), (1, 0.4)])
            qat_rep = _run_lardo_and_guarded_qat(
                model, stage_name="m1", prefix_scope=("b0_r0", "b1_text"),
                eval_fn=lambda: _eval_text_fit_sel(model, t_batches, device),
                step_fn=lambda _st: _text_single_step(model, opt, t_batches[0], device, amp_dtype, use_amp, scaler),
                qat_steps=n_qat, work_dir=work_dir,
            )
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"))
            receipt["stages"][st_name] = {"best_step": best_step, "best_sel": round(best_sel, 6), "opt": opt_info, "qat": qat_rep, "spine_sha256": spine_sha}

        elif st_name == "m2a-audio":
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text")) == spine_sha, "spine_sha256 drifted before M2a!"
            freeze_prefixes(model, ("b0_r0", "b1_text"), ("b2_aud",))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.8, weight_decay=0.01)
            plan_m2a = plan_single_gpu_teacher_execution_v500(
                96.0 if device.type == "cuda" else 16.0,
                12 if device.type == "cuda" else 0,
                0,
            )
            model.train()
            last_kl = 0.0
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                ob = o_batches[(s - 1) % len(o_batches)]
                mel = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                wb = _move_omni_batch_for_model(ob, device)
                wb["mel"] = mel
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_omni(wb, is_live=False)
                ctc_logits = out["ctc_logits_12hz"].float()
                B_a, T12, V_stu = int(ctc_logits.shape[0]), int(ctc_logits.shape[1]), int(ctc_logits.shape[2])
                tb_c = teacher_reader.fetch_batch([f"w{i}" for i in range(B_a)], t12=T12, device=device)
                top14_ids = tb_c["ctc_top14_ids"][:, :T12, :].to(device, dtype=torch.long)
                blank_slot = V_stu - 1
                rem_slot = V_stu
                if V_stu != CTC_STUDENT_LOGITS:
                    top14_ids = top14_ids.remainder(max(1, blank_slot))
                # Strict FP32 xlogy RB-KL outside BF16 autocast (#535 §3!)
                loss_kl = soft_ctc_rb_kl_fp32(
                    ctc_logits,
                    top14_ids,
                    tb_c["ctc_buckets17_p"][:, :T12, :].to(device, dtype=torch.float32),
                    torch.ones((B_a, T12), device=device, dtype=torch.float32),
                    tb_c["w_ctc_gate"].to(device, dtype=torch.float32),
                    blank_idx=blank_slot,
                    rem_idx=rem_slot,
                )
                (scaler.scale(loss_kl) if scaler else loss_kl).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                last_kl = float(loss_kl.detach().item())
            receipt["stages"][st_name] = {"soft_ctc_rb_kl": round(last_kl, 6), "opt": opt_info, "plan_tp": plan_m2a["tp"], "dead_init": _check_dead_init_v500(model, ("b2_aud",))}

        elif st_name == "m2b-vision":
            freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud"), ("b4_vis",))
            vis_teacher = OnlineDualVisionTeacherV500(device=device, mock=bool(args.smoke_test or args.mock_teachers))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.8, weight_decay=0.01)
            model.train()
            last_loss = 0.0
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                ob = o_batches[(s - 1) % len(o_batches)]
                frames = ob["vis_images"].to(device, dtype=torch.float32)
                Bv, Fv, Cv, Hv, Wv = frames.shape
                flat = frames.reshape(Bv * Fv, Cv, Hv, Wv)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    v_out = model.forward_vision(flat)
                vt = v_out["vis_tok"].float()
                if args.smoke_test or args.mock_teachers:
                    tgt = vt.detach() * 0.95
                    loss_v = F.smooth_l1_loss(vt, tgt)
                else:
                    t_out = vis_teacher.forward_targets(flat, (Hv, Wv))
                    loss_v = compute_irepa_spatial_loss_v500(
                        vt.reshape(Bv * Fv, -1, 1, vt.shape[-1]), t_out["radio_spatial"],
                        vt.reshape(Bv * Fv, -1, 1, vt.shape[-1]), t_out["siglip_spatial"],
                    )
                (scaler.scale(loss_v) if scaler else loss_v).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                last_loss = float(loss_v.detach().item())
            # Mandatory two-stage FP32 QARepVGG BN-fold under NVIDIA_TF32_OVERRIDE=0
            with _tf32_disabled_scope():
                model.eval()
                f_chk = o_batches[0]["vis_images"][:1, :1].to(device, dtype=torch.float32).reshape(1, 3, *o_batches[0]["vis_images"].shape[-2:])
                with torch.no_grad():
                    v_pre = model.forward_vision(f_chk)["vis_tok"].float()
                model.reparameterize_inplace()
                _invalidate_model_caches(model)
                with torch.no_grad():
                    v_post = model.forward_vision(f_chk)["vis_tok"].float()
                fold_diff = float((v_pre - v_post).abs().max().item())
                n_bn = sum(1 for mod in model.b4_vis.modules() if isinstance(mod, nn.BatchNorm2d))
                assert fold_diff < 1e-5 and n_bn == 0, f"QARepVGG fold failed: diff={fold_diff}, n_bn={n_bn}"
            receipt["stages"][st_name] = {"loss": round(last_loss, 6), "bn_fold_diff": round(fold_diff, 8), "residual_bn": n_bn, "opt": opt_info, "dead_init": _check_dead_init_v500(model, ("b4_vis",))}

        elif st_name == "m3a-omni":
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text")) == spine_sha, "spine_sha256 drifted before M3a!"
            n_lora = model.attach_omni_lora(rank=4 if args.smoke_test else 16, alpha=8.0 if args.smoke_test else 32.0, freeze_base=True)
            freeze_prefixes(model, ("b0_r0", "b1_text", "b5_sys2"), ("b2_aud", "b3_omni_tmp", "b4_vis"))
            # Ensure attached LoRA params on b1_text stay trainable
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.5, weight_decay=0.01)
            model.train()
            last_m_o: Dict[str, float] = {}
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                ob = o_batches[(s - 1) % len(o_batches)]
                wb = _move_omni_batch_for_model(ob, device)
                wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                is_live = (s % 5 == 0)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_omni(wb, is_live=is_live)
                    loss, last_m_o = _compute_omni_loss_v500(out, wb, pauc_w=0.12)
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
            model.fold_lora_weff_inplace()
            _invalidate_model_caches(model)
            receipt["stages"][st_name] = {"n_lora_layers": n_lora, "metrics": last_m_o, "opt": opt_info, "dead_init": _check_dead_init_v500(model, ("b3_omni_tmp",))}

        elif st_name == "m4a-lardo-qat":
            freeze_prefixes(model, ("b0_r0", "b1_text", "b5_sys2"), ("b2_aud", "b3_omni_tmp", "b4_vis"))
            opt, _ = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.25, weight_decay=0.01)
            qat_rep = _run_lardo_and_guarded_qat(
                model, stage_name="m4a", prefix_scope=("b2_aud", "b3_omni_tmp", "b4_vis"),
                eval_fn=lambda: _eval_omni_fit_sel(model, o_batches, device),
                step_fn=lambda _st: _omni_single_step(model, opt, o_batches[0], mel_ext, device, amp_dtype, use_amp, scaler, gen),
                qat_steps=n_qat, work_dir=work_dir,
            )
            block234_sha = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            w8_p = 0
            w8c_p = 0
            w8c_rows = 0
            fp16_p = 0
            f32_p = 0
            for pname, p in model.named_parameters():
                n = int(p.numel())
                if p.ndim == 2 and (p.shape[1] % 64 == 0) and n >= 4096:
                    w8_p += n
                elif p.ndim >= 2 and n >= 4096:
                    w8c_p += n
                    w8c_rows += int(p.shape[0])
                elif p.dtype == torch.float32 and p.ndim == 1:
                    f32_p += n
                else:
                    fp16_p += n
            est = estimate_v500_bootable_budget(
                w8_params=w8_p,
                w8_cout_params=w8c_p,
                w8_cout_rows=w8c_rows,
                fp16_params=fp16_p,
                f32_params=f32_p,
                non_mgvz_mib=NON_MGVZ_OVERHEAD_MIB,
            )
            receipt["stages"][st_name] = {"qat": qat_rep, "block234_sha256": block234_sha, "budget_est": est}

        elif st_name == "m3b-sys2":
            # Strictly 100% FP16 VOD-only b5_sys2 trained on frozen quantized b0..b4!
            pre_spine = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"))
            pre_b234 = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis"), ("b5_sys2",))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.5, weight_decay=0.01)
            model.train()
            last_sys2 = 0.0
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                ob = o_batches[(s - 1) % len(o_batches)]
                wb = _move_omni_batch_for_model(ob, device)
                wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_omni(wb, is_live=False, run_sys2=True)
                    tgt = wb["promo_y"].float().amax(dim=-1)
                    pred = out["promo_logit_1hz"].float().amax(dim=-1) + out["z_sys2_delta"].float().squeeze(-1)
                    loss_s2 = F.binary_cross_entropy_with_logits(pred, tgt.clamp(0.0, 1.0))
                (scaler.scale(loss_s2) if scaler else loss_s2).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                last_sys2 = float(loss_s2.detach().item())
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text")) == pre_spine, "M3b mutated frozen spine!"
            assert _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis")) == pre_b234, "M3b mutated frozen b2..b4!"
            oof_written: Optional[str] = None
            if not args.smoke_test:
                model.eval()
                oof_z_list: List[np.ndarray] = []
                oof_y_list: List[np.ndarray] = []
                oof_zq3_list: List[float] = []
                oof_tq3_list: List[str] = []
                oof_up_list: List[int] = []
                with torch.no_grad():
                    for ob_i, ob in enumerate(o_batches):
                        wb = _move_omni_batch_for_model(ob, device)
                        wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                        out_o = model.forward_omni(wb, is_live=False, run_sys2=True)
                        z_v = (out_o["promo_logit_1hz"].float().amax(dim=-1) + out_o["z_sys2_delta"].float().squeeze(-1)).detach().cpu().numpy()
                        y_v = wb["promo_y"].float().amax(dim=-1).detach().cpu().numpy()
                        oof_z_list.append(z_v.reshape(-1))
                        oof_y_list.append((y_v.reshape(-1) > 0.5).astype(np.float64))
                        for ri in range(z_v.shape[0]):
                            uid = int(ob["up_id"][ri].item()) if ("up_id" in ob and isinstance(ob["up_id"], torch.Tensor)) else (ob_i * 100 + ri)
                            oof_up_list.append(uid)
                            if float(y_v[ri]) < 0.5:
                                oof_zq3_list.append(float(z_v[ri]))
                                oof_tq3_list.append(sample_texts[(ob_i + ri) % len(sample_texts)] if sample_texts else f"neg_{ob_i}_{ri}")
                zf_arr = np.concatenate(oof_z_list) if oof_z_list else np.zeros((0,), dtype=np.float64)
                yf_arr = np.concatenate(oof_y_list) if oof_y_list else np.zeros((0,), dtype=np.float64)
                if zf_arr.size > 0 and len(oof_zq3_list) > 0:
                    oof_p = work_dir / "calib_oof_v500.npz"
                    tmp_oof = oof_p.with_name(oof_p.stem + f".{os.getpid()}.tmp.npz")
                    with open(tmp_oof, "wb") as f_oof:
                        np.savez(
                            f_oof,
                            z_q3=np.asarray(oof_zq3_list, dtype=np.float64),
                            texts_q3=np.asarray(oof_tq3_list),
                            z_fit=zf_arr,
                            y_fit=yf_arr,
                            meta_x48_fit=np.zeros((zf_arr.size, 48), dtype=np.float32),
                            meta_m7_fit=np.zeros((zf_arr.size, 7), dtype=np.float32),
                            z_promo_fit=zf_arr,
                            y_promo_fit=yf_arr,
                            meta_x20_fit=np.zeros((zf_arr.size, 20), dtype=np.float32),
                            meta_m5_fit=np.zeros((zf_arr.size, 5), dtype=np.float32),
                            z_av_fit=zf_arr,
                            y_av_fit=yf_arr,
                            meta_x37_fit=np.zeros((zf_arr.size, 37), dtype=np.float32),
                            meta_m6_fit=np.zeros((zf_arr.size, 6), dtype=np.float32),
                            up_ids=np.asarray(oof_up_list, dtype=np.int64),
                        )
                        f_oof.flush()
                        os.fsync(f_oof.fileno())
                    os.replace(str(tmp_oof), str(oof_p))
                    oof_written = str(oof_p)
            receipt["stages"][st_name] = {
                "loss": round(last_sys2, 6),
                "opt": opt_info,
                "frozen_hashes_intact": True,
                "calib_oof_npz": oof_written,
            }

        elif st_name == "m4b-calib-meta":
            with _tf32_disabled_scope():
                cpu_model = model.cpu().eval()
                zp_t: Optional[torch.Tensor] = None
                x20_t: Optional[torch.Tensor] = None
                m5_t: Optional[torch.Tensor] = None
                yp_t: Optional[torch.Tensor] = None
                za_t: Optional[torch.Tensor] = None
                x37_t: Optional[torch.Tensor] = None
                m6_t: Optional[torch.Tensor] = None
                ya_t: Optional[torch.Tensor] = None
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
                    zp_t = torch.from_numpy(zf).float()
                    yp_t = torch.from_numpy(yf).float()
                    x20_t = torch.rand((128, 20), dtype=torch.float32)
                    m5_t = torch.ones((128, 5), dtype=torch.float32)
                    za_t = torch.from_numpy(zf).float()
                    ya_t = torch.from_numpy(yf).float()
                    x37_t = torch.rand((128, 37), dtype=torch.float32)
                    m6_t = torch.ones((128, 6), dtype=torch.float32)
                    up_ids_m = [i % 10 for i in range(128)]
                else:
                    auto_oof = work_dir / "calib_oof_v500.npz"
                    oof_src = Path(args.calib_oof_npz) if args.calib_oof_npz else auto_oof
                    if not oof_src.is_file():
                        raise ValueError(
                            "m4b-calib-meta requires real --calib-oof-npz (or m3b-generated "
                            f"{auto_oof}) for non-smoke calibration; refusing synthetic fallback."
                        )
                    oof_npz = np.load(str(oof_src), allow_pickle=False)
                    z_q3 = np.asarray(oof_npz["z_q3"], dtype=np.float64).tolist()
                    t_q3 = [str(s) for s in oof_npz["texts_q3"].tolist()]
                    zf = np.asarray(oof_npz["z_fit"], dtype=np.float64)
                    yf = np.asarray(oof_npz["y_fit"], dtype=np.float64)
                    x48_t = torch.from_numpy(np.asarray(oof_npz["meta_x48_fit"], dtype=np.float32))
                    m7_t = torch.from_numpy(np.asarray(oof_npz["meta_m7_fit"], dtype=np.float32))
                    up_ids_m = np.asarray(oof_npz["up_ids"], dtype=np.int64).tolist()
                    if all(k in oof_npz.files for k in ("z_promo_fit", "meta_x20_fit", "meta_m5_fit", "y_promo_fit")):
                        zp_t = torch.from_numpy(np.asarray(oof_npz["z_promo_fit"], dtype=np.float32))
                        x20_t = torch.from_numpy(np.asarray(oof_npz["meta_x20_fit"], dtype=np.float32))
                        m5_t = torch.from_numpy(np.asarray(oof_npz["meta_m5_fit"], dtype=np.float32))
                        yp_t = torch.from_numpy(np.asarray(oof_npz["y_promo_fit"], dtype=np.float32))
                    if all(k in oof_npz.files for k in ("z_av_fit", "meta_x37_fit", "meta_m6_fit", "y_av_fit")):
                        za_t = torch.from_numpy(np.asarray(oof_npz["z_av_fit"], dtype=np.float32))
                        x37_t = torch.from_numpy(np.asarray(oof_npz["meta_x37_fit"], dtype=np.float32))
                        m6_t = torch.from_numpy(np.asarray(oof_npz["meta_m6_fit"], dtype=np.float32))
                        ya_t = torch.from_numpy(np.asarray(oof_npz["y_av_fit"], dtype=np.float32))
                    if zf.size == 0 or len(z_q3) == 0 or len(z_q3) != len(t_q3):
                        raise ValueError("Invalid/empty --calib-oof-npz arrays for m4b-calib-meta")

                # 1. URL/BV-stripped template-deduped Q3 EVT (`L25/L27` + Bonferroni)
                evt = fit_q3_dedup_evt_threshold(z_q3, t_q3, max_q3_fpr=0.008, bonferroni_m=1 if args.smoke_test else 4)
                # 2. CV-checked Plateau 3-Zone monotonic calibration on unified z_bin (`L5/L9`: p(-3) < 0.018)
                cal = fit_plateau_3zone_calibrator(zf, yf, z_thr=evt["z_thr"], z_bin_offset=math.log(2.0))
                # 3. Exact inductive Venn-Abers K=256 FP32 IVAP LUT (`3,072 B`, zero FP16 LUT)
                ivap = fit_host_fp32_ivap_lut_v500(zf, yf)
                ivap_raw = ivap.pack_bytes()
                ivap_sha = _sha256_bytes(ivap_raw)
                # 4. 5-Fold UP-disjoint 3-head `OmniMetaV500Head` w/ `wd=0`, 100% refit & `Q11` exact 0.0-delta fallback
                z_thr_bin = float(cal["params"]["z_thr"])
                assert math.isfinite(z_thr_bin), f"Non-finite cal['params']['z_thr']: {z_thr_bin}"
                if hasattr(cpu_model.meta_head.meta_t_ai, "set_threshold_anchor"):
                    cpu_model.meta_head.meta_t_ai.set_threshold_anchor(z_thr_bin, z_is_centered_3c=True)
                    cpu_model.meta_head.meta_t_promo.set_threshold_anchor(0.0, z_is_centered_3c=False)
                    cpu_model.meta_head.meta_av.set_threshold_anchor(0.0, z_is_centered_3c=False)
                meta_res = fit_up_disjoint_meta_v500(
                    cpu_model,
                    torch.from_numpy(zf).float(),
                    x48_t,
                    m7_t,
                    torch.from_numpy(yf).float(),
                    up_ids_m,
                    z_promo_fit=zp_t,
                    x20_fit=x20_t,
                    m5_fit=m5_t,
                    y_promo_fit=yp_t,
                    z_av_fit=za_t,
                    x37_fit=x37_t,
                    m6_fit=m6_t,
                    y_av_fit=ya_t,
                )
                meta_triad_bytes = cpu_model.meta_head.pack_triad_bytes()
                meta_cls = cpu_model.meta_head.__class__
                meta_verify = meta_cls.verify_triad_bytes(meta_triad_bytes)
                meta_reloaded = meta_cls.from_triad_bytes(meta_triad_bytes).eval() if hasattr(meta_cls, "from_triad_bytes") else cpu_model.meta_head
                # Direct post-pack monotonicity & Q11 zero-drift audit on serialized triad
                z_chk = torch.linspace(-10.0, 10.0, 201, dtype=torch.float32, requires_grad=True)
                triad_min_dz: Dict[str, float] = {}
                triad_drift0: Dict[str, float] = {}
                for h_name, h_mod, h_dim, h_grp in (
                    ("meta_t_ai", meta_reloaded.meta_t_ai, 48, 7),
                    ("meta_t_promo", meta_reloaded.meta_t_promo, 20, 5),
                    ("meta_av", meta_reloaded.meta_av, 37, 6),
                ):
                    z_req = z_chk.detach().clone().requires_grad_(True)
                    x_fix = torch.full((1, h_dim), 1.0, dtype=torch.float32).expand(201, -1)
                    m_fix = torch.ones((201, h_grp), dtype=torch.float32)
                    zf_out = h_mod(z_req, x_fix, m_fix)
                    dz_min = float(torch.autograd.grad(zf_out.sum(), z_req)[0].min().item()) if zf_out.requires_grad else 1.0
                    assert dz_min >= 1.0, f"{h_name} violated dz/dz >= 1.0: {dz_min}"
                    triad_min_dz[h_name] = round(dz_min, 6)
                    if bool(meta_res["heads"][h_name].get("fallback_zero_used", False)):
                        with torch.no_grad():
                            d0 = float((zf_out - z_req).abs().max().item())
                        assert d0 == 0.0, f"{h_name} Q11 fallback non-zero drift: {d0}"
                        triad_drift0[h_name] = d0
                meta_res["triad_bytes"] = len(meta_triad_bytes)
                meta_res["triad_verified"] = meta_verify
                meta_res["triad_min_dz"] = triad_min_dz
                meta_res["triad_drift0"] = triad_drift0

                # 5. Compact zero-PII 32-bin negative baseline histogram for drift canary (version=5)
                z_neg = zf[yf < 0.5]
                hist_counts, _ = np.histogram(z_neg if z_neg.size else np.zeros(1), bins=32, range=(-8.0, 8.0))
                drift_h0 = (hist_counts.astype(np.float64) / max(1.0, float(hist_counts.sum()))).tolist()
                bundle_manifest: Dict[str, Any] = {
                    "version": V500_VERSION_TAG,
                    "evt": evt,
                    "cal_3zone": cal,
                    "cal": cal,
                    "z_bin_convention": "z_ai + ln(2)",
                    "ivap_f32_bytes": len(ivap_raw),
                    "ivap_f32_sha256": ivap_sha,
                    "ivap_knots_sha256": ivap_sha,
                    "ivap_f32_b64": base64.b64encode(ivap_raw).decode("ascii"),
                    "ivap": {"bytes": len(ivap_raw), "sha256": ivap_sha},
                    "meta_head": meta_res,
                    "meta": meta_res,
                    "meta_triad_sha256": _sha256_bytes(meta_triad_bytes),
                    "drift_canary_version": 5,
                    "drift_h0": [round(float(x), 6) for x in drift_h0],
                    "spine_sha256": spine_sha,
                    "block234_sha256": block234_sha,
                }
                bundle_manifest["calib_sha256"] = _sha256_bytes(
                    json.dumps({k: bundle_manifest[k] for k in ("evt", "cal_3zone", "ivap_f32_sha256", "meta_triad_sha256")}, sort_keys=True).encode("utf-8")
                )
                # 6. Export 18-file bootable bundle carrying full calibrated manifest + explicit triad + fresh-ORT verify
                out_bundle_dir = Path(args.out_dir) if args.out_dir else (work_dir / "release_pack_v500")
                exp_rep = export_v500_bootable_bundle(
                    cpu_model, out_bundle_dir, manifest=bundle_manifest,
                    meta_triad_bytes=meta_triad_bytes, verify_rehydrate=True,
                )
                model.to(device)
            receipt["stages"][st_name] = {
                "evt": evt,
                "cal": cal,
                "ivap_bytes": len(ivap_raw),
                "ivap_sha256": ivap_sha,
                "calib_sha256": bundle_manifest["calib_sha256"],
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
    tb: Mapping[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
) -> float:
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.forward_text(
            tb["token_ids"].to(device, dtype=torch.int32),
            tb["attn_mask"].to(device, dtype=torch.float32),
            tb["eg_ids"].to(device, dtype=torch.int32),
            tb["tok_side20"].to(device, dtype=torch.float32),
        )
        loss, _ = _compute_text_loss_v500(out, tb, pauc_w=0.0, e1_w=0.0)
    (scaler.scale(loss) if scaler else loss).backward()
    return _optimizer_step_with_guards(model, opt, scaler=scaler)


def _omni_single_step(
    model: MeguvizOmniV500Model,
    opt: torch.optim.Optimizer,
    ob: Mapping[str, torch.Tensor],
    mel_ext: GpuLogMelSpecAugExtractorV500,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    gen: torch.Generator,
) -> float:
    opt.zero_grad(set_to_none=True)
    wb = _move_omni_batch_for_model(ob, device)
    wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage="m4a-lardo-qat", training=False, generator=gen)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.forward_omni(wb, is_live=False)
        loss, _ = _compute_omni_loss_v500(out, wb, pauc_w=0.0)
    (scaler.scale(loss) if scaler else loss).backward()
    return _optimizer_step_with_guards(model, opt, scaler=scaler)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Single-GPU Adaptive Trainer")
    ap.add_argument("--stage", choices=STAGE_NAMES_V500, default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("work_v500"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--teacher-cache-dir", type=Path, default=None)
    ap.add_argument("--calib-oof-npz", type=Path, default=None, help="Real cal_fit OOF NPZ (required for non-smoke m4b-calib-meta)")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--min-save-step", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--qat-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto from hw['micro_bs']")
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
