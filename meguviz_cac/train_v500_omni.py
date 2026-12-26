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
    _encode_head_tail_side20_v500,
    _load_v500_charlm,
    _load_v500_tokenizer,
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
    y_ai_raw = batch["y_ai"].to(dev)
    has_ai = batch.get("has_ai", (y_ai_raw >= 0).float()).to(dev, dtype=torch.float32).clamp(0.0, 1.0)
    y_ai = y_ai_raw.long().clamp(0, 2)
    y_pr_raw = batch["y_pr"].to(dev)
    y_pr = y_pr_raw.long().clamp(0, 2)
    y_promo_int = batch["y_promo"].to(dev, dtype=torch.long).clamp(0, 2) if "y_promo" in batch else y_pr
    is_q3 = batch.get("is_q3", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32)
    is_hu = batch.get("is_hu_clean", ((y_ai_raw == 0).float())).to(dev, dtype=torch.float32)
    sw = batch.get("sample_weight", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32).clamp(0.1, 10.0)
    has_pr = batch.get("has_pr", torch.ones_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32)
    has_st = batch.get("has_st", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32)
    is_soft_t2 = batch.get("is_soft_t2", torch.zeros_like(y_ai, dtype=torch.float32)).to(dev, dtype=torch.float32)

    la_f = out["logit_ai_3"].float()
    lp_f = out["logit_pr_3"].float()
    log_pa = F.log_softmax(la_f, dim=-1)
    log_pp = F.log_softmax(lp_f, dim=-1)
    pa = log_pa.exp()

    # Soft AI label (`v320` `y_ai_soft` when present, else smoothed one-hot), masked by `has_ai` (#640 §2)
    if "y_ai_soft" in batch and batch["y_ai_soft"].ndim == 1 and batch["y_ai_soft"].shape[0] == y_ai.shape[0]:
        s_ai = batch["y_ai_soft"].to(dev, dtype=torch.float32).clamp(0.0, 1.0)
        p_t2 = is_soft_t2 * 0.5
        p_tgt_ai = torch.stack([(1.0 - s_ai).clamp_min(0.0), (s_ai * (1.0 - p_t2)).clamp_min(0.0), (s_ai * p_t2).clamp_min(0.0)], dim=-1)
        p_tgt_ai = p_tgt_ai / p_tgt_ai.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        l_ai_vec = -(p_tgt_ai * log_pa).sum(dim=-1)
    else:
        l_ai_vec = F.cross_entropy(la_f, y_ai, label_smoothing=0.01, reduction="none")
    w_ai = sw * has_ai
    l_ai = (l_ai_vec * w_ai).sum() / w_ai.sum().clamp_min(1.0) if bool((w_ai > 0.0).any()) else la_f.sum() * 0.0

    # Promo loss masked by `has_pr`: use 3-class `y_promo` when integer class index (never clamp 2 -> 1! #640 §1)
    use_soft_pr = (
        y_pr_raw.is_floating_point()
        and y_pr_raw.ndim == 1
        and "has_pr" in batch
        and (float(y_pr_raw.max().item()) <= 1.0 if y_pr_raw.numel() > 0 else False)
        and (bool(((y_pr_raw > 0.0) & (y_pr_raw < 1.0)).any()) or "y_promo" not in batch)
    )
    if use_soft_pr:
        p_pr = y_pr_raw.float().clamp(0.0, 1.0)
        tgt_pr = torch.stack([1.0 - p_pr, p_pr * 0.5, p_pr * 0.5], dim=-1)
        l_pr_vec = -(tgt_pr * log_pp).sum(dim=-1)
    else:
        l_pr_vec = F.cross_entropy(lp_f, y_promo_int, label_smoothing=0.01, reduction="none")
    w_pr = sw * has_pr.clamp(0.0, 1.0)
    l_pr = (l_pr_vec * w_pr).sum() / w_pr.sum().clamp_min(1.0) if bool((w_pr > 0.0).any()) else l_ai.new_tensor(0.0)

    # 5-family super-teacher distillation (`t_ai_s012`, `t_pr_s012`): Huber-tanh-PoE FKL + ln(3) JSD-T
    l_st = l_ai.new_tensor(0.0)
    if bool((has_st > 0.5).any()) and "t_ai_s012" in batch:
        ta_raw = batch["t_ai_s012"].to(dev, dtype=torch.float32)
        if ta_raw.ndim == 1:
            ta_s = ta_raw.clamp(0.0, 1.0)
            p_ta = torch.stack([1.0 - ta_s, ta_s * 0.5, ta_s * 0.5], dim=-1)
        else:
            p_ta = F.softmax(ta_raw.clamp(-12.0, 12.0), dim=-1)
        # Huber-tanh stabilized PoE mixture (avoids runaway teacher outliers)
        poe_logit = 0.7 * torch.log(p_ta.clamp_min(1e-6)) + 0.3 * torch.tanh(la_f * 0.25) * 4.0
        p_poe = F.softmax(poe_logit, dim=-1)
        fkl_ai = _fp32_xlogy_kl(p_ta, log_pa)
        jsd_ai = _fp32_jsd_3c(pa, p_poe)
        st_vec = 0.65 * fkl_ai + 0.35 * jsd_ai
        if "t_pr_s012" in batch:
            tp_raw = batch["t_pr_s012"].to(dev, dtype=torch.float32)
            p_tp = (
                torch.stack([1.0 - tp_raw.clamp(0.0, 1.0), tp_raw.clamp(0.0, 1.0) * 0.5, tp_raw.clamp(0.0, 1.0) * 0.5], dim=-1)
                if tp_raw.ndim == 1 else F.softmax(tp_raw.clamp(-12.0, 12.0), dim=-1)
            )
            st_vec = st_vec + 0.5 * _fp32_xlogy_kl(p_tp, log_pp)
        w_st = has_st.clamp(0.0, 1.0) * sw
        l_st = (st_vec * w_st).sum() / w_st.sum().clamp_min(1.0)

    y_bin = (y_ai > 0).float()
    inelig_neg = (((y_bin < 0.5) & ((is_q3 > 0.5) | (is_hu < 0.5) | (has_ai < 0.5))) | (has_ai < 0.5)).float()
    l_pauc = _hu_nonq3_toppush_pauc(out["z_ai"], y_bin * has_ai, inelig_neg, bank=pauc_bank) if (pauc_w > 0.0 and bool((has_ai > 0.5).any())) else l_ai.new_tensor(0.0)
    l_e1 = l_ai.new_tensor(0.0)
    if e1_out is not None and e1_w > 0.0:
        pb = F.softmax(e1_out["logit_ai_3"].float(), dim=-1).clamp_min(1e-7)
        l_e1 = _fp32_jsd_3c(pa, pb).mean()
    loss = l_ai + 1.15 * l_pr + 0.45 * l_st + pauc_w * l_pauc + e1_w * l_e1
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
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    p_evt = (1.0 - torch.exp(-sp[:, :m_t, : len(horizons)].float().clamp_min(0.0))).clamp(1e-6, 1.0 - 1e-6)
                    per_el = F.binary_cross_entropy(p_evt, sy_sel.float().clamp(0.0, 1.0), reduction="none")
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
    av_up_ids: Optional[Sequence[int]] = None,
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
    if z_av_fit is not None and x37_fit is not None and m6_fit is not None and y_av_fit is not None and z_av_fit.numel() > 0:
        av_ups = av_up_ids if (av_up_ids is not None and len(av_up_ids) == int(z_av_fit.shape[0])) else up_ids
        res_av = _fit_single_meta_head(
            model.meta_head.meta_av, z_av_fit, x37_fit, m6_fit, y_av_fit, av_ups,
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
    *,
    mel_ext: Optional[GpuLogMelSpecAugExtractorV500] = None,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> float:
    was_train = model.training
    model.eval()
    loss_acc = 0.0
    n_b = 0
    for b in batches:
        wb = _move_omni_batch_for_model(b, device)
        if "mel" not in wb and mel_ext is not None:
            wb["mel"] = _mel_from_omni_batch(b, mel_ext, device, stage="eval", training=False)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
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
    n_q = max(1, int(qat_steps))
    t_q0 = time.perf_counter()
    q_log = max(1, min(50, n_q // 6))
    for st in range(1, n_q + 1):
        ql = step_fn(st)
        if n_q >= 10 and (st == 1 or st % q_log == 0 or st == n_q):
            dt = max(1e-3, time.perf_counter() - t_q0)
            sps = st / dt
            eta_m = (n_q - st) / max(sps, 1e-6) / 60.0
            print(f"[qat:{stage_name}] step {st}/{n_q} | loss={float(ql):.4f} | pre_sel={pre_qat_sel:.5f} | {sps:.2f} st/s | ETA={eta_m:.1f}m", flush=True)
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
    print(f"[qat:{stage_name}] DONE | pre_qat_fit_sel={pre_qat_sel:.5f} | post_qat_fit_sel={post_qat_sel:.5f} | qat_adopted={qat_adopted}", flush=True)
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
) -> Dict[str, Any]:
    """Construct streaming train + independent `cal_fit` loaders (zero `cal_cert` access!)."""
    tok_obj = _load_v500_tokenizer(args.vocab_path) if (args.vocab_path and Path(args.vocab_path).is_file()) else None
    clm_obj = _load_v500_charlm(args.charlm_path) if (args.charlm_path and Path(args.charlm_path).is_file()) else None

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
        return {
            "t_train_cyc": _CyclicLoaderV500(DataLoader(t_batches, batch_size=None, shuffle=False)),
            "t_cal_eval": t_batches,
            "t_cf_cyc": None,
            "o_train_cyc": _CyclicLoaderV500(DataLoader(o_batches, batch_size=None, shuffle=False)),
            "o_cal_eval": o_batches,
            "cal_text_recs": [],
            "cal_omni_recs": [],
            "sample_texts": sample_texts,
            "tok": tok_obj,
            "charlm": clm_obj,
            "text_max_len": 16,
            "n_train_text": n_items,
            "n_cal_text": n_items,
            "n_train_omni": n_items,
            "n_cal_omni": n_items,
        }

    # Production shard-backed & real `v320` streaming loaders (strictly `train` + `cal_fit` ONLY!)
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
    train_vids = list(sp.get("train_vid", sp.get("train", [])))
    cal_fit_vids = list(sp.get("cal_fit_v5", sp.get("cal_fit", [])))

    # Real text JSONL / JSONL.GZ splits (strictly `cal_role="fit"`, NEVER `"cert"`!)
    text_train_recs: List[Dict[str, Any]] = []
    text_cal_recs: List[Dict[str, Any]] = []
    if args.text_train_jsonl and Path(args.text_train_jsonl).is_file():
        text_train_recs = load_v320_jsonl_gz(args.text_train_jsonl)
    else:
        text_train_recs = [r for r in train_vids if isinstance(r, dict) and r.get("text")]
    if args.text_cal_jsonl and Path(args.text_cal_jsonl).is_file():
        text_cal_recs = load_v320_jsonl_gz(args.text_cal_jsonl, cal_role="fit")
    else:
        text_cal_recs = [r for r in cal_fit_vids if isinstance(r, dict) and r.get("text")]
    if not text_train_recs:
        raise ValueError("No text training records found (provide --text-train-jsonl or text rows in --splits-json).")

    emit_e1_tr = str(getattr(args, "stage", "all")) in ("all", "m1-text")
    ds_t_tr = TextCommentDatasetV500(
        text_train_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
        tokenizer_path=args.vocab_path, charlm_path=args.charlm_path, emit_e1=emit_e1_tr,
    )
    pin_mem = torch.cuda.is_available()
    pw_kw = {"persistent_workers": True, "prefetch_factor": 2} if nw > 0 else {}
    dl_t_tr = DataLoader(ds_t_tr, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_text_v500, drop_last=False, **pw_kw)

    if not text_cal_recs:
        raise ValueError(
            "Non-smoke execution requires independent cal_fit text records (--text-cal-jsonl with cal_role='fit' "
            "or cal_fit_v5 text rows); refusing in-sample train fallback."
        )
    ds_t_ca = TextCommentDatasetV500(
        text_cal_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
        tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
    )
    t_cal_eval_loader = DataLoader(ds_t_ca, batch_size=batch_size, shuffle=False, num_workers=nw, collate_fn=collate_text_v500)

    t_cf_cyc: Optional[_CyclicLoaderV500] = None
    if args.text_cf_jsonl and Path(args.text_cf_jsonl).is_file():
        cf_recs = load_v320_jsonl_gz(args.text_cf_jsonl)
        if cf_recs:
            ds_cf = TextCommentDatasetV500(
                cf_recs, max_len=cfg.max_len, engram_prime_mod=cfg.engram_prime_mod,
                tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
            )
            t_cf_cyc = _CyclicLoaderV500(DataLoader(ds_cf, batch_size=max(1, batch_size // 2), shuffle=True, num_workers=nw, collate_fn=collate_text_v500))

    # Real video-audio shard loaders (`cal_fit_v5` kept strictly independent!)
    omni_bs = max(1, batch_size // 4)
    stg_req = str(getattr(args, "stage", "all"))
    if args.shards_dir and Path(args.shards_dir).is_dir() and train_vids:
        ds_o_tr = OmniWindowDatasetV500(
            [args.shards_dir], train_vids, win_sec=60, max_vis_frames=16, training=True,
            tokenizer_path=args.vocab_path, charlm_path=args.charlm_path,
            video_meta_backfill_path=args.video_meta_backfill,
            engram_prime_mod=cfg.engram_prime_mod,
            skip_vision=(stg_req == "m2a-audio"),
            skip_audio=(stg_req == "m2b-vision"),
            anchor_start_zero=(stg_req == "m2a-audio"),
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
            skip_audio=(stg_req == "m2b-vision"),
            gpu_audio_aug=True,
        )
        # Pre-warm fork-safe TarShardIndexV500 ONCE in parent for video stages (zero N-worker rescan!)
        if stg_req not in ("stage0-pretrain", "m1-text", "m4b-calib-meta"):
            ds_o_ca._idx = ds_o_tr._lazy_idx()
            ds_o_ca._backfill = ds_o_tr._lazy_backfill()
        dl_o_tr = DataLoader(ds_o_tr, batch_size=omni_bs, shuffle=True, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500, **pw_kw)
        o_cal_eval_loader = DataLoader(ds_o_ca, batch_size=omni_bs, shuffle=False, num_workers=nw, pin_memory=pin_mem, collate_fn=collate_omni_v500, **pw_kw)
    else:
        raise ValueError("Non-smoke execution requires valid --shards-dir and train_vid records in --splits-json.")

    sample_texts = [str(r.get("text", "")) for r in text_train_recs[:64] if r.get("text")]
    return {
        "t_train_cyc": _CyclicLoaderV500(dl_t_tr),
        "t_cal_eval": t_cal_eval_loader,
        "t_cf_cyc": t_cf_cyc,
        "o_train_cyc": _CyclicLoaderV500(dl_o_tr),
        "o_cal_eval": o_cal_eval_loader,
        "cal_text_recs": text_cal_recs,
        "cal_omni_recs": cal_fit_vids,
        "sample_texts": sample_texts,
        "tok": tok_obj,
        "charlm": clm_obj,
        "text_max_len": cfg.max_len,
        "n_train_text": len(text_train_recs),
        "n_cal_text": len(text_cal_recs),
        "n_train_omni": len(train_vids),
        "n_cal_omni": len(cal_fit_vids),
    }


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
        _attach_lora_if_present_in_sd(model, sd)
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
            _attach_lora_if_present_in_sd(model, sd)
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

    data_b = _build_real_or_smoke_bundle(args, cfg, micro_bs)
    t_train_cyc: _CyclicLoaderV500 = data_b["t_train_cyc"]
    t_cal_eval = data_b["t_cal_eval"]
    t_cf_cyc: Optional[_CyclicLoaderV500] = data_b["t_cf_cyc"]
    o_train_cyc: _CyclicLoaderV500 = data_b["o_train_cyc"]
    o_cal_eval = data_b["o_cal_eval"]
    cal_text_recs: List[Dict[str, Any]] = data_b["cal_text_recs"]
    cal_omni_recs: List[Dict[str, Any]] = data_b["cal_omni_recs"]
    sample_texts: List[str] = data_b["sample_texts"]
    tok_obj = data_b["tok"]
    clm_obj = data_b["charlm"]
    text_max_len: int = int(data_b["text_max_len"])
    receipt["data_counts"] = {
        "n_train_text": int(data_b["n_train_text"]),
        "n_cal_text": int(data_b["n_cal_text"]),
        "n_train_omni": int(data_b["n_train_omni"]),
        "n_cal_omni": int(data_b["n_cal_omni"]),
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
            freeze_prefixes(model, (), ("b0_r0", "b1_text"))
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr, weight_decay=0.01)
            qat_spans = _try_build_qat_row_spans(model, {})
            best_sel = float("-inf")
            best_step = 0
            pauc_bank_buf: List[torch.Tensor] = []
            model.train()
            last_m_t: Dict[str, float] = {}
            t_m1 = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                opt.zero_grad(set_to_none=True)
                tb = t_train_cyc.next_batch()
                t_ids = tb["token_ids"].to(device, dtype=torch.int32)
                t_msk = tb["attn_mask"].to(device, dtype=torch.float32)
                eg = tb["eg_ids"].to(device, dtype=torch.int32)
                ts20 = tb["tok_side20"].to(device, dtype=torch.float32)
                e_ids, e_msk, e_eg, e_ts20 = _apply_real_e1_batch_v500(
                    tb, tok=tok_obj, charlm=clm_obj, max_len=text_max_len,
                    engram_prime_mod=cfg.engram_prime_mod, rng=e1_rng, device=device,
                )
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_text(t_ids, t_msk, eg, ts20)
                    out_e1 = model.forward_text(e_ids, e_msk, e_eg, e_ts20)
                    bank_t = torch.cat(pauc_bank_buf, dim=0) if pauc_bank_buf else None
                    loss, last_m_t = _compute_text_loss_v500(out, tb, pauc_bank=bank_t, pauc_w=0.15, e1_out=out_e1, e1_w=0.20)
                    if t_cf_cyc is not None:
                        cb = t_cf_cyc.next_batch()
                        cf_out = model.forward_text(
                            cb["token_ids"].to(device, dtype=torch.int32),
                            cb["attn_mask"].to(device, dtype=torch.float32),
                            cb["eg_ids"].to(device, dtype=torch.int32),
                            cb["tok_side20"].to(device, dtype=torch.float32),
                        )
                        cf_y = (cb["y_ai"].to(device) > 0).float()
                        cf_sgn = torch.where(cf_y > 0.5, torch.ones_like(cf_y), -torch.ones_like(cf_y))
                        loss = loss + 0.15 * F.softplus(0.5 - cf_sgn * cf_out["z_ai"].float()).mean()
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler, qat_spans=qat_spans)
                # Update L1-compliant `hu_nonq3`-only bank (exclude `has_ai == 0` / `y_ai < 0`!)
                with torch.no_grad():
                    y_ai_b = tb["y_ai"].to(device)
                    has_ai_b = tb.get("has_ai", (y_ai_b >= 0).float()).to(device)
                    y_bin = (y_ai_b > 0).float()
                    is_q3 = tb.get("is_q3", torch.zeros_like(y_bin)).to(device)
                    is_hu = tb.get("is_hu_clean", (y_ai_b == 0).float()).to(device)
                    hn_m = (has_ai_b > 0.5) & (y_bin < 0.5) & (is_q3 < 0.5) & (is_hu > 0.5)
                    if bool(hn_m.any()):
                        pauc_bank_buf.append(out["z_ai"][hn_m].detach())
                        if len(pauc_bank_buf) > 16:
                            pauc_bank_buf.pop(0)
                if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_m1)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[m1-text] step {s}/{n_steps} | loss={float(loss.detach().item()):.4f} | best_sel={best_sel:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                if s >= min_save_step and (s % eval_every == 0 or s == n_steps):
                    cur_sel = _eval_text_fit_sel(model, t_cal_eval, device)
                    if cur_sel > best_sel:
                        best_sel = cur_sel
                        best_step = s
                        snap_pool.save_into(0, model, tag="m1_best", step=s, score=cur_sel)
                    if not args.smoke_test:
                        print(f"[m1-text:eval@{s}] cur_sel={cur_sel:.5f} best_sel={best_sel:.5f} (step {best_step})", flush=True)
            if snap_pool.valid_indices():
                snap_pool.save_into(1, model, tag="m1_tail", step=n_steps, score=best_sel)
                snap_pool.apply_soup(model, [(0, 0.6), (1, 0.4)], only_trainable=True)
            qat_rep = _run_lardo_and_guarded_qat(
                model, stage_name="m1", prefix_scope=("b0_r0", "b1_text"),
                eval_fn=lambda: _eval_text_fit_sel(model, t_cal_eval, device),
                step_fn=lambda _st: _text_single_step(model, opt, t_train_cyc.next_batch(), device, amp_dtype, use_amp, scaler),
                qat_steps=n_qat, work_dir=work_dir,
            )
            # Fit FP64 shrinkage-ZCA strictly on word_emb_a[8:cjk_end] BEFORE sealing spine_sha256!
            zca_info = model.fit_and_set_shrinkage_zca(shrinkage_lambda=0.05)
            spine_sha = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            receipt["stages"][st_name] = {
                "best_step": best_step,
                "best_sel": round(best_sel, 6) if math.isfinite(best_sel) else round(float(qat_rep["pre_qat_fit_sel"]), 6),
                "opt": opt_info,
                "qat": qat_rep, "zca": zca_info, "metrics": last_m_t, "spine_sha256": spine_sha,
            }

        elif st_name == "m2a-audio":
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == spine_sha, "spine_sha256 drifted before M2a!"
            freeze_prefixes(model, ("b0_r0", "b1_text"), ("b2_aud",))
            # Standalone local 512-d audio alignment projection (outside model per #621 §1 / #635 §4)
            aut_proj = nn.Linear(cfg.dim, 512, bias=False).to(device)
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.8, weight_decay=0.01)
            opt.add_param_group({"params": list(aut_proj.parameters()), "lr": args.lr * 0.8, "base_lr": args.lr * 0.8, "weight_decay": 0.0})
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
                opt.zero_grad(set_to_none=True)
                ob = o_train_cyc.next_batch()
                mel = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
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
                top14_ids = tb_c["ctc_top14_ids"][:, :T12, :].to(device, dtype=torch.long)
                blank_slot = V_stu - 1
                rem_slot = V_stu
                if V_stu != CTC_STUDENT_LOGITS:
                    top14_ids = top14_ids.remainder(max(1, blank_slot))
                # 1. Strict FP32 xlogy RB-KL outside BF16 autocast, masked by valid audio frames (#535 §3 / #635 §2!)
                loss_kl = soft_ctc_rb_kl_fp32(
                    ctc_logits,
                    top14_ids,
                    tb_c["ctc_buckets17_p"][:, :T12, :].to(device, dtype=torch.float32),
                    mask_12hz,
                    tb_c["w_ctc_gate"].to(device, dtype=torch.float32),
                    blank_idx=blank_slot,
                    rem_idx=rem_slot,
                )
                # 2. 512-d Qwen3-ASR `aut_feat` cosine + L1 alignment (masked by `mask_12hz`)
                m12_den = mask_12hz.sum().clamp_min(1.0)
                aut_tgt = tb_c["aut_feat"][:, :T12, :].to(device, dtype=torch.float32)
                aud_up = F.interpolate(aud_tok.transpose(1, 2), size=T12, mode="linear", align_corners=False).transpose(1, 2)
                aut_pred = aut_proj(aud_up).float()
                aut_cos_t = 1.0 - F.cosine_similarity(aut_pred, aut_tgt, dim=-1)
                aut_l1_t = F.smooth_l1_loss(aut_pred, aut_tgt, reduction="none").mean(dim=-1)
                loss_aut = ((aut_cos_t + 0.25 * aut_l1_t) * mask_12hz).sum() / m12_den
                # 3. 3-class FireRedVAD `vad_probs3` FP32 xlogy KL (masked by `mask_12hz`)
                vad_tgt = tb_c["vad_probs3"][:, :T12, :].to(device, dtype=torch.float32)
                vad_kl_t = _fp32_xlogy_kl(vad_tgt, F.log_softmax(vad_logits, dim=-1))
                loss_vad = (vad_kl_t * mask_12hz).sum() / m12_den
                loss_m2a = loss_kl + 0.50 * loss_aut + 0.35 * loss_vad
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
                    print(f"[m2a-audio] step {s}/{n_steps} | ctc_kl={last_kl:.4f} aut={last_aut:.4f} vad={last_vad:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
            receipt["stages"][st_name] = {
                "soft_ctc_rb_kl": round(last_kl, 6), "aut_loss": round(last_aut, 6), "vad_kl": round(last_vad, 6),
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
            n_lora = model.attach_omni_lora(rank=4 if args.smoke_test else 16, alpha=8.0 if args.smoke_test else 32.0, freeze_base=True)
            freeze_prefixes(model, ("b0_r0", "b1_text", "b5_sys2"), ("b2_aud", "b3_omni_tmp", "b4_vis"))
            for n, p in model.named_parameters():
                if ".lora_" in n:
                    p.requires_grad_(True)
            # Standalone local CoT 256-d projector (outside model per #621 §1)
            cot_proj = nn.Linear(cfg.dim, 256, bias=False).to(device)
            m3a_peak_lr = args.lr * 0.5
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=m3a_peak_lr, weight_decay=0.01)
            opt.add_param_group({"params": list(cot_proj.parameters()), "lr": m3a_peak_lr, "base_lr": m3a_peak_lr, "weight_decay": 0.01})
            w_m3a = max(1, n_steps // 10)
            st_m3a = max(1, n_steps // 2)
            dc_m3a = max(1, n_steps - w_m3a - st_m3a)
            wsd_m3a = WsdLrScheduleV500(m3a_peak_lr, m3a_peak_lr * 0.05, w_m3a, st_m3a, dc_m3a, decay_kind="cosine")
            m3a_best_sel = float("-inf")
            m3a_best_step = 0
            snap_m3a = PreallocatedSnapshotPoolV500(model, max_slots=2)
            model.train()
            cot_proj.train()
            last_m_o: Dict[str, float] = {}
            t_m3a = time.perf_counter()
            log_every = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                _set_optimizer_lr_ratio(opt, wsd_m3a.lr_at(s) / max(m3a_peak_lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                ob = o_train_cyc.next_batch()
                wb = _move_omni_batch_for_model(ob, device)
                wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=True, generator=gen)
                is_live = (s % 5 == 0)
                B_o = int(wb["mel"].shape[0])
                w_ids = (
                    [f"w{i}" for i in range(B_o)]
                    if (args.smoke_test or "window_id" not in ob)
                    else [str(x) for x in ob["window_id"]]
                )
                tb_m3 = teacher_reader.fetch_batch(w_ids, t12=max(1, int(wb["mel"].shape[1]) // 8), device=device, m3_only=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_omni(wb, is_live=is_live)
                    loss, last_m_o = _compute_omni_loss_v500(out, wb, pauc_w=0.12)
                    # M3 CBM-14 soft teacher distillation
                    if "cbm14_logits" in out and "cbm14_teacher_logits" in tb_m3:
                        cbm_t = torch.sigmoid(tb_m3["cbm14_teacher_logits"].to(device, dtype=torch.float32))
                        l_cbm_kd = F.binary_cross_entropy_with_logits(out["cbm14_logits"].float(), cbm_t)
                        loss = loss + 0.30 * l_cbm_kd
                        last_m_o["l_cbm_kd"] = float(l_cbm_kd.detach().item())
                    # M3 CoT 256-d cosine distillation (masked by `cot_valid_mask`)
                    if "cot_slots_m4" in out and "cot_valid_mask" in tb_m3:
                        c_pred = cot_proj(out["cot_slots_m4"].float().mean(dim=1))
                        c_msk = tb_m3["cot_valid_mask"].to(device, dtype=torch.float32)
                        c_loss = loss.new_tensor(0.0)
                        c_cnt = loss.new_tensor(0.0)
                        for ci, ck in enumerate(("cot_emb_vl", "cot_emb_omni", "cot_emb_gemma")):
                            if ck in tb_m3 and c_msk.shape[-1] > ci:
                                cm_i = c_msk[:, ci].clamp(0.0, 1.0)
                                c_tgt = tb_m3[ck].to(device, dtype=torch.float32)
                                c_loss = c_loss + ((1.0 - F.cosine_similarity(c_pred, c_tgt, dim=-1)) * cm_i).sum()
                                c_cnt = c_cnt + cm_i.sum()
                        l_cot = c_loss / c_cnt.clamp_min(1.0)
                        loss = loss + 0.25 * l_cot
                        last_m_o["l_cot"] = float(l_cot.detach().item())
                (scaler.scale(loss) if scaler else loss).backward()
                _optimizer_step_with_guards(model, opt, scaler=scaler)
                if (not args.smoke_test) and (s == 1 or s % log_every == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_m3a)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[m3a-omni] step {s}/{n_steps} | loss={float(loss.detach().item()):.4f} | best_sel={m3a_best_sel:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
                if s >= min_save_step and (s % eval_every == 0 or s == n_steps):
                    cur_o_sel = _eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp)
                    if cur_o_sel > m3a_best_sel:
                        m3a_best_sel = cur_o_sel
                        m3a_best_step = s
                        snap_m3a.save_into(0, model, tag="m3a_best", step=s, score=cur_o_sel)
                    if not args.smoke_test:
                        print(f"[m3a-omni:eval@{s}] cur_sel={cur_o_sel:.5f} best_sel={m3a_best_sel:.5f} (step {m3a_best_step})", flush=True)
            if snap_m3a.valid_indices():
                snap_m3a.save_into(1, model, tag="m3a_tail", step=n_steps, score=m3a_best_sel)
                snap_m3a.apply_soup(model, [(0, 0.6), (1, 0.4)], only_trainable=True)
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
            receipt["stages"][st_name] = {
                "n_lora_layers": n_lora, "best_step": m3a_best_step, "best_sel": round(m3a_best_sel, 6),
                "lora_text_u32_xor": lora_txt_xor, "metrics": last_m_o, "opt": opt_info,
                "dead_init": _check_dead_init_v500(model, ("b3_omni_tmp",)),
            }

        elif st_name == "m4a-lardo-qat":
            freeze_prefixes(model, ("b0_r0", "b1_text", "b5_sys2"), ("b2_aud", "b3_omni_tmp", "b4_vis"))
            for n, p in model.named_parameters():
                if ".lora_" in n:
                    p.requires_grad_(True)
            opt, _ = build_decay_aware_optimizer_v500(model, peak_lr=args.lr * 0.25, weight_decay=0.01)
            qat_rep = _run_lardo_and_guarded_qat(
                model, stage_name="m4a", prefix_scope=("b2_aud", "b3_omni_tmp", "b4_vis"),
                eval_fn=lambda: _eval_omni_fit_sel(model, o_cal_eval, device, mel_ext=mel_ext, amp_dtype=amp_dtype, use_amp=use_amp),
                step_fn=lambda _st: _omni_single_step(model, opt, o_train_cyc.next_batch(), mel_ext, device, amp_dtype, use_amp, scaler, gen),
                qat_steps=n_qat, work_dir=work_dir,
            )
            block234_sha = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            w8_p, w8c_p, w8c_rows, fp16_p, f32_p = 0, 0, 0, 0, 0
            for pname, p in model.named_parameters():
                n = int(p.numel())
                if ".lora_" in pname:
                    fp16_p += n
                elif p.ndim == 2 and (p.shape[1] % 64 == 0) and n >= 4096:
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
            pre_spine = _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",))
            pre_b234 = _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis"))
            freeze_prefixes(model, ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis"), ("b5_sys2",))
            s2_peak_lr = args.lr * 0.5
            opt, opt_info = build_decay_aware_optimizer_v500(model, peak_lr=s2_peak_lr, weight_decay=0.01)
            w_s2 = max(1, n_steps // 10)
            st_s2 = max(1, n_steps // 2)
            dc_s2 = max(1, n_steps - w_s2 - st_s2)
            wsd_s2 = WsdLrScheduleV500(s2_peak_lr, s2_peak_lr * 0.05, w_s2, st_s2, dc_s2, decay_kind="cosine")
            model.train()
            last_sys2 = 0.0
            t_s2 = time.perf_counter()
            log_every_s2 = max(1, min(50, n_steps // 10))
            for s in range(1, n_steps + 1):
                _set_optimizer_lr_ratio(opt, wsd_s2.lr_at(s) / max(s2_peak_lr, 1e-12))
                opt.zero_grad(set_to_none=True)
                ob = o_train_cyc.next_batch()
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
                if (not args.smoke_test) and (s == 1 or s % log_every_s2 == 0 or s == n_steps):
                    dt = max(1e-3, time.perf_counter() - t_s2)
                    sps = s / dt
                    eta_m = (n_steps - s) / max(sps, 1e-6) / 60.0
                    vram = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(f"[m3b-sys2] step {s}/{n_steps} | loss={last_sys2:.4f} | {sps:.2f} st/s | ETA={eta_m:.1f}m | vram={vram:.2f}G", flush=True)
            assert _state_dict_prefix_sha256(model, ("b0_r0", "b1_text"), exclude_substrings=(".lora_",)) == pre_spine, "M3b mutated frozen spine!"
            assert _state_dict_prefix_sha256(model, ("b2_aud", "b3_omni_tmp", "b4_vis")) == pre_b234, "M3b mutated frozen b2..b4!"
            oof_written: Optional[str] = None
            n_q3_clean: int = 0
            omni_meta_match_rate: float = 0.0
            if not args.smoke_test:
                model.eval()
                # 1. Text `cal_fit` OOF (NEVER mixes AV `promo_logit` into text `z_q3`!)
                t_z_ai_l, t_y_ai_l, t_z_pr_l, t_y_pr_l = [], [], [], []
                t_zq3_l, t_tq3_l, t_up_l = [], [], []
                with torch.no_grad():
                    for tb in t_cal_eval:
                        out_t = model.forward_text(
                            tb["token_ids"].to(device, dtype=torch.int32),
                            tb["attn_mask"].to(device, dtype=torch.float32),
                            tb["eg_ids"].to(device, dtype=torch.int32),
                            tb["tok_side20"].to(device, dtype=torch.float32),
                        )
                        zai = out_t["z_ai"].float().detach().cpu().numpy().reshape(-1)
                        zpr = out_t["z_pr"].float().detach().cpu().numpy().reshape(-1)
                        yai = (tb["y_ai"].detach().cpu().numpy().reshape(-1) > 0).astype(np.float64)
                        ypr = (tb["y_pr"].detach().cpu().numpy().reshape(-1) > 0).astype(np.float64)
                        is_q3_b = tb.get("is_q3", torch.zeros(zai.size)).detach().cpu().numpy().reshape(-1)
                        raw_l = tb.get("raw_text", [""] * zai.size)
                        t_z_ai_l.append(zai)
                        t_y_ai_l.append(yai)
                        t_z_pr_l.append(zpr)
                        t_y_pr_l.append(ypr)
                        for ri in range(zai.size):
                            t_up_l.append(-1)
                            if float(is_q3_b[ri]) > 0.5 and float(yai[ri]) < 0.5:
                                t_zq3_l.append(float(zai[ri]))
                                t_tq3_l.append(str(raw_l[ri]))
                zf_arr = np.concatenate(t_z_ai_l) if t_z_ai_l else np.zeros((0,), dtype=np.float64)
                yf_arr = np.concatenate(t_y_ai_l) if t_y_ai_l else np.zeros((0,), dtype=np.float64)
                zp_arr = np.concatenate(t_z_pr_l) if t_z_pr_l else np.zeros((0,), dtype=np.float64)
                yp_arr = np.concatenate(t_y_pr_l) if t_y_pr_l else np.zeros((0,), dtype=np.float64)
                if zf_arr.size != len(cal_text_recs):
                    raise ValueError(f"m3b text OOF size mismatch: got {zf_arr.size} vs len(cal_text_recs)={len(cal_text_recs)}")
                t_meta_recs = list(cal_text_recs)
                mt_feats = extract_meta_features_v500(t_meta_recs, head="all") if zf_arr.size > 0 else {}
                # Use real deterministic up_ids ONLY (leave -1 when absent -> triggers Q11 identity fallback, #634 §3)
                for ri, rr in enumerate(t_meta_recs):
                    if isinstance(rr, dict) and rr.get("up_hmac16"):
                        t_up_l[ri] = int(str(rr["up_hmac16"])[:8], 16) & 0x7FFFFFFF
                    elif isinstance(rr, dict) and rr.get("up_mid") is not None:
                        t_up_l[ri] = int(rr["up_mid"]) & 0x7FFFFFFF
                    elif isinstance(rr, dict) and rr.get("up_id") is not None:
                        t_up_l[ri] = int(rr["up_id"]) & 0x7FFFFFFF

                # 2. Independent Video `cal_fit_v5` OOF for `meta_av` (aligned by `window_id` / `bvid`, real `up_mid`!)
                omni_rec_by_key: Dict[str, Dict[str, Any]] = {}
                for rr in cal_omni_recs:
                    if not isinstance(rr, dict):
                        continue
                    for rk in ("window_id", "bvid", "video_id"):
                        rv = rr.get(rk)
                        if rv:
                            omni_rec_by_key[str(rv)] = rr
                av_z_l, av_y_l, av_up_l = [], [], []
                o_meta_recs: List[Dict[str, Any]] = []
                omni_meta_matched = 0
                omni_meta_total = 0
                with torch.no_grad():
                    for ob in o_cal_eval:
                        wb = _move_omni_batch_for_model(ob, device)
                        wb["mel"] = _mel_from_omni_batch(ob, mel_ext, device, stage=st_name, training=False)
                        out_o = model.forward_omni(wb, is_live=False, run_sys2=True)
                        z_v = (out_o["promo_logit_1hz"].float().amax(dim=-1) + out_o["z_sys2_delta"].float().squeeze(-1)).detach().cpu().numpy().reshape(-1)
                        y_v = (wb["promo_y"].float().amax(dim=-1).detach().cpu().numpy().reshape(-1) > 0.5).astype(np.float64)
                        av_z_l.append(z_v)
                        av_y_l.append(y_v)
                        w_ids_o = ob.get("window_id", [])
                        up_ten = ob["up_mid"] if ("up_mid" in ob and isinstance(ob["up_mid"], torch.Tensor)) else (
                            ob["up_id"] if ("up_id" in ob and isinstance(ob["up_id"], torch.Tensor)) else None
                        )
                        for ri in range(z_v.size):
                            uid = int(up_ten[ri].item()) if up_ten is not None else -1
                            av_up_l.append(uid)
                            wid_s = str(w_ids_o[ri]) if ri < len(w_ids_o) else ""
                            base_vid = re.sub(r"(?:_c\d+)?_(?:t|w)\d+$", "", wid_s)
                            matched_rec = omni_rec_by_key.get(wid_s) or omni_rec_by_key.get(base_vid)
                            omni_meta_total += 1
                            if matched_rec is not None:
                                omni_meta_matched += 1
                                o_meta_recs.append(matched_rec)
                            else:
                                o_meta_recs.append({})
                omni_meta_match_rate = float(omni_meta_matched) / float(max(1, omni_meta_total))
                if (not args.smoke_test) and omni_meta_total > 0 and omni_meta_matched == 0:
                    raise ValueError(
                        f"m3b-sys2: 0/{omni_meta_total} video OOF windows matched cal_omni_recs for meta_av features "
                        "(refusing silent all-zero fallback!)."
                    )
                za_arr = np.concatenate(av_z_l) if av_z_l else np.zeros((0,), dtype=np.float64)
                ya_arr = np.concatenate(av_y_l) if av_y_l else np.zeros((0,), dtype=np.float64)
                mo_feats = extract_meta_features_v500(o_meta_recs, head="av") if za_arr.size > 0 else {}

                n_q3_clean = int(len(t_zq3_l))
                if zf_arr.size == 0 or n_q3_clean == 0:
                    if not args.smoke_test:
                        raise ValueError(
                            f"m3b-sys2: cannot emit calib_oof_v500.npz (zf_arr.size={zf_arr.size}, n_q3_clean={len(t_zq3_l)}). "
                            "Non-smoke calibration requires non-empty text cal_fit OOF and clean Q3 rows."
                        )
                else:
                    oof_p = work_dir / "calib_oof_v500.npz"
                    tmp_oof = oof_p.with_name(oof_p.stem + f".{os.getpid()}.tmp.npz")
                    with open(tmp_oof, "wb") as f_oof:
                        np.savez(
                            f_oof,
                            z_q3=np.asarray(t_zq3_l, dtype=np.float64),
                            texts_q3=np.asarray(t_tq3_l),
                            z_fit=zf_arr,
                            y_fit=yf_arr,
                            meta_x48_fit=mt_feats["meta_x48"].numpy().astype(np.float32),
                            meta_m7_fit=mt_feats["meta_m7"].numpy().astype(np.float32),
                            z_promo_fit=zp_arr,
                            y_promo_fit=yp_arr,
                            meta_x20_fit=mt_feats["meta_x20"].numpy().astype(np.float32),
                            meta_m5_fit=mt_feats["meta_m5"].numpy().astype(np.float32),
                            z_av_fit=za_arr,
                            y_av_fit=ya_arr,
                            meta_x37_fit=(mo_feats["meta_x37"].numpy().astype(np.float32) if "meta_x37" in mo_feats else np.zeros((0, 37), dtype=np.float32)),
                            meta_m6_fit=(mo_feats["meta_m6"].numpy().astype(np.float32) if "meta_m6" in mo_feats else np.zeros((0, 6), dtype=np.float32)),
                            up_ids=np.asarray(t_up_l, dtype=np.int64),
                            av_up_ids=np.asarray(av_up_l, dtype=np.int64),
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
                "n_q3_clean": n_q3_clean,
                "omni_meta_match_rate": round(omni_meta_match_rate, 6),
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
                    av_up_ids_m = up_ids_m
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
                    av_up_ids_m: Optional[List[int]] = (
                        np.asarray(oof_npz["av_up_ids"], dtype=np.int64).tolist()
                        if "av_up_ids" in oof_npz.files else None
                    )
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
                # 3. Exact inductive Venn-Abers K=256 FP32 IVAP LUT (`3,072 B`, zero FP16 LUT, unified `z_bin = z_ai + ln(2)`)
                ivap = fit_host_fp32_ivap_lut_v500(zf + math.log(2.0), yf)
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
                    av_up_ids=av_up_ids_m,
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
                    "ivap_space": "z_bin",
                    "ivap_f32_bytes": len(ivap_raw),
                    "ivap_f32_sha256": ivap_sha,
                    "ivap_knots_sha256": ivap_sha,
                    "ivap_f32_b64": base64.b64encode(ivap_raw).decode("ascii"),
                    "ivap": {"bytes": len(ivap_raw), "sha256": ivap_sha, "space": "z_bin"},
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
                if not args.smoke_test:
                    if (not args.vocab_path) or (not Path(args.vocab_path).is_file()):
                        raise ValueError("Non-smoke m4b-calib-meta requires real --vocab-path (never ship stub vocab!).")
                    if (not args.charlm_path) or (not Path(args.charlm_path).is_file()):
                        raise ValueError("Non-smoke m4b-calib-meta requires real --charlm-path (never ship stub charlm!).")
                out_bundle_dir = Path(args.out_dir) if args.out_dir else (work_dir / "release_pack_v500")
                exp_rep = export_v500_bootable_bundle(
                    cpu_model, out_bundle_dir, manifest=bundle_manifest,
                    charlm_path=args.charlm_path, vocab_path=args.vocab_path,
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
    _optimizer_step_with_guards(model, opt, scaler=scaler)
    return float(loss.detach().item())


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
    _optimizer_step_with_guards(model, opt, scaler=scaler)
    return float(loss.detach().item())


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Single-GPU Adaptive Trainer")
    ap.add_argument("--stage", choices=STAGE_NAMES_V500, default="all")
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
