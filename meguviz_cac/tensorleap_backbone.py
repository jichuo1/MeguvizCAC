# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""TensorLeap sm_80 / sm_89 / sm_120 (RTX PRO 6000 Blackwell & A100) Zero-Copy Backbone Plugins + v0.6 VRAM Dividends.

Designed for MeguvizCAC v3.2.0+ (`ElectraVarlenBridge`) and v5.0.0+ (`PreLnVarlenBridge`):
- Single-GPU primary target: NVIDIA RTX PRO 6000 Blackwell (`sm_120`/`sm_121`, 96GB GDDR7, 503.8T BF16-FP32).
- Single-GPU secondary target: NVIDIA A100 (`sm_80`, 40G/80G, BF16-only 312T — FP8 hard-forbidden!).
- Local parity target: Ada Lovelace (`sm_89`, RTX 4060 Ti). Hopper/B200 (`sm_90`/`sm_100`) also supported.
- Zero-copy PyTorch-stream `torch.autograd.Function` delegating varlen Tensor Core FlashAttention-2 & cuBLASLt kernels
  to TensorLeap (with automatic native full-rate BF16->FP32 FA2 on PRO/A100 silicon, and zero DDP/NCCL overhead).
- 100% reentrant via caller-owned `saved_acts` uint8 GPU tensor (safe for simultaneous multi-view passes in one backward).
- 100% LARDO QAT STE compatible (legacy `W8/U4/NF4/any4/U3` for v3.2.0; `forbid_sub8=True` `W8/W8PerRow` for v5.0.0).
- Automatic graceful fallback to native PyTorch on CPU, unsupported GPUs, missing `tensorleap_py`,
  non-prefix-contiguous masks, or `torch.onnx.is_in_onnx_export()`.
- Includes `v0.6` VRAM Quality Dividends:
  1. `VramHardNegBankPaucV320`: L1-compliant `hu_nonq3`-only 16K/32K GPU hard-negative bank TopPush pAUC.
  2. `VramMultiEmaSoupV320`: Zero-I/O GPU Multi-EMA tracks + same-basin snapshots + `cal_fit`-only GPU-Soup.
  3. `QatTailSamHelper`: Lightweight in-place tail-phase SAM perturbation for Stage 3a QAT flat minima.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import tensorleap_py as _tensorleap_py
    _TENSORLEAP_IMPORT_ERR: Optional[BaseException] = None
except Exception as _exc:
    _tensorleap_py = None
    _TENSORLEAP_IMPORT_ERR = _exc

_BRIDGE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_PRELN_BRIDGE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_ARCH_CHECK_CACHE: Dict[int, Tuple[bool, str]] = {}
_PRELN_ARCH_CHECK_CACHE: Dict[int, Tuple[bool, str]] = {}
_SM120_SAFETY_APPLIED: Dict[int, Dict[str, Any]] = {}
_CUDA13_WARNED_DEVICES: set = set()
_EVAL_SAVED_ACTS_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
# Version-keyed LoRA `W_eff` refresh signatures (zero tensor/module refs!) so `fuse_preln_lora_weff`
# runs strictly 1x per optimizer step even if called before each microbatch / grad-accum forward.
_LORA_WEFF_CACHE: Dict[int, Tuple[Any, ...]] = {}
QAT_FLAG_NO_DECAY = 1
_REQUIRED_OPTIM_PARAM_KEYS: Tuple[str, ...] = (
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "inv_bias_corr1",
    "inv_bias_corr2",
    "max_grad_norm",
    "ema_decay",
    "use_ema",
    "skip_update",
    "grad_scale",
)
# Explicit scoped cache populated ONLY inside `with tensorleap_frozen_eval_weights(model):`
# Keyed by `(dev_idx, tag, param_sig)` where `param_sig` captures `(data_ptr, _version)` per param
# so even in-place `copy_()` / `add_()` inside a scope immediately invalidates stale slabs!
_SCOPED_EVAL_WEIGHT_CACHE: Dict[int, Dict[Tuple[Any, ...], Tuple[torch.Tensor, List[List[int]]]]] = {}


def invalidate_scoped_eval_cache(model_or_blocks: Optional[Any] = None) -> None:
    """Evict scoped BF16 eval slabs & LoRA `W_eff` version tags for a model/blocks (or all scopes if None)."""
    if model_or_blocks is None:
        _SCOPED_EVAL_WEIGHT_CACHE.clear()
        _LORA_WEFF_CACHE.clear()
        return
    if isinstance(model_or_blocks, nn.Module):
        for mod in model_or_blocks.modules():
            mid = id(mod)
            _SCOPED_EVAL_WEIGHT_CACHE.pop(mid, None)
            _LORA_WEFF_CACHE.pop(mid, None)
    else:
        oid = id(model_or_blocks)
        _SCOPED_EVAL_WEIGHT_CACHE.pop(oid, None)
        _LORA_WEFF_CACHE.pop(oid, None)


def _sig_has_kw(fn: Any, kw: str) -> bool:
    if fn is None:
        return False
    try:
        import inspect as _inspect

        return kw in _inspect.signature(fn).parameters
    except (ValueError, TypeError):
        txt = getattr(fn, "__text_signature__", None) or ""
        return (f"{kw}=" in txt) or (f"{kw}:" in txt) or (f"{kw}," in txt) or (f"{kw})" in txt)


def _param_cache_signature(flat_params: Sequence[Optional[torch.Tensor]]) -> Tuple[Optional[Tuple[int, int]], ...]:
    return tuple(None if t is None else (int(t.data_ptr()), int(t._version)) for t in flat_params)


def _is_tracing_or_compiling() -> bool:
    return bool(
        torch.onnx.is_in_onnx_export()
        or torch.jit.is_tracing()
        or (hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling())
    )


def _get_eval_saved_acts_buf(device: torch.device, raw_stream: int, act_bytes: int) -> torch.Tensor:
    dev_idx = _active_dev_index(device)
    key = (dev_idx, int(raw_stream))
    buf = _EVAL_SAVED_ACTS_CACHE.get(key)
    need = max(256, int(act_bytes))
    if buf is None or buf.device != device or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.uint8, device=device)
        _EVAL_SAVED_ACTS_CACHE[key] = buf
    return buf


def _resolve_scoped_block_list(model: Any) -> Optional[Any]:
    for attr in ("blocks", "preln_blocks", "layers"):
        obj = getattr(model, attr, None)
        if obj is not None:
            return obj
    if isinstance(model, nn.ModuleList):
        return model
    return None


@contextlib.contextmanager
def tensorleap_frozen_eval_weights(model: nn.Module) -> Iterator[None]:
    """Scope zero-cast BF16 weight slab reuse for multi-batch eval / 400K Hard-Mining (auto-cleared on exit)."""
    blocks = _resolve_scoped_block_list(model)
    if blocks is None:
        yield
        return
    bid = id(blocks)
    already = bid in _SCOPED_EVAL_WEIGHT_CACHE
    if not already:
        _SCOPED_EVAL_WEIGHT_CACHE[bid] = {}
    try:
        yield
    finally:
        if not already:
            _SCOPED_EVAL_WEIGHT_CACHE.pop(bid, None)


def _ensure_cuda_root_env() -> None:
    """Auto-expose Python's `nvidia` wheel root to TensorLeap Rust loaders on Linux/Windows containers."""
    if os.environ.get("TENSORLEAP_CUDA_ROOT", "").strip():
        return
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            nv_dir = Path(list(spec.submodule_search_locations)[0])
            if nv_dir.is_dir():
                os.environ["TENSORLEAP_CUDA_ROOT"] = str(nv_dir.parent)
    except Exception:
        pass

_SUPPORTED_SM_FAMILIES = {(8, 0), (8, 6), (8, 7), (8, 9), (9, 0), (10, 0), (10, 1), (10, 3), (12, 0), (12, 1)}
_FP8_BANNED_STAGES = frozenset({"m2a", "m2b", "m3a", "m3b", "m4a", "qat", "soup", "wsd_fork"})
_FORBIDDEN_SUB8_MODES = frozenset({"u4", "nf4", "any4", "u3"})
_PRO_TOKEN_RE = None


def is_tensorleap_supported_sm(major: int, minor: int) -> bool:
    """Return True for `sm_80/86/87/89` and `sm_90+` (future `sm_130+` resolves via forward-compat PTX)."""
    maj, minr = int(major), int(minor)
    fn = getattr(_tensorleap_py, "supports_sm", None) if _tensorleap_py is not None else None
    if fn is not None:
        try:
            return bool(fn(maj, minr))
        except Exception:
            pass
    return (maj, minr) in _SUPPORTED_SM_FAMILIES or maj >= 9


def is_tensorleap_fp8_supported_sm(major: int, minor: int) -> bool:
    """Return True iff the GPU SM has native FP8 E4M3 Tensor Cores (`sm_89+`; strictly False on `sm_80/86/87`!)."""
    maj, minr = int(major), int(minor)
    fn = getattr(_tensorleap_py, "supports_fp8", None) if _tensorleap_py is not None else None
    if fn is not None:
        try:
            return bool(fn(maj, minr))
        except Exception:
            pass
    return (maj == 8 and minr >= 9) or maj >= 9


def _active_dev_index(device: Optional[torch.device] = None) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    return int(device.index) if device.index is not None else int(torch.cuda.current_device())


def configure_blackwell_sm120_safety(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Enforce NVIDIA #7165099 (`pytorch#207005`) safety guards on RTX PRO 6000 Blackwell (`sm_120`/`sm_121`).

    Unconditionally disables `allow_bf16_reduced_precision_reduction` on `sm_120+` and records CUDA 13.x warnings
    (matched CUDA 12.8/12.9 preferred; set `NVIDIA_TF32_OVERRIDE=0` for FP32 teacher/PCA/BN-fold/eval passes).
    """
    cuda_ver = str(getattr(torch.version, "cuda", "") or "")
    cuda13_warn = cuda_ver.startswith("13.")
    if not torch.cuda.is_available():
        return {
            "is_sm120": False,
            "allow_bf16_reduced_precision_reduction": None,
            "cuda_version": cuda_ver,
            "cuda13_warn": cuda13_warn,
            "preferred_cuda": "12.8/12.9",
            "nvidia_tf32_override_fp32_eval": "0",
            "attn_impl": "sdpa_fa2",
            "reject_fa3_fa4": True,
        }
    if device is not None and device.type != "cuda":
        return {
            "is_sm120": False,
            "allow_bf16_reduced_precision_reduction": None,
            "cuda_version": cuda_ver,
            "cuda13_warn": False,
            "preferred_cuda": "12.8/12.9",
            "nvidia_tf32_override_fp32_eval": "0",
            "attn_impl": "sdpa_fa2",
            "reject_fa3_fa4": True,
        }
    dev_idx = _active_dev_index(device)
    props = torch.cuda.get_device_properties(dev_idx)
    major = int(props.major)
    is_sm120 = major == 12
    if is_sm120:
        os.environ.setdefault("TENSORLEAP_PREFER_CUDA12", "1")
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if cuda13_warn and dev_idx not in _CUDA13_WARNED_DEVICES:
            _CUDA13_WARNED_DEVICES.add(dev_idx)
            warnings.warn(
                f"Detected CUDA {cuda_ver} on Blackwell sm_120 (cuda:{dev_idx}); NVIDIA #7165099 affects "
                "cuBLASLt 13.0/13.1. Matched CUDA 12.8/12.9 is preferred; TENSORLEAP_PREFER_CUDA12=1 and "
                "allow_bf16_reduced_precision_reduction=False have been applied.",
                RuntimeWarning,
                stacklevel=2,
            )
    info: Dict[str, Any] = {
        "is_sm120": is_sm120,
        "allow_bf16_reduced_precision_reduction": False if is_sm120 else bool(
            getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)
        ),
        "cuda_version": cuda_ver,
        "cuda13_warn": bool(is_sm120 and cuda13_warn),
        "preferred_cuda": "12.8/12.9",
        "nvidia_tf32_override_fp32_eval": "0",
        "attn_impl": "sdpa_fa2",
        "reject_fa3_fa4": bool(is_sm120),
    }
    _SM120_SAFETY_APPLIED[dev_idx] = info
    return info


def resolve_tensorleap_precision(
    mode: str,
    device: Optional[torch.device] = None,
    *,
    any_qat: bool = False,
    has_lora: bool = False,
    base_frozen: bool = False,
    stage: Optional[str] = None,
    for_preln: bool = False,
    allow_sm89_fp8_test: bool = False,
) -> str:
    """Resolve & validate TensorLeap precision mode (`bf16` unconditional default).

    Wave-2 `FP8` policy on `PreLnVarlenBridge`: strictly opt-in and restricted to `f32acc`
    architectures (`sm_120`/`sm_90`/`sm_100` or pro workstation GPUs), hard-banned on `sm_80` A100,
    consumer `sm_89` (`f16acc`, unless `allow_sm89_fp8_test=True` for isolated synthetic parity),
    and all QAT / LoRA / frozen-base / M2..M4 / Soup stages.
    """
    m = str(mode or "off").lower().strip()
    if m == "off":
        return "off"
    if m == "auto":
        return "bf16"
    if m not in ("fp32", "bf16", "fp8"):
        raise ValueError(f"Unsupported TensorLeap precision mode='{mode}'. Expected off/auto/fp32/bf16/fp8.")
    if m == "fp8":
        if (device is None or device.type == "cuda") and torch.cuda.is_available():
            dev_idx = _active_dev_index(device)
            props = torch.cuda.get_device_properties(dev_idx)
            maj, minr = int(props.major), int(props.minor)
            if not is_tensorleap_fp8_supported_sm(maj, minr):
                raise ValueError(
                    f"TensorLeap precision='fp8' is FORBIDDEN on {props.name} (sm_{maj}{minr}); use 'bf16' or 'fp32'."
                )
            if for_preln:
                up_name = str(props.name or "").upper()
                is_pro = _gpu_is_pro(str(props.name), maj)
                # All GA102 sm_86/87 & consumer GeForce sm_89/120 have 1:2 bf16->f32; pro sm_80/89/90/100+/PRO-120 & DC sm_110+ qualify (#476/#507).
                full_rate_f32_acc = bool(
                    (is_pro and ((maj == 8 and minr in (0, 9)) or maj >= 9))
                    or (maj >= 11 and "GEFORCE" not in up_name and "RTX" not in up_name)
                )
                det_fn = getattr(_tensorleap_py, "detect_gpu_profile", None) if _tensorleap_py is not None else None
                if det_fn is not None:
                    try:
                        prof_d = det_fn(dev_idx)
                        if (
                            isinstance(prof_d, dict)
                            and "full_rate_f32_acc" in prof_d
                            and int(prof_d.get("sm_major", -1)) == maj
                            and int(prof_d.get("sm_minor", -1)) == minr
                            and str(prof_d.get("name", "")) == str(props.name)
                        ):
                            full_rate_f32_acc = bool(prof_d["full_rate_f32_acc"])
                    except Exception:
                        pass
                if not full_rate_f32_acc and not (allow_sm89_fp8_test and maj == 8 and minr == 9):
                    raise ValueError(
                        f"PreLnVarlenBridge precision='fp8' is FORBIDDEN on consumer/half-rate {props.name} (sm_{maj}{minr}); "
                        "requires datacenter/pro sm_90/sm_100/sm_120 f32acc (use 'bf16' or 'fp32')."
                    )
        elif for_preln and not allow_sm89_fp8_test:
            raise ValueError("PreLnVarlenBridge precision='fp8' requires a verified sm_90/sm_100/sm_120 CUDA device.")
        st = str(stage or "").lower().strip()
        if any_qat or has_lora or base_frozen or st in _FP8_BANNED_STAGES:
            raise ValueError(
                f"TensorLeap precision='fp8' is FORBIDDEN for QAT/LoRA/frozen-base/stage='{st}'; use 'bf16' or 'fp32'."
            )
        if for_preln and _is_tracing_or_compiling():
            raise ValueError("PreLnVarlenBridge precision='fp8' is FORBIDDEN during ONNX export / tracing / torch.compile.")
    return m


def _gpu_is_pro(name: str, major: int) -> bool:
    """Word-boundary pro/datacenter silicon check (`GEFORCE` always False; avoids `L4`/`A10`/`H20` substring collisions)."""
    import re as _re

    global _PRO_TOKEN_RE
    if _PRO_TOKEN_RE is None:
        _PRO_TOKEN_RE = _re.compile(
            r"\b(?:PRO|QUADRO|TESLA|DATACENTER|H100|H200|H20|H800|B100|B200|B300|GB200|GB300|GB10|"
            r"A100|A800|A40|A30|A16|A10|A10G|A10M|L40S|L40|L4|L20|A6000|A5500|A5000|A4500|A4000|"
            r"RTX\s+(?:6000|5880|5000|4500|4000|2000)\s*(?:ADA|BLACKWELL|PRO)?|"
            r"RTX\s+A\d+)\b",
            _re.IGNORECASE,
        )
    up = str(name or "").upper()
    if "GEFORCE" in up:
        return False
    return bool(_PRO_TOKEN_RE.search(up)) or (major in (9, 10) and "RTX" not in up)


def recommend_v320_hw_profile(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Return hardware-aware MeguvizCAC v3.2.0 tuning recommendations for the active CUDA GPU."""
    if (device is not None and device.type != "cuda") or (not torch.cuda.is_available()):
        return {
            "tier": "cpu",
            "micro_bs": 32,
            "grad_accum": 8,
            "mine_bs": 128,
            "pauc_bank_cap": 16384,
            "backbone": "off",
            "supports_fp8": False,
        }
    dev_idx = _active_dev_index(device)
    props = torch.cuda.get_device_properties(dev_idx)
    major, minor = int(props.major), int(props.minor)
    sm_count = int(props.multi_processor_count)
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    name = str(props.name)
    is_pro = _gpu_is_pro(name, major)
    has_fp8 = is_tensorleap_fp8_supported_sm(major, minor)
    if major == 12 and is_pro and vram_gb >= 64.0:
        # NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, 188 SMs, 128MB L2, 503.8T BF16-FP32 / 1008T FP8)
        return {
            "tier": "blackwell-pro-6000",
            "name": name,
            "sm": f"sm_{major}{minor}",
            "sm_count": sm_count,
            "vram_gb": round(vram_gb, 1),
            "micro_bs": 256,
            "grad_accum": 1,
            "mine_bs": 512,
            "pauc_bank_cap": 32768,
            "backbone": "bf16",
            "supports_fp8": has_fp8,
            "full_rate_f32_acc": True,
        }
    # Check Ampere A100 (sm_80, 108 SMs < 120!) BEFORE the >=120 SM tier so A100 never falls through.
    if major == 8 and minor == 0:
        is_80g = vram_gb >= 64.0
        return {
            "tier": "ampere-a100-80g" if is_80g else "ampere-a100-40g",
            "name": name,
            "sm": f"sm_{major}{minor}",
            "sm_count": sm_count,
            "vram_gb": round(vram_gb, 1),
            "micro_bs": 128 if is_80g else 64,
            "grad_accum": 2 if is_80g else 4,
            "mine_bs": 512 if is_80g else 256,
            "pauc_bank_cap": 16384,
            "backbone": "bf16",
            "supports_fp8": False,
            "full_rate_f32_acc": True,
        }
    if vram_gb >= 40.0 and sm_count >= 120:
        # High-SM 48GB workstation GPUs (e.g., RTX 6000 Ada 48GB / RTX 5090 32GB+)
        return {
            "tier": "high-sm-48g",
            "name": name,
            "sm": f"sm_{major}{minor}",
            "sm_count": sm_count,
            "vram_gb": round(vram_gb, 1),
            "micro_bs": 128,
            "grad_accum": 2,
            "mine_bs": 512,
            "pauc_bank_cap": 16384,
            "backbone": "bf16",
            "supports_fp8": has_fp8,
            "full_rate_f32_acc": is_pro,
        }
    return {
        "tier": "workstation-16g-24g",
        "name": name,
        "sm": f"sm_{major}{minor}",
        "sm_count": sm_count,
        "vram_gb": round(vram_gb, 1),
        "micro_bs": 64,
        "grad_accum": 4,
        "mine_bs": 256,
        "pauc_bank_cap": 16384,
        "backbone": "bf16",
        "supports_fp8": has_fp8,
        "full_rate_f32_acc": is_pro,
    }


def recommend_v500_hw_profile(
    device: Optional[torch.device] = None,
    *,
    free_vram_gb_post_alloc: Optional[float] = None,
    apply_sm120_safety: bool = True,
) -> Dict[str, Any]:
    """Single-GPU MeguvizCAC v5.0.0 profile (Primary: PRO 6000 96GB sm_120; Secondary: A100 80G/40G sm_80; 0 DDP!).

    NOTE: `full_vram_ring_audio_i16` (42.915 GiB pre-AGC i16 PCM ring) MUST be evaluated against
    `free_vram_gb_post_alloc` queried AFTER model + teacher + optimizer allocations (`>= 64.0 GiB`).
    """
    if (device is not None and device.type != "cuda") or (not torch.cuda.is_available()):
        return {
            "tier": "cpu",
            "precision": "off",
            "backbone": "off",
            "supports_fp8": False,
            "full_rate_f32_acc": False,
            "ddp": False,
            "tp": 1,
            "full_vram_ring_text": False,
            "full_vram_ring_audio_i16": False,
            "audio_i16_ring_gib": 42.915,
            "min_free_vram_gib_for_audio_ring": 64.0,
        }
    dev_idx = _active_dev_index(device)
    props = torch.cuda.get_device_properties(dev_idx)
    major, minor = int(props.major), int(props.minor)
    sm_count = int(props.multi_processor_count)
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    name = str(props.name)
    is_pro = _gpu_is_pro(name, major)
    has_fp8 = is_tensorleap_fp8_supported_sm(major, minor)

    safety = configure_blackwell_sm120_safety(torch.device("cuda", dev_idx)) if apply_sm120_safety else {
        "is_sm120": major == 12,
        "allow_bf16_reduced_precision_reduction": False if major == 12 else None,
        "cuda_version": str(getattr(torch.version, "cuda", "") or ""),
        "cuda13_warn": bool(major == 12 and str(getattr(torch.version, "cuda", "") or "").startswith("13.")),
        "preferred_cuda": "12.8/12.9",
        "nvidia_tf32_override_fp32_eval": "0",
        "attn_impl": "sdpa_fa2",
        "reject_fa3_fa4": major == 12,
    }

    if free_vram_gb_post_alloc is None:
        try:
            free_b, _ = torch.cuda.mem_get_info(dev_idx)
            free_gib = float(free_b) / (1024.0 ** 3)
        except Exception:
            free_gib = 0.0
    else:
        free_gib = float(free_vram_gb_post_alloc)
    audio_ring_ok = free_gib >= 64.0

    common = {
        "name": name,
        "sm": f"sm_{major}{minor}",
        "sm_count": sm_count,
        "vram_gb": round(vram_gb, 1),
        "free_vram_gib": round(free_gib, 1),
        "precision": "bf16",
        "backbone": "bf16",
        "ddp": False,
        "tp": 1,
        "audio_i16_ring_gib": 42.915,
        "min_free_vram_gib_for_audio_ring": 64.0,
        "ring_tier_check_note": "Evaluate free_vram_bytes AFTER model + teacher + optimizer allocations.",
        **safety,
    }

    if major == 12 and is_pro and vram_gb >= 64.0:
        return {
            **common,
            "tier": "blackwell-pro-6000",
            "supports_fp8": has_fp8,
            "fp8_plateau_opt_in_only": True,
            "full_rate_f32_acc": True,
            "splitk_canary": True,
            "large_bias_canary": True,
            "stage0_bs": 512,
            "m1_bs": 512,
            "m2a_bs": 128,
            "m2b_bs": 256,
            "m3a_bs": 256,
            "m4a_bs": 256,
            "m3b_bs": 128,
            "grad_accum": 1,
            "mine_bs": 512,
            "pauc_bank_cap": 32768,
            "full_vram_ring_text": True,
            "full_vram_ring_audio_i16": audio_ring_ok,
        }
    if major == 8 and minor == 0:
        is_80g = vram_gb >= 64.0
        return {
            **common,
            "tier": "ampere-a100-80g" if is_80g else "ampere-a100-40g",
            "supports_fp8": False,
            "fp8_plateau_opt_in_only": False,
            "full_rate_f32_acc": True,
            "splitk_canary": True,
            "large_bias_canary": False,
            "stage0_bs": 128,
            "stage0_grad_accum": 4,
            "m1_bs": 128,
            "m2a_bs": 128 if is_80g else 64,
            "m2b_bs": 256 if is_80g else 128,
            "m3a_bs": 128 if is_80g else 64,
            "m4a_bs": 128 if is_80g else 64,
            "m3b_bs": 64,
            "grad_accum": 2 if is_80g else 4,
            "mine_bs": 512 if is_80g else 256,
            "pauc_bank_cap": 16384,
            "full_vram_ring_text": True,
            "full_vram_ring_audio_i16": bool(is_80g and audio_ring_ok),
            "emergency_eval_only": not is_80g,
        }
    return {
        **common,
        "tier": "workstation-16g-24g",
        "supports_fp8": has_fp8,
        "fp8_plateau_opt_in_only": bool(has_fp8 and (is_pro or major in (9, 10, 12))),
        "full_rate_f32_acc": is_pro,
        "splitk_canary": True,
        "large_bias_canary": major == 12,
        "stage0_bs": 64,
        "m1_bs": 64,
        "m2a_bs": 32,
        "m2b_bs": 64,
        "m3a_bs": 32,
        "m4a_bs": 32,
        "m3b_bs": 32,
        "grad_accum": 4,
        "mine_bs": 256,
        "pauc_bank_cap": 16384,
        "full_vram_ring_text": False,
        "full_vram_ring_audio_i16": False,
        "local_parity_only": True,
    }


_STAGE_TARGET_EFF_BS: Dict[str, int] = {
    "stage0": 512,
    "m1": 512,
    "m2a": 128,
    "m2b": 256,
    "m3a": 256,
    "m4a": 256,
    "m3b": 128,
}


def _snap_divisor_pow2(raw_bs: int, target_eff_bs: int) -> int:
    tgt = max(1, int(target_eff_bs))
    cap = max(1, min(int(raw_bs), tgt))
    bs = 1
    while (bs * 2) <= cap and (tgt % (bs * 2) == 0):
        bs *= 2
    return bs


def _classify_fallback_profile(
    device_id: int,
    name: str,
    sm_major: int,
    sm_minor: int,
    sm_count: int,
    total_vram_bytes: int,
    free_vram_bytes: int,
) -> Dict[str, Any]:
    """Pure-Python mirror of `driver.rs::classify_gpu_profile` used only when `.pyd` is absent or in CPU tests."""
    maj, minr = int(sm_major), int(sm_minor)
    up = str(name or "").upper()
    is_pro = _gpu_is_pro(name, maj)
    is_dc = bool(is_pro or (maj >= 11 and "GEFORCE" not in up and "RTX" not in up))
    supported = (maj, minr) in _SUPPORTED_SM_FAMILIES or maj >= 9
    has_fp8 = (maj == 8 and minr >= 9) or maj >= 9
    # GA102 sm_86/87 (even A40/A10/RTX A6000) & consumer GeForce sm_89/120 have half-rate bf16->f32;
    # pro sm_80/89/90/100+/PRO-120 and future non-GeForce/non-RTX sm_110+ DC qualify (#476/#507).
    full_rate_f32_acc = bool(
        (is_pro and ((maj == 8 and minr in (0, 9)) or maj >= 9))
        or (maj >= 11 and "GEFORCE" not in up and "RTX" not in up)
    )
    prefer_cublaslt_fp8 = bool(has_fp8 and full_rate_f32_acc)
    if not supported:
        fa_mode = "sdpa_fallback"
        fallback_reason = f"SM {maj}.{minr} ({name}) requires native-bridge fallback to PyTorch SDPA"
    elif full_rate_f32_acc:
        fa_mode = "f32_acc"
        fallback_reason = None
    else:
        fa_mode = "fp16_acc"
        fallback_reason = None
    return {
        "device_id": int(device_id),
        "name": str(name),
        "sm_major": maj,
        "sm_minor": minr,
        "sm_arch": f"sm_{maj}{minr}",
        "is_pro_silicon": bool(is_pro),
        "is_datacenter": bool(is_dc),
        "sm_count": int(sm_count),
        "free_vram_bytes": int(free_vram_bytes),
        "total_vram_bytes": int(total_vram_bytes),
        "supported": bool(supported),
        "supports_native_bridge": bool(supported),
        "native_bf16": bool(maj >= 8),
        "supports_fp8": bool(has_fp8),
        "full_rate_f32_acc": bool(full_rate_f32_acc),
        "prefer_cublaslt_fp8": bool(prefer_cublaslt_fp8),
        "fa_mode": fa_mode,
        "fp8_max": 448.0 if prefer_cublaslt_fp8 else (12.0 if has_fp8 else 0.0),
        "prefer_cuda12": bool(maj == 12),
        "disable_inplace_bias_splitk": bool(maj == 12),
        "fallback_reason": fallback_reason,
    }


def _parse_env_bool(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def auto_configure_backbone_for_gpu(
    device: Optional[torch.device] = None,
    *,
    stage: str = "stage0",
    param_count: int = 23_058_180,
    seq_len: int = 256,
    hidden_dim: int = 384,
    n_layers: int = 12,
    n_heads: int = 6,
    n_kv_heads: int = 6,
    ffn_dim: int = 1152,
    has_lora: bool = False,
    is_qat: bool = False,
    base_frozen: bool = False,
    allow_fp8_plateau: bool = False,
    dataset_bytes: int = 0,
    hw_profile_override: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Auto-detect GPU capabilities via generic TensorLeap `driver.rs` SSOT and emit safe MeguvizCAC v5.0.0 settings.

    Handles 20+ GPU profiles (`B200/GB200`, `H200`, `PRO 6000 96G`, `H20`, `H100`, `A100 80G/40G`,
    `L40S`, `A40/RTX A6000`, `RTX 5090/5080/4090/4080/3090`, `A10/L4`, `RTX 4060 Ti 16G/8G`,
    future `sm_130+`), graceful zero-crash `T4 (sm_75)` / `V100 (sm_70)` PyTorch SDPA FP16 fallback
    (`requires_grad_scaler=True`), and CPU-only (`pytorch_cpu`, FP32). Honors explicit env overrides
    while still rejecting unsafe overrides (`fp8` on `sm_75/80/86`/consumer `sm_89`/GeForce `sm_120`/QAT/LoRA).
    """
    env_map = os.environ if env is None else env
    st = str(stage or "stage0").lower().strip()
    target_eff_bs = int(_STAGE_TARGET_EFF_BS.get(st, 256))
    overridden: List[str] = []

    if hw_profile_override is None and ((device is not None and device.type != "cuda") or (not torch.cuda.is_available())):
        micro_bs = _snap_divisor_pow2(32, target_eff_bs)
        ga = target_eff_bs // micro_bs
        cfg_cpu: Dict[str, Any] = {
            "backend": "pytorch_cpu",
            "use_tensorleap": False,
            "supports_native_bridge": False,
            "tier": "cpu",
            "name": "CPU",
            "sm": "cpu",
            "sm_count": 0,
            "total_vram_gib": 0.0,
            "free_vram_gib": 0.0,
            "precision": "fp32",
            "requires_grad_scaler": False,
            "fa_mode": "cpu_eager",
            "supports_fp8": False,
            "full_rate_f32_acc": False,
            "prefer_cublaslt_fp8": False,
            "stage": st,
            "target_effective_batch": target_eff_bs,
            "micro_bs": micro_bs,
            "grad_accum": ga,
            "effective_batch_size": micro_bs * ga,
            "recompute_ffn_up": False,
            "grad_ckpt": False,
            "bwd_start_layer_hint": 0,
            "pauc_bank_cap": 16384,
            "full_vram_ring_text": False,
            "full_vram_ring_audio_i16": False,
            "audio_i16_ring_gib": 42.915,
            "ddp": False,
            "tp": 1,
            "forbid_sub8": True,
            "disable_inplace_bias_splitk": False,
            "prefer_cuda12": False,
            "overridden_keys": overridden,
        }
        cfg_cpu["summary"] = f"[auto-gpu] CPU -> backend=pytorch_cpu precision=fp32 bs={micro_bs}x{ga}={micro_bs * ga}"
        return cfg_cpu

    # 1. Resolve hardware profile via Rust SSOT (`detect_gpu_profile`) or override/PyTorch fallback.
    prof: Optional[Dict[str, Any]] = None
    workload = {
        "param_count": int(param_count),
        "seq_len": int(seq_len),
        "hidden_dim": int(hidden_dim),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "ffn_dim": int(ffn_dim),
        "target_effective_batch": target_eff_bs,
        "has_lora": bool(has_lora),
        "is_qat": bool(is_qat),
        "base_frozen": bool(base_frozen),
        "allow_fp8_plateau": bool(allow_fp8_plateau),
        "dataset_bytes": int(dataset_bytes),
    }
    rec: Optional[Dict[str, Any]] = None
    dev_idx = 0 if hw_profile_override is not None else _active_dev_index(device)

    if hw_profile_override is not None:
        ov_p = dict(hw_profile_override)
        tot_b = int(ov_p["total_vram_bytes"])
        free_b = int(ov_p.get("free_vram_bytes", tot_b))
        if tot_b <= 0 or free_b > tot_b:
            raise ValueError(f"Invalid hw_profile_override VRAM: free={free_b}, total={tot_b}")
        prof = _classify_fallback_profile(
            int(ov_p.get("device_id", 0)),
            str(ov_p.get("name", "GPU")),
            int(ov_p["sm_major"]),
            int(ov_p["sm_minor"]),
            int(ov_p.get("sm_count", 1)),
            tot_b,
            free_b,
        )
        for _k, _v in ov_p.items():
            if _k in ("l2_cache_bytes", "max_persisting_l2_bytes", "optin_shmem_bytes", "driver_version"):
                prof[_k] = _v
        rec_fn = getattr(_tensorleap_py, "recommend_training_config", None) if _tensorleap_py is not None else None
        if rec_fn is not None:
            try:
                rec = dict(rec_fn(workload, 0, ov_p))
            except Exception:
                rec = None
    else:
        det_fn = getattr(_tensorleap_py, "detect_gpu_profile", None) if _tensorleap_py is not None else None
        rec_fn = getattr(_tensorleap_py, "recommend_training_config", None) if _tensorleap_py is not None else None
        if det_fn is not None:
            try:
                prof = dict(det_fn(dev_idx))
            except Exception:
                prof = None
        if rec_fn is not None:
            try:
                rec = dict(rec_fn(workload, dev_idx))
            except Exception:
                rec = None
        if prof is None:
            props = torch.cuda.get_device_properties(dev_idx)
            free_b, tot_b = int(props.total_memory), int(props.total_memory)
            try:
                fb, tb = torch.cuda.mem_get_info(dev_idx)
                free_b, tot_b = int(fb), int(tb)
            except Exception:
                pass
            prof = _classify_fallback_profile(
                dev_idx, str(props.name), int(props.major), int(props.minor),
                int(props.multi_processor_count), tot_b, free_b,
            )

    maj = int(prof["sm_major"])
    minr = int(prof["sm_minor"])
    name = str(prof["name"])
    tot_gib = float(prof["total_vram_bytes"]) / (1024.0 ** 3)
    free_gib = float(prof["free_vram_bytes"]) / (1024.0 ** 3)
    supported = bool(prof.get("supports_native_bridge", prof.get("supported", False)))
    is_pro = bool(prof.get("is_pro_silicon", _gpu_is_pro(name, maj)))
    has_fp8 = bool(prof.get("supports_fp8", is_tensorleap_fp8_supported_sm(maj, minr)))
    full_f32 = bool(prof.get("full_rate_f32_acc", False))
    pref_fp8 = bool(prof.get("prefer_cublaslt_fp8", False))

    if not supported:
        # Graceful zero-crash fallback (T4 sm_75, V100 sm_70, etc.): FP16 Tensor Cores + GradScaler + PyTorch SDPA!
        raw_bs = 32 if free_gib >= 12.0 else 16
        micro_bs = _snap_divisor_pow2(raw_bs, target_eff_bs)
        ga = target_eff_bs // micro_bs
        precision = "fp16" if (maj >= 7) else "fp32"
        backend = "pytorch_sdpa"
        recomp = True
        grad_ckpt = True
        pauc_bank = 8192
        text_ring = False
        audio_ring = False
        bwd_hint = 0
        fa_mode = str(prof.get("fa_mode", "sdpa_fallback"))
        tier = f"fallback-sm_{maj}{minr}"
    else:
        backend = "tensorleap_preln"
        if rec is not None and rec.get("precision") in ("bf16", "fp16", "fp8"):
            precision = str(rec["precision"])
        else:
            precision = "bf16"
        if allow_fp8_plateau and pref_fp8 and (not is_qat) and (not has_lora) and (not base_frozen) and (st not in _FP8_BANNED_STAGES):
            precision = "fp8"
        elif precision == "fp8" and not (pref_fp8 and (not is_qat) and (not has_lora) and (not base_frozen) and (st not in _FP8_BANNED_STAGES)):
            precision = "bf16"
        fa_mode = str(rec.get("fa_mode", prof.get("fa_mode", "f32_acc" if full_f32 else "fp16_acc"))) if rec is not None else str(prof.get("fa_mode", "fp16_acc"))
        if free_gib >= 72.0 and full_f32 and maj >= 9:
            raw_bs = 512 if ("H20" not in name.upper() or "H200" in name.upper()) else 256
            tier = "datacenter-flagship"
        elif maj == 8 and minr == 0:
            raw_bs = 128 if free_gib >= 50.0 else (64 if st in ("m2a", "m3b") or free_gib < 36.0 else 128)
            tier = "ampere-a100-80g" if tot_gib >= 64.0 else "ampere-a100-40g"
        elif free_gib >= 40.0:
            raw_bs = 256 if (maj == 8 and minr == 9 and is_pro) else 128
            tier = "datacenter-48g"
        elif free_gib >= 28.0:
            raw_bs = 128 if st not in ("m2a", "m3b") else 64
            tier = "workstation-32g"
        elif free_gib >= 19.0:
            raw_bs = 64
            tier = "workstation-24g"
        elif free_gib >= 11.0:
            raw_bs = 64 if st not in ("m2a", "m3b") else 32
            tier = "workstation-16g"
        else:
            raw_bs = 16
            tier = "entry-8g"
        if rec is not None and int(rec.get("micro_batch_size", 0)) > 0:
            # Prefer conservative min when multi-tenant free_vram is tighter than nominal capacity.
            raw_bs = min(raw_bs, int(rec["micro_batch_size"])) if free_gib < 14.0 else raw_bs
        micro_bs = _snap_divisor_pow2(raw_bs, target_eff_bs)
        ga = target_eff_bs // micro_bs
        if free_gib < 10.0:
            recomp = True
        elif free_gib < 14.0 and (tot_gib <= 18.0 or micro_bs >= 64):
            recomp = True
        elif rec is not None:
            recomp = bool(rec.get("recompute_ffn_up", False))
        else:
            recomp = False
        if precision == "fp8" and recomp:
            # FP8 and recompute_ffn_up are mutually exclusive; demote auto FP8 cleanly to BF16.
            precision = "bf16"
        grad_ckpt = bool(rec.get("grad_ckpt", free_gib < 9.0)) if rec is not None else (free_gib < 9.0)
        bwd_hint = 6 if (tot_gib < 10.0 and st in ("m2a", "m2b", "m3a", "m3b", "m4a")) else 0
        pauc_bank = 32768 if free_gib >= 64.0 else (8192 if free_gib < 10.0 else 16384)
        text_ring = bool(free_gib >= 28.0)
        audio_ring = bool(free_gib >= 64.0)

    # 2. Explicit env-var overrides (preserve user choice; still enforce v5.0.0 safety redlines on precision!).
    env_prec = str(env_map.get("TENSORLEAP_MODE") or env_map.get("MEGUVIZ_TL_PRECISION") or "").strip().lower()
    if env_prec:
        if env_prec == "fp8":
            if (not supported) or (not has_fp8) or (not pref_fp8) or is_qat or has_lora or base_frozen or (st in _FP8_BANNED_STAGES):
                raise ValueError(
                    f"Unsafe env override precision='fp8' rejected on {name} (sm_{maj}{minr}, "
                    f"supported={supported}, fp8={has_fp8}, full_f32={full_f32}, stage='{st}', qat={is_qat}, lora={has_lora}, frozen={base_frozen})!"
                )
            precision = "fp8"
        elif env_prec == "off":
            backend = "pytorch_sdpa"
            precision = "bf16" if (maj >= 8) else ("fp16" if maj >= 7 else "fp32")
        elif env_prec in ("auto", "bf16", "fp32", "fp16"):
            if env_prec == "auto":
                precision = "bf16" if (supported and maj >= 8) else ("fp16" if maj >= 7 else "fp32")
            else:
                precision = env_prec
        else:
            raise ValueError(f"Unsupported env override precision='{env_prec}'!")
        overridden.append("precision")

    if "TENSORLEAP_RECOMPUTE_FFN_UP" in env_map and str(env_map["TENSORLEAP_RECOMPUTE_FFN_UP"]).strip() != "":
        recomp = _parse_env_bool(env_map["TENSORLEAP_RECOMPUTE_FFN_UP"])
        overridden.append("recompute_ffn_up")

    _explicit_fp8 = env_prec == "fp8"
    _recomp_env_raw = str(env_map.get("TENSORLEAP_RECOMPUTE_FFN_UP", "")).strip()
    _explicit_recomp = bool(_recomp_env_raw != "" and _parse_env_bool(_recomp_env_raw))
    if _explicit_fp8 and _explicit_recomp:
        raise ValueError(
            "Conflicting env overrides: TENSORLEAP_MODE=fp8 and TENSORLEAP_RECOMPUTE_FFN_UP=1 are mutually exclusive!"
        )
    if precision == "fp8" and recomp:
        if _explicit_fp8 and not _explicit_recomp:
            if free_gib < 10.0:
                raise ValueError(
                    f"Unsafe env override precision='fp8' on tight-VRAM {name} (free={free_gib:.1f} GiB requires recompute_ffn_up=True)!"
                )
            recomp = False
        else:
            precision = "bf16"

    bs_env_key = f"MEGUVIZ_{st.upper()}_BS"
    if bs_env_key in env_map and str(env_map[bs_env_key]).strip() != "":
        micro_bs = int(env_map[bs_env_key])
        if micro_bs <= 0:
            raise ValueError(f"{bs_env_key} must be > 0, got {micro_bs}")
        if "MEGUVIZ_GRAD_ACCUM" not in env_map:
            ga = max(1, (target_eff_bs + micro_bs - 1) // micro_bs)
        overridden.append("micro_bs")

    if "MEGUVIZ_GRAD_ACCUM" in env_map and str(env_map["MEGUVIZ_GRAD_ACCUM"]).strip() != "":
        ga = int(env_map["MEGUVIZ_GRAD_ACCUM"])
        if ga <= 0:
            raise ValueError(f"MEGUVIZ_GRAD_ACCUM must be > 0, got {ga}")
        overridden.append("grad_accum")

    if "MEGUVIZ_AUDIO_RING" in env_map and str(env_map["MEGUVIZ_AUDIO_RING"]).strip() != "":
        audio_ring = _parse_env_bool(env_map["MEGUVIZ_AUDIO_RING"])
        overridden.append("full_vram_ring_audio_i16")

    if str(env_map.get("TENSORLEAP_FP8_BACKEND", "")).strip():
        overridden.append("TENSORLEAP_FP8_BACKEND")

    requires_scaler = precision == "fp16"
    sm120_safety = maj == 12
    out: Dict[str, Any] = {
        "backend": backend,
        "use_tensorleap": backend == "tensorleap_preln",
        "supports_native_bridge": supported,
        "tier": tier,
        "name": name,
        "sm": f"sm_{maj}{minr}",
        "sm_count": int(prof["sm_count"]),
        "total_vram_gib": round(tot_gib, 1),
        "free_vram_gib": round(free_gib, 1),
        "precision": precision,
        "requires_grad_scaler": requires_scaler,
        "fa_mode": fa_mode,
        "supports_fp8": has_fp8,
        "full_rate_f32_acc": full_f32,
        "prefer_cublaslt_fp8": pref_fp8,
        "fp8_max": float(prof.get("fp8_max", 0.0)),
        "stage": st,
        "target_effective_batch": target_eff_bs,
        "micro_bs": micro_bs,
        "grad_accum": ga,
        "effective_batch_size": micro_bs * ga,
        "recompute_ffn_up": bool(recomp),
        "grad_ckpt": bool(grad_ckpt),
        "bwd_start_layer_hint": int(bwd_hint),
        "pauc_bank_cap": int(pauc_bank),
        "full_vram_ring_text": bool(text_ring),
        "full_vram_ring_audio_i16": bool(audio_ring),
        "audio_i16_ring_gib": 42.915,
        "min_free_vram_gib_for_audio_ring": 64.0,
        "ddp": False,
        "tp": 1,
        "forbid_sub8": True,
        "disable_inplace_bias_splitk": bool(prof.get("disable_inplace_bias_splitk", sm120_safety)),
        "prefer_cuda12": bool(prof.get("prefer_cuda12", sm120_safety)),
        "allow_bf16_reduced_precision_reduction": False if sm120_safety else True,
        "cublas_workspace_bytes": int(rec["cublas_workspace_bytes"]) if (rec is not None and "cublas_workspace_bytes" in rec) else (32 * 1024 * 1024),
        "fallback_reason": prof.get("fallback_reason"),
        "overridden_keys": overridden,
    }
    ov_tag = f" overrides={overridden}" if overridden else ""
    out["summary"] = (
        f"[auto-gpu] {name} (sm_{maj}{minr}, {tot_gib:.0f}G/{free_gib:.0f}G free) -> "
        f"backend={backend} prec={precision} scaler={requires_scaler} fa={fa_mode} "
        f"bs={micro_bs}x{ga}={micro_bs * ga} recomp={recomp} audio_ring={audio_ring}{ov_tag}"
    )
    return out


def _check_bridge_available(cls_name: str, cache: Dict[int, Tuple[bool, str]], device: Optional[torch.device]) -> Tuple[bool, str]:
    if _tensorleap_py is None:
        detail = f" ({type(_TENSORLEAP_IMPORT_ERR).__name__}: {_TENSORLEAP_IMPORT_ERR})" if _TENSORLEAP_IMPORT_ERR is not None else ""
        return False, f"tensorleap_py not installed{detail}"
    if not hasattr(_tensorleap_py, cls_name):
        return False, f"tensorleap_py missing {cls_name} (rebuild with maturin)"
    if (device is not None and device.type != "cuda") or (not torch.cuda.is_available()):
        return False, "CUDA not available"
    dev_idx = _active_dev_index(device)
    cached = cache.get(dev_idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(dev_idx)
    major, minor = int(props.major), int(props.minor)
    sm = f"sm_{major}{minor}"
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    if is_tensorleap_supported_sm(major, minor):
        fp8_note = "BF16/FP8" if is_tensorleap_fp8_supported_sm(major, minor) else "BF16-only"
        res = (True, f"{props.name} ({sm}, {props.multi_processor_count} SMs, {vram_gb:.0f}GB, {fp8_note})")
    else:
        res = (False, f"GPU {props.name} is {sm}; TensorLeap kernels target sm_80 / sm_89 / sm_120 / sm_90 / sm_100")
    cache[dev_idx] = res
    return res


def is_tensorleap_available(device: Optional[torch.device] = None) -> Tuple[bool, str]:
    """Return `(available, reason)` for TensorLeap `ElectraVarlenBridge` on the target CUDA device."""
    return _check_bridge_available("ElectraVarlenBridge", _ARCH_CHECK_CACHE, device)


def is_tensorleap_preln_available(device: Optional[torch.device] = None) -> Tuple[bool, str]:
    """Return `(available, reason)` for TensorLeap generic `PreLnVarlenBridge` on the target CUDA device."""
    return _check_bridge_available("PreLnVarlenBridge", _PRELN_ARCH_CHECK_CACHE, device)


def _default_cubin_cache_dir() -> str:
    env_dir = os.environ.get("TENSORLEAP_CUBIN_CACHE", "").strip()
    if env_dir:
        return env_dir
    here = Path(__file__).resolve().parent.parent
    cand = here / "tensorleap" / ".cache" / "cubin"
    if cand.parent.parent.exists():
        return str(cand)
    return str(Path.home() / ".cache" / "tensorleap" / "cubin")


def get_or_create_electra_bridge(
    device_index: int,
    dim: int,
    n_layers: int,
    n_heads: int,
    ffn_dim: int,
    conv_k: int,
    conv_adapter_layers: Sequence[int],
    skip_layers: Sequence[int],
) -> Any:
    assert _tensorleap_py is not None
    key = (
        int(device_index),
        int(dim),
        int(n_layers),
        int(n_heads),
        int(ffn_dim),
        int(conv_k),
        tuple(int(i) for i in conv_adapter_layers),
        tuple(int(i) for i in skip_layers),
    )
    bridge = _BRIDGE_CACHE.get(key)
    if bridge is None:
        _ensure_cuda_root_env()
        cache_dir = _default_cubin_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        bridge = _tensorleap_py.ElectraVarlenBridge(
            dim=int(dim),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            ffn_dim=int(ffn_dim),
            conv_k=int(conv_k),
            conv_adapter_layers=[int(i) for i in conv_adapter_layers],
            skip_layers=[int(i) for i in skip_layers],
            device=int(device_index),
            cubin_cache=cache_dir,
        )
        _BRIDGE_CACHE[key] = bridge
    return bridge


def _eff_linear_weight(mod: nn.Module) -> torch.Tensor:
    """Return STE fake-quantized weight when QLinearV230 QAT is active, else raw weight."""
    fn = getattr(mod, "_eff_weight", None)
    if fn is not None:
        return fn()
    if getattr(mod, "qat_active", False):
        from meguviz_cac.v230_prism_hybrid import _fake_quant_tensor

        return _fake_quant_tensor(mod.weight, mod.quant_mode, mod.gs, mod.any4_lut)
    return mod.weight


def _extract_electra_flat_params(blocks: nn.ModuleList) -> Tuple[List[Optional[torch.Tensor]], List[bool], bool]:
    """Flatten all 20 weight/bias slots per ElectraHybridBlockV230 layer for autograd."""
    flat: List[Optional[torch.Tensor]] = []
    conv_mask: List[bool] = []
    any_qat = False
    for blk in blocks:
        has_sc = bool(getattr(blk, "has_conv_adapter", False))
        conv_mask.append(has_sc)
        if getattr(blk.q_proj, "qat_active", False) or getattr(blk.ffn_up, "qat_active", False):
            any_qat = True
        flat.extend(
            [
                _eff_linear_weight(blk.q_proj),
                blk.q_proj.bias,
                _eff_linear_weight(blk.k_proj),
                blk.k_proj.bias,
                _eff_linear_weight(blk.v_proj),
                blk.v_proj.bias,
                _eff_linear_weight(blk.o_proj),
                blk.o_proj.bias,
                blk.attn_ln.weight,
                blk.attn_ln.bias,
                _eff_linear_weight(blk.ffn_up),
                blk.ffn_up.bias,
                _eff_linear_weight(blk.ffn_down),
                blk.ffn_down.bias,
                blk.ffn_ln.weight,
                blk.ffn_ln.bias,
            ]
        )
        if has_sc:
            if getattr(blk.sc_in, "qat_active", False) or getattr(blk.sc_out, "qat_active", False):
                any_qat = True
            flat.extend(
                [
                    blk.sc_norm.weight,
                    _eff_linear_weight(blk.sc_in),
                    blk.sc_dw.weight,
                    _eff_linear_weight(blk.sc_out),
                ]
            )
        else:
            flat.extend([None, None, None, None])
    return flat, conv_mask, any_qat


def _build_ptr_table(tensors: Sequence[Optional[torch.Tensor]], n_layers: int) -> List[List[int]]:
    rows: List[List[int]] = []
    for l in range(n_layers):
        base = l * 20
        rows.append([0 if tensors[base + k] is None else int(tensors[base + k].data_ptr()) for k in range(20)])
    return rows


def _build_slab_ptr_table(
    base_ptr: int,
    elem_bytes: int,
    slot_offsets: Sequence[Optional[int]],
    n_layers: int,
) -> List[List[int]]:
    rows: List[List[int]] = []
    for l in range(n_layers):
        base = l * 20
        rows.append(
            [0 if slot_offsets[base + k] is None else (base_ptr + int(slot_offsets[base + k]) * elem_bytes) for k in range(20)]
        )
    return rows


def _pack_params_into_slab(
    flat_params: Sequence[Optional[torch.Tensor]],
    work_dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, List[Optional[int]], int]:
    """Pack all non-None weights into ONE 16-elem-aligned flat slab via 1 fused `_foreach_copy_` kernel."""
    slot_offsets: List[Optional[int]] = []
    src_views: List[torch.Tensor] = []
    cur = 0
    for t in flat_params:
        if t is None:
            slot_offsets.append(None)
        else:
            off = (cur + 15) & ~15  # 16-elem (32B BF16 / 64B FP32) aligned for Tensor Cores & uint4!
            slot_offsets.append(off)
            src_views.append(t.detach().reshape(-1))
            cur = off + t.numel()
    total_elems = max(16, (cur + 15) & ~15)
    slab = torch.empty((total_elems,), dtype=work_dtype, device=device)
    dst_views: List[torch.Tensor] = []
    for t, off in zip(flat_params, slot_offsets):
        if t is not None and off is not None:
            dst_views.append(slab[off : off + t.numel()])
    if dst_views:
        torch._foreach_copy_(dst_views, src_views)
    return slab, slot_offsets, total_elems


class _TensorLeapElectraVarlenFn(torch.autograd.Function):
    """Reentrant, zero-copy CUDA-stream autograd function for all 12 ElectraHybridBlockV230 layers."""

    @staticmethod
    def forward(
        ctx: Any,
        x_padded: torch.Tensor,
        cu_seqlens: torch.Tensor,
        total_tokens: int,
        max_seqlen: int,
        n_layers: int,
        n_skips: int,
        bridge: Any,
        work_dtype_str: str,
        use_fp8_gemm: bool,
        eval_cache_tag: Optional[Tuple[Any, ...]],
        bridge_cfg_flags: Optional[Dict[str, Any]],
        *flat_params: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        torch_work_dtype = torch.bfloat16 if work_dtype_str == "bf16" else torch.float32
        elem_bytes = 2 if work_dtype_str == "bf16" else 4
        B, L, D = x_padded.shape
        device = x_padded.device

        x_w = x_padded if (x_padded.dtype == torch_work_dtype and x_padded.is_contiguous()) else x_padded.to(dtype=torch_work_dtype).contiguous()
        cu_i32 = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.to(dtype=torch.int32).contiguous()

        need_bwd = any(ctx.needs_input_grad)
        orig_dtypes: List[Optional[torch.dtype]] = [None if t is None else t.dtype for t in flat_params]
        orig_shapes: List[Optional[Tuple[int, ...]]] = [None if t is None else tuple(t.shape) for t in flat_params]
        non_null_indices = [i for i, t in enumerate(flat_params) if t is not None]

        use_slab = work_dtype_str == "bf16"
        w_slab: Optional[torch.Tensor] = None
        slot_offsets: Optional[List[Optional[int]]] = None
        w_work: Optional[List[Optional[torch.Tensor]]] = None

        if use_slab:
            if (not need_bwd) and eval_cache_tag is not None:
                bid, dev_idx_c, dt_str_c = eval_cache_tag
                scope_map = _SCOPED_EVAL_WEIGHT_CACHE.get(bid)
                if scope_map is not None:
                    ckey = (dev_idx_c, dt_str_c, _param_cache_signature(flat_params))
                    hit = scope_map.get(ckey)
                    if hit is not None:
                        w_slab, layer_ptrs = hit
                    else:
                        w_slab, slot_offsets, _ = _pack_params_into_slab(flat_params, torch_work_dtype, device)
                        layer_ptrs = _build_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers)
                        scope_map[ckey] = (w_slab, layer_ptrs)
                else:
                    w_slab, slot_offsets, _ = _pack_params_into_slab(flat_params, torch_work_dtype, device)
                    layer_ptrs = _build_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers)
            else:
                w_slab, slot_offsets, _ = _pack_params_into_slab(flat_params, torch_work_dtype, device)
                layer_ptrs = _build_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers)
        else:
            w_work = [
                None
                if t is None
                else (t.detach() if (t.dtype == torch_work_dtype and t.is_contiguous()) else t.detach().to(dtype=torch_work_dtype).contiguous())
                for t in flat_params
            ]
            layer_ptrs = _build_ptr_table(w_work, n_layers)

        skip_outs = [torch.empty((B, L, D), dtype=torch_work_dtype, device=device) for _ in range(n_skips)]
        skip_out_ptrs = [int(t.data_ptr()) for t in skip_outs]

        if need_bwd:
            act_bytes = int(bridge.saved_act_bytes(int(total_tokens), work_dtype_str))
            saved_acts = torch.empty((act_bytes,), dtype=torch.uint8, device=device)
            saved_acts_ptr = int(saved_acts.data_ptr())
        else:
            saved_acts = None
            saved_acts_ptr = 0

        if need_bwd and cu_i32.is_inference():
            cu_i32 = cu_i32.clone()
        cur_stream = torch.cuda.current_stream(device)
        x_w.record_stream(cur_stream)
        cu_i32.record_stream(cur_stream)
        if w_slab is not None:
            w_slab.record_stream(cur_stream)
        if saved_acts is not None:
            saved_acts.record_stream(cur_stream)
        raw_stream = int(cur_stream.cuda_stream)
        bridge.forward(
            raw_stream,
            work_dtype_str,
            bool(use_fp8_gemm),
            int(x_w.data_ptr()),
            int(cu_i32.data_ptr()),
            int(B),
            int(L),
            int(total_tokens),
            int(max_seqlen),
            layer_ptrs,
            skip_out_ptrs,
            saved_acts_ptr,
        )

        ctx.bridge = bridge
        ctx.work_dtype_str = work_dtype_str
        ctx.torch_work_dtype = torch_work_dtype
        ctx.elem_bytes = elem_bytes
        ctx.x_orig_dtype = x_padded.dtype
        ctx.B = int(B)
        ctx.L = int(L)
        ctx.D = int(D)
        ctx.total_tokens = int(total_tokens)
        ctx.max_seqlen = int(max_seqlen)
        ctx.n_layers = int(n_layers)
        ctx.n_skips = int(n_skips)
        ctx.orig_dtypes = orig_dtypes
        ctx.orig_shapes = orig_shapes
        ctx.non_null_indices = non_null_indices
        ctx.use_slab = use_slab
        ctx.slot_offsets = slot_offsets

        if saved_acts is not None:
            if use_slab and w_slab is not None:
                ctx.save_for_backward(saved_acts, cu_i32, w_slab)
            else:
                assert w_work is not None
                ctx.save_for_backward(saved_acts, cu_i32, *[w_work[i] for i in non_null_indices])
        else:
            ctx.save_for_backward(cu_i32)

        return tuple(skip_outs)

    @staticmethod
    def backward(ctx: Any, *grad_skips: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        saved = ctx.saved_tensors
        saved_acts = saved[0]
        cu_i32 = saved[1]
        n_layers = ctx.n_layers
        n_params = n_layers * 20
        device = saved_acts.device
        work_dtype = ctx.torch_work_dtype

        if ctx.use_slab:
            w_slab = saved[2]
            layer_ptrs = _build_slab_ptr_table(int(w_slab.data_ptr()), ctx.elem_bytes, ctx.slot_offsets, n_layers)
        else:
            w_non_null = saved[2:]
            w_work: List[Optional[torch.Tensor]] = [None] * n_params
            for idx, t in zip(ctx.non_null_indices, w_non_null):
                w_work[idx] = t
            layer_ptrs = _build_ptr_table(w_work, n_layers)

        d_skip_tensors: List[Optional[torch.Tensor]] = []
        d_skip_ptrs: List[int] = []
        for g in grad_skips:
            if g is None:
                d_skip_tensors.append(None)
                d_skip_ptrs.append(0)
            else:
                gw = g if (g.dtype == work_dtype and g.is_contiguous()) else g.to(dtype=work_dtype).contiguous()
                d_skip_tensors.append(gw)
                d_skip_ptrs.append(int(gw.data_ptr()))

        # Single 64B-aligned FP32 gradient slab (1 allocation instead of 216!)
        grad_offsets: List[Optional[int]] = [None] * n_params
        cur = 0
        for idx in ctx.non_null_indices:
            shp = ctx.orig_shapes[idx]
            numel = 1
            for s in shp:
                numel *= s
            off = (cur + 15) & ~15
            grad_offsets[idx] = off
            cur = off + numel
        g_slab = torch.empty((max(16, (cur + 15) & ~15),), dtype=torch.float32, device=device)
        grad_ptrs = _build_slab_ptr_table(int(g_slab.data_ptr()), 4, grad_offsets, n_layers)

        dx_work = torch.empty((ctx.B, ctx.L, ctx.D), dtype=work_dtype, device=device) if ctx.needs_input_grad[0] else None
        dx_ptr = int(dx_work.data_ptr()) if dx_work is not None else 0

        raw_stream = int(torch.cuda.current_stream(device).cuda_stream)
        ctx.bridge.backward(
            raw_stream,
            ctx.work_dtype_str,
            d_skip_ptrs,
            int(cu_i32.data_ptr()),
            ctx.B,
            ctx.L,
            ctx.total_tokens,
            ctx.max_seqlen,
            layer_ptrs,
            grad_ptrs,
            int(saved_acts.data_ptr()),
            dx_ptr,
        )

        dx_out = (dx_work if dx_work.dtype == ctx.x_orig_dtype else dx_work.to(dtype=ctx.x_orig_dtype)) if dx_work is not None else None
        param_grads: List[Optional[torch.Tensor]] = []
        for idx in range(n_params):
            off = grad_offsets[idx]
            if off is None or not ctx.needs_input_grad[10 + idx]:
                param_grads.append(None)
            else:
                shp = ctx.orig_shapes[idx]
                numel = 1
                for s in shp:
                    numel *= s
                gb = g_slab[off : off + numel].view(shp)
                dt = ctx.orig_dtypes[idx]
                param_grads.append(gb if gb.dtype == dt else gb.to(dtype=dt))

        # 10 leading non-param inputs: x, cu_seqlens, total_tokens, max_seqlen, n_layers, n_skips, bridge, work_dtype, use_fp8, eval_cache_tag
        return (dx_out, None, None, None, None, None, None, None, None, None, *param_grads)


def run_tensorleap_electra_backbone(
    model: Any,
    x: torch.Tensor,
    attn_mask: torch.Tensor,
    mode: str = "bf16",
) -> Optional[Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]]:
    """Run all 12 `ElectraHybridBlockV230` layers via TensorLeap zero-copy varlen bridge.

    Returns `(h_last, skip_toks, h_t1)` or `None` if execution should fall back to native PyTorch.
    """
    m_raw = str(mode or "off").lower().strip()
    if m_raw == "off" or _is_tracing_or_compiling() or not x.is_cuda or not getattr(model, "is_electra_hybrid", False):
        return None
    avail, _ = is_tensorleap_available(x.device)
    if not avail:
        return None
    dev_idx_e = _active_dev_index(x.device)
    if dev_idx_e not in _SM120_SAFETY_APPLIED:
        configure_blackwell_sm120_safety(x.device)
    m = resolve_tensorleap_precision(m_raw, x.device, for_preln=False)
    if m == "off":
        return None

    B, L, D = x.shape
    if B == 0 or L == 0:
        return None

    mask_bool = attn_mask > 0.5
    lengths = mask_bool.to(torch.int32).sum(dim=1)
    cu_seqlens = torch.zeros((B + 1,), dtype=torch.int32, device=x.device)
    torch.cumsum(lengths, dim=0, out=cu_seqlens[1:])

    # Single 12-byte D2H sync for (total_tokens, max_seqlen, is_prefix_contig)
    pos_idx = torch.arange(L, dtype=torch.int32, device=x.device).unsqueeze(0)
    is_contig_i32 = (mask_bool == (pos_idx < lengths.unsqueeze(1))).all().to(torch.int32)
    meta_vals = torch.stack([cu_seqlens[-1], lengths.max(), is_contig_i32]).cpu().tolist()
    total_tokens, max_seqlen, is_contig = int(meta_vals[0]), int(meta_vals[1]), int(meta_vals[2])
    if is_contig == 0 or total_tokens <= 0 or max_seqlen <= 0:
        return None

    n_layers = len(model.blocks)
    t1_idx = int(model.tier1_layers) - 1
    last_idx = n_layers - 1
    orig_skips = [int(i) for i in model.skip_layers]
    req_skips = sorted(set(orig_skips) | {t1_idx, last_idx})
    conv_layers = [i for i, blk in enumerate(model.blocks) if bool(getattr(blk, "has_conv_adapter", False))]
    conv_k = int(model.cfg.get("conv_k", 7))

    if m == "fp32":
        work_dtype_str = "fp32"
        use_fp8 = False
    elif m == "fp8":
        work_dtype_str = "bf16"
        use_fp8 = True
    else:
        # "bf16" or "auto"
        work_dtype_str = "bf16"
        use_fp8 = False

    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    bridge = get_or_create_electra_bridge(
        device_index=dev_idx,
        dim=int(D),
        n_layers=n_layers,
        n_heads=int(model.cfg["n_heads"]),
        ffn_dim=int(model.cfg["ffn_dim"]),
        conv_k=conv_k,
        conv_adapter_layers=conv_layers,
        skip_layers=req_skips,
    )

    flat_params, _, any_qat = _extract_electra_flat_params(model.blocks)
    eval_cache_tag = None if (any_qat or torch.is_grad_enabled()) else (id(model.blocks), dev_idx, work_dtype_str)
    outs = _TensorLeapElectraVarlenFn.apply(
        x,
        cu_seqlens,
        total_tokens,
        max_seqlen,
        n_layers,
        len(req_skips),
        bridge,
        work_dtype_str,
        use_fp8,
        eval_cache_tag,
        *flat_params,
    )

    # Keep bf16 inside CUDA bf16 autocast (eliminates ~6-8ms of pointless [B,L,D] bf16<->fp32 roundtrips!),
    # while restoring exact x.dtype outside autocast for 100% fp32 head compatibility.
    in_bf16_amp = (
        work_dtype_str == "bf16"
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    out_dtype = torch.bfloat16 if in_bf16_amp else x.dtype
    out_by_layer: Dict[int, torch.Tensor] = {}
    for layer_id, tensor in zip(req_skips, outs):
        out_by_layer[layer_id] = tensor if tensor.dtype == out_dtype else tensor.to(dtype=out_dtype)

    m_tok = attn_mask.unsqueeze(-1).to(out_dtype)
    h_last = out_by_layer[last_idx]
    h_t1 = model.t1_norm(out_by_layer[t1_idx]) * m_tok
    skip_toks = [out_by_layer[i] for i in orig_skips]
    return h_last, skip_toks, h_t1


# ---------------------------------------------------------------------------
# MeguvizCAC v5.0.0 <-> Generic TensorLeap `PreLnVarlenBridge` Synergy Adapter
# (ONLY place Meguviz v5.0.0 topology constants map onto generic TensorLeap!)
# ---------------------------------------------------------------------------

_PRELN_LORA_SLOTS: Tuple[str, ...] = ("q", "k", "v", "o", "up", "down")
# Exact 27-slot interleaved parameter layout mirroring `PreLnBridgeLayerPtrs` (`preln_varlen_bridge.rs`):
# 0:w_q, 1:b_q, 2:w_k, 3:b_k, 4:w_v, 5:b_v, 6:w_o, 7:b_o,
# 8:ln1_w, 9:ln1_b, 10:ln2_w, 11:ln2_b, 12:q_norm_w, 13:k_norm_w,
# 14:attn_sub_ln_w, 15:attn_sub_ln_b, 16:ffn_sub_ln_w, 17:ffn_sub_ln_b,
# 18:gate_w, 19:gate_b_fp32, 20:vres_logit_fp32,
# 21:conv_pre_attn_w, 22:conv_pre_ffn_w,
# 23:w_up, 24:b_up, 25:w_down, 26:b_down
# (Optional fused LoRA descriptors pass separately via `lora_ptrs`: [Option<LoraSlotPtrs>; 6] per layer!)
_PRELN_LAYER_SLOTS = 27
_PRELN_BASE_LINEAR_SLOTS = (0, 2, 4, 6, 23, 25)
_PRELN_BASE_FROZEN_SKIP_SLOTS = (0, 1, 2, 3, 4, 5, 6, 7, 18, 21, 22, 23, 24, 25, 26)
_PRELN_FP32_PINNED_SLOTS = (19, 20)


def _pack_allow_mask_u64(allow_mask: Optional[Any]) -> int:
    """Pack an 8-byte modality allow bitmask into little-endian uint64 scalar (`0xFFFFFFFFFFFFFFFF` = allow all)."""
    if allow_mask is None:
        return 0xFFFFFFFFFFFFFFFF
    if isinstance(allow_mask, int):
        if allow_mask < 0 or allow_mask > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"allow_mask_u64 out of u64 range: {allow_mask}")
        return int(allow_mask)
    raw = bytes(int(x) & 0xFF for x in allow_mask)
    if len(raw) != 8:
        raise ValueError(f"allow_mask must have exactly 8 bytes, got {len(raw)}")
    return int.from_bytes(raw, byteorder="little", signed=False)


def build_v500_preln_config(model_or_preset: Any, **overrides: Any) -> Dict[str, Any]:
    """Map MeguvizCAC v5.0.0 (`mmBERT-12L` or `2L-384` fusion) onto generic `PreLnVarlenBridge` config.

    Frozen SSOT topology (zero U4, zero 4x4090/DDP):
    - `mmbert_12l`: `6:6 MHA` (`n_heads=6, n_kv_heads=6, head_dim=64, dim=384, ffn=1152`),
      `NoBiasLayerNorm(eps=1e-5)`, `L0.attn_norm=Identity`, `SubLN(both, eps=1e-4)`,
      `GeGluClamped(clamp_abs=3.9, [h_act, h_lin])`, `HeadwiseGate(bias=+2.2)`,
      `ValueResidual(L1..5->V0, L7..11->V6, vres_logit[6])`, `rope_theta=[160_000.0]*12`,
      `swa_window_radius=[-1, 64, -1, 64, -1, 64, -1, -1, -1, -1, -1, -1]` (mmBERT-small slice `[0,2,3,4,6,7,9,12,15,18,20,21]`).
    - `fusion_2l_384`: `6:6 MHA` (`dim=384, n_layers=2, ffn=768`), dual `CausalDwConv1d(K=4)`
      (`conv_pre_attn_w` + `conv_pre_ffn_w`), `SubLN(both, eps=1e-4)`, `GeGluClamped(3.9)`, `HeadwiseGate`.
    - Note: `b4_vis` (`V6 DeepS3-S2D` w/ fused `QConv2d(64,192,k=2,s=2)`) runs on PyTorch BF16+compile.
    """
    if isinstance(model_or_preset, str):
        preset = model_or_preset.lower().strip().replace("-", "_")
        cfg_src: Dict[str, Any] = {}
        model_obj: Any = None
    else:
        model_obj = model_or_preset
        cfg_src = dict(getattr(model_obj, "cfg", {}) or {})
        preset = str(cfg_src.get("preln_preset", cfg_src.get("arch", "mmbert_12l"))).lower().strip().replace("-", "_")

    if preset in ("fusion_2l_384", "2l_384", "fusion2l", "fusion_2l"):
        base: Dict[str, Any] = {
            "dim": 384,
            "n_layers": 2,
            "n_heads": 6,
            "n_kv_heads": 6,
            "ffn_dim": 768,
            "norm_kind": "nobias_layernorm",
            "norm_eps": 1e-5,
            "sub_ln": True,
            "sub_ln_eps": 1e-4,
            "l0_attn_norm_identity": False,
            "ffn_kind": "geglu_clamped",
            "ffn_clamp_abs": 3.9,
            "use_bias": False,
            "qk_norm": False,
            "headwise_gate": True,
            "value_residual_anchors": (None, 0),
            "rope_theta_base": 160_000.0,
            "rope_theta_per_layer": (160_000.0, 160_000.0),
            "swa_window_radius": (-1, -1),
            "causal_dwconv_k": 4,
            "lora_rank": 0,
            "lora_alpha": 0.0,
            "forbid_sub8": True,
        }
    elif preset in ("mmbert_12l", "mmbert12l", "mmbert_small_12l"):
        base = {
            "dim": 384,
            "n_layers": 12,
            "n_heads": 6,
            "n_kv_heads": 6,
            "ffn_dim": 1152,
            "norm_kind": "nobias_layernorm",
            "norm_eps": 1e-5,
            "sub_ln": True,
            "sub_ln_eps": 1e-4,
            "l0_attn_norm_identity": True,
            "ffn_kind": "geglu_clamped",
            "ffn_clamp_abs": 3.9,
            "use_bias": False,
            "qk_norm": False,
            "headwise_gate": True,
            "value_residual_anchors": (None, 0, 0, 0, 0, 0, None, 6, 6, 6, 6, 6),
            "rope_theta_base": 160_000.0,
            "rope_theta_per_layer": tuple(160_000.0 for _ in range(12)),
            "swa_window_radius": (-1, 64, -1, 64, -1, 64, -1, -1, -1, -1, -1, -1),
            "causal_dwconv_k": 0,
            "lora_rank": 0,
            "lora_alpha": 0.0,
            "forbid_sub8": True,
        }
    else:
        raise ValueError(
            f"Unknown PreLn preset='{preset}'. Expected mmbert_12l/mmbert12l/mmbert_small_12l or fusion_2l_384/2l_384/fusion2l/fusion_2l."
        )

    if model_obj is not None:
        blocks = _resolve_scoped_block_list(model_obj)
        n_blk = len(blocks) if blocks is not None else int(cfg_src.get("n_layers", base["n_layers"]))
        base["n_layers"] = n_blk
        for k in (
            "dim",
            "n_heads",
            "n_kv_heads",
            "ffn_dim",
            "norm_kind",
            "norm_eps",
            "sub_ln",
            "sub_ln_eps",
            "l0_attn_norm_identity",
            "ffn_kind",
            "ffn_clamp_abs",
            "use_bias",
            "qk_norm",
            "headwise_gate",
            "rope_theta_base",
            "causal_dwconv_k",
            "lora_rank",
            "lora_alpha",
            "forbid_sub8",
        ):
            if k in cfg_src and cfg_src[k] is not None:
                base[k] = cfg_src[k]
        # Per-layer arrays from model/blocks take precedence over preset defaults.
        for arr_key in ("rope_theta_per_layer", "swa_window_radius", "value_residual_anchors"):
            raw_arr = cfg_src.get(arr_key, getattr(model_obj, arr_key, None))
            if raw_arr is not None:
                if arr_key == "rope_theta_per_layer":
                    base[arr_key] = tuple(float(v) for v in raw_arr)
                elif arr_key == "swa_window_radius":
                    base[arr_key] = tuple(int(v) for v in raw_arr)
                else:
                    base[arr_key] = tuple(None if v is None else int(v) for v in raw_arr)
        if blocks is not None and len(blocks) == n_blk:
            if "rope_theta_per_layer" not in cfg_src and getattr(model_obj, "rope_theta_per_layer", None) is None:
                thetas = [getattr(blk, "rope_theta", None) for blk in blocks]
                if all(t is not None for t in thetas):
                    base["rope_theta_per_layer"] = tuple(float(t) for t in thetas)
            if "swa_window_radius" not in cfg_src and getattr(model_obj, "swa_window_radius", None) is None:
                swas = [getattr(blk, "swa_window_radius", None) for blk in blocks]
                if all(w is not None for w in swas):
                    base["swa_window_radius"] = tuple(int(w) for w in swas)

    base.update(overrides)
    n_layers = int(base["n_layers"])
    if len(base["rope_theta_per_layer"]) != n_layers:
        raise ValueError(
            f"rope_theta_per_layer len={len(base['rope_theta_per_layer'])} != n_layers={n_layers}"
        )
    if len(base["swa_window_radius"]) != n_layers:
        raise ValueError(
            f"swa_window_radius len={len(base['swa_window_radius'])} != n_layers={n_layers}"
        )
    if base["value_residual_anchors"] and len(base["value_residual_anchors"]) != n_layers:
        raise ValueError(
            f"value_residual_anchors len={len(base['value_residual_anchors'])} != n_layers={n_layers}"
        )
    return base


def get_or_create_preln_bridge(
    device_index: int,
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    ffn_dim: int,
    norm_kind: str = "nobias_layernorm",
    norm_eps: float = 1e-5,
    sub_ln: bool = True,
    sub_ln_eps: float = 1e-4,
    l0_attn_norm_identity: bool = True,
    ffn_kind: str = "geglu_clamped",
    ffn_clamp_abs: float = 3.9,
    use_bias: bool = False,
    qk_norm: bool = False,
    headwise_gate: bool = True,
    value_residual_anchors: Sequence[Optional[int]] = (),
    rope_theta_base: float = 160_000.0,
    rope_theta_per_layer: Sequence[float] = (),
    swa_window_radius: Sequence[int] = (),
    causal_dwconv_k: int = 0,
    lora_rank: int = 0,
    lora_alpha: float = 0.0,
    precision: str = "bf16",
    forbid_sub8: bool = True,
) -> Any:
    """Get or create a cached generic `PreLnVarlenBridge` handle.

    INVARIANT: `_PRELN_BRIDGE_CACHE` is keyed strictly by immutable config tuples and holds ZERO
    `nn.Module` or tensor references (safe for `deepcopy` and `.to("cpu")` ONNX export!).
    """
    assert _tensorleap_py is not None
    anchors_t = tuple(None if v is None else int(v) for v in value_residual_anchors)
    thetas_t = tuple(float(v) for v in rope_theta_per_layer)
    swa_t = tuple(int(v) for v in swa_window_radius)
    key = (
        int(device_index),
        int(dim),
        int(n_layers),
        int(n_heads),
        int(n_kv_heads),
        int(ffn_dim),
        str(norm_kind),
        float(norm_eps),
        bool(sub_ln),
        float(sub_ln_eps),
        bool(l0_attn_norm_identity),
        str(ffn_kind),
        float(ffn_clamp_abs),
        bool(use_bias),
        bool(qk_norm),
        bool(headwise_gate),
        anchors_t,
        float(rope_theta_base),
        thetas_t,
        swa_t,
        int(causal_dwconv_k),
        int(lora_rank),
        float(lora_alpha),
        str(precision),
        bool(forbid_sub8),
    )
    bridge = _PRELN_BRIDGE_CACHE.get(key)
    if bridge is None:
        _ensure_cuda_root_env()
        cache_dir = _default_cubin_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        bridge = _tensorleap_py.PreLnVarlenBridge(
            dim=int(dim),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            n_kv_heads=int(n_kv_heads),
            ffn_dim=int(ffn_dim),
            norm_kind=str(norm_kind),
            norm_eps=float(norm_eps),
            sub_ln=bool(sub_ln),
            sub_ln_eps=float(sub_ln_eps),
            l0_attn_norm_identity=bool(l0_attn_norm_identity),
            ffn_kind=str(ffn_kind),
            ffn_clamp_abs=float(ffn_clamp_abs),
            use_bias=bool(use_bias),
            qk_norm=bool(qk_norm),
            headwise_gate=bool(headwise_gate),
            value_residual_anchors=list(anchors_t),
            rope_theta_base=float(rope_theta_base),
            rope_theta_per_layer=list(thetas_t),
            swa_window_radius=list(swa_t),
            causal_dwconv_k=int(causal_dwconv_k),
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            precision=str(precision),
            forbid_sub8=bool(forbid_sub8),
            device=int(device_index),
            cubin_cache=cache_dir,
        )
        _PRELN_BRIDGE_CACHE[key] = bridge
    return bridge


def _eff_preln_linear_weight(
    mod: Any,
    *,
    forbid_sub8: bool = True,
    prefer_raw_for_lora: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """Return `(w_eff_or_base, lora_a, lora_b, is_qat)` while enforcing `forbid_sub8` (`ZERO U4` in v5.0.0)."""
    if mod is None:
        return None, None, None, False
    qmode = str(getattr(mod, "quant_mode", "") or "").lower().strip()
    is_qat = bool(getattr(mod, "qat_active", False))
    if forbid_sub8 and qmode in _FORBIDDEN_SUB8_MODES:
        raise ValueError(f"Sub-8-bit quant_mode='{qmode}' is FORBIDDEN when forbid_sub8=True (v5.0.0 ZERO U4 rule)!")
    lora_a = getattr(mod, "lora_a", None)
    lora_b = getattr(mod, "lora_b", None)
    if prefer_raw_for_lora and lora_a is not None and lora_b is not None:
        w_eff = getattr(mod, "w_eff", None)
        if w_eff is None:
            w_eff = getattr(mod, "weight", None)
        return w_eff, lora_a, lora_b, is_qat
    w_eff = _eff_linear_weight(mod)
    return w_eff, lora_a, lora_b, is_qat


def _get_sub_attr(obj: Any, *names: str) -> Any:
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return None


def _extract_preln_flat_params(
    blocks: nn.ModuleList,
    *,
    forbid_sub8: bool = True,
    prefer_raw_for_lora: bool = False,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[List[Tuple[Any, ...]]]], bool, bool]:
    """Flatten all 27 interleaved slots per Pre-LN block + separate optional 6-slot LoRA metadata."""
    flat: List[Optional[torch.Tensor]] = []
    lora_meta: List[Optional[List[Tuple[Any, ...]]]] = []
    any_qat = False
    has_lora = False
    for blk in blocks:
        q_mod = _get_sub_attr(blk, "q_proj", "wq")
        k_mod = _get_sub_attr(blk, "k_proj", "wk")
        v_mod = _get_sub_attr(blk, "v_proj", "wv")
        o_mod = _get_sub_attr(blk, "o_proj", "wo")
        up_mod = _get_sub_attr(blk, "ffn_up", "w_up", "w_gate_up")
        dn_mod = _get_sub_attr(blk, "ffn_down", "w_down")

        slot_mods = (q_mod, k_mod, v_mod, o_mod, up_mod, dn_mod)
        ws: List[Optional[torch.Tensor]] = []
        layer_loras: List[Optional[Tuple[Any, ...]]] = []
        layer_has_lora = False
        for sm in slot_mods:
            w, la, lb, qf = _eff_preln_linear_weight(sm, forbid_sub8=forbid_sub8, prefer_raw_for_lora=prefer_raw_for_lora)
            ws.append(w)
            any_qat = any_qat or qf
            if la is not None and lb is not None:
                has_lora = True
                layer_has_lora = True
                layer_loras.append((sm, la, lb))
            else:
                layer_loras.append(None)
        lora_meta.append(layer_loras if layer_has_lora else None)

        ln1 = _get_sub_attr(blk, "ln1", "attn_ln")
        ln2 = _get_sub_attr(blk, "ln2", "ffn_ln")
        sub_o = _get_sub_attr(blk, "attn_sub_ln", "sub_o")
        sub_d = _get_sub_attr(blk, "ffn_sub_ln", "sub_down")
        q_norm = _get_sub_attr(blk, "q_norm")
        k_norm = _get_sub_attr(blk, "k_norm")
        conv_a = _get_sub_attr(blk, "conv_pre_attn", "canon_a")
        conv_c = _get_sub_attr(blk, "conv_pre_ffn", "canon_c")

        def _w(m: Any) -> Optional[torch.Tensor]:
            return None if m is None else (m if isinstance(m, torch.Tensor) else getattr(m, "weight", None))

        def _b(m: Any) -> Optional[torch.Tensor]:
            return None if (m is None or isinstance(m, torch.Tensor)) else getattr(m, "bias", None)

        gate_w = _get_sub_attr(blk, "gate_w")
        gate_b = _get_sub_attr(blk, "gate_b")
        g_mod = _get_sub_attr(blk, "g1", "headwise_gate")
        if gate_w is None and g_mod is not None:
            gate_w = getattr(g_mod, "weight", None)
        if gate_b is None and g_mod is not None:
            gate_b = getattr(g_mod, "bias", None)

        vres_logit = _get_sub_attr(blk, "vres_logit", "resf_g")

        flat.extend(
            [
                ws[0], _b(q_mod),
                ws[1], _b(k_mod),
                ws[2], _b(v_mod),
                ws[3], _b(o_mod),
                _w(ln1), _b(ln1),
                _w(ln2), _b(ln2),
                _w(q_norm), _w(k_norm),
                _w(sub_o), _b(sub_o),
                _w(sub_d), _b(sub_d),
                gate_w, gate_b,
                vres_logit,
                _w(conv_a), _w(conv_c),
                ws[4], _b(up_mod),
                ws[5], _b(dn_mod),
            ]
        )
    return flat, lora_meta, any_qat, has_lora


def _build_strided_ptr_table(
    tensors: Sequence[Optional[torch.Tensor]],
    n_layers: int,
    stride: int,
) -> List[List[int]]:
    rows: List[List[int]] = []
    for l in range(n_layers):
        base = l * stride
        rows.append([0 if tensors[base + k] is None else int(tensors[base + k].data_ptr()) for k in range(stride)])
    return rows


def _build_strided_slab_ptr_table(
    base_ptr: int,
    elem_bytes: int,
    slot_offsets: Sequence[Optional[int]],
    n_layers: int,
    stride: int,
) -> List[List[int]]:
    rows: List[List[int]] = []
    for l in range(n_layers):
        base = l * stride
        rows.append(
            [0 if slot_offsets[base + k] is None else (base_ptr + int(slot_offsets[base + k]) * elem_bytes) for k in range(stride)]
        )
    return rows


def _is_base_linear_slot(slot_in_layer: int) -> bool:
    return slot_in_layer in _PRELN_BASE_FROZEN_SKIP_SLOTS


def _is_slot_active_for_cfg(layer_id: int, slot_id: int, cfg_flags: Optional[Dict[str, Any]]) -> bool:
    if not cfg_flags:
        return True
    if slot_id in (8, 9) and cfg_flags.get("l0_attn_norm_identity") and layer_id == 0:
        return False
    if slot_id in (9, 11, 15, 17) and cfg_flags.get("norm_kind") in ("nobias_layernorm", "rmsnorm"):
        return False
    if slot_id in (12, 13) and not cfg_flags.get("qk_norm", False):
        return False
    if slot_id in (14, 15, 16, 17) and not cfg_flags.get("sub_ln", False):
        return False
    if slot_id in (18, 19) and not cfg_flags.get("headwise_gate", False):
        return False
    if slot_id == 20:
        ancs = cfg_flags.get("value_residual_anchors") or ()
        if layer_id >= len(ancs) or ancs[layer_id] is None:
            return False
    if slot_id in (21, 22) and int(cfg_flags.get("causal_dwconv_k", 0)) <= 0:
        return False
    return True


def fuse_preln_lora_weff(
    blocks: nn.ModuleList,
    *,
    bridge: Optional[Any] = None,
    lora_scale: float = 1.0,
    work_dtype: str = "bf16",
    raw_stream: Optional[int] = None,
    force: bool = False,
) -> int:
    """Refresh fused `W_eff = (W_base_deq_f32 + scale * (B_f32 @ A_f32)).to(work_dtype)` ONCE per optimizer step.

    Version-keyed on `(w_base.data_ptr(), w_base._version, a.data_ptr(), a._version, b.data_ptr(), b._version, w_eff.data_ptr(), work_dtype, scale, base_frozen)`
    so repeated calls across microbatches (`ga > 1`) skip redundant GEMMs while `opt.step()` triggers an immediate refresh.
    SAFETY INVARIANT: NEVER invoke with `force=True` between `forward()` and `backward()` of the same microbatch!
    """
    if torch.is_grad_enabled():
        raise RuntimeError("fuse_preln_lora_weff must run under torch.no_grad() outside fwd->bwd windows.")
    dt_torch = torch.bfloat16 if work_dtype == "bf16" else torch.float32
    scale = float(lora_scale)
    fuse_fn = getattr(_tensorleap_py, "lora_weff_fuse_step", None) if _tensorleap_py is not None else None
    bridge_fuse = getattr(bridge, "refresh_lora_weff", None) if bridge is not None else None
    gpu_slots: List[Tuple[Any, ...]] = []
    pending_sigs: List[Tuple[int, Tuple[Any, ...]]] = []
    stm: Optional[int] = None
    refreshed = 0
    for blk in blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down", "wq", "wk", "wv", "wo", "w_up", "w_down", "w_gate_up"):
            mod = getattr(blk, attr, None)
            if mod is None:
                continue
            la = getattr(mod, "lora_a", None)
            lb = getattr(mod, "lora_b", None)
            w_base = getattr(mod, "w_base_deq_f32", None)
            w_eff = getattr(mod, "w_eff", None)
            if la is None or lb is None or w_base is None or w_eff is None:
                continue
            s_mod = float(getattr(mod, "lora_scale", scale))
            bfz = bool(getattr(mod, "base_frozen", True))
            sig = (
                int(w_base.data_ptr()),
                int(w_base._version),
                int(la.data_ptr()),
                int(la._version),
                int(lb.data_ptr()),
                int(lb._version),
                int(w_eff.data_ptr()),
                str(work_dtype),
                s_mod,
                bfz,
            )
            if (not force) and _LORA_WEFF_CACHE.get(id(mod)) == sig:
                continue
            if bridge is not None and w_eff.is_cuda and (bridge_fuse is not None or fuse_fn is not None):
                if stm is None:
                    stm = int(torch.cuda.current_stream(w_eff.device).cuda_stream) if raw_stream is None else int(raw_stream)
                w_eff_f32 = getattr(mod, "w_eff_f32", None)
                la_w = getattr(mod, "lora_a_work", None)
                lb_w = getattr(mod, "lora_b_work", None)
                if work_dtype == "bf16" and (la_w is None or lb_w is None):
                    if la_w is None:
                        la_w = la.detach().to(dtype=torch.bfloat16).contiguous()
                        mod.lora_a_work = la_w
                    else:
                        la_w.copy_(la.detach().to(dtype=torch.bfloat16))
                    if lb_w is None:
                        lb_w = lb.detach().to(dtype=torch.bfloat16).contiguous()
                        mod.lora_b_work = lb_w
                    else:
                        lb_w.copy_(lb.detach().to(dtype=torch.bfloat16))
                gpu_slots.append(
                    (
                        int(w_base.data_ptr()),
                        0 if w_eff_f32 is None else int(w_eff_f32.data_ptr()),
                        int(w_eff.data_ptr()),
                        int(la.data_ptr()),
                        int(lb.data_ptr()),
                        0 if la_w is None else int(la_w.data_ptr()),
                        0 if lb_w is None else int(lb_w.data_ptr()),
                        int(w_base.shape[0]),
                        int(w_base.shape[1]),
                        int(la.shape[0]),
                        s_mod,
                        bfz,
                    )
                )
            else:
                merged = w_base.float() + s_mod * (lb.float() @ la.float())
                w_eff.copy_(merged.to(dtype=dt_torch))
                la_w = getattr(mod, "lora_a_work", None)
                lb_w = getattr(mod, "lora_b_work", None)
                if la_w is not None:
                    la_w.copy_(la.detach().to(dtype=dt_torch))
                if lb_w is not None:
                    lb_w.copy_(lb.detach().to(dtype=dt_torch))
            pending_sigs.append((id(mod), sig))
            refreshed += 1
    if gpu_slots and stm is not None:
        if bridge_fuse is not None:
            bridge_fuse(stm, work_dtype, gpu_slots)
        else:
            assert fuse_fn is not None
            fuse_fn(bridge, stm, work_dtype, gpu_slots)
    if pending_sigs:
        invalidate_scoped_eval_cache(blocks)
        for mid, sig in pending_sigs:
            _LORA_WEFF_CACHE[mid] = sig
    return refreshed


_PRELN_LORA_TO_LAYER_SLOT: Tuple[int, ...] = (0, 2, 4, 6, 23, 25)


def _bridge_supports_w2_zero_eval(bridge: Any) -> bool:
    return bool(
        hasattr(bridge, "grad_norm_sq_f32")
        or _sig_has_kw(getattr(bridge, "forward", None), "recompute_ffn_up")
        or _sig_has_kw(getattr(bridge, "forward", None), "skip_out_ptrs")
    )


class _TensorLeapPreLnVarlenFn(torch.autograd.Function):
    """Reentrant, zero-copy CUDA-stream autograd function for generic `PreLnVarlenBridge` (Wave-2)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_padded: torch.Tensor,
        cu_seqlens: torch.Tensor,
        pos_ids: Optional[torch.Tensor],
        pos_u: Optional[torch.Tensor],
        rope_mask: Optional[torch.Tensor],
        mod_id: Optional[torch.Tensor],
        causal_end: Optional[torch.Tensor],
        allow_mask_u64: int,
        global_kv_prefix: int,
        bwd_start_layer: int,
        base_frozen: bool,
        total_tokens: int,
        max_seqlen: int,
        n_layers: int,
        req_skips_t: Tuple[int, ...],
        bridge: Any,
        work_dtype_str: str,
        use_fp8_gemm: bool,
        eval_cache_tag: Optional[Tuple[Any, ...]],
        bridge_cfg_flags: Optional[Dict[str, Any]],
        recompute_ffn_up: bool,
        lora_meta_slots: Optional[Tuple[Tuple[int, int, int, float, bool], ...]],
        n_flat_params: int,
        *all_tensors: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        if bwd_start_layer < 0 or bwd_start_layer > n_layers:
            raise ValueError(f"bwd_start_layer={bwd_start_layer} out of [0, {n_layers}]")
        if bwd_start_layer > 0 and ctx.needs_input_grad[0]:
            raise ValueError("bwd_start_layer > 0 requires dx_out disabled (input x must not require grad)")

        flat_params = all_tensors[:n_flat_params]
        lora_pack = all_tensors[n_flat_params:]
        n_lora_slots = 0 if lora_meta_slots is None else len(lora_meta_slots)
        if len(lora_pack) != n_lora_slots * 4:
            raise ValueError(f"Expected {n_lora_slots * 4} trailing LoRA tensors (wb,w_eff_f32,a,b), got {len(lora_pack)}")

        torch_work_dtype = torch.bfloat16 if work_dtype_str == "bf16" else torch.float32
        elem_bytes = 2 if work_dtype_str == "bf16" else 4
        B, L, D = x_padded.shape
        device = x_padded.device

        x_w = x_padded if (x_padded.dtype == torch_work_dtype and x_padded.is_contiguous()) else x_padded.to(dtype=torch_work_dtype).contiguous()
        cu_i32 = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.to(dtype=torch.int32).contiguous()
        pos_ids_c = None if pos_ids is None else (pos_ids if (pos_ids.dtype == torch.int32 and pos_ids.is_contiguous()) else pos_ids.to(dtype=torch.int32).contiguous())
        pos_u_c = None if pos_u is None else (pos_u if (pos_u.dtype == torch.float32 and pos_u.is_contiguous()) else pos_u.to(dtype=torch.float32).contiguous())
        rope_mask_c = None if rope_mask is None else (rope_mask if (rope_mask.dtype == torch.uint8 and rope_mask.is_contiguous()) else rope_mask.to(dtype=torch.uint8).contiguous())
        mod_id_c = None if mod_id is None else (mod_id if (mod_id.dtype == torch.uint8 and mod_id.is_contiguous()) else mod_id.to(dtype=torch.uint8).contiguous())
        causal_end_c = None if causal_end is None else (causal_end if (causal_end.dtype == torch.int32 and causal_end.is_contiguous()) else causal_end.to(dtype=torch.int32).contiguous())

        need_bwd = any(ctx.needs_input_grad)
        orig_dtypes: List[Optional[torch.dtype]] = [None if t is None else t.dtype for t in flat_params]
        orig_shapes: List[Optional[Tuple[int, ...]]] = [None if t is None else tuple(t.shape) for t in flat_params]
        non_null_indices = [i for i, t in enumerate(flat_params) if t is not None]

        # Keep FP32-only gate bias & ValueResidual logits in FP32 even when work_dtype == "bf16"
        # (`conv_pre_attn_w`/`conv_pre_ffn_w` match `work_dtype` in `preln_varlen_bridge.rs`!).
        def _is_fp32_pinned_slot(flat_idx: int) -> bool:
            return (flat_idx % _PRELN_LAYER_SLOTS) in _PRELN_FP32_PINNED_SLOTS

        use_slab = (work_dtype_str == "bf16") and (n_lora_slots == 0)
        w_slab: Optional[torch.Tensor] = None
        slot_offsets: Optional[List[Optional[int]]] = None
        fp32_pinned_work: Dict[int, torch.Tensor] = {}
        w_work: Optional[List[Optional[torch.Tensor]]] = None

        if use_slab:
            slab_params: List[Optional[torch.Tensor]] = []
            for i, t in enumerate(flat_params):
                if t is not None and _is_fp32_pinned_slot(i):
                    slab_params.append(None)
                    fp32_pinned_work[i] = t.detach() if (t.dtype == torch.float32 and t.is_contiguous()) else t.detach().float().contiguous()
                else:
                    slab_params.append(t)
            if (not need_bwd) and eval_cache_tag is not None:
                bid, dev_idx_c, dt_str_c = eval_cache_tag
                scope_map = _SCOPED_EVAL_WEIGHT_CACHE.get(bid)
                if scope_map is not None:
                    ckey = (dev_idx_c, f"preln:{dt_str_c}", _param_cache_signature(flat_params))
                    hit = scope_map.get(ckey)
                    if hit is not None:
                        w_slab, layer_ptrs = hit
                        layer_ptrs = [list(r) for r in layer_ptrs]
                    else:
                        w_slab, slot_offsets, _ = _pack_params_into_slab(slab_params, torch_work_dtype, device)
                        layer_ptrs = _build_strided_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers, _PRELN_LAYER_SLOTS)
                        scope_map[ckey] = (w_slab, [list(r) for r in layer_ptrs])
                else:
                    w_slab, slot_offsets, _ = _pack_params_into_slab(slab_params, torch_work_dtype, device)
                    layer_ptrs = _build_strided_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers, _PRELN_LAYER_SLOTS)
            else:
                w_slab, slot_offsets, _ = _pack_params_into_slab(slab_params, torch_work_dtype, device)
                layer_ptrs = _build_strided_slab_ptr_table(int(w_slab.data_ptr()), elem_bytes, slot_offsets, n_layers, _PRELN_LAYER_SLOTS)
            for idx, pt in fp32_pinned_work.items():
                layer_ptrs[idx // _PRELN_LAYER_SLOTS][idx % _PRELN_LAYER_SLOTS] = int(pt.data_ptr())
        else:
            w_work = [
                None
                if t is None
                else (
                    (t.detach() if (t.dtype == torch.float32 and t.is_contiguous()) else t.detach().float().contiguous())
                    if _is_fp32_pinned_slot(i)
                    else (t.detach() if (t.dtype == torch_work_dtype and t.is_contiguous()) else t.detach().to(dtype=torch_work_dtype).contiguous())
                )
                for i, t in enumerate(flat_params)
            ]
            layer_ptrs = _build_strided_ptr_table(w_work, n_layers, _PRELN_LAYER_SLOTS)

        lora_ptrs_arg: Optional[List[List[Optional[Tuple[Any, ...]]]]] = None
        lora_save_tensors: List[torch.Tensor] = []
        lora_orig_dtypes: List[Tuple[torch.dtype, torch.dtype]] = []
        lora_orig_shapes: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        if n_lora_slots > 0 and lora_meta_slots is not None:
            lora_ptrs_arg = [[None] * 6 for _ in range(n_layers)]
            for k, (lid, s6, rank, s_mod, slot_frozen) in enumerate(lora_meta_slots):
                wb_raw, weff_f32_raw, la_raw, lb_raw = lora_pack[k * 4 : k * 4 + 4]
                if wb_raw is None or la_raw is None or lb_raw is None:
                    raise ValueError(f"Active LoRA slot (layer={lid}, slot={s6}) missing w_base/lora_a/lora_b.")
                wb_f32 = wb_raw.detach() if (wb_raw.dtype == torch.float32 and wb_raw.is_contiguous()) else wb_raw.detach().float().contiguous()
                weff_f32_ptr = 0
                weff_f32_t: Optional[torch.Tensor] = None
                if weff_f32_raw is not None:
                    weff_f32_t = weff_f32_raw.detach() if (weff_f32_raw.dtype == torch.float32 and weff_f32_raw.is_contiguous()) else weff_f32_raw.detach().float().contiguous()
                    weff_f32_ptr = int(weff_f32_t.data_ptr())
                af = la_raw.detach() if (la_raw.dtype == torch.float32 and la_raw.is_contiguous()) else la_raw.detach().float().contiguous()
                bf = lb_raw.detach() if (lb_raw.dtype == torch.float32 and lb_raw.is_contiguous()) else lb_raw.detach().float().contiguous()
                aw = af if work_dtype_str == "fp32" else af.to(dtype=torch_work_dtype).contiguous()
                bw = bf if work_dtype_str == "fp32" else bf.to(dtype=torch_work_dtype).contiguous()
                assert w_work is not None
                w_eff_work_t = w_work[lid * _PRELN_LAYER_SLOTS + _PRELN_LORA_TO_LAYER_SLOT[s6]]
                if w_eff_work_t is None:
                    raise ValueError(f"Active LoRA slot (layer={lid}, slot={s6}) missing w_eff tensor.")
                lora_ptrs_arg[lid][s6] = (
                    int(wb_f32.data_ptr()),
                    weff_f32_ptr,
                    int(w_eff_work_t.data_ptr()),
                    int(af.data_ptr()),
                    int(bf.data_ptr()),
                    int(aw.data_ptr()),
                    int(bw.data_ptr()),
                    int(wb_f32.shape[0]),
                    int(wb_f32.shape[1]),
                    int(rank),
                    float(s_mod),
                    bool(slot_frozen),
                )
                lora_orig_dtypes.append((la_raw.dtype, lb_raw.dtype))
                lora_orig_shapes.append((tuple(la_raw.shape), tuple(lb_raw.shape)))
                lora_save_tensors.extend([wb_f32, af, bf, aw, bw])
                if weff_f32_t is not None:
                    lora_save_tensors.append(weff_f32_t)

        last_idx = n_layers - 1
        out_hidden = torch.empty((B, L, D), dtype=torch_work_dtype, device=device)
        skip_outs_by_layer: Dict[int, torch.Tensor] = {}
        skip_out_ptrs_list: Optional[List[int]] = None
        fwd_supports_skips = _sig_has_kw(bridge.forward, "skip_out_ptrs")
        fwd_supports_recomp = _sig_has_kw(bridge.forward, "recompute_ffn_up")
        fwd_supports_fp8 = _sig_has_kw(bridge.forward, "use_fp8_gemm")
        if any(rid != last_idx for rid in req_skips_t):
            if not fwd_supports_skips:
                raise RuntimeError("PreLnVarlenBridge.forward does not accept skip_out_ptrs for intermediate skip_layers.")
            skip_out_ptrs_list = [0] * n_layers
            for rid in req_skips_t:
                if rid == last_idx:
                    skip_outs_by_layer[rid] = out_hidden
                else:
                    st = torch.empty((B, L, D), dtype=torch_work_dtype, device=device)
                    skip_outs_by_layer[rid] = st
                    skip_out_ptrs_list[rid] = int(st.data_ptr())
        else:
            skip_outs_by_layer[last_idx] = out_hidden

        cur_stream = torch.cuda.current_stream(device)
        raw_stream = int(cur_stream.cuda_stream)
        use_zero_vram_eval = (not need_bwd) and _bridge_supports_w2_zero_eval(bridge)
        if use_zero_vram_eval:
            saved_acts: Optional[torch.Tensor] = None
            act_bytes = 0
            saved_acts_ptr = 0
        else:
            sab_kwargs: Dict[str, Any] = {}
            if _sig_has_kw(bridge.saved_acts_bytes, "recompute_ffn_up"):
                sab_kwargs["recompute_ffn_up"] = bool(recompute_ffn_up)
            if _sig_has_kw(bridge.saved_acts_bytes, "bwd_start_layer_hint"):
                sab_kwargs["bwd_start_layer_hint"] = int(bwd_start_layer)
            act_bytes = int(bridge.saved_acts_bytes(int(total_tokens), int(B), work_dtype_str, **sab_kwargs))
            if need_bwd:
                saved_acts = torch.empty((act_bytes,), dtype=torch.uint8, device=device)
            else:
                saved_acts = _get_eval_saved_acts_buf(device, raw_stream, act_bytes)
            saved_acts_ptr = int(saved_acts.data_ptr())

        x_w.record_stream(cur_stream)
        cu_i32.record_stream(cur_stream)
        if saved_acts is not None:
            saved_acts.record_stream(cur_stream)
        if w_slab is not None:
            w_slab.record_stream(cur_stream)
        for _pt in fp32_pinned_work.values():
            _pt.record_stream(cur_stream)
        for _lt in lora_save_tensors:
            _lt.record_stream(cur_stream)
        for _st in skip_outs_by_layer.values():
            _st.record_stream(cur_stream)
        for _mt in (pos_ids_c, pos_u_c, rope_mask_c, mod_id_c, causal_end_c):
            if _mt is not None:
                _mt.record_stream(cur_stream)

        fwd_kwargs: Dict[str, Any] = {}
        if fwd_supports_skips and skip_out_ptrs_list is not None:
            fwd_kwargs["skip_out_ptrs"] = skip_out_ptrs_list
        if fwd_supports_recomp:
            fwd_kwargs["recompute_ffn_up"] = bool(recompute_ffn_up)
        if _sig_has_kw(bridge.forward, "bwd_start_layer_hint") and need_bwd:
            fwd_kwargs["bwd_start_layer_hint"] = int(bwd_start_layer)
        if fwd_supports_fp8:
            fwd_kwargs["use_fp8_gemm"] = bool(use_fp8_gemm)

        _is_causal_v = bool((bridge_cfg_flags or {}).get("is_causal", False))
        _apply_rope_v = bool((bridge_cfg_flags or {}).get("apply_rope", True))
        bridge.forward(
            raw_stream,
            work_dtype_str,
            int(x_w.data_ptr()),
            int(cu_i32.data_ptr()),
            0 if pos_ids_c is None else int(pos_ids_c.data_ptr()),
            saved_acts_ptr,
            int(act_bytes),
            int(out_hidden.data_ptr()),
            int(B),
            int(L),
            int(total_tokens),
            int(max_seqlen),
            layer_ptrs,
            lora_ptrs_arg,
            _is_causal_v,
            0 if mod_id_c is None else int(mod_id_c.data_ptr()),
            int(allow_mask_u64),
            0 if causal_end_c is None else int(causal_end_c.data_ptr()),
            int(global_kv_prefix),
            0 if rope_mask_c is None else int(rope_mask_c.data_ptr()),
            0 if pos_u_c is None else int(pos_u_c.data_ptr()),
            _apply_rope_v,
            **fwd_kwargs,
        )

        ctx.bridge = bridge
        ctx.work_dtype_str = work_dtype_str
        ctx.torch_work_dtype = torch_work_dtype
        ctx.elem_bytes = elem_bytes
        ctx.x_orig_dtype = x_padded.dtype
        ctx.B = int(B)
        ctx.L = int(L)
        ctx.D = int(D)
        ctx.total_tokens = int(total_tokens)
        ctx.max_seqlen = int(max_seqlen)
        ctx.n_layers = int(n_layers)
        ctx.req_skips_t = tuple(int(r) for r in req_skips_t)
        ctx.act_bytes = int(act_bytes)
        ctx.allow_mask_u64 = int(allow_mask_u64)
        ctx.global_kv_prefix = int(global_kv_prefix)
        ctx.bwd_start_layer = int(bwd_start_layer)
        ctx.base_frozen = bool(base_frozen)
        ctx.use_fp8_gemm = bool(use_fp8_gemm)
        ctx.recompute_ffn_up = bool(recompute_ffn_up)
        ctx.orig_dtypes = orig_dtypes
        ctx.orig_shapes = orig_shapes
        ctx.non_null_indices = non_null_indices
        ctx.use_slab = use_slab
        ctx.slot_offsets = slot_offsets
        ctx.bridge_cfg_flags = bridge_cfg_flags
        ctx.fp32_pinned_indices = sorted(fp32_pinned_work.keys())
        ctx.n_flat_params = int(n_flat_params)
        ctx.lora_meta_slots = lora_meta_slots
        ctx.lora_ptrs_arg = lora_ptrs_arg
        ctx.lora_orig_dtypes = lora_orig_dtypes
        ctx.lora_orig_shapes = lora_orig_shapes
        ctx.n_lora_saved = len(lora_save_tensors)

        opt_meta = [t for t in (pos_ids_c, pos_u_c, rope_mask_c, mod_id_c, causal_end_c) if t is not None]
        ctx.opt_meta_present = (
            pos_ids_c is not None,
            pos_u_c is not None,
            rope_mask_c is not None,
            mod_id_c is not None,
            causal_end_c is not None,
        )
        if need_bwd:
            assert saved_acts is not None
            if cu_i32.is_inference():
                cu_i32 = cu_i32.clone()
            opt_meta = [t.clone() if t.is_inference() else t for t in opt_meta]
            if use_slab and w_slab is not None:
                pinned_tensors = [fp32_pinned_work[i] for i in ctx.fp32_pinned_indices]
                ctx.save_for_backward(saved_acts, cu_i32, w_slab, *pinned_tensors, *lora_save_tensors, *opt_meta)
            else:
                assert w_work is not None
                ctx.save_for_backward(saved_acts, cu_i32, *[w_work[i] for i in non_null_indices], *lora_save_tensors, *opt_meta)

        return tuple(skip_outs_by_layer[rid] for rid in req_skips_t)

    @staticmethod
    def backward(ctx: Any, *grad_outs: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        saved = ctx.saved_tensors
        saved_acts = saved[0]
        cu_i32 = saved[1]
        n_layers = ctx.n_layers
        n_params = ctx.n_flat_params
        device = saved_acts.device
        work_dtype = ctx.torch_work_dtype

        cursor = 2
        if ctx.use_slab:
            w_slab = saved[cursor]
            cursor += 1
            layer_ptrs = _build_strided_slab_ptr_table(int(w_slab.data_ptr()), ctx.elem_bytes, ctx.slot_offsets, n_layers, _PRELN_LAYER_SLOTS)
            for idx in ctx.fp32_pinned_indices:
                pt = saved[cursor]
                cursor += 1
                layer_ptrs[idx // _PRELN_LAYER_SLOTS][idx % _PRELN_LAYER_SLOTS] = int(pt.data_ptr())
        else:
            w_non_null = saved[cursor : cursor + len(ctx.non_null_indices)]
            cursor += len(ctx.non_null_indices)
            w_work: List[Optional[torch.Tensor]] = [None] * n_params
            for idx, t in zip(ctx.non_null_indices, w_non_null):
                w_work[idx] = t
            layer_ptrs = _build_strided_ptr_table(w_work, n_layers, _PRELN_LAYER_SLOTS)

        if ctx.n_lora_saved:
            cursor += ctx.n_lora_saved

        meta_ptrs: List[int] = []
        for present in ctx.opt_meta_present:
            if present:
                meta_ptrs.append(int(saved[cursor].data_ptr()))
                cursor += 1
            else:
                meta_ptrs.append(0)
        pos_ids_ptr, pos_u_ptr, rope_mask_ptr, mod_id_ptr, causal_end_ptr = meta_ptrs

        last_idx = n_layers - 1
        grad_by_layer = {int(rid): g for rid, g in zip(ctx.req_skips_t, grad_outs)}
        g_last = grad_by_layer.get(last_idx)
        dy_work = (
            torch.zeros((ctx.B, ctx.L, ctx.D), dtype=work_dtype, device=device)
            if g_last is None
            else (g_last if (g_last.dtype == work_dtype and g_last.is_contiguous()) else g_last.to(dtype=work_dtype).contiguous())
        )
        d_skip_tensors: List[torch.Tensor] = []
        d_skip_ptrs_list: Optional[List[int]] = None
        if any(rid != last_idx and grad_by_layer.get(rid) is not None for rid in ctx.req_skips_t):
            if not _sig_has_kw(ctx.bridge.backward, "d_skip_ptrs"):
                raise RuntimeError("PreLnVarlenBridge.backward does not accept d_skip_ptrs for intermediate skip_layers.")
            d_skip_ptrs_list = [0] * n_layers
            for rid in ctx.req_skips_t:
                if rid == last_idx:
                    continue
                gs = grad_by_layer.get(rid)
                if gs is None or rid < ctx.bwd_start_layer:
                    continue
                gs_w = gs if (gs.dtype == work_dtype and gs.is_contiguous()) else gs.to(dtype=work_dtype).contiguous()
                d_skip_tensors.append(gs_w)
                d_skip_ptrs_list[rid] = int(gs_w.data_ptr())

        n_leading = 23
        compute_dw_base = not ctx.base_frozen
        grad_offsets: List[Optional[int]] = [None] * n_params
        cur = 0
        for idx in ctx.non_null_indices:
            layer_id = idx // _PRELN_LAYER_SLOTS
            slot_id = idx % _PRELN_LAYER_SLOTS
            if layer_id < ctx.bwd_start_layer:
                continue
            if (not compute_dw_base) and _is_base_linear_slot(slot_id):
                continue
            if not _is_slot_active_for_cfg(layer_id, slot_id, ctx.bridge_cfg_flags):
                continue
            if not ctx.needs_input_grad[n_leading + idx]:
                continue
            shp = ctx.orig_shapes[idx]
            numel = 1
            for s in shp:
                numel *= s
            off = (cur + 15) & ~15
            grad_offsets[idx] = off
            cur = off + numel
        g_slab = torch.zeros((max(16, (cur + 15) & ~15),), dtype=torch.float32, device=device)
        grad_ptrs = _build_strided_slab_ptr_table(int(g_slab.data_ptr()), 4, grad_offsets, n_layers, _PRELN_LAYER_SLOTS)

        lora_g_ptrs: Optional[List[Optional[List[Optional[Tuple[int, int]]]]]] = None
        lora_g_bufs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        if ctx.lora_meta_slots is not None and ctx.lora_ptrs_arg is not None:
            lora_g_ptrs = [[None] * 6 for _ in range(n_layers)]
            for k, (lid, s6, _rank, _s_mod, _slot_frozen) in enumerate(ctx.lora_meta_slots):
                if lid < ctx.bwd_start_layer:
                    lora_g_bufs.append(None)
                    continue
                shp_a, shp_b = ctx.lora_orig_shapes[k]
                da = torch.empty(shp_a, dtype=torch.float32, device=device)
                db = torch.empty(shp_b, dtype=torch.float32, device=device)
                lora_g_bufs.append((da, db))
                lora_g_ptrs[lid][s6] = (int(da.data_ptr()), int(db.data_ptr()))

        dx_work = torch.empty((ctx.B, ctx.L, ctx.D), dtype=work_dtype, device=device) if ctx.needs_input_grad[0] else None
        dx_ptr = int(dx_work.data_ptr()) if dx_work is not None else 0

        cur_stream = torch.cuda.current_stream(device)
        raw_stream = int(cur_stream.cuda_stream)
        dy_work.record_stream(cur_stream)
        g_slab.record_stream(cur_stream)
        if dx_work is not None:
            dx_work.record_stream(cur_stream)
        for _gs in d_skip_tensors:
            _gs.record_stream(cur_stream)
        for _pair in lora_g_bufs:
            if _pair is not None:
                _pair[0].record_stream(cur_stream)
                _pair[1].record_stream(cur_stream)

        bwd_kwargs: Dict[str, Any] = {}
        if _sig_has_kw(ctx.bridge.backward, "d_skip_ptrs") and d_skip_ptrs_list is not None:
            bwd_kwargs["d_skip_ptrs"] = d_skip_ptrs_list
        if _sig_has_kw(ctx.bridge.backward, "recompute_ffn_up"):
            bwd_kwargs["recompute_ffn_up"] = bool(ctx.recompute_ffn_up)
        if _sig_has_kw(ctx.bridge.backward, "bwd_start_layer_hint"):
            bwd_kwargs["bwd_start_layer_hint"] = int(ctx.bwd_start_layer)
        if _sig_has_kw(ctx.bridge.backward, "use_fp8_gemm"):
            bwd_kwargs["use_fp8_gemm"] = bool(ctx.use_fp8_gemm)

        _is_causal_b = bool((ctx.bridge_cfg_flags or {}).get("is_causal", False))
        _apply_rope_b = bool((ctx.bridge_cfg_flags or {}).get("apply_rope", True))
        ctx.bridge.backward(
            raw_stream,
            ctx.work_dtype_str,
            int(dy_work.data_ptr()),
            int(cu_i32.data_ptr()),
            pos_ids_ptr,
            int(saved_acts.data_ptr()),
            int(ctx.act_bytes),
            dx_ptr,
            ctx.B,
            ctx.L,
            ctx.total_tokens,
            ctx.max_seqlen,
            layer_ptrs,
            grad_ptrs,
            ctx.lora_ptrs_arg,
            lora_g_ptrs,
            _is_causal_b,
            mod_id_ptr,
            ctx.allow_mask_u64,
            causal_end_ptr,
            ctx.global_kv_prefix,
            rope_mask_ptr,
            pos_u_ptr,
            _apply_rope_b,
            int(ctx.bwd_start_layer),
            bool(compute_dw_base),
            **bwd_kwargs,
        )

        dx_out = (dx_work if dx_work.dtype == ctx.x_orig_dtype else dx_work.to(dtype=ctx.x_orig_dtype)) if dx_work is not None else None
        param_grads: List[Optional[torch.Tensor]] = []
        for idx in range(n_params):
            off = grad_offsets[idx]
            if off is None:
                param_grads.append(None)
            else:
                shp = ctx.orig_shapes[idx]
                numel = 1
                for s in shp:
                    numel *= s
                gb = g_slab[off : off + numel].view(shp)
                dt = ctx.orig_dtypes[idx]
                param_grads.append(gb if gb.dtype == dt else gb.to(dtype=dt))

        lora_grads: List[Optional[torch.Tensor]] = []
        if ctx.lora_meta_slots is not None:
            for k, pair in enumerate(lora_g_bufs):
                if pair is None:
                    lora_grads.extend([None, None, None, None])
                else:
                    da, db = pair
                    dt_a, dt_b = ctx.lora_orig_dtypes[k]
                    ga_out = da if da.dtype == dt_a else da.to(dtype=dt_a)
                    gb_out = db if db.dtype == dt_b else db.to(dtype=dt_b)
                    lora_grads.extend([None, None, ga_out, gb_out])

        return (dx_out, *([None] * (n_leading - 1)), *param_grads, *lora_grads)


def run_tensorleap_preln_backbone(
    model: Any,
    x: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    mode: str = "bf16",
    stage: Optional[str] = None,
    preset: Optional[str] = None,
    pos_ids: Optional[torch.Tensor] = None,
    pos_u: Optional[torch.Tensor] = None,
    rope_mask: Optional[torch.Tensor] = None,
    mod_id: Optional[torch.Tensor] = None,
    allow_mask: Optional[Any] = None,
    causal_end: Optional[torch.Tensor] = None,
    global_kv_prefix: int = 0,
    base_frozen: bool = False,
    bwd_start_layer: int = 0,
    forbid_sub8: bool = True,
    recompute_ffn_up: bool = False,
    is_causal: Optional[bool] = None,
    apply_rope: Optional[bool] = None,
    allow_sm89_fp8_test: bool = False,
    precomputed_cu_seqlens: Optional[torch.Tensor] = None,
    precomputed_total_tokens: Optional[int] = None,
    precomputed_max_seqlen: Optional[int] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]]:
    """Run MeguvizCAC v5.0.0 Pre-LN backbone (`mmBERT-12L` or `2L-384` fusion) via generic `PreLnVarlenBridge`.

    Returns `(h_last, skip_toks, h_t1)` or `None` on CPU / export / unsupported SM / non-contiguous mask fallback.
    """
    m_raw = str(mode or "off").lower().strip()
    if m_raw == "off" or _is_tracing_or_compiling() or (not x.is_cuda):
        return None
    avail, _ = is_tensorleap_preln_available(x.device)
    if not avail:
        return None

    blocks = _resolve_scoped_block_list(model)
    if blocks is None or len(blocks) == 0:
        return None
    B, L, D = x.shape
    if B == 0 or L == 0:
        return None

    dev_idx = _active_dev_index(x.device)
    if dev_idx not in _SM120_SAFETY_APPLIED:
        configure_blackwell_sm120_safety(x.device)

    flat_params, lora_meta, any_qat, has_lora = _extract_preln_flat_params(
        blocks,
        forbid_sub8=forbid_sub8,
        prefer_raw_for_lora=True,
    )
    m = resolve_tensorleap_precision(
        m_raw,
        x.device,
        any_qat=any_qat,
        has_lora=has_lora,
        base_frozen=base_frozen,
        stage=stage,
        for_preln=True,
        allow_sm89_fp8_test=allow_sm89_fp8_test,
    )
    if m == "off":
        return None
    n_layers = len(blocks)
    last_idx = n_layers - 1
    orig_skips = [int(i) for i in getattr(model, "skip_layers", ())]
    t1_attr = getattr(model, "tier1_layers", None)
    t1_idx = (int(t1_attr) - 1) if (t1_attr is not None and 0 < int(t1_attr) <= n_layers) else None

    lora_meta_slots: List[Tuple[int, int, int, float, bool]] = []
    lora_tensors: List[Optional[torch.Tensor]] = []
    if has_lora:
        for lid, layer_loras in enumerate(lora_meta):
            if not layer_loras:
                continue
            for s6, entry in enumerate(layer_loras):
                if entry is None:
                    continue
                sm, la, lb = entry
                wb = getattr(sm, "w_base_deq_f32", None)
                weff = getattr(sm, "w_eff", None)
                if wb is None or weff is None:
                    return None
                weff_f32 = getattr(sm, "w_eff_f32", None)
                s_mod = float(getattr(sm, "lora_scale", 1.0))
                slot_frozen = bool(getattr(sm, "base_frozen", base_frozen))
                lora_meta_slots.append((lid, s6, int(la.shape[0]), s_mod, slot_frozen))
                lora_tensors.extend([wb, weff_f32, la, lb])

    if precomputed_cu_seqlens is not None and precomputed_total_tokens is not None and precomputed_max_seqlen is not None:
        cu_seqlens = precomputed_cu_seqlens
        total_tokens = int(precomputed_total_tokens)
        max_seqlen = int(precomputed_max_seqlen)
        if total_tokens <= 0 or max_seqlen <= 0:
            return None
    else:
        mask_bool = attn_mask > 0.5
        lengths = mask_bool.to(torch.int32).sum(dim=1)
        cu_seqlens = torch.zeros((B + 1,), dtype=torch.int32, device=x.device)
        torch.cumsum(lengths, dim=0, out=cu_seqlens[1:])
        pos_idx = torch.arange(L, dtype=torch.int32, device=x.device).unsqueeze(0)
        is_contig_i32 = (mask_bool == (pos_idx < lengths.unsqueeze(1))).all().to(torch.int32)
        meta_vals = torch.stack([cu_seqlens[-1], lengths.max(), is_contig_i32]).cpu().tolist()
        total_tokens, max_seqlen, is_contig = int(meta_vals[0]), int(meta_vals[1]), int(meta_vals[2])
        if is_contig == 0 or total_tokens <= 0 or max_seqlen <= 0:
            return None

    req_skips_set = set(orig_skips)
    req_skips_set.add(last_idx)
    if t1_idx is not None:
        req_skips_set.add(t1_idx)
    req_skips = tuple(sorted(req_skips_set))

    ov = dict(config_overrides or {})
    ov.setdefault("forbid_sub8", bool(forbid_sub8))
    if is_causal is not None:
        ov["is_causal"] = bool(is_causal)
    if apply_rope is not None:
        ov["apply_rope"] = bool(apply_rope)
    cfg = build_v500_preln_config(preset if preset is not None else model, **ov)
    if int(cfg["dim"]) != int(D) or int(cfg["n_layers"]) != int(n_layers):
        raise ValueError(f"PreLn config mismatch: cfg=(dim={cfg['dim']}, n_layers={cfg['n_layers']}) vs x/blocks=({D}, {n_layers})")

    work_dtype_str = "fp32" if m == "fp32" else "bf16"
    use_fp8 = m == "fp8"
    allow_mask_u64 = _pack_allow_mask_u64(allow_mask)

    bridge = get_or_create_preln_bridge(
        device_index=dev_idx,
        dim=int(cfg["dim"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        n_kv_heads=int(cfg["n_kv_heads"]),
        ffn_dim=int(cfg["ffn_dim"]),
        norm_kind=str(cfg["norm_kind"]),
        norm_eps=float(cfg["norm_eps"]),
        sub_ln=bool(cfg["sub_ln"]),
        sub_ln_eps=float(cfg["sub_ln_eps"]),
        l0_attn_norm_identity=bool(cfg["l0_attn_norm_identity"]),
        ffn_kind=str(cfg["ffn_kind"]),
        ffn_clamp_abs=float(cfg["ffn_clamp_abs"]),
        use_bias=bool(cfg["use_bias"]),
        qk_norm=bool(cfg["qk_norm"]),
        headwise_gate=bool(cfg["headwise_gate"]),
        value_residual_anchors=cfg["value_residual_anchors"],
        rope_theta_base=float(cfg["rope_theta_base"]),
        rope_theta_per_layer=cfg["rope_theta_per_layer"],
        swa_window_radius=cfg["swa_window_radius"],
        causal_dwconv_k=int(cfg["causal_dwconv_k"]),
        lora_rank=int(cfg["lora_rank"]),
        lora_alpha=float(cfg["lora_alpha"]),
        precision=str(m),
        forbid_sub8=bool(cfg["forbid_sub8"]),
    )

    if any(r != last_idx for r in req_skips) and not (
        _sig_has_kw(bridge.forward, "skip_out_ptrs") and _sig_has_kw(bridge.backward, "d_skip_ptrs")
    ):
        return None
    if (is_causal is not None and not _sig_has_kw(bridge.forward, "is_causal")) or (
        apply_rope is not None and not _sig_has_kw(bridge.forward, "apply_rope")
    ):
        return None

    if has_lora:
        with torch.no_grad():
            fuse_preln_lora_weff(
                blocks,
                bridge=bridge,
                lora_scale=1.0,
                work_dtype=work_dtype_str,
            )

    eval_cache_tag = None if (any_qat or has_lora or torch.is_grad_enabled()) else (id(blocks), dev_idx, work_dtype_str)
    bridge_cfg_flags = {
        "l0_attn_norm_identity": bool(cfg["l0_attn_norm_identity"]),
        "norm_kind": str(cfg["norm_kind"]),
        "qk_norm": bool(cfg["qk_norm"]),
        "sub_ln": bool(cfg["sub_ln"]),
        "headwise_gate": bool(cfg["headwise_gate"]),
        "value_residual_anchors": tuple(cfg["value_residual_anchors"]),
        "causal_dwconv_k": int(cfg["causal_dwconv_k"]),
        "is_causal": bool(cfg.get("is_causal", False if is_causal is None else is_causal)),
        "apply_rope": bool(cfg.get("apply_rope", True if apply_rope is None else apply_rope)),
    }
    outs = _TensorLeapPreLnVarlenFn.apply(
        x,
        cu_seqlens,
        pos_ids,
        pos_u,
        rope_mask,
        mod_id,
        causal_end,
        allow_mask_u64,
        int(global_kv_prefix),
        int(bwd_start_layer),
        bool(base_frozen),
        total_tokens,
        max_seqlen,
        n_layers,
        req_skips,
        bridge,
        work_dtype_str,
        use_fp8,
        eval_cache_tag,
        bridge_cfg_flags,
        bool(recompute_ffn_up and (not use_fp8)),
        tuple(lora_meta_slots) if has_lora else None,
        len(flat_params),
        *flat_params,
        *lora_tensors,
    )

    in_bf16_amp = (
        work_dtype_str == "bf16"
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    out_dtype = torch.bfloat16 if in_bf16_amp else x.dtype
    out_by_layer: Dict[int, torch.Tensor] = {}
    for layer_id, tensor in zip(req_skips, outs):
        out_by_layer[layer_id] = tensor if tensor.dtype == out_dtype else tensor.to(dtype=out_dtype)

    h_last = out_by_layer[last_idx]
    skip_toks = [out_by_layer[i] for i in orig_skips]
    h_t1: Optional[torch.Tensor] = None
    if t1_idx is not None:
        m_tok = attn_mask.unsqueeze(-1).to(out_dtype)
        t1_norm = getattr(model, "t1_norm", None)
        h_t1 = (t1_norm(out_by_layer[t1_idx]) if t1_norm is not None else out_by_layer[t1_idx]) * m_tok
    return h_last, skip_toks, h_t1


def classify_v500_no_decay_and_engram_row0(name: str, shape: Sequence[int]) -> Tuple[int, bool]:
    """Return `(qat_flags, exclude_row0)` encoding MeguvizCAC v5.0.0 `#382` §5 optimizer rules.

    `QAT_FLAG_NO_DECAY` (bit 0) applies to `g1_gate.{weight,bias}`, `resformer_g`/`vres_logit`,
    `engram.gate`, `SubLN`/`LN`, `BN`, and biases. Narrow `engram.emb_*` tables additionally
    exclude `row 0` (`+cols` offset) so `row 0 === +0.0f` never drifts under AdamW/QAT.
    """
    low = str(name or "").lower()
    is_engram_emb = ("engram" in low) and ("emb" in low) and len(shape) == 2
    no_decay = (
        is_engram_emb
        or low.endswith(".bias")
        or ("bias" in low.split(".")[-1])
        or ("g1_gate" in low)
        or ("headwise_gate" in low)
        or ("resformer_g" in low)
        or ("resf_g" in low)
        or ("vres_logit" in low)
        or ("engram.gate" in low)
        or ("sub_ln" in low)
        or ("sub_o" in low)
        or ("sub_down" in low)
        or ("layernorm" in low)
        or ("rmsnorm" in low)
        or (".ln1" in low)
        or (".ln2" in low)
        or (".q_norm" in low)
        or (".k_norm" in low)
        or ("bn" in low.split("."))
        or (len(shape) <= 1)
    )
    return (QAT_FLAG_NO_DECAY if no_decay else 0), is_engram_emb


def build_v500_qat_row_spans(
    entries: Sequence[Tuple[str, Sequence[int], int, int]],
    *,
    forbid_sub8: bool = True,
) -> List[Tuple[int, int, int, int, int, int, int]]:
    """Build packed 48B `QatRowSpanDesc` tuples `(elem_offset, len, row_cols, unit_start, unit_end, mode, flags)`.

    Each entry is `(param_name, shape, base_elem_offset, quant_mode)`. Enforces `forbid_sub8=True`
    (`ZERO U4` rule), attaches `QAT_FLAG_NO_DECAY`, and starts `engram.emb_*` spans at
    `base_elem_offset + row_cols` so `row 0 === +0.0f` stays strictly frozen.
    """
    spans: List[Tuple[int, int, int, int, int, int, int]] = []
    unit_cur = 0
    for name, shape, base_off, mode in entries:
        qmode = int(mode)
        if qmode < 0 or qmode > 5:
            raise ValueError(f"Unknown QAT mode={qmode} on '{name}' (expected 0..5)!")
        if forbid_sub8 and qmode in (2, 3, 4):
            raise ValueError(f"Sub-8-bit QAT mode={qmode} on '{name}' is FORBIDDEN when forbid_sub8=True!")
        shp = tuple(int(s) for s in shape)
        rows = shp[0] if len(shp) >= 2 else 1
        cols = 1
        for d in shp[1:]:
            cols *= d
        if len(shp) == 1:
            cols = shp[0]
        flags, excl_row0 = classify_v500_no_decay_and_engram_row0(name, shp)
        elem_off = int(base_off)
        eff_rows = rows
        if excl_row0 and rows > 0:
            elem_off += cols
            eff_rows = rows - 1
        if eff_rows <= 0 or cols <= 0:
            continue
        length = eff_rows * cols
        span_units = ((length + cols - 1) // cols) if qmode == 5 else ((length + 63) // 64)
        spans.append((elem_off, length, cols, unit_cur, unit_cur + span_units, qmode, flags))
        unit_cur += span_units
    return spans


def validate_optim_params_dict(optim_params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate all 12 required `adamw_fused_step_qat_w8row` keys (`#387` exact contract)."""
    import math as _math

    if not isinstance(optim_params, dict):
        raise ValueError("optim_params must be a dict containing all 12 required keys.")
    out: Dict[str, Any] = {}
    for k in _REQUIRED_OPTIM_PARAM_KEYS:
        if k not in optim_params:
            raise ValueError(f"Missing required optim_params key: '{k}'")
        v = optim_params[k]
        if k in ("use_ema", "skip_update"):
            out[k] = bool(v)
        else:
            fv = float(v)
            if not _math.isfinite(fv):
                raise ValueError(f"Non-finite optim_params['{k}']={v!r}")
            out[k] = fv
    if out["inv_bias_corr1"] <= 0.0 or out["inv_bias_corr2"] <= 0.0:
        raise ValueError("optim_params inv_bias_corr1 and inv_bias_corr2 must be strictly > 0.")
    if out["eps"] <= 0.0:
        raise ValueError("optim_params eps must be strictly > 0.")
    return out


def fused_adamw_w8_per_row_step(
    bridge: Any,
    master_fp32: torch.Tensor,
    grad_fp32: torch.Tensor,
    m_fp32: torch.Tensor,
    v_fp32: torch.Tensor,
    work_weights: torch.Tensor,
    spans_host: Sequence[Tuple[int, int, int, int, int, int, int]],
    optim_params: Dict[str, Any],
    *,
    n_decay: int,
    total_params: Optional[int] = None,
    work_dtype: str = "bf16",
    forbid_sub8: bool = True,
    ema_fp32: Optional[torch.Tensor] = None,
    spans_dev: Optional[torch.Tensor] = None,
    norm_sq: Optional[torch.Tensor] = None,
    out_grad_norm: Optional[torch.Tensor] = None,
    err_flag: Optional[torch.Tensor] = None,
    model: Optional[nn.Module] = None,
    raw_stream: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], int]:
    """Run fused `grad_norm_sq_f32` + `adamw_fused_step_qat_w8row` over flat caller-owned VRAM slabs.

    Enforces `forbid_sub8=True` (allows `mode=1` W8_gs64 & `mode=5` W8PerRow; bans sub-8 `2/3/4`),
    validates all 12 `optim_params` keys (`eps > 0`), checks `err_flag == 0`, and invalidates
    `_SCOPED_EVAL_WEIGHT_CACHE` / `_LORA_WEFF_CACHE` for `model` after updating weights (`P0-3`).
    NOTE: `grad_norm_sq_f32` reduces `0..total_params` — callers with excluded `engram.emb_*`
    `row 0` MUST use `padding_idx=0` or zero `grad[0]` beforehand so padded IDs never skew clip norm.
    """
    import struct as _struct

    for sp in spans_host:
        qm = int(sp[5])
        if qm < 0 or qm > 5:
            raise ValueError(f"Unknown QAT mode={qm} (expected 0..5)!")
        if forbid_sub8 and qm in (2, 3, 4):
            raise ValueError(f"Sub-8-bit QAT mode={qm} is FORBIDDEN when forbid_sub8=True!")
    clean_op = validate_optim_params_dict(optim_params)
    tot_p = int(master_fp32.numel() if total_params is None else total_params)
    tot_units = sum(max(0, int(sp[4]) - int(sp[3])) for sp in spans_host)
    if tot_p <= 0 or len(spans_host) == 0 or tot_units <= 0:
        raise ValueError("fused_adamw_w8_per_row_step requires non-empty master slab and spans.")

    device = master_fp32.device
    cur_stream = torch.cuda.current_stream(device)
    stm = int(cur_stream.cuda_stream) if raw_stream is None else int(raw_stream)
    if spans_dev is None:
        raw_bytes = b"".join(_struct.pack("<qqqqqiI", *(int(x) for x in sp)) for sp in spans_host)
        spans_dev = torch.tensor(list(raw_bytes), dtype=torch.uint8, device=device)
    if norm_sq is None:
        norm_sq = torch.zeros((1,), dtype=torch.float32, device=device)
    else:
        norm_sq.zero_()
    if out_grad_norm is None:
        out_grad_norm = torch.zeros((2,), dtype=torch.float32, device=device)
    if err_flag is None:
        err_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    else:
        err_flag.zero_()

    pack_fn = getattr(_tensorleap_py, "pack_optim_params", None) if _tensorleap_py is not None else None
    gn_fn = getattr(bridge, "grad_norm_sq_f32", None) or (
        getattr(_tensorleap_py, "grad_norm_sq_f32", None) if _tensorleap_py is not None else None
    )
    opt_fn = getattr(bridge, "adamw_fused_step_qat_w8row", None) or (
        getattr(_tensorleap_py, "adamw_fused_step_qat_w8row", None) if _tensorleap_py is not None else None
    )
    if gn_fn is None or opt_fn is None or pack_fn is None:
        raise RuntimeError("Rebuilt Wave-2 tensorleap_py missing pack_optim_params / grad_norm_sq_f32 / adamw_fused_step_qat_w8row.")

    params_bytes = pack_fn(clean_op)
    params_dev = torch.tensor(list(params_bytes), dtype=torch.uint8, device=device)

    if hasattr(bridge, "grad_norm_sq_f32"):
        gn_fn(stm, int(grad_fp32.data_ptr()), int(norm_sq.data_ptr()), tot_p)
    else:
        gn_fn(bridge, stm, int(grad_fp32.data_ptr()), int(norm_sq.data_ptr()), tot_p)

    ema_ptr = 0 if ema_fp32 is None else int(ema_fp32.data_ptr())
    args_tail = (
        stm,
        str(work_dtype),
        int(master_fp32.data_ptr()),
        int(grad_fp32.data_ptr()),
        int(m_fp32.data_ptr()),
        int(v_fp32.data_ptr()),
        int(work_weights.data_ptr()),
        ema_ptr,
        int(spans_dev.data_ptr()),
        len(spans_host),
        tot_units,
        int(norm_sq.data_ptr()),
        int(params_dev.data_ptr()),
        int(out_grad_norm.data_ptr()),
        int(n_decay),
        tot_p,
        bool(forbid_sub8),
        int(err_flag.data_ptr()),
        list(spans_host),
        clean_op,
    )
    if hasattr(bridge, "adamw_fused_step_qat_w8row"):
        opt_fn(*args_tail)
    else:
        opt_fn(bridge, *args_tail)

    ec = int(err_flag.item())
    if ec != 0:
        raise RuntimeError(f"adamw_fused_step_qat_w8row failed with err_flag={ec}")
    if model is not None:
        invalidate_scoped_eval_cache(model)
    return out_grad_norm, ec


def prepare_model_for_cpu_onnx_export(model: nn.Module) -> nn.Module:
    """Return a zero-residue CPU deepcopy ready for pure-FP32 Opset-17 INT32 ONNX export.

    `_BRIDGE_CACHE` / `_PRELN_BRIDGE_CACHE` hold zero `nn.Module` or tensor refs; this helper
    disarms `_tensorleap_mode` on all submodules, evicts any scoped eval cache entries for the copy,
    moves to CPU, and asserts zero CUDA parameters/buffers/handles remain.
    """
    import copy as _copy

    cpu_model = _copy.deepcopy(model)
    invalidate_scoped_eval_cache(model)
    for mod in cpu_model.modules():
        if hasattr(mod, "_tensorleap_mode"):
            setattr(mod, "_tensorleap_mode", "off")
        _SCOPED_EVAL_WEIGHT_CACHE.pop(id(mod), None)
        for attr in ("_tensorleap_bridge", "_preln_bridge"):
            if hasattr(mod, attr):
                setattr(mod, attr, None)
    cpu_model = cpu_model.to(device="cpu", dtype=torch.float32).eval()
    for n, p in cpu_model.named_parameters():
        if p.device.type != "cpu":
            raise RuntimeError(f"CUDA residue parameter left after CPU export prep: {n} on {p.device}")
    for n, buf in cpu_model.named_buffers():
        if buf.device.type != "cpu":
            raise RuntimeError(f"CUDA residue buffer left after CPU export prep: {n} on {buf.device}")
    for mod in cpu_model.modules():
        if getattr(mod, "_tensorleap_mode", "off") != "off":
            raise RuntimeError(f"TensorLeap mode still armed after CPU export prep on {type(mod).__name__}")
    return cpu_model


# ---------------------------------------------------------------------------
# TensorLeap v0.6 — 16GB VRAM Quality Dividends for MeguvizCAC v3.2.0
# ---------------------------------------------------------------------------

class VramHardNegBankPaucV320:
    """L1-Compliant 16K VRAM Hard-Negative Memory Bank + Shift-Invariant Smooth TopPush pAUC Loss.

    CRITICAL L1 GUARDRAIL:
      - ONLY non-Q3 human negatives (`y_ai == 0` AND `is_q3 == False`, i.e. `hu_nonq3_mask`) are
        pushed into the memory bank and penalized as hard negatives!
      - Never allows Q3 (AI+Promo) or unlabeled rows to contaminate the FPR@1% threshold `tau`.
      - Symmetric shift-invariant design (`pos > tau + margin` AND `hard_neg < tau - neg_margin`)
        eliminates positive bias drift while directly compressing the top-1% human false-positive tail.
    """

    def __init__(
        self,
        device: torch.device,
        bank_cap: int = 16384,
        margin: float = 1.5,
        neg_margin: float = 0.5,
        gamma: float = 2.0,
        neg_ratio: float = 0.5,
        top_q: float = 0.01,
        min_fill: int = 512,
        hard_neg_topk_frac: float = 0.0,
        tau_clamp: Optional[Tuple[float, float]] = None,
        read_before_push: bool = False,
        bank_clamp: float = 20.0,
    ):
        self.device = device
        self.bank_cap = int(max(512, bank_cap))
        self.margin = float(margin)
        self.neg_margin = float(neg_margin)
        self.gamma = float(gamma)
        self.neg_ratio = float(neg_ratio)
        self.top_q = float(min(max(top_q, 0.002), 0.10))
        self.min_fill = int(min(max(16, min_fill), self.bank_cap))
        self.hard_neg_topk_frac = float(max(0.0, min(1.0, hard_neg_topk_frac)))
        self.tau_clamp = (float(tau_clamp[0]), float(tau_clamp[1])) if tau_clamp is not None else None
        self.read_before_push = bool(read_before_push)
        self.bank_clamp = float(max(5.0, bank_clamp))
        self.bank = torch.full((self.bank_cap,), -self.bank_clamp, dtype=torch.float32, device=device)
        self.cursor = 0
        self.filled = 0

    def reset(self) -> None:
        self.bank.fill_(-self.bank_clamp)
        self.cursor = 0
        self.filled = 0

    @torch.no_grad()
    def _push_negatives(self, neg_logits: torch.Tensor) -> None:
        n = int(neg_logits.numel())
        if n <= 0:
            return
        vals = neg_logits.detach().float().clamp(-self.bank_clamp, self.bank_clamp).reshape(-1)
        if n >= self.bank_cap:
            self.bank.copy_(vals[-self.bank_cap :])
            self.cursor = 0
            self.filled = self.bank_cap
            return
        end = self.cursor + n
        if end <= self.bank_cap:
            self.bank[self.cursor : end].copy_(vals)
        else:
            first = self.bank_cap - self.cursor
            self.bank[self.cursor :].copy_(vals[:first])
            self.bank[: n - first].copy_(vals[first:])
        self.cursor = end % self.bank_cap
        self.filled = min(self.bank_cap, self.filled + n)

    @torch.no_grad()
    def push_only(
        self,
        logit_ai: torch.Tensor,
        y_ai: torch.Tensor,
        hu_nonq3_mask: torch.Tensor,
        ai_valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        z = logit_ai.detach().float().reshape(-1)
        y = y_ai.detach().float().reshape(-1)
        neg_m = hu_nonq3_mask.bool().reshape(-1) & (y < 0.5)
        if ai_valid_mask is not None:
            neg_m = neg_m & ai_valid_mask.bool().reshape(-1)
        self._push_negatives(z[neg_m])

    @torch.no_grad()
    def current_tau(self) -> float:
        if self.filled < self.min_fill:
            return 0.0
        active = self.bank[: self.filled]
        k = max(1, int(round(self.filled * self.top_q)))
        topk_vals = torch.topk(active, k=k, largest=True, sorted=False).values
        tau_v = float(topk_vals.mean().item())
        if self.tau_clamp is not None:
            tau_v = max(self.tau_clamp[0], min(self.tau_clamp[1], tau_v))
        return tau_v

    def compute_loss(
        self,
        logit_ai: torch.Tensor,
        y_ai: torch.Tensor,
        hu_nonq3_mask: torch.Tensor,
        ai_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute shift-invariant TopPush pAUC loss strictly on `(ai_pos, hu_nonq3_neg)`."""
        z = logit_ai.float().reshape(-1)
        y = y_ai.float().reshape(-1)
        neg_m = hu_nonq3_mask.bool().reshape(-1) & (y < 0.5)
        pos_m = y > 0.5
        if ai_valid_mask is not None:
            vm = ai_valid_mask.bool().reshape(-1)
            neg_m = neg_m & vm
            pos_m = pos_m & vm

        neg_z = z[neg_m]
        if self.read_before_push:
            ready = self.filled >= self.min_fill
            if ready:
                active = self.bank[: self.filled]
                k = max(1, int(round(self.filled * self.top_q)))
                tau = torch.topk(active, k=k, largest=True, sorted=False).values.mean().detach()
            else:
                tau = z.new_tensor(0.0)
            self._push_negatives(neg_z)
            if not ready:
                return z.new_tensor(0.0)
        else:
            self._push_negatives(neg_z)
            if self.filled < self.min_fill:
                return z.new_tensor(0.0)
            active = self.bank[: self.filled]
            k = max(1, int(round(self.filled * self.top_q)))
            tau = torch.topk(active, k=k, largest=True, sorted=False).values.mean().detach()

        if self.tau_clamp is not None:
            tau = tau.clamp(self.tau_clamp[0], self.tau_clamp[1])

        loss = z.new_tensor(0.0)
        pos_z = z[pos_m]
        if self.hard_neg_topk_frac > 0.0:
            # Red-Team V7: 1:1 balanced push between positives and top-k hard negatives (prevents 20-40x upward drift!)
            if pos_z.numel() > 0:
                pos_pen = F.softplus(self.gamma * (tau + self.margin - pos_z)) / self.gamma
                loss = loss + 0.5 * pos_pen.mean()
            if neg_z.numel() > 0 and self.neg_ratio > 0.0:
                nk = min(int(neg_z.numel()), max(2, int(math.ceil(int(neg_z.numel()) * self.hard_neg_topk_frac))))
                hard_neg = torch.topk(neg_z, k=nk, largest=True, sorted=False).values
                neg_pen = F.softplus(self.gamma * (hard_neg - (tau - self.neg_margin))) / self.gamma
                loss = loss + 0.5 * neg_pen.mean()
            return loss

        if pos_z.numel() > 0:
            pos_pen = F.softplus(self.gamma * (tau + self.margin - pos_z)) / self.gamma
            loss = loss + pos_pen.mean()
        if neg_z.numel() > 0 and self.neg_ratio > 0.0:
            neg_pen = F.softplus(self.gamma * (neg_z - (tau - self.neg_margin))) / self.gamma
            loss = loss + self.neg_ratio * neg_pen.mean()
        return loss

    def state_dict(self) -> Dict[str, Any]:
        return {
            "bank": self.bank.detach().cpu(),
            "cursor": int(self.cursor),
            "filled": int(self.filled),
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        if not sd:
            return
        b_in = sd["bank"].to(self.bank.device, dtype=self.bank.dtype)
        n_cp = min(int(b_in.numel()), int(self.bank.numel()))
        self.bank[:n_cp].copy_(b_in[:n_cp])
        self.cursor = int(sd.get("cursor", 0)) % max(1, self.bank_cap)
        self.filled = min(self.bank_cap, int(sd.get("filled", 0)))


class VramMultiEmaSoupV320:
    """Zero-I/O GPU Multi-EMA Shadow Pool + Same-Basin VRAM Snapshots + `cal_fit`-Only GPU-Soup."""

    def __init__(
        self,
        model: nn.Module,
        decays: Sequence[float] = (0.985, 0.994, 0.998),
        max_snapshots: int = 8,
        exclude_prefixes: Sequence[str] = (),
    ):
        self.decays = [float(d) for d in decays if 0.0 < float(d) < 1.0]
        self.max_snapshots = int(max(1, max_snapshots))
        excl = tuple(str(p) for p in exclude_prefixes if str(p))
        self._param_names: List[str] = [
            k for k, p in model.named_parameters()
            if p.requires_grad and (not excl or not k.startswith(excl))
        ]
        self.tracks: List[Dict[str, torch.Tensor]] = []
        with torch.no_grad():
            sd = {k: p.detach().clone() for k, p in model.named_parameters() if k in self._param_names}
            for _ in self.decays:
                self.tracks.append({k: v.clone() for k, v in sd.items()})
        self.snapshots: List[Tuple[str, Dict[str, torch.Tensor]]] = []

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if not self.tracks:
            return
        pmap = dict(model.named_parameters())
        for decay, trk in zip(self.decays, self.tracks):
            one_m = 1.0 - decay
            for k, buf in trk.items():
                p = pmap.get(k)
                if p is not None:
                    buf.mul_(decay).add_(p.detach(), alpha=one_m)

    @torch.no_grad()
    def capture_snapshot(self, model: nn.Module, tag: str, track_idx: Optional[int] = None) -> None:
        if track_idx is not None and 0 <= track_idx < len(self.tracks):
            snap = {k: v.detach().clone() for k, v in self.tracks[track_idx].items()}
        else:
            pmap = dict(model.named_parameters())
            snap = {k: pmap[k].detach().clone() for k in self._param_names if k in pmap}
        self.snapshots.append((str(tag), snap))
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

    @torch.no_grad()
    def _load_weights(self, model: nn.Module, weights: Dict[str, torch.Tensor]) -> None:
        pmap = dict(model.named_parameters())
        for k, v in weights.items():
            p = pmap.get(k)
            if p is not None:
                p.copy_(v)
        invalidate_scoped_eval_cache(model)

    @torch.no_grad()
    def _blend_into_model(self, model: nn.Module, weighted_dicts: Sequence[Tuple[Dict[str, torch.Tensor], float]]) -> None:
        tot = sum(w for _, w in weighted_dicts)
        if tot <= 0.0:
            return
        pmap = dict(model.named_parameters())
        for k in self._param_names:
            p = pmap.get(k)
            if p is None:
                continue
            acc = None
            for d, w in weighted_dicts:
                v = d[k]
                alpha = float(w / tot)
                acc = v * alpha if acc is None else acc.add(v, alpha=alpha)
            if acc is not None:
                p.copy_(acc)
        invalidate_scoped_eval_cache(model)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decays": list(self.decays),
            "tracks": [{k: v.detach().cpu() for k, v in trk.items()} for trk in self.tracks],
            "snapshots": [(tag, {k: v.detach().cpu() for k, v in sd.items()}) for tag, sd in self.snapshots],
        }

    def load_state_dict(self, sd: Dict[str, Any], device: Optional[torch.device] = None) -> None:
        if not sd:
            return
        dev = device
        if dev is None and self.tracks and self.tracks[0]:
            dev = next(iter(self.tracks[0].values())).device
        in_tracks = sd.get("tracks") or []
        for i in range(min(len(self.tracks), len(in_tracks))):
            for k, buf in self.tracks[i].items():
                if k in in_tracks[i]:
                    buf.copy_(in_tracks[i][k].to(buf.device, dtype=buf.dtype))
        self.snapshots = []
        for tag, snap_d in (sd.get("snapshots") or []):
            s_new = {}
            for k, v in snap_d.items():
                if k in self._param_names:
                    s_new[k] = v.to(dev) if dev is not None else v.clone()
            if s_new:
                self.snapshots.append((str(tag), s_new))

    def select_best_on_cal_fit(
        self,
        model: nn.Module,
        eval_cal_fit_fn: Callable[[nn.Module], Tuple[float, Dict[str, Any]]],
        base_tag: str = "live",
        prefer_ema_tol: float = 0.0,
    ) -> Dict[str, Any]:
        """Evaluate live model + Multi-EMA tracks + VRAM snapshots + greedy GPU-Soup strictly on `cal_fit`."""
        with torch.no_grad():
            pmap = dict(model.named_parameters())
            live_w = {k: pmap[k].detach().clone() for k in self._param_names if k in pmap}

        candidates: List[Tuple[str, Dict[str, torch.Tensor]]] = [(base_tag, live_w)]
        for d, trk in zip(self.decays, self.tracks):
            candidates.append((f"ema_{d:.4f}", trk))
        candidates.extend(self.snapshots)

        scored: List[Tuple[float, str, Dict[str, torch.Tensor], Dict[str, Any]]] = []
        for idx_c, (tag, wdict) in enumerate(candidates, 1):
            self._load_weights(model, wdict)
            sc, met = eval_cal_fit_fn(model)
            scored.append((float(sc), tag, wdict, met))
            print(f"    [soup-cand {idx_c}/{len(candidates)}] {tag}: sel={float(sc):.5f}", flush=True)
        scored.sort(key=lambda x: x[0], reverse=True)

        best_sc, best_tag, best_w, best_met = scored[0]
        # Track best smooth (EMA / Soup) candidate for P0-6 winner's-curse suppression
        best_smooth_sc = -1e9
        best_smooth_tag = ""
        best_smooth_w: Optional[Dict[str, torch.Tensor]] = None
        best_smooth_soup: Optional[List[Tuple[Dict[str, torch.Tensor], float]]] = None
        best_smooth_met: Dict[str, Any] = {}
        for sc_i, tag_i, w_i, met_i in scored:
            if tag_i.startswith("ema_") and sc_i > best_smooth_sc:
                best_smooth_sc, best_smooth_tag, best_smooth_w, best_smooth_met = sc_i, tag_i, w_i, met_i

        # Try convex 2-way & 3-way GPU-Soup across top distinct same-basin candidates
        soup_trials: List[Tuple[str, List[Tuple[Dict[str, torch.Tensor], float]]]] = []
        if len(scored) >= 2:
            soup_trials.append((f"soup2_50_50({scored[0][1]}+{scored[1][1]})", [(scored[0][2], 0.5), (scored[1][2], 0.5)]))
            soup_trials.append((f"soup2_70_30({scored[0][1]}+{scored[1][1]})", [(scored[0][2], 0.7), (scored[1][2], 0.3)]))
        if len(scored) >= 3:
            soup_trials.append(
                (
                    f"soup3_eq({scored[0][1]}+{scored[1][1]}+{scored[2][1]})",
                    [(scored[0][2], 1.0), (scored[1][2], 1.0), (scored[2][2], 1.0)],
                )
            )
        chosen_soup = None
        for idx_s, (stag, wlist) in enumerate(soup_trials, 1):
            self._blend_into_model(model, wlist)
            sc, met = eval_cal_fit_fn(model)
            print(f"    [soup-blend {idx_s}/{len(soup_trials)}] {stag}: sel={float(sc):.5f}", flush=True)
            if float(sc) > best_smooth_sc:
                best_smooth_sc, best_smooth_tag, best_smooth_w, best_smooth_soup, best_smooth_met = (
                    float(sc), stag, None, wlist, met
                )
            if float(sc) > best_sc + 1e-6:
                best_sc = float(sc)
                best_tag = stag
                best_met = met
                chosen_soup = wlist

        # P0-6: Prefer smooth EMA/Soup when within `prefer_ema_tol` (0.001) of a single noisy step!
        if (
            prefer_ema_tol > 0.0
            and chosen_soup is None
            and (not best_tag.startswith(("ema_", "soup")))
            and (best_smooth_tag != "")
            and (best_smooth_sc >= best_sc - float(prefer_ema_tol))
        ):
            print(
                f"    [soup-ema-prefer] preferring smooth `{best_smooth_tag}` ({best_smooth_sc:.5f}) "
                f"over single-step `{best_tag}` ({best_sc:.5f}, delta={best_sc - best_smooth_sc:.5f} <= {prefer_ema_tol})",
                flush=True,
            )
            best_sc, best_tag, best_met = best_smooth_sc, best_smooth_tag, best_smooth_met
            if best_smooth_soup is not None:
                chosen_soup = best_smooth_soup
            elif best_smooth_w is not None:
                best_w = best_smooth_w

        if chosen_soup is not None:
            self._blend_into_model(model, chosen_soup)
        else:
            self._load_weights(model, best_w)

        return {
            "winner": best_tag,
            "best_score": best_sc,
            "best_metrics": best_met,
            "candidates": [(t, round(s, 6)) for s, t, _, _ in scored],
        }


class QatTailSamHelper:
    """Lightweight in-place SAM perturbation for the final tail of Stage 3a QAT."""

    def __init__(self, rho: float = 0.03):
        self.rho = float(rho)
        self._deltas: List[Tuple[nn.Parameter, torch.Tensor]] = []
        self.is_perturbed: bool = False

    @torch.no_grad()
    def perturb(self, params: Sequence[nn.Parameter]) -> float:
        self._deltas.clear()
        self.is_perturbed = False
        if self.rho <= 0.0:
            return 0.0
        sq_sum = None
        active_p: List[nn.Parameter] = []
        for p in params:
            if p.requires_grad and p.grad is not None:
                g2 = p.grad.detach().float().pow(2).sum()
                sq_sum = g2 if sq_sum is None else sq_sum + g2
                active_p.append(p)
        if sq_sum is None:
            return 0.0
        gnorm = float(torch.sqrt(sq_sum).item())
        if not (math.isfinite(gnorm) and gnorm > 1e-12 and gnorm < 1e9):
            return gnorm
        scale = self.rho / (gnorm + 1e-12)
        for p in active_p:
            e_w = (p.grad.detach().float() * scale).to(dtype=p.dtype)
            p.add_(e_w)
            self._deltas.append((p, e_w))
        self.is_perturbed = bool(self._deltas)
        return gnorm

    @torch.no_grad()
    def restore(self) -> None:
        for p, e_w in self._deltas:
            p.sub_(e_w)
        self._deltas.clear()
        self.is_perturbed = False


def _run_self_check() -> None:
    """Wave-8 regression self-check (g): presets, precision bans, cache invalidation & CPU safety."""
    # P0-2: '2L-384' / 'fusion-2l-384' normalization + unknown preset ValueError
    c2a = build_v500_preln_config("2L-384")
    c2b = build_v500_preln_config("fusion-2l-384")
    assert c2a == c2b and c2a["n_layers"] == 2 and c2a["ffn_dim"] == 768 and c2a["causal_dwconv_k"] == 4
    c12 = build_v500_preln_config("mmBERT-12L")
    assert c12["n_layers"] == 12 and c12["n_heads"] == 6 and c12["n_kv_heads"] == 6 and c12["ffn_dim"] == 1152
    assert c12["swa_window_radius"] == (-1, 64, -1, 64, -1, 64, -1, -1, -1, -1, -1, -1)
    try:
        build_v500_preln_config("unknown_arch_xyz")
        raise AssertionError("Unknown preset must raise ValueError!")
    except ValueError:
        pass

    # P1-3: mismatched per-layer lengths raise ValueError instead of silently resetting
    for bad_kw in (
        {"rope_theta_per_layer": (160_000.0,) * 3},
        {"swa_window_radius": (-1,) * 5},
    ):
        try:
            build_v500_preln_config("mmbert_12l", **bad_kw)
            raise AssertionError(f"Mismatched {bad_kw} must raise ValueError!")
        except ValueError:
            pass

    # P1-2 + Wave-2 FP8 policy: consumer `sm_89` / `sm_80` / CPU rejected on PreLnVarlenBridge;
    # only `f32acc` (`sm_90`/`sm_100`/`sm_120` or explicit `allow_sm89_fp8_test=True`) allowed when clean.
    import unittest.mock as _mock

    for _name, _maj, _minr, _expect_ok in (
        ("NVIDIA A100-SXM4-80GB", 8, 0, False),
        ("NVIDIA GeForce RTX 4060 Ti", 8, 9, False),
        ("NVIDIA RTX PRO 6000 Blackwell", 12, 0, True),
    ):
        _fake_props = type("_P", (), {"name": _name, "major": _maj, "minor": _minr})()
        with _mock.patch.object(torch.cuda, "is_available", return_value=True), _mock.patch.object(
            torch.cuda, "get_device_properties", return_value=_fake_props
        ), _mock.patch.object(torch.cuda, "current_device", return_value=0):
            try:
                got = resolve_tensorleap_precision("fp8", for_preln=True)
                assert _expect_ok and got == "fp8", f"Expected fp8 reject on {_name}!"
            except ValueError:
                assert not _expect_ok, f"Expected fp8 allow on {_name}!"
    _fake_4060 = type("_P", (), {"name": "NVIDIA GeForce RTX 4060 Ti", "major": 8, "minor": 9})()
    with _mock.patch.object(torch.cuda, "is_available", return_value=True), _mock.patch.object(
        torch.cuda, "get_device_properties", return_value=_fake_4060
    ), _mock.patch.object(torch.cuda, "current_device", return_value=0):
        assert resolve_tensorleap_precision("fp8", for_preln=True, allow_sm89_fp8_test=True) == "fp8"
        try:
            resolve_tensorleap_precision("fp8", for_preln=True, allow_sm89_fp8_test=True, any_qat=True)
            raise AssertionError("FP8 + QAT must raise ValueError!")
        except ValueError:
            pass
    assert resolve_tensorleap_precision("auto", for_preln=True) == "bf16"

    # P0-1: frozen-base skip set & active-config grad gating
    assert all(s in _PRELN_BASE_FROZEN_SKIP_SLOTS for s in (0, 1, 2, 3, 4, 5, 6, 7, 18, 21, 22, 23, 24, 25, 26))
    mm_flags = {
        "l0_attn_norm_identity": True,
        "norm_kind": "nobias_layernorm",
        "qk_norm": False,
        "sub_ln": True,
        "headwise_gate": True,
        "value_residual_anchors": c12["value_residual_anchors"],
        "causal_dwconv_k": 0,
    }
    assert not _is_slot_active_for_cfg(0, 8, mm_flags)  # L0 ln1_w inactive
    assert not _is_slot_active_for_cfg(0, 20, mm_flags)  # anchor layer vres_logit inactive
    assert _is_slot_active_for_cfg(1, 20, mm_flags)  # consumer layer vres_logit active
    assert not _is_slot_active_for_cfg(0, 9, mm_flags)  # NoBiasLN bias inactive
    assert not _is_slot_active_for_cfg(0, 21, mm_flags)  # conv_k=0 inactive

    # P0-3 + P2-3: _SCOPED_EVAL_WEIGHT_CACHE invalidates on in-place copy_() & prepare_model_for_cpu_onnx_export
    class _Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._tensorleap_mode = "bf16"
            self.blocks = nn.ModuleList([nn.Linear(4, 4)])

    m = _Mini()
    with tensorleap_frozen_eval_weights(m):
        sig_a = _param_cache_signature([m.blocks[0].weight])
        with torch.no_grad():
            m.blocks[0].weight.copy_(m.blocks[0].weight + 1.0)
        sig_b = _param_cache_signature([m.blocks[0].weight])
        assert sig_a != sig_b, "In-place copy_() did not bump cache signature!"
        soup_dummy = VramMultiEmaSoupV320(m, decays=(0.99,))
        _SCOPED_EVAL_WEIGHT_CACHE[id(m.blocks)][(0, "bf16", sig_b)] = (torch.zeros(4), [])
        soup_dummy._load_weights(m, {k: v.clone() for k, v in m.named_parameters()})
        assert id(m.blocks) not in _SCOPED_EVAL_WEIGHT_CACHE, "_load_weights failed to invalidate cache!"

    _SCOPED_EVAL_WEIGHT_CACHE[id(m.blocks)] = {}
    mc = prepare_model_for_cpu_onnx_export(m)
    assert id(m.blocks) not in _SCOPED_EVAL_WEIGHT_CACHE
    assert m._tensorleap_mode == "bf16" and mc._tensorleap_mode == "off"

    # W2-12: version-keyed LoRA `W_eff` refresh + v5.0.0 no-decay/engram-row0 + optim_params validation
    class _LoRAMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_base_deq_f32 = nn.Parameter(torch.eye(4, dtype=torch.float32), requires_grad=False)
            self.w_eff = torch.zeros((4, 4), dtype=torch.float32)
            self.lora_a = nn.Parameter(torch.ones((2, 4), dtype=torch.float32) * 0.25)
            self.lora_b = nn.Parameter(torch.ones((4, 2), dtype=torch.float32) * 0.5)
            self.lora_scale = 1.0
            self.base_frozen = True

    class _LoRABlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _LoRAMod()

    blks_l = nn.ModuleList([_LoRABlk()])
    with torch.no_grad():
        assert fuse_preln_lora_weff(blks_l, work_dtype="fp32") == 1
        assert fuse_preln_lora_weff(blks_l, work_dtype="fp32") == 0, "Version-keyed cache failed to skip redundant refresh!"
        blks_l[0].q_proj.lora_a.add_(0.125)
        assert fuse_preln_lora_weff(blks_l, work_dtype="fp32") == 1, "Version bump did not trigger W_eff refresh!"
    invalidate_scoped_eval_cache(blks_l)
    assert classify_v500_no_decay_and_engram_row0("blocks.0.g1_gate.weight", (6, 384))[0] == QAT_FLAG_NO_DECAY
    assert classify_v500_no_decay_and_engram_row0("blocks.0.vres_logit", (6,))[0] == QAT_FLAG_NO_DECAY
    assert classify_v500_no_decay_and_engram_row0("engram.gate.weight", (1, 384))[0] == QAT_FLAG_NO_DECAY
    assert classify_v500_no_decay_and_engram_row0("blocks.0.ln1.weight", (384,))[0] == QAT_FLAG_NO_DECAY
    assert classify_v500_no_decay_and_engram_row0("blocks.0.q_proj.bias", (384,))[0] == QAT_FLAG_NO_DECAY
    assert classify_v500_no_decay_and_engram_row0("blocks.0.q_proj.weight", (384, 384))[0] == 0
    _ef, _er0 = classify_v500_no_decay_and_engram_row0("engram.emb_0.weight", (16382, 32))
    assert _ef == QAT_FLAG_NO_DECAY and _er0 is True
    _sp = build_v500_qat_row_spans(
        [("blocks.0.q_proj.weight", (8, 32), 0, 5), ("engram.emb_0.weight", (10, 32), 256, 5)],
        forbid_sub8=True,
    )
    assert _sp[1][0] == 256 + 32 and _sp[1][1] == 9 * 32 and (_sp[1][6] & QAT_FLAG_NO_DECAY) == QAT_FLAG_NO_DECAY
    # mode=1 (W8_gs64, 8-bit) MUST pass under forbid_sub8=True; sub-8 (2/3/4) & unknown (-1/6) MUST raise!
    _sp_w8gs = build_v500_qat_row_spans(
        [("blocks.0.q_proj.weight", (8, 64), 0, 1), ("blocks.0.empty.weight", (4, 0), 512, 5)],
        forbid_sub8=True,
    )
    assert len(_sp_w8gs) == 1 and _sp_w8gs[0] == (0, 512, 64, 0, 8, 1, 0)
    for _bad_mode in (-1, 2, 3, 4, 6):
        try:
            build_v500_qat_row_spans([("blocks.0.q_proj.weight", (4, 32), 0, _bad_mode)], forbid_sub8=True)
            raise AssertionError(f"forbid_sub8/mode check must reject mode={_bad_mode}!")
        except ValueError:
            pass
    _valid_op = {k: 1.0 for k in _REQUIRED_OPTIM_PARAM_KEYS}
    validate_optim_params_dict(_valid_op)
    for _bad_op_kw in ({"inv_bias_corr1": 0.0}, {"eps": 0.0}):
        try:
            validate_optim_params_dict(dict(_valid_op, **_bad_op_kw))
            raise AssertionError(f"{_bad_op_kw} must raise ValueError!")
        except ValueError:
            pass

    # W3: 20+ GPU auto_configure_backbone_for_gpu matrix + T4/V100 fallback + GA102/5090 + env overrides
    assert is_tensorleap_supported_sm(8, 6) is True
    assert is_tensorleap_supported_sm(8, 7) is True
    assert is_tensorleap_supported_sm(13, 0) is True
    assert is_tensorleap_fp8_supported_sm(8, 6) is False
    assert _gpu_is_pro("NVIDIA GeForce RTX 4090", 8) is False
    assert _gpu_is_pro("NVIDIA GeForce RTX 5090", 12) is False
    assert _gpu_is_pro("NVIDIA A40", 8) is True
    assert _gpu_is_pro("NVIDIA L4", 8) is True
    assert _gpu_is_pro("NVIDIA H20", 9) is True

    _GiB = 1024 ** 3
    _gpu_cases = [
        ("NVIDIA V100-SXM2-32GB", 7, 0, 80, 32 * _GiB, 30 * _GiB, "pytorch_sdpa", "fp16", True, False),
        ("Tesla T4", 7, 5, 40, 16 * _GiB, 15 * _GiB, "pytorch_sdpa", "fp16", True, False),
        ("NVIDIA GeForce RTX 3090", 8, 6, 82, 24 * _GiB, 23 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA A10", 8, 6, 72, 24 * _GiB, 23 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA A40", 8, 6, 84, 48 * _GiB, 46 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA RTX A6000", 8, 6, 84, 48 * _GiB, 46 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA A100-SXM4-40GB", 8, 0, 108, 40 * _GiB, 38 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA A100-SXM4-80GB", 8, 0, 108, 80 * _GiB, 78 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA GeForce RTX 4060 Ti", 8, 9, 34, 8 * _GiB, 7 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA GeForce RTX 4060 Ti", 8, 9, 34, 16 * _GiB, 15 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA GeForce RTX 4080", 8, 9, 76, 16 * _GiB, 15 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA GeForce RTX 4090", 8, 9, 128, 24 * _GiB, 23 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA L4", 8, 9, 58, 24 * _GiB, 23 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA L40S", 8, 9, 142, 48 * _GiB, 46 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA RTX 5880 Ada Generation", 8, 9, 110, 48 * _GiB, 46 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA RTX 2000 Ada Generation", 8, 9, 22, 16 * _GiB, 15 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA H20", 9, 0, 78, 96 * _GiB, 92 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA H100 80GB HBM3", 9, 0, 132, 80 * _GiB, 76 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA H200", 9, 0, 132, 141 * _GiB, 138 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA B200", 10, 0, 148, 180 * _GiB, 175 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA GeForce RTX 5080", 12, 0, 84, 16 * _GiB, 15 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA GeForce RTX 5090", 12, 0, 170, 32 * _GiB, 30 * _GiB, "tensorleap_preln", "bf16", False, False),
        ("NVIDIA RTX PRO 6000 Blackwell", 12, 0, 188, 96 * _GiB, 94 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA Future NextGen", 13, 0, 200, 128 * _GiB, 124 * _GiB, "tensorleap_preln", "bf16", False, True),
        ("NVIDIA Future GeForce RTX 6090", 13, 0, 200, 48 * _GiB, 46 * _GiB, "tensorleap_preln", "bf16", False, False),
    ]
    for _nm, _mj, _mn, _sm, _tb, _fb, _ebk, _epr, _esc, _ef8 in _gpu_cases:
        _ov = {"name": _nm, "sm_major": _mj, "sm_minor": _mn, "sm_count": _sm, "total_vram_bytes": _tb, "free_vram_bytes": _fb}
        _cfg = auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_ov, env={})
        assert _cfg["backend"] == _ebk, f"{_nm} backend={_cfg['backend']} != {_ebk}"
        assert _cfg["precision"] == _epr, f"{_nm} prec={_cfg['precision']} != {_epr}"
        assert _cfg["requires_grad_scaler"] is _esc, f"{_nm} scaler={_cfg['requires_grad_scaler']} != {_esc}"
        assert _cfg["prefer_cublaslt_fp8"] is _ef8, f"{_nm} pref_fp8={_cfg['prefer_cublaslt_fp8']} != {_ef8}"
        assert _cfg["effective_batch_size"] == 512, f"{_nm} eff_bs={_cfg['effective_batch_size']}"
        assert _cfg["ddp"] is False and _cfg["tp"] == 1 and _cfg["forbid_sub8"] is True
        if _mj == 8 and _mn in (6, 7):
            assert _cfg["full_rate_f32_acc"] is False and _cfg["fa_mode"] == "fp16_acc"
        if _mj == 12:
            assert _cfg["disable_inplace_bias_splitk"] is True and _cfg["prefer_cuda12"] is True
        if _mj >= 13:
            assert _cfg["disable_inplace_bias_splitk"] is False and _cfg["prefer_cuda12"] is False and _cfg["allow_bf16_reduced_precision_reduction"] is True
        if _tb == 8 * _GiB:
            assert _cfg["recompute_ffn_up"] is True
    # Gate-B2: T4/V100/sm_60 env=auto/off precision safety, tight-VRAM FP8 demotion, and explicit fp8+recomp conflict reject
    _t4_ov = {"name": "Tesla T4", "sm_major": 7, "sm_minor": 5, "sm_count": 40, "total_vram_bytes": 16 * _GiB, "free_vram_bytes": 15 * _GiB}
    assert auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_t4_ov, env={"TENSORLEAP_MODE": "auto"})["precision"] == "fp16"
    assert auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_t4_ov, env={"TENSORLEAP_MODE": "off"})["precision"] == "fp16"
    _p100_ov = {"name": "Tesla P100-PCIE-16GB", "sm_major": 6, "sm_minor": 0, "sm_count": 56, "total_vram_bytes": 16 * _GiB, "free_vram_bytes": 15 * _GiB}
    assert auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_p100_ov, env={"TENSORLEAP_MODE": "auto"})["precision"] == "fp32"
    assert auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_p100_ov, env={"TENSORLEAP_MODE": "off"})["precision"] == "fp32"
    _l4_tight = {"name": "NVIDIA L4", "sm_major": 8, "sm_minor": 9, "sm_count": 58, "total_vram_bytes": 24 * _GiB, "free_vram_bytes": 8 * _GiB}
    _l4_cfg = auto_configure_backbone_for_gpu(stage="stage0", allow_fp8_plateau=True, hw_profile_override=_l4_tight, env={})
    assert not (_l4_cfg["precision"] == "fp8" and _l4_cfg["recompute_ffn_up"])
    assert _l4_cfg["precision"] == "bf16" and _l4_cfg["recompute_ffn_up"] is True
    # Multi-tenant low-free-VRAM H100 disables audio ring & enables recompute
    _h100_low = auto_configure_backbone_for_gpu(
        stage="stage0",
        hw_profile_override={"name": "NVIDIA H100 80GB HBM3", "sm_major": 9, "sm_minor": 0, "sm_count": 132, "total_vram_bytes": 80 * _GiB, "free_vram_bytes": 9 * _GiB},
        env={},
    )
    assert _h100_low["full_vram_ring_audio_i16"] is False and _h100_low["recompute_ffn_up"] is True
    # Valid env override honored; unsafe FP8 override rejected cleanly!
    _ov_pro = {"name": "NVIDIA RTX PRO 6000 Blackwell", "sm_major": 12, "sm_minor": 0, "sm_count": 188, "total_vram_bytes": 96 * _GiB, "free_vram_bytes": 94 * _GiB}
    _c_env = auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_ov_pro, env={"MEGUVIZ_STAGE0_BS": "128", "TENSORLEAP_RECOMPUTE_FFN_UP": "1"})
    assert _c_env["micro_bs"] == 128 and _c_env["grad_accum"] == 4 and _c_env["recompute_ffn_up"] is True and "micro_bs" in _c_env["overridden_keys"]
    try:
        auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_ov_pro, env={"TENSORLEAP_MODE": "fp8", "TENSORLEAP_RECOMPUTE_FFN_UP": "1"})
        raise AssertionError("Conflicting fp8 + recompute_ffn_up=1 env overrides must fail!")
    except ValueError:
        pass
    _c_auto_fp8_recomp = auto_configure_backbone_for_gpu(stage="stage0", allow_fp8_plateau=True, hw_profile_override=_ov_pro, env={"TENSORLEAP_RECOMPUTE_FFN_UP": "1"})
    assert _c_auto_fp8_recomp["precision"] == "bf16" and _c_auto_fp8_recomp["recompute_ffn_up"] is True
    for _bad_ov in (
        {"name": "NVIDIA A100-SXM4-80GB", "sm_major": 8, "sm_minor": 0, "sm_count": 108, "total_vram_bytes": 80 * _GiB, "free_vram_bytes": 78 * _GiB},
        {"name": "NVIDIA GeForce RTX 5090", "sm_major": 12, "sm_minor": 0, "sm_count": 170, "total_vram_bytes": 32 * _GiB, "free_vram_bytes": 30 * _GiB},
        {"name": "Tesla T4", "sm_major": 7, "sm_minor": 5, "sm_count": 40, "total_vram_bytes": 16 * _GiB, "free_vram_bytes": 15 * _GiB},
    ):
        try:
            auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=_bad_ov, env={"TENSORLEAP_MODE": "fp8"})
            raise AssertionError(f"Unsafe FP8 env override must fail on {_bad_ov['name']}!")
        except ValueError:
            pass
    # CPU-only path never throws
    assert auto_configure_backbone_for_gpu(torch.device("cpu"), env={})["backend"] == "pytorch_cpu"

    # P2-1: cpu device does not trip CUDA path
    assert recommend_v500_hw_profile(torch.device("cpu"))["tier"] == "cpu"
    assert configure_blackwell_sm120_safety(torch.device("cpu"))["is_sm120"] is False
    assert is_tensorleap_available(torch.device("cpu"))[0] is False
    print("[BACKBONE SELF-CHECK (g) PASS] P0-1..P0-3 | P1-2..P1-3 | P2-1/P2-3 | W2-12 | W3 22-GPU AutoConfig")


if __name__ == "__main__":
    _run_self_check()
