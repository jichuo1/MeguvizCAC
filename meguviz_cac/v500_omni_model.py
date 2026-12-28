# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 ("OmniPrism-V5") 6-Block Multimodal Model & Opset-17 Exporter.

Implements the complete Gate-A frozen `Opt 2` (`57.482M`, `n_blocks=6`, `ZERO U4`)
architecture and pure-FP32 Opset-17 / `MGVZ12-A v2.1` export pipeline:

- `b0_r0`: `R0FastRouterV500` + `Engram4H16382V500` (`4 x [16382, 32] w8_cout`,
  `eg_m=16381` prime, frozen `row 0 === +0.0f`, bias-free `RMSNorm` + zero-init
  `proj(bias=False)` + `gate(bias=0.0)`).
- `b1_text`: `PreLnMmBertBackboneV500` (12L `6:6 MHA`, `ffn=1152`, `L0.ln1=Identity`,
  `attn_sub_ln[dim]`, `ffn_sub_ln[ffn_dim]`, `headwise_gate(+2.2)`, `Seam-ResFormer`,
  `GeGluClamped(3.9, [h_act, h_lin])`, native TensorLeap Wave-3 dispatch w/ exact
  PyTorch/table-RoPE ONNX fallback) + `word_emb_a` + ZCA buffers + isolated dual
  3-class heads (`F6_u32_xor === 0`).
- `b2_aud`: `ZipS16DualAudioV500` (causal 100Hz->12.5Hz->6.25Hz, `W=16, P=2` chunked
  causal attention w/ `headwise_gate` & `vres_logit`, `<320 KiB` streaming KV ring,
  `5,377`-logit student Soft-CTC head + 3-way VAD + causal `Pre-L6_Aud`).
- `b3_omni_tmp`: `OmniFusion2L384V500` (`2L-384, 6:6 MHA, ffn=768`, 2D FP32 causal
  `conv_pre_attn`/`conv_pre_ffn [dim, 4]`, `50Hz TMRoPE` multiplicative NoPE mask,
  `k_null` additive anchor, `M=4` CoT `X -/-> R`, Live `(0,0)` `causal_end`,
  `14-d CBM` with `R00..R05` pre-fusion `u32_xor === 0`, and `SurvNAM` boundary head).
- `b4_vis`: `FastViTHDDeepS3V6` (`4.988M`, folded `QConv2d(64,192,2,2)` `w8_cout`,
  6x `QARepVgg` `DW 5x5 FP16` single post-add BN + 6-state reload + FP32
  `reparameterize_inplace()`, `DW+PW s3->s4`, 4D `5:1` GQA, 5-op strict-4D
  `pixel_shuffle_4d_2x`, `Conv1x1(272->384) w8_cout`, `0 B` `spatial_prior_bias`,
  `S-SVVP K=8 H=3` L2-norm `tau=0.20`, intra-frame `Pre-L6_Vis`).
- `b5_sys2`: `System2VerifierV500` (`1.05M` FP16 VOD-only ROI cross-attention).
- `OmniMetaV500Head`: 3 isolated dual-tail `M=3` Shifted-ReLU PWL-GAM heads
  (`dz_fused/dz >= 1.0`, `Q11` identity fallback, `meta_v500_triad.bin` w/ CRC32C).
- `export_v500_bootable_bundle` & `rehydrate_v500_onnx` (`18`-file `DEFLATE-9` ZIP,
  `fp32 | dyn_int8_tier_a | fp16_mixed`, `lora_add_T` fixed-order FP32 fold).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import zipfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tensorleap_backbone as _tl
from .v500_omni_spec import (
    BMAP_ENTRY_STRUCT,
    BMAP_HEADER_STRUCT,
    BMAP_MAGIC,
    BOOTABLE_FILE_ALLOWLIST_V500,
    CBM_V5_14D,
    CODEC_ID_TO_NAME,
    CODEC_NAME_TO_ID,
    CTC_BLANK_IDX,
    CTC_SPECIAL_PREFIX_LEN,
    CTC_STUDENT_LOGITS,
    DEFAULT_LARDO_PLAN_V500,
    FORBIDDEN_ONNX_OPS_V500,
    FP16_LN_EPS_SUBLN,
    FP16_LN_EPS_TRUNK,
    FP16_MASK_NEG,
    FP16_MAX_NORMAL,
    FP16_MIN_NORMAL,
    MAX_ONNX_RANK_V500,
    MAX_PLUGIN_ZIP_BYTES,
    MAX_PLUGIN_ZIP_MIB,
    META_TRIAD_HEADER_STRUCT,
    META_TRIAD_MAGIC,
    META_TRIAD_SEC_STRUCT,
    MGVZ12A_ALIGN_BYTES,
    MGVZ12A_N_BLOCKS,
    MVZP_HEADER_STRUCT,
    MVZP_MAGIC,
    NON_MGVZ_OVERHEAD_MIB,
    OPT2_D9_MAX_MIB,
    OPT2_L32_MAX_MIB,
    ROPE_ORIGIN_TICK_V500,
    TMROPE_TICK_HZ,
    V500OmniConfig,
    V500_ABI_HEX,
    V500_ARCH_NAME,
    V500_VERSION_TAG,
    XFORM_ID,
    XFORM_LORA_ADD_T,
    XFORM_T,
    align_up,
    build_v500_opt2_lardo_plans,
    classify_v500_conv_codec,
    crc32c_bytes,
    estimate_v500_bootable_budget,
    infer_block_id,
    pack_mgvz12a_v21,
    unpack_mgvz12a_v21,
    validate_bootable_zip_allowlist,
    validate_no_u4_codec,
    validate_v500_onnx_graph,
)

# ---------------------------------------------------------------------------
# 1. FP16-Safe Pure-PyTorch Primitives & ZERO-U4 QAT / Decay Helpers
# ---------------------------------------------------------------------------

def _left_zero_pad_3d(x_3d: torch.Tensor, pad_l: int) -> torch.Tensor:
    """Left-pad [B, C, L] with exact zeros via Concat (0 Pad, 0 Cast(INT64), 0 Where)."""
    if pad_l <= 0:
        return x_3d
    z1 = x_3d[:, :, :1] * 0.0
    return torch.cat(([z1] * pad_l) + [x_3d], dim=-1)


def _canon_zero(x: torch.Tensor) -> torch.Tensor:
    """Turn IEEE-754 negative zero into positive zero without branch/select ops."""
    return x + 0.0


MMBERT_12L_SRC_INDICES: Tuple[int, ...] = (0, 2, 3, 4, 6, 7, 9, 12, 15, 18, 20, 21)


def _build_ctc_prefix_mask(cjk_end: int) -> torch.Tensor:
    """Additive mask suppressing special prefix slots [0..CTC_SPECIAL_PREFIX_LEN-1]."""
    pm = torch.zeros(int(cjk_end), dtype=torch.float32)
    if int(cjk_end) > CTC_SPECIAL_PREFIX_LEN:
        pm[:CTC_SPECIAL_PREFIX_LEN] = FP16_MASK_NEG
    return pm


def _whiten_tie_emb(
    tie_word_emb: torch.Tensor,
    cjk_end: int,
    zca_w: torch.Tensor,
    zca_mu: torch.Tensor,
    zca_inv_norm: torch.Tensor,
    zca_active: torch.Tensor,
) -> torch.Tensor:
    """Apply optional Shrinkage-ZCA whitening on tie_word_emb[:cjk_end] (identity when inactive)."""
    e_raw = tie_word_emb[:cjk_end].float()
    if float(zca_active.item()) > 0.5 and zca_w.shape[0] == e_raw.shape[1] and zca_inv_norm.shape[0] >= cjk_end:
        ew = torch.matmul(e_raw - zca_mu.float().unsqueeze(0), zca_w.float().transpose(0, 1))
        return ew * zca_inv_norm[:cjk_end].float().unsqueeze(-1)
    return F.normalize(e_raw, dim=-1, eps=1e-6)


def _fake_quant_w8(w: torch.Tensor, codec: str, gs: int = 64) -> torch.Tensor:
    """Straight-through fake-quant bit-aligned with `_quantize_tensor_v500` (ZERO U4)."""
    c = validate_no_u4_codec(codec)
    if c == "f32_exact":
        return w
    wf = w.float()
    if c in ("fp16", "fp16_bp2") or wf.ndim < 2:
        deq = _canon_zero(wf.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float()).to(w.dtype)
        return w + (deq - w).detach()
    if c in ("w8_cout", "w8_cout_sc_bp2"):
        flat = wf.reshape(wf.shape[0], -1)
        scale = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
        scale_f16 = scale.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
        q = torch.round(flat / scale_f16).clamp(-127.0, 127.0)
        deq = _canon_zero(q * scale_f16).reshape_as(wf).to(w.dtype)
        return w + (deq - w).detach()
    # Group-wise w8 / w8_sc_bp2: flat reshape(-1) padded to gs for ALL ndim >= 2 (incl. 3D/4D convs)
    n = int(wf.numel())
    pad = (-n) % int(gs)
    flat = wf.reshape(-1)
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.reshape(-1, int(gs))
    scale = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
    scale_f16 = scale.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
    q = torch.round(g / scale_f16).clamp(-127.0, 127.0)
    deq_flat = _canon_zero(q * scale_f16).reshape(-1)
    if pad:
        deq_flat = deq_flat[:n]
    deq = deq_flat.reshape_as(wf).to(w.dtype)
    return w + (deq - w).detach()


def _dequant_w8_no_grad(w: torch.Tensor, codec: str, gs: int = 64) -> torch.Tensor:
    """Deterministic FP32 quant-dequant bit-aligned with `_quantize_tensor_v500` (MGVZ12-A v2.1)."""
    c = validate_no_u4_codec(codec)
    wf = w.detach().float()
    if c == "f32_exact":
        return wf.clone()
    if c in ("fp16", "fp16_bp2") or wf.ndim < 2:
        return _canon_zero(wf.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float())
    if c in ("w8_cout", "w8_cout_sc_bp2"):
        flat = wf.reshape(wf.shape[0], -1)
        scale = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
        scale_f16 = scale.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
        q = torch.round(flat / scale_f16).clamp(-127.0, 127.0)
        return _canon_zero(q * scale_f16).reshape_as(wf)
    # Group-wise w8 / w8_sc_bp2: flat reshape(-1) padded to gs for ALL ndim >= 2 (incl. 3D/4D convs)
    n = int(wf.numel())
    pad = (-n) % int(gs)
    flat = wf.reshape(-1)
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.reshape(-1, int(gs))
    scale = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
    scale_f16 = scale.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
    q = torch.round(g / scale_f16).clamp(-127.0, 127.0)
    deq_flat = _canon_zero(q * scale_f16).reshape(-1)
    if pad:
        deq_flat = deq_flat[:n]
    return deq_flat.reshape_as(wf)


def _pf_ln_v500(x: torch.Tensor, eps: float = FP16_LN_EPS_TRUNK) -> torch.Tensor:
    """Parameter-free FP16-safe Center-First LayerNorm (0 params, 0 state_dict keys, Opset-17 Forb={})."""
    xf = x.float()
    xf = xf - xf.mean(dim=-1, keepdim=True)
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + float(eps))).to(x.dtype)


class NoBiasLayerNormV500(nn.Module):
    """Native Opset-17 3-input LayerNormalization with frozen zero bias (0 9-op decomp)."""

    def __init__(self, dim: int, eps: float = FP16_LN_EPS_TRUNK) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = max(float(eps), FP16_LN_EPS_TRUNK)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))
        # Named `_zero_bias` (not `bias`) so TensorLeap sees NoBias slots as None!
        self.register_buffer("_zero_bias", torch.zeros(self.dim, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        b = self._zero_bias if self._zero_bias.dtype == x.dtype else self._zero_bias.to(x.dtype)
        return F.layer_norm(x, (self.dim,), w, b, self.eps)


class RMSNormV500(nn.Module):
    """Bias-free RMSNorm with FP32 variance accumulation and normal-range epsilon."""

    def __init__(self, dim: int, eps: float = FP16_LN_EPS_TRUNK) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = max(float(eps), FP16_LN_EPS_TRUNK)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        ms = (xf * xf).mean(dim=-1, keepdim=True)
        yn = xf * torch.rsqrt(ms + self.eps)
        w = self.weight.float()
        return (yn * w).to(x.dtype)


class GeGluClampedV500(nn.Module):
    """ModernBERT [h_act, h_lin] GeGLU with inner-only [-3.9, 3.9] tanh-GeLU clamp."""

    def __init__(self, clamp_abs: float = 3.9) -> None:
        super().__init__()
        self.clamp_abs = float(clamp_abs)

    def forward(self, x_pair: torch.Tensor) -> torch.Tensor:
        h_act, h_lin = torch.chunk(x_pair, 2, dim=-1)
        xc = torch.clamp(h_act, -self.clamp_abs, self.clamp_abs)
        c0 = 0.7978845608028654  # sqrt(2/pi)
        inner = c0 * (xc + 0.044715 * xc * xc * xc)
        gelu = 0.5 * h_act * (1.0 + torch.tanh(inner))
        return gelu * h_lin


class QLoraLinearV500(nn.Module):
    """ZERO-U4 Linear exposing exact TensorLeap Wave-3 native LoRA bridge slots."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_mode: str = "w8",
        gs: int = 64,
        init_mode: str = "trunc_normal",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.gs = int(gs)
        qm = validate_no_u4_codec(quant_mode)
        if qm in ("w8", "w8_sc_bp2") and (self.in_features % self.gs != 0 or self.in_features * self.out_features < 4096):
            qm = "w8_cout" if (self.in_features * self.out_features >= 4096) else "fp16"
        self.quant_mode = qm
        self.qat_active = False
        self.base_frozen = False
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        if init_mode == "zero":
            nn.init.zeros_(self.weight)
        elif init_mode == "trunc_normal":
            nn.init.trunc_normal_(self.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
        else:
            nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(max(1, self.in_features)))
        # Optional TensorLeap native LoRA bridge slots (populated by attach_lora)
        self.lora_enabled: bool = False
        self.lora_a: Optional[nn.Parameter] = None
        self.lora_b: Optional[nn.Parameter] = None
        self.lora_scale: float = 1.0
        self.lora_rank: int = 0
        self.w_base_deq_f32: Optional[torch.Tensor] = None
        self.w_eff_f32: Optional[torch.Tensor] = None
        self.w_eff: Optional[torch.Tensor] = None

    def attach_lora(self, rank: int, alpha: float, freeze_base: bool = True) -> None:
        r = int(rank)
        if r <= 0:
            return
        dev = self.weight.device
        self.lora_rank = r
        self.lora_scale = float(alpha) / float(r)
        self.lora_a = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.base_frozen = bool(freeze_base)
        if self.base_frozen:
            self.weight.requires_grad_(False)
            if self.bias is not None:
                self.bias.requires_grad_(False)
        self.refresh_lora_buffers()

    def refresh_lora_buffers(self) -> None:
        if self.lora_a is None or self.lora_b is None:
            return
        with torch.no_grad():
            wb = _dequant_w8_no_grad(self.weight, self.quant_mode, self.gs)
            weff_f32 = wb + self.lora_scale * torch.matmul(self.lora_b.float(), self.lora_a.float())
            self.w_base_deq_f32 = wb
            self.w_eff_f32 = weff_f32
            self.w_eff = weff_f32.to(self.weight.dtype)

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.lora_a is not None and self.lora_b is not None:
            self.refresh_lora_buffers()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "QLoraLinearV500":
        res = super()._apply(fn, recurse=recurse)
        if self.lora_a is not None and self.lora_b is not None:
            self.refresh_lora_buffers()
        return res

    def fold_lora_inplace(self) -> bool:
        """Fold affine LoRA delta into weight in FP32 so runtime LoRA nodes === 0."""
        if self.lora_a is None or self.lora_b is None:
            return False
        with torch.no_grad():
            wb = _dequant_w8_no_grad(self.weight, self.quant_mode, self.gs)
            delta = torch.matmul(self.lora_b.float(), self.lora_a.float()) * self.lora_scale
            self.weight.copy_((wb + delta).to(self.weight.dtype))
            self.weight.requires_grad_(True)
        self.lora_a = None
        self.lora_b = None
        self.lora_rank = 0
        self.lora_scale = 1.0
        self.base_frozen = False
        self.w_base_deq_f32 = None
        self.w_eff_f32 = None
        self.w_eff = None
        return True

    def _eff_weight(self) -> torch.Tensor:
        """Return STE W8 fake-quantized base weight for TensorLeap PreLnVarlenBridge during QAT."""
        return _fake_quant_w8(self.weight, self.quant_mode, self.gs) if self.qat_active else self.weight

    def effective_weight(self, dtype: torch.dtype, *, use_lora: Optional[bool] = None) -> torch.Tensor:
        w = _fake_quant_w8(self.weight, self.quant_mode, self.gs) if self.qat_active else self.weight
        apply_lora = self.lora_enabled if use_lora is None else bool(use_lora)
        if apply_lora and self.lora_a is not None and self.lora_b is not None:
            if torch.onnx.is_in_onnx_export():
                wb_f = w.float()
                la_f = self.lora_a.float()
                lb_f = self.lora_b.float()
            elif self.qat_active:
                wb_f = w.float()
                la_f = _fake_quant_w8(self.lora_a, "fp16", self.gs).float()
                lb_f = _fake_quant_w8(self.lora_b, "fp16", self.gs).float()
            elif not self.base_frozen:
                wb_f = w.float()
                la_f = self.lora_a.float()
                lb_f = self.lora_b.float()
            else:
                wb_f = _dequant_w8_no_grad(w, self.quant_mode, self.gs)
                la_f = self.lora_a.float()
                lb_f = self.lora_b.float()
            w_eff = wb_f + self.lora_scale * torch.matmul(lb_f, la_f)
            return w_eff.to(dtype)
        return w if w.dtype == dtype else w.to(dtype)

    def forward(self, x: torch.Tensor, *, use_lora: Optional[bool] = None) -> torch.Tensor:
        apply_lora = self.lora_enabled if use_lora is None else bool(use_lora)
        b = None if self.bias is None else (self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype))
        if torch.onnx.is_in_onnx_export() and apply_lora and self.lora_a is not None and self.lora_b is not None:
            w_b = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            la = self.lora_a if self.lora_a.dtype == x.dtype else self.lora_a.to(x.dtype)
            lb = self.lora_b if self.lora_b.dtype == x.dtype else self.lora_b.to(x.dtype)
            return F.linear(x, w_b, b) + F.linear(F.linear(x, la), lb) * self.lora_scale
        w = self.effective_weight(x.dtype, use_lora=use_lora)
        return F.linear(x, w, b)


class QConv1dV500(nn.Module):
    """ZERO-U4 Conv1d supporting left-causal padding and FP16 depthwise lock."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        quant_mode: str = "w8_cout",
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.groups = int(groups)
        numel = self.out_ch * (self.in_ch // self.groups) * self.kernel_size
        qm = "fp16" if (self.groups > 1 or numel < 4096) else validate_no_u4_codec(quant_mode)
        self.quant_mode = qm
        self.qat_active = False
        self.weight = nn.Parameter(
            torch.empty(self.out_ch, self.in_ch // self.groups, self.kernel_size, dtype=torch.float32)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_ch, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _fake_quant_w8(self.weight, self.quant_mode) if self.qat_active else self.weight
        w = w if w.dtype == x.dtype else w.to(x.dtype)
        b = None if self.bias is None else (self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype))
        return F.conv1d(x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class QConv2dV500(nn.Module):
    """ZERO-U4 Conv2d locking groups>1 to FP16 and Vision PW/S2D to w8_cout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        quant_mode: str = "w8_cout",
        is_vision_pw: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.groups = int(groups)
        self.is_vision_pw = bool(is_vision_pw)
        numel = self.out_ch * (self.in_ch // self.groups) * self.kernel_size * self.kernel_size
        if self.groups > 1 or numel < 4096:
            qm = "fp16"
        elif self.is_vision_pw:
            qm = "w8_cout"
        else:
            qm = validate_no_u4_codec(quant_mode)
        self.quant_mode = qm
        self.qat_active = False
        self.weight = nn.Parameter(
            torch.empty(self.out_ch, self.in_ch // self.groups, self.kernel_size, self.kernel_size, dtype=torch.float32)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_ch, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _fake_quant_w8(self.weight, self.quant_mode) if self.qat_active else self.weight
        w = w if w.dtype == x.dtype else w.to(x.dtype)
        b = None if self.bias is None else (self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype))
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding, groups=self.groups)


class QEmbeddingV500(nn.Module):
    """ZERO-U4 Embedding locking narrow tables (emb_dim % 64 != 0) to w8_cout."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
        quant_mode: str = "w8_cout",
        gs: int = 64,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = None if padding_idx is None else int(padding_idx)
        self.gs = int(gs)
        qm = validate_no_u4_codec(quant_mode)
        if qm in ("w8", "w8_sc_bp2") and (self.embedding_dim % self.gs != 0):
            qm = "w8_cout"
        self.quant_mode = qm
        self.qat_active = False
        self.weight = nn.Parameter(torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if self.padding_idx is not None:
            with torch.no_grad():
                self.weight[self.padding_idx].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w = _fake_quant_w8(self.weight, self.quant_mode, self.gs) if self.qat_active else self.weight
        ids_idx = ids if (torch.onnx.is_in_onnx_export() and ids.dtype == torch.int32) else ids.long()
        out = F.embedding(ids_idx, w, padding_idx=self.padding_idx)
        return _canon_zero(out)


def _normalize_quant_mode_v500(codec: str) -> str:
    """Normalize MGVZ codec alias to canonical module quant_mode (`fp16`|`w8`|`w8_cout`|`f32_exact`)."""
    c = validate_no_u4_codec(codec)
    if c in ("fp16", "fp16_bp2"):
        return "fp16"
    if c in ("w8_cout", "w8_cout_sc_bp2"):
        return "w8_cout"
    if c == "f32_exact":
        return "f32_exact"
    return "w8"


def _unwrap_codec_overrides_v500(codec_overrides: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Accept either a raw `{tensor_name: codec}` map or an outer LARDO plan dict containing `codec_overrides`."""
    if not codec_overrides:
        return {}
    if isinstance(codec_overrides, Mapping) and isinstance(codec_overrides.get("codec_overrides"), Mapping):
        raw = codec_overrides["codec_overrides"]
    else:
        raw = codec_overrides
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}


def apply_plan_quant_modes_inplace(
    model: nn.Module,
    codec_overrides: Optional[Mapping[str, Any]],
) -> int:
    """Sync `mod.quant_mode` on all Q*V500 modules to `codec_overrides` (unwrapping outer plan dicts).

    Must be called BEFORE `m3a-omni` so `QLoraLinearV500.effective_weight` uses the exact
    `Plan A+ rev` codec (e.g., `fp16` on `b1_text.blocks[6..11]` Attention) for frozen base weights.
    """
    ov = _unwrap_codec_overrides_v500(codec_overrides)
    if not ov:
        return 0
    n_updated = 0
    for name, mod in model.named_modules():
        if isinstance(mod, (QLoraLinearV500, QConv1dV500, QConv2dV500, QEmbeddingV500)) or (
            hasattr(mod, "quant_mode") and hasattr(mod, "weight") and isinstance(getattr(mod, "weight", None), nn.Parameter)
        ):
            key_w = f"{name}.weight"
            raw_c = ov.get(key_w, ov.get(name))
            if raw_c is None:
                continue
            c = _normalize_quant_mode_v500(raw_c)
            if isinstance(mod, (QConv1dV500, QConv2dV500)) and int(getattr(mod, "groups", 1)) > 1:
                c = "fp16"
            mod.quant_mode = c
            if isinstance(mod, QLoraLinearV500) and mod.lora_a is not None and mod.lora_b is not None:
                mod.refresh_lora_buffers()
            n_updated += 1
    return n_updated


def compute_canonical_vid_sys1_v500(
    promo_logit_1hz: torch.Tensor,
    valid_1hz: Optional[torch.Tensor],
    video_mil_logit: torch.Tensor,
) -> torch.Tensor:
    """Single source of truth for System-1 video logit across `m3b`, OOF, `m4b`, and `eval`.

    Computes masked max over `valid_1hz > 0.5` (`-1e4` fill, fallback to unmasked if all zero)
    and returns `0.5 * promo_valid_max + 0.5 * video_mil_logit.reshape(-1)`.
    """
    p = promo_logit_1hz.float()
    if p.ndim == 1:
        p = p.unsqueeze(0)
    if valid_1hz is not None:
        m = valid_1hz.to(device=p.device, dtype=torch.float32)
        if m.ndim == 1:
            m = m.unsqueeze(0)
        if m.shape[-1] != p.shape[-1]:
            t_min = min(int(m.shape[-1]), int(p.shape[-1]))
            m = m[:, :t_min]
            p_use = p[:, :t_min]
        else:
            p_use = p
        valid_f = (m > 0.5).to(torch.float32)
        has_valid = (valid_f.sum(dim=-1) > 0.5).to(torch.float32)
        masked = p_use * valid_f + (-1e4) * (1.0 - valid_f)
        p_masked_max = masked.amax(dim=-1)
        p_unmasked_max = p_use.amax(dim=-1)
        promo_valid_max = has_valid * p_masked_max + (1.0 - has_valid) * p_unmasked_max
    else:
        promo_valid_max = p.amax(dim=-1)
    mil = video_mil_logit.to(device=p.device, dtype=torch.float32).reshape(-1)
    return 0.5 * promo_valid_max.reshape(-1) + 0.5 * mil


def set_v500_qat_mode(
    model: nn.Module,
    active: bool,
    codec_map: Optional[Mapping[str, Any]] = None,
) -> int:
    """Toggle ZERO-U4 W8 fake-quantization across all Q*V500 submodules."""
    ov = _unwrap_codec_overrides_v500(codec_map) if codec_map is not None else None
    n_updated = 0
    for name, mod in model.named_modules():
        if isinstance(mod, (QLoraLinearV500, QConv1dV500, QConv2dV500, QEmbeddingV500)) or (
            hasattr(mod, "quant_mode") and hasattr(mod, "qat_active")
        ):
            mod.qat_active = bool(active)
            if ov is not None:
                key = f"{name}.weight"
                raw_c = ov.get(key, ov.get(name))
                if raw_c is not None:
                    c = _normalize_quant_mode_v500(raw_c)
                    if isinstance(mod, (QConv1dV500, QConv2dV500)) and int(getattr(mod, "groups", 1)) > 1:
                        c = "fp16"
                    mod.quant_mode = c
            n_updated += 1
    return n_updated


def collect_v500_dw_param_ids(model: nn.Module, *, exclude_canon: bool = True) -> Set[int]:
    """Return id(param) for all depthwise Conv1d/Conv2d weights (wd=0), excluding Canon-k4."""
    dw_ids: Set[int] = set()
    for name, mod in model.named_modules():
        low = name.lower()
        if exclude_canon and ("canon_" in low or "conv_pre_" in low):
            continue
        is_dw = False
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, QConv1dV500, QConv2dV500)):
            is_dw = int(getattr(mod, "groups", 1)) > 1
        if is_dw:
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter):
                dw_ids.add(id(w))
    return dw_ids


def is_v500_decay_matrix_weight(name: str, p: torch.Tensor, dw_ids: Optional[Set[int]] = None) -> bool:
    """True iff parameter receives AdamW weight decay (Canon-k4 keeps wd=0.01; DW/norms/gates get 0)."""
    if p.ndim <= 1:
        return False
    if dw_ids is not None and id(p) in dw_ids:
        return False
    low = str(name or "").lower()
    if low.endswith(".id_scale") or ".emb_eg" in low:
        return False
    if "conv_pre_" in low or "canon_" in low:
        return True
    qat_flags, is_engram_emb = _tl.classify_v500_no_decay_and_engram_row0(name, tuple(p.shape))
    if is_engram_emb or qat_flags != 0:
        return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict-4D Geometry & Table-RoPE Helpers (0 Cos/Sin/Where/5D/head-repeat)
# ---------------------------------------------------------------------------

def space_to_depth_4d_2x(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact F.pixel_unshuffle(x, 2) using strictly <= 4D tensors (5 ops, 0 Where)."""
    B = x.shape[0]
    C = int(x.shape[1])
    H2 = int(x.shape[2])
    W2 = int(x.shape[3])
    H, W = H2 // 2, W2 // 2
    t1 = x.reshape(B * C, H, 2, W2)
    t2 = t1.permute(0, 2, 1, 3)
    t3 = t2.reshape(B * C * 2, H, W, 2)
    t4 = t3.permute(0, 3, 1, 2)
    return t4.reshape(B, C * 4, H, W)


def pixel_shuffle_4d_2x(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact F.pixel_shuffle(x, 2) using strictly <= 4D tensors (5 ops, 0 Where)."""
    B = x.shape[0]
    C_out = int(x.shape[1]) // 4
    Hh = int(x.shape[2])
    Wh = int(x.shape[3])
    t1 = x.reshape(B * C_out * 2, 2, Hh, Wh)
    t2 = t1.permute(0, 2, 3, 1)
    t3 = t2.reshape(B * C_out, 2, Hh, 2 * Wh)
    t4 = t3.permute(0, 2, 1, 3)
    return t4.reshape(B, C_out, 2 * Hh, 2 * Wh)


def _build_rope_tables(max_pos: int, head_dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute host/buffer FP32 NeoX RoPE cos/sin [1, 1, max_pos, hd//2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(0, max_pos, dtype=torch.float32).unsqueeze(-1)
    angles = pos * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope_4d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX RoPE to 4D [B, H, L, D] tensor (max_rank=4, 0 Where/Cos/Sin)."""
    half = int(x.shape[-1]) // 2
    x1 = x[:, :, :, :half]
    x2 = x[:, :, :, half:]
    c = cos if cos.dtype == x.dtype else cos.to(x.dtype)
    s = sin if sin.dtype == x.dtype else sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _sdpa_gqa_4d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    n_kv_heads: int = 1,
) -> torch.Tensor:
    """Strict-4D GQA scaled dot-product attention (0 5D, 0 head-repeat)."""
    n_heads = int(q.shape[1])
    hd = int(q.shape[-1])
    n_kv = int(n_kv_heads)
    scale = 1.0 / math.sqrt(float(hd))
    if n_kv == n_heads:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)
    if n_kv == 1:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)
    g = n_heads // n_kv
    outs: List[torch.Tensor] = []
    for kv_i in range(n_kv):
        qg = q[:, kv_i * g : (kv_i + 1) * g, :, :]
        kg = k[:, kv_i : kv_i + 1, :, :]
        vg = v[:, kv_i : kv_i + 1, :, :]
        sc = torch.matmul(qg, kg.transpose(-2, -1)) * scale
        if attn_bias is not None:
            sc = sc + attn_bias
        pr = F.softmax(sc.float(), dim=-1).to(q.dtype)
        outs.append(torch.matmul(pr, vg))
    return torch.cat(outs, dim=1)


# ---------------------------------------------------------------------------
# 3. Block 0: R0 Fast Router + 4H x [16,382, 32] Prime W8 Engram
# ---------------------------------------------------------------------------

class DilatedRepConv17V500(nn.Module):
    """UniRepLKNet Dilated Reparam Block: trains 5 parallel branches, fuses algebraically into 1 Conv1d(k=17)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.fused = False
        self.dw_main = QConv1dV500(self.channels, self.channels, kernel_size=17, padding=8, groups=self.channels, bias=False, quant_mode="fp16")
        self.dw_k3 = QConv1dV500(self.channels, self.channels, kernel_size=3, padding=1, groups=self.channels, bias=False, quant_mode="fp16")
        self.dw_k5_d1 = QConv1dV500(self.channels, self.channels, kernel_size=5, padding=2, dilation=1, groups=self.channels, bias=False, quant_mode="fp16")
        self.dw_k5_d2 = QConv1dV500(self.channels, self.channels, kernel_size=5, padding=4, dilation=2, groups=self.channels, bias=False, quant_mode="fp16")
        self.dw_k5_d4 = QConv1dV500(self.channels, self.channels, kernel_size=5, padding=8, dilation=4, groups=self.channels, bias=False, quant_mode="fp16")
        self.id_scale = nn.Parameter(torch.full((1, self.channels, 1), 0.1, dtype=torch.float32))

    def _merged_kernel(self) -> torch.Tensor:
        w = self.dw_main.weight.detach().float().clone()
        w[:, :, 7:10] = w[:, :, 7:10] + self.dw_k3.weight.detach().float()
        w[:, :, 6:11] = w[:, :, 6:11] + self.dw_k5_d1.weight.detach().float()
        w[:, :, 4:13:2] = w[:, :, 4:13:2] + self.dw_k5_d2.weight.detach().float()
        w[:, :, 0:17:4] = w[:, :, 0:17:4] + self.dw_k5_d4.weight.detach().float()
        w[:, :, 8] = w[:, :, 8] + self.id_scale.detach().float().view(self.channels, 1)
        return w

    @torch.no_grad()
    def fuse_inplace(self) -> int:
        if self.fused:
            return 0
        merged = self._merged_kernel()
        self.dw_main.weight.copy_(merged.to(self.dw_main.weight.dtype))
        self.dw_k3.weight.zero_()
        self.dw_k5_d1.weight.zero_()
        self.dw_k5_d2.weight.zero_()
        self.dw_k5_d4.weight.zero_()
        self.id_scale.zero_()
        self.fused = True
        return 1

    @torch.no_grad()
    def unfuse_for_distill_inplace(self) -> int:
        """Exact algebraic inverse of `fuse_inplace()` for warm-start R0 distillation ([ARB-2]).

        Re-initializes all 4 dilated side convs (`1e-2 * Kaiming`) and `id_scale = 0.05`,
        and subtracts their exact zero-padded `k=17` sum from `dw_main.weight` so step-0
        forward output is preserved (`max_abs_diff < 1e-5`) while all 5 branches get live grads.
        """
        if not self.fused:
            return 0
        for br in (self.dw_k3, self.dw_k5_d1, self.dw_k5_d2, self.dw_k5_d4):
            nn.init.kaiming_normal_(br.weight, nonlinearity="relu")
            br.weight.mul_(1e-2)
        self.id_scale.fill_(0.05)

        w_main = self.dw_main.weight.detach().float().clone()
        w_main[:, :, 7:10] = w_main[:, :, 7:10] - self.dw_k3.weight.detach().float()
        w_main[:, :, 6:11] = w_main[:, :, 6:11] - self.dw_k5_d1.weight.detach().float()
        w_main[:, :, 4:13:2] = w_main[:, :, 4:13:2] - self.dw_k5_d2.weight.detach().float()
        w_main[:, :, 0:17:4] = w_main[:, :, 0:17:4] - self.dw_k5_d4.weight.detach().float()
        w_main[:, :, 8] = w_main[:, :, 8] - self.id_scale.detach().float().view(self.channels, 1)
        self.dw_main.weight.copy_(w_main.to(self.dw_main.weight.dtype))
        self.fused = False
        return 1

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        # L1.1 6-state reload parity: inspect incoming state_dict directly before child loads!
        branch_keys = (
            prefix + "dw_k3.weight",
            prefix + "dw_k5_d1.weight",
            prefix + "dw_k5_d2.weight",
            prefix + "dw_k5_d4.weight",
            prefix + "id_scale",
        )
        has_main = (prefix + "dw_main.weight") in state_dict
        present = [state_dict[k] for k in branch_keys if k in state_dict]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if (not has_main) and (not present):
            # Partial warm-start (e.g. Peak v5.0.0 ZIP lacking RepConv17): preserve fresh multi-branch init!
            self.fused = False
        elif not present:
            with torch.no_grad():
                self.dw_k3.weight.zero_()
                self.dw_k5_d1.weight.zero_()
                self.dw_k5_d2.weight.zero_()
                self.dw_k5_d4.weight.zero_()
                self.id_scale.zero_()
            self.fused = True
        else:
            branch_max = max(float(t.detach().abs().max().item()) for t in present)
            self.fused = bool(branch_max <= 0.0)

    def forward(self, x_bcl: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.dw_main(x_bcl)
        return (
            self.dw_main(x_bcl)
            + self.dw_k3(x_bcl)
            + self.dw_k5_d1(x_bcl)
            + self.dw_k5_d2(x_bcl)
            + self.dw_k5_d4(x_bcl)
            + self.id_scale.to(x_bcl.dtype) * x_bcl
        )


class R0StarRepASPV500(nn.Module):
    """True-Peak Tier-0 R0StarRepASP-ANE (ZERO-U4, <=16,382 ANE Gather, 2xRepConv17-StarNet, 2H-ASP, F6-Isolated)."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.hid = int(cfg.r0_hid)
        self.d_tok = int(cfg.r0_emb_dim)
        self.d_eg = int(getattr(cfg, "r0_eg_dim", 8))
        self.buckets = int(cfg.engram_buckets)
        self.pr_hid = min(112, max(24, int(round(self.hid * 0.70))))

        self.emb_tok = QEmbeddingV500(cfg.vocab_size, self.d_tok, padding_idx=0, quant_mode="fp16")
        self.emb_eg0 = QEmbeddingV500(self.buckets, self.d_eg, padding_idx=0, quant_mode="w8_cout")
        self.emb_eg1 = QEmbeddingV500(self.buckets, self.d_eg, padding_idx=0, quant_mode="w8_cout")
        self.emb_eg2 = QEmbeddingV500(self.buckets, self.d_eg, padding_idx=0, quant_mode="w8_cout")
        self.emb_eg3 = QEmbeddingV500(self.buckets, self.d_eg, padding_idx=0, quant_mode="w8_cout")

        in_d = self.d_tok + 4 * self.d_eg
        self.in_proj = QLoraLinearV500(in_d, self.hid, bias=False, quant_mode="w8_cout")

        self.rep1 = DilatedRepConv17V500(self.hid)
        self.ln1 = RMSNormV500(self.hid, eps=FP16_LN_EPS_TRUNK)
        self.star1_a = QLoraLinearV500(self.hid, self.hid * 2, bias=False, quant_mode="w8_cout")
        self.star1_b = QLoraLinearV500(self.hid, self.hid * 2, bias=False, quant_mode="w8_cout")
        self.star1_o = QLoraLinearV500(self.hid * 2, self.hid, bias=False, quant_mode="w8")

        self.rep2 = DilatedRepConv17V500(self.hid)
        self.ln2 = RMSNormV500(self.hid, eps=FP16_LN_EPS_TRUNK)
        self.star2_a = QLoraLinearV500(self.hid, self.hid * 2, bias=False, quant_mode="w8_cout")
        self.star2_b = QLoraLinearV500(self.hid, self.hid * 2, bias=False, quant_mode="w8_cout")
        self.star2_o = QLoraLinearV500(self.hid * 2, self.hid, bias=False, quant_mode="w8")

        # 2-head Attentive Statistics Pooling (ASP)
        self.asp_q = QLoraLinearV500(self.hid, 2, bias=False, quant_mode="fp16")

        # Strictly F6-isolated AI branch + detached APD exit head + token span seam
        self.ai_fc = QLoraLinearV500(self.hid * 4, self.hid, bias=True, quant_mode="w8")
        self.ai_head = QLoraLinearV500(self.hid, 1, bias=True, quant_mode="fp16")
        self.z_char_ai = QLoraLinearV500(self.hid, 32, bias=True, quant_mode="fp16")
        self.apd_fc1 = QLoraLinearV500(33, 48, bias=True, quant_mode="fp16")
        self.apd_fc2 = QLoraLinearV500(48, 1, bias=True, quant_mode="fp16")
        self.tok_span_ai = QLoraLinearV500(self.hid, 1, bias=True, quant_mode="fp16")

        # Strictly F6-isolated Promo branch + token span seam (ZERO AI tensors!)
        self.pr_fc = QLoraLinearV500(self.hid * 4, self.pr_hid, bias=True, quant_mode="w8")
        self.pr_head = QLoraLinearV500(self.pr_hid, 1, bias=True, quant_mode="fp16")
        self.tok_span_pr = QLoraLinearV500(self.hid, 1, bias=True, quant_mode="fp16")

        self.zero_r0_engram_row0_and_grads()

    def zero_r0_engram_row0_and_grads(self) -> None:
        for tbl in (self.emb_eg0, self.emb_eg1, self.emb_eg2, self.emb_eg3):
            with torch.no_grad():
                tbl.weight[0].zero_()
            if tbl.weight.grad is not None:
                tbl.weight.grad[0].zero_()

    def fuse_repconv_inplace(self) -> int:
        return int(self.rep1.fuse_inplace()) + int(self.rep2.fuse_inplace())

    def unfuse_repconv_for_distill_inplace(self) -> int:
        return int(self.rep1.unfuse_for_distill_inplace()) + int(self.rep2.unfuse_for_distill_inplace())

    def _star(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        rep: DilatedRepConv17V500,
        ln: RMSNormV500,
        fa: QLoraLinearV500,
        fb: QLoraLinearV500,
        fo: QLoraLinearV500,
    ) -> torch.Tensor:
        h = rep((x * m).transpose(1, 2)).transpose(1, 2) * m
        h = ln(h)
        y = fo(fa(h) * F.silu(fb(h)))
        return (x + y) * m

    def forward(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
        *,
        return_full: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        m = attn_mask.to(self.emb_tok.weight.dtype).unsqueeze(-1)
        m1 = attn_mask.to(self.emb_tok.weight.dtype)
        et = self.emb_tok(token_ids)
        if eg_ids is None:
            eg_ids = token_ids.new_zeros((token_ids.shape[0], 4, token_ids.shape[1]))
        ids = eg_ids.clamp(0, self.buckets - 1)
        e0 = self.emb_eg0(ids[:, 0, :])
        e1 = self.emb_eg1(ids[:, 1, :])
        e2 = self.emb_eg2(ids[:, 2, :])
        e3 = self.emb_eg3(ids[:, 3, :])
        x = self.in_proj(torch.cat([et, e0, e1, e2, e3], dim=-1)) * m
        x = self._star(x, m, self.rep1, self.ln1, self.star1_a, self.star1_b, self.star1_o)
        x = self._star(x, m, self.rep2, self.ln2, self.star2_a, self.star2_b, self.star2_o)

        att_lg = self.asp_q(x) + (1.0 - m) * FP16_MASK_NEG
        w = F.softmax(att_lg, dim=1) * m
        w0 = w[:, :, 0:1]
        w1 = w[:, :, 1:2]
        mu0 = (w0 * x).sum(dim=1)
        std0 = torch.sqrt(((w0 * (x - mu0.unsqueeze(1)) ** 2).sum(dim=1)).clamp_min(1e-6))
        mu1 = (w1 * x).sum(dim=1)
        std1 = torch.sqrt(((w1 * (x - mu1.unsqueeze(1)) ** 2).sum(dim=1)).clamp_min(1e-6))
        asp = torch.cat([mu0, std0, mu1, std1], dim=-1)

        h_ai = F.silu(self.ai_fc(asp))
        z_r0_ai = _canon_zero(self.ai_head(h_ai).squeeze(-1))
        h_pr = F.silu(self.pr_fc(asp))
        z_r0_pr = _canon_zero(self.pr_head(h_pr).squeeze(-1))
        if not return_full:
            return z_r0_ai, z_r0_pr

        z_char = self.z_char_ai(h_ai)
        apd_in = torch.cat([z_char.detach(), z_r0_ai.detach().unsqueeze(-1)], dim=-1)
        p_apd_safe = _canon_zero(torch.sigmoid(self.apd_fc2(F.silu(self.apd_fc1(apd_in))).squeeze(-1)))
        r0_span_ai = _canon_zero(self.tok_span_ai(x).squeeze(-1) * m1)
        r0_span_pr = _canon_zero(self.tok_span_pr(x).squeeze(-1) * m1)
        return z_r0_ai, z_r0_pr, r0_span_ai, r0_span_pr, p_apd_safe


# Backward-compatible class alias
R0FastRouterV500 = R0StarRepASPV500


class EBAHFusionV500(nn.Module):
    """FP32-Monotonic Hard-Bounded R0+Deep Residual Arbitration (pure Min/Max, 0 Where, 0 ULP drift)."""

    def __init__(self) -> None:
        super().__init__()
        # Exact identity at init (`w_r0 = 0.22 * sigmoid(-30) ~ 0`); `_fit_eba_head` resets r_raw=-0.8 before opt.
        self.r_raw = nn.Parameter(torch.tensor(-30.0, dtype=torch.float32))
        self.theta = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.m_pos = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        self.m_neg = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))

    def forward(self, a_r0: torch.Tensor, b_deep: torch.Tensor) -> torch.Tensor:
        w_r0 = 0.22 * torch.sigmoid(self.r_raw.float())
        lin = self.theta.float().clamp(0.75, 1.25) * b_deep.float() + w_r0 * a_r0.float() + self.bias.float()
        mp = self.m_pos.float().clamp(0.25, 1.80)
        mn = self.m_neg.float().clamp(0.25, 1.80)
        return _canon_zero(torch.minimum(b_deep.float() + mp, torch.maximum(b_deep.float() - mn, lin)).to(b_deep.dtype))


class Engram4H16382V500(nn.Module):
    """4-head prime-mod W8 Engram (2H-Bi + 2H-Tri), native <=16,384 ANE Gather."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.buckets = int(cfg.engram_buckets)
        self.prime_mod = int(cfg.engram_prime_mod)
        self.eg_dim = int(cfg.engram_dim)
        self.dim = int(cfg.dim)
        # Separate tables ensure CoreML ANE native 1-Gather (never stacked >16,384!)
        self.emb_bi0 = QEmbeddingV500(self.buckets, self.eg_dim, padding_idx=0, quant_mode="w8_cout")
        self.emb_bi1 = QEmbeddingV500(self.buckets, self.eg_dim, padding_idx=0, quant_mode="w8_cout")
        self.emb_tri0 = QEmbeddingV500(self.buckets, self.eg_dim, padding_idx=0, quant_mode="w8_cout")
        self.emb_tri1 = QEmbeddingV500(self.buckets, self.eg_dim, padding_idx=0, quant_mode="w8_cout")
        # Bias-free RMSNorm + bias-free zero-init proj => exact +0.0f on eg_ids==0!
        self.norm = RMSNormV500(4 * self.eg_dim, eps=FP16_LN_EPS_TRUNK)
        self.proj = QLoraLinearV500(4 * self.eg_dim, self.dim, bias=False, quant_mode="w8", init_mode="zero")
        self.gate = nn.Linear(self.dim, 1, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02 / math.sqrt(float(self.dim)))
        nn.init.zeros_(self.gate.bias)  # sigmoid(0)=0.5, d=0.25 cures starvation!
        self.zero_engram_row0_and_grads()

    def zero_engram_row0_and_grads(self) -> None:
        """Keep row 0 === +0.0f and zero row-0 grad before norm clipping."""
        for tbl in (self.emb_bi0, self.emb_bi1, self.emb_tri0, self.emb_tri1):
            with torch.no_grad():
                tbl.weight[0].zero_()
            if tbl.weight.grad is not None:
                tbl.weight.grad[0].zero_()

    def forward(self, x: torch.Tensor, eg_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # eg_ids: INT32 [B, 4, L] (0 = pad/missing, 1..prime_mod = active bucket)
        ids = eg_ids.clamp(0, self.buckets - 1)
        e0 = self.emb_bi0(ids[:, 0, :])
        e1 = self.emb_bi1(ids[:, 1, :])
        e2 = self.emb_tri0(ids[:, 2, :])
        e3 = self.emb_tri1(ids[:, 3, :])
        ecat = torch.cat([e0, e1, e2, e3], dim=-1)
        eh = self.proj(self.norm(ecat))
        g = torch.sigmoid(self.gate(x.float())).to(x.dtype)
        m = attn_mask.to(x.dtype).unsqueeze(-1)
        return _canon_zero(g * eh) * m


# ---------------------------------------------------------------------------
# 4. Native 27-Slot TensorLeap Wave-3 Pre-LN Transformer Block & 12L Backbone
# ---------------------------------------------------------------------------

class HeadwiseGateV500(nn.Module):
    """Per-head SDPA output sigmoid gate (`gamma_0 = sigmoid(2.2) = 0.900`, G_max=1.0)."""

    def __init__(self, dim: int, n_heads: int, init_bias: float = 2.2) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.weight = nn.Parameter(torch.zeros(self.n_heads, self.dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.full((self.n_heads,), float(init_bias), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float()
        b = self.bias.float()
        return torch.sigmoid(F.linear(x.float(), w, b)).to(x.dtype)  # [B, L, n_heads]


class PreLnTransformerBlockV500(nn.Module):
    """Exact 27-slot Pre-LN block binding natively to TensorLeap PreLnVarlenBridge."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dim: int,
        *,
        l0_identity: bool = False,
        vres_anchor: Optional[int] = None,
        g1_init_bias: float = 2.2,
        geglu_clamp_abs: float = 3.9,
        canon_k: int = 0,
        swa_window_radius: int = -1,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = self.dim // self.n_heads
        self.ffn_dim = int(ffn_dim)
        self.vres_anchor = vres_anchor
        self.canon_k = int(canon_k)
        self.swa_window_radius = int(swa_window_radius)

        self.q_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8")
        self.k_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8")
        self.v_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8")
        self.o_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8")

        self.ln1: nn.Module = nn.Identity() if l0_identity else NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.ln2 = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.attn_sub_ln = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_SUBLN)
        # Critical verified width: ffn_sub_ln spans [ffn_dim], applied post-GeGLU pre-w_down!
        self.ffn_sub_ln = NoBiasLayerNormV500(self.ffn_dim, FP16_LN_EPS_SUBLN)

        # Registered as `headwise_gate` (matches :1881 & :2831); @property g1_gate aliases it.
        self.headwise_gate = HeadwiseGateV500(self.dim, self.n_heads, init_bias=g1_init_bias)

        # FP32 pinned Seam-ResFormer logit [n_kv_heads]
        if vres_anchor is not None:
            init_g = -3.0 - 0.05 * float(vres_anchor)
            self.vres_logit: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.n_kv_heads,), init_g, dtype=torch.float32)
            )
        else:
            self.register_parameter("vres_logit", None)

        # 2D FP32 contiguous causal DWConv taps [dim, K] (exact TensorLeap slot 21/22 layout!)
        if self.canon_k > 0:
            self.conv_pre_attn: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(self.dim, self.canon_k, dtype=torch.float32)
            )
            self.conv_pre_ffn: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(self.dim, self.canon_k, dtype=torch.float32)
            )
        else:
            self.register_parameter("conv_pre_attn", None)
            self.register_parameter("conv_pre_ffn", None)

        # ModernBERT [h_act, h_lin] GeGLU order
        self.ffn_up = QLoraLinearV500(self.dim, 2 * self.ffn_dim, bias=False, quant_mode="w8")
        self.act = GeGluClampedV500(clamp_abs=geglu_clamp_abs)
        self.ffn_down = QLoraLinearV500(self.ffn_dim, self.dim, bias=False, quant_mode="w8")

    @property
    def g1_gate(self) -> HeadwiseGateV500:
        return self.headwise_gate

    def _causal_canon(
        self,
        x: torch.Tensor,
        w_2d: torch.Tensor,
        m_tok: torch.Tensor,
        seg_lens: Optional[Tuple[Any, ...]] = None,
    ) -> torch.Tensor:
        xm = x * m_tok
        w = w_2d.unsqueeze(1).to(xm.dtype)
        if seg_lens is not None and len(seg_lens) > 1:
            parts: List[torch.Tensor] = []
            cur: Any = 0
            in_onnx = torch.onnx.is_in_onnx_export()
            for sl in seg_lens:
                if isinstance(sl, int) and sl <= 0:
                    continue
                if in_onnx:
                    end = sl if (isinstance(cur, int) and cur == 0) else (cur + sl)
                    seg = xm[:, cur:end, :]
                    pad_s = _left_zero_pad_3d(seg.transpose(1, 2), self.canon_k - 1)
                    parts.append(F.conv1d(pad_s, w, bias=None, stride=1, padding=0, groups=self.dim).transpose(1, 2))
                    cur = end
                else:
                    sl_i = int(sl)
                    end_i = int(cur) + sl_i
                    if end_i > int(cur):
                        seg = xm[:, int(cur):end_i, :]
                        pad_s = _left_zero_pad_3d(seg.transpose(1, 2), self.canon_k - 1)
                        parts.append(F.conv1d(pad_s, w, bias=None, stride=1, padding=0, groups=self.dim).transpose(1, 2))
                    cur = end_i
            y = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        else:
            padded = _left_zero_pad_3d(xm.transpose(1, 2), self.canon_k - 1)
            y = F.conv1d(padded, w, bias=None, stride=1, padding=0, groups=self.dim).transpose(1, 2)
        return x + y * m_tok

    def forward(
        self,
        x: torch.Tensor,
        m_tok: torch.Tensor,
        attn_bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        v_anchor: Optional[torch.Tensor] = None,
        k_null: Optional[torch.Tensor] = None,
        use_lora: bool = False,
        seg_lens: Optional[Tuple[Any, ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        x_a = self._causal_canon(x, self.conv_pre_attn, m_tok, seg_lens=seg_lens) if self.conv_pre_attn is not None else x
        h1 = self.ln1(x_a) * m_tok
        q = self.q_proj(h1, use_lora=use_lora).reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h1, use_lora=use_lora).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.v_proj(h1, use_lora=use_lora).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_4d(q, cos, sin)
        k = _apply_rope_4d(k, cos, sin)

        if self.vres_logit is not None and v_anchor is not None:
            lam = torch.sigmoid(self.vres_logit.float()).to(v_raw.dtype).view(1, self.n_kv_heads, 1, 1)
            v = (1.0 - lam) * v_raw + lam * v_anchor
        else:
            v = v_raw

        if k_null is not None:
            # Zero-Where additive anchor broadcast (v_null === 0.0)
            kn = k_null.to(k.dtype) + (k[:, :, :1, :] * 0.0)
            vn = kn * 0.0
            k_use = torch.cat([kn, k], dim=2)
            v_use = torch.cat([vn, v], dim=2)
        else:
            k_use, v_use = k, v

        ao = _sdpa_gqa_4d(q, k_use, v_use, attn_bias=attn_bias, n_kv_heads=self.n_kv_heads)
        gate = self.headwise_gate(h1).transpose(1, 2).unsqueeze(-1)  # [B, H, L, 1]
        ao = (ao * gate).transpose(1, 2).reshape(B, L, self.dim)
        x = (x + self.o_proj(self.attn_sub_ln(ao), use_lora=use_lora)) * m_tok

        x_f = self._causal_canon(x, self.conv_pre_ffn, m_tok, seg_lens=seg_lens) if self.conv_pre_ffn is not None else x
        h2 = self.ln2(x_f) * m_tok
        ffn_h = self.act(self.ffn_up(h2, use_lora=use_lora))
        x = (x + self.ffn_down(self.ffn_sub_ln(ffn_h), use_lora=use_lora)) * m_tok
        return x, v_raw


class HoloBlock2DofV500(nn.Module):
    """Legacy lightweight isolated 3-class residual calibration head (kept for compat)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = QLoraLinearV500(dim, 64, bias=True, quant_mode="fp16")
        self.out = QLoraLinearV500(64, 2, bias=True, quant_mode="fp16", init_mode="zero")
        self.alpha_cp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.beta_cp = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.proj(pooled))
        raw = self.out(h).mean(dim=-1, keepdim=True)
        return F.softplus(self.alpha_cp) * raw + self.beta_cp


class Dynamic12LDepthRouterV500(nn.Module):
    """Input-conditioned dynamic all-layer depth router (AI-only G3, 0 extra backbone FLOPs, P1===0.0)."""

    def __init__(self, n_layers: int = 12, tok_side_dim: int = 20) -> None:
        super().__init__()
        self.n_layers = int(n_layers)
        self.tok_side_dim = int(tok_side_dim)
        in_d = 2 + self.tok_side_dim
        self.in_ln = NoBiasLayerNormV500(in_d, FP16_LN_EPS_TRUNK)
        self.fc1 = QLoraLinearV500(in_d, 32, bias=True, quant_mode="fp16")
        self.fc2 = QLoraLinearV500(32, self.n_layers * 3, bias=True, quant_mode="fp16", init_mode="zero")
        with torch.no_grad():
            b = torch.zeros(self.n_layers * 3, dtype=torch.float32)
            if self.n_layers >= 12:
                b[1] = 2.4
                b[self.n_layers + 5] = 2.4
                b[2 * self.n_layers + 8] = 2.4
            elif self.n_layers >= 2:
                b[0] = 2.4
                b[self.n_layers + 0] = 2.4
                b[2 * self.n_layers + (self.n_layers - 1)] = 2.4
            self.fc2.bias.copy_(b)

    def forward(
        self,
        all_layer_toks: Sequence[torch.Tensor],
        mask_u: torch.Tensor,
        tok_side20: torch.Tensor,
    ) -> List[torch.Tensor]:
        denom = mask_u.sum(dim=1).clamp_min(1.0)
        log_len = torch.log(1.0 + denom) / 6.24
        short_ind = 1.0 / (1.0 + denom / 32.0)
        side_mean = (tok_side20.to(denom.dtype) * mask_u).sum(dim=1) / denom
        desc = torch.cat([log_len, short_ind, side_mean], dim=-1)
        g = self.fc2(F.silu(self.fc1(self.in_ln(desc))))
        dt = all_layer_toks[0].dtype
        w_lex = F.softmax(g[:, : self.n_layers], dim=-1).to(dt)
        w_mid = F.softmax(g[:, self.n_layers : 2 * self.n_layers], dim=-1).to(dt)
        w_disc = F.softmax(g[:, 2 * self.n_layers :], dim=-1).to(dt)
        n = min(self.n_layers, len(all_layer_toks))
        h_lex = w_lex[:, 0].unsqueeze(1).unsqueeze(2) * all_layer_toks[0]
        h_mid = w_mid[:, 0].unsqueeze(1).unsqueeze(2) * all_layer_toks[0]
        h_disc = w_disc[:, 0].unsqueeze(1).unsqueeze(2) * all_layer_toks[0]
        for i in range(1, n):
            hi = all_layer_toks[i]
            h_lex = h_lex + w_lex[:, i].unsqueeze(1).unsqueeze(2) * hi
            h_mid = h_mid + w_mid[:, i].unsqueeze(1).unsqueeze(2) * hi
            h_disc = h_disc + w_disc[:, i].unsqueeze(1).unsqueeze(2) * hi
        h_last = all_layer_toks[-1]
        return [h_lex * mask_u, h_mid * mask_u, h_disc * mask_u, h_last * mask_u]


class HoloCadence1DStreamV500(nn.Module):
    """Lexicon-blind 1D cadence TCN stream on `tok_side20` (d=1,2,4; P1===0.0, pure Opset-17, AI-only G3)."""

    def __init__(self, in_dim: int = 20, hid: int = 32) -> None:
        super().__init__()
        self.hid = int(hid)
        self.in_ln = NoBiasLayerNormV500(in_dim, FP16_LN_EPS_TRUNK)
        self.in_proj = QLoraLinearV500(in_dim, self.hid, bias=True, quant_mode="fp16")
        self.dw1 = QConv1dV500(self.hid, self.hid, kernel_size=3, padding=1, dilation=1, groups=self.hid, bias=False, quant_mode="fp16")
        self.pw1 = QLoraLinearV500(self.hid, self.hid, bias=True, quant_mode="fp16")
        self.ln1 = RMSNormV500(self.hid, eps=FP16_LN_EPS_TRUNK)
        self.dw2 = QConv1dV500(self.hid, self.hid, kernel_size=3, padding=2, dilation=2, groups=self.hid, bias=False, quant_mode="fp16")
        self.pw2 = QLoraLinearV500(self.hid, self.hid, bias=True, quant_mode="fp16")
        self.ln2 = RMSNormV500(self.hid, eps=FP16_LN_EPS_TRUNK)
        self.dw3 = QConv1dV500(self.hid, self.hid, kernel_size=3, padding=4, dilation=4, groups=self.hid, bias=False, quant_mode="fp16")
        self.pw3 = QLoraLinearV500(self.hid, self.hid, bias=True, quant_mode="fp16")
        self.ln3 = RMSNormV500(self.hid, eps=FP16_LN_EPS_TRUNK)

    def _tcn(self, x: torch.Tensor, m: torch.Tensor, dw: QConv1dV500, pw: QLoraLinearV500, ln: RMSNormV500) -> torch.Tensor:
        h = dw((x * m).transpose(1, 2)).transpose(1, 2) * m
        h = F.silu(pw(ln(h)))
        return (x + h) * m

    def forward(self, tok_side20: torch.Tensor, mask_u: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.in_proj(self.in_ln(tok_side20.to(mask_u.dtype)))) * mask_u
        x = self._tcn(x, mask_u, self.dw1, self.pw1, self.ln1)
        x = self._tcn(x, mask_u, self.dw2, self.pw2, self.ln2)
        x = self._tcn(x, mask_u, self.dw3, self.pw3, self.ln3)
        return x


class HoloBlockChangepointV500(nn.Module):
    """Strict-4D K=8 Soft-Block Attn + d1/d2/cos/Haar/Hadamard + Bidir 1&2-Step Block-JEPA (zero-init -> 2)."""

    def __init__(self, span_r: int = 64, cad_dim: int = 32, k_blocks: int = 8, blk_dim: int = 48) -> None:
        super().__init__()
        self.span_r = int(span_r)
        self.cad_dim = int(cad_dim)
        self.k_blocks = int(k_blocks)
        self.blk_dim = int(blk_dim)
        self.head_dim = self.blk_dim // 2
        self.attn_scale = float(self.head_dim ** -0.5)
        centers = torch.linspace(0.5 / self.k_blocks, 1.0 - 0.5 / self.k_blocks, self.k_blocks, dtype=torch.float32)
        self.register_buffer("blk_centers", centers.view(1, self.k_blocks, 1), persistent=False)
        self.inv_sigma2 = float(1.0 / ((0.85 / self.k_blocks) ** 2))

        self.blk_in = QLoraLinearV500(self.span_r + self.cad_dim, self.blk_dim, bias=True, quant_mode="w8_cout")
        self.blk_ln1 = RMSNormV500(self.blk_dim, eps=FP16_LN_EPS_TRUNK)
        self.blk_qkv = QLoraLinearV500(self.blk_dim, self.blk_dim * 3, bias=False, quant_mode="w8_cout")
        self.blk_o = QLoraLinearV500(self.blk_dim, self.blk_dim, bias=False, quant_mode="w8_cout")
        self.blk_ln2 = RMSNormV500(self.blk_dim, eps=FP16_LN_EPS_TRUNK)
        self.blk_ffn1 = QLoraLinearV500(self.blk_dim, self.blk_dim * 2, bias=True, quant_mode="w8_cout")
        self.blk_ffn2 = QLoraLinearV500(self.blk_dim * 2, self.blk_dim, bias=True, quant_mode="w8_cout")
        self.blk_logit = QLoraLinearV500(self.blk_dim, 1, bias=True, quant_mode="fp16")

        jhid = max(8, self.blk_dim // 2)
        self.jepa_f1_a = QLoraLinearV500(self.blk_dim, jhid, bias=True, quant_mode="fp16")
        self.jepa_f1_b = QLoraLinearV500(jhid, self.blk_dim, bias=True, quant_mode="fp16")
        self.jepa_b1_a = QLoraLinearV500(self.blk_dim, jhid, bias=True, quant_mode="fp16")
        self.jepa_b1_b = QLoraLinearV500(jhid, self.blk_dim, bias=True, quant_mode="fp16")
        self.jepa_f2_a = QLoraLinearV500(self.blk_dim, jhid, bias=True, quant_mode="fp16")
        self.jepa_f2_b = QLoraLinearV500(jhid, self.blk_dim, bias=True, quant_mode="fp16")
        self.jepa_b2_a = QLoraLinearV500(self.blk_dim, jhid, bias=True, quant_mode="fp16")
        self.jepa_b2_b = QLoraLinearV500(jhid, self.blk_dim, bias=True, quant_mode="fp16")

        in_d = self.blk_dim * 2 + 24
        self.cp_ln = NoBiasLayerNormV500(in_d, FP16_LN_EPS_TRUNK)
        self.cp_fc1 = QLoraLinearV500(in_d, 64, bias=True, quant_mode="w8_cout")
        self.cp_fc2 = QLoraLinearV500(64, 2, bias=True, quant_mode="fp16", init_mode="zero")

    def forward(
        self,
        s: torch.Tensor,
        h_cad: torch.Tensor,
        z_j: torch.Tensor,
        m1: torch.Tensor,
        r_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_u = m1.unsqueeze(-1)
        denom = m1.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        s_dc = (s - ((s * m_u).sum(dim=1, keepdim=True) / denom)) * m_u

        dist2 = (r_t.unsqueeze(1) - self.blk_centers.to(s.dtype)) ** 2
        lg_w = (-dist2 * self.inv_sigma2) + (1.0 - m1.unsqueeze(1)) * FP16_MASK_NEG
        w_blk = F.softmax(lg_w, dim=-1) * m1.unsqueeze(1)
        w_blk = w_blk / w_blk.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        scz_blk = torch.bmm(w_blk, torch.cat([s_dc, h_cad, z_j.unsqueeze(-1)], dim=-1))
        sc_blk = scz_blk[:, :, : self.span_r + self.cad_dim]
        c_blk = sc_blk[:, :, self.span_r : self.span_r + self.cad_dim]
        z_blk_raw = scz_blk[:, :, -1]

        b_x = F.silu(self.blk_in(sc_blk))
        h1 = self.blk_ln1(b_x)
        # Strict Rank-4 ONNX-legal 2-head attention (0 Rank-5 views, 0 Cast(INT64)!)
        q_r, k_r, v_r = self.blk_qkv(h1).chunk(3, dim=-1)
        q = q_r.reshape(-1, int(self.k_blocks), 2, int(self.head_dim)).transpose(1, 2)
        k = k_r.reshape(-1, int(self.k_blocks), 2, int(self.head_dim)).transpose(1, 2)
        v = v_r.reshape(-1, int(self.k_blocks), 2, int(self.head_dim)).transpose(1, 2)
        att = F.softmax((torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.attn_scale), dim=-1).to(v.dtype)
        a_out = torch.matmul(att, v).transpose(1, 2).reshape(-1, int(self.k_blocks), int(self.blk_dim))
        b_x = b_x + self.blk_o(a_out)
        b_x = b_x + self.blk_ffn2(F.silu(self.blk_ffn1(self.blk_ln2(b_x))))
        z_blk = self.blk_logit(b_x).squeeze(-1)

        d1 = b_x[:, 1:, :] - b_x[:, :-1, :]
        d1_norm = torch.sqrt((d1 * d1).sum(dim=-1).clamp_min(1e-6))
        d1_mean = d1_norm.mean(dim=-1, keepdim=True)
        d1_max = d1_norm.amax(dim=-1, keepdim=True)
        d1_std = torch.sqrt(((d1_norm - d1_mean) ** 2).mean(dim=-1, keepdim=True) + 1e-6)

        had = b_x[:, 1:, :] * b_x[:, :-1, :]
        had_norm = torch.sqrt((had * had).sum(dim=-1).clamp_min(1e-6))
        had_mean = had_norm.mean(dim=-1, keepdim=True)
        had_max = had_norm.amax(dim=-1, keepdim=True)

        b_n = b_x / torch.sqrt((b_x * b_x).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        cos_jump = 1.0 - (b_n[:, 1:, :] * b_n[:, :-1, :]).sum(dim=-1)
        cos_mean = cos_jump.mean(dim=-1, keepdim=True)
        cos_max = cos_jump.amax(dim=-1, keepdim=True)

        d2 = b_x[:, 2:, :] - 2.0 * b_x[:, 1:-1, :] + b_x[:, :-2, :]
        d2_norm = torch.sqrt((d2 * d2).sum(dim=-1).clamp_min(1e-6))
        d2_mean = d2_norm.mean(dim=-1, keepdim=True)
        d2_max = d2_norm.amax(dim=-1, keepdim=True)

        # Scale-invariant unit-norm Block-JEPA predictors (prevents Pre-LN residual norm explosion!)
        pf1 = self.jepa_f1_b(F.silu(self.jepa_f1_a(b_n[:, :-1, :]))) - b_n[:, 1:, :].detach()
        pb1 = self.jepa_b1_b(F.silu(self.jepa_b1_a(b_n[:, 1:, :]))) - b_n[:, :-1, :].detach()
        jepa_e1 = 0.5 * (
            torch.sqrt((pf1 * pf1).sum(dim=-1).clamp_min(1e-6))
            + torch.sqrt((pb1 * pb1).sum(dim=-1).clamp_min(1e-6))
        )
        e1_mean = jepa_e1.mean(dim=-1, keepdim=True)
        e1_max = jepa_e1.amax(dim=-1, keepdim=True)
        e1_spike = (e1_max / (e1_mean + 1e-3)).clamp(0.0, 10.0)

        pf2 = self.jepa_f2_b(F.silu(self.jepa_f2_a(b_n[:, :-2, :]))) - b_n[:, 2:, :].detach()
        pb2 = self.jepa_b2_b(F.silu(self.jepa_b2_a(b_n[:, 2:, :]))) - b_n[:, :-2, :].detach()
        jepa_e2 = 0.5 * (
            torch.sqrt((pf2 * pf2).sum(dim=-1).clamp_min(1e-6))
            + torch.sqrt((pb2 * pb2).sum(dim=-1).clamp_min(1e-6))
        )
        e2_mean = jepa_e2.mean(dim=-1, keepdim=True)
        e2_max = jepa_e2.amax(dim=-1, keepdim=True)
        e2_spike = (e2_max / (e2_mean + 1e-3)).clamp(0.0, 10.0)

        zc = 0.5 * (z_blk + z_blk_raw)
        haar_s1 = (zc[:, 1:] - zc[:, :-1]).abs().amax(dim=-1, keepdim=True)
        z_pair = 0.5 * (zc[:, 0:7] + zc[:, 1:8])
        haar_s2 = (z_pair[:, 2:] - z_pair[:, :-2]).abs().amax(dim=-1, keepdim=True)
        haar_s4 = (zc[:, 4:].mean(dim=-1, keepdim=True) - zc[:, :4].mean(dim=-1, keepdim=True)).abs()

        c_mu = c_blk.mean(dim=1, keepdim=True)
        c_disp = torch.sqrt(((c_blk - c_mu) ** 2).mean(dim=1).clamp_min(1e-6))
        cad_disp_mean = c_disp.mean(dim=-1, keepdim=True)
        cad_disp_max = c_disp.amax(dim=-1, keepdim=True)
        cad_burst = (cad_disp_max / (cad_disp_mean + 1e-3)).clamp(0.0, 10.0)
        cd1 = c_blk[:, 1:, :] - c_blk[:, :-1, :]
        cad_d1_max = torch.sqrt((cd1 * cd1).sum(dim=-1).clamp_min(1e-6)).amax(dim=-1, keepdim=True)
        z_blk_max = z_blk.amax(dim=-1, keepdim=True)
        z_blk_spread = (z_blk_max - z_blk.amin(dim=-1, keepdim=True)).clamp(0.0, 20.0)

        blk_mean = b_x.mean(dim=1)
        blk_max = b_x.amax(dim=1)
        cp_feats = torch.cat(
            [
                blk_mean, blk_max,
                d1_mean, d1_max, d1_std, cos_mean, cos_max,
                d2_mean, d2_max,
                haar_s1, haar_s2, haar_s4,
                cad_disp_mean, cad_disp_max, cad_d1_max,
                z_blk_max, z_blk_spread,
                e1_mean, e1_max, e1_spike,
                e2_mean, e2_max, e2_spike,
                had_mean, had_max, cad_burst,
            ],
            dim=-1,
        )
        dz_cp2 = 3.5 * torch.tanh(self.cp_fc2(F.silu(self.cp_fc1(self.cp_ln(cp_feats)))) / 3.5)
        return dz_cp2, z_blk, w_blk, jepa_e1, jepa_e2


class SpanHoloResidualAIHeadV500(nn.Module):
    """AI-only SpanMIL + P1/J_HGH + GTCL + Rank-4 HoloBlockChangepoint zero-init residual head (`G3`)."""

    def __init__(
        self,
        dim: int,
        n_skips: int = 4,
        sub_dim: int = 128,
        span_r: int = 64,
        tok_side_dim: int = 20,
        blk_dim: int = 48,
    ) -> None:
        super().__init__()
        self.n_skips = int(n_skips)
        self.sub_dim = int(sub_dim)
        self.span_r = int(span_r)
        self.skip_w = nn.Parameter(torch.zeros(self.n_skips, dtype=torch.float32))
        self.proj_ai = QLoraLinearV500(dim, self.sub_dim, bias=False, quant_mode="w8")
        self.span_dw1 = QConv1dV500(self.sub_dim, self.sub_dim, kernel_size=7, padding=3, groups=self.sub_dim, bias=False, quant_mode="fp16")
        self.span_dw2 = QConv1dV500(self.sub_dim, self.sub_dim, kernel_size=15, padding=7, groups=self.sub_dim, bias=False, quant_mode="fp16")
        self.span_mix = QLoraLinearV500(self.sub_dim * 2, self.span_r, bias=False, quant_mode="w8")
        self.mil_v = QLoraLinearV500(self.span_r, self.span_r // 2, bias=False, quant_mode="fp16")
        self.mil_u = QLoraLinearV500(self.span_r, self.span_r // 2, bias=False, quant_mode="fp16")
        self.mil_w = QLoraLinearV500(self.span_r // 2, 1, bias=False, quant_mode="fp16")
        self.span_logit = QLoraLinearV500(self.span_r, 1, bias=True, quant_mode="fp16")
        self.event_proj = QLoraLinearV500(self.span_r, 2, bias=True, quant_mode="fp16")
        self.side_proj = QLoraLinearV500(int(tok_side_dim), 32, bias=True, quant_mode="fp16")

        in_d = self.sub_dim * 2 + self.span_r + 32 + 11
        self.out_ln = NoBiasLayerNormV500(in_d, FP16_LN_EPS_TRUNK)
        self.out_fc1 = QLoraLinearV500(in_d, 128, bias=True, quant_mode="w8_cout")
        self.out_fc2 = QLoraLinearV500(128, 2, bias=True, quant_mode="fp16", init_mode="zero")
        self.blk_cp = HoloBlockChangepointV500(span_r=self.span_r, cad_dim=32, k_blocks=8, blk_dim=int(blk_dim))

    def forward(
        self,
        routed_toks: Sequence[torch.Tensor],
        mask_u: torch.Tensor,
        tok_side20: torch.Tensor,
        h_cad: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sw = F.softmax(self.skip_w, dim=0).to(routed_toks[0].dtype)
        h = sw[0] * routed_toks[0]
        for i in range(1, min(self.n_skips, len(routed_toks))):
            h = h + sw[i] * routed_toks[i]
        h = h * mask_u

        u = self.proj_ai(h) * mask_u
        denom = mask_u.sum(dim=1).clamp_min(1.0)
        has_tok = mask_u.sum(dim=1).clamp(0.0, 1.0)
        u_mean = u.sum(dim=1) / denom
        u_max = ((u + (1.0 - mask_u) * FP16_MASK_NEG).amax(dim=1)) * has_tok

        ut = u.transpose(1, 2)
        s1 = self.span_dw1(ut).transpose(1, 2) * mask_u
        s2 = self.span_dw2(ut).transpose(1, 2) * mask_u
        s = F.silu(self.span_mix(torch.cat([s1, s2], dim=-1))) * mask_u

        att_lg = self.mil_w(torch.tanh(self.mil_v(s)) * torch.sigmoid(self.mil_u(s))) + (1.0 - mask_u) * FP16_MASK_NEG
        u_mil = (F.softmax(att_lg, dim=1) * mask_u * s).sum(dim=1)

        z_j = self.span_logit(s).squeeze(-1)
        m1 = mask_u.squeeze(-1)
        tau = 0.8
        zm = (z_j / tau) + (1.0 - m1) * FP16_MASK_NEG
        zmax = zm.amax(dim=1, keepdim=True)
        z_lse = (tau * (zmax + torch.log(((torch.exp(zm - zmax) * m1).sum(dim=1, keepdim=True) / denom).clamp_min(1e-6)))) * has_tok
        z_peak = ((z_j + (1.0 - m1) * FP16_MASK_NEG).amax(dim=1, keepdim=True)) * has_tok
        z_min = ((z_j + (1.0 - m1) * (-FP16_MASK_NEG)).amin(dim=1, keepdim=True)) * has_tok
        z_spread = (z_peak - z_min).clamp(0.0, 20.0) * has_tok

        p_j = 0.92 * torch.sigmoid(z_j) * m1
        log_1mp = (torch.log((1.0 - p_j).clamp_min(1e-5)) * m1).sum(dim=1, keepdim=True)
        denom_pow = torch.exp(0.60 * torch.log(denom.clamp_min(1.0)))
        z_nor = (1.0 - torch.exp(log_1mp / denom_pow)).clamp(1e-5, 1.0 - 1e-5)
        z_nor_lg = torch.log(z_nor / (1.0 - z_nor)) * has_tok

        ev = F.softplus(self.event_proj(s)) * mask_u
        h_ev = ev[:, :, 0] * m1
        g_ev = ev[:, :, 1] * m1
        r_t = (torch.cumsum(m1, dim=1) - 0.5) / denom
        m0 = g_ev.sum(dim=1, keepdim=True)
        mu_r = (g_ev * r_t).sum(dim=1, keepdim=True) / (m0 + 1e-4)
        sig_mid = (g_ev * (r_t - 0.5) * (r_t - 0.5)).sum(dim=1, keepdim=True) / (m0 + 1e-4)
        cum_h = torch.cumsum(h_ev, dim=1)
        tot_h = cum_h[:, -1:]
        pref_h = cum_h - h_ev
        suff_h = (tot_h - cum_h).clamp_min(0.0)
        j_hgh = (4.0 * (g_ev * pref_h * suff_h).sum(dim=1, keepdim=True) / (1e-3 + m0 * tot_h * tot_h)).clamp(0.0, 1.0)

        # Unconditional 2-step zero right-pad guarantees identical PT & ONNX GTCL for ALL L >= 1 (0 If, 0 Cast64!)
        z1_u = u[:, :1, :] * 0.0
        u_p = torch.cat([u, z1_u, z1_u], dim=1)
        z1_m = m1[:, :1] * 0.0
        m1_p = torch.cat([m1, z1_m, z1_m], dim=1)
        du = u_p[:, 1:, :] - u_p[:, :-1, :]
        m_step = m1_p[:, 1:] * m1_p[:, :-1]
        d_cnt = m_step.sum(dim=1, keepdim=True).clamp_min(1.0)
        step_norm = torch.sqrt((du * du).sum(dim=-1).clamp_min(1e-6)) * m_step
        sn_mean = step_norm.sum(dim=1, keepdim=True) / d_cnt
        sn_std = torch.sqrt((((step_norm - sn_mean) ** 2) * m_step).sum(dim=1, keepdim=True) / d_cnt + 1e-6)
        du_n = du / torch.sqrt((du * du).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        m_turn = m_step[:, 1:] * m_step[:, :-1]
        t_cnt = m_turn.sum(dim=1, keepdim=True).clamp_min(1.0)
        turn = (1.0 - (du_n[:, 1:, :] * du_n[:, :-1, :]).sum(dim=-1)) * m_turn
        tn_mean = turn.sum(dim=1, keepdim=True) / t_cnt
        tn_std = torch.sqrt((((turn - tn_mean) ** 2) * m_turn).sum(dim=1, keepdim=True) / t_cnt + 1e-6)

        side_m = (tok_side20.to(u_mean.dtype) * mask_u).sum(dim=1) / denom
        side = F.silu(self.side_proj(side_m))

        feats = torch.cat(
            [u_mean, u_max, u_mil, side, z_lse, z_peak, z_spread, z_nor_lg, mu_r, sig_mid, j_hgh, sn_mean, sn_std, tn_mean, tn_std],
            dim=-1,
        )
        dz_span = self.out_fc2(F.silu(self.out_fc1(self.out_ln(feats)))) * has_tok
        dz_cp, z_blk, w_blk, jepa_e1, jepa_e2 = self.blk_cp(s, h_cad.to(s.dtype), z_j, m1, r_t)
        return dz_span + dz_cp * has_tok, z_j, z_blk, w_blk, jepa_e1, jepa_e2


class SpanHoloResidualPromoHeadV500(nn.Module):
    """Strictly F6-isolated Promo-only SpanMIL zero-init residual head (`G4`, ZERO AI tensors!)."""

    def __init__(
        self,
        dim: int,
        n_skips: int = 12,
        sub_dim: int = 96,
        span_r: int = 48,
        tok_side_dim: int = 20,
    ) -> None:
        super().__init__()
        self.n_skips = int(n_skips)
        self.sub_dim = int(sub_dim)
        self.span_r = int(span_r)
        self.skip_w = nn.Parameter(torch.zeros(self.n_skips, dtype=torch.float32))
        with torch.no_grad():
            if self.n_skips > 0:
                self.skip_w[-1] = 2.4
        self.proj_pr = QLoraLinearV500(dim, self.sub_dim, bias=False, quant_mode="w8")
        self.span_dw1 = QConv1dV500(self.sub_dim, self.sub_dim, kernel_size=5, padding=2, groups=self.sub_dim, bias=False, quant_mode="fp16")
        self.span_dw2 = QConv1dV500(self.sub_dim, self.sub_dim, kernel_size=11, padding=5, groups=self.sub_dim, bias=False, quant_mode="fp16")
        self.span_mix = QLoraLinearV500(self.sub_dim * 2, self.span_r, bias=False, quant_mode="w8")
        self.mil_v = QLoraLinearV500(self.span_r, self.span_r // 2, bias=False, quant_mode="fp16")
        self.mil_u = QLoraLinearV500(self.span_r, self.span_r // 2, bias=False, quant_mode="fp16")
        self.mil_w = QLoraLinearV500(self.span_r // 2, 1, bias=False, quant_mode="fp16")
        self.span_logit = QLoraLinearV500(self.span_r, 1, bias=True, quant_mode="fp16")
        self.side_proj = QLoraLinearV500(int(tok_side_dim), 32, bias=True, quant_mode="fp16")
        in_d = self.sub_dim * 2 + self.span_r + 32 + 3
        self.out_ln = NoBiasLayerNormV500(in_d, FP16_LN_EPS_TRUNK)
        self.out_fc1 = QLoraLinearV500(in_d, 96, bias=True, quant_mode="w8_cout")
        self.out_fc2 = QLoraLinearV500(96, 2, bias=True, quant_mode="fp16", init_mode="zero")

    def forward(
        self,
        all_layer_toks: Sequence[torch.Tensor],
        mask_u: torch.Tensor,
        tok_side20: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = min(self.n_skips, len(all_layer_toks))
        sw = F.softmax(self.skip_w[:n], dim=0).to(all_layer_toks[0].dtype)
        h = sw[0] * all_layer_toks[0]
        for i in range(1, n):
            h = h + sw[i] * all_layer_toks[i]
        h = h * mask_u

        u = self.proj_pr(h) * mask_u
        denom = mask_u.sum(dim=1).clamp_min(1.0)
        has_tok = mask_u.sum(dim=1).clamp(0.0, 1.0)
        u_mean = u.sum(dim=1) / denom
        u_max = ((u + (1.0 - mask_u) * FP16_MASK_NEG).amax(dim=1)) * has_tok

        ut = u.transpose(1, 2)
        s1 = self.span_dw1(ut).transpose(1, 2) * mask_u
        s2 = self.span_dw2(ut).transpose(1, 2) * mask_u
        s = F.silu(self.span_mix(torch.cat([s1, s2], dim=-1))) * mask_u

        att_lg = self.mil_w(torch.tanh(self.mil_v(s)) * torch.sigmoid(self.mil_u(s))) + (1.0 - mask_u) * FP16_MASK_NEG
        u_mil = (F.softmax(att_lg, dim=1) * mask_u * s).sum(dim=1)

        z_j = self.span_logit(s).squeeze(-1)
        m1 = mask_u.squeeze(-1)
        tau = 0.8
        zm = (z_j / tau) + (1.0 - m1) * FP16_MASK_NEG
        zmax = zm.amax(dim=1, keepdim=True)
        z_lse = (tau * (zmax + torch.log(((torch.exp(zm - zmax) * m1).sum(dim=1, keepdim=True) / denom).clamp_min(1e-6)))) * has_tok
        z_peak = ((z_j + (1.0 - m1) * FP16_MASK_NEG).amax(dim=1, keepdim=True)) * has_tok
        z_min = ((z_j + (1.0 - m1) * (-FP16_MASK_NEG)).amin(dim=1, keepdim=True)) * has_tok
        z_spread = (z_peak - z_min).clamp(0.0, 20.0) * has_tok

        side_m = (tok_side20.to(u_mean.dtype) * mask_u).sum(dim=1) / denom
        side = F.silu(self.side_proj(side_m))

        feats = torch.cat([u_mean, u_max, u_mil, side, z_lse, z_peak, z_spread], dim=-1)
        dz_pr = self.out_fc2(F.silu(self.out_fc1(self.out_ln(feats)))) * has_tok
        return dz_pr, z_j


class PreLnMmBertBackboneV500(nn.Module):
    """Block 1: mmBERT-12L (`6:6 MHA`, `ffn=1152`) + word_emb_a + ZCA + isolated dual heads."""

    def __init__(self, cfg: V500OmniConfig, engram: Engram4H16382V500) -> None:
        super().__init__()
        self.cfg = cfg
        self.dim = int(cfg.dim)
        self.n_layers = int(cfg.text_n_layers)
        self.skip_layers = tuple(int(i) for i in cfg.text_skip_layers)
        self.tier1_layers = int(cfg.text_tier1_layers)
        self._tensorleap_mode = str(cfg.tensorleap_mode)

        self.word_emb_a = QEmbeddingV500(cfg.vocab_size, cfg.emb_dim, padding_idx=0, quant_mode="fp16")
        self.word_proj = QLoraLinearV500(cfg.emb_dim, self.dim, bias=False, quant_mode="fp16")
        self.tok_side_norm = NoBiasLayerNormV500(cfg.tok_side_dim, FP16_LN_EPS_TRUNK)
        self.tok_side_fc1 = QLoraLinearV500(cfg.tok_side_dim, 64, bias=True, quant_mode="fp16")
        self.tok_side_fc2 = QLoraLinearV500(64, self.dim, bias=True, quant_mode="fp16", init_mode="zero")
        self.engram_ref = [engram]  # non-module ref to avoid duplicate state_dict keys

        # Frozen ZCA whitening pack stored in Block 1 (42.75 KiB FP16 at full scale)
        self.register_buffer("zca_w", torch.eye(cfg.emb_dim, dtype=torch.float32))
        self.register_buffer("zca_mu", torch.zeros(cfg.emb_dim, dtype=torch.float32))
        self.register_buffer("zca_inv_norm_white", torch.ones(cfg.cjk_vocab_end, dtype=torch.float32))

        anchors = cfg.text_vres_anchors
        swas = cfg.text_swa_window_radius
        self.blocks = nn.ModuleList([
            PreLnTransformerBlockV500(
                self.dim,
                cfg.text_n_heads,
                cfg.text_n_kv_heads,
                cfg.text_ffn_dim,
                l0_identity=(i == 0),
                vres_anchor=anchors[i] if i < len(anchors) else None,
                g1_init_bias=cfg.g1_init_bias,
                geglu_clamp_abs=cfg.geglu_clamp_abs,
                canon_k=0,
                swa_window_radius=swas[i] if i < len(swas) else -1,
            )
            for i in range(self.n_layers)
        ])
        self.swa_window_radius = tuple(int(b.swa_window_radius) for b in self.blocks)
        self.final_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)

        # Physically isolated dual 3-class subtrees (F6_u32_xor === 0!)
        # Exact Peak attribute paths preserved for 0.000000 Step-0 warm-start & preflight:560!
        self.ai_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.ai_fc = QLoraLinearV500(self.dim, self.dim // 2, bias=True, quant_mode="w8_cout")
        self.ai_cls3 = QLoraLinearV500(self.dim // 2, 3, bias=True, quant_mode="fp16")
        self.ai_depth_router = Dynamic12LDepthRouterV500(n_layers=self.n_layers, tok_side_dim=cfg.tok_side_dim)
        self.ai_cadence = HoloCadence1DStreamV500(in_dim=cfg.tok_side_dim, hid=32)
        self.ai_span_holo = SpanHoloResidualAIHeadV500(
            dim=self.dim,
            n_skips=4,
            sub_dim=int(getattr(cfg, "ai_span_sub_dim", min(128, self.dim))),
            span_r=int(getattr(cfg, "ai_span_r", min(64, self.dim))),
            tok_side_dim=cfg.tok_side_dim,
            blk_dim=int(getattr(cfg, "ai_blk_dim", min(48, max(16, self.dim // 2)))),
        )
        self.ai_raid32 = QLoraLinearV500(self.dim // 2, 32, bias=False, quant_mode="fp16")

        self.pr_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.pr_fc = QLoraLinearV500(self.dim, self.dim // 2, bias=True, quant_mode="w8_cout")
        self.pr_cls3 = QLoraLinearV500(self.dim // 2, 3, bias=True, quant_mode="fp16")
        self.pr_span_holo = SpanHoloResidualPromoHeadV500(
            dim=self.dim,
            n_skips=self.n_layers,
            sub_dim=int(getattr(cfg, "pr_span_sub_dim", min(96, self.dim))),
            span_r=int(getattr(cfg, "pr_span_r", min(48, self.dim))),
            tok_side_dim=cfg.tok_side_dim,
        )

        hd = self.dim // int(cfg.text_n_heads)
        rope_len = max(int(cfg.max_pos), 3072)
        cos_t, sin_t = _build_rope_tables(rope_len, hd, cfg.rope_theta)
        self.register_buffer("rope_cos", cos_t, persistent=False)
        self.register_buffer("rope_sin", sin_t, persistent=False)
        self.register_buffer("pos_idx_buf", torch.arange(rope_len, dtype=torch.float32), persistent=False)

    def _embed_tokens(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
        tok_side20: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m_tok = attn_mask.to(self.word_proj.weight.dtype).unsqueeze(-1)
        x = _pf_ln_v500(self.word_proj(self.word_emb_a(token_ids)), FP16_LN_EPS_TRUNK) * m_tok
        if tok_side20 is not None:
            ts = tok_side20.to(x.dtype)
            x = (x + self.tok_side_fc2(F.silu(self.tok_side_fc1(self.tok_side_norm(ts))))) * m_tok
        if eg_ids is not None:
            eg_in = eg_ids
            eg_drop_p = float(getattr(self, "engram_drop_p", 0.25))
            if self.training and eg_drop_p > 0.0:
                # Token-level 4-head Engram dropout -> masks all 4 heads to row 0 (exact +0.0f)
                drop_m = torch.rand((eg_in.shape[0], 1, eg_in.shape[2]), device=eg_in.device) < eg_drop_p
                eg_in = eg_in.masked_fill(drop_m, 0)
            x = (x + self.engram_ref[0](x, eg_in, attn_mask)) * m_tok
        return _pf_ln_v500(x, FP16_LN_EPS_TRUNK) * m_tok

    @torch.no_grad()
    def measure_collapse_diag(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
        tok_side20: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Measure Layer-0 attention entropy ratio and L0/L1/L11 inter-token cosine diversity (anti-collapse canary)."""
        was_tr = self.training
        self.eval()
        try:
            b, l = token_ids.shape
            dev = token_ids.device
            x0 = self._embed_tokens(token_ids, attn_mask, eg_ids, tok_side20)
            m_b = attn_mask > 0.5
            x0_v = x0[m_b].float()
            std_x0 = float(x0_v.std().item()) if x0_v.numel() > 1 else 0.0
            cos_t = self.rope_cos[:, :, :l, :].to(dev, dtype=x0.dtype)
            sin_t = self.rope_sin[:, :, :l, :].to(dev, dtype=x0.dtype)

            # Layer-0 attention entropy ratio (H / ln(L_valid); 1.0 = uniform bag-of-words collapse!)
            b0 = self.blocks[0]
            h0 = b0.ln1(x0) * attn_mask.to(x0.dtype).unsqueeze(-1)
            q0 = b0.q_proj(h0).reshape(b, l, b0.n_heads, b0.head_dim).transpose(1, 2)
            k0 = b0.k_proj(h0).reshape(b, l, b0.n_kv_heads, b0.head_dim).transpose(1, 2)
            q0 = _apply_rope_4d(q0, cos_t, sin_t)
            k0 = _apply_rope_4d(k0, cos_t, sin_t)
            if b0.n_kv_heads != b0.n_heads:
                rep_k = b0.n_heads // b0.n_kv_heads
                k0 = k0.unsqueeze(2).expand(b, b0.n_kv_heads, rep_k, l, b0.head_dim).reshape(b, b0.n_heads, l, b0.head_dim)
            scores0 = torch.matmul(q0.float(), k0.float().transpose(-2, -1)) / math.sqrt(float(b0.head_dim))
            add_m0 = (1.0 - attn_mask.float()).unsqueeze(1).unsqueeze(2) * float(FP16_MASK_NEG)
            if b0.swa_window_radius > 0:
                pos_f0 = self.pos_idx_buf[:l].to(dev, dtype=torch.float32)
                dist_f0 = (pos_f0.unsqueeze(0) - pos_f0.unsqueeze(1)).abs()
                add_m0 = add_m0 + (dist_f0 > float(b0.swa_window_radius)).float().unsqueeze(0).unsqueeze(0) * float(FP16_MASK_NEG)
            p0 = F.softmax(scores0 + add_m0, dim=-1).clamp_min(1e-9)
            ent_ratios: List[float] = []
            for bi in range(b):
                vl = int(m_b[bi].sum().item())
                if vl >= 4:
                    p_bi = p0[bi, :, :vl, :vl]
                    h_bi = -(p_bi * p_bi.log()).sum(dim=-1).mean().item()
                    ent_ratios.append(h_bi / max(1e-6, math.log(float(vl))))
            l0_ent_ratio = float(sum(ent_ratios) / len(ent_ratios)) if ent_ratios else 0.0

            def _pair_cos(h_t: torch.Tensor) -> float:
                vals: List[float] = []
                for bi in range(b):
                    vl = int(m_b[bi].sum().item())
                    if vl >= 4:
                        u = F.normalize(h_t[bi, :vl].float(), dim=-1, eps=1e-6)
                        cmat = u @ u.T
                        vals.append(float((cmat.sum().item() - float(vl)) / max(1.0, float(vl * (vl - 1)))))
                return float(sum(vals) / len(vals)) if vals else 0.0

            _h_last, skips_d, _h_t1 = self.forward_blocks(x0, attn_mask, mode="off")
            cos_l0 = _pair_cos(skips_d[0]) if len(skips_d) >= 1 else 0.0
            cos_l1 = _pair_cos(skips_d[1]) if len(skips_d) >= 2 else cos_l0
            h_end = skips_d[-1] if skips_d else _h_last
            cos_l11 = _pair_cos(h_end)
            xl_v = h_end[m_b].float()
            std_l11 = float(xl_v.std().item()) if xl_v.numel() > 1 else 0.0
            return {
                "std_x0": round(std_x0, 4),
                "l0_ent_ratio": round(l0_ent_ratio, 4),
                "cos_l0": round(cos_l0, 4),
                "cos_l1": round(cos_l1, 4),
                "cos_l11": round(cos_l11, 4),
                "std_l11": round(std_l11, 4),
            }
        finally:
            if was_tr:
                self.train()

    def _has_attached_lora(self) -> bool:
        for blk in self.blocks:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                sub = getattr(blk, nm, None)
                if isinstance(sub, QLoraLinearV500) and sub.lora_a is not None and sub.lora_b is not None:
                    return True
        return False

    def set_omni_lora_enabled(self, enabled: bool) -> int:
        n_set = 0
        flag = bool(enabled)
        for blk in self.blocks[self.tier1_layers :]:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                sub = getattr(blk, nm, None)
                if isinstance(sub, QLoraLinearV500):
                    sub.lora_enabled = flag
                    n_set += 1
        return n_set

    def _make_base_only_proxy(self) -> Any:
        class _BaseLinProxy:
            def __init__(self, mod: QLoraLinearV500) -> None:
                self.weight = mod.weight
                self.bias = mod.bias
                self.quant_mode = mod.quant_mode
                self.qat_active = mod.qat_active
                self.gs = mod.gs
                self.any4_lut = getattr(mod, "any4_lut", None)
                self._eff_weight = mod._eff_weight
                self.base_frozen = False
                self.lora_a = None
                self.lora_b = None
                self.w_base_deq_f32 = None
                self.w_eff_f32 = None
                self.w_eff = None

        class _BaseBlkProxy:
            def __init__(self, blk: PreLnTransformerBlockV500) -> None:
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                    sub = getattr(blk, nm)
                    setattr(self, nm, _BaseLinProxy(sub) if isinstance(sub, QLoraLinearV500) else sub)
                for nm in ("ln1", "ln2", "attn_sub_ln", "ffn_sub_ln", "q_norm", "k_norm", "conv_pre_attn", "conv_pre_ffn", "headwise_gate", "vres_logit"):
                    setattr(self, nm, getattr(blk, nm, None))
                self.swa_window_radius = int(blk.swa_window_radius)

        class _BaseBbProxy:
            def __init__(self, bb: "PreLnMmBertBackboneV500") -> None:
                self.blocks = [_BaseBlkProxy(b) for b in bb.blocks]
                self.skip_layers = bb.skip_layers
                self.tier1_layers = bb.tier1_layers
                self.swa_window_radius = tuple(int(b.swa_window_radius) for b in bb.blocks)

        return _BaseBbProxy(self)

    def forward_blocks(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        mode: str = "auto",
        bwd_start_layer: int = 0,
        base_frozen: bool = False,
        recompute_ffn_up: bool = False,
        use_lora: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        tl_mode = self._tensorleap_mode if mode == "auto" else str(mode)
        if (
            tl_mode != "off"
            and (not use_lora)
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
            and self.dim == 384
            and self.n_layers == 12
        ):
            tl_target: Any = self._make_base_only_proxy() if self._has_attached_lora() else self
            tl_res = _tl.run_tensorleap_preln_backbone(
                tl_target,
                x,
                attn_mask,
                mode=tl_mode,
                preset="mmbert_12l",
                base_frozen=base_frozen,
                bwd_start_layer=bwd_start_layer,
                forbid_sub8=True,
                recompute_ffn_up=recompute_ffn_up,
                config_overrides={"swa_window_radius": tuple(int(b.swa_window_radius) for b in self.blocks)},
            )
            if tl_res is not None:
                m_tok_tl = attn_mask.to(tl_res[0].dtype).unsqueeze(-1)
                return self.final_norm(tl_res[0]) * m_tok_tl, tl_res[1], tl_res[2]

        B, L, _ = x.shape
        m_tok = attn_mask.to(x.dtype).unsqueeze(-1)
        base_bias = (1.0 - attn_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * FP16_MASK_NEG
        cos = self.rope_cos[:, :, :L, :]
        sin = self.rope_sin[:, :, :L, :]
        skip_set = set(self.skip_layers)
        t1_idx = self.tier1_layers - 1

        # Precompute SWA distance mask once via prebuilt FP32 buffer (0 Range, 0 Cast(INT64), exact for any L)
        pos_f = self.pos_idx_buf[:L].to(x.dtype)
        dist_f = (pos_f.unsqueeze(0) - pos_f.unsqueeze(1)).abs()
        swa_bias_cache: Dict[int, torch.Tensor] = {}

        h = x
        skip_toks: List[torch.Tensor] = []
        h_t1: Optional[torch.Tensor] = None
        v_cache: Dict[int, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
            if blk.swa_window_radius > 0:
                rad = int(blk.swa_window_radius)
                swa_bad = swa_bias_cache.get(rad)
                if swa_bad is None:
                    swa_bad = (dist_f > float(rad)).to(x.dtype).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
                    swa_bias_cache[rad] = swa_bad
                bias_i = base_bias + swa_bad
            else:
                bias_i = base_bias
            h, v_raw = blk(h, m_tok, bias_i, cos, sin, v_anchor=v_anc, use_lora=use_lora)
            v_cache[i] = v_raw
            if i == t1_idx:
                h_t1 = h
            if i in skip_set:
                skip_toks.append(h)
        h_last = self.final_norm(h) * m_tok
        return h_last, skip_toks, h_t1

    def forward_upper_l6_l11(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        pos_ticks: Optional[torch.Tensor] = None,
        pos_origin: Optional[torch.Tensor] = None,
        is_live: bool = False,
        live_flag: Optional[torch.Tensor] = None,
        use_lora: bool = True,
        rope_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute upper L6..L11 layers with isolated Omni-LoRA & window-relative 50Hz RoPE."""
        B, L, _ = x.shape
        dt = x.dtype
        m_tok = attn_mask.to(dt).unsqueeze(-1)
        base_bias = (1.0 - attn_mask.to(dt)).unsqueeze(1).unsqueeze(2) * FP16_MASK_NEG
        if live_flag is not None or is_live:
            if pos_ticks is not None:
                pt = pos_ticks.to(torch.float32)
                live_bad = (pt.unsqueeze(1) > pt.unsqueeze(2)).to(dt).unsqueeze(1) * FP16_MASK_NEG
            else:
                idx = self.pos_idx_buf[:L]
                live_bad = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(dt).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
            if live_flag is not None:
                live_bad = live_bad * live_flag.to(dt).reshape(1, 1, 1, 1)
            base_bias = base_bias + live_bad

        if pos_ticks is not None:
            rope_max = int(self.rope_cos.shape[2]) - 1
            pt_f = pos_ticks.to(torch.float32)
            orig_f = pos_origin.to(torch.float32) if pos_origin is not None else pt_f[:, :1]
            if orig_f.ndim == 1:
                orig_f = orig_f.unsqueeze(1)
            p_idx = (pt_f - orig_f).clamp(0.0, float(rope_max)).to(torch.int32)
            c_base = F.embedding(p_idx, self.rope_cos[0, 0]).unsqueeze(1).to(dt)
            s_base = F.embedding(p_idx, self.rope_sin[0, 0]).unsqueeze(1).to(dt)
        else:
            c_base = self.rope_cos[:, :, :L, :].to(dt)
            s_base = self.rope_sin[:, :, :L, :].to(dt)
        if rope_mask is not None:
            rm = rope_mask.to(dt).unsqueeze(1).unsqueeze(-1)
            cos = 1.0 + rm * (c_base - 1.0)
            sin = rm * s_base
        else:
            cos, sin = c_base, s_base

        # Self-contained upper seam: L6 has no anchor from L0..L5; produces anchor for L7..L11
        h = x * m_tok
        v_cache: Dict[int, torch.Tensor] = {}
        for i in range(self.tier1_layers, self.n_layers):
            blk = self.blocks[i]
            v_anc = v_cache.get(blk.vres_anchor) if (blk.vres_anchor is not None and blk.vres_anchor >= self.tier1_layers) else None
            h, v_raw = blk(h, m_tok, base_bias, cos, sin, v_anchor=v_anc, use_lora=use_lora)
            v_cache[i] = v_raw
        return self.final_norm(h) * m_tok

    def forward_page_l05(
        self,
        page_input_ids: torch.Tensor,
        page_attn_mask: torch.Tensor,
        page_engram_ids: Optional[torch.Tensor] = None,
        page_tok_side20: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run frozen L0..L5 prefix once per video to produce H_txt^(6) for Omni fusion."""
        x = self._embed_tokens(page_input_ids, page_attn_mask, page_engram_ids, page_tok_side20)
        B, L, _ = x.shape
        m_tok = page_attn_mask.to(x.dtype).unsqueeze(-1)
        bias = (1.0 - page_attn_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * FP16_MASK_NEG
        cos = self.rope_cos[:, :, :L, :]
        sin = self.rope_sin[:, :, :L, :]
        pos_f = self.pos_idx_buf[:L].to(x.dtype)
        dist_f = (pos_f.unsqueeze(0) - pos_f.unsqueeze(1)).abs()
        swa_bias_cache: Dict[int, torch.Tensor] = {}
        h = x
        v_cache: Dict[int, torch.Tensor] = {}
        stop = min(self.tier1_layers, self.n_layers)
        for i in range(stop):
            blk = self.blocks[i]
            v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
            if blk.swa_window_radius > 0:
                rad = int(blk.swa_window_radius)
                swa_bad = swa_bias_cache.get(rad)
                if swa_bad is None:
                    swa_bad = (dist_f > float(rad)).to(x.dtype).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
                    swa_bias_cache[rad] = swa_bad
                bias_i = bias + swa_bad
            else:
                bias_i = bias
            h, v_raw = blk(h, m_tok, bias_i, cos, sin, v_anchor=v_anc, use_lora=False)
            v_cache[i] = v_raw
        return h

    def forward_readouts(
        self,
        h_last: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        skip_toks: Optional[Sequence[torch.Tensor]] = None,
        tok_side20: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        return_span_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        m = attn_mask.to(h_last.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        # Base masked pooling path (exact Peak v5.0.0 warm-start continuity)
        h_last_pool = (h_last * m).sum(dim=1) / denom
        u_ai = F.silu(self.ai_fc((self.ai_norm(h_last) * m).sum(dim=1) / denom))
        z_ai3 = self.ai_cls3(u_ai)
        e_raid32 = F.normalize(self.ai_raid32(u_ai).float(), dim=-1, eps=1e-6)

        u_pr = F.silu(self.pr_fc((self.pr_norm(h_last) * m).sum(dim=1) / denom))
        z_pr3 = self.pr_cls3(u_pr)

        all_toks: List[torch.Tensor] = (
            list(skip_toks)
            if (skip_toks is not None and len(skip_toks) == self.n_layers)
            else [h_last for _ in range(self.n_layers)]
        )
        ts20 = (
            tok_side20.to(h_last.dtype)
            if tok_side20 is not None
            else h_last.new_zeros((h_last.shape[0], h_last.shape[1], int(self.cfg.tok_side_dim)))
        )

        # AI-only SpanMIL + Dynamic 12L Depth Router + Cadence1D + Rank-4 HoloBlockChangepoint (G3)
        routed_ai = self.ai_depth_router(all_toks, m, ts20)
        h_cad = self.ai_cadence(ts20, m)
        d_ai, z_span_ai, z_blk, w_blk, jepa_e1, jepa_e2 = self.ai_span_holo(routed_ai, m, ts20, h_cad)
        z_ai3_s = torch.cat([z_ai3[:, :1], z_ai3[:, 1:] + d_ai], dim=-1)

        # Strictly F6-isolated Promo-only SpanMIL (G4, ZERO AI tensors!)
        d_pr, z_span_pr = self.pr_span_holo(all_toks, m, ts20)
        z_pr3_s = torch.cat([z_pr3[:, :1], z_pr3[:, 1:] + d_pr], dim=-1)

        inv_t = 1.0 / max(float(temperature), 0.1)
        ln2 = math.log(2.0)
        z_ai = torch.logsumexp(z_ai3_s.float()[:, 1:] * inv_t, dim=-1) - z_ai3_s.float()[:, 0] * inv_t - ln2
        z_pr = torch.logsumexp(z_pr3_s.float()[:, 1:] * inv_t, dim=-1) - z_pr3_s.float()[:, 0] * inv_t - ln2
        out: Dict[str, torch.Tensor] = {
            "logit_ai_3": _canon_zero(z_ai3_s),
            "logit_pr_3": _canon_zero(z_pr3_s),
            "z_ai": _canon_zero(z_ai),
            "z_pr": _canon_zero(z_pr),
            "e_raid32": _canon_zero(e_raid32),
        }
        if return_span_aux:
            out["z_span"] = _canon_zero(z_span_ai)
            out["z_blk"] = _canon_zero(z_blk)
            out["w_blk"] = w_blk
            out["jepa_e1"] = jepa_e1
            out["jepa_e2"] = jepa_e2
            out["z_pr_span"] = _canon_zero(z_span_pr)
            out["h_last_pool"] = h_last_pool
            out["u_ai"] = u_ai
            out["u_pr"] = u_pr
            out["h_t1_pool"] = (all_toks[min(self.tier1_layers - 1, len(all_toks) - 1)] * m).sum(dim=1) / denom
        return out


# ---------------------------------------------------------------------------
# 5. Block 2: ZipS16 Dual Audio Encoder (Strict Causal, 5,377-Logit Soft-CTC)
# ---------------------------------------------------------------------------

class CausalZipBlockV500(nn.Module):
    """Chunk-causal Conformer block (W=chunk_w, P=past_chunks) w/ G1 & ResFormer."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dim: int,
        conv_k: int,
        layer_idx: int,
        has_vres: bool,
        g1_init_bias: float = 2.2,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = self.dim // self.n_heads
        self.conv_k = int(conv_k)
        self.ln1 = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.q_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8")
        self.k_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8")
        self.v_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8")
        self.o_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8")
        self.attn_sub_ln = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_SUBLN)
        self.headwise_gate = HeadwiseGateV500(self.dim, self.n_heads, init_bias=g1_init_bias)
        self.conv_ln = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.dw_conv = QConv1dV500(self.dim, self.dim, kernel_size=self.conv_k, groups=self.dim, bias=False, quant_mode="fp16")
        self.pw_conv = QConv1dV500(self.dim, self.dim, kernel_size=1, bias=False, quant_mode="w8_cout")
        self.ln2 = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.ffn_up = QLoraLinearV500(self.dim, 2 * ffn_dim, bias=False, quant_mode="w8")
        self.ffn_act = GeGluClampedV500(3.9)
        self.ffn_sub_ln = NoBiasLayerNormV500(ffn_dim, FP16_LN_EPS_SUBLN)
        self.ffn_down = QLoraLinearV500(ffn_dim, self.dim, bias=False, quant_mode="w8")
        if has_vres:
            self.vres_logit: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.n_kv_heads,), -3.0 - 0.05 * float(layer_idx), dtype=torch.float32)
            )
        else:
            self.register_parameter("vres_logit", None)

    def forward(
        self,
        x: torch.Tensor,
        causal_bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h1 = self.ln1(x)
        q = _apply_rope_4d(self.q_proj(h1).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope_4d(self.k_proj(h1).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v_raw = self.v_proj(h1).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.vres_logit is not None and v_anchor is not None:
            lam = torch.sigmoid(self.vres_logit.float()).to(v_raw.dtype).view(1, self.n_kv_heads, 1, 1)
            v = (1.0 - lam) * v_raw + lam * v_anchor
        else:
            v = v_raw
        ao = _sdpa_gqa_4d(q, k, v, attn_bias=causal_bias, n_kv_heads=self.n_kv_heads)
        gate = self.headwise_gate(h1).transpose(1, 2).unsqueeze(-1)
        ao = (ao * gate).transpose(1, 2).reshape(B, T, self.dim)
        x = x + self.o_proj(self.attn_sub_ln(ao))

        hc = self.conv_ln(x).transpose(1, 2)
        hc_pad = _left_zero_pad_3d(hc, self.conv_k - 1)
        x = x + self.pw_conv(F.silu(self.dw_conv(hc_pad))).transpose(1, 2)

        h2 = self.ln2(x)
        x = x + self.ffn_down(self.ffn_sub_ln(self.ffn_act(self.ffn_up(h2))))
        return x, v_raw


class ZipS16DualAudioV500(nn.Module):
    """Block 2: Causal ZipS16 Dual Audio + 5,377-logit Soft-CTC + Pre-L6_Aud."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.dim = int(cfg.audio_dim)
        self.out_dim = int(cfg.dim)
        self.cjk_end = int(cfg.cjk_vocab_end)
        self.ctc_logits = int(cfg.ctc_logits)  # 5,377 = 5,376 Han + 1 <blank>
        self.chunk_w = int(cfg.audio_chunk_w)
        self.past_chunks = int(cfg.audio_past_chunks)
        self.max_window = self.chunk_w * (self.past_chunks + 1)

        # Left-causal 8x mel subsampling (100Hz -> 12.5Hz)
        self.sub1_dw = QConv1dV500(cfg.n_mels, cfg.n_mels, kernel_size=3, stride=2, groups=cfg.n_mels, bias=False, quant_mode="fp16")
        self.sub1_pw = QConv1dV500(cfg.n_mels, self.dim, kernel_size=1, bias=True, quant_mode="w8_cout")
        self.sub2_dw = QConv1dV500(self.dim, self.dim, kernel_size=3, stride=2, groups=self.dim, bias=False, quant_mode="fp16")
        self.sub2_pw = QConv1dV500(self.dim, self.dim, kernel_size=1, bias=True, quant_mode="w8_cout")
        self.sub3_dw = QConv1dV500(self.dim, self.dim, kernel_size=3, stride=2, groups=self.dim, bias=False, quant_mode="fp16")
        self.sub3_pw = QConv1dV500(self.dim, self.dim, kernel_size=1, bias=True, quant_mode="w8_cout")

        # 5,377-logit student Soft-CTC head (0..5375 Han + 5376 <blank>; 0 OOB!)
        self.ctc_bot = QLoraLinearV500(self.dim, int(cfg.emb_dim), bias=False, quant_mode="fp16")
        self.ctc_han_proj = QLoraLinearV500(int(cfg.emb_dim), self.cjk_end, bias=False, quant_mode="fp16")
        self.ctc_blank_proj = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.vad_head = nn.Sequential(
            QLoraLinearV500(self.dim, 32, bias=True, quant_mode="fp16"),
            nn.SiLU(),
            QLoraLinearV500(32, 3, bias=True, quant_mode="fp16"),
        )

        # Downsample 2x (12.5Hz -> 6.25Hz) into causal Conformer stack
        self.down2_dw = QConv1dV500(self.dim, self.dim, kernel_size=3, stride=2, groups=self.dim, bias=False, quant_mode="fp16")
        self.down2_pw = QConv1dV500(self.dim, self.dim, kernel_size=1, bias=True, quant_mode="w8_cout")
        self.blocks = nn.ModuleList([
            CausalZipBlockV500(
                self.dim,
                cfg.audio_n_heads,
                cfg.audio_n_kv_heads,
                cfg.audio_ffn_dim,
                cfg.audio_conv_k,
                layer_idx=i,
                has_vres=(i > 0),
                g1_init_bias=cfg.g1_init_bias,
            )
            for i in range(int(cfg.audio_n_layers))
        ])
        self.final_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.pair_proj = QLoraLinearV500(self.dim * 2, self.out_dim, bias=False, quant_mode="w8")
        self.pre_l6_aud = QConv1dV500(self.out_dim, self.out_dim, kernel_size=5, groups=self.out_dim, bias=False, quant_mode="fp16")
        self.pre_l6_aud_pw = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8", init_mode="zero")
        # Pure PRE-fusion audio CBM tap (R02..R03, zero Vision/Page crosstalk!)
        self.pre_cbm_aud2 = QLoraLinearV500(self.out_dim, 2, bias=True, quant_mode="fp16")

        hd = self.dim // int(cfg.audio_n_heads)
        cos_a, sin_a = _build_rope_tables(1024, hd, float(cfg.rope_theta_local))
        self.register_buffer("rope_cos", cos_a, persistent=False)
        self.register_buffer("rope_sin", sin_a, persistent=False)
        self.register_buffer("t_idx_buf", torch.arange(1024, dtype=torch.float32), persistent=False)
        emb_d = int(cfg.emb_dim)
        self.register_buffer("zca_w", torch.eye(emb_d, dtype=torch.float32))
        self.register_buffer("zca_mu", torch.zeros(emb_d, dtype=torch.float32))
        self.register_buffer("zca_inv_norm_white", torch.ones(self.cjk_end, dtype=torch.float32))
        self.register_buffer("zca_active", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ctc_prefix_mask", _build_ctc_prefix_mask(self.cjk_end), persistent=False)

    def _causal_sub(self, x: torch.Tensor, dw: QConv1dV500, pw: QConv1dV500) -> torch.Tensor:
        xp = _left_zero_pad_3d(x, 2)
        return F.silu(pw(dw(xp)))

    def forward(
        self,
        mel: torch.Tensor,
        mel_mask: Optional[torch.Tensor] = None,
        *,
        ring_state: Optional[torch.Tensor] = None,
        tie_word_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # mel: [B, T_mel, n_mels]
        x = mel.transpose(1, 2)
        x = self._causal_sub(x, self.sub1_dw, self.sub1_pw)
        x = self._causal_sub(x, self.sub2_dw, self.sub2_pw)
        x12 = self._causal_sub(x, self.sub3_dw, self.sub3_pw).transpose(1, 2)  # [B, T12, dim]
        B, T12, _ = x12.shape

        # 5,377-logit student Soft-CTC (0..5375 Han + 5376 <blank>)
        z_bot = self.ctc_bot(x12)
        if tie_word_emb is not None and tie_word_emb.shape[0] >= self.cjk_end:
            zn = F.normalize(z_bot.float(), dim=-1, eps=1e-6)
            en = _whiten_tie_emb(tie_word_emb, self.cjk_end, self.zca_w, self.zca_mu, self.zca_inv_norm_white, self.zca_active)
            han_logits = (torch.matmul(zn, en.transpose(0, 1)) * 5.0).to(x12.dtype)
        else:
            han_logits = self.ctc_han_proj(z_bot)
        han_logits = han_logits + self.ctc_prefix_mask.to(han_logits.dtype)
        blk_logits = self.ctc_blank_proj(x12)
        ctc_logits_12hz = torch.cat([han_logits, blk_logits], dim=-1)  # [B, T12, cjk_end + 1]
        vad_logits_12hz = self.vad_head(x12)

        x6 = self._causal_sub(x12.transpose(1, 2), self.down2_dw, self.down2_pw).transpose(1, 2)
        T6 = x6.shape[1]
        t_idx = self.t_idx_buf[:T6]
        diff = t_idx.unsqueeze(0) - t_idx.unsqueeze(1)  # j - i
        # Strictly causal + bounded past chunk horizon (0 future peek!)
        allowed = (diff <= 0) & (diff >= -(self.max_window - 1))
        causal_bias = (1.0 - allowed.to(x6.dtype)).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
        cos = self.rope_cos[:, :, :T6, :]
        sin = self.rope_sin[:, :, :T6, :]

        h = x6
        v0: Optional[torch.Tensor] = None
        for i, blk in enumerate(self.blocks):
            h, v_raw = blk(h, causal_bias, cos, sin, v_anchor=v0)
            if i == 0:
                v0 = v_raw
        h = self.final_norm(h)

        # Branchless ordered-pair 3.125Hz packing (bit-exact for even & odd T6, 0 If/Mod/Pad/Cast(INT64))
        h_pair = torch.cat(
            [h[:, 0::2, :], torch.cat([h, h[:, :1, :] * 0.0], dim=1)[:, 1::2, :]],
            dim=-1,
        )
        h_q = self.pair_proj(h_pair)

        # Strict causal Pre-L6_Aud (pad=(4, 0); optional ring_state [B, out_dim, 4])
        ht = h_q.transpose(1, 2)
        if ring_state is not None:
            ht_cat = torch.cat([ring_state.to(ht.dtype), ht], dim=-1)
        else:
            ht_cat = _left_zero_pad_3d(ht, 4)
        aud_tok = h_q + self.pre_l6_aud_pw(self.pre_l6_aud(ht_cat).transpose(1, 2))
        next_ring = ht_cat[:, :, -4:]

        if mel_mask is not None:
            # Exact stride-32 downsampling matching 5x ceil(L/2) = ceil(T_mel/32) === T3 (0 drift, 0 If/Pad)
            mm = mel_mask.to(aud_tok.dtype).unsqueeze(1)
            z1 = mm[:, :, :1] * 0.0
            z4 = torch.cat([z1, z1, z1, z1], dim=-1)
            z16 = torch.cat([z4, z4, z4, z4], dim=-1)
            mm_pad = torch.cat([mm, z16, z4, z4, z4, z1, z1, z1], dim=-1)
            aud_mask = (F.avg_pool1d(mm_pad, kernel_size=32, stride=32).squeeze(1) > 0.01).to(aud_tok.dtype)
        else:
            aud_mask = (aud_tok[:, :, 0] * 0.0) + 1.0

        am = aud_mask.unsqueeze(-1)
        aud_pool = (aud_tok * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
        cbm_aud2 = self.pre_cbm_aud2(aud_pool)  # Strictly pre-fusion R02..R03!
        return {
            "aud_tok": aud_tok * am,
            "aud_mask": aud_mask,
            "ctc_logits_12hz": ctc_logits_12hz,
            "vad_logits_12hz": vad_logits_12hz,
            "cbm_aud2": _canon_zero(cbm_aud2),
            "pre_l6_ring": next_ring,
        }


# ---------------------------------------------------------------------------
# 6. Block 4: FastViTHD-V6 DeepS3-S2D (QARepVGG, Strict-4D, S-SVVP K=8 H=3)
# ---------------------------------------------------------------------------

class QARepVggBlockV500(nn.Module):
    """Multi-branch RepMixer (DW kxk FP16 + 1x1 + 3x3 + id) w/ single post-add BN."""

    def __init__(self, channels: int, mlp_ratio: float = 2.0, dw_k: int = 5) -> None:
        super().__init__()
        self.channels = int(channels)
        self.mid = int(round(self.channels * mlp_ratio))
        self.dw_k = int(dw_k)
        self.fused = False

        # Branch A: DW kxk FP16; Branch B: 1x1; Branch C: identity (single post-add BN!)
        self.dw = QConv2dV500(self.channels, self.channels, self.dw_k, padding=self.dw_k // 2, groups=self.channels, bias=False, quant_mode="fp16")
        self.pw_mix = QConv2dV500(self.channels, self.channels, 1, bias=False, quant_mode="w8_cout", is_vision_pw=True)
        self.post_add_bn = nn.BatchNorm2d(self.channels, eps=FP16_LN_EPS_TRUNK)
        self.id_scale = nn.Parameter(torch.ones(1, self.channels, 1, 1, dtype=torch.float32))
        self.pw1 = QConv2dV500(self.channels, self.mid, 1, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        self.pw2 = QConv2dV500(self.mid, self.channels, 1, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        # Variance-stable init (prevents 11-block FP16 overflow on opt2_full())
        with torch.no_grad():
            self.dw.weight.mul_(1.0 / math.sqrt(3.0))
            self.pw_mix.weight.mul_(1.0 / math.sqrt(3.0))
            nn.init.normal_(self.pw2.weight, mean=0.0, std=0.02)

        # Fused inference params (populated by reparameterize_inplace)
        self.fused_dw: Optional[QConv2dV500] = None
        self.fused_pw: Optional[QConv2dV500] = None

    def _build_fused_modules(self) -> Tuple[QConv2dV500, QConv2dV500]:
        dw_f = QConv2dV500(self.channels, self.channels, self.dw_k, padding=self.dw_k // 2, groups=self.channels, bias=True, quant_mode="fp16")
        pw_f = QConv2dV500(self.channels, self.channels, 1, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        return dw_f, pw_f

    def reparameterize_inplace(self) -> None:
        """Fold QARepVGG post-add BN into fused convs (0 BatchNorm2d post-fold!)."""
        if self.fused:
            return
        with torch.no_grad():
            bn = self.post_add_bn
            var_f = bn.running_var.double()
            std = torch.sqrt(var_f + max(float(bn.eps), FP16_LN_EPS_TRUNK))
            g = bn.weight.double() / std
            b_shift = bn.bias.double() - bn.running_mean.double() * g

            dw_f, pw_f = self._build_fused_modules()
            dw_f.to(device=self.dw.weight.device, dtype=self.dw.weight.dtype)
            pw_f.to(device=self.pw_mix.weight.device, dtype=self.pw_mix.weight.dtype)
            # Fold BN strictly in FP64 into DW & PW while keeping dense 1x1 identity scale unfused!
            dw_f.weight.copy_((self.dw.weight.double() * g.view(-1, 1, 1, 1)).to(dw_f.weight.dtype))
            dw_f.bias.copy_(torch.zeros_like(dw_f.bias))
            pw_f.weight.copy_((self.pw_mix.weight.double() * g.view(-1, 1, 1, 1)).to(pw_f.weight.dtype))
            pw_f.bias.copy_(b_shift.to(pw_f.bias.dtype))
            # Fold BN gain into unfused identity residual scale (Bench 21b 4.05x cleaner!)
            self.id_scale.copy_((self.id_scale.double() * g.view(1, -1, 1, 1)).to(self.id_scale.dtype))

        self.fused_dw = dw_f
        self.fused_pw = pw_f
        self.post_add_bn = nn.Identity()  # type: ignore[assignment]
        self.fused = True

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: Mapping[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        # 6-state reload: detect fused vs unfused directly from incoming state_dict[prefix + ...]
        has_fused = (f"{prefix}fused_dw.weight" in state_dict) or (f"{prefix}fused_pw.weight" in state_dict)
        if has_fused and not self.fused:
            dw_f, pw_f = self._build_fused_modules()
            dw_f.to(device=self.dw.weight.device, dtype=self.dw.weight.dtype).train(self.training)
            pw_f.to(device=self.pw_mix.weight.device, dtype=self.pw_mix.weight.dtype).train(self.training)
            self.fused_dw = dw_f
            self.fused_pw = pw_f
            self.post_add_bn = nn.Identity()  # type: ignore[assignment]
            self.fused = True
        elif (not has_fused) and self.fused and (f"{prefix}post_add_bn.weight" in state_dict):
            self.fused_dw = None
            self.fused_pw = None
            bn_new = nn.BatchNorm2d(self.channels, eps=FP16_LN_EPS_TRUNK)
            bn_new.to(device=self.dw.weight.device, dtype=self.dw.weight.dtype).train(self.training)
            self.post_add_bn = bn_new
            self.fused = False
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.fused_dw is not None and self.fused_pw is not None:
            sc = self.id_scale.to(x.dtype)
            y = self.fused_dw(x) + self.fused_pw(x) + sc * x
        else:
            sc = self.id_scale.to(x.dtype)
            y = self.post_add_bn(self.dw(x) + self.pw_mix(x) + sc * x)
        return x + self.pw2(F.silu(self.pw1(y)))


class VisionS4GqaBlock4D(nn.Module):
    """Strict-4D GQA block for FastViTHD Stage 4 (0 head-repeat, 0 5D)."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = self.dim // self.n_heads
        self.ln1 = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.q_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8_cout")
        self.k_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8_cout")
        self.v_proj = QLoraLinearV500(self.dim, self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8_cout")
        self.o_proj = QLoraLinearV500(self.dim, self.dim, bias=False, quant_mode="w8_cout")
        self.ln2 = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.ffn1 = QLoraLinearV500(self.dim, ffn_dim, bias=True, quant_mode="w8_cout")
        self.ffn2 = QLoraLinearV500(ffn_dim, self.dim, bias=True, quant_mode="w8_cout")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        ao = _sdpa_gqa_4d(q, k, v, attn_bias=None, n_kv_heads=self.n_kv_heads)
        x = x + self.o_proj(ao.transpose(1, 2).reshape(B, S, self.dim))
        x = x + self.ffn2(F.silu(self.ffn1(self.ln2(x))))
        return x


class FastViTHDDeepS3V6(nn.Module):
    """Block 4: FastViTHD V6 DeepS3-S2D (`4.988M` Opt-2) + S-SVVP K=8 H=3 + Pre-L6_Vis."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        c1, c2, c3, c4 = [int(v) for v in cfg.vis_channels]
        n1, n2, n3, n4 = [int(v) for v in cfg.vis_blocks]
        self.c3 = c3
        self.c4 = c4
        self.out_dim = int(cfg.dim)
        self.k_q = int(cfg.ssvvp_k)
        self.h_ocr = int(cfg.ssvvp_h)
        self.tau = float(cfg.ssvvp_tau)
        self.cjk_end = int(cfg.cjk_vocab_end)

        self.stem = QConv2dV500(3, c1, kernel_size=3, stride=2, padding=1, bias=True, quant_mode="fp16")
        self.s1_down = QConv2dV500(c1, c1, kernel_size=3, stride=2, padding=1, groups=c1, bias=True, quant_mode="fp16")
        self.s1 = nn.Sequential(*[QARepVggBlockV500(c1, mlp_ratio=2.0, dw_k=3) for _ in range(n1)])
        self.s2_down_dw = QConv2dV500(c1, c1, kernel_size=3, stride=2, padding=1, groups=c1, bias=False, quant_mode="fp16")
        self.s2_down_pw = QConv2dV500(c1, c2, kernel_size=1, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        self.s2 = nn.Sequential(*[QARepVggBlockV500(c2, mlp_ratio=2.0, dw_k=min(5, cfg.vis_dw_k)) for _ in range(n2)])
        # Folded S2D stride-2 2x2 Conv2d (CATCH-S1-7B2: unconditionally w8_cout!)
        self.s2_to_s3 = QConv2dV500(c2, c3, kernel_size=2, stride=2, padding=0, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        self.s3 = nn.Sequential(*[QARepVggBlockV500(c3, mlp_ratio=2.0, dw_k=cfg.vis_dw_k) for _ in range(n3)])
        # Lean DW+PW s3->s4 (keeps Opt 2 V6 @ 4.988M!)
        self.s3_to_s4_dw = QConv2dV500(c3, c3, kernel_size=3, stride=2, padding=1, groups=c3, bias=False, quant_mode="fp16")
        self.s3_to_s4_pw = QConv2dV500(c3, c4, kernel_size=1, bias=True, quant_mode="w8_cout", is_vision_pw=True)
        self.s4 = nn.ModuleList([
            VisionS4GqaBlock4D(c4, cfg.vis_s4_heads, cfg.vis_s4_kv_heads, cfg.vis_s4_ffn_dim)
            for _ in range(n4)
        ])
        # Fuse s3 (c3) + pixel_shuffle_4d_2x(s4) (c4//4) -> out_dim (w8_cout!)
        self.fuse_proj = QConv2dV500(c3 + c4 // 4, self.out_dim, kernel_size=1, bias=True, quant_mode="w8_cout", is_vision_pw=True)

        # S-SVVP K=8 (2 continuous + 6 ordered OCR strips) x H=3 sharp heads
        self.qb_heads = int(cfg.text_n_heads)  # 6 on 384 (hd=64), 2 on 64 (hd=32)
        if self.out_dim % self.qb_heads != 0:
            raise ValueError(f"FastViTHD qb_heads={self.qb_heads} does not divide out_dim={self.out_dim}")
        self.qb_hd = self.out_dim // self.qb_heads
        self.q_emb = nn.Parameter(torch.randn(1, self.k_q, self.out_dim, dtype=torch.float32) * 0.02)
        self.k_null = nn.Parameter(torch.zeros(1, 1, 1, self.qb_hd, dtype=torch.float32))
        self.qb_q = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8_cout")
        self.qb_k = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8_cout")
        self.qb_v = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8_cout")
        self.qb_o = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8_cout")
        self.qb_ln = NoBiasLayerNormV500(self.out_dim, FP16_LN_EPS_TRUNK)
        self.qb_ffn1 = QLoraLinearV500(self.out_dim, self.out_dim * 2, bias=True, quant_mode="w8_cout")
        self.qb_ffn2 = QLoraLinearV500(self.out_dim * 2, self.out_dim, bias=True, quant_mode="w8_cout")

        self.ocr_proj = QLoraLinearV500(self.out_dim, self.h_ocr * int(cfg.emb_dim), bias=False, quant_mode="fp16")
        self.ocr_blank = QLoraLinearV500(self.out_dim, self.h_ocr, bias=True, quant_mode="fp16")
        self.w_ord = QLoraLinearV500(self.h_ocr * int(cfg.emb_dim), self.out_dim, bias=False, quant_mode="w8_cout")
        self.pre_l6_vis = QLoraLinearV500(self.out_dim, self.out_dim, bias=False, quant_mode="w8_cout", init_mode="zero")
        # Pure PRE-fusion Vision CBM tap (R00..R01, zero Audio/Page crosstalk!)
        self.pre_cbm_vis2 = QLoraLinearV500(self.out_dim, 2, bias=True, quant_mode="fp16")
        emb_d = int(cfg.emb_dim)
        self.register_buffer("zca_w", torch.eye(emb_d, dtype=torch.float32))
        self.register_buffer("zca_mu", torch.zeros(emb_d, dtype=torch.float32))
        self.register_buffer("zca_inv_norm_white", torch.ones(self.cjk_end, dtype=torch.float32))
        self.register_buffer("zca_active", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ocr_prefix_mask", _build_ctc_prefix_mask(self.cjk_end), persistent=False)

    def reparameterize_inplace(self) -> int:
        n_folded = 0
        for m in self.modules():
            if isinstance(m, QARepVggBlockV500) and not m.fused:
                m.reparameterize_inplace()
                n_folded += 1
        return n_folded

    def forward(
        self,
        frames: torch.Tensor,
        *,
        spatial_prior_bias: Optional[torch.Tensor] = None,
        tie_word_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # frames: [Bv, 3, H_in, W_in] (H_in % 32 == 0, W_in % 32 == 0)
        x = F.silu(self.stem(frames))
        x = self.s1(F.silu(self.s1_down(x)))
        x = self.s2(F.silu(self.s2_down_pw(self.s2_down_dw(x))))
        s3 = self.s3(F.silu(self.s2_to_s3(x)))
        s4_in = F.silu(self.s3_to_s4_pw(self.s3_to_s4_dw(s3)))
        Bv, C4, Hh, Wh = s4_in.shape
        s4_tok = s4_in.flatten(2).transpose(1, 2)
        for blk in self.s4:
            s4_tok = blk(s4_tok)
        s4_map = s4_tok.transpose(1, 2).reshape(Bv, C4, Hh, Wh)
        s4_up = pixel_shuffle_4d_2x(s4_map)
        fused = self.fuse_proj(torch.cat([s3, s4_up], dim=1))  # [Bv, out_dim, H, W]

        # ROI tokens for Block 5 Sys2 (0 extra params)
        feat_roi = F.avg_pool2d(fused, 2, 2).flatten(2).transpose(1, 2)  # [Bv, Hh*Wh, out_dim]
        kv_tok = fused.flatten(2).transpose(1, 2)  # [Bv, S_kv, out_dim]
        S_kv = kv_tok.shape[1]

        q0 = self.q_emb.to(kv_tok.dtype) + (kv_tok[:, :1, :] * 0.0)  # zero-Where broadcast
        q = self.qb_q(q0).reshape(Bv, self.k_q, self.qb_heads, self.qb_hd).transpose(1, 2)
        k = self.qb_k(kv_tok).reshape(Bv, S_kv, self.qb_heads, self.qb_hd).transpose(1, 2)
        v = self.qb_v(kv_tok).reshape(Bv, S_kv, self.qb_heads, self.qb_hd).transpose(1, 2)
        # Additive k_null sink (v_null === 0.0)
        kn = self.k_null[:, :1, :, : self.qb_hd].to(k.dtype) + (k[:, :, :1, :] * 0.0)
        vn = kn * 0.0
        k_all = torch.cat([kn, k], dim=2)
        v_all = torch.cat([vn, v], dim=2)

        bias: Optional[torch.Tensor] = None
        if spatial_prior_bias is not None and spatial_prior_bias.shape[-2] == self.k_q and spatial_prior_bias.shape[-1] == S_kv:
            z_sink = torch.zeros((Bv, self.k_q, 1), dtype=q.dtype, device=q.device)
            bias = torch.cat([z_sink, spatial_prior_bias.to(q.dtype)], dim=-1).unsqueeze(1)
        ao = _sdpa_gqa_4d(q, k_all, v_all, attn_bias=bias, n_kv_heads=self.qb_heads)
        vis_q = q0 + self.qb_o(ao.transpose(1, 2).reshape(Bv, self.k_q, self.out_dim))
        vis_q = vis_q + self.qb_ffn2(F.silu(self.qb_ffn1(self.qb_ln(vis_q))))

        # S-SVVP ordered OCR projection bound to L2-normed / ZCA-whitened word_emb_a[:cjk_end]
        emb_d = self.ocr_proj.out_features // self.h_ocr
        ocr_h = self.ocr_proj(vis_q).reshape(Bv, self.k_q, self.h_ocr, emb_d)
        if tie_word_emb is not None and tie_word_emb.shape[0] >= self.cjk_end:
            hn = F.normalize(ocr_h.float(), dim=-1, eps=1e-6)
            en = _whiten_tie_emb(tie_word_emb, self.cjk_end, self.zca_w, self.zca_mu, self.zca_inv_norm_white, self.zca_active)
            sim = (torch.matmul(hn, en.transpose(0, 1)) / max(self.tau, 0.1)).clamp(-5.0, 5.0)
            sim = sim + self.ocr_prefix_mask.to(sim.dtype)
            p_han = F.softmax(sim, dim=-1)
            blk = torch.sigmoid(self.ocr_blank(vis_q).float()).unsqueeze(-1)
            has_text = 1.0 - blk
            e_ord = (torch.matmul(p_han, en) * has_text).to(vis_q.dtype)
        else:
            p_han = torch.zeros((Bv, self.k_q, self.h_ocr, self.cjk_end), dtype=vis_q.dtype, device=vis_q.device)
            e_ord = ocr_h
        vis_tok = vis_q + self.pre_l6_vis(self.w_ord(e_ord.reshape(Bv, self.k_q, self.h_ocr * emb_d)))
        vis_pool = vis_tok.mean(dim=1)
        cbm_vis2 = self.pre_cbm_vis2(vis_pool)  # Strictly pre-fusion R00..R01!
        return {
            "vis_tok": vis_tok,       # [Bv, K, out_dim]
            "feat_roi": feat_roi,     # [Bv, Hh*Wh, out_dim]
            "cbm_vis2": _canon_zero(cbm_vis2),
            "fused_map": fused,       # [Bv, out_dim, H/16, W/16]
            "ocr_p_han": p_han,       # [Bv, K, H_ocr, cjk_end]
        }


# ---------------------------------------------------------------------------
# 7. Block 3 & 5: OmniFusion 2L-384 + 14-d CBM + SurvNAM + Block 5 Sys2
# ---------------------------------------------------------------------------

class OmniFusion2L384V500(nn.Module):
    """Block 3: 2L-384 Fusion (Dual-ConvK4, M=4 CoT X-/->R, 14-d CBM, SurvNAM)."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.dim = int(cfg.dim)
        self.n_layers = int(cfg.fusion_n_layers)
        self.cot_m = int(cfg.cot_slots_m)
        self._tensorleap_mode = str(cfg.tensorleap_mode)

        self.mod_emb = nn.Parameter(torch.randn(4, self.dim, dtype=torch.float32) * 0.02)
        self.cot_slots = nn.Parameter(torch.randn(1, self.cot_m, self.dim, dtype=torch.float32) * 0.02)
        self.k_null = nn.Parameter(torch.zeros(1, cfg.fusion_n_kv_heads, 1, self.dim // cfg.fusion_n_heads, dtype=torch.float32))

        anchors = cfg.fusion_vres_anchors
        self.blocks = nn.ModuleList([
            PreLnTransformerBlockV500(
                self.dim,
                cfg.fusion_n_heads,
                cfg.fusion_n_kv_heads,
                cfg.fusion_ffn_dim,
                l0_identity=False,
                vres_anchor=anchors[i] if i < len(anchors) else None,
                g1_init_bias=cfg.g1_init_bias,
                geglu_clamp_abs=cfg.geglu_clamp_abs,
                canon_k=cfg.fusion_canon_k,
                swa_window_radius=-1,
            )
            for i in range(self.n_layers)
        ])
        self.final_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)

        # Pre-fusion PageText CBM tap (R04..R05: R04 >= 0.0, R05 >= -0.50/-0.15)
        self.pre_cbm_page2 = QLoraLinearV500(self.dim, 2, bias=True, quant_mode="fp16")
        # Post-fusion CBM taps (R06..R13 = 8 dims)
        self.post_cbm8 = QLoraLinearV500(self.dim, 8, bias=True, quant_mode="fp16")
        self.free_res_head = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")

        # Causal 1Hz Temporal Boundary + SurvNAM monotone hazard head
        self.temp_in_proj = QLoraLinearV500(self.dim, self.dim, bias=True, quant_mode="w8")
        self.head_promo = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.head_core = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.head_start = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.head_end = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.head_dt_end = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")
        self.head_surv3 = QLoraLinearV500(self.dim, 3, bias=True, quant_mode="fp16")  # (t+1, t+2, t+4)
        self.head_mil = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16")

        hd = self.dim // int(cfg.fusion_n_heads)
        rope_len = max(int(cfg.max_pos), 3072)
        cos_f, sin_f = _build_rope_tables(rope_len, hd, float(cfg.rope_theta))
        self.register_buffer("rope_cos", cos_f, persistent=False)
        self.register_buffer("rope_sin", sin_f, persistent=False)

    def _build_allow_bias(
        self,
        mod_id: torch.Tensor,
        tok_pos: torch.Tensor,
        tok_mask: torch.Tensor,
        *,
        is_live: bool,
        dtype: torch.dtype,
        live_flag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build zero-Where X-/->R CoT + optional Live (0,0) causal attention bias (pure FP32)."""
        # mod_id: [B, S] float32 in {0=Aud, 1=Vis, 2=Page, 3=CoT}
        mod_f = mod_id.to(torch.float32)
        q_is_cot = (mod_f > 2.5).to(dtype).unsqueeze(2)    # [B, S, 1]
        k_is_cot = (mod_f > 2.5).to(dtype).unsqueeze(1)    # [B, 1, S]
        # Block X -> CoT (X -/-> R => CoT perturbation gives u32_xor === 0 on X!)
        block_x_to_r = (1.0 - q_is_cot) * k_is_cot
        bias = block_x_to_r * FP16_MASK_NEG
        pad_block = (1.0 - tok_mask.to(dtype)).unsqueeze(1) * FP16_MASK_NEG
        bias = bias + pad_block
        if live_flag is not None or is_live:
            q_non_cot = 1.0 - q_is_cot
            k_non_cot = 1.0 - k_is_cot
            future = (tok_pos.unsqueeze(1) > tok_pos.unsqueeze(2)).to(dtype)
            # In Live (0,0), non-CoT queries (incl. PageText at t=0) cannot peek future keys!
            live_term = (q_non_cot * k_non_cot * future) * FP16_MASK_NEG
            if live_flag is not None:
                live_term = live_term * live_flag.to(dtype).reshape(1, 1, 1)
            bias = bias + live_term
        return bias.unsqueeze(1)  # [B, 1, S, S]

    def forward(
        self,
        aud_tok: torch.Tensor,
        aud_mask: torch.Tensor,
        aud_pos: torch.Tensor,
        vis_tok: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_pos: torch.Tensor,
        page_h6: torch.Tensor,
        page_mask: torch.Tensor,
        cbm_vis2: torch.Tensor,
        cbm_aud2: torch.Tensor,
        *,
        is_live: bool = False,
        live_flag: Optional[torch.Tensor] = None,
        pos_origin: Optional[torch.Tensor] = None,
        sec_grid: Optional[torch.Tensor] = None,
        mode: str = "auto",
        bwd_start_layer: int = 0,
        base_frozen: bool = False,
        recompute_ffn_up: bool = False,
        out_sec: int = 60,
        pre_page_h6: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = aud_tok.shape[0]
        dt = aud_tok.dtype
        dev = aud_tok.device

        # Strictly pre-fusion PageText CBM tap (R04 >= 0.0, R05 >= -0.50/-0.15, 0 Where!)
        p_cbm_src = page_h6 if pre_page_h6 is None else pre_page_h6
        pm = page_mask.to(dt).unsqueeze(-1)
        page_pool = (p_cbm_src * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
        p_raw = self.pre_cbm_page2(page_pool)
        r04 = F.relu(p_raw[:, 0:1])
        r05_base = p_raw[:, 1:2].clamp_min(-0.50)
        # Tighten floor from -0.50 to -0.15 when R04>=0.5 or R01>=0.5 (branchless!)
        tight_gate = torch.clamp(torch.maximum(r04, cbm_vis2[:, 1:2]) - 0.5, 0.0, 1.0)
        r05 = r05_base + tight_gate * (r05_base.clamp_min(-0.15) - r05_base)
        cbm_pre6 = torch.cat([cbm_vis2, cbm_aud2, r04, r05], dim=-1)  # [B, 6]

        # Assemble multimodal sequence: [Aud; Vis; Page; M=4 CoT]
        Na, Nv, Np = aud_tok.shape[1], vis_tok.shape[1], page_h6.shape[1]
        cot = self.cot_slots.to(dt) + (aud_tok[:, :1, :] * 0.0)  # zero-Where broadcast
        m_a = aud_tok + self.mod_emb[0].to(dt).view(1, 1, -1)
        m_v = vis_tok + self.mod_emb[1].to(dt).view(1, 1, -1)
        m_p = page_h6 + self.mod_emb[2].to(dt).view(1, 1, -1)
        m_c = cot + self.mod_emb[3].to(dt).view(1, 1, -1)
        x = torch.cat([m_a, m_v, m_p, m_c], dim=1)

        # Pure FP32 mask/modality/pos construction (0 Cast(INT64), 0 ConstantOfShape)
        z_a = aud_mask.to(dt) * 0.0
        o_a = z_a + 1.0
        z_v = vis_mask.to(dt) * 0.0
        o_v = z_v + 1.0
        z_p = page_mask.to(dt) * 0.0
        z_c = z_a[:, :1] + (self.cot_slots[:, :, 0].to(dt) * 0.0)
        o_c = z_c + 1.0

        tok_mask = torch.cat([aud_mask.to(dt), vis_mask.to(dt), page_mask.to(dt), o_c], dim=1)
        mod_id = torch.cat([
            z_a.to(torch.float32),
            (z_v + 1.0).to(torch.float32),
            (z_p + 2.0).to(torch.float32),
            (z_c + 3.0).to(torch.float32),
        ], dim=1)
        # NoPE mask: 1 on Aud/Vis, 0 on PageText & CoT slots!
        rope_mask_1d = torch.cat([o_a, o_v, z_p, z_c], dim=1)
        orig_f = pos_origin.to(torch.float32) if pos_origin is not None else aud_pos[:, :1].to(torch.float32)
        if orig_f.ndim == 1:
            orig_f = orig_f.unsqueeze(1)
        # Anchor PageText & CoT at window pos_origin for exact 0.0 shift invariance across win_start > 0
        tok_pos = torch.cat([
            aud_pos.to(torch.float32),
            vis_pos.to(torch.float32),
            z_p.to(torch.float32) + orig_f,
            z_c.to(torch.float32) + orig_f,
        ], dim=1)

        # Native TensorLeap Wave-3 dispatch (non-live, no separate k_null sink, CUDA)
        tl_mode = self._tensorleap_mode if mode == "auto" else str(mode)
        h_out: Optional[torch.Tensor] = None
        if (
            tl_mode != "off"
            and x.is_cuda
            and (not is_live)
            and (live_flag is None)
            and (self.k_null is None)
            and not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
            and self.dim == 384
            and self.n_layers == 2
        ):
            # 8-byte row bitmasks: rows 0..2 cannot read col 3 (X -/-> R); row 3 reads all
            allow_4 = (0x07, 0x07, 0x07, 0x0F, 0xFF, 0xFF, 0xFF, 0xFF)
            pos_u = (tok_pos + float(ROPE_ORIGIN_TICK_V500)) / 16.0
            tl_res = _tl.run_tensorleap_preln_backbone(
                self,
                x,
                tok_mask,
                mode=tl_mode,
                preset="fusion_2l_384",
                mod_id=mod_id.to(torch.uint8),
                allow_mask=allow_4,
                causal_end=None,
                rope_mask=rope_mask_1d.to(torch.uint8),
                pos_u=pos_u,
                base_frozen=base_frozen,
                bwd_start_layer=bwd_start_layer,
                forbid_sub8=True,
                recompute_ffn_up=recompute_ffn_up,
            )
            if tl_res is not None:
                h_out = self.final_norm(tl_res[0]) * tok_mask.unsqueeze(-1)

        if h_out is None:
            attn_bias = self._build_allow_bias(
                mod_id,
                tok_pos,
                tok_mask,
                is_live=is_live,
                dtype=dt,
                live_flag=live_flag,
            )
            # Window-relative 50Hz RoPE (shared [3072, 32] theta=160,000 table with b1_upper!)
            rope_max = int(self.rope_cos.shape[2]) - 1
            pos_rel = (tok_pos - orig_f).clamp(0.0, float(rope_max)).to(torch.int32)
            c_base = F.embedding(pos_rel, self.rope_cos[0, 0]).unsqueeze(1).to(dt)
            s_base = F.embedding(pos_rel, self.rope_sin[0, 0]).unsqueeze(1).to(dt)
            rm = rope_mask_1d.unsqueeze(1).unsqueeze(-1)
            # Multiplicative NoPE mask (0 Where ops!)
            cos = 1.0 + rm * (c_base - 1.0)
            sin = rm * s_base
            m_u = tok_mask.unsqueeze(-1)
            # Zero bias col for additive k_null sink (pure FP32 broadcast, 0 ConstantOfShape)
            z_sink = (tok_mask * 0.0).unsqueeze(1).unsqueeze(-1)
            attn_bias_sink = torch.cat([z_sink, attn_bias], dim=-1)
            h = x
            seg_l = (Na, Nv, Np, self.cot_m)
            v_cache: Dict[int, torch.Tensor] = {}
            for i, blk in enumerate(self.blocks):
                v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
                h, v_raw = blk(h, m_u, attn_bias_sink, cos, sin, v_anchor=v_anc, k_null=self.k_null, seg_lens=seg_l)
                v_cache[i] = v_raw
            h_out = self.final_norm(h) * m_u

        cot_h = h_out[:, Na + Nv + Np :, :]  # [B, M=4, dim]
        cot_pool = cot_h.mean(dim=1)
        cbm_post8 = self.post_cbm8(cot_pool)
        cbm14_logits = torch.cat([cbm_pre6, cbm_post8], dim=-1)  # [B, 14]
        z_free_res = torch.tanh(self.free_res_head(cot_pool)).squeeze(-1)  # bounded [-1, 1]

        # Centered intra-second pooling on Audio+Vis stream (0 Mod / 0 Range op!)
        av_h = h_out[:, : Na + Nv, :]
        av_pos = torch.cat([aud_pos, vis_pos], dim=1)
        av_mask = torch.cat([aud_mask, vis_mask], dim=1).to(dt)
        t_sec = torch.div(av_pos.to(torch.float32), float(TMROPE_TICK_HZ)).floor()
        t_rel = t_sec - t_sec[:, :1]
        if sec_grid is not None:
            sg = sec_grid.to(device=dev, dtype=torch.float32)
            if sg.ndim == 1:
                sg = sg.unsqueeze(0)
            if sg.ndim == 2:
                sg = sg.unsqueeze(-1)
        else:
            sg = torch.arange(int(out_sec), dtype=torch.float32, device=dev).view(1, int(out_sec), 1)
        hit = (1.0 - (t_rel.unsqueeze(1) - sg).abs().clamp(0.0, 1.0)).to(dt) * av_mask.unsqueeze(1)
        hit_sum = hit.sum(dim=-1, keepdim=True)
        denom = hit_sum.clamp_min(1.0)
        valid_sec_m = (hit_sum > 1e-3).to(dt)
        h_1hz = self.temp_in_proj(torch.bmm(hit, av_h) / denom) * valid_sec_m

        promo_1hz = self.head_promo(h_1hz).squeeze(-1)
        core_1hz = self.head_core(h_1hz).squeeze(-1)
        start_1hz = self.head_start(h_1hz).squeeze(-1)
        end_1hz = self.head_end(h_1hz).squeeze(-1)
        dt_end_1hz = self.head_dt_end(h_1hz).squeeze(-1)
        # SurvNAM monotone softplus cumulative hazard (F_1 <= F_2 <= F_4!)
        haz_inc = F.softplus(self.head_surv3(h_1hz).float())
        surv_hazard_1hz = torch.cumsum(haz_inc, dim=-1).to(dt)
        video_mil_logit = self.head_mil(cot_pool).squeeze(-1)

        return {
            "promo_logit_1hz": _canon_zero(promo_1hz),
            "core_logit_1hz": _canon_zero(core_1hz),
            "start_logit_1hz": _canon_zero(start_1hz),
            "end_logit_1hz": _canon_zero(end_1hz),
            "dt_end_1hz": _canon_zero(dt_end_1hz),
            "surv_hazard_1hz": _canon_zero(surv_hazard_1hz),
            "video_mil_logit": _canon_zero(video_mil_logit),
            "cbm14_pre_6": _canon_zero(cbm_pre6),
            "cbm14_logits": _canon_zero(cbm14_logits),
            "cot_slots_m4": _canon_zero(cot_h),
            "z_free_res": _canon_zero(z_free_res),
            "h_1hz": h_1hz,
        }


class _Sys2CrossAttnLayerV500(nn.Module):
    """Single FP16 VOD-only ROI cross-attention layer (k_null sink, 0 Where)."""

    def __init__(self, dim: int, sdim: int) -> None:
        super().__init__()
        self.q_proj = QLoraLinearV500(dim, sdim, bias=False, quant_mode="fp16")
        self.k_proj = QLoraLinearV500(sdim, sdim, bias=False, quant_mode="fp16")
        self.v_proj = QLoraLinearV500(sdim, sdim, bias=False, quant_mode="fp16")
        self.o_proj = QLoraLinearV500(sdim, dim, bias=False, quant_mode="fp16")
        self.k_null = nn.Parameter(torch.zeros(1, 1, 1, sdim, dtype=torch.float32))
        self.ln = NoBiasLayerNormV500(dim, FP16_LN_EPS_TRUNK)

    def forward(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        roi_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.q_proj(h).unsqueeze(1)
        k = self.k_proj(r).unsqueeze(1)
        v = self.v_proj(r).unsqueeze(1)
        kn = self.k_null.to(k.dtype) + (k[:, :, :1, :] * 0.0)
        vn = kn * 0.0
        ao = _sdpa_gqa_4d(
            q,
            torch.cat([kn, k], dim=2),
            torch.cat([vn, v], dim=2),
            attn_bias=roi_bias,
            n_kv_heads=1,
        )
        return self.ln(h + self.o_proj(ao.squeeze(1)))


class System2VerifierV500(nn.Module):
    """Block 5: 100% FP16 VOD-only ROI cross-attention verifier (0.0 in Live!)."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.dim = int(cfg.dim)
        self.sdim = int(cfg.sys2_dim)
        self.n_layers = max(1, int(cfg.sys2_n_layers))
        self.roi_proj = QLoraLinearV500(self.dim, self.sdim, bias=False, quant_mode="fp16")
        self.layers = nn.ModuleList([_Sys2CrossAttnLayerV500(self.dim, self.sdim) for _ in range(self.n_layers)])
        # RC-08 lock: bias=False prevents global intercept collapse; zero-init guarantees step-0 delta===0.0!
        self.delta_head = QLoraLinearV500(self.dim, 1, bias=False, quant_mode="fp16", init_mode="zero")

    def forward(
        self,
        h_1hz: torch.Tensor,
        feat_roi: torch.Tensor,
        sec_mask: Optional[torch.Tensor] = None,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h_1hz: [B, T, dim], feat_roi: [B, S_roi, dim]
        roi_bias: Optional[torch.Tensor] = None
        has_roi: Optional[torch.Tensor] = None
        if roi_mask is not None:
            rm = roi_mask.to(feat_roi.dtype)
            if (not torch.onnx.is_in_onnx_export()) and rm.ndim == 2 and int(rm.shape[1]) != int(feat_roi.shape[1]):
                s_roi = int(feat_roi.shape[1])
                n_m = max(1, int(rm.shape[1]))
                if s_roi % n_m == 0:
                    rep = s_roi // n_m
                    rm = rm.unsqueeze(-1).expand(-1, -1, rep).reshape(feat_roi.shape[0], s_roi)
                else:
                    rm = F.interpolate(rm.unsqueeze(1), size=s_roi, mode="nearest").squeeze(1)
            feat_roi = feat_roi * rm.unsqueeze(-1)
            z_null = rm[:, :1] * 0.0
            roi_bias = torch.cat([z_null, (1.0 - rm) * FP16_MASK_NEG], dim=1).unsqueeze(1).unsqueeze(2)
            # Pure-arithmetic zero-ROI presence gate (ReduceMax + Clip, 0 Where, 0 Cast!)
            has_roi = rm.amax(dim=1).clamp(0.0, 1.0)
        r = self.roi_proj(feat_roi)
        h = h_1hz
        for layer in self.layers:
            h = layer(h, r, roi_bias=roi_bias)
        if sec_mask is not None:
            m_s = sec_mask.to(h.dtype).unsqueeze(-1)
            h_pool = (h * m_s).sum(dim=1) / m_s.sum(dim=1).clamp_min(1.0)
        else:
            h_pool = h.mean(dim=1)
        raw_d = self.delta_head(h_pool).squeeze(-1)
        delta = 2.0 * torch.tanh(raw_d * 0.5)
        if has_roi is not None:
            delta = delta * has_roi.to(delta.dtype)
        return _canon_zero(delta)


# ---------------------------------------------------------------------------
# 8. OmniMetaV500Head (3 Isolated Dual-Tail Monotonic PWL-GAM Heads + Triad)
# ---------------------------------------------------------------------------

def _build_block_group_map(in_dim: int, n_groups: int) -> torch.Tensor:
    """Contiguously partition all `0..in_dim-1` axes into `n_groups` (0 dead cols)."""
    gm = torch.zeros((n_groups, in_dim), dtype=torch.float32)
    q, rem = divmod(in_dim, n_groups)
    col = 0
    for g in range(n_groups):
        span = q + (1 if g < rem else 0)
        gm[g, col : col + span] = 1.0
        col += span
    return gm


_META_SEC_SCALARS = 10


def _build_active_col_mask(is_risk: torch.Tensor, max_active_cols: Optional[int]) -> torch.Tensor:
    in_dim = int(is_risk.numel())
    if max_active_cols is None or max_active_cols >= in_dim:
        return torch.ones(in_dim, dtype=torch.float32)
    cap = max(1, int(max_active_cols))
    risk_idx = [i for i in range(in_dim) if float(is_risk[i].item()) >= 0.5]
    prot_idx = [i for i in range(in_dim) if float(is_risk[i].item()) < 0.5]
    n_prot = min(len(prot_idx), max(1, round(cap * 0.375))) if prot_idx else 0
    n_risk = min(len(risk_idx), cap - n_prot)
    def _pick_even(pool: List[int], k: int) -> List[int]:
        if k <= 0 or not pool:
            return []
        if k >= len(pool):
            return list(pool)
        if k == 1:
            return [pool[0]]
        return [pool[int(round(j * (len(pool) - 1) / float(k - 1)))] for j in range(k)]
    mask = torch.zeros(in_dim, dtype=torch.float32)
    for idx in _pick_even(risk_idx, n_risk) + _pick_even(prot_idx, n_prot):
        mask[idx] = 1.0
    return mask


class _IsolatedDualTailGamV500(nn.Module):
    """Single isolated Shifted-ReLU PWL-GAM guaranteeing dz_fused/dz >= 1.0."""

    def __init__(
        self,
        in_dim: int,
        n_groups: int,
        n_knots: int = 3,
        *,
        z_is_centered_3c: bool = False,
        max_active_cols: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_groups = int(n_groups)
        self.n_knots = int(n_knots)
        self.max_active_cols = int(max_active_cols) if max_active_cols is not None else None
        self.register_buffer("group_map", _build_block_group_map(self.in_dim, self.n_groups))
        self.register_buffer("mu_hu", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("knots", torch.linspace(0.0, 2.0, self.n_knots, dtype=torch.float32).unsqueeze(0).expand(self.in_dim, -1).contiguous())
        self.register_buffer("inv_w", torch.ones(self.in_dim, self.n_knots, dtype=torch.float32))
        cut = (2 * self.in_dim) // 3
        is_risk = torch.zeros(self.in_dim, dtype=torch.float32)
        is_risk[:cut] = 1.0
        self.register_buffer("is_risk", is_risk)
        self.register_buffer("active_col_mask", _build_active_col_mask(is_risk, self.max_active_cols))
        self.register_buffer("z_thr", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("z_add_ln2", torch.tensor(1.0 if z_is_centered_3c else 0.0, dtype=torch.float32))
        self.w_slope_raw = nn.Parameter(torch.full((self.in_dim, self.n_knots), -6.0, dtype=torch.float32))
        self.register_buffer("alpha_active", torch.tensor(0.0, dtype=torch.float32))
        self.k_neg = 0.25
        self.k_pos = 0.25
        self.m_pos = 4.0
        self.m_neg = 2.0

    def set_identity_fallback(self) -> None:
        """Q11 exact 0.0-delta identity fallback (never ships bogus search grid[0]!)."""
        with torch.no_grad():
            self.alpha_active.zero_()

    def set_active(self, active: bool = True) -> None:
        with torch.no_grad():
            self.alpha_active.fill_(1.0 if active else 0.0)

    def set_feature_polarity(self, is_risk_vec: torch.Tensor) -> None:
        v = torch.as_tensor(is_risk_vec, dtype=torch.float32, device=self.is_risk.device).view(self.in_dim)
        with torch.no_grad():
            self.is_risk.copy_((v >= 0.5).to(torch.float32))

    def set_threshold_anchor(self, z_thr: float, z_is_centered_3c: bool = False) -> None:
        with torch.no_grad():
            self.z_thr.fill_(float(z_thr))
            self.z_add_ln2.fill_(1.0 if z_is_centered_3c else 0.0)

    def fit_empirical_stats(
        self,
        x_neg: Union[torch.Tensor, np.ndarray],
        top_k_cols: Optional[Sequence[int]] = None,
        *,
        group_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Populate `mu_hu`, quantile `knots`, `inv_w`, and optional `active_col_mask` from clean negatives."""
        dev = self.mu_hu.device
        xn = torch.as_tensor(x_neg, dtype=torch.float32, device="cpu")
        if xn.ndim == 1:
            xn = xn.unsqueeze(0)
        if xn.shape[0] == 0 or xn.shape[1] != self.in_dim:
            raise ValueError(f"fit_empirical_stats expects [N>0, {self.in_dim}], got {tuple(xn.shape)}")
        xn_np = np.nan_to_num(xn.detach().numpy(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        obs_np: Optional[np.ndarray] = None
        if group_mask is not None:
            gm = torch.as_tensor(group_mask, dtype=torch.float32, device="cpu")
            if gm.ndim == 1:
                gm = gm.unsqueeze(0)
            gm = torch.nan_to_num(gm, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
            feat_m = torch.matmul(gm, self.group_map.detach().cpu().float()).clamp(0.0, 1.0)
            obs_np = (feat_m.numpy() > 0.5)

        mu_new = np.zeros(self.in_dim, dtype=np.float32)
        knots_new = np.zeros((self.in_dim, self.n_knots), dtype=np.float32)
        inv_w_new = np.ones((self.in_dim, self.n_knots), dtype=np.float32)
        is_risk_np = self.is_risk.detach().cpu().float().numpy()

        for j in range(self.in_dim):
            col = xn_np[:, j]
            if obs_np is not None:
                m_j = obs_np[:, j]
                if np.any(m_j):
                    col = col[m_j]
            col = col[np.isfinite(col)]
            if col.size == 0:
                mu_j = 0.0
                u_pos = np.empty((0,), dtype=np.float32)
            else:
                # Risk cols centered at median (0.50); protective cols at q=0.75 so normal metadata sits at ReLU==0!
                q_center = 0.50 if float(is_risk_np[j]) >= 0.5 else 0.75
                mu_j = float(np.quantile(col, q_center))
                u = np.maximum(col - mu_j, 0.0)
                u_pos = u[u > 1e-6]
            mu_new[j] = mu_j

            if self.n_knots == 1:
                if u_pos.size >= 4:
                    q_hi = float(np.quantile(u_pos, 0.90))
                elif col.size >= 2:
                    q_hi = float(np.std(col))
                else:
                    q_hi = 1.0
                w0 = max(q_hi, 0.25) if q_hi < 1e-3 else max(q_hi, 1e-3)
                knots_new[j, 0] = 0.0
                inv_w_new[j, 0] = float(np.clip(1.0 / w0, 1e-3, 1e3))
            else:
                if u_pos.size >= max(8, self.n_knots * 2):
                    qs = np.linspace(0.0, 1.0, self.n_knots + 1)
                    # Interior quantiles of positive excess, capped at p95 for outlier resistance
                    q_probs = qs * 0.95
                    bounds = [0.0] + [float(np.quantile(u_pos, float(p))) for p in q_probs[1:]]
                else:
                    bounds = [float(k) for k in range(self.n_knots + 1)]
                # Enforce strictly positive bin widths
                span_total = max(bounds[-1] - bounds[0], 1e-3)
                min_step = max(span_total * 0.05, 1e-3)
                cur = 0.0
                for k in range(self.n_knots):
                    nxt = max(bounds[k + 1], cur + min_step)
                    knots_new[j, k] = cur
                    inv_w_new[j, k] = float(np.clip(1.0 / max(nxt - cur, 1e-3), 1e-3, 1e3))
                    cur = nxt

        with torch.no_grad():
            self.mu_hu.copy_(torch.from_numpy(mu_new).to(dev))
            self.knots.copy_(torch.from_numpy(knots_new).to(dev))
            self.inv_w.copy_(torch.from_numpy(inv_w_new).to(dev))
            if top_k_cols is not None:
                if isinstance(top_k_cols, (torch.Tensor, np.ndarray)) and len(top_k_cols) == self.in_dim and (
                    (isinstance(top_k_cols, torch.Tensor) and (top_k_cols.dtype == torch.bool or top_k_cols.is_floating_point()))
                    or (isinstance(top_k_cols, np.ndarray) and (top_k_cols.dtype == np.bool_ or np.issubdtype(top_k_cols.dtype, np.floating)))
                ):
                    m_vec = (torch.as_tensor(top_k_cols, dtype=torch.float32, device=dev).view(self.in_dim) > 0.5).to(torch.float32)
                else:
                    m_vec = torch.zeros(self.in_dim, dtype=torch.float32, device=dev)
                    chosen: List[int] = []
                    for c_idx in top_k_cols:
                        ci = int(c_idx)
                        if 0 <= ci < self.in_dim and ci not in chosen:
                            chosen.append(ci)
                    if self.max_active_cols is not None and len(chosen) > self.max_active_cols:
                        chosen = chosen[: self.max_active_cols]
                    for ci in chosen:
                        m_vec[ci] = 1.0
                if float(m_vec.sum().item()) > 0.0:
                    self.active_col_mask.copy_(m_vec)
        return {
            "in_dim": self.in_dim,
            "n_neg": int(xn_np.shape[0]),
            "n_active_cols": int(round(float(self.active_col_mask.sum().item()))),
            "mu_hu_mean": float(mu_new.mean()),
            "inv_w_max": float(inv_w_new.max()),
        }

    def compute_worst_case_min_dz(
        self,
        z_min: float = -20.0,
        z_max: float = 20.0,
        n_grid: int = 4096,
    ) -> float:
        """Verify monotonicity `dz_fused/dz >= 1.0` across all 4 extreme `(d_pos, d_neg)` corners."""
        with torch.no_grad():
            dev = self.z_thr.device
            w_pos = F.softplus(self.w_slope_raw.float()) * self.alpha_active.float()
            act = self.active_col_mask.float()
            contrib_max = w_pos.sum(dim=-1) * act
            d_pos_max = float((contrib_max * self.is_risk.float()).sum().clamp(0.0, self.m_pos).item())
            d_neg_max = float((contrib_max * (1.0 - self.is_risk.float())).sum().clamp(0.0, self.m_neg).item())

            z_grid = torch.linspace(float(z_min), float(z_max), max(64, int(n_grid)), dtype=torch.float64, device=dev)
            z_thr = float(self.z_thr.item())
            z_off = float(self.z_add_ln2.item()) * math.log(2.0)
            z_rel = z_grid + z_off - z_thr
            r_neg = F.relu(-z_rel)
            r_pos = F.relu(z_rel - 1.5)
            k_neg_f = float(self.k_neg)
            k_pos_f = float(self.k_pos)
            dg_pos = (2.0 * k_neg_f * r_neg) / (1.0 + k_neg_f * r_neg.pow(2)).pow(2)
            dg_neg = -(2.0 * k_pos_f * r_pos) / (1.0 + k_pos_f * r_pos.pow(2)).pow(2)

            corners = (
                (0.0, 0.0),
                (d_pos_max, 0.0),
                (0.0, d_neg_max),
                (d_pos_max, d_neg_max),
                (float(self.m_pos), 0.0),
                (0.0, float(self.m_neg)),
                (float(self.m_pos), float(self.m_neg)),
            )
            min_dz = float("inf")
            for dp, dn in corners:
                slopes = 1.0 + dp * dg_pos - dn * dg_neg
                c_min = float(slopes.min().item())
                if c_min < min_dz:
                    min_dz = c_min
            return float(min_dz)

    def pack_section_f32(self) -> np.ndarray:
        """Serialize full scalars, buffers, active mask, and slopes as finite `<f4`."""
        hdr = np.array([
            float(self.in_dim),
            float(self.n_groups),
            float(self.n_knots),
            float(self.k_neg),
            float(self.k_pos),
            float(self.m_pos),
            float(self.m_neg),
            float(self.alpha_active.item()),
            float(self.z_thr.item()),
            float(self.z_add_ln2.item()),
        ], dtype="<f4")
        arr = np.concatenate([
            hdr,
            self.group_map.detach().cpu().float().numpy().reshape(-1),
            self.mu_hu.detach().cpu().float().numpy().reshape(-1),
            self.knots.detach().cpu().float().numpy().reshape(-1),
            self.inv_w.detach().cpu().float().numpy().reshape(-1),
            self.is_risk.detach().cpu().float().numpy().reshape(-1),
            self.active_col_mask.detach().cpu().float().numpy().reshape(-1),
            self.w_slope_raw.detach().cpu().float().numpy().reshape(-1),
        ]).astype("<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite value in OmniMetaV500Head section pack!")
        return arr

    def load_section_f32(self, arr: np.ndarray) -> None:
        """Restore full scalars, buffers, active mask, and slopes from `<f4` section."""
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if a.size < _META_SEC_SCALARS or not np.all(np.isfinite(a)):
            raise ValueError("Corrupt or non-finite OmniMetaV500Head section!")
        in_d, n_g, n_k = int(round(float(a[0]))), int(round(float(a[1]))), int(round(float(a[2])))
        if in_d != self.in_dim or n_g != self.n_groups or n_k != self.n_knots:
            raise ValueError(f"Meta section shape mismatch: ({in_d},{n_g},{n_k}) vs ({self.in_dim},{self.n_groups},{self.n_knots})")
        expected = _META_SEC_SCALARS + n_g * in_d + 3 * in_d + 3 * in_d * n_k
        if a.size != expected:
            raise ValueError(f"Meta section length {a.size} != {expected}")
        cur = _META_SEC_SCALARS
        def _take(n: int) -> torch.Tensor:
            nonlocal cur
            t = torch.from_numpy(a[cur : cur + n].copy())
            cur += n
            return t
        with torch.no_grad():
            self.k_neg = float(a[3])
            self.k_pos = float(a[4])
            self.m_pos = float(a[5])
            self.m_neg = float(a[6])
            self.alpha_active.fill_(float(a[7]))
            self.z_thr.fill_(float(a[8]))
            self.z_add_ln2.fill_(float(a[9]))
            self.group_map.copy_(_take(n_g * in_d).view(n_g, in_d))
            self.mu_hu.copy_(_take(in_d))
            self.knots.copy_(_take(in_d * n_k).view(in_d, n_k))
            self.inv_w.copy_(_take(in_d * n_k).view(in_d, n_k))
            self.is_risk.copy_(_take(in_d))
            self.active_col_mask.copy_(_take(in_d))
            self.w_slope_raw.copy_(_take(in_d * n_k).view(in_d, n_k))

    def _compute_deltas(self, x: torch.Tensor, group_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        gm = torch.nan_to_num(group_mask.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        feat_m = torch.matmul(gm, self.group_map.float()).clamp(0.0, 1.0)
        any_valid = gm.sum(dim=-1).clamp(0.0, 1.0)
        act = self.active_col_mask.float()
        xm = (xf - self.mu_hu.float()) * feat_m * act + 0.0
        u = F.relu(xm).unsqueeze(-1)
        b = ((u - self.knots.float().unsqueeze(0)) * self.inv_w.float().unsqueeze(0)).clamp(0.0, 1.0)
        w_pos = F.softplus(self.w_slope_raw.float()) * self.alpha_active.float()
        contrib = (b * w_pos.unsqueeze(0)).sum(dim=-1) * act
        d_pos = (contrib * self.is_risk.float()).sum(dim=-1).clamp(0.0, self.m_pos)
        d_neg = (contrib * (1.0 - self.is_risk.float())).sum(dim=-1).clamp(0.0, self.m_neg)
        return any_valid, d_pos, d_neg

    def forward(self, z_base: torch.Tensor, x: torch.Tensor, group_mask: torch.Tensor) -> torch.Tensor:
        zf = torch.nan_to_num(z_base.float(), nan=0.0, posinf=40.0, neginf=-40.0) + 0.0
        z_rel = zf + self.z_add_ln2.float() * float(math.log(2.0)) - self.z_thr.float()
        any_valid, d_pos, d_neg = self._compute_deltas(x, group_mask)
        g_pos = 1.0 / (1.0 + self.k_neg * F.relu(-z_rel).pow(2))
        g_neg = 1.0 / (1.0 + self.k_pos * F.relu(z_rel - 1.5).pow(2))
        delta = any_valid * (g_pos * d_pos - g_neg * d_neg)
        return _canon_zero(zf + delta).to(z_base.dtype)


class OmniMetaV500Head(nn.Module):
    """3 physically isolated Omni-Meta v5.0 heads + full-buffer CRC32C triad pack/unpack."""

    def __init__(self) -> None:
        super().__init__()
        self.meta_t_ai = _IsolatedDualTailGamV500(in_dim=48, n_groups=7, n_knots=3, z_is_centered_3c=True)
        self.meta_t_promo = _IsolatedDualTailGamV500(in_dim=20, n_groups=5, n_knots=3, z_is_centered_3c=False)
        self.meta_av = _IsolatedDualTailGamV500(in_dim=37, n_groups=6, n_knots=1, z_is_centered_3c=False, max_active_cols=8)

    def set_identity_fallback(self) -> None:
        self.meta_t_ai.set_identity_fallback()
        self.meta_t_promo.set_identity_fallback()
        self.meta_av.set_identity_fallback()

    def compute_worst_case_min_dz(
        self,
        z_min: float = -20.0,
        z_max: float = 20.0,
        n_grid: int = 4096,
    ) -> float:
        """Worst-case `min dz_fused/dz` across all 3 isolated Meta heads and all 4 extreme corners."""
        return float(
            min(
                self.meta_t_ai.compute_worst_case_min_dz(z_min=z_min, z_max=z_max, n_grid=n_grid),
                self.meta_t_promo.compute_worst_case_min_dz(z_min=z_min, z_max=z_max, n_grid=n_grid),
                self.meta_av.compute_worst_case_min_dz(z_min=z_min, z_max=z_max, n_grid=n_grid),
            )
        )

    def forward_ai(self, z_ai: torch.Tensor, x48: torch.Tensor, mask7: torch.Tensor) -> torch.Tensor:
        return self.meta_t_ai(z_ai, x48, mask7)

    def forward_promo(self, z_pr: torch.Tensor, x20: torch.Tensor, mask5: torch.Tensor) -> torch.Tensor:
        return self.meta_t_promo(z_pr, x20, mask5)

    def forward_av(self, z_av: torch.Tensor, x37: torch.Tensor, mask6: torch.Tensor) -> torch.Tensor:
        return self.meta_av(z_av, x37, mask6)

    def pack_triad_bytes(self) -> bytes:
        secs: List[bytes] = []
        hdrs: List[bytes] = []
        cursor = META_TRIAD_HEADER_STRUCT.size + 3 * META_TRIAD_SEC_STRUCT.size
        for sub in (self.meta_t_ai, self.meta_t_promo, self.meta_av):
            blob = sub.pack_section_f32().tobytes()
            crc = crc32c_bytes(blob)
            hdrs.append(META_TRIAD_SEC_STRUCT.pack(cursor, len(blob), crc, sub.in_dim))
            secs.append(blob)
            cursor += len(blob)
        hdr = META_TRIAD_HEADER_STRUCT.pack(
            META_TRIAD_MAGIC, 5, 3, cursor, crc32c_bytes(b"".join(hdrs)), b"\x00" * 8
        )
        return hdr + b"".join(hdrs) + b"".join(secs)

    @staticmethod
    def verify_triad_bytes(blob: bytes) -> Dict[str, Any]:
        magic, ver, n_sec, total_len, hdr_crc, _ = META_TRIAD_HEADER_STRUCT.unpack_from(blob, 0)
        if magic != META_TRIAD_MAGIC or ver != 5 or n_sec != 3 or total_len != len(blob):
            raise ValueError("Invalid meta_v500_triad.bin header!")
        sec_off = META_TRIAD_HEADER_STRUCT.size
        sec_raw = blob[sec_off : sec_off + 3 * META_TRIAD_SEC_STRUCT.size]
        if crc32c_bytes(sec_raw) != hdr_crc:
            raise ValueError("meta_v500_triad.bin directory CRC32C mismatch!")
        dims: List[int] = []
        expected_meta = ((48, 7, 3), (20, 5, 3), (37, 6, 1))
        for i in range(3):
            off, ln, crc, dim_i = META_TRIAD_SEC_STRUCT.unpack_from(sec_raw, i * META_TRIAD_SEC_STRUCT.size)
            sec_b = blob[off : off + ln]
            if off < 0 or off + ln > total_len or crc32c_bytes(sec_b) != crc:
                raise ValueError(f"meta_v500_triad.bin section {i} CRC32C mismatch!")
            arr = np.frombuffer(sec_b, dtype="<f4")
            e_d, e_g, e_k = expected_meta[i]
            e_len = _META_SEC_SCALARS + e_g * e_d + 3 * e_d + 3 * e_d * e_k
            if dim_i != e_d or arr.size != e_len or not np.all(np.isfinite(arr)):
                raise ValueError(f"meta_v500_triad.bin section {i} payload invalid!")
            dims.append(dim_i)
        return {"version": ver, "n_sections": n_sec, "total_bytes": total_len, "dims": dims}

    def unpack_triad_bytes(self, blob: bytes) -> "OmniMetaV500Head":
        self.verify_triad_bytes(blob)
        sec_off = META_TRIAD_HEADER_STRUCT.size
        sec_raw = blob[sec_off : sec_off + 3 * META_TRIAD_SEC_STRUCT.size]
        for i, sub in enumerate((self.meta_t_ai, self.meta_t_promo, self.meta_av)):
            off, ln, _crc, _dim_i = META_TRIAD_SEC_STRUCT.unpack_from(sec_raw, i * META_TRIAD_SEC_STRUCT.size)
            sub.load_section_f32(np.frombuffer(blob[off : off + ln], dtype="<f4"))
        return self

    load_triad_bytes = unpack_triad_bytes

    @classmethod
    def from_triad_bytes(cls, blob: bytes) -> "OmniMetaV500Head":
        return cls().unpack_triad_bytes(blob)


# ---------------------------------------------------------------------------
# 9. Unified 6-Block MeguvizOmniV500Model
# ---------------------------------------------------------------------------

class MeguvizOmniV500Model(nn.Module):
    """Unified 6-block MeguvizCAC v5.0.0 ("OmniPrism-V5") model (`57.482M` Opt-2)."""

    def __init__(self, cfg: Optional[V500OmniConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V500OmniConfig.opt2_full()
        # Exact canonical 6-block attribute prefixes matching infer_block_id()
        self.b0_r0 = nn.ModuleDict({
            "r0": R0StarRepASPV500(self.cfg),
            "engram": Engram4H16382V500(self.cfg),
            "eba_ai": EBAHFusionV500(),
            "eba_pr": EBAHFusionV500(),
        })
        self.b1_text = PreLnMmBertBackboneV500(self.cfg, self.b0_r0["engram"])  # type: ignore[arg-type]
        self.b2_aud = ZipS16DualAudioV500(self.cfg)
        self.b3_omni_tmp = OmniFusion2L384V500(self.cfg)
        self.b4_vis = FastViTHDDeepS3V6(self.cfg)
        self.b5_sys2 = System2VerifierV500(self.cfg)
        self.meta_head = OmniMetaV500Head()

    def zero_engram_row0_and_grads(self) -> None:
        self.b0_r0["engram"].zero_engram_row0_and_grads()  # type: ignore[operator]
        r0_m = self.b0_r0["r0"]
        if hasattr(r0_m, "zero_r0_engram_row0_and_grads"):
            r0_m.zero_r0_engram_row0_and_grads()  # type: ignore[operator]

    def set_qat_mode(self, active: bool, codec_map: Optional[Mapping[str, Any]] = None) -> int:
        return set_v500_qat_mode(self, active, codec_map=codec_map)

    def apply_plan_quant_modes_inplace(self, codec_overrides: Optional[Mapping[str, Any]]) -> int:
        return apply_plan_quant_modes_inplace(self, codec_overrides)

    def attach_omni_lora(
        self,
        rank: Optional[int] = None,
        alpha: Optional[float] = None,
        freeze_base: bool = True,
    ) -> int:
        r = int(self.cfg.lora_rank if rank is None else rank)
        a = float(self.cfg.lora_alpha if alpha is None else alpha)
        n_attached = 0
        for blk in self.b1_text.blocks[self.b1_text.tier1_layers :]:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                mod = getattr(blk, name)
                if isinstance(mod, QLoraLinearV500):
                    mod.attach_lora(r, a, freeze_base=freeze_base)
                    n_attached += 1
        self.invalidate_eval_caches()
        return n_attached

    def set_omni_lora_enabled(self, enabled: bool) -> int:
        return self.b1_text.set_omni_lora_enabled(enabled)

    @torch.no_grad()
    def snapshot_whitened_cjk_basis(self) -> torch.Tensor:
        """Snapshot normalized FP64 whitened CJK basis `E_old [N_cjk, emb_dim]` from active ZCA buffers (`b2_aud`/`b4_vis`/`b1_text`)."""
        cjk_end = int(self.cfg.cjk_vocab_end)
        start = CTC_SPECIAL_PREFIX_LEN if cjk_end > CTC_SPECIAL_PREFIX_LEN else 0
        w_all = self.b1_text.word_emb_a.weight.detach().to(torch.float64)
        # Prefer active fitted ZCA on b2_aud / b4_vis (Peak v5.0.0 keeps b1_text.zca_w == I_128!)
        src: Any = self.b1_text
        if float(self.b2_aud.zca_active.item()) > 0.5:
            src = self.b2_aud
        elif float(self.b4_vis.zca_active.item()) > 0.5:
            src = self.b4_vis
        mu = src.zca_mu.detach().to(device=w_all.device, dtype=torch.float64)
        zw = src.zca_w.detach().to(device=w_all.device, dtype=torch.float64)
        ew = torch.matmul(w_all[start:cjk_end] - mu.unsqueeze(0), zw.T)
        inv_n = torch.rsqrt((ew * ew).sum(dim=-1, keepdim=True).clamp_min(1e-8))
        return (ew * inv_n).cpu()

    def fit_and_set_shrinkage_zca(
        self,
        shrinkage_lambda: float = 0.05,
        ref_whitened_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Fit FP64 Shrinkage-ZCA on word_emb_a[8:cjk_end] with optional 128x128 SVD Orthogonal Procrustes."""
        cjk_end = int(self.cfg.cjk_vocab_end)
        start = CTC_SPECIAL_PREFIX_LEN if cjk_end > CTC_SPECIAL_PREFIX_LEN else 0
        w_all = self.b1_text.word_emb_a.weight.detach().to(torch.float64)
        e_fit = w_all[start:cjk_end]
        mu = e_fit.mean(dim=0)
        ec = e_fit - mu.unsqueeze(0)
        cov = torch.matmul(ec.T, ec) / float(max(1, ec.shape[0] - 1))
        lam = min(max(float(shrinkage_lambda), 1e-6), 1.0)
        d = cov.shape[0]
        avg_var = (torch.trace(cov) / float(max(1, d))).clamp_min(1e-8)
        cov_s = (1.0 - lam) * cov + lam * avg_var * torch.eye(d, device=cov.device, dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(cov_s)
        evals = evals.clamp_min(1e-8)
        zca_w = torch.matmul(evecs * torch.rsqrt(evals).unsqueeze(0), evecs.T)

        procrustes_applied = False
        cos_before: Optional[float] = None
        cos_after: Optional[float] = None
        if ref_whitened_emb is not None:
            ref_t = ref_whitened_emb.detach()
            if tuple(ref_t.shape) == (cjk_end, d):
                ref_t = ref_t[start:cjk_end]
            elif tuple(ref_t.shape) != (cjk_end - start, d):
                raise ValueError(
                    f"Procrustes ref_whitened_emb shape mismatch: got {tuple(ref_t.shape)}, "
                    f"expected ({cjk_end - start}, {d}) or ({cjk_end}, {d})"
                )
            e_old = ref_t.to(device=cov.device, dtype=torch.float64)
            e_old = e_old * torch.rsqrt((e_old * e_old).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            e_new = torch.matmul(ec, zca_w.T)
            e_new = e_new * torch.rsqrt((e_new * e_new).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            cos_before = float((e_new * e_old).sum(dim=-1).mean().item())
            u_svd, _s_svd, vt_svd = torch.linalg.svd(torch.matmul(e_new.T, e_old), full_matrices=False)
            q_orth = torch.matmul(u_svd, vt_svd)
            # Align basis: (ec @ zca_w.T) @ q_orth = ec @ (q_orth.T @ zca_w).T (exact norm invariance!)
            zca_w = torch.matmul(q_orth.T, zca_w)
            e_aligned = torch.matmul(e_new, q_orth)
            cos_after = float((e_aligned * e_old).sum(dim=-1).mean().item())
            procrustes_applied = True

        ew = torch.matmul(w_all[:cjk_end] - mu.unsqueeze(0), zca_w.T)
        inv_norm = torch.rsqrt((ew * ew).sum(dim=-1).clamp_min(1e-8))
        if start > 0:
            inv_norm[:start] = 0.0
        zw32 = zca_w.to(torch.float32)
        mu32 = mu.to(torch.float32)
        in32 = inv_norm.to(torch.float32)
        with torch.no_grad():
            self.b1_text.zca_w.copy_(zw32.to(self.b1_text.zca_w.device))
            self.b1_text.zca_mu.copy_(mu32.to(self.b1_text.zca_mu.device))
            self.b1_text.zca_inv_norm_white.copy_(in32.to(self.b1_text.zca_inv_norm_white.device))
            for sub in (self.b2_aud, self.b4_vis):
                sub.zca_w.copy_(zw32.to(sub.zca_w.device))
                sub.zca_mu.copy_(mu32.to(sub.zca_mu.device))
                sub.zca_inv_norm_white.copy_(in32.to(sub.zca_inv_norm_white.device))
                sub.zca_active.fill_(1.0)
        return {
            "cjk_end": cjk_end,
            "start": start,
            "shrinkage_lambda": lam,
            "eig_min": float(evals.min().item()),
            "eig_max": float(evals.max().item()),
            "procrustes_applied": procrustes_applied,
            "procrustes_mean_cos_before": cos_before,
            "procrustes_mean_cos_after": cos_after,
        }

    def init_from_mmbert_small(
        self,
        mmbert_dir: Union[str, Path],
        *,
        vocab_path: Optional[Union[str, Path]] = None,
        reinit_text_adapters: bool = False,
    ) -> Dict[str, Any]:
        """Copy monotonic 12-layer weights + exact Rank-128 SVD embeddings & SubLN=0.35 from offline jhu-clsp/mmBERT-small."""
        root = Path(mmbert_dir)
        if not root.exists():
            raise FileNotFoundError(f"Offline mmBERT-small dir not found: {root}")
        sd: Dict[str, torch.Tensor] = {}
        sf_files = sorted(root.glob("*.safetensors"))
        if sf_files:
            from safetensors.torch import load_file
            for sf in sf_files:
                sd.update(load_file(str(sf), device="cpu"))
        else:
            pt_files = sorted(root.glob("*.bin")) + sorted(root.glob("*.pt"))
            if not pt_files:
                raise FileNotFoundError(f"No .safetensors or .bin checkpoint found under {root}")
            for pf in pt_files:
                obj = torch.load(str(pf), map_location="cpu", weights_only=True)
                if isinstance(obj, Mapping):
                    sd.update({str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)})

        def _find_key(*cands: str) -> Optional[torch.Tensor]:
            for ck in cands:
                if ck in sd:
                    return sd[ck]
            return None

        if self.b1_text.n_layers != 12:
            raise ValueError(f"init_from_mmbert_small requires 12 text layers, got {self.b1_text.n_layers}")
        dim = self.b1_text.dim
        ffn_dim = self.b1_text.blocks[0].ffn_dim
        n_copied = 0
        pairs: List[Tuple[int, int]] = []
        svd_info: Dict[str, Any] = {"applied": False}

        emb_norm_w = _find_key(
            "embeddings.norm.weight",
            "model.embeddings.norm.weight",
            "encoder.embeddings.norm.weight",
        )
        tok_emb_w = _find_key(
            "embeddings.tok_embeddings.weight",
            "model.embeddings.tok_embeddings.weight",
            "encoder.embeddings.tok_embeddings.weight",
        )

        with torch.no_grad():
            # 1. Exact Rank-128 SVD transfer of mmBERT-small tok_embeddings -> 12K WordPiece word_emb_a / word_proj
            if vocab_path is not None and Path(vocab_path).is_file():
                if tok_emb_w is None or emb_norm_w is None:
                    raise KeyError(
                        f"Missing mmBERT tok_embeddings.weight or embeddings.norm.weight in {root} "
                        f"(tok={tok_emb_w is not None}, norm={emb_norm_w is not None})"
                    )
                if tuple(emb_norm_w.shape) != (dim,) or int(tok_emb_w.shape[1]) != dim:
                    raise ValueError(
                        f"mmBERT embedding dim mismatch: tok={tuple(tok_emb_w.shape)}, norm={tuple(emb_norm_w.shape)}, expected dim={dim}"
                    )
                tok_json_p = root / "tokenizer.json"
                if not tok_json_p.is_file():
                    raise FileNotFoundError(f"Missing mmBERT tokenizer.json in {root}")
                mm_tk_raw = json.loads(tok_json_p.read_text(encoding="utf-8"))
                mm_v_obj = mm_tk_raw.get("model", {}).get("vocab", {})
                if isinstance(mm_v_obj, dict):
                    mm_vocab: Dict[str, int] = {str(k): int(v) for k, v in mm_v_obj.items()}
                elif isinstance(mm_v_obj, list):
                    mm_vocab = {str(item[0]): idx for idx, item in enumerate(mm_v_obj) if isinstance(item, (list, tuple)) and item}
                else:
                    mm_vocab = {}
                for ad in mm_tk_raw.get("added_tokens", []):
                    if isinstance(ad, Mapping) and "content" in ad and "id" in ad:
                        mm_vocab[str(ad["content"])] = int(ad["id"])
                mm_fast_tok = None
                try:
                    from tokenizers import Tokenizer as _HfTok
                    mm_fast_tok = _HfTok.from_file(str(tok_json_p))
                except Exception:
                    mm_fast_tok = None

                wp_raw = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
                wp_v_obj = wp_raw.get("vocab", wp_raw.get("model", {}).get("vocab", wp_raw))
                v_dst = int(self.b1_text.word_emb_a.weight.shape[0])
                id_to_wp: List[str] = [""] * v_dst
                if isinstance(wp_v_obj, dict):
                    for tk_s, tk_i in wp_v_obj.items():
                        ii = int(tk_i)
                        if 0 <= ii < v_dst:
                            id_to_wp[ii] = str(tk_s)
                elif isinstance(wp_v_obj, list):
                    for ii, tk_s in enumerate(wp_v_obj[:v_dst]):
                        id_to_wp[ii] = str(tk_s)

                te_f = tok_emb_w.float()
                special_ids = {int(mm_vocab.get(s, -1)) for s in ("<pad>", "<eos>", "<bos>", "<unk>", "<mask>")}
                med_norm = float(te_f[: min(65536, te_f.shape[0])].norm(dim=-1).median().item())
                mean_vec = te_f[10 : min(65536, te_f.shape[0])].mean(dim=0)
                special_map = {
                    "[CLS]": mm_vocab.get("<bos>", 2),
                    "[SEP]": mm_vocab.get("<eos>", 1),
                    "[UNK]": mm_vocab.get("<unk>", 3),
                    "[MASK]": mm_vocab.get("<mask>", 4),
                }
                e_12k = torch.zeros((v_dst, dim), dtype=torch.float32)
                n_exact = 0
                n_subword = 0
                n_fallback = 0
                for ti in range(1, v_dst):
                    tk_s = id_to_wp[ti]
                    if tk_s in special_map and 0 <= int(special_map[tk_s]) < te_f.shape[0]:
                        e_12k[ti] = te_f[int(special_map[tk_s])]
                        n_exact += 1
                        continue
                    is_cont = tk_s.startswith("##")
                    s_clean = tk_s[2:] if is_cont else tk_s
                    cands_k = (s_clean, "\u2581" + s_clean) if is_cont else ("\u2581" + s_clean, s_clean, tk_s)
                    hit_id = -1
                    for ck in cands_k:
                        if ck in mm_vocab and 0 <= mm_vocab[ck] < te_f.shape[0]:
                            hit_id = mm_vocab[ck]
                            break
                    if hit_id >= 0:
                        e_12k[ti] = te_f[hit_id]
                        n_exact += 1
                        continue
                    sub_ids: List[int] = []
                    if mm_fast_tok is not None and s_clean:
                        try:
                            enc_ids = [
                                int(x) for x in mm_fast_tok.encode(s_clean, add_special_tokens=False).ids
                                if 0 <= int(x) < te_f.shape[0] and int(x) not in special_ids
                            ]
                            sub_ids = enc_ids
                        except Exception:
                            sub_ids = []
                    if not sub_ids and s_clean:
                        for ch in s_clean:
                            cid = mm_vocab.get(ch, mm_vocab.get("\u2581" + ch, -1))
                            if 0 <= cid < te_f.shape[0]:
                                sub_ids.append(cid)
                    if sub_ids:
                        v_pool = te_f[sub_ids].mean(dim=0)
                        vn = float(v_pool.norm().item())
                        if vn > 1e-6:
                            v_pool = v_pool * (med_norm / vn)
                        e_12k[ti] = v_pool
                        n_subword += 1
                    else:
                        e_12k[ti] = mean_vec
                        n_fallback += 1

                # Center-First LN in R^384 (matching _pf_ln_v500 at runtime; do NOT apply emb_norm_w here — folded into L0 QKV!)
                e_12k_ln = _pf_ln_v500(e_12k, 1e-5)
                e_12k_ln[0].zero_()
                r_emb = int(self.b1_text.word_emb_a.weight.shape[1])
                # Plan-B.6 (#850/#851 Guard #4): CJK/common-weighted Rank-128 subspace with EXACT unweighted orthogonal projection!
                cjk_cut = min(v_dst, 8192)
                w_row = torch.ones((v_dst,), dtype=torch.float32)
                w_row[0] = 0.0
                if cjk_cut > 1:
                    w_row[1:cjk_cut] = 2.5
                _, _, vh_s = torch.linalg.svd(e_12k_ln * w_row.unsqueeze(1), full_matrices=False)
                v_128 = vh_s[:r_emb, :].T
                c_128 = e_12k_ln @ v_128
                c_128[0].zero_()
                # Balance wa_std === wp_std exactly and cap peak_ab <= 4.0 (100% invariant under _pf_ln_v500!)
                c_std = float(c_128[1:].std().clamp_min(1e-6).item()) if v_dst > 1 else 1.0
                v_std = float(v_128.std().clamp_min(1e-6).item())
                bal = math.sqrt(v_std / c_std)
                wa_new = c_128 * bal
                wa_new[0].zero_()
                wp_new = v_128 / bal
                peak_ab = max(float(wa_new.abs().max().item()), float(wp_new.abs().max().item()))
                if peak_ab > 4.0:
                    sc_cap = 4.0 / peak_ab
                    wa_new = wa_new * sc_cap
                    wp_new = wp_new * sc_cap
                if (not torch.isfinite(wa_new).all()) or (not torch.isfinite(wp_new).all()):
                    raise RuntimeError("Non-finite SVD embedding weights in init_from_mmbert_small!")
                if float(wa_new.abs().max().item()) >= 10.0 or float(wp_new.abs().max().item()) >= 10.0:
                    raise RuntimeError(
                        f"SVD embedding absmax >= 10.0: wa={wa_new.abs().max().item():.3f}, wp={wp_new.abs().max().item():.3f}"
                    )
                self.b1_text.word_emb_a.weight.copy_(wa_new.to(self.b1_text.word_emb_a.weight.dtype))
                self.b1_text.word_proj.weight.copy_(wp_new.to(self.b1_text.word_proj.weight.dtype))
                n_copied += 2
                var_kept = float((c_128[1:].square().sum() / e_12k_ln[1:].square().sum().clamp_min(1e-6)).item()) if v_dst > 1 else 1.0
                cjk_var_kept = (
                    float((c_128[1:cjk_cut].square().sum() / e_12k_ln[1:cjk_cut].square().sum().clamp_min(1e-6)).item())
                    if cjk_cut > 1 else var_kept
                )
                svd_info = {
                    "applied": True,
                    "rank": r_emb,
                    "var_explained": round(var_kept, 4),
                    "cjk_var_explained": round(cjk_var_kept, 4),
                    "n_exact": n_exact,
                    "n_subword": n_subword,
                    "n_fallback": n_fallback,
                    "wa_std": round(float(wa_new[1:].std().item()), 4),
                    "wp_std": round(float(wp_new.std().item()), 4),
                }

            # 2. Copy monotonic 12L mmBERT-small weights, fold embeddings.norm.weight into L0 QKV, set SubLN=0.35
            emb_gamma_col = emb_norm_w.float().unsqueeze(0) if emb_norm_w is not None else None
            for dst_i, src_i in enumerate(MMBERT_12L_SRC_INDICES):
                p_list = (
                    f"layers.{src_i}.",
                    f"model.layers.{src_i}.",
                    f"encoder.layers.{src_i}.",
                    f"model.encoder.layers.{src_i}.",
                )
                wqkv = _find_key(*(f"{p}attn.Wqkv.weight" for p in p_list))
                wo = _find_key(*(f"{p}attn.Wo.weight" for p in p_list))
                ln1_w = _find_key(*(f"{p}attn_norm.weight" for p in p_list))
                ln2_w = _find_key(*(f"{p}mlp_norm.weight" for p in p_list))
                wi = _find_key(*(f"{p}mlp.Wi.weight" for p in p_list))
                wdown = _find_key(*(f"{p}mlp.Wo.weight" for p in p_list))
                if wqkv is None or wo is None or wi is None or wdown is None:
                    raise KeyError(f"Missing ModernBERT weights for source layer {src_i} in {root}")
                if tuple(wqkv.shape) != (3 * dim, dim) or tuple(wo.shape) != (dim, dim):
                    raise ValueError(f"Dim mismatch at mmBERT layer {src_i}: Wqkv={tuple(wqkv.shape)}, Wo={tuple(wo.shape)}, expected dim={dim}")
                if tuple(wi.shape) != (2 * ffn_dim, dim) or tuple(wdown.shape) != (dim, ffn_dim):
                    raise ValueError(f"FFN mismatch at mmBERT layer {src_i}: Wi={tuple(wi.shape)}, Wo={tuple(wdown.shape)}, expected ({2*ffn_dim},{dim})/({dim},{ffn_dim})")
                blk = self.b1_text.blocks[dst_i]
                q_w, k_w, v_w = torch.chunk(wqkv.float(), 3, dim=0)
                if dst_i == 0 and emb_gamma_col is not None:
                    # Bit-exact fold of ModernBERT embeddings.norm.weight into L0 Q/K/V (0 new tensors!)
                    q_w = q_w * emb_gamma_col
                    k_w = k_w * emb_gamma_col
                    v_w = v_w * emb_gamma_col
                blk.q_proj.weight.copy_(q_w.to(blk.q_proj.weight.dtype))
                blk.k_proj.weight.copy_(k_w.to(blk.k_proj.weight.dtype))
                blk.v_proj.weight.copy_(v_w.to(blk.v_proj.weight.dtype))
                blk.o_proj.weight.copy_(wo.float().to(blk.o_proj.weight.dtype))
                n_copied += 4
                if dst_i > 0 and ln1_w is not None and isinstance(blk.ln1, NoBiasLayerNormV500):
                    if tuple(ln1_w.shape) != (dim,):
                        raise ValueError(f"attn_norm dim mismatch at layer {src_i}: {tuple(ln1_w.shape)}")
                    blk.ln1.weight.copy_(ln1_w.float().to(blk.ln1.weight.dtype))
                    n_copied += 1
                if ln2_w is not None:
                    if tuple(ln2_w.shape) != (dim,):
                        raise ValueError(f"mlp_norm dim mismatch at layer {src_i}: {tuple(ln2_w.shape)}")
                    blk.ln2.weight.copy_(ln2_w.float().to(blk.ln2.weight.dtype))
                    n_copied += 1
                # HF ModernBertMLP uses 1:1 [h_act, h_lin] order — copy directly!
                blk.ffn_up.weight.copy_(wi.float().to(blk.ffn_up.weight.dtype))
                blk.ffn_down.weight.copy_(wdown.float().to(blk.ffn_down.weight.dtype))
                # Calibrate SubLN gain to 0.35 (matches ModernBERT internal RMS ~0.30, prevents 3.3x branch blast!)
                blk.attn_sub_ln.weight.fill_(0.35)
                blk.ffn_sub_ln.weight.fill_(0.35)
                n_copied += 2
                pairs.append((dst_i, src_i))
            fn_w = _find_key(
                "final_norm.weight",
                "model.final_norm.weight",
                "encoder.final_norm.weight",
                "model.encoder.final_norm.weight",
            )
            if fn_w is not None and tuple(fn_w.shape) == (dim,):
                self.b1_text.final_norm.weight.copy_(fn_w.float().to(self.b1_text.final_norm.weight.dtype))
                n_copied += 1

            # 3. Cleanly re-init b1_text non-mmBERT adapters/heads + b0_r0.engram on fresh text basin (NEVER touches .lora_ or b2..b5!)
            if reinit_text_adapters:
                for blk in self.b1_text.blocks:
                    blk.headwise_gate.weight.zero_()
                    if blk.headwise_gate.bias is not None:
                        blk.headwise_gate.bias.fill_(2.0)
                    if blk.conv_pre_attn is not None:
                        blk.conv_pre_attn.zero_()
                    if blk.conv_pre_ffn is not None:
                        blk.conv_pre_ffn.zero_()
                    if blk.vres_logit is not None and blk.vres_anchor is not None:
                        blk.vres_logit.fill_(-3.0 - 0.05 * float(blk.vres_anchor))
                self.b1_text.tok_side_norm.weight.fill_(1.0)
                nn.init.kaiming_uniform_(self.b1_text.tok_side_fc1.weight, a=math.sqrt(5))
                if self.b1_text.tok_side_fc1.bias is not None:
                    self.b1_text.tok_side_fc1.bias.zero_()
                nn.init.normal_(self.b1_text.tok_side_fc2.weight, mean=0.0, std=0.015)
                if self.b1_text.tok_side_fc2.bias is not None:
                    self.b1_text.tok_side_fc2.bias.zero_()
                for h_mod in (
                    self.b1_text.ai_norm, self.b1_text.ai_fc, self.b1_text.ai_cls3,
                    self.b1_text.ai_depth_router, self.b1_text.ai_cadence, self.b1_text.ai_span_holo, self.b1_text.ai_raid32,
                    self.b1_text.pr_norm, self.b1_text.pr_fc, self.b1_text.pr_cls3, self.b1_text.pr_span_holo,
                ):
                    for sub in h_mod.modules():
                        if isinstance(sub, NoBiasLayerNormV500) or isinstance(sub, RMSNormV500):
                            sub.weight.fill_(1.0)
                        elif isinstance(sub, (QLoraLinearV500, nn.Linear)):
                            if getattr(sub, "init_mode", "") == "zero":
                                sub.weight.zero_()
                            else:
                                nn.init.kaiming_uniform_(sub.weight, a=math.sqrt(5))
                            if sub.bias is not None:
                                sub.bias.zero_()
                        elif isinstance(sub, (QConv1dV500, nn.Conv1d)):
                            nn.init.kaiming_uniform_(sub.weight, a=math.sqrt(5))
                            if sub.bias is not None:
                                sub.bias.zero_()
                # Restore symmetry-breaking depth-router biases & span-holo raw nn.Parameters
                dr = self.b1_text.ai_depth_router
                if dr.fc2.bias is not None:
                    dr.fc2.bias.zero_()
                    nl_dr = int(dr.n_layers)
                    if nl_dr >= 12:
                        dr.fc2.bias[1] = 2.4
                        dr.fc2.bias[nl_dr + 5] = 2.4
                        dr.fc2.bias[2 * nl_dr + 8] = 2.4
                    elif nl_dr >= 2:
                        dr.fc2.bias[0] = 2.4
                        dr.fc2.bias[nl_dr] = 2.4
                        dr.fc2.bias[3 * nl_dr - 1] = 2.4
                self.b1_text.ai_span_holo.skip_w.zero_()
                self.b1_text.pr_span_holo.skip_w.zero_()
                if int(self.b1_text.pr_span_holo.n_skips) > 0:
                    self.b1_text.pr_span_holo.skip_w[-1] = 2.4
                eg_mod = self.b0_r0["engram"]
                for tbl in (eg_mod.emb_bi0, eg_mod.emb_bi1, eg_mod.emb_tri0, eg_mod.emb_tri1):
                    nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
                    tbl.weight[0].zero_()
                eg_mod.norm.weight.fill_(1.0)
                nn.init.normal_(eg_mod.proj.weight, mean=0.0, std=0.01)
                eg_mod.gate.weight.zero_()
                if eg_mod.gate.bias is not None:
                    eg_mod.gate.bias.fill_(-1.5)
                eg_mod.zero_engram_row0_and_grads()
        self.invalidate_eval_caches()
        return {
            "mmbert_dir": str(root),
            "layers_mapped": pairs,
            "n_copied": n_copied,
            "svd_embed": svd_info,
            "sub_ln_init": 0.35,
            "l0_emb_norm_folded": bool(emb_gamma_col is not None),
            "reinit_text_adapters": bool(reinit_text_adapters),
        }

    def fold_lora_weff_inplace(self, *, include_b1_text: bool = False) -> int:
        """Fold non-b1_text LoRA deltas; keep b1_text Omni-LoRA unfolded in Block 3 by default."""
        b1_ids = set(id(m) for m in self.b1_text.modules()) if (not include_b1_text) else set()
        n_folded = 0
        for mod in self.modules():
            if id(mod) in b1_ids:
                continue
            if isinstance(mod, QLoraLinearV500) and mod.fold_lora_inplace():
                n_folded += 1
        self.invalidate_eval_caches()
        return n_folded

    def reparameterize_inplace(self) -> int:
        n = int(self.b4_vis.reparameterize_inplace())
        r0_m = self.b0_r0["r0"]
        if hasattr(r0_m, "fuse_repconv_inplace"):
            n += int(r0_m.fuse_repconv_inplace())  # type: ignore[operator]
        self.invalidate_eval_caches()
        return n

    def apply_mgvz12a_roundtrip_inplace(
        self,
        codec_map: Optional[Mapping[str, Any]] = None,
        *,
        codec_overrides: Optional[Mapping[str, Any]] = None,
        prefix_scope: Optional[Union[str, Sequence[str]]] = None,
        block_ids: Optional[Sequence[int]] = None,
    ) -> int:
        """Apply exact in-memory `MGVZ12-A v2.1` pack->unpack roundtrip in-place.

        Supports explicit `codec_overrides` (auto-unwrapping outer plan dicts containing
        `"codec_overrides"`), includes `.lora_a`/`.lora_b`, biases, norms, and `zca_*`,
        and respects `prefix_scope` / `block_ids` without leaking via `mod.quant_mode`.
        """
        raw_ov = codec_overrides if codec_overrides is not None else codec_map
        ov_explicit = _unwrap_codec_overrides_v500(raw_ov) if raw_ov is not None else None

        dw_weight_keys: Set[str] = set()
        mod_quant_map: Dict[str, str] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, (QConv1dV500, QConv2dV500)) and int(getattr(mod, "groups", 1)) > 1:
                dw_weight_keys.add(f"{name}.weight")
            if isinstance(mod, (QLoraLinearV500, QConv1dV500, QConv2dV500, QEmbeddingV500)):
                mod_quant_map[f"{name}.weight"] = str(mod.quant_mode)

        prefixes: Optional[Tuple[str, ...]] = None
        if prefix_scope is not None:
            prefixes = (prefix_scope,) if isinstance(prefix_scope, str) else tuple(str(p) for p in prefix_scope)
        blk_set: Optional[Set[int]] = {int(b) for b in block_ids} if block_ids is not None else None

        def _in_scope(key: str) -> bool:
            if "train_aux_" in key or key.startswith(("rope_cos", "rope_sin")):
                return False
            if blk_set is not None and infer_block_id(key) not in blk_set:
                return False
            if prefixes is not None and not any(key.startswith(p) for p in prefixes):
                return False
            return True

        sd_live = self.state_dict()
        pack_sd: Dict[str, torch.Tensor] = {}
        eff_ov: Dict[str, str] = {}
        for k, t in sd_live.items():
            if not _in_scope(k):
                continue
            if (not isinstance(t, torch.Tensor)) or (not t.is_floating_point()):
                continue
            pack_sd[k] = t.detach().cpu().float()
            if k in dw_weight_keys:
                eff_ov[k] = "fp16"
            elif ov_explicit is not None:
                if k in ov_explicit:
                    eff_ov[k] = validate_no_u4_codec(ov_explicit[k])
                elif k.endswith((".lora_a", ".lora_b")):
                    eff_ov[k] = "fp16"
                elif k.endswith(".zca_w"):
                    eff_ov[k] = "f32_exact"
                elif t.ndim < 2 or int(t.numel()) < 4096:
                    eff_ov[k] = "fp16"
                else:
                    eff_ov[k] = "w8"
            else:
                if k in mod_quant_map:
                    eff_ov[k] = validate_no_u4_codec(mod_quant_map[k])
                elif k.endswith((".lora_a", ".lora_b")):
                    eff_ov[k] = "fp16"
                elif k.endswith(".zca_w"):
                    eff_ov[k] = "f32_exact"
                elif t.ndim < 2 or int(t.numel()) < 4096:
                    eff_ov[k] = "fp16"
                else:
                    eff_ov[k] = "w8"

        if not pack_sd:
            return 0

        packed = pack_mgvz12a_v21(pack_sd, out_path=None, codec_overrides=eff_ov, align_log2=8, canon_ver=5)
        _meta, unpacked = unpack_mgvz12a_v21(packed["blob"], return_torch=True)

        n_rt = 0
        with torch.no_grad():
            for k, t_rt in unpacked.items():
                dst_t = sd_live.get(k)
                if dst_t is not None and dst_t.is_floating_point():
                    dst_t.copy_(t_rt.to(device=dst_t.device, dtype=dst_t.dtype))
                    n_rt += 1
            for name, mod in self.named_modules():
                if isinstance(mod, QLoraLinearV500) and mod.lora_a is not None and mod.lora_b is not None:
                    if _in_scope(f"{name}.weight") or _in_scope(f"{name}.lora_a") or _in_scope(f"{name}.lora_b"):
                        mod.refresh_lora_buffers()
        self.zero_engram_row0_and_grads()
        self.invalidate_eval_caches()
        return n_rt

    def invalidate_eval_caches(self) -> None:
        for mod in self.modules():
            if isinstance(mod, QLoraLinearV500) and mod.lora_a is not None and mod.lora_b is not None:
                mod.refresh_lora_buffers()
        _tl.invalidate_scoped_eval_cache(self)
        _tl.invalidate_scoped_eval_cache(self.b1_text)
        _tl.invalidate_scoped_eval_cache(self.b3_omni_tmp)

    def forward_text(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
        tok_side20: Optional[torch.Tensor] = None,
        *,
        mode: str = "auto",
        return_features: bool = False,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        r0_res = self.b0_r0["r0"](token_ids, attn_mask, eg_ids, return_full=True)  # type: ignore[operator]
        z_r0_ai, z_r0_pr, r0_span_ai, r0_span_pr, p_apd_safe = r0_res
        x = self.b1_text._embed_tokens(token_ids, attn_mask, eg_ids, tok_side20)
        h_last, skip_toks, h_t1 = self.b1_text.forward_blocks(x, attn_mask, mode=mode, use_lora=False)
        out = self.b1_text.forward_readouts(
            h_last,
            attn_mask,
            skip_toks=skip_toks,
            tok_side20=tok_side20,
            temperature=temperature,
            return_span_aux=return_features,
        )
        out["z_r0"] = _canon_zero(z_r0_ai)
        out["z_r0_pr"] = _canon_zero(z_r0_pr)
        out["r0_span_ai"] = _canon_zero(r0_span_ai)
        out["r0_span_pr"] = _canon_zero(r0_span_pr)
        out["p_apd_safe"] = _canon_zero(p_apd_safe)
        if h_t1 is not None:
            out["h_l5"] = h_t1
        elif skip_toks:
            t1_i = min(self.b1_text.tier1_layers - 1, len(skip_toks) - 1)
            out["h_l5"] = skip_toks[max(0, t1_i)]
        else:
            out["h_l5"] = h_last
        out["h_last"] = h_last
        if return_features:
            out["skip_toks"] = skip_toks  # type: ignore[assignment]
        return out

    def forward_audio(
        self,
        mel: torch.Tensor,
        mel_mask: Optional[torch.Tensor] = None,
        *,
        ring_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.b2_aud(mel, mel_mask, ring_state=ring_state, tie_word_emb=self.b1_text.word_emb_a.weight)

    def forward_vision(
        self,
        frames: torch.Tensor,
        *,
        spatial_prior_bias: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.b4_vis(frames, spatial_prior_bias=spatial_prior_bias, tie_word_emb=self.b1_text.word_emb_a.weight)

    def forward_omni(
        self,
        batch: Mapping[str, Any],
        *,
        stage: Optional[str] = None,
        is_live: bool = False,
        live_mode: Optional[bool] = None,
        live_causal: Optional[bool] = None,
        run_sys2: bool = False,
        mode: str = "auto",
        bwd_start_layer: int = 0,
        base_frozen: bool = False,
        recompute_ffn_up: bool = False,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del stage, return_aux
        live = bool(is_live or (live_mode is True) or (live_causal is True))
        mel = batch["mel"]
        mel_mask = batch.get("mel_mask")
        aud_out = self.forward_audio(mel, mel_mask)
        B = mel.shape[0]
        dev = mel.device
        dt = aud_out["aud_tok"].dtype

        # Vision input: canonical "vis_images" (+ "frames"/"vis_frames" aliases)
        frames = batch.get("vis_images")
        if frames is None:
            frames = batch.get("frames")
        if frames is None:
            frames = batch.get("vis_frames")
        if frames is None:
            frames = torch.zeros((B, 1, 3, 64, 64), dtype=dt, device=dev)
        if frames.ndim == 4:
            frames = frames.unsqueeze(1)
        Nf = frames.shape[1]
        spb = batch.get("vis_spatial_prior_bias")
        if spb is None:
            spb = batch.get("spatial_prior_bias")
        spb_flat = spb.reshape(B * Nf, spb.shape[-2], spb.shape[-1]) if (spb is not None and spb.ndim == 4) else spb
        vis_raw = self.forward_vision(frames.reshape(B * Nf, *frames.shape[2:]), spatial_prior_bias=spb_flat)
        K = self.b4_vis.k_q
        vis_tok = vis_raw["vis_tok"].reshape(B, Nf * K, self.cfg.dim)
        vis_mask_raw = batch.get("vis_frame_mask")
        if vis_mask_raw is None:
            vis_mask_raw = batch.get("vis_mask")
        if vis_mask_raw is None:
            vis_frame_m = torch.ones((B, Nf), dtype=dt, device=dev)
            vis_mask = torch.ones((B, Nf * K), dtype=dt, device=dev)
        elif vis_mask_raw.shape[1] == Nf:
            vis_frame_m = vis_mask_raw.to(dt)
            vis_mask = vis_frame_m.unsqueeze(-1).expand(B, Nf, K).reshape(B, Nf * K)
        else:
            vis_mask = vis_mask_raw.to(dt)
            vis_frame_m = vis_mask.reshape(B, Nf, K).amax(dim=-1)
        vf_m = vis_frame_m.unsqueeze(-1)  # [B, Nf, 1]
        cbm_vis2 = (vis_raw["cbm_vis2"].reshape(B, Nf, 2) * vf_m).sum(dim=1) / vf_m.sum(dim=1).clamp_min(1.0)
        n_roi_per_f = int(vis_raw["feat_roi"].shape[1])
        roi_mask = vis_frame_m.unsqueeze(-1).expand(B, Nf, n_roi_per_f).reshape(B, Nf * n_roi_per_f)
        feat_roi = vis_raw["feat_roi"].reshape(B, Nf * n_roi_per_f, self.cfg.dim) * roi_mask.unsqueeze(-1)

        # PageText cached L0..L5 (accepts both #522 and #528 batch key aliases!)
        p_ids = batch.get("page_input_ids", batch.get("token_ids"))
        p_mask = batch.get("page_attn_mask", batch.get("attn_mask"))
        p_eg = batch.get("page_engram_ids", batch.get("eg_ids"))
        p_ts = batch.get("page_tok_side20", batch.get("tok_side20"))
        if p_ids is None:
            p_ids = torch.zeros((B, 4), dtype=torch.int64, device=dev)
            p_mask = torch.zeros((B, 4), dtype=dt, device=dev)
        if p_mask is None:
            p_mask = torch.ones_like(p_ids, dtype=dt)
        page_h6 = self.b1_text.forward_page_l05(p_ids, p_mask, p_eg, p_ts)

        # Unified 50Hz integer positions (canonical "q_aud_pos" / "vis_frame_pos" + aliases)
        Na = aud_out["aud_tok"].shape[1]
        Nv = vis_tok.shape[1]
        aud_pos = batch.get("q_aud_pos", batch.get("aud_pos", batch.get("aud_pos_ids")))
        if aud_pos is None or aud_pos.shape[1] != Na:
            aud_pos = torch.arange(Na, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, -1) * 16.0
        else:
            aud_pos = aud_pos.to(torch.float32)
        vis_pos = batch.get("vis_frame_pos")
        if vis_pos is None:
            vis_pos = batch.get("vis_pos")
        if vis_pos is None:
            f_pos = torch.arange(Nf, dtype=torch.float32, device=dev) * float(TMROPE_TICK_HZ)
            vis_pos = f_pos.unsqueeze(-1).expand(Nf, K).reshape(1, Nv).expand(B, -1)
        elif vis_pos.shape[1] == Nf:
            vis_pos = vis_pos.to(torch.float32).unsqueeze(-1).expand(B, Nf, K).reshape(B, Nv)
        else:
            vis_pos = vis_pos.to(torch.float32)

        if "out_sec" in batch:
            out_sec = int(batch["out_sec"])
        elif "promo_y" in batch and batch["promo_y"].ndim >= 2:
            out_sec = int(batch["promo_y"].shape[1])
        else:
            out_sec = 60 if self.cfg.dim == 384 else 8
        # Split-Depth L6..L11 joint pass with isolated Omni-LoRA (pure text untouched!)
        Np = page_h6.shape[1]
        m_a_u = aud_out["aud_tok"] + self.b3_omni_tmp.mod_emb[0].to(dt).view(1, 1, -1)
        m_v_u = vis_tok + self.b3_omni_tmp.mod_emb[1].to(dt).view(1, 1, -1)
        m_p_u = page_h6 + self.b3_omni_tmp.mod_emb[2].to(dt).view(1, 1, -1)
        x_u = torch.cat([m_a_u, m_v_u, m_p_u], dim=1)
        mask_u = torch.cat([aud_out["aud_mask"].to(dt), vis_mask.to(dt), p_mask.to(dt)], dim=1)
        pos_origin = aud_pos[:, :1]
        pos_u = torch.cat([aud_pos, vis_pos, torch.zeros((B, Np), dtype=torch.float32, device=dev) + pos_origin], dim=1)
        rm_u = torch.cat([
            torch.ones((B, Na + Nv), dtype=dt, device=dev),
            torch.zeros((B, Np), dtype=dt, device=dev),
        ], dim=1)
        h12_u = self.b1_text.forward_upper_l6_l11(
            x_u,
            mask_u,
            pos_ticks=pos_u,
            pos_origin=pos_origin,
            is_live=live,
            use_lora=True,
            rope_mask=rm_u,
        )
        aud_h12 = h12_u[:, :Na, :]
        vis_h12 = h12_u[:, Na : Na + Nv, :]
        page_h12 = h12_u[:, Na + Nv :, :]

        fus_out = self.b3_omni_tmp(
            aud_h12,
            aud_out["aud_mask"],
            aud_pos,
            vis_h12,
            vis_mask,
            vis_pos,
            page_h12,
            p_mask,
            cbm_vis2,
            aud_out["cbm_aud2"],
            is_live=live,
            pos_origin=pos_origin,
            mode=mode,
            bwd_start_layer=bwd_start_layer,
            base_frozen=base_frozen,
            recompute_ffn_up=recompute_ffn_up,
            out_sec=out_sec,
            pre_page_h6=page_h6,
        )

        sec_mask = batch.get("valid_1hz")
        if sec_mask is None:
            sec_mask = batch.get("sec_mask")
        if sec_mask is None:
            sec_mask = batch.get("valid_sec_mask")
        if sec_mask is None:
            av_pos_s = torch.cat([aud_pos, vis_pos], dim=1)
            av_mask_s = torch.cat([aud_out["aud_mask"], vis_mask], dim=1).to(torch.float32)
            t_sec_s = torch.div(av_pos_s.to(torch.float32), float(TMROPE_TICK_HZ)).floor()
            t_rel_s = t_sec_s - t_sec_s[:, :1]
            sg_s = torch.arange(out_sec, dtype=torch.float32, device=dev).view(1, out_sec, 1)
            hit_s = (1.0 - (t_rel_s.unsqueeze(1) - sg_s).abs().clamp(0.0, 1.0)) * av_mask_s.unsqueeze(1)
            sec_mask = (hit_s.sum(dim=-1) > 1e-3).to(dt)
        else:
            sec_mask = sec_mask.to(device=dev, dtype=dt)

        # System-2 VOD-only ROI delta (strictly 0.0 when Live or disabled!)
        if run_sys2 and not live:
            z_sys2_delta = self.b5_sys2(fus_out["h_1hz"], feat_roi, sec_mask=sec_mask, roi_mask=roi_mask)
        else:
            z_sys2_delta = torch.zeros((B,), dtype=dt, device=dev)

        return {
            "promo_logit_1hz": fus_out["promo_logit_1hz"],
            "core_logit_1hz": fus_out["core_logit_1hz"],
            "start_logit_1hz": fus_out["start_logit_1hz"],
            "end_logit_1hz": fus_out["end_logit_1hz"],
            "dt_end_1hz": fus_out["dt_end_1hz"],
            "surv_hazard_1hz": fus_out["surv_hazard_1hz"],
            "video_mil_logit": fus_out["video_mil_logit"],
            "ctc_logits_12hz": aud_out["ctc_logits_12hz"],
            "vad_logits_12hz": aud_out["vad_logits_12hz"],
            "cbm14_pre_6": fus_out["cbm14_pre_6"],
            "cbm14_logits": fus_out["cbm14_logits"],
            "cot_slots_m4": fus_out["cot_slots_m4"],
            "z_free_res": fus_out["z_free_res"],
            "z_sys2_delta": z_sys2_delta,
            "aux_cot_preds": fus_out["cbm14_logits"],
            "h_1hz": fus_out["h_1hz"],
            "feat_roi": feat_roi,
            "roi_mask": roi_mask,
            "valid_1hz": sec_mask,
        }

    forward_omni_window = forward_omni


# ---------------------------------------------------------------------------
# 10. Opset-17 Export Wrappers, Dual-Target Rehydrator & 18-File ZIP Builder
# ---------------------------------------------------------------------------

class _R0ExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.r0 = m.b0_r0["r0"]

    def forward(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.r0(token_ids, attn_mask, eg_ids, return_full=True)  # type: ignore[operator,return-value]


class _TextExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b1 = m.b1_text
        self.engram = m.b0_r0["engram"]

    def forward(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: torch.Tensor,
        tok_side20: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.b1._embed_tokens(token_ids, attn_mask, eg_ids, tok_side20)
        h_last, skip_toks, _ = self.b1.forward_blocks(x, attn_mask, mode="off", use_lora=False)
        out = self.b1.forward_readouts(h_last, attn_mask, skip_toks=skip_toks, tok_side20=tok_side20)
        return out["logit_ai_3"], out["logit_pr_3"], out["z_ai"], out["z_pr"]


class _AudExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b2 = m.b2_aud
        self.b1 = m.b1_text

    def forward(self, mel: torch.Tensor, ring_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.b2(mel, mel_mask=None, ring_state=ring_state, tie_word_emb=self.b1.word_emb_a.weight)
        return out["aud_tok"], out["ctc_logits_12hz"], out["vad_logits_12hz"], out["pre_l6_ring"]


class _VisExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b4 = m.b4_vis
        self.b1 = m.b1_text

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.b4(frames, spatial_prior_bias=None, tie_word_emb=self.b1.word_emb_a.weight)
        return out["vis_tok"], out["feat_roi"], out["cbm_vis2"]


class _OmniTempExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b1_upper = m.b1_text
        self.b3 = m.b3_omni_tmp

    def forward(
        self,
        aud_tok: torch.Tensor,
        aud_mask: torch.Tensor,
        aud_pos: torch.Tensor,
        vis_tok: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_pos: torch.Tensor,
        page_h6: torch.Tensor,
        page_mask: torch.Tensor,
        cbm_vis2: torch.Tensor,
        cbm_aud2: torch.Tensor,
        live_flag: Optional[torch.Tensor] = None,
        sec_grid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        dt = aud_tok.dtype
        Na = aud_tok.shape[1]
        Nv = vis_tok.shape[1]
        m_a_u = aud_tok + self.b3.mod_emb[0].to(dt).view(1, 1, -1)
        m_v_u = vis_tok + self.b3.mod_emb[1].to(dt).view(1, 1, -1)
        m_p_u = page_h6 + self.b3.mod_emb[2].to(dt).view(1, 1, -1)
        x_u = torch.cat([m_a_u, m_v_u, m_p_u], dim=1)
        mask_u = torch.cat([aud_mask.to(dt), vis_mask.to(dt), page_mask.to(dt)], dim=1)
        z_a = aud_mask.to(dt) * 0.0
        o_a = z_a + 1.0
        z_v = vis_mask.to(dt) * 0.0
        o_v = z_v + 1.0
        z_p = page_mask.to(dt) * 0.0
        pos_origin = aud_pos[:, :1].to(torch.float32)
        pos_u = torch.cat([aud_pos.to(torch.float32), vis_pos.to(torch.float32), z_p.to(torch.float32) + pos_origin], dim=1)
        rm_u = torch.cat([o_a, o_v, z_p], dim=1)
        h12_u = self.b1_upper.forward_upper_l6_l11(
            x_u,
            mask_u,
            pos_ticks=pos_u,
            pos_origin=pos_origin,
            is_live=(live_flag is None),
            live_flag=live_flag,
            use_lora=True,
            rope_mask=rm_u,
        )
        aud_h12 = h12_u[:, :Na, :]
        vis_h12 = h12_u[:, Na : Na + Nv, :]
        page_h12 = h12_u[:, Na + Nv :, :]
        out = self.b3(
            aud_h12,
            aud_mask,
            aud_pos,
            vis_h12,
            vis_mask,
            vis_pos,
            page_h12,
            page_mask,
            cbm_vis2,
            cbm_aud2,
            is_live=(live_flag is None),
            live_flag=live_flag,
            pos_origin=pos_origin,
            sec_grid=sec_grid,
            mode="off",
            out_sec=60 if self.b3.dim >= 384 else 8,
            pre_page_h6=page_h6,
        )
        # 10 outputs with the 4 legacy outputs FIRST for ABI backwards compatibility
        return (
            out["promo_logit_1hz"],
            out["core_logit_1hz"],
            out["cbm14_pre_6"],
            out["cbm14_logits"],
            out["start_logit_1hz"],
            out["end_logit_1hz"],
            out["dt_end_1hz"],
            out["surv_hazard_1hz"],
            out["video_mil_logit"],
            out["h_1hz"],
        )


class _Sys2ExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b5 = m.b5_sys2

    def forward(
        self,
        h_1hz: torch.Tensor,
        feat_roi: torch.Tensor,
        sec_mask: Optional[torch.Tensor] = None,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.b5(h_1hz, feat_roi, sec_mask=sec_mask, roi_mask=roi_mask)


def _collect_synth_table_candidates(mod: nn.Module) -> List[Tuple[str, np.ndarray]]:
    """Collect analytical RoPE & arange buffers from `mod` for ONNX synthetic stripping."""
    cands: List[Tuple[str, np.ndarray]] = []
    seen: Set[Tuple[str, Tuple[int, ...]]] = set()

    def _add(name: str, arr: np.ndarray) -> None:
        key = (name, tuple(int(d) for d in arr.shape))
        if key not in seen:
            seen.add(key)
            cands.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

    for sub in mod.modules():
        if hasattr(sub, "rope_cos") and hasattr(sub, "rope_sin"):
            rc = getattr(sub, "rope_cos")
            rs = getattr(sub, "rope_sin")
            if isinstance(rc, torch.Tensor) and isinstance(rs, torch.Tensor) and rc.ndim == 4:
                cfg_s = getattr(sub, "cfg", None)
                if isinstance(sub, ZipS16DualAudioV500) and cfg_s is not None:
                    theta = float(cfg_s.rope_theta_local)
                elif cfg_s is not None and hasattr(cfg_s, "rope_theta"):
                    theta = float(cfg_s.rope_theta)
                else:
                    theta = 160000.0
                theta_tag = str(int(round(theta))) if abs(theta - round(theta)) < 1e-6 else f"{theta:g}".replace(".", "p")
                L = int(rc.shape[2])
                hd = int(rc.shape[3]) * 2
                c4 = rc.detach().cpu().float().numpy()
                s4 = rs.detach().cpu().float().numpy()
                _add(f"__synth_rope_cos_{theta_tag}_{L}_{hd}", c4)
                _add(f"__synth_rope_sin_{theta_tag}_{L}_{hd}", s4)
                _add(f"__synth_rope_cos_{theta_tag}_{L}_{hd}", c4[0, 0])
                _add(f"__synth_rope_sin_{theta_tag}_{L}_{hd}", s4[0, 0])
        for buf_nm in ("pos_idx_buf", "t_idx_buf"):
            buf = getattr(sub, buf_nm, None)
            if isinstance(buf, torch.Tensor) and buf.ndim == 1 and int(buf.numel()) >= 64:
                arr = buf.detach().cpu().float().numpy()
                _add(f"__synth_arange_f32_{int(arr.shape[0])}", arr)
    return cands


def _reconstruct_synth_initializer_v500(name: str, dims: Tuple[int, ...]) -> Optional[np.ndarray]:
    """Analytically reconstruct stripped `__synth_rope_*` / `__synth_arange_f32_*` initializers."""
    if not name.startswith("__synth_"):
        return None
    if name.startswith("__synth_arange_f32_"):
        tail = name[len("__synth_arange_f32_") :]
        L = int(tail.split("_")[0])
        arr = np.arange(L, dtype=np.float32)
        return np.ascontiguousarray(arr.reshape(dims), dtype=np.float32)
    if name.startswith("__synth_rope_cos_") or name.startswith("__synth_rope_sin_"):
        is_cos = name.startswith("__synth_rope_cos_")
        prefix = "__synth_rope_cos_" if is_cos else "__synth_rope_sin_"
        parts = name[len(prefix) :].split("_")
        theta = float(parts[0].replace("p", "."))
        L = int(parts[1])
        hd = int(parts[2])
        cos_t, sin_t = _build_rope_tables(L, hd, theta)
        arr = (cos_t if is_cos else sin_t).detach().cpu().float().numpy()
        return np.ascontiguousarray(arr.reshape(dims), dtype=np.float32)
    raise ValueError(f"Unknown synthetic ONNX initializer name: '{name}'")


def _strip_synthetic_onnx_tables(mp: Any, mod: nn.Module) -> int:
    """Deduplicate and strip RoPE & arange tables as named 0-byte `__synth_*` initializers."""
    import onnx

    cands = _collect_synth_table_candidates(mod)
    if not cands:
        return 0

    def _match_cand(arr: np.ndarray) -> Optional[str]:
        if arr.dtype != np.float32 or arr.size < 64:
            return None
        shp = tuple(int(d) for d in arr.shape)
        for base_nm, ref in cands:
            if tuple(int(d) for d in ref.shape) == shp and float(np.max(np.abs(arr - ref))) < 1e-6:
                return base_nm
        return None

    synth_created: Dict[str, Tuple[int, ...]] = {}
    rename_map: Dict[str, str] = {}

    def _ensure_synth_init(base_nm: str, shape: Tuple[int, ...]) -> str:
        chosen = base_nm
        if chosen in synth_created and synth_created[chosen] != shape:
            chosen = f"{base_nm}_{len(shape)}d"
        if chosen not in synth_created:
            tp = onnx.TensorProto()
            tp.name = chosen
            tp.data_type = onnx.TensorProto.FLOAT
            tp.dims.extend(int(d) for d in shape)
            mp.graph.initializer.append(tp)
            synth_created[chosen] = shape
        return chosen

    # 1. Inspect existing initializers (skip already-cleared MGVZ initializers)
    drop_init_names: Set[str] = set()
    for init_t in list(mp.graph.initializer):
        if init_t.name.startswith("__synth_"):
            continue
        if (not init_t.raw_data) and (len(init_t.float_data) == 0):
            continue
        try:
            arr = onnx.numpy_helper.to_array(init_t)
        except Exception:
            continue
        base_nm = _match_cand(arr)
        if base_nm is not None:
            s_name = _ensure_synth_init(base_nm, tuple(int(d) for d in arr.shape))
            rename_map[init_t.name] = s_name
            drop_init_names.add(init_t.name)

    # 2. Inspect Constant nodes (e.g. Constant_667 / Constant_672 emitted for non-persistent buffers)
    drop_node_idx: Set[int] = set()
    for ni, nd in enumerate(mp.graph.node):
        if nd.op_type != "Constant" or len(nd.output) != 1:
            continue
        val_t = None
        for attr in nd.attribute:
            if attr.name == "value" and attr.HasField("t"):
                val_t = attr.t
                break
        if val_t is None:
            continue
        try:
            arr = onnx.numpy_helper.to_array(val_t)
        except Exception:
            continue
        base_nm = _match_cand(arr)
        if base_nm is not None:
            s_name = _ensure_synth_init(base_nm, tuple(int(d) for d in arr.shape))
            rename_map[nd.output[0]] = s_name
            drop_node_idx.add(ni)

    if not rename_map:
        return 0

    kept_nodes = [nd for ni, nd in enumerate(mp.graph.node) if ni not in drop_node_idx]
    for nd in kept_nodes:
        for i, in_nm in enumerate(nd.input):
            if in_nm in rename_map:
                nd.input[i] = rename_map[in_nm]
    del mp.graph.node[:]
    mp.graph.node.extend(kept_nodes)

    if drop_init_names:
        kept_inits = [ti for ti in mp.graph.initializer if ti.name not in drop_init_names]
        del mp.graph.initializer[:]
        mp.graph.initializer.extend(kept_inits)
        kept_inputs = [vi for vi in mp.graph.input if vi.name not in drop_init_names]
        del mp.graph.input[:]
        mp.graph.input.extend(kept_inputs)

    return len(rename_map)


def _export_clean_onnx(
    mod: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    input_names: Sequence[str],
    output_names: Sequence[str],
    out_path: Path,
    mgvz_keys: Optional[Mapping[str, Any]] = None,
    dynamic_axes: Optional[Mapping[str, Mapping[int, str]]] = None,
) -> Dict[str, Any]:
    """Export pure-FP32 Opset-17 INT32 dynamic skeleton (stripping MGVZ & synthetic RoPE/arange payloads)."""
    torch.onnx.export(
        mod,
        inputs,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes={str(k): dict(v) for k, v in dynamic_axes.items()} if dynamic_axes else None,
        dynamo=False,
    )
    import onnx

    mp = onnx.load(str(out_path))
    n_stripped = 0
    if mgvz_keys is not None:
        for init_t in mp.graph.initializer:
            if _resolve_mgvz_tensor_key(init_t.name, mgvz_keys) is not None:
                init_t.ClearField("raw_data")
                init_t.ClearField("float_data")
                init_t.ClearField("double_data")
                init_t.ClearField("int32_data")
                init_t.ClearField("int64_data")
                n_stripped += 1
    n_synth = _strip_synthetic_onnx_tables(mp, mod)
    if n_stripped > 0 or n_synth > 0:
        onnx.save(mp, str(out_path))
    rep = validate_v500_onnx_graph(out_path, max_rank=MAX_ONNX_RANK_V500, forbid_cast_int64=True, allow_dyn_int8=False)
    if not bool(rep.get("ok", False)):
        raise ValueError(f"ONNX gate failed on {out_path.name}: {rep}")
    rep["n_mgvz_stripped"] = n_stripped
    rep["n_synth_stripped"] = n_synth
    return rep


def _make_empty_mvzp(src_skel_bytes: bytes) -> bytes:
    """Emit a deterministic identity MVZP header binding src_skel CRC32C."""
    crc = crc32c_bytes(src_skel_bytes)
    return MVZP_HEADER_STRUCT.pack(MVZP_MAGIC, crc, crc, len(src_skel_bytes), 0, b"\x00" * 8)


def _build_bind_map_bytes(
    state_dict: Mapping[str, torch.Tensor],
    *,
    lora_scale: float = 2.0,
) -> bytes:
    """Build deterministic 256B-aligned binary BindMap (`v500_bind_map.bin`)."""
    names = sorted(state_dict.keys())
    strtab = bytearray()
    entries: List[bytes] = []
    ext_cursors = [0] * MGVZ12A_N_BLOCKS
    for idx, name in enumerate(names):
        t = state_dict[name]
        blk = infer_block_id(name)
        nbytes = int(t.numel()) * 4
        ext_off = align_up(ext_cursors[blk], MGVZ12A_ALIGN_BYTES)
        ext_cursors[blk] = ext_off + nbytes
        nb = name.encode("utf-8")
        name_off = len(strtab)
        strtab.extend(nb)
        row_cnt = int(t.shape[0]) if t.ndim >= 1 else 1
        scale_f32 = float(lora_scale) if name.endswith((".lora_a", ".lora_b")) else 0.0
        entries.append(
            BMAP_ENTRY_STRUCT.pack(
                ext_off, nbytes, idx, 0xFFFFFFFF, 0xFFFFFFFF, scale_f32,
                0, row_cnt, name_off, len(nb), blk, XFORM_ID, 0, blk,
            )
        )
    strtab_off = BMAP_HEADER_STRUCT.size + len(entries) * BMAP_ENTRY_STRUCT.size
    body = b"".join(entries) + bytes(strtab)
    hdr = BMAP_HEADER_STRUCT.pack(BMAP_MAGIC, len(entries), strtab_off, len(strtab), crc32c_bytes(body), b"\x00" * 8)
    return hdr + body


_WRAPPER_TO_MGVZ_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("r0.", "b0_r0.r0."),
    ("engram.", "b0_r0.engram."),
    ("b1.", "b1_text."),
    ("b1_upper.", "b1_text."),
    ("b2.", "b2_aud."),
    ("b3.", "b3_omni_tmp."),
    ("b4.", "b4_vis."),
    ("b5.", "b5_sys2."),
)


def _resolve_mgvz_tensor_key(init_name: str, mgvz_tensors: Mapping[str, Any]) -> Optional[str]:
    if init_name in mgvz_tensors:
        return init_name
    for src_p, dst_p in _WRAPPER_TO_MGVZ_PREFIXES:
        if init_name.startswith(src_p):
            cand = dst_p + init_name[len(src_p) :]
            if cand in mgvz_tensors:
                return cand
    return None


def _parse_bind_map_names(bm_raw: bytes) -> set:
    magic, n_ent, st_off, st_len, crc, _ = BMAP_HEADER_STRUCT.unpack_from(bm_raw, 0)
    if magic != BMAP_MAGIC or crc32c_bytes(bm_raw[BMAP_HEADER_STRUCT.size :]) != crc:
        raise ValueError("Invalid v500_bind_map.bin CRC32C or magic!")
    if st_off + st_len > len(bm_raw):
        raise ValueError("Truncated v500_bind_map.bin strtab!")
    names = set()
    for i in range(n_ent):
        tup = BMAP_ENTRY_STRUCT.unpack_from(bm_raw, BMAP_HEADER_STRUCT.size + i * BMAP_ENTRY_STRUCT.size)
        n_off, n_len = int(tup[8]), int(tup[9])
        if n_off + n_len > st_len:
            raise ValueError(f"Corrupt v500_bind_map.bin entry {i}!")
        names.add(bm_raw[st_off + n_off : st_off + n_off + n_len].decode("utf-8"))
    return names


def rehydrate_v500_onnx(
    skel_onnx: Union[str, Path],
    mgvz_path: Optional[Union[str, Path]] = None,
    bind_map_path: Optional[Union[str, Path]] = None,
    *,
    target_mode: str = "fp32",
    out_path: Optional[Union[str, Path]] = None,
    lora_deltas: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, float]]] = None,
) -> Path:
    """Rehydrate a pure-FP32 `.skel.onnx` from MGVZ12-A v2.1 weights & synthetic RoPE/arange tables."""
    import onnx

    src = Path(skel_onnx)
    mode = str(target_mode).lower().strip()
    if mode not in ("fp32", "dyn_int8_tier_a", "fp16_mixed"):
        raise ValueError(f"Unsupported target_mode='{target_mode}'")
    dst = Path(out_path) if out_path is not None else src.with_name(f"{src.stem}.{mode}.onnx")

    mgvz_tensors: Optional[Mapping[str, Any]] = None
    if mgvz_path is not None:
        _meta, mgvz_tensors = unpack_mgvz12a_v21(mgvz_path, return_torch=False)
    bm_names: Optional[set] = None
    if bind_map_path is not None:
        bm_names = _parse_bind_map_names(Path(bind_map_path).read_bytes())

    model_proto = onnx.load(str(src))
    init_map = {t.name: t for t in model_proto.graph.initializer}

    # Reconstruct stripped synthetic RoPE & arange buffers analytically (0 B in .skel.onnx)
    for init_name, init_t in init_map.items():
        if init_name.startswith("__synth_"):
            dims = tuple(int(d) for d in init_t.dims)
            synth_arr = _reconstruct_synth_initializer_v500(init_name, dims)
            if synth_arr is not None:
                init_t.CopyFrom(onnx.numpy_helper.from_array(synth_arr, name=init_name))

    # Inject true unpacked MGVZ12-A v2.1 weights into every bound initializer
    if mgvz_tensors is not None:
        n_injected = 0
        known_prefixes = tuple(p for p, _ in _WRAPPER_TO_MGVZ_PREFIXES) + (
            "b0_r0.", "b1_text.", "b2_aud.", "b3_omni_tmp.", "b4_vis.", "b5_sys2."
        )
        for init_name, init_t in init_map.items():
            if init_name.startswith("__synth_"):
                continue
            mkey = _resolve_mgvz_tensor_key(init_name, mgvz_tensors)
            if mkey is None:
                if init_name.startswith(known_prefixes):
                    raise ValueError(f"Missing MGVZ weight for ONNX initializer '{init_name}' in {src.name}")
                continue
            if bm_names is not None and mkey not in bm_names:
                raise ValueError(f"MGVZ key '{mkey}' absent from v500_bind_map.bin!")
            old_shape = tuple(int(d) for d in init_t.dims)
            new_arr = np.asarray(mgvz_tensors[mkey], dtype=np.float32)
            if tuple(new_arr.shape) != old_shape:
                raise ValueError(f"Shape mismatch on '{init_name}' -> '{mkey}': {new_arr.shape} vs {old_shape}")
            if not np.all(np.isfinite(new_arr)):
                raise ValueError(f"Non-finite MGVZ weight on '{mkey}'!")
            init_t.CopyFrom(onnx.numpy_helper.from_array(np.ascontiguousarray(new_arr, dtype=np.float32), name=init_name))
            n_injected += 1
        if n_injected == 0:
            raise ValueError(f"Zero MGVZ weights injected into {src.name} (expected named initializers!)")

    # Fixed-order FP32 lora_add_T fold resolving _WRAPPER_TO_MGVZ_PREFIXES
    if lora_deltas:
        mgvz_to_inits: Dict[str, List[str]] = {}
        for in_nm in init_map:
            mgvz_to_inits.setdefault(in_nm, []).append(in_nm)
            for src_p, dst_p in _WRAPPER_TO_MGVZ_PREFIXES:
                if in_nm.startswith(src_p):
                    mgvz_to_inits.setdefault(dst_p + in_nm[len(src_p) :], []).append(in_nm)
        for k, (la, lb, scale) in lora_deltas.items():
            targets = list(dict.fromkeys(mgvz_to_inits.get(k, [])))
            if not targets:
                for src_p, dst_p in _WRAPPER_TO_MGVZ_PREFIXES:
                    if k.startswith(src_p):
                        targets.extend(mgvz_to_inits.get(dst_p + k[len(src_p) :], []))
                targets = list(dict.fromkeys(targets))
            for tgt_nm in targets:
                w = onnx.numpy_helper.to_array(init_map[tgt_nm]).astype(np.float32)
                delta = (lb.astype(np.float32) @ la.astype(np.float32)) * np.float32(scale)
                w_eff = (w + delta) + np.float32(0.0)
                if not np.all(np.isfinite(w_eff)):
                    raise ValueError(f"Non-finite lora_add_T fold on {tgt_nm}")
                new_t = onnx.numpy_helper.from_array(w_eff.astype(np.float32), name=tgt_nm)
                init_map[tgt_nm].CopyFrom(new_t)

    if mode == "fp32":
        onnx.save(model_proto, str(dst))
        rep_fp32 = validate_v500_onnx_graph(dst, max_rank=MAX_ONNX_RANK_V500, forbid_cast_int64=True, allow_dyn_int8=False)
        if not bool(rep_fp32.get("ok", False)):
            raise ValueError(f"Rehydrated fp32 gate failed on {dst.name}: {rep_fp32}")
        return dst

    if mode == "dyn_int8_tier_a":
        # Fold constant 2D Transpose(perm=[1, 0]) nodes so MatMulConstBOnly quantizes eligible weights
        init_by_name = {t.name: t for t in model_proto.graph.initializer}
        fold_map: Dict[str, str] = {}
        drop_node_idx: Set[int] = set()
        for ni, nd in enumerate(model_proto.graph.node):
            if nd.op_type == "Transpose" and len(nd.input) == 1 and len(nd.output) == 1 and nd.input[0] in init_by_name:
                perm = next((list(a.ints) for a in nd.attribute if a.name == "perm"), None)
                arr_t = onnx.numpy_helper.to_array(init_by_name[nd.input[0]])
                if perm == [1, 0] and arr_t.ndim == 2 and arr_t.dtype == np.float32:
                    t_name = f"{nd.input[0]}__T"
                    if t_name not in init_by_name:
                        t_arr = np.ascontiguousarray(arr_t.T, dtype=np.float32)
                        new_i = onnx.numpy_helper.from_array(t_arr, name=t_name)
                        model_proto.graph.initializer.append(new_i)
                        init_by_name[t_name] = new_i
                    fold_map[nd.output[0]] = t_name
                    drop_node_idx.add(ni)
        if drop_node_idx:
            kept = [nd for ni, nd in enumerate(model_proto.graph.node) if ni not in drop_node_idx]
            for nd in kept:
                for idx_in, in_nm in enumerate(nd.input):
                    if in_nm in fold_map:
                        nd.input[idx_in] = fold_map[in_nm]
            del model_proto.graph.node[:]
            model_proto.graph.node.extend(kept)
            # Prune unreferenced original initializers so graph stays compact
            used_in = {nm for nd in model_proto.graph.node for nm in nd.input}
            used_in.update(o.name for o in model_proto.graph.output)
            kept_inits = [ti for ti in model_proto.graph.initializer if ti.name in used_in]
            del model_proto.graph.initializer[:]
            model_proto.graph.initializer.extend(kept_inits)

        tmp_fp32 = dst.with_suffix(".tmp_fp32.onnx")
        onnx.save(model_proto, str(tmp_fp32))
        from onnxruntime.quantization import QuantType, quantize_dynamic

        excl_tokens = (
            "headwise_gate", "g1", "engram", "cbm", "meta", "holo",
            "sub_ln", "cls", "head", "dw", "sys2", "b5", "ctc_", "vad_", "roi_proj",
            "lora_a", "lora_b", "zca", "word_emb_a", "__synth_",
        )
        inp_excl_tokens = (
            "lora_a", "lora_b", "engram", "cbm", "meta", "holo", "headwise_gate", "g1",
            "zca", "word_emb_a", "__synth_",
        )
        excl_base = [
            n.name for n in model_proto.graph.node
            if any(tok in n.name.lower() for tok in excl_tokens)
            or any(tok in inp.lower() for inp in n.input for tok in inp_excl_tokens)
        ]
        excl = list(dict.fromkeys(excl_base + [f"{nm}_MatMul" for nm in excl_base]))
        quantize_dynamic(
            str(tmp_fp32),
            str(dst),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excl,
            extra_options={"MatMulConstBOnly": True},
        )
        tmp_fp32.unlink(missing_ok=True)
        rep_i8 = validate_v500_onnx_graph(dst, max_rank=MAX_ONNX_RANK_V500, forbid_cast_int64=True, allow_dyn_int8=True)
        if not bool(rep_i8.get("ok", False)):
            raise ValueError(f"Rehydrated dyn_int8_tier_a gate failed on {dst.name}: {rep_i8}")
        return dst

    # fp16_mixed: downcast >=4096-elem MatMul/Conv weights while preserving FP32 norms/gates/biases/LoRA/ZCA/synth
    for init in model_proto.graph.initializer:
        low = init.name.lower()
        if any(k in low for k in (
            "gate", "vres", "canon", "norm", "bias", "engram", "cbm", "meta",
            "lora_a", "lora_b", "zca", "__synth_",
        )):
            continue
        arr = onnx.numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 4096:
            clipped = np.clip(arr, -FP16_MAX_NORMAL, FP16_MAX_NORMAL).astype(np.float16).astype(np.float32)
            init.CopyFrom(onnx.numpy_helper.from_array(clipped, name=init.name))
    onnx.save(model_proto, str(dst))
    validate_v500_onnx_graph(dst, max_rank=MAX_ONNX_RANK_V500, forbid_cast_int64=True, allow_dyn_int8=False)
    return dst


def export_v500_bootable_bundle(
    model: MeguvizOmniV500Model,
    out_dir: Union[str, Path],
    *,
    plan_name: str = DEFAULT_LARDO_PLAN_V500,
    manifest: Optional[Mapping[str, Any]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    vocab_path: Optional[Union[str, Path]] = None,
    meta_triad_bytes: Optional[bytes] = None,
    verify_rehydrate: bool = True,
) -> Dict[str, Any]:
    """Export exact 18-file DEFLATE-9 bootable ZIP (pure-FP32 Opset-17 dynamic, ZERO U4)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="v500_export_"))

    cpu_model: MeguvizOmniV500Model = _tl.prepare_model_for_cpu_onnx_export(model)  # type: ignore[assignment]
    cpu_model.fold_lora_weff_inplace(include_b1_text=False)
    cpu_model.reparameterize_inplace()
    cpu_model.zero_engram_row0_and_grads()
    cfg = cpu_model.cfg

    # 1. Pack 6-block MGVZ12-A v2.1 container (ZERO U4, 256B align_log2=8)
    sd_raw = {k: v.detach().cpu().float() for k, v in cpu_model.state_dict().items()}
    deploy_sd = {k: v for k, v in sd_raw.items() if "train_aux_" not in k and not k.startswith(("rope_cos", "rope_sin"))}
    plans = build_v500_opt2_lardo_plans(cpu_model)
    plan_cfg = plans.get(plan_name, plans.get("opt2_v500", next(iter(plans.values()))))
    codec_map = _unwrap_codec_overrides_v500(plan_cfg)
    apply_plan_quant_modes_inplace(cpu_model, codec_map)
    mgvz_path = work_dir / "bundle_v12a_omni_v5.mgvz"
    mgvz_meta = pack_mgvz12a_v21(deploy_sd, out_path=mgvz_path, codec_overrides=codec_map, align_log2=8, canon_ver=5)

    # Detect active Omni-LoRA metadata for BindMap & manifest
    lora_keys = [k for k in deploy_sd if k.endswith((".lora_a", ".lora_b"))]
    lora_rank_eff = int(cfg.lora_rank)
    lora_alpha_eff = float(cfg.lora_alpha)
    lora_scale_eff = float(lora_alpha_eff) / float(max(1, lora_rank_eff))
    for blk in cpu_model.b1_text.blocks[cpu_model.b1_text.tier1_layers :]:
        found_l = False
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
            sub = getattr(blk, nm, None)
            if isinstance(sub, QLoraLinearV500) and sub.lora_a is not None and sub.lora_rank > 0:
                lora_rank_eff = int(sub.lora_rank)
                lora_scale_eff = float(sub.lora_scale)
                lora_alpha_eff = float(lora_scale_eff * lora_rank_eff)
                found_l = True
                break
        if found_l:
            break

    # 2. Export 6 dynamic pure-FP32 Opset-17 INT32 skeletons (Forb(21)==={}, Cast(INT64)===0, max_rank<=4)
    # Trace with B=2 and L_t=128 >= 66 so dynamic batch & SWA on L1/L3/L5 are preserved cleanly!
    B_tr = 2
    L_t = min(128, int(cfg.max_len))
    H_v = 64 if cfg.dim < 384 else 192
    W_v = 64 if cfg.dim < 384 else 320
    T_sec = 60 if cfg.dim >= 384 else 8
    skel_reports: Dict[str, Any] = {}

    t_ids = torch.randint(1, min(32, cfg.vocab_size), (B_tr, L_t), dtype=torch.int32)
    t_msk = torch.ones((B_tr, L_t), dtype=torch.float32)
    eg_ids = torch.randint(0, cfg.engram_prime_mod, (B_tr, 4, L_t), dtype=torch.int32)
    ts20 = torch.zeros((B_tr, L_t, cfg.tok_side_dim), dtype=torch.float32)
    skel_reports["r0"] = _export_clean_onnx(
        _R0ExportWrap(cpu_model),
        (t_ids, t_msk, eg_ids),
        ("token_ids", "attn_mask", "eg_ids"),
        ("z_r0_ai", "z_r0_pr", "r0_span_ai", "r0_span_pr", "p_apd_safe"),
        work_dir / "v500_r0_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "token_ids": {0: "B", 1: "L"},
            "attn_mask": {0: "B", 1: "L"},
            "eg_ids": {0: "B", 2: "L"},
            "z_r0_ai": {0: "B"},
            "z_r0_pr": {0: "B"},
            "r0_span_ai": {0: "B", 1: "L"},
            "r0_span_pr": {0: "B", 1: "L"},
            "p_apd_safe": {0: "B"},
        },
    )
    skel_reports["text"] = _export_clean_onnx(
        _TextExportWrap(cpu_model),
        (t_ids, t_msk, eg_ids, ts20),
        ("token_ids", "attn_mask", "eg_ids", "tok_side20"),
        ("logit_ai_3", "logit_pr_3", "z_ai", "z_pr"),
        work_dir / "v500_text_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "token_ids": {0: "B", 1: "L"},
            "attn_mask": {0: "B", 1: "L"},
            "eg_ids": {0: "B", 2: "L"},
            "tok_side20": {0: "B", 1: "L"},
            "logit_ai_3": {0: "B"},
            "logit_pr_3": {0: "B"},
            "z_ai": {0: "B"},
            "z_pr": {0: "B"},
        },
    )

    mel = torch.randn((B_tr, 128, cfg.n_mels), dtype=torch.float32)
    ring = torch.zeros((B_tr, cfg.dim, 4), dtype=torch.float32)
    skel_reports["aud"] = _export_clean_onnx(
        _AudExportWrap(cpu_model),
        (mel, ring),
        ("mel", "ring_state"),
        ("aud_tok", "ctc_logits_12hz", "vad_logits_12hz", "pre_l6_ring"),
        work_dir / "v500_aud_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "mel": {0: "B", 1: "T_mel"},
            "ring_state": {0: "B"},
            "aud_tok": {0: "B", 1: "T3"},
            "ctc_logits_12hz": {0: "B", 1: "T12"},
            "vad_logits_12hz": {0: "B", 1: "T12"},
            "pre_l6_ring": {0: "B"},
        },
    )

    vis = torch.randn((B_tr, 3, H_v, W_v), dtype=torch.float32)
    skel_reports["vis"] = _export_clean_onnx(
        _VisExportWrap(cpu_model),
        (vis,),
        ("frames",),
        ("vis_tok", "feat_roi", "cbm_vis2"),
        work_dir / "v500_vis_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "frames": {0: "B"},
            "vis_tok": {0: "B"},
            "feat_roi": {0: "B"},
            "cbm_vis2": {0: "B"},
        },
    )

    Na, Nv, Np = 6, cpu_model.b4_vis.k_q, 6
    live_flag_tr = torch.ones((1,), dtype=torch.float32)
    sec_grid_tr = torch.arange(T_sec, dtype=torch.float32).unsqueeze(0)
    omni_in_names = (
        "aud_tok", "aud_mask", "aud_pos",
        "vis_tok", "vis_mask", "vis_pos",
        "page_h6", "page_mask", "cbm_vis2", "cbm_aud2",
        "live_flag", "sec_grid",
    )
    omni_out_names = (
        "promo_logit_1hz", "core_logit_1hz", "cbm14_pre_6", "cbm14_logits",
        "start_logit_1hz", "end_logit_1hz", "dt_end_1hz", "surv_hazard_1hz",
        "video_mil_logit", "h_1hz",
    )
    omni_inp_tr = (
        torch.randn(B_tr, Na, cfg.dim), torch.ones(B_tr, Na), torch.arange(Na, dtype=torch.float32).unsqueeze(0).expand(B_tr, -1).contiguous() * 16.0,
        torch.randn(B_tr, Nv, cfg.dim), torch.ones(B_tr, Nv), torch.zeros(B_tr, Nv),
        torch.randn(B_tr, Np, cfg.dim), torch.ones(B_tr, Np),
        torch.zeros(B_tr, 2), torch.zeros(B_tr, 2),
        live_flag_tr, sec_grid_tr,
    )
    skel_reports["omni_temp"] = _export_clean_onnx(
        _OmniTempExportWrap(cpu_model),
        omni_inp_tr,
        omni_in_names,
        omni_out_names,
        work_dir / "v500_omni_temp_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "aud_tok": {0: "B", 1: "Na"},
            "aud_mask": {0: "B", 1: "Na"},
            "aud_pos": {0: "B", 1: "Na"},
            "vis_tok": {0: "B", 1: "Nv"},
            "vis_mask": {0: "B", 1: "Nv"},
            "vis_pos": {0: "B", 1: "Nv"},
            "page_h6": {0: "B", 1: "Np"},
            "page_mask": {0: "B", 1: "Np"},
            "cbm_vis2": {0: "B"},
            "cbm_aud2": {0: "B"},
            "sec_grid": {1: "T_sec"},
            "promo_logit_1hz": {0: "B", 1: "T_sec"},
            "core_logit_1hz": {0: "B", 1: "T_sec"},
            "cbm14_pre_6": {0: "B"},
            "cbm14_logits": {0: "B"},
            "start_logit_1hz": {0: "B", 1: "T_sec"},
            "end_logit_1hz": {0: "B", 1: "T_sec"},
            "dt_end_1hz": {0: "B", 1: "T_sec"},
            "surv_hazard_1hz": {0: "B", 1: "T_sec"},
            "video_mil_logit": {0: "B"},
            "h_1hz": {0: "B", 1: "T_sec"},
        },
    )

    sys2_in_names = ("h_1hz", "feat_roi", "sec_mask", "roi_mask")
    sys2_inp_tr = (
        torch.randn(B_tr, T_sec, cfg.dim),
        torch.randn(B_tr, 16, cfg.dim),
        torch.ones(B_tr, T_sec),
        torch.ones(B_tr, 16),
    )
    skel_reports["sys2"] = _export_clean_onnx(
        _Sys2ExportWrap(cpu_model),
        sys2_inp_tr,
        sys2_in_names,
        ("z_sys2_delta",),
        work_dir / "v500_sys2_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
        dynamic_axes={
            "h_1hz": {0: "B", 1: "T_sec"},
            "feat_roi": {0: "B", 1: "S_roi"},
            "sec_mask": {0: "B", 1: "T_sec"},
            "roi_mask": {0: "B", 1: "S_roi"},
            "z_sys2_delta": {0: "B"},
        },
    )

    # 3. Companion 6x .fp16_patch.bin + v500_bind_map.bin + triad + vocab + charlm + manifest
    for tag in ("r0", "text", "aud", "vis", "omni_temp", "sys2"):
        skel_b = (work_dir / f"v500_{tag}_fp32.skel.onnx").read_bytes()
        (work_dir / f"v500_{tag}.fp16_patch.bin").write_bytes(_make_empty_mvzp(skel_b))

    bmap_bytes = _build_bind_map_bytes(deploy_sd, lora_scale=lora_scale_eff)
    (work_dir / "v500_bind_map.bin").write_bytes(bmap_bytes)

    if charlm_path is not None and Path(charlm_path).exists():
        (work_dir / "charlm_v500.bin").write_bytes(Path(charlm_path).read_bytes())
    else:
        (work_dir / "charlm_v500.bin").write_bytes(b"MVZCLM05" + b"\x00" * 56)

    if vocab_path is not None and Path(vocab_path).exists():
        (work_dir / "bili_zero_unk_wp_v500_12k.json").write_bytes(Path(vocab_path).read_bytes())
    else:
        vocab_stub = {"vocab_size": cfg.vocab_size, "cjk_end": cfg.cjk_vocab_end, "canon_ver": 5}
        (work_dir / "bili_zero_unk_wp_v500_12k.json").write_text(json.dumps(vocab_stub), encoding="utf-8")

    triad_b = meta_triad_bytes if meta_triad_bytes is not None else cpu_model.meta_head.pack_triad_bytes()
    OmniMetaV500Head.verify_triad_bytes(triad_b)
    (work_dir / "meta_v500_triad.bin").write_bytes(triad_b)

    man = dict(manifest or {})
    man.update({
        "arch_name": V500_ARCH_NAME,
        "version_tag": V500_VERSION_TAG,
        "abi_hex": hex(V500_ABI_HEX),
        "plan_name": plan_name,
        "zero_u4_strict": True,
        "n_blocks": MGVZ12A_N_BLOCKS,
        "align_bytes": MGVZ12A_ALIGN_BYTES,
        "spine_sha256": mgvz_meta["spine_sha256"],
        "block234_sha256": mgvz_meta["block234_sha256"],
        "cbm14": list(CBM_V5_14D),
        "forbidden_ops_checked": len(FORBIDDEN_ONNX_OPS_V500),
        "omni_lora": {
            "rank": int(lora_rank_eff),
            "alpha": float(lora_alpha_eff),
            "scale": float(lora_scale_eff),
            "n_tensors": int(len(lora_keys)),
        },
        "skel_io_abi": {
            "abi_version": 2,
            "dynamic_axes": True,
            "r0": {
                "inputs": ["token_ids", "attn_mask", "eg_ids"],
                "outputs": ["z_r0_ai", "z_r0_pr", "r0_span_ai", "r0_span_pr", "p_apd_safe"],
            },
            "text": {"inputs": ["token_ids", "attn_mask", "eg_ids", "tok_side20"], "outputs": ["logit_ai_3", "logit_pr_3", "z_ai", "z_pr"]},
            "aud": {"inputs": ["mel", "ring_state"], "outputs": ["aud_tok", "ctc_logits_12hz", "vad_logits_12hz", "pre_l6_ring"], "tie_word_emb": "b1_text.word_emb_a.weight"},
            "vis": {"inputs": ["frames"], "outputs": ["vis_tok", "feat_roi", "cbm_vis2"], "tie_word_emb": "b1_text.word_emb_a.weight"},
            "omni_temp": {"inputs": list(omni_in_names), "outputs": list(omni_out_names), "legacy_outputs_first": 4, "default_out_sec": int(T_sec)},
            "sys2": {"inputs": list(sys2_in_names), "outputs": ["z_sys2_delta"]},
        },
    })
    (work_dir / "manifest_v500.json").write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")

    # 4. Write explicit 18-file DEFLATE-9 ZIP (no wildcards!) + bomb check + 80.00 MiB Opt-2 cap
    zip_path = out_p / "meguviz_cac_v500_bootable.zip"
    entry_raw: Dict[str, int] = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in BOOTABLE_FILE_ALLOWLIST_V500:
            fp = work_dir / fname
            entry_raw[fname] = int(fp.stat().st_size)
            zf.write(fp, arcname=fname)
    with zipfile.ZipFile(zip_path, "r") as zf_r:
        infos = zf_r.infolist()
        zip_report = validate_bootable_zip_allowlist(
            [info.filename for info in infos],
            entry_raw_sizes={info.filename: info.file_size for info in infos},
            entry_comp_sizes={info.filename: info.compress_size for info in infos},
        )
    zip_mib = zip_path.stat().st_size / float(1024 * 1024)
    if zip_mib > OPT2_D9_MAX_MIB:
        raise ValueError(f"Bootable ZIP {zip_mib:.3f} MiB exceeds OPT2_D9_MAX_MIB={OPT2_D9_MAX_MIB:.2f} MiB cap!")

    # 5. Optional fresh-ORT rehydrate parity check across ALL 6/6 dynamic skeletons vs unpacked MGVZ PT2
    rehyd_ok = False
    rehyd_p1_diffs: Dict[str, float] = {}
    if verify_rehydrate:
        import onnxruntime as ort

        _rm, r_tensors = unpack_mgvz12a_v21(mgvz_path, return_torch=True)
        m2 = MeguvizOmniV500Model(cfg).eval()
        m2.reparameterize_inplace()
        lora_k = next((k for k in r_tensors if k.startswith("b1_text.") and k.endswith(".lora_a")), None)
        if lora_k is not None:
            r_in = int(r_tensors[lora_k].shape[0])
            m2.attach_omni_lora(rank=r_in, alpha=float(lora_alpha_eff), freeze_base=False)
        apply_plan_quant_modes_inplace(m2, codec_map)
        m2.load_state_dict(r_tensors, strict=False)
        m2.eval()

        def _check_skel(tag: str, wrap: nn.Module, inp_names: Sequence[str], inps: Tuple[torch.Tensor, ...]) -> float:
            r_p = rehydrate_v500_onnx(
                work_dir / f"v500_{tag}_fp32.skel.onnx",
                mgvz_path,
                work_dir / "v500_bind_map.bin",
                target_mode="fp32",
                out_path=work_dir / f"v500_{tag}_rehyd.onnx",
            )
            sess = ort.InferenceSession(str(r_p), providers=["CPUExecutionProvider"])
            ort_o = sess.run(None, {k: v.numpy() for k, v in zip(inp_names, inps)})
            with torch.no_grad():
                pt_o = wrap(*inps)
            if not isinstance(pt_o, tuple):
                pt_o = (pt_o,)
            diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_o, ort_o))
            rel_diff = max(
                float(np.max(np.abs(p.numpy() - o))) / max(1.0, float(np.max(np.abs(p.numpy()))))
                for p, o in zip(pt_o, ort_o)
            )
            mean_diff = max(float(np.mean(np.abs(p.numpy() - o))) for p, o in zip(pt_o, ort_o))
            if tag in ("vis", "omni_temp"):
                strict_idx = -1 if tag == "vis" else 2  # cbm_vis2 (vis) / cbm14_pre_6 (omni_temp)
                strict_d = float(np.max(np.abs(pt_o[strict_idx].numpy() - ort_o[strict_idx])))
                if strict_d >= 1e-5 or rel_diff >= 5e-5 or mean_diff >= 5e-5 or diff >= 1e-4:
                    raise ValueError(
                        f"Rehydrated {tag} ORT PT2 P1 mismatch: abs={diff:.3e} rel={rel_diff:.3e} "
                        f"mean={mean_diff:.3e} anchor={strict_d:.3e}"
                    )
            elif diff >= 1e-5:
                raise ValueError(f"Rehydrated {tag} ORT PT2 P1 mismatch: {diff:.3e} >= 1e-5")
            return diff

        # Verify on dynamic B=1 shapes (different from B=2 trace!) + odd T6 audio + both live_flag in {1.0, 0.0}
        L_v = min(max(68, 16), int(cfg.max_len))
        t_ids_v = torch.randint(1, min(32, cfg.vocab_size), (1, L_v), dtype=torch.int32)
        t_msk_v = torch.ones((1, L_v), dtype=torch.float32)
        eg_ids_v = torch.randint(0, cfg.engram_prime_mod, (1, 4, L_v), dtype=torch.int32)
        ts20_v = torch.zeros((1, L_v, cfg.tok_side_dim), dtype=torch.float32)
        rehyd_p1_diffs["r0"] = _check_skel(
            "r0",
            _R0ExportWrap(m2),
            ("token_ids", "attn_mask", "eg_ids"),
            (t_ids_v, t_msk_v, eg_ids_v),
        )
        rehyd_p1_diffs["text"] = _check_skel("text", _TextExportWrap(m2), ("token_ids", "attn_mask", "eg_ids", "tok_side20"), (t_ids_v, t_msk_v, eg_ids_v, ts20_v))

        # Odd-T6 test: T_mel=144 -> T6=9 (odd!) -> T3=5
        mel_v = torch.randn((1, 144, cfg.n_mels), dtype=torch.float32)
        ring_v = torch.zeros((1, cfg.dim, 4), dtype=torch.float32)
        rehyd_p1_diffs["aud"] = _check_skel("aud", _AudExportWrap(m2), ("mel", "ring_state"), (mel_v, ring_v))

        vis_v = torch.randn((1, 3, H_v, W_v), dtype=torch.float32)
        rehyd_p1_diffs["vis"] = _check_skel("vis", _VisExportWrap(m2), ("frames",), (vis_v,))

        o_inp_live = (
            torch.randn(1, Na, cfg.dim), torch.ones(1, Na), torch.arange(Na, dtype=torch.float32).unsqueeze(0) * 16.0 + 4000.0,
            torch.randn(1, Nv, cfg.dim), torch.ones(1, Nv), torch.full((1, Nv), 4050.0, dtype=torch.float32),
            torch.randn(1, Np, cfg.dim), torch.ones(1, Np),
            torch.zeros(1, 2), torch.zeros(1, 2),
            torch.ones((1,), dtype=torch.float32), sec_grid_tr,
        )
        o_inp_vod = o_inp_live[:-2] + (torch.zeros((1,), dtype=torch.float32), sec_grid_tr)
        d_live = _check_skel("omni_temp", _OmniTempExportWrap(m2), omni_in_names, o_inp_live)
        d_vod = _check_skel("omni_temp", _OmniTempExportWrap(m2), omni_in_names, o_inp_vod)
        rehyd_p1_diffs["omni_temp"] = max(d_live, d_vod)

        s2_sec_m = torch.ones((1, T_sec), dtype=torch.float32)
        if T_sec > 2:
            s2_sec_m[:, -2:] = 0.0
        s2_roi_m = torch.ones((1, 12), dtype=torch.float32)
        s2_roi_m[:, -3:] = 0.0
        rehyd_p1_diffs["sys2"] = _check_skel(
            "sys2",
            _Sys2ExportWrap(m2),
            sys2_in_names,
            (torch.randn(1, T_sec, cfg.dim), torch.randn(1, 12, cfg.dim), s2_sec_m, s2_roi_m),
        )
        rehyd_ok = True

    import shutil
    shutil.rmtree(work_dir, ignore_errors=True)
    return {
        "zip_path": str(zip_path),
        "zip_mib": round(zip_mib, 4),
        "allowlist_count": len(BOOTABLE_FILE_ALLOWLIST_V500),
        "spine_sha256": mgvz_meta["spine_sha256"],
        "block234_sha256": mgvz_meta["block234_sha256"],
        "skel_reports": skel_reports,
        "zip_report": zip_report,
        "rehydrate_verified": rehyd_ok,
        "rehydrate_p1_diffs": rehyd_p1_diffs,
    }


# ---------------------------------------------------------------------------
# 11. Lightweight CPU Smoke-Test CLI (<5s, zero heavy compute)
# ---------------------------------------------------------------------------

def _run_smoke_test() -> int:
    torch.manual_seed(20260500)
    cfg = V500OmniConfig.smoke_d64()
    m = MeguvizOmniV500Model(cfg).eval()

    # 1. Exact 4D S2D / PS4D parity vs PyTorch native ops
    x_s2d = torch.randn(2, 16, 8, 8)
    assert torch.equal(space_to_depth_4d_2x(x_s2d), F.pixel_unshuffle(x_s2d, 2)), "S2D4D mismatch!"
    x_ps4 = torch.randn(2, 64, 4, 4)
    assert torch.equal(pixel_shuffle_4d_2x(x_ps4), F.pixel_shuffle(x_ps4, 2)), "PS4D mismatch!"

    # 2. Engram row-0 === +0.0f invariance
    eng: Engram4H16382V500 = m.b0_r0["engram"]  # type: ignore[assignment]
    ex = torch.randn(1, 5, cfg.dim)
    ez = torch.zeros(1, 4, 5, dtype=torch.int32)
    em = torch.ones(1, 5)
    assert float(eng(ex, ez, em).abs().max().item()) == 0.0, "Engram row-0 leak!"

    # 3. Text forward + F6 isolation check
    t_ids = torch.randint(1, 64, (2, 12), dtype=torch.int32)
    t_msk = torch.ones(2, 12)
    eg_ids = torch.randint(0, cfg.engram_prime_mod, (2, 4, 12), dtype=torch.int32)
    ts20 = torch.randn(2, 12, cfg.tok_side_dim)
    with torch.no_grad():
        to1 = m.forward_text(t_ids, t_msk, eg_ids, ts20)
        m.b1_text.pr_cls3.weight.add_(1.5)
        to2 = m.forward_text(t_ids, t_msk, eg_ids, ts20)
    u32_f6 = int(np.bitwise_xor(to1["logit_ai_3"].numpy().view(np.uint32), to2["logit_ai_3"].numpy().view(np.uint32)).max())
    assert u32_f6 == 0, f"F6_u32_xor={u32_f6}"

    # 4. Pre-fusion CBM zero-crosstalk + Live (0,0) causality + QARepVGG BN-fold parity
    frames = torch.randn(2, 2, 3, 64, 64)
    mel = torch.randn(2, 64, cfg.n_mels)
    batch = {"mel": mel, "frames": frames, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}
    with torch.no_grad():
        o1 = m.forward_omni(batch, is_live=True)
        mel_p = mel.clone()
        mel_p[:, 32:, :] += 25.0
        v_out1 = m.forward_vision(frames.reshape(4, 3, 64, 64))
        batch_a = dict(batch, mel=mel_p)
        o2 = m.forward_omni(batch_a, is_live=True)
        u32_vis = int(np.bitwise_xor(o1["cbm14_pre_6"][:, :2].numpy().view(np.uint32), o2["cbm14_pre_6"][:, :2].numpy().view(np.uint32)).max())
        assert u32_vis == 0, f"PRE-Vis crosstalk u32_xor={u32_vis}"
        u32_page = int(np.bitwise_xor(o1["cbm14_pre_6"][:, 4:6].numpy().view(np.uint32), o2["cbm14_pre_6"][:, 4:6].numpy().view(np.uint32)).max())
        assert u32_page == 0, f"PRE-Page crosstalk u32_xor={u32_page}"
        assert torch.all(o1["surv_hazard_1hz"][:, :, 1:] >= o1["surv_hazard_1hz"][:, :, :-1] - 1e-6), "SurvNAM non-monotone!"
        assert float(o1["z_sys2_delta"].abs().max().item()) == 0.0, "Sys2 must be 0.0 in Live!"
        # Live (0,0) causality: perturbing future mel frames past t=0s yields 0.0 diff at t=0
        aud_live1 = m.forward_audio(mel)
        mel_fut = mel.clone()
        mel_fut[:, 48:, :] += 25.0
        aud_live2 = m.forward_audio(mel_fut)
        live_causal_diff = float((aud_live1["ctc_logits_12hz"][:, :4] - aud_live2["ctc_logits_12hz"][:, :4]).abs().max().item())
        assert live_causal_diff == 0.0, f"Live audio causal leak={live_causal_diff}"
        # CoT X -/-> R isolation check: perturbing cot_slots yields u32_xor === 0 on 1Hz heads!
        cot_orig = m.b3_omni_tmp.cot_slots.data.clone()
        o_cot1 = m.forward_omni(batch, is_live=True)
        m.b3_omni_tmp.cot_slots.data.add_(5.0)
        o_cot2 = m.forward_omni(batch, is_live=True)
        m.b3_omni_tmp.cot_slots.data.copy_(cot_orig)
        cot_x_xor = int(np.bitwise_xor(o_cot1["promo_logit_1hz"].numpy().view(np.uint32), o_cot2["promo_logit_1hz"].numpy().view(np.uint32)).max())
        assert cot_x_xor == 0, f"CoT X-/->R leak u32_xor={cot_x_xor}"
        v_pre = m.forward_vision(frames[:1, :1].reshape(1, 3, 64, 64))["vis_tok"]
    m.reparameterize_inplace()
    with torch.no_grad():
        v_post = m.forward_vision(frames[:1, :1].reshape(1, 3, 64, 64))["vis_tok"]
    bn_diff = float((v_pre - v_post).abs().max().item())
    assert bn_diff < 1e-5, f"QARepVGG fold diff={bn_diff}"
    assert sum(1 for mod in m.b4_vis.modules() if isinstance(mod, nn.BatchNorm2d)) == 0, "Residual BatchNorm2d!"
    del v_out1

    # 5. Decay helper check (Canon keeps wd; DW gets 0)
    dw_ids = collect_v500_dw_param_ids(m, exclude_canon=True)
    assert len(dw_ids) > 0, "Expected DW params!"
    assert is_v500_decay_matrix_weight("b3_omni_tmp.blocks.0.conv_pre_attn", m.b3_omni_tmp.blocks[0].conv_pre_attn, dw_ids)

    # 6. Dual-tail monotonic OmniMetaV500Head + protective axes + triad roundtrip + Q11
    m.meta_head.meta_t_ai.set_active(True)
    m.meta_head.meta_t_promo.set_active(True)
    m.meta_head.meta_av.set_active(True)
    for sub_m in (m.meta_head.meta_t_ai, m.meta_head.meta_t_promo, m.meta_head.meta_av):
        assert torch.all(sub_m.group_map.sum(dim=0) == 1.0), "Dead tail column in group_map!"
        assert bool((sub_m.is_risk == 0.0).any().item()), "Missing protective is_risk=0 axis!"
    z_grid = torch.linspace(-10.0, 10.0, 401, requires_grad=True)
    x48 = torch.rand(1, 48).expand(401, 48).contiguous()
    m7 = torch.ones(401, 7)
    _, d_pos_ai, d_neg_ai = m.meta_head.meta_t_ai._compute_deltas(x48[:1] + 2.0, torch.ones(1, 7))
    assert float(d_pos_ai.item()) > 0.0 and float(d_neg_ai.item()) > 0.0, "d_pos/d_neg must be active!"
    min_dz = 999.0
    for fn_m, x_m, mk_m in (
        (m.meta_head.forward_ai, x48, m7),
        (m.meta_head.forward_promo, torch.rand(1, 20).expand(401, 20).contiguous(), torch.ones(401, 5)),
        (m.meta_head.forward_av, torch.rand(1, 37).expand(401, 37).contiguous(), torch.ones(401, 6)),
    ):
        zr = z_grid.detach().clone().requires_grad_(True)
        zf = fn_m(zr, x_m, mk_m)
        dz_auto = torch.autograd.grad(zf.sum(), zr)[0]
        cur_min = float(dz_auto.min().item())
        assert cur_min >= 1.0, f"Meta non-monotone autograd min_dz={cur_min}"
        assert bool((torch.diff(zf.detach()) > 0.0).all().item()), "Meta z_fused not strictly increasing!"
        min_dz = min(min_dz, cur_min)
    assert int((m.meta_head.meta_av.active_col_mask > 0.5).sum().item()) == 8, "Meta-AV v5-Lite df_eff != 8!"
    triad_b = m.meta_head.pack_triad_bytes()
    m_triad = OmniMetaV500Head.from_triad_bytes(triad_b)
    for fn_a, fn_b, x_m, mk_m in (
        (m.meta_head.forward_ai, m_triad.forward_ai, x48, m7),
        (m.meta_head.forward_promo, m_triad.forward_promo, torch.rand(1, 20).expand(401, 20).contiguous(), torch.ones(401, 5)),
        (m.meta_head.forward_av, m_triad.forward_av, torch.rand(1, 37).expand(401, 37).contiguous(), torch.ones(401, 6)),
    ):
        qa = fn_a(z_grid.detach(), x_m, mk_m).detach().numpy().view(np.uint32)
        qb = fn_b(z_grid.detach(), x_m, mk_m).detach().numpy().view(np.uint32)
        assert int(np.bitwise_xor(qa, qb).max()) == 0, "Meta triad u32_xor roundtrip mismatch!"
    m.meta_head.set_identity_fallback()
    zf0 = m.meta_head.forward_ai(z_grid.detach(), x48, m7)
    assert torch.equal(zf0, z_grid.detach()), "Q11 identity fallback failed!"

    # 7. Isolated Omni-LoRA proof (pure text u32_xor === 0 while omni changes!) + unfolded Block-3 export
    n_lora = m.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
    assert n_lora > 0
    with torch.no_grad():
        t_pre_l = m.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"]
        o_pre_l = m.forward_omni(batch, is_live=True)["promo_logit_1hz"]
        for blk in m.b1_text.blocks[m.b1_text.tier1_layers :]:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                sub = getattr(blk, nm)
                if sub.lora_a is not None and sub.lora_b is not None:
                    sub.lora_a.add_(0.25)
                    sub.lora_b.add_(5.0)
        t_post_l = m.forward_text(t_ids, t_msk, eg_ids, ts20)["logit_ai_3"]
        o_post_l = m.forward_omni(batch, is_live=True)["promo_logit_1hz"]
    lora_text_xor = int(np.bitwise_xor(t_pre_l.numpy().view(np.uint32), t_post_l.numpy().view(np.uint32)).max())
    lora_omni_diff = float((o_pre_l - o_post_l).abs().max().item())
    assert lora_text_xor == 0, f"Omni-LoRA leaked into pure text! xor={lora_text_xor}"
    assert lora_omni_diff > 1e-3, f"Omni-LoRA inactive on forward_omni! diff={lora_omni_diff}"
    # Verify default fold_lora_weff_inplace() preserves b1_text Omni-LoRA unfolded in Block 3
    assert m.fold_lora_weff_inplace() == 0, "b1_text Omni-LoRA must remain unfolded!"
    assert any(k.endswith(".lora_a") and infer_block_id(k) == 3 for k in m.state_dict()), "LoRA must route to Block 3!"
    # Re-scale perturbed LoRA to small realistic delta for FP16/ORT export test
    with torch.no_grad():
        for blk in m.b1_text.blocks[m.b1_text.tier1_layers :]:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "ffn_up", "ffn_down"):
                sub = getattr(blk, nm)
                if sub.lora_a is not None and sub.lora_b is not None:
                    sub.lora_a.mul_(0.05)
                    sub.lora_b.mul_(0.005)
    # 7b. Shrinkage-ZCA + [0..7] prefix mask + b4_vis fused_map/ocr_p_han check
    zca_rep = m.fit_and_set_shrinkage_zca(0.05)
    assert float(m.b2_aud.zca_inv_norm_white[:CTC_SPECIAL_PREFIX_LEN].abs().max().item()) == 0.0
    with torch.no_grad():
        a_zca = m.forward_audio(mel)
        v_zca = m.forward_vision(frames[:1, :1].reshape(1, 3, 64, 64))
    assert float(a_zca["ctc_logits_12hz"][..., :CTC_SPECIAL_PREFIX_LEN].max().item()) < -5000.0, "CTC [0..7] not masked!"
    assert float(v_zca["ocr_p_han"][..., :CTC_SPECIAL_PREFIX_LEN].max().item()) < 1e-6, "OCR [0..7] not masked!"
    assert "fused_map" in v_zca and v_zca["fused_map"].ndim == 4, "Missing b4_vis fused_map!"
    assert zca_rep["start"] == CTC_SPECIAL_PREFIX_LEN
    # 8. opt2_full() 1-frame FastViTHDDeepS3V6 sanity (qb_heads + FP16 activation bound!)
    with torch.no_grad():
        v_opt2 = FastViTHDDeepS3V6(V500OmniConfig.opt2_full()).eval()
        vo = v_opt2(torch.randn(1, 3, 192, 320))
        assert vo["vis_tok"].shape == (1, 8, 384), f"opt2 vis_tok shape={vo['vis_tok'].shape}"
        assert float(vo["feat_roi"].abs().max().item()) < 1e3, f"opt2 feat_roi overflow={vo['feat_roi'].abs().max()}"
        assert float(vo["vis_tok"].abs().max().item()) < 1e3, f"opt2 vis_tok overflow={vo['vis_tok'].abs().max()}"
    with tempfile.TemporaryDirectory(prefix="v500_smoke_") as td:
        rep = export_v500_bootable_bundle(m, td, verify_rehydrate=True)
    print(json.dumps({
        "status": "PASS",
        "f6_u32_xor": u32_f6,
        "pre_vis_u32_xor": u32_vis,
        "pre_page_u32_xor": u32_page,
        "lora_text_xor": lora_text_xor,
        "lora_omni_diff": round(lora_omni_diff, 4),
        "bn_fold_diff": round(bn_diff, 8),
        "meta_min_dz": round(min_dz, 6),
        "n_dw_no_decay": len(dw_ids),
        "zip_mib": rep["zip_mib"],
        "allowlist_count": rep["allowlist_count"],
        "rehydrate_verified": rep["rehydrate_verified"],
    }, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Omni Model")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        return _run_smoke_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
