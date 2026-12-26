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
    """Straight-through symmetric W8 fake-quant clamped to FP16_MIN_NORMAL."""
    c = validate_no_u4_codec(codec)
    if c in ("fp16", "fp16_bp2", "f32_exact"):
        return w
    wf = w.float()
    if c in ("w8_cout", "w8_cout_sc_bp2") or wf.ndim != 2 or (wf.shape[1] % gs != 0):
        flat = wf.reshape(wf.shape[0], -1)
        scale = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
        q = torch.round(flat / scale).clamp(-127.0, 127.0) * scale
        deq = q.reshape_as(wf).to(w.dtype)
    else:
        rows, cols = wf.shape
        g = wf.reshape(rows, cols // gs, gs)
        scale = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
        q = torch.round(g / scale).clamp(-127.0, 127.0) * scale
        deq = q.reshape(rows, cols).to(w.dtype)
    return w + (deq - w).detach()


def _dequant_w8_no_grad(w: torch.Tensor, codec: str, gs: int = 64) -> torch.Tensor:
    """Deterministic FP32 W8 quant-dequant matching MGVZ12-A v2.1 storage."""
    c = validate_no_u4_codec(codec)
    wf = w.detach().float()
    if c == "f32_exact":
        return wf.clone()
    if c in ("fp16", "fp16_bp2"):
        return wf.clamp(-FP16_MAX_NORMAL, FP16_MAX_NORMAL).to(torch.float16).float()
    if c in ("w8_cout", "w8_cout_sc_bp2") or wf.ndim != 2 or (wf.shape[1] % gs != 0):
        flat = wf.reshape(wf.shape[0], -1)
        scale = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
        scale_f16 = scale.to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
        q = torch.round(flat / scale_f16).clamp(-127.0, 127.0)
        return (q * scale_f16).reshape_as(wf)
    rows, cols = wf.shape
    g = wf.reshape(rows, cols // gs, gs)
    scale = (g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(FP16_MIN_NORMAL)
    scale_f16 = scale.to(torch.float16).float().clamp_min(FP16_MIN_NORMAL)
    q = torch.round(g / scale_f16).clamp(-127.0, 127.0)
    return (q * scale_f16).reshape(rows, cols)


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
            elif self.qat_active or (not self.base_frozen):
                wb_f = w.float()
            else:
                wb_f = _dequant_w8_no_grad(w, self.quant_mode, self.gs)
            w_eff = wb_f + self.lora_scale * torch.matmul(self.lora_b.float(), self.lora_a.float())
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
        return F.conv1d(x, w, b, stride=self.stride, padding=self.padding, groups=self.groups)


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


def set_v500_qat_mode(
    model: nn.Module,
    active: bool,
    codec_map: Optional[Mapping[str, str]] = None,
) -> int:
    """Toggle ZERO-U4 W8 fake-quantization across all Q*V500 submodules."""
    n_updated = 0
    for name, mod in model.named_modules():
        if isinstance(mod, (QLoraLinearV500, QConv1dV500, QConv2dV500, QEmbeddingV500)):
            mod.qat_active = bool(active)
            if codec_map is not None:
                key = f"{name}.weight"
                if key in codec_map:
                    c = validate_no_u4_codec(codec_map[key])
                    if isinstance(mod, QConv2dV500) and mod.groups > 1:
                        c = "fp16"
                    elif isinstance(mod, QConv1dV500) and mod.groups > 1:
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
    B, C, H2, W2 = x.shape
    H, W = H2 // 2, W2 // 2
    t1 = x.reshape(B * C, H, 2, W2)
    t2 = t1.permute(0, 2, 1, 3)
    t3 = t2.reshape(B * C * 2, H, W, 2)
    t4 = t3.permute(0, 3, 1, 2)
    return t4.reshape(B, C * 4, H, W)


def pixel_shuffle_4d_2x(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact F.pixel_shuffle(x, 2) using strictly <= 4D tensors (5 ops, 0 Where)."""
    B, C4, Hh, Wh = x.shape
    C_out = C4 // 4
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
    half = x.shape[-1] // 2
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
    n_heads = q.shape[1]
    hd = q.shape[-1]
    scale = 1.0 / math.sqrt(float(hd))
    if n_kv_heads == n_heads:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)
    if n_kv_heads == 1:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)
    g = n_heads // n_kv_heads
    outs: List[torch.Tensor] = []
    for kv_i in range(n_kv_heads):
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

class R0FastRouterV500(nn.Module):
    """Lightweight Tier-0 text fast-filter (blocks ~70% clean short comments)."""

    def __init__(self, cfg: V500OmniConfig) -> None:
        super().__init__()
        self.emb = QEmbeddingV500(cfg.vocab_size, cfg.r0_emb_dim, padding_idx=0, quant_mode="fp16")
        self.conv = QConv1dV500(cfg.r0_emb_dim, cfg.r0_hid, kernel_size=3, padding=1, quant_mode="w8_cout")
        self.fc = QLoraLinearV500(cfg.r0_hid, cfg.r0_hid, bias=True, quant_mode="w8_cout")
        self.head_ai = QLoraLinearV500(cfg.r0_hid, 1, bias=True, quant_mode="fp16")
        self.head_pr = QLoraLinearV500(cfg.r0_hid, 1, bias=True, quant_mode="fp16")

    def forward(self, token_ids: torch.Tensor, attn_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m = attn_mask.to(self.emb.weight.dtype).unsqueeze(-1)
        x = self.emb(token_ids) * m
        h = F.silu(self.conv(x.transpose(1, 2))).transpose(1, 2) * m
        pooled = h.sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        z = F.silu(self.fc(pooled))
        return self.head_ai(z).squeeze(-1), self.head_pr(z).squeeze(-1)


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
        seg_lens: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        xm = x * m_tok
        w = w_2d.unsqueeze(1).to(xm.dtype)
        if seg_lens is not None and len(seg_lens) > 1:
            parts: List[torch.Tensor] = []
            cur = 0
            for sl in seg_lens:
                end = cur + int(sl)
                if end > cur:
                    seg = xm[:, cur:end, :]
                    pad_s = _left_zero_pad_3d(seg.transpose(1, 2), self.canon_k - 1)
                    parts.append(F.conv1d(pad_s, w, bias=None, stride=1, padding=0, groups=self.dim).transpose(1, 2))
                cur = end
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
        seg_lens: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        Bi, Li = (int(B), int(L)) if torch.onnx.is_in_onnx_export() else (B, L)
        x_a = self._causal_canon(x, self.conv_pre_attn, m_tok, seg_lens=seg_lens) if self.conv_pre_attn is not None else x
        h1 = self.ln1(x_a) * m_tok
        q = self.q_proj(h1, use_lora=use_lora).reshape(Bi, Li, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h1, use_lora=use_lora).reshape(Bi, Li, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.v_proj(h1, use_lora=use_lora).reshape(Bi, Li, self.n_kv_heads, self.head_dim).transpose(1, 2)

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
        ao = (ao * gate).transpose(1, 2).reshape(Bi, Li, self.dim)
        x = (x + self.o_proj(self.attn_sub_ln(ao), use_lora=use_lora)) * m_tok

        x_f = self._causal_canon(x, self.conv_pre_ffn, m_tok, seg_lens=seg_lens) if self.conv_pre_ffn is not None else x
        h2 = self.ln2(x_f) * m_tok
        ffn_h = self.act(self.ffn_up(h2, use_lora=use_lora))
        x = (x + self.ffn_down(self.ffn_sub_ln(ffn_h), use_lora=use_lora)) * m_tok
        return x, v_raw


class HoloBlock2DofV500(nn.Module):
    """Lightweight isolated 3-class residual calibration head with FP32 2-DOF scale."""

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
        self.final_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)

        # Physically isolated dual 3-class subtrees (F6_u32_xor === 0!)
        self.ai_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.ai_fc = QLoraLinearV500(self.dim, self.dim // 2, bias=True, quant_mode="w8_cout")
        self.ai_cls3 = QLoraLinearV500(self.dim // 2, 3, bias=True, quant_mode="fp16")
        self.ai_holo = HoloBlock2DofV500(self.dim // 2)
        self.ai_raid32 = QLoraLinearV500(self.dim // 2, 32, bias=False, quant_mode="fp16")

        self.pr_norm = NoBiasLayerNormV500(self.dim, FP16_LN_EPS_TRUNK)
        self.pr_fc = QLoraLinearV500(self.dim, self.dim // 2, bias=True, quant_mode="w8_cout")
        self.pr_cls3 = QLoraLinearV500(self.dim // 2, 3, bias=True, quant_mode="fp16")
        self.pr_holo = HoloBlock2DofV500(self.dim // 2)

        hd = self.dim // int(cfg.text_n_heads)
        rope_len = max(int(cfg.max_pos), 3072)
        cos_t, sin_t = _build_rope_tables(rope_len, hd, cfg.rope_theta)
        self.register_buffer("rope_cos", cos_t, persistent=False)
        self.register_buffer("rope_sin", sin_t, persistent=False)

    def _embed_tokens(
        self,
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        eg_ids: Optional[torch.Tensor] = None,
        tok_side20: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m_tok = attn_mask.to(self.word_proj.weight.dtype).unsqueeze(-1)
        x = self.word_proj(self.word_emb_a(token_ids)) * m_tok
        if tok_side20 is not None:
            ts = tok_side20.to(x.dtype)
            x = (x + self.tok_side_fc2(F.silu(self.tok_side_fc1(self.tok_side_norm(ts))))) * m_tok
        if eg_ids is not None:
            x = (x + self.engram_ref[0](x, eg_ids, attn_mask)) * m_tok
        return x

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

        class _BaseBbProxy:
            def __init__(self, bb: "PreLnMmBertBackboneV500") -> None:
                self.blocks = [_BaseBlkProxy(b) for b in bb.blocks]
                self.skip_layers = bb.skip_layers
                self.tier1_layers = bb.tier1_layers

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

        h = x
        skip_toks: List[torch.Tensor] = []
        h_t1: Optional[torch.Tensor] = None
        v_cache: Dict[int, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
            if blk.swa_window_radius > 0 and L > blk.swa_window_radius + 1:
                pos = torch.arange(L, device=x.device)
                dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()
                swa_bad = (dist > blk.swa_window_radius).to(x.dtype).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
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
        is_live: bool = False,
        use_lora: bool = True,
        rope_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute upper L6..L11 layers with isolated Omni-LoRA & time-based causality."""
        B, L, _ = x.shape
        dt = x.dtype
        m_tok = attn_mask.to(dt).unsqueeze(-1)
        base_bias = (1.0 - attn_mask.to(dt)).unsqueeze(1).unsqueeze(2) * FP16_MASK_NEG
        if is_live:
            if pos_ticks is not None:
                pt = pos_ticks.to(torch.float32)
                live_bad = (pt.unsqueeze(1) > pt.unsqueeze(2)).to(dt).unsqueeze(1) * FP16_MASK_NEG
                base_bias = base_bias + live_bad
            else:
                idx = torch.arange(L, device=x.device)
                live_bad = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(dt).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
                base_bias = base_bias + live_bad

        if pos_ticks is not None:
            rope_max = int(self.rope_cos.shape[2]) - 1
            p_idx = pos_ticks.to(torch.int32).clamp(0, rope_max)
            c_base = F.embedding(p_idx, self.rope_cos[0, 0]).unsqueeze(1).to(dt)
            s_base = F.embedding(p_idx, self.rope_sin[0, 0]).unsqueeze(1).to(dt)
        else:
            c_base = self.rope_cos[:, :, :L, :].to(dt)
            s_base = self.rope_sin[:, :, :L, :].to(dt)
        if rope_mask is not None:
            rm = rope_mask.to(dt).view(B, 1, L, 1)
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
        h = x
        v_cache: Dict[int, torch.Tensor] = {}
        stop = min(self.tier1_layers, self.n_layers)
        for i in range(stop):
            blk = self.blocks[i]
            v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
            if blk.swa_window_radius > 0 and L > blk.swa_window_radius + 1:
                pos = torch.arange(L, device=x.device)
                dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()
                swa_bad = (dist > blk.swa_window_radius).to(x.dtype).unsqueeze(0).unsqueeze(0) * FP16_MASK_NEG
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
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        m = attn_mask.to(h_last.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        # Explicit masked pooling (L17!)
        u_ai = F.silu(self.ai_fc((self.ai_norm(h_last) * m).sum(dim=1) / denom))
        z_ai3 = self.ai_cls3(u_ai)
        d_ai = self.ai_holo(u_ai)
        z_ai3_s = torch.cat([z_ai3[:, :1], z_ai3[:, 1:] + d_ai], dim=-1)
        e_raid32 = F.normalize(self.ai_raid32(u_ai).float(), dim=-1, eps=1e-6)

        u_pr = F.silu(self.pr_fc((self.pr_norm(h_last) * m).sum(dim=1) / denom))
        z_pr3 = self.pr_cls3(u_pr)
        d_pr = self.pr_holo(u_pr)
        z_pr3_s = torch.cat([z_pr3[:, :1], z_pr3[:, 1:] + d_pr], dim=-1)

        inv_t = 1.0 / max(float(temperature), 0.1)
        ln2 = math.log(2.0)
        z_ai = torch.logsumexp(z_ai3_s.float()[:, 1:] * inv_t, dim=-1) - z_ai3_s.float()[:, 0] * inv_t - ln2
        z_pr = torch.logsumexp(z_pr3_s.float()[:, 1:] * inv_t, dim=-1) - z_pr3_s.float()[:, 0] * inv_t - ln2
        return {
            "logit_ai_3": _canon_zero(z_ai3_s),
            "logit_pr_3": _canon_zero(z_pr3_s),
            "z_ai": _canon_zero(z_ai),
            "z_pr": _canon_zero(z_pr),
            "e_raid32": _canon_zero(e_raid32),
        }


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
        Bi, Ti = (int(B), int(T)) if torch.onnx.is_in_onnx_export() else (B, T)
        h1 = self.ln1(x)
        q = _apply_rope_4d(self.q_proj(h1).reshape(Bi, Ti, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope_4d(self.k_proj(h1).reshape(Bi, Ti, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v_raw = self.v_proj(h1).reshape(Bi, Ti, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.vres_logit is not None and v_anchor is not None:
            lam = torch.sigmoid(self.vres_logit.float()).to(v_raw.dtype).view(1, self.n_kv_heads, 1, 1)
            v = (1.0 - lam) * v_raw + lam * v_anchor
        else:
            v = v_raw
        ao = _sdpa_gqa_4d(q, k, v, attn_bias=causal_bias, n_kv_heads=self.n_kv_heads)
        gate = self.headwise_gate(h1).transpose(1, 2).unsqueeze(-1)
        ao = (ao * gate).transpose(1, 2).reshape(Bi, Ti, self.dim)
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
        T6 = int(x6.shape[1]) if torch.onnx.is_in_onnx_export() else x6.shape[1]
        Bi = int(B) if torch.onnx.is_in_onnx_export() else B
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

        # Ordered-pair 3.125Hz packing (preserves token order!)
        if int(T6) % 2 != 0:
            h_pad = F.pad(h, (0, 0, 0, 1), mode="constant", value=0.0)
        else:
            h_pad = h
        T3 = int(h_pad.shape[1]) // 2 if torch.onnx.is_in_onnx_export() else (h_pad.shape[1] // 2)
        h_pair = h_pad.reshape(Bi, T3, self.dim * 2)
        h_q = self.pair_proj(h_pair)

        # Strict causal Pre-L6_Aud (pad=(4, 0); optional ring_state [B, out_dim, 4])
        ht = h_q.transpose(1, 2)
        if ring_state is not None:
            ht_cat = torch.cat([ring_state.to(ht.dtype), ht], dim=-1)
        else:
            ht_cat = F.pad(ht, (4, 0), mode="constant", value=0.0)
        aud_tok = h_q + self.pre_l6_aud_pw(self.pre_l6_aud(ht_cat).transpose(1, 2))
        next_ring = ht_cat[:, :, -4:]

        if mel_mask is not None:
            ratio = max(1, mel_mask.shape[1] // max(1, T3))
            aud_mask = (mel_mask[:, ::ratio][:, :T3] > 0.5).to(aud_tok.dtype)
            if aud_mask.shape[1] < T3:
                aud_mask = F.pad(aud_mask, (0, T3 - aud_mask.shape[1]), mode="constant", value=0.0)
        else:
            aud_mask = torch.ones((B, T3), dtype=aud_tok.dtype, device=aud_tok.device)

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
        cos_f, sin_f = _build_rope_tables(4096, hd, float(cfg.rope_theta))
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
    ) -> torch.Tensor:
        """Build zero-Where X-/->R CoT + optional Live (0,0) causal attention bias."""
        # mod_id: [B, S] in {0=Aud, 1=Vis, 2=Page, 3=CoT}
        q_is_cot = (mod_id == 3).to(dtype).unsqueeze(2)    # [B, S, 1]
        k_is_cot = (mod_id == 3).to(dtype).unsqueeze(1)    # [B, 1, S]
        # Block X -> CoT (X -/-> R => CoT perturbation gives u32_xor === 0 on X!)
        block_x_to_r = (1.0 - q_is_cot) * k_is_cot
        bias = block_x_to_r * FP16_MASK_NEG
        pad_block = (1.0 - tok_mask.to(dtype)).unsqueeze(1) * FP16_MASK_NEG
        bias = bias + pad_block
        if is_live:
            q_non_cot = (mod_id != 3).to(dtype).unsqueeze(2)
            k_non_cot = (mod_id != 3).to(dtype).unsqueeze(1)
            future = (tok_pos.unsqueeze(1) > tok_pos.unsqueeze(2)).to(dtype)
            # In Live (0,0), non-CoT queries (incl. PageText at t=0) cannot peek future keys!
            bias = bias + (q_non_cot * k_non_cot * future) * FP16_MASK_NEG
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
        S = x.shape[1]

        tok_mask = torch.cat([
            aud_mask.to(dt),
            vis_mask.to(dt),
            page_mask.to(dt),
            torch.ones((B, self.cot_m), dtype=dt, device=dev),
        ], dim=1)
        mod_id = torch.cat([
            torch.zeros((B, Na), dtype=torch.int64, device=dev),
            torch.ones((B, Nv), dtype=torch.int64, device=dev),
            torch.full((B, Np), 2, dtype=torch.int64, device=dev),
            torch.full((B, self.cot_m), 3, dtype=torch.int64, device=dev),
        ], dim=1)
        # NoPE mask: 1 on Aud/Vis, 0 on PageText & CoT slots!
        rope_mask_1d = torch.cat([
            torch.ones((B, Na + Nv), dtype=dt, device=dev),
            torch.zeros((B, Np + self.cot_m), dtype=dt, device=dev),
        ], dim=1)
        tok_pos = torch.cat([
            aud_pos.to(torch.float32),
            vis_pos.to(torch.float32),
            torch.zeros((B, Np + self.cot_m), dtype=torch.float32, device=dev),
        ], dim=1)

        # Native TensorLeap Wave-3 dispatch (non-live, no separate k_null sink, CUDA)
        tl_mode = self._tensorleap_mode if mode == "auto" else str(mode)
        h_out: Optional[torch.Tensor] = None
        if (
            tl_mode != "off"
            and x.is_cuda
            and (not is_live)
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
            attn_bias = self._build_allow_bias(mod_id, tok_pos, tok_mask, is_live=is_live, dtype=dt)
            idx_pos = torch.arange(S, device=dev).unsqueeze(0)
            c_base = self.rope_cos[:, :, :S, :].to(dt)
            s_base = self.rope_sin[:, :, :S, :].to(dt)
            rm = rope_mask_1d.view(B, 1, S, 1)
            # Multiplicative NoPE mask (0 Where ops!)
            cos = 1.0 + rm * (c_base - 1.0)
            sin = rm * s_base
            m_u = tok_mask.unsqueeze(-1)
            # Zero bias col for additive k_null sink
            z_sink = torch.zeros((B, 1, S, 1), dtype=dt, device=dev)
            attn_bias_sink = torch.cat([z_sink, attn_bias], dim=-1)
            h = x
            seg_l = (
                (int(Na), int(Nv), int(Np), int(self.cot_m))
                if torch.onnx.is_in_onnx_export()
                else (Na, Nv, Np, self.cot_m)
            )
            v_cache: Dict[int, torch.Tensor] = {}
            for i, blk in enumerate(self.blocks):
                v_anc = v_cache.get(blk.vres_anchor) if blk.vres_anchor is not None else None
                h, v_raw = blk(h, m_u, attn_bias_sink, cos, sin, v_anchor=v_anc, k_null=self.k_null, seg_lens=seg_l)
                v_cache[i] = v_raw
            h_out = self.final_norm(h) * m_u
            del idx_pos

        cot_h = h_out[:, Na + Nv + Np :, :]  # [B, M=4, dim]
        cot_pool = cot_h.mean(dim=1)
        cbm_post8 = self.post_cbm8(cot_pool)
        cbm14_logits = torch.cat([cbm_pre6, cbm_post8], dim=-1)  # [B, 14]
        z_free_res = torch.tanh(self.free_res_head(cot_pool)).squeeze(-1)  # bounded [-1, 1]

        # Centered intra-second pooling on Audio+Vis stream (0 Mod op!)
        av_h = h_out[:, : Na + Nv, :]
        av_pos = torch.cat([aud_pos, vis_pos], dim=1)
        av_mask = torch.cat([aud_mask, vis_mask], dim=1).to(dt)
        t_sec = torch.div(av_pos.to(torch.float32), float(TMROPE_TICK_HZ)).floor()
        t_rel = t_sec - t_sec[:, :1]
        sec_grid = torch.arange(out_sec, dtype=torch.float32, device=dev).view(1, out_sec, 1)
        hit = (1.0 - (t_rel.unsqueeze(1) - sec_grid).abs().clamp(0.0, 1.0)).to(dt) * av_mask.unsqueeze(1)
        denom = hit.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_1hz = self.temp_in_proj(torch.bmm(hit, av_h) / denom)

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

    def forward(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(h).unsqueeze(1)
        k = self.k_proj(r).unsqueeze(1)
        v = self.v_proj(r).unsqueeze(1)
        kn = self.k_null.to(k.dtype) + (k[:, :, :1, :] * 0.0)
        vn = kn * 0.0
        ao = _sdpa_gqa_4d(q, torch.cat([kn, k], dim=2), torch.cat([vn, v], dim=2), n_kv_heads=1)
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
        self.delta_head = QLoraLinearV500(self.dim, 1, bias=True, quant_mode="fp16", init_mode="zero")

    def forward(self, h_1hz: torch.Tensor, feat_roi: torch.Tensor) -> torch.Tensor:
        # h_1hz: [B, T, dim], feat_roi: [B, S_roi, dim]
        r = self.roi_proj(feat_roi)
        h = h_1hz
        for layer in self.layers:
            h = layer(h, r)
        return _canon_zero(self.delta_head(h.mean(dim=1)).squeeze(-1))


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
        self.w_slope_raw = nn.Parameter(torch.full((self.in_dim, self.n_knots), -4.0, dtype=torch.float32))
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
            "r0": R0FastRouterV500(self.cfg),
            "engram": Engram4H16382V500(self.cfg),
        })
        self.b1_text = PreLnMmBertBackboneV500(self.cfg, self.b0_r0["engram"])  # type: ignore[arg-type]
        self.b2_aud = ZipS16DualAudioV500(self.cfg)
        self.b3_omni_tmp = OmniFusion2L384V500(self.cfg)
        self.b4_vis = FastViTHDDeepS3V6(self.cfg)
        self.b5_sys2 = System2VerifierV500(self.cfg)
        self.meta_head = OmniMetaV500Head()

    def zero_engram_row0_and_grads(self) -> None:
        self.b0_r0["engram"].zero_engram_row0_and_grads()  # type: ignore[operator]

    def set_qat_mode(self, active: bool, codec_map: Optional[Mapping[str, str]] = None) -> int:
        return set_v500_qat_mode(self, active, codec_map=codec_map)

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

    def fit_and_set_shrinkage_zca(self, shrinkage_lambda: float = 0.05) -> Dict[str, Any]:
        """Fit FP64 Shrinkage-ZCA on word_emb_a[8:cjk_end] and install on Audio/Vision tie heads."""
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
        }

    def init_from_mmbert_small(self, mmbert_dir: Union[str, Path]) -> Dict[str, Any]:
        """Copy monotonic 12-layer weights from offline jhu-clsp/mmBERT-small (0 SVD on Wq/Wk)."""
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
        with torch.no_grad():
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
        self.invalidate_eval_caches()
        return {"mmbert_dir": str(root), "layers_mapped": pairs, "n_copied": n_copied}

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
        n = self.b4_vis.reparameterize_inplace()
        self.invalidate_eval_caches()
        return n

    def apply_mgvz12a_roundtrip_inplace(self, codec_map: Optional[Mapping[str, str]] = None) -> int:
        """Simulate exact MGVZ12-A v2.1 W8/FP16 roundtrip in-place before QAT/eval."""
        n_rt = 0
        with torch.no_grad():
            for name, mod in self.named_modules():
                if isinstance(mod, (QLoraLinearV500, QConv1dV500, QConv2dV500, QEmbeddingV500)):
                    c = codec_map.get(f"{name}.weight", mod.quant_mode) if codec_map else mod.quant_mode
                    if isinstance(mod, (QConv1dV500, QConv2dV500)) and mod.groups > 1:
                        c = "fp16"
                    deq = _dequant_w8_no_grad(mod.weight, c)
                    mod.weight.copy_(deq.to(mod.weight.dtype))
                    n_rt += 1
        self.zero_engram_row0_and_grads()
        self.invalidate_eval_caches()
        return n_rt

    def invalidate_eval_caches(self) -> None:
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
        z_r0_ai, z_r0_pr = self.b0_r0["r0"](token_ids, attn_mask)  # type: ignore[operator]
        x = self.b1_text._embed_tokens(token_ids, attn_mask, eg_ids, tok_side20)
        h_last, skip_toks, h_t1 = self.b1_text.forward_blocks(x, attn_mask, mode=mode, use_lora=False)
        out = self.b1_text.forward_readouts(h_last, attn_mask, temperature=temperature)
        out["z_r0"] = _canon_zero(z_r0_ai)
        out["z_r0_pr"] = _canon_zero(z_r0_pr)
        out["h_l5"] = skip_toks[0] if skip_toks else (h_t1 if h_t1 is not None else h_last)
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
        vis_mask = batch.get("vis_frame_mask")
        if vis_mask is None:
            vis_mask = batch.get("vis_mask")
        if vis_mask is None:
            vis_mask = torch.ones((B, Nf * K), dtype=dt, device=dev)
        elif vis_mask.shape[1] == Nf:
            vis_mask = vis_mask.to(dt).unsqueeze(-1).expand(B, Nf, K).reshape(B, Nf * K)
        else:
            vis_mask = vis_mask.to(dt)
        cbm_vis2 = vis_raw["cbm_vis2"].reshape(B, Nf, 2).mean(dim=1)
        feat_roi = vis_raw["feat_roi"].reshape(B, Nf * vis_raw["feat_roi"].shape[1], self.cfg.dim)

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
        pos_u = torch.cat([aud_pos, vis_pos, torch.zeros((B, Np), dtype=torch.float32, device=dev)], dim=1)
        rm_u = torch.cat([
            torch.ones((B, Na + Nv), dtype=dt, device=dev),
            torch.zeros((B, Np), dtype=dt, device=dev),
        ], dim=1)
        h12_u = self.b1_text.forward_upper_l6_l11(
            x_u, mask_u, pos_ticks=pos_u, is_live=live, use_lora=True, rope_mask=rm_u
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
            mode=mode,
            bwd_start_layer=bwd_start_layer,
            base_frozen=base_frozen,
            recompute_ffn_up=recompute_ffn_up,
            out_sec=out_sec,
            pre_page_h6=page_h6,
        )

        # System-2 VOD-only ROI delta (strictly 0.0 when Live or disabled!)
        if run_sys2 and not live:
            z_sys2_delta = self.b5_sys2(fus_out["h_1hz"], feat_roi)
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
        }

    forward_omni_window = forward_omni


# ---------------------------------------------------------------------------
# 10. Opset-17 Export Wrappers, Dual-Target Rehydrator & 18-File ZIP Builder
# ---------------------------------------------------------------------------

class _R0ExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.r0 = m.b0_r0["r0"]

    def forward(self, token_ids: torch.Tensor, attn_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.r0(token_ids, attn_mask)  # type: ignore[operator]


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
        h_last, _, _ = self.b1.forward_blocks(x, attn_mask, mode="off", use_lora=False)
        out = self.b1.forward_readouts(h_last, attn_mask)
        return out["logit_ai_3"], out["logit_pr_3"], out["z_ai"], out["z_pr"]


class _AudExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b2 = m.b2_aud

    def forward(self, mel: torch.Tensor, ring_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.b2(mel, mel_mask=None, ring_state=ring_state, tie_word_emb=None)
        return out["aud_tok"], out["ctc_logits_12hz"], out["vad_logits_12hz"], out["pre_l6_ring"]


class _VisExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b4 = m.b4_vis

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.b4(frames, spatial_prior_bias=None, tie_word_emb=None)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = aud_tok.dtype
        Na = int(aud_tok.shape[1]) if torch.onnx.is_in_onnx_export() else aud_tok.shape[1]
        Nv = int(vis_tok.shape[1]) if torch.onnx.is_in_onnx_export() else vis_tok.shape[1]
        Np = int(page_h6.shape[1]) if torch.onnx.is_in_onnx_export() else page_h6.shape[1]
        m_a_u = aud_tok + self.b3.mod_emb[0].to(dt).view(1, 1, -1)
        m_v_u = vis_tok + self.b3.mod_emb[1].to(dt).view(1, 1, -1)
        m_p_u = page_h6 + self.b3.mod_emb[2].to(dt).view(1, 1, -1)
        x_u = torch.cat([m_a_u, m_v_u, m_p_u], dim=1)
        mask_u = torch.cat([aud_mask.to(dt), vis_mask.to(dt), page_mask.to(dt)], dim=1)
        pos_u = torch.cat([aud_pos, vis_pos, page_mask.to(torch.float32) * 0.0], dim=1)
        rm_u = torch.cat([
            torch.ones_like(aud_mask, dtype=dt),
            torch.ones_like(vis_mask, dtype=dt),
            torch.zeros_like(page_mask, dtype=dt),
        ], dim=1)
        h12_u = self.b1_upper.forward_upper_l6_l11(
            x_u, mask_u, pos_ticks=pos_u, is_live=True, use_lora=True, rope_mask=rm_u
        )
        aud_h12 = h12_u[:, :Na, :]
        vis_h12 = h12_u[:, Na : Na + Nv, :]
        page_h12 = h12_u[:, Na + Nv : Na + Nv + Np, :]
        out = self.b3(
            aud_h12, aud_mask, aud_pos, vis_h12, vis_mask, vis_pos,
            page_h12, page_mask, cbm_vis2, cbm_aud2,
            is_live=True, mode="off", out_sec=8, pre_page_h6=page_h6,
        )
        return out["promo_logit_1hz"], out["core_logit_1hz"], out["cbm14_pre_6"], out["cbm14_logits"]


class _Sys2ExportWrap(nn.Module):
    def __init__(self, m: MeguvizOmniV500Model) -> None:
        super().__init__()
        self.b5 = m.b5_sys2

    def forward(self, h_1hz: torch.Tensor, feat_roi: torch.Tensor) -> torch.Tensor:
        return self.b5(h_1hz, feat_roi)


def _export_clean_onnx(
    mod: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    input_names: Sequence[str],
    output_names: Sequence[str],
    out_path: Path,
    mgvz_keys: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export pure-FP32 Opset-17 INT32 skeleton graph (stripping MGVZ-bound raw weight payloads)."""
    torch.onnx.export(
        mod,
        inputs,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamo=False,
    )
    if mgvz_keys is not None:
        import onnx
        mp = onnx.load(str(out_path))
        n_stripped = 0
        for init_t in mp.graph.initializer:
            if _resolve_mgvz_tensor_key(init_t.name, mgvz_keys) is not None:
                init_t.ClearField("raw_data")
                init_t.ClearField("float_data")
                init_t.ClearField("double_data")
                init_t.ClearField("int32_data")
                init_t.ClearField("int64_data")
                n_stripped += 1
        if n_stripped > 0:
            onnx.save(mp, str(out_path))
    rep = validate_v500_onnx_graph(out_path, max_rank=MAX_ONNX_RANK_V500, forbid_cast_int64=True, allow_dyn_int8=False)
    if not bool(rep.get("ok", False)):
        raise ValueError(f"ONNX gate failed on {out_path.name}: {rep}")
    return rep


def _make_empty_mvzp(src_skel_bytes: bytes) -> bytes:
    """Emit a deterministic identity MVZP header binding src_skel CRC32C."""
    crc = crc32c_bytes(src_skel_bytes)
    return MVZP_HEADER_STRUCT.pack(MVZP_MAGIC, crc, crc, len(src_skel_bytes), 0, b"\x00" * 8)


def _build_bind_map_bytes(state_dict: Mapping[str, torch.Tensor]) -> bytes:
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
        entries.append(
            BMAP_ENTRY_STRUCT.pack(
                ext_off, nbytes, idx, 0xFFFFFFFF, 0xFFFFFFFF, 0.0,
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
    """Rehydrate a pure-FP32 `.skel.onnx` from MGVZ12-A v2.1 weights."""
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

    # Inject true unpacked MGVZ12-A v2.1 weights into every bound initializer
    if mgvz_tensors is not None:
        n_injected = 0
        known_prefixes = tuple(p for p, _ in _WRAPPER_TO_MGVZ_PREFIXES) + (
            "b0_r0.", "b1_text.", "b2_aud.", "b3_omni_tmp.", "b4_vis.", "b5_sys2."
        )
        for init_name, init_t in init_map.items():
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

    # Fixed-order FP32 lora_add_T fold when explicit LoRA deltas are supplied
    if lora_deltas:
        for k, (la, lb, scale) in lora_deltas.items():
            if k in init_map:
                w = onnx.numpy_helper.to_array(init_map[k]).astype(np.float32)
                delta = (lb.astype(np.float32) @ la.astype(np.float32)) * np.float32(scale)
                w_eff = (w + delta) + np.float32(0.0)
                if not np.all(np.isfinite(w_eff)):
                    raise ValueError(f"Non-finite lora_add_T fold on {k}")
                new_t = onnx.numpy_helper.from_array(w_eff.astype(np.float32), name=k)
                init_map[k].CopyFrom(new_t)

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
        drop_nodes = []
        for nd in model_proto.graph.node:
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
                    drop_nodes.append(nd)
        if drop_nodes:
            drop_ids = {id(nd) for nd in drop_nodes}
            kept = [nd for nd in model_proto.graph.node if id(nd) not in drop_ids]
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
            "lora_a", "lora_b",
        )
        inp_excl_tokens = ("lora_a", "lora_b", "engram", "cbm", "meta", "holo", "headwise_gate", "g1")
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

    # fp16_mixed: downcast >=4096-elem MatMul/Conv weights while preserving FP32 norms/gates/biases
    for init in model_proto.graph.initializer:
        low = init.name.lower()
        if any(k in low for k in ("gate", "vres", "canon", "norm", "bias", "engram", "cbm", "meta")):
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
    plan_name: str = "opt2_b6m_9m",
    manifest: Optional[Mapping[str, Any]] = None,
    charlm_path: Optional[Union[str, Path]] = None,
    vocab_path: Optional[Union[str, Path]] = None,
    meta_triad_bytes: Optional[bytes] = None,
    verify_rehydrate: bool = True,
) -> Dict[str, Any]:
    """Export exact 18-file DEFLATE-9 bootable ZIP (pure-FP32 Opset-17, ZERO U4)."""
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
    codec_map = plans.get(plan_name, plans.get("opt2_v500", next(iter(plans.values()))))
    mgvz_path = work_dir / "bundle_v12a_omni_v5.mgvz"
    mgvz_meta = pack_mgvz12a_v21(deploy_sd, out_path=mgvz_path, codec_overrides=codec_map, align_log2=8, canon_ver=5)

    # 2. Export 6 pure-FP32 Opset-17 INT32 skeletons (Forb(21)==={}, Cast(INT64)===0, max_rank<=4)
    L_t = min(16, cfg.max_len)
    H_v = 64 if cfg.dim < 384 else 192
    W_v = 64 if cfg.dim < 384 else 320
    skel_reports: Dict[str, Any] = {}
    t_ids = torch.randint(1, min(32, cfg.vocab_size), (1, L_t), dtype=torch.int32)
    t_msk = torch.ones((1, L_t), dtype=torch.float32)
    eg_ids = torch.randint(0, cfg.engram_prime_mod, (1, 4, L_t), dtype=torch.int32)
    ts20 = torch.zeros((1, L_t, cfg.tok_side_dim), dtype=torch.float32)
    skel_reports["r0"] = _export_clean_onnx(_R0ExportWrap(cpu_model), (t_ids, t_msk), ("token_ids", "attn_mask"), ("z_r0_ai", "z_r0_pr"), work_dir / "v500_r0_fp32.skel.onnx", mgvz_keys=deploy_sd)
    skel_reports["text"] = _export_clean_onnx(_TextExportWrap(cpu_model), (t_ids, t_msk, eg_ids, ts20), ("token_ids", "attn_mask", "eg_ids", "tok_side20"), ("logit_ai_3", "logit_pr_3", "z_ai", "z_pr"), work_dir / "v500_text_fp32.skel.onnx", mgvz_keys=deploy_sd)

    mel = torch.randn((1, 64, cfg.n_mels), dtype=torch.float32)
    ring = torch.zeros((1, cfg.dim, 4), dtype=torch.float32)
    skel_reports["aud"] = _export_clean_onnx(_AudExportWrap(cpu_model), (mel, ring), ("mel", "ring_state"), ("aud_tok", "ctc_logits_12hz", "vad_logits_12hz", "pre_l6_ring"), work_dir / "v500_aud_fp32.skel.onnx", mgvz_keys=deploy_sd)

    vis = torch.randn((1, 3, H_v, W_v), dtype=torch.float32)
    skel_reports["vis"] = _export_clean_onnx(_VisExportWrap(cpu_model), (vis,), ("frames",), ("vis_tok", "feat_roi", "cbm_vis2"), work_dir / "v500_vis_fp32.skel.onnx", mgvz_keys=deploy_sd)

    Na, Nv, Np = 4, cpu_model.b4_vis.k_q, 4
    skel_reports["omni_temp"] = _export_clean_onnx(
        _OmniTempExportWrap(cpu_model),
        (
            torch.randn(1, Na, cfg.dim), torch.ones(1, Na), torch.arange(Na, dtype=torch.float32).unsqueeze(0) * 16.0,
            torch.randn(1, Nv, cfg.dim), torch.ones(1, Nv), torch.zeros(1, Nv),
            torch.randn(1, Np, cfg.dim), torch.ones(1, Np),
            torch.zeros(1, 2), torch.zeros(1, 2),
        ),
        ("aud_tok", "aud_mask", "aud_pos", "vis_tok", "vis_mask", "vis_pos", "page_h6", "page_mask", "cbm_vis2", "cbm_aud2"),
        ("promo_logit_1hz", "core_logit_1hz", "cbm14_pre_6", "cbm14_logits"),
        work_dir / "v500_omni_temp_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
    )
    skel_reports["sys2"] = _export_clean_onnx(
        _Sys2ExportWrap(cpu_model),
        (torch.randn(1, 8, cfg.dim), torch.randn(1, 16, cfg.dim)),
        ("h_1hz", "feat_roi"),
        ("z_sys2_delta",),
        work_dir / "v500_sys2_fp32.skel.onnx",
        mgvz_keys=deploy_sd,
    )

    # 3. Companion 6x .fp16_patch.bin + v500_bind_map.bin + triad + vocab + charlm + manifest
    for tag in ("r0", "text", "aud", "vis", "omni_temp", "sys2"):
        skel_b = (work_dir / f"v500_{tag}_fp32.skel.onnx").read_bytes()
        (work_dir / f"v500_{tag}.fp16_patch.bin").write_bytes(_make_empty_mvzp(skel_b))

    bmap_bytes = _build_bind_map_bytes(deploy_sd)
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
    })
    (work_dir / "manifest_v500.json").write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")

    # 4. Write explicit 18-file DEFLATE-9 ZIP (no wildcards!) + bomb check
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
    if zip_mib > MAX_PLUGIN_ZIP_MIB:
        raise ValueError(f"Bootable ZIP {zip_mib:.3f} MiB exceeds {MAX_PLUGIN_ZIP_MIB:.2f} MiB cap!")

    # 5. Optional fresh-ORT rehydrate parity check vs BOTH PT1 and unpacked MGVZ PT2
    rehyd_ok = False
    if verify_rehydrate:
        r_out = rehydrate_v500_onnx(
            work_dir / "v500_text_fp32.skel.onnx",
            mgvz_path,
            work_dir / "v500_bind_map.bin",
            target_mode="fp32",
            out_path=work_dir / "v500_text_rehyd.onnx",
        )
        import onnxruntime as ort

        sess = ort.InferenceSession(str(r_out), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {
            "token_ids": t_ids.numpy(),
            "attn_mask": t_msk.numpy(),
            "eg_ids": eg_ids.numpy(),
            "tok_side20": ts20.numpy(),
        })
        _rm, r_tensors = unpack_mgvz12a_v21(mgvz_path, return_torch=True)
        m2 = MeguvizOmniV500Model(cfg).eval()
        m2.reparameterize_inplace()
        lora_k = next((k for k in r_tensors if k.startswith("b1_text.") and k.endswith(".lora_a")), None)
        if lora_k is not None:
            r_in = int(r_tensors[lora_k].shape[0])
            m2.attach_omni_lora(rank=r_in, alpha=float(cfg.lora_alpha), freeze_base=True)
        m2.load_state_dict(r_tensors, strict=False)
        m2.eval()
        with torch.no_grad():
            pt2_out = _TextExportWrap(m2)(t_ids, t_msk, eg_ids, ts20)
        p1_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt2_out, ort_out))
        if p1_diff >= 1e-4:
            raise ValueError(f"Rehydrated ORT PT2 mismatch: {p1_diff:.3e}")
        # Also verify omni_temp (split-depth L6..L11 + unfolded Block-3 Omni-LoRA)
        o_out_path = rehydrate_v500_onnx(
            work_dir / "v500_omni_temp_fp32.skel.onnx",
            mgvz_path,
            work_dir / "v500_bind_map.bin",
            target_mode="fp32",
            out_path=work_dir / "v500_omni_temp_rehyd.onnx",
        )
        o_inp = (
            torch.randn(1, Na, cfg.dim), torch.ones(1, Na), torch.arange(Na, dtype=torch.float32).unsqueeze(0) * 16.0,
            torch.randn(1, Nv, cfg.dim), torch.ones(1, Nv), torch.zeros(1, Nv),
            torch.randn(1, Np, cfg.dim), torch.ones(1, Np),
            torch.zeros(1, 2), torch.zeros(1, 2),
        )
        o_names = ("aud_tok", "aud_mask", "aud_pos", "vis_tok", "vis_mask", "vis_pos", "page_h6", "page_mask", "cbm_vis2", "cbm_aud2")
        sess_o = ort.InferenceSession(str(o_out_path), providers=["CPUExecutionProvider"])
        ort_o = sess_o.run(None, {k: v.numpy() for k, v in zip(o_names, o_inp)})
        with torch.no_grad():
            pt2_o = _OmniTempExportWrap(m2)(*o_inp)
        omni_p1_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt2_o, ort_o))
        if omni_p1_diff >= 1e-4:
            raise ValueError(f"Rehydrated omni_temp ORT PT2 mismatch: {omni_p1_diff:.3e}")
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
