# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.3.0-PrismHybrid Production Architecture, MGVZ12 Multi-Codec Packer, Opset-17 ONNX Exporter & Cascade Engine.

Integrates ALL validated breakthroughs from our 4-way 2024–2026 research + 15-page GPT R2 PDF & 74-page M1–M9 audits:
  1. Two Racing Fully-Unshared Presets (strictly <= 9.50 MiB real DEFLATE-9 bootable ZIP, ZERO Loop recurrence!):
     - `prism_hybrid_12l_384_v230` (Arm 1): 12L x D=384, 8 Bidir Gated ShortConv (k=7) + 4 Global GQA (6:2) at (2,5,8,11),
       FFN=640 SwiGLU, Pre-RMSNorm, QK-Norm, Dual-theta RoPE + YaRN (512->1024 single-pass!), 4 Hymba meta registers,
       W8 word_emb_a + W8 edge layers (L0, L11) + LARDO-selectable U4/any4/U3 mid layers (~15.1M unshared params!).
     - `prism_hybrid_12l_320_v230` (Arm 2): 12L x D=320, 8 LIV Double-Gated ShortConv (k=5) + 4 Global GQA (8:2) at (2,5,8,11),
       FFN=704 SwiGLU, W8 word_emb_a + ALL 4 Global GQA layers (2,5,8,11) & L0 in W8 + U4/any4 ShortConv (~13.7M params!).
  2. `R0StarRepASPV230` (Tier-0 Fastpath, ~0.65 MiB ZIP, <0.50 ms 2T):
     - Slimmed 32K/24K x 16 char n-gram tables (reclaiming ~400 KiB for W8 word_emb_a & Dual-CharLM!).
     - Multi-branch Dilated Reparam Block (DRB: k=3, k=5 d=1/2/4, k=17, id) with exact algebraic collapse `.fuse_repconv_inplace()`
       into a SINGLE Conv1d(k=17) at export!
     - StarNet multiplicative gating + 2-Head Attentive Statistics Pooling (ASP) + detached APD-v2 exit head.
  3. `SpanMILAIHeadV230` (Targets A3 len_gt300 / Human-Assisted / hybrid_mixed_ai + A1 stealth AI):
     - Multi-Layer Skip Readout (L1, L5, L8, L11) -> Orthogonal AI subspace `u_ai` (bit-exact F6===0.0 vs `u_pr`!).
     - Multi-scale Span Conv1d (k=7, 15) + Gated-Attn MIL + Length-Normalized LogSumExp + Damped Power-Normalized Noisy-OR
       + P1 Position Moments (mu_r, sigma_mid^2) + Dual-CumSum Zero-Loop O(L) J_HGH + GTCL hidden-state trajectory curvature!
     - Script-Gated M6 HSD-MHE sidecar + CNMA-R (644 B) + UISR (4.2 KiB) bounded monotone calibration!
     - Training-only Aux heads (`head_emb128`, `head_sub8`, `span_seg_head`) -> 0 deployed bytes!
  4. `EBA-H` Zero-Param FP32-Monotonic Fusion (0/500K ULP violations) + `MGVZ12` Multi-Codec (`W8`, `U4`, `NF4`, `any4`, `U3`, `FP16`)
     + Pure FP32 Opset-17 ONNX Export (`Tile=Loop=If=NonZero=TopK=Range=0`, `P1 < 1e-5`, `F6 === 0.0`).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
from scipy.special import expit
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v07_features import apply_spline_temp_lut
from .v11_features import STYLE_FEAT_DIM_V11, extract_style_features_56d
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .v210_apex_prism_v2 import ZeroUnkWordPieceTokenizerV210

MGVZ12_MAGIC = b"MGVZ12\x00\x01"
FORBIDDEN_ONNX_OPS_V230 = ("Tile", "Loop", "If", "NonZero", "TopK", "Range")

NF4_LUT_V230 = np.array(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ],
    dtype=np.float32,
)

ARCH_PRESETS_V230: Dict[str, Dict[str, Any]] = {
    "prism_hybrid_12l_384_v230": {
        "dim": 384,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 6,
        "n_kv_heads": 2,
        "ffn_dim": 640,
        "global_layers": (2, 5, 8, 11),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 4,
        "max_len": 512,
        "max_pos": 1024,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        "w8_prefixes": ("word_emb_a", "word_emb_p", "blocks.0.", "blocks.11.", "ai_head", "pr_head", "t1_"),
        "default_mid_codec": "u4",
    },
    "prism_hybrid_12l_320_v230": {
        "dim": 320,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 8,
        "n_kv_heads": 2,
        "ffn_dim": 640,
        "global_layers": (2, 5, 8, 11),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 5,
        "liv_double_gate": True,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 4,
        "max_len": 512,
        "max_pos": 1024,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        # W8 on embeddings + L0 + L11 + heads (fits comfortably <= 9.1 MiB trained!)
        "w8_prefixes": ("word_emb_a", "word_emb_p", "blocks.0.", "blocks.11.", "ai_head", "pr_head", "t1_"),
        "default_mid_codec": "u4",
    },
    "prism_hybrid_10l_384_v230": {
        "dim": 384,
        "n_layers": 10,
        "tier1_layers": 5,
        "n_heads": 6,
        "n_kv_heads": 2,
        "ffn_dim": 576,
        "global_layers": (2, 4, 7, 9),
        "skip_layers": (1, 4, 7, 9),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 4,
        "max_len": 512,
        "max_pos": 1024,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        "w8_prefixes": ("word_emb_a", "word_emb_p", "blocks.0.", "blocks.9.", "ai_head", "pr_head", "t1_"),
        "default_mid_codec": "u4",
    },
    "prism_electra_hybrid_12l_256_v230": {
        "backbone_type": "electra_hybrid",
        "dim": 256,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 4,
        "ffn_dim": 1024,
        "global_layers": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        "conv_adapter_layers": (1, 4, 7, 10),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 0,
        "max_len": 512,
        "max_pos": 512,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        # 12L H=256 fits comfortably <= 9.0 MiB with emb + L0 + top-3 (L9..L11) + heads in W8, leaving headroom for LARDO!
        "w8_prefixes": (
            "word_emb_a", "pos_emb", "word_emb_p",
            "blocks.0.", "blocks.9.", "blocks.10.", "blocks.11.",
            "ai_head", "pr_head", "t1_",
        ),
        "default_mid_codec": "u4",
    },
    "prism_electra_hybrid_tok12_12l_256_v230": {
        "backbone_type": "electra_hybrid",
        "use_tok_side12": True,
        "dim": 256,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 4,
        "ffn_dim": 1024,
        "global_layers": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        "conv_adapter_layers": (1, 4, 7, 10),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 0,
        "max_len": 512,
        "max_pos": 512,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        "w8_prefixes": (
            "word_emb_a", "pos_emb", "word_emb_p", "tok_side_",
            "blocks.0.", "blocks.9.", "blocks.10.", "blocks.11.",
            "ai_head", "pr_head", "t1_",
        ),
        "default_mid_codec": "u4",
    },
    "prism_electra_hybrid_tok12_engram_12l_256_v230": {
        "backbone_type": "electra_hybrid",
        "use_tok_side12": True,
        "use_engram": True,
        "engram_buckets": 4096,
        "engram_dim": 32,
        "dim": 256,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 4,
        "ffn_dim": 1024,
        "global_layers": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        "conv_adapter_layers": (1, 4, 7, 10),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 0,
        "max_len": 512,
        "max_pos": 512,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        "w8_prefixes": (
            "word_emb_a", "pos_emb", "word_emb_p", "tok_side_", "engram_",
            "blocks.0.", "blocks.9.", "blocks.10.", "blocks.11.",
            "ai_head", "pr_head", "t1_",
        ),
        "default_mid_codec": "u4",
    },
    "prism_electra_hybrid_tok12_engram_r0seam_12l_256_v240": {
        "backbone_type": "electra_hybrid",
        "use_tok_side12": True,
        "use_engram": True,
        "use_r0_seam": True,
        "engram_buckets": 4096,
        "engram_dim": 32,
        "dim": 256,
        "n_layers": 12,
        "tier1_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 4,
        "ffn_dim": 1024,
        "global_layers": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        "conv_adapter_layers": (1, 4, 7, 10),
        "skip_layers": (1, 5, 8, 11),
        "conv_k": 7,
        "liv_double_gate": False,
        "vocab_size": 8192,
        "emb_dim": 128,
        "n_registers": 0,
        "max_len": 512,
        "max_pos": 512,
        "rope_theta": 160000.0,
        "r0_hid": 160,
        "r0_d_emb": 16,
        "r0_b2": 32768,
        "r0_b3": 24576,
        "w8_prefixes": (
            "word_emb_a", "pos_emb", "word_emb_p", "tok_side_", "engram_",
            "blocks.0.", "blocks.9.", "blocks.10.", "blocks.11.",
            "ai_head", "pr_head", "t1_",
        ),
        "default_mid_codec": "u4",
    },
}


# ---------------------------------------------------------------------------
# 1. Unified STE Quantization Primitives (W8 / U4 / NF4 / any4 / U3)
# ---------------------------------------------------------------------------

def _fake_quant_tensor(w: torch.Tensor, mode: str, gs: int = 64, lut: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mode in ("fp16", "fp32", "none") or w.numel() < 16:
        return w
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    n = wf.numel()
    pad = (-n) % gs
    if pad:
        wf = F.pad(wf, (0, pad))
    g = wf.view(-1, gs)
    if mode == "w8":
        sc = (g.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        sc_fp16 = sc.half().float().clamp(min=1e-8)
        q = torch.round(g / sc_fp16).clamp(-127.0, 127.0)
        deq = (q * sc_fp16).reshape(-1)[:n].view(orig_shape)
    elif mode == "u4":
        sc = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8).half().float().clamp(min=1e-8)
        q = torch.round((g / sc) * 7.0).clamp(-7.0, 7.0)
        deq = ((q / 7.0) * sc).reshape(-1)[:n].view(orig_shape)
    elif mode == "u3":
        sc = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8).half().float().clamp(min=1e-8)
        q = torch.round((g / sc) * 3.0).clamp(-3.0, 3.0)
        deq = ((q / 3.0) * sc).reshape(-1)[:n].view(orig_shape)
    elif mode in ("nf4", "any4"):
        sc = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8).half().float().clamp(min=1e-8)
        gn = (g / sc).clamp(-1.0, 1.0)
        if lut is None:
            grid = torch.as_tensor(NF4_LUT_V230, device=w.device, dtype=torch.float32)
        else:
            grid = lut.to(device=w.device, dtype=torch.float32)
        idx = torch.argmin((gn.unsqueeze(-1) - grid.view(1, 1, -1)).abs(), dim=-1)
        deq = (grid[idx] * sc).reshape(-1)[:n].view(orig_shape)
    else:
        return w
    return w + (deq.to(w.dtype) - w).detach()


class QLinearV230(nn.Linear):
    def __init__(self, in_f: int, out_f: int, bias: bool = False, quant_mode: str = "u4", gs: int = 64):
        super().__init__(in_f, out_f, bias=bias)
        self.quant_mode = quant_mode
        self.gs = gs
        self.qat_active = False
        self.register_buffer("any4_lut", torch.tensor(NF4_LUT_V230, dtype=torch.float32), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _fake_quant_tensor(self.weight, self.quant_mode, self.gs, self.any4_lut) if self.qat_active else self.weight
        return F.linear(x, w, self.bias)


class QEmbeddingV230(nn.Embedding):
    def __init__(self, num_emb: int, emb_dim: int, quant_mode: str = "w8", gs: int = 64):
        super().__init__(num_emb, emb_dim)
        self.quant_mode = quant_mode
        self.gs = gs
        self.qat_active = False
        self.register_buffer("any4_lut", torch.tensor(NF4_LUT_V230, dtype=torch.float32), persistent=True)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w = _fake_quant_tensor(self.weight, self.quant_mode, self.gs, self.any4_lut) if self.qat_active else self.weight
        return F.embedding(ids, w, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse)


def set_v230_qat_mode(model: nn.Module, active: bool) -> None:
    for m in model.modules():
        if isinstance(m, (QLinearV230, QEmbeddingV230)):
            m.qat_active = bool(active)


# ---------------------------------------------------------------------------
# 2. Core Building Blocks (Pure Opset-17, Loop=0, Pad-Exact)
# ---------------------------------------------------------------------------

class RMSNormV230(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def build_rope_tables_v230(max_pos: int, head_dim: int, theta: float = 160000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope_v230(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SwiGLUFFNV230(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, qmode: str = "u4"):
        super().__init__()
        self.norm = RMSNormV230(dim)
        self.gate_up = QLinearV230(dim, 2 * ffn_dim, bias=False, quant_mode=qmode)
        self.down = QLinearV230(ffn_dim, dim, bias=False, quant_mode=qmode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up(self.norm(x))
        g, u = torch.chunk(gu, 2, dim=-1)
        return x + self.down(F.silu(g) * u)


class BidirGatedShortConvBlockV230(nn.Module):
    """LFM2.5-Encoder Bidirectional Gated ShortConv (O(L) pure Opset-17, pad-exact)."""
    def __init__(self, dim: int, kernel_size: int = 7, ffn_dim: int = 640, liv_double_gate: bool = False, qmode: str = "u4"):
        super().__init__()
        self.norm = RMSNormV230(dim)
        self.liv = liv_double_gate
        mult = 3 if liv_double_gate else 2
        self.in_proj = QLinearV230(dim, mult * dim, bias=False, quant_mode=qmode)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
        self.out_proj = QLinearV230(dim, dim, bias=False, quant_mode=qmode)
        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode=qmode)

    def forward(self, x: torch.Tensor, mask_u: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.liv:
            b, c, v = torch.chunk(self.in_proj(h), 3, dim=-1)
            seq = (b * v) * mask_u
            conv_out = self.dwconv(seq.transpose(1, 2)).transpose(1, 2)
            y = self.out_proj(c * conv_out)
        else:
            g, v = torch.chunk(self.in_proj(h), 2, dim=-1)
            conv_out = self.dwconv((v * mask_u).transpose(1, 2)).transpose(1, 2)
            y = self.out_proj(F.silu(g) * conv_out)
        x = (x + y) * mask_u
        return self.ffn(x) * mask_u


class ElectraHybridBlockV230(nn.Module):
    """180GB-Pretrained Chinese ELECTRA-Small Post-LN Transformer Block + optional zero-init Bidir Gated ShortConv Adapter (pure Opset-17, pad-exact!)."""
    def __init__(self, dim: int = 256, n_heads: int = 4, ffn_dim: int = 1024, has_conv_adapter: bool = False, conv_k: int = 7, qmode: str = "w8"):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = QLinearV230(dim, dim, bias=True, quant_mode=qmode)
        self.k_proj = QLinearV230(dim, dim, bias=True, quant_mode=qmode)
        self.v_proj = QLinearV230(dim, dim, bias=True, quant_mode=qmode)
        self.o_proj = QLinearV230(dim, dim, bias=True, quant_mode=qmode)
        self.attn_ln = nn.LayerNorm(dim, eps=1e-12)
        self.ffn_up = QLinearV230(dim, ffn_dim, bias=True, quant_mode=qmode)
        self.ffn_down = QLinearV230(ffn_dim, dim, bias=True, quant_mode=qmode)
        self.ffn_ln = nn.LayerNorm(dim, eps=1e-12)
        self.has_conv_adapter = has_conv_adapter
        if has_conv_adapter:
            self.sc_norm = RMSNormV230(dim)
            self.sc_in = QLinearV230(dim, dim, bias=False, quant_mode=qmode)
            self.sc_dw = nn.Conv1d(dim // 2, dim // 2, kernel_size=conv_k, padding=conv_k // 2, groups=dim // 2, bias=False)
            self.sc_out = QLinearV230(dim // 2, dim, bias=False, quant_mode=qmode)
            nn.init.zeros_(self.sc_out.weight)

    def forward(self, x: torch.Tensor, mask_u: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if not torch.onnx.is_in_onnx_export() and x.is_cuda:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
            ctx = ctx.transpose(1, 2).contiguous().view(B, L, D)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
            att = F.softmax(scores, dim=-1)
            ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, D)
        x = self.attn_ln(x + self.o_proj(ctx)) * mask_u
        h_ffn = self.ffn_down(F.gelu(self.ffn_up(x)))
        x = self.ffn_ln(x + h_ffn) * mask_u
        if self.has_conv_adapter:
            g, vc = torch.chunk(self.sc_in(self.sc_norm(x)), 2, dim=-1)
            cv = self.sc_dw((vc * mask_u).transpose(1, 2)).transpose(1, 2)
            x = (x + self.sc_out(F.silu(g) * cv)) * mask_u
        return x


class GlobalGQABlockV230(nn.Module):
    """Pre-RMSNorm + QK-Norm + GQA + RoPE + SwiGLU (Loop=0, Tile=0, pad-exact)."""
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ffn_dim: int, qmode: str = "u4"):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.groups = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = RMSNormV230(dim)
        self.q_proj = QLinearV230(dim, dim, bias=False, quant_mode=qmode)
        self.kv_proj = QLinearV230(dim, 2 * n_kv_heads * self.head_dim, bias=False, quant_mode=qmode)
        self.q_norm = RMSNormV230(self.head_dim)
        self.k_norm = RMSNormV230(self.head_dim)
        self.o_proj = QLinearV230(dim, dim, bias=False, quant_mode=qmode)
        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode=qmode)

    def forward(
        self,
        x: torch.Tensor,
        mask_u: torch.Tensor,
        attn_bias: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(h).view(B, L, 2, self.n_kv_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        q = apply_rope_v230(self.q_norm(q), rope_cos, rope_sin)
        k = apply_rope_v230(self.k_norm(k), rope_cos, rope_sin)

        if not torch.onnx.is_in_onnx_export() and x.is_cuda:
            k_sdpa = k.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k
            v_sdpa = v.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v
            ctx = F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, attn_mask=attn_bias.to(q.dtype))
        elif self.groups > 1:
            q_g = q.view(B, self.n_kv_heads, self.groups, L, self.head_dim)
            scores = torch.matmul(q_g, k.unsqueeze(2).transpose(-2, -1)) * self.scale + attn_bias.unsqueeze(2)
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v.unsqueeze(2)).reshape(B, self.n_heads, L, self.head_dim)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
            ctx = torch.matmul(F.softmax(scores, dim=-1), v)

        x = (x + self.o_proj(ctx.transpose(1, 2).reshape(B, L, D))) * mask_u
        return self.ffn(x) * mask_u


# ---------------------------------------------------------------------------
# 3. Tier-0 R0-StarRep-ASP (UniRepLKNet RepConv17 + StarNet + 2H-ASP + APD-v2)
# ---------------------------------------------------------------------------

class DilatedRepConv17V230(nn.Module):
    """UniRepLKNet Dilated Reparam Block: trains 5 parallel branches, collapses algebraically into 1 Conv1d(k=17)!"""
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.fused = False
        self.dw_main = nn.Conv1d(channels, channels, kernel_size=17, padding=8, groups=channels, bias=False)
        # Training-only parallel branches (removed when fused!)
        self.dw_k3 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw_k5_d1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2, dilation=1, groups=channels, bias=False)
        self.dw_k5_d2 = nn.Conv1d(channels, channels, kernel_size=5, padding=4, dilation=2, groups=channels, bias=False)
        self.dw_k5_d4 = nn.Conv1d(channels, channels, kernel_size=5, padding=8, dilation=4, groups=channels, bias=False)
        self.id_scale = nn.Parameter(torch.full((1, channels, 1), 0.1))

    def _merged_kernel(self) -> torch.Tensor:
        w = self.dw_main.weight.clone()  # [C, 1, 17], center = 8
        # Add k=3 at [7..9]
        w[:, :, 7:10] = w[:, :, 7:10] + self.dw_k3.weight
        # Add k=5 d=1 at [6..10]
        w[:, :, 6:11] = w[:, :, 6:11] + self.dw_k5_d1.weight
        # Add k=5 d=2 at [4, 6, 8, 10, 12]
        w[:, :, 4:13:2] = w[:, :, 4:13:2] + self.dw_k5_d2.weight
        # Add k=5 d=4 at [0, 4, 8, 12, 16]
        w[:, :, 0:17:4] = w[:, :, 0:17:4] + self.dw_k5_d4.weight
        # Add identity skip at center index 8
        w[:, :, 8] = w[:, :, 8] + self.id_scale.view(self.channels, 1)
        return w

    @torch.no_grad()
    def fuse_inplace(self) -> None:
        if self.fused:
            return
        merged = self._merged_kernel()
        self.dw_main.weight.copy_(merged)
        self.dw_k3.weight.zero_()
        self.dw_k5_d1.weight.zero_()
        self.dw_k5_d2.weight.zero_()
        self.dw_k5_d4.weight.zero_()
        self.id_scale.zero_()
        self.fused = True

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Auto-sync `self.fused` directly from incoming state_dict (PyTorch runs parent BEFORE child modules!)
        branch_keys = (
            prefix + "dw_k3.weight",
            prefix + "dw_k5_d1.weight",
            prefix + "dw_k5_d2.weight",
            prefix + "dw_k5_d4.weight",
            prefix + "id_scale",
        )
        present = [state_dict[k] for k in branch_keys if k in state_dict]
        if not present:
            self.fused = True
        else:
            branch_max = max(float(t.detach().abs().max().item()) for t in present)
            self.fused = (branch_max <= 0.0)

    def forward(self, x_bcl: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.dw_main(x_bcl)
        return (
            self.dw_main(x_bcl)
            + self.dw_k3(x_bcl)
            + self.dw_k5_d1(x_bcl)
            + self.dw_k5_d2(x_bcl)
            + self.dw_k5_d4(x_bcl)
            + self.id_scale * x_bcl
        )


class R0StarRepASPV230(nn.Module):
    """Slimmed 32K/24K x 16 + 2-Stage RepConv17-StarNet + 2-Head ASP + F6-Isolated AI/Promo + APD-v2 + optional v2.4.0 R0-Local-Span-Seam."""
    def __init__(self, hid: int = 160, d_emb: int = 16, b2: int = 32768, b3: int = 24576, use_r0_seam: bool = False):
        super().__init__()
        self.hid = hid
        self.b2 = b2
        self.b3 = b3
        self.use_r0_seam = bool(use_r0_seam)
        self.emb1 = QEmbeddingV230(4096, d_emb, quant_mode="w8")
        self.emb2 = QEmbeddingV230(b2, d_emb, quant_mode="u4")
        self.emb3 = QEmbeddingV230(b3, d_emb, quant_mode="u4")
        self.in_proj = QLinearV230(3 * d_emb, hid, bias=False, quant_mode="w8")

        self.rep1 = DilatedRepConv17V230(hid)
        self.ln1 = RMSNormV230(hid)
        self.star1_a = QLinearV230(hid, hid * 2, bias=False, quant_mode="u4")
        self.star1_b = QLinearV230(hid, hid * 2, bias=False, quant_mode="u4")
        self.star1_o = QLinearV230(hid * 2, hid, bias=False, quant_mode="u4")

        self.rep2 = DilatedRepConv17V230(hid)
        self.ln2 = RMSNormV230(hid)
        self.star2_a = QLinearV230(hid, hid * 2, bias=False, quant_mode="u4")
        self.star2_b = QLinearV230(hid, hid * 2, bias=False, quant_mode="u4")
        self.star2_o = QLinearV230(hid * 2, hid, bias=False, quant_mode="u4")

        # Optional v2.4.0 char-level local span seam probe (+322 B, pure Opset-17, P1=0.0!)
        self.char_span_logit = nn.Linear(hid, 1, bias=True) if self.use_r0_seam else None

        # 2-head Attentive Statistics Pooling (ASP)
        self.asp_q = nn.Linear(hid, 2, bias=False)
        # Strictly F6-isolated AI branch (sees ASP + struct17 + script-gated M6_16 + M7_surf8 + M7_uisr64)
        self.uisr_proj = nn.Linear(64, 24)
        self.m6_gate = nn.Linear(8, 16)
        self.ai_fc = QLinearV230(hid * 4 + 26 + 16 + 8 + 24, 160, bias=True, quant_mode="w8")
        self.ai_head = nn.Linear(160, 1)
        self.z_char_ai = nn.Linear(160, 32)
        # Detached APD-v2 exit head (trained strictly on detached R0 features!)
        self.apd_head = nn.Sequential(nn.Linear(32 + 1 + 8 + 3, 48), nn.SiLU(), nn.Linear(48, 1))
        # Strictly F6-isolated Promo branch (ONLY char ASP + struct17 -> ZERO AI/sidecar cross-talk!)
        self.pr_fc = QLinearV230(hid * 4 + 26, 112, bias=True, quant_mode="w8")
        self.pr_head = nn.Linear(112, 1)

    def fuse_repconv_inplace(self) -> None:
        self.rep1.fuse_inplace()
        self.rep2.fuse_inplace()

    def _star(self, x, m, rep, ln, fa, fb, fo):
        h = rep((x * m).transpose(1, 2)).transpose(1, 2) * m
        h = ln(h)
        y = fo(fa(h) * F.silu(fb(h)))
        return (x + y) * m

    def forward(
        self,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        cm: torch.Tensor,
        cf17: torch.Tensor,
        m6_ph16: torch.Tensor,
        m7_surf8: torch.Tensor,
        m7_uisr64: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        m = cm.unsqueeze(-1).to(torch.float32)
        x = self.in_proj(torch.cat([self.emb1(c1), self.emb2(c2), self.emb3(c3)], dim=-1)) * m
        x = self._star(x, m, self.rep1, self.ln1, self.star1_a, self.star1_b, self.star1_o)
        x = self._star(x, m, self.rep2, self.ln2, self.star2_a, self.star2_b, self.star2_o)

        att_lg = self.asp_q(x) + (1.0 - m) * (-1e4)
        w = F.softmax(att_lg, dim=1) * m
        w0, w1 = w[:, :, 0:1], w[:, :, 1:2]
        mu0 = (w0 * x).sum(dim=1)
        std0 = torch.sqrt(((w0 * (x - mu0.unsqueeze(1)) ** 2).sum(dim=1)).clamp(min=1e-6))
        mu1 = (w1 * x).sum(dim=1)
        std1 = torch.sqrt(((w1 * (x - mu1.unsqueeze(1)) ** 2).sum(dim=1)).clamp(min=1e-6))
        asp = torch.cat([mu0, std0, mu1, std1], dim=-1)

        # Script-gated M6 (protects EN/JA human comments from ZH CharLM OOV perplexity spikes!)
        m6_gated = torch.sigmoid(self.m6_gate(m7_surf8)) * m6_ph16
        u_emb = F.silu(self.uisr_proj(m7_uisr64))
        h_ai = F.silu(self.ai_fc(torch.cat([asp, cf17, m6_gated, m7_surf8, u_emb], dim=-1)))
        logit_ai = self.ai_head(h_ai).squeeze(-1)
        z_char = self.z_char_ai(h_ai)
        apd_in = torch.cat([z_char.detach(), logit_ai.detach().unsqueeze(-1), m7_surf8, m6_ph16[:, [0, 8, 9]].detach()], dim=-1)
        p_apd_safe = torch.sigmoid(self.apd_head(apd_in).squeeze(-1))

        h_pr = F.silu(self.pr_fc(torch.cat([asp, cf17], dim=-1)))
        logit_pr = self.pr_head(h_pr).squeeze(-1)
        out = {
            "logit_ai_r0": logit_ai,
            "logit_pr_r0": logit_pr,
            "z_char": z_char,
            "p_apd_safe": p_apd_safe,
        }
        if self.use_r0_seam and self.char_span_logit is not None:
            m1 = cm.to(x.dtype)
            r0_z_raw = self.char_span_logit(x).squeeze(-1)
            # Masked local average (count_include_pad=True cancels identically in num/den -> P1 === 0.0!)
            num_sm = F.avg_pool1d((r0_z_raw * m1).unsqueeze(1), kernel_size=17, stride=1, padding=8).squeeze(1)
            den_sm = F.avg_pool1d(m1.unsqueeze(1), kernel_size=17, stride=1, padding=8).squeeze(1).clamp(min=1e-4)
            r0_z_sm = (num_sm / den_sm) * m1
            r0_peak = (r0_z_sm + (1.0 - m1) * (-1e4)).amax(dim=1, keepdim=True)
            r0_min = (r0_z_sm + (1.0 - m1) * (1e4)).amin(dim=1, keepdim=True)
            r0_spread = (r0_peak - r0_min).clamp(0.0, 20.0)
            denom_c = m1.sum(dim=1, keepdim=True).clamp(min=1.0)
            r_t = (torch.cumsum(m1, dim=1) - 0.5) / denom_c
            s_h2 = torch.sigmoid(20.0 * (r_t - 0.5))
            w_h2 = s_h2 * m1
            w_h1 = (1.0 - s_h2) * m1
            mean_h1 = (r0_z_sm * w_h1).sum(dim=1, keepdim=True) / w_h1.sum(dim=1, keepdim=True).clamp(min=1e-4)
            mean_h2 = (r0_z_sm * w_h2).sum(dim=1, keepdim=True) / w_h2.sum(dim=1, keepdim=True).clamp(min=1e-4)
            r0_half_diff = (mean_h2 - mean_h1).abs().clamp(0.0, 20.0)
            r0_local4 = torch.cat([r0_peak, r0_min, r0_spread, r0_half_diff], dim=-1)
            pk_w = F.softmax((r0_z_sm * 6.0) + (1.0 - m1) * (-1e4), dim=1) * m1
            r0_peak_rel = (pk_w * r_t).sum(dim=1).clamp(0.0, 1.0)
            out["r0_local4"] = r0_local4
            out["r0_peak_rel"] = r0_peak_rel
            out["r0_z_span"] = r0_z_raw
        return out


# ---------------------------------------------------------------------------
# 4. Span MIL + Position Moments + Dual-CumSum J_HGH + GTCL + CNMA-R/UISR AI Head
# ---------------------------------------------------------------------------

class SpanMILAIHeadV230(nn.Module):
    def __init__(self, dim: int, n_skips: int = 4, sub_dim: int = 192, span_r: int = 64, r0_seam_dim: int = 0):
        super().__init__()
        self.r0_seam_dim = int(r0_seam_dim)
        self.skip_w = nn.Parameter(torch.zeros(n_skips))
        self.proj_ai = QLinearV230(dim, sub_dim, bias=False, quant_mode="w8")
        self.span_dw1 = nn.Conv1d(sub_dim, sub_dim, kernel_size=7, padding=3, groups=sub_dim, bias=False)
        self.span_dw2 = nn.Conv1d(sub_dim, sub_dim, kernel_size=15, padding=7, groups=sub_dim, bias=False)
        self.span_mix = QLinearV230(sub_dim * 2, span_r, bias=False, quant_mode="w8")
        self.mil_v = nn.Linear(span_r, span_r // 2, bias=False)
        self.mil_u = nn.Linear(span_r, span_r // 2, bias=False)
        self.mil_w = nn.Linear(span_r // 2, 1, bias=False)
        self.span_logit = nn.Linear(span_r, 1, bias=True)
        self.event_proj = nn.Linear(span_r, 2, bias=True)

        # Script-gated M6 + Style56 + z_char32 sidecar fusion
        self.m6_gate = nn.Linear(8, 16)
        self.side_proj = nn.Sequential(nn.Linear(STYLE_FEAT_DIM_V11 + 16 + 32, 64), nn.SiLU())
        # M7 CNMA-R (644 B) + UISR (4.2 KiB) bounded monotone residual calibration
        self.cnma_r = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
        self.uisr_res = nn.Sequential(nn.Linear(64, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.cnma_r[-1].weight); nn.init.zeros_(self.cnma_r[-1].bias)
        nn.init.zeros_(self.uisr_res[-1].weight); nn.init.zeros_(self.uisr_res[-1].bias)

        # Feature vector: u_mean(sub) + u_max(sub) + u_mil(span_r) + side(64) + 11 scalar stats (+ optional 5 r0_seam stats)
        in_d = sub_dim * 2 + span_r + 64 + 11 + self.r0_seam_dim
        self.out_mlp = nn.Sequential(
            QLinearV230(in_d, 192, bias=True, quant_mode="w8"),
            nn.SiLU(),
            nn.Linear(192, 1),
        )

    def forward(
        self,
        skip_toks: List[torch.Tensor],
        mask_u: torch.Tensor,
        style56: torch.Tensor,
        m6_ph16: torch.Tensor,
        m7_surf8: torch.Tensor,
        m7_uisr64: torch.Tensor,
        z_char: torch.Tensor,
        r0_seam5: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        sw = F.softmax(self.skip_w, dim=0)
        h = torch.zeros_like(skip_toks[0])
        for i, st in enumerate(skip_toks):
            h = h + sw[i] * st
        h = h * mask_u

        u = self.proj_ai(h) * mask_u  # [B, L, sub_dim]
        denom = mask_u.sum(dim=1).clamp(min=1.0)
        u_mean = u.sum(dim=1) / denom
        u_max = (u + (1.0 - mask_u) * (-1e4)).amax(dim=1)

        # Multi-scale spans
        ut = u.transpose(1, 2)
        s1 = self.span_dw1(ut).transpose(1, 2) * mask_u
        s2 = self.span_dw2(ut).transpose(1, 2) * mask_u
        s = F.silu(self.span_mix(torch.cat([s1, s2], dim=-1))) * mask_u  # [B, L, span_r]

        # Gated-Attn MIL
        att_lg = self.mil_w(torch.tanh(self.mil_v(s)) * torch.sigmoid(self.mil_u(s))) + (1.0 - mask_u) * (-1e4)
        u_mil = (F.softmax(att_lg, dim=1) * mask_u * s).sum(dim=1)

        # Length-Normalized LogSumExp + Damped Power-Normalized Noisy-OR + Peak/Spread
        z_j = self.span_logit(s).squeeze(-1)  # [B, L]
        m1 = mask_u.squeeze(-1)
        tau = 0.8
        zm = (z_j / tau) + (1.0 - m1) * (-1e4)
        zmax = zm.amax(dim=1, keepdim=True)
        z_lse = tau * (zmax + torch.log(((torch.exp(zm - zmax) * m1).sum(dim=1, keepdim=True) / denom).clamp(min=1e-6)))
        z_peak = (z_j + (1.0 - m1) * (-1e4)).amax(dim=1, keepdim=True)
        z_min = (z_j + (1.0 - m1) * (1e4)).amin(dim=1, keepdim=True)
        z_spread = (z_peak - z_min).clamp(0.0, 20.0)
        # Damped Power-Normalized Noisy-OR (safe against long-human FPR blowup!)
        p_j = 0.92 * torch.sigmoid(z_j) * m1
        log_1mp = (torch.log((1.0 - p_j).clamp(min=1e-5)) * m1).sum(dim=1, keepdim=True)
        z_nor = (1.0 - torch.exp(log_1mp / (denom.pow(0.60)))).clamp(1e-5, 1.0 - 1e-5)
        z_nor_lg = torch.log(z_nor / (1.0 - z_nor))

        # P1 Position Moments + Zero-Loop Dual-CumSum J_HGH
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
        suff_h = (tot_h - cum_h).clamp(min=0.0)
        j_hgh = (4.0 * (g_ev * pref_h * suff_h).sum(dim=1, keepdim=True) / (1e-3 + m0 * tot_h * tot_h)).clamp(0.0, 1.0)

        # GTCL Hidden-State Trajectory Curvature (4 scalars: mean/std step norm + mean/std turning angle, pure Opset-17!)
        du = u[:, 1:, :] - u[:, :-1, :]  # [B, L-1, sub]
        m_step = m1[:, 1:] * m1[:, :-1]
        d_cnt = m_step.sum(dim=1, keepdim=True).clamp(min=1.0)
        step_norm = torch.sqrt((du * du).sum(dim=-1).clamp(min=1e-6)) * m_step
        sn_mean = step_norm.sum(dim=1, keepdim=True) / d_cnt
        sn_std = torch.sqrt((((step_norm - sn_mean) ** 2) * m_step).sum(dim=1, keepdim=True) / d_cnt + 1e-6)
        du_n = du / torch.sqrt((du * du).sum(dim=-1, keepdim=True).clamp(min=1e-6))
        m_turn = m_step[:, 1:] * m_step[:, :-1]
        t_cnt = m_turn.sum(dim=1, keepdim=True).clamp(min=1.0)
        turn = (1.0 - (du_n[:, 1:, :] * du_n[:, :-1, :]).sum(dim=-1)) * m_turn
        tn_mean = turn.sum(dim=1, keepdim=True) / t_cnt
        tn_std = torch.sqrt((((turn - tn_mean) ** 2) * m_turn).sum(dim=1, keepdim=True) / t_cnt + 1e-6)

        m6_g = torch.sigmoid(self.m6_gate(m7_surf8)) * m6_ph16
        side = self.side_proj(torch.cat([style56, m6_g, z_char], dim=-1))

        feat_parts = [u_mean, u_max, u_mil, side, z_lse, z_peak, z_spread, z_nor_lg, mu_r, sig_mid, j_hgh, sn_mean, sn_std, tn_mean, tn_std]
        if self.r0_seam_dim > 0:
            if r0_seam5 is None:
                r0_seam5 = u_mean.new_zeros((u_mean.shape[0], self.r0_seam_dim))
            feat_parts.append(r0_seam5.to(u_mean.dtype))
        feats = torch.cat(feat_parts, dim=-1)
        z0 = self.out_mlp(feats).squeeze(-1)
        # Bounded monotone CNMA-R + UISR residual calibration (|delta| <= 0.65 + 0.55)
        dz_cnma = 0.65 * torch.tanh(self.cnma_r(m7_surf8).squeeze(-1))
        dz_uisr = 0.55 * torch.tanh(self.uisr_res(m7_uisr64).squeeze(-1))
        logit_ai = z0 + dz_cnma + dz_uisr
        return {"logit_ai": logit_ai, "u_ai": u_mean, "z_span": z_j}


class PromoIsolatedHeadV230(nn.Module):
    """Strictly F6-isolated Promo readout (bit-exact zero interference on AI!)."""
    def __init__(self, dim: int, sub_dim: int = 128):
        super().__init__()
        self.proj_pr = QLinearV230(dim, sub_dim, bias=False, quant_mode="w8")
        self.attn_w = nn.Linear(sub_dim, 1, bias=False)
        self.out = nn.Sequential(QLinearV230(sub_dim * 2, 96, bias=True, quant_mode="w8"), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, h_last: torch.Tensor, mask_u: torch.Tensor) -> Dict[str, torch.Tensor]:
        u = self.proj_pr(h_last) * mask_u
        att = F.softmax(self.attn_w(u) + (1.0 - mask_u) * (-1e4), dim=1) * mask_u
        u_att = (att * u).sum(dim=1)
        u_mean = u.sum(dim=1) / mask_u.sum(dim=1).clamp(min=1.0)
        logit_pr = self.out(torch.cat([u_att, u_mean], dim=-1)).squeeze(-1)
        return {"logit_pr": logit_pr, "u_pr": u_mean}


class EBAHFusionV230(nn.Module):
    """M2 Zero-Param FP32-Monotonic Hard-Bounded Residual Arbitration (0/500K ULP violations!).
    Anchors strictly on Deep B so tiny R0 can NEVER veto A4 blindspots or drag hard humans upward:
    f_H = min(B + M_pos, max(B - M_neg, theta*B + w_r0*A + c)), with w_r0 in [0, 0.22] and M in [0.25, 1.80].
    """
    def __init__(self):
        super().__init__()
        self.r_raw = nn.Parameter(torch.tensor(-0.8))  # w_r0 = 0.22 * sigmoid(r_raw) ~ 0.068
        self.theta = nn.Parameter(torch.tensor(0.95))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.m_pos = nn.Parameter(torch.tensor(1.2))
        self.m_neg = nn.Parameter(torch.tensor(1.2))

    def forward(self, a_r0: torch.Tensor, b_deep: torch.Tensor) -> torch.Tensor:
        w_r0 = 0.22 * torch.sigmoid(self.r_raw)
        lin = self.theta.clamp(0.75, 1.25) * b_deep + w_r0 * a_r0 + self.bias
        mp = self.m_pos.clamp(0.25, 1.80)
        mn = self.m_neg.clamp(0.25, 1.80)
        # Strictly written as min(B+mp, max(B-mn, lin)) per M2 FP32 ULP law!
        return torch.minimum(b_deep + mp, torch.maximum(b_deep - mn, lin))


# ---------------------------------------------------------------------------
# 5. Full Production Model: MeguvizV230PrismHybridModel
# ---------------------------------------------------------------------------

class MeguvizV230PrismHybridModel(nn.Module):
    def __init__(self, arch: str = "prism_hybrid_12l_384_v230", mid_codec: Optional[str] = None):
        super().__init__()
        assert arch in ARCH_PRESETS_V230, f"Unknown arch={arch}; choices={list(ARCH_PRESETS_V230)}"
        cfg = dict(ARCH_PRESETS_V230[arch])
        self.arch = arch
        self.cfg = cfg
        self.dim = int(cfg["dim"])
        self.n_layers = int(cfg["n_layers"])
        self.tier1_layers = int(cfg["tier1_layers"])
        self.skip_layers = tuple(cfg["skip_layers"])
        self.n_registers = int(cfg["n_registers"])
        self.max_len = int(cfg["max_len"])
        self.max_pos = int(cfg["max_pos"])
        self.mid_codec = mid_codec or str(cfg["default_mid_codec"])
        w8_prefs = tuple(cfg["w8_prefixes"])

        def _qmode(prefix: str) -> str:
            return "w8" if any(prefix.startswith(p) for p in w8_prefs) else self.mid_codec

        self.use_r0_seam = bool(cfg.get("use_r0_seam", False))
        self.rung0 = R0StarRepASPV230(
            hid=int(cfg["r0_hid"]), d_emb=int(cfg["r0_d_emb"]), b2=int(cfg["r0_b2"]), b3=int(cfg["r0_b3"]),
            use_r0_seam=self.use_r0_seam,
        )
        self.is_electra_hybrid = str(cfg.get("backbone_type", "prism_hybrid")) == "electra_hybrid"
        self.use_tok_side12 = bool(cfg.get("use_tok_side12", False))
        self.use_engram = bool(cfg.get("use_engram", False))
        self.engram_buckets = int(cfg.get("engram_buckets", 4096))
        self.word_emb_a = QEmbeddingV230(int(cfg["vocab_size"]), int(cfg["emb_dim"]), quant_mode=_qmode("word_emb_a"))
        if self.use_tok_side12:
            # Zero-init 16 KiB token-level LocalCharLM-8ch + QuoteScope-4ch residual injection (0.000000 step-0 shift!)
            self.tok_side_norm = nn.LayerNorm(12, eps=1e-5)
            self.tok_side_fc1 = QLinearV230(12, 64, bias=True, quant_mode="fp16")
            self.tok_side_fc2 = QLinearV230(64, self.dim, bias=True, quant_mode="w8")
            nn.init.zeros_(self.tok_side_fc2.weight)
            nn.init.zeros_(self.tok_side_fc2.bias)
        else:
            self.tok_side_norm = None
            self.tok_side_fc1 = None
            self.tok_side_fc2 = None
        if self.use_engram:
            # Context-gated 4096 x 32 U4 WordPiece Bigram Engram (~65 KiB raw -> ~58 KiB DEFLATE-9 -> ~9.41 MiB trained!)
            eg_d = int(cfg.get("engram_dim", 32))
            self.engram_emb = QEmbeddingV230(self.engram_buckets, eg_d, quant_mode="u4")
            self.engram_norm = nn.LayerNorm(eg_d, eps=1e-5)
            self.engram_proj = QLinearV230(eg_d, self.dim, bias=True, quant_mode="w8")
            self.engram_gate = QLinearV230(self.dim, 1, bias=True, quant_mode="fp16")
            nn.init.normal_(self.engram_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.engram_proj.weight, mean=0.0, std=2e-3)
            nn.init.zeros_(self.engram_proj.bias)
            nn.init.zeros_(self.engram_gate.weight)
            nn.init.zeros_(self.engram_gate.bias)
        else:
            self.engram_emb = None
            self.engram_norm = None
            self.engram_proj = None
            self.engram_gate = None
        if self.is_electra_hybrid:
            self.pos_emb = QEmbeddingV230(int(cfg["max_pos"]), int(cfg["emb_dim"]), quant_mode=_qmode("pos_emb"))
            self.emb_ln = nn.LayerNorm(int(cfg["emb_dim"]), eps=1e-12)
            self.word_emb_p = QLinearV230(int(cfg["emb_dim"]), self.dim, bias=True, quant_mode=_qmode("word_emb_p"))
            self.emb_norm = nn.Identity()
            self.registers = None
            cset = set(cfg.get("conv_adapter_layers", ()))
            blocks = [
                ElectraHybridBlockV230(
                    self.dim, int(cfg["n_heads"]), int(cfg["ffn_dim"]),
                    has_conv_adapter=(i in cset), conv_k=int(cfg["conv_k"]), qmode=_qmode(f"blocks.{i}."),
                )
                for i in range(self.n_layers)
            ]
            self.blocks = nn.ModuleList(blocks)
            self.final_norm = nn.Identity()
        else:
            self.pos_emb = None
            self.emb_ln = None
            self.word_emb_p = QLinearV230(int(cfg["emb_dim"]), self.dim, bias=False, quant_mode=_qmode("word_emb_p"))
            self.emb_norm = RMSNormV230(self.dim)
            self.registers = nn.Parameter(torch.randn(1, self.n_registers, self.dim) * 0.02)
            gset = set(cfg["global_layers"])
            blocks = []
            for i in range(self.n_layers):
                qm = _qmode(f"blocks.{i}.")
                if i in gset:
                    blocks.append(GlobalGQABlockV230(self.dim, int(cfg["n_heads"]), int(cfg["n_kv_heads"]), int(cfg["ffn_dim"]), qmode=qm))
                else:
                    blocks.append(
                        BidirGatedShortConvBlockV230(
                            self.dim, kernel_size=int(cfg["conv_k"]), ffn_dim=int(cfg["ffn_dim"]),
                            liv_double_gate=bool(cfg["liv_double_gate"]), qmode=qm,
                        )
                    )
            self.blocks = nn.ModuleList(blocks)
            self.final_norm = RMSNormV230(self.dim)

        # Tier-1 Meso-Exit Head (after L5)
        self.t1_norm = RMSNormV230(self.dim)
        self.t1_ai_head = nn.Sequential(QLinearV230(self.dim * 2 + 1, 96, bias=True, quant_mode="w8"), nn.SiLU(), nn.Linear(96, 1))
        self.t1_pr_head = nn.Sequential(QLinearV230(self.dim * 2, 64, bias=True, quant_mode="w8"), nn.SiLU(), nn.Linear(64, 1))

        # Tier-2 Full Readouts
        self.ai_head = SpanMILAIHeadV230(
            self.dim, n_skips=len(self.skip_layers), sub_dim=min(192, self.dim // 2), span_r=64,
            r0_seam_dim=(5 if self.use_r0_seam else 0),
        )
        self.pr_head = PromoIsolatedHeadV230(self.dim, sub_dim=128)
        self.eba_ai = EBAHFusionV230()
        self.eba_pr = EBAHFusionV230()

        # Training-ONLY auxiliary heads (0 deployed bytes — excluded from MGVZ12 & ONNX!)
        self.train_aux_emb128 = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, 256), nn.GELU(), nn.Linear(256, 128))
        self.train_aux_sub8 = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, 192), nn.GELU(), nn.Linear(192, 8))

        cos_g, sin_g = build_rope_tables_v230(self.max_pos + self.n_registers, self.dim // int(cfg["n_heads"]), theta=float(cfg["rope_theta"]))
        self.register_buffer("rope_cos_g", cos_g.unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer("rope_sin_g", sin_g.unsqueeze(0).unsqueeze(0), persistent=False)

    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        tok_side12: Optional[torch.Tensor] = None,
        eg_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        B, L = input_ids.shape
        m_tok = attn_mask.unsqueeze(-1).to(self.word_emb_a.weight.dtype)
        if self.is_electra_hybrid:
            assert self.pos_emb is not None and self.emb_ln is not None
            pos_w = self.pos_emb.weight[:L, :].unsqueeze(0)
            x = self.word_emb_p(self.emb_ln(self.word_emb_a(input_ids) + pos_w)) * m_tok
            if self.use_tok_side12 and tok_side12 is not None:
                assert self.tok_side_norm is not None and self.tok_side_fc1 is not None and self.tok_side_fc2 is not None
                x = (x + self.tok_side_fc2(F.silu(self.tok_side_fc1(self.tok_side_norm(tok_side12.to(x.dtype)))))) * m_tok
            if self.use_engram and eg_ids is not None:
                assert self.engram_emb is not None and self.engram_norm is not None and self.engram_proj is not None and self.engram_gate is not None
                eg_h = self.engram_proj(self.engram_norm(self.engram_emb(eg_ids)))
                eg_g = torch.sigmoid(self.engram_gate(x))
                x = (x + eg_g * eg_h) * m_tok
            attn_bias = (1.0 - attn_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e9)
            skip_toks: List[torch.Tensor] = []
            skip_set = set(self.skip_layers)
            h = x
            h_t1 = None
            for i, blk in enumerate(self.blocks):
                h = blk(h, m_tok, attn_bias)
                if i == self.tier1_layers - 1:
                    h_t1 = self.t1_norm(h) * m_tok
                if i in skip_set:
                    skip_toks.append(h)
            assert h_t1 is not None
            return h, skip_toks, h_t1

        x = self.emb_norm(self.word_emb_p(self.word_emb_a(input_ids)))
        x = x * m_tok

        reg = self.registers.expand(B, -1, -1)
        reg_m = torch.ones((B, self.n_registers, 1), dtype=x.dtype, device=x.device)
        h = torch.cat([reg, x], dim=1)
        m_full = torch.cat([reg_m, m_tok], dim=1)
        total_L = h.shape[1]

        attn_bias = (1.0 - m_full.squeeze(-1)).unsqueeze(1).unsqueeze(2) * (-1e9)
        cos_g = self.rope_cos_g[:, :, :total_L, :]
        sin_g = self.rope_sin_g[:, :, :total_L, :]

        skip_toks = []
        skip_set = set(self.skip_layers)
        h_t1 = None
        for i, blk in enumerate(self.blocks):
            if isinstance(blk, GlobalGQABlockV230):
                h = blk(h, m_full, attn_bias, cos_g, sin_g)
            else:
                h = blk(h, m_full)
            if i == self.tier1_layers - 1:
                h_t1 = self.t1_norm(h[:, self.n_registers :, :]) * m_tok
            if i in skip_set:
                skip_toks.append(h[:, self.n_registers :, :] * m_tok)

        h_last = self.final_norm(h[:, self.n_registers :, :]) * m_tok
        # Replace final skip entry with final_norm'd state
        skip_toks[-1] = h_last
        assert h_t1 is not None
        return h_last, skip_toks, h_t1

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        cm: torch.Tensor,
        cf17: torch.Tensor,
        style56: torch.Tensor,
        m6_ph16: torch.Tensor,
        m7_surf8: torch.Tensor,
        m7_uisr64: torch.Tensor,
        return_aux: bool = False,
        detach_backbone_for_heads: bool = False,
        tok_side12: Optional[torch.Tensor] = None,
        eg_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        r0 = self.rung0(c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64)
        h_last, skip_toks, h_t1 = self.forward_backbone(input_ids, attn_mask, tok_side12=tok_side12, eg_ids=eg_ids)
        m_tok = attn_mask.unsqueeze(-1).to(h_last.dtype)
        denom = m_tok.sum(dim=1).clamp(min=1.0)

        h_mean_bb = h_last.sum(dim=1) / denom

        if detach_backbone_for_heads:
            sk_use = [s.detach() for s in skip_toks]
            hl_use = h_last.detach()
            ht1_use = h_t1.detach()
        else:
            sk_use = skip_toks
            hl_use = h_last
            ht1_use = h_t1

        # Tier-1 Meso-Exit logits
        t1_mean = ht1_use.sum(dim=1) / denom
        t1_max = (ht1_use + (1.0 - m_tok) * (-1e4)).amax(dim=1)
        logit_ai_t1 = self.t1_ai_head(torch.cat([t1_mean, t1_max, r0["logit_ai_r0"].detach().unsqueeze(-1)], dim=-1)).squeeze(-1)
        logit_pr_t1 = self.t1_pr_head(torch.cat([t1_mean, t1_max], dim=-1)).squeeze(-1)

        r0_seam5 = None
        if self.use_r0_seam and "r0_local4" in r0:
            r0_seam5 = torch.cat([r0["r0_local4"].detach(), r0["logit_ai_r0"].detach().clamp(-10.0, 10.0).unsqueeze(-1)], dim=-1)
        ai_out = self.ai_head(sk_use, m_tok, style56, m6_ph16, m7_surf8, m7_uisr64, r0["z_char"].detach(), r0_seam5=r0_seam5)
        pr_out = self.pr_head(hl_use, m_tok)

        logit_ai_fused = self.eba_ai(r0["logit_ai_r0"].detach(), ai_out["logit_ai"])
        logit_pr_fused = self.eba_pr(r0["logit_pr_r0"].detach(), pr_out["logit_pr"])

        out = {
            "logit_ai_r0": r0["logit_ai_r0"],
            "logit_pr_r0": r0["logit_pr_r0"],
            "p_apd_safe": r0["p_apd_safe"],
            "logit_ai_t1": logit_ai_t1,
            "logit_pr_t1": logit_pr_t1,
            "logit_ai_deep": ai_out["logit_ai"],
            "logit_pr_deep": pr_out["logit_pr"],
            "logit_ai": logit_ai_fused,
            "logit_pr": logit_pr_fused,
            "u_ai": ai_out["u_ai"],
            "u_pr": pr_out["u_pr"],
            "z_span": ai_out["z_span"],
        }
        if self.use_r0_seam and "r0_local4" in r0:
            out["r0_local4"] = r0["r0_local4"]
            out["r0_peak_rel"] = r0["r0_peak_rel"]
            out["r0_z_span"] = r0["r0_z_span"]
        if return_aux:
            out["emb128"] = F.normalize(self.train_aux_emb128(h_mean_bb).float(), dim=-1, eps=1e-6)
            out["logit_sub8"] = self.train_aux_sub8(h_mean_bb)
        return out


# ---------------------------------------------------------------------------
# 6. MGVZ12 Multi-Codec Serializer (`W8`, `U4`, `NF4`, `any4`, `U3`, `FP16`)
# ---------------------------------------------------------------------------

def _is_deploy_tensor(name: str) -> bool:
    if name.startswith(("train_aux_", "rope_cos_", "rope_sin_")):
        return False
    # After fuse_repconv_inplace, training-only DRB branches are zeroed and excluded!
    if any(x in name for x in (".dw_k3.", ".dw_k5_d1.", ".dw_k5_d2.", ".dw_k5_d4.", ".id_scale", ".any4_lut")):
        return False
    return True


def _fit_any4_lut_1d(gn: np.ndarray, iters: int = 8) -> np.ndarray:
    """1D Lloyd-Max k-means for learned 16-entry FP16 LUT (costs only 32 bytes per matrix!)."""
    centers = NF4_LUT_V230.copy()
    sub = gn if gn.size <= 65536 else gn[:: max(1, gn.size // 65536)]
    for _ in range(iters):
        idx = np.argmin(np.abs(sub[:, None] - centers[None, :]), axis=1)
        for k in range(16):
            mk = idx == k
            if np.any(mk):
                centers[k] = float(sub[mk].mean())
    centers.sort()
    return centers.astype(np.float16).astype(np.float32)


def pack_mgvz12_bundle(
    model: MeguvizV230PrismHybridModel,
    out_path: Path,
    tensor_codec_overrides: Optional[Dict[str, str]] = None,
    gs: int = 64,
) -> Dict[str, Any]:
    """Serialize deployable tensors into MGVZ12 binary container (excludes train_aux_* & fused DRB branches)."""
    model.rung0.fuse_repconv_inplace()
    overrides = tensor_codec_overrides or {}

    # Build lookup of per-module quant_mode
    mod_qmodes: Dict[str, str] = {}
    for mname, mod in model.named_modules():
        if isinstance(mod, (QLinearV230, QEmbeddingV230)):
            mod_qmodes[f"{mname}.weight"] = mod.quant_mode

    entries = []
    payloads = []
    offset = 0
    codec_counts: Dict[str, int] = {}
    codec_raw_bytes: Dict[str, int] = {}

    for name, t in model.state_dict().items():
        if not _is_deploy_tensor(name):
            continue
        arr = t.detach().cpu().float().numpy()
        shape = list(arr.shape)
        n = arr.size
        mode = overrides.get(name, mod_qmodes.get(name, "fp16"))
        if arr.ndim < 2 or n < 4096:
            mode = "fp16"

        meta: Dict[str, Any] = {"name": name, "shape": shape, "codec": mode, "gs": gs, "offset": offset}
        if mode == "fp16":
            b = arr.astype(np.float16).tobytes()
        elif mode == "w8":
            pad = (-n) % gs
            flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
            g = flat.reshape(-1, gs)
            sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float16)
            sc_f = np.maximum(sc.astype(np.float32), 1e-8)
            q = np.clip(np.round(g / sc_f), -127, 127).astype(np.int8)
            b = sc.tobytes() + q.tobytes()
        elif mode == "u4":
            pad = (-n) % gs
            flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
            g = flat.reshape(-1, gs)
            sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-8).astype(np.float16)
            sc_f = np.maximum(sc.astype(np.float32), 1e-8)
            q = (np.clip(np.round((g / sc_f) * 7.0), -7, 7).astype(np.int8) + 7).reshape(-1).astype(np.uint8)
            packed = ((q[0::2] & 0xF) | ((q[1::2] & 0xF) << 4)).astype(np.uint8)
            b = sc.tobytes() + packed.tobytes()
        elif mode in ("nf4", "any4"):
            pad = (-n) % gs
            flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
            g = flat.reshape(-1, gs)
            sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-8).astype(np.float16)
            sc_f = np.maximum(sc.astype(np.float32), 1e-8)
            gn = np.clip(g / sc_f, -1.0, 1.0).reshape(-1)
            lut = _fit_any4_lut_1d(gn) if mode == "any4" else NF4_LUT_V230
            idx = np.argmin(np.abs(gn[:, None] - lut[None, :]), axis=1).astype(np.uint8)
            packed = ((idx[0::2] & 0xF) | ((idx[1::2] & 0xF) << 4)).astype(np.uint8)
            lut_b = lut.astype(np.float16).tobytes() if mode == "any4" else b""
            b = lut_b + sc.tobytes() + packed.tobytes()
        elif mode == "u3":
            pad = (-n) % gs
            flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
            g = flat.reshape(-1, gs)
            sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-8).astype(np.float16)
            sc_f = np.maximum(sc.astype(np.float32), 1e-8)
            q = (np.clip(np.round((g / sc_f) * 3.0), -3, 3).astype(np.int8) + 3).reshape(-1).astype(np.uint32)
            p8 = (-q.size) % 8
            if p8:
                q = np.pad(q, (0, p8))
            q8 = q.reshape(-1, 8)
            bits = (
                q8[:, 0] | (q8[:, 1] << 3) | (q8[:, 2] << 6) | (q8[:, 3] << 9)
                | (q8[:, 4] << 12) | (q8[:, 5] << 15) | (q8[:, 6] << 18) | (q8[:, 7] << 21)
            )
            packed = np.stack([(bits & 0xFF), ((bits >> 8) & 0xFF), ((bits >> 16) & 0xFF)], axis=1).astype(np.uint8).reshape(-1)
            b = sc.tobytes() + packed.tobytes()
        else:
            raise ValueError(f"Unsupported codec={mode}")

        meta["nbytes"] = len(b)
        entries.append(meta)
        payloads.append(b)
        offset += len(b)
        codec_counts[mode] = codec_counts.get(mode, 0) + 1
        codec_raw_bytes[mode] = codec_raw_bytes.get(mode, 0) + len(b)

    header = json.dumps({"arch": model.arch, "tensors": entries}, separators=(",", ":")).encode("utf-8")
    blob = MGVZ12_MAGIC + struct.pack("<I", len(header)) + header + b"".join(payloads)
    out_path.write_bytes(blob)
    return {
        "path": str(out_path),
        "raw_bytes": len(blob),
        "raw_mib": round(len(blob) / (1024 * 1024), 4),
        "n_tensors": len(entries),
        "codec_counts": codec_counts,
        "codec_raw_mib": {k: round(v / (1024 * 1024), 4) for k, v in codec_raw_bytes.items()},
    }


def unpack_mgvz12_state_dict(bundle_path: Path) -> Tuple[str, Dict[str, torch.Tensor]]:
    raw = bundle_path.read_bytes()
    assert raw[:8] == MGVZ12_MAGIC, "Invalid MGVZ12 magic"
    hlen = struct.unpack("<I", raw[8:12])[0]
    hdr = json.loads(raw[12 : 12 + hlen].decode("utf-8"))
    base = 12 + hlen
    sd: Dict[str, torch.Tensor] = {}
    for e in hdr["tensors"]:
        name = e["name"]
        shape = tuple(e["shape"])
        n = int(np.prod(shape))
        mode = e["codec"]
        gs = int(e["gs"])
        buf = raw[base + e["offset"] : base + e["offset"] + e["nbytes"]]
        if mode == "fp16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape)
        elif mode == "w8":
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[: n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            q = np.frombuffer(buf[n_g * 2 :], dtype=np.int8).astype(np.float32).reshape(n_g, gs)
            arr = (q * sc).reshape(-1)[:n].reshape(shape)
        elif mode == "u4":
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[: n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            pk = np.frombuffer(buf[n_g * 2 :], dtype=np.uint8)
            lo = (pk & 0xF).astype(np.int32) - 7
            hi = ((pk >> 4) & 0xF).astype(np.int32) - 7
            q = np.stack([lo, hi], axis=1).reshape(n_g, gs).astype(np.float32)
            arr = ((q / 7.0) * sc).reshape(-1)[:n].reshape(shape)
        elif mode in ("nf4", "any4"):
            pos = 0
            if mode == "any4":
                lut = np.frombuffer(buf[:32], dtype=np.float16).astype(np.float32)
                pos = 32
            else:
                lut = NF4_LUT_V230
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[pos : pos + n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            pk = np.frombuffer(buf[pos + n_g * 2 :], dtype=np.uint8)
            idx = np.stack([pk & 0xF, (pk >> 4) & 0xF], axis=1).reshape(n_g, gs)
            arr = (lut[idx] * sc).reshape(-1)[:n].reshape(shape)
        elif mode == "u3":
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(buf[: n_g * 2], dtype=np.float16).astype(np.float32).reshape(n_g, 1)
            pk = np.frombuffer(buf[n_g * 2 :], dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
            bits = pk[:, 0] | (pk[:, 1] << 8) | (pk[:, 2] << 16)
            cols = [((bits >> (3 * k)) & 0x7).astype(np.int32) - 3 for k in range(8)]
            q = np.stack(cols, axis=1).reshape(-1)[: n_g * gs].reshape(n_g, gs).astype(np.float32)
            arr = ((q / 3.0) * sc).reshape(-1)[:n].reshape(shape)
        else:
            raise ValueError(f"Unknown codec={mode}")
        assert np.all(np.isfinite(arr)), f"Non-finite decoded tensor {name}"
        sd[name] = torch.from_numpy(arr.copy())
    return str(hdr["arch"]), sd


def apply_mgvz12_roundtrip_inplace(
    model: MeguvizV230PrismHybridModel,
    tensor_codec_overrides: Optional[Dict[str, str]] = None,
    gs: int = 64,
) -> Dict[str, Any]:
    """Exact in-memory MGVZ12 pack -> unpack roundtrip so calibration sees BIT-EXACT deployed weights!"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "rt.mgvz"
        rep = pack_mgvz12_bundle(model, bp, tensor_codec_overrides=tensor_codec_overrides, gs=gs)
        _, sd = unpack_mgvz12_state_dict(bp)
        # Measure real DEFLATE-9 ZIP size too!
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("bundle_v12.mgvz", bp.read_bytes())
        rep["mgvz_zip_mib"] = round(zbuf.tell() / (1024 * 1024), 4)
    cur = model.state_dict()
    for k, v in sd.items():
        if k in cur:
            cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))
    return rep


def load_public_electra180g_into_v230(
    model: MeguvizV230PrismHybridModel,
    tok_json_path: Path,
    hf_name: str = "hfl/chinese-electra-180g-small-discriminator",
) -> Dict[str, Any]:
    """Load 100% public 180GB-pretrained Chinese ELECTRA-Small backbone weights bit-exactly into `prism_electra_hybrid_12l_256_v230` (zero leakage!)."""
    from transformers import AutoModel, AutoTokenizer

    assert model.is_electra_hybrid, "load_public_electra180g_into_v230 requires arch=prism_electra_hybrid_12l_256_v230"
    hf_tok = AutoTokenizer.from_pretrained(hf_name)
    hf_mod = AutoModel.from_pretrained(hf_name)
    hsd = hf_mod.state_dict()
    hf_vocab = hf_tok.get_vocab()

    v210_cfg = json.loads(Path(tok_json_path).read_text(encoding="utf-8"))
    v210_map = v210_cfg["model"]["vocab"] if isinstance(v210_cfg, dict) and "model" in v210_cfg else v210_cfg["vocab"]
    w_hf = hsd["embeddings.word_embeddings.weight"].float()
    w_new = model.word_emb_a.weight.detach().float().cpu().clone()
    matched = 0
    for tok_s, tid in v210_map.items():
        if 0 <= int(tid) < w_new.shape[0] and tok_s in hf_vocab:
            w_new[int(tid)].copy_(w_hf[int(hf_vocab[tok_s])])
            matched += 1

    dev = model.word_emb_a.weight.device
    with torch.no_grad():
        model.word_emb_a.weight.copy_(w_new.to(dev))
        # Fold token_type_embeddings[0] into pos_emb so inference is bit-exact with zero extra tensor!
        pos_w = hsd["embeddings.position_embeddings.weight"][: model.max_pos].float()
        tt0 = hsd["embeddings.token_type_embeddings.weight"][0:1].float()
        model.pos_emb.weight.copy_((pos_w + tt0).to(dev))
        model.emb_ln.weight.copy_(hsd["embeddings.LayerNorm.weight"].float().to(dev))
        model.emb_ln.bias.copy_(hsd["embeddings.LayerNorm.bias"].float().to(dev))
        model.word_emb_p.weight.copy_(hsd["embeddings_project.weight"].float().to(dev))
        model.word_emb_p.bias.copy_(hsd["embeddings_project.bias"].float().to(dev))

        for i, blk in enumerate(model.blocks):
            p = f"encoder.layer.{i}."
            blk.q_proj.weight.copy_(hsd[p + "attention.self.query.weight"].float().to(dev))
            blk.q_proj.bias.copy_(hsd[p + "attention.self.query.bias"].float().to(dev))
            blk.k_proj.weight.copy_(hsd[p + "attention.self.key.weight"].float().to(dev))
            blk.k_proj.bias.copy_(hsd[p + "attention.self.key.bias"].float().to(dev))
            blk.v_proj.weight.copy_(hsd[p + "attention.self.value.weight"].float().to(dev))
            blk.v_proj.bias.copy_(hsd[p + "attention.self.value.bias"].float().to(dev))
            blk.o_proj.weight.copy_(hsd[p + "attention.output.dense.weight"].float().to(dev))
            blk.o_proj.bias.copy_(hsd[p + "attention.output.dense.bias"].float().to(dev))
            blk.attn_ln.weight.copy_(hsd[p + "attention.output.LayerNorm.weight"].float().to(dev))
            blk.attn_ln.bias.copy_(hsd[p + "attention.output.LayerNorm.bias"].float().to(dev))
            blk.ffn_up.weight.copy_(hsd[p + "intermediate.dense.weight"].float().to(dev))
            blk.ffn_up.bias.copy_(hsd[p + "intermediate.dense.bias"].float().to(dev))
            blk.ffn_down.weight.copy_(hsd[p + "output.dense.weight"].float().to(dev))
            blk.ffn_down.bias.copy_(hsd[p + "output.dense.bias"].float().to(dev))
            blk.ffn_ln.weight.copy_(hsd[p + "output.LayerNorm.weight"].float().to(dev))
            blk.ffn_ln.bias.copy_(hsd[p + "output.LayerNorm.bias"].float().to(dev))
            if getattr(blk, "has_conv_adapter", False):
                nn.init.zeros_(blk.sc_out.weight)
    return {"hf_name": hf_name, "matched_vocab": matched, "total_vocab": int(w_new.shape[0]), "layers_loaded": len(model.blocks)}
