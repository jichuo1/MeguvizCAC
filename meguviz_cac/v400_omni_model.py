"""MeguvizCAC-Omni v4.0 Causal Streaming Multimodal Model & 3-Skeleton Opset-17 ONNX Exporter.

Hardened against ALL 3x Neon XHigh Red-Team findings:
  1. Strict Streaming Causality (<= 640 ms max lookahead, 0.0 future leakage):
     - `MaskedAudioSubsampler8x`: left-padded causal 3x DW-Sep Conv1d(k=3,s=2,left_pad=2) (0 ms future)
     - `MicroFastConformer8L`: left-padded causal ShortConv7 (sc_dim=128) + 640ms (W=8) Block-Causal SDPA
     - `VoiceActivityGateHead` (17.2 KiB FP16): 3-way (speech/singing/music) distilled from FireRedVAD
     - `ChunkedMonotonicAudioQFormer` (1L, W=8->4Q = 6.25Hz): branchless dynamic pad, bounded log gate, P1===0
     - `Scheme A Fusion 4L` (GQA 4:2, QK-Norm, inline 50Hz 1D-TMRoPE, SwiGLU-512): strictly causal Self-Attn
       + 2L Gated Cross-Attn with timestamp causality (`pos_kv <= pos_q + 16`) & zero-NaN `v_null===0` sink!
     - `TemporalBoundaryHead60s` (2L-256, strictly causal 1Hz): predicts [logit_promo_t, logit_start_t, logit_end_t]
  2. Pure-PyTorch `MobileNetV4ConvS` Spatial Backbone (NO dead 1.23M `conv_head`, ~1.28M -> 960-ch):
     - Active-frame BN indexing in Wave 1b + exact algebraic `fuse_bn_inplace()` (`L8 < 1e-5`) -> 100% BN-free Wave 2!
  3. 3 Modular Opset-17 ONNX Skeletons (`Forb = {}`) + ONE `bundle_v12_omni_av.mgvz` + `av_skel_bind_map.json`:
     - `rehydrate_onnx_from_mgvz12()` verified `init_max_diff === 0.0` & `ort_u32_xor === 0`
     - L32 real DEFLATE-9 6-file Pack-1 ZIP <= 12.0 MiB (`av_105 ~10.3 MiB`, `av_120 ~11.8 MiB`)
     - Zero coupling to Pack 0 text AI head (`F6_u32_xor === 0`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v230_onnx_engine import (
    _check_forb,
    _strip_onnx_to_skeleton_v400,
    rehydrate_onnx_from_mgvz12,
)
from .v230_prism_hybrid import (
    QConv1dV230,
    QConv2dV230,
    QEmbeddingV230,
    QLinearV230,
    RMSNormV230,
    SwiGLUFFNV230,
    apply_rope_v230,
    pack_mgvz12_bundle,
    set_v230_qat_mode,
    unpack_mgvz12_state_dict,
)
from .v400_omni_spec import (
    AUDIO_BLOCK_CAUSAL_PAST_CHUNKS,
    AUDIO_QFORMER_CHUNK,
    AUDIO_QFORMER_QUERIES,
    CROSS_ATTN_FUTURE_TOL_TICKS,
    FORBIDDEN_ONNX_OPS_V400,
    MAX_AV_PLUGIN_ZIP_MIB,
    MNV4_CONV_S_OUT_CHANNELS,
    MNV4_CONV_S_STAGES,
    MNV4_CONV_S_STEM_OUT,
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    PACK1_NON_MGVZ_OVERHEAD_MIB,
    V400_ARCH_NAME,
    V400_OMNI_ARCH,
    V400_VERSION_TAG,
    build_v400_lardo_plans,
)


def _check_forb_v400(onnx_path: Path) -> Dict[str, int]:
    """Unified Opset-17 Forbidden ONNX Op checker using `FORBIDDEN_ONNX_OPS_V400` SSOT (P0-2)."""
    m = onnx.load(str(onnx_path))
    forb_set = set(FORBIDDEN_ONNX_OPS_V400)
    bad: Dict[str, int] = {}
    for n in m.graph.node:
        if n.op_type in forb_set:
            bad[n.op_type] = bad.get(n.op_type, 0) + 1
    return bad


# ---------------------------------------------------------------------------
# 1. Inline 1D-TMRoPE Helper (ZERO Range op, ZERO RoPE table bloat!)
# ---------------------------------------------------------------------------

def make_rope_inv_freq(head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    half = head_dim // 2
    return 1.0 / (float(theta) ** (torch.arange(0, half, dtype=torch.float32) / float(half)))


def inline_rope_cos_sin(pos_ids: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute NeoX RoPE cos/sin inline from integer `pos_ids [B, L]` and tiny `inv_freq [hd/2]` (128B)."""
    angles = pos_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
    cos = torch.cos(angles).unsqueeze(1).to(dtype)  # [B, 1, L, hd/2]
    sin = torch.sin(angles).unsqueeze(1).to(dtype)
    return cos, sin


def build_2d_coord_grid(h: int, w: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Host/caller-side normalized 2D spatial coordinate grid `[1, h*w, 2]` in [-1, 1] (zero Range in ONNX!)."""
    ys = torch.linspace(-1.0, 1.0, steps=max(1, int(h)), device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, steps=max(1, int(w)), device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).reshape(1, int(h) * int(w), 2)


def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch MobileNetV4-Conv-S Spatial Backbone (NO Dead 1.23M conv_head!)
# ---------------------------------------------------------------------------

class ConvBnAct2dV400(nn.Module):
    """QConv2dV230 + optional BatchNorm2d + optional ReLU with exact L8 algebraic `fuse_bn_inplace()`."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
        quant_mode: str = "w8",
        use_bn: bool = True,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.conv = QConv2dV230(
            in_c,
            out_c,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=not use_bn,
            quant_mode=quant_mode,
        )
        self.bn: nn.Module = nn.BatchNorm2d(out_c, eps=1e-5, momentum=0.02) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=False) if act else nn.Identity()
        self.bn_fused = not use_bn

    @torch.no_grad()
    def fuse_bn_inplace(self) -> None:
        if self.bn_fused or not isinstance(self.bn, nn.BatchNorm2d):
            self.bn_fused = True
            return
        bn = self.bn
        w = self.conv.weight.detach().float()
        b = (
            self.conv.bias.detach().float()
            if self.conv.bias is not None
            else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
        )
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = bn.weight.detach().float() if bn.affine else torch.ones_like(mean)
        beta = bn.bias.detach().float() if bn.affine else torch.zeros_like(mean)
        inv_std = torch.rsqrt(var + float(bn.eps))
        scale = gamma * inv_std
        w_fused = w * scale.view(-1, 1, 1, 1)
        b_fused = (b - mean) * scale + beta

        new_conv = QConv2dV230(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
            bias=True,
            quant_mode=self.conv.quant_mode,
            gs=self.conv.gs,
        ).to(device=w.device, dtype=self.conv.weight.dtype)
        new_conv.weight.copy_(w_fused.to(dtype=new_conv.weight.dtype))
        assert new_conv.bias is not None
        new_conv.bias.copy_(b_fused.to(dtype=new_conv.bias.dtype))
        new_conv.qat_active = self.conv.qat_active
        self.conv = new_conv
        self.bn = nn.Identity()
        self.bn_fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class UniversalInvertedBottleneckV400(nn.Module):
    """MobileNetV4 UIB block: optional ExtraDW -> 1x1 Exp -> optional MidDW -> 1x1 Proj (+ residual)."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int,
        extra_dw_k: int,
        mid_dw_k: int,
        expand_ratio: float,
        pw_qmode: str = "w8",
        use_bn: bool = True,
    ):
        super().__init__()
        self.use_res = (stride == 1) and (in_c == out_c)
        mid_c = _make_divisible(in_c * expand_ratio, 8)
        self.dw_start: nn.Module = (
            ConvBnAct2dV400(in_c, in_c, extra_dw_k, stride=1, groups=in_c, act=False, quant_mode="fp16", use_bn=use_bn)
            if extra_dw_k > 0
            else nn.Identity()
        )
        self.pw_exp = ConvBnAct2dV400(in_c, mid_c, 1, stride=1, groups=1, act=True, quant_mode=pw_qmode, use_bn=use_bn)
        self.dw_mid: nn.Module = (
            ConvBnAct2dV400(mid_c, mid_c, mid_dw_k, stride=stride, groups=mid_c, act=False, quant_mode="fp16", use_bn=use_bn)
            if mid_dw_k > 0
            else nn.Identity()
        )
        if mid_dw_k == 0 and stride > 1:
            # Stride on pw_exp when no mid_dw exists
            self.pw_exp = ConvBnAct2dV400(in_c, mid_c, 1, stride=stride, groups=1, act=True, quant_mode=pw_qmode, use_bn=use_bn)
        self.pw_proj = ConvBnAct2dV400(mid_c, out_c, 1, stride=1, groups=1, act=False, quant_mode=pw_qmode, use_bn=use_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw_proj(self.dw_mid(self.pw_exp(self.dw_start(x))))
        return (x + h) if self.use_res else h


class MobileNetV4ConvSBackboneV400(nn.Module):
    """Headless spatial-only MobileNetV4-Conv-S (`~1.28M` params, `960-ch` output, total stride 32x).

    Explicitly omits the dead `1.23M` post-GAP `conv_head (960->1280)` and `1.28M` ImageNet classifier!
    """

    def __init__(self, use_bn: bool = True):
        super().__init__()
        self.stem = ConvBnAct2dV400(
            3, MNV4_CONV_S_STEM_OUT, kernel_size=3, stride=2, groups=1, act=True, quant_mode="fp16", use_bn=use_bn
        )
        self.stages = nn.ModuleList()
        in_c = MNV4_CONV_S_STEM_OUT
        for st_idx, st_spec in enumerate(MNV4_CONV_S_STAGES):
            pw_qmode = "u4" if st_idx >= 3 else "w8"
            blocks = nn.ModuleList()
            for (kind, out_c, stride, extra_dw_k, mid_dw_k, exp_r) in st_spec:
                if kind == "cn":
                    blocks.append(
                        ConvBnAct2dV400(
                            in_c, out_c, kernel_size=mid_dw_k, stride=stride, groups=1, act=True, quant_mode=pw_qmode, use_bn=use_bn
                        )
                    )
                else:
                    blocks.append(
                        UniversalInvertedBottleneckV400(
                            in_c, out_c, stride=stride, extra_dw_k=extra_dw_k, mid_dw_k=mid_dw_k, expand_ratio=exp_r, pw_qmode=pw_qmode, use_bn=use_bn
                        )
                    )
                in_c = out_c
            self.stages.append(blocks)
        assert in_c == MNV4_CONV_S_OUT_CHANNELS, f"Expected {MNV4_CONV_S_OUT_CHANNELS}, got {in_c}"

    @torch.no_grad()
    def fuse_bn_inplace(self) -> int:
        n_fused = 0
        for m in self.modules():
            if isinstance(m, ConvBnAct2dV400) and not m.bn_fused:
                m.fuse_bn_inplace()
                n_fused += 1
        return n_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for stage in self.stages:
            for blk in stage:
                h = blk(h)
        return h


class Static4QuerySpatialPoolV400(nn.Module):
    """Static 4-Query Spatial Cross-Attention Pool ([global, product_center, subtitle_banner, corner_badge]).

    Takes explicit `coords_2d [B, H_f*W_f, 2]` input so ONNX Opset-17 has ZERO `Range` ops!
    """

    def __init__(self, dim: int = 256, n_queries: int = 4, n_heads: int = 4, ffn_dim: int = 512):
        super().__init__()
        self.dim = dim
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.res_tier_emb = QEmbeddingV230(2, dim, quant_mode="fp16")
        self.coord_proj = QLinearV230(2, dim, bias=True, quant_mode="fp16")
        self.slot_queries = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)

        self.q_norm_in = RMSNormV230(dim)
        self.kv_norm_in = RMSNormV230(dim)
        self.q_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
        self.kv_proj = QLinearV230(dim, 2 * dim, bias=False, quant_mode="w8")
        self.o_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode="u4")

    def forward(
        self,
        feat_map: torch.Tensor,
        coords_2d: torch.Tensor,
        res_tier_id: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, C, Hf, Wf = feat_map.shape
        S = Hf * Wf
        kv_tok = feat_map.flatten(2).transpose(1, 2)  # [B, S, D]
        tier_e = self.res_tier_emb(res_tier_id).unsqueeze(1)  # [B, 1, D]
        kv_in = self.kv_norm_in(kv_tok + self.coord_proj(coords_2d.to(kv_tok.dtype)) + tier_e)

        q_base = self.slot_queries.to(kv_tok.dtype) + (vis_mask.to(kv_tok.dtype).view(-1, 1, 1) * 0.0)
        q = self.q_proj(self.q_norm_in(q_base)).view(-1, int(self.n_queries), self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(B, S, 2, self.n_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        if not torch.onnx.is_in_onnx_export() and kv_tok.is_cuda:
            ctx = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            ctx = torch.matmul(F.softmax(scores, dim=-1), v)
        ctx = ctx.transpose(1, 2).reshape(-1, int(self.n_queries), int(self.dim))
        out = self.ffn(q_base + self.o_proj(ctx))
        return out * vis_mask.to(out.dtype).view(-1, 1, 1)


class VisionBranchV400(nn.Module):
    """Two-Tier Visual Encoder (`160x90` / `256x144`) -> `4Q x 256` tokens (+ dense feature map in train)."""

    def __init__(self, cfg: Dict[str, Any], use_bn: bool = True):
        super().__init__()
        dim = int(cfg["dim"])
        self.backbone = MobileNetV4ConvSBackboneV400(use_bn=use_bn)
        self.proj_960_256 = QConv2dV230(MNV4_CONV_S_OUT_CHANNELS, dim, kernel_size=1, bias=True, quant_mode="u4")
        self.spatial_pool = Static4QuerySpatialPoolV400(
            dim=dim,
            n_queries=int(cfg["vision_n_queries"]),
            n_heads=int(cfg["vision_pool_heads"]),
            ffn_dim=int(cfg["vision_pool_ffn"]),
        )

    @torch.no_grad()
    def fuse_bn_inplace(self) -> int:
        return self.backbone.fuse_bn_inplace()

    def forward(
        self,
        images: torch.Tensor,
        coords_2d: torch.Tensor,
        res_tier_id: torch.Tensor,
        vis_mask: torch.Tensor,
        return_dense: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Active-frame indexing (skips zero-masked frames outside ONNX export -> ZERO BN corruption & saves 25-50% Vision FLOPs/VRAM!)
        if not torch.onnx.is_in_onnx_export():
            B = images.shape[0]
            active = vis_mask > 0.5
            if bool(active.any()) and (not bool(active.all())):
                feat_act = self.proj_960_256(self.backbone(images[active]))
                _, C, Hf, Wf = feat_act.shape
                feat_map = feat_act.new_zeros((B, C, Hf, Wf))
                feat_map[active] = feat_act
            elif bool(active.any()):
                feat_map = self.proj_960_256(self.backbone(images))
            else:
                # All frames dropped in microbatch -> zero dense output without touching BN running stats!
                with torch.no_grad():
                    was_train = self.backbone.training
                    self.backbone.eval()
                    dummy = self.proj_960_256(self.backbone(images[:1]))
                    if was_train:
                        self.backbone.train()
                _, C, Hf, Wf = dummy.shape
                feat_map = images.new_zeros((B, C, Hf, Wf), dtype=dummy.dtype)
        else:
            feat_map = self.proj_960_256(self.backbone(images))

        m4 = vis_mask.to(feat_map.dtype).view(-1, 1, 1, 1)
        feat_map = feat_map * m4
        q4 = self.spatial_pool(feat_map, coords_2d, res_tier_id, vis_mask)
        return (q4, feat_map) if return_dense else (q4, None)


# ---------------------------------------------------------------------------
# 3. Causal Streaming Audio Semantic Encoder (100Hz -> 12.5Hz -> 6.25Hz)
# ---------------------------------------------------------------------------

class MaskedCausalAudioSubsampler8xV400(nn.Module):
    """3x left-padded causal DW-Sep Conv1d(k=3, s=2, left_pad=2, bias=False): 100Hz -> 12.5Hz (0ms future, P1===0!)."""

    def __init__(self, n_mels: int = 80, dim: int = 256):
        super().__init__()
        c_list = (n_mels, 128, 192, dim)
        self.dw = nn.ModuleList()
        self.pw = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(3):
            c_in, c_out = c_list[i], c_list[i + 1]
            self.dw.append(QConv1dV230(c_in, c_in, kernel_size=3, stride=2, padding=0, groups=c_in, bias=False, quant_mode="fp16"))
            self.pw.append(QConv1dV230(c_in, c_out, kernel_size=1, stride=1, padding=0, groups=1, bias=False, quant_mode="w8"))
            self.norms.append(RMSNormV230(c_out))

    def forward(self, mel: torch.Tensor, mel_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # mel: [B, T_mel, 80], mel_mask: [B, T_mel]
        x = mel.transpose(1, 2)  # [B, C, T]
        m = mel_mask.to(x.dtype)
        for dw, pw, norm in zip(self.dw, self.pw, self.norms):
            x = x * m.unsqueeze(1)
            x = F.pad(x, (2, 0))  # Strict left-padding (0ms future leakage, exact len = ceil(T/2)!)
            x = pw(dw(x))
            m = m[:, 0::2]
            x = F.silu(norm(x.transpose(1, 2))) * m.unsqueeze(-1)
            x = x.transpose(1, 2)
        return x.transpose(1, 2), m


class CausalConformerBlockV400(nn.Module):
    """Pre-RMSNorm + Block-Causal Multi-Head RoPE Self-Attn + Left-Padded Causal ShortConv7 (sc=128) + SwiGLU."""

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 4,
        n_kv_heads: int = 4,
        ffn_dim: int = 768,
        sc_dim: int = 128,
        conv_k: int = 7,
        ffn_qmode: str = "u4",
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.groups = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.conv_k = conv_k

        self.attn_norm = RMSNormV230(dim)
        self.qkv_proj = QLinearV230(dim, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False, quant_mode="w8")
        self.q_norm = RMSNormV230(self.head_dim)
        self.k_norm = RMSNormV230(self.head_dim)
        self.o_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")

        # Left-padded causal bottleneck Gated ShortConv (k=7 -> F.pad(6, 0), 0ms future, 3.84s past across 8L!)
        self.sc_norm = RMSNormV230(dim)
        self.sc_in = QLinearV230(dim, 2 * sc_dim, bias=False, quant_mode="w8")
        self.sc_dw = QConv1dV230(sc_dim, sc_dim, kernel_size=conv_k, stride=1, padding=0, groups=sc_dim, bias=False, quant_mode="fp16")
        self.sc_out = QLinearV230(sc_dim, dim, bias=False, quant_mode="w8")
        nn.init.normal_(self.sc_out.weight, mean=0.0, std=1e-3)

        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode=ffn_qmode)

    def forward(
        self,
        x: torch.Tensor,
        mask_u: torch.Tensor,
        bias_win: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        chunk_size: int = 8,
        past_chunks: int = 10,
    ) -> torch.Tensor:
        """Exact branchless block-windowed causal Conformer block (`A5`: 8.52x attention speedup, 0 extra bytes!)."""
        B, L, D = x.shape
        W = int(chunk_size)
        P = int(past_chunks)
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        qkv = self.qkv_proj(self.attn_norm(x))
        q = qkv[:, :, :q_dim].view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = qkv[:, :, q_dim : q_dim + kv_dim].view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = qkv[:, :, q_dim + kv_dim :].view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope_v230(self.q_norm(q), rope_cos, rope_sin)
        k = apply_rope_v230(self.k_norm(k), rope_cos, rope_sin)

        # Branchless tail pad to multiple of W=8 + static-unrolled `[c-P .. c]` window gather (`Forb={}`, bit-exact!)
        t_pad = ((L + W - 1) // W) * W
        n_chunks = t_pad // W
        z_q = torch.cat([q[:, :, :1, :] * 0.0] * (W - 1), dim=2)
        q_c = torch.cat([q, z_q], dim=2)[:, :, :t_pad, :].reshape(B, self.n_heads, n_chunks, W, self.head_dim)
        z_kv = z_q if self.n_kv_heads == self.n_heads else torch.cat([k[:, :, :1, :] * 0.0] * (W - 1), dim=2)
        k_c = torch.cat([k, z_kv], dim=2)[:, :, :t_pad, :].reshape(B, self.n_kv_heads, n_chunks, W, self.head_dim)
        v_c = torch.cat([v, z_kv], dim=2)[:, :, :t_pad, :].reshape(B, self.n_kv_heads, n_chunks, W, self.head_dim)

        z_lead = torch.cat([k_c[:, :, :1, :, :] * 0.0] * P, dim=2)
        k_ext = torch.cat([z_lead, k_c], dim=2)
        v_ext = torch.cat([z_lead, v_c], dim=2)
        k_win = torch.cat([k_ext[:, :, d : d + n_chunks, :, :] for d in range(P + 1)], dim=3)
        v_win = torch.cat([v_ext[:, :, d : d + n_chunks, :, :] for d in range(P + 1)], dim=3)

        win_k = (P + 1) * W
        q_4d = q_c.transpose(1, 2).reshape(B * n_chunks, self.n_heads, W, self.head_dim)
        k_4d = k_win.transpose(1, 2).reshape(B * n_chunks, self.n_kv_heads, win_k, self.head_dim)
        v_4d = v_win.transpose(1, 2).reshape(B * n_chunks, self.n_kv_heads, win_k, self.head_dim)

        if not torch.onnx.is_in_onnx_export() and x.is_cuda:
            k_sdpa = k_4d.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k_4d
            v_sdpa = v_4d.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v_4d
            ctx_4d = F.scaled_dot_product_attention(q_4d, k_sdpa, v_sdpa, attn_mask=bias_win.to(q.dtype))
        elif self.groups > 1:
            q_g = q_4d.view(B * n_chunks, self.n_kv_heads, self.groups, W, self.head_dim)
            scores = torch.matmul(q_g, k_4d.unsqueeze(2).transpose(-2, -1)) * self.scale + bias_win.unsqueeze(2)
            ctx_4d = torch.matmul(F.softmax(scores, dim=-1), v_4d.unsqueeze(2)).reshape(B * n_chunks, self.n_heads, W, self.head_dim)
        else:
            scores = torch.matmul(q_4d, k_4d.transpose(-2, -1)) * self.scale + bias_win
            ctx_4d = torch.matmul(F.softmax(scores, dim=-1), v_4d)

        ctx = ctx_4d.transpose(1, 2).reshape(B, t_pad, D)[:, :L, :]
        x = (x + self.o_proj(ctx)) * mask_u

        # Left-padded causal gated ShortConv
        g, vc = torch.chunk(self.sc_in(self.sc_norm(x)), 2, dim=-1)
        vc_pad = F.pad((vc * mask_u).transpose(1, 2), (self.conv_k - 1, 0))
        cv = self.sc_dw(vc_pad).transpose(1, 2)
        x = (x + self.sc_out(F.silu(g) * cv)) * mask_u

        return self.ffn(x) * mask_u


class VoiceActivityGateHeadV400(nn.Module):
    """17.2 KiB FP16 3-way (speech, singing, music) gate distilled from FireRedVAD (replaces 6.8K CTC!)."""

    def __init__(self, dim: int = 256, hidden: int = 32, n_classes: int = 3):
        super().__init__()
        self.norm = RMSNormV230(dim)
        self.fc1 = QLinearV230(dim, hidden, bias=True, quant_mode="fp16")
        self.fc2 = QLinearV230(hidden, n_classes, bias=True, quant_mode="fp16")

    def forward(self, h: torch.Tensor, mask_12p5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc2(F.silu(self.fc1(self.norm(h))))
        probs = torch.sigmoid(logits) * mask_12p5.to(logits.dtype).unsqueeze(-1)
        return logits, probs


class ChunkedMonotonicAudioQFormerV400(nn.Module):
    """1L Time-Anchored Chunked Audio Q-Former (`W=8` frames = 640ms -> `4` queries = 6.25Hz).

    100% branchless dynamic padding (ZERO `If`/`Loop`/`NonZero`/`Range` -> works for ANY `T >= 1`!).
    Bounded `beta * log(0.05 + 0.95 * p_speech)` preserves BGM-drop cues; `q_out * chunk_valid` guarantees `P1 === 0.0`!
    """

    def __init__(self, dim: int = 256, chunk_size: int = 8, n_queries: int = 4, n_heads: int = 4, ffn_dim: int = 512):
        super().__init__()
        self.dim = dim
        self.chunk_size = chunk_size
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.chunk_queries = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.local_pos_emb = nn.Parameter(torch.randn(1, chunk_size, dim) * 0.02)
        self.gate_beta = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.q_norm = RMSNormV230(dim)
        self.kv_norm = RMSNormV230(dim)
        self.q_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
        self.kv_proj = QLinearV230(dim, 2 * dim, bias=False, quant_mode="w8")
        self.o_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode="u4")

    def forward(
        self,
        h_12p5: torch.Tensor,
        mask_12p5: torch.Tensor,
        p_speech: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h_12p5.shape
        W = self.chunk_size
        # Branchless tail padding (ZERO `If` / `Tile` / `Range` in ONNX, works for BOTH T=125 and T=128!)
        t_pad = ((T + W - 1) // W) * W
        n_chunks = t_pad // W
        z_h = torch.cat([h_12p5[:, :1, :] * 0.0] * (W - 1), dim=1)
        z_m = torch.cat([mask_12p5[:, :1] * 0.0] * (W - 1), dim=1)
        z_s = torch.cat([p_speech[:, :1] * 0.0] * (W - 1), dim=1)

        h_p = torch.cat([h_12p5, z_h], dim=1)[:, :t_pad, :].reshape(B * n_chunks, W, int(self.dim))
        m_p = torch.cat([mask_12p5, z_m], dim=1)[:, :t_pad].reshape(B * n_chunks, W)
        s_p = torch.cat([p_speech, z_s], dim=1)[:, :t_pad].reshape(B * n_chunks, W)

        # Per-query validity (each query spans `sub_w = W // n_queries` = 2 frames @ 12.5Hz -> zero phantom post-EOF seconds!)
        sub_w = W // int(self.n_queries)
        q_valid = (m_p.view(B * n_chunks, int(self.n_queries), sub_w).sum(dim=-1) > 0.5).to(h_12p5.dtype)  # [B*C, Q]
        # Avoid all-masked row NaN inside softmax by ensuring chunk_valid==0 still has finite bias (masked out at end!)
        kv_in = self.kv_norm(h_p + self.local_pos_emb.to(h_p.dtype))
        q_base = self.chunk_queries.to(h_p.dtype) + (m_p[:, :1].to(h_p.dtype).unsqueeze(-1) * 0.0)

        q = self.q_proj(self.q_norm(q_base)).view(-1, int(self.n_queries), self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(B * n_chunks, W, 2, self.n_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        # Prevent ONNX constant folding of `Clip(gate_beta)` & preserve exact initializer name (no redundant `.to()` in FP32!)
        s0 = s_p[:, :1] if s_p.dtype == h_p.dtype else s_p[:, :1].to(h_p.dtype)
        gb = self.gate_beta if self.gate_beta.dtype == h_p.dtype else self.gate_beta.to(h_p.dtype)
        beta_dyn = (gb + (s0 - s0)).clamp(0.0, 4.0)
        key_bias = (
            beta_dyn * torch.log(0.05 + 0.95 * s_p.to(h_p.dtype))
            + (1.0 - m_p.to(h_p.dtype)) * (-1e4)
        ).view(B * n_chunks, 1, 1, W)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + key_bias
        ctx = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).reshape(B, n_chunks * int(self.n_queries), int(self.dim))
        q_res = q_base.reshape(B, n_chunks * int(self.n_queries), int(self.dim))
        q_mask = q_valid.reshape(B, n_chunks * int(self.n_queries))
        out = self.ffn(q_res + self.o_proj(ctx)) * q_mask.unsqueeze(-1)
        return out, q_mask


class AudioBranchV400(nn.Module):
    """Full Causal Audio Semantic Encoder (`100Hz -> 12.5Hz -> 6.25Hz` Q-Former + `17.2 KiB` VAD Gate)."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        dim = int(cfg["dim"])
        self.chunk_size = int(cfg["audio_block_chunk"])
        self.past_chunks = int(cfg["audio_past_chunks"])
        head_dim = dim // int(cfg["audio_n_heads"])
        self.register_buffer("rope_inv_freq", make_rope_inv_freq(head_dim, float(cfg["rope_theta"])), persistent=False)

        self.subsampler = MaskedCausalAudioSubsampler8xV400(n_mels=int(cfg["n_mels"]), dim=dim)
        self.blocks = nn.ModuleList(
            [
                CausalConformerBlockV400(
                    dim=dim,
                    n_heads=int(cfg["audio_n_heads"]),
                    n_kv_heads=int(cfg["audio_n_kv_heads"]),
                    ffn_dim=int(cfg["audio_ffn_dim"]),
                    sc_dim=int(cfg["audio_sc_dim"]),
                    conv_k=int(cfg["audio_conv_k"]),
                    ffn_qmode="u4",
                )
                for _ in range(int(cfg["audio_n_layers"]))
            ]
        )
        self.final_norm = RMSNormV230(dim)
        self.vad_head = VoiceActivityGateHeadV400(dim=dim, hidden=int(cfg["vad_hidden"]), n_classes=int(cfg["vad_classes"]))
        self.qformer = ChunkedMonotonicAudioQFormerV400(
            dim=dim,
            chunk_size=self.chunk_size,
            n_queries=int(cfg["audio_qformer_queries"]),
            n_heads=int(cfg["audio_n_heads"]),
            ffn_dim=int(cfg["audio_qformer_ffn"]),
        )

    def forward(
        self,
        mel: torch.Tensor,
        mel_mask: torch.Tensor,
        aud_pos_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mel: `[B, T_mel, 80]`
            mel_mask: `[B, T_mel]` (1=valid, 0=pad)
            aud_pos_ids: `[B, T_12p5]` integer 50Hz ticks (`[0, 4, 8, ...]`, explicit input -> zero Range op!)
        """
        h, m_12p5 = self.subsampler(mel, mel_mask)
        B, T12, _ = h.shape
        m_u = m_12p5.to(h.dtype).unsqueeze(-1)

        # A5: Exact branchless W=8, P=10 block-windowed causal bias `[B*n_chunks, 1, 1, 88]` (8.52x less FLOPs/RAM!)
        W = self.chunk_size
        P = self.past_chunks
        t_pad = ((T12 + W - 1) // W) * W
        n_chunks = t_pad // W
        z_m = torch.cat([m_12p5[:, :1] * 0.0] * (W - 1), dim=1)
        m_c = torch.cat([m_12p5, z_m], dim=1)[:, :t_pad].reshape(B, n_chunks, W)
        z_lead_m = torch.cat([m_12p5[:, :1] * 0.0] * (P * W), dim=1).reshape(B, P, W)
        m_ext = torch.cat([z_lead_m, m_c], dim=1)
        m_win = torch.cat([m_ext[:, d : d + n_chunks, :] for d in range(P + 1)], dim=2)  # [B, n_chunks, 88]
        bias_win = torch.where(
            m_win > 0.5,
            torch.zeros_like(m_win, dtype=h.dtype),
            torch.full_like(m_win, -1e4, dtype=h.dtype),
        ).reshape(B * n_chunks, 1, 1, (P + 1) * W)

        cos, sin = inline_rope_cos_sin(aud_pos_ids, self.rope_inv_freq, h.dtype)
        for blk in self.blocks:
            h = blk(h, m_u, bias_win, cos, sin, chunk_size=W, past_chunks=P)
        h = self.final_norm(h) * m_u

        vad_logits, vad_probs = self.vad_head(h, m_12p5)
        q_aud, q_mask = self.qformer(h, m_12p5, vad_probs[:, :, 0])
        return {
            "h_12p5": h,
            "mask_12p5": m_12p5,
            "vad_logits": vad_logits,
            "vad_probs": vad_probs,
            "q_aud": q_aud,
            "q_mask": q_mask,
        }


# ---------------------------------------------------------------------------
# 4. Prosody Encoder + Scheme A Causal Fusion (4L + 2L Timestamp-Causal Cross-Attn)
# ---------------------------------------------------------------------------

class ProsodyEncoderV400(nn.Module):
    """Lightweight (<50 KiB FP16) 0.5s Prosody + VAD acoustic summary encoder.

    v4.0.1 V3 fix: replaces RMSNorm(8) (which crushed zcr/flatness/vad3 100x under log-RMS
    scale dominance) with per-channel affine standardization + [-6, 6] clamp (pure Opset-17
    Sub/Mul/Clip, Forb={}, P1===0, 100% bound in MGVZ12).
    """

    def __init__(self, in_dim: int = 8, hidden: int = 64, out_dim: int = 256):
        super().__init__()
        default_mean = [-4.0, 0.08, 0.20, 0.12, 0.0, 0.50, 0.05, 0.25][:in_dim]
        default_std = [4.0, 0.08, 0.15, 0.15, 2.0, 0.40, 0.15, 0.35][:in_dim]
        if len(default_mean) < in_dim:
            default_mean.extend([0.0] * (in_dim - len(default_mean)))
            default_std.extend([1.0] * (in_dim - len(default_std)))
        # Frozen `nn.Parameter(..., requires_grad=False)` so PyTorch ONNX emits named initializers (100% bound in MGVZ12!)
        self.in_mean = nn.Parameter(torch.tensor(default_mean, dtype=torch.float32), requires_grad=False)
        self.in_inv_std = nn.Parameter(1.0 / torch.tensor(default_std, dtype=torch.float32).clamp(min=0.05), requires_grad=False)
        self.fc1 = QLinearV230(in_dim, hidden, bias=True, quant_mode="fp16")
        self.fc2 = QLinearV230(hidden, out_dim, bias=True, quant_mode="fp16")
        self.out_norm = RMSNormV230(out_dim)

    @torch.no_grad()
    def set_input_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.in_mean.copy_(mean.to(device=self.in_mean.device, dtype=torch.float32))
        self.in_inv_std.copy_(1.0 / std.to(device=self.in_inv_std.device, dtype=torch.float32).clamp(min=0.05))

    def forward(self, pros: torch.Tensor, pros_mask: torch.Tensor) -> torch.Tensor:
        p_f = pros if pros.dtype == torch.float32 else pros.float()
        in_m = self.in_mean if self.in_mean.dtype == torch.float32 else self.in_mean.to(torch.float32)
        in_s = self.in_inv_std if self.in_inv_std.dtype == torch.float32 else self.in_inv_std.to(torch.float32)
        x = ((p_f - in_m) * in_s).clamp(-6.0, 6.0)
        if x.dtype != pros.dtype:
            x = x.to(pros.dtype)
        h = self.out_norm(self.fc2(F.silu(self.fc1(x))))
        return h * pros_mask.to(h.dtype).unsqueeze(-1)


class CausalGQASelfAttnBlockV400(nn.Module):
    """Pre-RMSNorm + QK-Norm + 1D-TMRoPE + GQA(4:2) + SwiGLU(512) with optional Timestamp-Causal Gated Cross-Attn."""

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        ffn_dim: int = 512,
        has_cross_attn: bool = False,
        ffn_qmode: str = "u4",
        use_film_gate: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.groups = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.has_cross_attn = has_cross_attn
        self.use_film_gate = bool(use_film_gate and has_cross_attn)

        self.norm = RMSNormV230(dim)
        self.qkv_proj = QLinearV230(dim, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False, quant_mode="w8")
        self.q_norm = RMSNormV230(self.head_dim)
        self.k_norm = RMSNormV230(self.head_dim)
        self.o_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")

        if has_cross_attn:
            self.cross_q_norm_in = RMSNormV230(dim)
            self.cross_kv_norm_in = RMSNormV230(dim)
            self.cross_attn = nn.ModuleDict(
                {
                    "q_proj": QLinearV230(dim, dim, bias=False, quant_mode="w8"),
                    "kv_proj": QLinearV230(dim, 2 * n_kv_heads * self.head_dim, bias=False, quant_mode="w8"),
                    "o_proj": QLinearV230(dim, dim, bias=False, quant_mode="w8"),
                }
            )
            self.cross_q_norm = RMSNormV230(self.head_dim)
            self.cross_k_norm = RMSNormV230(self.head_dim)
            # Zero-NaN / zero-future-leak Null/Sink key slot (v_null === 0 constant!)
            self.k_null = nn.Parameter(torch.randn(1, n_kv_heads, 1, self.head_dim) * 0.02)
            with torch.no_grad():
                self.cross_attn["o_proj"].weight.mul_(0.35)
            if self.use_film_gate:
                # v4.0.2 A3: Content-dependent multiplicative FiLM + Gate (allows negative visual veto of audio FPs!)
                self.film_in = QLinearV230(2 * dim, 64, bias=True, quant_mode="w8")
                self.film_out = QLinearV230(64, 2 * dim, bias=True, quant_mode="w8")
                with torch.no_grad():
                    nn.init.normal_(self.film_out.weight, mean=0.0, std=1e-3)
                    self.film_out.bias[:dim].zero_()        # gamma init ~ 0.0 -> (1 + gamma) ~ 1.0
                    self.film_out.bias[dim:].fill_(0.35)    # gate init ~ tanh(0.35) = 0.336
            else:
                self.cross_gate = nn.Parameter(torch.full((1, 1, dim), 0.35))

        self._diag_enabled: bool = False
        self.last_res_ratio: float = 0.0
        self.last_gate_abs: float = 0.0
        self.last_film_gamma_abs: float = 0.0
        self.last_p_null: float = 0.0
        self.last_p_vis: float = 0.0
        self.last_p_pros: float = 0.0

        self.ffn = SwiGLUFFNV230(dim, ffn_dim, qmode=ffn_qmode)

    def _gqa_attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, _, Lq, _ = q.shape
        if not torch.onnx.is_in_onnx_export() and q.is_cuda:
            k_sdpa = k.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k
            v_sdpa = v.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v
            return F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, attn_mask=attn_bias.to(q.dtype))
        if self.groups > 1:
            q_g = q.view(B, self.n_kv_heads, self.groups, Lq, self.head_dim)
            scores = torch.matmul(q_g, k.unsqueeze(2).transpose(-2, -1)) * self.scale + attn_bias.unsqueeze(2)
            return torch.matmul(F.softmax(scores, dim=-1), v.unsqueeze(2)).reshape(B, self.n_heads, Lq, self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        return torch.matmul(F.softmax(scores, dim=-1), v)

    def forward(
        self,
        x: torch.Tensor,
        mask_u: torch.Tensor,
        self_bias: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_kv: Optional[torch.Tensor] = None,
        cross_bias: Optional[torch.Tensor] = None,
        kv_cos: Optional[torch.Tensor] = None,
        kv_sin: Optional[torch.Tensor] = None,
        n_vis_kv: int = 0,
    ) -> torch.Tensor:
        B, L, D = x.shape
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        qkv = self.qkv_proj(self.norm(x))
        q = apply_rope_v230(self.q_norm(qkv[:, :, :q_dim].view(B, L, self.n_heads, self.head_dim).transpose(1, 2)), q_cos, q_sin)
        k = apply_rope_v230(self.k_norm(qkv[:, :, q_dim : q_dim + kv_dim].view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)), q_cos, q_sin)
        v = qkv[:, :, q_dim + kv_dim :].view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        ctx = self._gqa_attend(q, k, v, self_bias).transpose(1, 2).reshape(B, L, D)
        x = (x + self.o_proj(ctx)) * mask_u

        if self.has_cross_attn and ctx_kv is not None and cross_bias is not None:
            assert kv_cos is not None and kv_sin is not None
            S = ctx_kv.shape[1]
            x_qn = self.cross_q_norm_in(x)
            qc = self.cross_attn["q_proj"](x_qn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            kvc = self.cross_attn["kv_proj"](self.cross_kv_norm_in(ctx_kv)).view(B, S, 2, self.n_kv_heads, self.head_dim)
            kc_raw = kvc[:, :, 0].transpose(1, 2)
            vc = kvc[:, :, 1].transpose(1, 2)

            qc = apply_rope_v230(self.cross_q_norm(qc), q_cos, q_sin)

            # V5 + ONNX-safe k_null norm: concat k_null with runtime kc BEFORE cross_k_norm
            k_null_exp = self.k_null.expand(B, -1, -1, -1).to(kc_raw.dtype)
            kc_all_norm = self.cross_k_norm(torch.cat([k_null_exp, kc_raw], dim=2))
            k_sink = kc_all_norm[:, :, :1, :]
            kc = apply_rope_v230(kc_all_norm[:, :, 1:, :], kv_cos, kv_sin)
            v_sink = k_sink * 0.0
            kc_all = torch.cat([k_sink, kc], dim=2)
            vc_all = torch.cat([v_sink, vc], dim=2)

            c_out = self._gqa_attend(qc, kc_all, vc_all, cross_bias).transpose(1, 2).reshape(B, L, D)
            c_proj = self.cross_attn["o_proj"](c_out)
            if self.use_film_gate:
                # Gate FiLM strictly on real KV presence -> pure identity in A-only when vis=0 & pros=0!
                has_kv = ((cross_bias[:, 0, :, 1:] > -1.0).to(x.dtype).sum(dim=-1, keepdim=True) > 0.5).to(x.dtype)
                fg = self.film_out(F.silu(self.film_in(torch.cat([x_qn, c_proj], dim=-1))))
                gamma_raw, beta_raw = torch.chunk(fg, 2, dim=-1)
                gamma = 0.5 * torch.tanh(gamma_raw) * has_kv
                g_cross = torch.tanh(beta_raw) * has_kv
                delta = x * gamma + g_cross * c_proj
            else:
                c0 = c_proj[:, :1, :]
                cg = self.cross_gate if self.cross_gate.dtype == x.dtype else self.cross_gate.to(x.dtype)
                g_cross = torch.tanh(cg + (c0 - c0))
                gamma = torch.zeros_like(x)
                delta = g_cross * c_proj
            if (not torch.onnx.is_in_onnx_export()) and self._diag_enabled:
                with torch.no_grad():
                    m_f = (mask_u.squeeze(-1) > 0.5).float()
                    denom_m = m_f.sum().clamp(min=1.0)
                    r_tok = delta.detach().float().norm(dim=-1) / x.detach().float().norm(dim=-1).clamp(min=1e-6)
                    self.last_res_ratio = float((r_tok * m_f).sum().item() / denom_m.item())
                    self.last_gate_abs = float((g_cross.detach().float().abs().mean(dim=-1) * m_f).sum().item() / denom_m.item())
                    self.last_film_gamma_abs = float((gamma.detach().float().abs().mean(dim=-1) * m_f).sum().item() / denom_m.item())
                    if self.groups > 1:
                        qc_g = qc.detach().float().view(B, self.n_kv_heads, self.groups, L, self.head_dim)
                        sc_d = torch.matmul(qc_g, kc_all.detach().float().unsqueeze(2).transpose(-2, -1)) * self.scale + cross_bias.float().unsqueeze(2)
                        p_tok = F.softmax(sc_d, dim=-1).mean(dim=(1, 2))  # [B, L, 1 + S]
                    else:
                        sc_d = torch.matmul(qc.detach().float(), kc_all.detach().float().transpose(-2, -1)) * self.scale + cross_bias.float()
                        p_tok = F.softmax(sc_d, dim=-1).mean(dim=1)
                    self.last_p_null = float((p_tok[:, :, 0] * m_f).sum().item() / denom_m.item())
                    nv = max(0, min(int(n_vis_kv), int(p_tok.shape[-1]) - 1))
                    self.last_p_vis = float((p_tok[:, :, 1 : 1 + nv].sum(dim=-1) * m_f).sum().item() / denom_m.item()) if nv > 0 else 0.0
                    self.last_p_pros = float((p_tok[:, :, 1 + nv :].sum(dim=-1) * m_f).sum().item() / denom_m.item()) if (1 + nv) < int(p_tok.shape[-1]) else 0.0
            x = (x + delta) * mask_u

        return self.ffn(x) * mask_u


class PrismOmniFusion4LV400(nn.Module):
    """Scheme A Option-A Preload-Lookahead Multimodal Fusion (4L-256 + 2L FiLM Cross-Attn @ L1/L3).

    Supports BOTH VOD preload lookahead (`lookahead_ticks=600` = +12s) AND strict live causality (`lookahead_ticks=0`)
    via explicit `int64 [1]` input scalar, with bounded visual/self lookback (`-20s`) and prosody lookback (`-10s`).
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        dim = int(cfg["dim"])
        head_dim = dim // int(cfg["fusion_n_heads"])
        self.cross_tol_ticks = int(cfg["fusion_cross_tol_ticks"])
        self.pros_tol_ticks = int(cfg.get("fusion_pros_tol_ticks", 0))
        self.pros_lookback_ticks = int(cfg.get("fusion_pros_lookback_ticks", 500))
        self.vis_lookback_ticks = int(cfg.get("fusion_vis_lookback_ticks", 1000))
        self.self_lookback_ticks = int(cfg.get("fusion_self_lookback_ticks", 1000))
        self.default_lookahead_ticks = int(cfg.get("fusion_lookahead_ticks", 600))
        use_film = bool(cfg.get("use_film_gate", True))
        # V5: Seconds-scaled RoPE ONLY in Fusion (`theta=100 / 50Hz` -> 0 phase aliasing on 3.3-6.0s storyboard spacing!)
        fusion_rope_theta = float(cfg.get("fusion_rope_theta", 100.0))
        tick_hz = float(cfg.get("tmrope_tick_hz", 50))
        self.register_buffer("rope_inv_freq", make_rope_inv_freq(head_dim, fusion_rope_theta) / tick_hz, persistent=False)

        self.mod_emb_aud = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.mod_emb_vis = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.mod_emb_pro = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        cross_set = set(int(i) for i in cfg["fusion_cross_layers"])
        self.blocks = nn.ModuleList(
            [
                CausalGQASelfAttnBlockV400(
                    dim=dim,
                    n_heads=int(cfg["fusion_n_heads"]),
                    n_kv_heads=int(cfg["fusion_n_kv_heads"]),
                    ffn_dim=int(cfg["fusion_ffn_dim"]),
                    has_cross_attn=(i in cross_set),
                    ffn_qmode="u4",
                    use_film_gate=use_film,
                )
                for i in range(int(cfg["fusion_n_layers"]))
            ]
        )
        self.final_norm = RMSNormV230(dim)

    def set_cross_diag_enabled(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk._diag_enabled = bool(enabled)

    def get_cross_diag(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for idx, blk in enumerate(self.blocks):
            if blk.has_cross_attn:
                g_abs = float(blk.last_gate_abs) if blk.use_film_gate else float(torch.tanh(blk.cross_gate.detach().float()).abs().mean().item())
                out[f"L{idx}"] = {
                    "gate_abs_mean": round(g_abs, 5),
                    "film_gamma_abs": round(float(blk.last_film_gamma_abs), 5),
                    "res_ratio": round(float(blk.last_res_ratio), 5),
                    "p_null": round(float(blk.last_p_null), 5),
                    "p_vis": round(float(blk.last_p_vis), 5),
                    "p_pros": round(float(blk.last_p_pros), 5),
                }
        return out

    def forward(
        self,
        q_aud: torch.Tensor,
        q_aud_mask: torch.Tensor,
        q_aud_pos: torch.Tensor,
        vis_tok: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_pos: torch.Tensor,
        pros_tok: torch.Tensor,
        pros_mask: torch.Tensor,
        pros_pos: torch.Tensor,
        lookahead_ticks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = q_aud.dtype
        B, Lq, _ = q_aud.shape
        m_u = q_aud_mask.to(dtype).unsqueeze(-1)
        if lookahead_ticks is None:
            lookahead_ticks = torch.tensor([self.default_lookahead_ticks], dtype=torch.long, device=q_aud.device)
        la = lookahead_ticks.reshape(1, 1, 1)

        # Add modality embeddings (masked so pad stays exact 0.0; skip redundant `.to()` in FP32 to preserve exact ONNX names!)
        e_aud = self.mod_emb_aud if self.mod_emb_aud.dtype == dtype else self.mod_emb_aud.to(dtype)
        e_vis = self.mod_emb_vis if self.mod_emb_vis.dtype == dtype else self.mod_emb_vis.to(dtype)
        e_pro = self.mod_emb_pro if self.mod_emb_pro.dtype == dtype else self.mod_emb_pro.to(dtype)
        x = (q_aud + e_aud) * m_u
        ctx_vis = (vis_tok + e_vis) * vis_mask.to(dtype).unsqueeze(-1)
        ctx_pro = (pros_tok + e_pro) * pros_mask.to(dtype).unsqueeze(-1)
        ctx_kv = torch.cat([ctx_vis, ctx_pro], dim=1)
        kv_pos = torch.cat([vis_pos, pros_pos], dim=1)
        n_vis_kv = 0 if torch.onnx.is_in_onnx_export() else int(vis_tok.shape[1])

        # A1: Lookahead-aware Self-Attention (`[-20s, +lookahead_ticks]`) — live-causal at 0, +12s preload in VOD!
        self_valid = (
            (q_aud_pos.unsqueeze(1) <= (q_aud_pos.unsqueeze(2) + la))
            & (q_aud_pos.unsqueeze(1) >= (q_aud_pos.unsqueeze(2) - self.self_lookback_ticks))
            & (q_aud_mask.unsqueeze(1) > 0.5)
        )
        self_bias = torch.where(
            self_valid, torch.zeros_like(self_valid, dtype=dtype), torch.full_like(self_valid, -1e4, dtype=dtype)
        ).unsqueeze(1)

        # A1: Bounded Cross-Attention masks (`vis: [-20s, +max(16, la)]`, `pros: [-10s, +la]`)
        vis_la = torch.clamp(la, min=self.cross_tol_ticks)
        vis_valid = (
            (vis_pos.unsqueeze(1) <= (q_aud_pos.unsqueeze(2) + vis_la))
            & (vis_pos.unsqueeze(1) >= (q_aud_pos.unsqueeze(2) - self.vis_lookback_ticks))
            & (vis_mask.unsqueeze(1) > 0.5)
        )
        pros_valid = (
            (pros_pos.unsqueeze(1) <= (q_aud_pos.unsqueeze(2) + self.pros_tol_ticks + la))
            & (pros_pos.unsqueeze(1) >= (q_aud_pos.unsqueeze(2) - self.pros_lookback_ticks))
            & (pros_mask.unsqueeze(1) > 0.5)
        )
        cross_valid = torch.cat([vis_valid, pros_valid], dim=2)
        sink_zero = torch.zeros((B, Lq, 1), device=x.device, dtype=dtype)
        kv_bias = torch.where(
            cross_valid, torch.zeros_like(cross_valid, dtype=dtype), torch.full_like(cross_valid, -1e4, dtype=dtype)
        )
        cross_bias = torch.cat([sink_zero, kv_bias], dim=2).unsqueeze(1)

        q_cos, q_sin = inline_rope_cos_sin(q_aud_pos, self.rope_inv_freq, dtype)
        kv_cos, kv_sin = inline_rope_cos_sin(kv_pos, self.rope_inv_freq, dtype)

        for blk in self.blocks:
            x = blk(
                x,
                m_u,
                self_bias,
                q_cos,
                q_sin,
                ctx_kv=ctx_kv if blk.has_cross_attn else None,
                cross_bias=cross_bias if blk.has_cross_attn else None,
                kv_cos=kv_cos if blk.has_cross_attn else None,
                kv_sin=kv_sin if blk.has_cross_attn else None,
                n_vis_kv=n_vis_kv,
            )
        return self.final_norm(x) * m_u


class TemporalBoundaryHead60sV400(nn.Module):
    """v4.0.2 1 Hz Preload-Bidirectional & Core-Anchored Backward Segue Temporal Head (`Forb={}`, `P1===0`).

    Upgrades over v4.0.1:
      - Centered intra-second slope pool (`[mean, slope] 512->256 w8`, no `Mod` op).
      - Fixed `temporal_rope_theta = 100.0` (was `10000.0` dead DC on 60s grid!).
      - Dual-mode `temporal_lookahead_sec` (`60` full-60s bidir VOD, `0` strict live causal!).
      - Gated split left/right DW-Sep Conv (`k=3 left + k=3 right * has_la_2s`, exact 5-tap bidir in VOD & 0-leak causal in Live!).
      - Dedicated `head_core` (unambiguous ad body) + `1L bwd_xattn` (`GQA 4:2`, forward `[1..20s]` core-anchored backward cross-attn w/ `k_null` sink!).
      - Decoupled `head_promo` + Local 1Hz V/A `arbiter` + 5-way mask-weighted differential `head_bnd` (`start, end, dt_end`).
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        dim = int(cfg["dim"])
        max_sec = int(cfg["temporal_max_sec"])
        self.dim = dim
        self.max_sec = max_sec
        self.tick_hz = int(cfg["tmrope_tick_hz"])
        self.n_heads = int(cfg["temporal_n_heads"])
        self.n_kv_heads = int(cfg["temporal_n_kv_heads"])
        self.groups = self.n_heads // self.n_kv_heads
        self.head_dim = dim // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.default_lookahead_sec = int(cfg.get("temporal_lookahead_sec", 60))
        self.bwd_max_sec = int(cfg.get("temporal_bwd_max_sec", 20))
        self.use_bwd_xattn = bool(cfg.get("use_bwd_xattn", True))
        self.use_va_arbiter = bool(cfg.get("use_va_arbiter", True))
        # v4.0.4-FINAL Partial Multimodal Loop (1Hz Temporal ONLY; static Python-unrolled K=2!)
        self.loop_k = max(1, int(cfg.get("temporal_loop_k", 1)))
        self.use_p1b_requery = bool(cfg.get("temporal_use_p1b_requery", False)) and (self.loop_k >= 2)
        self.vis_lookback_ticks = int(cfg.get("fusion_vis_lookback_ticks", 1000))
        self.pros_lookback_ticks = int(cfg.get("fusion_pros_lookback_ticks", 500))

        t_rope_theta = float(cfg.get("temporal_rope_theta", 100.0))
        self.register_buffer("rope_inv_freq", make_rope_inv_freq(self.head_dim, t_rope_theta), persistent=False)
        self.register_buffer("sec_grid", torch.arange(max_sec, dtype=torch.int64), persistent=False)
        if self.use_p1b_requery:
            f_rope_theta = float(cfg.get("fusion_rope_theta", 100.0))
            self.register_buffer(
                "req_rope_inv_freq",
                make_rope_inv_freq(self.head_dim, f_rope_theta) / float(self.tick_hz),
                persistent=False,
            )

        # Centered intra-second slope pool projection (`[mean, slope]` 512 -> 256)
        self.slope_proj = QLinearV230(2 * dim, dim, bias=True, quant_mode="w8")

        self.blocks = nn.ModuleList(
            [
                CausalGQASelfAttnBlockV400(
                    dim=dim,
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    ffn_dim=int(cfg["temporal_ffn_dim"]),
                    has_cross_attn=False,
                    ffn_qmode="u4",
                    use_film_gate=False,
                )
                for _ in range(int(cfg["temporal_n_layers"]))
            ]
        )

        # Gated split left/right DW-Sep Conv (5-tap bidir in VOD, strict left-causal in Live!)
        sc_dim = int(cfg.get("temporal_sc_dim", 128))
        self.bi_conv = nn.ModuleDict(
            {
                "norm": RMSNormV230(dim),
                "sc_in": QLinearV230(dim, sc_dim * 2, bias=False, quant_mode="w8"),
                "dw_left": QConv1dV230(sc_dim, sc_dim, kernel_size=3, groups=sc_dim, bias=True, quant_mode="fp16"),
                "dw_right": QConv1dV230(sc_dim, sc_dim, kernel_size=3, groups=sc_dim, bias=True, quant_mode="fp16"),
                "sc_out": QLinearV230(sc_dim, dim, bias=False, quant_mode="w8"),
            }
        )
        self.final_norm = RMSNormV230(dim)

        # Unambiguous Ad-Core Anchor Head
        self.head_core = QLinearV230(dim, 1, bias=True, quant_mode="fp16")

        # 1L Core-Anchored Backward Cross-Attention (`1 <= k-t <= 20s`, NO FFN, `k_null` sink!)
        if self.use_bwd_xattn:
            self.bwd_xattn = nn.ModuleDict(
                {
                    "q_norm_in": RMSNormV230(dim),
                    "kv_norm_in": RMSNormV230(dim),
                    "q_proj": QLinearV230(dim, dim, bias=False, quant_mode="w8"),
                    "kv_proj": QLinearV230(dim, 2 * self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8"),
                    "o_proj": QLinearV230(dim, dim, bias=False, quant_mode="w8"),
                    "q_norm": RMSNormV230(self.head_dim),
                    "k_norm": RMSNormV230(self.head_dim),
                }
            )
            self.bwd_k_null = nn.Parameter(torch.randn(1, self.n_kv_heads, 1, self.head_dim) * 0.02)
            self.bwd_beta = nn.Parameter(torch.tensor([1.5], dtype=torch.float32))
            with torch.no_grad():
                self.bwd_xattn["o_proj"].weight.mul_(0.35)

        # v4.0.4-FINAL P1a Loop Parameters (loop_k >= 2: 0 u4, FP32 g_k=-3.0, loop_inj ~ N(0.05, 0.01)!)
        if self.loop_k >= 2:
            self.loop_h_norms = nn.ModuleList([RMSNormV230(dim) for _ in range(self.loop_k - 1)])
            self.loop_inj = nn.ParameterList(
                [nn.Parameter(torch.empty(1, 1, dim).normal_(0.05, 0.01)) for _ in range(self.loop_k - 1)]
            )
            gate_init = float(cfg.get("temporal_loop_gate_init", -3.0))
            self.loop_gate = nn.ParameterList(
                [nn.Parameter(torch.tensor([gate_init], dtype=torch.float32)) for _ in range(self.loop_k - 1)]
            )

        # v4.0.4-FINAL P1b No-FiLM64 Cross-Modal Re-Query (`+197K W8`, K/V projected ONCE outside loop!)
        if self.use_p1b_requery:
            self.req_kv_norm = RMSNormV230(dim)
            self.req_kv_proj = QLinearV230(dim, 2 * self.n_kv_heads * self.head_dim, bias=False, quant_mode="w8")
            self.req_k_norm = RMSNormV230(self.head_dim)
            # Distinct non-zero init prevents ONNX CSE `id_hits==2` aliasing! (P0-2)
            self.req_mod_v = nn.Parameter(torch.empty(1, 1, dim).normal_(0.0, 0.02))
            self.req_mod_p = nn.Parameter(torch.empty(1, 1, dim).normal_(0.0, 0.02))
            self.req_k_null = nn.Parameter(torch.randn(1, self.n_kv_heads, 1, self.head_dim) * 0.02)
            self.req_q_norm_in = RMSNormV230(dim)
            self.req_q_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
            self.req_q_norm = RMSNormV230(self.head_dim)
            self.req_o_proj = QLinearV230(dim, dim, bias=False, quant_mode="w8")
            with torch.no_grad():
                self.req_o_proj.weight.mul_(0.35)

        # Decoupled Promo Head + Local 1Hz V/A Arbiter
        self.head_promo = QLinearV230(dim, 1, bias=True, quant_mode="fp16")
        if self.use_va_arbiter:
            self.aud_1hz_head = QLinearV230(dim, 1, bias=True, quant_mode="fp16")
            self.vis_1hz_head = QLinearV230(dim, 1, bias=True, quant_mode="fp16")
            self.arbiter = nn.Sequential(
                QLinearV230(5, 64, bias=True, quant_mode="fp16"),
                nn.SiLU(),
                QLinearV230(64, 1, bias=True, quant_mode="fp16"),
            )
            with torch.no_grad():
                nn.init.normal_(self.arbiter[2].weight, mean=0.0, std=1e-3)
                self.arbiter[2].bias.zero_()

        # Decoupled Differential Boundary Head (`256->64` pre-proj -> 5-way `[p, dl1, dr1, dl3, dr3]` 320->64->3)
        self.head_bnd = nn.ModuleDict(
            {
                "pre_proj": QLinearV230(dim, 64, bias=True, quant_mode="w8"),
                "fc1": QLinearV230(320, 64, bias=True, quant_mode="w8"),
                "fc2": QLinearV230(64, 3, bias=True, quant_mode="fp16"),  # [start, end, raw_dt_end]
            }
        )

        self._diag_enabled: bool = False
        self.last_bwd_p_null: float = 0.0
        self.last_bwd_p_core_hit: float = 0.0
        self.last_loop_alphas: List[float] = []
        self.last_req_p_null: float = 0.0
        self.last_req_p_vis: float = 0.0

    def _gqa_attend_bwd(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, _, Lq, _ = q.shape
        if not torch.onnx.is_in_onnx_export() and q.is_cuda:
            k_sdpa = k.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k
            v_sdpa = v.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v
            return F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, attn_mask=attn_bias.to(q.dtype))
        if self.groups > 1:
            q_g = q.view(B, self.n_kv_heads, self.groups, Lq, self.head_dim)
            scores = torch.matmul(q_g, k.unsqueeze(2).transpose(-2, -1)) * self.scale + attn_bias.unsqueeze(2)
            return torch.matmul(F.softmax(scores, dim=-1), v.unsqueeze(2)).reshape(B, self.n_heads, Lq, self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        return torch.matmul(F.softmax(scores, dim=-1), v)

    def _run_temporal_core(
        self,
        x_in: torch.Tensor,
        m_u: torch.Tensor,
        self_bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        has_la_2s: torch.Tensor,
    ) -> torch.Tensor:
        x = x_in
        for blk in self.blocks:
            x = blk(x, m_u, self_bias, cos, sin)
        g_c, vc = torch.chunk(self.bi_conv["sc_in"](self.bi_conv["norm"](x)), 2, dim=-1)
        vc_t = (vc * m_u).transpose(1, 2)  # [B, sc_dim, 60]
        cv_l = self.bi_conv["dw_left"](F.pad(vc_t, (2, 0))).transpose(1, 2)
        cv_r = self.bi_conv["dw_right"](F.pad(vc_t, (0, 2))).transpose(1, 2)
        cv = cv_l + cv_r * has_la_2s
        x = (x + self.bi_conv["sc_out"](F.silu(g_c) * cv)) * m_u
        return self.final_norm(x) * m_u

    def _run_bwd_xattn(
        self,
        x: torch.Tensor,
        p_core_anchor: torch.Tensor,
        m_u: torch.Tensor,
        m_1hz: torch.Tensor,
        sec_pos: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        temporal_lookahead_sec: torch.Tensor,
        compute_aux_pb: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.use_bwd_xattn:
            return x, None
        B = x.shape[0]
        dtype = x.dtype
        bx = self.bwd_xattn
        qb = bx["q_proj"](bx["q_norm_in"](x)).view(B, self.max_sec, self.n_heads, self.head_dim).transpose(1, 2)
        kvb = bx["kv_proj"](bx["kv_norm_in"](x)).view(B, self.max_sec, 2, self.n_kv_heads, self.head_dim)
        kb_raw = kvb[:, :, 0].transpose(1, 2)
        vb = kvb[:, :, 1].transpose(1, 2)
        qb = apply_rope_v230(bx["q_norm"](qb), cos, sin)
        kn_exp = self.bwd_k_null.expand(B, -1, -1, -1).to(kb_raw.dtype)
        kb_norm = bx["k_norm"](torch.cat([kn_exp, kb_raw], dim=2))
        kb_sink = kb_norm[:, :, :1, :]
        kb = apply_rope_v230(kb_norm[:, :, 1:, :], cos, sin)
        vb_sink = kb_sink * 0.0
        kb_all = torch.cat([kb_sink, kb], dim=2)
        vb_all = torch.cat([vb_sink, vb], dim=2)

        delta_s = sec_pos.unsqueeze(1) - sec_pos.unsqueeze(2)  # [B, 60, 60] = k - t
        max_bwd = torch.clamp(temporal_lookahead_sec, min=0, max=self.bwd_max_sec).reshape(1, 1, 1)
        valid_bwd = (delta_s >= 1) & (delta_s <= max_bwd) & (m_1hz.unsqueeze(1) > 0.5)
        # Anti-constant-fold `bwd_beta` via runtime `p_core[:, :1]`
        s0 = p_core_anchor[:, :1]
        bb = self.bwd_beta if self.bwd_beta.dtype == dtype else self.bwd_beta.to(dtype)
        beta_dyn = (bb + (s0 - s0)).clamp(0.0, 4.0).unsqueeze(-1)  # [B, 1, 1]
        core_log = (beta_dyn * torch.log(0.05 + 0.95 * p_core_anchor.unsqueeze(1))).expand(-1, self.max_sec, -1)
        kv_bwd_bias = torch.where(valid_bwd, core_log, torch.full_like(core_log, -1e4))
        sink_zero = torch.zeros((B, self.max_sec, 1), device=x.device, dtype=dtype)
        bwd_bias = torch.cat([sink_zero, kv_bwd_bias], dim=2).unsqueeze(1)

        bwd_ctx = self._gqa_attend_bwd(qb, kb_all, vb_all, bwd_bias).transpose(1, 2).reshape(B, self.max_sec, self.dim)
        x_bnd = (x + bx["o_proj"](bwd_ctx)) * m_u

        # P0-3: Independent FP32 differentiable `[B, 60, 61]` aux matmul with `p_core.detach()` INSIDE `bwd_bias_aux`!
        # Guarantees ZERO gradient leakage into `head_core` and ZERO export graph pollution!
        pb_aux: Optional[torch.Tensor] = None
        if compute_aux_pb and (not torch.onnx.is_in_onnx_export()):
            p_core_det = p_core_anchor.detach().float()
            beta_aux = self.bwd_beta.float().clamp(0.0, 4.0).view(1, 1, 1)
            core_log_aux = (beta_aux * torch.log(0.05 + 0.95 * p_core_det.unsqueeze(1))).expand(-1, self.max_sec, -1)
            kv_bias_aux = torch.where(valid_bwd, core_log_aux, torch.full_like(core_log_aux, -1e4))
            sink_zero_f = torch.zeros((B, self.max_sec, 1), device=x.device, dtype=torch.float32)
            bwd_bias_aux = torch.cat([sink_zero_f, kv_bias_aux], dim=2).unsqueeze(1)
            qb_g = qb.float().view(B, self.n_kv_heads, self.groups, self.max_sec, self.head_dim)
            sc_aux = torch.matmul(qb_g, kb_all.float().unsqueeze(2).transpose(-2, -1)) * self.scale + bwd_bias_aux.unsqueeze(2)
            pb_aux = F.softmax(sc_aux, dim=-1).mean(dim=(1, 2))  # [B, 60, 61]

        if (not torch.onnx.is_in_onnx_export()) and self._diag_enabled:
            with torch.no_grad():
                m_f = (m_1hz > 0.5).float()
                dm = m_f.sum().clamp(min=1.0)
                if pb_aux is not None:
                    pb_d = pb_aux.detach()
                else:
                    qb_g_d = qb.detach().float().view(B, self.n_kv_heads, self.groups, self.max_sec, self.head_dim)
                    sc_b = torch.matmul(qb_g_d, kb_all.detach().float().unsqueeze(2).transpose(-2, -1)) * self.scale + bwd_bias.float().unsqueeze(2)
                    pb_d = F.softmax(sc_b, dim=-1).mean(dim=(1, 2))
                self.last_bwd_p_null = float((pb_d[:, :, 0] * m_f).sum().item() / dm.item())
                self.last_bwd_p_core_hit = float(((pb_d[:, :, 1:] * p_core_anchor.detach().float().unsqueeze(1)).sum(dim=-1) * m_f).sum().item() / dm.item())
        return x_bnd, pb_aux

    def _predict_promo_and_bnd(
        self,
        h_state: torch.Tensor,
        m_u: torch.Tensor,
        m_1hz: torch.Tensor,
        has_la_1s: torch.Tensor,
        use_arb: bool,
        logit_a_1hz: torch.Tensor,
        logit_v_1hz: torch.Tensor,
        vis_pres: torch.Tensor,
        aud_pres: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = h_state.dtype
        logit_promo_raw = self.head_promo(h_state).squeeze(-1) * m_1hz
        if use_arb:
            arb_in = torch.stack([logit_promo_raw, logit_a_1hz, logit_v_1hz, vis_pres, aud_pres], dim=-1)
            delta_arb = 2.0 * torch.tanh(self.arbiter(arb_in).squeeze(-1)) * m_1hz
            logit_promo_t = (logit_promo_raw + delta_arb) * m_1hz
        else:
            logit_promo_t = logit_promo_raw

        p = self.head_bnd["pre_proj"](h_state) * m_u  # [B, 60, 64]
        pm = p * m_u
        m_l1 = F.pad(m_u[:, :-1, :], (0, 0, 1, 0))
        p_l1 = F.pad(pm[:, :-1, :], (0, 0, 1, 0))
        d_l1 = (p - p_l1) * m_l1 * m_u
        m_r1 = F.pad(m_u[:, 1:, :], (0, 0, 0, 1))
        p_r1 = F.pad(pm[:, 1:, :], (0, 0, 0, 1))
        d_r1 = (p_r1 - p) * m_r1 * m_u * has_la_1s

        m_l2 = F.pad(m_u[:, :-2, :], (0, 0, 2, 0))
        p_l2 = F.pad(pm[:, :-2, :], (0, 0, 2, 0))
        m_l3 = F.pad(m_u[:, :-3, :], (0, 0, 3, 0))
        p_l3 = F.pad(pm[:, :-3, :], (0, 0, 3, 0))
        cnt_l3 = m_l1 + m_l2 + m_l3
        prev3 = (p_l1 + p_l2 + p_l3) / cnt_l3.clamp(min=1.0)
        d_l3 = (p - prev3) * (cnt_l3 > 0.5).to(dtype) * m_u

        m_r2 = F.pad(m_u[:, 2:, :], (0, 0, 0, 2))
        p_r2 = F.pad(pm[:, 2:, :], (0, 0, 0, 2))
        m_r3 = F.pad(m_u[:, 3:, :], (0, 0, 0, 3))
        p_r3 = F.pad(pm[:, 3:, :], (0, 0, 0, 3))
        cnt_r3 = m_r1 + m_r2 + m_r3
        next3 = (p_r1 + p_r2 + p_r3) / cnt_r3.clamp(min=1.0)
        d_r3 = (next3 - p) * (cnt_r3 > 0.5).to(dtype) * m_u * has_la_1s

        bnd_in = torch.cat([p, d_l1, d_r1, d_l3, d_r3], dim=-1)  # [B, 60, 320]
        bnd3 = self.head_bnd["fc2"](F.silu(self.head_bnd["fc1"](bnd_in))) * m_u  # [B, 60, 3]
        logit_start_t = bnd3[:, :, 0]
        logit_end_t = bnd3[:, :, 1]
        dt_end_t = 0.5 * torch.tanh(bnd3[:, :, 2]) * m_1hz
        return logit_promo_t, logit_start_t, logit_end_t, dt_end_t

    def forward(
        self,
        h_fused: torch.Tensor,
        q_mask: torch.Tensor,
        q_pos_ids: torch.Tensor,
        q_aud: Optional[torch.Tensor] = None,
        vis_tok: Optional[torch.Tensor] = None,
        vis_mask: Optional[torch.Tensor] = None,
        vis_pos: Optional[torch.Tensor] = None,
        pros_tok: Optional[torch.Tensor] = None,
        pros_mask: Optional[torch.Tensor] = None,
        pros_pos: Optional[torch.Tensor] = None,
        lookahead_ticks: Optional[torch.Tensor] = None,
        temporal_lookahead_sec: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        dtype = h_fused.dtype
        B = h_fused.shape[0]
        if lookahead_ticks is None:
            lookahead_ticks = torch.tensor([600], dtype=torch.long, device=h_fused.device)
        if temporal_lookahead_sec is None:
            temporal_lookahead_sec = torch.tensor([self.default_lookahead_sec], dtype=torch.long, device=h_fused.device)

        # 1. Centered Intra-Second Slope Pooling (zero `Mod` op; counts==1 -> exact slope=0.0!)
        q_sec_abs = torch.div(q_pos_ids, self.tick_hz, rounding_mode="trunc")
        q_sec0 = q_sec_abs[:, :1]  # [B, 1]
        q_sec = q_sec_abs - q_sec0  # [B, Lq] in 0..59
        q_frac = (q_pos_ids - q_sec_abs * self.tick_hz).to(dtype) / float(self.tick_hz)  # [B, Lq] in [0, 1)
        hit = (q_sec.unsqueeze(1) == self.sec_grid.view(1, self.max_sec, 1)).to(dtype) * q_mask.to(dtype).unsqueeze(1)
        counts = hit.sum(dim=-1, keepdim=True)  # [B, 60, 1]
        m_1hz = (counts.squeeze(-1) > 0.5).to(dtype)  # [B, 60]
        m_u = m_1hz.unsqueeze(-1)
        c_safe = counts.clamp(min=1.0)
        mean_1hz = torch.bmm(hit, h_fused) / c_safe
        frac_mean = torch.bmm(hit, q_frac.unsqueeze(-1)) / c_safe
        u = q_frac.unsqueeze(1) - frac_mean
        u_hit = hit * u
        u_var = (u_hit * u).sum(dim=-1, keepdim=True).clamp(min=1e-4)
        slope_1hz = (torch.bmm(u_hit, h_fused) / u_var) * (counts > 1.5).to(dtype)
        slope_1hz = slope_1hz.clamp(-10.0, 10.0)
        x_in = self.slope_proj(torch.cat([mean_1hz, slope_1hz], dim=-1)) * m_u

        # 2. Precompute 1Hz self-attn mask, RoPE, and lookahead gates
        sec_pos = self.sec_grid.unsqueeze(0).expand(B, -1)  # [B, 60]
        t_la = temporal_lookahead_sec.reshape(1, 1, 1)
        self_valid = (sec_pos.unsqueeze(1) <= (sec_pos.unsqueeze(2) + t_la)) & (m_1hz.unsqueeze(1) > 0.5)
        self_bias = torch.where(
            self_valid, torch.zeros_like(self_valid, dtype=dtype), torch.full_like(self_valid, -1e4, dtype=dtype)
        ).unsqueeze(1)
        cos, sin = inline_rope_cos_sin(sec_pos, self.rope_inv_freq, dtype)
        has_la_2s = (temporal_lookahead_sec >= 2).to(dtype).reshape(1, 1, 1)
        has_la_1s = (temporal_lookahead_sec >= 1).to(dtype).reshape(1, 1, 1)

        # 3. Pass 0 (k=0): Identical to v4.0.3 / Arm A! Locks `head_core` contract (eta=0.0)!
        x_0 = self._run_temporal_core(x_in, m_u, self_bias, cos, sin, has_la_2s)
        logit_core_t = self.head_core(x_0).squeeze(-1) * m_1hz  # [B, 60]
        p_core_0 = torch.sigmoid(logit_core_t) * m_1hz
        h_0, pb_aux = self._run_bwd_xattn(
            x_0, p_core_0, m_u, m_1hz, sec_pos, cos, sin, temporal_lookahead_sec,
            compute_aux_pb=bool(return_aux),
        )

        # Precompute Local 1Hz V/A Arbiter inputs ONCE (shared cleanly across Pass 0 aux & final Pass K-1!)
        logit_a_1hz = torch.zeros_like(logit_core_t)
        logit_v_1hz = torch.zeros_like(logit_core_t)
        vis_pres = torch.zeros_like(m_1hz)
        aud_pres = torch.zeros_like(m_1hz)
        use_arb = bool(self.use_va_arbiter and q_aud is not None and vis_tok is not None and vis_mask is not None and vis_pos is not None)
        if use_arb:
            aud_1hz_h = torch.bmm(hit, q_aud) / c_safe
            aud_pres = (aud_1hz_h.abs().sum(dim=-1) > 1e-6).to(dtype) * m_1hz
            v_sec = torch.div(vis_pos, self.tick_hz, rounding_mode="trunc") - q_sec0  # [B, Sv]
            v_dist = sec_pos.unsqueeze(2) - v_sec.unsqueeze(1)  # [B, 60, Sv] = t - v_sec
            v_la_sec = torch.div(torch.clamp(lookahead_ticks, min=0, max=600), self.tick_hz, rounding_mode="trunc").reshape(1, 1, 1)
            v_valid = (v_dist >= -v_la_sec) & (v_dist <= 10) & (vis_mask.unsqueeze(1) > 0.5)
            w_v = torch.clamp(1.0 - v_dist.abs().to(dtype) / 12.0, min=0.1) * v_valid.to(dtype)
            w_v_sum = w_v.sum(dim=-1, keepdim=True)
            vis_1hz_h = torch.bmm(w_v, vis_tok) / w_v_sum.clamp(min=1e-6)
            vis_pres = (w_v_sum.squeeze(-1) > 0.05).to(dtype) * m_1hz
            logit_a_1hz = self.aud_1hz_head(aud_1hz_h).squeeze(-1) * aud_pres
            logit_v_1hz = self.vis_1hz_head(vis_1hz_h).squeeze(-1) * vis_pres

        # 4. Optional Static Python-Unrolled Temporal Refinement Loop (`k = 1 .. K-1`, 0 ONNX Loop/If ops!)
        h_cur = h_0
        k0_aux: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self.loop_k >= 2:
            if return_aux and (not torch.onnx.is_in_onnx_export()):
                k0_aux = self._predict_promo_and_bnd(
                    h_0, m_u, m_1hz, has_la_1s, use_arb, logit_a_1hz, logit_v_1hz, vis_pres, aud_pres
                )

            # P1b: Project Vis+Pros K/V ONCE outside the loop with strict causal tick upper & lookback lower bounds!
            req_ready = bool(
                self.use_p1b_requery
                and vis_tok is not None
                and vis_mask is not None
                and vis_pos is not None
                and pros_tok is not None
                and pros_mask is not None
                and pros_pos is not None
            )
            if req_ready:
                ev = self.req_mod_v if self.req_mod_v.dtype == dtype else self.req_mod_v.to(dtype)
                ep = self.req_mod_p if self.req_mod_p.dtype == dtype else self.req_mod_p.to(dtype)
                ctx_v = (vis_tok + ev) * vis_mask.to(dtype).unsqueeze(-1)
                ctx_p = (pros_tok + ep) * pros_mask.to(dtype).unsqueeze(-1)
                ctx_vp = torch.cat([ctx_v, ctx_p], dim=1)
                vp_pos = torch.cat([vis_pos, pros_pos], dim=1)
                kv_req = self.req_kv_proj(self.req_kv_norm(ctx_vp)).view(B, -1, 2, self.n_kv_heads, self.head_dim)
                k_req_raw = kv_req[:, :, 0].transpose(1, 2)
                v_req = kv_req[:, :, 1].transpose(1, 2)
                kn_req = self.req_k_null.expand(B, -1, -1, -1).to(k_req_raw.dtype)
                k_req_norm = self.req_k_norm(torch.cat([kn_req, k_req_raw], dim=2))
                k_req_sink = k_req_norm[:, :, :1, :]
                kv_req_cos, kv_req_sin = inline_rope_cos_sin(vp_pos, self.req_rope_inv_freq, dtype)
                k_req = apply_rope_v230(k_req_norm[:, :, 1:, :], kv_req_cos, kv_req_sin)
                v_req_sink = k_req_sink * 0.0
                k_req_all = torch.cat([k_req_sink, k_req], dim=2)
                v_req_all = torch.cat([v_req_sink, v_req], dim=2)

                # Exact P0-9 bounds: upper <= (q_sec0 + sec_pos + 1)*50 - 1 + la_t; lower >= (q_sec0 + sec_pos)*50 - lookback
                la_t = lookahead_ticks.reshape(1, 1, 1)
                q_tick_lo = (q_sec0 + sec_pos) * self.tick_hz
                q_tick_hi = (q_sec0 + sec_pos + 1) * self.tick_hz - 1
                q_tick_mid = q_tick_lo + (self.tick_hz // 2)
                q_req_cos, q_req_sin = inline_rope_cos_sin(q_tick_mid, self.req_rope_inv_freq, dtype)

                req_vis_valid = (
                    (vis_pos.unsqueeze(1) <= (q_tick_hi.unsqueeze(2) + la_t))
                    & (vis_pos.unsqueeze(1) >= (q_tick_lo.unsqueeze(2) - self.vis_lookback_ticks))
                    & (vis_mask.unsqueeze(1) > 0.5)
                )
                req_pros_valid = (
                    (pros_pos.unsqueeze(1) <= (q_tick_hi.unsqueeze(2) + la_t))
                    & (pros_pos.unsqueeze(1) >= (q_tick_lo.unsqueeze(2) - self.pros_lookback_ticks))
                    & (pros_mask.unsqueeze(1) > 0.5)
                )
                req_valid = torch.cat([req_vis_valid, req_pros_valid], dim=2)
                req_sink_zero = torch.zeros((B, self.max_sec, 1), device=h_fused.device, dtype=dtype)
                req_kv_bias = torch.where(
                    req_valid, torch.zeros_like(req_valid, dtype=dtype), torch.full_like(req_valid, -1e4, dtype=dtype)
                )
                req_bias = torch.cat([req_sink_zero, req_kv_bias], dim=2).unsqueeze(1)
                # Exact `[B, 1, 1]` has_kv covering BOTH vis and pros (P0-2 & P0-9!)
                has_kv = ((vis_mask.sum(dim=1) + pros_mask.sum(dim=1)) > 0.5).to(dtype).view(B, 1, 1)
                n_vis_req = int(vis_tok.shape[1])

            alphas_diag: List[float] = []
            s0_f = p_core_0[:, :1].float()  # [B, 1] for anti-constant-fold
            for k_idx in range(1, self.loop_k):
                inj_k = self.loop_inj[k_idx - 1]
                inj_k_t = inj_k if inj_k.dtype == dtype else inj_k.to(dtype)
                u_k = (x_in + inj_k_t * self.loop_h_norms[k_idx - 1](h_cur)) * m_u
                x_k = self._run_temporal_core(u_k, m_u, self_bias, cos, sin, has_la_2s)
                x_bk, _ = self._run_bwd_xattn(
                    x_k, p_core_0, m_u, m_1hz, sec_pos, cos, sin, temporal_lookahead_sec,
                    compute_aux_pb=False,
                )
                if req_ready:
                    q_req = self.req_q_proj(self.req_q_norm_in(x_bk)).view(B, self.max_sec, self.n_heads, self.head_dim).transpose(1, 2)
                    q_req = apply_rope_v230(self.req_q_norm(q_req), q_req_cos, q_req_sin)
                    c_k = self._gqa_attend_bwd(q_req, k_req_all, v_req_all, req_bias).transpose(1, 2).reshape(B, self.max_sec, self.dim)
                    y_k = (x_bk + self.req_o_proj(c_k) * has_kv) * m_u
                    if (not torch.onnx.is_in_onnx_export()) and self._diag_enabled:
                        with torch.no_grad():
                            m_f = (m_1hz > 0.5).float()
                            dm = m_f.sum().clamp(min=1.0)
                            qr_g = q_req.detach().float().view(B, self.n_kv_heads, self.groups, self.max_sec, self.head_dim)
                            sc_r = torch.matmul(qr_g, k_req_all.detach().float().unsqueeze(2).transpose(-2, -1)) * self.scale + req_bias.float().unsqueeze(2)
                            pr_d = F.softmax(sc_r, dim=-1).mean(dim=(1, 2))
                            self.last_req_p_null = float((pr_d[:, :, 0] * m_f).sum().item() / dm.item())
                            self.last_req_p_vis = float((pr_d[:, :, 1 : 1 + n_vis_req].sum(dim=-1) * m_f).sum().item() / dm.item())
                else:
                    y_k = x_bk

                # P0-1 & P0-2: FP32 exact `[B, 1, 1]` broadcast, anti-constant-fold (add BEFORE unsqueeze so ONNX never folds Reshape!), NO clamp_[0,4]!
                g_k = self.loop_gate[k_idx - 1]
                gk = g_k if g_k.dtype == torch.float32 else g_k.float()
                alpha_k = 0.5 * torch.sigmoid((gk + (s0_f - s0_f)).unsqueeze(-1))
                h_cur = (h_cur.float() + alpha_k * (y_k.float() - h_cur.float())).to(dtype) * m_u
                if not torch.onnx.is_in_onnx_export():
                    alphas_diag.append(float(alpha_k.detach().mean().item()))
            if not torch.onnx.is_in_onnx_export():
                self.last_loop_alphas = alphas_diag

        # 5. Final Decoupled Promo + Boundary Heads on `h_{K-1}`
        logit_promo_t, logit_start_t, logit_end_t, dt_end_t = self._predict_promo_and_bnd(
            h_cur, m_u, m_1hz, has_la_1s, use_arb, logit_a_1hz, logit_v_1hz, vis_pres, aud_pres
        )

        if return_aux:
            aux_dict: Dict[str, Any] = {
                "logit_a_1hz": logit_a_1hz,
                "logit_v_1hz": logit_v_1hz,
                "vis_1hz_pres": vis_pres,
            }
            if pb_aux is not None:
                aux_dict["bwd_pb_aux"] = pb_aux
            if k0_aux is not None:
                aux_dict["logit_promo_k0"] = k0_aux[0]
                aux_dict["logit_start_k0"] = k0_aux[1]
                aux_dict["logit_end_k0"] = k0_aux[2]
                aux_dict["dt_end_k0"] = k0_aux[3]
            return logit_promo_t, logit_core_t, logit_start_t, logit_end_t, dt_end_t, m_1hz, aux_dict
        return logit_promo_t, logit_core_t, logit_start_t, logit_end_t, dt_end_t, m_1hz


# ---------------------------------------------------------------------------
# 5. Complete MeguvizCAC-Omni v4.0 Pack-1 Model (With 0-Byte `train_aux_*`)
# ---------------------------------------------------------------------------

class MeguvizOmniV400Model(nn.Module):
    """Complete Pack-1 Omni-AV Plugin Model (`14.7M` deployable params, `<= 12.0 MiB` ZIP)."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, use_bn: bool = True):
        super().__init__()
        self.cfg = dict(V400_OMNI_ARCH if cfg is None else cfg)
        self.arch = str(self.cfg["arch_name"])
        dim = int(self.cfg["dim"])

        self.audio = AudioBranchV400(self.cfg)
        self.vision = VisionBranchV400(self.cfg, use_bn=use_bn)
        self.prosody = ProsodyEncoderV400(
            in_dim=int(self.cfg["prosody_in_dim"]),
            hidden=int(self.cfg["prosody_hidden"]),
            out_dim=dim,
        )
        self.fusion = PrismOmniFusion4LV400(self.cfg)
        self.temporal = TemporalBoundaryHead60sV400(self.cfg)

        # Training-only distillation & auxiliary supervision heads (`train_aux_*` -> 0 deployed bytes in MGVZ12!)
        self.train_aux_aud_sem_proj = nn.Linear(dim, 512, bias=True)      # Qwen3-ASR AuT 512-d PCA target
        self.train_aux_vis_dense_proj = nn.Linear(dim, 1152, bias=True)   # SigLIP 2 so400m dense patch target
        self.train_aux_vis_region_proj = nn.Linear(dim, 1152, bias=True)  # SigLIP 2 so400m 4-region target
        vis_nq = int(self.cfg["vision_n_queries"])
        self.train_aux_vis_promo_head = nn.Sequential(
            RMSNormV230(vis_nq * dim),
            nn.Dropout(0.20),
            nn.Linear(vis_nq * dim, 1, bias=True),
        )

    @torch.no_grad()
    def fuse_bn_inplace(self) -> int:
        return self.vision.fuse_bn_inplace()

    def set_cross_diag_enabled(self, enabled: bool) -> None:
        self.fusion.set_cross_diag_enabled(enabled)
        self.temporal._diag_enabled = bool(enabled)

    def get_cross_diag(self) -> Dict[str, Dict[str, float]]:
        out = self.fusion.get_cross_diag()
        if self.temporal.use_bwd_xattn:
            out["bwd_xattn"] = {
                "p_null": round(float(self.temporal.last_bwd_p_null), 5),
                "p_core_hit": round(float(self.temporal.last_bwd_p_core_hit), 5),
                "beta": round(float(self.temporal.bwd_beta.detach().float().item()), 4),
            }
        if self.temporal.loop_k >= 2:
            loop_d: Dict[str, float] = {
                f"alpha_k{i + 1}": round(float(0.5 * torch.sigmoid(g.detach().float()).item()), 5)
                for i, g in enumerate(self.temporal.loop_gate)
            }
            for i, inj in enumerate(self.temporal.loop_inj):
                loop_d[f"inj_abs_k{i + 1}"] = round(float(inj.detach().float().abs().mean().item()), 5)
            if self.temporal.use_p1b_requery:
                loop_d["req_p_null"] = round(float(self.temporal.last_req_p_null), 5)
                loop_d["req_p_vis"] = round(float(self.temporal.last_req_p_vis), 5)
            out["temporal_loop"] = loop_d
        return out

    def predict_vis_aux_logits(self, vis_q4: torch.Tensor) -> torch.Tensor:
        """Predict per-frame visual sponsor logit from concatenated 4-query slots (`[B, Nf, 4, D] -> [B, Nf]`)."""
        return self.train_aux_vis_promo_head(vis_q4.reshape(*vis_q4.shape[:-2], -1)).squeeze(-1)

    def forward_audio(
        self,
        mel: torch.Tensor,
        mel_mask: torch.Tensor,
        aud_pos_ids: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.audio(mel, mel_mask, aud_pos_ids)
        if return_aux:
            out["pred_aud_sem512"] = self.train_aux_aud_sem_proj(out["h_12p5"])
        return out

    def forward_vision(
        self,
        images: torch.Tensor,
        coords_2d: torch.Tensor,
        res_tier_id: torch.Tensor,
        vis_mask: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        q4, feat_map = self.vision(images, coords_2d, res_tier_id, vis_mask, return_dense=return_aux)
        out: Dict[str, torch.Tensor] = {"vis_q4": q4}
        if return_aux and feat_map is not None:
            B, C, Hf, Wf = feat_map.shape
            dense_tok = feat_map.flatten(2).transpose(1, 2)  # [B, Hf*Wf, 256]
            out["pred_vis_dense"] = self.train_aux_vis_dense_proj(dense_tok)
            out["pred_vis_regions"] = self.train_aux_vis_region_proj(q4)
            out["feat_hw"] = torch.tensor([Hf, Wf], device=images.device)
        return out

    def forward_fusion_temporal(
        self,
        q_aud: torch.Tensor,
        q_aud_mask: torch.Tensor,
        q_aud_pos: torch.Tensor,
        vis_tok: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_pos: torch.Tensor,
        pros_feat: torch.Tensor,
        pros_mask: torch.Tensor,
        pros_pos: torch.Tensor,
        lookahead_ticks: Optional[torch.Tensor] = None,
        temporal_lookahead_sec: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        pros_tok = self.prosody(pros_feat, pros_mask)
        h_fused = self.fusion(
            q_aud, q_aud_mask, q_aud_pos, vis_tok, vis_mask, vis_pos, pros_tok, pros_mask, pros_pos,
            lookahead_ticks=lookahead_ticks,
        )
        t_out = self.temporal(
            h_fused, q_aud_mask, q_aud_pos,
            q_aud=q_aud, vis_tok=vis_tok, vis_mask=vis_mask, vis_pos=vis_pos,
            pros_tok=pros_tok, pros_mask=pros_mask, pros_pos=pros_pos,
            lookahead_ticks=lookahead_ticks,
            temporal_lookahead_sec=temporal_lookahead_sec,
            return_aux=return_aux,
        )
        res = {
            "h_fused": h_fused,
            "logit_promo_t": t_out[0],
            "logit_core_t": t_out[1],
            "logit_start_t": t_out[2],
            "logit_end_t": t_out[3],
            "dt_end_t": t_out[4],
            "mask_1hz": t_out[5],
        }
        if return_aux:
            aux_d = t_out[6]
            res.update(aux_d)
        return res

    def forward(
        self,
        mel: torch.Tensor,
        mel_mask: torch.Tensor,
        aud_pos_ids: torch.Tensor,
        q_aud_pos: torch.Tensor,
        vis_images: torch.Tensor,
        vis_coords_2d: torch.Tensor,
        vis_res_tier_id: torch.Tensor,
        vis_frame_mask: torch.Tensor,
        vis_frame_pos: torch.Tensor,
        pros_feat: torch.Tensor,
        pros_mask: torch.Tensor,
        pros_pos: torch.Tensor,
        lookahead_ticks: Optional[torch.Tensor] = None,
        temporal_lookahead_sec: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """End-to-end forward over a batch of B 60s windows (`vis_images: [B, N_f, 3, H, W]`)."""
        B, Nf, C, H, W = vis_images.shape
        aud_out = self.forward_audio(mel, mel_mask, aud_pos_ids, return_aux=False)

        v_flat = vis_images.reshape(B * Nf, C, H, W)
        c_flat = vis_coords_2d.reshape(B * Nf, -1, 2)
        r_flat = vis_res_tier_id.reshape(B * Nf)
        m_flat = vis_frame_mask.reshape(B * Nf)
        q4, _ = self.vision(v_flat, c_flat, r_flat, m_flat, return_dense=False)  # [B*Nf, 4, D]
        n_q = q4.shape[1]
        vis_tok = q4.reshape(B, Nf * n_q, self.cfg["dim"])
        vis_tok_mask = vis_frame_mask.unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)
        vis_tok_pos = vis_frame_pos.unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)

        ft = self.forward_fusion_temporal(
            aud_out["q_aud"],
            aud_out["q_mask"],
            q_aud_pos,
            vis_tok,
            vis_tok_mask,
            vis_tok_pos,
            pros_feat,
            pros_mask,
            pros_pos,
            lookahead_ticks=lookahead_ticks,
            temporal_lookahead_sec=temporal_lookahead_sec,
            return_aux=return_aux,
        )
        ft["vad_logits"] = aud_out["vad_logits"]
        ft["vad_probs"] = aud_out["vad_probs"]
        return ft


# ---------------------------------------------------------------------------
# 6. Modular 3-Skeleton Pure-FP32 Opset-17 ONNX Exporter & Pack-1 ZIP Builder
# ---------------------------------------------------------------------------

class _V400VisionExportWrapper(nn.Module):
    def __init__(self, model: MeguvizOmniV400Model):
        super().__init__()
        self.vision = model.vision

    def forward(
        self,
        images: torch.Tensor,
        coords_2d: torch.Tensor,
        res_tier_id: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        q4, _ = self.vision(images, coords_2d, res_tier_id, vis_mask, return_dense=False)
        return q4


class _V400AudioExportWrapper(nn.Module):
    def __init__(self, model: MeguvizOmniV400Model):
        super().__init__()
        self.audio = model.audio

    def forward(
        self,
        mel: torch.Tensor,
        mel_mask: torch.Tensor,
        aud_pos_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.audio(mel, mel_mask, aud_pos_ids)
        return out["q_aud"], out["q_mask"], out["vad_probs"]


class _V400FusionTemporalExportWrapper(nn.Module):
    def __init__(self, model: MeguvizOmniV400Model):
        super().__init__()
        self.prosody = model.prosody
        self.fusion = model.fusion
        self.temporal = model.temporal

    def forward(
        self,
        q_aud: torch.Tensor,
        q_aud_mask: torch.Tensor,
        q_aud_pos: torch.Tensor,
        vis_tok: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_pos: torch.Tensor,
        pros_feat: torch.Tensor,
        pros_mask: torch.Tensor,
        pros_pos: torch.Tensor,
        lookahead_ticks: torch.Tensor,
        temporal_lookahead_sec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pros_tok = self.prosody(pros_feat, pros_mask)
        h_fused = self.fusion(
            q_aud, q_aud_mask, q_aud_pos, vis_tok, vis_mask, vis_pos, pros_tok, pros_mask, pros_pos,
            lookahead_ticks=lookahead_ticks,
        )
        return self.temporal(
            h_fused, q_aud_mask, q_aud_pos,
            q_aud=q_aud, vis_tok=vis_tok, vis_mask=vis_mask, vis_pos=vis_pos,
            pros_tok=pros_tok, pros_mask=pros_mask, pros_pos=pros_pos,
            lookahead_ticks=lookahead_ticks,
            temporal_lookahead_sec=temporal_lookahead_sec,
            return_aux=False,
        )


def export_v400_av_plugin_bundle(
    model: MeguvizOmniV400Model,
    out_dir: Path,
    manifest: Optional[Dict[str, Any]] = None,
    tensor_codec_overrides: Optional[Dict[str, str]] = None,
    plan_name: str = "av_105_u4",
    max_zip_mib: float = MAX_AV_PLUGIN_ZIP_MIB,
    verify_rehydrate: bool = True,
) -> Dict[str, Any]:
    """Export Pack-1 Omni-AV plugin: 1 MGVZ12 + 3 Opset-17 skeletons + bind map + manifest + DEFLATE-9 ZIP."""
    import copy

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Deepcopy so caller's training/GPU model is NEVER mutated in-place
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    set_v230_qat_mode(model_cpu, False)
    model_cpu.fuse_bn_inplace()

    if tensor_codec_overrides is None:
        plans = dict(build_v400_lardo_plans(model_cpu))
        tensor_codec_overrides = plans[plan_name]

    # 1. Pack & roundtrip-load exact MGVZ12 deployed weights BEFORE ONNX export
    mgvz_path = out_dir / "bundle_v12_omni_av.mgvz"
    pack_rep = pack_mgvz12_bundle(model_cpu, mgvz_path, tensor_codec_overrides=tensor_codec_overrides, gs=64)
    _, mgvz_sd = unpack_mgvz12_state_dict(mgvz_path)
    cur_sd = model_cpu.state_dict()
    for k, v in mgvz_sd.items():
        if k in cur_sd:
            cur_sd[k].copy_(v)

    # 2. Export 3 Modular Pure-FP32 Opset-17 ONNX Graphs (dynamo=False)
    vis_full = out_dir / "v400_vision_fp32.onnx"
    aud_full = out_dir / "v400_audio_fp32.onnx"
    ft_full = out_dir / "v400_fusion_temporal_fp32.onnx"
    vis_skel = out_dir / "v400_vision_fp32.skel.onnx"
    aud_skel = out_dir / "v400_audio_fp32.skel.onnx"
    ft_skel = out_dir / "v400_fusion_temporal_fp32.skel.onnx"

    dim = int(model_cpu.cfg["dim"])
    with torch.no_grad():
        # 2a. Vision graph (trace on Tier-V0 160x90 -> Hf=3, Wf=5; dynamic H/W works for 256x144 too!)
        v_wrap = _V400VisionExportWrapper(model_cpu).eval()
        v_img = torch.randn(2, 3, 90, 160, dtype=torch.float32)
        v_crd = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(2, -1, -1).contiguous()
        v_tier = torch.zeros(2, dtype=torch.long)
        v_msk = torch.ones(2, dtype=torch.float32)
        torch.onnx.export(
            v_wrap,
            (v_img, v_crd, v_tier, v_msk),
            str(vis_full),
            opset_version=17,
            input_names=["images", "coords_2d", "res_tier_id", "vis_mask"],
            output_names=["vis_q4"],
            dynamic_axes={
                "images": {0: "Bv", 2: "H", 3: "W"},
                "coords_2d": {0: "Bv", 1: "S"},
                "res_tier_id": {0: "Bv"},
                "vis_mask": {0: "Bv"},
                "vis_q4": {0: "Bv"},
            },
            do_constant_folding=True,
            dynamo=False,
        )

        # 2b. Audio graph (trace at T_mel=1024 -> T_12p5=128; branchless pad verified at T_12p5=125 & 128!)
        a_wrap = _V400AudioExportWrapper(model_cpu).eval()
        a_mel = torch.randn(1, 1024, int(model_cpu.cfg["n_mels"]), dtype=torch.float32)
        a_msk = torch.ones(1, 1024, dtype=torch.float32)
        a_pos = (torch.arange(128, dtype=torch.long) * 4).unsqueeze(0)
        torch.onnx.export(
            a_wrap,
            (a_mel, a_msk, a_pos),
            str(aud_full),
            opset_version=17,
            input_names=["mel", "mel_mask", "aud_pos_ids"],
            output_names=["q_aud", "q_mask", "vad_probs"],
            dynamic_axes={
                "mel": {0: "B", 1: "T_mel"},
                "mel_mask": {0: "B", 1: "T_mel"},
                "aud_pos_ids": {0: "B", 1: "T_12p5"},
                "q_aud": {0: "B", 1: "T_q"},
                "q_mask": {0: "B", 1: "T_q"},
                "vad_probs": {0: "B", 1: "T_12p5"},
            },
            do_constant_folding=True,
            dynamo=False,
        )

        # 2c. Fusion + Temporal graph (v4.0.2: 11 inputs incl. dual lookahead scalars, 6 outputs incl. core & dt_end!)
        ft_wrap = _V400FusionTemporalExportWrapper(model_cpu).eval()
        q_aud = torch.randn(1, 64, dim, dtype=torch.float32)
        q_msk = torch.ones(1, 64, dtype=torch.float32)
        q_pos = (torch.arange(64, dtype=torch.long) * 8).unsqueeze(0)
        v_tok = torch.randn(1, 16, dim, dtype=torch.float32)
        vt_msk = torch.ones(1, 16, dtype=torch.float32)
        vt_pos = (torch.arange(16, dtype=torch.long) * 25).unsqueeze(0)
        p_feat = torch.randn(1, 20, int(model_cpu.cfg["prosody_in_dim"]), dtype=torch.float32)
        p_msk = torch.ones(1, 20, dtype=torch.float32)
        p_pos = ((torch.arange(20, dtype=torch.long) + 1) * 25).unsqueeze(0)
        la_ticks = torch.tensor([int(model_cpu.cfg.get("fusion_lookahead_ticks", 600))], dtype=torch.long)
        t_la_sec = torch.tensor([int(model_cpu.cfg.get("temporal_lookahead_sec", 60))], dtype=torch.long)
        torch.onnx.export(
            ft_wrap,
            (q_aud, q_msk, q_pos, v_tok, vt_msk, vt_pos, p_feat, p_msk, p_pos, la_ticks, t_la_sec),
            str(ft_full),
            opset_version=17,
            input_names=[
                "q_aud", "q_aud_mask", "q_aud_pos",
                "vis_tok", "vis_mask", "vis_pos",
                "pros_feat", "pros_mask", "pros_pos",
                "lookahead_ticks", "temporal_lookahead_sec",
            ],
            output_names=["logit_promo_t", "logit_core_t", "logit_start_t", "logit_end_t", "dt_end_t", "mask_1hz"],
            dynamic_axes={
                "q_aud": {0: "B", 1: "T_q"},
                "q_aud_mask": {0: "B", 1: "T_q"},
                "q_aud_pos": {0: "B", 1: "T_q"},
                "vis_tok": {0: "B", 1: "S_v"},
                "vis_mask": {0: "B", 1: "S_v"},
                "vis_pos": {0: "B", 1: "S_v"},
                "pros_feat": {0: "B", 1: "S_p"},
                "pros_mask": {0: "B", 1: "S_p"},
                "pros_pos": {0: "B", 1: "S_p"},
                "logit_promo_t": {0: "B"},
                "logit_core_t": {0: "B"},
                "logit_start_t": {0: "B"},
                "logit_end_t": {0: "B"},
                "dt_end_t": {0: "B"},
                "mask_1hz": {0: "B"},
            },
            do_constant_folding=True,
            dynamo=False,
        )

    # 3. Strip to skeletons with exact `av_skel_bind_map.json` + Opset-17 Forbidden Op & 100% Binding & Static Shape Checks
    for gp in (vis_full, aud_full, ft_full):
        m_chk = onnx.shape_inference.infer_shapes(onnx.load(str(gp)))
        onnx.checker.check_model(m_chk)
        onnx.save(m_chk, str(gp))

    vis_out_dims = [d.dim_value for d in onnx.load(str(vis_full)).graph.output[0].type.tensor_type.shape.dim]
    aud_out_dims = [d.dim_value for d in onnx.load(str(aud_full)).graph.output[0].type.tensor_type.shape.dim]
    assert len(vis_out_dims) == 3 and vis_out_dims[1] == int(model_cpu.cfg["vision_n_queries"]) and vis_out_dims[2] == dim, (
        f"Non-static Vision output shape: {vis_out_dims}"
    )
    assert len(aud_out_dims) == 3 and aud_out_dims[2] == dim, (
        f"Non-static Audio q_aud output shape: {aud_out_dims}"
    )

    bind_maps = {
        "v400_vision_fp32.skel.onnx": _strip_onnx_to_skeleton_v400(vis_full, vis_skel, mgvz_sd),
        "v400_audio_fp32.skel.onnx": _strip_onnx_to_skeleton_v400(aud_full, aud_skel, mgvz_sd),
        "v400_fusion_temporal_fp32.skel.onnx": _strip_onnx_to_skeleton_v400(ft_full, ft_skel, mgvz_sd),
    }
    bound_unique = {v["key"] for bm in bind_maps.values() for v in bm.values()}
    # Check for PyTorch ONNX CSE `Identity(bound_init) -> dup_key` aliases (only occurs when two tensors are bit-identical in FP16, e.g. 6-step smoke!)
    id_aliased: set[str] = set()
    for gp, bkey in (
        (vis_full, "v400_vision_fp32.skel.onnx"),
        (aud_full, "v400_audio_fp32.skel.onnx"),
        (ft_full, "v400_fusion_temporal_fp32.skel.onnx"),
    ):
        g_bm = bind_maps[bkey]
        for node in onnx.load(str(gp)).graph.node:
            if node.op_type == "Identity" and len(node.input) == 1 and len(node.output) == 1:
                src_i, dst_o = node.input[0], node.output[0]
                if src_i in g_bm and dst_o in mgvz_sd:
                    src_k = g_bm[src_i]["key"]
                    if src_k in mgvz_sd and torch.equal(mgvz_sd[src_k], mgvz_sd[dst_o]):
                        id_aliased.add(dst_o)
    unbound_keys = sorted(k for k in mgvz_sd.keys() if (k not in bound_unique) and (k not in id_aliased))
    assert not unbound_keys, f"Pack-1 ONNX skeletons have {len(unbound_keys)} UNBOUND MGVZ12 tensors: {unbound_keys[:12]}"

    bind_map_path = out_dir / "av_skel_bind_map.json"
    bind_map_path.write_text(json.dumps(bind_maps, separators=(",", ":")), encoding="utf-8")

    forb = {
        "vision": _check_forb_v400(vis_full),
        "audio": _check_forb_v400(aud_full),
        "fusion_temporal": _check_forb_v400(ft_full),
    }
    for gname, fdict in forb.items():
        assert not fdict, f"Pack-1 Opset-17 FORBIDDEN ops in {gname}: {fdict}"

    # 4. Rehydration Bit-Exactness (`init_max_diff === 0.0` & `ort_u32_xor === 0`) + ONNX P1 Pad-Invariance (< 1e-5)!
    rehyd_report: Dict[str, Any] = {}
    p1_report: Dict[str, float] = {}
    if verify_rehydrate:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        checks = (
            (
                "vision",
                vis_full,
                vis_skel,
                "v400_vision_fp32.skel.onnx",
                {"images": v_img.numpy(), "coords_2d": v_crd.numpy(), "res_tier_id": v_tier.numpy(), "vis_mask": v_msk.numpy()},
            ),
            (
                "audio",
                aud_full,
                aud_skel,
                "v400_audio_fp32.skel.onnx",
                {"mel": a_mel.numpy(), "mel_mask": a_msk.numpy(), "aud_pos_ids": a_pos.numpy()},
            ),
            (
                "fusion_temporal",
                ft_full,
                ft_skel,
                "v400_fusion_temporal_fp32.skel.onnx",
                {
                    "q_aud": q_aud.numpy(),
                    "q_aud_mask": q_msk.numpy(),
                    "q_aud_pos": q_pos.numpy(),
                    "vis_tok": v_tok.numpy(),
                    "vis_mask": vt_msk.numpy(),
                    "vis_pos": vt_pos.numpy(),
                    "pros_feat": p_feat.numpy(),
                    "pros_mask": p_msk.numpy(),
                    "pros_pos": p_pos.numpy(),
                    "lookahead_ticks": la_ticks.numpy(),
                    "temporal_lookahead_sec": t_la_sec.numpy(),
                },
            ),
        )
        rehyd_sessions: Dict[str, ort.InferenceSession] = {}
        for tag, full_p, skel_p, bkey, feed in checks:
            rehyd_bytes = rehydrate_onnx_from_mgvz12(skel_p, mgvz_path, bind_maps[bkey])
            m_full = onnx.load(str(full_p))
            m_rehyd = onnx.load_from_string(rehyd_bytes)
            init_full = {i.name: onnx.numpy_helper.to_array(i) for i in m_full.graph.initializer}
            init_re = {i.name: onnx.numpy_helper.to_array(i) for i in m_rehyd.graph.initializer}
            assert set(init_full.keys()) == set(init_re.keys()), f"Initializer key mismatch in {tag}"
            init_max_diff = max(
                float(np.abs(init_full[k].astype(np.float64) - init_re[k].astype(np.float64)).max())
                for k in init_full
            )
            s_full = ort.InferenceSession(str(full_p), sess_options=so, providers=["CPUExecutionProvider"])
            s_re = ort.InferenceSession(rehyd_bytes, sess_options=so, providers=["CPUExecutionProvider"])
            rehyd_sessions[tag] = s_re
            o_full = s_full.run(None, feed)
            o_re = s_re.run(None, feed)
            u32_xor = 0
            for a, b in zip(o_full, o_re):
                assert np.all(np.isfinite(b)), f"Non-finite ONNX output in rehydrated {tag}!"
                u32_xor |= int(np.bitwise_xor(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32)).max())
            assert init_max_diff == 0.0 and u32_xor == 0, f"Rehydration drift in {tag}: diff={init_max_diff}, xor={u32_xor}"
            rehyd_report[tag] = {
                "bound_tensors": len(bind_maps[bkey]),
                "init_max_diff": init_max_diff,
                "ort_u32_xor": u32_xor,
            }

        # Mandatory <1s ONNX P1 pad-invariance check directly on the rehydrated Vision/Audio/FT sessions!
        rng_p1 = np.random.default_rng(17)
        # Vision P1
        vp_a = rng_p1.standard_normal((2, 3, 90, 160)).astype(np.float32)
        vp_b = vp_a.copy()
        vp_b[1] = 5.0
        vc_0 = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(2, -1, -1).numpy()
        ov_a = rehyd_sessions["vision"].run(None, {"images": vp_a, "coords_2d": vc_0, "res_tier_id": np.zeros(2, np.int64), "vis_mask": np.array([1.0, 0.0], np.float32)})[0]
        ov_b = rehyd_sessions["vision"].run(None, {"images": vp_b, "coords_2d": vc_0, "res_tier_id": np.zeros(2, np.int64), "vis_mask": np.array([1.0, 0.0], np.float32)})[0]
        p1_report["vision"] = max(float(np.abs(ov_a[0] - ov_b[0]).max()), float(np.abs(ov_b[1]).max()))
        # Audio P1 (200 valid mel = 25 @ 12.5Hz -> 13 valid Q tokens, padded to 512 with 5.0 noise)
        am_v = rng_p1.standard_normal((1, 200, int(model_cpu.cfg["n_mels"]))).astype(np.float32)
        am_1 = np.concatenate([am_v, rng_p1.standard_normal((1, 312, int(model_cpu.cfg["n_mels"]))).astype(np.float32) * 5.0], axis=1)
        am_2 = np.concatenate([am_v, rng_p1.standard_normal((1, 312, int(model_cpu.cfg["n_mels"]))).astype(np.float32) * -5.0], axis=1)
        amk = np.zeros((1, 512), dtype=np.float32)
        amk[:, :200] = 1.0
        ap64 = (np.arange(64, dtype=np.int64) * 4)[None, :]
        oa_1 = rehyd_sessions["audio"].run(None, {"mel": am_1, "mel_mask": amk, "aud_pos_ids": ap64})
        oa_2 = rehyd_sessions["audio"].run(None, {"mel": am_2, "mel_mask": amk, "aud_pos_ids": ap64})
        p1_report["audio"] = max(float(np.abs(oa_1[0] - oa_2[0]).max()), float(np.abs(oa_1[2][:, :25] - oa_2[2][:, :25]).max()))
        # Fusion+Temporal P1
        qp32 = (np.arange(32, dtype=np.int64) * 8)[None, :]
        vt1 = rng_p1.standard_normal((1, 8, dim)).astype(np.float32)
        vt2 = vt1.copy()
        vt2[:, 4:] = 5.0
        vm8 = np.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.float32)
        vp8 = np.array([[50, 50, 50, 50, 150, 150, 150, 150]], dtype=np.int64)
        pf1 = rng_p1.standard_normal((1, 8, int(model_cpu.cfg["prosody_in_dim"]))).astype(np.float32)
        pf2 = pf1.copy()
        pf2[:, 4:] = -5.0
        pm8 = np.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.float32)
        pp8 = ((np.arange(8, dtype=np.int64) + 1) * 25)[None, :]
        la_vod = np.array([int(model_cpu.cfg.get("fusion_lookahead_ticks", 600))], dtype=np.int64)
        tla_vod = np.array([int(model_cpu.cfg.get("temporal_lookahead_sec", 60))], dtype=np.int64)
        la_live = np.array([0], dtype=np.int64)
        tla_live = np.array([0], dtype=np.int64)
        ft_base_1 = {"q_aud": oa_1[0], "q_aud_mask": oa_1[1], "q_aud_pos": qp32, "vis_tok": vt1, "vis_mask": vm8, "vis_pos": vp8, "pros_feat": pf1, "pros_mask": pm8, "pros_pos": pp8}
        ft_base_2 = {"q_aud": oa_2[0], "q_aud_mask": oa_2[1], "q_aud_pos": qp32, "vis_tok": vt2, "vis_mask": vm8, "vis_pos": vp8, "pros_feat": pf2, "pros_mask": pm8, "pros_pos": pp8}
        oft1_v = rehyd_sessions["fusion_temporal"].run(None, {**ft_base_1, "lookahead_ticks": la_vod, "temporal_lookahead_sec": tla_vod})
        oft2_v = rehyd_sessions["fusion_temporal"].run(None, {**ft_base_2, "lookahead_ticks": la_vod, "temporal_lookahead_sec": tla_vod})
        oft1_l = rehyd_sessions["fusion_temporal"].run(None, {**ft_base_1, "lookahead_ticks": la_live, "temporal_lookahead_sec": tla_live})
        oft2_l = rehyd_sessions["fusion_temporal"].run(None, {**ft_base_2, "lookahead_ticks": la_live, "temporal_lookahead_sec": tla_live})
        p1_report["fusion_temporal_vod"] = max(float(np.abs(a - b).max()) for a, b in zip(oft1_v, oft2_v))
        p1_report["fusion_temporal_live"] = max(float(np.abs(a - b).max()) for a, b in zip(oft1_l, oft2_l))
        p1_report["fusion_temporal"] = max(p1_report["fusion_temporal_vod"], p1_report["fusion_temporal_live"])
        for tag, pv in p1_report.items():
            assert pv < 1e-5, f"Pack-1 ONNX P1 pad-invariance FAILED in {tag}: {pv}"

    # 5. Write `manifest_av.json` & build explicit 6-file DEFLATE-9 bootable Pack-1 ZIP
    av_manifest = dict(manifest or {})
    av_manifest.update(
        {
            "version": V400_VERSION_TAG,
            "arch": V400_ARCH_NAME,
            "plan_name": plan_name,
            "temporal_loop_k": int(model_cpu.temporal.loop_k),
            "temporal_use_p1b_requery": bool(model_cpu.temporal.use_p1b_requery),
            "pack_role": "pack1_omni_av_addon",
            "pack0_coupled": False,
            "allowlist": list(PACK1_BOOTABLE_FILE_ALLOWLIST_V400),
            "mgvz_report": pack_rep,
            "forb_ops": forb,
            "binding_verify": {
                "mgvz_total": len(mgvz_sd),
                "bound_unique": len(bound_unique),
                "unbound_count": len(unbound_keys),
                "vis_out_dims": vis_out_dims,
                "aud_out_dims": aud_out_dims,
            },
            "rehydrate_verify": rehyd_report,
            "onnx_p1_verify": p1_report,
        }
    )
    manifest_path = out_dir / "manifest_av.json"
    manifest_path.write_text(json.dumps(av_manifest, indent=2), encoding="utf-8")

    zip_path = out_dir / f"meguviz_omni_av_{plan_name}.zip"
    file_sizes: Dict[str, int] = {}
    non_mgvz_zip_bytes = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in PACK1_BOOTABLE_FILE_ALLOWLIST_V400:
            fp = out_dir / fname
            assert fp.exists(), f"Missing Pack-1 allowlist file: {fp}"
            zf.write(fp, arcname=fname)
            file_sizes[fname] = fp.stat().st_size
        for info in zf.infolist():
            if not info.filename.endswith(".mgvz"):
                non_mgvz_zip_bytes += int(info.compress_size)
    zip_bytes = zip_path.stat().st_size
    zip_mib = round(zip_bytes / (1024.0 * 1024.0), 4)
    non_mgvz_zip_mib = round(non_mgvz_zip_bytes / (1024.0 * 1024.0), 4)
    assert non_mgvz_zip_mib <= PACK1_NON_MGVZ_OVERHEAD_MIB, (
        f"Pack-1 non-.mgvz ZIP overhead exceeded {PACK1_NON_MGVZ_OVERHEAD_MIB} MiB: {non_mgvz_zip_mib} MiB! "
        f"Check manifest_av.json for bloated raw arrays!"
    )
    all_ci_pass = bool(
        (zip_mib <= max_zip_mib)
        and (non_mgvz_zip_mib <= PACK1_NON_MGVZ_OVERHEAD_MIB)
        and all(not f for f in forb.values())
        and (
            (not verify_rehydrate)
            or (
                all(r["init_max_diff"] == 0.0 and r["ort_u32_xor"] == 0 for r in rehyd_report.values())
                and all(v < 1e-5 for v in p1_report.values())
            )
        )
    )
    return {
        "zip_path": str(zip_path),
        "zip_bytes": zip_bytes,
        "zip_mib": zip_mib,
        "non_mgvz_zip_mib": non_mgvz_zip_mib,
        "within_budget": zip_mib <= max_zip_mib,
        "all_ci_pass": all_ci_pass,
        "max_zip_mib": max_zip_mib,
        "pack_rep": pack_rep,
        "file_sizes": file_sizes,
        "forb": forb,
        "binding": {
            "mgvz_total": len(mgvz_sd),
            "bound_unique": len(bound_unique),
            "unbound_count": len(unbound_keys),
        },
        "rehydrate": rehyd_report,
        "onnx_p1": p1_report,
        "non_mgvz_raw_mib": round(sum(v for k, v in file_sizes.items() if k != "bundle_v12_omni_av.mgvz") / (1024.0 * 1024.0), 4),
    }
