# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v1.8.0-MesospherePrime: Born-Again R0-Turbo v2 + H=288 DreamCore + B2b Residual P99 + DynaSeam-v2.

Implements 100% of the locked `v180_neon_master_blueprint.md` (strictly non-destructive; imports reusable
primitives from `v130..v170` without modifying them):
  - Immutable Release Contract:
      * Cold-start bootable ZIP <= 5,242,880 bytes (5.00 MiB) using MGVZ10 Uniform W4/W8 (`DEFLATE -9`).
      * Pure FP32 ONNX Opset-17 (`Tile=0, Loop=0, If=0, NonZero=0, TopK=0`, zero INT8 QDQ / custom ops).
      * C1 === 0.0 (Zero-PII), F6 === 0.0 (uint32 bit-exact short & long), P1 < 1e-4 (odd & even pad invariant).
      * B=1 prod cascade <= 3.5 ms (`2T` R0-Turbo v2 ~0.40 ms + `4T` Deep).
  - Four-Stage Modular Topology (`arch in {"prime", "base", "r0max"}`):
      * Stage 0: Born-Again `ApexCharTurboRung0V180` (`H=160` [or `192` in `r0max`], `2`-stage residual dilated
                 DWConv+GLU+SE, `d_emb=24`, `48K/32K` [or `64K/32K`] W4 char hash tables, ZERO-BYTE script-gated
                 `m6_ph_16 + m7_surf_8 + m7_uisr_64` strictly inside AI branch -> `F6 === 0.0`!) + upgraded
                 detached `APDv2ExitHeadV180` (`45 -> 48 -> 1`, static `[..., 0]` -> `If=0`).
      * Stage 1: `H=288` (`prime`) / `H=256` (`base`, `r0max`), `FFN=640`, `Prelude-FFN=640`, `1L` Pad-Exact
                 DWConv+SE Prelude (`word_emb_a=64`, `engram_buckets=16384`, dropped trigram!) + Script-Gated
                 `m6_ph_16` (cures `M03_ja_human_casual`) + Decoupled `g_sup_loop = 0.35 + 0.65 * g_sup`
                 (cures `D04_FN`) + **`B2b` Detached Residual Dual-Manifold P99 Witness (`8x64 M_H + 8x64 M_A`,
                 bounded `|delta_hop| <= 0.85`, ZERO mutation of `emb_ai`!)** + `CNMA-R/UISR` + `SoftBall`.
      * Stage 2: `DreamCore_180^Prime` (`d_kv=128 [4x32]`, `D=2`, `12` slots, `QK-Norm`, strictly NSD `RI-Meso-PSD-L`,
                 `A2 Step-LoRA r=8` autonomous for `t>=4`, `M9` Double-Masked `AR-U-Loop` with tight `r_echo <= 0.50`,
                 `Tier-1a` `16x16` Gated Delta-Rule with `dr_v <= 6.0`, **Protected `PNBR-R` (`|sg(f_1)| < 3.0`)**).
      * Stage 3: `DynaSeam-v2` (`DSTitanGuardAggregatorV180`: 2-head Cross-Chunk Transition Self-Attention `64-d`
                 AI-only + `68 B` causal EMA `DS-TitanGuard` `m_1 === 0.0` + `6d10878` unified `(la0_doc, doc_ai_deep)`
                 `EBA-H` + `DS-TitanGuard`-gated `FocalRouter >= 0.85`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
from scipy.special import expit
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v07_features import (
    BiliPickyBPETokenizer,
    apply_spline_temp_lut,
    make_engram_bigram_ids,
)
from .v11_features import (
    CHUNK_META_DIM_V11,
    STYLE_FEAT_DIM_V11,
    extract_style_features_56d,
    plan_long_chunks_v11,
)
from .v121_apexnano import SoftBallLogitNormHeadV121
from .v130_xtreme_apex import (
    AI_END_V130,
    BUNDLE_MAX_MIB_V130,
    CBM_AI_K_V130,
    CBM_PR_K_V130,
    EMB_DIM_V130,
    PR_EMB_DIM_V130,
    R0_B1_V130,
    R0_ZCHAR_DIM_V130,
    SHARED_END_V130,
    QuantEmbeddingV130,
    QuantLinearV130,
    _pack_w4_tensor,
    _pack_w8_tensor,
    _unpack_w4_tensor,
    _unpack_w8_tensor,
    set_v130_qat_mode,
)
from .v140_paradise_apex import (
    HEAD_LEN_V140,
    MAX_LEN_V140,
    R0_FEAT_DIM_V140,
    R0_STRUCT_DIM_V140,
)
from .v150_heaven_loop import (
    LOCAL_CHARLM_DIM_V150,
    CompactCharLMV150,
    canonicalize_zero_pii_v150,
    encode_bpe_head_tail_with_offsets_v150,
)
from .v160_discourse_causal_ops import (
    CheapD08PositionMoments,
    SelectiveOrder3CumSum,
)
from .v160_stratosphere_loop import (
    QUOTE_SCOPE_DIM_V161,
    SLOT_R_CAP_V160,
    PadExactStratospherePreludeBlockV160,
    apply_crossview_late_fusion,
    extract_apex_char_batch_v160,
    extract_token_quote_scope_4d_v161,
    fit_crossview_eba_h_fusion,
    kadane_focal_window_py,
    verify_eba_h_fp32_monotonicity,
)
from .v170_features import (
    M6_PH_DIM_V170,
    M7_SURF_DIM_V170,
    M7_UISR_DIM_V170,
    extract_v170_sidecar_batch,
)
from .v170_mesosphere_loop import (
    DELTA_RULE_DIM_V170,
    DEFAULT_T_INFER_MAX_V170,
    FORBIDDEN_ONNX_OPS_V170,
    SKETCH_R_V170,
    CNMAResidualCalibratorV170,
    MesosphereLoopCoreV170,
    UISRResidualV170,
    _STEP_OUT_NAMES_V170,
    _T1_OUT_NAMES_V170,
    _clamp_unit_norm,
    _count_forbidden_ops,
    _fourier_step_features,
    _smooth_ball,
    _strip_onnx_initializers_to_skeleton,
    fit_iut_stratified_r0_policy_v170,
)

MGVZ10_MAGIC_V180 = b"MGVZ10\x00\x02"
B2B_DELTA_CAP_V180 = 0.85
DRV_RADIUS_CAP_V180 = 6.0

ARCH_PRESETS_V180: dict[str, dict[str, Any]] = {
    # Flagship `v1.8.0-Prime`: ~4.78 MiB bootable ZIP, B=1 ~2.8-3.2 ms!
    "prime": {
        "dim": 288,
        "ffn_dim": 640,
        "prelude_ffn": 640,
        "prelude_layers": 1,
        "prelude_global_se": True,
        "num_heads": 4,       # 4 x 72 = 288
        "d_kv": 128,          # 4 x 32 = 128
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 2,
        "word_emb_dim": 64,
        "engram_buckets": 16384,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
    },
    # Fast reference `v1.8.0-Base`: ~4.45 MiB bootable ZIP, B=1 ~2.5 ms!
    "base": {
        "dim": 256,
        "ffn_dim": 640,
        "prelude_ffn": 640,
        "prelude_layers": 1,
        "prelude_global_se": True,
        "num_heads": 4,       # 4 x 64 = 256
        "d_kv": 128,          # 4 x 32 = 128
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 2,
        "word_emb_dim": 64,
        "engram_buckets": 16384,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
    },
    # R0-heavy ablation `v1.8.0-R0Max`: ~4.68 MiB bootable ZIP (`H_r0=192, 64K/32K` + `H_deep=256`)!
    "r0max": {
        "dim": 256,
        "ffn_dim": 640,
        "prelude_ffn": 640,
        "prelude_layers": 1,
        "prelude_global_se": True,
        "num_heads": 4,
        "d_kv": 128,
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 2,
        "word_emb_dim": 64,
        "engram_buckets": 16384,
        "r0_hid": 192,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 65536,
        "r0_b3": 32768,
    },
    # Pretrained RTD Flagship `v1.8.2-MesosphereRTD`:
    # 4L `hfl/chinese-electra-180g-small-discriminator` RTD Stem (H=256, E=128, FFN=1024, V~10K W4)
    # + 100% preserved Born-Again R0-Turbo v2 (H=160) + Anytime Looped MesosphereCore (D=1, T1..T4)
    # + B2b + M6/M7 + Protected PNBR-R + H7 + DynaSeam-v2 (~4.55 MiB bootable ZIP <= 5.00 MiB)!
    "rtd": {
        "dim": 256,
        "ffn_dim": 512,
        "prelude_ffn": 1024,
        "prelude_layers": 4,
        "prelude_global_se": False,
        "rtd_stem": True,
        "rtd_heads": 4,
        "num_heads": 4,       # 4 x 64 = 256
        "d_kv": 128,          # 4 x 32 = 128
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 1,
        "word_emb_dim": 128,
        "engram_buckets": 4096,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
    },
    # Pretrained 6-Layer RTD Flagship `v1.8.3-MesosphereRTD6`:
    # 6L `hfl/chinese-electra-180g-small-discriminator` RTD Stem (layers 0..5, H=256, E=128, FFN=1024, V=7168 W4)
    # + 100% preserved Born-Again R0-Turbo v2 (H=160, 32K/16K) + Anytime Looped MesosphereCore (D=1, T1..T4, FFN=384)
    # + W4 Coda + B2b + M6/M7 + Protected PNBR-R + H7 + DynaSeam-v2 (~4.72 MiB bootable ZIP <= 5.00 MiB)!
    "rtd6": {
        "dim": 256,
        "ffn_dim": 384,
        "prelude_ffn": 1024,
        "prelude_layers": 6,
        "prelude_global_se": False,
        "rtd_stem": True,
        "rtd_heads": 4,
        "coda_w4": True,
        "num_heads": 4,       # 4 x 64 = 256
        "d_kv": 128,          # 4 x 32 = 128
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 1,
        "word_emb_dim": 128,
        "engram_buckets": 2048,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 32768,
        "r0_b3": 16384,
    },
    # Ultimate Harvest `v1.8.3-RTD6-Pro`:
    # Exact Full `48K/32K R0-Turbo v2` (reuses `shared_r0_v1.8.3_turbo.pt`, v3-hard=0.8247!)
    # + ALL 6 Pretrained `ELECTRA-180G-Small` RTD Layers (0..5, gs=128 FFN, V=6000 W4)
    # + Full Looped MesosphereCore (D=1, T1..T4, FFN=320 W4) + W4 Coda + B2b + M6/M7 + DynaSeam-v2 (~4.82 MiB <= 5.00 MiB)!
    "rtd6pro": {
        "dim": 256,
        "ffn_dim": 320,
        "prelude_ffn": 1024,
        "prelude_layers": 6,
        "prelude_global_se": False,
        "rtd_stem": True,
        "rtd_heads": 4,
        "rtd_ffn_gs": 128,
        "rtd_emb_gs": 128,
        "rtd_pos_w4": True,
        "coda_w4": True,
        "core_w4": True,
        "num_heads": 4,
        "d_kv": 128,
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 1,
        "word_emb_dim": 128,
        "engram_buckets": 1024,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
    },
    # Optional Edge-Pro Tier `v2.0-Pro-RTD12` (<= 9.50 MiB bootable ZIP):
    # Full 12/12 Pretrained `ELECTRA-180G-Small` RTD Stem (layers 0..11, H=256, E=128, FFN=1024, V=8192 W4)
    # + Full 48K/32K R0-Turbo v2 + Full Looped MesosphereCore (D=1, T1..T4, FFN=512 W8) + B2b + M6/M7 + DynaSeam-v2 (~7.2 MiB)!
    "pro_rtd12": {
        "dim": 256,
        "ffn_dim": 512,
        "prelude_ffn": 1024,
        "prelude_layers": 12,
        "prelude_global_se": False,
        "rtd_stem": True,
        "rtd_heads": 4,
        "rtd_ffn_gs": 64,
        "rtd_emb_gs": 64,
        "num_heads": 4,
        "d_kv": 128,
        "kv_heads": 4,
        "n_slow": 4,
        "n_pros": 2,
        "n_def": 2,
        "n_span": 4,
        "core_depth": 1,
        "word_emb_dim": 128,
        "engram_buckets": 4096,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
    },
}


# ---------------------------------------------------------------------------
# 0b. Pretrained ELECTRA-180G-Small Pad-Exact RTD Stem (`v1.8.2-MesosphereRTD`)
# ---------------------------------------------------------------------------

class PadExactRTDTransformerBlockV182(nn.Module):
    """Pure Opset-17 Pad-Exact Post-LN Transformer layer matching `hfl/chinese-electra-180g-small-discriminator`.

    Strict invariants:
      - `P1 === 0.0` pad invariance: FP32 `-1e9` attention mask (`exp(-1e9) === 0.0`) + `* m_u` zeroing after LN!
      - Pure Opset-17 FP32 (`MatMul + Softmax + GELU + LayerNorm`, `Tile=Loop=If=NonZero=TopK=0`).
      - W4 `group_size=64` QAT-ready via `QuantLinearV130` (~423 KiB raw / ~370 KiB ZIP per layer).
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        bits: int = 4,
        group_size: int = 64,
        ffn_group_size: int | None = None,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.ffn_dim = int(ffn_dim)
        f_gs = int(ffn_group_size) if ffn_group_size is not None else int(group_size)

        self.q_proj = QuantLinearV130(self.dim, self.dim, bias=True, bits=bits, group_size=group_size)
        self.k_proj = QuantLinearV130(self.dim, self.dim, bias=True, bits=bits, group_size=group_size)
        self.v_proj = QuantLinearV130(self.dim, self.dim, bias=True, bits=bits, group_size=group_size)
        self.o_proj = QuantLinearV130(self.dim, self.dim, bias=True, bits=bits, group_size=group_size)
        self.attn_ln = nn.LayerNorm(self.dim, eps=eps)
        self.ffn_up = QuantLinearV130(self.dim, self.ffn_dim, bias=True, bits=bits, group_size=f_gs)
        self.ffn_down = QuantLinearV130(self.ffn_dim, self.dim, bias=True, bits=bits, group_size=f_gs)
        self.ffn_ln = nn.LayerNorm(self.dim, eps=eps)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        m_f = attention_mask.float()
        m_u = attention_mask.to(x.dtype).unsqueeze(-1)
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        sc = sc.masked_fill(m_f[:, None, None, :] < 0.5, -1e9)
        at = torch.softmax(sc, dim=-1).to(x.dtype)
        ctx = torch.matmul(at, v).transpose(1, 2).reshape(B, L, D)
        h = self.attn_ln(x + self.o_proj(ctx)) * m_u
        ff = self.ffn_down(F.gelu(self.ffn_up(h)))
        return self.ffn_ln(h + ff) * m_u


def build_pruned_electra_rtd_tokenizer(
    hf_id: str,
    train_texts: list[str],
    out_tok_path: Path,
    vocab_size: int = 10000,
    max_scan_texts: int = 60000,
) -> tuple[Path, list[int]]:
    """Build a pruned WordPiece HF `tokenizers` JSON from `hf_id` with exact `BiliPickyBPETokenizer` ID layout.

    ID layout (zero changes needed to `BiliPickyBPETokenizer`, `RustTurboFrontend`, or `MeguvizV180CascadeEngine`):
      - `0`: `[PAD]`  (pad_id=0)
      - `1`: `[CLS]`  (bos_id=1)
      - `2`: `[SEP]`  (eos_id=2)
      - `3`: `[MASK]` (sep_id=3)
      - `4`: `<REPLY_HDR>` (Zero-PII sentinel)
      - `5`: `<MENTION>`   (Zero-PII sentinel)
      - `6`: `<URL>`       (Zero-PII sentinel)
      - `7`: `[UNK]`  (unk_id=7)
      - `8..V-1`: essential ASCII/Kana/CJK-punct + corpus-frequency-ranked tokens from `hf_id`.

    Returns `(out_tok_path, keep_orig_ids)` and caches `keep_orig_ids` in `<out_tok_path>.keep_ids.json`.
    """
    from collections import Counter
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers
    from transformers import AutoTokenizer

    keep_ids_path = out_tok_path.with_suffix(".keep_ids.json")
    if out_tok_path.is_file() and keep_ids_path.is_file():
        meta = json.loads(keep_ids_path.read_text(encoding="utf-8"))
        if meta.get("hf_id") == hf_id and int(meta.get("vocab_size", -1)) == int(vocab_size):
            return out_tok_path, [int(x) for x in meta["keep_orig_ids"]]

    hf_tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    orig_vocab: dict[str, int] = dict(hf_tok.get_vocab())
    id_to_tok: dict[int, str] = {i: t for t, i in orig_vocab.items()}

    # Count original WordPiece token frequencies on canonicalized training sample (strictly zero-leak!)
    sample = train_texts[:max_scan_texts] if len(train_texts) > max_scan_texts else train_texts
    cleans = [canonicalize_zero_pii_v150(t)[0] for t in sample]
    freq: Counter[int] = Counter()
    bs = 2048
    for st in range(0, len(cleans), bs):
        encs = hf_tok._tokenizer.encode_batch(cleans[st : st + bs], add_special_tokens=False)
        for e in encs:
            freq.update(e.ids)

    pad_oid = int(orig_vocab.get("[PAD]", 0))
    cls_oid = int(orig_vocab.get("[CLS]", 101))
    sep_oid = int(orig_vocab.get("[SEP]", 102))
    msk_oid = int(orig_vocab.get("[MASK]", 103))
    unk_oid = int(orig_vocab.get("[UNK]", 100))
    fixed_slots: list[tuple[str, int]] = [
        ("[PAD]", pad_oid),
        ("[CLS]", cls_oid),
        ("[SEP]", sep_oid),
        ("[MASK]", msk_oid),
        ("<REPLY_HDR>", int(orig_vocab.get("[unused1]", 1))),
        ("<MENTION>", int(orig_vocab.get("@", orig_vocab.get("[unused2]", 2)))),
        ("<URL>", int(orig_vocab.get("http", orig_vocab.get("[unused3]", 3)))),
        ("[UNK]", unk_oid),
    ]
    reserved_toks = {t for t, _ in fixed_slots}
    special_skip = {"[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"}

    # Essential multilingual/symbol anchors (always retained so EN/JA/numbers/punctuation never become [UNK])
    cjk_punct = set("，。！？；：、（）【】《》「」『』“”‘’—…·～")
    essential: list[tuple[str, int]] = []
    rest: list[tuple[str, int]] = []
    for tok_s, oid in sorted(orig_vocab.items(), key=lambda kv: kv[1]):
        if tok_s in reserved_toks or tok_s in special_skip or tok_s.startswith("[unused"):
            continue
        is_ess = False
        if len(tok_s) == 1:
            cp = ord(tok_s)
            if (32 <= cp <= 126) or (0x3040 <= cp <= 0x30FF) or (tok_s in cjk_punct):
                is_ess = True
        elif tok_s.startswith("##") and len(tok_s) == 3 and (32 <= ord(tok_s[2]) <= 126):
            is_ess = True
        if is_ess:
            essential.append((tok_s, oid))
        else:
            rest.append((tok_s, oid))

    rest.sort(key=lambda kv: (-freq.get(kv[1], 0), kv[1]))
    target_v = min(int(vocab_size), len(orig_vocab))
    selected = list(fixed_slots) + essential
    if len(selected) > target_v:
        selected = selected[:target_v]
    else:
        need = target_v - len(selected)
        selected.extend(rest[:need])

    vocab_dict = {tok_s: nid for nid, (tok_s, _) in enumerate(selected)}
    keep_orig_ids = [int(oid) for _, oid in selected]

    tk = Tokenizer(models.WordPiece(vocab=vocab_dict, unk_token="[UNK]", max_input_chars_per_word=100))
    tk.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.decoder = decoders.WordPiece(prefix="##")
    # Register Zero-PII sentinels & BERT specials without expanding vocab_size beyond `target_v`
    tk.add_tokens([
        AddedToken("<REPLY_HDR>", normalized=False, special=False),
        AddedToken("<MENTION>", normalized=False, special=False),
        AddedToken("<URL>", normalized=False, special=False),
    ])
    assert tk.get_vocab_size() == len(selected), f"Pruned vocab mismatch: {tk.get_vocab_size()} vs {len(selected)}"
    assert tk.token_to_id("[PAD]") == 0 and tk.token_to_id("[CLS]") == 1 and tk.token_to_id("[SEP]") == 2 and tk.token_to_id("[UNK]") == 7

    out_tok_path.parent.mkdir(parents=True, exist_ok=True)
    tk.save(str(out_tok_path))
    keep_ids_path.write_text(
        json.dumps({"hf_id": hf_id, "vocab_size": len(selected), "keep_orig_ids": keep_orig_ids}, separators=(",", ":")),
        encoding="utf-8",
    )
    return out_tok_path, keep_orig_ids


# ---------------------------------------------------------------------------
# 1. Stage 0: Born-Again `ApexCharTurboRung0V180` + Upgraded `APDv2ExitHeadV180`
# ---------------------------------------------------------------------------

class _R0TurboStageV180(nn.Module):
    """Single pad-exact dilated multi-scale DWConv + GLU + masked SE residual stage (`P1 === 0.0`)."""

    def __init__(self, hid: int = 160) -> None:
        super().__init__()
        self.dw3 = nn.Conv1d(hid, hid, kernel_size=3, padding=1, groups=hid)
        self.dw5_d1 = nn.Conv1d(hid, hid, kernel_size=5, padding=2, dilation=1, groups=hid)
        self.dw5_d2 = nn.Conv1d(hid, hid, kernel_size=5, padding=4, dilation=2, groups=hid)
        self.dw5_d4 = nn.Conv1d(hid, hid, kernel_size=5, padding=8, dilation=4, groups=hid)
        self.pw = QuantLinearV130(hid, hid * 2, bits=8)
        self.se = nn.Sequential(nn.Linear(hid, 32), nn.SiLU(), nn.Linear(32, hid), nn.Sigmoid())
        self.norm = nn.LayerNorm(hid)

    def forward(self, h: torch.Tensor, m_u: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        ht = h.transpose(1, 2).contiguous()
        hc = ((self.dw3(ht) + self.dw5_d1(ht) + self.dw5_d2(ht) + self.dw5_d4(ht)) * 0.25).transpose(1, 2) * m_u
        u, g = self.pw(hc).chunk(2, dim=-1)
        hc = u * torch.sigmoid(g) * m_u
        mc = (hc.float().sum(dim=1) / denom).to(hc.dtype)
        hc = hc * self.se(mc).unsqueeze(1)
        return self.norm(h + hc) * m_u


class ApexCharTurboRung0V180(nn.Module):
    """Born-Again `R0-Turbo v2`: 2-stage residual dilated Char-CNN + 0-B script-gated `m6_ph/m7_surf/m7_uisr`.

    Strict invariants:
      - `P1 === 0.0` pad invariance (strictly masked conv, SE, mean/max/attn/last pooling).
      - `F6 === 0.0` Promo->AI firewall (`promo_fc` NEVER touches AI state or `m6_ph/m7_surf/m7_uisr`, and AI NEVER touches Promo!).
      - Pure Opset-17 `Tile=Loop=If=NonZero=TopK=0` via static `[..., 0]` & `[:, 0, :]` indexing!
      - Static feature slice bounds (`:R0_STRUCT_DIM_V140`) for `torch.compile(dynamic=True)` safety!
    """

    def __init__(
        self,
        b1: int = R0_B1_V130,
        b2: int = 49152,
        b3: int = 32768,
        hid: int = 160,
        d_emb: int = 24,
        stages: int = 2,
    ) -> None:
        super().__init__()
        self.b1 = int(b1)
        self.b2 = int(b2)
        self.b3 = int(b3)
        self.hid = int(hid)
        self.d_emb = int(d_emb)
        self.stages = max(1, int(stages))

        self.emb1 = QuantEmbeddingV130(self.b1, self.d_emb, bits=8, padding_idx=0)
        self.emb2 = QuantEmbeddingV130(self.b2, self.d_emb, bits=4, padding_idx=0)
        self.emb3 = QuantEmbeddingV130(self.b3, self.d_emb, bits=4, padding_idx=0)
        self.in_proj = QuantLinearV130(self.d_emb * 3, self.hid, bits=8)
        self.in_norm = nn.LayerNorm(self.hid)

        self.cnn_stages = nn.ModuleList([_R0TurboStageV180(self.hid) for _ in range(self.stages)])
        self.attn_pool = nn.Linear(self.hid, 1)
        self.r0_sup_tau = nn.Parameter(torch.tensor(0.45))

        # Zero-byte sidecars strictly inside AI branch (script-gated m6_ph cures M03_ja_human_casual!)
        self.m6_r0_gate = nn.Linear(M7_SURF_DIM_V170, M6_PH_DIM_V170)
        self.uisr_r0_proj = nn.Linear(M7_UISR_DIM_V170, 24)
        self.uisr_r0_norm = nn.LayerNorm(24)

        ai_in_dim = self.hid * 5 + R0_STRUCT_DIM_V140 + M6_PH_DIM_V170 + M7_SURF_DIM_V170 + 24
        pr_in_dim = self.hid * 5 + R0_STRUCT_DIM_V140
        self.ai_fc = nn.Sequential(QuantLinearV130(ai_in_dim, self.hid, bits=8), nn.SiLU(), nn.LayerNorm(self.hid))
        self.promo_fc = nn.Sequential(QuantLinearV130(pr_in_dim, 128, bits=8), nn.SiLU(), nn.LayerNorm(128))
        self.ai_head = nn.Linear(self.hid, 1)
        self.promo_head = nn.Linear(128, 1)
        self.z_char_ai = nn.Linear(self.hid, 32)
        self.z_char_pr = nn.Linear(128, 32)

        self.defer_ai_head = nn.Sequential(nn.Linear(self.hid + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        self.defer_pr_head = nn.Sequential(nn.Linear(128 + 2, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(
        self,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        mask: torch.Tensor,
        feats: torch.Tensor,
        m6_ph: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([self.emb1(c1), self.emb2(c2), self.emb3(c3)], dim=-1)
        m_f = mask.float()
        m_u = mask.to(x.dtype).unsqueeze(-1)
        denom = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        h = self.in_norm(self.in_proj(x)) * m_u
        for stg in self.cnn_stages:
            h = stg(h, m_u, denom)

        p_mean = (h.float().sum(dim=1) / denom).to(h.dtype)
        p_max = h.masked_fill(m_u < 0.5, -1e4).max(dim=1).values
        a_lg = self.attn_pool(h)[..., 0].masked_fill(m_f < 0.5, -1e4)
        a_w = torch.softmax(a_lg.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        p_attn = (h * a_w).sum(dim=1)
        p_first = h[:, 0, :]
        last_idx = (m_f.sum(dim=1).long() - 1).clamp(min=0, max=h.shape[1] - 1)
        p_last = h.gather(1, last_idx.view(-1, 1, 1).expand(-1, 1, h.shape[2]))[:, 0, :]

        f_struct = feats[:, :R0_STRUCT_DIM_V140].to(h.dtype)
        sup_norm = f_struct[:, R0_STRUCT_DIM_V140 - 1 : R0_STRUCT_DIM_V140]
        g_sup_r0 = torch.sigmoid((sup_norm - self.r0_sup_tau.clamp(0.25, 0.75)) * 8.0)
        f_struct_ai = torch.cat([f_struct[:, : R0_STRUCT_DIM_V140 - 1] * g_sup_r0, sup_norm], dim=-1)

        m7s = m7_surf.to(h.dtype)
        m6_eff = torch.sigmoid(self.m6_r0_gate(m7s)) * m6_ph.to(h.dtype)
        u_eff = self.uisr_r0_norm(F.silu(self.uisr_r0_proj(m7_uisr.to(h.dtype))))

        h_ai = self.ai_fc(torch.cat([p_mean, p_max, p_attn, p_first, p_last, f_struct_ai, m6_eff, m7s, u_eff], dim=-1))
        h_pr = self.promo_fc(torch.cat([p_mean, p_max, p_attn, p_first, p_last, f_struct], dim=-1))

        lg_ai = self.ai_head(h_ai)[..., 0]
        lg_pr = self.promo_head(h_pr)[..., 0]
        z_char = torch.cat([self.z_char_ai(h_ai), self.z_char_pr(h_pr)], dim=-1)

        def_ai_lg = self.defer_ai_head(torch.cat([h_ai.detach(), lg_ai.detach().unsqueeze(-1), sup_norm.detach()], dim=-1))[..., 0]
        def_pr_lg = self.defer_pr_head(torch.cat([h_pr.detach(), lg_pr.detach().unsqueeze(-1), sup_norm.detach()], dim=-1))[..., 0]
        return {
            "logit_ai_r0": lg_ai,
            "logit_promo_r0": lg_pr,
            "defer_ai_r0_logit": def_ai_lg,
            "p_defer_ai_r0": torch.sigmoid(def_ai_lg),
            "defer_pr_r0_logit": def_pr_lg,
            "p_defer_pr_r0": torch.sigmoid(def_pr_lg),
            "z_char": z_char,
        }


class APDv2ExitHeadV180(nn.Module):
    """Upgraded Detached `APD-v2` Exit Head (`45 -> 48 -> 1`, static `[..., 0]` -> `If=0`)."""

    def __init__(self, in_dim: int = 32 + 1 + 1 + M7_SURF_DIM_V170 + 3) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(
        self,
        z_char_ai: torch.Tensor,
        logit_ai_r0: torch.Tensor,
        sup_norm: torch.Tensor,
        m7_surf: torch.Tensor,
        m6_ph: torch.Tensor,
    ) -> torch.Tensor:
        m6_f = m6_ph.detach().to(z_char_ai.dtype)
        x = torch.cat([
            z_char_ai.detach(),
            logit_ai_r0.detach().clamp(-10.0, 10.0).unsqueeze(-1),
            sup_norm.detach().unsqueeze(-1),
            m7_surf.to(z_char_ai.dtype),
            m6_f[:, 0:1],
            m6_f[:, 8:10],
        ], dim=-1)
        return self.net(x)[..., 0]


# ---------------------------------------------------------------------------
# 2. `B2b` Detached Residual Dual-Manifold P99 Witness (ZERO `emb_ai` mutation!)
# ---------------------------------------------------------------------------

class ResidualDualHopfieldV180(nn.Module):
    """`B2b` Detached Residual Dual-Manifold Epistemic Witness (`8x64 M_H + 8x64 M_A`).

    Unlike `v1.7.0 B2a` (which added `hop_ctx` into `emb_ai`, slightly pulling stealth AI toward `M_H`),
    `B2b` NEVER mutates `emb_ai`! It computes `[E_H, E_A, D = E_H - E_A]` and adds a strictly bounded
    residual logit `|delta_hop| <= 0.85` to sharpen top-tail `P99` while preserving `DreamCore` stealth recall!
    """

    def __init__(
        self,
        in_dim: int = AI_END_V130,
        d_proto: int = 64,
        n_proto: int = 8,
        beta: float = 8.0,
        delta_cap: float = B2B_DELTA_CAP_V180,
    ) -> None:
        super().__init__()
        self.d_proto = int(d_proto)
        self.n_proto = int(n_proto)
        self.beta = float(beta)
        self.delta_cap = float(delta_cap)

        self.q_proj = QuantLinearV130(in_dim, self.d_proto, bias=False, bits=8)
        self.M_H = nn.Parameter(torch.randn(self.n_proto, self.d_proto) * 0.15)
        self.M_A = nn.Parameter(torch.randn(self.n_proto, self.d_proto) * 0.15)
        self.delta_mlp = nn.Sequential(
            nn.Linear(4, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.delta_mlp[-1].weight)
        nn.init.zeros_(self.delta_mlp[-1].bias)

    def forward(
        self, emb_ai: torch.Tensor, g_sup: torch.Tensor, detach_query: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_in = emb_ai.detach() if detach_query else emb_ai
        q = F.normalize(self.q_proj(q_in).float(), dim=-1, eps=1e-6)
        mh = F.normalize(self.M_H.float(), dim=-1, eps=1e-6)
        ma = F.normalize(self.M_A.float(), dim=-1, eps=1e-6)

        sc_h = self.beta * torch.matmul(q, mh.T)
        sc_a = self.beta * torch.matmul(q, ma.T)
        e_h = -(1.0 / self.beta) * torch.logsumexp(sc_h, dim=-1)
        e_a = -(1.0 / self.beta) * torch.logsumexp(sc_a, dim=-1)
        d_gap = e_h - e_a  # Higher = closer to AI manifold, farther from Human manifold!

        witness = torch.stack([e_h, e_a, d_gap], dim=-1).to(emb_ai.dtype)
        w_in = torch.stack([e_h, e_a, d_gap, g_sup.detach().float()], dim=-1).to(emb_ai.dtype)
        raw_d = self.delta_mlp(w_in)[..., 0]
        delta_hop = self.delta_cap * torch.tanh(raw_d / self.delta_cap)
        return delta_hop, witness


# ---------------------------------------------------------------------------
# 3. `DreamCore_180^Prime` (`dr_v <= 6.0` + Tight `r_echo <= 0.50` Projection)
# ---------------------------------------------------------------------------

class MesosphereLoopCoreV180(MesosphereLoopCoreV170):
    """`DreamCore_180^Prime`: inherits `MesosphereLoopCoreV170`, adds `dr_v <= 6.0` ball bound & `r_echo` projector."""

    def forward_step(
        self,
        s_ai: torch.Tensor,
        s_pr: torch.Tensor,
        M_psd: torch.Tensor,
        D_val: torch.Tensor,
        W_fast: torch.Tensor,
        k_ev_norm: torch.Tensor,
        v_ev_0: torch.Tensor,
        e_sketch: torch.Tensor,
        mask: torch.Tensor,
        k_haar: torch.Tensor,
        v_haar: torch.Tensor,
        haar_mask: torch.Tensor,
        h0_pool: torch.Tensor,
        g_sup: torch.Tensor,
        t_val: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = s_ai.shape[0]
        step_scale = torch.rsqrt(t_val.float().clamp_min(0.0) + 1.0).to(s_ai.dtype)
        active_gt0 = (t_val.float() >= 0.5).to(s_ai.dtype)

        t_eff = t_val.float().clamp(0.0, 3.0)
        s_qk_base = self.log_s_qk.exp().clamp(4.0, 12.0).to(s_ai.dtype)
        alpha_base = (2.0 * torch.sigmoid(self.ri_alpha_raw)).to(s_ai.dtype)
        beta_psd = (0.25 + 0.50 * torch.sigmoid(self.ri_beta_raw)).to(s_ai.dtype)

        lora_gates = None
        if self.step_lora_r > 0:
            phi_h = self.step_phi_mlp(_fourier_step_features(t_eff).to(s_ai.dtype))
            lg_all = self.lora_gate(phi_h)
            lora_gates = torch.tanh(lg_all[:, : self.core_depth * self.step_lora_r]).view(B, self.core_depth, self.step_lora_r) * active_gt0.view(B, 1, 1)
            s_qk = (s_qk_base * (1.0 + 0.25 * active_gt0 * torch.tanh(lg_all[:, -2]))).clamp(4.0, 12.0).view(B, 1, 1, 1)
            alpha_psd = (alpha_base * (1.0 + 0.25 * active_gt0 * torch.tanh(lg_all[:, -1]))).clamp(0.0, 2.0).view(B, 1)
        else:
            s_qk = s_qk_base.view(1, 1, 1, 1)
            alpha_psd = alpha_base.view(1, 1)

        s_in = torch.cat([s_ai, s_pr], dim=1)
        l0_pen = self.l0_pen_b(F.silu(self.l0_pen_a(h0_pool))).unsqueeze(1)
        s = torch.cat([
            s_in[:, : self.n_slow, :] + torch.sigmoid(self.l0_pen_gate).to(s_in.dtype).view(1, 1, -1) * l0_pen,
            s_in[:, self.n_slow : self.n_slots, :],
        ], dim=1)

        M_cur, D_cur = M_psd, D_val
        attn_b0 = None
        for bi, blk in enumerate(self.blocks):
            cg = active_gt0
            ldq = None
            if self.step_lora_r > 0 and lora_gates is not None:
                sn_q = blk.norm_ca(s)
                ldq = torch.matmul(torch.matmul(sn_q, self.lora_a[bi].to(s.dtype)) * lora_gates[:, bi : bi + 1, :], self.lora_b[bi].to(s.dtype))
            bo = blk(
                s=s, M_psd=M_cur, D_val=D_cur, k_ev_norm=k_ev_norm, v_ev_0=v_ev_0, e_sketch=e_sketch,
                mask=mask, k_haar=k_haar, v_haar=v_haar, haar_mask=haar_mask, g_sup=g_sup,
                ai_slot_mask=self.ai_slot_mask, sa_iso_mask=self.sa_iso_mask,
                bus_down=self.bus_down, bus_up=self.bus_up,
                apply_psd_gate=cg, s_qk=s_qk, alpha_psd=alpha_psd, beta_psd=beta_psd,
                lora_delta_q=ldq, return_attn=(return_diagnostics and bi == 0),
            )
            if return_diagnostics and bi == 0:
                s, M_cur, D_cur, attn_b0 = bo
            else:
                s, M_cur, D_cur = bo

        # Tier-1a Contracting 16x16 Gated Delta-Rule with explicit `dr_v <= 6.0` smooth ball bound!
        W_next = W_fast
        surprise_vec = torch.zeros((B, max(1, self.delta_rule_dim)), device=s.device, dtype=s.dtype)
        if self.delta_rule_dim > 0:
            ai_m = s[:, : self.n_ai_slots, :].mean(dim=1)
            k_d = _clamp_unit_norm(self.dr_k(ai_m))
            v_d = _smooth_ball(self.dr_v(ai_m), radius=DRV_RADIUS_CAP_V180)
            q_d = _clamp_unit_norm(self.dr_q(ai_m))
            surprise_vec = v_d - torch.matmul(W_fast, k_d.unsqueeze(-1))[..., 0]
            ret_v = torch.matmul(W_fast, q_d.unsqueeze(-1))[..., 0]
            g2 = torch.sigmoid(self.dr_gate(ai_m))
            beta_dr = (0.35 + 0.50 * g2[:, 0]).view(B, 1, 1)
            eta_dr = beta_dr * g2[:, 1].view(B, 1, 1)
            W_next = beta_dr * W_fast + eta_dr * torch.matmul(surprise_vec.unsqueeze(-1), k_d.unsqueeze(1))
            mem_inj = torch.tanh(self.dr_scale).to(s.dtype) * self.dr_out(torch.cat([ret_v, surprise_vec], dim=-1)) * active_gt0.view(B, 1)
            s = torch.cat([s[:, : self.n_slow, :] + mem_inj.unsqueeze(1), s[:, self.n_slow : self.n_slots, :]], dim=1)

        s_prop = self._smooth_inner_ball(s)
        alpha_t = (0.55 * torch.sigmoid(self.contract_alpha_raw).to(s.dtype)) * step_scale.view(B, 1, 1)
        s_cand, sat_rate_ai = self._per_slot_project((1.0 - alpha_t) * s_in + alpha_t * s_prop)

        ret: dict[str, torch.Tensor] = {
            "slots": s_cand,
            "s_ai": s_cand[:, : self.n_ai_slots, :],
            "s_pr": s_cand[:, self.n_ai_slots : self.n_slots, :],
            "M_psd": M_cur,
            "D_val": D_cur,
            "W_fast": W_next,
            "surprise": surprise_vec,
            "step_scale": step_scale,
        }
        if return_diagnostics:
            ret["proj_sat_rate_ai"] = sat_rate_ai
            if attn_b0 is not None:
                ret["attn_b0"] = attn_b0
        return ret

    @torch.no_grad()
    def project_r_echo_and_drv_caps(self, r_echo_cap: float = 0.50, drv_fro_cap: float = DRV_RADIUS_CAP_V180) -> dict[str, float]:
        """Explicit M9 Tight J-Cert Projection enforcing `r_echo <= r_echo_cap` on ALL core blocks & `||dr_v.W||_F <= drv_fro_cap`."""
        r_echo_val = 0.0
        if self.use_ar_uloop:
            for blk in self.blocks:
                if not getattr(blk, "use_ar_uloop", False):
                    continue
                lam_v, kap_v = blk.effective_ar_params()
                lam_f, kap_f = float(lam_v.item()), float(kap_v.item())
                r_echo = (1.0 - lam_f) + 0.5 * kap_f
                if r_echo > r_echo_cap:
                    min_lam = min(0.74, max(lam_f, 1.0 - max(0.05, r_echo_cap - 0.04)))
                    if min_lam > lam_f:
                        sig_t = min(0.999, max(1e-4, (min_lam - 0.30) / 0.45))
                        blk.ar_lam_raw.fill_(math.log(sig_t / (1.0 - sig_t)))
                        lam_f = min_lam
                    max_kap = max(1e-4, 2.0 * (r_echo_cap - (1.0 - lam_f)))
                    if kap_f > max_kap:
                        sig_k = min(0.999, max(1e-4, max_kap / 0.25))
                        blk.ar_kap_raw.fill_(math.log(sig_k / (1.0 - sig_k)))
                        kap_f = max_kap
                lam_v2, kap_v2 = blk.effective_ar_params()
                r_echo_val = max(r_echo_val, float((1.0 - lam_v2.item()) + 0.5 * kap_v2.item()))
        drv_fro = 0.0
        if self.delta_rule_dim > 0:
            w_fro = float(self.dr_v.weight.float().norm().item())
            if w_fro > drv_fro_cap and w_fro > 1e-6:
                self.dr_v.weight.mul_(drv_fro_cap / w_fro)
            drv_fro = float(self.dr_v.weight.float().norm().item())
        return {"r_echo": round(r_echo_val, 5), "drv_fro": round(drv_fro, 4)}


# ---------------------------------------------------------------------------
# 4. Stage 3: `DynaSeam-v2` (2-Head Cross-Chunk Transition SA + 68 B DS-TitanGuard)
# ---------------------------------------------------------------------------

class DSTitanGuardAggregatorV180(nn.Module):
    """Stage-3 `DynaSeam-v2`: 2-Head Cross-Chunk Transition Self-Attention (`64-d`, AI-only!) + `68 B DS-TitanGuard`.

    - Cross-Chunk Transition SA lets every chunk compare style against all other valid chunks (`H-A-H` sandwiches!).
    - Pure Opset-17 `MatMul + Softmax`, `Tile=Loop=If=NonZero=TopK=0`.
    - `68 B` (`17`-param) causal EMA `DS-TitanGuard` (`m_1 === 0.0`, Version-A safe tie-break).
    - Promo branch is strictly disjoint -> `F6 === 0.0` bit-exact!
    """

    def __init__(self, ai_dim: int = AI_END_V130, pr_dim: int = PR_EMB_DIM_V130, sa_dim: int = 64) -> None:
        super().__init__()
        self.sa_dim = int(sa_dim)
        self.sa_heads = 2
        self.sa_hd = self.sa_dim // self.sa_heads

        # AI-only 2-head Cross-Chunk Transition SA (~25 KiB W8, zero-init out so init = pure residual!)
        self.chunk_sa_in = QuantLinearV130(ai_dim, self.sa_dim, bits=8)
        self.chunk_sa_qkv = nn.Linear(self.sa_dim, self.sa_dim * 3, bias=False)
        self.chunk_sa_o = nn.Linear(self.sa_dim, ai_dim, bias=False)
        nn.init.zeros_(self.chunk_sa_o.weight)
        self.chunk_sa_norm = nn.LayerNorm(ai_dim)

        self.long_ai_attn = nn.Sequential(nn.Linear(ai_dim + CHUNK_META_DIM_V11 + 2, 32), nn.Tanh(), nn.Linear(32, 1))
        self.long_pr_attn = nn.Sequential(nn.Linear(pr_dim + CHUNK_META_DIM_V11 + 2, 32), nn.Tanh(), nn.Linear(32, 1))
        self.long_ai_head = nn.Linear(ai_dim + 3, 1)
        self.long_pr_head = nn.Linear(pr_dim + 3, 1)

        # Exactly 17 FP32 params = 68 bytes!
        self.titan_w_dir = nn.Parameter(torch.zeros(16))
        self.titan_b_dir = nn.Parameter(torch.tensor(0.0))

    def _cross_chunk_ai_sa(self, chunk_emb_ai: torch.Tensor, chunk_valid: torch.Tensor) -> torch.Tensor:
        B, C, _ = chunk_emb_ai.shape
        vm = chunk_valid.float()
        h = F.silu(self.chunk_sa_in(chunk_emb_ai))
        q, k, v = self.chunk_sa_qkv(h).chunk(3, dim=-1)
        qh = q.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        kh = k.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        vh = v.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        sc = (torch.matmul(qh, kh.transpose(-2, -1)) * (self.sa_hd ** -0.5)).masked_fill(vm[:, None, None, :] < 0.5, -1e4)
        at = torch.softmax(sc.float(), dim=-1).to(chunk_emb_ai.dtype)
        ctx = torch.matmul(at, vh).transpose(1, 2).reshape(B, C, self.sa_dim)
        return self.chunk_sa_norm(chunk_emb_ai + self.chunk_sa_o(ctx)) * vm.to(chunk_emb_ai.dtype).unsqueeze(-1)

    def compute_titan_surprise(
        self, chunk_emb_ai: torch.Tensor, chunk_meta: torch.Tensor, chunk_valid: torch.Tensor
    ) -> torch.Tensor:
        """Vectorized O(C) causal EMA Delta-Rule surprise (`m_1 === 0.0`, zero ONNX Loop!)."""
        B, C, D = chunk_emb_ai.shape
        vm = chunk_valid.float()
        q_frac = chunk_meta[..., 3].clamp(0.0, 1.0)
        g = D // 16
        sk = _clamp_unit_norm(chunk_emb_ai[:, :, : g * 16].reshape(B, C, 16, g).mean(dim=-1))
        idx = torch.arange(C, device=chunk_emb_ai.device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        strict_past = (diff >= 1.0).float()
        w_mat = torch.pow(0.65, (diff - 1.0).clamp_min(0.0)) * strict_past
        w_eff = w_mat.unsqueeze(0) * vm.unsqueeze(1)
        w_den = w_eff.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pred_sk = torch.matmul(w_eff / w_den, sk)
        has_past = (w_eff.sum(dim=-1) > 1e-4).float()
        res_e = (sk - pred_sk) * has_past.unsqueeze(-1)
        res_norm = res_e.norm(dim=-1)
        u_dir = F.linear(res_e, self.titan_w_dir.unsqueeze(0), self.titan_b_dir.unsqueeze(0))[..., 0]
        j_c = F.relu(res_norm + u_dir) * (1.0 - q_frac) * vm * has_past
        return j_c.max(dim=1).values

    def forward(
        self,
        chunk_emb_ai: torch.Tensor,
        chunk_emb_pr: torch.Tensor,
        chunk_lg_ai: torch.Tensor,
        chunk_lg_pr: torch.Tensor,
        chunk_meta: torch.Tensor,
        chunk_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vm = chunk_valid.float()
        q_frac = chunk_meta[..., 3].clamp(0.0, 1.0)
        emb_ai_ctx = self._cross_chunk_ai_sa(chunk_emb_ai, chunk_valid)

        ai_in = torch.cat([emb_ai_ctx, chunk_meta, chunk_lg_ai.unsqueeze(-1), (1.0 - q_frac).unsqueeze(-1)], dim=-1)
        a_w = (self.long_ai_attn(ai_in)[..., 0] + 0.35 * chunk_lg_ai.clamp(-4.0, 4.0) * (1.0 - q_frac) - 2.0 * q_frac).masked_fill(vm < 0.5, -1e4)
        a_w = torch.softmax(a_w.float(), dim=-1).to(emb_ai_ctx.dtype)
        ai_ctx = (emb_ai_ctx * a_w.unsqueeze(-1)).sum(dim=1)
        ai_max = (chunk_lg_ai * (1.0 - 0.5 * q_frac)).masked_fill(vm < 0.5, -1e4).max(dim=1).values
        ai_mean = (chunk_lg_ai * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        ai_wmean = (chunk_lg_ai * a_w).sum(dim=1)
        doc_ai = ai_wmean + 1.8 * torch.tanh(
            self.long_ai_head(torch.cat([ai_ctx, ai_max.unsqueeze(-1), ai_mean.unsqueeze(-1), ai_wmean.unsqueeze(-1)], dim=-1))[..., 0] / 1.8
        )
        # TitanGuard computes directional surprise on raw chunk_emb_ai (strictly causal across chunks!)
        titan_max = self.compute_titan_surprise(chunk_emb_ai, chunk_meta, chunk_valid)

        # Strictly isolated Promo aggregation (NEVER touches AI -> F6 === 0.0!)
        pr_in = torch.cat([chunk_emb_pr, chunk_meta, chunk_lg_pr.unsqueeze(-1), (1.0 - q_frac).unsqueeze(-1)], dim=-1)
        p_w = (self.long_pr_attn(pr_in)[..., 0] + 0.35 * chunk_lg_pr.clamp(-4.0, 4.0)).masked_fill(vm < 0.5, -1e4)
        p_w = torch.softmax(p_w.float(), dim=-1).to(chunk_emb_pr.dtype)
        pr_ctx = (chunk_emb_pr * p_w.unsqueeze(-1)).sum(dim=1)
        pr_max = chunk_lg_pr.masked_fill(vm < 0.5, -1e4).max(dim=1).values
        pr_mean = (chunk_lg_pr * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        pr_wmean = (chunk_lg_pr * p_w).sum(dim=1)
        doc_pr = pr_wmean + 1.8 * torch.tanh(
            self.long_pr_head(torch.cat([pr_ctx, pr_max.unsqueeze(-1), pr_mean.unsqueeze(-1), pr_wmean.unsqueeze(-1)], dim=-1))[..., 0] / 1.8
        )
        return doc_ai, doc_pr, titan_max


# ---------------------------------------------------------------------------
# 5. Full `MeguvizV180MesospherePrimeModel`
# ---------------------------------------------------------------------------

class MeguvizV180MesospherePrimeModel(nn.Module):
    """Unified `v1.8.0-MesospherePrime` 4-Stage Recurrent Dual-Axis Detector (`<= 5.00 MiB`, pure-FP32 Opset-17)."""

    def __init__(
        self,
        arch: str = "prime",
        vocab_size: int = 12000,
        max_len: int = MAX_LEN_V140,
        head_len: int = HEAD_LEN_V140,
        style_dim: int = STYLE_FEAT_DIM_V11,
        style_era_dropout_p: float = 0.15,
        use_discourse_ops: bool = True,
        use_ar_uloop: bool = True,
        use_step_lora: bool = True,
        step_lora_r: int = 8,
        use_delta_rule: bool = True,
        use_b2b_hopfield: bool = True,
        use_m6_ph: bool = True,
        use_m7_cnma_uisr: bool = True,
        lardo_w8_core: bool = True,
        use_local_charlm_inject: bool = True,
        pnbr_protect_tau: float = 3.0,
        rtd_w8_top_layers: int = 0,
    ) -> None:
        super().__init__()
        if arch not in ARCH_PRESETS_V180:
            raise ValueError(f"Unknown arch={arch}; choose from {sorted(ARCH_PRESETS_V180)}")
        cfg = dict(ARCH_PRESETS_V180[arch])
        self.arch = str(arch)
        self.cfg = cfg
        self.dim = int(cfg["dim"])
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.head_len = int(head_len)
        self.style_dim = int(style_dim)
        self.style_era_dropout_p = float(style_era_dropout_p)
        self.use_discourse_ops = bool(use_discourse_ops)
        self.use_ar_uloop = bool(use_ar_uloop)
        self.use_step_lora = bool(use_step_lora)
        self.step_lora_r = int(step_lora_r) if self.use_step_lora else 0
        self.use_delta_rule = bool(use_delta_rule)
        self.use_b2b_hopfield = bool(use_b2b_hopfield)
        self.use_m6_ph = bool(use_m6_ph)
        self.use_m7_cnma_uisr = bool(use_m7_cnma_uisr)
        self.lardo_w8_core = bool(lardo_w8_core)
        self.use_local_charlm_inject = bool(use_local_charlm_inject)
        self.pnbr_protect_tau = float(pnbr_protect_tau)
        self.rtd_w8_top_layers = max(0, int(rtd_w8_top_layers))
        self.engram_buckets = int(cfg["engram_buckets"])
        self.r0_b2 = int(cfg["r0_b2"])
        self.r0_b3 = int(cfg["r0_b3"])
        self.r0_hid = int(cfg["r0_hid"])
        self.r0_d_emb = int(cfg["r0_d_emb"])
        self.r0_stages = int(cfg["r0_stages"])
        self.word_emb_dim = int(cfg["word_emb_dim"])
        self.use_rtd_stem = bool(cfg.get("rtd_stem", False))
        self.rtd_heads = int(cfg.get("rtd_heads", 4))

        D = self.dim
        core_bits = 8 if self.lardo_w8_core else 4

        # Stage 0: Born-Again R0-Turbo v2 + Upgraded APD-v2
        self.rung0 = ApexCharTurboRung0V180(
            b2=self.r0_b2, b3=self.r0_b3, hid=self.r0_hid, d_emb=self.r0_d_emb, stages=self.r0_stages
        )
        self.apd_exit_head = APDv2ExitHeadV180()

        # Stage 1: Either Pretrained ELECTRA-180G-Small RTD Stem (`arch in {"rtd","rtd6","rtd6pro"}`) OR Factorized BPE + DWConv Prelude!
        if self.use_rtd_stem:
            emb_gs = int(cfg.get("rtd_emb_gs", 64))
            self.word_emb_a = QuantEmbeddingV130(vocab_size, self.word_emb_dim, bits=4, padding_idx=0, group_size=emb_gs)
            self.rtd_pos_emb = nn.Parameter(torch.randn(1, max_len, self.word_emb_dim) * 0.02)
            self.rtd_emb_ln = nn.LayerNorm(self.word_emb_dim, eps=1e-12)
            self.word_emb_p = QuantLinearV130(self.word_emb_dim, D, bias=True, bits=8)
            self.rtd_sidecar_gate = nn.Parameter(torch.tensor(0.10))
        else:
            self.word_emb_a = QuantEmbeddingV130(vocab_size, self.word_emb_dim, bits=4, padding_idx=0)
            self.word_emb_p = QuantLinearV130(self.word_emb_dim, D, bias=False, bits=8)
            self.pos_emb = nn.Parameter(torch.randn(1, max_len, D) * 0.02)
            self.emb_norm = nn.LayerNorm(D)
        self.engram_emb = QuantEmbeddingV130(self.engram_buckets, 16, bits=4, padding_idx=0)
        self.engram_p = QuantLinearV130(16, D, bias=False, bits=8)

        self.local_lm_u = nn.Linear(LOCAL_CHARLM_DIM_V150, D, bias=False)
        self.local_lm_gate = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.normal_(self.local_lm_u.weight, std=0.01)

        if self.use_discourse_ops:
            self.quote_scope_proj = nn.Linear(QUOTE_SCOPE_DIM_V161, D, bias=False)
            nn.init.normal_(self.quote_scope_proj.weight, std=0.02)
            self.disc_ai_down = QuantLinearV130(D, 32, bits=8)
            self.disc_ai_ord3 = SelectiveOrder3CumSum(d_in=32, n_triples=4)
            self.disc_ai_pos = CheapD08PositionMoments(d_in=32, n_channels=4)
            self.disc_ai_proj = nn.Sequential(nn.LayerNorm(44), nn.Linear(44, 32), nn.SiLU())
            self.disc_ai_gate = nn.Parameter(torch.tensor(0.25))
            self.disc_ai_to_slow = QuantLinearV130(32, D, bias=False, bits=8)
            self.disc_pr_down = QuantLinearV130(D, 32, bits=8)
            self.disc_pr_ord3 = SelectiveOrder3CumSum(d_in=32, n_triples=2)
            self.disc_pr_pos = CheapD08PositionMoments(d_in=32, n_channels=2)
            self.disc_pr_proj = nn.Sequential(nn.LayerNorm(22), nn.Linear(22, 32), nn.SiLU())
            self.disc_pr_gate = nn.Parameter(torch.tensor(0.25))

        if self.use_rtd_stem:
            ffn_gs = int(cfg.get("rtd_ffn_gs", 64))
            n_pre = int(cfg["prelude_layers"])
            self.prelude_blocks = nn.ModuleList([
                PadExactRTDTransformerBlockV182(
                    dim=D, num_heads=self.rtd_heads, ffn_dim=int(cfg["prelude_ffn"]),
                    bits=(8 if (self.rtd_w8_top_layers > 0 and li >= n_pre - self.rtd_w8_top_layers) else 4),
                    group_size=64, ffn_group_size=ffn_gs, eps=1e-12,
                )
                for li in range(n_pre)
            ])
        else:
            self.prelude_blocks = nn.ModuleList([
                PadExactStratospherePreludeBlockV160(dim=D, ffn_dim=int(cfg["prelude_ffn"]), use_global_se=bool(cfg["prelude_global_se"]))
                for _ in range(int(cfg["prelude_layers"]))
            ])
        self.h_tok_norm = nn.LayerNorm(D)
        self.haar_k_proj = QuantLinearV130(D, 64, bias=False, bits=4)
        self.haar_v_proj = QuantLinearV130(D, 64, bias=False, bits=4)

        self.pr_attr_attn = nn.Sequential(nn.Linear(D, 48), nn.Tanh(), nn.Linear(48, 1))
        self.r1_style_ai = nn.Sequential(nn.LayerNorm(style_dim - 8), nn.Linear(style_dim - 8, 32), nn.SiLU())
        self.r1_style_pr = nn.Sequential(nn.LayerNorm(style_dim), nn.Linear(style_dim, 32), nn.SiLU())
        self.r1_ai_head = nn.Sequential(nn.Linear(D + 32 + 32, 64), nn.SiLU(), nn.Linear(64, 1))
        self.r1_promo_head = nn.Sequential(nn.Linear(D + 32 + 32, 64), nn.SiLU(), nn.Linear(64, 1))

        # Script-Gated M6 P_H (cures M03_ja_human_casual OOV perplexity false alarms!)
        self.m6_ph_proj = nn.Sequential(nn.LayerNorm(M6_PH_DIM_V170), nn.Linear(M6_PH_DIM_V170, 32), nn.SiLU())
        self.m6_script_gate = nn.Linear(M7_SURF_DIM_V170, 32)

        # Stage 2: `DreamCore_180^Prime`
        core_w8_eff = self.lardo_w8_core and (not bool(cfg.get("core_w4", False)))
        self.core = MesosphereLoopCoreV180(
            dim=D, ffn_dim=int(cfg["ffn_dim"]), num_heads=int(cfg["num_heads"]),
            d_kv=int(cfg["d_kv"]), kv_heads=int(cfg["kv_heads"]),
            n_slow=int(cfg["n_slow"]), n_pros=int(cfg["n_pros"]), n_def=int(cfg["n_def"]), n_span=int(cfg["n_span"]),
            core_depth=int(cfg["core_depth"]), use_ar_uloop=self.use_ar_uloop,
            use_step_lora=self.use_step_lora, step_lora_r=self.step_lora_r,
            use_delta_rule=self.use_delta_rule, delta_rule_dim=DELTA_RULE_DIM_V170,
            r_cap=SLOT_R_CAP_V160, lardo_w8_core=core_w8_eff,
        )

        # Per-Modality Pre-Concat LayerNorms (eliminates 81x static blowout!)
        self.ln_slow = nn.LayerNorm(D)
        self.ln_h0 = nn.LayerNorm(D)
        self.ln_pros = nn.LayerNorm(D)
        self.ln_def = nn.LayerNorm(D)
        self.ln_pd = nn.LayerNorm(D)
        self.ln_st_ai = nn.LayerNorm(32)
        self.ln_zc_ai = nn.LayerNorm(32)
        self.ln_m6 = nn.LayerNorm(32)

        coda_bits = 4 if bool(cfg.get("coda_w4", False)) else core_bits
        self.coda_shared = QuantLinearV130(D * 2, SHARED_END_V130, bits=coda_bits)
        self.coda_ai_priv = QuantLinearV130(D * 3 + 32 + 32 + 32, AI_END_V130 - SHARED_END_V130, bits=coda_bits)
        self.coda_pr_priv = QuantLinearV130(D * 2 + 32 + 32, EMB_DIM_V130 - AI_END_V130, bits=coda_bits)
        self.emb_norm_sh = nn.LayerNorm(SHARED_END_V130)
        self.emb_norm_ai = nn.LayerNorm(AI_END_V130 - SHARED_END_V130)
        self.emb_norm_pr = nn.LayerNorm(EMB_DIM_V130 - AI_END_V130)

        # `B2b` Detached Residual Dual-Manifold P99 Witness (ZERO mutation of `emb_ai`!)
        self.b2b_hopfield = ResidualDualHopfieldV180(AI_END_V130, d_proto=64, n_proto=8) if self.use_b2b_hopfield else None
        self.cnma_r = CNMAResidualCalibratorV170() if self.use_m7_cnma_uisr else None
        self.uisr_res = UISRResidualV170() if self.use_m7_cnma_uisr else None

        self.cbm_ai_enc = nn.Linear(AI_END_V130, CBM_AI_K_V130)
        self.cbm_ai_tau = nn.Parameter(torch.full((CBM_AI_K_V130,), 0.25))
        self.cbm_ai_to_logit = nn.Linear(CBM_AI_K_V130, 1, bias=False)
        self.cbm_pr_enc = nn.Linear(PR_EMB_DIM_V130, CBM_PR_K_V130)
        self.cbm_pr_tau = nn.Parameter(torch.full((CBM_PR_K_V130,), 0.25))
        self.cbm_pr_to_logit = nn.Linear(CBM_PR_K_V130, 1, bias=False)

        self.ai_head = SoftBallLogitNormHeadV121(AI_END_V130, init_r_cap=10.0)
        self.promo_head = SoftBallLogitNormHeadV121(PR_EMB_DIM_V130, init_r_cap=10.0)
        self.promo_sub4_head = nn.Linear(PR_EMB_DIM_V130, 4)

        # Protected `PNBR-R` Zero-Static-Skip Nested Boosting Head
        self.ln_ds_slow = nn.LayerNorm(D)
        self.ln_ds_pd = nn.LayerNorm(D)
        pnbr_in_dim = D * 2 + 1 + max(1, self.core.delta_rule_dim) + 3
        self.pnbr_head = nn.Sequential(
            QuantLinearV130(pnbr_in_dim, 128, bits=8),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.pnbr_head[-1].weight)
        nn.init.zeros_(self.pnbr_head[-1].bias)
        self.pnbr_cap = nn.Parameter(torch.tensor(1.2))

        self.halt_utility_head = nn.Sequential(
            nn.Linear(AI_END_V130 * 2 + 6, 48), nn.SiLU(), nn.Linear(48, 1), nn.Softplus()
        )
        # Initialize halt bias negative (~softplus(-2.5)=0.079) so confident T1 samples quickly learn < 0.015!
        nn.init.constant_(self.halt_utility_head[-2].bias, -2.5)
        self.long_agg = DSTitanGuardAggregatorV180(AI_END_V130, PR_EMB_DIM_V130, sa_dim=64)

        self._compiled_r0: Any = None
        self._compiled_prelude_t1: Any = None
        self._compiled_loop_step: Any = None

    def enable_torch_compile(self, mode: str = "default", dynamic: bool = True) -> bool:
        try:
            self._compiled_r0 = torch.compile(self.forward_r0, mode=mode, dynamic=dynamic)
            self._compiled_prelude_t1 = torch.compile(self.forward_prelude_and_t1, mode=mode, dynamic=dynamic)
            self._compiled_loop_step = torch.compile(self.forward_loop_step, mode=mode, dynamic=dynamic)
            return True
        except Exception:
            self._compiled_r0 = self._compiled_prelude_t1 = self._compiled_loop_step = None
            return False

    def disable_torch_compile(self) -> None:
        self._compiled_r0 = self._compiled_prelude_t1 = self._compiled_loop_step = None

    @torch.no_grad()
    def load_pretrained_electra_rtd_stem(self, hf_id: str, keep_orig_ids: list[int]) -> dict[str, Any]:
        """Load exact pretrained ELECTRA-180G-Small RTD embeddings + bottom `prelude_layers` Transformer blocks."""
        if not self.use_rtd_stem:
            raise RuntimeError("load_pretrained_electra_rtd_stem requires arch='rtd' (rtd_stem=True).")
        from transformers import AutoModel

        try:
            src = AutoModel.from_pretrained(hf_id, dtype=torch.float32)
        except TypeError:
            src = AutoModel.from_pretrained(hf_id, torch_dtype=torch.float32)
        src.eval()
        dev = self.word_emb_a.weight.device
        dt = self.word_emb_a.weight.dtype

        idx_t = torch.tensor(keep_orig_ids, dtype=torch.long)
        assert len(keep_orig_ids) == self.vocab_size, f"keep_orig_ids len={len(keep_orig_ids)} != vocab_size={self.vocab_size}"
        w_emb = src.embeddings.word_embeddings.weight.detach()[idx_t].clone()
        w_emb[0].zero_()  # padding_idx=0
        self.word_emb_a.weight.copy_(w_emb.to(device=dev, dtype=dt))

        pos_w = src.embeddings.position_embeddings.weight.detach()[: self.max_len]
        tt_w = src.embeddings.token_type_embeddings.weight.detach()[0:1]
        self.rtd_pos_emb.copy_((pos_w + tt_w).unsqueeze(0).to(device=dev, dtype=dt))
        self.rtd_emb_ln.weight.copy_(src.embeddings.LayerNorm.weight.detach().to(device=dev, dtype=dt))
        self.rtd_emb_ln.bias.copy_(src.embeddings.LayerNorm.bias.detach().to(device=dev, dtype=dt))

        if hasattr(src, "embeddings_project") and src.embeddings_project is not None:
            self.word_emb_p.weight.copy_(src.embeddings_project.weight.detach().to(device=dev, dtype=dt))
            if self.word_emb_p.bias is not None and src.embeddings_project.bias is not None:
                self.word_emb_p.bias.copy_(src.embeddings_project.bias.detach().to(device=dev, dtype=dt))

        n_loaded = 0
        for li, blk in enumerate(self.prelude_blocks):
            sl = src.encoder.layer[li]
            blk.q_proj.weight.copy_(sl.attention.self.query.weight.detach().to(device=dev, dtype=dt))
            blk.q_proj.bias.copy_(sl.attention.self.query.bias.detach().to(device=dev, dtype=dt))
            blk.k_proj.weight.copy_(sl.attention.self.key.weight.detach().to(device=dev, dtype=dt))
            blk.k_proj.bias.copy_(sl.attention.self.key.bias.detach().to(device=dev, dtype=dt))
            blk.v_proj.weight.copy_(sl.attention.self.value.weight.detach().to(device=dev, dtype=dt))
            blk.v_proj.bias.copy_(sl.attention.self.value.bias.detach().to(device=dev, dtype=dt))
            blk.o_proj.weight.copy_(sl.attention.output.dense.weight.detach().to(device=dev, dtype=dt))
            blk.o_proj.bias.copy_(sl.attention.output.dense.bias.detach().to(device=dev, dtype=dt))
            blk.attn_ln.weight.copy_(sl.attention.output.LayerNorm.weight.detach().to(device=dev, dtype=dt))
            blk.attn_ln.bias.copy_(sl.attention.output.LayerNorm.bias.detach().to(device=dev, dtype=dt))
            blk.ffn_up.weight.copy_(sl.intermediate.dense.weight.detach().to(device=dev, dtype=dt))
            blk.ffn_up.bias.copy_(sl.intermediate.dense.bias.detach().to(device=dev, dtype=dt))
            blk.ffn_down.weight.copy_(sl.output.dense.weight.detach().to(device=dev, dtype=dt))
            blk.ffn_down.bias.copy_(sl.output.dense.bias.detach().to(device=dev, dtype=dt))
            blk.ffn_ln.weight.copy_(sl.output.LayerNorm.weight.detach().to(device=dev, dtype=dt))
            blk.ffn_ln.bias.copy_(sl.output.LayerNorm.bias.detach().to(device=dev, dtype=dt))
            n_loaded += 1

        del src
        return {
            "hf_id": hf_id,
            "loaded_rtd_layers": n_loaded,
            "vocab_size": self.vocab_size,
            "word_emb_dim": self.word_emb_dim,
            "hidden_dim": self.dim,
        }

    @staticmethod
    def compute_support_gate(support_pairs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((support_pairs.float() - 14.0) / 4.0)

    def _pool_promo_attr(self, h_tok: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        m = attention_mask.float()
        w = torch.softmax(self.pr_attr_attn(h_tok)[..., 0].masked_fill(m < 0.5, -1e4).float(), dim=-1).to(h_tok.dtype)
        return (h_tok * w.unsqueeze(-1)).sum(dim=1)

    def _readout_t1(
        self,
        slots: torch.Tensor,
        h_pool_0: torch.Tensor,
        pr_attr_0: torch.Tensor,
        st_ai: torch.Tensor,
        st_pr: torch.Tensor,
        z_char: torch.Tensor,
        m6_ph_emb: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
        g_sup: torch.Tensor,
        detach_b2b_query: bool = False,
    ) -> dict[str, torch.Tensor]:
        ns, n_pr_s, n_ai = self.core.n_slow, self.core.n_pros, self.core.n_ai_slots
        slow_p = self.ln_slow(slots[:, :ns, :].mean(dim=1))
        pros_p = self.ln_pros(slots[:, ns : ns + n_pr_s, :].mean(dim=1))
        def_p = self.ln_def(slots[:, ns + n_pr_s : n_ai, :].mean(dim=1))
        pd_p = self.ln_pd(pros_p - def_p)
        span_p = slots[:, n_ai : self.core.n_slots, :].mean(dim=1)

        z_sh = self.emb_norm_sh(self.coda_shared(torch.cat([slow_p, self.ln_h0(h_pool_0)], dim=-1)))
        z_ai_p = self.emb_norm_ai(self.coda_ai_priv(torch.cat([
            pros_p, def_p, pd_p, self.ln_st_ai(st_ai), self.ln_zc_ai(z_char[:, :32]), self.ln_m6(m6_ph_emb)
        ], dim=-1)))
        z_pr_p = self.emb_norm_pr(self.coda_pr_priv(torch.cat([
            span_p, pr_attr_0, st_pr, z_char[:, 32:R0_ZCHAR_DIM_V130]
        ], dim=-1)))

        emb_ai = torch.cat([z_sh, z_ai_p], dim=-1)
        emb_pr = torch.cat([z_sh, z_pr_p], dim=-1)

        # Pure DreamCore SoftBall + CBM logit (`emb_ai` NEVER mutated by B2b!)
        c_ai_sp = F.relu(self.cbm_ai_enc(emb_ai) - self.cbm_ai_tau.clamp(0.0, 2.0))
        c_pr_sp = F.relu(self.cbm_pr_enc(emb_pr) - self.cbm_pr_tau.clamp(0.0, 2.0))
        lg_ai_base = self.ai_head(emb_ai) + 0.15 * self.cbm_ai_to_logit(c_ai_sp)[..., 0]

        # `B2b` Detached Residual Dual-Manifold P99 Witness (`|delta_hop| <= 0.85`!)
        if self.b2b_hopfield is not None:
            delta_hop, hop_witness = self.b2b_hopfield(emb_ai, g_sup, detach_query=detach_b2b_query)
            lg_ai = lg_ai_base + delta_hop
        else:
            delta_hop = torch.zeros_like(lg_ai_base)
            hop_witness = torch.zeros((emb_ai.shape[0], 3), device=emb_ai.device, dtype=emb_ai.dtype)
            lg_ai = lg_ai_base

        dz_cnma = torch.zeros_like(lg_ai)
        du_uisr = torch.zeros_like(lg_ai)
        if self.cnma_r is not None:
            dz_cnma = self.cnma_r(m7_surf.to(lg_ai.dtype))
            lg_ai = lg_ai + dz_cnma
        if self.uisr_res is not None:
            du_uisr = self.uisr_res(m7_uisr.to(lg_ai.dtype))
            lg_ai = lg_ai + du_uisr

        lg_pr = self.promo_head(emb_pr) + 0.15 * self.cbm_pr_to_logit(c_pr_sp)[..., 0]
        return {
            "logit_ai": lg_ai,
            "logit_ai_base": lg_ai_base,
            "delta_hop": delta_hop,
            "logit_promo": lg_pr,
            "promo_sub4_logit": self.promo_sub4_head(emb_pr),
            "emb_ai": emb_ai,
            "emb_pr": emb_pr,
            "hop_witness": hop_witness,
            "dz_cnma": dz_cnma,
            "du_uisr": du_uisr,
        }

    def _predict_utility(
        self,
        emb_ai_cur: torch.Tensor,
        emb_ai_prev: torch.Tensor,
        logit_ai_cur: torch.Tensor,
        logit_ai_prev: torch.Tensor,
        disagree_dt: torch.Tensor,
        g_sup: torch.Tensor,
    ) -> torch.Tensor:
        dt_c = disagree_dt.detach().clamp(-12.0, 12.0)
        sc = torch.stack([
            logit_ai_cur.detach(),
            (logit_ai_cur - logit_ai_prev).detach(),
            logit_ai_cur.detach().abs(),
            dt_c,
            dt_c.abs(),
            g_sup.detach(),
        ], dim=-1)
        hin = torch.cat([emb_ai_cur.detach(), (emb_ai_cur - emb_ai_prev).detach(), sc], dim=-1)
        return self.halt_utility_head(hin)[..., 0]

    def forward_r0(
        self,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        mask: torch.Tensor,
        feats: torch.Tensor,
        m6_ph: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        o = self.rung0(c1, c2, c3, mask, feats, m6_ph, m7_surf, m7_uisr)
        sup_norm = feats[:, R0_STRUCT_DIM_V140 - 1].to(o["z_char"].dtype)
        apd_lg = self.apd_exit_head(o["z_char"][:, :32], o["logit_ai_r0"], sup_norm, m7_surf, m6_ph)
        o["apd_exit_logit"] = apd_lg
        o["p_apd_safe"] = torch.sigmoid(apd_lg)
        return o

    def forward_prelude_and_t1(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        style_feats: torch.Tensor,
        engram_ids: torch.Tensor,
        local_charlm: torch.Tensor,
        z_char: torch.Tensor,
        support_pairs: torch.Tensor,
        quote_scope: torch.Tensor,
        m6_ph: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
        return_diagnostics: bool = False,
        detach_b2b_query: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, L = input_ids.shape
        m = attention_mask.float()
        g_sup = self.compute_support_gate(support_pairs).to(style_feats.dtype)
        # Decoupled loop support gate (floor=0.35 -> cures D04 short stealth AI throttling!)
        g_sup_loop = (0.35 + 0.65 * g_sup).to(style_feats.dtype)

        st = style_feats.clone()
        if self.training and self.style_era_dropout_p > 0.0:
            keep = (torch.rand((B, 1), device=st.device) >= self.style_era_dropout_p).to(st.dtype)
            st[:, :40] = st[:, :40] * keep

        if self.use_rtd_stem:
            # Pure pretrained ELECTRA-180G-Small RTD stem FIRST (100% uncorrupted at step 0!),
            # then smoothly graft our Bilibili Engram + Local CharLM + Quote Scope sidecars on top!
            m_act = attention_mask.to(style_feats.dtype).unsqueeze(-1)
            e_rtd = self.rtd_emb_ln(self.word_emb_a(input_ids) + self.rtd_pos_emb[:, :L, :])
            h_tok = self.word_emb_p(e_rtd) * m_act
            for blk in self.prelude_blocks:
                h_tok = blk(h_tok, attention_mask)
            side = self.engram_p(self.engram_emb(engram_ids)) * m_act
            if self.use_local_charlm_inject:
                loc_eff = local_charlm.to(h_tok.dtype)
                hits_4 = loc_eff[..., 4:8]
                has_hi_hit = (hits_4[..., 1:4].max(dim=-1, keepdim=True).values > 1e-4).to(h_tok.dtype)
                g_loc = torch.sigmoid(self.local_lm_gate(hits_4) - 1.0) * has_hi_hit * m_act
                side = side + g_loc * self.local_lm_u(loc_eff)
            if self.use_discourse_ops:
                side = side + self.quote_scope_proj(quote_scope.to(h_tok.dtype)) * m_act
            h_tok = self.h_tok_norm(h_tok + torch.tanh(self.rtd_sidecar_gate).to(h_tok.dtype) * side) * m_act
        else:
            pos = self.pos_emb[:, :L, :]
            h_sem_raw = self.emb_norm(
                self.word_emb_p(self.word_emb_a(input_ids))
                + self.engram_p(self.engram_emb(engram_ids))
                + pos
            )
            m_act = attention_mask.to(h_sem_raw.dtype).unsqueeze(-1)
            h_sem = h_sem_raw * m_act

            if self.use_local_charlm_inject:
                loc_eff = local_charlm.to(h_sem.dtype)
                hits_4 = loc_eff[..., 4:8]
                has_hi_hit = (hits_4[..., 1:4].max(dim=-1, keepdim=True).values > 1e-4).to(h_sem.dtype)
                g_loc = torch.sigmoid(self.local_lm_gate(hits_4) - 1.0) * has_hi_hit * m_act
                x = (h_sem + g_loc * self.local_lm_u(loc_eff)) * m_act
            else:
                x = h_sem

            if self.use_discourse_ops:
                x = (x + self.quote_scope_proj(quote_scope.to(x.dtype)) * m_act) * m_act

            h_tok = x
            for blk in self.prelude_blocks:
                h_tok = blk(h_tok, attention_mask)
            h_tok = self.h_tok_norm(h_tok) * m_act

        # Pure Opset-17 dynamic Mod+Pad for odd/even Haar (`If=0`, `P1 === 0.0`!)
        m_tok = attention_mask.to(h_tok.dtype)
        pad_r = L % 2
        hp = F.pad(h_tok, (0, 0, 0, pad_r))
        mp = F.pad(m_tok, (0, pad_r))
        m_even = mp[:, 0::2]
        h_diff = (hp[:, 0::2, :] - hp[:, 1::2, :]) * m_even.unsqueeze(-1)
        k_haar = self.haar_k_proj(h_diff) * m_even.unsqueeze(-1)
        v_haar = self.haar_v_proj(h_diff) * m_even.unsqueeze(-1)
        haar_mask = m_even

        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_pool_0 = (h_tok.float().sum(dim=1) / denom).to(h_tok.dtype)
        pr_attr_0 = self._pool_promo_attr(h_tok, attention_mask)
        st_ai = self.r1_style_ai(st[:, : self.style_dim - 8]) * g_sup.unsqueeze(-1)
        st_pr = self.r1_style_pr(st[:, : self.style_dim])

        # Script-Gated M6 P_H (attenuates ZH CharLM OOV spike on JA/EN comments!)
        if self.use_m6_ph:
            m6_ph_emb = torch.sigmoid(self.m6_script_gate(m7_surf.to(h_tok.dtype))) * self.m6_ph_proj(m6_ph.to(h_tok.dtype))
        else:
            m6_ph_emb = torch.zeros((B, 32), device=h_tok.device, dtype=h_tok.dtype)

        disc_ai_slow = None
        if self.use_discourse_ops:
            h_dai = F.silu(self.disc_ai_down(h_tok)) * m_act
            v_dai = torch.cat([self.disc_ai_ord3(h_dai, attention_mask), self.disc_ai_pos(h_dai, attention_mask)], dim=-1)
            disc_ai = self.disc_ai_proj(v_dai)
            st_ai = st_ai + torch.tanh(self.disc_ai_gate).to(st_ai.dtype) * disc_ai
            disc_ai_slow = (0.25 * torch.tanh(self.disc_ai_gate).to(h_tok.dtype)) * self.disc_ai_to_slow(disc_ai)

            h_dpr = F.silu(self.disc_pr_down(h_tok)) * m_act
            v_dpr = torch.cat([self.disc_pr_ord3(h_dpr, attention_mask), self.disc_pr_pos(h_dpr, attention_mask)], dim=-1)
            disc_pr = self.disc_pr_proj(v_dpr)
            st_pr = st_pr + torch.tanh(self.disc_pr_gate).to(st_pr.dtype) * disc_pr

        lg_r1_ai = self.r1_ai_head(torch.cat([h_pool_0, st_ai, z_char[:, :32]], dim=-1))[..., 0]
        lg_r1_pr = self.r1_promo_head(torch.cat([h_pool_0, st_pr, z_char[:, 32:R0_ZCHAR_DIM_V130]], dim=-1))[..., 0]

        ro_cache = self.core.build_readonly_cache(h_tok, attention_mask)
        init_slots = ro_cache["init_slots"]
        if disc_ai_slow is not None:
            ns = self.core.n_slow
            init_slots = self.core._smooth_inner_ball(torch.cat([
                init_slots[:, :ns, :] + disc_ai_slow.unsqueeze(1),
                init_slots[:, ns : self.core.n_slots, :],
            ], dim=1))

        s_ai_0 = init_slots[:, : self.core.n_ai_slots, :]
        s_pr_0 = init_slots[:, self.core.n_ai_slots : self.core.n_slots, :]
        M_0 = torch.zeros((B, SKETCH_R_V170, SKETCH_R_V170), device=h_tok.device, dtype=h_tok.dtype)
        D_0 = torch.zeros_like(ro_cache["v_ev_0"])
        dr_d = max(1, self.core.delta_rule_dim)
        W_0 = torch.zeros((B, dr_d, dr_d), device=h_tok.device, dtype=h_tok.dtype)
        z_b = torch.zeros((B,), device=h_tok.device, dtype=h_tok.dtype)

        st1 = self.core.forward_step(
            s_ai=s_ai_0, s_pr=s_pr_0, M_psd=M_0, D_val=D_0, W_fast=W_0,
            k_ev_norm=ro_cache["k_ev_norm"], v_ev_0=ro_cache["v_ev_0"], e_sketch=ro_cache["e_sketch"],
            mask=attention_mask, k_haar=k_haar, v_haar=v_haar, haar_mask=haar_mask,
            h0_pool=h_pool_0, g_sup=g_sup_loop, t_val=z_b, return_diagnostics=return_diagnostics,
        )
        ro1 = self._readout_t1(
            st1["slots"], h_pool_0, pr_attr_0, st_ai, st_pr, z_char, m6_ph_emb, m7_surf, m7_uisr, g_sup,
            detach_b2b_query=detach_b2b_query,
        )
        u_t1 = self._predict_utility(ro1["emb_ai"], torch.zeros_like(ro1["emb_ai"]), ro1["logit_ai"], lg_r1_ai, z_b, g_sup_loop)

        out_s1: dict[str, torch.Tensor] = {
            "logit_ai_r1": lg_r1_ai,
            "logit_promo_r1": lg_r1_pr,
            "logit_ai_t1": ro1["logit_ai"],
            "logit_ai_t1_base": ro1["logit_ai_base"],
            "delta_hop": ro1["delta_hop"],
            "logit_promo_t1": ro1["logit_promo"],
            "promo_sub4_logit_t1": ro1["promo_sub4_logit"],
            "emb_ai_t1": ro1["emb_ai"],
            "emb_pr_t1": ro1["emb_pr"],
            "hop_witness": ro1["hop_witness"],
            "dz_cnma": ro1["dz_cnma"],
            "du_uisr": ro1["du_uisr"],
            "u_halt_t1": u_t1,
            "s_ai": st1["s_ai"],
            "s_pr": st1["s_pr"],
            "M_psd": st1["M_psd"],
            "D_val": st1["D_val"],
            "W_fast": st1["W_fast"],
            "k_ev_norm": ro_cache["k_ev_norm"],
            "v_ev_0": ro_cache["v_ev_0"],
            "e_sketch": ro_cache["e_sketch"],
            "k_haar": k_haar,
            "v_haar": v_haar,
            "haar_mask": haar_mask,
            "h_pool_0": h_pool_0,
            "pr_attr_0": pr_attr_0,
            "st_pr": st_pr,
            "g_sup": g_sup_loop,
        }
        if return_diagnostics:
            out_s1["h_tok"] = h_tok
            out_s1["proj_sat_rate_ai"] = st1["proj_sat_rate_ai"]
            if "attn_b0" in st1:
                out_s1["attn_b0"] = st1["attn_b0"]
        return out_s1

    def forward_loop_step(
        self,
        s_ai_in: torch.Tensor,
        s_pr_in: torch.Tensor,
        M_psd_in: torch.Tensor,
        D_val_in: torch.Tensor,
        W_fast_in: torch.Tensor,
        k_ev_norm: torch.Tensor,
        v_ev_0: torch.Tensor,
        e_sketch: torch.Tensor,
        attention_mask: torch.Tensor,
        k_haar: torch.Tensor,
        v_haar: torch.Tensor,
        haar_mask: torch.Tensor,
        h_pool_0: torch.Tensor,
        pr_attr_0: torch.Tensor,
        st_pr: torch.Tensor,
        z_char: torch.Tensor,
        g_sup: torch.Tensor,
        emb_ai_prev: torch.Tensor,
        logit_ai_prev: torch.Tensor,
        hop_witness: torch.Tensor,
        t_val: torch.Tensor,
        disagree_dt: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Stage 2: Reusable `DreamCore_180^Prime` step (`t >= 1`) with M5 Protected `PNBR-R` (`|f_prev| < tau`)!"""
        stn = self.core.forward_step(
            s_ai=s_ai_in, s_pr=s_pr_in, M_psd=M_psd_in, D_val=D_val_in, W_fast=W_fast_in,
            k_ev_norm=k_ev_norm, v_ev_0=v_ev_0, e_sketch=e_sketch, mask=attention_mask,
            k_haar=k_haar, v_haar=v_haar, haar_mask=haar_mask, h0_pool=h_pool_0, g_sup=g_sup,
            t_val=t_val, return_diagnostics=return_diagnostics,
        )
        ds_ai = stn["s_ai"] - s_ai_in
        ns, n_pr_s = self.core.n_slow, self.core.n_pros
        ds_slow = self.ln_ds_slow(ds_ai[:, :ns, :].mean(dim=1))
        ds_pd = self.ln_ds_pd(ds_ai[:, ns : ns + n_pr_s, :].mean(dim=1) - ds_ai[:, ns + n_pr_s : self.core.n_ai_slots, :].mean(dim=1))
        pnbr_in = torch.cat([
            ds_slow, ds_pd,
            logit_ai_prev.detach().clamp(-8.0, 8.0).unsqueeze(-1),
            stn["surprise"],
            hop_witness.detach(),
        ], dim=-1)
        c_cap = F.softplus(self.pnbr_cap).clamp(0.4, 2.5).to(ds_slow.dtype)
        delta_raw = c_cap * torch.tanh(self.pnbr_head(pnbr_in)[..., 0] / c_cap)
        # M5 Protected PNBR-R: strictly zero residual update on high-confidence `|sg(f_prev)| >= pnbr_protect_tau`!
        protect_gate = (logit_ai_prev.detach().abs() < self.pnbr_protect_tau).to(ds_slow.dtype)
        delta_eff = stn["step_scale"] * delta_raw * protect_gate
        logit_ai_next = logit_ai_prev.detach() + delta_eff

        z_sh_cur = self.emb_norm_sh(self.coda_shared(torch.cat([self.ln_slow(stn["s_ai"][:, :ns, :].mean(dim=1)), self.ln_h0(h_pool_0)], dim=-1)))
        emb_ai_cur = torch.cat([z_sh_cur, emb_ai_prev[:, SHARED_END_V130:AI_END_V130]], dim=-1)

        span_p = stn["s_pr"].mean(dim=1)
        z_pr_p = self.emb_norm_pr(self.coda_pr_priv(torch.cat([span_p, pr_attr_0, st_pr, z_char[:, 32:R0_ZCHAR_DIM_V130]], dim=-1)))
        emb_pr_cur = torch.cat([z_sh_cur.detach(), z_pr_p], dim=-1)
        c_pr_sp = F.relu(self.cbm_pr_enc(emb_pr_cur) - self.cbm_pr_tau.clamp(0.0, 2.0))
        logit_pr_cur = self.promo_head(emb_pr_cur) + 0.15 * self.cbm_pr_to_logit(c_pr_sp)[..., 0]
        sub4_cur = self.promo_sub4_head(emb_pr_cur)

        u_halt = self._predict_utility(emb_ai_cur, emb_ai_prev, logit_ai_next, logit_ai_prev, disagree_dt, g_sup)
        out: dict[str, torch.Tensor] = {
            "logit_ai": logit_ai_next,
            "delta_logit_ai": delta_eff,
            "logit_promo": logit_pr_cur,
            "promo_sub4_logit": sub4_cur,
            "emb_ai": emb_ai_cur,
            "emb_pr": emb_pr_cur,
            "u_halt": u_halt,
            "s_ai": stn["s_ai"],
            "s_pr": stn["s_pr"],
            "M_psd": stn["M_psd"],
            "D_val": stn["D_val"],
            "W_fast": stn["W_fast"],
        }
        if return_diagnostics:
            out["proj_sat_rate_ai"] = stn["proj_sat_rate_ai"]
            if "attn_b0" in stn:
                out["attn_b0"] = stn["attn_b0"]
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        style_feats: torch.Tensor,
        engram_ids: torch.Tensor,
        local_charlm: torch.Tensor,
        r0_c1: torch.Tensor,
        r0_c2: torch.Tensor,
        r0_c3: torch.Tensor,
        r0_mask: torch.Tensor,
        r0_feats: torch.Tensor,
        support_pairs: torch.Tensor,
        quote_scope: torch.Tensor,
        m6_ph: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
        outer_steps: int = 4,
        r0_drop_p: float = 0.0,
        charlm_drop_p: float = 0.0,
        return_diagnostics: bool = False,
        freeze_t1_prefix: bool = False,
        detach_b2b_query: bool = False,
    ) -> dict[str, Any]:
        B = input_ids.shape[0]
        if self.training and charlm_drop_p > 0.0:
            lm_keep = (torch.rand((B, 1), device=r0_feats.device) >= float(charlm_drop_p)).to(r0_feats.dtype)
            r0_f_eff = torch.cat([r0_feats[:, :R0_STRUCT_DIM_V140], r0_feats[:, R0_STRUCT_DIM_V140:R0_FEAT_DIM_V140] * lm_keep], dim=-1)
            loc_eff = local_charlm * lm_keep.unsqueeze(-1)
            m6_eff = m6_ph * lm_keep
        else:
            r0_f_eff, loc_eff, m6_eff = r0_feats, local_charlm, m6_ph

        fn_r0 = self._compiled_r0 if (self._compiled_r0 is not None and not return_diagnostics and not torch.onnx.is_in_onnx_export()) else self.forward_r0
        if not self.rung0.ai_head.weight.requires_grad:
            with torch.no_grad():
                r0_core = self.rung0(r0_c1, r0_c2, r0_c3, r0_mask, r0_f_eff, m6_eff, m7_surf, m7_uisr)
            sup_norm = r0_f_eff[:, R0_STRUCT_DIM_V140 - 1].to(r0_core["z_char"].dtype)
            apd_lg = self.apd_exit_head(r0_core["z_char"][:, :32], r0_core["logit_ai_r0"], sup_norm, m7_surf, m6_eff)
            r0 = dict(r0_core, apd_exit_logit=apd_lg, p_apd_safe=torch.sigmoid(apd_lg))
        else:
            r0 = fn_r0(r0_c1, r0_c2, r0_c3, r0_mask, r0_f_eff, m6_eff, m7_surf, m7_uisr)

        zc_in = r0["z_char"]
        if self.training and r0_drop_p > 0.0:
            zc_in = zc_in * (torch.rand((B, 1), device=zc_in.device) >= float(r0_drop_p)).to(zc_in.dtype)

        fn_t1 = self._compiled_prelude_t1 if (self._compiled_prelude_t1 is not None and not return_diagnostics and not detach_b2b_query) else self.forward_prelude_and_t1
        if freeze_t1_prefix:
            with torch.no_grad():
                s1 = fn_t1(input_ids, attention_mask, style_feats, engram_ids, loc_eff, zc_in, support_pairs, quote_scope, m6_eff, m7_surf, m7_uisr, return_diagnostics=return_diagnostics)
            # v1.8.1 Fix: recompute `u_halt_t1` WITH grad on detached T1 features so `halt_utility_head` trains
            # during Phase 2b while T1 logits/embeddings stay 0-ULP frozen!
            s1 = dict(s1)
            s1["u_halt_t1"] = self._predict_utility(
                s1["emb_ai_t1"], torch.zeros_like(s1["emb_ai_t1"]),
                s1["logit_ai_t1"], s1["logit_ai_r1"],
                torch.zeros((B,), device=input_ids.device, dtype=s1["emb_ai_t1"].dtype),
                s1["g_sup"],
            )
        elif detach_b2b_query:
            s1 = self.forward_prelude_and_t1(input_ids, attention_mask, style_feats, engram_ids, loc_eff, zc_in, support_pairs, quote_scope, m6_eff, m7_surf, m7_uisr, return_diagnostics=return_diagnostics, detach_b2b_query=True)
        else:
            s1 = fn_t1(input_ids, attention_mask, style_feats, engram_ids, loc_eff, zc_in, support_pairs, quote_scope, m6_eff, m7_surf, m7_uisr, return_diagnostics=return_diagnostics)

        ai_steps = [s1["logit_ai_t1"]]
        pr_steps = [s1["logit_promo_t1"]]
        sub4_steps = [s1["promo_sub4_logit_t1"]]
        emb_ai_steps = [s1["emb_ai_t1"]]
        emb_pr_steps = [s1["emb_pr_t1"]]
        u_halt_steps = [s1["u_halt_t1"]]
        s_ai_steps = [s1["s_ai"]]
        delta_steps: list[torch.Tensor] = []
        attn_steps = [s1["attn_b0"]] if (return_diagnostics and "attn_b0" in s1) else []

        cur_s_ai, cur_s_pr, cur_M, cur_D, cur_W = s1["s_ai"], s1["s_pr"], s1["M_psd"], s1["D_val"], s1["W_fast"]
        cur_emb, cur_lg = s1["emb_ai_t1"], s1["logit_ai_t1"]
        fn_step = self._compiled_loop_step if (self._compiled_loop_step is not None and not return_diagnostics) else self.forward_loop_step

        for ti in range(1, max(1, int(outer_steps))):
            t_vec = torch.full((B,), float(ti), device=input_ids.device, dtype=torch.float32)
            dt_sig = r0["logit_ai_r0"].detach().clamp(-6.0, 6.0) - cur_lg.detach().clamp(-6.0, 6.0)
            sn = fn_step(
                cur_s_ai, cur_s_pr, cur_M, cur_D, cur_W,
                s1["k_ev_norm"], s1["v_ev_0"], s1["e_sketch"], attention_mask,
                s1["k_haar"], s1["v_haar"], s1["haar_mask"],
                s1["h_pool_0"], s1["pr_attr_0"], s1["st_pr"], zc_in, s1["g_sup"],
                cur_emb, cur_lg, s1["hop_witness"], t_vec, dt_sig,
                return_diagnostics=return_diagnostics,
            )
            ai_steps.append(sn["logit_ai"])
            pr_steps.append(sn["logit_promo"])
            sub4_steps.append(sn["promo_sub4_logit"])
            emb_ai_steps.append(sn["emb_ai"])
            emb_pr_steps.append(sn["emb_pr"])
            u_halt_steps.append(sn["u_halt"])
            s_ai_steps.append(sn["s_ai"])
            delta_steps.append(sn["delta_logit_ai"])
            if return_diagnostics and "attn_b0" in sn:
                attn_steps.append(sn["attn_b0"])
            cur_s_ai, cur_s_pr, cur_M, cur_D, cur_W = sn["s_ai"], sn["s_pr"], sn["M_psd"], sn["D_val"], sn["W_fast"]
            cur_emb, cur_lg = sn["emb_ai"], sn["logit_ai"]

        out: dict[str, Any] = {
            "logit_ai_r0": r0["logit_ai_r0"],
            "logit_promo_r0": r0["logit_promo_r0"],
            "defer_ai_r0_logit": r0["defer_ai_r0_logit"],
            "p_defer_ai_r0": r0["p_defer_ai_r0"],
            "defer_pr_r0_logit": r0["defer_pr_r0_logit"],
            "p_defer_pr_r0": r0["p_defer_pr_r0"],
            "apd_exit_logit": r0["apd_exit_logit"],
            "p_apd_safe": r0["p_apd_safe"],
            "z_char": r0["z_char"],
            "logit_ai_r1": s1["logit_ai_r1"],
            "logit_promo_r1": s1["logit_promo_r1"],
            "logit_ai_t1_base": s1["logit_ai_t1_base"],
            "delta_hop": s1["delta_hop"],
            "hop_witness": s1["hop_witness"],
            "dz_cnma": s1["dz_cnma"],
            "du_uisr": s1["du_uisr"],
            "logit_ai_steps": ai_steps,
            "logit_promo_steps": pr_steps,
            "delta_logit_steps": delta_steps,
            "u_halt_steps": u_halt_steps,
            "s_ai_steps": s_ai_steps,
            "logit_ai": ai_steps[-1],
            "logit_promo": pr_steps[-1],
            "promo_sub4_logit": sub4_steps[-1],
            "emb_ai": emb_ai_steps[-1],
            "emb_pr": emb_pr_steps[-1],
            "M_psd_final": cur_M,
            "D_val_final": cur_D,
            "W_fast_final": cur_W,
        }
        if return_diagnostics:
            out["attn_steps"] = attn_steps
            out["h_tok"] = s1["h_tok"]
        for ti, (la, lp, uh) in enumerate(zip(ai_steps, pr_steps, u_halt_steps), start=1):
            out[f"logit_ai_t{ti}"] = la
            out[f"logit_promo_t{ti}"] = lp
            out[f"u_halt_t{ti}"] = uh
        return out

    def aggregate_long_chunks(
        self,
        chunk_emb_ai: torch.Tensor,
        chunk_emb_pr: torch.Tensor,
        chunk_lg_ai: torch.Tensor,
        chunk_lg_pr: torch.Tensor,
        chunk_meta: torch.Tensor,
        chunk_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.long_agg(chunk_emb_ai, chunk_emb_pr, chunk_lg_ai, chunk_lg_pr, chunk_meta, chunk_valid)


# ---------------------------------------------------------------------------
# 6. `MGVZ10` W4/W8 Packager & Zero-Disk Bit-Exact Roundtrip (`v1.8.0`)
# ---------------------------------------------------------------------------

def _quant_spec_map_v180(model: MeguvizV180MesospherePrimeModel) -> dict[str, tuple[str, int]]:
    spec: dict[str, tuple[str, int]] = {
        "core.slot_queries": ("w8", 0),
        "core.sketch_P": ("w8", 0),
    }
    if model.use_rtd_stem:
        spec["rtd_pos_emb"] = ("w4", 64) if bool(model.cfg.get("rtd_pos_w4", False)) else ("w8", 0)
    else:
        spec["pos_emb"] = ("w8", 0) if model.lardo_w8_core else ("w4", 32)
    if model.b2b_hopfield is not None:
        spec["b2b_hopfield.M_H"] = ("w8", 0)
        spec["b2b_hopfield.M_A"] = ("w8", 0)
    if model.core.step_lora_r > 0:
        spec["core.lora_a"] = ("w8", 0)
        spec["core.lora_b"] = ("w8", 0)
    for name, mod in model.named_modules():
        if isinstance(mod, (QuantLinearV130, QuantEmbeddingV130)):
            is_hi_rd_prelude = (not model.use_rtd_stem) and model.lardo_w8_core and (
                name.startswith("prelude_blocks.") and (name.endswith(".in_g") or name.endswith(".out_p"))
            )
            use_w8 = (mod.target_bits == 8) or is_hi_rd_prelude
            spec[f"{name}.weight"] = ("w8", 0) if use_w8 else ("w4", mod.group_size)
        elif isinstance(mod, nn.Linear) and mod.weight.numel() >= 1024:
            spec[f"{name}.weight"] = ("w8", 0)
    return spec


def pack_bundle_v10_v180(model: MeguvizV180MesospherePrimeModel, out_path: Path) -> dict[str, Any]:
    spec_map = _quant_spec_map_v180(model)
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    kb = {"r0_w8_w4": 0, "deep_w4": 0, "deep_w8": 0, "scales_and_fp16": 0}
    for k, arr in sd.items():
        q_mode, gs = spec_map.get(k, ("fp16", 0))
        if arr.size < 64:
            q_mode, gs = "fp16", 0
        if q_mode == "w8":
            sb, qb = _pack_w8_tensor(arr)
            kb["r0_w8_w4" if k.startswith(("rung0.", "apd_exit_head.")) else "deep_w8"] += len(qb)
            kb["scales_and_fp16"] += len(sb)
        elif q_mode == "w4":
            sb, qb = _pack_w4_tensor(arr, gs=gs)
            kb["r0_w8_w4" if k.startswith(("rung0.", "apd_exit_head.")) else "deep_w4"] += len(qb)
            kb["scales_and_fp16"] += len(sb)
        else:
            sb, qb = b"", arr.astype(np.float16).tobytes()
            kb["scales_and_fp16"] += len(qb)
        entries.append({"name": k, "q": q_mode, "g": gs, "shape": list(arr.shape), "s_bytes": len(sb), "q_bytes": len(qb)})
        blobs.extend((sb, qb))
    hdr_b = json.dumps({"format": "MGVZ10_MESOSPHERE_PRIME_V180", "arch": model.arch, "tensors": entries}, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MGVZ10_MAGIC_V180)
        f.write(struct.pack("<I", len(hdr_b)))
        f.write(hdr_b)
        for b in blobs:
            f.write(b)
    raw_b = out_path.stat().st_size
    return {
        "raw_bytes": raw_b,
        "raw_mb": round(raw_b / (1024.0 * 1024.0), 4),
        "breakdown_kb": {k: round(v / 1024.0, 1) for k, v in kb.items()},
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def load_bundle_v10_v180_into_model(model: MeguvizV180MesospherePrimeModel, bundle_path: Path) -> None:
    blob = bundle_path.read_bytes()
    if not blob.startswith(MGVZ10_MAGIC_V180):
        raise ValueError(f"Invalid MGVZ10 v1.8.0 magic in {bundle_path}")
    hlen = struct.unpack("<I", blob[8:12])[0]
    hdr = json.loads(blob[12 : 12 + hlen].decode("utf-8"))
    off = 12 + hlen
    cur = model.state_dict()
    for e in hdr["tensors"]:
        name, q_mode, gs, shp = e["name"], e["q"], int(e["g"]), tuple(e["shape"])
        sb = blob[off : off + int(e["s_bytes"])]
        off += int(e["s_bytes"])
        qb = blob[off : off + int(e["q_bytes"])]
        off += int(e["q_bytes"])
        if name not in cur:
            continue
        if q_mode == "w4":
            arr = _unpack_w4_tensor(sb, qb, shp, gs=gs)
        elif q_mode == "w8":
            arr = _unpack_w8_tensor(sb, qb, shp)
        else:
            arr = np.frombuffer(qb, dtype=np.float16).astype(np.float32).reshape(shp)
        cur[name].copy_(torch.from_numpy(arr.copy()).to(cur[name].device, dtype=cur[name].dtype))


@torch.no_grad()
def apply_mgvz10_quant_roundtrip_inplace_v180(model: MeguvizV180MesospherePrimeModel) -> None:
    """Bit-exact in-memory W4/W8/FP16 MGVZ10 roundtrip directly on GPU/CPU (0/N diffs vs disk MGVZ10!)."""
    spec_map = _quant_spec_map_v180(model)
    sd = model.state_dict()
    dev = next(iter(sd.values())).device
    d127 = torch.tensor(127.0, device=dev, dtype=torch.float32)
    d7 = torch.tensor(7.0, device=dev, dtype=torch.float32)
    for k, v in sd.items():
        if not v.is_floating_point():
            continue
        q_mode, gs = spec_map.get(k, ("fp16", 0))
        if v.numel() < 64:
            q_mode, gs = "fp16", 0
        tf = v.float()
        if q_mode == "w8":
            if tf.ndim < 2:
                sc = torch.clamp(tf.abs().max() / d127, min=1e-4).to(torch.float16).float()
                out = torch.round(tf / sc).clamp(-127.0, 127.0) * sc
            else:
                rows = tf.reshape(-1, tf.shape[-1])
                sc = torch.clamp(rows.abs().amax(dim=-1, keepdim=True) / d127, min=1e-4).to(torch.float16).float()
                out = (torch.round(rows / sc).clamp(-127.0, 127.0) * sc).reshape(tf.shape)
        elif q_mode == "w4":
            n = tf.numel()
            flat = tf.reshape(-1)
            pad = (gs - (n % gs)) % gs
            if pad:
                flat = F.pad(flat, (0, pad))
            g = flat.reshape(-1, gs)
            sc = torch.clamp(g.abs().amax(dim=-1, keepdim=True) / d7, min=1e-4).to(torch.float16).float()
            out = (torch.round(g / sc).clamp(-7.0, 7.0) * sc).reshape(-1)[:n].reshape(tf.shape)
        else:
            out = tf.to(torch.float16).float()
        v.copy_(out.to(v.dtype))


# ---------------------------------------------------------------------------
# 7. Four-Stage Pure-FP32 ONNX Opset-17 Exporter (`Forb === 0`, `<= 5.00 MiB`)
# ---------------------------------------------------------------------------

class _V180R0Export(nn.Module):
    def __init__(self, m: MeguvizV180MesospherePrimeModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, c1, c2, c3, mask, feats, m6_ph, m7_surf, m7_uisr):
        o = self.m.forward_r0(c1, c2, c3, mask, feats, m6_ph, m7_surf, m7_uisr)
        return o["logit_ai_r0"], o["logit_promo_r0"], o["p_defer_ai_r0"], o["p_defer_pr_r0"], o["p_apd_safe"], o["z_char"]


class _V180PreludeT1Export(nn.Module):
    def __init__(self, m: MeguvizV180MesospherePrimeModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char, support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr):
        o = self.m.forward_prelude_and_t1(input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char, support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr)
        return tuple(o[k] for k in _T1_OUT_NAMES_V170)


class _V180LoopStepExport(nn.Module):
    def __init__(self, m: MeguvizV180MesospherePrimeModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, s_ai_in, s_pr_in, M_psd_in, D_val_in, W_fast_in, k_ev_norm, v_ev_0, e_sketch, attention_mask, k_haar, v_haar, haar_mask, h_pool_0, pr_attr_0, st_pr, z_char, g_sup, emb_ai_prev, logit_ai_prev, hop_witness, t_val, disagree_dt):
        o = self.m.forward_loop_step(
            s_ai_in, s_pr_in, M_psd_in, D_val_in, W_fast_in, k_ev_norm, v_ev_0, e_sketch, attention_mask,
            k_haar, v_haar, haar_mask, h_pool_0, pr_attr_0, st_pr, z_char, g_sup, emb_ai_prev, logit_ai_prev,
            hop_witness, t_val, disagree_dt,
        )
        return (
            o["logit_ai"], o["logit_promo"], o["emb_ai"], o["emb_pr"],
            o["u_halt"], o["s_ai"], o["s_pr"], o["M_psd"], o["D_val"], o["W_fast"],
        )


class _V180LongExport(nn.Module):
    def __init__(self, m: MeguvizV180MesospherePrimeModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, chunk_emb_ai, chunk_emb_pr, chunk_lg_ai, chunk_lg_pr, chunk_meta, chunk_valid):
        return self.m.aggregate_long_chunks(chunk_emb_ai, chunk_emb_pr, chunk_lg_ai, chunk_lg_pr, chunk_meta, chunk_valid)


def export_v180_bootable_and_onnx(
    model: MeguvizV180MesospherePrimeModel,
    tokenizer_path: Path,
    manifest: dict[str, Any],
    out_dir: Path,
    version: str,
    charlm: CompactCharLMV150 | None = None,
    max_bootable_mib: float = BUNDLE_MAX_MIB_V130,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = MeguvizV180MesospherePrimeModel(
        arch=model.arch, vocab_size=model.vocab_size, max_len=model.max_len, head_len=model.head_len,
        style_dim=model.style_dim, style_era_dropout_p=0.0, use_discourse_ops=model.use_discourse_ops,
        use_ar_uloop=model.use_ar_uloop, use_step_lora=model.use_step_lora, step_lora_r=model.step_lora_r,
        use_delta_rule=model.use_delta_rule, use_b2b_hopfield=model.use_b2b_hopfield,
        use_m6_ph=model.use_m6_ph, use_m7_cnma_uisr=model.use_m7_cnma_uisr,
        lardo_w8_core=model.lardo_w8_core, use_local_charlm_inject=model.use_local_charlm_inject,
        pnbr_protect_tau=model.pnbr_protect_tau, rtd_w8_top_layers=model.rtd_w8_top_layers,
    ).cpu().eval()
    m_cpu.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    set_v130_qat_mode(m_cpu, False)
    m_cpu.eval()

    mgvz_p = out_dir / "bundle_v10_mesosphere_v180.mgvz"
    mgvz_info = pack_bundle_v10_v180(m_cpu, mgvz_p)
    load_bundle_v10_v180_into_model(m_cpu, mgvz_p)
    m_cpu.eval()

    charlm_p = out_dir / "charlm_v180.bin"
    charlm_info: dict[str, Any] = {"enabled": False, "pass": True}
    if charlm is not None:
        charlm_info = charlm.save(charlm_p)
        lm_re = CompactCharLMV150.load(charlm_p)
        lm_re.__class__ = CompactCharLMV150
        sample_cl = canonicalize_zero_pii_v150("总的来说，这个机制确实提供了全新的视角和深入的分析。")[0]
        rd = float(np.abs(charlm.extract_9d([sample_cl]) - lm_re.extract_9d([sample_cl])).max())
        charlm_info.update({"enabled": True, "roundtrip_diff": round(rd, 8), "pass": bool(rd < 1e-6)})

    B, L, Lr = 2, 64, 64
    d_c1 = torch.randint(0, 128, (B, Lr), dtype=torch.long)
    d_c2 = torch.randint(0, m_cpu.r0_b2, (B, Lr), dtype=torch.long)
    d_c3 = torch.randint(0, m_cpu.r0_b3, (B, Lr), dtype=torch.long)
    d_cm = torch.ones((B, Lr), dtype=torch.float32)
    d_cf = torch.randn((B, R0_FEAT_DIM_V140), dtype=torch.float32)
    d_m6 = torch.randn((B, M6_PH_DIM_V170), dtype=torch.float32) * 0.2
    d_surf = torch.rand((B, M7_SURF_DIM_V170), dtype=torch.float32) * 0.5
    d_uisr = torch.randn((B, M7_UISR_DIM_V170), dtype=torch.float32) * 0.2

    r0_p = out_dir / "v180_r0_turbo_fp32.onnx"
    torch.onnx.export(
        _V180R0Export(m_cpu).eval(), (d_c1, d_c2, d_c3, d_cm, d_cf, d_m6, d_surf, d_uisr), str(r0_p),
        input_names=["c1", "c2", "c3", "mask", "feats", "m6_ph", "m7_surf", "m7_uisr"],
        output_names=["logit_ai_r0", "logit_promo_r0", "p_defer_ai_r0", "p_defer_pr_r0", "p_apd_safe", "z_char"],
        dynamic_axes={k: {0: "B", 1: "Lr"} for k in ("c1", "c2", "c3", "mask")} | {k: {0: "B"} for k in ("feats", "m6_ph", "m7_surf", "m7_uisr")},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    d_ids = torch.randint(1, 1000, (B, L), dtype=torch.long)
    d_msk = torch.ones((B, L), dtype=torch.long)
    d_st = torch.randn((B, m_cpu.style_dim), dtype=torch.float32) * 0.2
    d_eg = torch.randint(0, m_cpu.engram_buckets, (B, L), dtype=torch.long)
    d_loc = torch.randn((B, L, LOCAL_CHARLM_DIM_V150), dtype=torch.float32) * 0.1
    d_qsc = torch.zeros((B, L, QUOTE_SCOPE_DIM_V161), dtype=torch.float32)
    d_sup = torch.full((B,), 32.0, dtype=torch.float32)
    with torch.no_grad():
        r0_pt = m_cpu.forward_r0(d_c1, d_c2, d_c3, d_cm, d_cf, d_m6, d_surf, d_uisr)
        d_zc = r0_pt["z_char"]

    t1_p = out_dir / "v180_prelude_t1_fp32.onnx"
    m_cpu.eval()
    torch.onnx.export(
        _V180PreludeT1Export(m_cpu).eval(),
        (d_ids, d_msk, d_st, d_eg, d_loc, d_zc, d_sup, d_qsc, d_m6, d_surf, d_uisr), str(t1_p),
        input_names=["input_ids", "attention_mask", "style_feats", "engram_ids", "local_charlm", "z_char", "support_pairs", "quote_scope", "m6_ph", "m7_surf", "m7_uisr"],
        output_names=_T1_OUT_NAMES_V170,
        dynamic_axes={
            "input_ids": {0: "B", 1: "L"}, "attention_mask": {0: "B", 1: "L"},
            "engram_ids": {0: "B", 1: "L"}, "local_charlm": {0: "B", 1: "L"}, "quote_scope": {0: "B", 1: "L"},
            "style_feats": {0: "B"}, "z_char": {0: "B"}, "support_pairs": {0: "B"},
            "m6_ph": {0: "B"}, "m7_surf": {0: "B"}, "m7_uisr": {0: "B"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    with torch.no_grad():
        s1_pt = m_cpu.forward_prelude_and_t1(d_ids, d_msk, d_st, d_eg, d_loc, d_zc, d_sup, d_qsc, d_m6, d_surf, d_uisr)

    step_p = out_dir / "v180_loop_step_fp32.onnx"
    d_tval = torch.ones((B,), dtype=torch.float32)
    d_dt = torch.zeros((B,), dtype=torch.float32)
    m_cpu.eval()
    torch.onnx.export(
        _V180LoopStepExport(m_cpu).eval(),
        (
            s1_pt["s_ai"], s1_pt["s_pr"], s1_pt["M_psd"], s1_pt["D_val"], s1_pt["W_fast"],
            s1_pt["k_ev_norm"], s1_pt["v_ev_0"], s1_pt["e_sketch"], d_msk,
            s1_pt["k_haar"], s1_pt["v_haar"], s1_pt["haar_mask"],
            s1_pt["h_pool_0"], s1_pt["pr_attr_0"], s1_pt["st_pr"], d_zc, s1_pt["g_sup"],
            s1_pt["emb_ai_t1"], s1_pt["logit_ai_t1"], s1_pt["hop_witness"], d_tval, d_dt,
        ),
        str(step_p),
        input_names=[
            "s_ai_in", "s_pr_in", "M_psd_in", "D_val_in", "W_fast_in",
            "k_ev_norm", "v_ev_0", "e_sketch", "attention_mask", "k_haar", "v_haar", "haar_mask",
            "h_pool_0", "pr_attr_0", "st_pr", "z_char", "g_sup", "emb_ai_prev", "logit_ai_prev", "hop_witness", "t_val", "disagree_dt",
        ],
        output_names=_STEP_OUT_NAMES_V170,
        dynamic_axes={
            "s_ai_in": {0: "B"}, "s_pr_in": {0: "B"}, "M_psd_in": {0: "B"}, "D_val_in": {0: "B", 1: "L"}, "W_fast_in": {0: "B"},
            "k_ev_norm": {0: "B", 1: "L"}, "v_ev_0": {0: "B", 1: "L"}, "e_sketch": {0: "B", 1: "L"}, "attention_mask": {0: "B", 1: "L"},
            "k_haar": {0: "B", 1: "Lh"}, "v_haar": {0: "B", 1: "Lh"}, "haar_mask": {0: "B", 1: "Lh"},
            "h_pool_0": {0: "B"}, "pr_attr_0": {0: "B"}, "st_pr": {0: "B"}, "z_char": {0: "B"}, "g_sup": {0: "B"},
            "emb_ai_prev": {0: "B"}, "logit_ai_prev": {0: "B"}, "hop_witness": {0: "B"}, "t_val": {0: "B"}, "disagree_dt": {0: "B"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    long_p = out_dir / "v180_dynaseam_fp32.onnx"
    d_cea = torch.randn((B, 5, AI_END_V130), dtype=torch.float32) * 0.2
    d_cep = torch.randn((B, 5, PR_EMB_DIM_V130), dtype=torch.float32) * 0.2
    d_cla = torch.randn((B, 5), dtype=torch.float32)
    d_clp = torch.randn((B, 5), dtype=torch.float32)
    d_cmeta = torch.rand((B, 5, CHUNK_META_DIM_V11), dtype=torch.float32) * 0.5
    d_cval = torch.ones((B, 5), dtype=torch.float32)
    m_cpu.eval()
    torch.onnx.export(
        _V180LongExport(m_cpu).eval(), (d_cea, d_cep, d_cla, d_clp, d_cmeta, d_cval), str(long_p),
        input_names=["chunk_emb_ai", "chunk_emb_pr", "chunk_lg_ai", "chunk_lg_pr", "chunk_meta", "chunk_valid"],
        output_names=["doc_logit_ai", "doc_logit_promo", "titan_surprise_max"],
        dynamic_axes={k: {0: "B", 1: "C"} for k in ("chunk_emb_ai", "chunk_emb_pr", "chunk_lg_ai", "chunk_lg_pr", "chunk_meta", "chunk_valid")},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    forb_all = {p.name: _count_forbidden_ops(p) for p in (r0_p, t1_p, step_p, long_p)}
    forb_total = sum(sum(v.values()) for v in forb_all.values())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    s_r0 = ort.InferenceSession(str(r0_p), opts, providers=["CPUExecutionProvider"])
    s_t1 = ort.InferenceSession(str(t1_p), opts, providers=["CPUExecutionProvider"])
    s_st = ort.InferenceSession(str(step_p), opts, providers=["CPUExecutionProvider"])
    s_lg = ort.InferenceSession(str(long_p), opts, providers=["CPUExecutionProvider"])

    def _run_f(sess, feed):
        valid = {i.name for i in sess.get_inputs()}
        return sess.run(None, {k: v for k, v in feed.items() if k in valid})

    o_r0 = _run_f(s_r0, {"c1": d_c1.numpy(), "c2": d_c2.numpy(), "c3": d_c3.numpy(), "mask": d_cm.numpy(), "feats": d_cf.numpy(), "m6_ph": d_m6.numpy(), "m7_surf": d_surf.numpy(), "m7_uisr": d_uisr.numpy()})
    r0_diff = float(max(np.abs(o_r0[0] - r0_pt["logit_ai_r0"].numpy()).max(), np.abs(o_r0[4] - r0_pt["p_apd_safe"].numpy()).max()))

    o_t1 = dict(zip(_T1_OUT_NAMES_V170, _run_f(s_t1, {
        "input_ids": d_ids.numpy(), "attention_mask": d_msk.numpy(), "style_feats": d_st.numpy(),
        "engram_ids": d_eg.numpy(), "local_charlm": d_loc.numpy(), "z_char": d_zc.numpy(),
        "support_pairs": d_sup.numpy(), "quote_scope": d_qsc.numpy(),
        "m6_ph": d_m6.numpy(), "m7_surf": d_surf.numpy(), "m7_uisr": d_uisr.numpy(),
    })))
    t1_diff = float(max(np.abs(o_t1["logit_ai_t1"] - s1_pt["logit_ai_t1"].numpy()).max(), np.abs(o_t1["hop_witness"] - s1_pt["hop_witness"].numpy()).max()))

    step_diffs: dict[str, float] = {}
    with torch.no_grad():
        pt_full = m_cpu(d_ids, d_msk, d_st, d_eg, d_loc, d_c1, d_c2, d_c3, d_cm, d_cf, d_sup, d_qsc, d_m6, d_surf, d_uisr, outer_steps=6)
    cur_ai, cur_pr, cur_M, cur_D, cur_W = o_t1["s_ai"], o_t1["s_pr"], o_t1["M_psd"], o_t1["D_val"], o_t1["W_fast"]
    cur_emb, cur_lg = o_t1["emb_ai_t1"], o_t1["logit_ai_t1"]
    for ti in range(1, 6):
        dt_np = np.clip(o_r0[0], -6.0, 6.0) - np.clip(cur_lg, -6.0, 6.0)
        os_t = dict(zip(_STEP_OUT_NAMES_V170, _run_f(s_st, {
            "s_ai_in": cur_ai, "s_pr_in": cur_pr, "M_psd_in": cur_M, "D_val_in": cur_D, "W_fast_in": cur_W,
            "k_ev_norm": o_t1["k_ev_norm"], "v_ev_0": o_t1["v_ev_0"], "e_sketch": o_t1["e_sketch"], "attention_mask": d_msk.numpy(),
            "k_haar": o_t1["k_haar"], "v_haar": o_t1["v_haar"], "haar_mask": o_t1["haar_mask"],
            "h_pool_0": o_t1["h_pool_0"], "pr_attr_0": o_t1["pr_attr_0"], "st_pr": o_t1["st_pr"], "z_char": d_zc.numpy(),
            "g_sup": o_t1["g_sup"], "emb_ai_prev": cur_emb, "logit_ai_prev": cur_lg, "hop_witness": o_t1["hop_witness"],
            "t_val": np.full((B,), float(ti), np.float32), "disagree_dt": dt_np.astype(np.float32),
        })))
        step_diffs[f"T{ti+1}"] = round(float(np.abs(os_t["logit_ai"] - pt_full[f"logit_ai_t{ti+1}"].numpy()).max()), 8)
        cur_ai, cur_pr, cur_M, cur_D, cur_W = os_t["s_ai_out"], os_t["s_pr_out"], os_t["M_psd_out"], os_t["D_val_out"], os_t["W_fast_out"]
        cur_emb, cur_lg = os_t["emb_ai"], os_t["logit_ai"]

    with torch.no_grad():
        la_pt, lp_pt, ts_pt = m_cpu.aggregate_long_chunks(d_cea, d_cep, d_cla, d_clp, d_cmeta, d_cval)
    o_lg = _run_f(s_lg, {
        "chunk_emb_ai": d_cea.numpy(), "chunk_emb_pr": d_cep.numpy(), "chunk_lg_ai": d_cla.numpy(),
        "chunk_lg_pr": d_clp.numpy(), "chunk_meta": d_cmeta.numpy(), "chunk_valid": d_cval.numpy(),
    })
    long_diff = float(max(np.abs(o_lg[0] - la_pt.numpy()).max(), np.abs(o_lg[2] - ts_pt.numpy()).max()))

    skel_paths: list[Path] = []
    skel_raw_total = 0
    for p in (r0_p, t1_p, step_p, long_p):
        sp = out_dir / p.name.replace(".onnx", ".skel.onnx")
        skel_raw_total += _strip_onnx_initializers_to_skeleton(p, sp)
        skel_paths.append(sp)

    tok_out = out_dir / "bili_picky_bpe_12k.json"
    if tok_out.resolve() != tokenizer_path.resolve():
        tok_out.write_bytes(tokenizer_path.read_bytes())

    manifest = dict(manifest)
    manifest.update({
        "format": "MGVZ10_MESOSPHERE_PRIME_V180",
        "arch": model.arch,
        "arch_cfg": model.cfg,
        "use_discourse_ops": model.use_discourse_ops,
        "use_ar_uloop": model.use_ar_uloop,
        "use_step_lora": model.use_step_lora,
        "step_lora_r": model.step_lora_r,
        "use_delta_rule": model.use_delta_rule,
        "use_b2b_hopfield": model.use_b2b_hopfield,
        "use_m6_ph": model.use_m6_ph,
        "use_m7_cnma_uisr": model.use_m7_cnma_uisr,
        "lardo_w8_core": model.lardo_w8_core,
        "use_local_charlm_inject": model.use_local_charlm_inject,
        "pnbr_protect_tau": model.pnbr_protect_tau,
        "rtd_w8_top_layers": model.rtd_w8_top_layers,
        "mgvz10_info": mgvz_info,
        "charlm_info": charlm_info,
    })
    mf_p = out_dir / "manifest.json"
    mf_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    boot_zip = out_dir / f"meguvizcac-{version}-bootable-v10-prime.zip"
    with zipfile.ZipFile(boot_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(mgvz_p, mgvz_p.name)
        zf.write(tok_out, tok_out.name)
        zf.write(mf_p, mf_p.name)
        if charlm is not None and charlm_p.is_file():
            zf.write(charlm_p, charlm_p.name)
        for sp in skel_paths:
            zf.write(sp, sp.name)
    boot_bytes = boot_zip.stat().st_size

    onnx_zip = out_dir / f"meguvizcac-{version}-4stage-onnx-fp32exact.zip"
    with zipfile.ZipFile(onnx_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in (r0_p, t1_p, step_p, long_p, tok_out, mf_p):
            zf.write(p, p.name)
        if charlm is not None and charlm_p.is_file():
            zf.write(charlm_p, charlm_p.name)

    max_step_diff = max(step_diffs.values()) if step_diffs else 0.0
    max_boot_bytes = int(float(max_bootable_mib) * 1024 * 1024)
    return {
        "bootable_zip": str(boot_zip),
        "bootable_bytes": boot_bytes,
        "bootable_mib": round(boot_bytes / (1024.0 * 1024.0), 4),
        "max_bootable_mib": round(float(max_bootable_mib), 4),
        "bootable_le_5p00_mib": bool(boot_bytes <= max_boot_bytes),
        "skeletons_raw_kb": round(skel_raw_total / 1024.0, 1),
        "onnx_zip_mb": round(onnx_zip.stat().st_size / (1024.0 * 1024.0), 4),
        "r0_fp32_max_diff": round(r0_diff, 8),
        "t1_fp32_max_diff": round(t1_diff, 8),
        "loop_step_diffs_t2_to_t6": step_diffs,
        "long_fp32_max_diff": round(long_diff, 8),
        "forbidden_ops_by_stage": forb_all,
        "forbidden_ops_total": int(forb_total),
        "onnx_exact_pass": bool(max(r0_diff, t1_diff, max_step_diff, long_diff) < 1e-4 and forb_total == 0 and charlm_info["pass"]),
        "mgvz10_info": mgvz_info,
        "charlm_info": charlm_info,
    }


# ---------------------------------------------------------------------------
# 8. Production `MeguvizV180CascadeEngine` (All `6d10878` Fixes Built-In!)
# ---------------------------------------------------------------------------

class MeguvizV180CascadeEngine:
    """Zero-PII Pre-Canonicalized Dual-Axis Cascade (`R0-Turbo [2T] -> T1+B2b -> DreamCore(t) -> DynaSeam-v2`)."""

    def __init__(self, release_dir: str | Path, threads: int = 4, r0_threads: int = 2) -> None:
        self.release_dir = Path(release_dir)
        self.manifest = json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))
        tok_p = self.release_dir / "bili_picky_bpe_12k.json"
        if not tok_p.is_file():
            cands = sorted(self.release_dir.glob("*bili_picky_bpe_12k.json"))
            if cands:
                tok_p = cands[0]
        self.tokenizer = BiliPickyBPETokenizer(tok_p)
        self.arch_cfg = dict(self.manifest.get("arch_cfg", ARCH_PRESETS_V180["prime"]))
        self.max_len = int(self.manifest.get("max_len", MAX_LEN_V140))
        self.head_len = int(self.manifest.get("head_len", HEAD_LEN_V140))
        self.long_char_trigger = int(self.manifest.get("long_char_trigger", 300))
        self.engram_buckets = int(self.arch_cfg.get("engram_buckets", 16384))
        self.r0_b2 = int(self.arch_cfg.get("r0_b2", 49152))
        self.r0_b3 = int(self.arch_cfg.get("r0_b3", 32768))
        self.use_discourse_ops = bool(self.manifest.get("use_discourse_ops", True))
        self.use_local_charlm = bool(self.manifest.get("use_local_charlm_inject", True))

        charlm_p = self.release_dir / "charlm_v180.bin"
        self.charlm: CompactCharLMV150 | None = None
        if charlm_p.is_file():
            self.charlm = CompactCharLMV150.load(charlm_p)
            self.charlm.__class__ = CompactCharLMV150

        def _make_sess(path: Path, n_t: int) -> ort.InferenceSession:
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(n_t))
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

        self.sess_r0 = _make_sess(self.release_dir / "v180_r0_turbo_fp32.onnx", r0_threads)
        self.sess_t1 = _make_sess(self.release_dir / "v180_prelude_t1_fp32.onnx", threads)
        self.sess_step = _make_sess(self.release_dir / "v180_loop_step_fp32.onnx", threads)
        self.sess_long = _make_sess(self.release_dir / "v180_dynaseam_fp32.onnx", threads)
        self._in_r0 = {i.name for i in self.sess_r0.get_inputs()}
        self._in_t1 = {i.name for i in self.sess_t1.get_inputs()}
        self._in_step = {i.name for i in self.sess_step.get_inputs()}
        self._in_long = {i.name for i in self.sess_long.get_inputs()}

        self.r0_ai_policy = dict(self.manifest.get("rung0_ai_ltt_policy") or {})
        self.r0_pr_policy = dict(self.manifest.get("rung0_pr_ltt_policy") or {})
        self.crossview_fusion = dict(self.manifest.get("crossview_late_fusion") or {})
        self.long_focal_router = dict(self.manifest.get("long_focal_router") or {})
        self.step_policy = dict(self.manifest.get("anytime_step_policy") or {})
        self.lut_ai_r0 = self.manifest.get("lut_ai_r0")
        self.lut_ai_full = self.manifest.get("lut_ai_full")
        self.lut_pr_r0 = self.manifest.get("lut_promo_r0")
        self.lut_pr_full = self.manifest.get("lut_promo_full")
        self.temp_ai = float(self.manifest.get("temp_ai", 1.0))
        self.temp_pr = float(self.manifest.get("temp_promo", 1.0))

        self._rust_fe = None
        try:
            from .native_frontend import HAS_RUST_FRONTEND, RustTurboFrontend

            if HAS_RUST_FRONTEND:
                self._rust_fe = RustTurboFrontend(
                    self.tokenizer, max_len=self.max_len, head_len=self.head_len,
                    engram_buckets=self.engram_buckets, trigram_buckets=8192,
                    r0_b2=self.r0_b2, r0_b3=self.r0_b3, use_local_charlm=self.use_local_charlm, bucket_seq_len=False,
                )
                if self.charlm is not None:
                    self._rust_fe.set_group_oof_charlm([], {}, self.charlm)
        except Exception:
            self._rust_fe = None

    def _run_sess(self, sess: ort.InferenceSession, valid: set[str], feed: dict[str, np.ndarray]):
        return sess.run(None, {k: v for k, v in feed.items() if k in valid})

    def _extract_sidecars(self, clean_texts: list[str], bpe_lens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._rust_fe is not None and hasattr(self._rust_fe, "extract_v170_sidecar"):
            return self._rust_fe.extract_v170_sidecar(clean_texts, bpe_lens, use_oof_charlm=False)
        rust_clm = getattr(self._rust_fe, "rust_charlm", None) if self._rust_fe is not None else None
        return extract_v170_sidecar_batch(clean_texts, bpe_lens, charlm=self.charlm, rust_charlm=rust_clm, fold_ids=None)

    def _extract_r0_clean(self, clean_texts: list[str]):
        if self._rust_fe is not None and len(clean_texts) >= 1:
            d0 = self._rust_fe.extract_batch_numpy(
                clean_texts, need_bpe=False, use_oof_charlm=False, already_canonical=True, need_r0=True
            )
            c1, c2, c3, cm, cf, sups = d0["c1"], d0["c2"], d0["c3"], d0["cm"], d0["cf"], d0["sup"]
        else:
            c1, c2, c3, cm, cf, _, sups = extract_apex_char_batch_v160(
                clean_texts, b2=self.r0_b2, b3=self.r0_b3, already_canonical=True, charlm=self.charlm
            )
        approx_bpe = np.array([max(1, len(t) // 2) for t in clean_texts], dtype=np.int64)
        m6_ph, m7_surf, m7_uisr = self._extract_sidecars(clean_texts, approx_bpe)
        return c1, c2, c3, cm, cf, sups, m6_ph, m7_surf, m7_uisr

    def _prep_deep_inputs(self, clean_texts: list[str]):
        if self._rust_fe is not None and len(clean_texts) >= 1:
            d_rs = self._rust_fe.extract_batch_numpy(
                clean_texts, need_bpe=True, use_oof_charlm=False, need_quote_scope=self.use_discourse_ops,
                already_canonical=True, need_r0=False,
            )
            ids, msk, st, eg, loc = d_rs["ids"], d_rs["msk"], d_rs["st"], d_rs["eg"], d_rs["loc"]
            qsc = d_rs["qsc"] if self.use_discourse_ops else np.zeros((len(clean_texts), ids.shape[1], QUOTE_SCOPE_DIM_V161), np.float32)
            bpe_lens = msk.sum(axis=1).astype(np.int64)
        else:
            f56_l, encs, offs_l = [], [], []
            for cl in clean_texts:
                _, f56, _ = extract_style_features_56d(cl)
                e_ids, e_offs = encode_bpe_head_tail_with_offsets_v150(self.tokenizer, cl, max_len=self.max_len, head_len=self.head_len)
                f56_l.append(f56); encs.append(e_ids); offs_l.append(e_offs)
            engs = [make_engram_bigram_ids(s, self.engram_buckets) for s in encs]
            ml = max(2, max(len(s) for s in encs))
            if ml % 2 == 1:
                ml += 1
            bs = len(clean_texts)
            ids = np.full((bs, ml), self.tokenizer.pad_id, np.int64)
            msk = np.zeros((bs, ml), np.int64)
            eg = np.zeros((bs, ml), np.int64)
            loc = np.zeros((bs, ml, LOCAL_CHARLM_DIM_V150), np.float32)
            qsc = np.zeros((bs, ml, QUOTE_SCOPE_DIM_V161), np.float32)
            for i, s in enumerate(encs):
                ns = len(s)
                ids[i, :ns], msk[i, :ns], eg[i, :ns] = s, 1, engs[i]
                if self.use_local_charlm and self.charlm is not None:
                    loc[i, :ns] = self.charlm.extract_token_local_8ch(clean_texts[i], offs_l[i])
                if self.use_discourse_ops:
                    qsc[i, :ns] = extract_token_quote_scope_4d_v161(clean_texts[i], offs_l[i])
            st = np.stack(f56_l, 0).astype(np.float32)
            bpe_lens = np.array([len(s) for s in encs], dtype=np.int64)
        m6_ph, m7_surf, m7_uisr = self._extract_sidecars(clean_texts, bpe_lens)
        return ids, msk, st, eg, loc, qsc, m6_ph, m7_surf, m7_uisr

    def _prob_ai(self, logit: np.ndarray, is_r0: bool = False) -> np.ndarray:
        lut = self.lut_ai_r0 if is_r0 else self.lut_ai_full
        p = expit(np.clip(np.asarray(logit, dtype=np.float64) / max(0.05, 1.0 if is_r0 else self.temp_ai), -30.0, 30.0))
        if lut is not None:
            return apply_spline_temp_lut(p, lut)
        return p.astype(np.float32)

    def _prob_pr(self, logit: np.ndarray, is_r0: bool = False) -> np.ndarray:
        lut = self.lut_pr_r0 if is_r0 else self.lut_pr_full
        p = expit(np.clip(np.asarray(logit, dtype=np.float64) / max(0.05, 1.0 if is_r0 else self.temp_pr), -30.0, 30.0))
        if lut is not None:
            return apply_spline_temp_lut(p, lut)
        return p.astype(np.float32)

    def _check_r0_iut_exit(self, p_ai_r0: float, p_def_r0: float, p_apd: float, n_chars: int) -> bool:
        pol = self.r0_ai_policy
        if not pol.get("enabled") or n_chars > int(pol.get("max_chars", 180)):
            return False
        for s in pol.get("strata", []):
            if int(s["lo_chars"]) <= n_chars <= int(s["hi_chars"]):
                if not s.get("enabled"):
                    return False
                return bool(p_ai_r0 <= float(s["tau_ai_lo"]) and p_apd >= float(s["apd_safe_min"]) and p_def_r0 <= float(s["defer_max"]))
        return False

    def _run_anytime_deep(
        self, clean_texts: list[str], z_char: np.ndarray, lg_r0_ai: np.ndarray, supports: np.ndarray, force_depth: int | None = None
    ) -> dict[str, np.ndarray]:
        ids, msk, st, eg, loc, qsc, m6_ph, m7_surf, m7_uisr = self._prep_deep_inputs(clean_texts)
        bs = len(clean_texts)
        o1 = dict(zip(_T1_OUT_NAMES_V170, self._run_sess(self.sess_t1, self._in_t1, {
            "input_ids": ids, "attention_mask": msk, "style_feats": st, "engram_ids": eg,
            "local_charlm": loc, "z_char": z_char, "support_pairs": supports, "quote_scope": qsc,
            "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
        })))

        lg_ai = o1["logit_ai_t1"].copy()
        lg_pr = o1["logit_promo_t1"].copy()
        emb_ai = o1["emb_ai_t1"].copy()
        emb_pr = o1["emb_pr_t1"].copy()
        hop_w = o1["hop_witness"].copy()
        r_ai = np.ones((bs,), np.int32)
        r_pr = np.ones((bs,), np.int32)

        t_max = int(force_depth) if force_depth is not None else int(self.step_policy.get("max_infer_steps", DEFAULT_T_INFER_MAX_V170))
        if t_max <= 1:
            return {"logit_ai_deep": lg_ai, "logit_promo": lg_pr, "emb_ai": emb_ai, "emb_pr": emb_pr, "hop_witness": hop_w, "rung_ai": r_ai, "rung_pr": r_pr}

        def _need_more_ai(cur_l, cur_u, step_idx):
            if force_depth is not None or not self.step_policy.get("enabled", True):
                return np.ones((len(cur_l),), dtype=bool)
            if step_idx == 1 and not self.step_policy.get("t1_exit_enabled", True):
                return np.ones((len(cur_l),), dtype=bool)
            p_cur = self._prob_ai(cur_l, is_r0=False)
            unc = (p_cur >= float(self.step_policy.get("uncertain_lo", 0.12))) & (p_cur <= float(self.step_policy.get("uncertain_hi", 0.88)))
            return unc | (cur_u >= float(self.step_policy.get("u_halt_thresh", 0.015)))

        # v1.8.1 Fix: only trigger loop deepening on genuine sign/probability disagreement (NOT when R0=-4.8 & T1=-3.7 both say Human!)
        p_r0_sig = expit(np.clip(lg_r0_ai, -12.0, 12.0))
        p_t1_sig = expit(np.clip(lg_ai, -12.0, 12.0))
        disagree_prob_thr = float(self.step_policy.get("disagree_prob_thresh", 0.22))
        true_disagree = ((lg_r0_ai * lg_ai) < 0.0) | (
            (np.abs(p_r0_sig - p_t1_sig) >= disagree_prob_thr)
            & (np.abs(np.clip(lg_r0_ai, -6.0, 6.0) - np.clip(lg_ai, -6.0, 6.0)) >= float(self.step_policy.get("disagree_dt_thresh", 1.35)))
        )
        ai_active = _need_more_ai(lg_ai, o1["u_halt_t1"], 1) | true_disagree
        pr_active = np.ones((bs,), dtype=bool) if (force_depth is not None) else ((self._prob_pr(lg_pr) >= 0.08) & (self._prob_pr(lg_pr) <= 0.92))

        cur_ai, cur_pr, cur_M, cur_D, cur_W = o1["s_ai"], o1["s_pr"], o1["M_psd"], o1["D_val"], o1["W_fast"]
        cur_emb, cur_l = o1["emb_ai_t1"], o1["logit_ai_t1"]
        for ti in range(1, t_max):
            union_idx = np.where(ai_active | pr_active)[0]
            if len(union_idx) == 0:
                break
            dt_np = np.clip(lg_r0_ai[union_idx], -6.0, 6.0) - np.clip(cur_l[union_idx], -6.0, 6.0)
            os_t = dict(zip(_STEP_OUT_NAMES_V170, self._run_sess(self.sess_step, self._in_step, {
                "s_ai_in": cur_ai[union_idx], "s_pr_in": cur_pr[union_idx],
                "M_psd_in": cur_M[union_idx], "D_val_in": cur_D[union_idx], "W_fast_in": cur_W[union_idx],
                "k_ev_norm": o1["k_ev_norm"][union_idx], "v_ev_0": o1["v_ev_0"][union_idx], "e_sketch": o1["e_sketch"][union_idx],
                "attention_mask": msk[union_idx], "k_haar": o1["k_haar"][union_idx], "v_haar": o1["v_haar"][union_idx], "haar_mask": o1["haar_mask"][union_idx],
                "h_pool_0": o1["h_pool_0"][union_idx], "pr_attr_0": o1["pr_attr_0"][union_idx], "st_pr": o1["st_pr"][union_idx],
                "z_char": z_char[union_idx], "g_sup": o1["g_sup"][union_idx],
                "emb_ai_prev": cur_emb[union_idx], "logit_ai_prev": cur_l[union_idx], "hop_witness": hop_w[union_idx],
                "t_val": np.full((len(union_idx),), float(ti), np.float32), "disagree_dt": dt_np.astype(np.float32),
            })))
            cur_ai[union_idx] = os_t["s_ai_out"]; cur_pr[union_idx] = os_t["s_pr_out"]
            cur_M[union_idx] = os_t["M_psd_out"]; cur_D[union_idx] = os_t["D_val_out"]; cur_W[union_idx] = os_t["W_fast_out"]
            cur_emb[union_idx] = os_t["emb_ai"]; cur_l[union_idx] = os_t["logit_ai"]

            ai_sub = ai_active[union_idx]
            if np.any(ai_sub):
                ai_g = union_idx[ai_sub]
                lg_ai[ai_g] = os_t["logit_ai"][ai_sub]
                emb_ai[ai_g] = os_t["emb_ai"][ai_sub]
                r_ai[ai_g] = ti + 1
                ai_active[ai_g] = _need_more_ai(os_t["logit_ai"][ai_sub], os_t["u_halt"][ai_sub], ti + 1)
            pr_sub = pr_active[union_idx]
            if np.any(pr_sub):
                pr_g = union_idx[pr_sub]
                lg_pr[pr_g] = os_t["logit_promo"][pr_sub]
                emb_pr[pr_g] = os_t["emb_pr"][pr_sub]
                r_pr[pr_g] = ti + 1
                if force_depth is None:
                    p_pr_s = self._prob_pr(os_t["logit_promo"][pr_sub])
                    pr_active[pr_g] = (p_pr_s >= 0.08) & (p_pr_s <= 0.92)
        return {"logit_ai_deep": lg_ai, "logit_promo": lg_pr, "emb_ai": emb_ai, "emb_pr": emb_pr, "hop_witness": hop_w, "rung_ai": r_ai, "rung_pr": r_pr}

    def _run_long_doc_clean(self, cl: str, force_depth: int | None = None) -> tuple[float, float, float]:
        std_chunks = plan_long_chunks_v11(cl, max_chunks=6)
        fr_cfg = self.long_focal_router or {}
        use_fr = bool(fr_cfg.get("enabled", False)) and len(cl) >= self.long_char_trigger
        focal_chunk = None
        if use_fr:
            win_c = int(fr_cfg.get("win_chars", 160))
            lam = float(fr_cfg.get("lambda", 0.92))
            kd = self._rust_fe.kadane_focal_window(cl, win_chars=win_c, lam=lam) if (self._rust_fe is not None and hasattr(self._rust_fe, "kadane_focal_window")) else None
            if kd is None:
                kd = kadane_focal_window_py(self.charlm, cl, win_chars=win_c, lam=lam)
            fs, fe = int(kd[0]), int(kd[1])
            ftxt = cl[fs:fe].strip() if fe > fs else ""
            if len(ftxt) >= 24:
                n_cl = max(1, len(cl))
                q_c = sum(1 for ch in ftxt if ch in "「」『』“”\"'《》【】")
                q_frac = min(1.0, float(q_c) / max(4.0, len(ftxt) * 0.08))
                focal_chunk = {
                    "text": ftxt,
                    "chunk_meta": np.array([fs / n_cl, fe / n_cl, min(1.0, len(ftxt) / 280.0), q_frac, 0.0, 1.0], np.float32),
                }

        all_chunks = list(std_chunks) + ([focal_chunk] if focal_chunk is not None else [])
        ctxs = [c["text"] for c in all_chunks]
        c1, c2, c3, cm, cf, sups, m6_ph, m7_surf, m7_uisr = self._extract_r0_clean(ctxs)
        la0, _, _, _, _, zc = self._run_sess(self.sess_r0, self._in_r0, {
            "c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf, "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
        })
        dp = self._run_anytime_deep(ctxs, zc, la0, sups, force_depth=force_depth)

        # `6d10878` Fix: Feed unshifted Deep chunk logits to `sess_long`, then apply unified `(la0_doc, doc_ai_deep)` EBA-H!
        n_std = len(std_chunks)
        meta_std = np.stack([c["chunk_meta"] for c in std_chunks], 0).astype(np.float32)[None]
        valid_std = np.ones((1, n_std), np.float32)
        da_std, dp_std, ts_std = self._run_sess(self.sess_long, self._in_long, {
            "chunk_emb_ai": dp["emb_ai"][:n_std][None], "chunk_emb_pr": dp["emb_pr"][:n_std][None],
            "chunk_lg_ai": dp["logit_ai_deep"][:n_std][None], "chunk_lg_pr": dp["logit_promo"][:n_std][None],
            "chunk_meta": meta_std, "chunk_valid": valid_std,
        })
        doc_ai_deep, doc_pr, titan_s = float(da_std[0]), float(dp_std[0]), float(ts_std[0])

        dc1, dc2, dc3, dcm, dcf, _, dm6, dm7s, dm7u = self._extract_r0_clean([cl])
        la0_doc = self._run_sess(self.sess_r0, self._in_r0, {
            "c1": dc1, "c2": dc2, "c3": dc3, "mask": dcm, "feats": dcf, "m6_ph": dm6, "m7_surf": dm7s, "m7_uisr": dm7u,
        })[0]
        doc_ai = float(apply_crossview_late_fusion(la0_doc, np.array([doc_ai_deep], np.float32), self.crossview_fusion)[0])

        # `6d10878` Fix: DS-TitanGuard-gated & quote-gated FocalRouter (`titan_s >= 0.85`, Promo untouched -> F6 === 0.0!)
        if focal_chunk is not None:
            fq = float(focal_chunk["chunk_meta"][3])
            titan_gate = float(fr_cfg.get("titan_gate", 0.85))
            if fq < 0.25 and titan_s >= titan_gate:
                fused_focal = float(apply_crossview_late_fusion(la0[-1:], dp["logit_ai_deep"][-1:], self.crossview_fusion)[0])
                doc_ai = max(doc_ai, fused_focal)
        doc_ai_safe = doc_ai + 1e-3 * float(expit(titan_s))
        return doc_ai_safe, doc_pr, titan_s

    def predict_batch(
        self, texts: list[str], max_batch: int = 32, force_full: bool = False, force_depth: int | None = None
    ) -> list[dict[str, Any]]:
        if not texts:
            return []
        if self._rust_fe is not None:
            cleans, _ = self._rust_fe.canonicalize_with_spoof_batch(texts, max_chars=2048)
        else:
            cleans = [canonicalize_zero_pii_v150(t)[0] for t in texts]

        out: list[dict[str, Any] | None] = [None] * len(texts)
        short_idx = [i for i, cl in enumerate(cleans) if len(cl) < self.long_char_trigger]
        long_idx = [i for i, cl in enumerate(cleans) if len(cl) >= self.long_char_trigger]

        for li in long_idx:
            da, dp, ts = self._run_long_doc_clean(cleans[li], force_depth=force_depth)
            out[li] = {
                "logit_ai": da, "prob_ai": float(self._prob_ai(np.array([da], np.float32))[0]),
                "logit_promo": dp, "prob_promo": float(self._prob_pr(np.array([dp], np.float32))[0]),
                "exit_rung_ai": 5, "exit_rung_promo": 5, "titan_surprise_max": ts,
            }

        for st in range(0, len(short_idx), max_batch):
            sub_idx = short_idx[st : st + max_batch]
            sub_cl = [cleans[i] for i in sub_idx]
            c1, c2, c3, cm, cf, sups, m6_ph, m7_surf, m7_uisr = self._extract_r0_clean(sub_cl)
            la0, lp0, da0, dp0, papd0, zc = self._run_sess(self.sess_r0, self._in_r0, {
                "c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf, "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
            })
            pa0 = self._prob_ai(la0, is_r0=True)
            pp0 = self._prob_pr(lp0, is_r0=True)

            ai_exit = np.zeros((len(sub_idx),), dtype=bool)
            pr_exit = np.zeros((len(sub_idx),), dtype=bool)
            if not force_full and force_depth is None:
                for j, cl in enumerate(sub_cl):
                    ai_exit[j] = self._check_r0_iut_exit(float(pa0[j]), float(da0[j]), float(papd0[j]), len(cl))
                    pr_pol = self.r0_pr_policy
                    if pr_pol.get("enabled") and len(cl) <= int(pr_pol.get("max_chars", 180)):
                        pr_exit[j] = bool(pp0[j] <= float(pr_pol.get("tau_promo", 0.015)) and dp0[j] <= float(pr_pol.get("defer_max", 0.35)))

            need_deep = np.where(~(ai_exit & pr_exit))[0]
            dp_res = None
            if len(need_deep) > 0:
                dp_res = self._run_anytime_deep([sub_cl[j] for j in need_deep], zc[need_deep], la0[need_deep], sups[need_deep], force_depth=force_depth)
                fused_ai = apply_crossview_late_fusion(la0[need_deep], dp_res["logit_ai_deep"], self.crossview_fusion)
                p_ai_d = self._prob_ai(fused_ai, is_r0=False)
                p_pr_d = self._prob_pr(dp_res["logit_promo"], is_r0=False)
                deep_map = {int(j): k for k, j in enumerate(need_deep)}
            else:
                deep_map = {}

            for j, g_idx in enumerate(sub_idx):
                if ai_exit[j]:
                    f_la, f_pa, r_a = float(la0[j]), float(pa0[j]), 0
                else:
                    k = deep_map[j]
                    f_la, f_pa, r_a = float(fused_ai[k]), float(p_ai_d[k]), int(dp_res["rung_ai"][k])
                if pr_exit[j]:
                    f_lp, f_pp, r_p = float(lp0[j]), float(pp0[j]), 0
                else:
                    k = deep_map[j]
                    f_lp, f_pp, r_p = float(dp_res["logit_promo"][k]), float(p_pr_d[k]), int(dp_res["rung_pr"][k])
                out[g_idx] = {
                    "logit_ai": f_la, "prob_ai": f_pa, "logit_promo": f_lp, "prob_promo": f_pp,
                    "exit_rung_ai": r_a, "exit_rung_promo": r_p, "titan_surprise_max": 0.0,
                }
        return [x for x in out if x is not None]


# ---------------------------------------------------------------------------
# 9. 28-Gate Automated CI Suite (`run_v180_ci_gates`)
# ---------------------------------------------------------------------------

def run_v180_ci_gates(
    model: MeguvizV180MesospherePrimeModel,
    tokenizer: BiliPickyBPETokenizer,
    export_report: dict[str, Any],
    release_dir: Path,
    device: torch.device,
    charlm: CompactCharLMV150 | None = None,
    engine: MeguvizV180CascadeEngine | None = None,
) -> dict[str, Any]:
    model.eval()
    ci: dict[str, Any] = {}
    eng = engine if engine is not None else MeguvizV180CascadeEngine(release_dir, threads=4, r0_threads=2)

    def _infer(texts: list[str], outer_steps: int = 6, pad_to: int | None = None) -> dict[str, Any]:
        cleans = [canonicalize_zero_pii_v150(t)[0] for t in texts]
        c1, c2, c3, cm, cf, _, sups = extract_apex_char_batch_v160(
            cleans, b2=model.r0_b2, b3=model.r0_b3, already_canonical=True, charlm=charlm
        )
        bs = len(cleans)
        if pad_to is not None and c1.shape[1] < pad_to:
            dp = pad_to - c1.shape[1]
            c1, c2, c3, cm = np.pad(c1, ((0, 0), (0, dp))), np.pad(c2, ((0, 0), (0, dp))), np.pad(c3, ((0, 0), (0, dp))), np.pad(cm, ((0, 0), (0, dp)))

        f56_l, encs, offs_l = [], [], []
        for cl in cleans:
            _, f56, _ = extract_style_features_56d(cl)
            e_i, e_o = encode_bpe_head_tail_with_offsets_v150(tokenizer, cl, max_len=model.max_len, head_len=model.head_len)
            f56_l.append(f56); encs.append(e_i); offs_l.append(e_o)
        engs = [make_engram_bigram_ids(s, model.engram_buckets) for s in encs]
        ml = max(2, max(len(s) for s in encs))
        if pad_to is not None:
            ml = max(ml, pad_to)
        ids = np.full((bs, ml), tokenizer.pad_id, np.int64)
        msk = np.zeros((bs, ml), np.int64)
        eg = np.zeros((bs, ml), np.int64)
        loc = np.zeros((bs, ml, LOCAL_CHARLM_DIM_V150), np.float32)
        qsc = np.zeros((bs, ml, QUOTE_SCOPE_DIM_V161), np.float32)
        for i, s in enumerate(encs):
            ns = len(s)
            ids[i, :ns], msk[i, :ns], eg[i, :ns] = s, 1, engs[i]
            if charlm is not None:
                loc[i, :ns] = charlm.extract_token_local_8ch(cleans[i], offs_l[i])
            if model.use_discourse_ops:
                qsc[i, :ns] = extract_token_quote_scope_4d_v161(cleans[i], offs_l[i])
        bpe_lens = np.array([len(s) for s in encs], np.int64)
        m6_ph, m7_surf, m7_uisr = extract_v170_sidecar_batch(cleans, bpe_lens, charlm=charlm)
        with torch.no_grad():
            return model(
                torch.from_numpy(ids).to(device), torch.from_numpy(msk).to(device),
                torch.from_numpy(np.stack(f56_l, 0).astype(np.float32)).to(device),
                torch.from_numpy(eg).to(device), torch.from_numpy(loc).to(device),
                torch.from_numpy(c1).to(device), torch.from_numpy(c2).to(device), torch.from_numpy(c3).to(device),
                torch.from_numpy(cm).to(device), torch.from_numpy(cf).to(device),
                torch.from_numpy(sups).to(device), torch.from_numpy(qsc).to(device),
                torch.from_numpy(m6_ph).to(device), torch.from_numpy(m7_surf).to(device), torch.from_numpy(m7_uisr).to(device),
                outer_steps=outer_steps, return_diagnostics=True,
            )

    # 1. C1 Zero-PII
    oa = _infer(["回复 @测试A : 关注工种号交流2群 168688884 助理老师：xhs54199 领取资料[doge]"])
    ob = _infer(["回复 @UltraLongRandomUserName_998877665544332211 : 关注工种号交流2群 999888777 助理老师：abc98765 领取资料[doge]"])
    pii_keys = ("logit_ai_r0", "p_apd_safe", "logit_ai_r1", "logit_ai_t1", "logit_ai_t2", "logit_ai_t4", "logit_ai_t6", "logit_promo", "u_halt_t1", "u_halt_t4")
    pii_d = float(max(abs(float(oa[k][0].item()) - float(ob[k][0].item())) for k in pii_keys))
    ci["V180_C1_zero_pii_all_rungs"] = {"max_abs_diff": pii_d, "pass": pii_d == 0.0}

    # 2. F6 Model Structural Promo->AI Firewall (+12 Promo weights/biases -> uint32 xor === 0!)
    t_fw = ["笑死我了，这个插件装完直接起飞[doge]", "关注工种号交流2群 168688884 领全套资料"]
    o_base = _infer(t_fw, outer_steps=6)
    with torch.no_grad():
        c_meta_fw = torch.tensor([[[0.0, 0.5, 0.4, 0.0, 0.0, 1.0], [0.5, 1.0, 0.4, 0.0, 0.0, 1.0]]], device=device, dtype=torch.float32)
        c_val_fw = torch.ones((1, 2), device=device, dtype=torch.float32)
        ld_ai_b, _, ts_b = model.aggregate_long_chunks(
            o_base["emb_ai"].unsqueeze(0), o_base["emb_pr"].unsqueeze(0),
            o_base["logit_ai"].unsqueeze(0), o_base["logit_promo"].unsqueeze(0), c_meta_fw, c_val_fw,
        )
        pr_params = [
            model.cbm_pr_enc.bias, model.promo_head.bias, model.r1_promo_head[-1].bias, model.rung0.promo_head.bias,
            model.pr_attr_attn[-1].bias, model.long_agg.long_pr_attn[-1].bias, model.long_agg.long_pr_head.bias,
        ]
        if model.use_discourse_ops:
            pr_params.append(model.disc_pr_proj[1].bias)
        saved = [p.clone() for p in pr_params]
        for p in pr_params:
            p.add_(12.0)
        o_pert = _infer(t_fw, outer_steps=6)
        ld_ai_p, _, ts_p = model.aggregate_long_chunks(
            o_pert["emb_ai"].unsqueeze(0), o_pert["emb_pr"].unsqueeze(0),
            o_pert["logit_ai"].unsqueeze(0), o_pert["logit_promo"].unsqueeze(0), c_meta_fw, c_val_fw,
        )
        for p, sv in zip(pr_params, saved):
            p.copy_(sv)
    ai_fw_keys = ("logit_ai_r0", "p_defer_ai_r0", "p_apd_safe", "logit_ai_r1", "logit_ai_t1", "logit_ai_t2", "logit_ai_t4", "logit_ai_t6", "u_halt_t1", "u_halt_t4")
    fw_diff = float(max(max((o_base[k] - o_pert[k]).abs().max().item() for k in ai_fw_keys), float((ld_ai_b - ld_ai_p).abs().max().item()), float((ts_b - ts_p).abs().max().item())))
    fw_xor = int(max(
        max(int(np.bitwise_xor(o_base[k].detach().float().cpu().numpy().view(np.uint32), o_pert[k].detach().float().cpu().numpy().view(np.uint32)).max()) for k in ai_fw_keys),
        int(np.bitwise_xor(ld_ai_b.detach().float().cpu().numpy().view(np.uint32), ld_ai_p.detach().float().cpu().numpy().view(np.uint32)).max()),
        int(np.bitwise_xor(ts_b.detach().float().cpu().numpy().view(np.uint32), ts_p.detach().float().cpu().numpy().view(np.uint32)).max()),
    ))
    ci["V180_F6_model_promo_to_ai_firewall"] = {"max_leak_diff": fw_diff, "max_uint32_xor": fw_xor, "pass": (fw_diff == 0.0 and fw_xor == 0)}

    # 3. P1 Exact Pad Invariance (odd & even -> < 1e-4)
    p1_s = _infer(["笑死，这不就是纯纯的标题党吗"], outer_steps=6, pad_to=None)
    p1_o = _infer(["笑死，这不就是纯纯的标题党吗"], outer_steps=6, pad_to=127)
    p1_e = _infer(["笑死，这不就是纯纯的标题党吗"], outer_steps=6, pad_to=128)
    p1_keys = ("logit_ai_r0", "logit_ai_r1", "logit_ai_t1", "logit_ai_t2", "logit_ai_t4", "logit_ai_t6", "logit_promo", "u_halt_t1", "u_halt_t4")
    p1_max = float(max(
        max(abs(float(p1_s[k][0].item()) - float(p1_o[k][0].item())) for k in p1_keys),
        max(abs(float(p1_s[k][0].item()) - float(p1_e[k][0].item())) for k in p1_keys),
    ))
    ci["V180_P1_pad_invariance_odd_even"] = {"max_diff": round(p1_max, 8), "pass": p1_max < 1e-4}

    # 4. S1 Per-slot bound & Cayley orthogonality
    g0 = model.core.blocks[0].c1_cayley_gamma.detach().float().clamp(-2.5, 2.5)
    c_u, s_u = (1.0 - g0 * g0) / (1.0 + g0 * g0), (2.0 * g0) / (1.0 + g0 * g0)
    cayley_err = float((c_u * c_u + s_u * s_u - 1.0).abs().max().item())
    max_sn = float(max(sl.float().norm(dim=-1).max().item() for sl in o_base["s_ai_steps"]))
    ci["V180_S1_per_slot_bound_and_cayley"] = {"cayley_unit_err": round(cayley_err, 8), "max_slot_norm_t1_t6": round(max_sn, 4), "pass": (cayley_err < 1e-5 and max_sn <= model.core.r_cap + 1e-3)}

    # 5. M5 RI-Meso-PSD-L PSD Matrix
    m_eigs = np.linalg.eigvalsh(o_base["M_psd_final"][0].detach().float().cpu().numpy())
    m_tr = float(np.trace(o_base["M_psd_final"][0].detach().float().cpu().numpy()))
    ci["V180_M5_psd_matrix_valid"] = {"min_eig": round(float(m_eigs.min()), 6), "trace": round(m_tr, 4), "pass": bool(m_eigs.min() >= -1e-5 and m_tr <= 1.05)}

    # 6. RF Impulse Span & Zero Pad Leak
    with torch.no_grad():
        x0 = torch.zeros((1, 64, model.dim), device=device)
        m_rf = torch.zeros((1, 64), device=device, dtype=torch.long); m_rf[:, :50] = 1
        x1 = x0.clone(); x1[:, 25, 0] = 1.0
        yf0, yf1 = x0, x1
        for pb in model.prelude_blocks:
            yf0, yf1 = pb(yf0, m_rf), pb(yf1, m_rf)
        pad_leak_full = float((yf1 - yf0).abs().max(dim=-1).values[0, 50:].max().item())
        if model.use_rtd_stem:
            diff_rf = (yf1 - yf0).abs().max(dim=-1).values[0]
            nz = torch.where(diff_rf[:50] > 1e-6)[0]
            obs_span = int(nz.max().item() - nz.min().item() + 1) if len(nz) > 0 else 0
            pad_leak = pad_leak_full
            rf_pass = bool(obs_span >= 25 and pad_leak == 0.0)
        else:
            saved_se = [pb.se for pb in model.prelude_blocks]
            for pb in model.prelude_blocks:
                pb.se = None
            y0, y1 = x0, x1
            for pb in model.prelude_blocks:
                y0, y1 = pb(y0, m_rf), pb(y1, m_rf)
            for pb, sm in zip(model.prelude_blocks, saved_se):
                pb.se = sm
            diff_rf = (y1 - y0).abs().max(dim=-1).values[0]
            nz = torch.where(diff_rf[:50] > 1e-6)[0]
            obs_span = int(nz.max().item() - nz.min().item() + 1) if len(nz) > 0 else 0
            pad_leak = max(pad_leak_full, float(diff_rf[50:].max().item()))
            rf_pass = bool(obs_span == 25 and pad_leak == 0.0)
    ci["V180_RF_IMPULSE_SPAN"] = {"observed_span": obs_span, "pad_leak": pad_leak, "pass": rf_pass}

    # 7-8. SoftBall & Support Gate
    with torch.no_grad():
        hb_n = float(model.ai_head.project_ball(torch.full((1, AI_END_V130), 1e4, device=device)).norm().item())
        rc = float(model.ai_head.effective_r_cap().item())
    ci["V180_L1_softball_bound"] = {"huge_ball_norm": round(hb_n, 4), "r_cap": round(rc, 4), "pass": hb_n <= rc + 1e-3}
    g_lo = float(model.compute_support_gate(torch.tensor([4.0], device=device)).item())
    g_hi = float(model.compute_support_gate(torch.tensor([36.0], device=device)).item())
    ci["V180_C13_support_gate"] = {"g_at_4": round(g_lo, 4), "g_at_36": round(g_hi, 4), "pass": (g_lo < 0.25 and g_hi > 0.85)}

    # 9-12. Bootable <= 5.00 MiB, 4-stage parity, Zero Forbidden Ops, Cold-Start Parity
    ci["V180_B10_bootable_le_5p00_mib"] = {"bootable_mib": export_report["bootable_mib"], "bootable_bytes": export_report["bootable_bytes"], "pass": bool(export_report["bootable_le_5p00_mib"])}
    ci["V180_ONNX_4stage_fp32_parity"] = {
        "r0_diff": export_report["r0_fp32_max_diff"], "t1_diff": export_report["t1_fp32_max_diff"],
        "loop_step_diffs": export_report["loop_step_diffs_t2_to_t6"], "long_diff": export_report["long_fp32_max_diff"],
        "pass": bool(export_report["onnx_exact_pass"]),
    }
    ci["V180_ONNX_ZERO_FORBIDDEN_OPS"] = {"by_stage": export_report["forbidden_ops_by_stage"], "total": export_report["forbidden_ops_total"], "pass": export_report["forbidden_ops_total"] == 0}
    with zipfile.ZipFile(export_report["bootable_zip"], "r") as zf:
        z_mgvz = zf.read("bundle_v10_mesosphere_v180.mgvz")
    disk_mgvz = (release_dir / "bundle_v10_mesosphere_v180.mgvz").read_bytes()
    ci["V180_COLD_START_BOOT_PARITY"] = {"exact_match": (z_mgvz == disk_mgvz), "pass": (z_mgvz == disk_mgvz)}

    # 13-14. LUT Floors
    lut_r0_001 = float(apply_spline_temp_lut(np.array([-7.0], np.float32), eng.lut_ai_r0)[0]) if eng.lut_ai_r0 is not None else 0.001
    ci["V180_AI_LUT_FLOOR"] = {"lut_ai_r0_at_neg7": round(lut_r0_001, 6), "pass": lut_r0_001 < 0.08}
    p_wild = eng.predict_batch(["哈哈哈笑死", "今天天气真不错", "这个视频讲得挺清楚的"], force_full=True)
    med_pr = float(np.median([x["prob_promo"] for x in p_wild]))
    ci["V180_PR_LUT_FLOOR"] = {"median_promo_wild": round(med_pr, 5), "pass": med_pr < 0.25}

    # 15-19. E2E ORT C1, F6 Short, F6 Long (>=400c), IUT Exit, Anytime Routes
    r_c1a = eng.predict_batch(["回复 @Alice123 : 交流群 123456789 领资料"], force_full=True)[0]
    r_c1b = eng.predict_batch(["回复 @VeryLongUserName_9999999 : 交流群 987654321 领资料"], force_full=True)[0]
    ci["V180_E2E_C1_zero_pii"] = {"diff": abs(r_c1a["prob_ai"] - r_c1b["prob_ai"]), "pass": abs(r_c1a["prob_ai"] - r_c1b["prob_ai"]) == 0.0}

    old_pr_pol = dict(eng.r0_pr_policy)
    eng.r0_pr_policy = {"enabled": True, "tau_promo": 0.99, "defer_max": 0.99, "max_chars": 180}
    rs_a = eng.predict_batch(["笑死我了，这视频太好玩了[doge]"], force_full=False)[0]
    eng.r0_pr_policy = {"enabled": False}
    rs_b = eng.predict_batch(["笑死我了，这视频太好玩了[doge]"], force_full=False)[0]
    xor_s = int(np.bitwise_xor(np.float32(rs_a["logit_ai"]).view(np.uint32), np.float32(rs_b["logit_ai"]).view(np.uint32)))
    ci["V180_E2E_F6_decoupled_short"] = {"u32_xor": xor_s, "pass": xor_s == 0}

    long_400 = ("先声明我不是水军，纯分享真实体验。" * 6) + ("从客观维度分析，该方案不仅体现结构优势，而且反映了必然演进趋势。" * 4) + ("大伙按需选择别被带节奏[doge]。" * 5)
    eng.r0_pr_policy = {"enabled": True, "tau_promo": 0.99, "defer_max": 0.99, "max_chars": 180}
    rl_a = eng.predict_batch([long_400], force_full=False)[0]
    eng.r0_pr_policy = {"enabled": False}
    rl_b = eng.predict_batch([long_400], force_full=False)[0]
    eng.r0_pr_policy = old_pr_pol
    xor_l = int(np.bitwise_xor(np.float32(rl_a["logit_ai"]).view(np.uint32), np.float32(rl_b["logit_ai"]).view(np.uint32)))
    ci["V180_E2E_F6_decoupled_long"] = {"u32_xor": xor_l, "titan_surprise_max": round(rl_a["titan_surprise_max"], 4), "pass": (xor_l == 0 and rl_a["exit_rung_ai"] == 5)}

    old_ai_pol = dict(eng.r0_ai_policy)
    eng.r0_ai_policy = {"enabled": True, "max_chars": 180, "strata": [{"lo_chars": 0, "hi_chars": 180, "enabled": True, "tau_ai_lo": 0.999, "apd_safe_min": 0.0, "defer_max": 1.0}]}
    r_iut = eng.predict_batch(["哈哈挺好玩"], force_full=False)[0]
    eng.r0_ai_policy = old_ai_pol
    ci["V180_E2E_IUT_STRATIFIED_EXIT"] = {"exit_rung_ai": r_iut["exit_rung_ai"], "pass": r_iut["exit_rung_ai"] == 0}

    rt1 = eng.predict_batch(["测试路由"], force_depth=1)[0]["exit_rung_ai"]
    rt4 = eng.predict_batch(["测试路由"], force_depth=4)[0]["exit_rung_ai"]
    rt6 = eng.predict_batch(["测试路由"], force_depth=6)[0]["exit_rung_ai"]
    ci["V180_E2E_ANYTIME_ROUTES"] = {"t1": rt1, "t4": rt4, "t6": rt6, "long": rl_a["exit_rung_ai"], "pass": (rt1 == 1 and rt4 == 4 and rt6 == 6 and rl_a["exit_rung_ai"] == 5)}

    # 20-22. EBA-H Monotonicity, CNMA/UISR Bounded, M6/M7 Finite
    if eng.crossview_fusion.get("formula") == "eba_h":
        ci["V180_EBA_H_FP32_MONOTONE"] = verify_eba_h_fp32_monotonicity(eng.crossview_fusion, n_pairs=10000)
    else:
        ci["V180_EBA_H_FP32_MONOTONE"] = {"skipped": True, "pass": True}
    with torch.no_grad():
        cnma_max = float(model.cnma_r(torch.full((1, M7_SURF_DIM_V170), 100.0, device=device)).abs().item()) if model.cnma_r is not None else 0.0
        uisr_max = float(model.uisr_res(torch.full((1, M7_UISR_DIM_V170), 100.0, device=device)).abs().item()) if model.uisr_res is not None else 0.0
    ci["V180_M7_CNMA_UISR_BOUNDED"] = {"cnma_max": round(cnma_max, 4), "uisr_max": round(uisr_max, 4), "pass": (cnma_max <= 1.26 and uisr_max <= 1.51)}
    m6_chk, s_chk, u_chk = extract_v170_sidecar_batch(["测试一下短评论", "", "草wwww それな"], np.array([6, 1, 5], np.int64), charlm=charlm)
    fin_ok = bool(np.isfinite(m6_chk).all() and np.isfinite(s_chk).all() and np.isfinite(u_chk).all())
    ci["V180_M6_M7_SIDECAR_FINITE"] = {"finite": fin_ok, "pass": fin_ok}

    # 23-26. J-Cert, Echo-Cert, T1..T8 Finite, B=1 ORT Latency
    alpha_eff = float((2.0 * torch.sigmoid(model.core.ri_alpha_raw)).item())
    beta_eff = float((0.25 + 0.50 * torch.sigmoid(model.core.ri_beta_raw)).item())
    o_t8 = _infer(t_fw, outer_steps=8)
    s_deltas = [float((o_t8["s_ai_steps"][k] - o_t8["s_ai_steps"][k - 1]).flatten(1).norm(dim=1).mean().item()) for k in range(1, 8)]
    q_emp = s_deltas[-1] / max(1e-6, s_deltas[0])
    ci["V180_J_CERT_COMMON_CONTRACTION"] = {"alpha_psd": round(alpha_eff, 4), "beta_psd": round(beta_eff, 4), "q_emp_d8_over_d2": round(q_emp, 4), "pass": bool(alpha_eff <= 2.001 and beta_eff <= 0.751 and q_emp < 1.0)}

    if model.use_ar_uloop:
        lam_v, kap_v = model.core.blocks[0].effective_ar_params()
        lam_f, kap_f = float(lam_v.item()), float(kap_v.item())
        r_echo = (1.0 - lam_f) + kap_f * 0.5
        d_pad_max = float(p1_e["D_val_final"][0, 50:].abs().max().item()) if p1_e["D_val_final"].shape[1] > 50 else 0.0
        d_norm_max = float(o_t8["D_val_final"].float().norm(dim=-1).max().item())
        ci["V180_ECHO_CERT_AR_ULOOP"] = {"lambda_v": round(lam_f, 4), "kappa_v": round(kap_f, 4), "r_echo_ub": round(r_echo, 4), "max_D_norm": round(d_norm_max, 4), "pad_leak": d_pad_max, "pass": bool(lam_f >= 0.299 and r_echo <= 0.85 and d_norm_max <= model.core.blocks[0].ar_r_v + 1e-3 and d_pad_max == 0.0)}
    else:
        ci["V180_ECHO_CERT_AR_ULOOP"] = {"disabled": True, "pass": True}

    t8_lgs = [float(o_t8[f"logit_ai_t{k}"][0].item()) for k in range(1, 9)]
    w8_fro = float(o_t8["W_fast_final"].float().norm().item())
    ci["V180_T1_TO_T8_EXTRAP_FINITE"] = {"t4_to_t8_abs_drift": round(abs(t8_lgs[7] - t8_lgs[3]), 4), "W8_fro": round(w8_fro, 4), "pass": bool(all(math.isfinite(x) for x in t8_lgs) and math.isfinite(w8_fro) and w8_fro < 50.0)}

    t_lat_0 = time.perf_counter()
    for _ in range(10):
        eng.predict_batch(["笑死我了，这个视频讲得太清楚了[doge]"], force_full=True, force_depth=1)
    ms_b1_t1 = (time.perf_counter() - t_lat_0) * 1000.0 / 10.0
    ci["V180_B1_ORT_LATENCY_AUDIT"] = {"b1_r0_plus_t1_ms": round(ms_b1_t1, 3), "pass": bool(math.isfinite(ms_b1_t1) and ms_b1_t1 < 50.0)}

    # 27. NEW v1.8.0 Gate: `B2b` Detached Residual Bounded & ZERO `emb_ai` Mutation!
    with torch.no_grad():
        if model.b2b_hopfield is not None:
            huge_e = torch.randn((2, AI_END_V130), device=device) * 50.0
            dh_chk, hw_chk = model.b2b_hopfield(huge_e, torch.ones((2,), device=device))
            dh_max = float(dh_chk.abs().max().item())
            # Verify logit_ai_t1 == logit_ai_t1_base + delta_hop + dz_cnma + du_uisr (exact decomposition!)
            recon_err = float((o_base["logit_ai_t1"] - (o_base["logit_ai_t1_base"] + o_base["delta_hop"] + o_base["dz_cnma"] + o_base["du_uisr"])).abs().max().item())
            b2b_ok = bool(dh_max <= B2B_DELTA_CAP_V180 + 1e-4 and recon_err < 1e-5 and torch.isfinite(hw_chk).all().item())
            ci["V180_B2B_RESIDUAL_BOUNDED_NO_MUTATION"] = {"max_abs_delta_hop": round(dh_max, 4), "recon_err": round(recon_err, 8), "pass": b2b_ok}
        else:
            ci["V180_B2B_RESIDUAL_BOUNDED_NO_MUTATION"] = {"disabled": True, "pass": True}

    # 28. NEW v1.8.0 Gate: Protected PNBR-R (`|f_prev| >= tau` -> `delta === 0.0`) & `DynaSeam-v2` `m_1 === 0.0`!
    with torch.no_grad():
        c1_one = torch.randn((1, 1, AI_END_V130), device=device)
        m_one = torch.zeros((1, 1, CHUNK_META_DIM_V11), device=device)
        v_one = torch.ones((1, 1), device=device)
        ts_m1 = float(model.long_agg.compute_titan_surprise(c1_one, m_one, v_one).item())
        # Probe Protected PNBR-R gate directly with |logit_ai_prev| = 5.0 >= pnbr_protect_tau (3.0)
        d_high = model.forward_loop_step(
            o_base["s_ai_steps"][0], torch.zeros((2, model.core.n_slots - model.core.n_ai_slots, model.dim), device=device),
            o_base["M_psd_final"], o_base["D_val_final"], o_base["W_fast_final"],
            torch.randn((2, o_base["D_val_final"].shape[1], model.core.d_kv), device=device),
            torch.randn((2, o_base["D_val_final"].shape[1], model.core.d_kv), device=device),
            torch.randn((2, o_base["D_val_final"].shape[1], SKETCH_R_V170), device=device),
            torch.ones((2, o_base["D_val_final"].shape[1]), device=device, dtype=torch.long),
            torch.randn((2, (o_base["D_val_final"].shape[1] + 1) // 2, 64), device=device),
            torch.randn((2, (o_base["D_val_final"].shape[1] + 1) // 2, 64), device=device),
            torch.ones((2, (o_base["D_val_final"].shape[1] + 1) // 2), device=device),
            torch.randn((2, model.dim), device=device), torch.randn((2, model.dim), device=device),
            torch.randn((2, 32), device=device), o_base["z_char"], torch.ones((2,), device=device),
            o_base["emb_ai"], torch.full((2,), model.pnbr_protect_tau + 2.0, device=device),
            o_base["hop_witness"], torch.ones((2,), device=device), torch.zeros((2,), device=device),
        )["delta_logit_ai"].abs().max().item()
    ci["V180_PROTECTED_PNBR_AND_TITAN_M1_ZERO"] = {"pnbr_delta_above_tau": float(d_high), "titan_m1_surprise": ts_m1, "pass": bool(d_high == 0.0 and ts_m1 == 0.0)}

    ci["all_ci_passed"] = bool(all(v["pass"] for k, v in ci.items() if isinstance(v, dict) and "pass" in v))
    ci["passed_count"] = int(sum(1 for k, v in ci.items() if isinstance(v, dict) and v.get("pass")))
    ci["total_count"] = int(sum(1 for k, v in ci.items() if isinstance(v, dict) and "pass" in v))
    return ci
