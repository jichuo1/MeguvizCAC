# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 ("OmniPrism-V5") Single Source of Truth (Layer-0 Leaf).

Zero internal `meguviz_cac.*` imports (`stdlib + numpy + torch` only) so every
Layer 1..4 module (`v500_omni_model`, `v500_firewall_and_data`,
`v500_teacher_factory`, `train_v500_omni`, `eval_v500_comprehensive`,
`preflight_audit_v500_omni`) shares one immutable, acyclic contract:

- Architecture/budget/allowlist constants (`Opt 2`, `57.482M`, `n_blocks=6`,
  `ZERO U4`, `L32_strict <= 78.50 MiB`, `D9_real <= 80.00 MiB`, `18`-file ZIP
  `<= 85.00 MiB` counted-writer cap, `NON_MGVZ_OVERHEAD_MIB = 0.720`).
- `MGVZ12-A v2.1` (`version=3, n_blocks=6, align_log2=8`) byte-exact wire
  structs (`MgvzHeader 64B`, `MgvzBlockDirEntry 64B x 6`, `TocHeader 16B`,
  `MvzpHeader 32B`, `BindMapHeader 32B + BindMapEntry 48B`, `meta_v500_triad`)
  + Castagnoli `crc32c`.
- IPC/data/calibration wire structs (`BlindOuterContextV5 48B`,
  `BsbSegmentV5 48B`, `DanmakuClusterV5 36B`, `CanonCfgV5 16B`,
  `CanonMeta9 40B`, `ReplyMetaScrubbedV5 20B`, `Crf3ConfigV5 196B`,
  `IvapLutF32 3072B`, `DriftCanaryState8K 8192B`, `CalibBundleV5`).
- Exact Gate-A tie-breaks: `FORBIDDEN_ONNX_OPS_V500` (21 ops), `CBM_V5_14D`
  (`0..1` PRE-Vis, `2..3` PRE-Aud, `4..5` PRE-Page, `6..13` POST), OOB-safe
  `5,377`-logit student / `17`-bucket Soft-CTC RB-KL in FP32 `xlogy`,
  `Bench 23f` pure-FP16 Center-First Dynamic Max-Abs LN, and zero-`1.25x`-brake
  `build_asymmetric_onset_targets_v500`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
import re
import struct
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Core Identity, Numerics, Budget & Allowlist Constants (Opt 2 SSOT)
# ---------------------------------------------------------------------------

V500_ARCH_NAME = "meguviz_cac_omniprism_v500_opt2"
V500_OMNI_ARCH = V500_ARCH_NAME
V500_VERSION_TAG = "v5.0.0-OmniPrism-V5"
V500_ABI_HEX = 0x00050000
CANON_VER_V500 = 5

# FP16 / FTZ safety constants (Bench 23f verified; 0 subnormals, 0 -1e9!)
FP16_MASK_NEG = -1e4
FP16_MIN_NORMAL = 6.103515625e-5  # exact 2**-14
FP16_MAX_NORMAL = 65504.0
FP16_LN_EPS_TRUNK = 1e-5
FP16_LN_EPS_SUBLN = 1e-4

# Volume & ZIP-bomb budgets (ZERO U4; bp2/sc_bp2 saves D9 ONLY, 0.000 on L32!)
OPT2_TARGET_PARAMS = 57_482_000
OPT2_M1_FP16_BUDGET = 6_000_000
OPT2_M4_FP16_BUDGET = 9_000_000
LARDO_B_M1_FP16 = OPT2_M1_FP16_BUDGET
LARDO_B_M4_FP16 = OPT2_M4_FP16_BUDGET
OPT2_L32_MAX_MIB = 78.50
OPT2_D9_MAX_MIB = 80.00
MAX_MGVZ_FILE_MIB = 79.00
MAX_PLUGIN_ZIP_MIB = 85.00
MAX_PLUGIN_ZIP_BYTES = 85 * 1024 * 1024  # 89,128,960 B counted-writer cap
NON_MGVZ_OVERHEAD_MIB = 0.720            # Conservative 18-file non-.mgvz D9 cap
MAX_ZIP_ENTRY_RATIO_1MIB = 20.0
DEFAULT_LARDO_PLAN_V500 = "opt2_v500_z5"

# Tokenizer, Prime Engram (<16,384 native CoreML ANE Gather), and timing grid
VOCAB_SIZE_V500 = 12_288
CJK_VOCAB_END_V500 = 5_376
ENGRAM_HEADS_V500 = 4
ENGRAM_BUCKETS_V500 = 16_382  # row 0 = pad === +0.0f; rows 1..16381 = prime mod
ENGRAM_PRIME_MOD_V500 = 16_381
ENGRAM_DIM_V500 = 32
ROPE_THETA_V500 = 160_000.0
ROPE_THETA_LOCAL_V500 = 10_000.0
ROPE_ORIGIN_TICK_V500 = 1024

TMROPE_TICK_HZ = 50
TMROPE_MAX_TICKS = 3072
AUDIO_SAMPLE_RATE = 16_000
AUDIO_MEL_HZ = 100
AUDIO_SUBSAMPLE_STRIDE = 8
AUDIO_CTC_HZ = 12.5
AUDIO_Q_HZ = 3.125
AUDIO_RING_CHUNK_MEL = 256       # 2.56s live chunk
AUDIO_VOD_CHUNK_MEL = 1536       # 15.36s VOD chunk
TEMPORAL_MAX_SEC = 60

# Soft-CTC OOB-safe 5,377-logit student / 17-bucket teacher simplex
CTC_SPECIAL_PREFIX_LEN = 8       # [0..7] special tokens [PAD]..[UNK]; [8..5375] 5,368 primary Han
CTC_VOCAB = 5_376
V_CTC_HAN = CTC_VOCAB
CTC_BLANK_IDX = 5_376
CTC_BLANK_SLOT = CTC_BLANK_IDX
CTC_REM_IDX = 5_377
CTC_PREM_SLOT = CTC_REM_IDX
CTC_STUDENT_LOGITS = 5_377       # [0..5375] Han + 5376 <blank>; 5377 NOT a logit!
CTC_TEACHER_SIMPLEX = 5_378      # teacher space includes p_rem(5377)
CTC_TOTAL_CLASSES = CTC_TEACHER_SIMPLEX
CTC_TOP_HAN_K = 14
CTC_BUCKETS_K = 17               # [0..13]=top14 Han, 14=blank, 15=p_rem, 16=tail_han
CTC_REM_HIGH_GATE_THR = 0.35
CTC_REM_HIGH_GATE_WEIGHT = 0.25

# Canonical CLI stage order (M4a locks block234_sha256 BEFORE FP16 M3b Sys2!)
STAGE_NAMES_V500: Tuple[str, ...] = (
    "stage0-pretrain",
    "m1-text",
    "m2a-audio",
    "m2b-vision",
    "m3a-omni",
    "m4a-lardo-qat",
    "m3b-sys2",
    "m4b-calib-meta",
    "all",
)

# Supervision tiers & hard-negative subkind taxonomy
TIER0_CLEAN_OR_HN = 0
TIER0_CLEAN_HN = TIER0_CLEAN_OR_HN
TIER1_BSB_GOLD = 1
TIER2_DM_DOUBLE = 2
TIER3_PINNED_MIL = 3

SUBKIND_V5_SPEC: Tuple[str, ...] = (
    "clean",                   # 0
    "HN4_INTERACTION",         # 1
    "HN4_SELFPROMO_MERCH",     # 2 (R10 own-store/charge, pauc_eligible=0)
    "HN_DEBUNK_REACTION",      # 3 (pauc_eligible=1)
    "HN_PARODY",               # 4 (pauc_eligible=1)
    "HN_GACHA_UI",             # 5 (pauc_eligible=1)
    "HN_FINANCE_NEWS",         # 6 (pauc_eligible=1)
    "HN_UNPAID_REVIEW_Q4",     # 7 (pauc_eligible=1)
)
SUBKIND_PAUC_ELIGIBLE: Dict[int, float] = {
    0: 1.0,
    1: 1.0,
    2: 0.0,
    3: 1.0,
    4: 1.0,
    5: 1.0,
    6: 1.0,
    7: 1.0,
}

# Exact Gate-A Tie-Break #1 (#535 §1 / #191 verbatim):
# R00..R05 PRE-fusion (u32_xor === 0), R06..R13 POST-fusion multimodal defense.
CBM_V5_14D: Tuple[str, ...] = (
    "VIS_PRODUCT_CARD_OR_PIP",             # 0  PRE-Vis
    "VIS_QR_OCR_OR_ZHSUB_CTA",             # 1  PRE-Vis
    "AUD_CTA_OR_COUPON",                   # 2  PRE-Aud
    "AUD_JINGLE_OR_SEGUE_SHIFT",           # 3  PRE-Aud
    "PAGE_COMMERCE_LINK_OR_CM",            # 4  PRE-Page (>= 0.0)
    "PAGE_EXPLICIT_NO_AD_DISCLOSURE",      # 5  PRE-Page (>= -0.50; >= -0.15 if R04>=0.5 or R01)
    "XM_BRAND_CONTINUITY",                 # 6  POST
    "DEF_DEBUNK_QUOTE_OR_REACTION",        # 7  POST
    "DEF_PURE_PARODY_NO_CTA",              # 8  POST
    "DEF_DIEGETIC_GAME_UI",                # 9  POST
    "DEF_FINANCE_NEWS_OR_OFFICIAL_UI",     # 10 POST
    "DEF_UNPAID_REVIEW_OR_OSS_Q4",         # 11 POST
    "DEF_CREATOR_OWN_MERCH_OR_CHARGE_HN4", # 12 POST
    "DEF_ORGANIC_INTERACTION_OR_TOPIC",    # 13 POST
)
CBM_V5_14D_IDX = CBM_V5_14D
CBM_V5_14D_MAP: Dict[str, int] = {k: i for i, k in enumerate(CBM_V5_14D)}
CBM_V5_PRE_SLICE = slice(0, 6)
CBM_V5_POST_SLICE = slice(6, 14)

# Exact 21 Forbidden Opset-17 ONNX Ops (#532 §1; DynamicQuantizeLinear allowed
# ONLY in Tier-A DynInt8 runtime graphs, rejected when allow_dyn_int8=False!)
FORBIDDEN_ONNX_OPS_V500: frozenset[str] = frozenset({
    "Tile",
    "Loop",
    "If",
    "NonZero",
    "TopK",
    "Range",
    "Mod",
    "Resize",
    "GridSample",
    "LSTM",
    "GRU",
    "Scan",
    "Where",
    "ScatterND",
    "ScatterElements",
    "GatherND",
    "Cos",
    "Sin",
    "SpaceToDepth",
    "DepthToSpace",
    "ConvTranspose",
})
FP32_BASE_EXTRA_FORBIDDEN_OPS_V500: frozenset[str] = frozenset({
    "DynamicQuantizeLinear",
    "QuantizeLinear",
    "DequantizeLinear",
    "Erf",
    "Einsum",
})
MAX_ONNX_RANK_V500 = 4

# Exact 13 zero-dynamic-axis static shape buckets
STATIC_SHAPE_BUCKETS_V500: Dict[str, Tuple[int, ...]] = {
    "r0_256":           (1, 256),
    "text_64":          (1, 64),
    "text_128":         (1, 128),
    "text_256":         (1, 256),
    "text_512":         (1, 512),
    "vis_land_live":    (1, 3, 192, 320),   # 16:9 / 21:9 letterboxed Live
    "vis_port_live":    (1, 3, 320, 192),   # 9:16 vertical Live
    "vis_port_hd":      (1, 3, 224, 384),   # 16:9 / 21:9 HD OCR (note HxW=224x384)
    "vis_vod_4f":       (4, 3, 192, 320),   # VOD 4-frame batch
    "aud_live_256":     (1, 256, 80),       # 2.56s causal chunk
    "aud_vod_1536":     (1, 1536, 80),      # 15.36s VOD chunk
    "omni_live_192":    (1, 192, 384),      # Live (0,0) sequence
    "omni_vod_368":     (1, 368, 384),      # VOD (600,60) sequence
}
assert len(STATIC_SHAPE_BUCKETS_V500) == 13

# Exact 18-file explicit bootable ZIP allowlist (NO wildcards!) + per-entry raw caps
BOOTABLE_FILE_ALLOWLIST_V500: Tuple[str, ...] = (
    "bundle_v12a_omni_v5.mgvz",
    "v500_r0_fp32.skel.onnx",
    "v500_text_fp32.skel.onnx",
    "v500_aud_fp32.skel.onnx",
    "v500_vis_fp32.skel.onnx",
    "v500_omni_temp_fp32.skel.onnx",
    "v500_sys2_fp32.skel.onnx",
    "v500_r0.fp16_patch.bin",
    "v500_text.fp16_patch.bin",
    "v500_aud.fp16_patch.bin",
    "v500_vis.fp16_patch.bin",
    "v500_omni_temp.fp16_patch.bin",
    "v500_sys2.fp16_patch.bin",
    "v500_bind_map.bin",
    "charlm_v500.bin",
    "bili_zero_unk_wp_v500_12k.json",
    "meta_v500_triad.bin",
    "manifest_v500.json",
)
assert len(BOOTABLE_FILE_ALLOWLIST_V500) == 18

BOOTABLE_FILE_RAW_CAPS_V500: Dict[str, int] = {
    "bundle_v12a_omni_v5.mgvz":        79 * 1024 * 1024,
    "v500_r0_fp32.skel.onnx":          256 * 1024,
    "v500_text_fp32.skel.onnx":        1536 * 1024,
    "v500_aud_fp32.skel.onnx":         1536 * 1024,
    "v500_vis_fp32.skel.onnx":         1024 * 1024,
    "v500_omni_temp_fp32.skel.onnx":   1536 * 1024,
    "v500_sys2_fp32.skel.onnx":        1024 * 1024,
    "v500_r0.fp16_patch.bin":          32 * 1024,
    "v500_text.fp16_patch.bin":        64 * 1024,
    "v500_aud.fp16_patch.bin":         64 * 1024,
    "v500_vis.fp16_patch.bin":         64 * 1024,
    "v500_omni_temp.fp16_patch.bin":   64 * 1024,
    "v500_sys2.fp16_patch.bin":        64 * 1024,
    "v500_bind_map.bin":               256 * 1024,
    "charlm_v500.bin":                 1024 * 1024,
    "bili_zero_unk_wp_v500_12k.json":  512 * 1024,
    "meta_v500_triad.bin":             256 * 1024,
    "manifest_v500.json":              256 * 1024,
}
assert set(BOOTABLE_FILE_RAW_CAPS_V500.keys()) == set(BOOTABLE_FILE_ALLOWLIST_V500)

# ---------------------------------------------------------------------------
# 2. MGVZ12-A v2.1 Constants, Codec Policy & Castagnoli CRC32C
# ---------------------------------------------------------------------------

MGVZ12A_MAGIC = b"MGVZ12A\x02"
MGVZ12A_VERSION = 3
MGVZ12A_N_BLOCKS = 6
MGVZ12A_ALIGN_LOG2 = 8
MGVZ12A_ALIGN_BYTES = 1 << MGVZ12A_ALIGN_LOG2  # 256 B disk-only; 0 B in ZIP!
MGVZ12A_BLOCK_DIR_OFF = 64
MGVZ12A_BLOCK_NAMES: Tuple[str, ...] = (
    "b0_r0",
    "b1_text",
    "b2_aud",
    "b3_omni_tmp",
    "b4_vis",
    "b5_sys2",
)
MGVZ12A_PLANE_MODE_SPLIT_3PLANE = 0
MGVZ12A_PLANE_MODE_TILED_512K = 1
MGVZ12A_TILE_ELEMS_512K = 262_144

MVZP_MAGIC = b"MVZP\x01\x00\x00\x00"
BMAP_MAGIC = b"MVZB\x01\x00\x00\x00"
META_TRIAD_MAGIC = b"MVZM\x01\x00\x00\x00"
CANARY_MAGIC = b"MVZC\x01\x00\x00\x00"

CODEC_NAME_TO_ID: Dict[str, int] = {
    "fp16": 0,
    "fp16_bp2": 1,
    "w8": 2,
    "w8_sc_bp2": 3,
    "w8_cout": 4,
    "w8_cout_sc_bp2": 5,
    "w8_zz_bp2": 6,   # reserved/disabled for DEFLATE-9 (0% Huffman gain on int8)
    "u4": 7,          # BANNED
    "nf4": 8,         # BANNED
    "any4": 9,        # BANNED
    "u3": 10,         # BANNED
    "f32_exact": 11,
}
CODEC_ID_TO_NAME: Dict[int, str] = {v: k for k, v in CODEC_NAME_TO_ID.items()}
CANONICAL_CODEC_ID_MAP: Dict[int, int] = {
    0: 0, 1: 0,
    2: 2, 3: 2,
    4: 4, 5: 4,
    6: 2,
    11: 11,
}
BANNED_CODECS_V500: frozenset[str] = frozenset({"u4", "nf4", "any4", "u3", "int4", "u2"})
ALLOWED_CODECS_V500: frozenset[str] = frozenset(
    {"fp16", "fp16_bp2", "w8", "w8_sc_bp2", "w8_cout", "w8_cout_sc_bp2", "f32_exact"}
)
ALLOWED_GROUP_SIZES_V500: Tuple[int, ...] = (32, 64, 128)

XFORM_ID = 0
XFORM_T = 1
XFORM_LORA_ADD_ID = 2
XFORM_LORA_ADD_T = 3

TARGET_SESS_NAMES: Tuple[str, ...] = ("r0", "text", "aud", "vis", "omni_temp", "sys2")

# Little-endian wire Structs (zero implicit padding across C11 / Rust / Python!)
MGVZ_HEADER_STRUCT = struct.Struct("<8sHHIIIBBH16sI12sI")     # 64 B
MGVZ_BLOCK_DIR_STRUCT = struct.Struct("<IIIIII B7s32s")        # 64 B x 6 = 384 B
TOC_HEADER_STRUCT = struct.Struct("<IIII")                     # 16 B
MVZP_HEADER_STRUCT = struct.Struct("<8sIIII8s")                # 32 B
BMAP_HEADER_STRUCT = struct.Struct("<8sIIII8s")                # 32 B
BMAP_ENTRY_STRUCT = struct.Struct("<QQIIIfIIHHBBBB")           # 48 B
META_TRIAD_HEADER_STRUCT = struct.Struct("<8sIIII8s")          # 32 B
META_TRIAD_SEC_STRUCT = struct.Struct("<IIII")                 # 16 B x 3 = 48 B

BLIND_OUTER_CTX_STRUCT = struct.Struct("<BBBBB3s3HH32s")       # 48 B
BSB_SEGMENT_STRUCT = struct.Struct("<ddffffBBBBHHII")          # 48 B
DANMAKU_CLUSTER_STRUCT = struct.Struct("<ddffBBHII")           # 36 B
CANON_CFG_STRUCT = struct.Struct("<IHBBHHBBBB")                # 16 B
CANON_META9_STRUCT = struct.Struct("<I9f")                     # 40 B
REPLY_META_SCRUBBED_STRUCT = struct.Struct("<IIIIBBBB")        # 20 B
CRF3_CONFIG_STRUCT = struct.Struct("<8sI46f")                  # 196 B
DRIFT_CANARY_8K_STRUCT = struct.Struct(
    "<8sII32s32sBBBBHHHHI8d6IQ16I192H1024I512I1404sI"
)                                                              # 8192 B

assert MGVZ_HEADER_STRUCT.size == 64
assert MGVZ_BLOCK_DIR_STRUCT.size == 64
assert TOC_HEADER_STRUCT.size == 16
assert MVZP_HEADER_STRUCT.size == 32
assert BMAP_HEADER_STRUCT.size == 32
assert BMAP_ENTRY_STRUCT.size == 48
assert META_TRIAD_HEADER_STRUCT.size == 32
assert META_TRIAD_SEC_STRUCT.size == 16
assert BLIND_OUTER_CTX_STRUCT.size == 48
assert BSB_SEGMENT_STRUCT.size == 48
assert DANMAKU_CLUSTER_STRUCT.size == 36
assert CANON_CFG_STRUCT.size == 16
assert CANON_META9_STRUCT.size == 40
assert REPLY_META_SCRUBBED_STRUCT.size == 20
assert CRF3_CONFIG_STRUCT.size == 196
assert DRIFT_CANARY_8K_STRUCT.size == 8192


def _make_crc32c_table() -> Tuple[int, ...]:
    poly = 0x82F63B78  # reflected Castagnoli polynomial
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        tbl.append(c & 0xFFFFFFFF)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


try:
    import google_crc32c as _GOOGLE_CRC32C  # type: ignore[import-not-found]
except Exception:
    _GOOGLE_CRC32C = None

try:
    import crc32c as _HW_CRC32C  # type: ignore[import-not-found]
except Exception:
    _HW_CRC32C = None


def crc32c(data: Union[bytes, bytearray, memoryview], init: int = 0) -> int:
    """Compute IEEE Castagnoli CRC32C (RFC 3720: crc32c(b'123456789') == 0xE3069283)."""
    if _GOOGLE_CRC32C is not None:
        if init:
            return int(_GOOGLE_CRC32C.extend(init & 0xFFFFFFFF, data)) & 0xFFFFFFFF
        return int(_GOOGLE_CRC32C.value(data)) & 0xFFFFFFFF
    if _HW_CRC32C is not None:
        return int(_HW_CRC32C.crc32c(data, init & 0xFFFFFFFF)) & 0xFFFFFFFF
    c = (init ^ 0xFFFFFFFF) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    for b in mv:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


crc32c_bytes = crc32c


def _uleb128_encode(val: int) -> bytes:
    if val < 0:
        raise ValueError(f"ULEB128 value must be >= 0, got {val}")
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _uleb128_decode(buf: Union[bytes, memoryview], pos: int, limit: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    for _ in range(10):
        if pos >= limit:
            raise ValueError("Truncated ULEB128 in MGVZ12-A TOC")
        b = int(buf[pos])
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Overlong ULEB128 (>10 bytes) in MGVZ12-A TOC")


def align_up(value: int, align: int = MGVZ12A_ALIGN_BYTES) -> int:
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be positive power of 2, got {align}")
    return (value + align - 1) & ~(align - 1)


def validate_no_u4_codec(codec: str) -> str:
    low = str(codec).strip().lower()
    if low in BANNED_CODECS_V500:
        raise ValueError(f"Sub-8 codec '{codec}' is strictly BANNED in v5.0.0 Opt 2 (ZERO U4 policy)!")
    if low not in ALLOWED_CODECS_V500:
        raise ValueError(f"Unknown or disabled v5.0.0 codec '{codec}'. Allowed: {sorted(ALLOWED_CODECS_V500)}")
    return low


def infer_block_id(tensor_name: str) -> int:
    """Map canonical state_dict tensor key prefix to MGVZ12-A v2.1 block index 0..5.

    Routes any `.lora_` parameter (including `b1_text.blocks.*.lora_a/b`) to Block 3
    BEFORE the `b1_text.` check so Block 1 (`spine_sha256`) remains pure frozen `W_base`.
    """
    n = tensor_name.lower()
    if ".lora_" in n or n.startswith(("b3_omni_tmp.", "fusion.", "omni_lora.", "temporal.", "cot_", "cbm", "surv_")):
        return 3
    if n.startswith(("b0_r0.", "rung0.", "r0.", "engram.")):
        return 0
    if n.startswith(("b1_text.", "text.", "word_emb_", "zca_", "ai_head", "pr_head", "eba_")):
        return 1
    if n.startswith(("b2_aud.", "audio.", "prosody.", "pre_l6_aud.")):
        return 2
    if n.startswith(("b4_vis.", "vision.", "ssvvp.", "pre_l6_vis.")):
        return 4
    if n.startswith(("b5_sys2.", "sys2.")):
        return 5
    return 3  # safe default for fusion/meta auxiliary deployable params


# ---------------------------------------------------------------------------
# 3. Canonical Zero-Padding Wire Struct Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MgvzHeaderV5:
    version: int = MGVZ12A_VERSION
    flags: int = 0x0002  # bit 1 = canon_ver_5
    block_dir_off: int = MGVZ12A_BLOCK_DIR_OFF
    toc_len: int = 0
    toc_crc32c: int = 0
    n_blocks: int = MGVZ12A_N_BLOCKS
    align_log2: int = MGVZ12A_ALIGN_LOG2
    bundle_sha256_prefix: bytes = b"\x00" * 16
    canon_ver: int = CANON_VER_V500
    magic: bytes = MGVZ12A_MAGIC
    header_crc32c: int = 0

    def pack_bytes(self) -> bytes:
        if len(self.magic) != 8 or len(self.bundle_sha256_prefix) != 16:
            raise ValueError("Invalid magic/sha256_prefix length in MgvzHeaderV5")
        raw60 = MGVZ_HEADER_STRUCT.pack(
            self.magic, self.version, self.flags, self.block_dir_off,
            self.toc_len, self.toc_crc32c, self.n_blocks, self.align_log2, 0,
            self.bundle_sha256_prefix, self.canon_ver, b"\x00" * 12, 0,
        )[:60]
        hcrc = crc32c(raw60)
        return raw60 + struct.pack("<I", hcrc)

    @classmethod
    def from_bytes(cls, buf: bytes) -> "MgvzHeaderV5":
        if len(buf) < 64:
            raise ValueError(f"MgvzHeaderV5 requires >=64 B, got {len(buf)}")
        raw = bytes(buf[:64])
        unpacked = MGVZ_HEADER_STRUCT.unpack(raw)
        magic, ver, flags, bdir_off, tlen, tcrc, nblk, alog2, resv, sha16, cver, _r2, hcrc = unpacked
        if magic != MGVZ12A_MAGIC:
            raise ValueError(f"Invalid MGVZ12-A magic: {magic!r}")
        if ver != MGVZ12A_VERSION or nblk != MGVZ12A_N_BLOCKS or bdir_off != MGVZ12A_BLOCK_DIR_OFF:
            raise ValueError(f"Unsupported MGVZ12-A header params: v={ver}, n_blocks={nblk}, bdir_off={bdir_off}")
        if resv != 0 or alog2 not in (6, 8):
            raise ValueError(f"Invalid MGVZ12-A align_log2={alog2} or reserved={resv}")
        calc = crc32c(raw[:60])
        if calc != hcrc:
            raise ValueError(f"MgvzHeaderV5 CRC32C mismatch: got {hcrc:#x}, calc {calc:#x}")
        return cls(
            version=ver, flags=flags, block_dir_off=bdir_off, toc_len=tlen,
            toc_crc32c=tcrc, n_blocks=nblk, align_log2=alog2,
            bundle_sha256_prefix=sha16, canon_ver=cver, magic=magic, header_crc32c=hcrc,
        )


@dataclass
class MgvzBlockDirEntryV5:
    raw_zip_stream_len: int = 0
    disk_aligned_len: int = 0
    disk_crc32c: int = 0
    region0_bytes: int = 0
    hi_lo_pairs: int = 0
    plane_mode: int = MGVZ12A_PLANE_MODE_SPLIT_3PLANE
    pre_shuffle_sha256: bytes = b"\x00" * 32
    reserved_u32: int = 0

    def pack_bytes(self) -> bytes:
        if len(self.pre_shuffle_sha256) != 32:
            raise ValueError("pre_shuffle_sha256 must be 32 bytes")
        if self.plane_mode not in (MGVZ12A_PLANE_MODE_SPLIT_3PLANE, MGVZ12A_PLANE_MODE_TILED_512K):
            raise ValueError(f"Unsupported plane_mode={self.plane_mode}")
        return MGVZ_BLOCK_DIR_STRUCT.pack(
            self.raw_zip_stream_len, self.disk_aligned_len, self.disk_crc32c,
            self.region0_bytes, self.hi_lo_pairs, self.reserved_u32,
            self.plane_mode, b"\x00" * 7, self.pre_shuffle_sha256,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "MgvzBlockDirEntryV5":
        if len(buf) < 64:
            raise ValueError(f"MgvzBlockDirEntryV5 requires >=64 B, got {len(buf)}")
        rlen, dlen, dcrc, r0b, hlp, r32, pmode, _pad, sha32 = MGVZ_BLOCK_DIR_STRUCT.unpack(bytes(buf[:64]))
        if pmode not in (0, 1):
            raise ValueError(f"Invalid plane_mode={pmode}")
        return cls(
            raw_zip_stream_len=rlen, disk_aligned_len=dlen, disk_crc32c=dcrc,
            region0_bytes=r0b, hi_lo_pairs=hlp, plane_mode=pmode,
            pre_shuffle_sha256=sha32, reserved_u32=r32,
        )


@dataclass
class MvzpHeaderV5:
    src_skel_crc32c: int = 0
    dst_crc32c: int = 0
    dst_len: int = 0
    n_ops: int = 0

    def pack_bytes(self) -> bytes:
        if self.dst_len > 8 * 1024 * 1024:
            raise ValueError(f"MVZP dst_len {self.dst_len} exceeds 8 MiB safety cap")
        return MVZP_HEADER_STRUCT.pack(
            MVZP_MAGIC, self.src_skel_crc32c, self.dst_crc32c, self.dst_len, self.n_ops, b"\x00" * 8
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "MvzpHeaderV5":
        magic, scrc, dcrc, dlen, nops, _r = MVZP_HEADER_STRUCT.unpack(bytes(buf[:32]))
        if magic != MVZP_MAGIC:
            raise ValueError(f"Invalid MVZP magic: {magic!r}")
        if dlen > 8 * 1024 * 1024:
            raise ValueError(f"MVZP dst_len {dlen} exceeds 8 MiB safety cap")
        return cls(src_skel_crc32c=scrc, dst_crc32c=dcrc, dst_len=dlen, n_ops=nops)


@dataclass
class BindMapHeaderV5:
    n_entries: int = 0
    strtab_off: int = 0
    strtab_len: int = 0
    crc32c_val: int = 0

    def pack_bytes(self) -> bytes:
        if self.strtab_len > 65_535:
            raise ValueError(f"BindMap strtab_len {self.strtab_len} exceeds u16 cap 65535")
        return BMAP_HEADER_STRUCT.pack(
            BMAP_MAGIC, self.n_entries, self.strtab_off, self.strtab_len, self.crc32c_val, b"\x00" * 8
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "BindMapHeaderV5":
        magic, nent, soff, slen, crc, _r = BMAP_HEADER_STRUCT.unpack(bytes(buf[:32]))
        if magic != BMAP_MAGIC:
            raise ValueError(f"Invalid MVZB magic: {magic!r}")
        if slen > 65_535:
            raise ValueError(f"BindMap strtab_len {slen} exceeds u16 cap 65535")
        return cls(n_entries=nent, strtab_off=soff, strtab_len=slen, crc32c_val=crc)


@dataclass
class BindMapEntryV5:
    ext_off: int = 0
    ext_len: int = 0
    base_idx: int = 0
    lora_a_idx: int = 0
    lora_b_idx: int = 0
    scale_f32: float = 0.0
    row_start: int = 0
    row_count: int = 0
    name_off: int = 0
    name_len: int = 0
    blk: int = 0
    xform: int = XFORM_ID
    out_dtype: int = 0  # 0=fp32, 1=fp16
    target_sess: int = 0

    def pack_bytes(self) -> bytes:
        if self.ext_off % MGVZ12A_ALIGN_BYTES != 0:
            raise ValueError(f"BindMapEntryV5 ext_off {self.ext_off} is not 256 B aligned!")
        if not (0 <= self.blk < MGVZ12A_N_BLOCKS):
            raise ValueError(f"BindMapEntryV5 blk={self.blk} out of [0..5]")
        if self.xform not in (XFORM_ID, XFORM_T, XFORM_LORA_ADD_ID, XFORM_LORA_ADD_T):
            raise ValueError(f"Invalid xform={self.xform}")
        if self.xform in (XFORM_LORA_ADD_ID, XFORM_LORA_ADD_T):
            if self.lora_a_idx == self.base_idx or self.lora_b_idx == self.base_idx or self.lora_a_idx == self.lora_b_idx:
                raise ValueError("Self-aliasing LoRA indices forbidden in BindMapEntryV5")
            if not math.isfinite(self.scale_f32):
                raise ValueError(f"Non-finite LoRA scale_f32={self.scale_f32}")
        return BMAP_ENTRY_STRUCT.pack(
            self.ext_off, self.ext_len, self.base_idx, self.lora_a_idx, self.lora_b_idx,
            float(self.scale_f32), self.row_start, self.row_count,
            self.name_off, self.name_len, self.blk, self.xform, self.out_dtype, self.target_sess,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "BindMapEntryV5":
        vals = BMAP_ENTRY_STRUCT.unpack(bytes(buf[:48]))
        e = cls(*vals)
        if e.ext_off % MGVZ12A_ALIGN_BYTES != 0:
            raise ValueError(f"Unaligned ext_off={e.ext_off}")
        if not (0 <= e.blk < MGVZ12A_N_BLOCKS):
            raise ValueError(f"Invalid blk={e.blk}")
        return e


@dataclass
class TocHeaderV5:
    toc_ver: int = 1
    n_tensors: int = 0
    names_bytes_len: int = 0
    records_bytes_len: int = 0

    def pack_bytes(self) -> bytes:
        return TOC_HEADER_STRUCT.pack(
            self.toc_ver, self.n_tensors, self.names_bytes_len, self.records_bytes_len
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "TocHeaderV5":
        if len(buf) < 16:
            raise ValueError(f"TocHeaderV5 requires >=16 B, got {len(buf)}")
        ver, nt, nlen, rlen = TOC_HEADER_STRUCT.unpack(bytes(buf[:16]))
        if ver != 1:
            raise ValueError(f"Unsupported TocHeaderV5 version={ver}")
        return cls(toc_ver=ver, n_tensors=nt, names_bytes_len=nlen, records_bytes_len=rlen)


MgvzHeader = MgvzHeaderV5
MgvzBlockDirEntry = MgvzBlockDirEntryV5
TocHeader = TocHeaderV5
MvzpHeader = MvzpHeaderV5
BindMapHeader = BindMapHeaderV5
BindMapEntry = BindMapEntryV5


def _quantize_tensor_v500(
    arr_f32: np.ndarray,
    codec: str,
    gs: int = 64,
) -> Tuple[bytes, bytes, str]:
    """Encode tensor into `(r0_bytes, r1_le16_bytes, stored_codec)` with ZERO subnormals/U4."""
    c = validate_no_u4_codec(codec)
    if gs not in ALLOWED_GROUP_SIZES_V500:
        raise ValueError(f"Unsupported group size gs={gs}; allowed={ALLOWED_GROUP_SIZES_V500}")
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Cannot pack non-finite tensor into MGVZ12-A v2.1")

    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    n = int(arr.size)
    if c == "f32_exact":
        return arr.astype("<f4").tobytes(), b"", "f32_exact"
    if c in ("fp16", "fp16_bp2") or arr.ndim < 2:
        fp16 = arr.astype("<f2")
        # Canonicalize -0.0f16 (0x8000) -> +0.0f16 (0x0000)
        u16 = fp16.view(np.uint16).copy()
        u16[u16 == 0x8000] = 0
        if not np.all(np.isfinite(u16.view(np.float16))):
            raise ValueError("FP16 overflow while packing MGVZ12-A v2.1 tensor")
        return b"", u16.tobytes(), "fp16_bp2"
    if c in ("w8_cout", "w8_cout_sc_bp2"):
        c_out = int(arr.shape[0])
        rows = arr.reshape(c_out, -1)
        sc = np.maximum(np.max(np.abs(rows), axis=1, keepdims=True) / 127.0, FP16_MIN_NORMAL).astype("<f2")
        sc_f = np.maximum(sc.astype(np.float32), FP16_MIN_NORMAL)
        q = np.clip(np.round(rows / sc_f), -127, 127).astype(np.int8)
        return q.tobytes(), sc.tobytes(), "w8_cout_sc_bp2"
    # Group-wise w8 (gs in {32, 64, 128})
    pad = (-n) % gs
    flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
    g = flat.reshape(-1, gs)
    sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True) / 127.0, FP16_MIN_NORMAL).astype("<f2")
    sc_f = np.maximum(sc.astype(np.float32), FP16_MIN_NORMAL)
    q = np.clip(np.round(g / sc_f), -127, 127).astype(np.int8)
    return q.tobytes(), sc.tobytes(), "w8_sc_bp2"


def _expected_r0_r1_lens(shape: Tuple[int, ...], codec_id: int, gs: int) -> Tuple[int, int]:
    if len(shape) > MAX_ONNX_RANK_V500:
        raise ValueError(f"Tensor ndim={len(shape)} exceeds max_rank={MAX_ONNX_RANK_V500}")
    n = 1
    for d in shape:
        if d <= 0 or d > 1_048_576:
            raise ValueError(f"Invalid tensor dim={d} in shape={shape}")
        n *= int(d)
    if codec_id in (0, 1):
        return 0, n * 2
    if codec_id in (2, 3):
        n_g = (n + gs - 1) // gs
        return n_g * gs, n_g * 2
    if codec_id in (4, 5):
        c_out = int(shape[0])
        return n, c_out * 2
    if codec_id == 11:
        return n * 4, 0
    raise ValueError(f"Disallowed or unsupported MGVZ12-A v2.1 codec_id={codec_id}")


def _bp2_shuffle_plane(le16_bytes: bytes, plane_mode: int) -> bytes:
    if not le16_bytes:
        return b""
    a = np.frombuffer(le16_bytes, dtype=np.uint8).reshape(-1, 2)
    if plane_mode == MGVZ12A_PLANE_MODE_SPLIT_3PLANE:
        return a[:, 1].tobytes() + a[:, 0].tobytes()  # [HI_all || LO_all]
    if plane_mode == MGVZ12A_PLANE_MODE_TILED_512K:
        te = MGVZ12A_TILE_ELEMS_512K
        chunks: List[bytes] = []
        n = a.shape[0]
        for i in range(0, n, te):
            j = min(n, i + te)
            chunks.append(a[i:j, 1].tobytes())
            chunks.append(a[i:j, 0].tobytes())
        return b"".join(chunks)
    raise ValueError(f"Unsupported plane_mode={plane_mode}")


def _bp2_unshuffle_plane(plane_bytes: bytes, n_pairs: int, plane_mode: int) -> bytes:
    if n_pairs == 0:
        if len(plane_bytes) != 0:
            raise ValueError("Unexpected trailing plane bytes when n_pairs==0")
        return b""
    if len(plane_bytes) != n_pairs * 2:
        raise ValueError(f"Plane length mismatch: got {len(plane_bytes)}, expected {n_pairs * 2}")
    raw = np.frombuffer(plane_bytes, dtype=np.uint8)
    out = np.empty((n_pairs, 2), dtype=np.uint8)
    if plane_mode == MGVZ12A_PLANE_MODE_SPLIT_3PLANE:
        out[:, 1] = raw[:n_pairs]
        out[:, 0] = raw[n_pairs:]
        return out.tobytes()
    if plane_mode == MGVZ12A_PLANE_MODE_TILED_512K:
        te = MGVZ12A_TILE_ELEMS_512K
        pos = 0
        for i in range(0, n_pairs, te):
            m = min(te, n_pairs - i)
            out[i : i + m, 1] = raw[pos : pos + m]
            out[i : i + m, 0] = raw[pos + m : pos + 2 * m]
            pos += 2 * m
        return out.tobytes()
    raise ValueError(f"Unsupported plane_mode={plane_mode}")


def pack_mgvz12a_v21(
    tensors: Mapping[str, Union[torch.Tensor, np.ndarray]],
    out_path: Optional[Union[str, Path]] = None,
    *,
    codec_overrides: Optional[Mapping[str, str]] = None,
    block_overrides: Optional[Mapping[str, int]] = None,
    gs: int = 64,
    plane_mode: int = MGVZ12A_PLANE_MODE_SPLIT_3PLANE,
    align_log2: int = MGVZ12A_ALIGN_LOG2,
    canon_ver: int = CANON_VER_V500,
) -> Dict[str, Any]:
    """Pack tensors into canonical `MGVZ12-A v2.1` (`version=3, n_blocks=6, ZERO U4`).

    - Inside ZIP: ZERO `16 KiB` / `256 B` padding; 3-plane `[Plane_Q_b | Plane_HI_b | Plane_LO_b]`.
    - On disk `b{k}.bin`: 2 regions `R0 [w8_q+raw_other] | R1 [w8_sc || fp16]`, each tensor
      aligned deterministically to `align_up(cursor, 1<<align_log2)`.
    - `pre_shuffle_sha256` uses canonical codec IDs (`1->0, 3->2, 5->4`), so `Mode A == Mode B`.
    """
    if align_log2 not in (6, 8):
        raise ValueError(f"align_log2 must be 6 or 8, got {align_log2}")
    if gs not in ALLOWED_GROUP_SIZES_V500:
        raise ValueError(f"gs={gs} not in {ALLOWED_GROUP_SIZES_V500}")
    if plane_mode not in (MGVZ12A_PLANE_MODE_SPLIT_3PLANE, MGVZ12A_PLANE_MODE_TILED_512K):
        raise ValueError(f"Unsupported plane_mode={plane_mode}")
    align_b = 1 << align_log2
    c_ov = codec_overrides or {}
    b_ov = block_overrides or {}

    sorted_names = sorted(str(k) for k in tensors.keys())
    names_buf = bytearray()
    recs_buf = bytearray()
    prev_name = ""

    blk_r0_zip: List[List[bytes]] = [[] for _ in range(MGVZ12A_N_BLOCKS)]
    blk_r1_zip: List[List[bytes]] = [[] for _ in range(MGVZ12A_N_BLOCKS)]
    blk_r0_disk: List[bytearray] = [bytearray() for _ in range(MGVZ12A_N_BLOCKS)]
    blk_r1_disk: List[bytearray] = [bytearray() for _ in range(MGVZ12A_N_BLOCKS)]
    blk_sha_h = [hashlib.sha256() for _ in range(MGVZ12A_N_BLOCKS)]

    for nm in sorted_names:
        t = tensors[nm]
        arr = t.detach().cpu().float().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
        if arr.ndim > MAX_ONNX_RANK_V500:
            raise ValueError(f"Tensor '{nm}' ndim={arr.ndim} exceeds max_rank={MAX_ONNX_RANK_V500}")
        if any(int(d) <= 0 for d in arr.shape):
            raise ValueError(f"Tensor '{nm}' has invalid zero/neg shape={arr.shape}")
        blk = int(b_ov.get(nm, infer_block_id(nm)))
        if not (0 <= blk < MGVZ12A_N_BLOCKS):
            raise ValueError(f"Invalid block_id={blk} for '{nm}'")
        req_codec = c_ov.get(nm, "fp16" if (arr.ndim < 2 or arr.size < 4096) else "w8")
        r0_b, r1_b, stored_codec = _quantize_tensor_v500(arr, req_codec, gs=gs)
        cid = CODEC_NAME_TO_ID[stored_codec]
        canon_cid = CANONICAL_CODEC_ID_MAP[cid]

        # Strict FP16 subnormal scale assertion on stored r1 scales
        if cid in (3, 5) and r1_b:
            sc_u16 = np.frombuffer(r1_b, dtype="<u2")
            sc_exp = (sc_u16 >> 10) & 0x1F
            if np.any((sc_exp == 0) & (sc_u16 != 0)):
                raise ValueError(f"Subnormal FP16 scale detected in '{nm}'!")

        # Front-code UTF-8 sorted name
        lcp = 0
        max_lcp = min(len(prev_name), len(nm), 255)
        while lcp < max_lcp and prev_name[lcp] == nm[lcp]:
            lcp += 1
        suf_b = nm[lcp:].encode("utf-8")
        if len(suf_b) > 255:
            raise ValueError(f"Front-coded suffix > 255 B for '{nm}'")
        names_buf.extend((lcp, len(suf_b)))
        names_buf.extend(suf_b)
        prev_name = nm

        # TOC record (derived offsets & lengths!)
        custom_gs = 1 if gs != 64 else 0
        recs_buf.append((cid & 0x0F) | ((blk & 0x07) << 4) | (custom_gs << 7))
        recs_buf.append(arr.ndim & 0x07)
        for d in arr.shape:
            recs_buf.extend(_uleb128_encode(int(d)))
        if custom_gs:
            recs_buf.extend(struct.pack("<H", gs))

        # Canonical pre-shuffle block SHA-256 (Mode A == Mode B invariant!)
        nm_b = nm.encode("utf-8")
        sh = blk_sha_h[blk]
        sh.update(struct.pack("<H", len(nm_b)))
        sh.update(nm_b)
        sh.update(struct.pack("<BBH", canon_cid, arr.ndim, gs))
        for d in arr.shape:
            sh.update(struct.pack("<I", int(d)))
        sh.update(r0_b)
        sh.update(r1_b)

        # Tight ZIP planes
        if r0_b:
            blk_r0_zip[blk].append(r0_b)
        if r1_b:
            blk_r1_zip[blk].append(r1_b)

        # Deterministic aligned disk layout
        if r0_b:
            pad0 = (-len(blk_r0_disk[blk])) % align_b
            if pad0:
                blk_r0_disk[blk].extend(b"\x00" * pad0)
            blk_r0_disk[blk].extend(r0_b)
        if r1_b:
            pad1 = (-len(blk_r1_disk[blk])) % align_b
            if pad1:
                blk_r1_disk[blk].extend(b"\x00" * pad1)
            blk_r1_disk[blk].extend(r1_b)

    toc_hdr = TocHeaderV5(1, len(sorted_names), len(names_buf), len(recs_buf)).pack_bytes()
    toc_bytes = toc_hdr + bytes(names_buf) + bytes(recs_buf)

    block_dirs: List[bytes] = []
    block_streams: List[bytes] = []
    block_shas: List[bytes] = []
    for blk in range(MGVZ12A_N_BLOCKS):
        q_stream = b"".join(blk_r0_zip[blk])
        r1_raw = b"".join(blk_r1_zip[blk])
        hi_lo_pairs = len(r1_raw) // 2
        if len(r1_raw) % 2 != 0:
            raise AssertionError(f"Block {blk} R1 bytes not even!")
        r1_plane = _bp2_shuffle_plane(r1_raw, plane_mode)
        zip_stream = q_stream + r1_plane

        disk_r0 = bytes(blk_r0_disk[blk])
        disk_r1 = bytes(blk_r1_disk[blk])
        r0_disk_pad = (-len(disk_r0)) % align_b
        disk_blob = disk_r0 + (b"\x00" * r0_disk_pad) + disk_r1
        # Keep region0_bytes as unaligned raw Q stream len; r1 = align_up(region0_aligned)
        # Store disk_aligned_len of full disk_blob and disk_crc32c over it.
        p_sha = blk_sha_h[blk].digest()
        block_shas.append(p_sha)
        block_dirs.append(
            MgvzBlockDirEntryV5(
                raw_zip_stream_len=len(zip_stream),
                disk_aligned_len=len(disk_blob),
                disk_crc32c=crc32c(disk_blob),
                region0_bytes=len(q_stream),
                hi_lo_pairs=hi_lo_pairs,
                plane_mode=plane_mode,
                pre_shuffle_sha256=p_sha,
            ).pack_bytes()
        )
        block_streams.append(zip_stream)

    bundle_sha16 = hashlib.sha256(b"".join(block_shas)).digest()[:16]
    spine_sha256 = hashlib.sha256(block_shas[0] + block_shas[1]).hexdigest()
    block234_sha256 = hashlib.sha256(block_shas[2] + block_shas[3] + block_shas[4]).hexdigest()
    hdr_bytes = MgvzHeaderV5(
        toc_len=len(toc_bytes),
        toc_crc32c=crc32c(toc_bytes),
        align_log2=align_log2,
        bundle_sha256_prefix=bundle_sha16,
        canon_ver=canon_ver,
    ).pack_bytes()

    blob = hdr_bytes + b"".join(block_dirs) + toc_bytes + b"".join(block_streams)
    if out_path is not None:
        Path(out_path).write_bytes(blob)
    return {
        "blob": blob if out_path is None else None,
        "path": str(out_path) if out_path is not None else None,
        "raw_bytes": len(blob),
        "raw_mib": round(len(blob) / (1024.0 * 1024.0), 4),
        "toc_bytes": len(toc_bytes),
        "n_tensors": len(sorted_names),
        "spine_sha256": spine_sha256,
        "block234_sha256": block234_sha256,
        "block_pre_shuffle_sha256": [s.hex() for s in block_shas],
    }


def unpack_mgvz12a_v21(
    src: Union[str, Path, bytes, bytearray, memoryview],
    *,
    return_torch: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Strict bounds/CRC32C/ZERO-U4/ZERO-subnormal unpacker for `MGVZ12-A v2.1`."""
    raw = Path(src).read_bytes() if isinstance(src, (str, Path)) else bytes(src)
    hdr = MgvzHeaderV5.from_bytes(raw)
    align_b = 1 << hdr.align_log2
    dir_end = hdr.block_dir_off + hdr.n_blocks * MGVZ_BLOCK_DIR_STRUCT.size
    if dir_end > len(raw):
        raise ValueError("MGVZ12-A BlockDir truncated")
    bdirs = [
        MgvzBlockDirEntryV5.from_bytes(raw[hdr.block_dir_off + i * 64 : hdr.block_dir_off + (i + 1) * 64])
        for i in range(hdr.n_blocks)
    ]
    toc_end = dir_end + hdr.toc_len
    if toc_end > len(raw):
        raise ValueError("MGVZ12-A TOC truncated")
    toc_bytes = raw[dir_end:toc_end]
    if crc32c(toc_bytes) != hdr.toc_crc32c:
        raise ValueError("MGVZ12-A TOC CRC32C mismatch")

    toc_hdr = TocHeaderV5.from_bytes(toc_bytes[:16])
    names_end = 16 + toc_hdr.names_bytes_len
    recs_end = names_end + toc_hdr.records_bytes_len
    if recs_end > len(toc_bytes):
        raise ValueError("MGVZ12-A TOC sections overflow toc_len")

    # Decode strict monotonic UTF-8 front-coded names
    names: List[str] = []
    pos = 16
    prev = ""
    for _ in range(toc_hdr.n_tensors):
        if pos + 2 > names_end:
            raise ValueError("Truncated front-coded name entry")
        lcp, slen = toc_bytes[pos], toc_bytes[pos + 1]
        pos += 2
        if lcp > len(prev) or pos + slen > names_end:
            raise ValueError("Corrupt front-coded name length/lcp")
        suf = toc_bytes[pos : pos + slen].decode("utf-8")
        pos += slen
        nm = prev[:lcp] + suf
        if prev and nm <= prev:
            raise ValueError(f"Non-monotonic/duplicate tensor name in TOC: {nm!r} <= {prev!r}")
        names.append(nm)
        prev = nm
    if pos != names_end:
        raise ValueError("Trailing bytes in MGVZ12-A TOC names section")

    # Decode records
    metas: List[Tuple[str, int, int, Tuple[int, ...], int, int, int]] = []
    pos = names_end
    for nm in names:
        if pos + 2 > recs_end:
            raise ValueError("Truncated TOC record")
        cb, nl = toc_bytes[pos], toc_bytes[pos + 1]
        pos += 2
        cid = cb & 0x0F
        blk = (cb >> 4) & 0x07
        custom_gs = (cb >> 7) & 0x01
        ndim = nl & 0x07
        if blk >= hdr.n_blocks:
            raise ValueError(f"Invalid block_id={blk} for '{nm}'")
        if cid in (7, 8, 9, 10) or cid not in (0, 1, 2, 3, 4, 5, 11):
            raise ValueError(f"Banned/unsupported codec_id={cid} for '{nm}' (ZERO U4!)")
        if ndim > MAX_ONNX_RANK_V500:
            raise ValueError(f"ndim={ndim} exceeds max_rank=4 for '{nm}'")
        dims: List[int] = []
        for _ in range(ndim):
            d, pos = _uleb128_decode(toc_bytes, pos, recs_end)
            dims.append(d)
        gs = 64
        if custom_gs:
            if pos + 2 > recs_end:
                raise ValueError("Truncated opt_gs in TOC record")
            gs = struct.unpack_from("<H", toc_bytes, pos)[0]
            pos += 2
        if gs not in ALLOWED_GROUP_SIZES_V500:
            raise ValueError(f"Invalid gs={gs} in TOC record for '{nm}'")
        shape = tuple(dims)
        r0_len, r1_len = _expected_r0_r1_lens(shape, cid, gs)
        metas.append((nm, cid, blk, shape, gs, r0_len, r1_len))
    if pos != recs_end:
        raise ValueError("Trailing bytes in MGVZ12-A TOC records section")

    # Slice and unshuffle block streams, verify disk_crc32c & pre_shuffle_sha256
    spos = toc_end
    blk_q_bufs: List[bytes] = []
    blk_r1_bufs: List[bytes] = []
    blk_q_cur = [0] * hdr.n_blocks
    blk_r1_cur = [0] * hdr.n_blocks
    blk_r0_disk = [bytearray() for _ in range(hdr.n_blocks)]
    blk_r1_disk = [bytearray() for _ in range(hdr.n_blocks)]
    blk_sha_h = [hashlib.sha256() for _ in range(hdr.n_blocks)]

    for i, bd in enumerate(bdirs):
        end_s = spos + bd.raw_zip_stream_len
        if end_s > len(raw):
            raise ValueError(f"Block {i} ZIP stream truncated")
        if bd.region0_bytes + bd.hi_lo_pairs * 2 != bd.raw_zip_stream_len:
            raise ValueError(f"Block {i} stream length accounting mismatch")
        blk_q_bufs.append(raw[spos : spos + bd.region0_bytes])
        plane_b = raw[spos + bd.region0_bytes : end_s]
        blk_r1_bufs.append(_bp2_unshuffle_plane(plane_b, bd.hi_lo_pairs, bd.plane_mode))
        spos = end_s
    if spos != len(raw):
        raise ValueError(f"Trailing bytes past last block stream: {len(raw) - spos} B")

    out_sd: Dict[str, Any] = {}
    for (nm, cid, blk, shape, gs, r0_len, r1_len) in metas:
        q0 = blk_q_cur[blk]
        r0_b = blk_q_bufs[blk][q0 : q0 + r0_len]
        blk_q_cur[blk] = q0 + r0_len
        p1 = blk_r1_cur[blk]
        r1_b = blk_r1_bufs[blk][p1 : p1 + r1_len]
        blk_r1_cur[blk] = p1 + r1_len
        if len(r0_b) != r0_len or len(r1_b) != r1_len:
            raise ValueError(f"Tensor payload truncated for '{nm}' in block {blk}")

        if r0_b:
            pad0 = (-len(blk_r0_disk[blk])) % align_b
            if pad0:
                blk_r0_disk[blk].extend(b"\x00" * pad0)
            blk_r0_disk[blk].extend(r0_b)
        if r1_b:
            pad1 = (-len(blk_r1_disk[blk])) % align_b
            if pad1:
                blk_r1_disk[blk].extend(b"\x00" * pad1)
            blk_r1_disk[blk].extend(r1_b)

        nm_b = nm.encode("utf-8")
        sh = blk_sha_h[blk]
        sh.update(struct.pack("<H", len(nm_b)))
        sh.update(nm_b)
        sh.update(struct.pack("<BBH", CANONICAL_CODEC_ID_MAP[cid], len(shape), gs))
        for d in shape:
            sh.update(struct.pack("<I", int(d)))
        sh.update(r0_b)
        sh.update(r1_b)

        n = 1
        for d in shape:
            n *= d
        if cid in (0, 1):
            arr = np.frombuffer(r1_b, dtype="<f2").astype(np.float32).reshape(shape)
        elif cid in (2, 3):
            sc_u16 = np.frombuffer(r1_b, dtype="<u2")
            if np.any((((sc_u16 >> 10) & 0x1F) == 0) & (sc_u16 != 0)):
                raise ValueError(f"Subnormal FP16 scale rejected in '{nm}'")
            n_g = (n + gs - 1) // gs
            sc = np.frombuffer(r1_b, dtype="<f2").astype(np.float32).reshape(n_g, 1)
            q = np.frombuffer(r0_b, dtype=np.int8).astype(np.float32).reshape(n_g, gs)
            arr = (q * sc).reshape(-1)[:n].reshape(shape)
        elif cid in (4, 5):
            sc_u16 = np.frombuffer(r1_b, dtype="<u2")
            if np.any((((sc_u16 >> 10) & 0x1F) == 0) & (sc_u16 != 0)):
                raise ValueError(f"Subnormal FP16 scale rejected in '{nm}'")
            c_out = shape[0]
            sc = np.frombuffer(r1_b, dtype="<f2").astype(np.float32).reshape(c_out, 1)
            q = np.frombuffer(r0_b, dtype=np.int8).astype(np.float32).reshape(c_out, -1)
            arr = (q * sc).reshape(shape)
        elif cid == 11:
            arr = np.frombuffer(r0_b, dtype="<f4").reshape(shape)
        else:
            raise ValueError(f"Unhandled codec_id={cid}")

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite unpacked tensor '{nm}'")
        out_sd[nm] = torch.from_numpy(arr.copy()) if return_torch else arr.copy()

    # Final exact per-block integrity & SHA-256 verification
    shas: List[bytes] = []
    for blk, bd in enumerate(bdirs):
        if blk_q_cur[blk] != len(blk_q_bufs[blk]) or blk_r1_cur[blk] != len(blk_r1_bufs[blk]):
            raise ValueError(f"Unread trailing bytes in block {blk}")
        dr0 = bytes(blk_r0_disk[blk])
        dr1 = bytes(blk_r1_disk[blk])
        disk_blob = dr0 + (b"\x00" * ((-len(dr0)) % align_b)) + dr1
        if len(disk_blob) != bd.disk_aligned_len:
            raise ValueError(f"Block {blk} disk_aligned_len mismatch")
        if crc32c(disk_blob) != bd.disk_crc32c:
            raise ValueError(f"Block {blk} disk CRC32C mismatch")
        dig = blk_sha_h[blk].digest()
        if dig != bd.pre_shuffle_sha256:
            raise ValueError(f"Block {blk} pre_shuffle_sha256 mismatch")
        shas.append(dig)
    if hashlib.sha256(b"".join(shas)).digest()[:16] != hdr.bundle_sha256_prefix:
        raise ValueError("MGVZ12-A bundle_sha256_prefix mismatch")

    meta = {
        "version": hdr.version,
        "n_blocks": hdr.n_blocks,
        "align_log2": hdr.align_log2,
        "canon_ver": hdr.canon_ver,
        "n_tensors": len(out_sd),
        "spine_sha256": hashlib.sha256(shas[0] + shas[1]).hexdigest(),
        "block234_sha256": hashlib.sha256(shas[2] + shas[3] + shas[4]).hexdigest(),
    }
    return meta, out_sd


@dataclass
class BlindOuterContextV5:
    """48-byte zero-PII outer framing context (`title/intro/disclosure` sanitized flags)."""
    has_no_ad_disclosure: int = 0
    has_debunk_frame: int = 0
    has_parody_frame: int = 0
    has_review_q4_frame: int = 0
    has_commerce_meta: int = 0
    lang_code_hint: int = 0
    duration_sec: int = 0
    cid_page_idx: int = 0
    n_segments_hint: int = 0
    context_sha256: bytes = b"\x00" * 32

    @property
    def disclosure_flags(self) -> int:
        """Pack zero-PII disclosure bits (`& 0xC0 == 0` invariant enforced)."""
        return (
            (int(bool(self.has_no_ad_disclosure)) << 0)
            | (int(bool(self.has_debunk_frame)) << 1)
            | (int(bool(self.has_parody_frame)) << 2)
            | (int(bool(self.has_review_q4_frame)) << 3)
            | (int(bool(self.has_commerce_meta)) << 4)
            | (int(bool(self.lang_code_hint)) << 5)
        ) & 0x3F

    def to_flags_vec5(self) -> np.ndarray:
        return np.array([
            self.has_no_ad_disclosure,
            self.has_debunk_frame,
            self.has_parody_frame,
            self.has_review_q4_frame,
            self.has_commerce_meta,
        ], dtype=np.int32)

    def pack_bytes(self) -> bytes:
        if len(self.context_sha256) != 32:
            raise ValueError("context_sha256 must be 32 B")
        return BLIND_OUTER_CTX_STRUCT.pack(
            self.has_no_ad_disclosure & 0xFF, self.has_debunk_frame & 0xFF,
            self.has_parody_frame & 0xFF, self.has_review_q4_frame & 0xFF,
            self.has_commerce_meta & 0xFF, b"\x00\x00\x00",
            self.lang_code_hint & 0xFFFF, self.duration_sec & 0xFFFF,
            self.cid_page_idx & 0xFFFF, self.n_segments_hint & 0xFFFF,
            self.context_sha256,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "BlindOuterContextV5":
        b0, b1, b2, b3, b4, _pad, h0, h1, h2, nseg, sha32 = BLIND_OUTER_CTX_STRUCT.unpack(bytes(buf[:48]))
        return cls(b0, b1, b2, b3, b4, h0, h1, h2, nseg, sha32)


@dataclass
class BsbSegmentV5:
    """48-byte BSB segment record (`cat=0 sponsor, 1 sponsor_ignore, 2 selfpromo, 3 interaction`)."""
    start_s: float = 0.0
    end_s: float = 0.0
    s_jit: float = 0.5
    e_jit: float = 0.5
    s_mad: float = 0.0
    e_mad: float = 0.0
    cat: int = 0
    action: int = 0       # 0=skip, 1=mute, 2=full
    n_agree: int = 1
    flags: int = 0        # b0=locked, b1=cold_open, b2=wildcard_cid
    votes: int = 0
    inc_votes: int = 0
    views: int = 0
    seg_hash32: int = 0

    def pack_bytes(self) -> bytes:
        return BSB_SEGMENT_STRUCT.pack(
            float(self.start_s), float(self.end_s), float(self.s_jit), float(self.e_jit),
            float(self.s_mad), float(self.e_mad), self.cat & 0xFF, self.action & 0xFF,
            self.n_agree & 0xFF, self.flags & 0xFF, self.votes & 0xFFFF,
            self.inc_votes & 0xFFFF, self.views & 0xFFFFFFFF, self.seg_hash32 & 0xFFFFFFFF,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "BsbSegmentV5":
        return cls(*BSB_SEGMENT_STRUCT.unpack(bytes(buf[:48])))


@dataclass
class DanmakuClusterV5:
    """36-byte multi-cluster (`K<=4`) danmaku sponsor record (zero `midHash` persisted!)."""
    start_s: float = 0.0
    end_s: float = 0.0
    s_jit: float = 4.0
    e_jit: float = 2.0
    end_method: int = 0   # 0=exact, 1=arrow_5s
    flags: int = 0        # b0=strong_consensus, b1=ctime_burst_flagged, b2=rival_conflict
    n_unique_senders: int = 0
    alert_hits: int = 0
    sc_u_bits: int = 0    # IEEE-754 float32 bits of unique-sender score

    def pack_bytes(self) -> bytes:
        return DANMAKU_CLUSTER_STRUCT.pack(
            float(self.start_s), float(self.end_s), float(self.s_jit), float(self.e_jit),
            self.end_method & 0xFF, self.flags & 0xFF, self.n_unique_senders & 0xFFFF,
            self.alert_hits & 0xFFFFFFFF, self.sc_u_bits & 0xFFFFFFFF,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "DanmakuClusterV5":
        return cls(*DANMAKU_CLUSTER_STRUCT.unpack(bytes(buf[:36])))


@dataclass
class CanonCfgV5:
    canon_ver: int = CANON_VER_V500
    max_chars: int = 2048
    nfkc_cap: int = 4
    flags: int = 0x0F  # b0=prestrip_zwc, b1=ff20_pre_scrub, b2=per_tok_script, b3=quote_contraction
    max_bytes_utf8: int = 65_535
    max_byte_run: int = 16
    emote_ver: int = 5
    resv0: int = 0
    resv1: int = 0
    resv2: int = 0

    def pack_bytes(self) -> bytes:
        return CANON_CFG_STRUCT.pack(
            self.canon_ver, self.max_chars, self.nfkc_cap, self.flags,
            self.max_bytes_utf8, self.max_byte_run, self.emote_ver,
            self.resv0, self.resv1, self.resv2,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "CanonCfgV5":
        return cls(*CANON_CFG_STRUCT.unpack(bytes(buf[:16])))


@dataclass
class CanonMeta9:
    """40-byte canonicalization spoof beacon vector (`canon_ver` + 9 f32s)."""
    canon_ver: int = CANON_VER_V500
    has_reply_hdr: float = 0.0
    mention_cnt: float = 0.0
    homoglyph_ratio: float = 0.0
    invisible_log: float = 0.0
    astral_math_ratio: float = 0.0
    bidi_flag: float = 0.0
    fullwidth_ratio: float = 0.0
    astral_emoji_log: float = 0.0
    spoof_any: float = 0.0

    def pack_bytes(self) -> bytes:
        return CANON_META9_STRUCT.pack(
            self.canon_ver,
            float(self.has_reply_hdr), float(self.mention_cnt), float(self.homoglyph_ratio),
            float(self.invisible_log), float(self.astral_math_ratio), float(self.bidi_flag),
            float(self.fullwidth_ratio), float(self.astral_emoji_log), float(self.spoof_any),
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "CanonMeta9":
        return cls(*CANON_META9_STRUCT.unpack(bytes(buf[:40])))


@dataclass
class ReplyMetaScrubbedV5:
    """20-byte zero-PII scrubbed comment metadata (no `mid/uname/bvid/oid/rpid_str`)."""
    local_idx: int = 0
    parent_idx: int = 0
    root_idx: int = 0
    flags: int = 0
    is_upper_top: int = 0
    jump_link_class: int = 0  # 0=none, 1=bili_search_word(0.0!), 2=commercial_cps
    quote_ratio_q8: int = 0
    pad: int = 0

    def pack_bytes(self) -> bytes:
        return REPLY_META_SCRUBBED_STRUCT.pack(
            self.local_idx & 0xFFFFFFFF, self.parent_idx & 0xFFFFFFFF,
            self.root_idx & 0xFFFFFFFF, self.flags & 0xFFFFFFFF,
            self.is_upper_top & 0xFF, self.jump_link_class & 0xFF,
            self.quote_ratio_q8 & 0xFF, self.pad & 0xFF,
        )

    @classmethod
    def from_bytes(cls, buf: bytes) -> "ReplyMetaScrubbedV5":
        return cls(*REPLY_META_SCRUBBED_STRUCT.unpack(bytes(buf[:20])))


_Q3_URL_STRIP_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+|b23\.tv/\S+", re.IGNORECASE)
_Q3_BV_STRIP_RE = re.compile(r"\b(?:BV[0-9A-Za-z]{10}|av\d{1,12})\b", re.IGNORECASE)
_Q3_REPLY_HDR_RE = re.compile(r"^\s*(?:回复|覆)\s*[@＠][^:：,，。!！?？;\n]{1,48}\s*[:：]\s*")
_Q3_MENTION_RE = re.compile(r"[@＠][^\s@＠:：,，。!！?？;；\)\]]{1,48}")
_Q3_WS_COLLAPSE_RE = re.compile(r"\s+")


def _strip_q3_invisibles_v500(text: str) -> str:
    """Layer-0 zero-import invisible/BiDi/soft-hyphen/stacked-combining strip."""
    out: List[str] = []
    comb_run = 0
    last_base_is_latin = False
    for ch in text:
        cp = ord(ch)
        if cp == 0x00AD:
            continue
        if (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069):
            continue
        if (
            cp in (0x034F, 0x061C, 0x115F, 0x1160, 0x180E, 0x2800, 0x3164, 0xFEFF, 0xFFA0)
            or (0x200B <= cp <= 0x200F)
            or (0x2028 <= cp <= 0x2029)
            or (0x2060 <= cp <= 0x206F)
            or (0xFE00 <= cp <= 0xFE0F)
            or (0xE0000 <= cp <= 0xE007F)
            or (0xE0100 <= cp <= 0xE01EF)
            or (0x2FF0 <= cp <= 0x2FFF)
            or unicodedata.category(ch) == "Cf"
        ):
            continue
        if unicodedata.combining(ch) != 0:
            comb_run += 1
            if last_base_is_latin and comb_run == 1:
                out.append(ch)
            continue
        comb_run = 0
        out.append(ch)
        last_base_is_latin = ch.isascii() and ch.isalpha()
    return "".join(out)


def canonical_q3_template_key_v500(text: str) -> str:
    """Unified Q3 template deduplication key (`L25–L27` SSOT across train & eval).

    Layer-0 self-contained (zero `meguviz_cac.*` imports):
    NFKC -> strip URL/BV -> canonicalize (invisibles/reply-header/mention scrub) ->
    collapse ws/lower -> `blake2b(t[:96].encode("utf-8"), digest_size=12).hexdigest()`.
    """
    raw = str(text or "")
    raw_b = raw.encode("utf-8", errors="ignore")
    if len(raw_b) > 65536:
        raw = raw_b[:65536].decode("utf-8", errors="ignore")
    t = unicodedata.normalize("NFKC", raw)
    t = _Q3_URL_STRIP_RE.sub("", t)
    t = _Q3_BV_STRIP_RE.sub("", t)
    t = _strip_q3_invisibles_v500(t)
    if len(t) > 2048:
        t = t[:2048]
    t = _Q3_REPLY_HDR_RE.sub("<REPLY_HDR> ", t, count=1)
    t = _Q3_MENTION_RE.sub("@U", t)
    t = _Q3_WS_COLLAPSE_RE.sub(" ", t).strip().lower()
    return hashlib.blake2b(t[:96].encode("utf-8"), digest_size=12).hexdigest()


_CRF3_DEFAULT_PARAMS_12: Tuple[float, ...] = (
    5.5, 4.5, 0.0, 0.50, 1.739, 2.0976, 1.0, 5.0, 4.0, 0.45, 7.5, 0.33,
)


@dataclass
class Crf3ConfigV5:
    """196-byte 3-State/2-State Semi-Markov Viterbi + `AUDIO_MUTE_GLIDE` config."""
    magic: bytes = b"MVZCRF3\x01"
    version: int = 1
    params: Tuple[float, ...] = field(default_factory=lambda: _CRF3_DEFAULT_PARAMS_12 + (0.0,) * 34)
    # Named Live / VOD multi-head Viterbi calibration fields (backwards-compatible defaults;
    # serialized into reserved wire slots 12..21 with sentinel params[22] = 1.0).
    thr: float = 0.0
    alpha_core: float = 0.0
    c_01: float = 2.0
    c_12: float = 2.5
    c_02: float = 4.0
    c_20: float = 4.0
    gap_merge_s: int = 4
    min_dur_s: int = 5
    beta_sys2: float = 0.0
    beta_def: float = 0.0

    def pack_bytes(self) -> bytes:
        if len(self.params) != 46:
            raise ValueError(f"Crf3ConfigV5 expects 46 floats, got {len(self.params)}")
        p = [float(x) for x in self.params]
        p[12] = float(self.thr)
        p[13] = float(self.alpha_core)
        p[14] = float(self.c_01)
        p[15] = float(self.c_12)
        p[16] = float(self.c_02)
        p[17] = float(self.c_20)
        p[18] = float(int(self.gap_merge_s))
        p[19] = float(int(self.min_dur_s))
        p[20] = float(self.beta_sys2)
        p[21] = float(self.beta_def)
        p[22] = 1.0
        return CRF3_CONFIG_STRUCT.pack(self.magic, self.version, *p)

    @classmethod
    def from_bytes(cls, buf: bytes) -> "Crf3ConfigV5":
        unpacked = CRF3_CONFIG_STRUCT.unpack(bytes(buf[:196]))
        raw_p = tuple(float(x) for x in unpacked[2:])
        if raw_p[22] >= 0.5:
            return cls(
                magic=unpacked[0],
                version=unpacked[1],
                params=raw_p,
                thr=float(raw_p[12]),
                alpha_core=float(raw_p[13]),
                c_01=float(raw_p[14]),
                c_12=float(raw_p[15]),
                c_02=float(raw_p[16]),
                c_20=float(raw_p[17]),
                gap_merge_s=int(round(raw_p[18])),
                min_dur_s=int(round(raw_p[19])),
                beta_sys2=float(raw_p[20]),
                beta_def=float(raw_p[21]),
            )
        return cls(magic=unpacked[0], version=unpacked[1], params=raw_p)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": int(self.version),
            "thr": float(self.thr),
            "alpha_core": float(self.alpha_core),
            "c_01": float(self.c_01),
            "c_12": float(self.c_12),
            "c_02": float(self.c_02),
            "c_20": float(self.c_20),
            "gap_merge_s": int(self.gap_merge_s),
            "min_dur_s": int(self.min_dur_s),
            "beta_sys2": float(self.beta_sys2),
            "beta_def": float(self.beta_def),
            "params": [float(x) for x in self.params],
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "Crf3ConfigV5":
        if not isinstance(data, Mapping):
            return cls()
        raw_params = data.get("params")
        if isinstance(raw_params, (list, tuple)) and len(raw_params) == 46:
            params_t = tuple(float(x) for x in raw_params)
        else:
            params_t = _CRF3_DEFAULT_PARAMS_12 + (0.0,) * 34
        return cls(
            version=int(data.get("version", 1)),
            params=params_t,
            thr=float(data.get("thr", 0.0)),
            alpha_core=float(data.get("alpha_core", 0.0)),
            c_01=float(data.get("c_01", 2.0)),
            c_12=float(data.get("c_12", 2.5)),
            c_02=float(data.get("c_02", 4.0)),
            c_20=float(data.get("c_20", 4.0)),
            gap_merge_s=int(round(float(data.get("gap_merge_s", 4)))),
            min_dur_s=int(round(float(data.get("min_dur_s", 5)))),
            beta_sys2=float(data.get("beta_sys2", 0.0)),
            beta_def=float(data.get("beta_def", 0.0)),
        )


@dataclass
class IvapLutF32:
    """Exact 3,072-byte Host FP32 Inductive Venn-Abers LUT (K=256 knots x (x, p0, p1))."""
    knots_x: np.ndarray = field(default_factory=lambda: np.linspace(-8.0, 8.0, 256, dtype=np.float32))
    p0: np.ndarray = field(default_factory=lambda: np.zeros((256,), dtype=np.float32))
    p1: np.ndarray = field(default_factory=lambda: np.ones((256,), dtype=np.float32))

    def pack_bytes(self) -> bytes:
        x = np.ascontiguousarray(self.knots_x, dtype=np.float32).reshape(256)
        a = np.ascontiguousarray(self.p0, dtype=np.float32).reshape(256)
        b = np.ascontiguousarray(self.p1, dtype=np.float32).reshape(256)
        out = x.tobytes() + a.tobytes() + b.tobytes()
        assert len(out) == 3072
        return out

    @classmethod
    def from_bytes(cls, buf: bytes) -> "IvapLutF32":
        if len(buf) != 3072:
            raise ValueError(f"IvapLutF32 requires exactly 3072 B, got {len(buf)}")
        arr = np.frombuffer(buf, dtype=np.float32)
        return cls(knots_x=arr[0:256].copy(), p0=arr[256:512].copy(), p1=arr[512:768].copy())


@dataclass
class DriftCanaryState8K:
    """Exact 8,192-byte zero-PII local label-shift-invariant drift canary state."""
    raw_bytes: Optional[bytes] = None
    mgvz_sha256: bytes = b"\x00" * 32
    h0_sha256: bytes = b"\x00" * 32
    fsm_state: int = 0   # 0=NORMAL, 1=DEGRADED_PROMPT, 2=PROBATION
    version: int = 5
    epoch_id: int = 0

    def pack_bytes(self) -> bytes:
        if self.raw_bytes is not None:
            if len(self.raw_bytes) != 8192:
                raise ValueError("DriftCanaryState8K must be exactly 8192 B")
            return self.raw_bytes
        if len(self.mgvz_sha256) != 32 or len(self.h0_sha256) != 32:
            raise ValueError("SHA-256 fields must be 32 B")
        body = DRIFT_CANARY_8K_STRUCT.pack(
            CANARY_MAGIC, self.version, self.epoch_id,
            self.mgvz_sha256, self.h0_sha256,
            self.fsm_state & 0xFF, 0, 0, 0,
            0, 0, 0, 0, 0,
            *((1.0, 1.0) + (0.0,) * 6),
            *((0,) * 6),
            0,
            *((0,) * 16),
            *((0,) * 192),
            *((0,) * 1024),
            *((0,) * 512),
            b"\x00" * 1404,
            0,
        )
        crc = crc32c(body[:-4])
        return body[:-4] + struct.pack("<I", crc)

    @classmethod
    def from_bytes(cls, buf: bytes) -> "DriftCanaryState8K":
        if len(buf) != 8192:
            raise ValueError(f"DriftCanaryState8K requires exactly 8192 B, got {len(buf)}")
        unpacked = DRIFT_CANARY_8K_STRUCT.unpack(buf)
        if unpacked[0] != CANARY_MAGIC:
            raise ValueError(f"Invalid DriftCanary magic: {unpacked[0]!r}")
        if crc32c(buf[:-4]) != unpacked[-1]:
            raise ValueError("DriftCanaryState8K CRC32C mismatch")
        return cls(
            raw_bytes=bytes(buf),
            version=unpacked[1],
            epoch_id=unpacked[2],
            mgvz_sha256=unpacked[3],
            h0_sha256=unpacked[4],
            fsm_state=unpacked[5],
        )


@dataclass
class CalibBundleV5:
    """Unified calibration artifact (single `z_bin(T)` scale + IVAP + Viterbi)."""
    t_text: float = 1.0
    b_text: float = 0.0
    t_modes: Dict[str, float] = field(default_factory=lambda: {"av_v0": 1.0, "av_v1": 1.0, "a_only": 1.0, "live": 1.0})
    b_modes: Dict[str, float] = field(default_factory=lambda: {"av_v0": 0.0, "av_v1": 0.0, "a_only": 0.0, "live": 0.0})
    theta_auto: float = 1.739
    theta_cons: float = 2.10
    theta_live: float = 2.0976
    cp_bonferroni_m: int = 1
    cp_k_max: int = -1
    ivap: IvapLutF32 = field(default_factory=IvapLutF32)
    lut_knots_z: List[float] = field(default_factory=list)
    lut_vals_p: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t_text": float(self.t_text),
            "b_text": float(self.b_text),
            "t_modes": dict(self.t_modes),
            "b_modes": dict(self.b_modes),
            "theta_auto": float(self.theta_auto),
            "theta_cons": float(self.theta_cons),
            "theta_live": float(self.theta_live),
            "cp_bonferroni_m": int(self.cp_bonferroni_m),
            "cp_k_max": int(self.cp_k_max),
            "lut_knots_z": list(self.lut_knots_z),
            "lut_vals_p": list(self.lut_vals_p),
            "ivap_hex_len": len(self.ivap.pack_bytes()),
        }


# ---------------------------------------------------------------------------
# 4. Canonical `V500OmniConfig` (`opt2_full()` & `smoke_d64()`)
# ---------------------------------------------------------------------------

@dataclass
class V500OmniConfig:
    arch_name: str = V500_ARCH_NAME
    version_tag: str = V500_VERSION_TAG
    dim: int = 384
    vocab_size: int = VOCAB_SIZE_V500
    cjk_vocab_end: int = CJK_VOCAB_END_V500
    emb_dim: int = 128
    max_len: int = 512
    max_pos: int = 1024
    rope_theta: float = ROPE_THETA_V500
    rope_theta_local: float = ROPE_THETA_LOCAL_V500
    # Block 0: R0StarRepASP-ANE + Prime Engram (4H x 16,382 x 32 W8)
    r0_hid: int = 160
    r0_emb_dim: int = 16
    r0_eg_dim: int = 8
    r0_b2: int = 32_768
    r0_b3: int = 24_576
    tok_side_dim: int = 20
    engram_heads: int = ENGRAM_HEADS_V500
    engram_buckets: int = ENGRAM_BUCKETS_V500
    engram_prime_mod: int = ENGRAM_PRIME_MOD_V500
    engram_dim: int = ENGRAM_DIM_V500
    # Block 1: PreLn mmBERT-small 12L (6:6 full global MHA, all-12 skip, SpanMIL + HoloBlock)
    text_n_layers: int = 12
    text_n_heads: int = 6
    text_n_kv_heads: int = 6
    text_ffn_dim: int = 1152
    text_tier1_layers: int = 6
    text_skip_layers: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    text_swa_window_radius: Tuple[int, ...] = (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
    text_vres_anchors: Tuple[Optional[int], ...] = (None, 0, 0, 0, 0, 0, None, 6, 6, 6, 6, 6)
    g1_init_bias: float = 2.2
    geglu_clamp_abs: float = 3.9
    ai_span_sub_dim: int = 128
    ai_span_r: int = 64
    ai_blk_dim: int = 48
    pr_span_sub_dim: int = 96
    pr_span_r: int = 48
    # Block 2: ZipS16 Dual Audio (W=16, P=2, <320 KiB causal ring, 5,377 Soft-CTC)
    n_mels: int = 80
    audio_dim: int = 384
    audio_n_layers: int = 8
    audio_n_heads: int = 6
    audio_n_kv_heads: int = 2
    audio_ffn_dim: int = 1536
    audio_conv_k: int = 15
    audio_chunk_w: int = 16
    audio_past_chunks: int = 2
    ctc_logits: int = CTC_STUDENT_LOGITS
    # Block 3: OmniFusion 2L-384 (6:6 MHA, ffn=768, Dual Canon-k4, M=4 CoT, 14-d CBM)
    fusion_n_layers: int = 2
    fusion_n_heads: int = 6
    fusion_n_kv_heads: int = 6
    fusion_ffn_dim: int = 768
    fusion_canon_k: int = 4
    fusion_vres_anchors: Tuple[Optional[int], ...] = (None, 0)
    cot_slots_m: int = 4
    cbm_dim: int = 14
    lora_rank: int = 16
    lora_alpha: float = 32.0
    # Block 4: FastViTHD V6 DeepS3-S2D (4.988M, all %32/%64, DW 5x5 FP16, s4 5:1 GQA)
    vis_channels: Tuple[int, int, int, int] = (32, 64, 192, 320)
    vis_blocks: Tuple[int, int, int, int] = (2, 3, 6, 2)
    vis_s4_heads: int = 5
    vis_s4_kv_heads: int = 1
    vis_s4_ffn_dim: int = 640
    vis_dw_k: int = 5
    ssvvp_k: int = 8
    ssvvp_h: int = 3
    ssvvp_tau: float = 0.20
    # Block 5: System-2 VOD-only FP16 verifier (1.05M)
    sys2_dim: int = 384
    sys2_n_layers: int = 2
    sys2_lora_rank: int = 16
    # Quantization / TensorLeap runtime toggle
    default_w8_gs: int = 64
    b_m1_fp16_budget: int = OPT2_M1_FP16_BUDGET
    b_m4_fp16_budget: int = OPT2_M4_FP16_BUDGET
    tensorleap_mode: str = "bf16"
    zero_u4_strict: bool = True
    lardo_plan_name: str = DEFAULT_LARDO_PLAN_V500

    @property
    def _tensorleap_mode(self) -> str:
        return self.tensorleap_mode

    @_tensorleap_mode.setter
    def _tensorleap_mode(self, value: str) -> None:
        self.tensorleap_mode = str(value)

    @property
    def text_layers(self) -> int:
        return int(self.text_n_layers)

    @property
    def fuse_layers(self) -> int:
        return int(self.fusion_n_layers)

    @property
    def text_ffn(self) -> int:
        return int(self.text_ffn_dim)

    @property
    def fuse_ffn(self) -> int:
        return int(self.fusion_ffn_dim)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def opt2_full(cls) -> "V500OmniConfig":
        return cls()

    @classmethod
    def smoke_d64(cls) -> "V500OmniConfig":
        """Tiny structurally-identical D=64 config for <10s CPU/GPU `--smoke-test`.

        Sets `tensorleap_mode='off'` per Gate-A (#532 §3) so PreLn CUDA config
        assertions never fire on dim=64 / 2L smoke graphs.
        """
        return cls(
            arch_name="meguviz_cac_omniprism_v500_smoke_d64",
            dim=64,
            vocab_size=256,
            cjk_vocab_end=64,
            emb_dim=32,
            max_len=64,
            max_pos=128,
            r0_hid=32,
            r0_emb_dim=8,
            r0_eg_dim=4,
            r0_b2=256,
            r0_b3=192,
            tok_side_dim=20,
            engram_heads=4,
            engram_buckets=128,
            engram_prime_mod=127,
            engram_dim=8,
            text_n_layers=2,
            text_n_heads=2,
            text_n_kv_heads=2,
            text_ffn_dim=128,
            text_tier1_layers=1,
            text_skip_layers=(0, 1),
            text_swa_window_radius=(-1, -1),
            text_vres_anchors=(None, 0),
            ai_span_sub_dim=64,
            ai_span_r=32,
            ai_blk_dim=32,
            pr_span_sub_dim=48,
            pr_span_r=24,
            audio_dim=64,
            audio_n_layers=2,
            audio_n_heads=2,
            audio_n_kv_heads=2,
            audio_ffn_dim=128,
            audio_conv_k=5,
            audio_chunk_w=8,
            audio_past_chunks=1,
            ctc_logits=65,  # 64 Han + 1 <blank>
            fusion_n_layers=1,
            fusion_n_heads=2,
            fusion_n_kv_heads=2,
            fusion_ffn_dim=128,
            fusion_canon_k=4,
            fusion_vres_anchors=(None,),
            cot_slots_m=4,
            cbm_dim=14,
            lora_rank=4,
            lora_alpha=8.0,
            vis_channels=(16, 16, 32, 32),
            vis_blocks=(1, 1, 1, 1),
            vis_s4_heads=2,
            vis_s4_kv_heads=1,
            vis_s4_ffn_dim=64,
            vis_dw_k=3,
            ssvvp_k=4,
            ssvvp_h=2,
            sys2_dim=32,
            sys2_n_layers=1,
            sys2_lora_rank=4,
            default_w8_gs=64,
            b_m1_fp16_budget=0,
            b_m4_fp16_budget=0,
            tensorleap_mode="off",
            zero_u4_strict=True,
        )


# ---------------------------------------------------------------------------
# 5. Codec Classifier, Allowlist / ONNX Validators & Opt-2 Budget Estimator
# ---------------------------------------------------------------------------

def classify_v500_conv_codec(
    mod: nn.Module,
    requested_codec: str = "w8",
    name: str = "",
) -> str:
    """Authoritative v5.0.0 Opt-2 per-module codec rule (`ZERO U4`, `CATCH-S1-7B2`).

    Works identically on standard `nn.Conv1d`/`nn.Conv2d` AND custom `nn.Module`
    conv wrappers (`QConv1dV500`/`QConv2dV500`):
    - Any banned sub-8 codec raises `ValueError`.
    - ZCA whitening matrices (`*.zca_w`) -> `'f32_exact'`.
    - Depthwise / grouped convs (`w.ndim in (3, 4)` and `groups > 1`) and tiny
      tensors (`w.ndim < 2` or `numel < 4096`) -> `'fp16'`.
    - LoRA adapters (`.lora_a`/`.lora_b`) and `b5_sys2.*` -> `'fp16'`.
    - Prime Engram embedding tables (`[16382, 32]` or `engram.emb_*`) -> `'w8_cout'`.
    - Explicit `'fp16'`/`'fp16_bp2'`/`'f32_exact'` requests are never downgraded.
    - Non-stem `b4_vis` dense 4D convs (`w.ndim == 4` and `groups == 1`, both `1x1` PW
      and `2x2 s=2` `s2_to_s3`) -> `'w8_cout'` when quantized in the W8 family.
    - Non-multiple-of-64 `row_len` or `in_features` -> `'w8_cout'`.
    """
    codec = validate_no_u4_codec(requested_codec)
    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, torch.Tensor):
        return "fp16"
    low = name.lower()
    if low.endswith(".zca_w") or low == "zca_w" or ".zca_w." in low:
        return "f32_exact"
    if codec == "f32_exact":
        return "f32_exact"
    if w.ndim < 2 or w.numel() < 4096:
        return "fp16"
    groups = int(getattr(mod, "groups", 1))
    if (isinstance(mod, (nn.Conv1d, nn.Conv2d)) or w.ndim in (3, 4)) and groups > 1:
        return "fp16"
    if ".lora_a" in low or ".lora_b" in low or low.endswith(("lora_a", "lora_b")):
        return "fp16"
    if "sys2" in low or low.startswith("b5_sys2."):
        return "fp16"
    is_engram_emb = (
        tuple(w.shape) == (ENGRAM_BUCKETS_V500, ENGRAM_DIM_V500)
        or ((("engram" in low) or ("emb_eg" in low)) and ("proj" not in low) and ("gate" not in low))
    )
    if is_engram_emb:
        return "w8_cout"
    if codec in ("fp16", "fp16_bp2"):
        return "fp16"
    is_dense_4d = (isinstance(mod, nn.Conv2d) or w.ndim == 4) and groups == 1
    if is_dense_4d:
        is_stem = ("stem" in low) and ("b4_vis" in low or "vision" in low)
        if not is_stem and ("b4_vis" in low or "vision" in low):
            return "w8_cout"
    row_len = w.numel() // max(1, int(w.shape[0]))
    if codec in ("w8", "w8_sc_bp2") and (row_len % 64 != 0):
        return "w8_cout"
    if codec == "w8_sc_bp2":
        return "w8"
    if codec == "w8_cout_sc_bp2":
        return "w8_cout"
    return codec


_B1_TEXT_LOWER_ATTN_W8_RE = re.compile(r"^b1_text\.blocks\.([1234])\.(?:q_proj|k_proj|v_proj|o_proj)\.weight$")
_B2_AUD_PW_CONV_RE = re.compile(r"^b2_aud\.blocks\.(\d+)\.pw_conv\.weight$")
_B4_VIS_DEAD_PW_MIX_RE = re.compile(r"^b4_vis\.s[23]\.\d+\.pw_mix\.weight$")
_FFN_WEIGHT_SUBSTRS: Tuple[str, ...] = (
    ".ffn_up.",
    ".ffn_down.",
    ".ffn_gate.",
    ".ffn1.",
    ".ffn2.",
    ".w1.",
    ".w2.",
    ".w3.",
    ".up_proj.",
    ".down_proj.",
    ".gate_proj.",
)
_B2_AUD_STEM_PW_KEYS: frozenset[str] = frozenset({
    "b2_aud.sub1_pw.weight",
    "b2_aud.sub2_pw.weight",
    "b2_aud.sub3_pw.weight",
    "b2_aud.down2_pw.weight",
})


def _classify_plan_a_rev_tensor(
    name: str,
    tensor: torch.Tensor,
    mod: Optional[nn.Module],
    state_dict_keys: Mapping[str, Any],
    *,
    max_aud_blk_idx: int,
    peak_fill: bool,
    promote_aud_stem_pw: bool,
    demote_lower_text_attn: bool = True,
) -> str:
    """Classify one tensor under Peak v5.0.0 Opt-2 LARDO `Plan A+ rev (+ Peak-Fill)`."""
    low = name.lower()
    ndim = int(tensor.ndim)
    numel = int(tensor.numel())

    # 1. Exact IEEE FP32 ZCA whitening matrices (3 tensors, 49,152 params)
    if low.endswith(".zca_w") or low == "zca_w":
        return "f32_exact"

    # 2. Prime Engram & R0StarRepASP-ANE hash embedding tables -> w8_cout (ZERO U4, ANE <=16,384)
    if tuple(tensor.shape) == (ENGRAM_BUCKETS_V500, ENGRAM_DIM_V500) or (
        (low.startswith("b0_r0.engram.emb_") or low.startswith("b0_r0.r0.emb_eg")) and ndim >= 2
    ):
        return "w8_cout"

    # 3. 0D/1D or tiny tensors -> fp16
    if ndim < 2 or numel < 4096:
        return "fp16"

    # 4. Universal groups > 1 -> fp16 (zero exceptions, covers b2_aud DW, b4_vis DW, R0 RepConv17, SpanMIL DW)
    if mod is not None and ndim in (3, 4) and int(getattr(mod, "groups", 1)) > 1:
        return "fp16"

    # 5. All 72 Omni-LoRA tensors -> fp16
    if ".lora_a" in low or ".lora_b" in low or low.endswith(("lora_a", "lora_b")):
        return "fp16"

    # 6. Dead placeholders kept in w8 (saves 0.93M raw without breaking strict=True)
    if low == "b2_aud.ctc_han_proj.weight" or low == "b1_text.ai_raid32.weight":
        return "w8"
    if _B4_VIS_DEAD_PW_MIX_RE.match(low):
        # Post-reparameterize (`fused_pw.weight` present), `pw_mix` is a dead placeholder -> w8.
        # Pre-reparameterize (during training/QAT), `pw_mix` is active -> keep fp16 to match fused_pw.
        fused_pw_key = name[: -len("pw_mix.weight")] + "fused_pw.weight"
        if fused_pw_key in state_dict_keys:
            return "w8"
        return "fp16"

    # 6b. True-Peak v5.0.0 (`opt2_v500_z5`): demote ONLY lower text-only blocks.{1..4} Attn Q/K/V/O -> w8
    #     (-2.1797 MiB L32; keeps L0 entry, L5 page_h6 seam, word_emb_a, and ALL L6..L11 Omni-LoRA in FP16!)
    if demote_lower_text_attn and _B1_TEXT_LOWER_ATTN_W8_RE.match(low):
        row_len = numel // max(1, int(tensor.shape[0]))
        return "w8" if (row_len % 64 == 0) else "w8_cout"

    # 6c. Large (>=8,192, or R0 in_proj >=4,096) 2D projections in R0StarRepASP-ANE & SpanMIL/HoloBlock heads -> w8 / w8_cout
    if ndim == 2 and (
        (numel >= 4096 and low.startswith("b0_r0.r0.in_proj."))
        or (
            numel >= 8192
            and (
                low.startswith("b0_r0.r0.star")
                or low.startswith("b0_r0.r0.ai_fc.")
                or low.startswith("b0_r0.r0.pr_fc.")
                or low.startswith("b1_text.ai_span_holo.")
                or low.startswith("b1_text.pr_span_holo.")
            )
        )
    ):
        row_len = numel // max(1, int(tensor.shape[0]))
        return "w8" if (row_len % 64 == 0) else "w8_cout"

    # 7. b1_text 12L FFN & b2_aud 8L FFN -> w8
    if (low.startswith("b1_text.blocks.") or low.startswith("b2_aud.blocks.")) and any(
        sub in low for sub in _FFN_WEIGHT_SUBSTRS
    ):
        row_len = numel // max(1, int(tensor.shape[0]))
        return "w8" if (row_len % 64 == 0) else "w8_cout"

    # 8. b2_aud Conformer pw_conv: Peak-Fill promotes entry/exit blocks.{0, last} to fp16; middle stay w8
    m_pw = _B2_AUD_PW_CONV_RE.match(low)
    if m_pw:
        blk_idx = int(m_pw.group(1))
        if peak_fill and blk_idx in (0, max_aud_blk_idx):
            return "fp16"
        row_len = numel // max(1, int(tensor.shape[0]))
        return "w8" if (row_len % 64 == 0) else "w8_cout"

    # 9. b2_aud mel-stem PW convs: Plan A+ rev promotes to fp16; conservative keeps in w8/w8_cout
    if low in _B2_AUD_STEM_PW_KEYS:
        if promote_aud_stem_pw:
            return "fp16"
        row_len = numel // max(1, int(tensor.shape[0]))
        return "w8" if (row_len % 64 == 0) else "w8_cout"

    # 10. All remaining active layers (`b0_r0.r0.*`, `b0_r0.engram.proj.*`, `b1_text` emb/attn/heads/misc,
    #     `b2_aud` attn/dw/ctc_bot/pair/pre_l6/vad, `b3_omni_tmp.*`, active `b4_vis.*`, `b5_sys2.*`,
    #     `meta_head.*`) -> fp16!
    return "fp16"


def _summarize_plan_overrides(
    sd: Mapping[str, torch.Tensor],
    overrides: Mapping[str, str],
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    counts: Dict[str, int] = {"fp16": 0, "w8": 0, "w8_cout": 0, "f32_exact": 0}
    w8_p = w8c_p = w8c_rows = fp16_p = f32_p = 0
    for nm, t in sd.items():
        codec = overrides.get(nm, "fp16")
        if codec == "fp16_bp2":
            codec = "fp16"
        elif codec == "w8_sc_bp2":
            codec = "w8"
        elif codec == "w8_cout_sc_bp2":
            codec = "w8_cout"
        n = int(t.numel())
        counts[codec] = counts.get(codec, 0) + 1
        if codec == "w8":
            w8_p += n
        elif codec == "w8_cout":
            w8c_p += n
            w8c_rows += int(t.shape[0]) if t.ndim >= 1 else 1
        elif codec == "f32_exact":
            f32_p += n
        else:
            fp16_p += n
    bud = estimate_v500_bootable_budget(
        w8_params=w8_p,
        w8_cout_params=w8c_p,
        w8_cout_rows=w8c_rows,
        fp16_params=fp16_p,
        f32_params=f32_p,
    )
    return counts, bud


def build_v500_opt2_lardo_plans(model: Optional[nn.Module] = None) -> Dict[str, Dict[str, Any]]:
    """Return canonical Peak v5.0.0 Opt-2 LARDO plans (`Plan A+ rev + Peak-Fill`, `ZERO U4`).

    - `opt2_b6m_9m` / `opt2_v500`: Full `Plan A+ rev + Peak-Fill` (`78.2142 MiB <= 78.50 MiB`,
      `f32_exact` on `*.zca_w`, `w8_cout` on `engram.emb_*`, FP16 on `b0.r0`, `engram.proj`,
      `b1.{word_emb_a, 12L_attn, heads, misc}`, all 72 `*.lora_{a,b}`, `b2.{8L_attn, dw,
      sub1..3_pw, down2_pw, blocks.{0,7}.pw_conv, ctc_bot, pair, pre_l6, vad}`, `b3.all`,
      active `b4.all` + `groups>1` `dw`, `b5_sys2.all`, `meta_head.*`; W8 on `b1` 12L FFN,
      `b2` 8L FFN + `blocks.{1..6}.pw_conv`, and dead placeholders).
    - `opt2_b6m_9m_conservative`: Same without `b2_aud.{sub1..3,down2}_pw` & `blocks.{0,7}.pw_conv`
      promoted to FP16 (`77.5044 MiB <= 78.50 MiB`).
    - `opt2_base_w8`: Safe conservative W8 baseline respecting `QConv` `groups>1`, `zca_w`,
      `engram.emb_*`, `b4_vis` 4D dense `w8_cout`, `lora`, and `b5_sys2`.
    """
    plan_peak_meta: Dict[str, Any] = {
        "plan_variant": "opt2_v500_z5_peak_fill",
        "b_m1_fp16": OPT2_M1_FP16_BUDGET,
        "b_m4_fp16": OPT2_M4_FP16_BUDGET,
        "default_linear": "w8",
        "default_conv_pw": "w8_cout",
        "dw_conv": "fp16",
        "engram": "w8_cout",
        "zca_w": "f32_exact",
        "lora": "fp16",
        "sys2": "fp16",
        "l32_max_mib": OPT2_L32_MAX_MIB,
        "d9_max_mib": OPT2_D9_MAX_MIB,
        "zero_u4": True,
    }
    plan_cons_meta: Dict[str, Any] = dict(plan_peak_meta, plan_variant="opt2_v500_z5_conservative")
    plan_base_meta: Dict[str, Any] = {
        "plan_variant": "opt2_base_w8",
        "b_m1_fp16": 0,
        "b_m4_fp16": 0,
        "default_linear": "w8",
        "default_conv_pw": "w8_cout",
        "dw_conv": "fp16",
        "engram": "w8_cout",
        "zca_w": "f32_exact",
        "lora": "fp16",
        "sys2": "fp16",
        "l32_max_mib": OPT2_L32_MAX_MIB,
        "d9_max_mib": OPT2_D9_MAX_MIB,
        "zero_u4": True,
    }
    plans: Dict[str, Dict[str, Any]] = {
        "opt2_v500_z5": dict(plan_peak_meta),
        "opt2_b6m_9m": dict(plan_peak_meta),
        "opt2_b6m_9m_conservative": dict(plan_cons_meta),
        "opt2_base_w8": dict(plan_base_meta),
        "opt2_v500": dict(plan_peak_meta),
    }

    if model is not None:
        sd = model.state_dict()
        mod_by_name = dict(model.named_modules())

        # Include any named parameters not present in state_dict (defensive)
        all_tensors: Dict[str, torch.Tensor] = dict(sd)
        for pname, p in model.named_parameters():
            if pname not in all_tensors:
                all_tensors[pname] = p

        # Dynamically find last b2_aud block index (7 for opt2_full 8L; 1 for smoke_d64 2L)
        max_aud_blk_idx = 7
        aud_blk_indices = [
            int(m.group(1))
            for k in all_tensors.keys()
            for m in (_B2_AUD_PW_CONV_RE.match(k.lower()),)
            if m is not None
        ]
        if aud_blk_indices:
            max_aud_blk_idx = max(aud_blk_indices)

        ov_peak: Dict[str, str] = {}
        ov_b6m: Dict[str, str] = {}
        ov_cons: Dict[str, str] = {}
        ov_base: Dict[str, str] = {}

        for tname, t in all_tensors.items():
            parent_name = tname[: -len(".weight")] if tname.endswith(".weight") else ""
            mod = mod_by_name.get(parent_name) if parent_name else None

            ov_peak[tname] = _classify_plan_a_rev_tensor(
                tname,
                t,
                mod,
                all_tensors,
                max_aud_blk_idx=max_aud_blk_idx,
                peak_fill=True,
                promote_aud_stem_pw=True,
                demote_lower_text_attn=True,
            )
            ov_b6m[tname] = _classify_plan_a_rev_tensor(
                tname,
                t,
                mod,
                all_tensors,
                max_aud_blk_idx=max_aud_blk_idx,
                peak_fill=True,
                promote_aud_stem_pw=True,
                demote_lower_text_attn=False,
            )
            ov_cons[tname] = _classify_plan_a_rev_tensor(
                tname,
                t,
                mod,
                all_tensors,
                max_aud_blk_idx=max_aud_blk_idx,
                peak_fill=False,
                promote_aud_stem_pw=False,
                demote_lower_text_attn=True,
            )

            # Safe conservative W8 baseline (`opt2_base_w8`)
            low = tname.lower()
            if low.endswith(".zca_w") or low == "zca_w":
                ov_base[tname] = "f32_exact"
            elif ".lora_a" in low or ".lora_b" in low or low.endswith(("lora_a", "lora_b")):
                ov_base[tname] = "fp16"
            elif low.startswith("b5_sys2.") or "sys2" in low:
                ov_base[tname] = "fp16"
            elif tuple(t.shape) == (ENGRAM_BUCKETS_V500, ENGRAM_DIM_V500) or (
                (low.startswith("b0_r0.engram.emb_") or low.startswith("b0_r0.r0.emb_eg")) and t.ndim >= 2
            ):
                ov_base[tname] = "w8_cout"
            elif t.ndim < 2 or t.numel() < 4096:
                ov_base[tname] = "fp16"
            elif mod is not None and tname.endswith(".weight"):
                ov_base[tname] = classify_v500_conv_codec(mod, "w8", parent_name)
            else:
                row_len = int(t.numel()) // max(1, int(t.shape[0]))
                ov_base[tname] = "w8" if (row_len % 64 == 0) else "w8_cout"

        cnt_peak, bud_peak = _summarize_plan_overrides(all_tensors, ov_peak)
        cnt_b6m, bud_b6m = _summarize_plan_overrides(all_tensors, ov_b6m)
        cnt_cons, bud_cons = _summarize_plan_overrides(all_tensors, ov_cons)
        cnt_base, bud_base = _summarize_plan_overrides(all_tensors, ov_base)

        for key, ov, cnt, bud in (
            ("opt2_v500_z5", ov_peak, cnt_peak, bud_peak),
            ("opt2_b6m_9m", ov_b6m, cnt_b6m, bud_b6m),
            ("opt2_v500", ov_peak, cnt_peak, bud_peak),
            ("opt2_b6m_9m_conservative", ov_cons, cnt_cons, bud_cons),
            ("opt2_base_w8", ov_base, cnt_base, bud_base),
        ):
            plans[key]["codec_overrides"] = dict(ov)
            plans[key]["codec_overrides_count"] = len(ov)
            plans[key]["codec_counts"] = dict(cnt)
            plans[key]["budget_est"] = dict(bud)

    return plans


def estimate_v500_bootable_budget(
    *,
    w8_params: int = 0,
    w8_cout_params: int = 0,
    w8_cout_rows: int = 0,
    fp16_params: int = 0,
    f32_params: int = 0,
    toc_raw_bytes: int = 15_360,
    mgvz_zip_mib: Optional[float] = None,
    non_mgvz_mib: float = NON_MGVZ_OVERHEAD_MIB,
    bp2_saved_d9_mib: float = 0.0,
) -> Dict[str, Any]:
    """Honest Opt-2 byte ledger: `bp2/sc_bp2` credits D9 ZIP ONLY (`0.000` on `L32_strict`!)."""
    w8_raw_b = w8_params + math.ceil(w8_params / 64) * 2
    w8c_raw_b = w8_cout_params + w8_cout_rows * 2
    fp16_raw_b = fp16_params * 2
    f32_raw_b = f32_params * 4
    header_b = MGVZ_HEADER_STRUCT.size + MGVZ12A_N_BLOCKS * MGVZ_BLOCK_DIR_STRUCT.size + toc_raw_bytes
    l32_strict_mib = (w8_raw_b + w8c_raw_b + fp16_raw_b + f32_raw_b + header_b) / (1024.0 * 1024.0)
    if mgvz_zip_mib is None:
        # Conservative uncompressed baseline minus explicit D9 savings only
        mgvz_d9_est_mib = max(0.0, l32_strict_mib - max(0.0, bp2_saved_d9_mib))
    else:
        mgvz_d9_est_mib = float(mgvz_zip_mib)
    est_boot_mib = mgvz_d9_est_mib + float(non_mgvz_mib)
    l32_max_mib = float(OPT2_L32_MAX_MIB)
    d9_max_mib = float(OPT2_D9_MAX_MIB)
    return {
        "l32_strict_mib": round(l32_strict_mib, 4),
        "l32_max_mib": l32_max_mib,
        "mgvz_d9_mib": round(mgvz_d9_est_mib, 4),
        "non_mgvz_mib": round(float(non_mgvz_mib), 4),
        "est_boot_mib": round(est_boot_mib, 4),
        "d9_max_mib": d9_max_mib,
        "bp2_l32_credit_mib": 0.0,
        "passes_l32": l32_strict_mib <= l32_max_mib,
        "passes_d9": est_boot_mib <= d9_max_mib,
        "passes_boot_zip": (est_boot_mib <= d9_max_mib) and (est_boot_mib <= MAX_PLUGIN_ZIP_MIB),
        "passes_mgvz_cap": mgvz_d9_est_mib <= MAX_MGVZ_FILE_MIB,
    }


def validate_bootable_zip_allowlist(
    entry_names: Sequence[str],
    entry_raw_sizes: Optional[Union[Mapping[str, int], Sequence[int]]] = None,
    entry_comp_sizes: Optional[Union[Mapping[str, int], Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Validate exact 18-file bootable allowlist BEFORE extraction (blocks zip-slip/bombs)."""
    seen: set[str] = set()
    for nm in entry_names:
        if "/" in nm or "\\" in nm or ".." in nm or nm.startswith("."):
            raise ValueError(f"Unsafe ZIP entry path rejected: {nm!r}")
        if nm in seen:
            raise ValueError(f"Duplicate ZIP entry rejected: {nm!r}")
        seen.add(nm)
    exp = set(BOOTABLE_FILE_ALLOWLIST_V500)
    missing = sorted(exp - seen)
    extra = sorted(seen - exp)
    if missing or extra:
        raise ValueError(f"Bootable ZIP allowlist mismatch: missing={missing}, extra={extra}")
    raw_map: Optional[Mapping[str, int]] = None
    if entry_raw_sizes is not None:
        if isinstance(entry_raw_sizes, Mapping):
            raw_map = entry_raw_sizes
        else:
            if len(entry_raw_sizes) != len(entry_names):
                raise ValueError("entry_raw_sizes sequence length must match entry_names")
            raw_map = dict(zip(entry_names, entry_raw_sizes))
    comp_map: Optional[Mapping[str, int]] = None
    if entry_comp_sizes is not None:
        if isinstance(entry_comp_sizes, Mapping):
            comp_map = entry_comp_sizes
        else:
            if len(entry_comp_sizes) != len(entry_names):
                raise ValueError("entry_comp_sizes sequence length must match entry_names")
            comp_map = dict(zip(entry_names, entry_comp_sizes))
    total_raw = 0
    if raw_map is not None:
        for nm in BOOTABLE_FILE_ALLOWLIST_V500:
            sz = int(raw_map[nm])
            cap = BOOTABLE_FILE_RAW_CAPS_V500[nm]
            if sz < 0 or sz > cap:
                raise ValueError(f"ZIP entry '{nm}' size {sz} exceeds cap {cap}")
            total_raw += sz
            if comp_map is not None and sz >= 1024 * 1024:
                csz = max(1, int(comp_map[nm]))
                if (sz / csz) > MAX_ZIP_ENTRY_RATIO_1MIB:
                    raise ValueError(f"ZIP-bomb ratio rejected on '{nm}': {sz/csz:.1f}:1 > {MAX_ZIP_ENTRY_RATIO_1MIB}")
        if total_raw > MAX_PLUGIN_ZIP_BYTES:
            raise ValueError(f"Total ZIP raw size {total_raw} exceeds 85.00 MiB cap ({MAX_PLUGIN_ZIP_BYTES})")
    return {"ok": True, "n_files": len(seen), "total_raw_bytes": total_raw}


def validate_v500_onnx_graph(
    model_or_path: Any,
    *,
    max_rank: int = MAX_ONNX_RANK_V500,
    forbid_cast_int64: bool = True,
    allow_dyn_int8: bool = False,
) -> Dict[str, Any]:
    """Audit ONNX graph for `FORBIDDEN_ONNX_OPS_V500`, `Cast(INT64)==0`, & `max_rank<=4`."""
    import onnx  # local import keeps module lightweight when ONNX isn't needed

    if isinstance(model_or_path, onnx.ModelProto):
        m = model_or_path
    elif isinstance(model_or_path, (bytes, bytearray)):
        m = onnx.load_from_string(bytes(model_or_path))
    else:
        m = onnx.load(str(model_or_path))

    forb_set = set(FORBIDDEN_ONNX_OPS_V500)
    if not allow_dyn_int8:
        forb_set |= FP32_BASE_EXTRA_FORBIDDEN_OPS_V500

    forb_hits: Dict[str, int] = {}
    cast_to_i64 = 0
    for node in m.graph.node:
        if node.op_type in forb_set:
            forb_hits[node.op_type] = forb_hits.get(node.op_type, 0) + 1
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and int(attr.i) == int(onnx.TensorProto.INT64):
                    cast_to_i64 += 1

    obs_max_rank = 0
    try:
        inferred = onnx.shape_inference.infer_shapes(m)
    except Exception:
        inferred = m
    for vi in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            r = len(vi.type.tensor_type.shape.dim)
            if r > obs_max_rank:
                obs_max_rank = r
    for init in m.graph.initializer:
        r = len(init.dims)
        if r > obs_max_rank:
            obs_max_rank = r

    return {
        "forb": forb_hits,
        "cast_to_int64": cast_to_i64,
        "max_rank": obs_max_rank,
        "n_nodes": len(m.graph.node),
        "ok": (not forb_hits) and ((not forbid_cast_int64) or (cast_to_i64 == 0)) and (obs_max_rank <= max_rank),
    }


# ---------------------------------------------------------------------------
# 6. Core Mathematical Helpers (Bench 23f LN, FP32 17-Bucket RB-KL, Onset)
# ---------------------------------------------------------------------------

def fp16_safe_center_first_ln(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: Optional[torch.Tensor] = None,
    eps: float = FP16_LN_EPS_TRUNK,
) -> torch.Tensor:
    """Immutable Bench 23f 10-OoM pure-FP16 LayerNorm (`0 NaN / 0 Inf`, `std in [0, 1e4]`).

    Uses `e_s = sqrt(eps) / s_max` and `e_s * e_s + 2^-14` — NEVER `eps / (s_max * s_max)`,
    which underflows to `0.0` at `s_max < 2^-7` and produces `Inf`/`NaN`!
    """
    orig_dtype = x.dtype
    work_dtype = torch.float16 if orig_dtype == torch.float16 else torch.float32
    xw = x.to(work_dtype)
    gw = gamma.to(work_dtype)
    min_norm = torch.tensor(FP16_MIN_NORMAL, dtype=work_dtype, device=xw.device)
    sqrt_eps = torch.tensor(math.sqrt(max(float(eps), 0.0)), dtype=work_dtype, device=xw.device)

    inv_d = torch.tensor(1.0 / float(xw.shape[-1]), dtype=work_dtype, device=xw.device)
    mu = (xw * inv_d).sum(dim=-1, keepdim=True)
    xc = xw - mu
    s_max = torch.maximum(xc.abs().amax(dim=-1, keepdim=True), min_norm)
    xs = xc / s_max
    var_s = (xs * xs * inv_d).sum(dim=-1, keepdim=True)
    e_s = sqrt_eps / s_max
    y = xs * torch.rsqrt(var_s + (e_s * e_s) + min_norm) * gw
    if beta is not None:
        y = y + beta.to(work_dtype)
    return y.to(orig_dtype)


def pool_ctc_2to1_weights(p_blank_12hz: torch.Tensor, floor: float = 1e-4) -> torch.Tensor:
    """Acoustic speech-activity weight `(1 - p_blank)^4 + 1e-4` for 2:1 pooling / RB-KL."""
    return (1.0 - p_blank_12hz.float().clamp(0.0, 1.0)).pow(4) + float(floor)


pool_ctc_2to1_p4_v500 = pool_ctc_2to1_weights


def unpack_ctc16_to_14_and_17(
    ctc_top16_ids: torch.Tensor,
    ctc_top16_probs: torch.Tensor,
    ctc_tail_han: torch.Tensor,
    *,
    blank_idx: int = CTC_BLANK_IDX,
    rem_idx: int = CTC_REM_IDX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """OOB-safe adapter converting legacy `(top16_ids, top16_probs, tail_han)` -> `(top14_ids, buckets17_p)`."""
    ids = ctc_top16_ids.long()
    p = ctc_top16_probs.float().clamp_min(0.0)
    tail = ctc_tail_han.float().clamp_min(0.0)

    is_blank = ids == blank_idx
    is_rem = ids == rem_idx
    is_han = (ids >= 0) & (ids < blank_idx)

    p_blank = torch.where(is_blank, p, torch.zeros_like(p)).sum(dim=-1)
    p_rem = torch.where(is_rem, p, torch.zeros_like(p)).sum(dim=-1)

    han_scores = torch.where(is_han, p, torch.full_like(p, -1.0))
    k_take = min(CTC_TOP_HAN_K, ids.shape[-1])
    top_p, top_pos = torch.topk(han_scores, k=k_take, dim=-1)
    top_ids = torch.gather(torch.where(is_han, ids, torch.zeros_like(ids)), -1, top_pos)
    valid_top = top_p >= 0.0
    top_p = torch.where(valid_top, top_p, torch.zeros_like(top_p))
    top_ids = torch.where(valid_top, top_ids, torch.zeros_like(top_ids))

    dropped_han = (torch.where(is_han, p, torch.zeros_like(p)).sum(dim=-1) - top_p.sum(dim=-1)).clamp_min(0.0)
    if k_take < CTC_TOP_HAN_K:
        pad_n = CTC_TOP_HAN_K - k_take
        top_ids = F.pad(top_ids, (0, pad_n), value=0)
        top_p = F.pad(top_p, (0, pad_n), value=0.0)

    b17 = torch.cat([
        top_p,
        p_blank.unsqueeze(-1),
        p_rem.unsqueeze(-1),
        (tail + dropped_han).unsqueeze(-1),
    ], dim=-1)
    b17 = b17 / b17.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return top_ids.to(torch.int32), b17


def soft_ctc_rb_kl_fp32(
    student_logits_5377: torch.Tensor,
    ctc_top14_ids: torch.Tensor,
    ctc_buckets17_p: Optional[torch.Tensor] = None,
    mask_12hz: Optional[torch.Tensor] = None,
    w_ctc_gate: Optional[torch.Tensor] = None,
    *,
    ctc_tail_han: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    blank_idx: int = CTC_BLANK_IDX,
    rem_idx: int = CTC_REM_IDX,
) -> torch.Tensor:
    """Exact Gate-A (#535 §3) OOB-safe FP32 17-bucket Soft-CTC Rao-Blackwellized KL.

    - Canonical args: `(student_logits_5377 [B,T12,V], ctc_top14_ids [B,T12,14], ctc_buckets17_p [B,T12,17], mask_12hz, w_ctc_gate)`.
    - Legacy compat: if `ctc_tail_han` is passed, treats `(ctc_top14_ids, ctc_buckets17_p, ctc_tail_han)`
      as `(ctc_top16_ids, ctc_top16_probs, ctc_tail_han)` and safely strips `5376/5377` before `gather`.
    - Strictly executes in FP32 outside `autocast` using `torch.special.xlogy` (`>= 0.0`, `0` OOB).
    """
    m = mask_12hz if mask_12hz is not None else mask
    with torch.amp.autocast("cuda", enabled=False) if student_logits_5377.is_cuda else _NullCtx():
        logits = student_logits_5377.float()
        if ctc_tail_han is not None:
            if ctc_buckets17_p is None:
                raise ValueError("ctc_top16_probs must be passed when ctc_tail_han is provided")
            top14_ids, q17 = unpack_ctc16_to_14_and_17(
                ctc_top14_ids, ctc_buckets17_p, ctc_tail_han, blank_idx=blank_idx, rem_idx=rem_idx
            )
        else:
            if ctc_buckets17_p is None:
                raise ValueError("ctc_buckets17_p [B,T12,17] is required")
            top14_ids = ctc_top14_ids
            q17 = ctc_buckets17_p.float().clamp_min(0.0)

        # Student logits are [0..V_han-1] Han + [V_han] <blank> (never gather p_rem!)
        v_tot = int(logits.shape[-1])
        v_han = min(int(blank_idx), v_tot - 1)
        if v_tot < v_han + 1:
            raise ValueError(f"student_logits last dim {v_tot} too small for blank_idx={v_han}")
        logits_use = logits[..., : v_han + 1]
        ids = top14_ids.long().clamp(0, v_han - 1)

        log_p_all = F.log_softmax(logits_use, dim=-1)
        log_p_top = torch.gather(log_p_all[..., :v_han], dim=-1, index=ids)
        log_p_blank = log_p_all[..., v_han : v_han + 1]

        # Tail log-probability over all non-top14 Han tokens (masked logsumexp!)
        han_mask = torch.ones(log_p_all.shape[:-1] + (v_han,), dtype=torch.bool, device=logits.device)
        han_mask.scatter_(dim=-1, index=ids, value=False)
        masked_han = log_p_all[..., :v_han].masked_fill(~han_mask, -1.0e9)
        if han_mask.any(dim=-1).all():
            log_p_tail = torch.logsumexp(masked_han, dim=-1, keepdim=True)
        else:
            log_p_tail = torch.where(
                han_mask.any(dim=-1, keepdim=True),
                torch.logsumexp(masked_han, dim=-1, keepdim=True),
                torch.full_like(log_p_blank, -80.0),
            )

        log_p16 = torch.cat([log_p_top, log_p_blank, log_p_tail], dim=-1).clamp_min(-80.0)

        q17 = q17 / q17.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        p_blank_t = q17[..., 14]
        p_rem_t = q17[..., 15]
        mass_mapped = (1.0 - p_rem_t).clamp_min(eps)
        q16_raw = torch.cat([q17[..., :15], q17[..., 16:17]], dim=-1)
        q16 = q16_raw / q16_raw.sum(dim=-1, keepdim=True).clamp_min(eps)

        kl_frame = (torch.special.xlogy(q16, q16) - q16 * log_p16).sum(dim=-1).clamp_min(0.0)

        if m is None:
            m_f = torch.ones_like(kl_frame)
        else:
            m_f = m.float().clamp(0.0, 1.0)

        if w_ctc_gate is None:
            denom_m = m_f.sum(dim=-1).clamp_min(1.0)
            mean_rem = (p_rem_t * m_f).sum(dim=-1) / denom_m
            gate = torch.where(
                mean_rem > CTC_REM_HIGH_GATE_THR,
                torch.full_like(mean_rem, CTC_REM_HIGH_GATE_WEIGHT),
                torch.ones_like(mean_rem),
            )
        else:
            gate = w_ctc_gate.float()
            if gate.ndim == kl_frame.ndim:
                gate_2d = gate
            else:
                gate_2d = gate.unsqueeze(-1)
            weights = mass_mapped * ((1.0 - p_blank_t).pow(4) + 1e-4) * m_f * gate_2d
            return (kl_frame * weights).sum() / weights.sum().clamp_min(1e-6)

        weights = mass_mapped * ((1.0 - p_blank_t).pow(4) + 1e-4) * m_f * gate.unsqueeze(-1)
        return (kl_frame * weights).sum() / weights.sum().clamp_min(1e-6)


compute_soft_ctc_rb_kl_fp32 = soft_ctc_rb_kl_fp32


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> bool:
        return False


def build_asymmetric_onset_targets_v500(
    segments: Sequence[Any],
    win_start_sec: float,
    win_len_sec: int = TEMPORAL_MAX_SEC,
    *,
    supervision_tier: int = TIER1_BSB_GOLD,
    neg_base_w: float = 1.0,
    ignore_segments: Sequence[Tuple[float, float]] = (),
    hn4_sp_segments: Sequence[Tuple[float, float]] = (),
    hn4_int_segments: Sequence[Tuple[float, float]] = (),
    train_mu_lag_shift: bool = True,
) -> Dict[str, Any]:
    """v5.0.0 jitter- & `n_agree`-aware 1 Hz onset/core/boundary target builder.

    Fixes vs v4.0.x:
    - ZERO `1.25x` early-cut segue brake (no punition on genuine soft-segue lead-ins!).
    - `n_agree==1` floored to `s_jit>=3.0, e_jit>=1.5` & blocked from `dt_end_w` / sharp cuts.
    - Skewed two-sided start Gaussian (`sigma_L=1.6*sigma_s, sigma_R=0.85*sigma_s`, peak `0.85`
      soft plateau when `n_agree<3 or s_jit>1.0`).
    - `TIER2` burst-lag ignore expanded to `[st-16.0, st+10.0)` and `[ed-2.5, ed+5.0]`.
    - `sponsor_ignore` (`cat==1` or `<5.0s`) zeroes all weights on `[st-4.0, ed+4.0]` without
      flipping video labels; `5.0<=dur<8.0s` admitted cleanly.
    - Disables hard negative suppression inside inter-segment gaps `<=20s` between split ad parts.
    """
    T = int(win_len_sec)
    win_end_sec = float(win_start_sec) + float(T)
    t_grid = np.arange(T, dtype=np.float32) + float(win_start_sec) + 0.5
    nw = float(neg_base_w)

    promo_y = np.zeros((T,), dtype=np.float32)
    promo_w = np.full((T,), nw, dtype=np.float32)
    core_y = np.zeros((T,), dtype=np.float32)
    core_w = np.full((T,), nw, dtype=np.float32)
    start_y = np.zeros((T,), dtype=np.float32)
    start_w = np.zeros((T,), dtype=np.float32)
    end_y = np.zeros((T,), dtype=np.float32)
    end_w = np.zeros((T,), dtype=np.float32)
    dt_end_y = np.zeros((T,), dtype=np.float32)
    dt_end_w = np.zeros((T,), dtype=np.float32)
    sponsor_ignore_mask = np.zeros((T,), dtype=np.float32)
    hn4_sp_mask = np.zeros((T,), dtype=np.float32)
    hn4_int_mask = np.zeros((T,), dtype=np.float32)
    onset_seg_mask = np.zeros((T,), dtype=np.float32)
    pre_onset_hinge_mask = np.zeros((T,), dtype=np.float32)

    valid_segs: List[Tuple[float, float, float, float, int]] = []
    extra_ignores: List[Tuple[float, float]] = list(ignore_segments)

    for seg in segments:
        if isinstance(seg, BsbSegmentV5):
            st, ed, sj, ej, nag, cat = seg.start_s, seg.end_s, seg.s_jit, seg.e_jit, seg.n_agree, seg.cat
        elif isinstance(seg, Mapping):
            st = float(seg.get("start_s", seg.get("start", 0.0)))
            ed = float(seg.get("end_s", seg.get("end", 0.0)))
            sj = float(seg.get("s_jit", 0.5))
            ej = float(seg.get("e_jit", 0.5))
            nag = int(seg.get("n_agree", 1))
            cat = seg.get("cat", 0)
        else:
            vals = tuple(seg)
            st, ed, sj, ej = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
            nag = int(vals[4]) if len(vals) >= 5 else 1
            cat = 0
        if ed <= st:
            continue
        is_ign_cat = (cat == 1) or (str(cat).lower() == "sponsor_ignore")
        if is_ign_cat or (ed - st) < 5.0:
            extra_ignores.append((max(0.0, st - 4.0), ed + 4.0))
            continue
        if nag <= 1:
            sj = max(sj, 3.0)
            ej = max(ej, 1.5)
        elif nag == 2:
            sj = max(sj, 1.5)
            ej = max(ej, 0.8)
        valid_segs.append((max(0.0, st), ed, sj, ej, nag))

    valid_segs.sort(key=lambda x: x[0])

    pos_mask = np.zeros((T,), dtype=bool)
    ig_mask = np.zeros((T,), dtype=bool)
    pre_neg_mask = np.zeros((T,), dtype=bool)
    pos_w = np.zeros((T,), dtype=np.float32)
    c_pos_mask = np.zeros((T,), dtype=bool)
    c_ig_mask = np.zeros((T,), dtype=bool)
    c_pos_w = np.zeros((T,), dtype=np.float32)
    has_seg_in_win = False
    has_end_in_win = False
    best_start_w = 0.0

    for (st, ed, sj, ej, nag) in valid_segs:
        seg_dur = ed - st
        if supervision_tier == TIER2_DM_DOUBLE:
            pre_ig = (t_grid >= max(0.0, st - 16.0)) & (t_grid < st + 10.0)
            core = (t_grid >= st + 10.0) & (t_grid < ed - 2.5)
            post_ig = (t_grid >= ed - 2.5) & (t_grid <= ed + 5.0)
            ig_mask |= (pre_ig | post_ig)
            c_ig_mask |= (pre_ig | post_ig)
            if st < win_end_sec and ed > win_start_sec:
                has_seg_in_win = True
            if np.any(core):
                pos_mask |= core
                promo_y[core] = 1.0
                pos_w[core] = np.maximum(pos_w[core], 0.35)
                c_pos_mask |= core
                core_y[core] = 1.0
                c_pos_w[core] = np.maximum(c_pos_w[core], 0.85)
            if win_start_sec <= ed < win_end_sec:
                has_end_in_win = True
                sig_e = max(2.5, 0.6 * ej)
                g_e = 0.85 * np.exp(-0.5 * ((t_grid - ed) / sig_e) ** 2)
                end_y = np.maximum(end_y, np.where(np.abs(t_grid - ed) <= 3.0 * sig_e, g_e, 0.0))
            continue

        # TIER1_BSB_GOLD (Peak v5.0.0 Pre-Onset Blind-Spot Closure; no 1.25x segue brake!)
        if ed + max(2.0, 0.75 * ej) < win_start_sec or max(0.0, st - max(6.0, 3.0 * max(1.0, sj))) > win_end_sec:
            continue
        if st < win_end_sec and ed > win_start_sec:
            has_seg_in_win = True

        sig_s = max(1.0, min(3.0, 0.6 * sj))
        sig_e = max(0.8, min(1.5, 0.5 * ej))
        post_pad = max(1.5, 0.5 * ej)
        sharp_onset = (nag >= 2) and (sj <= 2.0)

        if sharp_onset:
            ig_lo = max(0.0, st - max(1.2, 0.75 * sj))
            pre_neg_lo = max(0.0, st - 5.0)
            pre_neg_zone = (t_grid >= pre_neg_lo) & (t_grid < ig_lo)
            pre_neg_mask |= pre_neg_zone
            onset_hi = min(st + 2.5, ed - 0.5)
            pre_ig = (t_grid >= ig_lo) & (t_grid < st)
            onset_zone = (t_grid >= st) & (t_grid <= onset_hi)
            body_zone = (t_grid > onset_hi) & (t_grid < ed - 1.0)
            post_ig = (t_grid >= max(onset_hi, ed - 1.0)) & (t_grid <= ed + post_pad)
            onset_w = 2.50
        else:
            ig_lo = max(0.0, st - max(3.0, 0.9 * sj)) if sj <= 2.0 else max(0.0, st - min(6.0, 0.9 * sj))
            ambig_hi = min(st + min(max(1.0, 0.6 * sj), 0.30 * seg_dur), ed - 0.5)
            pre_ig = (t_grid >= ig_lo) & (t_grid < ambig_hi)
            onset_zone = np.zeros((T,), dtype=bool)
            body_zone = (t_grid >= ambig_hi) & (t_grid < ed - 1.0)
            post_ig = (t_grid >= max(ambig_hi, ed - 1.0)) & (t_grid <= ed + post_pad)
            onset_w = 1.0

        ig_mask |= (pre_ig | post_ig)
        if np.any(onset_zone):
            pos_mask |= onset_zone
            promo_y[onset_zone] = 1.0
            pos_w[onset_zone] = np.maximum(pos_w[onset_zone], onset_w)
            onset_seg_mask[onset_zone] = 1.0
        if np.any(body_zone):
            pos_mask |= body_zone
            promo_y[body_zone] = 1.0
            pos_w[body_zone] = np.maximum(pos_w[body_zone], 1.0)

        # Core target (for 5-8s short ads, shrink core_lo so core keeps >= 1-2 bins!)
        if seg_dur < 8.0:
            core_lo = st + min(1.5, 0.25 * seg_dur)
            core_hi = max(core_lo + 0.5, ed - min(1.0, 0.20 * seg_dur))
        else:
            core_lo = min(st + max(4.5, 1.2 * sj), st + 0.35 * seg_dur)
            core_hi = max(core_lo + 1.0, ed - max(1.5, 0.5 * ej))
        c_pre_ig = (t_grid >= max(0.0, st - max(3.0, 0.75 * sj))) & (t_grid < core_lo)
        c_zone = (t_grid >= core_lo) & (t_grid < core_hi)
        c_post_ig = (t_grid >= core_hi) & (t_grid <= ed + max(2.0, 0.75 * ej))
        c_ig_mask |= (c_pre_ig | c_post_ig)
        if np.any(c_zone):
            c_pos_mask |= c_zone
            core_y[c_zone] = 1.0
            c_pos_w[c_zone] = np.maximum(c_pos_w[c_zone], 1.0)

        # Start Gaussian: zero leftward bleed for sharp TIER1 (`nag >= 2 & sj <= 2.0`)
        if win_start_sec <= st < win_end_sec and sj <= 7.0:
            if sharp_onset:
                mu_lag = 0.0
                sig_l = 0.85 * sig_s
            else:
                mu_lag = 0.0 if (not train_mu_lag_shift) else (0.5 if sj <= 2.0 else 1.0)
                sig_l = 1.6 * sig_s
            st_peak = max(float(win_start_sec), st - mu_lag)
            sig_r = 0.85 * sig_s
            dt = t_grid - st_peak
            sig_side = np.where(dt < 0.0, sig_l, sig_r)
            peak_val = 1.0 if (nag >= 3 and sj <= 1.0) else 0.85
            g_st = peak_val * np.exp(-0.5 * (dt / sig_side) ** 2)
            in_supp = np.where(dt < 0.0, -dt <= 3.0 * sig_l, dt <= 3.0 * sig_r)
            start_y = np.maximum(start_y, np.where(in_supp, g_st, 0.0))
            sw_cur = 1.0 if sharp_onset else (0.5 if sj <= 4.0 else 0.25)
            best_start_w = max(best_start_w, sw_cur)

        # End Gaussian + dt_end regression (strictly nag >= 2 & ej <= 0.8)
        if win_start_sec <= ed < win_end_sec:
            has_end_in_win = True
            peak_e = 1.0 if (nag >= 2 and ej <= 0.8) else 0.85
            g_ed = peak_e * np.exp(-0.5 * ((t_grid - ed) / sig_e) ** 2)
            end_y = np.maximum(end_y, np.where(np.abs(t_grid - ed) <= 3.0 * sig_e, g_ed, 0.0))
            if nag >= 2 and ej <= 0.8:
                e_bin = int(np.clip(np.argmin(np.abs(t_grid - (ed + 1e-4))), 0, T - 1))
                bin_center = float(win_start_sec) + float(e_bin) + 0.5
                dt_end_y[e_bin] = float(np.clip(ed - bin_center, -0.5, 0.5))
                dt_end_w[e_bin] = 1.0

    # Zero-brake inter-segment gaps (<=20s between split multi-part ads)
    for idx in range(len(valid_segs) - 1):
        g_lo = valid_segs[idx][1]
        g_hi = valid_segs[idx + 1][0]
        if 0.0 < (g_hi - g_lo) <= 20.0:
            ig_mask |= (t_grid >= g_lo) & (t_grid <= g_hi)
            c_ig_mask |= (t_grid >= g_lo) & (t_grid <= g_hi)

    promo_w[:] = nw
    eff_pre_neg = pre_neg_mask & (~ig_mask) & (~pos_mask)
    promo_w[eff_pre_neg] = 0.75 * nw
    pre_onset_hinge_mask[eff_pre_neg] = 1.0
    promo_w[ig_mask & (~pos_mask)] = 0.0
    promo_w[pos_mask] = pos_w[pos_mask]

    core_w[:] = nw
    core_w[c_ig_mask & (~c_pos_mask)] = 0.0
    core_w[c_pos_mask] = c_pos_w[c_pos_mask]

    if supervision_tier == TIER2_DM_DOUBLE:
        if has_end_in_win:
            end_w[:] = 0.5
    else:
        near_any = np.zeros((T,), dtype=bool)
        for (st_a, ed_a, sj_a, ej_a, nag_a) in valid_segs:
            if nag_a >= 2 and sj_a <= 2.0:
                pre_a = max(1.2, 0.75 * sj_a)
            else:
                pre_a = max(3.0, 0.9 * sj_a) if sj_a <= 2.0 else min(6.0, 0.9 * sj_a)
            post_a = max(1.5, 0.5 * ej_a)
            near_any |= (t_grid >= max(0.0, st_a - pre_a - 5.0)) & (t_grid <= (ed_a + post_a + 5.0))
        if best_start_w > 0.0:
            start_w[:] = best_start_w
        elif has_seg_in_win:
            start_w[~near_any] = 0.25
        if has_end_in_win:
            end_w[:] = 1.0
        elif has_seg_in_win:
            end_w[~near_any] = 0.25

    # Explicit `sponsor_ignore` masking (0 weights, never flips video label!)
    for (i_lo, i_hi) in extra_ignores:
        im = (t_grid >= float(i_lo)) & (t_grid <= float(i_hi))
        sponsor_ignore_mask[im] = 1.0
        promo_w[im] = 0.0
        core_w[im] = 0.0
        start_w[im] = 0.0
        end_w[im] = 0.0
        dt_end_w[im] = 0.0
        pre_onset_hinge_mask[im] = 0.0

    for (h_lo, h_hi) in hn4_sp_segments:
        hn4_sp_mask[(t_grid >= float(h_lo)) & (t_grid <= float(h_hi))] = 1.0
    for (h_lo, h_hi) in hn4_int_segments:
        hn4_int_mask[(t_grid >= float(h_lo)) & (t_grid <= float(h_hi))] = 1.0

    onset_any_mask = (start_y >= 0.5).astype(np.float32) * (1.0 - sponsor_ignore_mask)
    return {
        "promo_y": promo_y,
        "promo_w": promo_w,
        "core_y": core_y,
        "core_w": core_w,
        "start_y": start_y,
        "start_w": start_w,
        "end_y": end_y,
        "end_w": end_w,
        "dt_end_y": dt_end_y,
        "dt_end_w": dt_end_w,
        "sponsor_ignore_mask": sponsor_ignore_mask,
        "hn4_sp_mask_1hz": hn4_sp_mask,
        "hn4_int_mask_1hz": hn4_int_mask,
        "onset_any_mask": onset_any_mask,
        "onset_seg_mask": onset_seg_mask,
        "pre_onset_hinge_mask": pre_onset_hinge_mask,
        "has_seg_in_win": has_seg_in_win,
        "has_end_in_win": has_end_in_win,
    }


build_video_targets_v500 = build_asymmetric_onset_targets_v500


def _self_test() -> Dict[str, Any]:
    assert crc32c(b"123456789") == 0xE3069283, "CRC32C check value failed!"
    assert len(FORBIDDEN_ONNX_OPS_V500) == 21
    assert len(BOOTABLE_FILE_ALLOWLIST_V500) == 18
    assert len(CBM_V5_14D) == 14
    assert CBM_V5_14D[4] == "PAGE_COMMERCE_LINK_OR_CM"
    assert CBM_V5_14D[5] == "PAGE_EXPLICIT_NO_AD_DISCLOSURE"
    assert len(STATIC_SHAPE_BUCKETS_V500) == 13

    # Wire struct roundtrips
    h = MgvzHeaderV5(toc_len=12345, toc_crc32c=crc32c(b"toc"), bundle_sha256_prefix=b"\xAA" * 16)
    assert MgvzHeaderV5.from_bytes(h.pack_bytes()).toc_len == 12345
    b = MgvzBlockDirEntryV5(100, 256, 42, 64, 16, 0, b"\x55" * 32)
    assert MgvzBlockDirEntryV5.from_bytes(b.pack_bytes()).hi_lo_pairs == 16
    assert MvzpHeaderV5.from_bytes(MvzpHeaderV5(1, 2, 1024, 3).pack_bytes()).n_ops == 3
    assert BindMapHeaderV5.from_bytes(BindMapHeaderV5(10, 512, 320, 9).pack_bytes()).n_entries == 10
    be = BindMapEntryV5(ext_off=512, ext_len=256, base_idx=1, lora_a_idx=2, lora_b_idx=3, scale_f32=2.0, blk=1, xform=XFORM_LORA_ADD_T)
    assert BindMapEntryV5.from_bytes(be.pack_bytes()).ext_off == 512
    assert BlindOuterContextV5.from_bytes(BlindOuterContextV5(has_no_ad_disclosure=1).pack_bytes()).has_no_ad_disclosure == 1
    assert BsbSegmentV5.from_bytes(BsbSegmentV5(10.0, 20.0, cat=1).pack_bytes()).cat == 1
    assert DanmakuClusterV5.from_bytes(DanmakuClusterV5(5.0, 18.0, n_unique_senders=3).pack_bytes()).n_unique_senders == 3
    assert CanonCfgV5.from_bytes(CanonCfgV5().pack_bytes()).canon_ver == 5
    assert CanonMeta9.from_bytes(CanonMeta9(spoof_any=1.0).pack_bytes()).spoof_any == 1.0
    assert ReplyMetaScrubbedV5.from_bytes(ReplyMetaScrubbedV5(local_idx=7, jump_link_class=1).pack_bytes()).local_idx == 7
    _crf_rt = Crf3ConfigV5.from_bytes(Crf3ConfigV5(thr=1.25, alpha_core=0.35, c_02=3.5, beta_sys2=0.2).pack_bytes())
    assert _crf_rt.version == 1 and abs(_crf_rt.thr - 1.25) < 1e-5 and abs(_crf_rt.alpha_core - 0.35) < 1e-5
    assert Crf3ConfigV5.from_dict(_crf_rt.to_dict()).c_02 == _crf_rt.c_02
    assert CalibBundleV5().cp_bonferroni_m == 1
    assert canonical_q3_template_key_v500("好赞 https://b23.tv/abc BV1xx411c7mD") == canonical_q3_template_key_v500("好赞  BV1yy411c7mE")
    assert len(canonical_q3_template_key_v500("test")) == 24
    assert IvapLutF32.from_bytes(IvapLutF32().pack_bytes()).knots_x.shape == (256,)
    assert DriftCanaryState8K.from_bytes(DriftCanaryState8K().pack_bytes()).fsm_state == 0

    # Zero-U4 check
    try:
        validate_no_u4_codec("u4")
    except ValueError:
        pass
    else:
        raise AssertionError("u4 should have been banned!")

    # Bench 23f pure-FP16 LN across std in {0.0, 1e-5..1e4}
    g = torch.ones((128,), dtype=torch.float16)
    torch.manual_seed(0)
    for std in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 100.0, 10000.0):
        x = (torch.randn((2, 4, 128), dtype=torch.float32) * std).to(torch.float16)
        y = fp16_safe_center_first_ln(x, g, eps=FP16_LN_EPS_TRUNK)
        assert torch.isfinite(y).all(), f"Non-finite FP16 LN at std={std}"

    # Soft-CTC 17-bucket RB-KL exactness & OOB safety (incl. 5376/5377 in legacy top16!)
    logits = torch.randn((2, 5, CTC_STUDENT_LOGITS), dtype=torch.float32)
    top14_ids = torch.randint(0, CTC_VOCAB, (2, 5, 14), dtype=torch.int32)
    b17 = torch.rand((2, 5, 17), dtype=torch.float32)
    b17[..., 15] = 0.1
    b17 = b17 / b17.sum(-1, keepdim=True)
    loss_kl = soft_ctc_rb_kl_fp32(logits, top14_ids, b17, torch.ones((2, 5)))
    assert torch.isfinite(loss_kl) and float(loss_kl) >= 0.0
    # Legacy top16 adapter containing 5376 & 5377 (must NOT crash!)
    t16_ids = torch.cat([top14_ids, torch.full((2, 5, 1), CTC_BLANK_IDX, dtype=torch.int32), torch.full((2, 5, 1), CTC_REM_IDX, dtype=torch.int32)], dim=-1)
    t16_p = torch.rand((2, 5, 16), dtype=torch.float32)
    t16_p = t16_p / (t16_p.sum(-1, keepdim=True) + 0.05)
    loss_kl_leg = compute_soft_ctc_rb_kl_fp32(logits, t16_ids, t16_p, ctc_tail_han=torch.full((2, 5), 0.05))
    assert torch.isfinite(loss_kl_leg) and float(loss_kl_leg) >= 0.0

    # Budget & allowlist self-check
    allow_res = validate_bootable_zip_allowlist(BOOTABLE_FILE_ALLOWLIST_V500)
    assert allow_res["ok"] and allow_res["n_files"] == 18
    bud = estimate_v500_bootable_budget(w8_params=40_000_000, w8_cout_params=700_000, w8_cout_rows=2000, fp16_params=16_720_000, bp2_saved_d9_mib=2.164)
    assert bud["passes_l32"] and bud["passes_boot_zip"] and bud["bp2_l32_credit_mib"] == 0.0

    # Onset target self-check (Peak v5.0.0 pre-onset blind-spot closure; no 1.25x segue brake!)
    assert build_video_targets_v500 is build_asymmetric_onset_targets_v500
    tgt = build_asymmetric_onset_targets_v500([(20.0, 35.0, 0.5, 0.5, 3), (45.0, 48.0, 0.5, 0.5, 3)], 0.0, 60)
    assert abs(float(tgt["promo_w"].max()) - 2.50) < 1e-5 and tgt["sponsor_ignore_mask"][46] == 1.0 and tgt["promo_w"][46] == 0.0
    assert float(tgt["promo_w"][10]) == 1.0  # no 1.25x segue brake!
    assert abs(float(tgt["promo_w"][16]) - 0.75) < 1e-5 and float(tgt["pre_onset_hinge_mask"][16]) == 1.0
    assert float(tgt["promo_w"][19]) == 0.0 and float(tgt["pre_onset_hinge_mask"][19]) == 0.0

    # MGVZ12-A v2.1 pack/unpack Mode A == Mode B + ZERO U4 + CRC32C tamper check
    torch.manual_seed(7)
    demo_sd = {
        "b0_r0.engram.weight": torch.randn((128, 32)) * 1e-6,  # exercises FP16_MIN_NORMAL clamp!
        "b1_text.blocks.0.q_proj.weight": torch.randn((64, 64)) * 0.02,
        "b2_aud.bias": torch.randn((64,)) * 0.05,
        "b4_vis.s2_to_s3.weight": torch.randn((64, 16, 2, 2)) * 0.03,
        "b5_sys2.gate.weight": torch.randn((32, 32)) * 0.02,
    }
    ov = {
        "b0_r0.engram.weight": "w8_cout",
        "b1_text.blocks.0.q_proj.weight": "w8",
        "b2_aud.bias": "f32_exact",
        "b4_vis.s2_to_s3.weight": "w8_cout",
        "b5_sys2.gate.weight": "fp16",
    }
    p_a = pack_mgvz12a_v21(demo_sd, codec_overrides=ov, plane_mode=MGVZ12A_PLANE_MODE_SPLIT_3PLANE)
    p_b = pack_mgvz12a_v21(demo_sd, codec_overrides=ov, plane_mode=MGVZ12A_PLANE_MODE_TILED_512K)
    assert p_a["spine_sha256"] == p_b["spine_sha256"], "Mode A vs Mode B spine_sha256 mismatch!"
    assert p_a["block234_sha256"] == p_b["block234_sha256"]
    meta_a, sd_a = unpack_mgvz12a_v21(p_a["blob"])
    meta_b, sd_b = unpack_mgvz12a_v21(p_b["blob"])
    assert meta_a["n_tensors"] == len(demo_sd) and meta_b["n_tensors"] == len(demo_sd)
    for k in demo_sd:
        assert torch.equal(sd_a[k], sd_b[k]), f"Mode A/B unpack mismatch on {k}"
    # Flip 1 bit in header -> must reject CRC32C!
    bad = bytearray(p_a["blob"])
    bad[10] ^= 0x01
    try:
        unpack_mgvz12a_v21(bytes(bad))
    except ValueError:
        pass
    else:
        raise AssertionError("Corrupted header CRC32C was not rejected!")

    # Config presets + Wave P1-A checks (LoRA -> Block 3 & FP16, CTC_SPECIAL_PREFIX_LEN=8)
    assert CTC_SPECIAL_PREFIX_LEN == 8
    assert infer_block_id("b1_text.blocks.6.q_proj.weight") == 1
    assert infer_block_id("b1_text.blocks.6.q_proj.lora_a") == 3
    assert infer_block_id("b1_text.blocks.6.q_proj.lora_b") == 3
    assert infer_block_id("b5_sys2.layers.0.proj.lora_a") == 3
    _dm = nn.Module()
    _dm.register_parameter("lora_a", nn.Parameter(torch.zeros((4, 16))))
    _dm.register_parameter("lora_b", nn.Parameter(torch.zeros((16, 4))))
    _root = nn.Module()
    _root.add_module("b1_text", _dm)
    _plans = build_v500_opt2_lardo_plans(_root)
    assert _plans["opt2_b6m_9m"]["codec_overrides"]["b1_text.lora_a"] == "fp16"
    assert _plans["opt2_b6m_9m"]["codec_overrides"]["b1_text.lora_b"] == "fp16"
    assert V500OmniConfig.opt2_full().dim == 384
    assert V500OmniConfig.smoke_d64().tensorleap_mode == "off"
    assert V500OmniConfig.smoke_d64()._tensorleap_mode == "off"
    return {
        "ok": True,
        "crc32c_rfc3720": "0xE3069283",
        "budget_sample": bud,
        "mgvz12a_v21": {"raw_bytes": p_a["raw_bytes"], "toc_bytes": p_a["toc_bytes"], "n_tensors": p_a["n_tensors"], "mode_ab_sha_equal": True},
        "rb_kl": float(loss_kl),
        "rb_kl_legacy": float(loss_kl_leg),
    }


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.parse_args()
    print(json.dumps(_self_test(), indent=2))
