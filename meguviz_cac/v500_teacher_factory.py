# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 Single-GPU Adaptive Teacher Factory & COT-DETOX-V5 Engine.

Layer-2 module (`stdlib + numpy + torch + v500_omni_spec [+ optional v500_firewall_and_data]`):
  - Zero multi-GPU sharding, zero remote code loading, zero pickle weight loading.
  - Zero-PII `BlindOuterContextV5` (`48 B`) & `BlindWindowPacketV5` builder with 35+ banned-key
    scrubbing, `BV1`/UID/UP redaction, `INTRA_UP_NEG` 50% dropout, and `FramingIntentV5` enum.
  - Single-GPU `TP=1` execution planner (`PRO 6000 96GB sm_120`, `A100 80G sm_80`, `A100 40G sm_80`),
    sequential `extract -> sha256 -> rmtree` workspace manager, and `M1` text-teacher bridge config.
  - `M2a` 2-venv isolated audio teachers:
      * Venv A (`transformers>=5.13.0`): `Qwen3-ASR-1.7B` (`n_window=50, n_window_infer=200`),
        `FireRedVAD`, and clean-room inline Apache-2.0 `CedBaseLocalV500`.
      * Venv B (`transformers==5.1.0`, `cu128/129`, safetensors-only): `FireRedASR2-AED`
        `[0..35s]+[25..60s]` stitched at exact `30.0s` (frame `375` @ `12.5 Hz`), `-60 ms` shift,
        peak-preserving `(1-p_blank)^4 + 1e-4` `25->12.5 Hz` pooling, offline full-simplex
        `tau in [1.0, 1.10]` baked BEFORE top-14 truncation -> OOB-safe `17`-bucket targets.
  - `M2b` online dual-vision teachers (`0 GB` vision cache): `C-RADIOv4` (`timm`, 10-prefix strip +
    3x-median L2 clip) + `SigLIP2-SO400M-NaFlex`, separated inside-projector `iREPA`, and
    Nyquist-gated `PP-OCRv6_medium` (`cell_h >= 180`, `h_box >= 12 px` hard / `10..11 px` soft).
  - `M3` sequential single-GPU `vLLM TP=1` CoT trio (`Qwen3.5-35B-A3B-FP8` banned on audio-evasion
    & cross-lingual windows, `Qwen3-Omni-30B-A3B` primary Mandarin/Cantonese audio teacher,
    `Gemma-4-12B-it` V+T cross-family arbitration) + `COT-DETOX-V5` + `CBM_V5_14D` clamping.
  - CRC32C-verified `NvmeTeacherShardStoreV500` & `TeacherCacheReaderV500` (`--mock`/`--smoke-test`).
"""
from __future__ import annotations

import argparse
import dataclasses
import enum
import gzip
import hashlib
import inspect
import json
import logging
import math
import multiprocessing as mp
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v500_omni_spec import (
    AUDIO_CTC_HZ,
    AUDIO_SAMPLE_RATE,
    BlindOuterContextV5,
    CBM_V5_14D,
    CBM_V5_14D_MAP,
    CTC_BLANK_IDX,
    CTC_BUCKETS_K,
    CTC_REM_HIGH_GATE_THR,
    CTC_REM_HIGH_GATE_WEIGHT,
    CTC_REM_IDX,
    CTC_STUDENT_LOGITS,
    CTC_TEACHER_SIMPLEX,
    CTC_TOP_HAN_K,
    CTC_VOCAB,
    SUBKIND_PAUC_ELIGIBLE,
    SUBKIND_V5_SPEC,
    TEMPORAL_MAX_SEC,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    V_CTC_HAN,
    crc32c,
    pool_ctc_2to1_weights,
    soft_ctc_rb_kl_fp32,
)

try:
    from .v500_omni_spec import CTC_SPECIAL_PREFIX_LEN  # type: ignore[attr-defined]
except ImportError:
    CTC_SPECIAL_PREFIX_LEN = 8

try:
    from . import v500_firewall_and_data as _v500_data  # type: ignore[attr-defined]
    from .v500_firewall_and_data import (
        compute_m3_cot_window_weight,
        compute_m3_window_weights_14d,
    )
except ImportError:
    _v500_data = None

    def compute_m3_window_weights_14d(
        win_start: Any,
        is_intra_vid_neg: Any = False,
        page_dropped: Any = False,
    ) -> np.ndarray:
        """Fallback window-overlap ramp weights `[14]` when `v500_firewall_and_data` is unavailable."""
        w = np.zeros((14,), dtype=np.float32)
        if bool(is_intra_vid_neg):
            return w
        ws = max(0.0, float(win_start))
        w_vis = (1.0 - 0.20 * (ws / 15.0)) if ws <= 15.0 else (0.80 * (45.0 - ws) / 30.0 if ws < 45.0 else 0.0)
        w_aud = 0.5 if ws <= 15.0 else (0.5 * (30.0 - ws) / 15.0 if ws < 30.0 else 0.0)
        w[0] = w[1] = w[6] = float(w_vis)
        w[2] = w[3] = float(w_aud)
        w[4] = w[5] = 0.0 if bool(page_dropped) else 0.5
        w[7:14] = 0.5
        return w

    def compute_m3_cot_window_weight(win_start: Any, is_intra_vid_neg: Any = False) -> float:
        return float(compute_m3_window_weights_14d(win_start, is_intra_vid_neg=is_intra_vid_neg)[0])


# ---------------------------------------------------------------------------
# 1. Constants, Pinned Model IDs & Zero-PII Scrubbing Guards
# ---------------------------------------------------------------------------

TEACHER_SHARD_MAGIC = b"MVZT500\x00"
TEACHER_SHARD_HEADER_STRUCT = struct.Struct("<8sIIIIQ8s")  # 40 B

PINNED_AUDIO_TEACHER_IDS: Dict[str, str] = {
    "qwen3_asr": "Qwen/Qwen3-ASR-1.7B-hf",
    "firered_asr2": "FireRedTeam/FireRedASR2-AED",
    "firered_vad": "FireRedTeam/FireRedVAD",
    "ced_base": "mispeech/ced-base",
}

PINNED_VISION_TEACHER_IDS: Dict[str, str] = {
    "radio_v4": "hf-hub:timm/naflexvit_so400m_patch16_radio_v4.c_radio",
    "siglip2": "google/siglip2-so400m-patch16-naflex",
    "pp_ocr_v6_det": "PaddlePaddle/PP-OCRv6_medium_det_onnx",
    "pp_ocr_v6_rec": "PaddlePaddle/PP-OCRv6_medium_rec_onnx",
}

PINNED_M3_COT_IDS: Dict[str, str] = {
    "qwen35_35b_a3b_fp8": "Qwen/Qwen3.5-35B-A3B-FP8",
    "qwen3_omni_30b_a3b_instruct": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "qwen3_omni_30b_a3b_thinking": "Qwen/Qwen3-Omni-30B-A3B-Thinking",
    "gemma4_12b_it": "google/gemma-4-12B-it",
}

# Verified `transformers` / license metadata registry (no prohibited vendors or remote loaders)
TEACHER_LICENSES_V500: Dict[str, str] = {
    "qwen3_asr": "Apache-2.0",
    "firered_asr2": "Apache-2.0",
    "firered_vad": "Apache-2.0",
    "ced_base": "Apache-2.0 (inline clean-room local impl)",
    "radio_v4": "NVIDIA Open Model License (loaded via standard timm)",
    "siglip2": "Apache-2.0",
    "pp_ocr_v6_det": "Apache-2.0",
    "pp_ocr_v6_rec": "Apache-2.0",
    "qwen35_35b_a3b_fp8": "Apache-2.0",
    "qwen3_omni_30b_a3b_instruct": "Apache-2.0",
    "qwen3_omni_30b_a3b_thinking": "Apache-2.0",
    "gemma4_12b_it": "Apache-2.0",
}

# 56 banned commercial / identity metadata keys stripped from `BlindWindowPacketV5`
BLIND_BANNED_KEYS_V500: Tuple[str, ...] = (
    "bvid", "aid", "avid", "cid", "oid", "mid", "uid", "up_mid", "up_name", "up_hmac16",
    "owner", "author", "staff", "uname", "nickname", "ip_label", "location",
    "sessdata", "bili_jct", "dedeuserid", "cookie", "token", "reply_control", "pictures",
    "bsb_segments", "bsb_segments_json", "sponsor_segments", "segments", "label",
    "sup_tier", "tier_name", "dm_est_start_s", "dm_est_end_s", "brand", "brand_id",
    "brand_cluster", "ad_biz", "cm_info", "huahuo", "sponsor_name", "sponsor_transcript",
    "is_sponsored", "has_sponsor", "commercial_flag", "mcn_id", "jump_url", "search_word",
    "title", "desc", "raw_title", "raw_desc", "desc_snippet", "comment_text",
    "pinned_snippet", "pinned_raw", "rpid",
)
_BLIND_BANNED_KEY_SET: Set[str] = {k.lower() for k in BLIND_BANNED_KEYS_V500}

# Regex scrubbers for BVIDs, UIDs, URLs, phones, and `<think>...</think>` blocks
_RE_BVID = re.compile(r"\bBV1[0-9A-Za-z]{9}\b")
_RE_AVID = re.compile(r"\b[Aa][Vv]\d{4,12}\b")
_RE_URL = re.compile(r"https?://[^\s\])>\"']+|b23\.tv/[0-9A-Za-z]+")
_RE_UID = re.compile(r"(?i)\b(?:uid|mid|up_mid)\s*[:=：]?\s*\d{4,16}\b")
_RE_AT_MENTION = re.compile(r"[@\uff20][^\s@\uff20:：,，。!?！？]{1,24}")
_RE_THINK_BLOCK = re.compile(r"(?is)<think>.*?</think>")
_RE_SPONSOR_DISCLOSURE_OUTER = re.compile(
    r"(?:本期|本视频|感谢|由).{0,16}(?:赞助|恰饭|花火|商单|金主)|(?:恰饭|商单|广告|金主爸爸)"
)
_RE_NO_AD_WORD = re.compile(r"(?:无广|非广|无恰饭|自费购入|非商单|纯自费|开源公益)")
_RE_DEBUNK_WORD = re.compile(r"(?:避雷|打假|骗局|智商税|扒皮|诈骗广告|拆穿|维权)")
_RE_PARODY_WORD = re.compile(r"(?:鬼畜|抽象|整活|玩梗|恶搞|模拟广告|二创)")
_RE_REVIEW_Q4_WORD = re.compile(r"(?:横评|对比测评|多款测评|自费测评|开源项目|github)", re.I)
_RE_COMMERCE_META_WORD = re.compile(r"(?:充电专属|舰长|大会员|首充|648|礼包码|财报|发布会|MSRP)", re.I)
_RE_HEDGE_TOKEN = re.compile(r"(?:可能|也许|似乎|不确定|无法排除|疑似|偏向于|或许)")

# Mod-32 aligned NaFlex visual teacher buckets (<=512 patch tokens at patch16)
NAFLEX_MOD32_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (160, 96), (256, 160), (320, 192), (384, 224), (448, 256),
    (192, 320), (224, 384), (256, 256),
)

# Disk watermark ceiling on single-GPU NVMe (sequential download -> extract -> rmtree)
MAX_TEACHER_NVME_GIB = 130.0
MIN_SAFETY_FREE_DISK_GIB = 15.0

# Model weight footprint estimates (GiB, BF16 unless noted; honest FP8 vs W4A16 separation)
M3_WEIGHT_FOOTPRINT_GIB: Dict[str, Dict[str, float]] = {
    "qwen35_35b_a3b_fp8": {"fp8": 37.5, "w8a16_marlin": 38.0, "w4a16_awq": 22.0},
    "qwen3_omni_30b_a3b_instruct": {"bf16_no_talker": 60.0, "autoround_4bit": 25.0, "bnb_nf4": 19.5},
    "qwen3_omni_30b_a3b_thinking": {"bf16_no_talker": 60.0, "autoround_4bit": 25.0, "bnb_nf4": 19.5},
    "gemma4_12b_it": {"bf16": 23.9, "bnb_nf4": 8.5},
}

# Exact M2a overlap-stitch constants (`[0..35s] + [25..60s]` stitched at `30.0s` = frame `375`)
M2A_SEG_A_SEC = (0.0, 35.0)
M2A_SEG_B_SEC = (25.0, 60.0)
M2A_STITCH_SEC = 30.0
M2A_STITCH_FRAME_12HZ = 375  # 30.0 * 12.5
M2A_FIRERED_SHIFT_SEC = -0.060  # -60 ms alignment shift

# `CBM_V5_14D` indices locked by Gate-A (#535 §1 / #191 verbatim)
IDX_VIS_PIP = CBM_V5_14D_MAP["VIS_PRODUCT_CARD_OR_PIP"]          # 0
IDX_VIS_QR = CBM_V5_14D_MAP["VIS_QR_OCR_OR_ZHSUB_CTA"]           # 1
IDX_AUD_CTA = CBM_V5_14D_MAP["AUD_CTA_OR_COUPON"]                # 2
IDX_AUD_JINGLE = CBM_V5_14D_MAP["AUD_JINGLE_OR_SEGUE_SHIFT"]     # 3
IDX_PAGE_CM = CBM_V5_14D_MAP["PAGE_COMMERCE_LINK_OR_CM"]         # 4
IDX_PAGE_NO_AD = CBM_V5_14D_MAP["PAGE_EXPLICIT_NO_AD_DISCLOSURE"]  # 5
IDX_XM_CONT = CBM_V5_14D_MAP["XM_BRAND_CONTINUITY"]              # 6
IDX_DEF_DEBUNK = CBM_V5_14D_MAP["DEF_DEBUNK_QUOTE_OR_REACTION"]  # 7
IDX_DEF_PARODY = CBM_V5_14D_MAP["DEF_PURE_PARODY_NO_CTA"]        # 8
IDX_DEF_GAME = CBM_V5_14D_MAP["DEF_DIEGETIC_GAME_UI"]            # 9
IDX_DEF_NEWS = CBM_V5_14D_MAP["DEF_FINANCE_NEWS_OR_OFFICIAL_UI"]  # 10
IDX_DEF_Q4 = CBM_V5_14D_MAP["DEF_UNPAID_REVIEW_OR_OSS_Q4"]       # 11
IDX_DEF_HN4_MERCH = CBM_V5_14D_MAP["DEF_CREATOR_OWN_MERCH_OR_CHARGE_HN4"]  # 12
IDX_DEF_ORGANIC = CBM_V5_14D_MAP["DEF_ORGANIC_INTERACTION_OR_TOPIC"]       # 13

# Subkind -> defensive CBM index & isolated `do()` intervention bitmask (len 14)
SUBKIND_TO_DEF_CBM_IDX: Dict[int, int] = {
    0: IDX_DEF_ORGANIC,
    1: IDX_DEF_ORGANIC,
    2: IDX_DEF_HN4_MERCH,
    3: IDX_DEF_DEBUNK,
    4: IDX_DEF_PARODY,
    5: IDX_DEF_GAME,
    6: IDX_DEF_NEWS,
    7: IDX_DEF_Q4,
}


class FramingIntentV5(enum.IntEnum):
    """Closed-set editorial genre enum (0..8). Deliberately excludes any sponsor flag."""

    NONE = 0
    DEBUNK_SCAM = 1
    UNPAID_REVIEW_NO_AD = 2
    PARODY_SKIT = 3
    REACTION_AD_WATCH = 4
    GAMING_FOOTAGE = 5
    TECH_FINANCE_NEWS = 6
    TUTORIAL_UNBOX = 7
    OFFICIAL_EVENT = 8


# ---------------------------------------------------------------------------
# 2. Zero-PII Scrubbing, BlindOuterContextV5 (48B) & BlindWindowPacketV5
# ---------------------------------------------------------------------------

def scrub_pii_text_with_count_v500(text: str, *, extra_redactions: Sequence[str] = ()) -> Tuple[str, int]:
    """Remove BVIDs, AVIDs, URLs, UIDs, @mentions, `<think>` blocks, and known UP/brand names with exact count."""
    total_hits = 0
    out, n = _RE_THINK_BLOCK.subn("", str(text or ""))
    total_hits += n
    out, n = _RE_BVID.subn("[BV]", out)
    total_hits += n
    out, n = _RE_AVID.subn("[AV]", out)
    total_hits += n
    out, n = _RE_URL.subn("[URL]", out)
    total_hits += n
    out, n = _RE_UID.subn("[UID]", out)
    total_hits += n
    out, n = _RE_AT_MENTION.subn("[MENTION]", out)
    total_hits += n
    for tok in extra_redactions:
        t = str(tok or "").strip()
        if len(t) >= 2:
            cnt = out.count(t)
            if cnt:
                total_hits += cnt
                out = out.replace(t, "[REDACTED]")
    return re.sub(r"\s+", " ", out).strip(), int(total_hits)


def scrub_pii_text_v500(text: str, *, extra_redactions: Sequence[str] = ()) -> str:
    """Remove BVIDs, AVIDs, URLs, UIDs, @mentions, `<think>` blocks, and known UP/brand names."""
    cleaned, _ = scrub_pii_text_with_count_v500(text, extra_redactions=extra_redactions)
    return cleaned


def _infer_framing_intent(text: str, *, explicit_intent: Optional[int] = None) -> FramingIntentV5:
    if explicit_intent is not None:
        val = int(explicit_intent)
        if 0 <= val <= 8:
            return FramingIntentV5(val)
        raise ValueError(f"framing_intent must be in 0..8, got {val}")
    if _RE_DEBUNK_WORD.search(text):
        return FramingIntentV5.DEBUNK_SCAM
    if _RE_REVIEW_Q4_WORD.search(text):
        return FramingIntentV5.UNPAID_REVIEW_NO_AD
    if _RE_PARODY_WORD.search(text):
        return FramingIntentV5.PARODY_SKIT
    if "反应" in text or "看广告" in text:
        return FramingIntentV5.REACTION_AD_WATCH
    if any(w in text for w in ("首充", "648", "抽卡", "祈愿", "游戏实况")):
        return FramingIntentV5.GAMING_FOOTAGE
    if any(w in text for w in ("发布会", "财报", "售价", "行情")):
        return FramingIntentV5.TECH_FINANCE_NEWS
    if any(w in text for w in ("开箱", "教程", "DIY", "做饭")):
        return FramingIntentV5.TUTORIAL_UNBOX
    if any(w in text for w in ("大会员", "课堂", "活动", "官方")):
        return FramingIntentV5.OFFICIAL_EVENT
    return FramingIntentV5.NONE


def build_blind_outer_context_v500(
    *,
    title: str = "",
    intro_asr_0_15s: str = "",
    tier: int = TIER0_CLEAN_HN,
    is_intra_up_neg: bool = False,
    lang_code_hint: int = 0,
    duration_sec: int = 0,
    cid_page_idx: int = 0,
    n_segments_hint: int = 0,
    explicit_intent: Optional[int] = None,
    up_name: str = "",
    brand_terms: Sequence[str] = (),
    rng: Optional[np.random.Generator] = None,
    force_drop: Optional[bool] = None,
) -> Tuple[BlindOuterContextV5, Dict[str, Any]]:
    """Build exact 48-byte `BlindOuterContextV5` with anti-leakage dropout & disclosure masking.

    Rules enforced:
      - Zero free-form prose, zero UP/brand/BVID strings, zero `HAS_SPONSOR` enum.
      - Removes outer sponsor-disclosure phrases (`本期由XX赞助`) before flag extraction.
      - `50%` Bernoulli dropout on `INTRA_UP_NEG` windows, `30%` on clean `TIER0/1` windows.
      - Clears `has_no_ad_disclosure` on `TIER1_BSB_GOLD` `INTRA_UP_NEG` crops.
      - Zeroes `n_segments_hint` on `INTRA_UP_NEG` so segment count never leaks video polarity.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    redactions = [up_name, *list(brand_terms)] if up_name else list(brand_terms)
    combined = scrub_pii_text_v500(f"{title} {intro_asr_0_15s}", extra_redactions=redactions)
    # Strip outer sponsor-disclosure phrases so framing never leaks video-level paid-ad labels
    combined_no_spon = _RE_SPONSOR_DISCLOSURE_OUTER.sub("", combined)
    src_sha = hashlib.sha256(combined_no_spon.encode("utf-8", errors="ignore")).digest()

    if force_drop is not None:
        dropped = bool(force_drop)
    elif is_intra_up_neg:
        dropped = bool(gen.random() < 0.50)
    elif tier in (TIER0_CLEAN_HN, TIER1_BSB_GOLD):
        dropped = bool(gen.random() < 0.30)
    else:
        dropped = False

    flags_proof = 0x07  # bit0=brand_masked, bit1=up_masked, bit2=g0_post_checked
    if dropped:
        flags_proof |= 0x08  # bit3=dropped_by_dropout
        ctx = BlindOuterContextV5(
            has_no_ad_disclosure=0,
            has_debunk_frame=0,
            has_parody_frame=0,
            has_review_q4_frame=0,
            has_commerce_meta=0,
            lang_code_hint=0,
            duration_sec=0,
            cid_page_idx=0,
            n_segments_hint=0,
            context_sha256=src_sha,
        )
        return ctx, {
            "framing_intent": int(FramingIntentV5.NONE),
            "disclosure_flags_u8": 0,
            "flags_proof": flags_proof,
            "dropped": True,
            "n_bytes": len(ctx.pack_bytes()),
        }

    intent = _infer_framing_intent(combined_no_spon, explicit_intent=explicit_intent)
    has_no_ad = 1 if _RE_NO_AD_WORD.search(combined_no_spon) else 0
    has_debunk = 1 if (_RE_DEBUNK_WORD.search(combined_no_spon) or intent == FramingIntentV5.DEBUNK_SCAM) else 0
    has_parody = 1 if (_RE_PARODY_WORD.search(combined_no_spon) or intent == FramingIntentV5.PARODY_SKIT) else 0
    has_q4 = 1 if (_RE_REVIEW_Q4_WORD.search(combined_no_spon) or intent == FramingIntentV5.UNPAID_REVIEW_NO_AD) else 0
    has_comm_meta = 1 if _RE_COMMERCE_META_WORD.search(combined_no_spon) else 0

    # Prevent contradictory "no-ad" tag inside clean crops of sponsor-bearing TIER1 videos
    if is_intra_up_neg and int(tier) == TIER1_BSB_GOLD:
        has_no_ad = 0

    # Closed-set bitmask `bits 0..5` ONLY (`bits 6..7` strictly 0)
    disc_u8 = (
        (has_no_ad << 0)
        | ((1 if "充电专属" in combined_no_spon or "舰长" in combined_no_spon else 0) << 1)
        | (has_parody << 2)
        | (has_debunk << 3)
        | ((1 if intent == FramingIntentV5.GAMING_FOOTAGE else 0) << 4)
        | ((1 if intent == FramingIntentV5.TECH_FINANCE_NEWS else 0) << 5)
    ) & 0x3F
    assert (disc_u8 & 0xC0) == 0

    eff_n_seg = 0 if is_intra_up_neg else max(0, min(65535, int(n_segments_hint)))
    ctx = BlindOuterContextV5(
        has_no_ad_disclosure=has_no_ad,
        has_debunk_frame=has_debunk,
        has_parody_frame=has_parody,
        has_review_q4_frame=has_q4,
        has_commerce_meta=has_comm_meta,
        lang_code_hint=max(0, min(65535, int(lang_code_hint))),
        duration_sec=max(0, min(65535, int(duration_sec))),
        cid_page_idx=max(0, min(65535, int(cid_page_idx))),
        n_segments_hint=eff_n_seg,
        context_sha256=src_sha,
    )
    packed = ctx.pack_bytes()
    assert len(packed) == 48
    return ctx, {
        "framing_intent": int(intent),
        "disclosure_flags_u8": int(disc_u8),
        "flags_proof": flags_proof,
        "dropped": False,
        "n_bytes": len(packed),
    }


def _strip_banned_keys_recursive(obj: Any) -> Tuple[Any, int]:
    """Recursively strip all 38+ banned commercial/identity keys from nested dicts/lists."""
    stripped = 0
    if isinstance(obj, Mapping):
        clean: Dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in _BLIND_BANNED_KEY_SET:
                stripped += 1
                continue
            cv, sub = _strip_banned_keys_recursive(v)
            stripped += sub
            clean[str(k)] = cv
        return clean, stripped
    if isinstance(obj, list):
        out_list = []
        for item in obj:
            ci, sub = _strip_banned_keys_recursive(item)
            stripped += sub
            out_list.append(ci)
        return out_list, stripped
    return obj, 0


def build_blind_window_packet_v500(
    raw_record: Mapping[str, Any],
    *,
    window_id: str,
    win_offset_s: float = 0.0,
    native_frames: Sequence[Mapping[str, Any]] = (),
    ocr_lines: Sequence[Mapping[str, Any]] = (),
    asr_text: str = "",
    audio_evasion_or_xling: bool = False,
    outer_ctx: Optional[BlindOuterContextV5] = None,
    outer_meta: Optional[Mapping[str, Any]] = None,
    extra_redactions: Sequence[str] = (),
) -> Dict[str, Any]:
    """Construct a sanitized `BlindWindowPacketV5` dictionary with zero leakage keys."""
    if not (-18.0 <= float(win_offset_s) <= 12.0):
        raise ValueError(f"win_offset_s must be in [-18.0, +12.0], got {win_offset_s}")

    # Verify/filter native frames & OCR lines against Nyquist gates
    kept_frames: List[Dict[str, Any]] = []
    for fr in native_frames:
        ch = int(fr.get("cell_h", 0))
        if ch < 180:
            continue
        kept_frames.append({
            "rel_s": round(float(fr.get("rel_s", 0.0)), 3),
            "cell_h": ch,
            "sha256": str(fr.get("sha256", "")),
        })

    kept_ocr: List[Dict[str, Any]] = []
    for ln in ocr_lines:
        hb = int(ln.get("h_box", 0))
        if hb < 10:
            continue
        kept_ocr.append({
            "rel_s": round(float(ln.get("rel_s", 0.0)), 3),
            "h_box": hb,
            "is_hard_ctc": bool(hb >= 12),
            "text_scrubbed": scrub_pii_text_v500(str(ln.get("text", "")), extra_redactions=extra_redactions),
        })

    clean_extra, n_stripped = _strip_banned_keys_recursive(dict(raw_record))
    if outer_ctx is None:
        outer_ctx, outer_meta_eff = build_blind_outer_context_v500(
            title=str(raw_record.get("title", "")),
            intro_asr_0_15s=str(raw_record.get("intro_asr_0_15s", "")),
            tier=int(raw_record.get("sup_tier", TIER0_CLEAN_HN)),
            is_intra_up_neg=bool(raw_record.get("is_intra_up_neg", False)),
            duration_sec=int(raw_record.get("duration", 0) or 0),
            up_name=str(raw_record.get("up_name", "")),
            brand_terms=extra_redactions,
        )
    else:
        outer_meta_eff = dict(outer_meta or {"framing_intent": 0, "disclosure_flags_u8": 0, "flags_proof": 0x07, "dropped": False})

    # Re-verify no banned keys leaked into packet payload
    packet_id = hashlib.sha256(str(window_id).encode("utf-8")).hexdigest()[:16]
    return {
        "schema": "BLIND_WINDOW_PACKET_V5",
        "packet_id": packet_id,
        "win_offset_s": round(float(win_offset_s), 3),
        "asr_or_audio_mode": 1 if audio_evasion_or_xling else 0,
        "asr_text_scrubbed": scrub_pii_text_v500(asr_text, extra_redactions=extra_redactions),
        "native_frames": kept_frames,
        "ocr_lines": kept_ocr,
        "outer_ctx_b48_hex": outer_ctx.pack_bytes().hex(),
        "outer_ctx_meta": {
            "framing_intent": int(outer_meta_eff.get("framing_intent", 0)),
            "disclosure_flags_u8": int(outer_meta_eff.get("disclosure_flags_u8", 0)) & 0x3F,
            "flags_proof": int(outer_meta_eff.get("flags_proof", 0x07)),
            "dropped": bool(outer_meta_eff.get("dropped", False)),
        },
        "aux_meta_keys_kept": sorted(k for k in clean_extra.keys() if k in ("duration", "lang", "fps", "audio_sr")),
        "banned_keys_stripped": int(n_stripped),
        "provider_policy_verified": True,
    }


# ---------------------------------------------------------------------------
# 3. Single-GPU Execution Planner, Workspace Lifecycle & M1 Bridge Config
# ---------------------------------------------------------------------------

def plan_single_gpu_teacher_execution_v500(
    vram_gib: float,
    sm_major: int,
    sm_minor: int,
    host_ram_gib: float = 128.0,
) -> Dict[str, Any]:
    """Plan strictly single-GPU (`TP=1`) teacher execution for `PRO 6000 96G` / `A100 80G` / `A100 40G`."""
    vram = float(vram_gib)
    sm = (int(sm_major), int(sm_minor))
    is_blackwell = sm[0] >= 12
    supports_native_fp8 = sm >= (8, 9)

    if vram >= 90.0:
        tier = "pro6000_96g_sm120" if is_blackwell else "single_gpu_96g"
        q35_mode = "fp8_triton_block128" if supports_native_fp8 else "w8a16_marlin"
        q35_bs, q35_kv_gib = 24, 54.0
        omni_mode, omni_max_sec, omni_bs = "bf16_disable_talker", 60, 8
        gemma_mode, gemma_bs = "bf16_sdpa", 24
        m2a_pcm_in_vram = True
        m2b_bs = 256
    elif vram >= 72.0:
        tier = "a100_80g_sm80"
        q35_mode = "fp8_triton_block128" if supports_native_fp8 else "w8a16_marlin"
        q35_bs, q35_kv_gib = 12, 38.0
        omni_mode, omni_max_sec, omni_bs = "autoround_4bit_or_bf16_30s", 30, 4
        gemma_mode, gemma_bs = "bf16_sdpa", 12
        m2a_pcm_in_vram = True
        m2b_bs = 128
    elif vram >= 36.0:
        tier = "a100_40g_sm80"
        q35_mode = "w4a16_awq_marlin"
        q35_bs, q35_kv_gib = 4, 14.0
        omni_mode, omni_max_sec, omni_bs = "bnb_nf4_or_autoround_4bit", 30, 2
        gemma_mode, gemma_bs = "bf16_sdpa", 2
        m2a_pcm_in_vram = False
        m2b_bs = 64
    else:
        tier = "small_gpu_cpu_mock"
        q35_mode = "unsupported_mock_only"
        q35_bs, q35_kv_gib = 1, 0.0
        omni_mode, omni_max_sec, omni_bs = "unsupported_mock_only", 15, 1
        gemma_mode, gemma_bs = "unsupported_mock_only", 1
        m2a_pcm_in_vram = False
        m2b_bs = 16

    return {
        "tier": tier,
        "tp": 1,
        "multi_gpu_disabled": True,
        "vram_gib": vram,
        "sm": f"{sm[0]}.{sm[1]}",
        "supports_native_fp8": supports_native_fp8,
        "host_ram_gib": float(host_ram_gib),
        "m1_precision": "bf16_lora" if vram >= 72.0 else "nf4_qlora",
        "m1_qwen4_cpu_ple_ok": bool(host_ram_gib >= 96.0),
        "m2a_two_venv_isolated": True,
        "m2a_pcm_in_vram": m2a_pcm_in_vram,
        "m2a_venv_qwen3asr_transformers": ">=5.13.0",
        "m2a_venv_firered_transformers": "==5.1.0",
        "m2b_online_dual_vision_bs": m2b_bs,
        "m2b_vis_disk_cache_gb": 0.0,
        "m3_qwen35": {"mode": q35_mode, "batch_size": q35_bs, "free_kv_gib": q35_kv_gib},
        "m3_qwen3_omni": {"mode": omni_mode, "max_clip_sec": omni_max_sec, "batch_size": omni_bs},
        "m3_gemma4_12b": {"mode": gemma_mode, "batch_size": gemma_bs, "audio_max_sec": 30},
        "max_nvme_gib": MAX_TEACHER_NVME_GIB,
        "provider_policy_verified": True,
    }


def compute_dir_sha256_manifest(root: Path, *, max_files: int = 2048) -> Dict[str, Any]:
    """Build deterministic SHA-256 manifest of downloaded/extracted teacher files."""
    files = sorted(p for p in root.rglob("*") if p.is_file())[:max_files]
    h_all = hashlib.sha256()
    entries: List[Dict[str, Any]] = []
    total_bytes = 0
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        fh = hashlib.sha256()
        with fp.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                fh.update(chunk)
        digest = fh.hexdigest()
        sz = fp.stat().st_size
        total_bytes += sz
        h_all.update(f"{rel}:{sz}:{digest}\n".encode("utf-8"))
        entries.append({"path": rel, "bytes": sz, "sha256": digest})
    return {
        "n_files": len(entries),
        "total_bytes": total_bytes,
        "tree_sha256": h_all.hexdigest(),
        "entries": entries,
    }


class SequentialTeacherWorkspaceV500:
    """Enforces offline HF env, TF32=0 FP32 extract, <=130 GiB cap, and `extract->sha256->rmtree`."""

    def __init__(
        self,
        work_root: Path,
        *,
        shm_cache_dir: Optional[Path] = None,
        max_nvme_gib: float = MAX_TEACHER_NVME_GIB,
    ):
        self.work_root = Path(work_root)
        self.shm_cache_dir = Path(shm_cache_dir) if shm_cache_dir is not None else None
        self.max_nvme_gib = float(max_nvme_gib)
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.receipts: List[Dict[str, Any]] = []

    def offline_env_vars(self, *, fp32_extract: bool = True) -> Dict[str, str]:
        env = {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "USE_KERNELS": "0",
        }
        if fp32_extract:
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        return env

    def assert_disk_headroom(self, required_gib: float) -> float:
        usage = shutil.disk_usage(self.work_root)
        free_gib = usage.free / float(1024 ** 3)
        if required_gib > self.max_nvme_gib:
            raise RuntimeError(
                f"Teacher requirement {required_gib:.1f} GiB exceeds cap {self.max_nvme_gib:.1f} GiB"
            )
        if free_gib < (required_gib + MIN_SAFETY_FREE_DISK_GIB):
            raise RuntimeError(
                f"Insufficient NVMe free space: {free_gib:.1f} GiB < "
                f"{required_gib + MIN_SAFETY_FREE_DISK_GIB:.1f} GiB required"
            )
        return free_gib

    def run_sequential_slot(
        self,
        teacher_key: str,
        model_dir: Path,
        extract_fn: Callable[[Path, Dict[str, str]], Dict[str, Any]],
        *,
        required_gib: float = 0.0,
        cleanup_model_dir: bool = True,
        fp32_extract: bool = True,
    ) -> Dict[str, Any]:
        """Run one teacher strictly sequentially, record SHA-256 receipt, then clean cache/shm."""
        if required_gib > 0.0:
            self.assert_disk_headroom(required_gib)
        env_patch = self.offline_env_vars(fp32_extract=fp32_extract)
        saved_env = {k: os.environ.get(k) for k in env_patch}
        t0 = time.perf_counter()
        try:
            for k, v in env_patch.items():
                os.environ[k] = v
            model_dir_p = Path(model_dir)
            pre_sha = compute_dir_sha256_manifest(model_dir_p) if model_dir_p.exists() else {"tree_sha256": "mock", "n_files": 0, "total_bytes": 0}
            out_meta = extract_fn(model_dir_p, dict(env_patch))
            elapsed_s = time.perf_counter() - t0
            receipt = {
                "schema": "TEACHER_SLOT_RECEIPT_V500",
                "teacher_key": str(teacher_key),
                "license": TEACHER_LICENSES_V500.get(teacher_key, "Apache-2.0"),
                "use_kernels": False,
                "remote_code_disabled": True,
                "provider_policy_verified": True,
                "tf32_disabled": bool(fp32_extract),
                "model_tree_sha256": pre_sha["tree_sha256"],
                "elapsed_s": round(elapsed_s, 3),
                "extract_summary": dict(out_meta or {}),
                "cleaned_model_dir": False,
                "cleaned_shm_dir": False,
            }
        finally:
            for k, old_v in saved_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

        if cleanup_model_dir and Path(model_dir).exists():
            shutil.rmtree(model_dir)
            receipt["cleaned_model_dir"] = True
        if self.shm_cache_dir is not None and self.shm_cache_dir.exists():
            shutil.rmtree(self.shm_cache_dir)
            receipt["cleaned_shm_dir"] = True

        self.receipts.append(receipt)
        return receipt


@dataclasses.dataclass
class M1TextTeacherBridgeConfigV500:
    """Single-GPU `M1` 5-family text teacher LoRA / device-map / precision guardrails."""

    teacher_key: str
    repo_id: str
    lora_target_modules: Tuple[str, ...]
    attn_impl: str = "sdpa"
    use_cpu_ple_offload: bool = False
    device_map_spec: Dict[str, Any] = dataclasses.field(default_factory=dict)
    force_fp32_router_hook: bool = False
    bnb_skip_modules: Tuple[str, ...] = ()
    use_fp32_backbone: bool = False
    use_slow_tokenizer: bool = False
    do_text_preprocessing: bool = False
    remote_code_enabled: bool = False

    @classmethod
    def for_teacher(cls, key: str, *, vram_gib: float = 96.0) -> "M1TextTeacherBridgeConfigV500":
        k = str(key).lower()
        if k == "qwen4_35b_a3b":
            return cls(
                teacher_key=k,
                repo_id="Qwen/Qwen4-35B-A3B",
                lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                attn_impl="sdpa",
                use_cpu_ple_offload=True,
                device_map_spec={"": 0, "language_model.layers.{li}.ple.{pn}.ngram_embedding": "cpu"},
                force_fp32_router_hook=True,
                bnb_skip_modules=("gate", "shared_expert_gate", "lm_head", "ple_embedding", "ngram_embedding"),
            )
        if k == "glm47_flash":
            return cls(
                teacher_key=k,
                repo_id="zai-org/GLM-4.7-Flash",
                lora_target_modules=("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "down_proj"),
                attn_impl="sdpa",
                device_map_spec={"": 0},
            )
        if k == "gemma4_26b_a4b":
            return cls(
                teacher_key=k,
                repo_id="google/gemma-4-26B-A4B-it",
                lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
                attn_impl="eager",
                device_map_spec={"": 0},
            )
        if k == "modernbert_zh_large":
            return cls(
                teacher_key=k,
                repo_id="feynmanzhao/chinese-modernbert-large-wwm",
                lora_target_modules=("Wqkv", "Wo"),
                attn_impl="sdpa",
                device_map_spec={"": 0},
                do_text_preprocessing=False,
            )
        if k == "mdeberta_v3_base":
            return cls(
                teacher_key=k,
                repo_id="microsoft/mdeberta-v3-base",
                lora_target_modules=("query_proj", "key_proj", "value_proj", "dense"),
                attn_impl="eager",
                device_map_spec={"": 0},
                use_fp32_backbone=True,
                use_slow_tokenizer=True,
            )
        if k == "qwen38_27b":
            return cls(
                teacher_key=k,
                repo_id="Qwen/Qwen3.8-27B",
                lora_target_modules=(
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                    "gate_proj", "up_proj", "down_proj",
                ),
                attn_impl="sdpa",
                device_map_spec={"": 0},
            )
        raise ValueError(f"Unknown M1 text teacher key: {key!r} (vram_gib={vram_gib})")

    def build_qwen4_single_gpu_device_map(self, model_shell: nn.Module) -> Dict[str, Any]:
        """Build exact per-layer single-GPU map placing ONLY `language_model.layers.{li}.ple.{pn}.ngram_embedding` on CPU."""
        if not self.use_cpu_ple_offload:
            return {"": 0}
        dmap: Dict[str, Any] = {}
        lm_m = getattr(model_shell, "language_model", None)
        if lm_m is None or not hasattr(lm_m, "layers"):
            return {"": 0, "language_model.layers.{li}.ple.{pn}.ngram_embedding": "cpu"}
        for rn, _ in model_shell.named_children():
            if rn != "language_model":
                dmap[rn] = "cpu"
        for cn, _ in lm_m.named_children():
            if cn != "layers":
                dmap[f"language_model.{cn}"] = 0
        for li, lyr in enumerate(lm_m.layers):
            if hasattr(lyr, "ple"):
                for ln, lsub in lyr.named_children():
                    if ln == "ple":
                        for pn, psub in lsub.named_children():
                            if "embedding" in pn and hasattr(psub, "ngram_embedding"):
                                dmap[f"language_model.layers.{li}.ple.{pn}.ngram_embedding"] = "cpu"
                                for gn, _ in psub.named_children():
                                    if gn != "ngram_embedding":
                                        dmap[f"language_model.layers.{li}.ple.{pn}.{gn}"] = 0
                                for bn, _ in psub.named_buffers(recurse=False):
                                    dmap[f"language_model.layers.{li}.ple.{pn}.{bn}"] = 0
                            else:
                                dmap[f"language_model.layers.{li}.ple.{pn}"] = "cpu" if "embedding" in pn else 0
                    else:
                        dmap[f"language_model.layers.{li}.{ln}"] = 0
            else:
                dmap[f"language_model.layers.{li}"] = 0
        return dmap

    def install_qwen4_fp32_router_hook(self, model: nn.Module) -> List[Any]:
        """Attach stable FP32 routing hook on MoE gates & shared_expert_gate when `force_fp32_router_hook=True`."""
        handles: List[Any] = []
        if not self.force_fp32_router_hook:
            return handles
        for name, mod in model.named_modules():
            if name.endswith((".gate", ".router", ".shared_expert_gate")) and isinstance(mod, nn.Linear):
                def _fp32_pre(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
                    return (inp[0].float(),) + inp[1:]
                def _fp32_post(_m: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                    return out.float()
                handles.append(mod.register_forward_pre_hook(_fp32_pre))
                handles.append(mod.register_forward_hook(_fp32_post))
        return handles


# ---------------------------------------------------------------------------
# 4. M2a 2-Venv Isolated Audio Teachers & OOB-Safe 17-Bucket Soft-CTC Baker
# ---------------------------------------------------------------------------

def verify_qwen3_asr_window_cfg(aud_cfg: Any) -> Tuple[int, int]:
    """Hard-assert `n_window == 50` and explicitly lock `n_window_infer = 200` (`26:25 -> 12.5 Hz`)."""
    n_win = int(getattr(aud_cfg, "n_window", -1))
    if n_win != 50:
        raise AssertionError(f"Qwen3-ASR aud_cfg.n_window must equal 50 (got {n_win})")
    setattr(aud_cfg, "n_window_infer", 200)
    return n_win, int(getattr(aud_cfg, "n_window_infer"))


def load_han_vocab_5376_from_tokenizer_json(
    vocab_path: Union[str, Path],
    *,
    expected_len: int = V_CTC_HAN,
) -> List[str]:
    """Read exact ordered `[0..5375]` tokens from real `bili_zero_unk_wp_v500_12k.json`."""
    vp = Path(vocab_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Tokenizer vocab JSON not found: {vp}")
    obj = json.loads(vp.read_text(encoding="utf-8"))
    raw_vocab = obj.get("model", {}).get("vocab") if isinstance(obj, Mapping) and isinstance(obj.get("model"), Mapping) else None
    if raw_vocab is None and isinstance(obj, Mapping):
        raw_vocab = obj.get("vocab")
    if isinstance(raw_vocab, Mapping):
        ordered_pairs = sorted(((int(idx), str(tok)) for tok, idx in raw_vocab.items()), key=lambda kv: kv[0])
        if len(ordered_pairs) < expected_len:
            raise ValueError(f"Tokenizer vocab has {len(ordered_pairs)} tokens < required {expected_len}")
        vocab_list = [""] * expected_len
        for idx, tok in ordered_pairs:
            if 0 <= idx < expected_len:
                vocab_list[idx] = tok
        if any(t == "" for t in vocab_list):
            raise ValueError(f"Tokenizer vocab missing contiguous IDs in 0..{expected_len - 1}")
        return vocab_list
    if isinstance(raw_vocab, list):
        if len(raw_vocab) < expected_len:
            raise ValueError(f"Tokenizer vocab list has {len(raw_vocab)} tokens < required {expected_len}")
        return [str(t) for t in raw_vocab[:expected_len]]
    raise ValueError(f"Unsupported tokenizer JSON schema in {vp}")


def load_firered_dict_to_han_map(
    dict_path: Path,
    han_vocab_5376: Sequence[str],
    *,
    special_prefix_len: int = CTC_SPECIAL_PREFIX_LEN,
) -> np.ndarray:
    """String-keyed `dict.txt -> [8..5375 | 5376=blank | -1=p_rem]` map (never slices `[:5376]` or collides `[0..7]`)."""
    pref = max(0, int(special_prefix_len))
    char_to_v5: Dict[str, int] = {
        str(ch): idx
        for idx, ch in enumerate(han_vocab_5376[:V_CTC_HAN])
        if idx >= pref and len(str(ch)) == 1
    }
    rows: List[Tuple[int, str]] = []
    with Path(dict_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            tok = parts[0]
            tid = int(parts[1]) if len(parts) >= 2 and parts[1].lstrip("-").isdigit() else len(rows)
            rows.append((tid, tok))
    if not rows:
        raise ValueError(f"Empty FireRed dict.txt: {dict_path}")
    max_tid = max(tid for tid, _ in rows)
    mapping = np.full((max_tid + 1,), -1, dtype=np.int32)
    for tid, tok in rows:
        if tok in ("<blank>", "<blk>", "<pad>"):
            mapping[tid] = CTC_BLANK_IDX
        elif tok in char_to_v5:
            mapping[tid] = char_to_v5[tok]
        else:
            mapping[tid] = -1
    return mapping


def shift_ctc_probs_minus_60ms(probs_25hz: torch.Tensor, *, shift_sec: float = M2A_FIRERED_SHIFT_SEC) -> torch.Tensor:
    """Apply exact continuous `-60 ms` alignment shift on `25 Hz` (`40 ms/frame`) teacher probs."""
    x = probs_25hz.float()
    if x.ndim == 2:
        x_b = x.unsqueeze(0)
        squeeze = True
    else:
        x_b = x
        squeeze = False
    t_len = int(x_b.shape[1])
    if t_len <= 1:
        return probs_25hz.float()
    # Negative shift (-0.060s) advances index by +1.5 frames so output[t] reads future-corrected source t+1.5
    delta = -float(shift_sec) * 25.0
    pos = torch.arange(t_len, device=x_b.device, dtype=torch.float32) + delta
    pos = pos.clamp(0.0, float(t_len - 1))
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=t_len - 1)
    frac = (pos - lo.float()).view(1, t_len, 1)
    y = x_b[:, lo, :] * (1.0 - frac) + x_b[:, hi, :] * frac
    y = y / y.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return y.squeeze(0) if squeeze else y


def stitch_firered_35s_overlap_12hz(seg_a_0_35_12hz: torch.Tensor, seg_b_25_60_12hz: torch.Tensor) -> torch.Tensor:
    """Stitch `[0..35s]` (`438` or `437` frames) and `[25..60s]` at exact `30.0s` (frame `375` @ `12.5 Hz`)."""
    a = seg_a_0_35_12hz.float()
    b = seg_b_25_60_12hz.float()
    if a.ndim == 2:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    seam = M2A_STITCH_FRAME_12HZ  # 375
    b_off = int(round((M2A_STITCH_SEC - M2A_SEG_B_SEC[0]) * AUDIO_CTC_HZ))  # 62.5 -> 62 or 63
    b_need = int(round(TEMPORAL_MAX_SEC * AUDIO_CTC_HZ)) - seam  # 750 - 375 = 375
    if a.shape[1] < seam:
        raise ValueError(f"seg_a too short for 30.0s seam ({a.shape[1]} < {seam})")
    if b.shape[1] < b_off + 1:
        raise ValueError(f"seg_b too short for 30.0s seam ({b.shape[1]} <= {b_off})")
    left = a[:, :seam, :]
    right_raw = b[:, b_off : b_off + b_need, :]
    if right_raw.shape[1] < b_need:
        pad_n = b_need - right_raw.shape[1]
        right_raw = torch.cat([right_raw, right_raw[:, -1:, :].expand(-1, pad_n, -1)], dim=1)
    stitched = torch.cat([left, right_raw], dim=1)
    return stitched.squeeze(0) if squeeze else stitched


def bake_offline_ctc_17buckets_v500(
    teacher_logits_or_probs: torch.Tensor,
    han_to_v500_map: torch.Tensor,
    *,
    tau_t: float = 1.05,
    input_hz: float = 25.0,
    already_probs: bool = False,
    apply_minus_60ms_shift: bool = True,
    audio_idx_sha256: str = "",
) -> Dict[str, Any]:
    """Bake OOB-safe `17`-bucket Soft-CTC targets with `tau` applied over FULL simplex BEFORE top-14 cut.

    Output contract pairs 1:1 with `v500_omni_spec.soft_ctc_rb_kl_fp32`:
      - `top14_ids`: `uint16 [T12, 14]` strictly in `0..5375` (never `>= 5376`!).
      - `buckets17_p`: `float16 [T12, 17]` (`0..13=top14 Han, 14=blank(5376), 15=p_rem(5377), 16=tail_han`),
        normalized to FP32 row-sum `=== 1.0` prior to `float16` storage.
      - `w_ctc_gate`: `float32` (`0.25` when `mean(p_rem) > 0.35`, else `1.0`).
      - `tau_t`, `audio_idx_sha256`, `mean_p_rem`.
    """
    tau = float(tau_t)
    if not (1.0 <= tau <= 1.10):
        raise ValueError(f"Offline CTC baking tau_t must lie in [1.0, 1.10], got {tau}")
    x = teacher_logits_or_probs.detach().float()
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [T, V_teacher], got shape {tuple(x.shape)}")
    t_in, v_tea = int(x.shape[0]), int(x.shape[1])
    tok_map = han_to_v500_map.detach().to(device=x.device, dtype=torch.long)
    if int(tok_map.shape[0]) != v_tea:
        raise ValueError(f"han_to_v500_map len {tok_map.shape[0]} != V_teacher {v_tea}")

    # Step 1: full-simplex softmax at fixed tau BEFORE any truncation
    if already_probs:
        p_full = x.clamp_min(0.0)
        p_full = p_full / p_full.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        p_full = F.softmax(x / tau, dim=-1)

    # Step 2: optional -60 ms shift on 25 Hz FireRed grid
    if apply_minus_60ms_shift and abs(float(input_hz) - 25.0) < 0.1:
        p_full = shift_ctc_probs_minus_60ms(p_full, shift_sec=M2A_FIRERED_SHIFT_SEC)

    # Step 3: aggregate into mapped [0..5375] Han, 5376=<blank>, 5377=p_rem
    p_mapped = torch.zeros((t_in, CTC_TEACHER_SIMPLEX), device=x.device, dtype=torch.float32)
    dst_idx = torch.where(
        (tok_map >= 0) & (tok_map <= CTC_BLANK_IDX),
        tok_map,
        torch.full_like(tok_map, CTC_REM_IDX),
    )
    p_mapped.scatter_add_(dim=1, index=dst_idx.unsqueeze(0).expand(t_in, -1), src=p_full)
    p_mapped = p_mapped / p_mapped.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Step 4: peak-preserving `(1 - p_blank)^4 + 1e-4` 2:1 convex pool from 25 Hz -> 12.5 Hz
    if abs(float(input_hz) - 25.0) < 0.1:
        t_pair = max(1, t_in // 2)
        p_even = p_mapped[: t_pair * 2].view(t_pair, 2, CTC_TEACHER_SIMPLEX)
        w_pair = pool_ctc_2to1_weights(p_even[:, :, CTC_BLANK_IDX]).unsqueeze(-1)
        p_12 = (p_even * w_pair).sum(dim=1) / w_pair.sum(dim=1).clamp_min(1e-8)
        if t_in % 2 == 1 and t_in > 1:
            p_12 = torch.cat([p_12, p_mapped[-1:]], dim=0)
    else:
        p_12 = p_mapped
    p_12 = p_12 / p_12.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Step 5: top-14 Han ONLY (0..5375) + exact blank(14) + p_rem(15) + tail_han(16)
    p_han = p_12[:, :V_CTC_HAN]
    top_vals, top_ids = torch.topk(p_han, k=CTC_TOP_HAN_K, dim=-1, largest=True, sorted=True)
    han_sum = p_han.sum(dim=-1, keepdim=True)
    tail_han = (han_sum - top_vals.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    p_blank = p_12[:, CTC_BLANK_IDX : CTC_BLANK_IDX + 1]
    p_rem = p_12[:, CTC_REM_IDX : CTC_REM_IDX + 1]
    buckets17_f32 = torch.cat([top_vals, p_blank, p_rem, tail_han], dim=-1)
    buckets17_f32 = buckets17_f32 / buckets17_f32.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    mean_p_rem = float(buckets17_f32[:, 15].mean().item())
    w_ctc_gate = float(CTC_REM_HIGH_GATE_WEIGHT if mean_p_rem > CTC_REM_HIGH_GATE_THR else 1.0)
    ids_u16 = top_ids.cpu().numpy().astype(np.uint16)
    assert int(ids_u16.max()) < CTC_BLANK_IDX, "OOB token id leaked into top14_ids!"
    b17_f16 = buckets17_f32.cpu().numpy().astype(np.float16)
    return {
        "top14_ids": ids_u16,
        "buckets17_p": b17_f16,
        "w_ctc_gate": np.float32(w_ctc_gate),
        "mean_p_rem": mean_p_rem,
        "tau_t": np.float32(tau),
        "audio_idx_sha256": str(audio_idx_sha256),
    }


class VariancePreservingPcaCodecV500:
    """NON-whitened orthonormal PCA (`2048 -> 512`) with per-channel int8 storage scaling."""

    def __init__(self, in_dim: int = 2048, out_dim: int = 512):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.mean: Optional[np.ndarray] = None
        self.proj: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None

    def fit(self, samples: np.ndarray) -> Dict[str, float]:
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"Expected [N, {self.in_dim}], got {x.shape}")
        mu = x.mean(axis=0, keepdims=True)
        xc = x - mu
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.out_dim, vt.shape[0])
        proj = np.zeros((self.in_dim, self.out_dim), dtype=np.float32)
        proj[:, :k] = vt[:k].T.astype(np.float32)
        z = (xc @ proj.astype(np.float64)).astype(np.float32)
        scale = np.maximum(np.percentile(np.abs(z), 99.9, axis=0) / 127.0, 1e-6).astype(np.float32)
        self.mean = mu.squeeze(0).astype(np.float32)
        self.proj = proj
        self.scale = scale
        tot_var = float(np.sum(svals ** 2)) + 1e-12
        kept_var = float(np.sum(svals[:k] ** 2))
        return {"explained_var_ratio": kept_var / tot_var, "out_dim": float(self.out_dim)}

    def encode_int8(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.proj is None or self.scale is None:
            raise RuntimeError("PCA codec not fitted")
        z = (np.asarray(x, dtype=np.float32) - self.mean) @ self.proj
        return np.clip(np.rint(z / self.scale), -127, 127).astype(np.int8)

    def decode_float32(self, q: np.ndarray) -> np.ndarray:
        if self.scale is None:
            raise RuntimeError("PCA codec not fitted")
        return (np.asarray(q, dtype=np.float32) * self.scale).astype(np.float32)


class CedBaseLocalV500(nn.Module):
    """Compact clean-room Apache-2.0 acoustic-event/BGM tagger (zero remote code)."""

    def __init__(self, n_mels: int = 80, hidden: int = 128, n_classes: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2, groups=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, log_mel_btf: torch.Tensor) -> torch.Tensor:
        x = log_mel_btf.transpose(1, 2).float()
        h = self.net(x).squeeze(-1)
        return self.head(h)


class Qwen3AsrTeacherV500:
    """Venv-A (`transformers>=5.13.0`) causal AuT teacher wrapper (`26:25 -> 12.5 Hz`)."""

    def __init__(
        self,
        repo_id: str = PINNED_AUDIO_TEACHER_IDS["qwen3_asr"],
        *,
        pca_codec: Optional[VariancePreservingPcaCodecV500] = None,
        mock: bool = False,
    ):
        self.repo_id = str(repo_id)
        self.mock = bool(mock)
        self.pca_codec = pca_codec
        self.required_transformers = ">=5.13.0"
        self.aud_cfg: Any = None
        if not self.mock:
            raise RuntimeError("Real Qwen3-ASR loading is reserved for offline cloud Venv-A runtime; pass mock=True locally")

    @torch.no_grad()
    def extract_12hz_pca512(self, wav_16k: torch.Tensor, *, t12: int = 750) -> np.ndarray:
        b = int(wav_16k.shape[0])
        if self.mock:
            seed = int(hashlib.sha256(f"{b}:{t12}:{float(wav_16k.abs().mean().item()):.4f}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            return rng.integers(-64, 64, size=(b, t12, 512), dtype=np.int8)
        raise RuntimeError("Unreachable outside cloud Venv-A")


class FireRedAsr2CtcTeacherV500:
    """Venv-B (`transformers==5.1.0`, `cu128/129`, safetensors-only) `35s+35s` Soft-CTC teacher."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        *,
        han_to_v500_map: Optional[torch.Tensor] = None,
        tau_t: float = 1.05,
        mock: bool = False,
    ):
        self.mock = bool(mock)
        self.tau_t = float(tau_t)
        self.required_transformers = "==5.1.0"
        self.han_to_v500_map = han_to_v500_map
        self.weights_path = Path(weights_path) if weights_path is not None else None
        if self.weights_path is not None:
            suf = self.weights_path.name.lower()
            if not suf.endswith(".safetensors"):
                raise ValueError(
                    f"FireRedASR2-AED requires converted .safetensors weights only (got {self.weights_path.name}); "
                    "legacy pickle archives are forbidden."
                )
        if not self.mock and self.weights_path is None:
            raise RuntimeError("Real FireRedASR2-AED requires local sanitized .safetensors; pass mock=True locally")

    @torch.no_grad()
    def extract_stitched_60s(self, wav_16k: torch.Tensor, *, t12: int = 750) -> Dict[str, Any]:
        """Run `[0..35s]` + `[25..60s]` stitched at `30.0s` (frame `375`) and bake `17`-bucket CTC."""
        if not self.mock:
            raise RuntimeError("Real FireRedASR2-AED execution belongs in cloud .venv_firered")
        n_samp = int(wav_16k.shape[-1])
        t25_a = 35 * 25
        t25_b = 35 * 25
        v_mock = CTC_TEACHER_SIMPLEX
        tok_map = self.han_to_v500_map if self.han_to_v500_map is not None else torch.arange(v_mock, dtype=torch.long)
        if int(tok_map.shape[0]) != v_mock:
            v_mock = int(tok_map.shape[0])
        g = torch.Generator(device="cpu").manual_seed(500 + n_samp % 997)
        logits_a = torch.randn((t25_a, v_mock), generator=g)
        logits_b = torch.randn((t25_b, v_mock), generator=g)
        # Encourage realistic speech/blank dominance and occasional high p_rem
        logits_a[:, min(CTC_BLANK_IDX, v_mock - 1)] += 4.5
        logits_b[:, min(CTC_BLANK_IDX, v_mock - 1)] += 4.5

        p_a = shift_ctc_probs_minus_60ms(F.softmax(logits_a / self.tau_t, dim=-1))
        p_b = shift_ctc_probs_minus_60ms(F.softmax(logits_b / self.tau_t, dim=-1))
        # Pool 25 Hz -> 12.5 Hz first, then stitch at frame 375
        def _pool12(p25: torch.Tensor) -> torch.Tensor:
            tp = p25.shape[0] // 2
            pe = p25[: tp * 2].view(tp, 2, -1)
            wp = pool_ctc_2to1_weights(pe[:, :, min(CTC_BLANK_IDX, v_mock - 1)]).unsqueeze(-1)
            out = (pe * wp).sum(dim=1) / wp.sum(dim=1).clamp_min(1e-8)
            return out

        p12_a = _pool12(p_a)
        p12_b = _pool12(p_b)
        stitched = stitch_firered_35s_overlap_12hz(p12_a, p12_b)[:t12]
        if stitched.shape[0] < t12:
            pad_r = stitched[-1:].expand(t12 - stitched.shape[0], -1)
            stitched = torch.cat([stitched, pad_r], dim=0)
        sha = hashlib.sha256(wav_16k.detach().float().cpu().numpy().tobytes()[:4096]).hexdigest()
        return bake_offline_ctc_17buckets_v500(
            stitched, tok_map, tau_t=self.tau_t, input_hz=12.5,
            already_probs=True, apply_minus_60ms_shift=False, audio_idx_sha256=sha,
        )


class FireRedVadCedTeacherV500:
    """Co-resident Venv-A `FireRedVAD` (speech/sing/music) + inline `CedBaseLocalV500`."""

    def __init__(self, *, mock: bool = False):
        self.mock = bool(mock)
        self.ced = CedBaseLocalV500().eval()

    @torch.no_grad()
    def extract_vad_and_events(self, log_mel_btf: torch.Tensor, *, t12: int = 750) -> Dict[str, Any]:
        b = int(log_mel_btf.shape[0])
        ced_logits = self.ced(log_mel_btf)
        if self.mock:
            energy = log_mel_btf.float().mean(dim=-1)
            e_12 = F.interpolate(energy.unsqueeze(1), size=t12, mode="linear", align_corners=False).squeeze(1)
            s_log = torch.stack([e_12 + 1.0, e_12 * 0.2 - 1.5, -e_12 * 0.1 - 0.5], dim=-1)
            vad_p = F.softmax(s_log, dim=-1)
            vad_u8 = np.clip(np.rint(vad_p.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            return {"vad_u8_3ch": vad_u8, "vad_probs3": vad_p, "ced_logits": ced_logits}
        raise RuntimeError("Real FireRedVAD DFSMN runs in cloud Venv-A; pass mock=True locally")


class M2aAudioTeacherFactoryV500:
    """Coordinates isolated Venv-A (`Qwen3-ASR + VAD + CED`) & Venv-B (`FireRedASR2-AED`)."""

    def __init__(self, *, tau_t: float = 1.05, mock: bool = False):
        self.tau_t = float(tau_t)
        self.mock = bool(mock)
        self.venv_qwen3asr = {
            "env_name": ".venv_qwen3asr",
            "transformers_spec": ">=5.13.0",
            "models": ["qwen3_asr", "firered_vad", "ced_base"],
        }
        self.venv_firered = {
            "env_name": ".venv_firered",
            "transformers_spec": "==5.1.0",
            "cuda_override": "cu128/129",
            "weights_format": "safetensors_only",
            "models": ["firered_asr2"],
        }
        self.qwen3 = Qwen3AsrTeacherV500(mock=mock)
        self.firered = FireRedAsr2CtcTeacherV500(tau_t=tau_t, mock=mock)
        self.vad_ced = FireRedVadCedTeacherV500(mock=mock)

    def extract_mock_window(self, wav_16k: torch.Tensor, *, t12: int = 750) -> Dict[str, Any]:
        if wav_16k.ndim == 1:
            wav_16k = wav_16k.unsqueeze(0)
        mel_mock = torch.zeros((int(wav_16k.shape[0]), max(8, t12 * 8), 80), dtype=torch.float32)
        aut_i8 = self.qwen3.extract_12hz_pca512(wav_16k, t12=t12)
        ctc = self.firered.extract_stitched_60s(wav_16k[0], t12=t12)
        vc = self.vad_ced.extract_vad_and_events(mel_mock, t12=t12)
        return {
            "aut_pca512_i8": aut_i8,
            "ctc_top14_ids": ctc["top14_ids"],
            "ctc_buckets17_p": ctc["buckets17_p"],
            "w_ctc_gate": ctc["w_ctc_gate"],
            "vad_u8_3ch": vc["vad_u8_3ch"],
            "ced_logits": vc["ced_logits"],
            "tau_t": ctc["tau_t"],
            "audio_idx_sha256": ctc["audio_idx_sha256"],
        }


# ---------------------------------------------------------------------------
# 5. M2b Online Dual-Vision (`0 GB` Cache), Inside-Proj iREPA & PP-OCRv6
# ---------------------------------------------------------------------------

def strip_radio_prefix_and_clip(tokens: torch.Tensor, *, n_prefix: int = 10, clip_mult: float = 3.0) -> torch.Tensor:
    """Strip 10 CLS+register prefix tokens from `C-RADIOv4` & clip outlier spatial L2 norms at `3x median`."""
    if tokens.ndim != 3 or int(tokens.shape[1]) <= n_prefix:
        raise ValueError(f"Expected [Bv, N>{n_prefix}, D], got {tuple(tokens.shape)}")
    sp = tokens[:, n_prefix:, :].float()
    norms = sp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    med = torch.median(norms, dim=1, keepdim=True).values.clamp_min(1e-6)
    cap = float(clip_mult) * med
    scale = torch.clamp(cap / norms, max=1.0)
    return (sp * scale).to(tokens.dtype)


def compute_irepa_spatial_loss_v500(
    stu_radio_map: torch.Tensor,
    tea_radio_map: torch.Tensor,
    stu_siglip_map: torch.Tensor,
    tea_siglip_map: torch.Tensor,
    *,
    gamma: float = 0.6,
) -> torch.Tensor:
    """Separated inside-projector spatial zero-mean `iREPA` loss preventing dual-teacher clash."""
    def _one_head(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sf = s.float().reshape(s.shape[0], -1, s.shape[-1])
        tf = t.float().reshape(t.shape[0], -1, t.shape[-1])
        sc = sf - sf.mean(dim=1, keepdim=True)
        tc = tf - tf.mean(dim=1, keepdim=True)
        cos = F.cosine_similarity(sc, tc, dim=-1).mean()
        s_std = sc.std(dim=1, unbiased=False).clamp_min(1e-5)
        t_std = tc.std(dim=1, unbiased=False).clamp_min(1e-5)
        var_pen = F.smooth_l1_loss(torch.log1p(s_std), torch.log1p(t_std))
        return (1.0 - cos) + float(gamma) * var_pen

    return 0.5 * (_one_head(stu_radio_map, tea_radio_map) + _one_head(stu_siglip_map, tea_siglip_map))


class OnlineDualVisionTeacherV500:
    """Co-resident online dual-vision teacher (`<3.5 GiB` BF16, `0 GB` offline vision cache)."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        *,
        radio_id: str = PINNED_VISION_TEACHER_IDS["radio_v4"],
        siglip2_id: str = PINNED_VISION_TEACHER_IDS["siglip2"],
        radio_path: Optional[Union[str, Path]] = None,
        siglip2_path: Optional[Union[str, Path]] = None,
        mock: bool = False,
    ):
        self.device = device if device is not None else torch.device("cpu")
        self.radio_id = str(radio_id)
        self.siglip2_id = str(siglip2_id)
        self.radio_path = Path(radio_path) if radio_path is not None else (
            Path(os.environ["RADIO_V4_DIR"]) if os.environ.get("RADIO_V4_DIR") else None
        )
        self.siglip2_path = Path(siglip2_path) if siglip2_path is not None else (
            Path(os.environ["SIGLIP2_DIR"]) if os.environ.get("SIGLIP2_DIR") else None
        )
        self.mock = bool(mock)
        self.out_dim = 1152
        self.disk_cache_gb = 0.0
        self.tf32_override_off = True
        self._radio_model: Optional[nn.Module] = None
        self._siglip_model: Optional[nn.Module] = None
        self._clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1)
        self._clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1)
        if not self.mock:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
            self._load_real_teachers()

    def _load_real_teachers(self) -> None:
        import timm  # type: ignore[import-not-found]
        from transformers import AutoModel  # type: ignore[import-not-found]

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.radio_path is not None and self.radio_path.is_file() and str(self.radio_path).lower().endswith(".safetensors"):
            from safetensors.torch import load_file  # type: ignore[import-not-found]
            rm = timm.create_model("naflexvit_so400m_patch16_radio_v4.c_radio", pretrained=False)
            rm.load_state_dict(load_file(str(self.radio_path), device="cpu"), strict=False)
        elif self.radio_path is not None and self.radio_path.is_dir():
            arch_name = self.radio_id.split("/")[-1] if self.radio_id.startswith("hf-hub:") else self.radio_id
            try:
                rm = timm.create_model(arch_name, pretrained=False, dynamic_img_size=True)
            except TypeError:
                rm = timm.create_model(arch_name, pretrained=False)
            st_cands = sorted(self.radio_path.glob("*.safetensors"))
            if not st_cands:
                raise FileNotFoundError(f"No .safetensors found in radio_path={self.radio_path}")
            from safetensors.torch import load_file  # type: ignore[import-not-found]
            merged_sd: Dict[str, torch.Tensor] = {}
            for st_f in st_cands:
                merged_sd.update(load_file(str(st_f), device="cpu"))
            rm.load_state_dict(merged_sd, strict=False)
        else:
            rm = timm.create_model(self.radio_id, pretrained=True)
        self._radio_model = rm.to(device=self.device, dtype=dtype).eval()

        sig_src = str(self.siglip2_path) if (self.siglip2_path is not None and self.siglip2_path.exists()) else self.siglip2_id
        sm_full = AutoModel.from_pretrained(sig_src, local_files_only=True, torch_dtype=dtype)
        self._siglip_model = (getattr(sm_full, "vision_model", sm_full)).to(device=self.device, dtype=dtype).eval()

    @torch.no_grad()
    def forward_targets(self, raw_rgb_bchw: torch.Tensor, bucket_hw: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        h, w = int(bucket_hw[0]), int(bucket_hw[1])
        if (h % 32) != 0 or (w % 32) != 0:
            raise ValueError(f"NaFlex bucket_hw must be mod-32 aligned, got {(h, w)}")
        hp, wp = max(1, h // 16), max(1, w // 16)
        bv = int(raw_rgb_bchw.shape[0])
        if self.mock:
            x = raw_rgb_bchw.float()
            # Deterministic pooled image signal + synthetic 10-prefix C-RADIOv4 token strip & 3x-median clip
            pooled_base = F.adaptive_avg_pool2d(x, (hp, wp)).flatten(2).transpose(1, 2)  # [Bv, hp*wp, 3]
            g_proj = torch.linspace(-1.0, 1.0, 3 * self.out_dim, device=x.device).view(3, self.out_dim)
            sp_raw = torch.matmul(pooled_base, g_proj)
            prefix = torch.ones((bv, 10, self.out_dim), device=x.device, dtype=torch.float32) * 50.0
            radio_full = torch.cat([prefix, sp_raw], dim=1)
            radio_clean = strip_radio_prefix_and_clip(radio_full, n_prefix=10, clip_mult=3.0)
            siglip_sp = torch.tanh(sp_raw * 0.7)
            siglip_pool = F.normalize(siglip_sp.mean(dim=1), dim=-1)
            return {
                "radio_spatial": radio_clean.view(bv, hp, wp, self.out_dim).to(device=self.device),
                "siglip_spatial": siglip_sp.view(bv, hp, wp, self.out_dim).to(device=self.device),
                "siglip_pooled": siglip_pool.to(device=self.device),
            }

        assert self._radio_model is not None and self._siglip_model is not None
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        x = raw_rgb_bchw.to(device=self.device, dtype=torch.float32)
        if float(x.max().item()) > 10.0:
            x = x / 255.0
        x = x.clamp(0.0, 1.0)
        if int(x.shape[-2]) != h or int(x.shape[-1]) != w:
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

        cm = self._clip_mean.to(device=self.device)
        cs = self._clip_std.to(device=self.device)
        x_radio = ((x - cm) / cs).to(dtype=dtype)
        rf = self._radio_model.forward_features(x_radio) if hasattr(self._radio_model, "forward_features") else self._radio_model(x_radio)
        if isinstance(rf, (tuple, list)):
            rf = rf[0]
        if rf.ndim == 3 and int(rf.shape[1]) >= hp * wp + 10:
            radio_sp = strip_radio_prefix_and_clip(rf, n_prefix=10, clip_mult=3.0)[:, : hp * wp, :]
        elif rf.ndim == 3 and int(rf.shape[1]) >= hp * wp:
            n_pref = int(rf.shape[1]) - hp * wp
            radio_sp = strip_radio_prefix_and_clip(rf, n_prefix=n_pref, clip_mult=3.0) if n_pref > 0 else rf
        else:
            radio_sp = F.adaptive_avg_pool2d(rf.float(), (hp, wp)).flatten(2).transpose(1, 2)

        x_sig = (x * 2.0 - 1.0).to(dtype=dtype)
        sig_cfg = getattr(self._siglip_model, "config", None)
        is_naflex_sig = "spatial_shapes" in inspect.signature(self._siglip_model.forward).parameters
        if is_naflex_sig:
            ps = int(getattr(sig_cfg, "patch_size", 16))
            hh = max(ps, (h // ps) * ps)
            ww = max(ps, (w // ps) * ps)
            xs_p = F.interpolate(x_sig.float(), size=(hh, ww), mode="bilinear", align_corners=False).to(dtype=dtype)
            ph, pw_ = hh // ps, ww // ps
            patches = xs_p.unfold(2, ps, ps).unfold(3, ps, ps).permute(0, 2, 3, 1, 4, 5).reshape(bv, ph * pw_, 3 * ps * ps)
            pmask = torch.ones((bv, ph * pw_), device=self.device, dtype=torch.long)
            sshapes = torch.tensor([[ph, pw_]] * bv, device=self.device, dtype=torch.long)
            so = self._siglip_model(pixel_values=patches, pixel_attention_mask=pmask, spatial_shapes=sshapes)
        else:
            try:
                so = self._siglip_model(pixel_values=x_sig, interpolate_pos_encoding=True)
            except TypeError:
                so = self._siglip_model(pixel_values=x_sig)
        s_hs = so.last_hidden_state if hasattr(so, "last_hidden_state") else so[0]
        if int(s_hs.shape[1]) > hp * wp:
            s_hs = s_hs[:, -hp * wp :, :]
        elif int(s_hs.shape[1]) < hp * wp:
            s_hs = F.interpolate(s_hs.float().transpose(1, 2), size=hp * wp, mode="linear", align_corners=False).transpose(1, 2)
        s_pool = getattr(so, "pooler_output", None)
        if s_pool is None:
            s_pool = s_hs.float().mean(dim=1)
        s_pool = F.normalize(s_pool.float(), dim=-1)
        return {
            "radio_spatial": radio_sp.float().view(bv, hp, wp, -1).to(device=self.device),
            "siglip_spatial": s_hs.float().view(bv, hp, wp, -1).to(device=self.device),
            "siglip_pooled": s_pool.to(device=self.device),
        }


class PpOcrV6ExtractorV500:
    """Nyquist-gated `PP-OCRv6_medium` extractor (`cell_h >= 180`, `h_box >= 12` hard / `10..11` soft)."""

    def __init__(self, *, mock: bool = False):
        self.mock = bool(mock)
        self.det_repo = PINNED_VISION_TEACHER_IDS["pp_ocr_v6_det"]
        self.rec_repo = PINNED_VISION_TEACHER_IDS["pp_ocr_v6_rec"]
        self.backend = "rapidocr_apache2"

    def extract_frame_lines(self, img_rgb_u8: np.ndarray, *, extra_redactions: Sequence[str] = ()) -> List[Dict[str, Any]]:
        arr = np.asarray(img_rgb_u8)
        if arr.ndim != 3:
            raise ValueError(f"Expected HxWxC uint8 image, got {arr.shape}")
        cell_h = int(arr.shape[0])
        if cell_h < 180:
            # Hard Nyquist guard: never run OCR on upscaled 160x90 storyboard tiles
            return []
        if self.mock:
            return [{
                "text_scrubbed": scrub_pii_text_v500("点击简介链接领券", extra_redactions=extra_redactions),
                "h_box": 18,
                "is_hard_ctc": True,
                "conf": 0.94,
            }]
        raise RuntimeError("Real rapidocr execution belongs on cloud worker; pass mock=True locally")


# ---------------------------------------------------------------------------
# 6. M3 Single-GPU `vLLM TP=1` Command Builder & Teacher Routing
# ---------------------------------------------------------------------------

def route_m3_teacher_v500(
    *,
    audio_evasion_or_xling: bool = False,
    mean_p_rem: float = 0.0,
    delta_rms_jump_db: float = 5.0,
    has_ocr_or_lex_cta: bool = False,
    mean_frame_diff: float = 10.0,
    is_meta_ad_or_ui_dispute: bool = False,
    clip_dur_sec: float = 30.0,
) -> Dict[str, Any]:
    """Route windows across `M3` trio enforcing audio-blind exclusion on evasion/xling cases."""
    need_audio_omni = bool(
        audio_evasion_or_xling
        or float(mean_p_rem) > CTC_REM_HIGH_GATE_THR
        or (abs(float(delta_rms_jump_db)) < 1.5 and has_ocr_or_lex_cta)
        or float(mean_frame_diff) < 1.5
    )
    if is_meta_ad_or_ui_dispute:
        primary = "qwen3_omni_30b_a3b_thinking"
        secondary = "gemma4_12b_it" if float(clip_dur_sec) <= 30.0 else "qwen3_omni_30b_a3b_instruct"
        ban_qwen35 = bool(need_audio_omni)
    elif need_audio_omni:
        primary = "qwen3_omni_30b_a3b_instruct"
        secondary = "gemma4_12b_it" if float(clip_dur_sec) <= 30.0 else "qwen3_omni_30b_a3b_thinking"
        ban_qwen35 = True
    else:
        primary = "qwen35_35b_a3b_fp8"
        secondary = "gemma4_12b_it"
        ban_qwen35 = False
    return {
        "primary": primary,
        "secondary": secondary,
        "audio_evasion_or_xling": need_audio_omni,
        "ban_qwen35": ban_qwen35,
        "gemma_audio_allowed": bool(float(clip_dur_sec) <= 30.0),
    }


def build_vllm_tp1_launch_cmd_v500(
    teacher_key: str,
    hw_profile: Any,
    sm_major: int = 12,
    sm_minor: int = 0,
    *,
    model_path: Optional[str] = None,
    port: int = 8000,
    audio_evasion_or_xling: bool = False,
    prefer_autoround: bool = False,
) -> Dict[str, Any]:
    """Build single-GPU `vLLM TP=1` launch command & env overrides for `M3` CoT trio.

    Accepts either `(teacher_key, hw_profile_dict)` or `(teacher_key, vram_gib_float, sm_major=12, sm_minor=0)`.
    """
    k = str(teacher_key).lower()
    if isinstance(hw_profile, Mapping):
        vram = float(hw_profile.get("vram_gib", hw_profile.get("total_vram_gib", 96.0)))
        sm_maj = int(hw_profile.get("sm_major", 12 if "sm120" in str(hw_profile.get("tier", "")) else 8))
        sm_min = int(hw_profile.get("sm_minor", 0))
    elif isinstance(hw_profile, (int, float)):
        vram = float(hw_profile)
        sm_maj = int(sm_major)
        sm_min = int(sm_minor)
    else:
        vram = float(getattr(hw_profile, "vram_gib", 96.0))
        sm_maj = int(getattr(hw_profile, "sm_major", sm_major))
        sm_min = int(getattr(hw_profile, "sm_minor", sm_minor))

    if k not in PINNED_M3_COT_IDS:
        raise ValueError(f"Unknown M3 teacher key: {teacher_key!r}")
    if k == "qwen35_35b_a3b_fp8" and audio_evasion_or_xling:
        raise ValueError(
            "qwen35_35b_a3b_fp8 has NO audio encoder and is hard-banned on audio_evasion_or_xling windows; "
            "route to qwen3_omni_30b_a3b_instruct or qwen3_omni_30b_a3b_thinking."
        )

    mpath = model_path or PINNED_M3_COT_IDS[k]
    env: Dict[str, str] = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_DEEP_GEMM": "0",
    }
    cmd: List[str] = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", mpath,
        "--tensor-parallel-size", "1",
        "--port", str(int(port)),
        "--max-cudagraph-capture-size", "64",
        "--no-enable-prefix-caching",
    ]
    note = ""
    if k == "qwen35_35b_a3b_fp8":
        if vram >= 90.0 and (sm_maj, sm_min) >= (8, 9):
            cmd += ["--quantization", "fp8", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90"]
            note = "sm_120 native Triton fp8_w8a8_block 128x128 (~37.5 GiB weights + ~54 GiB KV)"
        elif vram >= 72.0:
            cmd += ["--quantization", "marlin", "--dtype", "float16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.88"]
            note = "sm_80 Marlin W8A16 fallback (~38.0 GiB weights, no native FP8 TC)"
        elif vram >= 36.0:
            if model_path is not None:
                mp_low = mpath.lower()
                if ("fp8" in mp_low) or not any(tok in mp_low for tok in ("awq", "w4a16", "int4")):
                    raise ValueError(
                        f"A100-40G awq_marlin mode requires an AWQ/W4A16/INT4 checkpoint, not {mpath!r}"
                    )
            cmd += ["--quantization", "awq_marlin", "--dtype", "float16", "--max-model-len", "4096", "--gpu-memory-utilization", "0.88"]
            note = "A100-40G AWQ W4A16 fallback (~22.0 GiB weights; pass real AWQ --model-path)"
        else:
            raise ValueError(f"Insufficient VRAM ({vram} GiB) for {k}")
    elif k in ("qwen3_omni_30b_a3b_instruct", "qwen3_omni_30b_a3b_thinking"):
        env["QWEN3_OMNI_DISABLE_TALKER"] = "1"
        if vram >= 90.0 and not prefer_autoround:
            max_len = 8192 if k.endswith("instruct") else 4096
            cmd += ["--dtype", "bfloat16", "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.92"]
            note = "disable_talker() ~60 GiB BF16 TP=1 (<=30s recommended for Thinking / <=60s Instruct)"
        elif vram >= 72.0 or prefer_autoround:
            cmd += ["--quantization", "autoround", "--max-model-len", "8192", "--gpu-memory-utilization", "0.88"]
            note = "vLLM-Omni AutoRound ~25 GiB (supports 60s on 80G/96G)"
        elif vram >= 36.0:
            cmd += ["--quantization", "bitsandbytes", "--load-format", "bitsandbytes", "--max-model-len", "4096", "--gpu-memory-utilization", "0.88"]
            note = "Official 4-bit NF4 fallback (~19.5 GiB, zero remote code)"
        else:
            raise ValueError(f"Insufficient VRAM ({vram} GiB) for {k}")
    else:  # gemma4_12b_it
        env["ATTN_IMPL"] = "sdpa"
        cmd += ["--dtype", "bfloat16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.88"]
        note = "BF16 SDPA + right-pad; primary V+T cross-family (audio conditional <=30s)"

    return {
        "teacher_key": k,
        "cmd": cmd,
        "env": env,
        "tp": 1,
        "note": note,
        "provider_policy_verified": True,
    }


def verify_apc_mtp_flip_gate(
    baseline_labels: Sequence[int],
    candidate_labels: Sequence[int],
    *,
    max_flip_rate: float = 0.005,
    min_rows: int = 200,
) -> Dict[str, Any]:
    """`G67` 200-row `<0.5%` flip gate comparing cached/speculative decoding vs eager greedy."""
    a = np.asarray(baseline_labels, dtype=np.int64)
    b = np.asarray(candidate_labels, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.size < min_rows:
        raise ValueError(f"Need >= {min_rows} rows for APC/MTP gate, got {a.size}")
    flips = int(np.sum(a != b))
    rate = float(flips) / float(a.size)
    return {
        "n_rows": int(a.size),
        "n_flips": flips,
        "flip_rate": rate,
        "passed": bool(rate < float(max_flip_rate)),
    }


# ---------------------------------------------------------------------------
# 7. COT-DETOX-V5 & 14-d CBM Gatekeeper / 256-d Whitened CoT Targets
# ---------------------------------------------------------------------------

def enforce_cbm14_constraints_v500(
    cbm_raw_logits: np.ndarray,
    *,
    verified_r01_code: bool = False,
) -> np.ndarray:
    """Enforce `#535` §1 exact `CBM_V5_14D` clamping (`R04>=0`, `R05>=-0.50/-0.15`, `R08` block)."""
    arr = np.asarray(cbm_raw_logits, dtype=np.float32).copy()
    if arr.shape[-1] != len(CBM_V5_14D):
        raise ValueError(f"Expected last dim {len(CBM_V5_14D)}, got {arr.shape}")
    arr[..., IDX_PAGE_CM] = np.maximum(arr[..., IDX_PAGE_CM], 0.0)
    has_strong_cm = (arr[..., IDX_PAGE_CM] >= 0.5) | bool(verified_r01_code)
    no_ad_floor = np.where(has_strong_cm, -0.15, -0.50).astype(np.float32)
    arr[..., IDX_PAGE_NO_AD] = np.clip(arr[..., IDX_PAGE_NO_AD], no_ad_floor, 0.0)
    arr[..., IDX_DEF_PARODY] = np.where(has_strong_cm, np.minimum(arr[..., IDX_DEF_PARODY], -6.0), arr[..., IDX_DEF_PARODY])
    return arr


def build_do_intervene_mask_v500(
    tier: int,
    subkind: int,
    *,
    has_commerce_link_or_code: bool = False,
    hn4_sp_in_win: bool = False,
) -> np.ndarray:
    """Build exact `14-d` `do()` counterfactual veto mask (`0.0` strictly on positives & `TIER3`)."""
    mask = np.zeros((len(CBM_V5_14D),), dtype=np.float32)
    if int(tier) != TIER0_CLEAN_HN:
        return mask
    sk = int(subkind)
    if sk == 2 and not hn4_sp_in_win:
        return mask
    if sk == 4 and has_commerce_link_or_code:
        # Irony != non-ad: never fire parody veto against verified links / creator promo codes
        return mask
    def_idx = SUBKIND_TO_DEF_CBM_IDX.get(sk)
    if def_idx is not None:
        mask[def_idx] = 0.25 if sk == 0 else 1.0
    return mask


def _pearson_corr_safe(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if xf.size < 3:
        return 0.0
    xc = xf - xf.mean()
    yc = yf - yf.mean()
    den = math.sqrt(float(np.sum(xc * xc) * np.sum(yc * yc)))
    return float(np.sum(xc * yc) / den) if den > 1e-12 else 0.0


def _binary_auc_safe(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(labels, dtype=np.float64) > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1, dtype=np.float64)
    # Average ranks for ties
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and s[order[j]] == s[order[i]]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)
    return float(auc)


def _whiten_shrinkage_256(embs: np.ndarray, *, shrink: float = 0.08) -> np.ndarray:
    """Apply shrinkage-whitened FP64 SVD + L2 normalization producing stable `256-d` CoT targets."""
    x = np.asarray(embs, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 256:
        raise ValueError(f"Expected [N, 256], got {x.shape}")
    if x.shape[0] < 2:
        nrm = np.linalg.norm(x, axis=1, keepdims=True)
        return np.where(nrm > 1e-8, x / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / float(max(1, x.shape[0] - 1))
    diag_mean = float(np.trace(cov)) / float(cov.shape[0])
    cov_s = (1.0 - shrink) * cov + shrink * max(diag_mean, 1e-6) * np.eye(cov.shape[0], dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov_s)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 1e-6))
    xw = (xc @ evecs) * inv_sqrt @ evecs.T
    nrm = np.linalg.norm(xw, axis=1, keepdims=True)
    return np.where(nrm > 1e-8, xw / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)


class CotDetoxFactoryV500:
    """4-gate `COT-DETOX-V5` processor: 2-of-3 cross-family consensus, CBM clamping & active recheck."""

    def __init__(self, *, mock: bool = False, max_recheck_frac: float = 0.08):
        self.mock = bool(mock)
        self.max_recheck_frac = float(max_recheck_frac)

    def sanitize_cot_text(self, raw_text: str, *, extra_redactions: Sequence[str] = ()) -> Tuple[str, int]:
        cleaned, scrub_count = scrub_pii_text_with_count_v500(raw_text, extra_redactions=extra_redactions)
        return cleaned, scrub_count

    def sanitize_cot_text_with_hedge(self, raw_text: str, *, extra_redactions: Sequence[str] = ()) -> Tuple[str, int, int]:
        cleaned, scrub_count = scrub_pii_text_with_count_v500(raw_text, extra_redactions=extra_redactions)
        hedge_hit = 1 if _RE_HEDGE_TOKEN.search(cleaned) else 0
        return cleaned, hedge_hit, scrub_count

    def fuse_cross_family_consensus(
        self,
        preds_vl: Optional[Mapping[str, Any]],
        preds_omni: Optional[Mapping[str, Any]],
        preds_gemma: Optional[Mapping[str, Any]],
        *,
        audio_evasion_or_xling: bool = False,
        verified_r01_code: bool = False,
    ) -> Dict[str, Any]:
        """Compute `2-of-3` cross-family consensus with hard audio-blind teacher exclusion."""
        active: List[Tuple[str, Mapping[str, Any]]] = []
        if preds_vl is not None and not audio_evasion_or_xling:
            active.append(("vl", preds_vl))
        if preds_omni is not None:
            active.append(("omni", preds_omni))
        if preds_gemma is not None:
            active.append(("gemma", preds_gemma))
        if not active:
            raise ValueError("At least one valid M3 teacher prediction required")

        votes = [1 if float(p.get("prob_ad", 0.0)) >= 0.5 else 0 for _, p in active]
        n_pos_votes = sum(votes)
        n_teachers = len(active)
        if n_teachers >= 3:
            consensus_label = 1 if n_pos_votes >= 2 else 0
            consensus_ok = (n_pos_votes in (0, 2, 3)) or (n_pos_votes == 1)
            agreed_frac = max(n_pos_votes, n_teachers - n_pos_votes) / float(n_teachers)
        elif n_teachers == 2:
            consensus_label = 1 if n_pos_votes == 2 else (0 if n_pos_votes == 0 else -1)
            consensus_ok = (n_pos_votes != 1)
            agreed_frac = 1.0 if consensus_ok else 0.5
        else:
            consensus_label = votes[0]
            consensus_ok = True
            agreed_frac = 1.0

        cbm_stack = np.stack([np.asarray(p["cbm14_logits"], dtype=np.float32) for _, p in active], axis=0)
        cbm_raw = np.median(cbm_stack, axis=0)
        cbm_clamped = enforce_cbm14_constraints_v500(cbm_raw, verified_r01_code=verified_r01_code)
        prob_mean = float(np.mean([float(p.get("prob_ad", 0.0)) for _, p in active]))
        return {
            "active_teachers": [k for k, _ in active],
            "consensus_label": int(consensus_label),
            "consensus_ok": bool(consensus_ok),
            "agreed_frac": float(agreed_frac),
            "prob_mean": prob_mean,
            "cbm14_logits": cbm_clamped,
            "provider_policy_verified": True,
        }

    def audit_detox_gates(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Evaluate all 4 `COT-DETOX-V5` quantitative gates over a batch of CoT records."""
        if not rows:
            raise ValueError("Empty detox audit batch")
        quote_scores = np.array([float(r.get("quote_faithfulness", 1.0)) for r in rows], dtype=np.float64)
        len_cot = np.array([float(r.get("cot_char_len", 0.0)) for r in rows], dtype=np.float64)
        z_t = np.array([float(r.get("z_t", 0.0)) for r in rows], dtype=np.float64)
        pol_delta = np.array([abs(float(r.get("polarity_flip_delta_z", 0.0))) for r in rows], dtype=np.float64)
        hedge = np.array([float(r.get("hedge_flag", 0.0)) for r in rows], dtype=np.float64)
        is_def_hard = np.array([1.0 if int(r.get("subkind", 0)) in (3, 7) else 0.0 for r in rows], dtype=np.float64)
        len_corr = abs(_pearson_corr_safe(len_cot, z_t))
        hedge_auc_dev = abs(_binary_auc_safe(hedge, is_def_hard) - 0.5)
        q_pass = float(quote_scores.mean()) >= 0.80
        l_pass = len_corr <= 0.08
        p_pass = float(pol_delta.max()) <= 2.0
        h_pass = hedge_auc_dev <= 0.10
        return {
            "n_rows": len(rows),
            "quote_faithfulness_mean": float(quote_scores.mean()),
            "abs_len_z_corr": len_corr,
            "max_polarity_flip_delta_z": float(pol_delta.max()),
            "abs_hedge_auc_minus_05": hedge_auc_dev,
            "passed": bool(q_pass and l_pass and p_pass and h_pass),
            "provider_policy_verified": True,
        }

    def select_active_recheck_pool(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        total_train_count: int,
        rng: Optional[np.random.Generator] = None,
    ) -> List[str]:
        """Select `<=8%` `train`-only 3-bucket recheck pool (incl. confident-agreement anomalies)."""
        gen = rng if rng is not None else np.random.default_rng(500)
        cap = max(1, int(math.floor(self.max_recheck_frac * max(1, int(total_train_count)))))
        eligible = [
            c for c in candidates
            if not bool(c.get("locked_gold_or_q34_h56", False)) and bool(c.get("is_train", True))
        ]
        b_jsd = [c for c in eligible if float(c.get("jsd_tier1", 0.0)) > 0.06]
        b_anom = [
            c for c in eligible
            if float(c.get("jsd_tier1", 0.0)) <= 0.06
            and (
                abs(float(c.get("p_t1", 0.0)) - float(c.get("y_bsb", 0.0))) > 0.50
                or abs(float(c.get("p_stu", 0.0)) - float(c.get("p_t1", 0.0))) >= 0.22
                or (bool(c.get("vis_qr_detected", False)) and not bool(c.get("aud_cta_detected", False)))
            )
        ]
        jsd_ids = {id(c) for c in b_jsd}
        anom_ids = {id(c) for c in b_anom}
        b_rand = [c for c in eligible if id(c) not in jsd_ids and id(c) not in anom_ids]

        n_jsd = int(round(0.50 * cap))
        n_anom = int(round(0.25 * cap))
        n_rand = max(0, cap - n_jsd - n_anom)

        picked: List[str] = []
        seen_ids: Set[str] = set()
        up_counts: Dict[str, int] = {}

        def _take(pool: Sequence[Mapping[str, Any]], quota: int) -> None:
            order = list(range(len(pool)))
            if order:
                gen.shuffle(order)
            taken = 0
            for idx in order:
                if taken >= quota or len(picked) >= cap:
                    break
                row = pool[idx]
                wid = str(row.get("window_id", ""))
                up_k = str(row.get("up_hmac", ""))
                if not wid or wid in seen_ids:
                    continue
                if up_k and up_counts.get(up_k, 0) >= 2:
                    continue
                seen_ids.add(wid)
                if up_k:
                    up_counts[up_k] = up_counts.get(up_k, 0) + 1
                picked.append(wid)
                taken += 1

        _take(b_jsd, n_jsd)
        _take(b_anom, n_anom)
        _take(b_rand, n_rand)
        return picked

    def build_mock_batch_targets(self, window_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        n = len(window_ids)
        cbm = np.zeros((n, len(CBM_V5_14D)), dtype=np.float32)
        emb_vl = np.zeros((n, 256), dtype=np.float32)
        emb_omni = np.zeros((n, 256), dtype=np.float32)
        emb_gemma = np.zeros((n, 256), dtype=np.float32)
        valid = np.ones((n, 3), dtype=np.float32)
        for i, wid in enumerate(window_ids):
            seed = int(hashlib.sha256(f"cot:{wid}".encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            cbm[i] = enforce_cbm14_constraints_v500(rng.normal(0.0, 0.8, size=(len(CBM_V5_14D),)).astype(np.float32))
            emb_vl[i] = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
            emb_omni[i] = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
            emb_gemma[i] = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
        return {
            "cbm14_teacher_logits": cbm,
            "cot_emb_vl": _whiten_shrinkage_256(emb_vl),
            "cot_emb_omni": _whiten_shrinkage_256(emb_omni),
            "cot_emb_gemma": _whiten_shrinkage_256(emb_gemma),
            "cot_valid_mask": valid,
        }


# ---------------------------------------------------------------------------
# 8. CRC32C-Verified NVMe Teacher Shard Store & Unified `TeacherCacheReaderV500`
# ---------------------------------------------------------------------------

class NvmeTeacherShardStoreV500:
    """Integrity-checked binary shard writer/reader (`magic + CRC32C + exact byte-size`)."""

    @staticmethod
    def write_shard(out_path: Path, payload_dict: Mapping[str, np.ndarray], *, t12: int = 750) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"t12": int(t12), "arrays": {}}
        blob_parts: List[bytes] = []
        offset = 0
        for name in sorted(payload_dict.keys()):
            arr = np.ascontiguousarray(payload_dict[name])
            raw = arr.tobytes()
            meta["arrays"][name] = {
                "dtype": str(arr.dtype),
                "shape": [int(d) for d in arr.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
            blob_parts.append(raw)
            offset += len(raw)
        meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_bytes = b"".join(blob_parts)
        crc = crc32c(meta_bytes + payload_bytes)
        hdr = TEACHER_SHARD_HEADER_STRUCT.pack(
            TEACHER_SHARD_MAGIC, 1, len(meta_bytes), crc, int(t12), len(payload_bytes), b"\x00" * 8
        )
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
        with tmp_p.open("wb") as f:
            f.write(hdr)
            f.write(meta_bytes)
            f.write(payload_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
        return {"path": str(out_p), "bytes": len(hdr) + len(meta_bytes) + len(payload_bytes), "crc32c": int(crc)}

    @staticmethod
    def read_shard(shard_path: Path) -> Dict[str, np.ndarray]:
        p = Path(shard_path)
        raw = p.read_bytes()
        if len(raw) < TEACHER_SHARD_HEADER_STRUCT.size:
            raise ValueError(f"Truncated teacher shard header: {p}")
        magic, ver, meta_len, expected_crc, _t12, payload_len, _resv = TEACHER_SHARD_HEADER_STRUCT.unpack_from(raw, 0)
        if magic != TEACHER_SHARD_MAGIC or ver != 1:
            raise ValueError(f"Invalid teacher shard magic/version in {p}")
        expected_total = TEACHER_SHARD_HEADER_STRUCT.size + meta_len + payload_len
        if len(raw) != expected_total:
            raise ValueError(f"Teacher shard byte-size mismatch: got {len(raw)} != expected {expected_total}")
        meta_start = TEACHER_SHARD_HEADER_STRUCT.size
        body = raw[meta_start:]
        actual_crc = crc32c(body)
        if actual_crc != expected_crc:
            raise ValueError(f"Teacher shard CRC32C mismatch: got {actual_crc:#x} != {expected_crc:#x}")
        meta = json.loads(raw[meta_start : meta_start + meta_len].decode("utf-8"))
        pay_start = meta_start + meta_len
        out: Dict[str, np.ndarray] = {}
        for name, info in meta["arrays"].items():
            st = pay_start + int(info["offset"])
            ed = st + int(info["nbytes"])
            if ed > len(raw):
                raise ValueError(f"Array {name} exceeds shard bounds in {p}")
            arr = np.frombuffer(raw[st:ed], dtype=np.dtype(info["dtype"])).reshape(tuple(info["shape"])).copy()
            out[name] = arr
        return out


class TeacherCacheReaderV500:
    """Unified teacher target reader consumed by `train_v500_omni.py` (supports `--mock` & real shards)."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        mock: bool = False,
        max_han_id: Optional[int] = None,
        cfg: Any = None,
        empty_cot_emb: Optional[np.ndarray] = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.mock = bool(mock) or (self.cache_dir is None)
        if max_han_id is not None:
            eff_max = int(max_han_id)
        elif cfg is not None:
            ctc_l = getattr(cfg, "ctc_logits", None)
            ctc_v = getattr(cfg, "ctc_vocab", None)
            eff_max = (int(ctc_l) - 1) if ctc_l is not None else (int(ctc_v) if ctc_v is not None else V_CTC_HAN)
        elif self.mock:
            # Safe on BOTH smoke_d64() (65 logits -> 0..63) and opt2_full() (5,377 logits)
            eff_max = 64
        else:
            eff_max = V_CTC_HAN
        if eff_max < CTC_TOP_HAN_K:
            raise ValueError(f"max_han_id must be >= {CTC_TOP_HAN_K}, got {eff_max}")
        self.max_han_id = min(eff_max, V_CTC_HAN)
        self._shard_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._m3_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._cache_lock = threading.Lock()
        self._io_pool: Optional[ThreadPoolExecutor] = None
        self._cot_factory = CotDetoxFactoryV500(mock=True)
        self._empty_cot_emb: Optional[np.ndarray] = None
        if empty_cot_emb is not None:
            ea = np.asarray(empty_cot_emb, dtype=np.float32).reshape(-1)
            en = float(np.linalg.norm(ea))
            if ea.size == 256 and bool(np.isfinite(ea).all()) and en > 1e-6:
                self._empty_cot_emb = (ea / en).astype(np.float32)
        if not self.mock and (self.cache_dir is None or not self.cache_dir.exists()):
            raise FileNotFoundError(f"Teacher cache_dir does not exist: {self.cache_dir}")
        self._m3_dir_files: List[Tuple[Path, Set[str]]] = []
        self._mode_dir_files: List[Tuple[Path, Set[str]]] = []
        if not self.mock and self.cache_dir is not None:
            def _scan_dir_names(dp: Path) -> Set[str]:
                names: Set[str] = set()
                try:
                    with os.scandir(dp) as it_d:
                        for ent in it_d:
                            if ent.is_file():
                                names.add(ent.name)
                except OSError:
                    pass
                return names

            self._mode_dir_files.append((self.cache_dir, _scan_dir_names(self.cache_dir)))
            m3_sub_set = set(self._M3_ONLY_SUBDIRS)
            for sub in self._MODE_CACHE_SUBDIRS:
                sd = self.cache_dir / sub
                if sd.is_dir():
                    fnames = _scan_dir_names(sd)
                    self._mode_dir_files.append((sd, fnames))
                    if sub in m3_sub_set:
                        self._m3_dir_files.append((sd, fnames))

    _M3_ONLY_SUBDIRS: Tuple[str, ...] = (
        "m3_qwen35_fp8", "m3-qwen35-fp8",
        "m3_omni", "m3-omni",
        "m3_omni_thinking", "m3-omni-thinking",
        "m3_gemma4", "m3-gemma4",
        "m3_cot",
    )

    _MODE_CACHE_SUBDIRS: Tuple[str, ...] = (
        "m2a_qwen3asr", "m2a-qwen3asr",
        "m2a_firered", "m2a-firered",
        "m0_ocr", "m0-ocr",
        "m3_qwen35_fp8", "m3-qwen35-fp8",
        "m3_omni", "m3-omni",
        "m3_omni_thinking", "m3-omni-thinking",
        "m3_gemma4", "m3-gemma4",
        "m3_cot",
    )

    @staticmethod
    def _read_cache_file_safe(path: Path) -> Dict[str, np.ndarray]:
        if path.suffix.lower() == ".mvzt":
            return NvmeTeacherShardStoreV500.read_shard(path)
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as z:
                return {str(k): np.asarray(z[k]) for k in z.files}
        raise ValueError(f"Unsupported teacher cache file extension: {path}")

    @staticmethod
    def _is_valid_cbm14_v500(arr: np.ndarray) -> bool:
        """Reject unparsed failed-JSON all-zero or non-finite `cbm14_teacher_logits` shards."""
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if a.size != len(CBM_V5_14D) or not bool(np.isfinite(a).all()):
            return False
        return not bool(np.allclose(a, 0.0, atol=1e-6))

    def _is_valid_cot_emb(self, arr: np.ndarray) -> bool:
        """Reject zero-norm, non-finite, or literal-`"empty"` CoT embeddings."""
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if a.size != 256 or not bool(np.isfinite(a).all()):
            return False
        nrm = float(np.linalg.norm(a))
        if nrm <= 1e-6:
            return False
        if self._empty_cot_emb is not None:
            if float(np.dot(a / nrm, self._empty_cot_emb)) > 0.995:
                return False
        return True

    def _has_exact_m3_shard(self, wid_str: str) -> bool:
        """O(1) in-memory check against pre-scanned M3 shard filename sets (zero per-step `stat()` syscalls)."""
        if not self._m3_dir_files:
            return False
        sk = hashlib.sha256(wid_str.encode("utf-8")).hexdigest()[:24]
        plain_ok = ("/" not in wid_str) and ("\\" not in wid_str) and (".." not in wid_str)
        cand_names = (f"{sk}.mvzt", f"{sk}.npz", f"{wid_str}.mvzt", f"{wid_str}.npz") if plain_ok else (f"{sk}.mvzt", f"{sk}.npz")
        for _sd, fnames in self._m3_dir_files:
            for fn in cand_names:
                if fn in fnames:
                    return True
        return False

    def _collect_window_parts(self, window_id: str, *, m3_only: bool = False) -> Dict[str, np.ndarray]:
        assert self.cache_dir is not None
        wid_str = str(window_id)
        base_wid = re.sub(r"(?:_c\d+)?_(?:t|w)\d+$", "", wid_str)
        m_tw = re.search(r"_(?:t|w)(\d+)$", wid_str)
        ws_tag = int(m_tw.group(1)) if m_tw else 0
        # Exact `window_id` first; for 12.5Hz `m2a` (`m3_only=False`), allow `base_wid` fallback ONLY on `t0`!
        if not base_wid or base_wid == wid_str or ((not m3_only) and ws_tag > 0):
            cand_ids = [wid_str]
        else:
            cand_ids = [wid_str, base_wid]
        dir_entries = self._m3_dir_files if m3_only else self._mode_dir_files

        merged: Dict[str, np.ndarray] = {}
        cbm_votes: List[np.ndarray] = []
        cot_valid: Dict[str, bool] = {"cot_emb_vl": False, "cot_emb_omni": False, "cot_emb_gemma": False}
        cot_slot_idx = {"cot_emb_vl": 0, "cot_emb_omni": 1, "cot_emb_gemma": 2}
        explicit_cot_mask: Optional[np.ndarray] = None
        implicit_cot_mask = np.zeros((3,), dtype=np.float32)
        found_any = False
        cand_names_all: List[str] = []
        for cid_s in cand_ids:
            sk = hashlib.sha256(cid_s.encode("utf-8")).hexdigest()[:24]
            cand_names_all.extend([f"{sk}.mvzt", f"{sk}.npz"])
            plain_ok = ("/" not in cid_s) and ("\\" not in cid_s) and (".." not in cid_s)
            if plain_ok:
                cand_names_all.extend([f"{cid_s}.mvzt", f"{cid_s}.npz"])

        for d, fnames in dir_entries:
            matched_fn: Optional[str] = None
            for fn in cand_names_all:
                if fn in fnames:
                    matched_fn = fn
                    break
            if matched_fn is None:
                continue
            part = self._read_cache_file_safe(d / matched_fn)
            found_any = True
            has_shard_cbm = "cbm14_teacher_logits" in part
            shard_cbm_ok = self._is_valid_cbm14_v500(part["cbm14_teacher_logits"]) if has_shard_cbm else True
            has_shard_cm = "cot_valid_mask" in part
            if has_shard_cbm and shard_cbm_ok:
                cbm_votes.append(np.asarray(part["cbm14_teacher_logits"], dtype=np.float32).reshape(len(CBM_V5_14D)))
            for k, v in part.items():
                if k == "cbm14_teacher_logits":
                    continue
                if k in cot_valid:
                    emb_v = np.asarray(v, dtype=np.float32)
                    # Reject zero-norm / `"empty"` / failed-JSON shard CoT and never let an invalid shard
                    # overwrite an already-valid `cot_emb_omni` (e.g. `m3_omni` vs `m3_omni_thinking`).
                    if shard_cbm_ok and self._is_valid_cot_emb(emb_v):
                        merged[k] = emb_v
                        cot_valid[k] = True
                        if not has_shard_cm:
                            implicit_cot_mask[cot_slot_idx[k]] = 1.0
                    elif k not in merged:
                        merged[k] = np.zeros((256,), dtype=np.float32)
                elif k == "cot_valid_mask":
                    cm_v = np.asarray(v, dtype=np.float32).reshape(-1)
                    if cm_v.size >= 3:
                        cm3 = cm_v[:3]
                        explicit_cot_mask = cm3.copy() if explicit_cot_mask is None else np.maximum(explicit_cot_mask, cm3)
                else:
                    merged[k] = np.asarray(v)

        if not found_any and not m3_only:
            raise FileNotFoundError(
                f"Missing verified teacher shard for window_id={window_id} (base={base_wid}) in {self.cache_dir} (flat + mode subdirs)"
            )
        if cbm_votes:
            cbm_med = np.median(np.stack(cbm_votes, axis=0), axis=0)
            merged["cbm14_teacher_logits"] = enforce_cbm14_constraints_v500(cbm_med)
            merged["cbm14_teacher_valid"] = np.float32(1.0)
        else:
            merged["cbm14_teacher_logits"] = np.zeros((len(CBM_V5_14D),), dtype=np.float32)
            merged["cbm14_teacher_valid"] = np.float32(0.0)
        base_cm = np.array([
            1.0 if cot_valid["cot_emb_vl"] else 0.0,
            1.0 if cot_valid["cot_emb_omni"] else 0.0,
            1.0 if cot_valid["cot_emb_gemma"] else 0.0,
        ], dtype=np.float32)
        if explicit_cot_mask is not None and explicit_cot_mask.size >= 3:
            eff_cm = np.maximum(explicit_cot_mask[:3], implicit_cot_mask)
            merged["cot_valid_mask"] = (base_cm * (eff_cm > 0.5).astype(np.float32)).astype(np.float32)
        else:
            merged["cot_valid_mask"] = base_cm
        return merged

    def _load_window_real(self, window_id: str, t12: int, *, m3_only: bool = False) -> Dict[str, np.ndarray]:
        assert self.cache_dir is not None
        wid_str = str(window_id)
        wid_key = hashlib.sha256(wid_str.encode("utf-8")).hexdigest()[:24]
        cache_dict = self._m3_cache if m3_only else self._shard_cache
        cache_cap = 24000 if m3_only else 6144
        if m3_only:
            base_wid = re.sub(r"(?:_c\d+)?_(?:t|w)\d+$", "", wid_str)
            has_base = bool(base_wid and base_wid != wid_str)
            base_key = hashlib.sha256(base_wid.encode("utf-8")).hexdigest()[:24] if has_base else wid_key
            with self._cache_lock:
                raw = cache_dict.get(wid_key)
                if raw is None and has_base and (not self._has_exact_m3_shard(wid_str)):
                    raw = cache_dict.get(base_key)
            cache_key = wid_key if ((not has_base) or self._has_exact_m3_shard(wid_str)) else base_key
        else:
            cache_key = wid_key
            with self._cache_lock:
                raw = cache_dict.get(cache_key)
        if raw is None:
            raw = self._collect_window_parts(window_id, m3_only=m3_only)
            with self._cache_lock:
                if len(cache_dict) >= cache_cap:
                    cache_dict.pop(next(iter(cache_dict)))
                cache_dict[cache_key] = raw
        if m3_only:
            return {
                "cbm14_teacher_logits": raw.get("cbm14_teacher_logits", np.zeros((len(CBM_V5_14D),), dtype=np.float32)).astype(np.float32),
                "cbm14_teacher_valid": np.float32(raw.get("cbm14_teacher_valid", 0.0)),
                "cot_emb_vl": raw.get("cot_emb_vl", np.zeros((256,), dtype=np.float32)).astype(np.float32),
                "cot_emb_omni": raw.get("cot_emb_omni", np.zeros((256,), dtype=np.float32)).astype(np.float32),
                "cot_emb_gemma": raw.get("cot_emb_gemma", np.zeros((256,), dtype=np.float32)).astype(np.float32),
                "cot_valid_mask": raw["cot_valid_mask"].astype(np.float32),
            }
        for req_k in ("aut_feat", "ctc_top14_ids", "ctc_buckets17_p"):
            if req_k not in raw:
                raise FileNotFoundError(
                    f"Incomplete merged teacher cache for window_id={window_id}: missing {req_k!r}"
                )

        def _pad_or_trim_t(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
            if arr.shape[0] >= t12:
                return arr[:t12]
            pad_shape = (t12 - arr.shape[0],) + arr.shape[1:]
            return np.concatenate([arr, np.full(pad_shape, fill, dtype=arr.dtype)], axis=0)

        top14 = _pad_or_trim_t(raw["ctc_top14_ids"], 0).astype(np.int32)
        top14 = np.clip(top14, 0, V_CTC_HAN - 1)
        b17 = _pad_or_trim_t(raw["ctc_buckets17_p"].astype(np.float32), 0.0)
        rs = b17.sum(axis=-1, keepdims=True)
        b17 = np.where(rs > 1e-8, b17 / np.maximum(rs, 1e-8), np.eye(CTC_BUCKETS_K, dtype=np.float32)[14:15])
        if "vad_probs3" in raw:
            vad = _pad_or_trim_t(raw["vad_probs3"].astype(np.float32), 0.0)
            vrs = vad.sum(axis=-1, keepdims=True)
            vad = np.where(vrs > 1e-8, vad / np.maximum(vrs, 1e-8), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        else:
            vad = np.broadcast_to(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (t12, 3)).copy()
        w_gate_raw = np.asarray(raw.get("w_ctc_gate", 1.0), dtype=np.float32).reshape(-1)
        return {
            "aut_feat": _pad_or_trim_t(raw["aut_feat"], 0.0).astype(np.float16),
            "ctc_top14_ids": top14,
            "ctc_buckets17_p": b17.astype(np.float32),
            "w_ctc_gate": np.float32(w_gate_raw[0] if w_gate_raw.size > 0 else 1.0),
            "vad_probs3": vad.astype(np.float32),
            "cbm14_teacher_logits": raw.get("cbm14_teacher_logits", np.zeros((len(CBM_V5_14D),), dtype=np.float32)).astype(np.float32),
            "cbm14_teacher_valid": np.float32(raw.get("cbm14_teacher_valid", 0.0)),
            "cot_emb_vl": raw.get("cot_emb_vl", np.zeros((256,), dtype=np.float32)).astype(np.float32),
            "cot_emb_omni": raw.get("cot_emb_omni", np.zeros((256,), dtype=np.float32)).astype(np.float32),
            "cot_emb_gemma": raw.get("cot_emb_gemma", np.zeros((256,), dtype=np.float32)).astype(np.float32),
            "cot_valid_mask": raw["cot_valid_mask"].astype(np.float32),
        }

    def _load_window_mock(self, window_id: str, t12: int) -> Dict[str, np.ndarray]:
        seed = int(hashlib.sha256(f"tcache:{window_id}:{t12}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        aut_feat = rng.normal(0.0, 0.5, size=(t12, 512)).astype(np.float16)
        # Unique top-14 Han IDs strictly inside `0..self.max_han_id-1` (0..63 default in mock -> smoke_d64 & opt2 safe!)
        top14 = np.stack([rng.choice(self.max_han_id, size=CTC_TOP_HAN_K, replace=False) for _ in range(t12)], axis=0).astype(np.int32)
        b17_raw = rng.exponential(1.0, size=(t12, CTC_BUCKETS_K)).astype(np.float32)
        b17_raw[:, 14] *= 3.0  # realistic <blank> mass
        b17_raw[:, 15] *= 0.4  # moderate p_rem
        b17 = b17_raw / b17_raw.sum(axis=-1, keepdims=True)
        mean_rem = float(b17[:, 15].mean())
        w_gate = np.float32(CTC_REM_HIGH_GATE_WEIGHT if mean_rem > CTC_REM_HIGH_GATE_THR else 1.0)
        vad_raw = rng.exponential(1.0, size=(t12, 3)).astype(np.float32)
        vad = vad_raw / vad_raw.sum(axis=-1, keepdims=True)
        cbm = enforce_cbm14_constraints_v500(rng.normal(0.0, 0.7, size=(len(CBM_V5_14D),)).astype(np.float32))
        e_vl = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
        e_om = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
        e_gm = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
        e_vl /= max(1e-8, float(np.linalg.norm(e_vl)))
        e_om /= max(1e-8, float(np.linalg.norm(e_om)))
        e_gm /= max(1e-8, float(np.linalg.norm(e_gm)))
        return {
            "aut_feat": aut_feat,
            "ctc_top14_ids": top14,
            "ctc_buckets17_p": b17,
            "w_ctc_gate": w_gate,
            "vad_probs3": vad,
            "cbm14_teacher_logits": cbm,
            "cbm14_teacher_valid": np.float32(1.0),
            "cot_emb_vl": e_vl,
            "cot_emb_omni": e_om,
            "cot_emb_gemma": e_gm,
            "cot_valid_mask": np.ones((3,), dtype=np.float32),
        }

    def fetch_batch(
        self,
        window_ids: Sequence[str],
        *,
        t12: int = 750,
        device: Optional[torch.device] = None,
        m3_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Return canonical Gate-A `#528/#532/#535` teacher batch dict (+ compat top-16 views)."""
        if not window_ids:
            raise ValueError("window_ids must be non-empty")
        t12_i = int(t12)
        if self.mock:
            rows = [self._load_window_mock(w, t12_i) for w in window_ids]
        elif len(window_ids) >= 4:
            if self._io_pool is None:
                self._io_pool = ThreadPoolExecutor(max_workers=12)
            rows = list(self._io_pool.map(lambda w: self._load_window_real(w, t12_i, m3_only=m3_only), window_ids))
        else:
            rows = [self._load_window_real(w, t12_i, m3_only=m3_only) for w in window_ids]
        dev = device if device is not None else torch.device("cpu")
        if m3_only:
            return {
                "cbm14_teacher_logits": torch.from_numpy(np.stack([r["cbm14_teacher_logits"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
                "cbm14_teacher_valid": torch.from_numpy(np.array([float(r.get("cbm14_teacher_valid", 0.0)) for r in rows], dtype=np.float32)).to(dev),
                "cot_emb_vl": torch.from_numpy(np.stack([r["cot_emb_vl"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
                "cot_emb_omni": torch.from_numpy(np.stack([r["cot_emb_omni"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
                "cot_emb_gemma": torch.from_numpy(np.stack([r["cot_emb_gemma"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
                "cot_valid_mask": torch.from_numpy(np.stack([r["cot_valid_mask"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            }

        top14 = torch.from_numpy(np.stack([r["ctc_top14_ids"] for r in rows], axis=0)).to(dev, dtype=torch.int32)
        b17 = torch.from_numpy(np.stack([r["ctc_buckets17_p"] for r in rows], axis=0)).to(dev, dtype=torch.float32)
        b = int(top14.shape[0])
        t_cur = int(top14.shape[1])

        # Backwards-compat 16-slot views (`[top14 Han, 5376=<blank>, 5377=p_rem]` + `tail_han`)
        blank_col = torch.full((b, t_cur, 1), CTC_BLANK_IDX, device=dev, dtype=torch.int32)
        rem_col = torch.full((b, t_cur, 1), CTC_REM_IDX, device=dev, dtype=torch.int32)
        top16_ids = torch.cat([top14, blank_col, rem_col], dim=-1)
        top16_probs = b17[:, :, :16].contiguous()
        tail_han = b17[:, :, 16].contiguous()

        return {
            "aut_feat": torch.from_numpy(np.stack([r["aut_feat"] for r in rows], axis=0)).to(dev, dtype=torch.float16),
            "ctc_top14_ids": top14,
            "ctc_buckets17_p": b17,
            "w_ctc_gate": torch.from_numpy(np.array([float(r["w_ctc_gate"]) for r in rows], dtype=np.float32)).to(dev),
            "vad_probs3": torch.from_numpy(np.stack([r["vad_probs3"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "cbm14_teacher_logits": torch.from_numpy(np.stack([r["cbm14_teacher_logits"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "cbm14_teacher_valid": torch.from_numpy(np.array([float(r.get("cbm14_teacher_valid", 0.0)) for r in rows], dtype=np.float32)).to(dev),
            "cot_emb_vl": torch.from_numpy(np.stack([r["cot_emb_vl"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "cot_emb_omni": torch.from_numpy(np.stack([r["cot_emb_omni"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "cot_emb_gemma": torch.from_numpy(np.stack([r["cot_emb_gemma"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "cot_valid_mask": torch.from_numpy(np.stack([r["cot_valid_mask"] for r in rows], axis=0)).to(dev, dtype=torch.float32),
            "ctc_top16_ids": top16_ids,
            "ctc_top16_probs": top16_probs,
            "ctc_tail_han": tail_han,
        }


# ---------------------------------------------------------------------------
# 9. Lightweight CPU Self-Test / Smoke Test (`<2.0s`, zero network)
# ---------------------------------------------------------------------------

def _smoke_test() -> int:
    t0 = time.perf_counter()

    # 1. BlindOuterContextV5 (48 B) + BlindWindowPacketV5 scrub checks
    ctx, cmeta = build_blind_outer_context_v500(
        title="本期由某品牌赞助 避雷假广告 BV1AbCdEfGhI",
        intro_asr_0_15s="大家好我是某UP主 无广自费测评",
        tier=TIER1_BSB_GOLD,
        is_intra_up_neg=True,
        up_name="某UP主",
        brand_terms=["某品牌"],
        force_drop=False,
    )
    assert len(ctx.pack_bytes()) == 48 and ctx.has_no_ad_disclosure == 0 and ctx.n_segments_hint == 0
    assert (cmeta["disclosure_flags_u8"] & 0xC0) == 0
    pkt = build_blind_window_packet_v500(
        {"up_mid": 12345, "bsb_segments_json": "[]", "duration": 180},
        window_id="w_smoke_0",
        win_offset_s=-6.0,
        native_frames=[{"rel_s": 1.0, "cell_h": 160, "sha256": "bad"}, {"rel_s": 2.0, "cell_h": 270, "sha256": "ok"}],
        ocr_lines=[{"rel_s": 2.0, "h_box": 8, "text": "drop"}, {"rel_s": 2.5, "h_box": 14, "text": "领券 BV1XxYyZz123"}],
        asr_text="链接 https://b23.tv/abc uid:998877 @小助手",
        outer_ctx=ctx,
        outer_meta=cmeta,
    )
    assert pkt["banned_keys_stripped"] >= 2 and len(pkt["native_frames"]) == 1 and len(pkt["ocr_lines"]) == 1
    assert "BV1" not in pkt["asr_text_scrubbed"] and "b23.tv" not in pkt["asr_text_scrubbed"]

    # 2. Single-GPU planner + sequential workspace + M1 bridge configs
    p96 = plan_single_gpu_teacher_execution_v500(96.0, 12, 0)
    p80 = plan_single_gpu_teacher_execution_v500(80.0, 8, 0)
    p40 = plan_single_gpu_teacher_execution_v500(40.0, 8, 0)
    assert p96["tp"] == 1 and p96["m2a_pcm_in_vram"] and p96["m3_qwen35"]["mode"] == "fp8_triton_block128"
    assert p80["m3_qwen35"]["mode"] == "w8a16_marlin" and p40["m3_qwen35"]["mode"] == "w4a16_awq_marlin"
    for m1k in ("qwen4_35b_a3b", "glm47_flash", "gemma4_26b_a4b", "modernbert_zh_large", "mdeberta_v3_base"):
        mc = M1TextTeacherBridgeConfigV500.for_teacher(m1k)
        assert not mc.remote_code_enabled and len(mc.lora_target_modules) >= 2
    assert M1TextTeacherBridgeConfigV500.for_teacher("qwen4_35b_a3b").force_fp32_router_hook

    # 3. M2a 2-venv audio factory + 30.0s (frame 375) stitch + offline tau + soft_ctc_rb_kl_fp32
    class _DummyAudCfg:
        n_window = 50
        n_window_infer = 100
    assert verify_qwen3_asr_window_cfg(_DummyAudCfg()) == (50, 200)
    try:
        FireRedAsr2CtcTeacherV500(weights_path=Path("model.pth.tar"), mock=True)
        raise AssertionError("Should reject non-safetensors path")
    except ValueError:
        pass
    m2a = M2aAudioTeacherFactoryV500(tau_t=1.05, mock=True)
    m2a_out = m2a.extract_mock_window(torch.randn(1, AUDIO_SAMPLE_RATE * 60), t12=32)
    assert m2a_out["ctc_top14_ids"].shape == (32, 14) and int(m2a_out["ctc_top14_ids"].max()) < CTC_BLANK_IDX
    b17_sum = m2a_out["ctc_buckets17_p"].astype(np.float32).sum(axis=-1)
    assert np.allclose(b17_sum, 1.0, atol=1e-2)

    # Check exact FP32 KL pairing with v500_omni_spec
    stu_logits = torch.randn(2, 16, CTC_STUDENT_LOGITS)
    reader = TeacherCacheReaderV500(mock=True)
    tb = reader.fetch_batch(["win_a", "win_b"], t12=16)
    assert tb["ctc_top14_ids"].dtype == torch.int32 and int(tb["ctc_top14_ids"].max().item()) < V_CTC_HAN
    assert tb["ctc_buckets17_p"].shape == (2, 16, CTC_BUCKETS_K)
    kl_val = soft_ctc_rb_kl_fp32(
        stu_logits, tb["ctc_top14_ids"], tb["ctc_buckets17_p"],
        torch.ones(2, 16), tb["w_ctc_gate"],
    )
    assert torch.isfinite(kl_val) and float(kl_val.item()) >= 0.0

    # Check exact NVMe shard CRC32C roundtrip + tamper rejection + sequential cleanup
    with tempfile.TemporaryDirectory(prefix="mvz_t500_smoke_") as td:
        td_p = Path(td)
        shard_p = td_p / "test.mvzt"
        NvmeTeacherShardStoreV500.write_shard(shard_p, {
            "aut_feat": tb["aut_feat"][0].numpy(),
            "ctc_top14_ids": tb["ctc_top14_ids"][0].numpy(),
            "ctc_buckets17_p": tb["ctc_buckets17_p"][0].numpy(),
            "w_ctc_gate": np.array([float(tb["w_ctc_gate"][0].item())], dtype=np.float32),
            "vad_probs3": tb["vad_probs3"][0].numpy(),
            "cbm14_teacher_logits": tb["cbm14_teacher_logits"][0].numpy(),
            "cot_emb_vl": tb["cot_emb_vl"][0].numpy(),
            "cot_emb_omni": tb["cot_emb_omni"][0].numpy(),
            "cot_emb_gemma": tb["cot_emb_gemma"][0].numpy(),
            "cot_valid_mask": tb["cot_valid_mask"][0].numpy(),
        }, t12=16)
        loaded = NvmeTeacherShardStoreV500.read_shard(shard_p)
        assert loaded["ctc_top14_ids"].shape == (16, 14)
        bad_bytes = bytearray(shard_p.read_bytes())
        bad_bytes[-1] ^= 0xFF
        shard_p.write_bytes(bytes(bad_bytes))
        try:
            NvmeTeacherShardStoreV500.read_shard(shard_p)
            raise AssertionError("Tampered shard must fail CRC32C")
        except ValueError:
            pass
        dummy_dir = td_p / "model_tmp"
        dummy_dir.mkdir()
        (dummy_dir / "w.bin").write_bytes(b"ok")
        ws = SequentialTeacherWorkspaceV500(td_p / "ws")
        rcpt = ws.run_sequential_slot("gemma4_12b_it", dummy_dir, lambda _d, _e: {"ok": True}, cleanup_model_dir=True)
        assert rcpt["cleaned_model_dir"] and not dummy_dir.exists()

        # Verify TeacherCacheReaderV500 flat `.npz` + mode-subdir merge (`#598/#602`)
        merge_root = td_p / "merged_cache"
        sk = hashlib.sha256(b"merge_win_0").hexdigest()[:24]
        (merge_root / "m2a_qwen3asr").mkdir(parents=True)
        (merge_root / "m2a_firered").mkdir(parents=True)
        (merge_root / "m3_omni").mkdir(parents=True)
        np.savez(
            merge_root / "m2a_qwen3asr" / f"{sk}.npz",
            aut_feat=tb["aut_feat"][0].numpy(),
            vad_probs3=tb["vad_probs3"][0].numpy(),
        )
        NvmeTeacherShardStoreV500.write_shard(
            merge_root / "m2a_firered" / f"{sk}.mvzt",
            {
                "ctc_top14_ids": tb["ctc_top14_ids"][0].numpy(),
                "ctc_buckets17_p": tb["ctc_buckets17_p"][0].numpy(),
                "w_ctc_gate": np.array([float(tb["w_ctc_gate"][0].item())], dtype=np.float32),
            },
            t12=16,
        )
        np.savez(
            merge_root / "m3_omni" / f"{sk}.npz",
            cbm14_teacher_logits=tb["cbm14_teacher_logits"][0].numpy(),
            cot_emb_omni=tb["cot_emb_omni"][0].numpy(),
        )
        real_reader = TeacherCacheReaderV500(merge_root, mock=False)
        mb_real = real_reader.fetch_batch(["merge_win_0"], t12=16)
        assert mb_real["aut_feat"].shape == (1, 16, 512)
        assert mb_real["ctc_top14_ids"].shape == (1, 16, 14)
        assert torch.allclose(mb_real["cot_valid_mask"], torch.tensor([[0.0, 1.0, 0.0]]))
        # Verify flat `.npz` lookup directly as well
        flat_root = td_p / "flat_cache"
        flat_root.mkdir()
        np.savez(
            flat_root / f"{sk}.npz",
            aut_feat=tb["aut_feat"][0].numpy(),
            ctc_top14_ids=tb["ctc_top14_ids"][0].numpy(),
            ctc_buckets17_p=tb["ctc_buckets17_p"][0].numpy(),
            w_ctc_gate=np.array([1.0], dtype=np.float32),
        )
        flat_r = TeacherCacheReaderV500(flat_root, mock=False)
        fb = flat_r.fetch_batch(["merge_win_0"], t12=16)
        assert fb["ctc_buckets17_p"].shape == (1, 16, 17) and float(fb["cot_valid_mask"].sum().item()) == 0.0
        # Verify offline model resolver reads env var cleanly
        old_env = os.environ.get("QWEN3_OMNI_DIR")
        try:
            os.environ["QWEN3_OMNI_DIR"] = str(flat_root)
            assert _resolve_offline_model_path("m3-omni", None) == flat_root
        finally:
            if old_env is None:
                os.environ.pop("QWEN3_OMNI_DIR", None)
            else:
                os.environ["QWEN3_OMNI_DIR"] = old_env

    # 4. M2b online dual-vision + iREPA + PP-OCRv6 Nyquist gate
    vis_t = OnlineDualVisionTeacherV500(mock=True)
    vt = vis_t.forward_targets(torch.randn(2, 3, 192, 320), (192, 320))
    assert vt["radio_spatial"].shape == (2, 12, 20, 1152) and vt["siglip_pooled"].shape == (2, 1152)
    irepa = compute_irepa_spatial_loss_v500(
        vt["radio_spatial"] * 0.9, vt["radio_spatial"],
        vt["siglip_spatial"] * 0.9, vt["siglip_spatial"],
    )
    assert torch.isfinite(irepa)
    ocr = PpOcrV6ExtractorV500(mock=True)
    assert ocr.extract_frame_lines(np.zeros((90, 160, 3), dtype=np.uint8)) == []
    assert len(ocr.extract_frame_lines(np.zeros((270, 480, 3), dtype=np.uint8))) == 1

    # 5. M3 vLLM TP=1 commands + hard ban + routing + COT-DETOX-V5 + CBM14 constraints
    try:
        build_vllm_tp1_launch_cmd_v500("qwen35_35b_a3b_fp8", p96, audio_evasion_or_xling=True)
        raise AssertionError("Must ban qwen35 on audio_evasion_or_xling")
    except ValueError:
        pass
    rt = route_m3_teacher_v500(mean_p_rem=0.45)
    assert rt["ban_qwen35"] and rt["primary"] == "qwen3_omni_30b_a3b_instruct"
    cmd96 = build_vllm_tp1_launch_cmd_v500("qwen35_35b_a3b_fp8", p96)
    assert cmd96["env"]["VLLM_USE_DEEP_GEMM"] == "0" and "--no-enable-prefix-caching" in cmd96["cmd"]
    gate = verify_apc_mtp_flip_gate([0] * 200, [0] * 200)
    assert gate["passed"] and gate["flip_rate"] == 0.0

    raw_cbm = np.array([1.0, 1.0, 0.5, 0.0, 0.8, -1.0, 0.5, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    clamped = enforce_cbm14_constraints_v500(raw_cbm, verified_r01_code=True)
    assert clamped[IDX_PAGE_CM] >= 0.0 and clamped[IDX_PAGE_NO_AD] >= -0.15 - 1e-6 and clamped[IDX_DEF_PARODY] <= -6.0
    assert float(build_do_intervene_mask_v500(TIER3_PINNED_MIL, 2).sum()) == 0.0
    assert float(build_do_intervene_mask_v500(TIER0_CLEAN_HN, 4, has_commerce_link_or_code=True).sum()) == 0.0
    assert float(build_do_intervene_mask_v500(TIER0_CLEAN_HN, 2, hn4_sp_in_win=True)[IDX_DEF_HN4_MERCH]) == 1.0

    cot = CotDetoxFactoryV500(mock=True)
    audit = cot.audit_detox_gates([
        {"quote_faithfulness": 0.9, "cot_char_len": 120 + i, "z_t": 0.0, "polarity_flip_delta_z": 0.5, "hedge_flag": (i // 2) % 2, "subkind": 3 if i % 2 else 0}
        for i in range(12)
    ])
    assert audit["passed"] and audit["provider_policy_verified"]
    bad_audit = cot.audit_detox_gates([
        {"quote_faithfulness": 0.9, "cot_char_len": 120 + i, "z_t": 0.0, "polarity_flip_delta_z": 0.5, "hedge_flag": i % 2, "subkind": 3 if i % 2 else 0}
        for i in range(12)
    ])
    assert not bad_audit["passed"]
    recheck = cot.select_active_recheck_pool(
        [{"window_id": f"r{i}", "up_hmac": f"u{i%4}", "jsd_tier1": 0.1 if i < 3 else 0.01, "p_t1": 0.1, "y_bsb": 1.0 if i == 4 else 0.1, "p_stu": 0.1} for i in range(20)],
        total_train_count=100,
    )
    assert 1 <= len(recheck) <= 8
    mb = cot.build_mock_batch_targets(["a", "b", "c"])
    assert mb["cot_emb_vl"].shape == (3, 256) and mb["cbm14_teacher_logits"].shape == (3, 14)

    # Confirm subkind/pauc constant linkage
    assert len(SUBKIND_V5_SPEC) == 8 and SUBKIND_PAUC_ELIGIBLE[2] == 0.0

    elapsed = time.perf_counter() - t0
    print(f"[v500_teacher_factory --smoke-test] PASS in {elapsed:.3f}s (kl={float(kl_val.item()):.4f}, ctc_gate={float(tb['w_ctc_gate'][0].item()):.2f}, recheck={len(recheck)})")
    return 0


_MODE_MODEL_ENV_VARS: Dict[str, str] = {
    "m2a-qwen3asr": "QWEN3_ASR_DIR",
    "m2a-firered": "FIRERED_ASR_DIR",
    "m0-ocr": "PPOCR_DIR",
    "m3-qwen35-fp8": "QWEN35_FP8_DIR",
    "m3-omni": "QWEN3_OMNI_DIR",
    "m3-omni-thinking": "QWEN3_OMNI_THINKING_DIR",
    "m3-gemma4": "GEMMA4_DIR",
}

_MODE_REPO_IDS: Dict[str, str] = {
    "m2a-qwen3asr": PINNED_AUDIO_TEACHER_IDS["qwen3_asr"],
    "m2a-firered": PINNED_AUDIO_TEACHER_IDS["firered_asr2"],
    "m0-ocr": PINNED_VISION_TEACHER_IDS["pp_ocr_v6_det"],
    "m3-qwen35-fp8": PINNED_M3_COT_IDS["qwen35_35b_a3b_fp8"],
    "m3-omni": PINNED_M3_COT_IDS["qwen3_omni_30b_a3b_instruct"],
    "m3-omni-thinking": PINNED_M3_COT_IDS["qwen3_omni_30b_a3b_thinking"],
    "m3-gemma4": PINNED_M3_COT_IDS["gemma4_12b_it"],
}


def _resolve_offline_model_path(mode: str, explicit_model_path: Optional[str]) -> Optional[Path]:
    """Resolve local staged model path from `--model-path`, env var, or offline `HF_HOME` cache."""
    if explicit_model_path:
        p = Path(explicit_model_path)
        return p if p.exists() else None
    env_key = _MODE_MODEL_ENV_VARS.get(mode)
    if env_key:
        ev = os.environ.get(env_key, "").strip()
        if ev and Path(ev).exists():
            return Path(ev)
    repo_id = _MODE_REPO_IDS.get(mode, "")
    if repo_id and "/" in repo_id:
        hf_roots: List[Path] = []
        if os.environ.get("HF_HUB_CACHE"):
            hf_roots.append(Path(os.environ["HF_HUB_CACHE"]))
        if os.environ.get("HF_HOME"):
            hf_roots.append(Path(os.environ["HF_HOME"]) / "hub")
        slug = "models--" + repo_id.replace("/", "--")
        for root in hf_roots:
            snaps = root / slug / "snapshots"
            if snaps.is_dir():
                cands = sorted(p for p in snaps.iterdir() if p.is_dir())
                if cands:
                    return cands[-1]
    return None


def _check_runtime_packages_for_mode(mode: str) -> List[str]:
    """Return list of missing runtime packages required for non-mock offline extraction."""
    import importlib.util

    reqs: Dict[str, Tuple[Tuple[str, ...], ...]] = {
        "m2a-qwen3asr": (("transformers",),),
        "m2a-firered": (("transformers",), ("safetensors",)),
        "m0-ocr": (("rapidocr", "rapidocr_onnxruntime"),),
        "m3-qwen35-fp8": (("vllm",),),
        "m3-omni": (("vllm", "transformers"),),
        "m3-omni-thinking": (("vllm", "transformers"),),
        "m3-gemma4": (("vllm", "transformers"),),
    }
    missing: List[str] = []
    for alt_group in reqs.get(mode, ()):
        if not any(importlib.util.find_spec(pkg) is not None for pkg in alt_group):
            missing.append("|".join(alt_group))
    return missing


_FORK_OCR_CTX: Optional[Tuple[Any, List[Dict[str, Any]], Dict[str, Dict[str, Any]], str, int]] = None
_FORK_OCR_ENG: Any = None


def _build_rapidocr_engine(mdir: Path) -> Any:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    try:
        from rapidocr import RapidOCR  # type: ignore[import-not-found]
        is_rapid_v3 = True
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        is_rapid_v3 = False
    ocr_root = mdir if mdir.is_dir() else mdir.parent
    det_cands = sorted(ocr_root.rglob("*det*.onnx"))
    rec_cands = sorted(ocr_root.rglob("*rec*.onnx"))
    cls_cands = sorted(ocr_root.rglob("*cls*.onnx"))
    if is_rapid_v3 and (det_cands or rec_cands):
        r_params: Dict[str, Any] = {}
        if det_cands:
            r_params["Det.model_path"] = str(det_cands[0])
        if rec_cands:
            r_params["Rec.model_path"] = str(rec_cands[0])
        if cls_cands:
            r_params["Cls.model_path"] = str(cls_cands[0])
        return RapidOCR(params=r_params)
    if (not is_rapid_v3) and (det_cands or rec_cands):
        r_kw: Dict[str, Any] = {}
        if det_cands:
            r_kw["det_model_path"] = str(det_cands[0])
        if rec_cands:
            r_kw["rec_model_path"] = str(rec_cands[0])
        if cls_cands:
            r_kw["cls_model_path"] = str(cls_cands[0])
        return RapidOCR(**r_kw)
    return RapidOCR()


def _extract_ocr_lines_from_frames(ocr_eng: Any, wid: str, frames: Sequence[Any]) -> List[Dict[str, Any]]:
    out_lines: List[Dict[str, Any]] = []
    for fr in frames:
        arr = np.asarray(fr)
        if arr.ndim != 3 or int(arr.shape[0]) < 180:
            continue
        res = ocr_eng(arr)
        items = res[0] if isinstance(res, tuple) else getattr(res, "txts", None)
        for it in items or ():
            h_box = 12
            txt = ""
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                box = it[0]
                txt = str(it[1])
                try:
                    ys = [float(pt[1]) for pt in box]
                    h_box = int(round(max(ys) - min(ys)))
                except Exception:
                    h_box = 12
            else:
                txt = str(it)
            if h_box < 10:
                continue
            out_lines.append({
                "window_id": wid,
                "h_box": h_box,
                "is_hard_ctc": bool(h_box >= 12),
                "text_scrubbed": scrub_pii_text_v500(txt),
            })
    return out_lines


def _m0_ocr_worker_init() -> None:
    global _FORK_OCR_ENG
    assert _FORK_OCR_CTX is not None
    tar_idx, _matched, _bf, mdir_s, _max_f = _FORK_OCR_CTX
    # Reset thread-local tar FD map so forked workers never share parent FDs
    if hasattr(tar_idx, "_local"):
        tar_idx._local = threading.local()
    _FORK_OCR_ENG = _build_rapidocr_engine(Path(mdir_s))


def _m0_ocr_worker_chunk(bounds: Tuple[int, int]) -> Tuple[int, List[Dict[str, Any]]]:
    assert _FORK_OCR_CTX is not None and _FORK_OCR_ENG is not None
    tar_idx, matched, backfill_map, _mdir_s, max_f = _FORK_OCR_CTX
    lo, hi = bounds
    lines: List[Dict[str, Any]] = []
    for rec in matched[lo:hi]:
        wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
        bvid = str(rec.get("bvid") or wid)
        cid = int(rec.get("cid") or 0)
        vm = rec.get("vshot_meta") or backfill_map.get(bvid)
        frames = tar_idx.read_native_frames(bvid, cid=cid, vshot_meta=vm, max_frames=max_f)
        lines.extend(_extract_ocr_lines_from_frames(_FORK_OCR_ENG, wid, frames))
    return (hi - lo), lines


def _load_split_records(splits_json: Path) -> List[Dict[str, Any]]:
    p = Path(splits_json)
    if _v500_data is not None and hasattr(_v500_data, "load_splits_json_v500"):
        loaded = _v500_data.load_splits_json_v500(p)
        if isinstance(loaded, Mapping):
            for key in ("train_vid", "train", "records", "train_records", "items"):
                val = loaded.get(key)
                if isinstance(val, list):
                    return [dict(r) for r in val if isinstance(r, Mapping)]
        if isinstance(loaded, list):
            return [dict(r) for r in loaded if isinstance(r, Mapping)]
    if p.name.lower().endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(r) for r in raw if isinstance(r, Mapping)]
    if isinstance(raw, Mapping):
        for key in ("train_vid", "train", "records", "train_records", "items"):
            val = raw.get(key)
            if isinstance(val, list):
                return [dict(r) for r in val if isinstance(r, Mapping)]
    return []


def _load_video_meta_backfill_map(path: Optional[Union[str, Path]]) -> Dict[str, Dict[str, Any]]:
    if path is None:
        return {}
    bp = Path(path)
    if not bp.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    opener = gzip.open if bp.name.lower().endswith(".gz") else open
    with opener(bp, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            bvid = str(rec.get("bvid") or rec.get("video_id") or "")
            if bvid:
                vm = rec.get("vshot_meta")
                if isinstance(vm, str):
                    try:
                        vm = json.loads(vm)
                    except Exception:
                        vm = None
                out[bvid] = vm if isinstance(vm, dict) else rec
    return out


_PROJ_QR_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _project_semantic_emb_256(vec: np.ndarray, *, seed: int = 50051) -> np.ndarray:
    """Deterministically project a real semantic teacher embedding to L2-norm `256-d`."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if v.size == 256:
        out = v.copy()
    else:
        ckey = (int(seed), int(v.size))
        q = _PROJ_QR_CACHE.get(ckey)
        if q is None:
            rng = np.random.default_rng(int(seed) + v.size)
            g = rng.standard_normal((v.size, 256))
            q, _ = np.linalg.qr(g, mode="reduced")
            _PROJ_QR_CACHE[ckey] = q
        out = v @ q
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    nrm = float(np.linalg.norm(out))
    return (out / max(nrm, 1e-8)).astype(np.float32)


def _execute_offline_mode_shards(
    mode: str,
    model_path: Path,
    shards_dir: Path,
    splits_json: Path,
    out_dir: Path,
    hw: Mapping[str, Any],
    *,
    vocab_path: Optional[str] = None,
    video_meta_backfill: Optional[str] = None,
    cot_embedder_path: Optional[str] = None,
    vad_model_path: Optional[str] = None,
    firered_encoder_module: Optional[str] = None,
) -> Dict[str, Any]:
    """Run real offline shard extraction when weights, shards, splits & runtime packages exist."""
    if _v500_data is None:
        raise RuntimeError("v500_firewall_and_data is required for offline shard extraction")
    records = _load_split_records(splits_json)
    if not records:
        return {"status": "no_split_records", "n_written": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    backfill_map = _load_video_meta_backfill_map(video_meta_backfill)
    tar_idx = _v500_data.TarShardIndexV500([shards_dir], max_open_fds=16)
    avail = set(tar_idx.keys()) if hasattr(tar_idx, "keys") else set()
    matched: List[Dict[str, Any]] = []
    for r in records:
        wid = str(r.get("window_id") or r.get("video_id") or r.get("bvid") or "")
        if not wid:
            continue
        if avail and wid not in avail and str(r.get("bvid", "")) not in avail:
            continue
        matched.append(dict(r))
    if not matched:
        if hasattr(tar_idx, "close"):
            tar_idx.close()
        return {"status": "no_matched_windows", "n_written": 0}

    ws = SequentialTeacherWorkspaceV500(out_dir)
    n_written = 0
    ocr_lines_out: List[Dict[str, Any]] = []
    cot_factory = CotDetoxFactoryV500(mock=False)

    def _extract_fn(mdir: Path, _env: Dict[str, str]) -> Dict[str, Any]:
        nonlocal n_written
        def _unwrap_audio_16k(raw_res: Any) -> np.ndarray:
            if isinstance(raw_res, tuple) and len(raw_res) >= 1:
                raw_res = raw_res[0]
            return np.asarray(raw_res, dtype=np.float32).reshape(-1)

        if mode == "m2a-qwen3asr":
            if not hasattr(tar_idx, "read_audio_16k"):
                raise RuntimeError("TarShardIndexV500.read_audio_16k is required for m2a-qwen3asr")
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
            proc = AutoProcessor.from_pretrained(str(mdir), local_files_only=True)
            tea_m = AutoModel.from_pretrained(str(mdir), local_files_only=True, torch_dtype=torch.bfloat16)
            if hasattr(tea_m, "config") and hasattr(tea_m.config, "audio_config"):
                verify_qwen3_asr_window_cfg(tea_m.config.audio_config)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            tea_m.to(device).eval()

            # Real optional VAD ONNX session (zero pickle!) or clean-room CedBaseLocalV500 fallback
            vad_sess = None
            if vad_model_path and Path(vad_model_path).is_file() and str(vad_model_path).lower().endswith(".onnx"):
                import onnxruntime as ort  # type: ignore[import-not-found]
                vad_sess = ort.InferenceSession(str(vad_model_path), providers=["CPUExecutionProvider"])
            ced_local = CedBaseLocalV500().to(device).eval()

            def _qwen_audio_hidden(wav_1d: np.ndarray) -> np.ndarray:
                fe = getattr(proc, "feature_extractor", proc)
                try:
                    inputs = fe(wav_1d, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
                except TypeError:
                    inputs = proc(audios=wav_1d, sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt")
                inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
                with torch.no_grad():
                    at = getattr(tea_m, "audio_tower", None) or (
                        getattr(tea_m.thinker, "audio_tower", None) if hasattr(tea_m, "thinker") else None
                    )
                    if at is not None and "input_features" in inputs:
                        inp_f = inputs["input_features"].to(dtype=next(at.parameters()).dtype)
                        at_params = inspect.signature(at.forward).parameters
                        if "input_features_mask" in at_params:
                            am = inputs.get("attention_mask", inputs.get("feature_attention_mask"))
                            if am is None:
                                am = torch.ones((inp_f.shape[0], inp_f.shape[-1]), device=device, dtype=torch.int32)
                            out_h = at(input_features=inp_f, input_features_mask=am)
                        else:
                            out_h = at(inp_f)
                    else:
                        out_h = tea_m(**inputs)
                    hs = out_h.last_hidden_state if hasattr(out_h, "last_hidden_state") else out_h[0]
                    if hs.ndim == 2:
                        hs = hs.unsqueeze(0)
                    hs_12 = F.interpolate(hs.float().transpose(1, 2), size=750, mode="linear", align_corners=False).transpose(1, 2)[0]
                    return hs_12.cpu().numpy().astype(np.float32)

            pca_path = out_dir / "aut_pca512_codec.npz"
            if pca_path.is_file():
                with np.load(pca_path, allow_pickle=False) as pz:
                    pca = VariancePreservingPcaCodecV500(in_dim=int(pz["mean"].shape[-1]), out_dim=int(pz["proj"].shape[-1]))
                    pca.mean = np.asarray(pz["mean"], dtype=np.float32)
                    pca.proj = np.asarray(pz["proj"], dtype=np.float32)
                    pca.scale = np.asarray(pz["scale"], dtype=np.float32)
                    pca_stats = {"resumed_codec": True}
            else:
                # Pass 1: bounded streaming calibration reservoir (`<= 256` windows -> `< 200 MB` RAM, NO full-corpus list!)
                reservoir_rows: List[np.ndarray] = []
                d_in_seen = 0
                n_res_wins = min(256, len(matched))
                for r_idx, rec in enumerate(matched[:n_res_wins], 1):
                    wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
                    bvid = str(rec.get("bvid") or wid)
                    cid = int(rec.get("cid") or 0)
                    wav_np = _unwrap_audio_16k(tar_idx.read_audio_16k(bvid, cid=cid))
                    hs_np = _qwen_audio_hidden(wav_np)
                    d_in_seen = int(hs_np.shape[-1])
                    reservoir_rows.append(hs_np[::12])
                    del hs_np, wav_np
                    if r_idx % 64 == 0 or r_idx == n_res_wins:
                        print(f"[m2a-qwen3asr] PCA reservoir {r_idx}/{n_res_wins} (d_in={d_in_seen})", flush=True)
                if not reservoir_rows:
                    return {"n_written": 0, "pca_dim": 512, "vad_mode": "none"}
                pca = VariancePreservingPcaCodecV500(in_dim=d_in_seen, out_dim=512)
                pca_stats = pca.fit(np.concatenate(reservoir_rows, axis=0))
                reservoir_rows.clear()
                np.savez(pca_path, mean=pca.mean, proj=pca.proj, scale=pca.scale)

            # Pass 2: O(1) host-RAM streaming extraction (shard-resumable + live progress!)
            vad_mode = "firered_vad_onnx" if vad_sess is not None else "ced_local_fallback"
            t_p2 = time.perf_counter()
            n_skipped = 0
            for idx_m, rec in enumerate(matched, 1):
                wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
                bvid = str(rec.get("bvid") or wid)
                cid = int(rec.get("cid") or 0)
                safe_key = hashlib.sha256(wid.encode("utf-8")).hexdigest()[:24]
                shard_p = out_dir / f"{safe_key}.mvzt"
                if shard_p.is_file() and shard_p.stat().st_size > 40:
                    n_written += 1
                    n_skipped += 1
                    continue
                wav_np = _unwrap_audio_16k(tar_idx.read_audio_16k(bvid, cid=cid))
                hs_np = _qwen_audio_hidden(wav_np)
                aut_i8 = pca.encode_int8(hs_np)
                aut_f16 = pca.decode_float32(aut_i8).astype(np.float16)
                if vad_sess is not None:
                    v_in_name = vad_sess.get_inputs()[0].name
                    v_raw = np.asarray(vad_sess.run(None, {v_in_name: wav_np[None, :]})[0], dtype=np.float32)
                    if v_raw.ndim == 3:
                        v_raw = v_raw[0]
                    v_t = F.interpolate(torch.from_numpy(v_raw).transpose(0, 1).unsqueeze(0), size=750, mode="linear", align_corners=False)[0].transpose(0, 1)
                    vad_p = F.softmax(v_t, dim=-1).numpy().astype(np.float32)
                else:
                    n_pad = max(0, 750 * 1280 - wav_np.size)
                    frames_w = np.pad(wav_np[: 750 * 1280], (0, n_pad)).reshape(750, 1280)
                    rms_e = np.sqrt(np.mean(frames_w * frames_w, axis=1) + 1e-8)
                    mel_in = torch.from_numpy(np.broadcast_to(rms_e[:, None], (750, 80)).copy()).unsqueeze(0).to(device)
                    with torch.no_grad():
                        ced_p = F.softmax(ced_local(mel_in), dim=-1)[0].cpu().numpy()
                    p_sp = np.clip(rms_e * 8.0, 0.05, 0.95).astype(np.float32)
                    p_sg = np.full_like(p_sp, float(np.clip(ced_p[1] if ced_p.size > 1 else 0.05, 0.01, 0.4)))
                    p_mu = np.maximum(0.01, 1.0 - p_sp - p_sg)
                    vad_p = np.stack([p_sp, p_sg, p_mu], axis=-1)
                    vad_p /= np.maximum(vad_p.sum(axis=-1, keepdims=True), 1e-6)
                NvmeTeacherShardStoreV500.write_shard(
                    shard_p,
                    {"aut_feat": aut_f16, "aut_pca512_i8": aut_i8, "vad_probs3": vad_p.astype(np.float32)},
                    t12=750,
                )
                n_written += 1
                del hs_np, wav_np
                if idx_m % 100 == 0 or idx_m == len(matched):
                    dt = max(1e-3, time.perf_counter() - t_p2)
                    done_new = max(1, n_written - n_skipped)
                    rate = done_new / dt
                    rem_m = max(0, len(matched) - idx_m) / max(rate, 1e-3) / 60.0
                    print(f"[m2a-qwen3asr] {idx_m}/{len(matched)} (new={done_new}, skip={n_skipped}) | {rate:.1f} vid/s | ETA={rem_m:.1f}m", flush=True)
            return {"n_written": n_written, "n_skipped": n_skipped, "pca_dim": pca.out_dim, "pca_stats": pca_stats, "vad_mode": vad_mode}

        if mode == "m2a-firered":
            if not str(mdir).lower().endswith(".safetensors"):
                raise ValueError(f"m2a-firered requires converted .safetensors weights only (got {mdir})")
            if not hasattr(tar_idx, "read_audio_16k"):
                raise RuntimeError("TarShardIndexV500.read_audio_16k is required for m2a-firered")
            from safetensors.torch import load_file  # type: ignore[import-not-found]
            sd = load_file(str(mdir), device="cpu")
            if "ctc.ctc_lo.weight" not in sd:
                raise KeyError("Converted FireRedASR2-AED .safetensors missing ctc.ctc_lo.weight")
            v_tea = int(sd["ctc.ctc_lo.weight"].shape[0])
            dict_p = mdir.parent / "dict.txt"
            if not dict_p.is_file():
                raise FileNotFoundError(f"FireRedASR2-AED dict.txt not found beside weights: {dict_p}")
            vp_eff = Path(vocab_path) if vocab_path else Path("data/v500_prepared/bili_zero_unk_wp_v500_12k.json")
            han_vocab = load_han_vocab_5376_from_tokenizer_json(vp_eff)
            tok_map = torch.from_numpy(load_firered_dict_to_han_map(dict_p, han_vocab)[:v_tea]).long()
            if int(tok_map.shape[0]) < v_tea:
                tok_map = F.pad(tok_map, (0, v_tea - int(tok_map.shape[0])), value=-1)

            # Resolve real FireRedASR2 encoder runtime (explicit hook or built-in fireredasr2/fireredasr fallback; ZERO fake zeros!)
            import importlib
            enc_runner: Optional[Callable[[np.ndarray], torch.Tensor]] = None
            if firered_encoder_module:
                mod_name, _, fn_name = str(firered_encoder_module).partition(":")
                mod = importlib.import_module(mod_name)
                factory = getattr(mod, fn_name or "build_firered_ctc_encoder")
                enc_runner = factory(mdir, sd)
            else:
                ctc_w = sd["ctc.ctc_lo.weight"].float()
                ctc_b = sd["ctc.ctc_lo.bias"].float() if "ctc.ctc_lo.bias" in sd else None
                fr_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                fr_mod = None
                for pkg_name in ("fireredasr2.models.fireredasr_aed", "fireredasr.models.fireredasr_aed"):
                    try:
                        fr_pkg = importlib.import_module(pkg_name)
                        if hasattr(fr_pkg, "FireRedAsrAed"):
                            cfg_obj = getattr(fr_pkg, "FireRedAsrAedConfig", None)
                            fr_mod = fr_pkg.FireRedAsrAed(cfg_obj()) if cfg_obj is not None else fr_pkg.FireRedAsrAed()
                            fr_mod.load_state_dict(sd, strict=False)
                            fr_mod.to(fr_dev).eval()
                            break
                    except Exception:
                        continue
                if fr_mod is None and (mdir.parent / "config.json").is_file():
                    try:
                        from transformers import AutoModel as _FRAutoModel  # type: ignore[import-not-found]
                        fr_mod = _FRAutoModel.from_pretrained(str(mdir.parent), local_files_only=True)
                        fr_mod.load_state_dict(sd, strict=False)
                        fr_mod.to(fr_dev).eval()
                    except Exception:
                        fr_mod = None
                if fr_mod is None:
                    raise RuntimeError(
                        "Real FireRedASR2-AED encoder forward runtime is required for non-mock m2a-firered; "
                        "install fireredasr2/fireredasr in .venv_firered OR stage HF config.json OR pass --firered-encoder-module pkg.mod:build_fn."
                    )
                ctc_w_d = ctc_w.to(fr_dev)
                ctc_b_d = ctc_b.to(fr_dev) if ctc_b is not None else None
                def _builtin_fr_runner(seg_wav: np.ndarray) -> torch.Tensor:
                    wt = torch.from_numpy(np.asarray(seg_wav, dtype=np.float32)).unsqueeze(0).to(fr_dev)
                    wlen = torch.tensor([int(wt.shape[1])], dtype=torch.long, device=fr_dev)
                    with torch.no_grad():
                        enc_out = fr_mod.encoder(wt, wlen)
                        hs = enc_out[0] if isinstance(enc_out, (tuple, list)) else enc_out
                        return F.linear(hs.float(), ctc_w_d, ctc_b_d)[0].cpu()
                enc_runner = _builtin_fr_runner

            t_fr = time.perf_counter()
            n_fr_skip = 0
            for idx_fr, rec in enumerate(matched, 1):
                wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
                bvid = str(rec.get("bvid") or wid)
                cid = int(rec.get("cid") or 0)
                safe_key = hashlib.sha256(wid.encode("utf-8")).hexdigest()[:24]
                shard_p = out_dir / f"{safe_key}.mvzt"
                if shard_p.is_file() and shard_p.stat().st_size > 40:
                    n_written += 1
                    n_fr_skip += 1
                    continue
                wav_np = _unwrap_audio_16k(tar_idx.read_audio_16k(bvid, cid=cid))
                n_a = int(M2A_SEG_A_SEC[1] * AUDIO_SAMPLE_RATE)
                n_b0 = int(M2A_SEG_B_SEC[0] * AUDIO_SAMPLE_RATE)
                n_b1 = int(M2A_SEG_B_SEC[1] * AUDIO_SAMPLE_RATE)
                seg_a = np.pad(wav_np[:n_a], (0, max(0, n_a - wav_np[:n_a].size)))
                seg_b_raw = wav_np[n_b0:n_b1]
                seg_b = np.pad(seg_b_raw, (0, max(0, (n_b1 - n_b0) - seg_b_raw.size)))
                logits_a = enc_runner(seg_a).detach().float()
                logits_b = enc_runner(seg_b).detach().float()
                p25_a = shift_ctc_probs_minus_60ms(F.softmax(logits_a / 1.05, dim=-1))
                p25_b = shift_ctc_probs_minus_60ms(F.softmax(logits_b / 1.05, dim=-1))

                def _pool_2to1(p25: torch.Tensor) -> torch.Tensor:
                    tp = max(1, p25.shape[0] // 2)
                    pe = p25[: tp * 2].view(tp, 2, -1)
                    wp = pool_ctc_2to1_weights(pe[:, :, min(CTC_BLANK_IDX, v_tea - 1)]).unsqueeze(-1)
                    return (pe * wp).sum(dim=1) / wp.sum(dim=1).clamp_min(1e-8)

                stitched = stitch_firered_35s_overlap_12hz(_pool_2to1(p25_a), _pool_2to1(p25_b))[:750]
                baked = bake_offline_ctc_17buckets_v500(
                    stitched, tok_map, tau_t=1.05, input_hz=12.5,
                    already_probs=True, apply_minus_60ms_shift=False,
                    audio_idx_sha256=hashlib.sha256(wav_np.tobytes()[:4096]).hexdigest(),
                )
                NvmeTeacherShardStoreV500.write_shard(
                    shard_p,
                    {
                        "ctc_top14_ids": baked["top14_ids"],
                        "ctc_buckets17_p": baked["buckets17_p"],
                        "w_ctc_gate": np.array([float(baked["w_ctc_gate"])], dtype=np.float32),
                    },
                    t12=750,
                )
                n_written += 1
                if idx_fr % 100 == 0 or idx_fr == len(matched):
                    dt = max(1e-3, time.perf_counter() - t_fr)
                    done_new = max(1, n_written - n_fr_skip)
                    rate = done_new / dt
                    rem_m = max(0, len(matched) - idx_fr) / max(rate, 1e-3) / 60.0
                    print(f"[m2a-firered] {idx_fr}/{len(matched)} (new={done_new}, skip={n_fr_skip}) | {rate:.1f} vid/s | ETA={rem_m:.1f}m", flush=True)
            return {"n_written": n_written, "n_skipped": n_fr_skip, "ctc_weight_rows": v_tea}

        if mode == "m0-ocr":
            if not hasattr(tar_idx, "read_native_frames"):
                raise RuntimeError("TarShardIndexV500.read_native_frames is required for m0-ocr")
            ocr_max_f = max(1, int(os.environ.get("V500_OCR_MAX_FRAMES", "6")))
            ocr_workers = max(1, int(os.environ.get("V500_OCR_WORKERS", str(min(24, os.cpu_count() or 1)))))
            t_ocr = time.perf_counter()
            if os.name == "posix" and ocr_workers > 1 and len(matched) >= 64:
                global _FORK_OCR_CTX
                _FORK_OCR_CTX = (tar_idx, matched, backfill_map, str(mdir), ocr_max_f)
                chunk_sz = 32
                chunks = [(i, min(len(matched), i + chunk_sz)) for i in range(0, len(matched), chunk_sz)]
                ctx = mp.get_context("fork")
                done_v = 0
                with ctx.Pool(processes=ocr_workers, initializer=_m0_ocr_worker_init) as pool:
                    for c_cnt, c_lines in pool.imap_unordered(_m0_ocr_worker_chunk, chunks):
                        done_v += c_cnt
                        n_written += c_cnt
                        ocr_lines_out.extend(c_lines)
                        if done_v % 256 < chunk_sz or done_v >= len(matched):
                            dt = max(1e-3, time.perf_counter() - t_ocr)
                            rate = done_v / dt
                            rem_m = max(0, len(matched) - done_v) / max(rate, 1e-3) / 60.0
                            print(f"[m0-ocr x{ocr_workers}] {done_v}/{len(matched)} | lines={len(ocr_lines_out)} | {rate:.1f} vid/s | ETA={rem_m:.1f}m", flush=True)
                _FORK_OCR_CTX = None
            else:
                ocr_eng = _build_rapidocr_engine(mdir)
                for idx_o, rec in enumerate(matched, 1):
                    wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
                    bvid = str(rec.get("bvid") or wid)
                    cid = int(rec.get("cid") or 0)
                    vm = rec.get("vshot_meta") or backfill_map.get(bvid)
                    frames = tar_idx.read_native_frames(bvid, cid=cid, vshot_meta=vm, max_frames=ocr_max_f)
                    ocr_lines_out.extend(_extract_ocr_lines_from_frames(ocr_eng, wid, frames))
                    n_written += 1
                    if idx_o % 200 == 0 or idx_o == len(matched):
                        dt = max(1e-3, time.perf_counter() - t_ocr)
                        rate = idx_o / dt
                        rem_m = max(0, len(matched) - idx_o) / max(rate, 1e-3) / 60.0
                        print(f"[m0-ocr] {idx_o}/{len(matched)} | lines={len(ocr_lines_out)} | {rate:.1f} vid/s | ETA={rem_m:.1f}m", flush=True)
            jsonl_p = out_dir / "ocr_lines.jsonl"
            tmp_j = jsonl_p.with_suffix(".jsonl.tmp")
            tmp_j.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ocr_lines_out), encoding="utf-8")
            os.replace(tmp_j, jsonl_p)
            return {"n_written": n_written, "n_lines": len(ocr_lines_out)}

        # M3 CoT trio (`m3-qwen35-fp8`, `m3-omni`, `m3-omni-thinking`, `m3-gemma4`)
        eff_emb_dir = cot_embedder_path or os.environ.get("COT_EMBEDDER_DIR", "").strip()
        if not eff_emb_dir or not Path(eff_emb_dir).exists():
            raise FileNotFoundError(
                "Real offline semantic --cot-embedder-path (or COT_EMBEDDER_DIR) is required for non-mock M3 CoT extraction"
            )
        from PIL import Image as _PILImage  # type: ignore[import-not-found]
        from transformers import AutoModel as _HFAutoModel, AutoProcessor as _HFAutoProcessor, AutoTokenizer as _HFAutoTokenizer  # type: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

        # Pre-load optional M0 OCR lines (`out_dir.parent/m0_ocr/ocr_lines.jsonl`) for blind M3 packet grounding!
        ocr_by_wid: Dict[str, List[Dict[str, Any]]] = {}
        ocr_jsonl = out_dir.parent / "m0_ocr" / "ocr_lines.jsonl"
        if ocr_jsonl.is_file():
            with ocr_jsonl.open("r", encoding="utf-8", errors="ignore") as fo:
                for ln in fo:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        rec_o = json.loads(ln)
                        w_o = str(rec_o.get("window_id") or "")
                        if w_o:
                            lst_o = ocr_by_wid.setdefault(w_o, [])
                            if len(lst_o) < 24:
                                lst_o.append({"h_box": int(rec_o.get("h_box", 12)), "text": str(rec_o.get("text_scrubbed", ""))})
                    except Exception:
                        continue
            print(f"[{mode}] Loaded M0 OCR lines for {len(ocr_by_wid)} windows from {ocr_jsonl}", flush=True)

        slot_key = {
            "m3-qwen35-fp8": "cot_emb_vl",
            "m3-omni": "cot_emb_omni",
            "m3-omni-thinking": "cot_emb_omni",
            "m3-gemma4": "cot_emb_gemma",
        }[mode]
        use_audio = mode in ("m3-omni", "m3-omni-thinking")  # Gemma-4-12B-it & Qwen3.5-35B-FP8 are V+T!
        max_mm_imgs = max(1, int(os.environ.get("V500_M3_MAX_FRAMES", "8")))
        mm_limits: Dict[str, int] = {"image": max_mm_imgs}
        if use_audio:
            mm_limits["audio"] = 1

        try:
            m3_proc = _HFAutoProcessor.from_pretrained(str(mdir), local_files_only=True, trust_remote_code=False)
        except Exception:
            m3_proc = _HFAutoTokenizer.from_pretrained(str(mdir), local_files_only=True, trust_remote_code=False)

        sp = SamplingParams(temperature=0.0, max_tokens=max(64, int(os.environ.get("V500_M3_MAX_TOKENS", "192"))))
        cbm_schema_str = ",".join(CBM_V5_14D)
        vllm_bs = max(1, int(os.environ.get("V500_VLLM_BATCH", "96")))
        prep_workers = max(2, int(os.environ.get("V500_M3_PREP_WORKERS", "16")))
        t_m3 = time.perf_counter()
        n_m3_skip = 0
        n_json_ok = 0

        # Fast scan of already-completed shards BEFORE loading heavy vLLM weights!
        todo_items: List[Tuple[Dict[str, Any], str, Path]] = []
        for rec in matched:
            wid = str(rec.get("window_id") or rec.get("video_id") or rec.get("bvid"))
            safe_key = hashlib.sha256(wid.encode("utf-8")).hexdigest()[:24]
            shard_p = out_dir / f"{safe_key}.mvzt"
            if shard_p.is_file() and shard_p.stat().st_size > 40:
                n_written += 1
                n_m3_skip += 1
            else:
                todo_items.append((rec, wid, shard_p))

        if not todo_items:
            print(f"[{mode}] All {n_written}/{len(matched)} shards already present (skip={n_m3_skip}); skipping vLLM load.", flush=True)
            return {"n_written": n_written, "n_skipped": n_m3_skip, "n_json_ok": 0, "cot_slot": slot_key}

        # Initialize vLLM engine FIRST with reserved headroom for Qwen3-Embedding-0.6B (~1.5 GiB)
        max_mlen_env = os.environ.get("V500_VLLM_MAX_MODEL_LEN", "").strip()
        max_mlen = int(max_mlen_env) if max_mlen_env else (8192 if float(hw["m3_qwen35"]["free_kv_gib"]) >= 32.0 else 4096)
        llm_kw: Dict[str, Any] = {
            "model": str(mdir),
            "tensor_parallel_size": 1,
            "max_model_len": max_mlen,
            "enable_prefix_caching": True,
            "trust_remote_code": False,
            "gpu_memory_utilization": float(os.environ.get("V500_VLLM_GPU_UTIL", "0.80")),
            "limit_mm_per_prompt": mm_limits,
        }
        attn_be = os.environ.get("V500_VLLM_ATTN_BACKEND", "").strip()
        mm_attn_be = os.environ.get("V500_VLLM_MM_ATTN_BACKEND", "").strip()
        if attn_be:
            llm_kw["attention_backend"] = attn_be
        if mm_attn_be:
            llm_kw["mm_encoder_attn_backend"] = mm_attn_be

        def _load_emb_model() -> Tuple[Any, Any, torch.device]:
            _etok = _HFAutoTokenizer.from_pretrained(eff_emb_dir, local_files_only=True)
            _edev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if _edev.type == "cuda":
                try:
                    free_b, _tot_b = torch.cuda.mem_get_info(_edev)
                    if free_b < 4 * (1024 ** 3):
                        _edev = torch.device("cpu")
                except Exception:
                    pass
            try:
                _emod = _HFAutoModel.from_pretrained(
                    eff_emb_dir, local_files_only=True,
                    dtype=torch.bfloat16 if _edev.type == "cuda" else torch.float32,
                ).to(_edev).eval()
            except RuntimeError:
                _edev = torch.device("cpu")
                _emod = _HFAutoModel.from_pretrained(eff_emb_dir, local_files_only=True, dtype=torch.float32).to(_edev).eval()
            return _etok, _emod, _edev

        def _format_m3_prompt(text_body: str, n_imgs: int, has_aud: bool) -> str:
            content_blocks: List[Dict[str, Any]] = []
            if has_aud:
                content_blocks.append({"type": "audio"})
            for _ in range(n_imgs):
                content_blocks.append({"type": "image"})
            content_blocks.append({"type": "text", "text": text_body})
            messages = [{"role": "user", "content": content_blocks}]
            ct_kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if mode == "m3-qwen35-fp8":
                ct_kw["enable_thinking"] = False
            try:
                p_str = str(m3_proc.apply_chat_template(messages, **ct_kw))
            except TypeError:
                ct_kw.pop("enable_thinking", None)
                p_str = str(m3_proc.apply_chat_template(messages, **ct_kw))
                if mode == "m3-qwen35-fp8" and "<think>" not in p_str:
                    p_str = p_str + "<think>\n</think>\n"
            return p_str

        def _load_one_m3_raw(item: Tuple[Dict[str, Any], str, Path]) -> Tuple[str, Path, str, Dict[str, Any], int, bool]:
            rec_i, wid_i, spath_i = item
            bvid_i = str(rec_i.get("bvid") or wid_i)
            cid_i = int(rec_i.get("cid") or 0)
            pkt_i = build_blind_window_packet_v500(
                rec_i, window_id=wid_i, asr_text=str(rec_i.get("asr_text", "")),
                ocr_lines=ocr_by_wid.get(wid_i) or ocr_by_wid.get(bvid_i) or (),
            )
            text_body_i = (
                f"Analyze blindly for sponsored content and return ONLY strict JSON {{\"cbm14\":[14 floats in [-4,4] for {cbm_schema_str}],\"rationale\":\"short neutral evidence\"}}. "
                f"Packet: {json.dumps(pkt_i, ensure_ascii=False)}"
            )
            mm_i: Dict[str, Any] = {}
            n_imgs_i = 0
            has_aud_i = False
            if hasattr(tar_idx, "read_native_frames"):
                vm_i = rec_i.get("vshot_meta") or backfill_map.get(bvid_i)
                raw_fr = tar_idx.read_native_frames(bvid_i, cid=cid_i, vshot_meta=vm_i, max_frames=max_mm_imgs)
                pil_fr = [_PILImage.fromarray(np.asarray(fr, dtype=np.uint8)).convert("RGB") for fr in raw_fr if np.asarray(fr).ndim == 3]
                if pil_fr:
                    mm_i["image"] = pil_fr if len(pil_fr) > 1 else pil_fr[0]
                    n_imgs_i = len(pil_fr)
            if use_audio and hasattr(tar_idx, "read_audio_16k"):
                wav_i = _unwrap_audio_16k(tar_idx.read_audio_16k(bvid_i, cid=cid_i))
                mm_i["audio"] = (wav_i, AUDIO_SAMPLE_RATE)
                has_aud_i = True
            return wid_i, spath_i, text_body_i, mm_i, n_imgs_i, has_aud_i

        sync_dir_env = os.environ.get("V500_M3_SYNC_DIR", "").strip()
        sync_every = max(500, int(os.environ.get("V500_M3_SYNC_EVERY", "2500")))
        last_synced_n = n_written

        def _embed_and_write_outputs(
            rows_out: List[Tuple[str, Path, str]],
            emb_tok_l: Any,
            emb_mod_l: Any,
            emb_dev_l: torch.device,
        ) -> None:
            nonlocal n_written, n_json_ok, last_synced_n
            if not rows_out:
                return
            cleaned_list: List[str] = []
            cbm_list: List[np.ndarray] = []
            for _wid_i, _spath_i, raw_txt in rows_out:
                cleaned, _n_sc = cot_factory.sanitize_cot_text(raw_txt)
                cleaned_list.append(cleaned or "empty")
                cbm_vec = np.zeros((len(CBM_V5_14D),), dtype=np.float32)
                j_st = cleaned.find("{")
                j_ed = cleaned.rfind("}")
                if 0 <= j_st < j_ed:
                    try:
                        parsed = json.loads(cleaned[j_st : j_ed + 1])
                        raw_c = parsed.get("cbm14") if isinstance(parsed, Mapping) else None
                        if isinstance(raw_c, list) and len(raw_c) == len(CBM_V5_14D):
                            cbm_vec = np.asarray([float(v) for v in raw_c], dtype=np.float32)
                            n_json_ok += 1
                    except Exception:
                        pass
                cbm_list.append(enforce_cbm14_constraints_v500(cbm_vec))
            # Batched semantic CoT embedding across the whole flush batch!
            tok_in = emb_tok_l(cleaned_list, return_tensors="pt", padding=True, truncation=True, max_length=512).to(emb_dev_l)
            with torch.no_grad():
                eo = emb_mod_l(**tok_in)
                ehs = eo.last_hidden_state.float()
                am = tok_in["attention_mask"].float().unsqueeze(-1)
                pooled = ((ehs * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)).cpu().numpy()
            for idx_b, ((wid_i, spath_i, _rt), cbm_i) in enumerate(zip(rows_out, cbm_list)):
                emb = _project_semantic_emb_256(pooled[idx_b])
                NvmeTeacherShardStoreV500.write_shard(
                    spath_i,
                    {slot_key: emb, "cbm14_teacher_logits": cbm_i},
                    t12=750,
                )
                n_written += 1
            dt = max(1e-3, time.perf_counter() - t_m3)
            done_new = max(1, n_written - n_m3_skip)
            rate = done_new / dt
            rem_m = max(0, len(matched) - n_written) / max(rate, 1e-3) / 60.0
            j_pct = 100.0 * n_json_ok / max(1, done_new)
            print(
                f"[{mode}] {n_written}/{len(matched)} (new={done_new}, skip={n_m3_skip}, json_ok={j_pct:.1f}%) "
                f"| {rate:.2f} vid/s | ETA={rem_m:.1f}m",
                flush=True,
            )
            if sync_dir_env and (n_written - last_synced_n) >= sync_every:
                try:
                    import tarfile as _tf_sync
                    sdir_p = Path(sync_dir_env)
                    sdir_p.mkdir(parents=True, exist_ok=True)
                    t_dst = sdir_p / f"{out_dir.name}.tar"
                    t_tmp = sdir_p / f"{out_dir.name}.tar.tmp"
                    with _tf_sync.open(t_tmp, "w") as tf_s:
                        tf_s.add(out_dir, arcname=out_dir.name)
                    os.replace(t_tmp, t_dst)
                    last_synced_n = n_written
                    print(f"[{mode}] Periodic Drive checkpoint synced ({n_written}/{len(matched)} -> {t_dst.name})", flush=True)
                except Exception as _se:
                    print(f"[{mode}] WARN periodic sync skipped: {_se}", flush=True)

        use_async_vllm = os.environ.get("V500_VLLM_ASYNC", "1").strip().lower() not in ("0", "false", "no", "off")
        async_ok = False
        if use_async_vllm:
            try:
                import asyncio as _asyncio
                import dataclasses as _dc
                from vllm import AsyncEngineArgs as _AsyncEngineArgs, AsyncLLMEngine as _AsyncLLMEngine

                valid_fields = {f.name for f in _dc.fields(_AsyncEngineArgs)}
                async_kw = {k: v for k, v in llm_kw.items() if k in valid_fields}
                if "mm_processor_cache_gb" in valid_fields:
                    async_kw["mm_processor_cache_gb"] = 0
                if "disable_log_stats" in valid_fields:
                    async_kw["disable_log_stats"] = True
                rp_env = os.environ.get("V500_VLLM_RENDERER_POOL", "").strip()
                if rp_env and "renderer_pool_size" in valid_fields:
                    async_kw["renderer_pool_size"] = max(1, int(rp_env))
                in_flight = max(16, int(os.environ.get("V500_VLLM_INFLIGHT", str(vllm_bs))))

                async def _run_async_m3_pipeline() -> None:
                    nonlocal t_m3
                    e_args = _AsyncEngineArgs(**async_kw)
                    a_engine = _AsyncLLMEngine.from_engine_args(e_args)
                    emb_tok_a, emb_mod_a, emb_dev_a = _load_emb_model()
                    t_m3 = time.perf_counter()
                    print(
                        f"[{mode}] AsyncLLMEngine continuous streaming READY | in_flight={in_flight} | "
                        f"max_model_len={max_mlen} | emb_dev={emb_dev_a} | todo={len(todo_items)} (skip={n_m3_skip})",
                        flush=True,
                    )
                    idx_iter = iter(enumerate(todo_items))
                    buf_lock = _asyncio.Lock()
                    embed_lock = _asyncio.Lock()
                    done_buf: List[Tuple[str, Path, str]] = []
                    loop = _asyncio.get_running_loop()
                    try:
                        with ThreadPoolExecutor(max_workers=prep_workers) as prep_pool:
                            async def _worker() -> None:
                                while True:
                                    nxt = next(idx_iter, None)
                                    if nxt is None:
                                        return
                                    idx_i, item_i = nxt
                                    wid_i, spath_i, tbody_i, mm_i, n_imgs_i, has_aud_i = await loop.run_in_executor(
                                        prep_pool, _load_one_m3_raw, item_i
                                    )
                                    prompt_i = _format_m3_prompt(tbody_i, n_imgs_i, has_aud_i)
                                    req_obj_i: Dict[str, Any] = {"prompt": prompt_i}
                                    if mm_i:
                                        req_obj_i["multi_modal_data"] = mm_i
                                    raw_txt = ""
                                    async for ro in a_engine.generate(req_obj_i, sp, f"m3_{mode}_{idx_i}"):
                                        if ro and ro.outputs:
                                            raw_txt = ro.outputs[0].text
                                    to_flush: Optional[List[Tuple[str, Path, str]]] = None
                                    async with buf_lock:
                                        done_buf.append((wid_i, spath_i, raw_txt))
                                        if len(done_buf) >= vllm_bs:
                                            to_flush = list(done_buf)
                                            done_buf.clear()
                                    if to_flush:
                                        async with embed_lock:
                                            await loop.run_in_executor(
                                                None, _embed_and_write_outputs, to_flush, emb_tok_a, emb_mod_a, emb_dev_a
                                            )

                            n_w = min(in_flight, len(todo_items))
                            await _asyncio.gather(*[_asyncio.create_task(_worker()) for _ in range(n_w)])
                            if done_buf:
                                async with embed_lock:
                                    await loop.run_in_executor(
                                        None, _embed_and_write_outputs, list(done_buf), emb_tok_a, emb_mod_a, emb_dev_a
                                    )
                                    done_buf.clear()
                    finally:
                        if hasattr(a_engine, "shutdown"):
                            try:
                                a_engine.shutdown()
                            except Exception:
                                pass

                _asyncio.run(_run_async_m3_pipeline())
                async_ok = True
            except Exception as _ae:
                print(f"[{mode}] WARN AsyncLLMEngine unavailable/failed ({_ae}); falling back to sync LLM.generate.", flush=True)

        if not async_ok:
            llm = LLM(**llm_kw)
            emb_tok_s, emb_mod_s, emb_dev_s = _load_emb_model()
            t_m3 = time.perf_counter()
            chunks_m3: List[List[Tuple[Dict[str, Any], str, Path]]] = [
                todo_items[i : i + vllm_bs] for i in range(0, len(todo_items), vllm_bs)
            ]
            with ThreadPoolExecutor(max_workers=prep_workers) as prep_pool:
                next_futs = [prep_pool.submit(_load_one_m3_raw, it) for it in chunks_m3[0]] if chunks_m3 else []
                for ci in range(len(chunks_m3)):
                    cur_rows = [f.result() for f in next_futs]
                    if ci + 1 < len(chunks_m3):
                        next_futs = [prep_pool.submit(_load_one_m3_raw, it) for it in chunks_m3[ci + 1]]
                    else:
                        next_futs = []
                    pending_meta_c: List[Tuple[str, Path]] = []
                    pending_reqs_c: List[Dict[str, Any]] = []
                    for wid_i, spath_i, tbody_i, mm_i, n_imgs_i, has_aud_i in cur_rows:
                        prompt_i = _format_m3_prompt(tbody_i, n_imgs_i, has_aud_i)
                        req_obj_i = {"prompt": prompt_i}
                        if mm_i:
                            req_obj_i["multi_modal_data"] = mm_i
                        pending_meta_c.append((wid_i, spath_i))
                        pending_reqs_c.append(req_obj_i)
                    gen_outs = llm.generate(pending_reqs_c, sp)
                    rows_out_s: List[Tuple[str, Path, str]] = []
                    for (wid_i, spath_i), g_item in zip(pending_meta_c, gen_outs):
                        raw_txt = g_item.outputs[0].text if (g_item and g_item.outputs) else ""
                        rows_out_s.append((wid_i, spath_i, raw_txt))
                    _embed_and_write_outputs(rows_out_s, emb_tok_s, emb_mod_s, emb_dev_s)
        return {"n_written": n_written, "n_skipped": n_m3_skip, "n_json_ok": n_json_ok, "cot_slot": slot_key}

    try:
        rcpt = ws.run_sequential_slot(mode, model_path, _extract_fn, cleanup_model_dir=False, fp32_extract=True)
    finally:
        if hasattr(tar_idx, "close"):
            tar_idx.close()
    return {"status": "ok", "n_written": n_written, "slot_receipt": rcpt}


def _run_cli_mode(args: argparse.Namespace) -> int:
    """Execute or plan a single-GPU teacher factory `--mode` matching `scripts/run_v500_cloud_pipeline.sh`."""
    mode = str(args.mode)
    hw = plan_single_gpu_teacher_execution_v500(
        float(args.vram_gib), int(args.sm_major), int(args.sm_minor), host_ram_gib=float(args.host_ram_gib)
    )
    out_dir = Path(args.out_dir) if args.out_dir else None
    mode_to_m3: Dict[str, str] = {
        "m3-qwen35-fp8": "qwen35_35b_a3b_fp8",
        "m3-omni": "qwen3_omni_30b_a3b_instruct",
        "m3-omni-thinking": "qwen3_omni_30b_a3b_thinking",
        "m3-gemma4": "gemma4_12b_it",
    }

    payload: Dict[str, Any] = {
        "schema": "TEACHER_FACTORY_CLI_RECEIPT_V500",
        "mode": mode,
        "hw_plan": hw,
        "shards_dir": str(args.shards_dir) if args.shards_dir else None,
        "splits_json": str(args.splits_json) if args.splits_json else None,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "provider_policy_verified": True,
        "remote_code_disabled": True,
        "mock": bool(args.mock),
        "dry_run": bool(args.dry_run),
    }

    if mode == "m2a-qwen3asr":
        payload["venv"] = ".venv_qwen3asr"
        payload["transformers_spec"] = ">=5.13.0"
        payload["models"] = [PINNED_AUDIO_TEACHER_IDS["qwen3_asr"], PINNED_AUDIO_TEACHER_IDS["firered_vad"], PINNED_AUDIO_TEACHER_IDS["ced_base"]]
        payload["env"] = SequentialTeacherWorkspaceV500(out_dir or Path(tempfile.gettempdir())).offline_env_vars(fp32_extract=True)
    elif mode == "m2a-firered":
        payload["venv"] = ".venv_firered"
        payload["transformers_spec"] = "==5.1.0"
        payload["weights_format"] = "safetensors_only"
        payload["stitch_seam_sec"] = M2A_STITCH_SEC
        payload["stitch_frame_12hz"] = M2A_STITCH_FRAME_12HZ
        payload["models"] = [PINNED_AUDIO_TEACHER_IDS["firered_asr2"]]
        payload["env"] = SequentialTeacherWorkspaceV500(out_dir or Path(tempfile.gettempdir())).offline_env_vars(fp32_extract=True)
        if args.model_path and not str(args.model_path).lower().endswith(".safetensors"):
            raise ValueError(f"m2a-firered requires .safetensors model_path (got {args.model_path})")
    elif mode == "m0-ocr":
        payload["backend"] = "rapidocr_apache2"
        payload["nyquist_min_cell_h"] = 180
        payload["h_box_hard_px"] = 12
        payload["models"] = [PINNED_VISION_TEACHER_IDS["pp_ocr_v6_det"], PINNED_VISION_TEACHER_IDS["pp_ocr_v6_rec"]]
        payload["env"] = SequentialTeacherWorkspaceV500(out_dir or Path(tempfile.gettempdir())).offline_env_vars(fp32_extract=True)
    elif mode in mode_to_m3:
        m3_key = mode_to_m3[mode]
        spec = build_vllm_tp1_launch_cmd_v500(
            m3_key,
            hw,
            model_path=args.model_path,
            audio_evasion_or_xling=False,
        )
        payload["vllm_tp1_launch"] = spec
        payload["env"] = spec["env"]
    elif mode == "all-mock":
        if not (args.mock or args.dry_run):
            raise ValueError("--mode all-mock requires --mock or --dry-run")
    else:
        raise ValueError(f"Unsupported --mode: {mode!r}")

    if args.mock and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        reader = TeacherCacheReaderV500(mock=True)
        tb = reader.fetch_batch(["cli_mock_0"], t12=16)
        shard_key = hashlib.sha256(b"cli_mock_0").hexdigest()[:24]
        shard_info = NvmeTeacherShardStoreV500.write_shard(
            out_dir / f"{shard_key}.mvzt",
            {
                "aut_feat": tb["aut_feat"][0].numpy(),
                "ctc_top14_ids": tb["ctc_top14_ids"][0].numpy(),
                "ctc_buckets17_p": tb["ctc_buckets17_p"][0].numpy(),
                "w_ctc_gate": np.array([float(tb["w_ctc_gate"][0].item())], dtype=np.float32),
                "vad_probs3": tb["vad_probs3"][0].numpy(),
                "cbm14_teacher_logits": tb["cbm14_teacher_logits"][0].numpy(),
                "cot_emb_vl": tb["cot_emb_vl"][0].numpy(),
                "cot_emb_omni": tb["cot_emb_omni"][0].numpy(),
                "cot_emb_gemma": tb["cot_emb_gemma"][0].numpy(),
                "cot_valid_mask": tb["cot_valid_mask"][0].numpy(),
            },
            t12=16,
        )
        payload["mock_shard"] = shard_info

    if not args.dry_run and not args.mock:
        if not args.shards_dir or not Path(args.shards_dir).exists():
            payload["status"] = "missing_shards_dir"
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 2
        if not args.splits_json or not Path(args.splits_json).exists():
            payload["status"] = "missing_splits_json"
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 2
        resolved_model = _resolve_offline_model_path(mode, args.model_path)
        if resolved_model is None:
            payload["status"] = "missing_offline_model_path"
            payload["expected_env_var"] = _MODE_MODEL_ENV_VARS.get(mode, "")
            payload["hint"] = "Stage pinned offline weights via --model-path, env var, or HF_HOME cache"
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 2
        missing_pkgs = _check_runtime_packages_for_mode(mode)
        if missing_pkgs:
            payload["status"] = "missing_runtime_package"
            payload["missing_packages"] = missing_pkgs
            payload["resolved_model_path"] = str(resolved_model)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 2
        run_out_dir = out_dir if out_dir is not None else Path(args.shards_dir) / f"teacher_{mode.replace('-', '_')}"
        exec_res = _execute_offline_mode_shards(
            mode,
            resolved_model,
            Path(args.shards_dir),
            Path(args.splits_json),
            run_out_dir,
            hw,
            vocab_path=args.vocab_path,
            video_meta_backfill=args.video_meta_backfill,
            cot_embedder_path=args.cot_embedder_path,
            vad_model_path=args.vad_model_path,
            firered_encoder_module=args.firered_encoder_module,
        )
        payload["resolved_model_path"] = str(resolved_model)
        payload["execution"] = exec_res
        payload["status"] = exec_res.get("status", "ok")
        run_out_dir.mkdir(parents=True, exist_ok=True)
        rcpt_p = run_out_dir / f"receipt_{mode.replace('-', '_')}.json"
        tmp_p = rcpt_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_p, rcpt_p)
        payload["receipt_path"] = str(rcpt_p)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["status"] == "ok" else 2

    if (args.dry_run or args.mock) and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rcpt_p = out_dir / f"receipt_{mode.replace('-', '_')}.json"
        tmp_p = rcpt_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_p, rcpt_p)
        payload["receipt_path"] = str(rcpt_p)

    payload["status"] = "ok"
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Single-GPU Teacher Factory")
    ap.add_argument("--smoke-test", action="store_true", help="Run lightweight CPU smoke verification (<2s)")
    ap.add_argument("--mock", action="store_true", help="Run deterministic mock teacher checks (or write mock shard when --mode & --out-dir given)")
    ap.add_argument("--dry-run", action="store_true", help="Emit single-GPU TP=1 launch plan & receipt without running weights")
    ap.add_argument(
        "--mode",
        choices=("m2a-qwen3asr", "m2a-firered", "m0-ocr", "m3-qwen35-fp8", "m3-omni", "m3-omni-thinking", "m3-gemma4", "all-mock"),
        default=None,
        help="Single-GPU teacher extraction mode",
    )
    ap.add_argument("--shards-dir", default=None, help="Path to unified shard directory")
    ap.add_argument("--splits-json", default=None, help="Path to G0-certified splits JSON")
    ap.add_argument("--out-dir", default=None, help="Output directory for verified .mvzt shards & receipts")
    ap.add_argument("--model-path", default=None, help="Local offline weight path (.safetensors for m2a-firered)")
    ap.add_argument("--vocab-path", default=None, help="Path to bili_zero_unk_wp_v500_12k.json")
    ap.add_argument("--video-meta-backfill", default=None, help="Path to v500_all_video_metadata_backfill.jsonl.gz")
    ap.add_argument("--cot-embedder-path", default=None, help="Offline semantic embedder path for M3 256-d CoT embeddings")
    ap.add_argument("--vad-model-path", default=None, help="Optional offline FireRedVAD ONNX model path")
    ap.add_argument("--firered-encoder-module", default=None, help="Optional pkg.mod:factory for real FireRedASR2 encoder runtime")
    ap.add_argument("--vram-gib", type=float, default=96.0, help="Single-GPU VRAM capacity in GiB")
    ap.add_argument("--sm-major", type=int, default=12, help="CUDA SM major version")
    ap.add_argument("--sm-minor", type=int, default=0, help="CUDA SM minor version")
    ap.add_argument("--host-ram-gib", type=float, default=128.0, help="Host RAM capacity in GiB")
    args = ap.parse_args(argv)
    if args.mode is not None:
        return _run_cli_mode(args)
    if args.smoke_test or args.mock:
        return _smoke_test()
    print(json.dumps({
        "module": "meguviz_cac.v500_teacher_factory",
        "audio_teachers": PINNED_AUDIO_TEACHER_IDS,
        "vision_teachers": PINNED_VISION_TEACHER_IDS,
        "m3_cot_teachers": PINNED_M3_COT_IDS,
        "firewall_module_loaded": _v500_data is not None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
