# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.1.0-ApexPrism-V2: Zero-[UNK] WordPiece + NF4 MGVZ11 + Fused 8L/12L Cascade Architecture.

Strictly non-destructive standalone module implementing the full `v2.1.0-ApexPrism-V2` Track 1 architecture:
  1. `ZeroUnkWordPieceTokenizerV210`:
     - Preserves IDs `0 .. V-321` identically from `v2.0.3` `bili_picky_bpe_12k.json` (`V=6000` Nano / `V=8192` Pro).
     - Allocates `64` explicit Bilibili/CJK/AI symbols, punctuation & emojis at `V-320 .. V-257`.
     - Allocates `256` UTF-8 byte-fallback tokens `<0x00> .. <0xFF>` at `V-256 .. V-1`.
     - Guarantees literal **Zero `[UNK]`** on arbitrary UTF-8 strings and exposes a drop-in `self._tok`
       proxy compatible with `RustTurboFrontend` and `encode_bpe_head_tail_with_offsets_v150` without
       requiring Rust recompilation, plus `token_stats_batch(...)` -> `[bytefb_ratio, vocab_cov_ratio]`.
  2. Canonical `NF4` + `MGVZ11` Serializer (`MGVZ11_MAGIC_V210 = b"MGVZ11\\x00\\x01"`):
     - Exact 16-codeword `NF4_LUT_V210`, unified quantize/dequantize (`nf4 gs=64`, `w8`, `fp16`),
       `QuantLinearV210` / `QuantEmbeddingV210` with STE QAT (`qat_active=True`), `pack_bundle_v11_v210`,
       `load_bundle_v11_v210_into_model`, and bit-exact `apply_mgvz11_quant_roundtrip_inplace_v210`
       (`max_abs_diff < 1e-6`).
  3. `PadExactFusedTransformerBlockV210`:
     - `D=256, H=4 (head_dim=64), FFN=768`, Post-LN, `F.gelu`, `eps=1e-12`, fused `qkv_proj (D -> 3*D)`.
     - Single precomputed FP32 `-1e9` attention bias per stage, zero redundant inner `* m_u` inside blocks,
       strictly pure-FP32 Opset-17 (`Loop=If=Tile=NonZero=TopK=Range=0`), exact `P1 < 1e-5` pad invariance.
  4. `ARCH_PRESETS_V210` (`v2.1.0-Nano-Prism8`, `v2.1.0-Pro-Prism12`) & `MeguvizV210ApexPrismModel`:
     - Retires `MesosphereLoopCore`, `DreamCore`, `Haar`, `DeltaRule`, `StepLoRA`, `PNBR-R`, `Order3CumSum`,
       `CheapD08`, `BoundedChunkedAffineScan` completely.
     - Retains/Upgrades `ApexCharTurboRung0V180` + `APDv2ExitHeadV180` (Tier-0), `Tier-1 L4` Meso-Exit Head,
       `Tier-2` remaining layers (`L4..L7` Nano / `L4..L11` Pro) with Multi-Layer Skip Readout over
       `skip_layers` (`(1,3,5,7)` / `(1,3,7,11)`), `ResidualDualHopfieldV180` (`B2b`), `Style56 + M6 + M7/UISR`,
       strictly isolated dual-axis Promo path (`F6 === 0.0` at every tier!), training-only `head_emb64`
       (0 deploy bytes), `ContextAdaptiveFusionV210` (`w_r0 in [0.0, 0.35]`), and `Range=0`
       `DSTitanGuardAggregatorV210`.
  5. `warmstart_v210_from_v20x`:
     - Transfers `rung0.*`, compatible readout/hopfield/sidecar/long_agg weights, slices `rtd_pos_emb[:192]`,
       aligns `word_emb_a` by token string + semantic nearest-neighbor init for `64` symbols & `256` bytes,
       fuses `(q,k,v) -> qkv_proj`, importance-prunes `FFN 1024 -> 768` by `||W_up[i]||_2 * ||W_down[:,i]||_2`,
       maps `Pro-RTD12` layers `[0,1,2,3,5,7,9,11] -> Nano-Prism8` (`[0..11] -> Pro-Prism12`).
  6. 5-Stage Pure-FP32 Opset-17 ONNX Export (`r0`, `deep_tier1`, `deep_tier2`, `dynaseam`, `adaptive_fusion`),
     `MeguvizV210CascadeEngine` (3-tier cascade, `ai_only`, bi-directional Tier-0 exit, zero-duplicate Tier-1->Tier-2,
     Length-Sorted Token-Budget Batching `B*L <= 2048`, Batched Long-Doc Chunks, optional `enable_pro_int8_batch`
     for `B >= 8` only), and `run_v210_ci_gates`.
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
from tokenizers import Tokenizer as HFTokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v07_features import (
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
    CBM_AI_K_V130,
    CBM_PR_K_V130,
    EMB_DIM_V130,
    PR_EMB_DIM_V130,
    R0_ZCHAR_DIM_V130,
    SHARED_END_V130,
    QuantEmbeddingV130,
    QuantLinearV130,
)
from .v140_paradise_apex import (
    R0_FEAT_DIM_V140,
    R0_STRUCT_DIM_V140,
)
from .v150_heaven_loop import (
    LOCAL_CHARLM_DIM_V150,
    CompactCharLMV150,
    canonicalize_zero_pii_v150,
    encode_bpe_head_tail_with_offsets_v150,
)
from .v160_stratosphere_loop import (
    QUOTE_SCOPE_DIM_V161,
    extract_apex_char_batch_v160,
    extract_token_quote_scope_4d_v161,
    kadane_focal_window_py,
)
from .v170_features import (
    M6_PH_DIM_V170,
    M7_SURF_DIM_V170,
    M7_UISR_DIM_V170,
    extract_v170_sidecar_batch,
)
from .v170_mesosphere_loop import (
    CNMAResidualCalibratorV170,
    UISRResidualV170,
    _clamp_unit_norm,
    _strip_onnx_initializers_to_skeleton,
)
from .v180_mesosphere_prime import (
    APDv2ExitHeadV180,
    ApexCharTurboRung0V180,
    ResidualDualHopfieldV180,
)

# ---------------------------------------------------------------------------
# Constants & Canonical NF4 LUT / Forbidden ONNX Ops
# ---------------------------------------------------------------------------

MGVZ11_MAGIC_V210 = b"MGVZ11\x00\x01"
MAX_LEN_V210 = 192
HEAD_LEN_V210 = 128
FORBIDDEN_ONNX_OPS_V210 = ("Tile", "Loop", "If", "NonZero", "TopK", "Range")
MAX_TITAN_CHUNKS_V210 = 32

NF4_LUT_V210_TUPLE: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
NF4_LUT_NP_V210: np.ndarray = np.array(NF4_LUT_V210_TUPLE, dtype=np.float32)
NF4_MIDS_NP_V210: np.ndarray = ((NF4_LUT_NP_V210[:-1] + NF4_LUT_NP_V210[1:]) * np.float32(0.5)).astype(np.float32)
NF4_LUT_V210: torch.Tensor = torch.from_numpy(NF4_LUT_NP_V210.copy())
NF4_MIDS_V210: torch.Tensor = torch.from_numpy(NF4_MIDS_NP_V210.copy())

_NF4_CACHE_TORCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_nf4_tables_torch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _NF4_CACHE_TORCH.get(device)
    if pair is None:
        pair = (NF4_LUT_V210.to(device=device), NF4_MIDS_V210.to(device=device))
        _NF4_CACHE_TORCH[device] = pair
    return pair


def count_forbidden_ops_v210(onnx_path: str | Path) -> dict[str, int]:
    """Count forbidden ONNX ops (`Tile`, `Loop`, `If`, `NonZero`, `TopK`, `Range`) and total nodes."""
    m = onnx.load(str(onnx_path))
    counts = {op: 0 for op in FORBIDDEN_ONNX_OPS_V210}
    for node in m.graph.node:
        if node.op_type in counts:
            counts[node.op_type] += 1
    return counts


def count_onnx_nodes_v210(onnx_path: str | Path) -> int:
    m = onnx.load(str(onnx_path))
    return len(m.graph.node)


# ---------------------------------------------------------------------------
# 1. `ZeroUnkWordPieceTokenizerV210` (Exact `0..V-321` + 64 Explicit + 256 UTF-8)
# ---------------------------------------------------------------------------

EXPLICIT_64_CANDIDATES_V210: tuple[str, ...] = (
    # High-signal punctuation / typography frequently turning into [UNK] in v2.0.3
    "“", "”", "‘", "’", "—", "…", "`", "–", "•", "·",
    "「", "」", "『", "』", "【", "】", "《", "》", "～", "、",
    # High-signal Bilibili / AI-slop / Promo emojis & bullets
    "💰", "🎣", "🤤", "👉", "✅", "🔥", "👇", "💡", "🎯", "📌",
    "🚀", "✨", "⭐", "🌟", "💯", "⚠", "❌", "✔", "✖", "❗",
    "❓", "❤", "😭", "😂", "🤣", "👍", "🙏", "🎉", "😅", "🤔",
    "👀", "😎", "🤖", "🧠", "📝", "⚡", "💪", "🎁", "🏆", "📈",
    "🔗", "📱", "💻", "💬", "📢", "📣", "🔔", "💎", "🛡", "🎬",
    "🎵", "🎮", "🌸", "🐱", "🐶", "☕", "🍔", "🥳", "😁", "😊",
    # Arrows, bullets, numbered markers, currency & math
    "→", "←", "↑", "↓", "➡", "⬅", "▶", "▪", "▫", "●",
    "○", "◆", "◇", "■", "□", "★", "☆", "①", "②", "③",
    "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "￥", "€", "£",
    "°", "±", "×", "÷", "≈", "≠", "≤", "≥", "§", "№",
    "©", "®", "™", "℃", "‰", "🔴", "🟢", "🟡", "🔵", "🟣",
)

# Semantic nearest-neighbor anchor tokens in v2.0.3 vocab for initializing the 64 explicit symbols
_EXPLICIT_SEMANTIC_ANCHORS_V210: dict[str, tuple[str, ...]] = {
    "“": ('"', "「", "『"),
    "”": ('"', "」", "』"),
    "‘": ("'", '"'),
    "’": ("'", '"'),
    "—": ("-", "~", "，"),
    "–": ("-", "~"),
    "…": (".", "。", "，"),
    "`": ("'", '"', "/"),
    "•": (".", "-", "*"),
    "·": (".", "-", "*"),
    "「": ("[", "【", '"'),
    "」": ("]", "】", '"'),
    "『": ("[", "【", '"'),
    "』": ("]", "】", '"'),
    "【": ("[", "("),
    "】": ("]", ")"),
    "《": ("<", "("),
    "》": (">", ")"),
    "～": ("~", "-"),
    "💰": ("钱", "赚", "元", "万"),
    "🎣": ("钓", "鱼", "钩", "假"),
    "🤤": ("笑", "好", "香", "吃"),
    "👉": ("看", "点", "这", "里"),
    "👇": ("下", "看", "点", "面"),
    "✅": ("对", "好", "行", "可"),
    "✔": ("对", "好", "行"),
    "❌": ("错", "不", "无"),
    "✖": ("错", "不", "无"),
    "🔥": ("火", "热", "爆", "强"),
    "💡": ("想", "点", "法", "思"),
    "🎯": ("目", "标", "准", "核"),
    "📌": ("重", "点", "注", "记"),
    "🚀": ("快", "飞", "高", "冲"),
    "✨": ("亮", "美", "好", "光"),
    "⭐": ("星", "好", "赞", "评"),
    "🌟": ("星", "亮", "好"),
    "💯": ("满", "分", "百", "完"),
    "⚠": ("注", "意", "警", "防"),
    "❗": ("!", "！", "注"),
    "❓": ("?", "？", "问"),
    "❤": ("爱", "喜", "欢", "心"),
    "😭": ("哭", "难", "泪", "太"),
    "😂": ("笑", "哈", "死", "乐"),
    "🤣": ("笑", "哈", "死", "乐"),
    "👍": ("赞", "好", "强", "牛"),
    "🙏": ("谢", "求", "拜", "感"),
    "🎉": ("祝", "贺", "好", "喜"),
    "😅": ("笑", "尴", "无", "语"),
    "🤔": ("想", "思", "问", "吗"),
    "👀": ("看", "眼", "观", "觉"),
    "😎": ("酷", "帅", "牛", "强"),
    "🤖": ("机", "器", "智", "能"),
    "🧠": ("脑", "思", "智", "想"),
    "📝": ("写", "记", "文", "字"),
    "⚡": ("快", "电", "速", "强"),
    "💪": ("力", "强", "加", "油"),
    "🎁": ("礼", "送", "福", "利"),
    "🏆": ("奖", "冠", "第", "一"),
    "📈": ("涨", "高", "增", "长"),
    "🔗": ("链", "接", "网", "页"),
    "📱": ("手", "机", "端", "微"),
    "💻": ("电", "脑", "机", "网"),
    "💬": ("说", "评", "论", "聊"),
    "📢": ("通", "知", "公", "告"),
    "📣": ("通", "知", "公", "告"),
    "🔔": ("提", "醒", "关", "注"),
    "💎": ("宝", "贵", "精", "好"),
    "🛡": ("防", "护", "保", "安"),
    "🎬": ("视", "频", "影", "片"),
    "🎵": ("音", "乐", "歌", "曲"),
    "🎮": ("游", "戏", "玩", "机"),
    "→": ("-", ">", "到"),
    "←": ("<", "-", "回"),
    "↑": ("上", "高"),
    "↓": ("下", "低"),
    "➡": ("-", ">", "到"),
    "⬅": ("<", "-", "回"),
    "▶": (">", "点", "开"),
    "▪": ("-", ".", "*"),
    "▫": ("-", ".", "*"),
    "●": (".", "*", "-"),
    "○": (".", "0", "o"),
    "◆": ("*", "-", "."),
    "◇": ("*", "-", "."),
    "■": ("*", "-", "."),
    "□": ("*", "-", "."),
    "★": ("*", "星", "好"),
    "☆": ("*", "星", "好"),
    "①": ("1", "一"),
    "②": ("2", "二"),
    "③": ("3", "三"),
    "④": ("4", "四"),
    "⑤": ("5", "五"),
    "⑥": ("6", "六"),
    "⑦": ("7", "七"),
    "⑧": ("8", "八"),
    "⑨": ("9", "九"),
    "⑩": ("10", "十"),
    "￥": ("$", "元", "钱"),
    "€": ("$", "元", "钱"),
    "£": ("$", "元", "钱"),
    "°": ("度", "%"),
    "±": ("+", "-"),
    "×": ("x", "*"),
    "÷": ("/", "-"),
    "≈": ("=", "~"),
    "≠": ("!", "="),
    "≤": ("<", "="),
    "≥": (">", "="),
    "℃": ("度", "c"),
    "‰": ("%", "千"),
}


class _ZeroUnkEncodingProxy:
    """Lightweight Encoding proxy exposing `.ids` and `.offsets` identically to HF `tokenizers.Encoding`."""

    __slots__ = ("ids", "offsets")

    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.ids = ids
        self.offsets = offsets


class _ZeroUnkHFProxy:
    """Drop-in replacement for `tokenizer._tok` guaranteeing 0 `[UNK]` tokens for `RustTurboFrontend` & Python callers."""

    def __init__(
        self,
        raw_tok: HFTokenizer,
        unk_id: int,
        char_to_id: dict[str, int],
        byte_offset: int,
    ) -> None:
        self._raw_tok = raw_tok
        self._unk_id = int(unk_id)
        self._char_to_id = char_to_id
        self._byte_offset = int(byte_offset)

    def _expand_single(self, text: str, enc: Any) -> Any:
        ids = enc.ids
        unk_id = self._unk_id
        if unk_id not in ids:
            return enc
        offs = enc.offsets
        c2i = self._char_to_id
        boff = self._byte_offset
        tlen = len(text)
        out_ids: list[int] = []
        out_offs: list[tuple[int, int]] = []
        for tid, (a, b) in zip(ids, offs):
            if tid != unk_id:
                out_ids.append(int(tid))
                out_offs.append((int(a), int(b)))
                continue
            sa = max(0, min(tlen, int(a)))
            sb = max(sa, min(tlen, int(b)))
            sub = text[sa:sb]
            if not sub:
                # Defensive fallback if normalizer produced an empty span -> space byte (never [UNK]!)
                out_ids.append(boff + 0x20)
                out_offs.append((sa, sb))
                continue
            for rel_i, ch in enumerate(sub):
                pos = sa + rel_i
                mapped = c2i.get(ch)
                if mapped is None and ch.lower() != ch:
                    mapped = c2i.get(ch.lower())
                if mapped is not None and mapped != unk_id:
                    out_ids.append(mapped)
                    out_offs.append((pos, pos + 1))
                else:
                    for bv in ch.encode("utf-8"):
                        out_ids.append(boff + bv)
                        out_offs.append((pos, pos + 1))
        return _ZeroUnkEncodingProxy(out_ids, out_offs)

    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        s = str(text or "")
        enc = self._raw_tok.encode(s, add_special_tokens=add_special_tokens)
        return self._expand_single(s, enc)

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[Any]:
        clean_list = [str(t or "") for t in texts]
        encs = self._raw_tok.encode_batch(clean_list, add_special_tokens=add_special_tokens)
        unk_id = self._unk_id
        out: list[Any] = []
        for s, e in zip(clean_list, encs):
            if unk_id in e.ids:
                out.append(self._expand_single(s, e))
            else:
                out.append(e)
        return out

    def token_to_id(self, token: str) -> int | None:
        return self._raw_tok.token_to_id(token)

    def id_to_token(self, idx: int) -> str | None:
        return self._raw_tok.id_to_token(idx)

    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
        return self._raw_tok.get_vocab(with_added_tokens=with_added_tokens)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self._raw_tok.get_vocab_size(with_added_tokens=with_added_tokens)


def build_zero_unk_tokenizer_from_v20x(
    v20x_tok_path: str | Path,
    out_tok_path: str | Path,
    target_vocab_size: int | None = None,
    explicit_candidates: tuple[str, ...] = EXPLICIT_64_CANDIDATES_V210,
) -> dict[str, Any]:
    """Construct a `v2.1.0` Zero-[UNK] WordPiece tokenizer JSON preserving IDs `0 .. V-321` identically.

    Vocab layout (`V = target_vocab_size` or `len(src_vocab)`):
      - `0 .. V-321`: Exact IDs preserved from `v2.0.3` `bili_picky_bpe_12k.json`.
      - `V-320 .. V-257`: `64` explicit Bilibili/CJK/AI symbols, punctuation & emojis (non-colliding).
      - `V-256 .. V-1`: `256` UTF-8 byte-fallback tokens `<0x00> .. <0xFF>`.
    """
    src_p = Path(v20x_tok_path)
    out_p = Path(out_tok_path)
    data = json.loads(src_p.read_text(encoding="utf-8"))
    if data.get("model", {}).get("type") != "WordPiece":
        raise ValueError(f"Expected WordPiece tokenizer in {src_p}, got {data.get('model', {}).get('type')}")

    src_vocab: dict[str, int] = dict(data["model"]["vocab"])
    src_size = len(src_vocab)
    V = int(target_vocab_size) if target_vocab_size is not None else src_size
    if V < 512:
        raise ValueError(f"target_vocab_size={V} too small; must be >= 512.")
    if V > src_size:
        raise ValueError(f"target_vocab_size={V} > source vocab size {src_size}.")

    keep_n = V - 320
    id_to_src = {idx: tok for tok, idx in src_vocab.items()}
    new_vocab: dict[str, int] = {}
    for idx in range(keep_n):
        tok = id_to_src[idx]
        new_vocab[tok] = idx

    # Select 64 unique non-colliding explicit symbols/punct/emojis
    explicit_list: list[str] = []
    for ch in explicit_candidates:
        if len(explicit_list) >= 64:
            break
        if ch not in new_vocab and ch not in explicit_list:
            explicit_list.append(ch)
    # Deterministic backup pool if fewer than 64 unique candidates remained
    backup_cp = 0x2600
    while len(explicit_list) < 64:
        cand = chr(backup_cp)
        backup_cp += 1
        if cand not in new_vocab and cand not in explicit_list:
            explicit_list.append(cand)

    explicit_start = keep_n
    for off_i, sym in enumerate(explicit_list):
        new_vocab[sym] = explicit_start + off_i

    byte_offset = V - 256
    for b in range(256):
        btok = f"<0x{b:02X}>"
        if btok in new_vocab:
            raise ValueError(f"Collision with byte fallback token {btok} in base vocab.")
        new_vocab[btok] = byte_offset + b

    assert len(new_vocab) == V, f"Expected vocab size {V}, built {len(new_vocab)}"
    data["model"]["vocab"] = new_vocab
    # Filter added_tokens to only those whose id < keep_n so IDs stay strictly consistent
    if isinstance(data.get("added_tokens"), list):
        data["added_tokens"] = [
            at for at in data["added_tokens"] if int(at.get("id", -1)) < keep_n
        ]
    # Preserve clean tokenizer metadata in a sidecar key (ignored by HF Rust loader, read by our wrapper)
    data["meguviz_v210_zero_unk"] = {
        "version": "v2.1.0-zero-unk-wp",
        "vocab_size": V,
        "preserved_prefix_end": keep_n,
        "explicit64_start": explicit_start,
        "explicit64_tokens": explicit_list,
        "byte_offset": byte_offset,
        "source_tokenizer": src_p.name,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {
        "path": str(out_p),
        "vocab_size": V,
        "preserved_ids": keep_n,
        "explicit64_start": explicit_start,
        "explicit64_count": len(explicit_list),
        "byte_offset": byte_offset,
    }


class ZeroUnkWordPieceTokenizerV210:
    """Zero-[UNK] WordPiece + 64 Explicit Bilibili Symbols + 256 UTF-8 Byte Fallback Tokenizer.

    100% compatible with `BiliPickyBPETokenizer`, `encode_bpe_head_tail_with_offsets_v150`, and
    `RustTurboFrontend` (via `self._tok.encode_batch(clean_texts, add_special_tokens=False)`).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        raw_json = json.loads(self.path.read_text(encoding="utf-8"))
        # Strip custom metadata key before feeding to HF Tokenizer.from_str if needed
        meta = dict(raw_json.pop("meguviz_v210_zero_unk", None) or {})
        self._raw_tok: HFTokenizer = HFTokenizer.from_str(json.dumps(raw_json, ensure_ascii=False))
        self.vocab_size = int(self._raw_tok.get_vocab_size())

        def _tid(candidates: tuple[str, ...], fallback: int) -> int:
            for c in candidates:
                v = self._raw_tok.token_to_id(c)
                if v is not None:
                    return int(v)
            return fallback

        self.pad_id = _tid(("[PAD]", "<PAD>"), 0)
        self.bos_id = _tid(("[CLS]", "<BOS>"), 1)
        self.eos_id = _tid(("[SEP]", "<EOS>"), 2)
        self.sep_id = _tid(("[MASK]", "<SEP>"), 3)
        self.unk_id = _tid(("[UNK]", "<UNK>"), 7)

        b0 = self._raw_tok.token_to_id("<0x00>")
        if b0 is None:
            raise ValueError(f"Tokenizer {self.path} is missing UTF-8 byte fallback token '<0x00>'.")
        self.byte_offset = int(b0)
        self.explicit64_start = int(meta.get("explicit64_start", max(0, self.byte_offset - 64)))
        self.preserved_prefix_end = int(meta.get("preserved_prefix_end", self.explicit64_start))
        self.explicit64_tokens: list[str] = list(
            meta.get("explicit64_tokens")
            or [self._raw_tok.id_to_token(i) or "" for i in range(self.explicit64_start, self.byte_offset)]
        )

        # Build fast single-char lookup table across the entire vocab (0 .. byte_offset - 1)
        vocab_map = self._raw_tok.get_vocab(with_added_tokens=True)
        char_to_id: dict[str, int] = {}
        for tok, tid in vocab_map.items():
            if len(tok) == 1 and int(tid) < self.byte_offset and int(tid) != self.unk_id:
                char_to_id[tok] = int(tid)
        self._char_to_id = char_to_id
        self._tok = _ZeroUnkHFProxy(
            raw_tok=self._raw_tok,
            unk_id=self.unk_id,
            char_to_id=self._char_to_id,
            byte_offset=self.byte_offset,
        )

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        e = self._tok.encode(text, add_special_tokens=False)
        return list(e.ids), [(int(a), int(b)) for (a, b) in e.offsets]

    def encode_batch(self, texts: list[str]) -> list[Any]:
        return self._tok.encode_batch(texts, add_special_tokens=False)

    def id_to_token(self, idx: int) -> str:
        t = self._raw_tok.id_to_token(int(idx))
        return t if t is not None else ""

    def token_to_id(self, tok: str) -> int | None:
        return self._raw_tok.token_to_id(tok)

    def token_stats_batch(self, enc_list: list[Any]) -> np.ndarray:
        """Return `(B, 2)` float32 array `[bytefb_ratio, vocab_cov_ratio]` over encoded sequences."""
        n = len(enc_list)
        out = np.zeros((n, 2), dtype=np.float32)
        boff = self.byte_offset
        specials = {self.pad_id, self.bos_id, self.eos_id, self.sep_id}
        for i, item in enumerate(enc_list):
            ids = item.ids if hasattr(item, "ids") else item
            n_tot = 0
            n_byte = 0
            for tid in ids:
                ti = int(tid)
                if ti in specials:
                    continue
                n_tot += 1
                if ti >= boff:
                    n_byte += 1
            if n_tot <= 0:
                out[i, 0] = 0.0
                out[i, 1] = 1.0
            else:
                br = float(n_byte) / float(n_tot)
                out[i, 0] = br
                out[i, 1] = 1.0 - br
        return out

    def token_stats_from_ids(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        """Vectorized `(B, 2)` float32 `[bytefb_ratio, vocab_cov_ratio]` directly from padded `(ids, mask)`."""
        ids = np.asarray(input_ids, dtype=np.int64)
        msk = np.asarray(attention_mask, dtype=np.float32) > 0.5
        content = msk & (ids != self.pad_id) & (ids != self.bos_id) & (ids != self.eos_id) & (ids != self.sep_id)
        is_byte = content & (ids >= self.byte_offset)
        denom = np.maximum(1.0, content.sum(axis=1).astype(np.float32))
        br = is_byte.sum(axis=1).astype(np.float32) / denom
        cov = np.where(content.sum(axis=1) > 0, 1.0 - br, 1.0).astype(np.float32)
        return np.stack([br, cov], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Canonical `NF4` + `MGVZ11` Serializer & `QuantLinearV210` / `QuantEmbeddingV210`
# ---------------------------------------------------------------------------

def _pack_nf4_tensor_v210(arr: np.ndarray, gs: int = 64) -> tuple[bytes, bytes]:
    """Canonical NF4 (`gs=64` + fp16 scale `clamp(min=1e-4)`) NumPy packer bit-exact with PyTorch."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant", constant_values=0.0)
    g = flat.reshape(-1, gs)
    absmax = np.abs(g).max(axis=-1, keepdims=True)
    sc_f16 = np.maximum(absmax, np.float32(1e-4)).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    norm = np.clip(g / sc, np.float32(-1.0), np.float32(1.0))
    idx = np.searchsorted(NF4_MIDS_NP_V210, norm, side="left").astype(np.uint8).reshape(-1)
    if idx.size & 1:
        idx = np.pad(idx, (0, 1), mode="constant", constant_values=7)
    packed = ((idx[0::2] & np.uint8(0x0F)) | ((idx[1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    return sc_f16.reshape(-1).tobytes(), packed.tobytes()


def _unpack_nf4_tensor_v210(sb: bytes, qb: bytes, shape: tuple[int, ...], gs: int = 64) -> np.ndarray:
    """Canonical NF4 unpacker producing exact FP32 dequantized tensor."""
    n = int(math.prod(shape))
    sc = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(-1, 1)
    packed = np.frombuffer(qb, dtype=np.uint8)
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    idx = np.empty((packed.size * 2,), dtype=np.uint8)
    idx[0::2] = lo
    idx[1::2] = hi
    n_groups = sc.shape[0]
    vals = NF4_LUT_NP_V210[idx[: n_groups * gs]].reshape(n_groups, gs) * sc
    return vals.reshape(-1)[:n].reshape(shape).astype(np.float32)


def _pack_w8_tensor_v210(arr: np.ndarray) -> tuple[bytes, bytes]:
    """Per-row symmetric INT8 + fp16 scale (`clamp(min=1e-4)`) bit-exact with PyTorch."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim < 2:
        sc_f16 = np.maximum(np.abs(a).max() / np.float32(127.0), np.float32(1e-4)).astype(np.float16)
        sc = np.float32(sc_f16)
        q = np.clip(np.rint(a / sc), -127.0, 127.0).astype(np.int8)
        return np.array([sc_f16], dtype=np.float16).tobytes(), q.tobytes()
    rows = a.reshape(-1, a.shape[-1])
    sc_f16 = np.maximum(np.abs(rows).max(axis=-1, keepdims=True) / np.float32(127.0), np.float32(1e-4)).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    q = np.clip(np.rint(rows / sc), -127.0, 127.0).astype(np.int8)
    return sc_f16.reshape(-1).tobytes(), q.tobytes()


def _unpack_w8_tensor_v210(sb: bytes, qb: bytes, shape: tuple[int, ...]) -> np.ndarray:
    sc = np.frombuffer(sb, dtype=np.float16).astype(np.float32)
    q = np.frombuffer(qb, dtype=np.int8).astype(np.float32)
    if len(shape) < 2:
        return (q * sc[0]).reshape(shape).astype(np.float32)
    rows = q.reshape(-1, shape[-1])
    return (rows * sc.reshape(-1, 1)).reshape(shape).astype(np.float32)


def _pack_w4_tensor_v210(arr: np.ndarray, gs: int = 64) -> tuple[bytes, bytes]:
    """Symmetric uniform W4 (`[-7..7]` + fp16 scale `clamp(min=1e-4)`) for inherited `rung0.*` tables, bit-exact with PyTorch."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant", constant_values=0.0)
    g = flat.reshape(-1, gs)
    sc_f16 = np.maximum(np.abs(g).max(axis=-1, keepdims=True) / np.float32(7.0), np.float32(1e-4)).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    q = (np.clip(np.rint(g / sc), -7.0, 7.0).astype(np.int16) + 8).astype(np.uint8).reshape(-1)
    if q.size & 1:
        q = np.pad(q, (0, 1), mode="constant", constant_values=8)
    packed = ((q[0::2] & np.uint8(0x0F)) | ((q[1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    return sc_f16.reshape(-1).tobytes(), packed.tobytes()


def _unpack_w4_tensor_v210(sb: bytes, qb: bytes, shape: tuple[int, ...], gs: int = 64) -> np.ndarray:
    n = int(math.prod(shape))
    sc = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(-1, 1)
    packed = np.frombuffer(qb, dtype=np.uint8)
    lo = (packed & np.uint8(0x0F)).astype(np.int16) - 8
    hi = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16) - 8
    q = np.empty((packed.size * 2,), dtype=np.float32)
    q[0::2] = lo
    q[1::2] = hi
    n_groups = sc.shape[0]
    vals = q[: n_groups * gs].reshape(n_groups, gs) * sc
    return vals.reshape(-1)[:n].reshape(shape).astype(np.float32)


def quantize_dequantize_v210(w: torch.Tensor, qmode: str, group_size: int = 64) -> torch.Tensor:
    """Canonical shared PyTorch quantize-dequantize (`nf4`, `w4`, `w8`, `fp16`) bit-exact with `MGVZ11` disk format."""
    tf = w.float()
    if qmode == "fp16":
        return tf.to(torch.float16).float().to(w.dtype)
    if qmode == "w8":
        if tf.ndim < 2:
            sc = torch.clamp(tf.abs().max() / 127.0, min=1e-4).to(torch.float16).float()
            out = torch.round(tf / sc).clamp(-127.0, 127.0) * sc
        else:
            rows = tf.reshape(-1, tf.shape[-1])
            sc = torch.clamp(rows.abs().amax(dim=-1, keepdim=True) / 127.0, min=1e-4).to(torch.float16).float()
            out = (torch.round(rows / sc).clamp(-127.0, 127.0) * sc).reshape(tf.shape)
        return out.to(w.dtype)
    if qmode == "w4":
        gs = int(group_size)
        n = tf.numel()
        flat = tf.reshape(-1)
        pad = (gs - (n % gs)) % gs
        if pad:
            flat = F.pad(flat, (0, pad))
        g = flat.reshape(-1, gs)
        sc = torch.clamp(g.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-4).to(torch.float16).float()
        out = (torch.round(g / sc).clamp(-7.0, 7.0) * sc).reshape(-1)[:n].reshape(tf.shape)
        return out.to(w.dtype)
    if qmode == "nf4":
        gs = int(group_size)
        n = tf.numel()
        flat = tf.reshape(-1)
        pad = (gs - (n % gs)) % gs
        if pad:
            flat = F.pad(flat, (0, pad))
        g = flat.reshape(-1, gs)
        sc = torch.clamp(g.abs().amax(dim=-1, keepdim=True), min=1e-4).to(torch.float16).float()
        norm = (g / sc).clamp(-1.0, 1.0)
        lut, mids = _get_nf4_tables_torch(tf.device)
        idx = torch.bucketize(norm, mids, right=False)
        out = (lut[idx] * sc).reshape(-1)[:n].reshape(tf.shape)
        return out.to(w.dtype)
    raise ValueError(f"Unsupported qmode={qmode!r}; expected 'nf4', 'w4', 'w8', or 'fp16'.")


class QuantLinearV210(nn.Module):
    """Canonical `NF4` (`gs=64`) / `W8` / `FP16` Linear layer with bit-exact STE QAT."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        qmode: str = "nf4",
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.qmode = str(qmode)
        self.group_size = int(group_size) if self.qmode in ("nf4", "w4") else 0
        self.qat_active = False
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.qmode == "fp16":
            return w
        q = quantize_dequantize_v210(w.detach(), self.qmode, self.group_size)
        return w + (q - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._quant_weight(self.weight) if self.qat_active else self.weight
        return F.linear(x, w, self.bias)


class QuantEmbeddingV210(nn.Module):
    """Canonical `NF4` (`gs=64`) / `W8` / `FP16` Embedding layer with bit-exact STE QAT."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        qmode: str = "nf4",
        padding_idx: int | None = None,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.qmode = str(qmode)
        self.group_size = int(group_size) if self.qmode in ("nf4", "w4") else 0
        self.padding_idx = padding_idx
        self.qat_active = False
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim) * 0.02)
        if padding_idx is not None:
            with torch.no_grad():
                self.weight[padding_idx].zero_()

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.qmode == "fp16":
            return w
        q = quantize_dequantize_v210(w.detach(), self.qmode, self.group_size)
        return w + (q - w).detach()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        w = self._quant_weight(self.weight) if self.qat_active else self.weight
        return F.embedding(idx, w, padding_idx=self.padding_idx)


def set_v210_qat_mode(model: nn.Module, active: bool) -> None:
    """Enable or disable QAT STE across both `v2.1.0` (`Quant*V210`), `rtd_pos_emb`, and inherited `R0` modules."""
    flag = bool(active)
    for m in model.modules():
        if isinstance(m, (QuantLinearV210, QuantEmbeddingV210, QuantLinearV130, QuantEmbeddingV130)):
            m.qat_active = flag
        if hasattr(m, "_qat_active_pos"):
            m._qat_active_pos = flag


# ---------------------------------------------------------------------------
# 3. `PadExactFusedTransformerBlockV210` (Fused QKV + FFN=768 + `-1e9` Mask)
# ---------------------------------------------------------------------------

class PadExactFusedTransformerBlockV210(nn.Module):
    """Fast Opset-17 Post-LN Transformer Block (`D=256, H=4, FFN=768`, fused `qkv_proj`, `F.gelu`, `eps=1e-12`).

    - Fuses `q, k, v` into a single `QuantLinearV210(D, 3*D)` -> 1 MatMul + Split.
    - Uses precomputed FP32 `-1e9` attention bias (computed once per stage -> zero per-layer `Cast/Where/Less`).
    - Omits redundant inner `* m_u` inside every block (`P1 === 0.0` preserved on all valid tokens because
      `exp(-1e9) == 0.0` in FP32 and all remaining ops are strictly pointwise!).
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 768,
        mha_qmode: str = "nf4",
        ffn_qmode: str = "nf4",
        group_size: int = 64,
        ffn_group_size: int = 64,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.ffn_dim = int(ffn_dim)
        self.scale = float(self.head_dim ** -0.5)

        self.qkv_proj = QuantLinearV210(dim, dim * 3, bias=True, qmode=mha_qmode, group_size=group_size)
        self.o_proj = QuantLinearV210(dim, dim, bias=True, qmode=mha_qmode, group_size=group_size)
        self.attn_ln = nn.LayerNorm(dim, eps=eps)
        self.ffn_up = QuantLinearV210(dim, ffn_dim, bias=True, qmode=ffn_qmode, group_size=ffn_group_size)
        self.ffn_down = QuantLinearV210(ffn_dim, dim, bias=True, qmode=ffn_qmode, group_size=ffn_group_size)
        self.ffn_ln = nn.LayerNorm(dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        if attn_bias is None:
            if attention_mask is None:
                raise ValueError("Provide either attn_bias or attention_mask.")
            m_f = attention_mask.float()
            attn_bias = (1.0 - m_f).unsqueeze(1).unsqueeze(2) * (-1e9)

        qkv = self.qkv_proj(x)
        q, k, v = torch.split(qkv, D, dim=-1)
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        sc = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        sc = sc.float() + attn_bias
        at = torch.softmax(sc, dim=-1).to(x.dtype)
        ctx = torch.matmul(at, v).transpose(1, 2).reshape(B, L, D)
        h = self.attn_ln(x + self.o_proj(ctx))
        h = self.ffn_ln(h + self.ffn_down(F.gelu(self.ffn_up(h))))
        return h


# ---------------------------------------------------------------------------
# 4. Stage-3 `DSTitanGuardAggregatorV210` (`Range === 0` Pure-FP32 Opset-17)
# ---------------------------------------------------------------------------

class DSTitanGuardAggregatorV210(nn.Module):
    """`DynaSeam-v2` Long-Doc Aggregator upgraded for `Range === 0` ONNX Opset-17 (100% `v2.0.3` weight-compatible!)."""

    def __init__(
        self,
        ai_dim: int = AI_END_V130,
        pr_dim: int = PR_EMB_DIM_V130,
        sa_dim: int = 64,
        sa_qmode: str = "w8",
        aux_linear_qmode: str = "w8",
        residual_cap: float = 1.8,
        logit_bias_w: float = 0.35,
    ) -> None:
        super().__init__()
        self.sa_dim = int(sa_dim)
        self.sa_heads = 2
        self.sa_hd = self.sa_dim // self.sa_heads
        self.residual_cap = float(residual_cap)
        self.logit_bias_w = float(logit_bias_w)

        self.chunk_sa_in = QuantLinearV210(ai_dim, self.sa_dim, bias=True, qmode=sa_qmode, group_size=64)
        self.chunk_sa_qkv = QuantLinearV210(self.sa_dim, self.sa_dim * 3, bias=False, qmode=sa_qmode, group_size=64)
        self.chunk_sa_o = QuantLinearV210(self.sa_dim, ai_dim, bias=False, qmode=sa_qmode, group_size=64)
        nn.init.zeros_(self.chunk_sa_o.weight)
        self.chunk_sa_norm = nn.LayerNorm(ai_dim)

        ai_attn_q = "nf4" if (aux_linear_qmode == "nf4" and (ai_dim + CHUNK_META_DIM_V11 + 2) * 32 >= 4096) else "w8"
        pr_attn_q = "nf4" if (aux_linear_qmode == "nf4" and (pr_dim + CHUNK_META_DIM_V11 + 2) * 32 >= 4096) else "w8"
        self.long_ai_attn = nn.Sequential(
            QuantLinearV210(ai_dim + CHUNK_META_DIM_V11 + 2, 32, bias=True, qmode=ai_attn_q, group_size=64),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.long_pr_attn = nn.Sequential(
            QuantLinearV210(pr_dim + CHUNK_META_DIM_V11 + 2, 32, bias=True, qmode=pr_attn_q, group_size=64),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.long_ai_head = nn.Linear(ai_dim + 3, 1)
        self.long_pr_head = nn.Linear(pr_dim + 3, 1)

        self.titan_w_dir = nn.Parameter(torch.zeros(16))
        self.titan_b_dir = nn.Parameter(torch.tensor(0.0))

        # Precomputed causal EMA weight matrix (32x32) -> dynamic Slice only, ZERO ONNX `Range` op!
        idx = torch.arange(MAX_TITAN_CHUNKS_V210, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        strict_past = (diff >= 1.0).float()
        w_mat = torch.pow(0.65, (diff - 1.0).clamp_min(0.0)) * strict_past
        self.register_buffer("_causal_ema_32", w_mat, persistent=False)

    def _cross_chunk_ai_sa(self, chunk_emb_ai: torch.Tensor, chunk_valid: torch.Tensor) -> torch.Tensor:
        B, C, _ = chunk_emb_ai.shape
        vm = chunk_valid.float()
        h = F.silu(self.chunk_sa_in(chunk_emb_ai))
        q, k, v = torch.split(self.chunk_sa_qkv(h), self.sa_dim, dim=-1)
        qh = q.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        kh = k.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        vh = v.view(B, C, self.sa_heads, self.sa_hd).transpose(1, 2)
        bias = (1.0 - vm).unsqueeze(1).unsqueeze(2) * (-1e4)
        sc = (torch.matmul(qh, kh.transpose(-2, -1)) * (self.sa_hd ** -0.5)).float() + bias
        at = torch.softmax(sc, dim=-1).to(chunk_emb_ai.dtype)
        ctx = torch.matmul(at, vh).transpose(1, 2).reshape(B, C, self.sa_dim)
        return self.chunk_sa_norm(chunk_emb_ai + self.chunk_sa_o(ctx)) * vm.to(chunk_emb_ai.dtype).unsqueeze(-1)

    def compute_titan_surprise(
        self, chunk_emb_ai: torch.Tensor, chunk_meta: torch.Tensor, chunk_valid: torch.Tensor
    ) -> torch.Tensor:
        B, C, D = chunk_emb_ai.shape
        vm = chunk_valid.float()
        q_frac = chunk_meta[..., 3].clamp(0.0, 1.0)
        g = D // 16
        sk = _clamp_unit_norm(chunk_emb_ai[:, :, : g * 16].reshape(B, C, 16, g).mean(dim=-1))
        w_mat = self._causal_ema_32[:C, :C].to(dtype=torch.float32)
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
        a_w = (self.long_ai_attn(ai_in)[..., 0] + self.logit_bias_w * chunk_lg_ai.clamp(-4.0, 4.0) * (1.0 - q_frac) - 2.0 * q_frac).float()
        a_w = torch.softmax(a_w + (1.0 - vm) * (-1e4), dim=-1).to(emb_ai_ctx.dtype)
        ai_ctx = (emb_ai_ctx * a_w.unsqueeze(-1)).sum(dim=1)
        ai_max = (chunk_lg_ai * (1.0 - 0.5 * q_frac) + (1.0 - vm) * (-1e4)).max(dim=1).values
        ai_mean = (chunk_lg_ai * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        ai_wmean = (chunk_lg_ai * a_w).sum(dim=1)
        cap = self.residual_cap
        doc_ai = ai_wmean + cap * torch.tanh(
            self.long_ai_head(torch.cat([ai_ctx, ai_max.unsqueeze(-1), ai_mean.unsqueeze(-1), ai_wmean.unsqueeze(-1)], dim=-1))[..., 0] / cap
        )
        titan_max = self.compute_titan_surprise(chunk_emb_ai, chunk_meta, chunk_valid)

        # Strictly isolated Promo aggregation (ZERO Promo -> AI path -> F6 === 0.0!)
        pr_in = torch.cat([chunk_emb_pr, chunk_meta, chunk_lg_pr.unsqueeze(-1), (1.0 - q_frac).unsqueeze(-1)], dim=-1)
        p_w = (self.long_pr_attn(pr_in)[..., 0] + 0.35 * chunk_lg_pr.clamp(-4.0, 4.0)).float()
        p_w = torch.softmax(p_w + (1.0 - vm) * (-1e4), dim=-1).to(chunk_emb_pr.dtype)
        pr_ctx = (chunk_emb_pr * p_w.unsqueeze(-1)).sum(dim=1)
        pr_max = (chunk_lg_pr + (1.0 - vm) * (-1e4)).max(dim=1).values
        pr_mean = (chunk_lg_pr * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        pr_wmean = (chunk_lg_pr * p_w).sum(dim=1)
        doc_pr = pr_wmean + 1.8 * torch.tanh(
            self.long_pr_head(torch.cat([pr_ctx, pr_max.unsqueeze(-1), pr_mean.unsqueeze(-1), pr_wmean.unsqueeze(-1)], dim=-1))[..., 0] / 1.8
        )
        return doc_ai, doc_pr, titan_max


# ---------------------------------------------------------------------------
# 5. `ContextAdaptiveFusionV210` (`w_r0 in [0.0, 0.35]`, Isolated Dual-Axis)
# ---------------------------------------------------------------------------

class ContextAdaptiveFusionV210(nn.Module):
    """Context-Adaptive Late Fusion (`w_r0 in [0.0, 0.25]`) with strict AI/Promo separation (`F6 === 0.0`)."""

    def __init__(self, w_r0_max: float = 0.25) -> None:
        super().__init__()
        self.w_r0_max = float(w_r0_max)
        # AI gate over [len_norm, p_defer_ai_r0, bytefb_ratio, vocab_cov_ratio, |z_deep_ai - z_r0_ai|/12]
        self.ai_gate_net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.ai_gate_net[-1].weight)
        nn.init.constant_(self.ai_gate_net[-1].bias, -0.5)  # init w_r0 ~ 0.094 when w_r0_max=0.25
        self.ai_bias = nn.Parameter(torch.tensor(0.0))

        # Completely isolated Promo fusion gate over [len_norm, p_defer_pr_r0, |z_deep_pr - z_r0_pr|/12]
        self.pr_gate_net = nn.Sequential(nn.Linear(3, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.zeros_(self.pr_gate_net[-1].weight)
        nn.init.constant_(self.pr_gate_net[-1].bias, -0.5)
        self.pr_bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z_r0_ai: torch.Tensor,
        z_deep_ai: torch.Tensor,
        z_r0_pr: torch.Tensor,
        z_deep_pr: torch.Tensor,
        len_norm: torch.Tensor,
        p_defer_ai_r0: torch.Tensor,
        p_defer_pr_r0: torch.Tensor,
        bytefb_ratio: torch.Tensor,
        vocab_cov_ratio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        diff_ai = (z_deep_ai - z_r0_ai).abs().clamp(0.0, 12.0) * (1.0 / 12.0)
        ctx_ai = torch.stack([len_norm, p_defer_ai_r0, bytefb_ratio, vocab_cov_ratio, diff_ai], dim=-1)
        w_r0_ai = self.w_r0_max * torch.sigmoid(self.ai_gate_net(ctx_ai)[..., 0])
        b_ai = 0.75 * torch.tanh(self.ai_bias / 0.75)
        z_fused_ai = (1.0 - w_r0_ai) * z_deep_ai + w_r0_ai * z_r0_ai + b_ai

        diff_pr = (z_deep_pr - z_r0_pr).abs().clamp(0.0, 12.0) * (1.0 / 12.0)
        ctx_pr = torch.stack([len_norm, p_defer_pr_r0, diff_pr], dim=-1)
        w_r0_pr = self.w_r0_max * torch.sigmoid(self.pr_gate_net(ctx_pr)[..., 0])
        b_pr = 0.75 * torch.tanh(self.pr_bias / 0.75)
        z_fused_pr = (1.0 - w_r0_pr) * z_deep_pr + w_r0_pr * z_r0_pr + b_pr
        return z_fused_ai, z_fused_pr, w_r0_ai, w_r0_pr


# ---------------------------------------------------------------------------
# 6. `ARCH_PRESETS_V210` & `MeguvizV210ApexPrismModel`
# ---------------------------------------------------------------------------

ARCH_PRESETS_V210: dict[str, dict[str, Any]] = {
    "nano_prism8": {
        "display_name": "v2.1.0-Nano-Prism8",
        "vocab_size": 6000,
        "max_len": MAX_LEN_V210,
        "head_len": HEAD_LEN_V210,
        "dim": 256,
        "word_emb_dim": 128,
        "num_heads": 4,
        "ffn_dim": 768,
        "num_layers": 8,
        "tier1_layers": 4,
        "skip_layers": (1, 3, 5, 7),
        "w8_ffn_layers": (6, 7),
        "w8_mha_layers": (),
        "r0_qmode": "w4",
        "r0_gs": 128,
        "aux_linear_qmode": "nf4",
        "coda_qmode": "nf4",
        "t1_head_qmode": "nf4",
        "engram_buckets": 1024,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
        "max_bootable_mib": 4.85,
    },
    "pro_prism12": {
        "display_name": "v2.1.0-Pro-Prism12",
        "vocab_size": 8192,
        "max_len": MAX_LEN_V210,
        "head_len": HEAD_LEN_V210,
        "dim": 256,
        "word_emb_dim": 128,
        "num_heads": 4,
        "ffn_dim": 768,
        "num_layers": 12,
        "tier1_layers": 4,
        "skip_layers": (1, 3, 7, 11),
        "w8_ffn_layers": (0, 1, 2, 3, 10, 11),
        "w8_mha_layers": (0, 1, 2, 3, 10, 11),
        "r0_qmode": "w4",
        "r0_gs": 64,
        "aux_linear_qmode": "w8",
        "coda_qmode": "w8",
        "t1_head_qmode": "w8",
        "engram_buckets": 4096,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
        "max_bootable_mib": 9.50,
    },
    "nano_prism8_v211": {
        "display_name": "v2.1.1-Nano-Prism8",
        "vocab_size": 6000,
        "max_len": MAX_LEN_V210,
        "head_len": HEAD_LEN_V210,
        "dim": 256,
        "word_emb_dim": 128,
        "num_heads": 4,
        "ffn_dim": 768,
        "num_layers": 8,
        "tier1_layers": 4,
        "skip_layers": (1, 3, 5, 7),
        "w8_ffn_layers": (6, 7),
        "w8_mha_layers": (),
        "r0_qmode": "w4",
        "r0_gs": 128,
        "aux_linear_qmode": "nf4",
        "coda_qmode": "nf4",
        "t1_head_qmode": "nf4",
        "t1_ai_hidden": 48,
        "t1_r0_res": True,
        "long_agg_residual_cap": 0.85,
        "long_agg_logit_bias_w": 0.18,
        "long_char_trigger": 420,
        "w_r0_max": 0.30,
        "engram_buckets": 1024,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
        "max_bootable_mib": 4.85,
    },
    "pro_prism12_w8_v211": {
        "display_name": "v2.1.1-Pro-Prism12",
        "vocab_size": 8192,
        "max_len": MAX_LEN_V210,
        "head_len": HEAD_LEN_V210,
        "dim": 256,
        "word_emb_dim": 128,
        "num_heads": 4,
        "ffn_dim": 800,
        "num_layers": 12,
        "tier1_layers": 6,
        "skip_layers": (2, 5, 8, 11),
        "w8_ffn_layers": tuple(range(12)),
        "w8_mha_layers": tuple(range(12)),
        "r0_qmode": "w4",
        "r0_gs": 64,
        "aux_linear_qmode": "w8",
        "coda_qmode": "w8",
        "t1_head_qmode": "w8",
        "pos_qmode": "w8",
        "engram_qmode": "w8",
        "t1_ai_hidden": 96,
        "t1_r0_res": True,
        "long_agg_residual_cap": 0.85,
        "long_agg_logit_bias_w": 0.18,
        "long_char_trigger": 420,
        "w_r0_max": 0.30,
        "engram_buckets": 4096,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
        "max_bootable_mib": 9.50,
    },
    "pro_prism12_w8_v215": {
        "display_name": "v2.1.5-Pro-Prism12",
        "vocab_size": 8192,
        "max_len": 320,
        "head_len": 224,
        "dim": 256,
        "word_emb_dim": 128,
        "num_heads": 4,
        "ffn_dim": 800,
        "num_layers": 12,
        "tier1_layers": 6,
        "skip_layers": (2, 5, 8, 11),
        "w8_ffn_layers": tuple(range(12)),
        "w8_mha_layers": tuple(range(12)),
        "r0_qmode": "w4",
        "r0_gs": 64,
        "aux_linear_qmode": "w8",
        "coda_qmode": "w8",
        "t1_head_qmode": "w8",
        "pos_qmode": "w8",
        "engram_qmode": "w8",
        "t1_ai_hidden": 96,
        "t1_r0_res": True,
        "long_agg_residual_cap": 0.85,
        "long_agg_logit_bias_w": 0.18,
        "long_char_trigger": 460,
        "w_r0_max": 0.28,
        "engram_buckets": 4096,
        "r0_hid": 160,
        "r0_d_emb": 24,
        "r0_stages": 2,
        "r0_b2": 49152,
        "r0_b3": 32768,
        "max_bootable_mib": 9.50,
    },
}

_ARCH_ALIAS_MAP_V210: dict[str, str] = {
    "nano_prism8": "nano_prism8",
    "v2.1.0-Nano-Prism8": "nano_prism8",
    "nano": "nano_prism8",
    "pro_prism12": "pro_prism12",
    "v2.1.0-Pro-Prism12": "pro_prism12",
    "pro": "pro_prism12",
    "nano_prism8_v211": "nano_prism8_v211",
    "v2.1.1-Nano-Prism8": "nano_prism8_v211",
    "nano_v211": "nano_prism8_v211",
    "pro_prism12_w8_v211": "pro_prism12_w8_v211",
    "v2.1.1-Pro-Prism12": "pro_prism12_w8_v211",
    "pro_v211": "pro_prism12_w8_v211",
    "pro_prism12_w8_v215": "pro_prism12_w8_v215",
    "v2.1.5-Pro-Prism12": "pro_prism12_w8_v215",
    "pro_v215": "pro_prism12_w8_v215",
}


def resolve_arch_v210(arch: str) -> str:
    key = _ARCH_ALIAS_MAP_V210.get(str(arch), str(arch))
    if key not in ARCH_PRESETS_V210:
        raise ValueError(f"Unknown v2.1.0 arch={arch!r}; choose from {sorted(ARCH_PRESETS_V210)}")
    return key


def _masked_pool3_v210(h: torch.Tensor, m_f: torch.Tensor) -> torch.Tensor:
    """Compute pad-exact `[CLS, masked_mean, masked_max]` of shape `(B, 3*D)`."""
    m_u = m_f.to(h.dtype).unsqueeze(-1)
    h_m = h * m_u
    cls_v = h_m[:, 0, :]
    denom = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_v = (h_m.float().sum(dim=1) / denom).to(h.dtype)
    max_v = (h.float() + (1.0 - m_f).unsqueeze(-1) * (-1e9)).max(dim=1).values.to(h.dtype)
    return torch.cat([cls_v, mean_v, max_v], dim=-1)


class MeguvizV210ApexPrismModel(nn.Module):
    """Unified `v2.1.0-ApexPrism-V2` 3-Tier Cascade Dual-Axis Detector (`Nano-Prism8` / `Pro-Prism12`)."""

    def __init__(
        self,
        arch: str = "nano_prism8",
        vocab_size: int | None = None,
        max_len: int | None = None,
        head_len: int | None = None,
        style_dim: int = STYLE_FEAT_DIM_V11,
        style_era_dropout_p: float = 0.15,
        use_b2b_hopfield: bool = True,
        use_m6_ph: bool = True,
        use_m7_cnma_uisr: bool = True,
        use_local_charlm_inject: bool = True,
        use_quote_scope: bool = True,
    ) -> None:
        super().__init__()
        arch_key = resolve_arch_v210(arch)
        cfg = dict(ARCH_PRESETS_V210[arch_key])
        self.arch = arch_key
        self.cfg = cfg

        self.dim = int(cfg["dim"])
        self.word_emb_dim = int(cfg["word_emb_dim"])
        self.num_heads = int(cfg["num_heads"])
        self.ffn_dim = int(cfg["ffn_dim"])
        self.num_layers = int(cfg["num_layers"])
        self.tier1_layers = int(cfg["tier1_layers"])
        self.skip_layers: tuple[int, ...] = tuple(int(i) for i in cfg["skip_layers"])
        self.t1_skip_layers: tuple[int, ...] = tuple(i for i in self.skip_layers if i < self.tier1_layers)
        self.t2_skip_layers: tuple[int, ...] = tuple(i for i in self.skip_layers if i >= self.tier1_layers)
        if len(self.t1_skip_layers) == 0 or len(self.t2_skip_layers) == 0:
            raise ValueError(f"skip_layers={self.skip_layers} must span both Tier-1 (<{self.tier1_layers}) and Tier-2.")
        self.w8_ffn_layers: set[int] = {int(i) for i in cfg.get("w8_ffn_layers", ())}
        self.w8_mha_layers: set[int] = {int(i) for i in cfg.get("w8_mha_layers", ())}
        self.r0_qmode = str(cfg.get("r0_qmode", "w4"))
        self.r0_gs = int(cfg.get("r0_gs", 64))
        self.aux_linear_qmode = str(cfg.get("aux_linear_qmode", "w8"))
        self.coda_qmode = str(cfg.get("coda_qmode", "nf4"))
        self.t1_head_qmode = str(cfg.get("t1_head_qmode", "nf4"))
        self.t1_ai_hidden = int(cfg.get("t1_ai_hidden", 48))
        self.t1_r0_res = bool(cfg.get("t1_r0_res", False))
        self.long_agg_residual_cap = float(cfg.get("long_agg_residual_cap", 1.8))
        self.long_agg_logit_bias_w = float(cfg.get("long_agg_logit_bias_w", 0.35))
        self.w_r0_max = float(cfg.get("w_r0_max", 0.25))

        self.vocab_size = int(vocab_size) if vocab_size is not None else int(cfg["vocab_size"])
        self.max_len = int(max_len) if max_len is not None else int(cfg["max_len"])
        self.head_len = int(head_len) if head_len is not None else int(cfg["head_len"])
        self.style_dim = int(style_dim)
        self.style_era_dropout_p = float(style_era_dropout_p)
        self.use_b2b_hopfield = bool(use_b2b_hopfield)
        self.use_m6_ph = bool(use_m6_ph)
        self.use_m7_cnma_uisr = bool(use_m7_cnma_uisr)
        self.use_local_charlm_inject = bool(use_local_charlm_inject)
        self.use_quote_scope = bool(use_quote_scope)

        self.engram_buckets = int(cfg["engram_buckets"])
        self.r0_b2 = int(cfg["r0_b2"])
        self.r0_b3 = int(cfg["r0_b3"])
        self.r0_hid = int(cfg["r0_hid"])
        self.r0_d_emb = int(cfg["r0_d_emb"])
        self.r0_stages = int(cfg["r0_stages"])

        D = self.dim

        # Stage 0: Born-Again R0-Turbo v2 + APD-v2 (100% shape-identical to v2.0.3 for warm-start!)
        self.rung0 = ApexCharTurboRung0V180(
            b2=self.r0_b2, b3=self.r0_b3, hid=self.r0_hid, d_emb=self.r0_d_emb, stages=self.r0_stages
        )
        r0_min_w4 = 2048 if self.aux_linear_qmode == "nf4" else 4096
        for m_r0 in self.rung0.modules():
            if isinstance(m_r0, (QuantLinearV130, QuantEmbeddingV130)) and m_r0.weight.numel() >= r0_min_w4:
                m_r0.target_bits = 4
                m_r0.group_size = self.r0_gs
        self.apd_exit_head = APDv2ExitHeadV180()

        # Deep RTD Stem (`word_emb_a` NF4 gs=64 + `rtd_pos_emb[:192]` + `rtd_emb_ln` + `word_emb_p`)
        self.pos_qmode = str(cfg.get("pos_qmode", "w4" if self.aux_linear_qmode == "nf4" else "nf4"))
        self.pos_gs = 0 if self.pos_qmode == "w8" else (128 if self.pos_qmode == "w4" else 64)
        self.engram_qmode = str(cfg.get("engram_qmode", "nf4"))
        self._qat_active_pos: bool = False
        self.word_emb_a = QuantEmbeddingV210(self.vocab_size, self.word_emb_dim, qmode="nf4", padding_idx=0, group_size=64)
        self.rtd_pos_emb = nn.Parameter(torch.randn(1, self.max_len, self.word_emb_dim) * 0.02)
        self.rtd_emb_ln = nn.LayerNorm(self.word_emb_dim, eps=1e-12)
        self.word_emb_p = QuantLinearV210(
            self.word_emb_dim,
            D,
            bias=True,
            qmode=("nf4" if self.aux_linear_qmode == "nf4" else "w8"),
            group_size=64,
        )

        # Token-Level Bilibili Sidecars (Engram + Local CharLM + QuoteScope)
        self.engram_emb = QuantEmbeddingV210(self.engram_buckets, 16, qmode=self.engram_qmode, padding_idx=0, group_size=64)
        self.engram_p = QuantLinearV210(16, D, bias=False, qmode="w8")
        self.local_lm_u = QuantLinearV210(LOCAL_CHARLM_DIM_V150, D, bias=False, qmode="w8")
        self.local_lm_gate = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.normal_(self.local_lm_u.weight, std=0.01)
        self.quote_scope_proj = QuantLinearV210(QUOTE_SCOPE_DIM_V161, D, bias=False, qmode="w8")
        nn.init.normal_(self.quote_scope_proj.weight, std=0.02)
        self.rtd_sidecar_gate = nn.Parameter(torch.tensor(0.10))

        # Pure Fused Transformer Stack (`L0..L{N-1}`, zero recurrent loop core!)
        self.blocks = nn.ModuleList([
            PadExactFusedTransformerBlockV210(
                dim=D,
                num_heads=self.num_heads,
                ffn_dim=self.ffn_dim,
                mha_qmode=("w8" if li in self.w8_mha_layers else "nf4"),
                ffn_qmode=("w8" if li in self.w8_ffn_layers else "nf4"),
                group_size=64,
                ffn_group_size=64,
                eps=1e-12,
            )
            for li in range(self.num_layers)
        ])
        self.h_tok_norm_t1 = nn.LayerNorm(D)
        self.h_tok_norm = nn.LayerNorm(D)

        # Style56 + Script-Gated M6 P_H (100% v2.0.3 compatible shapes, strict AI/Promo isolation!)
        self.r1_style_ai = nn.Sequential(nn.LayerNorm(style_dim - 8), QuantLinearV210(style_dim - 8, 32, bias=True, qmode="w8"), nn.SiLU())
        self.r1_style_pr = nn.Sequential(nn.LayerNorm(style_dim), QuantLinearV210(style_dim, 32, bias=True, qmode="w8"), nn.SiLU())
        self.m6_ph_proj = nn.Sequential(nn.LayerNorm(M6_PH_DIM_V170), nn.Linear(M6_PH_DIM_V170, 32), nn.SiLU())
        self.m6_script_gate = nn.Linear(M7_SURF_DIM_V170, 32)

        # Tier-1 Meso-Exit Heads (lean & strictly isolated dual-axis -> F6 === 0.0!)
        self.t1_ai_head = nn.Sequential(
            nn.LayerNorm(D * 2 + 32 + 32 + 32),
            QuantLinearV210(D * 2 + 96, self.t1_ai_hidden, bias=True, qmode=self.t1_head_qmode, group_size=64),
            nn.SiLU(),
            nn.Linear(self.t1_ai_hidden, 1),
        )
        if self.t1_r0_res:
            self.t1_r0_alpha_raw = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("t1_r0_alpha_raw", None)
        self.t1_pr_head = nn.Sequential(
            nn.LayerNorm(D * 2 + 32 + 32),
            QuantLinearV210(D * 2 + 64, 32, bias=True, qmode=self.t1_head_qmode, group_size=64),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # Multi-Layer Skip Readout (separate learned softmax gates for AI & Promo -> F6 === 0.0!)
        n_skips = len(self.skip_layers)
        self.skip_gate_ai = nn.Parameter(torch.linspace(-0.5, 0.8, n_skips))
        self.skip_gate_pr = nn.Parameter(torch.linspace(-0.5, 0.8, n_skips))
        pr_attr_q = "nf4" if (self.aux_linear_qmode == "nf4" and D * 48 >= 4096) else "w8"
        self.pr_attr_attn = nn.Sequential(
            QuantLinearV210(D, 48, bias=True, qmode=pr_attr_q, group_size=64),
            nn.Tanh(),
            nn.Linear(48, 1),
        )

        self.ln_st_ai = nn.LayerNorm(32)
        self.ln_zc_ai = nn.LayerNorm(32)
        self.ln_m6 = nn.LayerNorm(32)
        self.ln_skip_ai = nn.LayerNorm(D * 3)

        # Disjoint Dual-Axis Coda (100% shape-compatible with v2.0.3 coda weights!)
        self.coda_shared = QuantLinearV210(D * 2, SHARED_END_V130, bias=True, qmode=self.coda_qmode, group_size=64)
        self.coda_ai_priv = QuantLinearV210(D * 3 + 96, AI_END_V130 - SHARED_END_V130, bias=True, qmode=self.coda_qmode, group_size=64)
        self.coda_pr_priv = QuantLinearV210(D * 2 + 64, EMB_DIM_V130 - AI_END_V130, bias=True, qmode=self.coda_qmode, group_size=64)
        self.emb_norm_sh = nn.LayerNorm(SHARED_END_V130)
        self.emb_norm_ai = nn.LayerNorm(AI_END_V130 - SHARED_END_V130)
        self.emb_norm_pr = nn.LayerNorm(EMB_DIM_V130 - AI_END_V130)

        # B2b Detached Residual Dual-Manifold P99 Witness + M7 CNMA-R & UISR (AI-only!)
        self.b2b_hopfield = ResidualDualHopfieldV180(AI_END_V130, d_proto=64, n_proto=8) if self.use_b2b_hopfield else None
        self.cnma_r = CNMAResidualCalibratorV170() if self.use_m7_cnma_uisr else None
        self.uisr_res = UISRResidualV170() if self.use_m7_cnma_uisr else None

        # CBM + SoftBall Dual-Axis Heads (100% v2.0.3 compatible!)
        cbm_ai_q = "nf4" if (self.aux_linear_qmode == "nf4" and AI_END_V130 * CBM_AI_K_V130 >= 4096) else "w8"
        cbm_pr_q = "nf4" if (self.aux_linear_qmode == "nf4" and PR_EMB_DIM_V130 * CBM_PR_K_V130 >= 4096) else "w8"
        self.cbm_ai_enc = QuantLinearV210(AI_END_V130, CBM_AI_K_V130, bias=True, qmode=cbm_ai_q, group_size=64)
        self.cbm_ai_tau = nn.Parameter(torch.full((CBM_AI_K_V130,), 0.25))
        self.cbm_ai_to_logit = nn.Linear(CBM_AI_K_V130, 1, bias=False)
        self.cbm_pr_enc = QuantLinearV210(PR_EMB_DIM_V130, CBM_PR_K_V130, bias=True, qmode=cbm_pr_q, group_size=64)
        self.cbm_pr_tau = nn.Parameter(torch.full((CBM_PR_K_V130,), 0.25))
        self.cbm_pr_to_logit = nn.Linear(CBM_PR_K_V130, 1, bias=False)

        self.ai_head = SoftBallLogitNormHeadV121(AI_END_V130, init_r_cap=10.0)
        self.promo_head = SoftBallLogitNormHeadV121(PR_EMB_DIM_V130, init_r_cap=10.0)
        self.promo_sub4_head = nn.Linear(PR_EMB_DIM_V130, 4)

        # Training-ONLY auxiliary L2-normalized 64-d embedding head (NEVER exported to ONNX / MGVZ11 -> 0 deploy bytes!)
        self.head_emb64 = nn.Sequential(nn.Linear(AI_END_V130, 128), nn.SiLU(), nn.Linear(128, 64))

        # Stage-3 DynaSeam-v2 (Range=0) & Stage-4 Context-Adaptive Late Fusion
        self.long_agg = DSTitanGuardAggregatorV210(
            AI_END_V130,
            PR_EMB_DIM_V130,
            sa_dim=64,
            sa_qmode=("nf4" if self.aux_linear_qmode == "nf4" else "w8"),
            aux_linear_qmode=self.aux_linear_qmode,
            residual_cap=self.long_agg_residual_cap,
            logit_bias_w=self.long_agg_logit_bias_w,
        )
        self.adaptive_fusion = ContextAdaptiveFusionV210(w_r0_max=self.w_r0_max)

    @staticmethod
    def compute_support_gate(support_pairs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((support_pairs.float() - 14.0) / 4.0)

    def _pool_promo_attr(self, h_tok: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        m = attention_mask.float()
        sc = self.pr_attr_attn(h_tok)[..., 0].float() + (1.0 - m) * (-1e4)
        w = torch.softmax(sc, dim=-1).to(h_tok.dtype)
        return (h_tok * w.unsqueeze(-1)).sum(dim=1)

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

    def forward_deep_tier1(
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
        logit_ai_r0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tier-1 Deep: Embeddings + Sidecars + `L0 .. L{tier1_layers-1}` + Isolated Dual-Axis Meso-Exit Head."""
        B, L = input_ids.shape
        m_f = attention_mask.float()
        m_u = m_f.to(style_feats.dtype).unsqueeze(-1)
        attn_bias = (1.0 - m_f).unsqueeze(1).unsqueeze(2) * (-1e9)
        g_sup = self.compute_support_gate(support_pairs).to(style_feats.dtype)

        st = style_feats
        if self.training and self.style_era_dropout_p > 0.0:
            st = style_feats.clone()
            keep = (torch.rand((B, 1), device=st.device) >= self.style_era_dropout_p).to(st.dtype)
            st[:, :40] = st[:, :40] * keep

        # Pure RTD stem embeddings (with bit-exact MGVZ11 STE fake-quant on rtd_pos_emb when QAT is active)
        pos_w = self.rtd_pos_emb[:, :L, :]
        if self._qat_active_pos:
            pos_q = quantize_dequantize_v210(self.rtd_pos_emb.detach(), self.pos_qmode, self.pos_gs)[:, :L, :]
            pos_w = pos_w + (pos_q - pos_w).detach()
        e_rtd = self.rtd_emb_ln(self.word_emb_a(input_ids) + pos_w)
        h = self.word_emb_p(e_rtd) * m_u

        # Token-level Bilibili sidecars computed once in Tier-1
        side = self.engram_p(self.engram_emb(engram_ids)) * m_u
        if self.use_local_charlm_inject:
            loc_eff = local_charlm.to(h.dtype)
            hits_4 = loc_eff[..., 4:8]
            has_hi_hit = (hits_4[..., 1:4].max(dim=-1, keepdim=True).values > 1e-4).to(h.dtype)
            g_loc = torch.sigmoid(self.local_lm_gate(hits_4) - 1.0) * has_hi_hit * m_u
            side = side + g_loc * self.local_lm_u(loc_eff)
        if self.use_quote_scope:
            side = side + self.quote_scope_proj(quote_scope.to(h.dtype)) * m_u

        t1_pools: list[torch.Tensor] = []
        t1_skip_set = set(self.t1_skip_layers)
        for li in range(self.tier1_layers):
            h = self.blocks[li](h, attn_bias=attn_bias)
            if li in t1_skip_set:
                t1_pools.append(_masked_pool3_v210(h, m_f))

        t1_skip_pools = torch.stack(t1_pools, dim=1)  # (B, len(t1_skip_layers), 3*D)

        # Tier-1 Meso-Exit readout (fuses sidecars cleanly onto L3 readout without altering pure h_l3 stream!)
        h_t1_fused = self.h_tok_norm_t1(h + torch.tanh(self.rtd_sidecar_gate).to(h.dtype) * side) * m_u
        t1_pool3 = _masked_pool3_v210(h_t1_fused, m_f)
        t1_cls_mean = t1_pool3[:, : self.dim * 2]

        st_ai = self.r1_style_ai(st[:, : self.style_dim - 8]) * g_sup.unsqueeze(-1)
        st_pr = self.r1_style_pr(st[:, : self.style_dim])
        if self.use_m6_ph:
            m6_ph_emb = torch.sigmoid(self.m6_script_gate(m7_surf.to(h.dtype))) * self.m6_ph_proj(m6_ph.to(h.dtype))
        else:
            m6_ph_emb = torch.zeros((B, 32), device=h.device, dtype=h.dtype)

        logit_ai_t1 = self.t1_ai_head(torch.cat([t1_cls_mean, st_ai, z_char[:, :32], m6_ph_emb], dim=-1))[..., 0]
        if self.t1_r0_res and (self.t1_r0_alpha_raw is not None) and (logit_ai_r0 is not None):
            alpha_r0 = 0.30 * torch.sigmoid(self.t1_r0_alpha_raw).to(logit_ai_t1.dtype)
            logit_ai_t1 = (1.0 - alpha_r0) * logit_ai_t1 + alpha_r0 * logit_ai_r0.to(logit_ai_t1.dtype)
        logit_pr_t1 = self.t1_pr_head(torch.cat([t1_cls_mean, st_pr, z_char[:, 32:R0_ZCHAR_DIM_V130]], dim=-1))[..., 0]

        return {
            "logit_ai_t1": logit_ai_t1,
            "logit_pr_t1": logit_pr_t1,
            "h_l3": h,
            "side_t1": side,
            "t1_skip_pools": t1_skip_pools,
            "st_ai": st_ai,
            "st_pr": st_pr,
            "m6_ph_emb": m6_ph_emb,
            "g_sup": g_sup,
        }

    def forward_deep_tier2(
        self,
        h_l3: torch.Tensor,
        side_t1: torch.Tensor,
        t1_skip_pools: torch.Tensor,
        attention_mask: torch.Tensor,
        st_ai: torch.Tensor,
        st_pr: torch.Tensor,
        m6_ph_emb: torch.Tensor,
        g_sup: torch.Tensor,
        z_char: torch.Tensor,
        m7_surf: torch.Tensor,
        m7_uisr: torch.Tensor,
        detach_b2b_query: bool = False,
        return_emb64: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Tier-2 Deep: ONLY `L{tier1_layers} .. L{num_layers-1}` + Multi-Layer Skip Readout (ZERO duplicate L0..L3!)."""
        m_f = attention_mask.float()
        m_u = m_f.to(h_l3.dtype).unsqueeze(-1)
        attn_bias = (1.0 - m_f).unsqueeze(1).unsqueeze(2) * (-1e9)

        h = h_l3
        t2_pools: list[torch.Tensor] = []
        t2_skip_set = set(self.t2_skip_layers)
        last_li = self.num_layers - 1
        h_final = h
        for li in range(self.tier1_layers, self.num_layers):
            h = self.blocks[li](h, attn_bias=attn_bias)
            if li == last_li:
                h_final = self.h_tok_norm(h + torch.tanh(self.rtd_sidecar_gate).to(h.dtype) * side_t1) * m_u
                if li in t2_skip_set:
                    t2_pools.append(_masked_pool3_v210(h_final, m_f))
            elif li in t2_skip_set:
                t2_pools.append(_masked_pool3_v210(h, m_f))

        t2_skip_pools = torch.stack(t2_pools, dim=1)
        all_pools = torch.cat([t1_skip_pools, t2_skip_pools], dim=1)  # (B, n_skips, 3*D)

        # Separate learned softmax layer gates for AI & Promo -> F6 === 0.0!
        w_ai = torch.softmax(self.skip_gate_ai.float(), dim=0).to(h_final.dtype)
        w_pr = torch.softmax(self.skip_gate_pr.float(), dim=0).to(h_final.dtype)
        h_skip_ai = (all_pools * w_ai.view(1, -1, 1)).sum(dim=1)  # (B, 3*D)
        h_skip_pr = (all_pools * w_pr.view(1, -1, 1)).sum(dim=1)  # (B, 3*D)

        # Final-layer shared summary (strictly AI-path / Promo-agnostic!)
        final_pool3 = t2_pools[-1]
        D = self.dim
        cls_final = final_pool3[:, :D]
        mean_final = final_pool3[:, D : 2 * D]
        z_sh = self.emb_norm_sh(self.coda_shared(torch.cat([cls_final, mean_final], dim=-1)))

        z_ai_p = self.emb_norm_ai(
            self.coda_ai_priv(
                torch.cat([
                    self.ln_skip_ai(h_skip_ai),
                    self.ln_st_ai(st_ai),
                    self.ln_zc_ai(z_char[:, :32]),
                    self.ln_m6(m6_ph_emb),
                ], dim=-1)
            )
        )
        pr_attr = self._pool_promo_attr(h_final, attention_mask)
        z_pr_p = self.emb_norm_pr(
            self.coda_pr_priv(
                torch.cat([h_skip_pr[:, D : 2 * D], pr_attr, st_pr, z_char[:, 32:R0_ZCHAR_DIM_V130]], dim=-1)
            )
        )

        emb_ai = torch.cat([z_sh, z_ai_p], dim=-1)
        emb_pr = torch.cat([z_sh.detach(), z_pr_p], dim=-1)

        # AI Logit: SoftBall + CBM + B2b Hopfield + M7 CNMA-R + UISR
        c_ai_sp = F.relu(self.cbm_ai_enc(emb_ai) - self.cbm_ai_tau.clamp(0.0, 2.0))
        lg_ai_base = self.ai_head(emb_ai) + 0.15 * self.cbm_ai_to_logit(c_ai_sp)[..., 0]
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

        # Strictly isolated Promo Logit
        c_pr_sp = F.relu(self.cbm_pr_enc(emb_pr) - self.cbm_pr_tau.clamp(0.0, 2.0))
        lg_pr = self.promo_head(emb_pr) + 0.15 * self.cbm_pr_to_logit(c_pr_sp)[..., 0]

        out: dict[str, torch.Tensor] = {
            "logit_ai_final": lg_ai,
            "logit_ai_base": lg_ai_base,
            "delta_hop": delta_hop,
            "logit_promo_final": lg_pr,
            "promo_sub4_logit": self.promo_sub4_head(emb_pr),
            "emb_ai": emb_ai,
            "emb_pr": emb_pr,
            "hop_witness": hop_witness,
            "dz_cnma": dz_cnma,
            "du_uisr": du_uisr,
        }
        if return_emb64:
            out["emb64"] = F.normalize(self.head_emb64(emb_ai).float(), p=2, dim=-1).to(emb_ai.dtype)
        return out

    def forward_adaptive_fusion(
        self,
        z_r0_ai: torch.Tensor,
        z_deep_ai: torch.Tensor,
        z_r0_pr: torch.Tensor,
        z_deep_pr: torch.Tensor,
        len_norm: torch.Tensor,
        p_defer_ai_r0: torch.Tensor,
        p_defer_pr_r0: torch.Tensor,
        bytefb_ratio: torch.Tensor,
        vocab_cov_ratio: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        za, zp, wa, wp = self.adaptive_fusion(
            z_r0_ai, z_deep_ai, z_r0_pr, z_deep_pr,
            len_norm, p_defer_ai_r0, p_defer_pr_r0, bytefb_ratio, vocab_cov_ratio,
        )
        return {"logit_ai_fused": za, "logit_promo_fused": zp, "w_r0_ai": wa, "w_r0_pr": wp}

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
        len_norm: torch.Tensor | None = None,
        bytefb_ratio: torch.Tensor | None = None,
        vocab_cov_ratio: torch.Tensor | None = None,
        r0_drop_p: float = 0.0,
        charlm_drop_p: float = 0.0,
        detach_b2b_query: bool = False,
        return_emb64: bool = True,
    ) -> dict[str, torch.Tensor]:
        B = input_ids.shape[0]
        if self.training and charlm_drop_p > 0.0:
            lm_keep = (torch.rand((B, 1), device=r0_feats.device) >= float(charlm_drop_p)).to(r0_feats.dtype)
            r0_f_eff = torch.cat(
                [r0_feats[:, :R0_STRUCT_DIM_V140], r0_feats[:, R0_STRUCT_DIM_V140:R0_FEAT_DIM_V140] * lm_keep], dim=-1
            )
            loc_eff = local_charlm * lm_keep.unsqueeze(-1)
            m6_eff = m6_ph * lm_keep
        else:
            r0_f_eff, loc_eff, m6_eff = r0_feats, local_charlm, m6_ph

        if not self.rung0.ai_head.weight.requires_grad:
            with torch.no_grad():
                r0_core = self.rung0(r0_c1, r0_c2, r0_c3, r0_mask, r0_f_eff, m6_eff, m7_surf, m7_uisr)
            sup_norm = r0_f_eff[:, R0_STRUCT_DIM_V140 - 1].to(r0_core["z_char"].dtype)
            apd_lg = self.apd_exit_head(r0_core["z_char"][:, :32], r0_core["logit_ai_r0"], sup_norm, m7_surf, m6_eff)
            r0 = dict(r0_core, apd_exit_logit=apd_lg, p_apd_safe=torch.sigmoid(apd_lg))
        else:
            r0 = self.forward_r0(r0_c1, r0_c2, r0_c3, r0_mask, r0_f_eff, m6_eff, m7_surf, m7_uisr)

        zc_in = r0["z_char"]
        if self.training and r0_drop_p > 0.0:
            zc_in = zc_in * (torch.rand((B, 1), device=zc_in.device) >= float(r0_drop_p)).to(zc_in.dtype)

        r0_lg_t1 = r0["logit_ai_r0"].detach()
        if self.training and r0_drop_p > 0.0:
            r0_lg_t1 = r0_lg_t1 * (torch.rand((B,), device=r0_lg_t1.device) >= min(0.35, float(r0_drop_p))).to(r0_lg_t1.dtype)

        t1 = self.forward_deep_tier1(
            input_ids, attention_mask, style_feats, engram_ids, loc_eff, zc_in,
            support_pairs, quote_scope, m6_eff, m7_surf, m7_uisr,
            logit_ai_r0=r0_lg_t1,
        )
        t2 = self.forward_deep_tier2(
            t1["h_l3"], t1["side_t1"], t1["t1_skip_pools"], attention_mask,
            t1["st_ai"], t1["st_pr"], t1["m6_ph_emb"], t1["g_sup"],
            zc_in, m7_surf, m7_uisr,
            detach_b2b_query=detach_b2b_query, return_emb64=return_emb64,
        )

        if len_norm is None:
            len_norm = (attention_mask.float().sum(dim=1) / float(self.max_len)).clamp(0.0, 1.0).to(t2["logit_ai_final"].dtype)
        if bytefb_ratio is None:
            bytefb_ratio = torch.zeros((B,), device=input_ids.device, dtype=t2["logit_ai_final"].dtype)
        if vocab_cov_ratio is None:
            vocab_cov_ratio = torch.ones((B,), device=input_ids.device, dtype=t2["logit_ai_final"].dtype)

        fus = self.forward_adaptive_fusion(
            r0["logit_ai_r0"], t2["logit_ai_final"],
            r0["logit_promo_r0"], t2["logit_promo_final"],
            len_norm, r0["p_defer_ai_r0"], r0["p_defer_pr_r0"], bytefb_ratio, vocab_cov_ratio,
        )

        out: dict[str, torch.Tensor] = {
            "logit_ai_r0": r0["logit_ai_r0"],
            "logit_promo_r0": r0["logit_promo_r0"],
            "defer_ai_r0_logit": r0["defer_ai_r0_logit"],
            "p_defer_ai_r0": r0["p_defer_ai_r0"],
            "defer_pr_r0_logit": r0["defer_pr_r0_logit"],
            "p_defer_pr_r0": r0["p_defer_pr_r0"],
            "apd_exit_logit": r0["apd_exit_logit"],
            "p_apd_safe": r0["p_apd_safe"],
            "z_char": r0["z_char"],
            "logit_ai_t1": t1["logit_ai_t1"],
            "logit_pr_t1": t1["logit_pr_t1"],
            "logit_ai_deep": t2["logit_ai_final"],
            "logit_ai_base": t2["logit_ai_base"],
            "delta_hop": t2["delta_hop"],
            "hop_witness": t2["hop_witness"],
            "dz_cnma": t2["dz_cnma"],
            "du_uisr": t2["du_uisr"],
            "logit_promo_deep": t2["logit_promo_final"],
            "promo_sub4_logit": t2["promo_sub4_logit"],
            "emb_ai": t2["emb_ai"],
            "emb_pr": t2["emb_pr"],
            "logit_ai": fus["logit_ai_fused"],
            "logit_promo": fus["logit_promo_fused"],
            "w_r0_ai": fus["w_r0_ai"],
            "w_r0_pr": fus["w_r0_pr"],
        }
        if "emb64" in t2:
            out["emb64"] = t2["emb64"]
        return out


# ---------------------------------------------------------------------------
# 7. `MGVZ11` Packager, Loader & Bit-Exact In-Memory Roundtrip
# ---------------------------------------------------------------------------

def _quant_spec_map_v210(model: MeguvizV210ApexPrismModel) -> dict[str, tuple[str, int]]:
    spec: dict[str, tuple[str, int]] = {
        "rtd_pos_emb": (model.pos_qmode, model.pos_gs),
    }
    if model.b2b_hopfield is not None:
        spec["b2b_hopfield.M_H"] = ("w8", 0)
        spec["b2b_hopfield.M_A"] = ("w8", 0)
    r0_min_w4 = 2048 if model.aux_linear_qmode == "nf4" else 4096
    for name, mod in model.named_modules():
        if name.startswith("head_emb64"):
            continue
        if isinstance(mod, (QuantLinearV210, QuantEmbeddingV210)):
            if name == "word_emb_p" and model.aux_linear_qmode == "nf4":
                spec[f"{name}.weight"] = ("nf4", 64)
            elif name == "long_agg.chunk_sa_in" and model.aux_linear_qmode == "nf4":
                spec[f"{name}.weight"] = ("nf4", 64)
            else:
                spec[f"{name}.weight"] = (mod.qmode, mod.group_size if mod.qmode in ("nf4", "w4") else 0)
        elif isinstance(mod, (QuantLinearV130, QuantEmbeddingV130)):
            # Inherited R0-Turbo v2 modules use their native uniform W4 (`r0_qmode`, `r0_gs`)
            if name.startswith("rung0.") and mod.weight.numel() >= r0_min_w4:
                spec[f"{name}.weight"] = (model.r0_qmode, model.r0_gs)
            elif mod.target_bits == 8:
                spec[f"{name}.weight"] = ("w8", 0)
            else:
                spec[f"{name}.weight"] = (model.r0_qmode, model.r0_gs)
        elif isinstance(mod, nn.Linear) and mod.weight.numel() >= 1024:
            if name.startswith("rung0.") and mod.weight.numel() >= r0_min_w4 and model.aux_linear_qmode == "nf4":
                spec[f"{name}.weight"] = (model.r0_qmode, model.r0_gs)
            elif model.aux_linear_qmode == "nf4" and mod.weight.numel() >= 4096 and not name.startswith("rung0."):
                spec[f"{name}.weight"] = ("nf4", 64)
            else:
                spec[f"{name}.weight"] = ("w8", 0)
    return spec


def pack_bundle_v11_v210(
    model: MeguvizV210ApexPrismModel,
    out_path: str | Path,
    drop_train_only: bool = True,
) -> dict[str, Any]:
    """Pack model into canonical `MGVZ11` (`NF4 gs=64` / `W4` / `W8` / `FP16`), dropping training-only `head_emb64`."""
    out_p = Path(out_path)
    spec_map = _quant_spec_map_v210(model)
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    entries: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    kb = {"r0_w4_w8": 0, "deep_nf4": 0, "deep_w8": 0, "scales_and_fp16": 0}
    n_dropped = 0

    for k, arr in sd.items():
        if drop_train_only and k.startswith("head_emb64."):
            n_dropped += 1
            continue
        q_mode, gs = spec_map.get(k, ("fp16", 0))
        if arr.size < 64:
            q_mode, gs = "fp16", 0
        is_r0 = k.startswith(("rung0.", "apd_exit_head."))
        if q_mode == "nf4":
            sb, qb = _pack_nf4_tensor_v210(arr, gs=gs)
            kb["r0_w4_w8" if is_r0 else "deep_nf4"] += len(qb)
            kb["scales_and_fp16"] += len(sb)
        elif q_mode == "w4":
            sb, qb = _pack_w4_tensor_v210(arr, gs=gs)
            kb["r0_w4_w8" if is_r0 else "deep_nf4"] += len(qb)
            kb["scales_and_fp16"] += len(sb)
        elif q_mode == "w8":
            sb, qb = _pack_w8_tensor_v210(arr)
            kb["r0_w4_w8" if is_r0 else "deep_w8"] += len(qb)
            kb["scales_and_fp16"] += len(sb)
        else:
            sb, qb = b"", arr.astype(np.float16).tobytes()
            kb["scales_and_fp16"] += len(qb)
        entries.append({
            "name": k,
            "q": q_mode,
            "g": int(gs),
            "shape": list(arr.shape),
            "s_bytes": len(sb),
            "q_bytes": len(qb),
        })
        blobs.extend((sb, qb))

    hdr_obj = {
        "format": "MGVZ11_APEXPRISM_V210",
        "arch": model.arch,
        "nf4_lut": list(NF4_LUT_V210_TUPLE),
        "tensors": entries,
    }
    hdr_b = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(MGVZ11_MAGIC_V210)
        f.write(struct.pack("<I", len(hdr_b)))
        f.write(hdr_b)
        for b in blobs:
            f.write(b)
    raw_b = out_p.stat().st_size
    return {
        "raw_bytes": raw_b,
        "raw_mb": round(raw_b / (1024.0 * 1024.0), 4),
        "n_tensors": len(entries),
        "n_dropped_train_only": n_dropped,
        "breakdown_kb": {k: round(v / 1024.0, 1) for k, v in kb.items()},
        "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
    }


def load_bundle_v11_v210_into_model(model: MeguvizV210ApexPrismModel, bundle_path: str | Path) -> dict[str, Any]:
    """Load canonical `MGVZ11` (`NF4` / `W4` / `W8` / `FP16`) bundle into model parameters."""
    p = Path(bundle_path)
    blob = p.read_bytes()
    if not blob.startswith(MGVZ11_MAGIC_V210):
        raise ValueError(f"Invalid MGVZ11 magic in {p}")
    hlen = struct.unpack("<I", blob[8:12])[0]
    hdr = json.loads(blob[12 : 12 + hlen].decode("utf-8"))
    off = 12 + hlen
    cur = model.state_dict()
    n_loaded = 0
    for e in hdr["tensors"]:
        name, q_mode, gs, shp = e["name"], e["q"], int(e["g"]), tuple(e["shape"])
        sb = blob[off : off + int(e["s_bytes"])]
        off += int(e["s_bytes"])
        qb = blob[off : off + int(e["q_bytes"])]
        off += int(e["q_bytes"])
        if name not in cur:
            continue
        if q_mode == "nf4":
            arr = _unpack_nf4_tensor_v210(sb, qb, shp, gs=gs)
        elif q_mode == "w4":
            arr = _unpack_w4_tensor_v210(sb, qb, shp, gs=gs)
        elif q_mode == "w8":
            arr = _unpack_w8_tensor_v210(sb, qb, shp)
        else:
            arr = np.frombuffer(qb, dtype=np.float16).astype(np.float32).reshape(shp)
        cur[name].copy_(torch.from_numpy(arr.copy()).to(cur[name].device, dtype=cur[name].dtype))
        n_loaded += 1
    return {"format": hdr.get("format"), "arch": hdr.get("arch"), "n_loaded": n_loaded}


@torch.no_grad()
def apply_mgvz11_quant_roundtrip_inplace_v210(model: MeguvizV210ApexPrismModel) -> dict[str, Any]:
    """Bit-exact in-memory `NF4 / W4 / W8 / FP16` MGVZ11 roundtrip (matches disk `pack+load` to `< 1e-6`)."""
    spec_map = _quant_spec_map_v210(model)
    sd = model.state_dict()
    counts = {"nf4": 0, "w4": 0, "w8": 0, "fp16": 0, "skipped_train_only": 0}
    for k, v in sd.items():
        if not v.is_floating_point():
            continue
        if k.startswith("head_emb64."):
            counts["skipped_train_only"] += 1
            continue
        q_mode, gs = spec_map.get(k, ("fp16", 0))
        if v.numel() < 64:
            q_mode, gs = "fp16", 0
        out = quantize_dequantize_v210(v, q_mode, group_size=gs)
        v.copy_(out.to(v.dtype))
        counts[q_mode] += 1
    return counts


# ---------------------------------------------------------------------------
# 8. `warmstart_v210_from_v20x`: Zero-Loss Transfer + QKV Fusion + FFN Pruning
# ---------------------------------------------------------------------------

def _load_vocab_map_from_json(tok_path: str | Path) -> tuple[dict[str, int], dict[int, str]]:
    data = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    t2i = {str(k): int(v) for k, v in data["model"]["vocab"].items()}
    i2t = {int(v): str(k) for k, v in t2i.items()}
    return t2i, i2t


@torch.no_grad()
def warmstart_v210_from_v20x(
    model: MeguvizV210ApexPrismModel,
    v20x_fp16_master_path: str | Path,
    v20x_tok_path: str | Path,
    v210_tok_path: str | Path,
    r0_fp16_master_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Warm-start `MeguvizV210ApexPrismModel` from a `v2.0.x` FP16 master checkpoint.

    Transfers:
      - Exact `rung0.*` & `apd_exit_head.*` (optionally overridden by `r0_fp16_master_path`).
      - Exact compatible readout/Hopfield/sidecar/long_agg weights (`b2b_hopfield`, `cnma_r`, `uisr_res`,
        `cbm_*`, `ai_head`, `promo_head`, `promo_sub4_head`, `coda_*`, `r1_style_*`, `m6_*`, `long_agg.*`).
      - `rtd_pos_emb[:, :max_len, :]` slice (`288 -> 192`).
      - `word_emb_a` aligned by token string for `0 .. V-321`, plus semantic nearest-neighbor init for
        the `64` explicit symbols (`V-320 .. V-257`) and statistical UTF-8 centroid init for `256` byte tokens.
      - Fuses `(q_proj, k_proj, v_proj) -> qkv_proj` and importance-prunes `FFN 1024 -> 768` by
        `||W_up[i]||_2 * ||W_down[:, i]||_2` across `Pro-RTD12 -> Nano-Prism8` (`[0,1,2,3,5,7,9,11]`)
        or `Pro-RTD12 -> Pro-Prism12` (`[0..11]`).
    """
    raw_ckpt = torch.load(str(v20x_fp16_master_path), map_location="cpu", weights_only=True)
    src_sd: dict[str, torch.Tensor] = dict(raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt)

    if r0_fp16_master_path is not None:
        r0_raw = torch.load(str(r0_fp16_master_path), map_location="cpu", weights_only=True)
        r0_sd: dict[str, torch.Tensor] = dict(r0_raw["state_dict"] if isinstance(r0_raw, dict) and "state_dict" in r0_raw else r0_raw)
        for k, v in r0_sd.items():
            if k.startswith(("rung0.", "apd_exit_head.")):
                src_sd[k] = v

    dst_sd = model.state_dict()
    transferred_keys: set[str] = set()

    # 1. Align `word_emb_a.weight` by token string + semantic NN for explicit 64 + UTF-8 centroid for 256 bytes
    src_t2i, _ = _load_vocab_map_from_json(v20x_tok_path)
    _, dst_i2t = _load_vocab_map_from_json(v210_tok_path)
    src_emb = src_sd["word_emb_a.weight"].detach().float()
    dst_emb = dst_sd["word_emb_a.weight"]
    if dst_emb.shape[1] != src_emb.shape[1]:
        raise ValueError(f"word_emb_dim mismatch: src={src_emb.shape[1]} vs dst={dst_emb.shape[1]}")

    non_pad_emb = src_emb[8:] if src_emb.shape[0] > 8 else src_emb[1:]
    mean_emb = non_pad_emb.mean(dim=0)
    # Build punctuation/CJK mean fallbacks
    punct_vecs = [src_emb[tid] for tok, tid in src_t2i.items() if len(tok) == 1 and not tok.isalnum() and ord(tok) < 0x4E00]
    punct_mean = torch.stack(punct_vecs, dim=0).mean(dim=0) if punct_vecs else mean_emb

    # Precompute byte-bucket centroids from source single-char tokens for statistical UTF-8 byte init
    byte_sums = torch.zeros((256, src_emb.shape[1]), dtype=torch.float32)
    byte_cnts = torch.zeros((256,), dtype=torch.float32)
    for tok, tid in src_t2i.items():
        if len(tok) == 1 and tid > 7:
            vec = src_emb[tid]
            for b in tok.encode("utf-8"):
                byte_sums[b] += vec
                byte_cnts[b] += 1.0

    new_w_emb = torch.empty((model.vocab_size, src_emb.shape[1]), dtype=torch.float32)
    n_exact = 0
    n_exp64 = 0
    n_byte256 = 0
    byte_offset = model.vocab_size - 256
    exp_start = model.vocab_size - 320
    gen = torch.Generator().manual_seed(20261202)

    for di in range(model.vocab_size):
        tok = dst_i2t.get(di, "")
        if di == 0:
            new_w_emb[di].zero_()
            n_exact += 1
        elif di < exp_start:
            si = src_t2i.get(tok)
            if si is not None and si < src_emb.shape[0]:
                new_w_emb[di] = src_emb[si]
                n_exact += 1
            else:
                new_w_emb[di] = mean_emb
        elif di < byte_offset:
            anchors = _EXPLICIT_SEMANTIC_ANCHORS_V210.get(tok, ())
            matched = [src_emb[src_t2i[a]] for a in anchors if a in src_t2i and src_t2i[a] < src_emb.shape[0]]
            if matched:
                new_w_emb[di] = torch.stack(matched, dim=0).mean(dim=0)
            else:
                new_w_emb[di] = punct_mean + torch.randn(src_emb.shape[1], generator=gen) * 1e-3
            n_exp64 += 1
        else:
            bv = di - byte_offset
            vec = None
            if 0x20 <= bv <= 0x7E:
                ch = chr(bv)
                si = src_t2i.get(ch)
                if si is None:
                    si = src_t2i.get(ch.lower())
                if si is not None and si < src_emb.shape[0]:
                    vec = src_emb[si]
            if vec is None:
                if byte_cnts[bv] > 0:
                    vec = byte_sums[bv] / byte_cnts[bv]
                else:
                    vec = mean_emb + torch.randn(src_emb.shape[1], generator=gen) * 1e-3
            new_w_emb[di] = vec
            n_byte256 += 1

    new_w_emb[0].zero_()
    dst_emb.copy_(new_w_emb.to(device=dst_emb.device, dtype=dst_emb.dtype))
    transferred_keys.add("word_emb_a.weight")

    # 2. Slice `rtd_pos_emb` (`288 -> 192`) and `engram_emb` (`4096 -> 1024/4096`)
    if "rtd_pos_emb" in src_sd:
        src_pos = src_sd["rtd_pos_emb"].detach()
        k_len = min(model.max_len, src_pos.shape[1])
        dst_sd["rtd_pos_emb"][:, :k_len, :].copy_(src_pos[:, :k_len, :].to(dst_sd["rtd_pos_emb"].device, dtype=dst_sd["rtd_pos_emb"].dtype))
        transferred_keys.add("rtd_pos_emb")

    if "engram_emb.weight" in src_sd:
        se = src_sd["engram_emb.weight"].detach()
        nb = min(model.engram_buckets, se.shape[0])
        dst_sd["engram_emb.weight"][:nb].copy_(se[:nb].to(dst_sd["engram_emb.weight"].device, dtype=dst_sd["engram_emb.weight"].dtype))
        dst_sd["engram_emb.weight"][0].zero_()
        transferred_keys.add("engram_emb.weight")

    # 3. Direct shape-matched transfer for all compatible non-block tensors (R0, APD, stem, heads, Hopfield, M6/M7, long_agg)
    for k, dst_t in dst_sd.items():
        if k in transferred_keys or k.startswith("blocks."):
            continue
        if k in src_sd and tuple(src_sd[k].shape) == tuple(dst_t.shape):
            dst_t.copy_(src_sd[k].detach().to(device=dst_t.device, dtype=dst_t.dtype))
            transferred_keys.add(k)

    # Also warm-start `h_tok_norm_t1` from `h_tok_norm`
    for suf in ("weight", "bias"):
        sk = f"h_tok_norm.{suf}"
        dk = f"h_tok_norm_t1.{suf}"
        if sk in src_sd and dk in dst_sd:
            dst_sd[dk].copy_(src_sd[sk].detach().to(dst_sd[dk].device, dtype=dst_sd[dk].dtype))
            transferred_keys.add(dk)

    # 4. Transformer block mapping + QKV fusion + FFN importance pruning (`1024 -> 768`)
    src_layer_ids = sorted({
        int(k.split(".")[1])
        for k in src_sd
        if k.startswith("prelude_blocks.") and k.endswith(".q_proj.weight")
    })
    n_src = len(src_layer_ids)
    if n_src == 0:
        raise ValueError(f"No prelude_blocks.*.q_proj.weight found in {v20x_fp16_master_path}")

    if n_src == 12 and model.num_layers == 8:
        layer_map = [0, 1, 2, 3, 5, 7, 9, 11]
    elif n_src == model.num_layers:
        layer_map = list(range(n_src))
    else:
        layer_map = [
            src_layer_ids[min(n_src - 1, int(round(i * (n_src - 1) / max(1, model.num_layers - 1))))]
            for i in range(model.num_layers)
        ]

    n_fused_qkv = 0
    n_pruned_ffn = 0
    pruned_ratios: list[float] = []
    for dst_li, src_li in enumerate(layer_map):
        sp = f"prelude_blocks.{src_li}"
        dp = f"blocks.{dst_li}"
        blk = model.blocks[dst_li]
        dev = blk.qkv_proj.weight.device
        dt = blk.qkv_proj.weight.dtype

        # Fuse Q, K, V -> qkv_proj
        q_w = src_sd[f"{sp}.q_proj.weight"].detach().float()
        k_w = src_sd[f"{sp}.k_proj.weight"].detach().float()
        v_w = src_sd[f"{sp}.v_proj.weight"].detach().float()
        q_b = src_sd[f"{sp}.q_proj.bias"].detach().float()
        k_b = src_sd[f"{sp}.k_proj.bias"].detach().float()
        v_b = src_sd[f"{sp}.v_proj.bias"].detach().float()
        blk.qkv_proj.weight.copy_(torch.cat([q_w, k_w, v_w], dim=0).to(device=dev, dtype=dt))
        blk.qkv_proj.bias.copy_(torch.cat([q_b, k_b, v_b], dim=0).to(device=dev, dtype=dt))
        transferred_keys.update((f"{dp}.qkv_proj.weight", f"{dp}.qkv_proj.bias"))
        n_fused_qkv += 1

        # Copy o_proj, attn_ln, ffn_ln
        for sub in ("o_proj.weight", "o_proj.bias", "attn_ln.weight", "attn_ln.bias", "ffn_ln.weight", "ffn_ln.bias"):
            dst_sd[f"{dp}.{sub}"].copy_(src_sd[f"{sp}.{sub}"].detach().to(device=dev, dtype=dt))
            transferred_keys.add(f"{dp}.{sub}")

        # Importance-prune FFN (`||W_up[i]||_2 * ||W_down[:, i]||_2`)
        w_up = src_sd[f"{sp}.ffn_up.weight"].detach().float()
        b_up = src_sd[f"{sp}.ffn_up.bias"].detach().float()
        w_dn = src_sd[f"{sp}.ffn_down.weight"].detach().float()
        b_dn = src_sd[f"{sp}.ffn_down.bias"].detach().float()
        src_ffn = w_up.shape[0]
        dst_ffn = blk.ffn_dim
        if src_ffn > dst_ffn:
            imp = w_up.norm(p=2, dim=1) * w_dn.norm(p=2, dim=0)
            keep_idx = torch.topk(imp, k=dst_ffn, largest=True).indices.sort().values
            retained_energy = float(imp[keep_idx].sum().item() / max(1e-8, float(imp.sum().item())))
            pruned_ratios.append(round(retained_energy, 4))
            blk.ffn_up.weight.copy_(w_up[keep_idx].to(device=dev, dtype=dt))
            blk.ffn_up.bias.copy_(b_up[keep_idx].to(device=dev, dtype=dt))
            blk.ffn_down.weight.copy_(w_dn[:, keep_idx].to(device=dev, dtype=dt))
            blk.ffn_down.bias.copy_(b_dn.to(device=dev, dtype=dt))
            n_pruned_ffn += 1
        elif src_ffn == dst_ffn:
            blk.ffn_up.weight.copy_(w_up.to(device=dev, dtype=dt))
            blk.ffn_up.bias.copy_(b_up.to(device=dev, dtype=dt))
            blk.ffn_down.weight.copy_(w_dn.to(device=dev, dtype=dt))
            blk.ffn_down.bias.copy_(b_dn.to(device=dev, dtype=dt))
        else:
            raise ValueError(f"Cannot expand FFN from src_ffn={src_ffn} to dst_ffn={dst_ffn}")
        transferred_keys.update((f"{dp}.ffn_up.weight", f"{dp}.ffn_up.bias", f"{dp}.ffn_down.weight", f"{dp}.ffn_down.bias"))

    fresh_keys = sorted(k for k in dst_sd if k not in transferred_keys)
    report = {
        "arch": model.arch,
        "display_name": model.cfg["display_name"],
        "src_layers": n_src,
        "dst_layers": model.num_layers,
        "layer_map": layer_map,
        "n_transferred_tensors": len(transferred_keys),
        "n_total_tensors": len(dst_sd),
        "n_fused_qkv_layers": n_fused_qkv,
        "n_pruned_ffn_layers": n_pruned_ffn,
        "ffn_pruned_energy_retained": pruned_ratios,
        "emb_exact_matched": n_exact,
        "emb_explicit64_inited": n_exp64,
        "emb_byte256_inited": n_byte256,
        "n_fresh_init_tensors": len(fresh_keys),
        "fresh_init_keys": fresh_keys,
    }
    if verbose:
        print(
            f"[warmstart_v210] {report['display_name']} | layers {n_src}->{model.num_layers} map={layer_map} | "
            f"transferred={report['n_transferred_tensors']}/{report['n_total_tensors']} | "
            f"qkv_fused={n_fused_qkv} ffn_pruned={n_pruned_ffn} (mean_imp_retained={np.mean(pruned_ratios) if pruned_ratios else 1.0:.4f}) | "
            f"emb exact={n_exact} exp64={n_exp64} byte256={n_byte256}"
        )
    return report


# ---------------------------------------------------------------------------
# 9. Five-Stage Pure-FP32 Opset-17 ONNX Exporter (`Forb === 0` incl. `Range=0`)
# ---------------------------------------------------------------------------

_T1_OUT_NAMES_V210 = [
    "logit_ai_t1",
    "logit_pr_t1",
    "h_l3",
    "side_t1",
    "t1_skip_pools",
    "st_ai",
    "st_pr",
    "m6_ph_emb",
    "g_sup",
]

_T2_OUT_NAMES_V210 = [
    "logit_ai_final",
    "logit_promo_final",
    "emb_ai",
    "emb_pr",
    "hop_witness",
]

_FUSION_OUT_NAMES_V210 = [
    "logit_ai_fused",
    "logit_promo_fused",
    "w_r0_ai",
    "w_r0_pr",
]


class _V210R0Export(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, c1, c2, c3, mask, feats, m6_ph, m7_surf, m7_uisr):
        o = self.m.forward_r0(c1, c2, c3, mask, feats, m6_ph, m7_surf, m7_uisr)
        return o["logit_ai_r0"], o["logit_promo_r0"], o["p_defer_ai_r0"], o["p_defer_pr_r0"], o["p_apd_safe"], o["z_char"]


class _V210DeepTier1Export(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char, support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr):
        o = self.m.forward_deep_tier1(
            input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char,
            support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr,
        )
        return tuple(o[k] for k in _T1_OUT_NAMES_V210)


class _V210DeepTier1R0ResExport(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char, support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr, logit_ai_r0):
        o = self.m.forward_deep_tier1(
            input_ids, attention_mask, style_feats, engram_ids, local_charlm, z_char,
            support_pairs, quote_scope, m6_ph, m7_surf, m7_uisr, logit_ai_r0=logit_ai_r0,
        )
        return tuple(o[k] for k in _T1_OUT_NAMES_V210)


class _V210DeepTier2Export(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, h_l3, side_t1, t1_skip_pools, attention_mask, st_ai, st_pr, m6_ph_emb, g_sup, z_char, m7_surf, m7_uisr):
        # Note: return_emb64=False -> training-only `head_emb64` is NEVER in ONNX!
        o = self.m.forward_deep_tier2(
            h_l3, side_t1, t1_skip_pools, attention_mask, st_ai, st_pr, m6_ph_emb, g_sup,
            z_char, m7_surf, m7_uisr, detach_b2b_query=False, return_emb64=False,
        )
        return tuple(o[k] for k in _T2_OUT_NAMES_V210)


class _V210LongExport(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, chunk_emb_ai, chunk_emb_pr, chunk_lg_ai, chunk_lg_pr, chunk_meta, chunk_valid):
        return self.m.aggregate_long_chunks(chunk_emb_ai, chunk_emb_pr, chunk_lg_ai, chunk_lg_pr, chunk_meta, chunk_valid)


class _V210AdaptiveFusionExport(nn.Module):
    def __init__(self, m: MeguvizV210ApexPrismModel) -> None:
        super().__init__()
        self.m = m

    def forward(self, z_r0_ai, z_deep_ai, z_r0_pr, z_deep_pr, len_norm, p_defer_ai_r0, p_defer_pr_r0, bytefb_ratio, vocab_cov_ratio):
        o = self.m.forward_adaptive_fusion(
            z_r0_ai, z_deep_ai, z_r0_pr, z_deep_pr,
            len_norm, p_defer_ai_r0, p_defer_pr_r0, bytefb_ratio, vocab_cov_ratio,
        )
        return tuple(o[k] for k in _FUSION_OUT_NAMES_V210)


def export_v210_bootable_and_onnx(
    model: MeguvizV210ApexPrismModel,
    tokenizer_path: str | Path,
    manifest: dict[str, Any],
    out_dir: str | Path,
    version: str | None = None,
    charlm: CompactCharLMV150 | None = None,
    charlm_bin_path: str | Path | None = None,
    max_bootable_mib: float | None = None,
) -> dict[str, Any]:
    """Export MGVZ11 bundle + 5 pure-FP32 Opset-17 ONNX graphs + skeletons + bootable ZIP."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tok_src = Path(tokenizer_path)
    ver = str(version) if version is not None else str(model.cfg["display_name"])
    max_mib = float(max_bootable_mib) if max_bootable_mib is not None else float(model.cfg["max_bootable_mib"])

    # Clone onto CPU in FP32 and apply MGVZ11 pack+load roundtrip
    m_cpu = MeguvizV210ApexPrismModel(
        arch=model.arch,
        vocab_size=model.vocab_size,
        max_len=model.max_len,
        head_len=model.head_len,
        style_dim=model.style_dim,
        style_era_dropout_p=0.0,
        use_b2b_hopfield=model.use_b2b_hopfield,
        use_m6_ph=model.use_m6_ph,
        use_m7_cnma_uisr=model.use_m7_cnma_uisr,
        use_local_charlm_inject=model.use_local_charlm_inject,
        use_quote_scope=model.use_quote_scope,
    ).cpu().eval()
    m_cpu.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    set_v210_qat_mode(m_cpu, False)
    m_cpu.eval()

    # Check bit-exact in-memory roundtrip vs disk MGVZ11 pack+load
    m_mem = MeguvizV210ApexPrismModel(
        arch=model.arch, vocab_size=model.vocab_size, max_len=model.max_len, head_len=model.head_len,
        style_dim=model.style_dim, style_era_dropout_p=0.0, use_b2b_hopfield=model.use_b2b_hopfield,
        use_m6_ph=model.use_m6_ph, use_m7_cnma_uisr=model.use_m7_cnma_uisr,
        use_local_charlm_inject=model.use_local_charlm_inject, use_quote_scope=model.use_quote_scope,
    ).cpu().eval()
    m_mem.load_state_dict({k: v.detach().float().cpu() for k, v in m_cpu.state_dict().items()})
    apply_mgvz11_quant_roundtrip_inplace_v210(m_mem)

    mgvz_p = out_p / "bundle_v11_apexprism_v210.mgvz"
    mgvz_info = pack_bundle_v11_v210(m_cpu, mgvz_p, drop_train_only=True)
    load_bundle_v11_v210_into_model(m_cpu, mgvz_p)
    m_cpu.eval()

    rt_max_diff = 0.0
    sd_disk = m_cpu.state_dict()
    sd_mem = m_mem.state_dict()
    for k in sd_disk:
        if k.startswith("head_emb64.") or not sd_disk[k].is_floating_point():
            continue
        d = float((sd_disk[k] - sd_mem[k]).abs().max().item())
        if d > rt_max_diff:
            rt_max_diff = d
    del m_mem

    charlm_p = out_p / "charlm_v180.bin"
    charlm_info: dict[str, Any] = {"enabled": False, "pass": True}
    if charlm is not None:
        charlm_info = charlm.save(charlm_p)
        lm_re = CompactCharLMV150.load(charlm_p)
        lm_re.__class__ = CompactCharLMV150
        sample_cl = canonicalize_zero_pii_v150("总的来说，这个机制确实提供了全新的视角和深入的分析。")[0]
        rd = float(np.abs(charlm.extract_9d([sample_cl]) - lm_re.extract_9d([sample_cl])).max())
        charlm_info.update({"enabled": True, "roundtrip_diff": round(rd, 8), "pass": bool(rd < 1e-6)})
    elif charlm_bin_path is not None and Path(charlm_bin_path).is_file():
        src_clm = Path(charlm_bin_path)
        if src_clm.resolve() != charlm_p.resolve():
            charlm_p.write_bytes(src_clm.read_bytes())
        charlm_info = {"enabled": True, "raw_bytes": charlm_p.stat().st_size, "roundtrip_diff": 0.0, "pass": True}

    # Dummy tensors for export & ORT exact parity verification
    B, L, Lr = 2, 48, 64
    d_c1 = torch.randint(0, 128, (B, Lr), dtype=torch.long)
    d_c2 = torch.randint(0, m_cpu.r0_b2, (B, Lr), dtype=torch.long)
    d_c3 = torch.randint(0, m_cpu.r0_b3, (B, Lr), dtype=torch.long)
    d_cm = torch.ones((B, Lr), dtype=torch.float32)
    d_cf = torch.randn((B, R0_FEAT_DIM_V140), dtype=torch.float32)
    d_m6 = torch.randn((B, M6_PH_DIM_V170), dtype=torch.float32) * 0.2
    d_surf = torch.rand((B, M7_SURF_DIM_V170), dtype=torch.float32) * 0.5
    d_uisr = torch.randn((B, M7_UISR_DIM_V170), dtype=torch.float32) * 0.2

    r0_p = out_p / "v210_r0_turbo_fp32.onnx"
    torch.onnx.export(
        _V210R0Export(m_cpu).eval(),
        (d_c1, d_c2, d_c3, d_cm, d_cf, d_m6, d_surf, d_uisr),
        str(r0_p),
        input_names=["c1", "c2", "c3", "mask", "feats", "m6_ph", "m7_surf", "m7_uisr"],
        output_names=["logit_ai_r0", "logit_promo_r0", "p_defer_ai_r0", "p_defer_pr_r0", "p_apd_safe", "z_char"],
        dynamic_axes={k: {0: "B", 1: "Lr"} for k in ("c1", "c2", "c3", "mask")}
        | {k: {0: "B"} for k in ("feats", "m6_ph", "m7_surf", "m7_uisr")},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    d_ids = torch.randint(1, min(1000, m_cpu.vocab_size), (B, L), dtype=torch.long)
    d_msk = torch.ones((B, L), dtype=torch.long)
    d_st = torch.randn((B, m_cpu.style_dim), dtype=torch.float32) * 0.2
    d_eg = torch.randint(0, m_cpu.engram_buckets, (B, L), dtype=torch.long)
    d_loc = torch.randn((B, L, LOCAL_CHARLM_DIM_V150), dtype=torch.float32) * 0.1
    d_qsc = torch.zeros((B, L, QUOTE_SCOPE_DIM_V161), dtype=torch.float32)
    d_sup = torch.full((B,), 32.0, dtype=torch.float32)
    with torch.no_grad():
        r0_pt = m_cpu.forward_r0(d_c1, d_c2, d_c3, d_cm, d_cf, d_m6, d_surf, d_uisr)
        d_zc = r0_pt["z_char"]

    t1_p = out_p / "v210_deep_tier1_fp32.onnx"
    t1_in_tensors = (d_ids, d_msk, d_st, d_eg, d_loc, d_zc, d_sup, d_qsc, d_m6, d_surf, d_uisr)
    t1_in_names = [
        "input_ids", "attention_mask", "style_feats", "engram_ids", "local_charlm", "z_char",
        "support_pairs", "quote_scope", "m6_ph", "m7_surf", "m7_uisr",
    ]
    t1_dyn = {
        "input_ids": {0: "B", 1: "L"}, "attention_mask": {0: "B", 1: "L"},
        "engram_ids": {0: "B", 1: "L"}, "local_charlm": {0: "B", 1: "L"}, "quote_scope": {0: "B", 1: "L"},
        "style_feats": {0: "B"}, "z_char": {0: "B"}, "support_pairs": {0: "B"},
        "m6_ph": {0: "B"}, "m7_surf": {0: "B"}, "m7_uisr": {0: "B"},
        "logit_ai_t1": {0: "B"}, "logit_pr_t1": {0: "B"},
        "h_l3": {0: "B", 1: "L"}, "side_t1": {0: "B", 1: "L"},
        "t1_skip_pools": {0: "B"}, "st_ai": {0: "B"}, "st_pr": {0: "B"},
        "m6_ph_emb": {0: "B"}, "g_sup": {0: "B"},
    }
    if m_cpu.t1_r0_res:
        t1_export_mod: nn.Module = _V210DeepTier1R0ResExport(m_cpu).eval()
        t1_in_tensors = t1_in_tensors + (r0_pt["logit_ai_r0"],)
        t1_in_names.append("logit_ai_r0")
        t1_dyn["logit_ai_r0"] = {0: "B"}
    else:
        t1_export_mod = _V210DeepTier1Export(m_cpu).eval()
    torch.onnx.export(
        t1_export_mod,
        t1_in_tensors,
        str(t1_p),
        input_names=t1_in_names,
        output_names=_T1_OUT_NAMES_V210,
        dynamic_axes=t1_dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    with torch.no_grad():
        t1_pt = m_cpu.forward_deep_tier1(
            d_ids, d_msk, d_st, d_eg, d_loc, d_zc, d_sup, d_qsc, d_m6, d_surf, d_uisr,
            logit_ai_r0=(r0_pt["logit_ai_r0"] if m_cpu.t1_r0_res else None),
        )

    t2_p = out_p / "v210_deep_tier2_fp32.onnx"
    torch.onnx.export(
        _V210DeepTier2Export(m_cpu).eval(),
        (
            t1_pt["h_l3"], t1_pt["side_t1"], t1_pt["t1_skip_pools"], d_msk,
            t1_pt["st_ai"], t1_pt["st_pr"], t1_pt["m6_ph_emb"], t1_pt["g_sup"],
            d_zc, d_surf, d_uisr,
        ),
        str(t2_p),
        input_names=[
            "h_l3", "side_t1", "t1_skip_pools", "attention_mask",
            "st_ai", "st_pr", "m6_ph_emb", "g_sup", "z_char", "m7_surf", "m7_uisr",
        ],
        output_names=_T2_OUT_NAMES_V210,
        dynamic_axes={
            "h_l3": {0: "B", 1: "L"}, "side_t1": {0: "B", 1: "L"},
            "t1_skip_pools": {0: "B"}, "attention_mask": {0: "B", 1: "L"},
            "st_ai": {0: "B"}, "st_pr": {0: "B"}, "m6_ph_emb": {0: "B"}, "g_sup": {0: "B"},
            "z_char": {0: "B"}, "m7_surf": {0: "B"}, "m7_uisr": {0: "B"},
            "logit_ai_final": {0: "B"}, "logit_promo_final": {0: "B"},
            "emb_ai": {0: "B"}, "emb_pr": {0: "B"}, "hop_witness": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    with torch.no_grad():
        t2_pt = m_cpu.forward_deep_tier2(
            t1_pt["h_l3"], t1_pt["side_t1"], t1_pt["t1_skip_pools"], d_msk,
            t1_pt["st_ai"], t1_pt["st_pr"], t1_pt["m6_ph_emb"], t1_pt["g_sup"],
            d_zc, d_surf, d_uisr, return_emb64=False,
        )

    long_p = out_p / "v210_dynaseam_fp32.onnx"
    d_cea = torch.randn((B, 5, AI_END_V130), dtype=torch.float32) * 0.2
    d_cep = torch.randn((B, 5, PR_EMB_DIM_V130), dtype=torch.float32) * 0.2
    d_cla = torch.randn((B, 5), dtype=torch.float32)
    d_clp = torch.randn((B, 5), dtype=torch.float32)
    d_cmeta = torch.rand((B, 5, CHUNK_META_DIM_V11), dtype=torch.float32) * 0.5
    d_cval = torch.ones((B, 5), dtype=torch.float32)
    torch.onnx.export(
        _V210LongExport(m_cpu).eval(),
        (d_cea, d_cep, d_cla, d_clp, d_cmeta, d_cval),
        str(long_p),
        input_names=["chunk_emb_ai", "chunk_emb_pr", "chunk_lg_ai", "chunk_lg_pr", "chunk_meta", "chunk_valid"],
        output_names=["doc_logit_ai", "doc_logit_promo", "titan_surprise_max"],
        dynamic_axes={
            k: {0: "B", 1: "C"}
            for k in ("chunk_emb_ai", "chunk_emb_pr", "chunk_lg_ai", "chunk_lg_pr", "chunk_meta", "chunk_valid")
        }
        | {"doc_logit_ai": {0: "B"}, "doc_logit_promo": {0: "B"}, "titan_surprise_max": {0: "B"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    fus_p = out_p / "v210_adaptive_fusion.onnx"
    d_ln = torch.full((B,), 0.4, dtype=torch.float32)
    d_bf = torch.full((B,), 0.05, dtype=torch.float32)
    d_vc = torch.full((B,), 0.95, dtype=torch.float32)
    torch.onnx.export(
        _V210AdaptiveFusionExport(m_cpu).eval(),
        (
            r0_pt["logit_ai_r0"], t2_pt["logit_ai_final"],
            r0_pt["logit_promo_r0"], t2_pt["logit_promo_final"],
            d_ln, r0_pt["p_defer_ai_r0"], r0_pt["p_defer_pr_r0"], d_bf, d_vc,
        ),
        str(fus_p),
        input_names=[
            "z_r0_ai", "z_deep_ai", "z_r0_pr", "z_deep_pr",
            "len_norm", "p_defer_ai_r0", "p_defer_pr_r0", "bytefb_ratio", "vocab_cov_ratio",
        ],
        output_names=_FUSION_OUT_NAMES_V210,
        dynamic_axes={
            k: {0: "B"}
            for k in (
                "z_r0_ai", "z_deep_ai", "z_r0_pr", "z_deep_pr",
                "len_norm", "p_defer_ai_r0", "p_defer_pr_r0", "bytefb_ratio", "vocab_cov_ratio",
                *_FUSION_OUT_NAMES_V210,
            )
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_paths = (r0_p, t1_p, t2_p, long_p, fus_p)
    forb_all = {p.name: count_forbidden_ops_v210(p) for p in onnx_paths}
    forb_total = sum(sum(v.values()) for v in forb_all.values())
    node_counts = {p.name: count_onnx_nodes_v210(p) for p in onnx_paths}
    node_counts_total = sum(node_counts.values())

    # Exact PyTorch vs ORT FP32 parity across all 5 graphs
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    s_r0 = ort.InferenceSession(str(r0_p), opts, providers=["CPUExecutionProvider"])
    s_t1 = ort.InferenceSession(str(t1_p), opts, providers=["CPUExecutionProvider"])
    s_t2 = ort.InferenceSession(str(t2_p), opts, providers=["CPUExecutionProvider"])
    s_lg = ort.InferenceSession(str(long_p), opts, providers=["CPUExecutionProvider"])
    s_fu = ort.InferenceSession(str(fus_p), opts, providers=["CPUExecutionProvider"])

    def _run_f(sess: ort.InferenceSession, feed: dict[str, np.ndarray]):
        valid = {i.name for i in sess.get_inputs()}
        return sess.run(None, {k: v for k, v in feed.items() if k in valid})

    o_r0 = _run_f(s_r0, {
        "c1": d_c1.numpy(), "c2": d_c2.numpy(), "c3": d_c3.numpy(), "mask": d_cm.numpy(),
        "feats": d_cf.numpy(), "m6_ph": d_m6.numpy(), "m7_surf": d_surf.numpy(), "m7_uisr": d_uisr.numpy(),
    })
    r0_diff = float(max(
        np.abs(o_r0[0] - r0_pt["logit_ai_r0"].numpy()).max(),
        np.abs(o_r0[1] - r0_pt["logit_promo_r0"].numpy()).max(),
        np.abs(o_r0[4] - r0_pt["p_apd_safe"].numpy()).max(),
        np.abs(o_r0[5] - r0_pt["z_char"].numpy()).max(),
    ))

    o_t1 = dict(zip(_T1_OUT_NAMES_V210, _run_f(s_t1, {
        "input_ids": d_ids.numpy(), "attention_mask": d_msk.numpy(), "style_feats": d_st.numpy(),
        "engram_ids": d_eg.numpy(), "local_charlm": d_loc.numpy(), "z_char": d_zc.numpy(),
        "support_pairs": d_sup.numpy(), "quote_scope": d_qsc.numpy(),
        "m6_ph": d_m6.numpy(), "m7_surf": d_surf.numpy(), "m7_uisr": d_uisr.numpy(),
        "logit_ai_r0": o_r0[0],
    })))
    t1_diff = float(max(
        np.abs(o_t1["logit_ai_t1"] - t1_pt["logit_ai_t1"].numpy()).max(),
        np.abs(o_t1["logit_pr_t1"] - t1_pt["logit_pr_t1"].numpy()).max(),
        np.abs(o_t1["h_l3"] - t1_pt["h_l3"].numpy()).max(),
    ))

    o_t2 = dict(zip(_T2_OUT_NAMES_V210, _run_f(s_t2, {
        "h_l3": o_t1["h_l3"], "side_t1": o_t1["side_t1"], "t1_skip_pools": o_t1["t1_skip_pools"],
        "attention_mask": d_msk.numpy(), "st_ai": o_t1["st_ai"], "st_pr": o_t1["st_pr"],
        "m6_ph_emb": o_t1["m6_ph_emb"], "g_sup": o_t1["g_sup"],
        "z_char": d_zc.numpy(), "m7_surf": d_surf.numpy(), "m7_uisr": d_uisr.numpy(),
    })))
    t2_diff = float(max(
        np.abs(o_t2["logit_ai_final"] - t2_pt["logit_ai_final"].numpy()).max(),
        np.abs(o_t2["logit_promo_final"] - t2_pt["logit_promo_final"].numpy()).max(),
        np.abs(o_t2["emb_ai"] - t2_pt["emb_ai"].numpy()).max(),
        np.abs(o_t2["hop_witness"] - t2_pt["hop_witness"].numpy()).max(),
    ))

    with torch.no_grad():
        la_pt, lp_pt, ts_pt = m_cpu.aggregate_long_chunks(d_cea, d_cep, d_cla, d_clp, d_cmeta, d_cval)
        fu_pt = m_cpu.forward_adaptive_fusion(
            r0_pt["logit_ai_r0"], t2_pt["logit_ai_final"],
            r0_pt["logit_promo_r0"], t2_pt["logit_promo_final"],
            d_ln, r0_pt["p_defer_ai_r0"], r0_pt["p_defer_pr_r0"], d_bf, d_vc,
        )
    o_lg = _run_f(s_lg, {
        "chunk_emb_ai": d_cea.numpy(), "chunk_emb_pr": d_cep.numpy(), "chunk_lg_ai": d_cla.numpy(),
        "chunk_lg_pr": d_clp.numpy(), "chunk_meta": d_cmeta.numpy(), "chunk_valid": d_cval.numpy(),
    })
    long_diff = float(max(
        np.abs(o_lg[0] - la_pt.numpy()).max(),
        np.abs(o_lg[1] - lp_pt.numpy()).max(),
        np.abs(o_lg[2] - ts_pt.numpy()).max(),
    ))

    o_fu = dict(zip(_FUSION_OUT_NAMES_V210, _run_f(s_fu, {
        "z_r0_ai": o_r0[0], "z_deep_ai": o_t2["logit_ai_final"],
        "z_r0_pr": o_r0[1], "z_deep_pr": o_t2["logit_promo_final"],
        "len_norm": d_ln.numpy(), "p_defer_ai_r0": o_r0[2], "p_defer_pr_r0": o_r0[3],
        "bytefb_ratio": d_bf.numpy(), "vocab_cov_ratio": d_vc.numpy(),
    })))
    fus_diff = float(max(
        np.abs(o_fu["logit_ai_fused"] - fu_pt["logit_ai_fused"].numpy()).max(),
        np.abs(o_fu["logit_promo_fused"] - fu_pt["logit_promo_fused"].numpy()).max(),
        np.abs(o_fu["w_r0_ai"] - fu_pt["w_r0_ai"].numpy()).max(),
    ))

    # Strip initializers to lightweight `.skel.onnx` skeletons for bootable ZIP
    skel_paths: list[Path] = []
    skel_raw_total = 0
    for p in onnx_paths:
        sp = out_p / p.name.replace(".onnx", ".skel.onnx")
        skel_raw_total += _strip_onnx_initializers_to_skeleton(p, sp)
        skel_paths.append(sp)

    tok_out = out_p / "bili_zero_unk_wp_v210.json"
    if tok_out.resolve() != tok_src.resolve():
        tok_out.write_bytes(tok_src.read_bytes())

    manifest_out = dict(manifest)
    manifest_out.update({
        "version": ver,
        "format": "MGVZ11_APEXPRISM_V210",
        "arch": model.arch,
        "arch_cfg": {
            k: (list(v) if isinstance(v, (tuple, set)) else v)
            for k, v in model.cfg.items()
        },
        "vocab_size": model.vocab_size,
        "max_len": model.max_len,
        "head_len": model.head_len,
        "tokenizer_file": tok_out.name,
        "use_b2b_hopfield": model.use_b2b_hopfield,
        "use_m6_ph": model.use_m6_ph,
        "use_m7_cnma_uisr": model.use_m7_cnma_uisr,
        "use_local_charlm_inject": model.use_local_charlm_inject,
        "use_quote_scope": model.use_quote_scope,
        "mgvz11_info": mgvz_info,
        "charlm_info": charlm_info,
        "onnx_node_counts": node_counts,
        "onnx_node_counts_total": node_counts_total,
    })
    mf_p = out_p / "manifest.json"
    mf_p.write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")

    boot_zip = out_p / f"meguvizcac-{ver}-bootable-v11.zip"
    with zipfile.ZipFile(boot_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(mgvz_p, mgvz_p.name)
        zf.write(tok_out, tok_out.name)
        zf.write(mf_p, mf_p.name)
        if charlm_info.get("enabled") and charlm_p.is_file():
            zf.write(charlm_p, charlm_p.name)
        for sp in skel_paths:
            zf.write(sp, sp.name)
    boot_bytes = boot_zip.stat().st_size

    onnx_zip = out_p / f"meguvizcac-{ver}-5stage-onnx-fp32exact.zip"
    with zipfile.ZipFile(onnx_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in (*onnx_paths, tok_out, mf_p):
            zf.write(p, p.name)
        if charlm_info.get("enabled") and charlm_p.is_file():
            zf.write(charlm_p, charlm_p.name)

    max_stage_diff = max(r0_diff, t1_diff, t2_diff, long_diff, fus_diff)
    max_boot_bytes = int(round(max_mib * 1024 * 1024))
    return {
        "version": ver,
        "arch": model.arch,
        "bootable_zip": str(boot_zip),
        "bootable_bytes": boot_bytes,
        "bootable_mib": round(boot_bytes / (1024.0 * 1024.0), 4),
        "max_bootable_mib": round(max_mib, 4),
        "bootable_within_budget": bool(boot_bytes <= max_boot_bytes),
        "skeletons_raw_kb": round(skel_raw_total / 1024.0, 1),
        "onnx_zip_mb": round(onnx_zip.stat().st_size / (1024.0 * 1024.0), 4),
        "mgvz11_roundtrip_max_diff": round(rt_max_diff, 8),
        "r0_fp32_max_diff": round(r0_diff, 8),
        "t1_fp32_max_diff": round(t1_diff, 8),
        "t2_fp32_max_diff": round(t2_diff, 8),
        "long_fp32_max_diff": round(long_diff, 8),
        "fusion_fp32_max_diff": round(fus_diff, 8),
        "max_stage_diff": round(max_stage_diff, 8),
        "forbidden_ops_by_stage": forb_all,
        "forbidden_ops_total": int(forb_total),
        "onnx_node_counts": node_counts,
        "onnx_node_counts_total": int(node_counts_total),
        "onnx_exact_pass": bool(
            max_stage_diff < 1e-4 and rt_max_diff < 1e-6 and forb_total == 0 and charlm_info["pass"]
        ),
        "mgvz11_info": mgvz_info,
        "charlm_info": charlm_info,
    }


# ---------------------------------------------------------------------------
# 10. Production `MeguvizV210CascadeEngine` (3-Tier + Token-Budget + Batched Long-Doc)
# ---------------------------------------------------------------------------

class MeguvizV210CascadeEngine:
    """High-Throughput 3-Tier Cascade (`R0-Turbo -> Tier-1 L4 -> Tier-2 Remaining Layers -> AdaptiveFusion`).

    Features:
      - Bi-directional Tier-0 R0 exit (Safe Human + High-Confidence Safe AI) with `ai_only` mode.
      - Zero-duplicate-compute Tier-1 -> Tier-2 split (Tier-2 runs ONLY `L4..L7` / `L4..L11` on trimmed mask).
      - Length-Sorted Token-Budget Batching (`B * L <= token_budget`, default `2048`) minimizing pad FLOPs.
      - Batched Long-Doc Chunk execution across all long documents in a batch.
      - Optional `enable_pro_int8_batch` (`B >= 8` only, pure-FP32 always for `B < 8`).
    """

    def __init__(
        self,
        release_dir: str | Path,
        intra_threads: int = 4,
        r0_threads: int = 2,
        ai_only: bool = False,
        token_budget: int = 2048,
        enable_pro_int8_batch: bool = False,
        int8_batch_min: int = 8,
        threads: int | None = None,
        enable_meta_auto: bool = True,
    ) -> None:
        self.release_dir = Path(release_dir)
        self.manifest = json.loads((self.release_dir / "manifest.json").read_text(encoding="utf-8"))
        eff_threads = int(threads) if threads is not None else int(intra_threads)
        self.intra_threads = max(1, eff_threads)
        self.r0_threads = max(1, int(r0_threads))
        self.ai_only = bool(ai_only)
        self.token_budget = max(256, int(token_budget))
        self.enable_pro_int8_batch = bool(enable_pro_int8_batch)
        self.int8_batch_min = max(8, int(int8_batch_min))

        tok_name = str(self.manifest.get("tokenizer_file", "bili_zero_unk_wp_v210.json"))
        tok_p = self.release_dir / tok_name
        if not tok_p.is_file():
            cands = sorted(self.release_dir.glob("*zero_unk*.json")) or sorted(self.release_dir.glob("*.json"))
            tok_p = cands[0]
        self.tokenizer = ZeroUnkWordPieceTokenizerV210(tok_p)

        arch_key = resolve_arch_v210(self.manifest.get("arch", "nano_prism8"))
        self.arch_cfg = dict(self.manifest.get("arch_cfg", ARCH_PRESETS_V210[arch_key]))
        self.max_len = int(self.manifest.get("max_len", self.arch_cfg.get("max_len", MAX_LEN_V210)))
        self.head_len = int(self.manifest.get("head_len", self.arch_cfg.get("head_len", HEAD_LEN_V210)))
        self.long_char_trigger = int(self.manifest.get("long_char_trigger", 300))
        self.engram_buckets = int(self.arch_cfg.get("engram_buckets", 1024))
        self.r0_b2 = int(self.arch_cfg.get("r0_b2", 49152))
        self.r0_b3 = int(self.arch_cfg.get("r0_b3", 32768))
        self.use_quote_scope = bool(self.manifest.get("use_quote_scope", True))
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

        self._t1_path = self.release_dir / "v210_deep_tier1_fp32.onnx"
        self._t2_path = self.release_dir / "v210_deep_tier2_fp32.onnx"
        self.sess_r0 = _make_sess(self.release_dir / "v210_r0_turbo_fp32.onnx", self.r0_threads)
        self.sess_t1 = _make_sess(self._t1_path, self.intra_threads)
        self.sess_t2 = _make_sess(self._t2_path, self.intra_threads)
        self.sess_long = _make_sess(self.release_dir / "v210_dynaseam_fp32.onnx", self.intra_threads)
        self.sess_fusion = _make_sess(self.release_dir / "v210_adaptive_fusion.onnx", min(2, self.intra_threads))

        self.sess_t1_int8: ort.InferenceSession | None = None
        self.sess_t2_int8: ort.InferenceSession | None = None
        if self.enable_pro_int8_batch:
            self._init_int8_batch_sessions(_make_sess)

        self._in_r0 = {i.name for i in self.sess_r0.get_inputs()}
        self._in_t1 = {i.name for i in self.sess_t1.get_inputs()}
        self._in_t2 = {i.name for i in self.sess_t2.get_inputs()}
        self._in_long = {i.name for i in self.sess_long.get_inputs()}
        self._in_fusion = {i.name for i in self.sess_fusion.get_inputs()}

        self.r0_ai_policy = dict(self.manifest.get("rung0_ai_ltt_policy") or {})
        self.r0_pr_policy = dict(self.manifest.get("rung0_pr_ltt_policy") or {})
        self.tier1_exit_policy = dict(self.manifest.get("tier1_exit_policy") or {})
        self.long_focal_router = dict(self.manifest.get("long_focal_router") or {})
        self.cross_tier_band_cal = dict(self.manifest.get("cross_tier_band_cal") or {})
        self.lut_ai_r0 = self.manifest.get("lut_ai_r0")
        self.lut_ai_full = self.manifest.get("lut_ai_full")
        self.lut_pr_r0 = self.manifest.get("lut_promo_r0")
        self.lut_pr_full = self.manifest.get("lut_promo_full")
        self.temp_ai = float(self.manifest.get("temp_ai", 1.0))
        self.temp_pr = float(self.manifest.get("temp_promo", 1.0))

        # Auto-discover Zero-PII Metadata Fusion Side-Head (`Meta-V2.2` preferred -> `Meta-V2.1` fallback)
        self.enable_meta_auto = bool(enable_meta_auto)
        self.meta_backend: str = "none"
        self.sess_meta: ort.InferenceSession | None = None
        self.meta_cfg: dict[str, Any] = {}
        self.meta_peer_ood_temp: float = 1.6
        if self.enable_meta_auto:
            mv22_onnx = self.release_dir / "v212_meta_v22_fusion.onnx"
            mv22_json = self.release_dir / "meta_v22_fusion_head_v212.json"
            mv21_onnx = self.release_dir / "v210_meta_v2_fusion.onnx"
            mv21_json = self.release_dir / "meta_v2_fusion_head_v210.json"
            if mv22_onnx.is_file():
                self.sess_meta = _make_sess(mv22_onnx, 1)
                self.meta_backend = "meta_v22"
                if mv22_json.is_file():
                    self.meta_cfg = json.loads(mv22_json.read_text(encoding="utf-8"))
                    self.meta_peer_ood_temp = max(1.0, float(self.meta_cfg.get("peer_ood_temp", 1.6)))
            elif mv21_onnx.is_file():
                self.sess_meta = _make_sess(mv21_onnx, 1)
                self.meta_backend = "meta_v21"
                if mv21_json.is_file():
                    self.meta_cfg = json.loads(mv21_json.read_text(encoding="utf-8"))

        self._rust_fe = None
        try:
            from .native_frontend import HAS_RUST_FRONTEND, RustTurboFrontend

            if HAS_RUST_FRONTEND:
                self._rust_fe = RustTurboFrontend(
                    self.tokenizer,
                    max_len=self.max_len,
                    head_len=self.head_len,
                    engram_buckets=self.engram_buckets,
                    trigram_buckets=8192,
                    r0_b2=self.r0_b2,
                    r0_b3=self.r0_b3,
                    use_local_charlm=self.use_local_charlm,
                    bucket_seq_len=False,
                )
                if self.charlm is not None:
                    self._rust_fe.set_group_oof_charlm([], {}, self.charlm)
        except Exception:
            self._rust_fe = None

    def _init_int8_batch_sessions(self, make_sess_fn) -> None:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            cache_dir = self.release_dir / "_int8_batch_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            q_t1 = cache_dir / "v210_deep_tier1_dynint8.onnx"
            q_t2 = cache_dir / "v210_deep_tier2_dynint8.onnx"
            if not q_t1.is_file():
                quantize_dynamic(
                    str(self._t1_path), str(q_t1),
                    op_types_to_quantize=["MatMul"],
                    weight_type=QuantType.QUInt8,
                )
            if not q_t2.is_file():
                quantize_dynamic(
                    str(self._t2_path), str(q_t2),
                    op_types_to_quantize=["MatMul"],
                    weight_type=QuantType.QUInt8,
                )
            self.sess_t1_int8 = make_sess_fn(q_t1, self.intra_threads)
            self.sess_t2_int8 = make_sess_fn(q_t2, self.intra_threads)
        except Exception:
            self.sess_t1_int8 = None
            self.sess_t2_int8 = None

    @staticmethod
    def _run_sess(sess: ort.InferenceSession, valid: set[str], feed: dict[str, np.ndarray]):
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
                clean_texts, need_bpe=True, use_oof_charlm=False, need_quote_scope=self.use_quote_scope,
                already_canonical=True, need_r0=False,
            )
            ids, msk, st, eg, loc = d_rs["ids"], d_rs["msk"], d_rs["st"], d_rs["eg"], d_rs["loc"]
            qsc = d_rs["qsc"] if self.use_quote_scope else np.zeros((len(clean_texts), ids.shape[1], QUOTE_SCOPE_DIM_V161), np.float32)
            bpe_lens = msk.sum(axis=1).astype(np.int64)
        else:
            f56_l, encs, offs_l = [], [], []
            for cl in clean_texts:
                _, f56, _ = extract_style_features_56d(cl)
                e_ids, e_offs = encode_bpe_head_tail_with_offsets_v150(
                    self.tokenizer, cl, max_len=self.max_len, head_len=self.head_len
                )
                f56_l.append(f56)
                encs.append(e_ids)
                offs_l.append(e_offs)
            engs = [make_engram_bigram_ids(s, self.engram_buckets) for s in encs]
            ml = max(2, max(len(s) for s in encs))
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
                if self.use_quote_scope:
                    qsc[i, :ns] = extract_token_quote_scope_4d_v161(clean_texts[i], offs_l[i])
            st = np.stack(f56_l, 0).astype(np.float32)
            bpe_lens = np.array([len(s) for s in encs], dtype=np.int64)
        tok_stats = self.tokenizer.token_stats_from_ids(ids, msk)
        m6_ph, m7_surf, m7_uisr = self._extract_sidecars(clean_texts, bpe_lens)
        return ids, msk, st, eg, loc, qsc, m6_ph, m7_surf, m7_uisr, tok_stats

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

    def _check_r0_bidirectional_exit(self, p_ai_r0: float, p_def_r0: float, p_apd: float, n_chars: int) -> bool:
        """Bi-directional Tier-0 exit: Safe Human (IUT stratified) OR High-Conf Safe AI."""
        pol = self.r0_ai_policy
        if not pol.get("enabled"):
            return False
        # High-confidence Safe AI exit (bi-directional)
        if pol.get("high_ai_enabled", False):
            min_c = int(pol.get("high_ai_min_chars", 24))
            tau_hi = float(pol.get("tau_ai_hi", 0.992))
            def_hi = float(pol.get("high_ai_defer_max", 0.10))
            if n_chars >= min_c and p_ai_r0 >= tau_hi and p_def_r0 <= def_hi:
                return True
        if n_chars > int(pol.get("max_chars", 180)):
            return False
        for s in pol.get("strata", []):
            if int(s["lo_chars"]) <= n_chars <= int(s["hi_chars"]):
                if not s.get("enabled"):
                    return False
                return bool(
                    p_ai_r0 <= float(s["tau_ai_lo"])
                    and p_apd >= float(s["apd_safe_min"])
                    and p_def_r0 <= float(s["defer_max"])
                )
        return False

    def _check_t1_exit(
        self,
        lg_t1_ai: np.ndarray,
        lg_t1_pr: np.ndarray,
        lg_r0_ai: np.ndarray,
        ai_only: bool,
        force_full: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(lg_t1_ai)
        pol = self.tier1_exit_policy
        if force_full or not pol.get("enabled", False):
            return np.zeros((bs,), dtype=bool), np.zeros((bs,), dtype=bool)
        p_ai = self._prob_ai(lg_t1_ai, is_r0=False)
        lo_ai = float(pol.get("tau_ai_lo", 0.04))
        hi_ai = float(pol.get("tau_ai_hi", 0.96))
        agree = (lg_t1_ai * lg_r0_ai) >= 0.0
        ai_exit = ((p_ai <= lo_ai) | (p_ai >= hi_ai)) & agree
        if ai_only:
            pr_exit = np.ones((bs,), dtype=bool)
        else:
            p_pr = self._prob_pr(lg_t1_pr, is_r0=False)
            lo_pr = float(pol.get("tau_pr_lo", 0.03))
            hi_pr = float(pol.get("tau_pr_hi", 0.97))
            pr_exit = (p_pr <= lo_pr) | (p_pr >= hi_pr)
        return ai_exit, pr_exit

    def _plan_token_budget_batches(self, clean_texts: list[str], max_batch: int) -> list[list[int]]:
        """Length-Sorted Token-Budget Batching (`B * est_L <= token_budget`) minimizing padding waste."""
        n = len(clean_texts)
        if n == 0:
            return []
        est_lens = [min(self.max_len, max(8, len(t) + 2)) for t in clean_texts]
        order = sorted(range(n), key=lambda i: est_lens[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_l = 0
        for idx in order:
            el = est_lens[idx]
            cand_max_l = max(cur_max_l, el)
            if cur and (len(cur) >= max_batch or (len(cur) + 1) * cand_max_l > self.token_budget):
                batches.append(cur)
                cur = [idx]
                cur_max_l = el
            else:
                cur.append(idx)
                cur_max_l = cand_max_l
        if cur:
            batches.append(cur)
        return batches

    def _run_deep_subbatch(
        self,
        clean_texts: list[str],
        z_char: np.ndarray,
        lg_r0_ai: np.ndarray,
        supports: np.ndarray,
        force_full: bool,
        ai_only: bool,
        need_emb: bool = False,
    ) -> dict[str, np.ndarray]:
        bs = len(clean_texts)
        ids, msk, st, eg, loc, qsc, m6_ph, m7_surf, m7_uisr, tok_stats = self._prep_deep_inputs(clean_texts)

        use_int8 = (self.sess_t1_int8 is not None and self.sess_t2_int8 is not None and bs >= self.int8_batch_min)
        st1 = self.sess_t1_int8 if use_int8 else self.sess_t1
        st2 = self.sess_t2_int8 if use_int8 else self.sess_t2

        o1 = dict(zip(_T1_OUT_NAMES_V210, self._run_sess(st1, self._in_t1, {
            "input_ids": ids, "attention_mask": msk, "style_feats": st, "engram_ids": eg,
            "local_charlm": loc, "z_char": z_char, "support_pairs": supports, "quote_scope": qsc,
            "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
            "logit_ai_r0": lg_r0_ai.astype(np.float32),
        })))

        lg_ai = o1["logit_ai_t1"].copy()
        lg_pr = o1["logit_pr_t1"].copy()
        emb_ai = np.zeros((bs, AI_END_V130), dtype=np.float32)
        emb_pr = np.zeros((bs, PR_EMB_DIM_V130), dtype=np.float32)
        hop_w = np.zeros((bs, 3), dtype=np.float32)
        tier_ai = np.ones((bs,), dtype=np.int32)
        tier_pr = np.ones((bs,), dtype=np.int32)

        if need_emb:
            t1_ai_exit = np.zeros((bs,), dtype=bool)
            t1_pr_exit = np.zeros((bs,), dtype=bool)
        else:
            t1_ai_exit, t1_pr_exit = self._check_t1_exit(lg_ai, lg_pr, lg_r0_ai, ai_only=ai_only, force_full=force_full)

        need_t2 = np.where(~(t1_ai_exit & t1_pr_exit))[0]
        if len(need_t2) > 0:
            msk_sub = msk[need_t2]
            trim_l = max(2, int(msk_sub.sum(axis=1).max()))
            st2_eff = self.sess_t2_int8 if (self.sess_t2_int8 is not None and len(need_t2) >= self.int8_batch_min) else self.sess_t2
            o2 = dict(zip(_T2_OUT_NAMES_V210, self._run_sess(st2_eff, self._in_t2, {
                "h_l3": o1["h_l3"][need_t2, :trim_l, :],
                "side_t1": o1["side_t1"][need_t2, :trim_l, :],
                "t1_skip_pools": o1["t1_skip_pools"][need_t2],
                "attention_mask": msk_sub[:, :trim_l],
                "st_ai": o1["st_ai"][need_t2],
                "st_pr": o1["st_pr"][need_t2],
                "m6_ph_emb": o1["m6_ph_emb"][need_t2],
                "g_sup": o1["g_sup"][need_t2],
                "z_char": z_char[need_t2],
                "m7_surf": m7_surf[need_t2],
                "m7_uisr": m7_uisr[need_t2],
            })))
            ai_upd = need_t2[~t1_ai_exit[need_t2]]
            if len(ai_upd) > 0:
                mask_u = ~t1_ai_exit[need_t2]
                lg_ai[ai_upd] = o2["logit_ai_final"][mask_u]
                emb_ai[ai_upd] = o2["emb_ai"][mask_u]
                hop_w[ai_upd] = o2["hop_witness"][mask_u]
                tier_ai[ai_upd] = 2
            pr_upd = need_t2[~t1_pr_exit[need_t2]]
            if len(pr_upd) > 0:
                mask_p = ~t1_pr_exit[need_t2]
                lg_pr[pr_upd] = o2["logit_promo_final"][mask_p]
                emb_pr[pr_upd] = o2["emb_pr"][mask_p]
                tier_pr[pr_upd] = 2
            if need_emb:
                emb_ai[need_t2] = o2["emb_ai"]
                emb_pr[need_t2] = o2["emb_pr"]

        return {
            "logit_ai_deep": lg_ai,
            "logit_promo_deep": lg_pr,
            "emb_ai": emb_ai,
            "emb_pr": emb_pr,
            "hop_witness": hop_w,
            "tier_ai": tier_ai,
            "tier_pr": tier_pr,
            "tok_stats": tok_stats,
        }

    def _run_deep_budgeted(
        self,
        clean_texts: list[str],
        z_char: np.ndarray,
        lg_r0_ai: np.ndarray,
        supports: np.ndarray,
        max_batch: int,
        force_full: bool,
        ai_only: bool,
        need_emb: bool = False,
    ) -> dict[str, np.ndarray]:
        n = len(clean_texts)
        lg_ai = np.zeros((n,), dtype=np.float32)
        lg_pr = np.zeros((n,), dtype=np.float32)
        emb_ai = np.zeros((n, AI_END_V130), dtype=np.float32)
        emb_pr = np.zeros((n, PR_EMB_DIM_V130), dtype=np.float32)
        hop_w = np.zeros((n, 3), dtype=np.float32)
        tier_ai = np.zeros((n,), dtype=np.int32)
        tier_pr = np.zeros((n,), dtype=np.int32)
        tok_stats = np.zeros((n, 2), dtype=np.float32)

        for b_idx in self._plan_token_budget_batches(clean_texts, max_batch=max_batch):
            idx_a = np.asarray(b_idx, dtype=np.int64)
            res = self._run_deep_subbatch(
                [clean_texts[i] for i in b_idx],
                z_char[idx_a],
                lg_r0_ai[idx_a],
                supports[idx_a],
                force_full=force_full,
                ai_only=ai_only,
                need_emb=need_emb,
            )
            lg_ai[idx_a] = res["logit_ai_deep"]
            lg_pr[idx_a] = res["logit_promo_deep"]
            emb_ai[idx_a] = res["emb_ai"]
            emb_pr[idx_a] = res["emb_pr"]
            hop_w[idx_a] = res["hop_witness"]
            tier_ai[idx_a] = res["tier_ai"]
            tier_pr[idx_a] = res["tier_pr"]
            tok_stats[idx_a] = res["tok_stats"]

        return {
            "logit_ai_deep": lg_ai,
            "logit_promo_deep": lg_pr,
            "emb_ai": emb_ai,
            "emb_pr": emb_pr,
            "hop_witness": hop_w,
            "tier_ai": tier_ai,
            "tier_pr": tier_pr,
            "tok_stats": tok_stats,
        }

    def _run_fusion(
        self,
        z_r0_ai: np.ndarray,
        z_deep_ai: np.ndarray,
        z_r0_pr: np.ndarray,
        z_deep_pr: np.ndarray,
        clean_texts: list[str],
        p_defer_ai_r0: np.ndarray,
        p_defer_pr_r0: np.ndarray,
        tok_stats: np.ndarray,
    ) -> dict[str, np.ndarray]:
        len_norm = np.array([min(1.0, float(len(c)) / float(self.max_len)) for c in clean_texts], dtype=np.float32)
        o_fu = dict(zip(_FUSION_OUT_NAMES_V210, self._run_sess(self.sess_fusion, self._in_fusion, {
            "z_r0_ai": z_r0_ai.astype(np.float32),
            "z_deep_ai": z_deep_ai.astype(np.float32),
            "z_r0_pr": z_r0_pr.astype(np.float32),
            "z_deep_pr": z_deep_pr.astype(np.float32),
            "len_norm": len_norm,
            "p_defer_ai_r0": p_defer_ai_r0.astype(np.float32),
            "p_defer_pr_r0": p_defer_pr_r0.astype(np.float32),
            "bytefb_ratio": tok_stats[:, 0].astype(np.float32),
            "vocab_cov_ratio": tok_stats[:, 1].astype(np.float32),
        })))
        return o_fu

    def _run_long_docs_batched(
        self,
        long_cleans: list[str],
        max_batch: int,
        force_full: bool,
        ai_only: bool,
    ) -> list[tuple[float, float, float]]:
        """Batched Long-Doc Chunk execution across all long documents simultaneously."""
        n_docs = len(long_cleans)
        if n_docs == 0:
            return []
        fr_cfg = self.long_focal_router or {}
        use_fr = bool(fr_cfg.get("enabled", False))

        doc_plans: list[tuple[list[dict[str, Any]], dict[str, Any] | None]] = []
        all_chunk_texts: list[str] = []
        chunk_slices: list[tuple[int, int, int]] = []  # (start, n_std, has_focal)

        for cl in long_cleans:
            std_chunks = plan_long_chunks_v11(cl, max_chunks=6)
            focal_chunk = None
            if use_fr and len(cl) >= self.long_char_trigger:
                win_c = int(fr_cfg.get("win_chars", 160))
                lam = float(fr_cfg.get("lambda", 0.92))
                kd = (
                    self._rust_fe.kadane_focal_window(cl, win_chars=win_c, lam=lam)
                    if (self._rust_fe is not None and hasattr(self._rust_fe, "kadane_focal_window"))
                    else None
                )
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
            st_pos = len(all_chunk_texts)
            all_chunk_texts.extend(c["text"] for c in std_chunks)
            if focal_chunk is not None:
                all_chunk_texts.append(focal_chunk["text"])
            chunk_slices.append((st_pos, len(std_chunks), 1 if focal_chunk is not None else 0))
            doc_plans.append((std_chunks, focal_chunk))

        # Single batched R0 + Length-Sorted Token-Budget Deep across ALL chunks of ALL long docs!
        c1, c2, c3, cm, cf, sups, m6_ph, m7_surf, m7_uisr = self._extract_r0_clean(all_chunk_texts)
        la0_c, lp0_c, da0_c, dp0_c, _, zc_c = self._run_sess(self.sess_r0, self._in_r0, {
            "c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf,
            "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
        })
        dp_c = self._run_deep_budgeted(
            all_chunk_texts, zc_c, la0_c, sups,
            max_batch=max_batch, force_full=True, ai_only=ai_only, need_emb=True,
        )

        # Batched DynaSeam-v2 across all long docs
        max_c = max(s[1] for s in chunk_slices)
        b_cea = np.zeros((n_docs, max_c, AI_END_V130), dtype=np.float32)
        b_cep = np.zeros((n_docs, max_c, PR_EMB_DIM_V130), dtype=np.float32)
        b_cla = np.zeros((n_docs, max_c), dtype=np.float32)
        b_clp = np.zeros((n_docs, max_c), dtype=np.float32)
        b_meta = np.zeros((n_docs, max_c, CHUNK_META_DIM_V11), dtype=np.float32)
        b_val = np.zeros((n_docs, max_c), dtype=np.float32)
        doc_tok_stats = np.zeros((n_docs, 2), dtype=np.float32)

        for di, ((st_pos, n_std, _), (std_chunks, _)) in enumerate(zip(chunk_slices, doc_plans)):
            en_pos = st_pos + n_std
            b_cea[di, :n_std] = dp_c["emb_ai"][st_pos:en_pos]
            b_cep[di, :n_std] = dp_c["emb_pr"][st_pos:en_pos]
            b_cla[di, :n_std] = dp_c["logit_ai_deep"][st_pos:en_pos]
            b_clp[di, :n_std] = dp_c["logit_promo_deep"][st_pos:en_pos]
            b_meta[di, :n_std] = np.stack([c["chunk_meta"] for c in std_chunks], 0)
            b_val[di, :n_std] = 1.0
            doc_tok_stats[di] = dp_c["tok_stats"][st_pos:en_pos].mean(axis=0)

        da_std, dp_std, ts_std = self._run_sess(self.sess_long, self._in_long, {
            "chunk_emb_ai": b_cea, "chunk_emb_pr": b_cep, "chunk_lg_ai": b_cla,
            "chunk_lg_pr": b_clp, "chunk_meta": b_meta, "chunk_valid": b_val,
        })

        # Batched doc-level R0 + Context-Adaptive Fusion
        dc1, dc2, dc3, dcm, dcf, _, dm6, dm7s, dm7u = self._extract_r0_clean(long_cleans)
        la0_d, lp0_d, da0_d, dp0_d, _, _ = self._run_sess(self.sess_r0, self._in_r0, {
            "c1": dc1, "c2": dc2, "c3": dc3, "mask": dcm, "feats": dcf,
            "m6_ph": dm6, "m7_surf": dm7s, "m7_uisr": dm7u,
        })
        fu_d = self._run_fusion(la0_d, da_std, lp0_d, dp_std, long_cleans, da0_d, dp0_d, doc_tok_stats)

        results: list[tuple[float, float, float]] = []
        titan_gate = float(fr_cfg.get("titan_gate", 0.85))
        for di, ((st_pos, n_std, has_f), (_, focal_chunk)) in enumerate(zip(chunk_slices, doc_plans)):
            doc_ai = float(fu_d["logit_ai_fused"][di])
            doc_pr = float(dp_std[di])
            titan_s = float(ts_std[di])
            if has_f and focal_chunk is not None:
                fq = float(focal_chunk["chunk_meta"][3])
                if fq < 0.25 and titan_s >= titan_gate:
                    f_idx = st_pos + n_std
                    fu_f = self._run_fusion(
                        la0_c[f_idx : f_idx + 1], dp_c["logit_ai_deep"][f_idx : f_idx + 1],
                        lp0_c[f_idx : f_idx + 1], dp_c["logit_promo_deep"][f_idx : f_idx + 1],
                        [focal_chunk["text"]], da0_c[f_idx : f_idx + 1], dp0_c[f_idx : f_idx + 1],
                        dp_c["tok_stats"][f_idx : f_idx + 1],
                    )
                    doc_ai = max(doc_ai, float(fu_f["logit_ai_fused"][0]))
            results.append((doc_ai + 1e-3 * float(expit(titan_s)), doc_pr, titan_s))
        return results

    def _apply_cross_tier_band_ai(self, prob_ai: float, tier_ai: int, is_hi_exit: bool) -> tuple[float, float]:
        """Monotonic Cross-Tier Rank-Band Remapping eliminating score-seam inversions across T0/T1/T2."""
        p_raw = min(max(float(prob_ai), 1e-6), 1.0 - 1e-6)
        cfg = self.cross_tier_band_cal
        b0_lo = cfg.get("b_t0_lo", (0.00005, 0.0015))
        b1_lo = cfg.get("b_t1_lo", (0.0015, 0.0045))
        b2 = cfg.get("b_t2", (0.0045, 0.9955))
        b1_hi = cfg.get("b_t1_hi", (0.9955, 0.9985))
        b0_hi = cfg.get("b_t0_hi", (0.9985, 0.99995))

        if tier_ai == 0:
            if is_hi_exit:
                tau_hi = min(0.9999, float(cfg.get("tau_r0_hi", 0.995)))
                t = min(1.0, max(0.0, (p_raw - tau_hi) / max(1e-6, 1.0 - tau_hi)))
                p_out = float(b0_hi[0]) + t * (float(b0_hi[1]) - float(b0_hi[0]))
            else:
                tau_lo = max(1e-4, float(cfg.get("tau_r0_lo_max", 0.02)))
                t = min(1.0, max(0.0, p_raw / tau_lo))
                p_out = float(b0_lo[0]) + t * (float(b0_lo[1]) - float(b0_lo[0]))
        elif tier_ai == 1:
            if is_hi_exit:
                tau_hi = min(0.9999, float(cfg.get("tau_t1_hi", 0.97)))
                t = min(1.0, max(0.0, (p_raw - tau_hi) / max(1e-6, 1.0 - tau_hi)))
                p_out = float(b1_hi[0]) + t * (float(b1_hi[1]) - float(b1_hi[0]))
            else:
                tau_lo = max(1e-4, float(cfg.get("tau_t1_lo", 0.04)))
                t = min(1.0, max(0.0, p_raw / tau_lo))
                p_out = float(b1_lo[0]) + t * (float(b1_lo[1]) - float(b1_lo[0]))
        else:
            p_out = float(b2[0]) + p_raw * (float(b2[1]) - float(b2[0]))

        p_out = min(max(float(p_out), 1e-6), 1.0 - 1e-6)
        return float(math.log(p_out / (1.0 - p_out))), p_out

    _ZERO_PII_META_KEYS: frozenset[str] = frozenset({
        "video_id", "posted_ts", "posted_at_display", "posted_time_display",
        "is_top", "comment_level", "thread_reply_count", "thread_loaded_reply_count",
        "loaded_rep_zero", "video_title", "title", "cross_vid_exact_dup_cnt", "meta_features",
    })

    @classmethod
    def _sanitize_zero_pii_meta(cls, raw_meta: dict[str, Any] | None) -> dict[str, Any]:
        """Extract strictly Zero-PII metadata fields (ignores uid/uname/like_count/ip/account_level)."""
        if not isinstance(raw_meta, dict) or not raw_meta:
            return {}
        clean_m: dict[str, Any] = {}
        for k in cls._ZERO_PII_META_KEYS:
            if k in raw_meta and raw_meta[k] is not None:
                clean_m[k] = raw_meta[k]
        if "video_id" not in clean_m:
            for alias in ("bvid", "oid"):
                if raw_meta.get(alias) is not None and str(raw_meta[alias]).strip():
                    clean_m["video_id"] = str(raw_meta[alias]).strip()
                    break
        if "posted_ts" not in clean_m and raw_meta.get("ctime") is not None:
            clean_m["posted_ts"] = raw_meta["ctime"]
        if "thread_reply_count" not in clean_m and raw_meta.get("rcount") is not None:
            clean_m["thread_reply_count"] = raw_meta["rcount"]
        if "is_top" not in clean_m and "comment_level" not in clean_m and raw_meta.get("root") is not None:
            try:
                clean_m["is_top"] = int(raw_meta["root"]) == 0
            except Exception:
                pass
        return clean_m

    def _apply_meta_auto(
        self,
        raw_texts: list[str],
        meta_dicts: list[dict[str, Any]],
        results: list[dict[str, Any]],
        meta_mode: str = "auto",
    ) -> list[dict[str, Any]]:
        """Unified Auto-Routing Text + Zero-PII Metadata Linkage.

        - Zero metadata (or `meta_mode == 'off'`): bit-exact `0.0` drift pure-text output (`text_only`).
        - Partial metadata (any subset of clock/struct/reply/title without cohort peers): `meta_v22_partial` / `meta_v21_partial`.
        - Full comment-section batch (same `video_id` >= 2 comments): `meta_v22_full` / `meta_v21_full` LOO cascade linkage.
        """
        n = len(results)
        for r in results:
            r["logit_ai_text"] = float(r["logit_ai"])
            r["prob_ai_text"] = float(r["prob_ai"])
            r["meta_delta_logit"] = 0.0
            r["meta_mode_used"] = "text_only"
            r["meta_active_groups"] = []
            r["meta_backend"] = self.meta_backend

        has_any_meta = any(bool(md) for md in meta_dicts)
        if meta_mode == "off" or self.sess_meta is None or not has_any_meta:
            return results

        p_text = np.array([float(r["prob_ai_text"]) for r in results], dtype=np.float64)
        p_clip = np.clip(p_text, 1e-5, 1.0 - 1e-5)
        z_cal = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        use_cohort = (meta_mode != "single")

        # Auto-compute batch cross-video exact dup count (>=12c) only when caller did not pre-supply it
        meta_rows: list[dict[str, Any]] = []
        txt_vids: dict[str, set[str]] = {}
        for t_raw, md in zip(raw_texts, meta_dicts):
            vid_s = str(md.get("video_id") or "").strip()
            if vid_s and len(t_raw) >= 12:
                txt_vids.setdefault(t_raw.strip(), set()).add(vid_s)
        for t_raw, md in zip(raw_texts, meta_dicts):
            row = dict(md)
            row["text"] = t_raw
            if "cross_vid_exact_dup_cnt" not in row and len(t_raw) >= 12 and row.get("video_id"):
                cnt_v = len(txt_vids.get(t_raw.strip(), set()))
                if cnt_v >= 2:
                    row["cross_vid_exact_dup_cnt"] = cnt_v
            meta_rows.append(row)

        if self.meta_backend == "meta_v22":
            from .train_v212_meta_v22_head import (
                META_V22_MASK_GROUPS,
                extract_meta_v22_features_batch,
                extract_meta_v24_features_batch,
                extract_meta_v25_features_batch,
            )

            p_peer = expit(z_cal.astype(np.float64) / self.meta_peer_ood_temp) if self.meta_peer_ood_temp > 1.0 else p_clip
            meta_in_names = {inp.name for inp in self.sess_meta.get_inputs()}
            use_m40 = "meta40" in meta_in_names
            use_m36 = "meta36" in meta_in_names
            _m_key = "meta40" if use_m40 else ("meta36" if use_m36 else "meta32")
            _m_fn = (
                extract_meta_v25_features_batch
                if use_m40
                else (extract_meta_v24_features_batch if use_m36 else extract_meta_v22_features_batch)
            )
            X_m, M_m, L_m = _m_fn(meta_rows, p_peer, use_cohort=use_cohort)
            if float(M_m.sum()) <= 0.0:
                return results
            lg_f, p_f, dl_f = self.sess_meta.run(
                None,
                {"logit_ai_text": z_cal, "text_len": L_m, _m_key: X_m, "group_mask5": M_m},
            )
            group_names = META_V22_MASK_GROUPS
            cohort_idx = 4
            prefix = "meta_v25" if use_m40 else ("meta_v24" if use_m36 else "meta_v22")
        elif self.meta_backend == "meta_v21":
            from .train_v210_meta_v2_head import META_V2_MASK_GROUPS, extract_meta_v2_features_batch

            X_m, M_m, L_m = extract_meta_v2_features_batch(meta_rows, p_clip, use_cohort=use_cohort)
            if float(M_m.sum()) <= 0.0:
                return results
            lg_f, p_f, dl_f = self.sess_meta.run(
                None,
                {"logit_ai_text": z_cal, "text_len": L_m, "meta14": X_m, "group_mask4": M_m},
            )
            group_names = META_V2_MASK_GROUPS
            cohort_idx = 3
            prefix = "meta_v21"
        else:
            return results

        for i in range(n):
            active = [g for g, flg in zip(group_names, M_m[i]) if float(flg) > 0.5]
            if not active:
                continue  # Bit-exact 0.0 drift preserved for text-only rows in mixed batches!
            results[i]["logit_ai"] = float(lg_f[i])
            results[i]["prob_ai"] = float(p_f[i])
            results[i]["meta_delta_logit"] = float(dl_f[i])
            results[i]["meta_active_groups"] = active
            results[i]["meta_mode_used"] = f"{prefix}_full" if float(M_m[i, cohort_idx]) > 0.5 else f"{prefix}_partial"
        return results

    def predict_batch(
        self,
        texts: list[str] | list[dict[str, Any]] | list[str | dict[str, Any]],
        max_batch: int = 32,
        force_full: bool = False,
        ai_only: bool | None = None,
        metas: list[dict[str, Any] | None] | None = None,
        meta_mode: str = "auto",
    ) -> list[dict[str, Any]]:
        if not texts:
            return []
        if metas is not None and len(metas) != len(texts):
            raise ValueError(f"metas len ({len(metas)}) != texts len ({len(texts)})")
        raw_texts: list[str] = []
        meta_dicts: list[dict[str, Any]] = []
        for idx_item, item in enumerate(texts):
            if isinstance(item, dict):
                raw_t = str(item.get("text") or item.get("comment") or item.get("content") or item.get("message") or "")
                merged = dict(item)
                if metas is not None and isinstance(metas[idx_item], dict):
                    merged.update(metas[idx_item])
                raw_texts.append(raw_t)
                meta_dicts.append(self._sanitize_zero_pii_meta(merged))
            else:
                raw_texts.append(str(item or ""))
                ext_m = metas[idx_item] if metas is not None else None
                meta_dicts.append(self._sanitize_zero_pii_meta(ext_m))

        eff_ai_only = self.ai_only if ai_only is None else bool(ai_only)
        use_band_cal = (not force_full) and bool(self.cross_tier_band_cal.get("enabled", False))
        if self._rust_fe is not None:
            cleans, _ = self._rust_fe.canonicalize_with_spoof_batch(raw_texts, max_chars=2048)
        else:
            cleans = [canonicalize_zero_pii_v150(t)[0] for t in raw_texts]

        out: list[dict[str, Any] | None] = [None] * len(raw_texts)
        short_idx = [i for i, cl in enumerate(cleans) if len(cl) < self.long_char_trigger]
        long_idx = [i for i, cl in enumerate(cleans) if len(cl) >= self.long_char_trigger]

        if long_idx:
            long_res = self._run_long_docs_batched(
                [cleans[i] for i in long_idx], max_batch=max_batch, force_full=force_full, ai_only=eff_ai_only
            )
            for li, (da, dp, ts) in zip(long_idx, long_res):
                p_da = float(self._prob_ai(np.array([da], np.float32))[0])
                if use_band_cal:
                    da, p_da = self._apply_cross_tier_band_ai(p_da, 3, False)
                out[li] = {
                    "logit_ai": da,
                    "prob_ai": p_da,
                    "logit_promo": dp,
                    "prob_promo": float(self._prob_pr(np.array([dp], np.float32))[0]),
                    "exit_tier_ai": 3,
                    "exit_tier_promo": 3,
                    "titan_surprise_max": ts,
                }

        for st in range(0, len(short_idx), max_batch):
            sub_idx = short_idx[st : st + max_batch]
            sub_cl = [cleans[i] for i in sub_idx]
            c1, c2, c3, cm, cf, sups, m6_ph, m7_surf, m7_uisr = self._extract_r0_clean(sub_cl)
            la0, lp0, da0, dp0, papd0, zc = self._run_sess(self.sess_r0, self._in_r0, {
                "c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf,
                "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
            })
            pa0 = self._prob_ai(la0, is_r0=True)
            pp0 = self._prob_pr(lp0, is_r0=True)

            ai_exit = np.zeros((len(sub_idx),), dtype=bool)
            pr_exit = np.zeros((len(sub_idx),), dtype=bool)
            if not force_full:
                for j, cl in enumerate(sub_cl):
                    ai_exit[j] = self._check_r0_bidirectional_exit(float(pa0[j]), float(da0[j]), float(papd0[j]), len(cl))
                    if eff_ai_only:
                        pr_exit[j] = ai_exit[j]
                    else:
                        pr_pol = self.r0_pr_policy
                        if pr_pol.get("enabled") and len(cl) <= int(pr_pol.get("max_chars", 180)):
                            pr_exit[j] = bool(
                                pp0[j] <= float(pr_pol.get("tau_promo", 0.015))
                                and dp0[j] <= float(pr_pol.get("defer_max", 0.35))
                            )

            need_deep = np.where(~(ai_exit & pr_exit))[0]
            dp_res = None
            fu_res = None
            deep_map: dict[int, int] = {}
            if len(need_deep) > 0:
                deep_cl = [sub_cl[j] for j in need_deep]
                dp_res = self._run_deep_budgeted(
                    deep_cl, zc[need_deep], la0[need_deep], sups[need_deep],
                    max_batch=max_batch, force_full=force_full, ai_only=eff_ai_only, need_emb=False,
                )
                fu_res = self._run_fusion(
                    la0[need_deep], dp_res["logit_ai_deep"],
                    lp0[need_deep], dp_res["logit_promo_deep"],
                    deep_cl, da0[need_deep], dp0[need_deep], dp_res["tok_stats"],
                )
                p_ai_d = self._prob_ai(fu_res["logit_ai_fused"], is_r0=False)
                p_pr_d = self._prob_pr(fu_res["logit_promo_fused"], is_r0=False)
                p_ai_t1_raw = self._prob_ai(dp_res["logit_ai_deep"], is_r0=False)
                p_pr_t1_raw = self._prob_pr(dp_res["logit_promo_deep"], is_r0=False)
                deep_map = {int(j): k for k, j in enumerate(need_deep)}

            r0_hi_en = bool(self.r0_ai_policy.get("high_ai_enabled", False))
            r0_hi_tau = float(self.r0_ai_policy.get("tau_ai_hi", 0.992))
            t1_hi_en = bool(self.tier1_exit_policy.get("ai_hi_enabled", self.tier1_exit_policy.get("enabled", False)))
            t1_hi_tau = float(self.tier1_exit_policy.get("tau_ai_hi", 0.97))

            for j, g_idx in enumerate(sub_idx):
                if ai_exit[j]:
                    f_la, f_pa, t_a = float(la0[j]), float(pa0[j]), 0
                    is_hi = bool(r0_hi_en and f_pa >= r0_hi_tau)
                else:
                    k = deep_map[j]
                    t_a = int(dp_res["tier_ai"][k])
                    if t_a == 1:
                        f_la, f_pa = float(dp_res["logit_ai_deep"][k]), float(p_ai_t1_raw[k])
                        is_hi = bool(t1_hi_en and f_pa >= t1_hi_tau)
                    else:
                        f_la, f_pa = float(fu_res["logit_ai_fused"][k]), float(p_ai_d[k])
                        is_hi = False
                if use_band_cal:
                    f_la, f_pa = self._apply_cross_tier_band_ai(f_pa, t_a, is_hi)
                if pr_exit[j]:
                    f_lp, f_pp, t_p = float(lp0[j]), float(pp0[j]), 0
                else:
                    k = deep_map[j]
                    t_p = int(dp_res["tier_pr"][k])
                    if t_p == 1:
                        f_lp, f_pp = float(dp_res["logit_promo_deep"][k]), float(p_pr_t1_raw[k])
                    else:
                        f_lp, f_pp = float(fu_res["logit_promo_fused"][k]), float(p_pr_d[k])
                out[g_idx] = {
                    "logit_ai": f_la,
                    "prob_ai": f_pa,
                    "logit_promo": f_lp,
                    "prob_promo": f_pp,
                    "exit_tier_ai": t_a,
                    "exit_tier_promo": t_p,
                    "titan_surprise_max": 0.0,
                }
        res_list = [x for x in out if x is not None]
        return self._apply_meta_auto(raw_texts, meta_dicts, res_list, meta_mode=meta_mode)

    def predict_comments(
        self,
        items: list[str | dict[str, Any]],
        max_batch: int = 32,
        force_full: bool = False,
        ai_only: bool | None = None,
        meta_mode: str = "auto",
    ) -> list[dict[str, Any]]:
        """Unified batch API accepting comment dicts (with optional Zero-PII metadata) or plain strings."""
        return self.predict_batch(items, max_batch=max_batch, force_full=force_full, ai_only=ai_only, meta_mode=meta_mode)

    def predict(
        self,
        item: str | dict[str, Any],
        meta: dict[str, Any] | None = None,
        force_full: bool = False,
        ai_only: bool | None = None,
        meta_mode: str = "auto",
    ) -> dict[str, Any]:
        """Single-comment unified API auto-routing between pure-text and partial-metadata mode."""
        return self.predict_batch(
            [item],
            max_batch=1,
            force_full=force_full,
            ai_only=ai_only,
            metas=([meta] if meta is not None else None),
            meta_mode=meta_mode,
        )[0]


# ---------------------------------------------------------------------------
# 11. Automated CI Gate Suite (`run_v210_ci_gates`)
# ---------------------------------------------------------------------------

def run_v210_ci_gates(
    model: MeguvizV210ApexPrismModel,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    export_report: dict[str, Any],
    release_dir: str | Path,
    device: torch.device | str = "cpu",
    charlm: CompactCharLMV150 | None = None,
    engine: MeguvizV210CascadeEngine | None = None,
) -> dict[str, Any]:
    """Comprehensive automated CI suite for `v2.1.0-ApexPrism-V2` (Zero-UNK, MGVZ11, ONNX, C1, F6, P1, Engine)."""
    dev = torch.device(device)
    model.to(dev).eval()
    rel_p = Path(release_dir)
    eng = engine if engine is not None else MeguvizV210CascadeEngine(rel_p, intra_threads=4, r0_threads=2)
    ci: dict[str, Any] = {}

    def _infer(texts: list[str], pad_to: int | None = None) -> dict[str, torch.Tensor]:
        cleans = [canonicalize_zero_pii_v150(t)[0] for t in texts]
        c1, c2, c3, cm, cf, _, sups = extract_apex_char_batch_v160(
            cleans, b2=model.r0_b2, b3=model.r0_b3, already_canonical=True, charlm=charlm
        )
        bs = len(cleans)
        if pad_to is not None and c1.shape[1] < pad_to:
            dp = pad_to - c1.shape[1]
            c1 = np.pad(c1, ((0, 0), (0, dp)))
            c2 = np.pad(c2, ((0, 0), (0, dp)))
            c3 = np.pad(c3, ((0, 0), (0, dp)))
            cm = np.pad(cm, ((0, 0), (0, dp)))

        f56_l, encs, offs_l = [], [], []
        for cl in cleans:
            _, f56, _ = extract_style_features_56d(cl)
            e_i, e_o = encode_bpe_head_tail_with_offsets_v150(
                tokenizer, cl, max_len=model.max_len, head_len=model.head_len
            )
            f56_l.append(f56)
            encs.append(e_i)
            offs_l.append(e_o)
        engs = [make_engram_bigram_ids(s, model.engram_buckets) for s in encs]
        ml = max(2, max(len(s) for s in encs))
        if pad_to is not None:
            ml = min(model.max_len, max(ml, pad_to))
        ids = np.full((bs, ml), tokenizer.pad_id, np.int64)
        msk = np.zeros((bs, ml), np.int64)
        eg = np.zeros((bs, ml), np.int64)
        loc = np.zeros((bs, ml, LOCAL_CHARLM_DIM_V150), np.float32)
        qsc = np.zeros((bs, ml, QUOTE_SCOPE_DIM_V161), np.float32)
        for i, s in enumerate(encs):
            ns = min(len(s), ml)
            ids[i, :ns], msk[i, :ns], eg[i, :ns] = s[:ns], 1, engs[i][:ns]
            if charlm is not None:
                loc[i, :ns] = charlm.extract_token_local_8ch(cleans[i], offs_l[i][:ns])
            if model.use_quote_scope:
                qsc[i, :ns] = extract_token_quote_scope_4d_v161(cleans[i], offs_l[i][:ns])
        bpe_lens = np.array([len(s) for s in encs], dtype=np.int64)
        tok_stats = tokenizer.token_stats_from_ids(ids, msk)
        len_norm = np.array([min(1.0, float(len(c)) / float(model.max_len)) for c in cleans], dtype=np.float32)
        m6_ph, m7_surf, m7_uisr = extract_v170_sidecar_batch(cleans, bpe_lens, charlm=charlm)
        with torch.no_grad():
            return model(
                torch.from_numpy(ids).to(dev),
                torch.from_numpy(msk).to(dev),
                torch.from_numpy(np.stack(f56_l, 0).astype(np.float32)).to(dev),
                torch.from_numpy(eg).to(dev),
                torch.from_numpy(loc).to(dev),
                torch.from_numpy(c1).to(dev),
                torch.from_numpy(c2).to(dev),
                torch.from_numpy(c3).to(dev),
                torch.from_numpy(cm).to(dev),
                torch.from_numpy(cf).to(dev),
                torch.from_numpy(sups).to(dev),
                torch.from_numpy(qsc).to(dev),
                torch.from_numpy(m6_ph).to(dev),
                torch.from_numpy(m7_surf).to(dev),
                torch.from_numpy(m7_uisr).to(dev),
                len_norm=torch.from_numpy(len_norm).to(dev),
                bytefb_ratio=torch.from_numpy(tok_stats[:, 0]).to(dev),
                vocab_cov_ratio=torch.from_numpy(tok_stats[:, 1]).to(dev),
                return_emb64=True,
            )

    # 1. Zero-[UNK] Tokenizer Gate
    hard_sents = [
        "“总的来说”——这不是纯纯的标题党吗…`code` 测试💰🎣🤤👉✅🔥",
        "①第一点：核心机制在于【高效协同】；②第二点：支持罕见汉字𠀀𠮷龘龖與emoji🥳🤖🧠！",
        "💰💰🎣🎣🤤🤤连续表情+RareCJK: 𪚥𫠆—…‘单引号’",
    ]
    encs_hard = tokenizer.encode_batch(hard_sents)
    unk_cnt = sum(sum(1 for tid in e.ids if int(tid) == tokenizer.unk_id) for e in encs_hard)
    stats_hard = tokenizer.token_stats_batch(encs_hard)
    ci["V210_T0_zero_unk_tokenizer"] = {
        "unk_count": int(unk_cnt),
        "bytefb_ratios": [round(float(x), 4) for x in stats_hard[:, 0]],
        "vocab_cov_ratios": [round(float(x), 4) for x in stats_hard[:, 1]],
        "pass": bool(unk_cnt == 0 and np.allclose(stats_hard[:, 0] + stats_hard[:, 1], 1.0, atol=1e-5)),
    }

    # 2. Export / MGVZ11 / Forbidden Ops / Bootable Budget
    ci["V210_E1_mgvz11_roundtrip"] = {
        "max_abs_diff": export_report["mgvz11_roundtrip_max_diff"],
        "pass": bool(export_report["mgvz11_roundtrip_max_diff"] < 1e-6),
    }
    ci["V210_E2_bootable_budget"] = {
        "bootable_mib": export_report["bootable_mib"],
        "max_bootable_mib": export_report["max_bootable_mib"],
        "pass": bool(export_report["bootable_within_budget"]),
    }
    ci["V210_E3_onnx_forb_zero_and_parity"] = {
        "forbidden_ops_total": export_report["forbidden_ops_total"],
        "max_stage_diff": export_report["max_stage_diff"],
        "node_counts_total": export_report["onnx_node_counts_total"],
        "pass": bool(export_report["onnx_exact_pass"]),
    }

    # 3. C1 Zero-PII across ALL tiers
    oa = _infer(["回复 @测试A : 关注工种号交流2群 168688884 助理老师：xhs54199 领取资料[doge]"])
    ob = _infer(["回复 @UltraLongRandomUserName_998877665544332211 : 关注工种号交流2群 999888777 助理老师：abc98765 领取资料[doge]"])
    pii_keys = ("logit_ai_r0", "p_apd_safe", "logit_ai_t1", "logit_ai_deep", "logit_ai", "logit_promo_r0", "logit_pr_t1", "logit_promo_deep", "logit_promo")
    pii_d = float(max(abs(float(oa[k][0].item()) - float(ob[k][0].item())) for k in pii_keys))
    ci["V210_C1_zero_pii_all_tiers"] = {"max_abs_diff": pii_d, "pass": bool(pii_d == 0.0)}

    # 4. F6 Structural Promo->AI Firewall (+12 Promo weights/biases across R0, T1, T2, Fusion, Long-Agg -> uint32 xor === 0!)
    t_fw = ["笑死我了，这个插件装完直接起飞[doge]", "关注工种号交流2群 168688884 领全套资料💰👉✅"]
    o_base = _infer(t_fw)
    with torch.no_grad():
        c_meta_fw = torch.tensor([[[0.0, 0.5, 0.4, 0.0, 0.0, 1.0], [0.5, 1.0, 0.4, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
        c_val_fw = torch.ones((1, 2), device=dev, dtype=torch.float32)
        ld_ai_b, _, ts_b = model.aggregate_long_chunks(
            o_base["emb_ai"].unsqueeze(0), o_base["emb_pr"].unsqueeze(0),
            o_base["logit_ai_deep"].unsqueeze(0), o_base["logit_promo_deep"].unsqueeze(0), c_meta_fw, c_val_fw,
        )
        pr_params = [
            model.rung0.promo_head.bias,
            model.t1_pr_head[-1].bias,
            model.skip_gate_pr,
            model.pr_attr_attn[-1].bias,
            model.cbm_pr_enc.bias,
            model.promo_head.bias,
            model.adaptive_fusion.pr_gate_net[-1].bias,
            model.adaptive_fusion.pr_bias,
            model.long_agg.long_pr_attn[-1].bias,
            model.long_agg.long_pr_head.bias,
        ]
        saved = [p.clone() for p in pr_params]
        for p in pr_params:
            p.add_(12.0)
        o_pert = _infer(t_fw)
        ld_ai_p, _, ts_p = model.aggregate_long_chunks(
            o_pert["emb_ai"].unsqueeze(0), o_pert["emb_pr"].unsqueeze(0),
            o_pert["logit_ai_deep"].unsqueeze(0), o_pert["logit_promo_deep"].unsqueeze(0), c_meta_fw, c_val_fw,
        )
        for p, sv in zip(pr_params, saved):
            p.copy_(sv)
    ai_fw_keys = ("logit_ai_r0", "p_defer_ai_r0", "p_apd_safe", "logit_ai_t1", "logit_ai_deep", "logit_ai", "w_r0_ai", "emb64")
    fw_diff = float(max(
        max((o_base[k] - o_pert[k]).abs().max().item() for k in ai_fw_keys),
        float((ld_ai_b - ld_ai_p).abs().max().item()),
        float((ts_b - ts_p).abs().max().item()),
    ))
    fw_xor = int(max(
        max(int(np.bitwise_xor(o_base[k].detach().float().cpu().numpy().view(np.uint32), o_pert[k].detach().float().cpu().numpy().view(np.uint32)).max()) for k in ai_fw_keys),
        int(np.bitwise_xor(ld_ai_b.detach().float().cpu().numpy().view(np.uint32), ld_ai_p.detach().float().cpu().numpy().view(np.uint32)).max()),
        int(np.bitwise_xor(ts_b.detach().float().cpu().numpy().view(np.uint32), ts_p.detach().float().cpu().numpy().view(np.uint32)).max()),
    ))
    ci["V210_F6_promo_to_ai_firewall"] = {
        "max_leak_diff": fw_diff,
        "max_uint32_xor": fw_xor,
        "pass": bool(fw_diff == 0.0 and fw_xor == 0),
    }

    # 5. P1 Exact Pad Invariance (odd & even -> < 1e-5)
    p1_s = _infer(["笑死，这不就是纯纯的标题党吗💰"], pad_to=None)
    p1_o = _infer(["笑死，这不就是纯纯的标题党吗💰"], pad_to=127)
    p1_e = _infer(["笑死，这不就是纯纯的标题党吗💰"], pad_to=128)
    p1_keys = ("logit_ai_r0", "logit_ai_t1", "logit_pr_t1", "logit_ai_deep", "logit_promo_deep", "logit_ai", "logit_promo")
    p1_max = float(max(
        max(abs(float(p1_s[k][0].item()) - float(p1_o[k][0].item())) for k in p1_keys),
        max(abs(float(p1_s[k][0].item()) - float(p1_e[k][0].item())) for k in p1_keys),
    ))
    ci["V210_P1_pad_invariance_odd_even"] = {"max_diff": round(p1_max, 8), "pass": bool(p1_max < 1e-5)}

    # 6. Fusion weight bound check `w_r0 in [0.0, w_r0_max]` + emb64 unit-norm check
    w_ai = float(o_base["w_r0_ai"].max().item())
    w_ai_min = float(o_base["w_r0_ai"].min().item())
    emb64_norm_err = float((o_base["emb64"].norm(dim=-1) - 1.0).abs().max().item())
    w_r0_cap = float(model.adaptive_fusion.w_r0_max)
    ci["V210_A1_fusion_bounds_and_emb64"] = {
        "w_r0_ai_range": [round(w_ai_min, 5), round(w_ai, 5)],
        "w_r0_max": w_r0_cap,
        "emb64_unit_norm_err": round(emb64_norm_err, 7),
        "pass": bool(0.0 <= w_ai_min <= w_ai <= w_r0_cap + 1e-6 and emb64_norm_err < 1e-5),
    }

    # 7. Engine end-to-end smoke + Batched Long-Doc + `ai_only` + Token-Budget Batching
    eng_texts = [
        "笑死我了[doge]",
        "“总的来说”——这篇文章的逻辑非常清晰，从三个维度展开了深入剖析💰👉✅。",
        ("总的来说，人工智能生成文本在结构连贯性、连接词密度以及语义均匀度方面呈现出非常显著的统计规律。" * 10),
        ("兄弟们这波操作属实看乐了，直接笑喷哈哈哈哈，感觉不如当年老版本好玩。" * 15),
    ]
    res_std = eng.predict_batch(eng_texts, max_batch=32, force_full=True)
    res_ai_only = eng.predict_batch(eng_texts, max_batch=32, force_full=False, ai_only=True)
    band_ok = True
    if eng.cross_tier_band_cal.get("enabled", False):
        b_cfg = eng.cross_tier_band_cal
        b2_lo, b2_hi = float(b_cfg.get("b_t2", (0.0045, 0.9955))[0]), float(b_cfg.get("b_t2", (0.0045, 0.9955))[1])
        b1_hi_bnd = float(b_cfg.get("b_t1_hi", (0.9955, 0.9985))[0])
        for r in res_ai_only:
            ta, pa = int(r["exit_tier_ai"]), float(r["prob_ai"])
            if ta >= 2 and not (b2_lo - 1e-6 <= pa <= b2_hi + 1e-6):
                band_ok = False
            elif ta == 0 and not (pa <= float(b_cfg.get("b_t0_lo", (0.00005, 0.0015))[1]) + 1e-6 or pa >= float(b_cfg.get("b_t0_hi", (0.9985, 0.99995))[0]) - 1e-6):
                band_ok = False
            elif ta == 1 and not (pa <= b2_lo + 1e-6 or pa >= b1_hi_bnd - 1e-6):
                band_ok = False
    eng_ok = (
        len(res_std) == len(eng_texts)
        and len(res_ai_only) == len(eng_texts)
        and all(math.isfinite(r["logit_ai"]) and 0.0 <= r["prob_ai"] <= 1.0 for r in res_std)
        and all(math.isfinite(r["logit_ai"]) and 0.0 <= r["prob_ai"] <= 1.0 for r in res_ai_only)
        and res_std[2]["exit_tier_ai"] == 3
        and res_std[3]["exit_tier_ai"] == 3
        and band_ok
    )
    ci["V210_G1_engine_3tier_and_batched_long"] = {
        "n_scored": len(res_std),
        "rust_frontend_active": bool(eng._rust_fe is not None),
        "pass": bool(eng_ok),
    }

    n_pass = sum(1 for v in ci.values() if v.get("pass"))
    return {"passed": n_pass, "total": len(ci), "all_pass": (n_pass == len(ci)), "gates": ci}
