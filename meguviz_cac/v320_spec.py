"""MeguvizCAC v3.2.0 Single Source of Truth (L31 SSOT).

Centralizes all architectural presets, LARDO W8-Attention codec plans, 5-group
Block-Soup tensor partitions, 8-file bootable ZIP allowlists, Arch-2 `tok_side20`
zero-leak sidecar augmentation, Arch-5 R0 dual-channel 3-zone foveated windowing,
L30 frozen E1 contract suite, and L28-L37 guardrail thresholds.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Immutable Budget, Version & Allowlist Constants (L12, L31, L32, Q13)
# ---------------------------------------------------------------------------

V320_ARCH_NAME = "prism_electra_hybrid_v320_12l_256"
BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB = 0.335
MAX_BOOTABLE_ZIP_MIB = 9.50
MAX_LARDO_TARGET_MIB = 9.48
MAX_RANDOM_WEIGHT_BOOTABLE_MIB = 9.25  # L32 local random-weight redline!

BOOTABLE_FILE_ALLOWLIST_V320: Tuple[str, ...] = (
    "bundle_v12_prism_hybrid.mgvz",
    "v230_r0_fp32.skel.onnx",
    "v230_deep_fp32.skel.onnx",
    "bili_zero_unk_wp_v210.json",
    "charlm_v180.bin",
    "manifest.json",
    "v212_meta_v22_fusion.onnx",
    "meta_v22_fusion_head_v212.json",
)

V320_ARCH_PRESET: Dict[str, Any] = {
    "backbone_type": "electra_hybrid",
    "use_tok_side12": True,
    "tok_side_dim": 20,          # Arch-2: 12-d Rust LocalCharLM+QuoteScope + 8-d anti-closure/structure!
    "use_engram": True,
    "use_r0_seam": True,
    "use_r0_dual_fovea": True,   # Arch-5: dual-channel AI + Promo char span maps (F6_u32_xor === 0!)
    "use_cadence_cp": True,
    "use_block_jepa": True,      # Arch-3+: DC-centered + bilinear + bidirectional multi-step Block-JEPA!
    "use_depth_router": True,    # Arch-1: Input-conditioned Dynamic 12L Depth Router (<12K params, 0 FLOPs!)
    "use_rich_promo": True,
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
    "skip_layers": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),  # All 12 layers natively via TensorLeap!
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
        "word_emb_a", "pos_emb", "word_emb_p", "tok_side_", "engram_", "cadence_stream", "depth_router",
        "blocks.0.", "blocks.9.", "blocks.10.", "blocks.11.",
        "ai_head", "pr_head", "t1_",
    ),
    "default_mid_codec": "u4",
}

# ---------------------------------------------------------------------------
# 2. L28-L37 Guardrail Thresholds (SSOT)
# ---------------------------------------------------------------------------

L28_CANARY_CONFIG: Dict[str, Any] = {
    "check_steps": (800, 1600),
    "max_roc_drop": 0.008,
    "max_promo_pr_drop": 0.045,
    "min_e1_stability": 0.975,
}

L33_STREAM_AUDIT_LIMITS: Dict[str, Any] = {
    "min_unique_vids_per_pack": 200,
    "max_single_vid_share_pct": 1.5,
    "max_prefix12_share_pct": 1.0,
    "epoch_decay_start": 1.5,
    "max_effective_epochs": 4.0,
}

L34_PARETO_AXES: Tuple[str, ...] = (
    "core_r1", "core_r05", "long_sc", "smooth_sc", "pr_sc", "q4_fpr", "e1_sc", "q3_safe",
)

L36_BASIN_THRESHOLDS: Dict[str, float] = {
    "max_group_drift_ratio": 0.12,
    "redundancy_cosine_warn": 0.90,
    "min_midpoint_barrier": -0.005,
    "high_kurtosis_w8_threshold": 6.5,
}

L37_CALIBRATION_LIMITS: Dict[str, float] = {
    "max_z_thr_minus_q_ood": 0.75,
    "max_p_neg7": 0.045,
    "max_p_neg3": 0.018,
    "q3_fpr_cap": 0.008,
    "ood_fpr_cap": 0.0004,
}

# ---------------------------------------------------------------------------
# 3. WS-1: 5-Group Functionally Orthogonal Tensor Partition (SSOT)
# ---------------------------------------------------------------------------

BLOCK_SOUP_GROUPS_V320: Tuple[str, ...] = (
    "G1_Lex_E1",
    "G2_Discourse",
    "G3_AI_Head",
    "G4_Promo_Head",
    "G5_Rung0",
)


def classify_tensor_soup_group(param_name: str) -> str:
    """Deterministically map any deploy parameter/buffer name to 1 of 5 orthogonal groups.

    G4_Promo_Head is physically isolated from AI (`F6_u32_xor === 0`), so it can be
    globally optimized on `Promo PR - 0.15 * Q4_FPR` with exact 0.000000 AI interference!
    """
    n = str(param_name)
    if n.startswith("rung0."):
        return "G5_Rung0"
    if n.startswith(("pr_head.", "t1_pr_", "eba_pr.")):
        return "G4_Promo_Head"
    if n.startswith(("ai_head.", "cadence_stream.", "t1_ai_", "t1_norm.", "eba_ai.")):
        return "G3_AI_Head"
    if n.startswith("blocks."):
        parts = n.split(".")
        bidx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        return "G1_Lex_E1" if bidx <= 5 else "G2_Discourse"
    if n.startswith(("final_norm.", "depth_router.")):
        return "G2_Discourse"
    if n.startswith(("word_emb_", "pos_emb", "emb_ln", "emb_norm", "registers", "tok_side_", "engram_")):
        return "G1_Lex_E1"
    if n.startswith("train_aux_"):
        return "G2_Discourse"
    raise ValueError(f"Unclassified tensor name for 5-Group Block-Soup: {param_name}")


# ---------------------------------------------------------------------------
# 4. Q9 / L10 / L31: Single Source of Truth LARDO W8-Attention Plans
# ---------------------------------------------------------------------------

def build_lardo_plans_ssot(model: Any) -> List[Tuple[str, Dict[str, str]]]:
    """Build 1:1 synchronized LARDO candidate plans guaranteeing 100% Attention Q/K/V/O in W8."""
    from .v230_prism_hybrid import QEmbeddingV230, QLinearV230

    plans: List[Tuple[str, Dict[str, str]]] = []
    if getattr(model, "is_electra_hybrid", False):
        # Guaranteed safe baseline <= 9.25 MiB first, plus budget-fill W8 plans
        for cname, top_cut, ffn_c in (
            ("eh_attnW8_u4", 11, "u4"),
            ("eh_attnW8_nf4", 11, "nf4"),
            ("eh_attnW8_a4", 11, "any4"),
            ("eh_attnTop2W8_u4", 10, "u4"),
            ("eh_attnTop2W8_nf4", 10, "nf4"),
            ("eh_attnTop2W8_a4", 10, "any4"),
            ("eh_attnTop3W8_u4", 9, "u4"),
            ("eh_attnTop4W8_u4", 8, "u4"),
        ):
            ov: Dict[str, str] = {}
            for mn, mod in model.named_modules():
                if isinstance(mod, (QLinearV230, QEmbeddingV230)) and mn.startswith("blocks."):
                    bidx = int(mn.split(".")[1])
                    is_attn_sc = any(t in mn for t in (".q_proj", ".k_proj", ".v_proj", ".o_proj", ".sc_"))
                    ov[f"{mn}.weight"] = "w8" if (bidx == 0 or bidx >= top_cut or is_attn_sc) else ffn_c
            plans.append((cname, ov))
        for cname, emb_c, top_cut, ffn_c in (
            ("eh_embU4_attnW8_u4", "u4", 11, "u4"),
            ("eh_embU4_attnTop3W8_U4", "u4", 9, "u4"),
            ("eh_embNF4_attnTop3W8_U4", "nf4", 9, "u4"),
            ("eh_embU4_attnTop4W8_U4", "u4", 8, "u4"),
            ("eh_embNF4_attnTop4W8_U4", "nf4", 8, "u4"),
            ("eh_embNF4_attnTop5W8_U4", "nf4", 7, "u4"),
            ("eh_embNF4_attnTop6W8_U4", "nf4", 6, "u4"),
        ):
            ov_e: Dict[str, str] = {"word_emb_a.weight": emb_c}
            for mn, mod in model.named_modules():
                if isinstance(mod, (QLinearV230, QEmbeddingV230)) and mn.startswith("blocks."):
                    bidx = int(mn.split(".")[1])
                    is_attn_sc = any(t in mn for t in (".q_proj", ".k_proj", ".v_proj", ".o_proj", ".sc_"))
                    ov_e[f"{mn}.weight"] = "w8" if (bidx == 0 or bidx >= top_cut or is_attn_sc) else ffn_c
            plans.append((cname, ov_e))
    else:
        for cname in ("u4", "any4", "nf4"):
            ov = {
                f"{mn}.weight": cname
                for mn, mod in model.named_modules()
                if isinstance(mod, (QLinearV230, QEmbeddingV230)) and mod.quant_mode not in ("w8", "fp16")
            }
            plans.append((cname, ov))
    # Hard Q9 assertion: 100% of Attention Q/K/V/O projections are locked to W8 in every Electra plan!
    if getattr(model, "is_electra_hybrid", False):
        for pname, ov in plans:
            for k, codec in ov.items():
                if any(s in k for s in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")):
                    assert codec == "w8", f"[Q9 Violation] Plan {pname} downgraded attention tensor {k} -> {codec}!"
    return plans


# ---------------------------------------------------------------------------
# 5. Arch-2: Deterministic Zero-Leak `tok_side12 -> tok_side20` Augmentation
# ---------------------------------------------------------------------------

_ENUM_MARKER_RE = re.compile(
    r"(?:^|[\s\n，。；])(?:\d{1,2}[\.、\)]|[一二三四五六七八九十]+、|首先|其次|再次|最后|总结|综上|第一|第二|第三|此外|另外|核心|关键)"
)
_CONTACT_MODEL_RE = re.compile(
    r"(?:私信|主页|置顶|vx|v❤|徽信|小绿书|矢口乎|扣1|领券|团购|合集|BV1[0-9A-Za-z]{6,}|https?://|[A-Za-z]{1,4}[-_]?\d{2,5}[A-Za-z]?|\d+(?:\.\d+)?(?:元|块|W|GB|TB|Hz))"
    , re.I
)


def _compute_text_struct3_char_masks(text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3 deterministic character-level structural masks for Arch-2 (enum, newline, contact/model)."""
    n = max(1, len(text))
    m_enum = np.zeros((n,), dtype=np.float32)
    m_nl = np.zeros((n,), dtype=np.float32)
    m_cm = np.zeros((n,), dtype=np.float32)
    for m in _ENUM_MARKER_RE.finditer(text):
        m_enum[m.start() : min(n, m.end())] = 1.0
    for idx, ch in enumerate(text):
        if ch == "\n":
            m_nl[max(0, idx - 1) : min(n, idx + 2)] = 1.0
    for m in _CONTACT_MODEL_RE.finditer(text):
        m_cm[m.start() : min(n, m.end())] = 1.0
    return m_enum, m_nl, m_cm


def augment_tok_side12_to_20(
    tok_side12: np.ndarray,
    attn_mask: np.ndarray,
    clean_texts: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Deterministically expand `[B, L, 12]` -> `[B, L, 20]` with strict `P1 === 0.0` pad invariance.

    Added 8 anti-closure / anti-promo channels (shared identically by Train, CUDA Eval, and ONNX Engine):
      ch12: CharLM surprisal 1st-order velocity (ppl[t] - ppl[t-1])
      ch13: CharLM surprisal 2nd-order acceleration (ppl[t+1] - 2*ppl[t] + ppl[t-1])
      ch14: 5-token local surprisal std (detects RL closure / unnatural smoothness!)
      ch15: 5-token local surprisal peak-to-valley range
      ch16: DC-centered surprisal deviation (ppl[t] - valid_mean(ppl))
      ch17: Enumeration / discourse-marker structural mask (mapped proportionally onto valid tokens)
      ch18: Paragraph / newline boundary structural mask
      ch19: Model/version/price/promo-handle boundary mask
    """
    ts = np.asarray(tok_side12, dtype=np.float32)
    msk = (np.asarray(attn_mask, dtype=np.float32) > 0.5).astype(np.float32)
    B, L, C = ts.shape
    assert C >= 12, f"Expected >=12 channels, got {C}"
    if C >= 20:
        out = ts[:, :, :20].copy()
        out *= msk[:, :, None]
        return out

    out = np.zeros((B, L, 20), dtype=np.float32)
    out[:, :, :12] = ts[:, :, :12] * msk[:, :, None]

    # Primary CharLM token surprisal stream is ch0 (already masked)
    ppl = out[:, :, 0]
    valid_lens = msk.sum(axis=1).astype(np.int64)

    # Vectorized ch12..ch16 across the whole [B, L] batch (strictly valid-prefix edge-padded -> P1 === 0.0!)
    if L >= 1:
        # Edge-replicated valid prefix: for pos >= valid_len, replicate ppl[i, valid_len - 1]
        pos = np.arange(L, dtype=np.int64)[None, :]
        last_v = np.maximum(0, valid_lens - 1)[:, None]
        clamped_pos = np.minimum(pos, last_v)
        ppl_edge = np.take_along_axis(ppl, clamped_pos, axis=1)
        # Pad 2 on left with ppl[:, 0] and 2 on right with ppl_edge[:, -1]
        pad_l = np.repeat(ppl_edge[:, :1], 2, axis=1)
        pad_r = np.repeat(ppl_edge[:, -1:], 2, axis=1)
        ppl_pad = np.concatenate([pad_l, ppl_edge, pad_r], axis=1)  # [B, L + 4]

        # ch12: 1st-order difference (velocity), zero at t=0
        if L >= 2:
            vel = np.zeros((B, L), dtype=np.float32)
            vel[:, 1:] = ppl[:, 1:] - ppl[:, :-1]
            out[:, :, 12] = np.clip(vel, -8.0, 8.0) * msk

        # ch13: 2nd-order acceleration, strictly inside [1, valid_len - 1)
        if L >= 3:
            acc = np.zeros((B, L), dtype=np.float32)
            acc[:, 1:-1] = ppl[:, 2:] - 2.0 * ppl[:, 1:-1] + ppl[:, :-2]
            inner_m = ((pos >= 1) & (pos < (valid_lens[:, None] - 1))).astype(np.float32)
            out[:, :, 13] = np.clip(acc, -10.0, 10.0) * inner_m

        # ch14 & ch15: 5-token local std & range (exact valid-only boundary replication -> zero pad bleed!)
        ge2_m = (valid_lens >= 2).astype(np.float32)[:, None] * msk
        w0 = ppl_pad[:, 0:L]
        w1 = ppl_pad[:, 1 : L + 1]
        w2 = ppl_pad[:, 2 : L + 2]
        w3 = ppl_pad[:, 3 : L + 3]
        w4 = ppl_pad[:, 4 : L + 4]
        w_mu = (w0 + w1 + w2 + w3 + w4) * 0.2
        w_var = ((w0 - w_mu) ** 2 + (w1 - w_mu) ** 2 + (w2 - w_mu) ** 2 + (w3 - w_mu) ** 2 + (w4 - w_mu) ** 2) * 0.2
        out[:, :, 14] = np.clip(np.sqrt(np.maximum(0.0, w_var)), 0.0, 8.0) * ge2_m
        w_max = np.maximum(np.maximum(np.maximum(w0, w1), np.maximum(w2, w3)), w4)
        w_min = np.minimum(np.minimum(np.minimum(w0, w1), np.minimum(w2, w3)), w4)
        out[:, :, 15] = np.clip(w_max - w_min, 0.0, 10.0) * ge2_m

        # ch16: DC-centered surprisal deviation (float64 sum guarantees exact P1 === 0.0 under any pad length!)
        mu = (ppl.sum(axis=1, keepdims=True, dtype=np.float64) / np.maximum(1.0, valid_lens[:, None].astype(np.float64))).astype(np.float32)
        out[:, :, 16] = np.clip(ppl - mu, -8.0, 8.0) * msk

    # ch17-19: O(#spans) exact projection onto valid token bins (bit-exact with O(B*L) scan, >80x faster!)
    if clean_texts is not None:
        n_txt_lim = min(B, len(clean_texts))
        for i in range(n_txt_lim):
            valid_len = int(valid_lens[i])
            if valid_len <= 0:
                continue
            txt = clean_texts[i]
            if not txt:
                continue
            n_ch = len(txt)
            enum_spans = [(m.start(), min(n_ch, m.end())) for m in _ENUM_MARKER_RE.finditer(txt)]
            nl_spans: List[Tuple[int, int]] = []
            if "\n" in txt:
                pos_nl = txt.find("\n")
                while pos_nl != -1:
                    nl_spans.append((max(0, pos_nl - 1), min(n_ch, pos_nl + 2)))
                    pos_nl = txt.find("\n", pos_nl + 1)
            cm_spans = [(m.start(), min(n_ch, m.end())) for m in _CONTACT_MODEL_RE.finditer(txt)]
            if not (enum_spans or nl_spans or cm_spans):
                continue
            if valid_len == 1 or n_ch <= 1:
                if enum_spans:
                    out[i, 0, 17] = 1.0
                if nl_spans:
                    out[i, 0, 18] = 1.0
                if cm_spans:
                    out[i, 0, 19] = 1.0
            else:
                edges = np.linspace(0, n_ch, valid_len + 1, dtype=np.int64)
                a_arr = edges[:-1]
                b_arr = np.maximum(a_arr + 1, edges[1:])
                for ch_idx, spans in ((17, enum_spans), (18, nl_spans), (19, cm_spans)):
                    for s, e in spans:
                        if e <= s:
                            continue
                        t_lo = int(np.searchsorted(b_arr, s, side="right"))
                        t_hi = int(np.searchsorted(a_arr, e, side="left"))
                        if t_hi > t_lo:
                            out[i, t_lo:t_hi, ch_idx] = 1.0
    return out


# ---------------------------------------------------------------------------
# 6. Arch-5: R0 Dual-Channel Guided 3-Zone Foveated Windowing (0 B, 1x FLOPs)
# ---------------------------------------------------------------------------

def select_foveated_3zone_indices(
    seq_len: int,
    max_len: int = 512,
    head_len: int = 224,
    mid_len: int = 160,
    tail_len: int = 128,
    r0_ai_peak_rel: Optional[float] = None,
    r0_pr_peak_rel: Optional[float] = None,
    ai_susp_weight: float = 1.0,
    pr_susp_weight: float = 0.0,
) -> List[int]:
    """Deterministically select exact token indices for `[Head 224 | R0-Foveated Mid 160 | Tail 128]`.

    - When `seq_len <= max_len`: returns exact `[0, 1, ..., seq_len - 1]` (zero change!).
    - When `seq_len > max_len`: guarantees strictly sorted, duplicate-free, exact `max_len`
      indices (contiguous prefix `attn_mask` -> 100% TensorLeap varlen compatible, 0 B overhead!).
    - If both AI and Promo mid peaks lie in distinct non-overlapping mid zones (`|p_ai - p_pr| > 0.18`)
      and both signals are active, zooms on **dual `2x80` mid patches**; otherwise zooms on **1x160**
      centered at the dominant R0 peak inside `[head_len, seq_len - tail_len]`.
    """
    assert head_len + mid_len + tail_len == max_len, "3-zone sum must equal max_len"
    if seq_len <= max_len:
        return list(range(seq_len))

    mid_lo = head_len
    mid_hi = seq_len - tail_len  # exclusive upper bound for mid zone
    mid_avail = mid_hi - mid_lo
    if mid_avail <= mid_len:
        return list(range(max_len))

    def _clamp_rel(v: Optional[float]) -> Optional[float]:
        if v is None or not math.isfinite(float(v)):
            return None
        return float(min(1.0, max(0.0, float(v))))

    p_ai = _clamp_rel(r0_ai_peak_rel)
    p_pr = _clamp_rel(r0_pr_peak_rel)

    def _window_around(rel: float, width: int, lo: int, hi: int) -> Tuple[int, int]:
        center = int(round(rel * seq_len))
        s = max(lo, min(hi - width, center - width // 2))
        return s, s + width

    use_dual = (
        p_ai is not None
        and p_pr is not None
        and pr_susp_weight > 0.25
        and abs(p_ai - p_pr) >= 0.18
        and mid_avail >= mid_len + 16
    )

    if use_dual:
        half_w = mid_len // 2
        r1, r2 = (p_ai, p_pr) if p_ai <= p_pr else (p_pr, p_ai)
        s1, e1 = _window_around(r1, half_w, mid_lo, mid_hi - half_w)
        s2, e2 = _window_around(r2, half_w, max(e1, mid_lo), mid_hi)
        if e2 - s2 < half_w:
            s2 = max(e1, mid_hi - half_w)
            e2 = s2 + half_w
        mid_idx = list(range(s1, e1)) + list(range(s2, e2))
    else:
        if p_ai is not None and p_pr is not None:
            tot_w = max(1e-6, ai_susp_weight + pr_susp_weight)
            rel = (ai_susp_weight * p_ai + pr_susp_weight * p_pr) / tot_w
        elif p_ai is not None:
            rel = p_ai
        elif p_pr is not None:
            rel = p_pr
        else:
            rel = 0.5
        s, e = _window_around(rel, mid_len, mid_lo, mid_hi)
        mid_idx = list(range(s, e))

    idx = list(range(0, head_len)) + mid_idx + list(range(mid_hi, seq_len))
    assert len(idx) == max_len, f"Expected {max_len} indices, got {len(idx)}"
    return idx


def assemble_foveated_3zone_text(
    clean_text: str,
    max_chars: int = 512,
    head_c: int = 224,
    mid_c: int = 160,
    tail_c: int = 128,
    r0_ai_peak_rel: Optional[float] = None,
    r0_pr_peak_rel: Optional[float] = None,
    pr_susp_weight: float = 0.0,
) -> str:
    """Character-level mirror of 3-zone foveated windowing for ultra-long comments (UTF-8 char exact!)."""
    n = len(clean_text)
    if n <= max_chars:
        return clean_text
    idxs = select_foveated_3zone_indices(
        n, max_len=max_chars, head_len=head_c, mid_len=mid_c, tail_len=tail_c,
        r0_ai_peak_rel=r0_ai_peak_rel, r0_pr_peak_rel=r0_pr_peak_rel,
        pr_susp_weight=pr_susp_weight,
    )
    # Collapse contiguous runs into string slices for speed
    out_parts: List[str] = []
    run_s = idxs[0]
    prev = idxs[0]
    for cur in idxs[1:]:
        if cur != prev + 1:
            out_parts.append(clean_text[run_s : prev + 1])
            run_s = cur
        prev = cur
    out_parts.append(clean_text[run_s : prev + 1])
    return "".join(out_parts)


# ---------------------------------------------------------------------------
# 7. L30: Frozen E1 Contract Test Suite (8 Perturbation Categories)
# ---------------------------------------------------------------------------

E1_CONTRACT_CASES: List[Dict[str, Any]] = [
    {
        "name": "reply_wrapper_cn_colon",
        "base": "这个显卡散热设计确实比上一代安静多了",
        "pert": "回复 @数码测评老哥 ：这个显卡散热设计确实比上一代安静多了",
        "expect_equal": True,
    },
    {
        "name": "reply_wrapper_en_colon_space_nick",
        "base": "这个显卡散热设计确实比上一代安静多了",
        "pert": "回复 @Tech Bro 2026 : 这个显卡散热设计确实比上一代安静多了",
        "expect_equal": True,
    },
    {
        "name": "leading_mention_cn_colon",
        "base": "我觉得这段剪辑节奏卡点很舒服",
        "pert": "@剪辑师小王：我觉得这段剪辑节奏卡点很舒服",
        "expect_equal": True,
    },
    {
        "name": "leading_mention_space",
        "base": "我觉得这段剪辑节奏卡点很舒服",
        "pert": "@user_123 我觉得这段剪辑节奏卡点很舒服",
        "expect_equal": True,
    },
    {
        "name": "inline_mention_preserved",
        "base": "刚刚问了 @MilkyAi 它给了三点总结",
        "pert": "刚刚问了 @MilkyAi 它给了三点总结",
        "expect_equal": True,
        "must_contain": "<MENTION>",
    },
    {
        "name": "zwc_and_fullwidth_nfkc",
        "base": "ＡＩ写出来的文案确实有一点模板味",
        "pert": "AI\u200b写出来的\u200c文案确实有\ufeff一点模板味",
        "expect_equal": True,
    },
    {
        "name": "trad_to_simp_cjk",
        "base": "这个视频讲解得很清楚，逻辑非常连贯",
        "pert": "這個視頻講解得很清楚，邏輯非常連貫",
        "expect_equal": True,
    },
    {
        "name": "short_leading_mention_guarded",
        "base": "@老哥 好",
        "pert": "@老哥 好",
        "expect_equal": True,
        "must_not_be_empty": True,
    },
]
