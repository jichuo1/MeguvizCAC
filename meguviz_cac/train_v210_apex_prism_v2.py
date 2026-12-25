# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.1.0-ApexPrism-V2 Unified 4-Stage Trainer, Full-Layer NF4 QAT & 3-Tier CP95 Calibrator.

Implements the empirical v2.1.0 training & calibration breakthroughs:
  1. Zero-[UNK] WordPiece Tokenizer (`64` explicit Bilibili symbols/emojis + `256` UTF-8 byte fallback)
     warm-started cleanly from `v2.0.x-Pro-RTD12` with QKV fusion & importance-pruned `FFN 1024 -> 768`.
  2. Smooth Top-2% Partial-AUC (`_smooth_topk_pauc_loss`) + One-Way Confidence-Gated KL
     (prevents older BGE-M3 / v2.0.3 teachers from dragging down confident T0 gold positives or FP-armor humans).
  3. Difficulty-Aware Replay (30% mined high-margin batch ratio seeded from `v2.0.3-Pro` pre-scores and
     refreshed online) + `64-d` Cosine/RKD Ultra Manifold Alignment (`emb64`, 0 deploy bytes).
  4. Joint Multi-Exit Distillation (`L_final + 0.35 * L_L4 + 0.15 * KL(L4 || stopgrad(Final))`) across
     short comments, counterfactual `H-A-H vs H-Quote` minimal pairs, and batched long documents.
  5. Full-Layer Unfrozen `NF4` / `W8` QAT (unfreezing `word_emb_a` + all Transformer blocks with
     discriminative LR `3e-6..1.6e-5` + `L2-SP` anchor + `cal_fit` WiSE-FT + bit-exact `MGVZ11` roundtrip).
  6. Context-Adaptive Fusion fit on `cal_fit`, 3-Tier CP95 IUT Certification on untouched `cal_cert`
     (`rung0_ai_ltt_policy` bi-directional, `rung0_pr_ltt_policy.enabled`, `tier1_exit_policy.enabled`),
     Zero-PII `Meta11` residual side-head export, `MGVZ11` + 5-stage Opset-17 ONNX export, & `9/9` CI gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ingest_v200_newdata import (
    _AI_KEYS,
    _PR_KEYS,
    _TEXT_KEYS,
    _VID_KEYS,
    _expand_paths,
    _extract_first,
    _extract_first_with_key,
    _is_eval_or_canary_row,
    _is_midband_or_non_verifiable,
    _iter_records,
    _norm_key,
    _parse_binary_label,
    _regime_tag,
)
from .posttrain_v204_deep import (
    _f05_at_nat,
    _load_cf_pairs,
    _sel_metric_v204,
    fit_cp95_promo_r0_policy_v204,
    fit_iut_stratified_r0_policy_v204,
)
from .train_v140_paradise_apex import _make_adamw
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import (
    _collate_v180_cpu,
    _compute_6stratum_m7_y0_loss,
    _h2d_batch_v180,
)
from .train_v202_meta11_head import (
    DELTA_CLAMP_MAX,
    DELTA_CLAMP_MIN,
    GATE_K,
    META11_FEATURE_NAMES,
    Meta11FusionModuleV202,
    _count_forbidden_ops,
    _eval_probs_or_logits,
    _fit_nonneg_meta_logodds,
    _load_jsonl_any,
    extract_meta11_vector,
)
from .train_v210_meta_v2_head import _smoke_stratified_videos, fit_and_export_meta_v2_head
from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut
from .v11_features import CHUNK_META_DIM_V11, plan_long_chunks_v11
from .v122_apexnano import fit_output_shifted_promo_lut_v122, fit_smooth_ai_lut_v122
from .v130_xtreme_apex import AI_END_V130, PR_EMB_DIM_V130
from .v140_paradise_apex import HEAD_LEN_V140, MAX_LEN_V140, R0_STRUCT_DIM_V140
from .v140_superteacher import fit_scalar_temperature_v140, text_sha16_v140
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .v170_mesosphere_loop import _clopper_pearson_upper
from .v180_mesosphere_prime import MeguvizV180MesospherePrimeModel
from .v210_apex_prism_v2 import (
    MeguvizV210ApexPrismModel,
    MeguvizV210CascadeEngine,
    ZeroUnkWordPieceTokenizerV210,
    _quant_spec_map_v210,
    apply_mgvz11_quant_roundtrip_inplace_v210,
    build_zero_unk_tokenizer_from_v20x,
    export_v210_bootable_and_onnx,
    pack_bundle_v11_v210,
    quantize_dequantize_v210,
    resolve_arch_v210,
    run_v210_ci_gates,
    set_v210_qat_mode,
    warmstart_v210_from_v20x,
)


_FP_ARMOR_SLICES_V210: frozenset[str] = frozenset({
    "sliceG_cjk_space_hu",
    "sliceH_prompt_inj_roast_hu",
    "sliceF_anti_fp_armor_hu",
    "sliceA_tech_hu",
    "sliceD_armor_hu",
    "sliceD_armor_hu_ext",
    "sliceC_quoted_hu",
    "v186_packL_purified_hu",
    "v186_packL_reaudit_override",
    "v210_quoted_ai_hu",
    "v210_hu_long300",
    "v210_hu_sym_unicode_emoji",
    "v210_hu_sym_curly",
    "v210_hu_sym_ellipsis",
    "v210_hu_sym_bullet",
    "v210_hu_sym_dash",
    "v210_hu_sym_backtick",
    "v210_hu_sym_geom",
    "v210_hu_sym_comm_emoji",
    "v210_hu_cjk_space",
    "v210_hu_prompt_roast",
    "v210_hu_tech_struct",
    "v210_hu_armor_diverse",
    "v211_hu_ai_meta_armor",
    "v211_hu_tech_scorecard_armor",
    "v211_hu_short_neat_armor",
    "v186_packM_purified_hu",
    "v212_active_t0_hard_hu_armor",
    "v212_packM_lenmatched_hu",
    "v212_active_prellm_hard_hu_armor",
    "v212_packM_prellm_lenmatched_hu",
    "v212_prellm_short_hard_r2",
    "v187_packN_prellm_short_hu",
    "v187_packN_prellm_medlong_hu",
    "v187_packN_s1_stealth_15_45_hu",
    "v187_packN_s1_stealth_46_150_hu",
    "v187_packN_s2b_modern_hu_15_55",
    "v187_packN_s2b_modern_hu_60_300",
    "v187_packN_s3_fullpage_hu",
    "v187_packN_s4_quoted_hu",
    "v187_packN_s4_boundary_hu",
    "v188_packO_purged_fp_hu_short",
    "v188_packO_purged_fp_hu_long",
    "v188_packO_promoted_hu_short",
    "v188_packO_promoted_hu_long",
    "v188_packO_purified_hu_short",
    "v188_packO_purified_hu_long",
    "v188_packO_hard_hu_short",
    "v188_packO_hard_hu_long",
    "v188_db_flipped_ai_to_hu",
    "v190_packQ_p1_detox_hu_short",
    "v190_packQ_p1_detox_hu_long",
    "v190_packQ_p2_hu",
    "v190_packP_hu",
    "v215_q3_hu_promo",
    "v215_q4_brand_hu",
    "v215_long_hu_300",
    "v215_quoted_ai_hu",
})

_HIGH_PRIO_FP_SLICES_V210: frozenset[str] = frozenset({
    "sliceG_cjk_space_hu",
    "sliceH_prompt_inj_roast_hu",
    "sliceF_anti_fp_armor_hu",
    "sliceA_tech_hu",
    "v210_quoted_ai_hu",
    "v210_hu_long300",
    "v210_hu_cjk_space",
    "v210_hu_prompt_roast",
    "v210_hu_tech_struct",
    "v210_hu_sym_unicode_emoji",
    "v210_hu_sym_curly",
    "v210_hu_sym_dash",
    "v211_hu_ai_meta_armor",
    "v211_hu_tech_scorecard_armor",
    "v211_hu_short_neat_armor",
    "v186_packM_purified_hu",
    "v212_active_t0_hard_hu_armor",
    "v212_active_prellm_hard_hu_armor",
    "v212_prellm_short_hard_r2",
    "v187_packN_prellm_short_hu",
    "v187_packN_s4_quoted_hu",
    "v188_packO_purged_fp_hu_short",
    "v188_packO_purged_fp_hu_long",
    "v188_db_flipped_ai_to_hu",
    "v190_packQ_p1_detox_hu_short",
    "v190_packQ_p1_detox_hu_long",
    "v215_q3_hu_promo",
    "v215_quoted_ai_hu",
    "v215_long_hu_300",
})

_AI_BOOST_SLICES_V210: frozenset[str] = frozenset({
    "sliceI_ai_template_camo",
    "sliceB_short_ai",
    "sliceB_short_ai_ext",
    "sliceA_bot_ai",
    "v186_packL_wild_ai",
    "v186_packM_wild_ai_short",
    "v186_packM_wild_ai_medlong",
    "v210_tail_ai_real_niche",
    "v210_tail_ai_sym",
    "v210_tail_ai_strat",
    "v210_long_ai_real",
    "v210_stitched_long_ai",
    "v210_sandwich_hah_ai",
    "v211_short_real_ai_lt15",
    "v211_short_real_ai_15_45",
    "v211_short_synth_ai_lt15",
    "v211_short_synth_ai_15_45",
    "v187_packN_s1_stealth_15_45_ai",
    "v187_packN_s1_stealth_46_150_ai",
    "v187_packN_s2b_modern_ai",
    "v187_packN_s3_fullpage_ai",
    "v187_packN_s4_promo_hyb_ai",
    "v188_packO_rescued_ai_short",
    "v188_packO_rescued_ai_medlong",
    "v188_packO_confirmed_ai_short",
    "v188_packO_confirmed_ai_medlong",
    "v188_db_flipped_hu_to_ai",
    "v190_packQ_p1_rescued_ai",
    "v190_packQ_p2_stealth_ai_15_45",
    "v190_packQ_p2_stealth_ai_46_120",
    "v190_packQ_p2_stealth_ai_long",
    "v190_packP_ai",
    "v215_q2_script_bot_ai",
    "v215_q2_promo_ai",
    "v215_long_ai_300",
    "v215_human_assisted_ai",
    "v215_hybrid_mixed_ai",
})

_REAL_WILD_AI_SLICES_V211: frozenset[str] = frozenset({
    "v186_packL_wild_ai",
    "v186_packM_wild_ai_short",
    "v186_packM_wild_ai_medlong",
    "sliceI_ai_template_camo",
    "sliceB_short_ai",
    "sliceB_short_ai_ext",
    "sliceA_bot_ai",
    "v210_tail_ai_real_niche",
    "v211_short_real_ai_lt15",
    "v211_short_real_ai_15_45",
    "v187_packN_s1_stealth_15_45_ai",
    "v187_packN_s1_stealth_46_150_ai",
    "v187_packN_s2b_modern_ai",
    "v187_packN_s3_fullpage_ai",
    "v187_packN_s4_promo_hyb_ai",
    "v188_packO_rescued_ai_short",
    "v188_packO_rescued_ai_medlong",
    "v188_packO_confirmed_ai_short",
    "v188_packO_confirmed_ai_medlong",
    "v188_db_flipped_hu_to_ai",
    "v190_packQ_p1_rescued_ai",
    "v190_packQ_p2_stealth_ai_15_45",
    "v190_packQ_p2_stealth_ai_46_120",
    "v190_packQ_p2_stealth_ai_long",
    "v190_packP_ai",
    "v215_q2_script_bot_ai",
    "v215_q2_promo_ai",
    "v215_long_ai_300",
    "v215_human_assisted_ai",
    "v215_hybrid_mixed_ai",
})

_LONG_HYBRID_SLICES_V215: frozenset[str] = frozenset({
    "v210_long_ai_real",
    "v210_stitched_long_ai",
    "v210_sandwich_hah_ai",
    "v210_hu_long300",
    "v210_quoted_ai_hu",
    "v187_packN_s4_quoted_hu",
    "v187_packN_s4_promo_hyb_ai",
    "v215_long_ai_300",
    "v215_long_hu_300",
    "v215_human_assisted_ai",
    "v215_hybrid_mixed_ai",
    "v215_quoted_ai_hu",
})

# General-purpose high-frequency Simplified -> Traditional Chinese map for surface-shortcut invariance
_V215_S2T_SRC = (
    "这那个为们说话时来会里国发对学动经过种现实点问题头业机无从关进当体产高开面理长与电样给气觉让变记认爱条网视评论区观频真像画"
    "书马车门风飞龙鸟鱼见听读写买买卖钱银铁铜钢军战师医护药欢喜乐忧伤痛错误难易轻重远近快慢新旧热冷温湿度数计算统导标"
    "准级层构环场际历验证规节选结断续转达运传联应总决设建创制运载录"
)
_V215_S2T_DST = (
    "這那個為們說話時來會裡國發對學動經過種現實點問題頭業機無從關進當體產高開面理長與電樣給氣覺讓變記認愛條網視評論區觀頻真像畫"
    "書馬車門風飛龍鳥魚見聽讀寫買買賣錢銀鐵銅鋼軍戰師醫護藥歡喜樂憂傷痛錯誤難易輕重遠近快慢新舊熱冷溫濕度數計算統導標"
    "準級層構環場際歷驗證規節選結斷續轉達運傳聯應總決設建創製運載錄"
)
_V215_S2T_MAP = str.maketrans(dict(zip(_V215_S2T_SRC, _V215_S2T_DST)))
_V215_BRACKET_EMOJIS: tuple[str, ...] = ("[doge]", "[笑哭]", "[捂脸]", "[滑稽]", "[思考]", "[吃瓜]", "[支持]")


def _apply_anti_shortcut_aug_v215(text: str, rng_obj: random.Random, force_change: bool = False) -> str:
    """Label-preserving surface perturbation stripping terminal-period, emoji, S2T & wrapper shortcuts."""
    s = str(text)
    if len(s) < 6:
        return s

    def _one_op(cur: str, op_idx: int) -> str:
        if op_idx == 0:
            # Terminal period toggle (strip trailing/internal 。 OR occasionally add 。 to break reverse shortcut)
            if cur.endswith("。"):
                return cur[:-1].rstrip() or cur
            if "。" in cur and rng_obj.random() < 0.65:
                return cur.replace("。", " ", 1).strip()
            if cur and ("\u4e00" <= cur[-1] <= "\u9fff" or cur[-1].isdigit()):
                return cur + "。"
            return cur
        if op_idx == 1:
            # Bracket-emoji invariance: strip existing trailing bracket emoji or append one
            for em in _V215_BRACKET_EMOJIS:
                if cur.endswith(em) and len(cur) > len(em) + 4:
                    return cur[: -len(em)].rstrip()
            em = rng_obj.choice(_V215_BRACKET_EMOJIS)
            if em not in cur:
                return f"{cur}{em}"
            return cur
        if op_idx == 2:
            # Simplified -> Traditional common chars
            out = cur.translate(_V215_S2T_MAP)
            return out
        if op_idx == 3:
            # Comma <-> Space
            if "，" in cur or "," in cur:
                return " ".join(cur.replace("，", " ").replace(",", " ").split())
            return cur
        if op_idx == 4:
            # Zero-PII reply/mention header invariance
            if not cur.startswith("<REPLY_HDR>") and not cur.startswith("<MENTION>"):
                return f"<REPLY_HDR> <MENTION> {cur}"
            return cur
        # Full/half-width punctuation swap
        sw = cur.replace("：", ":").replace("？", "?").replace("！", "!")
        if sw == cur:
            sw = cur.replace(":", "：").replace("?", "？").replace("!", "！")
        return sw

    weights = (0.38, 0.16, 0.14, 0.18, 0.10, 0.04)
    ops = [0, 1, 2, 3, 4, 5]
    chosen = rng_obj.choices(ops, weights=weights, k=1)[0]
    out = _one_op(s, chosen)
    if force_change and out == s:
        rng_obj.shuffle(ops)
        for oi in ops:
            cand = _one_op(s, oi)
            if cand != s and len(cand) >= 4:
                out = cand
                break
    elif (not force_change) and rng_obj.random() < 0.18:
        op2 = rng_obj.choices(ops, weights=weights, k=1)[0]
        if op2 != chosen:
            cand2 = _one_op(out, op2)
            if len(cand2) >= 4:
                out = cand2
    return out if len(out) >= 2 else s


# ---------------------------------------------------------------------------
# 1. Core Recall-Max Losses & Collation Helpers
# ---------------------------------------------------------------------------

def _smooth_topk_pauc_loss(
    z: torch.Tensor,
    y_ai: torch.Tensor,
    valid_mask: torch.Tensor,
    top_frac: float = 0.02,
    margin: float = 2.2,
    pos_hard_frac: float = 1.0,
) -> torch.Tensor:
    """One-sided smooth Partial-AUC focusing on the top hardest negative tail (`FPR <= top_frac`)."""
    pos_m = valid_mask & (y_ai >= 0.70)
    neg_m = valid_mask & (y_ai <= 0.20)
    if int(pos_m.sum().item()) < 2 or int(neg_m.sum().item()) < 2:
        return z.sum() * 0.0
    zp = z[pos_m]
    if 0.0 < float(pos_hard_frac) < 0.999 and int(zp.numel()) >= 4:
        k_pos = max(2, min(int(zp.numel()), int(math.ceil(float(pos_hard_frac) * float(zp.numel())))))
        zp = torch.topk(zp, k=k_pos, largest=False).values
    zn = z[neg_m]
    k_top = max(2, min(int(zn.numel()), int(math.ceil(float(top_frac) * float(zn.numel())))))
    zn_top = torch.topk(zn, k=k_top, largest=True).values
    return F.softplus(float(margin) + zn_top.unsqueeze(1) - zp.unsqueeze(0)).mean()


def _quad_neg_barrier_loss(
    z: torch.Tensor,
    y_ai: torch.Tensor,
    valid_mask: torch.Tensor,
    top_k: int = 6,
    margin: float = 0.6,
) -> torch.Tensor:
    """Quadratic barrier on high-scoring negatives (`ReLU(z_neg + margin)^2`) to crush extreme FP spikes (`R@P99`)."""
    neg_m = valid_mask & (y_ai <= 0.20)
    n_neg = int(neg_m.sum().item())
    if n_neg < 2:
        return z.sum() * 0.0
    zn = z[neg_m].clamp(max=12.0)
    k_eff = max(1, min(int(top_k), n_neg))
    zn_top = torch.topk(zn, k=k_eff, largest=True).values
    l_top = F.relu(zn_top + float(margin)).pow(2).mean()
    l_all = F.relu(zn + float(margin) * 0.5).pow(2).mean()
    return 0.65 * l_top + 0.35 * l_all


def _r0_human_disagreement_barrier(
    z_deep: torch.Tensor,
    z_r0: torch.Tensor,
    y_ai: torch.Tensor,
    valid_mask: torch.Tensor,
    r0_safe_thresh: float = -1.0,
    margin: float = 0.4,
) -> torch.Tensor:
    """Penalizes Deep spiking positive on true Humans that R0 already flags as safely Human."""
    m = valid_mask & (y_ai <= 0.20) & (z_r0.detach() < float(r0_safe_thresh))
    if int(m.sum().item()) < 1:
        return z_deep.sum() * 0.0
    return F.relu(z_deep[m].clamp(max=12.0) + float(margin)).pow(2).mean()


def _topk_human_ceiling_loss(
    z: torch.Tensor,
    y_ai: torch.Tensor,
    valid_mask: torch.Tensor,
    k: int = 4,
    floor_margin: float = 1.2,
) -> torch.Tensor:
    """Explicitly suppresses highest-scoring negative tail outliers (`R@P99` ceiling guard)."""
    neg_m = valid_mask & (y_ai <= 0.20)
    n_neg = int(neg_m.sum().item())
    if n_neg < 2:
        return z.sum() * 0.0
    zn = z[neg_m]
    k_eff = max(1, min(int(k), n_neg))
    zn_top = torch.topk(zn, k=k_eff, largest=True).values
    return F.softplus(float(floor_margin) + zn_top).mean()


def _oneway_gated_kl(
    z_student: torch.Tensor,
    t_logit: torch.Tensor,
    y_ai: torch.Tensor,
    has_t: torch.Tensor,
    is_t0_gold: torch.Tensor,
    hard_neg: torch.Tensor,
    temp: float = 1.5,
    scale_t2: bool = False,
) -> torch.Tensor:
    """Confidence-Gated One-Way KL: mutes reverse teacher drag on confident T0 gold positives or hard humans."""
    t_eff = t_logit.clamp(-14.0, 14.0)
    p_s = torch.sigmoid(z_student.detach().clamp(-14.0, 14.0))
    p_t = torch.sigmoid(t_eff)
    mute_pos = is_t0_gold & (y_ai >= 0.70) & (p_s > p_t)
    mute_neg = (hard_neg > 0.5) & (y_ai <= 0.20) & (p_s < p_t)
    gate = has_t * (~(mute_pos | mute_neg)).float()
    kl_vec = F.binary_cross_entropy_with_logits(
        z_student / float(temp),
        torch.sigmoid(t_eff / float(temp)),
        reduction="none",
    ) * gate
    if scale_t2:
        kl_vec = kl_vec * (float(temp) * float(temp))
    return kl_vec.sum() / gate.sum().clamp_min(1.0)


def _emb64_align_loss_v210(
    emb64_pred: torch.Tensor | None,
    emb64_table: torch.Tensor | None,
    emb64_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Direct 64-d Ultra Manifold Alignment (0.60 Cosine + 0.40 Pairwise RKD) on `head_emb64`."""
    if emb64_pred is None or emb64_table is None or emb64_idx is None:
        return torch.zeros((), device=emb64_table.device if emb64_table is not None else "cpu")
    m = (emb64_idx >= 0) & (emb64_idx < emb64_table.shape[0])
    if int(m.sum().item()) < 4:
        return emb64_pred.sum() * 0.0
    t_raw = emb64_table.index_select(0, emb64_idx[m]).float()
    ok = t_raw.norm(dim=-1) > 0.5
    if int(ok.sum().item()) < 4:
        return emb64_pred.sum() * 0.0
    et = F.normalize(t_raw[ok], p=2, dim=-1, eps=1e-6)
    es = F.normalize(emb64_pred[m][ok].float(), p=2, dim=-1, eps=1e-6)
    l_cos = (1.0 - (es * et).sum(dim=-1)).mean()
    ds = (1.0 - (es @ es.T)).clamp_min(0.0)
    dt = (1.0 - (et @ et.T)).clamp_min(0.0)
    eye = torch.eye(ds.size(0), device=ds.device, dtype=torch.bool)
    l_rkd = F.smooth_l1_loss(ds.masked_select(~eye), dt.masked_select(~eye))
    return 0.60 * l_cos + 0.40 * l_rkd


def _compute_l2_sp_loss_v210(
    model: nn.Module,
    anchor_sd: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Shape-safe L2-SP anchor regularization over trainable floating-point parameters."""
    tot: torch.Tensor | None = None
    n_el = 0
    for name, p in model.named_parameters():
        if not p.requires_grad or not p.is_floating_point():
            continue
        ref = anchor_sd.get(name)
        if ref is None or tuple(ref.shape) != tuple(p.shape):
            continue
        diff = p.float() - ref.float()
        term = diff.pow(2).sum()
        tot = term if tot is None else (tot + term)
        n_el += int(p.numel())
    if tot is None or n_el == 0:
        return torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
    return tot / float(n_el)


def _collate_v210_cpu(
    rows: list[dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    rng: random.Random | None = None,
    punct_jitter_prob: float = 0.0,
    anti_shortcut_prob: float = 0.0,
    need_bpe: bool = True,
    use_oof_charlm: bool = False,
    need_quote_scope: bool = True,
    include_meta: bool = True,
) -> dict[str, torch.Tensor]:
    eff_rows = rows
    if rng is not None and float(anti_shortcut_prob) > 0.0:
        eff_rows = []
        p_as = float(anti_shortcut_prob)
        for r in rows:
            if rng.random() < p_as:
                rc = dict(r)
                rc["text"] = _apply_anti_shortcut_aug_v215(str(r.get("text", "")), rng, force_change=False)
                eff_rows.append(rc)
            else:
                eff_rows.append(r)
    bk = _collate_v180_cpu(
        eff_rows,
        fcache,
        rng=rng,
        punct_jitter_prob=punct_jitter_prob,
        need_bpe=need_bpe,
        use_oof_charlm=use_oof_charlm,
        need_quote_scope=need_quote_scope,
        include_meta=include_meta,
    )
    bs = len(eff_rows)
    char_lens = np.array([float(len(str(r.get("text", "")))) for r in eff_rows], dtype=np.float32)
    len_norm = np.minimum(1.0, char_lens / float(fcache.max_len)).astype(np.float32)
    bk["char_len"] = torch.from_numpy(char_lens)
    bk["len_norm"] = torch.from_numpy(len_norm)
    if need_bpe and "ids" in bk and "msk" in bk:
        tok_stats = tokenizer.token_stats_from_ids(bk["ids"].numpy(), bk["msk"].numpy())
        bk["bytefb_ratio"] = torch.from_numpy(tok_stats[:, 0].astype(np.float32))
        bk["vocab_cov_ratio"] = torch.from_numpy(tok_stats[:, 1].astype(np.float32))
    else:
        bk["bytefb_ratio"] = torch.zeros((bs,), dtype=torch.float32)
        bk["vocab_cov_ratio"] = torch.ones((bs,), dtype=torch.float32)

    if include_meta:
        is_t0 = np.array(
            [1 if ("T0" in str(r.get("tier", "")) or str(r.get("epistemic_tier", "")).startswith("T0")) else 0 for r in eff_rows],
            dtype=np.uint8,
        )
        bk["is_t0_gold"] = torch.from_numpy(is_t0).bool()
        bk["is_soft_t2"] = torch.tensor([bool(r.get("is_soft_t2", False)) for r in eff_rows], dtype=torch.bool)
        bk["is_hi_fp"] = torch.tensor([1.0 if bool(r.get("is_high_fp_armor", False)) else 0.0 for r in eff_rows], dtype=torch.float32)
        bk["is_real_wild_ai"] = torch.tensor(
            [1.0 if ((not bool(r.get("is_soft_t2", False))) and float(r.get("y_ai", 0.0)) >= 0.70 and str(r.get("slice_tag", "")) in _REAL_WILD_AI_SLICES_V211) else 0.0 for r in eff_rows],
            dtype=torch.float32,
        )
        bk["is_long_hyb"] = torch.tensor(
            [
                1.0
                if (
                    len(str(r.get("text", ""))) >= 240
                    or int(r.get("is_hybrid_mixed", 0)) == 1
                    or int(r.get("has_quoted_ai", 0)) == 1
                    or str(r.get("slice_tag", "")) in _LONG_HYBRID_SLICES_V215
                )
                else 0.0
                for r in eff_rows
            ],
            dtype=torch.float32,
        )
        bk["is_script_bot"] = torch.tensor(
            [
                1.0
                if (
                    (not bool(r.get("is_soft_t2", False)))
                    and float(r.get("y_ai", 0.0)) >= 0.70
                    and (
                        str(r.get("slice_tag", "")) in ("v215_q2_script_bot_ai", "v215_q2_promo_ai")
                        or (float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("y_pr", 0.0)) >= 0.70)
                    )
                )
                else 0.0
                for r in eff_rows
            ],
            dtype=torch.float32,
        )
        bk["t_ai_v203"] = torch.tensor([float(r.get("t_ai_v203", r.get("t_ai_lg", 0.0))) for r in eff_rows], dtype=torch.float32)
        bk["r0_v203"] = torch.tensor([float(r.get("r0_v203", r.get("t_ai_r0", 0.0))) for r in eff_rows], dtype=torch.float32)
    return bk


def _precollate_eval_split_v210(
    rows: list[dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    device: torch.device,
    batch_size: int = 256,
    r0_only: bool = False,
    need_quote_scope: bool = True,
) -> list[tuple[np.ndarray, dict[str, torch.Tensor]]]:
    n = len(rows)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: len(str(rows[i].get("text", ""))))
    out = []
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        bk = _collate_v210_cpu(
            [rows[i] for i in idxs],
            fcache,
            tokenizer,
            rng=None,
            punct_jitter_prob=0.0,
            need_bpe=not r0_only,
            use_oof_charlm=False,
            need_quote_scope=need_quote_scope,
            include_meta=False,
        )
        out.append((np.asarray(idxs, dtype=np.int64), _h2d_batch_v180(bk, device)))
    return out


@torch.no_grad()
def predict_student_v210(
    model: MeguvizV210ApexPrismModel,
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    texts: list[str],
    device: torch.device,
    batch_size: int = 256,
    r0_only: bool = False,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    precollated: list[tuple[np.ndarray, dict[str, torch.Tensor]]] | None = None,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(texts)
    if n == 0:
        return {}
    keys = ["logit_ai_r0", "logit_promo_r0", "p_defer_ai_r0", "p_defer_pr_r0", "p_apd_safe"]
    if not r0_only:
        keys += [
            "logit_ai_t1",
            "logit_pr_t1",
            "logit_ai_deep",
            "logit_promo_deep",
            "logit_ai",
            "logit_promo",
            "w_r0_ai",
            "w_r0_pr",
        ]
    out: dict[str, np.ndarray] = {k: np.zeros((n,), dtype=np.float32) for k in keys}
    if not r0_only:
        out["len_norm"] = np.zeros((n,), dtype=np.float32)
        out["bytefb_ratio"] = np.zeros((n,), dtype=np.float32)
        out["vocab_cov_ratio"] = np.ones((n,), dtype=np.float32)

    batches = precollated if precollated is not None else _precollate_eval_split_v210(
        [{"text": t} for t in texts],
        fcache,
        tokenizer,
        device,
        batch_size=batch_size,
        r0_only=r0_only,
        need_quote_scope=model.use_quote_scope,
    )
    amp_en = bool(use_amp and device.type == "cuda")
    for idxs_np, bk in batches:
        with torch.amp.autocast("cuda", enabled=amp_en, dtype=amp_dtype):
            if r0_only:
                res = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
            else:
                res = model(
                    bk["ids"],
                    bk["msk"],
                    bk["st"],
                    bk["eg"],
                    bk["loc"],
                    bk["c1"],
                    bk["c2"],
                    bk["c3"],
                    bk["cm"],
                    bk["cf"],
                    bk["sup"],
                    bk["qsc"],
                    bk["m6_ph"],
                    bk["m7_surf"],
                    bk["m7_uisr"],
                    len_norm=bk["len_norm"],
                    bytefb_ratio=bk["bytefb_ratio"],
                    vocab_cov_ratio=bk["vocab_cov_ratio"],
                    return_emb64=False,
                )
        present = [k for k in keys if k in res]
        if present:
            st_np = torch.stack([res[k].float() for k in present], dim=0).cpu().numpy()
            for ki, k in enumerate(present):
                out[k][idxs_np] = st_np[ki]
        if not r0_only:
            out["len_norm"][idxs_np] = bk["len_norm"].float().cpu().numpy()
            out["bytefb_ratio"][idxs_np] = bk["bytefb_ratio"].float().cpu().numpy()
            out["vocab_cov_ratio"][idxs_np] = bk["vocab_cov_ratio"].float().cpu().numpy()
    return out


class _EpochCursor:
    """Deterministic full-epoch cursor yielding shuffled without-replacement draws over `rows`."""

    def __init__(self, rows: list[dict[str, Any]], rng_obj: random.Random) -> None:
        self.rows = list(rows)
        self.rng = rng_obj
        self.order = list(range(len(self.rows)))
        self.rng.shuffle(self.order)
        self.ptr = 0

    def next_batch(self, k: int) -> list[dict[str, Any]]:
        if not self.rows or k <= 0:
            return []
        out: list[dict[str, Any]] = []
        while len(out) < k:
            if self.ptr >= len(self.order):
                self.rng.shuffle(self.order)
                self.ptr = 0
            take = min(k - len(out), len(self.order) - self.ptr)
            for idx in self.order[self.ptr : self.ptr + take]:
                out.append(self.rows[idx])
            self.ptr += take
        return out


@torch.no_grad()
def _score_v20x_teacher_gpu(
    texts: list[str],
    teacher_fp16_master: Path,
    teacher_release_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    use_rust: bool = True,
) -> dict[str, np.ndarray]:
    """Runs authentic `v2.0.4-Pro-RTD12` / `v2.0.3-Pro-RTD12` teacher inference on GPU."""
    n = len(texts)
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return {"r0_ai": z, "deep_ai": z, "r0_pr": z, "deep_pr": z}

    mf_p = teacher_release_dir / "manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8")) if mf_p.is_file() else {}
    tok_p = teacher_release_dir / "bili_picky_bpe_12k.json"
    if not tok_p.is_file():
        cands = sorted(teacher_release_dir.glob("*.json"))
        tok_p = [c for c in cands if "manifest" not in c.name and "metrics" not in c.name][0]
    tok = BiliPickyBPETokenizer(tok_p)
    clm_p = teacher_release_dir / "charlm_v180.bin"
    clm = CompactCharLMV150.load(clm_p) if clm_p.is_file() else None
    if clm is not None:
        clm.__class__ = CompactCharLMV150

    t_model = MeguvizV180MesospherePrimeModel(
        arch=str(mf.get("arch", "pro_rtd12")),
        vocab_size=tok.vocab_size,
        max_len=int(mf.get("max_len", MAX_LEN_V140)),
        head_len=int(mf.get("head_len", HEAD_LEN_V140)),
        use_discourse_ops=bool(mf.get("use_discourse_ops", True)),
        use_ar_uloop=bool(mf.get("use_ar_uloop", True)),
        use_step_lora=bool(mf.get("use_step_lora", True)),
        step_lora_r=int(mf.get("step_lora_r", 8)),
        use_delta_rule=bool(mf.get("use_delta_rule", True)),
        use_b2b_hopfield=bool(mf.get("use_b2b_hopfield", True)),
        use_m6_ph=bool(mf.get("use_m6_ph", True)),
        use_m7_cnma_uisr=bool(mf.get("use_m7_cnma_uisr", True)),
        lardo_w8_core=bool(mf.get("lardo_w8_core", True)),
        pnbr_protect_tau=float(mf.get("pnbr_protect_tau", 3.0)),
        rtd_w8_top_layers=int(mf.get("rtd_w8_top_layers", 4)),
    ).to(device)
    sd_raw = torch.load(str(teacher_fp16_master), map_location="cpu", weights_only=True)
    if isinstance(sd_raw, dict) and "state_dict" in sd_raw:
        sd_raw = sd_raw["state_dict"]
    t_model.load_state_dict({k: v.float().to(device) for k, v in sd_raw.items()}, strict=True)
    t_model.eval()

    t_fc = _StrictGroupOOFFeatureCacheV170(
        tok,
        max_len=t_model.max_len,
        head_len=t_model.head_len,
        engram_buckets=t_model.engram_buckets,
        r0_b2=t_model.r0_b2,
        r0_b3=t_model.r0_b3,
        use_local_charlm=True,
        use_rust=bool(use_rust),
    )
    if clm is not None:
        t_fc.set_group_oof_charlm([], {}, clm)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    r0_ai = np.zeros((n,), dtype=np.float32)
    deep_ai = np.zeros((n,), dtype=np.float32)
    r0_pr = np.zeros((n,), dtype=np.float32)
    deep_pr = np.zeros((n,), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))

    t0 = time.time()
    log_every = max(batch_size * 40, 16384)
    next_log = log_every
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        bk = _h2d_batch_v180(
            _collate_v180_cpu(
                [{"text": texts[i]} for i in idxs],
                t_fc,
                include_meta=False,
                use_oof_charlm=False,
                need_quote_scope=t_model.use_discourse_ops,
            ),
            device,
        )
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            res = t_model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=4,
            )
        idxs_np = np.asarray(idxs, dtype=np.int64)
        r0_ai[idxs_np] = res["logit_ai_r0"].float().cpu().numpy()
        deep_ai[idxs_np] = res.get("logit_ai_t4", res["logit_ai"]).float().cpu().numpy()
        r0_pr[idxs_np] = res["logit_promo_r0"].float().cpu().numpy()
        deep_pr[idxs_np] = res.get("logit_promo_t4", res["logit_promo"]).float().cpu().numpy()
        done = st + len(idxs)
        if done >= next_log or done == n:
            dt = max(1e-3, time.time() - t0)
            print(
                f"  [v2.0.4-Teacher] {done:,}/{n:,} ({100.0 * done / n:.1f}%) | {done / dt:.0f} rows/s",
                flush=True,
            )
            next_log += log_every

    del t_model, t_fc, sd_raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"r0_ai": r0_ai, "deep_ai": deep_ai, "r0_pr": r0_pr, "deep_pr": deep_pr}


def _get_or_compute_v20x_teacher_scores(
    row_groups: list[list[dict[str, Any]]],
    cache_path: Path | None,
    teacher_fp16_master: Path,
    teacher_release_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    use_rust: bool = True,
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, Any]]:
    """Loads/updates `sha16`-keyed authentic `v2.0.4-Pro` teacher logit cache."""
    teacher_sig = f"{teacher_fp16_master.name}:{teacher_fp16_master.stat().st_size}"
    score_map: dict[str, tuple[float, float, float, float]] = {}

    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as zf:
            cached_sig = str(zf["teacher_sig"].item()) if "teacher_sig" in zf else ""
            if cached_sig == teacher_sig and "sha16" in zf:
                shs = zf["sha16"]
                r0a, dpa, r0p, dpp = zf["r0_ai"], zf["deep_ai"], zf["r0_pr"], zf["deep_pr"]
                for i in range(len(shs)):
                    score_map[str(shs[i])] = (float(r0a[i]), float(dpa[i]), float(r0p[i]), float(dpp[i]))

    missing_shas: list[str] = []
    missing_texts: list[str] = []
    seen_miss: set[str] = set()
    for grp in row_groups:
        for r in grp:
            txt = str(r.get("text", ""))
            sh = str(r.get("sha16") or text_sha16_v140(txt))
            if sh not in score_map and sh not in seen_miss:
                seen_miss.add(sh)
                missing_shas.append(sh)
                missing_texts.append(txt)

    if missing_texts:
        scored = _score_v20x_teacher_gpu(
            missing_texts,
            teacher_fp16_master=teacher_fp16_master,
            teacher_release_dir=teacher_release_dir,
            device=device,
            batch_size=batch_size,
            use_rust=use_rust,
        )
        for i, sh in enumerate(missing_shas):
            score_map[sh] = (
                float(scored["r0_ai"][i]),
                float(scored["deep_ai"][i]),
                float(scored["r0_pr"][i]),
                float(scored["deep_pr"][i]),
            )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            all_k = list(score_map.keys())
            arr_s = np.asarray(all_k, dtype="<U16")
            arr_r0a = np.array([score_map[k][0] for k in all_k], dtype=np.float32)
            arr_dpa = np.array([score_map[k][1] for k in all_k], dtype=np.float32)
            arr_r0p = np.array([score_map[k][2] for k in all_k], dtype=np.float32)
            arr_dpp = np.array([score_map[k][3] for k in all_k], dtype=np.float32)
            tmp_p = cache_path.with_suffix(".tmp.npz")
            np.savez(
                tmp_p,
                teacher_sig=np.asarray(teacher_sig),
                sha16=arr_s,
                r0_ai=arr_r0a,
                deep_ai=arr_dpa,
                r0_pr=arr_r0p,
                deep_pr=arr_dpp,
            )
            tmp_p.replace(cache_path)

    stats = {
        "teacher_sig": teacher_sig,
        "cache_hits": int(len(score_map) - len(missing_texts)),
        "newly_scored": int(len(missing_texts)),
        "total_cached": int(len(score_map)),
    }
    print(f"[v2.1.0-TeacherCache] {stats}", flush=True)
    return score_map, stats


@torch.no_grad()
def _score_v210_aux_teacher_gpu(
    texts: list[str],
    aux_fp16_master: Path,
    aux_release_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    use_rust: bool = True,
) -> dict[str, np.ndarray]:
    """Runs isomorphic `v2.1.x-Pro-Prism12` auxiliary teacher inference on GPU."""
    n = len(texts)
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return {"r0_ai": z, "deep_ai": z, "r0_pr": z, "deep_pr": z}

    mf_p = aux_release_dir / "manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8")) if mf_p.is_file() else {}
    arch_a = resolve_arch_v210(str(mf.get("arch", "pro_prism12_w8_v211")))
    tok_name = str(mf.get("tokenizer_file", "bili_zero_unk_wp_v210.json"))
    tok_p = aux_release_dir / tok_name
    if not tok_p.is_file():
        cands = sorted(aux_release_dir.glob("*zero_unk*.json")) or sorted(aux_release_dir.glob("*.json"))
        tok_p = cands[0]
    tok = ZeroUnkWordPieceTokenizerV210(tok_p)
    clm_p = aux_release_dir / "charlm_v180.bin"
    clm = CompactCharLMV150.load(clm_p) if clm_p.is_file() else None
    if clm is not None:
        clm.__class__ = CompactCharLMV150

    t_model = MeguvizV210ApexPrismModel(
        arch=arch_a,
        vocab_size=tok.vocab_size,
        max_len=int(mf.get("max_len", 192)),
        head_len=int(mf.get("head_len", 128)),
        use_b2b_hopfield=bool(mf.get("use_b2b_hopfield", True)),
        use_m6_ph=bool(mf.get("use_m6_ph", True)),
        use_m7_cnma_uisr=bool(mf.get("use_m7_cnma_uisr", True)),
        use_local_charlm_inject=bool(mf.get("use_local_charlm_inject", True)),
        use_quote_scope=bool(mf.get("use_quote_scope", True)),
    ).to(device)
    sd_raw = torch.load(str(aux_fp16_master), map_location="cpu", weights_only=True)
    if isinstance(sd_raw, dict) and "state_dict" in sd_raw:
        sd_raw = sd_raw["state_dict"]
    t_model.load_state_dict({k: v.float().to(device) for k, v in sd_raw.items()}, strict=True)
    set_v210_qat_mode(t_model, False)
    t_model.eval()

    t_fc = _StrictGroupOOFFeatureCacheV170(
        tok,
        max_len=t_model.max_len,
        head_len=t_model.head_len,
        engram_buckets=t_model.engram_buckets,
        r0_b2=t_model.r0_b2,
        r0_b3=t_model.r0_b3,
        use_local_charlm=True,
        use_rust=bool(use_rust),
    )
    if clm is not None:
        t_fc.set_group_oof_charlm([], {}, clm)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    t0 = time.time()
    preds = predict_student_v210(
        t_model, t_fc, tok, texts, device, batch_size=batch_size, r0_only=False, use_amp=use_amp, amp_dtype=amp_dtype
    )
    dt = max(1e-3, time.time() - t0)
    print(f"  [Aux-Pro-Teacher] scored {n:,} rows in {dt:.1f}s ({n / dt:.0f} rows/s)", flush=True)
    out_d = {
        "r0_ai": preds["logit_ai_r0"].astype(np.float32),
        "deep_ai": preds["logit_ai_deep"].astype(np.float32),
        "r0_pr": preds["logit_promo_r0"].astype(np.float32),
        "deep_pr": preds["logit_promo_deep"].astype(np.float32),
    }
    del t_model, t_fc, sd_raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_d


def _get_or_compute_v210_aux_teacher_scores(
    row_groups: list[list[dict[str, Any]]],
    cache_path: Path | None,
    aux_fp16_master: Path,
    aux_release_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    use_rust: bool = True,
) -> tuple[dict[str, tuple[float, float, float, float]], dict[str, Any]]:
    """Loads/updates `sha16`-keyed isomorphic `v2.1.x-Pro` auxiliary teacher logit cache."""
    teacher_sig = f"{aux_fp16_master.name}:{aux_fp16_master.stat().st_size}"
    score_map: dict[str, tuple[float, float, float, float]] = {}

    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as zf:
            cached_sig = str(zf["teacher_sig"].item()) if "teacher_sig" in zf else ""
            if cached_sig == teacher_sig and "sha16" in zf:
                shs = zf["sha16"]
                r0a, dpa, r0p, dpp = zf["r0_ai"], zf["deep_ai"], zf["r0_pr"], zf["deep_pr"]
                for i in range(len(shs)):
                    score_map[str(shs[i])] = (float(r0a[i]), float(dpa[i]), float(r0p[i]), float(dpp[i]))

    missing_shas: list[str] = []
    missing_texts: list[str] = []
    seen_miss: set[str] = set()
    for grp in row_groups:
        for r in grp:
            txt = str(r.get("text", ""))
            sh = str(r.get("sha16") or text_sha16_v140(txt))
            if sh not in score_map and sh not in seen_miss:
                seen_miss.add(sh)
                missing_shas.append(sh)
                missing_texts.append(txt)

    if missing_texts:
        scored = _score_v210_aux_teacher_gpu(
            missing_texts,
            aux_fp16_master=aux_fp16_master,
            aux_release_dir=aux_release_dir,
            device=device,
            batch_size=batch_size,
            use_rust=use_rust,
        )
        for i, sh in enumerate(missing_shas):
            score_map[sh] = (
                float(scored["r0_ai"][i]),
                float(scored["deep_ai"][i]),
                float(scored["r0_pr"][i]),
                float(scored["deep_pr"][i]),
            )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            all_k = list(score_map.keys())
            tmp_p = cache_path.with_suffix(".tmp.npz")
            np.savez(
                tmp_p,
                teacher_sig=np.asarray(teacher_sig),
                sha16=np.asarray(all_k, dtype="<U16"),
                r0_ai=np.array([score_map[k][0] for k in all_k], dtype=np.float32),
                deep_ai=np.array([score_map[k][1] for k in all_k], dtype=np.float32),
                r0_pr=np.array([score_map[k][2] for k in all_k], dtype=np.float32),
                deep_pr=np.array([score_map[k][3] for k in all_k], dtype=np.float32),
            )
            tmp_p.replace(cache_path)

    stats = {
        "aux_teacher_sig": teacher_sig,
        "cache_hits": int(len(score_map) - len(missing_texts)),
        "newly_scored": int(len(missing_texts)),
        "total_cached": int(len(score_map)),
    }
    print(f"[v2.1.1-AuxTeacherCache] {stats}", flush=True)
    return score_map, stats


# ---------------------------------------------------------------------------
# 2. Data Loaders, Dirty-Label Quarantine, TitanGuard & Calibration Helpers
# ---------------------------------------------------------------------------

def _load_targeted_split_v210(
    paths: list[Path],
    blocked_sha: set[str],
    blocked_norm: set[str],
    blocked_vid: set[str],
    emb64_offset: int = 0,
    file_emb_offsets: list[int] | None = None,
    smoke_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Loads pre-scored `v210_targeted_pack.jsonl.gz` (plus optional clean supplements) and splits 85 / 7.5 / 7.5 by video_id/sha16."""
    files = _expand_paths(paths)
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    rows: list[dict[str, Any]] = []
    stats = {"read": 0, "blocked_leak": 0, "dedup": 0, "skipped_invalid": 0, "kept": 0}

    for fi, fp in enumerate(files):
        f_off = int(file_emb_offsets[fi]) if (file_emb_offsets is not None and fi < len(file_emb_offsets)) else int(emb64_offset)
        for orig_idx, r in enumerate(_iter_records(fp)):
            stats["read"] += 1
            if _is_eval_or_canary_row(r):
                stats["blocked_leak"] += 1
                continue
            txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
            if len(txt) < 2:
                stats["skipped_invalid"] += 1
                continue
            cl = canonicalize_zero_pii_v150(txt)[0]
            if len(cl) < 2:
                stats["skipped_invalid"] += 1
                continue
            sh = text_sha16_v140(cl)
            nk = _norm_key(cl)
            vid = str(_extract_first(r, _VID_KEYS) or "").strip()
            if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
                stats["blocked_leak"] += 1
                continue
            if sh in seen_sha or nk in seen_norm:
                stats["dedup"] += 1
                continue
            ya_raw, ya_k = _extract_first_with_key(r, _AI_KEYS)
            ya = _parse_binary_label(ya_raw, ya_k)
            if "has_pr" in r and float(r.get("has_pr", 0.0)) <= 0.5:
                yp = None
            else:
                yp_raw, yp_k = _extract_first_with_key(r, _PR_KEYS)
                yp = _parse_binary_label(yp_raw, yp_k)
            if ya is None and yp is None:
                stats["skipped_invalid"] += 1
                continue
            if _is_midband_or_non_verifiable(r, ya):
                stats["skipped_invalid"] += 1
                continue

            seen_sha.add(sh)
            seen_norm.add(nk)
            st_tag = str(r.get("slice_tag", "targeted"))
            has_t = float(r.get("has_teacher", 1.0 if ("t_ai_bge3" in r or "t_ai_blend" in r) else 0.0))
            t_bge_ai = float(r.get("t_ai_bge3", r.get("t_ai_blend", 0.0)))
            t_bge_pr = float(r.get("t_pr_bge3", 0.0))
            z_v203 = float(r.get("z_v203_pro", t_bge_ai))
            r0_v203 = float(r.get("r0_v203_pro", z_v203))
            has_v203 = "z_v203_pro" in r
            t_blend_ai = (0.55 * t_bge_ai + 0.45 * z_v203) if (has_t > 0.5 and has_v203) else (t_bge_ai if has_t > 0.5 else z_v203)
            emb_idx = (int(r.get("_orig_idx", orig_idx)) + f_off) if f_off >= 0 else -1
            is_fp_armor = bool(ya is not None and ya <= 0.20 and (st_tag in _FP_ARMOR_SLICES_V210 or float(r.get("hard_neg", 0.0)) > 0.5))
            is_high_fp = bool(ya is not None and ya <= 0.20 and st_tag in _HIGH_PRIO_FP_SLICES_V210)
            is_ai_boost = bool(ya is not None and ya >= 0.70 and (st_tag in _AI_BOOST_SLICES_V210 or int(r.get("is_hybrid_mixed", 0)) == 1 or float(r.get("hard_fn", 0.0)) > 0.5))
            rows.append({
                "text": cl,
                "sha16": sh,
                "norm": nk,
                "video_id": vid,
                "_orig_idx": int(r.get("_orig_idx", orig_idx)),
                "_emb64_idx": emb_idx,
                "y_ai": ya if ya is not None else 0.0,
                "has_ai": 1.0 if ya is not None else 0.0,
                "y_pr": yp if yp is not None else 0.0,
                "has_pr": 1.0 if yp is not None else 0.0,
                "hard_w": float(r.get("trust_weight", 1.15)),
                "dro_iw": float(r.get("trust_weight", 1.15)),
                "has_teacher": has_t,
                "teacher_conf": has_t,
                "t_ai_up": t_blend_ai,
                "t_ai_bge3": t_bge_ai,
                "t_ai_v203": z_v203,
                "r0_v203": r0_v203,
                "t_pr_up": t_bge_pr,
                "t_ai_lg": t_blend_ai,
                "t_ai_r0": (0.55 * t_bge_ai + 0.45 * r0_v203) if (has_t > 0.5 and "r0_v203_pro" in r) else t_blend_ai,
                "t_pr_lg": t_bge_pr,
                "kd_w": float(r.get("kd_w", 1.0)),
                "teacher_dis": 0.0,
                "h7_delta_t": 0.0,
                "has_h7": 0.0,
                "hard_neg": 1.0 if is_fp_armor else 0.0,
                "hard_fn": 1.0 if is_ai_boost else 0.0,
                "trust_neg": 1.0 if (ya is not None and ya <= 0.20) else 0.0,
                "is_high_fp_armor": is_high_fp,
                "is_hybrid_mixed": int(r.get("is_hybrid_mixed", 0)),
                "has_quoted_ai": int(r.get("has_quoted_ai", 0)),
                "diff_margin": float(r.get("diff_margin", 0.0)),
                "r0_focus": int(r.get("r0_focus", 1 if is_fp_armor else 0)),
                "tier": str(r.get("epistemic_tier", r.get("tier", "T0_DIAMOND_GOLD"))),
                "regime": _regime_tag(cl),
                "era5": int(r.get("era5", -1)),
                "sub4": int(r.get("sub4", -1)),
                "slice_tag": st_tag,
            })
            stats["kept"] += 1

    # In smoke_test, keep stratified subset (ensure all strata/lengths represented without scanning huge split cost)
    if smoke_test and len(rows) > 360:
        rng_sk = random.Random(20262100)
        long_or_hyb = [r for r in rows if len(r["text"]) >= 220 or r["is_hybrid_mixed"] or r["has_quoted_ai"]][:120]
        ai_rows = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] >= 0.7][:140]
        hu_rows = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] <= 0.2][:140]
        seen_s = set()
        merged = []
        for r in long_or_hyb + ai_rows + hu_rows:
            if r["sha16"] not in seen_s:
                seen_s.add(r["sha16"])
                merged.append(r)
        rng_sk.shuffle(merged)
        rows = merged

    train_new, fit_new, cert_new = [], [], []
    for r in rows:
        gk = r["video_id"] if r["video_id"] else r["sha16"]
        b = int(hashlib.sha256(gk.encode("utf-8")).hexdigest()[:8], 16) % 40
        if b < 3:
            fit_new.append(r)
        elif b < 6:
            cert_new.append(r)
        else:
            train_new.append(r)

    if len(rows) >= 24 and (len(fit_new) < 12 or len(cert_new) < 12):
        rng_s = random.Random(20262101)
        pos = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] >= 0.5]
        neg = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] < 0.5]
        oth = [r for r in rows if r["has_ai"] <= 0.5]
        rng_s.shuffle(pos); rng_s.shuffle(neg); rng_s.shuffle(oth)
        n_pc, n_pf = max(2, int(round(len(pos) * 0.08))), max(2, int(round(len(pos) * 0.08)))
        n_nc, n_nf = max(2, int(round(len(neg) * 0.08))), max(2, int(round(len(neg) * 0.08)))
        cert_new = pos[:n_pc] + neg[:n_nc]
        fit_new = pos[n_pc : n_pc + n_pf] + neg[n_nc : n_nc + n_nf]
        train_new = pos[n_pc + n_pf :] + neg[n_nc + n_nf :] + oth

    return train_new, fit_new, cert_new, stats


def _stratified_smoke_cal(
    rows: list[dict[str, Any]],
    max_ai: int = 56,
    max_pr: int = 28,
    max_has_pr_neg: int = 120,
    max_hu: int = 90,
    seed: int = 20262100,
) -> list[dict[str, Any]]:
    """Deterministic stratified smoke slice ensuring AI pos, Promo pos/neg, and natural humans."""
    rng_c = random.Random(seed)
    ai_pos = [r for r in rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.5]
    pr_pos = [r for r in rows if float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("y_pr", 0.0)) >= 0.5]
    pr_neg = [r for r in rows if float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("y_pr", 0.0)) < 0.5 and float(r.get("y_ai", 0.0)) < 0.5]
    hu_neg = [r for r in rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) < 0.5]
    rng_c.shuffle(ai_pos); rng_c.shuffle(pr_pos); rng_c.shuffle(pr_neg); rng_c.shuffle(hu_neg)
    picked, seen = [], set()
    for r in ai_pos[:max_ai] + pr_pos[:max_pr] + pr_neg[:max_has_pr_neg] + hu_neg[:max_hu]:
        key = str(r.get("sha16") or text_sha16_v140(str(r.get("text", ""))))
        if key not in seen:
            seen.add(key)
            picked.append(r)
    rng_c.shuffle(picked)
    return picked


def _quarantine_conflicting_replay_v210(
    raw_replay: list[dict[str, Any]],
    train_new: list[dict[str, Any]],
    ultra_emb64_table: torch.Tensor | None,
    device: torch.device,
    cos_thresh: float = 0.94,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact text dedup + unified 64-d nearest-neighbor conflict quarantine using `_emb64_idx`."""
    if not raw_replay or not train_new:
        return list(raw_replay), {"raw": len(raw_replay), "exact_removed": 0, "quarantined": 0, "kept": len(raw_replay)}

    new_sha = {r["sha16"] for r in train_new}
    new_norm = {r["norm"] for r in train_new}
    surv: list[dict[str, Any]] = []
    exact_rm = 0
    for r in raw_replay:
        sh = r.get("sha16") or text_sha16_v140(r["text"])
        nk = _norm_key(r["text"])
        if sh in new_sha or nk in new_norm:
            exact_rm += 1
            continue
        surv.append(r)

    if not surv or ultra_emb64_table is None:
        return surv, {"raw": len(raw_replay), "exact_removed": exact_rm, "quarantined": 0, "kept": len(surv)}

    n_tbl = int(ultra_emb64_table.shape[0])
    q_cand = [r for r in train_new if r["has_ai"] > 0.5 and 0 <= int(r.get("_emb64_idx", -1)) < n_tbl]
    if len(q_cand) > 24000:
        rng_q = random.Random(20262109)
        hi = [r for r in q_cand if r.get("hard_neg", 0.0) > 0.5 or r.get("hard_fn", 0.0) > 0.5]
        oth = [r for r in q_cand if not (r.get("hard_neg", 0.0) > 0.5 or r.get("hard_fn", 0.0) > 0.5)]
        rng_q.shuffle(hi); rng_q.shuffle(oth)
        q_cand = (hi + oth)[:24000]
    if not q_cand:
        return surv, {"raw": len(raw_replay), "exact_removed": exact_rm, "quarantined": 0, "kept": len(surv)}

    q_idx_t = torch.tensor([int(r["_emb64_idx"]) for r in q_cand], dtype=torch.long, device=device)
    q_raw = ultra_emb64_table.index_select(0, q_idx_t).float()
    q_ok = q_raw.norm(dim=-1) > 0.5
    if int(q_ok.sum().item()) == 0:
        return surv, {"raw": len(raw_replay), "exact_removed": exact_rm, "quarantined": 0, "kept": len(surv)}
    e_new_t = F.normalize(q_raw[q_ok], p=2, dim=-1, eps=1e-6)
    new_y_t = torch.tensor([float(r["y_ai"]) for r in q_cand], dtype=torch.float32, device=device)[q_ok]

    eff_thresh = max(float(cos_thresh), 0.94)
    clean: list[dict[str, Any]] = []
    sem_q = 0
    for st in range(0, len(surv), 8192):
        chunk = surv[st : st + 8192]
        s_idx = torch.tensor([int(r.get("_emb64_idx", -1)) for r in chunk], dtype=torch.long, device=device)
        s_valid = (s_idx >= 0) & (s_idx < n_tbl)
        max_s_np = np.zeros((len(chunk),), dtype=np.float32)
        nn_y_np = np.zeros((len(chunk),), dtype=np.float32)
        if bool(s_valid.any().item()):
            v_pos = torch.nonzero(s_valid, as_tuple=False).squeeze(-1)
            s_raw = ultra_emb64_table.index_select(0, s_idx[v_pos]).float()
            s_ok = s_raw.norm(dim=-1) > 0.5
            if bool(s_ok.any().item()):
                es_b = F.normalize(s_raw[s_ok], p=2, dim=-1, eps=1e-6)
                sims = es_b @ e_new_t.T
                mx_s, mx_i = sims.max(dim=1)
                fin_pos = v_pos[s_ok].cpu().numpy()
                max_s_np[fin_pos] = mx_s.cpu().numpy()
                nn_y_np[fin_pos] = new_y_t[mx_i].cpu().numpy()
        for off, r in enumerate(chunk):
            is_t0 = "T0" in str(r.get("tier", ""))
            old_y = float(r.get("y_ai", 0.0))
            old_p = float(expit(np.clip(float(r.get("t_ai_lg", 0.0)), -12.0, 12.0)))
            sim_v = float(max_s_np[off])
            nn_y = float(nn_y_np[off])
            if (not is_t0) and sim_v >= eff_thresh and (abs(old_y - nn_y) >= 0.70 or abs(old_p - nn_y) >= 0.65):
                sem_q += 1
                continue
            clean.append(r)

    return clean, {
        "raw": len(raw_replay),
        "exact_removed": exact_rm,
        "quarantined": sem_q,
        "kept": len(clean),
        "cos_thresh_eff": eff_thresh,
    }


def _fit_titanguard_v210(
    model: MeguvizV210ApexPrismModel,
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    hu_pool: list[dict[str, Any]],
    ai_pool: list[dict[str, Any]],
    device: torch.device,
    rng: random.Random,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Fits `68 B` orthogonal-complement `DS-TitanGuard` (`titan_w_dir [16] + titan_b_dir [1]`) for v2.1.0."""
    model.eval()
    n_pair = 8 if smoke_test else 36
    hu_txts = [r["text"] for r in hu_pool if len(r["text"]) >= 50] or ["哈哈这视频挺有意思的，讲得很清楚，点赞支持一下！"] * 12
    ai_txts = [r["text"] for r in ai_pool if len(r["text"]) >= 50] or ["从客观维度来看，这一现象不仅体现了结构性趋势，而且反映了深层逻辑的演进。"] * 12

    @torch.no_grad()
    def _chunk_sketches(pair_chunks: list[list[str]]) -> np.ndarray:
        flat = [c for chks in pair_chunks for c in chks]
        bk = _h2d_batch_v180(
            _collate_v210_cpu([{"text": t} for t in flat], fcache, tokenizer, include_meta=False, need_quote_scope=model.use_quote_scope),
            device,
        )
        od = model(
            bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
            bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
            bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
            len_norm=bk["len_norm"], bytefb_ratio=bk["bytefb_ratio"], vocab_cov_ratio=bk["vocab_cov_ratio"],
            return_emb64=False,
        )
        embs = od["emb_ai"].float()
        g = embs.shape[-1] // 16
        sk = embs[:, : g * 16].reshape(-1, 16, g).mean(dim=-1)
        sk = sk / sk.norm(dim=-1, keepdim=True).clamp_min(1.0)
        sk_np = sk.cpu().numpy()
        out_res = []
        idx = 0
        for chks in pair_chunks:
            k = len(chks)
            sub = sk_np[idx : idx + k]
            idx += k
            out_res.append(sub[-1] - sub[:-1].mean(axis=0) if k >= 2 else np.zeros((16,), np.float32))
        return np.stack(out_res, axis=0)

    def _mk_pairs(kind: str, n: int) -> list[list[str]]:
        out = []
        for _ in range(n):
            h1, h2 = rng.choice(hu_txts), rng.choice(hu_txts)
            a1, a2 = rng.choice(ai_txts), rng.choice(ai_txts)
            if kind == "S0_HH_Same":
                mid = max(20, len(h1) // 2)
                out.append([h1[:mid], h1[mid:] if len(h1) > mid + 8 else h1])
            elif kind == "S1_HH_Topic":
                out.append([h1, h2])
            elif kind == "S3_H_Quote":
                out.append([h1, f"「{a1[:80]}」笑死这说的啥啊"])
            elif kind == "S4_H_Code":
                out.append([h1, "for i in range(10): print(i) # 跑通了"])
            elif kind == "S5_H_Irony":
                out.append([h1, "好好好，赢麻了，典中典绷不住了[doge]"])
            elif kind == "S7_HA_Splice":
                out.append([h1, a1])
            elif kind == "S8_AH_Splice":
                out.append([a1, h1])
            elif kind == "S9_HAH_Sandwich":
                out.append([h1, a1, h2])
            else:
                out.append([a1, a2])
        return out

    splits = ("S0_HH_Same", "S1_HH_Topic", "S3_H_Quote", "S4_H_Code", "S5_H_Irony", "S7_HA_Splice", "S8_AH_Splice", "S9_HAH_Sandwich", "S10_AA_Same")
    res_map = {sp: _chunk_sketches(_mk_pairs(sp, n_pair)) for sp in splits}
    nuis = np.concatenate([res_map["S1_HH_Topic"], res_map["S3_H_Quote"], res_map["S4_H_Code"]], axis=0)
    pos = np.concatenate([res_map["S7_HA_Splice"], res_map["S8_AH_Splice"], res_map["S9_HAH_Sandwich"]], axis=0)
    neg = np.concatenate([res_map["S0_HH_Same"], nuis, res_map["S5_H_Irony"]], axis=0)
    _, _, vt = np.linalg.svd(nuis - nuis.mean(axis=0, keepdims=True), full_matrices=False)
    u_t = vt[: min(4, vt.shape[0])].T
    p_perp = np.eye(16, dtype=np.float32) - (u_t @ u_t.T).astype(np.float32)
    cov = np.cov(neg.T).astype(np.float32) + 0.15 * np.eye(16, dtype=np.float32)
    delta_mu = (pos.mean(axis=0) - neg.mean(axis=0)).astype(np.float32)
    w_hat = p_perp @ np.linalg.solve(cov, delta_mu)
    w_norm = float(np.linalg.norm(w_hat))
    if w_norm > 1e-6:
        w_hat = (w_hat / w_norm * 1.5).astype(np.float32)
    b_hat = float(-np.percentile(neg @ w_hat, 85))
    model.long_agg.titan_w_dir.copy_(torch.from_numpy(w_hat).to(device))
    model.long_agg.titan_b_dir.fill_(b_hat)
    return {"bytes": 68, "w_norm": round(float(np.linalg.norm(w_hat)), 4), "b_dir": round(b_hat, 4)}


def fit_adaptive_fusion_on_cal_fit_v210(
    model: MeguvizV210ApexPrismModel,
    p_fit: dict[str, np.ndarray],
    y_fit_ai: np.ndarray,
    y_fit_pr: np.ndarray,
    has_pr_mask: np.ndarray,
    device: torch.device,
    n_old_fit: int = 0,
) -> dict[str, Any]:
    """Fits `ContextAdaptiveFusionV210` strictly on `cal_fit` with disagreement FP armor & AI/Promo isolation (`F6 === 0.0`)."""
    base_fus_sd = {k: v.detach().cpu().clone() for k, v in model.adaptive_fusion.state_dict().items()}
    with torch.no_grad():
        zr0_a = torch.tensor(p_fit["logit_ai_r0"], device=device, dtype=torch.float32)
        zdp_a = torch.tensor(p_fit["logit_ai_deep"], device=device, dtype=torch.float32)
        zr0_p = torch.tensor(p_fit["logit_promo_r0"], device=device, dtype=torch.float32)
        zdp_p = torch.tensor(p_fit["logit_promo_deep"], device=device, dtype=torch.float32)
        ln_t = torch.tensor(p_fit["len_norm"], device=device, dtype=torch.float32)
        dfa_t = torch.tensor(p_fit["p_defer_ai_r0"], device=device, dtype=torch.float32)
        dfp_t = torch.tensor(p_fit["p_defer_pr_r0"], device=device, dtype=torch.float32)
        bf_t = torch.tensor(p_fit["bytefb_ratio"], device=device, dtype=torch.float32)
        vc_t = torch.tensor(p_fit["vocab_cov_ratio"], device=device, dtype=torch.float32)
        ya_t = torch.tensor(y_fit_ai, device=device, dtype=torch.float32)
        yp_t = torch.tensor(y_fit_pr, device=device, dtype=torch.float32)
        hpr_t = torch.tensor(has_pr_mask, device=device, dtype=torch.bool)

    model.adaptive_fusion.eval()
    n_tot_fit = int(ya_t.numel())
    has_split = 0 < n_old_fit < n_tot_fit
    if has_split:
        n_new_fit = n_tot_fit - n_old_fit
        sw_ai = torch.ones((n_tot_fit,), device=device, dtype=torch.float32)
        sw_ai[:n_old_fit] = float(n_tot_fit) / float(2 * n_old_fit)
        sw_ai[n_old_fit:] = float(n_tot_fit) / float(2 * n_new_fit)
    else:
        sw_ai = torch.ones((n_tot_fit,), device=device, dtype=torch.float32)

    with torch.no_grad():
        za0, zp0, wa0, _ = model.adaptive_fusion(zr0_a, zdp_a, zr0_p, zdp_p, ln_t, dfa_t, dfp_t, bf_t, vc_t)
        base_ev = _sel_metric_v204(y_fit_ai, za0.cpu().numpy())
        base_old_ev = _sel_metric_v204(y_fit_ai[:n_old_fit], za0[:n_old_fit].cpu().numpy()) if n_old_fit > 0 else None
        base_new_ev = _sel_metric_v204(y_fit_ai[n_old_fit:], za0[n_old_fit:].cpu().numpy()) if has_split else None

    for p in model.adaptive_fusion.parameters():
        p.requires_grad_(True)

    # Fit AI gate strictly from AI loss (balanced 50/50 old/new, never touches Promo tensors)
    disagree_hu = (ya_t < 0.5) & (zr0_a > 0.0) & (zdp_a < 0.0)
    disagree_hu_deep = (ya_t < 0.5) & (zdp_a > 0.0) & (zr0_a < -0.5)
    ai_params = list(model.adaptive_fusion.ai_gate_net.parameters()) + [model.adaptive_fusion.ai_bias]
    opt_ai = torch.optim.AdamW(ai_params, lr=3e-3, weight_decay=5e-2)
    for _ in range(80):
        opt_ai.zero_grad()
        za, _, wa, _ = model.adaptive_fusion(zr0_a, zdp_a, zr0_p, zdp_p, ln_t, dfa_t, dfp_t, bf_t, vc_t)
        l_bce = (F.binary_cross_entropy_with_logits(za, ya_t, reduction="none") * sw_ai).mean()
        if has_split:
            l_pauc = 0.5 * _smooth_topk_pauc_loss(
                za[:n_old_fit], ya_t[:n_old_fit], torch.ones_like(ya_t[:n_old_fit], dtype=torch.bool), top_frac=0.03, margin=2.0
            ) + 0.5 * _smooth_topk_pauc_loss(
                za[n_old_fit:], ya_t[n_old_fit:], torch.ones_like(ya_t[n_old_fit:], dtype=torch.bool), top_frac=0.03, margin=2.0
            )
        else:
            l_pauc = _smooth_topk_pauc_loss(za, ya_t, torch.ones_like(ya_t, dtype=torch.bool), top_frac=0.03, margin=2.0)
        l_reg = 0.12 * (wa - 0.14).pow(2).mean()
        l_dis = F.softplus(1.0 + za[disagree_hu]).mean() if int(disagree_hu.sum().item()) >= 1 else (za.sum() * 0.0)
        l_dis_dp = F.relu(za[disagree_hu_deep] + 0.5).pow(2).mean() if int(disagree_hu_deep.sum().item()) >= 1 else (za.sum() * 0.0)
        l_bias = 0.05 * model.adaptive_fusion.ai_bias.pow(2)
        loss_a = l_bce + 0.12 * l_pauc + l_reg + 0.12 * l_dis + 0.18 * l_dis_dp + l_bias
        loss_a.backward()
        opt_ai.step()

    # Fit Promo gate strictly from Promo loss (never touches AI tensors)
    if int(hpr_t.sum().item()) >= 16:
        pr_params = list(model.adaptive_fusion.pr_gate_net.parameters()) + [model.adaptive_fusion.pr_bias]
        opt_pr = torch.optim.AdamW(pr_params, lr=3e-3, weight_decay=5e-2)
        for _ in range(60):
            opt_pr.zero_grad()
            _, zp, _, _ = model.adaptive_fusion(zr0_a, zdp_a, zr0_p, zdp_p, ln_t, dfa_t, dfp_t, bf_t, vc_t)
            loss_p = F.binary_cross_entropy_with_logits(zp[hpr_t], yp_t[hpr_t]) + 0.05 * model.adaptive_fusion.pr_bias.pow(2)
            loss_p.backward()
            opt_pr.step()

    for p in model.adaptive_fusion.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        za1, _, wa1, _ = model.adaptive_fusion(zr0_a, zdp_a, zr0_p, zdp_p, ln_t, dfa_t, dfp_t, bf_t, vc_t)
        fit_ev = _sel_metric_v204(y_fit_ai, za1.cpu().numpy())
        fit_old_ev = _sel_metric_v204(y_fit_ai[:n_old_fit], za1[:n_old_fit].cpu().numpy()) if n_old_fit > 0 else None
        fit_new_ev = _sel_metric_v204(y_fit_ai[n_old_fit:], za1[n_old_fit:].cpu().numpy()) if has_split else None

    w_max_cap = max(0.22, float(getattr(model.adaptive_fusion, "w_r0_max", 0.25)) - 0.02)
    if has_split and base_old_ev is not None and fit_old_ev is not None and base_new_ev is not None and fit_new_ev is not None:
        base_j = 0.50 * float(base_old_ev["sel_obj"]) + 0.50 * float(base_new_ev["sel_obj"])
        fit_j = 0.50 * float(fit_old_ev["sel_obj"]) + 0.50 * float(fit_new_ev["sel_obj"])
        kept = bool(fit_j >= base_j - 0.0005 and float(wa1.mean().item()) <= w_max_cap and fit_old_ev["sel_obj"] >= base_old_ev["sel_obj"] - 0.0010)
    else:
        kept = bool(fit_ev["sel_obj"] >= base_ev["sel_obj"] - 0.0005 and float(wa1.mean().item()) <= w_max_cap)
    if not kept:
        model.adaptive_fusion.load_state_dict(base_fus_sd)
    w_used = wa1 if kept else wa0
    bias_eff = round(0.75 * math.tanh(float(model.adaptive_fusion.ai_bias.item()) / 0.75), 4)
    rep_out = {
        "kept_fit": kept,
        "base_fit_sel": base_ev["sel_obj"],
        "fitted_sel": fit_ev["sel_obj"],
        "n_disagree_hu": int(disagree_hu.sum().item()),
        "w_r0_ai_mean": round(float(w_used.mean().item()), 4),
        "w_r0_ai_min": round(float(w_used.min().item()), 4),
        "w_r0_ai_max": round(float(w_used.max().item()), 4),
        "ai_bias": bias_eff,
    }
    if base_old_ev is not None and fit_old_ev is not None:
        rep_out["base_old_fit_sel"] = base_old_ev["sel_obj"]
        rep_out["fitted_old_sel"] = fit_old_ev["sel_obj"]
    return rep_out


def fit_tier1_exit_policy_v210(
    cert_p_ai_t1: np.ndarray,
    cert_p_pr_t1: np.ndarray,
    cert_lg_ai_t1: np.ndarray,
    cert_lg_ai_r0: np.ndarray,
    cert_lg_ai_final: np.ndarray,
    cert_y_ai: np.ndarray,
    cert_has_pr: np.ndarray,
    cert_y_pr: np.ndarray,
    alpha_max: float = 0.012,
    cp_alpha: float = 0.05,
    smoke_test: bool = False,
    cert_p_ai_final: np.ndarray | None = None,
    max_tau_ai_lo: float = 0.15,
    min_tau_ai_hi: float = 0.88,
    alpha_max_hi: float | None = None,
    max_t2_disagree_rate: float = 1.0,
) -> dict[str, Any]:
    """Independent Low/High CP95-certified Meso-Exit policy with T2-disagreement audit."""
    pa = np.asarray(cert_p_ai_t1, dtype=np.float64)
    pp = np.asarray(cert_p_pr_t1, dtype=np.float64)
    pf = np.asarray(cert_p_ai_final, dtype=np.float64) if cert_p_ai_final is not None else None
    agree = (np.asarray(cert_lg_ai_t1, dtype=np.float64) * np.asarray(cert_lg_ai_r0, dtype=np.float64)) >= 0.0
    ya = (np.asarray(cert_y_ai, dtype=np.float64) >= 0.5).astype(np.int32)
    hpr = np.asarray(cert_has_pr, dtype=bool)
    yp = (np.asarray(cert_y_pr, dtype=np.float64) >= 0.5).astype(np.int32)
    n_tot = max(1, len(ya))

    eff_alpha = float(max(alpha_max, 0.18)) if (smoke_test and n_tot < 400) else float(alpha_max)
    eff_alpha_hi = eff_alpha if (smoke_test and n_tot < 400) else float(alpha_max_hi if alpha_max_hi is not None else alpha_max)
    min_lo_n = 10 if smoke_test else 120
    min_hi_n = 8 if smoke_test else 80

    # AI Low (Safe Human exit) certified independently via FN CP95 upper bound + T2 disagreement audit
    lo_grid = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.15)
    best_lo = {"enabled": False, "tau": -0.01, "n": 0, "k_fn": 0, "ub": 1.0, "dis": 0.0}
    for lo in (t for t in lo_grid if t <= float(max_tau_ai_lo) + 1e-9):
        ex_lo = (pa <= lo) & agree
        n_lo = int(ex_lo.sum())
        if n_lo < min_lo_n:
            continue
        k_fn = int((ya[ex_lo] == 1).sum())
        ub_lo = _clopper_pearson_upper(k_fn, n_lo, alpha=cp_alpha)
        dis_lo = float((pf[ex_lo] >= 0.30).mean()) if pf is not None else 0.0
        dis_ok = True if smoke_test else (dis_lo <= float(max_t2_disagree_rate))
        if ub_lo <= eff_alpha and dis_ok and n_lo > int(best_lo["n"]):
            best_lo = {"enabled": True, "tau": float(lo), "n": n_lo, "k_fn": k_fn, "ub": round(float(ub_lo), 5), "dis": round(dis_lo, 5)}
    if smoke_test and not best_lo["enabled"]:
        for lo in lo_grid:
            ex_lo = (pa <= lo) & agree
            n_lo = int(ex_lo.sum())
            if n_lo < min_lo_n:
                continue
            k_fn = int((ya[ex_lo] == 1).sum())
            ub_lo = _clopper_pearson_upper(k_fn, n_lo, alpha=cp_alpha)
            if ub_lo <= eff_alpha and n_lo > int(best_lo["n"]):
                best_lo = {"enabled": True, "tau": float(lo), "n": n_lo, "k_fn": k_fn, "ub": round(float(ub_lo), 5), "dis": 0.0}

    # AI High (High-Conf AI exit) certified independently via FP CP95 upper bound
    hi_grid = (0.995, 0.99, 0.98, 0.97, 0.95, 0.92, 0.88)
    best_hi = {"enabled": False, "tau": 1.01, "n": 0, "k_fp": 0, "ub": 1.0}
    for hi in (t for t in hi_grid if t >= float(min_tau_ai_hi) - 1e-9):
        ex_hi = (pa >= hi) & agree
        n_hi = int(ex_hi.sum())
        if n_hi < min_hi_n:
            continue
        k_fp = int((ya[ex_hi] == 0).sum())
        ub_hi = _clopper_pearson_upper(k_fp, n_hi, alpha=cp_alpha)
        dis_hi = float((pf[ex_hi] <= 0.50).mean()) if pf is not None else 0.0
        dis_ok = True if smoke_test else (dis_hi <= float(max_t2_disagree_rate))
        if ub_hi <= eff_alpha_hi and dis_ok and n_hi > int(best_hi["n"]):
            best_hi = {"enabled": True, "tau": float(hi), "n": n_hi, "k_fp": k_fp, "ub": round(float(ub_hi), 5)}
    if smoke_test and not best_hi["enabled"]:
        for hi in hi_grid:
            ex_hi = (pa >= hi) & agree
            n_hi = int(ex_hi.sum())
            if n_hi < min_hi_n:
                continue
            k_fp = int((ya[ex_hi] == 0).sum())
            ub_hi = _clopper_pearson_upper(k_fp, n_hi, alpha=cp_alpha)
            if ub_hi <= eff_alpha_hi and n_hi > int(best_hi["n"]):
                best_hi = {"enabled": True, "tau": float(hi), "n": n_hi, "k_fp": k_fp, "ub": round(float(ub_hi), 5)}

    ai_lo_tau = float(best_lo["tau"]) if best_lo["enabled"] else -0.01
    ai_hi_tau = float(best_hi["tau"]) if best_hi["enabled"] else 1.01
    ai_mask = ((pa <= ai_lo_tau) | (pa >= ai_hi_tau)) & agree
    ai_exit_rate = round(float(ai_mask.mean()), 4) if (best_lo["enabled"] or best_hi["enabled"]) else 0.0

    # Promo L4 independent Low/High CP95 check on Promo-labeled cert subset
    n_pr_eval = int(hpr.sum())
    min_pr_lo = 8 if smoke_test else 80
    min_pr_hi = 6 if smoke_test else 50
    best_pr_lo = {"enabled": False, "tau": -0.01, "n": 0, "k_fn": 0, "ub": 1.0}
    best_pr_hi = {"enabled": False, "tau": 1.01, "n": 0, "k_fp": 0, "ub": 1.0}
    if n_pr_eval >= min_pr_lo:
        pp_e, yp_e = pp[hpr], yp[hpr]
        for lo_p in (0.005, 0.01, 0.02, 0.04, 0.06, 0.10):
            ex_lo = pp_e <= lo_p
            n_lo = int(ex_lo.sum())
            if n_lo < min_pr_lo:
                continue
            k_fn = int((yp_e[ex_lo] == 1).sum())
            ub_lo = _clopper_pearson_upper(k_fn, n_lo, alpha=cp_alpha)
            if ub_lo <= eff_alpha and n_lo > int(best_pr_lo["n"]):
                best_pr_lo = {"enabled": True, "tau": float(lo_p), "n": n_lo, "k_fn": k_fn, "ub": round(float(ub_lo), 5)}
        for hi_p in (0.995, 0.99, 0.97, 0.95, 0.90):
            ex_hi = pp_e >= hi_p
            n_hi = int(ex_hi.sum())
            if n_hi < min_pr_hi:
                continue
            k_fp = int((yp_e[ex_hi] == 0).sum())
            ub_hi = _clopper_pearson_upper(k_fp, n_hi, alpha=cp_alpha)
            if ub_hi <= eff_alpha and n_hi > int(best_pr_hi["n"]):
                best_pr_hi = {"enabled": True, "tau": float(hi_p), "n": n_hi, "k_fp": k_fp, "ub": round(float(ub_hi), 5)}

    pr_lo_tau = float(best_pr_lo["tau"]) if best_pr_lo["enabled"] else -0.01
    pr_hi_tau = float(best_pr_hi["tau"]) if best_pr_hi["enabled"] else 1.01
    pr_mask = (pp <= pr_lo_tau) | (pp >= pr_hi_tau)
    pr_exit_rate = round(float(pr_mask.mean()), 4) if (best_pr_lo["enabled"] or best_pr_hi["enabled"]) else 0.0

    ai_enabled = bool(best_lo["enabled"] or best_hi["enabled"])
    pr_enabled = bool(best_pr_lo["enabled"] or best_pr_hi["enabled"])
    joint_rate = float((ai_mask & pr_mask).mean()) if (ai_enabled and pr_enabled) else 0.0
    sign_agree = float(((cert_lg_ai_t1 >= 0.0) == (cert_lg_ai_final >= 0.0)).mean())
    return {
        "enabled": bool(ai_enabled and pr_enabled),
        "mode": "cp95_iut_tier1_l4_indep_v210",
        "tau_ai_lo": ai_lo_tau,
        "tau_ai_hi": ai_hi_tau,
        "ai_hi_enabled": bool(best_hi["enabled"]),
        "tau_pr_lo": pr_lo_tau,
        "tau_pr_hi": pr_hi_tau,
        "pr_hi_enabled": bool(best_pr_hi["enabled"]),
        "ai_exit_rate": ai_exit_rate,
        "pr_exit_rate": pr_exit_rate,
        "joint_cert_exit_rate": round(joint_rate, 4),
        "n_ai_lo_exit": int(best_lo["n"]),
        "n_ai_hi_exit": int(best_hi["n"]),
        "cp95_ai_lo_ub": float(best_lo["ub"]),
        "cp95_ai_hi_ub": float(best_hi["ub"]),
        "cp95_pr_lo_ub": float(best_pr_lo["ub"]),
        "cp95_pr_hi_ub": float(best_pr_hi["ub"]),
        "t1_lo_t2_disagree_rate": float(best_lo.get("dis", 0.0)),
        "t1_vs_final_sign_agree": round(sign_agree, 4),
    }


def fit_and_export_meta11_head_v210(
    release_dir: Path,
    meta11_jsonl: Path,
    version: str,
    engine: MeguvizV210CascadeEngine | None = None,
    smoke_test: bool = False,
    precomputed_prob_ai: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fits Zero-PII monotonic `Meta11` residual side-head using `MeguvizV210CascadeEngine`."""
    rows = _load_jsonl_any(meta11_jsonl)
    if smoke_test and len(rows) > 160:
        pos = [r for r in rows if float(r.get("y_ai", 0.0)) >= 0.5][:80]
        neg = [r for r in rows if float(r.get("y_ai", 0.0)) < 0.5][:80]
        rows = pos + neg
    if precomputed_prob_ai is not None and len(precomputed_prob_ai) != len(rows):
        raise ValueError(f"precomputed_prob_ai len={len(precomputed_prob_ai)} != rows len={len(rows)}")

    texts = [str(r["text"]) for r in rows]
    y = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in rows], dtype=np.int32)
    groups = np.array([str(r.get("video_id") or r.get("bench_id") or i) for i, r in enumerate(rows)])
    X_meta = np.stack([extract_meta11_vector(r) for r in rows], axis=0).astype(np.float32)

    used_gpu_precomputed = precomputed_prob_ai is not None
    gpu_vs_ort_prob_max_diff: float | None = None
    if used_gpu_precomputed:
        p_cal = np.clip(np.asarray(precomputed_prob_ai, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        if engine is not None and len(texts) >= 1:
            n_chk = min(16, len(texts))
            chk_preds = engine.predict_batch(texts[:n_chk], max_batch=16, force_full=True)
            p_chk = np.clip(np.array([float(o["prob_ai"]) for o in chk_preds], dtype=np.float64), 1e-5, 1.0 - 1e-5)
            gpu_vs_ort_prob_max_diff = round(float(np.max(np.abs(p_chk - p_cal[:n_chk]))), 7)
            if gpu_vs_ort_prob_max_diff >= 1e-3:
                raise RuntimeError(f"Meta11 GPU vs ORT prob mismatch: {gpu_vs_ort_prob_max_diff}")
    else:
        eng = engine if engine is not None else MeguvizV210CascadeEngine(release_dir, intra_threads=4, r0_threads=2)
        preds = eng.predict_batch(texts, max_batch=64, force_full=False)
        p_cal = np.clip(np.array([float(o["prob_ai"]) for o in preds], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    z_text = np.log(p_cal / (1.0 - p_cal)).astype(np.float32)

    uniq_groups = np.unique(groups)
    n_splits = min(5, len(uniq_groups))
    if n_splits >= 2 and np.all(np.bincount(y) >= 2):
        splits = list(GroupKFold(n_splits=n_splits).split(X_meta, y, groups=groups))
        if not all(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 for tr, va in splits):
            n_sp = min(5, int(y.sum()), int((1 - y).sum()))
            splits = list(StratifiedKFold(n_splits=max(2, n_sp), shuffle=True, random_state=42).split(X_meta, y))
            cv_kind = "stratified_fallback"
        else:
            cv_kind = "video_group_kfold"
    else:
        splits = [(np.arange(len(y)), np.arange(len(y)))]
        cv_kind = "in_sample_tiny"

    def _fit_fold_nonneg(tr_idx: np.ndarray, c_val: float) -> tuple[np.ndarray, float, float]:
        hu_m = y[tr_idx] == 0
        mu_hu = X_meta[tr_idx][hu_m].mean(axis=0) if np.any(hu_m) else X_meta[tr_idx].mean(axis=0)
        w_nn, b_only_c = _fit_nonneg_meta_logodds(X_meta[tr_idx] - mu_hu, y[tr_idx], C=c_val)
        mu_dot = float(np.dot(mu_hu.astype(np.float64), w_nn.astype(np.float64)))
        return w_nn, -mu_dot, float(b_only_c) - mu_dot

    best_c, best_score = 0.05, -1e9
    best_oof_fused = np.zeros_like(z_text, dtype=np.float64)
    best_oof_only = np.zeros_like(z_text, dtype=np.float64)
    for C in (0.02, 0.05, 0.1, 0.25):
        oof_f = np.zeros_like(z_text, dtype=np.float64)
        oof_m = np.zeros_like(z_text, dtype=np.float64)
        for tr, va in splits:
            w_f, b_f, b_o = _fit_fold_nonneg(tr, C)
            z_va = z_text[va].astype(np.float64)
            gate_va = 1.0 / (1.0 + GATE_K * (z_va ** 2))
            delta_va = np.clip(X_meta[va].astype(np.float64) @ w_f.astype(np.float64) + b_f, DELTA_CLAMP_MIN, DELTA_CLAMP_MAX)
            oof_f[va] = z_va + gate_va * delta_va
            oof_m[va] = X_meta[va].astype(np.float64) @ w_f.astype(np.float64) + b_o
        ev_o = _eval_probs_or_logits(y, oof_m)
        sc = 0.5 * ev_o["roc"] + 0.5 * ev_o["pr"]
        if sc > best_score:
            best_score, best_c, best_oof_fused, best_oof_only = sc, C, oof_f, oof_m

    w_final, b_final, b_only = _fit_fold_nonneg(np.arange(len(y)), best_c)
    ev_text = _eval_probs_or_logits(y, z_text)
    ev_only = _eval_probs_or_logits(y, best_oof_only)
    ev_fused = _eval_probs_or_logits(y, best_oof_fused)

    mod = Meta11FusionModuleV202(w_final, b_final, w_final, b_only).cpu().eval()
    onnx_p = release_dir / "v202_meta11_fusion.onnx"
    torch.onnx.export(
        mod,
        (torch.randn((4,), dtype=torch.float32), torch.rand((4, 11), dtype=torch.float32), torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)),
        str(onnx_p),
        input_names=["logit_ai_text", "meta11", "meta_valid"],
        output_names=["logit_ai_fused", "prob_ai_fused", "logit_meta_only"],
        dynamic_axes={
            "logit_ai_text": {0: "B"}, "meta11": {0: "B"}, "meta_valid": {0: "B"},
            "logit_ai_fused": {0: "B"}, "prob_ai_fused": {0: "B"}, "logit_meta_only": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    forb = _count_forbidden_ops(onnx_p)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20260210)
    tz = rng.normal(0.0, 3.0, size=(64,)).astype(np.float32)
    tm = rng.uniform(0.0, 1.0, size=(64, 11)).astype(np.float32)
    tv = np.tile(np.array([1.0, 0.0], dtype=np.float32), 32)
    with torch.no_grad():
        pt_lf, pt_pf, pt_mo = mod(torch.from_numpy(tz), torch.from_numpy(tm), torch.from_numpy(tv))
    ort_lf, ort_pf, ort_mo = sess.run(None, {"logit_ai_text": tz, "meta11": tm, "meta_valid": tv})
    max_diff = float(max(
        np.max(np.abs(pt_lf.numpy() - ort_lf)),
        np.max(np.abs(pt_pf.numpy() - ort_pf)),
        np.max(np.abs(pt_mo.numpy() - ort_mo)),
    ))
    zero_drift = float(np.max(np.abs(ort_lf[tv == 0.0] - tz[tv == 0.0])))
    forb_tot = int(sum(forb.values()))
    passed = bool(max_diff < 1e-6 and zero_drift == 0.0 and forb_tot == 0)

    summary = {
        "schema": "MEGUVIZ_META11_RESIDUAL_V210",
        "version": version,
        "zero_pii_verified": True,
        "cv_kind": cv_kind,
        "n_rows": int(len(y)),
        "n_ai": int(y.sum()),
        "n_groups": int(len(uniq_groups)),
        "best_C": float(best_c),
        "used_gpu_precomputed_probs": bool(used_gpu_precomputed),
        "gpu_vs_ort_prob_max_diff": gpu_vs_ort_prob_max_diff,
        "weights": {fn: round(float(wv), 6) for fn, wv in zip(META11_FEATURE_NAMES, w_final)},
        "b_fused": round(float(b_final), 6),
        "b_only": round(float(b_only), 6),
        "eval_text_only": ev_text,
        "eval_meta_only_oof": ev_only,
        "eval_fused_oof": ev_fused,
        "onnx_path": str(onnx_p),
        "onnx_bytes": int(onnx_p.stat().st_size),
        "onnx_forbidden_ops": forb_tot,
        "ort_vs_pt_max_diff": round(max_diff, 9),
        "meta_valid_0_max_drift": round(zero_drift, 9),
        "pass": passed,
    }
    (release_dir / "meta11_fusion_head_v202.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[v2.1.0-Meta11] {version} | n={len(y)} ({cv_kind}) | text={ev_text} | fused_oof={ev_fused} | diff={max_diff:.2e} drift={zero_drift:.1e} forb={forb_tot} pass={passed}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 2b. `v2.1.5` Helpers: T2 Soft Loader, Pos-Emb Extension & Clean Tail-Safe Calibration
# ---------------------------------------------------------------------------

def _load_t2_soft_pack_v215(
    path: Path | None,
    blocked_sha: set[str],
    blocked_norm: set[str],
    blocked_vid: set[str],
    soft_weight: float = 0.35,
    smoke_test: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Loads verified zero-leakage `T2_SOFT_MIDBAND` rows with continuous soft `y_ai in [0.12, 0.82]`."""
    stats = {"read": 0, "blocked": 0, "dedup": 0, "skipped": 0, "kept": 0}
    if path is None or not path.is_file():
        return [], stats
    rows: list[dict[str, Any]] = []
    seen_s, seen_n = set(), set()
    max_scan = 240 if smoke_test else 10**12
    for idx, r in enumerate(_iter_records(path)):
        if idx >= max_scan:
            break
        stats["read"] += 1
        if _is_eval_or_canary_row(r):
            stats["blocked"] += 1
            continue
        txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
        if len(txt) < 2:
            stats["skipped"] += 1
            continue
        cl = canonicalize_zero_pii_v150(txt)[0]
        if len(cl) < 2:
            stats["skipped"] += 1
            continue
        sh = text_sha16_v140(cl)
        nk = _norm_key(cl)
        vid = str(_extract_first(r, _VID_KEYS) or "").strip()
        if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
            stats["blocked"] += 1
            continue
        if sh in seen_s or nk in seen_n:
            stats["dedup"] += 1
            continue
        sc_raw = r.get("eff_ai_score")
        if sc_raw is not None:
            ya = float(sc_raw) / 100.0 if float(sc_raw) > 1.0 else float(sc_raw)
        elif r.get("y_ai") is not None:
            ya = float(r["y_ai"])
        else:
            stats["skipped"] += 1
            continue
        ya = float(min(0.82, max(0.12, ya)))
        seen_s.add(sh)
        seen_n.add(nk)
        has_pr = 1.0 if float(r.get("has_pr", 0.0)) > 0.5 else 0.0
        yp = float(r.get("y_pr", 0.0)) if has_pr > 0.5 else 0.0
        rows.append({
            "text": cl,
            "sha16": sh,
            "norm": nk,
            "video_id": vid,
            "_orig_idx": idx,
            "_emb64_idx": -1,
            "y_ai": ya,
            "has_ai": 1.0,
            "y_pr": yp,
            "has_pr": has_pr,
            "hard_w": float(soft_weight),
            "dro_iw": float(soft_weight),
            "has_teacher": 0.0,
            "teacher_conf": 0.0,
            "t_ai_up": 0.0,
            "t_ai_bge3": 0.0,
            "t_ai_v203": 0.0,
            "r0_v203": 0.0,
            "t_pr_up": 0.0,
            "t_ai_lg": 0.0,
            "t_ai_r0": 0.0,
            "t_pr_lg": 0.0,
            "kd_w": 0.0,
            "teacher_dis": 0.0,
            "h7_delta_t": 0.0,
            "has_h7": 0.0,
            "hard_neg": 0.0,
            "hard_fn": 0.0,
            "trust_neg": 0.0,
            "is_high_fp_armor": False,
            "is_soft_t2": True,
            "is_hybrid_mixed": int(r.get("is_hybrid_mixed", 0)),
            "has_quoted_ai": int(r.get("has_quoted_ai", 0)),
            "diff_margin": 0.25,
            "r0_focus": 0,
            "tier": "T2_SOFT_MIDBAND",
            "regime": _regime_tag(cl),
            "era5": int(r.get("era5", -1)),
            "sub4": int(r.get("sub4", -1)),
            "slice_tag": str(r.get("slice_tag", "v215_t2_soft_midband")),
        })
        stats["kept"] += 1
    return rows, stats


def _adapt_v210_warmstart_state_dict_v215(
    ws_sd: dict[str, torch.Tensor],
    model: MeguvizV210ApexPrismModel,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Loads `v2.1.x` FP16 master into `v2.1.5` (`max_len=320`) with bit-exact zero shock on `pos[0:L_src]`."""
    out_sd: dict[str, torch.Tensor] = {}
    notes: list[str] = []
    tgt_sd = model.state_dict()
    for k, v in ws_sd.items():
        if k not in tgt_sd:
            continue
        vf = v.float()
        tv = tgt_sd[k]
        if tuple(vf.shape) == tuple(tv.shape):
            out_sd[k] = vf
        elif k == "rtd_pos_emb" and vf.ndim == 3 and tv.ndim == 3 and vf.shape[0] == 1 and vf.shape[2] == tv.shape[2]:
            l_src, l_tgt, d_emb = int(vf.shape[1]), int(tv.shape[1]), int(vf.shape[2])
            if l_tgt > l_src:
                ext = torch.zeros((1, l_tgt, d_emb), dtype=torch.float32)
                ext[:, :l_src, :] = vf
                tail_w = min(16, l_src)
                tail_base = vf[:, l_src - tail_w :, :].mean(dim=1, keepdim=True)
                pos_idx = torch.arange(l_tgt - l_src, dtype=torch.float32).unsqueeze(-1)
                dim_idx = torch.arange(d_emb, dtype=torch.float32).unsqueeze(0)
                phase = torch.sin((pos_idx + 1.0) / torch.pow(10000.0, (2.0 * (dim_idx // 2)) / float(d_emb)))
                ext[:, l_src:, :] = tail_base + 0.015 * phase.unsqueeze(0)
                out_sd[k] = ext
                notes.append(f"rtd_pos_emb_extended:{l_src}->{l_tgt}")
            else:
                out_sd[k] = vf[:, :l_tgt, :].clone()
                notes.append(f"rtd_pos_emb_sliced:{l_src}->{l_tgt}")
        else:
            raise RuntimeError(f"Shape mismatch on warmstart key {k}: src={tuple(vf.shape)} vs tgt={tuple(tv.shape)}")
    return out_sd, notes


def _balanced_ece_10bin_v215(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Class-balanced 10-bin ECE (50% pos / 50% neg weight) so calibration quality is prevalence-invariant."""
    y = (np.asarray(y_bin, dtype=np.float64) >= 0.5).astype(np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos < 1.0 or n_neg < 1.0:
        return 0.0
    w = np.where(y >= 0.5, 0.5 / n_pos, 0.5 / n_neg)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        wm = float(w[m].sum())
        if wm <= 1e-12:
            continue
        acc = float((w[m] * y[m]).sum() / wm)
        conf = float((w[m] * p[m]).sum() / wm)
        ece += wm * abs(acc - conf)
    return float(ece)


def _balanced_brier_v215(y_bin: np.ndarray, probs: np.ndarray) -> float:
    y = (np.asarray(y_bin, dtype=np.float64) >= 0.5).astype(np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos < 1.0 or n_neg < 1.0:
        return float(np.mean((p - y) ** 2))
    w = np.where(y >= 0.5, 0.5 / n_pos, 0.5 / n_neg)
    return float((w * ((p - y) ** 2)).sum())


def _fit_balanced_temp_v215(logits: np.ndarray, y_bin: np.ndarray, t_min: float = 0.50, t_max: float = 4.0) -> float:
    """Fits scalar temperature minimizing class-balanced NLL cleanly on `cal_fit`."""
    z = np.clip(np.asarray(logits, dtype=np.float64).reshape(-1), -30.0, 30.0)
    y = (np.asarray(y_bin, dtype=np.float64).reshape(-1) >= 0.5).astype(np.float64)
    n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
    if n_pos < 2.0 or n_neg < 2.0:
        return 1.2
    w = np.where(y >= 0.5, 0.5 / n_pos, 0.5 / n_neg)

    def _nll(t_val: float) -> float:
        s = np.clip(z / t_val, -30.0, 30.0)
        # stable binary cross entropy: log(1+exp(s)) - y*s
        bce = np.logaddexp(0.0, s) - y * s
        return float((w * bce).sum())

    grid = np.linspace(t_min, t_max, 71)
    best_t = float(grid[int(np.argmin([_nll(float(tv)) for tv in grid]))])
    lo, hi = max(t_min, best_t - 0.10), min(t_max, best_t + 0.10)
    fine = np.linspace(lo, hi, 41)
    best_t = float(fine[int(np.argmin([_nll(float(tv)) for tv in fine]))])
    return best_t


def _fit_balanced_smooth_lut_v215(logits: np.ndarray, y_bin: np.ndarray, iso_blend: float = 0.25, n_knots: int = 256) -> dict[str, Any]:
    """Fits smooth Beta-Spline LUT on class-balanced `cal_fit` (replicates minority class up to ~1:1)."""
    z = np.clip(np.asarray(logits, dtype=np.float64).reshape(-1), -30.0, 30.0)
    y = (np.asarray(y_bin, dtype=np.float64).reshape(-1) >= 0.5).astype(np.float64)
    pos_i = np.where(y >= 0.5)[0]
    neg_i = np.where(y < 0.5)[0]
    if len(pos_i) < 4 or len(neg_i) < 4:
        return fit_smooth_ai_lut_v122(z, y, iso_blend=iso_blend, n_knots=n_knots)
    if len(pos_i) < len(neg_i):
        rep = max(1, min(16, int(round(len(neg_i) / max(1, len(pos_i))))))
        idx = np.concatenate([neg_i, np.tile(pos_i, rep)])
    else:
        rep = max(1, min(16, int(round(len(pos_i) / max(1, len(neg_i))))))
        idx = np.concatenate([pos_i, np.tile(neg_i, rep)])
    return fit_smooth_ai_lut_v122(z[idx], y[idx], iso_blend=iso_blend, n_knots=n_knots)


def _shift_lut_output_v215(base_lut: dict[str, Any], delta_logit: float) -> dict[str, Any]:
    """Applies exact monotonic output logit shift `expit(logit(y) + delta_logit)` to a smooth LUT."""
    lut = dict(base_lut)
    y_arr = np.clip(np.asarray(lut["y"], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_sh = expit(np.log(y_arr / (1.0 - y_arr)) + float(delta_logit))
    y_sh = np.maximum.accumulate(y_sh)
    y_sh = (1.0 - 4e-4) * y_sh + 4e-4 * np.linspace(0.0, 1.0, len(y_sh))
    y_sh[0] = 0.0
    y_sh[-1] = float(min(1.0, max(y_sh[-1], 0.995)))
    lut["y"] = [round(float(v), 6) for v in y_sh]
    lut["v215_output_delta_logit"] = round(float(delta_logit), 4)
    return lut


def _fit_v215_clean_luts(
    p_fit: dict[str, np.ndarray],
    p_cert: dict[str, np.ndarray],
    fit_rows: list[dict[str, Any]],
    cert_rows: list[dict[str, Any]],
    n_cert_old: int,
    ood_fpr_cap: float = 0.00035,
    q3_fpr_cap: float = 0.008,
    nonpr_fpr_cap: float = 0.003,
    smoke_test: bool = False,
) -> tuple[float, float, dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Leak-free `v2.1.5` Clean Calibrator: fits base Beta-spline on `cal_fit`, selects tail-safe shift on `cal_cert`."""
    y_fit_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    fit_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)

    y_cert_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    y_cert_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    cert_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cert_rows], dtype=bool)

    cert_ood_hu = np.zeros((len(cert_rows),), dtype=bool)
    for i, r in enumerate(cert_rows):
        if i < n_cert_old and y_cert_ai[i] == 0:
            if "is_ood_clean_hu" in r:
                cert_ood_hu[i] = bool(r["is_ood_clean_hu"])
            else:
                cert_ood_hu[i] = True
    if int(cert_ood_hu.sum()) < 20:
        cert_ood_hu = (y_cert_ai == 0)
    cert_q3_hu = (y_cert_ai == 0) & cert_has_pr & (y_cert_pr == 1)
    cert_nonpr = cert_has_pr & (y_cert_pr == 0)
    cert_pr_pos = cert_has_pr & (y_cert_pr == 1)

    t_ai = _fit_balanced_temp_v215(p_fit["logit_ai"], y_fit_ai)
    z_fit_ai = np.clip(p_fit["logit_ai"] / max(0.05, t_ai), -30.0, 30.0)
    z_cert_ai = np.clip(p_cert["logit_ai"] / max(0.05, t_ai), -30.0, 30.0)

    eff_ood_cap = 0.05 if smoke_test else float(ood_fpr_cap)
    eff_q3_cap = 0.15 if smoke_test else float(q3_fpr_cap)
    eff_nonpr_cap = 0.05 if smoke_test else float(nonpr_fpr_cap)

    deltas_ai = (-2.8, -2.5, -2.2, -1.9, -1.6, -1.35, -1.1, -0.9, -0.7, -0.5, -0.35, -0.2, -0.05, 0.1, 0.25, 0.45)
    best_ai_feas: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    best_ai_fallback: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    for ib in (0.15, 0.25, 0.35):
        base_lut = _fit_balanced_smooth_lut_v215(z_fit_ai, y_fit_ai, iso_blend=ib)
        for dl in deltas_ai:
            cand = _shift_lut_output_v215(base_lut, dl)
            fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
            if fl >= 0.045:
                continue
            pr_c = apply_spline_temp_lut(expit(z_cert_ai), cand)
            ood_fpr = float((pr_c[cert_ood_hu] >= 0.50).mean())
            q3_fpr = float((pr_c[cert_q3_hu] >= 0.50).mean()) if int(cert_q3_hu.sum()) >= 10 else 0.0
            r50 = float((pr_c[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
            bal_ece = _balanced_ece_10bin_v215(y_cert_ai, pr_c)
            bal_br = _balanced_brier_v215(y_cert_ai, pr_c)
            obj = r50 - 1.8 * bal_ece - 0.5 * bal_br
            meta_i = {
                "iso_blend": ib,
                "delta_logit": dl,
                "ood_hu_fpr50": round(ood_fpr, 6),
                "ood_hu_fp_cnt": int((pr_c[cert_ood_hu] >= 0.50).sum()),
                "ood_hu_n": int(cert_ood_hu.sum()),
                "q3_ai_fpr50": round(q3_fpr, 5),
                "q3_n": int(cert_q3_hu.sum()),
                "cert_r50": round(r50, 5),
                "cert_bal_ece": round(bal_ece, 5),
                "cert_bal_brier": round(bal_br, 5),
                "floor_neg7": round(fl, 6),
            }
            if ood_fpr <= eff_ood_cap + 1e-12 and q3_fpr <= eff_q3_cap + 1e-12:
                if best_ai_feas is None or obj > best_ai_feas[0]:
                    best_ai_feas = (obj, cand, meta_i)
            fb_pen = -(100.0 * max(0.0, ood_fpr - eff_ood_cap) + 20.0 * max(0.0, q3_fpr - eff_q3_cap)) + 0.25 * obj
            if best_ai_fallback is None or fb_pen > best_ai_fallback[0]:
                best_ai_fallback = (fb_pen, cand, meta_i)

    if best_ai_feas is not None:
        lut_ai_full, ai_rep = best_ai_feas[1], {**best_ai_feas[2], "feasible": True}
    elif best_ai_fallback is not None:
        lut_ai_full, ai_rep = best_ai_fallback[1], {**best_ai_fallback[2], "feasible": False}
    else:
        lut_ai_full = fit_smooth_ai_lut_v122(z_fit_ai, y_fit_ai)
        ai_rep = {"feasible": False, "fallback": "raw_smooth"}

    # Clean R0 AI LUT (keeps R0 FPR@0.5 <= 0.9% on all cert humans & <= 0.25% on clean OOD!)
    z_fit_r0 = np.clip(p_fit["logit_ai_r0"], -30.0, 30.0)
    z_cert_r0 = np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)
    base_r0_lut = _fit_balanced_smooth_lut_v215(z_fit_r0, y_fit_ai, iso_blend=0.25)
    best_r0_feas: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    best_r0_fb: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    r0_all_cap = 0.08 if smoke_test else 0.009
    r0_ood_cap = 0.05 if smoke_test else 0.0025
    for dl in (-2.4, -2.0, -1.7, -1.4, -1.1, -0.85, -0.6, -0.4, -0.2, 0.0, 0.2):
        cand = _shift_lut_output_v215(base_r0_lut, dl)
        fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
        if fl >= 0.045:
            continue
        pr0 = apply_spline_temp_lut(expit(z_cert_r0), cand)
        all_hu_fpr = float((pr0[y_cert_ai == 0] >= 0.50).mean()) if int((y_cert_ai == 0).sum()) > 0 else 0.0
        ood_hu_fpr = float((pr0[cert_ood_hu] >= 0.50).mean())
        r50_0 = float((pr0[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
        ece_0 = _balanced_ece_10bin_v215(y_cert_ai, pr0)
        obj0 = r50_0 - 1.2 * ece_0
        m0 = {
            "delta_logit": dl,
            "all_hu_fpr50": round(all_hu_fpr, 5),
            "ood_hu_fpr50": round(ood_hu_fpr, 5),
            "cert_r50": round(r50_0, 5),
            "cert_bal_ece": round(ece_0, 5),
        }
        if all_hu_fpr <= r0_all_cap + 1e-12 and ood_hu_fpr <= r0_ood_cap + 1e-12:
            if best_r0_feas is None or obj0 > best_r0_feas[0]:
                best_r0_feas = (obj0, cand, m0)
        fb0 = -(80.0 * max(0.0, all_hu_fpr - r0_all_cap) + 80.0 * max(0.0, ood_hu_fpr - r0_ood_cap)) + 0.25 * obj0
        if best_r0_fb is None or fb0 > best_r0_fb[0]:
            best_r0_fb = (fb0, cand, m0)
    if best_r0_feas is not None:
        lut_ai_r0, r0_rep = best_r0_feas[1], {**best_r0_feas[2], "feasible": True}
    elif best_r0_fb is not None:
        lut_ai_r0, r0_rep = best_r0_fb[1], {**best_r0_fb[2], "feasible": False}
    else:
        lut_ai_r0 = fit_smooth_ai_lut_v122(z_fit_r0, y_fit_ai)
        r0_rep = {"feasible": False}

    # Clean Promo Full & R0 LUTs (eliminates severe Promo under-confidence while guarding Q4 non-promo FP <= 0.3%!)
    min_pr_pos = 2 if smoke_test else 8
    t_pr = 1.5
    lut_pr_full: dict[str, Any] | None = None
    lut_pr_r0: dict[str, Any] | None = None
    pr_rep: dict[str, Any] = {"enabled": False}
    cert_nonpr_old = cert_nonpr & (np.arange(len(cert_rows)) < n_cert_old)
    cert_nonpr_guard = cert_nonpr_old if int(cert_nonpr_old.sum()) >= 500 else cert_nonpr
    if fit_has_pr.any() and int(y_fit_pr[fit_has_pr].sum()) >= min_pr_pos:
        t_pr = _fit_balanced_temp_v215(p_fit["logit_promo"][fit_has_pr], y_fit_pr[fit_has_pr])
        z_fit_pr = np.clip(p_fit["logit_promo"][fit_has_pr] / max(0.05, t_pr), -30.0, 30.0)
        z_cert_pr = np.clip(p_cert["logit_promo"] / max(0.05, t_pr), -30.0, 30.0)
        best_pr_feas: tuple[float, dict[str, Any], dict[str, Any]] | None = None
        best_pr_fb: tuple[float, dict[str, Any], dict[str, Any]] | None = None
        for ib in (0.15, 0.25):
            base_pr = _fit_balanced_smooth_lut_v215(z_fit_pr, y_fit_pr[fit_has_pr], iso_blend=ib)
            for dl in (-1.6, -1.2, -0.9, -0.6, -0.4, -0.2, -0.05, 0.1, 0.25, 0.4, 0.6, 0.8):
                cand = _shift_lut_output_v215(base_pr, dl)
                fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
                if fl >= 0.045:
                    continue
                pp_c = apply_spline_temp_lut(expit(z_cert_pr), cand)
                nonpr_fpr = float((pp_c[cert_nonpr_guard] >= 0.50).mean()) if int(cert_nonpr_guard.sum()) > 0 else 0.0
                pr_r50 = float((pp_c[cert_pr_pos] >= 0.50).mean()) if int(cert_pr_pos.sum()) > 0 else 0.0
                pr_ece = _balanced_ece_10bin_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr]) if int(cert_has_pr.sum()) > 0 else 0.0
                pr_br = _balanced_brier_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr]) if int(cert_has_pr.sum()) > 0 else 0.0
                obj_p = pr_r50 - 1.6 * pr_ece - 0.5 * pr_br
                mp = {
                    "iso_blend": ib,
                    "delta_logit": dl,
                    "nonpr_fpr50": round(nonpr_fpr, 5),
                    "nonpr_fp_cnt": int((pp_c[cert_nonpr_guard] >= 0.50).sum()),
                    "nonpr_n": int(cert_nonpr_guard.sum()),
                    "pr_r50": round(pr_r50, 5),
                    "pr_bal_ece": round(pr_ece, 5),
                    "pr_bal_brier": round(pr_br, 5),
                }
                if nonpr_fpr <= eff_nonpr_cap + 1e-12:
                    if best_pr_feas is None or obj_p > best_pr_feas[0]:
                        best_pr_feas = (obj_p, cand, mp)
                fb_p = -100.0 * max(0.0, nonpr_fpr - eff_nonpr_cap) + 0.25 * obj_p
                if best_pr_fb is None or fb_p > best_pr_fb[0]:
                    best_pr_fb = (fb_p, cand, mp)
        if best_pr_feas is not None:
            lut_pr_full, pr_rep = best_pr_feas[1], {"enabled": True, "feasible": True, **best_pr_feas[2]}
        elif best_pr_fb is not None:
            lut_pr_full, pr_rep = best_pr_fb[1], {"enabled": True, "feasible": False, **best_pr_fb[2]}
        else:
            lut_pr_full = fit_smooth_ai_lut_v122(z_fit_pr, y_fit_pr[fit_has_pr])

        z_fit_pr0 = np.clip(p_fit["logit_promo_r0"][fit_has_pr], -30.0, 30.0)
        z_cert_pr0 = np.clip(p_cert["logit_promo_r0"], -30.0, 30.0)
        base_pr0 = _fit_balanced_smooth_lut_v215(z_fit_pr0, y_fit_pr[fit_has_pr], iso_blend=0.25)
        best_pr0_feas = None
        best_pr0_fb = None
        pr0_cap = 0.08 if smoke_test else 0.006
        for dl in (-2.0, -1.6, -1.2, -0.9, -0.6, -0.35, -0.15, 0.0, 0.15):
            cand = _shift_lut_output_v215(base_pr0, dl)
            fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
            if fl >= 0.045:
                continue
            pp0 = apply_spline_temp_lut(expit(z_cert_pr0), cand)
            nf0 = float((pp0[cert_nonpr] >= 0.50).mean()) if int(cert_nonpr.sum()) > 0 else 0.0
            r50p0 = float((pp0[cert_pr_pos] >= 0.50).mean()) if int(cert_pr_pos.sum()) > 0 else 0.0
            ecep0 = _balanced_ece_10bin_v215(y_cert_pr[cert_has_pr], pp0[cert_has_pr]) if int(cert_has_pr.sum()) > 0 else 0.0
            o0 = r50p0 - 1.2 * ecep0
            if nf0 <= pr0_cap + 1e-12:
                if best_pr0_feas is None or o0 > best_pr0_feas[0]:
                    best_pr0_feas = (o0, cand)
            fp0 = -100.0 * max(0.0, nf0 - pr0_cap) + 0.25 * o0
            if best_pr0_fb is None or fp0 > best_pr0_fb[0]:
                best_pr0_fb = (fp0, cand)
        lut_pr_r0 = best_pr0_feas[1] if best_pr0_feas is not None else (best_pr0_fb[1] if best_pr0_fb is not None else base_pr0)

    rep = {
        "mode": "v215_clean_balanced_tail_safe",
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "ai_full": ai_rep,
        "ai_r0": r0_rep,
        "promo_full": pr_rep,
    }
    return float(t_ai), float(t_pr), lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, rep


# ---------------------------------------------------------------------------
# 3. Main `v2.1.0-ApexPrism-V2` 4-Stage Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.1.0/v2.1.1/v2.1.5 ApexPrism Unified Trainer & Calibrator")
    ap.add_argument("--arch", type=str, required=True, choices=["nano_prism8", "pro_prism12", "nano_prism8_v211", "pro_prism12_w8_v211", "pro_prism12_w8_v215"])
    ap.add_argument("--teacher-fp16-master", type=Path, required=True, help="v2.0.3 or v2.0.4 Pro-RTD12 FP16 master for warmstart & distillation")
    ap.add_argument("--teacher-release-dir", type=Path, required=True, help="Directory holding base tokenizer + charlm_v180.bin")
    ap.add_argument("--teacher-score-cache", type=Path, default=None, help="Optional shared .npz cache of v2.0.x teacher logits across Nano/Pro tracks")
    ap.add_argument("--aux-teacher-fp16-master", type=Path, default=None, help="Optional isomorphic v2.1.1-Pro FP16 master auxiliary teacher (e.g. for Nano track)")
    ap.add_argument("--aux-teacher-release-dir", type=Path, default=None, help="Directory holding aux teacher manifest, tokenizer & charlm_v180.bin")
    ap.add_argument("--aux-teacher-score-cache", type=Path, default=None, help="Optional .npz cache of aux teacher logits")
    ap.add_argument("--aux-teacher-weight", type=float, default=0.50, help="Blend weight on aux teacher inside Meguviz teacher mixture")
    ap.add_argument("--warmstart-v210-fp16-master", type=Path, default=None, help="Optional isomorphic v2.1.x FP16 master for direct Stage-2b post-training warmstart")
    ap.add_argument("--r0-fp16-master", type=Path, default=None, help="Optional Nano FP16 master whose R0 overrides Pro R0 at warmstart")
    ap.add_argument("--targeted-pack", type=Path, nargs="+", required=True)
    ap.add_argument("--replay-pool", type=Path, default=None)
    ap.add_argument("--targeted-emb64-npy", type=Path, nargs="+", default=None)
    ap.add_argument("--replay-emb64-npy", type=Path, default=None)
    ap.add_argument("--cf-pairs-jsonl", type=Path, default=None)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--meta11-train-jsonl", type=Path, default=None)
    ap.add_argument("--meta-v2-train-jsonl", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", type=str, default=None)
    ap.add_argument("--max-bootable-mib", type=float, default=0.0)
    ap.add_argument("--tune-r0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--save-r0-ckpt", type=Path, default=None)
    ap.add_argument("--init-r0-ckpt", type=Path, default=None)
    ap.add_argument("--r0-steps", type=int, default=500)
    ap.add_argument("--r0-lr", type=float, default=1.4e-4)
    ap.add_argument("--lp-steps", type=int, default=400)
    ap.add_argument("--p2a-steps", type=int, default=3600)
    ap.add_argument("--qat-steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--qat-lr", type=float, default=2.0e-5)
    ap.add_argument("--l2sp-weight", type=float, default=0.020)
    ap.add_argument("--anchor-kl-weight", type=float, default=0.80)
    ap.add_argument("--kl-temp", type=float, default=1.25)
    ap.add_argument("--kl-scale-t2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-block-lr-mult", type=float, default=0.38)
    ap.add_argument("--pauc-weight", type=float, default=0.24)
    ap.add_argument("--pauc-top-frac", type=float, default=0.02)
    ap.add_argument("--pauc-pos-hard-frac", type=float, default=1.0)
    ap.add_argument("--short-pair-frac", type=float, default=0.0)
    ap.add_argument("--real-wild-pair-frac", type=float, default=0.0)
    ap.add_argument("--short-pauc-weight", type=float, default=0.0)
    ap.add_argument("--quad-neg-weight", type=float, default=0.0)
    ap.add_argument("--r0-disagree-weight", type=float, default=0.0)
    ap.add_argument("--promo-loss-mult", type=float, default=1.0)
    ap.add_argument("--autoship-old-slack", type=float, default=0.004)
    ap.add_argument("--autoship-min-post-alpha", type=float, default=0.0)
    ap.add_argument("--p2a-min-best-frac", type=float, default=0.0, help="Min fraction of p2a_steps before best_p2a can lock (avoids early-step noisy spike)")
    ap.add_argument("--p2a-eval-mgvz11", action=argparse.BooleanOptionalAction, default=False, help="Evaluate Stage2a finalists under exact MGVZ11 W8/NF4 roundtrip and expose p2a_ema to AutoShip")
    ap.add_argument("--boost-real-short-ai", type=int, default=1, help="Upsample multiplier for real-wild short AI (<=45c) inside short_ai_pool")
    ap.add_argument("--boost-prellm-short-hu", type=int, default=1, help="Upsample multiplier for guaranteed Pre-LLM / Pack-M purified hard short humans (<=55c) inside short_hu_armor_pool")
    ap.add_argument("--reset-adaptive-fusion-before-fit", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--unchain-t0-kl", action=argparse.BooleanOptionalAction, default=False, help="Mute teacher KL & BGE-M3 emb64 pull on verified T0 real-wild AI and high-prio FP-armor humans so student can surpass teacher ceiling")
    ap.add_argument("--oof-tune-meta-v2", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--hard-err-margin-weight", type=float, default=0.18)
    ap.add_argument("--ultra-feat-weight", type=float, default=0.15)
    ap.add_argument("--hard-replay-frac", type=float, default=0.22)
    ap.add_argument("--replay-hard-w", type=float, default=0.70)
    ap.add_argument("--promo-iut-alpha-max", type=float, default=0.005)
    ap.add_argument("--ai-iut-alpha-max", type=float, default=0.015)
    ap.add_argument("--tier1-iut-alpha-max", type=float, default=0.012)
    ap.add_argument("--tier1-iut-alpha-max-hi", type=float, default=0.006)
    ap.add_argument("--tier1-max-tau-lo", type=float, default=0.04)
    ap.add_argument("--tier1-min-tau-hi", type=float, default=0.97)
    ap.add_argument("--tier1-max-t2-disagree", type=float, default=0.012)
    ap.add_argument("--meta-v2-soft-clamp-max", type=float, default=0.60)
    ap.add_argument("--enable-cross-tier-band-cal", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--max-replay-sample", type=int, default=64000)
    ap.add_argument("--quarantine-cos", type=float, default=0.94)
    ap.add_argument("--new-batch-frac", type=float, default=0.44)
    ap.add_argument("--new-cal-upsample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20262100)
    ap.add_argument("--no-rust-frontend", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    # v2.1.5 opt-in upgrades (all defaults preserve exact v2.1.0/v2.1.1 behavior)
    ap.add_argument("--t2-soft-pack", type=Path, default=None, help="Optional zero-leakage T2_SOFT_MIDBAND jsonl/jsonl.gz with continuous soft y_ai")
    ap.add_argument("--t2-soft-frac", type=float, default=0.0, help="Batch fraction of T2_SOFT_MIDBAND soft-target rows")
    ap.add_argument("--t2-soft-weight", type=float, default=0.35, help="BCE loss weight for T2_SOFT_MIDBAND soft targets")
    ap.add_argument("--anti-shortcut-aug-prob", type=float, default=0.0, help="Online probability of label-preserving anti-shortcut surface aug")
    ap.add_argument("--cons-weight", type=float, default=0.0, help="Paired logit consistency loss weight between orig and surface-perturbed texts")
    ap.add_argument("--promo-quad-frac", type=float, default=0.0, help="Batch fraction of balanced Q2/Q3/Q4 Promo dual-axis triplets")
    ap.add_argument("--q3-ai-neg-weight", type=float, default=0.0, help="Quadratic AI-negative barrier weight on Q3 (HU & PR+) commercial humans")
    ap.add_argument("--q2-vs-q3-pauc-weight", type=float, default=0.0, help="Direct contrastive pAUC separating Q2/Script-Plugin-Bot AI from Q3 commercial humans")
    ap.add_argument("--long-hybrid-pair-frac", type=float, default=0.0, help="Batch fraction of Long (>240c) / Human-Assisted / Hybrid AI vs Long HU / Quoted pairs")
    ap.add_argument("--post-deep-r0-steps", type=int, default=0, help="Stage-4 post-Deep R0 self-distillation steps after AutoShip selects Deep winner")
    ap.add_argument("--post-deep-r0-lr", type=float, default=1.6e-4, help="Peak LR for Stage-4 post-Deep R0 self-distillation")
    ap.add_argument("--save-post-deep-r0-ckpt", type=Path, default=None, help="Optional path to save Stage-4 post-Deep R0+APD checkpoint")
    ap.add_argument("--v215-clean-calibration", action=argparse.BooleanOptionalAction, default=False, help="Enable v2.1.5 balanced ECE + tail-safe AI/Promo LUT calibration on cal_fit/cal_cert")
    ap.add_argument("--v215-cal-ood-fpr-cap", type=float, default=0.00035, help="Max clean OOD human FPR@0.5 on cal_cert during v2.1.5 AI LUT search")
    ap.add_argument("--v215-cal-q3-fpr-cap", type=float, default=0.008, help="Max Q3 human-promo AI FPR@0.5 on cal_cert during v2.1.5 AI LUT search")
    ap.add_argument("--v215-cal-nonpr-fpr-cap", type=float, default=0.003, help="Max non-promo FPR@0.5 on cal_cert during v2.1.5 Promo LUT search")
    args = ap.parse_args()

    t_all = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    arch_key = resolve_arch_v210(args.arch)
    args.out.mkdir(parents=True, exist_ok=True)
    model_preview = MeguvizV210ApexPrismModel(arch=arch_key)
    version = args.version or str(model_preview.cfg["display_name"])
    max_boot_mib = float(args.max_bootable_mib) if args.max_bootable_mib > 0 else float(model_preview.cfg["max_bootable_mib"])
    vocab_target = int(model_preview.cfg["vocab_size"])
    enable_band_cal = arch_key.endswith(("_v211", "_v215")) if args.enable_cross_tier_band_cal is None else bool(args.enable_cross_tier_band_cal)
    del model_preview

    # 1. Build Zero-[UNK] Tokenizer + Construct Model + Warm-Start from v2.0.x
    base_tok_p = args.teacher_release_dir / "bili_picky_bpe_12k.json"
    if not base_tok_p.is_file():
        cands = sorted(args.teacher_release_dir.glob("*.json"))
        base_tok_p = [c for c in cands if "manifest" not in c.name and "metrics" not in c.name][0]
    v210_tok_p = args.out / "bili_zero_unk_wp_v210.json"
    build_zero_unk_tokenizer_from_v20x(base_tok_p, v210_tok_p, target_vocab_size=vocab_target)
    tokenizer = ZeroUnkWordPieceTokenizerV210(v210_tok_p)

    charlm_p = args.teacher_release_dir / "charlm_v180.bin"
    full_charlm = CompactCharLMV150.load(charlm_p) if charlm_p.is_file() else None
    if full_charlm is not None:
        full_charlm.__class__ = CompactCharLMV150

    model = MeguvizV210ApexPrismModel(arch=arch_key, vocab_size=tokenizer.vocab_size).to(device)
    if args.warmstart_v210_fp16_master is not None and args.warmstart_v210_fp16_master.is_file():
        ws_sd = torch.load(args.warmstart_v210_fp16_master, map_location="cpu", weights_only=True)
        ws_adapted, ws_notes = _adapt_v210_warmstart_state_dict_v215(ws_sd, model)
        model.load_state_dict({k: v.to(device) for k, v in ws_adapted.items()}, strict=True)
        ws_rep = {
            "mode": "direct_isomorphic_v21x_fp16_master",
            "src": str(args.warmstart_v210_fp16_master),
            "fresh_init_keys": [],
            "adapt_notes": ws_notes,
            "transferred": len(ws_adapted),
        }
        print(f"[warmstart_v210_direct] Loaded {args.warmstart_v210_fp16_master.name} ({len(ws_adapted)} tensors, notes={ws_notes})", flush=True)
    else:
        ws_rep = warmstart_v210_from_v20x(
            model,
            args.teacher_fp16_master,
            base_tok_p,
            v210_tok_p,
            r0_fp16_master_path=args.r0_fp16_master,
            verbose=True,
        )

    r0_reused = False
    if args.init_r0_ckpt is not None and args.init_r0_ckpt.is_file():
        r0_ck = torch.load(args.init_r0_ckpt, map_location="cpu", weights_only=True)
        model.rung0.load_state_dict({k: v.float().to(device) for k, v in r0_ck["rung0"].items()}, strict=True)
        model.apd_exit_head.load_state_dict({k: v.float().to(device) for k, v in r0_ck["apd_exit_head"].items()}, strict=True)
        r0_reused = True

    base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer,
        max_len=model.max_len,
        head_len=model.head_len,
        engram_buckets=model.engram_buckets,
        r0_b2=model.r0_b2,
        r0_b3=model.r0_b3,
        use_local_charlm=True,
        use_rust=not bool(args.no_rust_frontend),
    )
    if full_charlm is not None:
        fcache.set_group_oof_charlm([], {}, full_charlm)

    print(
        f"[v2.1.0-Train] {version} | arch={arch_key} layers={model.num_layers}(t1={model.tier1_layers}) "
        f"ffn={model.ffn_dim} V={tokenizer.vocab_size} params={sum(p.numel() for p in model.parameters()):,} "
        f"max_boot={max_boot_mib:.2f} MiB r0_reused={r0_reused}",
        flush=True,
    )

    # 2. Load `cal_vidguard` (authoritative old `cal_fit` / `cal_cert` + blocklist)
    cal_fit_old, cal_cert_old = [], []
    blocked_sha, blocked_norm, blocked_vid = set(), set(), set()
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as cf:
        for line in cf:
            if not line.strip():
                continue
            r = json.loads(line)
            ct = str(r.get("text", "") or "").strip()
            if not ct:
                continue
            cl = canonicalize_zero_pii_v150(ct)[0]
            sh = str(r.get("sha16") or text_sha16_v140(cl))
            blocked_sha.add(sh)
            blocked_sha.add(text_sha16_v140(cl))
            blocked_norm.add(_norm_key(cl))
            vid = str(r.get("video_id") or "").strip()
            if vid:
                blocked_vid.add(vid)
            rec = {
                "text": cl,
                "sha16": sh,
                "video_id": vid,
                "y_ai": float(r.get("y_ai", 0.0)),
                "has_ai": float(r.get("has_ai", 1.0)),
                "y_pr": float(r.get("y_pr", 0.0)),
                "has_pr": float(r.get("has_pr", 0.0)),
                "hard_neg": 0.0,
                "is_ood_clean_hu": bool(r.get("is_ood_clean_hu", float(r.get("y_ai", 0.0)) <= 0.20)),
                "slice_tag": str(r.get("slice_tag", "cal_vidguard")),
            }
            if str(r.get("cal_role", "cert")) == "fit":
                cal_fit_old.append(rec)
            else:
                cal_cert_old.append(rec)
    if args.smoke_test:
        cal_fit_old = _stratified_smoke_cal(cal_fit_old, seed=args.seed + 1)
        cal_cert_old = _stratified_smoke_cal(cal_cert_old, seed=args.seed + 2)
    print(f"[v2.1.0-CalVidGuard] cal_fit_old={len(cal_fit_old):,} cal_cert_old={len(cal_cert_old):,}", flush=True)

    # 3. Load 64-d Ultra Manifold Table onto GPU (supports 1 or multiple targeted emb64 files aligned to --targeted-pack!)
    emb64_parts = []
    file_emb_offsets: list[int] = []
    n_tgt_emb = 0
    if args.targeted_emb64_npy:
        for t_ep in args.targeted_emb64_npy:
            if t_ep is not None and t_ep.is_file():
                t_e64 = np.load(t_ep).astype(np.float16)
                if t_e64.ndim == 2 and t_e64.shape[1] == 64:
                    file_emb_offsets.append(n_tgt_emb)
                    emb64_parts.append(t_e64)
                    n_tgt_emb += int(t_e64.shape[0])
                else:
                    file_emb_offsets.append(-1)
            else:
                file_emb_offsets.append(-1)
    rep_emb_offset = n_tgt_emb
    if args.replay_emb64_npy is not None and args.replay_emb64_npy.is_file():
        r_e64 = np.load(args.replay_emb64_npy).astype(np.float16)
        if r_e64.ndim == 2 and r_e64.shape[1] == 64:
            emb64_parts.append(r_e64)
    ultra_emb64_table = torch.from_numpy(np.concatenate(emb64_parts, axis=0)).to(device) if emb64_parts else None
    if ultra_emb64_table is not None:
        print(f"[v2.1.0-Ultra64] GPU table={tuple(ultra_emb64_table.shape)} (tgt_rows={n_tgt_emb}, file_offsets={file_emb_offsets})", flush=True)

    # 4. Load Recall-Max Targeted Split + CF Pairs
    train_new, cal_fit_new, cal_cert_new, new_stats = _load_targeted_split_v210(
        args.targeted_pack,
        blocked_sha,
        blocked_norm,
        blocked_vid,
        emb64_offset=0 if n_tgt_emb > 0 else -10**9,
        file_emb_offsets=file_emb_offsets if file_emb_offsets else None,
        smoke_test=args.smoke_test,
    )
    if n_tgt_emb == 0:
        for r in train_new:
            r["_emb64_idx"] = -1
    cf_pairs = _load_cf_pairs(args.cf_pairs_jsonl, blocked_sha, blocked_norm, max_pairs=96 if args.smoke_test else 9500)
    t2_soft_rows, t2_soft_stats = _load_t2_soft_pack_v215(
        args.t2_soft_pack, blocked_sha, blocked_norm, blocked_vid,
        soft_weight=float(args.t2_soft_weight), smoke_test=args.smoke_test,
    )
    print(f"[v2.1.0-Pack] stats={new_stats} | train={len(train_new):,} fit={len(cal_fit_new):,} cert={len(cal_cert_new):,} cf={len(cf_pairs):,} t2_soft={len(t2_soft_rows):,}", flush=True)

    eval_bs = 64 if args.smoke_test else int(args.eval_batch_size)
    pre_fit_old = _precollate_eval_split_v210(cal_fit_old, fcache, tokenizer, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_quote_scope)
    pre_fit_new = _precollate_eval_split_v210(cal_fit_new, fcache, tokenizer, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_quote_scope)
    pre_fit_old_r0 = _precollate_eval_split_v210(cal_fit_old, fcache, tokenizer, device, batch_size=eval_bs, r0_only=True, need_quote_scope=False)
    pre_fit_new_r0 = _precollate_eval_split_v210(cal_fit_new, fcache, tokenizer, device, batch_size=eval_bs, r0_only=True, need_quote_scope=False)

    y_fit_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_old], dtype=np.int32)
    y_fit_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_new], dtype=np.int32)
    hn_fit_new = np.array([bool(r.get("hard_neg", 0.0) > 0.5) for r in cal_fit_new], dtype=bool)
    y_cert_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_old], dtype=np.int32)
    y_cert_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_new], dtype=np.int32)
    hn_cert_new = np.array([bool(r.get("hard_neg", 0.0) > 0.5) for r in cal_cert_new], dtype=bool)

    r0_quant_spec = {k: v for k, v in _quant_spec_map_v210(model).items() if k.startswith("rung0.")}

    def _eval_r0_on_fit(r0_sd_cpu: dict[str, torch.Tensor]) -> dict[str, Any]:
        model.rung0.load_state_dict({k: v.to(device) for k, v in r0_sd_cpu.items()})
        with torch.no_grad():
            for name_k, p_k in model.rung0.named_parameters():
                if not p_k.is_floating_point():
                    continue
                q_mode, gs = r0_quant_spec.get(f"rung0.{name_k}", ("fp16", 0))
                if p_k.numel() < 64:
                    q_mode, gs = "fp16", 0
                p_k.copy_(quantize_dequantize_v210(p_k, q_mode, group_size=gs).to(p_k.dtype))
        p_o = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, r0_only=True, use_amp=False, precollated=pre_fit_old_r0)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_r0"])
        if cal_fit_new:
            p_n = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, r0_only=True, use_amp=False, precollated=pre_fit_new_r0)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_r0"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.52 * m_o["sel_obj"] + 0.48 * m_n["sel_obj"], 5)}

    def _eval_dual_mgvz11_on_fit(sd_cpu: dict[str, torch.Tensor]) -> dict[str, Any]:
        model.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()})
        apply_mgvz11_quant_roundtrip_inplace_v210(model)
        p_o = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, use_amp=False, precollated=pre_fit_old)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_deep"])
        if cal_fit_new:
            p_n = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, use_amp=False, precollated=pre_fit_new)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_deep"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.52 * m_o["sel_obj"] + 0.48 * m_n["sel_obj"], 5)}

    def _eval_dual_inmemory_fast() -> dict[str, Any]:
        p_o = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, use_amp=use_amp, amp_dtype=amp_dtype, precollated=pre_fit_old)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_deep"])
        if cal_fit_new:
            p_n = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, use_amp=use_amp, amp_dtype=amp_dtype, precollated=pre_fit_new)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_deep"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.52 * m_o["sel_obj"] + 0.48 * m_n["sel_obj"], 5)}

    base_dual = _eval_dual_mgvz11_on_fit(base_sd_cpu)
    print(f"[v2.1.0 WarmStart BASE (MGVZ11-Exact on cal_fit)] old={base_dual['old']} | new={base_dual['new']} | joint={base_dual['joint']:.5f}", flush=True)
    model.load_state_dict({k: v.to(device) for k, v in base_sd_cpu.items()})

    # 5. Load Replay + 64-d Quarantine + Difficulty-Aware Pool Construction
    raw_replay: list[dict[str, Any]] = []
    if args.replay_pool is not None and args.replay_pool.is_file():
        max_scan = 420 if args.smoke_test else 10**12
        opener_r = gzip.open if args.replay_pool.name.endswith(".gz") else open
        with opener_r(args.replay_pool, "rt", encoding="utf-8") as rf:
            for orig_i, line in enumerate(rf):
                if orig_i >= max_scan:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = str(r.get("text", "") or "").strip()
                if not txt:
                    continue
                cl = canonicalize_zero_pii_v150(txt)[0]
                sh = text_sha16_v140(cl)
                nk_r = _norm_key(cl)
                vid = str(r.get("video_id") or "").strip()
                if sh in blocked_sha or nk_r in blocked_norm or (vid and vid in blocked_vid):
                    continue
                t_bge_ai = float(r.get("t_ai_bge3", r.get("t_ai_blend", r.get("t_ai_ens", 0.0))))
                t_bge_pr = float(r.get("t_pr_bge3", r.get("t_pr_ens", 0.0)))
                z_v203 = float(r.get("z_v203_pro", t_bge_ai))
                r0_v203 = float(r.get("r0_v203_pro", z_v203))
                t_blend = (0.55 * t_bge_ai + 0.45 * z_v203) if "z_v203_pro" in r else t_bge_ai
                e_idx = int(r.get("_orig_idx", orig_i))
                raw_replay.append({
                    "text": cl,
                    "sha16": sh,
                    "_orig_idx": e_idx,
                    "_emb64_idx": (rep_emb_offset + e_idx) if args.replay_emb64_npy else -1,
                    "y_ai": float(r.get("y_ai", 0.0)),
                    "y_pr": float(r.get("y_pr", 0.0)),
                    "has_ai": float(r.get("has_ai", 1.0)),
                    "has_pr": float(r.get("has_pr", 0.0)),
                    "has_teacher": float(r.get("has_teacher", 1.0)),
                    "teacher_conf": float(r.get("has_teacher", 1.0)),
                    "kd_w": float(r.get("trust_weight", 1.0)),
                    "t_ai_up": t_blend,
                    "t_ai_bge3": t_bge_ai,
                    "t_ai_v203": z_v203,
                    "r0_v203": r0_v203,
                    "t_ai_lg": t_blend,
                    "t_ai_r0": (0.55 * t_bge_ai + 0.45 * r0_v203) if "r0_v203_pro" in r else t_blend,
                    "t_pr_lg": t_bge_pr,
                    "hard_w": 0.0,
                    "dro_iw": 0.0,
                    "hard_neg": 0.0,
                    "hard_fn": 0.0,
                    "trust_neg": 1.0 if (str(r.get("tier", "")) == "T0_DIAMOND_GOLD" and float(r.get("y_ai", 1.0)) <= 0.20) else 0.0,
                    "diff_margin": float(r.get("diff_margin", 0.0)),
                    "tier": str(r.get("tier", "T1")),
                    "regime": _regime_tag(cl),
                    "era5": int(r.get("era5", -1)),
                    "sub4": int(r.get("sub4", -1)),
                })
        if len(raw_replay) > int(args.max_replay_sample) and not args.smoke_test:
            rng.shuffle(raw_replay)
            raw_replay = raw_replay[: int(args.max_replay_sample)]

    replay_clean, quarantine_stats = _quarantine_conflicting_replay_v210(
        raw_replay,
        train_new,
        ultra_emb64_table,
        device,
        cos_thresh=float(args.quarantine_cos),
    )
    print(f"[v2.1.0-Quarantine] {quarantine_stats}", flush=True)

    # Pre-cache authentic `v2.0.4-Pro` / `v2.0.3-Pro` teacher logits across `replay_clean`, `train_new`, & `cal_fit`
    # (NEVER mix unaligned pre-LP student predictions into teacher targets!)
    t_cache_p = args.teacher_score_cache if args.teacher_score_cache is not None else (args.out / "teacher_v20x_cache.npz")
    teacher_map, teacher_cache_stats = _get_or_compute_v20x_teacher_scores(
        [train_new, replay_clean, cal_fit_old, cal_fit_new],
        cache_path=t_cache_p,
        teacher_fp16_master=args.teacher_fp16_master,
        teacher_release_dir=args.teacher_release_dir,
        device=device,
        batch_size=eval_bs,
        use_rust=not bool(args.no_rust_frontend),
    )
    t_cal_old_ai = np.array([teacher_map[str(r["sha16"])][1] for r in cal_fit_old], dtype=np.float32) if cal_fit_old else np.zeros((0,), np.float32)
    teacher_old_fit_audit = _sel_metric_v204(y_fit_old, t_cal_old_ai) if cal_fit_old else {}
    print(f"[v2.1.0-Teacher Audit on cal_fit_old] {teacher_old_fit_audit}", flush=True)

    aux_teacher_cache_stats: dict[str, Any] = {"enabled": False}
    aux_teacher_old_fit_audit: dict[str, Any] = {}
    aux_active = bool(
        args.aux_teacher_fp16_master is not None
        and args.aux_teacher_release_dir is not None
        and args.aux_teacher_fp16_master.is_file()
        and args.aux_teacher_release_dir.is_dir()
    )
    if aux_active:
        aux_c_p = args.aux_teacher_score_cache if args.aux_teacher_score_cache is not None else (args.out / "aux_teacher_v21x_cache.npz")
        aux_map, aux_teacher_cache_stats = _get_or_compute_v210_aux_teacher_scores(
            [train_new, replay_clean, cal_fit_old, cal_fit_new],
            cache_path=aux_c_p,
            aux_fp16_master=args.aux_teacher_fp16_master,
            aux_release_dir=args.aux_teacher_release_dir,
            device=device,
            batch_size=eval_bs,
            use_rust=not bool(args.no_rust_frontend),
        )
        aux_old_ai = np.array([aux_map[str(r["sha16"])][1] for r in cal_fit_old], dtype=np.float32) if cal_fit_old else np.zeros((0,), np.float32)
        aux_teacher_old_fit_audit = _sel_metric_v204(y_fit_old, aux_old_ai) if cal_fit_old else {}
        print(f"[v2.1.1-AuxTeacher Audit on cal_fit_old] {aux_teacher_old_fit_audit}", flush=True)
        w_aux = min(max(float(args.aux_teacher_weight), 0.0), 1.0)
        for sh_k, (r0a, dpa, r0p, dpp) in list(teacher_map.items()):
            if sh_k not in aux_map:
                continue
            ar0a, adpa, ar0p, adpp = aux_map[sh_k]
            teacher_map[sh_k] = (
                (1.0 - w_aux) * r0a + w_aux * ar0a,
                (1.0 - w_aux) * dpa + w_aux * adpa,
                (1.0 - w_aux) * r0p + w_aux * ar0p,
                (1.0 - w_aux) * dpp + w_aux * adpp,
            )

    meg_w = 0.70 if aux_active else 0.55
    n_rep_hard_verified = 0
    if replay_clean:
        rep_hw = float(args.replay_hard_w)
        for r in replay_clean:
            tv_r0_ai, tv_d_ai, _, tv_d_pr = teacher_map[str(r["sha16"])]
            has_bge = r["has_teacher"] > 0.5
            r["t_ai_lg"] = float(meg_w * tv_d_ai + (1.0 - meg_w) * r["t_ai_bge3"]) if has_bge else float(tv_d_ai)
            r["t_ai_r0"] = float(meg_w * tv_r0_ai + (1.0 - meg_w) * r["t_ai_bge3"]) if has_bge else float(tv_r0_ai)
            r["t_pr_lg"] = float(0.60 * tv_d_pr + 0.40 * r["t_pr_lg"]) if has_bge else float(tv_d_pr)
            r["has_teacher"] = 1.0
            ya_bin = 1.0 if float(r.get("y_ai", 0.0)) >= 0.5 else 0.0
            t_agrees = (ya_bin >= 0.5 and tv_d_ai >= 0.0) or (ya_bin < 0.5 and tv_d_ai <= 0.0)
            is_t0_rep = str(r.get("tier", "")) == "T0_DIAMOND_GOLD"
            if rep_hw > 0.0 and float(r.get("has_ai", 1.0)) > 0.5 and (t_agrees or is_t0_rep):
                r["hard_w"] = rep_hw
                r["dro_iw"] = rep_hw
                n_rep_hard_verified += 1
            else:
                r["hard_w"] = 0.0
                r["dro_iw"] = 0.0
            r["teacher_conf"] = 1.0
            p_tv = float(expit(np.clip(tv_d_ai, -12.0, 12.0)))
            r["diff_margin"] = round(0.5 * float(r.get("diff_margin", 0.0)) + 0.5 * abs(ya_bin - p_tv), 5)
    print(f"[v2.1.1-ReplayHardSup] verified={n_rep_hard_verified:,}/{len(replay_clean):,} (hard_w={float(args.replay_hard_w):.2f}, meg_w={meg_w:.2f})", flush=True)

    # Score `train_new` against authentic `v2.0.4-Pro` teacher -> Conflict-Free Targets + Hard Error Pools
    deep_hard_errs, r0_hard_errs, fp_armor_pool, ai_boost_pool = [], [], [], []
    r0_kl_muted, deep_kl_muted = 0, 0
    for r in train_new:
        z0_r, z0_d, _, tv_d_pr = teacher_map[str(r["sha16"])]
        ya = float(r["y_ai"])
        has_a = r["has_ai"] > 0.5
        is_fp_hu = bool(r["hard_neg"] > 0.5)
        is_hi_fp = bool(r.get("is_high_fp_armor", False))
        is_ai_b = bool(r["hard_fn"] > 0.5)

        is_err_d = has_a and ((ya >= 0.70 and z0_d < 0.7) or (ya <= 0.20 and z0_d > -0.7))
        is_err_r = has_a and ((ya >= 0.70 and z0_r < 0.7) or (ya <= 0.20 and z0_r > -0.7))
        has_bge = r["has_teacher"] > 0.5
        t_agrees_bge = has_bge and (abs(float(expit(np.clip(r["t_ai_bge3"], -12, 12))) - ya) <= 0.40)

        if bool(args.unchain_t0_kl) and (is_hi_fp or (ya >= 0.70 and str(r.get("slice_tag", "")) in _REAL_WILD_AI_SLICES_V211)):
            r["t_ai_lg"] = z0_d
            r["has_teacher"] = 0.0
            if is_hi_fp:
                r["_emb64_idx"] = -1
            deep_kl_muted += 1
        elif is_err_d or (is_hi_fp and z0_d > -1.0):
            if t_agrees_bge:
                r["t_ai_lg"] = float(r["t_ai_bge3"])
                r["has_teacher"] = 1.0
            else:
                r["t_ai_lg"] = z0_d
                r["has_teacher"] = 0.0
                deep_kl_muted += 1
        elif has_bge:
            r["t_ai_lg"] = float(meg_w * z0_d + (1.0 - meg_w) * r["t_ai_bge3"])
            r["has_teacher"] = 1.0
        else:
            r["t_ai_lg"] = z0_d
            r["has_teacher"] = 1.0

        if is_err_r or (is_hi_fp and z0_r > -1.0):
            if t_agrees_bge and (not is_hi_fp):
                r["t_ai_r0"] = float(r["t_ai_bge3"])
                r["teacher_conf"] = 1.0
            else:
                r["t_ai_r0"] = z0_r
                r["teacher_conf"] = 0.0
                r0_kl_muted += 1
        elif has_bge:
            r["t_ai_r0"] = float(meg_w * z0_r + (1.0 - meg_w) * r["t_ai_bge3"])
            r["teacher_conf"] = 1.0
        else:
            r["t_ai_r0"] = z0_r
            r["teacher_conf"] = 1.0

        r["t_pr_lg"] = float(0.60 * tv_d_pr + 0.40 * r["t_pr_up"]) if has_bge else float(tv_d_pr)
        r["hard_w"] = 2.1 if (is_err_d and is_hi_fp) else (1.65 if is_err_d else (1.40 if is_hi_fp else float(max(1.15, min(1.5, r["hard_w"])))))
        r["dro_iw"] = 2.4 if (is_err_r and is_hi_fp) else (1.9 if (is_err_r and is_fp_hu) else (1.7 if is_err_r else float(max(1.15, min(1.5, r["dro_iw"])))))

        if is_err_d:
            deep_hard_errs.append(r)
        if is_err_r:
            r0_hard_errs.append(r)
        if is_hi_fp or (is_fp_hu and (z0_r > -1.2 or z0_d > -1.2)):
            fp_armor_pool.append(r)
        if is_ai_b:
            ai_boost_pool.append(r)

    print(
        f"[v2.1.0-HardErrors(Teacher)] Deep missed={len(deep_hard_errs):,}/{len(train_new):,} (muted={deep_kl_muted:,}) | "
        f"R0 missed={len(r0_hard_errs):,}/{len(train_new):,} (muted={r0_kl_muted:,}) | "
        f"fp_armor={len(fp_armor_pool):,} ai_boost={len(ai_boost_pool):,}",
        flush=True,
    )

    guard_pool = [r for r in replay_clean if r["regime"] in ("ZH_short", "Multilingual") or (r["has_pr"] > 0.5 and r["y_pr"] >= 0.5)] or replay_clean or train_new
    replay_eff = replay_clean or train_new
    short_ai_pool = [r for r in (train_new + replay_clean) if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) <= 45]
    if int(args.boost_real_short_ai) > 1:
        real_short_ai = [r for r in train_new if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) <= 45 and str(r.get("slice_tag", "")) in _REAL_WILD_AI_SLICES_V211]
        if real_short_ai:
            short_ai_pool = short_ai_pool + real_short_ai * (int(args.boost_real_short_ai) - 1)
    short_hu_armor_pool = [r for r in (train_new + replay_clean) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) <= 55 and (r["hard_neg"] > 0.5 or r.get("is_high_fp_armor", False))]
    if int(args.boost_prellm_short_hu) > 1:
        prellm_sh = [
            r for r in train_new
            if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) <= 55
            and str(r.get("slice_tag", "")) in (
                "v212_prellm_short_hard_r2",
                "v212_active_prellm_hard_hu_armor",
                "v186_packM_purified_hu",
                "v187_packN_prellm_short_hu",
                "v188_packO_purged_fp_hu_short",
                "v188_db_flipped_ai_to_hu",
                "v190_packQ_p1_detox_hu_short",
                "v215_q3_hu_promo",
            )
        ]
        if prellm_sh:
            short_hu_armor_pool = short_hu_armor_pool + prellm_sh * (int(args.boost_prellm_short_hu) - 1)
    if not short_hu_armor_pool:
        short_hu_armor_pool = [r for r in (train_new + replay_clean) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) <= 55]
    real_wild_ai_pool = [
        r for r in train_new
        if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and str(r.get("slice_tag", "")) in _REAL_WILD_AI_SLICES_V211 and len(r["text"]) <= 120
    ]
    hard_real_hu_armor_pool = [
        r for r in train_new
        if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and bool(r.get("is_high_fp_armor", False))
    ]
    all_tr_rows = train_new + replay_clean
    promo_q2_base = [r for r in all_tr_rows if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and ((r["has_pr"] > 0.5 and r["y_pr"] >= 0.70) or str(r.get("slice_tag", "")) == "v215_q2_script_bot_ai")]
    promo_q2_sb = [r for r in train_new if str(r.get("slice_tag", "")) in ("v215_q2_script_bot_ai", "v215_q2_promo_ai")]
    promo_q2_pool = promo_q2_base + (promo_q2_sb * 2)
    promo_q3_pool = [r for r in all_tr_rows if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and r["has_pr"] > 0.5 and r["y_pr"] >= 0.70]
    promo_q4_pool = [r for r in all_tr_rows if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and r["has_pr"] > 0.5 and r["y_pr"] <= 0.20]
    long_hyb_ai_base = [
        r for r in all_tr_rows
        if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and (
            len(r["text"]) >= 240
            or int(r.get("is_hybrid_mixed", 0)) == 1
            or str(r.get("slice_tag", "")) in _LONG_HYBRID_SLICES_V215
        )
    ]
    long_hyb_ai_real = [
        r for r in train_new
        if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and str(r.get("slice_tag", "")) in ("v215_human_assisted_ai", "v215_hybrid_mixed_ai", "v215_long_ai_300", "v210_long_ai_real")
    ]
    long_hyb_ai_pool = long_hyb_ai_base + (long_hyb_ai_real * 3)
    long_hyb_hu_pool = [
        r for r in all_tr_rows
        if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and (
            len(r["text"]) >= 240
            or int(r.get("has_quoted_ai", 0)) == 1
            or str(r.get("slice_tag", "")) in _LONG_HYBRID_SLICES_V215
        )
    ]
    t2_soft_cursor = _EpochCursor(t2_soft_rows, rng) if t2_soft_rows else None
    print(
        f"[v2.1.5-Pools] short_ai={len(short_ai_pool):,} short_hu={len(short_hu_armor_pool):,} | "
        f"real_wild_ai(<=120c)={len(real_wild_ai_pool):,} hard_real_hu_armor={len(hard_real_hu_armor_pool):,} | "
        f"Q2={len(promo_q2_pool):,} Q3={len(promo_q3_pool):,} Q4={len(promo_q4_pool):,} | "
        f"long_hyb_ai={len(long_hyb_ai_pool):,} long_hyb_hu={len(long_hyb_hu_pool):,} t2_soft={len(t2_soft_rows):,}",
        flush=True,
    )

    def _build_hard_replay_pool(rep_rows: list[dict[str, Any]], new_err_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Balanced 70% replay_clean / 30% train_new hard-margin pool so replay_clean is never starved on refresh."""
        def _top_slice(lst: list[dict[str, Any]], frac: float) -> list[dict[str, Any]]:
            if not lst:
                return []
            sc = sorted(lst, key=lambda x: float(x.get("diff_margin", 0.0)), reverse=True)
            k = max(16, int(round(frac * len(sc))))
            return sc[:k]
        rep_top = _top_slice(rep_rows, 0.22)
        new_top = _top_slice(new_err_rows, 0.35)
        if rep_top and new_top:
            n_rep_tgt = len(rep_top)
            n_new_tgt = max(16, int(round(n_rep_tgt * (0.30 / 0.70))))
            if len(new_top) > n_new_tgt:
                new_top = new_top[:n_new_tgt]
            return rep_top + new_top
        return rep_top or new_top or rep_rows

    hard_replay_pool = _build_hard_replay_pool(replay_eff, deep_hard_errs)
    deep_epoch_cursor = _EpochCursor(train_new, rng)
    r0_epoch_cursor = _EpochCursor(train_new, rng)
    surgical_pool = (fp_armor_pool + deep_hard_errs + ai_boost_pool) or train_new
    r0_surgical_pool = (fp_armor_pool + [r for r in r0_hard_errs if r["hard_neg"] > 0.5] * 2 + r0_hard_errs + ai_boost_pool) or train_new

    def _sample_post_batch(bs_n: int, for_r0: bool = False, for_qat: bool = False) -> list[dict[str, Any]]:
        if for_qat:
            hard_f = max(0.22, float(args.hard_replay_frac))
            surg_f = 0.12
            new_f = min(0.26, float(args.new_batch_frac))
            grd_f = 0.10
            sh_f = min(0.08, float(args.short_pair_frac))
            rw_f = min(0.14, float(args.real_wild_pair_frac)) if (real_wild_ai_pool and hard_real_hu_armor_pool) else 0.0
            t2_f = min(0.08, float(args.t2_soft_frac)) if t2_soft_cursor is not None else 0.0
            pq_f = min(0.08, float(args.promo_quad_frac)) if (promo_q2_pool and promo_q3_pool and promo_q4_pool) else 0.0
            lh_f = min(0.06, float(args.long_hybrid_pair_frac)) if (long_hyb_ai_pool and long_hyb_hu_pool) else 0.0
        else:
            hard_f = float(args.hard_replay_frac)
            surg_f = 0.14 if for_r0 else 0.12
            new_f = float(args.new_batch_frac)
            grd_f = 0.10
            sh_f = float(args.short_pair_frac) if (short_ai_pool and short_hu_armor_pool) else 0.0
            rw_f = float(args.real_wild_pair_frac) if (real_wild_ai_pool and hard_real_hu_armor_pool) else 0.0
            t2_f = float(args.t2_soft_frac) if t2_soft_cursor is not None else 0.0
            pq_f = float(args.promo_quad_frac) if (promo_q2_pool and promo_q3_pool and promo_q4_pool) else 0.0
            lh_f = float(args.long_hybrid_pair_frac) if (long_hyb_ai_pool and long_hyb_hu_pool) else 0.0
        n_t2 = max(0, int(round(bs_n * t2_f))) if t2_f > 0.0 else 0
        n_pq = max(0, int(round(bs_n * pq_f))) if pq_f > 0.0 else 0
        n_pq_q2 = n_pq // 3
        n_pq_q3 = n_pq // 3
        n_pq_q4 = n_pq - n_pq_q2 - n_pq_q3
        n_lh = max(0, int(round(bs_n * lh_f))) if lh_f > 0.0 else 0
        n_lh_ai = n_lh // 2
        n_lh_hu = n_lh - n_lh_ai
        n_rw_pair = max(0, int(round(bs_n * rw_f))) if rw_f > 0.0 else 0
        n_rw_ai = n_rw_pair // 2
        n_rw_hu = n_rw_pair - n_rw_ai
        n_short_pair = max(0, int(round(bs_n * sh_f))) if sh_f > 0.0 else 0
        n_sh_ai = n_short_pair // 2
        n_sh_hu = n_short_pair - n_sh_ai
        extra_spec = n_t2 + n_pq + n_lh + n_rw_pair + n_short_pair
        rem = max(12, bs_n - extra_spec)
        w_sum = max(1e-6, hard_f + surg_f + new_f + grd_f + 0.14)
        n_hard_rep = max(2, int(round(rem * (hard_f / w_sum))))
        n_surg = max(2, int(round(rem * (surg_f / w_sum))))
        n_new = max(4, int(round(rem * (new_f / w_sum))))
        n_grd = max(2, int(round(rem * (grd_f / w_sum))))
        n_rep = max(2, bs_n - extra_spec - n_hard_rep - n_surg - n_new - n_grd)
        s_pool = r0_surgical_pool if for_r0 else surgical_pool
        cur = r0_epoch_cursor if for_r0 else deep_epoch_cursor
        out_b = (
            rng.choices(hard_replay_pool, k=n_hard_rep)
            + rng.choices(s_pool, k=n_surg)
            + cur.next_batch(n_new)
            + rng.choices(replay_eff, k=n_rep)
            + rng.choices(guard_pool, k=n_grd)
        )
        if n_t2 > 0 and t2_soft_cursor is not None:
            out_b.extend(t2_soft_cursor.next_batch(n_t2))
        if n_pq_q2 > 0:
            out_b.extend(rng.choices(promo_q2_pool, k=n_pq_q2))
        if n_pq_q3 > 0:
            out_b.extend(rng.choices(promo_q3_pool, k=n_pq_q3))
        if n_pq_q4 > 0:
            out_b.extend(rng.choices(promo_q4_pool, k=n_pq_q4))
        if n_lh_ai > 0:
            out_b.extend(rng.choices(long_hyb_ai_pool, k=n_lh_ai))
        if n_lh_hu > 0:
            out_b.extend(rng.choices(long_hyb_hu_pool, k=n_lh_hu))
        if n_sh_ai > 0:
            out_b.extend(rng.choices(short_ai_pool, k=n_sh_ai))
        if n_sh_hu > 0:
            out_b.extend(rng.choices(short_hu_armor_pool, k=n_sh_hu))
        if n_rw_ai > 0:
            out_b.extend(rng.choices(real_wild_ai_pool, k=n_rw_ai))
        if n_rw_hu > 0:
            out_b.extend(rng.choices(hard_real_hu_armor_pool, k=n_rw_hu))
        rng.shuffle(out_b)
        return out_b[:bs_n]

    base_sd_gpu = {k: v.to(device) for k, v in base_sd_cpu.items()}
    bs = 64 if args.smoke_test else int(args.batch_size)
    r0_steps = 8 if (args.smoke_test and args.tune_r0 and not r0_reused) else (int(args.r0_steps) if (args.tune_r0 and not r0_reused) else 0)
    lp_steps = 35 if args.smoke_test else int(args.lp_steps)
    p2a_steps = 12 if args.smoke_test else int(args.p2a_steps)
    qat_steps = 8 if args.smoke_test else int(args.qat_steps)

    # -----------------------------------------------------------------------
    # Stage 1: R0-Turbo Hard-Human Armored Tuning + Smooth Top-2% pAUC + APD-v2
    # -----------------------------------------------------------------------
    r0_wise_report: dict[str, Any] = {"tuned": False, "reused": r0_reused}
    if r0_steps > 0:
        r0_base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
        r0_base_ev = _eval_r0_on_fit(r0_base_sd_cpu)
        model.rung0.load_state_dict({k: v.to(device) for k, v in r0_base_sd_cpu.items()})
        print(f"  [Stage1-R0 BASE (MGVZ11-Exact) on cal_fit] old={r0_base_ev['old']} | new={r0_base_ev['new']} | joint={r0_base_ev['joint']:.5f}", flush=True)

        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("rung0."))
        r0_emb64_proj = nn.Linear(32, 64).to(device) if ultra_emb64_table is not None else None
        r0_params = list(model.rung0.parameters()) + (list(r0_emb64_proj.parameters()) if r0_emb64_proj is not None else [])
        opt_r0 = _make_adamw([{"params": r0_params, "lr": float(args.r0_lr), "weight_decay": 0.01}], device)

        best_r0_sd = {k: v.clone() for k, v in r0_base_sd_cpu.items()}
        best_r0_joint = r0_base_ev["joint"]
        r0_qat_start = int(round(0.60 * r0_steps))
        for step in range(1, r0_steps + 1):
            model.train()
            set_v210_qat_mode(model.rung0, step > r0_qat_start)
            warm = min(25, max(1, r0_steps // 10))
            lr_m = (step / warm) if step <= warm else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, r0_steps - warm))))
            for pg in opt_r0.param_groups:
                pg["lr"] = float(args.r0_lr) * lr_m
            bk = _h2d_batch_v180(
                _collate_v210_cpu(
                    _sample_post_batch(bs, for_r0=True), fcache, tokenizer, rng=rng,
                    punct_jitter_prob=0.05, anti_shortcut_prob=float(args.anti_shortcut_aug_prob),
                    need_bpe=False, need_quote_scope=False,
                ),
                device,
            )
            opt_r0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                ro = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                z = ro["logit_ai_r0"].float()
                zp = ro["logit_promo_r0"].float()
                ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                ai_hard_v = ai_v & (~bk["is_soft_t2"])
                hw = ai_v.float() * bk["dro_iw"]
                has_t = (bk["teacher_conf"] > 0.5).float()

                l_bce = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                l_kl = _oneway_gated_kl(z, bk["t_ai_r0"].float(), bk["y_ai"], has_t, bk["is_t0_gold"], bk["hard_neg"], temp=float(args.kl_temp), scale_t2=bool(args.kl_scale_t2))
                l_pauc = _smooth_topk_pauc_loss(z, bk["y_ai"], ai_hard_v, top_frac=0.02, margin=2.1)
                fp_arm_r0 = (bk["hard_neg"] > 0.5) & ai_hard_v & (bk["y_ai"] <= 0.20)
                l_fp_r0 = 0.12 * F.softplus(1.0 + z[fp_arm_r0]).mean() if int(fp_arm_r0.sum().item()) >= 1 else (z.sum() * 0.0)
                l_ceil_r0 = 0.10 * _topk_human_ceiling_loss(z, bk["y_ai"], ai_hard_v, k=4, floor_margin=1.1)
                pr_m_r0 = pr_v.float()
                l_pr_h = (F.binary_cross_entropy_with_logits(zp, bk["y_pr"], reduction="none") * pr_m_r0).sum() / pr_m_r0.sum().clamp_min(1.0)
                l_pr_kl = (F.binary_cross_entropy_with_logits(zp / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_inv = _compute_6stratum_m7_y0_loss(z, bk["y_ai"], ai_hard_v & (bk["dro_iw"] > 0.5), bk["m7_surf"])

                # Defer heads strictly calibrated vs teacher/label
                p_df_a_tgt = ((bk["y_ai"] - torch.sigmoid(z.detach())).abs() * 1.4).clamp(0.02, 0.98)
                p_df_p_tgt = ((bk["y_pr"] - torch.sigmoid(zp.detach())).abs() * 1.4).clamp(0.02, 0.98)
                l_def = 0.25 * F.binary_cross_entropy_with_logits(ro["defer_ai_r0_logit"].float(), p_df_a_tgt) + 0.15 * F.binary_cross_entropy_with_logits(ro["defer_pr_r0_logit"].float(), p_df_p_tgt)

                loss = l_bce + 0.70 * l_kl + float(args.pauc_weight) * l_pauc + l_fp_r0 + l_ceil_r0 + 0.45 * l_pr_h + 0.30 * l_pr_kl + 0.06 * l_inv + l_def
                if float(args.q3_ai_neg_weight) > 0.0:
                    q3_r0 = ai_hard_v & (bk["y_ai"] <= 0.20) & pr_v & (bk["y_pr"] >= 0.70)
                    if int(q3_r0.sum().item()) >= 1:
                        loss = loss + float(args.q3_ai_neg_weight) * F.softplus(1.3 + z[q3_r0].clamp(-6.0, 6.0)).mean()
                if r0_emb64_proj is not None and ultra_emb64_table is not None:
                    e64_r0 = F.normalize(r0_emb64_proj(ro["z_char"][:, :32].float()), p=2, dim=-1)
                    loss = loss + 0.10 * _emb64_align_loss_v210(e64_r0, ultra_emb64_table, bk.get("emb64_idx"))
                if cf_pairs and step % 2 == 0:
                    ch = rng.choices(cf_pairs, k=min(6 if args.smoke_test else 20, len(cf_pairs)))
                    n_cf = len(ch)
                    bk_cf = _h2d_batch_v180(
                        _collate_v210_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, tokenizer, need_bpe=False, need_quote_scope=False, include_meta=False),
                        device,
                    )
                    ro_cf = model.forward_r0(bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"])
                    pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                    loss = loss + 0.24 * (F.softplus(1.9 - (ro_cf["logit_ai_r0"][:n_cf].float() - ro_cf["logit_ai_r0"][n_cf:].float())) * pw).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(r0_params, 1.0)
            opt_r0.step()
            if step == r0_steps or step % max(1, r0_steps // 4) == 0:
                set_v210_qat_mode(model.rung0, False)
                cur_r0_sd = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
                ev_r0 = _eval_r0_on_fit(cur_r0_sd)
                model.rung0.load_state_dict({k: v.to(device) for k, v in cur_r0_sd.items()})
                if ev_r0["joint"] >= best_r0_joint:
                    best_r0_joint = ev_r0["joint"]
                    best_r0_sd = cur_r0_sd
                print(f"  [Stage1-R0 step={step}/{r0_steps} qat={step > r0_qat_start}] loss={loss.item():.4f} old={ev_r0['old']['sel_obj']:.5f} new={ev_r0['new']['sel_obj']:.5f} joint={ev_r0['joint']:.5f}", flush=True)
        set_v210_qat_mode(model.rung0, False)

        # R0 WiSE-FT non-regression gate on cal_fit
        win_r0_sd = {k: v.clone() for k, v in r0_base_sd_cpu.items()}
        win_r0_name = "r0_a0"
        win_r0_joint = r0_base_ev["joint"]
        r0_old_floor = r0_base_ev["old"]["sel_obj"] - 0.0020
        for a_r0 in (0.0, 0.25, 0.50, 0.70, 0.85, 1.0):
            cand = {k: (a_r0 * best_r0_sd[k] + (1.0 - a_r0) * r0_base_sd_cpu[k] if best_r0_sd[k].is_floating_point() else r0_base_sd_cpu[k].clone()) for k in r0_base_sd_cpu}
            ev_c = _eval_r0_on_fit(cand)
            if ev_c["old"]["sel_obj"] >= r0_old_floor and ev_c["joint"] >= win_r0_joint:
                win_r0_joint = ev_c["joint"]
                win_r0_name = f"r0_a{int(round(a_r0 * 100))}"
                win_r0_sd = cand
        model.rung0.load_state_dict({k: v.to(device) for k, v in win_r0_sd.items()})
        r0_wise_report = {"tuned": True, "reused": False, "winner": win_r0_name, "base_joint": r0_base_ev["joint"], "winner_joint": win_r0_joint}
        print(f"  [Stage1-R0 WINNER] {win_r0_name} | joint={r0_base_ev['joint']:.5f} -> {win_r0_joint:.5f}", flush=True)

        # Refit `apd_exit_head` strictly on tuned R0 outputs
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("apd_exit_head."))
        model.rung0.eval()
        opt_apd = _make_adamw([{"params": list(model.apd_exit_head.parameters()), "lr": 1.2e-3, "weight_decay": 1e-3}], device)
        apd_steps = 8 if args.smoke_test else 90
        for _ in range(apd_steps):
            bk = _h2d_batch_v180(_collate_v210_cpu(_sample_post_batch(bs, for_r0=True), fcache, tokenizer, need_bpe=False, need_quote_scope=False), device)
            opt_apd.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                ro = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                sup_norm = bk["cf"][:, R0_STRUCT_DIM_V140 - 1].to(ro["z_char"].dtype)
                apd_lg = model.apd_exit_head(ro["z_char"][:, :32].detach(), ro["logit_ai_r0"].detach(), sup_norm, bk["m7_surf"], bk["m6_ph"])
                y_safe = (bk["y_ai"] <= 0.15).float()
                w_as = ((bk["has_ai"] > 0.5) & ((bk["y_ai"] <= 0.15) | (bk["y_ai"] >= 0.70))).float()
                l_apd = (F.binary_cross_entropy_with_logits(apd_lg, y_safe, reduction="none") * w_as).sum() / w_as.sum().clamp_min(1.0)
            l_apd.backward()
            opt_apd.step()

        if args.save_r0_ckpt is not None:
            args.save_r0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "rung0": {k: v.detach().cpu().clone() for k, v in model.rung0.state_dict().items()},
                "apd_exit_head": {k: v.detach().cpu().clone() for k, v in model.apd_exit_head.state_dict().items()},
            }, args.save_r0_ckpt)
            print(f"  [Stage1-R0] Saved shared R0+APD -> {args.save_r0_ckpt}", flush=True)

        for k, v in model.state_dict().items():
            if k.startswith(("rung0.", "apd_exit_head.")):
                base_sd_cpu[k] = v.detach().float().cpu().clone()
                base_sd_gpu[k] = v.detach().float().clone()
        del r0_emb64_proj

    # -----------------------------------------------------------------------
    # Stage 2-LP: Full Readout/Coda/Head LP-FT Alignment on Frozen Blocks (`coda_*` + `t1_*` + `heads`)
    # -----------------------------------------------------------------------
    fresh_set = set(ws_rep.get("fresh_init_keys", []))
    frozen_prefixes_lp = ("rung0.", "apd_exit_head.", "long_agg.", "adaptive_fusion.", "blocks.", "word_emb_", "rtd_pos_emb", "rtd_emb_ln.")
    lp_fresh_prefixes = ("t1_ai_head.", "t1_r0_alpha_raw", "t1_pr_head.", "skip_gate_", "ln_skip_ai.", "head_emb64.")
    lp_readout_prefixes = (
        "coda_shared.", "coda_ai_priv.", "coda_pr_priv.", "emb_norm_sh.", "emb_norm_ai.", "emb_norm_pr.",
        "ai_head.", "promo_head.", "promo_sub4_head.", "cbm_ai_", "cbm_pr_", "b2b_hopfield.",
        "pr_attr_attn.", "h_tok_norm.", "h_tok_norm_t1.", "rtd_sidecar_gate",
    )
    lp_fresh_ps, lp_readout_ps = [], []
    for pname, p in model.named_parameters():
        if pname.startswith(frozen_prefixes_lp):
            p.requires_grad_(False)
        elif (pname in fresh_set) or pname.startswith(lp_fresh_prefixes):
            p.requires_grad_(True)
            lp_fresh_ps.append(p)
        elif pname.startswith(lp_readout_prefixes):
            p.requires_grad_(True)
            lp_readout_ps.append(p)
        else:
            p.requires_grad_(False)
    lp_params = lp_fresh_ps + lp_readout_ps
    lp_dual = base_dual
    if lp_steps > 0 and lp_params:
        lp_groups = []
        if lp_fresh_ps:
            lp_groups.append({"params": lp_fresh_ps, "lr": 1.5e-3, "base_lr": 1.5e-3, "weight_decay": 0.01})
        if lp_readout_ps:
            lp_groups.append({"params": lp_readout_ps, "lr": 1.8e-4, "base_lr": 1.8e-4, "weight_decay": 0.01})
        lp_anchor_sd = {
            k: v for k, v in base_sd_gpu.items()
            if (k not in fresh_set) and not k.startswith(lp_fresh_prefixes)
        }
        opt_lp = _make_adamw(lp_groups, device)
        print(
            f"  [Stage2-LP] Head+Coda alignment steps={lp_steps} | "
            f"fresh={sum(p.numel() for p in lp_fresh_ps):,} readout={sum(p.numel() for p in lp_readout_ps):,}",
            flush=True,
        )
        for step in range(1, lp_steps + 1):
            model.train()
            model.rung0.eval()
            warm_l = min(15, max(1, lp_steps // 8))
            lr_l = (step / warm_l) if step <= warm_l else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - warm_l) / max(1, lp_steps - warm_l))))
            for pg in opt_lp.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_l
            bk = _h2d_batch_v180(
                _collate_v210_cpu(_sample_post_batch(bs, for_r0=False), fcache, tokenizer, rng=rng, punct_jitter_prob=0.02, need_quote_scope=model.use_quote_scope),
                device,
            )
            opt_lp.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                od = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    len_norm=bk["len_norm"], bytefb_ratio=bk["bytefb_ratio"], vocab_cov_ratio=bk["vocab_cov_ratio"],
                    r0_drop_p=0.25, charlm_drop_p=0.10, return_emb64=True,
                )
                z_deep = od["logit_ai_deep"].float()
                z_t1 = od["logit_ai_t1"].float()
                zp_deep = od["logit_promo_deep"].float()
                zp_t1 = od["logit_pr_t1"].float()
                ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                hw = ai_v.float() * bk["hard_w"]
                has_t = (bk["has_teacher"] > 0.5).float()
                is_t0 = bk["is_t0_gold"]

                l_ai_lp = (
                    (F.binary_cross_entropy_with_logits(z_deep, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                    + 0.65 * _oneway_gated_kl(z_deep, bk["t_ai_lg"].float(), bk["y_ai"], has_t, is_t0, bk["hard_neg"], temp=float(args.kl_temp), scale_t2=bool(args.kl_scale_t2))
                    + (F.binary_cross_entropy_with_logits(z_t1, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                    + 0.65 * _oneway_gated_kl(z_t1, bk["t_ai_lg"].float(), bk["y_ai"], has_t, is_t0, bk["hard_neg"], temp=float(args.kl_temp), scale_t2=bool(args.kl_scale_t2))
                    + 0.50 * F.smooth_l1_loss(z_t1.clamp(-7.0, 7.0), z_deep.detach().clamp(-7.0, 7.0))
                    + 0.35 * F.binary_cross_entropy_with_logits(z_t1 / 1.5, torch.sigmoid(z_deep.detach() / 1.5))
                )
                pr_m = pr_v.float()
                l_pr_lp = (
                    (F.binary_cross_entropy_with_logits(zp_deep, bk["y_pr"], reduction="none") * pr_m).sum() / pr_m.sum().clamp_min(1.0)
                    + 0.55 * (F.binary_cross_entropy_with_logits(zp_deep / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                    + (F.binary_cross_entropy_with_logits(zp_t1, bk["y_pr"], reduction="none") * pr_m).sum() / pr_m.sum().clamp_min(1.0)
                    + 0.55 * (F.binary_cross_entropy_with_logits(zp_t1 / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                    + 0.40 * F.smooth_l1_loss(zp_t1.clamp(-7.0, 7.0), zp_deep.detach().clamp(-7.0, 7.0))
                    + 0.30 * F.binary_cross_entropy_with_logits(zp_t1 / 1.5, torch.sigmoid(zp_deep.detach() / 1.5))
                )
                loss_lp = l_ai_lp + 0.80 * l_pr_lp + 0.10 * _smooth_topk_pauc_loss(z_deep, bk["y_ai"], ai_v & (~bk["is_soft_t2"]), top_frac=0.02, margin=2.2)
                if float(args.l2sp_weight) > 0.0:
                    loss_lp = loss_lp + 0.005 * _compute_l2_sp_loss_v210(model, lp_anchor_sd)
                if ("emb64" in od) and ultra_emb64_table is not None:
                    loss_lp = loss_lp + 0.25 * _emb64_align_loss_v210(od["emb64"], ultra_emb64_table, bk.get("emb64_idx"))
            loss_lp.backward()
            torch.nn.utils.clip_grad_norm_(lp_params, 1.0)
            opt_lp.step()
        stage2_lp_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        lp_dual = _eval_dual_mgvz11_on_fit(stage2_lp_sd)
        model.load_state_dict({k: v.to(device) for k, v in stage2_lp_sd.items()})
        print(f"  [Stage2-LP MGVZ11-Exact on cal_fit] old={lp_dual['old']} | new={lp_dual['new']} | joint={lp_dual['joint']:.5f}", flush=True)
    else:
        stage2_lp_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    base_sd_gpu = {k: v.to(device) for k, v in stage2_lp_sd.items()}

    # -----------------------------------------------------------------------
    # Stage 2a: Full-Layer Deep + `L4` Meso-Exit + `SkipReadout` Joint Distillation
    # -----------------------------------------------------------------------
    frozen_prefixes_2a = ("rung0.", "apd_exit_head.", "long_agg.titan_", "adaptive_fusion.")
    opt_groups_2a: list[dict[str, Any]] = []
    block_buckets: dict[int, list[nn.Parameter]] = {}
    emb_ps, t1_ps, head_ps = [], [], []
    n_blk = model.num_layers
    for pname, p in model.named_parameters():
        if pname.startswith(frozen_prefixes_2a):
            p.requires_grad_(False)
        elif pname.startswith(("word_emb_a.", "word_emb_p.", "rtd_pos_emb", "rtd_emb_ln.")):
            p.requires_grad_(True)
            emb_ps.append(p)
        elif pname.startswith(("t1_ai_head.", "t1_r0_alpha_raw", "t1_pr_head.")):
            p.requires_grad_(True)
            t1_ps.append(p)
        elif pname.startswith("blocks."):
            p.requires_grad_(True)
            li = int(pname.split(".")[1])
            d_top = max(0, (n_blk - 1) - li)
            block_buckets.setdefault(d_top, []).append(p)
        else:
            p.requires_grad_(True)
            head_ps.append(p)

    if t1_ps:
        opt_groups_2a.append({"params": t1_ps, "lr": float(args.lr) * 2.0, "lr_mult": 2.0, "weight_decay": 0.01})
    if head_ps:
        opt_groups_2a.append({"params": head_ps, "lr": float(args.lr), "lr_mult": 1.0, "weight_decay": 0.01})
    if emb_ps:
        opt_groups_2a.append({"params": emb_ps, "lr": float(args.lr) * 0.25, "lr_mult": 0.25, "weight_decay": 0.005})
    for d_top in sorted(block_buckets.keys()):
        mult = max(float(args.min_block_lr_mult), 0.65 * (0.90 ** d_top))
        opt_groups_2a.append({"params": block_buckets[d_top], "lr": float(args.lr) * mult, "lr_mult": mult, "weight_decay": 0.01})
    opt2a = _make_adamw(opt_groups_2a, device)
    trainable_2a = [p for p in model.parameters() if p.requires_grad]
    print(f"  [Stage2a] ALL {n_blk} blocks + word_emb_a UNFROZEN | trainable={sum(p.numel() for p in trainable_2a):,}", flush=True)

    hu_splice_pool = [r for r in (train_new + replay_clean[:3000]) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) >= 36] or train_new
    ai_splice_pool = [r for r in (train_new + replay_clean[:3000]) if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) >= 36] or train_new
    long_hu_pool = [r for r in (train_new + replay_clean[:8000]) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) >= 220] or hu_splice_pool
    long_ai_pool = [r for r in (train_new + replay_clean[:8000]) if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) >= 220] or ai_splice_pool

    def _task_loss_v210(od: dict[str, Any], bk: dict[str, torch.Tensor], in_qat: bool = False) -> torch.Tensor:
        z_deep = od["logit_ai_deep"].float()
        z_t1 = od["logit_ai_t1"].float()
        zp_deep = od["logit_promo_deep"].float()
        zp_t1 = od["logit_pr_t1"].float()
        ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
        ai_hard_v = ai_v & (~bk["is_soft_t2"])
        hw = ai_v.float() * bk["hard_w"]
        has_t = (bk["has_teacher"] > 0.5).float()
        is_t0 = bk["is_t0_gold"]

        # Deep Final head: BCE (includes T2 soft targets) + One-Way Confidence-Gated KL + Huber + Smooth Top-2% pAUC (hard only)
        l_bce_f = (F.binary_cross_entropy_with_logits(z_deep, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
        l_kl_f = _oneway_gated_kl(z_deep, bk["t_ai_lg"].float(), bk["y_ai"], has_t, is_t0, bk["hard_neg"], temp=float(args.kl_temp), scale_t2=bool(args.kl_scale_t2))
        l_hub_f = (F.smooth_l1_loss(z_deep.clamp(-7.0, 7.0), bk["t_ai_lg"].clamp(-7.0, 7.0), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)

        # Tier-1 Meso-Exit head + Online Consistency + SmoothL1 Logit Alignment
        l_bce_t1 = (F.binary_cross_entropy_with_logits(z_t1, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
        l_kl_t1 = _oneway_gated_kl(z_t1, bk["t_ai_lg"].float(), bk["y_ai"], has_t, is_t0, bk["hard_neg"], temp=float(args.kl_temp), scale_t2=bool(args.kl_scale_t2))
        l_self_t1 = F.binary_cross_entropy_with_logits(z_t1 / 1.5, torch.sigmoid(z_deep.detach() / 1.5))
        l_hub_t1 = F.smooth_l1_loss(z_t1.clamp(-7.0, 7.0), z_deep.detach().clamp(-7.0, 7.0))

        # Strictly isolated Promo head (Deep + T1; use all labeled `pr_v` including replay_clean!)
        pr_m = pr_v.float()
        l_pr_h = (F.binary_cross_entropy_with_logits(zp_deep, bk["y_pr"], reduction="none") * pr_m).sum() / pr_m.sum().clamp_min(1.0)
        l_pr_kl = (F.binary_cross_entropy_with_logits(zp_deep / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
        l_pr_t1 = (F.binary_cross_entropy_with_logits(zp_t1, bk["y_pr"], reduction="none") * pr_m).sum() / pr_m.sum().clamp_min(1.0)

        l_inv = _compute_6stratum_m7_y0_loss(z_deep, bk["y_ai"], ai_hard_v & (bk["hard_w"] > 0.5), bk["m7_surf"])

        pr_mult = float(args.promo_loss_mult)
        loss = (
            l_bce_f
            + float(args.anchor_kl_weight) * l_kl_f
            + 0.08 * l_hub_f
            + 0.55 * (0.55 * l_bce_t1 + 0.45 * l_kl_t1)
            + 0.25 * l_hub_t1
            + 0.20 * l_self_t1
            + pr_mult * (0.45 * l_pr_h + 0.35 * l_pr_kl + 0.20 * l_pr_t1)
            + 0.06 * l_inv
        )

        # Ultra 64-d Cosine + Pairwise RKD Manifold Loss (`head_emb64`, 0 deploy bytes)
        if (not in_qat) and ("emb64" in od) and ultra_emb64_table is not None:
            loss = loss + float(args.ultra_feat_weight) * _emb64_align_loss_v210(od["emb64"], ultra_emb64_table, bk.get("emb64_idx"))

        # Smooth Top-K pAUC over hard-binary `ai_hard_v` + Hard-Tail Short/Wild/Long-Hybrid pAUC + Quadratic FP-Spike Barriers
        l_pauc_all = _smooth_topk_pauc_loss(
            z_deep, bk["y_ai"], ai_hard_v,
            top_frac=float(args.pauc_top_frac), margin=2.4, pos_hard_frac=float(args.pauc_pos_hard_frac),
        )
        l_pauc_t1 = _smooth_topk_pauc_loss(
            z_t1, bk["y_ai"], ai_hard_v,
            top_frac=max(0.02, float(args.pauc_top_frac)), margin=2.1, pos_hard_frac=float(args.pauc_pos_hard_frac),
        )
        loss = loss + float(args.pauc_weight) * l_pauc_all + (0.55 * float(args.pauc_weight)) * l_pauc_t1

        if float(args.short_pauc_weight) > 0.0 and "char_len" in bk:
            short_v = ai_hard_v & (bk["char_len"] <= 48.0)
            l_pauc_sh = _smooth_topk_pauc_loss(z_deep, bk["y_ai"], short_v, top_frac=0.05, margin=2.3, pos_hard_frac=0.65)
            l_pauc_sh_t1 = _smooth_topk_pauc_loss(z_t1, bk["y_ai"], short_v, top_frac=0.05, margin=2.0, pos_hard_frac=0.65)
            loss = loss + float(args.short_pauc_weight) * (l_pauc_sh + 0.45 * l_pauc_sh_t1)
        if float(args.real_wild_pair_frac) > 0.0 and "is_real_wild_ai" in bk and "is_hi_fp" in bk:
            rw_v = ai_hard_v & ((bk["is_real_wild_ai"] > 0.5) | (bk["is_hi_fp"] > 0.5))
            l_pauc_rw = _smooth_topk_pauc_loss(z_deep, bk["y_ai"], rw_v, top_frac=0.06, margin=2.6, pos_hard_frac=0.50)
            l_pauc_rw_t1 = _smooth_topk_pauc_loss(z_t1, bk["y_ai"], rw_v, top_frac=0.06, margin=2.2, pos_hard_frac=0.50)
            loss = loss + 0.24 * (l_pauc_rw + 0.45 * l_pauc_rw_t1)
        if float(args.long_hybrid_pair_frac) > 0.0 and "is_long_hyb" in bk:
            lh_v = ai_hard_v & (bk["is_long_hyb"] > 0.5)
            l_pauc_lh = _smooth_topk_pauc_loss(z_deep, bk["y_ai"], lh_v, top_frac=0.08, margin=2.4, pos_hard_frac=0.65)
            l_pauc_lh_t1 = _smooth_topk_pauc_loss(z_t1, bk["y_ai"], lh_v, top_frac=0.08, margin=2.1, pos_hard_frac=0.65)
            loss = loss + 0.22 * (l_pauc_lh + 0.45 * l_pauc_lh_t1)
        if float(args.promo_quad_frac) > 0.0:
            l_pauc_pr = _smooth_topk_pauc_loss(zp_deep, bk["y_pr"], pr_v, top_frac=0.05, margin=2.2, pos_hard_frac=0.70)
            q4_m = pr_v & (bk["y_pr"] <= 0.20)
            l_q4_pr = F.relu(zp_deep[q4_m].clamp(max=12.0) + 0.6).pow(2).mean() if int(q4_m.sum().item()) >= 1 else (zp_deep.sum() * 0.0)
            loss = loss + pr_mult * (0.18 * l_pauc_pr + 0.14 * l_q4_pr)
        if float(args.q3_ai_neg_weight) > 0.0:
            q3_m = ai_hard_v & (bk["y_ai"] <= 0.20) & pr_v & (bk["y_pr"] >= 0.70)
            if int(q3_m.sum().item()) >= 1:
                q3w = float(args.q3_ai_neg_weight)
                loss = (
                    loss
                    + q3w * F.softplus(1.35 + z_deep[q3_m].clamp(-6.0, 6.0)).mean()
                    + (0.50 * q3w) * F.softplus(1.20 + z_t1[q3_m].clamp(-6.0, 6.0)).mean()
                )
        if float(args.q2_vs_q3_pauc_weight) > 0.0 and "is_script_bot" in bk:
            q23_v = ai_hard_v & ((bk["is_script_bot"] > 0.5) | ((bk["y_ai"] <= 0.20) & pr_v & (bk["y_pr"] >= 0.70)))
            q23w = float(args.q2_vs_q3_pauc_weight)
            loss = (
                loss
                + q23w * _smooth_topk_pauc_loss(z_deep, bk["y_ai"], q23_v, top_frac=0.10, margin=2.2, pos_hard_frac=0.70)
                + (0.45 * q23w) * _smooth_topk_pauc_loss(z_t1, bk["y_ai"], q23_v, top_frac=0.10, margin=2.0, pos_hard_frac=0.70)
            )

        if float(args.quad_neg_weight) > 0.0:
            qnw = float(args.quad_neg_weight)
            loss = (
                loss
                + qnw * _quad_neg_barrier_loss(z_deep, bk["y_ai"], ai_hard_v, top_k=6, margin=0.6)
                + (0.60 * qnw) * _quad_neg_barrier_loss(z_t1, bk["y_ai"], ai_hard_v, top_k=6, margin=0.5)
            )
        if float(args.r0_disagree_weight) > 0.0 and "logit_ai_r0" in od:
            rdw = float(args.r0_disagree_weight)
            loss = (
                loss
                + rdw * _r0_human_disagreement_barrier(z_deep, od["logit_ai_r0"].float(), bk["y_ai"], ai_hard_v, r0_safe_thresh=-1.0, margin=0.4)
                + (0.50 * rdw) * _r0_human_disagreement_barrier(z_t1, od["logit_ai_r0"].float(), bk["y_ai"], ai_hard_v, r0_safe_thresh=-1.0, margin=0.3)
            )

        new_mask = (bk["hard_w"] > 0.5) & ai_hard_v
        new_pos = new_mask & (bk["y_ai"] >= 0.70)
        new_neg = new_mask & (bk["y_ai"] <= 0.20)
        if int(new_pos.sum().item()) >= 2 and int(new_neg.sum().item()) >= 2:
            if float(args.hard_err_margin_weight) > 0.0:
                loss = loss + float(args.hard_err_margin_weight) * F.softplus(1.6 + z_deep[new_neg].unsqueeze(1) - z_deep[new_pos].unsqueeze(0)).mean()
        fp_arm_m = (bk["hard_neg"] > 0.5) & ai_hard_v & (bk["y_ai"] <= 0.20)
        if int(fp_arm_m.sum().item()) >= 1:
            loss = loss + 0.14 * F.softplus(1.2 + z_deep[fp_arm_m]).mean()
            if float(args.quad_neg_weight) > 0.0:
                loss = loss + (0.65 * float(args.quad_neg_weight)) * F.relu(z_deep[fp_arm_m].clamp(max=12.0) + 0.5).pow(2).mean()
        hi_fp_m = (bk["is_hi_fp"] > 0.5) & ai_hard_v & (bk["y_ai"] <= 0.20) if "is_hi_fp" in bk else torch.zeros_like(ai_hard_v)
        if int(hi_fp_m.sum().item()) >= 1:
            loss = loss + 0.18 * F.softplus(1.5 + z_deep[hi_fp_m]).mean() + 0.10 * F.softplus(1.3 + z_t1[hi_fp_m]).mean()
            if float(args.quad_neg_weight) > 0.0:
                loss = loss + (0.85 * float(args.quad_neg_weight)) * F.relu(z_deep[hi_fp_m].clamp(max=12.0) + 0.7).pow(2).mean()
        ai_camo_m = (bk["hard_fn"] > 0.5) & ai_hard_v & (bk["y_ai"] >= 0.70)
        if int(ai_camo_m.sum().item()) >= 1:
            loss = loss + 0.14 * F.softplus(0.9 - z_deep[ai_camo_m]).mean()
        if bool(args.unchain_t0_kl) and "is_real_wild_ai" in bk:
            rw_ai_m = (bk["is_real_wild_ai"] > 0.5) & ai_hard_v & (bk["y_ai"] >= 0.70)
            if int(rw_ai_m.sum().item()) >= 1:
                loss = loss + 0.22 * F.softplus(1.3 - z_deep[rw_ai_m]).mean() + 0.10 * F.softplus(1.1 - z_t1[rw_ai_m]).mean()
        loss = (
            loss
            + 0.12 * _topk_human_ceiling_loss(z_deep, bk["y_ai"], ai_hard_v, k=4, floor_margin=1.2)
            + 0.10 * _topk_human_ceiling_loss(z_t1, bk["y_ai"], ai_hard_v, k=4, floor_margin=1.1)
        )

        if (not in_qat) and float(args.l2sp_weight) > 0.0:
            loss = loss + float(args.l2sp_weight) * _compute_l2_sp_loss_v210(model, base_sd_gpu)
        return loss

    best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_p2a_joint = -1e9
    p2a_ema_sd: dict[str, torch.Tensor] | None = None
    p2a_ema_start = max(1, p2a_steps // 3)
    p2a_ema_d = 0.90 if args.smoke_test else 0.984
    p2a_eval_every = max(1, p2a_steps // (4 if args.smoke_test else 10))
    refresh_steps = {max(2, p2a_steps // 3), max(3, (2 * p2a_steps) // 3)} if p2a_steps >= 6 else set()
    for step in range(1, p2a_steps + 1):
        model.train()
        model.rung0.eval()
        warm = min(80, max(4, p2a_steps // 10))
        lr_m = (step / warm) if step <= warm else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, p2a_steps - warm))))
        for pg in opt2a.param_groups:
            pg["lr"] = float(args.lr) * float(pg["lr_mult"]) * lr_m
        batch_rows_2a = _sample_post_batch(bs, for_r0=False)
        bk = _h2d_batch_v180(
            _collate_v210_cpu(
                batch_rows_2a, fcache, tokenizer, rng=rng,
                punct_jitter_prob=0.05, anti_shortcut_prob=float(args.anti_shortcut_aug_prob),
                need_quote_scope=model.use_quote_scope,
            ),
            device,
        )
        opt2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                len_norm=bk["len_norm"], bytefb_ratio=bk["bytefb_ratio"], vocab_cov_ratio=bk["vocab_cov_ratio"],
                r0_drop_p=0.50, charlm_drop_p=0.20, return_emb64=True,
            )
            loss = _task_loss_v210(od, bk, in_qat=False)
            if float(args.cons_weight) > 0.0 and step % 2 == 1:
                c_k = min(6 if args.smoke_test else 16, len(batch_rows_2a))
                c_orig, c_pert = [], []
                for cr in rng.sample(batch_rows_2a, c_k):
                    ot = str(cr.get("text", ""))
                    pt = _apply_anti_shortcut_aug_v215(ot, rng, force_change=True)
                    if pt != ot:
                        c_orig.append({"text": ot})
                        c_pert.append({"text": pt})
                if len(c_orig) >= 2:
                    nc = len(c_orig)
                    bk_cs = _h2d_batch_v180(
                        _collate_v210_cpu(c_orig + c_pert, fcache, tokenizer, need_quote_scope=model.use_quote_scope, include_meta=False),
                        device,
                    )
                    od_cs = model(
                        bk_cs["ids"], bk_cs["msk"], bk_cs["st"], bk_cs["eg"], bk_cs["loc"],
                        bk_cs["c1"], bk_cs["c2"], bk_cs["c3"], bk_cs["cm"], bk_cs["cf"],
                        bk_cs["sup"], bk_cs["qsc"], bk_cs["m6_ph"], bk_cs["m7_surf"], bk_cs["m7_uisr"],
                        len_norm=bk_cs["len_norm"], bytefb_ratio=bk_cs["bytefb_ratio"], vocab_cov_ratio=bk_cs["vocab_cov_ratio"],
                        return_emb64=False,
                    )
                    zo_d, zp_d = od_cs["logit_ai_deep"][:nc].float().clamp(-8.0, 8.0), od_cs["logit_ai_deep"][nc:].float().clamp(-8.0, 8.0)
                    zo_t, zp_t = od_cs["logit_ai_t1"][:nc].float().clamp(-8.0, 8.0), od_cs["logit_ai_t1"][nc:].float().clamp(-8.0, 8.0)
                    zo_p, zp_p = od_cs["logit_promo_deep"][:nc].float().clamp(-8.0, 8.0), od_cs["logit_promo_deep"][nc:].float().clamp(-8.0, 8.0)
                    l_cons_d = 0.5 * F.smooth_l1_loss(zp_d, zo_d.detach()) + 0.5 * F.smooth_l1_loss(zo_d, zp_d.detach())
                    l_cons_t = 0.5 * F.smooth_l1_loss(zp_t, zo_t.detach()) + 0.5 * F.smooth_l1_loss(zo_t, zp_t.detach())
                    l_cons_p = 0.5 * F.smooth_l1_loss(zp_p, zo_p.detach()) + 0.5 * F.smooth_l1_loss(zo_p, zp_p.detach())
                    loss = loss + float(args.cons_weight) * (l_cons_d + 0.50 * l_cons_t + 0.25 * l_cons_p)
            if cf_pairs and step % 2 == 0:
                ch = rng.choices(cf_pairs, k=min(6 if args.smoke_test else 16, len(cf_pairs)))
                n_cf = len(ch)
                bk_cf = _h2d_batch_v180(
                    _collate_v210_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, tokenizer, need_quote_scope=model.use_quote_scope, include_meta=False),
                    device,
                )
                od_cf = model(
                    bk_cf["ids"], bk_cf["msk"], bk_cf["st"], bk_cf["eg"], bk_cf["loc"],
                    bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"],
                    bk_cf["sup"], bk_cf["qsc"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"],
                    len_norm=bk_cf["len_norm"], bytefb_ratio=bk_cf["bytefb_ratio"], vocab_cov_ratio=bk_cf["vocab_cov_ratio"],
                    return_emb64=False,
                )
                pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                l_cf_d = (F.softplus(1.9 - (od_cf["logit_ai_deep"][:n_cf].float() - od_cf["logit_ai_deep"][n_cf:].float())) * pw).mean()
                l_cf_t1 = (F.softplus(1.7 - (od_cf["logit_ai_t1"][:n_cf].float() - od_cf["logit_ai_t1"][n_cf:].float())) * pw).mean()
                loss = loss + 0.22 * l_cf_d + 0.08 * l_cf_t1

            long_step_mod = 2 if float(args.long_hybrid_pair_frac) > 0.0 else 3
            if step % long_step_mod == 0 and hu_splice_pool and ai_splice_pool:
                real_l_ai = long_hyb_ai_real if long_hyb_ai_real else long_ai_pool
                docs_l = list(rng.choices(long_hu_pool, k=2)) + list(rng.choices(real_l_ai, k=2))
                h1, h2 = rng.choice(hu_splice_pool)["text"], rng.choice(hu_splice_pool)["text"]
                a1 = rng.choice(ai_splice_pool)["text"]
                docs_l.append({"text": f"{h1}\n{a1}\n{h2}", "y_ai": 1.0, "y_pr": 0.0, "has_pr": 0.0})
                docs_l.append({"text": f"{h1}\n“{a1[:90]}”\n笑死这说的啥玩意，{h2}", "y_ai": 0.0, "y_pr": 0.0, "has_pr": 0.0})
                c_txts, c_metas, doc_slices, doc_ya, doc_yp, doc_hpr = [], [], [], [], [], []
                for dr in docs_l:
                    cks = plan_long_chunks_v11(canonicalize_zero_pii_v150(dr["text"])[0], max_chunks=4)
                    st_i = len(c_txts)
                    for ck in cks:
                        c_txts.append({"text": ck["text"]}); c_metas.append(ck["chunk_meta"])
                    doc_slices.append((st_i, len(c_txts)))
                    doc_ya.append(float(dr.get("y_ai", 0.0)))
                    doc_yp.append(float(dr.get("y_pr", 0.0)))
                    doc_hpr.append(float(dr.get("has_pr", 0.0)))
                if c_txts:
                    bk_c = _h2d_batch_v180(
                        _collate_v210_cpu(c_txts, fcache, tokenizer, need_quote_scope=model.use_quote_scope, include_meta=False),
                        device,
                    )
                    od_c = model(
                        bk_c["ids"], bk_c["msk"], bk_c["st"], bk_c["eg"], bk_c["loc"],
                        bk_c["c1"], bk_c["c2"], bk_c["c3"], bk_c["cm"], bk_c["cf"],
                        bk_c["sup"], bk_c["qsc"], bk_c["m6_ph"], bk_c["m7_surf"], bk_c["m7_uisr"],
                        len_norm=bk_c["len_norm"], bytefb_ratio=bk_c["bytefb_ratio"], vocab_cov_ratio=bk_c["vocab_cov_ratio"],
                        return_emb64=False,
                    )
                    max_c = max(e - s for s, e in doc_slices)
                    nd = len(doc_slices)
                    cea = torch.zeros((nd, max_c, AI_END_V130), device=device, dtype=od_c["emb_ai"].dtype)
                    cep = torch.zeros((nd, max_c, PR_EMB_DIM_V130), device=device, dtype=od_c["emb_pr"].dtype)
                    cla = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_ai_deep"].dtype)
                    clp = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_promo_deep"].dtype)
                    cmt = torch.zeros((nd, max_c, CHUNK_META_DIM_V11), device=device, dtype=torch.float32)
                    cvl = torch.zeros((nd, max_c), device=device, dtype=torch.float32)
                    for di, (s0, e0) in enumerate(doc_slices):
                        nc = e0 - s0
                        cea[di, :nc], cep[di, :nc] = od_c["emb_ai"][s0:e0], od_c["emb_pr"][s0:e0]
                        cla[di, :nc], clp[di, :nc] = od_c["logit_ai_deep"][s0:e0], od_c["logit_promo_deep"][s0:e0]
                        cmt[di, :nc] = torch.from_numpy(np.stack(c_metas[s0:e0], 0)).to(device)
                        cvl[di, :nc] = 1.0
                    da_l, dp_l, _ = model.aggregate_long_chunks(cea, cep, cla, clp, cmt, cvl)
                    doc_ya_t = torch.tensor(doc_ya, device=device, dtype=torch.float32)
                    dhp_t = torch.tensor(doc_hpr, device=device, dtype=torch.float32)
                    l_doc_pr = (F.binary_cross_entropy_with_logits(dp_l.float(), torch.tensor(doc_yp, device=device), reduction="none") * dhp_t).sum() / dhp_t.sum().clamp_min(1.0)
                    l_doc_hu = 0.15 * F.softplus(1.0 + da_l.float()[doc_ya_t < 0.5]).mean() if bool((doc_ya_t < 0.5).any().item()) else (da_l.sum() * 0.0)
                    loss = loss + 0.28 * F.binary_cross_entropy_with_logits(da_l.float(), doc_ya_t) + l_doc_hu + 0.10 * l_doc_pr

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_2a, 1.0)
        opt2a.step()

        if step >= p2a_ema_start and (step % 4 == 0 or step == p2a_steps):
            with torch.no_grad():
                if p2a_ema_sd is None:
                    p2a_ema_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            p2a_ema_sd[k].mul_(p2a_ema_d).add_(v.detach().float().cpu(), alpha=1.0 - p2a_ema_d)

        # Online Difficulty-Aware Dual-Pool Refresh (live-scores BOTH replay_clean AND train_new so neither goes stale!)
        if step in refresh_steps and replay_clean:
            sub_ref = rng.sample(replay_clean, min(120 if args.smoke_test else 10000, len(replay_clean)))
            p_live = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in sub_ref], device, batch_size=eval_bs, use_amp=use_amp, amp_dtype=amp_dtype)
            for ri, rr in enumerate(sub_ref):
                p_live_i = float(expit(np.clip(p_live["logit_ai_deep"][ri], -12, 12)))
                tgt_i = float(expit(np.clip(rr["t_ai_lg"], -12, 12))) if rr["has_teacher"] > 0.5 else float(rr["y_ai"])
                rr["diff_margin"] = 0.5 * float(rr.get("diff_margin", 0.0)) + 0.5 * abs(p_live_i - tgt_i)
            if train_new:
                sub_new = rng.sample(train_new, min(120 if args.smoke_test else 10000, len(train_new)))
                p_live_n = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in sub_new], device, batch_size=eval_bs, use_amp=use_amp, amp_dtype=amp_dtype)
                for ri, rr in enumerate(sub_new):
                    p_live_i = float(expit(np.clip(p_live_n["logit_ai_deep"][ri], -12, 12)))
                    rr["diff_margin"] = 0.5 * float(rr.get("diff_margin", 0.0)) + 0.5 * abs(p_live_i - float(rr["y_ai"]))
            hard_replay_pool = _build_hard_replay_pool(replay_eff, train_new if train_new else deep_hard_errs)

        if step == p2a_steps or step % p2a_eval_every == 0:
            ev2a = _eval_dual_inmemory_fast()
            min_best_step = int(round(float(args.p2a_min_best_frac) * p2a_steps))
            if (step >= min_best_step or step == p2a_steps) and ev2a["joint"] >= best_p2a_joint:
                best_p2a_joint = ev2a["joint"]
                best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [Stage2a step={step}/{p2a_steps}] loss={loss.item():.4f} "
                f"old={ev2a['old']['sel_obj']:.5f} new={ev2a['new']['sel_obj']:.5f} joint={ev2a['joint']:.5f}"
                + (" (warmup-skip)" if step < min_best_step else ""),
                flush=True,
            )

    final_p2a_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    if p2a_ema_sd is not None:
        soup50_sd = {
            k: (0.5 * best_p2a_sd[k].float() + 0.5 * p2a_ema_sd[k].float() if best_p2a_sd[k].is_floating_point() else best_p2a_sd[k].clone())
            for k in best_p2a_sd
        }
        s2_cands_list: list[tuple[str, dict[str, torch.Tensor]]] = [
            ("best_p2a", best_p2a_sd),
            ("p2a_ema", p2a_ema_sd),
            ("p2a_soup50", soup50_sd),
        ]
        if bool(args.p2a_eval_mgvz11):
            s2_cands_list.append(("final_p2a", final_p2a_sd))
        p2a_pick_name, p2a_pick_joint, p2a_pick_sd = "best_p2a", -1e9, best_p2a_sd
        res_s2_cands: list[tuple[str, float, float, float]] = []
        for cname, csd in s2_cands_list:
            if bool(args.p2a_eval_mgvz11):
                evc = _eval_dual_mgvz11_on_fit(csd)
            else:
                model.load_state_dict({k: v.to(device) for k, v in csd.items()})
                evc = _eval_dual_inmemory_fast()
            res_s2_cands.append((cname, evc["old"]["sel_obj"], evc["new"]["sel_obj"], evc["joint"]))
            if evc["joint"] >= p2a_pick_joint:
                p2a_pick_name, p2a_pick_joint, p2a_pick_sd = cname, evc["joint"], csd
        print(
            ("  [Stage2a Winner MGVZ11-Exact] " if bool(args.p2a_eval_mgvz11) else "  [Stage2a Winner] ")
            + " | ".join(f"{cn}(old={co:.5f},new={cnw:.5f},j={cj:.5f})" for cn, co, cnw, cj in res_s2_cands)
            + f" -> picked={p2a_pick_name} ({p2a_pick_joint:.5f})",
            flush=True,
        )
        model.load_state_dict({k: v.to(device) for k, v in p2a_pick_sd.items()})
    else:
        model.load_state_dict({k: v.to(device) for k, v in best_p2a_sd.items()})
    if replay_clean or train_new:
        _fit_titanguard_v210(model, fcache, tokenizer, hu_splice_pool, ai_splice_pool, device, rng, smoke_test=args.smoke_test)

    stage2_fp16_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    stage2_gpu_sd = {k: v.to(device) for k, v in stage2_fp16_sd.items()}

    # -----------------------------------------------------------------------
    # Stage 3: FULL-LAYER Unfrozen `NF4` / `W8` QAT + `L2-SP` + `cal_fit` WiSE-FT
    # -----------------------------------------------------------------------
    best_q_sd = {k: v.clone() for k, v in stage2_fp16_sd.items()}
    final_q_sd = {k: v.clone() for k, v in stage2_fp16_sd.items()}
    ema_sd = {k: v.clone() for k, v in stage2_fp16_sd.items()}

    if qat_steps > 0:
        fp16_self_teacher = copy.deepcopy(model).to(device).eval()
        set_v210_qat_mode(fp16_self_teacher, False)
        for p in fp16_self_teacher.parameters():
            p.requires_grad_(False)

        q_frozen = ("rung0.", "apd_exit_head.", "long_agg.titan_", "adaptive_fusion.")
        q_emb_ps, q_bot_ps, q_top_ps, q_head_ps = [], [], [], []
        for n, p in model.named_parameters():
            if n.startswith(q_frozen):
                p.requires_grad_(False)
            elif n.startswith(("word_emb_a.", "word_emb_p.", "rtd_pos_emb", "rtd_emb_ln.")):
                p.requires_grad_(True)
                q_emb_ps.append(p)
            elif n.startswith("blocks."):
                p.requires_grad_(True)
                li = int(n.split(".")[1])
                if li < (n_blk // 2):
                    q_bot_ps.append(p)
                else:
                    q_top_ps.append(p)
            else:
                p.requires_grad_(True)
                q_head_ps.append(p)

        q_groups = []
        if q_head_ps:
            q_groups.append({"params": q_head_ps, "lr": float(args.qat_lr), "lr_mult": 1.0, "weight_decay": 0.005})
        if q_top_ps:
            q_groups.append({"params": q_top_ps, "lr": float(args.qat_lr) * 0.72, "lr_mult": 0.72, "weight_decay": 0.005})
        if q_bot_ps:
            q_groups.append({"params": q_bot_ps, "lr": float(args.qat_lr) * 0.42, "lr_mult": 0.42, "weight_decay": 0.005})
        if q_emb_ps:
            q_groups.append({"params": q_emb_ps, "lr": float(args.qat_lr) * 0.25, "lr_mult": 0.25, "weight_decay": 0.002})

        q_params = [p for g in q_groups for p in g["params"]]
        set_v210_qat_mode(model, True)
        best_q_joint = _eval_dual_inmemory_fast()["joint"]
        print(f"  [Stage3-QAT FULL-LAYER UNFROZEN NF4/W8] trainable={sum(p.numel() for p in q_params):,} | init_q_joint={best_q_joint:.5f}", flush=True)

        opt_q = _make_adamw(q_groups, device)
        ema_decay = 0.92 if args.smoke_test else 0.994
        q_eval_every = max(1, qat_steps // (4 if args.smoke_test else 6))
        for step in range(1, qat_steps + 1):
            model.train()
            model.rung0.eval()
            warm_q = min(30, max(1, qat_steps // 10))
            lr_q = (step / warm_q) if step <= warm_q else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warm_q) / max(1, qat_steps - warm_q))))
            for pg in opt_q.param_groups:
                pg["lr"] = float(args.qat_lr) * float(pg["lr_mult"]) * lr_q
            batch_rows_q = _sample_post_batch(bs, for_r0=False, for_qat=True)
            bk = _h2d_batch_v180(
                _collate_v210_cpu(
                    batch_rows_q, fcache, tokenizer, rng=rng,
                    punct_jitter_prob=0.05, anti_shortcut_prob=float(args.anti_shortcut_aug_prob),
                    need_quote_scope=model.use_quote_scope,
                ),
                device,
            )
            opt_q.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                with torch.no_grad():
                    t_od = fp16_self_teacher(
                        bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                        bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                        bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                        len_norm=bk["len_norm"], bytefb_ratio=bk["bytefb_ratio"], vocab_cov_ratio=bk["vocab_cov_ratio"],
                        return_emb64=False,
                    )
                od = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    len_norm=bk["len_norm"], bytefb_ratio=bk["bytefb_ratio"], vocab_cov_ratio=bk["vocab_cov_ratio"],
                    return_emb64=False,
                )
                l_self_kl = F.binary_cross_entropy_with_logits(od["logit_ai_deep"].float() / 1.5, torch.sigmoid(t_od["logit_ai_deep"].detach().float() / 1.5))
                l_self_kl = l_self_kl + 0.50 * F.binary_cross_entropy_with_logits(od["logit_ai_t1"].float() / 1.5, torch.sigmoid(t_od["logit_ai_t1"].detach().float() / 1.5))
                l_self_pr = F.binary_cross_entropy_with_logits(od["logit_promo_deep"].float() / 1.5, torch.sigmoid(t_od["logit_promo_deep"].detach().float() / 1.5))
                l_self_pr = l_self_pr + 0.40 * F.binary_cross_entropy_with_logits(od["logit_pr_t1"].float() / 1.5, torch.sigmoid(t_od["logit_pr_t1"].detach().float() / 1.5))
                s_e = F.normalize(od["emb_ai"].float(), p=2, dim=-1, eps=1e-6)
                t_e = F.normalize(t_od["emb_ai"].detach().float(), p=2, dim=-1, eps=1e-6)
                l_self_cos = (1.0 - (s_e * t_e).sum(dim=-1)).mean()
                l_task = _task_loss_v210(od, bk, in_qat=True)
                l_anchor = 0.85 * float(args.l2sp_weight) * _compute_l2_sp_loss_v210(model, stage2_gpu_sd)
                loss = 0.45 * l_self_kl + 0.16 * l_self_pr + 0.11 * l_self_cos + 0.38 * l_task + l_anchor
                if float(args.cons_weight) > 0.0 and step % 3 == 0:
                    c_k = min(6 if args.smoke_test else 12, len(batch_rows_q))
                    c_orig, c_pert = [], []
                    for cr in rng.sample(batch_rows_q, c_k):
                        ot = str(cr.get("text", ""))
                        pt = _apply_anti_shortcut_aug_v215(ot, rng, force_change=True)
                        if pt != ot:
                            c_orig.append({"text": ot})
                            c_pert.append({"text": pt})
                    if len(c_orig) >= 2:
                        nc = len(c_orig)
                        bk_cs = _h2d_batch_v180(
                            _collate_v210_cpu(c_orig + c_pert, fcache, tokenizer, need_quote_scope=model.use_quote_scope, include_meta=False),
                            device,
                        )
                        od_cs = model(
                            bk_cs["ids"], bk_cs["msk"], bk_cs["st"], bk_cs["eg"], bk_cs["loc"],
                            bk_cs["c1"], bk_cs["c2"], bk_cs["c3"], bk_cs["cm"], bk_cs["cf"],
                            bk_cs["sup"], bk_cs["qsc"], bk_cs["m6_ph"], bk_cs["m7_surf"], bk_cs["m7_uisr"],
                            len_norm=bk_cs["len_norm"], bytefb_ratio=bk_cs["bytefb_ratio"], vocab_cov_ratio=bk_cs["vocab_cov_ratio"],
                            return_emb64=False,
                        )
                        zo_d, zp_d = od_cs["logit_ai_deep"][:nc].float().clamp(-8.0, 8.0), od_cs["logit_ai_deep"][nc:].float().clamp(-8.0, 8.0)
                        loss = loss + (0.60 * float(args.cons_weight)) * (0.5 * F.smooth_l1_loss(zp_d, zo_d.detach()) + 0.5 * F.smooth_l1_loss(zo_d, zp_d.detach()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_params, 1.0)
            opt_q.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - ema_decay)
            if step == qat_steps or step % q_eval_every == 0:
                evq = _eval_dual_inmemory_fast()
                if evq["joint"] >= best_q_joint:
                    best_q_joint = evq["joint"]
                    best_q_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [Stage3-QAT step={step}/{qat_steps}] loss={loss.item():.4f} joint={evq['joint']:.5f} best_q={best_q_joint:.5f}", flush=True)

        final_q_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        set_v210_qat_mode(model, False)
        del fp16_self_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # MGVZ11-Exact WiSE-FT Ship Gate on `cal_fit` (anchored to max(base, lp) - 0.012)
    ship_cands: dict[str, dict[str, torch.Tensor]] = {
        "stage2_lp": stage2_lp_sd,
        "stage2_fp16": stage2_fp16_sd,
        "best_qat": best_q_sd,
        "final_qat": final_q_sd,
        "qat_ema": ema_sd,
    }
    if bool(args.p2a_eval_mgvz11) and p2a_ema_sd is not None:
        ship_cands["p2a_ema"] = p2a_ema_sd
    old_floor = max(base_dual["old"]["sel_obj"], lp_dual["old"]["sel_obj"]) - float(args.autoship_old_slack)
    min_post_a = float(args.autoship_min_post_alpha)
    raw_results: dict[str, Any] = {}
    best_raw_name, best_raw_joint = "stage2_fp16", -1e9
    for cname, csd in ship_cands.items():
        sc = _eval_dual_mgvz11_on_fit(csd)
        safe_c = sc["old"]["sel_obj"] >= old_floor
        raw_results[cname] = {**sc, "non_regressing": safe_c}
        print(f"  [AutoShip {cname:14s}] old={sc['old']['sel_obj']:.5f} (ok={safe_c}) | new={sc['new']['sel_obj']:.5f} | joint={sc['joint']:.5f}", flush=True)
        if cname != "stage2_lp" and sc["joint"] > best_raw_joint:
            best_raw_joint, best_raw_name = sc["joint"], cname

    anchor_post_sd = ship_cands[best_raw_name]
    wise_scores: dict[str, Any] = dict(raw_results)
    if min_post_a > 0.0:
        winner_name = best_raw_name
        winner_master_sd = {k: v.clone() for k, v in anchor_post_sd.items()}
        best_safe_joint = raw_results[best_raw_name]["joint"] if raw_results[best_raw_name]["non_regressing"] else -1e9
        best_any_joint, best_any_name, best_any_sd = raw_results[best_raw_name]["joint"], best_raw_name, winner_master_sd
    else:
        winner_name = "stage2_lp"
        winner_master_sd = {k: v.clone() for k, v in stage2_lp_sd.items()}
        best_safe_joint = raw_results["stage2_lp"]["joint"] if raw_results["stage2_lp"]["non_regressing"] else -1e9
        best_any_joint, best_any_name, best_any_sd = raw_results["stage2_lp"]["joint"], "stage2_lp", winner_master_sd

    for ref_tag, ref_sd in (("s2", stage2_fp16_sd), ("lp", stage2_lp_sd)):
        for alpha in ((0.0, 0.35, 0.70, 1.0) if args.smoke_test else (0.0, 0.25, 0.45, 0.65, 0.85, 1.0)):
            if ref_tag == "lp" and alpha < min_post_a - 1e-9:
                continue
            cand_sd = {}
            for k, v_post in anchor_post_sd.items():
                v_ref = ref_sd[k]
                if k.startswith("long_agg.titan_"):
                    cand_sd[k] = stage2_fp16_sd[k].clone()
                elif v_post.is_floating_point() and (not k.startswith(("rung0.", "apd_exit_head.", "adaptive_fusion."))):
                    cand_sd[k] = alpha * v_post + (1.0 - alpha) * v_ref
                else:
                    cand_sd[k] = v_ref.clone()
            sc = _eval_dual_mgvz11_on_fit(cand_sd)
            safe_c = sc["old"]["sel_obj"] >= old_floor
            tname = f"wise_{ref_tag}_a{int(round(alpha * 100))}"
            wise_scores[tname] = {**sc, "non_regressing": safe_c}
            print(f"  [WiSE-{ref_tag.upper()} a={alpha:.2f}] old={sc['old']['sel_obj']:.5f} (ok={safe_c}) | new={sc['new']['sel_obj']:.5f} | joint={sc['joint']:.5f}", flush=True)
            if safe_c and sc["joint"] >= best_safe_joint:
                best_safe_joint, winner_name, winner_master_sd = sc["joint"], tname, cand_sd
            if sc["joint"] >= best_any_joint:
                best_any_joint, best_any_name, best_any_sd = sc["joint"], tname, cand_sd

    # 3-Way Dual Soup (`stage2_fp16` + `qat_ema`/`best_qat` + `stage2_lp` old-guard anchor)
    for dname, w_s2, w_post, w_lp, post_src_sd in (
        ("wise_dual_50_30_20", 0.50, 0.30, 0.20, ema_sd),
        ("wise_dual_45_35_20", 0.35, 0.45, 0.20, best_q_sd),
        ("wise_dual_60_25_15", 0.60, 0.25, 0.15, best_q_sd),
    ):
        cand_sd = {}
        for k, v_s2 in stage2_fp16_sd.items():
            if k.startswith("long_agg.titan_"):
                cand_sd[k] = v_s2.clone()
            elif v_s2.is_floating_point() and (not k.startswith(("rung0.", "apd_exit_head.", "adaptive_fusion."))):
                cand_sd[k] = w_s2 * v_s2 + w_post * post_src_sd[k] + w_lp * stage2_lp_sd[k]
            else:
                cand_sd[k] = v_s2.clone()
        sc = _eval_dual_mgvz11_on_fit(cand_sd)
        safe_c = sc["old"]["sel_obj"] >= old_floor
        wise_scores[dname] = {**sc, "non_regressing": safe_c}
        print(f"  [DualSoup {dname:18s}] old={sc['old']['sel_obj']:.5f} (ok={safe_c}) | new={sc['new']['sel_obj']:.5f} | joint={sc['joint']:.5f}", flush=True)
        if safe_c and sc["joint"] >= best_safe_joint:
            best_safe_joint, winner_name, winner_master_sd = sc["joint"], dname, cand_sd
        if sc["joint"] >= best_any_joint:
            best_any_joint, best_any_name, best_any_sd = sc["joint"], dname, cand_sd

    if best_safe_joint < 0.0:
        winner_name, best_safe_joint, winner_master_sd = best_any_name, best_any_joint, best_any_sd

    print(f"[v2.1.0 AutoShip WINNER on cal_fit] {winner_name} | joint={best_safe_joint:.5f} (old_floor={old_floor:.5f})", flush=True)

    # -----------------------------------------------------------------------
    # Stage 4: Final TitanGuard Refit + Adaptive Fusion (`cal_fit`) + Quant Roundtrip + 3-Tier CP95 (`cal_cert`)
    # -----------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    model.load_state_dict({k: v.to(device) for k, v in winner_master_sd.items()})
    titan_rep: dict[str, Any] = {}
    if replay_clean or train_new:
        titan_rep = _fit_titanguard_v210(model, fcache, tokenizer, hu_splice_pool, ai_splice_pool, device, rng, smoke_test=args.smoke_test)
        winner_master_sd["long_agg.titan_w_dir"] = model.long_agg.titan_w_dir.detach().float().cpu().clone()
        winner_master_sd["long_agg.titan_b_dir"] = model.long_agg.titan_b_dir.detach().float().cpu().clone()
        print(f"[v2.1.0-TitanGuard Winner Refit] {titan_rep}", flush=True)
    apply_mgvz11_quant_roundtrip_inplace_v210(model)
    model.eval()

    # -----------------------------------------------------------------------
    # Stage 4a (Optional v2.1.5): Post-Deep `R0` Self-Distillation from Converged Deep Winner
    # -----------------------------------------------------------------------
    post_deep_r0_steps = 8 if (args.smoke_test and int(args.post_deep_r0_steps) > 0) else int(args.post_deep_r0_steps)
    post_deep_r0_report: dict[str, Any] = {"enabled": False}
    if post_deep_r0_steps > 0:
        t_pdr0 = time.time()
        all_r0_distill_rows = train_new + replay_clean + t2_soft_rows
        print(f"  [Stage4a-PostDeep-R0] Scoring {len(all_r0_distill_rows):,} rows with deployed Deep winner...", flush=True)
        deep_self_p = predict_student_v210(
            model, fcache, tokenizer, [r["text"] for r in all_r0_distill_rows],
            device, batch_size=eval_bs, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        r0_post_hard_errs: list[dict[str, Any]] = []
        for idx_d, r_d in enumerate(all_r0_distill_rows):
            z_dp_a = float(deep_self_p["logit_ai_deep"][idx_d])
            z_dp_p = float(deep_self_p["logit_promo_deep"][idx_d])
            z_r0_old = float(deep_self_p["logit_ai_r0"][idx_d])
            r_d["t_ai_r0"] = z_dp_a
            r_d["t_pr_lg"] = z_dp_p
            if bool(r_d.get("is_soft_t2", False)):
                r_d["teacher_conf"] = 1.0
            else:
                ya_d = float(r_d.get("y_ai", 0.0))
                dp_agrees = (ya_d >= 0.70 and z_dp_a >= -0.2) or (ya_d <= 0.20 and z_dp_a <= 0.2)
                r_d["teacher_conf"] = 1.0 if dp_agrees else 0.0
                # Capture R0 blindspots where Deep catches AI/HU that R0 missed!
                if r_d.get("has_ai", 1.0) > 0.5 and (
                    (ya_d >= 0.70 and z_r0_old < 0.8 and z_dp_a > 0.3)
                    or (ya_d <= 0.20 and z_r0_old > -0.6)
                ):
                    r0_post_hard_errs.append(r_d)

        if r0_post_hard_errs:
            r0_surgical_pool = (
                fp_armor_pool
                + r0_post_hard_errs
                + [r for r in r0_post_hard_errs if float(r.get("y_ai", 0.0)) >= 0.70]
                + ai_boost_pool
            ) or train_new

        # Restore unquantized winner weights before fine-tuning R0
        model.load_state_dict({k: v.to(device) for k, v in winner_master_sd.items()})
        pdr0_base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
        pdr0_base_ev = _eval_r0_on_fit(pdr0_base_sd_cpu)
        model.rung0.load_state_dict({k: v.to(device) for k, v in pdr0_base_sd_cpu.items()})
        print(
            f"  [Stage4a-PostDeep-R0 BASE] blindspots={len(r0_post_hard_errs):,} | "
            f"old={pdr0_base_ev['old']['sel_obj']:.5f} new={pdr0_base_ev['new']['sel_obj']:.5f} joint={pdr0_base_ev['joint']:.5f}",
            flush=True,
        )

        for n_p, p_p in model.named_parameters():
            p_p.requires_grad_(n_p.startswith("rung0."))
        r0_params_pd = list(model.rung0.parameters())
        opt_pdr0 = _make_adamw([{"params": r0_params_pd, "lr": float(args.post_deep_r0_lr), "weight_decay": 0.01}], device)
        best_pdr0_sd = {k: v.clone() for k, v in pdr0_base_sd_cpu.items()}
        best_pdr0_joint = pdr0_base_ev["joint"]
        pdr0_qat_start = int(round(0.55 * post_deep_r0_steps))
        pdr0_eval_every = max(1, post_deep_r0_steps // (3 if args.smoke_test else 6))

        for step in range(1, post_deep_r0_steps + 1):
            model.train()
            set_v210_qat_mode(model.rung0, step > pdr0_qat_start)
            warm_r = min(40, max(1, post_deep_r0_steps // 10))
            lr_r = (step / warm_r) if step <= warm_r else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm_r) / max(1, post_deep_r0_steps - warm_r))))
            for pg in opt_pdr0.param_groups:
                pg["lr"] = float(args.post_deep_r0_lr) * lr_r
            r0_b_rows = _sample_post_batch(bs, for_r0=True)
            bk = _h2d_batch_v180(
                _collate_v210_cpu(
                    r0_b_rows, fcache, tokenizer, rng=rng,
                    punct_jitter_prob=0.05, anti_shortcut_prob=float(args.anti_shortcut_aug_prob),
                    need_bpe=False, need_quote_scope=False,
                ),
                device,
            )
            opt_pdr0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                ro = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                z = ro["logit_ai_r0"].float()
                zp = ro["logit_promo_r0"].float()
                ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                ai_hard_v = ai_v & (~bk["is_soft_t2"])
                hw = ai_v.float() * bk["dro_iw"].clamp_min(0.45)
                has_t = (bk["teacher_conf"] > 0.5).float()

                l_bce = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                l_kl = _oneway_gated_kl(z, bk["t_ai_r0"].float(), bk["y_ai"], has_t, bk["is_t0_gold"], bk["hard_neg"], temp=1.4, scale_t2=True)
                l_hub = (F.smooth_l1_loss(z.clamp(-7.0, 7.0), bk["t_ai_r0"].float().clamp(-7.0, 7.0), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_pauc = _smooth_topk_pauc_loss(z, bk["y_ai"], ai_hard_v, top_frac=0.02, margin=2.2, pos_hard_frac=0.70)
                qnw_r0 = max(0.18, float(args.quad_neg_weight))
                l_qneg = qnw_r0 * _quad_neg_barrier_loss(z, bk["y_ai"], ai_hard_v, top_k=6, margin=0.65)
                fp_arm_r0 = (bk["hard_neg"] > 0.5) & ai_hard_v & (bk["y_ai"] <= 0.20)
                l_fp_r0 = 0.16 * F.softplus(1.1 + z[fp_arm_r0]).mean() if int(fp_arm_r0.sum().item()) >= 1 else (z.sum() * 0.0)
                l_ceil_r0 = 0.14 * _topk_human_ceiling_loss(z, bk["y_ai"], ai_hard_v, k=4, floor_margin=1.2)
                pr_m_r0 = pr_v.float()
                l_pr_h = (F.binary_cross_entropy_with_logits(zp, bk["y_pr"], reduction="none") * pr_m_r0).sum() / pr_m_r0.sum().clamp_min(1.0)
                l_pr_kl = (F.binary_cross_entropy_with_logits(zp / 1.5, torch.sigmoid(bk["t_pr_lg"].float() / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_pr_pauc = _smooth_topk_pauc_loss(zp, bk["y_pr"], pr_v, top_frac=0.05, margin=2.1)
                l_inv = _compute_6stratum_m7_y0_loss(z, bk["y_ai"], ai_hard_v & (bk["dro_iw"] > 0.5), bk["m7_surf"])

                p_df_a_tgt = ((bk["y_ai"] - torch.sigmoid(z.detach())).abs() * 1.4).clamp(0.02, 0.98)
                p_df_p_tgt = ((bk["y_pr"] - torch.sigmoid(zp.detach())).abs() * 1.4).clamp(0.02, 0.98)
                l_def = 0.25 * F.binary_cross_entropy_with_logits(ro["defer_ai_r0_logit"].float(), p_df_a_tgt) + 0.15 * F.binary_cross_entropy_with_logits(ro["defer_pr_r0_logit"].float(), p_df_p_tgt)

                loss_r0 = (
                    l_bce + 1.15 * l_kl + 0.28 * l_hub + max(0.26, float(args.pauc_weight)) * l_pauc
                    + l_qneg + l_fp_r0 + l_ceil_r0
                    + float(args.promo_loss_mult) * (0.50 * l_pr_h + 0.45 * l_pr_kl + 0.18 * l_pr_pauc)
                    + 0.06 * l_inv + l_def
                )
                if float(args.q3_ai_neg_weight) > 0.0:
                    q3_r0 = ai_hard_v & (bk["y_ai"] <= 0.20) & pr_v & (bk["y_pr"] >= 0.70)
                    if int(q3_r0.sum().item()) >= 1:
                        loss_r0 = loss_r0 + float(args.q3_ai_neg_weight) * F.softplus(1.3 + z[q3_r0].clamp(-6.0, 6.0)).mean()
                if float(args.cons_weight) > 0.0 and step % 2 == 1:
                    c_k = min(6 if args.smoke_test else 16, len(r0_b_rows))
                    c_orig, c_pert = [], []
                    for cr in rng.sample(r0_b_rows, c_k):
                        ot = str(cr.get("text", ""))
                        pt = _apply_anti_shortcut_aug_v215(ot, rng, force_change=True)
                        if pt != ot:
                            c_orig.append({"text": ot})
                            c_pert.append({"text": pt})
                    if len(c_orig) >= 2:
                        nc = len(c_orig)
                        bk_cs = _h2d_batch_v180(
                            _collate_v210_cpu(c_orig + c_pert, fcache, tokenizer, need_bpe=False, need_quote_scope=False, include_meta=False),
                            device,
                        )
                        ro_cs = model.forward_r0(bk_cs["c1"], bk_cs["c2"], bk_cs["c3"], bk_cs["cm"], bk_cs["cf"], bk_cs["m6_ph"], bk_cs["m7_surf"], bk_cs["m7_uisr"])
                        zo_r, zp_r = ro_cs["logit_ai_r0"][:nc].float().clamp(-8.0, 8.0), ro_cs["logit_ai_r0"][nc:].float().clamp(-8.0, 8.0)
                        loss_r0 = loss_r0 + float(args.cons_weight) * (0.5 * F.smooth_l1_loss(zp_r, zo_r.detach()) + 0.5 * F.smooth_l1_loss(zo_r, zp_r.detach()))
                if cf_pairs and step % 2 == 0:
                    ch = rng.choices(cf_pairs, k=min(6 if args.smoke_test else 20, len(cf_pairs)))
                    n_cf = len(ch)
                    bk_cf = _h2d_batch_v180(
                        _collate_v210_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, tokenizer, need_bpe=False, need_quote_scope=False, include_meta=False),
                        device,
                    )
                    ro_cf = model.forward_r0(bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"])
                    pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                    loss_r0 = loss_r0 + 0.24 * (F.softplus(1.9 - (ro_cf["logit_ai_r0"][:n_cf].float() - ro_cf["logit_ai_r0"][n_cf:].float())) * pw).mean()

            loss_r0.backward()
            torch.nn.utils.clip_grad_norm_(r0_params_pd, 1.0)
            opt_pdr0.step()
            if step == post_deep_r0_steps or step % pdr0_eval_every == 0:
                set_v210_qat_mode(model.rung0, False)
                cur_sd = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
                ev_r = _eval_r0_on_fit(cur_sd)
                model.rung0.load_state_dict({k: v.to(device) for k, v in cur_sd.items()})
                if ev_r["joint"] >= best_pdr0_joint:
                    best_pdr0_joint = ev_r["joint"]
                    best_pdr0_sd = cur_sd
                print(
                    f"  [Stage4a-PostDeep-R0 step={step}/{post_deep_r0_steps} qat={step > pdr0_qat_start}] "
                    f"loss={loss_r0.item():.4f} old={ev_r['old']['sel_obj']:.5f} new={ev_r['new']['sel_obj']:.5f} joint={ev_r['joint']:.5f}",
                    flush=True,
                )
        set_v210_qat_mode(model.rung0, False)

        # WiSE-FT non-regression gate on cal_fit for Post-Deep R0
        win_pdr0_sd = {k: v.clone() for k, v in pdr0_base_sd_cpu.items()}
        win_pdr0_name = "pdr0_a0"
        win_pdr0_joint = pdr0_base_ev["joint"]
        pdr0_old_floor = pdr0_base_ev["old"]["sel_obj"] - 0.0080
        for a_r in (0.0, 0.45, 0.65, 0.80, 0.90, 1.0):
            cand = {
                k: (a_r * best_pdr0_sd[k] + (1.0 - a_r) * pdr0_base_sd_cpu[k] if best_pdr0_sd[k].is_floating_point() else pdr0_base_sd_cpu[k].clone())
                for k in pdr0_base_sd_cpu
            }
            ev_c = _eval_r0_on_fit(cand)
            if ev_c["old"]["sel_obj"] >= pdr0_old_floor and ev_c["joint"] >= win_pdr0_joint:
                win_pdr0_joint = ev_c["joint"]
                win_pdr0_name = f"pdr0_a{int(round(a_r * 100))}"
                win_pdr0_sd = cand
        model.rung0.load_state_dict({k: v.to(device) for k, v in win_pdr0_sd.items()})

        # Refit `apd_exit_head` strictly on winning Post-Deep R0 outputs
        for n_p, p_p in model.named_parameters():
            p_p.requires_grad_(n_p.startswith("apd_exit_head."))
        model.rung0.eval()
        opt_apd2 = _make_adamw([{"params": list(model.apd_exit_head.parameters()), "lr": 1.2e-3, "weight_decay": 1e-3}], device)
        apd2_steps = 8 if args.smoke_test else 110
        for _ in range(apd2_steps):
            bk = _h2d_batch_v180(_collate_v210_cpu(_sample_post_batch(bs, for_r0=True), fcache, tokenizer, need_bpe=False, need_quote_scope=False), device)
            opt_apd2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                ro = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                sup_norm = bk["cf"][:, R0_STRUCT_DIM_V140 - 1].to(ro["z_char"].dtype)
                apd_lg = model.apd_exit_head(ro["z_char"][:, :32].detach(), ro["logit_ai_r0"].detach(), sup_norm, bk["m7_surf"], bk["m6_ph"])
                ai_hard_a = (bk["has_ai"] > 0.5) & (~bk["is_soft_t2"])
                y_safe = (bk["y_ai"] <= 0.15).float()
                w_as = (ai_hard_a & ((bk["y_ai"] <= 0.15) | (bk["y_ai"] >= 0.70))).float()
                l_apd = (F.binary_cross_entropy_with_logits(apd_lg, y_safe, reduction="none") * w_as).sum() / w_as.sum().clamp_min(1.0)
            l_apd.backward()
            opt_apd2.step()

        for p_p in model.parameters():
            p_p.requires_grad_(False)
        for k_w, v_w in model.state_dict().items():
            if k_w.startswith(("rung0.", "apd_exit_head.")):
                winner_master_sd[k_w] = v_w.detach().float().cpu().clone()
        if args.save_post_deep_r0_ckpt is not None:
            args.save_post_deep_r0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "rung0": {k: v.detach().cpu().clone() for k, v in model.rung0.state_dict().items()},
                "apd_exit_head": {k: v.detach().cpu().clone() for k, v in model.apd_exit_head.state_dict().items()},
            }, args.save_post_deep_r0_ckpt)
            print(f"  [Stage4a-PostDeep-R0] Saved post-deep R0+APD -> {args.save_post_deep_r0_ckpt}", flush=True)
        post_deep_r0_report = {
            "enabled": True,
            "steps": post_deep_r0_steps,
            "blindspots": len(r0_post_hard_errs),
            "winner": win_pdr0_name,
            "base_joint": pdr0_base_ev["joint"],
            "winner_joint": win_pdr0_joint,
            "elapsed_s": round(time.time() - t_pdr0, 1),
        }
        print(
            f"  [Stage4a-PostDeep-R0 WINNER] {win_pdr0_name} | joint={pdr0_base_ev['joint']:.5f} -> {win_pdr0_joint:.5f} ({post_deep_r0_report['elapsed_s']}s)",
            flush=True,
        )
        apply_mgvz11_quant_roundtrip_inplace_v210(model)
        model.eval()

    fit_rows = cal_fit_old + (cal_fit_new * max(1, int(args.new_cal_upsample)))
    cert_rows = cal_cert_old + cal_cert_new
    p_fit_pre = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in fit_rows], device, batch_size=eval_bs, use_amp=False)
    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in fit_rows], dtype=np.int32)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    fit_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)

    pre_reset_af_sd = {k: v.detach().cpu().clone() for k, v in model.adaptive_fusion.state_dict().items()}
    if bool(args.reset_adaptive_fusion_before_fit):
        fresh_af = MeguvizV210ApexPrismModel(arch=arch_key, vocab_size=tokenizer.vocab_size).to(device)
        model.adaptive_fusion.load_state_dict(fresh_af.adaptive_fusion.state_dict())
        del fresh_af
        print("[v2.1.1-AdaptiveFusion] Reset adaptive_fusion to fresh init before cal_fit fitting", flush=True)
    fusion_fit_rep = fit_adaptive_fusion_on_cal_fit_v210(
        model, p_fit_pre, y_fit_ai, y_fit_pr, fit_has_pr, device, n_old_fit=len(cal_fit_old),
    )
    if bool(args.reset_adaptive_fusion_before_fit) and (not bool(fusion_fit_rep.get("kept_fit", False))):
        print("[v2.1.1-AdaptiveFusion] Fresh-reset fit rejected; restoring pre-reset trained adaptive_fusion and refitting...", flush=True)
        model.adaptive_fusion.load_state_dict({k: v.to(device) for k, v in pre_reset_af_sd.items()})
        fusion_fit_rep = fit_adaptive_fusion_on_cal_fit_v210(
            model, p_fit_pre, y_fit_ai, y_fit_pr, fit_has_pr, device, n_old_fit=len(cal_fit_old),
        )
    print(f"[v2.1.0-AdaptiveFusion] {fusion_fit_rep}", flush=True)

    # Save exact FP16 Master (with fitted ContextAdaptiveFusionV210 & unquantized weights for next-gen warmstart)
    # Restore winner unquantized weights for non-fusion tensors, copy fitted adaptive_fusion, save master, then MGVZ11 quantize!
    fitted_fus_sd = {k: v.detach().float().cpu().clone() for k, v in model.adaptive_fusion.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in winner_master_sd.items()})
    model.adaptive_fusion.load_state_dict({k: v.to(device) for k, v in fitted_fus_sd.items()})
    next_fp16_p = args.out / f"{version}_fp16_master.pt"
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, next_fp16_p)
    apply_mgvz11_quant_roundtrip_inplace_v210(model)
    model.eval()

    p_fit = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in fit_rows], device, batch_size=eval_bs, use_amp=False)
    p_cert = predict_student_v210(model, fcache, tokenizer, [r["text"] for r in cert_rows], device, batch_size=eval_bs, use_amp=False)
    y_cert_all = np.array([int(r["y_ai"] >= 0.5) for r in cert_rows], dtype=np.int32)

    v215_clean_cal_report: dict[str, Any] = {"enabled": False}
    if bool(args.v215_clean_calibration):
        t_ai, t_pr, lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, v215_clean_cal_report = _fit_v215_clean_luts(
            p_fit, p_cert, fit_rows, cert_rows, n_cert_old=len(cal_cert_old),
            ood_fpr_cap=float(args.v215_cal_ood_fpr_cap),
            q3_fpr_cap=float(args.v215_cal_q3_fpr_cap),
            nonpr_fpr_cap=float(args.v215_cal_nonpr_fpr_cap),
            smoke_test=args.smoke_test,
        )
        scaled_fit_z = np.clip(p_fit["logit_ai"] / max(1e-3, t_ai), -30.0, 30.0)
        scaled_cert_z = np.clip(p_cert["logit_ai"] / max(1e-3, t_ai), -30.0, 30.0)
        chosen_damp = 0.0
        print(f"[v2.1.5-CleanCal] {v215_clean_cal_report}", flush=True)
    else:
        t_ai = fit_scalar_temperature_v140(p_fit["logit_ai"], y_fit_ai)
        pi_cal = float(np.mean(y_fit_ai >= 0.5)) if len(y_fit_ai) > 0 else 0.05
        lut_ai_r0 = fit_smooth_ai_lut_v122(np.clip(p_fit["logit_ai_r0"], -30.0, 30.0), y_fit_ai)
        scaled_fit_z = np.clip(p_fit["logit_ai"] / max(1e-3, t_ai), -30.0, 30.0)
        scaled_cert_z = np.clip(p_cert["logit_ai"] / max(1e-3, t_ai), -30.0, 30.0)

        chosen_damp = 0.0
        if pi_cal > 0.05 * 1.15:
            best_lut_obj = -1e9
            lut_ai_full = fit_output_shifted_promo_lut_v122(scaled_fit_z, y_fit_ai, pi_nat=0.05, shift_damp=0.55)
            for damp in (0.35, 0.45, 0.55):
                cand_lut = fit_output_shifted_promo_lut_v122(scaled_fit_z, y_fit_ai, pi_nat=0.05, shift_damp=damp)
                fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand_lut)[0])
                if fl >= 0.07:
                    continue
                probs_f = apply_spline_temp_lut(expit(scaled_cert_z), cand_lut)
                obj = _f05_at_nat(y_cert_all, probs_f) - 0.15 * float(brier_score_loss(y_cert_all, np.clip(probs_f, 1e-6, 1.0 - 1e-6)))
                if obj > best_lut_obj:
                    best_lut_obj, lut_ai_full, chosen_damp = obj, cand_lut, damp
        else:
            lut_ai_full = fit_smooth_ai_lut_v122(scaled_fit_z, y_fit_ai)

        min_pr_pos = 2 if args.smoke_test else 8
        t_pr = fit_scalar_temperature_v140(p_fit["logit_promo"][fit_has_pr], y_fit_pr[fit_has_pr]) if (fit_has_pr.any() and y_fit_pr[fit_has_pr].sum() >= min_pr_pos) else 1.5
        lut_pr_r0 = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo_r0"][fit_has_pr], -30.0, 30.0), y_fit_pr[fit_has_pr]) if (fit_has_pr.any() and y_fit_pr[fit_has_pr].sum() >= min_pr_pos) else None
        lut_pr_full = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo"][fit_has_pr] / max(1e-3, t_pr), -30.0, 30.0), y_fit_pr[fit_has_pr]) if (fit_has_pr.any() and y_fit_pr[fit_has_pr].sum() >= min_pr_pos) else None

    # Certify ALL 3 CP95 IUT policies strictly on untouched `cal_cert`!
    cert_p_ai_r0 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)), lut_ai_r0)
    cert_p_pr_r0 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_promo_r0"], -30.0, 30.0)), lut_pr_r0) if lut_pr_r0 is not None else expit(np.clip(p_cert["logit_promo_r0"], -30.0, 30.0))
    cert_p_ai_t1 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_t1"] / max(1e-3, t_ai), -30.0, 30.0)), lut_ai_full)
    cert_p_pr_t1 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_promo_deep"] * 0.0 + p_cert["logit_pr_t1"] / max(1e-3, t_pr), -30.0, 30.0)), lut_pr_full) if lut_pr_full is not None else expit(np.clip(p_cert["logit_pr_t1"] / max(1e-3, t_pr), -30.0, 30.0))

    cert_clens = np.array([len(r["text"]) for r in cert_rows], dtype=np.int64)
    cert_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cert_rows], dtype=bool)
    cert_y_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    n_co = len(cal_cert_old)

    # Fit stratified R0 human exit strictly on natural `cal_cert_old` stream, then hard-AI audit against `cal_cert_new`!
    r0_ai_pol = fit_iut_stratified_r0_policy_v204(
        cert_p_ai_r0[:n_co], p_cert["p_defer_ai_r0"][:n_co], p_cert["p_apd_safe"][:n_co], cert_clens[:n_co], y_cert_old,
        alpha_max=float(args.ai_iut_alpha_max), max_fnr_stratum=float(args.ai_iut_alpha_max),
    )
    hard_new_audit: list[dict[str, Any]] = []
    if len(cal_cert_new) > 0:
        n_pr0 = cert_p_ai_r0[n_co:]
        n_def0 = p_cert["p_defer_ai_r0"][n_co:]
        n_apd0 = p_cert["p_apd_safe"][n_co:]
        n_cl0 = cert_clens[n_co:]
        old_p0 = cert_p_ai_r0[:n_co]
        old_df0 = p_cert["p_defer_ai_r0"][:n_co]
        old_ap0 = p_cert["p_apd_safe"][:n_co]
        old_cl0 = cert_clens[:n_co]
        tot_old_ex = 0
        any_str_en = False
        max_cp_ub = 0.0
        for s in r0_ai_pol.get("strata", []):
            if not s.get("enabled"):
                continue
            lo_c, hi_c = int(s["lo_chars"]), int(s["hi_chars"])
            m_new_ai = (n_cl0 >= lo_c) & (n_cl0 <= hi_c) & (y_cert_new == 1)
            n_new_ai = int(m_new_ai.sum())
            apd_m = float(s["apd_safe_min"])
            def_m = float(s["defer_max"])
            tau_cur = float(s["tau_ai_lo"])
            tightened_from = tau_cur
            if n_new_ai >= 20:
                miss_rate = float(((n_pr0[m_new_ai] <= tau_cur) & (n_apd0[m_new_ai] >= apd_m) & (n_def0[m_new_ai] <= def_m)).mean())
                if miss_rate > 0.04:
                    passed_t = False
                    for tau_t in (0.012, 0.010, 0.008, 0.006, 0.004, 0.002, 0.0015, 0.001):
                        if tau_t >= tau_cur:
                            continue
                        mr_t = float(((n_pr0[m_new_ai] <= tau_t) & (n_apd0[m_new_ai] >= apd_m) & (n_def0[m_new_ai] <= def_m)).mean())
                        if mr_t <= 0.04:
                            # Re-verify CP95 on natural `cal_cert_old` at tightened threshold
                            sm_o = (old_cl0 >= lo_c) & (old_cl0 <= hi_c)
                            ex_o = sm_o & (old_pr0 := old_p0) <= tau_t
                            ex_o = sm_o & (old_p0 <= tau_t) & (old_ap0 >= apd_m) & (old_df0 <= def_m)
                            n_exo = int(ex_o.sum())
                            k_mo = int((y_cert_old[ex_o] == 1).sum())
                            ubo = _clopper_pearson_upper(k_mo, n_exo, alpha=0.05) if n_exo >= 15 else 1.0
                            if n_exo >= 15 and ubo <= float(args.ai_iut_alpha_max):
                                s["tau_ai_lo"] = float(tau_t)
                                s["n_exit"] = n_exo
                                s["k_ai_miss"] = k_mo
                                s["cp95_ub"] = round(float(ubo), 5)
                                s["exit_rate"] = round(n_exo / float(max(1, int(sm_o.sum()))), 4)
                                tau_cur = float(tau_t)
                                miss_rate = mr_t
                                passed_t = True
                                break
                    if not passed_t:
                        s["enabled"] = False
                        s["n_exit"] = 0
                        s["exit_rate"] = 0.0
                        s["disabled_reason"] = f"hard_ai_miss_rate>{0.04:.2f}"
                hard_new_audit.append({"lo_chars": lo_c, "hi_chars": hi_c, "n_hard_ai": n_new_ai, "tau_before": tightened_from, "tau_after": tau_cur, "hard_ai_miss_rate": round(miss_rate, 4), "enabled": bool(s["enabled"])})
            if s.get("enabled"):
                any_str_en = True
                tot_old_ex += int(s["n_exit"])
                max_cp_ub = max(max_cp_ub, float(s["cp95_ub"]))
        r0_ai_pol["enabled"] = bool(any_str_en)
        r0_ai_pol["overall_exit_rate"] = round(tot_old_ex / float(max(1, n_co)), 4)
        r0_ai_pol["iut_max_cp95_ub"] = round(float(max_cp_ub if any_str_en else 1.0), 5)
    r0_ai_pol["hard_new_cert_audit"] = hard_new_audit

    # Audit High-Confidence AI R0 exit consistently with runtime `24 <= n_chars <= 180` across all `cert_rows`
    m_hi_stream = (cert_clens >= 24) & (cert_clens <= 180)
    hi_aud: dict[str, Any] = {
        "enabled": False,
        "tau_ai_hi": 0.995,
        "defer_max": 0.15,
        "n_exit": 0,
        "k_fp": 0,
        "cp95_ub": 1.0,
        "exit_rate": 0.0,
        "best_observed_cp95_ub": 1.0,
    }
    min_hi_r0_n = 15 if args.smoke_test else 200
    for tau_hi in (0.985, 0.990, 0.995, 0.998):
        ex_hi = m_hi_stream & (cert_p_ai_r0 >= tau_hi) & (p_cert["p_defer_ai_r0"] <= 0.15)
        n_hi = int(ex_hi.sum())
        if n_hi < 15:
            continue
        k_fp = int((y_cert_all[ex_hi] == 0).sum())
        ub_hi = _clopper_pearson_upper(k_fp, n_hi, alpha=0.05)
        if ub_hi < float(hi_aud["best_observed_cp95_ub"]):
            hi_aud["best_observed_cp95_ub"] = round(float(ub_hi), 5)
        if n_hi >= min_hi_r0_n and ub_hi <= float(args.ai_iut_alpha_max) and n_hi > int(hi_aud["n_exit"]):
            hi_aud.update({
                "enabled": True,
                "tau_ai_hi": float(tau_hi),
                "n_exit": n_hi,
                "k_fp": k_fp,
                "cp95_ub": round(float(ub_hi), 5),
                "exit_rate": round(n_hi / float(max(1, int(m_hi_stream.sum()))), 4),
            })
    r0_ai_pol["high_conf_ai_audit"] = hi_aud
    r0_ai_pol["high_ai_enabled"] = bool(hi_aud["enabled"])
    r0_ai_pol["tau_ai_hi"] = float(hi_aud["tau_ai_hi"])
    r0_ai_pol["high_ai_defer_max"] = float(hi_aud["defer_max"])
    r0_ai_pol["high_ai_min_chars"] = 24

    r0_pr_pol = fit_cp95_promo_r0_policy_v204(
        cert_p_pr_r0, p_cert["p_defer_pr_r0"], cert_clens, cert_has_pr, cert_y_pr,
        alpha_max=float(args.promo_iut_alpha_max), max_chars=180, smoke_test=args.smoke_test,
    )
    cert_p_ai_final = apply_spline_temp_lut(expit(scaled_cert_z), lut_ai_full)
    tier1_pol = fit_tier1_exit_policy_v210(
        cert_p_ai_t1, cert_p_pr_t1, p_cert["logit_ai_t1"], p_cert["logit_ai_r0"], p_cert["logit_ai_deep"],
        y_cert_all, cert_has_pr, cert_y_pr,
        alpha_max=float(args.tier1_iut_alpha_max), smoke_test=args.smoke_test,
        cert_p_ai_final=cert_p_ai_final,
        max_tau_ai_lo=float(args.tier1_max_tau_lo),
        min_tau_ai_hi=float(args.tier1_min_tau_hi),
        alpha_max_hi=float(args.tier1_iut_alpha_max_hi),
        max_t2_disagree_rate=float(args.tier1_max_t2_disagree),
    )
    print(f"[v2.1.0-R0-AI-IUT] enabled={r0_ai_pol['enabled']} exit={r0_ai_pol['overall_exit_rate']} hi_ai={r0_ai_pol['high_ai_enabled']} hard_audit={hard_new_audit}", flush=True)
    print(f"[v2.1.0-R0-PR-IUT] enabled={r0_pr_pol['enabled']} stream_le180_exit={r0_pr_pol['stream_le180_exit_rate']} cp95_ub={r0_pr_pol['cp95_ub']}", flush=True)
    print(f"[v2.1.0-T1-IUT] {tier1_pol}", flush=True)

    r0_enabled_taus = [float(s["tau_ai_lo"]) for s in r0_ai_pol.get("strata", []) if s.get("enabled")]
    band_cal_cfg = {
        "enabled": bool(enable_band_cal),
        "tau_r0_lo_max": max(r0_enabled_taus) if r0_enabled_taus else 0.02,
        "tau_r0_hi": float(r0_ai_pol.get("tau_ai_hi", 0.995)),
        "tau_t1_lo": max(0.005, float(tier1_pol.get("tau_ai_lo", 0.04))),
        "tau_t1_hi": min(0.995, float(tier1_pol.get("tau_ai_hi", 0.97))),
        "b_t0_lo": [0.00005, 0.0015],
        "b_t1_lo": [0.0015, 0.0045],
        "b_t2": [0.0045, 0.9955],
        "b_t1_hi": [0.9955, 0.9985],
        "b_t0_hi": [0.9985, 0.99995],
    }

    # Keep `manifest.json` lean so `Nano-Prism8` bootable ZIP stays safely <= 4.85 MiB!
    long_trig = int(model.cfg.get("long_char_trigger", 300))
    manifest_lean = {
        "version": version,
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "long_char_trigger": long_trig,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": r0_pr_pol,
        "tier1_exit_policy": tier1_pol,
        "cross_tier_band_cal": band_cal_cfg if enable_band_cal else {"enabled": False},
        "long_focal_router": {"enabled": True, "win_chars": 160, "lambda": 0.92, "titan_gate": 1.10 if arch_key.endswith(("_v211", "_v215")) else 0.85},
    }
    export_rep = export_v210_bootable_and_onnx(
        model, v210_tok_p, manifest_lean, args.out, version, charlm=full_charlm, max_bootable_mib=max_boot_mib,
    )

    eng = MeguvizV210CascadeEngine(args.out, intra_threads=4, r0_threads=2)

    # Deduplicated GPU fast-path for `Meta11` + `Meta-V2.1` scoring (`force_full=True` parity verified by 16-row ORT check)
    m11_rows_sliced: list[dict[str, Any]] = []
    if args.meta11_train_jsonl is not None and args.meta11_train_jsonl.is_file():
        m11_rows_sliced = _load_jsonl_any(args.meta11_train_jsonl)
        if args.smoke_test and len(m11_rows_sliced) > 160:
            m11_rows_sliced = [r for r in m11_rows_sliced if float(r.get("y_ai", 0.0)) >= 0.5][:80] + [r for r in m11_rows_sliced if float(r.get("y_ai", 0.0)) < 0.5][:80]
    mv2_rows_sliced: list[dict[str, Any]] = []
    if args.meta_v2_train_jsonl is not None and args.meta_v2_train_jsonl.is_file():
        mv2_rows_sliced = _load_jsonl_any(args.meta_v2_train_jsonl)
        if args.smoke_test and len(mv2_rows_sliced) > 180:
            mv2_rows_sliced = _smoke_stratified_videos(mv2_rows_sliced, max_rows=180)

    meta_prob_cache: dict[str, float] = {}
    uniq_meta_texts: list[str] = []
    for rr in (m11_rows_sliced + mv2_rows_sliced):
        tx = str(rr["text"])
        if tx not in meta_prob_cache:
            meta_prob_cache[tx] = -1.0
            uniq_meta_texts.append(tx)
    if uniq_meta_texts:
        short_m_tx, long_m_tx = [], []
        if eng._rust_fe is not None:
            uniq_cleans, _ = eng._rust_fe.canonicalize_with_spoof_batch(uniq_meta_texts, max_chars=2048)
        else:
            uniq_cleans = [canonicalize_zero_pii_v150(tx)[0] for tx in uniq_meta_texts]
        for tx, cl_tx in zip(uniq_meta_texts, uniq_cleans):
            if len(cl_tx) >= eng.long_char_trigger:
                long_m_tx.append(tx)
            else:
                short_m_tx.append((tx, cl_tx))
        if short_m_tx:
            model.eval()
            set_v210_qat_mode(model, False)
            sh_logits: list[np.ndarray] = []
            with torch.no_grad():
                for st_i in range(0, len(short_m_tx), eval_bs):
                    sub_pairs = short_m_tx[st_i : st_i + eval_bs]
                    sub_cl = [p_item[1] for p_item in sub_pairs]
                    c1_e, c2_e, c3_e, cm_e, cf_e, sup_e, m6_r0, m7s_r0, m7u_r0 = eng._extract_r0_clean(sub_cl)
                    ids_e, msk_e, st_e, eg_e, loc_e, qsc_e, m6_d, m7s_d, m7u_d, ts_e = eng._prep_deep_inputs(sub_cl)
                    len_n = np.array([min(1.0, float(len(c)) / float(eng.max_len)) for c in sub_cl], dtype=np.float32)
                    r0_o = model.forward_r0(
                        torch.from_numpy(c1_e).to(device), torch.from_numpy(c2_e).to(device), torch.from_numpy(c3_e).to(device),
                        torch.from_numpy(cm_e).to(device), torch.from_numpy(cf_e).to(device),
                        torch.from_numpy(m6_r0).to(device), torch.from_numpy(m7s_r0).to(device), torch.from_numpy(m7u_r0).to(device),
                    )
                    t1_o = model.forward_deep_tier1(
                        torch.from_numpy(ids_e).to(device), torch.from_numpy(msk_e).to(device), torch.from_numpy(st_e).to(device),
                        torch.from_numpy(eg_e).to(device), torch.from_numpy(loc_e).to(device),
                        r0_o["z_char"], torch.from_numpy(sup_e).to(device),
                        torch.from_numpy(qsc_e).to(device), torch.from_numpy(m6_d).to(device), torch.from_numpy(m7s_d).to(device), torch.from_numpy(m7u_d).to(device),
                        logit_ai_r0=r0_o["logit_ai_r0"],
                    )
                    dp_o = model.forward_deep_tier2(
                        t1_o["h_l3"], t1_o["side_t1"], t1_o["t1_skip_pools"],
                        torch.from_numpy(msk_e).to(device), t1_o["st_ai"], t1_o["st_pr"], t1_o["m6_ph_emb"], t1_o["g_sup"],
                        r0_o["z_char"], torch.from_numpy(m7s_d).to(device), torch.from_numpy(m7u_d).to(device),
                    )
                    la, _, _, _ = model.adaptive_fusion(
                        r0_o["logit_ai_r0"], dp_o["logit_ai_final"], r0_o["logit_promo_r0"], dp_o["logit_promo_final"],
                        torch.from_numpy(len_n).to(device), r0_o["p_defer_ai_r0"], r0_o["p_defer_pr_r0"],
                        torch.from_numpy(ts_e[:, 0]).to(device), torch.from_numpy(ts_e[:, 1]).to(device),
                    )
                    sh_logits.append(la.float().cpu().numpy())
            sh_lg_np = np.concatenate(sh_logits, axis=0)
            p_sh_raw = expit(np.clip(sh_lg_np.astype(np.float64) / max(0.05, t_ai), -30.0, 30.0))
            p_sh_cal = apply_spline_temp_lut(p_sh_raw, lut_ai_full) if lut_ai_full is not None else p_sh_raw
            for (tx, _), pv in zip(short_m_tx, p_sh_cal):
                meta_prob_cache[tx] = float(pv)
        if long_m_tx:
            for tx, oo in zip(long_m_tx, eng.predict_batch(long_m_tx, max_batch=32, force_full=True)):
                meta_prob_cache[tx] = float(oo["prob_ai"])

    meta11_summary: dict[str, Any] = {"enabled": False, "pass": True}
    if m11_rows_sliced:
        p_m11 = np.array([meta_prob_cache[str(r["text"])] for r in m11_rows_sliced], dtype=np.float64)
        meta11_summary = fit_and_export_meta11_head_v210(
            args.out, args.meta11_train_jsonl, version, engine=eng, smoke_test=args.smoke_test, precomputed_prob_ai=p_m11,
        )
    meta_v2_summary: dict[str, Any] = {"enabled": False, "pass": True}
    if mv2_rows_sliced:
        p_mv2 = np.array([meta_prob_cache[str(r["text"])] for r in mv2_rows_sliced], dtype=np.float64)
        meta_v2_summary = fit_and_export_meta_v2_head(
            args.out, args.meta_v2_train_jsonl, version, engine=eng, smoke_test=args.smoke_test, precomputed_prob_ai=p_mv2, peer_ood_temp=1.6,
            soft_clamp_max=float(args.meta_v2_soft_clamp_max), oof_tune=bool(args.oof_tune_meta_v2),
        )

    ci_gates = run_v210_ci_gates(model, tokenizer, export_rep, args.out, device, charlm=full_charlm, engine=eng)

    # Lightweight long-doc human audit comparing DynaSeam (force_full=True) vs single-window
    long_hu_fit = [r for r in fit_rows if len(r["text"]) >= long_trig and float(r.get("y_ai", 1.0)) < 0.5][:64]
    long_doc_audit: dict[str, Any] = {"n_long_hu_fit": len(long_hu_fit)}
    if long_hu_fit:
        l_preds = eng.predict_batch([r["text"] for r in long_hu_fit], max_batch=32, force_full=True)
        l_lg = np.array([float(o["logit_ai"]) for o in l_preds], dtype=np.float64)
        l_pr = np.array([float(o["prob_ai"]) for o in l_preds], dtype=np.float64)
        long_doc_audit.update({
            "max_logit_ai": round(float(l_lg.max()), 4),
            "mean_logit_ai": round(float(l_lg.mean()), 4),
            "fp50_cnt": int((l_pr >= 0.50).sum()),
        })

    # Live 3-Tier Cascade Engine Probe on `cal_cert_old`
    n_co = len(cal_cert_old)
    live_probe_texts = [r["text"] for r in cal_cert_old[: min(128, n_co)]]
    t_live0 = time.perf_counter()
    live_preds = eng.predict_batch(live_probe_texts, max_batch=32, force_full=False) if live_probe_texts else []
    live_ms = (time.perf_counter() - t_live0) * 1000.0
    rung_counts = Counter(f"ai{o['exit_tier_ai']}_pr{o['exit_tier_promo']}" for o in live_preds)
    live_probe = {
        "n": len(live_preds),
        "elapsed_ms": round(live_ms, 2),
        "ms_per_item": round(live_ms / max(1, len(live_preds)), 3),
        "exit_r0_both": sum(1 for o in live_preds if o["exit_tier_ai"] == 0 and o["exit_tier_promo"] == 0),
        "exit_t1_any": sum(1 for o in live_preds if o["exit_tier_ai"] == 1 or o["exit_tier_promo"] == 1),
        "exit_t2_any": sum(1 for o in live_preds if o["exit_tier_ai"] >= 2 or o["exit_tier_promo"] >= 2),
        "rung_hist": dict(rung_counts),
    }

    final_old_ev = _sel_metric_v204(y_cert_old, p_cert["logit_ai"][:n_co])
    final_new_ev = _sel_metric_v204(y_cert_new, p_cert["logit_ai"][n_co:], hard_neg_mask=hn_cert_new) if cal_cert_new else {}

    report = {
        "version": version,
        "arch": arch_key,
        "warmstart_summary": ws_rep,
        "next_fp16_master": str(next_fp16_p),
        "targeted_stats": new_stats,
        "split_counts": {
            "train_new": len(train_new),
            "cal_fit_new": len(cal_fit_new),
            "cal_cert_new": len(cal_cert_new),
            "replay_clean": len(replay_clean),
            "hard_replay_pool": len(hard_replay_pool),
            "cf_pairs": len(cf_pairs),
            "t2_soft_rows": len(t2_soft_rows),
            "deep_hard_errs": len(deep_hard_errs),
            "r0_hard_errs": len(r0_hard_errs),
        },
        "t2_soft_stats": t2_soft_stats,
        "post_deep_r0_report": post_deep_r0_report,
        "v215_clean_cal_report": v215_clean_cal_report,
        "quarantine_stats": quarantine_stats,
        "teacher_cache_stats": teacher_cache_stats,
        "aux_teacher_cache_stats": aux_teacher_cache_stats,
        "teacher_v204_old_fit_audit": teacher_old_fit_audit,
        "aux_teacher_old_fit_audit": aux_teacher_old_fit_audit,
        "long_doc_audit": long_doc_audit,
        "cross_tier_band_cal": band_cal_cfg if enable_band_cal else {"enabled": False},
        "base_mgvz11_fit_audit": base_dual,
        "lp_mgvz11_fit_audit": lp_dual,
        "titan_guard_refit": titan_rep,
        "r0_wise_report": r0_wise_report,
        "auto_ship_winner": winner_name,
        "auto_ship_scores_on_fit": wise_scores,
        "adaptive_fusion_fit": fusion_fit_rep,
        "final_fused_old_cert": final_old_ev,
        "final_fused_new_cert": final_new_ev,
        "chosen_shift_damp": chosen_damp,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": r0_pr_pol,
        "tier1_exit_policy": tier1_pol,
        "live_3tier_probe": live_probe,
        "meta11_fusion_head": meta11_summary,
        "meta_v2_fusion_head": meta_v2_summary,
        "export": export_rep,
        "ci_gates": ci_gates,
        "release_gates": {
            "bootable_within_budget": bool(export_rep["bootable_within_budget"]),
            "onnx_exact_pass": bool(export_rep["onnx_exact_pass"]),
            "ci_all_pass": bool(ci_gates["all_pass"]),
            "rung0_pr_ltt_enabled": bool(r0_pr_pol.get("enabled", False)),
            "tier1_exit_enabled": bool(tier1_pol.get("enabled", False)),
            "meta11_passed": bool(meta11_summary.get("pass", True)),
            "meta_v2_passed": bool(meta_v2_summary.get("pass", True)),
        },
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (args.out / f"metrics-{version}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v2.1.0 DONE] {version} | elapsed={report['elapsed_seconds']}s | winner={winner_name} | "
        f"old_cert={final_old_ev} | new_cert={final_new_ev} | r0_pr={r0_pr_pol['enabled']} t1={tier1_pol['enabled']} | "
        f"bootable={export_rep['bootable_mib']}/{max_boot_mib} MiB | CI={ci_gates['passed']}/{ci_gates['total']} PASS={ci_gates['all_pass']} | "
        f"Forb={export_rep['forbidden_ops_total']}",
        flush=True,
    )
    if not all(report["release_gates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
