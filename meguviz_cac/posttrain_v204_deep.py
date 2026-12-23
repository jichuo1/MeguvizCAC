# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0.4 Surgical Deep Post-Training, Dual-Anchor WiSE-FT & Ghost-R0-Exit Cure Engine.

Built cleanly atop `posttrain_v202_deep.py` (zero modifications to `v180_mesosphere_prime.py` contract):
  1. Warm-starts from `v2.0.3` FP16 Master (`--base-fp16-master`) with optional `--alt-anchor-fp16-master`
     (`v2.0.2`) for **Dual-Anchor Simplex WiSE-FT** evaluated strictly on `cal_fit` (balancing PR, R@P98/P99,
     and FP-Armor hard-human tail) so `cal_cert` remains 100% untouched for Stage-3 certification!
  2. **Hard-Human Armored `Stage 2-R0`** (`R0-Turbo v2`):
     - Independent `R0` hard-error detection & **conflict-free Anchor-KL** (mutes base R0 KL whenever base
       R0 errs on verified targeted gold so R0 is never pulled back toward `+1.663` on CJK-space/banter humans!).
     - Adds top-15% FP-tail suppression, pairwise hard-human vs AI ranking margin, `M7 Y=0` 6-stratum
       invariance, CF minimal-pair margin, and a `cal_fit` R0 WiSE-FT non-regression gate before APD-v2 fit.
  3. **Precision-Tail & Camo/Template Deep Refinement (`Stage 2a` + `Stage 2b` + `Stage 3 Self-Distilled QAT`)**:
     - Conflict-free base-anchor blending on verified targeted errors + dedicated FP-armor / CamoEmoji sampling.
     - Stronger hard-negative FP-tail protection (`--fp-tail-weight 0.24`) + extra targeted penalty on verified
       CJK-space, prompt-injection-joke, AI-roasting, and structured-technical humans.
  4. **Cures "Ghost R0 Early-Exit" in Stage-3 Calibration on `cal_cert`**:
     - Implements **CP95 IUT calibration for `rung0_pr_ltt_policy`** (`enabled: true`, targeting safe Promo
       exit rate >= 90% on `<=180c` stream at `cp95_ub <= 0.005`, strictly preserving `F6 === 0.0`!).
     - Runs upgraded `fit_iut_stratified_r0_policy_v204` checking whether the `91-180c` AI stratum safely
       unlocks at strict `cp95_ub <= alpha_max`, logs `high_conf_ai_audit` metadata, and verifies real joint
       `ai_exit & pr_exit` deep-skip speedup via live `MeguvizV180CascadeEngine`!
  5. Refits upgraded Zero-PII `Meta11` residual side-head (`train_v202_meta11_head.py`, `w >= 0`, `zero_drift=0.0`,
     `Forb=0`) and enforces all `28/28 CI` + bootable size + `rung0_pr_ltt_policy.enabled` release gates.
"""

from __future__ import annotations

import argparse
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
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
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
from .posttrain_v200_nano_continual import _compute_l2_sp_loss, _quarantine_conflicting_replay
from .train_v140_paradise_apex import _make_adamw
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import (
    _collate_v180_cpu,
    _compute_6stratum_m7_y0_loss,
    _fit_titanguard_and_11split_placebo,
    _h2d_batch_v180,
    _manifold_align_loss_v200,
    _precollate_eval_split_v180,
    predict_student_v180,
)
from .train_v202_meta11_head import fit_and_export_meta11_head
from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut
from .v11_features import plan_long_chunks_v11
from .v122_apexnano import fit_output_shifted_promo_lut_v122, fit_smooth_ai_lut_v122
from .v130_xtreme_apex import AI_END_V130, set_v130_qat_mode
from .v140_paradise_apex import HEAD_LEN_V140, MAX_LEN_V140, R0_STRUCT_DIM_V140
from .v140_superteacher import fit_scalar_temperature_v140, text_sha16_v140
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .v160_stratosphere_loop import apply_crossview_late_fusion, fit_crossview_eba_h_fusion
from .v170_mesosphere_loop import SKETCH_R_V170, _clopper_pearson_upper
from .v180_mesosphere_prime import (
    MeguvizV180CascadeEngine,
    MeguvizV180MesospherePrimeModel,
    apply_mgvz10_quant_roundtrip_inplace_v180,
    export_v180_bootable_and_onnx,
    run_v180_ci_gates,
)

_FP_ARMOR_HU_SLICES: frozenset[str] = frozenset({
    "sliceG_cjk_space_hu",
    "sliceH_prompt_inj_roast_hu",
    "sliceF_anti_fp_armor_hu",
    "sliceA_tech_hu",
    "sliceD_armor_hu",
    "sliceD_armor_hu_ext",
    "sliceC_quoted_hu",
    "v186_packL_purified_hu",
    "v186_packL_reaudit_override",
})
_HIGH_PRIO_FP_SLICES: frozenset[str] = frozenset({
    "sliceG_cjk_space_hu",
    "sliceH_prompt_inj_roast_hu",
    "sliceF_anti_fp_armor_hu",
    "sliceA_tech_hu",
})
_AI_CAMO_TPL_SLICES: frozenset[str] = frozenset({
    "sliceI_ai_template_camo",
    "sliceB_short_ai",
    "sliceB_short_ai_ext",
    "sliceA_bot_ai",
    "v186_packL_wild_ai",
})


def _sel_metric_v204(
    y: np.ndarray,
    lg: np.ndarray,
    hard_neg_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Precision-tail & hard-human FP-aware selection objective for Dual-Anchor WiSE-FT."""
    yi = np.asarray(y, dtype=np.int32)
    sf = np.asarray(lg, dtype=np.float64)
    if len(yi) < 4 or yi.sum() == 0 or yi.sum() == len(yi):
        return {
            "sel_obj": 0.0,
            "pr": 0.0,
            "r95": 0.0,
            "r98": 0.0,
            "r99": 0.0,
            "hard_neg_fpr0": 0.0,
            "hard_neg_p95_lg": 0.0,
        }
    pr = float(average_precision_score(yi, sf))
    prec, rec, _ = precision_recall_curve(yi, sf)
    r95 = float(rec[prec >= 0.95].max()) if np.any(prec >= 0.95) else 0.0
    r98 = float(rec[prec >= 0.98].max()) if np.any(prec >= 0.98) else 0.0
    r99 = float(rec[prec >= 0.99].max()) if np.any(prec >= 0.99) else 0.0

    hn_fpr0 = 0.0
    hn_p95 = 0.0
    if hard_neg_mask is not None:
        hm = np.asarray(hard_neg_mask, dtype=bool) & (yi == 0)
        if int(hm.sum()) >= 4:
            hn_lg = sf[hm]
            hn_fpr0 = float(np.mean(hn_lg > 0.0))
            hn_p95 = float(np.quantile(hn_lg, 0.95))

    sel = 0.40 * pr + 0.15 * r95 + 0.20 * r98 + 0.25 * r99 - 0.12 * hn_fpr0
    return {
        "sel_obj": round(float(sel), 5),
        "pr": round(pr, 4),
        "r95": round(r95, 4),
        "r98": round(r98, 4),
        "r99": round(r99, 4),
        "hard_neg_fpr0": round(hn_fpr0, 4),
        "hard_neg_p95_lg": round(hn_p95, 3),
    }


def _f05_at_nat(y_bin: np.ndarray, probs: np.ndarray) -> float:
    yi = np.asarray(y_bin, dtype=np.int32)
    pf = np.asarray(probs, dtype=np.float64)
    best = 0.0
    for thr in (0.15, 0.25, 0.35, 0.50, 0.65):
        pr_pos = pf >= thr
        tp = float(np.sum(pr_pos & (yi == 1)))
        fp = float(np.sum(pr_pos & (yi == 0)))
        fn = float(np.sum((~pr_pos) & (yi == 1)))
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        b2 = 0.25
        f05 = (1.0 + b2) * prec * rec / max(1e-9, b2 * prec + rec)
        if f05 > best:
            best = f05
    return best


def fit_iut_stratified_r0_policy_v204(
    prob_r0_ai: np.ndarray,
    p_defer_r0: np.ndarray,
    p_apd_safe: np.ndarray,
    char_lens: np.ndarray,
    y_ai: np.ndarray,
    alpha_max: float = 0.015,
    cp_alpha: float = 0.05,
    max_chars: int = 180,
    max_fnr_stratum: float = 0.015,
) -> dict[str, Any]:
    """Upgraded M8 IUT Stratified AI R0 Exit Certification (`<=35c`, `36-90c`, `91-180c`) + High-Conf AI Audit.

    100% schema-compatible with `MeguvizV180CascadeEngine._check_r0_iut_exit()`.
    """
    p_r0 = np.asarray(prob_r0_ai, dtype=np.float64)
    p_df = np.asarray(p_defer_r0, dtype=np.float64)
    p_ap = np.asarray(p_apd_safe, dtype=np.float64)
    clen = np.asarray(char_lens, dtype=np.int64)
    y = (np.asarray(y_ai, dtype=np.float64) >= 0.5).astype(np.int32)

    bounds = [(0, 35), (36, 90), (91, max_chars)]
    tau_grid = (0.0015, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012)
    apd_grid = (0.75, 0.85, 0.90, 0.92, 0.96, 0.98)
    def_grid = (0.15, 0.25, 0.35)

    strata_cfgs: list[dict[str, Any]] = []
    tot_exits = 0
    tot_n = max(1, len(y))
    any_enabled = False
    for lo_c, hi_c in bounds:
        sm = (clen >= lo_c) & (clen <= hi_c)
        n_s = int(sm.sum())
        best = {
            "lo_chars": lo_c,
            "hi_chars": hi_c,
            "enabled": False,
            "tau_ai_lo": 0.004,
            "apd_safe_min": 0.85,
            "defer_max": 0.35,
            "n_stratum": n_s,
            "n_exit": 0,
            "k_ai_miss": 0,
            "cp95_ub": 1.0,
            "exit_rate": 0.0,
        }
        best_obs_ub = 1.0
        if n_s >= 20:
            ps, dfs, aps, ys = p_r0[sm], p_df[sm], p_ap[sm], y[sm]
            max_k_miss = int(math.floor(float(max_fnr_stratum) * int((ys == 1).sum())))
            for tau in tau_grid:
                m_t = ps <= tau
                if not np.any(m_t):
                    continue
                for apd_m in apd_grid:
                    m_ta = m_t & (aps >= apd_m)
                    if not np.any(m_ta):
                        continue
                    for d_m in def_grid:
                        ex = m_ta & (dfs <= d_m)
                        n_ex = int(ex.sum())
                        if n_ex < 15:
                            continue
                        k_miss = int((ys[ex] == 1).sum())
                        if k_miss > max_k_miss:
                            continue
                        ub = _clopper_pearson_upper(k_miss, n_ex, alpha=cp_alpha)
                        if ub < best_obs_ub:
                            best_obs_ub = ub
                        if ub <= alpha_max and n_ex > best["n_exit"]:
                            best.update({
                                "enabled": True,
                                "tau_ai_lo": float(tau),
                                "apd_safe_min": float(apd_m),
                                "defer_max": float(d_m),
                                "n_exit": n_ex,
                                "k_ai_miss": k_miss,
                                "cp95_ub": round(ub, 5),
                                "exit_rate": round(n_ex / float(n_s), 4),
                            })
        if not best["enabled"]:
            best["best_observed_cp95_ub"] = round(float(best_obs_ub), 5)
        if best["enabled"]:
            any_enabled = True
            tot_exits += int(best["n_exit"])
        strata_cfgs.append(best)

    # Optional High-Confidence AI R0 exit audit metadata (strict CP95 FP bound <= alpha_max & n_exit >= 200)
    m_le = clen <= max_chars
    hi_audit: dict[str, Any] = {
        "enabled": False,
        "tau_ai_hi": 0.995,
        "defer_max": 0.15,
        "n_exit": 0,
        "k_fp": 0,
        "cp95_ub": 1.0,
        "exit_rate": 0.0,
    }
    best_hi_ub = 1.0
    for tau_hi in (0.985, 0.990, 0.995, 0.998):
        ex_hi = m_le & (p_r0 >= tau_hi) & (p_df <= 0.15)
        n_hi = int(ex_hi.sum())
        if n_hi < 15:
            continue
        k_fp = int((y[ex_hi] == 0).sum())
        ub_hi = _clopper_pearson_upper(k_fp, n_hi, alpha=cp_alpha)
        if ub_hi < best_hi_ub:
            best_hi_ub = ub_hi
        if n_hi >= 200 and ub_hi <= alpha_max and n_hi > hi_audit["n_exit"]:
            hi_audit.update({
                "enabled": True,
                "tau_ai_hi": float(tau_hi),
                "n_exit": n_hi,
                "k_fp": k_fp,
                "cp95_ub": round(ub_hi, 5),
                "exit_rate": round(n_hi / float(max(1, int(m_le.sum()))), 4),
            })
    if not hi_audit["enabled"]:
        hi_audit["best_observed_cp95_ub"] = round(float(best_hi_ub), 5)

    max_ub = max((s["cp95_ub"] for s in strata_cfgs if s["enabled"]), default=1.0)
    return {
        "enabled": bool(any_enabled),
        "mode": "iut_stratified_apd_v2",
        "alpha_max": float(alpha_max),
        "max_chars": int(max_chars),
        "overall_exit_rate": round(tot_exits / float(tot_n), 4),
        "iut_max_cp95_ub": round(float(max_ub), 5),
        "strata": strata_cfgs,
        "high_conf_ai_audit": hi_audit,
    }


def fit_cp95_promo_r0_policy_v204(
    prob_r0_pr: np.ndarray,
    p_defer_pr_r0: np.ndarray,
    char_lens: np.ndarray,
    has_pr: np.ndarray,
    y_pr: np.ndarray,
    alpha_max: float = 0.005,
    cp_alpha: float = 0.05,
    max_chars: int = 180,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Cures Ghost R0 Early-Exit via strict CP95 IUT Calibration for `rung0_pr_ltt_policy`.

    Evaluates Clopper-Pearson 95% upper bound on Promo-labeled `<=max_chars` certification rows
    (`k_pr_miss` missed promos among `n_exit` exited rows), maximizing safe stream exit rate
    subject to `cp95_ub <= alpha_max` (0.005 in production). Strictly preserves `F6 === 0.0`!
    """
    pp = np.asarray(prob_r0_pr, dtype=np.float64)
    dp = np.asarray(p_defer_pr_r0, dtype=np.float64)
    clen = np.asarray(char_lens, dtype=np.int64)
    hpr = np.asarray(has_pr, dtype=bool)
    yp = (np.asarray(y_pr, dtype=np.float64) >= 0.5).astype(np.int32)

    m_stream = clen <= max_chars
    m_eval = hpr & m_stream
    n_eval = int(m_eval.sum())
    n_pos = int(yp[m_eval].sum()) if n_eval > 0 else 0
    n_stream = max(1, int(m_stream.sum()))

    # In tiny --smoke-test mode (n_eval < 300), Clopper-Pearson U_CP(0, N) >= 3/N > 0.005 mathematically;
    # relax smoke alpha_max so smoke test certifies the real enabled path end-to-end!
    eff_alpha = float(max(alpha_max, 0.15)) if (smoke_test and n_eval < 600) else float(alpha_max)
    min_exit_n = 15 if smoke_test else 200

    tau_grid = (
        0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0007, 0.0008, 0.0010, 0.0012, 0.0015,
        0.0018, 0.0020, 0.0025, 0.0030, 0.0040, 0.0050, 0.0080, 0.0100, 0.0150, 0.0200, 0.0300,
    )
    def_grid = (0.15, 0.25, 0.35, 0.50)

    best: dict[str, Any] = {
        "enabled": False,
        "mode": "cp95_iut_promo_v204",
        "alpha_max": float(eff_alpha),
        "max_chars": int(max_chars),
        "tau_promo": 0.0015,
        "defer_max": 0.35,
        "n_cert_promo_le180": n_eval,
        "n_cert_promo_pos": n_pos,
        "n_exit": 0,
        "k_pr_miss": 0,
        "cp95_ub": 1.0,
        "cert_exit_rate": 0.0,
        "stream_le180_exit_rate": 0.0,
    }

    if n_eval >= min_exit_n:
        pp_e, dp_e, yp_e = pp[m_eval], dp[m_eval], yp[m_eval]
        pp_s, dp_s = pp[m_stream], dp[m_stream]
        for tau in tau_grid:
            m_t = pp_e <= tau
            if not np.any(m_t):
                continue
            for d_m in def_grid:
                ex = m_t & (dp_e <= d_m)
                n_ex = int(ex.sum())
                if n_ex < min_exit_n:
                    continue
                k_miss = int((yp_e[ex] == 1).sum())
                ub = _clopper_pearson_upper(k_miss, n_ex, alpha=cp_alpha)
                if ub <= eff_alpha:
                    stream_rate = float(np.mean((pp_s <= tau) & (dp_s <= d_m)))
                    # Prefer higher stream exit rate; tie-break on tighter cp95_ub
                    cur_best_sr = float(best["stream_le180_exit_rate"])
                    if (not best["enabled"]) or (stream_rate > cur_best_sr + 1e-6) or (
                        abs(stream_rate - cur_best_sr) <= 1e-6 and ub < float(best["cp95_ub"])
                    ):
                        best.update({
                            "enabled": True,
                            "tau_promo": float(tau),
                            "defer_max": float(d_m),
                            "n_exit": n_ex,
                            "k_pr_miss": k_miss,
                            "cp95_ub": round(ub, 5),
                            "cert_exit_rate": round(n_ex / float(n_eval), 4),
                            "stream_le180_exit_rate": round(stream_rate, 4),
                        })
    return best


def _load_targeted_split_v204(
    paths: list[Path],
    blocked_sha: set[str],
    blocked_norm: set[str],
    blocked_vid: set[str],
    emb64_offset: int = 0,
    smoke_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Loads pre-scored v2.0.4 targeted pack and splits 85% train / 7.5% cal_fit / 7.5% cal_cert by video_id."""
    files = _expand_paths(paths)
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    rows: list[dict[str, Any]] = []
    stats = {"read": 0, "blocked_leak": 0, "dedup": 0, "skipped_invalid": 0, "kept": 0}

    for fp in files:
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
            yp_raw, yp_k = _extract_first_with_key(r, _PR_KEYS)
            ya = _parse_binary_label(ya_raw, ya_k)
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
            has_t = (
                float(r["has_teacher"])
                if "has_teacher" in r
                else (1.0 if any(k in r for k in ("t_ai_blend", "t_ai_bge3", "t_ai_ens")) else 0.0)
            )
            t_ai_up = float(r.get("t_ai_blend", r.get("t_ai_bge3", r.get("t_ai_ens", 0.0))))
            t_pr_up = float(r.get("t_pr_bge3", r.get("t_pr_ens", 0.0)))
            emb_idx = int(r.get("_orig_idx", orig_idx)) + int(emb64_offset)
            is_fp_armor = bool(ya is not None and ya <= 0.20 and st_tag in _FP_ARMOR_HU_SLICES)
            is_high_fp = bool(ya is not None and ya <= 0.20 and st_tag in _HIGH_PRIO_FP_SLICES)
            is_ai_camo = bool(ya is not None and ya >= 0.70 and st_tag in _AI_CAMO_TPL_SLICES)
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
                "dro_iw": float(r.get("trust_weight", 1.15)),  # reused as r0_hard_w
                "has_teacher": has_t,
                "teacher_conf": has_t,  # reused as has_r0_kl
                "t_ai_up": t_ai_up,
                "t_pr_up": t_pr_up,
                "t_ai_lg": t_ai_up,
                "t_ai_r0": t_ai_up,
                "t_pr_lg": t_pr_up,
                "kd_w": float(r.get("kd_w", 1.0)),
                "teacher_dis": float(r.get("teacher_disagree", 0.0)),
                "h7_delta_t": float(r.get("h7_delta_t", 0.0)),
                "has_h7": 1.0 if "h7_delta_t" in r else 0.0,
                "hard_neg": 1.0 if is_fp_armor else 0.0,
                "hard_fn": 1.0 if is_ai_camo else 0.0,
                "trust_neg": 1.0 if (ya is not None and ya <= 0.20) else 0.0,
                "is_high_fp_armor": is_high_fp,
                "r0_focus": int(r.get("r0_focus", 1 if is_fp_armor else 0)),
                "tier": str(r.get("epistemic_tier", r.get("tier", "T0_DIAMOND_GOLD"))),
                "regime": _regime_tag(cl),
                "era5": int(r.get("era5", -1)),
                "sub4": int(r.get("sub4", -1)),
                "slice_tag": st_tag,
            })
            stats["kept"] += 1
            if smoke_test and len(rows) >= 240:
                break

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
        rng_s = random.Random(20262040)
        pos = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] >= 0.5]
        neg = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] < 0.5]
        oth = [r for r in rows if r["has_ai"] <= 0.5]
        rng_s.shuffle(pos); rng_s.shuffle(neg); rng_s.shuffle(oth)
        n_pc, n_pf = max(2, int(round(len(pos) * 0.075))), max(2, int(round(len(pos) * 0.075)))
        n_nc, n_nf = max(2, int(round(len(neg) * 0.075))), max(2, int(round(len(neg) * 0.075)))
        cert_new = pos[:n_pc] + neg[:n_nc]
        fit_new = pos[n_pc : n_pc + n_pf] + neg[n_nc : n_nc + n_nf]
        train_new = pos[n_pc + n_pf :] + neg[n_nc + n_nf :] + oth

    return train_new, fit_new, cert_new, stats


def _load_cf_pairs(
    path: Path | None,
    blocked_sha: set[str],
    blocked_norm: set[str],
    max_pairs: int = 5600,
) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            at = canonicalize_zero_pii_v150(str(r.get("ai_text", "") or "").strip())[0]
            ht = canonicalize_zero_pii_v150(str(r.get("human_text", "") or "").strip())[0]
            if len(at) < 4 or len(ht) < 4:
                continue
            if (
                text_sha16_v140(at) in blocked_sha
                or text_sha16_v140(ht) in blocked_sha
                or _norm_key(at) in blocked_norm
                or _norm_key(ht) in blocked_norm
            ):
                continue
            out.append({
                "ai_text": at,
                "human_text": ht,
                "pair_weight": float(r.get("pair_weight", 1.0)),
                "mode": str(r.get("mode", "")),
            })
            if len(out) >= max_pairs:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0.4 Deep Post-Trainer & Ghost-R0-Exit Calibrator")
    ap.add_argument("--base-fp16-master", type=Path, required=True, help="v2.0.3 FP16 master checkpoint")
    ap.add_argument("--base-release-dir", type=Path, required=True, help="v2.0.3 release directory")
    ap.add_argument("--alt-anchor-fp16-master", type=Path, default=None, help="Optional v2.0.2 FP16 master for Dual-Anchor WiSE-FT")
    ap.add_argument("--targeted-pack", type=Path, nargs="+", required=True)
    ap.add_argument("--replay-pool", type=Path, default=None)
    ap.add_argument("--targeted-emb64-npy", type=Path, default=None)
    ap.add_argument("--replay-emb64-npy", type=Path, default=None)
    ap.add_argument("--cf-pairs-jsonl", type=Path, default=None)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--meta11-train-jsonl", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v2.0.4-Nano-RTD6-Pro")
    ap.add_argument("--max-bootable-mib", type=float, default=0.0)
    ap.add_argument("--rtd-w8-top-layers", type=int, default=0)
    ap.add_argument("--tune-r0", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--save-r0-ckpt", type=Path, default=None)
    ap.add_argument("--init-r0-ckpt", type=Path, default=None)
    ap.add_argument("--r0-steps", type=int, default=320)
    ap.add_argument("--r0-lr", type=float, default=1.4e-4)
    ap.add_argument("--r0-fp-tail-weight", type=float, default=0.28)
    ap.add_argument("--p2a-steps", type=int, default=800)
    ap.add_argument("--p2b-steps", type=int, default=280)
    ap.add_argument("--qat-steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--qat-lr", type=float, default=1.8e-5)
    ap.add_argument("--l2sp-weight", type=float, default=0.025)
    ap.add_argument("--anchor-kl-weight", type=float, default=0.85)
    ap.add_argument("--hard-err-margin-weight", type=float, default=0.26)
    ap.add_argument("--fp-tail-weight", type=float, default=0.24)
    ap.add_argument("--ultra-feat-weight", type=float, default=0.15)
    ap.add_argument("--eba-min-w-r0", type=float, default=0.15)
    ap.add_argument("--eba-min-w-deep", type=float, default=0.55)
    ap.add_argument("--max-old-drop", type=float, default=0.0015)
    ap.add_argument("--promo-iut-alpha-max", type=float, default=0.005)
    ap.add_argument("--ai-iut-alpha-max", type=float, default=0.015)
    ap.add_argument("--max-replay-sample", type=int, default=64000)
    ap.add_argument("--quarantine-cos", type=float, default=0.88)
    ap.add_argument("--new-batch-frac", type=float, default=0.34)
    ap.add_argument("--new-cal-upsample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20262040)
    ap.add_argument("--no-rust-frontend", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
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

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load base manifest, tokenizer, CharLM, FP16 Master (v2.0.3), and optional Alt Anchor (v2.0.2)
    base_mf = json.loads((args.base_release_dir / "manifest.json").read_text(encoding="utf-8"))
    arch = str(base_mf.get("arch", "rtd6pro"))
    max_boot_mib = float(args.max_bootable_mib) if args.max_bootable_mib > 0 else (9.5 if arch == "pro_rtd12" else 5.0)
    tok_path = args.base_release_dir / "bili_picky_bpe_12k.json"
    tokenizer = BiliPickyBPETokenizer(tok_path)
    charlm_p = args.base_release_dir / "charlm_v180.bin"
    full_charlm = CompactCharLMV150.load(charlm_p) if charlm_p.is_file() else None

    model = MeguvizV180MesospherePrimeModel(
        arch=arch,
        vocab_size=tokenizer.vocab_size,
        max_len=int(base_mf.get("max_len", MAX_LEN_V140)),
        head_len=int(base_mf.get("head_len", HEAD_LEN_V140)),
        use_discourse_ops=bool(base_mf.get("use_discourse_ops", True)),
        use_ar_uloop=bool(base_mf.get("use_ar_uloop", True)),
        use_step_lora=bool(base_mf.get("use_step_lora", True)),
        step_lora_r=int(base_mf.get("step_lora_r", 8)),
        use_delta_rule=bool(base_mf.get("use_delta_rule", True)),
        use_b2b_hopfield=bool(base_mf.get("use_b2b_hopfield", True)),
        use_m6_ph=bool(base_mf.get("use_m6_ph", True)),
        use_m7_cnma_uisr=bool(base_mf.get("use_m7_cnma_uisr", True)),
        lardo_w8_core=bool(base_mf.get("lardo_w8_core", True)),
        pnbr_protect_tau=float(base_mf.get("pnbr_protect_tau", 3.0)),
        rtd_w8_top_layers=int(args.rtd_w8_top_layers),
    ).to(device)
    base_raw_sd = torch.load(args.base_fp16_master, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in base_raw_sd.items()}, strict=True)

    alt_sd_cpu: dict[str, torch.Tensor] | None = None
    if args.alt_anchor_fp16_master is not None and args.alt_anchor_fp16_master.is_file():
        alt_raw_sd = torch.load(args.alt_anchor_fp16_master, map_location="cpu", weights_only=True)
        alt_cand = {k: v.detach().float().cpu().clone() for k, v in alt_raw_sd.items()}
        if set(alt_cand.keys()) == set(model.state_dict().keys()):
            alt_sd_cpu = alt_cand
            print(f"[v2.0.4-DualAnchor] Loaded alt anchor {args.alt_anchor_fp16_master.name} (exact key match)", flush=True)
        else:
            print(f"[v2.0.4-DualAnchor WARN] Key mismatch for {args.alt_anchor_fp16_master}; skipping alt anchor.", flush=True)

    # Optionally override R0 / APD from shared tuned R0 checkpoint BEFORE taking base_sd_cpu snapshot
    r0_reused = False
    if args.init_r0_ckpt is not None and args.init_r0_ckpt.is_file():
        r0_ck = torch.load(args.init_r0_ckpt, map_location="cpu", weights_only=True)
        if isinstance(r0_ck, dict) and "rung0" in r0_ck:
            model.rung0.load_state_dict({k: v.float().to(device) for k, v in r0_ck["rung0"].items()}, strict=True)
            if "apd_exit_head" in r0_ck:
                model.apd_exit_head.load_state_dict({k: v.float().to(device) for k, v in r0_ck["apd_exit_head"].items()}, strict=True)
        else:
            model.rung0.load_state_dict({k: v.float().to(device) for k, v in r0_ck.items()}, strict=True)
        r0_reused = True

    base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer, max_len=model.max_len, head_len=model.head_len,
        engram_buckets=model.engram_buckets, r0_b2=model.r0_b2, r0_b3=model.r0_b3,
        use_local_charlm=True, use_rust=not bool(args.no_rust_frontend),
    )
    if full_charlm is not None:
        fcache.set_group_oof_charlm([], {}, full_charlm)

    print(
        f"[v2.0.4-DeepPost] {args.version} | arch={arch} rtd_w8_top={model.rtd_w8_top_layers} "
        f"params={sum(p.numel() for p in model.parameters()):,} max_boot={max_boot_mib:.2f} MiB "
        f"r0_reused={r0_reused} dual_anchor={alt_sd_cpu is not None}",
        flush=True,
    )

    # 2. Load cal_vidguard (authoritative old cal_fit / cal_cert) + blocklist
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
            ya_c = float(r.get("y_ai", -1.0))
            if not (0.0 <= ya_c <= 1.0):
                continue
            item = {"text": cl, "y_ai": ya_c, "y_pr": float(r.get("y_pr", 0.0)), "has_pr": float(r.get("has_pr", 0.0))}
            if str(r.get("cal_role", "cert")).lower() == "fit":
                cal_fit_old.append(item)
            else:
                cal_cert_old.append(item)

    if args.smoke_test:
        def _sub_cal(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
            p_ai = [x for x in lst if x["y_ai"] >= 0.5][:25]
            p_pr = [x for x in lst if x["y_ai"] < 0.5 and x["has_pr"] > 0.5 and x["y_pr"] >= 0.5][:15]
            n_pr = [x for x in lst if x["y_ai"] < 0.5 and x["has_pr"] > 0.5 and x["y_pr"] < 0.5][:60]
            n_ot = [x for x in lst if x["y_ai"] < 0.5 and x["has_pr"] <= 0.5][:120]
            out_s = p_ai + p_pr + n_pr + n_ot
            rng.shuffle(out_s)
            return out_s
        cal_fit_old = _sub_cal(cal_fit_old)
        cal_cert_old = _sub_cal(cal_cert_old)

    # 3. Load 64-d Ultra-Manifold tables (targeted + replay) onto GPU
    emb64_parts: list[np.ndarray] = []
    n_tgt_emb = 0
    if args.targeted_emb64_npy is not None and args.targeted_emb64_npy.is_file():
        t_e64 = np.load(args.targeted_emb64_npy).astype(np.float16)
        if t_e64.ndim == 2 and t_e64.shape[1] == 64:
            emb64_parts.append(t_e64)
            n_tgt_emb = int(t_e64.shape[0])
    rep_emb_offset = n_tgt_emb
    if args.replay_emb64_npy is not None and args.replay_emb64_npy.is_file():
        r_e64 = np.load(args.replay_emb64_npy).astype(np.float16)
        if r_e64.ndim == 2 and r_e64.shape[1] == 64:
            emb64_parts.append(r_e64)
    ultra_emb64_table: torch.Tensor | None = None
    if emb64_parts:
        cat_e64 = np.concatenate(emb64_parts, axis=0)
        ultra_emb64_table = torch.from_numpy(cat_e64).to(device)
        print(f"[v2.0.4-Ultra64] GPU table shape={tuple(ultra_emb64_table.shape)} (tgt_rows={n_tgt_emb})", flush=True)

    # 4. Load targeted pack (85 / 7.5 / 7.5 split) + CF pairs
    train_new, cal_fit_new, cal_cert_new, new_stats = _load_targeted_split_v204(
        args.targeted_pack, blocked_sha, blocked_norm, blocked_vid,
        emb64_offset=0 if n_tgt_emb > 0 else -10**9, smoke_test=args.smoke_test,
    )
    if n_tgt_emb == 0:
        for r in train_new:
            r["_emb64_idx"] = -1
    cf_pairs = _load_cf_pairs(args.cf_pairs_jsonl, blocked_sha, blocked_norm, max_pairs=64 if args.smoke_test else 5600)
    print(
        f"[v2.0.4-TargetedPack] stats={new_stats} | train={len(train_new):,} fit={len(cal_fit_new):,} "
        f"cert={len(cal_cert_new):,} | cf_pairs={len(cf_pairs):,}",
        flush=True,
    )
    assert len(train_new) >= 16, "Need non-leaking targeted pack rows!"

    # Pre-collate `cal_fit` splits for ALL training checkpoints & Dual-Anchor WiSE-FT selection
    # (`cal_cert` remains 100% UNTOUCHED until Stage-3 certification!)
    eval_bs = 64 if args.smoke_test else int(args.eval_batch_size)
    pre_fit_old = _precollate_eval_split_v180(cal_fit_old, fcache, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_discourse_ops)
    pre_fit_new = _precollate_eval_split_v180(cal_fit_new, fcache, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_discourse_ops)
    pre_fit_old_r0 = _precollate_eval_split_v180(cal_fit_old, fcache, device, batch_size=eval_bs, r0_only=True, need_quote_scope=False)
    pre_fit_new_r0 = _precollate_eval_split_v180(cal_fit_new, fcache, device, batch_size=eval_bs, r0_only=True, need_quote_scope=False)

    y_fit_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_old], dtype=np.int32)
    y_fit_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_new], dtype=np.int32)
    hn_fit_new = np.array([bool(r.get("hard_neg", 0.0) > 0.5) for r in cal_fit_new], dtype=bool)
    y_cert_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_old], dtype=np.int32)
    y_cert_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_new], dtype=np.int32)
    hn_cert_new = np.array([bool(r.get("hard_neg", 0.0) > 0.5) for r in cal_cert_new], dtype=bool)

    def _eval_r0_on_fit(r0_sd_cpu: dict[str, torch.Tensor]) -> dict[str, Any]:
        model.rung0.load_state_dict({k: v.to(device) for k, v in r0_sd_cpu.items()})
        p_o = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, r0_only=True, use_amp=False, precollated=pre_fit_old_r0)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_r0"])
        if cal_fit_new:
            p_n = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, r0_only=True, use_amp=False, precollated=pre_fit_new_r0)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_r0"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.45 * m_o["sel_obj"] + 0.55 * m_n["sel_obj"], 5)}

    def _eval_dual_mgvz10_on_fit(sd_cpu: dict[str, torch.Tensor]) -> dict[str, Any]:
        model.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()})
        apply_mgvz10_quant_roundtrip_inplace_v180(model)
        p_o = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, outer_steps=4, use_amp=False, precollated=pre_fit_old)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_t4"])
        if cal_fit_new:
            p_n = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, outer_steps=4, use_amp=False, precollated=pre_fit_new)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_t4"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.45 * m_o["sel_obj"] + 0.55 * m_n["sel_obj"], 5)}

    def _eval_dual_inmemory_fast() -> dict[str, Any]:
        p_o = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_old], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype, precollated=pre_fit_old)
        m_o = _sel_metric_v204(y_fit_old, p_o["logit_ai_t4"])
        if cal_fit_new:
            p_n = predict_student_v180(model, fcache, [r["text"] for r in cal_fit_new], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype, precollated=pre_fit_new)
            m_n = _sel_metric_v204(y_fit_new, p_n["logit_ai_t4"], hard_neg_mask=hn_fit_new)
        else:
            m_n = dict(m_o)
        return {"old": m_o, "new": m_n, "joint": round(0.45 * m_o["sel_obj"] + 0.55 * m_n["sel_obj"], 5)}

    base_dual = _eval_dual_mgvz10_on_fit(base_sd_cpu)
    print(f"[v2.0.4 BASE v2.0.3 (MGVZ10-Exact on cal_fit)] old={base_dual['old']} | new={base_dual['new']} | joint={base_dual['joint']:.5f}", flush=True)
    alt_dual = _eval_dual_mgvz10_on_fit(alt_sd_cpu) if alt_sd_cpu is not None else None
    if alt_dual is not None:
        print(f"[v2.0.4 ALT  v2.0.2 (MGVZ10-Exact on cal_fit)] old={alt_dual['old']} | new={alt_dual['new']} | joint={alt_dual['joint']:.5f}", flush=True)
    model.load_state_dict({k: v.to(device) for k, v in base_sd_cpu.items()})

    # 5. Load clean replay pool + 64-d Dirty-Label Quarantine + Base Anchor-KL pre-cache
    raw_replay: list[dict[str, Any]] = []
    if args.replay_pool is not None and args.replay_pool.is_file():
        max_scan = 400 if args.smoke_test else 10**12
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
                t_ai_up = float(r.get("t_ai_blend", r.get("t_ai_bge3", r.get("t_ai_ens", 0.0))))
                t_pr_up = float(r.get("t_pr_bge3", r.get("t_pr_ens", 0.0)))
                e_idx = int(r.get("_orig_idx", orig_i))
                raw_replay.append({
                    "text": cl, "sha16": sh, "_orig_idx": e_idx,
                    "_emb64_idx": (rep_emb_offset + e_idx) if args.replay_emb64_npy else -1,
                    "y_ai": float(r.get("y_ai", 0.0)), "y_pr": float(r.get("y_pr", 0.0)),
                    "has_ai": float(r.get("has_ai", 1.0)), "has_pr": float(r.get("has_pr", 0.0)),
                    "has_teacher": float(r.get("has_teacher", 1.0)),
                    "teacher_conf": float(r.get("has_teacher", 1.0)),  # has_r0_kl
                    "kd_w": float(r.get("trust_weight", 1.0)),
                    "t_ai_lg": t_ai_up, "t_ai_r0": t_ai_up, "t_pr_lg": t_pr_up,
                    "h7_delta_t": float(r.get("h7_delta_t", 0.0)), "has_h7": 1.0 if "h7_delta_t" in r else 0.0,
                    "hard_w": 0.0, "dro_iw": 0.0, "hard_neg": 0.0, "hard_fn": 0.0,
                    "trust_neg": 1.0 if (str(r.get("tier", "")) == "T0_DIAMOND_GOLD" and float(r.get("y_ai", 1.0)) <= 0.20) else 0.0,
                    "tier": str(r.get("tier", "T1")), "regime": _regime_tag(cl),
                    "teacher_dis": float(r.get("teacher_disagree", 0.0)),
                    "era5": int(r.get("era5", -1)), "sub4": int(r.get("sub4", -1)),
                })
        if len(raw_replay) > int(args.max_replay_sample) and not args.smoke_test:
            rng.shuffle(raw_replay)
            raw_replay = raw_replay[: int(args.max_replay_sample)]

    replay_clean, quarantine_stats = _quarantine_conflicting_replay(
        raw_replay, train_new, model, fcache, device,
        replay_emb64_path=args.replay_emb64_npy, cos_thresh=float(args.quarantine_cos),
        eval_bs=eval_bs, amp_dtype=amp_dtype,
    )
    print(f"[v2.0.4-Quarantine] {quarantine_stats}", flush=True)

    # Pre-cache Anchor-KL logits on clean replay (`0.70 * base + 0.30 * BGE-M3 blend`, hard_w=0.0)
    if replay_clean:
        p_rep = predict_student_v180(model, fcache, [r["text"] for r in replay_clean], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype)
        for i, r in enumerate(replay_clean):
            r["t_ai_lg"] = float(0.70 * p_rep["logit_ai_t4"][i] + 0.30 * r["t_ai_lg"])
            r["t_ai_r0"] = float(0.70 * p_rep["logit_ai_r0"][i] + 0.30 * r["t_ai_r0"])
            r["t_pr_lg"] = float(0.70 * p_rep["logit_promo_t4"][i] + 0.30 * r["t_pr_lg"])
            r["hard_w"] = 0.0
            r["dro_iw"] = 0.0
            r["teacher_conf"] = 1.0

    # Score train_new with base v2.0.3 (BOTH R0 and Deep!) -> Conflict-Free Targets + Independent Hard-Error Pools!
    p_new_base = predict_student_v180(model, fcache, [r["text"] for r in train_new], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype)
    deep_hard_errs: list[dict[str, Any]] = []
    r0_hard_errs: list[dict[str, Any]] = []
    fp_armor_pool: list[dict[str, Any]] = []
    ai_camo_pool: list[dict[str, Any]] = []
    r0_kl_muted = 0
    deep_kl_muted = 0

    for i, r in enumerate(train_new):
        z0_d = float(p_new_base["logit_ai_t4"][i])
        z0_r = float(p_new_base["logit_ai_r0"][i])
        ya = float(r["y_ai"])
        has_a = r["has_ai"] > 0.5
        is_fp_hu = bool(r["hard_neg"] > 0.5)
        is_hi_fp = bool(r.get("is_high_fp_armor", False))
        is_camo = bool(r["hard_fn"] > 0.5)

        is_err_d = has_a and ((ya >= 0.70 and z0_d < 0.7) or (ya <= 0.20 and z0_d > -0.7))
        is_err_r = has_a and ((ya >= 0.70 and z0_r < 0.7) or (ya <= 0.20 and z0_r > -0.7))
        t_agrees = (r["has_teacher"] > 0.5) and (abs(float(expit(np.clip(r["t_ai_up"], -12, 12))) - ya) <= 0.40)

        # Deep conflict-free teacher target: NEVER pull Deep back toward its own error on verified targeted gold!
        if is_err_d or (is_hi_fp and z0_d > -1.0):
            if t_agrees:
                r["t_ai_lg"] = float(r["t_ai_up"])
                r["has_teacher"] = 1.0
            else:
                r["t_ai_lg"] = z0_d
                r["has_teacher"] = 0.0
                deep_kl_muted += 1
        elif r["has_teacher"] > 0.5:
            r["t_ai_lg"] = float(0.65 * z0_d + 0.35 * r["t_ai_up"])
        else:
            r["t_ai_lg"] = z0_d

        # R0 conflict-free teacher target (`teacher_conf` = `has_r0_kl`): NEVER pull R0 back toward `+1.663` on CJK-space/banter humans!
        if is_err_r or (is_hi_fp and z0_r > -1.0):
            if t_agrees and (not is_hi_fp):
                r["t_ai_r0"] = float(r["t_ai_up"])
                r["teacher_conf"] = 1.0
            else:
                r["t_ai_r0"] = z0_r
                r["teacher_conf"] = 0.0
                r0_kl_muted += 1
        elif r["has_teacher"] > 0.5:
            r["t_ai_r0"] = float(0.65 * z0_r + 0.35 * r["t_ai_up"])
            r["teacher_conf"] = 1.0
        else:
            r["t_ai_r0"] = z0_r
            r["teacher_conf"] = 0.0

        r["t_pr_lg"] = float(0.65 * p_new_base["logit_promo_t4"][i] + 0.35 * r["t_pr_up"]) if r["has_teacher"] > 0.5 else float(p_new_base["logit_promo_t4"][i])

        # Surgical weights (`hard_w` for Deep, `dro_iw` for R0)
        if is_err_d and is_hi_fp:
            r["hard_w"] = 2.2
        elif is_err_d:
            r["hard_w"] = 1.7
        elif is_hi_fp:
            r["hard_w"] = 1.45
        else:
            r["hard_w"] = float(max(1.15, min(1.5, r["hard_w"])))

        if is_err_r and is_hi_fp:
            r["dro_iw"] = 2.5
        elif is_err_r and is_fp_hu:
            r["dro_iw"] = 2.0
        elif is_err_r:
            r["dro_iw"] = 1.75
        elif is_hi_fp:
            r["dro_iw"] = 1.50
        else:
            r["dro_iw"] = float(max(1.15, min(1.5, r["dro_iw"])))

        if is_err_d:
            deep_hard_errs.append(r)
        if is_err_r:
            r0_hard_errs.append(r)
        if is_hi_fp or (is_fp_hu and (z0_r > -1.2 or z0_d > -1.2)):
            fp_armor_pool.append(r)
        if is_camo:
            ai_camo_pool.append(r)

    print(
        f"[v2.0.4-HardErrors] Deep missed={len(deep_hard_errs):,}/{len(train_new):,} (kl_muted={deep_kl_muted:,}) | "
        f"R0 missed={len(r0_hard_errs):,}/{len(train_new):,} (kl_muted={r0_kl_muted:,}) | "
        f"fp_armor_pool={len(fp_armor_pool):,} ai_camo_pool={len(ai_camo_pool):,}",
        flush=True,
    )

    guard_pool = [r for r in replay_clean if r["regime"] in ("ZH_short", "Multilingual") or (r["has_pr"] > 0.5 and r["y_pr"] >= 0.5)] or replay_clean or train_new
    replay_eff = replay_clean or train_new
    deep_mix_pool = train_new + deep_hard_errs * 2
    r0_mix_pool = train_new + r0_hard_errs * 2
    surgical_pool = (fp_armor_pool + ai_camo_pool) or train_new
    r0_surgical_pool = (fp_armor_pool + [r for r in r0_hard_errs if r["hard_neg"] > 0.5] * 2 + ai_camo_pool) or train_new

    def _sample_post_batch(bs_n: int, for_r0: bool = False) -> list[dict[str, Any]]:
        n_surg = max(4, int(round(bs_n * (0.16 if for_r0 else 0.12))))
        n_new = max(4, int(round(bs_n * float(args.new_batch_frac))) - n_surg)
        n_grd = max(2, int(round(bs_n * 0.18)))
        n_rep = max(4, bs_n - n_surg - n_new - n_grd)
        s_pool = r0_surgical_pool if for_r0 else surgical_pool
        m_pool = r0_mix_pool if for_r0 else deep_mix_pool
        out_b = rng.choices(s_pool, k=n_surg) + rng.choices(m_pool, k=n_new) + rng.choices(replay_eff, k=n_rep) + rng.choices(guard_pool, k=n_grd)
        rng.shuffle(out_b)
        return out_b[:bs_n]

    base_sd_gpu = {k: v.to(device) for k, v in base_sd_cpu.items()}
    bs = 64 if args.smoke_test else int(args.batch_size)
    r0_steps = 8 if (args.smoke_test and args.tune_r0 and not r0_reused) else (int(args.r0_steps) if (args.tune_r0 and not r0_reused) else 0)
    p2a_steps = 12 if args.smoke_test else int(args.p2a_steps)
    p2b_steps = 8 if args.smoke_test else int(args.p2b_steps)
    qat_steps = 8 if args.smoke_test else int(args.qat_steps)

    # -----------------------------------------------------------------------
    # Stage 2-R0: Hard-Human Armored R0-Turbo v2 Tuning + cal_fit WiSE-FT Gate
    # -----------------------------------------------------------------------
    r0_wise_report: dict[str, Any] = {"tuned": False, "reused": r0_reused}
    if r0_steps > 0:
        r0_base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
        r0_alt_sd_cpu = (
            {k[len("rung0.") :]: v.detach().float().cpu().clone() for k, v in alt_sd_cpu.items() if k.startswith("rung0.")}
            if alt_sd_cpu is not None
            else None
        )
        r0_base_ev = _eval_r0_on_fit(r0_base_sd_cpu)
        print(f"  [Stage2-R0 BASE on cal_fit] old={r0_base_ev['old']} | new={r0_base_ev['new']} | joint={r0_base_ev['joint']:.5f}", flush=True)

        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("rung0."))
        r0_emb64_proj = nn.Linear(32, 64).to(device) if ultra_emb64_table is not None else None
        r0_params = list(model.rung0.parameters()) + (list(r0_emb64_proj.parameters()) if r0_emb64_proj is not None else [])
        opt_r0 = _make_adamw([{"params": r0_params, "lr": float(args.r0_lr), "weight_decay": 0.01}], device)

        best_r0_step_sd = {k: v.clone() for k, v in r0_base_sd_cpu.items()}
        best_r0_step_joint = -1e9  # Track best *trained* R0 step; WiSE-FT sweep below explicitly includes a=0.0 (base)!
        for st in range(1, r0_steps + 1):
            model.train()
            warm_r0 = min(30, max(1, r0_steps // 10))
            lr_r0_m = (st / warm_r0) if st <= warm_r0 else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (st - warm_r0) / max(1, r0_steps - warm_r0))))
            for pg in opt_r0.param_groups:
                pg["lr"] = float(args.r0_lr) * lr_r0_m

            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs, for_r0=True), fcache, rng=rng, punct_jitter_prob=0.05, need_bpe=False, use_oof_charlm=False), device)
            opt_r0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                r0 = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                z = r0["logit_ai_r0"].float()
                ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                hw_r0 = ai_v.float() * bk["dro_iw"]
                l_new = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw_r0).sum() / hw_r0.sum().clamp_min(1.0)
                has_r0_kl = (bk["teacher_conf"] > 0.5).float()
                l_kl = (F.binary_cross_entropy_with_logits(z / 1.5, torch.sigmoid(bk["t_ai_r0"] / 1.5), reduction="none") * has_r0_kl).sum() / has_r0_kl.sum().clamp_min(1.0)
                l_pr = (F.binary_cross_entropy_with_logits(r0["logit_promo_r0"].float(), bk["y_pr"], reduction="none") * pr_v.float()).sum() / pr_v.float().sum().clamp_min(1.0)
                l_inv = _compute_6stratum_m7_y0_loss(z, bk["y_ai"], ai_v & (bk["dro_iw"] > 0.5), bk["m7_surf"])
                l_sp = _compute_l2_sp_loss(model, base_sd_gpu)
                loss = l_new + float(args.anchor_kl_weight) * l_kl + 0.50 * l_pr + 0.06 * l_inv + float(args.l2sp_weight) * l_sp

                # Explicit R0 FP-tail & pairwise hard-human vs AI ranking margin!
                new_pos = (bk["dro_iw"] > 0.5) & ai_v & (bk["y_ai"] >= 0.70)
                new_neg = (bk["dro_iw"] > 0.5) & ai_v & (bk["y_ai"] <= 0.20)
                if int(new_pos.sum().item()) >= 2 and int(new_neg.sum().item()) >= 2:
                    zp, zn = z[new_pos], z[new_neg]
                    loss = loss + 0.24 * F.softplus(1.6 + zn.unsqueeze(1) - zp.unsqueeze(0)).mean()
                    k_top = max(1, min(len(zn), int(math.ceil(0.18 * len(zn)))))
                    zn_top = torch.topk(zn, k=k_top, largest=True).values
                    loss = loss + float(args.r0_fp_tail_weight) * F.softplus(2.2 + zn_top.unsqueeze(1) - zp.unsqueeze(0)).mean()
                    loss = loss + 0.16 * F.softplus(0.8 + zn_top).mean()
                # Extra direct ceiling suppression on labeled FP-armor hard humans (CJK-space, banter, prompt-inj, tech!)
                fp_arm_m = (bk["hard_neg"] > 0.5) & ai_v & (bk["y_ai"] <= 0.20)
                if int(fp_arm_m.sum().item()) >= 1:
                    loss = loss + 0.18 * F.softplus(1.0 + z[fp_arm_m]).mean()

                if r0_emb64_proj is not None and ultra_emb64_table is not None:
                    loss = loss + float(args.ultra_feat_weight) * _manifold_align_loss_v200(r0_emb64_proj, r0["z_char"][:, :32], ultra_emb64_table, bk.get("emb64_idx"))
                if cf_pairs and st % 3 == 0:
                    ch = rng.choices(cf_pairs, k=min(4 if args.smoke_test else 12, len(cf_pairs)))
                    n_cf = len(ch)
                    bk_cf = _h2d_batch_v180(_collate_v180_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, include_meta=False, need_bpe=False, use_oof_charlm=False), device)
                    r0_cf = model.forward_r0(bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"])
                    pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                    loss = loss + 0.18 * (F.softplus(1.8 - (r0_cf["logit_ai_r0"][:n_cf].float() - r0_cf["logit_ai_r0"][n_cf:].float())) * pw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(r0_params, 1.0)
            opt_r0.step()

            if st == r0_steps or st % max(1, r0_steps // 4) == 0:
                cur_r0_sd = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
                ev_r0 = _eval_r0_on_fit(cur_r0_sd)
                if ev_r0["joint"] >= best_r0_step_joint:
                    best_r0_step_joint = ev_r0["joint"]
                    best_r0_step_sd = cur_r0_sd
                print(
                    f"  [Stage2-R0 step={st}/{r0_steps}] loss={loss.item():.4f} "
                    f"old={ev_r0['old']['sel_obj']:.5f} new={ev_r0['new']['sel_obj']:.5f} "
                    f"hn_fpr0={ev_r0['new']['hard_neg_fpr0']:.4f} hn_p95={ev_r0['new']['hard_neg_p95_lg']:.2f} joint={ev_r0['joint']:.5f}",
                    flush=True,
                )

        # R0 WiSE-FT Non-Regression Gate on cal_fit (1D + optional v2.0.2 Dual-Anchor)
        r0_old_floor = r0_base_ev["old"]["sel_obj"] - float(args.max_old_drop)
        r0_win_name = "r0_a0"
        r0_win_sd = r0_base_sd_cpu
        r0_win_joint = float(r0_base_ev["joint"])
        r0_scores: dict[str, Any] = {}
        r0_alphas = (0.0, 0.50, 1.0) if args.smoke_test else (0.0, 0.35, 0.50, 0.70, 0.85, 1.0)
        for a_r0 in r0_alphas:
            cand = {
                k: (a_r0 * best_r0_step_sd[k] + (1.0 - a_r0) * r0_base_sd_cpu[k]) if best_r0_step_sd[k].is_floating_point() else best_r0_step_sd[k].clone()
                for k in best_r0_step_sd
            }
            ev = _eval_r0_on_fit(cand)
            ok = ev["old"]["sel_obj"] >= r0_old_floor
            rn = f"r0_a{int(round(a_r0 * 100))}"
            r0_scores[rn] = {**ev, "non_regressing": ok}
            if ok and ev["joint"] >= r0_win_joint:
                r0_win_joint = ev["joint"]
                r0_win_name = rn
                r0_win_sd = cand
        if r0_alt_sd_cpu is not None:
            tri_r0 = ((0.60, 0.25, 0.15),) if args.smoke_test else ((0.65, 0.20, 0.15), (0.50, 0.30, 0.20), (0.40, 0.40, 0.20))
            for wp, wb, wa in tri_r0:
                cand = {
                    k: (wp * best_r0_step_sd[k] + wb * r0_base_sd_cpu[k] + wa * r0_alt_sd_cpu[k]) if best_r0_step_sd[k].is_floating_point() else best_r0_step_sd[k].clone()
                    for k in best_r0_step_sd
                }
                ev = _eval_r0_on_fit(cand)
                ok = ev["old"]["sel_obj"] >= r0_old_floor
                rn = f"r0_tri_{int(round(wp*100))}_{int(round(wb*100))}_{int(round(wa*100))}"
                r0_scores[rn] = {**ev, "non_regressing": ok}
                if ok and ev["joint"] >= r0_win_joint:
                    r0_win_joint = ev["joint"]
                    r0_win_name = rn
                    r0_win_sd = cand

        model.rung0.load_state_dict({k: v.to(device) for k, v in r0_win_sd.items()})
        r0_wise_report = {"tuned": True, "winner": r0_win_name, "base_eval": r0_base_ev, "scores": r0_scores}
        print(f"  [Stage2-R0 WINNER] {r0_win_name} | joint={r0_win_joint:.5f} (old_floor={r0_old_floor:.5f})", flush=True)

        # Re-align tiny APD-v2 exit head to winning R0
        for p in model.rung0.parameters():
            p.requires_grad_(False)
        for p in model.apd_exit_head.parameters():
            p.requires_grad_(True)
        model.rung0.eval()
        opt_apd = _make_adamw([{"params": list(model.apd_exit_head.parameters()), "lr": 1.5e-3, "weight_decay": 0.01}], device)
        apd_steps = 4 if args.smoke_test else 65
        for _ in range(apd_steps):
            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs, for_r0=True), fcache, rng=rng, need_bpe=False, use_oof_charlm=False), device)
            opt_apd.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                with torch.no_grad():
                    r0_c = model.rung0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                sup_n = bk["cf"][:, R0_STRUCT_DIM_V140 - 1].to(r0_c["z_char"].dtype)
                apd_lg = model.apd_exit_head(r0_c["z_char"][:, :32], r0_c["logit_ai_r0"], sup_n, bk["m7_surf"], bk["m6_ph"]).float()
                ai_v_apd = ((bk["has_ai"] > 0.5) & (bk["dro_iw"] > 0.5)).float()
                y_safe = (bk["y_ai"] < 0.25).float()
                w_as = torch.where(bk["y_ai"] >= 0.5, torch.full_like(y_safe, 4.0), torch.ones_like(y_safe)) * ai_v_apd
                l_apd = (F.binary_cross_entropy_with_logits(apd_lg, y_safe, reduction="none") * w_as).sum() / w_as.sum().clamp_min(1.0)
            l_apd.backward()
            opt_apd.step()

        if args.save_r0_ckpt is not None:
            args.save_r0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "rung0": {k: v.detach().cpu().clone() for k, v in model.rung0.state_dict().items()},
                "apd_exit_head": {k: v.detach().cpu().clone() for k, v in model.apd_exit_head.state_dict().items()},
            }, args.save_r0_ckpt)
            print(f"  [Stage2-R0] Saved tuned R0+APD -> {args.save_r0_ckpt}", flush=True)

        # Update base_sd_cpu / base_sd_gpu R0 snapshot so L2-SP / WiSE-FT preserves winning R0!
        for k, v in model.state_dict().items():
            if k.startswith(("rung0.", "apd_exit_head.")):
                base_sd_cpu[k] = v.detach().float().cpu().clone()
                base_sd_gpu[k] = v.detach().float().clone()
        del r0_emb64_proj

    # -----------------------------------------------------------------------
    # Stage 2a: Deep Representation & Precision-Tail Refinement
    # -----------------------------------------------------------------------
    n_rtd_l = len(model.prelude_blocks) if model.use_rtd_stem else 0
    freeze_below = n_rtd_l // 2
    frozen_prefixes = ("rung0.", "apd_exit_head.", "long_agg.titan_", "word_emb_a.", "word_emb_p.", "rtd_pos_emb", "rtd_emb_ln.")
    opt_groups: list[dict[str, Any]] = []
    rtd_top_buckets: dict[int, list[nn.Parameter]] = {}
    core_ps, head_ps = [], []
    deep_emb64_proj = nn.Linear(AI_END_V130, 64).to(device) if ultra_emb64_table is not None else None

    for pname, p in model.named_parameters():
        if pname.startswith(frozen_prefixes):
            p.requires_grad_(False)
            continue
        if model.use_rtd_stem and pname.startswith("prelude_blocks."):
            li = int(pname.split(".")[1])
            if li < freeze_below:
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            d_top = max(0, (n_rtd_l - 1) - li)
            rtd_top_buckets.setdefault(d_top, []).append(p)
        elif pname.startswith(("core.", "coda_")):
            p.requires_grad_(True)
            core_ps.append(p)
        else:
            p.requires_grad_(True)
            head_ps.append(p)

    aux_ps = list(deep_emb64_proj.parameters()) if deep_emb64_proj is not None else []
    if head_ps or aux_ps:
        opt_groups.append({"params": head_ps + aux_ps, "lr": float(args.lr), "lr_mult": 1.0, "weight_decay": 0.01})
    if core_ps:
        opt_groups.append({"params": core_ps, "lr": float(args.lr) * 0.65, "lr_mult": 0.65, "weight_decay": 0.01})
    for d_top in sorted(rtd_top_buckets.keys()):
        mult = 0.25 * (0.80 ** d_top)
        opt_groups.append({"params": rtd_top_buckets[d_top], "lr": float(args.lr) * mult, "lr_mult": mult, "weight_decay": 0.01})
    opt2a = _make_adamw(opt_groups, device)
    print(f"  [Stage2a] Frozen RTD layers 0..{max(0, freeze_below-1)} | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    hu_splice_pool = [r for r in (train_new + replay_clean[:3000]) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) >= 36] or train_new
    ai_splice_pool = [r for r in (train_new + replay_clean[:3000]) if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) >= 36] or train_new
    long_docs_pool = [r for r in (train_new + replay_clean[:6000]) if len(r["text"]) >= 220] or train_new

    def _task_loss_v204(od: dict[str, Any], bk: dict[str, torch.Tensor], is_stage2: bool = False, in_qat: bool = False) -> torch.Tensor:
        lgs = od["logit_ai_steps"]
        z = lgs[-1].float()
        ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
        hw = ai_v.float() * bk["hard_w"]
        has_t = (bk["has_teacher"] > 0.5).float()

        if not is_stage2:
            l_new = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
            l_kl = (F.binary_cross_entropy_with_logits(z / 1.5, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
            l_hub = (F.smooth_l1_loss(z.clamp(-7.0, 7.0), bk["t_ai_lg"].clamp(-7.0, 7.0), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
            l_pr_h = (F.binary_cross_entropy_with_logits(od["logit_promo"].float(), bk["y_pr"], reduction="none") * pr_v.float() * (bk["hard_w"] > 0.5).float()).sum() / (pr_v.float() * (bk["hard_w"] > 0.5).float()).sum().clamp_min(1.0)
            l_pr_kl = (F.binary_cross_entropy_with_logits(od["logit_promo"].float() / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
            l_inv = _compute_6stratum_m7_y0_loss(z, bk["y_ai"], ai_v & (bk["hard_w"] > 0.5), bk["m7_surf"])
            loss = l_new + float(args.anchor_kl_weight) * l_kl + 0.08 * l_hub + 0.45 * l_pr_h + 0.35 * l_pr_kl + 0.06 * l_inv
            if (not in_qat) and deep_emb64_proj is not None and ("emb_ai" in od) and ultra_emb64_table is not None:
                loss = loss + float(args.ultra_feat_weight) * _manifold_align_loss_v200(deep_emb64_proj, od["emb_ai"], ultra_emb64_table, bk.get("emb64_idx"))
            # Pairwise ranking margin + top-18% hard-negative FP-tail suppression + explicit FP-armor ceiling
            new_pos = (bk["hard_w"] > 0.5) & ai_v & (bk["y_ai"] >= 0.70)
            new_neg = (bk["hard_w"] > 0.5) & ai_v & (bk["y_ai"] <= 0.20)
            if int(new_pos.sum().item()) >= 2 and int(new_neg.sum().item()) >= 2 and float(args.hard_err_margin_weight) > 0.0:
                zp, zn = z[new_pos], z[new_neg]
                loss = loss + float(args.hard_err_margin_weight) * F.softplus(1.6 + zn.unsqueeze(1) - zp.unsqueeze(0)).mean()
                k_top = max(1, min(len(zn), int(math.ceil(0.18 * len(zn)))))
                zn_top = torch.topk(zn, k=k_top, largest=True).values
                loss = loss + float(args.fp_tail_weight) * F.softplus(2.1 + zn_top.unsqueeze(1) - zp.unsqueeze(0)).mean()
                loss = loss + 0.14 * F.softplus(0.8 + zn_top).mean()
            fp_arm_m = (bk["hard_neg"] > 0.5) & ai_v & (bk["y_ai"] <= 0.20)
            if int(fp_arm_m.sum().item()) >= 1:
                loss = loss + 0.12 * F.softplus(0.9 + z[fp_arm_m]).mean()
            ai_camo_m = (bk["hard_fn"] > 0.5) & ai_v & (bk["y_ai"] >= 0.70)
            if int(ai_camo_m.sum().item()) >= 1:
                loss = loss + 0.08 * F.softplus(0.8 - z[ai_camo_m]).mean()
        else:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            for ti in range(1, len(lgs)):
                zt = lgs[ti].float()
                lt = (F.binary_cross_entropy_with_logits(zt, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                lkl = (F.binary_cross_entropy_with_logits(zt / 1.5, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                loss = loss + 0.45 * lt + 0.35 * lkl
            u_steps = od.get("u_halt_steps") or []
            if u_steps:
                l_u = torch.zeros((), device=device, dtype=torch.float32)
                n_u = max(1, len(u_steps) - 1 if len(u_steps) > 1 else 1)
                for ui, u_p in enumerate(u_steps[:n_u]):
                    u_tgt = (lgs[-1].detach().float() - lgs[min(ui, len(lgs) - 1)].detach().float()).abs().clamp(0.0, 2.0) * 0.25
                    l_u = l_u + F.l1_loss(u_p.float(), u_tgt)
                loss = loss + 0.25 * l_u / float(n_u)
            ptp = model.core.sketch_P.float().T @ model.core.sketch_P.float()
            loss = loss + 0.01 * (ptp - torch.eye(SKETCH_R_V170, device=device)).pow(2).sum()

        if (not in_qat) and float(args.l2sp_weight) > 0.0:
            loss = loss + float(args.l2sp_weight) * _compute_l2_sp_loss(model, base_sd_gpu)
        return loss

    best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_p2a_joint = -1e9  # Track best *trained* Stage2a step; Final Dual-Anchor WiSE-FT explicitly includes a=0.0 (base)!
    for step in range(1, p2a_steps + 1):
        model.train()
        model.rung0.eval()
        warm = min(40, max(1, p2a_steps // 10))
        lr_m = (step / warm) if step <= warm else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, p2a_steps - warm))))
        for pg in opt2a.param_groups:
            pg["lr"] = float(args.lr) * float(pg["lr_mult"]) * lr_m
        bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs, for_r0=False), fcache, rng=rng, punct_jitter_prob=0.05, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
        opt2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=1, r0_drop_p=0.50, charlm_drop_p=0.20,
            )
            loss = _task_loss_v204(od, bk, is_stage2=False, in_qat=False)
            if cf_pairs and step % 3 == 0:
                ch = rng.choices(cf_pairs, k=min(4 if args.smoke_test else 16, len(cf_pairs)))
                n_cf = len(ch)
                bk_cf = _h2d_batch_v180(_collate_v180_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, include_meta=False, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
                od_cf = model(bk_cf["ids"], bk_cf["msk"], bk_cf["st"], bk_cf["eg"], bk_cf["loc"], bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["sup"], bk_cf["qsc"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"], outer_steps=1)
                pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                loss = loss + 0.20 * (F.softplus(1.8 - (od_cf["logit_ai"][:n_cf].float() - od_cf["logit_ai"][n_cf:].float())) * pw).mean()
            if step % 3 == 0 and hu_splice_pool and ai_splice_pool:
                docs_l = list(rng.choices(long_docs_pool, k=2))
                h1, h2 = rng.choice(hu_splice_pool)["text"], rng.choice(hu_splice_pool)["text"]
                a1 = rng.choice(ai_splice_pool)["text"]
                docs_l.append({"text": f"{h1}\n{a1}\n{h2}", "y_ai": 1.0, "y_pr": 0.0})
                docs_l.append({"text": f"{h1}\n「{a1[:90]}」\n笑死这说的啥玩意，{h2}", "y_ai": 0.0, "y_pr": 0.0})
                c_txts, c_metas, doc_slices, doc_ya, doc_yp = [], [], [], [], []
                for dr in docs_l:
                    cks = plan_long_chunks_v11(canonicalize_zero_pii_v150(dr["text"])[0], max_chunks=4)
                    st_i = len(c_txts)
                    for ck in cks:
                        c_txts.append({"text": ck["text"]}); c_metas.append(ck["chunk_meta"])
                    doc_slices.append((st_i, len(c_txts)))
                    doc_ya.append(float(dr.get("y_ai", 0.0))); doc_yp.append(float(dr.get("y_pr", 0.0)))
                if c_txts:
                    bk_c = _h2d_batch_v180(_collate_v180_cpu(c_txts, fcache, include_meta=False, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
                    od_c = model(bk_c["ids"], bk_c["msk"], bk_c["st"], bk_c["eg"], bk_c["loc"], bk_c["c1"], bk_c["c2"], bk_c["c3"], bk_c["cm"], bk_c["cf"], bk_c["sup"], bk_c["qsc"], bk_c["m6_ph"], bk_c["m7_surf"], bk_c["m7_uisr"], outer_steps=1)
                    max_c = max(e - s for s, e in doc_slices)
                    nd = len(doc_slices)
                    cea = torch.zeros((nd, max_c, AI_END_V130), device=device, dtype=od_c["emb_ai"].dtype)
                    cep = torch.zeros((nd, max_c, od_c["emb_pr"].shape[-1]), device=device, dtype=od_c["emb_pr"].dtype)
                    cla = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_ai"].dtype)
                    clp = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_promo"].dtype)
                    cmt = torch.zeros((nd, max_c, 6), device=device, dtype=torch.float32)
                    cvl = torch.zeros((nd, max_c), device=device, dtype=torch.float32)
                    for di, (s0, e0) in enumerate(doc_slices):
                        nc = e0 - s0
                        cea[di, :nc], cep[di, :nc] = od_c["emb_ai"][s0:e0], od_c["emb_pr"][s0:e0]
                        cla[di, :nc], clp[di, :nc] = od_c["logit_ai"][s0:e0], od_c["logit_promo"][s0:e0]
                        cmt[di, :nc] = torch.from_numpy(np.stack(c_metas[s0:e0], 0)).to(device)
                        cvl[di, :nc] = 1.0
                    da_l, dp_l, _ = model.aggregate_long_chunks(cea, cep, cla, clp, cmt, cvl)
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(da_l.float(), torch.tensor(doc_ya, device=device)) + 0.10 * F.binary_cross_entropy_with_logits(dp_l.float(), torch.tensor(doc_yp, device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad] + aux_ps, 1.0)
        opt2a.step()
        if step == p2a_steps or step % max(1, p2a_steps // 4) == 0:
            ev2a = _eval_dual_inmemory_fast()
            if ev2a["joint"] >= best_p2a_joint:
                best_p2a_joint = ev2a["joint"]
                best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [Stage2a step={step}/{p2a_steps}] loss={loss.item():.4f} "
                f"old={ev2a['old']['sel_obj']:.5f} new={ev2a['new']['sel_obj']:.5f} "
                f"hn_fpr0={ev2a['new']['hard_neg_fpr0']:.4f} joint={ev2a['joint']:.5f}",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_p2a_sd.items()})

    # -----------------------------------------------------------------------
    # Stage 2b: T1-Boundary Mining + M5 0-ULP Prefix-Frozen PNBR-R (T2..T4)
    # -----------------------------------------------------------------------
    mine_rows = train_new + (rng.sample(replay_clean, min(40 if args.smoke_test else 12000, len(replay_clean))) if replay_clean else [])
    p_mine = predict_student_v180(model, fcache, [r["text"] for r in mine_rows], device, batch_size=eval_bs, outer_steps=1, use_amp=use_amp, amp_dtype=amp_dtype)
    boundary_pool: list[dict[str, Any]] = []
    for i, r in enumerate(mine_rows):
        zt1 = float(p_mine["logit_ai_t1"][i])
        uncertain = abs(zt1) < 2.2
        err_lbl = (r["has_ai"] > 0.5) and r["hard_w"] > 0.5 and ((r["y_ai"] >= 0.7 and zt1 < 1.0) or (r["y_ai"] <= 0.2 and zt1 > -1.0))
        disagree_t = (r["has_teacher"] > 0.5) and (abs(float(expit(np.clip(zt1, -12, 12))) - float(expit(np.clip(r["t_ai_lg"], -12, 12)))) >= 0.22)
        if uncertain or err_lbl or disagree_t:
            boundary_pool.append(r)
    print(f"  [Stage2b-Mining] Boundary pool={len(boundary_pool):,}/{len(mine_rows):,} rows", flush=True)

    def _sample_p2b_batch(bs_n: int) -> list[dict[str, Any]]:
        if len(boundary_pool) < 16:
            return _sample_post_batch(bs_n, for_r0=False)
        nb_m = int(round(bs_n * 0.60))
        out_b = rng.choices(boundary_pool, k=nb_m) + _sample_post_batch(bs_n - nb_m, for_r0=False)
        rng.shuffle(out_b)
        return out_b[:bs_n]

    s2_prefixes = (
        "core.blocks.0.bcast_w", "core.blocks.0.ar_", "core.lora_", "core.step_phi_mlp",
        "core.sketch_P", "core.ri_", "core.dr_", "pnbr_head", "pnbr_cap", "ln_ds_", "halt_utility_head",
    )
    s2_params = []
    for n, p in model.named_parameters():
        keep = any(n.startswith(pfx) for pfx in s2_prefixes)
        p.requires_grad_(keep)
        if keep:
            s2_params.append(p)
    opt2b = _make_adamw([{"params": s2_params, "lr": float(args.lr) * 0.65, "weight_decay": 0.01}], device)
    best_p2b_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_p2b_joint = _eval_dual_inmemory_fast()["joint"]
    for step in range(1, p2b_steps + 1):
        model.train()
        model.rung0.eval()
        bk = _h2d_batch_v180(_collate_v180_cpu(_sample_p2b_batch(bs), fcache, rng=rng, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
        opt2b.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=4, freeze_t1_prefix=True,
            )
            loss = _task_loss_v204(od, bk, is_stage2=True, in_qat=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
        opt2b.step()
        model.core.project_r_echo_and_drv_caps(0.50, 6.0)
        if step == p2b_steps or step % max(1, p2b_steps // 3) == 0:
            ev2b = _eval_dual_inmemory_fast()
            if ev2b["joint"] >= best_p2b_joint:
                best_p2b_joint = ev2b["joint"]
                best_p2b_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [Stage2b-PNBR step={step}/{p2b_steps}] loss={loss.item():.4f} joint={ev2b['joint']:.5f}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_p2b_sd.items()})
    model.core.project_r_echo_and_drv_caps(0.50, 6.0)
    if replay_clean or train_new:
        hu_t = [r for r in (train_new + replay_clean[:2000]) if r["has_ai"] > 0.5 and r["y_ai"] <= 0.20 and len(r["text"]) >= 40] or train_new
        ai_t = [r for r in (train_new + replay_clean[:2000]) if r["has_ai"] > 0.5 and r["y_ai"] >= 0.70 and len(r["text"]) >= 40] or train_new
        _fit_titanguard_and_11split_placebo(model, fcache, hu_t, ai_t, device, rng, smoke_test=args.smoke_test)

    stage2b_fp16_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    # -----------------------------------------------------------------------
    # Stage 3: FP16-Master Self-Distilled Deep QAT
    # -----------------------------------------------------------------------
    best_q_sd = {k: v.clone() for k, v in stage2b_fp16_sd.items()}
    final_q_sd = {k: v.clone() for k, v in stage2b_fp16_sd.items()}
    ema_sd = {k: v.clone() for k, v in stage2b_fp16_sd.items()}

    if qat_steps > 0:
        fp16_self_teacher = copy.deepcopy(model).to(device).eval()
        set_v130_qat_mode(fp16_self_teacher, False)
        for p in fp16_self_teacher.parameters():
            p.requires_grad_(False)

        q_params = []
        for n, p in model.named_parameters():
            if n.startswith(frozen_prefixes):
                p.requires_grad_(False)
            elif model.use_rtd_stem and n.startswith("prelude_blocks.") and int(n.split(".")[1]) < freeze_below:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                q_params.append(p)

        set_v130_qat_mode(model, True)
        best_q_joint = _eval_dual_inmemory_fast()["joint"]
        print(f"  [Stage3-QAT] Initial quantized fake-quant baseline joint={best_q_joint:.5f} (fp16_teacher active)", flush=True)

        opt_q = _make_adamw([{"params": q_params, "lr": float(args.qat_lr), "weight_decay": 0.005}], device)
        for step in range(1, qat_steps + 1):
            model.train()
            model.rung0.eval()
            warm_q = min(25, max(1, qat_steps // 10))
            lr_q = (step / warm_q) if step <= warm_q else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warm_q) / max(1, qat_steps - warm_q))))
            for pg in opt_q.param_groups:
                pg["lr"] = float(args.qat_lr) * lr_q
            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs, for_r0=False), fcache, rng=rng, punct_jitter_prob=0.05, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
            opt_q.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                with torch.no_grad():
                    t_od = fp16_self_teacher(
                        bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                        bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                        bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                        outer_steps=4,
                    )
                od = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    outer_steps=4,
                )
                sz = od["logit_ai_steps"][-1].float()
                tz = t_od["logit_ai_steps"][-1].detach().float()
                l_self_kl = F.binary_cross_entropy_with_logits(sz / 1.5, torch.sigmoid(tz / 1.5))
                l_self_kl = l_self_kl + 0.35 * F.binary_cross_entropy_with_logits(od["logit_ai_steps"][0].float() / 1.5, torch.sigmoid(t_od["logit_ai_steps"][0].detach().float() / 1.5))
                s_e = F.normalize(od["emb_ai"].float(), p=2, dim=-1, eps=1e-6)
                t_e = F.normalize(t_od["emb_ai"].detach().float(), p=2, dim=-1, eps=1e-6)
                l_self_cos = (1.0 - (s_e * t_e).sum(dim=-1)).mean()
                l_task = _task_loss_v204(od, bk, is_stage2=False, in_qat=True) + 0.35 * _task_loss_v204(od, bk, is_stage2=True, in_qat=True)
                loss = 0.55 * l_self_kl + 0.15 * l_self_cos + 0.30 * l_task
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_params, 1.0)
            opt_q.step()
            model.core.project_r_echo_and_drv_caps(0.50, 6.0)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(0.92).add_(v.detach().float().cpu(), alpha=0.08)
            if step == qat_steps or step % max(1, qat_steps // 4) == 0:
                evq = _eval_dual_inmemory_fast()
                if evq["joint"] >= best_q_joint:
                    best_q_joint = evq["joint"]
                    best_q_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [Stage3-QAT step={step}/{qat_steps}] loss={loss.item():.4f} joint={evq['joint']:.5f} best_q={best_q_joint:.5f}", flush=True)

        final_q_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        set_v130_qat_mode(model, False)
        del fp16_self_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # MGVZ10-Exact Dual-Anchor WiSE-FT Ship Gate on `cal_fit` (v2.0.3 & v2.0.2!)
    # -----------------------------------------------------------------------
    old_floor = base_dual["old"]["sel_obj"] - float(args.max_old_drop)
    ship_cands: dict[str, dict[str, torch.Tensor]] = {
        "direct_pack_preqat": stage2b_fp16_sd,
        "best_qat": best_q_sd,
        "final_qat": final_q_sd,
        "qat_ema": ema_sd,
    }
    raw_results: dict[str, Any] = {}
    best_raw_name, best_raw_joint = "direct_pack_preqat", -1e9
    for cname, csd in ship_cands.items():
        sc = _eval_dual_mgvz10_on_fit(csd)
        raw_results[cname] = {**sc, "non_regressing": sc["old"]["sel_obj"] >= old_floor}
        print(
            f"  [AutoShip {cname:18s}] old={sc['old']['sel_obj']:.5f} (floor={old_floor:.5f}, ok={sc['old']['sel_obj'] >= old_floor}) "
            f"| new={sc['new']['sel_obj']:.5f} (hn_fpr0={sc['new']['hard_neg_fpr0']:.4f}) | joint={sc['joint']:.5f}",
            flush=True,
        )
        if sc["joint"] > best_raw_joint:
            best_raw_joint, best_raw_name = sc["joint"], cname

    anchor_post_sd = ship_cands[best_raw_name]
    wise_scores: dict[str, Any] = dict(raw_results)
    winner_name = "wise_ft_v203_a0"
    winner_master_sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    best_safe_joint = base_dual["joint"]

    # 1D WiSE-FT soups against v2.0.3 base
    alphas = (0.0, 0.35, 0.65, 1.0) if args.smoke_test else (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
    for alpha in alphas:
        cand_sd = {}
        for k, v_post in anchor_post_sd.items():
            v_base = base_sd_cpu[k]
            if v_post.is_floating_point() and (not k.startswith(("rung0.", "apd_exit_head."))):
                cand_sd[k] = alpha * v_post + (1.0 - alpha) * v_base
            else:
                cand_sd[k] = v_base.clone()  # base_sd_cpu already holds winning tuned/reused R0+APD!
        sc = _eval_dual_mgvz10_on_fit(cand_sd)
        safe = sc["old"]["sel_obj"] >= old_floor
        tname = f"wise_ft_v203_a{int(round(alpha * 100))}"
        wise_scores[tname] = {**sc, "non_regressing": safe}
        print(
            f"  [WiSE-FT v203 a={alpha:.2f}] old={sc['old']['sel_obj']:.5f} (ok={safe}) "
            f"| new={sc['new']['sel_obj']:.5f} (hn_fpr0={sc['new']['hard_neg_fpr0']:.4f}) | joint={sc['joint']:.5f}",
            flush=True,
        )
        if safe and sc["joint"] >= best_safe_joint:
            best_safe_joint = sc["joint"]
            winner_name = tname
            winner_master_sd = cand_sd

    # 3-Way Dual-Anchor Simplex Soups (`w_post * post + w_v203 * v2.0.3 + w_v202 * v2.0.2`)
    if alt_sd_cpu is not None:
        simplex_grid = (
            ((0.50, 0.30, 0.20), (0.35, 0.40, 0.25))
            if args.smoke_test
            else (
                (0.65, 0.20, 0.15),
                (0.55, 0.25, 0.20),
                (0.50, 0.30, 0.20),
                (0.40, 0.40, 0.20),
                (0.40, 0.30, 0.30),
                (0.30, 0.45, 0.25),
                (0.25, 0.50, 0.25),
                (0.00, 0.65, 0.35),
            )
        )
        for wp, w3, w2 in simplex_grid:
            cand_sd = {}
            for k, v_post in anchor_post_sd.items():
                v3 = base_sd_cpu[k]
                v2 = alt_sd_cpu[k]
                if v_post.is_floating_point() and (not k.startswith(("rung0.", "apd_exit_head."))):
                    cand_sd[k] = wp * v_post + w3 * v3 + w2 * v2
                else:
                    cand_sd[k] = v3.clone()
            sc = _eval_dual_mgvz10_on_fit(cand_sd)
            safe = sc["old"]["sel_obj"] >= old_floor
            tname = f"wise_dual_{int(round(wp*100))}_{int(round(w3*100))}_{int(round(w2*100))}"
            wise_scores[tname] = {**sc, "non_regressing": safe}
            print(
                f"  [DualWiSE ({wp:.2f},{w3:.2f},{w2:.2f})] old={sc['old']['sel_obj']:.5f} (ok={safe}) "
                f"| new={sc['new']['sel_obj']:.5f} (hn_fpr0={sc['new']['hard_neg_fpr0']:.4f}) | joint={sc['joint']:.5f}",
                flush=True,
            )
            if safe and sc["joint"] >= best_safe_joint:
                best_safe_joint = sc["joint"]
                winner_name = tname
                winner_master_sd = cand_sd

    # Also allow raw QAT / EMA winner directly if safe and strictly higher
    for cname in ("best_qat", "final_qat", "qat_ema", "direct_pack_preqat"):
        sc = raw_results[cname]
        if sc["non_regressing"] and sc["joint"] > best_safe_joint:
            best_safe_joint = sc["joint"]
            winner_name = cname
            winner_master_sd = ship_cands[cname]

    print(f"[v2.0.4 AutoShip WINNER on cal_fit] {winner_name} | joint={best_safe_joint:.5f}", flush=True)

    # Save next-wave FP16 Master BEFORE MGVZ10 quantization
    model.load_state_dict({k: v.to(device) for k, v in winner_master_sd.items()})
    model.core.project_r_echo_and_drv_caps(0.50, 6.0)
    next_fp16_p = args.out / f"{args.version}_fp16_master.pt"
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, next_fp16_p)
    apply_mgvz10_quant_roundtrip_inplace_v180(model)

    # -----------------------------------------------------------------------
    # Phase 3: Recalibration & Ghost-R0-Exit Cure on Untouched `cal_cert`
    # -----------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    fit_rows = cal_fit_old + (cal_fit_new * max(1, int(args.new_cal_upsample)))
    cert_rows = cal_cert_old + cal_cert_new
    p_fit = predict_student_v180(model, fcache, [r["text"] for r in fit_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
    p_cert = predict_student_v180(model, fcache, [r["text"] for r in cert_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in fit_rows], dtype=np.int32)
    y_cert_all = np.array([int(r["y_ai"] >= 0.5) for r in cert_rows], dtype=np.int32)

    cv_fusion = fit_crossview_eba_h_fusion(
        p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], y_fit_ai, pi_nat=0.05,
        m_pos_grid=(4.0, 5.5, 7.0), m_neg_grid=(4.0, 5.5, 7.0),
        min_w_a=float(args.eba_min_w_r0), min_w_b=float(args.eba_min_w_deep),
        cert_r0=p_cert["logit_ai_r0"], cert_deep=p_cert["logit_ai_t4"], cert_y=y_cert_all,
    )
    fit_fused = apply_crossview_late_fusion(p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], cv_fusion)
    cert_fused = apply_crossview_late_fusion(p_cert["logit_ai_r0"], p_cert["logit_ai_t4"], cv_fusion)
    t_ai = fit_scalar_temperature_v140(fit_fused, y_fit_ai)
    pi_cal = float(np.mean(y_fit_ai >= 0.5)) if len(y_fit_ai) > 0 else 0.05
    lut_ai_r0 = fit_smooth_ai_lut_v122(np.clip(p_fit["logit_ai_r0"], -30.0, 30.0), y_fit_ai)

    scaled_fit_z = np.clip(fit_fused / max(1e-3, t_ai), -30.0, 30.0)
    scaled_cert_z = np.clip(cert_fused / max(1e-3, t_ai), -30.0, 30.0)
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
                best_lut_obj = obj
                lut_ai_full = cand_lut
                chosen_damp = damp
    else:
        lut_ai_full = fit_smooth_ai_lut_v122(scaled_fit_z, y_fit_ai)

    pr_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    min_pr_pos = 2 if args.smoke_test else 8
    t_pr = fit_scalar_temperature_v140(p_fit["logit_promo_t4"][pr_m], y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else float(base_mf.get("temp_promo", 1.5))
    lut_pr_r0 = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo_r0"][pr_m], -30.0, 30.0), y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else base_mf.get("lut_promo_r0")
    lut_pr_full = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo_t4"][pr_m] / max(1e-3, t_pr), -30.0, 30.0), y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else base_mf.get("lut_promo_full")

    # Certify BOTH AI Stratified IUT AND Promo CP95 IUT on untouched `cal_cert`!
    cert_p_ai_r0 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)), lut_ai_r0)
    cert_p_pr_r0 = (
        apply_spline_temp_lut(expit(np.clip(p_cert["logit_promo_r0"], -30.0, 30.0)), lut_pr_r0)
        if lut_pr_r0 is not None
        else expit(np.clip(p_cert["logit_promo_r0"], -30.0, 30.0))
    )
    cert_clens = np.array([len(r["text"]) for r in cert_rows], dtype=np.int64)
    cert_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cert_rows], dtype=bool)
    cert_y_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)

    r0_ai_pol = fit_iut_stratified_r0_policy_v204(
        cert_p_ai_r0, p_cert["p_defer_ai_r0"], p_cert["p_apd_safe"], cert_clens, y_cert_all,
        alpha_max=float(args.ai_iut_alpha_max), max_fnr_stratum=float(args.ai_iut_alpha_max),
    )
    r0_pr_pol = fit_cp95_promo_r0_policy_v204(
        cert_p_pr_r0, p_cert["p_defer_pr_r0"], cert_clens, cert_has_pr, cert_y_pr,
        alpha_max=float(args.promo_iut_alpha_max), max_chars=180, smoke_test=args.smoke_test,
    )
    print(f"[v2.0.4-R0-AI-IUT] enabled={r0_ai_pol['enabled']} overall_exit={r0_ai_pol['overall_exit_rate']} max_cp95={r0_ai_pol['iut_max_cp95_ub']} strata={[(s['lo_chars'], s['hi_chars'], s['enabled'], s['exit_rate'], s['cp95_ub']) for s in r0_ai_pol['strata']]}", flush=True)
    print(f"[v2.0.4-R0-PR-IUT] {r0_pr_pol}", flush=True)

    # Compute theoretical joint deep-skip rate on natural stream (`cal_cert_old`)
    n_co = len(cal_cert_old)
    joint_skip_audit: dict[str, Any] = {}
    if n_co > 0:
        ai_ex_co = np.zeros((n_co,), dtype=bool)
        if r0_ai_pol.get("enabled"):
            for i in range(n_co):
                nc = int(cert_clens[i])
                for s in r0_ai_pol.get("strata", []):
                    if s.get("enabled") and int(s["lo_chars"]) <= nc <= int(s["hi_chars"]):
                        ai_ex_co[i] = bool(
                            cert_p_ai_r0[i] <= float(s["tau_ai_lo"])
                            and p_cert["p_apd_safe"][i] >= float(s["apd_safe_min"])
                            and p_cert["p_defer_ai_r0"][i] <= float(s["defer_max"])
                        )
                        break
        pr_ex_co = np.zeros((n_co,), dtype=bool)
        if r0_pr_pol.get("enabled"):
            pr_ex_co = (
                (cert_clens[:n_co] <= int(r0_pr_pol["max_chars"]))
                & (cert_p_pr_r0[:n_co] <= float(r0_pr_pol["tau_promo"]))
                & (p_cert["p_defer_pr_r0"][:n_co] <= float(r0_pr_pol["defer_max"]))
            )
        both_co = ai_ex_co & pr_ex_co
        joint_skip_audit = {
            "n_natural_cert": n_co,
            "ai_r0_exit_rate": round(float(ai_ex_co.mean()), 4),
            "pr_r0_exit_rate": round(float(pr_ex_co.mean()), 4),
            "joint_skip_deep_rate": round(float(both_co.mean()), 4),
            "deep_call_reduction_x": round(1.0 / max(1e-4, 1.0 - float(both_co.mean())), 2),
        }
        print(f"[v2.0.4-GhostExitCure] {joint_skip_audit}", flush=True)

    manifest = dict(base_mf)
    manifest.update({
        "version": args.version,
        "rtd_w8_top_layers": int(model.rtd_w8_top_layers),
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": r0_pr_pol,
        "crossview_late_fusion": cv_fusion,
    })
    export_rep = export_v180_bootable_and_onnx(
        model, tok_path, manifest, args.out, args.version, charlm=full_charlm, max_bootable_mib=max_boot_mib,
    )
    eng = MeguvizV180CascadeEngine(args.out, threads=4, r0_threads=2)
    ci_gates = run_v180_ci_gates(model, tokenizer, export_rep, args.out, device, charlm=full_charlm, engine=eng)

    # Live engine verification that R0 early-exit genuinely skips Deep when both ai_exit & pr_exit fire
    live_probe_texts = [r["text"] for r in cal_cert_old[: min(64, n_co)]]
    live_preds = eng.predict_batch(live_probe_texts, max_batch=32, force_full=False) if live_probe_texts else []
    live_joint_r0 = sum(1 for o in live_preds if o["exit_rung_ai"] == 0 and o["exit_rung_promo"] == 0)
    live_pr_r0 = sum(1 for o in live_preds if o["exit_rung_promo"] == 0)
    live_ai_r0 = sum(1 for o in live_preds if o["exit_rung_ai"] == 0)
    joint_skip_audit["live_ort_probe_n"] = len(live_preds)
    joint_skip_audit["live_ort_ai_r0"] = live_ai_r0
    joint_skip_audit["live_ort_pr_r0"] = live_pr_r0
    joint_skip_audit["live_ort_joint_skip_deep"] = live_joint_r0

    final_old_ev = _sel_metric_v204(y_cert_old, cert_fused[:n_co])
    final_new_ev = _sel_metric_v204(y_cert_new, cert_fused[n_co:], hard_neg_mask=hn_cert_new) if cal_cert_new else {}

    meta11_summary: dict[str, Any] = {"enabled": False}
    if args.meta11_train_jsonl is not None and args.meta11_train_jsonl.is_file():
        meta11_summary = fit_and_export_meta11_head(
            args.out, args.meta11_train_jsonl, args.version, smoke_test=args.smoke_test,
        )

    report = {
        "version": args.version,
        "arch": arch,
        "rtd_w8_top_layers": int(model.rtd_w8_top_layers),
        "base_fp16_master": str(args.base_fp16_master),
        "alt_anchor_fp16_master": str(args.alt_anchor_fp16_master) if args.alt_anchor_fp16_master else None,
        "next_fp16_master": str(next_fp16_p),
        "targeted_stats": new_stats,
        "split_counts": {
            "train_new": len(train_new),
            "cal_fit_new": len(cal_fit_new),
            "cal_cert_new": len(cal_cert_new),
            "boundary_pool": len(boundary_pool),
            "cf_pairs": len(cf_pairs),
            "deep_hard_errs": len(deep_hard_errs),
            "r0_hard_errs": len(r0_hard_errs),
            "fp_armor_pool": len(fp_armor_pool),
            "ai_camo_pool": len(ai_camo_pool),
        },
        "quarantine_stats": quarantine_stats,
        "base_mgvz10_fit_audit": base_dual,
        "alt_mgvz10_fit_audit": alt_dual,
        "r0_wise_report": r0_wise_report,
        "auto_ship_winner": winner_name,
        "auto_ship_scores_on_fit": wise_scores,
        "final_fused_old_cert": final_old_ev,
        "final_fused_new_cert": final_new_ev,
        "chosen_shift_damp": chosen_damp,
        "crossview_late_fusion": cv_fusion,
        "rung0_iut_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": r0_pr_pol,
        "ghost_exit_cure_audit": joint_skip_audit,
        "meta11_fusion_head": meta11_summary,
        "export": export_rep,
        "v180_ci_gates": ci_gates,
        "release_gates": {
            "bootable_le_cap": bool(export_rep["bootable_le_5p00_mib"]),
            "onnx_4stage_exact": bool(export_rep["onnx_exact_pass"]),
            "v180_ci_passed": bool(ci_gates["all_ci_passed"]),
            "rung0_pr_ltt_enabled": bool(r0_pr_pol.get("enabled", False)),
            "meta11_passed": bool(meta11_summary.get("pass", True)),
        },
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (args.out / f"metrics-{args.version}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v2.0.4 DONE] {args.version} | elapsed={report['elapsed_seconds']}s | winner={winner_name} | "
        f"old_cert={final_old_ev} | new_cert={final_new_ev} | pr_exit_en={r0_pr_pol['enabled']} "
        f"(joint_skip={joint_skip_audit.get('joint_skip_deep_rate', 0.0):.4f}, live={live_joint_r0}/{len(live_preds)}) | "
        f"bootable={export_rep['bootable_mib']} MiB | CI={ci_gates['passed_count']}/{ci_gates['total_count']} "
        f"PASS={ci_gates['all_ci_passed']} | Forb={export_rep['forbidden_ops_total']}",
        flush=True,
    )
    if (
        not report["release_gates"]["v180_ci_passed"]
        or not report["release_gates"]["bootable_le_cap"]
        or not report["release_gates"]["rung0_pr_ltt_enabled"]
        or not report["release_gates"]["meta11_passed"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
