"""MeguvizCAC v3.2.0 Post-Training & Weight-Space Consolidation Engine (WS-1/WS-3, Arch-4, Wave0B, Train-5).

Zero-bloat, zero-leakage post-training toolkit built strictly on `cal_fit` + `L31` SSOT:
  1. WS-3 / L36: `run_basin_and_spectrum_health_gate`
     - Module drift ratio rho_{g,k} (>0.12 alert), per-group cosine diversity C_{ij}^{(g)},
       pairwise midpoint barrier B_{ij} (<-0.005 auto-quarantine), 72-matrix SVD entropy &
       excess kurtosis spectrum audit -> outputs `v320_atlas.json` & W8 kurtosis priority set.
  2. WS-1: `block_soup_and_ties_v320` + `apply_ties_delta_v320`
     - 5-group functionally orthogonal Block-Soup (G4_Promo_Head optimized globally with
       0.000000 AI drift; G1/G2/G3/G5 block coordinate ascent with max_single_w<=0.50 & >=3 active)
       + same-basin TIES-Delta (`top_p in {0.65, 0.80, 1.00}`) with strict `cal_fit` auto-revert.
  3. Arch-4 + Wave 0B: `solve_fisher_knapsack_lardo` + `apply_wave0b_rmsclip_seqdc_v320`
     - Exact 0/1 Knapsack W8-vs-4bit allocation locking 100% Attention Q/K/V/O to W8 (Q9),
       budgeted against real DEFLATE -9 ZIP <= 9.48 - 0.335 MiB, followed by PRO-6000-verified
       activation-RMS group clipping + sequential layer-wise exact DC-bias compensation.
  4. Train-5: `DeltaKDConsolidatorV320`
     - Post-LN native Composable & Auditable Logit-Diff Consolidation (`Delta-KD`) with Tier-1
       positive-drift zeroing, Editable Diff Library persistence, and Model-Organism rapid audit.
"""
from __future__ import annotations

import collections
import json
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .v230_prism_hybrid import (
    MeguvizV230PrismHybridModel,
    NF4_LUT_V230,
    QEmbeddingV230,
    QLinearV230,
    pack_mgvz12_bundle,
    unpack_mgvz12_state_dict,
)
from .v320_spec import (
    BLOCK_SOUP_GROUPS_V320,
    BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
    L36_BASIN_THRESHOLDS,
    MAX_LARDO_TARGET_MIB,
    classify_tensor_soup_group,
)


# ---------------------------------------------------------------------------
# Helpers: State-Dict Vectorization & Group Projection
# ---------------------------------------------------------------------------

def _is_float_tensor(v: Any) -> bool:
    return isinstance(v, torch.Tensor) and v.is_floating_point()


def _group_keys(sd: Dict[str, torch.Tensor]) -> Dict[str, List[str]]:
    by_g: Dict[str, List[str]] = {g: [] for g in BLOCK_SOUP_GROUPS_V320}
    for k, v in sd.items():
        if not _is_float_tensor(v):
            continue
        grp = classify_tensor_soup_group(k)
        by_g[grp].append(k)
    return by_g


def _linear_blend_groups(
    cand_sds: Dict[str, Dict[str, torch.Tensor]],
    group_weights: Dict[str, Dict[str, float]],
) -> Dict[str, torch.Tensor]:
    """Blend candidate state_dicts using independent normalized weights per functional group."""
    names = list(cand_sds.keys())
    assert len(names) >= 1
    ref_sd = cand_sds[names[0]]
    out: Dict[str, torch.Tensor] = {}
    for k, v0 in ref_sd.items():
        if not _is_float_tensor(v0):
            out[k] = v0.detach().cpu().clone()
            continue
        grp = classify_tensor_soup_group(k)
        gw = group_weights[grp]
        acc = torch.zeros_like(v0, dtype=torch.float32, device="cpu")
        wsum = 0.0
        for cname, w in gw.items():
            wf = float(w)
            if wf == 0.0:
                continue
            acc.add_(cand_sds[cname][k].detach().float().cpu(), alpha=wf)
            wsum += wf
        if wsum <= 0.0:
            acc.copy_(v0.detach().float().cpu())
        elif abs(wsum - 1.0) > 1e-6:
            acc.div_(wsum)
        out[k] = acc.to(dtype=v0.dtype)
    return out


# ---------------------------------------------------------------------------
# 1. WS-3 / L36: Basin Geometry, Midpoint Barrier & 72-Matrix Spectrum Audit
# ---------------------------------------------------------------------------

def compute_weight_spectrum_audit(
    sd: Dict[str, torch.Tensor],
    high_kurtosis_thr: float = float(L36_BASIN_THRESHOLDS["high_kurtosis_w8_threshold"]),
) -> Dict[str, Any]:
    """Compute SVD spectral entropy & excess kurtosis for every 2D backbone linear weight."""
    matrices: Dict[str, Dict[str, float]] = {}
    high_kurtosis_ffn: List[str] = []
    for k, v in sorted(sd.items()):
        if not k.startswith("blocks.") or not k.endswith(".weight") or not _is_float_tensor(v):
            continue
        if v.ndim != 2 or v.numel() < 4096:
            continue
        w = v.detach().float().cpu().numpy()
        mu = float(w.mean())
        std = max(1e-8, float(w.std()))
        z = (w - mu) / std
        kurt = float(np.mean(z ** 4) - 3.0)
        # Fast SVD singular values (256x1024 takes <2ms on CPU)
        s = np.linalg.svd(w, full_matrices=False, compute_uv=False)
        s2 = (s.astype(np.float64) ** 2)
        p = s2 / max(1e-12, float(s2.sum()))
        p = p[p > 1e-12]
        svd_ent = float(-np.sum(p * np.log(p)) / max(1e-12, math.log(float(len(s)))))
        eff_rank = float(math.exp(-np.sum(p * np.log(p))))
        matrices[k] = {
            "excess_kurtosis": round(kurt, 4),
            "svd_norm_entropy": round(svd_ent, 5),
            "eff_rank": round(eff_rank, 2),
            "absmax": round(float(np.max(np.abs(w))), 5),
        }
        if (".ffn_up." in k or ".ffn_down." in k) and kurt >= high_kurtosis_thr:
            high_kurtosis_ffn.append(k)
    high_kurtosis_ffn.sort(key=lambda x: matrices[x]["excess_kurtosis"], reverse=True)
    return {
        "n_matrices": len(matrices),
        "high_kurtosis_threshold": high_kurtosis_thr,
        "high_kurtosis_ffn_w8_priority": high_kurtosis_ffn,
        "matrices": matrices,
    }


def run_basin_and_spectrum_health_gate(
    base_sd: Dict[str, torch.Tensor],
    candidate_sds: Dict[str, Dict[str, torch.Tensor]],
    eval_fn: Optional[Callable[[Dict[str, torch.Tensor]], float]] = None,
    max_group_drift: float = float(L36_BASIN_THRESHOLDS["max_group_drift_ratio"]),
    redundancy_cos: float = float(L36_BASIN_THRESHOLDS["redundancy_cosine_warn"]),
    min_barrier: float = float(L36_BASIN_THRESHOLDS["min_midpoint_barrier"]),
    out_atlas_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """L36 / WS-3 comprehensive basin & spectrum diagnostic gate (produces `v320_atlas.json`)."""
    by_g = _group_keys(base_sd)
    cand_names = list(candidate_sds.keys())

    # 1. Per-candidate, per-group drift ratio rho_{g,k} = ||delta|| / ||base||
    drift_ratios: Dict[str, Dict[str, float]] = {}
    drift_alerts: List[str] = []
    delta_vecs: Dict[str, Dict[str, np.ndarray]] = {g: {} for g in BLOCK_SOUP_GROUPS_V320}

    for g, keys in by_g.items():
        if not keys:
            continue
        base_cat = torch.cat([base_sd[k].detach().float().cpu().reshape(-1) for k in keys])
        base_nrm = max(1e-8, float(base_cat.norm().item()))
        for cname in cand_names:
            cand_cat = torch.cat([candidate_sds[cname][k].detach().float().cpu().reshape(-1) for k in keys])
            dvec = (cand_cat - base_cat).numpy().astype(np.float32)
            dnrm = float(np.linalg.norm(dvec))
            rho = dnrm / base_nrm
            drift_ratios.setdefault(cname, {})[g] = round(rho, 6)
            delta_vecs[g][cname] = dvec
            if rho > max_group_drift:
                drift_alerts.append(f"{cname}/{g}: rho={rho:.4f} > {max_group_drift:.2f}")

    # 2. Per-group pairwise cosine similarity matrix C_{ij}^{(g)}
    cosine_matrices: Dict[str, Dict[str, Dict[str, float]]] = {}
    redundancy_warnings: List[str] = []
    for g in BLOCK_SOUP_GROUPS_V320:
        dmap = delta_vecs[g]
        if len(dmap) < 2:
            continue
        cmat: Dict[str, Dict[str, float]] = {}
        for i, ci in enumerate(cand_names):
            cmat[ci] = {}
            vi = dmap[ci]
            ni = float(np.linalg.norm(vi))
            for j, cj in enumerate(cand_names):
                if i == j:
                    cmat[ci][cj] = 1.0
                    continue
                vj = dmap[cj]
                nj = float(np.linalg.norm(vj))
                cos = float(np.dot(vi, vj) / (ni * nj + 1e-12)) if (ni > 1e-12 and nj > 1e-12) else 0.0
                cmat[ci][cj] = round(cos, 5)
                if j > i and cos > redundancy_cos:
                    redundancy_warnings.append(f"{g}: cos({ci},{cj})={cos:.4f} > {redundancy_cos:.2f}")
        cosine_matrices[g] = cmat

    # 3. Pairwise midpoint barrier B_{ij} = S(0.5*(i+j)) - 0.5*(S(i)+S(j))
    single_scores: Dict[str, float] = {}
    midpoint_barriers: Dict[str, float] = {}
    quarantined: List[str] = []
    if eval_fn is not None and len(cand_names) >= 2:
        for cname in cand_names:
            single_scores[cname] = round(float(eval_fn(candidate_sds[cname])), 6)
        anchor = max(cand_names, key=lambda c: single_scores[c])
        for i, ci in enumerate(cand_names):
            for j in range(i + 1, len(cand_names)):
                cj = cand_names[j]
                mid_sd = {
                    k: (
                        0.5 * (candidate_sds[ci][k].detach().float().cpu() + candidate_sds[cj][k].detach().float().cpu())
                        if _is_float_tensor(candidate_sds[ci][k])
                        else candidate_sds[ci][k].detach().cpu().clone()
                    )
                    for k in base_sd
                }
                s_mid = float(eval_fn(mid_sd))
                b_ij = s_mid - 0.5 * (single_scores[ci] + single_scores[cj])
                midpoint_barriers[f"{ci}__vs__{cj}"] = round(b_ij, 6)
                if b_ij < min_barrier:
                    victim = cj if ci == anchor else (ci if cj == anchor else (cj if single_scores[cj] <= single_scores[ci] else ci))
                    if victim not in quarantined:
                        quarantined.append(victim)

    # 4. 72-matrix SVD entropy & excess kurtosis audit on anchor (or base)
    spec_target = candidate_sds[max(single_scores, key=single_scores.get)] if single_scores else base_sd
    spectrum = compute_weight_spectrum_audit(spec_target)

    atlas = {
        "schema": "MEGUVIZ_V320_BASIN_ATLAS_L36",
        "candidates": cand_names,
        "accepted_candidates": [c for c in cand_names if c not in quarantined],
        "quarantined_candidates": quarantined,
        "single_scores": single_scores,
        "midpoint_barriers": midpoint_barriers,
        "drift_ratios": drift_ratios,
        "drift_alerts": drift_alerts,
        "cosine_matrices": cosine_matrices,
        "redundancy_warnings": redundancy_warnings,
        "spectrum_audit": spectrum,
    }
    if out_atlas_json is not None:
        out_atlas_json.parent.mkdir(parents=True, exist_ok=True)
        out_atlas_json.write_text(json.dumps(atlas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return atlas


# ---------------------------------------------------------------------------
# 2. WS-1: 5-Group Functionally Orthogonal Block-Soup + Same-Basin TIES-Delta
# ---------------------------------------------------------------------------

def apply_ties_delta_v320(
    base_sd: Dict[str, torch.Tensor],
    cand_sds: Dict[str, Dict[str, torch.Tensor]],
    group_weights: Dict[str, Dict[str, float]],
    top_p: float = 0.80,
) -> Dict[str, torch.Tensor]:
    """Same-basin TIES-Delta per functional group: trim bottom (1-top_p) magnitude, elect majority sign, merge."""
    p_keep = float(min(1.0, max(0.05, top_p)))
    out: Dict[str, torch.Tensor] = {}
    for k, v_base in base_sd.items():
        if not _is_float_tensor(v_base):
            out[k] = v_base.detach().cpu().clone()
            continue
        grp = classify_tensor_soup_group(k)
        gw = group_weights[grp]
        active = [(c, float(w)) for c, w in gw.items() if float(w) > 0.0]
        if not active:
            out[k] = v_base.detach().cpu().clone()
            continue
        vb = v_base.detach().float().cpu()
        deltas: List[Tuple[torch.Tensor, float]] = []
        for c, w in active:
            d = cand_sds[c][k].detach().float().cpu() - vb
            if p_keep < 0.999 and d.numel() >= 16:
                flat = d.abs().reshape(-1)
                k_thr = max(1, int(round((1.0 - p_keep) * flat.numel())))
                thr = torch.kthvalue(flat, k_thr).values
                d = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
            deltas.append((d, w))

        # Weighted majority sign election
        signed_mass = torch.zeros_like(vb)
        for d, w in deltas:
            signed_mass.add_(d, alpha=w)
        elected_sign = torch.sign(signed_mass)

        # Disjoint merge over agreeing signs only
        num = torch.zeros_like(vb)
        den = torch.zeros_like(vb)
        for d, w in deltas:
            agree = (torch.sign(d) == elected_sign) & (d != 0)
            num.add_(torch.where(agree, d * w, torch.zeros_like(d)))
            den.add_(torch.where(agree, torch.full_like(d, w), torch.zeros_like(d)))
        merged_delta = torch.where(den > 0.0, num / den.clamp(min=1e-8), torch.zeros_like(vb))
        out[k] = (vb + merged_delta).to(dtype=v_base.dtype)
    return out


def _simplex_candidates(n: int, max_single_w: float = 0.50, min_active: int = 3) -> List[List[float]]:
    """Generate clean deterministic simplex candidates respecting max_single_w & min_active."""
    if n == 1:
        return [[1.0]]
    if n == 2:
        return [[0.5, 0.5], [0.6, 0.4], [0.4, 0.6], [0.7, 0.3], [0.3, 0.7]]
    eff_min_act = min(n, max(1, min_active))
    eff_cap = max(max_single_w, 1.0 / float(eff_min_act) + 1e-6)
    cands: List[List[float]] = []
    # Uniform across all n
    cands.append([1.0 / n] * n)
    # Emphasize each single candidate up to eff_cap with uniform rest
    for i in range(n):
        for hi in (min(eff_cap, 0.48), min(eff_cap, 0.38)):
            rem = (1.0 - hi) / float(n - 1)
            w = [rem] * n
            w[i] = hi
            cands.append(w)
    # Emphasize each pair (0.40, 0.40, rest split evenly across >=1 others)
    if n >= 3:
        for i in range(n):
            for j in range(i + 1, n):
                w = [(0.20 / float(n - 2))] * n
                w[i] = 0.40
                w[j] = 0.40
                cands.append(w)
    # Deduplicate rounded vectors and enforce hard constraints
    seen = set()
    out: List[List[float]] = []
    for w in cands:
        s = sum(w)
        wn = [x / s for x in w]
        if max(wn) > eff_cap + 1e-5:
            continue
        if sum(1 for x in wn if x >= 0.03) < eff_min_act:
            continue
        key = tuple(round(x, 4) for x in wn)
        if key not in seen:
            seen.add(key)
            out.append(wn)
    return out or [[1.0 / n] * n]


def block_soup_and_ties_v320(
    base_sd: Dict[str, torch.Tensor],
    cand_sds: Dict[str, Dict[str, torch.Tensor]],
    eval_ai_fn: Callable[[Dict[str, torch.Tensor]], float],
    eval_promo_fn: Callable[[Dict[str, torch.Tensor]], float],
    max_single_w: float = 0.50,
    min_active: int = 3,
    n_coord_rounds: int = 2,
    ties_top_ps: Sequence[float] = (0.65, 0.80, 1.00),
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """WS-1 5-Group Block-Soup + Same-Basin TIES-Delta strictly selected on `cal_fit`."""
    cnames = list(cand_sds.keys())
    n = len(cnames)
    assert n >= 1, "At least 1 candidate required for Block-Soup"
    simplex = _simplex_candidates(n, max_single_w=max_single_w, min_active=min_active)

    # Start from uniform blend across all 5 groups
    group_w: Dict[str, Dict[str, float]] = {
        g: {c: 1.0 / n for c in cnames} for g in BLOCK_SOUP_GROUPS_V320
    }

    # Step 1: Globally optimize G4_Promo_Head independently (F6_u32_xor === 0 -> ZERO AI interference!)
    best_pr_sc = -1e18
    best_g4 = dict(group_w["G4_Promo_Head"])
    # Also allow single-expert pure Promo head winner since G4 is physically isolated!
    g4_pool = list(simplex) + [[1.0 if j == i else 0.0 for j in range(n)] for i in range(n)]
    for wvec in g4_pool:
        cand_gw = dict(group_w)
        cand_gw["G4_Promo_Head"] = {cnames[i]: wvec[i] for i in range(n)}
        sd_try = _linear_blend_groups(cand_sds, cand_gw)
        sc = float(eval_promo_fn(sd_try))
        if sc > best_pr_sc:
            best_pr_sc = sc
            best_g4 = dict(cand_gw["G4_Promo_Head"])
    group_w["G4_Promo_Head"] = best_g4

    # Step 2: Block coordinate ascent on AI-coupled groups (G2_Discourse, G1_Lex_E1, G3_AI_Head, G5_Rung0)
    cur_sd = _linear_blend_groups(cand_sds, group_w)
    best_ai_sc = float(eval_ai_fn(cur_sd))
    for _rd in range(max(1, int(n_coord_rounds))):
        improved = False
        for grp in ("G2_Discourse", "G1_Lex_E1", "G3_AI_Head", "G5_Rung0"):
            best_g_w = dict(group_w[grp])
            for wvec in simplex:
                trial_gw = dict(group_w)
                trial_gw[grp] = {cnames[i]: wvec[i] for i in range(n)}
                sd_try = _linear_blend_groups(cand_sds, trial_gw)
                sc = float(eval_ai_fn(sd_try))
                if sc > best_ai_sc + 1e-7:
                    best_ai_sc = sc
                    best_g_w = dict(trial_gw[grp])
                    improved = True
            group_w[grp] = best_g_w
        if not improved:
            break

    linear_sd = _linear_blend_groups(cand_sds, group_w)
    linear_ai_sc = float(eval_ai_fn(linear_sd))
    linear_pr_sc = float(eval_promo_fn(linear_sd))

    # Step 3: Same-basin TIES-Delta sweep (strictly gated: adopt ONLY if both AI improves and Promo doesn't regress)
    best_mode = "block_soup_linear"
    best_sd = linear_sd
    best_ai = linear_ai_sc
    best_pr = linear_pr_sc
    ties_trials: Dict[str, Dict[str, float]] = {}

    for tp in ties_top_ps:
        sd_t = apply_ties_delta_v320(base_sd, cand_sds, group_w, top_p=float(tp))
        sc_ai = float(eval_ai_fn(sd_t))
        sc_pr = float(eval_promo_fn(sd_t))
        ties_trials[f"top_p_{tp:.2f}"] = {"ai_sc": round(sc_ai, 6), "pr_sc": round(sc_pr, 6)}
        if sc_ai > best_ai + 1e-6 and sc_pr >= linear_pr_sc - 0.0015:
            best_mode = f"ties_delta_p{tp:.2f}"
            best_sd = sd_t
            best_ai = sc_ai
            best_pr = sc_pr

    report = {
        "winner_mode": best_mode,
        "candidates": cnames,
        "group_weights": {g: {k: round(v, 4) for k, v in m.items()} for g, m in group_w.items()},
        "linear_ai_sc": round(linear_ai_sc, 6),
        "linear_pr_sc": round(linear_pr_sc, 6),
        "winner_ai_sc": round(best_ai, 6),
        "winner_pr_sc": round(best_pr, 6),
        "ties_trials": ties_trials,
    }
    return best_sd, report


# ---------------------------------------------------------------------------
# 3. Arch-4 + Wave 0B: Exact 0/1 Fisher-Knapsack LARDO + RMSClip + SeqDC
# ---------------------------------------------------------------------------

def _quantize_dequantize_np(arr: np.ndarray, mode: str, gs: int = 64) -> np.ndarray:
    """Bit-exact replica of `pack_mgvz12_bundle -> unpack_mgvz12_state_dict` for 2D linear weights."""
    orig_shape = arr.shape
    n = arr.size
    if arr.ndim < 2 or n < 4096 or mode == "fp16":
        return arr.astype(np.float16).astype(np.float32)
    pad = (-n) % gs
    flat = np.pad(arr.reshape(-1), (0, pad)) if pad else arr.reshape(-1)
    g = flat.reshape(-1, gs).astype(np.float32)
    if mode == "w8":
        sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float16)
        sc_f = np.maximum(sc.astype(np.float32), 1e-8)
        q = np.clip(np.round(g / sc_f), -127, 127).astype(np.int8)
        out = q.astype(np.float32) * sc_f
    elif mode == "u4":
        sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-8).astype(np.float16)
        sc_f = np.maximum(sc.astype(np.float32), 1e-8)
        q = np.clip(np.round((g / sc_f) * 7.0), -7, 7).astype(np.int8)
        out = (q.astype(np.float32) / 7.0) * sc_f
    elif mode == "nf4":
        sc = np.maximum(np.max(np.abs(g), axis=1, keepdims=True), 1e-8).astype(np.float16)
        sc_f = np.maximum(sc.astype(np.float32), 1e-8)
        gn = np.clip(g / sc_f, -1.0, 1.0).reshape(-1)
        idx = np.argmin(np.abs(gn[:, None] - NF4_LUT_V230[None, :]), axis=1)
        out = NF4_LUT_V230[idx].reshape(-1, gs) * sc_f
    else:
        return arr.astype(np.float16).astype(np.float32)
    return out.reshape(-1)[:n].reshape(orig_shape).astype(np.float32)


def _rms_optimal_clip_weight_np(
    w_fp32: np.ndarray,
    rms_in: np.ndarray,
    mode: str,
    gs: int = 64,
    alphas: Tuple[float, ...] = (0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00),
) -> np.ndarray:
    """PRO-6000-verified Wave 0B activation-RMS-weighted 4-bit group clipping (0 extra bytes, 0 format change)."""
    if mode not in ("u4", "nf4") or w_fp32.ndim != 2 or w_fp32.size < 4096:
        return w_fp32
    d_out, d_in = w_fp32.shape
    if d_in % gs != 0 or rms_in.size != d_in:
        return w_fp32
    n_g_per_row = d_in // gs
    w_g = w_fp32.reshape(d_out * n_g_per_row, gs).astype(np.float32)
    rms_row = np.broadcast_to(rms_in.reshape(1, n_g_per_row, gs), (d_out, n_g_per_row, gs))
    rms2 = (rms_row.reshape(-1, gs).astype(np.float32)) ** 2
    absmax = np.maximum(np.max(np.abs(w_g), axis=1, keepdims=True), 1e-8)

    best_err = np.full((w_g.shape[0],), np.inf, dtype=np.float64)
    best_clip = w_g.copy()
    for a in alphas:
        lim = np.maximum((absmax * a).astype(np.float16).astype(np.float32), 1e-8)
        wc = np.clip(w_g, -lim, lim)
        sc = np.maximum(np.max(np.abs(wc), axis=1, keepdims=True), 1e-8).astype(np.float16)
        sc_f = np.maximum(sc.astype(np.float32), 1e-8)
        if mode == "u4":
            q = np.clip(np.round((wc / sc_f) * 7.0), -7, 7).astype(np.float32)
            wq = (q / 7.0) * sc_f
        else:
            gn = np.clip(wc / sc_f, -1.0, 1.0).reshape(-1)
            idx = np.argmin(np.abs(gn[:, None] - NF4_LUT_V230[None, :]), axis=1)
            wq = NF4_LUT_V230[idx].reshape(-1, gs) * sc_f
        err = np.sum(rms2 * ((w_g - wq) ** 2), axis=1, dtype=np.float64)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_clip[better] = wc[better]
    return best_clip.reshape(d_out, d_in)


def collect_linear_input_stats_v320(
    model: nn.Module,
    batches: Sequence[Dict[str, torch.Tensor]],
    target_names: Sequence[str],
    device: torch.device,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Collect valid-token-masked input mean `mu_x` & channel RMS `rms_x` for target Linear/QLinear modules."""
    sums: Dict[str, torch.Tensor] = {}
    sq_sums: Dict[str, torch.Tensor] = {}
    counts: Dict[str, float] = {}
    cur_mask: List[torch.Tensor] = [torch.empty(0)]
    hooks = []
    mod_map = dict(model.named_modules())

    def _make_hook(mname: str):
        def _hook(_mod, inp):
            x = inp[0].detach().float()
            if (
                x.ndim == 3
                and cur_mask[0].numel() > 0
                and x.shape[0] == cur_mask[0].shape[0]
                and x.shape[1] == cur_mask[0].shape[1]
            ):
                m = cur_mask[0].unsqueeze(-1)
                xm = x * m
                s = xm.sum(dim=(0, 1))
                sq = (xm * xm).sum(dim=(0, 1))
                c = float(m.sum().item())
            else:
                x2 = x.reshape(-1, x.shape[-1])
                s = x2.sum(dim=0)
                sq = (x2 * x2).sum(dim=0)
                c = float(x2.shape[0])
            if mname not in sums:
                sums[mname] = s.double()
                sq_sums[mname] = sq.double()
                counts[mname] = c
            else:
                sums[mname] += s.double()
                sq_sums[mname] += sq.double()
                counts[mname] += c
        return _hook

    for mn in target_names:
        if mn in mod_map:
            hooks.append(mod_map[mn].register_forward_pre_hook(_make_hook(mn)))

    model.eval()
    with torch.no_grad():
        for b in batches:
            cur_mask[0] = b["attn_mask"].to(device).float()
            model(
                b["input_ids"].to(device),
                b["attn_mask"].to(device),
                b["c1"].to(device),
                b["c2"].to(device),
                b["c3"].to(device),
                b["cm"].to(device),
                b["cf17"].to(device),
                b["style56"].to(device),
                b["m6_ph16"].to(device),
                b["m7_surf8"].to(device),
                b["m7_uisr64"].to(device),
                tok_side12=b["tok_side12"].to(device) if b.get("tok_side12") is not None else None,
                eg_ids=b["eg_ids"].to(device) if b.get("eg_ids") is not None else None,
            )

    for h in hooks:
        h.remove()

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mn in target_names:
        if mn not in sums:
            continue
        c = max(counts.get(mn, 0.0), 1.0)
        mu = (sums[mn] / c).cpu().numpy().astype(np.float32)
        rms = np.sqrt(np.maximum((sq_sums[mn] / c).cpu().numpy(), 1e-12)).astype(np.float32)
        out[mn] = (mu, rms)
    return out


def _measure_mgvz_zip_mib(
    model: MeguvizV230PrismHybridModel,
    codec_overrides: Dict[str, str],
    gs: int = 64,
) -> float:
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "bundle_v12_prism_hybrid.mgvz"
        zp = Path(td) / "bundle.zip"
        pack_mgvz12_bundle(model, mp, tensor_codec_overrides=codec_overrides, gs=gs)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(mp, mp.name)
        return float(zp.stat().st_size) / 1048576.0


def solve_fisher_knapsack_lardo(
    model: MeguvizV230PrismHybridModel,
    calib_batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    base_ffn_codec: str = "u4",
    target_boot_mib: float = MAX_LARDO_TARGET_MIB,
    non_mgvz_overhead_mib: float = BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
    fisher_diag_by_weight: Optional[Dict[str, np.ndarray]] = None,
    gs: int = 64,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Arch-4 Exact 0/1 Knapsack LARDO: locks 100% Attention Q/K/V/O to W8, allocates spare ZIP budget to highest-value FFN matrices."""
    assert base_ffn_codec in ("u4", "nf4")
    max_mgvz_zip_mib = float(target_boot_mib) - float(non_mgvz_overhead_mib)

    # 1. Start from Q9-immutable safe base: 100% Attention Q/K/V/O + blocks.0 + blocks.11 + .sc_ locked W8!
    codec_ov: Dict[str, str] = {}
    ffn_candidates: List[Tuple[str, str]] = []  # (mod_name, weight_key)
    for mn, mod in model.named_modules():
        if isinstance(mod, (QLinearV230, QEmbeddingV230)) and mn.startswith("blocks."):
            bidx = int(mn.split(".")[1])
            wkey = f"{mn}.weight"
            is_attn_sc = any(t in mn for t in (".q_proj", ".k_proj", ".v_proj", ".o_proj", ".sc_"))
            if bidx == 0 or bidx >= (model.cfg["n_layers"] - 1) or is_attn_sc:
                codec_ov[wkey] = "w8"
            else:
                codec_ov[wkey] = base_ffn_codec
                if isinstance(mod, QLinearV230):
                    ffn_candidates.append((mn, wkey))

    # Measure exact baseline DEFLATE -9 ZIP size
    base_mgvz_mib = _measure_mgvz_zip_mib(model, codec_ov, gs=gs)
    spare_kib = max(0, int(math.floor((max_mgvz_zip_mib - base_mgvz_mib) * 1024.0)))

    # 2. Score every FFN candidate by Fisher/Activation-RMS sensitivity x Kurtosis factor
    stats = collect_linear_input_stats_v320(model, calib_batches, [mn for mn, _ in ffn_candidates], device)
    sd = model.state_dict()
    items: List[Dict[str, Any]] = []
    for mn, wkey in ffn_candidates:
        w = sd[wkey].detach().float().cpu().numpy()
        wq4 = _quantize_dequantize_np(w, base_ffn_codec, gs=gs)
        wq8 = _quantize_dequantize_np(w, "w8", gs=gs)
        diff4 = (w - wq4) ** 2
        diff8 = (w - wq8) ** 2
        if fisher_diag_by_weight and wkey in fisher_diag_by_weight:
            fdiag = np.asarray(fisher_diag_by_weight[wkey], dtype=np.float64)
            if fdiag.shape == w.shape:
                gain = float(np.sum(fdiag * np.maximum(0.0, diff4 - diff8)))
            else:
                gain = float(np.sum(np.maximum(0.0, diff4 - diff8)))
        elif mn in stats and stats[mn][1].size == w.shape[1]:
            rms2 = (stats[mn][1].astype(np.float64)[None, :]) ** 2
            gain = float(np.sum(rms2 * np.maximum(0.0, diff4 - diff8)))
        else:
            gain = float(np.sum(np.maximum(0.0, diff4 - diff8)))
        # L36 Kurtosis multiplier prioritizes heavy-tailed outlier matrices for W8!
        mu, std = float(w.mean()), max(1e-8, float(w.std()))
        kurt = float(np.mean(((w - mu) / std) ** 4) - 3.0)
        val = gain * (1.0 + 0.15 * max(0.0, kurt - 4.0))
        # Exact uncompressed delta is 4 bits/param (0.5 B/param); DEFLATE-9 typically compresses W8 delta at ~0.88x
        est_kib = max(1, int(math.ceil((w.size * 0.5 * 0.90) / 1024.0)))
        items.append({"mn": mn, "wkey": wkey, "value": val, "cost_kib": est_kib, "kurtosis": round(kurt, 3)})

    # 3. Exact 0/1 Knapsack DP maximizing total value within spare_kib
    chosen_keys: List[str] = []
    if spare_kib > 0 and items:
        W = spare_kib
        n_it = len(items)
        dp = np.zeros((n_it + 1, W + 1), dtype=np.float64)
        for i in range(1, n_it + 1):
            c = items[i - 1]["cost_kib"]
            v = items[i - 1]["value"]
            dp[i] = dp[i - 1]
            if c <= W:
                cand_v = dp[i - 1, : W + 1 - c] + v
                dp[i, c:] = np.maximum(dp[i, c:], cand_v)
        rem = W
        for i in range(n_it, 0, -1):
            if dp[i, rem] > dp[i - 1, rem] + 1e-12:
                chosen_keys.append(items[i - 1]["wkey"])
                rem -= items[i - 1]["cost_kib"]
        for k in chosen_keys:
            codec_ov[k] = "w8"

    # 4. Exact real DEFLATE -9 ZIP verification + greedy peel if actual compressed size exceeds target
    real_mgvz_mib = _measure_mgvz_zip_mib(model, codec_ov, gs=gs)
    if real_mgvz_mib > max_mgvz_zip_mib and chosen_keys:
        val_per_cost = {it["wkey"]: it["value"] / float(max(1, it["cost_kib"])) for it in items}
        for k in sorted(chosen_keys, key=lambda x: val_per_cost.get(x, 0.0)):
            if real_mgvz_mib <= max_mgvz_zip_mib:
                break
            codec_ov[k] = base_ffn_codec
            chosen_keys.remove(k)
            real_mgvz_mib = _measure_mgvz_zip_mib(model, codec_ov, gs=gs)

    # Hard Q9 assertion: 100% Attention Q/K/V/O locked W8
    for k, c in codec_ov.items():
        if any(s in k for s in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")):
            assert c == "w8", f"[Q9 Violation] Knapsack LARDO downgraded {k} -> {c}"

    report = {
        "base_ffn_codec": base_ffn_codec,
        "base_mgvz_zip_mib": round(base_mgvz_mib, 4),
        "final_mgvz_zip_mib": round(real_mgvz_mib, 4),
        "est_bootable_zip_mib": round(real_mgvz_mib + non_mgvz_overhead_mib, 4),
        "target_boot_mib": target_boot_mib,
        "n_ffn_promoted_w8": len(chosen_keys),
        "promoted_w8_keys": chosen_keys,
        "item_scores": sorted(items, key=lambda x: x["value"], reverse=True)[:10],
    }
    return codec_ov, report


def apply_wave0b_rmsclip_seqdc_v320(
    fp16_sd: Dict[str, torch.Tensor],
    arch: str,
    codec_overrides: Dict[str, str],
    calib_batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    use_rms_clip: bool = True,
    sequential: bool = True,
    gs: int = 64,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """PRO-6000-verified Wave 0B (`RMSClip + Sequential Exact DC-Bias Compensation`) for v3.1.0 & v3.2.0 models."""
    model = MeguvizV230PrismHybridModel(arch).to(device)
    model.rung0.fuse_repconv_inplace()
    model.load_state_dict(fp16_sd, strict=True)
    model.eval()

    quant_linears: List[str] = []
    for mn, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, QLinearV230)):
            wkey = f"{mn}.weight"
            if wkey in fp16_sd and fp16_sd[wkey].ndim == 2 and fp16_sd[wkey].numel() >= 4096:
                mode = codec_overrides.get(wkey, getattr(mod, "quant_mode", "fp16"))
                if mode != "fp16":
                    quant_linears.append(mn)

    n_layers = int(model.cfg["n_layers"])
    if sequential:
        stage_groups: List[List[str]] = []
        pre = [n for n in quant_linears if not n.startswith("blocks.") and not n.startswith(("ai_head.", "pr_head.", "t1_", "cadence_stream."))]
        if pre:
            stage_groups.append(pre)
        for li in range(n_layers):
            grp = [n for n in quant_linears if n.startswith(f"blocks.{li}.")]
            if grp:
                stage_groups.append(grp)
        post = [n for n in quant_linears if n.startswith(("ai_head.", "pr_head.", "t1_", "cadence_stream."))]
        if post:
            stage_groups.append(post)
    else:
        stage_groups = [quant_linears]

    work_sd = {k: v.detach().float().cpu().clone() for k, v in fp16_sd.items()}
    total_dc_before = 0.0
    total_dc_after = 0.0
    bias_dc_before = 0.0
    bias_dc_after = 0.0
    n_comp = 0
    n_clipped = 0
    mod_map = dict(model.named_modules())

    for grp in stage_groups:
        stats = collect_linear_input_stats_v320(model, calib_batches, grp, device)
        for mn in grp:
            if mn not in stats:
                continue
            wkey = f"{mn}.weight"
            bkey = f"{mn}.bias"
            mod = mod_map[mn]
            mode = codec_overrides.get(wkey, getattr(mod, "quant_mode", "fp16"))
            w_orig = fp16_sd[wkey].detach().float().cpu().numpy()
            mu_x, rms_x = stats[mn]

            w_pre = _rms_optimal_clip_weight_np(w_orig, rms_x, mode, gs=gs) if use_rms_clip else w_orig
            if use_rms_clip and mode in ("u4", "nf4"):
                n_clipped += 1
            w_q = _quantize_dequantize_np(w_pre, mode, gs=gs)

            dc_err_before = (w_orig - w_q) @ mu_x
            l2_b = float(np.linalg.norm(dc_err_before))
            total_dc_before += l2_b
            work_sd[wkey] = torch.from_numpy(w_pre.astype(np.float32))
            mod.weight.data.copy_(torch.from_numpy(w_q).to(device=device, dtype=mod.weight.dtype))

            if bkey in work_sd and getattr(mod, "bias", None) is not None:
                b_orig = fp16_sd[bkey].detach().float().cpu().numpy()
                b_comp = (b_orig + dc_err_before).astype(np.float32)
                b_comp_fp16 = b_comp.astype(np.float16).astype(np.float32)
                dc_err_after = (w_orig @ mu_x + b_orig) - (w_q @ mu_x + b_comp_fp16)
                l2_a = float(np.linalg.norm(dc_err_after))
                total_dc_after += l2_a
                bias_dc_before += l2_b
                bias_dc_after += l2_a
                work_sd[bkey] = torch.from_numpy(b_comp)
                mod.bias.data.copy_(torch.from_numpy(b_comp_fp16).to(device=device, dtype=mod.bias.dtype))
                n_comp += 1
            else:
                total_dc_after += l2_b

    diag = {
        "n_quant_linears": len(quant_linears),
        "n_bias_compensated": n_comp,
        "n_rms_clipped": n_clipped,
        "sum_dc_l2_before": round(total_dc_before, 6),
        "sum_dc_l2_after": round(total_dc_after, 6),
        "bias_dc_l2_before": round(bias_dc_before, 6),
        "bias_dc_l2_after": round(bias_dc_after, 6),
        "dc_reduction_ratio": round(bias_dc_before / max(bias_dc_after, 1e-9), 2),
    }
    return work_sd, diag


# ---------------------------------------------------------------------------
# 4. Train-5: Post-LN Native Composable & Auditable Logit-Diff Consolidation (`Delta-KD`)
# ---------------------------------------------------------------------------

class DeltaKDConsolidatorV320:
    """Composable Logit-Diff Consolidation (IdeKohsuke Post-LN native adaptation) + Model-Organism Audit."""

    def __init__(self, delta_clip: float = 4.0):
        self.delta_clip = float(delta_clip)

    def build_shielded_target(
        self,
        z_base: np.ndarray,
        specialist_logits: Dict[str, np.ndarray],
        alphas: Dict[str, float],
        tier1_shield_mask: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compose `z* = z_base + sum_k alpha_k * shield(z_spec_k - z_base)` with ZERO upward Tier-1 FP drift."""
        zb = np.asarray(z_base, dtype=np.float32).reshape(-1)
        sh = np.asarray(tier1_shield_mask, dtype=bool).reshape(-1)
        assert zb.shape[0] == sh.shape[0]

        z_target = zb.copy()
        audit: Dict[str, Any] = {}
        for name, zs_raw in specialist_logits.items():
            alpha = float(alphas.get(name, 0.0))
            zs = np.asarray(zs_raw, dtype=np.float32).reshape(-1)
            assert zs.shape == zb.shape
            delta = np.clip(zs - zb, -self.delta_clip, self.delta_clip)
            # Tier-1 Shield: strictly ZERO positive upward FP drift on CleanHU / Q3 / Q4 / E1!
            pos_on_sh = sh & (delta > 0.0)
            n_zeroed = int(pos_on_sh.sum())
            delta_shielded = delta.copy()
            delta_shielded[pos_on_sh] = 0.0
            z_target = z_target + alpha * delta_shielded
            audit[name] = {
                "alpha": alpha,
                "raw_mean": round(float(delta.mean()), 5),
                "raw_p95": round(float(np.percentile(np.abs(delta), 95)), 5),
                "tier1_pos_zeroed_cnt": n_zeroed,
                "tier1_pos_zeroed_pct": round(100.0 * n_zeroed / max(1, int(sh.sum())), 3),
                "max_tier1_upward_after_shield": round(float(np.max(delta_shielded[sh])) if np.any(sh) else 0.0, 6),
            }
        # Hard invariant assertion: final target NEVER increases logit on any Tier-1 shield sample!
        if np.any(sh):
            max_up = float(np.max(z_target[sh] - zb[sh]))
            assert max_up <= 1e-6, f"[Delta-KD Shield Violation] Tier-1 upward drift={max_up}"
        return z_target.astype(np.float32), {"n_rows": int(zb.shape[0]), "n_tier1_shield": int(sh.sum()), "specialists": audit}

    @staticmethod
    def save_diff_library(
        out_dir: Path,
        row_ids: Sequence[str],
        z_base: np.ndarray,
        specialist_deltas: Dict[str, np.ndarray],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist auditable `Editable Diff Library` (`.npz` + `.json`) for instant specialist toggling."""
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / "v320_delta_kd_library.npz"
        arrays = {"z_base": np.asarray(z_base, dtype=np.float32)}
        for name, d in specialist_deltas.items():
            arrays[f"delta__{name}"] = np.asarray(d, dtype=np.float32)
        np.savez_compressed(npz_path, **arrays)
        meta_path = out_dir / "v320_delta_kd_library.json"
        meta_path.write_text(
            json.dumps(
                {
                    "schema": "MEGUVIZ_V320_EDITABLE_DIFF_LIBRARY",
                    "n_rows": len(row_ids),
                    "specialists": list(specialist_deltas.keys()),
                    "metadata": metadata or {},
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        return npz_path

    @staticmethod
    def audit_model_organism_delta(
        z_base_cal: np.ndarray,
        z_org_cal: np.ndarray,
        clean_hu_mask: np.ndarray,
        q3_mask: np.ndarray,
        target_slice_mask: np.ndarray,
        max_clean_hu_p99_shift: float = 0.25,
        max_q3_p95_shift: float = 0.30,
    ) -> Dict[str, Any]:
        """Fast Model-Organism poisoning detector before full Wave 2: vetoes toxic slices in minutes."""
        dz = np.asarray(z_org_cal, dtype=np.float64) - np.asarray(z_base_cal, dtype=np.float64)
        ch = np.asarray(clean_hu_mask, dtype=bool)
        q3 = np.asarray(q3_mask, dtype=bool)
        tg = np.asarray(target_slice_mask, dtype=bool)

        ch_p99 = float(np.percentile(dz[ch], 99)) if np.any(ch) else 0.0
        q3_p95 = float(np.percentile(dz[q3], 95)) if np.any(q3) else 0.0
        tg_mean = float(dz[tg].mean()) if np.any(tg) else 0.0
        passed = bool(ch_p99 <= max_clean_hu_p99_shift and q3_p95 <= max_q3_p95_shift)
        return {
            "passed": passed,
            "clean_hu_p99_shift": round(ch_p99, 5),
            "q3_p95_shift": round(q3_p95, 5),
            "target_slice_mean_gain": round(tg_mean, 5),
            "limits": {
                "max_clean_hu_p99_shift": max_clean_hu_p99_shift,
                "max_q3_p95_shift": max_q3_p95_shift,
            },
        }
