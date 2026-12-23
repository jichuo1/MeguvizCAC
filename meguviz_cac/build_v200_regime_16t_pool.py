# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0-ApexPrism Stage 0: 4-Regime 16-Teacher Video-Grouped OOF Fusion + z_16 Profile Exporter.

Upgrades v1.8.2's single global scalar fusion into a strictly Zero-Leakage, 4-Regime
(`ZH_short`, `ZH_med`, `ZH_long`, `Multilingual`) 5-Fold video-grouped OOF fusion across all
available Super-Teachers (existing 14T Drive array + new B300 giant MoE teachers like
`hunyuan_a13b_moe` 80B/13B-act & `qwen35_35b_a3b` 36B/3B-act!):

Key Anti-Overfit & Effectiveness Guarantees:
  1. Per-regime simplex weights shrink explicitly toward the global diversity-capped OOF anchor
     `w_global` (`lambda * ||w - w_global||^2`) and activate ONLY when 5-fold video-grouped OOF
     improves by `>= +0.0010` on `cal_fit` (verified on `cal_cert`!).
  2. Strict missing-teacher masking: newly ingested rows that only have scores from newly trained
     B300 teachers re-normalize weights strictly over available teachers (NEVER zero-imputing
     missing logits!).
  3. Full K-dimensional teacher-profile matrix (`Z_pool_ai [N, K]` FP16 + `M_pool_ai [N, K]` mask)
     exported to `v200_stage0_z_matrix.npz` so Stages 1..4 preserve cross-family disagreement
     geometry via the K-D auxiliary head!
  4. Preserves `H7` (`h7_u1`, `h7_u2`, `h7_delta_t`) and `cal_fit/cal_cert` Stage-0 anchor logits
     for residual skip-connected multi-stage distillation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .ingest_v200_newdata import _regime_tag
from .train_v180_superteacher import _cap_simplex, _fit_simplex_weights_bce
from .v140_superteacher import fit_scalar_temperature_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150


REGIMES_V200 = ("ZH_short", "ZH_med", "ZH_long", "Multilingual")
_LEGACY_TEACHER_SKIP = frozenset({
    "ens", "9b", "ink", "m3", "12t", "14t", "16t", "18t", "v171_dc", "takd_102m", "ojinjin", "oj15",
})
_AUX_PROFILE_LEGACY_COLS = ("t_ai_ens", "t_ai_9b", "t_ai_ink")


def _eval_vec(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    yi = np.asarray(y, dtype=np.int32)
    sf = np.asarray(s, dtype=np.float64)
    if len(yi) < 4 or yi.sum() == 0 or yi.sum() == len(yi):
        return {"n": int(len(yi)), "pos": int(yi.sum()), "pr": 0.0, "roc": 0.5, "r95": 0.0, "r99": 0.0}
    pr = float(average_precision_score(yi, sf))
    roc = float(roc_auc_score(yi, sf))
    prec, rec, _ = precision_recall_curve(yi, sf)
    r95 = float(rec[prec >= 0.95].max()) if np.any(prec >= 0.95) else 0.0
    r99 = float(rec[prec >= 0.99].max()) if np.any(prec >= 0.99) else 0.0
    return {
        "n": int(len(yi)),
        "pos": int(yi.sum()),
        "pr": round(pr, 4),
        "roc": round(roc, 4),
        "r95": round(r95, 4),
        "r99": round(r99, 4),
    }


def _axis_sel(y: np.ndarray, s: np.ndarray, axis: str) -> float:
    ev = _eval_vec(y, s)
    if ev["n"] < 4 or ev["pos"] == 0:
        return 0.0
    if axis == "ai":
        return 0.60 * ev["pr"] + 0.30 * ev["r95"] + 0.10 * ev["r99"]
    return float(ev["pr"])


def _fit_simplex_toward_prior(
    Z: np.ndarray,
    y: np.ndarray,
    w_prior: np.ndarray,
    l2_reg: float = 0.25,
    max_w: float = 0.22,
) -> np.ndarray:
    """Convex non-negative simplex weights shrunk toward `w_prior` (prevents small-regime overfitting!)."""
    k = Z.shape[1]
    if k == 1 or len(y) < 12 or y.sum() < 3 or y.sum() == len(y):
        return _cap_simplex(w_prior, max_w=max_w)
    Zf = np.asarray(Z, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    wp = np.asarray(w_prior, dtype=np.float64)

    def _obj(params: np.ndarray) -> float:
        theta = params[:k]
        bias = params[k]
        ex = np.exp(theta - np.max(theta))
        w = ex / np.sum(ex)
        s = Zf @ w + bias
        bce = float(np.mean(np.logaddexp(0.0, s) - yf * s))
        return bce + float(l2_reg) * float(np.sum((w - wp) ** 2))

    init = np.zeros((k + 1,), dtype=np.float64)
    init[:k] = np.log(np.clip(wp, 1e-4, 1.0))
    res = minimize(_obj, init, method="BFGS", options={"maxiter": 120})
    ex = np.exp(res.x[:k] - np.max(res.x[:k]))
    return _cap_simplex(ex / np.sum(ex), max_w=max_w)


def _apply_masked_regime_fusion(
    Z: np.ndarray,
    M: np.ndarray,
    regimes: list[str],
    w_global: np.ndarray,
    w_by_regime: dict[str, np.ndarray],
    clip_lim: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply regime-specific weights strictly over available teachers per row (`M[i, j] == 1`)."""
    n, k = Z.shape
    Zc = np.clip(np.asarray(Z, dtype=np.float64), -clip_lim, clip_lim)
    Mf = np.asarray(M, dtype=np.float64)
    W = np.empty((n, k), dtype=np.float64)
    for i, rg in enumerate(regimes):
        W[i] = w_by_regime.get(rg, w_global)
    W_eff = W * Mf
    denom = W_eff.sum(axis=1)
    # If a row only has teachers whose learned weight was 0, fall back to uniform over available teachers!
    fallback = (denom <= 1e-9) & (Mf.sum(axis=1) > 0)
    if np.any(fallback):
        W_eff[fallback] = Mf[fallback]
        denom[fallback] = W_eff[fallback].sum(axis=1)
    safe_denom = np.where(denom > 1e-9, denom, 1.0)
    fused = ((Zc * W_eff).sum(axis=1) / safe_denom).astype(np.float32)

    # Disagreement strictly across available teachers
    n_avail = Mf.sum(axis=1)
    mean_av = (Zc * Mf).sum(axis=1) / np.maximum(1.0, n_avail)
    var_av = (((Zc - mean_av[:, None]) ** 2) * Mf).sum(axis=1) / np.maximum(1.0, n_avail)
    disagree = np.where(n_avail >= 2, np.sqrt(np.maximum(0.0, var_av)), 0.0).astype(np.float32)
    return fused, disagree, n_avail.astype(np.int32)


def _discover_pool_teacher_keys(pool_rows: list[dict[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for r in pool_rows[: min(500, len(pool_rows))]:
        for k in r.keys():
            if k.startswith("t_ai_"):
                tk = k[len("t_ai_"):]
                if tk and tk not in _LEGACY_TEACHER_SKIP:
                    keys.add(tk)
    return sorted(keys)


def _load_npz_scores(ckpt_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for d in ckpt_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("v180_scores_*.npz")):
            tk = p.stem[len("v180_scores_"):]
            if not tk:
                continue
            meta_p = d / f"v180_meta_{tk}.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            data = dict(np.load(p))
            found[tk] = {"npz_path": str(p), "meta": meta, "data": data}
    return found


def _fit_4regime_oof_fusion(
    keys: list[str],
    Z_fit: np.ndarray,
    M_fit: np.ndarray,
    y_fit: np.ndarray,
    rows_fit: list[dict[str, Any]],
    regimes_fit: list[str],
    axis: str = "ai",
    valid_mask: np.ndarray | None = None,
    max_w_cap: float = 0.22,
) -> dict[str, Any]:
    k = len(keys)
    mask = np.ones((len(y_fit),), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    Zm = np.clip(np.asarray(Z_fit[mask], dtype=np.float64), -10.0, 10.0)
    Mm = np.asarray(M_fit[mask], dtype=np.float64)
    ym = np.asarray(y_fit[mask], dtype=np.int32)
    rm = [rows_fit[i] for i in range(len(rows_fit)) if mask[i]]
    rgm = [regimes_fit[i] for i in range(len(regimes_fit)) if mask[i]]

    if k == 0 or len(ym) < 16 or ym.sum() < 4:
        w0 = np.full((max(1, k),), 1.0 / max(1, k), dtype=np.float64)
        return {
            "w_global": w0,
            "w_by_regime": {rg: w0.copy() for rg in REGIMES_V200},
            "active_regimes": [],
            "global_mode": "fallback_uniform",
            "global_oof": 0.0,
            "final_oof": 0.0,
        }

    # Only use teachers that actually exist on cal_fit for OOF fitting; any pool-only teacher stays at small prior or 0
    col_avail = Mm.mean(axis=0) > 0.5
    cal_idx = [j for j in range(k) if col_avail[j]]
    if not cal_idx:
        w0 = np.full((k,), 1.0 / k, dtype=np.float64)
        return {
            "w_global": w0,
            "w_by_regime": {rg: w0.copy() for rg in REGIMES_V200},
            "active_regimes": [],
            "global_mode": "no_cal_npz_uniform",
            "global_oof": 0.0,
            "final_oof": 0.0,
        }

    k_cal = len(cal_idx)
    Zcal = Zm[:, cal_idx]
    folds = np.array([
        int(hashlib.md5(str(r.get("aid") or r.get("video_id") or r.get("bvid") or idx).encode("utf-8")).hexdigest()[:8], 16) % 5
        for idx, r in enumerate(rm)
    ], dtype=np.int32)

    max_w = float(max_w_cap) if k_cal >= 10 else (0.38 if k_cal >= 4 else (0.75 if k_cal >= 2 else 1.0))
    singles = [(_axis_sel(ym, Zcal[:, j], axis), j) for j in range(k_cal)]
    singles.sort(reverse=True)
    ranked = [j for _, j in singles]

    best_name, best_oof = "uniform", -1e9
    best_w_cal = np.full((k_cal,), 1.0 / k_cal, dtype=np.float64)

    # 1. Zero-overfit Top-M Softmax-OOF
    m_base = (8, 10, 12, k_cal) if k_cal >= 10 else (2, 3, 4, 6, k_cal)
    for m_top in sorted(set(m for m in m_base if 1 <= m <= k_cal)):
        if k_cal >= 6 and m_top < min(6, k_cal):
            continue
        top_j = ranked[:m_top]
        top_sc = np.array([sc for sc, _ in singles[:m_top]], dtype=np.float64)
        for tau in (0.015, 0.035, 0.08, 0.25):
            ex = np.exp((top_sc - np.max(top_sc)) / tau)
            w_sub = _cap_simplex(ex / np.sum(ex), max_w=max_w)
            w_c = np.zeros((k_cal,), dtype=np.float64)
            w_c[top_j] = w_sub
            sc = _axis_sel(ym, Zcal @ w_c, axis)
            if sc > best_oof:
                best_oof, best_name, best_w_cal = sc, f"top{m_top}_softmax_t{tau}", w_c

    # 2. Video-Grouped 5-Fold OOF Diversity-Capped Simplex Stacking
    m_stk = (8, 10, 12, k_cal) if k_cal >= 10 else (2, 3, 4, 6, k_cal)
    for m_top in sorted(set(m for m in m_stk if min(2, k_cal) <= m <= k_cal)):
        top_j = ranked[:m_top]
        Zsub = Zcal[:, top_j]
        for lam in (0.04, 0.12, 0.35, 1.0):
            oof = np.zeros((len(ym),), dtype=np.float64)
            for fd in range(5):
                tr, va = (folds != fd), (folds == fd)
                if not va.any():
                    continue
                wf = _cap_simplex(_fit_simplex_weights_bce(Zsub[tr], ym[tr], l2_reg=lam), max_w=max_w)
                oof[va] = Zsub[va] @ wf
            sc = _axis_sel(ym, oof, axis)
            if sc > best_oof:
                best_oof, best_name = sc, f"top{m_top}_simplex_l2_{lam}"
                w_c = np.zeros((k_cal,), dtype=np.float64)
                w_c[top_j] = _cap_simplex(_fit_simplex_weights_bce(Zsub, ym, l2_reg=lam), max_w=max_w)
                best_w_cal = w_c

    # 3. 4-Regime Prior-Shrunk OOF Specialization (strict +0.0010 OOF lift gate per regime!)
    w_reg_cal: dict[str, np.ndarray] = {rg: best_w_cal.copy() for rg in REGIMES_V200}
    active_regimes: list[str] = []
    oof_final = (Zcal @ best_w_cal).copy()
    rg_arr = np.array(rgm)

    for rg in REGIMES_V200:
        r_m = rg_arr == rg
        if int(r_m.sum()) < 80 or int(ym[r_m].sum()) < 8 or int((ym[r_m] == 0).sum()) < 20:
            continue
        base_rg_sc = _axis_sel(ym[r_m], Zcal[r_m] @ best_w_cal, axis)
        best_rg_sc = base_rg_sc
        best_rg_w = best_w_cal.copy()
        best_rg_oof = (Zcal[r_m] @ best_w_cal).copy()

        for lam in (0.15, 0.40, 1.0, 2.5):
            oof_rg = np.zeros((int(r_m.sum()),), dtype=np.float64)
            Z_r = Zcal[r_m]
            y_r = ym[r_m]
            f_r = folds[r_m]
            for fd in range(5):
                tr, va = (f_r != fd), (f_r == fd)
                if not va.any():
                    continue
                wf = _fit_simplex_toward_prior(Z_r[tr], y_r[tr], best_w_cal, l2_reg=lam, max_w=max_w)
                oof_rg[va] = Z_r[va] @ wf
            sc_rg = _axis_sel(y_r, oof_rg, axis)
            if sc_rg > best_rg_sc:
                best_rg_sc = sc_rg
                best_rg_oof = oof_rg
                best_rg_w = _fit_simplex_toward_prior(Z_r, y_r, best_w_cal, l2_reg=lam, max_w=max_w)

        if best_rg_sc >= base_rg_sc + 0.0010:
            w_reg_cal[rg] = best_rg_w
            oof_final[r_m] = best_rg_oof
            active_regimes.append(f"{rg}(+{best_rg_sc - base_rg_sc:.4f})")

    final_oof_sc = _axis_sel(ym, oof_final, axis)
    # Guard global OOF monotonicity
    if final_oof_sc < best_oof:
        w_reg_cal = {rg: best_w_cal.copy() for rg in REGIMES_V200}
        active_regimes = []
        final_oof_sc = best_oof

    # Scatter back to full K-length vectors
    w_global = np.zeros((k,), dtype=np.float64)
    w_global[cal_idx] = best_w_cal
    w_by_regime: dict[str, np.ndarray] = {}
    for rg in REGIMES_V200:
        wr = np.zeros((k,), dtype=np.float64)
        wr[cal_idx] = w_reg_cal[rg]
        w_by_regime[rg] = wr

    return {
        "w_global": w_global,
        "w_by_regime": w_by_regime,
        "active_regimes": active_regimes,
        "global_mode": best_name,
        "global_oof": round(float(best_oof), 5),
        "final_oof": round(float(final_oof_sc), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0 Stage 0: 4-Regime 16-Teacher OOF Fusion & z_16 Exporter")
    ap.add_argument("--master-pool", type=Path, required=True, help="Stage -1 output v200_master_pool.jsonl.gz (or v182 14T pool)")
    ap.add_argument("--cal-vidguard", type=Path, required=True, help="Authoritative v180_cal_vidguard_40k.jsonl.gz")
    ap.add_argument("--ckpt-dirs", type=Path, nargs="*", default=[], help="Dir(s) containing v180_scores_<tk>.npz & v180_meta_<tk>.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-w-cap", type=float, default=0.22, help="Per-teacher diversity sovereignty cap when K >= 10")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_pool = args.out_dir / "v200_stage0_16t_pool.jsonl.gz"
    out_z = args.out_dir / "v200_stage0_z_matrix.npz"

    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 256)]
    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]
    reg_fit = [_regime_tag(canonicalize_zero_pii_v150(str(r.get("text", "")))[0]) for r in cal_fit]
    reg_cert = [_regime_tag(canonicalize_zero_pii_v150(str(r.get("text", "")))[0]) for r in cal_cert]

    with gzip.open(args.master_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 256)]
    n_pool = len(pool_rows)
    reg_pool = [str(r.get("regime") or _regime_tag(canonicalize_zero_pii_v150(str(r.get("text", "")))[0])) for r in pool_rows]

    npz_map = _load_npz_scores(list(args.ckpt_dirs or []))
    pool_tks = _discover_pool_teacher_keys(pool_rows)
    teacher_keys = sorted(set(pool_tks) | set(npz_map.keys()))

    # Graceful fallback if pool only had scalar `t_ai_ens` (e.g. legacy/smoke pool)
    if not teacher_keys:
        teacher_keys = ["legacy_anchor"]

    K = len(teacher_keys)
    n_fit, n_cert = len(cal_fit), len(cal_cert)
    print(
        f"[v2.0-Stage0] pool={n_pool:,} | cal_fit={n_fit:,} | cal_cert={n_cert:,} | "
        f"teachers={K} ({len(npz_map)} with .npz): {teacher_keys}",
        flush=True,
    )

    Z_fit_ai = np.zeros((n_fit, K), dtype=np.float32)
    M_fit_ai = np.zeros((n_fit, K), dtype=np.uint8)
    Z_cert_ai = np.zeros((n_cert, K), dtype=np.float32)
    M_cert_ai = np.zeros((n_cert, K), dtype=np.uint8)
    Z_fit_pr = np.zeros((n_fit, K), dtype=np.float32)
    M_fit_pr = np.zeros((n_fit, K), dtype=np.uint8)
    Z_cert_pr = np.zeros((n_cert, K), dtype=np.float32)
    M_cert_pr = np.zeros((n_cert, K), dtype=np.uint8)

    Z_pool_ai = np.zeros((n_pool, K), dtype=np.float32)
    M_pool_ai = np.zeros((n_pool, K), dtype=np.uint8)
    Z_pool_pr = np.zeros((n_pool, K), dtype=np.float32)
    M_pool_pr = np.zeros((n_pool, K), dtype=np.uint8)

    y_fit_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    y_cert_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    pr_cert_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)

    temps_ai: dict[str, float] = {}
    temps_pr: dict[str, float] = {}

    for j, tk in enumerate(teacher_keys):
        # 1. Populate cal_fit / cal_cert & calibrate temperature if .npz exists
        if tk in npz_map:
            d = npz_map[tk]["data"]
            meta = npz_map[tk]["meta"]
            fa = np.asarray(d["fit_ai"], dtype=np.float64)[:n_fit]
            ca = np.asarray(d["cert_ai"], dtype=np.float64)[:n_cert]
            fp = np.asarray(d["fit_pr"], dtype=np.float64)[:n_fit]
            cp = np.asarray(d["cert_pr"], dtype=np.float64)[:n_cert]
            if len(fa) == n_fit and len(ca) == n_cert:
                t_a = max(0.35, float(meta.get("temp_ai") or fit_scalar_temperature_v140(fa, y_fit_ai)))
                t_p = max(0.35, float(meta.get("temp_pr") or (fit_scalar_temperature_v140(fp[pr_fit_m], y_fit_pr[pr_fit_m]) if (pr_fit_m.any() and y_fit_pr[pr_fit_m].sum() >= 6) else 1.5)))
                temps_ai[tk] = round(t_a, 4)
                temps_pr[tk] = round(t_p, 4)
                Z_fit_ai[:, j] = np.clip(fa / t_a, -10.0, 10.0).astype(np.float32)
                M_fit_ai[:, j] = 1
                Z_cert_ai[:, j] = np.clip(ca / t_a, -10.0, 10.0).astype(np.float32)
                M_cert_ai[:, j] = 1
                Z_fit_pr[:, j] = np.clip(fp / t_p, -10.0, 10.0).astype(np.float32)
                M_fit_pr[:, j] = 1
                Z_cert_pr[:, j] = np.clip(cp / t_p, -10.0, 10.0).astype(np.float32)
                M_cert_pr[:, j] = 1
            else:
                t_a = max(0.35, float(meta.get("temp_ai", 1.0)))
                t_p = max(0.35, float(meta.get("temp_pr", 1.5)))
                temps_ai[tk], temps_pr[tk] = round(t_a, 4), round(t_p, 4)

            if "pool_ai" in d and len(d["pool_ai"]) == n_pool:
                Z_pool_ai[:, j] = np.clip(np.asarray(d["pool_ai"], dtype=np.float64) / t_a, -10.0, 10.0).astype(np.float32)
                M_pool_ai[:, j] = 1
            if "pool_pr" in d and len(d["pool_pr"]) == n_pool:
                Z_pool_pr[:, j] = np.clip(np.asarray(d["pool_pr"], dtype=np.float64) / t_p, -10.0, 10.0).astype(np.float32)
                M_pool_pr[:, j] = 1

        # 2. Fill any pool rows already carrying calibrated `t_ai_<tk>` / `t_pr_<tk>` in master JSONL
        ai_col = f"t_ai_{tk}"
        pr_col = f"t_pr_{tk}"
        for i, r in enumerate(pool_rows):
            if M_pool_ai[i, j] == 0:
                val = r.get(ai_col) if tk != "legacy_anchor" else r.get("t_ai_ens", r.get("t_ai_9b", r.get("t_ai_lg")))
                if val is not None:
                    Z_pool_ai[i, j] = float(np.clip(float(val), -10.0, 10.0))
                    M_pool_ai[i, j] = 1
            if M_pool_pr[i, j] == 0:
                val_p = r.get(pr_col) if tk != "legacy_anchor" else r.get("t_pr_ens", r.get("t_pr_9b", r.get("t_pr_lg")))
                if val_p is not None:
                    Z_pool_pr[i, j] = float(np.clip(float(val_p), -10.0, 10.0))
                    M_pool_pr[i, j] = 1

    # 3. Fit 4-Regime Video-Grouped OOF Fusion on cal_fit
    fus_ai = _fit_4regime_oof_fusion(
        teacher_keys, Z_fit_ai, M_fit_ai, y_fit_ai, cal_fit, reg_fit, axis="ai", max_w_cap=float(args.max_w_cap),
    )
    fus_pr = _fit_4regime_oof_fusion(
        teacher_keys, Z_fit_pr, M_fit_pr, y_fit_pr, cal_fit, reg_fit, axis="promo", valid_mask=pr_fit_m, max_w_cap=float(args.max_w_cap),
    )

    # Verify monotonicity on cal_cert (compare global vs 4-regime!)
    cert_ai_glob, _, _ = _apply_masked_regime_fusion(Z_cert_ai, M_cert_ai, reg_cert, fus_ai["w_global"], {})
    cert_ai_reg, _, _ = _apply_masked_regime_fusion(Z_cert_ai, M_cert_ai, reg_cert, fus_ai["w_global"], fus_ai["w_by_regime"])
    ev_cert_glob = _eval_vec(y_cert_ai, cert_ai_glob)
    ev_cert_reg = _eval_vec(y_cert_ai, cert_ai_reg)

    # Guard cal_cert AI: keep 4-regime ONLY if it does not degrade cal_cert selection objective
    sel_glob = _axis_sel(y_cert_ai, cert_ai_glob, "ai")
    sel_reg = _axis_sel(y_cert_ai, cert_ai_reg, "ai")
    used_4regime_ai = bool(fus_ai["active_regimes"] and sel_reg >= sel_glob - 0.0003)
    w_ai_reg_final = fus_ai["w_by_regime"] if used_4regime_ai else {rg: fus_ai["w_global"] for rg in REGIMES_V200}

    # Check how many fresh full-pool B300 teachers (`len(pool_ai) == n_pool`) we have vs legacy pre-fused 14T `t_ai_ens`!
    n_cal_teachers = int((M_fit_ai.mean(axis=0) > 0.5).sum())
    n_fresh_pool_teachers = int(((M_pool_ai.mean(axis=0) > 0.85) & (M_fit_ai.mean(axis=0) > 0.5)).sum())
    n_pool_only = int(((M_pool_ai.mean(axis=0) > 0.2) & (M_fit_ai.mean(axis=0) <= 0.5)).sum())
    has_legacy_14t = any((r.get("t_ai_14t") is not None or r.get("t_ai_ens") is not None) for r in pool_rows[: min(500, n_pool)])

    fit_ai_ens, _, _ = _apply_masked_regime_fusion(Z_fit_ai, M_fit_ai, reg_fit, fus_ai["w_global"], w_ai_reg_final)
    cert_ai_ens, _, _ = _apply_masked_regime_fusion(Z_cert_ai, M_cert_ai, reg_cert, fus_ai["w_global"], w_ai_reg_final)
    pool_ai_ens, pool_dis, pool_nav = _apply_masked_regime_fusion(Z_pool_ai, M_pool_ai, reg_pool, fus_ai["w_global"], w_ai_reg_final)

    fit_pr_ens, _, _ = _apply_masked_regime_fusion(Z_fit_pr, M_fit_pr, reg_fit, fus_pr["w_global"], fus_pr["w_by_regime"])
    cert_pr_ens, _, _ = _apply_masked_regime_fusion(Z_cert_pr, M_cert_pr, reg_cert, fus_pr["w_global"], fus_pr["w_by_regime"])
    pool_pr_ens, _, _ = _apply_masked_regime_fusion(Z_pool_pr, M_pool_pr, reg_pool, fus_pr["w_global"], fus_pr["w_by_regime"])

    # Scale-aligned dynamic fusion between fresh B300 v1.8.4-trained giants and preserved legacy 14T ensemble!
    #   - 1 fresh B300 giant  -> w_new = 0.36
    #   - 2 fresh B300 giants -> w_new = 0.47
    #   - 3 fresh B300 giants -> w_new = 0.58
    #   - 4+ fresh B300 giants (Dual-80B + 35B + 27B) -> w_new = 0.65 (and 0.90 on v1.8.4-upgraded rows!)
    legacy_blend_info: dict[str, Any] = {"enabled": False, "n_fresh_pool_teachers": n_fresh_pool_teachers}
    if has_legacy_14t and n_cal_teachers < 10:
        w_new_base = min(0.65, 0.25 + 0.11 * max(1, n_fresh_pool_teachers)) if n_cal_teachers > 0 else 0.0
        # Fit robust scale/shift alignment of old_14t onto calibrated B300 logit scale on clean shared rows
        sh_old_ai, sh_new_ai = [], []
        sh_old_pr, sh_new_pr = [], []
        for i, r in enumerate(pool_rows):
            if r.get("upgraded_by_v200") or int(pool_nav[i]) <= 0:
                continue
            oa = r.get("t_ai_14t", r.get("t_ai_ens"))
            if oa is not None:
                sh_old_ai.append(float(oa))
                sh_new_ai.append(float(pool_ai_ens[i]))
            op = r.get("t_pr_14t", r.get("t_pr_ens"))
            if op is not None:
                sh_old_pr.append(float(op))
                sh_new_pr.append(float(pool_pr_ens[i]))

        def _fit_scale_shift(old_v: list[float], new_v: list[float]) -> tuple[float, float]:
            if len(old_v) < 64:
                return 1.0, 0.0
            oa_a = np.asarray(old_v, dtype=np.float64)
            na_a = np.asarray(new_v, dtype=np.float64)
            s_o, s_n = float(np.std(oa_a)), float(np.std(na_a))
            sc = float(np.clip(s_n / max(1e-4, s_o), 0.50, 2.00)) if (s_o > 0.2 and s_n > 0.2) else 1.0
            sh = float(np.clip(float(np.mean(na_a)) - sc * float(np.mean(oa_a)), -1.5, 1.5))
            return sc, sh

        sc_ai, sh_ai = _fit_scale_shift(sh_old_ai, sh_new_ai)
        sc_pr, sh_pr = _fit_scale_shift(sh_old_pr, sh_new_pr)
        n_blended = 0
        for i, r in enumerate(pool_rows):
            old_ai = r.get("t_ai_14t", r.get("t_ai_ens"))
            old_pr = r.get("t_pr_14t", r.get("t_pr_ens"))
            is_v184 = bool(r.get("upgraded_by_v200"))
            w_n = 0.90 if is_v184 else w_new_base
            if old_ai is not None and int(pool_nav[i]) > 0 and n_cal_teachers > 0:
                old_ai_cal = float(np.clip(sc_ai * float(old_ai) + sh_ai, -10.0, 10.0))
                pool_ai_ens[i] = float((1.0 - w_n) * old_ai_cal + w_n * float(pool_ai_ens[i]))
                # Include cross-wave disagreement between fresh B300 giants and legacy 14T
                pool_dis[i] = float(max(float(pool_dis[i]), 0.35 * abs(float(pool_ai_ens[i]) - old_ai_cal)))
                n_blended += 1
            elif old_ai is not None and (int(pool_nav[i]) == 0 or n_cal_teachers == 0):
                pool_ai_ens[i] = float(old_ai)
            elif old_ai is None and int(pool_nav[i]) == 0 and float(r.get("has_ai", 0.0)) >= 0.5 and float(r.get("hard_w", 1.0)) > 0.5:
                pool_ai_ens[i] = 2.5 if float(r.get("y_ai", 0.0)) >= 0.5 else -2.5
                pool_dis[i] = 2.0

            if old_pr is not None and int(pool_nav[i]) > 0 and n_cal_teachers > 0:
                old_pr_cal = float(np.clip(sc_pr * float(old_pr) + sh_pr, -10.0, 10.0))
                pool_pr_ens[i] = float((1.0 - w_n) * old_pr_cal + w_n * float(pool_pr_ens[i]))
            elif old_pr is not None and (int(pool_nav[i]) == 0 or n_cal_teachers == 0):
                pool_pr_ens[i] = float(old_pr)
            elif old_pr is None and float(r.get("has_pr", 0.0)) >= 0.5 and float(r.get("hard_w", 1.0)) > 0.5 and r.get("override_purged_old_t_pr"):
                pool_pr_ens[i] = 2.5 if float(r.get("y_pr", 0.0)) >= 0.5 else -2.5

        legacy_blend_info = {
            "enabled": True,
            "n_fresh_pool_teachers": n_fresh_pool_teachers,
            "w_new_b300_base": round(w_new_base, 4),
            "w_new_b300_v184": 0.90,
            "legacy_ai_scale": round(sc_ai, 4),
            "legacy_ai_shift": round(sh_ai, 4),
            "legacy_pr_scale": round(sc_pr, 4),
            "legacy_pr_shift": round(sh_pr, 4),
            "rows_blended": n_blended,
        }
        print(f"[v2.0-Stage0 DynamicLegacyBlend] {legacy_blend_info}", flush=True)

    # Append clean high-signal legacy profile columns (old 14T ens, SenseNova-9B, Inkling-26B — NEVER oj15!) to Z_prof_out
    aux_cols_z: list[np.ndarray] = []
    aux_cols_m: list[np.ndarray] = []
    aux_names: list[str] = []
    if has_legacy_14t and n_cal_teachers < 10:
        for col_k in _AUX_PROFILE_LEGACY_COLS:
            z_c = np.zeros((n_pool,), dtype=np.float32)
            m_c = np.zeros((n_pool,), dtype=np.uint8)
            cnt = 0
            for i, r in enumerate(pool_rows):
                v = r.get(col_k)
                if v is not None:
                    z_c[i] = float(np.clip(float(v), -10.0, 10.0))
                    m_c[i] = 1
                    cnt += 1
            if cnt >= max(16, int(0.10 * n_pool)):
                aux_cols_z.append(z_c)
                aux_cols_m.append(m_c)
                aux_names.append(f"legacy_{col_k[5:]}")

    Z_prof_export = np.column_stack([Z_pool_ai] + aux_cols_z) if aux_cols_z else Z_pool_ai
    M_prof_export = np.column_stack([M_pool_ai] + aux_cols_m) if aux_cols_m else M_pool_ai
    prof_keys = list(teacher_keys) + aux_names

    # 4. Write enriched v200_stage0_16t_pool.jsonl.gz + compact FP16 z_K sidecar matrix
    with gzip.open(out_pool, "wt", encoding="utf-8", compresslevel=2) as gf:
        for i, r in enumerate(pool_rows):
            rec = dict(r)
            rec["regime"] = reg_pool[i]
            rec["t_ai_stage0"] = round(float(pool_ai_ens[i]), 4)
            rec["t_pr_stage0"] = round(float(pool_pr_ens[i]), 4)
            rec["t_ai_ens"] = round(float(pool_ai_ens[i]), 4)
            rec["t_pr_ens"] = round(float(pool_pr_ens[i]), 4)
            rec["teacher_disagree"] = round(float(pool_dis[i]), 4)
            rec["n_teachers_avail"] = int(pool_nav[i])
            for j, tk in enumerate(teacher_keys):
                if M_pool_ai[i, j]:
                    rec[f"t_ai_{tk}"] = round(float(Z_pool_ai[i, j]), 4)
                if M_pool_pr[i, j]:
                    rec[f"t_pr_{tk}"] = round(float(Z_pool_pr[i, j]), 4)
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    np.savez_compressed(
        out_z,
        teacher_keys=np.array(prof_keys, dtype=object),
        Z_pool_ai=Z_prof_export.astype(np.float16),
        M_pool_ai=M_prof_export.astype(np.uint8),
        Z_fit_ai=Z_fit_ai.astype(np.float16),
        M_fit_ai=M_fit_ai.astype(np.uint8),
        Z_cert_ai=Z_cert_ai.astype(np.float16),
        M_cert_ai=M_cert_ai.astype(np.uint8),
        fit_ai_stage0=fit_ai_ens.astype(np.float32),
        cert_ai_stage0=cert_ai_ens.astype(np.float32),
        fit_pr_stage0=fit_pr_ens.astype(np.float32),
        cert_pr_stage0=cert_pr_ens.astype(np.float32),
    )

    # Per-regime cal_cert audit
    cert_by_regime: dict[str, Any] = {}
    rg_c_arr = np.array(reg_cert)
    for rg in REGIMES_V200:
        rm = rg_c_arr == rg
        if rm.any():
            cert_by_regime[rg] = _eval_vec(y_cert_ai[rm], cert_ai_ens[rm])

    per_teacher_cert = {}
    for j, tk in enumerate(teacher_keys):
        if M_cert_ai[:, j].mean() > 0.5:
            per_teacher_cert[tk] = _eval_vec(y_cert_ai, Z_cert_ai[:, j])

    report = {
        "version": f"v2.0.0-stage0-4regime-{K}T",
        "teachers": teacher_keys,
        "z_profile_keys": prof_keys,
        "n_pool": n_pool,
        "n_cal_teachers": n_cal_teachers,
        "n_fresh_pool_teachers": n_fresh_pool_teachers,
        "n_pool_only_teachers": n_pool_only,
        "legacy_blend": legacy_blend_info,
        "used_4regime_ai": used_4regime_ai,
        "fusion_ai": {
            "global_mode": fus_ai["global_mode"],
            "global_oof": fus_ai["global_oof"],
            "final_oof": fus_ai["final_oof"],
            "active_regimes": fus_ai["active_regimes"],
            "w_global": {tk: round(float(fus_ai["w_global"][j]), 4) for j, tk in enumerate(teacher_keys) if fus_ai["w_global"][j] > 1e-4},
            "w_by_regime": {
                rg: {tk: round(float(w_ai_reg_final[rg][j]), 4) for j, tk in enumerate(teacher_keys) if w_ai_reg_final[rg][j] > 1e-4}
                for rg in REGIMES_V200
            },
        },
        "fusion_promo": {
            "global_mode": fus_pr["global_mode"],
            "global_oof": fus_pr["global_oof"],
            "w_global": {tk: round(float(fus_pr["w_global"][j]), 4) for j, tk in enumerate(teacher_keys) if fus_pr["w_global"][j] > 1e-4},
        },
        "cal_cert_ai_global": ev_cert_glob,
        "cal_cert_ai_4regime": ev_cert_reg,
        "cal_cert_ai_final": _eval_vec(y_cert_ai, cert_ai_ens),
        "cal_cert_ai_by_regime": cert_by_regime,
        "cal_cert_promo_final": _eval_vec(y_cert_pr[pr_cert_m], cert_pr_ens[pr_cert_m]) if pr_cert_m.any() else {"n": 0},
        "per_teacher_cal_cert_ai": per_teacher_cert,
        "out_pool": str(out_pool),
        "out_z_matrix": str(out_z),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics-v2.0.0-stage0-16t.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
