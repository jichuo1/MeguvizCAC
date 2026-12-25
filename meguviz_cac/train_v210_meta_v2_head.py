# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.1.0 Zero-PII `Meta-V2.1` Side-Head Trainer & Pure-FP32 ONNX Exporter.

Strict Zero-PII Contract:
  - Uses ONLY 14 non-PII contextual/behavioral/cohort features across 4 independently maskable groups:
      Group 0 (`clock`):
        0. cron_01_02        (CST minute in {1, 2})
        1. cron_00_04        (0 <= minute <= 4)
        2. cron_30_34        (30 <= minute <= 34)
        3. cron_qtr15        (minute % 15 <= 4)
        4. night_cst         (00:00..05:59 CST)
      Group 1 (`struct`):
        5. is_top            (top-level comment == 1)
        6. is_reply          (reply-level comment == 1, signed protective w <= 0)
      Group 2 (`title`):
        7. title_lcs_ge4     (LCS(comment, video_title) >= 4)
        8. title_lcs_ratio   (LCS / max(1, min(len(comment), len(title))))
      Cross-video (`any_valid` gated):
        9. xvid_dup_ge2      (cross_vid_exact_dup_cnt >= 2)
      Group 3 (`cohort`, strictly Leave-One-Out using peer text probs + peer texts ONLY):
       10. same_vid_max_3g         (max trigram Jaccard among peers in same video)
       11. same_vid_echo_sim_x_p   (max (trigram Jaccard * peer prob_ai_text))
       12. loo_vid_eb_excess       (EB-shrunk LOO video AI rate ((sum(p)+10*0.05)/(n+10)) - 0.05)
       13. loo_vid_raid_top        (max(0, loo_vid_eb_excess) * is_top)
  - NEVER touches `like_count`, `uid`, `uname`, `ip`, or `account_level`.
  - Orthogonal Two-Block Bayes-LLR fit (Block 1 Single + Block 2 Cohort) + Clean-Section Guard +
    2-Tier Hard/Soft Clamping + Length-Capacity Asymmetric Gate.
  - Pure FP32 Opset-17 ONNX (`Tile=Loop=If=NonZero=TopK=0`) with guaranteed bit-exact 0.0 drift when
    `group_mask4 == [0,0,0,0]` AND exact 0.0 cohort drift when `group_mask4[:, 3] == 0`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn as nn

from .train_v202_meta11_head import _eval_probs_or_logits, _load_jsonl_any
from .v180_mesosphere_prime import _count_forbidden_ops

META_V2_FEATURE_NAMES: tuple[str, ...] = (
    "cron_01_02",
    "cron_00_04",
    "cron_30_34",
    "cron_qtr15",
    "night_cst",
    "is_top",
    "is_reply",
    "title_lcs_ge4",
    "title_lcs_ratio",
    "xvid_dup_ge2",
    "same_vid_max_3g",
    "same_vid_echo_sim_x_p",
    "loo_vid_eb_excess",
    "loo_vid_raid_top",
)

META_V2_MASK_GROUPS: tuple[str, ...] = ("clock", "struct", "title", "cohort")

# Feature -> mask group index (0..3; -1 denotes gated by any_valid = clamp(sum(group_mask4), 0, 1))
_FEAT_GROUP_MAP: tuple[int, ...] = (0, 0, 0, 0, 0, 1, 1, 2, 2, -1, 3, 3, 3, 3)

# Signed domain-monotonicity bounds matched to empirical Meta-V2.1 validation
_BOUNDS_14: tuple[tuple[float, float], ...] = (
    (0.0, 1.5),   # 0: cron_01_02 (Hard)
    (0.0, 0.8),   # 1: cron_00_04 (Soft)
    (0.0, 0.8),   # 2: cron_30_34 (Soft)
    (0.0, 0.6),   # 3: cron_qtr15 (Soft)
    (0.0, 0.6),   # 4: night_cst (Soft)
    (0.0, 0.8),   # 5: is_top (Soft)
    (-1.0, 0.0),  # 6: is_reply (Protective <= 0)
    (0.0, 1.2),   # 7: title_lcs_ge4 (Hard)
    (0.0, 2.5),   # 8: title_lcs_ratio (Hard)
    (0.0, 2.5),   # 9: xvid_dup_ge2 (Hard)
    (0.0, 1.5),   # 10: same_vid_max_3g (Hard cohort)
    (0.0, 5.0),   # 11: same_vid_echo_sim_x_p (Hard cohort)
    (0.0, 5.0),   # 12: loo_vid_eb_excess (Signed EB excess: <0 on clean vids, >0 on raided)
    (0.0, 5.0),   # 13: loo_vid_raid_top (Raid top-level interaction)
)

# Sparse / naturally zero-anchored columns keep mu_hu[j] = 0.0
_ZERO_ANCHOR_COLS: frozenset[int] = frozenset({0, 6, 7, 9, 10, 11, 12, 13})

ALPHA_SINGLE_DEFAULT = 0.80
ALPHA_COHORT_DEFAULT = 1.00
CLEAN_DAMP_DEFAULT = 0.65
CLEAN_PROT_DEFAULT = 0.55
HARD_CLAMP_MAX = 3.0
SOFT_CLAMP_MIN = -1.5
SOFT_CLAMP_MAX = 0.9


def _lcs_len_v210(a: str, b: str) -> int:
    if not a or not b:
        return 0
    a_s, b_s = a[:160], b[:100]
    lb = len(b_s)
    prev = [0] * (lb + 1)
    best = 0
    for ca in a_s:
        curr = [0] * (lb + 1)
        for j, cb in enumerate(b_s, 1):
            if ca == cb:
                v = prev[j - 1] + 1
                curr[j] = v
                if v > best:
                    best = v
        prev = curr
    return best


def _trigrams_v210(s: str) -> set[str]:
    clean = re.sub(r"[\s，。！？!?,.\-—「」『』\[\]()（）]", "", s)
    return {clean[i : i + 3] for i in range(len(clean) - 2)} if len(clean) >= 3 else set()


def _parse_posted_ts_any(row: dict[str, Any]) -> int | None:
    pts = row.get("posted_ts")
    if pts is not None:
        try:
            v = int(pts)
            if v > 1_000_000_000:
                return v
        except Exception:
            pass
    disp = str(row.get("posted_at_display") or row.get("posted_time_display") or "").strip()
    if disp:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                dt = datetime.strptime(disp, fmt).replace(tzinfo=timezone(timedelta(hours=8)))
                return int(dt.timestamp())
            except Exception:
                pass
    return None


def extract_meta_v2_features_batch(
    rows: list[dict[str, Any]],
    prob_ai_text: np.ndarray,
    use_cohort: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts `(meta14, group_mask4, text_len)` strictly Zero-PII & Leave-One-Out for a comment batch."""
    n = len(rows)
    p_arr = np.asarray(prob_ai_text, dtype=np.float64).reshape(-1)
    X = np.zeros((n, 14), dtype=np.float32)
    M = np.zeros((n, 4), dtype=np.float32)
    L = np.array([float(len(str(r.get("text") or ""))) for r in rows], dtype=np.float32)

    vid_idx: dict[str, list[int]] = defaultdict(list)
    tris = [_trigrams_v210(str(r.get("text") or "")) for r in rows]
    for i, r in enumerate(rows):
        vid = str(r.get("video_id") or "").strip()
        if vid:
            vid_idx[vid].append(i)

    for i, r in enumerate(rows):
        mf = r.get("meta_features") if isinstance(r.get("meta_features"), dict) else {}
        pts = _parse_posted_ts_any(r)
        if pts is not None:
            dt = datetime.fromtimestamp(pts, tz=timezone(timedelta(hours=8)))
            m, h = dt.minute, dt.hour
            M[i, 0] = 1.0
            X[i, 0] = 1.0 if m in (1, 2) else 0.0
            X[i, 1] = 1.0 if (0 <= m <= 4) else 0.0
            X[i, 2] = 1.0 if (30 <= m <= 34) else 0.0
            X[i, 3] = 1.0 if ((m % 15) <= 4) else 0.0
            X[i, 4] = 1.0 if (0 <= h <= 5) else 0.0
        elif mf and any(k in mf for k in ("cron_01_02", "cron_00_04", "night_cst")):
            M[i, 0] = 1.0
            X[i, 0] = 1.0 if bool(mf.get("cron_01_02", False)) else 0.0
            X[i, 1] = 1.0 if bool(mf.get("cron_00_04", False)) else 0.0
            X[i, 2] = 1.0 if bool(mf.get("cron_30_34", False)) else 0.0
            X[i, 3] = 1.0 if bool(mf.get("cron_qtr15", False)) else 0.0
            X[i, 4] = 1.0 if bool(mf.get("night_cst", False)) else 0.0

        if ("is_top" in r) or ("comment_level" in r) or ("is_top" in mf):
            M[i, 1] = 1.0
            if "is_top" in r:
                is_top = bool(r["is_top"])
            elif "is_top" in mf:
                is_top = bool(mf["is_top"])
            else:
                is_top = str(r.get("comment_level") or "").lower() == "top"
            X[i, 5] = 1.0 if is_top else 0.0
            X[i, 6] = 1.0 - X[i, 5]
        else:
            is_top = False

        vt = str(r.get("video_title") or r.get("title") or "").strip()
        txt_s = str(r.get("text") or "")
        if vt:
            M[i, 2] = 1.0
            lcs = float(_lcs_len_v210(txt_s, vt))
            X[i, 7] = 1.0 if lcs >= 4.0 else 0.0
            X[i, 8] = float(min(1.0, lcs / max(1.0, float(min(len(txt_s), len(vt))))))
        elif mf and ("title_lcs" in mf or "title_lcs_len" in mf):
            M[i, 2] = 1.0
            lcs = float(mf.get("title_lcs", mf.get("title_lcs_len", 0.0)))
            X[i, 7] = 1.0 if lcs >= 4.0 else 0.0
            X[i, 8] = float(min(1.0, lcs / max(1.0, float(len(txt_s)))))

        xdup = r.get("cross_vid_exact_dup_cnt", mf.get("cross_vid_exact_dup_cnt", 1))
        X[i, 9] = 1.0 if float(xdup) >= 2.0 else 0.0

        vid = str(r.get("video_id") or "").strip()
        peers = [j for j in vid_idx.get(vid, []) if j != i] if (use_cohort and vid) else []
        if use_cohort and len(peers) >= 2:
            M[i, 3] = 1.0
            best_sim = 0.0
            best_sp = 0.0
            ti = tris[i]
            if ti:
                for j in peers:
                    tj = tris[j]
                    if not tj:
                        continue
                    inter = len(ti & tj)
                    if inter >= 2:
                        sim = float(inter) / float(len(ti | tj))
                        if sim > best_sim:
                            best_sim = sim
                        sp = sim * float(p_arr[j])
                        if sp > best_sp:
                            best_sp = sp
            X[i, 10] = float(best_sim)
            X[i, 11] = float(best_sp)
            peer_p = p_arr[peers]
            eb_rate = (float(peer_p.sum()) + 10.0 * 0.05) / float(len(peers) + 10.0)
            eb_exc = eb_rate - 0.05
            X[i, 12] = float(eb_exc)
            X[i, 13] = float(max(0.0, eb_exc) * float(X[i, 5]))
    return X, M, L


def _build_centered_masked(
    X: np.ndarray,
    M: np.ndarray,
    mu_hu: np.ndarray,
    col_indices: list[int],
) -> np.ndarray:
    Xc = X[:, col_indices].astype(np.float64) - mu_hu[col_indices].astype(np.float64)
    any_valid = np.clip(M.sum(axis=1), 0.0, 1.0).astype(np.float64)
    for k, j in enumerate(col_indices):
        g = _FEAT_GROUP_MAP[j]
        if g >= 0:
            Xc[:, k] *= M[:, g].astype(np.float64)
        else:
            Xc[:, k] *= any_valid
    return Xc


def _fit_orthogonal_block(
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    mu_hu: np.ndarray,
    col_indices: list[int],
    c_val: float = 0.06,
) -> tuple[np.ndarray, float]:
    """Fits signed domain-monotonic balanced logistic log-odds on one orthogonal block."""
    Xs = _build_centered_masked(X, M, mu_hu, col_indices)
    ys = np.asarray(y, dtype=np.float64)
    n, d = Xs.shape
    reg = 1.0 / max(1e-6, float(c_val) * float(max(1, n)))
    n_pos = max(1.0, float(ys.sum()))
    n_neg = max(1.0, float((1.0 - ys).sum()))
    sw = np.where(ys == 1.0, float(n) / (2.0 * n_pos), float(n) / (2.0 * n_neg))

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], float(theta[d])
        lg = Xs @ w + b
        lv = np.maximum(lg, 0.0) - lg * ys + np.log1p(np.exp(-np.abs(lg)))
        loss = float(np.mean(sw * lv) + 0.5 * reg * np.sum(w * w))
        dl = sw * (expit(np.clip(lg, -30.0, 30.0)) - ys) / float(max(1, n))
        grad = np.zeros_like(theta)
        grad[:d] = Xs.T @ dl + reg * w
        grad[d] = float(np.sum(dl))
        return loss, grad

    bounds = [_BOUNDS_14[j] for j in col_indices] + [(-10.0, 10.0)]
    res = minimize(_obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    return res.x[:d].astype(np.float32), float(res.x[d])


class MetaV2FusionModuleV210(nn.Module):
    """Pure FP32 Opset-17 `Meta-V2.1` Side-Head (`Tile=Loop=If=NonZero=TopK=0`, zero Where ops)."""

    def __init__(
        self,
        mu_hu: np.ndarray,
        w_single: np.ndarray,
        w_cohort: np.ndarray,
        alpha_s: float = ALPHA_SINGLE_DEFAULT,
        alpha_c: float = ALPHA_COHORT_DEFAULT,
        clean_damp: float = CLEAN_DAMP_DEFAULT,
        clean_prot: float = CLEAN_PROT_DEFAULT,
        hard_max: float = HARD_CLAMP_MAX,
        soft_min: float = SOFT_CLAMP_MIN,
        soft_max: float = SOFT_CLAMP_MAX,
        gh_short_k: float = 0.03,
        title_in_soft: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("mu_hu", torch.tensor(mu_hu, dtype=torch.float32).view(1, 14))
        self.register_buffer("w_single", torch.tensor(w_single, dtype=torch.float32).view(10))
        self.register_buffer("w_cohort", torch.tensor(w_cohort, dtype=torch.float32).view(4))

        # Group-to-feature matrix [4, 14] for groups 0..3; col 9 uses `any_valid`
        g_mat = np.zeros((4, 14), dtype=np.float32)
        for j, g in enumerate(_FEAT_GROUP_MAP):
            if g >= 0:
                g_mat[g, j] = 1.0
        self.register_buffer("g_mat", torch.tensor(g_mat, dtype=torch.float32))

        xvid_vec = np.zeros((1, 14), dtype=np.float32)
        xvid_vec[0, 9] = 1.0
        self.register_buffer("xvid_vec", torch.tensor(xvid_vec, dtype=torch.float32))

        ws_h = np.zeros((14, 1), dtype=np.float32)
        ws_s = np.zeros((14, 1), dtype=np.float32)
        wc_h = np.zeros((14, 1), dtype=np.float32)
        wc_s = np.zeros((14, 1), dtype=np.float32)
        hard_s_cols = (0, 9) if title_in_soft else (0, 7, 8, 9)
        soft_s_cols = (1, 2, 3, 4, 5, 6, 7, 8) if title_in_soft else (1, 2, 3, 4, 5, 6)
        for j in hard_s_cols:
            ws_h[j, 0] = float(w_single[j]) * float(alpha_s)
        for j in soft_s_cols:
            ws_s[j, 0] = float(w_single[j]) * float(alpha_s)
        for j in (10, 11):
            wc_h[j, 0] = float(w_cohort[j - 10]) * float(alpha_c)
        for j in (12, 13):
            wc_s[j, 0] = float(w_cohort[j - 10]) * float(alpha_c)

        self.register_buffer("w_hard_all", torch.tensor(ws_h + wc_h, dtype=torch.float32))
        self.register_buffer("w_soft_all", torch.tensor(ws_s + wc_s, dtype=torch.float32))
        self.clean_damp = float(clean_damp)
        self.clean_prot = float(clean_prot)
        self.hard_max = float(hard_max)
        self.soft_min = float(soft_min)
        self.soft_max = float(soft_max)
        self.gh_short_k = float(gh_short_k)

    def forward(
        self,
        logit_ai_text: torch.Tensor,
        text_len: torch.Tensor,
        meta14: torch.Tensor,
        group_mask4: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = logit_ai_text.float()
        ln = text_len.float()
        x = meta14.float()
        gm = torch.clamp(group_mask4.float(), 0.0, 1.0)

        any_valid = torch.clamp(gm.sum(dim=-1, keepdim=True), 0.0, 1.0)  # [B, 1]
        m_feat = torch.matmul(gm, self.g_mat) + any_valid * self.xvid_vec  # [B, 14]
        xc = (x - self.mu_hu) * m_feat  # [B, 14]

        dH_raw = torch.matmul(xc, self.w_hard_all).squeeze(-1)
        dS_raw = torch.matmul(xc, self.w_soft_all).squeeze(-1)

        # Clean-Section Anti-FP Guard (uses masked xc[:, 12] & gm[:, 3] -> exact 0.0 when m_cohort==0)
        clean_fac = torch.clamp(-xc[:, 12] / 0.04, 0.0, 1.0) * gm[:, 3]
        damp_mul = 1.0 - self.clean_damp * clean_fac
        dH_g = dH_raw * damp_mul
        dS_g = torch.clamp(dS_raw, min=0.0) * damp_mul + torch.clamp(dS_raw, max=0.0) - self.clean_prot * clean_fac

        dH = torch.clamp(dH_g, 0.0, self.hard_max)
        dS = torch.clamp(dS_g, self.soft_min, self.soft_max)

        # Length-Capacity Asymmetric Uncertainty Gate
        s = torch.sigmoid((24.0 - ln) * (1.0 / 6.0))
        z2 = z * z
        gH = 1.0 / (1.0 + (self.gh_short_k * s + 0.12 * (1.0 - s)) * z2)
        gSp = 1.0 / (1.0 + (0.10 * s + 0.35 * (1.0 - s)) * z2)
        gSn = 1.0 / (1.0 + (0.12 * s + 0.10 * (1.0 - s)) * z2)

        delta_core = gH * dH + gSp * torch.clamp(dS, min=0.0) + gSn * torch.clamp(dS, max=0.0)
        delta = any_valid.squeeze(-1) * delta_core
        logit_ai_fused = z + delta
        prob_ai_fused = torch.sigmoid(logit_ai_fused)
        return logit_ai_fused, prob_ai_fused, delta


def _smoke_stratified_videos(rows: list[dict[str, Any]], max_rows: int = 180) -> list[dict[str, Any]]:
    by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_v[str(r.get("video_id") or f"v_{i}")].append(r)
    mixed = [v for v, lst in by_v.items() if any(float(x.get("y_ai", 0)) >= 0.5 for x in lst) and any(float(x.get("y_ai", 0)) < 0.5 for x in lst)]
    pure_hu = [v for v, lst in by_v.items() if all(float(x.get("y_ai", 0)) < 0.5 for x in lst)]
    out: list[dict[str, Any]] = []
    for v in pure_hu[:2]:
        out.extend(by_v[v][:25])
    for v in mixed:
        if len(out) >= max_rows:
            break
        out.extend(by_v[v][:30])
    return out[:max_rows] if out else rows[:max_rows]


def _recall_at_prec_v210(y: np.ndarray, scores: np.ndarray, target_p: float) -> float:
    from sklearn.metrics import precision_recall_curve

    if len(np.unique(y)) < 2:
        return 0.0
    p, r, _ = precision_recall_curve(y, scores)
    ok = p >= float(target_p)
    return float(r[ok].max()) if np.any(ok) else 0.0


def fit_and_export_meta_v2_head(
    release_dir: Path,
    meta_v2_train_jsonl: Path,
    version: str,
    engine: Any | None = None,
    smoke_test: bool = False,
    c_val: float = 0.06,
    alpha_s: float = ALPHA_SINGLE_DEFAULT,
    alpha_c: float = ALPHA_COHORT_DEFAULT,
    precomputed_prob_ai: np.ndarray | None = None,
    peer_ood_temp: float = 1.6,
    soft_clamp_max: float = SOFT_CLAMP_MAX,
    oof_tune: bool = False,
) -> dict[str, Any]:
    """Fits Orthogonal 2-Block Zero-PII Meta-V2.1 Side-Head, audits OOF + Clean-Section FPs, and exports ONNX."""
    rows = _load_jsonl_any(meta_v2_train_jsonl)
    if smoke_test and len(rows) > 180:
        rows = _smoke_stratified_videos(rows, max_rows=180)
    if precomputed_prob_ai is not None and len(precomputed_prob_ai) != len(rows):
        raise ValueError(f"precomputed_prob_ai len={len(precomputed_prob_ai)} != rows len={len(rows)}")

    texts = [str(r["text"]) for r in rows]
    y = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in rows], dtype=np.int32)
    groups = np.array([str(r.get("video_id") or r.get("bench_id") or i) for i, r in enumerate(rows)])
    is_pure_hu = np.array([bool(r.get("is_pure_hu_vid", False)) for r in rows], dtype=bool)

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
                raise RuntimeError(f"Meta-V2.1 GPU vs ORT prob mismatch: {gpu_vs_ort_prob_max_diff}")
    else:
        if engine is None:
            from .v210_apex_prism_v2 import MeguvizV210CascadeEngine

            engine = MeguvizV210CascadeEngine(release_dir, intra_threads=4, r0_threads=2)
        preds = engine.predict_batch(texts, max_batch=64, force_full=False)
        p_cal = np.clip(np.array([float(o["prob_ai"]) for o in preds], dtype=np.float64), 1e-5, 1.0 - 1e-5)

    z_text = np.log(p_cal / (1.0 - p_cal)).astype(np.float32)
    eff_peer_temp = max(1.0, float(peer_ood_temp))
    p_peer = expit(z_text.astype(np.float64) / eff_peer_temp) if eff_peer_temp > 1.0 else p_cal

    X, M, L = extract_meta_v2_features_batch(rows, p_peer, use_cohort=True)
    hu_m = y == 0
    mu_hu = X[hu_m].mean(axis=0).astype(np.float32) if np.any(hu_m) else np.zeros((14,), dtype=np.float32)
    for j in _ZERO_ANCHOR_COLS:
        mu_hu[j] = 0.0

    uniq_groups = np.unique(groups)
    n_splits = min(5, len(uniq_groups))
    if n_splits >= 2 and np.all(np.bincount(y) >= 2):
        splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups=groups))
        if not all(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 for tr, va in splits):
            n_sp = min(5, int(y.sum()), int((1 - y).sum()))
            splits = list(StratifiedKFold(n_splits=max(2, n_sp), shuffle=True, random_state=42).split(X, y))
            cv_kind = "stratified_fallback"
        else:
            cv_kind = "video_group_kfold"
    else:
        splits = [(np.arange(len(y)), np.arange(len(y)))]
        cv_kind = "in_sample_tiny"

    s_cols = list(range(10))
    c_cols = list(range(10, 14))
    best_c = float(c_val)
    best_alpha_s = float(alpha_s)
    best_alpha_c = float(alpha_c)
    best_clean_damp = float(CLEAN_DAMP_DEFAULT)
    best_clean_prot = float(CLEAN_PROT_DEFAULT)
    best_soft_max = float(soft_clamp_max)
    best_hard_max = float(HARD_CLAMP_MAX)
    best_gh_short_k = 0.03
    best_title_in_soft = False

    def _fit_fold_blocks(cv_c: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]]:
        fold_fits = []
        for tr, va in splits:
            mu_f = X[tr][y[tr] == 0].mean(axis=0).astype(np.float32) if np.any(y[tr] == 0) else mu_hu
            for j in _ZERO_ANCHOR_COLS:
                mu_f[j] = 0.0
            ws_f, bs_f = _fit_orthogonal_block(X[tr], M[tr], y[tr], mu_f, s_cols, c_val=cv_c)
            wc_f, bc_f = _fit_orthogonal_block(X[tr], M[tr], y[tr], mu_f, c_cols, c_val=cv_c)
            fold_fits.append((va, mu_f, ws_f, bs_f, wc_f, bc_f))
        return fold_fits

    def _eval_oof_cfg(
        fold_fits: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]],
        a_s: float,
        a_c: float,
        c_damp: float,
        c_prot: float,
        s_max: float,
        h_max: float,
        gh_k: float,
        t_soft: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        oof_s = np.zeros(len(y), dtype=np.float64)
        oof_c = np.zeros(len(y), dtype=np.float64)
        oof_f = np.zeros(len(y), dtype=np.float64)
        for va, mu_f, ws_f, bs_f, wc_f, bc_f in fold_fits:
            mod_f = MetaV2FusionModuleV210(
                mu_f, ws_f, wc_f,
                alpha_s=a_s, alpha_c=a_c, clean_damp=c_damp, clean_prot=c_prot,
                hard_max=h_max, soft_max=s_max, gh_short_k=gh_k, title_in_soft=t_soft,
            ).cpu().eval()
            with torch.no_grad():
                lf_va, _, _ = mod_f(
                    torch.from_numpy(z_text[va]), torch.from_numpy(L[va]),
                    torch.from_numpy(X[va]), torch.from_numpy(M[va]),
                )
            oof_s[va] = _build_centered_masked(X[va], M[va], mu_f, s_cols) @ ws_f.astype(np.float64) + bs_f
            oof_c[va] = _build_centered_masked(X[va], M[va], mu_f, c_cols) @ wc_f.astype(np.float64) + bc_f
            oof_f[va] = lf_va.numpy()
        return oof_s, oof_c, oof_f

    oof_tune_info: dict[str, Any] = {"enabled": bool(oof_tune and not smoke_test)}
    if oof_tune and (not smoke_test) and len(np.unique(y)) == 2:
        p_t_clean_ref = expit(np.clip(z_text[is_pure_hu], -30.0, 30.0)) if np.any(is_pure_hu) else np.zeros((0,), dtype=np.float64)
        t_fp50_ref = int((p_t_clean_ref >= 0.50).sum())
        t_fp15_ref = int((p_t_clean_ref >= 0.15).sum())
        short_m = L <= 24.0
        has_short_both = bool(np.any(short_m) and len(np.unique(y[short_m])) == 2)

        def _score_oof(oof_f: np.ndarray) -> tuple[bool, float]:
            if np.any(is_pure_hu):
                p_f_c = expit(np.clip(oof_f[is_pure_hu], -30.0, 30.0))
                if int((p_f_c >= 0.50).sum()) > t_fp50_ref:
                    return False, -1e9
                if int((p_f_c >= 0.15).sum()) > t_fp15_ref:
                    return False, -1e9
                if float(np.max(p_f_c - p_t_clean_ref)) > 0.045:
                    return False, -1e9
            ev = _eval_probs_or_logits(y, oof_f)
            r99 = _recall_at_prec_v210(y, oof_f, 0.99)
            sc = 0.40 * r99 + 0.30 * float(ev["r98"]) + 0.15 * float(ev["r95"]) + 0.15 * float(ev["pr"])
            if has_short_both:
                ev_sh = _eval_probs_or_logits(y[short_m], oof_f[short_m])
                sh_r99 = _recall_at_prec_v210(y[short_m], oof_f[short_m], 0.99)
                sc += 0.15 * (0.5 * sh_r99 + 0.5 * float(ev_sh["r98"]))
            return True, float(sc)

        c_grid = (0.06, 0.25, 0.80, 2.0)
        best_sc = -1e9
        best_fold_fits: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] | None = None
        best_oof_triple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # Stage A: pick best c_val + title_in_soft strictly on OOF
        for cv_c in c_grid:
            ff = _fit_fold_blocks(cv_c)
            for t_soft in (False, True):
                for a_s, a_c, s_max, h_max, gh_k in (
                    (0.80, 1.00, float(soft_clamp_max), 3.0, 0.030),
                    (0.55, 1.00, 0.25, 4.0, 0.015),
                    (0.75, 1.25, 0.20, 5.0, 0.008),
                    (0.40, 0.85, 0.20, 3.5, 0.020),
                ):
                    os_, oc_, of_ = _eval_oof_cfg(ff, a_s, a_c, CLEAN_DAMP_DEFAULT, CLEAN_PROT_DEFAULT, s_max, h_max, gh_k, t_soft=t_soft)
                    ok_g, sc = _score_oof(of_)
                    if ok_g and sc > best_sc:
                        best_sc = sc
                        best_c, best_alpha_s, best_alpha_c = cv_c, a_s, a_c
                        best_soft_max, best_hard_max, best_gh_short_k = s_max, h_max, gh_k
                        best_title_in_soft = t_soft
                        best_fold_fits = ff
                        best_oof_triple = (os_, oc_, of_)
        # Stage B: refine fusion hyperparams around best_c strictly on OOF
        if best_fold_fits is not None:
            for t_soft in (False, True):
                for a_s in (0.35, 0.55, 0.80, 1.05):
                    for a_c in (0.75, 1.05, 1.35):
                        for s_max in (0.15, 0.30, 0.50):
                            for h_max, gh_k in ((3.0, 0.030), (4.5, 0.012), (5.5, 0.006)):
                                for c_damp, c_prot in ((0.65, 0.55), (0.80, 0.75)):
                                    os_, oc_, of_ = _eval_oof_cfg(best_fold_fits, a_s, a_c, c_damp, c_prot, s_max, h_max, gh_k, t_soft=t_soft)
                                    ok_g, sc = _score_oof(of_)
                                    if ok_g and sc > best_sc:
                                        best_sc = sc
                                        best_alpha_s, best_alpha_c = a_s, a_c
                                        best_clean_damp, best_clean_prot = c_damp, c_prot
                                        best_soft_max, best_hard_max, best_gh_short_k = s_max, h_max, gh_k
                                        best_title_in_soft = t_soft
                                        best_oof_triple = (os_, oc_, of_)
        if best_oof_triple is not None:
            oof_single, oof_cohort, oof_fused = best_oof_triple
            oof_tune_info.update({
                "best_score": round(float(best_sc), 5),
                "c_val": best_c,
                "alpha_s": best_alpha_s,
                "alpha_c": best_alpha_c,
                "clean_damp": best_clean_damp,
                "clean_prot": best_clean_prot,
                "soft_max": best_soft_max,
                "hard_max": best_hard_max,
                "gh_short_k": best_gh_short_k,
                "title_in_soft": best_title_in_soft,
            })
        else:
            fold_fits = _fit_fold_blocks(best_c)
            oof_single, oof_cohort, oof_fused = _eval_oof_cfg(
                fold_fits, best_alpha_s, best_alpha_c, best_clean_damp, best_clean_prot, best_soft_max, best_hard_max, best_gh_short_k, t_soft=best_title_in_soft
            )
    else:
        fold_fits = _fit_fold_blocks(best_c)
        oof_single, oof_cohort, oof_fused = _eval_oof_cfg(
            fold_fits, best_alpha_s, best_alpha_c, best_clean_damp, best_clean_prot, best_soft_max, best_hard_max, best_gh_short_k, t_soft=best_title_in_soft
        )

    w_single, _ = _fit_orthogonal_block(X, M, y, mu_hu, s_cols, c_val=best_c)
    w_cohort, _ = _fit_orthogonal_block(X, M, y, mu_hu, c_cols, c_val=best_c)

    ev_text = {**_eval_probs_or_logits(y, z_text), "r99": round(_recall_at_prec_v210(y, z_text, 0.99), 4)}
    ev_single = _eval_probs_or_logits(y, oof_single)
    ev_both_meta = _eval_probs_or_logits(y, best_alpha_s * oof_single + best_alpha_c * oof_cohort)
    ev_fused = {**_eval_probs_or_logits(y, oof_fused), "r99": round(_recall_at_prec_v210(y, oof_fused, 0.99), 4)}

    clean_audit: dict[str, Any] = {"n_pure_hu_rows": int(is_pure_hu.sum())}
    if np.any(is_pure_hu):
        p_t_clean = expit(np.clip(z_text[is_pure_hu], -30.0, 30.0))
        p_f_clean = expit(np.clip(oof_fused[is_pure_hu], -30.0, 30.0))
        clean_audit.update({
            "text_fp50": int((p_t_clean >= 0.50).sum()),
            "fused_fp50": int((p_f_clean >= 0.50).sum()),
            "text_fp15": int((p_t_clean >= 0.15).sum()),
            "fused_fp15": int((p_f_clean >= 0.15).sum()),
            "max_prob_shift": round(float(np.max(p_f_clean - p_t_clean)), 5),
        })

    mod = MetaV2FusionModuleV210(
        mu_hu, w_single, w_cohort,
        alpha_s=best_alpha_s, alpha_c=best_alpha_c,
        clean_damp=best_clean_damp, clean_prot=best_clean_prot,
        hard_max=best_hard_max, soft_max=best_soft_max, gh_short_k=best_gh_short_k,
        title_in_soft=best_title_in_soft,
    ).cpu().eval()
    onnx_p = release_dir / "v210_meta_v2_fusion.onnx"
    torch.onnx.export(
        mod,
        (
            torch.randn((4,), dtype=torch.float32),
            torch.full((4,), 28.0, dtype=torch.float32),
            torch.rand((4, 14), dtype=torch.float32),
            torch.ones((4, 4), dtype=torch.float32),
        ),
        str(onnx_p),
        input_names=["logit_ai_text", "text_len", "meta14", "group_mask4"],
        output_names=["logit_ai_fused", "prob_ai_fused", "delta_meta"],
        dynamic_axes={
            "logit_ai_text": {0: "B"},
            "text_len": {0: "B"},
            "meta14": {0: "B"},
            "group_mask4": {0: "B"},
            "logit_ai_fused": {0: "B"},
            "prob_ai_fused": {0: "B"},
            "delta_meta": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    forb = _count_forbidden_ops(onnx_p)
    forb_tot = int(sum(forb.values()))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])

    # Mandatory ONNX Parity + All-Mask-Zero Drift + Cohort-Mask-Zero Drift Gates
    rng = np.random.default_rng(20262102)
    tz = rng.normal(0.0, 3.0, size=(64,)).astype(np.float32)
    tl = rng.uniform(4.0, 120.0, size=(64,)).astype(np.float32)
    tm = rng.uniform(-0.04, 1.0, size=(64, 14)).astype(np.float32)
    tgm = (rng.uniform(0.0, 1.0, size=(64, 4)) > 0.35).astype(np.float32)
    with torch.no_grad():
        pt_lf, pt_pf, pt_dm = mod(torch.from_numpy(tz), torch.from_numpy(tl), torch.from_numpy(tm), torch.from_numpy(tgm))
    ort_lf, ort_pf, ort_dm = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta14": tm, "group_mask4": tgm})
    max_diff = float(max(
        np.max(np.abs(pt_lf.numpy() - ort_lf)),
        np.max(np.abs(pt_pf.numpy() - ort_pf)),
        np.max(np.abs(pt_dm.numpy() - ort_dm)),
    ))

    tgm_zero = np.zeros((64, 4), dtype=np.float32)
    ort_lf_z, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta14": tm, "group_mask4": tgm_zero})
    all_masks_zero_drift = float(np.max(np.abs(ort_lf_z - tz)))

    tgm_nocohort = np.ones((64, 4), dtype=np.float32)
    tgm_nocohort[:, 3] = 0.0
    tm_pert = tm.copy()
    tm_pert[:, 10:14] = rng.normal(0.5, 0.5, size=(64, 4)).astype(np.float32)
    ort_nc1, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta14": tm, "group_mask4": tgm_nocohort})
    ort_nc2, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta14": tm_pert, "group_mask4": tgm_nocohort})
    cohort_mask_zero_drift = float(np.max(np.abs(ort_nc1 - ort_nc2)))

    passed = bool(max_diff < 1e-6 and all_masks_zero_drift == 0.0 and cohort_mask_zero_drift == 0.0 and forb_tot == 0)

    weights_map = {fn: round(float(w_single[j]), 6) for j, fn in enumerate(META_V2_FEATURE_NAMES[:10])}
    for k, fn in enumerate(META_V2_FEATURE_NAMES[10:]):
        weights_map[fn] = round(float(w_cohort[k]), 6)

    summary = {
        "schema": "MEGUVIZ_META_V21_ORTHOGONAL_BAYES_LLR_V210",
        "version": version,
        "zero_pii_verified": True,
        "excluded_pii_fields": ["like_count", "uid", "uname", "ip", "account_level"],
        "feature_names": list(META_V2_FEATURE_NAMES),
        "mask_groups": list(META_V2_MASK_GROUPS),
        "alpha_single": float(best_alpha_s),
        "alpha_cohort": float(best_alpha_c),
        "clean_section_guard": {"damp": float(best_clean_damp), "prot": float(best_clean_prot)},
        "clamp": {"hard_max": float(best_hard_max), "soft_min": SOFT_CLAMP_MIN, "soft_max": float(best_soft_max)},
        "gh_short_k": float(best_gh_short_k),
        "c_val": float(best_c),
        "oof_tune": oof_tune_info,
        "peer_ood_temp": float(eff_peer_temp),
        "used_gpu_precomputed_probs": bool(used_gpu_precomputed),
        "gpu_vs_ort_prob_max_diff": gpu_vs_ort_prob_max_diff,
        "mu_hu": [round(float(x), 6) for x in mu_hu],
        "weights": weights_map,
        "cv_kind": cv_kind,
        "n_rows": int(len(rows)),
        "n_pos": int(y.sum()),
        "n_videos": int(len(uniq_groups)),
        "oof_metrics": {
            "text_only": ev_text,
            "single_meta_only": ev_single,
            "full_meta_only": ev_both_meta,
            "text_plus_meta_v2": ev_fused,
        },
        "clean_section_audit": clean_audit,
        "onnx_file": onnx_p.name,
        "onnx_bytes": int(onnx_p.stat().st_size),
        "onnx_forbidden_ops": forb_tot,
        "ort_vs_pt_max_diff": round(max_diff, 9),
        "all_masks_zero_drift": all_masks_zero_drift,
        "cohort_mask_zero_drift": cohort_mask_zero_drift,
        "pass": passed,
    }
    (release_dir / "meta_v2_fusion_head_v210.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v2.1.0-Meta-V2.1] {version} | rows={len(rows)} ({len(uniq_groups)} vids, {cv_kind}) | "
        f"OOF text={ev_text} -> fused={ev_fused} | SingleMetaROC={ev_single['roc']:.4f} FullMetaROC={ev_both_meta['roc']:.4f} | clean={clean_audit} | "
        f"onnx={onnx_p.stat().st_size}B diff={max_diff:.2e} drift0={all_masks_zero_drift:.1e}/{cohort_mask_zero_drift:.1e} forb={forb_tot} pass={passed}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Meta-V2.1 ONNX gate failed: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.1.0 Zero-PII Meta-V2.1 Side-Head Trainer")
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--meta-v2-train-jsonl", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v2.1.0")
    ap.add_argument("--oof-tune", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    fit_and_export_meta_v2_head(
        args.release_dir, args.meta_v2_train_jsonl, args.version,
        smoke_test=args.smoke_test, oof_tune=bool(args.oof_tune),
    )


if __name__ == "__main__":
    main()
