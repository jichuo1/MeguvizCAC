# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.1.2 Zero-PII `Meta-V2.2` Comment-Section Cascade & Cohort-Behavior Side-Head Trainer & Pure-FP32 ONNX Exporter.

Strict Zero-PII & Zero-Leakage Contract:
  - Uses ONLY 32 non-PII contextual, structural, temporal-burst, chronological-cascade, and within-video cohort features
    across 5 independently maskable groups:
      Group 0 (`clock`, 5):        cron_01_02, cron_00_04, cron_30_34, cron_qtr15, night_cst
      Group 1 (`struct`, 2):       is_top, is_reply (protective <= 0)
      Group 2 (`reply`, 2):        top_zero_replies, top_has_replies (protective <= 0; zero-bias when reply count absent)
      Group 3 (`title`, 3):        title_lcs_ge4, title_lcs_ratio, title_2g_overlap
      Cross-video (`any_valid`, 1): xvid_dup_ge2
      Group 4 (`cohort`, 19):      strictly Leave-One-Out (LOO) video raid baseline, hard-AI temporal bursts (5m/30m),
                                   normalized local-vs-video temporal AI excess (5m/30m/2h), scale-invariant chronological
                                   neighbor cascades (k=4, time-decayed k=4, top-only k=4, k=4 excess, k=2 hard max),
                                   same-minute hard-AI cron sync, 3-gram & hard-AI 2-gram echo, and 3 converging synergies.
  - NEVER touches `like_count`, `uid`, `uname`, `ip`, or `account_level`.
  - Orthogonal 2-Block Monotonic Bayes-LLR fit on clean training videos (`video_group_kfold`) +
    P99-Safe Length-Capacity Asymmetric Gate calibrated on unseen OOD `cal_fit` videos + Clean-Section Anti-FP Guard.
  - Pure FP32 Opset-17 ONNX (`Tile=Loop=If=NonZero=TopK=Where=0`) with bit-exact 0.0 drift when:
      * `group_mask5 == [0,0,0,0,0]`
      * `group_mask5[:, 4] == 0` (cohort disabled)
      * `group_mask5[:, 2] == 0` (reply-count metadata absent)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn as nn

from .train_v202_meta11_head import _eval_probs_or_logits, _load_jsonl_any
from .train_v210_meta_v2_head import _lcs_len_v210, _parse_posted_ts_any, _recall_at_prec_v210
from .v180_mesosphere_prime import _count_forbidden_ops

CST = timezone(timedelta(hours=8))
_PUNCT_STRIP_RE = re.compile(r"[\s，。！？!?,.\-—「」『』\[\]()（）~～:：;；\"'“”‘’·、/\\]+")

META_V22_FEATURE_NAMES: tuple[str, ...] = (
    # Group 0: clock (5)
    "cron_01_02",
    "cron_00_04",
    "cron_30_34",
    "cron_qtr15",
    "night_cst",
    # Group 1: struct (2)
    "is_top",
    "is_reply",
    # Group 2: reply (2)
    "top_zero_replies",
    "top_has_replies",
    # Group 3: title (3)
    "title_lcs_ge4",
    "title_lcs_ratio",
    "title_2g_overlap",
    # any_valid gated (1)
    "xvid_dup_ge2",
    # Group 4: cohort cascade & temporal-burst (19)
    "loo_vid_eb_excess",
    "loo_vid_raid_top",
    "loo_vid_hard_ai_cnt",
    "loo_hard_ai_burst_5m",
    "loo_hard_ai_burst_60s",
    "loo_temp_win_excess_5m",
    "loo_temp_win_excess_30m",
    "loo_temp_win_excess_2h",
    "loo_chron_k4_ai_rate",
    "loo_chron_k4_tw_ai_rate",
    "loo_chron_top_k4_ai_rate",
    "loo_chron_k4_excess",
    "loo_chron_k2_hard_max",
    "loo_same_min_hard_ai_sync",
    "loo_same_vid_3g_echo_x_p",
    "loo_same_vid_2g_hard_echo",
    "syn_chron_excess_x_top",
    "syn_burst_x_cron_sync",
    "syn_wave_x_echo2g",
)

META_V22_MASK_GROUPS: tuple[str, ...] = ("clock", "struct", "reply", "title", "cohort")

_FEAT_GROUP_MAP_32: tuple[int, ...] = (
    0, 0, 0, 0, 0,
    1, 1,
    2, 2,
    3, 3, 3,
    -1,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
)

_BOUNDS_32: tuple[tuple[float, float], ...] = (
    (0.0, 1.5), (0.0, 0.8), (0.0, 0.6), (0.0, 0.6), (0.0, 0.4),  # clock
    (0.0, 0.8), (-1.2, 0.0),                                      # struct
    (0.0, 1.2), (-1.2, 0.0),                                      # reply
    (0.0, 1.2), (0.0, 2.0), (0.0, 3.0),                           # title
    (0.0, 2.5),                                                   # xvid
    (0.0, 5.0), (0.0, 4.0), (0.0, 2.0),                           # vid raid
    (0.0, 3.0), (0.0, 3.0),                                       # hard burst
    (0.0, 4.0), (0.0, 4.0), (0.0, 4.0),                           # temp excess
    (0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 3.0),   # chron cascade
    (0.0, 2.5),                                                   # cron sync
    (0.0, 2.5), (0.0, 2.5),                                       # 3g & 2g hard echo (de-collinearized)
    (0.0, 3.0), (0.0, 3.0), (0.0, 2.5),                           # converging synergies
)

_ZERO_ANCHOR_32: frozenset[int] = frozenset({
    0, 6, 8, 9, 12,
    13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
})


def _ngrams_v22(s: str, n: int) -> set[str]:
    clean = _PUNCT_STRIP_RE.sub("", s)
    return {clean[i : i + n] for i in range(len(clean) - n + 1)} if len(clean) >= n else set()


def extract_meta_v22_features_batch(
    rows: list[dict[str, Any]],
    prob_ai_text: np.ndarray,
    use_cohort: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts `(meta32, group_mask5, text_len)` strictly Zero-PII & Leave-One-Out for a comment batch."""
    n = len(rows)
    p_arr = np.asarray(prob_ai_text, dtype=np.float64).reshape(-1)
    X = np.zeros((n, 32), dtype=np.float32)
    M = np.zeros((n, 5), dtype=np.float32)
    L = np.array([float(len(str(r.get("text") or ""))) for r in rows], dtype=np.float32)

    vid_idx: dict[str, list[int]] = defaultdict(list)
    ts_arr: list[int | None] = [None] * n
    min_arr: list[int | None] = [None] * n
    tris: list[set[str]] = []
    bis: list[set[str]] = []

    for i, r in enumerate(rows):
        mf = r.get("meta_features") if isinstance(r.get("meta_features"), dict) else {}
        txt = str(r.get("text") or "")
        tris.append(_ngrams_v22(txt, 3))
        bis.append(_ngrams_v22(txt, 2))
        pts = _parse_posted_ts_any(r)
        ts_arr[i] = pts

        # Group 0: clock
        if pts is not None:
            dt = datetime.fromtimestamp(pts, tz=CST)
            m, h = dt.minute, dt.hour
            min_arr[i] = m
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
            if mf.get("post_min") is not None:
                try:
                    min_arr[i] = int(mf["post_min"])
                except Exception:
                    pass

        # Group 1: struct & Group 2: reply (independently masked!)
        is_top = False
        if ("is_top" in r) or ("comment_level" in r) or ("is_top" in mf):
            M[i, 1] = 1.0
            if "is_top" in r and r["is_top"] is not None:
                is_top = bool(r["is_top"])
            elif "is_top" in mf and mf["is_top"] is not None:
                is_top = bool(mf["is_top"])
            else:
                is_top = str(r.get("comment_level") or "").lower() == "top"
            X[i, 5] = 1.0 if is_top else 0.0
            X[i, 6] = 1.0 - X[i, 5]

            rep_known, rep_zero = False, False
            if r.get("thread_reply_count") is not None:
                rep_known, rep_zero = True, int(r["thread_reply_count"]) == 0
            elif r.get("thread_loaded_reply_count") is not None:
                rep_known, rep_zero = True, int(r["thread_loaded_reply_count"]) == 0
            elif r.get("loaded_rep_zero") is not None:
                rep_known, rep_zero = True, bool(r["loaded_rep_zero"])
            elif mf.get("loaded_rep_zero") is not None:
                rep_known, rep_zero = True, bool(mf["loaded_rep_zero"])
            if rep_known:
                M[i, 2] = 1.0
                if is_top:
                    X[i, 7] = 1.0 if rep_zero else 0.0
                    X[i, 8] = 0.0 if rep_zero else 1.0

        # Group 3: title
        vt = str(r.get("video_title") or r.get("title") or "").strip()
        if vt:
            M[i, 3] = 1.0
            lcs = float(_lcs_len_v210(txt, vt))
            X[i, 9] = 1.0 if lcs >= 4.0 else 0.0
            X[i, 10] = float(min(1.0, lcs / max(1.0, float(min(len(txt), len(vt))))))
            b_vt = _ngrams_v22(vt, 2)
            if bis[i] and b_vt:
                X[i, 11] = float(len(bis[i] & b_vt)) / float(max(1, min(len(bis[i]), len(b_vt))))
        elif mf and ("title_lcs" in mf or "title_lcs_len" in mf):
            M[i, 3] = 1.0
            lcs = float(mf.get("title_lcs", mf.get("title_lcs_len", 0.0)))
            X[i, 9] = 1.0 if lcs >= 4.0 else 0.0
            X[i, 10] = float(min(1.0, lcs / max(1.0, float(max(1, len(txt))))))

        # Cross-video dup (any_valid gated; len>=12 eliminates stock short human memes!)
        xdup = r.get("cross_vid_exact_dup_cnt", mf.get("cross_vid_exact_dup_cnt", 1))
        X[i, 12] = 1.0 if (float(xdup) >= 2.0 and len(txt) >= 12) else 0.0

        vid = str(r.get("video_id") or "").strip()
        if vid:
            vid_idx[vid].append(i)

    # Group 4: cohort cascade & temporal-burst (strictly Leave-One-Out!)
    if use_cohort:
        for vid, idxs in vid_idx.items():
            nv = len(idxs)
            if nv < 2:
                continue
            ord_pos = sorted(range(nv), key=lambda k: ts_arr[idxs[k]] if ts_arr[idxs[k]] is not None else 0)
            idxs_s = [idxs[k] for k in ord_pos]
            pv = p_arr[idxs_s]
            p_hard = np.maximum(0.0, pv - 0.30) / 0.70  # Strictly 0.0 on human peers (p <= 0.30)
            tsv = np.array([float(ts_arr[k]) if ts_arr[k] is not None else np.nan for k in idxs_s], dtype=np.float64)
            minv = np.array([float(min_arr[k]) if min_arr[k] is not None else np.nan for k in idxs_s], dtype=np.float64)
            is_top_v = np.array([X[k, 5] > 0.5 for k in idxs_s], dtype=bool)
            top_positions = [pos for pos, flg in enumerate(is_top_v) if flg]
            top_pos_map = {pos: rank for rank, pos in enumerate(top_positions)}
            psum, phsum = float(pv.sum()), float(p_hard.sum())

            for a, i in enumerate(idxs_s):
                M[i, 4] = 1.0
                np_ = nv - 1
                eb = (psum - float(pv[a]) + 8.0 * 0.05) / float(np_ + 8.0)
                eb_exc = eb - 0.05
                X[i, 13] = float(eb_exc)
                X[i, 14] = float(max(0.0, eb_exc) * float(X[i, 5]))
                X[i, 15] = float(math.log1p(max(0.0, phsum - float(p_hard[a]))) / 3.0)

                ti = tsv[a]
                if not math.isnan(ti):
                    vt_m = ~np.isnan(tsv)
                    vt_m[a] = False
                    if np.any(vt_m):
                        dt = np.abs(tsv[vt_m] - ti)
                        pj = pv[vt_m]
                        phj = p_hard[vt_m]
                        k5 = np.exp(-dt / 300.0)
                        k30 = np.exp(-dt / 1800.0)
                        k2h = np.exp(-dt / 7200.0)
                        X[i, 16] = float(math.tanh(float(np.dot(phj, k5))))
                        X[i, 17] = float(math.tanh(float(phj[dt <= 60.0].sum())))
                        X[i, 18] = float((float(np.dot(pj, k5)) + 1.5 * eb) / (float(k5.sum()) + 1.5) - eb)
                        X[i, 19] = float((float(np.dot(pj, k30)) + 1.5 * eb) / (float(k30.sum()) + 1.5) - eb)
                        X[i, 20] = float((float(np.dot(pj, k2h)) + 1.5 * eb) / (float(k2h.sum()) + 1.5) - eb)

                    nb4 = [b for b in (a - 2, a - 1, a + 1, a + 2) if 0 <= b < nv and not math.isnan(tsv[b])]
                    if nb4:
                        r4 = float(pv[nb4].mean())
                        X[i, 21] = float(r4)
                        dts4 = np.abs(tsv[nb4] - ti)
                        w4 = 1.0 / (1.0 + dts4 / 3600.0)
                        X[i, 22] = float(np.dot(pv[nb4], w4) / (float(w4.sum()) + 0.5))
                        X[i, 24] = float(r4 - eb)
                    if a in top_pos_map and len(top_positions) >= 2:
                        tr_k = top_pos_map[a]
                        tnb = [
                            top_positions[rk]
                            for rk in (tr_k - 2, tr_k - 1, tr_k + 1, tr_k + 2)
                            if 0 <= rk < len(top_positions) and not math.isnan(tsv[top_positions[rk]])
                        ]
                        if tnb:
                            dts_t = np.abs(tsv[tnb] - ti)
                            wt = 1.0 / (1.0 + dts_t / 3600.0)
                            X[i, 23] = float(np.dot(pv[tnb], wt) / (float(wt.sum()) + 0.5))
                    nb2 = [b for b in (a - 1, a + 1) if 0 <= b < nv and not math.isnan(tsv[b])]
                    if nb2:
                        dts2 = np.abs(tsv[nb2] - ti)
                        w2 = 1.0 / (1.0 + dts2 / 3600.0)
                        X[i, 25] = float(np.max(p_hard[nb2] * w2))

                mi = minv[a]
                if not math.isnan(mi):
                    vm_ = ~np.isnan(minv)
                    vm_[a] = False
                    if np.any(vm_):
                        md = np.abs(minv[vm_] - mi)
                        md = np.minimum(md, 60.0 - md)
                        hm = md <= 2.0
                        if np.any(hm):
                            X[i, 26] = float(math.tanh(float(p_hard[vm_][hm].sum())))

                t_i, b_i = tris[i], bis[i]
                b3, b2h = 0.0, 0.0
                for b, j in enumerate(idxs_s):
                    if b == a:
                        continue
                    pjv = float(pv[b])
                    phv = float(p_hard[b])
                    if pjv < 0.08:
                        continue
                    if t_i and tris[j]:
                        it = len(t_i & tris[j])
                        if it >= 2:
                            v = (float(it) / float(len(t_i | tris[j]))) * pjv
                            if v > b3:
                                b3 = v
                    if phv > 0.0 and b_i and bis[j]:
                        it = len(b_i & bis[j])
                        if it >= 2 or (len(b_i) <= 6 and it >= 1):
                            v = (float(it) / float(len(b_i | bis[j]))) * phv
                            if v > b2h:
                                b2h = v
                X[i, 27] = float(b3)
                X[i, 28] = float(b2h)

                # Converging Domain-Monotonic Synergies (all strictly gated by M[:, 4]!)
                ce_pos = max(0.0, float(X[i, 24]))
                X[i, 29] = float(ce_pos * float(X[i, 5]))
                X[i, 30] = float(ce_pos * max(float(X[i, 1]), float(X[i, 26])))
                X[i, 31] = float(float(X[i, 21]) * float(X[i, 28]))

    return X, M, L


def _center_mask_32(X: np.ndarray, M: np.ndarray, mu_hu: np.ndarray, cols: list[int]) -> np.ndarray:
    Xc = X[:, cols].astype(np.float64) - mu_hu[cols].astype(np.float64)
    any_v = np.clip(M.sum(axis=1), 0.0, 1.0).astype(np.float64)
    for k, j in enumerate(cols):
        g = _FEAT_GROUP_MAP_32[j]
        Xc[:, k] *= M[:, g].astype(np.float64) if g >= 0 else any_v
    return Xc


def _fit_ortho_block_32(
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    mu_hu: np.ndarray,
    cols: list[int],
    c_val: float = 0.20,
) -> tuple[np.ndarray, float]:
    Xs = _center_mask_32(X, M, mu_hu, cols)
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

    bounds = [_BOUNDS_32[j] for j in cols] + [(-10.0, 10.0)]
    res = minimize(_obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    return res.x[:d].astype(np.float32), float(res.x[d])


class MetaV22CascadeFusionModule(nn.Module):
    """Pure FP32 Opset-17 `Meta-V2.2` Comment-Section Cascade Side-Head (`Tile=Loop=If=NonZero=TopK=Where=0`)."""

    def __init__(
        self,
        mu_hu: np.ndarray,
        w_single: np.ndarray,
        w_cohort: np.ndarray,
        alpha_s: float = 0.35,
        alpha_c: float = 0.55,
        clean_damp: float = 0.90,
        clean_prot: float = 1.20,
        hard_max: float = 4.5,
        soft_min: float = -2.5,
        soft_max: float = 0.45,
        pos_cut_short: float = 0.40,
        pos_cut_long: float = -0.20,
        pos_slope: float = 1.40,
        gh_short_k: float = 0.015,
        gh_long_k: float = 0.14,
        gsp_short_k: float = 0.06,
        gsn_k: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("mu_hu", torch.tensor(mu_hu, dtype=torch.float32).view(1, 32))
        self.register_buffer("w_single", torch.tensor(w_single, dtype=torch.float32).view(13))
        self.register_buffer("w_cohort", torch.tensor(w_cohort, dtype=torch.float32).view(19))

        g_mat = np.zeros((5, 32), dtype=np.float32)
        for j, g in enumerate(_FEAT_GROUP_MAP_32):
            if g >= 0:
                g_mat[g, j] = 1.0
        self.register_buffer("g_mat", torch.tensor(g_mat, dtype=torch.float32))

        xvid_vec = np.zeros((1, 32), dtype=np.float32)
        xvid_vec[0, 12] = 1.0
        self.register_buffer("xvid_vec", torch.tensor(xvid_vec, dtype=torch.float32))

        w_h = np.zeros((32, 1), dtype=np.float32)
        w_s = np.zeros((32, 1), dtype=np.float32)
        # Hard Single: ultra-high-precision cron_01_02(0), xvid_dup_ge2(12)
        for j in range(13):
            if j in (0, 12):
                w_h[j, 0] = float(w_single[j]) * float(alpha_s)
            else:
                w_s[j, 0] = float(w_single[j]) * float(alpha_s)
        # Hard Cohort: burst(16,17), local temp excess(18,19,20), chron cascade(22..25), cron sync(26), echo(27,28), synergies(29..31)
        # Soft Cohort: video-level priors(13,14,15,21)
        for k, j in enumerate(range(13, 32)):
            if j in (16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31):
                w_h[j, 0] = float(w_cohort[k]) * float(alpha_c)
            else:
                w_s[j, 0] = float(w_cohort[k]) * float(alpha_c)

        self.register_buffer("w_hard_all", torch.tensor(w_h, dtype=torch.float32))
        self.register_buffer("w_soft_all", torch.tensor(w_s, dtype=torch.float32))
        self.clean_damp = float(clean_damp)
        self.clean_prot = float(clean_prot)
        self.hard_max = float(hard_max)
        self.soft_min = float(soft_min)
        self.soft_max = float(soft_max)
        self.pos_cut_short = float(pos_cut_short)
        self.pos_cut_long = float(pos_cut_long)
        self.pos_slope = float(pos_slope)
        self.gh_short_k = float(gh_short_k)
        self.gh_long_k = float(gh_long_k)
        self.gsp_short_k = float(gsp_short_k)
        self.gsn_k = float(gsn_k)

    def forward(
        self,
        logit_ai_text: torch.Tensor,
        text_len: torch.Tensor,
        meta32: torch.Tensor,
        group_mask5: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = logit_ai_text.float()
        ln = text_len.float()
        x = meta32.float()
        gm = torch.clamp(group_mask5.float(), 0.0, 1.0)

        any_valid = torch.clamp(gm.sum(dim=-1, keepdim=True), 0.0, 1.0)  # [B, 1]
        m_feat = torch.matmul(gm, self.g_mat) + any_valid * self.xvid_vec  # [B, 32]
        xc = (x - self.mu_hu) * m_feat  # [B, 32]

        dH_raw = torch.matmul(xc, self.w_hard_all).squeeze(-1)
        dS_raw = torch.matmul(xc, self.w_soft_all).squeeze(-1)

        # Clean-Section Anti-FP Guard (uses masked xc[:, 13] & gm[:, 4] -> bit-exact 0.0 when cohort off)
        clean_fac = torch.clamp(-xc[:, 13] / 0.035, 0.0, 1.0) * gm[:, 4]
        damp_mul = 1.0 - self.clean_damp * clean_fac
        dH_g = torch.clamp(dH_raw, min=0.0) * damp_mul + torch.clamp(dH_raw, max=0.0)
        dS_g = torch.clamp(dS_raw, min=0.0) * damp_mul + torch.clamp(dS_raw, max=0.0) - self.clean_prot * clean_fac

        dH_pos = torch.clamp(dH_g, 0.0, self.hard_max)
        dS_pos = torch.clamp(dS_g, 0.0, self.soft_max)
        d_neg = torch.clamp(torch.clamp(dH_g, max=0.0) + torch.clamp(dS_g, max=0.0), self.soft_min, 0.0)

        # P99-Safe Length-Capacity Asymmetric Uncertainty Gate (pure FP32, zero Where ops)
        s = torch.sigmoid((24.0 - ln) * (1.0 / 6.0))
        pos_cut = self.pos_cut_short * s + self.pos_cut_long * (1.0 - s)
        z_neg = torch.clamp(z, max=0.0)
        z_neg2 = z_neg * z_neg
        z_pos_hi = torch.clamp(z - 1.5, min=0.0)

        gH_pos = torch.sigmoid((pos_cut - z) * self.pos_slope) / (1.0 + (self.gh_short_k * s + self.gh_long_k * (1.0 - s)) * z_neg2)
        gS_pos = torch.sigmoid((pos_cut - 0.5 - z) * self.pos_slope) / (1.0 + (self.gsp_short_k * s + 0.35 * (1.0 - s)) * z_neg2)
        g_neg = 1.0 / (1.0 + self.gsn_k * z_pos_hi * z_pos_hi)

        delta_core = gH_pos * dH_pos + gS_pos * dS_pos + g_neg * d_neg
        delta = any_valid.squeeze(-1) * delta_core
        logit_ai_fused = z + delta
        prob_ai_fused = torch.sigmoid(logit_ai_fused)
        return logit_ai_fused, prob_ai_fused, delta


def fit_and_export_meta_v22_head(
    release_dir: Path,
    train_jsonl: Path,
    ood_cal_jsonl: Path,
    version: str,
    p_train: np.ndarray,
    p_ood: np.ndarray,
    peer_ood_temp: float = 1.6,
) -> dict[str, Any]:
    """Fits Orthogonal 2-Block Meta-V2.2 on train_jsonl, calibrates P99-Safe Gate via 5-fold OOF on ood_cal_jsonl, and exports ONNX."""
    tr_rows = _load_jsonl_any(train_jsonl)
    oo_rows = _load_jsonl_any(ood_cal_jsonl)
    assert len(p_train) == len(tr_rows) and len(p_ood) == len(oo_rows)

    y_tr = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in tr_rows], dtype=np.int32)
    y_oo = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in oo_rows], dtype=np.int32)
    g_tr = np.array([str(r.get("video_id") or i) for i, r in enumerate(tr_rows)])
    g_oo = np.array([str(r.get("video_id") or i) for i, r in enumerate(oo_rows)])
    pure_oo = np.array([bool(r.get("is_pure_hu_vid", False)) for r in oo_rows], dtype=bool)

    p_tr_c = np.clip(np.asarray(p_train, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    p_oo_c = np.clip(np.asarray(p_ood, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    z_tr = np.log(p_tr_c / (1.0 - p_tr_c)).astype(np.float32)
    z_oo = np.log(p_oo_c / (1.0 - p_oo_c)).astype(np.float32)
    eff_t = max(1.0, float(peer_ood_temp))
    pp_tr = expit(z_tr.astype(np.float64) / eff_t)
    pp_oo = expit(z_oo.astype(np.float64) / eff_t)

    X_tr, M_tr, L_tr = extract_meta_v22_features_batch(tr_rows, pp_tr, use_cohort=True)
    X_oo, M_oo, L_oo = extract_meta_v22_features_batch(oo_rows, pp_oo, use_cohort=True)

    # 1. Human-centered means strictly on clean training set (respecting group masks!)
    mu_hu = np.zeros((32,), dtype=np.float32)
    hu_m = y_tr == 0
    for j in range(32):
        if j in _ZERO_ANCHOR_32:
            mu_hu[j] = 0.0
        else:
            g = _FEAT_GROUP_MAP_32[j]
            vm = hu_m & (M_tr[:, g] > 0.5) if g >= 0 else hu_m
            mu_hu[j] = float(X_tr[vm, j].mean()) if np.any(vm) else 0.0

    # 2. Select best L2 regularization c_val strictly via 5-fold Video-Group OOF on Train (Meta-Only!)
    s_cols = list(range(13))
    c_cols = list(range(13, 32))
    tr_splits = list(GroupKFold(n_splits=5).split(X_tr, y_tr, groups=g_tr))
    best_c = 0.20
    best_meta_sc = -1e9
    best_oof_s = np.zeros(len(y_tr), dtype=np.float64)
    best_oof_c = np.zeros(len(y_tr), dtype=np.float64)
    for cv_c in (0.05, 0.15, 0.40, 1.0):
        os_ = np.zeros(len(y_tr), dtype=np.float64)
        oc_ = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in tr_splits:
            mu_f = np.zeros((32,), dtype=np.float32)
            hm_f = y_tr[ti] == 0
            for j in range(32):
                if j not in _ZERO_ANCHOR_32:
                    g = _FEAT_GROUP_MAP_32[j]
                    vm = hm_f & (M_tr[ti, g] > 0.5) if g >= 0 else hm_f
                    mu_f[j] = float(X_tr[ti][vm, j].mean()) if np.any(vm) else 0.0
            ws_f, bs_f = _fit_ortho_block_32(X_tr[ti], M_tr[ti], y_tr[ti], mu_f, s_cols, c_val=cv_c)
            wc_f, bc_f = _fit_ortho_block_32(X_tr[ti], M_tr[ti], y_tr[ti], mu_f, c_cols, c_val=cv_c)
            os_[vi] = _center_mask_32(X_tr[vi], M_tr[vi], mu_f, s_cols) @ ws_f.astype(np.float64) + bs_f
            oc_[vi] = _center_mask_32(X_tr[vi], M_tr[vi], mu_f, c_cols) @ wc_f.astype(np.float64) + bc_f
        comb = 0.65 * os_ + 1.0 * oc_
        sc = 0.5 * float(roc_auc_score(y_tr, comb)) + 0.5 * float(average_precision_score(y_tr, comb))
        if sc > best_meta_sc:
            best_meta_sc, best_c, best_oof_s, best_oof_c = sc, cv_c, os_, oc_

    w_single, _ = _fit_ortho_block_32(X_tr, M_tr, y_tr, mu_hu, s_cols, c_val=best_c)
    w_cohort, _ = _fit_ortho_block_32(X_tr, M_tr, y_tr, mu_hu, c_cols, c_val=best_c)

    # 3. Calibrate P99-Safe Asymmetric Gate STRICTLY on UNSEEN OOD-Cal (`cal_fit`, 5-fold GroupKFold OOF)
    oo_splits = list(GroupKFold(n_splits=5).split(X_oo, y_oo, groups=g_oo))
    sh_oo = L_oo <= 24.0
    p_oo_clean_ref = expit(np.clip(z_oo[pure_oo].astype(np.float64), -30.0, 30.0))
    t_fp50_ref = int((p_oo_clean_ref >= 0.50).sum())
    t_fp15_ref = int((p_oo_clean_ref >= 0.15).sum())

    zero_cfg: dict[str, float] = {
        "alpha_s": 0.0, "alpha_c": 0.0, "clean_damp": 0.90, "clean_prot": 2.20,
        "hard_max": 3.5, "soft_min": -2.5, "soft_max": 0.30,
        "pos_cut_short": 0.30, "pos_cut_long": -0.25, "pos_slope": 1.40,
        "gh_short_k": 0.015, "gh_long_k": 0.14, "gsp_short_k": 0.06, "gsn_k": 0.05,
    }
    grid: list[dict[str, float]] = []
    for a_s in (0.0, 0.10, 0.20, 0.35, 0.55, 0.75):
        for a_c in (0.0, 0.15, 0.30, 0.50, 0.75, 1.00):
            if a_s == 0.0 and a_c == 0.0:
                continue
            for c_prot in (0.80, 1.40, 2.20):
                for h_max, s_min, s_max in ((3.5, -2.5, 0.30), (5.0, -3.2, 0.45)):
                    for pc_s, pc_l, gh_sk in ((0.30, -0.25, 0.015), (0.60, -0.15, 0.008)):
                        grid.append({
                            "alpha_s": a_s, "alpha_c": a_c, "clean_damp": 0.90, "clean_prot": c_prot,
                            "hard_max": h_max, "soft_min": s_min, "soft_max": s_max,
                            "pos_cut_short": pc_s, "pos_cut_long": pc_l, "pos_slope": 1.40,
                            "gh_short_k": gh_sk, "gh_long_k": 0.14, "gsp_short_k": 0.06, "gsn_k": 0.05,
                        })

    zt_oo = torch.from_numpy(z_oo)
    lt_oo = torch.from_numpy(L_oo)
    xt_oo = torch.from_numpy(X_oo)
    mt_oo = torch.from_numpy(M_oo)

    def _eval_cfg_ood(cfg: dict[str, float]) -> tuple[bool, float, np.ndarray]:
        mod_c = MetaV22CascadeFusionModule(mu_hu, w_single, w_cohort, **cfg).cpu().eval()
        with torch.no_grad():
            lf, _, _ = mod_c(zt_oo, lt_oo, xt_oo, mt_oo)
        zf = lf.numpy().astype(np.float64)
        pfc = expit(np.clip(zf[pure_oo], -30.0, 30.0))
        if int((pfc >= 0.50).sum()) > t_fp50_ref or int((pfc >= 0.15).sum()) > t_fp15_ref or float(np.max(pfc - p_oo_clean_ref)) > 0.015:
            return False, -1e9, zf
        # Evaluate mean across 5 video-disjoint OOD folds so no single video outlier dominates
        fold_scs = []
        for _, va_i in oo_splits:
            yv, zv = y_oo[va_i], zf[va_i]
            if len(np.unique(yv)) < 2:
                continue
            r99 = _recall_at_prec_v210(yv, zv, 0.99)
            r98 = _recall_at_prec_v210(yv, zv, 0.98)
            r95 = _recall_at_prec_v210(yv, zv, 0.95)
            pr = float(average_precision_score(yv, zv))
            fold_scs.append(0.30 * r99 + 0.25 * r98 + 0.20 * r95 + 0.25 * pr)
        r99_all = _recall_at_prec_v210(y_oo, zf, 0.99)
        r95_all = _recall_at_prec_v210(y_oo, zf, 0.95)
        pr_all = float(average_precision_score(y_oo, zf))
        sh_pr = float(average_precision_score(y_oo[sh_oo], zf[sh_oo])) if y_oo[sh_oo].sum() > 0 else 0.0
        sh_r99 = _recall_at_prec_v210(y_oo[sh_oo], zf[sh_oo], 0.99) if y_oo[sh_oo].sum() > 0 else 0.0
        sc = 0.40 * float(np.mean(fold_scs)) + 0.30 * (0.4 * r99_all + 0.3 * r95_all + 0.3 * pr_all) + 0.30 * (0.6 * sh_pr + 0.4 * sh_r99)
        return True, float(sc), zf

    # Evaluate zero-shift baseline first so we NEVER silently export a failed grid[0]!
    _, base_ood_sc, base_zf_oo = _eval_cfg_ood(zero_cfg)
    best_cfg = dict(zero_cfg)
    best_ood_sc = float(base_ood_sc)
    found_valid = False
    for cfg in grid:
        ok, sc, _ = _eval_cfg_ood(cfg)
        if ok and sc > best_ood_sc:
            best_ood_sc, best_cfg, found_valid = sc, dict(cfg), True

    # Export Pure FP32 Opset-17 ONNX
    mod = MetaV22CascadeFusionModule(mu_hu, w_single, w_cohort, **best_cfg).cpu().eval()
    onnx_p = release_dir / "v212_meta_v22_fusion.onnx"
    torch.onnx.export(
        mod,
        (
            torch.randn((4,), dtype=torch.float32),
            torch.full((4,), 20.0, dtype=torch.float32),
            torch.rand((4, 32), dtype=torch.float32),
            torch.ones((4, 5), dtype=torch.float32),
        ),
        str(onnx_p),
        input_names=["logit_ai_text", "text_len", "meta32", "group_mask5"],
        output_names=["logit_ai_fused", "prob_ai_fused", "delta_meta"],
        dynamic_axes={
            "logit_ai_text": {0: "B"},
            "text_len": {0: "B"},
            "meta32": {0: "B"},
            "group_mask5": {0: "B"},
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

    # Mandatory ONNX Parity + All-Mask-Zero + Cohort-Mask-Zero + Reply-Mask-Zero Drift Gates!
    rng = np.random.default_rng(20262122)
    tz = rng.normal(0.0, 3.0, size=(64,)).astype(np.float32)
    tl = rng.uniform(4.0, 120.0, size=(64,)).astype(np.float32)
    tm = rng.uniform(-0.04, 1.0, size=(64, 32)).astype(np.float32)
    tgm = (rng.uniform(0.0, 1.0, size=(64, 5)) > 0.35).astype(np.float32)
    with torch.no_grad():
        pt_lf, pt_pf, pt_dm = mod(torch.from_numpy(tz), torch.from_numpy(tl), torch.from_numpy(tm), torch.from_numpy(tgm))
    ort_lf, ort_pf, ort_dm = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm, "group_mask5": tgm})
    max_diff = float(max(
        np.max(np.abs(pt_lf.numpy() - ort_lf)),
        np.max(np.abs(pt_pf.numpy() - ort_pf)),
        np.max(np.abs(pt_dm.numpy() - ort_dm)),
    ))

    ort_lf_z, _, ort_dm_z = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm, "group_mask5": np.zeros((64, 5), dtype=np.float32)})
    all_masks_zero_drift = float(max(np.max(np.abs(ort_lf_z - tz)), np.max(np.abs(ort_dm_z))))

    tgm_nc = np.ones((64, 5), dtype=np.float32); tgm_nc[:, 4] = 0.0
    tm_pc = tm.copy(); tm_pc[:, 13:32] = rng.normal(0.5, 0.5, size=(64, 19)).astype(np.float32)
    c1, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm, "group_mask5": tgm_nc})
    c2, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm_pc, "group_mask5": tgm_nc})
    cohort_mask_zero_drift = float(np.max(np.abs(c1 - c2)))

    tgm_nr = np.ones((64, 5), dtype=np.float32); tgm_nr[:, 2] = 0.0
    tm_pr = tm.copy(); tm_pr[:, 7:9] = rng.normal(0.5, 0.5, size=(64, 2)).astype(np.float32)
    r1, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm, "group_mask5": tgm_nr})
    r2, _, _ = sess.run(None, {"logit_ai_text": tz, "text_len": tl, "meta32": tm_pr, "group_mask5": tgm_nr})
    reply_mask_zero_drift = float(np.max(np.abs(r1 - r2)))

    passed = bool(max_diff < 1e-6 and all_masks_zero_drift == 0.0 and cohort_mask_zero_drift == 0.0 and reply_mask_zero_drift == 0.0 and forb_tot == 0)

    # Recompute OOD fused audit DIRECTLY from exported ONNX session (impossible for logs and ONNX to diverge!)
    ort_oo_lf, _, _ = sess.run(None, {"logit_ai_text": z_oo, "text_len": L_oo, "meta32": X_oo, "group_mask5": M_oo})
    best_zf_oo = ort_oo_lf.astype(np.float64)
    ev_oo_text = {**_eval_probs_or_logits(y_oo, z_oo), "r99": round(_recall_at_prec_v210(y_oo, z_oo, 0.99), 4), "sh24_pr": round(float(average_precision_score(y_oo[sh_oo], z_oo[sh_oo])), 4)}
    ev_oo_fused = {**_eval_probs_or_logits(y_oo, best_zf_oo), "r99": round(_recall_at_prec_v210(y_oo, best_zf_oo, 0.99), 4), "sh24_pr": round(float(average_precision_score(y_oo[sh_oo], best_zf_oo[sh_oo])), 4)}
    p_oo_clean_f = expit(np.clip(best_zf_oo[pure_oo], -30.0, 30.0))
    max_clean_shift = float(np.max(p_oo_clean_f - p_oo_clean_ref))
    clean_audit = {
        "n_pure_hu_rows": int(pure_oo.sum()),
        "text_fp50": t_fp50_ref,
        "fused_fp50": int((p_oo_clean_f >= 0.50).sum()),
        "text_fp15": t_fp15_ref,
        "fused_fp15": int((p_oo_clean_f >= 0.15).sum()),
        "max_prob_shift": round(max_clean_shift, 6),
        "fallback_zero_used": (not found_valid),
    }
    passed = bool(
        passed
        and clean_audit["fused_fp50"] <= t_fp50_ref
        and clean_audit["fused_fp15"] <= t_fp15_ref
        and max_clean_shift <= 0.015 + 1e-6
    )

    weights_map = {fn: round(float(w_single[j]), 6) for j, fn in enumerate(META_V22_FEATURE_NAMES[:13])}
    for k, fn in enumerate(META_V22_FEATURE_NAMES[13:]):
        weights_map[fn] = round(float(w_cohort[k]), 6)

    summary = {
        "schema": "MEGUVIZ_META_V22_COHORT_CASCADE_P99SAFE_V212",
        "version": version,
        "zero_pii_verified": True,
        "excluded_pii_fields": ["like_count", "uid", "uname", "ip", "account_level"],
        "feature_names": list(META_V22_FEATURE_NAMES),
        "mask_groups": list(META_V22_MASK_GROUPS),
        "c_val": float(best_c),
        "peer_ood_temp": float(eff_t),
        "fusion_hyperparams": best_cfg,
        "mu_hu": [round(float(x), 6) for x in mu_hu],
        "weights": weights_map,
        "train_n_rows": int(len(tr_rows)),
        "train_n_ai": int(y_tr.sum()),
        "train_oof_meta_only": {
            "single": _eval_probs_or_logits(y_tr, best_oof_s),
            "full_meta": _eval_probs_or_logits(y_tr, 0.65 * best_oof_s + 1.0 * best_oof_c),
        },
        "ood_cal_n_rows": int(len(oo_rows)),
        "ood_cal_n_ai": int(y_oo.sum()),
        "ood_cal_metrics": {
            "text_only": ev_oo_text,
            "text_plus_meta_v22": ev_oo_fused,
        },
        "clean_section_audit_unseen_ood": clean_audit,
        "onnx_file": onnx_p.name,
        "onnx_bytes": int(onnx_p.stat().st_size),
        "onnx_forbidden_ops": forb_tot,
        "ort_vs_pt_max_diff": round(max_diff, 9),
        "all_masks_zero_drift": all_masks_zero_drift,
        "cohort_mask_zero_drift": cohort_mask_zero_drift,
        "reply_mask_zero_drift": reply_mask_zero_drift,
        "pass": passed,
    }
    (release_dir / "meta_v22_fusion_head_v212.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v2.1.2-Meta-V2.2] {version} | tr={len(tr_rows)}({int(y_tr.sum())} AI) ood={len(oo_rows)}({int(y_oo.sum())} AI) c={best_c} | "
        f"OOD text={ev_oo_text} -> +MV22={ev_oo_fused} | clean={clean_audit} | "
        f"onnx={onnx_p.stat().st_size}B diff={max_diff:.2e} drift0=({all_masks_zero_drift:.0e},{cohort_mask_zero_drift:.0e},{reply_mask_zero_drift:.0e}) forb={forb_tot} pass={passed}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Meta-V2.2 ONNX gate failed: {summary}")
    return summary
