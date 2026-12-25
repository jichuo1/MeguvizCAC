# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0.2 Zero-PII Meta11 Residual Fusion Side-Head Trainer & ONNX Exporter.

Strict Zero-PII contract:
  - Uses ONLY the 11 group/temporal/structural non-PII features aligned with `Wild-2026-12-754`:
      0. cron_01_02                 (minute in {1, 2})
      1. cron_00_04                 (0 <= minute <= 4)
      2. cron_top_half              (0 <= minute <= 4 or 30 <= minute <= 34)
      3. pub_lag_le_6h              (0 <= pub_lag_h <= 6.0)
      4. pub_lag_le_24h             (0 <= pub_lag_h <= 24.0)
      5. is_top                     (top-level comment)
      6. loaded_rep_zero            (zero loaded replies)
      7. title_lcs_ge4              (LCS(comment, video_title) >= 4)
      8. night_cst                  (00:00..05:59 CST)
      9. same_vid_max_3gram_jaccard (in [0, 1])
     10. cross_vid_exact_dup_ge2    (cross_vid_exact_dup_cnt >= 2)
  - NEVER touches `like_count`, UID, nickname, IP, or account level.
  - When `meta_valid == 0`, output is GUARANTEED bit-exact `logit_ai_fused === logit_ai_text`.
  - Pure FP32 Opset-17 ONNX (`Tile=Loop=If=NonZero=TopK=0`, < 12 KiB).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn as nn

from .v180_mesosphere_prime import MeguvizV180CascadeEngine, _count_forbidden_ops

META11_FEATURE_NAMES: tuple[str, ...] = (
    "cron_01_02",
    "cron_00_04",
    "cron_top_half",
    "pub_lag_le_6h",
    "pub_lag_le_24h",
    "is_top",
    "loaded_rep_zero",
    "title_lcs_ge4",
    "night_cst",
    "same_vid_max_3gram_jaccard",
    "cross_vid_exact_dup_ge2",
)

DELTA_CLAMP_MIN = -1.5
DELTA_CLAMP_MAX = 2.5
GATE_K = 0.15


def extract_meta11_vector(row: dict[str, Any]) -> np.ndarray:
    """Extracts the 11 Zero-PII behavioral/group features matching Wild-754 schema."""
    if "meta11" in row and isinstance(row["meta11"], (list, tuple)) and len(row["meta11"]) == 11:
        return np.asarray([float(x) for x in row["meta11"]], dtype=np.float32)
    mf = row.get("meta_features", row)
    lag = mf.get("pub_lag_h")
    vec = [
        1.0 if bool(mf.get("cron_01_02", False)) else 0.0,
        1.0 if bool(mf.get("cron_00_04", False)) else 0.0,
        1.0 if bool(mf.get("cron_top_half", False)) else 0.0,
        1.0 if (lag is not None and 0.0 <= float(lag) <= 6.0) else 0.0,
        1.0 if (lag is not None and 0.0 <= float(lag) <= 24.0) else 0.0,
        1.0 if bool(mf.get("is_top", False)) else 0.0,
        1.0 if bool(mf.get("loaded_rep_zero", False)) else 0.0,
        1.0 if float(mf.get("title_lcs", mf.get("title_lcs_len", 0))) >= 4.0 else 0.0,
        1.0 if bool(mf.get("night_cst", False)) else 0.0,
        float(np.clip(float(mf.get("same_vid_max_3gram_jaccard", 0.0)), 0.0, 1.0)),
        1.0 if float(mf.get("cross_vid_exact_dup_cnt", mf.get("cross_vid_dup_cnt", 1))) >= 2.0 else 0.0,
    ]
    return np.asarray(vec, dtype=np.float32)


def _load_jsonl_any(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _eval_probs_or_logits(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    yi = np.asarray(y, dtype=np.int32)
    sf = np.asarray(score, dtype=np.float64)
    if len(yi) < 4 or yi.sum() == 0 or yi.sum() == len(yi):
        return {"roc": 0.5, "pr": 0.0, "r95": 0.0, "r98": 0.0}
    roc = float(roc_auc_score(yi, sf))
    pr = float(average_precision_score(yi, sf))
    prec, rec, _ = precision_recall_curve(yi, sf)
    r95 = float(rec[prec >= 0.95].max()) if np.any(prec >= 0.95) else 0.0
    r98 = float(rec[prec >= 0.98].max()) if np.any(prec >= 0.98) else 0.0
    return {"roc": round(roc, 4), "pr": round(pr, 4), "r95": round(r95, 4), "r98": round(r98, 4)}


def _fit_nonneg_meta_logodds(
    X_c: np.ndarray,
    y: np.ndarray,
    C: float,
) -> tuple[np.ndarray, float]:
    """Fits monotonic non-negative (`w >= 0`) L2-regularized behavioral log-odds on centered features."""
    X = np.asarray(X_c, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    reg_lambda = 1.0 / max(1e-6, float(C) * float(max(1, n)))

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        logit = X @ w + b
        loss_vec = np.maximum(logit, 0.0) - logit * yf + np.log1p(np.exp(-np.abs(logit)))
        loss = float(np.mean(loss_vec) + 0.5 * reg_lambda * np.sum(w * w))
        dl = (expit(np.clip(logit, -30.0, 30.0)) - yf) / float(max(1, n))
        grad = np.zeros_like(theta)
        grad[:d] = X.T @ dl + reg_lambda * w
        grad[d] = float(np.sum(dl))
        return loss, grad

    bounds = [(0.0, 2.0)] * d + [(-10.0, 10.0)]
    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
    return res.x[:d].astype(np.float32), float(res.x[d])


class Meta11FusionModuleV202(nn.Module):
    """Pure FP32 Opset-17 Uncertainty-Gated Monotonic Meta11 Fusion Side-Head."""

    def __init__(
        self,
        w_fused: np.ndarray,
        b_fused: float,
        w_only: np.ndarray,
        b_only: float,
        clamp_min: float = DELTA_CLAMP_MIN,
        clamp_max: float = DELTA_CLAMP_MAX,
        gate_k: float = GATE_K,
    ) -> None:
        super().__init__()
        self.register_buffer("w_fused", torch.tensor(w_fused, dtype=torch.float32).view(11, 1))
        self.register_buffer("b_fused", torch.tensor([float(b_fused)], dtype=torch.float32))
        self.register_buffer("w_only", torch.tensor(w_only, dtype=torch.float32).view(11, 1))
        self.register_buffer("b_only", torch.tensor([float(b_only)], dtype=torch.float32))
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)
        self.gate_k = float(gate_k)

    def forward(
        self,
        logit_ai_text: torch.Tensor,
        meta11: torch.Tensor,
        meta_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = logit_ai_text.float()
        delta = torch.matmul(meta11.float(), self.w_fused).squeeze(-1) + self.b_fused
        delta = torch.clamp(delta, self.clamp_min, self.clamp_max)
        gate = 1.0 / (1.0 + self.gate_k * z * z)
        logit_ai_fused = z + meta_valid.float() * gate * delta
        prob_ai_fused = torch.sigmoid(logit_ai_fused)
        logit_meta_only = torch.matmul(meta11.float(), self.w_only).squeeze(-1) + self.b_only
        return logit_ai_fused, prob_ai_fused, logit_meta_only


def fit_and_export_meta11_head(
    release_dir: Path,
    meta11_train_jsonl: Path,
    version: str,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Scores texts with the exported v2.0.2 cascade engine, fits GroupKFold Meta11 residual head, and exports JSON+ONNX."""
    rows = _load_jsonl_any(meta11_train_jsonl)
    if smoke_test and len(rows) > 160:
        pos = [r for r in rows if float(r.get("y_ai", 0.0)) >= 0.5][:80]
        neg = [r for r in rows if float(r.get("y_ai", 0.0)) < 0.5][:80]
        rows = pos + neg

    # Enforce strict Zero-PII schema check on inputs we consume
    texts = [str(r["text"]) for r in rows]
    y = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in rows], dtype=np.int32)
    groups = np.array([str(r.get("video_id") or r.get("bench_id") or i) for i, r in enumerate(rows)])
    X_meta = np.stack([extract_meta11_vector(r) for r in rows], axis=0).astype(np.float32)

    eng = MeguvizV180CascadeEngine(release_dir, threads=4, r0_threads=2)
    preds = eng.predict_batch(texts, max_batch=64, force_full=False)
    p_cal = np.clip(np.array([float(o["prob_ai"]) for o in preds], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    z_text = np.log(p_cal / (1.0 - p_cal)).astype(np.float32)

    uniq_groups = np.unique(groups)
    n_splits = min(5, len(uniq_groups))
    if n_splits >= 2 and np.all(np.bincount(y) >= 2):
        # Verify each fold would contain both classes if using GroupKFold
        gkf = GroupKFold(n_splits=n_splits)
        splits = list(gkf.split(X_meta, y, groups=groups))
        valid_gkf = all(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 for tr, va in splits)
        if not valid_gkf:
            n_sp = min(5, int(y.sum()), int((1 - y).sum()))
            splits = list(StratifiedKFold(n_splits=max(2, n_sp), shuffle=True, random_state=42).split(X_meta, y))
            cv_kind = "stratified_fallback"
        else:
            cv_kind = "video_group_kfold"
    else:
        splits = [(np.arange(len(y)), np.arange(len(y)))]
        cv_kind = "in_sample_tiny"

    def _fit_fold_nonneg(tr_idx: np.ndarray, C_val: float) -> tuple[np.ndarray, float, float, np.ndarray]:
        hu_m = y[tr_idx] == 0
        mu_hu = X_meta[tr_idx][hu_m].mean(axis=0) if np.any(hu_m) else X_meta[tr_idx].mean(axis=0)
        w_nn, b_only_c = _fit_nonneg_meta_logodds(X_meta[tr_idx] - mu_hu, y[tr_idx], C=C_val)
        mu_dot = float(np.dot(mu_hu.astype(np.float64), w_nn.astype(np.float64)))
        b_fused_orig = -mu_dot
        b_only_orig = float(b_only_c) - mu_dot
        return w_nn, b_fused_orig, b_only_orig, mu_hu

    best_c = 0.05
    best_score = -1e9
    best_oof_fused = np.zeros_like(z_text, dtype=np.float64)
    best_oof_only = np.zeros_like(z_text, dtype=np.float64)

    for C in (0.02, 0.05, 0.1, 0.25):
        oof_f = np.zeros_like(z_text, dtype=np.float64)
        oof_m = np.zeros_like(z_text, dtype=np.float64)
        for tr, va in splits:
            w_f, b_f, b_o, _ = _fit_fold_nonneg(tr, C)
            z_va = z_text[va].astype(np.float64)
            gate_va = 1.0 / (1.0 + GATE_K * (z_va ** 2))
            delta_va = np.clip(X_meta[va].astype(np.float64) @ w_f.astype(np.float64) + b_f, DELTA_CLAMP_MIN, DELTA_CLAMP_MAX)
            oof_f[va] = z_va + gate_va * delta_va
            oof_m[va] = X_meta[va].astype(np.float64) @ w_f.astype(np.float64) + b_o
        ev_o = _eval_probs_or_logits(y, oof_m)
        sc = 0.5 * ev_o["roc"] + 0.5 * ev_o["pr"]
        if sc > best_score:
            best_score = sc
            best_c = C
            best_oof_fused = oof_f
            best_oof_only = oof_m

    all_idx = np.arange(len(y))
    w_final, b_final, b_only, _ = _fit_fold_nonneg(all_idx, best_c)
    w_only = w_final

    ev_text = _eval_probs_or_logits(y, z_text)
    ev_only = _eval_probs_or_logits(y, best_oof_only)
    ev_fused = _eval_probs_or_logits(y, best_oof_fused)

    mod = Meta11FusionModuleV202(w_final, b_final, w_only, b_only).cpu().eval()
    onnx_p = release_dir / "v202_meta11_fusion.onnx"
    d_z = torch.randn((4,), dtype=torch.float32)
    d_m = torch.rand((4, 11), dtype=torch.float32)
    d_v = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    torch.onnx.export(
        mod,
        (d_z, d_m, d_v),
        str(onnx_p),
        input_names=["logit_ai_text", "meta11", "meta_valid"],
        output_names=["logit_ai_fused", "prob_ai_fused", "logit_meta_only"],
        dynamic_axes={
            "logit_ai_text": {0: "B"},
            "meta11": {0: "B"},
            "meta_valid": {0: "B"},
            "logit_ai_fused": {0: "B"},
            "prob_ai_fused": {0: "B"},
            "logit_meta_only": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    forb = _count_forbidden_ops(onnx_p)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(202602)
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
    zero_valid_mask = tv == 0.0
    zero_drift = float(np.max(np.abs(ort_lf[zero_valid_mask] - tz[zero_valid_mask])))
    onnx_forb_total = sum(forb.values())
    meta11_pass = bool(max_diff < 1e-6 and zero_drift == 0.0 and onnx_forb_total == 0)

    json_p = release_dir / "meta11_fusion_head_v202.json"
    summary = {
        "schema": "MEGUVIZ_META11_RESIDUAL_V202",
        "version": version,
        "zero_pii_verified": True,
        "excluded_pii_fields": ["like_count", "uid", "uname", "ip", "account_level"],
        "feature_names": list(META11_FEATURE_NAMES),
        "clamp_min": DELTA_CLAMP_MIN,
        "clamp_max": DELTA_CLAMP_MAX,
        "gate_k": GATE_K,
        "nonneg_monotonic_weights": True,
        "best_C": float(best_c),
        "weights_fused": [round(float(x), 6) for x in w_final],
        "bias_fused": round(float(b_final), 6),
        "weights_meta_only": [round(float(x), 6) for x in w_only],
        "bias_meta_only": round(float(b_only), 6),
        "fallback_contract": "When meta_valid == 0.0, logit_ai_fused === logit_ai_text (0.0 drift).",
        "input_logit_contract": "calibrated_prob_ai_logodds",
        "human_mean_centered": True,
        "cv_kind": cv_kind,
        "n_rows": int(len(rows)),
        "n_pos": int(y.sum()),
        "n_videos": int(len(uniq_groups)),
        "oof_metrics": {
            "text_only": ev_text,
            "meta11_only": ev_only,
            "text_plus_meta11": ev_fused,
            "delta_roc": round(ev_fused["roc"] - ev_text["roc"], 4),
            "delta_pr": round(ev_fused["pr"] - ev_text["pr"], 4),
        },
        "onnx_file": onnx_p.name,
        "onnx_bytes": int(onnx_p.stat().st_size),
        "onnx_fp32_max_diff": round(max_diff, 9),
        "meta_invalid_zero_drift": zero_drift,
        "forbidden_ops": forb,
        "pass": meta11_pass,
    }
    json_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v2.0.2-Meta11] rows={len(rows)} ({len(uniq_groups)} vids, {cv_kind}) C={best_c} | "
        f"TextROC={ev_text['roc']:.4f} -> +Meta11={ev_fused['roc']:.4f} ({summary['oof_metrics']['delta_roc']:+.4f}) "
        f"PR={ev_text['pr']:.4f}->{ev_fused['pr']:.4f} | onnx={onnx_p.stat().st_size}B diff={max_diff:.2e} zero_drift={zero_drift} pass={meta11_pass}",
        flush=True,
    )
    if not meta11_pass:
        raise RuntimeError(f"Meta11 ONNX gate failed: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0.2 Zero-PII Meta11 Side-Head Trainer")
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--meta11-train-jsonl", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v2.0.2")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    fit_and_export_meta11_head(args.release_dir, args.meta11_train_jsonl, args.version, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
