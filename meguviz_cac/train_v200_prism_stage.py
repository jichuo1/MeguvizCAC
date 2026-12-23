# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0-ApexPrism Stages 1-4: Unified Ultra & Multi-Stage Bridge Prism Distillation Engine.

One clean, battle-tested, B300-saturated engine covering EVERY tier of the geometric smoothing ladder:
  - Stage 1 (Ultra-XL):  `qwen35_35b_a3b` (35.9B/3B-act MoE) + `qwen3_embedding_8b` (7.57B Full-FT)
  - Stage 2 (Bridge-L):  `qwen35_2b` (1.80B pure text Full-FT)
  - Stage 3 (Bridge-M):  `bge_m3` (568M 24L true bidirectional multilingual Full-FT)
  - Stage 4 (Bridge-S):  `electra_base` (102M homologous Chinese RTD Full-FT) + `mmbert_small` (140M 1833-lang Full-FT)

Effectiveness-First Architecture ("Prism 5-Head Synergy"):
  1. AI Consensus Head (`head_ai`) with Confidence-Adaptive Temperature Soft-KD (`T_i in [1.5, 2.5]`
     driven by 16-teacher disagreement `sigma_16`) + TCBR-bounded hard-label grounding on gold rows.
  2. Dual-Axis Promo Head (`head_pr`) strictly structurally separated from AI.
  3. K-D Teacher-Profile Aux Head (`Linear(3H, K)`) trained with masked Huber + Cosine alignment against
     all K individual Super-Teacher calibrated logits `Z_pool_ai` (preserves cross-family geometry!).
  4. H7 Process-Delta Aux Head (`head_h7`) aligned to SenseNova-Loop-9B Layer-27 pass-1->pass-2 delta.
  5. 64-d L2-Normalized Semantic Manifold Head (`emb64`):
     - Stage 1 uses soft-probability relational + contrastive regularization to carve a crisp 64-d sphere;
     - Stages 2..4 align to upstream `emb64` via Cosine + Pairwise-Distance RKD (Relational KD),
       cascading smoothly all the way to Stage 5's zero-inference-byte Nano student!
  6. Anti-Drift Residual Anchor Skip-Connection: 5-Fold video-grouped OOF blending on `cal_fit`
     (with `cal_cert` monotonicity guard & anchor sovereignty `w_anchor >= min_anchor_w`) across
     `[Stage-0 16T Anchor, Stage-1 Ultra, Immediate Bridge, Current Stage]`.
  7. Optional High-Speed Unlabeled Active Miner (`--mine-unlabeled-pool`): uses Stage 1 Ultra to scan
     massive unlabeled wild comment corpora and append high-value `hard_w=0.0` pure-soft rows!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from .ingest_v200_newdata import _regime_tag
from .train_v140_superteacher import _SmokeTinyTokenizerV140, _get_cached_prefix_ids
from .train_v180_superteacher import (
    _cap_simplex,
    _fit_simplex_weights_bce,
    _make_dynamic_token_batches,
    _pad_mod64_right,
    _tcbr_loss,
)
from .v140_superteacher import (
    SUPERTEACHER_BACKBONES_V140,
    UniversalDualAxisSuperTeacherV140,
    build_optimizer_param_groups_v140,
    encode_universal_v140,
    fit_scalar_temperature_v140,
    jitter_ai_text_v140,
    text_sha16_v140,
)
from .v150_heaven_loop import canonicalize_zero_pii_v150


EMB64_DIM_V200 = 64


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


def _sel_ai(y: np.ndarray, s: np.ndarray) -> float:
    ev = _eval_vec(y, s)
    if ev["n"] < 4 or ev["pos"] == 0:
        return 0.0
    return 0.60 * ev["pr"] + 0.30 * ev["r95"] + 0.10 * ev["r99"]


class PrismStudentModelV200(nn.Module):
    """Wraps `UniversalDualAxisSuperTeacherV140` with K-D Teacher Profile, H7 Delta, and 64-d Manifold Heads."""

    def __init__(
        self,
        backbone_name: str,
        arch_type: str,
        ft_mode: str,
        k_teachers: int = 16,
        lora_r: int = 48,
        lora_alpha: int = 96,
        dropout: float = 0.10,
        load_dtype: torch.dtype | str | None = None,
        trust_remote_code: bool = False,
        smoke_tiny: bool = False,
        vocab_size: int = 2048,
    ) -> None:
        super().__init__()
        self.base = UniversalDualAxisSuperTeacherV140(
            backbone_name,
            arch_type=arch_type,
            ft_mode=ft_mode,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            dropout=dropout,
            load_dtype=load_dtype,
            trust_remote_code=trust_remote_code,
            smoke_tiny=smoke_tiny,
            vocab_size=vocab_size,
        )
        self.h_dim = self.base.h_dim
        self.pool_dim = self.h_dim * 3
        self.arch_type = arch_type
        self.ft_mode = ft_mode
        self.k_teachers = max(1, int(k_teachers))

        # Auxiliary Prism heads (kept in FP32, <0.2% params, dropped cleanly at standalone deploy if undesired)
        self.head_z_profile = nn.Sequential(
            nn.LayerNorm(self.pool_dim),
            nn.Linear(self.pool_dim, self.k_teachers),
        )
        self.head_h7 = nn.Sequential(
            nn.LayerNorm(self.pool_dim),
            nn.Linear(self.pool_dim, 1),
        )
        emb_mid = min(512, max(128, self.h_dim // 2))
        self.head_emb64 = nn.Sequential(
            nn.LayerNorm(self.pool_dim),
            nn.Linear(self.pool_dim, emb_mid),
            nn.GELU(),
            nn.Linear(emb_mid, EMB64_DIM_V200),
        )

    def enable_gradient_checkpointing(self) -> None:
        self.base.enable_gradient_checkpointing()

    def merge_lora_inplace(self) -> int:
        return self.base.merge_lora_inplace()

    def trainable_state_dict(self, to_cpu: bool = True) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, p in self.named_parameters():
            if p.requires_grad:
                ck = k.replace("._orig_mod.", ".")
                t = p.detach()
                out[ck] = t.cpu().clone() if to_cpu else t.clone()
        return out

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        pm = {k.replace("._orig_mod.", "."): p for k, p in self.named_parameters()}
        with torch.no_grad():
            for k, v in sd.items():
                ck = k.replace("._orig_mod.", ".")
                if ck in pm and tuple(pm[ck].shape) == tuple(v.shape):
                    pm[ck].copy_(v.to(device=pm[ck].device, dtype=pm[ck].dtype))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pool_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.base(input_ids=input_ids, attention_mask=attention_mask, pool_mask=pool_mask, return_pooled=True)
        pooled = out["pooled"].float()
        z_prof = self.head_z_profile(pooled)
        h7_pred = self.head_h7(pooled).squeeze(-1)
        emb64 = F.normalize(self.head_emb64(pooled), p=2, dim=-1, eps=1e-6)
        return {
            "logit_ai": out["logit_ai"].float(),
            "logit_promo": out["logit_promo"].float(),
            "z_profile": z_prof,
            "h7_pred": h7_pred,
            "emb64": emb64,
        }


def _build_prism_optimizer_groups(
    model: PrismStudentModelV200,
    backbone_lr: float,
    head_lr: float,
    llrd: float,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    groups = build_optimizer_param_groups_v140(
        model.base, backbone_lr=backbone_lr, head_lr=head_lr, llrd=llrd, weight_decay=weight_decay,
    )
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight")
    aux_dec, aux_nd = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or name.startswith("base."):
            continue
        if any(nd in name for nd in no_decay):
            aux_nd.append(p)
        else:
            aux_dec.append(p)
    if aux_dec:
        groups.append({"params": aux_dec, "lr": head_lr, "base_lr": head_lr, "weight_decay": weight_decay})
    if aux_nd:
        groups.append({"params": aux_nd, "lr": head_lr, "base_lr": head_lr, "weight_decay": 0.0})
    return groups


def _pairwise_rkd_distance_loss(e_stu: torch.Tensor, e_tea: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Relational Knowledge Distillation (pairwise distance structure alignment) on L2-normalized 64-d embeddings."""
    m = valid_mask > 0.5
    if int(m.sum().item()) < 4:
        return e_stu.sum() * 0.0
    es = e_stu[m].float()
    et = e_tea[m].float()
    # Cosine distance matrix: 1 - dot(u_i, u_j), strictly bounded in [0, 2] -> numerically rock-solid!
    ds = (1.0 - (es @ es.T)).clamp_min(0.0)
    dt = (1.0 - (et @ et.T)).clamp_min(0.0)
    # Mask diagonal
    eye = torch.eye(ds.size(0), device=ds.device, dtype=torch.bool)
    ds_off = ds.masked_select(~eye)
    dt_off = dt.masked_select(~eye)
    return F.smooth_l1_loss(ds_off, dt_off)


def _stage1_manifold_geometry_loss(emb64: torch.Tensor, t_ai: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """When Stage 1 has no upstream emb64, shapes a crisp semantic geometry proportional to soft AI probability."""
    m = valid_mask > 0.5
    if int(m.sum().item()) < 4:
        return emb64.sum() * 0.0
    e = emb64[m].float()
    p = torch.sigmoid(t_ai[m].float().clamp(-8.0, 8.0))
    # Target cosine similarity: high (~1) for same-class confident pairs, low (~0) for opposite-class pairs
    sim = e @ e.T
    p_diff = (p.unsqueeze(1) - p.unsqueeze(0)).abs()
    tgt_sim = (1.0 - 1.5 * p_diff).clamp(-0.5, 1.0)
    eye = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
    return F.smooth_l1_loss(sim.masked_select(~eye), tgt_sim.masked_select(~eye))


def _auto_token_budgets(backbone_key: str, ft_mode: str, device: torch.device, smoke_test: bool) -> tuple[int, int, int, int, int]:
    """Return `(tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs)` tuned for B300 288GB / G4 96GB / 16GB."""
    if smoke_test:
        return 1024, 8, 2048, 32, 8
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    is_b300 = vram_gb >= 180.0
    is_g4 = 85.0 <= vram_gb < 180.0
    if backbone_key in ("qwen35_35b_a3b", "gemma4_26b_a4b", "qwen36_35b_a3b"):
        if is_b300:
            return 32768, 192, 49152, 384, 128
        return (8192, 64, 24576, 192, 128) if is_g4 else (2048, 16, 8192, 64, 128)
    if backbone_key in ("qwen3_embedding_8b", "qwen35_9b", "gemma4_12b", "hunyuan_7b", "glm4_9b"):
        if is_b300:
            return (24576, 160, 98304, 768, 128) if ft_mode == "full" else (32768, 192, 98304, 768, 128)
        return (8192, 64, 32768, 256, 128) if is_g4 else (2048, 16, 8192, 64, 128)
    if backbone_key in ("qwen3_embedding_4b", "qwen35_2b"):
        if is_b300:
            tr_tok = 32768 if backbone_key == "qwen35_2b" else 49152
            inf_tok = 49152 if backbone_key == "qwen35_2b" else 131072
            return tr_tok, 256, inf_tok, 512, 128
        return (16384, 128, 49152, 384, 128) if is_g4 else (4096, 32, 16384, 128, 128)
    # Bidirectional bridges (`bge_m3` 568M, `electra_base` 102M, `mmbert_small` 140M, `embeddinggemma_2`)
    if is_b300:
        return 65536, 384, 196608, 1536, 128
    return (32768, 192, 65536, 512, 128) if is_g4 else (8192, 64, 24576, 192, 128)


@torch.no_grad()
def _predict_prism_async(
    model: PrismStudentModelV200,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int,
    head_len: int,
    amp_dtype: torch.dtype,
    prefix_ids: list[int] | None,
    max_tokens: int,
    max_bs: int,
    return_emb64: bool = False,
    log_tag: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    n = len(texts)
    if n == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, EMB64_DIM_V200), dtype=np.float16) if return_emb64 else None,
        )
    arch_type = model.arch_type
    pad_id = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)
    indexed = [{"idx": i, "text": texts[i]} for i in range(n)]
    batches = _make_dynamic_token_batches(indexed, max_tokens=max_tokens, max_bs=max_bs, max_len=max_len, rng=None, shuffle_batches=False)

    out_ai = np.zeros((n,), dtype=np.float32)
    out_pr = np.zeros((n,), dtype=np.float32)
    out_emb = np.zeros((n, EMB64_DIM_V200), dtype=np.float16) if return_emb64 else None

    pin_mem = device.type == "cuda"

    def _tok_b(b: list[dict[str, Any]]):
        ids, msk, pmsk = encode_universal_v140(
            tokenizer, [x["text"] for x in b], arch_type=arch_type, max_len=max_len, head_len=head_len,
            prefix_ids=prefix_ids, already_canonical=True,
        )
        ids, msk, pmsk = _pad_mod64_right(ids, msk, pmsk, pad_id=pad_id, max_len=max_len)
        if pin_mem:
            ids, msk, pmsk = ids.pin_memory(), msk.pin_memory(), pmsk.pin_memory()
        return [x["idx"] for x in b], ids, msk, pmsk

    t0 = time.time()
    done = 0
    n_workers = 4 if n >= 512 else 2
    q_depth = 8 if n >= 512 else 4
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_tok_b, b) for b in batches[:q_depth]]
        nxt = q_depth
        for bi in range(len(batches)):
            idxs, ids, msk, pmsk = futs.pop(0).result()
            if nxt < len(batches):
                futs.append(ex.submit(_tok_b, batches[nxt]))
                nxt += 1
            def _inf_prism_safe(i_t: torch.Tensor, m_t: torch.Tensor, pm_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
                try:
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        res = model(i_t, m_t, pm_t)
                    return (
                        res["logit_ai"].float().cpu().numpy(),
                        res["logit_promo"].float().cpu().numpy(),
                        res["emb64"].float().cpu().numpy().astype(np.float16) if return_emb64 else None,
                    )
                except RuntimeError as e:
                    msg = str(e)
                    if int(i_t.shape[0]) > 1 and ("out of memory" in msg.lower() or "canuse32bitindexmath" in msg.lower()):
                        torch.cuda.empty_cache()
                        mid = max(1, int(i_t.shape[0]) // 2)
                        a1, p1, e1 = _inf_prism_safe(i_t[:mid], m_t[:mid], pm_t[:mid])
                        a2, p2, e2 = _inf_prism_safe(i_t[mid:], m_t[mid:], pm_t[mid:])
                        return (
                            np.concatenate([a1, a2], axis=0),
                            np.concatenate([p1, p2], axis=0),
                            np.concatenate([e1, e2], axis=0) if (e1 is not None and e2 is not None) else None,
                        )
                    raise

            ids_g = ids.to(device, non_blocking=True)
            msk_g = msk.to(device, non_blocking=True)
            pmsk_g = pmsk.to(device, non_blocking=True)
            la_c, lp_c, emb_c = _inf_prism_safe(ids_g, msk_g, pmsk_g)
            out_ai[idxs] = la_c
            out_pr[idxs] = lp_c
            if out_emb is not None and emb_c is not None:
                out_emb[idxs] = emb_c
            done += len(idxs)
            if log_tag and (bi % 120 == 0 or bi == len(batches) - 1):
                rps = done / max(1e-3, time.time() - t0)
                eta = (n - done) / max(1e-3, rps) / 60.0
                print(f"  [{log_tag}] {done:,}/{n:,} ({100.0*done/n:.1f}%) | {rps:.0f} rows/s | ETA={eta:.1f}m", flush=True)
    return out_ai, out_pr, out_emb


def _fit_residual_prism_blend(
    cand_names: list[str],
    Z_fit: np.ndarray,
    y_fit: np.ndarray,
    rows_fit: list[dict[str, Any]],
    anchor_indices: list[int],
    min_anchor_w: float = 0.50,
    max_cur_w: float = 0.50,
    min_cur_w: float = 0.0,
    max_smooth_drop: float = 0.0020,
    cur_idx: int = -1,
    metric_mode: str = "ai",
) -> tuple[np.ndarray, float, str]:
    """5-Fold video-grouped OOF residual blend enforcing anchor sovereignty (`sum(w[anchors]) >= min_anchor_w`)
    AND guarded TAKD bridge smoothing (`w[cur_idx] >= min_cur_w` whenever OOF drift <= `max_smooth_drop`)."""
    def _score_fn(yt: np.ndarray, sc: np.ndarray) -> float:
        if metric_mode == "promo":
            ev = _eval_vec(yt, sc)
            return float(ev["pr"])
        return _sel_ai(yt, sc)

    k = Z_fit.shape[1]
    if k == 1 or len(y_fit) < 16 or y_fit.sum() < 4:
        w = np.full((k,), 1.0 / max(1, k), dtype=np.float64)
        return w, _score_fn(y_fit, Z_fit[:, 0]) if k >= 1 else 0.0, "single_fallback"

    Zc = np.clip(np.asarray(Z_fit, dtype=np.float64), -10.0, 10.0)
    ym = np.asarray(y_fit, dtype=np.int32)
    folds = np.array([
        int(hashlib.md5(str(r.get("aid") or r.get("video_id") or r.get("bvid") or idx).encode("utf-8")).hexdigest()[:8], 16) % 5
        for idx, r in enumerate(rows_fit)
    ], dtype=np.int32)

    def _project_constraints(w_in: np.ndarray, floor_cur: float = 0.0) -> np.ndarray:
        w = np.maximum(0.0, np.asarray(w_in, dtype=np.float64))
        s = float(w.sum())
        w = (w / s) if s > 1e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
        eff_min_cur = min(max(0.0, floor_cur), max_cur_w, max(0.0, 1.0 - min_anchor_w))
        if 0 <= cur_idx < k:
            if w[cur_idx] > max_cur_w:
                excess = w[cur_idx] - max_cur_w
                w[cur_idx] = max_cur_w
                other_idx = [j for j in range(k) if j != cur_idx]
                os = float(w[other_idx].sum())
                if os > 1e-12:
                    w[other_idx] += excess * (w[other_idx] / os)
                else:
                    w[other_idx] = excess / max(1, len(other_idx))
            elif eff_min_cur > 0.0 and w[cur_idx] < eff_min_cur:
                w[cur_idx] = eff_min_cur
                other_idx = [j for j in range(k) if j != cur_idx]
                rem_o = max(0.0, 1.0 - eff_min_cur)
                os = float(w[other_idx].sum())
                if other_idx:
                    if os > 1e-12:
                        w[other_idx] = w[other_idx] * (rem_o / os)
                    else:
                        w[other_idx] = rem_o / len(other_idx)
        if anchor_indices and min_anchor_w > 0.0:
            anc_s = float(w[anchor_indices].sum())
            if anc_s < min_anchor_w:
                non_anc = [j for j in range(k) if j not in anchor_indices]
                rem = 1.0 - min_anchor_w
                if anc_s > 1e-12:
                    w[anchor_indices] = w[anchor_indices] * (min_anchor_w / anc_s)
                else:
                    w[anchor_indices] = min_anchor_w / len(anchor_indices)
                na_s = float(w[non_anc].sum())
                if non_anc:
                    if na_s > 1e-12:
                        w[non_anc] = w[non_anc] * (rem / na_s)
                    else:
                        w[non_anc] = rem / len(non_anc)
        return w / max(1e-12, float(w.sum()))

    best_w = _project_constraints(np.eye(k, dtype=np.float64)[anchor_indices[0]] if anchor_indices else np.full((k,), 1.0 / k))
    best_oof = _score_fn(ym, Zc @ best_w)
    best_mode = "anchor_only"

    # 1. Convex 5-Fold OOF L2-Simplex
    for lam in (0.02, 0.08, 0.25, 0.80):
        oof = np.zeros((len(ym),), dtype=np.float64)
        for fd in range(5):
            tr, va = (folds != fd), (folds == fd)
            if not va.any():
                continue
            wf = _project_constraints(_fit_simplex_weights_bce(Zc[tr], ym[tr], l2_reg=lam))
            oof[va] = Zc[va] @ wf
        sc = _score_fn(ym, oof)
        if sc > best_oof:
            best_oof = sc
            best_mode = f"oof_simplex_l2_{lam}"
            best_w = _project_constraints(_fit_simplex_weights_bce(Zc, ym, l2_reg=lam))

    # 2. Explicit smooth grid between Anchor(s) and Current Stage (crucial for smooth TAKD bridges!)
    if 0 <= cur_idx < k and anchor_indices:
        anc_w = np.zeros((k,), dtype=np.float64)
        anc_w[anchor_indices] = 1.0 / len(anchor_indices)
        for beta in (0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
            if beta > max_cur_w + 1e-9 or (1.0 - beta) < min_anchor_w - 1e-9:
                continue
            wc = (1.0 - beta) * anc_w
            wc[cur_idx] += beta
            wc = _project_constraints(wc)
            sc = _score_fn(ym, Zc @ wc)
            if sc > best_oof:
                best_oof = sc
                best_mode = f"grid_beta_{beta:.2f}"
                best_w = wc

    # 3. Guarded TAKD Bridge Smoothing Floor: prevents smaller intermediate bridges from collapsing to beta=0.0
    #    while strictly guaranteeing OOF score stays within `max_smooth_drop` of the unconstrained optimum!
    if 0 <= cur_idx < k and min_cur_w > 0.0 and best_w[cur_idx] + 1e-6 < min_cur_w:
        for try_beta in (min_cur_w, 0.75 * min_cur_w, 0.50 * min_cur_w, 0.35 * min_cur_w):
            if try_beta <= best_w[cur_idx] + 1e-4:
                continue
            w_sm = _project_constraints(best_w, floor_cur=try_beta)
            sc_sm = _score_fn(ym, Zc @ w_sm)
            if sc_sm >= best_oof - float(max_smooth_drop):
                best_w = w_sm
                best_oof = sc_sm
                best_mode = f"{best_mode}+takd_floor_{try_beta:.2f}"
                break

    return best_w, float(best_oof), best_mode


def _build_training_curriculum(
    pool_rows: list[dict[str, Any]],
    rng: random.Random,
    blocked_sha: set[str],
    blocked_vid: set[str],
    epoch_size: int = 0,
    v04_cap: int = 6000,
    other_synth_cap: int = 18000,
    en_synth_reserve: int = 2000,
    smoke_test: bool = False,
) -> list[int]:
    """Return index list into `pool_rows` preserving 100% real Bili AI (2x/4x short), promo, & balanced natural humans."""
    if smoke_test:
        idxs = list(range(min(64, len(pool_rows))))
        rng.shuffle(idxs)
        return idxs

    real_ai, short_real_ai, v04_ai, other_synth, promo_pos, high_dis, humans = [], [], [], [], [], [], []
    for i, r in enumerate(pool_rows):
        txt = str(r.get("text", "") or "").strip()
        if not txt:
            continue
        sh = str(r.get("sha16") or text_sha16_v140(txt))
        vid = str(r.get("video_id") or "").strip()
        if sh in blocked_sha or (vid and vid in blocked_vid):
            continue
        ya = float(r.get("y_ai", 0.0))
        has_a = float(r.get("has_ai", 1.0 if 0.0 <= ya <= 1.0 else 0.0))
        yp = float(r.get("y_pr", 0.0))
        has_p = float(r.get("has_pr", 0.0))
        hw = float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 1.0
        orig = str(r.get("origin_type", "") or "").lower()
        src = str(r.get("eff_ai_source", "") or "").lower()
        dis = float(r.get("teacher_disagree", 0.0))

        is_v04 = "v04_confirmed_ai_plugin" in src
        is_synth = (has_a > 0.5 and ya >= 0.5) and (is_v04 or "synth" in orig or "v08_pack1_a_committee_synth" in src)
        is_ra = (has_a > 0.5 and ya >= 0.70) and (not is_synth) and (hw > 0.5)

        if is_ra:
            real_ai.append(i)
            if len(txt) <= 65:
                short_real_ai.append(i)
        elif is_v04:
            v04_ai.append(i)
        elif is_synth:
            other_synth.append(i)
        else:
            humans.append(i)
            if dis >= 1.25:
                high_dis.append(i)
        if has_p > 0.5 and yp >= 0.65:
            promo_pos.append(i)

    def _cap_with_en(idxs: list[int], cap: int, en_res: int) -> list[int]:
        if cap <= 0 or len(idxs) <= cap:
            return list(idxs)
        en = [i for i in idxs if sum(1 for c in pool_rows[i]["text"] if ("a" <= c.lower() <= "z")) >= max(10, int(0.45 * len(pool_rows[i]["text"])))]
        rng.shuffle(en)
        take_en = en[: min(en_res, cap // 3)]
        en_s = set(take_en)
        rest = [i for i in idxs if i not in en_s]
        rng.shuffle(rest)
        return take_en + rest[: max(0, cap - len(take_en))]

    sel_v04 = _cap_with_en(v04_ai, v04_cap, min(500, en_synth_reserve // 3))
    sel_oth = _cap_with_en(other_synth, other_synth_cap, en_synth_reserve)

    # Full-pool by default (`epoch_size <= 0`): uses ALL humans + 2x real AI + 2x extra short real AI + 1x extra boundary!
    out = real_ai * 2 + short_real_ai * 2 + sel_v04 + sel_oth + promo_pos + high_dis
    if epoch_size <= 0:
        out.extend(humans)
    else:
        rng.shuffle(humans)
        rem = max(10000, int(epoch_size) - len(out))
        out.extend(humans[:rem])
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0-ApexPrism Stages 1-4 Unified Ultra/Bridge Distillation Engine")
    ap.add_argument("--stage-name", type=str, required=True, help="Unique stage tag, e.g. stage1_ultra_8b, stage2_bridge_2b, stage3_bge_m3, stage4_electra_102m")
    ap.add_argument("--backbone", type=str, required=True, choices=sorted(SUPERTEACHER_BACKBONES_V140.keys()))
    ap.add_argument("--ft-mode", type=str, default=None, choices=["full", "lora", "hybrid_moe"], help="Override preset ft_mode")
    ap.add_argument("--lora-r", type=int, default=0, help="Override LoRA rank when > 0")
    ap.add_argument("--in-pool", type=Path, required=True, help="Upstream distill pool JSONL.gz")
    ap.add_argument("--cal-vidguard", type=Path, required=True, help="Authoritative v180_cal_vidguard_40k.jsonl.gz")
    ap.add_argument("--stage0-z-matrix", type=Path, default=None, help="Stage 0 v200_stage0_z_matrix.npz (provides z_K profile + Stage-0 anchor)")
    ap.add_argument("--in-emb64-npy", type=Path, default=None, help="Upstream FP16 (N, 64) semantic manifold .npy to align via Cosine+RKD")
    ap.add_argument("--anchor-scores-npz", type=Path, nargs="*", default=[], help="Upstream anchor/sibling *_scores.npz files for residual OOF blending")
    ap.add_argument("--mine-unlabeled-pool", type=Path, default=None, help="Optional Stage -1 v200_unlabeled_candidates.jsonl.gz to scan & actively mine after training")
    ap.add_argument("--max-mined-easy-humans", type=int, default=80000, help="Cap on easy human rows mined from unlabeled pool (anti-dilution)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--epoch-size", type=int, default=0, help="0 = full pool (~445K+); >0 caps epoch size")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--head-len", type=int, default=256)
    ap.add_argument("--backbone-lr", type=float, default=0.0)
    ap.add_argument("--head-lr", type=float, default=0.0)
    ap.add_argument("--llrd", type=float, default=0.0)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--w-hard", type=float, default=0.55)
    ap.add_argument("--w-kd", type=float, default=1.00)
    ap.add_argument("--w-huber", type=float, default=0.08)
    ap.add_argument("--w-zprof", type=float, default=0.14, help="K-D Teacher-Profile Aux Head weight")
    ap.add_argument("--w-h7", type=float, default=0.08, help="H7 thinking-depth consistency head weight")
    ap.add_argument("--w-emb64", type=float, default=0.20, help="64-d Cosine + RKD manifold alignment weight")
    ap.add_argument("--min-anchor-w", type=float, default=0.50, help="Minimum residual anchor weight floor in exported t_ai_ens")
    ap.add_argument("--max-stage-beta", type=float, default=0.45, help="Maximum blend weight on current stage in exported t_ai_ens")
    ap.add_argument("--min-stage-beta", type=float, default=0.0, help="Guarded TAKD smoothing floor on current bridge stage (subject to <=0.0020 OOF drift guard)")
    ap.add_argument("--merge-sibling-emb64-npy", type=Path, default=None, help="Optional homologous sibling emb64.npy (e.g. ELECTRA-102M) to fuse regime-aware with current stage (e.g. mmBERT-140M) instead of overwriting!")
    ap.add_argument("--force-blend-beta", type=float, default=-1.0, help="If >=0, override OOF blend weight on current stage for diagnostics")
    ap.add_argument("--seed", type=int, default=20262000)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="Enable torch.compile(dynamic=True) on standard transformer backbones")
    ap.add_argument("--prefetch-workers", type=int, default=4, help="Async CPU tokenization worker threads (eliminates GPU starvation on B300!)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    spec = dict(SUPERTEACHER_BACKBONES_V140[args.backbone])
    hf_name = str(spec["hf_name"])
    arch_type = str(spec["arch_type"])
    ft_mode = str(args.ft_mode or spec["ft_mode"])
    lora_r = int(args.lora_r) if args.lora_r > 0 else int(spec.get("lora_r", 48) or 48)
    lora_alpha = lora_r * 2
    backbone_lr = float(args.backbone_lr) if args.backbone_lr > 0 else float(spec["backbone_lr"])
    head_lr = float(args.head_lr) if args.head_lr > 0 else float(spec["head_lr"])
    llrd = float(args.llrd) if args.llrd > 0 else float(spec.get("llrd", 0.92))
    use_grad_ckpt = bool(spec.get("grad_ckpt", False)) if args.grad_ckpt is None else bool(args.grad_ckpt)

    stage_seed = int(args.seed) + (int(hashlib.sha256(args.stage_name.encode()).hexdigest()[:6], 16) % 100000)
    rng = random.Random(stage_seed)
    np.random.seed(stage_seed)
    torch.manual_seed(stage_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    is_b300 = vram_gb >= 180.0
    if args.grad_ckpt is None and is_b300 and args.backbone in ("bge_m3", "electra_base", "mmbert_small", "embeddinggemma_2"):
        # B300 288GB fits activations without grad_ckpt cleanly on <=568M bidirectional encoders; >=1.8B Full-FT / DeltaNet / MoE keep grad_ckpt=True!
        use_grad_ckpt = False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)
        except Exception:
            pass
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = args.out_dir / f"{args.stage_name}_best.pt"
    scores_p = args.out_dir / f"{args.stage_name}_scores.npz"
    emb64_p = args.out_dir / f"{args.stage_name}_emb64.npy"
    out_pool_p = args.out_dir / f"{args.stage_name}_pool.jsonl.gz"

    # 1. Load cal_fit / cal_cert & upstream pool
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]
    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]
    fit_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in cal_fit]
    cert_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in cal_cert]
    y_fit_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    y_cert_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    pr_cert_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)

    blocked_sha = {str(r.get("sha16") or text_sha16_v140(str(r.get("text", "")))) for r in cal_rows}
    blocked_vid = {str(r.get("video_id") or "").strip() for r in cal_rows if str(r.get("video_id") or "").strip()}

    with gzip.open(args.in_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]
    n_pool = len(pool_rows)
    # Fast-path: Stage -1 already ran canonicalize_zero_pii_v150 on every pool row (`data_wave` tagged); saves ~20s CPU stall per stage!
    pool_cleans = [
        str(r.get("text", "")) if ("data_wave" in r or "mined_by" in r) else canonicalize_zero_pii_v150(str(r.get("text", "")))[0]
        for r in pool_rows
    ]

    # Load optional Stage-0 z_K teacher-profile matrix & upstream 64-d manifold
    Z_prof_pool: np.ndarray | None = None
    M_prof_pool: np.ndarray | None = None
    stage0_fit_ai: np.ndarray | None = None
    stage0_cert_ai: np.ndarray | None = None
    stage0_fit_pr: np.ndarray | None = None
    stage0_cert_pr: np.ndarray | None = None
    k_teachers = 16
    if args.stage0_z_matrix is not None and args.stage0_z_matrix.is_file():
        zd = np.load(args.stage0_z_matrix, allow_pickle=True)
        zp = np.asarray(zd["Z_pool_ai"], dtype=np.float16)
        mp = np.asarray(zd["M_pool_ai"], dtype=np.uint8)
        k_teachers = int(zp.shape[1])
        # Support expanded pool (e.g. after Stage 1 mined extra unlabeled rows appended at the tail!)
        Z_prof_pool = np.zeros((n_pool, k_teachers), dtype=np.float16)
        M_prof_pool = np.zeros((n_pool, k_teachers), dtype=np.uint8)
        n_copy = min(n_pool, int(zp.shape[0]))
        Z_prof_pool[:n_copy] = zp[:n_copy]
        M_prof_pool[:n_copy] = mp[:n_copy]
        if "fit_ai_stage0" in zd and len(zd["fit_ai_stage0"]) >= len(cal_fit):
            stage0_fit_ai = np.asarray(zd["fit_ai_stage0"], dtype=np.float32)[: len(cal_fit)]
            stage0_cert_ai = np.asarray(zd["cert_ai_stage0"], dtype=np.float32)[: len(cal_cert)]
            stage0_fit_pr = np.asarray(zd["fit_pr_stage0"], dtype=np.float32)[: len(cal_fit)]
            stage0_cert_pr = np.asarray(zd["cert_pr_stage0"], dtype=np.float32)[: len(cal_cert)]

    in_emb64: np.ndarray | None = None
    if args.in_emb64_npy is not None and args.in_emb64_npy.is_file():
        emb_raw = np.load(args.in_emb64_npy, mmap_mode="r")
        if int(emb_raw.shape[1]) == EMB64_DIM_V200:
            in_emb64 = np.zeros((n_pool, EMB64_DIM_V200), dtype=np.float16)
            nc = min(n_pool, int(emb_raw.shape[0]))
            in_emb64[:nc] = emb_raw[:nc]
            print(f"[{args.stage_name}] Loaded upstream 64-d manifold {args.in_emb64_npy.name} ({nc:,}/{n_pool:,} rows)", flush=True)

    # 2. Build tokenizer & PrismStudentModelV200
    max_len = 128 if args.smoke_test else int(args.max_len)
    head_len = 80 if args.smoke_test else int(args.head_len)
    if args.smoke_test:
        tokenizer = _SmokeTinyTokenizerV140(vocab_size=2048)
        model = PrismStudentModelV200(
            hf_name, arch_type=arch_type, ft_mode=ft_mode, k_teachers=k_teachers,
            lora_r=8, lora_alpha=16, smoke_tiny=True, vocab_size=2048,
        ).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=bool(spec.get("trust_remote_code", False)), use_fast=True)
        eff_dtype: torch.dtype | str = "auto" if bool(spec.get("preserve_auto_dtype", False)) else (amp_dtype if ft_mode in ("lora", "hybrid_moe") else torch.float32)
        model = PrismStudentModelV200(
            hf_name, arch_type=arch_type, ft_mode=ft_mode, k_teachers=k_teachers,
            lora_r=lora_r, lora_alpha=lora_alpha, dropout=0.10,
            load_dtype=eff_dtype, trust_remote_code=bool(spec.get("trust_remote_code", False)), smoke_tiny=False,
        ).to(device)

    prefix_ids = _get_cached_prefix_ids(tokenizer, arch_type)
    tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = _auto_token_budgets(args.backbone, ft_mode, device, args.smoke_test)
    if (not args.smoke_test) and use_grad_ckpt:
        model.enable_gradient_checkpointing()

    compiled_ok = False
    if bool(args.compile) and (not use_grad_ckpt) and (not args.smoke_test) and device.type == "cuda" and ("moe" not in args.backbone) and ("qwen35" not in args.backbone):
        try:
            model.base.encoder = torch.compile(model.base.encoder, dynamic=True)  # type: ignore[assignment]
            compiled_ok = True
        except Exception as e:
            print(f"[{args.stage_name}] torch.compile skipped ({e})", flush=True)

    n_tot_p = sum(p.numel() for p in model.parameters())
    n_tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{args.stage_name}] Loaded {hf_name} | arch={arch_type} ft={ft_mode} h_dim={model.h_dim} K={k_teachers} "
        f"params={n_tot_p:,} trainable={n_tr_p:,} grad_ckpt={use_grad_ckpt} compile={compiled_ok} tr_tok={tr_max_tok} inf_tok={inf_max_tok}",
        flush=True,
    )

    # 3. Train (or Resume)
    best_val_sel = -1e9
    if args.resume and (not args.smoke_test) and ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck["trainable_state_dict"])
        best_val_sel = float(ck.get("best_val_sel", 0.0))
        print(f"[{args.stage_name} RESUME HIT] Loaded {ckpt_p.name} (best_val_sel={best_val_sel:.4f})", flush=True)
    else:
        pg = _build_prism_optimizer_groups(model, backbone_lr=backbone_lr, head_lr=head_lr, llrd=llrd, weight_decay=0.01)
        tr_params = [p for g in pg for p in g["params"]]
        base_lrs = [float(g["lr"]) for g in pg]
        adamw_kw: dict[str, Any] = {"betas": (0.9, 0.98), "eps": 1e-6}
        if device.type == "cuda":
            adamw_kw["fused"] = True
        try:
            opt = torch.optim.AdamW(pg, **adamw_kw)
        except Exception:
            adamw_kw.pop("fused", None)
            opt = torch.optim.AdamW(pg, **adamw_kw)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

        # Fast stratified cal_fit validation slice for checkpoint + half-epoch soup selection
        val_rng = random.Random(stage_seed + 555)
        cf_p = [i for i in range(len(cal_fit)) if y_fit_ai[i] == 1]
        cf_n = [i for i in range(len(cal_fit)) if y_fit_ai[i] == 0]
        val_rng.shuffle(cf_p); val_rng.shuffle(cf_n)
        val_idx = cf_p[: (24 if args.smoke_test else len(cf_p))] + cf_n[: (48 if args.smoke_test else 2800)]
        val_txts = [fit_cleans[i] for i in val_idx]
        val_y = y_fit_ai[val_idx]

        epochs = 1 if args.smoke_test else int(args.epochs)
        pad_id = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)
        best_sd = model.trainable_state_dict(to_cpu=True)
        half_sd: dict[str, torch.Tensor] | None = None
        opt_step = 0
        t_tr = time.time()

        # Precompute total expected steps
        ep0_idxs = _build_training_curriculum(pool_rows, random.Random(stage_seed), blocked_sha, blocked_vid, epoch_size=args.epoch_size, smoke_test=args.smoke_test)
        total_opt_steps = max(1, (len(ep0_idxs) * epochs) // target_eff_bs)
        warm_steps = max(2, int(0.06 * total_opt_steps))
        print(f"[{args.stage_name}] Curriculum epoch_rows={len(ep0_idxs):,} | epochs={epochs} | opt_steps~{total_opt_steps:,}", flush=True)

        for ep in range(epochs):
            ep_idxs = ep0_idxs if ep == 0 else _build_training_curriculum(
                pool_rows, random.Random(stage_seed + ep * 1009), blocked_sha, blocked_vid,
                epoch_size=args.epoch_size, smoke_test=args.smoke_test,
            )
            ep_records = [{"idx": i, "text": pool_cleans[i]} for i in ep_idxs]
            batches = _make_dynamic_token_batches(
                ep_records, max_tokens=tr_max_tok, max_bs=tr_max_bs, max_len=max_len,
                rng=random.Random(stage_seed + ep * 97), shuffle_batches=True,
            )
            acc_n = 0
            win_l, win_n = 0.0, 0
            opt.zero_grad(set_to_none=True)

            pin_tr = device.type == "cuda"
            n_tr_workers = 0 if args.smoke_test else max(1, int(args.prefetch_workers))

            def _prep_tr_micro(b_sub: list[dict[str, Any]], b_idx: int):
                idxs_l = [x["idx"] for x in b_sub]
                lrng = random.Random(stage_seed + ep * 100000 + b_idx)
                txts_l = [
                    jitter_ai_text_v140(pool_cleans[i], lrng)
                    if ((not args.smoke_test) and float(pool_rows[i].get("y_ai", 0.0)) >= 0.70 and float(pool_rows[i].get("hard_w", 1.0)) > 0.5 and lrng.random() < 0.25)
                    else pool_cleans[i]
                    for i in idxs_l
                ]
                ids_l, msk_l, pmsk_l = encode_universal_v140(
                    tokenizer, txts_l, arch_type=arch_type, max_len=max_len, head_len=head_len,
                    prefix_ids=prefix_ids, already_canonical=True,
                )
                ids_l, msk_l, pmsk_l = _pad_mod64_right(ids_l, msk_l, pmsk_l, pad_id=pad_id, max_len=max_len)
                # Pack all 11 scalar supervision vectors into ONE single contiguous tensor (eliminates 11 sync H2D copies!)
                bs_l = len(idxs_l)
                meta_arr = np.empty((11, bs_l), dtype=np.float32)
                for j_m, i_m in enumerate(idxs_l):
                    r_m = pool_rows[i_m]
                    meta_arr[0, j_m] = max(0.0, min(1.0, float(r_m.get("y_ai", 0.0))))
                    meta_arr[1, j_m] = float(r_m.get("has_ai", 1.0))
                    meta_arr[2, j_m] = float(r_m["hard_w"]) if ("hard_w" in r_m and r_m["hard_w"] is not None) else 1.0
                    meta_arr[3, j_m] = float(r_m.get("trust_weight", 1.0))
                    meta_arr[4, j_m] = max(0.0, min(1.0, float(r_m.get("y_pr", 0.0))))
                    meta_arr[5, j_m] = float(r_m.get("has_pr", 0.0))
                    meta_arr[6, j_m] = float(r_m.get("t_ai_ens", r_m.get("t_ai_stage0", 0.0)))
                    meta_arr[7, j_m] = float(r_m.get("t_pr_ens", r_m.get("t_pr_stage0", 0.0)))
                    meta_arr[8, j_m] = float(r_m.get("teacher_disagree", 0.0))
                    meta_arr[9, j_m] = float(r_m.get("h7_delta_t", 0.0))
                    meta_arr[10, j_m] = 1.0 if ("h7_delta_t" in r_m and r_m["h7_delta_t"] is not None) else 0.0
                meta_t = torch.from_numpy(meta_arr)
                zp_t = torch.from_numpy(Z_prof_pool[idxs_l].astype(np.float32)) if (Z_prof_pool is not None and M_prof_pool is not None and float(args.w_zprof) > 0.0) else None
                mp_t = torch.from_numpy(M_prof_pool[idxs_l].astype(np.float32)) if (zp_t is not None) else None
                et_t = torch.from_numpy(in_emb64[idxs_l].astype(np.float32)) if (in_emb64 is not None and float(args.w_emb64) > 0.0) else None
                if pin_tr:
                    ids_l, msk_l, pmsk_l, meta_t = ids_l.pin_memory(), msk_l.pin_memory(), pmsk_l.pin_memory(), meta_t.pin_memory()
                    if zp_t is not None and mp_t is not None:
                        zp_t, mp_t = zp_t.pin_memory(), mp_t.pin_memory()
                    if et_t is not None:
                        et_t = et_t.pin_memory()
                return idxs_l, ids_l, msk_l, pmsk_l, meta_t, zp_t, mp_t, et_t

            tr_ex = ThreadPoolExecutor(max_workers=n_tr_workers) if n_tr_workers > 0 else None
            q_tr_depth = max(2, n_tr_workers * 2) if tr_ex is not None else 0
            tr_futs = [tr_ex.submit(_prep_tr_micro, batches[k], k) for k in range(min(q_tr_depth, len(batches)))] if tr_ex is not None else []
            nxt_tr = len(tr_futs)

            try:
                for bi in range(len(batches)):
                    if tr_ex is not None:
                        idxs, ids, msk, pmsk, meta_t, zp_cpu, mp_cpu, et_cpu = tr_futs.pop(0).result()
                        if nxt_tr < len(batches):
                            tr_futs.append(tr_ex.submit(_prep_tr_micro, batches[nxt_tr], nxt_tr))
                            nxt_tr += 1
                    else:
                        idxs, ids, msk, pmsk, meta_t, zp_cpu, mp_cpu, et_cpu = _prep_tr_micro(batches[bi], bi)

                    ids_g = ids.to(device, non_blocking=True)
                    msk_g = msk.to(device, non_blocking=True)
                    pmsk_g = pmsk.to(device, non_blocking=True)
                    mf_g = meta_t.to(device, non_blocking=True)
                    y_ai_g, has_ai_g, hw_g, tw_g, y_pr_g, has_pr_g, t_ai_g, t_pr_g, dis_g, h7_g, has_h7_g = mf_g.unbind(0)

                    model.train()
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        od = model(ids_g, msk_g, pmsk_g)
                        la = od["logit_ai"]
                        lp = od["logit_promo"]

                        # 1. Hard-label TCBR grounding (respects hard_w=0.0 on unlabeled soft rows!)
                        l_hard = _tcbr_loss(la, y_ai_g, has_ai_g * hw_g, tw_g)

                        # 2. Confidence-Adaptive Temperature Soft-KD (`T in [1.5, 2.5]` by teacher disagreement!)
                        t_adapt = (1.5 + 0.8 * (dis_g - 0.40).clamp_min(0.0)).clamp(1.5, 2.5)
                        kd_w = tw_g * torch.exp(-0.08 * dis_g.abs())
                        l_kd_per = F.binary_cross_entropy_with_logits(la / t_adapt, torch.sigmoid(t_ai_g / t_adapt), reduction="none") * ((t_adapt / 1.5) ** 2)
                        l_kd = (l_kd_per * kd_w).sum() / kd_w.sum().clamp_min(1.0)
                        conf_m = (dis_g < 1.25).float()
                        l_hub = (F.smooth_l1_loss(la.clamp(-8.0, 8.0), t_ai_g.clamp(-8.0, 8.0), reduction="none") * conf_m).sum() / conf_m.sum().clamp_min(1.0)

                        # 3. Dual-Axis Promo Hard + Soft KD (trust-weighted so v1.8.4 diamond / T2 midband match AI axis!)
                        w_pr = has_pr_g * hw_g * tw_g * torch.where(y_pr_g >= 0.5, torch.full_like(y_pr_g, 1.8), torch.ones_like(y_pr_g))
                        l_pr_h = (F.binary_cross_entropy_with_logits(lp, y_pr_g, reduction="none") * w_pr).sum() / w_pr.sum().clamp_min(1.0)
                        l_pr_kd_per = F.binary_cross_entropy_with_logits(lp / 1.5, torch.sigmoid(t_pr_g / 1.5), reduction="none")
                        l_pr_kd = (l_pr_kd_per * tw_g).sum() / tw_g.sum().clamp_min(1.0)

                        loss = (
                            float(args.w_hard) * l_hard
                            + float(args.w_kd) * l_kd
                            + float(args.w_huber) * l_hub
                            + 0.45 * l_pr_h
                            + 0.35 * l_pr_kd
                        )

                        # 4. K-D Teacher-Profile Aux Head (masked strictly to available teachers per row!)
                        if zp_cpu is not None and mp_cpu is not None:
                            zp_b = zp_cpu.to(device, non_blocking=True)
                            mp_b = mp_cpu.to(device, non_blocking=True)
                            if float(mp_b.sum().item()) >= 4.0:
                                z_pred = od["z_profile"].clamp(-10.0, 10.0)
                                l_zp = (F.smooth_l1_loss(z_pred, zp_b.clamp(-10.0, 10.0), reduction="none") * mp_b).sum() / mp_b.sum().clamp_min(1.0)
                                loss = loss + float(args.w_zprof) * l_zp

                        # 5. H7 Process-Delta Consistency Head
                        if float(args.w_h7) > 0.0 and float(has_h7_g.sum().item()) >= 4.0:
                            l_h7 = (F.smooth_l1_loss(od["h7_pred"], h7_g.clamp(-3.5, 3.5), reduction="none") * has_h7_g).sum() / has_h7_g.sum().clamp_min(1.0)
                            loss = loss + float(args.w_h7) * l_h7

                        # 6. 64-d Manifold Alignment (Upstream Cosine+RKD for Stages 2-4; Geometry Shaping for Stage 1!)
                        if float(args.w_emb64) > 0.0:
                            if et_cpu is not None:
                                et_b = et_cpu.to(device, non_blocking=True)
                                et_norm = et_b.norm(dim=-1)
                                ev_m = (et_norm > 0.5).float()
                                if float(ev_m.sum().item()) >= 4.0:
                                    et_u = F.normalize(et_b, p=2, dim=-1, eps=1e-6)
                                    l_cos = ((1.0 - (od["emb64"] * et_u).sum(dim=-1)) * ev_m).sum() / ev_m.sum().clamp_min(1.0)
                                    l_rkd = _pairwise_rkd_distance_loss(od["emb64"], et_u, ev_m)
                                    loss = loss + float(args.w_emb64) * (0.60 * l_cos + 0.40 * l_rkd)
                            else:
                                l_geo = _stage1_manifold_geometry_loss(od["emb64"], t_ai_g, torch.ones_like(has_ai_g))
                                loss = loss + (0.50 * float(args.w_emb64)) * l_geo

                    w_scale = float(len(idxs)) / float(target_eff_bs)
                    ls = loss * w_scale
                    if scaler.is_enabled():
                        scaler.scale(ls).backward()
                    else:
                        ls.backward()
                    win_l += float(loss.detach().item())
                    win_n += 1
                    acc_n += len(idxs)

                    if acc_n >= target_eff_bs or bi == len(batches) - 1:
                        opt_step += 1
                        if opt_step <= warm_steps:
                            lr_m = float(opt_step) / float(warm_steps)
                        else:
                            prog = min(1.0, float(opt_step - warm_steps) / float(max(1, total_opt_steps - warm_steps)))
                            lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                        for g, blr in zip(opt.param_groups, base_lrs):
                            g["lr"] = blr * lr_m
                        if scaler.is_enabled():
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                        acc_n = 0

                        if opt_step % 80 == 0 or bi == len(batches) - 1:
                            el = (time.time() - t_tr) / 60.0
                            eta = el / max(1, opt_step) * max(0, total_opt_steps - opt_step)
                            print(
                                f"  [{args.stage_name} ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps}] "
                                f"loss={win_l/max(1,win_n):.4f} lr_m={lr_m:.3f} el={el:.1f}m ETA={eta:.1f}m",
                                flush=True,
                            )
                            win_l, win_n = 0.0, 0

                        # Half-epoch snapshot for anti-overfit weight soup
                        if (not args.smoke_test) and half_sd is None and opt_step >= max(10, total_opt_steps // 2):
                            half_sd = model.trainable_state_dict(to_cpu=True)
            finally:
                if tr_ex is not None:
                    tr_ex.shutdown(wait=False)

            # End-of-epoch validation on stratified cal_fit slice
            va_ai, _, _ = _predict_prism_async(
                model, tokenizer, val_txts, device, max_len, head_len, amp_dtype, prefix_ids,
                max_tokens=inf_max_tok, max_bs=inf_max_bs, return_emb64=False,
            )
            ev = _eval_vec(val_y, va_ai)
            sel = _sel_ai(val_y, va_ai)
            print(f"  [{args.stage_name} VAL ep={ep+1}] {ev} sel={sel:.4f}", flush=True)
            if sel >= best_val_sel:
                best_val_sel = sel
                best_sd = model.trainable_state_dict(to_cpu=True)

        # Evaluate 50/50 Half-Epoch Soup vs Best Endpoint on val_sub!
        if half_sd is not None:
            soup_sd = {
                k: (0.5 * best_sd[k].float() + 0.5 * half_sd[k].float()).to(best_sd[k].dtype)
                if (k in half_sd and best_sd[k].is_floating_point()) else best_sd[k]
                for k in best_sd
            }
            model.load_trainable_state_dict(soup_sd)
            va_soup, _, _ = _predict_prism_async(
                model, tokenizer, val_txts, device, max_len, head_len, amp_dtype, prefix_ids,
                max_tokens=inf_max_tok, max_bs=inf_max_bs, return_emb64=False,
            )
            sel_soup = _sel_ai(val_y, va_soup)
            print(f"  [{args.stage_name} SoupCheck] best_end={best_val_sel:.4f} vs soup50={sel_soup:.4f}", flush=True)
            if sel_soup > best_val_sel:
                best_val_sel = sel_soup
                best_sd = soup_sd

        model.load_trainable_state_dict(best_sd)
        # Save large Full-FT checkpoints in BF16 (2x smaller disk/transfer, e.g. 8B: 30GB -> 15GB, zero eval drift!)
        save_sd = (
            {k: (v.bfloat16() if v.is_floating_point() else v) for k, v in best_sd.items()}
            if (ft_mode == "full" and n_tr_p >= 500_000_000)
            else best_sd
        )
        torch.save(
            {
                "stage_name": args.stage_name,
                "backbone": args.backbone,
                "hf_name": hf_name,
                "arch_type": arch_type,
                "ft_mode": ft_mode,
                "k_teachers": k_teachers,
                "best_val_sel": round(best_val_sel, 5),
                "trainable_state_dict": save_sd,
            },
            ckpt_p,
        )
        print(f"[{args.stage_name}] Saved checkpoint -> {ckpt_p} (best_val_sel={best_val_sel:.4f})", flush=True)

    # 4. Merge LoRA (with exact parity verification) + C1 Zero-PII assertion!
    merge_diff = 0.0
    if ft_mode in ("lora", "hybrid_moe") and model.base.lora_modules_count > 0:
        t_txts = fit_cleans[: min(8, len(fit_cleans))]
        pre_l, _, _ = _predict_prism_async(model, tokenizer, t_txts, device, max_len, head_len, amp_dtype, prefix_ids, 4096, 8)
        n_m = model.merge_lora_inplace()
        post_l, _, _ = _predict_prism_async(model, tokenizer, t_txts, device, max_len, head_len, amp_dtype, prefix_ids, 4096, 8)
        merge_diff = float(np.max(np.abs(pre_l - post_l)))
        print(f"[{args.stage_name}] Merged {n_m} LoRA modules | max_diff={merge_diff:.6f}", flush=True)

    ca = canonicalize_zero_pii_v150("回复 @短名 : 这段分析逻辑非常清晰，结构化得像AI写的。")[0]
    cb = canonicalize_zero_pii_v150("回复 @VeryLongUserName999999999999 : 这段分析逻辑非常清晰，结构化得像AI写的。")[0]
    c1_l, _, _ = _predict_prism_async(model, tokenizer, [ca, cb], device, max_len, head_len, amp_dtype, prefix_ids, 2048, 2)
    c1_diff = float(abs(c1_l[0] - c1_l[1]))
    assert c1_diff == 0.0, f"CRITICAL C1 Zero-PII failure in {args.stage_name}: diff={c1_diff}"

    # 5. Calibrate on cal_fit, audit on cal_cert, & stream full pool + 64-d manifold
    if args.resume and (not args.smoke_test) and scores_p.is_file() and emb64_p.is_file():
        sd_np = np.load(scores_p)
        fit_ai_cal = np.asarray(sd_np["fit_ai_cal"], dtype=np.float32)
        cert_ai_cal = np.asarray(sd_np["cert_ai_cal"], dtype=np.float32)
        pool_ai_cal = np.asarray(sd_np["pool_ai_cal"], dtype=np.float32)
        fit_pr_cal = np.asarray(sd_np["fit_pr_cal"], dtype=np.float32)
        cert_pr_cal = np.asarray(sd_np["cert_pr_cal"], dtype=np.float32)
        pool_pr_cal = np.asarray(sd_np["pool_pr_cal"], dtype=np.float32)
        t_ai = float(sd_np["temp_ai"])
        t_pr = float(sd_np["temp_pr"])
        pool_emb64 = np.load(emb64_p)
        print(f"[{args.stage_name} SCORE RESUME HIT] Loaded {scores_p.name} & {emb64_p.name}", flush=True)
    else:
        fit_ai_r, fit_pr_r, _ = _predict_prism_async(model, tokenizer, fit_cleans, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs, return_emb64=False, log_tag=f"{args.stage_name}-cal_fit")
        cert_ai_r, cert_pr_r, _ = _predict_prism_async(model, tokenizer, cert_cleans, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs, return_emb64=False, log_tag=f"{args.stage_name}-cal_cert")
        t_ai = max(0.35, float(fit_scalar_temperature_v140(fit_ai_r, y_fit_ai)))
        t_pr = max(0.35, float(fit_scalar_temperature_v140(fit_pr_r[pr_fit_m], y_fit_pr[pr_fit_m]))) if (pr_fit_m.any() and y_fit_pr[pr_fit_m].sum() >= 6) else 1.5

        fit_ai_cal = np.clip(fit_ai_r / t_ai, -10.0, 10.0).astype(np.float32)
        cert_ai_cal = np.clip(cert_ai_r / t_ai, -10.0, 10.0).astype(np.float32)
        fit_pr_cal = np.clip(fit_pr_r / t_pr, -10.0, 10.0).astype(np.float32)
        cert_pr_cal = np.clip(cert_pr_r / t_pr, -10.0, 10.0).astype(np.float32)

        pool_ai_r, pool_pr_r, pool_emb64 = _predict_prism_async(
            model, tokenizer, pool_cleans, device, max_len, head_len, amp_dtype, prefix_ids,
            inf_max_tok, inf_max_bs, return_emb64=True, log_tag=f"{args.stage_name}-StreamPool",
        )
        assert pool_emb64 is not None
        pool_ai_cal = np.clip(pool_ai_r / t_ai, -10.0, 10.0).astype(np.float32)
        pool_pr_cal = np.clip(pool_pr_r / t_pr, -10.0, 10.0).astype(np.float32)

        np.savez_compressed(
            scores_p,
            fit_ai_cal=fit_ai_cal, cert_ai_cal=cert_ai_cal, pool_ai_cal=pool_ai_cal,
            fit_pr_cal=fit_pr_cal, cert_pr_cal=cert_pr_cal, pool_pr_cal=pool_pr_cal,
            temp_ai=np.array(t_ai, dtype=np.float32), temp_pr=np.array(t_pr, dtype=np.float32),
        )
        np.save(emb64_p, pool_emb64.astype(np.float16))

    ev_cert_standalone = _eval_vec(y_cert_ai, cert_ai_cal)
    ev_cert_pr_standalone = _eval_vec(y_cert_pr[pr_cert_m], cert_pr_cal[pr_cert_m]) if pr_cert_m.any() else {"n": 0}
    print(f"[{args.stage_name} Standalone cal_cert] AI={ev_cert_standalone} | Promo={ev_cert_pr_standalone} | T_ai={t_ai:.3f} T_pr={t_pr:.3f}", flush=True)

    # 6. Anti-Drift Residual Anchor Skip-Connection Blend (INDEPENDENT 5-Fold OOF on AI & Promo!)
    cand_names: list[str] = []
    fit_cols_ai: list[np.ndarray] = []
    cert_cols_ai: list[np.ndarray] = []
    pool_cols_ai: list[np.ndarray] = []
    fit_cols_pr: list[np.ndarray] = []
    cert_cols_pr: list[np.ndarray] = []
    pool_cols_pr: list[np.ndarray] = []
    anchor_indices: list[int] = []

    if stage0_fit_ai is not None and stage0_cert_ai is not None:
        cand_names.append("stage0_anchor")
        fit_cols_ai.append(stage0_fit_ai)
        cert_cols_ai.append(stage0_cert_ai)
        pool_cols_ai.append(np.array([float(r.get("t_ai_stage0", r.get("t_ai_ens", 0.0))) for r in pool_rows], dtype=np.float32))
        fit_cols_pr.append(stage0_fit_pr if stage0_fit_pr is not None else np.zeros((len(cal_fit),), dtype=np.float32))
        cert_cols_pr.append(stage0_cert_pr if stage0_cert_pr is not None else np.zeros((len(cal_cert),), dtype=np.float32))
        pool_cols_pr.append(np.array([float(r.get("t_pr_stage0", r.get("t_pr_ens", 0.0))) for r in pool_rows], dtype=np.float32))
        anchor_indices.append(len(cand_names) - 1)

    for ap_p in list(args.anchor_scores_npz or []):
        if not ap_p.is_file():
            continue
        anp = np.load(ap_p)
        if len(anp["fit_ai_cal"]) == len(cal_fit) and len(anp["cert_ai_cal"]) == len(cal_cert):
            nm = ap_p.stem.replace("_scores", "")
            cand_names.append(nm)
            fit_cols_ai.append(np.asarray(anp["fit_ai_cal"], dtype=np.float32))
            cert_cols_ai.append(np.asarray(anp["cert_ai_cal"], dtype=np.float32))
            fit_cols_pr.append(np.asarray(anp["fit_pr_cal"], dtype=np.float32) if "fit_pr_cal" in anp else np.zeros((len(cal_fit),), dtype=np.float32))
            cert_cols_pr.append(np.asarray(anp["cert_pr_cal"], dtype=np.float32) if "cert_pr_cal" in anp else np.zeros((len(cal_cert),), dtype=np.float32))
            p_arr = np.asarray(anp["pool_ai_cal"], dtype=np.float32)
            pr_arr = np.asarray(anp["pool_pr_cal"], dtype=np.float32)
            # Align length safely if pool grew via unlabeled mining
            if len(p_arr) != n_pool:
                p_fix = np.array([float(r.get(f"t_ai_{nm}", r.get("t_ai_ens", 0.0))) for r in pool_rows], dtype=np.float32)
                p_fix[: min(n_pool, len(p_arr))] = p_arr[: min(n_pool, len(p_arr))]
                p_arr = p_fix
            if len(pr_arr) != n_pool:
                pr_fix = np.array([float(r.get(f"t_pr_{nm}", r.get("t_pr_ens", 0.0))) for r in pool_rows], dtype=np.float32)
                pr_fix[: min(n_pool, len(pr_arr))] = pr_arr[: min(n_pool, len(pr_arr))]
                pr_arr = pr_fix
            pool_cols_ai.append(p_arr)
            pool_cols_pr.append(pr_arr)
            if "stage1" in nm.lower() or "ultra" in nm.lower():
                anchor_indices.append(len(cand_names) - 1)

    cand_names.append(args.stage_name)
    fit_cols_ai.append(fit_ai_cal)
    cert_cols_ai.append(cert_ai_cal)
    pool_cols_ai.append(pool_ai_cal)
    fit_cols_pr.append(fit_pr_cal)
    cert_cols_pr.append(cert_pr_cal)
    pool_cols_pr.append(pool_pr_cal)
    cur_idx = len(cand_names) - 1

    Z_fit_b = np.column_stack(fit_cols_ai)
    Z_cert_b = np.column_stack(cert_cols_ai)
    Z_pool_b = np.column_stack(pool_cols_ai)
    Z_fit_pr_b = np.column_stack(fit_cols_pr)
    Z_cert_pr_b = np.column_stack(cert_cols_pr)
    Z_pool_pr_b = np.column_stack(pool_cols_pr)

    if len(cand_names) == 1:
        blend_w = np.array([1.0], dtype=np.float64)
        blend_oof = _sel_ai(y_fit_ai, fit_ai_cal)
        blend_mode = "standalone_only"
        blend_w_pr = np.array([1.0], dtype=np.float64)
        blend_pr_mode = "standalone_only"
    elif args.force_blend_beta >= 0.0 and anchor_indices:
        beta_f = min(float(args.max_stage_beta), float(args.force_blend_beta))
        blend_w = np.zeros((len(cand_names),), dtype=np.float64)
        blend_w[anchor_indices] = (1.0 - beta_f) / len(anchor_indices)
        blend_w[cur_idx] = beta_f
        blend_oof = _sel_ai(y_fit_ai, Z_fit_b @ blend_w)
        blend_mode = f"forced_beta_{beta_f:.2f}"
        blend_w_pr = blend_w.copy()
        blend_pr_mode = blend_mode
    else:
        blend_w, blend_oof, blend_mode = _fit_residual_prism_blend(
            cand_names, Z_fit_b, y_fit_ai, cal_fit,
            anchor_indices=anchor_indices or [0],
            min_anchor_w=float(args.min_anchor_w),
            max_cur_w=float(args.max_stage_beta),
            min_cur_w=float(args.min_stage_beta),
            cur_idx=cur_idx,
            metric_mode="ai",
        )
        if pr_fit_m.any() and int(y_fit_pr[pr_fit_m].sum()) >= 6:
            blend_w_pr, _, blend_pr_mode = _fit_residual_prism_blend(
                cand_names, Z_fit_pr_b[pr_fit_m], y_fit_pr[pr_fit_m],
                [cal_fit[i] for i in range(len(cal_fit)) if pr_fit_m[i]],
                anchor_indices=anchor_indices or [0],
                min_anchor_w=float(args.min_anchor_w),
                max_cur_w=float(args.max_stage_beta),
                min_cur_w=float(args.min_stage_beta),
                cur_idx=cur_idx,
                metric_mode="promo",
            )
        else:
            blend_w_pr = blend_w.copy()
            blend_pr_mode = "inherit_ai_weights"

    cert_ai_blended = (np.clip(Z_cert_b, -10.0, 10.0) @ blend_w).astype(np.float32)
    pool_ai_blended = (np.clip(Z_pool_b, -10.0, 10.0) @ blend_w).astype(np.float32)
    cert_pr_blended = (np.clip(Z_cert_pr_b, -10.0, 10.0) @ blend_w_pr).astype(np.float32)
    pool_pr_blended = (np.clip(Z_pool_pr_b, -10.0, 10.0) @ blend_w_pr).astype(np.float32)
    ev_cert_blended = _eval_vec(y_cert_ai, cert_ai_blended)
    ev_cert_pr_blended = _eval_vec(y_cert_pr[pr_cert_m], cert_pr_blended[pr_cert_m]) if pr_cert_m.any() else {"n": 0}
    print(
        f"[{args.stage_name} ResidualBlend] AI({blend_mode})={ {n: round(float(w), 4) for n, w in zip(cand_names, blend_w)} } "
        f"cal_cert={ev_cert_blended} | Promo({blend_pr_mode})={ {n: round(float(w), 4) for n, w in zip(cand_names, blend_w_pr)} } "
        f"cal_cert_pr={ev_cert_pr_blended}",
        flush=True,
    )

    # 7. Optional High-Speed Unlabeled Active Mining (Stage 1 Ultra scans new wild comments -> appends `hard_w=0.0` rows!)
    mined_rows: list[dict[str, Any]] = []
    mined_embs: list[np.ndarray] = []
    mine_stats: dict[str, int] = {}
    if args.mine_unlabeled_pool is not None and args.mine_unlabeled_pool.is_file():
        with gzip.open(args.mine_unlabeled_pool, "rt", encoding="utf-8") as uf:
            u_rows = [json.loads(l) for i, l in enumerate(uf) if l.strip() and ((not args.smoke_test) or i < 64)]
        if u_rows:
            u_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in u_rows]
            u_ai_r, u_pr_r, u_emb = _predict_prism_async(
                model, tokenizer, u_cleans, device, max_len, head_len, amp_dtype, prefix_ids,
                inf_max_tok, inf_max_bs, return_emb64=True, log_tag=f"{args.stage_name}-MineUnlabeled",
            )
            assert u_emb is not None
            u_ai_cal = np.clip(u_ai_r / t_ai, -10.0, 10.0).astype(np.float32)
            u_pr_cal = np.clip(u_pr_r / t_pr, -10.0, 10.0).astype(np.float32)
            u_p_ai = 1.0 / (1.0 + np.exp(-np.clip(u_ai_cal, -20.0, 20.0)))
            u_p_pr = 1.0 / (1.0 + np.exp(-np.clip(u_pr_cal, -20.0, 20.0)))

            hi_pos_i, unc_i, easy_hu_i = [], [], []
            for i in range(len(u_rows)):
                if u_p_ai[i] >= 0.70 or u_p_pr[i] >= 0.70:
                    hi_pos_i.append(i)
                elif u_p_ai[i] >= 0.12 or u_p_pr[i] >= 0.18:
                    unc_i.append(i)
                else:
                    easy_hu_i.append(i)

            # Stratified easy human cap favoring short & multilingual real humans
            rng.shuffle(easy_hu_i)
            short_ml_hu = [i for i in easy_hu_i if _regime_tag(u_cleans[i]) in ("ZH_short", "Multilingual")]
            std_hu = [i for i in easy_hu_i if i not in set(short_ml_hu)]
            cap_hu = 32 if args.smoke_test else int(args.max_mined_easy_humans)
            sel_hu = short_ml_hu[: cap_hu // 2] + std_hu[: max(0, cap_hu - min(len(short_ml_hu), cap_hu // 2))]
            sel_all = hi_pos_i + unc_i + sel_hu
            for i in sel_all:
                rec = dict(u_rows[i])
                rec["text"] = u_cleans[i]
                rec["hard_w"] = 0.0
                rec["has_ai"] = 1.0
                rec["has_pr"] = 0.0
                rec["y_ai"] = 0.0
                rec["y_pr"] = 0.0
                rec["t_ai_ens"] = round(float(u_ai_cal[i]), 4)
                rec["t_pr_ens"] = round(float(u_pr_cal[i]), 4)
                rec["t_ai_stage0"] = round(float(u_ai_cal[i]), 4)
                rec["t_pr_stage0"] = round(float(u_pr_cal[i]), 4)
                rec[f"t_ai_{args.stage_name}"] = round(float(u_ai_cal[i]), 4)
                rec[f"t_pr_{args.stage_name}"] = round(float(u_pr_cal[i]), 4)
                rec["teacher_disagree"] = 0.35 if i in set(hi_pos_i) else 0.85
                rec["trust_weight"] = 0.85
                rec["mined_by"] = args.stage_name
                mined_rows.append(rec)
                mined_embs.append(u_emb[i])
            mine_stats = {
                "scanned": len(u_rows),
                "hi_pos_kept": len(hi_pos_i),
                "uncertain_kept": len(unc_i),
                "easy_human_kept": len(sel_hu),
                "total_mined_appended": len(mined_rows),
            }
            print(f"[{args.stage_name} ActiveMiner] {mine_stats}", flush=True)

    # 8. Export enriched distill pool + aligned 64-d manifold .npy (regime-aware sibling merge if requested!)
    export_emb = pool_emb64.astype(np.float32)
    if args.merge_sibling_emb64_npy is not None and args.merge_sibling_emb64_npy.is_file():
        sib_e = np.asarray(np.load(args.merge_sibling_emb64_npy), dtype=np.float32)
        if sib_e.shape == export_emb.shape:
            # Keep homologous Chinese ELECTRA-102M geometry dominant (0.70) on ZH, mmBERT-140M dominant (0.70) on Multilingual!
            is_ml = np.array([str(r.get("regime") or _regime_tag(pool_cleans[i])) == "Multilingual" for i, r in enumerate(pool_rows)], dtype=bool)
            w_sib = np.where(is_ml, 0.30, 0.70).astype(np.float32)[:, None]
            fused_e = w_sib * sib_e + (1.0 - w_sib) * export_emb
            norms = np.linalg.norm(fused_e, axis=-1, keepdims=True)
            export_emb = fused_e / np.maximum(norms, 1e-6)
            np.save(emb64_p, export_emb.astype(np.float16))
            print(f"[{args.stage_name}] Regime-merged emb64 with sibling {args.merge_sibling_emb64_npy.name} (ZH=0.70 sib / ML=0.70 cur)", flush=True)

    if mined_embs:
        full_emb64 = np.concatenate([export_emb.astype(np.float16), np.stack(mined_embs, axis=0).astype(np.float16)], axis=0)
        np.save(emb64_p, full_emb64)
        mined_ai_arr = np.array([float(mr[f"t_ai_{args.stage_name}"]) for mr in mined_rows], dtype=np.float32)
        mined_pr_arr = np.array([float(mr[f"t_pr_{args.stage_name}"]) for mr in mined_rows], dtype=np.float32)
        np.savez_compressed(
            scores_p,
            fit_ai_cal=fit_ai_cal, cert_ai_cal=cert_ai_cal,
            pool_ai_cal=np.concatenate([pool_ai_cal, mined_ai_arr], axis=0),
            fit_pr_cal=fit_pr_cal, cert_pr_cal=cert_pr_cal,
            pool_pr_cal=np.concatenate([pool_pr_cal, mined_pr_arr], axis=0),
            temp_ai=np.array(t_ai, dtype=np.float32), temp_pr=np.array(t_pr, dtype=np.float32),
        )
    else:
        full_emb64 = export_emb.astype(np.float16)

    with gzip.open(out_pool_p, "wt", encoding="utf-8", compresslevel=1) as gf:
        for i, r in enumerate(pool_rows):
            rec = dict(r)
            rec[f"t_ai_{args.stage_name}"] = round(float(pool_ai_cal[i]), 4)
            rec[f"t_pr_{args.stage_name}"] = round(float(pool_pr_cal[i]), 4)
            rec["t_ai_ens"] = round(float(pool_ai_blended[i]), 4)
            rec["t_pr_ens"] = round(float(pool_pr_blended[i]), 4)
            gf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        for mr in mined_rows:
            gf.write(json.dumps(mr, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Per-regime standalone cal_cert audit
    cert_by_rg: dict[str, Any] = {}
    rg_c = np.array([_regime_tag(t) for t in cert_cleans])
    for rg in ("ZH_short", "ZH_med", "ZH_long", "Multilingual"):
        rm = rg_c == rg
        if rm.any():
            cert_by_rg[rg] = _eval_vec(y_cert_ai[rm], cert_ai_cal[rm])

    rep = {
        "version": f"v2.0.0-prism-{args.stage_name}",
        "stage_name": args.stage_name,
        "backbone": args.backbone,
        "hf_name": hf_name,
        "arch_type": arch_type,
        "ft_mode": ft_mode,
        "total_params": n_tot_p,
        "trainable_params": n_tr_p,
        "merge_diff": round(merge_diff, 6),
        "c1_zero_pii_diff": c1_diff,
        "temp_ai": round(t_ai, 4),
        "temp_pr": round(t_pr, 4),
        "cal_cert_standalone_ai": ev_cert_standalone,
        "cal_cert_standalone_ai_by_regime": cert_by_rg,
        "cal_cert_standalone_promo": ev_cert_pr_standalone,
        "residual_blend": {
            "mode": blend_mode,
            "oof_sel": round(blend_oof, 5),
            "weights": {n: round(float(w), 4) for n, w in zip(cand_names, blend_w)},
            "cal_cert_blended_ai": ev_cert_blended,
            "promo_mode": blend_pr_mode,
            "promo_weights": {n: round(float(w), 4) for n, w in zip(cand_names, blend_w_pr)},
            "cal_cert_blended_promo": ev_cert_pr_blended,
        },
        "active_mining": mine_stats,
        "rows_exported": n_pool + len(mined_rows),
        "emb64_shape": list(full_emb64.shape),
        "out_pool": str(out_pool_p),
        "out_emb64": str(emb64_p),
        "out_scores": str(scores_p),
        "out_ckpt": str(ckpt_p),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / f"metrics-{args.stage_name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
