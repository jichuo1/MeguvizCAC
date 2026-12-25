# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.3.0-PrismHybrid Complete Two-Stage Zero-Poisoning Trainer + LARDO Codec Shootout + QAT + Export.

Implements ALL 5 Stages cleanly on both Colab L4 (Linux) & Local RTX 4060 Ti (Windows):
  - Stage 0: R0-StarRep-ASP Pre-Train (5-branch DRB RepConv17 + StarNet + 2H-ASP + detached APD-v2).
  - Stage 1: Head-Free Geometry-Only Backbone Pre-Distillation (Cooper NeurReps'25 + Bhattarai'25 + Jasper/Stella L_resim + DeTeCtive).
  - Stage 2a: LP-FT Clean Head Warmup (backbone frozen, SpanMIL + Promo + Tier-1 + Sub8).
  - Stage 2b: One-Way Margin-Preserving Gated Dual-Bridge Polish + 8-Class RLD/DKD + Online H-A-H Token-Span BCE
              + Quadrant-Balanced Conditional U-HSIC + E1 Twin SymKL & Raw-Logit-L2 + TAID Temporal Annealing.
  - Stage 2c: Pure Clean T0 + T2 Calibration Cooldown + EMA + Soup Selection on untouched cal_fit.
  - Stage 3: LARDO Equal-DEFLATE-9-ZIP Codec Shootout (U4 vs any4 vs NF4) + STE QAT + PostDeep-R0 + RepConv17 Fusion
             + EBA-H + Pure-T0 Clean LUT Calibration + SCRC/IUT R0 Policy + Opset-17 ONNX/MGVZ12/ZIP Export + Full CI!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
import torch.nn as nn
import torch.nn.functional as F

from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import _collate_v180_cpu
from .train_v210_apex_prism_v2 import (
    _balanced_brier_v215,
    _balanced_ece_10bin_v215,
    _fit_balanced_smooth_lut_v215,
    _fit_balanced_temp_v215,
    _fit_v215_clean_luts,
    _shift_lut_output_v215,
)
from .train_v230_bridge import (
    V300_FLIPPED_ACTIONS,
    apply_e1_aug,
    compute_binary_metrics,
    detective_multilevel_contrastive,
    load_jsonl_gz,
    resolve_dataset_file,
    unbiased_hsic_linear,
)
from .v07_features import apply_spline_temp_lut
from .v140_superteacher import fit_scalar_temperature_v140
from .v150_heaven_loop import CompactCharLMV150
from .v170_mesosphere_loop import _clopper_pearson_upper
from .v210_apex_prism_v2 import ZeroUnkWordPieceTokenizerV210
from .v230_onnx_engine import canonicalize_v230, export_v230_release_bundle
from .v230_prism_hybrid import (
    ARCH_PRESETS_V230,
    MeguvizV230PrismHybridModel,
    QEmbeddingV230,
    QLinearV230,
    apply_mgvz12_roundtrip_inplace,
    load_public_electra180g_into_v230,
    set_v230_qat_mode,
)


# ---------------------------------------------------------------------------
# Geometry, Relative Similarity Ranking & 8-Class RLD Losses
# ---------------------------------------------------------------------------

def gram_and_resim_loss(z_s: torch.Tensor, g_t_consensus: torch.Tensor, margin: float = 0.015) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bhattarai'25 Normalized Gram Frobenius Loss + Jasper/Stella'24 Relative Similarity Ranking Loss (L_resim)."""
    g_s = z_s @ z_s.transpose(0, 1)  # [B, B]
    l_gram = F.mse_loss(g_s, g_t_consensus)

    # Sample up to 2048 random off-diagonal pairs (i,j) vs (m,n) for O(B) L_resim ranking
    B = z_s.shape[0]
    if B < 6:
        return l_gram, z_s.new_tensor(0.0)
    mask = ~torch.eye(B, device=z_s.device, dtype=torch.bool)
    gt_flat = g_t_consensus[mask]
    gs_flat = g_s[mask]
    m_len = gt_flat.numel()
    n_pairs = min(2048, m_len)
    idx1 = torch.randint(0, m_len, (n_pairs,), device=z_s.device)
    idx2 = torch.randint(0, m_len, (n_pairs,), device=z_s.device)
    diff_t = gt_flat[idx1] - gt_flat[idx2]
    valid = diff_t > 0.05
    if bool(valid.any()):
        l_resim = F.relu(gs_flat[idx2[valid]] - gs_flat[idx1[valid]] + margin).mean()
    else:
        l_resim = z_s.new_tensor(0.0)
    return l_gram, l_resim


def rld_multiclass_kd(logits_s: torch.Tensor, logits_t: torch.Tensor, targets: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    """RLD (ICCV 2025, arXiv:2408.07703) for C=8 auxiliary subtype head:
    Masks overconfident wrong teacher classes (z_c^T >= z_y^T for c != y) while preserving valid non-target dark knowledge!
    """
    B, C = logits_s.shape
    y_idx = targets.clamp(0, C - 1).unsqueeze(1)
    z_y_t = logits_t.gather(1, y_idx)
    wrong_ge = (logits_t >= z_y_t)
    wrong_ge.scatter_(1, y_idx, False)
    # Suppress misleading overconfident wrong classes in teacher distribution
    zt_ref = logits_t.masked_fill(wrong_ge, -1e4)
    p_t = F.softmax(zt_ref / temp, dim=-1)
    log_p_s = F.log_softmax(logits_s / temp, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)


# ---------------------------------------------------------------------------
# Fast Feature Batcher with Online H-A-H Hybrid Span Masks & E1 Twins
# ---------------------------------------------------------------------------

def encode_v230_tokens_with_span_mask(
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    texts: List[str],
    max_len: int,
    ai_char_spans: Optional[List[Optional[Tuple[int, int]]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode clean texts up to max_len (head 68% + tail 32%) and return optional exact token-level span masks!"""
    B = len(texts)
    head_len = int(max_len * 0.68)
    tail_len = max_len - head_len
    ids_list = []
    span_list = []
    has_span = np.zeros((B,), dtype=np.float32)

    for i, t in enumerate(texts):
        ids = tokenizer.encode(t)
        sp_range = ai_char_spans[i] if ai_char_spans is not None else None
        if len(ids) > max_len:
            ids = ids[:head_len] + ids[-tail_len:]
            sp_range = None  # skip exact span mask if truncated
        if not ids:
            ids = [0]
        ids_list.append(ids)
        if sp_range is not None and len(t) > 0:
            c0, c1 = sp_range
            L_t = len(ids)
            # Map char proportion to token indices cleanly
            t0 = max(0, min(L_t, int(round(L_t * (c0 / float(len(t)))))))
            t1 = max(t0, min(L_t, int(round(L_t * (c1 / float(len(t)))))))
            sm = np.zeros((L_t,), dtype=np.float32)
            if t1 > t0:
                sm[t0:t1] = 1.0
            span_list.append(sm)
            has_span[i] = 1.0
        else:
            span_list.append(None)

    L = max(len(x) for x in ids_list)
    L = min(max_len, max(8, ((L + 7) // 8) * 8))
    out_ids = np.zeros((B, L), dtype=np.int64)
    out_msk = np.zeros((B, L), dtype=np.float32)
    out_span = np.zeros((B, L), dtype=np.float32)
    for i, ids in enumerate(ids_list):
        ln = min(len(ids), L)
        out_ids[i, :ln] = ids[:ln]
        out_msk[i, :ln] = 1.0
        if span_list[i] is not None:
            out_span[i, :ln] = span_list[i][:ln]
    return out_ids, out_msk, out_span, has_span


def _make_adamw(params, lr: float = 1e-4, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    """Use CUDA fused AdamW kernel whenever available (eliminates hundreds of Python kernel launches/step)."""
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


class _AsyncBatchPrefetcher:
    """Multi-worker async prefetcher: overlaps multi-core GIL-releasing Rust feature extraction + pinned staging 100% with GPU compute."""

    def __init__(self, producer_fn, total_steps: int, maxsize: int = 12, n_workers: int = 4):
        self._producer_fn = producer_fn
        self._total = int(total_steps)
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._err: Optional[BaseException] = None
        self._n_workers = max(1, min(int(n_workers), max(1, (os.cpu_count() or 2) // 2), 8))
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        try:
            if self._n_workers <= 1:
                for step in range(1, self._total + 1):
                    if self._stop.is_set():
                        break
                    self._q.put((step, self._producer_fn(step)))
            else:
                with ThreadPoolExecutor(max_workers=self._n_workers) as pool:
                    pending = []
                    next_step = 1
                    win = self._n_workers * 3
                    while next_step <= self._total and len(pending) < win:
                        pending.append((next_step, pool.submit(self._producer_fn, next_step)))
                        next_step += 1
                    while pending and not self._stop.is_set():
                        st, fut = pending.pop(0)
                        item = fut.result()
                        if next_step <= self._total and not self._stop.is_set():
                            pending.append((next_step, pool.submit(self._producer_fn, next_step)))
                            next_step += 1
                        self._q.put((st, item))
        except BaseException as exc:
            self._err = exc
        finally:
            self._q.put(None)

    def __iter__(self):
        try:
            while True:
                item = self._q.get()
                if item is None:
                    if self._err is not None:
                        raise self._err
                    break
                yield item
        finally:
            self._stop.set()
            try:
                while not self._q.empty():
                    self._q.get_nowait()
            except Exception:
                pass


def _ids_from_rust_bk(
    bk: Dict[str, torch.Tensor],
    clean: List[str],
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    max_len: int,
    ai_char_spans: Optional[List[Optional[Tuple[int, int]]]] = None,
    need_tok_side12: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Extract bit-exact bare WordPiece IDs (and optional 12-ch LocalCharLM+QuoteScope) directly from RustTurboFrontend bk."""
    B = len(clean)
    rs_ids = bk["ids"].numpy()
    rs_msk = bk["msk"].numpy()
    rs_lens = rs_msk.sum(axis=1).astype(np.int64)
    rs_loc = bk["loc"].numpy().astype(np.float32) if (need_tok_side12 and "loc" in bk) else None
    rs_qsc = bk["qsc"].numpy().astype(np.float32) if (need_tok_side12 and "qsc" in bk) else None
    rs_eg = bk["eg"].numpy().astype(np.int64) if (need_tok_side12 and "eg" in bk) else None
    head_len = int(max_len * 0.68)
    tail_len = max_len - head_len

    # Fast check: maximum bare sequence length
    max_rs = int(rs_lens.max()) if B > 0 else 2
    L = min(max_len, max(8, ((max(1, max_rs - 2) + 7) // 8) * 8))
    out_ids = np.zeros((B, L), dtype=np.int64)
    out_msk = np.zeros((B, L), dtype=np.float32)
    out_span = np.zeros((B, L), dtype=np.float32)
    has_span = np.zeros((B,), dtype=np.float32)
    out_side = np.zeros((B, L, 12), dtype=np.float32) if need_tok_side12 else None
    out_eg = np.zeros((B, L), dtype=np.int64) if need_tok_side12 else None

    for i in range(B):
        rl = int(rs_lens[i])
        sp_range = ai_char_spans[i] if ai_char_spans is not None else None
        if (not need_tok_side12) and rl >= max_len:
            # Rare >max_len row when side12 not needed: use exact head_len + tail_len bare tokenization
            ids = tokenizer.encode(clean[i])
            if len(ids) > max_len:
                ids = ids[:head_len] + ids[-tail_len:]
                sp_range = None
            ln = min(len(ids), L)
            if ln > 0:
                out_ids[i, :ln] = ids[:ln]
                out_msk[i, :ln] = 1.0
            else:
                out_msk[i, 0] = 1.0
                ln = 1
        else:
            # Fast path (100% of rows for tok_side12!): strip [CLS=1] and [SEP=2] directly from Rust output!
            if rl >= 3 and rs_ids[i, 0] == 1 and rs_ids[i, rl - 1] == 2:
                ln = min(rl - 2, L)
                out_ids[i, :ln] = rs_ids[i, 1 : 1 + ln]
                if out_side is not None:
                    if rs_loc is not None:
                        out_side[i, :ln, :8] = rs_loc[i, 1 : 1 + ln, :]
                    if rs_qsc is not None:
                        out_side[i, :ln, 8:12] = rs_qsc[i, 1 : 1 + ln, :]
                if out_eg is not None and rs_eg is not None:
                    out_eg[i, :ln] = rs_eg[i, 1 : 1 + ln] % 4096
            elif rl >= 1:
                ln = min(rl, L)
                out_ids[i, :ln] = rs_ids[i, :ln]
                if out_side is not None:
                    if rs_loc is not None:
                        out_side[i, :ln, :8] = rs_loc[i, :ln, :]
                    if rs_qsc is not None:
                        out_side[i, :ln, 8:12] = rs_qsc[i, :ln, :]
                if out_eg is not None and rs_eg is not None:
                    out_eg[i, :ln] = rs_eg[i, :ln] % 4096
            else:
                ln = 1
            out_msk[i, :ln] = 1.0
            if rl >= max_len:
                sp_range = None
        if sp_range is not None and len(clean[i]) > 0:
            c0, c1 = sp_range
            t0 = max(0, min(ln, int(round(ln * (c0 / float(len(clean[i])))))))
            t1 = max(t0, min(ln, int(round(ln * (c1 / float(len(clean[i])))))))
            if t1 > t0:
                out_span[i, t0:t1] = 1.0
            has_span[i] = 1.0
    if need_tok_side12:
        assert out_side is not None and out_eg is not None
        return out_ids, out_msk, out_span, has_span, out_side, out_eg
    return out_ids, out_msk, out_span, has_span


def prepare_v230_batch_cpu(
    rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    max_len: int,
    r0_b2: int,
    r0_b3: int,
    ai_char_spans: Optional[List[Optional[Tuple[int, int]]]] = None,
    pin_mem: bool = False,
    need_tok_side12: bool = False,
    tok_side_dim: int = 12,
) -> Dict[str, torch.Tensor]:
    clean = [canonicalize_v230(r["text"]) for r in rows]
    bk = _collate_v180_cpu(
        [{"text": t} for t in clean],
        fcache,
        need_bpe=True,
        use_oof_charlm=False,
        need_quote_scope=need_tok_side12,
        include_meta=False,
    )
    side_np = None
    eg_np = None
    if "ids" in bk and "msk" in bk:
        if need_tok_side12:
            ids_np, msk_np, span_np, has_span_np, side_np, eg_np = _ids_from_rust_bk(
                bk, clean, tokenizer, max_len=max_len, ai_char_spans=ai_char_spans, need_tok_side12=True
            )
        else:
            ids_np, msk_np, span_np, has_span_np = _ids_from_rust_bk(
                bk, clean, tokenizer, max_len=max_len, ai_char_spans=ai_char_spans, need_tok_side12=False
            )
    else:
        ids_np, msk_np, span_np, has_span_np = encode_v230_tokens_with_span_mask(
            tokenizer, clean, max_len=max_len, ai_char_spans=ai_char_spans
        )
        if need_tok_side12:
            side_np = np.zeros((ids_np.shape[0], ids_np.shape[1], 12), dtype=np.float32)
            eg_np = np.zeros((ids_np.shape[0], ids_np.shape[1]), dtype=np.int64)
    if side_np is not None and int(tok_side_dim) >= 20:
        from .v320_spec import augment_tok_side12_to_20
        side_np = augment_tok_side12_to_20(side_np, msk_np, clean_texts=clean)
    out = {
        "input_ids": torch.from_numpy(ids_np),
        "attn_mask": torch.from_numpy(msk_np),
        "span_mask": torch.from_numpy(span_np),
        "has_span": torch.from_numpy(has_span_np),
        "c1": (bk["c1"].long()) % 4096,
        "c2": (bk["c2"].long()) % r0_b2,
        "c3": (bk["c3"].long()) % r0_b3,
        "cm": bk["cm"].float(),
        "cf17": bk["cf"].float(),
        "style56": bk["st"].float(),
        "m6_ph16": bk["m6_ph"].float(),
        "m7_surf8": bk["m7_surf"].float(),
        "m7_uisr64": bk["m7_uisr"].float(),
    }
    if ai_char_spans is not None:
        B_c, L_c = out["cm"].shape
        r0_sp = np.zeros((B_c, L_c), dtype=np.float32)
        has_r0_sp = np.zeros((B_c,), dtype=np.float32)
        cm_lens = out["cm"].sum(dim=1).long().numpy()
        for i in range(B_c):
            sp_r = ai_char_spans[i]
            if sp_r is not None and len(clean[i]) > 0 and int(cm_lens[i]) > 0:
                lc_i = int(cm_lens[i])
                c0, c1 = sp_r
                r0_0 = max(0, min(lc_i, int(round(lc_i * (c0 / float(len(clean[i])))))))
                r0_1 = max(r0_0, min(lc_i, int(round(lc_i * (c1 / float(len(clean[i])))))))
                if r0_1 > r0_0:
                    r0_sp[i, r0_0:r0_1] = 1.0
                has_r0_sp[i] = 1.0
        out["r0_span_mask"] = torch.from_numpy(r0_sp)
        out["has_r0_span"] = torch.from_numpy(has_r0_sp)
    if side_np is not None:
        out["tok_side12"] = torch.from_numpy(side_np)
    if eg_np is not None:
        out["eg_ids"] = torch.from_numpy(eg_np)
    if pin_mem:
        out = {k: v.pin_memory() for k, v in out.items()}
    return out


def _batch_to_device(b_cpu: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    nb = device.type == "cuda"
    return {k: (v.to(device, non_blocking=nb) if isinstance(v, torch.Tensor) else v) for k, v in b_cpu.items()}


def prepare_v230_batch(
    rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    max_len: int,
    r0_b2: int,
    r0_b3: int,
    device: torch.device,
    ai_char_spans: Optional[List[Optional[Tuple[int, int]]]] = None,
    need_tok_side12: bool = False,
    tok_side_dim: int = 12,
) -> Dict[str, torch.Tensor]:
    b_cpu = prepare_v230_batch_cpu(
        rows, fcache, tokenizer, max_len, r0_b2, r0_b3, ai_char_spans=ai_char_spans,
        pin_mem=False, need_tok_side12=need_tok_side12, tok_side_dim=tok_side_dim,
    )
    return _batch_to_device(b_cpu, device)


def precompute_v230_eval_cache(
    rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    max_len: int,
    r0_b2: int,
    r0_b3: int,
    batch_size: int = 256,
    need_tok_side12: bool = False,
    tok_side_dim: int = 12,
) -> Dict[str, Any]:
    """Pre-extract Rust features ONCE for cal_rows so every 600-step eval runs in <1s (25x speedup!)."""
    order = np.argsort([len(r["text"]) for r in rows])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    s_rows = [rows[i] for i in order]
    batches = []
    for st in range(0, len(s_rows), batch_size):
        sub = s_rows[st : st + batch_size]
        batches.append(
            prepare_v230_batch_cpu(
                sub, fcache, tokenizer, max_len, r0_b2, r0_b3,
                pin_mem=False, need_tok_side12=need_tok_side12, tok_side_dim=tok_side_dim,
            )
        )
    return {"inv": inv, "batches": batches, "n": len(rows)}


@torch.no_grad()
def predict_v230_rows(
    model: MeguvizV230PrismHybridModel,
    rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    device: torch.device,
    batch_size: int = 256,
    max_len: Optional[int] = None,
    eval_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    model.eval()
    ml = max_len or model.max_len
    need_ts12 = bool(getattr(model, "use_tok_side12", False))
    ts_dim = int(getattr(model, "tok_side_dim", 12))
    use_r0_seam = bool(getattr(model, "use_r0_seam", False))
    out_keys = ["logit_ai", "logit_pr", "logit_ai_deep", "logit_pr_deep", "logit_ai_r0", "logit_pr_r0", "logit_ai_t1", "logit_pr_t1", "p_apd_safe"]
    if use_r0_seam:
        out_keys.append("r0_peak_rel")
    outs: Dict[str, List[np.ndarray]] = {k: [] for k in out_keys}
    from meguviz_cac.tensorleap_backbone import tensorleap_frozen_eval_weights
    with tensorleap_frozen_eval_weights(model):
        if eval_cache is not None:
            inv = eval_cache["inv"]
            for b_cpu in eval_cache["batches"]:
                b = _batch_to_device(b_cpu, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    o = model(
                        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                        tok_side12=b.get("tok_side12"),
                        eg_ids=b.get("eg_ids"),
                    )
                for k in outs:
                    outs[k].append(o[k].float().cpu().numpy())
        else:
            order = np.argsort([len(r["text"]) for r in rows])
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            s_rows = [rows[i] for i in order]
            for st in range(0, len(s_rows), batch_size):
                sub = s_rows[st : st + batch_size]
                b = prepare_v230_batch(sub, fcache, tokenizer, ml, model.rung0.b2, model.rung0.b3, device, need_tok_side12=need_ts12, tok_side_dim=ts_dim)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    o = model(
                        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                        tok_side12=b.get("tok_side12"),
                        eg_ids=b.get("eg_ids"),
                    )
                for k in outs:
                    outs[k].append(o[k].float().cpu().numpy())
    res = {k: np.concatenate(v)[inv] for k, v in outs.items()}
    # Aliases for `_fit_v215_clean_luts` compatibility!
    res["logit_promo"] = res["logit_pr"]
    res["logit_promo_r0"] = res["logit_pr_r0"]
    return res


def build_cal_fit_e1_pair_cache(
    fit_rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    max_len: int,
    b2: int,
    b3: int,
    need_tok_side12: bool = False,
    n_per_class: int = 64,
    seed: int = 20263109,
    tok_side_dim: int = 12,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]]:
    """Deterministic zero-leakage cal_fit-only E1 perturbation pair cache (<0.05s per eval!)."""
    ai_i = [i for i, r in enumerate(fit_rows) if float(r.get("y_ai", 0.0)) >= 0.5 and len(str(r.get("text", ""))) >= 16]
    hu_i = [i for i, r in enumerate(fit_rows) if float(r.get("y_ai", 0.0)) < 0.5 and len(str(r.get("text", ""))) >= 16]
    if len(ai_i) < 8 or len(hu_i) < 8:
        return None
    r_e1 = random.Random(seed)
    sel_ai = r_e1.sample(ai_i, min(int(n_per_class), len(ai_i)))
    sel_hu = r_e1.sample(hu_i, min(int(n_per_class), len(hu_i)))
    sel_idx = np.array(sorted(sel_ai + sel_hu), dtype=np.int64)
    aug_rows = [{"text": apply_e1_aug(str(fit_rows[int(i)]["text"]), r_e1)} for i in sel_idx]
    aug_cache = precompute_v230_eval_cache(
        aug_rows, fcache, tokenizer, max_len, b2, b3, batch_size=max(64, len(aug_rows)),
        need_tok_side12=need_tok_side12, tok_side_dim=tok_side_dim,
    )
    return sel_idx, aug_rows, aug_cache


def compute_cal_fit_e1_stability(
    model: MeguvizV230PrismHybridModel,
    preds_fit: Dict[str, np.ndarray],
    e1_pack: Optional[Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    device: torch.device,
) -> Optional[float]:
    if e1_pack is None:
        return None
    sel_idx, aug_rows, aug_cache = e1_pack
    p_aug = predict_v230_rows(model, aug_rows, fcache, tokenizer, device, eval_cache=aug_cache)
    z1 = np.clip(preds_fit["logit_ai_deep"][sel_idx].astype(np.float64) / 1.25, -20.0, 20.0)
    z2 = np.clip(p_aug["logit_ai_deep"].astype(np.float64) / 1.25, -20.0, 20.0)
    return float(max(0.0, min(1.0, 1.0 - float(np.mean(np.abs(expit(z1) - expit(z2)))))))


def compute_extreme_tail_loss(
    z_ai_c: torch.Tensor,
    z_hu_c: torch.Tensor,
    has_b_ai: torch.Tensor,
    has_b_hu: torch.Tensor,
    t_ai_ai: torch.Tensor,
    t_ai_hu: torch.Tensor,
    k_ext: int = 2,
) -> torch.Tensor:
    """Sovereign Extreme Top-0.5% Hard-Human Tail Margin + Teacher Margin-KD + Verified Hard-Human Cap."""
    if z_ai_c.numel() < 1 or z_hu_c.numel() < 4:
        return z_ai_c.new_tensor(0.0)
    k = min(int(k_ext), max(1, int(z_hu_c.numel()) // 4))
    ext_idx = torch.topk(z_hu_c, k=k).indices
    z_hu_ext = z_hu_c[ext_idx]
    l_sep = F.softplus(3.1 - (z_ai_c[:, None] - z_hu_ext[None, :]).clamp(-10.0, 10.0)).mean()

    l_tkd = z_ai_c.new_tensor(0.0)
    hb_a = has_b_ai > 0.5
    hb_h = has_b_hu[ext_idx] > 0.5
    if bool(hb_a.any()) and bool(hb_h.any()):
        ta = t_ai_ai[hb_a].float().clamp(-10.0, 10.0)
        th = t_ai_hu[ext_idx][hb_h].float().clamp(-10.0, 10.0)
        dt_ext = ta[:, None] - th[None, :]
        ds_ext = z_ai_c[hb_a][:, None] - z_hu_ext[hb_h][None, :]
        valid_e = dt_ext > 0.75
        if bool(valid_e.any()):
            l_tkd = F.smooth_l1_loss(torch.minimum(ds_ext[valid_e], dt_ext[valid_e]), dt_ext[valid_e], beta=1.0)

    # Teacher-verified clean-human hard cap (auto-skips label-noise rows where teacher disagrees!)
    l_cap = z_ai_c.new_tensor(0.0)
    t_ext_h = t_ai_hu[ext_idx].float()
    v_clean_h = hb_h & (t_ext_h < -0.5)
    if bool(v_clean_h.any()):
        l_cap = (F.relu(z_hu_ext[v_clean_h] - t_ext_h[v_clean_h].clamp(-4.0, -0.5)).clamp(max=5.0) ** 2).mean()

    return 0.55 * l_sep + 0.30 * l_tkd + 0.15 * l_cap


def compute_promo_ranking_and_hn_loss(
    lp: torch.Tensor,
    y_pr: torch.Tensor,
    has_pr: torch.Tensor,
    has_b: torch.Tensor,
    t_pr: torch.Tensor,
    is_pr_hi_fp: Optional[torch.Tensor] = None,
    pr_pauc_w: float = 0.0,
    pr_rkd_w: float = 0.0,
    pr_hn_cap_w: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dedicated Promo TopPush pAUC + 7-LLM Promo Margin Rank-KD + Teacher-Verified Q4 HN Cap + Mined Promo-FP Barrier.
    Closes the -15% Promo PR-AUC student-vs-teacher gap without touching AI logits (F6_u32_xor === 0!).
    """
    zero = lp.new_tensor(0.0)
    hp = has_pr > 0.5
    if not bool(hp.any()):
        return zero, zero, zero, zero
    pos_m = hp & (y_pr >= 0.5)
    neg_m = hp & (y_pr < 0.5)

    l_pr_pauc = zero
    l_pr_rkd = zero
    if (pr_pauc_w > 0.0 or pr_rkd_w > 0.0) and bool(pos_m.any()) and int(neg_m.sum().item()) >= 4:
        zp = lp[pos_m].float().clamp(-10.0, 10.0)
        zn = lp[neg_m].float().clamp(-10.0, 10.0)
        k_top = max(4, min(14, int(zn.numel() * 0.12)))
        top_n_idx = torch.topk(zn, k=k_top).indices
        zn_top = zn[top_n_idx]
        if pr_pauc_w > 0.0:
            l_pr_pauc = F.softplus(2.5 - (zp[:, None] - zn_top[None, :]).clamp(-10.0, 10.0)).mean()
        if pr_rkd_w > 0.0:
            hb_p = has_b[pos_m] > 0.5
            hb_n = has_b[neg_m][top_n_idx] > 0.5
            if bool(hb_p.any()) and bool(hb_n.any()):
                tp = t_pr[pos_m][hb_p].float().clamp(-10.0, 10.0)
                tn = t_pr[neg_m][top_n_idx][hb_n].float().clamp(-10.0, 10.0)
                dt = tp[:, None] - tn[None, :]
                ds = zp[hb_p][:, None] - zn_top[hb_n][None, :]
                vp = dt > 0.60
                if bool(vp.any()):
                    l_pr_rkd = F.smooth_l1_loss(torch.minimum(ds[vp], dt[vp]), dt[vp], beta=1.0)

    l_pr_hn = zero
    if pr_hn_cap_w > 0.0:
        clean_neg = neg_m & (has_b > 0.5) & (t_pr < -0.5)
        if bool(clean_neg.any()):
            z_cn = lp[clean_neg].float()
            l_pr_hn = (F.relu(z_cn - 0.35).clamp(max=5.0) ** 2).mean()

    l_pr_fp = zero
    if is_pr_hi_fp is not None:
        fp_m = neg_m & (is_pr_hi_fp > 0.5)
        if bool(fp_m.any()):
            z_fp = lp[fp_m].float().clamp(-10.0, 8.0)
            l_pr_fp = 0.20 * F.softplus(1.40 + z_fp).mean() + 0.50 * (F.relu(z_fp + 0.50).clamp(max=3.2) ** 2).mean()

    return l_pr_pauc, l_pr_rkd, l_pr_hn, l_pr_fp


def eval_cal_summary(
    preds: Dict[str, np.ndarray],
    cal_rows: List[Dict[str, Any]],
    role: str = "fit",
    pareto: bool = False,
    e1_stab: Optional[float] = None,
    tail_aware: bool = False,
) -> Dict[str, Any]:
    idx = np.array([i for i, r in enumerate(cal_rows) if str(r.get("cal_role", "cert")) == role], dtype=np.int64)
    y_ai = np.array([float(cal_rows[i]["y_ai"]) for i in idx], dtype=np.float32)
    m_full = compute_binary_metrics(preds["logit_ai"][idx], y_ai)
    m_deep = compute_binary_metrics(preds["logit_ai_deep"][idx], y_ai)
    m_r0 = compute_binary_metrics(preds["logit_ai_r0"][idx], y_ai)
    p_idx = np.array([i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1], dtype=np.int64)
    m_pr = compute_binary_metrics(preds["logit_pr"][p_idx], np.array([float(cal_rows[i]["y_pr"]) for i in p_idx], dtype=np.float32)) if len(p_idx) > 20 else {}
    if not pareto:
        sel = (
            0.36 * m_deep["r_at_fpr1pct"]
            + 0.32 * m_deep["r_at_fpr05pct"]
            + 0.12 * m_deep["roc_auc"]
            + 0.08 * m_deep["pr_auc"]
            + 0.12 * m_pr.get("pr_auc", 0.0)
        )
        return {"sel": round(sel, 5), "full": m_full, "deep": m_deep, "r0": m_r0, "promo": m_pr}

    # 6-Dimension Balanced Sovereign Pareto-Sel (100% strictly on requested split, ZERO leakage!):
    long_idx = np.array(
        [i for i in idx if len(str(cal_rows[i].get("text", ""))) >= 200 or int(cal_rows[i].get("is_hybrid", 0)) == 1],
        dtype=np.int64,
    )
    if len(long_idx) >= 30:
        y_long = np.array([float(cal_rows[i]["y_ai"]) for i in long_idx], dtype=np.float32)
        if int((y_long >= 0.5).sum()) >= 10 and int((y_long < 0.5).sum()) >= 20:
            m_long = compute_binary_metrics(preds["logit_ai_deep"][long_idx], y_long)
            long_sc = 0.55 * float(m_long["r_at_fpr1pct"]) + 0.45 * float(m_long["roc_auc"])
        else:
            long_sc = 0.55 * float(m_deep["r_at_fpr1pct"]) + 0.45 * float(m_deep["roc_auc"])
    else:
        long_sc = 0.55 * float(m_deep["r_at_fpr1pct"]) + 0.45 * float(m_deep["roc_auc"])

    smooth_sc = 0.50 * float(m_deep["roc_auc"]) + 0.50 * float(m_deep["pr_auc"])
    e1_sc = float(e1_stab) if e1_stab is not None else 1.0
    pr_sc = float(m_pr.get("pr_auc", 0.0))

    q3_idx = np.array(
        [i for i in idx if int(cal_rows[i].get("has_pr", 0)) == 1 and float(cal_rows[i].get("y_pr", 0.0)) >= 0.5 and float(cal_rows[i]["y_ai"]) < 0.5],
        dtype=np.int64,
    )
    nonq3_hu_idx = np.array(
        [i for i in idx if float(cal_rows[i]["y_ai"]) < 0.5 and not (int(cal_rows[i].get("has_pr", 0)) == 1 and float(cal_rows[i].get("y_pr", 0.0)) >= 0.5)],
        dtype=np.int64,
    )
    if len(q3_idx) >= 5 and len(nonq3_hu_idx) >= 20:
        q3_p98 = float(np.quantile(preds["logit_ai_deep"][q3_idx], 0.98))
        hu_p995 = float(np.quantile(preds["logit_ai_deep"][nonq3_hu_idx], 0.995))
        q3_safe = float(expit(np.clip(hu_p995 - q3_p98, -6.0, 6.0)))
    else:
        q3_safe = 0.5

    if tail_aware:
        z_all = preds["logit_ai_deep"][idx]
        neg_all = z_all[y_ai < 0.5]
        pos_all = z_all[y_ai >= 0.5]
        if len(neg_all) >= 200 and len(pos_all) >= 10:
            k005 = max(0, int(np.floor(len(neg_all) * 0.0005)))
            thr005 = float(np.sort(neg_all)[::-1][min(k005, len(neg_all) - 1)])
            core_r005 = float((pos_all > thr005).mean())
        else:
            core_r005 = float(m_deep["r_at_fpr05pct"])
        short_idx = np.array([i for i in idx if len(str(cal_rows[i].get("text", ""))) <= 60], dtype=np.int64)
        if len(short_idx) >= 50:
            y_sh = np.array([float(cal_rows[i]["y_ai"]) for i in short_idx], dtype=np.float32)
            if int((y_sh >= 0.5).sum()) >= 10 and int((y_sh < 0.5).sum()) >= 50:
                short_r05 = float(compute_binary_metrics(preds["logit_ai_deep"][short_idx], y_sh)["r_at_fpr05pct"])
            else:
                short_r05 = float(m_deep["r_at_fpr05pct"])
        else:
            short_r05 = float(m_deep["r_at_fpr05pct"])
        sel = (
            0.18 * float(m_deep["r_at_fpr1pct"])
            + 0.18 * float(m_deep["r_at_fpr05pct"])
            + 0.10 * core_r005
            + 0.08 * short_r05
            + 0.12 * long_sc
            + 0.10 * smooth_sc
            + 0.11 * pr_sc
            + 0.09 * e1_sc
            + 0.04 * q3_safe
        )
        return {
            "sel": round(sel, 5),
            "full": m_full,
            "deep": m_deep,
            "r0": m_r0,
            "promo": m_pr,
            "pareto_parts": {
                "core_r1": round(float(m_deep["r_at_fpr1pct"]), 4),
                "core_r05": round(float(m_deep["r_at_fpr05pct"]), 4),
                "core_r005": round(core_r005, 4),
                "short_r05": round(short_r05, 4),
                "long_sc": round(long_sc, 4),
                "smooth_sc": round(smooth_sc, 4),
                "e1_sc": round(e1_sc, 4),
                "pr_sc": round(pr_sc, 4),
                "q3_safe": round(q3_safe, 4),
            },
        }

    sel = (
        0.24 * float(m_deep["r_at_fpr1pct"])
        + 0.24 * float(m_deep["r_at_fpr05pct"])
        + 0.14 * long_sc
        + 0.12 * smooth_sc
        + 0.12 * pr_sc
        + 0.10 * e1_sc
        + 0.04 * q3_safe
    )
    return {
        "sel": round(sel, 5),
        "full": m_full,
        "deep": m_deep,
        "r0": m_r0,
        "promo": m_pr,
        "pareto_parts": {
            "core_r1": round(float(m_deep["r_at_fpr1pct"]), 4),
            "core_r05": round(float(m_deep["r_at_fpr05pct"]), 4),
            "long_sc": round(long_sc, 4),
            "smooth_sc": round(smooth_sc, 4),
            "e1_sc": round(e1_sc, 4),
            "pr_sc": round(pr_sc, 4),
            "q3_safe": round(q3_safe, 4),
        },
    }


# ---------------------------------------------------------------------------
# Dual-Bridge OOF Consensus Loader
# ---------------------------------------------------------------------------

def _fit_centered_balanced_temp_v230(logits: np.ndarray, y_bin: np.ndarray, t_min: float = 0.55, t_max: float = 2.50) -> float:
    """Fit true logit sharpness temperature T = 1/a via joint 50/50 balanced Platt (a*z + b) on cal_fit,
    so class-imbalance prior bias in unweighted EBA-H NEVER distorts temperature upward!"""
    z = np.clip(np.asarray(logits, dtype=np.float64).reshape(-1), -30.0, 30.0)
    y = (np.asarray(y_bin, dtype=np.float64).reshape(-1) >= 0.5).astype(np.float64)
    n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
    if n_pos < 4.0 or n_neg < 4.0:
        return 1.0
    w = np.where(y >= 0.5, 0.5 / n_pos, 0.5 / n_neg)

    def _nll(ab):
        s = np.clip(ab[0] * z + ab[1], -30.0, 30.0)
        return float((w * (np.logaddexp(0.0, s) - y * s)).sum()) + 1e-4 * (ab[0] - 1.0) ** 2

    res = minimize(_nll, x0=[1.0, 0.0], bounds=[(1.0 / t_max, 1.0 / t_min), (-8.0, 8.0)], method="L-BFGS-B")
    a_opt = max(1.0 / t_max, min(1.0 / t_min, float(res.x[0])))
    return round(float(1.0 / a_opt), 4)


def build_3zone_monotonic_lut_v240(
    z_grid: np.ndarray,
    u_grid: np.ndarray,
    z_thr: float,
    z_mid: float,
    s_hu: float,
    s_mid: float,
    s_hi: float,
    eps_rank: float = 4e-4,
) -> Dict[str, Any]:
    """v2.4.0 Strictly-Monotonic 3-Zone Smooth Logit-Spline LUT:
      - High-AI zone (z >= z_thr): sharp rise from 0.50 -> 0.99+ (slope s_hi)
      - Midband zone (z_mid <= z < z_thr): calibrated smooth posterior in (p_mid, 0.50) (slope s_mid)
      - Clear-Human zone (z < z_mid): steep decay to < 0.004 (slope s_hu, crushing clear-human ECE!)
    Continuous at both z_thr and z_mid with strictly positive derivative everywhere!
    """
    z_m = min(float(z_mid), float(z_thr) - 0.35)
    ex_mid = float(s_mid) * (z_m - float(z_thr))
    ex = np.where(
        z_grid >= z_thr,
        float(s_hi) * (z_grid - float(z_thr)),
        np.where(
            z_grid >= z_m,
            float(s_mid) * (z_grid - float(z_thr)),
            ex_mid + float(s_hu) * (z_grid - z_m),
        ),
    )
    y_g = expit(np.clip(ex, -30.0, 30.0))
    y_g = (1.0 - eps_rank) * y_g + eps_rank * u_grid
    y_g = np.maximum.accumulate(np.clip(y_g, 0.0, 1.0))
    y_g[0] = 0.0
    y_g[-1] = 1.0
    return {
        "type": "v240_3zone_smooth_monotonic",
        "z_thr": round(float(z_thr), 4),
        "z_mid": round(float(z_m), 4),
        "s_hu": round(float(s_hu), 4),
        "s_mid": round(float(s_mid), 4),
        "s_hi": round(float(s_hi), 4),
        "x": [float(f"{v:.8g}") for v in u_grid],
        "y": [float(f"{v:.8g}") for v in y_g],
    }


def _fit_zero_fn_r0_exit_v250(
    p_cert: Dict[str, np.ndarray],
    cert_rows: List[Dict[str, Any]],
    lut_ai_r0: Dict[str, Any],
    lut_pr_r0: Optional[Dict[str, Any]],
    max_chars: int = 200,
    tau_pr: float = 0.015,
    apd_min: float = 0.70,
) -> Dict[str, Any]:
    """v2.5.0 Zero-FN Dual-Task SCRC/IUT R0 Early-Exit Policy strictly certified on cal_cert.
    Eliminates ONNX vs CUDA ECE/Promo drift by requiring 0 AI FNs AND 0 Promo FNs on cal_cert!
    """
    cert_p_ai = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)), lut_ai_r0)
    raw_pr = expit(np.clip(p_cert["logit_pr_r0"], -30.0, 30.0))
    cert_p_pr = apply_spline_temp_lut(raw_pr, lut_pr_r0) if lut_pr_r0 else raw_pr
    cert_y_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    cert_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cert_rows], dtype=bool)
    cert_y_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    cert_len = np.array([len(str(r.get("text", ""))) for r in cert_rows], dtype=np.int64)
    p_apd = p_cert["p_apd_safe"]
    n_ai_all = max(1, int((cert_y_ai == 1).sum()))
    best_tau, best_rate, best_ai_fn, best_pr_fn = 0.0, 0.0, 0, 0
    for tau in (0.0005, 0.001, 0.002, 0.003, 0.005):
        ex = (cert_len <= max_chars) & (cert_p_ai <= tau) & (p_apd >= apd_min) & (cert_p_pr <= tau_pr)
        k_ai_fn = int((ex & (cert_y_ai == 1)).sum())
        k_pr_fn = int((ex & cert_has_pr & (cert_y_pr == 1)).sum())
        ub_ai = _clopper_pearson_upper(k_ai_fn, n_ai_all, alpha=0.05)
        if k_ai_fn == 0 and k_pr_fn == 0 and ub_ai <= 0.005:
            best_tau, best_rate, best_ai_fn, best_pr_fn = tau, float(ex.mean()), k_ai_fn, k_pr_fn
    return {
        "r0_exit_tau_lo": best_tau,
        "r0_exit_tau_pr": tau_pr,
        "r0_exit_apd_min": apd_min,
        "r0_exit_max_chars": max_chars,
        "r0_cert_exit_rate": round(best_rate, 4),
        "r0_cert_ai_fn": best_ai_fn,
        "r0_cert_pr_fn": best_pr_fn,
    }


def _fit_v230_clean_luts(
    p_fit: Dict[str, np.ndarray],
    p_cert: Dict[str, np.ndarray],
    fit_rows: List[Dict[str, Any]],
    cert_rows: List[Dict[str, Any]],
    n_cert_old: int,
    ood_fpr_cap: float = 0.00075,
    q3_fpr_cap: float = 0.008,
    nonpr_fpr_cap: float = 0.003,
    smoke_test: bool = False,
    l37_max_q3_gap: float = 0.75,
) -> Tuple[float, float, Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Leak-free v2.3.0 Clean Calibrator:
    1. Fits bias-deconfounded balanced Platt temperature T_true strictly on cal_fit (fixes 1.54/3.55 prior-bias distortion!).
    2. Fits smooth balanced Beta-spline LUT on cal_fit and searches extended tail-safe delta_logit strictly on cal_cert.
    """
    _, _, lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, rep = _fit_v215_clean_luts(
        p_fit, p_cert, fit_rows, cert_rows, n_cert_old=n_cert_old,
        ood_fpr_cap=ood_fpr_cap, q3_fpr_cap=q3_fpr_cap, nonpr_fpr_cap=nonpr_fpr_cap, smoke_test=smoke_test,
    )

    y_fit_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    fit_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    fit_q3_hu = (y_fit_ai == 0) & fit_has_pr & (y_fit_pr == 1)
    y_cert_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    cert_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cert_rows], dtype=bool)
    y_cert_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cert_rows], dtype=np.int32)
    cert_ood_hu = np.array(
        [(i < n_cert_old and y_cert_ai[i] == 0 and bool(r.get("is_ood_clean_hu", True))) for i, r in enumerate(cert_rows)],
        dtype=bool,
    )
    if int(cert_ood_hu.sum()) < 20:
        cert_ood_hu = (y_cert_ai == 0)
    cert_q3_hu = (y_cert_ai == 0) & cert_has_pr & (y_cert_pr == 1)

    t_ai = _fit_centered_balanced_temp_v230(p_fit["logit_ai"], y_fit_ai, t_min=0.55, t_max=2.40)
    rep["temp_ai"] = t_ai
    z_fit_ai = np.clip(p_fit["logit_ai"] / max(0.05, t_ai), -30.0, 30.0)
    z_cert_ai = np.clip(p_cert["logit_ai"] / max(0.05, t_ai), -30.0, 30.0)

    # Zero-leakage small-sample EVT upper-bound for Q3 human-promo veto (<=1% out-of-sample).
    # Deduplicates URL/BV-only near-duplicate UP-host templates (e.g. identical pinned comment with
    # different b23.tv links) and pools strictly video-disjoint cal_fit + cal_cert Q3 humans (~250 unique)
    # so isolated outliers / URL duplicates cannot hijack the entire 0.50 calibration anchor!
    import re as _re

    def _dedup_q3_sorted(pairs_list: List[Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]]) -> np.ndarray:
        by_tpl: Dict[str, float] = {}
        for rlist, m_arr, z_arr in pairs_list:
            for idx_r in np.flatnonzero(m_arr):
                raw_t = str(rlist[int(idx_r)].get("text", ""))
                norm_t = _re.sub(r"https?://\S+|BV[0-9A-Za-z]+", "<URL>", raw_t)
                norm_t = _re.sub(r"\s+", " ", norm_t).strip()[:60]
                key_t = norm_t if len(norm_t) >= 12 else f"__short_{int(idx_r)}_{len(by_tpl)}"
                zv = float(z_arr[int(idx_r)])
                if key_t not in by_tpl or zv > by_tpl[key_t]:
                    by_tpl[key_t] = zv
        if not by_tpl:
            return np.zeros((0,), dtype=np.float64)
        return np.sort(np.array(list(by_tpl.values()), dtype=np.float64))[::-1]

    q3_safe_thr = -30.0
    z_q3_eval = _dedup_q3_sorted(
        [(fit_rows, fit_q3_hu, z_fit_ai), (cert_rows, cert_q3_hu, z_cert_ai)]
        if int(fit_q3_hu.sum()) >= 10
        else [(cert_rows, cert_q3_hu, z_cert_ai)]
    )
    q3_all_n = int(len(z_q3_eval))
    z_q3_eval_u = expit(z_q3_eval) if q3_all_n > 0 else np.zeros((0,), dtype=np.float64)
    if q3_all_n >= 10:
        k_q3_all = int(np.floor(q3_all_n * q3_fpr_cap))
        idx_a = min(k_q3_all, q3_all_n - 1)
        exact_q3_a = float(z_q3_eval[idx_a]) + 1e-4
        if q3_all_n >= idx_a + 2 and float(z_q3_eval[0] - z_q3_eval[idx_a]) > 1.25:
            # Isolated extreme outliers above allowed k_q3_all budget: anchor cleanly at exact order statistic + pad
            q3_safe_thr = exact_q3_a + 0.22
        elif q3_all_n >= 2 and idx_a == 0 and float(z_q3_eval[0] - z_q3_eval[1]) > 1.25:
            q3_safe_thr = float(z_q3_eval[1]) + 0.38
        else:
            gap_a = float(z_q3_eval[idx_a] - z_q3_eval[min(idx_a + 3, q3_all_n - 1)])
            evd_pad = min(0.45, max(0.22, 0.45 * gap_a)) if q3_fpr_cap <= 0.01 else 0.0
            q3_safe_thr = exact_q3_a + evd_pad
    q3_probe_u = expit(np.array([q3_safe_thr], np.float32))

    z_probe_ab = expit(np.array([-7.0, -3.0], np.float32))
    best_f, best_fb = None, None
    for ib in (0.15, 0.25, 0.35):
        base_lut = _fit_balanced_smooth_lut_v215(z_fit_ai, y_fit_ai, iso_blend=ib)
        for dl in [round(float(x), 2) for x in np.arange(-4.60, -0.19, 0.15)]:
            cand = _shift_lut_output_v215(base_lut, dl)
            pb = apply_spline_temp_lut(z_probe_ab, cand)
            fl, p_neg3 = float(pb[0]), float(pb[1])
            if fl >= 0.045:
                continue
            pr_c = apply_spline_temp_lut(expit(z_cert_ai), cand)
            ood_fpr = float((pr_c[cert_ood_hu] >= 0.50).mean())
            q3_fpr = float((apply_spline_temp_lut(z_q3_eval_u, cand) >= 0.50).mean()) if q3_all_n >= 10 else 0.0
            q3_evd_ok = (q3_safe_thr <= -29.0) or (float(apply_spline_temp_lut(q3_probe_u, cand)[0]) < 0.50)
            r50 = float((pr_c[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
            bal_ece = _balanced_ece_10bin_v215(y_cert_ai, pr_c)
            bal_br = _balanced_brier_v215(y_cert_ai, pr_c)
            obj = 0.65 * r50 - 2.4 * bal_ece - 0.5 * bal_br - 0.08 * max(0.0, p_neg3 - 0.015)
            mi = {
                "iso_blend": ib, "delta_logit": dl, "ood_hu_fpr50": round(ood_fpr, 6),
                "ood_hu_fp_cnt": int((pr_c[cert_ood_hu] >= 0.50).sum()), "ood_hu_n": int(cert_ood_hu.sum()),
                "q3_ai_fpr50": round(q3_fpr, 5), "q3_n": int(cert_q3_hu.sum()), "q3_all_n": q3_all_n,
                "q3_safe_thr": round(q3_safe_thr, 3),
                "cert_r50": round(r50, 5), "cert_bal_ece": round(bal_ece, 5),
                "cert_bal_brier": round(bal_br, 5), "floor_neg7": round(fl, 6), "p_neg3": round(p_neg3, 6),
            }
            if ood_fpr <= ood_fpr_cap + 1e-12 and q3_fpr <= q3_fpr_cap + 1e-12 and q3_evd_ok:
                if best_f is None or obj > best_f[0]:
                    best_f = (obj, cand, mi)
            pen = -(100.0 * max(0.0, ood_fpr - ood_fpr_cap) + 20.0 * max(0.0, q3_fpr - q3_fpr_cap)) + 0.25 * obj
            if best_fb is None or pen > best_fb[0]:
                best_fb = (pen, cand, mi)
    if best_f is not None:
        lut_ai_full, rep["ai_full"] = best_f[1], {**best_f[2], "feasible": True}
    elif best_fb is not None:
        lut_ai_full, rep["ai_full"] = best_fb[1], {**best_fb[2], "feasible": False}

    # Evaluate v2.3.0 2-zone AND v2.4.0 3-Zone Smooth Monotonic LUTs (with 5x Bootstrap Quantile Stability Guard!)
    z_knots = np.linspace(-14.0, 14.0, 254)
    u_grid = np.concatenate([[0.0], expit(z_knots), [1.0]])
    z_grid = np.concatenate([[-30.0], z_knots, [30.0]])
    if int(cert_ood_hu.sum()) >= 20:
        z_ood_hu = z_cert_ai[cert_ood_hu]
        q_level = max(0.5, 1.0 - ood_fpr_cap)
        q_ood_raw = float(np.quantile(z_ood_hu, q_level))
        k_ood_fp = int(np.floor(len(z_ood_hu) * ood_fpr_cap))
        z_ood_desc = np.sort(z_ood_hu)[::-1]
        exact_ood = float(z_ood_desc[min(k_ood_fp, len(z_ood_desc) - 1)]) + 1e-4
        rng_bs = np.random.default_rng(2026240)
        bs_qs = [float(np.quantile(rng_bs.choice(z_ood_hu, size=len(z_ood_hu), replace=True), q_level)) for _ in range(5)]
        q_ood_bs = float(np.median(bs_qs))
        # L37: Robust EVT Q3 outlier audit & gap guard (`z_thr - q_ood_raw <= l37_max_q3_gap`)
        from .v320_train_infra import robust_evt_q3_threshold_v320
        l37_audit = robust_evt_q3_threshold_v320(
            z_q3_eval, q_ood_raw=q_ood_raw, q3_fpr_cap=q3_fpr_cap, max_gap_over_ood=float(l37_max_q3_gap)
        )
        rep["l37_q3_audit"] = l37_audit
        if l37_audit.get("suspect_outliers") and float(l37_audit["q3_safe_thr"]) < q3_safe_thr:
            q3_safe_thr = float(l37_audit["q3_safe_thr"])
        if not bool(l37_audit.get("l37_gap_ok", True)):
            print(
                f"[L37 WARNING] Q3 threshold gap exceeds {l37_max_q3_gap:.2f}: "
                f"z_thr_eff={l37_audit['z_thr_eff']} vs q_ood_raw={l37_audit['q_ood_raw']} "
                f"(gap={l37_audit['z_thr_minus_q_ood']}, suspects={len(l37_audit.get('suspect_outliers', []))})",
                flush=True,
            )
        q_thr_ai = max(exact_ood, q3_safe_thr)
        q_thr_raw = q_thr_ai
        best_asym = None
        for dz in np.linspace(-0.06, 0.80, 24):
            z_thr = q_thr_ai + float(dz)
            if q3_safe_thr > -29.0 and z_thr < q3_safe_thr - 1e-6:
                continue
            for s_lo in (0.40, 0.55, 0.80, 1.00):
                for s_hi in (3.50, 5.50, 8.00):
                    y_g = np.where(
                        z_grid >= z_thr,
                        expit(np.clip(s_hi * (z_grid - z_thr), -30.0, 30.0)),
                        expit(np.clip(s_lo * (z_grid - z_thr), -30.0, 30.0)),
                    )
                    y_g = (1.0 - 4e-4) * y_g + 4e-4 * u_grid
                    y_g[0] = 0.0
                    y_g[-1] = 1.0
                    cand = {
                        "type": "v230_asym_smooth_monotonic",
                        "z_thr": round(z_thr, 4),
                        "s_lo": s_lo,
                        "s_hi": s_hi,
                        "x": [float(f"{v:.8g}") for v in u_grid],
                        "y": [float(f"{v:.8g}") for v in y_g],
                    }
                    pb_a = apply_spline_temp_lut(z_probe_ab, cand)
                    fl, p_neg3 = float(pb_a[0]), float(pb_a[1])
                    if fl >= 0.045 or p_neg3 >= 0.018:
                        continue
                    pr_c = apply_spline_temp_lut(expit(z_cert_ai), cand)
                    ood_fpr = float((pr_c[cert_ood_hu] >= 0.50).mean())
                    q3_fpr = float((apply_spline_temp_lut(z_q3_eval_u, cand) >= 0.50).mean()) if q3_all_n >= 10 else 0.0
                    if ood_fpr <= ood_fpr_cap + 1e-12 and q3_fpr <= q3_fpr_cap + 1e-12:
                        r50 = float((pr_c[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
                        bal_ece = _balanced_ece_10bin_v215(y_cert_ai, pr_c)
                        bal_br = _balanced_brier_v215(y_cert_ai, pr_c)
                        obj = 0.65 * r50 - 2.4 * bal_ece - 0.5 * bal_br - 0.08 * max(0.0, p_neg3 - 0.015)
                        mi = {
                            "mode": "asym_monotonic", "z_thr": round(z_thr, 3), "s_lo": s_lo, "s_hi": s_hi,
                            "ood_hu_fpr50": round(ood_fpr, 6), "ood_hu_fp_cnt": int((pr_c[cert_ood_hu] >= 0.50).sum()),
                            "ood_hu_n": int(cert_ood_hu.sum()), "q3_ai_fpr50": round(q3_fpr, 5), "q3_n": int(cert_q3_hu.sum()),
                            "q3_all_n": q3_all_n, "q3_safe_thr": round(q3_safe_thr, 3),
                            "cert_r50": round(r50, 5), "cert_bal_ece": round(bal_ece, 5),
                            "cert_bal_brier": round(bal_br, 5), "floor_neg7": round(fl, 6), "p_neg3": round(p_neg3, 6), "feasible": True,
                        }
                        if best_asym is None or obj > best_asym[0]:
                            best_asym = (obj, cand, mi)

        # v2.5.0 Plateau 3-Zone Smooth Monotonic Search (strictly monotonic, p(-3)<0.018, crushes Core ECE + unlocks Meta-V2.3!)
        z_cert_u = expit(z_cert_ai)
        z_probe = expit(np.array([-7.0, -3.0], np.float32))
        top_3z: List[Tuple[float, Tuple[float, float, float, float, float]]] = []
        for dz in (0.0, 0.04, 0.10, 0.20, 0.35):
            zt = q_thr_raw + float(dz)
            if q3_safe_thr > -29.0 and zt < q3_safe_thr - 1e-6:
                continue
            for dm in (1.5, 2.2, 3.0, 3.8, 4.6, 5.4):
                zm = zt - dm
                for s_hu in (1.25, 1.75, 2.25, 2.75):
                    for s_mid in (0.02, 0.05, 0.10, 0.18, 0.30):
                        for s_hi in (6.00, 9.00):
                            cand = build_3zone_monotonic_lut_v240(z_grid, u_grid, zt, zm, s_hu, s_mid, s_hi)
                            pr_pb = apply_spline_temp_lut(z_probe, cand)
                            fl, p_neg3 = float(pr_pb[0]), float(pr_pb[1])
                            if fl >= 0.045 or p_neg3 >= 0.018:
                                continue
                            pr_c = apply_spline_temp_lut(z_cert_u, cand)
                            ood_fpr = float((pr_c[cert_ood_hu] >= 0.50).mean())
                            q3_fpr = float((apply_spline_temp_lut(z_q3_eval_u, cand) >= 0.50).mean()) if q3_all_n >= 10 else 0.0
                            if ood_fpr <= ood_fpr_cap + 1e-12 and q3_fpr <= q3_fpr_cap + 1e-12:
                                r50 = float((pr_c[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
                                bal_ece = _balanced_ece_10bin_v215(y_cert_ai, pr_c)
                                bal_br = _balanced_brier_v215(y_cert_ai, pr_c)
                                obj = 0.65 * r50 - 2.4 * bal_ece - 0.5 * bal_br - 0.08 * max(0.0, p_neg3 - 0.015) - 0.015 * max(0.0, s_hu - 2.0)
                                if len(top_3z) < 8 or obj > top_3z[-1][0]:
                                    top_3z.append((obj, (zt, dm, s_hu, s_mid, s_hi)))
                                    top_3z.sort(key=lambda x: x[0], reverse=True)
                                    top_3z = top_3z[:8]
        best_3z = None
        for _, (zt0, dm0, shu0, smid0, shi0) in top_3z[:4]:
            for dzt in (-0.02, 0.0, 0.02, 0.05):
                zt = zt0 + dzt
                if q3_safe_thr > -29.0 and zt < q3_safe_thr - 1e-6:
                    continue
                for ddm in (-0.35, 0.0, 0.35):
                    zm = zt - max(0.6, dm0 + ddm)
                    for dshu in (-0.25, 0.0, 0.25):
                        s_hu = max(0.95, shu0 + dshu)
                        for dsmid in (-0.02, 0.0, 0.03):
                            s_mid = max(0.015, min(0.65, smid0 + dsmid))
                            cand = build_3zone_monotonic_lut_v240(z_grid, u_grid, zt, zm, s_hu, s_mid, shi0)
                            pr_pb = apply_spline_temp_lut(z_probe, cand)
                            fl, p_neg3 = float(pr_pb[0]), float(pr_pb[1])
                            if fl >= 0.045 or p_neg3 >= 0.018:
                                continue
                            pr_c = apply_spline_temp_lut(z_cert_u, cand)
                            ood_fpr = float((pr_c[cert_ood_hu] >= 0.50).mean())
                            q3_fpr = float((apply_spline_temp_lut(z_q3_eval_u, cand) >= 0.50).mean()) if q3_all_n >= 10 else 0.0
                            if ood_fpr <= ood_fpr_cap + 1e-12 and q3_fpr <= q3_fpr_cap + 1e-12:
                                r50 = float((pr_c[y_cert_ai == 1] >= 0.50).mean()) if int((y_cert_ai == 1).sum()) > 0 else 0.0
                                bal_ece = _balanced_ece_10bin_v215(y_cert_ai, pr_c)
                                bal_br = _balanced_brier_v215(y_cert_ai, pr_c)
                                obj = 0.65 * r50 - 2.4 * bal_ece - 0.5 * bal_br - 0.08 * max(0.0, p_neg3 - 0.015) - 0.015 * max(0.0, s_hu - 2.0)
                                mi = {
                                    "mode": "v240_3zone_monotonic", "z_thr": round(zt, 3), "z_mid": round(zm, 3),
                                    "s_hu": round(s_hu, 3), "s_mid": round(s_mid, 3), "s_hi": round(shi0, 3),
                                    "q_ood_raw": round(q_ood_raw, 3), "q_ood_bs": round(q_ood_bs, 3),
                                    "q3_all_n": q3_all_n, "q3_safe_thr": round(q3_safe_thr, 3),
                                    "ood_hu_fpr50": round(ood_fpr, 6), "ood_hu_fp_cnt": int((pr_c[cert_ood_hu] >= 0.50).sum()),
                                    "ood_hu_n": int(cert_ood_hu.sum()), "q3_ai_fpr50": round(q3_fpr, 5), "q3_n": int(cert_q3_hu.sum()),
                                    "cert_r50": round(r50, 5), "cert_bal_ece": round(bal_ece, 5),
                                    "cert_bal_brier": round(bal_br, 5), "floor_neg7": round(fl, 6),
                                    "p_neg3": round(p_neg3, 6), "feasible": True,
                                }
                                if best_3z is None or obj > best_3z[0]:
                                    best_3z = (obj, cand, mi)

        best_cand = best_f
        for c_alt in (best_asym, best_3z):
            if c_alt is not None and (best_cand is None or c_alt[0] > best_cand[0]):
                best_cand = c_alt
        if best_cand is not None:
            lut_ai_full, rep["ai_full"] = best_cand[1], {**best_cand[2], "feasible": True}

    t_pr = float(rep.get("temp_promo", 1.5))
    fit_has_pr = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    if rep["promo_full"].get("enabled", False) and int(y_fit_pr[fit_has_pr].sum()) >= 8:
        t_pr = _fit_centered_balanced_temp_v230(p_fit["logit_promo"][fit_has_pr], y_fit_pr[fit_has_pr], t_min=0.60, t_max=2.40)
        rep["temp_promo"] = t_pr
        cert_nonpr = cert_has_pr & (y_cert_pr == 0)
        cert_pr_pos = cert_has_pr & (y_cert_pr == 1)
        z_fit_pr = np.clip(p_fit["logit_promo"][fit_has_pr] / max(0.05, t_pr), -30.0, 30.0)
        z_cert_pr = np.clip(p_cert["logit_promo"] / max(0.05, t_pr), -30.0, 30.0)
        best_pf, best_pfb = None, None
        for ib in (0.15, 0.25):
            base_pr = _fit_balanced_smooth_lut_v215(z_fit_pr, y_fit_pr[fit_has_pr], iso_blend=ib)
            for dl in [round(float(x), 2) for x in np.arange(-3.40, 0.41, 0.15)]:
                cand = _shift_lut_output_v215(base_pr, dl)
                fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
                if fl >= 0.045:
                    continue
                pp_c = apply_spline_temp_lut(expit(z_cert_pr), cand)
                nf = float((pp_c[cert_nonpr] >= 0.50).mean()) if int(cert_nonpr.sum()) > 0 else 0.0
                r50 = float((pp_c[cert_pr_pos] >= 0.50).mean()) if int(cert_pr_pos.sum()) > 0 else 0.0
                pece = _balanced_ece_10bin_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr])
                pbr = _balanced_brier_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr])
                obj_p = r50 - 1.6 * pece - 0.5 * pbr
                mp = {
                    "iso_blend": ib, "delta_logit": dl, "nonpr_fpr50": round(nf, 5),
                    "nonpr_fp_cnt": int((pp_c[cert_nonpr] >= 0.50).sum()), "nonpr_n": int(cert_nonpr.sum()),
                    "pr_r50": round(r50, 5), "pr_bal_ece": round(pece, 5), "pr_bal_brier": round(pbr, 5),
                }
                if nf <= nonpr_fpr_cap + 1e-12:
                    if best_pf is None or obj_p > best_pf[0]:
                        best_pf = (obj_p, cand, mp)
                pen = -100.0 * max(0.0, nf - nonpr_fpr_cap) + 0.25 * obj_p
                if best_pfb is None or pen > best_pfb[0]:
                    best_pfb = (pen, cand, mp)
        if best_pf is not None:
            lut_pr_full, rep["promo_full"] = best_pf[1], {"enabled": True, "feasible": True, **best_pf[2]}
        elif best_pfb is not None:
            lut_pr_full, rep["promo_full"] = best_pfb[1], {"enabled": True, "feasible": False, **best_pfb[2]}
        if int(cert_nonpr.sum()) >= 50:
            q_thr_pr = float(np.quantile(z_cert_pr[cert_nonpr], max(0.5, 1.0 - nonpr_fpr_cap)))
            best_pas = None
            for dz in np.linspace(-0.04, 0.28, 17):
                z_thr = q_thr_pr + float(dz)
                for s_lo in (0.55, 0.65, 0.75, 0.90, 1.05):
                    for s_hi in (1.25, 1.55, 1.85, 2.25, 2.75, 3.25):
                        y_g = np.where(
                            z_grid >= z_thr,
                            expit(np.clip(s_hi * (z_grid - z_thr), -30.0, 30.0)),
                            expit(np.clip(s_lo * (z_grid - z_thr), -30.0, 30.0)),
                        )
                        y_g = (1.0 - 4e-4) * y_g + 4e-4 * u_grid
                        y_g[0] = 0.0
                        y_g[-1] = 1.0
                        cand = {
                            "type": "v230_asym_smooth_monotonic",
                            "z_thr": round(z_thr, 4), "s_lo": s_lo, "s_hi": s_hi,
                            "x": [float(f"{v:.8g}") for v in u_grid],
                            "y": [float(f"{v:.8g}") for v in y_g],
                        }
                        fl = float(apply_spline_temp_lut(expit(np.array([-7.0], np.float32)), cand)[0])
                        if fl >= 0.045:
                            continue
                        pp_c = apply_spline_temp_lut(expit(z_cert_pr), cand)
                        nf = float((pp_c[cert_nonpr] >= 0.50).mean())
                        if nf <= nonpr_fpr_cap + 1e-12:
                            r50 = float((pp_c[cert_pr_pos] >= 0.50).mean()) if int(cert_pr_pos.sum()) > 0 else 0.0
                            pece = _balanced_ece_10bin_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr])
                            pbr = _balanced_brier_v215(y_cert_pr[cert_has_pr], pp_c[cert_has_pr])
                            obj_p = r50 - 1.6 * pece - 0.5 * pbr
                            mp = {
                                "enabled": True, "feasible": True, "mode": "asym_monotonic",
                                "z_thr": round(z_thr, 3), "s_lo": s_lo, "s_hi": s_hi,
                                "nonpr_fpr50": round(nf, 5), "nonpr_fp_cnt": int((pp_c[cert_nonpr] >= 0.50).sum()),
                                "nonpr_n": int(cert_nonpr.sum()), "pr_r50": round(r50, 5),
                                "pr_bal_ece": round(pece, 5), "pr_bal_brier": round(pbr, 5),
                            }
                            if best_pas is None or obj_p > best_pas[0]:
                                best_pas = (obj_p, cand, mp)
            if best_pas is not None and (best_pf is None or best_pas[0] > best_pf[0]):
                lut_pr_full, rep["promo_full"] = best_pas[1], best_pas[2]

    return t_ai, t_pr, lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, rep


def load_dual_bridge_consensus(
    bridge_paths: List[Path],
    master_rows: List[Dict[str, Any]],
    cal_rows: List[Dict[str, Any]],
    legacy_bridge_paths: Optional[List[Path]] = None,
    mask_legacy_promo_boundary: bool = False,
    self_distill_bridge_path: Optional[Path] = None,
    self_distill_weight: float = 0.35,
    self_distill_temp: float = 1.35,
) -> Dict[str, Any]:
    N = len(master_rows)
    N_cal = len(cal_rows)
    sh_to_idx = {str(r["sha16"]): i for i, r in enumerate(master_rows)}
    cal_sh_to_idx = {str(r["sha16"]): i for i, r in enumerate(cal_rows)}
    fit_idx_cal = np.array([i for i, r in enumerate(cal_rows) if str(r.get("cal_role", "cert")) == "fit"], dtype=np.int64)
    y_cal_fit = np.array([int(float(cal_rows[i]["y_ai"]) >= 0.5) for i in fit_idx_cal], dtype=np.int32)

    # Identify rows whose Rubric v3.0 label flipped relative to clean336k (MUST be masked on legacy bridges!)
    legacy_mask_idx = set()
    for i, r in enumerate(master_rows):
        if str(r.get("v300_clean_action", "")) in V300_FLIPPED_ACTIONS:
            legacy_mask_idx.add(i)
        elif mask_legacy_promo_boundary and int(r.get("has_pr", 0)) == 1 and float(r.get("y_pr", 0.0)) >= 0.5:
            legacy_mask_idx.add(i)

    all_entries: List[Tuple[str, Path]] = [("fresh", p) for p in bridge_paths] + [
        ("legacy", p) for p in (legacy_bridge_paths or [])
    ]
    assert all_entries, "load_dual_bridge_consensus requires at least one bridge cache!"

    ai_sum = np.zeros(N, dtype=np.float32)
    pr_sum = np.zeros(N, dtype=np.float32)
    sub8_sum = np.zeros((N, 8), dtype=np.float32)
    cnt = np.zeros(N, dtype=np.float32)
    cnt_pr = np.zeros(N, dtype=np.float32)
    emb_banks: List[np.ndarray] = []
    emb_valids: List[np.ndarray] = []
    bridge_reports = []

    def _align_cal_array(z: Any, bp: Path, key: str = "cal_logit_ai") -> Tuple[Optional[np.ndarray], np.ndarray]:
        if key not in z.files:
            return None, np.zeros(N_cal, dtype=bool)
        raw_cal = z[key].astype(np.float32)
        if "cal_sha16" in z.files:
            out_shape = (N_cal,) + raw_cal.shape[1:]
            aligned = np.zeros(out_shape, dtype=np.float32)
            valid = np.zeros(N_cal, dtype=bool)
            for j, sh in enumerate(z["cal_sha16"]):
                ci = cal_sh_to_idx.get(str(sh))
                if ci is not None and not valid[ci]:
                    aligned[ci] = raw_cal[j]
                    valid[ci] = True
            if key == "cal_logit_ai":
                cov = float(valid[fit_idx_cal].mean()) if len(fit_idx_cal) > 0 else 1.0
                n_hit_fit = int(valid[fit_idx_cal].sum()) if len(fit_idx_cal) > 0 else 0
                min_cov = 0.65 if len(fit_idx_cal) >= 5000 else 0.90
                assert cov >= min_cov or n_hit_fit >= 4000, (
                    f"Bridge {bp.name} cal_sha16 match coverage too low on cal_fit: {cov*100:.2f}% ({n_hit_fit}/{len(fit_idx_cal)})"
                )
            return aligned, valid
        assert len(raw_cal) == N_cal, (
            f"Bridge {bp.name} lacks cal_sha16 and has len({key})={len(raw_cal)} != len(cal_rows)={N_cal}!"
        )
        return raw_cal, np.ones(N_cal, dtype=bool)

    # Pass 1: Zero-leakage cal_sha16-aligned cal_fit quality scoring (fair common-fit intersection across mixed v300/v320 bridges!)
    fit_pr_idx_cal = np.array([i for i in fit_idx_cal if int(cal_rows[i].get("has_pr", 0)) == 1], dtype=np.int64)
    y_cal_fit_pr = np.array([int(float(cal_rows[i].get("y_pr", 0.0)) >= 0.5) for i in fit_pr_idx_cal], dtype=np.int32)
    raw_loaded = []
    common_fit_mask = np.ones(len(fit_idx_cal), dtype=bool)
    common_fit_pr_mask = np.ones(len(fit_pr_idx_cal), dtype=bool)
    for kind, bp in all_entries:
        z = np.load(bp, allow_pickle=False)
        cal_ai, cal_valid = _align_cal_array(z, bp, "cal_logit_ai")
        assert cal_ai is not None
        cal_pr, cal_pr_valid = _align_cal_array(z, bp, "cal_logit_pr")
        cal_e128, cal_e_valid = _align_cal_array(z, bp, "cal_emb128")
        common_fit_mask &= cal_valid[fit_idx_cal]
        if cal_pr is not None and len(fit_pr_idx_cal) > 0:
            common_fit_pr_mask &= cal_pr_valid[fit_pr_idx_cal]
        raw_loaded.append((kind, bp, z, cal_ai, cal_valid, cal_e128, cal_e_valid, cal_pr, cal_pr_valid))
    use_common_fit = int(common_fit_mask.sum()) >= 500
    use_common_fit_pr = int(common_fit_pr_mask.sum()) >= 100

    loaded_meta = []
    for kind, bp, z, cal_ai, cal_valid, cal_e128, cal_e_valid, cal_pr, cal_pr_valid in raw_loaded:
        fit_mask_v = common_fit_mask if use_common_fit else cal_valid[fit_idx_cal]
        fit_idx_v = fit_idx_cal[fit_mask_v]
        y_fit_v = y_cal_fit[fit_mask_v]
        t_b = float(fit_scalar_temperature_v140(cal_ai[fit_idx_v], y_fit_v))
        t_b = max(0.35, min(3.5, t_b))
        # Per-bridge Promo temperature alignment & quality scoring strictly on cal_fit promo rows!
        t_pr_b = 1.0
        q_pr_sc = 0.0
        if cal_pr is not None and len(fit_pr_idx_cal) >= 20:
            pm = common_fit_pr_mask if (use_common_fit_pr and bool(cal_pr_valid[fit_pr_idx_cal[common_fit_pr_mask]].all())) else cal_pr_valid[fit_pr_idx_cal]
            if int(pm.sum()) >= 20 and int(y_cal_fit_pr[pm].sum()) >= 5 and int((1 - y_cal_fit_pr[pm]).sum()) >= 5:
                t_pr_b = float(fit_scalar_temperature_v140(cal_pr[fit_pr_idx_cal[pm]], y_cal_fit_pr[pm]))
                t_pr_b = max(0.35, min(3.5, t_pr_b))
                m_pr_fit = compute_binary_metrics(cal_pr[fit_pr_idx_cal[pm]], y_cal_fit_pr[pm].astype(np.float32))
                q_pr_sc = 0.70 * float(m_pr_fit["pr_auc"]) + 0.30 * float(m_pr_fit["roc_auc"])
        m_fit = compute_binary_metrics(cal_ai[fit_idx_v], y_fit_v.astype(np.float32))
        q_sc = 0.5 * float(m_fit["r_at_fpr1pct"]) + 0.5 * float(m_fit["r_at_fpr05pct"])
        loaded_meta.append((kind, bp, z, cal_ai, cal_valid, cal_e128, cal_e_valid, t_b, t_pr_b, m_fit, q_sc, cal_pr, cal_pr_valid, q_pr_sc))
    max_q = max(x[10] for x in loaded_meta) if loaded_meta else 0.0
    beta_w = 16.0 if len(loaded_meta) >= 4 else 22.0
    raw_ws = [math.exp(beta_w * (x[10] - max_q)) for x in loaded_meta]
    sum_w = max(1e-8, sum(raw_ws))
    norm_ws = [w / sum_w for w in raw_ws]
    # Dedicated EXTERNAL-ONLY Promo bridge weights strictly from cal_fit Promo PR-AUC (0% student dilution!)
    max_q_pr = max(x[13] for x in loaded_meta) if loaded_meta else 0.0
    beta_pr = 18.0 if len(loaded_meta) >= 4 else 22.0
    raw_pr_ws = [math.exp(beta_pr * (x[13] - max_q_pr)) if x[11] is not None else 0.0 for x in loaded_meta]
    sum_pr_w = sum(raw_pr_ws)
    norm_pr_ws = [w / sum_pr_w for w in raw_pr_ws] if sum_pr_w > 1e-8 else list(norm_ws)
    # Prevent single-bridge over-concentration (>0.35) on large >=4-teacher arrays
    if len(norm_ws) >= 4:
        for arr_w in (norm_ws, norm_pr_ws):
            for _ in range(6):
                over = [i for i, w in enumerate(arr_w) if w > 0.35]
                if not over:
                    break
                excess = sum(arr_w[i] - 0.35 for i in over)
                for i in over:
                    arr_w[i] = 0.35
                under = [i for i, w in enumerate(arr_w) if w < 0.35 - 1e-9]
                u_sum = sum(arr_w[i] for i in under)
                if not under or u_sum <= 1e-8:
                    break
                for i in under:
                    arr_w[i] += excess * (arr_w[i] / u_sum)
            s_f = sum(arr_w)
            arr_w[:] = [w / max(1e-8, s_f) for w in arr_w]

    # Reference cal_fit emb128 frame (highest-weight EXTERNAL bridge that has cal_emb128) for cross-bridge Procrustes alignment!
    ref_cal_e128, ref_cal_e_valid = None, None
    for idx_b in sorted(range(len(loaded_meta)), key=lambda i: norm_ws[i], reverse=True):
        if loaded_meta[idx_b][5] is not None and int(loaded_meta[idx_b][6][fit_idx_cal].sum()) >= 16:
            ref_cal_e128 = loaded_meta[idx_b][5]
            ref_cal_e_valid = loaded_meta[idx_b][6]
            break

    # Ch. 4.2 Anti-Echo-Chamber Cross-Basin Self-Distillation Bridge:
    # - Strictly capped weight on AI (0 < w_sd <= 0.42 -> external LLM/Encoder bridges ALWAYS >= 58%!)
    # - STRICTLY 0.0 weight on Promo (preserves 100% 7-LLM 0.86+ Promo teacher authority!)
    # - Strictly softened training logits (train_soft_temp >= 1.25 -> eliminates in-sample over-confidence!)
    sd_soft_mults = [1.0] * len(loaded_meta)
    if self_distill_bridge_path is not None and str(self_distill_bridge_path).strip():
        sd_p = Path(self_distill_bridge_path)
        assert sd_p.is_file(), f"Missing --self-distill-bridge: {sd_p}"
        w_sd = float(self_distill_weight)
        t_sd_soft = float(self_distill_temp)
        assert 0.0 < w_sd <= 0.42, f"[Ch.4.2 Guard] --self-distill-weight must be in (0, 0.42] (external >= 58%), got {w_sd}"
        assert t_sd_soft >= 1.25, f"[Ch.4.2 Guard] --self-distill-temp must be >= 1.25 to prevent in-sample overconfidence, got {t_sd_soft}"
        z_sd = np.load(sd_p, allow_pickle=False)
        cal_ai_sd, cal_valid_sd = _align_cal_array(z_sd, sd_p, "cal_logit_ai")
        assert cal_ai_sd is not None
        cal_pr_sd, cal_pr_valid_sd = _align_cal_array(z_sd, sd_p, "cal_logit_pr")
        cal_e128_sd, cal_e_valid_sd = _align_cal_array(z_sd, sd_p, "cal_emb128")
        fit_mask_sd = cal_valid_sd[fit_idx_cal]
        fit_idx_sd = fit_idx_cal[fit_mask_sd]
        y_fit_sd = y_cal_fit[fit_mask_sd]
        t_b_sd = max(0.35, min(3.5, float(fit_scalar_temperature_v140(cal_ai_sd[fit_idx_sd], y_fit_sd))))
        t_pr_sd = 1.0
        if cal_pr_sd is not None and len(fit_pr_idx_cal) >= 20:
            pm_sd = cal_pr_valid_sd[fit_pr_idx_cal]
            if int(pm_sd.sum()) >= 20 and int(y_cal_fit_pr[pm_sd].sum()) >= 5 and int((1 - y_cal_fit_pr[pm_sd]).sum()) >= 5:
                t_pr_sd = max(0.35, min(3.5, float(fit_scalar_temperature_v140(cal_pr_sd[fit_pr_idx_cal[pm_sd]], y_cal_fit_pr[pm_sd]))))
        m_fit_sd = compute_binary_metrics(cal_ai_sd[fit_idx_sd], y_fit_sd.astype(np.float32))
        q_sc_sd = 0.5 * float(m_fit_sd["r_at_fpr1pct"]) + 0.5 * float(m_fit_sd["r_at_fpr05pct"])
        norm_ws = [w * (1.0 - w_sd) for w in norm_ws]
        norm_ws.append(w_sd)
        norm_pr_ws.append(0.0)  # 0% self-distill dilution on Promo -> 100% 7-LLM Promo teacher!
        loaded_meta.append(("self_distill", sd_p, z_sd, cal_ai_sd, cal_valid_sd, cal_e128_sd, cal_e_valid_sd, t_b_sd, t_pr_sd, m_fit_sd, q_sc_sd, cal_pr_sd, cal_pr_valid_sd, 0.0))
        sd_soft_mults.append(t_sd_soft)
        print(
            f"[v3.1.0-Apex-SelfDistill] Armed Ch.4.2-guarded Cross-Basin teacher {sd_p.name} | "
            f"ext_total_w={1.0 - w_sd:.3f} | sd_fixed_w={w_sd:.3f} (pr_w=0.000) | train_soft_temp={t_sd_soft:.2f}",
            flush=True,
        )

    cert_idx_cal = np.array([i for i, r in enumerate(cal_rows) if str(r.get("cal_role", "cert")) != "fit"], dtype=np.int64)
    y_cal_cert = np.array([int(float(cal_rows[i]["y_ai"]) >= 0.5) for i in cert_idx_cal], dtype=np.int32)
    cert_pr_idx_cal = np.array([i for i in cert_idx_cal if int(cal_rows[i].get("has_pr", 0)) == 1], dtype=np.int64)
    y_cal_cert_pr = np.array([int(float(cal_rows[i].get("y_pr", 0.0)) >= 0.5) for i in cert_pr_idx_cal], dtype=np.int32)
    cal_ens_ai = np.zeros(N_cal, dtype=np.float32)
    cal_ens_w = np.zeros(N_cal, dtype=np.float32)
    cal_ens_pr = np.zeros(N_cal, dtype=np.float32)
    cal_ens_pr_w = np.zeros(N_cal, dtype=np.float32)

    for (kind, bp, z, cal_ai, cal_valid, cal_e128, cal_e_valid, t_b, t_pr_b, m_fit, q_sc, cal_pr, cal_pr_valid, q_pr_sc), w_b, w_pr_b, soft_m in zip(loaded_meta, norm_ws, norm_pr_ws, sd_soft_mults):
        cal_ens_ai[cal_valid] += float(w_b) * (cal_ai[cal_valid] / float(t_b))
        cal_ens_w[cal_valid] += float(w_b)
        if cal_pr is not None and w_pr_b > 0.0:
            cal_ens_pr[cal_pr_valid] += float(w_pr_b) * (cal_pr[cal_pr_valid] / float(t_pr_b))
            cal_ens_pr_w[cal_pr_valid] += float(w_pr_b)
        b_sh = z["sha16"]
        b_ai = z["logit_ai"].astype(np.float32)
        b_pr = z["logit_pr"].astype(np.float32)
        b_s8 = z["logit_sub8"].astype(np.float32)
        b_e128 = z["emb128"].astype(np.float16)

        # Orthogonal Procrustes alignment of bridge emb128 into reference bridge's coordinate frame strictly on cal_fit!
        q_align = None
        if ref_cal_e128 is not None and cal_e128 is not None and cal_e128 is not ref_cal_e128:
            both_fit = fit_idx_cal[cal_e_valid[fit_idx_cal] & ref_cal_e_valid[fit_idx_cal]]
            if len(both_fit) >= 16:
                m_svd = cal_e128[both_fit].astype(np.float64).T @ ref_cal_e128[both_fit].astype(np.float64)
                u_s, _, vt_s = np.linalg.svd(m_svd, full_matrices=False)
                q_align = (u_s @ vt_s).astype(np.float32)
                b_e128_rot = b_e128.astype(np.float32) @ q_align
                b_e128 = (b_e128_rot / np.maximum(np.linalg.norm(b_e128_rot, axis=-1, keepdims=True), 1e-6)).astype(np.float16)

        aligned_emb = np.zeros((N, 128), dtype=np.float16)
        valid_mask = np.zeros((N,), dtype=np.float32)
        matched = 0
        masked_legacy = 0
        is_legacy = (kind == "legacy")
        t_ai_eff = float(t_b) * float(soft_m)
        t_pr_eff = float(t_pr_b) * float(soft_m)
        for j, sh in enumerate(b_sh):
            idx = sh_to_idx.get(str(sh))
            if idx is not None and valid_mask[idx] < 0.5:
                if is_legacy and idx in legacy_mask_idx:
                    masked_legacy += 1
                    continue
                ai_sum[idx] += w_b * (b_ai[j] / t_ai_eff)
                if w_pr_b > 0.0:
                    pr_sum[idx] += w_pr_b * (b_pr[j] / t_pr_eff)
                    cnt_pr[idx] += w_pr_b
                sub8_sum[idx] += w_b * (b_s8[j] / float(soft_m))
                cnt[idx] += w_b
                aligned_emb[idx] = b_e128[j]
                valid_mask[idx] = 1.0
                matched += 1
        emb_banks.append(aligned_emb)
        emb_valids.append(valid_mask)
        bridge_reports.append(
            {
                "path": str(bp.name),
                "kind": kind,
                "matched": matched,
                "masked_legacy": masked_legacy,
                "cal_matched": int(cal_valid.sum()),
                "temp_ai": round(t_b, 4),
                "temp_pr": round(t_pr_b, 4),
                "train_soft_mult": round(float(soft_m), 4),
                "procrustes_aligned": bool(q_align is not None),
                "quality_w": round(w_b, 4),
                "promo_quality_w": round(w_pr_b, 4),
                "cal_fit": m_fit,
            }
        )
        print(
            f"[v3.0.0-BridgeLoad:{kind}] {bp.name}: matched={matched:,}/{N:,} (masked_legacy={masked_legacy:,}) "
            f"| cal_aligned={int(cal_valid.sum()):,}/{N_cal:,} | w_ai={w_b:.3f} w_pr={w_pr_b:.3f} | t_ai={t_b:.3f}(x{soft_m:.2f}) t_pr={t_pr_b:.3f}(x{soft_m:.2f}) "
            f"| proc={bool(q_align is not None)} | cal_fit={m_fit}",
            flush=True,
        )

    cal_ens_ai = cal_ens_ai / np.maximum(1e-6, cal_ens_w)
    cal_ens_pr = cal_ens_pr / np.maximum(1e-6, cal_ens_pr_w)
    if len(fit_idx_cal) > 0 and len(cert_idx_cal) > 0:
        m_ens_fit = compute_binary_metrics(cal_ens_ai[fit_idx_cal], y_cal_fit.astype(np.float32))
        m_ens_cert = compute_binary_metrics(cal_ens_ai[cert_idx_cal], y_cal_cert.astype(np.float32))
        print(f"[v3.0.0-BridgeConsensus] {len(loaded_meta)}-Bridge Weighted Array | cal_fit={m_ens_fit} | cal_cert={m_ens_cert}", flush=True)
    if len(fit_pr_idx_cal) >= 20 and len(cert_pr_idx_cal) >= 20 and float(cal_ens_pr_w[fit_pr_idx_cal].max()) > 0.0:
        m_pr_ef = compute_binary_metrics(cal_ens_pr[fit_pr_idx_cal], y_cal_fit_pr.astype(np.float32))
        m_pr_ec = compute_binary_metrics(cal_ens_pr[cert_pr_idx_cal], y_cal_cert_pr.astype(np.float32))
        print(f"[v3.1.0-PromoBridgeConsensus] External-Only Promo Array | cal_fit={m_pr_ef} | cal_cert={m_pr_ec}", flush=True)

    has_b = cnt > 1e-4
    denom = np.maximum(1e-4, cnt)
    denom_pr = np.maximum(1e-4, cnt_pr)
    return {
        "has_bridge": has_b.astype(np.float32),
        "t_ai": (ai_sum / denom).astype(np.float32),
        "t_pr": (pr_sum / denom_pr).astype(np.float32),
        "t_sub8": (sub8_sum / denom[:, None]).astype(np.float32),
        "emb_banks": emb_banks,
        "emb_valids": emb_valids,
        "bridge_weights": norm_ws,
        "promo_bridge_weights": norm_pr_ws,
        "reports": bridge_reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="prism_hybrid_10l_384_v230", choices=list(ARCH_PRESETS_V230.keys()))
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--train-file", type=str, default="", help="Optional explicit train file (auto-detects v300_master_train_clean.jsonl.gz first!)")
    ap.add_argument("--cal-file", type=str, default="", help="Optional explicit cal file (auto-detects v300_cal_vidguard_clean.jsonl.gz first!)")
    ap.add_argument("--cf-file", type=str, default="", help="Optional explicit CF pairs file (auto-detects v300_cf_pairs_clean.jsonl.gz first!)")
    ap.add_argument("--bridge-caches", type=str, nargs="*", default=[], help="Fresh Rubric-v3.0 OOF bridge .npz caches")
    ap.add_argument("--legacy-bridge-caches", type=str, nargs="*", default=[], help="Legacy clean336k 28B OOF caches (surgically masked on all 531 v300 flipped rows!)")
    ap.add_argument("--self-distill-bridge", type=str, default="", help="Optional Ch.4.2-guarded cross-basin Born-Again teacher .npz cache")
    ap.add_argument("--self-distill-weight", type=float, default=0.35, help="Fixed capped fusion weight for --self-distill-bridge (strictly <=0.42 so external LLMs >=58%%)")
    ap.add_argument("--self-distill-temp", type=float, default=1.35, help="Ch.4.2 softening temp >=1.25 applied to --self-distill-bridge training logits")
    ap.add_argument("--mask-legacy-promo-boundary", action="store_true", help="Also mask legacy caches on all Q2/Q3 promo-boundary rows (y_pr>=0.5)")
    ap.add_argument("--teacher-assets-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=64, help="Micro-batch size per GPU forward pass (effective batch = batch_size * grad_accum)")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (e.g. bs=64 x ga=2 = 128 on 16GB GPU; bs=128 x ga=1 on A100/H100)")
    ap.add_argument("--s0-steps", type=int, default=1600)
    ap.add_argument("--s1-steps", type=int, default=1600)
    ap.add_argument("--s2a-steps", type=int, default=300)
    ap.add_argument("--s2b-steps", type=int, default=3600)
    ap.add_argument("--s2c-steps", type=int, default=600)
    ap.add_argument("--qat-steps", type=int, default=800)
    ap.add_argument("--pdr0-steps", type=int, default=1200)
    ap.add_argument("--ood-fpr-cap", type=float, default=0.00075)
    ap.add_argument("--q3-fpr-cap", type=float, default=0.008)
    ap.add_argument("--seed", type=int, default=20262301)
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start FP16 master checkpoint for Born-Again / Round-2 polish")
    ap.add_argument("--init-emb-pt", type=str, default="", help="Optional public pretrained 8192x128 lexical embedding init for word_emb_a")
    ap.add_argument("--bb-lr", type=float, default=1.4e-4)
    ap.add_argument("--hu-tail-w", type=float, default=0.14)
    ap.add_argument("--splice-frac", type=float, default=0.14)
    ap.add_argument("--l-span-w", type=float, default=0.18)
    ap.add_argument("--pauc-w", type=float, default=0.0, help="TopPush Partial-AUC low-FPR margin loss weight (pushes AI above Top-6%% hardest humans!)")
    ap.add_argument("--rank-kd-w", type=float, default=0.0, help="Pairwise 4-Bridge Teacher margin-ranking KD weight (transfers 2.74B R@0.075%% wall!)")
    ap.add_argument("--e1-in-cool", action="store_true", help="Keep paired E1 twin consistency active in Stage 2c and Stage 3-QAT")
    ap.add_argument("--force-qat-codec", type=str, default="", help="Optional forced LARDO codec plan for Stage 3a QAT & export (e.g. eh_attnW8_u4 or eh_attnTop2W8_u4)")
    ap.add_argument("--mine-hard-errors", action="store_true", help="Wave-5 online training-set Hard-FP + R0-Blindspot-FN mining (strictly on train set, 4-bridge verified!)")
    ap.add_argument("--l2sp-w", type=float, default=0.0, help="Optional L2-SP backbone anchor weight to init_ckpt preventing warm-start drift/overfitting")
    ap.add_argument("--promo-w", type=float, default=-1.0, help="Optional explicit Promo BCE loss weight in Stage 2b/2c/3a (default: 1.45 if mining else 1.15)")
    ap.add_argument("--eval-every", type=int, default=600, help="Stage 2b cal_fit evaluation interval in steps")
    ap.add_argument("--eval-bs", type=int, default=512, help="High-VRAM batched cal eval cache size (512 on A100/G4!)")
    ap.add_argument("--mine-bs", type=int, default=768, help="High-VRAM 307K full-scan mining batch size (768 on G4!)")
    ap.add_argument("--mine-max-scan", type=int, default=400000, help="Max clean train rows to scan in online hard mining (400K = 100%% full scan!)")
    ap.add_argument("--min-save-step", type=int, default=-1, help="Minimum step before Stage 2b can lock best_2b_sd (auto=200 when --mine-hard-errors, fixes step=0 lockout!)")
    ap.add_argument("--s0-seam-only", action="store_true", help="In Stage 0, train ONLY rung0.char_span_logit while keeping rung0 trunk frozen (zero z_char drift on v230->v240 warm-start!)")
    ap.add_argument("--hu-logit-cap-w", type=float, default=0.0, help="v3.0.0 B2 extreme-human tail & high-confidence logit-norm soft-cap weight (recommended 0.06)")
    ap.add_argument("--e1-k", type=int, default=16, help="Total E1 twin samples per optimizer step in Stage 2b (split cleanly across grad_accum)")
    ap.add_argument("--cf-k", type=int, default=10, help="Total CF margin pairs per optimizer step in Stage 2b (split cleanly across grad_accum)")
    ap.add_argument("--v300-sampler", action="store_true", help="Enable v3.0.0 sparse-slice uplift (Human-Assisted 4.2x, Script-Plugin-Bot 2.9x, Q2 3.1x, QuotedAI 4.0x)")
    ap.add_argument("--v320-sampler", action="store_true", help="Enable v3.2.0 L33 balanced 512K sampler (prevents 44K D2b long armor & 35K Q4 from starving short clean humans!)")
    ap.add_argument("--blk-cp-w", type=float, default=0.18, help="v3.1.0 K=8 block-localization BCE auxiliary loss weight on z_blk (0 deployed bytes!)")
    ap.add_argument("--lex-drop-w", type=float, default=0.06, help="v3.1.0 GPU-side content-token Lexicon-Dropout consistency weight (forces lexicon-blind cadence reliance!)")
    ap.add_argument("--lex-drop-p", type=float, default=0.08, help="Probability of masking content WordPiece IDs in Lexicon-Dropout twin view (keeps tok_side12 intact!)")
    ap.add_argument("--pareto-sel", action="store_true", help="Sovereign 6-dimension balanced cal_fit Pareto-Sel (Core+Long/Hybrid+Smooth+E1+Promo+Q3 safety)")
    ap.add_argument("--ext-tail-w", type=float, default=0.0, help="Sovereign Extreme Top-2 Hard-Human Tail-Margin + Teacher Margin-KD weight (targets 0.5%% wall!)")
    ap.add_argument("--e1-w", type=float, default=0.40, help="Stage 2b E1 perturbation consistency loss weight (default 0.40, Sovereign 0.58-0.78)")
    ap.add_argument("--e1-cool-w", type=float, default=0.25, help="Stage 2c E1 perturbation consistency loss weight (default 0.25, Sovereign 0.42-0.55)")
    ap.add_argument("--mine-max-fp", type=int, default=900, help="Max mined Hard-FP rows (<=400 enables strict teacher<= -0.5 anti-noise gate!)")
    ap.add_argument("--mine-max-fn", type=int, default=3500, help="Max mined R0-Blindspot/Hard-FN rows")
    ap.add_argument("--mine-max-pr-fp", type=int, default=300, help="Max mined Q4 Promo Hard-FP non-promo rows (teacher t_pr <= -0.5 verified!)")
    ap.add_argument("--pr-pauc-w", type=float, default=0.0, help="Dedicated Promo TopPush pAUC weight against top hardest non-promo Q4 negatives")
    ap.add_argument("--pr-rkd-w", type=float, default=0.0, help="Dedicated 7-LLM Promo Teacher Margin Rank-KD weight")
    ap.add_argument("--pr-hn-cap-w", type=float, default=0.0, help="Teacher-verified Q4 Promo Hard-Negative logit cap weight")
    ap.add_argument("--pure-fp16-qat", action="store_true", help="Sovereign Pure FP16-Distilled Lossless STE-QAT (eval-mode zero dropout + pure FP16 teacher KL+SmoothL1)")
    ap.add_argument("--lardo-max-est-mib", type=float, default=9.495, help="Max estimated bootable ZIP MiB in Stage 3a LARDO shootout (9.495 unlocks eh_attnTop2W8_u4 <=9.48 MiB actual)")
    ap.add_argument("--tensorleap-backbone", type=str, default="off", choices=["off", "auto", "fp32", "bf16", "fp8"], help="TensorLeap sm_89/sm_120 (RTX PRO 6000 Blackwell) zero-copy varlen ElectraHybrid backbone acceleration")
    ap.add_argument("--tensorleap-tail-bf16", action=argparse.BooleanOptionalAction, default=True, help="Auto-switch TensorLeap backbone fp8->bf16 when entering Stage 2c cooldown & Stage 3a QAT (FP8 90%% -> BF16 10%% quality recipe)")
    ap.add_argument("--pauc-bank-w", type=float, default=0.0, help="TensorLeap v0.6 L1-compliant 16K VRAM Hard-Negative Memory Bank TopPush pAUC weight (strictly hu_nonq3 ONLY!)")
    ap.add_argument("--pauc-bank-cap", type=int, default=16384, help="VRAM hard-negative memory bank capacity for --pauc-bank-w")
    ap.add_argument("--pauc-bank-top-q", type=float, default=0.01, help="Top-q hard-negative quantile for VramHardNegBankPaucV320 (e.g. 0.004 targets 0.4% OOD wall)")
    ap.add_argument("--tail-aware-pareto", action="store_true", help="Include cal_fit 0.05% tail recall & <=60c short R@0.5% in --pareto-sel (strictly cal_fit only!)")
    ap.add_argument("--multi-ema", type=str, default="", help="Comma-separated GPU Multi-EMA decay rates (e.g. '0.985,0.994,0.998') + same-basin VRAM snapshots + cal_fit-only GPU-Soup")
    ap.add_argument("--qat-sam-rho", type=float, default=0.0, help="TensorLeap v0.6 Stage 3a QAT final-25%% tail SAM perturbation radius (e.g. 0.025)")
    ap.add_argument("--jepa-aux-w", type=float, default=0.0, help="v3.2.0 Arch-3+ Bidirectional Block-JEPA auxiliary self-supervised + seam alignment weight")
    ap.add_argument("--q-noise-kappa", type=float, default=0.0, help="v3.2.0 WS-2 4-bit step-matched forward Q-Noise strength (e.g. 0.35 in final 20%% of Stage 2b & Stage 2c)")
    ap.add_argument("--canary-baseline-json", type=str, default="", help="v3.2.0 L28 Step-800/1600 canary baseline curve JSON path for early-abort fuse")
    ap.add_argument("--l37-max-q3-gap", type=float, default=0.75, help="v3.2.0 L37 calibration guardrail max z_thr - q_ood_raw gap")
    ap.add_argument("--smoke-test", action="store_true", help="10-second full-pipeline end-to-end smoke test (s0=2..pdr0=2 + ONNX + ZIP!)")
    args = ap.parse_args()
    assert args.bridge_caches or args.legacy_bridge_caches, "Must pass at least one --bridge-caches or --legacy-bridge-caches!"
    ga = max(1, int(args.grad_accum))
    if bool(args.smoke_test):
        args.s0_steps = 2
        args.s1_steps = 2
        args.s2a_steps = 2
        args.s2b_steps = 4
        args.s2c_steps = 2
        args.qat_steps = 2
        args.pdr0_steps = 2
        args.eval_every = 2
        args.mine_max_scan = 256
        args.batch_size = min(args.batch_size, 32)
        ga = min(ga, 2)
        print(f"[v3.0.0-SMOKE] Activated 10s end-to-end smoke test (s0=2..pdr0=2, micro_bs={args.batch_size}, ga={ga})", flush=True)

    t_all = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        print(
            f"[v2.3.0-Turbo] CUDA={torch.cuda.get_device_name(0)} | TF32=ON | SDPA=ON | FusedAdamW=ON | AsyncRustPrefetch=ON | GPU-EMA=ON",
            flush=True,
        )

    data_dir = Path(args.data_dir)
    assets_dir = Path(args.teacher_assets_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_p = assets_dir / "bili_zero_unk_wp_v210.json"
    ch_p = assets_dir / "charlm_v180.bin"
    tokenizer = ZeroUnkWordPieceTokenizerV210(tok_p)
    full_charlm = CompactCharLMV150.load(ch_p) if ch_p.is_file() else None
    if full_charlm is not None:
        full_charlm.__class__ = CompactCharLMV150

    tr_p = resolve_dataset_file(data_dir, "v300_master_train_clean.jsonl.gz", "v230_master_train.jsonl.gz", args.train_file)
    cal_p = resolve_dataset_file(data_dir, "v300_cal_vidguard_clean.jsonl.gz", "v230_cal_vidguard.jsonl.gz", args.cal_file)
    cf_p = resolve_dataset_file(data_dir, "v300_cf_pairs_clean.jsonl.gz", "v230_cf_pairs.jsonl.gz", args.cf_file)
    master_rows = load_jsonl_gz(tr_p)
    cal_rows = load_jsonl_gz(cal_p)
    cf_pairs = load_jsonl_gz(cf_p) if cf_p.is_file() else []
    print(
        f"[v3.0.0-Data] train={tr_p.name} ({len(master_rows):,}) | cal={cal_p.name} ({len(cal_rows):,}) | "
        f"cf={cf_p.name if cf_p.is_file() else 'NONE'} ({len(cf_pairs):,}) | "
        f"micro_bs={args.batch_size} x ga={ga} = eff_bs={args.batch_size * ga}",
        flush=True,
    )
    bridge = load_dual_bridge_consensus(
        [Path(p) for p in args.bridge_caches],
        master_rows,
        cal_rows,
        legacy_bridge_paths=[Path(p) for p in args.legacy_bridge_caches],
        mask_legacy_promo_boundary=bool(args.mask_legacy_promo_boundary),
        self_distill_bridge_path=(Path(args.self_distill_bridge) if str(args.self_distill_bridge).strip() else None),
        self_distill_weight=float(args.self_distill_weight),
        self_distill_temp=float(args.self_distill_temp),
    )

    model = MeguvizV230PrismHybridModel(arch=args.arch).to(device)
    if getattr(model, "is_electra_hybrid", False) and not (args.init_ckpt and Path(args.init_ckpt).is_file()):
        el_rep = load_public_electra180g_into_v230(model, tok_p)
        print(f"[v2.3.0-Electra180G] Loaded public 180GB pretrained 12L backbone: {el_rep}", flush=True)
    elif args.init_emb_pt and Path(args.init_emb_pt).is_file():
        emb_w = torch.load(args.init_emb_pt, map_location="cpu", weights_only=True).float()
        if tuple(emb_w.shape) == tuple(model.word_emb_a.weight.shape):
            with torch.no_grad():
                model.word_emb_a.weight.copy_(emb_w.to(device))
            print(f"[v2.3.0-EmbInit] Loaded public lexical embedding {args.init_emb_pt} ({tuple(emb_w.shape)})", flush=True)
    loaded_tok_side = False
    loaded_cadence = False
    loaded_rich_promo = False
    upgraded_r0_seam = False
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        init_sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if isinstance(init_sd, dict) and "state_dict" in init_sd and isinstance(init_sd["state_dict"], dict):
            init_sd = init_sd["state_dict"]
        # If warm-starting from an already-fused master/soup checkpoint, fuse RepConv17 BEFORE loading!
        if not any("dw_k3" in k for k in init_sd.keys()) and any("dw_main" in k for k in init_sd.keys()):
            model.rung0.fuse_repconv_inplace()
        sd_load = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in init_sd.items()}
        # Bit-exact zero-init adapter for upgrading v230 tok12_engram (390-d) -> v240 r0seam (395-d) with 0.00000 step-0 drift!
        w_key = "ai_head.out_mlp.0.weight"
        if w_key in sd_load and w_key in model.state_dict():
            w_in = sd_load[w_key]
            w_tgt = model.state_dict()[w_key]
            if w_in.ndim == 2 and w_tgt.ndim == 2 and w_in.shape[0] == w_tgt.shape[0] and w_in.shape[1] < w_tgt.shape[1]:
                w_pad = torch.zeros_like(w_tgt, device="cpu", dtype=torch.float32)
                w_pad[:, : w_in.shape[1]] = w_in
                sd_load[w_key] = w_pad
                upgraded_r0_seam = True
                print(f"[v2.4.0-R0SeamAdapter] Zero-init expanded {w_key}: {tuple(w_in.shape)} -> {tuple(w_tgt.shape)} (0.0 step-0 drift!)", flush=True)
        # Bit-exact zero-init adapter for upgrading v3.1.0 tok_side12 (12-d) -> v3.2.0 tok_side20 (20-d) with 0.0 step-0 drift!
        tgt_sd = model.state_dict()
        for ts_k in ("tok_side_norm.weight", "tok_side_norm.bias", "tok_side_fc1.weight"):
            if ts_k in sd_load and ts_k in tgt_sd and tuple(sd_load[ts_k].shape) != tuple(tgt_sd[ts_k].shape):
                w_in, w_tgt = sd_load[ts_k], tgt_sd[ts_k]
                if w_in.ndim == 1 and w_tgt.ndim == 1 and w_in.shape[0] < w_tgt.shape[0]:
                    w_pad = torch.ones_like(w_tgt, device="cpu", dtype=torch.float32) if ts_k.endswith(".weight") else torch.zeros_like(w_tgt, device="cpu", dtype=torch.float32)
                    w_pad[: w_in.shape[0]] = w_in
                    sd_load[ts_k] = w_pad
                elif w_in.ndim == 2 and w_tgt.ndim == 2 and w_in.shape[0] == w_tgt.shape[0] and w_in.shape[1] < w_tgt.shape[1]:
                    w_pad = torch.zeros_like(w_tgt, device="cpu", dtype=torch.float32)
                    w_pad[:, : w_in.shape[1]] = w_in
                    sd_load[ts_k] = w_pad
                    print(f"[v3.2.0-TokSide20Adapter] Zero-init expanded {ts_k}: {tuple(w_in.shape)} -> {tuple(w_tgt.shape)}", flush=True)
        # Drop shape-mismatched optional v3.2.0 Arch-3+ cp_mlp / jepa weights cleanly when warm-starting from v3.1.0
        for opt_k in list(sd_load.keys()):
            if opt_k in tgt_sd and tuple(sd_load[opt_k].shape) != tuple(tgt_sd[opt_k].shape):
                if opt_k.startswith(("ai_head.blk_cp.", "cadence_stream.", "depth_router.", "pr_head.")):
                    sd_load.pop(opt_k)
        ms, ux = model.load_state_dict(sd_load, strict=False)
        loaded_tok_side = ("tok_side_fc2.weight" in init_sd) and ("tok_side_fc2.weight" not in ms)
        loaded_cadence = ("cadence_stream.in_proj.weight" in init_sd) and ("cadence_stream.in_proj.weight" not in ms)
        loaded_rich_promo = ("pr_head.span_mix.weight" in init_sd) and ("pr_head.span_mix.weight" not in ms)
        bad_miss = [
            k for k in ms
            if not (
                k.startswith(("train_aux_", "cadence_stream.", "ai_head.blk_cp.", "depth_router."))
                or (getattr(model, "use_rich_promo", False) and (not loaded_rich_promo) and k.startswith("pr_head."))
                or ".dw_k" in k
                or ".id_scale" in k
                or ".any4_lut" in k
                or "char_span_pr_logit" in k
                or (upgraded_r0_seam and "char_span_logit" in k)
            )
        ]
        assert not bad_miss, f"[WarmStart] Unexpected missing keys (Q4 guardrail!): {bad_miss[:10]}"
        print(
            f"[v3.1.0-WarmStart] Loaded {args.init_ckpt} (missing={len(ms)}, unexpected={len(ux)}, "
            f"preserved_tok_side={loaded_tok_side}, preserved_cadence={loaded_cadence}, preserved_rich_promo={loaded_rich_promo}, upgraded_r0_seam={upgraded_r0_seam})",
            flush=True,
        )
    af_active_mode = model.set_tensorleap_backbone(str(args.tensorleap_backbone))
    from meguviz_cac.tensorleap_backbone import (
        QatTailSamHelper,
        VramHardNegBankPaucV320,
        VramMultiEmaSoupV320,
        recommend_v320_hw_profile,
    )
    af_hw_prof = recommend_v320_hw_profile(device if device.type == "cuda" else None)
    pauc_bank_v320 = (
        VramHardNegBankPaucV320(
            device=device,
            bank_cap=int(args.pauc_bank_cap),
            top_q=float(args.pauc_bank_top_q),
            min_fill=(16 if bool(args.smoke_test) else 512),
        )
        if float(args.pauc_bank_w) > 0.0
        else None
    )
    multi_ema_decays = [float(x) for x in str(args.multi_ema).split(",") if x.strip()]
    multi_ema_pool = None
    multi_ema_report: Dict[str, Any] = {}
    if af_active_mode != "off" or pauc_bank_v320 is not None or multi_ema_decays or float(args.qat_sam_rho) > 0.0:
        print(
            f"[TensorLeap-v3.2.0] backbone={af_active_mode} (req={args.tensorleap_backbone}, tail_bf16={bool(args.tensorleap_tail_bf16)}) | "
            f"hw={af_hw_prof.get('tier')} ({af_hw_prof.get('sm','cpu')}, {af_hw_prof.get('sm_count',0)} SMs, {af_hw_prof.get('vram_gb',0)}GB, "
            f"rec_bs={af_hw_prof['micro_bs']}x{af_hw_prof['grad_accum']}) | "
            f"pauc_bank_w={args.pauc_bank_w} (cap={args.pauc_bank_cap}) | multi_ema={multi_ema_decays or 'off'} | qat_sam_rho={args.qat_sam_rho}",
            flush=True,
        )
    if getattr(model, "use_tok_side12", False) and model.tok_side_fc2 is not None and not loaded_tok_side:
        with torch.no_grad():
            if args.init_ckpt and Path(args.init_ckpt).is_file():
                # Tiny non-zero init (5e-4) ONLY when upgrading a non-Tok12 ckpt to Tok12!
                model.tok_side_fc2.weight.normal_(0.0, 5e-4)
                model.tok_side_fc2.bias.zero_()
            else:
                model.tok_side_fc2.weight.normal_(0.0, 2e-3)
                model.tok_side_fc2.bias.zero_()
    fit_rows_fast = [r for r in cal_rows if str(r.get("cal_role", "cert")) == "fit"]
    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer, max_len=model.max_len, head_len=int(model.max_len * 0.68),
        engram_buckets=4096, r0_b2=model.rung0.b2, r0_b3=model.rung0.b3,
        use_local_charlm=True, use_rust=True,
    )
    if full_charlm is not None:
        fcache.set_group_oof_charlm([], {}, full_charlm)

    # Pre-cache fit/cert Rust features ONCE and concatenate for cal_eval_cache (2x faster startup, 50% less RAM!)
    t_ec = time.time()
    need_ts12 = bool(getattr(model, "use_tok_side12", False))
    ts_dim = int(getattr(model, "tok_side_dim", 12))
    if bool(args.smoke_test):
        fit_rows_all = [r for r in cal_rows if str(r.get("cal_role", "cert")) == "fit"][:128]
        cert_rows_all = [r for r in cal_rows if str(r.get("cal_role", "cert")) != "fit"][:128]
    else:
        fit_rows_all = [r for r in cal_rows if str(r.get("cal_role", "cert")) == "fit"]
        cert_rows_all = [r for r in cal_rows if str(r.get("cal_role", "cert")) != "fit"]
    cal_rows = fit_rows_all + cert_rows_all
    ev_bs = max(64, int(args.eval_bs))
    fit_eval_cache = precompute_v230_eval_cache(fit_rows_all, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3, batch_size=ev_bs, need_tok_side12=need_ts12, tok_side_dim=ts_dim)
    cert_eval_cache = precompute_v230_eval_cache(cert_rows_all, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3, batch_size=ev_bs, need_tok_side12=need_ts12, tok_side_dim=ts_dim)
    cal_eval_cache = {
        "inv": np.concatenate([fit_eval_cache["inv"], cert_eval_cache["inv"] + len(fit_rows_all)]),
        "batches": list(fit_eval_cache["batches"]) + list(cert_eval_cache["batches"]),
    }
    fit_e1_pack = (
        build_cal_fit_e1_pair_cache(
            fit_rows_all, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
            need_tok_side12=need_ts12, n_per_class=(16 if bool(args.smoke_test) else 64), tok_side_dim=ts_dim,
        )
        if bool(args.pareto_sel)
        else None
    )

    def _eval_fit_summary(preds_in: Dict[str, np.ndarray], rows_in: List[Dict[str, Any]], role: str = "fit") -> Dict[str, Any]:
        e1_st = None
        if bool(args.pareto_sel) and role == "fit" and fit_e1_pack is not None:
            # Slice preds_in to fit_rows_all prefix when cal_rows = fit_rows_all + cert_rows_all
            e1_st = compute_cal_fit_e1_stability(model, preds_in, fit_e1_pack, fcache, tokenizer, device)
        return eval_cal_summary(preds_in, rows_in, role, pareto=bool(args.pareto_sel), e1_stab=e1_st, tail_aware=bool(args.tail_aware_pareto))

    print(f"[v3.1.0-Turbo] Single-pass pre-cached fit+cert Rust features ({len(cal_rows):,} rows, bs={ev_bs}, tok_side12={need_ts12}, r0_seam={getattr(model,'use_r0_seam',False)}, cadence_cp={getattr(model,'use_cadence_cp',False)}, pareto_sel={bool(args.pareto_sel)}) in {time.time()-t_ec:.1f}s", flush=True)

    # Precompute GPU boolean mask of open-class content WordPiece IDs for 0.02ms GPU-side Lexicon-Dropout!
    # Strictly drops CJK/Latin content tokens while keeping punctuation, quotes, digits, emojis & byte-fallback intact!
    _tok_vocab = (
        tokenizer._raw_tok.get_vocab(with_added_tokens=True)
        if hasattr(tokenizer, "_raw_tok")
        else (tokenizer.vocab if hasattr(tokenizer, "vocab") else {})
    )
    _byte_off = int(getattr(tokenizer, "byte_offset", int(model.cfg["vocab_size"])))
    _special_ids = {
        int(getattr(tokenizer, "pad_id", 0)),
        int(getattr(tokenizer, "bos_id", 1)),
        int(getattr(tokenizer, "eos_id", 2)),
        int(getattr(tokenizer, "sep_id", 3)),
        int(getattr(tokenizer, "unk_id", 7)),
    }
    _content_mask_np = np.zeros((int(model.cfg["vocab_size"]),), dtype=np.bool_)
    for _ts, _tid in _tok_vocab.items():
        _i = int(_tid)
        if 0 <= _i < _content_mask_np.shape[0] and _i < _byte_off and (_i not in _special_ids):
            _s = str(_ts)
            if _s.startswith("[") or _s.startswith("<"):
                continue
            _core = _s[2:] if _s.startswith("##") else _s
            if _core and any(("\u4e00" <= ch <= "\u9fff") or ch.isalpha() for ch in _core):
                _content_mask_np[_i] = True
    is_content_tok_gpu = torch.from_numpy(_content_mask_np).to(device)
    _lex_drop_id = int(_tok_vocab.get("[MASK]", getattr(tokenizer, "unk_id", 7)))
    print(f"[v3.1.0-LexDrop] Armed open-class content mask: {int(_content_mask_np.sum())}/{_content_mask_np.shape[0]} vocab IDs (mask_id={_lex_drop_id})", flush=True)

    # Stage normalized multi-bridge emb_banks on GPU FP16 (~344 MB for 4x336K!) -> ZERO CPU->GPU sync per step!
    emb_banks_t = []
    emb_valids_t = []
    for bank, vmask in zip(bridge["emb_banks"], bridge["emb_valids"]):
        b_t = torch.from_numpy(bank)  # [N, 128] fp16
        v_t = torch.from_numpy(vmask)  # [N] fp32
        if device.type == "cuda":
            b_t = F.normalize(b_t.to(device=device, dtype=torch.float16), dim=-1, eps=1e-4)
            v_t = v_t.to(device=device, dtype=torch.float16)
        emb_banks_t.append(b_t)
        emb_valids_t.append(v_t)

    bridge_ws = list(bridge.get("bridge_weights", [1.0 / max(1, len(emb_banks_t))] * len(emb_banks_t)))

    def _compute_gt_bar_gpu(oidx_t: torch.Tensor, return_z_list: bool = False):
        g_t_acc = None
        g_t_cnt = None
        z_t_list = [] if return_z_list else None
        for b_t, v_t, w_b in zip(emb_banks_t, emb_valids_t, bridge_ws):
            if b_t.device == oidx_t.device:
                zt = b_t[oidx_t].float()
                vm = v_t[oidx_t].float()
            else:
                oi = oidx_t.cpu()
                zt = F.normalize(b_t[oi].float().to(device, non_blocking=True), dim=-1, eps=1e-6)
                vm = v_t[oi].float().to(device, non_blocking=True)
            pm = (vm[:, None] * vm[None, :]) * float(w_b)
            gt = (zt @ zt.transpose(0, 1)) * pm
            g_t_acc = gt if g_t_acc is None else (g_t_acc + gt)
            g_t_cnt = pm if g_t_cnt is None else (g_t_cnt + pm)
            if return_z_list:
                z_t_list.append(zt * (vm * float(w_b)).unsqueeze(-1))
        g_bar = g_t_acc / g_t_cnt.clamp(min=1e-6)
        return (g_bar, z_t_list) if return_z_list else g_bar

    N = len(master_rows)
    # Build class-mass-normalized sampling probabilities (56% HU / 36% AI / 8% SOFT) + v2.4.0 Full Metadata Slices!
    probs = np.ones(N, dtype=np.float64)
    cls_id = np.zeros(N, dtype=np.int32)  # 0=HU, 1=AI, 2=SOFT
    hu_splice_idx = []
    hu_short_idx = []
    hu_long_idx = []
    ai_splice_idx = []
    _q4_kw_re = re.compile(r"(链接|优惠|券|私信|微信|加我|官网|旗舰店|购买|下单|评测|参数|配置|显卡|手机|耳机|教程|资料|课程|智能体|Agent|模型|代码|GitHub|b23\.tv|http)", re.I)
    for i, r in enumerate(master_rows):
        s8 = int(r.get("y_sub8", 0))
        isoft_i = int(r.get("is_soft_t2", 0))
        ya_i = float(r.get("y_ai", 0.0))
        hpr_i = int(r.get("has_pr", 0))
        ypr_i = float(r.get("y_pr", 0.0))
        pk_i = str(r.get("pack_id", ""))
        tlen = len(r["text"])
        if bool(args.v320_sampler):
            # L33 Balanced 512K v3.2.0 Sampler: calibrates enlarged Q1/Q3/Q4/D2a/D2b/D3/D4 pools so
            # 44K Pre-2022 long humans & 35K Q4 never starve short clean humans or skew >=300c AI:HU!
            if s8 == 2:
                probs[i] = 1.85  # ~10K Q3 pool (4.6x enlarged -> keeps eff_epochs <= 4.00 & Q3:Q1 ~ 1:1!)
            elif s8 == 6:
                probs[i] = 2.2  # ~11K Q1/Q2 AI+Promo pool (10.9x enlarged!)
            elif s8 == 5:
                probs[i] = 2.2  # ~16.5K D2a Hybrid/Long AI pool (75x enlarged!)
            elif s8 == 4:
                probs[i] = 1.4  # Stealth wild + D3 AI
            elif s8 == 1:
                probs[i] = 1.25  # Hard human
            elif s8 == 7:
                probs[i] = 1.0  # T2 soft midband
            if pk_i == "v320_D2b_pre2022_long_armor":
                # Keep 44K pre-2022 long armor balanced (~1.5:1 HU:AI on >=300c) while prioritizing >=600c!
                probs[i] = 1.15 if tlen >= 600 else 0.55
            elif pk_i == "v320_D1c_q4_brand_hn":
                probs[i] = 1.10
            elif pk_i == "v320_D4_antiai_quoted_hu":
                probs[i] = 1.75
            elif pk_i == "v320_D2b_modern_long_hu":
                probs[i] = 1.50
            if int(r.get("hard_neg", 0)) == 1 and pk_i == "":
                probs[i] = max(probs[i], 2.4)
            if int(r.get("has_quoted_ai", 0)) == 1:
                probs[i] = max(probs[i], 2.6)
            orig6 = str(r.get("eff_origin_6way", ""))
            if orig6 == "Script-Plugin-Bot":
                probs[i] = max(probs[i], 2.4)
            elif orig6 == "Human-Assisted":
                probs[i] = max(probs[i], 2.4)
            if ya_i >= 0.5 and isoft_i == 0 and tlen >= 260:
                probs[i] = max(probs[i], 2.2)
        else:
            if s8 == 2:
                probs[i] = 4.2  # Gentle Q3 oversampling (prevents overfitting while keeping strong Q3 visibility)
            elif s8 == 6:
                probs[i] = 3.5 if args.v300_sampler else 2.8  # Clean Q2 dual AI-promo
            elif s8 == 5:
                probs[i] = 2.5  # Long/Hybrid/Human-Assisted AI
            elif s8 == 4:
                probs[i] = 1.5  # Pack A..Q stealth wild AI
            elif s8 == 1:
                probs[i] = 1.6  # Hard human
            elif s8 == 7:
                probs[i] = 1.0  # T2 soft midband
            if int(r.get("hard_neg", 0)) == 1:
                probs[i] = max(probs[i], 3.1)  # v2.1.5 gold hard negative humans!
            if args.v300_sampler and hpr_i == 1 and ypr_i < 0.5 and isoft_i == 0 and ya_i < 0.5:
                if _q4_kw_re.search(str(r.get("text", ""))):
                    probs[i] = max(probs[i], 1.85)  # Clean non-promo brand/tech/link Q4 hard-negative visibility!
            orig6 = str(r.get("eff_origin_6way", ""))
            if orig6 == "Script-Plugin-Bot":
                probs[i] = max(probs[i], 2.9 if args.v300_sampler else 2.6)
            elif orig6 == "Human-Assisted":
                probs[i] = max(probs[i], 4.2 if args.v300_sampler else 3.6)
            if int(r.get("is_hybrid", 0)) == 1:
                probs[i] = max(probs[i], 2.8 if args.v300_sampler else 2.1)
            if int(r.get("has_quoted_ai", 0)) == 1:
                probs[i] = max(probs[i], 4.0 if args.v300_sampler else 3.5)
            if tlen > 300 and isoft_i == 0:
                probs[i] = min(3.8, probs[i] * 1.55)
            if args.v300_sampler and ya_i >= 0.5 and isoft_i == 0:
                if tlen >= 260:
                    probs[i] = max(probs[i], 2.2)
                if any(e in r["text"] for e in ("😊", "🐧", "✨", "🔥", "🎉", "💡")):
                    probs[i] = max(probs[i], 3.5)
        if int(r.get("is_targeted_v215", 0)) == 1:
            probs[i] *= 1.20  # targeted stealth AI & A4 parity!
        if isoft_i == 1:
            cls_id[i] = 2
        elif ya_i >= 0.5:
            cls_id[i] = 1
        else:
            cls_id[i] = 0
        if isoft_i == 0:
            if ya_i < 0.5 and 15 <= tlen <= 420:
                hu_splice_idx.append(i)
                if tlen <= 95:
                    hu_short_idx.append(i)
                if tlen >= 140:
                    hu_long_idx.append(i)
            elif ya_i >= 0.5 and 35 <= tlen <= 380:
                ai_splice_idx.append(i)
    hu_short_idx = hu_short_idx or hu_splice_idx
    hu_long_idx = hu_long_idx or hu_splice_idx
    for c_k, c_mass in ((0, 0.56), (1, 0.36), (2, 0.08)):
        cm = cls_id == c_k
        if bool(cm.any()):
            probs[cm] = probs[cm] / probs[cm].sum() * c_mass
    probs /= probs.sum()
    probs_cdf = np.cumsum(probs)
    probs_cdf[-1] = 1.0
    mined_hi_fp = np.zeros(N, dtype=np.float32)
    mined_hard_fn = np.zeros(N, dtype=np.float32)
    mined_pr_fp = np.zeros(N, dtype=np.float32)
    pin_cpu = device.type == "cuda"

    def _rebuild_probs_cdf(boost_fp: float = 4.5, boost_fn: float = 3.5, boost_pr_fp: float = 2.0) -> None:
        w = probs.copy()
        if bool((mined_hi_fp > 0.5).any()):
            w[mined_hi_fp > 0.5] *= boost_fp
        if bool((mined_hard_fn > 0.5).any()):
            w[mined_hard_fn > 0.5] *= boost_fn
        if bool((mined_pr_fp > 0.5).any()):
            w[mined_pr_fp > 0.5] *= boost_pr_fp
        for c_k, c_mass in ((0, 0.56), (1, 0.36), (2, 0.08)):
            cm = cls_id == c_k
            if bool(cm.any()):
                w[cm] = w[cm] / w[cm].sum() * c_mass
        w /= w.sum()
        c_new = np.cumsum(w)
        c_new[-1] = 1.0
        probs_cdf[:] = c_new

    def _run_online_train_hard_mining(max_scan: int = 320000, batch_size: int = 768) -> None:
        """100% Zero-Leakage Online Dual-Task Mining (AI Hard-FP/FN + Q4 Promo Hard-FP) on clean master_train."""
        t_m = time.time()
        clean_idx = [i for i, r in enumerate(master_rows) if int(r.get("is_soft_t2", 0)) == 0]
        if len(clean_idx) > max_scan:
            rng_m = random.Random(args.seed + 9191)
            clean_idx = sorted(rng_m.sample(clean_idx, max_scan))
        sub_rows = [master_rows[i] for i in clean_idx]
        p_tr = predict_v230_rows(model, sub_rows, fcache, tokenizer, device, batch_size=batch_size)
        z_dp = p_tr["logit_ai_deep"]
        z_r0 = p_tr["logit_ai_r0"]
        z_pr = p_tr["logit_pr_deep"]

        fp_cands = []
        fn_cands = []
        pr_fp_cands = []
        for k_i, g_idx in enumerate(clean_idx):
            ya = float(master_rows[g_idx]["y_ai"])
            hpr_i = int(master_rows[g_idx].get("has_pr", 0))
            ypr_i = float(master_rows[g_idx].get("y_pr", 0.0))
            hb = float(bridge["has_bridge"][g_idx]) > 0.5
            ta = float(bridge["t_ai"][g_idx])
            tp = float(bridge["t_pr"][g_idx])
            zd = float(z_dp[k_i])
            zr = float(z_r0[k_i])
            zp = float(z_pr[k_i])
            if ya < 0.5:
                is_q3_row = (hpr_i == 1 and ypr_i >= 0.5)
                fp_ta_thr = -0.5 if int(args.mine_max_fp) <= 400 else 0.5
                if (not hb or ta <= fp_ta_thr) and (zd > -1.0 or (is_q3_row and zd > -1.8)):
                    fp_cands.append((zd + (2.0 if is_q3_row else 0.0), g_idx))
            else:
                if (not hb or ta >= 0.0) and (zr < 0.0 or zd < 1.5):
                    score_fn = (1.5 - zd) + (1.2 if zr < 0.0 else 0.0)
                    fn_cands.append((score_fn, g_idx))
            # Q4 Promo Hard-FP mining: teacher-verified clean non-promo rows with high student promo logit!
            if hpr_i == 1 and ypr_i < 0.5 and (not hb or tp <= -0.5) and zp > -0.5:
                pr_fp_cands.append((zp, g_idx))
        fp_cands.sort(reverse=True)
        fn_cands.sort(reverse=True)
        pr_fp_cands.sort(reverse=True)
        mined_hi_fp.fill(0.0)
        mined_hard_fn.fill(0.0)
        mined_pr_fp.fill(0.0)
        n_fp = min(int(args.mine_max_fp), len(fp_cands))
        n_fn = min(int(args.mine_max_fn), len(fn_cands))
        n_pr_fp = min(int(args.mine_max_pr_fp), len(pr_fp_cands))
        for _, gi in fp_cands[:n_fp]:
            mined_hi_fp[gi] = 1.0
        for _, gi in fn_cands[:n_fn]:
            mined_hard_fn[gi] = 1.0
        for _, gi in pr_fp_cands[:n_pr_fp]:
            mined_pr_fp[gi] = 1.0
        _rebuild_probs_cdf(boost_fp=2.0, boost_fn=2.0, boost_pr_fp=2.0)
        print(
            f"[v3.1.0-DualMining] Scanned {len(clean_idx):,} clean train rows in {time.time()-t_m:.1f}s | "
            f"ai_fp={n_fp:,} (top_z={(fp_cands[0][0] if fp_cands else 0.0):.2f}) | ai_fn={n_fn:,} | "
            f"promo_q4_fp={n_pr_fp:,} (top_zp={(pr_fp_cands[0][0] if pr_fp_cands else 0.0):.2f})",
            flush=True,
        )

    def sample_batch_cpu(
        bs: int,
        splice_frac: float = 0.0,
        e1_p: float = 0.0,
        tokens_only: bool = False,
        extra_mode: str = "none",
        k_e1: int = 16,
        k_cf: int = 10,
        local_rng: Optional[random.Random] = None,
        local_np: Optional[np.random.Generator] = None,
    ):
        r_py = local_rng if local_rng is not None else rng
        u = local_np.random(bs) if local_np is not None else np.random.random(bs)
        idxs = np.searchsorted(probs_cdf, u, side="right").clip(0, N - 1).tolist()
        rows_b = []
        spans: List[Optional[Tuple[int, int]]] = []
        meta = {
            "y_ai": [], "is_soft": [], "has_pr": [], "y_pr": [], "sub8": [],
            "is_q3": [], "is_q2": [], "has_b": [], "t_ai": [], "t_pr": [], "orig_idx": [],
            "is_hi_fp": [], "is_hard_fn": [], "is_pr_hi_fp": [], "is_quoted_hu": [],
        }
        t_sub8_list = []
        for idx in idxs:
            r = master_rows[idx]
            txt = r["text"]
            ya = float(r.get("y_ai", 0.0))
            isoft = int(r.get("is_soft_t2", 0))
            hpr = int(r.get("has_pr", 0))
            ypr = float(r.get("y_pr", 0.0))
            s8 = int(r.get("y_sub8", 0))
            hb = float(bridge["has_bridge"][idx])
            tai = float(bridge["t_ai"][idx])
            tpr = float(bridge["t_pr"][idx])
            ts8 = bridge["t_sub8"][idx]
            sp_rng = None
            # v3.2.0: Read exact character-level gold `ai_char_spans` on D2a real-human-anchored hybrid long rows!
            raw_sp = r.get("ai_char_spans")
            if isinstance(raw_sp, list) and raw_sp and isinstance(raw_sp[0], (list, tuple)) and len(raw_sp[0]) == 2:
                _s0, _e0 = int(raw_sp[0][0]), int(raw_sp[0][1])
                if 0 <= _s0 < _e0 <= len(txt):
                    sp_rng = (_s0, _e0)

            if splice_frac > 0 and isoft == 0 and hpr == 0 and sp_rng is None and int(r.get("is_hybrid", 0)) == 0 and r_py.random() < splice_frac and hu_splice_idx and ai_splice_idx:
                smode = r_py.random()
                if smode < 0.35:
                    # Regime A (35%): Short-comment human opener + AI structured body (<=216c)
                    h1 = master_rows[r_py.choice(hu_short_idx)]["text"][:65]
                    a1 = master_rows[r_py.choice(ai_splice_idx)]["text"][:150]
                    c0 = len(h1) + 1
                    txt = f"{h1}\n{a1}"
                    sp_rng = (c0, c0 + len(a1))
                    ya = 1.0; s8 = 5; hb = 0.0
                elif smode < 0.55:
                    # Regime B-Mid (20%): Mid H-A-H seam (<=250c)
                    h1 = master_rows[r_py.choice(hu_splice_idx)]["text"][:70]
                    a1 = master_rows[r_py.choice(ai_splice_idx)]["text"][:110]
                    h2 = master_rows[r_py.choice(hu_splice_idx)]["text"][:70]
                    c0 = len(h1) + 1
                    txt = f"{h1}\n{a1}\n{h2}"
                    sp_rng = (c0, c0 + len(a1))
                    ya = 1.0; s8 = 5; hb = 0.0
                elif smode < 0.70:
                    # Regime B-Long (15%): Balanced Long H-A-H (<=372c, 35% AI core, 100% lossless in max_len=512!)
                    h1 = master_rows[r_py.choice(hu_long_idx)]["text"][:120]
                    a1 = master_rows[r_py.choice(ai_splice_idx)]["text"][:130]
                    h2 = master_rows[r_py.choice(hu_long_idx)]["text"][:120]
                    c0 = len(h1) + 1
                    txt = f"{h1}\n{a1}\n{h2}"
                    sp_rng = (c0, c0 + len(a1))
                    ya = 1.0; s8 = 5; hb = 0.0
                elif smode < 0.80:
                    # Regime B-XLong (10%, v3.1.0): Extra-Long H-A-H (380-465c, 100% lossless in max_len=512!)
                    h1 = master_rows[r_py.choice(hu_long_idx)]["text"][:145]
                    a1 = master_rows[r_py.choice(ai_splice_idx)]["text"][:170]
                    h2 = master_rows[r_py.choice(hu_long_idx)]["text"][:145]
                    c0 = len(h1) + 1
                    txt = f"{h1}\n{a1}\n{h2}"
                    sp_rng = (c0, c0 + len(a1))
                    ya = 1.0; s8 = 5; hb = 0.0
                else:
                    # Regime C (20%): Long hard-human multi-segment H-H placebo (<=380c, anti-changepoint FP!)
                    h1 = master_rows[r_py.choice(hu_long_idx)]["text"][:190]
                    h2 = master_rows[r_py.choice(hu_long_idx)]["text"][:190]
                    txt = f"{h1}\n{h2}"
                    sp_rng = (0, 0)
                    ya = 0.0; s8 = 1; hb = 0.0
            elif isoft == 0 and sp_rng is None:
                sp_rng = (0, len(txt)) if ya >= 0.5 else (0, 0)

            if e1_p > 0 and r_py.random() < e1_p:
                txt = apply_e1_aug(txt, r_py)
                sp_rng = None

            rows_b.append({"text": txt})
            spans.append(sp_rng)
            meta["y_ai"].append(ya)
            meta["is_soft"].append(float(isoft))
            meta["has_pr"].append(float(hpr))
            meta["y_pr"].append(ypr)
            meta["sub8"].append(s8)
            meta["is_q3"].append(1.0 if (hpr == 1 and ypr >= 0.5 and ya < 0.5 and isoft == 0) else 0.0)
            meta["is_q2"].append(1.0 if (hpr == 1 and ypr >= 0.5 and ya >= 0.5 and isoft == 0) else 0.0)
            meta["has_b"].append(hb)
            meta["t_ai"].append(tai)
            meta["t_pr"].append(tpr)
            meta["orig_idx"].append(idx)
            meta["is_hi_fp"].append(float(mined_hi_fp[idx]) if (isoft == 0 and ya < 0.5) else 0.0)
            meta["is_hard_fn"].append(float(mined_hard_fn[idx]) if (isoft == 0 and ya >= 0.5) else 0.0)
            meta["is_pr_hi_fp"].append(float(mined_pr_fp[idx]) if (isoft == 0 and hpr == 1 and ypr < 0.5) else 0.0)
            meta["is_quoted_hu"].append(1.0 if (int(r.get("has_quoted_ai", 0)) == 1 and isoft == 0 and ya < 0.5) else 0.0)
            t_sub8_list.append(ts8)

        if tokens_only and getattr(fcache, "rust_fe", None) is not None:
            clean = [canonicalize_v230(r["text"]) for r in rows_b]
            d_rs = fcache.rust_fe.extract_batch_numpy(
                clean, need_bpe=True, use_oof_charlm=False, need_quote_scope=need_ts12, already_canonical=True, need_r0=False,
            )
            bk_s1 = {"ids": torch.from_numpy(d_rs["ids"]), "msk": torch.from_numpy(d_rs["msk"])}
            if need_ts12:
                bk_s1["loc"] = torch.from_numpy(d_rs["loc"])
                bk_s1["qsc"] = torch.from_numpy(d_rs["qsc"])
                bk_s1["eg"] = torch.from_numpy(d_rs["eg"])
                ids_np, msk_np, span_np, has_span_np, side_np, eg_np = _ids_from_rust_bk(
                    bk_s1, clean, tokenizer, max_len=model.max_len, ai_char_spans=spans, need_tok_side12=True,
                )
                if ts_dim >= 20:
                    from .v320_spec import augment_tok_side12_to_20
                    side_np = augment_tok_side12_to_20(side_np, msk_np, clean_texts=clean)
                tens = {
                    "input_ids": torch.from_numpy(ids_np),
                    "attn_mask": torch.from_numpy(msk_np),
                    "span_mask": torch.from_numpy(span_np),
                    "has_span": torch.from_numpy(has_span_np),
                    "tok_side12": torch.from_numpy(side_np),
                    "eg_ids": torch.from_numpy(eg_np),
                }
            else:
                ids_np, msk_np, span_np, has_span_np = _ids_from_rust_bk(
                    bk_s1, clean, tokenizer, max_len=model.max_len, ai_char_spans=spans, need_tok_side12=False,
                )
                tens = {
                    "input_ids": torch.from_numpy(ids_np),
                    "attn_mask": torch.from_numpy(msk_np),
                    "span_mask": torch.from_numpy(span_np),
                    "has_span": torch.from_numpy(has_span_np),
                }
            if pin_cpu:
                tens = {k: v.pin_memory() for k, v in tens.items()}
        elif tokens_only and (not need_ts12):
            clean = [canonicalize_v230(r["text"]) for r in rows_b]
            ids_np, msk_np, span_np, has_span_np = encode_v230_tokens_with_span_mask(
                tokenizer, clean, max_len=model.max_len, ai_char_spans=spans
            )
            tens = {
                "input_ids": torch.from_numpy(ids_np),
                "attn_mask": torch.from_numpy(msk_np),
                "span_mask": torch.from_numpy(span_np),
                "has_span": torch.from_numpy(has_span_np),
            }
        else:
            tens = prepare_v230_batch_cpu(
                rows_b, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
                ai_char_spans=spans, pin_mem=pin_cpu, need_tok_side12=need_ts12, tok_side_dim=ts_dim,
            )
        for k, v in meta.items():
            dt = torch.long if k in ("sub8", "orig_idx") else torch.float32
            t_m = torch.tensor(v, dtype=dt)
            tens[k] = t_m.pin_memory() if pin_cpu else t_m
        ts8_t = torch.from_numpy(np.stack(t_sub8_list, 0))
        tens["t_sub8"] = ts8_t.pin_memory() if pin_cpu else ts8_t

        extra = None
        if extra_mode == "e1":
            ke = min(k_e1, len(rows_b))
            twin_rows = [{"text": apply_e1_aug(rows_b[j]["text"], r_py)} for j in range(ke)]
            extra = ("e1", ke, prepare_v230_batch_cpu(twin_rows, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3, pin_mem=pin_cpu, need_tok_side12=need_ts12, tok_side_dim=ts_dim))
        elif extra_mode == "cf" and cf_pairs:
            kc = min(k_cf, len(cf_pairs))
            ps_b = [cf_pairs[r_py.randrange(len(cf_pairs))] for _ in range(kc)]
            cf_rows_b = [{"text": p["ai_text"]} for p in ps_b] + [{"text": p["human_text"]} for p in ps_b]
            pw = torch.tensor([float(p.get("pair_weight", 1.0)) for p in ps_b], dtype=torch.float32)
            pr_cf_m = torch.tensor([1.0 if str(p.get("target_axis", "")) == "promo" else 0.0 for p in ps_b], dtype=torch.float32)
            extra = ("cf", kc, pw.pin_memory() if pin_cpu else pw, pr_cf_m.pin_memory() if pin_cpu else pr_cf_m, prepare_v230_batch_cpu(cf_rows_b, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3, pin_mem=pin_cpu, need_tok_side12=need_ts12, tok_side_dim=ts_dim))
        return tens, extra

    def _stage_prefetch(total_steps: int, seed_off: int, fn):
        # Thread-safe deterministic per-step RNG so multi-worker ThreadPoolExecutor never races on shared RNG!
        def _step_fn(st: int):
            s_i = args.seed + seed_off + st * 131
            return fn(st, random.Random(s_i), np.random.default_rng(s_i))
        return _AsyncBatchPrefetcher(_step_fn, total_steps=total_steps, maxsize=16, n_workers=8)

    # =========================================================================
    # STAGE 0: R0-StarRep-ASP Pre-Training (or Seam-Only Probe Warmup on Warm-Start!)
    # =========================================================================
    s0_splice = 0.16 if (bool(args.s0_seam_only) or getattr(model, "use_r0_seam", False)) else 0.0
    s0_seam_only = bool(args.s0_seam_only) and getattr(model, "use_r0_seam", False) and (model.rung0.char_span_logit is not None)
    print(f"\n========== [Stage 0] R0-StarRep-ASP Pre-Train ({args.s0_steps} steps, splice={s0_splice}, seam_only={s0_seam_only}) ==========", flush=True)
    if s0_seam_only:
        for p in model.rung0.parameters():
            p.requires_grad_(False)
        s0_seam_params = list(model.rung0.char_span_logit.parameters())
        if getattr(model.rung0, "char_span_pr_logit", None) is not None:
            s0_seam_params.extend(list(model.rung0.char_span_pr_logit.parameters()))
        for p in s0_seam_params:
            p.requires_grad_(True)
        opt_r0 = _make_adamw(s0_seam_params, lr=3.0e-3, weight_decay=1e-4)
    else:
        opt_r0 = _make_adamw(model.rung0.parameters(), lr=2.5e-3, weight_decay=1e-4)
    model.train()
    opt_r0.zero_grad(set_to_none=True)
    for raw_step, (b_cpu, _) in _stage_prefetch(args.s0_steps * ga, 1001, lambda st, rr, rn: sample_batch_cpu(args.batch_size * 2, splice_frac=s0_splice, e1_p=0.20, local_rng=rr, local_np=rn)):
        opt_step = (raw_step - 1) // ga + 1
        is_step_start = ((raw_step - 1) % ga == 0)
        is_step_end = (raw_step % ga == 0)
        b = _batch_to_device(b_cpu, device)
        if is_step_start:
            prog = opt_step / float(max(1, args.s0_steps))
            for pg in opt_r0.param_groups:
                pg["lr"] = (3.0e-3 if s0_seam_only else 2.5e-3) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_r0.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r0 = model.rung0(b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"])
            la = r0["logit_ai_r0"]; lp = r0["logit_pr_r0"]
            l_r0_sp = la.new_tensor(0.0)
            if "r0_z_span" in r0 and "r0_span_mask" in b and "has_r0_span" in b:
                hs_r0 = b["has_r0_span"] > 0.5
                if bool(hs_r0.any()):
                    cm_w = b["cm"][hs_r0]
                    l_r0_sp = (F.binary_cross_entropy_with_logits(r0["r0_z_span"][hs_r0], b["r0_span_mask"][hs_r0], reduction="none") * cm_w).sum() / (cm_w.sum() + 1e-6)
            l_r0_pr_sp = la.new_tensor(0.0)
            if "r0_pr_z_span" in r0 and bool((b["has_pr"] > 0.5).any()):
                hpr_m = b["has_pr"] > 0.5
                cm_pr = b["cm"][hpr_m]
                y_pr_seq = b["y_pr"][hpr_m].unsqueeze(1).expand_as(r0["r0_pr_z_span"][hpr_m])
                l_r0_pr_sp = (F.binary_cross_entropy_with_logits(r0["r0_pr_z_span"][hpr_m], y_pr_seq, reduction="none") * cm_pr).sum() / (cm_pr.sum() + 1e-6)
            if s0_seam_only:
                loss = l_r0_sp + 0.5 * l_r0_pr_sp
            else:
                l_ai = F.binary_cross_entropy_with_logits(la, b["y_ai"])
                l_kd = (F.binary_cross_entropy_with_logits(la / 1.5, torch.sigmoid(b["t_ai"] / 1.5), reduction="none") * 2.25 * b["has_b"]).sum() / (b["has_b"].sum() + 1e-6)
                l_pr = (F.binary_cross_entropy_with_logits(lp, b["y_pr"], reduction="none") * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6)
                y_safe = ((b["y_ai"] < 0.25) & (b["is_soft"] < 0.5)).float()
                w_apd = torch.where(b["y_ai"] >= 0.5, torch.full_like(y_safe, 4.0), torch.ones_like(y_safe))
                with torch.amp.autocast("cuda", enabled=False):
                    l_apd = (F.binary_cross_entropy(r0["p_apd_safe"].float().clamp(1e-5, 1.0 - 1e-5), y_safe.float(), reduction="none") * w_apd.float()).mean()
                loss = l_ai + 0.45 * l_kd + 0.60 * l_pr + 0.35 * l_apd + 0.25 * l_r0_sp + 0.20 * l_r0_pr_sp
        (loss / float(ga)).backward()
        if is_step_end:
            torch.nn.utils.clip_grad_norm_(model.rung0.char_span_logit.parameters() if s0_seam_only else model.rung0.parameters(), 1.0)
            opt_r0.step()
            if opt_step % 400 == 0 or opt_step == args.s0_steps:
                p_cal = predict_v230_rows(model, cal_rows, fcache, tokenizer, device, eval_cache=cal_eval_cache)
                ev = eval_cal_summary(p_cal, cal_rows, "fit")
                print(f"[Stage0 step={opt_step}/{args.s0_steps}] loss={loss.item():.4f} | R0_fit={ev['r0']}", flush=True)
                model.train()

    # Freeze R0 during Stage 1 & 2 (re-distilled in Stage 3 PostDeep-R0!)
    for p in model.rung0.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # STAGE 1: Head-Free Geometry-Only Backbone Pre-Distillation (Cooper NeurReps'25!)
    # =========================================================================
    print(f"\n========== [Stage 1] Head-Free Geometry Pre-Distillation ({args.s1_steps} steps) ==========", flush=True)
    bb_params = [
        p for n, p in model.named_parameters()
        if n.startswith(("word_emb_", "pos_emb", "emb_ln", "emb_norm", "registers", "blocks.", "final_norm", "train_aux_emb128"))
    ]
    tok_side_params = [p for n, p in model.named_parameters() if n.startswith(("tok_side_", "engram_"))]
    s1_lr = 1.0e-4 if getattr(model, "is_electra_hybrid", False) else 5.0e-4
    s1_pgs = [{"params": bb_params, "lr": s1_lr, "weight_decay": 0.01}]
    if tok_side_params:
        s1_pgs.append({"params": tok_side_params, "lr": s1_lr * 3.0, "weight_decay": 0.005})
    opt_s1 = _make_adamw(s1_pgs)
    model.train()
    t_s1 = time.time()
    opt_s1.zero_grad(set_to_none=True)
    for raw_step, (b_cpu, _) in _stage_prefetch(args.s1_steps * ga, 2002, lambda st, rr, rn: sample_batch_cpu(args.batch_size, splice_frac=0.0, e1_p=0.15, tokens_only=True, local_rng=rr, local_np=rn)):
        opt_step = (raw_step - 1) // ga + 1
        is_step_start = ((raw_step - 1) % ga == 0)
        is_step_end = (raw_step % ga == 0)
        b = _batch_to_device(b_cpu, device)
        if is_step_start:
            prog = opt_step / float(max(1, args.s1_steps))
            warm = min(1.0, opt_step / 120.0)
            for pg_i, pg in enumerate(opt_s1.param_groups):
                pg["lr"] = (s1_lr * (3.0 if pg_i == 1 else 1.0)) * warm * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_s1.zero_grad(set_to_none=True)
        g_t_bar, z_t_list = _compute_gt_bar_gpu(b["orig_idx"], return_z_list=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_last, _, _ = model.forward_backbone(b["input_ids"], b["attn_mask"], tok_side12=b.get("tok_side12"), eg_ids=b.get("eg_ids"))
            m_tok = b["attn_mask"].unsqueeze(-1).to(h_last.dtype)
            h_mean = (h_last * m_tok).sum(dim=1) / m_tok.sum(dim=1).clamp(min=1.0)
            z_s = F.normalize(model.train_aux_emb128(h_mean).float(), dim=-1, eps=1e-6)
            l_gram, l_resim = gram_and_resim_loss(z_s, g_t_bar, margin=0.015)
            l_con = detective_multilevel_contrastive(z_s, b["sub8"], (b["y_ai"] >= 0.5).long(), temp=0.14)
            z_t_mean = F.normalize(sum(z_t_list), dim=-1, eps=1e-6)
            l_cos = (1.0 - (z_s * z_t_mean).sum(dim=-1)).mean()
            loss = 1.2 * l_gram + 1.0 * l_resim + 0.35 * l_cos + 0.25 * l_con
        (loss / float(ga)).backward()
        if is_step_end:
            torch.nn.utils.clip_grad_norm_(bb_params + tok_side_params, 1.0)
            opt_s1.step()
            if opt_step % 200 == 0 or opt_step == args.s1_steps:
                print(f"[Stage1-Geom step={opt_step}/{args.s1_steps}] loss={loss.item():.4f} gram={l_gram.item():.4f} resim={l_resim.item():.4f} con={l_con.item():.4f} dt={time.time()-t_s1:.1f}s", flush=True)
                t_s1 = time.time()

    # =========================================================================
    # STAGE 2a: LP-FT Head Warmup (Backbone Frozen!)
    # =========================================================================
    print(f"\n========== [Stage 2a] LP-FT Clean Head Warmup ({args.s2a_steps} steps) ==========", flush=True)
    cadence_params = [
        p for n, p in model.named_parameters()
        if n.startswith(("cadence_stream.", "ai_head.blk_cp."))
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if n.startswith(("ai_head.", "pr_head.", "t1_", "train_aux_sub8.", "eba_", "depth_router."))
        and not n.startswith("ai_head.blk_cp.")
    ]
    # Q5 Hard Invariant: ZERO orphaned non-rung0 parameters allowed!
    _covered_ids = {id(p) for p in (bb_params + tok_side_params + cadence_params + head_params)}
    _orphans = [n for n, p in model.named_parameters() if (not n.startswith("rung0.")) and (id(p) not in _covered_ids)]
    assert not _orphans, f"[Q5 Guard] Orphaned parameters excluded from optimizer: {_orphans}"

    def _compute_blk_cp_loss(o_dict: Dict[str, torch.Tensor], b_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        tot_cp = o_dict["logit_ai_deep"].new_tensor(0.0)
        if float(args.jepa_aux_w) > 0.0 and "jepa_e1" in o_dict:
            from .v320_train_infra import compute_block_jepa_aux_loss
            tot_cp = tot_cp + float(args.jepa_aux_w) * compute_block_jepa_aux_loss(
                o_dict, span_mask=b_dict.get("span_mask"), has_span=b_dict.get("has_span"),
            )
        if "z_blk" not in o_dict or "w_blk" not in o_dict or float(args.blk_cp_w) <= 0.0:
            return tot_cp
        hs_m = b_dict["has_span"] > 0.5
        if not bool(hs_m.any()):
            return tot_cp
        y_blk = torch.bmm(o_dict["w_blk"][hs_m].float(), b_dict["span_mask"][hs_m].float().unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
        bce_blk = F.binary_cross_entropy_with_logits(o_dict["z_blk"][hs_m].float(), y_blk, reduction="none").mean(dim=-1)
        # Upweight true Human<->AI changepoint rows (H-A / H-A-H / B-XLong seams) by 3.0x over uniform rows!
        is_seam = (y_blk.amax(dim=-1) - y_blk.amin(dim=-1)) > 0.25
        w_row = torch.where(is_seam, torch.full_like(bce_blk, 3.0), torch.ones_like(bce_blk))
        return tot_cp + (bce_blk * w_row).sum() / (w_row.sum() + 1e-6)

    def _compute_lex_drop_loss(o_base: Dict[str, torch.Tensor], b_dict: Dict[str, torch.Tensor], k_lex: int = 16) -> torch.Tensor:
        la_base = o_base["logit_ai_deep"]
        if float(args.lex_drop_w) <= 0.0 or float(args.lex_drop_p) <= 0.0:
            return la_base.new_tensor(0.0)
        k = min(int(k_lex), int(la_base.shape[0]))
        if k < 2:
            return la_base.new_tensor(0.0)
        ids_sub = b_dict["input_ids"][:k]
        msk_sub = b_dict["attn_mask"][:k]
        drop_m = is_content_tok_gpu[ids_sub.clamp(0, is_content_tok_gpu.shape[0] - 1)] & (msk_sub > 0.5)
        drop_m = drop_m & (torch.rand_like(msk_sub, dtype=torch.float32) < float(args.lex_drop_p))
        if not bool(drop_m.any()):
            return la_base.new_tensor(0.0)
        ids_drop = torch.where(drop_m, torch.full_like(ids_sub, _lex_drop_id), ids_sub)
        ts_sub = b_dict["tok_side12"][:k] if "tok_side12" in b_dict else None
        eg_sub = torch.where(drop_m, torch.zeros_like(b_dict["eg_ids"][:k]), b_dict["eg_ids"][:k]) if "eg_ids" in b_dict else None
        # Fast direct backbone + depth_router + cadence_stream + ai_head path (skips frozen rung0, pr_head, t1_heads & eba!)
        h_ld, sk_ld, _ = model.forward_backbone(ids_drop, msk_sub, tok_side12=ts_sub, eg_ids=eg_sub)
        m_ld = msk_sub.unsqueeze(-1).to(h_ld.dtype)
        if getattr(model, "depth_router", None) is not None:
            sk_ld = model.depth_router(sk_ld, m_ld, b_dict["m7_surf8"][:k], b_dict["style56"][:k])
        r0_s5 = None
        if getattr(model, "use_r0_seam", False) and "r0_local4" in o_base:
            r0_s5 = torch.cat([o_base["r0_local4"][:k].detach(), o_base["logit_ai_r0"][:k].detach().clamp(-10.0, 10.0).unsqueeze(-1)], dim=-1)
        h_cad_ld = None
        if getattr(model, "use_cadence_cp", False) and model.cadence_stream is not None:
            _tsd_ld = int(getattr(model, "tok_side_dim", 12))
            ts_in = ts_sub if ts_sub is not None else h_ld.new_zeros((h_ld.shape[0], h_ld.shape[1], _tsd_ld))
            h_cad_ld = model.cadence_stream(ts_in, m_ld)
        ai_ld = model.ai_head(
            sk_ld, m_ld, b_dict["style56"][:k], b_dict["m6_ph16"][:k], b_dict["m7_surf8"][:k], b_dict["m7_uisr64"][:k],
            o_base["z_char"][:k].detach(), r0_seam5=r0_s5, h_cad=h_cad_ld,
        )
        z1 = la_base[:k].float().detach()
        z2 = ai_ld["logit_ai"].float()
        p1 = torch.sigmoid(z1).clamp(1e-5, 1.0 - 1e-5)
        p2 = torch.sigmoid(z2).clamp(1e-5, 1.0 - 1e-5)
        sym_kl = 0.5 * (p1 * torch.log(p1 / p2) + (1 - p1) * torch.log((1 - p1) / (1 - p2)) + p2 * torch.log(p2 / p1) + (1 - p2) * torch.log((1 - p2) / (1 - p1))).mean()
        return sym_kl + 0.15 * F.smooth_l1_loss(z2.clamp(-8, 8), z1.clamp(-8, 8))

    s2a_params = head_params + cadence_params
    opt_2a = _make_adamw(s2a_params, lr=8.0e-4, weight_decay=1e-3)
    opt_2a.zero_grad(set_to_none=True)
    for raw_step, (b_cpu, _) in _stage_prefetch(args.s2a_steps * ga, 3003, lambda st, rr, rn: sample_batch_cpu(args.batch_size, splice_frac=0.12, e1_p=0.18, local_rng=rr, local_np=rn)):
        is_step_start = ((raw_step - 1) % ga == 0)
        is_step_end = (raw_step % ga == 0)
        b = _batch_to_device(b_cpu, device)
        if is_step_start:
            opt_2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(
                b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                return_aux=True, detach_backbone_for_heads=True, tok_side12=b.get("tok_side12"), eg_ids=b.get("eg_ids"),
            )
            l_ai = F.binary_cross_entropy_with_logits(o["logit_ai_deep"], b["y_ai"])
            w_pr_2a = b["has_pr"] * (1.0 + 1.8 * b["y_pr"])
            l_pr = (F.binary_cross_entropy_with_logits(o["logit_pr_deep"], b["y_pr"], reduction="none") * w_pr_2a).sum() / (w_pr_2a.sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else l_ai.new_tensor(0.0)
            hb_pr_2a = b["has_b"] * b["has_pr"]
            l_kd_pr_2a = (F.binary_cross_entropy_with_logits(o["logit_pr_deep"] / 1.5, torch.sigmoid(b["t_pr"] / 1.5), reduction="none") * 2.25 * hb_pr_2a).sum() / (hb_pr_2a.sum() + 1e-6) if bool((hb_pr_2a > 0.5).any()) else l_ai.new_tensor(0.0)
            l_pr_pauc_2a, l_pr_rkd_2a, l_pr_hn_2a, _ = compute_promo_ranking_and_hn_loss(
                o["logit_pr_deep"], b["y_pr"], b["has_pr"], b["has_b"], b["t_pr"],
                pr_pauc_w=float(args.pr_pauc_w), pr_rkd_w=float(args.pr_rkd_w), pr_hn_cap_w=float(args.pr_hn_cap_w),
            )
            l_t1 = F.binary_cross_entropy_with_logits(o["logit_ai_t1"], b["y_ai"]) + 0.5 * (F.binary_cross_entropy_with_logits(o["logit_pr_t1"], b["y_pr"], reduction="none") * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6)
            l_s8 = F.cross_entropy(o["logit_sub8"], b["sub8"], label_smoothing=0.03)
            l_blk_2a = _compute_blk_cp_loss(o, b)
            loss = (
                l_ai + 1.00 * l_pr + 0.55 * l_kd_pr_2a
                + 0.5 * float(args.pr_pauc_w) * l_pr_pauc_2a
                + 0.5 * float(args.pr_rkd_w) * l_pr_rkd_2a
                + 0.5 * float(args.pr_hn_cap_w) * l_pr_hn_2a
                + 0.25 * l_t1 + 0.20 * l_s8 + float(args.blk_cp_w) * l_blk_2a
            )
        (loss / float(ga)).backward()
        if is_step_end:
            torch.nn.utils.clip_grad_norm_(s2a_params, 1.0)
            opt_2a.step()
    if int(args.s2a_steps) > 0:
        p_cal = predict_v230_rows(model, cal_rows, fcache, tokenizer, device, eval_cache=cal_eval_cache)
        ev2a = eval_cal_summary(p_cal, cal_rows, "fit")
        print(f"[Stage2a-LP DONE] fit_sel={ev2a['sel']:.5f} deep={ev2a['deep']} promo={ev2a['promo']}", flush=True)

    # =========================================================================
    # STAGE 2b: One-Way Gated Dual-Bridge Joint Polish + All 5 Detector Losses
    # =========================================================================
    print(f"\n========== [Stage 2b] Gated Dual-Teacher Joint Polish ({args.s2b_steps} steps) ==========", flush=True)
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("rung0."))
    pg_2b = [
        {"params": bb_params, "lr": 1.6e-4, "weight_decay": 0.01, "pg_name": "bb"},
        {"params": head_params, "lr": 3.5e-4, "weight_decay": 0.005, "pg_name": "head"},
    ]
    if tok_side_params:
        pg_2b.append({"params": tok_side_params, "lr": 2.5e-4, "weight_decay": 0.005, "pg_name": "tok_side"})
    if cadence_params:
        pg_2b.append({"params": cadence_params, "lr": 3.5e-4, "weight_decay": 0.005, "pg_name": "cadence"})
    opt_2b = _make_adamw(pg_2b)
    # Keep EMA on GPU FP32 (~42 MB!) -> ZERO GPU-to-CPU sync stalls per step!
    ema_gpu = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    ema_keys = list(ema_gpu.keys())
    ema_vals = [ema_gpu[k] for k in ema_keys]
    best_sel = -1.0
    best_2b_sd = None
    min_save_step = int(args.min_save_step) if int(args.min_save_step) >= 0 else (200 if bool(args.mine_hard_errors) else 0)
    if bool(args.smoke_test):
        min_save_step = 0
    l2sp_pairs: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if (int(args.s2b_steps) > 0 or int(args.s2c_steps) > 0) and args.init_ckpt and Path(args.init_ckpt).is_file():
        p_init = predict_v230_rows(model, cal_rows, fcache, tokenizer, device, eval_cache=cal_eval_cache)
        ev0 = _eval_fit_summary(p_init, cal_rows, "fit")
        ev0_c = eval_cal_summary(p_init, cal_rows, "cert")
        if min_save_step <= 0:
            best_sel = ev0["sel"]
            best_2b_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[Stage2b step=0/init] FIT sel={ev0['sel']:.5f} deep={ev0['deep']} pr={ev0.get('promo',{}).get('pr_auc',0.0):.4f} | CERT deep={ev0_c['deep']} pr={ev0_c.get('promo',{}).get('pr_auc',0.0):.4f} (min_save_step={min_save_step})", flush=True)
        if float(args.l2sp_w) > 0.0:
            l2sp_src = list(bb_params)
            if loaded_tok_side:
                l2sp_src.extend(tok_side_params)
            if loaded_cadence:
                l2sp_src.extend(cadence_params)
            if loaded_rich_promo:
                l2sp_src.extend([p for n, p in model.named_parameters() if n.startswith("pr_head.")])
            l2sp_pairs = [(p, p.detach().clone()) for p in l2sp_src if p.requires_grad]
            print(f"[v3.1.0-L2SP] Anchored {len(l2sp_pairs)} tensors (incl_tok_side={loaded_tok_side}, incl_cadence={loaded_cadence}, incl_rich_promo={loaded_rich_promo}) with l2sp_w={args.l2sp_w}", flush=True)
    if bool(args.mine_hard_errors):
        _run_online_train_hard_mining(max_scan=int(args.mine_max_scan), batch_size=int(args.mine_bs))

    if multi_ema_decays and (int(args.s2b_steps) > 0 or int(args.s2c_steps) > 0):
        multi_ema_pool = VramMultiEmaSoupV320(model, decays=multi_ema_decays, max_snapshots=6)
        print(f"[TensorLeap-MultiEMA] Armed {len(multi_ema_decays)} GPU EMA tracks {multi_ema_decays} + VRAM snapshot pool", flush=True)

    model.train()
    t_2b = time.time()
    e1_k_micro = max(2, int(args.e1_k) // ga)
    cf_k_micro = max(2, int(args.cf_k) // ga)
    opt_2b.zero_grad(set_to_none=True)
    loss_2b_acc = 0.0
    q_noise_inj = None
    if float(args.q_noise_kappa) > 0.0:
        from .v320_train_infra import QuantScaleNoiseInjectorV320
        q_noise_inj = QuantScaleNoiseInjectorV320(gs=64)
        print(f"[v3.2.0 WS-2 Q-Noise] Armed (kappa={float(args.q_noise_kappa):.3f}, active final 20% Stage2b + Stage2c)", flush=True)
    canary_stopper = None
    if str(args.canary_baseline_json).strip():
        _cb_path = Path(str(args.canary_baseline_json).strip())
        if _cb_path.is_file():
            from .v320_train_infra import CanaryEarlyStopperV320
            _cb_raw = json.loads(_cb_path.read_text(encoding="utf-8"))
            canary_stopper = CanaryEarlyStopperV320(baseline_curve=_cb_raw.get("curve", _cb_raw))
            print(f"[v3.2.0 L28 Canary] Armed from {_cb_path.name} ({len(canary_stopper.baseline_curve)} checkpoints)", flush=True)
    for raw_step, (b_cpu, extra) in _stage_prefetch(
        args.s2b_steps * ga,
        4004,
        lambda st, rr, rn: sample_batch_cpu(
            args.batch_size, splice_frac=float(args.splice_frac), e1_p=0.22,
            extra_mode=("e1" if (((st - 1) // ga + 1) % 2 == 0) else ("cf" if cf_pairs else "none")),
            k_e1=e1_k_micro, k_cf=cf_k_micro, local_rng=rr, local_np=rn,
        ),
    ):
        opt_step = (raw_step - 1) // ga + 1
        is_step_start = ((raw_step - 1) % ga == 0)
        is_step_end = (raw_step % ga == 0)
        b = _batch_to_device(b_cpu, device)
        prog = opt_step / float(max(1, args.s2b_steps))
        if is_step_start:
            warm = min(1.0, opt_step / 150.0)
            mult = warm * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_2b.param_groups:
                pn = pg.get("pg_name", "")
                if pn == "bb":
                    pg["lr"] = float(args.bb_lr) * mult
                elif pn == "head":
                    pg["lr"] = float(args.bb_lr) * 2.4 * mult
                elif pn == "tok_side":
                    if loaded_tok_side:
                        ts_lr = float(args.bb_lr) * 2.0
                    elif args.init_ckpt and Path(args.init_ckpt).is_file():
                        ts_lr = max(1.8e-4, float(args.bb_lr) * 6.0)
                    else:
                        ts_lr = float(args.bb_lr) * 2.5
                    pg["lr"] = ts_lr * mult
                elif pn == "cadence":
                    if loaded_cadence:
                        cad_lr = float(args.bb_lr) * 2.4
                    elif args.init_ckpt and Path(args.init_ckpt).is_file():
                        cad_lr = max(2.0e-4, float(args.bb_lr) * 5.0)
                    else:
                        cad_lr = float(args.bb_lr) * 2.8
                    pg["lr"] = cad_lr * mult
            opt_2b.zero_grad(set_to_none=True)
            loss_2b_acc = 0.0
        kd_alpha = 0.85 - 0.35 * prog
        g_t_bar = _compute_gt_bar_gpu(b["orig_idx"], return_z_list=False)

        _qnoise_active_2b = bool(q_noise_inj is not None and prog >= 0.80)
        if _qnoise_active_2b:
            q_noise_inj.inject(model, kappa=float(args.q_noise_kappa))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(
                b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                return_aux=True, detach_backbone_for_heads=False, tok_side12=b.get("tok_side12"), eg_ids=b.get("eg_ids"),
            )
            la = o["logit_ai_deep"]
            lp = o["logit_pr_deep"]

            # 1. Clean T0 + T2 AI & Promo + Balanced Q3 Margin & Decoupled Non-Q3 Hard-Human Tail Barriers
            w_ai = torch.where(b["is_soft"] > 0.5, torch.full_like(b["y_ai"], 0.85), torch.ones_like(b["y_ai"]))
            w_ai = w_ai + 1.8 * b["is_q3"] + 0.6 * b["is_q2"]
            l_ai = (F.binary_cross_entropy_with_logits(la, b["y_ai"], reduction="none") * w_ai).mean()
            la_q3c = la.float().clamp(-6.0, 6.0)
            l_q3 = ((0.65 * F.softplus(1.90 + la_q3c) + 0.25 * (F.relu(la_q3c + 0.90).clamp(max=2.5) ** 2)) * b["is_q3"]).sum() / (b["is_q3"].sum() + 1e-6) if bool((b["is_q3"] > 0.5).any()) else la.new_tensor(0.0)
            l_q23 = la.new_tensor(0.0)
            hu_clean = (b["y_ai"] < 0.5) & (b["is_soft"] < 0.5)
            hu_nonq3 = hu_clean & (b["is_q3"] < 0.5)
            if int(hu_nonq3.sum().item()) >= 4 and float(args.hu_tail_w) > 0.0:
                hu_lg = la[hu_nonq3].clamp(-6.0, 8.0)
                hu_w = torch.where(b["sub8"][hu_nonq3] == 1, torch.full_like(hu_lg, 1.8), torch.ones_like(hu_lg))
                hu_w = hu_w + 1.2 * b["is_quoted_hu"][hu_nonq3]
                per_hu = F.softplus(1.35 + hu_lg) * hu_w
                k_top = max(3, int(hu_lg.numel() * 0.30))
                k_ext = max(3, int(hu_lg.numel() * 0.10))
                ext_pen = (F.relu(hu_lg + 0.85).clamp(max=3.0) ** 2) * hu_w
                l_hu_tail = (
                    0.45 * torch.topk(per_hu, k=k_top).values.mean()
                    + 0.65 * torch.topk(ext_pen, k=k_ext).values.mean()
                )
            else:
                l_hu_tail = la.new_tensor(0.0)
            w_pr = b["has_pr"] * (1.0 + 1.8 * b["y_pr"])
            l_pr = (F.binary_cross_entropy_with_logits(lp, b["y_pr"], reduction="none") * w_pr).sum() / (w_pr.sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else la.new_tensor(0.0)

            # 2. One-Way Margin-Preserving Gated Dual-Bridge KD!
            t_p = torch.sigmoid(b["t_ai"])
            t_agrees_t0 = ((b["y_ai"] >= 0.5) & (b["t_ai"] >= 0.0)) | ((b["y_ai"] < 0.5) & (b["t_ai"] <= 0.0))
            t_agrees_t2 = (t_p - b["y_ai"]).abs() <= 0.18
            t_valid = torch.where(b["is_soft"] > 0.5, t_agrees_t2, t_agrees_t0).float() * b["has_b"]
            t_bce = F.binary_cross_entropy_with_logits(b["t_ai"], b["y_ai"], reduction="none")
            s_bce = F.binary_cross_entropy_with_logits(la.detach(), b["y_ai"], reduction="none")
            ow_gate = torch.where(b["is_soft"] > 0.5, torch.ones_like(t_valid), (t_bce <= s_bce + 0.35).float()) * t_valid * (1.0 - b["is_q3"])
            l_kd_ai = (F.binary_cross_entropy_with_logits(la / 1.5, torch.sigmoid(b["t_ai"] / 1.5), reduction="none") * 2.25 * ow_gate).sum() / (ow_gate.sum() + 1e-6)
            hb_pr = b["has_b"] * b["has_pr"]
            l_kd_pr = (F.binary_cross_entropy_with_logits(lp / 1.5, torch.sigmoid(b["t_pr"] / 1.5), reduction="none") * 2.25 * hb_pr).sum() / (hb_pr.sum() + 1e-6) if bool((hb_pr > 0.5).any()) else la.new_tensor(0.0)

            # 3. 8-Class Auxiliary Subtype RLD (C=8 non-degenerate!) + Backbone Geometry Anchor + DeTeCtive
            l_s8_ce = F.cross_entropy(o["logit_sub8"], b["sub8"], label_smoothing=0.03)
            hb_mask = b["has_b"] > 0.5
            l_s8_rld = rld_multiclass_kd(o["logit_sub8"][hb_mask], b["t_sub8"][hb_mask], b["sub8"][hb_mask], temp=2.0) if int(hb_mask.sum().item()) >= 4 else la.new_tensor(0.0)
            l_gram, l_resim = gram_and_resim_loss(o["emb128"], g_t_bar, margin=0.015)
            l_con = detective_multilevel_contrastive(o["emb128"], b["sub8"], (b["y_ai"] >= 0.5).long(), temp=0.14)

            # 4. Token/Span Segmentation BCE on `z_span`
            hs_m = (b["has_span"] > 0.5)
            if bool(hs_m.any()):
                sp_w = b["attn_mask"][hs_m]
                sp_bce = F.binary_cross_entropy_with_logits(o["z_span"][hs_m], b["span_mask"][hs_m], reduction="none") * sp_w
                l_span = sp_bce.sum() / (sp_w.sum() + 1e-6)
            else:
                l_span = la.new_tensor(0.0)

            # 5. Quadrant-Balanced Conditional U-HSIC
            m0 = (b["is_soft"] < 0.5) & (b["y_ai"] < 0.5)
            m1 = (b["is_soft"] < 0.5) & (b["y_ai"] >= 0.5)
            l_hsic = 0.5 * (
                unbiased_hsic_linear(o["u_ai"][m0].float(), o["u_pr"][m0].float())
                + unbiased_hsic_linear(o["u_ai"][m1].float(), o["u_pr"][m1].float())
            )

            # 6. Tier-1 Meso-Exit Self-Distillation
            l_t1 = (
                F.smooth_l1_loss(o["logit_ai_t1"].clamp(-7, 7), la.detach().clamp(-7, 7))
                + 0.45 * F.binary_cross_entropy_with_logits(o["logit_ai_t1"], b["y_ai"])
                + 0.40 * (F.smooth_l1_loss(o["logit_pr_t1"].clamp(-7, 7), lp.detach().clamp(-7, 7), reduction="none") * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6)
            )

            # 7. Pre-fetched Paired E1 Anti-Shortcut Twin (even) OR CF Margin Pairs (odd)
            l_e1 = la.new_tensor(0.0)
            l_cf = la.new_tensor(0.0)
            if extra is not None and extra[0] == "e1":
                _, k_e1, bt_cpu = extra
                bt = _batch_to_device(bt_cpu, device)
                ot = model(
                    bt["input_ids"], bt["attn_mask"], bt["c1"], bt["c2"], bt["c3"], bt["cm"], bt["cf17"],
                    bt["style56"], bt["m6_ph16"], bt["m7_surf8"], bt["m7_uisr64"],
                    tok_side12=bt.get("tok_side12"),
                    eg_ids=bt.get("eg_ids"),
                )
                z1 = la[:k_e1].float(); z2 = ot["logit_ai_deep"].float()
                p1 = torch.sigmoid(z1).clamp(1e-5, 1.0 - 1e-5)
                p2 = torch.sigmoid(z2).clamp(1e-5, 1.0 - 1e-5)
                sym_kl = 0.5 * (p1 * torch.log(p1 / p2) + (1 - p1) * torch.log((1 - p1) / (1 - p2)) + p2 * torch.log(p2 / p1) + (1 - p2) * torch.log((1 - p2) / (1 - p1))).mean()
                l_e1 = sym_kl + 0.15 * F.mse_loss(z1.clamp(-8, 8), z2.clamp(-8, 8))
            elif extra is not None and extra[0] == "cf":
                _, k_cf, pw_cpu, pr_cf_cpu, bcf_cpu = extra
                bcf = _batch_to_device(bcf_cpu, device)
                pw = pw_cpu.to(device, non_blocking=True)
                pr_cf_m = pr_cf_cpu.to(device, non_blocking=True)
                ocf = model(
                    bcf["input_ids"], bcf["attn_mask"], bcf["c1"], bcf["c2"], bcf["c3"], bcf["cm"], bcf["cf17"],
                    bcf["style56"], bcf["m6_ph16"], bcf["m7_surf8"], bcf["m7_uisr64"],
                    tok_side12=bcf.get("tok_side12"),
                    eg_ids=bcf.get("eg_ids"),
                )
                z_cf_ai = ocf["logit_ai_deep"][:k_cf].float()
                z_cf_hu = ocf["logit_ai_deep"][k_cf:].float()
                l_cf = (
                    (F.softplus(2.4 - (z_cf_ai - z_cf_hu).clamp(-10.0, 10.0)) * pw).mean()
                    + 0.45 * (
                        F.binary_cross_entropy_with_logits(z_cf_ai, torch.ones_like(z_cf_ai))
                        + F.binary_cross_entropy_with_logits(z_cf_hu, torch.zeros_like(z_cf_hu))
                    )
                )
                # v3.2.0 D6a Promo-vs-Q4 Counterfactual Margin Loss (strictly F6-isolated on logit_pr_deep!)
                if bool((pr_cf_m > 0.5).any()):
                    pm_cf = pr_cf_m > 0.5
                    zp_pos = ocf["logit_pr_deep"][:k_cf][pm_cf].float()
                    zp_neg = ocf["logit_pr_deep"][k_cf:][pm_cf].float()
                    pw_pr = pw[pm_cf]
                    l_cf = l_cf + 0.85 * (
                        (F.softplus(2.4 - (zp_pos - zp_neg).clamp(-10.0, 10.0)) * pw_pr).mean()
                        + 0.45 * (
                            F.binary_cross_entropy_with_logits(zp_pos, torch.ones_like(zp_pos))
                            + F.binary_cross_entropy_with_logits(zp_neg, torch.zeros_like(zp_neg))
                        )
                    )

            # 8. Decoupled TopPush Partial-AUC strictly on NON-Q3 humans + Sovereign Extreme Top-2 Tail Barrier!
            l_pauc = la.new_tensor(0.0)
            l_rkd = la.new_tensor(0.0)
            l_ext_tail = la.new_tensor(0.0)
            ai_clean = (b["y_ai"] >= 0.5) & (b["is_soft"] < 0.5)
            if (float(args.pauc_w) > 0.0 or float(args.rank_kd_w) > 0.0 or float(args.ext_tail_w) > 0.0) and bool(ai_clean.any()) and int(hu_nonq3.sum().item()) >= 4:
                z_ai_c = la[ai_clean].float().clamp(-10.0, 10.0)
                z_hu_c = la[hu_nonq3].float().clamp(-10.0, 10.0)
                k_top_h = max(4, min(16, int(z_hu_c.numel() * 0.10)))
                top_h_idx = torch.topk(z_hu_c, k=k_top_h).indices
                z_hu_top = z_hu_c[top_h_idx]  # [K]
                if float(args.pauc_w) > 0.0:
                    ai_s8_w = torch.where(
                        (b["sub8"][ai_clean] == 4) | (b["sub8"][ai_clean] == 5),
                        torch.full_like(z_ai_c, 1.35),
                        torch.ones_like(z_ai_c),
                    )
                    diff_mat = z_ai_c[:, None] - z_hu_top[None, :]  # [Na, K]
                    l_pauc = (F.softplus(2.6 - diff_mat.clamp(-10.0, 10.0)) * ai_s8_w[:, None]).mean()
                if float(args.rank_kd_w) > 0.0:
                    hb_a = b["has_b"][ai_clean] > 0.5
                    hb_h = b["has_b"][hu_nonq3][top_h_idx] > 0.5
                    if bool(hb_a.any()) and bool(hb_h.any()):
                        t_a = b["t_ai"][ai_clean][hb_a].float().clamp(-10.0, 10.0)
                        t_h = b["t_ai"][hu_nonq3][top_h_idx][hb_h].float().clamp(-10.0, 10.0)
                        s_a = z_ai_c[hb_a]
                        s_h = z_hu_top[hb_h]
                        dt_mat = t_a[:, None] - t_h[None, :]
                        ds_mat = s_a[:, None] - s_h[None, :]
                        valid_p = dt_mat > 0.5
                        if bool(valid_p.any()):
                            l_rkd = F.smooth_l1_loss(
                                torch.minimum(ds_mat[valid_p], dt_mat[valid_p]),
                                dt_mat[valid_p],
                                beta=1.0,
                            )
                if float(args.ext_tail_w) > 0.0:
                    l_ext_tail = compute_extreme_tail_loss(
                        z_ai_c, z_hu_c,
                        b["has_b"][ai_clean], b["has_b"][hu_nonq3],
                        b["t_ai"][ai_clean], b["t_ai"][hu_nonq3],
                        k_ext=2,
                    )
            l_pauc_bank = (
                pauc_bank_v320.compute_loss(la, b["y_ai"], hu_nonq3, ai_valid_mask=(b["is_soft"] < 0.5))
                if (pauc_bank_v320 is not None and float(args.pauc_bank_w) > 0.0)
                else la.new_tensor(0.0)
            )

            # 9. Wave-5 Online Mined Hard-FP Quadratic Barrier + R0-Blindspot-FN Push + L2-SP Anchor!
            l_hi_fp = la.new_tensor(0.0)
            l_hard_fn = la.new_tensor(0.0)
            hi_fp_m = (b["is_hi_fp"] > 0.5) & hu_clean
            if bool(hi_fp_m.any()):
                z_fp = la[hi_fp_m].float().clamp(-10.0, 8.0)
                l_hi_fp = 0.18 * F.softplus(1.50 + z_fp).mean() + 0.50 * (F.relu(z_fp + 0.70).clamp(max=3.2) ** 2).mean()
            hard_fn_m = (b["is_hard_fn"] > 0.5) & ai_clean
            if bool(hard_fn_m.any()):
                z_fn = la[hard_fn_m].float().clamp(-10.0, 10.0)
                l_hard_fn = 0.24 * F.softplus(1.40 - z_fn).mean()
            l_l2sp = la.new_tensor(0.0)
            if l2sp_pairs and float(args.l2sp_w) > 0.0:
                l_l2sp = float(args.l2sp_w) * sum(((p - p0) ** 2).sum() for p, p0 in l2sp_pairs)
            # v3.0.0 B2 Extreme-Human Tail & High-Confidence Logit-Norm Soft-Cap (crushes isolated hu_max=1.0 FP!)
            l_hu_cap = la.new_tensor(0.0)
            if float(args.hu_logit_cap_w) > 0.0 and int(hu_nonq3.sum().item()) >= 2:
                z_hn_f = la[hu_nonq3].float()
                l_hu_cap = (
                    (F.relu(z_hn_f - 1.0).clamp(max=6.0) ** 2).mean()
                    + 0.15 * (F.relu(la[hu_clean].float().abs() - 7.5).clamp(max=6.0) ** 2).mean()
                )

            # v3.1.0-Apex-Prime Dedicated Promo TopPush pAUC + 7-LLM Promo Margin Rank-KD + Q4 Hard-Negative Barrier!
            l_pr_pauc, l_pr_rkd, l_pr_hn, l_pr_fp = compute_promo_ranking_and_hn_loss(
                lp, b["y_pr"], b["has_pr"], b["has_b"], b["t_pr"],
                is_pr_hi_fp=b.get("is_pr_hi_fp"),
                pr_pauc_w=float(args.pr_pauc_w), pr_rkd_w=float(args.pr_rkd_w), pr_hn_cap_w=float(args.pr_hn_cap_w),
            )

            # v3.1.0 Block-Changepoint Localization BCE + Fast GPU-side Lexicon-Dropout Consistency (odd step -> zero E1 collision!)
            l_blk_cp = _compute_blk_cp_loss(o, b)
            _k_lex_2b = max(16, int(args.batch_size) // 8)
            l_lex_drop = _compute_lex_drop_loss(o, b, k_lex=_k_lex_2b) if (prog >= 0.30 and (opt_step % 4 == 1)) else la.new_tensor(0.0)

            loss = (
                l_ai
                + 0.55 * l_q3
                + float(args.hu_tail_w) * l_hu_tail
                + float(args.hu_logit_cap_w) * l_hu_cap
                + (float(args.promo_w) if float(args.promo_w) > 0.0 else (1.45 if bool(args.mine_hard_errors) else 1.15)) * l_pr
                + float(args.pr_pauc_w) * l_pr_pauc
                + float(args.pr_rkd_w) * l_pr_rkd
                + float(args.pr_hn_cap_w) * l_pr_hn
                + l_pr_fp
                + kd_alpha * (l_kd_ai + 1.05 * l_kd_pr)
                + 0.15 * l_s8_ce
                + 0.15 * l_s8_rld
                + 0.15 * (l_gram + l_resim)
                + 0.08 * l_con
                + float(args.l_span_w) * l_span
                + float(args.blk_cp_w) * l_blk_cp
                + float(args.lex_drop_w) * l_lex_drop
                + 0.08 * l_hsic
                + 0.22 * l_t1
                + float(args.e1_w) * l_e1
                + 0.24 * l_cf
                + float(args.pauc_w) * l_pauc
                + float(args.pauc_bank_w) * l_pauc_bank
                + float(args.rank_kd_w) * l_rkd
                + float(args.ext_tail_w) * l_ext_tail
                + l_hi_fp
                + l_hard_fn
                + l_l2sp
            )

        (loss / float(ga)).backward()
        if _qnoise_active_2b:
            q_noise_inj.restore()
        loss_2b_acc += float(loss.item()) / float(ga)
        if not is_step_end:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_2b.step()

        # Vectorized GPU-resident EMA update:
        # - From-scratch & v3.0.0->v3.1.0 upgrades (fresh cadence/blk_cp) re-sync at step 200 so random init never contaminates EMA.
        # - Same-arch v3.1.0 polish runs (loaded_cadence=True) smoothly anchor EMA from step 1 so we never discard the clean basin!
        _has_warm_init = bool(args.init_ckpt and Path(args.init_ckpt).is_file() and loaded_cadence)
        if _has_warm_init or opt_step >= 200:
            with torch.no_grad():
                sd_now = model.state_dict()
                src_vals = [sd_now[k].detach().float() for k in ema_keys]
                if (not _has_warm_init) and opt_step == 200:
                    torch._foreach_copy_(ema_vals, src_vals)
                else:
                    decay_e = 0.992 if _has_warm_init else 0.996
                    torch._foreach_mul_(ema_vals, decay_e)
                    torch._foreach_add_(ema_vals, src_vals, alpha=(1.0 - decay_e))
            if multi_ema_pool is not None:
                if (not _has_warm_init) and opt_step == 200:
                    multi_ema_pool = VramMultiEmaSoupV320(model, decays=multi_ema_decays, max_snapshots=6)
                else:
                    multi_ema_pool.update(model)

        eval_iv = max(100, int(args.eval_every))
        if opt_step % eval_iv == 0 or opt_step == args.s2b_steps:
            p_cal = predict_v230_rows(model, cal_rows, fcache, tokenizer, device, eval_cache=cal_eval_cache)
            ev = _eval_fit_summary(p_cal, cal_rows, "fit")
            ev_c = eval_cal_summary(p_cal, cal_rows, "cert")
            pp_s = f" parts={ev['pareto_parts']}" if "pareto_parts" in ev else ""
            print(
                f"[Stage2b step={opt_step}/{args.s2b_steps}] loss={loss_2b_acc:.4f} dt={time.time()-t_2b:.1f}s | "
                f"FIT sel={ev['sel']:.5f} deep={ev['deep']} pr={ev['promo'].get('pr_auc',0)}{pp_s} | "
                f"CERT deep={ev_c['deep']}",
                flush=True,
            )
            t_2b = time.time()
            if opt_step >= min_save_step and ev["sel"] > best_sel:
                best_sel = ev["sel"]
                best_2b_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
            if multi_ema_pool is not None and opt_step >= int(args.s2b_steps * 0.60):
                multi_ema_pool.capture_snapshot(model, f"s2b_{opt_step}")
            if canary_stopper is not None:
                _c_abort, _c_reason = canary_stopper.check(
                    opt_step,
                    {
                        "roc_auc": float(ev["deep"].get("roc_auc", 1.0)),
                        "pr_sc": float(ev.get("promo", {}).get("pr_auc", 1.0)),
                        "e1_sc": float(ev.get("pareto_parts", {}).get("e1_sc", 1.0)),
                    },
                )
                if _c_abort:
                    (out_dir / f"{args.tag}_canary_abort.json").write_text(
                        json.dumps({"step": opt_step, "reason": _c_reason, "history": canary_stopper.history}, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    raise RuntimeError(_c_reason)
            model.train()

    ema_sd = {k: (ema_gpu[k].cpu() if k in ema_gpu else v.detach().cpu().clone()) for k, v in model.state_dict().items()}
    del ema_gpu, ema_vals
    if int(args.s2b_steps) > 0:
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in ema_sd.items()}, out_dir / f"{args.tag}_fp16_ema.pt")
        if best_2b_sd is not None:
            torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best_2b_sd.items()}, out_dir / f"{args.tag}_fp16_best2b.pt")

    # =========================================================================
    # STAGE 2c: Pure Clean T0 + T2 Calibration Cooldown (Zero Teacher Logit Pull!)
    # =========================================================================
    print(f"\n========== [Stage 2c] Pure Clean T0+T2 Cooldown ({args.s2c_steps} steps) ==========", flush=True)
    if bool(args.tensorleap_tail_bf16) and getattr(model, "_tensorleap_mode", "off") == "fp8":
        model.set_tensorleap_backbone("bf16")
        print("[TensorLeap-TailBF16] Auto-switched backbone fp8 -> bf16 for high-precision Stage 2c/3a/3b!", flush=True)
    if best_2b_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_2b_sd.items()})
    bb_lr_2c = min(2.0e-5, float(args.bb_lr) * 0.35)
    hd_lr_2c = min(5.0e-5, float(args.bb_lr) * 0.90)
    opt_2c = _make_adamw(
        [{"params": bb_params, "lr": bb_lr_2c, "weight_decay": 0.01}, {"params": head_params + tok_side_params + cadence_params, "lr": hd_lr_2c, "weight_decay": 0.005}]
    )
    model.train()
    opt_2c.zero_grad(set_to_none=True)
    e1_k_2c = max(2, 10 // ga)
    _is_sd_active = bool(str(args.self_distill_bridge).strip())
    kd_2c_w = 0.55 if _is_sd_active else 0.18
    t_2c = time.time()
    loss_2c_acc = 0.0
    best_2c_sel = -1.0
    best_2c_sd = None
    _update_ema_in_2c = (int(args.s2b_steps) == 0 and int(args.s2c_steps) > 0)
    ema_2c_vals = [ema_sd[k].to(device).float().clone() for k in ema_keys] if _update_ema_in_2c else []
    for raw_step, (b_cpu, extra) in _stage_prefetch(
        args.s2c_steps * ga,
        5005,
        lambda st, rr, rn: sample_batch_cpu(
            args.batch_size, splice_frac=0.12, e1_p=0.22,
            extra_mode=("e1" if (args.e1_in_cool and (((st - 1) // ga + 1) % 2 == 0)) else "none"),
            k_e1=e1_k_2c, local_rng=rr, local_np=rn,
        ),
    ):
        opt_step = (raw_step - 1) // ga + 1
        is_step_start = ((raw_step - 1) % ga == 0)
        is_step_end = (raw_step % ga == 0)
        b = _batch_to_device(b_cpu, device)
        if is_step_start:
            prog_2c = opt_step / float(max(1, args.s2c_steps))
            c_mul = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog_2c))
            opt_2c.param_groups[0]["lr"] = bb_lr_2c * c_mul
            opt_2c.param_groups[1]["lr"] = hd_lr_2c * c_mul
            opt_2c.zero_grad(set_to_none=True)
            loss_2c_acc = 0.0
        _qnoise_active_2c = bool(q_noise_inj is not None)
        if _qnoise_active_2c:
            q_noise_inj.inject(model, kappa=float(args.q_noise_kappa) * 0.70)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = model(
                b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                tok_side12=b.get("tok_side12"),
                eg_ids=b.get("eg_ids"),
            )
            la = o["logit_ai_deep"]; lp = o["logit_pr_deep"]
            w_ai = torch.where(b["is_soft"] > 0.5, torch.full_like(b["y_ai"], 0.90), torch.ones_like(b["y_ai"])) + 1.8 * b["is_q3"] + 0.6 * b["is_q2"]
            l_ai = (F.binary_cross_entropy_with_logits(la, b["y_ai"], reduction="none") * w_ai).mean()
            la_q3c = la.float().clamp(-6.0, 6.0)
            l_q3 = ((0.65 * F.softplus(1.90 + la_q3c) + 0.25 * (F.relu(la_q3c + 0.90).clamp(max=2.5) ** 2)) * b["is_q3"]).sum() / (b["is_q3"].sum() + 1e-6) if bool((b["is_q3"] > 0.5).any()) else la.new_tensor(0.0)
            hu_clean = (b["y_ai"] < 0.5) & (b["is_soft"] < 0.5)
            hu_nonq3_c = hu_clean & (b["is_q3"] < 0.5)
            if int(hu_nonq3_c.sum().item()) >= 4:
                hu_lg2 = la[hu_nonq3_c].clamp(-6.0, 8.0)
                l_hu_tail = (
                    0.45 * torch.topk(F.softplus(1.35 + hu_lg2), k=max(3, int(hu_lg2.numel() * 0.30))).values.mean()
                    + 0.65 * torch.topk(F.relu(hu_lg2 + 0.85).clamp(max=3.0) ** 2, k=max(3, int(hu_lg2.numel() * 0.10))).values.mean()
                )
            else:
                l_hu_tail = la.new_tensor(0.0)
            l_hu_cap_c = la.new_tensor(0.0)
            if float(args.hu_logit_cap_w) > 0.0 and int(hu_nonq3_c.sum().item()) >= 2:
                z_hn_c = la[hu_nonq3_c].float()
                l_hu_cap_c = (
                    (F.relu(z_hn_c - 1.0).clamp(max=6.0) ** 2).mean()
                    + 0.15 * (F.relu(la[hu_clean].float().abs() - 7.5).clamp(max=6.0) ** 2).mean()
                )
            w_pr = b["has_pr"] * (1.0 + 1.8 * b["y_pr"])
            l_pr = (F.binary_cross_entropy_with_logits(lp, b["y_pr"], reduction="none") * w_pr).sum() / (w_pr.sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else la.new_tensor(0.0)
            if _is_sd_active:
                t_p_c = torch.sigmoid(b["t_ai"])
                t_ok_t0 = ((b["y_ai"] >= 0.5) & (b["t_ai"] >= 0.0)) | ((b["y_ai"] < 0.5) & (b["t_ai"] <= 0.0))
                t_ok_t2 = (t_p_c - b["y_ai"]).abs() <= 0.18
                t_v_c = torch.where(b["is_soft"] > 0.5, t_ok_t2, t_ok_t0).float() * b["has_b"]
                t_bce_c = F.binary_cross_entropy_with_logits(b["t_ai"], b["y_ai"], reduction="none")
                s_bce_c = F.binary_cross_entropy_with_logits(la.detach(), b["y_ai"], reduction="none")
                kd_mask_c = torch.where(b["is_soft"] > 0.5, torch.ones_like(t_v_c), (t_bce_c <= s_bce_c + 0.35).float()) * t_v_c * (1.0 - b["is_q3"])
            else:
                kd_mask_c = b["has_b"] * (1.0 - b["is_q3"])
            l_kd_c = (F.binary_cross_entropy_with_logits(la / 1.5, torch.sigmoid(b["t_ai"] / 1.5), reduction="none") * 2.25 * kd_mask_c).sum() / (kd_mask_c.sum() + 1e-6)
            hb_pr = b["has_b"] * b["has_pr"]
            l_kd_pc = (F.binary_cross_entropy_with_logits(lp / 1.5, torch.sigmoid(b["t_pr"] / 1.5), reduction="none") * 2.25 * hb_pr).sum() / (hb_pr.sum() + 1e-6) if bool((hb_pr > 0.5).any()) else la.new_tensor(0.0)
            l_e1_c = la.new_tensor(0.0)
            if extra is not None and extra[0] == "e1":
                _, k_e1, bt_cpu = extra
                bt = _batch_to_device(bt_cpu, device)
                ot = model(
                    bt["input_ids"], bt["attn_mask"], bt["c1"], bt["c2"], bt["c3"], bt["cm"], bt["cf17"],
                    bt["style56"], bt["m6_ph16"], bt["m7_surf8"], bt["m7_uisr64"],
                    tok_side12=bt.get("tok_side12"),
                    eg_ids=bt.get("eg_ids"),
                )
                z1 = la[:k_e1].float(); z2 = ot["logit_ai_deep"].float()
                p1 = torch.sigmoid(z1).clamp(1e-5, 1.0 - 1e-5); p2 = torch.sigmoid(z2).clamp(1e-5, 1.0 - 1e-5)
                l_e1_c = 0.5 * (p1 * torch.log(p1 / p2) + (1 - p1) * torch.log((1 - p1) / (1 - p2)) + p2 * torch.log(p2 / p1) + (1 - p2) * torch.log((1 - p2) / (1 - p1))).mean() + 0.15 * F.mse_loss(z1.clamp(-8, 8), z2.clamp(-8, 8))
            l_pauc_c = la.new_tensor(0.0)
            l_rkd_c = la.new_tensor(0.0)
            l_ext_c = la.new_tensor(0.0)
            ai_c2 = (b["y_ai"] >= 0.5) & (b["is_soft"] < 0.5)
            if (float(args.pauc_w) > 0.0 or float(args.ext_tail_w) > 0.0 or (_is_sd_active and float(args.rank_kd_w) > 0.0)) and bool(ai_c2.any()) and int(hu_nonq3_c.sum().item()) >= 4:
                z_a2 = la[ai_c2].float().clamp(-10.0, 10.0)
                z_h2 = la[hu_nonq3_c].float().clamp(-10.0, 10.0)
                k_th2 = max(4, min(16, int(z_h2.numel() * 0.10)))
                top_h2_idx = torch.topk(z_h2, k=k_th2).indices
                top_h2 = z_h2[top_h2_idx]
                if float(args.pauc_w) > 0.0:
                    l_pauc_c = F.softplus(2.6 - (z_a2[:, None] - top_h2[None, :]).clamp(-10.0, 10.0)).mean()
                if _is_sd_active and float(args.rank_kd_w) > 0.0:
                    hb_a2 = b["has_b"][ai_c2] > 0.5
                    hb_h2 = b["has_b"][hu_nonq3_c][top_h2_idx] > 0.5
                    if bool(hb_a2.any()) and bool(hb_h2.any()):
                        ta2 = b["t_ai"][ai_c2][hb_a2].float().clamp(-10.0, 10.0)
                        th2 = b["t_ai"][hu_nonq3_c][top_h2_idx][hb_h2].float().clamp(-10.0, 10.0)
                        dt2 = ta2[:, None] - th2[None, :]
                        ds2 = z_a2[hb_a2][:, None] - top_h2[hb_h2][None, :]
                        vp2 = dt2 > 0.5
                        if bool(vp2.any()):
                            l_rkd_c = F.smooth_l1_loss(torch.minimum(ds2[vp2], dt2[vp2]), dt2[vp2], beta=1.0)
                if float(args.ext_tail_w) > 0.0:
                    l_ext_c = compute_extreme_tail_loss(
                        z_a2, z_h2,
                        b["has_b"][ai_c2], b["has_b"][hu_nonq3_c],
                        b["t_ai"][ai_c2], b["t_ai"][hu_nonq3_c],
                        k_ext=2,
                    )
            l_pauc_bank_c = (
                pauc_bank_v320.compute_loss(la, b["y_ai"], hu_nonq3_c, ai_valid_mask=(b["is_soft"] < 0.5))
                if (pauc_bank_v320 is not None and float(args.pauc_bank_w) > 0.0)
                else la.new_tensor(0.0)
            )
            pr_w_2c = float(args.promo_w) if float(args.promo_w) > 0.0 else 1.10
            l_pr_pauc_c, l_pr_rkd_c, l_pr_hn_c, l_pr_fp_c = compute_promo_ranking_and_hn_loss(
                lp, b["y_pr"], b["has_pr"], b["has_b"], b["t_pr"],
                is_pr_hi_fp=b.get("is_pr_hi_fp"),
                pr_pauc_w=float(args.pr_pauc_w), pr_rkd_w=float(args.pr_rkd_w), pr_hn_cap_w=float(args.pr_hn_cap_w),
            )
            l_l2sp_c = la.new_tensor(0.0)
            if l2sp_pairs and float(args.l2sp_w) > 0.0:
                l_l2sp_c = float(args.l2sp_w) * sum(((p - p0) ** 2).sum() for p, p0 in l2sp_pairs)
            l_blk_2c = _compute_blk_cp_loss(o, b)
            _k_lex_2c = max(12, int(args.batch_size) // 10)
            l_lex_2c = _compute_lex_drop_loss(o, b, k_lex=_k_lex_2c) if (opt_step % 4 == 0) else la.new_tensor(0.0)
            loss = (
                l_ai + 0.55 * l_q3 + float(args.hu_tail_w) * l_hu_tail + float(args.hu_logit_cap_w) * l_hu_cap_c
                + pr_w_2c * l_pr
                + 0.65 * float(args.pr_pauc_w) * l_pr_pauc_c
                + 0.65 * float(args.pr_rkd_w) * l_pr_rkd_c
                + 0.65 * float(args.pr_hn_cap_w) * l_pr_hn_c
                + l_pr_fp_c
                + kd_2c_w * (l_kd_c + 1.05 * l_kd_pc)
                + float(args.e1_cool_w) * l_e1_c
                + 0.5 * float(args.pauc_w) * l_pauc_c
                + 0.5 * float(args.pauc_bank_w) * l_pauc_bank_c
                + 0.5 * float(args.rank_kd_w) * l_rkd_c
                + 0.5 * float(args.ext_tail_w) * l_ext_c
                + 0.55 * float(args.blk_cp_w) * l_blk_2c
                + float(args.lex_drop_w) * l_lex_2c
                + l_l2sp_c
            )
        (loss / float(ga)).backward()
        if _qnoise_active_2c:
            q_noise_inj.restore()
        loss_2c_acc += float(loss.item()) / float(ga)
        if is_step_end:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_2c.step()
            if _update_ema_in_2c:
                with torch.no_grad():
                    sd_now = model.state_dict()
                    src_vals = [sd_now[k].detach().float() for k in ema_keys]
                    torch._foreach_mul_(ema_2c_vals, 0.992)
                    torch._foreach_add_(ema_2c_vals, src_vals, alpha=0.008)
            if multi_ema_pool is not None:
                multi_ema_pool.update(model)
            eval_iv_2c = max(100, int(args.eval_every))
            if (int(args.s2c_steps) >= eval_iv_2c) and (opt_step % eval_iv_2c == 0 or opt_step == args.s2c_steps):
                p_cal = predict_v230_rows(model, cal_rows, fcache, tokenizer, device, eval_cache=cal_eval_cache)
                ev = _eval_fit_summary(p_cal, cal_rows, "fit")
                ev_c = eval_cal_summary(p_cal, cal_rows, "cert")
                print(
                    f"[Stage2c step={opt_step}/{args.s2c_steps}] loss={loss_2c_acc:.4f} dt={time.time()-t_2c:.1f}s | "
                    f"FIT sel={ev['sel']:.5f} deep={ev['deep']} | CERT deep={ev_c['deep']}",
                    flush=True,
                )
                t_2c = time.time()
                if ev["sel"] > best_2c_sel:
                    best_2c_sel = ev["sel"]
                    best_2c_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                if multi_ema_pool is not None:
                    multi_ema_pool.capture_snapshot(model, f"s2c_{opt_step}")
                model.train()

    if _update_ema_in_2c:
        ema_sd = {k: (v.detach().cpu().clone() if k in ema_keys else ema_sd[k]) for k, v in zip(ema_keys, ema_2c_vals)}
        for k, v in model.state_dict().items():
            if k not in ema_sd:
                ema_sd[k] = v.detach().cpu().clone()
        del ema_2c_vals
    cool_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    if int(args.s2b_steps) > 0 or int(args.s2c_steps) > 0:
        cands = [("cool", cool_sd), ("ema", ema_sd)]
        if best_2b_sd is not None:
            cands.append(("best_2b", best_2b_sd))
            soup50 = {k: (0.5 * (best_2b_sd[k] + cool_sd[k]) if best_2b_sd[k].is_floating_point() else cool_sd[k]) for k in cool_sd}
            cands.append(("soup50", soup50))
        if best_2c_sd is not None:
            cands.append(("best_2c", best_2c_sd))
            soup50_2c = {k: (0.5 * (best_2c_sd[k] + ema_sd[k]) if best_2c_sd[k].is_floating_point() else cool_sd[k]) for k in cool_sd}
            cands.append(("soup_2ce", soup50_2c))
        win_name, win_sel, win_sd = "", -1.0, cool_sd
        for cname, csd in cands:
            model.load_state_dict({k: v.to(device) for k, v in csd.items()})
            ev = _eval_fit_summary(predict_v230_rows(model, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache), fit_rows_all, "fit")
            print(f"  [Stage2c Cand {cname:8s}] fit_sel={ev['sel']:.5f} deep={ev['deep']}", flush=True)
            if ev["sel"] > win_sel:
                win_name, win_sel, win_sd = cname, ev["sel"], csd
        model.load_state_dict({k: v.to(device) for k, v in win_sd.items()})
        if multi_ema_pool is not None:
            def _eval_fit_for_soup(mod: nn.Module):
                ev_s = _eval_fit_summary(
                    predict_v230_rows(mod, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache),
                    fit_rows_all,
                    "fit",
                )
                return float(ev_s["sel"]), ev_s["deep"]
            multi_ema_report = multi_ema_pool.select_best_on_cal_fit(model, _eval_fit_for_soup, base_tag=win_name)
            print(
                f"  [TensorLeap-MultiEMA GPU-Soup] winner={multi_ema_report['winner']} "
                f"fit_sel={multi_ema_report['best_score']:.5f} (vs base {win_name}={win_sel:.5f}) "
                f"cands={multi_ema_report['candidates'][:5]}",
                flush=True,
            )
            if float(multi_ema_report["best_score"]) > win_sel + 1e-6:
                win_name = str(multi_ema_report["winner"])
                win_sel = float(multi_ema_report["best_score"])
                win_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
            else:
                model.load_state_dict({k: v.to(device) for k, v in win_sd.items()})
            del multi_ema_pool
            multi_ema_pool = None
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, out_dir / f"{args.tag}_fp16_preqat.pt")
        print(f"[Stage2c WINNER] {win_name} (fit_sel={win_sel:.5f})", flush=True)
    else:
        win_name, win_sel, win_sd = "init", -1.0, cool_sd
        print("[Stage2c SKIP] s2b_steps=0 & s2c_steps=0 -> keeping init weights directly for Stage 3a QAT.", flush=True)

    # =========================================================================
    # STAGE 3a: LARDO Equal-DEFLATE-9-ZIP Codec Shootout (U4 vs any4 vs NF4 vs W8-Fill) + KD-Anchored STE QAT!
    # =========================================================================
    print(f"\n========== [Stage 3a] LARDO Equal-DEFLATE-9 Codec Shootout + KD-Anchored STE QAT ({args.qat_steps} steps) ==========", flush=True)
    if bool(args.tensorleap_tail_bf16) and getattr(model, "_tensorleap_mode", "off") == "fp8":
        model.set_tensorleap_backbone("bf16")
        print("[TensorLeap-TailBF16] Auto-switched backbone fp8 -> bf16 before Stage 3a QAT!", flush=True)
    codec_scores = {}
    best_codec = "u4"
    best_codec_ov: Dict[str, str] = {}
    best_codec_sel = -1.0
    gqa_layers = set(model.cfg["global_layers"])
    lardo_cands: List[Tuple[str, Dict[str, str]]] = []
    if getattr(model, "is_electra_hybrid", False):
        # L31 SSOT: ElectraHybrid exact <=9.48 MiB W8-Attention budget-fill plans (100% Attention Q/K/V/O locked W8!)
        from .v320_spec import build_lardo_plans_ssot
        lardo_cands = build_lardo_plans_ssot(model)
    else:
        for cname in ("u4", "any4", "nf4"):
            ov = {f"{mn}.weight": cname for mn, mod in model.named_modules() if isinstance(mod, (QLinearV230, QEmbeddingV230)) and mod.quant_mode not in ("w8", "fp16")}
            lardo_cands.append((cname, ov))
        ov_gqa_w8: Dict[str, str] = {}
        for mn, mod in model.named_modules():
            if not isinstance(mod, (QLinearV230, QEmbeddingV230)):
                continue
            k = f"{mn}.weight"
            if mn.startswith("blocks."):
                bidx = int(mn.split(".")[1])
                if bidx in gqa_layers and any(t in mn for t in (".q_proj", ".kv_proj", ".k_proj", ".v_proj", ".o_proj")):
                    ov_gqa_w8[k] = "w8"
                elif mod.quant_mode not in ("w8", "fp16"):
                    ov_gqa_w8[k] = "u4"
        lardo_cands.append(("gqaW8_u4", ov_gqa_w8))

    if args.force_qat_codec:
        lardo_cands = [(cn, ov) for cn, ov in lardo_cands if cn == args.force_qat_codec]
        assert lardo_cands, f"--force-qat-codec {args.force_qat_codec!r} not in lardo_cands"
    for cname, overrides in lardo_cands:
        model.load_state_dict({k: v.to(device) for k, v in win_sd.items()})
        rt = apply_mgvz12_roundtrip_inplace(model, tensor_codec_overrides=overrides, gs=64)
        ev = _eval_fit_summary(predict_v230_rows(model, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache), fit_rows_all, "fit")
        est_boot = rt["mgvz_zip_mib"] + 0.335
        codec_scores[cname] = {"fit_sel": ev["sel"], "mgvz_zip_mib": rt["mgvz_zip_mib"], "est_boot_mib": round(est_boot, 4), "deep": ev["deep"]}
        print(f"  [LARDO Codec {cname:16s}] fit_sel={ev['sel']:.5f} | mgvz_zip={rt['mgvz_zip_mib']:.3f} MiB (est_boot={est_boot:.3f} MiB)", flush=True)
        if est_boot <= float(args.lardo_max_est_mib) and ev["sel"] > best_codec_sel:
            best_codec_sel = ev["sel"]
            best_codec = cname
            best_codec_ov = dict(overrides)
    if best_codec_sel < 0.0 and lardo_cands:
        # Fallback strictly to the SMALLEST bootable plan (never lardo_cands[0], which is largest!)
        min_cn, min_ov = min(lardo_cands, key=lambda kv: float(codec_scores.get(kv[0], {}).get("est_boot_mib", 99.0)))
        best_codec, best_codec_ov = min_cn, dict(min_ov)
        best_codec_sel = float(codec_scores.get(min_cn, {}).get("fit_sel", -1.0))
        print(f"[LARDO Fallback] Selected minimum-size compliant plan {best_codec} (est_boot={codec_scores.get(min_cn,{}).get('est_boot_mib')} MiB)", flush=True)
    print(f"[LARDO Codec WINNER] {best_codec} (fit_sel={best_codec_sel:.5f})", flush=True)

    # Set winning codec on all quant modules and run FP16-Self-Distilled STE QAT!
    model.load_state_dict({k: v.to(device) for k, v in win_sd.items()})
    for mn, mod in model.named_modules():
        if isinstance(mod, (QLinearV230, QEmbeddingV230)):
            k = f"{mn}.weight"
            if k in best_codec_ov:
                mod.quant_mode = best_codec_ov[k]
    best_q_sel = best_codec_sel
    best_q_sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    if int(args.qat_steps) > 0:
        import copy as _copy_q
        fp16_ref = _copy_q.deepcopy(model).to(device).eval()
        set_v230_qat_mode(fp16_ref, False)
        for p in fp16_ref.parameters():
            p.requires_grad_(False)
        set_v230_qat_mode(model, True)
        qat_params = [p for n, p in model.named_parameters() if not n.startswith("rung0.")]
        qat_l2sp_pairs = [(p, p.detach().clone()) for p in qat_params if p.requires_grad]
        _pure_qat = bool(args.pure_fp16_qat)
        qat_base_lr = 3.0e-6 if _pure_qat else 4.0e-6
        opt_qat = _make_adamw(qat_params, lr=qat_base_lr, weight_decay=(5e-4 if _pure_qat else 1e-3))
        # Pure FP16-Distilled STE-QAT keeps Dropout OFF (eval mode!) so zero dropout noise fights fp16_ref!
        if _pure_qat:
            model.eval()
            print(f"[Stage3-PureFP16-QAT] Eval-mode zero-dropout FP16-teacher STE-QAT active (steps={args.qat_steps}, lr={qat_base_lr})", flush=True)
        else:
            model.train()
        opt_qat.zero_grad(set_to_none=True)
        e1_k_q = max(2, 10 // ga)
        qat_eval_iv = min(50, max(1, int(args.qat_steps) // 2)) if _pure_qat else 100
        qat_sam = QatTailSamHelper(rho=float(args.qat_sam_rho)) if float(args.qat_sam_rho) > 0.0 else None
        qat_sam_start = max(1, int(args.qat_steps * 0.75)) if not bool(args.smoke_test) else 1
        if qat_sam is not None:
            print(f"[TensorLeap-QAT-SAM] Armed tail SAM (rho={args.qat_sam_rho}, active steps >= {qat_sam_start}/{args.qat_steps})", flush=True)
        for raw_step, (b_cpu, extra) in _stage_prefetch(
            args.qat_steps * ga,
            6006,
            lambda st, rr, rn: sample_batch_cpu(
                args.batch_size, splice_frac=(0.14 if _pure_qat else 0.10), e1_p=0.20,
                extra_mode=("e1" if (args.e1_in_cool and (((st - 1) // ga + 1) % 2 == 0)) else "none"),
                k_e1=e1_k_q, local_rng=rr, local_np=rn,
            ),
        ):
            opt_step = (raw_step - 1) // ga + 1
            is_step_start = ((raw_step - 1) % ga == 0)
            is_step_end = (raw_step % ga == 0)
            b = _batch_to_device(b_cpu, device)
            if is_step_start:
                qprog = opt_step / float(max(1, args.qat_steps))
                qwarm = min(1.0, opt_step / 25.0) if _pure_qat else 1.0
                for pg in opt_qat.param_groups:
                    pg["lr"] = qat_base_lr * qwarm * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * qprog)))
                opt_qat.zero_grad(set_to_none=True)
            bt_dev = _batch_to_device(extra[2], device) if (extra is not None and extra[0] == "e1") else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    o_ref = fp16_ref(
                        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                        tok_side12=b.get("tok_side12"),
                        eg_ids=b.get("eg_ids"),
                    )
                    la_ref = o_ref["logit_ai_deep"].detach().float().clamp(-12.0, 12.0)
                    lp_ref = o_ref["logit_pr_deep"].detach().float().clamp(-12.0, 12.0)

            def _compute_qat_step_loss() -> torch.Tensor:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(
                        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                        tok_side12=b.get("tok_side12"),
                        eg_ids=b.get("eg_ids"),
                    )
                    la = o["logit_ai_deep"]; lp = o["logit_pr_deep"]
                    l_self_ai = F.smooth_l1_loss(la.float().clamp(-12.0, 12.0), la_ref, beta=(0.35 if _pure_qat else 0.5))
                    l_self_pr = (F.smooth_l1_loss(lp.float().clamp(-12.0, 12.0), lp_ref, beta=0.5, reduction="none") * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else la.new_tensor(0.0)
                    l_e1_q = la.new_tensor(0.0)
                    if bt_dev is not None and extra is not None:
                        k_e1 = extra[1]
                        ot = model(
                            bt_dev["input_ids"], bt_dev["attn_mask"], bt_dev["c1"], bt_dev["c2"], bt_dev["c3"], bt_dev["cm"], bt_dev["cf17"],
                            bt_dev["style56"], bt_dev["m6_ph16"], bt_dev["m7_surf8"], bt_dev["m7_uisr64"],
                            tok_side12=bt_dev.get("tok_side12"),
                            eg_ids=bt_dev.get("eg_ids"),
                        )
                        z1 = la[:k_e1].float(); z2 = ot["logit_ai_deep"].float()
                        p1 = torch.sigmoid(z1).clamp(1e-5, 1.0 - 1e-5); p2 = torch.sigmoid(z2).clamp(1e-5, 1.0 - 1e-5)
                        l_e1_q = 0.5 * (p1 * torch.log(p1 / p2) + (1 - p1) * torch.log((1 - p1) / (1 - p2)) + p2 * torch.log(p2 / p1) + (1 - p2) * torch.log((1 - p2) / (1 - p1))).mean() + 0.15 * F.mse_loss(z1.clamp(-8, 8), z2.clamp(-8, 8))
                    if _pure_qat:
                        l_kd_fp16 = F.binary_cross_entropy_with_logits(la.float() / 1.5, torch.sigmoid(la_ref / 1.5)) * 2.25
                        l_kd_fp16_pr = (F.binary_cross_entropy_with_logits(lp.float() / 1.5, torch.sigmoid(lp_ref / 1.5), reduction="none") * 2.25 * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else la.new_tensor(0.0)
                        l_l2sp_q = 5.0e-5 * sum(((p - p0) ** 2).sum() for p, p0 in qat_l2sp_pairs)
                        return 2.0 * l_kd_fp16 + 0.45 * l_self_ai + 1.00 * l_kd_fp16_pr + 0.45 * l_self_pr + max(0.25, float(args.e1_cool_w)) * l_e1_q + l_l2sp_q
                    l_ai = F.binary_cross_entropy_with_logits(la, b["y_ai"])
                    la_q3q = la.float().clamp(-6.0, 6.0)
                    l_q3 = ((0.65 * F.softplus(1.90 + la_q3q) + 0.25 * (F.relu(la_q3q + 0.90).clamp(max=2.5) ** 2)) * b["is_q3"]).sum() / (b["is_q3"].sum() + 1e-6) if bool((b["is_q3"] > 0.5).any()) else la.new_tensor(0.0)
                    w_pr = b["has_pr"] * (1.0 + 1.8 * b["y_pr"])
                    l_pr = (F.binary_cross_entropy_with_logits(lp, b["y_pr"], reduction="none") * w_pr).sum() / (w_pr.sum() + 1e-6) if bool((b["has_pr"] > 0.5).any()) else la.new_tensor(0.0)
                    l_l2sp_q = 1.0e-4 * sum(((p - p0) ** 2).sum() for p, p0 in qat_l2sp_pairs)
                    pr_w_q = float(args.promo_w) if float(args.promo_w) > 0.0 else 1.10
                    return 1.60 * l_self_ai + 0.90 * l_self_pr + 0.30 * l_ai + 0.35 * l_q3 + 0.25 * pr_w_q * l_pr + 0.20 * l_e1_q + l_l2sp_q

            loss = _compute_qat_step_loss()
            (loss / float(ga)).backward()
            if not is_step_end:
                continue
            if qat_sam is not None and opt_step >= qat_sam_start:
                qat_sam.perturb(qat_params)
                if qat_sam.is_perturbed:
                    opt_qat.zero_grad(set_to_none=True)
                    _compute_qat_step_loss().backward()
                    qat_sam.restore()
            torch.nn.utils.clip_grad_norm_(qat_params, 1.0)
            opt_qat.step()
            if opt_step % qat_eval_iv == 0 or opt_step == args.qat_steps:
                snap = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                set_v230_qat_mode(model, False)
                apply_mgvz12_roundtrip_inplace(model, tensor_codec_overrides=best_codec_ov, gs=64)
                ev_q = _eval_fit_summary(predict_v230_rows(model, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache), fit_rows_all, "fit")
                print(f"  [Stage3-QAT step={opt_step}/{args.qat_steps}] exact_fit_sel={ev_q['sel']:.5f} deep={ev_q['deep']}", flush=True)
                if ev_q["sel"] > best_q_sel:
                    best_q_sel = ev_q["sel"]
                    best_q_sd = snap
                model.load_state_dict({k: v.to(device) for k, v in snap.items()})
                set_v230_qat_mode(model, True)
                if _pure_qat:
                    model.eval()
                else:
                    model.train()
        del fp16_ref

    print(f"[Stage3-QAT Guard] {'ADOPTED' if best_q_sel > best_codec_sel else 'REVERTED_TO_PREQAT'} (pre_qat={best_codec_sel:.5f} -> best_q={best_q_sel:.5f})", flush=True)
    model.load_state_dict({k: v.to(device) for k, v in best_q_sd.items()})
    set_v230_qat_mode(model, False)

    # =========================================================================
    # STAGE 3b: PostDeep-R0 Self-Distillation + RepConv17 Fusion + EBA-H + Pure-T0 Calibration
    # =========================================================================
    print(f"\n========== [Stage 3b] PostDeep-R0 Self-Distillation ({args.pdr0_steps} steps, z_char-Anchored) ==========", flush=True)
    if int(args.pdr0_steps) > 0:
        import copy as _copy
        r0_init_sd = {k: v.detach().float().cpu().clone() for k, v in model.rung0.state_dict().items()}
        r0_ref = _copy.deepcopy(model.rung0).to(device).eval()
        for p in r0_ref.parameters():
            p.requires_grad_(False)
        ev_pre3b = _eval_fit_summary(predict_v230_rows(model, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache), fit_rows_all, "fit")
        ev_r0_pre = ev_pre3b["r0"]
        deep_pre_sel = float(ev_pre3b["sel"])
        pr_pre_ap = float(ev_pre3b.get("promo", {}).get("pr_auc", 0.0))
        r0_pre_score = 0.5 * ev_r0_pre["r_at_fpr1pct"] + 0.5 * ev_r0_pre["r_at_fpr05pct"]
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("rung0."))
        opt_pdr0 = _make_adamw(model.rung0.parameters(), lr=6.0e-4, weight_decay=1e-4)
        model.eval()
        model.rung0.train()
        opt_pdr0.zero_grad(set_to_none=True)
        for raw_step, (b_cpu, _) in _stage_prefetch(args.pdr0_steps * ga, 7007, lambda st, rr, rn: sample_batch_cpu(args.batch_size, splice_frac=0.0, e1_p=0.22, local_rng=rr, local_np=rn)):
            is_step_start = ((raw_step - 1) % ga == 0)
            is_step_end = (raw_step % ga == 0)
            b = _batch_to_device(b_cpu, device)
            if is_step_start:
                opt_pdr0.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    o_dp = model(
                        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"],
                        b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
                        tok_side12=b.get("tok_side12"),
                        eg_ids=b.get("eg_ids"),
                    )
                    r0_ref_o = r0_ref(b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"])
                    z_char_ref = r0_ref_o["z_char"].detach()
                    r0_loc4_ref = r0_ref_o["r0_local4"].detach() if "r0_local4" in r0_ref_o else None
                r0 = model.rung0(b["c1"], b["c2"], b["c3"], b["cm"], b["cf17"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"])
                la0 = r0["logit_ai_r0"]; lp0 = r0["logit_pr_r0"]
                tgt_ai = 0.65 * o_dp["logit_ai_deep"].detach() + 0.35 * torch.where(b["has_b"] > 0.5, b["t_ai"], o_dp["logit_ai_deep"].detach())
                l_ai = F.binary_cross_entropy_with_logits(la0, b["y_ai"]) + 0.65 * F.binary_cross_entropy_with_logits(la0 / 1.5, torch.sigmoid(tgt_ai / 1.5)) * 2.25
                tgt_pr = 0.65 * o_dp["logit_pr_deep"].detach() + 0.35 * torch.where(b["has_b"] > 0.5, b["t_pr"], o_dp["logit_pr_deep"].detach())
                l_pr_bce = (F.binary_cross_entropy_with_logits(lp0, b["y_pr"], reduction="none") * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6)
                l_pr_kd0 = (F.binary_cross_entropy_with_logits(lp0 / 1.5, torch.sigmoid(tgt_pr / 1.5), reduction="none") * 2.25 * b["has_pr"]).sum() / (b["has_pr"].sum() + 1e-6)
                l_pr = l_pr_bce + 0.55 * l_pr_kd0
                l_zchar = F.mse_loss(r0["z_char"].float(), z_char_ref.float())
                if r0_loc4_ref is not None and "r0_local4" in r0:
                    l_zchar = l_zchar + 0.5 * F.mse_loss(r0["r0_local4"].float(), r0_loc4_ref.float())
                y_safe = ((b["y_ai"] < 0.25) & (b["is_soft"] < 0.5)).float()
                w_apd = torch.where(b["y_ai"] >= 0.5, torch.full_like(y_safe, 4.0), torch.ones_like(y_safe))
                with torch.amp.autocast("cuda", enabled=False):
                    l_apd = (F.binary_cross_entropy(r0["p_apd_safe"].float().clamp(1e-5, 1.0 - 1e-5), y_safe.float(), reduction="none") * w_apd.float()).mean()
                l_r0_pr_3b = la0.new_tensor(0.0)
                if "r0_pr_z_span" in r0 and bool((b["has_pr"] > 0.5).any()):
                    hpr_3b = b["has_pr"] > 0.5
                    cm_3b = b["cm"][hpr_3b]
                    y_pr_3b = b["y_pr"][hpr_3b].unsqueeze(1).expand_as(r0["r0_pr_z_span"][hpr_3b])
                    l_r0_pr_3b = (F.binary_cross_entropy_with_logits(r0["r0_pr_z_span"][hpr_3b], y_pr_3b, reduction="none") * cm_3b).sum() / (cm_3b.sum() + 1e-6)
                loss = l_ai + 0.60 * l_pr + 0.35 * l_apd + 4.0 * l_zchar + 0.20 * l_r0_pr_3b
            (loss / float(ga)).backward()
            if is_step_end:
                torch.nn.utils.clip_grad_norm_(model.rung0.parameters(), 1.0)
                opt_pdr0.step()
        del r0_ref
        ev_post3b = _eval_fit_summary(predict_v230_rows(model, fit_rows_all, fcache, tokenizer, device, eval_cache=fit_eval_cache), fit_rows_all, "fit")
        ev_r0_post = ev_post3b["r0"]
        deep_post_sel = float(ev_post3b["sel"])
        pr_post_ap = float(ev_post3b.get("promo", {}).get("pr_auc", 0.0))
        r0_post_score = 0.5 * ev_r0_post["r_at_fpr1pct"] + 0.5 * ev_r0_post["r_at_fpr05pct"]
        if r0_pre_score > r0_post_score or deep_post_sel < deep_pre_sel - 0.0002 or pr_post_ap < pr_pre_ap - 0.0015:
            model.rung0.load_state_dict({k: v.to(device) for k, v in r0_init_sd.items()})
            print(f"[Stage3b-R0 DeepGuard] Reverted rung0 (r0 {r0_pre_score:.4f}->{r0_post_score:.4f}, deep_sel {deep_pre_sel:.5f}->{deep_post_sel:.5f}, pr {pr_pre_ap:.4f}->{pr_post_ap:.4f})", flush=True)
        else:
            print(f"[Stage3b-R0] Improved rung0 ({r0_pre_score:.4f} -> {r0_post_score:.4f}, deep_sel {deep_pre_sel:.5f}->{deep_post_sel:.5f}, pr {pr_pre_ap:.4f}->{pr_post_ap:.4f})", flush=True)
    else:
        print("[Stage3b-R0] Skipped (pdr0_steps=0, preserving exact z_char alignment with ai_head!)", flush=True)

    # Fuse RepConv17 algebraically, keep FP16 pre-quant snapshot, apply exact MGVZ12 roundtrip, fit EBA-H + Clean LUTs!
    model.rung0.fuse_repconv_inplace()
    pre_rt_sd = {k: (v.detach().half().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()) for k, v in model.state_dict().items()}
    rt_final = apply_mgvz12_roundtrip_inplace(model, tensor_codec_overrides=best_codec_ov, gs=64)

    # Fit Low-FPR Deep-Anchored EBA-H (AI + Promo) strictly on cal_fit (NEVER let 90%-HU unweighted BCE overload weak R0!)
    fit_rows = fit_rows_all
    cert_rows = cert_rows_all
    p_fit_pre = predict_v230_rows(model, fit_rows, fcache, tokenizer, device, eval_cache=fit_eval_cache)
    y_f_ai_np = np.array([float(r["y_ai"]) for r in fit_rows], dtype=np.float32)
    best_w_ai, best_s_ai = 0.0, -1.0
    for w_c in (0.00, 0.02, 0.04, 0.06, 0.08):
        z_c = np.clip(p_fit_pre["logit_ai_deep"] + w_c * p_fit_pre["logit_ai_r0"], p_fit_pre["logit_ai_deep"] - 1.2, p_fit_pre["logit_ai_deep"] + 1.2)
        mc = compute_binary_metrics(z_c, y_f_ai_np)
        sc = 0.40 * mc["r_at_fpr1pct"] + 0.35 * mc["r_at_fpr05pct"] + 0.15 * mc["roc_auc"] + 0.10 * mc["pr_auc"]
        if sc > best_s_ai:
            best_s_ai, best_w_ai = sc, w_c
    p_r_ai = max(1e-4, min(1.0 - 1e-4, best_w_ai / 0.22))
    with torch.no_grad():
        model.eba_ai.r_raw.fill_(math.log(p_r_ai / (1.0 - p_r_ai)))
        model.eba_ai.theta.fill_(1.0)
        model.eba_ai.bias.fill_(0.0)
        model.eba_ai.m_pos.fill_(1.2)
        model.eba_ai.m_neg.fill_(1.2)
    print(f"[EBA-H AI Low-FPR Fit] w_r0={best_w_ai:.3f} (fit_lowfpr={best_s_ai:.5f})", flush=True)

    has_pr_f = np.array([int(r.get("has_pr", 0)) == 1 for r in fit_rows], dtype=bool)
    best_w_pr, best_s_pr = 0.0, -1.0
    if int(has_pr_f.sum()) >= 40:
        y_f_pr_np = np.array([float(r["y_pr"]) for r, m in zip(fit_rows, has_pr_f) if m], dtype=np.float32)
        for w_c in (0.00, 0.02, 0.04, 0.06, 0.08):
            z_c = np.clip(p_fit_pre["logit_pr_deep"][has_pr_f] + w_c * p_fit_pre["logit_pr_r0"][has_pr_f], p_fit_pre["logit_pr_deep"][has_pr_f] - 1.2, p_fit_pre["logit_pr_deep"][has_pr_f] + 1.2)
            mc = compute_binary_metrics(z_c, y_f_pr_np)
            sc = 0.50 * mc["pr_auc"] + 0.30 * mc["r_at_fpr1pct"] + 0.20 * mc["r_at_fpr05pct"]
            if sc > best_s_pr:
                best_s_pr, best_w_pr = sc, w_c
    p_r_pr = max(1e-4, min(1.0 - 1e-4, best_w_pr / 0.22))
    with torch.no_grad():
        model.eba_pr.r_raw.fill_(math.log(p_r_pr / (1.0 - p_r_pr)))
        model.eba_pr.theta.fill_(1.0)
        model.eba_pr.bias.fill_(0.0)
        model.eba_pr.m_pos.fill_(1.2)
        model.eba_pr.m_neg.fill_(1.2)
    print(f"[EBA-H Promo Low-FPR Fit] w_r0={best_w_pr:.3f} (fit_pr={best_s_pr:.5f})", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    for k, v in model.state_dict().items():
        if k.startswith(("eba_ai.", "eba_pr.")):
            pre_rt_sd[k] = v.detach().half().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
    torch.save(pre_rt_sd, out_dir / f"{args.tag}_fp16_master.pt")

    # Re-predict on fit & cert with bit-exact MGVZ12 weights & fitted EBA-H (pre-cached 25x faster!)
    p_fit = predict_v230_rows(model, fit_rows, fcache, tokenizer, device, eval_cache=fit_eval_cache)
    p_cert = predict_v230_rows(model, cert_rows, fcache, tokenizer, device, eval_cache=cert_eval_cache)
    t_ai, t_pr, lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, clean_cal = _fit_v230_clean_luts(
        p_fit, p_cert, fit_rows, cert_rows, n_cert_old=len(cert_rows),
        ood_fpr_cap=float(args.ood_fpr_cap), q3_fpr_cap=float(args.q3_fpr_cap), nonpr_fpr_cap=0.003,
        smoke_test=bool(args.smoke_test), l37_max_q3_gap=float(args.l37_max_q3_gap),
    )
    print(f"[v2.3.0 CleanCal] {clean_cal}", flush=True)

    # v2.5.0 Zero-FN Dual-Task SCRC/IUT R0 Safe Human-Reject Exit Policy strictly certified on cal_cert!
    r0_pol = _fit_zero_fn_r0_exit_v250(p_cert, cert_rows, lut_ai_r0, lut_pr_r0)
    print(f"[v2.5.0 ZeroFN-R0Exit] {r0_pol}", flush=True)

    manifest = {
        "version": args.tag,
        "arch": args.arch,
        "codec": best_codec,
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "r0_exit_tau_lo": r0_pol["r0_exit_tau_lo"],
        "r0_exit_tau_pr": r0_pol["r0_exit_tau_pr"],
        "r0_exit_apd_min": r0_pol["r0_exit_apd_min"],
        "r0_exit_max_chars": r0_pol["r0_exit_max_chars"],
        "r0_cert_exit_rate": r0_pol["r0_cert_exit_rate"],
        "clean_cal_report": clean_cal,
    }
    exp_rep = export_v230_release_bundle(
        model, tok_p, manifest, out_dir, version=args.tag, charlm_path=ch_p,
        tensor_codec_overrides=best_codec_ov, max_bootable_mib=9.50,
    )
    final_summary = {
        "tag": args.tag,
        "arch": args.arch,
        "elapsed_s": round(time.time() - t_all, 1),
        "tensorleap": {
            "requested": str(args.tensorleap_backbone),
            "active_initial": af_active_mode,
            "active_final": getattr(model, "_tensorleap_mode", "off"),
            "tail_bf16": bool(args.tensorleap_tail_bf16),
            "pauc_bank_w": float(args.pauc_bank_w),
            "pauc_bank_cap": int(args.pauc_bank_cap),
            "multi_ema": multi_ema_decays,
            "multi_ema_result": multi_ema_report,
            "qat_sam_rho": float(args.qat_sam_rho),
        },
        "bridge_reports": bridge["reports"],
        "lardo_codec_shootout": codec_scores,
        "winning_codec": best_codec,
        "post_qat_fit_sel": round(float(best_q_sel), 5),
        "qat_adopted": bool(best_q_sel > best_codec_sel),
        "clean_cal": clean_cal,
        "export_ci": exp_rep,
    }
    (out_dir / f"metrics-{args.tag}.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"\n[v2.3.0 DONE] {args.tag} | boot={exp_rep['bootable_mib']}/9.50 MiB | CI_PASS={exp_rep['all_ci_pass']} | Forb=({exp_rep['forb_r0']},{exp_rep['forb_deep']}) | P1={exp_rep['p1_pad_invariance_max']:.1e} | F6_xor={exp_rep['f6_u32_xor']} | elapsed={final_summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
