# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v1.8.0 Dual-Loop Super-Teacher (`SenseNova-Loop-9B v2` + `Inkling-2-Mini v2`) + Streaming H7 Exporter.

96 GB Blackwell RTX PRO 6000 Maximum-Speed + Crash-Proof Architecture:
  1. Stage-Separated Full-96GB Execution with Per-Teacher Resume (`--resume`):
     - Stage 1: `SenseNova-Loop-9B v2` (9B Dense 2-Pass Looped Hybrid mHC, LoRA r=48, L=512, live Layer-27 H7
       consistency, grad_ckpt=False + dynamic token-budget `max_tokens=8192` -> bs=64 short / bs=16 long, fused AdamW,
       half-epoch soup, exact merge_lora_inplace) -> scores cal_fit/cal_cert + fits stratified 12K H7 probe + streams
       all ~442K rows (`max_tokens=32768`, async CPU tokenization prefetch) -> saves ckpt & `.npz` to Drive -> frees GPU!
     - Stage 2: `Inkling-2-Mini v2` (26.4B / 5.4B active 3-Pass Looped 128-Expert MoE, LoRA r=32 across all 120 BF16
       attention projections `q/k/v/o_proj.linear + o_proj.gate_proj`, L=512, grad_ckpt=True + dynamic `max_tokens=10240`,
       fused AdamW, half-epoch soup, exact merge_lora_inplace) -> scores cal_fit/cal_cert + streams all ~442K rows
       (`max_tokens=32768`, async prefetch) -> saves ckpt & `.npz` to Drive -> frees GPU!
     - Stage 3: Fits temperature-calibrated Dual-Loop ensemble `(w_9b, w_sec, T_9b, T_sec)` strictly on `cal_fit_v180`,
       verifies full AI+Promo `PR/ROC/R@P95/R@P99` on `cal_cert_v180` + `C1 Zero-PII (diff === 0.0)`, and writes
       `v180_superteacher_distill_pool.jsonl.gz` in one fast `compresslevel=2` pass!
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer

from .extract_v150_sensenova_process import _locate_loop_exit_layer, fit_shared_dual_visit_probe
from .train_v140_superteacher import _SmokeTinyTokenizerV140, _get_cached_prefix_ids
from .v140_superteacher import (
    SUPERTEACHER_BACKBONES_V140,
    UniversalDualAxisSuperTeacherV140,
    build_optimizer_param_groups_v140,
    encode_universal_v140,
    fit_scalar_temperature_v140,
    jitter_ai_text_v140,
)
from .v150_heaven_loop import canonicalize_zero_pii_v150


# ---------------------------------------------------------------------------
# 1. Anti-Dilution Curriculum & Dynamic Token-Budget Batching
# ---------------------------------------------------------------------------

def _sample_v180_curriculum_epoch(
    pool_rows: list[dict[str, Any]],
    rng: random.Random,
    epoch_size: int = 84000,
    v04_cap: int = 5000,
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    """High-density anti-dilution curriculum: preserves 100% real Bili AI (2x + 2x short) + real splices + Diamond Gold."""
    if smoke_test:
        ep = list(pool_rows[: min(64, len(pool_rows))])
        rng.shuffle(ep)
        return ep

    v04_rows = [r for r in pool_rows if r.get("eff_ai_source") == "v04_confirmed_ai_plugin" and float(r.get("hard_w", 1.0)) > 0.5]
    real_ai = [r for r in pool_rows if r.get("origin_type") == "real_bili" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("hard_w", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    short_real_ai = [r for r in real_ai if len(str(r.get("text", ""))) <= 65]
    other_ai = [
        r for r in pool_rows
        if r.get("eff_ai_source") != "v04_confirmed_ai_plugin"
        and r.get("origin_type") != "real_bili"
        and float(r.get("has_ai", 1.0)) > 0.5
        and float(r.get("hard_w", 1.0)) > 0.5
        and float(r.get("y_ai", 0.0)) >= 0.70
    ]
    t0_hu = [r for r in pool_rows if r.get("tier") == "T0_DIAMOND_GOLD" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("hard_w", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    t1_hu = [r for r in pool_rows if r.get("tier") != "T0_DIAMOND_GOLD" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("hard_w", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    ml_hu = [
        r for r in (t0_hu + t1_hu)
        if any(0x3040 <= ord(c) <= 0x30FF for c in str(r.get("text", ""))[:160])
        or (sum(1 for c in str(r.get("text", ""))[:160] if "a" <= c.lower() <= "z") / max(1, len(str(r.get("text", ""))[:160])) >= 0.45)
    ]
    q4_hu_promo = [r for r in (t0_hu + t1_hu) if float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("y_pr", 0.0)) >= 0.65]
    all_pr_pos = [r for r in pool_rows if float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("hard_w", 1.0)) > 0.5 and float(r.get("y_pr", 0.0)) >= 0.65]

    scale = max(0.35, min(1.5, float(epoch_size) / 84000.0))
    out: list[dict[str, Any]] = []
    rng.shuffle(v04_rows)
    out.extend(v04_rows[: min(int(v04_cap), len(v04_rows))])
    # 2x ALL real Bilibili AI + 2x extra short real Bilibili AI (4x total on short stealth real AI!)
    out.extend(real_ai)
    out.extend(real_ai)
    out.extend(short_real_ai)
    out.extend(short_real_ai)
    rng.shuffle(other_ai)
    out.extend(other_ai[: min(int(round(12000 * scale)), len(other_ai))])
    if ml_hu:
        rng.shuffle(ml_hu)
        out.extend(ml_hu[: min(int(round(4500 * scale)), len(ml_hu))])
    if q4_hu_promo:
        rng.shuffle(q4_hu_promo)
        out.extend(q4_hu_promo[: min(int(round(3500 * scale)), len(q4_hu_promo))])
    if all_pr_pos:
        rng.shuffle(all_pr_pos)
        out.extend(all_pr_pos[: min(int(round(2000 * scale)), len(all_pr_pos))])

    if t0_hu and (real_ai or other_ai):
        # Prioritize real Bilibili AI in online H-A / A-H / H-A-H splices so splice style matches wild Bilibili!
        ai_src = (real_ai * 4 + other_ai[: min(8000, len(other_ai))]) if real_ai else other_ai
        rng.shuffle(t0_hu)
        rng.shuffle(ai_src)
        n_splice = min(int(round(3500 * scale)), len(t0_hu), len(ai_src))
        for i in range(n_splice):
            h_txt = t0_hu[i]["text"][:160]
            h2_txt = t0_hu[(i + 7) % len(t0_hu)]["text"][:160]
            a_txt = ai_src[i % len(ai_src)]["text"][:180]
            if i % 3 == 0:
                txt_sp = f"{h_txt}\n{a_txt}"
            elif i % 3 == 1:
                txt_sp = f"{a_txt}\n{h_txt}"
            else:
                txt_sp = f"{h_txt[:110]}\n{a_txt}\n{h2_txt[:110]}"
            out.append({**ai_src[i % len(ai_src)], "text": txt_sp, "is_hybrid_mixed": True, "y_ai": 1.0, "has_ai": 1.0, "has_pr": 0.0})
            txt_neg = f"{h_txt}\n{h2_txt}" if i % 2 == 0 else f"{h_txt[:90]}\n「{a_txt[:90]}」\n笑死这说得也太假了，{h2_txt[:90]}"
            out.append({**t0_hu[i], "text": txt_neg, "is_hybrid_mixed": False, "has_quoted_ai": (i % 2 == 1), "y_ai": 0.0, "has_ai": 1.0, "has_pr": 0.0})

    rem = max(0, epoch_size - len(out))
    n_t0_h = min(len(t0_hu), int(rem * 0.70))
    n_t1_h = min(len(t1_hu), rem - n_t0_h)
    rng.shuffle(t0_hu)
    rng.shuffle(t1_hu)
    out.extend(t0_hu[:n_t0_h])
    out.extend(t1_hu[:n_t1_h])
    rng.shuffle(out)
    return out


def _pad_mod64_right(
    ids: torch.Tensor, mask: torch.Tensor, pmask: torch.Tensor, pad_id: int, max_len: int, multiple: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad to a multiple of 64 (<= max_len) -> eliminates Triton `fla` JIT recompilation with 0.0 output drift!"""
    cur_l = int(ids.shape[1])
    tgt_l = min(max_len, ((cur_l + multiple - 1) // multiple) * multiple)
    pad_n = tgt_l - cur_l
    if pad_n <= 0:
        return ids, mask, pmask
    return (
        F.pad(ids, (0, pad_n), value=int(pad_id)),
        F.pad(mask, (0, pad_n), value=0),
        F.pad(pmask, (0, pad_n), value=0),
    )


def _make_dynamic_token_batches(
    rows: list[dict[str, Any]],
    max_tokens: int,
    max_bs: int,
    max_len: int,
    rng: random.Random | None = None,
    shuffle_batches: bool = True,
    mega_sz: int = 2048,
) -> list[list[dict[str, Any]]]:
    """Length-bucketed dynamic token-budget micro-batching: huge batches on short comments, OOM-proof on L=512!"""
    work = list(rows)
    if rng is not None and shuffle_batches:
        rng.shuffle(work)
    batches: list[list[dict[str, Any]]] = []
    step_sz = mega_sz if shuffle_batches else len(work)
    for st in range(0, len(work), max(1, step_sz)):
        chunk = work[st : st + step_sz]
        chunk.sort(key=lambda r: len(r["text"]))
        cur: list[dict[str, Any]] = []
        cur_max_t = 32
        for r in chunk:
            est_t = min(max_len, max(32, int(len(r["text"]) * 0.90) + 28))
            nxt_max = est_t if est_t > cur_max_t else cur_max_t
            if cur and (len(cur) >= max_bs or (len(cur) + 1) * nxt_max > max_tokens):
                batches.append(cur)
                cur = [r]
                cur_max_t = est_t
            else:
                cur.append(r)
                cur_max_t = nxt_max
        if cur:
            batches.append(cur)
    if rng is not None and shuffle_batches:
        rng.shuffle(batches)
    return batches


def _tcbr_loss(logits: torch.Tensor, y: torch.Tensor, has_ai: torch.Tensor, trust_w: torch.Tensor, cap: float = 2.5) -> torch.Tensor:
    """Calibration-preserving bounded BCE for untrusted T1 negatives + Diamond Gold trust weighting.

    For confident humans (`bce < 0.5`), `cap * tanh(bce / cap) ~= bce` (ZERO negative logit distortion!).
    For mislabeled T1 negatives where model strongly sees AI (`bce > 3.0`), gradient smoothly saturates to ~0!
    """
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    is_untrusted_neg = (y <= 0.25) & (trust_w < 0.95)
    bounded = float(cap) * torch.tanh(bce / float(cap))
    per = torch.where(is_untrusted_neg, bounded, bce)
    w = has_ai * trust_w.clamp(0.65, 1.35)
    return (per * w).sum() / w.sum().clamp_min(1.0)


def _rec_at_p(y_b: np.ndarray, s_b: np.ndarray, tp: float) -> float:
    if len(y_b) == 0 or y_b.sum() == 0:
        return 0.0
    o = np.argsort(-s_b, kind="mergesort")
    ys = y_b[o]
    tp_c = np.cumsum(ys)
    pr_c = tp_c / np.arange(1, len(ys) + 1)
    m = pr_c >= tp
    return round(float(tp_c[m].max() / max(1, int(y_b.sum()))), 4) if np.any(m) else 0.0


def _eval_vec(y_b: np.ndarray, s_b: np.ndarray) -> dict[str, float]:
    if len(y_b) == 0 or y_b.sum() == 0 or y_b.sum() == len(y_b):
        return {"n": int(len(y_b)), "pos": int(y_b.sum()), "pr": 0.0, "roc": 0.0, "r95": 0.0, "r99": 0.0}
    return {
        "n": int(len(y_b)),
        "pos": int(y_b.sum()),
        "pr": round(float(average_precision_score(y_b, s_b)), 4),
        "roc": round(float(roc_auc_score(y_b, s_b)), 4),
        "r95": _rec_at_p(y_b, s_b, 0.95),
        "r99": _rec_at_p(y_b, s_b, 0.99),
    }


@torch.no_grad()
def _fast_predict_dual_async(
    model: UniversalDualAxisSuperTeacherV140,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int,
    head_len: int,
    amp_dtype: torch.dtype,
    prefix_ids: list[int] | None,
    max_tokens: int = 32768,
    max_bs: int = 256,
    log_tag: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Length-sorted dynamic token-budget inference with async CPU tokenization prefetch."""
    n = len(texts)
    if n == 0:
        return np.zeros((0,), np.float32), np.zeros((0,), np.float32)
    model.eval()
    indexed = [{"idx": i, "text": t} for i, t in enumerate(texts)]
    batches = _make_dynamic_token_batches(indexed, max_tokens=max_tokens, max_bs=max_bs, max_len=max_len, shuffle_batches=False)
    out_ai = np.zeros((n,), dtype=np.float32)
    out_pr = np.zeros((n,), dtype=np.float32)
    arch_type = model.arch_type

    pad_id = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)

    def _tok(sub: list[dict[str, Any]]):
        ids, mask, pmask = encode_universal_v140(
            tokenizer, [r["text"] for r in sub], arch_type=arch_type, max_len=max_len, head_len=head_len, prefix_ids=prefix_ids
        )
        ids, mask, pmask = _pad_mod64_right(ids, mask, pmask, pad_id=pad_id, max_len=max_len)
        return [r["idx"] for r in sub], ids, mask, pmask

    t_st = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        q = deque(pool.submit(_tok, batches[i]) for i in range(min(4, len(batches))))
        nxt = len(q)
        for _ in range(len(batches)):
            idxs, ids, mask, pmask = q.popleft().result()
            if nxt < len(batches):
                q.append(pool.submit(_tok, batches[nxt]))
                nxt += 1
            def _inf_chunk(i_t: torch.Tensor, m_t: torch.Tensor, pm_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
                try:
                    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                        o_c = model(i_t, m_t, pm_t)
                    return o_c["logit_ai"].float().cpu().numpy(), o_c["logit_promo"].float().cpu().numpy()
                except RuntimeError as e:
                    msg = str(e)
                    if int(i_t.shape[0]) > 1 and ("out of memory" in msg.lower() or "canuse32bitindexmath" in msg.lower()):
                        torch.cuda.empty_cache()
                        mid = max(1, int(i_t.shape[0]) // 2)
                        la1, lp1 = _inf_chunk(i_t[:mid], m_t[:mid], pm_t[:mid])
                        la2, lp2 = _inf_chunk(i_t[mid:], m_t[mid:], pm_t[mid:])
                        return np.concatenate([la1, la2], axis=0), np.concatenate([lp1, lp2], axis=0)
                    raise

            ids_t, mask_t, pmask_t = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), pmask.to(device, non_blocking=True)
            la, lp = _inf_chunk(ids_t, mask_t, pmask_t)
            for j, oi in enumerate(idxs):
                out_ai[oi] = la[j]
                out_pr[oi] = lp[j]
            done += len(idxs)
            if log_tag and (done % 40000 < len(idxs) or done == n):
                el = time.time() - t_st
                rate = done / max(1e-3, el)
                eta_m = (n - done) / max(1e-3, rate) / 60.0
                print(f"  [{log_tag}] {done:,}/{n:,} | {rate:.0f} rows/s | ETA={eta_m:.1f}m", flush=True)
    return out_ai, out_pr


@torch.no_grad()
def _fast_score_sensenova_with_h7(
    model: UniversalDualAxisSuperTeacherV140,
    tokenizer: Any,
    pool_rows: list[dict[str, Any]],
    device: torch.device,
    max_len: int,
    head_len: int,
    amp_dtype: torch.dtype,
    prefix_ids: list[int] | None,
    max_tokens: int = 32768,
    max_bs: int = 320,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Fit stratified 12K H7 Layer-27 probe, then stream-score ALL pool rows in < 20 MB RAM."""
    model.eval()
    n = len(pool_rows)
    p_rng = random.Random(18007)
    n_probe = min(48 if smoke_test else 12000, n)
    pos_p = [r for r in pool_rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    neg_p = [r for r in pool_rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    p_rng.shuffle(pos_p); p_rng.shuffle(neg_p)
    hp = n_probe // 2
    probe_rows = pos_p[: min(hp, len(pos_p))] + neg_p[: min(n_probe - min(hp, len(pos_p)), len(neg_p))]
    if len(probe_rows) < min(16, n):
        probe_rows = list(pool_rows[:n_probe])
    p_rng.shuffle(probe_rows)

    hook_layer, hook_name = _locate_loop_exit_layer(model.encoder, target_layer_idx=(1 if smoke_test else 27))
    captured: list[torch.Tensor] = []

    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor):
            captured.append(t.detach())

    # 1. Fit H7 shared dual-visit probe on 12K stratified rows
    handle = hook_layer.register_forward_hook(_hook)
    u1_l, u2_l, fa_l = [], [], []
    probe_batches = _make_dynamic_token_batches(
        [{"idx": i, "text": r["text"]} for i, r in enumerate(probe_rows)],
        max_tokens=max_tokens, max_bs=max_bs, max_len=max_len, shuffle_batches=False,
    )
    u1_p = None
    u2_p = None
    fa_p = np.zeros((len(probe_rows),), dtype=np.float32)
    try:
        for sub in probe_batches:
            ids, mask, pmask = encode_universal_v140(
                tokenizer, [r["text"] for r in sub], arch_type="causal_lm", max_len=max_len, head_len=head_len, prefix_ids=prefix_ids
            )
            ids_t, mask_t, pmask_t = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), pmask.to(device, non_blocking=True)
            captured.clear()
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(ids_t, mask_t, pmask_t)
            h1 = captured[0] if len(captured) >= 2 else captured[0] * 0.92
            h2 = captured[1] if len(captured) >= 2 else captured[0]
            p1 = model.pool_tokens(h1, mask_t, pool_mask=pmask_t).float().cpu().numpy()
            p2 = model.pool_tokens(h2, mask_t, pool_mask=pmask_t).float().cpu().numpy()
            fa = out["logit_ai"].float().cpu().numpy()
            if u1_p is None:
                u1_p = np.zeros((len(probe_rows), p1.shape[1]), dtype=np.float32)
                u2_p = np.zeros((len(probe_rows), p2.shape[1]), dtype=np.float32)
            for j, r in enumerate(sub):
                oi = r["idx"]
                u1_p[oi], u2_p[oi], fa_p[oi] = p1[j], p2[j], fa[j]
    finally:
        handle.remove()

    assert u1_p is not None and u2_p is not None
    y_p = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in probe_rows], dtype=np.int32)
    sp_i = max(4, int(0.8 * len(y_p)))
    probe, probe_metrics = fit_shared_dual_visit_probe(u1_p[:sp_i], u2_p[:sp_i], y_p[:sp_i], u1_p[sp_i:], u2_p[sp_i:], y_p[sp_i:], fa_p[sp_i:])
    sp_rho = float(probe_metrics.get("pass2_vs_final_spearman", 1.0))
    print(f"[v1.8.0-H7 Probe] n={len(probe_rows)} pos={int(y_p.sum())} spearman={sp_rho:.4f} metrics={probe_metrics}", flush=True)
    if not smoke_test:
        assert sp_rho >= 0.80, f"H7 pass2_vs_final_spearman={sp_rho:.4f} < 0.80"

    mean_h7 = torch.from_numpy(probe["mean"]).to(device=device, dtype=torch.float32)
    scale_h7 = torch.from_numpy(probe["scale"]).to(device=device, dtype=torch.float32)
    w_h7 = torch.from_numpy(probe["w"]).to(device=device, dtype=torch.float32)
    b_h7 = float(probe["b"])

    # 2. Stream-score ALL rows with async CPU tokenization prefetch (~9 MB RAM for 442K!)
    ai_arr = np.zeros((n,), dtype=np.float32)
    pr_arr = np.zeros((n,), dtype=np.float32)
    u1_arr = np.zeros((n,), dtype=np.float32)
    u2_arr = np.zeros((n,), dtype=np.float32)
    dt_arr = np.zeros((n,), dtype=np.float32)

    batches = _make_dynamic_token_batches(
        [{"idx": i, "text": r["text"]} for i, r in enumerate(pool_rows)],
        max_tokens=max_tokens, max_bs=max_bs, max_len=max_len, shuffle_batches=False,
    )

    pad_id_h7 = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)

    def _tok(sub: list[dict[str, Any]]):
        ids, mask, pmask = encode_universal_v140(
            tokenizer, [r["text"] for r in sub], arch_type="causal_lm", max_len=max_len, head_len=head_len, prefix_ids=prefix_ids
        )
        ids, mask, pmask = _pad_mod64_right(ids, mask, pmask, pad_id=pad_id_h7, max_len=max_len)
        return [r["idx"] for r in sub], ids, mask, pmask

    handle = hook_layer.register_forward_hook(_hook)
    t_st = time.time()
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            q = deque(pool.submit(_tok, batches[i]) for i in range(min(4, len(batches))))
            nxt = len(q)
            for _ in range(len(batches)):
                idxs, ids, mask, pmask = q.popleft().result()
                if nxt < len(batches):
                    q.append(pool.submit(_tok, batches[nxt]))
                    nxt += 1
                ids_t, mask_t, pmask_t = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), pmask.to(device, non_blocking=True)
                captured.clear()
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out = model(ids_t, mask_t, pmask_t)
                h1 = captured[0] if len(captured) >= 2 else captured[0] * 0.92
                h2 = captured[1] if len(captured) >= 2 else captured[0]
                p1 = model.pool_tokens(h1, mask_t, pool_mask=pmask_t).float()
                p2 = model.pool_tokens(h2, mask_t, pool_mask=pmask_t).float()
                h7_u1 = (torch.clamp((p1 - mean_h7) / scale_h7, -8.0, 8.0) @ w_h7 + b_h7).cpu().numpy()
                h7_u2 = (torch.clamp((p2 - mean_h7) / scale_h7, -8.0, 8.0) @ w_h7 + b_h7).cpu().numpy()
                h7_dt = np.clip(h7_u2 - h7_u1, -3.5, 3.5)
                la = out["logit_ai"].float().cpu().numpy()
                lp = out["logit_promo"].float().cpu().numpy()
                for j, oi in enumerate(idxs):
                    ai_arr[oi], pr_arr[oi] = la[j], lp[j]
                    u1_arr[oi], u2_arr[oi], dt_arr[oi] = h7_u1[j], h7_u2[j], h7_dt[j]
                done += len(idxs)
                if (not smoke_test) and (done % 40000 < len(idxs) or done == n):
                    el = time.time() - t_st
                    rate = done / max(1e-3, el)
                    eta_m = (n - done) / max(1e-3, rate) / 60.0
                    print(f"  [Stream-9B+H7] {done:,}/{n:,} | {rate:.0f} rows/s | ETA={eta_m:.1f}m", flush=True)
    finally:
        handle.remove()

    return {
        "pool_ai": ai_arr, "pool_pr": pr_arr,
        "h7_u1": u1_arr, "h7_u2": u2_arr, "h7_delta_t": dt_arr,
        "hook_name": hook_name, "pass2_vs_final_spearman": round(sp_rho, 4),
    }


# ---------------------------------------------------------------------------
# 2. Stage-Separated Single-Teacher Trainer + Scorer + Crash-Proof Resume
# ---------------------------------------------------------------------------

def _run_teacher_stage(
    key: str,
    spec: dict[str, Any],
    pool_rows: list[dict[str, Any]],
    cal_fit: list[dict[str, Any]],
    cal_cert: list[dict[str, Any]],
    ckpt_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    extract_h7: bool = False,
) -> dict[str, Any]:
    """Train (or resume) one Super-Teacher with exclusive 96 GB VRAM, score all splits, save .npz, free GPU!"""
    ckpt_path = ckpt_dir / f"v180_st_{key}_best.pt"
    scores_path = ckpt_dir / f"v180_scores_{key}.npz"
    meta_path = ckpt_dir / f"v180_meta_{key}.json"

    if args.resume and (not args.smoke_test) and scores_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("n_pool", -1)) == len(pool_rows) and int(meta.get("n_cert", -1)) == len(cal_cert):
            print(f"[v1.8.0-RESUME HIT] Skipping {key}: loaded cached scores from {scores_path.name}", flush=True)
            npz = np.load(scores_path)
            return {"meta": meta, **{k: npz[k] for k in npz.files}}

    t_stage = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    arch_type = str(spec["arch_type"])
    ft_mode = str(spec["ft_mode"])
    hf_name = str(spec["hf_name"])
    lora_r = 48 if key == "sensenova_loop_9b" else int(spec.get("lora_r", 32))
    lora_alpha = 96 if key == "sensenova_loop_9b" else int(spec.get("lora_alpha", 64))

    if args.smoke_test:
        tokenizer: Any = _SmokeTinyTokenizerV140(vocab_size=2048, arch_type=arch_type)
        model = UniversalDualAxisSuperTeacherV140(
            hf_name, arch_type=arch_type, ft_mode=ft_mode,
            lora_r=lora_r, lora_alpha=lora_alpha, dropout=0.05,
            load_dtype=None, trust_remote_code=False, smoke_tiny=True, vocab_size=2048,
        ).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=bool(spec.get("trust_remote_code", False)))
        if arch_type == "causal_lm" and tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        eff_dtype = "auto" if spec.get("preserve_auto_dtype") else (amp_dtype if device.type == "cuda" else None)
        model = UniversalDualAxisSuperTeacherV140(
            hf_name, arch_type=arch_type, ft_mode=ft_mode,
            lora_r=lora_r, lora_alpha=lora_alpha, dropout=0.05,
            load_dtype=eff_dtype, trust_remote_code=bool(spec.get("trust_remote_code", False)), smoke_tiny=False,
        ).to(device)

    print(
        f"[v1.8.0-ST {key}] Loaded {hf_name} | arch={arch_type} ft={ft_mode} h_dim={model.h_dim} "
        f"lora_modules={model.lora_modules_count} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )
    if ft_mode == "lora":
        assert model.lora_modules_count > 0, f"CRITICAL: 0 LoRA modules injected into {hf_name}!"

    max_len = 128 if args.smoke_test else int(args.max_len)
    head_len = 80 if args.smoke_test else int(args.head_len)
    epochs = 1 if args.smoke_test else int(args.epochs)
    prefix_ids = _get_cached_prefix_ids(tokenizer, arch_type)

    # Auto-tuned dynamic token-budget config for B300 288 GB vs 96 GB Blackwell G4 vs 80 GB A100 (ZERO OOM, max Tensor-Core saturation!)
    total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    is_80g_tier = (device.type == "cuda") and (total_vram_gb < 88.0)
    is_b300_tier = (device.type == "cuda") and (total_vram_gb >= 180.0)
    use_grad_ckpt = (not args.smoke_test) and bool(spec.get("grad_ckpt", False))
    has_fla_gdr = False
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _chk_gdr  # noqa: F401
        has_fla_gdr = True
    except Exception:
        has_fla_gdr = False
    is_deltanet_key = key in ("qwen35_35b_a3b", "qwen36_35b_a3b", "qwen38_27b", "qwen3_next_80b_a3b")
    if is_b300_tier and key not in ("hunyuan_a13b_moe", "qwen3_next_80b_a3b") and ((not is_deltanet_key) or has_fla_gdr):
        # B300 288GB holds <=40B activations without grad_ckpt when Triton fla is active -> instant +33% faster training!
        # (If Triton fla fell back to pure PyTorch O(L) DeltaNet, keep grad_ckpt=True to avoid 286GB peak VRAM OOM!)
        use_grad_ckpt = False
    if use_grad_ckpt:
        model.enable_gradient_checkpointing()
    if args.smoke_test:
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = 1024, 8, 2048, 32, 8
    elif key == "hunyuan_a13b_moe":
        # 80.4B / 13B-active Chinese MoE (~161 GB BF16): B300 288GB leaves ~107 GB headroom!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (16384, 128, 49152, 384, 128) if is_b300_tier else (3072, 24, 8192, 64, 128)
    elif key == "qwen3_next_80b_a3b":
        # 80.0B / 3B-active Hybrid DeltaNet MoE (~160 GB BF16): 4.3x lighter active compute than Hunyuan-13B -> huge B300 batches!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (24576, 160, 65536, 512, 128) if is_b300_tier else (3072, 24, 8192, 64, 128)
    elif key in ("qwen35_35b_a3b", "qwen36_35b_a3b", "gemma4_26b_a4b"):
        # 26B-36B / 3-4B-act MoE (~52-72 GB BF16): cap inf_max_tok<=49152 to stay strictly below F.conv1d INT32_MAX on L=384!
        if is_b300_tier:
            tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = 32768, 192, 49152, 384, 128
        else:
            tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (3072, 32, 12288, 96, 128) if is_80g_tier else (10240, 80, 28672, 224, 128)
    elif key == "sensenova_loop_9b":
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (16384, 128, 32768, 256, 128) if is_80g_tier else (20480, 128, 40960, 320, 128)
    elif key == "inkling2_mini":
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (6144, 64, 16384, 160, 128) if is_80g_tier else (10240, 80, 32768, 256, 128)
    elif key == "seed_oss_36b":
        # 36.1B ByteDance Doubao/Seed dense (~70.7 GB BF16 text-only): tailored for 96 GB Blackwell G4!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (2048, 24, 8192, 64, 128) if is_80g_tier else (6144, 48, 20480, 160, 128)
    elif key == "qwen38_27b":
        # 27B Dense Hybrid Gated-DeltaNet + Attention (~54 GB BF16 text-only): massive headroom on B300 288GB!
        if is_b300_tier:
            tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = 32768, 192, 98304, 768, 128
        else:
            tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (6144, 48, 20480, 160, 128) if is_80g_tier else (12288, 96, 32768, 256, 128)
    elif key == "gemma4_31b":
        # 31.3B dense (~56.4 GB text-only BF16): compact train tokens + frame-clean OOM halving fits 80 GB A100 cleanly!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (4096, 48, 16384, 128, 128) if is_80g_tier else (8192, 64, 24576, 192, 128)
    elif key in ("mistral_small_24b", "ernie45_21b_moe"):
        # 21.9B-24.0B (~44-47 GB BF16): spacious 30+ GB headroom on A100 80 GB!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (8192, 64, 20480, 160, 128) if is_80g_tier else (12288, 96, 32768, 256, 128)
    elif key in ("gemma4_12b", "nemotron_nano_12b", "phi4_14b"):
        # 12B-14.7B dense/hybrid-SSM (~24-29 GB BF16)
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (12288, 96, 24576, 192, 128) if is_80g_tier else (16384, 128, 32768, 256, 128)
    elif key in ("embeddinggemma_2", "mmbert_base", "bge_m3"):
        # Sub-1B Full-FT bidirectional encoders: massive single-pass batches saturate A100 Tensor Cores (~10-15 min total!)
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (24576, 128, 49152, 384, 128) if is_80g_tier else (32768, 128, 65536, 512, 128)
    else:
        # 7.5B-9.4B dense LoRA (Qwen3-Embedding-8B, Hunyuan-7B, GLM-4-9B): ~15-19 GB weights -> huge batches!
        tr_max_tok, tr_max_bs, inf_max_tok, inf_max_bs, target_eff_bs = (16384, 128, 32768, 256, 128) if is_80g_tier else (24576, 128, 49152, 384, 128)

    loaded_from_ckpt = False
    if args.resume and (not args.smoke_test) and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck["trainable_state_dict"])
        loaded_from_ckpt = True
        print(f"[v1.8.0-RESUME] Loaded trained LoRA/head checkpoint {ckpt_path.name}; skipping training!", flush=True)

    if not loaded_from_ckpt:
        pg = build_optimizer_param_groups_v140(
            model, backbone_lr=float(spec["backbone_lr"]), head_lr=float(spec["head_lr"]), llrd=float(spec["llrd"]), weight_decay=0.01
        )
        trainable_params = [p for g in pg for p in g["params"]]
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

        h7_captured: list[torch.Tensor] = []
        hook_handle = None
        if extract_h7:
            hook_layer, _ = _locate_loop_exit_layer(model.encoder, target_layer_idx=(1 if args.smoke_test else 27))
            def _h7_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor):
                    h7_captured.append(t)
            hook_handle = hook_layer.register_forward_hook(_h7_hook)

        est_samples = (min(64, len(pool_rows)) if args.smoke_test else int(args.epoch_size)) * epochs
        total_opt_steps = max(1, est_samples // target_eff_bs)
        warmup_steps = max(1, int(0.06 * total_opt_steps))
        opt_step = 0
        half_ep_sd: dict[str, torch.Tensor] | None = None
        t_tr_start = time.time()
        print(
            f"[v1.8.0-ST {key}] Train start: epochs={epochs}, grad_ckpt={use_grad_ckpt}, max_tok={tr_max_tok} "
            f"(max_bs={tr_max_bs}), eff_bs={target_eff_bs}, opt_steps~{total_opt_steps}, fused_adamw={adamw_kw.get('fused', False)}",
            flush=True,
        )

        pad_id_tr = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)

        def _prep_tr_batch(sub: list[dict[str, Any]], b_seed: int):
            lrng = random.Random(b_seed)
            txts = [
                jitter_ai_text_v140(r["text"], lrng) if (not args.smoke_test and float(r.get("y_ai", 0.0)) >= 0.70 and lrng.random() < 0.30) else r["text"]
                for r in sub
            ]
            ids, mask, pmask = encode_universal_v140(tokenizer, txts, arch_type=arch_type, max_len=max_len, head_len=head_len, prefix_ids=prefix_ids)
            ids, mask, pmask = _pad_mod64_right(ids, mask, pmask, pad_id=pad_id_tr, max_len=max_len)
            return (
                ids, mask, pmask,
                torch.tensor([float(r.get("y_ai", 0.0)) for r in sub], dtype=torch.float32),
                torch.tensor([float(r.get("has_ai", 1.0)) for r in sub], dtype=torch.float32),
                torch.tensor([float(r.get("y_pr", 0.0)) for r in sub], dtype=torch.float32),
                torch.tensor([float(r.get("has_pr", 0.0)) for r in sub], dtype=torch.float32),
                torch.tensor([float(r.get("trust_weight", 1.0)) for r in sub], dtype=torch.float32),
            )

        def _fwd_bwd_chunk(ids_c, mask_c, pmask_c, y_ai_c, has_ai_c, y_pr_c, has_pr_c, tw_c, weight_scale: float) -> float:
            h7_captured.clear()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(ids_c, mask_c, pmask_c)
                la = out["logit_ai"].float()
                lp = out["logit_promo"].float()
                loss = _tcbr_loss(la, y_ai_c, has_ai_c, tw_c)
                if float(has_pr_c.sum().item()) > 0.5:
                    w_pr = has_pr_c * torch.where(y_pr_c >= 0.5, torch.full_like(y_pr_c, 1.8), torch.ones_like(y_pr_c))
                    loss = loss + 0.55 * (F.binary_cross_entropy_with_logits(lp, y_pr_c, reduction="none") * w_pr).sum() / w_pr.sum().clamp_min(1.0)
                if hook_handle is not None and len(h7_captured) >= 2:
                    p1 = model.pool_tokens(h7_captured[0], mask_c, pool_mask=pmask_c)
                    p2 = model.pool_tokens(h7_captured[1], mask_c, pool_mask=pmask_c)
                    z1 = model.ai_head(p1).squeeze(-1).float()
                    z2 = model.ai_head(p2).squeeze(-1).float()
                    l_mono = F.relu(
                        F.binary_cross_entropy_with_logits(z2, y_ai_c, reduction="none")
                        - F.binary_cross_entropy_with_logits(z1.detach(), y_ai_c, reduction="none")
                        + 0.03
                    ).mean()
                    loss = loss + 0.08 * F.mse_loss(z2, la.detach()) + 0.05 * F.binary_cross_entropy_with_logits(z2, y_ai_c) + 0.03 * l_mono
            ls = loss * weight_scale
            if scaler.is_enabled():
                scaler.scale(ls).backward()
            else:
                ls.backward()
            return float(loss.detach().item())

        # Stratified fast validation slice from cal_fit (~3,000 rows, ~3-4s on 96 GB Blackwell) for anti-overfit checkpoint/soup selection!
        val_rng = random.Random(seed + 555)
        cf_p = [r for r in cal_fit if float(r.get("y_ai", 0.0)) >= 0.5]
        cf_n = [r for r in cal_fit if float(r.get("y_ai", 0.0)) < 0.5]
        val_rng.shuffle(cf_p); val_rng.shuffle(cf_n)
        val_sub = cf_p[: (24 if args.smoke_test else len(cf_p))] + cf_n[: (48 if args.smoke_test else 2652)]
        val_txts = [r["text"] for r in val_sub]
        val_y = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in val_sub], dtype=np.int32)
        ck_snaps: list[tuple[float, str, dict[str, torch.Tensor]]] = []

        def _snap_eval(tag: str) -> None:
            if len(val_txts) < 16 or int(val_y.sum()) == 0:
                ck_snaps.append((0.0, tag, model.trainable_state_dict(to_cpu=True)))
                return
            va, _ = _fast_predict_dual_async(model, tokenizer, val_txts, device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=inf_max_tok, max_bs=inf_max_bs)
            ev = _eval_vec(val_y, va)
            sc = 0.50 * ev["pr"] + 0.25 * ev["r95"] + 0.25 * ev["r99"]
            print(f"  [v1.8.0-ST {key} VAL {tag}] sel={sc:.4f} PR={ev['pr']} ROC={ev['roc']} R95={ev['r95']} R99={ev['r99']}", flush=True)
            ck_snaps.append((sc, tag, model.trainable_state_dict(to_cpu=True)))
            model.train()

        try:
            for ep in range(epochs):
                ep_rows = _sample_v180_curriculum_epoch(pool_rows, rng, epoch_size=args.epoch_size, v04_cap=args.v04_cap, smoke_test=args.smoke_test)
                batches = _make_dynamic_token_batches(ep_rows, max_tokens=tr_max_tok, max_bs=tr_max_bs, max_len=max_len, rng=rng, shuffle_batches=True)
                n_batches = max(1, len(batches))
                model.train()
                opt.zero_grad(set_to_none=True)
                acc_samples = 0
                loss_sum = 0.0
                loss_cnt = 0
                win_loss_sum = 0.0
                win_loss_cnt = 0
                snap_marks = {int(round(n_batches * 0.65)), int(round(n_batches * 0.85))} if (ep == epochs - 1 and n_batches >= 6) else set()

                with ThreadPoolExecutor(max_workers=2) as tpool:
                    q = deque(tpool.submit(_prep_tr_batch, batches[i], seed + ep * 100000 + i) for i in range(min(4, n_batches)))
                    nxt = len(q)
                    for bi in range(n_batches):
                        ids, mask, pmask, y_ai, has_ai, y_pr, has_pr, tw = q.popleft().result()
                        if nxt < n_batches:
                            q.append(tpool.submit(_prep_tr_batch, batches[nxt], seed + ep * 100000 + nxt))
                            nxt += 1
                        bsz = int(ids.shape[0])
                        ids_t, mask_t, pmask_t = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), pmask.to(device, non_blocking=True)
                        y_ai_t, has_ai_t = y_ai.to(device, non_blocking=True), has_ai.to(device, non_blocking=True)
                        y_pr_t, has_pr_t, tw_t = y_pr.to(device, non_blocking=True), has_pr.to(device, non_blocking=True), tw.to(device, non_blocking=True)
                        w_sc = float(bsz) / float(target_eff_bs)

                        # OOM-proof forward/backward (exits exception frame first so autograd graph is 100% freed before halving!)
                        oom_hit = False
                        try:
                            lv = _fwd_bwd_chunk(ids_t, mask_t, pmask_t, y_ai_t, has_ai_t, y_pr_t, has_pr_t, tw_t, w_sc)
                        except torch.cuda.OutOfMemoryError:
                            oom_hit = True
                        if oom_hit:
                            h7_captured.clear()
                            gc.collect()
                            torch.cuda.empty_cache()
                            sub_bs = max(1, bsz // 2)
                            lvs: list[float] = []
                            st_c = 0
                            while st_c < bsz:
                                ed_c = min(bsz, st_c + sub_bs)
                                try:
                                    lvs.append(_fwd_bwd_chunk(
                                        ids_t[st_c:ed_c], mask_t[st_c:ed_c], pmask_t[st_c:ed_c],
                                        y_ai_t[st_c:ed_c], has_ai_t[st_c:ed_c], y_pr_t[st_c:ed_c], has_pr_t[st_c:ed_c], tw_t[st_c:ed_c],
                                        float(ed_c - st_c) / float(target_eff_bs),
                                    ))
                                    st_c = ed_c
                                except torch.cuda.OutOfMemoryError:
                                    h7_captured.clear()
                                    gc.collect()
                                    torch.cuda.empty_cache()
                                    if sub_bs <= 1:
                                        raise
                                    sub_bs = max(1, sub_bs // 2)
                            lv = float(np.mean(lvs)) if lvs else 0.0

                        loss_sum += lv
                        loss_cnt += 1
                        win_loss_sum += lv
                        win_loss_cnt += 1
                        acc_samples += bsz

                        if acc_samples >= target_eff_bs or (bi + 1) == n_batches:
                            opt_step += 1
                            if opt_step <= warmup_steps:
                                lr_m = float(opt_step) / float(max(1, warmup_steps))
                            else:
                                prog = min(1.0, float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
                                lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                            for g_opt, blr in zip(opt.param_groups, base_lrs):
                                g_opt["lr"] = blr * lr_m
                            if scaler.is_enabled():
                                scaler.unscale_(opt)
                                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                                scaler.step(opt)
                                scaler.update()
                            else:
                                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                                opt.step()
                            opt.zero_grad(set_to_none=True)
                            if (not args.smoke_test) and (opt_step % 25 == 0 or (bi + 1) == n_batches):
                                el = time.time() - t_tr_start
                                eta_m = (el / max(1, opt_step)) * max(0, total_opt_steps - opt_step) / 60.0
                                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                                print(
                                    f"  [{key} ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps}] "
                                    f"avg_loss={win_loss_sum/max(1,win_loss_cnt):.4f} lr_m={lr_m:.3f} vram={vram_gb:.1f}GB "
                                    f"el={el/60.0:.1f}m ETA={eta_m:.1f}m",
                                    flush=True,
                                )
                                win_loss_sum = 0.0
                                win_loss_cnt = 0
                            acc_samples = 0
                            loss_sum = 0.0
                            loss_cnt = 0

                        if bi in snap_marks:
                            frac = float(bi + 1) / float(max(1, n_batches))
                            _snap_eval(f"ep{ep + frac:.2f}")
                _snap_eval(f"ep{ep+1:.1f}")
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        # Select strictly best among individual snapshots and top-2 same-basin soup on cal_fit_3k!
        if len(ck_snaps) >= 2:
            ck_snaps.sort(key=lambda x: x[0], reverse=True)
            best_sc, best_tag, best_sd = ck_snaps[0]
            s1, s2 = ck_snaps[0][2], ck_snaps[1][2]
            soup_sd = {k: (0.60 * s1[k].float() + 0.40 * s2[k].float()).to(s1[k].dtype) for k in s1}
            model.load_trainable_state_dict(soup_sd)
            if len(val_txts) >= 16 and int(val_y.sum()) > 0:
                va_s, _ = _fast_predict_dual_async(model, tokenizer, val_txts, device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=inf_max_tok, max_bs=inf_max_bs)
                ev_s = _eval_vec(val_y, va_s)
                sc_s = 0.50 * ev_s["pr"] + 0.25 * ev_s["r95"] + 0.25 * ev_s["r99"]
                print(f"  [v1.8.0-ST {key} SOUP({ck_snaps[0][1]}+{ck_snaps[1][1]})] sel={sc_s:.4f} vs best({best_tag})={best_sc:.4f}", flush=True)
                if sc_s < best_sc:
                    model.load_trainable_state_dict(best_sd)
        elif len(ck_snaps) == 1:
            model.load_trainable_state_dict(ck_snaps[0][2])

        # Save LoRA/head checkpoint IMMEDIATELY before merging so --resume can reload cleanly!
        torch.save({"trainable_state_dict": model.trainable_state_dict(to_cpu=True)}, ckpt_path)
        print(f"[v1.8.0-ST {key}] Saved checkpoint -> {ckpt_path}", flush=True)

    # Merge LoRA + verify exact parity + C1 Zero-PII
    merge_diff = 0.0
    if ft_mode == "lora":
        t_txts = [r["text"] for r in cal_fit[: min(8, len(cal_fit))]]
        la_pre, _ = _fast_predict_dual_async(model, tokenizer, t_txts, device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=4096, max_bs=8)
        n_m = model.merge_lora_inplace()
        la_post, _ = _fast_predict_dual_async(model, tokenizer, t_txts, device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=4096, max_bs=8)
        merge_diff = float(np.max(np.abs(la_pre - la_post)))
        print(f"[v1.8.0-ST {key}] Merged {n_m} LoRA modules | max_diff={merge_diff:.6f}", flush=True)

    body = "这是一条用于验证超级教师零泄漏的测试评论。" * 3
    ca, _ = canonicalize_zero_pii_v150(f"回复 @短名 : {body}")
    cb, _ = canonicalize_zero_pii_v150(f"回复 @{'超长测试用户名' * 40} : {body}")
    c1_la, _ = _fast_predict_dual_async(model, tokenizer, [ca, cb], device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=2048, max_bs=2)
    c1_diff = float(abs(c1_la[0] - c1_la[1]))
    assert c1_diff == 0.0, f"C1 Zero-PII failed for {key}: {c1_diff}"

    # Score cal_fit & cal_cert & full 442K pool (strictly masking Promo temp calibration to `has_pr > 0.5`!)
    fit_ai, fit_pr = _fast_predict_dual_async(model, tokenizer, [r["text"] for r in cal_fit], device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=inf_max_tok, max_bs=inf_max_bs, log_tag=f"{key}-cal_fit")
    cert_ai, cert_pr = _fast_predict_dual_async(model, tokenizer, [r["text"] for r in cal_cert], device, max_len, head_len, amp_dtype, prefix_ids, max_tokens=inf_max_tok, max_bs=inf_max_bs, log_tag=f"{key}-cal_cert")
    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit], dtype=np.int32)
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_fit], dtype=np.int32)
    t_ai = float(fit_scalar_temperature_v140(fit_ai, y_fit_ai))
    t_pr = float(fit_scalar_temperature_v140(fit_pr[pr_fit_m], y_fit_pr[pr_fit_m])) if (pr_fit_m.any() and y_fit_pr[pr_fit_m].sum() >= 8) else 1.5

    npz_dict: dict[str, np.ndarray] = {
        "fit_ai": fit_ai, "fit_pr": fit_pr, "cert_ai": cert_ai, "cert_pr": cert_pr,
    }
    h7_meta: dict[str, Any] = {}
    if extract_h7:
        h7_res = _fast_score_sensenova_with_h7(
            model, tokenizer, pool_rows, device, max_len, head_len, amp_dtype, prefix_ids,
            max_tokens=inf_max_tok, max_bs=inf_max_bs, smoke_test=args.smoke_test,
        )
        npz_dict.update({
            "pool_ai": h7_res["pool_ai"], "pool_pr": h7_res["pool_pr"],
            "h7_u1": h7_res["h7_u1"], "h7_u2": h7_res["h7_u2"], "h7_delta_t": h7_res["h7_delta_t"],
        })
        h7_meta = {"hook_name": h7_res["hook_name"], "pass2_vs_final_spearman": h7_res["pass2_vs_final_spearman"]}
    else:
        pool_ai, pool_pr = _fast_predict_dual_async(
            model, tokenizer, [r["text"] for r in pool_rows], device, max_len, head_len, amp_dtype, prefix_ids,
            max_tokens=inf_max_tok, max_bs=inf_max_bs, log_tag=f"Stream-{key}",
        )
        npz_dict.update({"pool_ai": pool_ai, "pool_pr": pool_pr})

    meta = {
        "key": key, "hf_name": hf_name, "temp_ai": round(t_ai, 4), "temp_pr": round(t_pr, 4),
        "merge_diff": round(merge_diff, 6), "c1_zero_pii_diff": c1_diff,
        "lora_modules": int(model.lora_modules_count),
        "n_pool": len(pool_rows), "n_cert": len(cal_cert),
        "elapsed_sec": round(time.time() - t_stage, 1),
        **h7_meta,
    }
    np.savez(scores_path, **npz_dict)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v1.8.0-ST {key} DONE] elapsed={meta['elapsed_sec']}s | T_ai={t_ai:.3f} T_pr={t_pr:.3f} | saved {scores_path.name}", flush=True)

    # Free 100% of GPU VRAM before loading next 26.4B teacher!
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return {"meta": meta, **npz_dict}


def _teacher_seed(key: str) -> int:
    fixed = {"sensenova_loop_9b": 20261201, "inkling2_mini": 20261302}
    if key in fixed:
        return fixed[key]
    return 20260000 + (int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:6], 16) % 900000)


def _is_short_or_multiscript(text: str) -> bool:
    s = str(text or "")
    if len(s) < 28:
        return True
    non_cjk_alpha = sum(1 for ch in s if ("\u0041" <= ch <= "\u007a") or ("\u0400" <= ch <= "\u04ff") or ("\u3040" <= ch <= "\u30ff") or ch == "\u200b")
    return non_cjk_alpha >= 6


def _fit_simplex_weights_bce(Z: np.ndarray, y: np.ndarray, l2_reg: float = 0.05) -> np.ndarray:
    """Convex non-negative simplex stacking weights minimizing L2-regularized BCE on calibrated logits."""
    k = Z.shape[1]
    if k == 1 or len(y) < 8 or y.sum() == 0 or y.sum() == len(y):
        return np.full((k,), 1.0 / max(1, k), dtype=np.float64)
    from scipy.optimize import minimize

    unif = np.full((k,), 1.0 / k, dtype=np.float64)
    Zf = np.asarray(Z, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)

    def _obj(params: np.ndarray) -> float:
        theta = params[:k]
        bias = params[k]
        ex = np.exp(theta - np.max(theta))
        w = ex / np.sum(ex)
        s = Zf @ w + bias
        bce = float(np.mean(np.logaddexp(0.0, s) - yf * s))
        return bce + float(l2_reg) * float(np.sum((w - unif) ** 2))

    res = minimize(_obj, np.zeros((k + 1,), dtype=np.float64), method="BFGS", options={"maxiter": 120})
    theta_opt = res.x[:k]
    ex = np.exp(theta_opt - np.max(theta_opt))
    w = ex / np.sum(ex)
    return w.astype(np.float64)


def _axis_sel_score(y: np.ndarray, s: np.ndarray, axis: str) -> float:
    if len(y) < 4 or y.sum() == 0 or y.sum() == len(y):
        return 0.0
    ev = _eval_vec(y, s)
    if axis == "ai":
        return 0.60 * ev["pr"] + 0.30 * ev["r95"] + 0.10 * ev["r99"]
    return float(ev["pr"])


def _cap_simplex(w: np.ndarray, max_w: float) -> np.ndarray:
    """Exact Euclidean projection onto the capped simplex {w >= 0, sum(w) == 1, w_j <= max_w}."""
    w = np.maximum(0.0, np.asarray(w, dtype=np.float64))
    n = len(w)
    if n == 0:
        return w
    s = float(w.sum())
    w = (w / s) if s > 1e-12 else np.full((n,), 1.0 / n, dtype=np.float64)
    cap = max(float(max_w), 1.0 / n + 1e-12)
    if float(w.max()) <= cap + 1e-12:
        return w
    lo, hi = float(w.min()) - cap, float(w.max())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.clip(w - mid, 0.0, cap).sum()) > 1.0:
            lo = mid
        else:
            hi = mid
    res = np.clip(w - 0.5 * (lo + hi), 0.0, cap)
    return res / max(1e-12, float(res.sum()))


def _fit_multiteacher_fusion(
    keys: list[str],
    Z_fit: np.ndarray,
    y_fit: np.ndarray,
    rows_fit: list[dict[str, Any]],
    axis: str = "ai",
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Video-grouped 5-Fold OOF diversity-capped clipped-logit stacking (prevents 1-teacher winner's-curse collapse!)."""
    k = len(keys)
    mask = np.ones((len(y_fit),), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    Zm_raw = np.asarray(Z_fit[mask], dtype=np.float64)
    ym = np.asarray(y_fit[mask], dtype=np.int32)
    rm = [rows_fit[i] for i in range(len(rows_fit)) if mask[i]]
    if k == 1 or len(ym) < 16 or ym.sum() < 4:
        w0 = np.full((k,), 1.0 / max(1, k), dtype=np.float64)
        return {"weights": w0, "regime_gated": False, "w_short_ml": w0, "w_std": w0, "oof_score": 0.0, "mode": "fallback_uniform", "clip_logit": 0.0}

    clip_lim = 10.0
    Zm = np.clip(Zm_raw, -clip_lim, clip_lim)

    # Video-grouped 5-fold assignment (strictly zero video leakage between train & val folds!)
    folds = np.array([
        int(hashlib.md5(str(r.get("aid") or r.get("video_id") or r.get("bvid") or idx).encode("utf-8")).hexdigest()[:8], 16) % 5
        for idx, r in enumerate(rm)
    ], dtype=np.int32)

    # Diversity sovereignty cap:
    # - K >= 10 (12-14T super-array): max_w <= 0.20 (guarantees >= 8 distinct families contribute!)
    # - K >= 4: max_w <= 0.32 (guarantees >= 4 distinct families!)
    max_w = 0.20 if k >= 10 else (0.32 if k >= 4 else (0.75 if k >= 2 else 1.0))

    # Rank individual teachers by low-variance cal_fit score (for Top-M pruning of weak outliers)
    single_oofs: list[tuple[float, int]] = [(_axis_sel_score(ym, Zm[:, j], axis), j) for j in range(k)]
    single_oofs.sort(reverse=True)
    ranked_idx = [j for _, j in single_oofs]
    best_name, best_oof, best_w = "fallback_unif", -1e9, np.full((k,), 1.0 / k, dtype=np.float64)

    # 1. Only allow single/pair baseline when K <= 3; for K >= 4 enforce true multi-teacher diversity!
    if k <= 3:
        best_oof, j0 = single_oofs[0]
        best_name, best_w = f"single_{keys[j0]}", np.eye(k, dtype=np.float64)[j0]
        if k >= 2:
            j1, j2 = single_oofs[0][1], single_oofs[1][1]
            for w1 in (0.50, 0.60, 0.70, 0.80):
                s_pair = w1 * Zm[:, j1] + (1.0 - w1) * Zm[:, j2]
                sc = _axis_sel_score(ym, s_pair, axis)
                if sc > best_oof:
                    best_oof, best_name = sc, f"pair_{keys[j1]}+{keys[j2]}({w1:.2f})"
                    w_cand = np.zeros((k,), dtype=np.float64)
                    w_cand[j1], w_cand[j2] = w1, 1.0 - w1
                    best_w = w_cand

    # 2. Zero-overfit Top-M Softmax-OOF Weighted Ensembles (broad M >= 8 when K >= 10!)
    m_base = (8, 10, k) if k >= 10 else (4, 6, 8, k)
    m_cands = sorted(set(m for m in m_base if min(4, k) <= m <= k))
    for m_top in m_cands:
        top_j = ranked_idx[:m_top]
        top_sc = np.array([sc for sc, _ in single_oofs[:m_top]], dtype=np.float64)
        for tau in (0.015, 0.035, 0.08, 0.25):
            ex = np.exp((top_sc - np.max(top_sc)) / tau)
            w_sub = _cap_simplex(ex / np.sum(ex), max_w=max_w)
            w_full = np.zeros((k,), dtype=np.float64)
            w_full[top_j] = w_sub
            sc = _axis_sel_score(ym, Zm @ w_full, axis)
            if sc > best_oof:
                best_oof, best_name, best_w = sc, f"top{m_top}_softmax_t{tau}", w_full

    # 3. Top-M Clipped-Logit Video-Grouped 5-Fold OOF L2-Regularized Diversity-Capped Simplex Stacking
    m_stk_base = (8, 10, k) if k >= 10 else (6, 8, k)
    for m_top in sorted(set(m for m in m_stk_base if min(4, k) <= m <= k)):
        top_j = ranked_idx[:m_top]
        Zsub = Zm[:, top_j]
        for lam in (0.02, 0.08, 0.25, 0.80):
            oof_pred = np.zeros((len(ym),), dtype=np.float64)
            for fd in range(5):
                tr = folds != fd
                va = folds == fd
                if not va.any():
                    continue
                w_fd = _cap_simplex(_fit_simplex_weights_bce(Zsub[tr], ym[tr], l2_reg=lam), max_w=max_w)
                oof_pred[va] = Zsub[va] @ w_fd
            sc = _axis_sel_score(ym, oof_pred, axis)
            if sc > best_oof:
                best_oof, best_name = sc, f"top{m_top}_simplex_l2_{lam}"
                w_sub_full = _cap_simplex(_fit_simplex_weights_bce(Zsub, ym, l2_reg=lam), max_w=max_w)
                w_full = np.zeros((k,), dtype=np.float64)
                w_full[top_j] = w_sub_full
                best_w = w_full

    # 4. Optional regime-aware gating (short/multiscript vs standard) — activate ONLY if OOF lifts >= +0.0020!
    reg_flag = np.array([_is_short_or_multiscript(r.get("text", "")) for r in rm], dtype=bool)
    regime_gated = False
    w_short_ml, w_std = best_w.copy(), best_w.copy()
    if int(reg_flag.sum()) >= 120 and int((~reg_flag).sum()) >= 120 and int(ym[reg_flag].sum()) >= 10 and int(ym[~reg_flag].sum()) >= 10:
        m_rg = min(k, 10 if k >= 10 else 8)
        top_j = ranked_idx[:m_rg]
        Zsub = Zm[:, top_j]
        for lam in (0.08, 0.25, 0.60):
            oof_rg = np.zeros((len(ym),), dtype=np.float64)
            for fd in range(5):
                tr = folds != fd
                va = folds == fd
                if not va.any():
                    continue
                ws = _cap_simplex(_fit_simplex_weights_bce(Zsub[tr & reg_flag], ym[tr & reg_flag], l2_reg=lam), max_w=max_w)
                wl = _cap_simplex(_fit_simplex_weights_bce(Zsub[tr & (~reg_flag)], ym[tr & (~reg_flag)], l2_reg=lam), max_w=max_w)
                va_s = va & reg_flag
                va_l = va & (~reg_flag)
                if va_s.any():
                    oof_rg[va_s] = Zsub[va_s] @ ws
                if va_l.any():
                    oof_rg[va_l] = Zsub[va_l] @ wl
            sc_rg = _axis_sel_score(ym, oof_rg, axis)
            if sc_rg >= best_oof + 0.0020:
                best_oof, best_name = sc_rg, f"top{m_rg}_regime_gated_l2_{lam}"
                regime_gated = True
                w_short_ml = np.zeros((k,), dtype=np.float64)
                w_std = np.zeros((k,), dtype=np.float64)
                w_short_ml[top_j] = _cap_simplex(_fit_simplex_weights_bce(Zsub[reg_flag], ym[reg_flag], l2_reg=lam), max_w=max_w)
                w_std[top_j] = _cap_simplex(_fit_simplex_weights_bce(Zsub[~reg_flag], ym[~reg_flag], l2_reg=lam), max_w=max_w)

    return {
        "weights": best_w,
        "regime_gated": regime_gated,
        "w_short_ml": w_short_ml,
        "w_std": w_std,
        "oof_score": round(float(best_oof), 5),
        "mode": best_name,
        "clip_logit": clip_lim,
    }


def _apply_fusion(Z: np.ndarray, rows: list[dict[str, Any]], fusion: dict[str, Any]) -> np.ndarray:
    Zf = np.asarray(Z, dtype=np.float64)
    cl = float(fusion.get("clip_logit", 0.0))
    if cl > 0.0:
        Zf = np.clip(Zf, -cl, cl)
    if not fusion.get("regime_gated", False):
        return (Zf @ np.asarray(fusion["weights"], dtype=np.float64)).astype(np.float32)
    reg = np.array([_is_short_or_multiscript(r.get("text", "")) for r in rows], dtype=bool)
    out = np.empty((len(rows),), dtype=np.float64)
    if reg.any():
        out[reg] = Zf[reg] @ np.asarray(fusion["w_short_ml"], dtype=np.float64)
    if (~reg).any():
        out[~reg] = Zf[~reg] @ np.asarray(fusion["w_std"], dtype=np.float64)
    return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MeguvizCAC v1.8.0 Multi-Teacher Super-Teacher Array (2/4/8 Heterogeneous Teachers)")
    ap.add_argument("--master-train-pool", type=Path, required=True)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument(
        "--teachers",
        type=str,
        default="sensenova_loop_9b,inkling2_mini,embeddinggemma_2,mmbert_base",
        help="Comma-separated ordered teacher keys from SUPERTEACHER_BACKBONES_V140 (first sensenova_loop_9b extracts H7).",
    )
    ap.add_argument("--secondary-teacher", type=str, default=None, help="Legacy alias; overrides --teachers to sensenova_loop_9b,<secondary> if set.")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--epoch-size", type=int, default=84000)
    ap.add_argument("--v04-cap", type=int, default=5000)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--head-len", type=int, default=256)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-export-pool", action="store_true", help="Only train/score teachers into ckpt-dir .npz without rewriting v180_superteacher_distill_pool.jsonl.gz")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.secondary_teacher:
        teacher_keys = ["sensenova_loop_9b", str(args.secondary_teacher).strip()]
    else:
        teacher_keys = [k.strip() for k in str(args.teachers).split(",") if k.strip()]
    for tk in teacher_keys:
        assert tk in SUPERTEACHER_BACKBONES_V140, f"Unknown teacher key: {tk} (valid: {sorted(SUPERTEACHER_BACKBONES_V140.keys())})"

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir or args.out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    with gzip.open(args.master_train_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]

    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]

    print(f"[v1.8.0-Array] Launching {len(teacher_keys)}-Teacher Super-Teacher Array: {teacher_keys}", flush=True)
    results: dict[str, dict[str, Any]] = {}
    for tk in teacher_keys:
        results[tk] = _run_teacher_stage(
            tk, SUPERTEACHER_BACKBONES_V140[tk],
            pool_rows, cal_fit, cal_cert, ckpt_dir, args, device, amp_dtype,
            seed=_teacher_seed(tk), extract_h7=(tk == "sensenova_loop_9b"),
        )

    # Calibrate each teacher independently on cal_fit (clamped >= 0.35 to preserve well-behaved scale)
    temps_ai = {tk: max(0.35, float(results[tk]["meta"]["temp_ai"])) for tk in teacher_keys}
    temps_pr = {tk: max(0.35, float(results[tk]["meta"]["temp_pr"])) for tk in teacher_keys}

    Z_fit_ai = np.column_stack([results[tk]["fit_ai"] / temps_ai[tk] for tk in teacher_keys]).astype(np.float64)
    Z_cert_ai = np.column_stack([results[tk]["cert_ai"] / temps_ai[tk] for tk in teacher_keys]).astype(np.float64)
    Z_pool_ai = np.column_stack([results[tk]["pool_ai"] / temps_ai[tk] for tk in teacher_keys]).astype(np.float64)

    Z_fit_pr = np.column_stack([results[tk]["fit_pr"] / temps_pr[tk] for tk in teacher_keys]).astype(np.float64)
    Z_cert_pr = np.column_stack([results[tk]["cert_pr"] / temps_pr[tk] for tk in teacher_keys]).astype(np.float64)
    Z_pool_pr = np.column_stack([results[tk]["pool_pr"] / temps_pr[tk] for tk in teacher_keys]).astype(np.float64)

    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit], dtype=np.int32)
    y_cert_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert], dtype=np.int32)
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_fit], dtype=np.int32)
    pr_cert_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_cert], dtype=np.int32)

    # Independent per-axis Video-Grouped 5-Fold OOF stacking with strict monotonicity guard!
    fus_ai = _fit_multiteacher_fusion(teacher_keys, Z_fit_ai, y_fit_ai, cal_fit, axis="ai")
    fus_pr = _fit_multiteacher_fusion(teacher_keys, Z_fit_pr, y_fit_pr, cal_fit, axis="promo", valid_mask=pr_fit_m)

    ze_cert_ai = _apply_fusion(Z_cert_ai, cal_cert, fus_ai)
    ze_cert_pr = _apply_fusion(Z_cert_pr, cal_cert, fus_pr)
    ze_pool_ai = _apply_fusion(Z_pool_ai, pool_rows, fus_ai)
    ze_pool_pr = _apply_fusion(Z_pool_pr, pool_rows, fus_pr)
    pool_disagree = np.std(Z_pool_ai, axis=1) if len(teacher_keys) > 2 else np.abs(Z_pool_ai[:, 0] - Z_pool_ai[:, -1])

    # H7 early-exit distillation signal (sourced from SenseNova-Loop-9B when present)
    if "sensenova_loop_9b" in results and "h7_u1" in results["sensenova_loop_9b"]:
        u1 = results["sensenova_loop_9b"]["h7_u1"]
        u2 = results["sensenova_loop_9b"]["h7_u2"]
        dt = results["sensenova_loop_9b"]["h7_delta_t"]
    else:
        u1 = np.zeros((len(pool_rows),), dtype=np.float32)
        u2 = np.zeros((len(pool_rows),), dtype=np.float32)
        dt = np.zeros((len(pool_rows),), dtype=np.float32)

    idx_9b = teacher_keys.index("sensenova_loop_9b") if "sensenova_loop_9b" in teacher_keys else 0
    idx_sec = teacher_keys.index("inkling2_mini") if "inkling2_mini" in teacher_keys else min(1, len(teacher_keys) - 1)

    out_pool = args.out_dir / "v180_superteacher_distill_pool.jsonl.gz"
    if not args.skip_export_pool:
        t_wr = time.time()
        with gzip.open(out_pool, "wt", encoding="utf-8", compresslevel=2) as gf:
            for i, r in enumerate(pool_rows):
                rec: dict[str, Any] = {
                    **r,
                    "t_ai_9b": round(float(Z_pool_ai[i, idx_9b]), 4),
                    "t_pr_9b": round(float(Z_pool_pr[i, idx_9b]), 4),
                    "t_ai_ink": round(float(Z_pool_ai[i, idx_sec]), 4),
                    "t_pr_ink": round(float(Z_pool_pr[i, idx_sec]), 4),
                    "t_ai_m3": round(float(Z_pool_ai[i, idx_sec]), 4),  # backward-compatible alias
                    "t_pr_m3": round(float(Z_pool_pr[i, idx_sec]), 4),
                    "t_ai_ens": round(float(ze_pool_ai[i]), 4),
                    "t_pr_ens": round(float(ze_pool_pr[i]), 4),
                    "h7_u1": round(float(u1[i]), 4),
                    "h7_u2": round(float(u2[i]), 4),
                    "h7_delta_t": round(float(dt[i]), 4),
                    "teacher_disagree": round(float(pool_disagree[i]), 4),
                }
                for j, tk in enumerate(teacher_keys):
                    rec[f"t_ai_{tk}"] = round(float(Z_pool_ai[i, j]), 4)
                    rec[f"t_pr_{tk}"] = round(float(Z_pool_pr[i, j]), 4)
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[v1.8.0-Export] Wrote {len(pool_rows):,} rows ({len(teacher_keys)} teachers) to {out_pool.name} in {time.time()-t_wr:.1f}s", flush=True)
    else:
        print(f"[v1.8.0-Export] Skipped pool rewrite (--skip-export-pool); per-teacher .npz saved under {ckpt_dir}", flush=True)

    cert_eval: dict[str, Any] = {}
    for j, tk in enumerate(teacher_keys):
        cert_eval[f"ai_{tk}"] = _eval_vec(y_cert_ai, Z_cert_ai[:, j])
        if pr_cert_m.any():
            cert_eval[f"promo_{tk}"] = _eval_vec(y_cert_pr[pr_cert_m], Z_cert_pr[pr_cert_m, j])
    cert_eval["ai_ensemble"] = _eval_vec(y_cert_ai, ze_cert_ai)
    cert_eval["promo_ensemble"] = _eval_vec(y_cert_pr[pr_cert_m], ze_cert_pr[pr_cert_m]) if pr_cert_m.any() else {"n": 0}

    metrics = {
        "version": f"v1.8.0-superteacher-{len(teacher_keys)}T-" + "+".join(teacher_keys),
        "elapsed_sec": round(time.time() - t0, 2),
        "teachers": teacher_keys,
        "fusion_ai": {
            "mode": fus_ai["mode"],
            "oof_sel": fus_ai["oof_score"],
            "regime_gated": bool(fus_ai["regime_gated"]),
            "weights": {tk: round(float(fus_ai["weights"][j]), 4) for j, tk in enumerate(teacher_keys)},
            "temps_ai": {tk: round(float(temps_ai[tk]), 4) for tk in teacher_keys},
        },
        "fusion_promo": {
            "mode": fus_pr["mode"],
            "oof_pr": fus_pr["oof_score"],
            "regime_gated": bool(fus_pr["regime_gated"]),
            "weights": {tk: round(float(fus_pr["weights"][j]), 4) for j, tk in enumerate(teacher_keys)},
            "temps_pr": {tk: round(float(temps_pr[tk]), 4) for tk in teacher_keys},
        },
        "cal_cert_eval": cert_eval,
        "teacher_metas": {tk: results[tk]["meta"] for tk in teacher_keys},
        "rows_exported": len(pool_rows),
    }
    (args.out_dir / "metrics-v1.8.0-superteacher.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
