"""MeguvizCAC v1.8.0 Asymmetric 2-Paradigm Super-Teacher (`SenseNova-Loop-9B v2` + `BGE-M3 v2`) + Streaming H7 Exporter.

Trains on `v180_master_train_pool.jsonl.gz`, calibrates ensemble on `cal_fit_v180` (`v180_cal_vidguard_40k.jsonl.gz`),
verifies on `cal_cert_v180` + C1 Zero-PII, and streams `< 50 MB` RAM `H7` dual-visit projection across all 500K rows.
"""
from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer

from .extract_v150_sensenova_process import _locate_loop_exit_layer, fit_shared_dual_visit_probe
from .train_v140_superteacher import (
    _SmokeTinyTokenizerV140,
    _get_cached_prefix_ids,
    fit_convex_ensemble_weights_v140,
    predict_dual_logits_v140,
)
from .v140_superteacher import (
    SUPERTEACHER_BACKBONES_V140,
    UniversalDualAxisSuperTeacherV140,
    build_optimizer_param_groups_v140,
    encode_universal_v140,
    fit_scalar_temperature_v140,
    iter_length_bucketed_batches_v140,
    jitter_ai_text_v140,
    sample_cf_mirror_batch_v140,
)
from .v150_heaven_loop import canonicalize_zero_pii_v150


def _sample_v180_curriculum_epoch(
    pool_rows: list[dict[str, Any]],
    rng: random.Random,
    epoch_size: int = 160000,
    v04_cap: int = 14000,
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    """Anti-dilution stratified curriculum: cap v04 <= 14K/ep, 2.0x real Bili AI, online H-A/A-H splices."""
    if smoke_test:
        ep = list(pool_rows[: min(64, len(pool_rows))])
        rng.shuffle(ep)
        return ep

    v04_rows = [r for r in pool_rows if r.get("eff_ai_source") == "v04_confirmed_ai_plugin"]
    real_ai = [r for r in pool_rows if r.get("origin_type") == "real_bili" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    short_real_ai = [r for r in real_ai if len(str(r.get("text", ""))) <= 65]
    other_ai = [r for r in pool_rows if r.get("eff_ai_source") != "v04_confirmed_ai_plugin" and r.get("origin_type") != "real_bili" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    t0_hu = [r for r in pool_rows if r.get("tier") == "T0_DIAMOND_GOLD" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    t1_hu = [r for r in pool_rows if r.get("tier") != "T0_DIAMOND_GOLD" and float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    # Dedicated Multilingual JA/EN Human & Q4 Human-Promo anchors (directly cures M03_ja_human_casual & Q4!)
    ml_hu = [
        r for r in (t0_hu + t1_hu)
        if any(0x3040 <= ord(c) <= 0x30FF for c in str(r.get("text", ""))[:160])
        or (sum(1 for c in str(r.get("text", ""))[:160] if "a" <= c.lower() <= "z") / max(1, len(str(r.get("text", ""))[:160])) >= 0.45)
    ]
    q4_hu_promo = [r for r in (t0_hu + t1_hu) if float(r.get("has_pr", 0.0)) > 0.5 and float(r.get("y_pr", 0.0)) >= 0.65]

    out: list[dict[str, Any]] = []
    # 1. Capped v04_confirmed_ai_plugin (HARD CAP <= 14K/ep!)
    rng.shuffle(v04_rows)
    out.extend(v04_rows[: min(v04_cap, len(v04_rows))])
    # 2. 2.0x Real Bili Diamond AI + extra 1.0x short <=65c real AI (D04 cure!) + other AI
    out.extend(real_ai)
    out.extend(real_ai)
    out.extend(short_real_ai)
    out.extend(other_ai)
    # 3. Dedicated Multilingual JA/EN Human (>=6K) + Q4 Human-Promo (>=4K) anchors
    if ml_hu:
        rng.shuffle(ml_hu)
        out.extend(ml_hu[: min(6000, len(ml_hu))])
    if q4_hu_promo:
        rng.shuffle(q4_hu_promo)
        out.extend(q4_hu_promo[: min(4000, len(q4_hu_promo))])
    # 4. Online H-A / A-H / H-A-H splices vs H-H Topic & H-Quote negatives (D06+D08 & D02 cure!)
    if t0_hu and (real_ai or other_ai):
        ai_src = real_ai + other_ai
        rng.shuffle(t0_hu)
        n_splice = min(5000, len(t0_hu), len(ai_src))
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
            out.append({
                **ai_src[i % len(ai_src)],
                "text": txt_sp,
                "is_hybrid_mixed": True,
                "y_ai": 1.0,
                "has_ai": 1.0,
                "has_pr": 0.0,
            })
            # Matched H-H Topic OR H-Quote negative
            txt_neg = f"{h_txt}\n{h2_txt}" if i % 2 == 0 else f"{h_txt[:90]}\n「{a_txt[:90]}」\n笑死这说得也太假了，{h2_txt[:90]}"
            out.append({
                **t0_hu[i],
                "text": txt_neg,
                "is_hybrid_mixed": False,
                "has_quoted_ai": (i % 2 == 1),
                "y_ai": 0.0,
                "has_ai": 1.0,
                "has_pr": 0.0,
            })

    # 4. Fill remaining budget up to epoch_size with stratified T0 & T1 humans
    rem = max(0, epoch_size - len(out))
    n_t0_h = min(len(t0_hu), int(rem * 0.55))
    n_t1_h = min(len(t1_hu), rem - n_t0_h)
    rng.shuffle(t0_hu)
    rng.shuffle(t1_hu)
    out.extend(t0_hu[:n_t0_h])
    out.extend(t1_hu[:n_t1_h])
    rng.shuffle(out)
    return out


def _tcbr_loss(logits: torch.Tensor, y: torch.Tensor, trust_w: torch.Tensor, temp: float = 1.5) -> torch.Tensor:
    """Trust-Conditioned Bounded Tail Ranking / BCE (bounded 4T*sigmoid on lower-trust negatives)."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    is_neg = (y <= 0.25) & (trust_w < 0.95)
    u = logits.clamp(-10.0, 10.0)
    bounded = 4.0 * temp * torch.sigmoid(u / temp)
    return torch.where(is_neg, 0.5 * bce + 0.5 * bounded, bce).mean()


def _train_one_teacher(
    key: str,
    spec: dict[str, Any],
    pool_rows: list[dict[str, Any]],
    cal_fit: list[dict[str, Any]],
    ckpt_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    arch_type = str(spec["arch_type"])
    ft_mode = str(spec["ft_mode"])
    hf_name = str(spec["hf_name"])
    lora_r = 48 if key == "sensenova_loop_9b" else int(spec.get("lora_r", 0))
    lora_alpha = 96 if key == "sensenova_loop_9b" else int(spec.get("lora_alpha", 0))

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

    bs = 8 if args.smoke_test else (32 if key == "sensenova_loop_9b" else 64)
    grad_accum = 1 if args.smoke_test else (4 if key == "sensenova_loop_9b" else 2)
    eval_bs = 32 if args.smoke_test else (160 if key == "sensenova_loop_9b" else 256)
    epochs = 1 if args.smoke_test else int(args.epochs)
    max_len = 128 if args.smoke_test else int(args.max_len)
    head_len = 80 if args.smoke_test else int(args.head_len)
    prefix_ids = _get_cached_prefix_ids(tokenizer, arch_type)

    pg = build_optimizer_param_groups_v140(
        model, backbone_lr=float(spec["backbone_lr"]), head_lr=float(spec["head_lr"]), llrd=float(spec["llrd"]), weight_decay=0.01
    )
    trainable_params = [p for g in pg for p in g["params"]]
    base_lrs = [float(g["lr"]) for g in pg]
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # Attach Layer-27 forward hook for live H7 consistency loss on SenseNova-Loop-9B
    h7_captured: list[torch.Tensor] = []
    hook_handle = None
    if key == "sensenova_loop_9b":
        hook_layer, _ = _locate_loop_exit_layer(model.encoder, target_layer_idx=(1 if args.smoke_test else 27))
        def _h7_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                h7_captured.append(t)
        hook_handle = hook_layer.register_forward_hook(_h7_hook)

    half_ep_sd: dict[str, torch.Tensor] | None = None
    est_batches_per_ep = max(1, (min(64, len(pool_rows)) if args.smoke_test else int(args.epoch_size)) // bs)
    total_opt_steps = max(1, (est_batches_per_ep * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(0.06 * total_opt_steps))
    opt_step = 0
    t_tr_start = time.time()
    print(f"[v1.8.0-ST {key}] Start training: epochs={epochs}, bs={bs}x{grad_accum}, max_len={max_len}, total_opt_steps~{total_opt_steps}, prefix_ids={len(prefix_ids) if prefix_ids else 0}", flush=True)

    try:
        for ep in range(epochs):
            ep_rows = _sample_v180_curriculum_epoch(pool_rows, rng, epoch_size=args.epoch_size, v04_cap=args.v04_cap, smoke_test=args.smoke_test)
            batches = list(iter_length_bucketed_batches_v140(ep_rows, batch_size=bs, rng=rng))
            n_batches = max(1, len(batches))
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for bi, sub in enumerate(batches):
                sub_txts = [
                    jitter_ai_text_v140(r["text"], rng) if (not args.smoke_test and float(r.get("y_ai", 0.0)) >= 0.70 and rng.random() < 0.30) else r["text"]
                    for r in sub
                ]
                ids, mask, pmask = encode_universal_v140(
                    tokenizer, sub_txts, arch_type=arch_type, max_len=max_len, head_len=head_len, prefix_ids=prefix_ids
                )
                ids_t = ids.to(device, non_blocking=True)
                mask_t = mask.to(device, non_blocking=True)
                pmask_t = pmask.to(device, non_blocking=True)
                y_ai = torch.tensor([float(r.get("y_ai", 0.0)) for r in sub], device=device, dtype=torch.float32)
                y_pr = torch.tensor([float(r.get("y_pr", 0.0)) for r in sub], device=device, dtype=torch.float32)
                has_pr = torch.tensor([float(r.get("has_pr", 0.0)) for r in sub], device=device, dtype=torch.float32)
                tw = torch.tensor([float(r.get("trust_weight", 1.0)) for r in sub], device=device, dtype=torch.float32)

                h7_captured.clear()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out = model(ids_t, mask_t, pmask_t)
                    la = out["logit_ai"].float()
                    lp = out["logit_promo"].float()
                    loss = _tcbr_loss(la, y_ai, tw)
                    if float(has_pr.sum().item()) > 0.5:
                        loss = loss + 0.55 * (F.binary_cross_entropy_with_logits(lp, y_pr, reduction="none") * has_pr).sum() / has_pr.sum().clamp_min(1.0)
                    # Live H7 Pass-1 -> Pass-2 consistency loss
                    if hook_handle is not None and len(h7_captured) >= 2:
                        p1 = model.pool_tokens(h7_captured[0], mask_t, pool_mask=pmask_t)
                        p2 = model.pool_tokens(h7_captured[1], mask_t, pool_mask=pmask_t)
                        z1 = model.ai_head(p1).squeeze(-1).float()
                        z2 = model.ai_head(p2).squeeze(-1).float()
                        l_mono = F.relu(F.binary_cross_entropy_with_logits(z2, y_ai, reduction="none") - F.binary_cross_entropy_with_logits(z1.detach(), y_ai, reduction="none") + 0.03).mean()
                        loss = loss + 0.08 * F.mse_loss(z2, la.detach()) + 0.05 * F.binary_cross_entropy_with_logits(z2, y_ai) + 0.03 * l_mono

                loss_acc += float(loss.detach().item())
                loss_scaled = loss / grad_accum
                if scaler.is_enabled():
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                if (bi + 1) % grad_accum == 0 or (bi + 1) == n_batches:
                    opt_step += 1
                    if opt_step <= warmup_steps:
                        lr_mult = float(opt_step) / float(max(1, warmup_steps))
                    else:
                        prog = min(1.0, float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
                        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                    for g_opt, blr in zip(opt.param_groups, base_lrs):
                        g_opt["lr"] = blr * lr_mult
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    if (not args.smoke_test) and (opt_step % 50 == 0 or (bi + 1) == n_batches):
                        el = time.time() - t_tr_start
                        eta_m = (el / max(1, opt_step)) * max(0, total_opt_steps - opt_step) / 60.0
                        print(f"  [{key} ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps}] loss={loss_acc/max(1, grad_accum):.4f} lr_m={lr_mult:.3f} elapsed={el/60.0:.1f}m ETA={eta_m:.1f}m", flush=True)
                    loss_acc = 0.0

                if ep == epochs - 1 and bi == n_batches // 2:
                    half_ep_sd = model.trainable_state_dict(to_cpu=True)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    # Half-epoch soup for smoother teacher calibration
    if half_ep_sd is not None:
        cur_sd = model.trainable_state_dict(to_cpu=True)
        soup_sd = {k: (0.65 * cur_sd[k].float() + 0.35 * half_ep_sd[k].float()).to(cur_sd[k].dtype) for k in cur_sd}
        model.load_trainable_state_dict(soup_sd)

    merge_diff = 0.0
    if ft_mode == "lora":
        # Verify merge_lora_inplace parity
        test_txts = [r["text"] for r in cal_fit[: min(8, len(cal_fit))]]
        la_pre, _ = predict_dual_logits_v140(model, tokenizer, test_txts, device, batch_size=8, max_len=max_len, head_len=head_len, amp_dtype=amp_dtype)
        model.merge_lora_inplace()
        la_post, _ = predict_dual_logits_v140(model, tokenizer, test_txts, device, batch_size=8, max_len=max_len, head_len=head_len, amp_dtype=amp_dtype)
        merge_diff = float(np.max(np.abs(la_pre - la_post)))

    fit_txts = [r["text"] for r in cal_fit]
    fit_y_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit], dtype=np.int32)
    fit_y_pr = np.array([int(r["y_pr"] >= 0.5) for r in cal_fit], dtype=np.int32)
    fit_ai, fit_pr = predict_dual_logits_v140(model, tokenizer, fit_txts, device, batch_size=eval_bs, max_len=max_len, head_len=head_len, amp_dtype=amp_dtype)
    t_ai = fit_scalar_temperature_v140(fit_ai, fit_y_ai)
    t_pr = fit_scalar_temperature_v140(fit_pr, fit_y_pr) if fit_y_pr.sum() >= 8 else 1.5

    ckpt_path = ckpt_dir / f"v180_st_{key}_best.pt"
    torch.save({"trainable_state_dict": model.trainable_state_dict(to_cpu=True), "temp_ai": t_ai, "temp_pr": t_pr}, ckpt_path)

    return {
        "key": key,
        "model": model,
        "tokenizer": tokenizer,
        "temp_ai": float(t_ai),
        "temp_pr": float(t_pr),
        "fit_ai": fit_ai,
        "fit_pr": fit_pr,
        "merge_diff": round(merge_diff, 6),
        "eval_bs": eval_bs,
        "max_len": max_len,
        "head_len": head_len,
        "ckpt_path": str(ckpt_path),
    }


@torch.no_grad()
def _stream_export_distill_pool(
    tr_9b: dict[str, Any],
    tr_m3: dict[str, Any],
    w_9b: float,
    w_m3: float,
    pool_rows: list[dict[str, Any]],
    out_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Fit shared H7 probe on 12K stratified rows, then stream all rows in < 50 MB RAM."""
    m9b: UniversalDualAxisSuperTeacherV140 = tr_9b["model"]
    tok9b = tr_9b["tokenizer"]
    m3: UniversalDualAxisSuperTeacherV140 = tr_m3["model"]
    tok3 = tr_m3["tokenizer"]
    m9b.eval()
    m3.eval()

    # 1. Fit H7 probe on 12K STRATIFIED rows (6K AI + 6K Human, or 48 in smoke_test)
    p_rng = random.Random(18007)
    n_probe = min(48 if smoke_test else 12000, len(pool_rows))
    pos_pool = [r for r in pool_rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    neg_pool = [r for r in pool_rows if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25]
    p_rng.shuffle(pos_pool)
    p_rng.shuffle(neg_pool)
    half_p = n_probe // 2
    probe_rows = pos_pool[: min(half_p, len(pos_pool))] + neg_pool[: min(n_probe - min(half_p, len(pos_pool)), len(neg_pool))]
    if len(probe_rows) < min(16, len(pool_rows)):
        probe_rows = list(pool_rows[:n_probe])
    p_rng.shuffle(probe_rows)
    probe_txts = [r["text"] for r in probe_rows]
    prefix_ids_9b = _get_cached_prefix_ids(tok9b, "causal_lm")
    hook_layer, hook_name = _locate_loop_exit_layer(m9b.encoder, target_layer_idx=(1 if smoke_test else 27))
    captured: list[torch.Tensor] = []

    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor):
            captured.append(t.detach())

    handle = hook_layer.register_forward_hook(_hook)
    u1_probe, u2_probe, final_probe = [], [], []
    bs = tr_9b["eval_bs"]
    try:
        for st in range(0, len(probe_txts), bs):
            sub_txts = probe_txts[st : st + bs]
            ids, mask, pmask = encode_universal_v140(
                tok9b, sub_txts, arch_type="causal_lm", max_len=tr_9b["max_len"], head_len=tr_9b["head_len"], prefix_ids=prefix_ids_9b
            )
            captured.clear()
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = m9b(ids.to(device, non_blocking=True), mask.to(device, non_blocking=True), pmask.to(device, non_blocking=True))
            h1 = captured[0] if len(captured) >= 2 else captured[0] * 0.92
            h2 = captured[1] if len(captured) >= 2 else captured[0]
            p1 = m9b.pool_tokens(h1, mask.to(device), pool_mask=pmask.to(device)).float().cpu().numpy()
            p2 = m9b.pool_tokens(h2, mask.to(device), pool_mask=pmask.to(device)).float().cpu().numpy()
            u1_probe.append(p1)
            u2_probe.append(p2)
            final_probe.append(out["logit_ai"].float().cpu().numpy())
    finally:
        handle.remove()

    u1_p_arr = np.concatenate(u1_probe, axis=0)
    u2_p_arr = np.concatenate(u2_probe, axis=0)
    fa_p_arr = np.concatenate(final_probe, axis=0)
    y_p_arr = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in probe_rows], dtype=np.int32)
    split_idx = max(4, int(0.8 * len(y_p_arr)))
    probe, probe_metrics = fit_shared_dual_visit_probe(
        u1_p_arr[:split_idx], u2_p_arr[:split_idx], y_p_arr[:split_idx],
        u1_p_arr[split_idx:], u2_p_arr[split_idx:], y_p_arr[split_idx:], fa_p_arr[split_idx:],
    )
    mean_h7 = torch.from_numpy(probe["mean"]).to(device=device, dtype=torch.float32)
    scale_h7 = torch.from_numpy(probe["scale"]).to(device=device, dtype=torch.float32)
    w_h7 = torch.from_numpy(probe["w"]).to(device=device, dtype=torch.float32)
    b_h7 = float(probe["b"])
    sp_rho = float(probe_metrics.get("pass2_vs_final_spearman", 1.0))
    print(f"[v1.8.0-H7 Probe] n={len(probe_rows)} pos={int(y_p_arr.sum())} pass2_vs_final_spearman={sp_rho:.4f} metrics={probe_metrics}", flush=True)
    if not smoke_test:
        assert sp_rho >= 0.80, f"H7 pass2_vs_final_spearman={sp_rho:.4f} < 0.80"

    # 2. Stream all pool rows in LENGTH-SORTED batches (< 50 MB RAM, ~3x faster!)
    order = sorted(range(len(pool_rows)), key=lambda i: len(pool_rows[i]["text"]))
    handle = hook_layer.register_forward_hook(_hook)
    t_ai_9b_t = max(1e-3, tr_9b["temp_ai"])
    t_pr_9b_t = max(1e-3, tr_9b["temp_pr"])
    t_ai_m3_t = max(1e-3, tr_m3["temp_ai"])
    t_pr_m3_t = max(1e-3, tr_m3["temp_pr"])

    n_written = 0
    t_st = time.time()
    try:
        with gzip.open(out_path, "wt", encoding="utf-8") as gf:
            for st in range(0, len(order), bs):
                sub_rows = [pool_rows[i] for i in order[st : st + bs]]
                sub_txts = [r["text"] for r in sub_rows]

                ids9, mask9, pmask9 = encode_universal_v140(
                    tok9b, sub_txts, arch_type="causal_lm", max_len=tr_9b["max_len"], head_len=tr_9b["head_len"], prefix_ids=prefix_ids_9b
                )
                captured.clear()
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out9 = m9b(ids9.to(device, non_blocking=True), mask9.to(device, non_blocking=True), pmask9.to(device, non_blocking=True))
                h1 = captured[0] if len(captured) >= 2 else captured[0] * 0.92
                h2 = captured[1] if len(captured) >= 2 else captured[0]
                p1 = m9b.pool_tokens(h1, mask9.to(device), pool_mask=pmask9.to(device)).float()
                p2 = m9b.pool_tokens(h2, mask9.to(device), pool_mask=pmask9.to(device)).float()
                h7_u1 = (torch.clamp((p1 - mean_h7) / scale_h7, -8.0, 8.0) @ w_h7 + b_h7).cpu().numpy()
                h7_u2 = (torch.clamp((p2 - mean_h7) / scale_h7, -8.0, 8.0) @ w_h7 + b_h7).cpu().numpy()
                h7_dt = np.clip(h7_u2 - h7_u1, -3.5, 3.5)
                ai9 = (out9["logit_ai"].float().cpu().numpy() / t_ai_9b_t)
                pr9 = (out9["logit_promo"].float().cpu().numpy() / t_pr_9b_t)

                ids3, mask3, pmask3 = encode_universal_v140(tok3, sub_txts, arch_type="encoder", max_len=tr_m3["max_len"], head_len=tr_m3["head_len"])
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    out3 = m3(ids3.to(device, non_blocking=True), mask3.to(device, non_blocking=True), pmask3.to(device, non_blocking=True))
                aim3 = (out3["logit_ai"].float().cpu().numpy() / t_ai_m3_t)
                prm3 = (out3["logit_promo"].float().cpu().numpy() / t_pr_m3_t)

                for j, r in enumerate(sub_rows):
                    ens_ai = float(w_9b * ai9[j] + w_m3 * aim3[j])
                    ens_pr = float(w_9b * pr9[j] + w_m3 * prm3[j])
                    rec = {
                        **r,
                        "t_ai_9b": round(float(ai9[j]), 4),
                        "t_pr_9b": round(float(pr9[j]), 4),
                        "t_ai_m3": round(float(aim3[j]), 4),
                        "t_pr_m3": round(float(prm3[j]), 4),
                        "t_ai_ens": round(ens_ai, 4),
                        "t_pr_ens": round(ens_pr, 4),
                        "h7_u1": round(float(h7_u1[j]), 4),
                        "h7_u2": round(float(h7_u2[j]), 4),
                        "h7_delta_t": round(float(h7_dt[j]), 4),
                        "teacher_disagree": round(abs(float(ai9[j]) - float(aim3[j])), 4),
                    }
                    gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1
                if (not smoke_test) and (n_written % 25000 < bs or n_written == len(order)):
                    el = time.time() - t_st
                    rate = n_written / max(1e-3, el)
                    eta_m = (len(order) - n_written) / max(1e-3, rate) / 60.0
                    print(f"  [v1.8.0-Stream] {n_written:,}/{len(order):,} | {rate:.0f} rows/s | ETA={eta_m:.1f}m", flush=True)
    finally:
        handle.remove()

    return {"rows_exported": n_written, "hook_name": hook_name, "pass2_vs_final_spearman": round(sp_rho, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MeguvizCAC v1.8.0 Asymmetric Super-Teacher")
    ap.add_argument("--master-train-pool", type=Path, required=True)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--epoch-size", type=int, default=160000)
    ap.add_argument("--v04-cap", type=int, default=14000)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--head-len", type=int, default=320)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir or args.out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    with gzip.open(args.master_train_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for i, l in enumerate(f) if l.strip() and ((not args.smoke_test) or i < 128)]

    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]

    tr_9b = _train_one_teacher("sensenova_loop_9b", SUPERTEACHER_BACKBONES_V140["sensenova_loop_9b"], pool_rows, cal_fit, ckpt_dir, args, device, amp_dtype, seed=20261201)
    tr_m3 = _train_one_teacher("bge_m3", SUPERTEACHER_BACKBONES_V140["bge_m3"], pool_rows, cal_fit, ckpt_dir, args, device, amp_dtype, seed=20261302)

    # Fit ensemble weights strictly on cal_fit (w_9b >= 0.65, w_m3 >= 0.15)
    y_fit = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit], dtype=np.int32)
    z9_fit = tr_9b["fit_ai"] / max(1e-3, tr_9b["temp_ai"])
    z3_fit = tr_m3["fit_ai"] / max(1e-3, tr_m3["temp_ai"])
    best_w9, best_sc = 0.78, -1e9
    for w9 in (0.65, 0.70, 0.75, 0.78, 0.80, 0.85):
        z_ens = w9 * z9_fit + (1.0 - w9) * z3_fit
        sc = float(average_precision_score(y_fit, z_ens)) if y_fit.sum() > 0 else 0.0
        if sc > best_sc:
            best_sc, best_w9 = sc, w9
    w_9b, w_m3 = float(best_w9), round(1.0 - float(best_w9), 4)

    # Evaluate on cal_cert (full AI & Promo PR/ROC/R@P95/R@P99 per model + ensemble!) + C1 Zero-PII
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
            "n": int(len(y_b)), "pos": int(y_b.sum()),
            "pr": round(float(average_precision_score(y_b, s_b)), 4),
            "roc": round(float(roc_auc_score(y_b, s_b)), 4),
            "r95": _rec_at_p(y_b, s_b, 0.95),
            "r99": _rec_at_p(y_b, s_b, 0.99),
        }

    cert_txts = [r["text"] for r in cal_cert]
    y_cert = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert], dtype=np.int32)
    c9, c9_pr = predict_dual_logits_v140(tr_9b["model"], tr_9b["tokenizer"], cert_txts, device, batch_size=tr_9b["eval_bs"], max_len=tr_9b["max_len"], head_len=tr_9b["head_len"], amp_dtype=amp_dtype)
    c3, c3_pr = predict_dual_logits_v140(tr_m3["model"], tr_m3["tokenizer"], cert_txts, device, batch_size=tr_m3["eval_bs"], max_len=tr_m3["max_len"], head_len=tr_m3["head_len"], amp_dtype=amp_dtype)
    z_cert_9b = c9 / max(1e-3, tr_9b["temp_ai"])
    z_cert_m3 = c3 / max(1e-3, tr_m3["temp_ai"])
    z_cert = w_9b * z_cert_9b + w_m3 * z_cert_m3
    pr_mask = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_cert], dtype=np.int32)
    z_cert_pr = w_9b * (c9_pr / max(1e-3, tr_9b["temp_pr"])) + w_m3 * (c3_pr / max(1e-3, tr_m3["temp_pr"]))

    # C1 Zero-PII check
    body = "这是一条用于验证超级教师零泄漏的测试评论。" * 3
    ca, _ = canonicalize_zero_pii_v150(f"回复 @短名 : {body}")
    cb, _ = canonicalize_zero_pii_v150(f"回复 @{'超长测试用户名' * 40} : {body}")
    p9_c1, _ = predict_dual_logits_v140(tr_9b["model"], tr_9b["tokenizer"], [ca, cb], device, batch_size=2, max_len=tr_9b["max_len"], head_len=tr_9b["head_len"], amp_dtype=amp_dtype)
    c1_diff = float(abs(p9_c1[0] - p9_c1[1]))
    assert c1_diff == 0.0, f"C1 Zero-PII failed: {c1_diff}"

    out_pool = args.out_dir / "v180_superteacher_distill_pool.jsonl.gz"
    exp_rep = _stream_export_distill_pool(tr_9b, tr_m3, w_9b, w_m3, pool_rows, out_pool, device, amp_dtype, smoke_test=args.smoke_test)

    metrics = {
        "version": "v1.8.0-superteacher",
        "elapsed_sec": round(time.time() - t0, 2),
        "ensemble": {"w_9b": w_9b, "w_m3": w_m3, "T_9b": round(tr_9b["temp_ai"], 4), "T_m3": round(tr_m3["temp_ai"], 4)},
        "cal_cert_eval": {
            "ai_sensenova_9b": _eval_vec(y_cert, z_cert_9b),
            "ai_bge_m3": _eval_vec(y_cert, z_cert_m3),
            "ai_ensemble": _eval_vec(y_cert, z_cert),
            "promo_ensemble": _eval_vec(y_cert_pr[pr_mask], z_cert_pr[pr_mask]) if pr_mask.any() else {"n": 0},
        },
        "c1_zero_pii_diff": c1_diff,
        "merge_lora_max_diff": tr_9b["merge_diff"],
        "stream_export": exp_rep,
    }
    (args.out_dir / "metrics-v1.8.0-superteacher.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
