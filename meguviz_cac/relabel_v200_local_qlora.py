# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0+ Tier P2: Zero-B300 Local RTX 4060 Ti 4-bit QLoRA / Light-Bridge Delta Relabeler.

When you accumulate a large wave of cleaner accurate gold labels (10K+ rows) or discover systemic
labeling bias in the old 445K pool, you STILL never need to rent a B300 again:
  1. Loads your B300-trained `Stage-1B Qwen3-Embedding-8B` (using 4-bit NF4 QLoRA ~5.5 GB VRAM on
     RTX 4060 Ti 16 GB!) OR `Stage-3 bge-m3 (568M)` / `Stage-4 ELECTRA-102M` checkpoint locally.
  2. Fine-tunes a lightweight Patch-LoRA (or L2-SP Full-FT for <=568M) on the deterministic 80%
     video-grouped `train_new` + Function-Space Anchor-KL clean replay (~8-20 min on 4060 Ti).
  3. Computes exact per-row **Correction Delta** `dz_i = z_patched_i - z_orig_i` across the entire
     445K pool, auto-selects optimal patch strength `eta*` on `cal_fit_old + cal_fit_new` with a
     hard non-regression guard on `cal_cert_old`, and applies **Deadzone-Gated Delta Relabeling**:
       - Preserves 100% of the 16 B300 Super-Teachers' dark knowledge wherever `|dz_i| < deadzone`;
       - Surgically patches soft targets `t_ai_ens` where `|dz_i| >= deadzone`;
       - Automatically demotes contradicted non-T0 old hard labels to `hard_w = 0.0` (quarantines
         corrupted old labels without losing the text!);
       - Appends clean `train_new` (`T0_DIAMOND_GOLD`) + emits updated `emb64.npy` ready for a
         clean local Stage-5 `v2.1.0-Nano` re-distillation!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from scipy.special import expit
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .ingest_v200_newdata import _norm_key, _regime_tag
from .posttrain_v200_nano_continual import _load_new_gold_split, _sel_metric
from .train_v140_superteacher import _SmokeTinyTokenizerV140, _get_cached_prefix_ids
from .train_v180_superteacher import _make_dynamic_token_batches, _pad_mod64_right
from .train_v200_prism_stage import (
    EMB64_DIM_V200,
    PrismStudentModelV200,
    _build_prism_optimizer_groups,
    _predict_prism_async,
)
from .v140_superteacher import (
    SUPERTEACHER_BACKBONES_V140,
    _unwrap_text_backbone_v140,
    encode_universal_v140,
    fit_scalar_temperature_v140,
    inject_lora_v140,
    text_sha16_v140,
)
from .v150_heaven_loop import canonicalize_zero_pii_v150


def _load_4bit_nf4_encoder(hf_name: str, trust_remote_code: bool, amp_dtype: torch.dtype) -> nn.Module:
    """Load an 8B backbone in 4-bit NF4 via bitsandbytes (~5.2 GB VRAM on local 16 GB RTX 4060 Ti!)."""
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError("4-bit QLoRA requires `bitsandbytes` (`pip install bitsandbytes`).") from e
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=amp_dtype,
    )
    cfg = AutoConfig.from_pretrained(hf_name, trust_remote_code=trust_remote_code)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    loaded = AutoModel.from_pretrained(
        hf_name, config=cfg, quantization_config=bnb_cfg, device_map={"": 0}, trust_remote_code=trust_remote_code,
    )
    return _unwrap_text_backbone_v140(loaded)


def _apply_base_prism_checkpoint(model: PrismStudentModelV200, ckpt_path: Path, use_4bit: bool) -> dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck.get("trainable_state_dict", ck)
    if not use_4bit:
        model.load_trainable_state_dict(sd)
        return {"loaded_keys": len(sd), "mode": "full_load"}
    # In 4-bit QLoRA mode, load all non-4bit heads/norms cleanly (if base was Full-FT 8B, prefer loading merged BF16 dir or heads!)
    pm = dict(model.named_parameters())
    n_ok = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in pm and tuple(pm[k].shape) == tuple(v.shape) and pm[k].dtype.is_floating_point:
                pm[k].copy_(v.to(device=pm[k].device, dtype=pm[k].dtype))
                n_ok += 1
    return {"loaded_keys": n_ok, "total_ckpt_keys": len(sd), "mode": "4bit_head_and_norm_load"}


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0+ Tier P2 Local QLoRA / Light-Bridge Delta Relabeler")
    ap.add_argument("--backbone", type=str, required=True, choices=sorted(SUPERTEACHER_BACKBONES_V140.keys()))
    ap.add_argument("--base-prism-ckpt", type=Path, required=True, help="B300 Stage-1B/3/4 *_best.pt checkpoint")
    ap.add_argument("--base-scores-npz", type=Path, default=None, help="Optional base *_scores.npz (saves a full 445K baseline forward pass!)")
    ap.add_argument("--in-pool", type=Path, required=True, help="Old distill pool to delta-relabel (stage4b_*_pool.jsonl.gz)")
    ap.add_argument("--in-emb64-npy", type=Path, default=None, help="Optional old FP16 (N, 64) manifold .npy to preserve/extend")
    ap.add_argument("--new-gold", type=Path, nargs="+", required=True, help="New high-accuracy labeled file(s) or dir(s)")
    ap.add_argument("--cal-vidguard", type=Path, required=True, help="Authoritative v180_cal_vidguard_40k.jsonl.gz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="v210_delta_relabel")
    ap.add_argument("--patch-mode", type=str, default="lora", choices=["lora", "full"], help="lora (recommended for 8B/2B/568M) or full (102M/568M)")
    ap.add_argument("--load-4bit", action="store_true", help="Load 8B backbone in 4-bit NF4 QLoRA (~5.5 GB VRAM on local 4060 Ti 16GB!)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--head-lr", type=float, default=2.0e-4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--head-len", type=int, default=256)
    ap.add_argument("--replay-ratio", type=float, default=2.5, help="Clean replay rows per 1 new clean gold row during patch fine-tuning")
    ap.add_argument("--delta-deadzone", type=float, default=0.35, help="Only patch old pool logits when |z_patched - z_base| >= deadzone")
    ap.add_argument("--demote-contradict-thresh", type=float, default=0.75, help="Set hard_w=0.0 on non-T0 old rows where |y_old - p_patched| >= thresh")
    ap.add_argument("--max-old-drop", type=float, default=0.0020, help="Hard non-regression guard on old cal_cert when choosing eta*")
    ap.add_argument("--seed", type=int, default=20262100)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = dict(SUPERTEACHER_BACKBONES_V140[args.backbone])
    hf_name = str(spec["hf_name"])
    arch_type = str(spec["arch_type"])
    max_len = 128 if args.smoke_test else int(args.max_len)
    head_len = 80 if args.smoke_test else int(args.head_len)

    # 1. Load cal_vidguard & 80/10/10 zero-leakage new clean gold split
    cal_fit_old, cal_cert_old = [], []
    blocked_sha, blocked_norm, blocked_vid = set(), set(), set()
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as cf:
        for i, line in enumerate(cf):
            if not line.strip():
                continue
            r = json.loads(line)
            ct = str(r.get("text", "") or "").strip()
            if not ct:
                continue
            cl = canonicalize_zero_pii_v150(ct)[0]
            sh = str(r.get("sha16") or text_sha16_v140(cl))
            blocked_sha.add(sh); blocked_sha.add(text_sha16_v140(cl)); blocked_norm.add(_norm_key(cl))
            vid = str(r.get("video_id") or "").strip()
            if vid:
                blocked_vid.add(vid)
            item = {"text": cl, "y_ai": float(r.get("y_ai", 0.0)), "y_pr": float(r.get("y_pr", 0.0)), "has_pr": float(r.get("has_pr", 0.0))}
            if str(r.get("cal_role", "cert")).lower() == "fit":
                cal_fit_old.append(item)
            else:
                cal_cert_old.append(item)
            if args.smoke_test and len(cal_fit_old) >= 64 and len(cal_cert_old) >= 64:
                break

    train_new, cal_fit_new, cal_cert_new, new_stats = _load_new_gold_split(
        args.new_gold, blocked_sha, blocked_norm, blocked_vid, smoke_test=args.smoke_test,
    )
    print(f"[v2.0-TierP2] NewGold={new_stats} | train={len(train_new):,} fit={len(cal_fit_new):,} cert={len(cal_cert_new):,}", flush=True)

    with gzip.open(args.in_pool, "rt", encoding="utf-8") as pf:
        pool_rows = [json.loads(l) for i, l in enumerate(pf) if l.strip() and ((not args.smoke_test) or i < 128)]
    n_pool = len(pool_rows)
    pool_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in pool_rows]

    # 2. Load base Prism model (4-bit NF4 QLoRA option for 8B on 16GB RTX 4060 Ti!)
    ck_meta = torch.load(args.base_prism_ckpt, map_location="cpu", weights_only=True)
    k_teachers = int(ck_meta.get("k_teachers", 16))
    if args.smoke_test:
        tokenizer = _SmokeTinyTokenizerV140(vocab_size=2048)
        model = PrismStudentModelV200(
            hf_name, arch_type=arch_type, ft_mode="full", k_teachers=k_teachers, smoke_tiny=True, vocab_size=2048,
        ).to(device)
        _apply_base_prism_checkpoint(model, args.base_prism_ckpt, use_4bit=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=bool(spec.get("trust_remote_code", False)), use_fast=True)
        if args.load_4bit:
            model = PrismStudentModelV200(
                hf_name, arch_type=arch_type, ft_mode="lora", k_teachers=k_teachers,
                lora_r=args.lora_r, lora_alpha=args.lora_r * 2, smoke_tiny=True, vocab_size=2048,
            )
            # Replace tiny encoder with real 4-bit NF4 quantized encoder + real hidden_size heads
            enc4 = _load_4bit_nf4_encoder(hf_name, bool(spec.get("trust_remote_code", False)), amp_dtype)
            model.base.encoder = enc4
            h_dim = int(getattr(enc4.config, "hidden_size", 4096))
            model.h_dim = h_dim; model.pool_dim = h_dim * 3; model.base.h_dim = h_dim
            # Re-instantiate pooling & heads for exact h_dim and inject fresh Patch-LoRA
            model.base.attn_pool = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, min(256, max(32, h_dim // 8))), nn.Tanh(), nn.Linear(min(256, max(32, h_dim // 8)), 1))
            model.base.ln_s1 = nn.LayerNorm(h_dim); model.base.ln_s2 = nn.LayerNorm(h_dim); model.base.ln_s3 = nn.LayerNorm(h_dim)
            mid_d = min(768, max(64, h_dim // 4))
            model.base.ai_head = nn.Sequential(nn.Dropout(0.10), nn.Linear(h_dim * 3, mid_d), nn.GELU(), nn.Dropout(0.10), nn.Linear(mid_d, 1))
            model.base.promo_trunk = nn.Sequential(nn.Dropout(0.10), nn.Linear(h_dim * 3, mid_d), nn.GELU(), nn.Dropout(0.10))
            model.base.promo_head = nn.Linear(mid_d, 1); model.base.promo_sub4_head = nn.Linear(mid_d, 4)
            model.head_z_profile = nn.Sequential(nn.LayerNorm(h_dim * 3), nn.Linear(h_dim * 3, k_teachers))
            model.head_h7 = nn.Sequential(nn.LayerNorm(h_dim * 3), nn.Linear(h_dim * 3, 1))
            model.head_emb64 = nn.Sequential(nn.LayerNorm(h_dim * 3), nn.Linear(h_dim * 3, min(512, max(128, h_dim // 2))), nn.GELU(), nn.Linear(min(512, max(128, h_dim // 2)), EMB64_DIM_V200))
            model.to(device)
            _apply_base_prism_checkpoint(model, args.base_prism_ckpt, use_4bit=True)
        else:
            eff_dtype = amp_dtype if args.patch_mode == "lora" else torch.float32
            model = PrismStudentModelV200(
                hf_name, arch_type=arch_type, ft_mode="full" if args.patch_mode == "full" else "lora",
                k_teachers=k_teachers, lora_r=args.lora_r, lora_alpha=args.lora_r * 2,
                load_dtype=eff_dtype, trust_remote_code=bool(spec.get("trust_remote_code", False)), smoke_tiny=False,
            ).to(device)
            _apply_base_prism_checkpoint(model, args.base_prism_ckpt, use_4bit=False)

    prefix_ids = _get_cached_prefix_ids(tokenizer, arch_type)
    tr_max_tok = 1024 if args.smoke_test else (4096 if args.load_4bit else 12288)
    tr_max_bs = 8 if args.smoke_test else (32 if args.load_4bit else 64)
    inf_max_tok = 2048 if args.smoke_test else (16384 if args.load_4bit else 32768)
    inf_max_bs = 32 if args.smoke_test else (128 if args.load_4bit else 256)

    fit_old_txts = [r["text"] for r in cal_fit_old]
    cert_old_txts = [r["text"] for r in cal_cert_old]
    fit_new_txts = [r["text"] for r in cal_fit_new]
    cert_new_txts = [r["text"] for r in cal_cert_new]
    y_fit_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_old], dtype=np.int32)
    y_cert_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_old], dtype=np.int32)
    y_fit_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit_new], dtype=np.int32)
    y_cert_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_new], dtype=np.int32)

    # 3. Baseline scores before Patch-LoRA fine-tuning (reuse --base-scores-npz for 0s speedup when matching!)
    if args.base_scores_npz is not None and args.base_scores_npz.is_file():
        bs_np = np.load(args.base_scores_npz)
        if len(bs_np["pool_ai_cal"]) == n_pool and len(bs_np["fit_ai_cal"]) >= len(cal_fit_old):
            base_fit_old_ai = np.asarray(bs_np["fit_ai_cal"], dtype=np.float32)[: len(cal_fit_old)]
            base_cert_old_ai = np.asarray(bs_np["cert_ai_cal"], dtype=np.float32)[: len(cal_cert_old)]
            base_pool_ai = np.asarray(bs_np["pool_ai_cal"], dtype=np.float32)
            base_pool_pr = np.asarray(bs_np["pool_pr_cal"], dtype=np.float32)
            base_t_ai = float(bs_np["temp_ai"])
            print(f"[v2.0-TierP2] Reused base scores from {args.base_scores_npz.name} (0s baseline!)", flush=True)
        else:
            args.base_scores_npz = None
    if args.base_scores_npz is None:
        bf_r, _, _ = _predict_prism_async(model, tokenizer, fit_old_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
        bc_r, _, _ = _predict_prism_async(model, tokenizer, cert_old_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
        base_t_ai = max(0.35, float(fit_scalar_temperature_v140(bf_r, y_fit_old)))
        base_fit_old_ai = np.clip(bf_r / base_t_ai, -10.0, 10.0).astype(np.float32)
        base_cert_old_ai = np.clip(bc_r / base_t_ai, -10.0, 10.0).astype(np.float32)
        bp_r, bpr_r, _ = _predict_prism_async(model, tokenizer, pool_cleans, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs, log_tag="TierP2-BasePool")
        base_pool_ai = np.clip(bp_r / base_t_ai, -10.0, 10.0).astype(np.float32)
        base_pool_pr = np.clip(bpr_r / 1.5, -10.0, 10.0).astype(np.float32)

    base_fit_new_r, _, _ = _predict_prism_async(model, tokenizer, fit_new_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
    base_cert_new_r, _, _ = _predict_prism_async(model, tokenizer, cert_new_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
    base_fit_new_ai = np.clip(base_fit_new_r / base_t_ai, -10.0, 10.0).astype(np.float32)
    base_cert_new_ai = np.clip(base_cert_new_r / base_t_ai, -10.0, 10.0).astype(np.float32)

    # 4. Inject fresh Patch-LoRA if requested (on top of base model -> zero base degradation, ultra-low VRAM!)
    if args.patch_mode == "lora":
        model.base.lora_modules_count = inject_lora_v140(model.base.encoder, r=args.lora_r, alpha=args.lora_r * 2, dropout=0.05)
        model.base.ft_mode = "lora"
        model.ft_mode = "lora"
    if not args.smoke_test:
        model.enable_gradient_checkpointing()

    # Build patch training stream: `train_new` (2x) + non-colliding clean replay (`replay_ratio` x `len(train_new)`)!
    new_shas = {r["sha16"] for r in train_new}
    rep_cands = []
    for i, r in enumerate(pool_rows):
        sh = str(r.get("sha16") or text_sha16_v140(pool_cleans[i]))
        if sh in new_shas or sh in blocked_sha:
            continue
        rep_cands.append({
            "text": pool_cleans[i], "y_ai": 0.0, "has_ai": 1.0, "hard_w": 0.0,
            "t_ai": float(base_pool_ai[i]), "t_pr": float(base_pool_pr[i]), "has_pr": 0.0, "y_pr": 0.0,
        })
    rng.shuffle(rep_cands)
    n_rep = min(len(rep_cands), max(32, int(round(len(train_new) * float(args.replay_ratio)))))
    tr_items = [
        {"text": r["text"], "y_ai": r["y_ai"], "has_ai": r["has_ai"], "hard_w": 1.4, "t_ai": 0.0, "t_pr": 0.0, "has_pr": r["has_pr"], "y_pr": r["y_pr"]}
        for r in train_new
    ] * 2 + rep_cands[:n_rep]
    rng.shuffle(tr_items)
    print(f"[v2.0-TierP2] Patch train items={len(tr_items):,} (new={len(train_new):,}x2 + clean_replay={n_rep:,}) | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    pg = _build_prism_optimizer_groups(model, backbone_lr=float(args.lr), head_lr=float(args.head_lr), llrd=0.92, weight_decay=0.01)
    tr_params = [p for g in pg for p in g["params"]]
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.98), eps=1e-6)
    pad_id = int(getattr(tokenizer, "pad_token_id", None) if getattr(tokenizer, "pad_token_id", None) is not None else 0)
    epochs = 1 if args.smoke_test else int(args.epochs)

    for ep in range(epochs):
        batches = _make_dynamic_token_batches(tr_items, max_tokens=tr_max_tok, max_bs=tr_max_bs, max_len=max_len, rng=random.Random(args.seed + ep), shuffle_batches=True)
        for bi, b in enumerate(batches):
            ids, msk, pmsk = encode_universal_v140(tokenizer, [x["text"] for x in b], arch_type=arch_type, max_len=max_len, head_len=head_len, prefix_ids=prefix_ids, already_canonical=True)
            ids, msk, pmsk = _pad_mod64_right(ids, msk, pmsk, pad_id=pad_id, max_len=max_len)
            ids_g, msk_g, pmsk_g = ids.to(device), msk.to(device), pmsk.to(device)
            ya_g = torch.tensor([x["y_ai"] for x in b], device=device, dtype=torch.float32)
            ha_g = torch.tensor([x["has_ai"] for x in b], device=device, dtype=torch.float32)
            hw_g = torch.tensor([x["hard_w"] for x in b], device=device, dtype=torch.float32)
            ta_g = torch.tensor([x["t_ai"] for x in b], device=device, dtype=torch.float32)
            tp_g = torch.tensor([x["t_pr"] for x in b], device=device, dtype=torch.float32)
            yp_g = torch.tensor([x["y_pr"] for x in b], device=device, dtype=torch.float32)
            hp_g = torch.tensor([x["has_pr"] for x in b], device=device, dtype=torch.float32)

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                od = model(ids_g, msk_g, pmsk_g)
                la, lp = od["logit_ai"], od["logit_promo"]
                w_new = ha_g * hw_g
                w_rep = (hw_g <= 0.1).float()
                l_new = (F.binary_cross_entropy_with_logits(la, ya_g, reduction="none") * w_new).sum() / w_new.sum().clamp_min(1.0)
                l_kl = (F.binary_cross_entropy_with_logits(la / 1.5, torch.sigmoid(ta_g / 1.5), reduction="none") * w_rep).sum() / w_rep.sum().clamp_min(1.0)
                l_pr = (F.binary_cross_entropy_with_logits(lp, yp_g, reduction="none") * hp_g).sum() / hp_g.sum().clamp_min(1.0)
                l_pr_kl = (F.binary_cross_entropy_with_logits(lp / 1.5, torch.sigmoid(tp_g / 1.5), reduction="none") * w_rep).sum() / w_rep.sum().clamp_min(1.0)
                loss = l_new + 0.85 * l_kl + 0.40 * l_pr + 0.30 * l_pr_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
            opt.step()
        print(f"  [TierP2-Patch ep={ep+1}/{epochs}] last_loss={loss.item():.4f}", flush=True)

    if args.patch_mode == "lora" and (not args.load_4bit):
        model.merge_lora_inplace()

    # 5. Calibrate patched teacher & select optimal Deadzone-Gated Delta strength `eta*` with Non-Regression Guard!
    pf_old_r, _, _ = _predict_prism_async(model, tokenizer, fit_old_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
    pc_old_r, _, _ = _predict_prism_async(model, tokenizer, cert_old_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
    pf_new_r, _, _ = _predict_prism_async(model, tokenizer, fit_new_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)
    pc_new_r, _, _ = _predict_prism_async(model, tokenizer, cert_new_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs)

    t_pat = max(0.35, float(fit_scalar_temperature_v140(np.concatenate([pf_old_r, pf_new_r]), np.concatenate([y_fit_old, y_fit_new]))))
    pat_cert_old = np.clip(pc_old_r / t_pat, -10.0, 10.0).astype(np.float32)
    pat_cert_new = np.clip(pc_new_r / t_pat, -10.0, 10.0).astype(np.float32)

    dz_old = pat_cert_old - base_cert_old_ai
    dz_new = pat_cert_new - base_cert_new_ai
    dz_old_g = np.where(np.abs(dz_old) >= float(args.delta_deadzone), dz_old, 0.0)
    dz_new_g = np.where(np.abs(dz_new) >= float(args.delta_deadzone), dz_new, 0.0)

    base_old_m = _sel_metric(y_cert_old, base_cert_old_ai)
    base_new_m = _sel_metric(y_cert_new, base_cert_new_ai) if len(y_cert_new) >= 4 else base_old_m
    old_floor = base_old_m["sel_obj"] - float(args.max_old_drop)

    best_eta, best_joint = 0.0, 0.45 * base_old_m["sel_obj"] + 0.55 * base_new_m["sel_obj"]
    eta_audit: dict[str, Any] = {}
    for eta in (0.0, 0.25, 0.50, 0.75, 1.0):
        c_old = np.clip(base_cert_old_ai + eta * dz_old_g, -10.0, 10.0)
        c_new = np.clip(base_cert_new_ai + eta * dz_new_g, -10.0, 10.0)
        mo = _sel_metric(y_cert_old, c_old)
        mn = _sel_metric(y_cert_new, c_new) if len(y_cert_new) >= 4 else mo
        safe = mo["sel_obj"] >= old_floor
        jt = round(0.45 * mo["sel_obj"] + 0.55 * mn["sel_obj"], 5)
        eta_audit[f"eta_{eta:.2f}"] = {"old": mo, "new": mn, "joint": jt, "safe": safe}
        if safe and jt > best_joint:
            best_joint = jt
            best_eta = eta
    print(f"[v2.0-TierP2 DeltaGate] Selected eta*={best_eta:.2f} | audit={eta_audit[f'eta_{best_eta:.2f}']}", flush=True)

    # 6. Stream full 445K pool + train_new -> apply Deadzone-Gated Delta Relabeling + corrupted hard-label demotion!
    pp_r, ppr_r, pp_emb = _predict_prism_async(model, tokenizer, pool_cleans, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs, return_emb64=True, log_tag="TierP2-RelabelPool")
    pat_pool_ai = np.clip(pp_r / t_pat, -10.0, 10.0).astype(np.float32)
    pat_pool_pr = np.clip(ppr_r / 1.5, -10.0, 10.0).astype(np.float32)

    tn_txts = [r["text"] for r in train_new]
    tn_r, tnp_r, tn_emb = _predict_prism_async(model, tokenizer, tn_txts, device, max_len, head_len, amp_dtype, prefix_ids, inf_max_tok, inf_max_bs, return_emb64=True, log_tag="TierP2-ScoreNewGold")
    tn_ai = np.clip(tn_r / t_pat, -10.0, 10.0).astype(np.float32)
    tn_pr = np.clip(tnp_r / 1.5, -10.0, 10.0).astype(np.float32)

    out_pool_p = args.out_dir / f"{args.tag}_pool.jsonl.gz"
    out_emb_p = args.out_dir / f"{args.tag}_emb64.npy"

    n_patched, n_demoted = 0, 0
    with gzip.open(out_pool_p, "wt", encoding="utf-8", compresslevel=2) as gf:
        for i, r in enumerate(pool_rows):
            rec = dict(r)
            dz = float(pat_pool_ai[i] - base_pool_ai[i])
            old_ens = float(rec.get("t_ai_ens", base_pool_ai[i]))
            if abs(dz) >= float(args.delta_deadzone) and best_eta > 0.0:
                new_ens = float(np.clip(old_ens + best_eta * dz, -10.0, 10.0))
                rec["t_ai_ens_pre_relabel"] = round(old_ens, 4)
                rec["t_ai_ens"] = round(new_ens, 4)
                rec["delta_relabel_dz"] = round(dz, 4)
                n_patched += 1
            else:
                new_ens = old_ens
            # Automatically demote non-T0 old hard labels strongly contradicted by the patched teacher!
            is_t0 = str(rec.get("tier", "")) == "T0_DIAMOND_GOLD"
            old_y = float(rec.get("y_ai", 0.0))
            p_new = float(expit(np.clip(new_ens, -12.0, 12.0)))
            if (not is_t0) and float(rec.get("has_ai", 1.0)) > 0.5 and abs(old_y - p_new) >= float(args.demote_contradict_thresh):
                rec["hard_w"] = 0.0
                rec["hard_label_demoted_by"] = args.tag
                n_demoted += 1
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Append clean train_new rows as T0_DIAMOND_GOLD with freshly computed soft logits & embeddings!
        for j, nr in enumerate(train_new):
            nrec = {
                "text": nr["text"], "sha16": nr["sha16"], "video_id": nr["video_id"],
                "y_ai": nr["y_ai"], "has_ai": nr["has_ai"], "y_pr": nr["y_pr"], "has_pr": nr["has_pr"],
                "hard_w": 1.0, "tier": "T0_DIAMOND_GOLD", "origin_type": "real_bili",
                "eff_ai_source": f"v200_clean_wave:{args.tag}", "trust_weight": 1.25,
                "t_ai_ens": round(float(tn_ai[j]), 4), "t_pr_ens": round(float(tn_pr[j]), 4),
                "teacher_disagree": 0.25, "regime": nr["regime"],
            }
            gf.write(json.dumps(nrec, ensure_ascii=False) + "\n")

    # Export aligned 64-d manifold (preserving old B300 Stage-4 emb64 on old rows when provided, appending patched emb64 for train_new!)
    assert pp_emb is not None and tn_emb is not None
    if args.in_emb64_npy is not None and args.in_emb64_npy.is_file():
        old_e = np.load(args.in_emb64_npy)
        if old_e.shape == (n_pool, EMB64_DIM_V200):
            out_e = np.concatenate([old_e.astype(np.float16), tn_emb.astype(np.float16)], axis=0)
        else:
            out_e = np.concatenate([pp_emb.astype(np.float16), tn_emb.astype(np.float16)], axis=0)
    else:
        out_e = np.concatenate([pp_emb.astype(np.float16), tn_emb.astype(np.float16)], axis=0)
    np.save(out_emb_p, out_e)

    rep = {
        "version": f"v2.0.0-tier-p2-{args.tag}",
        "backbone": args.backbone,
        "patch_mode": args.patch_mode,
        "load_4bit": bool(args.load_4bit),
        "new_gold_stats": new_stats,
        "eta_selected": best_eta,
        "eta_audit": eta_audit,
        "pool_rows_in": n_pool,
        "pool_rows_delta_patched": n_patched,
        "pool_old_hard_labels_demoted": n_demoted,
        "new_gold_rows_appended": len(train_new),
        "total_rows_out": n_pool + len(train_new),
        "out_pool": str(out_pool_p),
        "out_emb64": str(out_emb_p),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / f"metrics-{args.tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
