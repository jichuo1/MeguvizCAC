# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v0.9.0 End-to-End Trainer (`ChronoLoop-M3.5 × PSAC-v9` -> `<= 2.20 MB` Bundle v5 + Modular ONNX!).

Implements the complete hardware-verified v0.9.0 training, sub-2-bit compression, and cascade certification pipeline:
  Stage 0: Balanced 1.4M corpus + External Gemini Factory Gold/Pairs + Dual v0.6.0-R3 BF16 Teacher +
           Pillar-1 Cleanlab Denoising & CCR Era-IPW + Matryoshka-Ordered BGE -> BPE12k SVD Semantic Init
           (top-128 highest-energy semantic dimensions routed into `word_emb_P1` for Rung-1 prefix!).
  Stage 1: Progressive Depth Curriculum (`T_outer=1 -> 2..3`, `K_inner=2`) FP16 WSD + Joint Multi-Exit Supervision
           (`Rung-1 D_1=128` + `Exit-1 T=1` + `Full T=2/3`) + Joint Asymmetric Residual Deferral Router Training
           (`defer_head_r1`, `defer_head_r2`) + GateGuard/Gemini SimPO Pairs + Offline Era-GRL.
  Stage 1.5: Natural-Prior Gold-Guaranteed ASAM Refinement (`BEST_RESTORED` lock) -> saves FP16 Master.
  Stage 2: Progressive UPQ (`W4` Bridge -> 2-Branch Continuous Latent-Weight `5-Trit/2-Bit` QAT Soup) with
           **TRM 1-Step Inner Detach (`trm_detach_k0=True`)** curing ternary recursive collapse!
  Stage 3: Bit-Exact `MGVZ5` Pack/Unpack -> Guarded `~76 KB` Post-UPQ Shock-Absorber Refit (`Phase-LoRA/AdaLN/mHC/
           Active Re-Read/Deferral Routers/Coda`) -> `0 KB` Confounding Surgery -> 8-Byte Cross-Exit Affine Alignment
           (fit strictly on train slice -> baked into `exit_affine_a/b`) -> Per-Rung `Beta-Spline × Venn-ABERS` LUTs ->
           Selection-Safe 9-Cell Mondrian Conformal + LTT/CompCRC Finite-Sample Cascade Certification -> Frozen Critics!
  Stage 4: Export `bundle_v5_chronoloop.mgvz` (`<= 2.20 MB` ZIP) + Bit-Exact Modular ONNX (`rung1_prefix_int8` &
           `rung2_body_int8`) -> Real 1T-CPU Dynamic-Compaction Cascade Benchmark + Traps + `V9-L0..L2 & V9-C1..C4` CI!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .train_student import CODE_LIST, CODE_TO_IDX, PRAG_TAGS, compute_eval_metrics, find_val_thresholds
from .train_v04_dualloop import compute_high_precision_metrics
from .train_v05_apexloop import build_stratified_val_calibration_set
from .train_v06_hyperloop import (
    _load_v06_balanced_bundle,
    _modern_two_way_pauc_and_top_push,
    _subset_natural_prior_gold_guaranteed,
    _train_frozen_lb_dsm_critic,
)
from .train_v07_omniveritas import (
    _derive_attr5_label,
    _eval_traps_v07,
    _precompute_v06_bf16_teacher_targets,
    _train_frozen_ebt_critic,
    _wsd_lr_mult,
)
from .train_v08_zenith import _ingest_external_gemini_gold
from .v04_corpus_prep import GROUP_TO_IDX
from .v04_runtime import fit_split_conformal_3way
from .v05_runtime import fit_l2_prototype_bank
from .v06_hyperloop import apply_zero_cost_confounding_surgery
from .v07_features import (
    BPE_VOCAB_SIZE_V07,
    STYLE_FEAT_DIM_V07,
    BiliPickyBPETokenizer,
    apply_spline_temp_lut,
    canonicalize_zero_pii_v07,
    extract_style_features_40d,
    extract_style_features_40d_batch,
    make_engram_bigram_ids,
)
from .v07_omniveritas import MAX_LEN_V07
from .v08_zenith_ops import (
    ERA_TO_IDX,
    ASAMPerturber,
    OfflineEraGRLHead,
    compute_ccr_era_ipw,
    compute_zenith_calibration_and_lowfpr_metrics,
    eval_human_era_linear_probe_auroc,
    export_beta_spline_as_v07_lut,
    fit_venn_abers_and_beta_spline_lut,
    greedy_pauc_soup,
    identify_noisy_and_quarantine,
    listnet_tail_distill_loss,
    logit_standardized_dkd_loss,
    zenith_graded_anchor_loss,
)
from .v09_cascade_cert import (
    certify_ltt_compcrc_cascade_policy,
    fit_cross_exit_affine_alignment,
    fit_selection_safe_conformal_cascade,
)
from .v09_chronoloop import (
    D1_PREFIX_V09,
    D2_COMP_V09,
    HIDDEN_V09,
    MeguvizV09CascadeEngine,
    MeguvizV09ChronoLoopModel,
    export_v09_modular_onnx_and_bundle_v5,
    fold_zero_op_v09,
    load_bundle_v5_mgvz_into_model,
    pack_bundle_v5_mgvz,
    run_v09_ci_gates,
)


@torch.no_grad()
def _init_v09_bpe_from_bge_svd(
    mdl: MeguvizV09ChronoLoopModel,
    tokenizer: BiliPickyBPETokenizer,
    backbone: str = "BAAI/bge-small-zh-v1.5",
) -> dict[str, Any]:
    """Matryoshka-ordered BGE -> Picky-BPE12k SVD semantic init (top-128 energy axes -> `word_emb_P1`!)."""
    try:
        from transformers import AutoModel, AutoTokenizer

        t0 = time.monotonic()
        hf_tok = AutoTokenizer.from_pretrained(backbone)
        hf_mdl = AutoModel.from_pretrained(backbone)
        bge_w = hf_mdl.embeddings.word_embeddings.weight.detach().float().cpu().numpy()
        del hf_mdl
        bge_mean = bge_w.mean(axis=0)

        v_sz = int(mdl.vocab_size)
        d_bge = int(bge_w.shape[1])
        e_mat = np.zeros((v_sz, d_bge), dtype=np.float32)
        mapped = 0
        for tid in range(1, v_sz):
            s = tokenizer._tok.decode([tid], skip_special_tokens=True).strip()
            if s and "\ufffd" not in s:
                b_ids = hf_tok.encode(s, add_special_tokens=False)
                if b_ids:
                    e_mat[tid] = bge_w[b_ids].mean(axis=0)
                    mapped += 1
                    continue
            e_mat[tid] = bge_mean

        e_c = e_mat[1:] - e_mat[1:].mean(axis=0, keepdims=True)
        u, s_vals, vt = np.linalg.svd(e_c, full_matrices=False)
        k = int(mdl.embed_dim)
        d_h = int(mdl.hidden_size)
        a_init = u[:, :k] * np.sqrt(np.maximum(s_vals[:k], 1e-6))[None, :]
        a_init = a_init * (0.06 / max(1e-5, float(a_init.std())))

        # Sort BGE columns by descending energy under top-k singular spectrum -> top-128 into Rung-1 prefix!
        p_all = (vt[:k, :] * np.sqrt(np.maximum(s_vals[:k], 1e-6))[:, None]).T  # (d_bge, k)
        col_energy = np.sum(p_all ** 2, axis=1)
        top_cols = np.argsort(-col_energy)[:d_h]
        p_init = p_all[top_cols]  # (384, 48), first 128 rows = highest semantic energy!
        p_init = p_init * (0.06 / max(1e-5, float(p_init.std())))

        mdl.word_emb_A.weight.data[0].zero_()
        mdl.word_emb_A.weight.data[1:].copy_(torch.from_numpy(a_init).to(mdl.word_emb_A.weight.device, mdl.word_emb_A.weight.dtype))
        mdl.word_emb_P1.weight.data.copy_(torch.from_numpy(p_init[:D1_PREFIX_V09]).to(mdl.word_emb_P1.weight.device, mdl.word_emb_P1.weight.dtype))
        mdl.word_emb_P2.weight.data.copy_(torch.from_numpy(p_init[D1_PREFIX_V09 : D1_PREFIX_V09 + D2_COMP_V09]).to(mdl.word_emb_P2.weight.device, mdl.word_emb_P2.weight.dtype))
        rep = {"applied": True, "mapped_tokens": mapped, "vocab_size": v_sz, "matryoshka_top128_prefix": True, "elapsed_s": round(time.monotonic() - t0, 2)}
        print(f"[Stage0-v09-BGE-SVD-Init] {json.dumps(rep)}", flush=True)
        return rep
    except Exception as exc:
        print(f"[Stage0-v09-BGE-SVD-Init WARN] Skipped ({exc})", flush=True)
        return {"applied": False, "error": str(exc)}


def check_v09_release_gates(metrics: dict[str, Any]) -> dict[str, Any]:
    """Verify v0.9.0 (`ChronoLoop-M3.5 × PSAC-v9`) hardware, mathematical certification & quality gates."""
    tb = metrics.get("test_bili_gold") or {}
    dsh = metrics.get("test_dsh_gold") or {}
    sub2 = metrics.get("sub2bit_bundle_v5_eval") or {}
    ox = metrics.get("onnx_modular_int8") or {}
    ci = metrics.get("v09_ci_gates") or {}
    cal_m = metrics.get("test_bili_gold_cal_lowfpr") or {}
    m9 = (metrics.get("selection_safe_mondrian_9cell") or {}).get("alphas", {}).get("alpha_003") or {}
    traps = (metrics.get("traps") or {}).get("summary") or {}
    exp = metrics.get("export_info") or {}

    zip_mb = float(metrics.get("bundle_v5_total_mb") or 99.0)
    delta_auc = max(0.0, -float(sub2.get("auroc_delta_vs_fp16", -99.0)))
    era_auc = float(metrics.get("human_era_probe_auroc", 1.0))
    cells = (m9.get("cells") or {}).values()
    max_cell_fpr = max((float(c["pathwise_fpr"]) for c in cells if int(c.get("n_hu", 0)) >= 20), default=0.0)
    r1_diff = float(exp.get("r1_fp32_max_diff", 1.0))
    r2_diff = float(exp.get("r2_fp32_max_diff", 1.0))

    gates = {
        "bundle_v5_le_2p20_mb": {"value": round(zip_mb, 4), "target": "<= 2.20 MB", "pass": zip_mb <= 2.20},
        "modular_onnx_bit_exact": {"value": {"r1": r1_diff, "r2": r2_diff}, "target": "< 1e-4", "pass": (r1_diff < 1e-4 and r2_diff < 1e-4)},
        "sub2_auroc_drift_le_0025": {"value": round(delta_auc, 5), "target": "<= 0.0025", "pass": delta_auc <= 0.0025},
        "cascade_1t_cpu_ms_le_1p20": {"value": ox.get("compact_batch32_cascade_1thread_ms"), "target": "<= 1.20 ms", "pass": (ox.get("compact_batch32_cascade_1thread_ms") or 99.0) <= 1.20},
        "test_bili_gold_auroc_ge_0945": {"value": tb.get("auroc"), "target": ">= 0.945", "pass": (tb.get("auroc") or 0.0) >= 0.945},
        "test_bili_gold_prauc_ge_0915": {"value": tb.get("pr_auc"), "target": ">= 0.915", "pass": (tb.get("pr_auc") or 0.0) >= 0.915},
        "test_bili_gold_rp95_ge_070": {"value": tb.get("recall_at_p95"), "target": ">= 0.70", "pass": (tb.get("recall_at_p95") or 0.0) >= 0.70},
        "test_dsh_gold_auroc_ge_0925": {"value": dsh.get("auroc"), "target": ">= 0.925", "pass": (dsh.get("auroc") or 0.0) >= 0.925},
        "ece_le_0025": {"value": cal_m.get("ece_15bin"), "target": "<= 0.025", "pass": (cal_m.get("ece_15bin") or 1.0) <= 0.025},
        "human_era_probe_le_056": {"value": era_auc, "target": "<= 0.56", "pass": era_auc <= 0.56},
        "selection_safe_max_pathwise_fpr_le_0035": {"value": round(max_cell_fpr, 4), "target": "<= 0.035", "pass": max_cell_fpr <= 0.035},
        "struct_human_trap_le_045": {"value": traps.get("struct_human_max"), "target": "<= 0.45", "pass": (traps.get("struct_human_max") or 1.0) <= 0.45},
        "v09_ci_all_passed": {"value": bool(ci.get("all_ci_passed")), "target": "True", "pass": bool(ci.get("all_ci_passed"))},
    }
    return {
        "gates": gates,
        "passed_count": sum(1 for v in gates.values() if v["pass"]),
        "total_gates": len(gates),
        "all_passed": all(v["pass"] for v in gates.values()),
    }


def train_v09_chronoloop(args) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from scipy.special import expit
    from torch.utils.data import DataLoader, Dataset

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for MeguvizCAC v0.9.0-ChronoLoop training.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else (512 if vram_gb >= 35.0 else 192)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print(
        f"[v0.9.0-ChronoLoop Config] GPU={gpu_name} ({vram_gb:.1f} GB) | bs={batch_size} | "
        f"tok={args.v07_tokenizer} | teacher_v06={args.teacher_v06_ckpt} | "
        f"gemini_gold={args.v08_gemini_gold} | gemini_pairs={args.v08_gemini_pairs}",
        flush=True,
    )

    extra_pairs = [p.resolve() for p in args.extra_pairs]
    if args.v08_gemini_pairs and args.v08_gemini_pairs.is_file():
        extra_pairs.append(args.v08_gemini_pairs.resolve())

    train_items_raw, eval_rows, pairs, intent_vecs, data_audit = _load_v06_balanced_bundle(
        args.data.resolve(),
        args.gateguard_data.resolve() if args.gateguard_data else None,
        extra_pairs,
        args.intent_cache.resolve() if args.intent_cache else None,
        stage1_synth_cap=args.stage1_synth_cap,
        v04_synth_cap=args.v04_synth_cap,
    )
    if data_audit["gateguard_dropped_leakage"] > 0:
        raise RuntimeError(f"Anti-leakage fail-fast: {data_audit['gateguard_dropped_leakage']} pairs collided with eval!")

    gem_audit = _ingest_external_gemini_gold(train_items_raw, args.v08_gemini_gold)
    print(f"[v0.9.0-ChronoLoop Data] base={data_audit['train_items']:,} | pairs={len(pairs):,} | gemini_factory={json.dumps(gem_audit)}", flush=True)

    if args.smoke_test:
        rng_s = random.Random(20261126)
        train_items_raw = rng_s.sample(train_items_raw, min(640, len(train_items_raw)))
        pairs = pairs[:48]

    # Stage 0a: Optional Frozen BF16 v0.6.0-R3 Dual Teacher (Probs + 256-d Embs)
    teacher_v06_p = None
    teacher_v06_embs = None
    if args.teacher_v06_ckpt and args.teacher_v06_ckpt.is_file() and not args.smoke_test:
        teacher_v06_p, teacher_v06_embs = _precompute_v06_bf16_teacher_targets(
            args.teacher_v06_ckpt, train_items_raw, [], [], args.v06_backbone, device, amp_dtype, ckpt_dir=ckpt_dir, polish_steps=0, bs=1024
        )
    for idx_it, item in enumerate(train_items_raw):
        item["row_idx"] = idx_it
        item["teacher_p"] = float(teacher_v06_p[idx_it]) if teacher_v06_p is not None else -1.0

    # Stage 0b: Tokenizer (reuse v0.7.0 BPE12k if available, else train fresh)
    tok_path = out_dir / "bili_picky_bpe_12k.json"
    if args.v07_tokenizer and args.v07_tokenizer.is_file():
        shutil.copy2(args.v07_tokenizer, tok_path)
        tokenizer = BiliPickyBPETokenizer(tok_path)
    else:
        rng_t = random.Random(20261126)
        txts_t = [
            canonicalize_zero_pii_v07(x["raw_text"])[0]
            for x in (train_items_raw if args.smoke_test else rng_t.sample(train_items_raw, min(200000, len(train_items_raw))))
        ]
        tokenizer = BiliPickyBPETokenizer.train_from_texts(
            txts_t, tok_path, vocab_size=2048 if args.smoke_test else BPE_VOCAB_SIZE_V07, min_frequency=2 if args.smoke_test else 3
        )

    # Stage 0c: Pre-encode + Pillar-1 Denoising & CCR Stabilized Era-IPW
    styles_list, era_list, y_list, is_gold_list, is_pre_list = [], [], [], [], []
    for item in train_items_raw:
        cl, f40, meta = extract_style_features_40d(item["raw_text"])
        ids = tokenizer.encode_ids(cl, max_len=args.max_len)
        item["clean_text"] = cl
        item["ids"] = ids
        item["engram"] = make_engram_bigram_ids(ids)
        item["length"] = len(ids)
        item["style"] = f40
        item["spoof_any"] = meta["spoof_any"]
        item["attr5"] = _derive_attr5_label(item)
        era_id = 0 if item.get("is_pre_llm") else ERA_TO_IDX.get(str(item.get("era_bucket", "current_2026")), 3)
        item["era_idx"] = era_id
        styles_list.append(f40)
        era_list.append(era_id)
        y_list.append(item["y_score"])
        is_gold_list.append(bool(item.get("is_gold_tier")))
        is_pre_list.append(bool(item.get("is_pre_llm")))

    ipw_mult = compute_ccr_era_ipw(np.stack(styles_list, axis=0), np.array(era_list, dtype=np.int64), np.array(y_list, dtype=np.float32))
    denoise_report = {"toxic_downweighted": 0, "mid_softened": 0}
    if teacher_v06_p is not None:
        dn = identify_noisy_and_quarantine(
            teacher_v06_p,
            np.array(y_list, dtype=np.float32),
            np.array(is_gold_list, dtype=bool),
            np.array(is_pre_list, dtype=bool),
            toxic_frac=0.025,
        )
        # Lesson from v0.8.0-R1 blind OjinjinBench: NEVER zero-out borderline 0.30-0.70 wild rows (starves stealth_ai
        # & hard_human calibration!). Soften mid-band to 0.35x and genuine label-flip toxic rows to 0.15x instead!
        denoise_mult = np.ones(len(train_items_raw), dtype=np.float32)
        denoise_mult[dn["mid_quarantine"]] = 0.35
        denoise_mult[dn["toxic_mask"]] = 0.15
        denoise_report = {
            "toxic_downweighted": int(dn["toxic_mask"].sum()),
            "mid_softened": int(dn["mid_quarantine"].sum()),
        }
    else:
        denoise_mult = np.ones(len(train_items_raw), dtype=np.float32)

    for i, item in enumerate(train_items_raw):
        item["weight"] = float(item["weight"]) * float(ipw_mult[i]) * float(denoise_mult[i])
    print(f"[Stage0-Denoise+IPW] {json.dumps(denoise_report)}", flush=True)

    # Pre-encode GateGuard + Gemini Queue-C Counterfactual Pairs
    pairs_gg_pre, pairs_gen_pre = [], []
    if pairs:
        ai_cl, ai_st, _ = extract_style_features_40d_batch([p["ai_text"] for p in pairs])
        hu_cl, hu_st, _ = extract_style_features_40d_batch([p["human_text"] for p in pairs])
        for i, p in enumerate(pairs):
            a_ids = tokenizer.encode_ids(ai_cl[i], max_len=args.max_len)
            h_ids = tokenizer.encode_ids(hu_cl[i], max_len=args.max_len)
            rec = {
                "ai_ids": a_ids, "ai_eng": make_engram_bigram_ids(a_ids), "ai_style": ai_st[i],
                "hu_ids": h_ids, "hu_eng": make_engram_bigram_ids(h_ids), "hu_style": hu_st[i],
                "weight": float(p["weight"]),
            }
            (pairs_gg_pre if p.get("is_gateguard") else pairs_gen_pre).append(rec)
    pairs_pre = pairs_gg_pre + pairs_gen_pre

    # Strict 3-way disjoint validation split (Lesson from v0.8.0-R1 blind OjinjinBench: NEVER overfit tiny val_gold!):
    #   1. val_gold (n~250) + val_cal_select (1st half of val_cal, n~1100) -> Composite Generalization Selection + Beta-Spline LUTs!
    #   2. val_cal_cert (2nd half of val_cal, n~1100, strictly untouched during selection!) -> Selection-Safe Conformal + LTT!
    val_gold = [r for r in eval_rows if r["split"] == "validation" and r.get("score_source") == "hydrogen_xhigh_direct"]
    val_cal_all, _ = build_stratified_val_calibration_set(eval_rows, target_n=2400)
    val_gold_ids = {str(r.get("sample_id", r.get("id", ""))) for r in val_gold}
    val_cal_disjoint = [r for r in val_cal_all if str(r.get("sample_id", r.get("id", ""))) not in val_gold_ids]
    if len(val_cal_disjoint) < 400:
        val_cal_disjoint = val_cal_all
    rng_v = random.Random(20261126)
    vc_idx = list(range(len(val_cal_disjoint)))
    rng_v.shuffle(vc_idx)
    half_vc = max(200, len(vc_idx) // 2)
    val_cal_select = [val_cal_disjoint[i] for i in vc_idx[:half_vc]]
    val_cal_cert = [val_cal_disjoint[i] for i in vc_idx[half_vc:]] or val_cal_select
    test_gold = [r for r in eval_rows if r["split"] == "test" and r.get("score_source") == "hydrogen_xhigh_direct"]
    test_dsh_gold = [r for r in test_gold if r.get("dsh")]
    test_bili_all = [r for r in eval_rows if r.get("cohort") == "bili" and r["split"] == "test"]
    probe_rows = [r for r in eval_rows if r.get("cohort") == "user_confirmed"]

    def _pre_eval(sub: list[dict]):
        raws = [str(r["text"]) for r in sub]
        cls_l, st_m, metas_l = extract_style_features_40d_batch(raws)
        enc = [tokenizer.encode_ids(c, max_len=args.max_len) for c in cls_l]
        eng = [make_engram_bigram_ids(s) for s in enc]
        sc = np.array([float(r["score"]) for r in sub], dtype=np.float32)
        eras = np.array([0 if r.get("era_bucket") == "pre_llm" else 3 for r in sub], dtype=np.int64)
        return enc, eng, raws, cls_l, st_m, metas_l, sc, eras

    val_enc, val_eng, val_txts, val_cleans, val_st, val_metas, val_scores, val_eras = _pre_eval(val_gold)
    sel_enc, sel_eng, sel_txts, sel_cleans, sel_st, sel_metas, sel_scores, sel_eras = _pre_eval(val_cal_select)
    cal_enc, cal_eng, cal_txts, cal_cleans, cal_st, cal_metas, cal_scores, cal_eras = _pre_eval(val_cal_cert)
    test_enc, test_eng, test_txts, test_cleans, test_st, test_metas, test_scores, test_eras = _pre_eval(test_gold)
    dsh_enc, dsh_eng, dsh_txts, dsh_cleans, dsh_st, dsh_metas, dsh_scores, _ = _pre_eval(test_dsh_gold)
    all_enc, all_eng, all_txts, all_cleans, all_st, all_metas, all_scores, _ = _pre_eval(test_bili_all)
    prb_enc, prb_eng, prb_txts, prb_cleans, prb_st, prb_metas, prb_scores, _ = _pre_eval(probe_rows)

    # Instantiate MeguvizV09ChronoLoopModel + Matryoshka-Ordered BGE->BPE12k SVD Init!
    intent_dim = int(intent_vecs.shape[1]) if (intent_vecs is not None and intent_vecs.ndim == 2) else 1024
    mdl = MeguvizV09ChronoLoopModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=48,
        hidden_size=HIDDEN_V09,
        num_heads=6,
        ffn_size=896,
        engram_buckets=2048,
        engram_dim=16,
        max_len=args.max_len,
        style_dim=STYLE_FEAT_DIM_V07,
        num_codes=len(CODE_LIST),
        num_prag=len(PRAG_TAGS),
        intent_dim=intent_dim,
    ).to(device)

    svd_init_rep: dict[str, Any] = {"applied": False}
    if args.v09_fp16_ckpt and args.v09_fp16_ckpt.is_file():
        mdl.load_state_dict(torch.load(args.v09_fp16_ckpt, map_location=device), strict=True)
        print(f"[Stage0-v09-Resume] Loaded FP16 ChronoLoop checkpoint from {args.v09_fp16_ckpt}", flush=True)
    elif not args.smoke_test and not args.skip_bge_svd_init:
        svd_init_rep = _init_v09_bpe_from_bge_svd(mdl, tokenizer, backbone=args.v06_backbone)

    era_grl = OfflineEraGRLHead(emb_dim=256, num_eras=4).to(device)

    @torch.no_grad()
    def predict_v09(
        model_e: MeguvizV09ChronoLoopModel,
        enc_l: list[list[int]],
        eng_l: list[list[int]],
        st_arr: np.ndarray,
        outer_steps: int = 2,
        use_fp32: bool = False,
    ) -> dict[str, np.ndarray]:
        model_e.eval()
        n = len(enc_l)
        out_d = {
            "logit": np.zeros(n, dtype=np.float32),
            "raw_logit": np.zeros(n, dtype=np.float32),
            "logit_t1": np.zeros(n, dtype=np.float32),
            "raw_logit_t1": np.zeros(n, dtype=np.float32),
            "logit_r1": np.zeros(n, dtype=np.float32),
            "raw_logit_r1": np.zeros(n, dtype=np.float32),
            "p_defer1": np.zeros(n, dtype=np.float32),
            "r1_span_max": np.zeros(n, dtype=np.float32),
            "emb": np.zeros((n, 256), dtype=np.float32),
        }
        if n == 0:
            return out_d
        order = sorted(range(n), key=lambda i: len(enc_l[i]))
        ebs = 128 if use_fp32 else 512
        for st_i in range(0, n, ebs):
            mb = order[st_i : st_i + ebs]
            ml = max(len(enc_l[i]) for i in mb)
            ids = np.full((len(mb), ml), tokenizer.pad_id, dtype=np.int64)
            m = np.zeros((len(mb), ml), dtype=np.int64)
            eg = np.zeros((len(mb), ml), dtype=np.int64)
            for ri, oi in enumerate(mb):
                s = enc_l[oi]
                ids[ri, : len(s)], m[ri, : len(s)], eg[ri, : len(s)] = s, 1, eng_l[oi]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=not use_fp32):
                o = model_e(
                    torch.from_numpy(ids).to(device),
                    torch.from_numpy(m).to(device),
                    torch.from_numpy(st_arr[mb]).to(device),
                    engram_ids=torch.from_numpy(eg).to(device),
                    outer_steps=outer_steps,
                    k_inner=2,
                    return_aux=True,
                )
            arrs = {
                "logit": o["logit"].float().cpu().numpy(),
                "raw_logit": o["raw_logit"].float().cpu().numpy(),
                "logit_t1": o["exit1_out"]["logit"].float().cpu().numpy(),
                "raw_logit_t1": o["exit1_out"]["raw_logit"].float().cpu().numpy(),
                "logit_r1": o["logit_r1"].float().cpu().numpy(),
                "raw_logit_r1": o["raw_logit_r1"].float().cpu().numpy(),
                "p_defer1": o["p_defer1"].float().cpu().numpy(),
                "r1_span_max": o["r1_span_max"].float().cpu().numpy(),
                "emb": o["emb"].float().cpu().numpy(),
            }
            for ri, oi in enumerate(mb):
                for k_o, a_o in arrs.items():
                    out_d[k_o][oi] = a_o[ri]
        return out_d

    def _val_obj_sd(sd_cand: dict[str, torch.Tensor]) -> float:
        """Composite Generalization Objective: 50% val_gold + 50% natural-prior wild val_cal_select (prevents val_gold overfitting!)."""
        mdl.load_state_dict({k: v.to(device) for k, v in sd_cand.items()}, strict=True)
        vo = predict_v09(mdl, val_enc, val_eng, val_st, outer_steps=2)
        vp, vr1 = expit(vo["logit"]), expit(vo["logit_r1"])
        m = {**compute_eval_metrics(val_scores, vp), **compute_high_precision_metrics(val_scores, vp)}
        m_r1 = compute_eval_metrics(val_scores, vr1)
        obj_gold = (
            0.38 * float(m["auroc"])
            + 0.28 * float(m["pr_auc"])
            + 0.14 * float(m["best_f05"])
            + 0.14 * float(m["recall_at_p95"])
            + 0.06 * float(m_r1["auroc"])
        )
        so = predict_v09(mdl, sel_enc, sel_eng, sel_st, outer_steps=2)
        sp, sr1 = expit(so["logit"]), expit(so["logit_r1"])
        ms = {**compute_eval_metrics(sel_scores, sp), **compute_high_precision_metrics(sel_scores, sp)}
        ms_r1 = compute_eval_metrics(sel_scores, sr1)
        obj_wild = (
            0.38 * float(ms["auroc"])
            + 0.28 * float(ms["pr_auc"])
            + 0.14 * float(ms["best_f05"])
            + 0.14 * float(ms["recall_at_p95"])
            + 0.06 * float(ms_r1["auroc"])
        )
        return 0.50 * obj_gold + 0.50 * obj_wild

    class V09DS(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    casual_wrappers = [
        tokenizer.encode_ids(x["clean_text"], max_len=20)[1:-1]
        for x in train_items_raw[:40000]
        if x["y_score"] <= 0.12 and 6 <= len(x["clean_text"]) <= 18
    ][:512]

    def _make_collate(sandwich_prob: float = 0.06):
        rng_c = random.Random(20261126)

        def _collate(batch):
            seqs, engs = [], []
            for x in batch:
                s = x["ids"]
                if sandwich_prob > 0.0 and casual_wrappers and x["y_score"] >= 0.78 and len(s) <= 180 and rng_c.random() < sandwich_prob:
                    w1, w2 = rng_c.choice(casual_wrappers), rng_c.choice(casual_wrappers)
                    s = ([tokenizer.bos_id] + w1 + s[1:-1] + w2 + [tokenizer.eos_id])[: args.max_len]
                    eg = make_engram_bigram_ids(s)
                else:
                    eg = x["engram"]
                seqs.append(s)
                engs.append(eg)
            ml = min(args.max_len, ((max(len(s) for s in seqs) + 15) // 16) * 16)
            ids = np.full((len(batch), ml), tokenizer.pad_id, dtype=np.int64)
            mask = np.zeros((len(batch), ml), dtype=np.int64)
            eng = np.zeros((len(batch), ml), dtype=np.int64)
            st = np.empty((len(batch), STYLE_FEAT_DIM_V07), dtype=np.float32)
            for i, (s, eg, x) in enumerate(zip(seqs, engs, batch)):
                n_s = min(len(s), ml)
                ids[i, :n_s], mask[i, :n_s], eng[i, :n_s], st[i] = s[:n_s], 1, eg[:n_s], x["style"]
            return (
                torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(eng), torch.from_numpy(st),
                torch.tensor([x["y_score"] for x in batch], dtype=torch.float32),
                torch.tensor([x["teacher_p"] for x in batch], dtype=torch.float32),
                torch.tensor([1.0 if x["is_gold_tier"] else 0.0 for x in batch], dtype=torch.float32),
                torch.tensor([x["code_idx"] for x in batch], dtype=torch.long),
                torch.tensor([x["attr5"] for x in batch], dtype=torch.long),
                torch.tensor([x["weight"] for x in batch], dtype=torch.float32),
                torch.tensor([x["group_idx"] for x in batch], dtype=torch.long),
                torch.tensor([x["era_idx"] for x in batch], dtype=torch.long),
                torch.tensor([x["row_idx"] for x in batch], dtype=torch.long),
            )

        return _collate

    def _collate_pairs(p_batch):
        bs_p = len(p_batch)
        ma = min(args.max_len, ((max(len(x["ai_ids"]) for x in p_batch) + 15) // 16) * 16)
        mh = min(args.max_len, ((max(len(x["hu_ids"]) for x in p_batch) + 15) // 16) * 16)
        ai_ids, ai_m, ai_e = np.full((bs_p, ma), tokenizer.pad_id, dtype=np.int64), np.zeros((bs_p, ma), dtype=np.int64), np.zeros((bs_p, ma), dtype=np.int64)
        hu_ids, hu_m, hu_e = np.full((bs_p, mh), tokenizer.pad_id, dtype=np.int64), np.zeros((bs_p, mh), dtype=np.int64), np.zeros((bs_p, mh), dtype=np.int64)
        ai_st, hu_st = np.empty((bs_p, STYLE_FEAT_DIM_V07), dtype=np.float32), np.empty((bs_p, STYLE_FEAT_DIM_V07), dtype=np.float32)
        for i, x in enumerate(p_batch):
            na, nh = min(len(x["ai_ids"]), ma), min(len(x["hu_ids"]), mh)
            ai_ids[i, :na], ai_m[i, :na], ai_e[i, :na] = x["ai_ids"][:na], 1, x["ai_eng"][:na]
            hu_ids[i, :nh], hu_m[i, :nh], hu_e[i, :nh] = x["hu_ids"][:nh], 1, x["hu_eng"][:nh]
            ai_st[i], hu_st[i] = x["ai_style"], x["hu_style"]
        return (
            torch.from_numpy(ai_ids).to(device, non_blocking=True), torch.from_numpy(ai_m).to(device, non_blocking=True),
            torch.from_numpy(ai_e).to(device, non_blocking=True), torch.from_numpy(ai_st).to(device, non_blocking=True),
            torch.from_numpy(hu_ids).to(device, non_blocking=True), torch.from_numpy(hu_m).to(device, non_blocking=True),
            torch.from_numpy(hu_e).to(device, non_blocking=True), torch.from_numpy(hu_st).to(device, non_blocking=True),
            torch.tensor([x["weight"] for x in p_batch], dtype=torch.float32, device=device),
        )

    ce_code = nn.CrossEntropyLoss(ignore_index=-100)
    hard_grp_t = torch.tensor(
        [GROUP_TO_IDX["structured_human_hard"], GROUP_TO_IDX["multilingual_world_knowledge"], GROUP_TO_IDX["dsh_hard_slice"]],
        device=device,
    )

    def _run_stage(
        stage_name: str,
        init_sd: dict[str, torch.Tensor],
        items: list[dict],
        steps: int,
        lr: float,
        quant_mode: str,
        trm_detach_k0: bool = False,
        progressive_depth: bool = False,
        use_asam: bool = False,
        pauc_w: float = 0.09,
        pair_w: float = 0.22,
        beta_end: float = 0.025,
        teacher_m: MeguvizV09ChronoLoopModel | None = None,
    ) -> tuple[dict[str, torch.Tensor], float]:
        mdl.load_state_dict({k: v.to(device) for k, v in init_sd.items()}, strict=True)
        mdl.set_quant_mode(quant_mode)
        opt = torch.optim.AdamW(list(mdl.parameters()) + list(era_grl.parameters()), lr=lr, betas=(0.9, 0.95), weight_decay=0.015)
        asam = ASAMPerturber(mdl, rho=0.05) if use_asam else None
        dl = DataLoader(V09DS(items), batch_size=batch_size, shuffle=True, collate_fn=_make_collate(0.06), num_workers=0, pin_memory=True)
        it_dl = iter(dl)
        rng_p = random.Random(20261126 + len(stage_name))
        pair_bs = max(12, min(36, int(round(16.0 * batch_size / 256.0))))
        best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        best_sc = _val_obj_sd(best_sd) if not args.smoke_test else -1.0
        eval_every = max(500, steps // 4) if (not args.smoke_test and steps >= 1000) else 0

        mdl.train()
        for step in range(steps):
            try:
                batch = next(it_dl)
            except StopIteration:
                it_dl = iter(dl)
                batch = next(it_dl)
            ids, mask, eng, st, y_sc, tp_v06, is_g, y_cd, y_a5, w, grp, era, row_idx = [t.to(device, non_blocking=True) for t in batch]
            mult = _wsd_lr_mult(step, steps)
            for pg in opt.param_groups:
                pg["lr"] = lr * mult

            # Progressive Depth Curriculum (Stage 1: first 20% T_outer=1 -> then T_outer=2 with 33% T_outer=3!)
            # Lesson from v0.8.0-R1 blind OjinjinBench: deeper recursion R=4 gave +10x R@P95 & +0.027 PR-AUC on Hard-Only!
            if progressive_depth and step < int(steps * 0.20):
                outer_now = 1
            elif step % 3 == 0:
                outer_now = 3
            else:
                outer_now = 2

            t_emb_v06 = None
            if teacher_m is None and teacher_v06_embs is not None:
                t_emb_v06 = torch.from_numpy(teacher_v06_embs[row_idx.cpu().numpy()]).to(device, dtype=torch.float32, non_blocking=True)

            pair_tensors = None
            if pairs_pre and pair_w > 0.0 and (step % 2 == 0):
                if pairs_gg_pre and pairs_gen_pre:
                    n_gg = min(len(pairs_gg_pre), max(4, int(round(pair_bs * 0.50))))
                    n_gen = min(len(pairs_gen_pre), max(1, pair_bs - n_gg))
                    pb = rng_p.sample(pairs_gg_pre, n_gg) + rng_p.sample(pairs_gen_pre, n_gen)
                else:
                    pb = rng_p.sample(pairs_pre, min(pair_bs, len(pairs_pre)))
                pair_tensors = _collate_pairs(pb)

            def _compute_loss():
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = mdl(
                        ids, mask, st, engram_ids=eng,
                        outer_steps=outer_now, k_inner=2, trm_detach_k0=trm_detach_k0, return_aux=True,
                    )
                    lg = out["logit"].float()
                    lg_e1 = out["exit1_out"]["logit"].float()
                    lg_r1 = out["logit_r1"].float()

                    has_v06 = (tp_v06 >= 0.0) & (is_g < 0.5)
                    y_eff = torch.where(has_v06, 0.55 * y_sc + 0.45 * tp_v06.clamp(0.0, 1.0), y_sc)
                    y_cl = y_eff.clamp(1e-5, 1.0 - 1e-5)

                    loss_full = (F.binary_cross_entropy_with_logits(lg, y_cl, reduction="none") * w).mean()
                    loss_e1 = (F.binary_cross_entropy_with_logits(lg_e1, y_cl, reduction="none") * w).mean()
                    # Asymmetric FN-safe Rung-1 prefix loss (3.5x penalty on AI/grey -> zero-FN human early-exit!)
                    w_r1_fn = w * (1.0 + 2.5 * (y_eff >= 0.45).float())
                    loss_r1 = (F.binary_cross_entropy_with_logits(lg_r1, y_cl, reduction="none") * w_r1_fn).mean()
                    # Self-distill Rung-1 and Exit-1 tail ranking directly from Full ChronoLoop logit!
                    loss_sd_r1 = listnet_tail_distill_loss(lg_r1, lg.detach())
                    loss_sd_e1 = listnet_tail_distill_loss(lg_e1, lg.detach())

                    l_pa, l_tp = _modern_two_way_pauc_and_top_push(lg, y_sc, w, grp, prog=step / max(1, steps - 1), beta_start=0.06, beta_end=beta_end)
                    hu_h = torch.isin(grp, hard_grp_t)
                    l_anc = zenith_graded_anchor_loss(lg, y_sc, hard_human_mask=hu_h)
                    l_era = era_grl(out["emb"], era, is_clean_human=(y_sc <= 0.25), lam=0.20)
                    # Strong off-diagonal slot orthogonal diversity regularizer (locks slot erank >= 8 even under 5-Trit QAT!)
                    s_u = F.normalize(out["slots_final"].float(), p=2, dim=-1)
                    s_gram = torch.matmul(s_u, s_u.transpose(-1, -2))
                    s_off = 1.0 - torch.eye(s_gram.shape[-1], device=s_gram.device, dtype=s_gram.dtype).unsqueeze(0)
                    l_slot_div = ((s_gram * s_off) ** 2).mean()

                    loss = (
                        loss_full + 0.18 * loss_e1 + 0.22 * loss_r1
                        + 0.08 * loss_sd_r1 + 0.06 * loss_sd_e1
                        + pauc_w * l_pa + l_tp + l_anc + 0.08 * l_era + 0.15 * l_slot_div
                        + 0.08 * F.cross_entropy(out["attr5_logit"], y_a5)
                        + 0.08 * ce_code(out["code_logit"], y_cd)
                        + 0.04 * out["cbm_loss"]
                    )

                    # Joint Asymmetric Residual Deferral Router + Rung-1 Local Span Supervision (strictly FP32 outside autocast!)
                    with torch.amp.autocast("cuda", enabled=False):
                        pf_d = torch.sigmoid(lg.detach())
                        pr1_d = torch.sigmoid(lg_r1.detach())
                        pe1_d = torch.sigmoid(lg_e1.detach())
                        d1_tgt = torch.maximum(((pf_d - pr1_d).abs() * 3.0).clamp(0.0, 1.0), ((y_sc >= 0.45) & (pr1_d < 0.35)).float())
                        d2_tgt = torch.maximum(((pf_d - pe1_d).abs() * 3.0).clamp(0.0, 1.0), ((y_sc >= 0.45) & (pe1_d < 0.35)).float())
                        l_def1 = F.binary_cross_entropy(out["p_defer1"].float().clamp(1e-5, 1.0 - 1e-5), d1_tgt)
                        l_def2 = F.binary_cross_entropy(out["exit1_out"]["p_defer2"].float().clamp(1e-5, 1.0 - 1e-5), d2_tgt)
                        l_r1_sp = (F.binary_cross_entropy(out["r1_span_max"].float().clamp(1e-5, 1.0 - 1e-5), y_cl.float(), reduction="none") * w_r1_fn.float()).mean()
                    loss = loss + 0.18 * l_def1 + 0.10 * l_def2 + 0.08 * l_r1_sp

                    if teacher_m is not None:
                        with torch.no_grad():
                            to = teacher_m(ids, mask, st, engram_ids=eng, outer_steps=outer_now, k_inner=2, return_aux=True)
                        loss = loss + 0.12 * logit_standardized_dkd_loss(out["attr5_logit"], to["attr5_logit"], y_a5, sample_weights=w)
                        loss = loss + 0.10 * listnet_tail_distill_loss(lg, to["logit"])
                        loss = loss + 0.08 * listnet_tail_distill_loss(lg_r1, to["logit_r1"])
                        cos_d = 1.0 - F.cosine_similarity(out["emb"].float(), to["emb"].float(), dim=-1).mean()
                        loss = loss + 0.22 * cos_d
                    elif t_emb_v06 is not None:
                        cos_v06 = 1.0 - F.cosine_similarity(out["emb"].float(), t_emb_v06, dim=-1).mean()
                        # Keep strong 0.22 BGE-v0.6-R3 256-d manifold anchor (Lesson from v0.7-R2 EBT 0.943 vs v0.8-R1!)
                        loss = loss + 0.22 * cos_v06
                        v_tp = tp_v06 >= 0.0
                        if int(v_tp.sum()) >= 8:
                            loss = loss + 0.08 * listnet_tail_distill_loss(lg[v_tp], torch.logit(tp_v06[v_tp].clamp(1e-4, 1.0 - 1e-4)))

                    if pair_tensors is not None:
                        ai_i, ai_m, ai_e, ai_s, hu_i, hu_m, hu_e, hu_s, pw_t = pair_tensors
                        la, _, la_r1, _ = mdl(ai_i, ai_m, ai_s, engram_ids=ai_e, outer_steps=2, k_inner=2, trm_detach_k0=trm_detach_k0, return_aux=False)
                        lh, _, lh_r1, _ = mdl(hu_i, hu_m, hu_s, engram_ids=hu_e, outer_steps=2, k_inner=2, trm_detach_k0=trm_detach_k0, return_aux=False)
                        la, lh, la_r1, lh_r1 = la.float(), lh.float(), la_r1.float(), lh_r1.float()
                        l_simpo = (F.softplus(1.9 - (la - lh)) * pw_t).mean()
                        l_pabs = ((F.relu(0.88 - torch.sigmoid(la)).pow(2) + 1.5 * F.relu(torch.sigmoid(lh) - 0.10).pow(2)) * pw_t).mean()
                        l_simpo_r1 = (F.softplus(1.4 - (la_r1 - lh_r1)) * pw_t).mean()
                        loss = loss + pair_w * (l_simpo + 0.9 * l_pabs + 0.25 * l_simpo_r1)
                return loss

            opt.zero_grad(set_to_none=True)
            l1 = _compute_loss()
            l1.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            if asam is not None and step >= int(steps * 0.5):
                asam.first_step()
                opt.zero_grad(set_to_none=True)
                l2 = _compute_loss()
                l2.backward()
                asam.restore()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()

            if eval_every > 0 and (step + 1) % eval_every == 0 and (step + 1) < steps:
                csd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                csc = _val_obj_sd(csd)
                print(f"  [{stage_name} step={step+1}/{steps}] val_obj={csc:.4f} (best={best_sc:.4f})", flush=True)
                if csc > best_sc:
                    best_sc, best_sd = csc, csd
                mdl.train()

        end_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        end_sc = _val_obj_sd(end_sd)
        if end_sc >= best_sc:
            best_sc, best_sd = end_sc, end_sd
        print(f"[v0.9 Stage {stage_name}] val_obj={best_sc:.4f} (end={end_sc:.4f})", flush=True)
        return best_sd, best_sc

    # Stage 1: Progressive Depth Curriculum FP16 WSD!
    init_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    if not (args.v09_fp16_ckpt and args.v09_fp16_ckpt.is_file()):
        s1_steps = 10 if args.smoke_test else args.stage1_steps
        s1_sd, _ = _run_stage(
            "Stage1-ChronoLoop-FP16",
            init_sd,
            train_items_raw,
            steps=s1_steps,
            lr=4.5e-4,
            quant_mode="fp16",
            trm_detach_k0=False,
            progressive_depth=True,
            use_asam=False,
            pauc_w=0.08,
        )
    else:
        s1_sd = init_sd

    # Stage 1.5: 2-Branch ASAM Diversity (Balanced-Manifold + HumanShield-Pairs) -> Greedy Generalization Soup!
    # Lesson from v0.8.0-R1 blind OjinjinBench: moderate beta_end (0.025..0.030) + composite val_gold+wild selection!
    sub_nat, _ = _subset_natural_prior_gold_guaranteed(train_items_raw, cap=min(480000, len(train_items_raw)), seed_s=20261126)
    s15_steps = 6 if args.smoke_test else args.refine_steps
    b1_sd, b1_sc = _run_stage(
        "Stage1.5-ASAM-Balanced",
        s1_sd,
        sub_nat,
        steps=s15_steps,
        lr=7.5e-5,
        quant_mode="fp16",
        trm_detach_k0=False,
        progressive_depth=False,
        use_asam=True,
        pauc_w=0.09,
        pair_w=0.24,
        beta_end=0.030,
    )
    b2_sd, b2_sc = _run_stage(
        "Stage1.5-ASAM-HumanShield",
        s1_sd,
        sub_nat,
        steps=s15_steps,
        lr=6.0e-5,
        quant_mode="fp16",
        trm_detach_k0=False,
        progressive_depth=False,
        use_asam=True,
        pauc_w=0.11,
        pair_w=0.34,
        beta_end=0.025,
    )
    fp16_sd, fp16_soup_rep = greedy_pauc_soup(s1_sd, [("Balanced", b1_sd, b1_sc), ("HumanShield", b2_sd, b2_sc)], eval_fn=_val_obj_sd, dare_p=0.10)
    print(f"[Stage1.5-FP16-Soup] {json.dumps(fp16_soup_rep)}", flush=True)
    mdl.load_state_dict({k: v.to(device) for k, v in fp16_sd.items()}, strict=True)
    mdl.set_quant_mode("fp16")
    if not args.smoke_test:
        torch.save(mdl.state_dict(), ckpt_dir / f"{args.version}_fp16_master.pt")

    # Measure FP16 Master test_bili_gold across T_outer in {1, 2, 3} + Rung-1 prefix!
    fp16_t2 = predict_v09(mdl, test_enc, test_eng, test_st, outer_steps=2, use_fp32=True)
    fp16_t3 = predict_v09(mdl, test_enc, test_eng, test_st, outer_steps=3, use_fp32=True)
    fp16_test_m = {**compute_eval_metrics(test_scores, expit(fp16_t2["logit"])), **compute_high_precision_metrics(test_scores, expit(fp16_t2["logit"]))}
    fp16_t3_m = {**compute_eval_metrics(test_scores, expit(fp16_t3["logit"])), **compute_high_precision_metrics(test_scores, expit(fp16_t3["logit"]))}
    fp16_r1_m = compute_eval_metrics(test_scores, expit(fp16_t2["logit_r1"]))
    print(f"[FP16 Master] R1_AUROC={fp16_r1_m['auroc']} | T2_AUROC={fp16_test_m['auroc']} PR={fp16_test_m['pr_auc']} | T3_AUROC={fp16_t3_m['auroc']}", flush=True)

    # Zero-Op Algebraic Folding (SpinQuant R_2 + SubLN + SmoothQuant, 0 new ops!) BEFORE UPQ!
    calib_batches = []
    cal_dl = DataLoader(V09DS(sub_nat[: min(256, len(sub_nat))]), batch_size=64, shuffle=False, collate_fn=_make_collate(0.0))
    for cb in cal_dl:
        calib_batches.append((cb[0].to(device), cb[1].to(device), cb[3].to(device), cb[2].to(device)))
    fold_rep = fold_zero_op_v09(mdl, calib_inputs=calib_batches)
    print(f"[Stage2-ZeroOpFold] {json.dumps(fold_rep)}", flush=True)
    folded_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

    fp16_teacher = copy.deepcopy(mdl).eval()
    for p in fp16_teacher.parameters():
        p.requires_grad_(False)

    # Stage 2: Progressive UPQ (`W4` -> `5-Trit/2-Bit` Sub-2-Bit QAT Soup) WITH `trm_detach_k0=True`!
    w4_sd, _ = _run_stage(
        "Stage2a-UPQ-W4-TRM1",
        folded_sd,
        sub_nat,
        steps=6 if args.smoke_test else max(500, args.qat_steps // 2),
        lr=8.0e-5,
        quant_mode="w4",
        trm_detach_k0=True,
        pauc_w=0.09,
        teacher_m=fp16_teacher,
    )
    q1_sd, q1_sc = _run_stage(
        "Stage2b-QAT-Sub2-TRM1-A",
        w4_sd,
        sub_nat,
        steps=6 if args.smoke_test else args.qat_steps,
        lr=5.0e-5,
        quant_mode="sub2",
        trm_detach_k0=True,
        pauc_w=0.10,
        teacher_m=fp16_teacher,
    )
    q2_sd, q2_sc = _run_stage(
        "Stage2b-QAT-Sub2-TRM1-B",
        w4_sd,
        sub_nat,
        steps=6 if args.smoke_test else args.qat_steps,
        lr=3.8e-5,
        quant_mode="sub2",
        trm_detach_k0=True,
        pauc_w=0.13,
        pair_w=0.28,
        teacher_m=fp16_teacher,
    )
    qat_soup_sd, qat_soup_rep = greedy_pauc_soup(w4_sd, [("QAT_Sub2_A", q1_sd, q1_sc), ("QAT_Sub2_B", q2_sd, q2_sc)], eval_fn=_val_obj_sd, dare_p=0.10)
    mdl.load_state_dict({k: v.to(device) for k, v in qat_soup_sd.items()}, strict=True)
    mdl.set_quant_mode("fp16")
    del fp16_teacher
    torch.cuda.empty_cache()

    # Stage 3a: Bit-Exact `MGVZ5` Pack/Unpack -> Guarded `~76 KB` Post-UPQ Shock-Absorber Refit!
    tmp_mgvz = out_dir / "_tmp_v09_pre_shock.mgvz"
    pack_bundle_v5_mgvz(mdl.cpu(), tmp_mgvz)
    load_bundle_v5_mgvz_into_model(mdl, tmp_mgvz)
    tmp_mgvz.unlink(missing_ok=True)
    mdl = mdl.to(device).eval()

    pre_shock_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    pre_shock_sc = _val_obj_sd(pre_shock_sd)
    shock_tokens = (
        "phase_mod", "mhc_alpha_logit", "reread_", "fast_", "lora_moe",
        "defer_head_", "r1_ai_head", "r1_style_mlp", "r1_span_head",
        "coda_", "ai_head.", "style_", "cbm_", "span_",
    )
    shock_params = []
    for name, p in mdl.named_parameters():
        keep = any(tok in name for tok in shock_tokens)
        p.requires_grad_(keep)
        if keep:
            shock_params.append(p)

    p_opt = torch.optim.AdamW(shock_params, lr=1.5e-4, weight_decay=1e-4)
    p_dl = DataLoader(V09DS(sub_nat[: min(80000, len(sub_nat))]), batch_size=batch_size, shuffle=True, collate_fn=_make_collate(0.0))
    mdl.train()
    p_steps = 4 if args.smoke_test else 260
    ps_i = 0
    for batch in p_dl:
        ids, mask, eng, st, y_sc, _, _, _, _, w, grp, _, _ = [t.to(device, non_blocking=True) for t in batch]
        p_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = mdl(ids, mask, st, engram_ids=eng, outer_steps=2, k_inner=2, trm_detach_k0=True, return_aux=True)
            lg, lg_r1, lg_e1 = out["logit"].float(), out["logit_r1"].float(), out["exit1_out"]["logit"].float()
            ycl = y_sc.clamp(1e-5, 1.0 - 1e-5)
            lm = (F.binary_cross_entropy_with_logits(lg, ycl, reduction="none") * w).mean()
            lr1 = (F.binary_cross_entropy_with_logits(lg_r1, ycl, reduction="none") * w * (1.0 + 2.5 * (y_sc >= 0.45).float())).mean()
            l_pa, l_tp = _modern_two_way_pauc_and_top_push(lg, y_sc, w, grp, prog=0.85, beta_start=0.05, beta_end=0.025)
            with torch.amp.autocast("cuda", enabled=False):
                pf_d, pr1_d, pe1_d = torch.sigmoid(lg.detach()), torch.sigmoid(lg_r1.detach()), torch.sigmoid(lg_e1.detach())
                d1_t = torch.maximum(((pf_d - pr1_d).abs() * 3.0).clamp(0.0, 1.0), ((y_sc >= 0.45) & (pr1_d < 0.35)).float())
                d2_t = torch.maximum(((pf_d - pe1_d).abs() * 3.0).clamp(0.0, 1.0), ((y_sc >= 0.45) & (pe1_d < 0.35)).float())
                ld1 = F.binary_cross_entropy(out["p_defer1"].float().clamp(1e-5, 1.0 - 1e-5), d1_t)
                ld2 = F.binary_cross_entropy(out["exit1_out"]["p_defer2"].float().clamp(1e-5, 1.0 - 1e-5), d2_t)
                l_r1_sp = (F.binary_cross_entropy(out["r1_span_max"].float().clamp(1e-5, 1.0 - 1e-5), ycl.float(), reduction="none") * w.float() * (1.0 + 2.5 * (y_sc >= 0.45).float())).mean()
            s_u = F.normalize(out["slots_final"].float(), p=2, dim=-1)
            s_g = torch.matmul(s_u, s_u.transpose(-1, -2))
            l_sdiv = ((s_g * (1.0 - torch.eye(s_g.shape[-1], device=s_g.device, dtype=s_g.dtype).unsqueeze(0))) ** 2).mean()
            loss = lm + 0.25 * lr1 + 0.09 * l_pa + l_tp + zenith_graded_anchor_loss(lg, y_sc) + 0.25 * ld1 + 0.12 * ld2 + 0.08 * l_r1_sp + 0.15 * l_sdiv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shock_params, 1.0)
        p_opt.step()
        ps_i += 1
        if ps_i >= p_steps:
            break
    for p in mdl.parameters():
        p.requires_grad_(True)
    post_shock_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    post_shock_sc = _val_obj_sd(post_shock_sd)
    if post_shock_sc < pre_shock_sc:
        mdl.load_state_dict({k: v.to(device) for k, v in pre_shock_sd.items()}, strict=True)
        shock_kept = False
    else:
        shock_kept = True
    mdl.eval()

    # Stage 3b: 0 KB Confounding Surgery + Era Linear-Probe Audit + 8-Byte Cross-Exit Affine Alignment!
    with torch.no_grad():
        mdl.temperature.fill_(1.0)
        mdl.exit_affine_a.fill_(1.0)
        mdl.exit_affine_b.fill_(0.0)
    val_pre = predict_v09(mdl, val_enc, val_eng, val_st, outer_steps=2, use_fp32=True)
    cal_pre = predict_v09(mdl, cal_enc, cal_eng, cal_st, outer_steps=2, use_fp32=False)
    era_probe_auc = eval_human_era_linear_probe_auroc(cal_pre["emb"], cal_eras, cal_scores / 100.0)
    surg_rep = apply_zero_cost_confounding_surgery(
        mdl, val_pre["emb"][val_scores <= 35.0], val_pre["emb"][val_scores >= 70.0], val_pre["emb"], val_scores, rank=8
    )

    # Fit 8-Byte Cross-Exit Affine Alignment STRICTLY on a disjoint train slice (ZERO eval leakage!)
    align_sub = train_items_raw[: min(8000, len(train_items_raw))] if args.smoke_test else random.Random(20261126).sample(train_items_raw, min(16000, len(train_items_raw)))
    al_out = predict_v09(
        mdl,
        [x["ids"] for x in align_sub],
        [x["engram"] for x in align_sub],
        np.stack([x["style"] for x in align_sub], axis=0),
        outer_steps=2,
        use_fp32=False,
    )
    a_r1, b_r1 = fit_cross_exit_affine_alignment(al_out["raw_logit_r1"], al_out["raw_logit"])
    a_t1, b_t1 = fit_cross_exit_affine_alignment(al_out["raw_logit_t1"], al_out["raw_logit"])
    with torch.no_grad():
        mdl.exit_affine_a.copy_(torch.tensor([a_r1, a_t1, 1.0], dtype=torch.float32, device=device))
        mdl.exit_affine_b.copy_(torch.tensor([b_r1, b_t1, 0.0], dtype=torch.float32, device=device))
    affine_rep = {"rung1": {"a": a_r1, "b": b_r1}, "exit1_t1": {"a": a_t1, "b": b_t1}, "full": {"a": 1.0, "b": 0.0}}
    print(f"[Stage3b-AffineAlign] {json.dumps(affine_rep)}", flush=True)

    # Stage 3c: Per-Rung Binary-ECE Beta-Spline × Venn-ABERS LUTs (fit on natural-prior val_cal_select + val_gold -> fixes ECE=0.135!)
    # + Selection-Safe 9-Cell Mondrian & LTT/CompCRC Certification on STRICTLY DISJOINT `val_cal_cert`!
    val_al = predict_v09(mdl, val_enc, val_eng, val_st, outer_steps=2, use_fp32=True)
    sel_al = predict_v09(mdl, sel_enc, sel_eng, sel_st, outer_steps=2, use_fp32=False)
    cal_al = predict_v09(mdl, cal_enc, cal_eng, cal_st, outer_steps=2, use_fp32=False)

    lut_fit_z = np.concatenate([sel_al["logit"], val_al["logit"]])
    lut_fit_zr1 = np.concatenate([sel_al["logit_r1"], val_al["logit_r1"]])
    lut_fit_y = np.concatenate([sel_scores, val_scores]) / 100.0
    cal_va_full = fit_venn_abers_and_beta_spline_lut(lut_fit_z, lut_fit_y, fit_binary_ece_mode=True)
    cal_va_r1 = fit_venn_abers_and_beta_spline_lut(lut_fit_zr1, lut_fit_y, fit_binary_ece_mode=True)
    lut_full = export_beta_spline_as_v07_lut(cal_va_full, n_knots=256)
    lut_r1 = export_beta_spline_as_v07_lut(cal_va_r1, n_knots=256)

    val_p_full = apply_spline_temp_lut(expit(val_al["logit"]), lut_full)
    cal_p_r1 = apply_spline_temp_lut(expit(cal_al["logit_r1"]), lut_r1)
    cal_p_t1 = apply_spline_temp_lut(expit(cal_al["logit_t1"]), lut_full)
    cal_p_full = apply_spline_temp_lut(expit(cal_al["logit"]), lut_full)
    t_f05, t_fpr05 = find_val_thresholds(val_scores, val_p_full)

    ss_mondrian = fit_selection_safe_conformal_cascade(
        cal_cleans, cal_st, cal_scores, [cal_p_r1, cal_p_t1, cal_p_full], alphas=(0.03, 0.01)
    )
    conf_2400 = fit_split_conformal_3way(cal_scores, cal_p_full, alphas=(0.03, 0.05))
    cal_r1_elig = np.array(
        [
            len(cal_enc[i]) <= 96
            and cal_metas[i]["spoof_any"] == 0.0
            and ("http" not in cal_cleans[i])
            and float(cal_al["r1_span_max"][i]) <= 0.5
            for i in range(len(cal_cleans))
        ],
        dtype=bool,
    )
    psac_policy = certify_ltt_compcrc_cascade_policy(
        cal_scores, cal_p_r1, cal_al["p_defer1"], cal_r1_elig, cal_p_full, target_fn_risk=0.005, delta_conf=0.05
    )
    print(f"[Stage3c-PSAC-LTT] {json.dumps(psac_policy)}", flush=True)

    # Stage 3d: Frozen-Backbone Critics (PrototypeBank + LB-DSM + EBT)
    test_pre = predict_v09(mdl, test_enc, test_eng, test_st, outer_steps=2, use_fp32=True)
    rng_bk = random.Random(20261126)
    hu_anc = [x for x in train_items_raw if x["is_hu_anchor"]]
    ai_anc = [x for x in train_items_raw if x["y_score"] >= 0.82]
    bank_sub = train_items_raw[: min(24000, len(train_items_raw))] if args.smoke_test else (
        rng_bk.sample(hu_anc, min(12000, len(hu_anc))) + rng_bk.sample(ai_anc, min(12000, len(ai_anc)))
    )
    bk_out = predict_v09(
        mdl, [x["ids"] for x in bank_sub], [x["engram"] for x in bank_sub], np.stack([x["style"] for x in bank_sub], axis=0), outer_steps=2
    )
    bk_emb = bk_out["emb"]
    bk_is_hu = np.array([bool(x["is_hu_anchor"]) for x in bank_sub], dtype=bool)
    bk_is_ai = np.array([x["y_score"] >= 0.82 for x in bank_sub], dtype=bool)
    bk_a5 = np.array([x["attr5"] for x in bank_sub], dtype=np.int64)

    proto_path = out_dir / "prototype_bank_v09.npz"
    np.savez_compressed(proto_path, **fit_l2_prototype_bank(bk_emb, np.array([x["y_score"] * 100.0 for x in bank_sub], dtype=np.float32), is_human_anchor=bk_is_hu))
    lb_critic, lb_rep = _train_frozen_lb_dsm_critic(bk_emb[bk_is_hu], bk_emb[bk_is_ai], test_pre["emb"], test_scores, device, steps=60 if args.smoke_test else 650)
    lb_path = out_dir / "lb_dsm_critic_v09.npz"
    np.savez_compressed(lb_path, **{k: v.detach().cpu().numpy().astype(np.float16) for k, v in lb_critic.state_dict().items()})
    ebt_critic, ebt_rep = _train_frozen_ebt_critic(bk_emb, bk_a5, test_pre["emb"], test_scores, device, steps=60 if args.smoke_test else 500)
    ebt_path = out_dir / "ebt_critic_v09.npz"
    np.savez_compressed(ebt_path, **{k: v.detach().cpu().numpy().astype(np.float16) for k, v in ebt_critic.state_dict().items()})

    # Stage 4: Export TRUE <= 2.20 MB Bundle v5 (`MGVZ5`) + Bit-Exact Modular ONNX + Unpacked Evaluation + CI!
    exp_info = export_v09_modular_onnx_and_bundle_v5(mdl, out_dir)
    mdl_unpacked = copy.deepcopy(mdl).cpu().eval()
    load_bundle_v5_mgvz_into_model(mdl_unpacked, out_dir / exp_info["bundle_v5_mgvz"]["file"])
    mdl_unpacked = mdl_unpacked.to(device).eval()

    def _eval_split(m_e, enc_l, eng_l, st_m, sc, outer_steps: int = 2, fp32: bool = True):
        o = predict_v09(m_e, enc_l, eng_l, st_m, outer_steps=outer_steps, use_fp32=fp32)
        cp = apply_spline_temp_lut(expit(o["logit"]), lut_full)
        cp_r1 = apply_spline_temp_lut(expit(o["logit_r1"]), lut_r1)
        return {**compute_eval_metrics(sc, cp, t_f05, t_fpr05), **compute_high_precision_metrics(sc, cp)}, cp, cp_r1, o

    test_m, test_p, test_p_r1, test_o = _eval_split(mdl_unpacked, test_enc, test_eng, test_st, test_scores, outer_steps=2, fp32=True)
    test_t1_m, _, _, _ = _eval_split(mdl_unpacked, test_enc, test_eng, test_st, test_scores, outer_steps=1, fp32=True)
    test_t3_m, _, _, _ = _eval_split(mdl_unpacked, test_enc, test_eng, test_st, test_scores, outer_steps=3, fp32=True)
    test_r1_m = {**compute_eval_metrics(test_scores, test_p_r1, t_f05, t_fpr05), **compute_high_precision_metrics(test_scores, test_p_r1)}
    dsh_m, _, _, _ = _eval_split(mdl_unpacked, dsh_enc, dsh_eng, dsh_st, dsh_scores, outer_steps=2, fp32=True)
    all_m, all_p, _, _ = _eval_split(mdl_unpacked, all_enc, all_eng, all_st, all_scores, outer_steps=2, fp32=False)
    prb_m, _, _, _ = _eval_split(mdl_unpacked, prb_enc, prb_eng, prb_st, prb_scores, outer_steps=2, fp32=True)
    test_cal_lowfpr = compute_zenith_calibration_and_lowfpr_metrics(test_scores, test_p)
    all_cal_lowfpr = compute_zenith_calibration_and_lowfpr_metrics(all_scores, all_p)
    ci_final = run_v09_ci_gates(mdl_unpacked, tokenizer)

    manifest = {
        "schema_version": "meguviz.bundle.v5",
        "name": "MeguvizCAC",
        "version": args.version,
        "architecture": "v0.9.0-ChronoLoop-M3.5xPSAC-v9 (BLT-Matryoshka D1=128 + 4S/12F Dual-Clock + Phase-LoRA + mHC + Active Re-Read)",
        "license": "Apache-2.0",
        "tokenizer_file": tok_path.name,
        "vocab_size": tokenizer.vocab_size,
        "max_len": int(args.max_len),
        "bundle_v5_mgvz": exp_info["bundle_v5_mgvz"]["file"],
        "rung1_onnx": exp_info["rung1_onnx"],
        "rung2_onnx": exp_info["rung2_onnx"],
        "psac_policy": psac_policy,
        "exit_affine_alignment": affine_rep,
        "prototype_bank_file": proto_path.name,
        "lb_dsm_critic_file": lb_path.name,
        "ebt_critic_file": ebt_path.name,
        "temperature": 1.0,
        "lut_rung1": lut_r1,
        "lut_full": lut_full,
        "spline_temp_lut": lut_full,
        "beta_spline_venn_abers_full": cal_va_full,
        "beta_spline_venn_abers_r1": cal_va_r1,
        "selection_safe_mondrian_9cell": ss_mondrian,
        "conformal_cal2400": conf_2400,
        "thresholds": {"f05": round(t_f05, 4), "fpr05": round(t_fpr05, 4), "score70": 0.70},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Real 1T-CPU Dynamic-Compaction Cascade Benchmark + Traps via MeguvizV09CascadeEngine!
    engine = MeguvizV09CascadeEngine(out_dir, threads=1)
    t_s = time.perf_counter()
    _ = [engine.predict_one(t) for t in test_txts]
    single_1t_ms = (time.perf_counter() - t_s) * 1000.0 / max(1, len(test_txts))
    t_f = time.perf_counter()
    ort_full = engine.predict_batch(test_txts, max_batch=32, force_full=True)
    b32_full_ms = (time.perf_counter() - t_f) * 1000.0 / max(1, len(test_txts))
    t_c = time.perf_counter()
    ort_casc = engine.predict_batch(test_txts, max_batch=32, force_full=False)
    b32_casc_ms = (time.perf_counter() - t_c) * 1000.0 / max(1, len(test_txts))

    ort_p_full = np.array([x["prob"] for x in ort_full], dtype=np.float32)
    ort_p_casc = np.array([x["prob"] for x in ort_casc], dtype=np.float32)
    ort_r1_exited = np.array([int(x["exit_rung"]) == 1 for x in ort_casc], dtype=bool)
    ort_m_full = {**compute_eval_metrics(test_scores, ort_p_full, t_f05, t_fpr05), **compute_high_precision_metrics(test_scores, ort_p_full)}
    ort_m_casc = {**compute_eval_metrics(test_scores, ort_p_casc, t_f05, t_fpr05), **compute_high_precision_metrics(test_scores, ort_p_casc)}
    traps_rep = _eval_traps_v07(engine)

    # Package TRUE <= 2.20 MB Bundle v5 ZIP & Modular ONNX INT8 ZIP!
    zip_v5 = out_dir / f"meguvizcac-{args.version}-bundle-v5-sub2bit.zip"
    v5_files = [exp_info["bundle_v5_mgvz"]["file"], tok_path.name, proto_path.name, lb_path.name, ebt_path.name, "manifest.json"]
    with ZipFile(zip_v5, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for fn in v5_files:
            fp = out_dir / fn
            if fp.is_file():
                zf.write(fp, fn)
    v5_zip_mb = zip_v5.stat().st_size / (1024.0 * 1024.0)

    zip_int8 = out_dir / f"meguvizcac-{args.version}-modular-onnx-int8.zip"
    with ZipFile(zip_int8, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in (exp_info["rung1_onnx"], exp_info["rung2_onnx"], tok_path.name, proto_path.name, lb_path.name, ebt_path.name, "manifest.json"):
            fp = out_dir / fn
            if fp.is_file():
                zf.write(fp, fn)

    metrics: dict[str, Any] = {
        "version": args.version,
        "schema_version": "meguviz.bundle.v5",
        "architecture": "ChronoLoop-M3.5 x PSAC-v9",
        "gpu_name": gpu_name,
        "batch_size_used": batch_size,
        "bge_svd_matryoshka_init": svd_init_rep,
        "gemini_factory_audit": gem_audit,
        "pillar1_denoise": denoise_report,
        "fp16_soup_report": fp16_soup_rep,
        "zero_op_fold_report": fold_rep,
        "qat_soup_report": qat_soup_rep,
        "post_upq_shock_absorber_refit": {"kept": shock_kept, "before": round(pre_shock_sc, 5), "after": round(post_shock_sc, 5)},
        "confounding_surgery": surg_rep,
        "exit_affine_alignment": affine_rep,
        "human_era_probe_auroc": era_probe_auc,
        "fp16_master_eval": {"rung1_d128": fp16_r1_m, "t2": fp16_test_m, "t3": fp16_t3_m},
        "sub2bit_bundle_v5_eval": {
            "rung1_d128": test_r1_m,
            "t1_outer": test_t1_m,
            "t2_outer": test_m,
            "t3_outer": test_t3_m,
            "auroc_delta_vs_fp16": round(float(test_m["auroc"]) - float(fp16_test_m["auroc"]), 5),
            "pr_auc_delta_vs_fp16": round(float(test_m["pr_auc"]) - float(fp16_test_m["pr_auc"]), 5),
        },
        "test_bili_gold": test_m,
        "test_bili_gold_cal_lowfpr": test_cal_lowfpr,
        "test_dsh_gold": dsh_m,
        "test_all_bili_distilled": all_m,
        "test_all_bili_cal_lowfpr": all_cal_lowfpr,
        "probe_u001_u017": prb_m,
        "onnx_modular_int8": {
            "mae_vs_sub2bit": round(float(np.mean(np.abs(test_p - ort_p_full))), 5),
            "single_1thread_ms": round(single_1t_ms, 3),
            "compact_batch32_cascade_1thread_ms": round(b32_casc_ms, 3),
            "compact_batch32_full_1thread_ms": round(b32_full_ms, 3),
            "test_r1_exit_rate": round(float(np.mean(ort_r1_exited)), 4),
            "test_r1_missed_ai_count": int(np.sum(ort_r1_exited & (test_scores >= 70.0))),
            "onnx_full_test_bili_gold": ort_m_full,
            "onnx_cascade_test_bili_gold": ort_m_casc,
            "rung1_bytes": exp_info["rung1_bytes"],
            "rung2_bytes": exp_info["rung2_bytes"],
            "zip_bytes": int(zip_int8.stat().st_size),
        },
        "bundle_v5_total_bytes": int(zip_v5.stat().st_size),
        "bundle_v5_total_mb": round(v5_zip_mb, 4),
        "export_info": exp_info,
        "psac_policy": psac_policy,
        "selection_safe_mondrian_9cell": ss_mondrian,
        "conformal_cal2400": conf_2400,
        "lb_dsm_critic": lb_rep,
        "ebt_critic": ebt_rep,
        "traps": traps_rep,
        "v09_ci_gates": ci_final,
        "elapsed_seconds": round(time.monotonic() - t_start, 1),
    }
    metrics["release_gates"] = check_v09_release_gates(metrics)
    (out_dir / f"metrics-{args.version}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "version": metrics["version"],
                "bundle_v5_total_mb": metrics["bundle_v5_total_mb"],
                "r1_fp32_max_diff": exp_info["r1_fp32_max_diff"],
                "r2_fp32_max_diff": exp_info["r2_fp32_max_diff"],
                "test_bili_gold": {k: test_m[k] for k in ("auroc", "pr_auc", "best_f05", "recall_at_p95")},
                "anytime_auroc": {"r1": test_r1_m["auroc"], "t1": test_t1_m["auroc"], "t2": test_m["auroc"], "t3": test_t3_m["auroc"]},
                "auroc_delta_vs_fp16": metrics["sub2bit_bundle_v5_eval"]["auroc_delta_vs_fp16"],
                "cascade_1t_ms": metrics["onnx_modular_int8"]["compact_batch32_cascade_1thread_ms"],
                "full_1t_ms": metrics["onnx_modular_int8"]["compact_batch32_full_1thread_ms"],
                "test_r1_exit_rate": metrics["onnx_modular_int8"]["test_r1_exit_rate"],
                "test_r1_missed_ai": metrics["onnx_modular_int8"]["test_r1_missed_ai_count"],
                "v09_ci_all_passed": ci_final["all_ci_passed"],
                "release_gates": {
                    "passed": metrics["release_gates"]["passed_count"],
                    "total": metrics["release_gates"]["total_gates"],
                },
                "elapsed_seconds": metrics["elapsed_seconds"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--gateguard-data", type=Path, default=Path("meguviz_cac/data/v05-gateguard-pairs.jsonl"))
    ap.add_argument("--extra-pairs", type=Path, action="append", default=[])
    ap.add_argument("--v08-gemini-gold", type=Path, default=None)
    ap.add_argument("--v08-gemini-pairs", type=Path, default=None)
    ap.add_argument("--teacher-v06-ckpt", type=Path, default=None)
    ap.add_argument("--v06-backbone", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--v07-tokenizer", type=Path, default=None)
    ap.add_argument("--v09-fp16-ckpt", type=Path, default=None, help="Optional resume from Stage 1.5 FP16 ChronoLoop checkpoint")
    ap.add_argument("--intent-cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("./out_v09_chronoloop"))
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--version", default="v0.9.0-r1-chronoloop-b5")
    ap.add_argument("--max-len", type=int, default=MAX_LEN_V07)
    ap.add_argument("--stage1-synth-cap", type=int, default=15000)
    ap.add_argument("--v04-synth-cap", type=int, default=-1)
    ap.add_argument("--stage1-steps", type=int, default=12000)
    ap.add_argument("--refine-steps", type=int, default=2200)
    ap.add_argument("--qat-steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--skip-bge-svd-init", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    train_v09_chronoloop(args)


if __name__ == "__main__":
    main()
