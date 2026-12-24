"""MeguvizCAC-Omni v4.0 Single Source of Truth (L31 SSOT — Hardened by 3x Neon XHigh Red-Team).

Centralizes all immutable Pack-1 Omni-AV architectural presets, streaming causality contracts,
2026 Apache-2.0 teacher specifications (Qwen3-ASR-1.7B AuT 26:25 -> 12.5Hz + FireRedVAD +
SigLIP 2 NaFlex), QConv/MGVZ12 per-C_out codec plans (av_105 / av_112 / av_120 <= 12.0 MiB),
asymmetric jitter-adaptive onset labeling, 3-tier supervision separation, and 4-dim 0/0/0 splits.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. Immutable Pack-1 Budget, Allowlist & Streaming Causality Constants
# ---------------------------------------------------------------------------

V400_ARCH_NAME = "meguviz_cac_omni_v400_scheme_a"
V400_VERSION_TAG = "v4.0.4-OmniPrism-AV"

MAX_AV_PLUGIN_ZIP_MIB = 15.00
MAX_AV_LARDO_TARGET_MIB = 14.95
MAX_AV_RANDOM_WEIGHT_SAFE_MIB = 14.95  # L32 random-weight cap (av_145_w8=14.90 / av_145_w8_p1b=14.93 <= 15.00!)
PACK1_NON_MGVZ_OVERHEAD_MIB = 0.200    # Hard ceiling: 3x .skel.onnx + bind_map + lean manifest_av.json + ZIP hdr

# Unified Opset-17 Forbidden ONNX Ops SSOT (merges v230_prism_hybrid + eval FORB_OPS!)
FORBIDDEN_ONNX_OPS_V400: Tuple[str, ...] = (
    "Tile",
    "Loop",
    "If",
    "NonZero",
    "TopK",
    "Range",
    "Mod",
    "Resize",
    "GridSample",
    "LSTM",
    "GRU",
    "Scan",
)

PACK1_BOOTABLE_FILE_ALLOWLIST_V400: Tuple[str, ...] = (
    "bundle_v12_omni_av.mgvz",
    "v400_vision_fp32.skel.onnx",
    "v400_audio_fp32.skel.onnx",
    "v400_fusion_temporal_fp32.skel.onnx",
    "av_skel_bind_map.json",
    "manifest_av.json",
)

# 50 Hz (20 ms) unified 1D-TMRoPE integer tick grid:
#   GCD(160ms AudioQ, 500ms Prosody, 1000ms Visual) = 20ms -> exact integer pos_ids!
TMROPE_TICK_HZ = 50
TMROPE_MAX_TICKS = 3072  # covers >60s ring-buffer cleanly
AUDIO_MEL_HZ = 100
AUDIO_SUBSAMPLE_STRIDE = 8
AUDIO_FRAME_HZ = 12.5        # 80 ms/frame
AUDIO_QFORMER_CHUNK = 8      # 8 frames = 640 ms -> 4 queries (6.25 Hz, 160 ms/query)
AUDIO_QFORMER_QUERIES = 4
AUDIO_BLOCK_CAUSAL_PAST_CHUNKS = 10  # 10 past chunks (6.4s) + current chunk (0.64s) = 7.04s
CROSS_ATTN_FUTURE_TOL_TICKS = 16     # +320 ms tolerance on 50 Hz grid (0 future-banner leak!)

# Exact MobileNetV4-Conv-S spatial backbone spec (NO dead 1.23M conv_head or 1.28M classifier!)
# Matches timm `mobilenetv4_conv_small` stages 0..4 -> 960 output channels, total stride = 32x.
# Format per block: (kind, out_c, stride, extra_dw_k, mid_dw_k, expand_ratio)
#   kind == "er"  : FusedIB (Conv k x k -> BN -> ReLU -> Conv 1x1 -> BN)
#   kind == "uib" : Universal Inverted Bottleneck (opt ExtraDW -> 1x1 Exp -> opt MidDW -> 1x1 Proj)
#   kind == "cn"  : Conv2d(k x k) -> BN -> ReLU
MNV4_CONV_S_STEM_OUT = 32
MNV4_CONV_S_OUT_CHANNELS = 960
MNV4_CONV_S_STAGES: Tuple[Tuple[Tuple[str, int, int, int, int, float], ...], ...] = (
    # Stage 0: stride 2 -> 1/4 res, 32 channels (FusedIB + 1x1)
    (
        ("cn", 32, 2, 0, 3, 1.0),
        ("cn", 32, 1, 0, 1, 1.0),
    ),
    # Stage 1: stride 2 -> 1/8 res, 64 channels
    (
        ("cn", 96, 2, 0, 3, 1.0),
        ("cn", 64, 1, 0, 1, 1.0),
    ),
    # Stage 2: stride 2 -> 1/16 res, 96 channels (6 UIB blocks)
    (
        ("uib", 96, 2, 5, 5, 3.0),
        ("uib", 96, 1, 0, 3, 2.0),
        ("uib", 96, 1, 0, 3, 2.0),
        ("uib", 96, 1, 0, 3, 2.0),
        ("uib", 96, 1, 0, 3, 2.0),
        ("uib", 96, 1, 3, 0, 4.0),
    ),
    # Stage 3: stride 2 -> 1/32 res, 128 channels (6 UIB blocks)
    (
        ("uib", 128, 2, 3, 3, 6.0),
        ("uib", 128, 1, 5, 5, 4.0),
        ("uib", 128, 1, 0, 5, 4.0),
        ("uib", 128, 1, 0, 5, 3.0),
        ("uib", 128, 1, 0, 3, 4.0),
        ("uib", 128, 1, 0, 3, 4.0),
    ),
    # Stage 4: stride 1 -> 1/32 res, 960 channels (final spatial expansion conv 1x1, NO 1280 conv_head!)
    (
        ("cn", 960, 1, 0, 1, 1.0),
    ),
)

V400_OMNI_ARCH: Dict[str, Any] = {
    "arch_name": V400_ARCH_NAME,
    "dim": 256,
    # Audio branch (100Hz 80-Mel -> 12.5Hz causal subsampler -> 8L-256 -> 6.25Hz Q-Former)
    "n_mels": 80,
    "audio_n_layers": 8,
    "audio_n_heads": 4,
    "audio_n_kv_heads": 4,
    "audio_ffn_dim": 768,
    "audio_sc_dim": 128,         # Locked 128 (saves 0.75 MiB vs 256; proven in v3.2.0!)
    "audio_conv_k": 7,
    "audio_block_chunk": AUDIO_QFORMER_CHUNK,
    "audio_past_chunks": AUDIO_BLOCK_CAUSAL_PAST_CHUNKS,
    "audio_qformer_layers": 1,   # Locked 1L (saves 0.44 MiB vs 2L)
    "audio_qformer_queries": AUDIO_QFORMER_QUERIES,
    "audio_qformer_ffn": 512,
    "vad_classes": 3,            # (speech, singing, music) distilled from FireRedVAD
    "vad_hidden": 32,            # 8.6K params = 17.2 KiB FP16
    # Vision branch (MobileNetV4-Conv-S spatial-only -> 960 -> 256 -> Static4QuerySpatialPool)
    "vision_out_dim": 256,
    "vision_n_queries": 4,       # [global, product_center, subtitle_banner, corner_badge]
    "vision_pool_heads": 4,
    "vision_pool_ffn": 512,
    "vision_tiers": ((160, 90), (256, 144)),  # Tier-V0 (cruise), Tier-V1 (16:9 sharp text)
    # Prosody branch (0.5s frame acoustics + 3-way VAD summary -> 256)
    "prosody_in_dim": 8,         # [rms, zcr, pitch_proxy, flatness, d_rms, p_speech, p_sing, p_music]
    "prosody_hidden": 64,
    # Scheme A Option-A Preload-Lookahead Multimodal Fusion (4L-256 + 2L Content-FiLM Cross-Attn @ L1/L3)
    "fusion_n_layers": 4,
    "fusion_n_heads": 4,
    "fusion_n_kv_heads": 2,      # GQA 4:2, hd=64
    "fusion_ffn_dim": 512,
    "fusion_cross_layers": (1, 3),
    "fusion_cross_tol_ticks": CROSS_ATTN_FUTURE_TOL_TICKS,
    "fusion_pros_tol_ticks": 0,          # Strict 0ms future tol in live mode (lookahead_ticks=0)
    "fusion_pros_lookback_ticks": 500,   # 10.0s prosody lookback (<=20 tokens -> stops 6x visual key starvation!)
    "fusion_vis_lookback_ticks": 1000,   # v4.0.2: 20.0s bounded visual lookback (kills 58s stale-frame dilution!)
    "fusion_self_lookback_ticks": 1000,  # v4.0.2: 20.0s bounded audio-self lookback
    "fusion_lookahead_ticks": 600,       # v4.0.2 VOD default: +12.0s bounded lookahead (0 = strict live causal!)
    "fusion_rope_theta": 100.0,          # Seconds-scaled RoPE (`theta=100 / 50Hz` -> 0 phase aliasing at 3.5-6s!)
    "use_film_gate": True,               # v4.0.2: content-dependent multiplicative FiLM veto gate in L1/L3
    # Temporal Boundary Head (1Hz, 60s Ring-Buffer, Full-60s Bidir VOD / 0s Live + Core-Anchored bwd_xattn!)
    "temporal_n_layers": 2,
    "temporal_n_heads": 4,
    "temporal_n_kv_heads": 2,
    "temporal_ffn_dim": 512,
    "temporal_max_sec": 60,
    "temporal_rope_theta": 100.0,        # v4.0.2 fix (was 10000.0 -> dead DC on 60s grid!)
    "temporal_lookahead_sec": 60,        # v4.0.2 VOD default: full-60s bidirectional (0 = strict live causal!)
    "temporal_conv_k": 5,                # v4.0.2: gated bidirectional DW-Sep Conv1d(k=5)
    "temporal_sc_dim": 128,
    "temporal_bwd_max_sec": 20,          # v4.0.2: 1L Core-Anchored Backward Cross-Attention horizon (1..20s)
    "use_bwd_xattn": True,               # 1-flag switch for D2b vs D2a ablation
    "use_va_arbiter": True,              # Local 1Hz V/A auxiliary head + 5->16->1 calibrated residual arbiter
    # v4.0.4-FINAL Partial Multimodal Loop (1Hz Temporal ONLY; Pack-0 text stays strictly non-Loop!)
    "temporal_loop_k": 1,                # 1 = Arm A (baseline K=1); 2 = Arm B1 (P1a) / Arm B2 (P1b)
    "temporal_use_p1b_requery": False,   # True = Arm B2 no-FiLM64 cross-modal re-query (+197K W8)
    "temporal_loop_gate_init": -3.0,     # FP16-exact g_k=-3.0 -> alpha_0=0.0237 (NO clamp_[0,4]!)
    "causal_agc_target_rms": 0.125,      # -18 dBFS target RMS (train == eval == browser JS parity!)
    # RoPE theta (Audio branch 50Hz ticks; Temporal uses `temporal_rope_theta=100.0`)
    "rope_theta": 10000.0,
    "tmrope_tick_hz": TMROPE_TICK_HZ,
}

# ---------------------------------------------------------------------------
# 2. 2026 Apache-2.0 Teacher Contracts (0 Deployed Bytes!)
# ---------------------------------------------------------------------------

V400_TEACHER_SPEC: Dict[str, Any] = {
    "audio_semantic": {
        "repo_id": "Qwen/Qwen3-ASR-1.7B-hf",
        "license": "Apache-2.0",
        "native_chunk_mel": 100,         # 1.0s chunks at 100 Hz
        "native_chunk_tokens": 13,       # ceil(100/8) = 13.0 Hz (26:25 vs 12.5 Hz!)
        "post_proj_dim": 2048,
        "pca_dim": 512,                  # Variance-preserving (NON-whitened!) orthonormal PCA
        "storage": "nvme_mmap_int8_per_channel",  # ~9.2 GB for 400h; NEVER /dev/shm!
    },
    "audio_vad": {
        "repo_id": "FireRedTeam/FireRedVAD",
        "license": "Apache-2.0",
        "params_m": 0.6,
        "classes": ("speech", "singing", "music"),
        "storage": "nvme_mmap_uint8_3ch",  # ~54 MB for 400h
    },
    "vision_dense": {
        "repo_id": "google/siglip2-so400m-patch16-naflex",  # Verified patch16 NaFlex ID!
        "fallback_repo_id": "google/siglip2-base-patch16-naflex",
        "license": "Apache-2.0",
        "max_num_patches": 256,          # 12x21 native 16:9 grid
        "execution": "online_frozen_bf16",  # 0 GB cache; exact alignment with live augs!
        "regions": ("global", "center", "subtitle_bottom_25pct", "top_corners"),
    },
}

# ---------------------------------------------------------------------------
# 3. Sequential PRO 6000 Blackwell Wave Schedule & Guardrail Config
# ---------------------------------------------------------------------------

V400_WAVE_CONFIG: Dict[str, Any] = {
    "precision": "bf16",                 # Pure BF16 ONLY (NO dynamic FP8 at D=256; NO FP8+STE-QAT!)
    "concurrent_wave1": False,           # HARD NO-GO on dual-process Wave 1!
    "wave1a_audio": {
        "target_hours": 400,
        "batch_tokens_cap": 24576,
        "epochs": 25,
        "lr": 1.2e-3,
        "loss_weights": {"cos_l1": 1.0, "infonce_1s": 0.25, "vad_bce": 0.40},
        "delete_teacher_cache_on_gate_pass": True,
    },
    "wave1b_vision": {
        "epochs": 4,
        "lr": 6.0e-4,
        "res_mix": {"160x90": 0.60, "256x144": 0.40},
        "bn_recal_batches": 100,
        "fuse_bn_before_wave2": True,    # Mandatory L8 algebraic BN fold!
        "bn_fold_max_diff": 1e-5,
    },
    "wave2_e2e": {
        "warm_steps": 250,
        "main_steps": 1750,              # v4.0.3: Total 2,000 steps @ bs=64 = 128.0k views (~8.87 ep on ~14.4k post-MCN live train!)
        "qat_steps": 400,                # v4.0.3: 400 steps @ bs=64 = 25.6k views (~1.77 ep)
        "lr_main": 2.0e-4,               # v4.0.3: sqrt(2) conservative scale for bs=64 on A100 80G
        "qat_lr": 6.5e-5,                # Q5 SSOT (was hardcoded 5e-5 in train_v400_omni.py!)
        "qat_eta_min": 6.5e-6,
        "qat_bank_cap": 3072,
        "qat_warm_pauc_batches": 8,
        "qat_live_prob": 0.12,           # v4.0.3: 12% strict-causal (0,0) noise-free QAT batches (fixes live_0_0 FPR!)
        "weight_decay": 2.0e-2,          # Stronger regularization on fresh Fusion/Temporal matrices
        "mnv4_folded_lr_mult": 0.10,     # Protects BN-folded 15-layer CNN from activation drift (wd=0 + L2-SP only!)
        "mnv4_l2sp_weight": 5e-5,
        "audio_pretrained_warm_mult": 0.05,
        "audio_pretrained_target_mult": 0.35,
        "audio_freeze_steps": 150,       # Unfreeze early so Audio adapts smoothly to Causal AGC + real BGM aug!
        "audio_ramp_end_step": 450,
        "min_save_step": 800,            # L3 guard
        "ema_reset_step": 800,           # v4.0.3: reset EMA after warmup/unfreeze ramp (never dilute w/ cold step-0!)
        "snapshot_steps": (850, 1050, 1250, 1450, 1650, 1800, 1900),
        "l28_canary_steps": (500, 1000, 1500),
        "pauc_bank_cap": 6144,           # Video-peak-only verified clean-neg scalar bank (excludes INTRA_UP_NEG & SELFPROMO!)
        "pauc_top_q": 0.05,              # v4.0.3: matches 5% FPR target, eliminates tau=7.83 single-outlier war!
        "pauc_push_start_step": 150,
        "pauc_active_step": 210,
        "pauc_min_fill": 512,
        "pauc_margin": 1.2,
        "pauc_neg_margin": 0.6,
        "pauc_tau_clamp": (-4.0, 6.5),   # v4.0.3: aligns with label_smoothing=0.01 (pos=+5.30, tau+margin<=7.7<z_hinge=8.0!)
        "pauc_weight": 0.12,             # v4.0.3: Q5 SSOT (was hardcoded 0.20 overpowering loss_core 2x!)
        "qat_pauc_weight": 0.10,         # v4.0.3: Q5 SSOT
        "z_hinge_bound": 8.0,            # Above tau/body plateau + normalized by m1.sum()!
        "z_loss_hinge_weight": 2e-3,
        "z_loss_l2_weight": 1e-4,
        "label_smoothing": 0.01,         # v4.0.3: pos=+5.30, neg=-4.60 (eliminates tau=7.83 vs ls=0.02 +4.60 conflict!)
        "modality_dropout": {"vis_drop": 0.10, "aud_drop": 0.15, "prosody_drop": 0.10},
        "vis_aux_weight": 0.20,
        "va_1hz_aux_weight": 0.15,       # Supervises local vis_1hz & aud_1hz heads on core_y
        "core_loss_weight": 0.80,        # Unambiguous interior ad body supervision
        "dice_loss_weight": 0.40,        # Segment Soft-Dice (kills body collapse -> Event-F1!)
        "asym_start_weight": 0.15,       # Early-cut brake STRICTLY outside promo_w=0 ignore zone (v4.0.3 fixed!)
        "dt_end_weight": 0.20,           # Sub-second end offset SmoothL1 (e_jit<=0.8s)
        "onset_pauc_weight": 0.0,        # Disabled (drove v4.0.1 front-spike / body-collapse!)
        "onset_pauc_margin": 0.5,
        "s_jit_onset_max": 2.0,
        "s_jit_high_ignore": 4.0,
        "s_jit_soft_start_max": 7.0,     # Rescues 52.2% of n_agree=6 soft-segue ads!
        "max_vis_frames": 24,            # Dense onset frames (+6ms CPU, 0 B weights)
        "vod_full_prob": 0.76,           # v4.0.3: 76% full-60s bidir / 12% 15s-seek right-trunc / 12% strict causal live!
        "vod_seek15_prob": 0.12,
        "intra_up_neg_prob": 0.22,       # Tier-1 disjoint clean same-UP crop
        "hn4_center_prob": 0.75,         # Targeted crop around HN4 interaction/selfpromo segment
        "hn4_selfpromo_neg_weight": 0.75,# v4.0.3: window-level only when crop hits selfpromo (up from 0.60 w/ 5.1x HN4!)
        "sampler_base_ratios": {"clean": 9.0, "hn": 8.0, "tier1": 14.0, "tier23": 1.0},  # Exact ints @ bs=32 & bs=64!
        "up_sqrt_weighting": True,       # v4.0.3: gentle 1/sqrt(n_up_bucket) without-replacement dampening (L8-safe!)
        "prosody_fit_videos": 512,       # Seeded random 512 train_vid (replaces biased range(256)!)
        "qat_sam_2d4d_only": True,       # Never perturb 1D norms/gates/biases/emb/DW in QAT SAM!
    },
    # v4.0.4-FINAL Locked Warm-Start Post-Training Config (4x Helium XHigh Red-Team P0-1..P0-10 hardened!)
    "wave2_posttrain_v404": {
        "warm_steps": 150,
        "main_steps": 1450,              # Total 1,600 steps @ bs=64 (~6.45 ep HN < v4.0.3 7.17 ep!)
        "qat_steps": 500,                # Guarded W8 QAT anchored to current arm post-Soup master
        "lr_main": 6.0e-5,               # 6e-5 -> 3e-6 cosine
        "lr_min_ratio": 0.05,
        "loop_gate_lr_mult": 30.0,       # P0-1: 1.8e-3 -> 9e-5 (wd=0, L2-SP=0) so Loop wakes up!
        "req_lr_mult": 5.0,              # P0-1: 3.0e-4 on P1b req_* (wd=0.01 mats, 0 norms/mod, L2-SP=0)
        "qat_lr": 2.0e-5,
        "qat_eta_min": 2.0e-6,
        "qat_l2sp_weight": 1.0e-4,       # P0-6: QAT anchored to current arm post-Soup master
        "qat_task_weight": 0.35,
        "qat_kd_weight": 0.65,
        "qat_eval_interval": 100,        # Copy-deepcopy roundtrip eval every 100 QAT steps!
        "qat_bank_cap": 3072,
        "qat_warm_pauc_batches": 8,
        "qat_live_prob": 0.25,           # P0-6: 25% Live (0,0) batches in QAT
        "qat_pauc_weight": 0.10,
        "weight_decay": 1.0e-2,          # Non-anchored matrices only; anchored matrices get wd=0.0!
        "mnv4_folded_lr_mult": 0.10,
        "mnv4_l2sp_weight": 5.0e-5,      # P0-6: split MNv4 anchor (5e-5) + Audio/Fusion/Temporal anchor (1.5e-5, wd=0)
        "af_l2sp_weight": 1.5e-5,
        "audio_pretrained_warm_mult": 0.05,
        "audio_pretrained_target_mult": 0.35,
        "audio_freeze_steps": 75,
        "audio_ramp_end_step": 250,
        "min_save_step": 400,
        "ema_reset_step": 150,           # P0-6: early step-150 EMA reset (not 800!)
        "ema_prefer_tol": 0.001,         # P0-6: prefer EMA/Soup within 0.001 of single noisy step
        "snapshot_steps": (550, 750, 950, 1150, 1300, 1450, 1550),
        "l28_canary_steps": (300, 600, 900, 1200, 1500),
        "ckpt_interval": 350,            # P0-10: atomic resumable Drive checkpoint every 350 steps
        "pauc_bank_cap": 6144,
        "pauc_top_q": 0.05,
        "pauc_push_start_step": 100,
        "pauc_active_step": 160,
        "pauc_min_fill": 512,
        "pauc_margin": 1.2,
        "pauc_neg_margin": 0.6,
        "pauc_tau_clamp": (-4.0, 6.5),
        "pauc_weight": 0.12,
        "z_hinge_bound": 8.0,
        "z_loss_hinge_weight": 2e-3,
        "z_loss_l2_weight": 1e-4,
        "label_smoothing": 0.01,
        "intra_up_ls_eps": 0.05,         # P0-4: per-sample label smoothing for INTRA_UP_NEG
        "intra_up_neg_prob": 0.22,       # P0-4: in-place replacement (NEVER stack!)
        "intra_up_neg_frame_weight": 0.55,
        "intra_up_teacher_p_core_thr": 0.92,
        "intra_up_teacher_min_run_s": 10,
        "long_seg_interior_crop_prob": 0.25,  # P0-4: interior/ed0 crops for >=55s sponsors
        "long_seg_min_dur_s": 55.0,
        "modality_dropout": {"vis_drop": 0.10, "aud_drop": 0.18, "prosody_drop": 0.10},
        "vis_aux_weight": 0.20,
        "va_1hz_aux_weight": 0.15,
        "core_loss_weight": 0.80,
        "dice_loss_weight": 0.50,        # P0-7: per-sample Soft-Dice (valid_d >= 3.0, scaled len/10)
        "asym_start_weight": 0.20,       # P0-7: capped <= 0.20 (+ 0.5x soft-segue brake)
        "dt_end_weight": 0.20,
        "bwd_hit_weight": 0.05,          # P0-3: leak-free FP32 aux matmul on future_core_y_mask
        "vod_live_kd_weight": 0.20,      # P0-5: 1x A/V VOD->Live promo+core KD (no end KD, skip seek15, mask >=48s & [st-1,st+2])
        "v0_v1_cons_weight": 0.10,       # P0-5: GPU F.interpolate V1->V0 consistency (no_grad)
        "v0_v1_cons_prob": 0.44,
        "hn4_sp_aux_weight": 0.08,       # P0-7: zero-sync bounded softplus(lc_max - 1.0)
        "hn4_sp_aux_margin": 1.0,
        "loop_deep_sup_weights": (0.35, 0.65),
        "loop_stage_b_start_frac": 0.70,
        "loop_stage_b_kl_weight": 0.12,
        "onset_pauc_weight": 0.0,
        "onset_pauc_margin": 0.5,
        "s_jit_onset_max": 2.0,
        "s_jit_high_ignore": 4.0,
        "s_jit_soft_start_max": 7.0,
        "max_vis_frames": 24,
        "vod_full_prob": 0.60,           # 60% VOD full / 10% seek15 / 30% Live (0,0)
        "vod_seek15_prob": 0.10,
        "v0_prob": 0.55,                 # 55% V0 / 45% V1
        "hn4_center_prob": 0.75,
        "hn4_selfpromo_neg_weight": 0.90,
        "sampler_base_ratios": {"clean": 8.0, "hn": 9.0, "tier1": 14.0, "tier23": 1.0},  # 16/18/28/2 @ bs=64
        "up_sqrt_weighting": True,
        "prefetch_factor": 2,            # P0-10: saves ~8.6 GiB host RAM
        "qat_sam_2d4d_only": True,
    },
}

V400_SPLIT_CONTRACT: Dict[str, Any] = {
    "max_videos_per_up_mid": 4,
    "min_unseen_brand_ratio": 0.30,
    "min_modern_2025_2026_ratio": 0.25,
    "mcn_transcript_13gram_jaccard_purge": 0.25,
    "mcn_audio_chroma_cos_purge": 0.85,
    "target_unique_ups": {
        "cal_fit": {"pos": 250, "neg": 250},
        "cal_cert": {"pos": 250, "neg": 350},
        "cac_video_bench": {"pos": 300, "neg": 400},
    },
    "vps_safe_disk_cap_gb": {
        "sv": 32.0,
        "sv-cn2": 26.0,
        "la": 10.5,
        "gc": 6.5,
    },
    "excluded_vps": ("sv-isp3t",),
}

# 3-Tier Supervision Codes (prevents danmaku-lag / stealth-sponsor negative poisoning)
TIER0_CLEAN_HN = 0      # Verified clean/HN (BSB-207k filtered): full 1Hz negative
TIER1_BSB_GOLD = 1      # BSB_GOLD_CROSS_VERIFIED / CONSENSUS: full asymmetric 1Hz + start/end
TIER2_DM_DOUBLE = 2     # SPONSOR_DOUBLE_LOCKED / DM_STRONG: window MIL + coarse end only (NO start!)
TIER3_PINNED_MIL = 3    # SPONSOR_PINNED_STEALTH / FULL_SPONSOR: video-level MIL positive ONLY!


# ---------------------------------------------------------------------------
# 4. Exact Analytic Alignment: Qwen3-ASR AuT (13.0 Hz / 100-Mel Chunks) -> 12.5 Hz
# ---------------------------------------------------------------------------

def align_qwen3_aut_13hz_to_12p5hz(
    h_aut: torch.Tensor,
    n_mel_frames: int,
) -> torch.Tensor:
    """Zero-drift analytic resampling of Qwen3-ASR AuT output (13 tok/100 Mel) onto exact 12.5 Hz.

    Because Qwen3-ASR splits 100 Hz Mel into 100-frame chunks with 13 tokens/chunk (`ceil(100/8)=13`),
    the LCM with our 8-Mel-stride (12.5 Hz) causal student is 2.0s (200 Mel = 26 AuT <-> 25 Student).
    Every student frame j sits at Mel index m = 8*j:
      - chunk b = m // 100, offset r = m % 100 in {0, 4, 8, ..., 96}
      - even b (r % 8 == 0): exact AuT index b*13 + (r // 8)
      - odd  b (r % 8 == 4): exact midpoint 0.5 * (AuT[b*13 + r//8] + AuT[b*13 + r//8 + 1])

    Args:
        h_aut: `[T_aut, D]` or `[B, T_aut, D]` teacher hidden states.
        n_mel_frames: original 100 Hz Mel frame count (T_student = ceil(n_mel_frames / 8)).
    Notes:
        Verified 0/6004 length mismatches vs `transformers` `Qwen3ASR._get_feat_extract_output_lengths`.
        For a trailing partial odd chunk (`r % 8 == 4` at the final token), `idx1` clamps to `t_aut - 1`
        (<= 40 ms edge clamp, unavoidable without future padding).
    Returns:
        Resampled tensor of shape `[T_student, D]` or `[B, T_student, D]`.
    """
    t_student = int(math.ceil(max(1, int(n_mel_frames)) / float(AUDIO_SUBSAMPLE_STRIDE)))
    squeeze_b = h_aut.ndim == 2
    x = h_aut.unsqueeze(0) if squeeze_b else h_aut
    t_aut = int(x.shape[1])
    assert t_aut >= 1, "Empty Qwen3-ASR AuT tensor"

    m = torch.arange(t_student, device=x.device, dtype=torch.long) * AUDIO_SUBSAMPLE_STRIDE
    b = m // 100
    r = m % 100
    idx0 = (b * 13 + (r // 8)).clamp(0, t_aut - 1)
    idx1 = (b * 13 + (r // 8) + ((r % 8) > 0).long()).clamp(0, t_aut - 1)
    w1 = ((r % 8).float() / 8.0).view(1, t_student, 1).to(dtype=x.dtype)
    out = x[:, idx0, :] * (1.0 - w1) + x[:, idx1, :] * w1
    return out.squeeze(0) if squeeze_b else out


# ---------------------------------------------------------------------------
# 5. Asymmetric Jitter-Adaptive Onset Labeling (<2s Detection + BSB Jitter)
# ---------------------------------------------------------------------------

def build_asymmetric_onset_targets(
    win_start_sec: float,
    win_len_sec: int,
    segments: Sequence[Tuple[float, float, float, float]],
    supervision_tier: int = TIER1_BSB_GOLD,
    neg_frame_weight: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Build 1 Hz v4.0.2 targets `[promo_y/w, core_y/w, start_y/w, end_y/w, dt_end_y/w]` for a 60s window.

    v4.0.2 Preload-Bidirectional & Core-Anchor Upgrades:
      - Adds unambiguous `core_y/core_w` (ignores `[st-3, core_lo)` segue zone; natively ingests Tier-2!).
      - Fixes `s_jit x n_agree` confound: symmetric ignore around high `s_jit`, keeps `4 < s_jit <= 7s`
        with soft `start_w = 0.25` (stops deleting 52.2% of `n_agree=6` soft-segue ads!).
      - Replaces causal `onset_w=2.5` spike with balanced `onset_w=1.25` + early-cut brake `1.25` (`s_jit<=1.0`).
      - Adds sub-second `dt_end_y/dt_end_w` (`[-0.5, +0.5]`) on sharp Tier-1 ends (`e_jit <= 0.8s`).
    """
    T = int(win_len_sec)
    win_end_sec = float(win_start_sec) + float(T)
    nw = float(neg_frame_weight)
    promo_y = np.zeros((T,), dtype=np.float32)
    promo_w = np.full((T,), nw, dtype=np.float32)
    core_y = np.zeros((T,), dtype=np.float32)
    core_w = np.full((T,), nw, dtype=np.float32)
    start_y = np.zeros((T,), dtype=np.float32)
    start_w = np.zeros((T,), dtype=np.float32)
    end_y = np.zeros((T,), dtype=np.float32)
    end_w = np.zeros((T,), dtype=np.float32)
    dt_end_y = np.zeros((T,), dtype=np.float32)
    dt_end_w = np.zeros((T,), dtype=np.float32)

    if supervision_tier == TIER0_CLEAN_HN:
        start_w[:] = nw
        end_w[:] = nw
        return {
            "promo_y": promo_y,
            "promo_w": promo_w,
            "core_y": core_y,
            "core_w": core_w,
            "start_y": start_y,
            "start_w": start_w,
            "end_y": end_y,
            "end_w": end_w,
            "dt_end_y": dt_end_y,
            "dt_end_w": dt_end_w,
            "video_mil_y": np.float32(0.0),
            "use_frame_loss": np.float32(1.0),
        }

    if supervision_tier == TIER3_PINNED_MIL:
        promo_w[:] = 0.0
        core_w[:] = 0.0
        return {
            "promo_y": promo_y,
            "promo_w": promo_w,
            "core_y": core_y,
            "core_w": core_w,
            "start_y": start_y,
            "start_w": start_w,
            "end_y": end_y,
            "end_w": end_w,
            "dt_end_y": dt_end_y,
            "dt_end_w": dt_end_w,
            "video_mil_y": np.float32(1.0),
            "use_frame_loss": np.float32(0.0),
        }

    valid_segs = [
        (float(st), float(ed), max(0.5, float(sj)), max(0.5, float(ej)))
        for (st, ed, sj, ej) in segments
        if float(ed) > float(st) + 1.0
    ]
    if supervision_tier == TIER2_DM_DOUBLE and not valid_segs:
        promo_w[:] = 0.0
        core_w[:] = 0.0
        return {
            "promo_y": promo_y,
            "promo_w": promo_w,
            "core_y": core_y,
            "core_w": core_w,
            "start_y": start_y,
            "start_w": start_w,
            "end_y": end_y,
            "end_w": end_w,
            "dt_end_y": dt_end_y,
            "dt_end_w": dt_end_w,
            "video_mil_y": np.float32(1.0),
            "use_frame_loss": np.float32(0.0),
        }

    t_grid = float(win_start_sec) + np.arange(T, dtype=np.float32) + 0.5  # bin centers
    has_seg_in_win = False
    best_start_w = 0.0
    has_end_in_win = False

    pos_mask = np.zeros((T,), dtype=bool)
    ig_mask = np.zeros((T,), dtype=bool)
    pos_w = np.zeros((T,), dtype=np.float32)
    neg_boost_w = np.full((T,), nw, dtype=np.float32)

    c_pos_mask = np.zeros((T,), dtype=bool)
    c_ig_mask = np.zeros((T,), dtype=bool)
    c_pos_w = np.zeros((T,), dtype=np.float32)

    for (st, ed, s_jit, e_jit) in valid_segs:
        seg_dur = ed - st
        if supervision_tier == TIER2_DM_DOUBLE:
            sigma_e = max(1.5, 0.5 * e_jit)
            pre_margin = 10.0
            post_margin = max(3.0, 3.0 * sigma_e)
        else:
            sigma_s = max(1.0, min(3.0, 0.6 * s_jit))
            sigma_e = max(0.8, min(1.5, 0.5 * e_jit))
            pre_pad = max(2.5, 0.75 * s_jit) if s_jit <= 2.0 else min(6.0, 0.6 * s_jit)
            post_pad = max(1.5, 0.5 * e_jit)
            pre_margin = max(12.0, pre_pad, 3.0 * sigma_s)
            post_margin = max(post_pad, 3.0 * sigma_e)

        if ed + post_margin < win_start_sec or st - pre_margin > win_end_sec:
            continue

        if st < win_end_sec and ed > win_start_sec:
            has_seg_in_win = True

        if supervision_tier == TIER2_DM_DOUBLE:
            # Danmaku lags 3-15s -> strong core supervision (`w=0.85`), milder promo (`w=0.50`), no start loss!
            pre_ig = (t_grid >= st - 10.0) & (t_grid < st + 10.0)
            core = (t_grid >= st + 10.0) & (t_grid < ed - 1.5)
            post_ig = (t_grid >= ed - 1.5) & (t_grid <= ed + 3.0)
            ig_mask |= (pre_ig | post_ig)
            c_ig_mask |= (pre_ig | post_ig)
            if np.any(core):
                pos_mask |= core
                promo_y[core] = 1.0
                pos_w[core] = np.maximum(pos_w[core], 0.50)
                c_pos_mask |= core
                core_y[core] = 1.0
                c_pos_w[core] = np.maximum(c_pos_w[core], 0.85)
            if win_start_sec <= ed < win_end_sec:
                has_end_in_win = True
                g_end = np.exp(-0.5 * ((t_grid - ed) / sigma_e) ** 2)
                end_y = np.maximum(end_y, np.where(np.abs(t_grid - ed) <= 3.0 * sigma_e, g_end, 0.0))
                e_bin = int(np.clip(np.argmin(np.abs(t_grid - (ed + 1e-4))), 0, T - 1))
                end_y[e_bin] = 1.0
            continue

        # TIER1_BSB_GOLD (v4.0.2 Preload-Bidirectional):
        # 1) Promo target: balanced flat plateau + symmetric high-jitter ignore + gentle early-cut brake
        if s_jit <= 2.0:
            ig_lo = st - max(2.5, 0.75 * s_jit)
            pre_ig = (t_grid >= ig_lo) & (t_grid < st)
            if s_jit <= 1.0:
                brake = (t_grid >= st - 12.0) & (t_grid < ig_lo)
                neg_boost_w[brake] = np.maximum(neg_boost_w[brake], 1.25)
            onset_hi = min(st + 2.5, ed - 0.5)
            onset_zone = (t_grid >= st) & (t_grid <= onset_hi)
            body_zone = (t_grid > onset_hi) & (t_grid < ed - 1.0)
            post_ig = (t_grid >= max(onset_hi, ed - 1.0)) & (t_grid <= ed + post_pad)
            onset_w = 1.25
        elif s_jit <= 4.0:
            pre_ig = (t_grid >= st - 0.6 * s_jit) & (t_grid < st + 0.4 * s_jit)
            onset_zone = np.zeros((T,), dtype=bool)
            ambig_hi = min(st + 0.4 * s_jit, ed - 1.5)
            body_zone = (t_grid >= ambig_hi) & (t_grid < ed - 1.0)
            post_ig = (t_grid >= max(ambig_hi, ed - 1.0)) & (t_grid <= ed + post_pad)
            onset_w = 1.0
        else:
            # High-jitter soft-segue (`s_jit > 4.0`): symmetric ignore window (NO hard negative at st-3s!)
            ig_lo = st - min(6.0, 0.6 * s_jit)
            ambig_hi = min(st + min(0.6 * s_jit, 0.30 * seg_dur), ed - 1.5)
            pre_ig = (t_grid >= ig_lo) & (t_grid < ambig_hi)
            onset_zone = np.zeros((T,), dtype=bool)
            body_zone = (t_grid >= ambig_hi) & (t_grid < ed - 1.0)
            post_ig = (t_grid >= max(ambig_hi, ed - 1.0)) & (t_grid <= ed + post_pad)
            onset_w = 1.0

        ig_mask |= (pre_ig | post_ig)
        if np.any(onset_zone):
            pos_mask |= onset_zone
            promo_y[onset_zone] = 1.0
            pos_w[onset_zone] = np.maximum(pos_w[onset_zone], onset_w)
        if np.any(body_zone):
            pos_mask |= body_zone
            promo_y[body_zone] = 1.0
            pos_w[body_zone] = np.maximum(pos_w[body_zone], 1.0)

        # 2) Unambiguous Ad-Core target (`core_y/w`): ignores segue zone `[st-3..core_lo)` completely!
        core_lo = min(st + max(6.0, 1.5 * s_jit), st + 0.35 * seg_dur)
        core_hi = max(core_lo + 1.0, ed - max(1.5, 0.5 * e_jit))
        c_pre_ig = (t_grid >= st - max(3.0, 0.75 * s_jit)) & (t_grid < core_lo)
        c_zone = (t_grid >= core_lo) & (t_grid < core_hi)
        c_post_ig = (t_grid >= core_hi) & (t_grid <= ed + max(2.0, 0.75 * e_jit))
        c_ig_mask |= (c_pre_ig | c_post_ig)
        if np.any(c_zone):
            c_pos_mask |= c_zone
            core_y[c_zone] = 1.0
            c_pos_w[c_zone] = np.maximum(c_pos_w[c_zone], 1.0)

        # 3) Start boundary Gaussian (rescuing `4 < s_jit <= 7.0` soft-segue ads at soft weight 0.25!)
        if win_start_sec <= st < win_end_sec and s_jit <= 7.0:
            sw_cur = 1.0 if s_jit <= 2.0 else (0.5 if s_jit <= 4.0 else 0.25)
            best_start_w = max(best_start_w, sw_cur)
            g_st = np.exp(-0.5 * ((t_grid - st) / sigma_s) ** 2)
            start_y = np.maximum(start_y, np.where(np.abs(t_grid - st) <= 3.0 * sigma_s, g_st, 0.0))
            s_bin = int(np.clip(np.argmin(np.abs(t_grid - (st + 1e-4))), 0, T - 1))
            start_y[s_bin] = 1.0

        # 4) End boundary Gaussian + sub-second `dt_end` regression for crisp ends (`e_jit <= 0.8s`)
        if win_start_sec <= ed < win_end_sec:
            has_end_in_win = True
            g_ed = np.exp(-0.5 * ((t_grid - ed) / sigma_e) ** 2)
            end_y = np.maximum(end_y, np.where(np.abs(t_grid - ed) <= 3.0 * sigma_e, g_ed, 0.0))
            e_bin = int(np.clip(np.argmin(np.abs(t_grid - (ed + 1e-4))), 0, T - 1))
            end_y[e_bin] = 1.0
            if e_jit <= 0.8:
                bin_center = float(win_start_sec) + float(e_bin) + 0.5
                dt_end_y[e_bin] = float(np.clip(ed - bin_center, -0.5, 0.5))
                dt_end_w[e_bin] = 1.0

    # Apply accumulated ignore and positive weights cleanly
    promo_w[:] = neg_boost_w
    promo_w[ig_mask & (~pos_mask)] = 0.0
    promo_w[pos_mask] = pos_w[pos_mask]

    core_w[c_ig_mask & (~c_pos_mask)] = 0.0
    core_w[c_pos_mask] = c_pos_w[c_pos_mask]

    if supervision_tier == TIER2_DM_DOUBLE:
        if has_end_in_win:
            end_w[:] = 0.5
    else:
        # v4.0.4 P0-7: Clean-gap negative boundary suppression for truncated/interior crops (`>=5s` outside ALL `[st-ig, ed+ig]` incl. s_jit>7.0!)
        near_any_seg = np.zeros((T,), dtype=bool)
        for (st_a, ed_a, sj_a, ej_a) in valid_segs:
            pre_a = max(2.5, 0.75 * sj_a) if sj_a <= 2.0 else min(6.0, 0.6 * sj_a)
            post_a = max(1.5, 0.5 * ej_a)
            near_any_seg |= (t_grid >= (st_a - pre_a - 5.0)) & (t_grid <= (ed_a + post_a + 5.0))

        if best_start_w > 0.0:
            start_w[:] = best_start_w
        elif not has_seg_in_win:
            start_w[:] = nw
        else:
            start_w[~near_any_seg] = 0.5 * nw

        if has_end_in_win:
            end_w[:] = 1.0
        elif not has_seg_in_win:
            end_w[:] = nw
        else:
            end_w[~near_any_seg] = 0.5 * nw

    return {
        "promo_y": promo_y,
        "promo_w": promo_w,
        "core_y": core_y,
        "core_w": core_w,
        "start_y": start_y,
        "start_w": start_w,
        "end_y": end_y,
        "end_w": end_w,
        "dt_end_y": dt_end_y,
        "dt_end_w": dt_end_w,
        "video_mil_y": np.float32(1.0 if has_seg_in_win else 0.0),
        "use_frame_loss": np.float32(1.0),
    }


# ---------------------------------------------------------------------------
# 6. Q9 / L10 / L31 SSOT LARDO Codec Plans (`av_105`, `av_112`, `av_120`)
# ---------------------------------------------------------------------------

def classify_v400_conv_codec(mod: torch.nn.Module, requested_codec: str) -> str:
    """Enforce exact AQ-2 hardware/math rules for Conv1d/Conv2d tensors (L5.3 QAT == Pack!)."""
    w = getattr(mod, "weight", None)
    if w is None:
        return "fp16"
    groups = int(getattr(mod, "groups", 1))
    n = int(w.numel())
    # Depthwise / grouped convs or tiny tensors (<4096) are ALWAYS locked to FP16!
    if groups > 1 or n < 4096:
        return "fp16"
    # Per-C_out row length = C_in * Kh (* Kw)
    row_len = n // max(1, int(w.shape[0]))
    if row_len % 64 != 0:
        # e.g. MobileNetV4 C_in=96 PW convs -> w8_cout (0 cross-channel straddling!)
        return "w8_cout"
    return requested_codec


def build_v400_lardo_plans(
    model: torch.nn.Module,
    include_experimental_allw8: bool = False,
) -> List[Tuple[str, Dict[str, str]]]:
    """Build pre-vetted Pack-1 LARDO plans guaranteed <= 15.00 MiB under worst-case L32 entropy.

    Invariants across ALL plans:
      - 100% Depthwise Convs (`groups > 1`), Stem0, VAD gate, Prosody, Norms, Biases, `n < 4096` -> `fp16`
      - 100% `(C_in*Kh*Kw) % 64 != 0` Convs -> `w8_cout` (zero cross-channel gs=64 straddling!)
      - 100% Attention (`qkv_proj`, `q_proj`, `kv_proj`, `o_proj`, `cross_attn`, `bwd_xattn`, `req_*`), ShortConv,
        FiLM gates, slope/boundary projs, Audio subsampler PW, MNv4 Stages 0-4 -> `w8` / `w8_cout`
      - `av_145_w8` (Arm A0/A/B1): 22/24 former u4 -> W8 (ONLY `audio.blocks.0.ffn` stays u4 -> 0 u4 inside Loop!)
      - `av_145_w8_p1b` (Arm B2): ONLY `audio.blocks.0.ffn` + `fusion.blocks.0.ffn` stay u4 (keeps `aud.1..7` & `req_*` ALL W8!)
    """
    from .v230_prism_hybrid import QConv1dV230, QConv2dV230, QEmbeddingV230, QLinearV230

    has_p1b = bool(hasattr(model, "temporal") and getattr(model.temporal, "use_p1b_requery", False))

    # Tuple: (plan_name, ffn_default, fusion_ffn_w8_start, mnv4_st34_w8, audio_top_ffn_w8_start, extra_ffn_w8)
    tiers: List[Tuple[str, str, int, bool, int, bool]] = [
        ("av_120_u4", "u4", 2, True, 6, False),   # v4.0.3 baseline reference (~11.88 MiB L32 / ~11.76 MiB trained)
        ("av_133_w8", "u4", 0, True, 4, True),    # ~13.65 MiB L32 (all Fusion/Temporal/QFormer/SpatialPool + Aud4..7 W8)
    ]
    if has_p1b:
        # Arm B2 single locked tier (P0-9): aud.0.ffn + fus.0.ffn u4 -> raw=14.729 MiB, L32=14.929 <= 15.00 MiB (+72.6 KB margin!)
        tiers.append(("av_145_w8_p1b", "u4", 1, True, 1, True))
    else:
        # Arm A0/A/B1 primary tier: ONLY aud.0.ffn u4 (0 u4 inside Temporal/Loop/Fusion/QFormer/SpatialPool/Aud1..7!)
        tiers.append(("av_145_w8", "u4", 0, True, 1, True))
    if include_experimental_allw8 and (not has_p1b):
        # Trained-only optional check outside Gate-11 L32 random-weight budget
        tiers.append(("av_149_allw8", "w8", 0, True, 0, True))

    plans: List[Tuple[str, Dict[str, str]]] = []
    for pname, ffn_c, fusion_ffn_cut, mnv4_st34_w8, aud_top_cut, extra_ffn_w8 in tiers:
        ov: Dict[str, str] = {}
        for mname, mod in model.named_modules():
            if mname.startswith("train_aux_"):
                continue
            if not isinstance(mod, (QLinearV230, QEmbeddingV230, QConv1dV230, QConv2dV230)):
                continue
            wkey = f"{mname}.weight"
            w = mod.weight
            if w.ndim < 2 or w.numel() < 4096:
                ov[wkey] = "fp16"
                continue

            # Vision stem0 & prosody & VAD head & tiny output heads locked to FP16
            if mname.startswith(("prosody.", "audio.vad_head.", "temporal.arbiter.")) or mname in (
                "vision.backbone.stem.conv",
                "temporal.head_promo",
                "temporal.head_core",
                "temporal.aud_1hz_head",
                "temporal.vis_1hz_head",
            ):
                ov[wkey] = "fp16"
                continue

            # MobileNetV4 / Audio / Temporal Conv2d / Conv1d rules
            if isinstance(mod, (QConv1dV230, QConv2dV230)):
                if mname.startswith("audio.subsampler."):
                    ov[wkey] = classify_v400_conv_codec(mod, "w8")
                elif mname.startswith("vision.backbone.stages.3.") or mname.startswith("vision.backbone.stages.4.") or mname == "vision.proj_960_256":
                    req = "w8" if mnv4_st34_w8 else ffn_c
                    ov[wkey] = classify_v400_conv_codec(mod, req)
                else:
                    ov[wkey] = classify_v400_conv_codec(mod, "w8")
                continue

            # Linear / Embedding rules: protect ALL Attention, ShortConv, FiLM gates, bwd_xattn, P1b req_*, slope/boundary projs as W8!
            is_protected_w8 = any(
                tok in mname
                for tok in (
                    ".qkv_proj", ".q_proj", ".k_proj", ".v_proj", ".kv_proj", ".o_proj",
                    ".cross_attn.", ".sc_in", ".sc_out", ".film_in", ".film_out",
                    "temporal.slope_proj", "temporal.bi_conv.", "temporal.bwd_xattn.", "temporal.head_bnd.",
                    "temporal.req_kv_proj", "temporal.req_q_proj", "temporal.req_o_proj",
                )
            )
            if is_protected_w8 or mname.endswith("_emb") or ".res_tier_emb" in mname:
                ov[wkey] = "w8"
            elif mname.startswith("audio.blocks."):
                parts = mname.split(".")
                bidx = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
                ov[wkey] = "w8" if bidx >= aud_top_cut else ffn_c
            elif mname.startswith("fusion.blocks."):
                parts = mname.split(".")
                bidx = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
                ov[wkey] = "w8" if bidx >= fusion_ffn_cut else ffn_c
            elif mname.startswith(("audio.qformer.", "vision.spatial_pool.", "temporal.")):
                ov[wkey] = "w8" if extra_ffn_w8 else ffn_c
            else:
                ov[wkey] = "w8"
        plans.append((pname, ov))
    return plans
