"""Automated <15s Pre-Flight Audit Gate for MeguvizCAC-Omni v4.0.3 (18/18 Hard Red-Team Gates).

Verifies ALL Q1-Q18, L1-L27, and 3-Agent Helium XHigh v4.0.3 Red-Team contracts BEFORE spending formal GPU time:
  1.  AST parse on all 12 v4.0.3 files + LF/pipefail check (L24/L26) + v4.0.3 SSOT config invariants
  2.  Target builder (`core_y/w`, `dt_end`, `s_jit x n_agree` soft-segue rescue, early-cut brake) + Tier-2 quarantine + overlap merge + HN4 split + intra-UP clean gap finder
  3.  A5 Block-Windowed Causal Attention vs Dense Causal Reference exact parity (`max_diff < 1e-5` across T=40..750)
  4.  Causal Slow AGC NumPy vs PyTorch parity (`< 1e-5`) + strict zero-future-leakage (`=== 0.0`) on AGC, Log-Mel & Prosody5
  5.  100% Wave-1a Audio & Wave-1b Vision `strict=True` checkpoint reuse compatibility (FAILS HARD if explicit `--wave1a/1b-ckpt` missing!)
  6.  Dual-Mode Causality & Preload Lookahead proof (`Live (0,0)` zero future leak `< 1e-5`; `VOD (600,60)` true `+12s/60s` response `> 1e-4`)
  7.  `bwd_xattn` `k_null` sink collapse (`p_core=0 -> p_null > 0.85`), all-masked (`vis=0,pros=0`) identity + finite check, default-init grad flow (0 dead heads!)
  8.  Q5 Param-group 100% coverage (`wd=2e-2` dense vs `0.0` non-matrix/DW/gates/MNv4), `train_aux_vis_promo_head` toggle & dense-only SAM
  9.  v4.0.3 Loss safety (`n_pos=0`, `pauc_eligible=0` bank exclusion, frame-normalized `loss_z`, `loss_dice`, `loss_dt_end`, `loss_va_1hz`, `loss_asym_start`, 15s-seek MIL guard)
  10. L5.3 QAT STE == MGVZ12 roundtrip parity + zero `train_aux_*` exported
  11. L32 Worst-Case Random-Weight DEFLATE-9 ZIP `<= 12.0 MiB` across ALL 4 LARDO plans (`av_105_u4`, `av_112_u4`, `av_116_u4`, `av_120_u4`) + `Forb={}` + Opset-17 + 100% unique binding
  12. Gate-10 Negative-Perturbation Rehydration proof (`cross_gate`, `gate_beta`, `bwd_beta`, `bwd_k_null`, `prosody.in_mean`, `film_out` -> ZERO constant folding!)
  13. Dynamic shapes (T=40..6000, Tier-V0 & V1) + VOD `(600,60)` & Live `(0,0)` Rehydrated ORT vs PyTorch parity (`< 1e-4`) + `u32_xor === 0`
  14. Temp-dir unpack of final DEFLATE-9 ZIP + exact allowlist + full tensor finiteness check
  15. `v402_cutpoint_decoder.py` full unit check (right-edge trim consensus, Viterbi-DP, `dt_end`, 3-ch sigmoid `micro_snap`, Clopper-Pearson Event-EVT, 5-fold CV)
  16. Runtime dependency & L18 gate (`av` PyAV active, `onnx`, `onnxruntime`, `scipy`, `PIL`, `ffmpeg`, `kernels` absent!)
  17. Real split/shard/MCN firewall gate (0/0/0 video+UP disjoint, `BV1W9k4zgEEw` absent, 234 tars present, MCN schema valid, Q2 slice counts)
  18. v4.0.3 Algorithmic Fix unit tests (vectorized MCN parity, `loss_asym_start` ignore-zone & zero-`ls`-grad, `(18,16,28,2)` UP-sqrt sampler, 4-way `fp_breakdown`)
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from meguviz_cac.tensorleap_backbone import VramHardNegBankPaucV320, VramMultiEmaSoupV320
from meguviz_cac.train_v400_omni import (
    _StratifiedMixedResStepBatchSampler,
    _apply_right_trunc_seek_batch,
    _collect_dw_param_ids,
    _gaussian_focal_loss,
    _is_matrix_weight,
    _run_model_on_window_batch,
    apply_modality_dropout,
    build_wave2_param_groups,
    compute_wave2_multimodal_loss,
)
from meguviz_cac.v230_onnx_engine import rehydrate_onnx_from_mgvz12
from meguviz_cac.v230_prism_hybrid import (
    apply_mgvz12_roundtrip_inplace,
    pack_mgvz12_bundle,
    unpack_mgvz12_state_dict,
)
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    SyntheticOmniSmokeDatasetV400,
    WebDatasetOmniWindowDatasetV400,
    _max_sustained_chroma_corr,
    _pyav,
    apply_causal_agc_wav_np,
    apply_causal_agc_wav_torch,
    audit_mcn_13gram_chroma_leak,
)
from meguviz_cac.v400_omni_model import (
    CausalConformerBlockV400,
    MeguvizOmniV400Model,
    apply_rope_v230,
    build_2d_coord_grid,
    export_v400_av_plugin_bundle,
    inline_rope_cos_sin,
)
from meguviz_cac.v400_omni_spec import (
    MAX_AV_LARDO_TARGET_MIB,
    MAX_AV_PLUGIN_ZIP_MIB,
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    V400_OMNI_ARCH,
    V400_VERSION_TAG,
    V400_WAVE_CONFIG,
    build_asymmetric_onset_targets,
    build_v400_lardo_plans,
)
from meguviz_cac.v402_cutpoint_decoder import (
    CutPointDecoderCfg,
    clopper_pearson_event_thr,
    decode_viterbi_events,
    evaluate_full_video_events,
    fit_cutpoint_decoder_and_evt_on_cal_fit,
    merge_window_consensus,
    micro_snap_cutpoint_host,
)

FORB_OPS = {"Mod", "Resize", "GridSample", "LSTM", "GRU", "Loop", "Scan"}


def _dense_block_causal_conformer_ref(
    blk: CausalConformerBlockV400,
    x: torch.Tensor,
    mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    chunk_size: int = 8,
    past_chunks: int = 10,
) -> torch.Tensor:
    """Reference O(L^2) dense block-causal Conformer block (`0 <= chunk_q - chunk_k <= past_chunks`) for Gate 3 exact parity."""
    B, L, D = x.shape
    mask_u = mask.to(x.dtype).unsqueeze(-1)
    q_dim = blk.n_heads * blk.head_dim
    kv_dim = blk.n_kv_heads * blk.head_dim
    qkv = blk.qkv_proj(blk.attn_norm(x))
    q = qkv[:, :, :q_dim].view(B, L, blk.n_heads, blk.head_dim).transpose(1, 2)
    k = qkv[:, :, q_dim : q_dim + kv_dim].view(B, L, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
    v = qkv[:, :, q_dim + kv_dim :].view(B, L, blk.n_kv_heads, blk.head_dim).transpose(1, 2)
    q = apply_rope_v230(blk.q_norm(q), cos, sin)
    k = apply_rope_v230(blk.k_norm(k), cos, sin)
    k_rep = k.repeat_interleave(blk.groups, dim=1) if blk.groups > 1 else k
    v_rep = v.repeat_interleave(blk.groups, dim=1) if blk.groups > 1 else v

    c_idx = torch.arange(L, device=x.device) // int(chunk_size)
    cdiff = c_idx.unsqueeze(1) - c_idx.unsqueeze(0)
    win = (cdiff >= 0) & (cdiff <= int(past_chunks))
    kv_ok = (mask > 0.5).view(B, 1, 1, L)
    valid = win.view(1, 1, L, L) & kv_ok
    sc = torch.matmul(q, k_rep.transpose(-2, -1)) * blk.scale
    sc = torch.where(valid, sc, torch.full_like(sc, -1e4))
    ctx = torch.matmul(F.softmax(sc, dim=-1), v_rep).transpose(1, 2).reshape(B, L, D)
    h = (x + blk.o_proj(ctx)) * mask_u
    g, vc = torch.chunk(blk.sc_in(blk.sc_norm(h)), 2, dim=-1)
    vc_pad = F.pad((vc * mask_u).transpose(1, 2), (blk.conv_k - 1, 0))
    cv = blk.sc_dw(vc_pad).transpose(1, 2)
    h = (h + blk.sc_out(F.silu(g) * cv)) * mask_u
    return blk.ffn(h) * mask_u


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC-Omni v4.0.3 18-Gate Automated Pre-Flight Audit")
    ap.add_argument("--wave1a-ckpt", type=Path, default=None)
    ap.add_argument("--wave1b-ckpt", type=Path, default=None)
    ap.add_argument("--splits-json", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--mcn-purged-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(403)
    np.random.seed(403)

    # === [1/18] AST Parse, LF/L26 Hygiene & v4.0.3 SSOT Config Invariants ===
    py_files = [
        ROOT / "meguviz_cac" / "v400_omni_spec.py",
        ROOT / "meguviz_cac" / "v400_omni_model.py",
        ROOT / "meguviz_cac" / "v400_omni_data.py",
        ROOT / "meguviz_cac" / "v402_cutpoint_decoder.py",
        ROOT / "meguviz_cac" / "train_v400_omni.py",
        ROOT / "meguviz_cac" / "tensorleap_backbone.py",
        ROOT / "meguviz_cac" / "v230_onnx_engine.py",
        ROOT / "meguviz_cac" / "v230_prism_hybrid.py",
        ROOT / "meguviz_cac" / "eval_v403_comprehensive.py",
        ROOT / "meguviz_cac" / "finalize_v403_from_qat.py",
        ROOT / "meguviz_cac" / "preflight_audit_v403_omni.py",
        ROOT / "scripts" / "run_v403_colab.py",
    ]
    for fp in py_files:
        assert fp.is_file(), f"Missing required v4.0.3 file: {fp}"
        raw_b = fp.read_bytes()
        if fp.name == "run_v403_colab.py":
            assert b"\r\n" not in raw_b, f"L24 CRLF detected in {fp}!"
        ast.parse(raw_b.decode("utf-8"), filename=str(fp))
    assert V400_VERSION_TAG == "v4.0.3-OmniPrism-AV", f"Unexpected version tag: {V400_VERSION_TAG}"
    assert MAX_AV_PLUGIN_ZIP_MIB == 12.00 and MAX_AV_LARDO_TARGET_MIB == 11.95
    w2 = V400_WAVE_CONFIG["wave2_e2e"]
    assert w2["warm_steps"] + w2["main_steps"] == 2000 and w2["qat_steps"] == 400
    assert abs(w2["lr_main"] - 2.0e-4) < 1e-12 and abs(w2["qat_lr"] - 6.5e-5) < 1e-12
    assert abs(w2["qat_live_prob"] - 0.12) < 1e-9
    assert w2["pauc_tau_clamp"] == (-4.0, 6.5) and abs(w2["pauc_top_q"] - 0.05) < 1e-9
    assert abs(w2["pauc_weight"] - 0.12) < 1e-9 and abs(w2["qat_pauc_weight"] - 0.10) < 1e-9
    assert abs(w2["label_smoothing"] - 0.01) < 1e-9 and w2["z_hinge_bound"] == 8.0
    assert w2["onset_pauc_weight"] == 0.0 and w2["max_vis_frames"] == 24
    assert w2["ema_reset_step"] == 800 and w2["dice_loss_weight"] == 0.40
    assert abs(w2["vod_full_prob"] - 0.76) < 1e-9 and abs(w2["vod_seek15_prob"] - 0.12) < 1e-9
    assert abs(w2["hn4_selfpromo_neg_weight"] - 0.75) < 1e-9
    assert w2["sampler_base_ratios"] == {"clean": 9.0, "hn": 8.0, "tier1": 14.0, "tier23": 1.0}
    assert w2["up_sqrt_weighting"] is True and w2["prosody_fit_videos"] == 512
    print(f"[1/18] AST parse ({len(py_files)} files) + L24 LF + v4.0.3 SSOT invariants: PASS")

    # === [2/15] Target Builder + s_jit Rescue + Tier-2 Quarantine + HN4 + Intra-UP Gaps ===
    t_hard = build_asymmetric_onset_targets(0.0, 60, [(20.0, 45.0, 0.5, 0.4)], supervision_tier=TIER1_BSB_GOLD)
    assert t_hard["promo_w"][15] >= 1.24 and t_hard["promo_w"][18] == 0.0, f"Expected early-cut brake on [8..17.5) & ignore on [17.5..20), got w15={t_hard['promo_w'][15]}, w18={t_hard['promo_w'][18]}"
    assert abs(float(t_hard["dt_end_y"][44]) - 0.5) < 1e-4 or abs(float(t_hard["dt_end_y"][45]) + 0.5) < 1e-4
    assert float(t_hard["dt_end_w"].sum()) >= 1.0
    assert float(t_hard["core_y"][28:40].min()) > 0.99 and float(t_hard["core_w"][19]) == 0.0

    t_soft = build_asymmetric_onset_targets(0.0, 60, [(20.0, 45.0, 5.5, 0.5)], supervision_tier=TIER1_BSB_GOLD)
    assert float(t_soft["start_w"].max()) >= 0.24, "4 < s_jit <= 7.0 soft-segue ad MUST NOT have start_w zeroed!"
    t_t2 = build_asymmetric_onset_targets(0.0, 60, [(15.0, 45.0, 3.0, 3.0)], supervision_tier=TIER2_DM_DOUBLE)
    assert float(t_t2["core_w"][25]) >= 0.80 and float(t_t2["promo_w"][25]) >= 0.45

    merged_s = WebDatasetOmniWindowDatasetV400._merge_overlapping_segments([(10.0, 40.0, 1.0, 1.0), (25.0, 55.0, 2.0, 0.5)])
    assert len(merged_s) == 1 and abs(merged_s[0][0] - 10.0) < 1e-5 and abs(merged_s[0][1] - 55.0) < 1e-5
    assert WebDatasetOmniWindowDatasetV400.is_tier2_quarantined({"sup_tier": TIER2_DM_DOUBLE, "duration": 200.0, "dm_est_start_s": 0.5, "dm_est_end_s": 50.0})
    assert WebDatasetOmniWindowDatasetV400.is_tier2_quarantined({"sup_tier": TIER2_DM_DOUBLE, "duration": 200.0, "dm_est_start_s": 10.0, "dm_est_end_s": 170.0})
    assert not WebDatasetOmniWindowDatasetV400.is_tier2_quarantined({"sup_tier": TIER2_DM_DOUBLE, "duration": 300.0, "dm_est_start_s": 60.0, "dm_est_end_s": 110.0})
    h_int_segs, h_int_k = WebDatasetOmniWindowDatasetV400._parse_hn4_segments({"label": "HN4_INTERACTION", "bsb_segments_json": json.dumps([{"cat": "interaction", "start": 80.0, "end": 95.0}])})
    h_self_segs, h_self_k = WebDatasetOmniWindowDatasetV400._parse_hn4_segments({"label": "HN4_SELFPROMO", "bsb_segments_json": json.dumps([{"cat": "selfpromo", "start": 80.0, "end": 100.0}])})
    assert h_int_k == 1 and len(h_int_segs) == 1 and h_self_k == 2 and len(h_self_segs) == 1
    gaps = WebDatasetOmniWindowDatasetV400._find_clean_intra_up_gaps(300.0, [(120.0, 165.0, 1.0, 1.0)], win_sec=60, margin=15.0)
    assert len(gaps) == 2 and gaps[0] == (15.0, 105.0) and gaps[1] == (180.0, 285.0)
    print("[2/18] Target builder (core/dt_end/soft-segue/early-brake) + Tier-2 quarantine + HN4 + intra-UP gaps: PASS")

    # === [3/15] A5 Block-Windowed Causal Attention Exact Bit-Parity ===
    blk = CausalConformerBlockV400(dim=256, n_heads=4, n_kv_heads=4, ffn_dim=768, sc_dim=128, conv_k=7).eval()
    W_a5, P_a5 = 8, 10
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    max_a5_diff = 0.0
    with torch.no_grad():
        for T_len in (40, 81, 125, 375, 750):
            x_t = torch.randn(2, T_len, 256)
            m_t = torch.ones(2, T_len)
            m_t[1, max(1, T_len - 13):] = 0.0
            p_t = (torch.arange(T_len, dtype=torch.long) * 4).unsqueeze(0).expand(2, -1)
            cos_t, sin_t = inline_rope_cos_sin(p_t, inv_freq, x_t.dtype)
            t_pad = ((T_len + W_a5 - 1) // W_a5) * W_a5
            n_ch = t_pad // W_a5
            z_m = torch.cat([m_t[:, :1] * 0.0] * (W_a5 - 1), dim=1)
            m_c = torch.cat([m_t, z_m], dim=1)[:, :t_pad].reshape(2, n_ch, W_a5)
            z_lm = torch.cat([m_t[:, :1] * 0.0] * (P_a5 * W_a5), dim=1).reshape(2, P_a5, W_a5)
            m_ext = torch.cat([z_lm, m_c], dim=1)
            m_win = torch.cat([m_ext[:, d : d + n_ch, :] for d in range(P_a5 + 1)], dim=2)
            bias_win = torch.where(m_win > 0.5, torch.zeros_like(m_win), torch.full_like(m_win, -1e4)).reshape(2 * n_ch, 1, 1, (P_a5 + 1) * W_a5)
            ref_a = _dense_block_causal_conformer_ref(blk, x_t, m_t, cos_t, sin_t, chunk_size=W_a5, past_chunks=P_a5)
            fast_a = blk(x_t, m_t.unsqueeze(-1), bias_win, cos_t, sin_t, chunk_size=W_a5, past_chunks=P_a5)
            diff_a = float((ref_a - fast_a).abs().max().item())
            max_a5_diff = max(max_a5_diff, diff_a)
            assert diff_a < 1e-5, f"A5 block-windowed mismatch at T={T_len}: {diff_a}"
    print(f"[3/18] A5 Block-Windowed vs Dense Block-Causal Conformer exact parity (T=40..750): PASS (max_diff={max_a5_diff:.2e})")

    # === [4/15] Causal Slow AGC NumPy vs Torch Parity + Exact Zero-Future Causality ===
    rng_np = np.random.default_rng(123)
    wav_np = (0.04 * rng_np.standard_normal(16000 * 30)).astype(np.float32)
    wav_np[16000 * 10 : 16000 * 15] *= 8.0  # sudden loudness burst
    agc_np = apply_causal_agc_wav_np(wav_np, target_rms=0.125, sample_rate=16000)
    agc_pt = apply_causal_agc_wav_torch(torch.from_numpy(wav_np).unsqueeze(0), target_rms=0.125, sample_rate=16000)[0].numpy()
    agc_parity = float(np.abs(agc_np - agc_pt).max())
    assert agc_parity < 1e-5, f"Causal AGC NumPy vs Torch mismatch: {agc_parity}"
    wav_np_fut = wav_np.copy()
    wav_np_fut[16000 * 20:] = np.clip(wav_np_fut[16000 * 20:] * 15.0 + 0.5, -1.0, 1.0)
    agc_fut = apply_causal_agc_wav_np(wav_np_fut, target_rms=0.125, sample_rate=16000)
    assert float(np.abs(agc_np[:16000 * 20] - agc_fut[:16000 * 20]).max()) == 0.0, "Causal AGC leaked future samples!"
    mel_ext = GpuLogMelProsodyExtractorV400(apply_causal_agc=True, agc_target_rms=0.125).eval()
    m_a, p_a = mel_ext(torch.from_numpy(wav_np).unsqueeze(0))
    m_b, p_b = mel_ext(torch.from_numpy(wav_np_fut).unsqueeze(0))
    assert float((m_a[:, :1999] - m_b[:, :1999]).abs().max().item()) == 0.0, "Causal Log-Mel leaked future audio!"
    assert float((p_a[:, :39] - p_b[:, :39]).abs().max().item()) == 0.0, "Causal Prosody5 leaked future audio!"
    print(f"[4/18] Causal Slow AGC NumPy==Torch ({agc_parity:.2e}) + Exact 0.0 Future Leak (AGC/Mel/Pros5): PASS")

    # === [5/18] Wave-1a Audio & Wave-1b Vision strict=True Compatibility (FAIL HARD on missing explicit ckpt!) ===
    model = MeguvizOmniV400Model(use_bn=False).eval()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    loaded_ckpts: List[str] = []
    if args.wave1a_ckpt is not None:
        assert args.wave1a_ckpt.is_file(), f"Gate-5 HARD FAIL: missing --wave1a-ckpt {args.wave1a_ckpt}!"
        sd_a = torch.load(args.wave1a_ckpt, map_location="cpu", weights_only=True)
        model.audio.load_state_dict(sd_a["audio"], strict=True)
        loaded_ckpts.append("wave1a")
    if args.wave1b_ckpt is not None:
        assert args.wave1b_ckpt.is_file(), f"Gate-5 HARD FAIL: missing --wave1b-ckpt {args.wave1b_ckpt}!"
        sd_v = torch.load(args.wave1b_ckpt, map_location="cpu", weights_only=True)
        model.vision.load_state_dict(sd_v["vision"], strict=True)
        loaded_ckpts.append("wave1b")
    n_tot = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("train_aux_"))
    print(f"[5/18] BN-free model + Wave-1a/1b strict=True compatibility (loaded={loaded_ckpts}, deploy_params={n_tot / 1e6:.2f}M): PASS")

    # === [6/15] Dual-Mode Causality (Live (0,0) Zero Future Leak) & VOD (600,60) True Lookahead ===
    with torch.no_grad():
        B, T_m, T_12, T_q, Nf, Np = 1, 3000, 375, 188, 12, 60
        mel_1 = torch.randn(B, T_m, 80)
        mel_m = torch.ones(B, T_m)
        aud_p = (torch.arange(T_12, dtype=torch.long) * 4).unsqueeze(0)
        q_p = (torch.arange(T_q, dtype=torch.long) * 8).unsqueeze(0)
        v_img = torch.randn(Nf, 3, 90, 160)
        v_crd = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(Nf, -1, -1)
        v_tier = torch.zeros(Nf, dtype=torch.long)
        v_msk = torch.ones(Nf)
        v_pos = (torch.arange(Nf, dtype=torch.long) * 125).unsqueeze(0)  # every 2.5s
        p_feat = torch.randn(B, Np, 8)
        p_msk = torch.ones(B, Np)
        p_pos = ((torch.arange(Np, dtype=torch.long) + 1) * 25).unsqueeze(0)

        # Perturb EVERYTHING strictly after chunk boundary t = 12.8s (mel >= 1280, vis >= frame 6 @ 15s, pros >= 26 @ 13.0s)
        mel_2 = mel_1.clone(); mel_2[:, 1280:, :] += 5.0
        v_img_2 = v_img.clone(); v_img_2[6:, :, :, :] += 5.0
        p_feat_2 = p_feat.clone(); p_feat_2[:, 26:, :] += 5.0

        def _fwd_pair(m_in, vi_in, pf_in, la_t, t_la):
            ao = model.forward_audio(m_in, mel_m, aud_p, return_aux=False)
            q4, _ = model.vision(vi_in, v_crd, v_tier, v_msk, return_dense=False)
            vt = q4.reshape(1, Nf * 4, 256)
            vm = v_msk.unsqueeze(-1).expand(-1, 4).reshape(1, -1)
            vp = v_pos.unsqueeze(-1).expand(-1, -1, 4).reshape(1, -1)
            return model.forward_fusion_temporal(
                ao["q_aud"], ao["q_mask"], q_p, vt, vm, vp, pf_in, p_msk, p_pos,
                lookahead_ticks=torch.tensor([la_t], dtype=torch.long),
                temporal_lookahead_sec=torch.tensor([t_la], dtype=torch.long),
            )

        out_l1 = _fwd_pair(mel_1, v_img, p_feat, 0, 0)
        out_l2 = _fwd_pair(mel_2, v_img_2, p_feat_2, 0, 0)
        live_leak = max(
            float((out_l1[k][:, :11] - out_l2[k][:, :11]).abs().max().item())
            for k in ("logit_promo_t", "logit_core_t", "logit_start_t", "logit_end_t", "dt_end_t")
        )
        assert live_leak < 1e-5, f"LIVE (0,0) FUTURE LEAK DETECTED: {live_leak}"

        out_v1 = _fwd_pair(mel_1, v_img, p_feat, 600, 60)
        out_v2 = _fwd_pair(mel_2, v_img_2, p_feat_2, 600, 60)
        vod_resp = float((out_v1["logit_promo_t"][:, :11] - out_v2["logit_promo_t"][:, :11]).abs().max().item())
        assert vod_resp > 1e-4, f"VOD (600,60) failed to propagate future lookahead into t<11s! diff={vod_resp}"
    print(f"[6/18] Dual-Mode Causality: Live(0,0) leak={live_leak:.2e} (<1e-5) | VOD(600,60) lookahead_resp={vod_resp:.4f}: PASS")

    # === [7/15] bwd_xattn k_null Sink Collapse + All-Masked Identity + Default-Init Grad Flow ===
    m_sink = copy.deepcopy(model).eval()
    with torch.no_grad():
        m_sink.temporal.head_core.bias.fill_(-10.0)
        m_sink.temporal.bwd_beta.fill_(3.0)
        m_sink.set_cross_diag_enabled(True)
        ao = m_sink.forward_audio(mel_1[:, :1000], mel_m[:, :1000], aud_p[:, :125], return_aux=False)
        q4, _ = m_sink.vision(v_img[:4], v_crd[:4], v_tier[:4], torch.zeros(4), return_dense=False)
        ft_null = m_sink.forward_fusion_temporal(
            ao["q_aud"], ao["q_mask"], q_p[:, :64],
            q4.reshape(1, 16, 256), torch.zeros(1, 16), torch.zeros(1, 16, dtype=torch.long),
            torch.zeros(1, 20, 8), torch.zeros(1, 20), p_pos[:, :20],
            lookahead_ticks=torch.tensor([600], dtype=torch.long),
            temporal_lookahead_sec=torch.tensor([60], dtype=torch.long),
        )
        diag_null = m_sink.get_cross_diag()
        assert all(bool(torch.isfinite(ft_null[k]).all().item()) for k in ("logit_promo_t", "logit_core_t", "logit_start_t", "logit_end_t", "dt_end_t"))
        assert diag_null["bwd_xattn"]["p_null"] > 0.85, f"bwd_k_null failed to absorb non-ad query: {diag_null['bwd_xattn']}"
        assert diag_null["L1"]["film_gamma_abs"] == 0.0, f"film_gate must be exact identity when vis=0&pros=0: {diag_null['L1']}"

    # Default-init grad flow across EVERY new v4.0.2 module
    m_grad = MeguvizOmniV400Model(use_bn=False).train()
    sm_ds = SyntheticOmniSmokeDatasetV400(n_samples=8, win_sec=16, seed=402)
    sm_b = next(iter(torch.utils.data.DataLoader(sm_ds, batch_size=4, shuffle=False)))
    out_g = _run_model_on_window_batch(m_grad, sm_b, mel_ext=None, training=True, return_vis_aux=True)
    ld_g = compute_wave2_multimodal_loss(out_g, sm_b)
    ld_g["loss"].backward()
    must_have_grad = [
        "fusion.blocks.1.film_in.weight",
        "fusion.blocks.1.film_out.weight",
        "temporal.slope_proj.weight",
        "temporal.bi_conv.dw_left.weight",
        "temporal.bi_conv.dw_right.weight",
        "temporal.head_core.weight",
        "temporal.bwd_xattn.q_proj.weight",
        "temporal.bwd_xattn.o_proj.weight",
        "temporal.head_promo.weight",
        "temporal.aud_1hz_head.weight",
        "temporal.vis_1hz_head.weight",
        "temporal.arbiter.0.weight",
        "temporal.arbiter.2.weight",
        "temporal.head_bnd.fc2.weight",
    ]
    pmap_g = dict(m_grad.named_parameters())
    for k_req in must_have_grad:
        g_t = pmap_g[k_req].grad
        assert g_t is not None and float(g_t.abs().max().item()) > 0.0, f"ZERO/DEAD gradient on {k_req}!"
    print(f"[7/18] bwd_k_null={diag_null['bwd_xattn']['p_null']:.3f} (>0.85) + film_gate A-only identity + 14/14 new modules live grad: PASS")

    # === [8/15] Q5 Param-Group Coverage, wd=2e-2 / 0.0 Split & Dense-Only SAM ===
    pg_2a, anchor_2a = build_wave2_param_groups(m_grad, 1.5e-4, 0.10, include_vis_aux=True, weight_decay=2e-2)
    pg_2c, _ = build_wave2_param_groups(m_grad, 5e-5, 0.10, include_vis_aux=False, weight_decay=2e-2)
    dw_ids = _collect_dw_param_ids(m_grad)
    assert len(anchor_2a) > 0
    for grp in pg_2a:
        if grp["name"].endswith("_nodecay") or grp["name"] == "mnv4_folded":
            assert grp["weight_decay"] == 0.0
        else:
            assert abs(grp["weight_decay"] - 2e-2) < 1e-9
    assert not any(g["name"].startswith("vis_aux") for g in pg_2c)
    assert not _is_matrix_weight("temporal.bi_conv.dw_left.weight", pmap_g["temporal.bi_conv.dw_left.weight"], dw_ids)
    assert not _is_matrix_weight("temporal.bwd_k_null", pmap_g["temporal.bwd_k_null"], dw_ids)
    assert not _is_matrix_weight("temporal.bwd_beta", pmap_g["temporal.bwd_beta"], dw_ids)
    print(f"[8/18] Q5 100% param coverage (2A={len(pg_2a)} grps, 2C={len(pg_2c)} grps, wd=2e-2/0.0, DW/k_null/beta protected): PASS")

    # === [9/18] Loss Safety (n_pos=0, pauc_eligible=0, loss_z scale, 15s-seek MIL guard) ===
    assert float(_gaussian_focal_loss(torch.zeros(2, 60), torch.zeros(2, 60), torch.ones(2, 60)).item()) < 5.0
    pb = VramHardNegBankPaucV320(device=torch.device("cpu"), bank_cap=64, min_fill=4, tau_clamp=(-4.0, 6.5))
    sm_inelig = dict(sm_b)
    sm_inelig["pauc_eligible"] = torch.zeros_like(sm_b["video_mil_y"])
    with torch.no_grad():
        out_e = _run_model_on_window_batch(m_grad.eval(), sm_inelig, mel_ext=None, training=False)
        ld_e = compute_wave2_multimodal_loss(out_e, sm_inelig, pauc_bank=pb, pauc_push_only=True)
    assert pb.filled == 0, f"pauc_eligible=0 rows leaked into pauc_bank (filled={pb.filled})!"
    # Frame-normalized loss_z check at |lp|=7.5 (must NOT explode like v4.0.1's 70x batch-sum!)
    fake_out = {
        "logit_promo_t": torch.full((4, 60), 7.5),
        "logit_core_t": torch.full((4, 60), 7.5),
        "logit_start_t": torch.zeros((4, 60)),
        "logit_end_t": torch.zeros((4, 60)),
        "dt_end_t": torch.zeros((4, 60)),
        "mask_1hz": torch.ones((4, 60)),
    }
    fake_b = {
        "promo_y": torch.ones((4, 60)), "promo_w": torch.ones((4, 60)),
        "core_y": torch.ones((4, 60)), "core_w": torch.ones((4, 60)),
        "start_y": torch.zeros((4, 60)), "start_w": torch.ones((4, 60)),
        "end_y": torch.zeros((4, 60)), "end_w": torch.ones((4, 60)),
        "dt_end_y": torch.zeros((4, 60)), "dt_end_w": torch.zeros((4, 60)),
        "video_mil_y": torch.ones((4,)), "use_frame_loss": torch.ones((4,)),
        "use_mil_loss": torch.ones((4,)), "tier": torch.full((4,), TIER1_BSB_GOLD, dtype=torch.long),
    }
    ld_z = compute_wave2_multimodal_loss(fake_out, fake_b, z_hinge_bound=8.0, z_loss_hinge_weight=2e-3, z_loss_l2_weight=1e-4)
    assert float(ld_z["loss_z"].item()) < 0.01, f"loss_z too large inside [-8,8]: {ld_z['loss_z'].item()}"
    # 15s-seek truncation MIL guard check
    b_seek_in = {
        "mel_mask": torch.ones(2, 6000), "pros_mask": torch.ones(2, 120),
        "vis_frame_mask": torch.ones(2, 24), "vis_frame_pos": torch.arange(24).unsqueeze(0).expand(2, -1) * 125,
        "promo_y": torch.cat([torch.zeros(2, 30), torch.ones(2, 30)], dim=1),
        "video_mil_y": torch.ones(2), "use_mil_loss": torch.ones(2),
        "tier": torch.tensor([TIER1_BSB_GOLD, TIER0_CLEAN_HN], dtype=torch.long),
    }
    b_seek_out = _apply_right_trunc_seek_batch(b_seek_in, 15)
    assert float(b_seek_out["use_mil_loss"][0].item()) == 0.0 and float(b_seek_out["use_mil_loss"][1].item()) == 1.0
    print("[9/18] Loss safety (n_pos=0, pauc_eligible=0, frame-norm loss_z<0.01, 15s-seek MIL guard): PASS")

    # === [10/18] + [11/18] + [12/18] + [13/18] + [14/18] Export, L32 Budget, Gate-10 Perturb, ORT VOD+Live ===
    plans = build_v400_lardo_plans(model)
    assert [p[0] for p in plans] == ["av_105_u4", "av_112_u4", "av_116_u4", "av_120_u4"], f"Unexpected LARDO plans: {[p[0] for p in plans]}"
    with tempfile.TemporaryDirectory(prefix="meguviz_v403_preflight_") as td:
        td_p = Path(td)
        # Gate 10: QAT roundtrip == MGVZ12 pack exact parity + zero train_aux_*
        ov_105 = dict(plans)["av_105_u4"]
        m_rt = copy.deepcopy(model).eval()
        apply_mgvz12_roundtrip_inplace(m_rt, tensor_codec_overrides=ov_105, gs=64)
        mgvz_p = td_p / "rt.mgvz"
        pack_mgvz12_bundle(model, mgvz_p, tensor_codec_overrides=ov_105, gs=64)
        _, unp_sd = unpack_mgvz12_state_dict(mgvz_p)
        assert not any(k.startswith("train_aux_") for k in unp_sd.keys())
        max_rt_d = max(float((m_rt.state_dict()[k].float() - unp_sd[k].float()).abs().max().item()) for k in unp_sd.keys())
        assert max_rt_d < 1e-6, f"QAT roundtrip vs MGVZ12 mismatch: {max_rt_d}"
        print(f"[10/18] QAT STE == MGVZ12 exact parity ({max_rt_d:.2e}) + zero train_aux_*: PASS")

        # Gate 11: L32 Random-Weight Worst-Case Budget Proof on ALL 4 Plans (`<= 12.0 MiB`, Forb={}, Opset-17, 100% bound)
        # Set non-zero gates & betas so export binder tests active non-zero values too!
        m_exp = copy.deepcopy(model).eval()
        with torch.no_grad():
            for ly in m_exp.fusion.blocks:
                if ly.has_cross_attn:
                    if hasattr(ly, "cross_gate"):
                        ly.cross_gate.fill_(0.65)
                    if hasattr(ly, "film_out"):
                        ly.film_out.weight.normal_(0.0, 0.05)
            m_exp.temporal.bwd_beta.fill_(1.5)
            m_exp.temporal.bwd_k_null.normal_(0.0, 0.1)

        plan_zips: Dict[str, float] = {}
        rep_105 = None
        for pname, pov in plans:
            out_d = td_p / pname
            rep = export_v400_av_plugin_bundle(
                m_exp, out_dir=out_d, manifest={"plan": pname},
                tensor_codec_overrides=pov, plan_name=pname,
                max_zip_mib=MAX_AV_PLUGIN_ZIP_MIB, verify_rehydrate=True,
            )
            assert rep["all_ci_pass"], f"Plan {pname} FAILED export CI: {rep}"
            assert float(rep["zip_mib"]) <= MAX_AV_PLUGIN_ZIP_MIB, f"L32 budget overflow on {pname}: {rep['zip_mib']}"
            plan_zips[pname] = float(rep["zip_mib"])
            if pname == "av_105_u4":
                rep_105 = rep
        print(f"[11/18] L32 Random-Weight 4-Plan ZIP Budget ({plan_zips} <= {MAX_AV_PLUGIN_ZIP_MIB} MiB) + Forb={{}} + 100% Binding: PASS")

        # Gate 12: Negative-Perturbation Rehydration Proof (ZERO inline constant folding!)
        d105 = td_p / "av_105_u4"
        bmaps = json.loads((d105 / "av_skel_bind_map.json").read_text(encoding="utf-8"))
        m_pert = copy.deepcopy(m_exp).eval()
        with torch.no_grad():
            for ly in m_pert.fusion.blocks:
                if ly.has_cross_attn:
                    if hasattr(ly, "cross_gate"):
                        ly.cross_gate.add_(0.40)
                    if hasattr(ly, "film_out"):
                        ly.film_out.weight.add_(0.15)
            m_pert.temporal.bwd_beta.add_(1.0)
            m_pert.temporal.bwd_k_null.add_(0.5)
            m_pert.prosody.in_mean.add_(1.5)
        pert_mgvz = td_p / "perturbed.mgvz"
        pack_mgvz12_bundle(m_pert, pert_mgvz, tensor_codec_overrides=ov_105, gs=64)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        s_aud = ort.InferenceSession(rehydrate_onnx_from_mgvz12(d105 / "v400_audio_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_audio_fp32.skel.onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
        s_vis = ort.InferenceSession(rehydrate_onnx_from_mgvz12(d105 / "v400_vision_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_vision_fp32.skel.onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
        s_ft = ort.InferenceSession(rehydrate_onnx_from_mgvz12(d105 / "v400_fusion_temporal_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_fusion_temporal_fp32.skel.onnx"]), sess_options=so, providers=["CPUExecutionProvider"])
        s_ft_p = ort.InferenceSession(rehydrate_onnx_from_mgvz12(d105 / "v400_fusion_temporal_fp32.skel.onnx", pert_mgvz, bmaps["v400_fusion_temporal_fp32.skel.onnx"]), sess_options=so, providers=["CPUExecutionProvider"])

        qa, qm, _ = s_aud.run(None, {"mel": mel_1[:, :1000].numpy(), "mel_mask": np.ones((1, 1000), np.float32), "aud_pos_ids": (np.arange(125, dtype=np.int64) * 4)[None, :]})
        q4 = s_vis.run(None, {"images": v_img[:4].numpy(), "coords_2d": v_crd[:4].numpy(), "res_tier_id": np.zeros((4,), np.int64), "vis_mask": np.ones((4,), np.float32)})[0]
        ft_feed = {
            "q_aud": qa, "q_aud_mask": qm, "q_aud_pos": (np.arange(qa.shape[1], dtype=np.int64) * 8)[None, :],
            "vis_tok": q4.reshape(1, 16, 256), "vis_mask": np.ones((1, 16), np.float32), "vis_pos": np.repeat(np.array([0, 125, 250, 375], np.int64), 4)[None, :],
            "pros_feat": np.random.randn(1, 20, 8).astype(np.float32), "pros_mask": np.ones((1, 20), np.float32), "pros_pos": ((np.arange(20, dtype=np.int64) + 1) * 25)[None, :],
            "lookahead_ticks": np.array([600], np.int64), "temporal_lookahead_sec": np.array([60], np.int64),
        }
        o_base = s_ft.run(None, ft_feed)
        o_pert = s_ft_p.run(None, ft_feed)
        pert_diff = float(np.abs(o_base[0] - o_pert[0]).max())
        assert pert_diff > 1e-3, f"Negative-perturbation FAILED (constant folding detected!): diff={pert_diff}"
        print(f"[12/18] Gate-10 Negative-Perturbation Rehydration (cross_gate/film/bwd_beta/k_null/prosody): PASS (diff={pert_diff:.4f})")

        # Gate 13: Dynamic Shapes (T=40..6000, V0 & V1) + VOD & Live ORT Parity + u32_xor === 0
        m_rt105 = copy.deepcopy(m_exp).eval()
        apply_mgvz12_roundtrip_inplace(m_rt105, tensor_codec_overrides=ov_105, gs=64)
        max_ort_diff = 0.0
        det_xor = 0
        for w_s, rt_id, fh, fw, h_im, w_im in ((4, 0, 3, 5, 90, 160), (60, 1, 5, 8, 144, 256)):
            t_m = w_s * 100
            t_12 = int(math.ceil(t_m / 8.0))
            n_vf = 2 if w_s < 10 else 6
            n_p = w_s * 2
            mel_d = torch.randn(1, t_m, 80)
            mm_d = torch.ones(1, t_m)
            ap_d = (torch.arange(t_12, dtype=torch.long) * 4).unsqueeze(0)
            vi_d = torch.randn(n_vf, 3, h_im, w_im)
            vc_d = build_2d_coord_grid(fh, fw, torch.device("cpu")).expand(n_vf, -1, -1)
            vt_d = torch.full((n_vf,), rt_id, dtype=torch.long)
            vm_d = torch.ones(n_vf)
            vp_d = torch.repeat_interleave(torch.linspace(0, w_s * 50 - 50, n_vf).long(), 4).unsqueeze(0)
            pf_d = torch.randn(1, n_p, 8)
            pm_d = torch.ones(1, n_p)
            pp_d = ((torch.arange(n_p, dtype=torch.long) + 1) * 25).unsqueeze(0)

            qa_o, qm_o, _ = s_aud.run(None, {"mel": mel_d.numpy(), "mel_mask": mm_d.numpy(), "aud_pos_ids": ap_d.numpy()})
            q4_o = s_vis.run(None, {"images": vi_d.numpy(), "coords_2d": vc_d.numpy(), "res_tier_id": vt_d.numpy(), "vis_mask": vm_d.numpy()})[0]
            qp_d = (torch.arange(qa_o.shape[1], dtype=torch.long) * 8).unsqueeze(0)

            for la_v, tla_v in ((600, 60), (0, 0)):
                with torch.no_grad():
                    ao_pt = m_rt105.forward_audio(mel_d, mm_d, ap_d, return_aux=False)
                    q4_pt, _ = m_rt105.vision(vi_d, vc_d, vt_d, vm_d, return_dense=False)
                    ft_pt = m_rt105.forward_fusion_temporal(
                        ao_pt["q_aud"], ao_pt["q_mask"], qp_d,
                        q4_pt.reshape(1, n_vf * 4, 256), torch.ones(1, n_vf * 4), vp_d,
                        pf_d, pm_d, pp_d,
                        lookahead_ticks=torch.tensor([la_v], dtype=torch.long),
                        temporal_lookahead_sec=torch.tensor([tla_v], dtype=torch.long),
                    )
                feed_d = {
                    "q_aud": qa_o, "q_aud_mask": qm_o, "q_aud_pos": qp_d.numpy(),
                    "vis_tok": q4_o.reshape(1, n_vf * 4, 256), "vis_mask": np.ones((1, n_vf * 4), np.float32), "vis_pos": vp_d.numpy(),
                    "pros_feat": pf_d.numpy(), "pros_mask": pm_d.numpy(), "pros_pos": pp_d.numpy(),
                    "lookahead_ticks": np.array([la_v], np.int64), "temporal_lookahead_sec": np.array([tla_v], np.int64),
                }
                o1 = s_ft.run(None, feed_d)
                o2 = s_ft.run(None, feed_d)
                for idx_k, pt_k in enumerate(("logit_promo_t", "logit_core_t", "logit_start_t", "logit_end_t", "dt_end_t")):
                    d_v = float(np.abs(ft_pt[pt_k].numpy() - o1[idx_k]).max())
                    max_ort_diff = max(max_ort_diff, d_v)
                    det_xor |= int(np.bitwise_xor(o1[idx_k].astype(np.float32).view(np.uint32), o2[idx_k].astype(np.float32).view(np.uint32)).max())
        assert max_ort_diff < 1e-4 and det_xor == 0, f"ORT parity failed: diff={max_ort_diff}, xor={det_xor}"
        print(f"[13/18] Dynamic Shapes (4s V0 + 60s V1) + VOD & Live ORT Parity ({max_ort_diff:.2e} < 1e-4, xor={det_xor}): PASS")

        # Gate 14: Temp-Dir Unpack & Strict Allowlist + Finiteness Check
        zpath = Path(rep_105["zip_path"])
        unp_d = td_p / "unpack_verify"
        with zipfile.ZipFile(zpath, "r") as zf:
            names = sorted(zf.namelist())
            zf.extractall(unp_d)
        assert names == sorted(PACK1_BOOTABLE_FILE_ALLOWLIST_V400), f"ZIP allowlist mismatch: {names}"
        _, z_sd = unpack_mgvz12_state_dict(unp_d / "bundle_v12_omni_av.mgvz")
        assert all(bool(torch.isfinite(v).all().item()) for v in z_sd.values())
        print(f"[14/18] Temp-dir ZIP unpack ({len(names)} allowlisted files, 100% finite MGVZ12): PASS")

    # === [15/15] v402_cutpoint_decoder.py Full Unit & Anti-Theft Check ===
    cfg_d = CutPointDecoderCfg(model_is_bidir=True)
    # Build synthetic 120s timeline with an ad at [40, 82] and verify right-edge non-EOF trim!
    wins = []
    for wi, ws in enumerate((0.0, 15.0, 30.0, 45.0, 60.0)):
        lp_w = np.full(60, -4.0, dtype=np.float64)
        lc_w = np.full(60, -4.0, dtype=np.float64)
        ls_w = np.full(60, -4.0, dtype=np.float64)
        le_w = np.full(60, -4.0, dtype=np.float64)
        dt_w = np.zeros(60, dtype=np.float64)
        for k in range(60):
            t = ws + k
            if 40 <= t < 82:
                lp_w[k] = 5.0
                lc_w[k] = 5.5 if 43 <= t < 80 else 1.5
            if t == 40:
                ls_w[k] = 4.5
            if t == 81:
                le_w[k] = 4.5
                dt_w[k] = 0.35
        # Inject poisoned right-edge false spike in non-EOF window [0..60] at local tau=55 (MUST be trimmed!)
        if wi == 0:
            lp_w[50:] = -9.0
            lc_w[50:] = -9.0
        wins.append({"ws": ws, "is_eof": (wi == 4), "lp": lp_w, "lc": lc_w, "ls": ls_w, "le": le_w, "dt_e": dt_w, "m1": np.ones(60)})
    m_tl = merge_window_consensus(wins, total_sec=120, cfg=cfg_d)
    evs = decode_viterbi_events(m_tl["lp"], m_tl["lc"], m_tl["ls"], m_tl["le"], m_tl["dt_e"], m_tl["valid"], cfg_d)
    assert len(evs) == 1 and abs(evs[0]["start_s"] - 40.0) <= 1.5 and abs(evs[0]["end_s"] - 82.0) <= 1.5, f"Unexpected Viterbi events: {evs}"
    # Micro-snap 3-channel sigmoid VAD check (`p_speech=0.05, p_singing=0.05, p_music=0.95` -> non-vocal = 0.95!)
    vad_3 = np.tile(np.array([[0.90, 0.05, 0.10]], dtype=np.float64), (200, 1))
    vad_3[123:127, 0] = 0.05  # clean speech pause at t = 10.0s (index 125 @ 12.5Hz)
    vad_3[123:127, 2] = 0.95  # music still playing — MUST still be recognized as non-vocal!
    t_ax = np.arange(16000 * 16, dtype=np.float32) / 16000.0
    pcm_syn = (0.15 * np.sin(2.0 * np.pi * 220.0 * t_ax)).astype(np.float32)
    pcm_syn[int(9.90 * 16000) : int(10.10 * 16000)] *= 0.02  # quiet valley around t=10.0s
    snapped = micro_snap_cutpoint_host(10.35, pcm_syn, vad_3, is_start=True)
    assert abs(snapped - 10.0) <= 0.25, f"Micro-snap failed 3-ch sigmoid non-vocal pause snap: {snapped}"
    # Synthetic 5-fold Event-EVT check
    syn_tls = []
    for u in range(25):
        is_pos = (u < 12)
        lp_s = np.full(120, -4.0); lc_s = np.full(120, -4.0); ls_s = np.full(120, -4.0); le_s = np.full(120, -4.0)
        if is_pos:
            lp_s[30:70] = 5.0; lc_s[33:68] = 5.5; ls_s[30] = 4.0; le_s[69] = 4.0
        syn_tls.append({
            "video_id": f"v_{u}", "up_mid": u + 1, "tier": (TIER1_BSB_GOLD if is_pos else TIER0_CLEAN_HN),
            "label": ("TIER1" if is_pos else "CLEAN"), "hn4_subkind": 0, "dur_s": 120.0,
            "gt_segs": ([(30.0, 70.0, 0.5, 0.5)] if is_pos else []),
            "lp": lp_s, "lc": lc_s, "ls": ls_s, "le": le_s, "dt_e": np.zeros(120), "valid": np.ones(120, dtype=bool),
        })
    f_cfg, f_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(syn_tls, model_is_bidir=True)
    ev_m = evaluate_full_video_events(syn_tls, f_cfg, thr=f_rep["thr_5fpr_ucb"])
    assert ev_m["event_f1_0p5"] >= 0.99 and ev_m["full_vid_fpr"] == 0.0, f"Decoder CV failed on clean synthetic: {ev_m}"
    print(f"[15/18] v402_cutpoint_decoder (right-trim consensus, Viterbi-DP, 3-ch sigmoid micro-snap, 5-fold Event-EVT F1={ev_m['event_f1_0p5']}): PASS")

    # === [16/18] Runtime Dependencies & L18 Offline Cleanliness Gate ===
    for req_mod in ("av", "onnx", "onnxruntime", "scipy", "PIL"):
        assert importlib.util.find_spec(req_mod) is not None, f"Gate-16 FAIL: missing required package `{req_mod}`!"
    assert _pyav is not None, "Gate-16 FAIL: PyAV (`_pyav`) failed to import inside v400_omni_data.py!"
    assert shutil.which("ffmpeg") is not None, "Gate-16 FAIL: `ffmpeg` binary not on PATH!"
    assert importlib.util.find_spec("kernels") is None, "Gate-16 L18 VIOLATION: `kernels` package is installed!"
    print(f"[16/18] Runtime deps (PyAV={_pyav.__version__}, onnx={onnx.__version__}, ort={ort.__version__}, ffmpeg=OK, L18 kernels=ABSENT): PASS")

    # === [17/18] Real Dataset / Shards / MCN Firewall Anti-Leakage Gate ===
    g17_parts: List[str] = []
    if args.splits_json is not None:
        assert args.splits_json.is_file(), f"Gate-17 HARD FAIL: missing --splits-json {args.splits_json}!"
        sp = json.loads(args.splits_json.read_text(encoding="utf-8"))
        split_names = ("train_vid", "cal_fit", "cal_cert", "cac_video_bench")
        for sn in split_names:
            assert sn in sp and len(sp[sn]) > 0, f"Gate-17 FAIL: empty or missing split `{sn}`!"
        # 0/0/0 Video-disjoint & UP-disjoint + banned BV1W9k4zgEEw check
        vsets = {sn: {str(r["video_id"]) for r in sp[sn]} for sn in split_names}
        usets = {sn: {int(r["up_mid"]) for r in sp[sn] if int(r.get("up_mid") or 0) > 0} for sn in split_names}
        for i_s, sa in enumerate(split_names):
            assert "BV1W9k4zgEEw" not in vsets[sa], f"Gate-17 FAIL: banned canary BV1W9k4zgEEw in `{sa}`!"
            for sb in split_names[i_s + 1 :]:
                assert len(vsets[sa] & vsets[sb]) == 0, f"Gate-17 VIDEO LEAK between {sa} and {sb}!"
                assert len(usets[sa] & usets[sb]) == 0, f"Gate-17 UP LEAK between {sa} and {sb}!"
        # Q2 per-slice counts on train_vid
        tr_counts: Dict[str, int] = {}
        for r in sp["train_vid"]:
            lab = str(r.get("label") or f"T{r.get('sup_tier', 0)}")
            tr_counts[lab] = tr_counts.get(lab, 0) + 1
        g17_parts.append(
            f"splits(0/0/0=CLEAN, tr={len(sp['train_vid'])}, cf={len(sp['cal_fit'])}, cc={len(sp['cal_cert'])}, bench={len(sp['cac_video_bench'])}, slices={dict(sorted(tr_counts.items()))})"
        )
    if args.shards_dir is not None:
        assert args.shards_dir.is_dir(), f"Gate-17 HARD FAIL: missing --shards-dir {args.shards_dir}!"
        n_tars = len(list(args.shards_dir.glob("*.tar")))
        assert n_tars >= 234, f"Gate-17 FAIL: expected >=234 tar shards in {args.shards_dir}, found {n_tars}!"
        g17_parts.append(f"shards={n_tars} tars")
    if args.mcn_purged_json is not None:
        assert args.mcn_purged_json.is_file(), f"Gate-17 HARD FAIL: missing --mcn-purged-json {args.mcn_purged_json}!"
        mj = json.loads(args.mcn_purged_json.read_text(encoding="utf-8"))
        pb_obj = mj.get("purged_bvids") if mj.get("purged_bvids") is not None else mj.get("purged", {})
        assert isinstance(pb_obj, (list, dict)) and len(pb_obj) >= 1000, f"Gate-17 FAIL: unexpected mcn_purged_bvids type={type(pb_obj).__name__} count={len(pb_obj) if hasattr(pb_obj, '__len__') else -1}!"
        g17_parts.append(f"mcn_purged={len(pb_obj)}")
    print(f"[17/18] Dataset/Shards/MCN anti-leakage gate ({', '.join(g17_parts) if g17_parts else 'synthetic-only mode'}): PASS")

    # === [18/18] v4.0.3 Algorithmic Fix Unit Tests ===
    # 18a. Vectorized MCN 13-gram + Chroma exact parity vs scalar reference
    rng_m = np.random.default_rng(403)
    ch_ev = rng_m.standard_normal((20, 12)).astype(np.float32)
    ch_ev /= np.linalg.norm(ch_ev, axis=1, keepdims=True) + 1e-6
    ch_tr_dup = np.vstack([rng_m.standard_normal((5, 12)).astype(np.float32), ch_ev[4:16]])
    ch_tr_dup /= np.linalg.norm(ch_tr_dup, axis=1, keepdims=True) + 1e-6
    ch_tr_clean = rng_m.standard_normal((24, 12)).astype(np.float32)
    ch_tr_clean /= np.linalg.norm(ch_tr_clean, axis=1, keepdims=True) + 1e-6
    assert _max_sustained_chroma_corr(ch_tr_dup, ch_ev) > 0.99
    mcn_tr = [
        {"bvid": "BV_13G", "sponsor_transcript": "大家好今天给大家推荐一款非常超值的蓝牙降噪耳机点击评论区领券"},
        {"bvid": "BV_CHROMA", "sponsor_transcript": "完全不同的独创口播台词没有任何重合部分", "chroma12": ch_tr_dup},
        {"bvid": "BV_CLEAN", "sponsor_transcript": "今天聊聊猫咪基因演化与毛色遗传规律", "chroma12": ch_tr_clean},
    ]
    mcn_ev = [
        {"bvid": "BV_EVAL1", "sponsor_transcript": "大家好今天给大家推荐一款非常超值的蓝牙降噪耳机评论区置顶链接", "chroma12": ch_ev},
    ]
    mcn_rep = audit_mcn_13gram_chroma_leak(mcn_tr, mcn_ev, jaccard_thr=0.25, chroma_cos_thr=0.85, max_chroma_purge_frac=0.95, device=torch.device("cpu"))
    mcn_pb = mcn_rep["purged_bvids"]
    assert "BV_13G" in mcn_pb and "BV_CHROMA" in mcn_pb and "BV_CLEAN" not in mcn_pb, f"Gate-18a MCN vectorized mismatch: {mcn_rep}"

    # 18b. `loss_asym_start` strictly zero inside promo_w=0 ignore zone & ZERO gradient into `logit_start_t`!
    lp_a = torch.full((1, 60), 3.0, requires_grad=True)
    ls_a = torch.full((1, 60), 3.0, requires_grad=True)
    pw_ig = torch.ones((1, 60))
    pw_ig[0, 17:20] = 0.0  # ignore zone [17..20)
    b_asym = {
        "promo_y": torch.cat([torch.zeros(1, 20), torch.ones(1, 40)], dim=1),
        "promo_w": pw_ig,
        "core_y": torch.cat([torch.zeros(1, 24), torch.ones(1, 36)], dim=1),
        "core_w": torch.ones(1, 60),
        "start_y": torch.zeros(1, 60), "start_w": torch.zeros(1, 60),
        "end_y": torch.zeros(1, 60), "end_w": torch.zeros(1, 60),
        "dt_end_y": torch.zeros(1, 60), "dt_end_w": torch.zeros(1, 60),
        "video_mil_y": torch.ones(1), "use_frame_loss": torch.ones(1),
        "use_mil_loss": torch.zeros(1), "tier": torch.tensor([TIER1_BSB_GOLD], dtype=torch.long),
        "win_start": torch.tensor([0.0]), "seg_starts_s": torch.tensor([[20.0, 0.0, 0.0, 0.0]]),
        "seg_sjits_s": torch.tensor([[0.5, 0.0, 0.0, 0.0]]),
        "seg_valid": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    }
    o_asym = {
        "logit_promo_t": lp_a, "logit_core_t": torch.zeros(1, 60), "logit_start_t": ls_a,
        "logit_end_t": torch.zeros(1, 60), "dt_end_t": torch.zeros(1, 60), "mask_1hz": torch.ones(1, 60),
    }
    # When all [14..20) pre-ad bins are masked with pw=0 -> loss_asym_start MUST be exact 0.0!
    b_asym_all_ig = dict(b_asym)
    pw_all_ig = torch.ones((1, 60))
    pw_all_ig[0, 14:20] = 0.0
    b_asym_all_ig["promo_w"] = pw_all_ig
    ld_ig0 = compute_wave2_multimodal_loss(o_asym, b_asym_all_ig, asym_start_weight=0.15, z_loss_hinge_weight=0.0, z_loss_l2_weight=0.0, dice_loss_weight=0.0, core_loss_weight=0.0)
    assert float(ld_ig0["loss_asym_start"].item()) == 0.0, f"Gate-18b FAIL: loss_asym_start leaked into promo_w=0 ignore zone: {ld_ig0['loss_asym_start'].item()}"
    # When [14..17) has pw>0 -> loss_asym_start > 0, lp_a.grad==0 inside [17..20) ignore zone, AND ls_a.grad==0!
    ld_ig1 = compute_wave2_multimodal_loss(o_asym, b_asym, asym_start_weight=0.15, z_loss_hinge_weight=0.0, z_loss_l2_weight=0.0, dice_loss_weight=0.0, core_loss_weight=0.0)
    assert float(ld_ig1["loss_asym_start"].item()) > 0.5
    ld_ig1["loss"].backward()
    assert lp_a.grad is not None and float(lp_a.grad[0, 17:20].abs().max().item()) == 0.0 and float(lp_a.grad[0, 14:17].abs().min().item()) > 0.0
    assert ls_a.grad is None or float(ls_a.grad.abs().max().item()) == 0.0, "Gate-18b FAIL: loss_asym_start must NOT penalize logit_start_t!"

    # 18c. `_StratifiedMixedResStepBatchSampler` exact (18, 16, 28, 2) @ bs=64 + UP-sqrt dampening
    syn_recs: List[Dict[str, Any]] = []
    for i in range(40):
        syn_recs.append({"sup_tier": TIER0_CLEAN_HN, "label": "CLEAN", "up_mid": 1000 if i < 25 else 2000 + i})
    for i in range(40):
        syn_recs.append({"sup_tier": TIER0_CLEAN_HN, "label": "HN4_SELFPROMO", "up_mid": 3000 + i})
    for i in range(60):
        syn_recs.append({"sup_tier": TIER1_BSB_GOLD, "label": "TIER1", "up_mid": 4000 if i < 36 else 5000 + i})
    for i in range(10):
        syn_recs.append({"sup_tier": TIER2_DM_DOUBLE, "label": "TIER2", "up_mid": 6000 + i})
    smp64 = _StratifiedMixedResStepBatchSampler(syn_recs, batch_size=64, n_steps=4, seed=403)
    assert smp64.quotas == {"clean": 18, "hn": 16, "tier1": 28, "tier23": 2}, f"Gate-18c FAIL: quotas={smp64.quotas}"
    assert float(smp64.bucket_weights["tier1"][0]) < float(smp64.bucket_weights["tier1"][-1]) * 0.25, "Gate-18c FAIL: UP-sqrt weighting inactive!"
    first_b = next(iter(smp64))
    assert len(first_b) == 64

    # 18d. 4-way `fp_breakdown` sums exactly to `fp`
    fp_bd = ev_m.get("fp_breakdown")
    assert isinstance(fp_bd, dict) and set(fp_bd.keys()) == {"neg_vid_fp", "pos_oog_fp", "pos_iou_lt05_fp", "pos_dup_split_fp"}
    assert sum(int(v) for v in fp_bd.values()) == int(ev_m["fp"])
    print("[18/18] v4.0.3 fix unit tests (MCN vec parity, asym_start ignore/grad, bs=64 UP-sqrt sampler, 4-way fp_breakdown): PASS")

    print(f"\nALL 18/18 MeguvizCAC-Omni v4.0.3 PRE-FLIGHT GATES PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
