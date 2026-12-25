"""Automated <10s Pre-Flight Audit Gate for MeguvizCAC-Omni v4.0.1 (13/13 Hard Red-Team Gates).

Verifies EVERY zero-rework contract BEFORE spending formal PRO 6000 GPU minutes:
   1. AST + Qwen3-ASR 26:25 alignment + V6 zero-gap hard-positive onset targets across phases 0.0..0.95
   2. Params + Active-Frame BN-safe + L8 algebraic BN fold (<1e-5) + post-fold vis_mask=0 skip parity
   3. Anti-Collapse Default-Init Gradient Flow (NO cross_gate.fill_(0.5) mask-over!) + Cross-Attn telemetry
   4. Hard Streaming Causality (Audio, Off50, Fusion+CrossAttn, Prosody pros_tol=0 window-end, Temporal, P1-2)
   5. All-masked vis_mask=0 & pros_mask=0 Null/Sink zero-NaN & zero-leakage (with cross_k_norm(k_null))
   6. Param-group wd=0, audio_qformer 1.0x split, train_aux_vis_promo_head toggle, EMA exclusion & dense-matrix SAM
   7. V7 safe _gaussian_focal_loss (n_pos=0), V1 aud_drop isolation (pauc_bank/noise_bank/onset), V8 stratified sampler
   8. L5.3 QConv/QLinear/QEmb QAT==MGVZ12 parity + 0-byte train_aux_* isolation + Prosody/mod_emb inclusion
   9. 3-Skeleton Opset-17 Forb={} + 100% MGVZ12 tensor binding at non-zero cross_gate=0.65 & gate_beta=1.5 + static dims
  10. Negative-Perturbation Rehydration Proof (perturbing cross_gate/mod_emb_vis/prosody.in_mean/gate_beta changes ORT!)
  11. Bit-Exact Rehydration (init_diff===0.0, u32_xor===0) + Dynamic(B=2,T=40..6000) + Tier-V0/V1 + Adversarial P1<1e-5
  12. L32 Real DEFLATE-9 6-File Pack-1 ZIP Budget (av_105 / av_112 / av_120 <= 12.00 MiB) + temp-dir unpack check
  13. Clopper-Pearson exact order statistics (N=281 -> k=7 & k=2) + strict causal <2s evaluator (zero bin 14 leak!)
"""
from __future__ import annotations

import ast
import copy
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
import torch

from meguviz_cac.tensorleap_backbone import VramHardNegBankPaucV320, VramMultiEmaSoupV320
from meguviz_cac.train_v400_omni import (
    _StratifiedMixedResStepBatchSampler,
    _clopper_pearson_order_thr,
    _collect_dw_param_ids,
    _extract_strict_causal_onset_peaks,
    _gaussian_focal_loss,
    _is_matrix_weight,
    _run_model_on_window_batch,
    apply_modality_dropout,
    build_wave2_param_groups,
    compute_wave2_multimodal_loss,
)
from meguviz_cac.v230_onnx_engine import rehydrate_onnx_from_mgvz12
from meguviz_cac.v230_prism_hybrid import (
    QConv1dV230,
    QConv2dV230,
    QEmbeddingV230,
    QLinearV230,
    _fake_quant_tensor,
    pack_mgvz12_bundle,
    set_v230_qat_mode,
    unpack_mgvz12_state_dict,
)
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    GpuVramNoiseBankV400,
    SyntheticOmniSmokeDatasetV400,
    audit_mcn_13gram_chroma_leak,
)
from meguviz_cac.v400_omni_model import (
    MeguvizOmniV400Model,
    build_2d_coord_grid,
    export_v400_av_plugin_bundle,
)
from meguviz_cac.v400_omni_spec import (
    MAX_AV_PLUGIN_ZIP_MIB,
    MAX_AV_RANDOM_WEIGHT_SAFE_MIB,
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    V400_VERSION_TAG,
    align_qwen3_aut_13hz_to_12p5hz,
    build_asymmetric_onset_targets,
    build_v400_lardo_plans,
)


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== [Pre-Flight Audit Gate] MeguvizCAC-Omni {V400_VERSION_TAG} (13/13 Hard Gates) ===")

    # 1. AST + Qwen3-ASR 26:25 Analytic Alignment + V6 Zero-Gap Asymmetric Onset Labeling
    for rel in (
        "meguviz_cac/v400_omni_spec.py",
        "meguviz_cac/v400_omni_model.py",
        "meguviz_cac/v400_omni_data.py",
        "meguviz_cac/train_v400_omni.py",
        "meguviz_cac/eval_v401_comprehensive.py",
        "meguviz_cac/run_v400_omni_pipeline.py",
        "meguviz_cac/tensorleap_backbone.py",
        "meguviz_cac/v230_prism_hybrid.py",
        "meguviz_cac/v230_onnx_engine.py",
    ):
        p = ROOT / rel
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    mel_ext = GpuLogMelProsodyExtractorV400()
    lm, p5 = mel_ext(torch.randn(2, 16000 * 4))
    assert lm.shape[0] == 2 and lm.shape[2] == 80 and p5.shape == (2, 8, 5), f"LogMel/Prosody shape bug: {lm.shape}, {p5.shape}"
    leak_rep = audit_mcn_13gram_chroma_leak(
        [{"bvid": "BV_TR1", "sponsor_transcript": "今天给大家安利一款超级好用的友望大白除螨仪领券立减一百元", "chroma12": np.ones(12)}],
        [{"bvid": "BV_EV1", "sponsor_transcript": "今天给大家安利一款超级好用的友望大白除螨仪领券立减一百元", "chroma12": np.ones(12)}],
    )
    assert leak_rep["n_purged"] == 1, f"Stage-2 MCN 13-gram/Chroma leak firewall failed: {leak_rep}"

    for t_mel in (100, 1000, 1024, 6000):
        n_full = t_mel // 100
        rem = t_mel % 100
        ramp = []
        for b_i in range(n_full + (1 if rem > 0 else 0)):
            n_tok = 13 if b_i < n_full else int(np.ceil(rem / 8.0))
            for k_i in range(n_tok):
                ramp.append(float(b_i * 100 + k_i * 8))
        h_aut = torch.tensor(ramp, dtype=torch.float32).unsqueeze(-1)
        aligned = align_qwen3_aut_13hz_to_12p5hz(h_aut, t_mel)
        exp_t = int(np.ceil(t_mel / 8.0))
        assert aligned.shape == (exp_t, 1), f"Shape mismatch for t_mel={t_mel}: {aligned.shape}"
        exp_ramp = torch.arange(exp_t, dtype=torch.float32).unsqueeze(-1) * 8.0
        err = (aligned - exp_ramp).abs().max().item()
        assert err < 1e-5, f"Qwen3-ASR 26:25 ramp drift={err} at t_mel={t_mel}"

    # V6 multi-phase onset labeling audit: ZERO pre-start negative gap, hard promo_y=1.0, zero bin-14 tie-break!
    for phase in (0.0, 0.25, 0.5, 0.75, 0.95):
        st = 15.0 + phase
        ed = 45.0 + phase
        t1 = build_asymmetric_onset_targets(0.0, 60, [(st, ed, 1.0, 0.5)], TIER1_BSB_GOLD)
        t_grid = np.arange(60, dtype=np.float32) + 0.5
        pre_pad = max(1.5, 1.5 * 1.0)
        pre_bins = (t_grid >= st - pre_pad) & (t_grid < st)
        assert float(t1["promo_w"][pre_bins].max()) == 0.0, f"Pre-start negative gap leaked at phase={phase}: {t1['promo_w'][pre_bins]}"
        on_bins = (t_grid >= st) & (t_grid <= min(st + 2.5, ed - 0.5))
        assert np.all(t1["promo_y"][on_bins] == 1.0) and np.all(t1["promo_w"][on_bins] == 2.5), f"Hard onset failed at phase={phase}"
        if phase == 0.0:
            # Tie-break st+1e-4 MUST put start_y peak at bin 15 (NEVER pre-start bin 14!)
            assert int(np.argmax(t1["start_y"])) == 15, f"start_y tie-break hit pre-start bin {int(np.argmax(t1['start_y']))}!"

    # High s_jit > 4.0 must zero start_w AND ignore [st-pre_pad, st+0.5*s_jit)
    t1_mid = build_asymmetric_onset_targets(0.0, 60, [(20.0, 45.0, 3.0, 0.5)], TIER1_BSB_GOLD)
    assert abs(float(t1_mid["promo_w"][20]) - 1.0) < 1e-6 and abs(float(t1_mid["start_w"].max()) - 0.5) < 1e-6
    t1_hi = build_asymmetric_onset_targets(0.0, 60, [(20.0, 45.0, 6.0, 0.5)], TIER1_BSB_GOLD)
    assert float(t1_hi["start_w"].max()) == 0.0 and float(t1_hi["promo_w"][18:23].max()) == 0.0, f"High s_jit>4 guard failed: {t1_hi['promo_w'][18:25]}"
    # Multi-segment TIER2 & edge cases
    t2_multi = build_asymmetric_onset_targets(0.0, 60, [(5.0, 25.0, 1.0, 0.5), (28.0, 50.0, 1.0, 0.5)], TIER2_DM_DOUBLE)
    assert abs(float(t2_multi["promo_w"][18:23].min()) - 0.70) < 1e-6
    t2_edge = build_asymmetric_onset_targets(0.0, 60, [(61.0, 80.0, 1.0, 0.5)], TIER2_DM_DOUBLE)
    assert float(t2_edge["promo_w"][51:60].max()) == 0.0
    t1_short = build_asymmetric_onset_targets(0.0, 60, [(20.0, 22.0, 1.0, 0.5)], TIER1_BSB_GOLD)
    assert float(t1_short["promo_w"][22]) == 0.0
    t2_empty = build_asymmetric_onset_targets(0.0, 60, [], TIER2_DM_DOUBLE)
    assert float(t2_empty["promo_w"].max()) == 0.0 and float(t2_empty["video_mil_y"]) == 1.0 and float(t2_empty["use_frame_loss"]) == 0.0
    t3 = build_asymmetric_onset_targets(10.0, 60, [(20.0, 45.0, 1.0, 0.5)], TIER3_PINNED_MIL)
    assert float(t3["promo_w"].max()) == 0.0 and float(t3["video_mil_y"]) == 1.0
    t0_t = build_asymmetric_onset_targets(0.0, 60, [], TIER0_CLEAN_HN)
    assert float(t0_t["promo_y"].max()) == 0.0 and float(t0_t["promo_w"].min()) == 1.0
    assert float(t0_t["start_w"].min()) == 1.0 and float(t0_t["end_w"].min()) == 1.0
    print("[1/13] AST + Qwen3-ASR 26:25 + V6 zero-gap multi-phase hard-positive onset targets: PASS")

    # 2. Model Instantiation + Param Budget + Active-Frame BN Protection + L8 `fuse_bn_inplace()` + Post-Fold Skip Parity
    torch.manual_seed(401)
    model = MeguvizOmniV400Model(use_bn=True)
    deploy_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("train_aux_"))
    aux_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("train_aux_"))
    mnv4_params = sum(p.numel() for p in model.vision.backbone.parameters())
    assert 1_100_000 <= mnv4_params <= 1_650_000, f"Unexpected MNv4 spatial params: {mnv4_params}"
    assert deploy_params <= 16_000_000, f"Deploy params unexpectedly high: {deploy_params}"

    model.train()
    img_warm = torch.randn(4, 3, 90, 160)
    crd_warm = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(4, -1, -1)
    tier_warm = torch.zeros(4, dtype=torch.long)
    _ = model.forward_vision(img_warm, crd_warm, tier_warm, torch.ones(4), return_aux=True)
    bn_mean_before = model.vision.backbone.stem.bn.running_mean.clone()
    _ = model.forward_vision(torch.full((4, 3, 90, 160), 999.0), crd_warm, tier_warm, torch.zeros(4), return_aux=True)
    assert torch.equal(bn_mean_before, model.vision.backbone.stem.bn.running_mean), "vis_mask=0 corrupted BN running stats!"

    model.eval()
    with torch.no_grad():
        q_pre_v0 = model.forward_vision(img_warm, crd_warm, tier_warm, torch.ones(4))["vis_q4"]
        img_v1 = torch.randn(2, 3, 144, 256)
        crd_v1 = build_2d_coord_grid(5, 8, torch.device("cpu")).expand(2, -1, -1)
        tier_v1 = torch.ones(2, dtype=torch.long)
        q_pre_v1 = model.forward_vision(img_v1, crd_v1, tier_v1, torch.ones(2))["vis_q4"]

    n_fused = model.fuse_bn_inplace()
    rem_bn = [n for n, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert n_fused >= 20 and not rem_bn, f"BN fold incomplete: fused={n_fused}, remaining={rem_bn}"
    with torch.no_grad():
        q_post_v0 = model.forward_vision(img_warm, crd_warm, tier_warm, torch.ones(4))["vis_q4"]
        q_post_v1 = model.forward_vision(img_v1, crd_v1, tier_v1, torch.ones(2))["vis_q4"]
        # Post-fold active-frame skip parity on mixed [1,0,1,0] AND all-zero [0,0,0,0]
        q_mix = model.forward_vision(img_warm, crd_warm, tier_warm, torch.tensor([1.0, 0.0, 1.0, 0.0]))["vis_q4"]
        q_all0 = model.forward_vision(img_warm, crd_warm, tier_warm, torch.zeros(4))["vis_q4"]
    bn_diff = max((q_pre_v0 - q_post_v0).abs().max().item(), (q_pre_v1 - q_post_v1).abs().max().item())
    skip_diff = max((q_mix[0] - q_post_v0[0]).abs().max().item(), (q_mix[2] - q_post_v0[2]).abs().max().item(), q_mix[1].abs().max().item(), q_all0.abs().max().item())
    assert bn_diff < 1e-5 and skip_diff < 1e-6, f"BN fold ({bn_diff}) or active-skip ({skip_diff}) failed!"
    print(f"[2/13] Params (deploy={deploy_params/1e6:.3f}M, MNv4={mnv4_params/1e6:.3f}M, aux={aux_params/1e6:.3f}M) + BN fold ({bn_diff:.2e}) + skip ({skip_diff:.2e}): PASS")

    # 3. Anti-Collapse Default-Init Gradient Flow & Cross-Attn Telemetry (NO cross_gate.fill_(0.5) mask-over!)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m_grad = MeguvizOmniV400Model(use_bn=False).to(device).train()
    m_grad.set_cross_diag_enabled(True)
    ds_sm = SyntheticOmniSmokeDatasetV400(n_samples=4, win_sec=16, seed=401)
    b_sm = {k: torch.stack([ds_sm[i][k] for i in range(4)], dim=0).to(device) for k in ds_sm[0].keys()}
    out_g = _run_model_on_window_batch(m_grad, b_sm, mel_ext=None, training=True, return_vis_aux=True)
    ld_g = compute_wave2_multimodal_loss(out_g, b_sm, pauc_bank=None, onset_pauc_weight=0.12, vis_aux_weight=0.20)
    ld_g["loss"].backward()
    g_vis = float(m_grad.vision.spatial_pool.o_proj.weight.grad.abs().mean().item())
    g_pro = float(m_grad.prosody.fc1.weight.grad.abs().mean().item())
    g_xkv = float(m_grad.fusion.blocks[1].cross_attn["kv_proj"].weight.grad.abs().mean().item())
    g_xg = float(m_grad.fusion.blocks[1].cross_gate.grad.abs().mean().item())
    g_vaux = float(m_grad.train_aux_vis_promo_head[2].weight.grad.abs().mean().item())
    cdiag = m_grad.get_cross_diag()
    m_grad.set_cross_diag_enabled(False)
    assert min(g_vis, g_pro, g_xkv, g_xg, g_vaux) > 1e-6, (
        f"Default-init modality collapse! grads: vis={g_vis}, pro={g_pro}, xkv={g_xkv}, xg={g_xg}, vaux={g_vaux}"
    )
    assert cdiag["L1"]["res_ratio"] > 0.01 and cdiag["L1"]["p_vis"] > 0.05 and cdiag["L1"]["p_pros"] > 0.05, (
        f"Cross-attn telemetry collapsed at init: {cdiag}"
    )
    print(f"[3/13] Default-init live grad flow (vis={g_vis:.2e}, pro={g_pro:.2e}, xkv={g_xkv:.2e}, vaux={g_vaux:.2e}, L1={cdiag['L1']}): PASS")

    # 4. Hard Streaming Causality Audit (0.0 future leakage in Audio, Cross-Attn, Prosody pros_tol=0 window-end, Temporal!)
    m_dev = copy.deepcopy(model).to(device).eval()
    B = 1
    T_mel, T_12, T_q = 640, 80, 40
    mel_a = torch.randn(B, T_mel, 80, device=device)
    mel_b = mel_a.clone()
    mel_b[:, 256:, :] += 10.0  # strictly after chunk 3 (t > 2.56s)
    mel_msk = torch.ones(B, T_mel, device=device)
    aud_pos = (torch.arange(T_12, device=device, dtype=torch.long) * 4).unsqueeze(0)
    q_pos = (torch.arange(T_q, device=device, dtype=torch.long) * 8).unsqueeze(0)  # ticks 0..312 (q[:16] <= 120 = 2.40s)

    vis_tok_a = torch.randn(B, 12, 256, device=device)
    vis_tok_b = vis_tok_a.clone()
    vis_pos = torch.tensor([[50] * 4 + [175] * 4 + [250] * 4], device=device, dtype=torch.long)
    vis_msk = torch.ones(B, 12, device=device)
    vis_tok_b[:, 4:, :] += 10.0  # t >= 3.5s (tick 175 > 120 + 16 = 136)

    pros_a = torch.randn(B, 12, 8, device=device)
    pros_b = pros_a.clone()
    # V3 window-end timestamps: [25, 50, 75, 100, 125, ...] -> idx 4 is 125 (2.50s) > 120 (2.40s) with pros_tol=0!
    pros_pos = ((torch.arange(12, device=device, dtype=torch.long) + 1) * 25).unsqueeze(0)
    pros_msk = torch.ones(B, 12, device=device)
    pros_b[:, 4:, :] += 10.0  # idx 4 = tick 125 (would have LEAKED under old tol=16 -> 125<=136!)

    with torch.no_grad():
        ao_a = m_dev.forward_audio(mel_a, mel_msk, aud_pos)
        ao_b = m_dev.forward_audio(mel_b, mel_msk, aud_pos)
        aud_causal_diff = max(
            (ao_a["h_12p5"][:, :32] - ao_b["h_12p5"][:, :32]).abs().max().item(),
            (ao_a["q_aud"][:, :16] - ao_b["q_aud"][:, :16]).abs().max().item(),
        )
        assert aud_causal_diff < 1e-5, f"Audio streaming causality leaked future frames: diff={aud_causal_diff}"

        ft_a = m_dev.forward_fusion_temporal(ao_a["q_aud"], ao_a["q_mask"], q_pos, vis_tok_a, vis_msk, vis_pos, pros_a, pros_msk, pros_pos)
        ft_b = m_dev.forward_fusion_temporal(ao_b["q_aud"], ao_b["q_mask"], q_pos, vis_tok_b, vis_msk, vis_pos, pros_b, pros_msk, pros_pos)
        fus_causal_diff = (ft_a["h_fused"][:, :16] - ft_b["h_fused"][:, :16]).abs().max().item()
        tmp_causal_diff = max(
            (ft_a["logit_promo_t"][:, :2] - ft_b["logit_promo_t"][:, :2]).abs().max().item(),
            (ft_a["logit_start_t"][:, :2] - ft_b["logit_start_t"][:, :2]).abs().max().item(),
            (ft_a["logit_end_t"][:, :2] - ft_b["logit_end_t"][:, :2]).abs().max().item(),
        )
        assert fus_causal_diff < 1e-5 and tmp_causal_diff < 1e-5, (
            f"Fusion/CrossAttn/Prosody(tol=0)/Temporal future leak: fus={fus_causal_diff}, tmp={tmp_causal_diff}"
        )
        ao_off_a = m_dev.forward_audio(mel_a, mel_msk, aud_pos + 50)
        ao_off_b = m_dev.forward_audio(mel_b, mel_msk, aud_pos + 50)
        off_diff = max(
            (ao_off_a["h_12p5"][:, :32] - ao_off_b["h_12p5"][:, :32]).abs().max().item(),
            (ao_off_a["q_aud"][:, :16] - ao_off_b["q_aud"][:, :16]).abs().max().item(),
        )
        assert off_diff < 1e-5, f"Non-zero tick offset broke Audio block-causality: {off_diff}"
        ft_slide = m_dev.forward_fusion_temporal(
            ao_a["q_aud"], ao_a["q_mask"], q_pos + 3000,
            vis_tok_a, vis_msk, vis_pos + 3000,
            pros_a, pros_msk, pros_pos + 3000,
        )
        assert float(ft_slide["mask_1hz"].sum().item()) > 0.0, "Sliding window ticks >= 3000 zeroed mask_1hz!"
        m_short = torch.zeros(1, 160, device=device)
        m_short[:, :85] = 1.0
        ao_sh = m_dev.forward_audio(mel_a[:, :160], m_short, aud_pos[:, :20])
        assert int(ao_sh["q_mask"].sum().item()) == 6
        ft_sh = m_dev.forward_fusion_temporal(
            ao_sh["q_aud"], ao_sh["q_mask"], q_pos[:, : ao_sh["q_aud"].shape[1]],
            vis_tok_a[:, :4], vis_msk[:, :4], vis_pos[:, :4],
            pros_a[:, :4], pros_msk[:, :4], pros_pos[:, :4],
        )
        assert float(ft_sh["mask_1hz"][0, 1].item()) == 0.0, "Phantom post-EOF active second detected!"
    print(f"[4/13] Hard Streaming Causality incl. Prosody tol=0 (Audio={aud_causal_diff:.2e}, Fusion={fus_causal_diff:.2e}, Tmp={tmp_causal_diff:.2e}): PASS")

    # 5. All-Masked Null/Sink Zero-NaN & Zero-Leak Audit (vis_mask=0 & pros_mask=0)
    with torch.no_grad():
        ft_zero1 = m_dev.forward_fusion_temporal(
            ao_a["q_aud"], ao_a["q_mask"], q_pos,
            torch.zeros_like(vis_tok_a), torch.zeros_like(vis_msk), vis_pos,
            torch.zeros_like(pros_a), torch.zeros_like(pros_msk), pros_pos,
        )
        ft_zero2 = m_dev.forward_fusion_temporal(
            ao_a["q_aud"], ao_a["q_mask"], q_pos,
            torch.full_like(vis_tok_a, 100.0), torch.zeros_like(vis_msk), vis_pos,
            torch.full_like(pros_a, -100.0), torch.zeros_like(pros_msk), pros_pos,
        )
        for k in ("h_fused", "logit_promo_t", "logit_start_t", "logit_end_t"):
            assert torch.isfinite(ft_zero1[k]).all(), f"NaN/Inf in {k} under vis_mask=0 & pros_mask=0!"
            d = (ft_zero1[k] - ft_zero2[k]).abs().max().item()
            assert d < 1e-6, f"Null/Sink leaked masked KV noise in {k}: diff={d}"
    print("[5/13] All-masked vis_mask=0 & pros_mask=0 Null/Sink zero-NaN & zero-leakage: PASS")

    # 6. Param-group wd=0, audio_qformer 1.0x split, train_aux_vis_promo_head toggle, EMA exclusion & dense-matrix SAM
    m_pg = MeguvizOmniV400Model(use_bn=False)
    grps_2a, _ = build_wave2_param_groups(m_pg, 2e-4, 0.10, include_vis_aux=True)
    id_to_wd = {id(p): g["weight_decay"] for g in grps_2a for p in g["params"]}
    id_to_sk = {id(p): g["sched_kind"] for g in grps_2a for p in g["params"]}
    dw_ids = _collect_dw_param_ids(m_pg)
    for n, p in m_pg.named_parameters():
        if n in ("prosody.in_mean", "prosody.in_inv_std"):
            assert not p.requires_grad, f"{n} must stay frozen stats!"
        elif n.startswith("train_aux_vis_promo_head."):
            assert p.requires_grad, f"{n} must be trainable in Phase 2A!"
        elif n.startswith("train_aux_"):
            assert not p.requires_grad, f"{n} must be frozen in Wave 2!"
        else:
            assert p.requires_grad and id(p) in id_to_wd
            if n.startswith("vision.backbone.") or (not _is_matrix_weight(n, p, dw_ids)):
                assert id_to_wd[id(p)] == 0.0, f"Non-zero weight decay on {n}: {id_to_wd[id(p)]}"
            if n.startswith("audio.qformer."):
                assert id_to_sk[id(p)] == "default", f"audio.qformer wrongly throttled as {id_to_sk[id(p)]}!"
            elif n.startswith("audio."):
                assert id_to_sk[id(p)] == "audio_pretrained", f"audio pretrained missing throttle: {n}"
    ema_test = VramMultiEmaSoupV320(m_pg, decays=(0.99,), exclude_prefixes=("train_aux_",))
    assert not any(k.startswith("train_aux_") for k in ema_test.tracks[0]), "EMA leaked train_aux_*!"

    grps_2c, _ = build_wave2_param_groups(m_pg, 5e-5, 0.10, include_vis_aux=False)
    for n, p in m_pg.named_parameters():
        if n.startswith("train_aux_"):
            assert not p.requires_grad, f"{n} must be frozen in Phase 2C QAT!"
    sam_names = [
        n for n, p in m_pg.named_parameters()
        if p.requires_grad and (not n.startswith("train_aux_")) and _is_matrix_weight(n, p, dw_ids)
    ]
    for bad in ("cross_gate", "k_null", "mod_emb", "slot_queries", "chunk_queries", "local_pos_emb", "res_tier_emb", "train_aux_"):
        assert not any(bad in s for s in sam_names), f"Forbidden param in QAT SAM: {bad}"
    assert all(id(dict(m_pg.named_parameters())[s]) not in dw_ids for s in sam_names), "DW conv leaked into QAT SAM!"
    print(f"[6/13] Param-groups (wd=0 non-matrix/MNv4, audio_qformer=1.0x, vis_aux toggle, EMA clean, SAM={len(sam_names)} dense matrices): PASS")

    # 7. V7 Safe Focal Loss (n_pos=0) + V1 aud_drop Isolation + V8 Stratified Sampler
    fl_zero = _gaussian_focal_loss(torch.randn(4, 60), torch.zeros(4, 60), torch.ones(4, 60))
    assert torch.isfinite(fl_zero) and float(fl_zero.item()) < 1.0, f"n_pos=0 focal loss spiked: {fl_zero.item()}"

    b_iso = copy.deepcopy(b_sm)
    b_iso["has_vis_in_seg"] = torch.tensor([1.0, 0.0, 1.0, 1.0], device=device)
    b_drop = apply_modality_dropout(b_iso, {"vis_drop": 0.0, "aud_drop": 1.0, "prosody_drop": 0.0})
    assert float(b_drop["aud_keep"][1].item()) == 1.0, "aud_drop fired on has_vis_in_seg==0 row!"
    assert float(b_drop["aud_keep"][0].item()) == 0.0 and float(b_drop["pros_mask"][0].sum().item()) == 0.0, "aud_drop failed to zero pros_mask!"
    # Test noise_bank respects active_mask=aud_keep
    nb = GpuVramNoiseBankV400(device)
    nb.init_synthetic(seconds=4)
    w_test = torch.zeros(2, 16000, device=device)
    w_test[1] = 0.2
    w_aug = nb.augment_batch(w_test, prob=1.0, snr_db_range=(18.0, 22.0), active_mask=torch.tensor([0.0, 1.0], device=device))
    assert float(w_aug[0].abs().max().item()) == 0.0, "Noise bank injected noise into muted aud_keep==0 row!"
    # Test pauc_bank rejects aud_keep==0 negatives and loss_onset_pauc/start/end are 0 when all rows muted
    pb_iso = VramHardNegBankPaucV320(device, bank_cap=512, min_fill=16, hard_neg_topk_frac=0.25, tau_clamp=(-4.0, 6.0), read_before_push=True)
    b_all_mute = copy.deepcopy(b_sm)
    b_all_mute["aud_keep"] = torch.zeros(4, device=device)
    out_m = _run_model_on_window_batch(m_grad.eval(), b_all_mute, mel_ext=None, training=False, return_vis_aux=True)
    ld_m = compute_wave2_multimodal_loss(out_m, b_all_mute, pauc_bank=pb_iso, pauc_weight=0.20, onset_pauc_weight=0.12, vis_aux_weight=0.20)
    assert pb_iso.filled == 0, f"Muted aud_keep==0 rows contaminated pauc_bank: filled={pb_iso.filled}"
    assert float(ld_m["loss_start"].item()) == 0.0 and float(ld_m["loss_end"].item()) == 0.0 and float(ld_m["loss_onset_pauc"].item()) == 0.0

    # V8 Stratified sampler quota verification at bs=32
    syn_recs = (
        [{"sup_tier": TIER0_CLEAN_HN, "label": "CLEAN"} for _ in range(100)]
        + [{"sup_tier": TIER0_CLEAN_HN, "label": "HN3"} for _ in range(40)]
        + [{"sup_tier": TIER1_BSB_GOLD, "label": "BSB"} for _ in range(100)]
        + [{"sup_tier": TIER2_DM_DOUBLE, "label": "DM"} for _ in range(20)]
    )
    smp = _StratifiedMixedResStepBatchSampler(syn_recs, batch_size=32, n_steps=5, seed=401)
    assert smp.quotas == {"clean": 12, "hn": 5, "tier1": 13, "tier23": 2}, f"Wrong stratified quotas: {smp.quotas}"
    first_b = next(iter(smp))
    assert len(first_b) == 32
    print("[7/13] V7 n_pos=0 focal safety + V1 aud_drop full isolation + V8 stratified bs=32 quotas: PASS")

    # 8. L5.3 QConv/QLinear/QEmb QAT == MGVZ12 Pack Exact Parity + Zero `train_aux_*` + Prosody/mod_emb Inclusion
    plans = dict(build_v400_lardo_plans(model))
    ov_105 = plans["av_105_u4"]
    m_qat = copy.deepcopy(model).eval()
    for mn, mod in m_qat.named_modules():
        wkey = f"{mn}.weight"
        if wkey in ov_105 and hasattr(mod, "quant_mode"):
            mod.quant_mode = ov_105[wkey]
    set_v230_qat_mode(m_qat, True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bp = td_p / "l53_check.mgvz"
        pack_rep = pack_mgvz12_bundle(m_qat, bp, tensor_codec_overrides=ov_105, gs=64)
        _, sd_unp = unpack_mgvz12_state_dict(bp)
        assert not any(k.startswith("train_aux_") for k in sd_unp), "train_aux_* (incl. vis_promo_head) leaked into MGVZ12!"
        for req_k in ("prosody.in_mean", "prosody.in_inv_std", "fusion.mod_emb_aud", "fusion.mod_emb_vis", "fusion.mod_emb_pro"):
            assert req_k in sd_unp, f"Required v4.0.1 tensor missing from MGVZ12: {req_k}"
        assert "w8_cout" in pack_rep["codec_counts"]
        max_l53 = 0.0
        for mn, mod in m_qat.named_modules():
            if isinstance(mod, (QConv1dV230, QConv2dV230)):
                wkey = f"{mn}.weight"
                if wkey in sd_unp:
                    eff = mod._eff_weight().detach().cpu().float()
                    if mod.groups > 1 or eff.numel() < 4096 or ov_105.get(wkey) == "fp16":
                        eff = eff.half().float()
                    max_l53 = max(max_l53, (eff - sd_unp[wkey].float()).abs().max().item())
            elif isinstance(mod, (QLinearV230, QEmbeddingV230)):
                wkey = f"{mn}.weight"
                if wkey in sd_unp:
                    mode = ov_105.get(wkey, mod.quant_mode)
                    if mod.weight.numel() < 4096 or mode == "fp16":
                        eff = mod.weight.detach().cpu().float().half().float()
                    else:
                        eff = _fake_quant_tensor(mod.weight.detach().cpu(), mode, mod.gs, mod.any4_lut).float()
                    max_l53 = max(max_l53, (eff - sd_unp[wkey].float()).abs().max().item())
        assert max_l53 < 1e-5, f"L5.3 QAT vs MGVZ12 pack mismatch: {max_l53}"
        m_bn_test = MeguvizOmniV400Model(use_bn=True).eval()
        for m in m_bn_test.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.num_batches_tracked.fill_(100000)
        pack_mgvz12_bundle(m_bn_test, td_p / "bn_autofuse.mgvz", gs=64)
    print(f"[8/13] L5.3 QAT==Pack parity (diff={max_l53:.2e}) + 0-byte train_aux_* + v4.0.1 tensor inclusion: PASS")

    # 9, 10, 11, 12. 3-Skeleton Opset-17 Export (`cross_gate=0.65`, `gate_beta=1.5` + non-degenerate trained-like norms/biases),
    #                100% Tensor Binding, Negative-Perturbation Proof, Bit-Exact Rehydration, P1<1e-5, L32 ZIP!
    m_exp = copy.deepcopy(model).eval()
    g_exp = torch.Generator().manual_seed(401)
    with torch.no_grad():
        for n_p, p_t in m_exp.named_parameters():
            if not n_p.startswith("train_aux_") and (n_p.endswith(".bias") or "norm" in n_p):
                p_t.add_(torch.randn(p_t.shape, generator=g_exp, dtype=p_t.dtype) * 0.05)
        m_exp.audio.qformer.gate_beta.fill_(1.5)
        for bi, blk in enumerate(m_exp.fusion.blocks):
            if blk.has_cross_attn:
                blk.cross_gate.fill_(0.65 if bi == 1 else 0.45)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep_105 = export_v400_av_plugin_bundle(copy.deepcopy(m_exp), td_p / "av105", plan_name="av_105_u4", verify_rehydrate=True)
        rep_112 = export_v400_av_plugin_bundle(copy.deepcopy(m_exp), td_p / "av112", plan_name="av_112_u4", verify_rehydrate=True)
        rep_120 = export_v400_av_plugin_bundle(copy.deepcopy(m_exp), td_p / "av120", plan_name="av_120_u4", verify_rehydrate=True)
        for tag, rep, cap in (
            ("av_105_u4", rep_105, MAX_AV_RANDOM_WEIGHT_SAFE_MIB),
            ("av_112_u4", rep_112, 11.50),
            ("av_120_u4", rep_120, MAX_AV_PLUGIN_ZIP_MIB),
        ):
            assert rep["all_ci_pass"], f"Export CI gate failed in {tag}: {rep}"
            assert rep["binding"]["unbound_count"] == 0, f"Unbound tensors in {tag}: {rep['binding']}"
            for gname, fdict in rep["forb"].items():
                assert not fdict, f"Forbidden ONNX ops in {tag}/{gname}: {fdict}"
            for gname, rinfo in rep["rehydrate"].items():
                assert rinfo["init_max_diff"] == 0.0 and rinfo["ort_u32_xor"] == 0, f"Rehydration drift in {tag}/{gname}: {rinfo}"
            assert rep["zip_mib"] <= cap, f"L32 random-weight ZIP overrun in {tag}: {rep['zip_mib']} > {cap} MiB"
        print(f"[9/13] 3-Skeleton Opset-17 Forb={{}} + 100% Binding ({rep_105['binding']['bound_unique']}/{rep_105['binding']['mgvz_total']} at cross_gate=0.65, gate_beta=1.5) + Static Dims: PASS")

        # 10. Negative-Perturbation Rehydration Proof (proves ZERO inline constant-folding on sensitive params!)
        d105 = td_p / "av105"
        bmaps = json.loads((d105 / "av_skel_bind_map.json").read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1

        m_pert = copy.deepcopy(m_exp).eval()
        with torch.no_grad():
            m_pert.audio.qformer.gate_beta.fill_(3.2)
            m_pert.fusion.blocks[1].cross_gate.fill_(-0.75)
            m_pert.fusion.mod_emb_vis.add_(0.5)
            m_pert.prosody.in_mean.add_(1.5)
        pert_mgvz = td_p / "perturbed.mgvz"
        pack_mgvz12_bundle(m_pert, pert_mgvz, tensor_codec_overrides=ov_105, gs=64)

        aud_re = rehydrate_onnx_from_mgvz12(d105 / "v400_audio_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_audio_fp32.skel.onnx"])
        aud_re_p = rehydrate_onnx_from_mgvz12(d105 / "v400_audio_fp32.skel.onnx", pert_mgvz, bmaps["v400_audio_fp32.skel.onnx"])
        vis_re = rehydrate_onnx_from_mgvz12(d105 / "v400_vision_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_vision_fp32.skel.onnx"])
        ft_re = rehydrate_onnx_from_mgvz12(d105 / "v400_fusion_temporal_fp32.skel.onnx", d105 / "bundle_v12_omni_av.mgvz", bmaps["v400_fusion_temporal_fp32.skel.onnx"])
        ft_re_p = rehydrate_onnx_from_mgvz12(d105 / "v400_fusion_temporal_fp32.skel.onnx", pert_mgvz, bmaps["v400_fusion_temporal_fp32.skel.onnx"])

        s_aud = ort.InferenceSession(aud_re, sess_options=so, providers=["CPUExecutionProvider"])
        s_aud_p = ort.InferenceSession(aud_re_p, sess_options=so, providers=["CPUExecutionProvider"])
        s_vis = ort.InferenceSession(vis_re, sess_options=so, providers=["CPUExecutionProvider"])
        s_ft = ort.InferenceSession(ft_re, sess_options=so, providers=["CPUExecutionProvider"])
        s_ft_p = ort.InferenceSession(ft_re_p, sess_options=so, providers=["CPUExecutionProvider"])

        rng = np.random.default_rng(42)
        mel_p = rng.standard_normal((1, 256, 80)).astype(np.float32)
        mk_p = np.ones((1, 256), dtype=np.float32)
        ap_p = (np.arange(32, dtype=np.int64) * 4)[None, :]
        qa_0 = s_aud.run(None, {"mel": mel_p, "mel_mask": mk_p, "aud_pos_ids": ap_p})[0]
        qa_1 = s_aud_p.run(None, {"mel": mel_p, "mel_mask": mk_p, "aud_pos_ids": ap_p})[0]
        aud_pert_diff = float(np.abs(qa_0 - qa_1).max())

        ft_feed_p = {
            "q_aud": qa_0,
            "q_aud_mask": np.ones((1, 16), dtype=np.float32),
            "q_aud_pos": (np.arange(16, dtype=np.int64) * 8)[None, :],
            "vis_tok": rng.standard_normal((1, 8, 256)).astype(np.float32),
            "vis_mask": np.ones((1, 8), dtype=np.float32),
            "vis_pos": np.array([[25, 25, 25, 25, 75, 75, 75, 75]], dtype=np.int64),
            "pros_feat": rng.standard_normal((1, 6, 8)).astype(np.float32),
            "pros_mask": np.ones((1, 6), dtype=np.float32),
            "pros_pos": ((np.arange(6, dtype=np.int64) + 1) * 25)[None, :],
        }
        ft_0 = s_ft.run(None, ft_feed_p)[0]
        ft_1 = s_ft_p.run(None, ft_feed_p)[0]
        ft_pert_diff = float(np.abs(ft_0 - ft_1).max())
        assert aud_pert_diff > 1e-4 and ft_pert_diff > 1e-4, (
            f"Negative-perturbation rehydration FAILED (inline constant-folding leak!): aud={aud_pert_diff}, ft={ft_pert_diff}"
        )
        print(f"[10/13] Negative-Perturbation Rehydration Proof (gate_beta diff={aud_pert_diff:.3e}, cross_gate/mod_emb/prosody diff={ft_pert_diff:.3e}): PASS")

        # 11. Adversarial P1 pad-invariance + Dynamic Shapes (T=40..6000, Tier-V0 & V1) on Rehydrated ORT
        mel_valid = rng.standard_normal((1, 400, 80)).astype(np.float32)
        m1000 = np.concatenate([mel_valid, rng.standard_normal((1, 600, 80)).astype(np.float32) * 5.0], axis=1)
        m1024 = np.concatenate([mel_valid, rng.standard_normal((1, 624, 80)).astype(np.float32) * 5.0], axis=1)
        mk1000 = np.zeros((1, 1000), dtype=np.float32); mk1000[:, :400] = 1.0
        mk1024 = np.zeros((1, 1024), dtype=np.float32); mk1024[:, :400] = 1.0
        p125 = (np.arange(125, dtype=np.int64) * 4)[None, :]
        p128 = (np.arange(128, dtype=np.int64) * 4)[None, :]
        qa_125, qm_125, vp_125 = s_aud.run(None, {"mel": m1000, "mel_mask": mk1000, "aud_pos_ids": p125})
        qa_128, qm_128, vp_128 = s_aud.run(None, {"mel": m1024, "mel_mask": mk1024, "aud_pos_ids": p128})
        assert qa_125.shape == (1, 64, 256) and qa_128.shape == (1, 64, 256)
        p1_aud = max(
            float(np.abs(qa_125[:, :28] - qa_128[:, :28]).max()),
            float(np.abs(vp_125[:, :50] - vp_128[:, :50]).max()),
            float(np.abs(qa_125[:, 28:]).max()),
        )
        assert p1_aud < 1e-5, f"Audio ONNX P1 failed: {p1_aud}"

        v0_a = rng.standard_normal((2, 3, 90, 160)).astype(np.float32)
        v0_b = v0_a.copy(); v0_b[1] = 5.0
        c0 = build_2d_coord_grid(3, 5, torch.device("cpu")).expand(2, -1, -1).numpy()
        o_v0_a = s_vis.run(None, {"images": v0_a, "coords_2d": c0, "res_tier_id": np.zeros(2, np.int64), "vis_mask": np.array([1.0, 0.0], np.float32)})[0]
        o_v0_b = s_vis.run(None, {"images": v0_b, "coords_2d": c0, "res_tier_id": np.zeros(2, np.int64), "vis_mask": np.array([1.0, 0.0], np.float32)})[0]
        p1_vis = max(float(np.abs(o_v0_a[0] - o_v0_b[0]).max()), float(np.abs(o_v0_b[1]).max()))
        v1_x = rng.standard_normal((1, 3, 144, 256)).astype(np.float32)
        c1 = build_2d_coord_grid(5, 8, torch.device("cpu")).numpy()
        o_v1 = s_vis.run(None, {"images": v1_x, "coords_2d": c1, "res_tier_id": np.ones(1, np.int64), "vis_mask": np.ones(1, np.float32)})[0]
        assert o_v1.shape == (1, 4, 256) and np.all(np.isfinite(o_v1)) and p1_vis < 1e-5

        qp = (np.arange(64, dtype=np.int64) * 8)[None, :]
        vt_1 = rng.standard_normal((1, 8, 256)).astype(np.float32)
        vt_2 = vt_1.copy(); vt_2[:, 4:, :] = 5.0
        vm = np.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.float32)
        vp = np.array([[50, 50, 50, 50, 150, 150, 150, 150]], dtype=np.int64)
        pf_1 = rng.standard_normal((1, 10, 8)).astype(np.float32)
        pf_2 = pf_1.copy(); pf_2[:, 5:, :] = 5.0
        pm = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.float32)
        pp = ((np.arange(10, dtype=np.int64) + 1) * 25)[None, :]
        ft1 = s_ft.run(None, {"q_aud": qa_125, "q_aud_mask": qm_125, "q_aud_pos": qp, "vis_tok": vt_1, "vis_mask": vm, "vis_pos": vp, "pros_feat": pf_1, "pros_mask": pm, "pros_pos": pp})
        ft2 = s_ft.run(None, {"q_aud": qa_128, "q_aud_mask": qm_128, "q_aud_pos": qp, "vis_tok": vt_2, "vis_mask": vm, "vis_pos": vp, "pros_feat": pf_2, "pros_mask": pm, "pros_pos": pp})
        p1_ft = max(float(np.abs(a - b).max()) for a, b in zip(ft1, ft2))
        assert p1_ft < 1e-5, f"Fusion+Temporal ONNX P1 failed: {p1_ft}"

        o_sh = s_aud.run(None, {
            "mel": rng.standard_normal((2, 40, 80)).astype(np.float32),
            "mel_mask": np.ones((2, 40), dtype=np.float32),
            "aud_pos_ids": np.broadcast_to((np.arange(5, dtype=np.int64) * 4)[None, :], (2, 5)).copy(),
        })
        assert o_sh[0].shape == (2, 4, 256) and np.all(np.isfinite(o_sh[0]))
        o_60s = s_aud.run(None, {
            "mel": rng.standard_normal((2, 6000, 80)).astype(np.float32),
            "mel_mask": np.ones((2, 6000), dtype=np.float32),
            "aud_pos_ids": np.broadcast_to((np.arange(750, dtype=np.int64) * 4)[None, :], (2, 750)).copy(),
        })
        assert o_60s[0].shape == (2, 376, 256) and np.all(np.isfinite(o_60s[0]))
        o_ft60 = s_ft.run(None, {
            "q_aud": o_60s[0], "q_aud_mask": o_60s[1],
            "q_aud_pos": np.broadcast_to((np.arange(376, dtype=np.int64) * 8)[None, :], (2, 376)).copy(),
            "vis_tok": rng.standard_normal((2, 16, 256)).astype(np.float32),
            "vis_mask": np.ones((2, 16), dtype=np.float32),
            "vis_pos": np.broadcast_to((np.arange(16, dtype=np.int64) * 180)[None, :], (2, 16)).copy(),
            "pros_feat": rng.standard_normal((2, 120, 8)).astype(np.float32),
            "pros_mask": np.ones((2, 120), dtype=np.float32),
            "pros_pos": np.broadcast_to(((np.arange(120, dtype=np.int64) + 1) * 25)[None, :], (2, 120)).copy(),
        })
        assert o_ft60[0].shape == (2, 60) and np.all(np.isfinite(o_ft60[0]))
        print(f"[11/13] Bit-Exact Rehydration + Dynamic(B=2,T=40..6000) + Tier-V0/V1 + P1 (aud={p1_aud:.2e}, vis={p1_vis:.2e}, ft={p1_ft:.2e}): PASS")

        # 12. Temp-dir unpack of final DEFLATE-9 ZIP + allowlist & tensor finiteness check
        unpack_dir = td_p / "zip_unpack_check"
        with zipfile.ZipFile(rep_120["zip_path"], "r") as zf:
            names = sorted(zf.namelist())
            assert names == sorted(PACK1_BOOTABLE_FILE_ALLOWLIST_V400), f"ZIP allowlist mismatch: {names}"
            zf.extractall(unpack_dir)
        _, sd_zip = unpack_mgvz12_state_dict(unpack_dir / "bundle_v12_omni_av.mgvz")
        assert all(torch.isfinite(v).all() for v in sd_zip.values()), "Non-finite tensor inside unpacked ZIP MGVZ12!"
        print(
            f"[12/13] L32 Real DEFLATE-9 6-File Pack-1 ZIP Budget + Temp-Dir Unpack: "
            f"av_105={rep_105['zip_mib']:.4f}, av_112={rep_112['zip_mib']:.4f}, av_120={rep_120['zip_mib']:.4f} MiB (<= {MAX_AV_PLUGIN_ZIP_MIB}): PASS"
        )

    # 13. Clopper-Pearson Exact Order Statistics (N=281) + Strict Causal <2s Bin Audit (ZERO pre-start bin 14!)
    cp5 = _clopper_pearson_order_thr(np.arange(281, dtype=np.float64), target_fpr=0.05, confidence=0.95)
    cp25 = _clopper_pearson_order_thr(np.arange(281, dtype=np.float64), target_fpr=0.025, confidence=0.95)
    assert cp5["k_exceed"] == 7 and abs(cp5["q_eff"] - 0.975) < 1e-4 and cp5["conf_true_le_target"] >= 0.97, f"Bad CP 5%: {cp5}"
    assert cp25["k_exceed"] == 2 and cp25["q_eff"] >= 0.992 and cp25["conf_true_le_target"] >= 0.97, f"Bad CP 2.5%: {cp25}"

    sc_arr = np.full((60,), -5.0, dtype=np.float64)
    sc_arr[14] = 50.0  # Pre-start bin 14 (14..15s) MUST NEVER count for st=15.0!
    hits_pre = _extract_strict_causal_onset_peaks(
        sc_arr, np.ones((60,), dtype=bool), 0.0,
        np.array([15.0, -1, -1, -1]), np.array([45.0, -1, -1, -1]),
        np.array([1.0, 99, 99, 99]), np.array([1.0, 0, 0, 0]), window_sec=2.0,
    )
    assert len(hits_pre) == 1 and hits_pre[0][0] == -5.0, f"Strict causal <2s leaked pre-start bin 14: {hits_pre}"
    sc_arr[15] = 4.25
    hits_ok = _extract_strict_causal_onset_peaks(
        sc_arr, np.ones((60,), dtype=bool), 0.0,
        np.array([15.0, -1, -1, -1]), np.array([45.0, -1, -1, -1]),
        np.array([1.0, 99, 99, 99]), np.array([1.0, 0, 0, 0]), window_sec=2.0,
    )
    assert len(hits_ok) == 1 and abs(hits_ok[0][0] - 4.25) < 1e-6, f"Strict causal <2s missed bin 15: {hits_ok}"
    print(f"[13/13] Clopper-Pearson exact (N=281 -> k5={cp5['k_exceed']}, k2.5={cp25['k_exceed']}) + Zero Bin-14 Causal <2s Eval: PASS")

    print(f"\nALL 13/13 OMNI-CAC {V400_VERSION_TAG} PRE-FLIGHT AUDIT GATES PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
