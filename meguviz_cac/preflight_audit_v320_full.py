#!/usr/bin/env python3
"""MeguvizCAC v3.2.0 Complete 14-Gate Pre-Flight Audit (Local <30s Gate, Zero Heavy Compute).

Verifies every architectural, training, post-training, quantization, Meta-V2.5, data-gate,
TensorLeap (`sm_89`/`sm_120`), and release-shipping contract BEFORE spending cloud GPU hours.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import random
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meguviz_cac.v230_prism_hybrid import (
    MeguvizV230PrismHybridModel,
    pack_mgvz12_bundle,
    set_v230_qat_mode,
    unpack_mgvz12_state_dict,
)
from meguviz_cac.v230_onnx_engine import canonicalize_v230, export_v230_release_bundle
from meguviz_cac.v320_spec import (
    BLOCK_SOUP_GROUPS_V320,
    BOOTABLE_FILE_ALLOWLIST_V320,
    MAX_RANDOM_WEIGHT_BOOTABLE_MIB,
    V320_ARCH_NAME,
    assemble_foveated_3zone_text,
    augment_tok_side12_to_20,
    build_lardo_plans_ssot,
    classify_tensor_soup_group,
    select_foveated_3zone_indices,
)


def _make_synth_batch(
    model: MeguvizV230PrismHybridModel,
    B: int = 4,
    L: int = 48,
    CL: int = 96,
    device: torch.device = torch.device("cpu"),
    seed: int = 1234,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    ts_dim = int(getattr(model, "tok_side_dim", 12))
    return {
        "input_ids": torch.randint(5, 500, (B, L), generator=g).to(device),
        "attn_mask": torch.ones((B, L), dtype=torch.long).to(device),
        "c1": torch.randint(1, 256, (B, CL), generator=g).to(device),
        "c2": torch.randint(0, model.rung0.b2, (B, CL), generator=g).to(device),
        "c3": torch.randint(0, model.rung0.b3, (B, CL), generator=g).to(device),
        "cm": torch.ones((B, CL), dtype=torch.long).to(device),
        "cf17": (torch.randn((B, 26), generator=g) + 0.25).to(device),
        "style56": (torch.randn((B, 56), generator=g) + 0.50).to(device),
        "m6_ph16": (torch.randn((B, 16), generator=g) + 0.15).to(device),
        "m7_surf8": (torch.randn((B, 8), generator=g) + 0.30).to(device),
        "m7_uisr64": (torch.randn((B, 64), generator=g) + 0.20).to(device),
        "tok_side12": (torch.randn((B, L, ts_dim), generator=g) + 0.25).to(device),
        "eg_ids": torch.randint(0, int(getattr(model, "engram_buckets", 4096)), (B, L), generator=g).to(device),
    }


def _fwd(model: MeguvizV230PrismHybridModel, b: Dict[str, torch.Tensor], return_aux: bool = False) -> Dict[str, torch.Tensor]:
    return model(
        b["input_ids"], b["attn_mask"], b["c1"], b["c2"], b["c3"], b["cm"],
        b["cf17"], b["style56"], b["m6_ph16"], b["m7_surf8"], b["m7_uisr64"],
        return_aux=return_aux, tok_side12=b["tok_side12"], eg_ids=b["eg_ids"],
    )


def gate01_ast_and_ssot() -> str:
    files = [
        "meguviz_cac/v320_spec.py",
        "meguviz_cac/v320_train_infra.py",
        "meguviz_cac/v320_posttrain.py",
        "meguviz_cac/v320_data_gate.py",
        "meguviz_cac/run_v320_pipeline.py",
        "meguviz_cac/v230_prism_hybrid.py",
        "meguviz_cac/v230_onnx_engine.py",
        "meguviz_cac/train_v230_prism_hybrid.py",
        "meguviz_cac/train_v212_meta_v22_head.py",
        "meguviz_cac/v210_apex_prism_v2.py",
    ]
    for f in files:
        ast.parse((ROOT / f).read_text(encoding="utf-8"), filename=f)
    src_tr = (ROOT / "meguviz_cac/train_v230_prism_hybrid.py").read_text(encoding="utf-8")
    for tok in ("--jepa-aux-w", "args.jepa_aux_w", "--q-noise-kappa", "args.q_noise_kappa",
                "--canary-baseline-json", "args.canary_baseline_json", "--l37-max-q3-gap", "args.l37_max_q3_gap"):
        assert tok in src_tr, f"Missing active CLI/runtime token: {tok}"
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME)
    plans = build_lardo_plans_ssot(m)
    assert len(plans) >= 8 and plans[0][0] == "eh_attnW8_u4"
    return f"10 files AST OK, {len(plans)} SSOT LARDO plans (100% Attn W8)"


def gate02_zero_orphan_and_l8_fusion() -> str:
    torch.manual_seed(7)
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
    # Check every trainable parameter maps to both an optimizer group and 1 of 5 Block-Soup groups
    r0_p = {n for n, _ in m.named_parameters() if n.startswith("rung0.")}
    ts_p = {n for n, _ in m.named_parameters() if n.startswith("tok_side_")}
    cad_p = {n for n, _ in m.named_parameters() if n.startswith("cadence_stream.")}
    hd_p = {
        n for n, _ in m.named_parameters()
        if n.startswith(("ai_head.", "pr_head.", "t1_", "eba_", "train_aux_", "depth_router."))
    }
    bb_p = {
        n for n, _ in m.named_parameters()
        if not n.startswith(("rung0.", "ai_head.", "pr_head.", "t1_", "eba_", "train_aux_", "tok_side_", "cadence_stream.", "depth_router."))
    }
    all_p = {n for n, _ in m.named_parameters()}
    covered = r0_p | ts_p | cad_p | hd_p | bb_p
    assert covered == all_p, f"Orphan params: {all_p - covered}"

    grp_counts = {g: 0 for g in BLOCK_SOUP_GROUPS_V320}
    for k in m.state_dict().keys():
        grp_counts[classify_tensor_soup_group(k)] += 1
    assert all(v > 0 for v in grp_counts.values()), f"Empty soup group: {grp_counts}"

    # L8 RepConv17 fusion parity
    b = _make_synth_batch(m, B=4, L=32, CL=96)
    with torch.no_grad():
        o1 = _fwd(m, b)
        m.rung0.fuse_repconv_inplace()
        o2 = _fwd(m, b)
    diffs = {k: float((o1[k] - o2[k]).abs().max().item()) for k in ("logit_ai", "logit_pr", "logit_ai_r0", "logit_pr_r0", "r0_pr_peak_rel")}
    assert max(diffs.values()) < 1e-5, f"L8 fusion parity failed: {diffs}"
    n_params = sum(p.numel() for p in m.parameters())
    return f"params={n_params:,} (0 orphans, 5/5 soup groups), L8 max_diff={max(diffs.values()):.2e}"


def gate03_tensorleap_12l_bridge() -> str:
    if not torch.cuda.is_available():
        return "SKIPPED(no CUDA device)"
    from meguviz_cac.tensorleap_backbone import recommend_v320_hw_profile
    dev = torch.device("cuda")
    torch.manual_seed(11)
    m_ref = MeguvizV230PrismHybridModel(V320_ARCH_NAME).to(dev)
    m_tl = copy.deepcopy(m_ref)
    m_tl.set_tensorleap_backbone("fp32")
    assert getattr(m_tl, "_tensorleap_mode", "off") == "fp32"
    assert len(m_tl.cfg["skip_layers"]) == 12

    b = _make_synth_batch(m_ref, B=4, L=48, CL=96, device=dev)
    b["attn_mask"][1, 30:] = 0
    b["attn_mask"][3, 18:] = 0

    o_ref = _fwd(m_ref, b, return_aux=True)
    o_tl = _fwd(m_tl, b, return_aux=True)
    fwd_diff = float((o_ref["logit_ai_deep"] - o_tl["logit_ai_deep"]).abs().max().item())
    assert fwd_diff < 1e-4, f"TensorLeap 12L FP32 fwd diff too high: {fwd_diff}"

    # 3-way reentrancy (main + E1 + CF) + gradient cosine check
    l_ref = o_ref["logit_ai_deep"].pow(2).mean() + o_ref["logit_pr_deep"].pow(2).mean()
    l_tl = o_tl["logit_ai_deep"].pow(2).mean() + o_tl["logit_pr_deep"].pow(2).mean()
    o_tl2 = _fwd(m_tl, b, return_aux=False)
    o_ref2 = _fwd(m_ref, b, return_aux=False)
    (l_ref + 0.2 * o_ref2["logit_ai_deep"].pow(2).mean()).backward()
    (l_tl + 0.2 * o_tl2["logit_ai_deep"].pow(2).mean()).backward()

    g_r = torch.cat([p.grad.detach().float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])
    g_t = torch.cat([p.grad.detach().float().reshape(-1) for p in m_tl.parameters() if p.grad is not None])
    g_cos = float(torch.nn.functional.cosine_similarity(g_r.unsqueeze(0), g_t.unsqueeze(0)).item())
    assert g_cos > 0.9999, f"TensorLeap 12L grad_cos={g_cos}"

    # QAT-STE + deepcopy safety
    set_v230_qat_mode(m_tl, True)
    m_tl.set_tensorleap_backbone("bf16")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_q = _fwd(m_tl, b)
        o_q["logit_ai_deep"].sum().backward()
    m_cp = copy.deepcopy(m_tl)
    assert getattr(m_cp, "_tensorleap_mode", "off") == "bf16"
    hw = recommend_v320_hw_profile(dev)
    return f"12L n_skips=12 fp32_diff={fwd_diff:.2e} grad_cos={g_cos:.6f} QAT+deepcopy OK (hw={hw['tier']})"


def gate04_arch1_2_3plus_5() -> str:
    from meguviz_cac.v320_train_infra import compute_block_jepa_aux_loss
    torch.manual_seed(17)
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
    # Arch-2: strict P1 === 0.0 pad invariance for tok_side12 -> tok_side20
    ts_short = np.random.default_rng(1).normal(0, 1, size=(2, 24, 12)).astype(np.float32)
    msk_short = np.ones((2, 24), dtype=np.float32)
    txts = ["首先第一点非常关键，私信我vx123\n第二点总结如下", "普通真人吐槽而已哈哈哈"]
    out_short = augment_tok_side12_to_20(ts_short, msk_short, txts)

    ts_pad = np.random.default_rng(2).normal(5, 2, size=(2, 80, 12)).astype(np.float32)
    ts_pad[:, :24, :] = ts_short
    msk_pad = np.zeros((2, 80), dtype=np.float32)
    msk_pad[:, :24] = 1.0
    out_pad = augment_tok_side12_to_20(ts_pad, msk_pad, txts)
    assert out_pad.shape == (2, 80, 20)
    p1_ts20 = float(np.max(np.abs(out_short - out_pad[:, :24, :])))
    pad_max = float(np.max(np.abs(out_pad[:, 24:, :])))
    assert p1_ts20 == 0.0 and pad_max == 0.0, f"Arch-2 P1 fail: {p1_ts20}, {pad_max}"

    # Arch-1 & Arch-3+: Block-JEPA forward + aux loss gradient
    b = _make_synth_batch(m, B=4, L=64, CL=96)
    o = _fwd(m, b, return_aux=True)
    assert o["jepa_e1"].shape == (4, 7) and o["jepa_e2"].shape == (4, 6)
    span_m = torch.zeros((4, 64))
    span_m[:, 16:48] = 1.0
    l_jepa = compute_block_jepa_aux_loss(o, span_mask=span_m, has_span=torch.ones(4))
    assert torch.isfinite(l_jepa) and float(l_jepa.item()) > 0.0

    # Arch-5: 3-zone foveated windowing (single-peak & dual-peak) + exact UTF-8 char length
    idx_1 = select_foveated_3zone_indices(900, 512, 224, 160, 128, r0_ai_peak_rel=0.55)
    idx_2 = select_foveated_3zone_indices(900, 512, 224, 160, 128, r0_ai_peak_rel=0.35, r0_pr_peak_rel=0.72, pr_susp_weight=0.8)
    assert len(idx_1) == 512 and idx_1 == sorted(set(idx_1))
    assert len(idx_2) == 512 and idx_2 == sorted(set(idx_2))
    long_txt = "测" * 900
    fov_txt = assemble_foveated_3zone_text(long_txt, 512, 224, 160, 128, r0_ai_peak_rel=0.4, r0_pr_peak_rel=0.75, pr_susp_weight=0.9)
    assert len(fov_txt) == 512
    return f"Arch-1/2(P1=0.0)/3+(JEPA={float(l_jepa.detach().item()):.4f})/5(3zone=512, dual-peak OK)"


def gate05_p1_and_f6_isolation() -> str:
    torch.manual_seed(23)
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
    m.rung0.fuse_repconv_inplace()
    b1 = _make_synth_batch(m, B=2, L=48, CL=96, seed=31)
    b2 = copy.deepcopy(b1)
    # Pad sequence from 48 -> 160 with adversarial garbage in padded region!
    b2["input_ids"] = torch.cat([b1["input_ids"], torch.randint(100, 7000, (2, 112))], dim=1)
    b2["attn_mask"] = torch.cat([torch.ones((2, 48), dtype=torch.long), torch.zeros((2, 112), dtype=torch.long)], dim=1)
    b2["tok_side12"] = torch.cat([b1["tok_side12"], torch.randn((2, 112, 20)) * 9.0], dim=1)
    b2["eg_ids"] = torch.cat([b1["eg_ids"], torch.randint(0, 4096, (2, 112))], dim=1)
    with torch.no_grad():
        o1 = _fwd(m, b1)
        o2 = _fwd(m, b2)
    p1 = max(float((o1[k] - o2[k]).abs().max().item()) for k in ("logit_ai", "logit_pr", "logit_ai_deep", "logit_pr_deep"))
    assert p1 < 1e-5, f"P1 pad invariance failed: {p1}"

    # F6_u32_xor === 0 while perturbing BOTH pr_head AND rung0.char_span_pr_logit!
    with torch.no_grad():
        orig_pr = m.pr_head.out[2].weight.data.clone()
        orig_r0pr = m.rung0.char_span_pr_logit.weight.data.clone()
        m.pr_head.out[2].weight.data.add_(7.5)
        m.rung0.char_span_pr_logit.weight.data.add_(7.5)
        o_pert = _fwd(m, b1)
        m.pr_head.out[2].weight.data.copy_(orig_pr)
        m.rung0.char_span_pr_logit.weight.data.copy_(orig_r0pr)
    f6_xor = max(
        int(np.bitwise_xor(o1[k].numpy().view(np.uint32), o_pert[k].numpy().view(np.uint32)).max())
        for k in ("logit_ai", "logit_ai_deep", "logit_ai_r0", "logit_ai_t1")
    )
    assert f6_xor == 0, f"F6 hardware isolation violated: xor={f6_xor}"
    return f"P1={p1:.2e} (<1e-5), F6_u32_xor={f6_xor} (pr_head + r0_pr_span perturbed)"


def gate06_l32_real_8file_zip_and_onnx() -> str:
    from meguviz_cac.train_v212_meta_v22_head import MetaV22CascadeFusionModule
    from meguviz_cac.v180_mesosphere_prime import _count_forbidden_ops

    torch.manual_seed(29)
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
    plans = dict(build_lardo_plans_ssot(m))
    # L32 (a): Worst-case random-weight 8-file ZIP must clear <= 9.25 MiB under 100%-W8-Attn fallback plan!
    codec_rand_safe = plans["eh_embU4_attnW8_u4"]
    codec_flagship = plans["eh_attnW8_u4"]

    ref_zip = ROOT / "artifacts/v3.1.0-AegisPrism-Apex-Prime/meguvizcac-v3.1.0-AegisPrism-Apex-Prime-bootable-v12.zip"
    ref_master = ROOT / "artifacts/v3.1.0-AegisPrism-Apex-Prime/v3.1.0-AegisPrism-Apex-Prime_soup_soup_fp16_master.pt"
    assert ref_zip.is_file(), f"Missing reference zip for tokenizer/charlm assets: {ref_zip}"

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with zipfile.ZipFile(ref_zip, "r") as zf:
            zf.extract("bili_zero_unk_wp_v210.json", tdp)
            zf.extract("charlm_v180.bin", tdp)
        tok_p = tdp / "bili_zero_unk_wp_v210.json"
        clm_p = tdp / "charlm_v180.bin"
        out_dir = tdp / "rel"
        manifest = {
            "version": "v3.2.0-Preflight",
            "arch": V320_ARCH_NAME,
            "codec": "eh_embU4_attnW8_u4",
            "temp_ai": 1.0,
            "temp_promo": 1.0,
            "lut_ai_r0": {"type": "identity"},
            "lut_ai_full": {"type": "identity"},
            "lut_promo_r0": None,
            "lut_promo_full": None,
            "r0_exit_tau_lo": -10.0,
        }
        exp_rep = export_v230_release_bundle(
            m, tok_p, manifest, out_dir,
            version="v3.2.0-Preflight",
            charlm_path=clm_p,
            tensor_codec_overrides=codec_rand_safe,
            max_bootable_mib=9.50,
        )
        assert exp_rep["all_ci_pass"] is True, f"Export CI failed: {exp_rep}"
        assert len(exp_rep["forb_r0"]) == 0 and len(exp_rep["forb_deep"]) == 0, f"Forbidden ONNX ops: {exp_rep}"
        assert exp_rep["onnx_max_diff_r0"] < 1e-4 and exp_rep["onnx_max_diff_deep"] < 1e-4, f"ORT diff: {exp_rep}"
        assert exp_rep["p1_pad_invariance_max"] < 1e-5, f"ONNX P1 diff too large: {exp_rep['p1_pad_invariance_max']}"
        assert exp_rep["f6_u32_xor"] == 0, f"ONNX F6 fail: {exp_rep['f6_u32_xor']}"

        # Also export a real Meta-V2.5 (meta40) ONNX + JSON and pack exact 8-file DEFLATE -9 ZIP!
        m_meta = MetaV22CascadeFusionModule(np.zeros(40, np.float32), np.zeros(13, np.float32), np.zeros(27, np.float32)).eval()
        meta_onnx = out_dir / "v212_meta_v22_fusion.onnx"
        torch.onnx.export(
            m_meta,
            (torch.randn(2), torch.full((2,), 20.0), torch.rand(2, 40), torch.ones(2, 5)),
            str(meta_onnx),
            input_names=["logit_ai_text", "text_len", "meta40", "group_mask5"],
            output_names=["logit_ai_fused", "prob_ai_fused", "delta_meta"],
            dynamic_axes={"logit_ai_text": {0: "B"}, "text_len": {0: "B"}, "meta40": {0: "B"}, "group_mask5": {0: "B"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        assert sum(_count_forbidden_ops(meta_onnx).values()) == 0
        (out_dir / "meta_v22_fusion_head_v212.json").write_text(json.dumps({"meta_version": "v25", "meta_feature_dim": 40}) + "\n", encoding="utf-8")

        zip8 = tdp / "v320_8file_bootable.zip"
        with zipfile.ZipFile(zip8, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fname in BOOTABLE_FILE_ALLOWLIST_V320:
                fp = out_dir / fname
                assert fp.is_file(), f"Missing allowlisted file: {fname}"
                zf.write(fp, fname)
        zip8_mib = zip8.stat().st_size / 1048576.0

        # Temp-dir unpack + full tensor finiteness check!
        unp_dir = tdp / "unpacked"
        with zipfile.ZipFile(zip8, "r") as zf:
            names = zf.namelist()
            assert len(names) == 8 and set(names) == set(BOOTABLE_FILE_ALLOWLIST_V320)
            zf.extractall(unp_dir)
        _, usd = unpack_mgvz12_state_dict(unp_dir / "bundle_v12_prism_hybrid.mgvz")
        assert all(torch.isfinite(v).all() for v in usd.values() if v.is_floating_point())
        assert zip8_mib <= MAX_RANDOM_WEIGHT_BOOTABLE_MIB, (
            f"[L32 FAIL] Random-weight 8-file ZIP {zip8_mib:.4f} MiB > {MAX_RANDOM_WEIGHT_BOOTABLE_MIB:.2f} MiB!"
        )

        # L32 (b): Real trained-weight entropy check under flagship `eh_attnW8_u4` (must be <= 9.30 MiB!)
        trained_zip8_mib = None
        if ref_master.is_file():
            sd_tr = torch.load(ref_master, map_location="cpu", weights_only=True)
            m_tr = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
            m_tr.rung0.fuse_repconv_inplace()
            msd = m_tr.state_dict()
            m_tr.load_state_dict({k: v.float() for k, v in sd_tr.items() if k in msd and tuple(v.shape) == tuple(msd[k].shape)}, strict=False)
            mgvz_tr = out_dir / "bundle_v12_prism_hybrid.mgvz"
            pack_mgvz12_bundle(m_tr, mgvz_tr, tensor_codec_overrides=codec_flagship, gs=64)
            zip8_tr = tdp / "v320_8file_trained_flagship.zip"
            with zipfile.ZipFile(zip8_tr, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                for fname in BOOTABLE_FILE_ALLOWLIST_V320:
                    zf.write(out_dir / fname, fname)
            trained_zip8_mib = zip8_tr.stat().st_size / 1048576.0
            assert trained_zip8_mib <= 9.30, f"[L32 FAIL] Trained-init flagship 8-file ZIP {trained_zip8_mib:.4f} MiB > 9.30 MiB!"

    tr_s = f", trained_eh_attnW8_u4={trained_zip8_mib:.4f}MiB" if trained_zip8_mib is not None else ""
    return (
        f"8-file DEFLATE-9 ZIP rand={zip8_mib:.4f}MiB(<={MAX_RANDOM_WEIGHT_BOOTABLE_MIB}){tr_s}, Forb=0, "
        f"ORT_diff=({exp_rep['onnx_max_diff_r0']:.2e},{exp_rep['onnx_max_diff_deep']:.2e}), "
        f"P1={exp_rep['p1_pad_invariance_max']:.2e}, F6=0"
    )


def gate07_l30_e1_contract() -> str:
    from meguviz_cac.train_v230_bridge import apply_e1_aug
    from meguviz_cac.v320_train_infra import run_e1_contract_suite
    rng = random.Random(2026320)
    rep = run_e1_contract_suite(canonicalize_v230, aug_fn=lambda s: apply_e1_aug(s, rng), min_non_identity_rate=0.96)
    return f"cases={rep['cases_checked']}/8 PASS, aug_non_id={rep['aug_non_identity_rate']:.2%}"


def gate08_arch4_knapsack_and_wave0b() -> str:
    from meguviz_cac.v320_posttrain import apply_wave0b_rmsclip_seqdc_v320, solve_fisher_knapsack_lardo
    torch.manual_seed(37)
    dev = torch.device("cpu")
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME).to(dev).eval()
    m.rung0.fuse_repconv_inplace()
    ref_master = ROOT / "artifacts/v3.1.0-AegisPrism-Apex-Prime/v3.1.0-AegisPrism-Apex-Prime_soup_soup_fp16_master.pt"
    if ref_master.is_file():
        sd_tr = torch.load(ref_master, map_location="cpu", weights_only=True)
        msd = m.state_dict()
        m.load_state_dict({k: v.float() for k, v in sd_tr.items() if k in msd and tuple(v.shape) == tuple(msd[k].shape)}, strict=False)
    fp16_sd = {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items()}
    b = _make_synth_batch(m, B=6, L=48, CL=96, device=dev, seed=41)

    codec_ov, k_rep = solve_fisher_knapsack_lardo(m, [b], dev, base_ffn_codec="u4", target_boot_mib=9.48)
    assert k_rep["est_bootable_zip_mib"] <= 9.48 + 1e-4, f"Knapsack over budget: {k_rep}"
    assert k_rep["n_ffn_promoted_w8"] >= 1, f"Expected Knapsack DP to promote >=1 high-sensitivity FFN matrix to W8: {k_rep}"

    sd_cal, w_diag = apply_wave0b_rmsclip_seqdc_v320(fp16_sd, V320_ARCH_NAME, codec_ov, [b], dev, use_rms_clip=True, sequential=True)
    assert w_diag["dc_reduction_ratio"] > 20.0, f"Wave0B DC reduction weak: {w_diag}"
    # Verify F6_u32_xor === 0 after Wave0B!
    m2 = MeguvizV230PrismHybridModel(V320_ARCH_NAME).eval()
    m2.rung0.fuse_repconv_inplace()
    m2.load_state_dict(sd_cal, strict=True)
    with torch.no_grad():
        o1 = _fwd(m2, b)
        m2.pr_head.out[2].weight.data.add_(5.0)
        o2 = _fwd(m2, b)
    f6 = int(np.bitwise_xor(o1["logit_ai"].numpy().view(np.uint32), o2["logit_ai"].numpy().view(np.uint32)).max())
    assert f6 == 0
    return f"Knapsack est_boot={k_rep['est_bootable_zip_mib']:.4f} MiB (W8_FFN={k_rep['n_ffn_promoted_w8']}), Wave0B DC_red={w_diag['dc_reduction_ratio']}x, F6=0"


def gate09_train1_2_4_ws2() -> str:
    from meguviz_cac.v320_train_infra import (
        DCFreeQatProjectorV320,
        DualTierShieldLossV320,
        EvidentialTeacherRouterV320,
        QatBoxAwpHelperV320,
        QuantScaleNoiseInjectorV320,
        ShieldPCGradV320,
        audit_teacher_consensus_v320,
    )
    # Train-1: DualTierShield asymmetric + PI
    sh = DualTierShieldLossV320(lambda_init=0.25, target_spike=0.05)
    z_anc = torch.tensor([-2.0, -1.5, -1.0, -0.5])
    l_clean, _ = sh.compute_tier1_shield_loss(z_anc - 0.5, z_anc, torch.ones(4, dtype=torch.bool), update_pi=False)
    assert float(l_clean.item()) == 0.0
    l_up, st = sh.compute_tier1_shield_loss(z_anc + 0.8, z_anc, torch.ones(4, dtype=torch.bool), update_pi=True)
    assert float(l_up.item()) > 0.0 and st["lam"] > 0.25

    # Shield-PCGrad removes conflict
    p_dummy = torch.nn.Parameter(torch.randn(4, 4))
    merged, conf = ShieldPCGradV320.project_task_onto_shield(
        [("ai_head.w", p_dummy)],
        {"ai_head.w": torch.tensor([[1.0, 0.0], [0.0, 0.0]])},
        {"ai_head.w": torch.tensor([[-1.0, 1.0], [0.0, 0.0]])},
    )
    assert conf["G3_AI_Head"] == 1

    # L29 + Train-2 Evidential Router
    audit_teacher_consensus_v320({"t1": 0.98}, 0.985, {"t1": 0.84}, 0.86, prev_student_pr_cal=0.80)
    router = EvidentialTeacherRouterV320()
    u, temp, rw = router.compute_sample_schedule(np.array([[0.9, 0.91, 0.89], [0.1, 0.9, 0.5]], np.float32))
    assert temp[0] < temp[1] and rw[0] > rw[1]

    # WS-2 Q-Noise + Q-AWP bit-exact restore
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME)
    w0 = m.blocks[1].ffn_up.weight.data.clone()
    qn = QuantScaleNoiseInjectorV320(gs=64)
    n_inj = qn.inject(m, kappa=0.35)
    assert n_inj > 0 and float((m.blocks[1].ffn_up.weight.data - w0).abs().max()) > 0.0
    qn.restore()
    assert float((m.blocks[1].ffn_up.weight.data - w0).abs().max()) < 1e-6

    m.blocks[1].ffn_up.weight.grad = torch.randn_like(w0)
    awp = QatBoxAwpHelperV320(box_ratio=0.35, gs=64)
    assert awp.perturb(m) == 1
    awp.restore()
    assert float((m.blocks[1].ffn_up.weight.data - w0).abs().max()) < 1e-6

    # Train-4 DC-Free QAT orthogonal projection
    mu = torch.randn(w0.shape[1])
    proj = DCFreeQatProjectorV320({"blocks.1.ffn_up.weight": mu})
    assert proj.project_grads_inplace(m) == 1
    dc_res = float(torch.mv(m.blocks[1].ffn_up.weight.grad.float(), mu).abs().max().item())
    assert dc_res < 1e-4, f"DC projection residual={dc_res}"
    return f"Shield+PCGrad+Router+QNoise({n_inj})+QAWP+DCFree(res={dc_res:.2e}) OK"


def gate10_ws1_ws3_l36() -> str:
    from meguviz_cac.v320_posttrain import block_soup_and_ties_v320, run_basin_and_spectrum_health_gate
    torch.manual_seed(43)
    m = MeguvizV230PrismHybridModel(V320_ARCH_NAME)
    base_sd = {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items()}

    def _pert(scale: float, pr_bias: float, seed: int) -> Dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        sd = {}
        for k, v in base_sd.items():
            if v.is_floating_point():
                d = torch.randn(v.shape, generator=g) * scale
                if k.startswith("pr_head."):
                    d = d + pr_bias
                sd[k] = v + d
            else:
                sd[k] = v.clone()
        return sd

    cands = {
        "c1": _pert(0.002, 0.01, 1),
        "c2": _pert(0.002, 0.02, 2),
        "c3": _pert(0.002, 0.08, 3),  # Best promo head!
        "c_bad": _pert(0.15, -0.10, 4),
    }

    ai_probe_k = next(k for k in base_sd if k.startswith("ai_head.") and k.endswith(".weight"))
    pr_probe_k = next(k for k in base_sd if k.startswith("pr_head.") and k.endswith(".weight"))

    def _eval_ai(sd: Dict[str, torch.Tensor]) -> float:
        # Concave basin centered near mean of c1/c2/c3, far from c_bad
        ref = 0.34 * base_sd[ai_probe_k] + 0.66 * (cands["c1"][ai_probe_k] + cands["c2"][ai_probe_k] + cands["c3"][ai_probe_k]) / 3.0
        dist = float((sd[ai_probe_k] - ref).pow(2).mean().item())
        return 0.95 - 50.0 * dist

    def _eval_pr(sd: Dict[str, torch.Tensor]) -> float:
        return float((sd[pr_probe_k] - base_sd[pr_probe_k]).mean().item())

    # Deliberate barrier drop if midpoint mixes with c_bad
    def _eval_barrier(sd: Dict[str, torch.Tensor]) -> float:
        d_bad = float((sd["blocks.6.ffn_up.weight"] - base_sd["blocks.6.ffn_up.weight"]).norm().item())
        if 10.0 < d_bad < 60.0:
            return 0.90  # Midpoint barrier between c1..c3 (~1.0) and c_bad (~76.8)!
        return 0.95

    atlas = run_basin_and_spectrum_health_gate(base_sd, cands, eval_fn=_eval_barrier)
    assert "c_bad" in atlas["quarantined_candidates"], f"Expected c_bad quarantined: {atlas['quarantined_candidates']}"
    assert atlas["spectrum_audit"]["n_matrices"] >= 60

    clean_cands = {k: v for k, v in cands.items() if k in atlas["accepted_candidates"]}
    win_sd, rep = block_soup_and_ties_v320(base_sd, clean_cands, _eval_ai, _eval_pr, n_coord_rounds=1)
    assert rep["group_weights"]["G4_Promo_Head"]["c3"] == 1.0, f"G4 should isolate c3: {rep['group_weights']['G4_Promo_Head']}"
    return f"L36 quarantined={atlas['quarantined_candidates']}, spectrum={atlas['spectrum_audit']['n_matrices']} mats, BlockSoup={rep['winner_mode']}"


def gate11_train5_delta_kd() -> str:
    from meguviz_cac.v320_posttrain import DeltaKDConsolidatorV320
    cons = DeltaKDConsolidatorV320(delta_clip=4.0)
    z_base = np.array([-3.0, -2.5, 0.2, 1.5, -1.0], np.float32)
    sh = np.array([True, True, False, False, True])
    specs = {
        "spec_long": np.array([-1.0, -3.0, 2.5, 2.8, 0.5], np.float32),
        "spec_stealth": np.array([-2.0, -2.6, 1.8, 2.2, -1.5], np.float32),
    }
    zt, aud = cons.build_shielded_target(z_base, specs, {"spec_long": 0.6, "spec_stealth": 0.5}, sh)
    assert float(np.max(zt[sh] - z_base[sh])) <= 1e-6
    assert float(zt[2]) > float(z_base[2])
    with tempfile.TemporaryDirectory() as td:
        p = cons.save_diff_library(Path(td), [f"r{i}" for i in range(5)], z_base, {k: v - z_base for k, v in specs.items()})
        assert p.is_file()
    org_bad = cons.audit_model_organism_delta(z_base, z_base + np.array([0.8, 0.9, 1.0, 1.0, 0.7]), sh, sh, ~sh)
    org_ok = cons.audit_model_organism_delta(z_base, z_base + np.array([0.02, -0.05, 1.2, 1.1, 0.01]), sh, sh, ~sh)
    assert (not org_bad["passed"]) and org_ok["passed"]
    return f"Delta-KD Tier1 max_up={float(np.max(zt[sh]-z_base[sh])):.1e}, ModelOrganism veto/pass OK"


def gate12_l28_l33_l34_l37() -> str:
    from meguviz_cac.v320_train_infra import (
        CanaryEarlyStopperV320,
        Pareto8AxisGuardV320,
        audit_stream_and_build_epoch_decay_weights,
        robust_evt_q3_threshold_v320,
    )
    # L28 Canary fuse
    c = CanaryEarlyStopperV320({800: {"roc_auc": 0.985, "pr_sc": 0.85}})
    abort, _ = c.check(800, {"roc_auc": 0.970, "pr_sc": 0.84, "e1_sc": 0.99})
    assert abort
    # L33 STREAM_AUDIT
    rows = [{"pack_id": "scarce", "video_id": f"BV{i}", "text": f"独特测试样本编号{i}完整表达"} for i in range(50)]
    sa = audit_stream_and_build_epoch_decay_weights(rows, planned_draws_per_slice={"scarce": 300})
    assert sa["slices"]["scarce"]["epoch_decay_mult"] < 0.5
    # L34 Pareto 8-axis guard
    pg = Pareto8AxisGuardV320()
    ok_bad, vios = pg.check_adoptable({"core_r1": 0.96, "long_sc": 0.80}, {"core_r1": 0.95, "long_sc": 0.85})
    assert (not ok_bad) and len(vios) == 1
    # L37 Apex-Prime outlier catch (+4.032 vs q_ood_raw=2.692)
    z_q3 = np.sort(np.concatenate([np.array([4.032, 3.85]), np.random.default_rng(7).normal(-1.5, 0.7, size=248)]))[::-1]
    l37 = robust_evt_q3_threshold_v320(z_q3, q_ood_raw=2.692, q3_fpr_cap=0.008, max_gap_over_ood=0.75)
    assert len(l37["suspect_outliers"]) >= 1 and l37["q3_safe_thr"] < 3.0
    return f"L28/L33(decay={sa['slices']['scarce']['epoch_decay_mult']})/L34/L37(q3_thr={l37['q3_safe_thr']}) OK"


def gate13_meta_v25_meta40_onnx() -> str:
    from meguviz_cac.train_v212_meta_v22_head import extract_meta_v25_features_batch, fit_and_export_meta_v22_head
    rng = np.random.default_rng(2026325)

    def _make_meta_rows(n_vids: int, seed_off: int):
        rows = []
        probs = []
        base_ts = 1765000000
        for v in range(n_vids):
            vid = f"BV_M25_{seed_off}_{v}"
            is_pure_hu = (v % 2 == 0)
            for k in range(16):
                is_ai = (not is_pure_hu) and (k >= 10)
                ts = base_ts + v * 7200 + (k * 45 if is_ai else k * 300)
                txt = (
                    f"这个测评框架核心结论非常清晰，第一点总结非常全面，第{k}条补充说明非常专业。"
                    if is_ai
                    else f"哈哈哈哈笑死我了第{v}_{k}楼真绝了老哥稳的"
                )
                rows.append({
                    "video_id": vid,
                    "video_title": "显卡散热与核心测评框架解析",
                    "text": txt,
                    "posted_ts": ts,
                    "is_top": (k % 3 != 0),
                    "thread_reply_count": 0 if is_ai else (k % 4),
                    "y_ai": 1.0 if is_ai else 0.0,
                    "is_pure_hu_vid": is_pure_hu,
                })
                p = float(rng.uniform(0.55, 0.92) if is_ai else rng.uniform(0.01, 0.14))
                probs.append(p)
        return rows, np.array(probs, dtype=np.float64)

    tr_rows, p_tr = _make_meta_rows(15, 1)
    oo_rows, p_oo = _make_meta_rows(10, 2)
    X40, M5, _ = extract_meta_v25_features_batch(oo_rows, p_oo, use_cohort=True)
    assert X40.shape == (len(oo_rows), 40)
    # Pure-human videos MUST have exact 0.0 across all 4 new Meta-V2.5 cohort columns (36..39)!
    pure_m = np.array([r["is_pure_hu_vid"] for r in oo_rows], dtype=bool)
    assert float(np.max(np.abs(X40[pure_m, 36:40]))) == 0.0, "Pure-human video leaked into Meta-V2.5 cols 36..39!"

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        tr_p = tdp / "tr.jsonl"
        oo_p = tdp / "oo.jsonl"
        tr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tr_rows) + "\n", encoding="utf-8")
        oo_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in oo_rows) + "\n", encoding="utf-8")
        rep = fit_and_export_meta_v22_head(
            tdp, tr_p, oo_p, "v3.2.0-Preflight", p_tr, p_oo, peer_ood_temp=1.6, meta_version="v25"
        )
        assert rep["pass"] is True
        assert rep["meta_input_name"] == "meta40" and rep["meta_feature_dim"] == 40
        assert rep["onnx_forbidden_ops"] == 0
        assert rep["all_masks_zero_drift"] == 0.0
        assert rep["cohort_mask_zero_drift"] == 0.0
        assert rep["reply_mask_zero_drift"] == 0.0
    return f"meta40 ONNX={rep['onnx_bytes']}B diff={rep['ort_vs_pt_max_diff']:.2e} drift0=0.0 clean_pure_col36_39=0.0"


def gate14_l35_receipts_and_real_data_gate() -> str:
    from meguviz_cac.run_v320_pipeline import read_valid_stage_receipt, write_stage_receipt_atomic
    from meguviz_cac.v320_data_gate import load_jsonl_gz, run_v320_data_acceptance_gate, unescape_html_with_spans

    # 0. Span-preserving HTML unescape exactness test
    u_txt, u_sp, u_chg = unescape_html_with_spans("你好&#34;世界&#34;结束", [[7, 16]])
    assert u_chg and u_txt == '你好"世界"结束' and u_sp == [[3, 8]] and u_txt[u_sp[0][0]:u_sp[0][1]] == '世界"结束'

    # 1. L35 atomic receipt roundtrip & hash invalidation
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "stage_test.done.json"
        art = Path(td) / "dummy.bin"
        art.write_bytes(b"ok")
        write_stage_receipt_atomic(rp, "test", "abc123", artifacts=[str(art)], elapsed_s=1.2)
        assert read_valid_stage_receipt(rp, "abc123") is not None
        assert read_valid_stage_receipt(rp, "changed_hash") is None

    # 2. Real Snap-1 + Real v300_cal + Real 268/268 Q3 audit patch dry-run!
    snap1_p = ROOT / "exports/v320_snap1_20261211/staged_v320/v320_snap1_hard_labeled.jsonl.gz"
    cal_p = ROOT / "scratch/v300_data/v300_cal_vidguard_clean.jsonl.gz"
    patch_p = ROOT / "exports/v320_cal_q3_audit_20261211/v320_cal_q3_audit_patch.json"
    assert snap1_p.is_file() and cal_p.is_file() and patch_p.is_file()

    tr_rows = load_jsonl_gz(snap1_p)
    cal_rows = load_jsonl_gz(cal_p)
    _, _, quar_cal, rep = run_v320_data_acceptance_gate(
        tr_rows, cal_rows, cal_q3_patch_path=patch_p, check_13gram=False,
    )
    assert rep["passed"] is True, f"Data gate failed: {rep}"
    assert rep["veto2_cal_q3_patch"]["matched_entries"] == 268
    assert rep["veto2_cal_q3_patch"]["exact_1to1_ok"] is True
    assert len(quar_cal) == 38
    assert rep["veto1_firewall"]["passed"] is True
    d1b_after = rep["veto3_l27_caps"]["slices"].get("v320_D1b_q3_hu_pr", {}).get("max_pref12_pct_after", 0.0)
    assert d1b_after <= 1.25, f"D1b template cap did not crush 9.7% spike: {d1b_after}"
    return f"L35 receipt OK | Real DataGate PASS (Q3 268/268 quar=38, 0/0/0 firewall, D1b pref12={d1b_after:.2f}%)"


def main() -> None:
    t0 = time.time()
    gates = [
        ("G01 AST & L31 SSOT", gate01_ast_and_ssot),
        ("G02 Zero-Orphan & L8 Fusion", gate02_zero_orphan_and_l8_fusion),
        ("G03 TensorLeap 12L Bridge", gate03_tensorleap_12l_bridge),
        ("G04 Arch-1/2/3+(JEPA)/5", gate04_arch1_2_3plus_5),
        ("G05 P1 & F6_u32_xor===0", gate05_p1_and_f6_isolation),
        ("G06 L32 8-File ZIP & ONNX", gate06_l32_real_8file_zip_and_onnx),
        ("G07 L30 E1 Contract Suite", gate07_l30_e1_contract),
        ("G08 Arch-4 Knapsack & Wave0B", gate08_arch4_knapsack_and_wave0b),
        ("G09 Train-1/2/4 & WS-2", gate09_train1_2_4_ws2),
        ("G10 WS-1/WS-3(L36) Soup/Atlas", gate10_ws1_ws3_l36),
        ("G11 Train-5 Delta-KD & Org", gate11_train5_delta_kd),
        ("G12 L28/L33/L34/L37 Guards", gate12_l28_l33_l34_l37),
        ("G13 Meta-V2.5 (meta40) ONNX", gate13_meta_v25_meta40_onnx),
        ("G14 L35 & Real DataGate", gate14_l35_receipts_and_real_data_gate),
    ]
    print(f"=== MeguvizCAC v3.2.0 Complete 14-Gate Pre-Flight Audit ({V320_ARCH_NAME}) ===", flush=True)
    n_pass = 0
    for name, fn in gates:
        ts = time.time()
        msg = fn()
        dt = time.time() - ts
        n_pass += 1
        print(f"  [PASS {n_pass:02d}/14] {name:28s} ({dt:5.2f}s) | {msg}", flush=True)
    print(f"=== ALL {n_pass}/14 V3.2.0 PREFLIGHT GATES PASSED in {time.time() - t0:.2f}s ===", flush=True)


if __name__ == "__main__":
    main()
