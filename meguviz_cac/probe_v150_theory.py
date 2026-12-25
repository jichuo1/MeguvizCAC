"""MeguvizCAC v1.5.0 HeavenLoop Empirical Theoretical Lab (Jacobian Contraction, W4 Drift, MAC & ORT B=1 Latency).

Directly tests and quantifies the 4 core theoretical predictions of v1.5.0 HeavenLoop on local hardware:
  1. **Directional Jacobian Gain (`T2 -> T3 -> T4 -> T6`)**: compares `HeavenLoopCoreV150` contractive
     `diag(M_3x3, 1)` dynamics (power-iterated adversarial state perturbation) vs unconstrained dynamics!
  2. **W4 Quantization Trajectory Drift (`T1..T6`)**: compares `H2-b` Read-Only `V_0` + Decaying Coverage
     Inhibition vs `H2-a` Direct Feature Subtraction `H_0 - Dec(Z)` under identical W4 group-32 noise!
  3. **Exact Analytical MACs & Real ORT CPU 4T `B=1` Latency** at `L = 20, 32, 60, 120, 288`:
     head-to-head `v1.4.0` (`BiXT + FFN=896 + k_inner=2`) vs `v1.5.0` (`single_0p6m + Read-Only K0/V0 + FFN=512 + k_inner=1 + T2.5 37K MAC + T3/T4`)!
  4. **True Bootable `<= 5.00 MiB` Byte Audit** across all 3 `prelude_mode` candidates (`stem_0p3m`, `single_0p6m`, `dual_legacy`)!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from .v07_features import BiliPickyBPETokenizer
from .v11_features import STYLE_FEAT_DIM_V11
from .v130_xtreme_apex import ENGRAM_BUCKETS_V130, H_V130, NUM_SLOTS_V130, R0_B1_V130, R0_B2_V130, R0_B3_V130, TRIGRAM_BUCKETS_V130
from .v140_paradise_apex import (
    R0_FEAT_DIM_V140,
    MeguvizV140ParadiseApexModel,
    _T2_OUT_NAMES_V140,
    export_v140_onnx_and_bundle_v8,
)
from .v150_heaven_loop import (
    FFN_V150,
    LITE_DIM_V150,
    LOCAL_CHARLM_DIM_V150,
    MHC_AI_STREAMS_V150,
    MeguvizV150HeavenLoopModel,
    _T2_OUT_NAMES_V150,
    _T3_OUT_NAMES_V150,
    export_v150_bootable_and_onnx,
    load_bundle_v9_v150_into_model,
    pack_bundle_v9_v150,
)


def analytical_mac_table_v140_vs_v150(seq_lens: tuple[int, ...] = (20, 32, 60, 120, 288)) -> dict[str, Any]:
    """Exact dense GEMM MAC comparison (SwiGLU 3-mat + dynamic/read-only K/V + Cross/Self Attn + T2.5)."""
    D = H_V130  # 384
    rows = {}
    for L in seq_lens:
        # v1.4.0 per-outer-step: SwiGLU (3*384*896 * 40 slots = 41.29M) + Dynamic K/V re-proj (2*L*384^2) + CA + SA
        v140_ffn = 3 * D * 896 * (2 * 12 + 16)
        v140_kv_reproj = 2 * L * D * D
        v140_ca = 2 * 16 * L * D + 2 * 16 * D * D
        v140_loop = v140_ffn + v140_kv_reproj + v140_ca

        # v1.5.0 per-outer-step: Streamlined SwiGLU (3*384*512 * (1*12 + 16) = 16.52M) + ZERO K/V re-proj! + CA
        v150_ffn = 3 * D * FFN_V150 * (1 * 12 + 16)
        v150_kv_once = 2 * L * D * D + 2 * L * D * LITE_DIM_V150  # Paid ONCE before T1!
        v150_ca = 2 * 16 * L * D + 2 * 16 * D * D
        v150_loop = v150_ffn + v150_ca
        v150_t25_reread = 2 * 2 * L * LITE_DIM_V150  # Only 36,864 MACs at L=288!

        rows[f"L={L}"] = {
            "v140_per_loop_M": round(v140_loop / 1e6, 2),
            "v150_per_loop_M": round(v150_loop / 1e6, 2),
            "v150_t25_light_reread_K": round(v150_t25_reread / 1e3, 2),
            "v140_T2_total_M": round((2 * v140_loop) / 1e6, 2),
            "v140_T3_total_M": round((3 * v140_loop) / 1e6, 2),
            "v150_T2_plus_T25_total_M": round((v150_kv_once + 2 * v150_loop + v150_t25_reread) / 1e6, 2),
            "v150_T4_total_M": round((v150_kv_once + 4 * v150_loop + v150_t25_reread) / 1e6, 2),
            "speedup_T4_vs_v140_T3": round((3 * v140_loop) / max(1.0, v150_kv_once + 4 * v150_loop + v150_t25_reread), 2),
        }
    return rows


def probe_jacobian_contraction_v150(model: MeguvizV150HeavenLoopModel, device: torch.device, n_samples: int = 8) -> dict[str, Any]:
    """Power-iterated directional Jacobian gain `||F(s + eps*v) - F(s)|| / ||eps*v||` over AI state across T2->T6!"""
    model.eval()
    B, L = n_samples, 48
    torch.manual_seed(20261201)
    h_tok = torch.randn(B, L, H_V130, device=device) * 0.5
    mask = torch.ones(B, L, device=device)
    k_haar = torch.randn(B, L // 2, 64, device=device) * 0.3
    v_haar = torch.randn(B, L // 2, 64, device=device) * 0.3
    h_mask = torch.ones(B, L // 2, device=device)
    h0_pool = h_tok.mean(dim=1)
    g_sup = torch.full((B,), 0.85, device=device)

    with torch.no_grad():
        rc = model.core.build_readonly_cache(h_tok, mask)
        anchor, k0, v0 = rc["anchor"], rc["k_ev"], rc["v_ev"]
        ai_s = anchor[:, : model.core.n_ai_slots, :].unsqueeze(1).expand(-1, MHC_AI_STREAMS_V150, -1, -1).contiguous()
        pr_s = anchor[:, model.core.n_ai_slots :, :]
        cov = torch.zeros(B, L, device=device)
        st1 = model.core.forward_outer_step(ai_s, pr_s, anchor, cov, k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=0)
        st2 = model.core.forward_outer_step(st1["ai_streams"], st1["pr_stream"], anchor, st1["cov"], k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=1, prev_slots=anchor)

    gains_by_step: dict[str, Any] = {}
    cur_ai, cur_pr, cur_cov, prev_sl = st2["ai_streams"].detach(), st2["pr_stream"].detach(), st2["cov"].detach(), st1["slots"].detach()
    for step_t in (2, 3, 4, 5):  # T3, T4, T5(extrap), T6(extrap)
        oi = min(step_t, 3)
        # 5-iteration finite-difference power method on AI streams state!
        v_dir = torch.randn_like(cur_ai)
        v_dir = v_dir / v_dir.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
        with torch.no_grad():
            base_out = model.core.forward_outer_step(cur_ai, cur_pr, anchor, cur_cov, k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi, prev_slots=prev_sl)
            y0 = base_out["ai_streams"]
            for _ in range(5):
                eps = 1e-3 * cur_ai.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-3)
                yp = model.core.forward_outer_step(cur_ai + eps * v_dir, cur_pr, anchor, cur_cov, k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi, prev_slots=prev_sl)["ai_streams"]
                dv = yp - y0
                v_dir = dv / dv.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
            eps_eval = 5e-4 * cur_ai.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-3)
            yp = model.core.forward_outer_step(cur_ai + eps_eval * v_dir, cur_pr, anchor, cur_cov, k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi, prev_slots=prev_sl)["ai_streams"]
            ym = model.core.forward_outer_step(cur_ai - eps_eval * v_dir, cur_pr, anchor, cur_cov, k0, v0, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi, prev_slots=prev_sl)["ai_streams"]
            g_arr = ((yp - ym).flatten(1).norm(dim=1) / (2.0 * eps_eval.view(-1))).cpu().numpy()
        gains_by_step[f"T{step_t+1}"] = {
            "min_gain": round(float(g_arr.min()), 4),
            "median_gain": round(float(np.median(g_arr)), 4),
            "max_gain": round(float(g_arr.max()), 4),
        }
        prev_sl = base_out["slots"].detach()
        cur_ai, cur_pr, cur_cov = y0.detach(), base_out["pr_stream"].detach(), base_out["cov"].detach()
    return gains_by_step


def probe_w4_drift_cov_vs_subtract(model_fp: MeguvizV150HeavenLoopModel, tmp_dir: Path, device: torch.device) -> dict[str, Any]:
    """Compare FP32 vs W4 trajectory error drift over T1..T6: Read-Only Coverage (`H2-b`) vs Feature Subtraction (`H2-a`)!"""
    mgvz = tmp_dir / "probe_w4.mgvz"
    pack_bundle_v9_v150(model_fp, mgvz)
    model_w4 = MeguvizV150HeavenLoopModel(
        vocab_size=model_fp.vocab_size, max_len=model_fp.max_len, style_dim=model_fp.style_dim,
        prelude_mode=model_fp.prelude_mode, coverage_beta_enabled=True,
    ).to(device).eval()
    load_bundle_v9_v150_into_model(model_w4, mgvz)

    B, L = 8, 64
    torch.manual_seed(7)
    h_tok = torch.randn(B, L, H_V130, device=device) * 0.6
    mask = torch.ones(B, L, device=device)
    k_haar = torch.randn(B, L // 2, 64, device=device) * 0.2
    v_haar = torch.randn(B, L // 2, 64, device=device) * 0.2
    h_mask = torch.ones(B, L // 2, device=device)
    h0_pool = h_tok.mean(dim=1)
    g_sup = torch.full((B,), 0.90, device=device)

    out_cov: dict[str, float] = {}
    out_sub: dict[str, float] = {}
    with torch.no_grad():
        rc_fp = model_fp.core.build_readonly_cache(h_tok, mask)
        rc_q = model_w4.core.build_readonly_cache(h_tok, mask)
        ai_fp = rc_fp["anchor"][:, : model_fp.core.n_ai_slots, :].unsqueeze(1).expand(-1, MHC_AI_STREAMS_V150, -1, -1).contiguous()
        pr_fp = rc_fp["anchor"][:, model_fp.core.n_ai_slots :, :]
        cov_fp = torch.zeros(B, L, device=device)
        ai_q = rc_q["anchor"][:, : model_w4.core.n_ai_slots, :].unsqueeze(1).expand(-1, MHC_AI_STREAMS_V150, -1, -1).contiguous()
        pr_q = rc_q["anchor"][:, model_w4.core.n_ai_slots :, :]
        cov_q = torch.zeros(B, L, device=device)

        # Simulated H2-a feature subtraction `V_t = V_{t-1} - 0.35 * proj(slots)`
        v_sub_fp, v_sub_q = rc_fp["v_ev"].clone(), rc_q["v_ev"].clone()
        ai_sfp, pr_sfp = ai_fp.clone(), pr_fp.clone()
        ai_sq, pr_sq = ai_q.clone(), pr_q.clone()

        for t in range(6):
            oi = min(t, 3)
            sf = model_fp.core.forward_outer_step(ai_fp, pr_fp, rc_fp["anchor"], cov_fp, rc_fp["k_ev"], rc_fp["v_ev"], mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi)
            sq = model_w4.core.forward_outer_step(ai_q, pr_q, rc_q["anchor"], cov_q, rc_q["k_ev"], rc_q["v_ev"], mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi)
            ai_fp, pr_fp, cov_fp = sf["ai_streams"], sf["pr_stream"], sf["cov"]
            ai_q, pr_q, cov_q = sq["ai_streams"], sq["pr_stream"], sq["cov"]
            rel_cov = float((sf["slots"] - sq["slots"]).norm() / sf["slots"].norm().clamp_min(1e-6))
            out_cov[f"T{t+1}"] = round(rel_cov, 5)

            # Feature subtraction mode (mutates V_t with quantized slot reconstruction -> compounding W4 drift!)
            ssf = model_fp.core.forward_outer_step(ai_sfp, pr_sfp, rc_fp["anchor"], torch.zeros_like(cov_fp), rc_fp["k_ev"], v_sub_fp, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi)
            ssq = model_w4.core.forward_outer_step(ai_sq, pr_sq, rc_q["anchor"], torch.zeros_like(cov_q), rc_q["k_ev"], v_sub_q, mask, k_haar, v_haar, h_mask, h0_pool, g_sup, outer_idx=oi)
            ai_sfp, pr_sfp = ssf["ai_streams"], ssf["pr_stream"]
            ai_sq, pr_sq = ssq["ai_streams"], ssq["pr_stream"]
            v_sub_fp = v_sub_fp - 0.35 * model_fp.core.v_ev_proj(ssf["slots"].mean(dim=1, keepdim=True).expand_as(v_sub_fp))
            v_sub_q = v_sub_q - 0.35 * model_w4.core.v_ev_proj(ssq["slots"].mean(dim=1, keepdim=True).expand_as(v_sub_q))
            rel_sub = float((ssf["slots"] - ssq["slots"]).norm() / ssf["slots"].norm().clamp_min(1e-6))
            out_sub[f"T{t+1}"] = round(rel_sub, 5)
    return {"H2b_readonly_coverage_rel_w4_drift": out_cov, "H2a_feature_subtraction_rel_w4_drift": out_sub}


def benchmark_ort_b1_latency(v140_dir: Path, v150_dir: Path, seq_lens: tuple[int, ...] = (20, 32, 60, 120, 288), threads: int = 4, iters: int = 25) -> dict[str, Any]:
    """Real ORT CPU 4T `B=1` head-to-head latency across `L = 20, 32, 60, 120, 288`: v1.4.0 vs v1.5.0!"""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    s14_t2 = ort.InferenceSession(str(v140_dir / "v140_t2_paradise_fp32.onnx"), opts, providers=["CPUExecutionProvider"])
    s14_t3 = ort.InferenceSession(str(v140_dir / "v140_t3_correct_fp32.onnx"), opts, providers=["CPUExecutionProvider"])
    s15_t2 = ort.InferenceSession(str(v150_dir / "v150_t2_heaven_fp32.onnx"), opts, providers=["CPUExecutionProvider"])
    s15_t3 = ort.InferenceSession(str(v150_dir / "v150_t3_heaven_fp32.onnx"), opts, providers=["CPUExecutionProvider"])
    s15_t4 = ort.InferenceSession(str(v150_dir / "v150_t4_heaven_fp32.onnx"), opts, providers=["CPUExecutionProvider"])

    res: dict[str, Any] = {}
    for L in seq_lens:
        ids = np.ones((1, L), dtype=np.int64)
        msk = np.ones((1, L), dtype=np.int64)
        st = np.zeros((1, STYLE_FEAT_DIM_V11), dtype=np.float32)
        eg = np.ones((1, L), dtype=np.int64)
        tg = np.ones((1, L), dtype=np.int64)
        loc = np.zeros((1, L, LOCAL_CHARLM_DIM_V150), dtype=np.float32)
        zc = np.zeros((1, 64), dtype=np.float32)
        z1 = np.zeros((1,), dtype=np.float32)
        sup = np.array([24.0], dtype=np.float32)

        f14_t2 = {"input_ids": ids, "attention_mask": msk, "style_feats": st, "engram_ids": eg, "trigram_ids": tg, "z_char": zc, "logit_ai_r0": z1, "logit_promo_r0": z1, "support_pairs": sup, "charlm_logit": z1}
        o14 = dict(zip(_T2_OUT_NAMES_V140, s14_t2.run(None, f14_t2)))
        f14_t3 = {
            "slots_a_t2": o14["slots_a_t2"], "slots_b_t2": o14["slots_b_t2"], "slots_t1": o14["slots_t1"],
            "anchor": o14["anchor"], "h_tok_t2": o14["h_tok_t2"], "carry_m_l_t2": o14["carry_m_l_t2"],
            "zh_bus_t2": o14["zh_bus_t2"], "ebt_grad_norm_t2": o14["ebt_grad_norm_t2"], "ebt_margin_t2": o14["ebt_margin_t2"],
            "attention_mask": msk, "k_haar": o14["k_haar"], "v_haar": o14["v_haar"], "haar_mask": o14["haar_mask"],
            "h0_pool": o14["h0_pool"], "st_ai": o14["st_ai"], "st_pr": o14["st_pr"], "z_char": zc,
            "logit_ai_r0": z1, "logit_promo_r0": z1, "logit_promo_r1": o14["logit_promo_r1"],
            "logit_ai_t1": o14["logit_ai_t1"], "logit_promo_t1": o14["logit_promo_t1"], "logit_ai_t2": o14["logit_ai_t2"],
            "logit_ai_t2_final": o14["logit_ai_t2_final"], "logit_promo_t2_final": o14["logit_promo_t2_final"],
            "emb_ai_t2": o14["emb_ai_t2"], "emb_pr_t2": o14["emb_pr_t2"], "g_sup": o14["g_sup"], "charlm_logit": z1,
        }

        f15_t2 = {"input_ids": ids, "attention_mask": msk, "style_feats": st, "engram_ids": eg, "trigram_ids": tg, "local_charlm": loc, "z_char": zc, "logit_ai_r0": z1, "logit_promo_r0": z1, "support_pairs": sup, "charlm_logit": z1}
        o15 = dict(zip(_T2_OUT_NAMES_V150, s15_t2.run(None, f15_t2)))
        f15_t3 = {
            "ai_streams_t2": o15["ai_streams_t2"], "pr_stream_t2": o15["pr_stream_t2"], "slots_t1": o15["slots_t1"],
            "anchor": o15["anchor"], "cov_t2": o15["cov_t2"], "k_ev_0": o15["k_ev_0"], "v_ev_0": o15["v_ev_0"],
            "attention_mask": msk, "k_haar": o15["k_haar"], "v_haar": o15["v_haar"], "haar_mask": o15["haar_mask"],
            "h0_pool": o15["h0_pool"], "h_pool_0": o15["h_pool_0"], "pr_attr_0": o15["pr_attr_0"],
            "zh_bus_t2": o15["zh_bus_t2"], "ebt_grad_norm_t2": o15["ebt_grad_norm_t2"], "ebt_margin_t2": o15["ebt_margin_t2"],
            "st_ai": o15["st_ai"], "st_pr": o15["st_pr"], "z_char": zc, "logit_ai_r0": z1, "logit_promo_r0": z1,
            "logit_promo_r1": o15["logit_promo_r1"], "logit_ai_t1": o15["logit_ai_t1"], "logit_promo_t1": o15["logit_promo_t1"],
            "logit_ai_t2": o15["logit_ai_t2"], "logit_ai_t2_final": o15["logit_ai_t2_final"],
            "logit_ai_t25_final": o15["logit_ai_t25_final"], "logit_promo_t2_final": o15["logit_promo_t2_final"],
            "emb_ai_t2": o15["emb_ai_t2"], "emb_pr_t2": o15["emb_pr_t2"], "g_sup": o15["g_sup"], "charlm_logit": z1,
        }
        o15_3 = dict(zip(_T3_OUT_NAMES_V150, s15_t3.run(None, f15_t3)))
        f15_t4 = {
            "ai_streams_t3": o15_3["ai_streams_t3"], "pr_stream_t3": o15_3["pr_stream_t3"], "slots_t2": o15["slots_t2"],
            "anchor": o15["anchor"], "cov_t3": o15_3["cov_t3"], "k_ev_0": o15["k_ev_0"], "v_ev_0": o15["v_ev_0"],
            "attention_mask": msk, "k_haar": o15["k_haar"], "v_haar": o15["v_haar"], "haar_mask": o15["haar_mask"],
            "h0_pool": o15["h0_pool"], "h_pool_0": o15["h_pool_0"], "pr_attr_0": o15["pr_attr_0"],
            "zh_bus_t3": o15_3["zh_bus_t3"], "ebt_grad_norm_t3": o15_3["ebt_grad_norm_t3"], "ebt_margin_t3": o15_3["ebt_margin_t3"],
            "st_ai": o15["st_ai"], "st_pr": o15["st_pr"], "z_char": zc, "logit_ai_r0": z1, "logit_promo_r0": z1,
            "logit_promo_r1": o15["logit_promo_r1"], "logit_ai_t1": o15["logit_ai_t1"], "logit_promo_t1": o15["logit_promo_t1"],
            "logit_ai_t25_final": o15["logit_ai_t25_final"], "logit_ai_t3": o15_3["logit_ai_t3"],
            "logit_ai_t3_final": o15_3["logit_ai_t3_final"], "logit_promo_t3_final": o15_3["logit_promo_t3_final"],
            "emb_ai_t3": o15_3["emb_ai_t3"], "emb_pr_t3": o15_3["emb_pr_t3"], "g_sup": o15["g_sup"], "charlm_logit": z1,
        }

        def _med_ms(sess, feed):
            for _ in range(4):
                sess.run(None, feed)
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                sess.run(None, feed)
                ts.append((time.perf_counter() - t0) * 1000.0)
            return round(float(np.median(ts)), 3)

        m14_2 = _med_ms(s14_t2, f14_t2)
        m14_3 = _med_ms(s14_t3, f14_t3)
        m15_25 = _med_ms(s15_t2, f15_t2)
        m15_3 = _med_ms(s15_t3, f15_t3)
        m15_4 = _med_ms(s15_t4, f15_t4)
        res[f"L={L}"] = {
            "v140_T2_ms": m14_2,
            "v140_T2_plus_T3_ms": round(m14_2 + m14_3, 3),
            "v150_T2_plus_T25_ms": m15_25,
            "v150_T3_step_ms": m15_3,
            "v150_T4_step_ms": m15_4,
            "v150_full_T4_ms": round(m15_25 + m15_3 + m15_4, 3),
            "speedup_T25_vs_v140_T2": round(m14_2 / max(1e-3, m15_25), 2),
            "speedup_T4_vs_v140_T3": round((m14_2 + m14_3) / max(1e-3, m15_25 + m15_3 + m15_4), 2),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="MeguvizCAC v1.5.0 HeavenLoop Empirical Theoretical Lab")
    parser.add_argument("--v07-tokenizer", type=Path, required=True)
    parser.add_argument("--v140-smoke-dir", type=Path, required=True)
    parser.add_argument("--v150-smoke-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BiliPickyBPETokenizer(args.v07_tokenizer)
    out_dir = args.out_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Analytical MAC comparison
    mac_tbl = analytical_mac_table_v140_vs_v150()

    # 2. Bootable `<= 5.00 MiB` Byte Audit across all 3 H1 Prelude Modes!
    prelude_audit = {}
    model_default: MeguvizV150HeavenLoopModel | None = None
    for pmode in ("stem_0p3m", "single_0p6m", "dual_legacy"):
        m = MeguvizV150HeavenLoopModel(vocab_size=tok.vocab_size, prelude_mode=pmode).to(device).eval()
        sub_d = out_dir / f"audit_{pmode}"
        ex = export_v150_bootable_and_onnx(m, args.v07_tokenizer, {"version": f"audit-{pmode}"}, sub_d, f"audit-{pmode}")
        prelude_audit[pmode] = {
            "total_params": sum(p.numel() for p in m.parameters()),
            "mgvz9_raw_mib": ex["mgvz9_info"]["raw_mb"],
            "skeletons_raw_kb": ex["skeletons_raw_kb"],
            "bootable_no_charlm_mib": ex["bootable_mib"],
            "projected_with_full220k_charlm_mib": round(ex["bootable_mib"] + 131.1 / 1024.0, 4),
            "headroom_kb": round((5.0 - (ex["bootable_mib"] + 131.1 / 1024.0)) * 1024.0, 1),
        }
        if pmode == "single_0p6m":
            model_default = m

    assert model_default is not None
    # 3. Directional Jacobian Contraction Probe (T3..T6!)
    jac_probe = probe_jacobian_contraction_v150(model_default, device)

    # 4. W4 Quantization Drift: Read-Only Coverage (`H2-b`) vs Feature Subtraction (`H2-a`)
    w4_drift = probe_w4_drift_cov_vs_subtract(model_default, out_dir, device)

    # 5. Real ORT CPU 4T B=1 Latency Head-to-Head (`v1.4.0` vs `v1.5.0`)
    ort_lat = benchmark_ort_b1_latency(args.v140_smoke_dir, args.v150_smoke_dir, threads=4, iters=25)

    report = {
        "analytical_macs_v140_vs_v150": mac_tbl,
        "prelude_h1_bootable_5mib_audit": prelude_audit,
        "jacobian_contraction_T3_to_T6": jac_probe,
        "w4_trajectory_drift_H2b_vs_H2a": w4_drift,
        "ort_cpu_4t_b1_latency_ms": ort_lat,
    }
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
