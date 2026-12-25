#!/usr/bin/env python3
"""MeguvizCAC v3.2.0 Flagship Single-King Consolidation & Shipping Orchestrator.

Implements the complete zero-leakage v3.2.0 post-training stack strictly on `cal_fit` / `cal_cert`:
  1. WS-3 / L36 Basin, Drift, Cosine & 80-Matrix Kurtosis Spectrum Audit (`v320_atlas.json`)
  2. WS-1 5-Group Decoupled Block-Soup + Same-Basin TIES-Delta (`F6===0` isolated `G4_Promo_Head`)
  3. Arch-4 Exact 0/1 Fisher-Knapsack LARDO + SSOT Plan Shootout + PRO-6000-verified `Wave0B_RMSClip_SeqDC`
  4. L37 Robust EVT Clean 3-Zone Calibration (`v320_cal_vidguard_30k_clean.jsonl.gz`) + Pure-FP32 Opset-17 ONNX Export
  5. Explicit 8-File `DEFLATE -9` Bootable ZIP (`<= 9.50 MiB`) + Temp-Dir Unpack & Finite/Drift Verification
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch

from meguviz_cac.train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from meguviz_cac.train_v230_prism_hybrid import (
    _fit_v230_clean_luts,
    _fit_zero_fn_r0_exit_v250,
    build_cal_fit_e1_pair_cache,
    compute_cal_fit_e1_stability,
    eval_cal_summary,
    load_jsonl_gz,
    precompute_v230_eval_cache,
    predict_v230_rows,
    prepare_v230_batch,
)
from meguviz_cac.v150_heaven_loop import CompactCharLMV150
from meguviz_cac.v210_apex_prism_v2 import ZeroUnkWordPieceTokenizerV210
from meguviz_cac.v230_onnx_engine import export_v230_release_bundle
from meguviz_cac.v230_prism_hybrid import (
    MeguvizV230PrismHybridModel,
    pack_mgvz12_bundle,
    unpack_mgvz12_state_dict,
)
from meguviz_cac.v320_posttrain import (
    apply_wave0b_rmsclip_seqdc_v320,
    block_soup_and_ties_v320,
    run_basin_and_spectrum_health_gate,
    solve_fisher_knapsack_lardo,
)
from meguviz_cac.v320_spec import (
    BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
    MAX_BOOTABLE_ZIP_MIB,
    MAX_LARDO_TARGET_MIB,
    build_lardo_plans_ssot,
)


def _load_master_sd(path: Path) -> Dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        sd = obj["state_dict"]
    elif isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        sd = obj["model"]
    else:
        sd = obj
    assert isinstance(sd, dict), f"Unexpected checkpoint format in {path}"
    return {k: (v.detach().float().cpu().clone() if torch.is_tensor(v) else v) for k, v in sd.items()}


def _pack_roundtrip_sd(
    sd_fp32: Dict[str, torch.Tensor],
    arch: str,
    codec_overrides: Dict[str, str],
) -> Tuple[Dict[str, torch.Tensor], float, float]:
    m_tmp = MeguvizV230PrismHybridModel(arch).cpu()
    m_tmp.rung0.fuse_repconv_inplace()
    m_tmp.load_state_dict(sd_fp32, strict=False)
    m_tmp.eval()
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "cand.mgvz"
        pack_mgvz12_bundle(m_tmp, mp, tensor_codec_overrides=codec_overrides, gs=64)
        zp = Path(td) / "cand.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(mp, mp.name)
        mgvz_zip_mib = zp.stat().st_size / (1024 * 1024)
        _, rt_sd = unpack_mgvz12_state_dict(mp)
    est_boot = mgvz_zip_mib + float(BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB)
    return rt_sd, round(mgvz_zip_mib, 4), round(est_boot, 4)


def _build_calib_batches_v320(
    fit_rows: List[Dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    tokenizer: ZeroUnkWordPieceTokenizerV210,
    model: MeguvizV230PrismHybridModel,
    device: torch.device,
    need_ts12: bool,
    ts_dim: int,
    batch_size: int = 64,
) -> List[Dict[str, torch.Tensor]]:
    rng = np.random.default_rng(2026320)
    ai_idx = [i for i, r in enumerate(fit_rows) if float(r.get("y_ai", 0.0)) >= 0.5]
    q3_idx = [i for i, r in enumerate(fit_rows) if float(r.get("y_ai", 0.0)) < 0.5 and int(r.get("has_pr", 0)) == 1 and float(r.get("y_pr", 0.0)) >= 0.5]
    lng_idx = [i for i, r in enumerate(fit_rows) if len(str(r.get("text", ""))) >= 200]
    hu_idx = [i for i, r in enumerate(fit_rows) if float(r.get("y_ai", 0.0)) < 0.5]
    chosen: List[int] = []
    for pool, k in ((ai_idx, 128), (hu_idx, 128), (q3_idx, 64), (lng_idx, 64)):
        if pool:
            take = min(k, len(pool))
            chosen.extend(rng.choice(pool, size=take, replace=False).tolist())
    chosen = list(dict.fromkeys(chosen))
    rows_c = [fit_rows[i] for i in chosen]
    batches: List[Dict[str, torch.Tensor]] = []
    for st in range(0, len(rows_c), batch_size):
        sub = rows_c[st : st + batch_size]
        if sub:
            batches.append(
                prepare_v230_batch(
                    sub, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
                    device, need_tok_side12=need_ts12, tok_side_dim=ts_dim,
                )
            )
    return batches


def _is_expected_mgvz_strip_key(k: str) -> bool:
    if k.startswith(("jepa_pred.", "train_aux_")) or "train_aux" in k:
        return True
    if k.endswith(".any4_lut"):
        return True
    if k.startswith("rung0.rep") and (".dw_" in k or k.endswith(".id_scale")):
        return True
    return False


def _load_sd_into_fused_model(model: MeguvizV230PrismHybridModel, sd: Dict[str, torch.Tensor], device: torch.device) -> None:
    ms, ux = model.load_state_dict(sd, strict=False)
    bad_ms = [k for k in ms if not _is_expected_mgvz_strip_key(k)]
    assert not bad_ms and not ux, f"Unexpected state_dict keys: missing={bad_ms[:8]} unexpected={ux[:8]}"
    model.to(device)
    model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v3.2.0 Flagship Single-King Consolidation & Shipping")
    ap.add_argument("--arch", type=str, default="prism_electra_hybrid_v320_12l_256")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--base-pt", type=Path, required=True, help="Post-Stage3b Base *_fp16_master.pt")
    ap.add_argument("--candidate-pts", type=str, nargs="+", required=True, help="List of name=path or path for same-basin *_fp16_master.pt")
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--teacher-assets-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ood-fpr-cap", type=float, default=0.00045)
    ap.add_argument("--q3-fpr-cap", type=float, default=0.0060)
    ap.add_argument("--l37-max-q3-gap", type=float, default=0.75)
    ap.add_argument("--lardo-max-est-mib", type=float, default=float(MAX_LARDO_TARGET_MIB))
    ap.add_argument("--eval-bs", type=int, default=512)
    ap.add_argument("--max-single-w", type=float, default=0.50)
    ap.add_argument("--min-active", type=int, default=2)
    ap.add_argument("--skip-wave0b", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Load model shell (fused RepConv17 to match *_fp16_master.pt)
    model = MeguvizV230PrismHybridModel(args.arch).to(device)
    model.rung0.fuse_repconv_inplace()
    model.eval()

    base_sd = _load_master_sd(args.base_pt)
    cand_sds: Dict[str, Dict[str, torch.Tensor]] = {}
    for spec in args.candidate_pts:
        if "=" in spec:
            nm, pp = spec.split("=", 1)
        else:
            p_obj = Path(spec)
            nm, pp = p_obj.stem, spec
        cand_sds[nm] = _load_master_sd(Path(pp))
    print(f"[v320-SHIP] Arch={args.arch} | Base={args.base_pt.name} | Candidates={list(cand_sds.keys())} | Device={device}", flush=True)

    # 2. Load tokenizer, charlm, feature cache, and cal_fit / cal_cert
    tok_path = args.teacher_assets_dir / "bili_zero_unk_wp_v210.json"
    charlm_path = args.teacher_assets_dir / "charlm_v180.bin"
    tokenizer = ZeroUnkWordPieceTokenizerV210(tok_path)
    charlm = CompactCharLMV150.load(charlm_path)
    charlm.__class__ = CompactCharLMV150
    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer,
        max_len=model.max_len,
        head_len=int(model.max_len * 0.68),
        engram_buckets=4096,
        r0_b2=model.rung0.b2,
        r0_b3=model.rung0.b3,
        use_local_charlm=True,
        use_rust=True,
    )
    fcache.set_group_oof_charlm([], {}, charlm)

    cal_rows = load_jsonl_gz(args.cal_vidguard)
    fit_rows = [r for r in cal_rows if str(r.get("cal_role", "cert")) == "fit"]
    cert_rows = [r for r in cal_rows if str(r.get("cal_role", "cert")) != "fit"]
    need_ts12 = bool(getattr(model, "use_tok_side12", False))
    ts_dim = int(getattr(model, "tok_side_dim", 12))
    print(f"[v320-SHIP] cal_fit={len(fit_rows):,} cal_cert={len(cert_rows):,} tok_side_dim={ts_dim}", flush=True)

    fit_cache = precompute_v230_eval_cache(
        fit_rows, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
        batch_size=args.eval_bs, need_tok_side12=need_ts12, tok_side_dim=ts_dim,
    )
    cert_cache = precompute_v230_eval_cache(
        cert_rows, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
        batch_size=args.eval_bs, need_tok_side12=need_ts12, tok_side_dim=ts_dim,
    )
    fit_e1_pack = build_cal_fit_e1_pair_cache(
        fit_rows, fcache, tokenizer, model.max_len, model.rung0.b2, model.rung0.b3,
        need_tok_side12=need_ts12, n_per_class=64, tok_side_dim=ts_dim,
    )

    def _eval_fit_full(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        _load_sd_into_fused_model(model, sd, device)
        pf = predict_v230_rows(model, fit_rows, fcache, tokenizer, device, eval_cache=fit_cache)
        e1_st = compute_cal_fit_e1_stability(model, pf, fit_e1_pack, fcache, tokenizer, device)
        return eval_cal_summary(pf, fit_rows, "fit", pareto=True, e1_stab=e1_st)

    def _eval_ai_fit(sd: Dict[str, torch.Tensor]) -> float:
        return float(_eval_fit_full(sd)["sel"])

    def _eval_promo_fit(sd: Dict[str, torch.Tensor]) -> float:
        _load_sd_into_fused_model(model, sd, device)
        pf = predict_v230_rows(model, fit_rows, fcache, tokenizer, device, eval_cache=fit_cache)
        ev = eval_cal_summary(pf, fit_rows, "fit", pareto=True, e1_stab=1.0)
        pr = ev.get("promo", {})
        return 0.70 * float(pr.get("pr_auc", 0.0)) + 0.30 * float(pr.get("roc_auc", 0.0))

    # 3. WS-3 / L36 Basin & Spectrum Health Gate -> v320_atlas.json
    print("\n=== [SHIP 1/5] WS-3 / L36 Basin Barrier & 80-Matrix Spectrum Atlas ===", flush=True)
    atlas = run_basin_and_spectrum_health_gate(
        base_sd=base_sd,
        candidate_sds=cand_sds,
        eval_fn=_eval_ai_fit,
        out_atlas_json=out_dir / "v320_atlas.json",
    )
    quarantined = set(atlas.get("quarantined_candidates", []))
    active_cands = {k: v for k, v in cand_sds.items() if k not in quarantined}
    if not active_cands:
        active_cands = dict(cand_sds)
    print(f"[L36 ATLAS] active={list(active_cands.keys())} | quarantined={sorted(quarantined)} | barriers={atlas.get('midpoint_barriers')}", flush=True)

    # Individual cal_fit leaderboard
    indiv_scores: Dict[str, Any] = {}
    for cname, csd in active_cands.items():
        ev = _eval_fit_full(csd)
        indiv_scores[cname] = {"sel": ev["sel"], "pareto": ev["pareto_parts"], "promo_pr": ev["promo"].get("pr_auc", 0.0)}
        print(f"  [CAND {cname}] fit_sel={ev['sel']:.5f} | parts={ev['pareto_parts']}", flush=True)

    # 4. WS-1 5-Group Decoupled Block-Soup + Same-Basin TIES-Delta
    if len(active_cands) >= 2:
        print("\n=== [SHIP 2/5] WS-1 5-Group Block-Soup + Same-Basin TIES-Delta (strictly on cal_fit) ===", flush=True)
        min_act = min(int(args.min_active), len(active_cands))
        soup_sd, soup_rep = block_soup_and_ties_v320(
            base_sd=base_sd,
            cand_sds=active_cands,
            eval_ai_fn=_eval_ai_fit,
            eval_promo_fn=_eval_promo_fit,
            max_single_w=float(args.max_single_w),
            min_active=min_act,
            n_coord_rounds=2,
            ties_top_ps=(0.65, 0.80, 1.00),
        )
        # Also verify Block-Soup beats every single individual candidate; if not, keep best single!
        soup_ev = _eval_fit_full(soup_sd)
        best_single_name = max(indiv_scores.keys(), key=lambda k: indiv_scores[k]["sel"])
        if float(soup_ev["sel"]) < float(indiv_scores[best_single_name]["sel"]):
            print(f"  [GUARD] Block-Soup {soup_ev['sel']:.5f} < best single {best_single_name} {indiv_scores[best_single_name]['sel']:.5f}; keeping best single!", flush=True)
            soup_sd = active_cands[best_single_name]
            soup_rep["fallback_best_single"] = best_single_name
            soup_ev = _eval_fit_full(soup_sd)
        else:
            print(f"  [WS-1 WIN] Block-Soup ({soup_rep.get('winner')}) fit_sel={soup_ev['sel']:.5f} vs best single {best_single_name}={indiv_scores[best_single_name]['sel']:.5f}", flush=True)
    else:
        only_name = next(iter(active_cands.keys()))
        soup_sd = active_cands[only_name]
        soup_rep = {"winner": f"single:{only_name}", "single_candidate": only_name}
        soup_ev = _eval_fit_full(soup_sd)

    soup_master_pt = out_dir / f"{args.tag}_blocksoup_fp16_master.pt"
    torch.save({"arch": args.arch, "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in soup_sd.items()}}, soup_master_pt)
    print(f"  [SAVED] {soup_master_pt.name} | FP16 fit_sel={soup_ev['sel']:.5f} | parts={soup_ev['pareto_parts']}", flush=True)

    # 5. Arch-4 Fisher-Knapsack LARDO + SSOT Plan Shootout + Wave0B_RMSClip_SeqDC
    print("\n=== [SHIP 3/5] Arch-4 Fisher-Knapsack LARDO + Wave0B_RMSClip_SeqDC Shootout ===", flush=True)
    _load_sd_into_fused_model(model, soup_sd, device)
    calib_batches = _build_calib_batches_v320(
        fit_rows, fcache, tokenizer, model, device=device, need_ts12=need_ts12, ts_dim=ts_dim, batch_size=64,
    )
    knap_ov, knap_rep = solve_fisher_knapsack_lardo(
        model=model,
        calib_batches=calib_batches,
        device=device,
        base_ffn_codec="u4",
        target_boot_mib=min(9.48, float(args.lardo_max_est_mib)),
        non_mgvz_overhead_mib=float(BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB),
    )
    print(f"  [Knapsack] est_boot={knap_rep['est_bootable_zip_mib']:.4f} MiB | W8_FFN={knap_rep['n_ffn_promoted_w8']} | promoted={knap_rep['promoted_w8_keys']}", flush=True)

    cand_plans: List[Tuple[str, Dict[str, str]]] = [("v320_fisher_knapsack_u4", knap_ov)]
    for pname, pov in build_lardo_plans_ssot(model):
        if pname in (
            "eh_attnW8_u4",
            "eh_attnTop2W8_u4",
            "eh_embU4_attnW8_u4",
            "eh_embU4_attnTop3W8_U4",
            "eh_embNF4_attnTop3W8_U4",
            "eh_embU4_attnTop4W8_U4",
            "eh_embNF4_attnTop4W8_U4",
            "eh_attnW8_nf4",
        ):
            cand_plans.append((pname, pov))

    lardo_shootout: List[Dict[str, Any]] = []
    best_quant: Optional[Tuple[float, str, Dict[str, str], Dict[str, torch.Tensor], Dict[str, Any], float, float]] = None

    for pname, pov in cand_plans:
        # Check raw size first (fast skip if > budget)
        _, raw_zip_mib, raw_est = _pack_roundtrip_sd(soup_sd, args.arch, pov)
        if raw_est > float(args.lardo_max_est_mib) + 0.04:
            print(f"  [LARDO SKIP] {pname:26s} raw_est={raw_est:.4f} MiB > {args.lardo_max_est_mib:.4f}", flush=True)
            continue
        if not args.skip_wave0b:
            q_in_sd, w0b_rep = apply_wave0b_rmsclip_seqdc_v320(
                soup_sd, args.arch, pov, calib_batches, device, use_rms_clip=True, sequential=True, gs=64
            )
            tag_mode = f"{pname}+Wave0B"
        else:
            q_in_sd, w0b_rep = soup_sd, {"skipped": True}
            tag_mode = pname
        rt_sd, mgvz_mib, est_boot = _pack_roundtrip_sd(q_in_sd, args.arch, pov)
        ev_q = _eval_fit_full(rt_sd)
        rec = {
            "plan": tag_mode,
            "mgvz_zip_mib": mgvz_mib,
            "est_boot_mib": est_boot,
            "fit_sel": ev_q["sel"],
            "pareto": ev_q["pareto_parts"],
            "promo_pr": round(float(ev_q["promo"].get("pr_auc", 0.0)), 5),
            "wave0b": {k: w0b_rep.get(k) for k in ("dc_reduction_x", "n_clipped", "n_compensated") if k in w0b_rep},
            "within_budget": bool(est_boot <= float(args.lardo_max_est_mib)),
        }
        lardo_shootout.append(rec)
        print(
            f"  [LARDO] {tag_mode:34s} | est_boot={est_boot:.4f} MiB | fit_sel={ev_q['sel']:.5f} | "
            f"pr={rec['promo_pr']:.5f} | DC_red={rec['wave0b'].get('dc_reduction_x', 0)}x | ok={rec['within_budget']}",
            flush=True,
        )
        if rec["within_budget"]:
            if best_quant is None or float(ev_q["sel"]) > best_quant[0]:
                best_quant = (float(ev_q["sel"]), tag_mode, pov, q_in_sd, rec, mgvz_mib, est_boot)

    # Also test plain (no-Wave0B) on winning plan to verify Wave0B strictly helps or keeps parity!
    assert best_quant is not None, f"No LARDO plan fit <= {args.lardo_max_est_mib} MiB! shootout={lardo_shootout}"
    win_sel, win_name, win_ov, win_q_in_sd, win_rec, win_mgvz_mib, win_est = best_quant
    if not args.skip_wave0b:
        base_pname = win_name.replace("+Wave0B", "")
        rt_plain, plain_mib, plain_est = _pack_roundtrip_sd(soup_sd, args.arch, win_ov)
        ev_plain = _eval_fit_full(rt_plain)
        print(f"  [Wave0B A/B Check] {win_name} fit_sel={win_sel:.5f} vs plain {base_pname} fit_sel={ev_plain['sel']:.5f}", flush=True)
        if float(ev_plain["sel"]) > win_sel + 1e-4 and plain_est <= float(args.lardo_max_est_mib):
            print("  [Wave0B A/B] Plain slightly higher on cal_fit; keeping plain.", flush=True)
            win_sel, win_name, win_q_in_sd = float(ev_plain["sel"]), base_pname, soup_sd

    # 6. Final MGVZ12 Roundtrip -> L37 Clean 3-Zone Calibration -> Pure-FP32 Opset-17 ONNX Export
    print(f"\n=== [SHIP 4/5] Winner={win_name} -> L37 CleanCal + Pure-FP32 Opset-17 ONNX Export ===", flush=True)
    rt_final_sd, final_mgvz_mib, final_est_boot = _pack_roundtrip_sd(win_q_in_sd, args.arch, win_ov)
    _load_sd_into_fused_model(model, rt_final_sd, device)

    p_fit = predict_v230_rows(model, fit_rows, fcache, tokenizer, device, eval_cache=fit_cache)
    p_cert = predict_v230_rows(model, cert_rows, fcache, tokenizer, device, eval_cache=cert_cache)
    ev_fit_final = eval_cal_summary(p_fit, fit_rows, "fit", pareto=True, e1_stab=compute_cal_fit_e1_stability(model, p_fit, fit_e1_pack, fcache, tokenizer, device))
    ev_cert_final = eval_cal_summary(p_cert, cert_rows, "cert", pareto=True, e1_stab=1.0)
    print(f"  [FINAL QUANT] fit_sel={ev_fit_final['sel']:.5f} | cert_sel={ev_cert_final['sel']:.5f} | cert_ai_roc={ev_cert_final['deep']['roc_auc']:.5f} | cert_pr_auc={ev_cert_final['promo'].get('pr_auc', 0.0):.5f}", flush=True)

    t_ai, t_pr, lut_ai_r0, lut_ai_full, lut_pr_r0, lut_pr_full, clean_cal = _fit_v230_clean_luts(
        p_fit, p_cert, fit_rows, cert_rows, n_cert_old=len(cert_rows),
        ood_fpr_cap=float(args.ood_fpr_cap), q3_fpr_cap=float(args.q3_fpr_cap),
        nonpr_fpr_cap=0.003, smoke_test=False, l37_max_q3_gap=float(args.l37_max_q3_gap),
    )
    r0_exit = _fit_zero_fn_r0_exit_v250(p_cert, cert_rows, lut_ai_r0, lut_pr_r0)
    print(f"  [L37 CleanCal] temp_ai={t_ai:.4f} | ai_full={clean_cal.get('ai_full')} | l37={clean_cal.get('l37_q3_audit')} | r0_exit={r0_exit}", flush=True)

    # Load Wave0B pre-quant weights (exact MGVZ12 input!) into CPU model for export_v230_release_bundle
    model_export = MeguvizV230PrismHybridModel(args.arch).cpu()
    model_export.rung0.fuse_repconv_inplace()
    _ms_e, _ux_e = model_export.load_state_dict(win_q_in_sd, strict=False)
    _bad_e = [k for k in _ms_e if not _is_expected_mgvz_strip_key(k)]
    assert not _bad_e and not _ux_e, f"Export state_dict mismatch: missing={_bad_e[:8]} unexpected={_ux_e[:8]}"
    model_export.eval()

    manifest: Dict[str, Any] = {
        "version": args.tag,
        "arch": args.arch,
        "codec": win_name,
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "r0_exit_tau_lo": r0_exit["r0_exit_tau_lo"],
        "r0_exit_tau_pr": r0_exit["r0_exit_tau_pr"],
        "r0_exit_apd_min": r0_exit["r0_exit_apd_min"],
        "r0_exit_max_chars": r0_exit["r0_exit_max_chars"],
        "r0_cert_exit_rate": r0_exit["r0_cert_exit_rate"],
        "clean_cal_report": clean_cal,
        "v320_lardo_plan": win_name,
        "v320_soup_winner": soup_rep.get("winner"),
    }

    export_ci = export_v230_release_bundle(
        model_export,
        tok_path,
        manifest,
        out_dir,
        version=args.tag,
        charlm_path=charlm_path,
        tensor_codec_overrides=win_ov,
        max_bootable_mib=float(MAX_BOOTABLE_ZIP_MIB),
    )
    print(f"  [EXPORT CI] {export_ci}", flush=True)
    assert bool(export_ci.get("all_ci_pass", False)), f"export_v230_release_bundle CI FAILED: {export_ci}"

    summary = {
        "tag": args.tag,
        "arch": args.arch,
        "elapsed_s": round(time.time() - t_all, 1),
        "indiv_cal_fit": indiv_scores,
        "atlas_quarantined": sorted(quarantined),
        "soup_report": soup_rep,
        "knapsack_report": knap_rep,
        "lardo_shootout": lardo_shootout,
        "winning_lardo": win_name,
        "final_cal_fit": ev_fit_final,
        "final_cal_cert": ev_cert_final,
        "clean_cal": clean_cal,
        "r0_exit": r0_exit,
        "export_ci": export_ci,
    }
    (out_dir / f"v320_ship_summary_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n=== [SHIP 5/5 DONE] {args.tag} ready for 1-DOF Focal + Meta-V2.5(meta40) + Dual-Bench in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
