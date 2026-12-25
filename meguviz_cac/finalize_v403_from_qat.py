"""Fast Phase-2D Finalizer for MeguvizCAC-Omni v4.0.3 with strict L13 QAT Gate & Cache Fingerprinting.

Crash-recovery finalizer that:
  1. Enforces L13 QAT adoption gate (`--soup-ckpt` required, never hardcodes `qat_adopted=True`; automatically rolls back
     to `--soup-ckpt` if `qat_adopted == False`!).
  2. Fingerprints `cal_fit_evt60_cache.json` with `(ckpt_sha256, splits_sha256)` so stale caches are NEVER reused.
  3. Runs single-decode dual-mode (`av` + `live_0_0`) full-video `stride=15s` Event-EVT strictly on `cal_fit`, exports
     the official Pack-1 DEFLATE-9 ZIP (`Forb={}`, Opset-17 pure FP32, 100% unique MGVZ12 binding, VOD+Live verified),
     and writes `wave2_summary.json`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from meguviz_cac.train_v400_omni import (
    _materialize_eval_batches,
    evaluate_causal_streaming_split,
    fit_up_dedup_evt_calibration,
    run_full_video_sliding_eval_multimode,
)
from meguviz_cac.v230_prism_hybrid import apply_mgvz12_roundtrip_inplace
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    WebDatasetOmniWindowDatasetV400,
)
from meguviz_cac.v400_omni_model import (
    MeguvizOmniV400Model,
    export_v400_av_plugin_bundle,
)
from meguviz_cac.v400_omni_spec import (
    MAX_AV_PLUGIN_ZIP_MIB,
    V400_OMNI_ARCH,
    V400_VERSION_TAG,
    build_v400_lardo_plans,
)
from meguviz_cac.v402_cutpoint_decoder import (
    fit_cutpoint_decoder_and_evt_on_cal_fit,
)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if os.name != "nt":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Finalize v4.0.3 Phase 2D Calibration & Export with Strict L13 Gate")
    ap.add_argument("--qat-ckpt", type=Path, required=True)
    ap.add_argument("--soup-ckpt", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gpu-batch-size", type=int, default=48)
    ap.add_argument("--cal-batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=6)
    args = ap.parse_args()

    assert args.qat_ckpt.is_file(), f"Missing --qat-ckpt: {args.qat_ckpt}"
    assert args.soup_ckpt.is_file(), f"Missing --soup-ckpt: {args.soup_ckpt}"

    t0 = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(args.qat_ckpt, map_location="cpu", weights_only=True)
    sk = torch.load(args.soup_ckpt, map_location="cpu", weights_only=True)
    chosen_plan = str(ck.get("plan_name", "av_120_u4"))
    soup_rep = sk.get("soup_report", ck.get("soup_report", {}))
    prosody_stats = sk.get("prosody_stats", ck.get("prosody_stats", {}))

    model = MeguvizOmniV400Model(use_bn=False).to(device).eval()
    plans = dict(build_v400_lardo_plans(model))
    assert chosen_plan in plans, f"Unknown plan {chosen_plan} (avail={list(plans.keys())})"
    chosen_ov = plans[chosen_plan]

    mel_ext = GpuLogMelProsodyExtractorV400(
        apply_causal_agc=True, agc_target_rms=float(V400_OMNI_ARCH["causal_agc_target_rms"])
    ).to(device).eval()
    sp_data = json.loads(args.splits_json.read_text(encoding="utf-8"))

    # Strict L13 QAT adoption verification (never blindly adopt!)
    cal_fit_ds = WebDatasetOmniWindowDatasetV400(args.shards_dir, sp_data["cal_fit"], win_sec=60, max_vis_frames=24, training=False, res_tier=0, seed=420)
    cal_fit_eval_src = _materialize_eval_batches(cal_fit_ds, batch_size=args.cal_batch_size, num_workers=args.num_workers, tag="cal_fit")

    if "qat_adopted" in ck and "ptq_fit_sel" in ck and "post_qat_fit_sel" in ck:
        qat_adopted = bool(ck["qat_adopted"])
        ptq_fit_sel = float(ck["ptq_fit_sel"])
        post_qat_fit_sel = float(ck["post_qat_fit_sel"])
        print(f"[finalize-v403] Loaded persisted L13 gate from ckpt: ptq_sel={ptq_fit_sel:.5f} post_qat_sel={post_qat_fit_sel:.5f} adopted={qat_adopted}", flush=True)
    else:
        m_soup = copy.deepcopy(model).eval()
        m_soup.load_state_dict(sk["model"], strict=True)
        apply_mgvz12_roundtrip_inplace(m_soup, tensor_codec_overrides=chosen_ov, gs=64)
        ptq_fit_sel, ptq_met = evaluate_causal_streaming_split(m_soup, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        del m_soup

        m_qat = copy.deepcopy(model).eval()
        m_qat.load_state_dict(ck["model"], strict=True)
        apply_mgvz12_roundtrip_inplace(m_qat, tensor_codec_overrides=chosen_ov, gs=64)
        post_qat_fit_sel, qat_met = evaluate_causal_streaming_split(m_qat, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        del m_qat
        qat_adopted = bool(
            (post_qat_fit_sel >= ptq_fit_sel)
            and (qat_met["up_dedup_pr"] >= ptq_met["up_dedup_pr"] - 0.002)
            and (qat_met["win_event_f1_05"] >= ptq_met["win_event_f1_05"] - 0.01)
        )
        print(f"[finalize-v403] Recomputed L13 gate: ptq_sel={ptq_fit_sel:.5f} vs post_qat_sel={post_qat_fit_sel:.5f} -> adopted={qat_adopted}", flush=True)

    active_ckpt_path = args.qat_ckpt if qat_adopted else args.soup_ckpt
    model.load_state_dict((ck if qat_adopted else sk)["model"], strict=True)
    print(f"[finalize-v403] Active weights={active_ckpt_path.name} (plan={chosen_plan}, qat_adopted={qat_adopted})", flush=True)

    m_quant = copy.deepcopy(model).eval()
    rt_rep = apply_mgvz12_roundtrip_inplace(m_quant, tensor_codec_overrides=chosen_ov, gs=64)
    print(f"[finalize-v403] Quantized roundtrip ready: est_mgvz_zip={rt_rep.get('mgvz_zip_mib')} MiB, raw={rt_rep.get('raw_mib')} MiB", flush=True)

    # 1. Fingerprinted 60s EVT calibration strictly on `cal_fit`
    fp_key = f"{_file_sha256(active_ckpt_path)[:16]}:{_file_sha256(args.splits_json)[:16]}:{chosen_plan}"
    evt60_cache = args.work_dir / "cal_fit_evt60_cache.json"
    cal_rep = None
    if evt60_cache.is_file():
        cached = json.loads(evt60_cache.read_text(encoding="utf-8"))
        if cached.get("_fingerprint") == fp_key:
            cal_rep = {k: v for k, v in cached.items() if k != "_fingerprint"}
            print(f"  [evt-60s] loaded fingerprinted cache ({fp_key}): T={cal_rep['temperature_promo']} thr_5ucb={cal_rep['thr_5fpr_ucb']}", flush=True)
    if cal_rep is None:
        cal_rep = fit_up_dedup_evt_calibration(m_quant, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        evt60_cache.write_text(json.dumps({**cal_rep, "_fingerprint": fp_key}), encoding="utf-8")
        print(f"  [evt-60s] T={cal_rep['temperature_promo']} alpha={cal_rep['start_alpha']} thr_nom={cal_rep['thr_5fpr_nominal']} thr_5ucb={cal_rep['thr_5fpr_ucb']} thr_2p5ucb={cal_rep['thr_2p5fpr_ucb']}", flush=True)
    del cal_fit_eval_src, cal_fit_ds
    gc.collect()

    # 2. Full-Video `stride=15s` Dual-Mode (VOD `av` + Live `live_0_0`) Event-EVT strictly on `cal_fit`!
    cal_fit_tls, cal_fit_fv_stats = run_full_video_sliding_eval_multimode(
        m_quant, args.shards_dir, sp_data["cal_fit"], device=device, mel_ext=mel_ext,
        modes=("av", "live_0_0"), win_sec=60, stride_sec=15, res_tier=0, max_vis_frames=24,
        gpu_batch_size=args.gpu_batch_size, num_workers=args.num_workers, tag="cal_fit_dual",
    )
    dec_cfg, ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(cal_fit_tls["av"], model_is_bidir=True)
    ev_cal_rep["full_vid_stats"] = cal_fit_fv_stats
    live_dec_cfg, live_ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(cal_fit_tls["live_0_0"], model_is_bidir=False)
    live_ev_cal_rep["full_vid_stats"] = cal_fit_fv_stats
    del cal_fit_tls, m_quant
    gc.collect()
    print(
        f"  [event-evt-vod] thr_5ucb={ev_cal_rep['thr_5fpr_ucb']} thr_2p5ucb={ev_cal_rep['thr_2p5fpr_ucb']} "
        f"cfg=(b={dec_cfg.b_emit}, open={dec_cfg.c_open}, close={dec_cfg.c_close}, gap={dec_cfg.gap_merge_s}, wc={dec_cfg.w_core}, as={dec_cfg.alpha_s}, ae={dec_cfg.alpha_e})",
        flush=True,
    )
    print(
        f"  [event-evt-live] thr_5ucb={live_ev_cal_rep['thr_5fpr_ucb']} thr_2p5ucb={live_ev_cal_rep['thr_2p5fpr_ucb']} "
        f"cfg=(b={live_dec_cfg.b_emit}, open={live_dec_cfg.c_open}, wc={live_dec_cfg.w_core}, as={live_dec_cfg.alpha_s}, ae={live_dec_cfg.alpha_e})",
        flush=True,
    )

    # 3. Export official Pack-1 DEFLATE-9 ZIP (`Forb={}`, Opset-17, 100% unique binding, VOD & Live rehydration verified!)
    export_dir = args.work_dir / "release_pack1_omni_av"
    exp_rep = export_v400_av_plugin_bundle(
        model,
        out_dir=export_dir,
        manifest={
            "soup_report": soup_rep,
            "calibration": cal_rep,
            "cutpoint_decoder_cfg": dec_cfg.to_dict(),
            "event_calibration": ev_cal_rep,
            "live_cutpoint_decoder_cfg": live_dec_cfg.to_dict(),
            "live_event_calibration": live_ev_cal_rep,
            "ptq_fit_sel": round(ptq_fit_sel, 6),
            "post_qat_fit_sel": round(post_qat_fit_sel, 6),
            "qat_adopted": qat_adopted,
            "prosody_stats": prosody_stats,
        },
        tensor_codec_overrides=chosen_ov,
        plan_name=chosen_plan,
        max_zip_mib=MAX_AV_PLUGIN_ZIP_MIB,
        verify_rehydrate=True,
    )
    assert exp_rep["all_ci_pass"], f"Pack-1 Export CI gate FAILED: {exp_rep}"

    summary = {
        "version": V400_VERSION_TAG,
        "plan_name": chosen_plan,
        "ptq_fit_sel": round(ptq_fit_sel, 6),
        "post_qat_fit_sel": round(post_qat_fit_sel, 6),
        "qat_adopted": qat_adopted,
        "soup_winner": soup_rep.get("winner", "unknown"),
        "calibration": {k: v for k, v in cal_rep.items() if k != "cal_fit_metrics"},
        "cutpoint_decoder_cfg": dec_cfg.to_dict(),
        "event_calibration": ev_cal_rep,
        "live_cutpoint_decoder_cfg": live_dec_cfg.to_dict(),
        "live_event_calibration": live_ev_cal_rep,
        "export_zip_mib": exp_rep["zip_mib"],
        "export_zip_path": exp_rep["zip_path"],
        "export_binding": exp_rep.get("binding"),
        "sec": round(time.perf_counter() - t0, 2),
    }
    (args.work_dir / "wave2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[finalize-v403] DONE in {summary['sec']}s! ZIP={exp_rep['zip_path']} ({exp_rep['zip_mib']} MiB)", flush=True)


if __name__ == "__main__":
    main()
