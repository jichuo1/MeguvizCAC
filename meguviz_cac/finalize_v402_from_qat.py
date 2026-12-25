"""Fast Phase-2D Finalizer for MeguvizCAC-Omni v4.0.2 from an L13-Adopted `post_qat_fp16_master.pt`.

Loads the already-trained & L13-gate-adopted `post_qat_fp16_master.pt`, runs fast single-decode/single-CNN
full-video `stride=15s` Event-EVT + 60s EVT calibration strictly on `cal_fit`, exports the official bootable
Pack-1 DEFLATE-9 ZIP (`Forb={}`, 100% MGVZ12 binding, VOD & Live rehydration verified), and saves `wave2_summary.json`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from meguviz_cac.train_v400_omni import (
    _materialize_eval_batches,
    evaluate_causal_streaming_split,
    fit_up_dedup_evt_calibration,
    run_full_video_sliding_eval,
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
    build_v400_lardo_plans,
)
from meguviz_cac.v402_cutpoint_decoder import (
    evaluate_full_video_events,
    fit_cutpoint_decoder_and_evt_on_cal_fit,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Finalize v4.0.2 Phase 2D Calibration & Export from L13-Adopted QAT Master")
    ap.add_argument("--qat-ckpt", type=Path, required=True)
    ap.add_argument("--soup-ckpt", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gpu-batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(args.qat_ckpt, map_location="cpu", weights_only=True)
    chosen_plan = str(ck.get("plan_name", "av_105_u4"))
    soup_rep = {}
    prosody_stats = {}
    if args.soup_ckpt is not None and args.soup_ckpt.is_file():
        sk = torch.load(args.soup_ckpt, map_location="cpu", weights_only=True)
        soup_rep = sk.get("soup_report", {})
        prosody_stats = sk.get("prosody_stats", {})

    model = MeguvizOmniV400Model(use_bn=False).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    plans = dict(build_v400_lardo_plans(model))
    assert chosen_plan in plans, f"Unknown plan {chosen_plan} (avail={list(plans.keys())})"
    chosen_ov = plans[chosen_plan]
    print(f"[finalize-v402] Loaded L13-adopted QAT master ({args.qat_ckpt}, plan={chosen_plan})", flush=True)

    mel_ext = GpuLogMelProsodyExtractorV400(
        apply_causal_agc=True, agc_target_rms=float(V400_OMNI_ARCH["causal_agc_target_rms"])
    ).to(device).eval()

    sp_data = json.loads(args.splits_json.read_text(encoding="utf-8"))

    m_quant = copy.deepcopy(model).eval()
    rt_rep = apply_mgvz12_roundtrip_inplace(m_quant, tensor_codec_overrides=chosen_ov, gs=64)
    print(f"[finalize-v402] Quantized roundtrip ready: est_mgvz_zip={rt_rep.get('mgvz_zip_mib')} MiB, raw={rt_rep.get('raw_mib')} MiB", flush=True)

    # 1. Single-60s EVT calibration strictly on `cal_fit` (skip if cached from prior run)
    evt60_cache = args.work_dir / "cal_fit_evt60_cache.json"
    if evt60_cache.is_file():
        cal_rep = json.loads(evt60_cache.read_text(encoding="utf-8"))
        print(f"  [evt-60s] loaded cached: T={cal_rep['temperature_promo']} thr_5ucb={cal_rep['thr_5fpr_ucb']}", flush=True)
    else:
        cal_fit_ds = WebDatasetOmniWindowDatasetV400(args.shards_dir, sp_data["cal_fit"], win_sec=60, max_vis_frames=24, training=False, res_tier=0, seed=420)
        cal_fit_eval_src = _materialize_eval_batches(cal_fit_ds, batch_size=32, num_workers=args.num_workers, tag="cal_fit")
        cal_rep = fit_up_dedup_evt_calibration(m_quant, cal_fit_eval_src, device=device, mel_ext=mel_ext, use_bf16=False)
        evt60_cache.write_text(json.dumps(cal_rep), encoding="utf-8")
        print(f"  [evt-60s] T={cal_rep['temperature_promo']} alpha={cal_rep['start_alpha']} thr_nom={cal_rep['thr_5fpr_nominal']} thr_5ucb={cal_rep['thr_5fpr_ucb']} thr_2p5ucb={cal_rep['thr_2p5fpr_ucb']}", flush=True)
        del cal_fit_eval_src, cal_fit_ds
        gc.collect()

    # 2. Full-Video `stride=15s` Viterbi-DP Event-EVT + Cut-Point Decoder 5-Fold CV strictly on `cal_fit`!
    cal_fit_tl, cal_fit_fv_stats = run_full_video_sliding_eval(
        m_quant, args.shards_dir, sp_data["cal_fit"], device=device, mel_ext=mel_ext,
        win_sec=60, stride_sec=15, res_tier=0, max_vis_frames=24,
        gpu_batch_size=args.gpu_batch_size, num_workers=args.num_workers, tag="cal_fit",
    )
    dec_cfg, ev_cal_rep = fit_cutpoint_decoder_and_evt_on_cal_fit(cal_fit_tl, model_is_bidir=True)
    ev_cal_rep["full_vid_stats"] = cal_fit_fv_stats
    del cal_fit_tl, m_quant
    gc.collect()
    print(
        f"  [event-evt] thr_5ucb={ev_cal_rep['thr_5fpr_ucb']} thr_2p5ucb={ev_cal_rep['thr_2p5fpr_ucb']} thr_nom={ev_cal_rep['thr_5fpr_nominal']} "
        f"cfg=(b={dec_cfg.b_emit}, open={dec_cfg.c_open}, wc={dec_cfg.w_core}, as={dec_cfg.alpha_s}, ae={dec_cfg.alpha_e}) "
        f"cal_fit_F1={ev_cal_rep['cal_fit_event_eval']['event_f1_0p5']} IoU={ev_cal_rep['cal_fit_event_eval']['iou_med']}",
        flush=True,
    )

    # 3. Export official Pack-1 DEFLATE-9 ZIP (`Forb={}`, 100% unique binding, VOD & Live rehydration verified!)
    export_dir = args.work_dir / "release_pack1_omni_av"
    exp_rep = export_v400_av_plugin_bundle(
        model,
        out_dir=export_dir,
        manifest={
            "soup_report": soup_rep,
            "calibration": cal_rep,
            "cutpoint_decoder_cfg": dec_cfg.to_dict(),
            "event_calibration": ev_cal_rep,
            "qat_adopted": True,
            "prosody_stats": prosody_stats,
        },
        tensor_codec_overrides=chosen_ov,
        plan_name=chosen_plan,
        max_zip_mib=MAX_AV_PLUGIN_ZIP_MIB,
        verify_rehydrate=True,
    )
    assert exp_rep["all_ci_pass"], f"Pack-1 Export CI gate FAILED: {exp_rep}"

    summary = {
        "version": "v4.0.2-OmniPrism-AV",
        "plan_name": chosen_plan,
        "qat_adopted": True,
        "soup_winner": soup_rep.get("winner", "soup2_70_30(live+ema_0.9930)"),
        "calibration": {k: v for k, v in cal_rep.items() if k != "cal_fit_metrics"},
        "cutpoint_decoder_cfg": dec_cfg.to_dict(),
        "event_calibration": ev_cal_rep,
        "export_zip_mib": exp_rep["zip_mib"],
        "export_zip_path": exp_rep["zip_path"],
        "export_binding": exp_rep.get("binding"),
        "sec": round(time.perf_counter() - t0, 2),
    }
    (args.work_dir / "wave2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[finalize-v402] DONE in {summary['sec']}s! ZIP={exp_rep['zip_path']} ({exp_rep['zip_mib']} MiB)", flush=True)


if __name__ == "__main__":
    main()
