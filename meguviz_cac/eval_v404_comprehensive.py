"""MeguvizCAC-Omni v4.0.4 Comprehensive Full-Video Single-Decode Eval, Bootstrap & ORT Auditor.

Unpacks the shipped Pack-1 DEFLATE-9 ZIP into a clean temp dir and evaluates `cal_cert` (and Champion-only
`cac_video_bench`) using STRICTLY fixed `cal_fit` thresholds & `CutPointDecoderCfg` from `manifest_av.json`:
  - ZIP Integrity: exact 6-file allowlist, `<= 15.00 MiB` DEFLATE-9, `non_mgvz <= 0.200 MiB`, `100%` unique
    MGVZ12 binding, unified `FORBIDDEN_ONNX_OPS_V400` (`Forb={}`), pure-FP32 Opset-17 check.
  - Single-Decode `V0 + V1` `stride=15s` Full-Video Sliding Eval (`av`, `a_only`, `v_only`, `live_0_0`, `av_v1`):
      * Fixes `_evaluate_brand_slices` bug (reports `event_rec_0p5` & `pos_oog_rate` + `<=15s`/`>=60s` Recall;
        NEVER mixes full negative set into brand-bucket F1!) on `av_v0`, `live_0_0`, AND `av_v1`!
      * Persists `cal_cert` `.npz` timelines for instant 10,000-resample UP-clustered paired Bootstrap!
  - Real-Video ORT Parity (`max_diff < 1e-4`, `det_u32_xor === 0`) + 1T CPU Latency (VOD `15s/60s@16f/60s@24f`
    AND Live `(0,0)` `60s@24f`) + ORT Session Init ms + Peak RSS MiB!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from meguviz_cac.train_v400_omni import (
    evaluate_causal_streaming_split,
    run_full_video_sliding_eval_multimode,
)
from meguviz_cac.v230_onnx_engine import rehydrate_onnx_from_mgvz12
from meguviz_cac.v230_prism_hybrid import _is_deploy_tensor, unpack_mgvz12_state_dict
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    WebDatasetOmniWindowDatasetV400,
    merge_prosody5_with_vad3,
)
from meguviz_cac.v400_omni_model import MeguvizOmniV400Model, build_2d_coord_grid
from meguviz_cac.v400_omni_spec import (
    FORBIDDEN_ONNX_OPS_V400,
    MAX_AV_PLUGIN_ZIP_MIB,
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    PACK1_NON_MGVZ_OVERHEAD_MIB,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
    V400_OMNI_ARCH,
    V400_VERSION_TAG,
)
from meguviz_cac.v402_cutpoint_decoder import (
    CutPointDecoderCfg,
    evaluate_full_video_events,
    load_timelines_npz,
    save_timelines_npz,
    up_clustered_paired_bootstrap,
)

PLATFORM_BRANDS = {"brand:京东", "brand:淘宝", "brand:拼多多", "brand:唯品会", "京东", "淘宝", "拼多多", "唯品会"}
FORB_OPS = set(FORBIDDEN_ONNX_OPS_V400)


def _clean_brand_list(raw: Any) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = [x.strip() for x in raw.split(",") if x.strip()]
    out: List[str] = []
    for b in (raw if isinstance(raw, (list, tuple, set)) else []):
        s = str(b).strip()
        if s and s.lower() not in ("none", "null", "unknown", "other", "brand:unknown"):
            out.append(s)
    return out


def _collect_train_brands(train_records: Sequence[Dict[str, Any]]) -> Set[str]:
    seen: Set[str] = set()
    for r in train_records:
        for b in _clean_brand_list(r.get("brand_clusters") or r.get("brands")):
            if b not in PLATFORM_BRANDS:
                seen.add(b)
    return seen


def _brand_novelty_bucket(rec: Dict[str, Any], train_brands: Set[str]) -> str:
    """True 3-way brand-novelty bucket: `seen_known`, `unseen_brand`, `unknown`."""
    bs = [b for b in _clean_brand_list(rec.get("brand_clusters") or rec.get("brands")) if b not in PLATFORM_BRANDS]
    if bs:
        if any(b in train_brands for b in bs):
            return "seen_known"
        return "unseen_brand"
    if rec.get("brand_seen") is True:
        return "seen_known"
    return "unknown"


def _evaluate_brand_slices(
    timelines: Sequence[Dict[str, Any]],
    cfg: CutPointDecoderCfg,
    thr: float,
    train_brands: Set[str],
) -> Dict[str, Any]:
    """P0-8 Fixed brand-novelty slice evaluator: evaluates ONLY positive videos in each bucket
    (reports unbiased `event_rec_0p5`, `pos_oog_rate`, `iou_med`, `duration_slices`, `cutpoint_all`;
    NEVER distorts brand-bucket F1 by injecting the full unrelated negative set!).
    """
    out: Dict[str, Any] = {}
    for bucket in ("seen_known", "unseen_brand", "unknown"):
        pos_sub = [
            r for r in timelines
            if int(r["tier"]) == TIER1_BSB_GOLD and _brand_novelty_bucket(r, train_brands) == bucket
        ]
        if not pos_sub:
            out[bucket] = {
                "n_pos_vids": 0, "tp": 0, "fn": 0,
                "event_rec_0p5": None, "pos_oog_rate": None, "iou_med": None,
            }
            continue
        rep = evaluate_full_video_events(pos_sub, cfg, thr=thr)
        out[bucket] = {
            "n_pos_vids": len(pos_sub),
            "tp": rep["tp"],
            "fn": rep["fn"],
            "event_rec_0p5": rep["event_rec_0p5"],
            "pos_oog_rate": rep["out_of_gt_pos_fp_rate"],
            "iou_med": rep["iou_med"],
            "duration_slices": rep["duration_slices"],
            "cutpoint_all": rep["cutpoint_all"],
        }
    return out


def verify_zip_structure_and_opset(zip_path: Path, unpack_dir: Path) -> Dict[str, Any]:
    """Verify exact allowlist, DEFLATE-9 `<= 15.00 MiB`, `non_mgvz <= 0.200 MiB`, unified `Forb={}`, pure-FP32 Opset-17."""
    zip_mib = zip_path.stat().st_size / (1024.0 * 1024.0)
    non_mgvz_bytes = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        for info in zf.infolist():
            if not info.filename.endswith(".mgvz"):
                non_mgvz_bytes += int(info.compress_size)
        zf.extractall(unpack_dir)
    non_mgvz_mib = non_mgvz_bytes / (1024.0 * 1024.0)
    expected = sorted(PACK1_BOOTABLE_FILE_ALLOWLIST_V400)
    allowlist_ok = (names == expected)

    bmaps = json.loads((unpack_dir / "av_skel_bind_map.json").read_text(encoding="utf-8"))
    mgvz_path = unpack_dir / "bundle_v12_omni_av.mgvz"
    _, unpacked_sd = unpack_mgvz12_state_dict(mgvz_path)
    all_finite = all(bool(torch.isfinite(v).all().item()) for v in unpacked_sd.values())

    banned_dtypes = {
        int(onnx.TensorProto.FLOAT16),
        int(onnx.TensorProto.BFLOAT16),
        int(onnx.TensorProto.INT8),
        int(onnx.TensorProto.UINT8),
    }

    skel_checks: Dict[str, Any] = {}
    all_bound_keys: Set[str] = set()
    all_id_aliased: Set[str] = set()
    all_forb: Set[str] = set()
    all_opset17 = True
    non_fp32_violations: List[str] = []
    for skel_name in ("v400_vision_fp32.skel.onnx", "v400_audio_fp32.skel.onnx", "v400_fusion_temporal_fp32.skel.onnx"):
        rehyd_bytes = rehydrate_onnx_from_mgvz12(unpack_dir / skel_name, mgvz_path, bmaps[skel_name])
        om = onnx.load_from_string(rehyd_bytes)
        ops = {n.op_type for n in om.graph.node}
        forb = sorted(ops & FORB_OPS)
        all_forb.update(forb)
        opset = max((int(op.version) for op in om.opset_import if op.domain in ("", "ai.onnx")), default=0)
        if opset != 17:
            all_opset17 = False
        skel_non_fp32: List[str] = []
        for init in om.graph.initializer:
            if int(init.data_type) in banned_dtypes:
                skel_non_fp32.append(f"init:{init.name}:dtype={int(init.data_type)}")
        for node in om.graph.node:
            if node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and int(attr.i) in banned_dtypes:
                        skel_non_fp32.append(f"cast:{node.name}:to={int(attr.i)}")
        if skel_non_fp32:
            non_fp32_violations.extend([f"{skel_name}:{x}" for x in skel_non_fp32[:8]])
        bmap = bmaps[skel_name]
        for spec in bmap.values():
            all_bound_keys.add(str(spec["key"]) if isinstance(spec, dict) else str(spec))
        for node in om.graph.node:
            if node.op_type == "Identity" and len(node.input) == 1 and len(node.output) == 1:
                src_i, dst_o = node.input[0], node.output[0]
                if src_i in bmap and dst_o in unpacked_sd:
                    src_k = str(bmap[src_i]["key"]) if isinstance(bmap[src_i], dict) else str(bmap[src_i])
                    if src_k in unpacked_sd and torch.equal(unpacked_sd[src_k], unpacked_sd[dst_o]):
                        all_id_aliased.add(dst_o)
        skel_checks[skel_name] = {
            "opset": opset,
            "forb_ops": forb,
            "pure_fp32_ok": (len(skel_non_fp32) == 0),
            "n_bound_inits": len(bmap),
            "n_inputs": len(om.graph.input),
            "n_outputs": len(om.graph.output),
        }

    expected_mgvz_keys = set(unpacked_sd.keys())
    unbound = sorted(expected_mgvz_keys - all_bound_keys - all_id_aliased)
    pure_fp32_ok = (len(non_fp32_violations) == 0)
    return {
        "zip_mib": round(zip_mib, 4),
        "non_mgvz_mib": round(non_mgvz_mib, 4),
        "non_mgvz_budget_mib": round(PACK1_NON_MGVZ_OVERHEAD_MIB, 4),
        "zip_under_budget": bool(zip_mib <= MAX_AV_PLUGIN_ZIP_MIB),
        "non_mgvz_under_budget": bool(non_mgvz_mib <= PACK1_NON_MGVZ_OVERHEAD_MIB),
        "allowlist_ok": allowlist_ok,
        "files": names,
        "all_mgvz_finite": all_finite,
        "all_opset17": all_opset17,
        "pure_fp32_ok": pure_fp32_ok,
        "non_fp32_violations": non_fp32_violations[:16],
        "n_mgvz_tensors": len(expected_mgvz_keys),
        "n_unique_bound_tensors": len(all_bound_keys),
        "n_id_aliased": len(all_id_aliased),
        "unbound_mgvz_keys": unbound,
        "forb_ops": sorted(all_forb),
        "skeletons": skel_checks,
        "zip_ci_pass": bool(
            allowlist_ok
            and zip_mib <= MAX_AV_PLUGIN_ZIP_MIB
            and non_mgvz_mib <= PACK1_NON_MGVZ_OVERHEAD_MIB
            and all_finite
            and all_opset17
            and pure_fp32_ok
            and len(unbound) == 0
            and len(all_forb) == 0
        ),
    }


@torch.no_grad()
def verify_real_32vid_ort_parity_and_1t_latency(
    model_fp32_cpu: MeguvizOmniV400Model,
    unpack_dir: Path,
    shards_dir: Path,
    eval_records: List[Dict[str, Any]],
    n_videos: int = 32,
    win_sec: int = 60,
    max_vis_frames: int = 24,
) -> Dict[str, Any]:
    """Verify real-video PyTorch FP32 vs Rehydrated ORT CPU (VOD & Live) + 1T CPU Latency (VOD & Live) + ORT init ms + Peak RSS."""
    t0 = time.perf_counter()
    bmaps = json.loads((unpack_dir / "av_skel_bind_map.json").read_text(encoding="utf-8"))
    mgvz_path = unpack_dir / "bundle_v12_omni_av.mgvz"

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    t_init0 = time.perf_counter()
    s_vis = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_vision_fp32.skel.onnx", mgvz_path, bmaps["v400_vision_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )
    t_init1 = time.perf_counter()
    s_aud = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_audio_fp32.skel.onnx", mgvz_path, bmaps["v400_audio_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )
    t_init2 = time.perf_counter()
    s_ft = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_fusion_temporal_fp32.skel.onnx", mgvz_path, bmaps["v400_fusion_temporal_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )
    t_init3 = time.perf_counter()
    ort_init_ms = {
        "vision_ms": round((t_init1 - t_init0) * 1000.0, 2),
        "audio_ms": round((t_init2 - t_init1) * 1000.0, 2),
        "fusion_temporal_ms": round((t_init3 - t_init2) * 1000.0, 2),
        "total_ms": round((t_init3 - t_init0) * 1000.0, 2),
    }

    ds = WebDatasetOmniWindowDatasetV400(
        shards_dir, eval_records, win_sec=win_sec, max_vis_frames=max_vis_frames, training=False, res_tier=0, seed=440
    )
    pos_idx = [i for i, r in enumerate(ds.records) if int(r.get("sup_tier", 0)) == TIER1_BSB_GOLD][: max(1, n_videos // 2)]
    neg_idx = [i for i, r in enumerate(ds.records) if int(r.get("sup_tier", 0)) == TIER0_CLEAN_HN][: max(1, n_videos - len(pos_idx))]
    pick_idx = pos_idx + neg_idx

    mel_ext_cpu = GpuLogMelProsodyExtractorV400(
        apply_causal_agc=True, agc_target_rms=float(V400_OMNI_ARCH["causal_agc_target_rms"])
    ).eval()
    model_fp32_cpu = model_fp32_cpu.to("cpu").eval()

    mode_diffs: Dict[str, Dict[str, float]] = {
        "vod_600_60": {"promo": 0.0, "core": 0.0, "start": 0.0, "end": 0.0, "dt_end": 0.0},
        "live_0_0": {"promo": 0.0, "core": 0.0, "start": 0.0, "end": 0.0, "dt_end": 0.0},
    }
    det_u32_xor = 0

    for k_i, idx in enumerate(pick_idx):
        item = ds[idx]
        wav = item["wav"].unsqueeze(0)
        mel, pros5 = mel_ext_cpu(wav)
        mel_m = item["mel_mask"].unsqueeze(0)
        aud_p = item["aud_pos_ids"].unsqueeze(0)
        q_p = item["q_aud_pos"].unsqueeze(0)
        v_img = item["vis_images"]
        v_crd = item["vis_coords_2d"]
        v_tier = item["vis_res_tier_id"]
        v_msk = item["vis_frame_mask"]
        v_pos = item["vis_frame_pos"]
        p_msk = item["pros_mask"].unsqueeze(0)
        p_pos = item["pros_pos"].unsqueeze(0)

        ao_pt = model_fp32_cpu.forward_audio(mel, mel_m, aud_p, return_aux=False)
        p8_pt = merge_prosody5_with_vad3(pros5, ao_pt["vad_probs"])
        q4_pt, _ = model_fp32_cpu.vision(v_img, v_crd, v_tier, v_msk, return_dense=False)
        nq = int(q4_pt.shape[1])
        vt_pt = q4_pt.reshape(1, -1, int(model_fp32_cpu.cfg["dim"]))
        vm_pt = v_msk.unsqueeze(-1).expand(-1, nq).reshape(1, -1)
        vp_pt = v_pos.unsqueeze(-1).expand(-1, nq).reshape(1, -1)

        aud_feed = {"mel": mel.numpy(), "mel_mask": mel_m.numpy(), "aud_pos_ids": aud_p.numpy()}
        vis_feed = {"images": v_img.numpy(), "coords_2d": v_crd.numpy(), "res_tier_id": v_tier.numpy(), "vis_mask": v_msk.numpy()}
        qa_ort, qm_ort, vp_ort = s_aud.run(None, aud_feed)
        q4_ort = s_vis.run(None, vis_feed)[0]
        if k_i < 4:
            qa_ort2, qm_ort2, vp_ort2 = s_aud.run(None, aud_feed)
            q4_ort2 = s_vis.run(None, vis_feed)[0]
            for a, b in ((qa_ort, qa_ort2), (qm_ort, qm_ort2), (vp_ort, vp_ort2), (q4_ort, q4_ort2)):
                det_u32_xor |= int(np.bitwise_xor(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32)).max())
        p8_ort = merge_prosody5_with_vad3(pros5, torch.from_numpy(vp_ort)).numpy()
        vt_ort = q4_ort.reshape(1, -1, int(model_fp32_cpu.cfg["dim"]))

        modes_to_check = [("vod_600_60", 600, 60)]
        if k_i < 8:
            modes_to_check.append(("live_0_0", 0, 0))
        for mname, la_v, tla_v in modes_to_check:
            ft_pt = model_fp32_cpu.forward_fusion_temporal(
                ao_pt["q_aud"], ao_pt["q_mask"], q_p, vt_pt, vm_pt, vp_pt, p8_pt, p_msk, p_pos,
                lookahead_ticks=torch.tensor([la_v], dtype=torch.long),
                temporal_lookahead_sec=torch.tensor([tla_v], dtype=torch.long),
            )
            ft_feed = {
                "q_aud": qa_ort, "q_aud_mask": qm_ort, "q_aud_pos": q_p.numpy(),
                "vis_tok": vt_ort, "vis_mask": vm_pt.numpy(), "vis_pos": vp_pt.numpy(),
                "pros_feat": p8_ort, "pros_mask": p_msk.numpy(), "pros_pos": p_pos.numpy(),
                "lookahead_ticks": np.array([la_v], dtype=np.int64),
                "temporal_lookahead_sec": np.array([tla_v], dtype=np.int64),
            }
            lp_o, lc_o, ls_o, le_o, dte_o, _m1_o = s_ft.run(None, ft_feed)
            for key_o, pt_k, o_arr in (
                ("promo", "logit_promo_t", lp_o),
                ("core", "logit_core_t", lc_o),
                ("start", "logit_start_t", ls_o),
                ("end", "logit_end_t", le_o),
                ("dt_end", "dt_end_t", dte_o),
            ):
                assert np.all(np.isfinite(o_arr)), f"Non-finite ORT output {key_o} on video {k_i} ({mname})!"
                mode_diffs[mname][key_o] = max(mode_diffs[mname][key_o], float(np.abs(ft_pt[pt_k].numpy() - o_arr).max()))
            if k_i < 4:
                lp_o2, lc_o2, ls_o2, le_o2, dte_o2, _ = s_ft.run(None, ft_feed)
                for a, b in ((lp_o, lp_o2), (lc_o, lc_o2), (ls_o, ls_o2), (le_o, le_o2), (dte_o, dte_o2)):
                    det_u32_xor |= int(np.bitwise_xor(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32)).max())

    # 1-Thread CPU Latency Benchmark (`15s@6f`, `60s@16f`, `60s@24f` VOD AND `60s@24f` Live `(0,0)`!)
    rng = np.random.default_rng(7)
    lat_report: Dict[str, Any] = {}
    bench_cases = (
        ("win_15s_6f", 15, 6, 600, 60),
        ("win_60s_16f", 60, 16, 600, 60),
        ("win_60s_24f", 60, 24, 600, 60),
        ("win_60s_24f_live_0_0", 60, 24, 0, 0),
    )
    for tag_l, w_s, n_vf, la_v, tla_v in bench_cases:
        t_mel = w_s * 100
        t_12 = int(math.ceil(t_mel / 8.0))
        t_q = int(math.ceil(t_12 / 8.0)) * 4
        n_p = w_s * 2
        f_vis = {
            "images": rng.standard_normal((n_vf, 3, 90, 160)).astype(np.float32),
            "coords_2d": build_2d_coord_grid(3, 5, torch.device("cpu")).expand(n_vf, -1, -1).numpy(),
            "res_tier_id": np.zeros((n_vf,), dtype=np.int64),
            "vis_mask": np.ones((n_vf,), dtype=np.float32),
        }
        f_aud = {
            "mel": rng.standard_normal((1, t_mel, 80)).astype(np.float32),
            "mel_mask": np.ones((1, t_mel), dtype=np.float32),
            "aud_pos_ids": (np.arange(t_12, dtype=np.int64) * 4)[None, :],
        }
        q4_d = s_vis.run(None, f_vis)[0]
        qa_d, qm_d, _ = s_aud.run(None, f_aud)
        f_ft = {
            "q_aud": qa_d, "q_aud_mask": qm_d, "q_aud_pos": (np.arange(t_q, dtype=np.int64) * 8)[None, :],
            "vis_tok": q4_d.reshape(1, n_vf * 4, 256),
            "vis_mask": np.ones((1, n_vf * 4), dtype=np.float32),
            "vis_pos": np.repeat(np.linspace(0, w_s * 50 - 50, n_vf, dtype=np.int64), 4)[None, :],
            "pros_feat": rng.standard_normal((1, n_p, 8)).astype(np.float32),
            "pros_mask": np.ones((1, n_p), dtype=np.float32),
            "pros_pos": ((np.arange(n_p, dtype=np.int64) + 1) * 25)[None, :],
            "lookahead_ticks": np.array([la_v], dtype=np.int64),
            "temporal_lookahead_sec": np.array([tla_v], dtype=np.int64),
        }
        for _ in range(3):
            s_vis.run(None, f_vis); s_aud.run(None, f_aud); s_ft.run(None, f_ft)
        tv, ta, tf, tt = [], [], [], []
        for _ in range(12):
            t_a0 = time.perf_counter()
            s_vis.run(None, f_vis)
            t_a1 = time.perf_counter()
            s_aud.run(None, f_aud)
            t_a2 = time.perf_counter()
            s_ft.run(None, f_ft)
            t_a3 = time.perf_counter()
            tv.append((t_a1 - t_a0) * 1000.0)
            ta.append((t_a2 - t_a1) * 1000.0)
            tf.append((t_a3 - t_a2) * 1000.0)
            tt.append((t_a3 - t_a0) * 1000.0)
        lat_report[f"{tag_l}_1t_ms"] = {
            "vision_med_ms": round(float(np.median(tv)), 2),
            "audio_med_ms": round(float(np.median(ta)), 2),
            "fusion_temporal_med_ms": round(float(np.median(tf)), 2),
            "total_med_ms": round(float(np.median(tt)), 2),
            "total_p95_ms": round(float(np.percentile(tt, 95)), 2),
            "n_vis_frames": n_vf,
        }

    peak_rss_mib = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2) if os.name != "nt" else None
    worst_diff = max(max(d.values()) for d in mode_diffs.values())
    return {
        "n_real_videos_checked": len(pick_idx),
        "mode_max_diffs": {m: {k: round(v, 7) for k, v in d.items()} for m, d in mode_diffs.items()},
        "worst_max_diff": round(worst_diff, 7),
        "det_u32_xor": int(det_u32_xor),
        "parity_pass": bool(worst_diff < 1e-4 and det_u32_xor == 0),
        "ort_init_ms": ort_init_ms,
        "peak_rss_mib": peak_rss_mib,
        "latency_1t_cpu": lat_report,
        "sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    if os.name != "nt":
        torch.multiprocessing.set_sharing_strategy("file_system")

    ap = argparse.ArgumentParser(description="MeguvizCAC-Omni v4.0.4 Comprehensive Single-Decode Eval & Bootstrap Auditor")
    ap.add_argument("--zip-path", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--gpu-batch-size", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--n-ort-vids", type=int, default=32)
    ap.add_argument("--stride-sec", type=int, default=15)
    ap.add_argument("--skip-v1", action="store_true")
    ap.add_argument("--skip-bench", action="store_true", help="Evaluate cal_cert only (Champion-only bench discipline!)")
    ap.add_argument("--bench-only", action="store_true", help="Evaluate cac_video_bench + ORT only (for final Champion!)")
    ap.add_argument("--skip-ort", action="store_true")
    ap.add_argument("--save-cert-npz-dir", type=Path, default=None)
    ap.add_argument("--bootstrap-ref-dir", type=Path, default=None)
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sp_data = json.loads(args.splits_json.read_text(encoding="utf-8"))
    train_brands = _collect_train_brands(sp_data.get("train_vid", []))
    print(f"[eval-v404] loaded splits: train_brands={len(train_brands)}, cal_cert={len(sp_data['cal_cert'])}, bench={len(sp_data['cac_video_bench'])}", flush=True)

    with tempfile.TemporaryDirectory(prefix="meguviz_v404_eval_") as tmp:
        unpack_dir = Path(tmp)
        zip_audit = verify_zip_structure_and_opset(args.zip_path, unpack_dir)
        print(
            f"[eval-v404] ZIP audit: size={zip_audit['zip_mib']} MiB (non_mgvz={zip_audit['non_mgvz_mib']} MiB <= {PACK1_NON_MGVZ_OVERHEAD_MIB}), "
            f"bound={zip_audit['n_unique_bound_tensors']}/{zip_audit['n_mgvz_tensors']}, "
            f"opset17={zip_audit['all_opset17']}, fp32={zip_audit['pure_fp32_ok']}, Forb={zip_audit['forb_ops']}, pass={zip_audit['zip_ci_pass']}",
            flush=True,
        )
        assert zip_audit["zip_ci_pass"], f"ZIP integrity/opset gate FAILED: {zip_audit}"

        manifest = json.loads((unpack_dir / "manifest_av.json").read_text(encoding="utf-8"))
        ev_cal = manifest["event_calibration"]
        dec_cfg = CutPointDecoderCfg.from_dict(manifest["cutpoint_decoder_cfg"])
        thr_5 = float(ev_cal["thr_5fpr_ucb"])
        thr_2p5 = float(ev_cal["thr_2p5fpr_ucb"])
        thr_nom = float(ev_cal["thr_5fpr_nominal"])

        live_ev_cal = manifest.get("live_event_calibration")
        live_dec_cfg_d = manifest.get("live_cutpoint_decoder_cfg")
        has_dedicated_live_evt = bool(live_ev_cal is not None and live_dec_cfg_d is not None)
        live_dec_cfg = CutPointDecoderCfg.from_dict(live_dec_cfg_d) if has_dedicated_live_evt else dec_cfg
        live_thr_5 = float(live_ev_cal["thr_5fpr_ucb"]) if has_dedicated_live_evt else thr_5
        live_thr_2p5 = float(live_ev_cal["thr_2p5fpr_ucb"]) if has_dedicated_live_evt else thr_2p5

        # Hydrate PyTorch FP32 model STRICTLY from shipped MGVZ12 weights + manifest arch flags!
        m_cfg = dict(V400_OMNI_ARCH)
        m_cfg["temporal_loop_k"] = int(manifest.get("temporal_loop_k", 1))
        m_cfg["temporal_use_p1b_requery"] = bool(manifest.get("temporal_use_p1b_requery", False))
        model = MeguvizOmniV400Model(cfg=m_cfg, use_bn=False).eval()
        _, mgvz_sd = unpack_mgvz12_state_dict(unpack_dir / "bundle_v12_omni_av.mgvz")
        cur_sd = model.state_dict()
        deploy_keys = [k for k in cur_sd.keys() if _is_deploy_tensor(k)]
        missing_k = [k for k in deploy_keys if k not in mgvz_sd]
        assert not missing_k, f"Missing deploy keys in shipped MGVZ12: {missing_k[:8]}"
        for k in deploy_keys:
            cur_sd[k] = mgvz_sd[k].to(cur_sd[k].dtype)
        model.load_state_dict(cur_sd, strict=True)
        model = model.to(device).eval()

        mel_ext = GpuLogMelProsodyExtractorV400(
            apply_causal_agc=True, agc_target_rms=float(V400_OMNI_ARCH["causal_agc_target_rms"])
        ).to(device).eval()

        def _eval_split(split_name: str, recs: List[Dict[str, Any]], include_v1: bool, save_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Optional[Dict[str, List[Dict[str, Any]]]]]:
            res: Dict[str, Any] = {"n_split_total": len(recs)}
            modes_run: List[str] = ["av", "a_only", "v_only", "live_0_0"]
            if include_v1 and (not args.skip_v1):
                modes_run.append("av_v1")
            tls_map, st_all = run_full_video_sliding_eval_multimode(
                model, args.shards_dir, recs, device=device, mel_ext=mel_ext,
                modes=tuple(modes_run), win_sec=60, stride_sec=args.stride_sec, res_tier=0, max_vis_frames=24,
                gpu_batch_size=args.gpu_batch_size, num_workers=args.num_workers,
                consensus_cfg=dec_cfg, tag=f"{split_name}_single_decode",
            )
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                save_timelines_npz(save_dir / "cert_av.npz", tls_map["av"])
                save_timelines_npz(save_dir / "cert_live.npz", tls_map["live_0_0"])
                save_timelines_npz(save_dir / "cert_aonly.npz", tls_map["a_only"])
                (save_dir / "cert_evt_meta.json").write_text(
                    json.dumps({
                        "arm_name": manifest.get("arm_name"),
                        "vod_cfg": dec_cfg.to_dict(),
                        "vod_thr_5ucb": thr_5,
                        "live_cfg": live_dec_cfg.to_dict(),
                        "live_thr_5ucb": live_thr_5,
                    }, indent=2),
                    encoding="utf-8",
                )
            for mod in ("av", "a_only", "v_only"):
                tl = tls_map[mod]
                ev_5 = evaluate_full_video_events(tl, dec_cfg, thr=thr_5)
                ev_2p5 = evaluate_full_video_events(tl, dec_cfg, thr=thr_2p5)
                ev_nom = evaluate_full_video_events(tl, dec_cfg, thr=thr_nom)
                brand_sl = _evaluate_brand_slices(tl, dec_cfg, thr=thr_5, train_brands=train_brands) if mod == "av" else None
                res[f"{mod}_v0"] = {
                    "stats": st_all,
                    "at_thr_5fpr_ucb": ev_5,
                    "at_thr_2p5fpr_ucb": ev_2p5,
                    "at_thr_5fpr_nominal": ev_nom,
                    "brand_slices": brand_sl,
                }
            res["delta_av_minus_aonly"] = {
                "event_f1_0p5": round(res["av_v0"]["at_thr_5fpr_ucb"]["event_f1_0p5"] - res["a_only_v0"]["at_thr_5fpr_ucb"]["event_f1_0p5"], 5),
                "iou_med": round(res["av_v0"]["at_thr_5fpr_ucb"]["iou_med"] - res["a_only_v0"]["at_thr_5fpr_ucb"]["iou_med"], 5),
                "full_vid_fpr": round(res["av_v0"]["at_thr_5fpr_ucb"]["full_vid_fpr"] - res["a_only_v0"]["at_thr_5fpr_ucb"]["full_vid_fpr"], 5),
                "fp_per_hr": round(res["av_v0"]["at_thr_5fpr_ucb"]["fp_per_hr"] - res["a_only_v0"]["at_thr_5fpr_ucb"]["fp_per_hr"], 5),
            }
            res["live_causal_0_0"] = {
                "stats": st_all,
                "dedicated_live_evt": has_dedicated_live_evt,
                "at_live_thr_5fpr_ucb": evaluate_full_video_events(tls_map["live_0_0"], live_dec_cfg, thr=live_thr_5),
                "at_live_thr_2p5fpr_ucb": evaluate_full_video_events(tls_map["live_0_0"], live_dec_cfg, thr=live_thr_2p5),
                "at_vod_thr_5fpr_ucb": evaluate_full_video_events(tls_map["live_0_0"], dec_cfg, thr=thr_5),
                "brand_slices": _evaluate_brand_slices(tls_map["live_0_0"], live_dec_cfg, thr=live_thr_5, train_brands=train_brands),
            }
            if "av_v1" in tls_map:
                res["av_v1_256x144"] = {
                    "stats": st_all,
                    "at_thr_5fpr_ucb": evaluate_full_video_events(tls_map["av_v1"], dec_cfg, thr=thr_5),
                    "brand_slices": _evaluate_brand_slices(tls_map["av_v1"], dec_cfg, thr=thr_5, train_brands=train_brands),
                }
            keep_tls = {"av": tls_map["av"], "live_0_0": tls_map["live_0_0"]} if args.bootstrap_ref_dir is not None else None
            del tls_map
            return res, keep_tls

        cal_cert_res: Optional[Dict[str, Any]] = None
        bootstrap_res: Optional[Dict[str, Any]] = None
        if not args.bench_only:
            cal_cert_res, cert_tls_kept = _eval_split("cal_cert", sp_data["cal_cert"], include_v1=True, save_dir=args.save_cert_npz_dir)
            if args.bootstrap_ref_dir is not None and cert_tls_kept is not None:
                ref_meta_p = args.bootstrap_ref_dir / "cert_evt_meta.json"
                if ref_meta_p.is_file() and (args.bootstrap_ref_dir / "cert_av.npz").is_file():
                    rm = json.loads(ref_meta_p.read_text(encoding="utf-8"))
                    ref_av_tl = load_timelines_npz(args.bootstrap_ref_dir / "cert_av.npz")
                    ref_live_tl = load_timelines_npz(args.bootstrap_ref_dir / "cert_live.npz")
                    b_vod = up_clustered_paired_bootstrap(
                        ref_av_tl, CutPointDecoderCfg.from_dict(rm["vod_cfg"]), float(rm["vod_thr_5ucb"]),
                        cert_tls_kept["av"], dec_cfg, thr_5, n_resamples=10000, seed=404,
                    )
                    b_live = up_clustered_paired_bootstrap(
                        ref_live_tl, CutPointDecoderCfg.from_dict(rm["live_cfg"]), float(rm["live_thr_5ucb"]),
                        cert_tls_kept["live_0_0"], live_dec_cfg, live_thr_5, n_resamples=10000, seed=405,
                    )
                    bootstrap_res = {"ref_arm": rm.get("arm_name"), "vod_av": b_vod, "live_0_0": b_live}
                    print(
                        f"[eval-v404] Bootstrap vs `{rm.get('arm_name')}`: "
                        f"VOD dF1={b_vod['delta']['event_f1_0p5']:+.4f} P>0={b_vod['p_df1_gt_0']:.4f} promoted={b_vod['promoted']} | "
                        f"Live dF1={b_live['delta']['event_f1_0p5']:+.4f} P>0={b_live['p_df1_gt_0']:.4f} promoted={b_live['promoted']}",
                        flush=True,
                    )
            del cert_tls_kept

        bench_res: Optional[Dict[str, Any]] = None
        if not args.skip_bench:
            bench_res, _ = _eval_split("cac_video_bench", sp_data["cac_video_bench"], include_v1=True, save_dir=None)

        cc_60s_met: Optional[Dict[str, Any]] = None
        if not args.bench_only:
            cc_ds = WebDatasetOmniWindowDatasetV400(args.shards_dir, sp_data["cal_cert"], win_sec=60, max_vis_frames=24, training=False, res_tier=0, seed=430)
            cc_loader = torch.utils.data.DataLoader(cc_ds, batch_size=min(32, max(1, len(cc_ds))), shuffle=False, num_workers=args.num_workers)
            _, cc_60s_met = evaluate_causal_streaming_split(
                model, cc_loader, device=device, mel_ext=mel_ext, use_bf16=False,
                fixed_thr_logit=float(manifest["calibration"]["thr_5fpr_ucb"]),
                start_alpha=float(manifest["calibration"]["start_alpha"]),
                collect_cross_diag=True,
            )
            del cc_loader, cc_ds
            gc.collect()

        ort_rep: Optional[Dict[str, Any]] = None
        if not args.skip_ort:
            ort_recs = sp_data["cac_video_bench"] if (not args.skip_bench) else sp_data["cal_cert"]
            ort_rep = verify_real_32vid_ort_parity_and_1t_latency(
                model.to("cpu"), unpack_dir, args.shards_dir, ort_recs,
                n_videos=args.n_ort_vids, win_sec=60, max_vis_frames=24,
            )
            print(
                f"[eval-v404] ORT {args.n_ort_vids}-vid parity: worst_diff={ort_rep['worst_max_diff']}, "
                f"xor={ort_rep['det_u32_xor']}, init={ort_rep['ort_init_ms']['total_ms']}ms, "
                f"rss={ort_rep['peak_rss_mib']}MiB, pass={ort_rep['parity_pass']}",
                flush=True,
            )
            assert ort_rep["parity_pass"], f"ORT parity/determinism gate FAILED: {ort_rep}"

        report = {
            "version": V400_VERSION_TAG,
            "arm_name": manifest.get("arm_name"),
            "temporal_loop_k": int(manifest.get("temporal_loop_k", 1)),
            "temporal_use_p1b_requery": bool(manifest.get("temporal_use_p1b_requery", False)),
            "zip_path": str(args.zip_path),
            "zip_audit": zip_audit,
            "manifest_qat_audit": {
                "plan_name": manifest.get("plan_name"),
                "qat_adopted": manifest.get("qat_adopted"),
                "ptq_fit_sel": manifest.get("ptq_fit_sel"),
                "post_qat_fit_sel": manifest.get("post_qat_fit_sel"),
                "ptq_live_wf1": manifest.get("ptq_live_wf1"),
                "post_qat_live_wf1": manifest.get("post_qat_live_wf1"),
            },
            "fixed_cal_fit_event_thresholds": {
                "thr_5fpr_ucb": thr_5,
                "thr_2p5fpr_ucb": thr_2p5,
                "thr_5fpr_nominal": thr_nom,
                "cutpoint_decoder_cfg": dec_cfg.to_dict(),
            },
            "fixed_cal_fit_live_event_thresholds": {
                "dedicated_live_evt": has_dedicated_live_evt,
                "thr_5fpr_ucb": live_thr_5,
                "thr_2p5fpr_ucb": live_thr_2p5,
                "cutpoint_decoder_cfg": live_dec_cfg.to_dict(),
            },
            "cal_cert_full_video": cal_cert_res,
            "bootstrap_vs_ref": bootstrap_res,
            "cac_video_bench_full_video": bench_res,
            "cal_cert_60s_cross_diag": cc_60s_met,
            "ort_parity_and_latency": ort_rep,
            "total_sec": round(time.perf_counter() - t_all, 2),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[eval-v404] SAVED -> {args.out_json} (total={report['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
