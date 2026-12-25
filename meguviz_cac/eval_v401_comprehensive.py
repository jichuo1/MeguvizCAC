"""MeguvizCAC-Omni v4.0.1 Comprehensive Single-Decode Audit & Real-Video ORT Parity Evaluator.

Unpacks the shipped Pack-1 DEFLATE-9 ZIP into a clean temp dir and evaluates `cal_cert` + `cac_video_bench`
using STRICTLY fixed `cal_fit` thresholds from `manifest_av.json` (ZERO oracle tuning, ZERO leakage):
  - Single-decode feature reuse for `A+V`, `A-only`, `V-only` ablations + `Delta(A+V - A-only)`
  - `Tier-V0 (160x90)` vs `Tier-V1 (256x144)` on `cac_video_bench`
  - Exact `n_evaluated` vs `n_split_total` + `missing_video_ids`
  - Sub-slices: `unseen_brand` vs `seen_brand`, `CLEAN / HN1 / HN2 / HN3 / HN4` FPR at all 3 EVT thresholds
  - Strict causal `onset_2s (all & low_jit)`, `onset_2p64s (chunk-flush)`, `onset_5s`, `onset_10s`, Event-F1@0.5, Median TTD
  - Cross-attention anti-collapse telemetry (`res_ratio`, `p_vis`, `p_pros`, `p_null`, `gate_abs_mean`)
  - 32 real videos from `cac_video_bench`: PyTorch FP32 vs Rehydrated ORT CPU (`max_diff < 1e-4`, `u32_xor === 0`)
  - 1-Thread (`intra_op_num_threads=1`) CPU latency benchmark for 15s and 60s windows (Vision + Audio + Fusion/Temporal)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from meguviz_cac.train_v400_omni import (
    _auroc_pr_simple,
    _extract_strict_causal_onset_peaks,
)
from meguviz_cac.v230_onnx_engine import rehydrate_onnx_from_mgvz12
from meguviz_cac.v230_prism_hybrid import _is_deploy_tensor, unpack_mgvz12_state_dict
from meguviz_cac.v400_omni_data import (
    GpuLogMelProsodyExtractorV400,
    TarShardIndexV400,
    WebDatasetOmniWindowDatasetV400,
    merge_prosody5_with_vad3,
)
from meguviz_cac.v400_omni_model import MeguvizOmniV400Model, build_2d_coord_grid
from meguviz_cac.v400_omni_spec import (
    PACK1_BOOTABLE_FILE_ALLOWLIST_V400,
    TIER0_CLEAN_HN,
    TIER1_BSB_GOLD,
)

PLATFORM_BRANDS = {"brand:京东", "brand:淘宝", "brand:拼多多", "brand:唯品会"}


def _hn_group(label: str) -> str:
    u = str(label or "").upper()
    if u.startswith("HN1"):
        return "HN1"
    if u.startswith("HN2"):
        return "HN2"
    if u.startswith("HN3"):
        return "HN3"
    if u.startswith("HN4"):
        return "HN4"
    if u.startswith("HN"):
        return "HN_OTHER"
    return "CLEAN"


def _compute_event_f1_and_ttd(
    scores_list: List[np.ndarray],
    valid_list: List[np.ndarray],
    tiers: List[int],
    win_starts: List[float],
    seg_starts: List[np.ndarray],
    seg_ends: List[np.ndarray],
    seg_valid: List[np.ndarray],
    thr: float,
    iou_thr: float = 0.5,
) -> Dict[str, Any]:
    """Compute strict 1 Hz Event-F1@IoU=0.5 and Median TTD (seconds) on Tier-1 positive segments."""
    tp = 0
    fp = 0
    fn = 0
    ttds: List[float] = []

    for sc, val, tier, ws, sst, sed, sva in zip(scores_list, valid_list, tiers, win_starts, seg_starts, seg_ends, seg_valid):
        n_bins = int(sc.shape[0])
        valid_idx = np.where(val)[0]
        if valid_idx.size == 0:
            continue
        win_end = float(ws) + float(int(valid_idx[-1]) + 1)

        # Predicted contiguous intervals `[ws + a, ws + b + 1]` where `val & (sc > thr)`
        fired = val & (sc > thr)
        pred_segs: List[Tuple[float, float]] = []
        k = 0
        while k < n_bins:
            if fired[k]:
                k0 = k
                while k < n_bins and fired[k]:
                    k += 1
                pred_segs.append((float(ws) + float(k0), float(ws) + float(k)))
            else:
                k += 1

        gt_segs: List[Tuple[float, float]] = []
        if int(tier) == TIER1_BSB_GOLD:
            for si in range(int(sva.shape[0])):
                if float(sva[si]) < 0.5:
                    continue
                st_c = max(float(ws), float(sst[si]))
                ed_c = min(win_end, float(sed[si]))
                if ed_c > st_c + 0.5:
                    gt_segs.append((st_c, ed_c))
                    # Time-To-Detection: earliest firing bin with `bin_end > st` and `bin_start < ed`
                    st_raw = float(sst[si])
                    ed_raw = float(sed[si])
                    bin_ends = float(ws) + np.arange(n_bins, dtype=np.float64) + 1.0
                    bin_starts = bin_ends - 1.0
                    hit_bins = np.where(fired & (bin_ends > st_raw) & (bin_starts < ed_raw))[0]
                    if hit_bins.size > 0:
                        ttds.append(max(0.0, float(bin_ends[int(hit_bins[0])] - st_raw)))

        if int(tier) == TIER0_CLEAN_HN:
            fp += len(pred_segs)
        elif int(tier) == TIER1_BSB_GOLD and gt_segs:
            matched_gt: Set[int] = set()
            for ps, pe in pred_segs:
                best_j = -1
                best_iou = 0.0
                for j, (gs, ge) in enumerate(gt_segs):
                    if j in matched_gt:
                        continue
                    inter = max(0.0, min(pe, ge) - max(ps, gs))
                    union = max(1e-6, max(pe, ge) - min(ps, gs))
                    iou = inter / union
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= iou_thr:
                    tp += 1
                    matched_gt.add(best_j)
                else:
                    fp += 1
            fn += len(gt_segs) - len(matched_gt)

    prec = float(tp) / float(max(1, tp + fp))
    rec = float(tp) / float(max(1, tp + fn))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "event_f1_0p5": round(f1, 6),
        "event_prec_0p5": round(prec, 6),
        "event_rec_0p5": round(rec, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "median_ttd_sec": round(float(np.median(ttds)), 3) if ttds else None,
        "p75_ttd_sec": round(float(np.percentile(ttds, 75)), 3) if ttds else None,
        "n_detected_segs": len(ttds),
    }


def _summarize_mode(
    scores_list: List[np.ndarray],
    valid_list: List[np.ndarray],
    records: List[Dict[str, Any]],
    win_starts: List[float],
    seg_starts: List[np.ndarray],
    seg_ends: List[np.ndarray],
    seg_sjits: List[np.ndarray],
    seg_valid: List[np.ndarray],
    thresholds: Dict[str, float],
    unseen_brand_set: Optional[Set[str]] = None,
    include_slices: bool = False,
) -> Dict[str, Any]:
    n = len(scores_list)
    vid_peaks = np.empty((n,), dtype=np.float64)
    vid_labels = np.empty((n,), dtype=np.float64)
    vid_ups = np.empty((n,), dtype=np.int64)
    vid_tiers: List[int] = []
    vid_labels_str: List[str] = []

    onset_windows = (2.0, 2.64, 5.0, 10.0)
    onset_all: Dict[float, List[float]] = {w: [] for w in onset_windows}
    onset_lowjit: Dict[float, List[float]] = {w: [] for w in onset_windows}

    neg_up_peaks: Dict[int, List[float]] = {}
    neg_vid_peaks: List[float] = []
    hn_vid_peaks: Dict[str, List[float]] = {}
    hn_up_peaks: Dict[str, Dict[int, List[float]]] = {}

    for i in range(n):
        sc = scores_list[i]
        val = valid_list[i]
        rec = records[i]
        tier = int(rec.get("sup_tier", TIER0_CLEAN_HN))
        up_mid = int(rec.get("up_mid") or 0)
        lab_str = str(rec.get("label") or "")
        is_pos = 1.0 if tier != TIER0_CLEAN_HN else 0.0

        pk = float(sc[val].max()) if np.any(val) else -20.0
        vid_peaks[i] = pk
        vid_labels[i] = is_pos
        vid_ups[i] = up_mid
        vid_tiers.append(tier)
        vid_labels_str.append(lab_str)

        if tier == TIER0_CLEAN_HN:
            neg_up_peaks.setdefault(up_mid, []).append(pk)
            neg_vid_peaks.append(pk)
            g = _hn_group(lab_str)
            hn_vid_peaks.setdefault(g, []).append(pk)
            hn_up_peaks.setdefault(g, {}).setdefault(up_mid, []).append(pk)
        elif tier == TIER1_BSB_GOLD:
            for w_sec in onset_windows:
                for h_sc, sj in _extract_strict_causal_onset_peaks(
                    sc, val, win_starts[i], seg_starts[i], seg_ends[i], seg_sjits[i], seg_valid[i], window_sec=w_sec
                ):
                    onset_all[w_sec].append(h_sc)
                    if sj <= 2.0:
                        onset_lowjit[w_sec].append(h_sc)

    per_vid_roc, per_vid_pr = _auroc_pr_simple(vid_peaks, vid_labels)
    up_bucket: Dict[Tuple[int, int], List[float]] = {}
    for pk, lb, up in zip(vid_peaks.tolist(), vid_labels.tolist(), vid_ups.tolist()):
        up_bucket.setdefault((int(up), int(lb > 0.5)), []).append(float(pk))
    dedup_sc = np.array([float(np.mean(v)) for v in up_bucket.values()], dtype=np.float64)
    dedup_lb = np.array([float(k[1]) for k in up_bucket.keys()], dtype=np.float64)
    up_roc, up_pr = _auroc_pr_simple(dedup_sc, dedup_lb)
    dedup_neg_peaks = [float(max(v)) for v in neg_up_peaks.values()]

    at_thr: Dict[str, Any] = {}
    for tname, tval in thresholds.items():
        t_f = float(tval)
        entry: Dict[str, Any] = {
            "thr": round(t_f, 4),
            "up_dedup_fpr": round(float(np.mean([p > t_f for p in dedup_neg_peaks])), 6) if dedup_neg_peaks else 0.0,
            "per_vid_fpr": round(float(np.mean([p > t_f for p in neg_vid_peaks])), 6) if neg_vid_peaks else 0.0,
            "onset_2s_all": round(float(np.mean([h > t_f for h in onset_all[2.0]])), 6) if onset_all[2.0] else 0.0,
            "onset_2s_lowjit": round(float(np.mean([h > t_f for h in onset_lowjit[2.0]])), 6) if onset_lowjit[2.0] else 0.0,
            "onset_2p64s_chunk_flush": round(float(np.mean([h > t_f for h in onset_all[2.64]])), 6) if onset_all[2.64] else 0.0,
            "onset_5s_all": round(float(np.mean([h > t_f for h in onset_all[5.0]])), 6) if onset_all[5.0] else 0.0,
            "onset_10s_all": round(float(np.mean([h > t_f for h in onset_all[10.0]])), 6) if onset_all[10.0] else 0.0,
        }
        if tname == "thr_5fpr_ucb":
            entry["event_metrics"] = _compute_event_f1_and_ttd(
                scores_list, valid_list, vid_tiers, win_starts, seg_starts, seg_ends, seg_valid, thr=t_f
            )
        at_thr[tname] = entry

    rep: Dict[str, Any] = {
        "up_dedup_roc": round(up_roc, 6),
        "up_dedup_pr": round(up_pr, 6),
        "per_vid_roc": round(per_vid_roc, 6),
        "per_vid_pr": round(per_vid_pr, 6),
        "n_videos": n,
        "n_unique_up_pairs": len(up_bucket),
        "n_neg_ups": len(dedup_neg_peaks),
        "n_neg_vids": len(neg_vid_peaks),
        "n_onset_segs_all": len(onset_all[2.0]),
        "n_onset_segs_lowjit": len(onset_lowjit[2.0]),
        "at_thresholds": at_thr,
    }

    if include_slices:
        # CLEAN / HN1..HN4 breakdown at all 3 thresholds
        hn_rep: Dict[str, Any] = {}
        for g in sorted(hn_vid_peaks.keys()):
            vp = hn_vid_peaks[g]
            up_p = [float(max(v)) for v in hn_up_peaks[g].values()]
            hn_rep[g] = {
                "n_vids": len(vp),
                "n_ups": len(up_p),
                **{
                    f"vid_fpr_{tn}": round(float(np.mean([p > float(tv) for p in vp])), 6)
                    for tn, tv in thresholds.items()
                },
                **{
                    f"up_fpr_{tn}": round(float(np.mean([p > float(tv) for p in up_p])), 6)
                    for tn, tv in thresholds.items()
                },
            }
        rep["neg_slices"] = hn_rep

        # Unseen brand vs seen brand positives (evaluated against ALL split negatives!)
        if unseen_brand_set is not None:
            neg_idx = [i for i in range(n) if vid_tiers[i] == TIER0_CLEAN_HN]
            unseen_pos_idx = [
                i for i in range(n)
                if vid_tiers[i] != TIER0_CLEAN_HN and bool(set(records[i].get("brand_clusters") or []) & unseen_brand_set)
            ]
            seen_pos_idx = [
                i for i in range(n)
                if vid_tiers[i] != TIER0_CLEAN_HN and not bool(set(records[i].get("brand_clusters") or []) & unseen_brand_set)
            ]
            brand_rep: Dict[str, Any] = {}
            thr_ucb = float(thresholds["thr_5fpr_ucb"])
            for btag, pidx in (("unseen_brand", unseen_pos_idx), ("seen_brand", seen_pos_idx)):
                if not pidx:
                    brand_rep[btag] = {"n_pos_vids": 0}
                    continue
                sub_idx = pidx + neg_idx
                s_sc = vid_peaks[sub_idx]
                s_lb = vid_labels[sub_idx]
                pv_r, pv_p = _auroc_pr_simple(s_sc, s_lb)
                ub: Dict[Tuple[int, int], List[float]] = {}
                for k_i in sub_idx:
                    ub.setdefault((int(vid_ups[k_i]), int(vid_labels[k_i] > 0.5)), []).append(float(vid_peaks[k_i]))
                u_r, u_p = _auroc_pr_simple(
                    np.array([float(np.mean(v)) for v in ub.values()], dtype=np.float64),
                    np.array([float(k[1]) for k in ub.keys()], dtype=np.float64),
                )
                on2 = []
                for k_i in pidx:
                    if vid_tiers[k_i] == TIER1_BSB_GOLD:
                        for h_sc, _ in _extract_strict_causal_onset_peaks(
                            scores_list[k_i], valid_list[k_i], win_starts[k_i],
                            seg_starts[k_i], seg_ends[k_i], seg_sjits[k_i], seg_valid[k_i], window_sec=2.0
                        ):
                            on2.append(h_sc)
                brand_rep[btag] = {
                    "n_pos_vids": len(pidx),
                    "up_dedup_roc": round(u_r, 6),
                    "up_dedup_pr": round(u_p, 6),
                    "per_vid_roc": round(pv_r, 6),
                    "per_vid_pr": round(pv_p, 6),
                    "onset_2s_at_5ucb": round(float(np.mean([h > thr_ucb for h in on2])), 6) if on2 else 0.0,
                    "n_onset_segs": len(on2),
                }
            rep["brand_slices"] = brand_rep

    return rep


@torch.no_grad()
def evaluate_split_single_decode(
    model: MeguvizOmniV400Model,
    mel_ext: GpuLogMelProsodyExtractorV400,
    shards_dir: Path,
    split_records: List[Dict[str, Any]],
    split_name: str,
    device: torch.device,
    thresholds: Dict[str, float],
    start_alpha: float = 0.0,
    res_tier: int = 0,
    run_ablations: bool = True,
    unseen_brand_set: Optional[Set[str]] = None,
    batch_size: int = 32,
    num_workers: int = 8,
    win_sec: int = 60,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tar_idx = TarShardIndexV400.build_or_load(shards_dir)
    avail = set(tar_idx.entries.keys())
    tar_idx.close()
    missing_ids = sorted(str(r["video_id"]) for r in split_records if str(r["video_id"]) not in avail)

    ds = WebDatasetOmniWindowDatasetV400(
        shards_dir, split_records, win_sec=win_sec, training=False, res_tier=res_tier, seed=440 + res_tier
    )
    loader = DataLoader(ds, batch_size=min(batch_size, max(1, len(ds))), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    model.eval()

    modes = ("av", "a_only", "v_only") if run_ablations else ("av",)
    scores_by_mode: Dict[str, List[np.ndarray]] = {m: [] for m in modes}
    valid_all: List[np.ndarray] = []
    win_starts: List[float] = []
    seg_starts: List[np.ndarray] = []
    seg_ends: List[np.ndarray] = []
    seg_sjits: List[np.ndarray] = []
    seg_valid: List[np.ndarray] = []
    diag_acc: Dict[str, Dict[str, List[float]]] = {}

    for b in loader:
        b_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        mel, pros5 = mel_ext(b_dev["wav"])
        aud_out = model.forward_audio(mel, b_dev["mel_mask"], b_dev["aud_pos_ids"], return_aux=False)
        pros8 = merge_prosody5_with_vad3(pros5, aud_out["vad_probs"])

        B, Nf, C, H, W = b_dev["vis_images"].shape
        q4, _ = model.vision(
            b_dev["vis_images"].reshape(B * Nf, C, H, W),
            b_dev["vis_coords_2d"].reshape(B * Nf, -1, 2),
            b_dev["vis_res_tier_id"].reshape(B * Nf),
            b_dev["vis_frame_mask"].reshape(B * Nf),
            return_dense=False,
        )
        n_q = q4.shape[1]
        vis_tok = q4.reshape(B, Nf * n_q, model.cfg["dim"])
        vis_tok_mask = b_dev["vis_frame_mask"].unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)
        vis_tok_pos = b_dev["vis_frame_pos"].unsqueeze(-1).expand(-1, -1, n_q).reshape(B, Nf * n_q)

        q_aud = aud_out["q_aud"]
        q_mask = aud_out["q_mask"]
        q_pos = b_dev["q_aud_pos"]
        p_mask = b_dev["pros_mask"]
        p_pos = b_dev["pros_pos"]

        # 1. Full A+V (with cross-attn telemetry!)
        model.set_cross_diag_enabled(True)
        ft_av = model.forward_fusion_temporal(q_aud, q_mask, q_pos, vis_tok, vis_tok_mask, vis_tok_pos, pros8, p_mask, p_pos)
        for lname, dvals in model.get_cross_diag().items():
            slot = diag_acc.setdefault(lname, {k: [] for k in dvals})
            for dk, dv in dvals.items():
                slot[dk].append(float(dv))
        model.set_cross_diag_enabled(False)

        mode_outs: Dict[str, Dict[str, torch.Tensor]] = {"av": ft_av}
        if run_ablations:
            mode_outs["a_only"] = model.forward_fusion_temporal(
                q_aud, q_mask, q_pos,
                torch.zeros_like(vis_tok), torch.zeros_like(vis_tok_mask), vis_tok_pos,
                pros8, p_mask, p_pos,
            )
            mode_outs["v_only"] = model.forward_fusion_temporal(
                torch.zeros_like(q_aud), q_mask, q_pos,
                vis_tok, vis_tok_mask, vis_tok_pos,
                torch.zeros_like(pros8), torch.zeros_like(p_mask), p_pos,
            )

        m1_np = ft_av["mask_1hz"].float().cpu().numpy() > 0.5
        for m in modes:
            lp = mode_outs[m]["logit_promo_t"].float().cpu().numpy()
            if float(start_alpha) != 0.0:
                ls = mode_outs[m]["logit_start_t"].float().cpu().numpy()
                sc_mat = lp + float(start_alpha) * (1.0 / (1.0 + np.exp(-np.clip(ls, -30.0, 30.0))))
            else:
                sc_mat = lp
            for i in range(B):
                scores_by_mode[m].append(sc_mat[i])

        ws_np = b["win_start"].numpy()
        sst_np = b["seg_starts_s"].numpy()
        sed_np = b["seg_ends_s"].numpy()
        ssj_np = b["seg_sjits_s"].numpy()
        sva_np = b["seg_valid"].numpy()
        for i in range(B):
            valid_all.append(m1_np[i])
            win_starts.append(float(ws_np[i]))
            seg_starts.append(sst_np[i])
            seg_ends.append(sed_np[i])
            seg_sjits.append(ssj_np[i])
            seg_valid.append(sva_np[i])

    del loader
    gc.collect()

    out: Dict[str, Any] = {
        "split": split_name,
        "res_tier": int(res_tier),
        "n_split_total": len(split_records),
        "n_evaluated": len(ds.records),
        "n_missing_in_shards": len(missing_ids),
        "missing_video_ids": missing_ids,
        "cross_diag": {
            lname: {dk: round(float(np.mean(dv)), 5) for dk, dv in dslot.items()}
            for lname, dslot in diag_acc.items()
        },
        "sec": round(time.perf_counter() - t0, 2),
    }
    for m in modes:
        out[m] = _summarize_mode(
            scores_by_mode[m], valid_all, ds.records, win_starts,
            seg_starts, seg_ends, seg_sjits, seg_valid,
            thresholds=thresholds,
            unseen_brand_set=unseen_brand_set,
            include_slices=(m == "av"),
        )
    if run_ablations:
        av_m = out["av"]
        ao_m = out["a_only"]
        out["delta_av_minus_aonly"] = {
            "up_dedup_roc": round(av_m["up_dedup_roc"] - ao_m["up_dedup_roc"], 6),
            "up_dedup_pr": round(av_m["up_dedup_pr"] - ao_m["up_dedup_pr"], 6),
            "onset_2s_all_5ucb": round(
                av_m["at_thresholds"]["thr_5fpr_ucb"]["onset_2s_all"]
                - ao_m["at_thresholds"]["thr_5fpr_ucb"]["onset_2s_all"], 6
            ),
            "onset_5s_all_5ucb": round(
                av_m["at_thresholds"]["thr_5fpr_ucb"]["onset_5s_all"]
                - ao_m["at_thresholds"]["thr_5fpr_ucb"]["onset_5s_all"], 6
            ),
        }
    return out


@torch.no_grad()
def verify_real_32vid_ort_parity_and_1t_latency(
    model_fp32_cpu: MeguvizOmniV400Model,
    unpack_dir: Path,
    shards_dir: Path,
    bench_records: List[Dict[str, Any]],
    n_videos: int = 32,
    win_sec: int = 60,
) -> Dict[str, Any]:
    """Verify real-video PyTorch FP32 vs Rehydrated ORT CPU (`max_diff < 1e-4`, `u32_xor === 0`) + 1T 15s/60s latency."""
    t0 = time.perf_counter()
    bmaps = json.loads((unpack_dir / "av_skel_bind_map.json").read_text(encoding="utf-8"))
    mgvz_path = unpack_dir / "bundle_v12_omni_av.mgvz"

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    s_vis = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_vision_fp32.skel.onnx", mgvz_path, bmaps["v400_vision_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )
    s_aud = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_audio_fp32.skel.onnx", mgvz_path, bmaps["v400_audio_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )
    s_ft = ort.InferenceSession(
        rehydrate_onnx_from_mgvz12(unpack_dir / "v400_fusion_temporal_fp32.skel.onnx", mgvz_path, bmaps["v400_fusion_temporal_fp32.skel.onnx"]),
        sess_options=so, providers=["CPUExecutionProvider"],
    )

    ds = WebDatasetOmniWindowDatasetV400(shards_dir, bench_records, win_sec=win_sec, training=False, res_tier=0, seed=440)
    pos_idx = [i for i, r in enumerate(ds.records) if int(r.get("sup_tier", 0)) == TIER1_BSB_GOLD][: max(1, n_videos // 2)]
    neg_idx = [i for i, r in enumerate(ds.records) if int(r.get("sup_tier", 0)) == TIER0_CLEAN_HN][: max(1, n_videos - len(pos_idx))]
    pick_idx = pos_idx + neg_idx

    mel_ext_cpu = GpuLogMelProsodyExtractorV400().eval()
    model_fp32_cpu = model_fp32_cpu.to("cpu").eval()

    max_diff_promo = 0.0
    max_diff_start = 0.0
    max_diff_end = 0.0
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

        # PyTorch FP32 CPU reference
        ao_pt = model_fp32_cpu.forward_audio(mel, mel_m, aud_p, return_aux=False)
        p8_pt = merge_prosody5_with_vad3(pros5, ao_pt["vad_probs"])
        q4_pt, _ = model_fp32_cpu.vision(v_img, v_crd, v_tier, v_msk, return_dense=False)
        nq = int(q4_pt.shape[1])
        vt_pt = q4_pt.reshape(1, -1, int(model_fp32_cpu.cfg["dim"]))
        vm_pt = v_msk.unsqueeze(-1).expand(-1, nq).reshape(1, -1)
        vp_pt = v_pos.unsqueeze(-1).expand(-1, nq).reshape(1, -1)
        ft_pt = model_fp32_cpu.forward_fusion_temporal(
            ao_pt["q_aud"], ao_pt["q_mask"], q_p, vt_pt, vm_pt, vp_pt, p8_pt, p_msk, p_pos
        )

        # Rehydrated ORT CPU
        qa_ort, qm_ort, vp_ort = s_aud.run(None, {
            "mel": mel.numpy(), "mel_mask": mel_m.numpy(), "aud_pos_ids": aud_p.numpy(),
        })
        q4_ort = s_vis.run(None, {
            "images": v_img.numpy(), "coords_2d": v_crd.numpy(),
            "res_tier_id": v_tier.numpy(), "vis_mask": v_msk.numpy(),
        })[0]
        p8_ort = merge_prosody5_with_vad3(pros5, torch.from_numpy(vp_ort)).numpy()
        vt_ort = q4_ort.reshape(1, -1, int(model_fp32_cpu.cfg["dim"]))
        ft_feed = {
            "q_aud": qa_ort, "q_aud_mask": qm_ort, "q_aud_pos": q_p.numpy(),
            "vis_tok": vt_ort, "vis_mask": vm_pt.numpy(), "vis_pos": vp_pt.numpy(),
            "pros_feat": p8_ort, "pros_mask": p_msk.numpy(), "pros_pos": p_pos.numpy(),
        }
        lp_o, ls_o, le_o, m1_o = s_ft.run(None, ft_feed)

        max_diff_promo = max(max_diff_promo, float(np.abs(ft_pt["logit_promo_t"].numpy() - lp_o).max()))
        max_diff_start = max(max_diff_start, float(np.abs(ft_pt["logit_start_t"].numpy() - ls_o).max()))
        max_diff_end = max(max_diff_end, float(np.abs(ft_pt["logit_end_t"].numpy() - le_o).max()))
        assert np.all(np.isfinite(lp_o)) and np.all(np.isfinite(ls_o)) and np.all(np.isfinite(le_o))

        if k_i == 0:
            # Deterministic repeat ORT bit-identity check (`u32_xor === 0`)
            lp_o2, ls_o2, le_o2, _ = s_ft.run(None, ft_feed)
            for a, b in ((lp_o, lp_o2), (ls_o, ls_o2), (le_o, le_o2)):
                det_u32_xor |= int(np.bitwise_xor(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32)).max())

    # 1-Thread CPU Latency Benchmark for 15s & 60s windows
    rng = np.random.default_rng(7)
    lat_report: Dict[str, Any] = {}
    for w_s, n_vf in ((15, 4), (60, 16)):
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
        lat_report[f"win_{w_s}s_1t_ms"] = {
            "vision_med_ms": round(float(np.median(tv)), 2),
            "audio_med_ms": round(float(np.median(ta)), 2),
            "fusion_temporal_med_ms": round(float(np.median(tf)), 2),
            "total_med_ms": round(float(np.median(tt)), 2),
            "total_p95_ms": round(float(np.percentile(tt, 95)), 2),
            "n_vis_frames": n_vf,
        }

    overall_max_diff = max(max_diff_promo, max_diff_start, max_diff_end)
    return {
        "n_real_videos": len(pick_idx),
        "max_diff_promo": round(max_diff_promo, 7),
        "max_diff_start": round(max_diff_start, 7),
        "max_diff_end": round(max_diff_end, 7),
        "overall_max_diff": round(overall_max_diff, 7),
        "parity_lt_1e4_pass": bool(overall_max_diff < 1e-4),
        "ort_det_u32_xor": int(det_u32_xor),
        "latency_1t_cpu": lat_report,
        "sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    import os
    if os.name != "nt":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="MeguvizCAC-Omni v4.0.1 Comprehensive Single-Decode & ORT Parity Evaluator")
    ap.add_argument("--zip-path", type=Path, required=True, help="Shipped Pack-1 DEFLATE-9 ZIP path")
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--win-sec", type=int, default=60)
    ap.add_argument("--n-ort-videos", type=int, default=32)
    ap.add_argument("--skip-v1", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Pure FP32 eval matching ORT CPU!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    sp_data = json.loads(args.splits_json.read_text(encoding="utf-8"))
    summary_p = args.splits_json.with_name("curated_splits_summary.json")
    bench_unseen_brands: Set[str]
    cert_unseen_brands: Set[str]
    if summary_p.is_file():
        sm = json.loads(summary_p.read_text(encoding="utf-8"))
        bench_unseen_brands = set(sm.get("bench_brands_held_out") or [])
        cert_unseen_brands = set(sm.get("cert_brands_held_out") or [])
    else:
        tr_brands = {b for r in sp_data["train_vid"] for b in (r.get("brand_clusters") or [])}
        bench_unseen_brands = {
            b for r in sp_data["cac_video_bench"] for b in (r.get("brand_clusters") or [])
            if b not in tr_brands and b not in PLATFORM_BRANDS
        }
        cert_unseen_brands = {
            b for r in sp_data["cal_cert"] for b in (r.get("brand_clusters") or [])
            if b not in tr_brands and b not in PLATFORM_BRANDS
        }

    with tempfile.TemporaryDirectory() as td:
        unpack_dir = Path(td)
        with zipfile.ZipFile(args.zip_path, "r") as zf:
            names = sorted(zf.namelist())
            assert names == sorted(PACK1_BOOTABLE_FILE_ALLOWLIST_V400), f"ZIP allowlist mismatch: {names}"
            zf.extractall(unpack_dir)

        manifest = json.loads((unpack_dir / "manifest_av.json").read_text(encoding="utf-8"))
        cal = manifest.get("calibration") or {}
        thr_ucb = float(cal.get("thr_5fpr_ucb", cal.get("thr_5fpr_logit", 0.0)))
        thr_nom = float(cal.get("thr_5fpr_nominal", thr_ucb))
        thr_2p5 = float(cal.get("thr_2p5fpr_ucb", thr_ucb))
        start_alpha = float(cal.get("start_alpha", 0.0))
        thresholds = {
            "thr_5fpr_ucb": thr_ucb,
            "thr_5fpr_nominal": thr_nom,
            "thr_2p5fpr_ucb": thr_2p5,
        }

        _, mgvz_sd = unpack_mgvz12_state_dict(unpack_dir / "bundle_v12_omni_av.mgvz")
        assert all(torch.isfinite(v).all() for v in mgvz_sd.values()), "Non-finite tensor inside shipped MGVZ12!"

        model = MeguvizOmniV400Model(use_bn=False).eval()
        cur_sd = model.state_dict()
        loaded_keys = 0
        for k, v in mgvz_sd.items():
            assert k in cur_sd, f"MGVZ12 key missing from model: {k}"
            cur_sd[k].copy_(v)
            loaded_keys += 1
        deploy_keys = [k for k in cur_sd.keys() if _is_deploy_tensor(k)]
        assert loaded_keys == len(deploy_keys), f"MGVZ12 loaded {loaded_keys} vs expected {len(deploy_keys)} deploy keys!"

        model_gpu = model.to(device).eval()
        mel_ext = GpuLogMelProsodyExtractorV400().to(device).eval()

        print(f"[eval-v401] Unpacked {args.zip_path.name} ({args.zip_path.stat().st_size / (1024*1024):.4f} MiB, {loaded_keys} tensors); thresholds={thresholds}, alpha={start_alpha}", flush=True)

        cal_cert_rep = evaluate_split_single_decode(
            model_gpu, mel_ext, args.shards_dir, sp_data["cal_cert"], "cal_cert",
            device=device, thresholds=thresholds, start_alpha=start_alpha, res_tier=0,
            run_ablations=True, unseen_brand_set=cert_unseen_brands,
            batch_size=args.batch_size, num_workers=args.num_workers, win_sec=args.win_sec,
        )
        print(f"[eval-v401] cal_cert DONE in {cal_cert_rep['sec']}s: AV roc={cal_cert_rep['av']['up_dedup_roc']} pr={cal_cert_rep['av']['up_dedup_pr']} on2s_ucb={cal_cert_rep['av']['at_thresholds']['thr_5fpr_ucb']['onset_2s_all']} fpr_ucb={cal_cert_rep['av']['at_thresholds']['thr_5fpr_ucb']['up_dedup_fpr']} V-only roc={cal_cert_rep['v_only']['up_dedup_roc']} cross={cal_cert_rep['cross_diag']}", flush=True)

        bench_v0_rep = evaluate_split_single_decode(
            model_gpu, mel_ext, args.shards_dir, sp_data["cac_video_bench"], "cac_video_bench",
            device=device, thresholds=thresholds, start_alpha=start_alpha, res_tier=0,
            run_ablations=True, unseen_brand_set=bench_unseen_brands,
            batch_size=args.batch_size, num_workers=args.num_workers, win_sec=args.win_sec,
        )
        print(f"[eval-v401] cac_video_bench V0 DONE in {bench_v0_rep['sec']}s: AV roc={bench_v0_rep['av']['up_dedup_roc']} pr={bench_v0_rep['av']['up_dedup_pr']} on2s_ucb={bench_v0_rep['av']['at_thresholds']['thr_5fpr_ucb']['onset_2s_all']} lowj={bench_v0_rep['av']['at_thresholds']['thr_5fpr_ucb']['onset_2s_lowjit']} fpr_ucb={bench_v0_rep['av']['at_thresholds']['thr_5fpr_ucb']['up_dedup_fpr']} V-only roc={bench_v0_rep['v_only']['up_dedup_roc']} delta={bench_v0_rep['delta_av_minus_aonly']}", flush=True)

        bench_v1_rep = None
        if not args.skip_v1:
            bench_v1_rep = evaluate_split_single_decode(
                model_gpu, mel_ext, args.shards_dir, sp_data["cac_video_bench"], "cac_video_bench",
                device=device, thresholds=thresholds, start_alpha=start_alpha, res_tier=1,
                run_ablations=False, unseen_brand_set=bench_unseen_brands,
                batch_size=args.batch_size, num_workers=args.num_workers, win_sec=args.win_sec,
            )
            print(f"[eval-v401] cac_video_bench V1 DONE in {bench_v1_rep['sec']}s: AV roc={bench_v1_rep['av']['up_dedup_roc']} pr={bench_v1_rep['av']['up_dedup_pr']} on2s_ucb={bench_v1_rep['av']['at_thresholds']['thr_5fpr_ucb']['onset_2s_all']}", flush=True)

        ort_rep = verify_real_32vid_ort_parity_and_1t_latency(
            model_gpu.to("cpu"), unpack_dir, args.shards_dir, sp_data["cac_video_bench"],
            n_videos=args.n_ort_videos, win_sec=args.win_sec,
        )
        print(f"[eval-v401] 32-vid Real ORT Parity DONE in {ort_rep['sec']}s: max_diff={ort_rep['overall_max_diff']} xor={ort_rep['ort_det_u32_xor']} lat={ort_rep['latency_1t_cpu']}", flush=True)
        assert ort_rep["parity_lt_1e4_pass"] and ort_rep["ort_det_u32_xor"] == 0, f"ORT parity FAILED: {ort_rep}"

        full_report = {
            "version": manifest.get("version"),
            "plan_name": manifest.get("plan_name"),
            "zip_path": str(args.zip_path),
            "zip_mib": round(args.zip_path.stat().st_size / (1024.0 * 1024.0), 4),
            "binding_verify": manifest.get("binding_verify"),
            "calibration_fixed": {
                **thresholds,
                "start_alpha": start_alpha,
                "temperature_promo": cal.get("temperature_promo"),
            },
            "cal_cert_v0": cal_cert_rep,
            "cac_video_bench_v0": bench_v0_rep,
            "cac_video_bench_v1": bench_v1_rep,
            "real_32vid_ort_parity_and_latency": ort_rep,
            "total_sec": round(time.perf_counter() - t_all, 2),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[eval-v401] ALL DONE in {full_report['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
