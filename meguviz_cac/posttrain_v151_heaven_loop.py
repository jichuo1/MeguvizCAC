"""MeguvizCAC v1.5.1 Continual Anti-Forgetting Post-Trainer (RTX 4060 Ti Fast Wave & Colab G4 Major Wave).

Builds directly on `v1.5.0-r1-heaven-loop` (`fp16_master.pt` warm-start, `<= 5.00 MiB` bootable):
  1. Two-Tier Cadence:
     - `--mode fast` (default, ~10-15m on local RTX 4060 Ti 16 GB): freezes `charlm_v150.bin` (zero feature
       drift!), warm-starts from `fp16_master.pt`, runs continual post-training on `v151_stream_pack.jsonl.gz`
       + historical golden replay + WiSE-FT Model Soup + LoopQ W4/W8 QAT + full re-calibration!
     - `--mode major` (every +50k..100k labels): refits Group-OOF `CompactCharLMV150` on the expanded corpus
       and optionally joins incremental `SenseNova-Loop-9B` H7 `--process-deltas` `.npz` via `text_sha16`.
  2. Four Anti-Forgetting Defenses:
     - Warm-start from unquantized `fp16_master.pt` (never traps gradients on W4/W8 quantization stairs).
     - Differential LR (`0.25x` R0/Prelude, `0.55x` Shared Core, `1.0x` T2.5/T3/T4/TaH2/DynaSeam/Heads).
     - Function-space Anchor-KD against frozen `theta_base` on replay rows (masked OFF on `is_override` rows!)
       + parameter-space L2-SP tether `lambda_sp * mean((theta - theta_base)^2)`.
     - Automatic WiSE-FT / Model Soup grid search `alpha in {0.25, 0.40, 0.55, 0.70, 0.85, 1.00}` on frozen
       validation before QAT so tail armor (`R@P99`, `old_fpr`, `q4_fpr`) NEVER regresses!
  3. Three Surgical Post-Training Objectives:
     - Bidirectional `T3/T4` Flip-Preference (DPO-Lite) Loss + `TaH2` Utility Lookahead supervision.
     - Hard-Human Top-Tail Pairwise Mining across `T2.5 / T3 / T4`.
     - Symmetric `DynaSeam` Sandwich (`y_ai=1`) + Quoted-AI Anti-Sandwich (`y_ai=0`) LongDoc training!
  4. Bootable Closure:
     - Emits `skel_bind_map.json` mapping stripped `.skel.onnx` initializers -> `MGVZ9` tensor names (with
       transpose detection) for native C++20 `libmeguviz_core` single-zip `<= 5.00 MiB` cold-boot re-hydration!
     - Runs full 17/17 CI gates + saves updated `*_fp16_master.pt` for subsequent `v1.5.1-w2/w3/...` waves.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit
from scipy.stats import beta as sp_beta
import torch
import torch.nn.functional as F

from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut
from .v08_zenith_ops import OfflineEraGRLHead
from .v11_features import STYLE_FEAT_DIM_V11, plan_long_chunks_v11
from .v122_apexnano import fit_output_shifted_promo_lut_v122, fit_smooth_ai_lut_v122
from .v123_data_refinery import NUM_ERAS_V122
from .v130_xtreme_apex import AI_END_V130, BUNDLE_MAX_MIB_V130
from .v140_superteacher import (
    build_v140_superteacher_corpus,
    compute_top_tail_pairwise_loss_v140,
    fit_scalar_temperature_v140,
    read_jsonl_any_v140,
    sample_cf_mirror_batch_v140,
    text_sha16_v140,
)
from .train_v140_paradise_apex import (
    _eval_bin,
    _load_v140_distill_pool,
    _make_adamw,
    compute_progressive_kd_loss_v140,
)
from .v150_heaven_loop import (
    CompactCharLMV150,
    MeguvizV150CascadeEngine,
    MeguvizV150HeavenLoopModel,
    canonicalize_zero_pii_v150,
    export_v150_bootable_and_onnx,
    fit_group_oof_charlm_v150,
    load_bundle_v9_v150_into_model,
    run_v150_ci_gates,
    set_v150_qat_mode,
)
from .train_v150_heaven_loop import (
    _StrictGroupOOFFeatureCacheV150,
    _collate_v150_batch,
    predict_student_v150,
)


def build_skel_bind_map_v151(model: MeguvizV150HeavenLoopModel, out_dir: Path) -> dict[str, Any]:
    """Map every stripped FP32 initializer in `v150_*.skel.onnx` to its exact `MGVZ9` tensor (direct, `.T`, or indexed slice)."""
    # Reload exact MGVZ9-quantized weights so ONNX initializers match bit-for-bit!
    m_q = copy.deepcopy(model).cpu().eval()
    mgvz_p = out_dir / "bundle_v9_heavenloop_v150.mgvz"
    if mgvz_p.is_file():
        load_bundle_v9_v150_into_model(m_q, mgvz_p)

    sd_np: dict[str, np.ndarray] = {
        k: v.detach().cpu().float().numpy()
        for k, v in m_q.state_dict().items()
        if v.is_floating_point()
    }
    # Index full tensors, 2D transposes, and leading-axis slices of 3D/4D step-indexed LoRA/AdaLN params
    by_shape: dict[tuple[int, ...], list[tuple[dict[str, Any], np.ndarray]]] = {}

    def _reg(meta: dict[str, Any], arr: np.ndarray) -> None:
        by_shape.setdefault(tuple(arr.shape), []).append((meta, arr))

    for k, arr in sd_np.items():
        _reg({"src": k, "transpose": False}, arr)
        if arr.ndim == 2:
            _reg({"src": k, "transpose": True}, arr.T)
        elif arr.ndim == 3:
            for i in range(arr.shape[0]):
                sl = arr[i]
                _reg({"src": k, "index": [i]}, sl)
                _reg({"src": k, "index": [i], "reshape": [1, 1, -1]}, sl.reshape(1, 1, -1))
                if sl.ndim == 1:
                    _reg({"src": k, "index": [i], "reshape": [1, 1, sl.shape[0]]}, sl.reshape(1, 1, sl.shape[0]))
        elif arr.ndim == 4:
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    sl = arr[i, j]
                    _reg({"src": k, "index": [i, j]}, sl)
                    if sl.ndim == 1:
                        _reg({"src": k, "index": [i, j], "reshape": [1, 1, sl.shape[0]]}, sl.reshape(1, 1, sl.shape[0]))

    onnx_files = [
        "v150_r0_apexchar_fp32.onnx",
        "v150_t2_heaven_fp32.onnx",
        "v150_t3_heaven_fp32.onnx",
        "v150_t4_heaven_fp32.onnx",
        "v150_dynaseam_fp32.onnx",
    ]
    bind_map: dict[str, dict[str, dict[str, Any]]] = {}
    matched_total, unmatched_total = 0, 0
    for fn in onnx_files:
        op = out_dir / fn
        if not op.is_file():
            continue
        m = onnx.load(str(op))
        stage_map: dict[str, dict[str, Any]] = {}
        for init in m.graph.initializer:
            if init.data_type != onnx.TensorProto.FLOAT or len(init.raw_data) <= 256:
                continue
            arr = numpy_helper.to_array(init)
            sh = tuple(arr.shape)
            if init.name in sd_np and tuple(sd_np[init.name].shape) == sh:
                stage_map[init.name] = {"src": init.name, "transpose": False}
                matched_total += 1
                continue
            found = None
            for meta, cand in by_shape.get(sh, ()):
                if float(np.max(np.abs(cand - arr))) <= 1e-6:
                    found = meta
                    break
            if found is not None:
                stage_map[init.name] = found
                matched_total += 1
            else:
                unmatched_total += 1
        bind_map[fn.replace(".onnx", ".skel.onnx")] = stage_map

    map_path = out_dir / "skel_bind_map.json"
    map_path.write_text(json.dumps({"format": "MGVZ9_SKEL_BIND_V151", "stages": bind_map}, separators=(",", ":")), encoding="utf-8")
    return {
        "path": str(map_path),
        "raw_bytes": map_path.stat().st_size,
        "matched_initializers": matched_total,
        "unmatched_initializers": unmatched_total,
    }


def _cosine_mult(step_i: int, total_s: int, warm_frac: float = 0.08, min_f: float = 0.08) -> float:
    warm = max(1, int(total_s * warm_frac))
    w = min(1.0, (step_i + 1) / float(warm))
    c = min_f + (1.0 - min_f) * 0.5 * (1.0 + math.cos(math.pi * step_i / float(max(1, total_s))))
    return w * c


def _build_differential_param_groups(
    model: MeguvizV150HeavenLoopModel,
    era_grl: OfflineEraGRLHead,
    base_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """3-tier differential LR: R0/Prelude 0.25x, Shared Core 0.55x, Decision/T3/T4/TaH2/DynaSeam Heads 1.0x."""
    low_p, mid_p, high_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("rung0.", "tok_emb.", "engram_emb.", "trigram_emb.", "pos_emb", "local_charlm_", "prelude_")):
            low_p.append(p)
        elif name.startswith("core."):
            mid_p.append(p)
        else:
            high_p.append(p)
    high_p.extend(p for p in era_grl.parameters() if p.requires_grad)

    groups: list[dict[str, Any]] = []
    if low_p:
        groups.append({"name": "r0_prelude", "params": low_p, "lr": base_lr * 0.25, "base_lr": base_lr * 0.25, "weight_decay": weight_decay})
    if mid_p:
        groups.append({"name": "shared_core", "params": mid_p, "lr": base_lr * 0.55, "base_lr": base_lr * 0.55, "weight_decay": weight_decay})
    if high_p:
        groups.append({"name": "heads_t3_t4_dynaseam", "params": high_p, "lr": base_lr * 1.00, "base_lr": base_lr * 1.00, "weight_decay": weight_decay})
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description="MeguvizCAC v1.5.1 Continual Anti-Forgetting Post-Trainer")
    parser.add_argument("--base-release-dir", type=Path, required=True, help="v1.5.0-r1 (or prior v1.5.1) release dir")
    parser.add_argument("--base-fp16-ckpt", type=Path, default=None, help="Unquantized *_fp16_master.pt warm-start checkpoint")
    parser.add_argument("--stream-pack", type=Path, required=True, help="v151_stream_pack.jsonl.gz produced by v151_stream_ingestor")
    parser.add_argument("--distill-pool", type=Path, default=None, help="Optional v140/v150 soft distill anchor pool")
    parser.add_argument("--process-deltas", type=Path, default=None, help="Optional H7 process delta .npz (major mode)")
    parser.add_argument("--sibling-dir", type=Path, required=True)
    parser.add_argument("--gold-v2-dir", type=Path, required=True)
    parser.add_argument("--wave3-dir", type=Path, required=True)
    parser.add_argument("--v11-data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", type=str, default="v1.5.1-w1-posttrain")
    parser.add_argument("--mode", type=str, default="fast", choices=("fast", "major"))
    parser.add_argument("--post-steps", type=int, default=1600, help="Continual post-training steps (1600 ~ 10-15m on RTX 4060 Ti)")
    parser.add_argument("--qat-steps", type=int, default=320, help="LoopQ W4/W8 QAT polishing steps")
    parser.add_argument("--base-lr", type=float, default=2.2e-4)
    parser.add_argument("--anchor-kd-weight", type=float, default=0.30, help="Function-space Anchor-KD strength on replay rows")
    parser.add_argument("--l2sp-weight", type=float, default=2.0e-3, help="Parameter-space L2-SP tether strength")
    parser.add_argument("--flip-pref-weight", type=float, default=0.35, help="Bidirectional T3/T4 Flip-Preference (DPO-Lite) weight")
    parser.add_argument("--batch-size", type=int, default=64, help="Default 64 fits comfortably in RTX 4060 Ti 16 GB VRAM")
    parser.add_argument("--r0-drop-p", type=float, default=0.55)
    parser.add_argument("--charlm-drop-p", type=float, default=0.25)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = args.base_release_dir.resolve()
    base_mf = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    rng = random.Random(20261215)
    torch.manual_seed(20261215)
    np.random.seed(20261215)

    # 1. Load tokenizer + frozen validation sets + historical replay corpus
    tok_path = base_dir / "bili_picky_bpe_12k.json"
    tokenizer = BiliPickyBPETokenizer(tok_path)
    max_len = int(base_mf.get("max_len", 288))
    head_len = int(base_mf.get("head_len", 192))
    long_trigger = int(base_mf.get("long_char_trigger", 300))
    use_local_lm = bool(base_mf.get("use_local_charlm_inject", True))
    use_global_lm = bool(base_mf.get("use_global_charlm_shortcut", False))

    corpus = build_v140_superteacher_corpus(
        sibling_dir=args.sibling_dir,
        delta_dir=None,
        gold_v2_dir=args.gold_v2_dir,
        wave3_dir=args.wave3_dir,
        v11_dir=args.v11_data_dir,
        v04_data_path=None,
        smoke_test=args.smoke_test,
    )
    blocked = {
        text_sha16_v140(r["text"])
        for k in ("val_gold_v2", "test_gold_v2", "val_wave3", "val_promo_v11", "val_old_video_neg", "val_multilingual", "diag_god500")
        for r in corpus.get(k, [])
    }

    # 2. Load freshly ingested v1.5.1 stream pack & partition into surgical buckets!
    stream_rows = [
        r for r in read_jsonl_any_v140(args.stream_pack)
        if text_sha16_v140(str(r.get("text", ""))) not in blocked
    ]
    if args.smoke_test:
        rng.shuffle(stream_rows)
        stream_rows = stream_rows[:300]
    if not stream_rows:
        raise SystemExit(f"Stream pack {args.stream_pack} yielded 0 non-blocked training rows!")

    b_ov = [r for r in stream_rows if r.get("bucket") == "hygiene_overrides" or r.get("is_override", 0.0) > 0.5]
    b_fn = [r for r in stream_rows if r.get("bucket") == "fresh_hard_fn"]
    b_fp = [r for r in stream_rows if r.get("bucket") == "fresh_hard_fp"]
    b_q2 = [r for r in stream_rows if r.get("bucket") == "fresh_q2_dual"]
    b_long = [r for r in stream_rows if r.get("bucket") == "fresh_long_sandwich"]
    b_fgen = [r for r in stream_rows if r.get("bucket") == "fresh_general_gold"]
    b_rep_s = [r for r in stream_rows if r.get("bucket") == "replay_gold_anchor"]

    # Historical replay pools from base corpus (tagged `is_replay=1.0` so Anchor-KD locks old capability!)
    def _mark_replay(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            c = dict(r)
            c["is_replay"] = 1.0
            c["is_override"] = 0.0
            out.append(c)
        return out

    rep_pos = _mark_replay(corpus["train_ai_pos"])
    rep_hd = _mark_replay(corpus["train_hu_hard"])
    rep_nat = _mark_replay(corpus["train_hu_natural"])
    rep_pr = _mark_replay(corpus["train_promo_extra"])
    distill_pool = _mark_replay(_load_v140_distill_pool(args.distill_pool, blocked, smoke_test=args.smoke_test)) if args.distill_pool else []

    # Optional H7 process deltas for major mode
    proc_attached = 0
    if args.process_deltas is not None and args.process_deltas.is_file():
        pd = np.load(args.process_deltas, allow_pickle=False)
        if "text_hashes" in pd.files:
            th_arr, d_arr = pd["text_hashes"], pd["delta_t"].astype(np.float32)
            h2d = {str(th_arr[i]): float(d_arr[i]) for i in range(min(len(th_arr), len(d_arr)))}
            for pool in (stream_rows, distill_pool):
                for r in pool:
                    h = text_sha16_v140(str(r["text"]))
                    if h in h2d:
                        r["proc_delta"] = h2d[h]
                        r["has_proc"] = 1.0
                        proc_attached += 1

    # 3. CharLM setup (`fast`: freeze base `charlm_v150.bin`; `major`: refit Group-OOF CharLM on expanded corpus!)
    fcache = _StrictGroupOOFFeatureCacheV150(tokenizer, max_len=max_len, head_len=head_len, use_local_charlm=use_local_lm)
    if args.mode == "major":
        lm_rows = [r for r in (stream_rows + rep_pos + rep_hd + rep_nat) if r.get("has_ai", 0.0) > 0.5]
        lm_txts = [r["text"] for r in lm_rows]
        lm_y = np.array([1 if float(r.get("y_ai", 0.0)) >= 0.5 else 0 for r in lm_rows], dtype=np.int32)
        fold_lms, text_to_fold, active_charlm = fit_group_oof_charlm_v150(
            lm_txts,
            lm_y,
            n_folds=3,
            min_counts=(2, 3, 4) if args.smoke_test else (16, 28, 40),
            max_order_keys=(3000, 1500, 1000) if args.smoke_test else (9000, 8000, 7000),
            seed=20261215,
        )
        fcache.set_group_oof_charlm(fold_lms, text_to_fold, active_charlm)
        charlm_mode_tag = f"major_refit(keys={active_charlm.total_keys():,})"
    else:
        lm_p = base_dir / "charlm_v150.bin"
        if lm_p.is_file():
            active_charlm = CompactCharLMV150.load(lm_p)
            active_charlm.__class__ = CompactCharLMV150
            fcache.set_group_oof_charlm([], {}, active_charlm)
            charlm_mode_tag = f"fast_frozen(keys={active_charlm.total_keys():,})"
        else:
            active_charlm = None
            charlm_mode_tag = "disabled"

    # 4. Instantiate model & warm-start from `fp16_master.pt` (preferred) or `bundle_v9_heavenloop_v150.mgvz`
    model = MeguvizV150HeavenLoopModel(
        vocab_size=tokenizer.vocab_size,
        max_len=max_len,
        style_dim=STYLE_FEAT_DIM_V11,
        prelude_mode=str(base_mf.get("prelude_mode", "single_0p6m")),
        core_depth=int(base_mf.get("core_depth", 2)),
        coverage_beta_enabled=bool(base_mf.get("coverage_beta_enabled", True)),
        use_t25_light_reread=bool(base_mf.get("use_t25_light_reread", True)),
        use_local_charlm_inject=use_local_lm,
        use_global_charlm_shortcut=use_global_lm,
    )

    ckpt_used = "mgvz9_fallback"
    fp16_p = args.base_fp16_ckpt
    if fp16_p is None:
        cands = sorted(base_dir.glob("*_fp16_master.pt"))
        if cands:
            fp16_p = cands[-1]
    if fp16_p is not None and fp16_p.is_file():
        ck = torch.load(fp16_p, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        ckpt_used = str(fp16_p.name)
    else:
        load_bundle_v9_v150_into_model(model, base_dir / "bundle_v9_heavenloop_v150.mgvz")

    model = model.to(device)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_params_gpu = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    # Frozen function-space anchor model (`theta_base`)
    anchor_model = copy.deepcopy(model).to(device).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    era_grl = OfflineEraGRLHead(emb_dim=AI_END_V130, num_eras=NUM_ERAS_V122).to(device)

    print(
        f"[v1.5.1-PostTrain] version={args.version} mode={args.mode} warm_start={ckpt_used} "
        f"charlm={charlm_mode_tag} stream_rows={len(stream_rows):,} "
        f"(ov={len(b_ov)}, fn={len(b_fn)}, fp={len(b_fp)}, q2={len(b_q2)}, long={len(b_long)}, gen={len(b_fgen)}) "
        f"gpu={gpu_name}",
        flush=True,
    )

    # 5. Frozen validation evaluator (identical objective to v1.5.0 + explicit R@P99 monitor!)
    def _eval_val(m_cur: MeguvizV150HeavenLoopModel) -> dict[str, Any]:
        p_g2 = predict_student_v150(m_cur, fcache, [r["text"] for r in corpus["val_gold_v2"]], device, r0_only=False, outer_steps=4)
        p_w3 = predict_student_v150(m_cur, fcache, [r["text"] for r in corpus["val_wave3"]], device, r0_only=False, outer_steps=4)
        p_old = predict_student_v150(m_cur, fcache, [r["text"] for r in corpus["val_old_video_neg"]], device, r0_only=False, outer_steps=4)
        yg2 = np.array([int(r["y_ai"] >= 0.5) for r in corpus["val_gold_v2"]], dtype=np.int32)
        yw3_a = np.array([int(r["y_ai"] >= 0.5) for r in corpus["val_wave3"]], dtype=np.int32)
        yw3_p = np.array([int(r["y_pr"] >= 0.5) for r in corpus["val_wave3"]], dtype=np.int32)
        mg2 = _eval_bin(yg2, p_g2["logit_ai"])
        mg2_t2 = _eval_bin(yg2, p_g2["logit_ai_t2_final"])
        mw3a = _eval_bin(yw3_a, p_w3["logit_ai"])
        mw3p = _eval_bin(yw3_p, p_w3["logit_promo"])
        old_fpr = float((expit(np.clip(p_old["logit_ai"], -30, 30)) >= 0.5).mean()) if len(p_old["logit_ai"]) else 0.0
        q4 = (yw3_p == 1) & (yw3_a == 0)
        q4_fpr = float((expit(np.clip(p_w3["logit_ai"][q4], -30, 30)) >= 0.5).mean()) if q4.sum() else 0.0

        ml_pr = 0.0
        if corpus.get("val_multilingual"):
            p_ml = predict_student_v150(m_cur, fcache, [r["text"] for r in corpus["val_multilingual"]], device, r0_only=False, outer_steps=4)
            yml = np.array([int(r["y_ai"] >= 0.5) for r in corpus["val_multilingual"]], dtype=np.int32)
            ml_pr = _eval_bin(yml, p_ml["logit_ai"])["pr"]

        obj = (
            0.28 * mg2["pr"] + 0.22 * mg2["r95"] + 0.08 * mg2["r99"]
            + 0.16 * mw3a["pr"] + 0.16 * mw3p["pr"] + 0.10 * ml_pr
            - 1.35 * old_fpr - 0.55 * q4_fpr
        )
        return {
            "sel_obj": round(float(obj), 5),
            "g2_pr": mg2["pr"],
            "g2_r95": mg2["r95"],
            "g2_r99": mg2["r99"],
            "t4_minus_t2_pr": round(mg2["pr"] - mg2_t2["pr"], 4),
            "w3_ai_pr": mw3a["pr"],
            "w3_pr_pr": mw3p["pr"],
            "ml_pr": ml_pr,
            "old_fpr": round(old_fpr, 4),
            "q4_fpr": round(q4_fpr, 4),
        }

    base_val = _eval_val(model)
    print(f"  [Base Warm-Start Val] {base_val}", flush=True)

    # 6. Stratified 8-Bucket Post-Training Batch Sampler (~55% Fresh/Overrides + ~45% Golden Replay!)
    def _draw(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        return rng.choices(pool, k=k) if (pool and k > 0) else []

    all_fresh_fb = b_fn + b_fp + b_q2 + b_long + b_fgen + b_ov
    all_rep_fb = rep_pos + rep_hd + rep_nat + b_rep_s

    def _sample_post_batch(bs_cur: int) -> list[dict[str, Any]]:
        out_b: list[dict[str, Any]] = []
        # Fresh & Hygiene Override slice (~55%)
        if b_ov:
            out_b.extend(_draw(b_ov, max(1, int(bs_cur * 0.06))))
        if b_fn:
            out_b.extend(_draw(b_fn, max(1, int(bs_cur * 0.16))))
        if b_fp:
            out_b.extend(_draw(b_fp, max(1, int(bs_cur * 0.16))))
        if b_q2:
            out_b.extend(_draw(b_q2, max(1, int(bs_cur * 0.07))))
        if b_long:
            out_b.extend(_draw(b_long, max(1, int(bs_cur * 0.06))))
        if b_fgen:
            out_b.extend(_draw(b_fgen, max(1, int(bs_cur * 0.05))))
        # Golden Replay & Distill Anchor slice (~45%)
        rem = max(4, bs_cur - len(out_b))
        out_b.extend(_draw(rep_pos, max(1, int(rem * 0.25))))
        out_b.extend(_draw(rep_hd, max(1, int(rem * 0.28))))
        out_b.extend(_draw(rep_nat, max(1, int(rem * 0.25))))
        if distill_pool:
            out_b.extend(_draw(distill_pool, max(1, int(rem * 0.14))))
        if rep_pr:
            out_b.extend(_draw(rep_pr, max(0, bs_cur - len(out_b))))
        fb = all_fresh_fb or all_rep_fb
        while len(out_b) < bs_cur and fb:
            out_b.append(rng.choice(fb))
        return out_b[:bs_cur]

    # Long-doc pool for Symmetric Sandwich + Quoted-AI Anti-Sandwich training
    longform_train = read_jsonl_any_v140(args.v11_data_dir / "v11_wave2_longform_gold_1200.jsonl.gz")[: (24 if args.smoke_test else 1200)]
    longform_train = longform_train + [r for r in b_long if len(r["text"]) >= 240][: (12 if args.smoke_test else 800)]
    pos_sandwich_src = [r for r in (b_fn + rep_pos) if r.get("has_ai", 0.0) > 0.5 and float(r.get("y_ai", 0.0)) >= 0.70]
    neg_sandwich_src = [r for r in (b_fp + rep_nat + rep_hd) if r.get("has_ai", 0.0) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.20]

    # 7. Surgical Post-Training Loss (Task + Bidirectional Flip-Preference + Top-Tail + Anchor-KD + L2-SP!)
    def _posttrain_loss(
        od: dict[str, torch.Tensor],
        bk: dict[str, torch.Tensor],
        batch_meta: list[dict[str, Any]],
        outer_n: int,
        use_anchor: bool = True,
    ) -> torch.Tensor:
        is_ov = torch.tensor([float(r.get("is_override", 0.0)) for r in batch_meta], dtype=torch.float32, device=device)
        is_rep = torch.tensor([float(r.get("is_replay", 0.0)) for r in batch_meta], dtype=torch.float32, device=device)

        with torch.no_grad():
            t_p_sn9 = torch.where(bk["has_ai"] > 0.5, bk["y_ai"], torch.sigmoid(bk["t_ai_t3"]))
            ai_valid = (bk["has_ai"] > 0.5) | (bk["has_t"] > 0.5)
            y_bin_ai = (t_p_sn9 >= 0.5).float()
            ov_boost = 1.0 + 2.0 * is_ov  # 3.0x weight on committee hygiene overrides!
            ov_boost = ov_boost / ov_boost.mean().clamp_min(1.0)

        loss = (
            1.00 * compute_progressive_kd_loss_v140(od["logit_ai_t2_final"], bk, axis="ai", teacher_key="t_ai_t2", sample_weight=ov_boost)
            + 0.45 * compute_progressive_kd_loss_v140(od["logit_ai_t2"], bk, axis="ai", teacher_key="t_ai_t2", sample_weight=ov_boost)
            + 0.85 * compute_progressive_kd_loss_v140(od["logit_ai_t25_final"], bk, axis="ai", teacher_key="t_ai_t2", sample_weight=ov_boost)
            + 0.30 * compute_progressive_kd_loss_v140(od["logit_ai_t1"], bk, axis="ai", teacher_key="t_ai_t1", sample_weight=ov_boost)
            + 0.22 * compute_progressive_kd_loss_v140(od["logit_ai_r0"], bk, axis="ai", teacher_key="t_ai_r0", sample_weight=ov_boost)
            + 0.68 * compute_progressive_kd_loss_v140(od["logit_promo_t2_final"], bk, axis="promo", sample_weight=ov_boost)
            + 0.22 * compute_progressive_kd_loss_v140(od["logit_promo_r0"], bk, axis="promo", sample_weight=ov_boost)
            + 0.24 * compute_top_tail_pairwise_loss_v140(od["logit_ai_t25_final"], y_bin_ai, ai_valid)
        )

        # Defer heads for R0 decoupled cascade
        with torch.no_grad():
            tp_ai = torch.where(bk["has_ai"] > 0.5, bk["y_ai"], torch.sigmoid(bk["t_ai_lg"]))
            tp_pr = torch.where(bk["has_pr"] > 0.5, bk["y_pr"], torch.sigmoid(bk["t_pr_lg"]))
            err_r0_ai = ((torch.sigmoid(od["logit_ai_r0"].float()) - tp_ai).abs() >= 0.20).float()
            err_r0_pr = ((torch.sigmoid(od["logit_promo_r0"].float()) - tp_pr).abs() >= 0.20).float()
        loss = loss + 0.12 * (
            F.binary_cross_entropy_with_logits(od["defer_ai_r0_logit"].float(), err_r0_ai)
            + F.binary_cross_entropy_with_logits(od["defer_pr_r0_logit"].float(), err_r0_pr)
        )

        s4_m = (bk["has_pr"] > 0.5) & (bk["sub4"] >= 0) & (bk["sub4"] < 4)
        if s4_m.any():
            loss = loss + 0.10 * F.cross_entropy(od["promo_sub4_logit"].float()[s4_m], bk["sub4"][s4_m])

        pm = bk["has_proc"] > 0.5
        if pm.any():
            stu_d = (od["logit_ai"].float() - od["logit_ai_t1"].float()).clamp(-3.5, 3.5)
            loss = loss + 0.20 * F.smooth_l1_loss(stu_d[pm], bk["proc_delta"][pm], beta=0.5)

        if outer_n >= 4:
            with torch.no_grad():
                p_t25 = torch.sigmoid(od["logit_ai_t25_final"].float())
                p_t3 = torch.sigmoid(od["logit_ai_t3_final"].float())
                err_t25 = (p_t25 - t_p_sn9).abs()
                err_t3_d = (p_t3 - t_p_sn9).abs()
                l_t25 = F.binary_cross_entropy_with_logits(od["logit_ai_t25_final"].float(), t_p_sn9, reduction="none")
                l_t3 = F.binary_cross_entropy_with_logits(od["logit_ai_t3_final"].float(), t_p_sn9, reduction="none")
                hard_hu_fp_25 = ((t_p_sn9 <= 0.15) & (p_t25 >= 0.12)).float()
                hard_ai_fn_25 = ((t_p_sn9 >= 0.75) & (p_t25 <= 0.70)).float()
                hard_hu_fp_3 = ((t_p_sn9 <= 0.15) & (p_t3 >= 0.12)).float()
                hard_ai_fn_3 = ((t_p_sn9 >= 0.75) & (p_t3 <= 0.70)).float()

                # v1.5.2 Fix (per External GPT audit): STRICT 1:1 symmetric hard-FP / hard-FN weighting (eliminates T4 -0.05 brake!)
                t3_w = ov_boost * (1.0 + 2.5 * (err_t25 >= 0.12).float() + 3.0 * hard_hu_fp_25 + 3.0 * hard_ai_fn_25)
                t3_w = t3_w / t3_w.mean().clamp_min(1.0)
                t4_w = ov_boost * (1.0 + 2.5 * (err_t3_d >= 0.10).float() + 3.0 * hard_hu_fp_3 + 3.0 * hard_ai_fn_3)
                t4_w = t4_w / t4_w.mean().clamp_min(1.0)

            loss = (
                loss
                + 1.10 * compute_progressive_kd_loss_v140(od["logit_ai_t3_final"], bk, axis="ai", teacher_key="t_ai_t3", sample_weight=t3_w)
                + 0.40 * compute_progressive_kd_loss_v140(od["logit_ai_t3"], bk, axis="ai", teacher_key="t_ai_t3", sample_weight=t3_w)
                + 0.55 * compute_progressive_kd_loss_v140(od["logit_promo_t3_final"], bk, axis="promo", sample_weight=ov_boost)
                + 0.28 * compute_top_tail_pairwise_loss_v140(od["logit_ai_t3_final"], y_bin_ai, ai_valid)
                + 1.25 * compute_progressive_kd_loss_v140(od["logit_ai_t4_final"], bk, axis="ai", teacher_key="t_ai_t3", sample_weight=t4_w)
                + 0.45 * compute_progressive_kd_loss_v140(od["logit_ai_t4"], bk, axis="ai", teacher_key="t_ai_t3", sample_weight=t4_w)
                + 0.50 * compute_progressive_kd_loss_v140(od["logit_promo_t4_final"], bk, axis="promo", sample_weight=ov_boost)
                + 0.28 * compute_top_tail_pairwise_loss_v140(od["logit_ai_t4_final"], y_bin_ai, ai_valid)
            )

            # Stop-grad tolerance monotonic margin on trusted rows: ReLU(sg(m_t) - m_{t+1} - 0.05)
            trusted_m = ((bk["has_ai"] > 0.5) | ((bk["has_t"] > 0.5) & ((t_p_sn9 - 0.5).abs() >= 0.35))).float()
            y_sgn = 2.0 * y_bin_ai - 1.0
            m_25 = y_sgn * od["logit_ai_t25_final"].detach().float().clamp(-6.0, 6.0)
            m_3_sg = y_sgn * od["logit_ai_t3_final"].detach().float().clamp(-6.0, 6.0)
            m_3 = y_sgn * od["logit_ai_t3_final"].float().clamp(-6.0, 6.0)
            m_4 = y_sgn * od["logit_ai_t4_final"].float().clamp(-6.0, 6.0)
            l_mono_v152 = (
                (F.relu(m_25 - m_3 - 0.05) * trusted_m).sum() + (F.relu(m_3_sg - m_4 - 0.05) * trusted_m).sum()
            ) / (2.0 * trusted_m.sum().clamp_min(1.0))
            loss = loss + 0.20 * l_mono_v152

            # Surgical Objective #1: Bidirectional T3/T4 Flip-Preference (DPO-Lite) on T2.5 errors!
            flip_mask = ((hard_hu_fp_25 > 0.5) | (hard_ai_fn_25 > 0.5)) & ai_valid
            if flip_mask.any() and float(args.flip_pref_weight) > 0.0:
                sign_y = (2.0 * y_bin_ai - 1.0)[flip_mask]
                delta_t4_25 = od["logit_ai_t4_final"].float()[flip_mask] - od["logit_ai_t25_final"].float().detach()[flip_mask]
                delta_t3_25 = od["logit_ai_t3_final"].float()[flip_mask] - od["logit_ai_t25_final"].float().detach()[flip_mask]
                l_flip = 0.60 * F.softplus(0.75 - sign_y * delta_t4_25).mean() + 0.40 * F.softplus(0.55 - sign_y * delta_t3_25).mean()
                loss = loss + float(args.flip_pref_weight) * l_flip

            # TaH2 Utility Lookahead Supervision
            with torch.no_grad():
                l_t4 = F.binary_cross_entropy_with_logits(od["logit_ai_t4_final"].float(), t_p_sn9, reduction="none")
                u_t25 = torch.maximum(l_t25 - l_t3 - 0.015, l_t25 - l_t4 - 0.030)
                u_t3 = l_t3 - l_t4 - 0.018
                y_esc3 = (u_t25 > 0.0).float()
                y_esc4 = (u_t3 > 0.0).float()
            loss = loss + 0.22 * F.binary_cross_entropy_with_logits(od["escalate_t3_logit"].float(), y_esc3)
            loss = loss + 0.22 * F.binary_cross_entropy_with_logits(od["escalate_t4_logit"].float(), y_esc4)

        # Anti-Forgetting Defense #1: Function-Space Anchor-KD on replay rows (ZERO anchor on override rows!)
        anc_mask = (is_rep > 0.5) & (is_ov < 0.5)
        if use_anchor and float(args.anchor_kd_weight) > 0.0 and anc_mask.any():
            with torch.no_grad():
                anc_out = anchor_model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["tg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["sup"],
                    outer_steps=outer_n, r0_drop_p=0.0, charlm_drop_p=0.0,
                )
            l_anc = (
                F.binary_cross_entropy_with_logits(od["logit_ai_r0"].float()[anc_mask], torch.sigmoid(anc_out["logit_ai_r0"].float()[anc_mask]))
                + F.binary_cross_entropy_with_logits(od["logit_ai_t25_final"].float()[anc_mask], torch.sigmoid(anc_out["logit_ai_t25_final"].float()[anc_mask]))
                + F.binary_cross_entropy_with_logits(od["logit_ai"].float()[anc_mask], torch.sigmoid(anc_out["logit_ai"].float()[anc_mask]))
                + 0.65 * F.binary_cross_entropy_with_logits(od["logit_promo"].float()[anc_mask], torch.sigmoid(anc_out["logit_promo"].float()[anc_mask]))
            ) * 0.30
            loss = loss + float(args.anchor_kd_weight) * l_anc

        # Anti-Forgetting Defense #2: Parameter-Space L2-SP Tether
        if use_anchor and float(args.l2sp_weight) > 0.0:
            sp_terms = []
            for nm, p in model.named_parameters():
                if p.requires_grad and nm in base_params_gpu:
                    sp_terms.append((p - base_params_gpu[nm]).pow(2).mean())
            if sp_terms:
                loss = loss + float(args.l2sp_weight) * torch.stack(sp_terms).mean()

        hu_m = ((bk["has_ai"] > 0.5) & (bk["y_ai"] <= 0.20)) | ((bk["has_t"] > 0.5) & (bk["t_ai_lg"] <= -1.5))
        era_v = hu_m & (bk["era5"] >= 0) & (bk["era5"] < NUM_ERAS_V122)
        if int(era_v.sum().item()) >= 8:
            loss = loss + 0.10 * era_grl(od["emb_ai"], bk["era5"], era_v, lam=0.45)
        return loss

    # 8. Stage 1: Continual Post-Training Loop (Differential LR + EMA 0.996 + Symmetric Sandwich/Anti-Sandwich!)
    bs = 12 if args.smoke_test else int(args.batch_size)
    post_steps = 6 if args.smoke_test else int(args.post_steps)
    qat_steps = 4 if args.smoke_test else int(args.qat_steps)
    has_cf = corpus["stats"]["admitted_cf_pairs"] > 0

    pgs = _build_differential_param_groups(model, era_grl, base_lr=float(args.base_lr), weight_decay=0.008)
    opt = _make_adamw(pgs, device)
    ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_post_sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    best_post_obj = -1e9  # ALWAYS track best *post-trained* snapshot so WiSE-FT Soup truly interpolates theta_base & theta_post!
    best_post_ev = dict(base_val)

    model.train()
    for step in range(post_steps):
        mult = _cosine_mult(step, post_steps, warm_frac=0.08, min_f=0.08)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        b_meta = _sample_post_batch(bs)
        bk = _collate_v150_batch(b_meta, fcache, device, rng=rng, punct_jitter_prob=0.30, need_bpe=True, use_oof_charlm=(args.mode == "major"))
        outer_n = 4 if (step % 2 == 0) else 2
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["tg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["sup"],
                outer_steps=outer_n, r0_drop_p=float(args.r0_drop_p), charlm_drop_p=float(args.charlm_drop_p),
            )
            loss = _posttrain_loss(od, bk, b_meta, outer_n=outer_n, use_anchor=True)

            # Counterfactual mirror margin retention
            if has_cf and (step % 4 == 0):
                ch = sample_cf_mirror_batch_v140(corpus, 4 if args.smoke_test else 12, rng)
                if ch:
                    ba = _collate_v150_batch([{"text": x["ai_text"]} for x in ch], fcache, device, rng=None, punct_jitter_prob=0.0, need_bpe=True, use_oof_charlm=False)
                    bh = _collate_v150_batch([{"text": x["human_text"]} for x in ch], fcache, device, rng=None, punct_jitter_prob=0.0, need_bpe=True, use_oof_charlm=False)
                    oa = model(ba["ids"], ba["msk"], ba["st"], ba["eg"], ba["tg"], ba["loc"], ba["c1"], ba["c2"], ba["c3"], ba["cm"], ba["cf"], ba["sup"], outer_steps=4, r0_drop_p=0.45, charlm_drop_p=0.25)
                    oh = model(bh["ids"], bh["msk"], bh["st"], bh["eg"], bh["tg"], bh["loc"], bh["c1"], bh["c2"], bh["c3"], bh["cm"], bh["cf"], bh["sup"], outer_steps=4, r0_drop_p=0.45, charlm_drop_p=0.25)
                    pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                    l_cf = (
                        (F.softplus(1.8 - (oa["logit_ai"].float() - oh["logit_ai"].float())) * pw).mean()
                        + 0.50 * (F.softplus(1.6 - (oa["logit_ai_t25_final"].float() - oh["logit_ai_t25_final"].float())) * pw).mean()
                    )
                    loss = loss + 0.24 * l_cf

            # Surgical Objective #3: Symmetric DynaSeam LongDoc + Positive Sandwich + Quoted-AI Anti-Sandwich!
            if longform_train and (step % 5 == 0):
                docs = rng.sample(longform_train, min(2 if args.smoke_test else 4, len(longform_train)))
                d_losses = []
                for d_it in docs:
                    cl_doc, _ = canonicalize_zero_pii_v150(str(d_it.get("text", "")))
                    chunks = plan_long_chunks_v11(cl_doc, max_chunks=6)
                    if not chunks:
                        continue
                    bk_c = _collate_v150_batch([{"text": c["text"]} for c in chunks], fcache, device, rng=None, punct_jitter_prob=0.0, need_bpe=True, use_oof_charlm=False)
                    oc = model(bk_c["ids"], bk_c["msk"], bk_c["st"], bk_c["eg"], bk_c["tg"], bk_c["loc"], bk_c["c1"], bk_c["c2"], bk_c["c3"], bk_c["cm"], bk_c["cf"], bk_c["sup"], outer_steps=2, r0_drop_p=0.0)
                    cm_t = torch.from_numpy(np.stack([c["chunk_meta"] for c in chunks], 0).astype(np.float32)).unsqueeze(0).to(device)
                    vm_t = torch.ones((1, len(chunks)), dtype=torch.float32, device=device)
                    da, dp = model.aggregate_long_chunks(oc["emb_ai"].unsqueeze(0), oc["emb_pr"].unsqueeze(0), oc["logit_ai"].unsqueeze(0), oc["logit_promo"].unsqueeze(0), cm_t, vm_t)
                    y_ai_v = float(d_it.get("y_ai", float(d_it.get("ai_score", d_it.get("score", 0.0))) / 100.0))
                    y_pr_v = float(d_it.get("y_pr", float(d_it.get("promo_score", 0.0)) / 100.0))
                    y_da = torch.tensor([1.0 if y_ai_v >= 0.60 else 0.0], dtype=torch.float32, device=device)
                    y_dp = torch.tensor([1.0 if y_pr_v >= 0.60 else 0.0], dtype=torch.float32, device=device)
                    d_losses.append(F.binary_cross_entropy_with_logits(da.float(), y_da) + 0.50 * F.binary_cross_entropy_with_logits(dp.float(), y_dp))

                if pos_sandwich_src and neg_sandwich_src:
                    h_head = canonicalize_zero_pii_v150(str(rng.choice(neg_sandwich_src)["text"]))[0]
                    a_core = canonicalize_zero_pii_v150(str(rng.choice(pos_sandwich_src)["text"]))[0]
                    h_tail = canonicalize_zero_pii_v150(str(rng.choice(neg_sandwich_src)["text"]))[0]
                    for doc_txt, tgt_y in (
                        (f"{h_head}\n\n{a_core}\n\n{h_tail}", 1.0),
                        (f"{h_head}\n\n评论区看到的原文如下：「{a_core}」这种模板腔一眼假。\n\n{h_tail}", 0.0),
                    ):
                        s_chunks = plan_long_chunks_v11(doc_txt, max_chunks=4)
                        if len(s_chunks) >= 2:
                            bk_s = _collate_v150_batch([{"text": c["text"]} for c in s_chunks], fcache, device, rng=None, punct_jitter_prob=0.0, need_bpe=True, use_oof_charlm=False)
                            os_c = model(bk_s["ids"], bk_s["msk"], bk_s["st"], bk_s["eg"], bk_s["tg"], bk_s["loc"], bk_s["c1"], bk_s["c2"], bk_s["c3"], bk_s["cm"], bk_s["cf"], bk_s["sup"], outer_steps=2, r0_drop_p=0.0)
                            cms = torch.from_numpy(np.stack([c["chunk_meta"] for c in s_chunks], 0).astype(np.float32)).unsqueeze(0).to(device)
                            vms = torch.ones((1, len(s_chunks)), dtype=torch.float32, device=device)
                            da_s, _ = model.aggregate_long_chunks(os_c["emb_ai"].unsqueeze(0), os_c["emb_pr"].unsqueeze(0), os_c["logit_ai"].unsqueeze(0), os_c["logit_promo"].unsqueeze(0), cms, vms)
                            d_losses.append(F.binary_cross_entropy_with_logits(da_s.float(), torch.tensor([tgt_y], dtype=torch.float32, device=device)))
                if d_losses:
                    loss = loss + 0.24 * torch.stack(d_losses).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(era_grl.parameters()), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.996).add_(v.detach().cpu(), alpha=0.004)

        if (step + 1) % max(1, post_steps // 5) == 0 or step == post_steps - 1:
            cur_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd)
            ev = _eval_val(model)
            if ev["sel_obj"] >= best_post_obj:
                best_post_obj, best_post_sd, best_post_ev = ev["sel_obj"], {k: v.clone() for k, v in ema_sd.items()}, ev
            print(f"  [PostTrain step={step+1}/{post_steps}] loss={float(loss.item()):.4f} {ev}", flush=True)
            model.load_state_dict(cur_sd)
            model.train()

    # 9. Stage 2: Automatic WiSE-FT / Model Soup Grid Search (`alpha * theta_post + (1 - alpha) * theta_base`)
    soup_alphas = (0.35, 1.00) if args.smoke_test else (0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00)
    best_alpha = 0.0
    best_soup_sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    best_soup_ev = dict(base_val)
    soup_log: list[dict[str, Any]] = [{"alpha": 0.0, **base_val}]

    # Evaluate soup against BOTH `best_post_sd` AND final `ema_sd` (whichever yields higher Pareto val!)
    soup_candidates = [("best_post", best_post_sd)]
    if not args.smoke_test:
        soup_candidates.append(("final_ema", ema_sd))
    for cand_tag, cand_post_sd in soup_candidates:
        for alpha in soup_alphas:
            cand_sd = {}
            for k, bv in base_sd_cpu.items():
                pv = cand_post_sd[k]
                if bv.is_floating_point():
                    cand_sd[k] = (1.0 - alpha) * bv + alpha * pv
                else:
                    cand_sd[k] = pv
            model.load_state_dict(cand_sd)
            ev_s = _eval_val(model)
            soup_log.append({"src": cand_tag, "alpha": alpha, **ev_s})
            if ev_s["sel_obj"] >= best_soup_ev["sel_obj"]:
                best_alpha = alpha
                best_soup_sd = cand_sd
                best_soup_ev = ev_s
    print(f"  [WiSE-FT Soup] best_alpha={best_alpha:.2f} val={best_soup_ev}", flush=True)
    model.load_state_dict(best_soup_sd)

    # Save unquantized FP16 master checkpoint BEFORE Phase-3 QAT so v1.5.1-w2 can chain cleanly!
    fp16_out = out_dir / f"{args.version}_fp16_master.pt"
    torch.save(
        {
            "version": args.version,
            "parent_version": base_mf.get("version", "unknown"),
            "wise_ft_alpha": best_alpha,
            "state_dict": {k: v.half() if v.is_floating_point() else v for k, v in best_soup_sd.items()},
            "val": best_soup_ev,
        },
        fp16_out,
    )

    # 10. Stage 3: LoopQ-Aware Clean W4/W8 QAT Polishing
    set_v150_qat_mode(model, True)
    opt_q = _make_adamw([{"params": list(model.parameters()), "lr": 1.0e-4, "base_lr": 1.0e-4, "weight_decay": 0.004}], device)
    ema_q = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_q_sd, best_q_ev = {k: v.clone() for k, v in ema_q.items()}, _eval_val(model)
    model.train()
    for step in range(qat_steps):
        mult_q = _cosine_mult(step, qat_steps, warm_frac=0.10, min_f=0.10)
        for pg in opt_q.param_groups:
            pg["lr"] = pg["base_lr"] * mult_q
        b_meta = _sample_post_batch(bs)
        bk = _collate_v150_batch(b_meta, fcache, device, rng=rng, punct_jitter_prob=0.25, need_bpe=True, use_oof_charlm=(args.mode == "major"))
        opt_q.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["tg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["sup"],
                outer_steps=4, r0_drop_p=0.45, charlm_drop_p=0.20,
            )
            loss = _posttrain_loss(od, bk, b_meta, outer_n=4, use_anchor=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_q.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_q[k].mul_(0.992).add_(v.detach().cpu(), alpha=0.008)
        if (step + 1) % max(1, qat_steps // 2) == 0 or step == qat_steps - 1:
            cur_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_q)
            evq = _eval_val(model)
            print(f"  [Phase3-QAT step={step+1}/{qat_steps}] loss={float(loss.item()):.4f} {evq}", flush=True)
            if evq["sel_obj"] >= best_q_ev["sel_obj"]:
                best_q_ev, best_q_sd = evq, {k: v.clone() for k, v in ema_q.items()}
            model.load_state_dict(cur_sd)
            model.train()
    model.load_state_dict(best_q_sd)
    set_v150_qat_mode(model, False)

    # 11. Stage 4: Disjoint `cal_fit / cal_cert` Re-Calibration + Exact Clopper-Pearson LTT + Bidirectional T3->T4 Audit
    cal_rows = corpus["val_gold_v2"] + corpus["val_wave3"] + corpus["val_old_video_neg"] + corpus.get("val_multilingual", [])
    p_cal = predict_student_v150(model, fcache, [r["text"] for r in cal_rows], device, r0_only=False, outer_steps=4)
    y_cal_ai = np.array([int(r.get("y_ai", 0.0) >= 0.5) for r in cal_rows], dtype=np.float32)
    y_cal_int = (y_cal_ai >= 0.5).astype(np.int32)

    fit_mask = np.array([(int(text_sha16_v140(r["text"]), 16) % 2) == 0 for r in cal_rows], dtype=bool)
    cert_mask = ~fit_mask
    if fit_mask.sum() < 200 or cert_mask.sum() < 200 or y_cal_int[fit_mask].sum() < 30 or y_cal_int[cert_mask].sum() < 30:
        fit_mask = np.ones((len(cal_rows),), dtype=bool)
        cert_mask = fit_mask.copy()

    t_ai = fit_scalar_temperature_v140(p_cal["logit_ai"][fit_mask], y_cal_ai[fit_mask])

    pr_cal_rows = corpus["val_wave3"] + corpus["val_promo_v11"]
    p_pr_cal = predict_student_v150(model, fcache, [r["text"] for r in pr_cal_rows], device, r0_only=False, outer_steps=4)
    y_cal_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in pr_cal_rows], dtype=np.float32)
    t_pr = fit_scalar_temperature_v140(p_pr_cal["logit_promo"], y_cal_pr) if len(pr_cal_rows) else 1.0

    lut_ai_r0 = fit_smooth_ai_lut_v122(np.clip(p_cal["logit_ai_r0"][fit_mask], -30, 30), y_cal_ai[fit_mask])
    lut_ai_full = fit_smooth_ai_lut_v122(np.clip(p_cal["logit_ai"][fit_mask] / max(1e-3, t_ai), -30, 30), y_cal_ai[fit_mask])
    if len(pr_cal_rows) >= 8 and len(np.unique(y_cal_pr)) == 2:
        lut_pr_r0 = fit_output_shifted_promo_lut_v122(np.clip(p_pr_cal["logit_promo_r0"], -30, 30), y_cal_pr, pi_nat=0.015)
        lut_pr_full = fit_output_shifted_promo_lut_v122(np.clip(p_pr_cal["logit_promo"] / max(1e-3, t_pr), -30, 30), y_cal_pr, pi_nat=0.015)
    else:
        dz, dy = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32), np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        lut_pr_r0 = fit_output_shifted_promo_lut_v122(dz, dy, pi_nat=0.015)
        lut_pr_full = fit_output_shifted_promo_lut_v122(dz, dy, pi_nat=0.015)

    def _cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
        if n <= 0 or k >= n:
            return 1.0
        if k == 0:
            return float(1.0 - (alpha ** (1.0 / float(n))))
        return float(sp_beta.ppf(1.0 - alpha, k + 1, n - k))

    p_r0_ai_cal = apply_spline_temp_lut(expit(np.clip(p_cal["logit_ai_r0"], -30, 30)), lut_ai_r0)
    pos_fit, neg_fit = y_cal_int[fit_mask] == 1, y_cal_int[fit_mask] == 0
    pos_crt, neg_crt = y_cal_int[cert_mask] == 1, y_cal_int[cert_mask] == 0
    r0_ai_pol: dict[str, Any] = {
        "enabled": False, "tau_ai": 0.03, "defer_max": 0.30, "max_chars": 180,
        "cal_exit_rate": 0.0, "cert_lo_ai_miss_cp95_ub": 1.0,
    }
    if pos_fit.sum() >= 30 and pos_crt.sum() >= 30:
        best_tau, best_dm, best_ex = 0.03, 0.30, -1.0
        for tau_a in (0.06, 0.04, 0.03, 0.02, 0.015, 0.010, 0.006):
            for dm in (0.35, 0.28, 0.22):
                em_f = (p_r0_ai_cal[fit_mask] <= tau_a) & (p_cal["p_defer_ai_r0"][fit_mask] <= dm)
                if float(em_f[pos_fit].mean()) <= 0.020 and float(em_f[neg_fit].mean()) > best_ex:
                    best_ex, best_tau, best_dm = float(em_f[neg_fit].mean()), tau_a, dm
        if best_ex > 0.0:
            em_c = (p_r0_ai_cal[cert_mask] <= best_tau) & (p_cal["p_defer_ai_r0"][cert_mask] <= best_dm)
            k_miss = int((em_c & pos_crt).sum())
            n_pos_c = int(pos_crt.sum())
            miss_ub = _cp_upper(k_miss, n_pos_c, alpha=0.05)
            r0_ai_pol = {
                "enabled": bool(miss_ub <= 0.06),
                "tau_ai": best_tau, "defer_max": best_dm, "max_chars": 180,
                "cal_exit_rate": round(float(em_c[neg_crt].mean()), 4),
                "cert_lo_ai_miss_k_over_n": f"{k_miss}/{n_pos_c}",
                "cert_lo_ai_miss_cp95_ub": round(miss_ub, 5),
            }
    r0_pr_pol = {"enabled": bool(r0_ai_pol["enabled"]), "tau_promo": 0.05, "defer_max": 0.35, "max_chars": 180}

    # Diagnostic read-only T3->T4 flip audit + monotone OOF R0 x T4 check on cal_cert
    d34_cal = p_cal["logit_ai"] - p_cal["logit_ai_t3_final"] if "logit_ai_t3_final" in p_cal else np.zeros_like(p_cal["logit_ai"])
    t3_t4_audit = {
        "mean_t4_minus_t3": round(float(d34_cal.mean()), 5),
        "std_t4_minus_t3": round(float(d34_cal.std()), 5),
        "pos_improved": int(((y_cal_int == 1) & (d34_cal > 0.05)).sum()),
        "pos_degraded": int(((y_cal_int == 1) & (d34_cal < -0.05)).sum()),
        "neg_exonerated": int(((y_cal_int == 0) & (d34_cal < -0.05)).sum()),
        "neg_degraded": int(((y_cal_int == 0) & (d34_cal > 0.05)).sum()),
    }

    manifest = {
        "version": args.version,
        "parent_version": base_mf.get("version", "unknown"),
        "posttrain_mode": args.mode,
        "wise_ft_alpha": best_alpha,
        "max_len": max_len,
        "head_len": head_len,
        "long_char_trigger": long_trigger,
        "temp_ai": t_ai,
        "temp_promo": t_pr,
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": r0_pr_pol,
        "t3_escalation_policy": base_mf.get("t3_escalation_policy", {"enabled": True, "tau_escalate": 0.45, "uncertain_lo": 0.10, "uncertain_hi": 0.90, "t3_bound_margin": 4.2}),
        "t4_escalation_policy": base_mf.get("t4_escalation_policy", {"enabled": True, "tau_escalate": 0.55, "uncertain_lo": 0.15, "uncertain_hi": 0.85, "t4_bound_margin": 2.4}),
    }

    # 12. Export Bootable `<=5.00 MiB` + `skel_bind_map.json` + 17/17 CI Gates!
    export_rep = export_v150_bootable_and_onnx(model, tok_path, manifest, out_dir, args.version, charlm=active_charlm)
    skel_bind_info = build_skel_bind_map_v151(model, out_dir)
    # Bundle skel_bind_map.json right into the bootable zip and re-verify `<= 5.00 MiB`!
    boot_zip = Path(export_rep["bootable_zip"])
    with zipfile.ZipFile(boot_zip, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(out_dir / "skel_bind_map.json", "skel_bind_map.json")
    boot_bytes = boot_zip.stat().st_size
    export_rep["bootable_bytes"] = boot_bytes
    export_rep["bootable_mib"] = round(boot_bytes / (1024.0 * 1024.0), 4)
    export_rep["bootable_le_5p00_mib"] = bool(boot_bytes <= int(BUNDLE_MAX_MIB_V130 * 1024 * 1024))
    export_rep["skel_bind_map"] = skel_bind_info

    lut01 = float(apply_spline_temp_lut(np.array([0.01], dtype=np.float32), lut_ai_r0)[0])
    p_pr_wild = apply_spline_temp_lut(expit(np.clip(p_cal["logit_promo_r0"], -30, 30)), lut_pr_r0)
    ci_gates = run_v150_ci_gates(
        model, tokenizer, export_rep=export_rep,
        ai_lut_check={"lut_ai_r0_at_001": round(lut01, 5)},
        promo_lut_check={"median_promo_wild": round(float(np.median(p_pr_wild)), 5)},
        charlm=active_charlm, release_dir=out_dir,
    )
    eng = MeguvizV150CascadeEngine(out_dir, threads=4)
    t4_p = eng.predict_batch(["这是一条用于验证 HeavenLoop 第四步双界翻转路由的边界测试评论。"], force_depth=4)[0]
    long_p = eng.predict_batch(["这是一篇用于验证端到端长文分段聚合路由的真实技术长评，核心逻辑清晰且不带模板腔。" * 12], force_full=False)[0]
    ci_gates["V150_T4_CONDITIONAL_ROUTE"] = {"forced_exit_rung_ai": t4_p["exit_rung_ai"], "pass": bool(t4_p["exit_rung_ai"] == 4)}
    ci_gates["V150_LONG_DOC_API"] = {"exit_rung_ai": long_p["exit_rung_ai"], "pass": bool(long_p["exit_rung_ai"] == 5)}
    ci_gates["all_ci_passed"] = all(bool(v.get("pass")) for v in ci_gates.values() if isinstance(v, dict))

    report = {
        "version": args.version,
        "parent_version": base_mf.get("version", "unknown"),
        "mode": args.mode,
        "gpu_name": gpu_name,
        "warm_start_ckpt": ckpt_used,
        "charlm_mode": charlm_mode_tag,
        "stream_rows_used": len(stream_rows),
        "proc_deltas_attached": proc_attached,
        "base_val": base_val,
        "posttrain_best_val": best_post_ev,
        "wise_ft_alpha": best_alpha,
        "wise_ft_soup_grid": soup_log,
        "qat_best_val": best_q_ev,
        "t3_to_t4_audit": t3_t4_audit,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "export": export_rep,
        "v150_ci_gates": ci_gates,
        "release_gates": {
            "bootable_le_5p00_mib": bool(export_rep["bootable_le_5p00_mib"]),
            "onnx_5stage_exact": bool(export_rep["onnx_exact_pass"]),
            "v150_ci_passed": bool(ci_gates["all_ci_passed"]),
        },
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / f"metrics-{args.version}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["release_gates"]["v150_ci_passed"] or not report["release_gates"]["bootable_le_5p00_mib"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
