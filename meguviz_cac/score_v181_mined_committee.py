"""MeguvizCAC v1.8.1 12-Teacher Dodeca-Prism Super-Committee Grader & Zero-Cost Relabel Auditor (Colab A100).

Executes Schemes A + B cleanly AFTER all 12 teachers finish training & fusing on Colab:
  1. Loads the 12-teacher calibration & fusion config from `metrics-v1.8.0-superteacher.json`
     (or re-fits from `checkpoints/v180_scores_<teacher>.npz` on `cal_fit` / `cal_cert`).
  2. Reloads each of the 12 ALREADY-TRAINED teacher `.pt` checkpoints (ZERO retraining!),
     merges LoRA, and scores the ~36K brand-new zero-leak mined real Bilibili candidates
     (`v181_mined_real_bili_candidates_36k.jsonl.gz`) in ~1–2 min per teacher (~15–20 min total!)
     with per-teacher `--resume` `.npz` caching in `ckpt_dir/mined_v181/`.
  3. Performs STRICT 12-Teacher Supermajority Promotion (100% pure 12-teacher consensus; ZERO
     external labels copied!):
     - Newly mined 36K real Bilibili candidates:
       * `n_vote_ai >= min_votes` (default `10/12` at `p >= 0.70`) & `t_ai_ens >= 1.8` & `dis <= 1.4`
         -> `T0_DIAMOND_GOLD` `y_ai=1.0` (`v181_committee12_real_ai`)!
       * `n_vote_hu >= min_votes` (default `10/12` at `p <= 0.20`) & `t_ai_ens <= -1.8` & `dis <= 1.4`
         -> `T0_DIAMOND_GOLD` `y_ai=0.0` (`v181_committee12_hard_human`)!
       * Ambiguous mid-band -> `T2_SOFT_COMMITTEE12` (`y_ai=sigmoid(t_ai_ens)`, `hard_w=0.0`, pure soft KD!)
     - Existing 441.8K `v180_superteacher_distill_pool.jsonl.gz` (Zero-Cost Relabel Audit using
       existing 12-teacher `.npz` scores!):
       * Any `T1_VERIFIED_CLEAN` real-Bili row currently marked `y_ai <= 0.10` where `>=10/12`
         teachers vote `p >= 0.75` & `t_ai_ens >= 2.2` & `dis <= 1.2` -> promoted to
         `T0_DIAMOND_GOLD` `y_ai=1.0` (`v181_relabel12_real_ai`), curing hidden false-negative T1 noise!
       * Any `T1_VERIFIED_CLEAN` real-Bili row currently marked `y_ai <= 0.10` where `6..9/12`
         teachers vote AI (`t_ai_ens >= 0.5`) -> softened to `y_ai=sigmoid(t_ai_ens), hard_w=0.0`!
  4. Exports unified `v181_superteacher_12t_mined_pool.jsonl.gz` ready for `v1.8.1-Base` & `v1.8.1-Prime`!
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
import torch
from transformers import AutoTokenizer

from .train_v140_superteacher import _get_cached_prefix_ids
from .train_v180_superteacher import (
    _apply_fusion,
    _eval_vec,
    _fast_predict_dual_async,
    _fit_multiteacher_fusion,
)
from .v140_superteacher import (
    SUPERTEACHER_BACKBONES_V140,
    UniversalDualAxisSuperTeacherV140,
    fit_scalar_temperature_v140,
)

ALL_12_TEACHERS = (
    "sensenova_loop_9b",
    "inkling2_mini",
    "embeddinggemma_2",
    "mmbert_base",
    "qwen3_embedding_8b",
    "hunyuan_7b",
    "glm4_9b",
    "nemotron_nano_12b",
    "phi4_14b",
    "ernie45_21b_moe",
    "mistral_small_24b",
    "gemma4_31b",
)


def _infer_budget(key: str, device: torch.device) -> tuple[int, int]:
    """Exact A100 80GB / Blackwell 96GB inference token budget matching train_v180_superteacher.py."""
    total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    is_80g_tier = (device.type == "cuda") and (total_vram_gb < 88.0)
    if device.type != "cuda":
        return 2048, 32
    if key == "sensenova_loop_9b":
        return (32768, 256) if is_80g_tier else (40960, 320)
    if key == "inkling2_mini":
        return (16384, 160) if is_80g_tier else (32768, 256)
    if key == "gemma4_31b":
        return (16384, 128) if is_80g_tier else (24576, 192)
    if key in ("mistral_small_24b", "ernie45_21b_moe"):
        return (20480, 160) if is_80g_tier else (32768, 256)
    if key in ("gemma4_12b", "nemotron_nano_12b", "phi4_14b"):
        return (24576, 192) if is_80g_tier else (32768, 256)
    if key in ("embeddinggemma_2", "mmbert_base", "bge_m3"):
        return (49152, 384) if is_80g_tier else (65536, 512)
    return (32768, 256) if is_80g_tier else (49152, 384)


def _hf_cache_dir_for(hf_name: str) -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        base = Path(HF_HUB_CACHE)
    except Exception:
        base = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    return base / f"models--{hf_name.replace('/', '--')}"


def _score_mined_with_teacher(
    key: str,
    spec: dict[str, Any],
    mined_texts: list[str],
    ckpt_dir: Path,
    mined_cache_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_len: int = 384,
    head_len: int = 256,
    resume: bool = True,
    evict_hf_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    npz_p = mined_cache_dir / f"v181_mined_scores_{key}.npz"
    if resume and npz_p.is_file():
        with np.load(npz_p) as z:
            if len(z["mined_ai"]) == len(mined_texts):
                print(f"[v1.8.1-Committee RESUME HIT] {key}: {len(mined_texts):,} rows loaded from {npz_p.name}", flush=True)
                return z["mined_ai"].astype(np.float32), z["mined_pr"].astype(np.float32)

    ckpt_p = ckpt_dir / f"v180_st_{key}_best.pt"
    assert ckpt_p.is_file(), f"Missing trained teacher checkpoint: {ckpt_p}"
    t0 = time.time()
    ft_mode = str(spec["ft_mode"])
    hf_name = str(spec["hf_name"])
    arch_type = str(spec["arch_type"])
    use_tc = bool(spec.get("trust_remote_code", False))
    lora_r = 48 if key == "sensenova_loop_9b" else int(spec.get("lora_r", 32))
    lora_alpha = 96 if key == "sensenova_loop_9b" else int(spec.get("lora_alpha", 64))
    eff_dtype = "auto" if spec.get("preserve_auto_dtype") else (amp_dtype if device.type == "cuda" else None)

    tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=use_tc)
    if arch_type == "causal_lm" and getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.unk_token_id
    prefix_ids = _get_cached_prefix_ids(tokenizer, arch_type)

    model = UniversalDualAxisSuperTeacherV140(
        hf_name,
        arch_type=arch_type,
        ft_mode=ft_mode,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        dropout=0.05,
        load_dtype=eff_dtype,
        trust_remote_code=use_tc,
        smoke_tiny=False,
    ).to(device)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(ck["trainable_state_dict"])
    if ft_mode == "lora":
        model.merge_lora_inplace()
    model.eval()

    inf_tok, inf_bs = _infer_budget(key, device)
    m_ai, m_pr = _fast_predict_dual_async(
        model, tokenizer, mined_texts, device, max_len, head_len, amp_dtype, prefix_ids,
        max_tokens=inf_tok, max_bs=inf_bs, log_tag=f"Mined-{key}",
    )
    np.savez_compressed(npz_p, mined_ai=m_ai, mined_pr=m_pr)
    print(f"[v1.8.1-Committee {key} DONE] {len(mined_texts):,} rows in {time.time()-t0:.1f}s -> {npz_p.name}", flush=True)

    del model, tokenizer, ck
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if evict_hf_cache:
        cdir = _hf_cache_dir_for(hf_name)
        if cdir.is_dir():
            shutil.rmtree(cdir, ignore_errors=True)
            print(f"[v1.8.1-Committee] Evicted HF cache {cdir.name} to keep Colab disk headroom", flush=True)
    return m_ai, m_pr


def main() -> None:
    ap = argparse.ArgumentParser(description="Score v1.8.1 Mined Real Bili Candidates with 12-Teacher Super-Committee & Audit Existing Pool")
    ap.add_argument("--master-train-pool", type=Path, required=True)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--mined-candidates", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Dir containing v180_st_<tk>_best.pt & v180_scores_<tk>.npz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teachers", type=str, default=",".join(ALL_12_TEACHERS))
    ap.add_argument("--min-votes", type=int, default=10, help="Supermajority teacher vote threshold (default 10/12)")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--head-len", type=int, default=256)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--evict-hf-cache", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t0 = time.time()
    teacher_keys = [k.strip() for k in args.teachers.split(",") if k.strip()]
    K = len(teacher_keys)
    min_votes = min(K, max(int(args.min_votes), int(np.ceil(0.80 * K))))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mined_cache_dir = args.ckpt_dir / "mined_v181"
    mined_cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    with gzip.open(args.master_train_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for l in f if l.strip()]
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for l in f if l.strip()]
    with gzip.open(args.mined_candidates, "rt", encoding="utf-8") as f:
        mined_rows = [json.loads(l) for l in f if l.strip()]

    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]
    mined_texts = [r["text"] for r in mined_rows]

    print(
        f"[v1.8.1-Committee] K={K} teachers | min_votes={min_votes}/{K} | "
        f"existing_pool={len(pool_rows):,} | mined_candidates={len(mined_rows):,}",
        flush=True,
    )

    # 1a. Pre-score mined candidates: prioritize already-warm HF caches (e.g. gemma4_31b) first to save disk & time!
    score_order = sorted(
        teacher_keys,
        key=lambda tk: (0 if _hf_cache_dir_for(str(SUPERTEACHER_BACKBONES_V140[tk]["hf_name"])).is_dir() else 1, teacher_keys.index(tk)),
    )
    mined_raw_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tk in score_order:
        mined_raw_map[tk] = _score_mined_with_teacher(
            tk, SUPERTEACHER_BACKBONES_V140[tk], mined_texts, args.ckpt_dir, mined_cache_dir,
            device, amp_dtype, max_len=args.max_len, head_len=args.head_len,
            resume=args.resume, evict_hf_cache=args.evict_hf_cache,
        )

    # 1b. Load existing 12-teacher .npz scores for cal_fit, cal_cert, pool_rows in canonical teacher_keys order
    fit_ai_l, cert_ai_l, pool_ai_l, mined_ai_l = [], [], [], []
    fit_pr_l, cert_pr_l, pool_pr_l, mined_pr_l = [], [], [], []
    temps_ai, temps_pr = {}, {}
    h7_u1 = np.zeros((len(pool_rows),), dtype=np.float32)
    h7_u2 = np.zeros((len(pool_rows),), dtype=np.float32)
    h7_dt = np.zeros((len(pool_rows),), dtype=np.float32)

    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_fit], dtype=np.int32)
    y_cert_ai = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert], dtype=np.int32)
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_fit], dtype=np.int32)
    pr_cert_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in cal_cert], dtype=np.int32)

    for tk in teacher_keys:
        npz_p = args.ckpt_dir / f"v180_scores_{tk}.npz"
        meta_p = args.ckpt_dir / f"v180_meta_{tk}.json"
        assert npz_p.is_file(), f"Missing teacher npz: {npz_p}"
        with np.load(npz_p) as z:
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            ta = max(0.35, float(meta.get("temp_ai", fit_scalar_temperature_v140(z["fit_ai"], y_fit_ai))))
            tp = max(0.35, float(meta.get("temp_pr", 1.5)))
            temps_ai[tk], temps_pr[tk] = ta, tp

            fit_ai_l.append(z["fit_ai"].astype(np.float64) / ta)
            cert_ai_l.append(z["cert_ai"].astype(np.float64) / ta)
            pool_ai_l.append(z["pool_ai"].astype(np.float64) / ta)
            fit_pr_l.append(z["fit_pr"].astype(np.float64) / tp)
            cert_pr_l.append(z["cert_pr"].astype(np.float64) / tp)
            pool_pr_l.append(z["pool_pr"].astype(np.float64) / tp)
            if tk == "sensenova_loop_9b" and "h7_delta_t" in z:
                h7_u1, h7_u2, h7_dt = z["h7_u1"].copy(), z["h7_u2"].copy(), z["h7_delta_t"].copy()

        m_ai_raw, m_pr_raw = mined_raw_map[tk]
        mined_ai_l.append(m_ai_raw.astype(np.float64) / ta)
        mined_pr_l.append(m_pr_raw.astype(np.float64) / tp)

    Z_fit_ai = np.column_stack(fit_ai_l)
    Z_cert_ai = np.column_stack(cert_ai_l)
    Z_pool_ai = np.column_stack(pool_ai_l)
    Z_mined_ai = np.column_stack(mined_ai_l)

    Z_fit_pr = np.column_stack(fit_pr_l)
    Z_cert_pr = np.column_stack(cert_pr_l)
    Z_pool_pr = np.column_stack(pool_pr_l)
    Z_mined_pr = np.column_stack(mined_pr_l)

    # 2. Fit 12-Teacher Video-Grouped 5-Fold OOF Fusion on cal_fit & verify on cal_cert!
    fus_ai = _fit_multiteacher_fusion(teacher_keys, Z_fit_ai, y_fit_ai, cal_fit, axis="ai")
    fus_pr = _fit_multiteacher_fusion(teacher_keys, Z_fit_pr, y_fit_pr, cal_fit, axis="promo", valid_mask=pr_fit_m)

    ze_cert_ai = _apply_fusion(Z_cert_ai, cal_cert, fus_ai)
    ze_cert_pr = _apply_fusion(Z_cert_pr, cal_cert, fus_pr)
    ze_pool_ai = _apply_fusion(Z_pool_ai, pool_rows, fus_ai)
    ze_pool_pr = _apply_fusion(Z_pool_pr, pool_rows, fus_pr)
    ze_mined_ai = _apply_fusion(Z_mined_ai, mined_rows, fus_ai)
    ze_mined_pr = _apply_fusion(Z_mined_pr, mined_rows, fus_pr)

    pool_dis = np.std(Z_pool_ai, axis=1)
    mined_dis = np.std(Z_mined_ai, axis=1)
    cert_ai_ev = _eval_vec(y_cert_ai, ze_cert_ai)
    cert_pr_ev = _eval_vec(y_cert_pr[pr_cert_m], ze_cert_pr[pr_cert_m]) if (pr_cert_m.any() and y_cert_pr[pr_cert_m].sum() >= 2) else {}
    per_teacher_cert_ai = {tk: _eval_vec(y_cert_ai, Z_cert_ai[:, i]) for i, tk in enumerate(teacher_keys)}
    print(
        f"[v1.8.1-12T Fusion] mode={fus_ai['mode']} | cal_cert AI={cert_ai_ev} | Promo={cert_pr_ev} | "
        f"weights={ {tk: round(float(w), 4) for tk, w in zip(teacher_keys, fus_ai['weights'])} }",
        flush=True,
    )

    # 3. Supermajority 12-Teacher Grading + Existing Pool Relabel Audit -> Unified v1.8.1 Pool!
    P_pool_ai = expit(np.clip(Z_pool_ai, -20.0, 20.0))
    P_mined_ai = expit(np.clip(Z_mined_ai, -20.0, 20.0))
    votes_pool_ai = (P_pool_ai >= 0.75).sum(axis=1)
    votes_mined_ai = (P_mined_ai >= 0.70).sum(axis=1)
    votes_mined_hu = (P_mined_ai <= 0.20).sum(axis=1)

    audit = Counter()
    out_pool = args.out_dir / "v181_superteacher_12t_mined_pool.jsonl.gz"
    idx_9b = teacher_keys.index("sensenova_loop_9b") if "sensenova_loop_9b" in teacher_keys else 0
    idx_sec = teacher_keys.index("inkling2_mini") if "inkling2_mini" in teacher_keys else min(1, K - 1)

    with gzip.open(out_pool, "wt", encoding="utf-8", compresslevel=2) as gf:
        # A. Existing 441.8K pool with Zero-Cost 12-Teacher Relabel Audit on noisy T1 humans!
        for i, r in enumerate(pool_rows):
            rec = dict(r)
            ya = float(rec.get("y_ai", 0.0))
            orig = str(rec.get("origin_type", "")).lower()
            tier = str(rec.get("tier", "T1"))
            v_ai = int(votes_pool_ai[i])
            z_e = float(ze_pool_ai[i])
            dis = float(pool_dis[i])

            if orig == "real_bili" and tier != "T0_DIAMOND_GOLD" and ya <= 0.10:
                if v_ai >= min_votes and z_e >= 2.2 and dis <= 1.25:
                    rec["y_ai"] = 1.0
                    rec["tier"] = "T0_DIAMOND_GOLD"
                    rec["eff_ai_source"] = "v181_relabel12_real_ai"
                    rec["trust_weight"] = 1.0
                    audit["existing_T1_promoted_to_real_ai"] += 1
                elif v_ai >= max(4, K // 2) and z_e >= 0.5:
                    rec["y_ai"] = round(float(expit(np.clip(z_e, -12.0, 12.0))), 4)
                    rec["hard_w"] = 0.0
                    audit["existing_T1_softened_ambiguous"] += 1
                else:
                    audit["existing_kept"] += 1
            else:
                audit["existing_kept"] += 1

            rec.update({
                "t_ai_9b": round(float(Z_pool_ai[i, idx_9b]), 4),
                "t_pr_9b": round(float(Z_pool_pr[i, idx_9b]), 4),
                "t_ai_ink": round(float(Z_pool_ai[i, idx_sec]), 4),
                "t_pr_ink": round(float(Z_pool_pr[i, idx_sec]), 4),
                "t_ai_ens": round(z_e, 4),
                "t_pr_ens": round(float(ze_pool_pr[i]), 4),
                "h7_u1": round(float(h7_u1[i]), 4),
                "h7_u2": round(float(h7_u2[i]), 4),
                "h7_delta_t": round(float(h7_dt[i]), 4),
                "teacher_disagree": round(dis, 4),
                "committee_votes_ai": v_ai,
            })
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # B. Newly mined ~36K real Bilibili comments graded 100% by 12-Teacher Super-Committee!
        for i, r in enumerate(mined_rows):
            rec = dict(r)
            v_ai = int(votes_mined_ai[i])
            v_hu = int(votes_mined_hu[i])
            z_e = float(ze_mined_ai[i])
            dis = float(mined_dis[i])

            if v_ai >= min_votes and z_e >= 1.8 and dis <= 1.4:
                rec["y_ai"] = 1.0
                rec["has_ai"] = 1.0
                rec["tier"] = "T0_DIAMOND_GOLD"
                rec["eff_ai_source"] = "v181_committee12_real_ai"
                rec["trust_weight"] = 1.0
                rec["hard_w"] = 1.0
                audit["mined_promoted_T0_real_ai"] += 1
            elif v_hu >= min_votes and z_e <= -1.8 and dis <= 1.4:
                rec["y_ai"] = 0.0
                rec["has_ai"] = 1.0
                rec["tier"] = "T0_DIAMOND_GOLD"
                rec["eff_ai_source"] = "v181_committee12_hard_human"
                rec["trust_weight"] = 1.0
                rec["hard_w"] = 1.0
                audit["mined_promoted_T0_hard_human"] += 1
            else:
                # Ambiguous / mid-band -> strictly soft-KD-only (ZERO noisy hard label!)
                rec["y_ai"] = round(float(expit(np.clip(z_e, -12.0, 12.0))), 4)
                rec["has_ai"] = 1.0
                rec["tier"] = "T2_SOFT_COMMITTEE12"
                rec["eff_ai_source"] = "v181_committee12_soft_only"
                rec["trust_weight"] = 0.85
                rec["hard_w"] = 0.0
                audit["mined_soft_kd_only"] += 1

            rec.update({
                "t_ai_9b": round(float(Z_mined_ai[i, idx_9b]), 4),
                "t_pr_9b": round(float(Z_mined_pr[i, idx_9b]), 4),
                "t_ai_ink": round(float(Z_mined_ai[i, idx_sec]), 4),
                "t_pr_ink": round(float(Z_mined_pr[i, idx_sec]), 4),
                "t_ai_ens": round(z_e, 4),
                "t_pr_ens": round(float(ze_mined_pr[i]), 4),
                "h7_u1": 0.0,
                "h7_u2": 0.0,
                "h7_delta_t": 0.0,
                "teacher_disagree": round(dis, 4),
                "committee_votes_ai": v_ai,
            })
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rep = {
        "teachers": teacher_keys,
        "min_votes": min_votes,
        "cal_cert_ai": cert_ai_ev,
        "cal_cert_pr": cert_pr_ev,
        "per_teacher_cal_cert_ai": per_teacher_cert_ai,
        "fusion_ai": {
            "mode": fus_ai["mode"],
            "oof_score": fus_ai["oof_score"],
            "weights": {tk: round(float(w), 4) for tk, w in zip(teacher_keys, fus_ai["weights"])},
        },
        "audit_counts": dict(audit),
        "total_out_rows": len(pool_rows) + len(mined_rows),
        "out_pool": str(out_pool),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "metrics-v1.8.1-committee12-mining.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== v1.8.1 12-TEACHER COMMITTEE MINING & AUDIT COMPLETE ===", flush=True)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
