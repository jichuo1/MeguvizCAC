# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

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
import hashlib
import json
import os
import shutil
import subprocess
import sys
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
from .v150_heaven_loop import canonicalize_zero_pii_v150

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

OPTIONAL_EXTRA_TEACHERS = ("seed_oss_36b", "qwen38_27b", "qwen36_35b_a3b")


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
    if key == "seed_oss_36b":
        return (8192, 64) if is_80g_tier else (20480, 160)
    if key == "qwen36_35b_a3b":
        return (12288, 96) if is_80g_tier else (28672, 224)
    if key == "qwen38_27b":
        return (20480, 160) if is_80g_tier else (32768, 256)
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
        # Newer huggingface_hub stores shared blobs/xet outside models--*; evict to prevent 230GB Colab disk full!
        for extra_d in (cdir.parent / "blobs", cdir.parent.parent / "xet"):
            if extra_d.is_dir():
                shutil.rmtree(extra_d, ignore_errors=True)
    return m_ai, m_pr


OJINJIN_V15_REPO_URL = "https://github.com/LiJiaHua1024/OjinjinNet.git"
OJINJIN_V15_PRO_ZIP_URL = "https://github.com/LiJiaHua1024/OjinjinNet/releases/download/v1.5.0/ojinjinnet-pro-int8-v1.5.0.zip"
AUX_SHORT_MAX_CHARS = 115


def _short_length_gate(cleans: list[str], center: float = 55.0, scale: float = 12.0, max_chars: int = AUX_SHORT_MAX_CHARS) -> np.ndarray:
    """Smooth short-comment gate g(L) in [0, 1]; exact 0.0 above max_chars so 12 LLMs hold 100% long-text sovereignty."""
    lens = np.array([len(c) for c in cleans], dtype=np.float64)
    g = expit((float(center) - lens) / max(1.0, float(scale)))
    g[lens > int(max_chars)] = 0.0
    return g


def _canonical_cleans(rows: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for r in rows:
        cl = r.get("clean")
        if isinstance(cl, str) and cl:
            out.append(cl)
        else:
            c2, _ = canonicalize_zero_pii_v150(str(r.get("text", "")))
            out.append(c2)
    return out


def _eval_split_regimes(y: np.ndarray, s: np.ndarray, cleans: list[str]) -> dict[str, Any]:
    lens = np.array([len(c) for c in cleans], dtype=np.int32)
    m_sh = lens < 50
    m_ml = lens >= 50
    res: dict[str, Any] = {"all": _eval_vec(y, s)}
    if m_sh.any() and int(y[m_sh].sum()) >= 2:
        res["short_lt50"] = _eval_vec(y[m_sh], s[m_sh])
    if m_ml.any() and int(y[m_ml].sum()) >= 2:
        res["medlong_ge50"] = _eval_vec(y[m_ml], s[m_ml])
    return res


def _ensure_ojinjin_v15_pro(oj_dir: Path) -> Path:
    """Ensure Apache-2.0 OjinjinNet v1.5.0 Pro ONNX (GitHub Release ZIP) + pure-numpy inference code is present."""
    import urllib.request
    import zipfile

    pro_dir = oj_dir / "models" / "pro"
    model_onnx = pro_dir / "model_int8.onnx"
    src_dir = oj_dir / "src" / "ojinjinnet"
    if not src_dir.is_dir():
        oj_dir.parent.mkdir(parents=True, exist_ok=True)
        if oj_dir.exists():
            shutil.rmtree(oj_dir, ignore_errors=True)
        print(f"[v1.8.1-Aux13] Shallow-cloning Apache-2.0 OjinjinNet v1.5.0 code -> {oj_dir}", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", OJINJIN_V15_REPO_URL, str(oj_dir)],
            check=True,
        )
    if not model_onnx.is_file():
        pro_dir.mkdir(parents=True, exist_ok=True)
        zip_p = oj_dir / "ojinjinnet-pro-int8-v1.5.0.zip"
        print(f"[v1.8.1-Aux13] Downloading OjinjinNet-Pro v1.5.0 ONNX Release ZIP -> {zip_p}", flush=True)
        urllib.request.urlretrieve(OJINJIN_V15_PRO_ZIP_URL, str(zip_p))
        with zipfile.ZipFile(zip_p, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if fname:
                    (pro_dir / fname).write_bytes(zf.read(member))
        zip_p.unlink(missing_ok=True)
    assert model_onnx.is_file(), f"Missing OjinjinNet v1.5.0 Pro ONNX: {model_onnx}"
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("[v1.8.1-Aux13] Installing onnxruntime for OjinjinNet v1.5.0 Pro CPU inference...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime>=1.19.0"], check=True)
    return oj_dir


def _score_ojinjin_active(clf: Any, cleans: list[str], tag: str, max_chars: int = AUX_SHORT_MAX_CHARS, chunk: int = 8192) -> np.ndarray:
    """Score ONLY short/medium-short rows (len<=max_chars) using Zero-PII cleaned text; long rows stay 0.0 (gate==0)."""
    n = len(cleans)
    out = np.zeros((n,), dtype=np.float32)
    idx = [i for i, c in enumerate(cleans) if len(c) <= int(max_chars)]
    if not idx:
        return out
    t0 = time.time()
    done = 0
    for st in range(0, len(idx), chunk):
        sub_idx = idx[st : st + chunk]
        sub_txt = [cleans[i] for i in sub_idx]
        logits = clf.predict_logits(sub_txt, batch_size=128, bucketed=True, parallel_buckets=True)
        out[sub_idx] = np.asarray(logits, dtype=np.float32)
        done += len(sub_idx)
        if done % 32768 < chunk or done >= len(idx):
            rate = done / max(1e-3, time.time() - t0)
            eta = (len(idx) - done) / max(1e-3, rate) / 60.0
            print(f"  [Aux13-Oj15Pro {tag}] {done:,}/{len(idx):,} (of {n:,}) | {rate:.0f} rows/s | ETA={eta:.1f}m", flush=True)
    return out


def _score_aux_ojinjin_v150_pro(
    fit_cleans: list[str],
    cert_cleans: list[str],
    pool_cleans: list[str],
    mined_cleans: list[str],
    mined_cache_dir: Path,
    oj_dir: Path,
    resume: bool = True,
) -> dict[str, np.ndarray]:
    """Score all 4 splits with Apache-2.0 OjinjinNet v1.5.0 Pro (Zero-PII C1===0.0, short-only, Drive-cached)."""
    npz_p = mined_cache_dir / "v181_aux_ojinjin_v150_pro.npz"
    if resume and npz_p.is_file():
        with np.load(npz_p) as z:
            if (
                len(z["fit_ai"]) == len(fit_cleans)
                and len(z["cert_ai"]) == len(cert_cleans)
                and len(z["pool_ai"]) == len(pool_cleans)
                and len(z["mined_ai"]) == len(mined_cleans)
            ):
                print(f"[v1.8.1-Aux13 RESUME HIT] Loaded cached OjinjinNet v1.5.0 Pro scores from {npz_p.name}", flush=True)
                return {k: z[k].astype(np.float32).copy() for k in ("fit_ai", "cert_ai", "pool_ai", "mined_ai")}

    t0 = time.time()
    oj_root = _ensure_ojinjin_v15_pro(oj_dir)
    src_str = str(oj_root / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from ojinjinnet import OjinjinClassifier  # noqa: E402

    n_thr = min(8, max(2, (os.cpu_count() or 4) // 2))
    clf = OjinjinClassifier(oj_root / "models" / "pro", num_threads=n_thr, parallel_buckets=True)
    try:
        # Strict C1 Zero-PII runtime proof on canonicalized inputs
        body = "这条短评用于验证辅助教师零PII不变性。"
        ca, _ = canonicalize_zero_pii_v150(f"回复 @短名 : {body}")
        cb, _ = canonicalize_zero_pii_v150(f"回复 @{'超长测试用户名' * 30} : {body}")
        c1_pair = clf.predict_logits([ca, cb], batch_size=2, bucketed=False)
        c1_diff = float(abs(float(c1_pair[0]) - float(c1_pair[1])))
        assert c1_diff == 0.0, f"Aux13 OjinjinNet v1.5.0 Pro failed C1 Zero-PII check: diff={c1_diff}"

        res = {
            "fit_ai": _score_ojinjin_active(clf, fit_cleans, "cal_fit"),
            "cert_ai": _score_ojinjin_active(clf, cert_cleans, "cal_cert"),
            "pool_ai": _score_ojinjin_active(clf, pool_cleans, "pool"),
            "mined_ai": _score_ojinjin_active(clf, mined_cleans, "mined"),
        }
    finally:
        clf.close()

    np.savez_compressed(npz_p, **res)
    print(f"[v1.8.1-Aux13 DONE] OjinjinNet v1.5.0 Pro (C1=0.0) finished in {time.time()-t0:.1f}s -> {npz_p.name}", flush=True)
    return res


def _fit_short_aux_oof_blend(
    ze_fit_12t: np.ndarray,
    oj_fit_raw: np.ndarray,
    y_fit: np.ndarray,
    cal_fit: list[dict[str, Any]],
    fit_cleans: list[str],
    max_alpha: float = 0.25,
) -> dict[str, Any]:
    """Video-grouped 5-fold OOF selector for length-gated short-comment Aux13 blend (with zero-regression guard!)."""
    g_fit = _short_length_gate(fit_cleans)
    lens = np.array([len(c) for c in fit_cleans], dtype=np.int32)
    m_act = lens <= AUX_SHORT_MAX_CHARS
    m_sh = lens < 50
    m_ml = lens >= 50

    folds = np.zeros((len(cal_fit),), dtype=np.int32)
    for i, r in enumerate(cal_fit):
        key = str(r.get("video_id") or r.get("sha16") or i)
        folds[i] = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16) % 5

    # Out-of-fold temperature calibration for OjinjinNet v1.5.0 Pro on active short/med-short rows
    z_oj_oof = np.zeros_like(ze_fit_12t, dtype=np.float64)
    for fd in range(5):
        tr = (folds != fd) & m_act
        va = (folds == fd) & m_act
        if not va.any():
            continue
        if tr.any() and int(y_fit[tr].sum()) >= 4 and int((1 - y_fit[tr]).sum()) >= 4:
            t_fd = max(0.35, float(fit_scalar_temperature_v140(oj_fit_raw[tr], y_fit[tr])))
        else:
            t_fd = 1.0
        z_oj_oof[va] = oj_fit_raw[va].astype(np.float64) / t_fd

    t_full = (
        max(0.35, float(fit_scalar_temperature_v140(oj_fit_raw[m_act], y_fit[m_act])))
        if (m_act.any() and int(y_fit[m_act].sum()) >= 4 and int((1 - y_fit[m_act]).sum()) >= 4)
        else 1.0
    )

    def _comp_obj(s: np.ndarray) -> tuple[float, float, float]:
        ev_all = _eval_vec(y_fit, s)
        sel_all = 0.45 * ev_all["pr"] + 0.35 * ev_all["r95"] + 0.20 * ev_all["r99"]
        if m_sh.any() and int(y_fit[m_sh].sum()) >= 2:
            ev_sh = _eval_vec(y_fit[m_sh], s[m_sh])
            sel_sh = 0.50 * ev_sh["pr"] + 0.30 * ev_sh["r95"] + 0.20 * ev_sh["r99"]
        else:
            sel_sh = sel_all
        ml_pr = _eval_vec(y_fit[m_ml], s[m_ml])["pr"] if (m_ml.any() and int(y_fit[m_ml].sum()) >= 2) else ev_all["pr"]
        return float(0.55 * sel_sh + 0.45 * sel_all), float(sel_sh), float(ml_pr)

    base_obj, base_sh, base_ml_pr = _comp_obj(ze_fit_12t)
    best_alpha, best_obj, best_sh = 0.0, base_obj, base_sh
    grid = [a for a in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25) if a <= float(max_alpha) + 1e-9]
    grid_log: dict[str, dict[str, float]] = {}

    for alpha in grid:
        w = alpha * g_fit
        s_cand = (1.0 - w) * ze_fit_12t + w * z_oj_oof
        obj, sh_sc, ml_pr = _comp_obj(s_cand)
        grid_log[f"{alpha:.2f}"] = {"obj": round(obj, 5), "short_sel": round(sh_sc, 5), "ml_pr": round(ml_pr, 5)}
        if alpha > 0.0 and ml_pr >= base_ml_pr - 0.0005 and obj >= best_obj + 0.0005:
            best_alpha, best_obj, best_sh = float(alpha), obj, sh_sc

    return {
        "alpha_short": round(best_alpha, 4),
        "temp_oj": round(t_full, 4),
        "oof_base_obj": round(base_obj, 5),
        "oof_best_obj": round(best_obj, 5),
        "oof_gain": round(best_obj - base_obj, 5),
        "oof_base_short_sel": round(base_sh, 5),
        "oof_best_short_sel": round(best_sh, 5),
        "grid": grid_log,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score v1.8.1 Mined Real Bili Candidates with 12-Teacher Super-Committee & Aux Short Teacher")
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
    ap.add_argument("--aux-short-teacher", type=str, default="ojinjin_v150_pro", choices=["ojinjin_v150_pro", "none"])
    ap.add_argument("--aux-short-max-alpha", type=float, default=0.25, help="Hard sovereignty cap for Aux13 on short comments (12T keeps >=75%)")
    ap.add_argument("--ojinjin-v15-dir", type=Path, default=Path("/tmp/OjinjinNet_v15"))
    args = ap.parse_args()

    t0 = time.time()
    raw_t = args.teachers.strip()
    teacher_keys = list(ALL_12_TEACHERS) if raw_t.lower() == "auto" else [k.strip() for k in raw_t.split(",") if k.strip()]
    if raw_t.lower() == "auto" or tuple(teacher_keys) == ALL_12_TEACHERS:
        for extra_tk in OPTIONAL_EXTRA_TEACHERS:
            if (
                extra_tk not in teacher_keys
                and (args.ckpt_dir / f"v180_scores_{extra_tk}.npz").is_file()
                and (args.ckpt_dir / f"v180_st_{extra_tk}_best.pt").is_file()
            ):
                teacher_keys.append(extra_tk)
                print(f"[v1.8.1-Committee] Auto-detected extra completed teacher on Drive: {extra_tk} -> K={len(teacher_keys)}!", flush=True)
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

    ze_fit_ai_12t = _apply_fusion(Z_fit_ai, cal_fit, fus_ai)
    ze_cert_ai_12t = _apply_fusion(Z_cert_ai, cal_cert, fus_ai)
    ze_cert_pr = _apply_fusion(Z_cert_pr, cal_cert, fus_pr)
    ze_pool_ai_12t = _apply_fusion(Z_pool_ai, pool_rows, fus_ai)
    ze_pool_pr = _apply_fusion(Z_pool_pr, pool_rows, fus_pr)
    ze_mined_ai_12t = _apply_fusion(Z_mined_ai, mined_rows, fus_ai)
    ze_mined_pr = _apply_fusion(Z_mined_pr, mined_rows, fus_pr)

    pool_dis_12t = np.std(Z_pool_ai, axis=1)
    mined_dis_12t = np.std(Z_mined_ai, axis=1)
    fit_cleans = _canonical_cleans(cal_fit)
    cert_cleans = _canonical_cleans(cal_cert)
    pool_cleans = _canonical_cleans(pool_rows)
    mined_cleans = _canonical_cleans(mined_rows)

    cert_ai_12t_reg = _eval_split_regimes(y_cert_ai, ze_cert_ai_12t, cert_cleans)
    cert_pr_ev = _eval_vec(y_cert_pr[pr_cert_m], ze_cert_pr[pr_cert_m]) if (pr_cert_m.any() and y_cert_pr[pr_cert_m].sum() >= 2) else {}
    per_teacher_cert_ai = {tk: _eval_vec(y_cert_ai, Z_cert_ai[:, i]) for i, tk in enumerate(teacher_keys)}
    print(
        f"[v1.8.1-12T Fusion] mode={fus_ai['mode']} | cal_cert AI(12T)={cert_ai_12t_reg} | Promo={cert_pr_ev} | "
        f"weights={ {tk: round(float(w), 4) for tk, w in zip(teacher_keys, fus_ai['weights'])} }",
        flush=True,
    )

    # 2b. Optional Auxiliary Short-Comment Teacher #13 (Apache-2.0 OjinjinNet v1.5.0 Pro)
    #     Strictly Zero-PII (C1===0.0), smooth length-gated (<=55c boosted, >115c exact 0), OOF auto-gated,
    #     12-LLM sovereignty >=75% cap, soft-KD + short-disagree ONLY (T0 hard labels & Promo remain 100% pure 12T!).
    ze_cert_ai = ze_cert_ai_12t.copy()
    ze_pool_ai = ze_pool_ai_12t.copy()
    ze_mined_ai = ze_mined_ai_12t.copy()
    pool_dis = pool_dis_12t.copy()
    mined_dis = mined_dis_12t.copy()
    z_oj_pool = np.zeros((len(pool_rows),), dtype=np.float64)
    z_oj_mined = np.zeros((len(mined_rows),), dtype=np.float64)
    aux_info: dict[str, Any] = {"enabled": False, "teacher": args.aux_short_teacher}

    if args.aux_short_teacher == "ojinjin_v150_pro":
        oj_raw = _score_aux_ojinjin_v150_pro(
            fit_cleans, cert_cleans, pool_cleans, mined_cleans,
            mined_cache_dir, args.ojinjin_v15_dir, resume=args.resume,
        )
        aux_fit = _fit_short_aux_oof_blend(
            ze_fit_ai_12t, oj_raw["fit_ai"], y_fit_ai, cal_fit, fit_cleans,
            max_alpha=float(args.aux_short_max_alpha),
        )
        alpha_sh = float(aux_fit["alpha_short"])
        t_oj = float(aux_fit["temp_oj"])
        z_oj_cert = oj_raw["cert_ai"].astype(np.float64) / t_oj
        z_oj_pool = oj_raw["pool_ai"].astype(np.float64) / t_oj
        z_oj_mined = oj_raw["mined_ai"].astype(np.float64) / t_oj

        if alpha_sh > 0.0:
            g_cert = _short_length_gate(cert_cleans)
            g_pool = _short_length_gate(pool_cleans)
            g_mined = _short_length_gate(mined_cleans)
            ze_cert_ai = (1.0 - alpha_sh * g_cert) * ze_cert_ai_12t + (alpha_sh * g_cert) * z_oj_cert
            ze_pool_ai = (1.0 - alpha_sh * g_pool) * ze_pool_ai_12t + (alpha_sh * g_pool) * z_oj_pool
            ze_mined_ai = (1.0 - alpha_sh * g_mined) * ze_mined_ai_12t + (alpha_sh * g_mined) * z_oj_mined
            # Boost disagreement on tricky short comments where Aux13 strongly diverges from 12T
            pool_dis = np.where(g_pool >= 0.25, np.maximum(pool_dis_12t, 0.35 * g_pool * np.abs(ze_pool_ai_12t - z_oj_pool)), pool_dis_12t)
            mined_dis = np.where(g_mined >= 0.25, np.maximum(mined_dis_12t, 0.35 * g_mined * np.abs(ze_mined_ai_12t - z_oj_mined)), mined_dis_12t)

        cert_ai_aux_reg = _eval_split_regimes(y_cert_ai, ze_cert_ai, cert_cleans)
        aux_info = {
            "enabled": True,
            "activated": bool(alpha_sh > 0.0),
            "teacher": "ojinjin_v150_pro",
            "max_chars": AUX_SHORT_MAX_CHARS,
            "gate": "sigmoid((55-L)/12) for L<=115 else 0",
            **aux_fit,
            "cal_cert_ai_12t_plus_aux": cert_ai_aux_reg,
        }
        print(
            f"[v1.8.1-Aux13 Oj15Pro] activated={aux_info['activated']} alpha_short={alpha_sh:.2f} T_oj={t_oj:.3f} | "
            f"OOF_gain={aux_fit['oof_gain']:+.5f} | cal_cert AI(12T+Aux)={cert_ai_aux_reg}",
            flush=True,
        )

    cert_ai_ev = _eval_vec(y_cert_ai, ze_cert_ai)

    # 3. Supermajority 12-Teacher Grading + Existing Pool Relabel Audit -> Unified v1.8.1 Pool!
    #    IMPORTANT: Hard-label promotion (T0) uses STRICTLY PURE 12-Teacher votes & logits (zero external hard labels!);
    #    soft-KD target `t_ai_ens` uses length-gated 12T + Aux13 (when OOF-activated).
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
            z_12 = float(ze_pool_ai_12t[i])
            z_e = float(ze_pool_ai[i])
            dis_12 = float(pool_dis_12t[i])
            dis = float(pool_dis[i])

            if orig == "real_bili" and tier != "T0_DIAMOND_GOLD" and ya <= 0.10:
                if v_ai >= min_votes and z_12 >= 2.2 and dis_12 <= 1.25:
                    rec["y_ai"] = 1.0
                    rec["tier"] = "T0_DIAMOND_GOLD"
                    rec["eff_ai_source"] = "v181_relabel12_real_ai"
                    rec["trust_weight"] = 1.0
                    audit["existing_T1_promoted_to_real_ai"] += 1
                elif v_ai >= max(4, K // 2) and z_12 >= 0.5:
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
                "t_ai_12t": round(z_12, 4),
                "t_ai_oj15": round(float(z_oj_pool[i]), 4),
                "t_ai_ens": round(z_e, 4),
                "t_pr_ens": round(float(ze_pool_pr[i]), 4),
                "h7_u1": round(float(h7_u1[i]), 4),
                "h7_u2": round(float(h7_u2[i]), 4),
                "h7_delta_t": round(float(h7_dt[i]), 4),
                "teacher_disagree": round(dis, 4),
                "committee_votes_ai": v_ai,
            })
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # B. Newly mined real Bilibili comments graded 100% by 12-Teacher Super-Committee!
        for i, r in enumerate(mined_rows):
            rec = dict(r)
            v_ai = int(votes_mined_ai[i])
            v_hu = int(votes_mined_hu[i])
            z_12 = float(ze_mined_ai_12t[i])
            z_e = float(ze_mined_ai[i])
            dis_12 = float(mined_dis_12t[i])
            dis = float(mined_dis[i])

            if v_ai >= min_votes and z_12 >= 1.8 and dis_12 <= 1.4:
                rec["y_ai"] = 1.0
                rec["has_ai"] = 1.0
                rec["tier"] = "T0_DIAMOND_GOLD"
                rec["eff_ai_source"] = "v181_committee12_real_ai"
                rec["trust_weight"] = 1.0
                rec["hard_w"] = 1.0
                audit["mined_promoted_T0_real_ai"] += 1
            elif v_hu >= min_votes and z_12 <= -1.8 and dis_12 <= 1.4:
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
                "t_ai_12t": round(z_12, 4),
                "t_ai_oj15": round(float(z_oj_mined[i]), 4),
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
        "cal_cert_ai_12t_pure": cert_ai_12t_reg,
        "aux_short_teacher": aux_info,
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
