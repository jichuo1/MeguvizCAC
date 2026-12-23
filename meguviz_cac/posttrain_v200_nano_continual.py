# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.0+ Tier P0 & Tier P1: Zero-B300 Local Continual Post-Training & Dirty-Label Quarantine Engine.

Designed to run 100% locally on an RTX 4060 Ti 16 GB ($0 cloud cost, ~20s for P0 / ~5-8 min for P1)
whenever cleaner / higher-accuracy labeled waves arrive after the heavy B300 Prism foundation run:

  - Tier P0 (`--tier p0`, ~20s):
      Zero-gradient recalibration (`EBA-H` + AI/Promo temperatures + monotonic `Spline LUTs` + `M8 IUT`
      + `68B DS-TitanGuard` + `<= 5.00 MiB` repack + `28/28 CI`). 0% forgetting risk.

  - Tier P1 (`--tier p1`, ~5-8 min):
      Full anti-forgetting continual refinement starting strictly from FP16 Master (`*_fp16_master.pt`):
        1. Deterministic video-grouped 80/10/10 split (`train_new / cal_fit_new / cal_cert_new`) with
           strict zero-leakage exclusion against `cal_vidguard_40k`.
        2. Automated Old Dirty-Label Quarantine: exact hash/norm conflict kill PLUS fast GPU `64-d`
           Ultra-Manifold nearest-neighbor conflict scan (`cos >= 0.88` with opposite label -> quarantined!).
        3. 75/25 Anti-Forgetting Batch Mix (`25%` new clean gold with `2.5x` hard-error focus + pairwise
           ranking margin, `55%` quarantined-clean replay anchored by Function-Space Anchor-KL `0.7*base + 0.3*teacher`,
           `20%` short/multilingual/promo guard).
        4. Bottom-Frozen RTD Stem + LLRD + Tiered L2-SP Elastic Weight Tether (keeps weights in exact same
           loss basin!) + `M5` 0-ULP Prefix-Frozen `PNBR-R` (`T2..T4`) + targeted Light-QAT (`W4` alignment).
        5. 9-Point Same-Basin `MGVZ10`-Exact WiSE-FT Dual Non-Regression Auto-Ship-Gate:
           eliminates any `alpha` that degrades old `cal_cert` by `> --max-old-drop` (0.0020), maximizes
           `0.45 * old_cert + 0.55 * new_cert`, saves next-wave FP16 Master, exports `<= 5.00 MiB`, and
           enforces `28/28 CI PASS=True`!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ingest_v200_newdata import (
    _AI_KEYS,
    _PR_KEYS,
    _TEXT_KEYS,
    _VID_KEYS,
    _expand_paths,
    _extract_first,
    _extract_first_with_key,
    _is_eval_or_canary_row,
    _is_midband_or_non_verifiable,
    _iter_records,
    _norm_key,
    _parse_binary_label,
    _regime_tag,
)
from .train_v140_paradise_apex import _eval_bin, _make_adamw
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import (
    _collate_v180_cpu,
    _compute_6stratum_m7_y0_loss,
    _fit_titanguard_and_11split_placebo,
    _h2d_batch_v180,
    _precollate_eval_split_v180,
    predict_student_v180,
)
from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut
from .v122_apexnano import fit_output_shifted_promo_lut_v122, fit_smooth_ai_lut_v122
from .v130_xtreme_apex import AI_END_V130, set_v130_qat_mode
from .v140_paradise_apex import HEAD_LEN_V140, MAX_LEN_V140, R0_STRUCT_DIM_V140
from .v140_superteacher import fit_scalar_temperature_v140, text_sha16_v140
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .v160_stratosphere_loop import apply_crossview_late_fusion, fit_crossview_eba_h_fusion
from .v170_mesosphere_loop import SKETCH_R_V170, fit_iut_stratified_r0_policy_v170
from .v180_mesosphere_prime import (
    ARCH_PRESETS_V180,
    MeguvizV180CascadeEngine,
    MeguvizV180MesospherePrimeModel,
    apply_mgvz10_quant_roundtrip_inplace_v180,
    export_v180_bootable_and_onnx,
    run_v180_ci_gates,
)


def _sel_metric(y: np.ndarray, lg: np.ndarray) -> dict[str, float]:
    yi = np.asarray(y, dtype=np.int32)
    if len(yi) < 4 or yi.sum() == 0 or yi.sum() == len(yi):
        return {"sel_obj": 0.0, "pr": 0.0, "r95": 0.0, "r99": 0.0}
    m = _eval_bin(yi, np.asarray(lg, dtype=np.float64))
    sel = 0.50 * m["pr"] + 0.25 * m["r95"] + 0.25 * m["r99"]
    return {"sel_obj": round(float(sel), 5), "pr": m["pr"], "r95": m["r95"], "r99": m["r99"]}


def _load_new_gold_split(
    new_paths: list[Path],
    blocked_sha: set[str],
    blocked_norm: set[str],
    blocked_vid: set[str],
    smoke_test: bool = False,
    midband_out: tuple[set[str], set[str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Deterministic video-grouped 80% train / 10% cal_fit / 10% cal_cert split strictly excluding cal_vidguard."""
    files = _expand_paths(new_paths)
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    rows: list[dict[str, Any]] = []
    stats = {"read": 0, "blocked_leak": 0, "dedup": 0, "skipped_invalid": 0, "midband_quarantined": 0, "kept": 0}

    for fp in files:
        for r in _iter_records(fp):
            stats["read"] += 1
            if _is_eval_or_canary_row(r):
                stats["blocked_leak"] += 1
                continue
            txt = str(_extract_first(r, _TEXT_KEYS) or "").strip()
            if len(txt) < 2:
                stats["skipped_invalid"] += 1
                continue
            cl = canonicalize_zero_pii_v150(txt)[0]
            if len(cl) < 2:
                stats["skipped_invalid"] += 1
                continue
            sh = text_sha16_v140(cl)
            nk = _norm_key(cl)
            vid = str(_extract_first(r, _VID_KEYS) or "").strip()
            if sh in blocked_sha or nk in blocked_norm or (vid and vid in blocked_vid):
                stats["blocked_leak"] += 1
                continue
            if sh in seen_sha or nk in seen_norm:
                stats["dedup"] += 1
                continue
            ya_raw, ya_k = _extract_first_with_key(r, _AI_KEYS)
            yp_raw, yp_k = _extract_first_with_key(r, _PR_KEYS)
            ya = _parse_binary_label(ya_raw, ya_k)
            yp = _parse_binary_label(yp_raw, yp_k)
            if ya is None and yp is None:
                stats["skipped_invalid"] += 1
                continue
            if _is_midband_or_non_verifiable(r, ya):
                stats["midband_quarantined"] += 1
                if midband_out is not None:
                    midband_out[0].add(sh)
                    midband_out[1].add(nk)
                continue
            seen_sha.add(sh)
            seen_norm.add(nk)
            rows.append({
                "text": cl,
                "sha16": sh,
                "norm": nk,
                "video_id": vid,
                "y_ai": ya if ya is not None else 0.0,
                "has_ai": 1.0 if ya is not None else 0.0,
                "y_pr": yp if yp is not None else 0.0,
                "has_pr": 1.0 if yp is not None else 0.0,
                "hard_w": 1.0,
                "has_teacher": 0.0,
                "kd_w": 1.0,
                "trust_neg": 1.0 if (ya is not None and ya <= 0.20) else 0.0,
                "regime": _regime_tag(cl),
                "era5": int(r.get("era5", -1)),
                "sub4": int(r.get("sub4", -1)),
            })
            stats["kept"] += 1
            if smoke_test and len(rows) >= 120:
                break

    train_new, fit_new, cert_new = [], [], []
    for r in rows:
        gk = r["video_id"] if r["video_id"] else r["sha16"]
        b = int(hashlib.sha256(gk.encode("utf-8")).hexdigest()[:8], 16) % 10
        if b == 8:
            fit_new.append(r)
        elif b == 9:
            cert_new.append(r)
        else:
            train_new.append(r)

    # Guarantee small datasets still have both classes in cert_new/fit_new if possible
    if len(rows) >= 20 and (len(cert_new) < 6 or len(fit_new) < 6):
        rng_s = random.Random(20262010)
        pos = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] >= 0.5]
        neg = [r for r in rows if r["has_ai"] > 0.5 and r["y_ai"] < 0.5]
        oth = [r for r in rows if r["has_ai"] <= 0.5]
        rng_s.shuffle(pos); rng_s.shuffle(neg); rng_s.shuffle(oth)
        n_pc, n_pf = max(1, len(pos) // 10), max(1, len(pos) // 10)
        n_nc, n_nf = max(1, len(neg) // 10), max(1, len(neg) // 10)
        cert_new = pos[:n_pc] + neg[:n_nc]
        fit_new = pos[n_pc : n_pc + n_pf] + neg[n_nc : n_nc + n_nf]
        train_new = pos[n_pc + n_pf :] + neg[n_nc + n_nf :] + oth

    return train_new, fit_new, cert_new, stats


@torch.no_grad()
def _extract_nano_emb_ai(
    model: MeguvizV180MesospherePrimeModel,
    fcache: _StrictGroupOOFFeatureCacheV170,
    texts: list[str],
    device: torch.device,
    batch_size: int = 256,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> np.ndarray:
    model.eval()
    n = len(texts)
    if n == 0:
        return np.zeros((0, AI_END_V130), dtype=np.float32)
    out = np.zeros((n, AI_END_V130), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        bk = _h2d_batch_v180(
            _collate_v180_cpu([{"text": texts[i]} for i in idxs], fcache, include_meta=False, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops),
            device,
        )
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            res = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=1,
            )
        e = F.normalize(res["emb_ai"].float(), p=2, dim=-1, eps=1e-6).cpu().numpy()
        out[idxs] = e
    return out


@torch.no_grad()
def _quarantine_conflicting_replay(
    replay_rows: list[dict[str, Any]],
    train_new: list[dict[str, Any]],
    model: MeguvizV180MesospherePrimeModel,
    fcache: _StrictGroupOOFFeatureCacheV170,
    device: torch.device,
    replay_emb64_path: Path | None = None,
    cos_thresh: float = 0.88,
    eval_bs: int = 256,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Quarantines old replay rows that collide by text OR by 64-d/160-d cosine >= cos_thresh with opposite-label new gold!"""
    if not replay_rows or not train_new:
        return replay_rows, {"exact_removed": 0, "semantic_quarantined": 0, "kept": len(replay_rows)}

    new_sha = {r["sha16"] for r in train_new}
    new_norm = {r["norm"] for r in train_new}

    # 1. Exact hash / normalized text removal (new clean gold takes 100% precedence!)
    surv: list[dict[str, Any]] = []
    exact_rm = 0
    for r in replay_rows:
        sh = r.get("sha16") or text_sha16_v140(r["text"])
        nk = _norm_key(r["text"])
        if sh in new_sha or nk in new_norm:
            exact_rm += 1
            continue
        surv.append(r)

    if not surv:
        return [], {"exact_removed": exact_rm, "semantic_quarantined": 0, "kept": 0}

    # 2. Semantic nearest-neighbor conflict quarantine (preferring B300 Stage-4 64-d manifold via fast ridge map!)
    new_ai_rows = [r for r in train_new if r["has_ai"] > 0.5]
    if not new_ai_rows:
        return surv, {"exact_removed": exact_rm, "semantic_quarantined": 0, "kept": len(surv)}

    new_y = np.array([float(r["y_ai"]) for r in new_ai_rows], dtype=np.float32)
    e_new_160 = _extract_nano_emb_ai(model, fcache, [r["text"] for r in new_ai_rows], device, batch_size=eval_bs, amp_dtype=amp_dtype)

    use_64d = False
    e_surv_t: torch.Tensor
    e_new_t: torch.Tensor
    if replay_emb64_path is not None and replay_emb64_path.is_file():
        emb64_all = np.load(replay_emb64_path)
        if emb64_all.ndim == 2 and emb64_all.shape[1] == 64:
            # Build aligned 64-d matrix for surviving replay rows
            idx_list = [int(r.get("_orig_idx", -1)) for r in surv]
            valid_idx = [k for k, oi in enumerate(idx_list) if 0 <= oi < emb64_all.shape[0]]
            if len(valid_idx) >= min(64, len(surv) // 2):
                # Fit 0.2s closed-form ridge projection `Nano emb_ai (160) -> Ultra 64-d manifold` on <= 6,000 rows!
                fit_sub = valid_idx[: min(6000, len(valid_idx))]
                X_fit = _extract_nano_emb_ai(model, fcache, [surv[k]["text"] for k in fit_sub], device, batch_size=eval_bs, amp_dtype=amp_dtype)
                Y_fit = emb64_all[[idx_list[k] for k in fit_sub]].astype(np.float32)
                W = np.linalg.solve(X_fit.T @ X_fit + 0.05 * np.eye(AI_END_V130, dtype=np.float32), X_fit.T @ Y_fit)
                e_new_64 = e_new_160 @ W
                e_new_64 /= np.maximum(1e-6, np.linalg.norm(e_new_64, axis=-1, keepdims=True))
                e_surv_64 = np.zeros((len(surv), 64), dtype=np.float32)
                for k in valid_idx:
                    v = emb64_all[idx_list[k]].astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 0.5:
                        e_surv_64[k] = v / nrm
                e_new_t = torch.from_numpy(e_new_64).to(device)
                e_surv_t = torch.from_numpy(e_surv_64)
                use_64d = True

    if not use_64d:
        e_surv_160 = _extract_nano_emb_ai(model, fcache, [r["text"] for r in surv], device, batch_size=eval_bs, amp_dtype=amp_dtype)
        e_new_t = torch.from_numpy(e_new_160).to(device)
        e_surv_t = torch.from_numpy(e_surv_160)

    new_y_t = torch.from_numpy(new_y).to(device)
    clean_replay: list[dict[str, Any]] = []
    sem_q = 0
    chunk_sz = 16384
    for st in range(0, len(surv), chunk_sz):
        ed = min(len(surv), st + chunk_sz)
        es_b = e_surv_t[st:ed].to(device, non_blocking=True)
        sims = es_b @ e_new_t.T  # (C, N_new)
        max_s, max_i = sims.max(dim=1)
        max_s_np = max_s.cpu().numpy()
        nn_y_np = new_y_t[max_i].cpu().numpy()
        for off in range(ed - st):
            r = surv[st + off]
            old_y = float(r.get("y_ai", 0.0))
            old_p = float(expit(np.clip(float(r.get("t_ai_lg", 0.0)), -12.0, 12.0)))
            is_t0 = str(r.get("tier", "")) == "T0_DIAMOND_GOLD"
            sim_v = float(max_s_np[off])
            nn_y = float(nn_y_np[off])
            if (not is_t0) and sim_v >= float(cos_thresh) and (abs(old_y - nn_y) >= 0.70 or abs(old_p - nn_y) >= 0.65):
                sem_q += 1
                continue
            clean_replay.append(r)

    return clean_replay, {
        "exact_removed": exact_rm,
        "semantic_quarantined": sem_q,
        "kept": len(clean_replay),
        "used_ultra_64d_manifold": int(use_64d),
    }


def _compute_l2_sp_loss(
    model: nn.Module,
    base_sd_gpu: dict[str, torch.Tensor],
    rtd_prefix_w: float = 2.0,
    core_w: float = 1.0,
    head_w: float = 0.30,
) -> torch.Tensor:
    """Tiered L2-SP elastic weight anchor keeping post-trained weights inside the base loss basin."""
    acc = torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
    denom = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in base_sd_gpu:
            continue
        ref = base_sd_gpu[name]
        if name.startswith("prelude_blocks."):
            w = rtd_prefix_w
        elif name.startswith(("core.", "coda_")):
            w = core_w
        else:
            w = head_w
        acc = acc + w * (p.float() - ref.float()).pow(2).mean()
        denom += w
    return acc / max(1.0, denom)


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v2.0+ Tier P0/P1 Local RTX 4060 Ti Continual Post-Trainer")
    ap.add_argument("--tier", type=str, default="p1", choices=["p0", "p1"], help="p0=20s zero-grad recal | p1=6m full continual post-train")
    ap.add_argument("--base-fp16-master", type=Path, required=True, help="Unquantized FP16 Master checkpoint (*_fp16_master.pt)")
    ap.add_argument("--base-release-dir", type=Path, required=True, help="Base release dir containing manifest.json, bili_picky_bpe_12k.json, charlm_v180.bin")
    ap.add_argument("--new-gold", type=Path, nargs="+", required=True, help="New accurate labeled file(s) or dir(s)")
    ap.add_argument("--cal-vidguard", type=Path, required=True, help="Authoritative old cal_fit / cal_cert pack (v180_cal_vidguard_40k.jsonl.gz)")
    ap.add_argument("--replay-pool", type=Path, default=None, help="Old distill pool for anti-forgetting replay (stage4b_*_pool.jsonl.gz or v182_14t_pool)")
    ap.add_argument("--replay-emb64-npy", type=Path, default=None, help="Optional Stage-4 64-d manifold .npy for ultra-accurate semantic dirty-label quarantine")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v2.0.1-Nano-Post")
    ap.add_argument("--max-bootable-mib", type=float, default=0.0, help="0 = auto from manifest (5.0 for Nano, 9.5 for Pro)")
    ap.add_argument("--max-replay-sample", type=int, default=48000, help="Stratified clean replay subset size (keeps local 4060 Ti fast!)")
    ap.add_argument("--quarantine-cos", type=float, default=0.88, help="Cosine threshold for automatic old dirty-label quarantine")
    ap.add_argument("--new-batch-frac", type=float, default=0.25, help="Fraction of new clean gold per mini-batch (default 0.25)")
    ap.add_argument("--tune-r0", action=argparse.BooleanOptionalAction, default=False, help="Also gently fine-tune R0-Turbo v2 with L2-SP")
    ap.add_argument("--r0-steps", type=int, default=240)
    ap.add_argument("--p2a-steps", type=int, default=600)
    ap.add_argument("--p2b-steps", type=int, default=200)
    ap.add_argument("--qat-steps", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--qat-lr", type=float, default=1.5e-5)
    ap.add_argument("--l2sp-weight", type=float, default=0.025, help="Tiered L2-SP elastic weight anchor strength")
    ap.add_argument("--anchor-kl-weight", type=float, default=0.85, help="Function-space Anchor-KL strength on clean replay rows")
    ap.add_argument("--hard-err-margin-weight", type=float, default=0.22, help="Pairwise ranking margin weight on new hard errors")
    ap.add_argument("--max-old-drop", type=float, default=0.0020, help="Hard non-regression tolerance on old cal_cert during WiSE-FT gate")
    ap.add_argument("--new-cal-upsample", type=int, default=3, help="Weight multiplier for new cal_fit rows during EBA-H/LUT recalibration")
    ap.add_argument("--seed", type=int, default=20262010)
    ap.add_argument("--no-rust-frontend", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load base manifest, tokenizer, CharLM, and FP16 Master model (ZERO rebuilding!)
    base_mf = json.loads((args.base_release_dir / "manifest.json").read_text(encoding="utf-8"))
    arch = str(base_mf.get("arch", "rtd6pro"))
    max_boot_mib = float(args.max_bootable_mib) if args.max_bootable_mib > 0 else (9.5 if arch == "pro_rtd12" else 5.0)
    tok_path = args.base_release_dir / "bili_picky_bpe_12k.json"
    tokenizer = BiliPickyBPETokenizer(tok_path)
    charlm_p = args.base_release_dir / "charlm_v180.bin"
    full_charlm = CompactCharLMV150.load(charlm_p) if charlm_p.is_file() else None

    model = MeguvizV180MesospherePrimeModel(
        arch=arch,
        vocab_size=tokenizer.vocab_size,
        max_len=int(base_mf.get("max_len", MAX_LEN_V140)),
        head_len=int(base_mf.get("head_len", HEAD_LEN_V140)),
        use_discourse_ops=bool(base_mf.get("use_discourse_ops", True)),
        use_ar_uloop=bool(base_mf.get("use_ar_uloop", True)),
        use_step_lora=bool(base_mf.get("use_step_lora", True)),
        step_lora_r=int(base_mf.get("step_lora_r", 8)),
        use_delta_rule=bool(base_mf.get("use_delta_rule", True)),
        use_b2b_hopfield=bool(base_mf.get("use_b2b_hopfield", True)),
        use_m6_ph=bool(base_mf.get("use_m6_ph", True)),
        use_m7_cnma_uisr=bool(base_mf.get("use_m7_cnma_uisr", True)),
        lardo_w8_core=bool(base_mf.get("lardo_w8_core", True)),
        pnbr_protect_tau=float(base_mf.get("pnbr_protect_tau", 3.0)),
    ).to(device)
    base_raw_sd = torch.load(args.base_fp16_master, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in base_raw_sd.items()}, strict=True)
    base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer, max_len=model.max_len, head_len=model.head_len,
        engram_buckets=model.engram_buckets, r0_b2=model.r0_b2, r0_b3=model.r0_b3,
        use_local_charlm=True, use_rust=not bool(args.no_rust_frontend),
    )
    if full_charlm is not None:
        fcache.set_group_oof_charlm([], {}, full_charlm)

    print(
        f"[v2.0-PostTrain {args.tier.upper()}] Loaded FP16 master {args.base_fp16_master.name} | arch={arch} "
        f"params={sum(p.numel() for p in model.parameters()):,} max_boot={max_boot_mib:.2f} MiB",
        flush=True,
    )

    # 2. Load authoritative old cal_fit / cal_cert & build 3-way anti-leakage blocklist
    cal_fit_old, cal_cert_old = [], []
    blocked_sha, blocked_norm, blocked_vid = set(), set(), set()
    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as cf:
        for i, line in enumerate(cf):
            if not line.strip():
                continue
            r = json.loads(line)
            ct = str(r.get("text", "") or "").strip()
            if not ct:
                continue
            cl = canonicalize_zero_pii_v150(ct)[0]
            sh = str(r.get("sha16") or text_sha16_v140(cl))
            blocked_sha.add(sh)
            blocked_sha.add(text_sha16_v140(cl))
            blocked_norm.add(_norm_key(cl))
            vid = str(r.get("video_id") or "").strip()
            if vid:
                blocked_vid.add(vid)
            ya_c = float(r.get("y_ai", -1.0))
            if not (0.0 <= ya_c <= 1.0):
                continue
            item = {"text": cl, "y_ai": ya_c, "y_pr": float(r.get("y_pr", 0.0)), "has_pr": float(r.get("has_pr", 0.0))}
            if str(r.get("cal_role", "cert")).lower() == "fit":
                cal_fit_old.append(item)
            else:
                cal_cert_old.append(item)
            if args.smoke_test and len(cal_fit_old) >= 80 and len(cal_cert_old) >= 80:
                break

    # 3. Load & deterministically 80/10/10 split the new high-accuracy data (capturing midband rows for replay quarantine!)
    midband_q_sha: set[str] = set()
    midband_q_norm: set[str] = set()
    train_new, cal_fit_new, cal_cert_new, new_stats = _load_new_gold_split(
        args.new_gold, blocked_sha, blocked_norm, blocked_vid, smoke_test=args.smoke_test, midband_out=(midband_q_sha, midband_q_norm),
    )
    print(
        f"[v2.0-NewGold] stats={new_stats} | split: train_new={len(train_new):,} | "
        f"cal_fit_new={len(cal_fit_new):,} | cal_cert_new={len(cal_cert_new):,}",
        flush=True,
    )
    assert len(train_new) >= 4 or args.tier == "p0", "Need at least 4 non-leaking new labeled rows for Tier P1!"

    eval_bs = 64 if args.smoke_test else int(args.eval_batch_size)
    pre_cert_old = _precollate_eval_split_v180(cal_cert_old, fcache, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_discourse_ops)
    pre_cert_new = _precollate_eval_split_v180(cal_cert_new, fcache, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_discourse_ops)
    y_cert_old = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_old], dtype=np.int32)
    y_cert_new = np.array([int(r["y_ai"] >= 0.5) for r in cal_cert_new], dtype=np.int32)

    def _eval_dual_quantized(sd_cpu: dict[str, torch.Tensor]) -> dict[str, Any]:
        model.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()})
        apply_mgvz10_quant_roundtrip_inplace_v180(model)
        p_o = predict_student_v180(model, fcache, [r["text"] for r in cal_cert_old], device, batch_size=eval_bs, outer_steps=4, use_amp=False, precollated=pre_cert_old)
        m_o = _sel_metric(y_cert_old, p_o["logit_ai_t4"])
        if cal_cert_new:
            p_n = predict_student_v180(model, fcache, [r["text"] for r in cal_cert_new], device, batch_size=eval_bs, outer_steps=4, use_amp=False, precollated=pre_cert_new)
            m_n = _sel_metric(y_cert_new, p_n["logit_ai_t4"])
        else:
            m_n = {"sel_obj": m_o["sel_obj"], "pr": m_o["pr"], "r95": m_o["r95"], "r99": m_o["r99"]}
        return {"old": m_o, "new": m_n, "joint": round(0.45 * m_o["sel_obj"] + 0.55 * m_n["sel_obj"], 5)}

    base_dual = _eval_dual_quantized(base_sd_cpu)
    print(f"[v2.0-PostTrain BASE (MGVZ10-Exact)] old_cert={base_dual['old']} | new_cert={base_dual['new']}", flush=True)
    # Restore clean FP16 master after base quantized audit!
    model.load_state_dict({k: v.to(device) for k, v in base_sd_cpu.items()})

    quarantine_stats: dict[str, int] = {}
    wise_scores: dict[str, Any] = {}
    winner_alpha = 0.0
    winner_master_sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    replay_clean: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Tier P1: Local Anti-Forgetting Continual Post-Training
    # -----------------------------------------------------------------------
    if args.tier == "p1":
        # A. Load stratified replay pool & run automated 64-d dirty-label quarantine!
        raw_replay: list[dict[str, Any]] = []
        if args.replay_pool is not None and args.replay_pool.is_file():
            max_scan = 256 if args.smoke_test else 10**12
            with gzip.open(args.replay_pool, "rt", encoding="utf-8") as rf:
                for orig_i, line in enumerate(rf):
                    if orig_i >= max_scan:
                        break
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    txt = str(r.get("text", "") or "").strip()
                    if not txt:
                        continue
                    cl = canonicalize_zero_pii_v150(txt)[0]
                    can_sh = text_sha16_v140(cl)
                    raw_sh = str(r.get("sha16") or can_sh)
                    nk_r = _norm_key(cl)
                    vid = str(r.get("video_id") or "").strip()
                    if (
                        can_sh in blocked_sha or raw_sh in blocked_sha or nk_r in blocked_norm
                        or (vid and vid in blocked_vid)
                        or can_sh in midband_q_sha or nk_r in midband_q_norm
                    ):
                        continue
                    raw_replay.append({
                        "text": cl, "sha16": can_sh, "_orig_idx": orig_i,
                        "y_ai": float(r.get("y_ai", 0.0)), "y_pr": float(r.get("y_pr", 0.0)),
                        "has_ai": float(r.get("has_ai", 1.0)), "has_pr": float(r.get("has_pr", 0.0)),
                        "has_teacher": 1.0, "kd_w": float(r.get("trust_weight", 1.0)),
                        "t_ai_lg": float(r.get("t_ai_ens", 0.0)), "t_pr_lg": float(r.get("t_pr_ens", 0.0)),
                        "h7_delta_t": float(r.get("h7_delta_t", 0.0)), "has_h7": 1.0 if ("h7_delta_t" in r) else 0.0,
                        "hard_w": float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 0.5,
                        "trust_neg": 1.0 if (str(r.get("tier", "")) == "T0_DIAMOND_GOLD" and float(r.get("y_ai", 1.0)) <= 0.20) else 0.0,
                        "tier": str(r.get("tier", "T1")), "regime": _regime_tag(cl),
                        "teacher_conf": 1.0, "teacher_dis": float(r.get("teacher_disagree", 0.0)),
                        "era5": int(r.get("era5", -1)), "sub4": int(r.get("sub4", -1)),
                    })
            if len(raw_replay) > int(args.max_replay_sample) and not args.smoke_test:
                rng.shuffle(raw_replay)
                # Keep stratified regimes + promo + positives
                short_ml = [r for r in raw_replay if r["regime"] in ("ZH_short", "Multilingual")]
                promo_r = [r for r in raw_replay if r["has_pr"] > 0.5 and r["y_pr"] >= 0.5]
                pos_r = [r for r in raw_replay if r["y_ai"] >= 0.70]
                cap_r = int(args.max_replay_sample)
                sel_set: dict[str, dict[str, Any]] = {}
                for grp, lim in ((pos_r, cap_r // 4), (promo_r, cap_r // 8), (short_ml, cap_r // 3), (raw_replay, cap_r)):
                    for item in grp[:lim]:
                        if len(sel_set) >= cap_r:
                            break
                        sel_set[item["sha16"]] = item
                raw_replay = list(sel_set.values())

            replay_clean, quarantine_stats = _quarantine_conflicting_replay(
                raw_replay, train_new, model, fcache, device,
                replay_emb64_path=args.replay_emb64_npy, cos_thresh=float(args.quarantine_cos),
                eval_bs=eval_bs, amp_dtype=amp_dtype,
            )
            print(f"[v2.0-Quarantine] {quarantine_stats}", flush=True)

            # Pre-cache frozen base-model logits on clean replay for Function-Space Anchor-KL!
            p_rep = predict_student_v180(model, fcache, [r["text"] for r in replay_clean], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype)
            for i, r in enumerate(replay_clean):
                # Anchor target = 0.70 * frozen base model + 0.30 * upstream teacher soft logit (zero drift!)
                r["t_ai_lg"] = float(0.70 * p_rep["logit_ai_t4"][i] + 0.30 * r["t_ai_lg"])
                r["t_ai_r0"] = float(0.70 * p_rep["logit_ai_r0"][i] + 0.30 * r["t_ai_lg"])
                r["t_pr_lg"] = float(0.70 * p_rep["logit_promo_t4"][i] + 0.30 * r["t_pr_lg"])
                r["hard_w"] = 0.0  # Pure Function-Space Anchor-KL on replay -> old noisy labels NEVER fight new gold!

        # B. Identify Hard Errors in `train_new` (base model's blind spots!)
        p_new_base = predict_student_v180(model, fcache, [r["text"] for r in train_new], device, batch_size=eval_bs, outer_steps=4, use_amp=use_amp, amp_dtype=amp_dtype)
        new_hard_errs: list[dict[str, Any]] = []
        for i, r in enumerate(train_new):
            z0 = float(p_new_base["logit_ai_t4"][i])
            is_err = (r["has_ai"] > 0.5) and ((r["y_ai"] >= 0.5 and z0 < 0.6) or (r["y_ai"] < 0.5 and z0 > -0.6))
            r["t_ai_lg"] = z0
            r["t_ai_r0"] = float(p_new_base["logit_ai_r0"][i])
            r["t_pr_lg"] = float(p_new_base["logit_promo_t4"][i])
            r["has_teacher"] = 0.0
            r["hard_w"] = 1.6 if is_err else 1.2
            if is_err:
                new_hard_errs.append(r)
        print(f"[v2.0-HardErrors] Base Nano missed/uncertain on {len(new_hard_errs)}/{len(train_new)} new clean rows (upsampled 2.5x!)", flush=True)

        guard_pool = [r for r in replay_clean if r["regime"] in ("ZH_short", "Multilingual") or (r["has_pr"] > 0.5 and r["y_pr"] >= 0.5)] or replay_clean or train_new
        replay_eff = replay_clean or train_new
        new_mix_pool = train_new + new_hard_errs * 2  # 3x focus on actual blind spots!

        def _sample_post_batch(bs_n: int) -> list[dict[str, Any]]:
            n_new = max(4, int(round(bs_n * float(args.new_batch_frac))))
            n_grd = max(2, int(round(bs_n * 0.20)))
            n_rep = max(4, bs_n - n_new - n_grd)
            out_b = rng.choices(new_mix_pool, k=n_new) + rng.choices(replay_eff, k=n_rep) + rng.choices(guard_pool, k=n_grd)
            rng.shuffle(out_b)
            return out_b[:bs_n]

        base_sd_gpu = {k: v.to(device) for k, v in base_sd_cpu.items()}
        bs = 64 if args.smoke_test else int(args.batch_size)
        r0_steps = 4 if args.smoke_test else (int(args.r0_steps) if args.tune_r0 else 0)
        p2a_steps = 12 if args.smoke_test else int(args.p2a_steps)
        p2b_steps = 6 if args.smoke_test else int(args.p2b_steps)
        qat_steps = 4 if args.smoke_test else int(args.qat_steps)

        # C. Optional Gentle R0 Refinement (strictly F6-preserving + L2-SP anchored!)
        if r0_steps > 0:
            for n, p in model.named_parameters():
                p.requires_grad_(n.startswith("rung0."))
            opt_r0 = _make_adamw([{"params": list(model.rung0.parameters()), "lr": float(args.lr), "weight_decay": 0.01}], device)
            for st in range(1, r0_steps + 1):
                model.train()
                bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs), fcache, rng=rng, need_bpe=False, use_oof_charlm=False), device)
                opt_r0.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    r0 = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                    z = r0["logit_ai_r0"].float()
                    ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                    hw = ai_v.float() * bk["hard_w"]
                    l_new = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                    has_t = (bk["has_teacher"] > 0.5).float()
                    l_kl = (F.binary_cross_entropy_with_logits(z / 1.5, torch.sigmoid(bk["t_ai_r0"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                    l_pr = (F.binary_cross_entropy_with_logits(r0["logit_promo_r0"].float(), bk["y_pr"], reduction="none") * pr_v.float()).sum() / pr_v.float().sum().clamp_min(1.0)
                    l_sp = _compute_l2_sp_loss(model, base_sd_gpu)
                    loss = l_new + float(args.anchor_kl_weight) * l_kl + 0.45 * l_pr + float(args.l2sp_weight) * l_sp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.rung0.parameters(), 1.0)
                opt_r0.step()
            print(f"  [TierP1-R0] Completed {r0_steps} gentle L2-SP steps", flush=True)

        # D. Phase P2a: Bottom-Frozen RTD Stem + LLRD + L2-SP + Anchor-KL + Hard-Error Pairwise Margin
        n_rtd_l = len(model.prelude_blocks) if model.use_rtd_stem else 0
        freeze_below = n_rtd_l // 2  # Freeze bottom 50% RTD layers (0..2 on 6L, 0..5 on 12L) + embeddings!
        frozen_prefixes = ("rung0.", "apd_exit_head.", "long_agg.titan_", "word_emb_a.", "word_emb_p.", "rtd_pos_emb", "rtd_emb_ln.")
        opt_groups: list[dict[str, Any]] = []
        rtd_top_buckets: dict[int, list[nn.Parameter]] = {}
        core_ps, head_ps = [], []
        for pname, p in model.named_parameters():
            if pname.startswith(frozen_prefixes):
                p.requires_grad_(False)
                continue
            if model.use_rtd_stem and pname.startswith("prelude_blocks."):
                li = int(pname.split(".")[1])
                if li < freeze_below:
                    p.requires_grad_(False)
                    continue
                p.requires_grad_(True)
                d_top = max(0, (n_rtd_l - 1) - li)
                rtd_top_buckets.setdefault(d_top, []).append(p)
            elif pname.startswith(("core.", "coda_")):
                p.requires_grad_(True)
                core_ps.append(p)
            else:
                p.requires_grad_(True)
                head_ps.append(p)

        if head_ps:
            opt_groups.append({"params": head_ps, "lr": float(args.lr), "lr_mult": 1.0, "weight_decay": 0.01})
        if core_ps:
            opt_groups.append({"params": core_ps, "lr": float(args.lr) * 0.65, "lr_mult": 0.65, "weight_decay": 0.01})
        for d_top in sorted(rtd_top_buckets.keys()):
            mult = 0.25 * (0.80 ** d_top)
            opt_groups.append({"params": rtd_top_buckets[d_top], "lr": float(args.lr) * mult, "lr_mult": mult, "weight_decay": 0.01})
        opt2a = _make_adamw(opt_groups, device)
        print(f"  [TierP1-P2a] Frozen RTD layers 0..{max(0, freeze_below-1)} | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

        def _post_loss(od: dict[str, Any], bk: dict[str, torch.Tensor], is_stage2: bool = False, in_qat: bool = False) -> torch.Tensor:
            lgs = od["logit_ai_steps"]
            z = lgs[-1].float()
            ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
            hw = ai_v.float() * bk["hard_w"]
            has_t = (bk["has_teacher"] > 0.5).float()

            if not is_stage2:
                l_new = (F.binary_cross_entropy_with_logits(z, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                l_kl = (F.binary_cross_entropy_with_logits(z / 1.5, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_hub = (F.smooth_l1_loss(z.clamp(-7.0, 7.0), bk["t_ai_lg"].clamp(-7.0, 7.0), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_pr_h = (F.binary_cross_entropy_with_logits(od["logit_promo"].float(), bk["y_pr"], reduction="none") * pr_v.float() * (bk["hard_w"] > 0.5).float()).sum() / (pr_v.float() * (bk["hard_w"] > 0.5).float()).sum().clamp_min(1.0)
                l_pr_kl = (F.binary_cross_entropy_with_logits(od["logit_promo"].float() / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                l_inv = _compute_6stratum_m7_y0_loss(z, bk["y_ai"], ai_v & (bk["hard_w"] > 0.5), bk["m7_surf"])
                loss = l_new + float(args.anchor_kl_weight) * l_kl + 0.08 * l_hub + 0.45 * l_pr_h + 0.35 * l_pr_kl + 0.06 * l_inv
                # Pairwise ranking margin specifically on new clean positives vs new clean negatives!
                new_pos = (bk["hard_w"] > 0.5) & ai_v & (bk["y_ai"] >= 0.70)
                new_neg = (bk["hard_w"] > 0.5) & ai_v & (bk["y_ai"] <= 0.20)
                if int(new_pos.sum().item()) >= 2 and int(new_neg.sum().item()) >= 2 and float(args.hard_err_margin_weight) > 0.0:
                    zp = z[new_pos]
                    zn = z[new_neg]
                    loss = loss + float(args.hard_err_margin_weight) * F.softplus(1.6 + zn.unsqueeze(1) - zp.unsqueeze(0)).mean()
            else:
                loss = torch.zeros((), device=device, dtype=torch.float32)
                for ti in range(1, len(lgs)):
                    zt, zp = lgs[ti].float(), lgs[ti - 1].detach().float()
                    lt = (F.binary_cross_entropy_with_logits(zt, bk["y_ai"], reduction="none") * hw).sum() / hw.sum().clamp_min(1.0)
                    lkl = (F.binary_cross_entropy_with_logits(zt / 1.5, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t).sum() / has_t.sum().clamp_min(1.0)
                    loss = loss + 0.45 * lt + 0.35 * lkl
                ptp = model.core.sketch_P.float().T @ model.core.sketch_P.float()
                loss = loss + 0.01 * (ptp - torch.eye(SKETCH_R_V170, device=device)).pow(2).sum()

            if (not in_qat) and float(args.l2sp_weight) > 0.0:
                loss = loss + float(args.l2sp_weight) * _compute_l2_sp_loss(model, base_sd_gpu)
            return loss

        for step in range(1, p2a_steps + 1):
            model.train()
            model.rung0.eval()
            warm = min(40, max(1, p2a_steps // 10))
            lr_m = (step / warm) if step <= warm else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, p2a_steps - warm))))
            for pg in opt2a.param_groups:
                pg["lr"] = float(args.lr) * float(pg["lr_mult"]) * lr_m
            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs), fcache, rng=rng, punct_jitter_prob=0.05, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
            opt2a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                od = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    outer_steps=1, r0_drop_p=0.50, charlm_drop_p=0.20,
                )
                loss = _post_loss(od, bk, is_stage2=False, in_qat=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt2a.step()
            if step == p2a_steps or step % max(1, p2a_steps // 4) == 0:
                print(f"  [TierP1-P2a step={step}/{p2a_steps}] loss={loss.item():.4f}", flush=True)

        # E. Phase P2b: M5 Exact 0-ULP Prefix-Frozen PNBR-R (T2..T4) Refinement + M9 Caps!
        s2_prefixes = (
            "core.blocks.0.bcast_w", "core.blocks.0.ar_", "core.lora_", "core.step_phi_mlp",
            "core.sketch_P", "core.ri_", "core.dr_", "pnbr_head", "pnbr_cap", "ln_ds_", "halt_utility_head",
        )
        s2_params = []
        for n, p in model.named_parameters():
            keep = any(n.startswith(pfx) for pfx in s2_prefixes)
            p.requires_grad_(keep)
            if keep:
                s2_params.append(p)
        opt2b = _make_adamw([{"params": s2_params, "lr": float(args.lr) * 0.65, "weight_decay": 0.01}], device)
        for step in range(1, p2b_steps + 1):
            model.train()
            model.rung0.eval()
            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs), fcache, rng=rng, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
            opt2b.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                od = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    outer_steps=4, freeze_t1_prefix=True,
                )
                loss = _post_loss(od, bk, is_stage2=True, in_qat=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
            opt2b.step()
            model.core.project_r_echo_and_drv_caps(0.50, 6.0)
        print(f"  [TierP1-P2b] Completed {p2b_steps} M5 Prefix-Frozen PNBR-R steps", flush=True)

        # F. Phase P3: Targeted Light-QAT so updates lock cleanly into MGVZ10 W4 grid!
        if qat_steps > 0:
            q_params = []
            for n, p in model.named_parameters():
                if n.startswith(frozen_prefixes):
                    p.requires_grad_(False)
                elif model.use_rtd_stem and n.startswith("prelude_blocks.") and int(n.split(".")[1]) < freeze_below:
                    p.requires_grad_(False)
                else:
                    p.requires_grad_(True)
                    q_params.append(p)
            set_v130_qat_mode(model, True)
            opt_q = _make_adamw([{"params": q_params, "lr": float(args.qat_lr), "weight_decay": 0.005}], device)
            for step in range(1, qat_steps + 1):
                model.train()
                model.rung0.eval()
                bk = _h2d_batch_v180(_collate_v180_cpu(_sample_post_batch(bs), fcache, rng=rng, use_oof_charlm=False, need_quote_scope=model.use_discourse_ops), device)
                opt_q.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    od = model(
                        bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                        bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                        bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                        outer_steps=4,
                    )
                    loss = _post_loss(od, bk, is_stage2=False, in_qat=True) + 0.35 * _post_loss(od, bk, is_stage2=True, in_qat=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_params, 1.0)
                opt_q.step()
                model.core.project_r_echo_and_drv_caps(0.50, 6.0)
            set_v130_qat_mode(model, False)
            print(f"  [TierP1-QAT] Completed {qat_steps} W4-grid alignment steps", flush=True)

        post_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

        # G. 9-Point Same-Basin MGVZ10-Exact WiSE-FT Dual Non-Regression Gate!
        alphas = (0.0, 0.25, 0.50, 1.0) if args.smoke_test else (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0)
        old_floor = base_dual["old"]["sel_obj"] - float(args.max_old_drop)
        best_joint = -1e9
        for alpha in alphas:
            cand_sd = {}
            for k, v_post in post_sd_cpu.items():
                v_base = base_sd_cpu[k]
                if v_post.is_floating_point() and (args.tune_r0 or (not k.startswith(("rung0.", "apd_exit_head.")))):
                    cand_sd[k] = alpha * v_post + (1.0 - alpha) * v_base
                else:
                    cand_sd[k] = v_base.clone()
            sc = _eval_dual_quantized(cand_sd)
            safe = sc["old"]["sel_obj"] >= old_floor
            wise_scores[f"a{int(round(alpha * 100))}"] = {**sc, "non_regressing": safe}
            print(f"  [WiSE-FT a={alpha:.2f}] old={sc['old']['sel_obj']:.5f} (floor={old_floor:.5f}, ok={safe}) | new={sc['new']['sel_obj']:.5f} | joint={sc['joint']:.5f}", flush=True)
            if safe and sc["joint"] > best_joint:
                best_joint = sc["joint"]
                winner_alpha = alpha
                winner_master_sd = cand_sd

        print(f"[v2.0-PostTrain WiSE-FT WINNER] alpha={winner_alpha:.2f} | joint={best_joint:.5f}", flush=True)

    # 4. Save next-wave FP16 Master (BEFORE MGVZ10 quantization, so wave k+1 stays drift-free!)
    model.load_state_dict({k: v.to(device) for k, v in winner_master_sd.items()})
    model.core.project_r_echo_and_drv_caps(0.50, 6.0)
    if args.tier == "p1" and (replay_clean or train_new):
        hu_s = [r for r in (train_new + replay_clean[:2000]) if r["y_ai"] <= 0.20 and len(r["text"]) >= 40] or train_new
        ai_s = [r for r in (train_new + replay_clean[:2000]) if r["y_ai"] >= 0.70 and len(r["text"]) >= 40] or train_new
        _fit_titanguard_and_11split_placebo(model, fcache, hu_s, ai_s, device, rng, smoke_test=args.smoke_test)

    next_fp16_p = args.out / f"{args.version}_fp16_master.pt"
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, next_fp16_p)
    apply_mgvz10_quant_roundtrip_inplace_v180(model)

    # 5. Recalibrate EBA-H + Temps + Spline LUTs + M8 IUT on `cal_fit_old + weighted cal_fit_new`
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    fit_rows = cal_fit_old + (cal_fit_new * max(1, int(args.new_cal_upsample)))
    cert_rows = cal_cert_old + cal_cert_new
    p_fit = predict_student_v180(model, fcache, [r["text"] for r in fit_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
    p_cert = predict_student_v180(model, fcache, [r["text"] for r in cert_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
    y_fit_ai = np.array([int(r["y_ai"] >= 0.5) for r in fit_rows], dtype=np.int32)
    y_cert_all = np.array([int(r["y_ai"] >= 0.5) for r in cert_rows], dtype=np.int32)

    cv_fusion = fit_crossview_eba_h_fusion(
        p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], y_fit_ai, pi_nat=0.05,
        m_pos_grid=(4.0, 5.5, 7.0), m_neg_grid=(4.0, 5.5, 7.0), min_w_a=0.35, min_w_b=0.40,
        cert_r0=p_cert["logit_ai_r0"], cert_deep=p_cert["logit_ai_t4"], cert_y=y_cert_all,
    )
    fit_fused = apply_crossview_late_fusion(p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], cv_fusion)
    t_ai = fit_scalar_temperature_v140(fit_fused, y_fit_ai)
    pi_cal = float(np.mean(y_fit_ai >= 0.5)) if len(y_fit_ai) > 0 else 0.05
    lut_ai_r0 = fit_smooth_ai_lut_v122(np.clip(p_fit["logit_ai_r0"], -30.0, 30.0), y_fit_ai)
    if pi_cal > 0.05 * 1.15:
        lut_ai_full = fit_output_shifted_promo_lut_v122(np.clip(fit_fused / max(1e-3, t_ai), -30.0, 30.0), y_fit_ai, pi_nat=0.05, shift_damp=0.55)
    else:
        lut_ai_full = fit_smooth_ai_lut_v122(np.clip(fit_fused / max(1e-3, t_ai), -30.0, 30.0), y_fit_ai)

    pr_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in fit_rows], dtype=np.int32)
    min_pr_pos = 2 if args.smoke_test else 8
    t_pr = fit_scalar_temperature_v140(p_fit["logit_promo_t4"][pr_m], y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else float(base_mf.get("temp_promo", 1.5))
    lut_pr_r0 = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo_r0"][pr_m], -30.0, 30.0), y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else base_mf.get("lut_promo_r0")
    lut_pr_full = fit_output_shifted_promo_lut_v122(np.clip(p_fit["logit_promo_t4"][pr_m] / max(1e-3, t_pr), -30.0, 30.0), y_fit_pr[pr_m]) if (pr_m.any() and y_fit_pr[pr_m].sum() >= min_pr_pos) else base_mf.get("lut_promo_full")

    cert_p_r0 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)), lut_ai_r0)
    cert_clens = np.array([len(r["text"]) for r in cert_rows], dtype=np.int64)
    r0_ai_pol = fit_iut_stratified_r0_policy_v170(cert_p_r0, p_cert["p_defer_ai_r0"], p_cert["p_apd_safe"], cert_clens, y_cert_all, alpha_max=0.015, max_fnr_stratum=0.015)

    # 6. Export <= 5.00 MiB (or 9.50 MiB Pro) Bootable ZIP + 4-Stage FP32 ONNX + 28/28 CI!
    manifest = dict(base_mf)
    manifest.update({
        "version": args.version,
        "temp_ai": round(float(t_ai), 4),
        "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0,
        "lut_ai_full": lut_ai_full,
        "lut_promo_r0": lut_pr_r0,
        "lut_promo_full": lut_pr_full,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "crossview_late_fusion": cv_fusion,
    })
    export_rep = export_v180_bootable_and_onnx(
        model, tok_path, manifest, args.out, args.version, charlm=full_charlm, max_bootable_mib=max_boot_mib,
    )
    eng = MeguvizV180CascadeEngine(args.out, threads=4, r0_threads=2)
    ci_gates = run_v180_ci_gates(model, tokenizer, export_rep, args.out, device, charlm=full_charlm, engine=eng)

    # Final Dual-Cert audit (fused!)
    cert_fused = apply_crossview_late_fusion(p_cert["logit_ai_r0"], p_cert["logit_ai_t4"], cv_fusion)
    n_co = len(cal_cert_old)
    final_old_ev = _sel_metric(y_cert_old, cert_fused[:n_co])
    final_new_ev = _sel_metric(y_cert_new, cert_fused[n_co:]) if cal_cert_new else {}

    report = {
        "version": args.version,
        "tier": args.tier,
        "arch": arch,
        "base_fp16_master": str(args.base_fp16_master),
        "next_fp16_master": str(next_fp16_p),
        "new_gold_stats": new_stats,
        "new_split_counts": {"train_new": len(train_new), "cal_fit_new": len(cal_fit_new), "cal_cert_new": len(cal_cert_new)},
        "quarantine_stats": quarantine_stats,
        "base_quantized_audit": base_dual,
        "wise_ft_winner_alpha": winner_alpha,
        "wise_ft_scores": wise_scores,
        "final_fused_old_cert": final_old_ev,
        "final_fused_new_cert": final_new_ev,
        "crossview_late_fusion": cv_fusion,
        "export": export_rep,
        "v180_ci_gates": ci_gates,
        "release_gates": {
            "bootable_le_cap": bool(export_rep["bootable_le_5p00_mib"]),
            "onnx_4stage_exact": bool(export_rep["onnx_exact_pass"]),
            "v180_ci_passed": bool(ci_gates["all_ci_passed"]),
        },
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (args.out / f"metrics-{args.version}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[v2.0-PostTrain {args.tier.upper()} DONE] elapsed={report['elapsed_seconds']}s | alpha={winner_alpha:.2f} | "
        f"old_cert={final_old_ev} | new_cert={final_new_ev} | bootable={export_rep['bootable_mib']} MiB | "
        f"CI={ci_gates['passed_count']}/{ci_gates['total_count']} PASS={ci_gates['all_ci_passed']} | Forb={export_rep['forbidden_ops_total']}",
        flush=True,
    )
    if not report["release_gates"]["v180_ci_passed"] or not report["release_gates"]["bootable_le_cap"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
