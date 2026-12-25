# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v1.8.0-MesospherePrime Unified Trainer (R0-Turbo v2 + B2b + 5-Grp ER-DRO-R + 6-Stratum M7 + H7 PNBR).

Consumes the locked `v1.8.0` Super-Teacher schema (`v180_superteacher_distill_pool.jsonl.gz` +
`v180_cal_vidguard_40k.jsonl.gz`) with seamless fallback to legacy pools for local smoke tests:
  - Phase 1: Full Natural-Stream Born-Again `R0-Turbo v2` (`shared_r0_v180_turbo.pt`, NO `--r0-antidilution-mix`!)
    + Detached `APD-v2` exit head training (4.0x asymmetric AI safety weighting).
  - Phase 2a (`0..65%` steps): `DreamCore_180^Prime` (`T1`) + `B2b` Detached Residual P99 Witness (Hard-Margin Energy)
    + `6-Stratum M7 Y=0` Invariance (`ZH_s/m/l, JA_kana, EN_latin, Mixed`) + `5-Group ER-DRO-R` (adds Banter+ML group)
    + `TCBR-R` + `D02` Paraphrase CF + `Fmt-CF` + `Promo-Flip` + `DynaSeam-v2` online `H-A/A-H/H-A-H` splices vs `H-H Topic/Quote`.
  - Phase 2b (`65..100%` steps): `M5` Exact 0-ULP Prefix-Frozen Protected `PNBR-R` (`|sg(f_1)| < 3.0`)
    + **`H7` SenseNova-Loop-9B Layer-27 Pass-1->Pass-2 Process-Delta Supervision (`w_h7=0.12`)**
    + explicit `M9` tight `r_echo <= 0.50` & `dr_v <= 6.0` projection after every step!
  - Phase 3: `68 B DS-TitanGuard` Orthogonal-Complement Fit + 11-Split `M9` Placebo Audit + Light-QAT
    + 8-Candidate Same-Basin WiSE-FT `Auto-Ship-Gate` on `cal_fit_v180` + `EBA-H` (`6d10878`) + `M8 IUT` on `cal_cert_v180`
    (`alpha_max=0.015, max_fnr_stratum=0.015`) + 4-Stage Pure-FP32 ONNX Export + `28/28 CI PASS`!
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import pickle
import random
import re
import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
import torch
import torch.nn.functional as F

from .train_v140_paradise_apex import _eval_bin, _load_v140_distill_pool, _make_adamw
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .v07_features import BiliPickyBPETokenizer, apply_spline_temp_lut, make_engram_bigram_ids
from .v08_zenith_ops import OfflineEraGRLHead
from .v11_features import STYLE_FEAT_DIM_V11, extract_style_features_56d, plan_long_chunks_v11
from .v122_apexnano import fit_output_shifted_promo_lut_v122, fit_smooth_ai_lut_v122
from .v123_data_refinery import NUM_ERAS_V122
from .v130_xtreme_apex import AI_END_V130, set_v130_qat_mode
from .v140_paradise_apex import HEAD_LEN_V140, MAX_LEN_V140, R0_STRUCT_DIM_V140
from .v140_superteacher import (
    build_v140_superteacher_corpus,
    fit_scalar_temperature_v140,
    jitter_ai_text_v140,
    read_jsonl_any_v140,
    sample_cf_mirror_batch_v140,
    text_sha16_v140,
)
from .v150_heaven_loop import (
    LOCAL_CHARLM_DIM_V150,
    canonicalize_zero_pii_v150,
    encode_bpe_head_tail_with_offsets_v150,
    fit_group_oof_charlm_v150,
)
from .v160_discourse_causal_ops import class_conditional_vrex_unbiased
from .v160_stratosphere_loop import (
    QUOTE_SCOPE_DIM_V161,
    apply_crossview_late_fusion,
    extract_apex_char_batch_v160,
    extract_token_quote_scope_4d_v161,
    fit_crossview_eba_h_fusion,
)
from .v170_features import M6_PH_DIM_V170, M7_SURF_DIM_V170, M7_UISR_DIM_V170, extract_v170_sidecar_batch
from .v170_mesosphere_loop import SKETCH_R_V170, fit_iut_stratified_r0_policy_v170
from .v180_mesosphere_prime import (
    ARCH_PRESETS_V180,
    MeguvizV180CascadeEngine,
    MeguvizV180MesospherePrimeModel,
    apply_mgvz10_quant_roundtrip_inplace_v180,
    build_pruned_electra_rtd_tokenizer,
    export_v180_bootable_and_onnx,
    run_v180_ci_gates,
)


# ---------------------------------------------------------------------------
# 1. Collation (Extends v1.7.0 with `h7_delta_t`, `has_h7`, `t_ai_r0_blend`, `trust_weight`)
# ---------------------------------------------------------------------------

_META_F32_KEYS_V180 = (
    "y_ai", "y_pr", "has_ai", "has_pr", "has_teacher", "kd_w",
    "t_ai_lg", "t_ai_r0", "t_pr_lg", "h7_delta_t", "has_h7",
    "hard_neg", "hard_fn", "trust_neg", "dro_iw", "hard_w", "teacher_conf", "teacher_dis",
)


def _manifold_align_loss_v200(
    proj: torch.nn.Module,
    feat: torch.Tensor,
    emb64_table: torch.Tensor | None,
    emb64_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Zero-inference-byte 64-d Ultra Manifold Alignment (0.60 Cosine + 0.40 Pairwise-RKD) on AI representations."""
    if emb64_table is None or emb64_idx is None:
        return feat.sum() * 0.0
    m = (emb64_idx >= 0) & (emb64_idx < emb64_table.shape[0])
    if int(m.sum().item()) < 4:
        return feat.sum() * 0.0
    idx_v = emb64_idx[m]
    t_raw = emb64_table.index_select(0, idx_v).float()
    tn = t_raw.norm(dim=-1)
    ok = tn > 0.5
    if int(ok.sum().item()) < 4:
        return feat.sum() * 0.0
    et = F.normalize(t_raw[ok], p=2, dim=-1, eps=1e-6)
    es = F.normalize(proj(feat[m][ok].float()), p=2, dim=-1, eps=1e-6)
    l_cos = (1.0 - (es * et).sum(dim=-1)).mean()
    ds = (1.0 - (es @ es.T)).clamp_min(0.0)
    dt = (1.0 - (et @ et.T)).clamp_min(0.0)
    eye = torch.eye(ds.size(0), device=ds.device, dtype=torch.bool)
    l_rkd = F.smooth_l1_loss(ds.masked_select(~eye), dt.masked_select(~eye))
    return 0.60 * l_cos + 0.40 * l_rkd


def _collate_v180_cpu(
    rows: list[dict[str, Any]],
    fcache: _StrictGroupOOFFeatureCacheV170,
    rng: random.Random | None = None,
    punct_jitter_prob: float = 0.0,
    need_bpe: bool = True,
    use_oof_charlm: bool = True,
    need_quote_scope: bool = True,
    include_meta: bool = True,
) -> dict[str, torch.Tensor]:
    bs = len(rows)
    raw_texts, parents = [], []
    for r in rows:
        t = str(r.get("text", ""))
        parent = str(r.get("_parent_text", t))
        if rng is not None and punct_jitter_prob > 0.0 and rng.random() < punct_jitter_prob:
            t = jitter_ai_text_v140(t, rng)
        raw_texts.append(t)
        parents.append(parent)

    out_np: dict[str, np.ndarray] = {}
    if fcache.rust_fe is not None:
        cleans, _ = fcache.rust_fe.canonicalize_with_spoof_batch(raw_texts, max_chars=2048)
        if not need_bpe:
            d0 = fcache.rust_fe.extract_batch_numpy(
                cleans, parent_raw_texts=parents, need_bpe=False, use_oof_charlm=use_oof_charlm,
                already_canonical=True, need_r0=True,
            )
            approx_bpe = np.array([max(1, len(t) // 2) for t in cleans], dtype=np.int64)
            m6_ph, m7_surf, m7_uisr = fcache.rust_fe.extract_v170_sidecar(
                cleans, approx_bpe, parent_raw_texts=parents, use_oof_charlm=use_oof_charlm
            )
            out_np = {
                "c1": d0["c1"], "c2": d0["c2"], "c3": d0["c3"], "cm": d0["cm"], "cf": d0["cf"], "sup": d0["sup"],
                "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
            }
        else:
            d = fcache.rust_fe.extract_batch_numpy(
                cleans, parent_raw_texts=parents, need_bpe=True, use_oof_charlm=use_oof_charlm,
                need_quote_scope=need_quote_scope, already_canonical=True, need_r0=True,
            )
            bpe_lens = d["msk"].sum(axis=1).astype(np.int64)
            m6_ph, m7_surf, m7_uisr = fcache.rust_fe.extract_v170_sidecar(
                cleans, bpe_lens, parent_raw_texts=parents, use_oof_charlm=use_oof_charlm
            )
            out_np = {
                "ids": d["ids"], "msk": d["msk"], "st": d["st"], "eg": d["eg"], "loc": d["loc"],
                "qsc": d["qsc"] if need_quote_scope else np.zeros((bs, d["ids"].shape[1], QUOTE_SCOPE_DIM_V161), np.float32),
                "c1": d["c1"], "c2": d["c2"], "c3": d["c3"], "cm": d["cm"], "cf": d["cf"], "sup": d["sup"],
                "m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr,
            }
    else:
        cleans = [canonicalize_zero_pii_v150(t)[0] for t in raw_texts]
        r0_rows = []
        for cl, p_raw in zip(cleans, parents):
            lm = fcache.fold_lms[fcache.text_to_fold[p_raw]] if (use_oof_charlm and p_raw in fcache.text_to_fold and fcache.fold_lms) else fcache.full_lm
            r0_rows.append(extract_apex_char_batch_v160([cl], b2=fcache.r0_b2, b3=fcache.r0_b3, already_canonical=True, charlm=lm))
        mr = max(2, max(x[0].shape[1] for x in r0_rows))
        c1 = np.zeros((bs, mr), np.int64); c2 = np.zeros((bs, mr), np.int64); c3 = np.zeros((bs, mr), np.int64)
        cm = np.zeros((bs, mr), np.float32)
        for i, x in enumerate(r0_rows):
            nr = x[0].shape[1]
            c1[i, :nr], c2[i, :nr], c3[i, :nr], cm[i, :nr] = x[0][0], x[1][0], x[2][0], x[3][0]
        cf = np.concatenate([x[4] for x in r0_rows], axis=0).astype(np.float32)
        sups = np.concatenate([x[6] for x in r0_rows], axis=0).astype(np.float32)
        out_np = {"c1": c1, "c2": c2, "c3": c3, "cm": cm, "cf": cf, "sup": sups}
        if need_bpe:
            f56_l, encs, offs_l = [], [], []
            for cl in cleans:
                _, f56, _ = extract_style_features_56d(cl)
                ei, eo = encode_bpe_head_tail_with_offsets_v150(fcache.tokenizer, cl, max_len=fcache.max_len, head_len=fcache.head_len)
                f56_l.append(f56); encs.append(ei); offs_l.append(eo)
            engs = [make_engram_bigram_ids(s, fcache.engram_buckets) for s in encs]
            ml = max(2, max(len(s) for s in encs))
            if ml % 2 == 1:
                ml += 1
            ids = np.full((bs, ml), fcache.tokenizer.pad_id, np.int64)
            msk = np.zeros((bs, ml), np.int64)
            eg = np.zeros((bs, ml), np.int64)
            loc = np.zeros((bs, ml, LOCAL_CHARLM_DIM_V150), np.float32)
            qsc = np.zeros((bs, ml, QUOTE_SCOPE_DIM_V161), np.float32)
            for i, s in enumerate(encs):
                ns = len(s)
                ids[i, :ns], msk[i, :ns], eg[i, :ns] = s, 1, engs[i]
                lm = fcache.fold_lms[fcache.text_to_fold[parents[i]]] if (use_oof_charlm and parents[i] in fcache.text_to_fold and fcache.fold_lms) else fcache.full_lm
                if fcache.use_local_charlm and lm is not None:
                    loc[i, :ns] = lm.extract_token_local_8ch(cleans[i], offs_l[i])
                if need_quote_scope:
                    qsc[i, :ns] = extract_token_quote_scope_4d_v161(cleans[i], offs_l[i])
            bpe_lens = np.array([len(s) for s in encs], dtype=np.int64)
            out_np.update({"ids": ids, "msk": msk, "st": np.stack(f56_l, 0).astype(np.float32), "eg": eg, "loc": loc, "qsc": qsc})
        else:
            bpe_lens = np.array([max(1, len(t) // 2) for t in cleans], dtype=np.int64)
        m6_ph, m7_surf, m7_uisr = extract_v170_sidecar_batch(cleans, bpe_lens, charlm=fcache.full_lm)
        out_np.update({"m6_ph": m6_ph, "m7_surf": m7_surf, "m7_uisr": m7_uisr})

    out_t = {k: torch.from_numpy(v) for k, v in out_np.items()}
    if include_meta:
        meta_f = np.zeros((len(_META_F32_KEYS_V180), bs), dtype=np.float32)
        era5 = np.full((bs,), -1, dtype=np.int64)
        sub4 = np.full((bs,), -1, dtype=np.int64)
        dro_g = np.zeros((bs,), dtype=np.int64)
        emb64_idx = np.full((bs,), -1, dtype=np.int64)
        for j, r in enumerate(rows):
            meta_f[0, j] = float(r.get("y_ai", 0.0))
            meta_f[1, j] = float(r.get("y_pr", 0.0))
            meta_f[2, j] = float(r.get("has_ai", 1.0))
            meta_f[3, j] = float(r.get("has_pr", 0.0))
            meta_f[4, j] = float(r.get("has_teacher", 0.0))
            meta_f[5, j] = float(r.get("kd_w", 1.0))
            meta_f[6, j] = float(r.get("t_ai_lg", 0.0))
            meta_f[7, j] = float(r.get("t_ai_r0", r.get("t_ai_lg", 0.0)))
            meta_f[8, j] = float(r.get("t_pr_lg", 0.0))
            meta_f[9, j] = float(r.get("h7_delta_t", 0.0))
            meta_f[10, j] = float(r.get("has_h7", 0.0))
            meta_f[11, j] = float(r.get("hard_neg", 0.0))
            meta_f[12, j] = float(r.get("hard_fn", 0.0))
            meta_f[13, j] = float(r.get("trust_neg", 0.0))
            meta_f[14, j] = float(r.get("dro_iw", 1.0))
            meta_f[15, j] = float(r.get("hard_w", 1.0))
            meta_f[16, j] = float(r.get("teacher_conf", 0.0))
            meta_f[17, j] = float(r.get("teacher_dis", 0.0))
            era5[j] = int(r.get("era5", -1))
            sub4[j] = int(r.get("sub4", -1))
            dro_g[j] = int(r.get("_dro_g", 0))
            emb64_idx[j] = int(r.get("_emb64_idx", -1))
        out_t["_meta_f32"] = torch.from_numpy(meta_f)
        for ki, k in enumerate(_META_F32_KEYS_V180):
            out_t[k] = out_t["_meta_f32"][ki]
        out_t["era5"] = torch.from_numpy(era5)
        out_t["sub4"] = torch.from_numpy(sub4)
        out_t["dro_g"] = torch.from_numpy(dro_g)
        out_t["emb64_idx"] = torch.from_numpy(emb64_idx)
    return out_t


def _h2d_batch_v180(bk_cpu: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    out: dict[str, torch.Tensor] = {}
    meta_set = set(_META_F32_KEYS_V180)
    for k, v in bk_cpu.items():
        if k in meta_set:
            continue
        t = v.pin_memory() if (nb and not v.is_pinned()) else v
        out[k] = t.to(device, non_blocking=nb)
    if "_meta_f32" in out:
        mf = out["_meta_f32"]
        for ki, mk in enumerate(_META_F32_KEYS_V180):
            out[mk] = mf[ki]
    return out


# ---------------------------------------------------------------------------
# 2. 5-Group `ER-DRO-R` Controller (Adds Banter+Multilingual Group g=4!)
# ---------------------------------------------------------------------------

class ExcessRiskGroupDROR5:
    """5-Group M7 `ER-DRO-R`: `[0: natural, 1: real_bili_gold, 2: hard_frontier, 3: long_splice, 4: banter_ml]`."""

    def __init__(
        self,
        init_q: tuple[float, ...] = (0.32, 0.20, 0.26, 0.10, 0.12),
        eta: float = 0.05,
        hard_cap: float = 0.65,
        kl_cap: float = 0.005,
        max_iw: float = 1.1112,
    ) -> None:
        self.q = np.array(init_q, dtype=np.float64)
        self.q /= self.q.sum()
        self.q_prev = self.q.copy()
        self.eta = float(eta)
        self.hard_cap = float(hard_cap)
        self.kl_cap = float(kl_cap)
        self.max_iw = float(max_iw)
        self.ref_risk: np.ndarray | None = None
        self._buf: list[list[float]] = [[] for _ in range(len(self.q))]

    def observe(self, groups: np.ndarray, losses: np.ndarray) -> None:
        for g, lv in zip(groups, losses):
            gi = int(g)
            if 0 <= gi < len(self._buf) and math.isfinite(float(lv)):
                self._buf[gi].append(float(lv))

    def maybe_update(self) -> dict[str, Any] | None:
        if any(len(b) < 8 for b in self._buf):
            return None
        cur = np.array([float(np.mean(b)) for b in self._buf], dtype=np.float64)
        for b in self._buf:
            b.clear()
        if self.ref_risk is None:
            self.ref_risk = cur.copy()
            return {"q": [round(float(x), 4) for x in self.q], "excess": [0.0] * len(self.q), "kl": 0.0}
        # v1.8.1 Fix: slow EMA baseline + relative group gap so ER-DRO-R adapts continuously instead of freezing at step 50!
        self.ref_risk = 0.85 * self.ref_risk + 0.15 * cur
        excess = np.maximum(0.0, cur - np.minimum(self.ref_risk, float(np.median(cur))))
        q_raw = self.q * np.exp(self.eta * np.clip(excess, 0.0, 2.0))
        q_raw /= q_raw.sum()
        if q_raw[2] > self.hard_cap:
            ex_c = q_raw[2] - self.hard_cap
            q_raw[2] = self.hard_cap
            rem = q_raw.sum() - q_raw[2]
            for gi in (0, 1, 3, 4):
                q_raw[gi] += ex_c * (q_raw[gi] / max(1e-9, rem))
        q_raw = np.clip(q_raw, 0.06, 0.70)
        q_raw /= q_raw.sum()
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            qc = (1.0 - mid) * self.q + mid * q_raw
            kl = float(np.sum(qc * np.log(np.clip(qc / np.clip(self.q, 1e-9, 1.0), 1e-9, 1e9))))
            if kl <= self.kl_cap:
                lo = mid
            else:
                hi = mid
        self.q_prev = self.q.copy()
        self.q = (1.0 - lo) * self.q + lo * q_raw
        self.q /= self.q.sum()
        kl_f = float(np.sum(self.q * np.log(np.clip(self.q / np.clip(self.q_prev, 1e-9, 1.0), 1e-9, 1e9))))
        return {"q": [round(float(x), 4) for x in self.q], "excess": [round(float(x), 4) for x in excess], "kl": round(kl_f, 6)}

    def iw_for_group(self, g: int) -> float:
        return float(min(self.max_iw, max(0.85, self.q[g] / max(1e-6, self.q_prev[g]))))


# ---------------------------------------------------------------------------
# 3. 6-Stratum `M7 Y=0` Human Distribution Invariance + `DS-TitanGuard` Fit
# ---------------------------------------------------------------------------

def _compute_6stratum_m7_y0_loss(logits: torch.Tensor, y_ai: torch.Tensor, ai_v: torch.Tensor, m7_surf: torch.Tensor) -> torch.Tensor:
    """6-Stratum `M7 Y=0` Conditional Distribution Invariance: `{ZH_short, ZH_med, ZH_long, JA_kana, EN_latin, Mixed}`."""
    hu_m = ai_v & (y_ai <= 0.20)
    n_hu = hu_m.sum()
    if int(n_hu.item()) < 8:
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    z = logits.float()
    hu_f = hu_m.float()
    g_mean = (z * hu_f).sum() / hu_f.sum().clamp_min(1.0)

    r_h = m7_surf[:, 0]
    r_l = m7_surf[:, 1]
    r_k = m7_surf[:, 2]
    log_l = m7_surf[:, 4]  # log1p(n)/6.0 -> 35c => 0.597, 120c => 0.800
    is_ja = r_k >= 0.15
    is_en = (~is_ja) & (r_l >= 0.45)
    is_zh = (~is_ja) & (~is_en) & (r_h >= 0.35)
    strata = (
        hu_m & is_zh & (log_l <= 0.60),
        hu_m & is_zh & (log_l > 0.60) & (log_l <= 0.80),
        hu_m & is_zh & (log_l > 0.80),
        hu_m & is_ja,
        hu_m & is_en,
        hu_m & (~is_zh) & (~is_ja) & (~is_en),
    )
    pen = torch.zeros((), device=logits.device, dtype=torch.float32)
    for sm in strata:
        cnt = sm.float().sum()
        ok = (cnt >= 3.0).float()
        s_mean = (z * sm.float()).sum() / cnt.clamp_min(1.0)
        pen = pen + ok * (s_mean - g_mean).pow(2)
    return pen / 6.0


@torch.no_grad()
def _fit_titanguard_and_11split_placebo(
    model: MeguvizV180MesospherePrimeModel,
    fcache: _StrictGroupOOFFeatureCacheV170,
    hu_pool: list[dict[str, Any]],
    ai_pool: list[dict[str, Any]],
    device: torch.device,
    rng: random.Random,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Fits `68 B` orthogonal-complement `DS-TitanGuard` (`w_dir [16] + b_dir [1]`) & runs 11-split `M9` placebo audit!"""
    model.eval()
    n_pair = 8 if smoke_test else 36
    hu_txts = [r["text"] for r in hu_pool if len(r["text"]) >= 50] or ["哈哈这视频挺有意思的，讲得很清楚，点赞支持一下！"] * 12
    ai_txts = [r["text"] for r in ai_pool if len(r["text"]) >= 50] or ["从客观维度来看，这一现象不仅体现了结构性趋势，而且反映了深层逻辑的演进。"] * 12

    def _chunk_sketches(pair_chunks: list[list[str]]) -> np.ndarray:
        flat = [c for chks in pair_chunks for c in chks]
        bk = _h2d_batch_v180(_collate_v180_cpu([{"text": t} for t in flat], fcache, include_meta=False, use_oof_charlm=False), device)
        od = model(
            bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
            bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
            bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"], outer_steps=1,
        )
        embs = od["emb_ai"].float()
        g = embs.shape[-1] // 16
        sk = embs[:, : g * 16].reshape(-1, 16, g).mean(dim=-1)
        sk = sk / sk.norm(dim=-1, keepdim=True).clamp_min(1.0)
        sk_np = sk.cpu().numpy()
        out_res = []
        idx = 0
        for chks in pair_chunks:
            k = len(chks)
            sub = sk_np[idx : idx + k]
            idx += k
            if k >= 2:
                out_res.append(sub[-1] - sub[:-1].mean(axis=0))
            else:
                out_res.append(np.zeros((16,), np.float32))
        return np.stack(out_res, axis=0)

    def _mk_pairs(kind: str, n: int) -> list[list[str]]:
        out = []
        for _ in range(n):
            h1, h2 = rng.choice(hu_txts), rng.choice(hu_txts)
            a1, a2 = rng.choice(ai_txts), rng.choice(ai_txts)
            if kind == "S0_HH_Same":
                mid = max(20, len(h1) // 2)
                out.append([h1[:mid], h1[mid:] if len(h1) > mid + 8 else h1])
            elif kind == "S1_HH_Topic":
                out.append([h1, h2])
            elif kind == "S2_HH_Author":
                out.append([h1, "顺便一提：" + h2])
            elif kind == "S3_H_Quote":
                out.append([h1, f"「{a1[:80]}」笑死这说的啥啊"])
            elif kind == "S4_H_Code":
                out.append([h1, "for i in range(10): print(i) # 跑通了"])
            elif kind == "S5_H_Irony":
                out.append([h1, "好好好，赢麻了，典中典绷不住了[doge]"])
            elif kind == "S6_H_Sham":
                out.append([h1])
            elif kind == "S7_HA_Splice":
                out.append([h1, a1])
            elif kind == "S8_AH_Splice":
                out.append([a1, h1])
            elif kind == "S9_HAH_Sandwich":
                out.append([h1, a1, h2])
            else:
                out.append([a1, a2])
        return out

    splits = ("S0_HH_Same", "S1_HH_Topic", "S2_HH_Author", "S3_H_Quote", "S4_H_Code", "S5_H_Irony", "S6_H_Sham", "S7_HA_Splice", "S8_AH_Splice", "S9_HAH_Sandwich", "S10_AA_Same")
    res_map = {sp: _chunk_sketches(_mk_pairs(sp, n_pair)) for sp in splits}

    # Orthogonal-complement topic-nuisance projection `U_T` from H-H Topic + H-Quote + H-Code!
    nuis = np.concatenate([res_map["S1_HH_Topic"], res_map["S3_H_Quote"], res_map["S4_H_Code"]], axis=0)
    pos = np.concatenate([res_map["S7_HA_Splice"], res_map["S8_AH_Splice"], res_map["S9_HAH_Sandwich"]], axis=0)
    neg = np.concatenate([res_map["S0_HH_Same"], nuis, res_map["S5_H_Irony"]], axis=0)

    _, _, vt = np.linalg.svd(nuis - nuis.mean(axis=0, keepdims=True), full_matrices=False)
    u_t = vt[: min(4, vt.shape[0])].T  # (16, k)
    p_perp = np.eye(16, dtype=np.float32) - (u_t @ u_t.T).astype(np.float32)
    cov = np.cov(neg.T).astype(np.float32) + 0.15 * np.eye(16, dtype=np.float32)
    delta_mu = (pos.mean(axis=0) - neg.mean(axis=0)).astype(np.float32)
    w_hat = p_perp @ np.linalg.solve(cov, delta_mu)
    w_norm = float(np.linalg.norm(w_hat))
    if w_norm > 1e-6:
        w_hat = (w_hat / w_norm * 1.5).astype(np.float32)
    neg_sc = neg @ w_hat
    b_hat = float(-np.percentile(neg_sc, 85))

    model.long_agg.titan_w_dir.copy_(torch.from_numpy(w_hat).to(device))
    model.long_agg.titan_b_dir.fill_(b_hat)

    audit: dict[str, Any] = {}
    for sp in splits:
        r = res_map[sp]
        l2_s = np.linalg.norm(r, axis=-1)
        dir_s = np.maximum(0.0, l2_s + (r @ w_hat + b_hat))
        if sp == "S6_H_Sham":
            dir_s[:] = 0.0
        audit[sp] = {"mean_l2": round(float(l2_s.mean()), 4), "mean_dir": round(float(dir_s.mean()), 4), "p90_dir": round(float(np.percentile(dir_s, 90)), 4)}
    return {"bytes": 68, "w_norm": round(float(np.linalg.norm(w_hat)), 4), "b_dir": round(b_hat, 4), "placebo_11split": audit}


# ---------------------------------------------------------------------------
# 4. Pre-Collated Fast GPU Evaluator
# ---------------------------------------------------------------------------

def _precollate_eval_split_v180(
    rows: list[dict[str, Any]], fcache: _StrictGroupOOFFeatureCacheV170, device: torch.device,
    batch_size: int = 256, r0_only: bool = False, need_quote_scope: bool = True,
) -> list[tuple[np.ndarray, dict[str, torch.Tensor]]]:
    n = len(rows)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: len(str(rows[i].get("text", ""))))
    out = []
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        bk = _collate_v180_cpu(
            [rows[i] for i in idxs], fcache, rng=None, punct_jitter_prob=0.0,
            need_bpe=not r0_only, use_oof_charlm=False, need_quote_scope=need_quote_scope, include_meta=False,
        )
        out.append((np.asarray(idxs, dtype=np.int64), _h2d_batch_v180(bk, device)))
    return out


@torch.no_grad()
def predict_student_v180(
    model: MeguvizV180MesospherePrimeModel, fcache: _StrictGroupOOFFeatureCacheV170, texts: list[str],
    device: torch.device, batch_size: int = 256, outer_steps: int = 4, r0_only: bool = False,
    use_amp: bool = True, amp_dtype: torch.dtype = torch.bfloat16,
    precollated: list[tuple[np.ndarray, dict[str, torch.Tensor]]] | None = None,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(texts)
    if n == 0:
        return {}
    keys = ["logit_ai_r0", "logit_promo_r0", "p_defer_ai_r0", "p_defer_pr_r0", "p_apd_safe"]
    if not r0_only:
        keys += ["logit_ai_r1", "logit_promo_r1", "logit_ai", "logit_promo", "delta_hop"]
        for k in range(1, outer_steps + 1):
            keys += [f"logit_ai_t{k}", f"logit_promo_t{k}", f"u_halt_t{k}"]
    out: dict[str, np.ndarray] = {k: np.zeros((n,), dtype=np.float32) for k in keys}
    hop_w_arr = np.zeros((n, 3), dtype=np.float32) if not r0_only else None

    batches = precollated if precollated is not None else _precollate_eval_split_v180(
        [{"text": t} for t in texts], fcache, device, batch_size=batch_size, r0_only=r0_only, need_quote_scope=model.use_discourse_ops
    )
    amp_en = bool(use_amp and device.type == "cuda")
    for idxs_np, bk in batches:
        with torch.amp.autocast("cuda", enabled=amp_en, dtype=amp_dtype):
            if r0_only:
                res = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
            else:
                res = model(
                    bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                    bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                    bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                    outer_steps=outer_steps,
                )
        present = [k for k in keys if k in res]
        if present:
            st_np = torch.stack([res[k].float() for k in present], dim=0).cpu().numpy()
            for ki, k in enumerate(present):
                out[k][idxs_np] = st_np[ki]
        if hop_w_arr is not None and "hop_witness" in res:
            hop_w_arr[idxs_np] = res["hop_witness"].float().cpu().numpy()
    if hop_w_arr is not None:
        out["hop_witness"] = hop_w_arr
    return out


# ---------------------------------------------------------------------------
# 5. Main Training & Certification Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v1.8.0-MesospherePrime Unified Trainer")
    ap.add_argument("--v180-distill-pool", type=Path, default=None, help="v1.8.0 Super-Teacher 500K pool (with H7 deltas)")
    ap.add_argument("--v180-cal-pack", type=Path, default=None, help="v1.8.0 40K video-guarded cal_fit / cal_cert pack")
    ap.add_argument("--distill-pool", type=Path, default=None, help="Legacy fallback distill pool")
    ap.add_argument("--sibling-dir", type=Path, default=None)
    ap.add_argument("--gold-v2-dir", type=Path, default=None)
    ap.add_argument("--wave3-dir", type=Path, default=None)
    ap.add_argument("--v11-data-dir", type=Path, default=None)
    ap.add_argument("--v07-tokenizer", type=Path, default=None)
    ap.add_argument("--delta-dir", type=Path, default=None)
    ap.add_argument("--v04-data", type=Path, default=None)
    ap.add_argument("--extra-gold-pack", type=Path, default=None)
    ap.add_argument("--extra-cal-cert-pack", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--version", type=str, default="v1.8.0-Prime")
    ap.add_argument("--arch", type=str, default="prime", choices=sorted(ARCH_PRESETS_V180.keys()))

    # Architecture Toggles
    ap.add_argument("--use-ar-uloop", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-step-lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--step-lora-r", type=int, default=8)
    ap.add_argument("--use-delta-rule", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-b2b-hopfield", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-m6-ph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-m7-cnma-uisr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-discourse-ops", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lardo-w8-core", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pnbr-protect-tau", type=float, default=3.0)

    # Checkpoints & Warm-Start
    ap.add_argument("--init-r0-ckpt", type=Path, default=None)
    ap.add_argument("--save-r0-ckpt", type=Path, default=None)
    ap.add_argument("--freeze-r0", action="store_true")
    ap.add_argument("--init-from-fp16", type=Path, default=None)
    ap.add_argument("--wise-anchor-fp16", type=Path, default=None)
    ap.add_argument("--r0-teacher-blend", type=float, default=0.70, help="Born-Again R0 blend weight on v1.8.0 teacher when v171_dc logit exists")
    ap.add_argument("--puc-warmup-steps", type=int, default=0)
    ap.add_argument("--puc-shrink", type=float, default=0.95)
    ap.add_argument("--puc-noise", type=float, default=0.015)

    # Schedules
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--p1-steps", type=int, default=4000)
    ap.add_argument("--apd-steps", type=int, default=400)
    ap.add_argument("--p2-steps", type=int, default=4200)
    ap.add_argument("--p2-lr", type=float, default=1.0e-3)
    ap.add_argument("--stage2-frac", type=float, default=0.35)
    ap.add_argument("--p3-qat-steps", type=int, default=320)
    ap.add_argument("--qat-lr", type=float, default=4.0e-5)
    ap.add_argument("--skip-qat", action="store_true")
    ap.add_argument("--auto-ship-gate", action=argparse.BooleanOptionalAction, default=True)

    # v1.8.1 / v1.8.2 Anti-Dilution Synthetic Caps, Language Reserve, Natural-Anchored Deep & Pretrained RTD Stem
    ap.add_argument("--v04-cap", type=int, default=3500, help="Length-stratified cap on v04_confirmed_ai_plugin rows")
    ap.add_argument("--v08-synth-cap", type=int, default=3500, help="Length-stratified cap on v08_pack1_A_committee_synth_ai rows")
    ap.add_argument("--other-synth-cap", type=int, default=9000, help="Length-stratified cap on other confirmed_synth_ai rows")
    ap.add_argument("--en-synth-reserve", type=int, default=1500, help="Reserve EN/Latin-heavy synthetic AI rows inside synth cap (fixes M05/M06/P02)")
    ap.add_argument("--real-ai-upsample", type=int, default=4, help="Upsample factor for real Bilibili AI rows")
    ap.add_argument("--short-real-ai-upsample", type=int, default=6, help="Total upsample factor for short (<=65c) real Bilibili AI rows")
    ap.add_argument("--deep-natural-frac", type=float, default=0.65, help="Fraction of natural-stream rows inside Phase 2 Deep batch (prevents ER-DRO-R human drift)")
    ap.add_argument("--rtd-hf-id", type=str, default="hfl/chinese-electra-180g-small-discriminator", help="Pretrained ELECTRA-RTD HuggingFace backbone for arch=rtd")
    ap.add_argument("--rtd-vocab-size", type=int, default=8192, help="Pruned WordPiece vocab size for arch=rtd (<= 5.00 MiB)")
    ap.add_argument("--rtd-tokenizer-cache", type=Path, default=None, help="Optional cached pruned WordPiece tokenizer JSON path for arch=rtd")
    ap.add_argument("--rtd-freeze-steps", type=int, default=200, help="Phase 2a warm-freeze steps for pretrained RTD stem while core/heads align")
    ap.add_argument("--rtd-lr-mult", type=float, default=0.30, help="Differential LR multiplier on top pretrained RTD layer in Phase 2a")
    ap.add_argument("--rtd-llrd", type=float, default=0.85, help="Layer-wise LR decay factor across pretrained RTD layers (top->bottom)")
    ap.add_argument("--rtd-w8-top-layers", type=int, default=0, help="Keep top-K RTD layers in W8 inside MGVZ10 instead of W4 (e.g. 4 for Pro-RTD12)")
    ap.add_argument("--eba-min-w-r0", type=float, default=0.35, help="Minimum R0 weight floor in EBA-H fusion")
    ap.add_argument("--eba-min-w-deep", type=float, default=0.40, help="Minimum Deep weight floor in EBA-H fusion")
    ap.add_argument("--r0-kd-weight", type=float, default=0.75, help="Phase 1 R0 soft-KD weight from Super-Teacher array")
    ap.add_argument("--deep-kd-weight", type=float, default=0.80, help="Phase 2a Deep soft-KD weight from Super-Teacher array")
    ap.add_argument("--logit-huber-weight", type=float, default=0.06, help="Smooth Huber logit distillation weight on low-disagreement teacher consensus")
    # v2.0-ApexPrism Zero-Inference-Byte 64-d Ultra Manifold Alignment + Adaptive KD Temp + Optional Pro Budget
    ap.add_argument("--ultra-emb64-npy", type=Path, default=None, help="Optional FP16 (N, 64) Ultra/Bridge manifold .npy aligned with --v180-distill-pool")
    ap.add_argument("--ultra-feat-weight", type=float, default=0.15, help="Zero-inference-byte 64-d Cosine+RKD alignment loss weight")
    ap.add_argument("--adaptive-kd-temp", action=argparse.BooleanOptionalAction, default=True, help="Per-sample confidence-adaptive KD temp T in [1.5, 2.5]")
    ap.add_argument("--max-bootable-mib", type=float, default=5.0, help="Strict bootable ZIP cap (5.00 MiB for Nano; 9.50 MiB for pro_rtd12)")

    # Losses, H7 Process Supervision, M7 6-Stratum, M8 IUT, M9 Caps
    ap.add_argument("--use-tcbr-r", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cvar-alpha", type=float, default=0.06)
    ap.add_argument("--cvar-weight", type=float, default=0.08)
    ap.add_argument("--recall-floor-weight", type=float, default=0.14)
    ap.add_argument("--hop-margin-weight", type=float, default=0.08)
    ap.add_argument("--cnma-inv-weight", type=float, default=0.08)
    ap.add_argument("--h7-proc-weight", type=float, default=0.12)
    ap.add_argument("--r-echo-cap", type=float, default=0.50)
    ap.add_argument("--drv-fro-cap", type=float, default=6.0)
    ap.add_argument("--use-fmt-cf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fmt-cf-weight", type=float, default=0.10)
    ap.add_argument("--use-d02-paraphrase-cf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-promo-flip-cf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--promo-flip-weight", type=float, default=0.06)
    ap.add_argument("--use-cc-vrex", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cc-vrex-weight", type=float, default=0.10)
    ap.add_argument("--use-er-dro-r", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--longform-every", type=int, default=3)
    ap.add_argument("--fit-titanguard", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-kadane-focal-router", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-eba-h", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eba-pi-nat", type=float, default=0.05)
    ap.add_argument("--eba-m-pos-grid", type=str, default="4.0,5.5,7.0")
    ap.add_argument("--eba-m-neg-grid", type=str, default="4.0,5.5,7.0")
    ap.add_argument("--iut-alpha-max", type=float, default=0.015)
    ap.add_argument("--iut-max-fnr-stratum", type=float, default=0.015)

    # Turbo v3 Runtime
    ap.add_argument("--max-len", type=int, default=MAX_LEN_V140)
    ap.add_argument("--head-len", type=int, default=HEAD_LEN_V140)
    ap.add_argument("--long-char-trigger", type=int, default=300)
    ap.add_argument("--r0-drop-p", type=float, default=0.50)
    ap.add_argument("--charlm-drop-p", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--charlm-cache", type=Path, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    ap.add_argument("--compile-dynamic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--prefetch-workers", type=int, default=2)
    ap.add_argument("--no-rust-frontend", action="store_true")
    ap.add_argument("--p1-only", action="store_true", help="Train and save shared R0-Turbo v2 checkpoint then exit cleanly (enables MPS parallel tracks!)")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    phase_timings: dict[str, float] = {}
    t_phase = t_all
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = bool(args.amp_bf16 and device.type == "cuda")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or out_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Zero-Leakage Corpus + v1.8.0/v2.0.0 Distill Pool + 40K Video-Guarded Cal Pack
    has_legacy_dirs = all(
        p is not None and p.exists()
        for p in (args.sibling_dir, args.gold_v2_dir, args.wave3_dir, args.v11_data_dir)
    )
    if has_legacy_dirs:
        corpus = build_v140_superteacher_corpus(
            sibling_dir=args.sibling_dir, gold_v2_dir=args.gold_v2_dir, wave3_dir=args.wave3_dir,
            v11_dir=args.v11_data_dir, delta_dir=args.delta_dir, v04_data_path=args.v04_data,
            smoke_test=args.smoke_test, build_distill_pool=False,
        )
    else:
        assert args.v180_distill_pool is not None and args.v180_distill_pool.is_file(), (
            "Either provide all 4 legacy corpus dirs OR provide --v180-distill-pool & --v180-cal-pack!"
        )
        corpus = {
            "train_ai_pos": [], "train_hu_hard": [], "train_hu_natural": [], "train_promo_extra": [],
            "val_gold_v2": [], "test_gold_v2": [], "val_wave3": [], "val_promo_v11": [],
            "val_old_video_neg": [], "val_multilingual": [], "diag_god500": [], "stats": {"admitted_cf_pairs": 0},
        }
        print("[v2.0-StandalonePool] Legacy raw dirs omitted; training purely from --v180-distill-pool & --v180-cal-pack.", flush=True)
    blocked_sha = {
        text_sha16_v140(r["text"])
        for k in ("val_gold_v2", "test_gold_v2", "val_wave3", "val_promo_v11", "val_old_video_neg", "val_multilingual", "diag_god500")
        for r in corpus.get(k, [])
    }
    blocked_vid: set[str] = set()

    cal_fit_rows: list[dict[str, Any]] = []
    cal_cert_rows: list[dict[str, Any]] = []
    if args.v180_cal_pack is not None and args.v180_cal_pack.is_file():
        for cr in read_jsonl_any_v140(args.v180_cal_pack):
            ct = str(cr.get("text", "") or "").strip()
            if not ct:
                continue
            sh = str(cr.get("sha16") or text_sha16_v140(ct))
            blocked_sha.add(sh)
            vid = str(cr.get("video_id") or "").strip()
            if vid:
                blocked_vid.add(vid)
            ya_c = float(cr.get("y_ai", -1.0))
            if not (0.0 <= ya_c <= 1.0):
                continue
            item = {"text": ct, "y_ai": ya_c, "y_pr": float(cr.get("y_pr", 0.0)), "has_pr": float(cr.get("has_pr", 0.0))}
            if str(cr.get("cal_role", "cert")).lower() == "fit":
                cal_fit_rows.append(item)
            else:
                cal_cert_rows.append(item)
            if args.smoke_test and len(cal_fit_rows) >= 600 and len(cal_cert_rows) >= 600:
                break
        print(f"[v1.8.0-CalVidGuard] fit={len(cal_fit_rows):,}, cert={len(cal_cert_rows):,}, blocked_vids={len(blocked_vid):,}", flush=True)
    elif args.extra_cal_cert_pack is not None and args.extra_cal_cert_pack.is_file():
        for cr in read_jsonl_any_v140(args.extra_cal_cert_pack):
            ct = str(cr.get("text", "") or "").strip()
            if not ct:
                continue
            sh = text_sha16_v140(ct)
            if sh in blocked_sha:
                continue
            blocked_sha.add(sh)
            ya_c = float(cr.get("y_ai", cr.get("label_ai", -1.0)))
            if 0.0 <= ya_c <= 1.0:
                cal_cert_rows.append({"text": ct, "y_ai": ya_c, "y_pr": float(cr.get("y_pr", 0.0))})

    # Load primary `v180_superteacher_distill_pool.jsonl.gz` (with v1.8.2 Language-Stratified Synth Cap + Real-Bili Upsampling!)
    def _is_en_latin_heavy(txt: str) -> bool:
        n_c = len(txt)
        if n_c < 16:
            return False
        lat = sum(1 for ch in txt if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        return lat >= max(10, int(0.45 * n_c))

    def _cap_len_stratified(rows_in: list[dict[str, Any]], cap: int, r_rng: random.Random, en_reserve: int = 0) -> list[dict[str, Any]]:
        if cap <= 0 or len(rows_in) <= cap:
            return list(rows_in)
        sel: list[dict[str, Any]] = []
        pool_rem = list(rows_in)
        if en_reserve > 0:
            en_rows = [r for r in pool_rem if _is_en_latin_heavy(r["text"])]
            if en_rows:
                r_rng.shuffle(en_rows)
                take_en = min(int(en_reserve), cap // 3, len(en_rows))
                en_sel = en_rows[:take_en]
                en_ids = {id(x) for x in en_sel}
                sel.extend(en_sel)
                pool_rem = [r for r in pool_rem if id(r) not in en_ids]
        rem_cap = max(0, cap - len(sel))
        if rem_cap == 0 or not pool_rem:
            return sel[:cap]
        buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: [], 4: []}
        for row in pool_rem:
            L = len(row["text"])
            bi = 0 if L < 30 else (1 if L < 50 else (2 if L < 150 else (3 if L < 300 else 4)))
            buckets[bi].append(row)
        non_empty = [b for b in buckets.values() if b]
        per_b = max(1, rem_cap // max(1, len(non_empty)))
        rem: list[dict[str, Any]] = []
        for b in non_empty:
            r_rng.shuffle(b)
            sel.extend(b[:per_b])
            rem.extend(b[per_b:])
        if len(sel) < cap and rem:
            r_rng.shuffle(rem)
            sel.extend(rem[: cap - len(sel)])
        return sel[:cap]

    v180_pool: list[dict[str, Any]] = []
    if args.v180_distill_pool is not None and args.v180_distill_pool.is_file():
        raw_v04, raw_v08_synth, raw_other_synth, raw_real_ai, raw_other = [], [], [], [], []
        for raw_row_idx, r in enumerate(read_jsonl_any_v140(args.v180_distill_pool)):
            txt = str(r.get("text", "") or "").strip()
            if not txt:
                continue
            sh = str(r.get("sha16") or text_sha16_v140(txt))
            vid = str(r.get("video_id") or "").strip()
            if sh in blocked_sha or (vid and vid in blocked_vid):
                continue
            ya = float(r.get("y_ai", 0.0))
            yp = float(r.get("y_pr", 0.0))
            has_a = float(r.get("has_ai", 1.0 if 0.0 <= ya <= 1.0 else 0.0))
            has_p = float(r.get("has_pr", 1.0 if 0.0 <= yp <= 1.0 else 0.0))
            t_ai_ens = float(r.get("t_ai_ens", r.get("t_ai_9b", r.get("t_ai_lg", 0.0))))
            t_pr_ens = float(r.get("t_pr_ens", r.get("t_pr_9b", r.get("t_pr_lg", 0.0))))
            t_dc = r.get("t_ai_v171_dc")
            t_r0_tgt = float(args.r0_teacher_blend) * t_ai_ens + (1.0 - float(args.r0_teacher_blend)) * float(t_dc) if t_dc is not None else t_ai_ens
            dis = float(r.get("teacher_disagree", 0.0))
            tw = float(r.get("trust_weight", 1.0))
            tier = str(r.get("tier", "T1"))
            orig = str(r.get("origin_type", "") or "").lower()
            src = str(r.get("eff_ai_source", "") or "").lower()
            is_v04 = "v04_confirmed_ai_plugin" in src
            is_v08_s = "v08_pack1_a_committee_synth" in src
            explicit_hw = float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else None
            is_synth_ai = (has_a > 0.5 and ya >= 0.5) and (is_v04 or is_v08_s or ("synth" in orig))
            is_real_ai = (has_a > 0.5 and ya >= 0.70) and (not is_synth_ai) and (explicit_hw is None or explicit_hw > 0.5)
            is_real_t0 = (tier == "T0_DIAMOND_GOLD") and (not is_synth_ai) and ("v04" not in src)

            kd_w = tw * math.exp(-0.12 * abs(dis)) if not is_real_t0 else tw
            # Trust 12-teacher soft labels strongly on T1/synthetic; respect explicit `hard_w=0.0` on soft-KD-only rows!
            if explicit_hw is not None:
                hard_w = explicit_hw
            else:
                hard_w = 1.0 if is_real_t0 else (0.35 if is_synth_ai else 0.55)
            t_conf = 1.0 if abs(dis) < 1.25 else max(0.25, math.exp(-0.35 * (abs(dis) - 1.25)))
            is_ml_banter = ("pre_llm" in src) or ("packa" in src) or ("packh" in src) or ("packj" in src) or any(0x3040 <= ord(c) <= 0x30FF for c in txt[:120])
            # v1.8.1 Fix: NEVER upsample teacher-disagreed noisy synthetic positives or hard_w=0 soft-KD rows into hard_frontier!
            is_hard_neg = (has_a > 0.5 and ya <= 0.25 and t_ai_ens >= 0.5) and (explicit_hw is None or explicit_hw > 0.5)
            is_hard_fn = is_real_ai and (ya >= 0.70 and t_ai_ens <= -0.3)
            is_hard = is_hard_neg or is_hard_fn or ((not is_synth_ai) and dis >= 1.4)
            is_long = (len(txt) >= 220) or bool(r.get("is_hybrid_mixed", False))
            g_idx = 2 if is_hard else (3 if is_long else (4 if is_ml_banter else (1 if is_real_t0 else 0)))
            row_obj = {
                "text": txt, "y_ai": max(0.0, min(1.0, ya)) if has_a > 0.5 else 0.0,
                "y_pr": max(0.0, min(1.0, yp)) if has_p > 0.5 else 0.0,
                "has_ai": has_a, "has_pr": has_p, "has_teacher": 1.0, "kd_w": kd_w,
                "hard_w": hard_w, "teacher_conf": t_conf, "teacher_dis": abs(dis), "_emb64_idx": raw_row_idx,
                "t_ai_lg": t_ai_ens, "t_ai_r0": t_r0_tgt, "t_pr_lg": t_pr_ens,
                "h7_delta_t": float(r.get("h7_delta_t", 0.0)), "has_h7": 1.0 if ("h7_delta_t" in r) else 0.0,
                "hard_neg": 1.0 if is_hard_neg else 0.0,
                "hard_fn": 1.0 if is_hard_fn else 0.0,
                "trust_neg": 1.0 if (has_a > 0.5 and ya <= 0.20 and is_real_t0) else 0.0,
                "era5": int(r.get("era5", -1)), "sub4": int(r.get("sub4", -1)), "_dro_g": g_idx,
                "_is_synth_ai": is_synth_ai, "_is_real_ai": is_real_ai,
            }
            if is_v04:
                raw_v04.append(row_obj)
            elif is_v08_s:
                raw_v08_synth.append(row_obj)
            elif is_synth_ai:
                raw_other_synth.append(row_obj)
            elif is_real_ai:
                raw_real_ai.append(row_obj)
            else:
                raw_other.append(row_obj)
            if args.smoke_test and (len(raw_v04) + len(raw_v08_synth) + len(raw_other_synth) + len(raw_real_ai) + len(raw_other)) >= 600:
                break

        cap_rng = random.Random(args.seed + 181)
        sel_v04 = _cap_len_stratified(raw_v04, int(args.v04_cap), cap_rng, en_reserve=min(400, int(args.en_synth_reserve) // 3))
        sel_v08 = _cap_len_stratified(raw_v08_synth, int(args.v08_synth_cap), cap_rng, en_reserve=min(400, int(args.en_synth_reserve) // 3))
        sel_oth_s = _cap_len_stratified(raw_other_synth, int(args.other_synth_cap), cap_rng, en_reserve=int(args.en_synth_reserve))
        up_real: list[dict[str, Any]] = []
        n_up_std = max(1, int(args.real_ai_upsample))
        n_up_sh = max(n_up_std, int(args.short_real_ai_upsample))
        for rr in raw_real_ai:
            k_rep = n_up_sh if len(rr["text"]) <= 65 else n_up_std
            up_real.extend([rr] * k_rep)
        v180_pool = raw_other + sel_v04 + sel_v08 + sel_oth_s + up_real
        cap_rng.shuffle(v180_pool)
        n_synth_kept = len(sel_v04) + len(sel_v08) + len(sel_oth_s)
        n_synth_raw = len(raw_v04) + len(raw_v08_synth) + len(raw_other_synth)
        print(
            f"[v1.8.1-AntiDilutionPool] Loaded {len(v180_pool):,} zero-leak rows | "
            f"SynthAI capped {n_synth_raw:,}->{n_synth_kept:,} (v04={len(sel_v04):,}, v08={len(sel_v08):,}, oth={len(sel_oth_s):,}) | "
            f"RealBiliAI upsampled {len(raw_real_ai):,}->{len(up_real):,} | Human/Other={len(raw_other):,}",
            flush=True,
        )
    elif args.distill_pool is not None and args.distill_pool.is_file():
        v180_pool = _load_v140_distill_pool(args.distill_pool, blocked_sha, smoke_test=args.smoke_test)
        for r in v180_pool:
            is_h = (r.get("frontier_gap", 0.0) >= 1.3 or r.get("hard_neg", 0.0) > 0.5)
            is_ml = any(0x3040 <= ord(c) <= 0x30FF for c in r["text"][:120]) or ("哈哈" in r["text"] or "[doge]" in r["text"])
            r["_dro_g"] = 2 if is_h else (3 if len(r["text"]) >= 220 else (4 if is_ml else 0))
            r.setdefault("h7_delta_t", 0.0); r.setdefault("has_h7", 0.0)

    gold_pos, gold_hd, gold_nat, gold_pr = corpus["train_ai_pos"], corpus["train_hu_hard"], corpus["train_hu_natural"], corpus["train_promo_extra"]
    for r in gold_pos + gold_hd + gold_nat + gold_pr:
        r["_dro_g"] = 1
        r["trust_neg"] = 1.0 if (float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 0.0)) <= 0.25) else 0.0
        r.setdefault("h7_delta_t", 0.0); r.setdefault("has_h7", 0.0)

    if args.extra_gold_pack is not None and args.extra_gold_pack.is_file() and (args.v180_distill_pool is None):
        for er in read_jsonl_any_v140(args.extra_gold_pack):
            et = str(er.get("text", "") or "").strip()
            if not et or text_sha16_v140(et) in blocked_sha:
                continue
            ya = float(er.get("y_ai", er.get("label_ai", -1.0)))
            if not (0.0 <= ya <= 1.0):
                continue
            v180_pool.append({
                "text": et, "y_ai": ya, "y_pr": max(0.0, float(er.get("y_pr", 0.0))),
                "has_ai": 1.0, "has_pr": float(er.get("has_pr", 0.0)), "has_teacher": 0.0, "kd_w": 1.0,
                "t_ai_lg": 0.0, "t_ai_r0": 0.0, "t_pr_lg": 0.0, "h7_delta_t": 0.0, "has_h7": 0.0,
                "hard_neg": 0.0, "hard_fn": 0.0, "trust_neg": 1.0 if ya <= 0.20 else 0.0,
                "era5": int(er.get("era5", -1)), "sub4": int(er.get("sub4", -1)),
                "_dro_g": 3 if len(et) >= 220 else 1,
            })
            if args.smoke_test and len(v180_pool) >= 800:
                break

    all_train = v180_pool + gold_pos + gold_hd + gold_nat + gold_pr
    export_tok_path: Path | None = args.v07_tokenizer
    rtd_keep_orig_ids: list[int] | None = None
    if bool(ARCH_PRESETS_V180[args.arch].get("rtd_stem", False)):
        rtd_tok_target = args.rtd_tokenizer_cache if (args.rtd_tokenizer_cache is not None and not args.smoke_test) else (out_dir / "electra_rtd_wordpiece_10k.json")
        export_tok_path, rtd_keep_orig_ids = build_pruned_electra_rtd_tokenizer(
            args.rtd_hf_id,
            [r["text"] for r in all_train],
            rtd_tok_target,
            vocab_size=int(args.rtd_vocab_size),
            max_scan_texts=4000 if args.smoke_test else 60000,
        )
        print(f"[v1.8.2-RTD-Tok] Pruned WordPiece vocab={len(rtd_keep_orig_ids)} from {args.rtd_hf_id} -> {export_tok_path}", flush=True)
    assert export_tok_path is not None and export_tok_path.is_file(), "--v07-tokenizer is required for non-RTD architectures!"
    tokenizer = BiliPickyBPETokenizer(export_tok_path)
    phase_timings["startup_corpus_sec"] = round(time.time() - t_phase, 2)
    t_phase = time.time()

    # 2. 3-Fold Group-OOF CharLM (cached — supports BOTH dict and 3-tuple pickle caches!)
    charlm_loaded = False
    if args.charlm_cache is not None and args.charlm_cache.is_file() and (not args.smoke_test):
        try:
            with args.charlm_cache.open("rb") as cf_f:
                c_obj = pickle.load(cf_f)
            if isinstance(c_obj, dict):
                fold_lms, text_to_fold, full_charlm = c_obj["fold_lms"], c_obj["text_to_fold"], c_obj["full_charlm"]
            else:
                fold_lms, text_to_fold, full_charlm = c_obj
            charlm_loaded = True
            print(f"[v1.8.0 CharLM Cache HIT] Loaded {args.charlm_cache}", flush=True)
        except Exception as e:
            print(f"[v1.8.0 CharLM Cache WARN] {e}; rebuilding...", flush=True)
    if not charlm_loaded:
        lm_rows = gold_pos + gold_hd + gold_nat + v180_pool[: (300 if args.smoke_test else 90000)]
        fold_lms, text_to_fold, full_charlm = fit_group_oof_charlm_v150(
            [r["text"] for r in lm_rows], np.array([1 if float(r.get("y_ai", 0.0)) >= 0.5 else 0 for r in lm_rows], np.int32),
            [r.get("group_id") for r in lm_rows], n_folds=3,
            min_counts=(2, 3, 4) if args.smoke_test else (3, 5, 7),
            max_order_keys=(3000, 1200, 600) if args.smoke_test else (22000, 16000, 10000), seed=args.seed,
        )
        if args.charlm_cache is not None and (not args.smoke_test):
            args.charlm_cache.parent.mkdir(parents=True, exist_ok=True)
            with args.charlm_cache.open("wb") as cf_f:
                pickle.dump({"fold_lms": fold_lms, "text_to_fold": text_to_fold, "full_charlm": full_charlm}, cf_f)

    # 3. Build `v1.8.0 MesospherePrime` Model + Cache
    model = MeguvizV180MesospherePrimeModel(
        arch=args.arch, vocab_size=tokenizer.vocab_size, max_len=args.max_len, head_len=args.head_len,
        use_discourse_ops=bool(args.use_discourse_ops), use_ar_uloop=bool(args.use_ar_uloop),
        use_step_lora=bool(args.use_step_lora), step_lora_r=int(args.step_lora_r),
        use_delta_rule=bool(args.use_delta_rule), use_b2b_hopfield=bool(args.use_b2b_hopfield),
        use_m6_ph=bool(args.use_m6_ph), use_m7_cnma_uisr=bool(args.use_m7_cnma_uisr),
        lardo_w8_core=bool(args.lardo_w8_core), pnbr_protect_tau=float(args.pnbr_protect_tau),
        rtd_w8_top_layers=int(args.rtd_w8_top_layers),
    ).to(device)
    era_grl = OfflineEraGRLHead(AI_END_V130, NUM_ERAS_V122).to(device)
    # v2.0-ApexPrism Zero-Inference-Byte 64-d Ultra Manifold Projectors (external to `model` -> 0 bytes / 0 ms at ONNX export!)
    ultra_emb64_table: torch.Tensor | None = None
    r0_emb64_proj: torch.nn.Module | None = None
    deep_emb64_proj: torch.nn.Module | None = None
    if args.ultra_emb64_npy is not None and args.ultra_emb64_npy.is_file() and float(args.ultra_feat_weight) > 0.0:
        emb_np = np.load(args.ultra_emb64_npy)
        if emb_np.ndim == 2 and int(emb_np.shape[1]) == 64:
            ultra_emb64_table = torch.from_numpy(np.ascontiguousarray(emb_np, dtype=np.float16)).to(device)
            r0_emb64_proj = torch.nn.Linear(32, 64).to(device)
            deep_emb64_proj = torch.nn.Linear(AI_END_V130, 64).to(device)
            print(f"[v2.0-UltraManifold] Loaded zero-byte 64-d table {args.ultra_emb64_npy.name} shape={tuple(ultra_emb64_table.shape)} w={args.ultra_feat_weight}", flush=True)

    fcache = _StrictGroupOOFFeatureCacheV170(
        tokenizer, max_len=args.max_len, head_len=args.head_len,
        engram_buckets=model.engram_buckets, r0_b2=model.r0_b2, r0_b3=model.r0_b3,
        use_local_charlm=True, use_rust=not bool(args.no_rust_frontend),
    )
    fcache.set_group_oof_charlm(fold_lms, text_to_fold, full_charlm)
    phase_timings["charlm_sec"] = round(time.time() - t_phase, 2)

    warm_loaded_keys: set[str] = set()
    rtd_load_info: dict[str, Any] = {}
    if model.use_rtd_stem and rtd_keep_orig_ids is not None and (args.init_from_fp16 is None or not args.init_from_fp16.is_file()):
        rtd_load_info = model.load_pretrained_electra_rtd_stem(args.rtd_hf_id, rtd_keep_orig_ids)
        print(f"[v1.8.2-RTD-Stem] Loaded pretrained ELECTRA RTD stem: {rtd_load_info}", flush=True)
    if args.init_from_fp16 is not None and args.init_from_fp16.is_file():
        w_sd = torch.load(args.init_from_fp16, map_location="cpu", weights_only=True)
        cur_sd = model.state_dict()
        for k, v in w_sd.items():
            if k in cur_sd and tuple(cur_sd[k].shape) == tuple(v.shape):
                cur_sd[k].copy_(v.to(cur_sd[k].dtype))
                warm_loaded_keys.add(k)
        print(f"[v1.8.0-WarmStart] Loaded {len(warm_loaded_keys)}/{len(cur_sd)} matching tensors", flush=True)

    if args.init_r0_ckpt is not None and args.init_r0_ckpt.is_file():
        r0_sd = torch.load(args.init_r0_ckpt, map_location="cpu", weights_only=True)
        model.rung0.load_state_dict(r0_sd, strict=False)
        print(f"[v1.8.0-R0] Loaded frozen R0-Turbo v2 from {args.init_r0_ckpt}", flush=True)

    compiled_ok = model.enable_torch_compile(mode=args.compile_mode, dynamic=bool(args.compile_dynamic)) if (args.compile and device.type == "cuda") else False
    tot_p = sum(p.numel() for p in model.parameters())
    print(
        f"[v1.8.0-MesospherePrime] ver={args.version} arch={args.arch} H={model.dim} d_kv={model.core.d_kv} "
        f"R0(H={model.r0_hid},stg={model.r0_stages},b2={model.r0_b2},b3={model.r0_b3}) b2b={model.use_b2b_hopfield} "
        f"rust_fe={fcache.rust_fe is not None} compile={compiled_ok} amp_bf16={use_amp} params={tot_p:,} gpu={gpu_name}",
        flush=True,
    )

    # Build 5-group ER-DRO-R pools + v1.8.1 Medium-Long Human Armor pool (destroys len>=50 shortcut!)
    grp_pools = [[r for r in all_train if int(r.get("_dro_g", 0)) == g] or all_train for g in range(5)]
    dro = ExcessRiskGroupDROR5()
    d_promo = [r for r in all_train if float(r.get("y_pr", 0.0)) >= 0.5 or float(r.get("t_pr_lg", -5.0)) >= 0.5] or all_train
    medlong_hu = [
        r for r in all_train
        if float(r.get("has_ai", 1.0)) > 0.5
        and float(r.get("hard_w", 1.0)) > 0.5
        and float(r.get("y_ai", 1.0)) <= 0.20
        and float(r.get("t_ai_lg", -5.0)) <= -0.5
        and len(r["text"]) >= 45
    ] or [r for r in all_train if float(r.get("has_ai", 1.0)) > 0.5 and float(r.get("y_ai", 1.0)) <= 0.20 and len(r["text"]) >= 45] or all_train
    print(
        f"[v1.8.1-Pools] grp_sizes={[len(g) for g in grp_pools]} | medlong_hu(>=45c)={len(medlong_hu):,} | promo={len(d_promo):,}",
        flush=True,
    )

    def _sample_natural_r0_batch(bs_n: int) -> list[dict[str, Any]]:
        n_nat, n_gold, n_mlh, n_ml = int(bs_n * 0.42), int(bs_n * 0.18), int(bs_n * 0.18), int(bs_n * 0.10)
        n_pr = max(4, bs_n - n_nat - n_gold - n_mlh - n_ml)
        out_r = (
            rng.choices(all_train, k=n_nat)
            + rng.choices(grp_pools[1], k=n_gold)
            + rng.choices(medlong_hu, k=n_mlh)
            + rng.choices(grp_pools[4], k=n_ml)
            + rng.choices(d_promo, k=n_pr)
        )
        rng.shuffle(out_r)
        return out_r[:bs_n]

    def _sample_deep_batch(bs_n: int) -> list[dict[str, Any]]:
        if not args.use_er_dro_r:
            return _sample_natural_r0_batch(bs_n)
        # v1.8.2 Natural-Anchored Deep Batching: 65% natural-stream + 35% ER-DRO-R so Deep NEVER drifts from natural humans!
        nat_frac = max(0.0, min(0.95, float(args.deep_natural_frac)))
        n_nat_anchor = int(round(bs_n * nat_frac)) if nat_frac > 0.0 else 0
        dro_bs = max(0, bs_n - n_nat_anchor)
        out_r: list[dict[str, Any]] = []
        if n_nat_anchor > 0:
            for it in _sample_natural_r0_batch(n_nat_anchor):
                cp = dict(it); cp["dro_iw"] = 1.0
                out_r.append(cp)
        if dro_bs >= 10:
            n_pr_res = max(1, int(round(0.05 * dro_bs)))
            n_mlh_res = max(2, int(round(0.14 * dro_bs)))
            rem_bs = max(5, dro_bs - n_pr_res - n_mlh_res)
            counts = np.maximum(1, np.round(dro.q * rem_bs).astype(int))
            counts[0] += max(0, rem_bs - int(counts.sum()))
            for g in range(5):
                iw = dro.iw_for_group(g)
                for it in rng.choices(grp_pools[g], k=int(counts[g])):
                    cp = dict(it); cp["_dro_g"] = g; cp["dro_iw"] = iw
                    out_r.append(cp)
            for it in rng.choices(medlong_hu, k=n_mlh_res):
                cp = dict(it); cp["dro_iw"] = 1.0
                out_r.append(cp)
            for it in rng.choices(d_promo, k=n_pr_res):
                cp = dict(it); cp["dro_iw"] = 1.0
                out_r.append(cp)
        elif dro_bs > 0:
            out_r.extend(_sample_natural_r0_batch(dro_bs))
        rng.shuffle(out_r)
        return out_r[:bs_n]

    eval_bs = min(64, args.eval_batch_size) if args.smoke_test else int(args.eval_batch_size)
    val_g2 = corpus.get("val_gold_v2", [])
    val_w3 = corpus.get("val_wave3", [])
    val_old = corpus.get("val_old_video_neg", [])
    val_ml = corpus.get("val_multilingual", [])
    has_cf = int(corpus.get("stats", {}).get("admitted_cf_pairs", 0)) > 0

    def _cosine_lr(step_i: int, total_s: int, peak_lr: float, warmup_s: int = 80, min_ratio: float = 0.05) -> float:
        w_s = min(warmup_s, max(1, total_s // 8))
        if step_i <= w_s:
            return peak_lr * float(step_i) / float(max(1, w_s))
        prog = min(1.0, float(step_i - w_s) / float(max(1, total_s - w_s)))
        return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _set_opt_lr(optimizer: torch.optim.Optimizer, new_lr: float) -> None:
        for g in optimizer.param_groups:
            g["lr"] = new_lr * float(g.get("lr_mult", 1.0))

    # Stratified high-resolution validation selection subset (~8K rows -> 10x lower R@P99 variance for Auto-Ship-Gate!)
    if len(cal_fit_rows) >= 200 or (len(cal_fit_rows) >= 16 and not val_g2):
        s_rng = random.Random(args.seed + 77)
        cf_pos = [r for r in cal_fit_rows if float(r.get("y_ai", 0.0)) >= 0.5]
        cf_neg = [r for r in cal_fit_rows if float(r.get("y_ai", 0.0)) < 0.5]
        s_rng.shuffle(cf_pos); s_rng.shuffle(cf_neg)
        extra_val = (val_g2 + val_w3 + val_old + val_ml) if (not args.smoke_test) else []
        val_sel_rows = cf_pos[: (40 if args.smoke_test else len(cf_pos))] + cf_neg[: (120 if args.smoke_test else 5500)] + extra_val
        s_rng.shuffle(val_sel_rows)
    else:
        val_sel_rows = val_g2
    pre_val_r0 = _precollate_eval_split_v180(val_sel_rows, fcache, device, batch_size=eval_bs, r0_only=True)
    pre_val_dp = _precollate_eval_split_v180(val_sel_rows, fcache, device, batch_size=eval_bs, r0_only=False, need_quote_scope=model.use_discourse_ops)

    def _eval_quick(r0_only: bool = False, outer_steps: int = 4) -> dict[str, float]:
        if not val_sel_rows:
            return {"sel_obj": 0.0, "pr": 0.0}
        p = predict_student_v180(
            model, fcache, [r["text"] for r in val_sel_rows], device, batch_size=eval_bs, outer_steps=outer_steps,
            r0_only=r0_only, use_amp=use_amp, amp_dtype=amp_dtype, precollated=pre_val_r0 if r0_only else pre_val_dp,
        )
        y_v = np.array([int(r.get("y_ai", 0.0) >= 0.5) for r in val_sel_rows], dtype=np.int32)
        lens_v = np.array([len(r["text"]) for r in val_sel_rows], dtype=np.int32)
        key = "logit_ai_r0" if r0_only else f"logit_ai_t{outer_steps}"
        m = _eval_bin(y_v, p[key])
        res = {"sel_obj": round(0.50 * m["pr"] + 0.25 * m["r95"] + 0.25 * m["r99"], 5), "pr": m["pr"], "r95": m["r95"], "r99": m["r99"]}
        # v1.8.1 Telemetry: separate Short (<50c) vs MedLong (>=50c) PR so any length shortcut is spotted immediately!
        sh_m, ml_m = (lens_v < 50), (lens_v >= 50)
        if sh_m.any() and y_v[sh_m].sum() >= 3 and (y_v[sh_m] == 0).sum() >= 3:
            res["sh_pr"] = round(float(average_precision_score(y_v[sh_m], p[key][sh_m])), 4)
        if ml_m.any() and y_v[ml_m].sum() >= 3 and (y_v[ml_m] == 0).sum() >= 3:
            res["ml_pr"] = round(float(average_precision_score(y_v[ml_m], p[key][ml_m])), 4)
        if not r0_only and outer_steps >= 4:
            m1 = _eval_bin(y_v, p["logit_ai_t1"])
            p_t1 = expit(np.clip(p["logit_ai_t1"], -20, 20))
            d14 = p[f"logit_ai_t{outer_steps}"] - p["logit_ai_t1"]
            res.update({"t1_pr": m1["pr"], "t4_minus_t1_pr": round(m["pr"] - m1["pr"], 4), "B_cert": round(float(np.mean((y_v - p_t1) * d14) - 0.125 * np.mean(d14 ** 2)), 5)})
            if "u_halt_t1" in p:
                res["u_t1_med"] = round(float(np.median(p["u_halt_t1"])), 4)
        return res

    bs = 64 if args.smoke_test else int(args.batch_size)
    p1_steps = 4 if args.smoke_test else int(args.p1_steps)
    apd_steps = 4 if args.smoke_test else int(args.apd_steps)
    p2_steps = 20 if args.smoke_test else int(args.p2_steps)
    p3_steps = 4 if args.smoke_test else (0 if args.skip_qat else int(args.p3_qat_steps))

    # -----------------------------------------------------------------------
    # Phase 1: Full Natural-Stream Born-Again `R0-Turbo v2` (Cosine LR + TCBR-R + CF Mirrors) + Detached `APD-v2`
    # -----------------------------------------------------------------------
    t_phase = time.time()
    best_r0_obj = -1e9
    if args.init_r0_ckpt is None or not args.init_r0_ckpt.is_file():
        r0_peak_lr = 1.6e-3
        r0_opt_params = list(model.rung0.parameters()) + (list(r0_emb64_proj.parameters()) if r0_emb64_proj is not None else [])
        opt1 = _make_adamw([{"params": r0_opt_params, "lr": r0_peak_lr, "weight_decay": 0.01}], device)
        best_r0_sd = {k: v.detach().cpu().clone() for k, v in model.rung0.state_dict().items()}
        n_pw_p1 = 0 if args.smoke_test else max(0, int(args.prefetch_workers))
        p1_pool = ThreadPoolExecutor(max_workers=n_pw_p1) if n_pw_p1 > 0 else None
        q_p1: deque = deque()

        def _sub_p1(st_i: int):
            b_r = _sample_natural_r0_batch(bs)
            if p1_pool is not None:
                return p1_pool.submit(_collate_v180_cpu, b_r, fcache, random.Random(args.seed + 90000 + st_i), 0.10, False, True, False, True)
            return _collate_v180_cpu(b_r, fcache, rng, 0.10, False, True, False, True)

        for si in range(1, min(p1_steps + 1, 1 + max(1, n_pw_p1 * 2))):
            q_p1.append((si, _sub_p1(si)))

        for step in range(1, p1_steps + 1):
            _, fut1 = q_p1.popleft()
            bk1_cpu = fut1.result() if p1_pool is not None else fut1
            nxt1 = step + max(1, n_pw_p1 * 2)
            if nxt1 <= p1_steps:
                q_p1.append((nxt1, _sub_p1(nxt1)))
            model.train()
            _set_opt_lr(opt1, _cosine_lr(step, p1_steps, r0_peak_lr, warmup_s=min(120, max(2, p1_steps // 10))))
            bk = _h2d_batch_v180(bk1_cpu, device)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                r0 = model.forward_r0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
                z_r0 = r0["logit_ai_r0"].float()
                ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
                hw_ai = ai_v.float() * bk["hard_w"]
                loss_ai = (F.binary_cross_entropy_with_logits(z_r0, bk["y_ai"], reduction="none") * hw_ai).sum() / hw_ai.sum().clamp_min(1.0)
                loss_pr = (F.binary_cross_entropy_with_logits(r0["logit_promo_r0"].float(), bk["y_pr"], reduction="none") * pr_v.float()).sum() / pr_v.float().sum().clamp_min(1.0)
                has_t = (bk["has_teacher"] > 0.5) & ai_v
                if args.adaptive_kd_temp:
                    t_kd_r0 = (1.5 + 0.8 * (bk["teacher_dis"] - 0.40).clamp_min(0.0)).clamp(1.5, 2.5)
                    kd_sc_r0 = (t_kd_r0 / 1.5).pow(2)
                else:
                    t_kd_r0 = 1.5
                    kd_sc_r0 = 1.0
                l_kd = (F.binary_cross_entropy_with_logits(z_r0 / t_kd_r0, torch.sigmoid(bk["t_ai_r0"] / t_kd_r0), reduction="none") * kd_sc_r0 * has_t.float() * bk["kd_w"]).sum() / has_t.float().sum().clamp_min(1.0)
                tc_w = has_t.float() * bk["teacher_conf"]
                l_hub_r0 = (F.smooth_l1_loss(z_r0.clamp(-7.0, 7.0), bk["t_ai_r0"].clamp(-7.0, 7.0), reduction="none") * tc_w).sum() / tc_w.sum().clamp_min(1.0)
                has_t_any = (bk["has_teacher"] > 0.5).float()
                l_kd_pr_r0 = (F.binary_cross_entropy_with_logits(r0["logit_promo_r0"].float() / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t_any).sum() / has_t_any.sum().clamp_min(1.0)
                l_inv = _compute_6stratum_m7_y0_loss(z_r0, bk["y_ai"], ai_v & (bk["hard_w"] > 0.5), bk["m7_surf"])
                l_emb_r0 = _manifold_align_loss_v200(r0_emb64_proj, r0["z_char"][:, :32], ultra_emb64_table, bk.get("emb64_idx")) if r0_emb64_proj is not None else torch.zeros((), device=device, dtype=torch.float32)
                l_tcbr_r0 = torch.zeros((), device=device, dtype=torch.float32)
                if args.use_tcbr_r:
                    hu_m = ai_v & (bk["hard_w"] > 0.5) & (bk["y_ai"] <= 0.20)
                    tr_m, un_m = hu_m & (bk["trust_neg"] > 0.5), hu_m & (bk["trust_neg"] <= 0.5)
                    k_c = max(2, int(math.ceil(0.05 * len(z_r0))))
                    top_tr = torch.topk(torch.where(tr_m, z_r0, torch.full_like(z_r0, -1e9)), k=min(k_c, len(z_r0)), largest=True).values
                    l_tr = F.softplus(top_tr + 1.5).clamp_max(4.0).mean() * (tr_m.sum() >= 4).float()
                    l_un = (4.0 * torch.sigmoid((z_r0 + 1.0) * 0.5) * un_m.float()).sum() / un_m.float().sum().clamp_min(1.0)
                    l_tcbr_r0 = 0.04 * (0.75 * l_tr + 0.25 * l_un)
                err_ai = ((z_r0.detach() >= 0.0).float() != (bk["y_ai"] >= 0.5).float()).float()
                err_pr = ((r0["logit_promo_r0"].detach() >= 0.0).float() != (bk["y_pr"] >= 0.5).float()).float()
                ai_def_w = (ai_v & (bk["hard_w"] > 0.5)).float()
                l_def = 0.20 * ((F.binary_cross_entropy_with_logits(r0["defer_ai_r0_logit"].float(), err_ai, reduction="none") * ai_def_w).sum() / ai_def_w.sum().clamp_min(1.0)
                                + (F.binary_cross_entropy_with_logits(r0["defer_pr_r0_logit"].float(), err_pr, reduction="none") * pr_v.float()).sum() / pr_v.float().sum().clamp_min(1.0))
                loss = loss_ai + 0.60 * loss_pr + float(args.r0_kd_weight) * l_kd + float(args.logit_huber_weight) * l_hub_r0 + 0.30 * l_kd_pr_r0 + 0.06 * l_inv + float(args.ultra_feat_weight) * l_emb_r0 + l_tcbr_r0 + l_def
                if has_cf and step % 4 == 0:
                    ch = sample_cf_mirror_batch_v140(corpus, 4 if args.smoke_test else 16, rng)
                    if ch:
                        n_cf = len(ch)
                        bk_cf = _h2d_batch_v180(_collate_v180_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, include_meta=False, need_bpe=False), device)
                        r0_cf = model.forward_r0(bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"])
                        pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                        loss = loss + 0.14 * (F.softplus(1.6 - (r0_cf["logit_ai_r0"][:n_cf].float() - r0_cf["logit_ai_r0"][n_cf:].float())) * pw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(r0_opt_params, 2.0)
            opt1.step()
            if step == p1_steps or step % max(1, p1_steps // 4) == 0:
                ev = _eval_quick(r0_only=True)
                if ev["sel_obj"] >= best_r0_obj:
                    best_r0_obj = ev["sel_obj"]
                    best_r0_sd = {k: v.detach().cpu().clone() for k, v in model.rung0.state_dict().items()}
                print(f"  [Phase1-R0Turbo step={step}/{p1_steps}] loss={loss.item():.4f} {ev}", flush=True)
        if p1_pool is not None:
            p1_pool.shutdown(wait=False)
        model.rung0.load_state_dict({k: v.to(device) for k, v in best_r0_sd.items()})
        if args.save_r0_ckpt is not None:
            args.save_r0_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_r0_sd, args.save_r0_ckpt)
            print(f"[v1.8.0-R0] Saved shared R0-Turbo v2 -> {args.save_r0_ckpt} (best_obj={best_r0_obj:.5f})", flush=True)
        if args.p1_only:
            print(f"[v1.8.0-P1-ONLY DONE] elapsed={time.time()-t_all:.1f}s | best_r0_obj={best_r0_obj:.5f}", flush=True)
            return
    else:
        best_r0_obj = _eval_quick(r0_only=True)["sel_obj"]
        if args.p1_only:
            return

    if args.freeze_r0:
        for p in model.rung0.parameters():
            p.requires_grad_(False)
        model.rung0.eval()

    opt_apd = _make_adamw([{"params": list(model.apd_exit_head.parameters()), "lr": 2.0e-3, "weight_decay": 0.01}], device)
    for _ in range(apd_steps):
        model.train()
        bk = _h2d_batch_v180(_collate_v180_cpu(_sample_natural_r0_batch(bs), fcache, rng=rng, need_bpe=False), device)
        opt_apd.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            with torch.no_grad():
                r0_c = model.rung0(bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"])
            sup_n = bk["cf"][:, R0_STRUCT_DIM_V140 - 1].to(r0_c["z_char"].dtype)
            apd_lg = model.apd_exit_head(r0_c["z_char"][:, :32], r0_c["logit_ai_r0"], sup_n, bk["m7_surf"], bk["m6_ph"])
            ai_v = ((bk["has_ai"] > 0.5) & (bk["hard_w"] > 0.5)).float()
            y_safe = (bk["y_ai"] < 0.25).float()
            w_asym = torch.where(bk["y_ai"] >= 0.5, torch.full_like(y_safe, 4.0), torch.ones_like(y_safe)) * ai_v
            l_apd = (F.binary_cross_entropy_with_logits(apd_lg, y_safe, reduction="none") * w_asym).sum() / w_asym.sum().clamp_min(1.0)
        l_apd.backward()
        opt_apd.step()
    phase_timings["phase1_r0_and_apd_sec"] = round(time.time() - t_phase, 2)

    # -----------------------------------------------------------------------
    # Loss Builder (`B2b` Hard-Margin + `6-Stratum M7` + `H7` Process-Delta + `TCBR-R`)
    # -----------------------------------------------------------------------
    def _v180_loss(od: dict[str, Any], bk: dict[str, torch.Tensor], is_stage2: bool = False, in_qat: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        ai_v, pr_v = bk["has_ai"] > 0.5, bk["has_pr"] > 0.5
        iw = bk["dro_iw"] if args.use_er_dro_r else torch.ones_like(bk["y_ai"])
        y_ai, y_bin = bk["y_ai"], (bk["y_ai"] >= 0.5).float()
        has_t = (bk["has_teacher"] > 0.5) & ai_v
        lgs = od["logit_ai_steps"]
        z_last = lgs[-1].float()

        if not is_stage2:
            per_ai = F.binary_cross_entropy_with_logits(z_last, y_ai, reduction="none")
            hw_ai = ai_v.float() * iw * bk["hard_w"]
            loss = (per_ai * hw_ai).sum() / hw_ai.sum().clamp_min(1.0)
            loss = loss + 0.16 * (F.binary_cross_entropy_with_logits(od["logit_ai_r1"].float(), y_ai, reduction="none") * hw_ai).sum() / hw_ai.sum().clamp_min(1.0)
            if args.adaptive_kd_temp:
                t_kd = (1.5 + 0.8 * (bk["teacher_dis"] - 0.40).clamp_min(0.0)).clamp(1.5, 2.5)
                kd_sc = (t_kd / 1.5).pow(2)
            else:
                t_kd = 1.5
                kd_sc = 1.0
            l_kd = (F.binary_cross_entropy_with_logits(z_last / t_kd, torch.sigmoid(bk["t_ai_lg"] / t_kd), reduction="none") * kd_sc * has_t.float() * bk["kd_w"]).sum() / has_t.float().sum().clamp_min(1.0)
            tc_w = has_t.float() * bk["teacher_conf"]
            l_hub = (F.smooth_l1_loss(z_last.clamp(-7.0, 7.0), bk["t_ai_lg"].clamp(-7.0, 7.0), reduction="none") * tc_w).sum() / tc_w.sum().clamp_min(1.0)
            loss = loss + float(args.deep_kd_weight) * l_kd + float(args.logit_huber_weight) * l_hub
            if (not in_qat) and deep_emb64_proj is not None and ("emb_ai" in od):
                loss = loss + float(args.ultra_feat_weight) * _manifold_align_loss_v200(deep_emb64_proj, od["emb_ai"], ultra_emb64_table, bk.get("emb64_idx"))
            l_pr = (F.binary_cross_entropy_with_logits(od["logit_promo"].float(), bk["y_pr"], reduction="none") * pr_v.float()).sum() / pr_v.float().sum().clamp_min(1.0)
            has_t_any = (bk["has_teacher"] > 0.5).float()
            l_kd_pr = (F.binary_cross_entropy_with_logits(od["logit_promo"].float() / 1.5, torch.sigmoid(bk["t_pr_lg"] / 1.5), reduction="none") * has_t_any).sum() / has_t_any.sum().clamp_min(1.0)
            loss = loss + 0.55 * l_pr + 0.35 * l_kd_pr

            # Supervise Promo sub4 clusters (`hard_contact/affiliate/soft_shill/self_promo`) + Era-GRL invariance!
            sub4_m = (bk["sub4"] >= 0) & (bk["sub4"] < 4)
            if "promo_sub4_logit" in od and int(sub4_m.sum().item()) >= 2:
                loss = loss + 0.08 * F.cross_entropy(od["promo_sub4_logit"].float()[sub4_m], bk["sub4"][sub4_m])
            if (not in_qat) and ("emb_ai" in od):
                is_clean_hu = ai_v & (bk["hard_w"] > 0.5) & (y_ai <= 0.20)
                era_4 = torch.where(bk["era5"] >= 0, bk["era5"].clamp(max=3), bk["era5"])
                loss = loss + 0.04 * era_grl(od["emb_ai"], era_4, is_clean_hu, lam=0.25)

            # v1.8.1 Fix: Smooth calibrated BCE + Teacher KD on `B2b` Hopfield gap (replaces hard +/-1.2 hinge that collapsed Deep into a binary step!)
            if model.b2b_hopfield is not None and float(args.hop_margin_weight) > 0.0:
                hw = od["hop_witness"].float()
                e_h, e_a, d_gap = hw[:, 0], hw[:, 1], hw[:, 2]
                l_hop_h = (F.binary_cross_entropy_with_logits(d_gap * 2.0, y_ai, reduction="none") * hw_ai).sum() / hw_ai.sum().clamp_min(1.0)
                l_hop_kd = (F.binary_cross_entropy_with_logits(d_gap * 2.0, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t.float() * bk["kd_w"]).sum() / has_t.float().sum().clamp_min(1.0)
                l_hop_reg = 0.01 * (e_h.pow(2) + e_a.pow(2)).mean()
                loss = loss + float(args.hop_margin_weight) * (0.50 * l_hop_h + 0.50 * l_hop_kd + l_hop_reg)

            # 6-Stratum `M7 Y=0` Conditional Distribution Invariance (`ZH_s/m/l, JA_kana, EN_latin, Mixed`!)
            if float(args.cnma_inv_weight) > 0.0:
                loss = loss + float(args.cnma_inv_weight) * _compute_6stratum_m7_y0_loss(z_last, y_ai, ai_v & (bk["hard_w"] > 0.5), bk["m7_surf"])
        else:
            # Phase 2b: Exact 0-ULP Prefix-Frozen Protected `PNBR-R` + `H7` Layer-27 Process-Delta Supervision!
            per_ai = F.binary_cross_entropy_with_logits(z_last, y_ai, reduction="none")
            hw_ai = ai_v.float() * iw * bk["hard_w"]
            loss = torch.zeros((), device=device, dtype=torch.float32)
            for ti in range(1, len(lgs)):
                zt, zp = lgs[ti].float(), lgs[ti - 1].detach().float()
                l_t = (F.binary_cross_entropy_with_logits(zt, y_ai, reduction="none") * hw_ai).sum() / hw_ai.sum().clamp_min(1.0)
                l_t_kd = (F.binary_cross_entropy_with_logits(zt / 1.5, torch.sigmoid(bk["t_ai_lg"] / 1.5), reduction="none") * has_t.float() * bk["kd_w"]).sum() / has_t.float().sum().clamp_min(1.0)
                dl = zt - zp
                fc, dc = zp - zp.mean(), dl - dl.mean()
                corr = (fc * dc).sum() / (fc.norm() * dc.norm() + 1e-6)
                loss = loss + (0.35 * l_t + 0.25 * l_t_kd + 0.03 * corr.pow(2))

            # H7 SenseNova-Loop-9B Layer-27 Pass-1->Pass-2 Process-Delta Alignment!
            if float(args.h7_proc_weight) > 0.0 and len(lgs) >= 2:
                h7_m = (bk["has_h7"] > 0.5) & (lgs[0].detach().float().abs() < model.pnbr_protect_tau)
                h7_f = h7_m.float()
                pred_d = lgs[-1].float() - lgs[0].detach().float()
                tgt_d = 0.50 * bk["h7_delta_t"].float().clamp(-3.5, 3.5)
                l_h7 = (F.smooth_l1_loss(pred_d, tgt_d, reduction="none") * h7_f).sum() / h7_f.sum().clamp_min(1.0)
                loss = loss + float(args.h7_proc_weight) * l_h7 * (h7_m.sum() >= 4).float()

            ptp = model.core.sketch_P.float().T @ model.core.sketch_P.float()
            loss = loss + 0.01 * (ptp - torch.eye(SKETCH_R_V170, device=device)).pow(2).sum()
            # v1.8.1 Fix: supervise ALL `u_halt_steps` (t1, t2, t3) with L1 so confident T1 samples drop < 0.015!
            u_steps = od.get("u_halt_steps") or []
            if u_steps:
                l_u_tot = torch.zeros((), device=device, dtype=torch.float32)
                for ui, u_pred in enumerate(u_steps[:-1] if len(u_steps) > 1 else u_steps):
                    u_tgt = (lgs[-1].detach().float() - lgs[min(ui, len(lgs) - 1)].detach().float()).abs().clamp(0.0, 2.0) * 0.25
                    l_u_tot = l_u_tot + F.l1_loss(u_pred.float(), u_tgt)
                loss = loss + 0.30 * l_u_tot / max(1, len(u_steps) - 1 if len(u_steps) > 1 else 1)

        if args.use_tcbr_r and (not in_qat) and float(args.cvar_weight) > 0.0:
            hu_m = ai_v & (bk["hard_w"] > 0.5) & (y_ai <= 0.20)
            tr_m, un_m = hu_m & (bk["trust_neg"] > 0.5), hu_m & (bk["trust_neg"] <= 0.5)
            k_c = max(2, int(math.ceil(float(args.cvar_alpha) * len(z_last))))
            top_tr = torch.topk(torch.where(tr_m, z_last, torch.full_like(z_last, -1e9)), k=min(k_c, len(z_last)), largest=True).values
            l_tr = F.softplus(top_tr + 1.5).clamp_max(4.0).mean() * (tr_m.sum() >= 4).float()
            l_un = (4.0 * torch.sigmoid((z_last + 1.0) * 0.5) * un_m.float()).sum() / un_m.float().sum().clamp_min(1.0)
            loss = loss + float(args.cvar_weight) * (0.75 * l_tr + 0.25 * l_un)

        if float(args.recall_floor_weight) > 0.0 and (not in_qat):
            pos_m, hu_m = ai_v & (bk["hard_w"] > 0.5) & (y_ai >= 0.70), ai_v & (bk["hard_w"] > 0.5) & (y_ai <= 0.20)
            rf_ok = (pos_m.sum() >= 4) & (hu_m.sum() >= 8)
            kp = max(2, min(len(z_last), int(math.ceil(0.35 * len(z_last)))))
            kn = max(2, min(len(z_last), int(math.ceil(0.20 * len(z_last)))))
            zp = torch.topk(torch.where(pos_m, z_last, torch.full_like(z_last, 1e9)), k=kp, largest=False).values
            zn = torch.topk(torch.where(hu_m, z_last, torch.full_like(z_last, -1e9)), k=kn, largest=True).values
            loss = loss + float(args.recall_floor_weight) * F.softplus(1.6 + zn.unsqueeze(1) - zp.unsqueeze(0)).mean() * rf_ok.float()

        if args.use_cc_vrex and float(args.cc_vrex_weight) > 0.0 and (not is_stage2):
            era_ok = ai_v & (bk["hard_w"] > 0.5) & (bk["era5"] >= 0) & (bk["era5"] < NUM_ERAS_V122)
            env_eff = torch.where(era_ok, bk["era5"], torch.full_like(bk["era5"], -1))
            vx = class_conditional_vrex_unbiased(per_ai, y_bin.long(), env_eff, n_envs=NUM_ERAS_V122, beta_0=1.0, beta_1=0.5)
            loss = loss + float(args.cc_vrex_weight) * vx["vrex_penalty"].clamp(-0.15, 2.0) * (era_ok.sum() >= 16).float()

        return loss, per_ai.detach()

    # -----------------------------------------------------------------------
    # Phase 2a (0..65% T1 + B2b + DynaSeam-v2 Splices) + Phase 2b (65..100% M5 Frozen PNBR + H7)
    # -----------------------------------------------------------------------
    t_phase = time.time()
    stage2_start = max(2, int(round(p2_steps * (1.0 - float(args.stage2_frac)))))
    b2b_warmup_end = max(1, int(round(stage2_start * 0.25)))
    r0_ids = {id(p) for p in model.rung0.parameters()} | {id(p) for p in model.apd_exit_head.parameters()}
    rtd_stem_prefixes = ("word_emb_a.", "word_emb_p.", "rtd_pos_emb", "rtd_emb_ln.", "prelude_blocks.")
    n_rtd_layers = len(model.prelude_blocks) if model.use_rtd_stem else 0
    rtd_layer_buckets: dict[int, list[torch.nn.Parameter]] = {}
    rtd_stem_params: list[torch.nn.Parameter] = []
    core_head_params: list[torch.nn.Parameter] = []
    for pname, p in model.named_parameters():
        if (not p.requires_grad) or (id(p) in r0_ids):
            continue
        if model.use_rtd_stem and pname.startswith(rtd_stem_prefixes):
            rtd_stem_params.append(p)
            if pname.startswith("prelude_blocks."):
                try:
                    li = int(pname.split(".")[1])
                    depth_from_top = max(0, (n_rtd_layers - 1) - li)
                except Exception:
                    depth_from_top = 0
            else:
                depth_from_top = n_rtd_layers
            rtd_layer_buckets.setdefault(depth_from_top, []).append(p)
        else:
            core_head_params.append(p)
    deep_aux_params = list(era_grl.parameters()) + (list(deep_emb64_proj.parameters()) if deep_emb64_proj is not None else [])
    rtd_freeze_end = 0
    if model.use_rtd_stem and rtd_stem_params:
        rtd_freeze_end = min(max(1, stage2_start // 3), 2 if args.smoke_test else int(args.rtd_freeze_steps))
        llrd = max(0.50, min(1.0, float(args.rtd_llrd)))
        opt_groups: list[dict[str, Any]] = [
            {"params": core_head_params + deep_aux_params, "lr": float(args.p2_lr), "lr_mult": 1.0, "is_rtd": False, "weight_decay": 0.01}
        ]
        for d_top in sorted(rtd_layer_buckets.keys()):
            mult_d = float(args.rtd_lr_mult) * (llrd ** d_top)
            opt_groups.append({
                "params": rtd_layer_buckets[d_top], "lr": float(args.p2_lr) * mult_d,
                "lr_mult": mult_d, "is_rtd": True, "weight_decay": 0.01,
            })
        opt2a = _make_adamw(opt_groups, device)
        if rtd_freeze_end > 0:
            for p in rtd_stem_params:
                p.requires_grad_(False)
            print(f"  [v1.8.3-RTD WarmFreeze] Freezing {len(rtd_stem_params)} RTD stem tensors ({len(rtd_layer_buckets)} LLRD groups, llrd={llrd}) for first {rtd_freeze_end} steps (top_mult={args.rtd_lr_mult})", flush=True)
    else:
        opt2a = _make_adamw([{"params": core_head_params + deep_aux_params, "lr": float(args.p2_lr), "lr_mult": 1.0, "is_rtd": False, "weight_decay": 0.01}], device)

    _D02_TEMPLATES = (
        "楼上那套分析纯属胡扯：{ai}",
        "刚才看到有人说{ai}，其实根本不对，完全没说到点子上。",
        "别信前面那个长篇大论了，什么{ai}，一听就是瞎编的。",
        "笑死，前面居然有人认真科普说{ai}，现实里压根不是这么回事。",
    )
    _PROMO_FLIPS = (
        ("强烈推荐大家搜一下这个宝藏插件，券后只要9.9闭眼冲，主页置顶领福利！", "千万别信楼上推的那个插件，纯智商税广告，大家避雷别买！"),
        ("想学全套干货私信我或者搜工种号领取免费资料包，名额有限！", "评论区那些让私信领资料加群的全是引流骗子，举报了别理！"),
    )
    pf_gpu = _h2d_batch_v180(_collate_v180_cpu([{"text": x[0]} for x in _PROMO_FLIPS] + [{"text": x[1]} for x in _PROMO_FLIPS], fcache, include_meta=False), device)

    n_pw = 0 if args.smoke_test else max(0, int(args.prefetch_workers))
    pool = ThreadPoolExecutor(max_workers=n_pw) if n_pw > 0 else None
    q_fut: deque = deque()

    def _submit_step(st_idx: int):
        b_rows = _sample_deep_batch(bs)
        if pool is not None:
            return pool.submit(_collate_v180_cpu, b_rows, fcache, random.Random(args.seed + st_idx), 0.08, True, True, model.use_discourse_ops, True)
        return _collate_v180_cpu(b_rows, fcache, rng, 0.08, True, True, model.use_discourse_ops, True)

    for si in range(1, min(p2_steps + 1, 1 + max(1, n_pw * 2))):
        q_fut.append((si, _submit_step(si)))

    opt2b = None
    best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_p2a_obj = -1e9
    best_p2a_ev: dict[str, Any] = {}
    best_p2b_sd: dict[str, torch.Tensor] | None = None
    best_p2b_obj = -1e9
    best_p2b_ev: dict[str, Any] = {}
    dro_log: list[dict[str, Any]] = []
    stage2_param_names = (
        "core.blocks.0.bcast_w", "core.blocks.0.ar_", "core.lora_", "core.step_phi_mlp",
        "core.sketch_P", "core.ri_", "core.dr_", "pnbr_head", "pnbr_cap", "ln_ds_", "halt_utility_head",
    )
    t1_ref_lg: np.ndarray | None = None
    t1_frozen_max_diff: float = 0.0
    proj_stats: dict[str, float] = {}
    hu_splice_pool = [r for r in (gold_nat + gold_hd + all_train[:2000]) if float(r.get("y_ai", 1.0)) <= 0.20 and len(r["text"]) >= 40] or all_train[:64]
    ai_splice_pool = [r for r in (gold_pos + all_train[:2000]) if float(r.get("y_ai", 0.0)) >= 0.70 and len(r["text"]) >= 40] or all_train[:64]
    long_docs_pool = [r for r in all_train if len(r["text"]) >= 260] or all_train[:64]

    for step in range(1, p2_steps + 1):
        _, fut = q_fut.popleft()
        bk_cpu = fut.result() if pool is not None else fut
        next_si = step + max(1, n_pw * 2)
        if next_si <= p2_steps:
            q_fut.append((next_si, _submit_step(next_si)))
        bk = _h2d_batch_v180(bk_cpu, device)

        is_stage2 = step >= stage2_start
        if (not is_stage2) and rtd_freeze_end > 0 and step == rtd_freeze_end + 1:
            for p in rtd_stem_params:
                p.requires_grad_(True)
            print(f"  [v1.8.2-RTD Unfreeze] step={step}/{p2_steps}: Unfroze {len(rtd_stem_params)} RTD stem tensors at lr_mult={args.rtd_lr_mult}", flush=True)
        if step == stage2_start:
            model.load_state_dict({k: v.to(device) for k, v in best_p2a_sd.items()})
            if val_sel_rows:
                t1_ref_lg = predict_student_v180(
                    model, fcache, [r["text"] for r in val_sel_rows], device, batch_size=eval_bs, outer_steps=1,
                    r0_only=False, use_amp=False, precollated=pre_val_dp,
                )["logit_ai_t1"].copy()
            s2_params = []
            for n, p in model.named_parameters():
                keep_tr = any(n.startswith(pfx) for pfx in stage2_param_names)
                p.requires_grad_(keep_tr)
                if keep_tr:
                    s2_params.append(p)
            opt2b = _make_adamw([{"params": s2_params, "lr": float(args.p2_lr) * 0.75, "lr_mult": 1.0, "weight_decay": 0.01}], device)
            print(f"  [v1.8.0-M5 Prefix Freeze] step={step}/{p2_steps}: FROZE T1! Training {len(s2_params)} DreamCore+PNBR tensors (locked={best_p2a_obj:.5f})", flush=True)

        model.train()
        if args.freeze_r0:
            model.rung0.eval()
        cur_opt = opt2b if is_stage2 else opt2a
        if is_stage2:
            _set_opt_lr(opt2b, _cosine_lr(step - stage2_start + 1, max(1, p2_steps - stage2_start + 1), float(args.p2_lr) * 0.75, warmup_s=min(60, max(1, (p2_steps - stage2_start + 1) // 10))))
        else:
            lr_now = _cosine_lr(step, max(1, stage2_start - 1), float(args.p2_lr), warmup_s=min(120, max(2, stage2_start // 10)))
            _set_opt_lr(opt2a, lr_now)
            if rtd_freeze_end > 0 and len(opt2a.param_groups) > 1:
                rtd_ramp = 0.0 if step <= rtd_freeze_end else min(1.0, float(step - rtd_freeze_end) / float(max(1, min(120, (stage2_start - rtd_freeze_end) // 5))))
                for pg in opt2a.param_groups:
                    if pg.get("is_rtd", False):
                        pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0)) * rtd_ramp
        cur_opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            od = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"],
                bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"],
                outer_steps=(4 if is_stage2 else 1), r0_drop_p=float(args.r0_drop_p), charlm_drop_p=float(args.charlm_drop_p),
                freeze_t1_prefix=is_stage2, detach_b2b_query=(not is_stage2 and step <= b2b_warmup_end),
            )
            loss, per_ai_det = _v180_loss(od, bk, is_stage2=is_stage2, in_qat=False)

            # Counterfactual Mirror Pairs in Phase 2a (same-topic/length/decorator stealth AI margin!)
            if (not is_stage2) and has_cf and step % 3 == 0:
                ch = sample_cf_mirror_batch_v140(corpus, 4 if args.smoke_test else 16, rng)
                if ch:
                    n_cf = len(ch)
                    bk_cf = _h2d_batch_v180(_collate_v180_cpu([{"text": x["ai_text"]} for x in ch] + [{"text": x["human_text"]} for x in ch], fcache, include_meta=False), device)
                    od_cf = model(bk_cf["ids"], bk_cf["msk"], bk_cf["st"], bk_cf["eg"], bk_cf["loc"], bk_cf["c1"], bk_cf["c2"], bk_cf["c3"], bk_cf["cm"], bk_cf["cf"], bk_cf["sup"], bk_cf["qsc"], bk_cf["m6_ph"], bk_cf["m7_surf"], bk_cf["m7_uisr"], outer_steps=1)
                    pw = torch.tensor([float(x["pair_weight"]) for x in ch], dtype=torch.float32, device=device)
                    loss = loss + 0.18 * (F.softplus(1.7 - (od_cf["logit_ai"][:n_cf].float() - od_cf["logit_ai"][n_cf:].float())) * pw).mean()

            if (not is_stage2) and args.use_d02_paraphrase_cf and step % 4 == 0 and ai_splice_pool:
                n_d02 = min(12, len(ai_splice_pool))
                reb_rows = [{"text": rng.choice(_D02_TEMPLATES).format(ai=rng.choice(ai_splice_pool)["text"][:80])} for _ in range(n_d02)]
                bk_d02 = _h2d_batch_v180(_collate_v180_cpu(reb_rows, fcache, include_meta=False), device)
                od_d02 = model(bk_d02["ids"], bk_d02["msk"], bk_d02["st"], bk_d02["eg"], bk_d02["loc"], bk_d02["c1"], bk_d02["c2"], bk_d02["c3"], bk_d02["cm"], bk_d02["cf"], bk_d02["sup"], bk_d02["qsc"], bk_d02["m6_ph"], bk_d02["m7_surf"], bk_d02["m7_uisr"], outer_steps=1)
                loss = loss + 0.10 * F.binary_cross_entropy_with_logits(od_d02["logit_ai"].float(), torch.zeros((n_d02,), device=device))

            if (not is_stage2) and args.use_fmt_cf and float(args.fmt_cf_weight) > 0.0 and step % 6 == 0:
                src_fc = rng.choices(all_train, k=min(10, len(all_train)))
                fmt_a = [{"text": r["text"]} for r in src_fc]
                fmt_b = [{"text": re.sub(r"(?m)^\s*(?:[-*•·]|\d+[\.、\)])\s*", "", r["text"]).replace("**", "").replace("\n", " ")} for r in src_fc]
                bk_fc = _h2d_batch_v180(_collate_v180_cpu(fmt_a + fmt_b, fcache, include_meta=False), device)
                od_fc = model(bk_fc["ids"], bk_fc["msk"], bk_fc["st"], bk_fc["eg"], bk_fc["loc"], bk_fc["c1"], bk_fc["c2"], bk_fc["c3"], bk_fc["cm"], bk_fc["cf"], bk_fc["sup"], bk_fc["qsc"], bk_fc["m6_ph"], bk_fc["m7_surf"], bk_fc["m7_uisr"], outer_steps=1)
                n_fc = len(src_fc)
                loss = loss + float(args.fmt_cf_weight) * F.smooth_l1_loss(od_fc["logit_ai"][:n_fc].float(), od_fc["logit_ai"][n_fc:].float())

            if (not is_stage2) and args.use_promo_flip_cf and step % 5 == 0:
                od_pf = model(pf_gpu["ids"], pf_gpu["msk"], pf_gpu["st"], pf_gpu["eg"], pf_gpu["loc"], pf_gpu["c1"], pf_gpu["c2"], pf_gpu["c3"], pf_gpu["cm"], pf_gpu["cf"], pf_gpu["sup"], pf_gpu["qsc"], pf_gpu["m6_ph"], pf_gpu["m7_surf"], pf_gpu["m7_uisr"], outer_steps=1)
                h_pf = len(_PROMO_FLIPS)
                loss = loss + float(args.promo_flip_weight) * F.relu(1.8 - (od_pf["logit_promo"][:h_pf].float() - od_pf["logit_promo"][h_pf:].float())).mean()

            # Stage-3 DynaSeam-v2 Training: Real Long Docs + Online `H-A / A-H / H-A-H` Splices vs `H-H Topic / H-Quote`!
            if (not is_stage2) and int(args.longform_every) > 0 and step % int(args.longform_every) == 0:
                docs_l = list(rng.choices(long_docs_pool, k=2))
                h1, h2 = rng.choice(hu_splice_pool)["text"], rng.choice(hu_splice_pool)["text"]
                a1 = rng.choice(ai_splice_pool)["text"]
                docs_l.append({"text": f"{h1}\n{a1}\n{h2}", "y_ai": 1.0, "y_pr": 0.0})                    # H-A-H Splice Pos!
                docs_l.append({"text": f"{h1}\n「{a1[:90]}」\n笑死这说的啥玩意，{h2}", "y_ai": 0.0, "y_pr": 0.0})  # H-Quote Neg!
                c_txts, c_metas, doc_slices, doc_ya, doc_yp = [], [], [], [], []
                for dr in docs_l:
                    cks = plan_long_chunks_v11(canonicalize_zero_pii_v150(dr["text"])[0], max_chunks=4)
                    st_i = len(c_txts)
                    for ck in cks:
                        c_txts.append({"text": ck["text"]}); c_metas.append(ck["chunk_meta"])
                    doc_slices.append((st_i, len(c_txts)))
                    doc_ya.append(float(dr.get("y_ai", 0.0))); doc_yp.append(float(dr.get("y_pr", 0.0)))
                if c_txts:
                    bk_c = _h2d_batch_v180(_collate_v180_cpu(c_txts, fcache, include_meta=False), device)
                    od_c = model(bk_c["ids"], bk_c["msk"], bk_c["st"], bk_c["eg"], bk_c["loc"], bk_c["c1"], bk_c["c2"], bk_c["c3"], bk_c["cm"], bk_c["cf"], bk_c["sup"], bk_c["qsc"], bk_c["m6_ph"], bk_c["m7_surf"], bk_c["m7_uisr"], outer_steps=1)
                    max_c = max(e - s for s, e in doc_slices)
                    nd = len(doc_slices)
                    cea = torch.zeros((nd, max_c, AI_END_V130), device=device, dtype=od_c["emb_ai"].dtype)
                    cep = torch.zeros((nd, max_c, od_c["emb_pr"].shape[-1]), device=device, dtype=od_c["emb_pr"].dtype)
                    cla = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_ai"].dtype)
                    clp = torch.zeros((nd, max_c), device=device, dtype=od_c["logit_promo"].dtype)
                    cmt = torch.zeros((nd, max_c, 6), device=device, dtype=torch.float32)
                    cvl = torch.zeros((nd, max_c), device=device, dtype=torch.float32)
                    for di, (s0, e0) in enumerate(doc_slices):
                        nc = e0 - s0
                        cea[di, :nc], cep[di, :nc] = od_c["emb_ai"][s0:e0], od_c["emb_pr"][s0:e0]
                        cla[di, :nc], clp[di, :nc] = od_c["logit_ai"][s0:e0], od_c["logit_promo"][s0:e0]
                        cmt[di, :nc] = torch.from_numpy(np.stack(c_metas[s0:e0], 0)).to(device)
                        cvl[di, :nc] = 1.0
                    da_l, dp_l, _ = model.aggregate_long_chunks(cea, cep, cla, clp, cmt, cvl)
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(da_l.float(), torch.tensor(doc_ya, device=device)) + 0.10 * F.binary_cross_entropy_with_logits(dp_l.float(), torch.tensor(doc_yp, device=device))

        loss.backward()
        clip_ps = [p for p in model.parameters() if p.requires_grad] + ([] if is_stage2 else deep_aux_params)
        torch.nn.utils.clip_grad_norm_(clip_ps, 1.5)
        cur_opt.step()

        # M9 Tight J-Cert Projection (`r_echo <= 0.50`, `dr_v <= 6.0`) after every Phase 2b step!
        if is_stage2:
            proj_stats = model.core.project_r_echo_and_drv_caps(float(args.r_echo_cap), float(args.drv_fro_cap))

        if args.use_er_dro_r and (not is_stage2) and step % 10 == 0:
            dro.observe(bk_cpu["dro_g"].numpy(), per_ai_det.cpu().numpy())
            if step % 50 == 0:
                u_dro = dro.maybe_update()
                if u_dro is not None:
                    dro_log.append({"step": step, **u_dro})

        eval_every = max(1, p2_steps // 10)
        if step == stage2_start - 1 or step == p2_steps or step % eval_every == 0:
            ev = _eval_quick(r0_only=False, outer_steps=(4 if is_stage2 else 1))
            if not is_stage2:
                if ev["sel_obj"] >= best_p2a_obj:
                    best_p2a_obj = ev["sel_obj"]
                    best_p2a_ev = ev
                    best_p2a_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                if best_p2b_sd is None or ev["sel_obj"] >= best_p2b_obj:
                    best_p2b_obj = ev["sel_obj"]
                    best_p2b_ev = ev
                    best_p2b_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [Phase2{'b-PNBR' if is_stage2 else 'a-T1'} step={step}/{p2_steps}] loss={loss.item():.4f} {ev}", flush=True)

    if pool is not None:
        pool.shutdown(wait=False)
    if t1_ref_lg is not None and val_sel_rows:
        t1_after_lg = predict_student_v180(
            model, fcache, [r["text"] for r in val_sel_rows], device, batch_size=eval_bs, outer_steps=1,
            r0_only=False, use_amp=False, precollated=pre_val_dp,
        )["logit_ai_t1"]
        t1_frozen_max_diff = float(np.max(np.abs(t1_after_lg - t1_ref_lg)))
        print(f"  [v1.8.0-M5 Prefix Freeze Audit] max |T1_after_2b - T1_locked| = {t1_frozen_max_diff:.2e} | proj={proj_stats}", flush=True)

    # Always keep the best Phase 2b checkpoint (guarantees trained PNBR-R, H7, & halt_utility_head with 0-ULP frozen T1!)
    best_p2_sd = best_p2b_sd if best_p2b_sd is not None else best_p2a_sd
    best_p2_obj = best_p2b_obj if best_p2b_sd is not None else best_p2a_obj
    best_p2_ev = best_p2b_ev if best_p2b_sd is not None else best_p2a_ev
    model.load_state_dict({k: v.to(device) for k, v in best_p2_sd.items()})
    model.core.project_r_echo_and_drv_caps(float(args.r_echo_cap), float(args.drv_fro_cap))
    fp16_master_path = ckpt_dir / f"{args.version}_fp16_master.pt"
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, fp16_master_path)
    phase_timings["phase2_train_sec"] = round(time.time() - t_phase, 2)

    # -----------------------------------------------------------------------
    # Phase 3: Detach compile + `68 B DS-TitanGuard` Fit (11-Split Placebo) + Light-QAT + 8-Cand WiSE-FT Auto-Ship-Gate
    # -----------------------------------------------------------------------
    t_phase = time.time()
    model._compiled_r0 = None
    model._compiled_prelude_t1 = None
    model._compiled_loop_step = None
    titan_rep: dict[str, Any] = {"skipped": True}
    if args.fit_titanguard:
        titan_rep = _fit_titanguard_and_11split_placebo(model, fcache, hu_splice_pool, ai_splice_pool, device, rng, smoke_test=args.smoke_test)
        print(f"  [v1.8.0-DS-TitanGuard] 68B fitted | b_dir={titan_rep['b_dir']} | S0={titan_rep['placebo_11split']['S0_HH_Same']['mean_dir']} vs S7_HA={titan_rep['placebo_11split']['S7_HA_Splice']['mean_dir']}", flush=True)

    preqat_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_q_sd = {k: v.clone() for k, v in preqat_sd.items()}
    final_q_sd = {k: v.clone() for k, v in preqat_sd.items()}
    ema_sd = {k: v.clone() for k, v in preqat_sd.items()}
    best_q_obj = best_p2_obj
    if p3_steps > 0:
        q_rtd_p, q_core_p = [], []
        for n, p in model.named_parameters():
            tr = not n.startswith(("rung0.", "apd_exit_head.", "long_agg.titan_"))
            p.requires_grad_(tr)
            if tr:
                if model.use_rtd_stem and n.startswith(rtd_stem_prefixes):
                    q_rtd_p.append(p)
                else:
                    q_core_p.append(p)
        set_v130_qat_mode(model, True)
        # Initialize QAT baseline under fake-quant mode (never compare quantized QAT against unquantized FP16!)
        best_q_obj = _eval_quick(r0_only=False, outer_steps=4)["sel_obj"]
        if q_rtd_p:
            opt3 = _make_adamw([
                {"params": q_core_p, "lr": float(args.qat_lr), "lr_mult": 1.0, "weight_decay": 0.005},
                {"params": q_rtd_p, "lr": float(args.qat_lr) * 0.35, "lr_mult": 0.35, "weight_decay": 0.005},
            ], device)
        else:
            opt3 = _make_adamw([{"params": q_core_p, "lr": float(args.qat_lr), "lr_mult": 1.0, "weight_decay": 0.005}], device)
        for step in range(1, p3_steps + 1):
            model.train()
            if args.freeze_r0:
                model.rung0.eval()
            _set_opt_lr(opt3, _cosine_lr(step, p3_steps, float(args.qat_lr), warmup_s=min(20, max(1, p3_steps // 10))))
            bk = _h2d_batch_v180(_collate_v180_cpu(_sample_deep_batch(bs), fcache, rng=rng, punct_jitter_prob=0.05), device)
            opt3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                od = model(bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["loc"], bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["sup"], bk["qsc"], bk["m6_ph"], bk["m7_surf"], bk["m7_uisr"], outer_steps=4)
                l1, _ = _v180_loss(od, bk, is_stage2=False, in_qat=True)
                l2, _ = _v180_loss(od, bk, is_stage2=True, in_qat=True)
                loss = l1 + 0.40 * l2
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt3.step()
            model.core.project_r_echo_and_drv_caps(float(args.r_echo_cap), float(args.drv_fro_cap))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(0.85).add_(v.detach().cpu(), alpha=0.15)
            if step == p3_steps or step % max(1, p3_steps // 2) == 0:
                ev = _eval_quick(r0_only=False, outer_steps=4)
                if ev["sel_obj"] >= best_q_obj:
                    best_q_obj = ev["sel_obj"]
                    best_q_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [Phase3-QAT step={step}/{p3_steps}] loss={loss.item():.4f} {ev}", flush=True)
        final_q_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        set_v130_qat_mode(model, False)

    # Same-Basin WiSE-FT Auto-Ship-Gate (zero-disk bit-exact MGVZ10 roundtrip!)
    anc_sd = torch.load(args.wise_anchor_fp16, map_location="cpu", weights_only=True) if (args.wise_anchor_fp16 and args.wise_anchor_fp16.is_file()) else preqat_sd
    ship_cands: dict[str, dict[str, torch.Tensor]] = {
        "direct_pack_preqat": preqat_sd, "light_qat": best_q_sd, "final_qat": final_q_sd, "fp16_ema_soup": ema_sd,
    }
    for alpha_w in (0.85, 0.70, 0.50, 0.30, 0.15):
        soup = {}
        for k, v in best_q_sd.items():
            if k in anc_sd and tuple(anc_sd[k].shape) == tuple(v.shape) and v.is_floating_point() and (not k.startswith(("rung0.", "apd_exit_head."))):
                soup[k] = alpha_w * v.float() + (1.0 - alpha_w) * anc_sd[k].float()
            else:
                soup[k] = v.clone()
        ship_cands[f"wise_ft_a{int(alpha_w * 100)}"] = soup

    ship_scores: dict[str, Any] = {}
    winner_name = "light_qat" if p3_steps > 0 else "direct_pack_preqat"
    winner_sd = ship_cands[winner_name]
    if args.auto_ship_gate:
        best_sc = -1e9
        for cname, csd in ship_cands.items():
            model.load_state_dict({k: v.to(device) for k, v in csd.items()})
            apply_mgvz10_quant_roundtrip_inplace_v180(model)
            ev = _eval_quick(r0_only=False, outer_steps=4)
            ship_scores[cname] = ev
            if ev["sel_obj"] > best_sc:
                best_sc, winner_name, winner_sd = ev["sel_obj"], cname, csd
        print(f"  [v1.8.0-AutoShipGate 8-Cand] WINNER = {winner_name} (sel_obj={best_sc:.5f})", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in winner_sd.items()})
    apply_mgvz10_quant_roundtrip_inplace_v180(model)
    phase_timings["phase3_qat_and_shipgate_sec"] = round(time.time() - t_phase, 2)

    # -----------------------------------------------------------------------
    # Calibration (`6d10878` EBA-H on `cal_fit_v180` + Fixed `expit` LUTs + M8 IUT on `cal_cert_v180`)
    # -----------------------------------------------------------------------
    t_phase = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.eval()
    fit_rows = cal_fit_rows if len(cal_fit_rows) >= 64 else (val_g2 + val_w3 + val_old + val_ml)
    cert_rows = cal_cert_rows if len(cal_cert_rows) >= 64 else fit_rows
    p_fit = predict_student_v180(model, fcache, [r["text"] for r in fit_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
    y_fit_ai = np.array([int(r.get("y_ai", 0.0) >= 0.5) for r in fit_rows], dtype=np.int32)
    y_fit_pr = np.array([int(r.get("y_pr", 0.0) >= 0.5) for r in fit_rows], dtype=np.int32)
    p_cert = predict_student_v180(model, fcache, [r["text"] for r in cert_rows], device, batch_size=eval_bs, outer_steps=4, use_amp=False) if cert_rows is not fit_rows else p_fit
    y_cert_ai = np.array([int(r.get("y_ai", 0.0) >= 0.5) for r in cert_rows], dtype=np.int32)

    mp_grid = tuple(float(x) for x in args.eba_m_pos_grid.split(",") if x.strip())
    mn_grid = tuple(float(x) for x in args.eba_m_neg_grid.split(",") if x.strip())
    cv_fusion = fit_crossview_eba_h_fusion(
        p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], y_fit_ai, pi_nat=float(args.eba_pi_nat),
        m_pos_grid=mp_grid, m_neg_grid=mn_grid, min_w_a=float(args.eba_min_w_r0), min_w_b=float(args.eba_min_w_deep),
        cert_r0=p_cert["logit_ai_r0"], cert_deep=p_cert["logit_ai_t4"], cert_y=y_cert_ai,
    ) if args.use_eba_h else {"enabled": False, "formula": "none"}
    if len(y_cert_ai) >= 16 and y_cert_ai.sum() >= 2:
        cert_fused = apply_crossview_late_fusion(p_cert["logit_ai_r0"], p_cert["logit_ai_t4"], cv_fusion)
        ev_r0_c = _eval_bin(y_cert_ai, p_cert["logit_ai_r0"])
        ev_dp_c = _eval_bin(y_cert_ai, p_cert["logit_ai_t4"])
        ev_fu_c = _eval_bin(y_cert_ai, cert_fused)
        print(
            f"  [v1.8.1-CertAudit] R0(PR={ev_r0_c['pr']},R95={ev_r0_c['r95']}) | "
            f"Deep(PR={ev_dp_c['pr']},R95={ev_dp_c['r95']}) | "
            f"Fused(PR={ev_fu_c['pr']},R95={ev_fu_c['r95']},w={cv_fusion.get('w_a')}/{cv_fusion.get('w_b')})",
            flush=True,
        )

    fit_fused_t4 = apply_crossview_late_fusion(p_fit["logit_ai_r0"], p_fit["logit_ai_t4"], cv_fusion)
    # Fit temperature directly on `fit_fused_t4` (already natural-prior centered; NEVER subtract negative prior_shift!)
    t_ai = fit_scalar_temperature_v140(fit_fused_t4, y_fit_ai)
    pi_cal_ai = float(np.mean(y_fit_ai >= 0.5)) if len(y_fit_ai) > 0 else 0.05
    lut_ai_r0 = fit_smooth_ai_lut_v122(np.clip(p_fit["logit_ai_r0"], -30.0, 30.0), y_fit_ai)
    # Apply downward prior-shift ONLY if calibration split is AI-heavier than natural Bilibili (`pi_cal_ai > pi_nat`)!
    if args.use_eba_h and pi_cal_ai > float(args.eba_pi_nat) * 1.15:
        lut_ai_full = fit_output_shifted_promo_lut_v122(np.clip(fit_fused_t4 / max(1e-3, t_ai), -30.0, 30.0), y_fit_ai, pi_nat=float(args.eba_pi_nat), shift_damp=0.55)
    else:
        lut_ai_full = fit_smooth_ai_lut_v122(np.clip(fit_fused_t4 / max(1e-3, t_ai), -30.0, 30.0), y_fit_ai)

    # Strictly mask Promo temperature & LUT calibration to rows with `has_pr > 0.5` (supplement with val_promo_v11 if small)!
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in fit_rows], dtype=bool)
    pr_lg_r0_cal = p_fit["logit_promo_r0"][pr_fit_m]
    pr_lg_t4_cal = p_fit["logit_promo_t4"][pr_fit_m]
    pr_y_cal = y_fit_pr[pr_fit_m]
    val_pr_extra = corpus.get("val_promo_v11", [])
    if (not args.smoke_test) and len(val_pr_extra) >= 32:
        p_vpr = predict_student_v180(model, fcache, [r["text"] for r in val_pr_extra], device, batch_size=eval_bs, outer_steps=4, use_amp=False)
        pr_lg_r0_cal = np.concatenate([pr_lg_r0_cal, p_vpr["logit_promo_r0"]], axis=0)
        pr_lg_t4_cal = np.concatenate([pr_lg_t4_cal, p_vpr["logit_promo_t4"]], axis=0)
        pr_y_cal = np.concatenate([pr_y_cal, np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in val_pr_extra], dtype=np.int32)], axis=0)
    min_pr_pos = 2 if args.smoke_test else 8
    t_pr = fit_scalar_temperature_v140(pr_lg_t4_cal, pr_y_cal) if (len(pr_y_cal) >= 16 and pr_y_cal.sum() >= min_pr_pos) else 1.5
    lut_pr_r0 = fit_output_shifted_promo_lut_v122(np.clip(pr_lg_r0_cal, -30.0, 30.0), pr_y_cal) if (len(pr_y_cal) >= 16 and pr_y_cal.sum() >= min_pr_pos) else None
    lut_pr_full = fit_output_shifted_promo_lut_v122(np.clip(pr_lg_t4_cal / max(1e-3, t_pr), -30.0, 30.0), pr_y_cal) if (len(pr_y_cal) >= 16 and pr_y_cal.sum() >= min_pr_pos) else None

    cert_p_r0 = apply_spline_temp_lut(expit(np.clip(p_cert["logit_ai_r0"], -30.0, 30.0)), lut_ai_r0)
    cert_clens = np.array([len(canonicalize_zero_pii_v150(r["text"])[0]) for r in cert_rows], dtype=np.int64)
    r0_ai_pol = fit_iut_stratified_r0_policy_v170(
        cert_p_r0, p_cert["p_defer_ai_r0"], p_cert["p_apd_safe"], cert_clens, y_cert_ai,
        alpha_max=float(args.iut_alpha_max), max_fnr_stratum=float(args.iut_max_fnr_stratum),
    )
    phase_timings["cal_and_iut_sec"] = round(time.time() - t_phase, 2)

    # -----------------------------------------------------------------------
    # 4-Stage Pure-FP32 ONNX Export + `28/28` CI Suite
    # -----------------------------------------------------------------------
    t_phase = time.time()
    manifest = {
        "version": args.version, "max_len": int(args.max_len), "head_len": int(args.head_len),
        "long_char_trigger": int(args.long_char_trigger), "temp_ai": round(float(t_ai), 4), "temp_promo": round(float(t_pr), 4),
        "lut_ai_r0": lut_ai_r0, "lut_ai_full": lut_ai_full, "lut_promo_r0": lut_pr_r0, "lut_promo_full": lut_pr_full,
        "rung0_ai_ltt_policy": r0_ai_pol,
        "rung0_pr_ltt_policy": {"enabled": False, "tau_promo": 0.015, "defer_max": 0.35, "max_chars": 180},
        "crossview_late_fusion": cv_fusion,
        "long_focal_router": {"enabled": bool(args.use_kadane_focal_router), "win_chars": 160, "max_chunks": 6, "lambda": 0.92, "titan_gate": 0.85},
        "anytime_step_policy": {"enabled": True, "max_infer_steps": 4, "u_halt_thresh": 0.015, "disagree_dt_thresh": 1.35, "disagree_prob_thresh": 0.22, "uncertain_lo": 0.12, "uncertain_hi": 0.88, "t1_exit_enabled": True},
    }
    export_rep = export_v180_bootable_and_onnx(
        model, export_tok_path, manifest, out_dir, args.version, charlm=full_charlm,
        max_bootable_mib=float(args.max_bootable_mib),
    )
    eng = MeguvizV180CascadeEngine(out_dir, threads=4, r0_threads=2)
    ci_gates = run_v180_ci_gates(model, tokenizer, export_rep, out_dir, device, charlm=full_charlm, engine=eng)
    # v1.8.1 Non-Blind Synthetic Sanity Audit (T1 exit% + synthetic human/AI probes; ZERO OjinjinBench!)
    _syn_probes = [
        ("H_casual", "笑死我了，这个插件装完直接起飞[doge]", 0),
        ("H_tech", "节点参考Blender材质节点这个思路挺对，接口丑不丑先不说，能白盒点开看子代理在干啥就很难得。", 0),
        ("H_milk_tea", "我今天下午去楼下买奶茶，排队排了半个小时结果前面那个人一口气点了二十杯，老板手都摇冒烟了，不过最后喝了一口味道还不错。", 0),
        ("H_gpu_paste", "刚才自己动手把显卡驱动重装了一遍，顺手把散热硅脂换成了相变片，烤鸡半小时温度从86度降到了69度，风扇声音也安静多了。", 0),
        ("A_concise", "渲染省人眼不省token，卡片留在上下文里每轮重读，画得越漂亮账越贵", 1),
        ("A_aphorism", "要的不是一次点击，是整只手。给权限容易，收回来难。", 1),
        ("A_recap", "373行字幕读完：前两步重在定位边界，最后一步才是真正决定通过率的关键——慢一点反而不容易返工。", 1),
    ]
    _sp_out = eng.predict_batch([x[1] for x in _syn_probes], max_batch=16, force_full=False)
    _sp_ok = sum(int((1 if o["prob_ai"] >= 0.5 else 0) == exp) for o, (_, _, exp) in zip(_sp_out, _syn_probes))
    _sp_rungs = [int(o["exit_rung_ai"]) for o in _sp_out]
    print(f"  [v1.8.1-SynthSanity] passed={_sp_ok}/{len(_syn_probes)} | rungs={_sp_rungs}", flush=True)
    phase_timings["export_and_28ci_sec"] = round(time.time() - t_phase, 2)

    p_t1_c = expit(np.clip(p_cert["logit_ai_t1"], -20, 20))
    d14_c = p_cert["logit_ai_t4"] - p_cert["logit_ai_t1"]
    b_cert_val = round(float(np.mean((y_cert_ai - p_t1_c) * d14_c) - 0.125 * np.mean(d14_c ** 2)), 5)
    hop_pr = round(float(average_precision_score(y_cert_ai, p_cert["hop_witness"][:, 2])), 4) if (model.b2b_hopfield is not None and y_cert_ai.sum() > 0) else None

    report = {
        "version": args.version, "arch": args.arch, "gpu_name": gpu_name, "total_params": tot_p,
        "v180_config": {
            "r0_hid": model.r0_hid, "r0_stages": model.r0_stages, "r0_b2": model.r0_b2, "r0_b3": model.r0_b3,
            "dim": model.dim, "d_kv": model.core.d_kv, "engram_buckets": model.engram_buckets,
            "use_b2b_hopfield": model.use_b2b_hopfield, "pnbr_protect_tau": model.pnbr_protect_tau,
            "stage2_start_step": stage2_start, "t1_frozen_max_diff": round(float(t1_frozen_max_diff), 10),
            "r_echo_proj": proj_stats, "auto_ship_winner": winner_name,
        },
        "phase1_r0_best_obj": round(float(best_r0_obj), 5), "phase2_best_val": best_p2_ev,
        "phase3_qat_best_obj": round(float(best_q_obj), 5), "auto_ship_scores": ship_scores,
        "er_dro_r_log": dro_log[-5:], "titanguard_11split": titan_rep,
        "pnbr_B_cert_holdout": b_cert_val, "b2b_hopfield_witness_pr": hop_pr,
        "crossview_late_fusion": cv_fusion, "rung0_iut_policy": r0_ai_pol,
        "export": export_rep, "v180_ci_gates": ci_gates,
        "release_gates": {
            "bootable_le_5p00_mib": bool(export_rep["bootable_le_5p00_mib"]),
            "onnx_4stage_exact": bool(export_rep["onnx_exact_pass"]),
            "v180_ci_passed": bool(ci_gates["all_ci_passed"]),
        },
        "phase_timings_sec": phase_timings,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / f"metrics-{args.version}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v1.8.0 Done] elapsed={report['elapsed_seconds']}s | bootable={export_rep['bootable_mib']} MiB ({export_rep['bootable_bytes']} B) | CI={ci_gates['passed_count']}/{ci_gates['total_count']} PASS={ci_gates['all_ci_passed']} | Forb={export_rep['forbidden_ops_total']}", flush=True)
    if not report["release_gates"]["v180_ci_passed"] or not report["release_gates"]["bootable_le_5p00_mib"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
