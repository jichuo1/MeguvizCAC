# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v1.8.3 TAKD Bridge Teaching Assistant (`hfl/chinese-electra-180g-base-discriminator`, 102M, Apache-2.0).

Bridges the 4,500x capacity gap between our 14-Teacher Tetradeca-Prism LLM array (7B–36B) and our
8.5M `v1.8.3-MesosphereRTD6` on-device student using a same-family 102M ELECTRA-180G-Base discriminator!

Strict Invariants:
  - Strictly Zero-PII (`canonicalize_zero_pii_v150` + `C1 === 0.0` assert).
  - Strictly Zero-Leakage (`cal_fit` / `cal_cert` sha16 & video_id excluded from training).
  - 14-Teacher Sovereignty >= 65%: OOF-gated blend `t_ai_ens = (1 - beta) * t_ai_14t + beta * (z_ta / T_ta)`
    with `beta <= 0.35`, keeping 100% pure 14T hard-label & Promo sovereignty (`t_ai_14t` preserved).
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .v140_superteacher import fit_scalar_temperature_v140, text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150


def _eval_vec(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    yi = np.asarray(y, dtype=np.int32)
    sf = np.asarray(s, dtype=np.float64)
    if len(yi) < 4 or yi.sum() == 0 or yi.sum() == len(yi):
        return {"n": int(len(yi)), "pos": int(yi.sum()), "pr": 0.0, "roc": 0.5, "r95": 0.0, "r99": 0.0}
    pr = float(average_precision_score(yi, sf))
    roc = float(roc_auc_score(yi, sf))
    prec, rec, _ = precision_recall_curve(yi, sf)
    r95 = float(rec[prec >= 0.95].max()) if np.any(prec >= 0.95) else 0.0
    r99 = float(rec[prec >= 0.99].max()) if np.any(prec >= 0.99) else 0.0
    return {"n": int(len(yi)), "pos": int(yi.sum()), "pr": round(pr, 4), "roc": round(roc, 4), "r95": round(r95, 4), "r99": round(r99, 4)}


class ElectraBridgeTA102M(nn.Module):
    """Dual-axis (`AI + Promo`) 102M ELECTRA-180G-Base discriminator with CLS + masked mean pooling."""

    def __init__(self, hf_id: str) -> None:
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(hf_id, dtype=torch.float32)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(hf_id, torch_dtype=torch.float32)
        h_dim = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(0.10)
        self.head_ai = nn.Sequential(nn.LayerNorm(h_dim * 2), nn.Linear(h_dim * 2, 1))
        self.head_pr = nn.Sequential(nn.LayerNorm(h_dim * 2), nn.Linear(h_dim * 2, 1))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        cls_h = h[:, 0, :]
        m = attention_mask.float().unsqueeze(-1)
        mean_h = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        feat = self.drop(torch.cat([cls_h, mean_h.to(cls_h.dtype)], dim=-1))
        return self.head_ai(feat)[..., 0], self.head_pr(feat)[..., 0]


def _encode_head_tail_batch(
    tok,
    cleans: list[str],
    max_len: int = 384,
    head_len: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    cls_id = int(tok.cls_token_id if tok.cls_token_id is not None else 101)
    sep_id = int(tok.sep_token_id if tok.sep_token_id is not None else 102)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    inner = max(4, int(max_len) - 2)
    h_cap = min(int(head_len), inner - 8)
    t_cap = inner - h_cap
    encs = tok._tokenizer.encode_batch(cleans, add_special_tokens=False)
    seqs: list[list[int]] = []
    ml = 2
    for e in encs:
        ids = e.ids
        if len(ids) > inner:
            ids = ids[:h_cap] + ids[-t_cap:]
        s = [cls_id] + ids + [sep_id]
        seqs.append(s)
        if len(s) > ml:
            ml = len(s)
    bs = len(seqs)
    id_arr = np.full((bs, ml), pad_id, dtype=np.int64)
    mk_arr = np.zeros((bs, ml), dtype=np.int64)
    for i, s in enumerate(seqs):
        n = len(s)
        id_arr[i, :n] = s
        mk_arr[i, :n] = 1
    return torch.from_numpy(id_arr), torch.from_numpy(mk_arr)


@torch.no_grad()
def _predict_all(
    model: ElectraBridgeTA102M,
    tok,
    cleans: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 256,
    max_len: int = 384,
    head_len: int = 256,
    log_tag: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(cleans)
    order = sorted(range(n), key=lambda i: len(cleans[i]))
    out_ai = np.zeros((n,), dtype=np.float32)
    out_pr = np.zeros((n,), dtype=np.float32)
    t0 = time.time()
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        ids_t, msk_t = _encode_head_tail_batch(tok, [cleans[i] for i in idxs], max_len=max_len, head_len=head_len)
        ids_t = ids_t.to(device, non_blocking=True)
        msk_t = msk_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            la, lp = model(ids_t, msk_t)
        out_ai[idxs] = la.float().cpu().numpy()
        out_pr[idxs] = lp.float().cpu().numpy()
        if log_tag and ((st // batch_size) % 200 == 0 or st + batch_size >= n):
            done = min(n, st + batch_size)
            rps = done / max(1e-3, time.time() - t0)
            eta = (n - done) / max(1e-3, rps) / 60.0
            print(f"  [{log_tag}] {done:,}/{n:,} | {rps:.0f} rows/s | ETA={eta:.1f}m", flush=True)
    return out_ai, out_pr


def main() -> None:
    ap = argparse.ArgumentParser(description="Train v1.8.3 102M ELECTRA-180G-Base TAKD Bridge-TA on 14-Teacher Pool")
    ap.add_argument("--in-pool", type=Path, required=True)
    ap.add_argument("--cal-vidguard", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-id", type=str, default="hfl/chinese-electra-180g-base-discriminator")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--head-len", type=int, default=256)
    ap.add_argument("--epoch-size", type=int, default=120000)
    ap.add_argument("--max-beta", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261830)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t_all = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = args.out_dir / "v183_takd_electra_base_102m.pt"
    out_pool = args.out_dir / "v183_superteacher_14t_takd_pool.jsonl.gz"

    with gzip.open(args.cal_vidguard, "rt", encoding="utf-8") as f:
        cal_rows = [json.loads(l) for l in f if l.strip()]
    cal_fit = [r for r in cal_rows if r.get("cal_role") == "fit"] or cal_rows[: len(cal_rows) // 2]
    cal_cert = [r for r in cal_rows if r.get("cal_role") == "cert"] or cal_rows[len(cal_rows) // 2 :]
    blocked_sha = {str(r.get("sha16") or text_sha16_v140(str(r.get("text", "")))) for r in cal_rows}
    blocked_vid = {str(r.get("video_id") or "").strip() for r in cal_rows if str(r.get("video_id") or "").strip()}

    with gzip.open(args.in_pool, "rt", encoding="utf-8") as f:
        pool_rows = [json.loads(l) for l in f if l.strip()]
    print(f"[v1.8.3-TAKD] Loaded in_pool={len(pool_rows):,} | cal_fit={len(cal_fit):,} | cal_cert={len(cal_cert):,}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.hf_id, use_fast=True)
    model = ElectraBridgeTA102M(args.hf_id).to(device)
    print(f"[v1.8.3-TAKD] Loaded {args.hf_id} | params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    fit_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in cal_fit]
    cert_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in cal_cert]
    y_fit_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    y_cert_ai = np.array([int(float(r.get("y_ai", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)

    if args.resume and ckpt_p.is_file():
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        print(f"[v1.8.3-TAKD RESUME HIT] Loaded {ckpt_p}", flush=True)
    else:
        # Build zero-leakage balanced training pool (preserve ALL real AI + capped synth AI + natural humans)
        real_ai, synth_ai, humans = [], [], []
        for r in pool_rows:
            txt = str(r.get("text", "") or "").strip()
            if not txt:
                continue
            sh = str(r.get("sha16") or text_sha16_v140(txt))
            vid = str(r.get("video_id") or "").strip()
            if sh in blocked_sha or (vid and vid in blocked_vid):
                continue
            ya = float(r.get("y_ai", 0.0))
            has_a = float(r.get("has_ai", 1.0 if 0.0 <= ya <= 1.0 else 0.0))
            orig = str(r.get("origin_type", "") or "").lower()
            src = str(r.get("eff_ai_source", "") or "").lower()
            hw = float(r["hard_w"]) if ("hard_w" in r and r["hard_w"] is not None) else 1.0
            is_s = (has_a > 0.5 and ya >= 0.5) and ("v04" in src or "synth" in orig)
            is_ra = (has_a > 0.5 and ya >= 0.70) and (not is_s) and (hw > 0.5)
            item = {
                "clean": canonicalize_zero_pii_v150(txt)[0],
                "y_ai": max(0.0, min(1.0, ya)) if has_a > 0.5 else 0.0,
                "y_pr": max(0.0, min(1.0, float(r.get("y_pr", 0.0)))),
                "has_ai": has_a,
                "has_pr": float(r.get("has_pr", 0.0)),
                "hard_w": hw,
                "t_ai": float(r.get("t_ai_ens", 0.0)),
                "t_pr": float(r.get("t_pr_ens", 0.0)),
                "kd_w": float(r.get("trust_weight", 1.0)),
            }
            if is_ra:
                real_ai.append(item)
            elif is_s:
                synth_ai.append(item)
            else:
                humans.append(item)

        rng.shuffle(synth_ai); rng.shuffle(humans)
        train_items = real_ai * 2 + synth_ai[:18000] + humans[: max(10000, int(args.epoch_size) - len(real_ai) * 2 - min(18000, len(synth_ai)))]
        rng.shuffle(train_items)
        print(f"[v1.8.3-TAKD TrainPool] total={len(train_items):,} (real_ai={len(real_ai):,}x2, synth={min(18000, len(synth_ai)):,}, hu={len(train_items)-len(real_ai)*2-min(18000, len(synth_ai)):,})", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.01)
        bs = int(args.batch_size)
        steps_per_ep = max(1, (len(train_items) + bs - 1) // bs)
        tot_steps = steps_per_ep * int(args.epochs)
        warm = max(20, tot_steps // 12)
        best_sel = -1e9
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        gstep = 0
        t_tr = time.time()

        for ep in range(int(args.epochs)):
            rng.shuffle(train_items)
            # Sort inside megabatches of 32*bs for fast padding efficiency
            mega = 32 * bs
            for ms in range(0, len(train_items), mega):
                train_items[ms : ms + mega] = sorted(train_items[ms : ms + mega], key=lambda x: len(x["clean"]))
            batches = [train_items[i : i + bs] for i in range(0, len(train_items), bs)]
            rng.shuffle(batches)
            win_l, win_n = 0.0, 0
            for b in batches:
                gstep += 1
                if gstep <= warm:
                    lr_m = float(gstep) / float(warm)
                else:
                    prog = min(1.0, float(gstep - warm) / float(max(1, tot_steps - warm)))
                    lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = float(args.lr) * lr_m

                ids_t, msk_t = _encode_head_tail_batch(tok, [x["clean"] for x in b], max_len=args.max_len, head_len=args.head_len)
                ids_t, msk_t = ids_t.to(device, non_blocking=True), msk_t.to(device, non_blocking=True)
                ya_t = torch.tensor([x["y_ai"] for x in b], device=device, dtype=torch.float32)
                yp_t = torch.tensor([x["y_pr"] for x in b], device=device, dtype=torch.float32)
                ha_t = torch.tensor([x["has_ai"] for x in b], device=device, dtype=torch.float32)
                hp_t = torch.tensor([x["has_pr"] for x in b], device=device, dtype=torch.float32)
                hw_t = torch.tensor([x["hard_w"] for x in b], device=device, dtype=torch.float32)
                ta_t = torch.tensor([x["t_ai"] for x in b], device=device, dtype=torch.float32)
                tp_t = torch.tensor([x["t_pr"] for x in b], device=device, dtype=torch.float32)
                kw_t = torch.tensor([x["kd_w"] for x in b], device=device, dtype=torch.float32)

                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    la, lp = model(ids_t, msk_t)
                    laf, lpf = la.float(), lp.float()
                    w_h = ha_t * hw_t
                    l_h = (F.binary_cross_entropy_with_logits(laf, ya_t, reduction="none") * w_h).sum() / w_h.sum().clamp_min(1.0)
                    l_kd = (F.binary_cross_entropy_with_logits(laf / 1.5, torch.sigmoid(ta_t / 1.5), reduction="none") * ha_t * kw_t).sum() / (ha_t * kw_t).sum().clamp_min(1.0)
                    l_hub = (F.smooth_l1_loss(laf.clamp(-8.0, 8.0), ta_t.clamp(-8.0, 8.0), reduction="none") * ha_t).sum() / ha_t.sum().clamp_min(1.0)
                    l_pr = (F.binary_cross_entropy_with_logits(lpf, yp_t, reduction="none") * hp_t).sum() / hp_t.sum().clamp_min(1.0)
                    l_kd_pr = F.binary_cross_entropy_with_logits(lpf / 1.5, torch.sigmoid(tp_t / 1.5)).mean()
                    loss = 0.65 * l_h + 1.00 * l_kd + 0.08 * l_hub + 0.45 * l_pr + 0.30 * l_kd_pr

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                win_l += float(loss.item()); win_n += 1
                if gstep % 100 == 0 or gstep == tot_steps:
                    el = (time.time() - t_tr) / 60.0
                    eta = el / max(1, gstep) * max(0, tot_steps - gstep)
                    print(f"  [TAKD-102M ep={ep+1}/{args.epochs} step={gstep}/{tot_steps}] loss={win_l/max(1,win_n):.4f} lr_m={lr_m:.3f} el={el:.1f}m ETA={eta:.1f}m", flush=True)
                    win_l, win_n = 0.0, 0

            # Eval on cal_fit subset at epoch end
            fa, _ = _predict_all(model, tok, fit_cleans, device, amp_dtype, batch_size=args.eval_batch_size, max_len=args.max_len, head_len=args.head_len)
            ev = _eval_vec(y_fit_ai, fa)
            sel = 0.60 * ev["pr"] + 0.30 * ev["r95"] + 0.10 * ev["r99"]
            print(f"  [TAKD-102M VAL ep={ep+1}] cal_fit={ev} sel={sel:.4f}", flush=True)
            if sel >= best_sel:
                best_sel = sel
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        torch.save(best_sd, ckpt_p)
        print(f"[v1.8.3-TAKD] Saved checkpoint -> {ckpt_p} (best_fit_sel={best_sel:.4f})", flush=True)

    # C1 Zero-PII verify
    ca = canonicalize_zero_pii_v150("回复 @短名 : 这段分析视角很清晰，结构化得像AI写的。")[0]
    cb = canonicalize_zero_pii_v150("回复 @VeryLongUserName99999999999 : 这段分析视角很清晰，结构化得像AI写的。")[0]
    c1_la, _ = _predict_all(model, tok, [ca, cb], device, amp_dtype, batch_size=2, max_len=args.max_len, head_len=args.head_len)
    assert float(abs(c1_la[0] - c1_la[1])) == 0.0, f"TAKD C1 failed: {c1_la}"

    # Calibrate on cal_fit & audit on cal_cert
    fit_ai, fit_pr = _predict_all(model, tok, fit_cleans, device, amp_dtype, batch_size=args.eval_batch_size, max_len=args.max_len, head_len=args.head_len, log_tag="TAKD-cal_fit")
    cert_ai, cert_pr = _predict_all(model, tok, cert_cleans, device, amp_dtype, batch_size=args.eval_batch_size, max_len=args.max_len, head_len=args.head_len, log_tag="TAKD-cal_cert")
    t_ai = max(0.35, float(fit_scalar_temperature_v140(fit_ai, y_fit_ai)))
    pr_fit_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_fit], dtype=bool)
    y_fit_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_fit], dtype=np.int32)
    t_pr = max(0.35, float(fit_scalar_temperature_v140(fit_pr[pr_fit_m], y_fit_pr[pr_fit_m]))) if (pr_fit_m.any() and y_fit_pr[pr_fit_m].sum() >= 8) else 1.5

    ev_cert_ta = _eval_vec(y_cert_ai, cert_ai / t_ai)
    pr_cert_m = np.array([float(r.get("has_pr", 0.0)) > 0.5 for r in cal_cert], dtype=bool)
    y_cert_pr = np.array([int(float(r.get("y_pr", 0.0)) >= 0.5) for r in cal_cert], dtype=np.int32)
    ev_cert_ta_pr = _eval_vec(y_cert_pr[pr_cert_m], cert_pr[pr_cert_m] / t_pr) if pr_cert_m.any() else {}
    print(f"[v1.8.3-TAKD Standalone cal_cert] AI={ev_cert_ta} | Promo={ev_cert_ta_pr} | T_ai={t_ai:.3f} T_pr={t_pr:.3f}", flush=True)

    # Stream full pool (~445K rows -> ~45s on G4!)
    pool_cleans = [canonicalize_zero_pii_v150(str(r.get("text", "")))[0] for r in pool_rows]
    pool_ai_raw, pool_pr_raw = _predict_all(model, tok, pool_cleans, device, amp_dtype, batch_size=args.eval_batch_size, max_len=args.max_len, head_len=args.head_len, log_tag="TAKD-StreamPool")
    pool_ai_cal = np.clip(pool_ai_raw / t_ai, -10.0, 10.0)
    pool_pr_cal = np.clip(pool_pr_raw / t_pr, -10.0, 10.0)

    # Select bridge weight beta: 0.25 if TAKD cal_cert PR >= 0.905, 0.15 if >= 0.885, else 0.0 (protects 14T sovereignty >= 75%!)
    ta_pr_cert = float(ev_cert_ta["pr"])
    beta = min(float(args.max_beta), 0.25 if ta_pr_cert >= 0.905 else (0.15 if ta_pr_cert >= 0.885 else 0.0))
    print(f"[v1.8.3-TAKD Bridge Blend] cal_cert_PR={ta_pr_cert:.4f} -> selected beta_takd={beta:.2f} (14T sovereignty={1.0-beta:.2f})", flush=True)

    with gzip.open(out_pool, "wt", encoding="utf-8", compresslevel=2) as gf:
        for i, r in enumerate(pool_rows):
            rec = dict(r)
            z14 = float(rec.get("t_ai_ens", 0.0))
            p14 = float(rec.get("t_pr_ens", 0.0))
            zta = float(pool_ai_cal[i])
            pta = float(pool_pr_cal[i])
            rec["t_ai_14t"] = round(z14, 4)
            rec["t_ai_takd_102m"] = round(zta, 4)
            rec["t_ai_ens"] = round((1.0 - beta) * z14 + beta * zta, 4)
            rec["t_pr_ens"] = round((1.0 - 0.5 * beta) * p14 + (0.5 * beta) * pta, 4)
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rep = {
        "version": "v1.8.3-takd-bridge-102m",
        "hf_id": args.hf_id,
        "temp_ai": round(t_ai, 4),
        "temp_pr": round(t_pr, 4),
        "beta_takd": beta,
        "cal_cert_takd_ai": ev_cert_ta,
        "cal_cert_takd_pr": ev_cert_ta_pr,
        "rows_exported": len(pool_rows),
        "out_pool": str(out_pool),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / "metrics-v1.8.3-takd-bridge.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
