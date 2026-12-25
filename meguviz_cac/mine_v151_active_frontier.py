"""MeguvizCAC v1.5.1 Native 4-Signal Active-Learning Frontier Miner.

Replaces legacy `v1.3.0` miners with `v1.5.x HeavenLoop`'s own internal recurrent signals:
  1. `loop_disagreement`: |z_T4 - z_T2| >= 0.80 or |delta_T25| >= 0.50 (Prosecutor vs Defense clash!)
  2. `p99_armor_frontier`: p_ai >= 0.72 on old-video (>1y), technical/code, quoted, or organic pools
  3. `short_q2_greyzone`: 15..60c short comments in p_ai ∈ [0.15, 0.72] OR Q2 (p_promo >= 0.55 & p_ai ∈ [0.15, 0.75])
  4. `long_chunk_variance`: >= 300c long comments with chunk spread max(z) - min(z) >= 2.2 (sandwich/quoted-AI!)

Supports fast batched GPU scoring (`fp16_master.pt` + `manifest.json`) OR CPU ONNX (`MeguvizV150CascadeEngine`),
with strict Zero-Leakage hash exclusion & per-group deduplication.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np
from scipy.special import expit
import torch

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

from .v07_features import BiliPickyBPETokenizer
from .v11_features import STYLE_FEAT_DIM_V11, plan_long_chunks_v11
from .v140_superteacher import read_jsonl_any_v140, text_sha16_v140
from .v150_heaven_loop import (
    CompactCharLMV150,
    MeguvizV150HeavenLoopModel,
    canonicalize_zero_pii_v150,
    load_bundle_v9_v150_into_model,
    make_dedup_group_key_v150,
)
from .train_v150_heaven_loop import _StrictGroupOOFFeatureCacheV150, _collate_v150_batch


@torch.no_grad()
def _score_pool_gpu(
    model: MeguvizV150HeavenLoopModel,
    fcache: _StrictGroupOOFFeatureCacheV150,
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    n = len(items)
    keys = ("logit_ai_r0", "logit_promo_r0", "logit_ai_t2_final", "logit_ai_t25_final", "delta_t25", "logit_ai", "logit_promo")
    out = {k: np.zeros((n,), dtype=np.float32) for k in keys}
    if n == 0:
        return out
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    order = sorted(range(n), key=lambda i: len(items[i]["text"]))
    for st in range(0, n, batch_size):
        idxs = order[st : st + batch_size]
        bk = _collate_v150_batch([{"text": items[i]["text"]} for i in idxs], fcache, device, rng=None, punct_jitter_prob=0.0, need_bpe=True, use_oof_charlm=False)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            res = model(
                bk["ids"], bk["msk"], bk["st"], bk["eg"], bk["tg"], bk["loc"],
                bk["c1"], bk["c2"], bk["c3"], bk["cm"], bk["cf"], bk["sup"],
                outer_steps=4,
            )
        for k in keys:
            if k in res:
                arr = res[k].float().cpu().numpy()
                for j, oi in enumerate(idxs):
                    out[k][oi] = arr[j]
    return out


def _load_v150_model_for_mining(release_dir: Path, fp16_ckpt: Path | None, device: torch.device):
    mf = json.loads((release_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = BiliPickyBPETokenizer(release_dir / "bili_picky_bpe_12k.json")
    lm_p = release_dir / "charlm_v150.bin"
    lm = None
    if lm_p.is_file():
        lm = CompactCharLMV150.load(lm_p)
        lm.__class__ = CompactCharLMV150

    model = MeguvizV150HeavenLoopModel(
        vocab_size=tok.vocab_size,
        max_len=int(mf.get("max_len", 288)),
        style_dim=STYLE_FEAT_DIM_V11,
        prelude_mode=str(mf.get("prelude_mode", "single_0p6m")),
        core_depth=int(mf.get("core_depth", 2)),
        coverage_beta_enabled=bool(mf.get("coverage_beta_enabled", True)),
        use_t25_light_reread=bool(mf.get("use_t25_light_reread", True)),
        use_local_charlm_inject=bool(mf.get("use_local_charlm_inject", True)),
        use_global_charlm_shortcut=bool(mf.get("use_global_charlm_shortcut", False)),
    )
    if fp16_ckpt is not None and fp16_ckpt.is_file():
        ck = torch.load(fp16_ckpt, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    else:
        load_bundle_v9_v150_into_model(model, release_dir / "bundle_v9_heavenloop_v150.mgvz")
    model = model.to(device).eval()

    fcache = _StrictGroupOOFFeatureCacheV150(
        tok,
        max_len=int(mf.get("max_len", 288)),
        head_len=int(mf.get("head_len", 192)),
        use_local_charlm=bool(mf.get("use_local_charlm_inject", True)),
    )
    if lm is not None:
        fcache.set_group_oof_charlm([], {}, lm)
    return model, fcache, mf


def main() -> None:
    parser = argparse.ArgumentParser(description="MeguvizCAC v1.5.1 Native 4-Signal Active-Learning Frontier Miner")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--fp16-ckpt", type=Path, default=None)
    parser.add_argument("--master-db", type=Path, default=None)
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--exclude-watermark", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scan-limit", type=int, default=60000)
    parser.add_argument("--target-pack-size", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    excluded_sha: set[str] = set()
    if args.exclude_watermark is not None and args.exclude_watermark.is_file():
        wm = json.loads(args.exclude_watermark.read_text(encoding="utf-8"))
        excluded_sha.update(wm.get("consumed", {}).keys())

    # 1. Load candidate unlabeled / weak-labeled pool
    candidates: list[dict[str, Any]] = []
    seen_grp: set[str] = set()
    scan_lim = 200 if args.smoke_test else int(args.scan_limit)

    def _push_cand(text: str, meta: dict[str, Any]) -> None:
        cl, _ = canonicalize_zero_pii_v150(text)
        if len(cl) < 12:
            return
        h = text_sha16_v140(cl)
        gk = make_dedup_group_key_v150(cl)
        if h in excluded_sha or gk in seen_grp:
            return
        seen_grp.add(gk)
        candidates.append({"text": text, "clean_len": len(cl), "text_sha16": h, "group_key": gk, **meta})

    if args.input_jsonl is not None and args.input_jsonl.is_file():
        for r in read_jsonl_any_v140(args.input_jsonl):
            if len(candidates) >= scan_lim:
                break
            t = str(r.get("text") or r.get("content") or "")
            if t:
                _push_cand(t, {"sample_id": r.get("sample_id", ""), "era_bucket": r.get("era_bucket", ""), "video_id": r.get("video_id", "")})
    elif args.master_db is not None and args.master_db.is_file():
        is_ddb = args.master_db.suffix.lower() == ".duckdb"
        if is_ddb:
            if duckdb is None:
                raise SystemExit("duckdb package required to mine from .duckdb!")
            con = duckdb.connect(str(args.master_db), read_only=True)
        else:
            sib_ddb = args.master_db.with_suffix(".duckdb")
            if sib_ddb.is_file() and sib_ddb.stat().st_mtime > args.master_db.stat().st_mtime + 60.0:
                raise SystemExit(f"Refusing stale SQLite {args.master_db.name}; pass --master-db {sib_ddb} instead!")
            con = sqlite3.connect(f"file:{args.master_db}?mode=ro", uri=True)
        try:
            q = """
                SELECT sample_id, text, era_bucket, video_id, epistemic_tier, eff_ai_source
                FROM samples
                WHERE is_eval_frozen = 0 AND split = 'train'
                  AND epistemic_tier IN ('T1_VERIFIED_CLEAN', 'T2_SOFT_MIDBAND')
                  AND text_len >= 12
                ORDER BY RANDOM()
                LIMIT ?
            """
            rows_m = con.execute(q, [scan_lim]).fetchall() if is_ddb else con.cursor().execute(q, (scan_lim,))
            for sid, txt, era, vid, tier, src in rows_m:
                if txt:
                    _push_cand(str(txt), {"sample_id": sid, "era_bucket": str(era or ""), "video_id": str(vid or ""), "prev_tier": str(tier or ""), "prev_src": str(src or "")})
        finally:
            con.close()

    if not candidates:
        raise SystemExit("No candidate rows found to mine!")

    # 2. Score with v1.5.x HeavenLoop
    model, fcache, mf = _load_v150_model_for_mining(args.release_dir, args.fp16_ckpt, device)
    sc = _score_pool_gpu(model, fcache, candidates, device, batch_size=32 if args.smoke_test else args.batch_size)
    t_ai = max(1e-3, float(mf.get("temp_ai", 1.0)))
    t_pr = max(1e-3, float(mf.get("temp_promo", 1.0)))

    p_ai = expit(np.clip(sc["logit_ai"] / t_ai, -30.0, 30.0))
    p_pr = expit(np.clip(sc["logit_promo"] / t_pr, -30.0, 30.0))
    loop_disagree = np.abs(sc["logit_ai"] - sc["logit_ai_t2_final"])
    delta_t25 = np.abs(sc["delta_t25"])

    # 3. Bucket & rank by the 4 native HeavenLoop signals
    buckets: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "S1_loop_disagreement": [],
        "S2_p99_armor_frontier": [],
        "S3_short_q2_greyzone": [],
        "S4_long_chunk_variance": [],
    }
    long_cands: list[int] = []
    for i, c in enumerate(candidates):
        pa = float(p_ai[i])
        pp = float(p_pr[i])
        ld = float(loop_disagree[i])
        d25 = float(delta_t25[i])
        clen = int(c["clean_len"])
        era_s = str(c.get("era_bucket", "")).lower()
        is_old = any(y in era_s for y in ("2018", "2019", "2020", "2021", "2022", "2023", "old"))

        rec = {
            **c,
            "v15_p_ai": round(pa, 5),
            "v15_p_pr": round(pp, 5),
            "v15_logit_t2": round(float(sc["logit_ai_t2_final"][i]), 4),
            "v15_logit_t4": round(float(sc["logit_ai"][i]), 4),
            "v15_loop_disagree": round(ld, 4),
            "v15_delta_t25": round(d25, 4),
        }

        if ld >= 0.65 or d25 >= 0.45:
            buckets["S1_loop_disagreement"].append((ld + 0.8 * d25, {**rec, "mine_signal": "S1_loop_disagreement"}))
        if (is_old and pa >= 0.55) or (pa >= 0.72 and pa <= 0.96):
            score_s2 = pa + (0.35 if is_old else 0.0)
            buckets["S2_p99_armor_frontier"].append((score_s2, {**rec, "mine_signal": "S2_p99_armor_frontier"}))
        if (15 <= clen <= 60 and 0.15 <= pa <= 0.72) or (pp >= 0.50 and 0.15 <= pa <= 0.75):
            score_s3 = 1.0 - abs(pa - 0.45) + (0.35 if pp >= 0.50 else 0.0)
            buckets["S3_short_q2_greyzone"].append((score_s3, {**rec, "mine_signal": "S3_short_q2_greyzone"}))
        if clen >= 280:
            long_cands.append(i)

    # Signal 4: Long-doc chunk variance (scores chunks on GPU for high-variance sandwich/quoted candidates)
    long_cap = 20 if args.smoke_test else min(len(long_cands), 4000)
    if long_cap > 0:
        chunk_items: list[dict[str, Any]] = []
        chunk_owners: list[int] = []
        for idx in long_cands[:long_cap]:
            cl, _ = canonicalize_zero_pii_v150(candidates[idx]["text"])
            chs = plan_long_chunks_v11(cl, max_chunks=6)
            if len(chs) >= 2:
                for ch in chs:
                    chunk_items.append({"text": ch["text"]})
                    chunk_owners.append(idx)
        if chunk_items:
            ch_sc = _score_pool_gpu(model, fcache, chunk_items, device, batch_size=32 if args.smoke_test else args.batch_size)
            by_doc: dict[int, list[float]] = {}
            for oi, z in zip(chunk_owners, ch_sc["logit_ai"].tolist()):
                by_doc.setdefault(oi, []).append(float(z))
            for oi, zs in by_doc.items():
                spread = max(zs) - min(zs)
                if spread >= 1.5 or args.smoke_test:
                    c = candidates[oi]
                    buckets["S4_long_chunk_variance"].append((
                        spread,
                        {
                            **c,
                            "v15_p_ai": round(float(p_ai[oi]), 5),
                            "v15_p_pr": round(float(p_pr[oi]), 5),
                            "v15_chunk_spread": round(spread, 4),
                            "v15_n_chunks": len(zs),
                            "mine_signal": "S4_long_chunk_variance",
                        },
                    ))

    # 4. Assemble balanced active-learning pack with per-video cap (`<= 6` per video_id)
    target_n = 40 if args.smoke_test else int(args.target_pack_size)
    quotas = {
        "S1_loop_disagreement": int(target_n * 0.30),
        "S2_p99_armor_frontier": int(target_n * 0.25),
        "S3_short_q2_greyzone": int(target_n * 0.30),
        "S4_long_chunk_variance": target_n - int(target_n * 0.85),
    }
    selected: list[dict[str, Any]] = []
    chosen_sha: set[str] = set()
    vid_cnt: dict[str, int] = {}
    selected_by_sig: dict[str, int] = {}

    for sig, q_n in quotas.items():
        pool = sorted(buckets[sig], key=lambda kv: -kv[0])
        taken = 0
        for _, item in pool:
            if taken >= q_n:
                break
            h = item["text_sha16"]
            vid = str(item.get("video_id") or "")
            if h in chosen_sha:
                continue
            if vid and vid_cnt.get(vid, 0) >= 6:
                continue
            chosen_sha.add(h)
            if vid:
                vid_cnt[vid] = vid_cnt.get(vid, 0) + 1
            selected.append(item)
            taken += 1
        selected_by_sig[sig] = taken

    out_pack = out_dir / "v151_active_frontier_queue.jsonl.gz"
    with gzip.open(out_pack, "wt", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "release_dir": str(args.release_dir),
        "scanned_candidates": len(candidates),
        "bucket_available": {k: len(v) for k, v in buckets.items()},
        "selected_total": len(selected),
        "selected_by_signal": selected_by_sig,
        "output_pack": str(out_pack),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "v151_mining_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
