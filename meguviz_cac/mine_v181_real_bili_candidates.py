# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v1.8.1 Strictly Zero-Leakage Local Active-Mining Funnel (Schemes A + B).

Scans ALL unmined post-2023 real Bilibili comments in our own `master-db/meguviz_unified_corpus.sqlite3`
using:
  - Stage 1 Fast Funnel: `v1.7.1-DreamCore R0` + Apache-2.0 `OjinjinNet-Nano v1.5.0`
  - Stage 2 Precision Funnel: `v1.7.1-DreamCore Deep (T4)` + Apache-2.0 `OjinjinNet-Pro v1.5.0`

STRICT ZERO-LEAKAGE & CLEAN-LABEL CONTRACT:
  1. Ironclad firewall (`blocked_sha`, `blocked_vid`, `blocked_grp`) excludes 100% of:
     - ALL 4 `OjinjinBench` splits (`v1, v2, v3-real, v3-hard`) — NEVER prints/logs any raw bench text!
     - `god_tier_500_super_standard.jsonl`
     - `v180_cal_vidguard_40k.jsonl.gz` (all 40K cal_fit/cal_cert rows + their video_ids)
     - `samples WHERE is_eval_frozen = 1 OR split != 'train'`
     - Existing `v180_master_train_pool.jsonl.gz` (mines strictly BRAND-NEW real Bilibili rows!)
  2. `OjinjinNet v1.5.0` is used STRICTLY as an active-learning candidate funnel (NEVER copied as a label
     or distillation teacher). Every emitted candidate row has `has_ai=0.0` until graded by our own
     12-Teacher Dodeca-Prism Super-Committee in `score_v181_mined_committee.py`!
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from meguviz_cac.build_v180_data_pack import _parse_era5  # noqa: E402
from meguviz_cac.v140_superteacher import text_sha16_v140  # noqa: E402
from meguviz_cac.v150_heaven_loop import canonicalize_zero_pii_v150, make_dedup_group_key_v150  # noqa: E402
from meguviz_cac.v170_mesosphere_loop import MeguvizV170CascadeEngine  # noqa: E402


def _add_blocked_record(
    txt: str,
    vid: str,
    sha_hint: str,
    blocked_sha: set[str],
    blocked_vid: set[str],
    blocked_grp: set[str],
) -> None:
    if sha_hint:
        blocked_sha.add(str(sha_hint)[:16])
    if txt:
        blocked_sha.add(text_sha16_v140(txt))
        cl, _ = canonicalize_zero_pii_v150(txt)
        blocked_grp.add(make_dedup_group_key_v150(cl))
    v = str(vid or "").strip()
    if v:
        blocked_vid.add(v)


def _build_firewall(
    con: sqlite3.Connection,
    ojinjin_bench_dir: Path,
    god500_path: Path,
    cal_40k_path: Path,
    existing_pool_path: Path,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Build strict zero-overlap sets (NEVER prints any raw text!)."""
    blocked_sha: set[str] = set()
    blocked_vid: set[str] = set()
    blocked_grp: set[str] = set()
    existing_sha: set[str] = set()

    # 1. ALL OjinjinBench splits (hash/video_id/group only — ZERO text logged; fail-closed assert!)
    assert ojinjin_bench_dir.is_dir(), f"Missing OjinjinBench dir: {ojinjin_bench_dir}"
    n_oj = 0
    for fp in sorted(ojinjin_bench_dir.rglob("*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = str(obj.get("message") or obj.get("text") or "")
            vid = str(obj.get("bvid") or obj.get("video_id") or "")
            _add_blocked_record(txt, vid, "", blocked_sha, blocked_vid, blocked_grp)
            n_oj += 1
    assert n_oj >= 5000, f"OjinjinBench firewall fail-closed: expected >=5000 rows, got {n_oj} in {ojinjin_bench_dir}"
    print(f"[Firewall] Loaded OjinjinBench hashes: {n_oj:,} rows (ZERO text inspected)", flush=True)

    # 2. God-500
    if god500_path.is_file():
        for line in god500_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            _add_blocked_record(str(obj.get("text", "")), str(obj.get("video_id", "")), "", blocked_sha, blocked_vid, blocked_grp)

    # 3. v180_cal_vidguard_40k
    if cal_40k_path.is_file():
        with gzip.open(cal_40k_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                _add_blocked_record(
                    str(obj.get("text", "")), str(obj.get("video_id", "")), str(obj.get("sha16", "")),
                    blocked_sha, blocked_vid, blocked_grp,
                )

    # 4. ALL frozen / non-train rows in master-db
    for txt, sha, vid in con.execute(
        "SELECT text, text_sha, video_id FROM samples WHERE is_eval_frozen = 1 OR split != 'train'"
    ):
        _add_blocked_record(str(txt or ""), str(vid or ""), str(sha or ""), blocked_sha, blocked_vid, blocked_grp)

    # 5. Existing v180_master_train_pool (dedup so we only mine BRAND-NEW rows!)
    if existing_pool_path.is_file():
        with gzip.open(existing_pool_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                s16 = str(obj.get("sha16") or "")[:16]
                if s16:
                    existing_sha.add(s16)
                txt = str(obj.get("text", ""))
                if txt:
                    existing_sha.add(text_sha16_v140(txt))

    print(
        f"[Firewall] Ready: blocked_sha={len(blocked_sha):,}, blocked_vid={len(blocked_vid):,}, "
        f"blocked_grp={len(blocked_grp):,}, existing_pool_sha={len(existing_sha):,}",
        flush=True,
    )
    return blocked_sha, blocked_vid, blocked_grp, existing_sha


def _score_v171_r0(eng: MeguvizV170CascadeEngine, cleans: list[str], bs: int = 256) -> np.ndarray:
    n = len(cleans)
    out = np.zeros((n,), dtype=np.float32)
    t0 = time.time()
    for st in range(0, n, bs):
        sub = cleans[st : st + bs]
        c1, c2, c3, cm, cf, _, m7s = eng._extract_r0_clean(sub)
        la0 = eng._run_sess(eng.sess_r0, eng._in_r0, {"c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf, "m7_surf": m7s})[0]
        out[st : st + len(la0)] = expit(np.clip(la0, -20.0, 20.0))
        if (st + bs) % 50000 < bs or (st + bs) >= n:
            rate = min(n, st + bs) / max(1e-3, time.time() - t0)
            print(f"  [Stage1 v1.7.1-R0] {min(n, st+bs):,}/{n:,} | {rate:.0f} rows/s", flush=True)
    return out


def _score_v171_deep(eng: MeguvizV170CascadeEngine, cleans: list[str], bs: int = 64) -> np.ndarray:
    n = len(cleans)
    out = np.zeros((n,), dtype=np.float32)
    t0 = time.time()
    for st in range(0, n, bs):
        sub = cleans[st : st + bs]
        c1, c2, c3, cm, cf, sups, m7s = eng._extract_r0_clean(sub)
        la0, _, _, _, _, zc = eng._run_sess(eng.sess_r0, eng._in_r0, {"c1": c1, "c2": c2, "c3": c3, "mask": cm, "feats": cf, "m7_surf": m7s})
        dp = eng._run_anytime_deep(sub, zc, la0, sups, force_depth=4)
        out[st : st + len(la0)] = expit(np.clip(dp["logit_ai_deep"], -20.0, 20.0))
        if (st + bs) % 10000 < bs or (st + bs) >= n:
            rate = min(n, st + bs) / max(1e-3, time.time() - t0)
            eta = (n - min(n, st + bs)) / max(1e-3, rate) / 60.0
            print(f"  [Stage2 v1.7.1-Deep] {min(n, st+bs):,}/{n:,} | {rate:.0f} rows/s | ETA={eta:.1f}m", flush=True)
    return out


def _score_ojinjin(clf: Any, texts: list[str], bs: int = 256, tag: str = "Oj") -> np.ndarray:
    n = len(texts)
    out = np.zeros((n,), dtype=np.float32)
    t0 = time.time()
    for st in range(0, n, bs):
        sub = texts[st : st + bs]
        pr = clf.predict_proba(sub)
        out[st : st + len(sub)] = np.asarray(pr, dtype=np.float32)
        if (st + bs) % (50000 if bs >= 256 else 10000) < bs or (st + bs) >= n:
            rate = min(n, st + bs) / max(1e-3, time.time() - t0)
            eta = (n - min(n, st + bs)) / max(1e-3, rate) / 60.0
            print(f"  [{tag}] {min(n, st+bs):,}/{n:,} | {rate:.0f} rows/s | ETA={eta:.1f}m", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Leakage A+B Local Active Mining Funnel (v1.7.1-DC + OjinjinNet v1.5.0)")
    ap.add_argument("--master-db", type=Path, default=ROOT / "master-db" / "meguviz_unified_corpus.sqlite3")
    ap.add_argument("--v171-dir", type=Path, default=ROOT / "scratch" / "v171_eval" / "v1.7.1-DreamCore")
    ap.add_argument("--ojinjin-v15-dir", type=Path, default=Path(r"C:\Users\Administrator\.gemini\antigravity\brain\242df01f-00da-4879-a473-77ff33f0867a\scratch\OjinjinNet_v15"))
    ap.add_argument("--ojinjin-bench-dir", type=Path, default=Path(r"C:\Users\Administrator\.gemini\antigravity\brain\242df01f-00da-4879-a473-77ff33f0867a\scratch\OjinjinBench"))
    ap.add_argument("--god500", type=Path, default=ROOT / "god-tier-500-standard" / "god_tier_500_super_standard.jsonl")
    ap.add_argument("--cal-40k", type=Path, default=ROOT / "scratch" / "v180_upload_pack" / "v180_cal_vidguard_40k.jsonl.gz")
    ap.add_argument("--existing-pool", type=Path, default=ROOT / "scratch" / "v180_upload_pack" / "v180_master_train_pool.jsonl.gz")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "scratch" / "v181_mining")
    ap.add_argument("--stage1-cap", type=int, default=65000, help="Max candidates forwarded from Stage 1 to Stage 2")
    ap.add_argument("--max-ai-cands", type=int, default=24000, help="Max high-signal AI candidates exported for 12-teacher committee")
    ap.add_argument("--max-hard-hu-cands", type=int, default=12000, help="Max high-disagreement / med-long hard human candidates exported")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(args.master_db))
    blocked_sha, blocked_vid, blocked_grp, existing_sha = _build_firewall(
        con, args.ojinjin_bench_dir, args.god500, args.cal_40k, args.existing_pool
    )

    # Pull ALL unmined post-2023 real Bilibili comments from master-db (strictly split='train', non-frozen, origin='real_bili')
    rows: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    tier_c = Counter()
    skipped_fw = 0
    for txt, sha, vid, tier, era_b, posted_ts, eff_src, has_pr, pr_s, is_hyb, has_qai in con.execute("""
        SELECT text, text_sha, video_id, epistemic_tier, era_bucket, posted_ts, eff_ai_source,
               has_promo_label, eff_promo_score, is_hybrid_mixed, has_quoted_ai
        FROM samples
        WHERE split = 'train'
          AND is_eval_frozen = 0
          AND origin_type = 'real_bili'
          AND text IS NOT NULL
          AND era_bucket IN ('current_2026', 'mid_llm', 'early_llm')
    """):
        t = str(txt).strip()
        if len(t) < 6:
            continue
        s16 = str(sha)[:16] if sha else text_sha16_v140(t)
        v_str = str(vid or "").strip()
        if s16 in blocked_sha or s16 in existing_sha or s16 in seen_sha or (v_str and v_str in blocked_vid):
            skipped_fw += 1
            continue
        cl, _ = canonicalize_zero_pii_v150(t)
        if len(cl) < 5:
            continue
        grp = make_dedup_group_key_v150(cl)
        if grp in blocked_grp:
            skipped_fw += 1
            continue
        seen_sha.add(s16)
        tier_c[str(tier)] += 1
        rows.append({
            "text": t,
            "clean": cl,
            "sha16": s16,
            "video_id": v_str,
            "src_tier": str(tier),
            "era5": _parse_era5(era_b, posted_ts),
            "eff_ai_source": str(eff_src or "unmined_real_bili"),
            "has_pr": 1.0 if (has_pr and pr_s is not None) else 0.0,
            "y_pr": round(float(pr_s) / 100.0, 4) if (has_pr and pr_s is not None) else 0.0,
            "is_hybrid_mixed": bool(is_hyb),
            "has_quoted_ai": bool(has_qai),
        })
    con.close()
    print(
        f"[Corpus] Loaded {len(rows):,} BRAND-NEW zero-leak post-2023 real Bilibili comments "
        f"(tiers={dict(tier_c)}, firewall_excluded={skipped_fw:,})",
        flush=True,
    )

    sys.path.insert(0, str(args.ojinjin_v15_dir / "src"))
    from ojinjinnet import OjinjinClassifier  # noqa: E402

    eng17 = MeguvizV170CascadeEngine(args.v171_dir, threads=args.threads, r0_threads=args.threads)
    oj_nano = OjinjinClassifier(args.ojinjin_v15_dir / "models" / "nano", num_threads=args.threads, parallel_buckets=True)

    cleans = [r["clean"] for r in rows]
    raw_texts = [r["text"] for r in rows]

    # Stage 1: Fast dual-probe screen across ALL unmined rows
    p_r0 = _score_v171_r0(eng17, cleans, bs=256)
    p_nano = _score_ojinjin(oj_nano, raw_texts, bs=512, tag="Stage1 OjinjinNet-Nano-v1.5")
    oj_nano.close()

    lens = np.array([len(c) for c in cleans], dtype=np.int32)
    s1_score = np.maximum(p_r0, p_nano) + 0.15 * np.abs(p_r0 - p_nano)
    s1_mask = (p_r0 >= 0.15) | (p_nano >= 0.15) | ((lens >= 45) & (np.maximum(p_r0, p_nano) >= 0.07))
    s1_idx = np.where(s1_mask)[0]
    if len(s1_idx) > args.stage1_cap:
        order = np.argsort(-s1_score[s1_idx])[: args.stage1_cap]
        s1_idx = s1_idx[order]
    else:
        s1_idx = s1_idx[np.argsort(-s1_score[s1_idx])]
    print(
        f"[Stage1 Done] {len(s1_idx):,}/{len(rows):,} candidates passed funnel "
        f"(p_r0>=0.5: {int((p_r0>=0.5).sum()):,}, p_nano>=0.5: {int((p_nano>=0.5).sum()):,}, "
        f"both>=0.5: {int(((p_r0>=0.5)&(p_nano>=0.5)).sum()):,}, oj_only>=0.5: {int(((p_nano>=0.5)&(p_r0<0.2)).sum()):,})",
        flush=True,
    )

    # Stage 2: Precision dual-probe on Stage-1 survivors (`v1.7.1-DC Deep` + `OjinjinNet-Pro v1.5.0`)
    s2_cleans = [cleans[i] for i in s1_idx]
    s2_raws = [raw_texts[i] for i in s1_idx]
    p_deep = _score_v171_deep(eng17, s2_cleans, bs=64)
    oj_pro = OjinjinClassifier(args.ojinjin_v15_dir / "models" / "pro", num_threads=args.threads, parallel_buckets=True)
    p_pro = _score_ojinjin(oj_pro, s2_raws, bs=128, tag="Stage2 OjinjinNet-Pro-v1.5")
    oj_pro.close()

    # Select balanced high-yield candidates for 12-Teacher Committee grading (ZERO OjinjinNet labels copied!)
    p_max = np.maximum(p_deep, p_pro)
    p_diff = np.abs(p_deep - p_pro)
    s2_lens = lens[s1_idx]

    ai_cand_local = np.where(p_max >= 0.25)[0]
    ai_cand_local = ai_cand_local[np.argsort(-p_max[ai_cand_local])[: args.max_ai_cands]]
    ai_set = set(ai_cand_local.tolist())

    rem_local = np.array([j for j in range(len(s1_idx)) if j not in ai_set], dtype=np.int64)
    # Prioritize high disagreement + medium-long hard humans (len>=45) among remaining survivors
    hu_pri = p_diff[rem_local] + 0.50 * p_max[rem_local] + 0.25 * (s2_lens[rem_local] >= 45).astype(np.float32)
    hu_cand_local = rem_local[np.argsort(-hu_pri)[: args.max_hard_hu_cands]] if len(rem_local) > 0 else np.zeros((0,), np.int64)

    out_path = args.out_dir / "v181_mined_real_bili_candidates_36k.jsonl.gz"
    n_written = 0
    bucket_counts = Counter()
    len_counts = Counter()
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=4) as gf:
        for bname, idxs in [("ai_high_signal", ai_cand_local), ("hard_boundary_human", hu_cand_local)]:
            for lj in idxs:
                gi = int(s1_idx[int(lj)])
                r = rows[gi]
                # Double-check zero firewall overlap before writing!
                assert r["sha16"] not in blocked_sha
                if r["video_id"]:
                    assert r["video_id"] not in blocked_vid
                L = len(r["text"])
                lb = "<30" if L < 30 else ("30-49" if L < 50 else ("50-149" if L < 150 else ("150-299" if L < 300 else ">=300")))
                len_counts[lb] += 1
                # Tag discovery source purely for mining telemetry (NO labels set; 12-teacher committee grades from scratch!)
                pd, pp = float(p_deep[lj]), float(p_pro[lj])
                if pd >= 0.5 and pp >= 0.5:
                    reason = "both_high"
                elif pp >= 0.5 and pd < 0.35:
                    reason = "oj15_discovery"
                elif pd >= 0.5 and pp < 0.35:
                    reason = "v171_discovery"
                else:
                    reason = "boundary_disagree"
                bucket_counts[f"{bname}:{reason}"] += 1
                rec = {
                    "text": r["text"],
                    "sha16": r["sha16"],
                    "video_id": r["video_id"],
                    "origin_type": "real_bili",
                    "tier": "T2_UNGRADED_MINED",
                    "eff_ai_source": f"v181_mined_{reason}",
                    "era5": r["era5"],
                    "sub4": -1,
                    "y_ai": 0.0,
                    "y_pr": r["y_pr"],
                    "has_ai": 0.0,  # Strictly ungraded until 12-Teacher Dodeca-Prism Super-Committee grades it!
                    "has_pr": r["has_pr"],
                    "is_hybrid_mixed": r["is_hybrid_mixed"],
                    "has_quoted_ai": r["has_quoted_ai"],
                    "trust_weight": 1.0,
                    "mining_bucket": bname,
                    "mining_reason": reason,
                }
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1

    summary = {
        "total_unmined_scanned": len(rows),
        "firewall_excluded": skipped_fw,
        "stage1_passed": int(len(s1_idx)),
        "stage2_stats": {
            "v171_deep_ge_05": int((p_deep >= 0.5).sum()),
            "oj15_pro_ge_05": int((p_pro >= 0.5).sum()),
            "both_ge_05": int(((p_deep >= 0.5) & (p_pro >= 0.5)).sum()),
            "oj15_pro_only_ge_05_v171_lt_035": int(((p_pro >= 0.5) & (p_deep < 0.35)).sum()),
            "v171_only_ge_05_oj15_lt_035": int(((p_deep >= 0.5) & (p_pro < 0.35)).sum()),
            "either_ge_05": int((p_max >= 0.5).sum()),
            "either_ge_075": int((p_max >= 0.75).sum()),
        },
        "exported_candidates": n_written,
        "out_file": str(out_path),
        "out_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
        "buckets": dict(bucket_counts),
        "length_dist": dict(len_counts),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / "mining_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== v1.8.1 ZERO-LEAKAGE LOCAL ACTIVE MINING SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
