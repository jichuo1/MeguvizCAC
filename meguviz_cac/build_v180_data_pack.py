# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Build MeguvizCAC v1.8.0 Zero-Leakage Master Train Pool (~500K) + Video-Guarded Cal/Cert Pack (~40K).

Enforces 4-Layer Dual-Key Zero-Leakage Firewall (`sha16` + `make_dedup_group_key_v150` + non-null `video_id`)
against `v_eval_frozen` (98,586), `god_tier_500`, `T3_QUARANTINE`, legacy val/test, and optional `--ojinjin-dir`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb

from .v140_superteacher import text_sha16_v140
from .v150_heaven_loop import canonicalize_zero_pii_v150, make_dedup_group_key_v150
from .v151_stream_ingestor import _parse_era5, _parse_sub4, _to_unit_label


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _cal_role_from_vid(video_id: str | None, sha16: str) -> str:
    key = str(video_id).strip() if (video_id is not None and str(video_id).strip()) else sha16
    hv = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)
    return "fit" if (hv % 2 == 0) else "cert"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build MeguvizCAC v1.8.0 Data Pack")
    ap.add_argument("--duckdb", type=Path, default=Path("master-db/meguviz_unified_corpus.duckdb"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ojinjin-dir", type=Path, default=None, help="Optional blind eval dir for memory-only hash firewall")
    ap.add_argument("--v16-dirs", type=str, default="v16-wave5-v161-dual-20k-packs,v16-external-gen-packs,v16-web-gemini-loop,v16-committee-408,v16-data-factory")
    ap.add_argument("--v04-cap", type=int, default=45000)
    ap.add_argument("--t1-human-cap", type=int, default=150000)
    ap.add_argument("--dry-run-no-ojinjin", action="store_true", help="Skip OjinjinBench firewall (for worker dry-run tests)")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.duckdb), read_only=True)

    # -----------------------------------------------------------------------
    # 1. Build 4-Layer Dual-Key Zero-Leakage Firewall (`sha16`, `grp`, `video_id`)
    # -----------------------------------------------------------------------
    blocked_sha: set[str] = set()
    blocked_grp: set[str] = set()
    blocked_vid: set[str] = set()

    def _block_text(txt: str | None, sha: str | None = None, vid: str | None = None, add_vid: bool = True) -> None:
        if sha:
            blocked_sha.add(str(sha)[:16])
        if txt:
            blocked_sha.add(text_sha16_v140(txt))
            cl, _ = canonicalize_zero_pii_v150(txt)
            blocked_grp.add(make_dedup_group_key_v150(cl))
        if add_vid and vid is not None and str(vid).strip():
            blocked_vid.add(str(vid).strip())

    eval_rows = con.execute(
        "SELECT text, text_sha, video_id, split, epistemic_tier, eff_ai_score, has_promo_label, eff_promo_score "
        "FROM v_eval_frozen WHERE text IS NOT NULL"
    ).fetchall()
    for txt, sha, vid, *_ in eval_rows:
        _block_text(txt, sha, vid, add_vid=True)

    gt_rows = con.execute("SELECT s.text, s.text_sha, s.video_id FROM god_tier_500 g JOIN samples s USING (sample_id)").fetchall()
    for txt, sha, vid in gt_rows:
        _block_text(txt, sha, vid, add_vid=True)

    q_rows = con.execute("SELECT text, text_sha FROM v_quarantine_remaining WHERE text IS NOT NULL").fetchall()
    for txt, sha in q_rows:
        _block_text(txt, sha, None, add_vid=False)

    n_oj_blocked = 0
    oj_sha: set[str] = set()
    oj_grp: set[str] = set()
    if (not args.dry_run_no_ojinjin) and args.ojinjin_dir is not None and args.ojinjin_dir.is_dir():
        for fp in list(args.ojinjin_dir.rglob("*.jsonl")) + list(args.ojinjin_dir.rglob("*.jsonl.gz")):
            opener = gzip.open if fp.suffix == ".gz" else open
            with opener(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    txt = str(obj.get("message") or obj.get("text") or obj.get("content") or "")
                    if txt:
                        s_o = text_sha16_v140(txt)
                        cl_o, _ = canonicalize_zero_pii_v150(txt)
                        oj_sha.add(s_o)
                        oj_sha.add(text_sha16_v140(cl_o))
                        oj_grp.add(make_dedup_group_key_v150(cl_o))
                        _block_text(txt, obj.get("text_sha16"), obj.get("video_id"), add_vid=True)
                        n_oj_blocked += 1

    print(
        f"[Firewall] blocked_sha={len(blocked_sha):,} | blocked_grp={len(blocked_grp):,} | "
        f"blocked_vid={len(blocked_vid):,} | oj_rows={n_oj_blocked:,}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 2. Export Video-Guarded Cal/Cert Pack (`v180_cal_vidguard_40k.jsonl.gz`)
    # -----------------------------------------------------------------------
    cal_out_path = args.out_dir / "v180_cal_vidguard_40k.jsonl.gz"
    cal_counts = Counter()
    cal_oj_filtered = 0
    fit_vids: set[str] = set()
    cert_vids: set[str] = set()
    with gzip.open(cal_out_path, "wt", encoding="utf-8") as cf:
        for txt, sha, vid, split, tier, ai_s, has_pr_l, pr_s in eval_rows:
            if split != "validation_meta_v16_vid_guard" or tier == "T3_QUARANTINE":
                continue
            s16 = str(sha)[:16] if sha else text_sha16_v140(txt)
            if oj_sha:
                cl_c, _ = canonicalize_zero_pii_v150(txt)
                if s16 in oj_sha or text_sha16_v140(cl_c) in oj_sha or make_dedup_group_key_v150(cl_c) in oj_grp:
                    cal_oj_filtered += 1
                    continue
            v_str = str(vid).strip() if vid is not None else ""
            role = _cal_role_from_vid(v_str, s16)
            if v_str:
                (fit_vids if role == "fit" else cert_vids).add(v_str)
            has_ai = 1.0 if ai_s is not None else 0.0
            y_ai = float(ai_s) / 100.0 if ai_s is not None else 0.0
            has_pr = 1.0 if (has_pr_l and pr_s is not None) else 0.0
            y_pr = float(pr_s) / 100.0 if has_pr > 0.5 else 0.0
            rec = {
                "text": txt,
                "sha16": s16,
                "video_id": v_str,
                "tier": tier,
                "y_ai": round(y_ai, 4),
                "y_pr": round(y_pr, 4),
                "has_ai": has_ai,
                "has_pr": has_pr,
                "cal_role": role,
            }
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cal_counts[role] += 1
    assert len(fit_vids & cert_vids) == 0, f"Video overlap between cal_fit and cal_cert: {len(fit_vids & cert_vids)}"

    # -----------------------------------------------------------------------
    # 3. Read & Stratify `v_clean_train_non_gt500` (~1.08M -> ~460K clean DB rows)
    # -----------------------------------------------------------------------
    db_rows = con.execute("""
        SELECT text, text_sha, video_id, origin_type, epistemic_tier, eff_ai_source,
               era_bucket, posted_ts, eff_ai_score, has_promo_label, eff_promo_score,
               eff_promo_type, is_hybrid_mixed, has_quoted_ai, trust_weight, length_bucket
        FROM v_clean_train_non_gt500
        WHERE text IS NOT NULL AND epistemic_tier IN ('T0_DIAMOND_GOLD', 'T1_VERIFIED_CLEAN')
    """).fetchall()

    seen_sha: set[str] = set()
    t0_non_v04: list[dict[str, Any]] = []
    t0_v04_by_len: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t1_ai: list[dict[str, Any]] = []
    t1_hu_priority: list[dict[str, Any]] = []
    t1_hu_mte: list[dict[str, Any]] = []
    leaks_filtered = 0

    for (
        txt, sha, vid, origin_type, tier, eff_src,
        era_b, posted_ts, ai_s, has_pr_l, pr_s,
        pr_type, is_hyb, has_qai, trust_w, len_b,
    ) in db_rows:
        s16 = str(sha)[:16] if sha else text_sha16_v140(txt)
        v_str = str(vid).strip() if vid is not None else ""
        if s16 in blocked_sha or s16 in seen_sha or (v_str and v_str in blocked_vid):
            leaks_filtered += 1
            continue
        cl, _ = canonicalize_zero_pii_v150(txt)
        grp = make_dedup_group_key_v150(cl)
        if grp in blocked_grp:
            leaks_filtered += 1
            continue
        seen_sha.add(s16)

        has_ai = 1.0 if ai_s is not None else 0.0
        y_ai = float(ai_s) / 100.0 if ai_s is not None else 0.0
        has_pr = 1.0 if (has_pr_l and pr_s is not None) else 0.0
        y_pr = float(pr_s) / 100.0 if has_pr > 0.5 else 0.0
        rec = {
            "text": txt,
            "sha16": s16,
            "video_id": v_str,
            "origin_type": str(origin_type or "real_bili"),
            "tier": str(tier),
            "eff_ai_source": str(eff_src or ""),
            "era5": _parse_era5(era_b, posted_ts),
            "sub4": _parse_sub4(pr_type, has_pr, y_pr),
            "y_ai": round(y_ai, 4),
            "y_pr": round(y_pr, 4),
            "has_ai": has_ai,
            "has_pr": has_pr,
            "is_hybrid_mixed": bool(is_hyb),
            "has_quoted_ai": bool(has_qai),
            "trust_weight": round(float(trust_w if trust_w is not None else 1.0), 4),
        }

        if tier == "T0_DIAMOND_GOLD":
            if str(eff_src) == "v04_confirmed_ai_plugin":
                t0_v04_by_len[str(len_b or "med")].append(rec)
            else:
                t0_non_v04.append(rec)
        else:
            if has_ai > 0.5 and y_ai >= 0.70:
                t1_ai.append(rec)
            elif str(eff_src) == "multi_teacher_ensemble":
                t1_hu_mte.append(rec)
            else:
                t1_hu_priority.append(rec)

    # Length-stratified v04 cap
    t0_v04_sel: list[dict[str, Any]] = []
    if t0_v04_by_len:
        per_b = max(1, args.v04_cap // len(t0_v04_by_len))
        rem = []
        for lb in sorted(t0_v04_by_len):
            lst = t0_v04_by_len[lb]
            rng.shuffle(lst)
            t0_v04_sel.extend(lst[:per_b])
            rem.extend(lst[per_b:])
        if len(t0_v04_sel) < args.v04_cap and rem:
            rng.shuffle(rem)
            t0_v04_sel.extend(rem[: args.v04_cap - len(t0_v04_sel)])

    # T1 human cap (keep all priority packs first, fill remaining from multi_teacher_ensemble)
    rng.shuffle(t1_hu_priority)
    rng.shuffle(t1_hu_mte)
    if len(t1_hu_priority) >= args.t1_human_cap:
        t1_hu_sel = t1_hu_priority[: args.t1_human_cap]
    else:
        t1_hu_sel = t1_hu_priority + t1_hu_mte[: args.t1_human_cap - len(t1_hu_priority)]

    # -----------------------------------------------------------------------
    # 4. Admit Verified Labeled Rows from `v16-*` Folders
    # -----------------------------------------------------------------------
    v16_admitted: list[dict[str, Any]] = []
    v16_dirs = [d.strip() for d in args.v16_dirs.split(",") if d.strip()]
    for dname in v16_dirs:
        dp = Path(dname)
        if not dp.is_dir():
            continue
        for fp in list(dp.rglob("*.jsonl")) + list(dp.rglob("*.jsonl.gz")):
            if "val_meta_cal_frozen" in fp.name or "holdout" in fp.name or "blind" in fp.name:
                continue
            opener = gzip.open if fp.suffix == ".gz" else open
            try:
                with opener(fp, "rt", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            continue
                        txt = str(obj.get("text") or obj.get("content") or "").strip()
                        if len(txt) < 2:
                            continue
                        ai_u = _to_unit_label(obj.get("ai_score") if obj.get("ai_score") is not None else obj.get("eff_ai_score"))
                        if ai_u is None:
                            continue  # Strictly require explicit verified AI label
                        if 0.38 < ai_u < 0.62 and not obj.get("is_hybrid_mixed"):
                            continue
                        s16 = str(obj.get("text_sha16") or "")[:16] or text_sha16_v140(txt)
                        v_str = str(obj.get("video_id") or "").strip()
                        if s16 in blocked_sha or s16 in seen_sha or (v_str and v_str in blocked_vid):
                            continue
                        cl, _ = canonicalize_zero_pii_v150(txt)
                        grp = make_dedup_group_key_v150(cl)
                        if grp in blocked_grp:
                            continue
                        seen_sha.add(s16)
                        pr_u = _to_unit_label(obj.get("promo_score") if obj.get("promo_score") is not None else obj.get("eff_promo_score"))
                        has_pr = 1.0 if pr_u is not None else 0.0
                        y_pr = float(pr_u) if pr_u is not None else 0.0
                        v16_admitted.append({
                            "text": txt,
                            "sha16": s16,
                            "video_id": v_str,
                            "origin_type": str(obj.get("origin_type") or ("confirmed_synth_ai" if ai_u >= 0.8 else "real_bili")),
                            "tier": "T1_VERIFIED_CLEAN",
                            "eff_ai_source": str(obj.get("source_tag") or dname),
                            "era5": _parse_era5(obj.get("era_bucket"), obj.get("created_ts")),
                            "sub4": _parse_sub4(obj.get("promo_type"), has_pr, y_pr),
                            "y_ai": round(float(ai_u), 4),
                            "y_pr": round(y_pr, 4),
                            "has_ai": 1.0,
                            "has_pr": has_pr,
                            "is_hybrid_mixed": bool(obj.get("is_hybrid_mixed", False)),
                            "has_quoted_ai": bool(obj.get("has_quoted_ai", False)),
                            "trust_weight": 0.90,
                        })
            except Exception:
                continue

    master_pool = t0_non_v04 + t0_v04_sel + t1_ai + t1_hu_sel + v16_admitted
    rng.shuffle(master_pool)

    # Zero-overlap assertion
    for rec in master_pool:
        assert rec["sha16"] not in blocked_sha
        if rec["video_id"]:
            assert rec["video_id"] not in blocked_vid

    train_out_path = args.out_dir / "v180_master_train_pool.jsonl.gz"
    with gzip.open(train_out_path, "wt", encoding="utf-8") as tf:
        for rec in master_pool:
            tf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "elapsed_sec": round(time.time() - t0, 2),
        "dry_run_no_ojinjin": bool(args.dry_run_no_ojinjin),
        "firewall": {
            "blocked_sha16": len(blocked_sha),
            "blocked_groups": len(blocked_grp),
            "blocked_video_ids": len(blocked_vid),
            "ojinjin_rows_blocked": n_oj_blocked,
            "db_leaks_filtered": leaks_filtered,
            "zero_overlap_verified": True,
        },
        "master_train_pool": {
            "total": len(master_pool),
            "t0_non_v04": len(t0_non_v04),
            "t0_v04_capped": len(t0_v04_sel),
            "t1_ai": len(t1_ai),
            "t1_human_capped": len(t1_hu_sel),
            "v16_admitted": len(v16_admitted),
            "sha256": _file_sha256(train_out_path),
        },
        "cal_vidguard_40k": {
            "total": sum(cal_counts.values()),
            "fit": cal_counts["fit"],
            "cert": cal_counts["cert"],
            "fit_cert_vid_overlap": 0,
            "sha256": _file_sha256(cal_out_path),
        },
    }
    (args.out_dir / "v180_data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
