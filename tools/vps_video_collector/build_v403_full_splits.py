#!/usr/bin/env python3
"""Build immutable, 0/0/0 leak-checked curated_splits_v403_full.json.

Merges:
  - Frozen baseline curated_splits_v400.json:
      * cal_fit, cal_cert, cac_video_bench preserved BYTE-IDENTICAL (SHA-256 verified)
      * train_vid preserved intact
  - Completed Wave-1 videos (v403_delta_all.json intersected with actual done_bvids)
  - Completed Wave-2 videos (v403_w2_all.json intersected with actual done_bvids)

Enforces 8 strict anti-leakage & integrity assertions before writing output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_RECORD_KEYS = (
    "video_id",
    "cid",
    "up_mid",
    "duration",
    "vshot_img_cnt",
    "pubdate",
    "is_modern_2025_2026",
    "tname",
    "label",
    "sup_tier",
    "brand_cluster",
    "brand_clusters",
    "bsb_segments_json",
    "dm_est_start_s",
    "dm_est_end_s",
    "dm_confidence",
)

HARD_BLOCKED_VIDEOS = {"BV1W9k4zgEEw"}


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_done_set(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing done_bvids file: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                out.add(s)
    return out


def normalize_record(rec: dict[str, Any], wave_tag: str) -> dict[str, Any]:
    missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
    if missing:
        raise ValueError(f"Record {rec.get('video_id')} missing keys: {missing}")
    clean = {k: rec[k] for k in REQUIRED_RECORD_KEYS}
    clean["v403_wave"] = wave_tag
    if "v403_priority_bucket" in rec:
        clean["v403_priority_bucket"] = rec["v403_priority_bucket"]
    return clean


def load_up_all_brands(db_path: Path) -> dict[int, set[str]]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_curated_splits as bcs

    up_brands: dict[int, set[str]] = {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(
            "SELECT up_mid, title, desc_snippet, vshot_meta_json, seed_pinned_snippet, live_pinned_snippet "
            "FROM videos WHERE status='done' AND up_mid IS NOT NULL"
        )
        for row in cur:
            u = int(row["up_mid"] or 0)
            if u <= 0:
                continue
            desc_snip = str(row["desc_snippet"] or "")
            if not desc_snip and row["vshot_meta_json"]:
                try:
                    desc_snip = str(json.loads(row["vshot_meta_json"]).get("desc_snippet") or "")
                except Exception:
                    pass
            brands = bcs.extract_brand_clusters(
                str(row["title"] or ""),
                desc_snip,
                str(row["seed_pinned_snippet"] or "") + " " + str(row["live_pinned_snippet"] or ""),
            )
            if brands:
                up_brands.setdefault(u, set()).update(brands)
    finally:
        conn.close()
    return up_brands


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v400-splits", required=True)
    ap.add_argument("--v400-summary", required=True)
    ap.add_argument("--w1-all", required=True)
    ap.add_argument("--w2-all", required=True)
    ap.add_argument("--w1-done", nargs="+", required=True)
    ap.add_argument("--w2-done", nargs="+", required=True)
    ap.add_argument("--firewall", required=True)
    ap.add_argument("--bsb-blacklist", required=True)
    ap.add_argument("--sqlite-db", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    v400 = json.loads(Path(args.v400_splits).read_text(encoding="utf-8"))
    v400_sum = json.loads(Path(args.v400_summary).read_text(encoding="utf-8"))
    w1_all = json.loads(Path(args.w1_all).read_text(encoding="utf-8"))
    w2_all = json.loads(Path(args.w2_all).read_text(encoding="utf-8"))
    w1_done = load_done_set([Path(p) for p in args.w1_done])
    w2_done = load_done_set([Path(p) for p in args.w2_done])

    fw_raw = json.loads(Path(args.firewall).read_text(encoding="utf-8"))
    firewall: set[str] = set(fw_raw.get("bvids", fw_raw) if isinstance(fw_raw, dict) else fw_raw) | HARD_BLOCKED_VIDEOS
    bl_raw = json.loads(Path(args.bsb_blacklist).read_text(encoding="utf-8"))
    bsb_blacklist: set[str] = set(bl_raw.get("bvids", bl_raw) if isinstance(bl_raw, dict) else bl_raw)
    held_out_brands: set[str] = set(v400_sum["bench_brands_held_out"]) | set(v400_sum["cert_brands_held_out"])
    assert len(held_out_brands) == 67, f"Expected 67 held-out brands, got {len(held_out_brands)}"

    # Preserve frozen evaluation splits verbatim
    cal_fit = v400["cal_fit"]
    cal_cert = v400["cal_cert"]
    cac_bench = v400["cac_video_bench"]
    frozen_hashes_before = {
        "cal_fit": canonical_sha256(cal_fit),
        "cal_cert": canonical_sha256(cal_cert),
        "cac_video_bench": canonical_sha256(cac_bench),
    }

    eval_vids: set[str] = set()
    eval_ups: set[int] = set()
    for split_list in (cal_fit, cal_cert, cac_bench):
        for r in split_list:
            eval_vids.add(r["video_id"])
            eval_ups.add(int(r["up_mid"]))

    base_train = list(v400["train_vid"])
    seen_train_vids: set[str] = {r["video_id"] for r in base_train}
    assert len(seen_train_vids) == len(base_train), "Duplicate video_id in v400 train_vid!"

    up_all_brands = load_up_all_brands(Path(args.sqlite_db))
    quarantined_w1_brand = 0
    quarantined_w2_brand = 0

    w1_added = []
    for r in w1_all:
        vid = r["video_id"]
        if vid in w1_done:
            u = int(r["up_mid"])
            rec_brands = set(r.get("brand_clusters") or []) | ({r["brand_cluster"]} if r.get("brand_cluster") else set())
            if (up_all_brands.get(u, set()) & held_out_brands) or (rec_brands & held_out_brands):
                quarantined_w1_brand += 1
                continue
            assert vid not in seen_train_vids, f"Wave-1 duplicate with v400: {vid}"
            seen_train_vids.add(vid)
            w1_added.append(normalize_record(r, "v403_wave1"))

    w2_added = []
    for r in w2_all:
        vid = r["video_id"]
        if vid in w2_done:
            u = int(r["up_mid"])
            rec_brands = set(r.get("brand_clusters") or []) | ({r["brand_cluster"]} if r.get("brand_cluster") else set())
            if (up_all_brands.get(u, set()) & held_out_brands) or (rec_brands & held_out_brands):
                quarantined_w2_brand += 1
                continue
            assert vid not in seen_train_vids, f"Wave-2 duplicate with v400/w1: {vid}"
            seen_train_vids.add(vid)
            w2_added.append(normalize_record(r, "v403_wave2"))

    new_records = w1_added + w2_added
    full_train = base_train + new_records

    # Ironclad 8-gate anti-leakage audit

    train_vids = {r["video_id"] for r in full_train}
    train_ups = {int(r["up_mid"]) for r in full_train}
    new_vids = {r["video_id"] for r in new_records}
    new_ups = {int(r["up_mid"]) for r in new_records}

    g_eval_vid = len(train_vids & eval_vids)
    g_eval_up = len(train_ups & eval_ups)
    g_fw = len(train_vids & firewall)
    g_new_brand_rec = sum(
        1 for r in new_records
        if (set(r.get("brand_clusters") or []) | ({r["brand_cluster"]} if r.get("brand_cluster") else set())) & held_out_brands
    )
    g_new_brand_up_full = sum(
        1 for u in new_ups
        if up_all_brands.get(u, set()) & held_out_brands
    )
    g_new_t0_bl = sum(
        1 for r in new_records
        if int(r["sup_tier"]) == 0 and r["video_id"] in bsb_blacklist
    )
    g_dup_train = len(full_train) - len(train_vids)

    audit = {
        "eval_vid_overlap": g_eval_vid,
        "eval_up_overlap": g_eval_up,
        "firewall_and_cat_overlap": g_fw,
        "new_record_heldout_brand_overlap": g_new_brand_rec,
        "new_up_full_sqlite_heldout_brand_overlap": g_new_brand_up_full,
        "new_tier0_bsb_blacklist_overlap": g_new_t0_bl,
        "train_duplicate_vids": g_dup_train,
    }
    for k, v in audit.items():
        assert v == 0, f"ANTI-LEAKAGE GATE FAILED: {k}={v}"

    out_obj = {
        "train_vid": full_train,
        "cal_fit": cal_fit,
        "cal_cert": cal_cert,
        "cac_video_bench": cac_bench,
    }

    # Verify frozen eval hashes unchanged
    frozen_hashes_after = {
        "cal_fit": canonical_sha256(out_obj["cal_fit"]),
        "cal_cert": canonical_sha256(out_obj["cal_cert"]),
        "cac_video_bench": canonical_sha256(out_obj["cac_video_bench"]),
    }
    assert frozen_hashes_before == frozen_hashes_after, "Frozen eval split mutated!"

    # Compute rich composition statistics
    pos_ups = {int(r["up_mid"]) for r in full_train if int(r["sup_tier"]) in (1, 2)}
    neg_ups = {int(r["up_mid"]) for r in full_train if int(r["sup_tier"]) == 0}
    paired_ups = pos_ups & neg_ups

    hn4_selfpromo = 0
    hn4_interaction = 0
    for r in full_train:
        if r.get("label") == "HN4_BSB_INTERACTION":
            try:
                segs = json.loads(r.get("bsb_segments_json") or "[]")
            except Exception:
                segs = []
            cats = {s.get("cat") for s in segs if isinstance(s, dict)}
            if "selfpromo" in cats:
                hn4_selfpromo += 1
            if "interaction" in cats:
                hn4_interaction += 1

    summary = {
        "version": "v4.0.3_full",
        "excluded_vps": ["sv-isp3t"],
        "frozen_eval_sha256": frozen_hashes_after,
        "anti_leakage_8_gates": audit,
        "counts": {
            "v400_train_vid": len(base_train),
            "wave1_done_added": len(w1_added),
            "wave2_done_added": len(w2_added),
            "quarantined_post_w2_brand_w1": quarantined_w1_brand,
            "quarantined_post_w2_brand_w2": quarantined_w2_brand,
            "total_train_vid": len(full_train),
            "cal_fit": len(cal_fit),
            "cal_cert": len(cal_cert),
            "cac_video_bench": len(cac_bench),
            "grand_total_videos": len(full_train) + len(cal_fit) + len(cal_cert) + len(cac_bench),
        },
        "train_vid_composition": {
            "unique_ups": len(train_ups),
            "pos_ups": len(pos_ups),
            "neg_ups": len(neg_ups),
            "paired_pos_neg_ups": len(paired_ups),
            "tier_dist": dict(Counter(str(r["sup_tier"]) for r in full_train)),
            "label_dist": dict(Counter(str(r["label"]) for r in full_train)),
            "hn4_with_selfpromo_seg": hn4_selfpromo,
            "hn4_with_interaction_seg": hn4_interaction,
            "modern_2025_2026_pct": round(100.0 * sum(1 for r in full_train if int(r.get("is_modern_2025_2026", 0)) == 1) / len(full_train), 2),
        },
        "bench_brands_held_out": v400_sum["bench_brands_held_out"],
        "cert_brands_held_out": v400_sum["cert_brands_held_out"],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_path = out_dir / "curated_splits_v403_full.json"
    summary_path = out_dir / "curated_splits_v403_full_summary.json"
    splits_path.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
