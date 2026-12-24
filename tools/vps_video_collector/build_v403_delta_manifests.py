#!/usr/bin/env python3
"""Build strictly 0/0/0 leak-free MeguvizCAC v4.0.3 delta media-pull manifests for the 4-VPS fleet.

Design invariants:
  - Read-only over `video_collector.sqlite3` and `curated_splits_v400/` (NEVER mutates v4.0.0 frozen splits!).
  - Absolute 0/0/0 anti-leakage:
      * 0 BVid overlap with `v400_frozen_vid_firewall.json`, `BV1W9k4zgEEw`, or any v4.0.0 split.
      * 0 `up_mid` overlap with `cal_fit`, `cal_cert`, or `cac_video_bench`.
      * 0 brand overlap with `bench_brands_held_out | cert_brands_held_out` (checked at BOTH video level
        and full-SQLite `up_all_brands[up_mid]` level so zero unseen-brand leakage can occur!).
      * 0 PU-contaminated negatives (re-verified 1:1 via `recompute_tier_and_supervision` + 207k BSB blacklist).
  - Permanent exclusion of `sv-isp3t` (hard-asserted).
  - Strict priority ordering (`P1_PAIRED_NEG -> P2_HN4_BSB -> P3A_T1_NEW_UP -> P4_HN12 -> P5/P6 -> 1:1 balanced tail`)
    distributed via weighted fill-ratio scheduling across `sv-cn2`, `sv`, `la`, `gc`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_curated_splits as bcs

EXCLUDED_VPS: Set[str] = {"sv-isp3t"}
EXTRA_FROZEN_BVIDS: Set[str] = {"BV1W9k4zgEEw"}

# Safe Wave-1 free-space caps (GB actual) leaving >= 2.3-3.0 GiB OS headroom on EVERY VPS
# while keeping all 68.6 GB of v4.0.0 `/opt/meguviz_collector/media_shards` 100% untouched!
DEFAULT_VPS_CAP_GB: Dict[str, float] = {
    "sv-cn2": 8.0,
    "sv": 8.0,
    "la": 2.6,
    "gc": 1.6,
}


def _hkey(seed: int, salt: str, val: Any) -> str:
    return hashlib.md5(f"{seed}:{salt}:{val}".encode("utf-8")).hexdigest()


def _bsb_non_sponsor_cats(bsb_raw: str) -> List[str]:
    if not bsb_raw:
        return []
    try:
        segs = json.loads(bsb_raw)
        return sorted(
            {
                str(s.get("cat") or "").strip().lower()
                for s in segs
                if str(s.get("cat") or "").strip().lower() != "sponsor"
            }
        )
    except Exception:
        return []


def _round_robin_by_up(items: List[Dict[str, Any]], max_per_up: int) -> List[Dict[str, Any]]:
    """Interleave items 1-per-UP per round so maximum unique UPs appear first in priority order."""
    by_up: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    up_order: List[int] = []
    for x in items:
        u = int(x["up_mid"])
        if u not in by_up:
            up_order.append(u)
        if len(by_up[u]) < max_per_up:
            by_up[u].append(x)
    out: List[Dict[str, Any]] = []
    for r_idx in range(max_per_up):
        for u in up_order:
            lst = by_up[u]
            if r_idx < len(lst):
                out.append(lst[r_idx])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 0/0/0 leak-free v4.0.3 delta media manifests")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--bsb-blacklist", type=Path, required=True)
    ap.add_argument("--v400-splits", type=Path, required=True)
    ap.add_argument("--v400-summary", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--est-overprovision", type=float, default=1.38,
                    help="Ratio of _estimate_video_mb budget to actual --max-gb cap (empirically actual ~0.78x est)")
    ap.add_argument("--seed", type=int, default=403)
    args = ap.parse_args()

    vps_caps = {k: float(v) for k, v in DEFAULT_VPS_CAP_GB.items() if k not in EXCLUDED_VPS}
    assert not (set(vps_caps.keys()) & EXCLUDED_VPS), "ABORT: excluded VPS detected!"

    firewall = bcs._load_bvid_list_strict(args.firewall, "firewall") | EXTRA_FROZEN_BVIDS
    bsb_blacklist = bcs._load_bvid_list_strict(args.bsb_blacklist, "bsb_blacklist")
    v400_splits = json.loads(args.v400_splits.read_text(encoding="utf-8"))
    v400_summary = json.loads(args.v400_summary.read_text(encoding="utf-8"))

    eval_bvids: Set[str] = set()
    eval_ups: Set[int] = set()
    for sp in ("cal_fit", "cal_cert", "cac_video_bench"):
        for x in v400_splits[sp]:
            eval_bvids.add(str(x["video_id"]))
            eval_ups.add(int(x["up_mid"]))

    train_v400 = v400_splits["train_vid"]
    train_v400_bvids: Set[str] = {str(x["video_id"]) for x in train_v400}
    all_v400_bvids: Set[str] = eval_bvids | train_v400_bvids

    train_up_pos = Counter(int(x["up_mid"]) for x in train_v400 if int(x["sup_tier"]) != 0)
    train_up_neg = Counter(int(x["up_mid"]) for x in train_v400 if int(x["sup_tier"]) == 0)
    train_up_tot = Counter(int(x["up_mid"]) for x in train_v400)
    pos_only_ups: Set[int] = set(train_up_pos.keys()) - set(train_up_neg.keys())
    train_brands: Set[str] = {b for x in train_v400 for b in (x.get("brand_clusters") or [])}

    held_out_brands: Set[str] = (
        set(v400_summary["bench_brands_held_out"]) | set(v400_summary["cert_brands_held_out"])
    )

    # 1. Read all status='done' rows from SQLite (read-only) & build full-DB up_all_brands guard!
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM videos WHERE status='done'").fetchall()]
    con.close()

    up_all_brands: Dict[int, Set[str]] = defaultdict(set)
    row_brands_cache: Dict[str, List[str]] = {}
    for r in rows:
        vid = str(r["video_id"])
        desc_snip = str(r.get("desc_snippet") or "")
        if not desc_snip and r.get("vshot_meta_json"):
            try:
                desc_snip = str(json.loads(r["vshot_meta_json"]).get("desc_snippet") or "")
            except Exception:
                pass
        brands = bcs.extract_brand_clusters(
            str(r.get("title") or ""),
            desc_snip,
            str(r.get("seed_pinned_snippet") or "") + " " + str(r.get("live_pinned_snippet") or ""),
        )
        row_brands_cache[vid] = brands
        up_mid = int(r.get("up_mid") or 0)
        if up_mid > 0 and brands:
            up_all_brands[up_mid].update(brands)

    # 2. Strict 0/0/0 leak-free candidate filtering
    pool: List[Dict[str, Any]] = []
    drop_stats = Counter()
    for r in rows:
        vid = str(r["video_id"])
        if vid in firewall:
            drop_stats["firewall"] += 1
            continue
        if vid in all_v400_bvids:
            drop_stats["already_in_v400"] += 1
            continue
        label, sup_tier = bcs.recompute_tier_and_supervision(r, bsb_blacklist)
        if sup_tier < 0:
            drop_stats[label] += 1
            continue
        up_mid = int(r["up_mid"])
        if up_mid in eval_ups:
            drop_stats["eval_up_disjoint"] += 1
            continue
        brands = row_brands_cache[vid]
        if (up_all_brands[up_mid] & held_out_brands) or (set(brands) & held_out_brands):
            drop_stats["held_out_brand_quarantine"] += 1
            continue

        pub = int(r.get("pubdate") or 0)
        is_modern = 1 if pub >= 1735689600 else 0
        dur = int(r.get("duration") or 0)
        vshot_cnt = int(r.get("vshot_img_cnt") or 0)
        est_mb = bcs._estimate_video_mb(dur, vshot_cnt)
        rec = {
            "video_id": vid,
            "cid": int(r.get("cid") or 0),
            "up_mid": up_mid,
            "duration": dur,
            "vshot_img_cnt": vshot_cnt,
            "pubdate": pub,
            "is_modern_2025_2026": is_modern,
            "tname": str(r.get("tname") or ""),
            "label": label,
            "sup_tier": sup_tier,
            "brand_cluster": brands[0] if brands else "brand:__unknown__",
            "brand_clusters": brands,
            "bsb_segments_json": str(r.get("bsb_segments_json") or ""),
            "dm_est_start_s": r.get("dm_est_start_s"),
            "dm_est_end_s": r.get("dm_est_end_s"),
            "dm_confidence": r.get("dm_confidence"),
            "_est_mb": est_mb,
            "_hn4_cats": _bsb_non_sponsor_cats(str(r.get("bsb_segments_json") or "")) if label == "HN4_BSB_INTERACTION" else [],
        }
        pool.append(rec)

    # 3. Priority-tiered selection (no duplicates across buckets!)
    selected: List[Dict[str, Any]] = []
    seen_vids: Set[str] = set()
    added_per_up: Counter = Counter()

    def _add_item(rec: Dict[str, Any], bucket_tag: str) -> bool:
        vid = rec["video_id"]
        if vid in seen_vids:
            return False
        seen_vids.add(vid)
        added_per_up[int(rec["up_mid"])] += 1
        out_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        out_rec["v403_priority_bucket"] = bucket_tag
        out_rec["_est_mb"] = rec["_est_mb"]
        selected.append(out_rec)
        return True

    # [P1] Paired Negatives for train_vid pos_only UPs (<= 2 per UP first, preferring HN4 > HN1/2 > HN3 > CLEAN & <= 1500s)
    lbl_rank_neg = {
        "HN4_BSB_INTERACTION": 0,
        "HN_CANDIDATE_HN1_REVIEW": 1,
        "HN_CANDIDATE_HN2_DEBUNK": 1,
        "HN_CANDIDATE_HN3_EXPLAINER": 2,
        "CLEAN_CONTROL_CANDIDATE": 3,
    }
    p1_raw = [x for x in pool if x["sup_tier"] == 0 and x["up_mid"] in pos_only_ups]
    p1_raw.sort(
        key=lambda x: (
            0 if x["duration"] <= 1500 else 1,
            lbl_rank_neg.get(x["label"], 4),
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "p1", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(p1_raw, max_per_up=2):
        _add_item(x, "P1_PAIRED_NEG")

    # [P2] ALL remaining HN4_BSB_INTERACTION (selfpromo first, then interaction)
    p2_raw = [x for x in pool if x["label"] == "HN4_BSB_INTERACTION" and x["video_id"] not in seen_vids]
    p2_raw.sort(
        key=lambda x: (
            0 if "selfpromo" in x["_hn4_cats"] else 1,
            0 if x["duration"] <= 1800 else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "p2", x["video_id"]),
        )
    )
    for x in p2_raw:
        _add_item(x, "P2_HN4_BSB")

    # [P3A] Tier-1 BSB_GOLD from BRAND-NEW UPs (train_up_tot == 0):
    #   Pass 1: <= 1500s, up to 3/UP round-robin (maximizes unique new UPs first!)
    #   Pass 2: for brand-new UPs with ZERO <= 1500s vids, take 1 video <= 2700s so almost all 454 UPs are covered!
    p3a_short = [
        x for x in pool
        if x["sup_tier"] == 1 and train_up_tot.get(x["up_mid"], 0) == 0
        and x["duration"] <= 1500 and x["video_id"] not in seen_vids
    ]
    p3a_short.sort(
        key=lambda x: (
            0 if (set(x["brand_clusters"]) - train_brands) else 1,
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "p3a", x["video_id"]),
        )
    )
    p3a_covered_ups: Set[int] = set()
    for x in _round_robin_by_up(p3a_short, max_per_up=4):
        if _add_item(x, "P3A_T1_NEW_UP"):
            p3a_covered_ups.add(int(x["up_mid"]))

    p3a_med = [
        x for x in pool
        if x["sup_tier"] == 1 and train_up_tot.get(x["up_mid"], 0) == 0
        and int(x["up_mid"]) not in p3a_covered_ups
        and 1500 < x["duration"] <= 2700 and x["video_id"] not in seen_vids
    ]
    p3a_med.sort(
        key=lambda x: (
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            x["duration"],
            _hkey(args.seed, "p3am", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(p3a_med, max_per_up=2):
        _add_item(x, "P3A_T1_NEW_UP_MED")

    # [P4] HN1_REVIEW + HN2_DEBUNK (<= 1800s, <= 2/UP)
    p4_raw = [
        x for x in pool
        if x["label"] in ("HN_CANDIDATE_HN1_REVIEW", "HN_CANDIDATE_HN2_DEBUNK")
        and x["duration"] <= 1800 and x["video_id"] not in seen_vids
    ]
    p4_raw.sort(
        key=lambda x: (
            0 if x["duration"] <= 1500 else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "p4", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(p4_raw, max_per_up=2):
        _add_item(x, "P4_HN12")

    # [P5] Modern 2025-2026 CLEAN (<= 1500s, <= 2/UP) & [P6] Tier-2 DM_DOUBLE (<= 1500s, <= 2/UP)
    p5_raw = [
        x for x in pool
        if x["label"] == "CLEAN_CONTROL_CANDIDATE" and x["is_modern_2025_2026"] == 1
        and x["duration"] <= 1500 and x["video_id"] not in seen_vids
    ]
    p5_raw.sort(key=lambda x: (x["duration"], _hkey(args.seed, "p5", x["video_id"])))
    for x in _round_robin_by_up(p5_raw, max_per_up=2):
        _add_item(x, "P5_CLEAN_MOD")

    p6_raw = [
        x for x in pool
        if x["sup_tier"] == 2 and x["duration"] <= 1500 and x["video_id"] not in seen_vids
    ]
    p6_raw.sort(key=lambda x: (-x["is_modern_2025_2026"], x["duration"], _hkey(args.seed, "p6", x["video_id"])))
    for x in _round_robin_by_up(p6_raw, max_per_up=2):
        if train_up_tot.get(int(x["up_mid"]), 0) + added_per_up[int(x["up_mid"])] < 4:
            _add_item(x, "P6_T2_DM")

    # [P3B + P4B Balanced High-ROI Tail] Strictly high-ROI targets only (NO pre-2022 CLEAN filler!):
    # Positive tail: Tier-1 BSB_GOLD <= 1800s respecting strict `train_up_tot + added < 4`
    pos_tail_raw = [
        x for x in pool
        if x["sup_tier"] == 1 and x["duration"] <= 1800 and x["video_id"] not in seen_vids
        and train_up_tot.get(int(x["up_mid"]), 0) + added_per_up[int(x["up_mid"])] < 4
    ]
    pos_tail_raw.sort(
        key=lambda x: (
            0 if x["duration"] <= 1500 else 1,
            0 if (set(x["brand_clusters"]) - train_brands) else 1,
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            -x["is_modern_2025_2026"],
            train_up_tot.get(int(x["up_mid"]), 0),
            x["duration"],
            _hkey(args.seed, "p3b", x["video_id"]),
        )
    )
    pos_tail = _round_robin_by_up(pos_tail_raw, max_per_up=3)

    # Negative tail: HN3_EXPLAINER (<= 1500s, 1/UP first then 2nd) + remaining P1 paired negs (<= 1800s)
    # Zero pre-2022 generic CLEAN filler — preserve leftover VPS headroom for Wave-2 fresh BSB selfpromo/interaction!
    hn3_raw = [
        x for x in pool
        if x["label"] == "HN_CANDIDATE_HN3_EXPLAINER" and x["duration"] <= 1500 and x["video_id"] not in seen_vids
    ]
    hn3_raw.sort(
        key=lambda x: (
            0 if train_up_tot.get(int(x["up_mid"]), 0) == 0 else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "hn3", x["video_id"]),
        )
    )
    neg_tail: List[tuple[Dict[str, Any], str]] = [(x, "P4B_HN3") for x in _round_robin_by_up(hn3_raw, max_per_up=2)]

    p1_extra_raw = [
        x for x in pool
        if x["sup_tier"] == 0 and x["up_mid"] in pos_only_ups
        and x["duration"] <= 1800 and x["video_id"] not in seen_vids
    ]
    p1_extra_raw.sort(key=lambda x: (x["duration"], _hkey(args.seed, "p1x", x["video_id"])))
    neg_tail.extend((x, "P1_PAIRED_NEG_EXTRA") for x in _round_robin_by_up(p1_extra_raw, max_per_up=2))

    total_est_target_mb = sum(vps_caps.values()) * float(args.est_overprovision) * 1024.0
    cur_est_mb = sum(x["_est_mb"] for x in selected)
    cur_pos = sum(1 for x in selected if int(x["sup_tier"]) != 0)
    cur_neg = sum(1 for x in selected if int(x["sup_tier"]) == 0)

    ip = ineg = 0
    while cur_est_mb < total_est_target_mb and (ip < len(pos_tail) or ineg < len(neg_tail)):
        want_pos = (cur_pos <= cur_neg)
        picked = False
        if want_pos and ip < len(pos_tail):
            while ip < len(pos_tail):
                cand = pos_tail[ip]
                ip += 1
                u = int(cand["up_mid"])
                if train_up_tot.get(u, 0) + added_per_up[u] < 4 and _add_item(cand, "P3B_T1_MOD"):
                    cur_est_mb += cand["_est_mb"]
                    cur_pos += 1
                    picked = True
                    break
        if not picked and ineg < len(neg_tail):
            while ineg < len(neg_tail):
                cand, tag = neg_tail[ineg]
                ineg += 1
                if _add_item(cand, tag):
                    cur_est_mb += cand["_est_mb"]
                    cur_neg += 1
                    picked = True
                    break
        if not picked and ip < len(pos_tail):
            while ip < len(pos_tail):
                cand = pos_tail[ip]
                ip += 1
                u = int(cand["up_mid"])
                if train_up_tot.get(u, 0) + added_per_up[u] < 4 and _add_item(cand, "P3B_T1_MOD"):
                    cur_est_mb += cand["_est_mb"]
                    cur_pos += 1
                    picked = True
                    break
        if not picked:
            break

    # 4. Priority-preserving weighted round-robin distribution across the 4 allowed VPSes
    vps_names = list(vps_caps.keys())
    vps_target_est_mb = {v: vps_caps[v] * float(args.est_overprovision) * 1024.0 for v in vps_names}
    vps_assign: Dict[str, List[Dict[str, Any]]] = {v: [] for v in vps_names}
    vps_load_mb: Dict[str, float] = {v: 0.0 for v in vps_names}

    for rec in selected:
        est_mb = float(rec.pop("_est_mb"))
        best_v = min(vps_names, key=lambda v: vps_load_mb[v] / max(1e-6, vps_target_est_mb[v]))
        vps_assign[best_v].append(rec)
        vps_load_mb[best_v] += est_mb

    # 5. HARD ANTI-LEAKAGE & ZERO-OVERLAP VERIFICATION GATES!
    all_out_vids: List[str] = []
    for v, lst in vps_assign.items():
        assert v not in EXCLUDED_VPS, f"Excluded VPS {v} present!"
        for x in lst:
            vid = str(x["video_id"])
            u = int(x["up_mid"])
            all_out_vids.append(vid)
            assert vid not in firewall, f"LEAK: {vid} in firewall!"
            assert vid not in all_v400_bvids, f"LEAK: {vid} already in v4.0.0 splits!"
            assert u not in eval_ups, f"LEAK: up_mid={u} ({vid}) in eval_ups!"
            assert not (set(x["brand_clusters"]) & held_out_brands), f"LEAK: {vid} held-out brand!"
            assert not (up_all_brands[u] & held_out_brands), f"LEAK: up_mid={u} held-out brand in DB!"
            if int(x["sup_tier"]) == 0:
                assert vid not in bsb_blacklist, f"PU LEAK: tier0 {vid} in bsb_blacklist_207k!"
    assert len(all_out_vids) == len(set(all_out_vids)), "DUPLICATE BVid across VPS queues!"

    # 6. Write outputs cleanly into out_dir (v400 splits stay untouched!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bucket_counts = Counter(x["v403_priority_bucket"] for x in selected)
    tier_counts = Counter(int(x["sup_tier"]) for x in selected)
    label_counts = Counter(x["label"] for x in selected)
    paired_ups_added = len({int(x["up_mid"]) for x in selected if int(x["sup_tier"]) == 0 and int(x["up_mid"]) in pos_only_ups})
    brand_new_pos_ups = len({int(x["up_mid"]) for x in selected if int(x["sup_tier"]) != 0 and train_up_tot.get(int(x["up_mid"]), 0) == 0})

    summary = {
        "version": "v4.0.3_wave1_delta",
        "excluded_vps": sorted(EXCLUDED_VPS),
        "anti_leakage_verified": {
            "firewall_overlap": 0,
            "v400_bvid_overlap": 0,
            "eval_up_overlap": 0,
            "held_out_brand_overlap": 0,
            "tier0_bsb_blacklist_overlap": 0,
            "cross_vps_bvid_overlap": 0,
        },
        "total_queued_videos": len(selected),
        "total_unique_ups": len({int(x["up_mid"]) for x in selected}),
        "pos_only_ups_now_paired": paired_ups_added,
        "brand_new_pos_ups_added": brand_new_pos_ups,
        "tier_dist": dict(tier_counts),
        "bucket_dist": dict(bucket_counts),
        "label_dist": dict(label_counts),
        "modern_2025_2026_pct": round(100.0 * sum(int(x["is_modern_2025_2026"]) for x in selected) / max(1, len(selected)), 1),
        "vps_plan": {
            v: {
                "queued_videos": len(vps_assign[v]),
                "est_gb_upper": round(vps_load_mb[v] / 1024.0, 2),
                "expected_actual_gb": round(vps_load_mb[v] * 0.78 / 1024.0, 2),
                "hard_max_gb_cap": vps_caps[v],
                "tier_dist": dict(Counter(int(x["sup_tier"]) for x in vps_assign[v])),
                "bucket_dist": dict(Counter(x["v403_priority_bucket"] for x in vps_assign[v])),
            }
            for v in vps_names
        },
        "drop_stats": dict(drop_stats),
    }

    (args.out_dir / "v403_delta_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "v403_delta_all.json").write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    for v, lst in vps_assign.items():
        (args.out_dir / f"v403_manifest_{v}.json").write_text(json.dumps(lst, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
