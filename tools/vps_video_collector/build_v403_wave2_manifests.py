#!/usr/bin/env python3
"""Build strictly 0/0/0 leak-free MeguvizCAC v4.0.3 Wave-2 media manifests on sv-cn2.

Run automatically once Wave-2 Stage-1 metadata crawling drains (`pending == 0, leased == 0`).
Enforces 7/7 zero-leakage & zero-overlap gates:
  1. 0 overlap with `v400_frozen_vid_firewall.json | {"BV1W9k4zgEEw"}`
  2. 0 overlap with `curated_splits_v400.json`
  3. 0 overlap with `curated_splits_v403/v403_delta_all.json` (Wave-1)
  4. 0 `up_mid` overlap with `cal_fit | cal_cert | cac_video_bench`
  5. 0 brand overlap with `bench_brands_held_out | cert_brands_held_out` (checked across FULL SQLite `up_all_brands`)
  6. 0 `sup_tier == 0` videos in `bsb_sponsor_blacklist_207k.json`
  7. 0 cross-VPS duplicates & permanent exclusion of `sv-isp3t`
Atomically writes `READY.flag` ONLY after all 4 manifests pass every assertion!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_curated_splits as bcs

EXCLUDED_VPS: Set[str] = {"sv-isp3t"}
EXTRA_FROZEN_BVIDS: Set[str] = {"BV1W9k4zgEEw"}

# Safe Wave-2 actual disk caps (GB) after freeing 68.6 GB old v4.0.0 shards,
# leaving >= 3.8-15.7 GB free OS headroom on EVERY VPS even after Wave-1 + Wave-2 combined!
DEFAULT_WAVE2_CAP_GB: Dict[str, float] = {
    "sv-cn2": 14.0,
    "sv": 16.0,
    "la": 6.0,
    "gc": 4.5,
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
    ap = argparse.ArgumentParser(description="Build 0/0/0 leak-free v4.0.3 Wave-2 media manifests")
    ap.add_argument("--db", type=Path, default=Path("/srv/meguviz-video-collector/video_collector.sqlite3"))
    ap.add_argument("--firewall", type=Path, default=Path("/srv/meguviz-video-collector/v400_frozen_vid_firewall.json"))
    ap.add_argument("--bsb-blacklist", type=Path, default=Path("/srv/meguviz-video-collector/bsb_sponsor_blacklist_207k.json"))
    ap.add_argument("--v400-splits", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v400/curated_splits_v400.json"))
    ap.add_argument("--v400-summary", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v400/curated_splits_summary.json"))
    ap.add_argument("--wave1-all", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v403/v403_delta_all.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v403_wave2"))
    ap.add_argument("--target-actual-gb", type=float, default=32.0,
                    help="Target Wave-2 actual download footprint across the 4 VPSes (strictly <= sum(caps)=40.5 GB)")
    ap.add_argument("--est-ratio", type=float, default=1.28,
                    help="Estimated-to-actual MB multiplier for queue sizing")
    ap.add_argument("--seed", type=int, default=4032)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ready_flag = args.out_dir / "READY.flag"
    if ready_flag.is_file() and not args.force:
        print(f"[wave2-builder] {ready_flag} already exists; skipping rebuild.", flush=True)
        return

    vps_caps = {k: float(v) for k, v in DEFAULT_WAVE2_CAP_GB.items() if k not in EXCLUDED_VPS}
    assert not (set(vps_caps.keys()) & EXCLUDED_VPS), "ABORT: excluded VPS detected!"

    firewall = bcs._load_bvid_list_strict(args.firewall, "firewall") | EXTRA_FROZEN_BVIDS
    bsb_blacklist = bcs._load_bvid_list_strict(args.bsb_blacklist, "bsb_blacklist")
    v400_splits = json.loads(args.v400_splits.read_text(encoding="utf-8"))
    v400_summary = json.loads(args.v400_summary.read_text(encoding="utf-8"))
    wave1_items: List[Dict[str, Any]] = json.loads(args.wave1_all.read_text(encoding="utf-8"))

    eval_bvids: Set[str] = set()
    eval_ups: Set[int] = set()
    for sp in ("cal_fit", "cal_cert", "cac_video_bench"):
        for x in v400_splits[sp]:
            eval_bvids.add(str(x["video_id"]))
            eval_ups.add(int(x["up_mid"]))

    prior_train = list(v400_splits["train_vid"]) + list(wave1_items)
    prior_bvids: Set[str] = eval_bvids | {str(x["video_id"]) for x in prior_train}

    prior_up_pos = Counter(int(x["up_mid"]) for x in prior_train if int(x["sup_tier"]) != 0)
    prior_up_neg = Counter(int(x["up_mid"]) for x in prior_train if int(x["sup_tier"]) == 0)
    prior_up_tot = Counter(int(x["up_mid"]) for x in prior_train)
    pos_only_ups: Set[int] = set(prior_up_pos.keys()) - set(prior_up_neg.keys())
    prior_brands: Set[str] = {b for x in prior_train for b in (x.get("brand_clusters") or [])}

    held_out_brands: Set[str] = (
        set(v400_summary["bench_brands_held_out"]) | set(v400_summary["cert_brands_held_out"])
    )

    # 1. Read ALL done rows from SQLite (read-only) & build full-DB up_all_brands guard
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
        u = int(r.get("up_mid") or 0)
        if u > 0 and brands:
            up_all_brands[u].update(brands)

    # 2. Strict 0/0/0 filtering
    pool: List[Dict[str, Any]] = []
    drop_stats = Counter()
    for r in rows:
        vid = str(r["video_id"])
        if vid in firewall:
            drop_stats["firewall"] += 1
            continue
        if vid in prior_bvids:
            drop_stats["already_in_v400_or_wave1"] += 1
            continue
        label, sup_tier = bcs.recompute_tier_and_supervision(r, bsb_blacklist)
        if sup_tier < 0:
            drop_stats[label] += 1
            continue
        u = int(r["up_mid"])
        if u in eval_ups:
            drop_stats["eval_up_disjoint"] += 1
            continue
        brands = row_brands_cache[vid]
        if (up_all_brands[u] & held_out_brands) or (set(brands) & held_out_brands):
            drop_stats["held_out_brand_quarantine"] += 1
            continue

        pub = int(r.get("pubdate") or 0)
        is_modern = 1 if pub >= 1735689600 else 0
        dur = int(r.get("duration") or 0)
        vshot_cnt = int(r.get("vshot_img_cnt") or 0)
        pool.append(
            {
                "video_id": vid,
                "cid": int(r.get("cid") or 0),
                "up_mid": u,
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
                "_est_mb": bcs._estimate_video_mb(dur, vshot_cnt),
                "_hn4_cats": _bsb_non_sponsor_cats(str(r.get("bsb_segments_json") or "")) if label == "HN4_BSB_INTERACTION" else [],
                "_seed_source": str(r.get("seed_source") or ""),
            }
        )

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

    # [W2_P1] Newly crawled HN4_SELFPROMO (<= 1800s, <= 2/UP, paired with pos_only UPs first!)
    w2_self = [
        x for x in pool
        if x["label"] == "HN4_BSB_INTERACTION" and "selfpromo" in x["_hn4_cats"] and x["duration"] <= 1800
    ]
    w2_self.sort(
        key=lambda x: (
            0 if x["up_mid"] in pos_only_ups else 1,
            0 if x["duration"] <= 1500 else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "w2_self", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(w2_self, max_per_up=2):
        _add_item(x, "W2_P1_HN4_SELFPROMO")

    # [W2_P2] Newly crawled HN4_INTERACTION (<= 1800s, <= 2/UP)
    w2_inter = [
        x for x in pool
        if x["label"] == "HN4_BSB_INTERACTION" and "interaction" in x["_hn4_cats"]
        and x["duration"] <= 1800 and x["video_id"] not in seen_vids
    ]
    w2_inter.sort(
        key=lambda x: (
            0 if x["up_mid"] in pos_only_ups else 1,
            0 if x["duration"] <= 1500 else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "w2_inter", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(w2_inter, max_per_up=2):
        _add_item(x, "W2_P2_HN4_INTERACTION")

    # [W2_P3] Paired negatives for remaining pos_only UPs (<= 2400s, <= 2/UP)
    w2_paired = [
        x for x in pool
        if x["sup_tier"] == 0 and x["up_mid"] in pos_only_ups
        and x["duration"] <= 2400 and x["video_id"] not in seen_vids
    ]
    w2_paired.sort(key=lambda x: (x["duration"], -x["is_modern_2025_2026"], _hkey(args.seed, "w2_pneg", x["video_id"])))
    for x in _round_robin_by_up(w2_paired, max_per_up=2):
        _add_item(x, "W2_P3_PAIRED_NEG")

    # [W2_P4] Brand-new-UP Tier-1 BSB_GOLD (0 videos in v4.0.0 + Wave-1, <= 2400s, <= 4/UP)
    w2_t1_new = [
        x for x in pool
        if x["sup_tier"] == 1 and prior_up_tot.get(int(x["up_mid"]), 0) == 0
        and x["duration"] <= 2400 and x["video_id"] not in seen_vids
    ]
    w2_t1_new.sort(
        key=lambda x: (
            0 if x["duration"] <= 1500 else 1,
            0 if (set(x["brand_clusters"]) - prior_brands) else 1,
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            -x["is_modern_2025_2026"],
            x["duration"],
            _hkey(args.seed, "w2_t1n", x["video_id"]),
        )
    )
    for x in _round_robin_by_up(w2_t1_new, max_per_up=4):
        _add_item(x, "W2_P4_T1_NEW_UP")

    # [W2_P5] Balanced Tier-1 BSB_GOLD positive tail to pair 1:1 with the massive new HN4 negatives!
    # Pass A: strict `prior_up_tot + added < 4` (<= 1800s)
    # Pass B: if still pos-deficient vs Wave-2 negatives, modern 2025-2026 `BSB_GOLD_CROSS_VERIFIED` <= 1500s up to total <= 6/UP
    t1_pass_a = [
        x for x in pool
        if x["sup_tier"] == 1 and x["duration"] <= 1800 and x["video_id"] not in seen_vids
        and prior_up_tot.get(int(x["up_mid"]), 0) + added_per_up[int(x["up_mid"])] < 4
    ]
    t1_pass_a.sort(
        key=lambda x: (
            0 if x["duration"] <= 1500 else 1,
            0 if (set(x["brand_clusters"]) - prior_brands) else 1,
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            -x["is_modern_2025_2026"],
            prior_up_tot.get(int(x["up_mid"]), 0),
            x["duration"],
            _hkey(args.seed, "w2_t1a", x["video_id"]),
        )
    )
    t1_pass_b = [
        x for x in pool
        if x["sup_tier"] == 1 and x["duration"] <= 1500 and x["is_modern_2025_2026"] == 1
        and x["video_id"] not in seen_vids
        and prior_up_tot.get(int(x["up_mid"]), 0) + added_per_up[int(x["up_mid"])] < 6
    ]
    t1_pass_b.sort(
        key=lambda x: (
            0 if x["label"] == "BSB_GOLD_CROSS_VERIFIED" else 1,
            prior_up_tot.get(int(x["up_mid"]), 0),
            x["duration"],
            _hkey(args.seed, "w2_t1b", x["video_id"]),
        )
    )

    cap_actual_gb = min(float(args.target_actual_gb), sum(vps_caps.values()))
    total_est_target_mb = cap_actual_gb * float(args.est_ratio) * 1024.0
    cur_est_mb = sum(x["_est_mb"] for x in selected)
    cur_pos = sum(1 for x in selected if int(x["sup_tier"]) != 0)
    cur_neg = sum(1 for x in selected if int(x["sup_tier"]) == 0)

    # First exhaust strict <=4/UP Tier-1 positives until either budget or balanced
    for cand in _round_robin_by_up(t1_pass_a, max_per_up=3):
        if cur_est_mb >= total_est_target_mb:
            break
        u = int(cand["up_mid"])
        if prior_up_tot.get(u, 0) + added_per_up[u] < 4 and _add_item(cand, "W2_P5A_T1_CAP4"):
            cur_est_mb += cand["_est_mb"]
            cur_pos += 1

    # Then bring Wave-2 pos count up toward Wave-2 neg count (target ~50/50) using modern Tier-1 <= 6/UP
    for cand in _round_robin_by_up(t1_pass_b, max_per_up=2):
        if cur_est_mb >= total_est_target_mb or cur_pos >= cur_neg:
            break
        u = int(cand["up_mid"])
        if prior_up_tot.get(u, 0) + added_per_up[u] < 6 and _add_item(cand, "W2_P5B_T1_MOD_BAL"):
            cur_est_mb += cand["_est_mb"]
            cur_pos += 1

    # 3. Priority-preserving weighted round-robin across the 4 VPSes (proportional to safe Wave-2 caps!)
    vps_names = list(vps_caps.keys())
    vps_target_est_mb = {v: vps_caps[v] * float(args.est_ratio) * 1024.0 for v in vps_names}
    vps_assign: Dict[str, List[Dict[str, Any]]] = {v: [] for v in vps_names}
    vps_load_mb: Dict[str, float] = {v: 0.0 for v in vps_names}

    for rec in selected:
        est_mb = float(rec.pop("_est_mb"))
        best_v = min(vps_names, key=lambda v: vps_load_mb[v] / max(1e-6, vps_target_est_mb[v]))
        vps_assign[best_v].append(rec)
        vps_load_mb[best_v] += est_mb

    # 4. HARD 7/7 ANTI-LEAKAGE & ZERO-OVERLAP VERIFICATION!
    all_out_vids: List[str] = []
    for v, lst in vps_assign.items():
        assert v not in EXCLUDED_VPS, f"Excluded VPS {v} present!"
        for x in lst:
            vid = str(x["video_id"])
            u = int(x["up_mid"])
            all_out_vids.append(vid)
            assert vid not in firewall, f"LEAK: {vid} in firewall!"
            assert vid not in prior_bvids, f"LEAK: {vid} already in v4.0.0 or Wave-1!"
            assert u not in eval_ups, f"LEAK: up_mid={u} ({vid}) in eval_ups!"
            assert not (set(x["brand_clusters"]) & held_out_brands), f"LEAK: {vid} held-out brand!"
            assert not (up_all_brands[u] & held_out_brands), f"LEAK: up_mid={u} held-out brand in DB!"
            if int(x["sup_tier"]) == 0:
                assert vid not in bsb_blacklist, f"PU LEAK: tier0 {vid} in bsb_blacklist_207k!"
    assert len(all_out_vids) == len(set(all_out_vids)), "DUPLICATE BVid across Wave-2 VPS queues!"

    # 5. Write files readable by meguviz hub & atomically commit READY.flag LAST!
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_dir, 0o755)
    summary = {
        "version": "v4.0.3_wave2_delta",
        "excluded_vps": sorted(EXCLUDED_VPS),
        "anti_leakage_verified": {
            "firewall_overlap": 0,
            "prior_v400_wave1_bvid_overlap": 0,
            "eval_up_overlap": 0,
            "held_out_brand_overlap": 0,
            "tier0_bsb_blacklist_overlap": 0,
            "cross_vps_bvid_overlap": 0,
        },
        "total_queued_videos": len(selected),
        "total_unique_ups": len({int(x["up_mid"]) for x in selected}),
        "tier_dist": dict(Counter(int(x["sup_tier"]) for x in selected)),
        "bucket_dist": dict(Counter(x["v403_priority_bucket"] for x in selected)),
        "label_dist": dict(Counter(x["label"] for x in selected)),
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

    def _write_pub(p: Path, txt: str) -> None:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.chmod(tmp, 0o644)
        tmp.replace(p)

    _write_pub(args.out_dir / "v403_w2_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _write_pub(args.out_dir / "v403_w2_all.json", json.dumps(selected, ensure_ascii=False))
    for v, lst in vps_assign.items():
        _write_pub(args.out_dir / f"v403_w2_manifest_{v}.json", json.dumps(lst, ensure_ascii=False))

    _write_pub(ready_flag, json.dumps({"ready": True, "total_queued_videos": len(selected)}))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
