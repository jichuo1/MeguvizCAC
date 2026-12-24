#!/usr/bin/env python3
"""Build strictly 0/0/0 leak-free MeguvizCAC v4.0.5 Targeted Wave-1 media manifests on sv-cn2.

Run automatically once v4.0.5 Stage-1 metadata crawling drains (`pending == 0, leased == 0`).
Targets `v4.0.4` blind-spot slices (`<=15s` short ads + `multi_seg` + pure `selfpromo` + modern long ads)
and enforces ALL 7/7 zero-leakage & zero-overlap gates:
  1. 0 overlap with `v400_frozen_vid_firewall.json | {"BV1W9k4zgEEw"}`
  2. 0 overlap with `curated_splits_v400.json`
  3. 0 overlap with `curated_splits_v403_full.json` (ALL 20,055 existing videos!)
  4. 0 `up_mid` overlap with `cal_fit | cal_cert | cac_video_bench`
  5. 0 brand overlap with `bench_brands_held_out | cert_brands_held_out` (checked across FULL SQLite `up_all_brands`)
  6. 0 `sup_tier == 0` videos in `bsb_sponsor_blacklist_207k.json`
  7. 0 cross-VPS duplicates & permanent exclusion of `sv-isp3t`!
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

EXTRA_FROZEN = {"BV1W9k4zgEEw"}
EXCLUDED_VPS = {"sv-isp3t"}


def _hkey(seed: int, salt: str, val: Any) -> str:
    return hashlib.md5(f"{seed}:{salt}:{val}".encode("utf-8")).hexdigest()


def _midroll_rank(dur: int) -> int:
    return 0 if 180 <= int(dur) <= 1500 else 1


def _parse_and_sanitize_bsb(bsb_raw: str) -> Dict[str, Any]:
    try:
        segs = json.loads(bsb_raw or "[]")
        if not isinstance(segs, list):
            return {
                "sp_durs": [],
                "max_agree": 0,
                "min_agree": 0,
                "cats": [],
                "has_overlap": False,
                "ag1_overlap_conflict": False,
                "sanitized_json": bsb_raw or "",
                "s_jit_floored": 0,
            }
        sp_segs = [s for s in segs if str(s.get("cat") or "").strip().lower() == "sponsor"]
        sp_segs_sorted = sorted(sp_segs, key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))
        sp_durs = [max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0))) for s in sp_segs_sorted]
        sp_agrees = [int(s.get("n_agree") or 1) for s in sp_segs_sorted]
        max_ag = max(sp_agrees, default=0)
        min_ag = min(sp_agrees, default=0)
        has_overlap = any(
            float(sp_segs_sorted[i + 1].get("start", 0.0)) <= float(sp_segs_sorted[i].get("end", 0.0)) + 2.0
            for i in range(len(sp_segs_sorted) - 1)
        )
        ag1_overlap_conflict = bool(has_overlap and min_ag < 2)
        cats = sorted({str(s.get("cat") or "").strip().lower() for s in segs if s.get("cat")})

        # P0-1 fix: single-annotator (n_agree < 2) segments have raw s_jit=0.0, e_jit=0.0 which downstream
        # clamps to 0.5s and treats as ultra-sharp Hard-Cut Gold (va_hc 1.5x, onset_w 1.25, dt_end_w 1.0).
        # Enforce soft-uncertainty floor s_jit >= 3.0, e_jit >= 1.5 on every n_agree < 2 sponsor segment!
        floored = 0
        modified = False
        for s in segs:
            if str(s.get("cat") or "").strip().lower() == "sponsor" and int(s.get("n_agree") or 1) < 2:
                raw_sj = float(s.get("s_jit") or 0.0)
                raw_ej = float(s.get("e_jit") or 0.0)
                new_sj = max(raw_sj, 3.0)
                new_ej = max(raw_ej, 1.5)
                if new_sj != raw_sj or new_ej != raw_ej:
                    s.setdefault("s_jit_raw", raw_sj)
                    s.setdefault("e_jit_raw", raw_ej)
                    s["s_jit"] = new_sj
                    s["e_jit"] = new_ej
                    floored += 1
                    modified = True

        sanitized_json = json.dumps(segs, ensure_ascii=False) if modified else (bsb_raw or "")
        return {
            "sp_durs": sp_durs,
            "max_agree": max_ag,
            "min_agree": min_ag,
            "cats": cats,
            "has_overlap": has_overlap,
            "ag1_overlap_conflict": ag1_overlap_conflict,
            "sanitized_json": sanitized_json,
            "s_jit_floored": floored,
        }
    except Exception:
        return {
            "sp_durs": [],
            "max_agree": 0,
            "min_agree": 0,
            "cats": [],
            "has_overlap": False,
            "ag1_overlap_conflict": False,
            "sanitized_json": bsb_raw or "",
            "s_jit_floored": 0,
        }


def _round_robin_by_up(items: List[Dict[str, Any]], max_per_up: int) -> List[Dict[str, Any]]:
    by_up: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    up_order: List[int] = []
    for x in items:
        u = int(x["up_mid"])
        if u not in by_up:
            up_order.append(u)
        by_up[u].append(x)
    out: List[Dict[str, Any]] = []
    for k in range(max_per_up):
        for u in up_order:
            if k < len(by_up[u]):
                out.append(by_up[u][k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build strictly 0/0/0 v4.0.5 Wave-1 targeted manifests")
    ap.add_argument("--db", type=Path, default=Path("/srv/meguviz-video-collector/video_collector.sqlite3"))
    ap.add_argument("--firewall", type=Path, default=Path("/srv/meguviz-video-collector/v400_frozen_vid_firewall.json"))
    ap.add_argument("--bsb-blacklist", type=Path, default=Path("/srv/meguviz-video-collector/bsb_sponsor_blacklist_207k.json"))
    ap.add_argument("--v400-splits", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v400/curated_splits_v400.json"))
    ap.add_argument("--v400-summary", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v400/curated_splits_summary.json"))
    ap.add_argument("--v403-full-splits", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v403_full/curated_splits_v403_full.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v405"))
    ap.add_argument("--vps-caps-gb", type=str, default="sv-cn2:22.0,sv:26.0,la:9.0,gc:5.5")
    ap.add_argument("--est-ratio", type=float, default=1.55)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_dir, 0o755)
    ready_flag = args.out_dir / "READY.flag"
    if ready_flag.is_file() and not args.force:
        print(f"[build_v405] READY.flag already present at {ready_flag}; skipping rebuild.", flush=True)
        return

    vps_caps: Dict[str, float] = {}
    for tok in args.vps_caps_gb.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split(":", 1)
        k = k.strip()
        assert k not in EXCLUDED_VPS, f"FORBIDDEN VPS in vps-caps-gb: {k}"
        vps_caps[k] = float(v)
    assert "sv-isp3t" not in vps_caps and vps_caps, "Invalid VPS caps!"

    firewall: Set[str] = bcs._load_bvid_list_strict(args.firewall, "v400_frozen_vid_firewall") | set(EXTRA_FROZEN)
    bsb_blacklist: Set[str] = bcs._load_bvid_list_strict(args.bsb_blacklist, "bsb_sponsor_blacklist_207k")
    v400_splits = json.loads(args.v400_splits.read_text(encoding="utf-8"))
    v400_summary = json.loads(args.v400_summary.read_text(encoding="utf-8"))
    v403_full = json.loads(args.v403_full_splits.read_text(encoding="utf-8"))

    prior_bvids: Set[str] = set()
    eval_ups: Set[int] = set()
    prior_train: List[Dict[str, Any]] = []
    for src in (v400_splits, v403_full):
        for sp in ("train_vid", "cal_fit", "cal_cert", "cac_video_bench"):
            for rec in src.get(sp, []):
                prior_bvids.add(str(rec["video_id"]))
                if sp != "train_vid" and rec.get("up_mid"):
                    eval_ups.add(int(rec["up_mid"]))
    for rec in v403_full.get("train_vid", []):
        prior_train.append(rec)

    prior_up_tot = Counter(int(x["up_mid"]) for x in prior_train if x.get("up_mid"))
    prior_up_pos = Counter(int(x["up_mid"]) for x in prior_train if int(x.get("sup_tier", 0)) != 0 and x.get("up_mid"))
    prior_up_neg = Counter(int(x["up_mid"]) for x in prior_train if int(x.get("sup_tier", 0)) == 0 and x.get("up_mid"))
    pos_only_ups: Set[int] = set(prior_up_pos.keys()) - set(prior_up_neg.keys())
    held_out_brands: Set[str] = set(v400_summary["bench_brands_held_out"]) | set(v400_summary["cert_brands_held_out"])

    # 1. Read ALL done rows from SQLite & build FULL-DB up_all_brands firewall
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

    # 2. Strict 0/0/0 leak-free pool construction
    pool: List[Dict[str, Any]] = []
    drop_stats = Counter()
    for r in rows:
        vid = str(r["video_id"])
        if vid in firewall:
            drop_stats["firewall"] += 1
            continue
        if vid in prior_bvids:
            drop_stats["already_in_v403_full"] += 1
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

        bm = _parse_and_sanitize_bsb(str(r.get("bsb_segments_json") or ""))
        if sup_tier == 1 and bm["ag1_overlap_conflict"]:
            drop_stats["ag1_overlap_conflict"] += 1
            continue
        sp_durs = bm["sp_durs"]
        max_ag = int(bm["max_agree"])
        min_ag = int(bm["min_agree"])
        has_short_8_15 = any(8.0 <= d <= 15.0 for d in sp_durs)
        has_short_5_8 = any(5.0 <= d < 8.0 for d in sp_durs)
        has_short = has_short_8_15 or has_short_5_8
        is_multi = (len(sp_durs) >= 2) and (not bm["has_overlap"])
        has_mid_15_60 = any(15.0 < d < 60.0 for d in sp_durs)
        has_long = any(d >= 60.0 for d in sp_durs)
        # P0-3 fix: require real danmaku/pinned corroboration (NOT bare DESC_PROMO_PAT words)
        # and ALWAYS label single-annotator (min_agree < 2) Tier-1 rows distinctly!
        cross_ver = (label == "BSB_GOLD_CROSS_VERIFIED")
        views = int(r.get("view_cnt") or 0)
        if sup_tier == 1 and min_ag < 2:
            if cross_ver:
                label = "BSB_SINGLE_CROSSVER"
            else:
                if views < 20000:
                    drop_stats["single_annotator_unverified_low_view"] += 1
                    continue
                label = "BSB_SINGLE_HIGHVIEW"

        dur = int(r.get("duration") or 0)
        vshot_cnt = int(r.get("vshot_img_cnt") or 0)
        pub = int(r.get("pubdate") or 0)
        pool.append({
            "video_id": vid,
            "cid": int(r.get("cid") or 0),
            "up_mid": u,
            "duration": dur,
            "vshot_img_cnt": vshot_cnt,
            "pubdate": pub,
            "is_modern_2025_2026": 1 if pub >= 1735689600 else 0,
            "tname": str(r.get("tname") or ""),
            "label": label,
            "sup_tier": sup_tier,
            "brand_cluster": brands[0] if brands else "brand:__unknown__",
            "brand_clusters": brands,
            "bsb_segments_json": bm["sanitized_json"],
            "dm_est_start_s": r.get("dm_est_start_s"),
            "dm_est_end_s": r.get("dm_est_end_s"),
            "dm_confidence": r.get("dm_confidence"),
            "max_agree": max_ag,
            "min_agree": min_ag,
            "view_cnt": views,
            "dm_signal_grade": str(r.get("dm_signal_grade") or "NONE"),
            "desc_has_promo_cue": int(r.get("desc_has_promo_cue") or 0),
            "seed_track": str(r.get("seed_track") or ""),
            "_est_mb": bcs._estimate_video_mb(dur, vshot_cnt),
            "_max_agree": max_ag,
            "_min_agree": min_ag,
            "_has_short": has_short,
            "_has_short_8_15": has_short_8_15,
            "_has_short_5_8": has_short_5_8,
            "_is_multi": is_multi,
            "_has_mid_15_60": has_mid_15_60,
            "_has_long": has_long,
            "_cross_ver": cross_ver,
            "_cats": bm["cats"],
            "_views": views,
            "_s_jit_floored": int(bm["s_jit_floored"]),
        })

    total_est_target_mb = sum(vps_caps.values()) * float(args.est_ratio) * 1024.0
    selected: List[Dict[str, Any]] = []
    seen_vids: Set[str] = set()
    added_per_up: Counter = Counter()
    cur_est_mb = 0.0

    def _try_add(
        rec: Dict[str, Any],
        bucket: str,
        up_cap: int = 4,
        ignore_prior_up: bool = False,
        max_added_per_up: int | None = None,
    ) -> bool:
        nonlocal cur_est_mb
        vid = rec["video_id"]
        u = int(rec["up_mid"])
        if vid in seen_vids:
            return False
        if ignore_prior_up:
            lim = max_added_per_up if max_added_per_up is not None else up_cap
            if added_per_up[u] >= lim:
                return False
        else:
            if prior_up_tot.get(u, 0) + added_per_up[u] >= up_cap:
                return False
        if cur_est_mb + float(rec["_est_mb"]) > total_est_target_mb:
            return False
        seen_vids.add(vid)
        added_per_up[u] += 1
        cur_est_mb += float(rec["_est_mb"])
        item = {k: v for k, v in rec.items() if not k.startswith("_")}
        item["_est_mb"] = float(rec["_est_mb"])
        item["v405_bucket"] = bucket
        selected.append(item)
        return True

    # P1: Consensus (min_agree>=2) <=15s short sponsors (8-15s strictly ahead of 5-8s!)
    p1 = [x for x in pool if x["sup_tier"] == 1 and x["_has_short"] and x["_min_agree"] >= 2 and x["duration"] <= 1800]
    p1.sort(key=lambda x: (0 if x["_has_short_8_15"] else 1, -x["is_modern_2025_2026"], _midroll_rank(x["duration"]), _hkey(args.seed, "p1", x["video_id"])))
    for x in _round_robin_by_up(p1, 4):
        _try_add(x, "V405_P1_SHORT_GOLD", up_cap=6)

    # P2: Strictly cross-verified (danmaku/pinned) <=15s short sponsors (8-15s ahead of 5-8s)
    p2 = [x for x in pool if x["sup_tier"] == 1 and x["_has_short"] and x["_min_agree"] < 2 and x["_cross_ver"] and x["duration"] <= 1800]
    p2.sort(key=lambda x: (0 if x["_has_short_8_15"] else 1, -x["is_modern_2025_2026"], -x["_views"], _midroll_rank(x["duration"]), _hkey(args.seed, "p2", x["video_id"])))
    for x in _round_robin_by_up(p2, 3):
        _try_add(x, "V405_P2_SHORT_CROSSVER", up_cap=4)

    # P3: Disjoint multi_seg sponsors (consensus >=2 first, then strictly cross-verified)
    p3 = [x for x in pool if x["sup_tier"] == 1 and x["_is_multi"] and (x["_min_agree"] >= 2 or x["_cross_ver"]) and x["duration"] <= 2400]
    p3.sort(key=lambda x: (0 if x["_min_agree"] >= 2 else 1, -x["is_modern_2025_2026"], -x["_views"], _midroll_rank(x["duration"]), _hkey(args.seed, "p3", x["video_id"])))
    for x in _round_robin_by_up(p3, 3):
        _try_add(x, "V405_P3_MULTI_SEG", up_cap=5)

    # P4: QUAD-LOCKED pure selfpromo HN4 hard negatives (P1-2 fix: ignore_prior_up for pos_only_ups pairing + mid-roll rank!)
    p4 = [x for x in pool if x["label"] == "HN4_BSB_INTERACTION" and "selfpromo" in x["_cats"] and x["duration"] <= 1800]
    p4.sort(key=lambda x: (0 if x["up_mid"] in pos_only_ups else 1, _midroll_rank(x["duration"]), -x["is_modern_2025_2026"], _hkey(args.seed, "p4", x["video_id"])))
    for x in _round_robin_by_up(p4, 2):
        _try_add(x, "V405_P4_HN4_SELFPROMO", up_cap=4, ignore_prior_up=True, max_added_per_up=2)

    # P5: High-view (>=20k) single-annotator short & disjoint multi_seg sponsors
    # (P0-3/P0-4 caps: short <= 1000 with 5-8s <= 200; multi <= 500; s_jit >= 3.0 already floored!)
    p5_s = [x for x in pool if x["sup_tier"] == 1 and x["_has_short"] and x["video_id"] not in seen_vids and x["duration"] <= 1500]
    p5_s.sort(key=lambda x: (0 if x["_has_short_8_15"] else 1, -x["is_modern_2025_2026"], -x["_views"], _midroll_rank(x["duration"]), _hkey(args.seed, "p5s", x["video_id"])))
    n_p5s = 0
    n_p5s_5_8 = 0
    for x in _round_robin_by_up(p5_s, 2):
        if n_p5s >= 1000:
            break
        is_5_8_only = (not x["_has_short_8_15"]) and x["_has_short_5_8"]
        if is_5_8_only and n_p5s_5_8 >= 200:
            continue
        if _try_add(x, "V405_P5_SHORT_HIGHVIEW", up_cap=3):
            n_p5s += 1
            if is_5_8_only:
                n_p5s_5_8 += 1

    p5_m = [x for x in pool if x["sup_tier"] == 1 and x["_is_multi"] and x["video_id"] not in seen_vids and x["duration"] <= 1800]
    p5_m.sort(key=lambda x: (-x["is_modern_2025_2026"], -x["_views"], _midroll_rank(x["duration"]), _hkey(args.seed, "p5m", x["video_id"])))
    n_p5m = 0
    for x in _round_robin_by_up(p5_m, 2):
        if n_p5m >= 500:
            break
        if _try_add(x, "V405_P5_MULTI_HIGHVIEW", up_cap=3):
            n_p5m += 1

    # P6: Balanced fill with consensus >=60s / 15-60s / Tier-2 DM positives & Pangram-style Reserve-Pool Hard Negatives!
    def _p6_pos_pri(x: Dict[str, Any]) -> int:
        if x["sup_tier"] == 1 and x["_min_agree"] >= 2 and x["_has_long"]:
            return 0
        if x["sup_tier"] == 1 and x["_min_agree"] >= 2 and x["label"] == "BSB_GOLD_CROSS_VERIFIED":
            return 1
        if x["sup_tier"] == 1 and x["_min_agree"] >= 2:
            return 2
        return 3  # sup_tier == 2 (TIER2_DM_DOUBLE)

    p6_pos = [
        x for x in pool
        if (
            (x["sup_tier"] == 1 and x["_min_agree"] >= 2 and (x["_has_long"] or x["_has_mid_15_60"]))
            or x["sup_tier"] == 2
        )
        and x["video_id"] not in seen_vids
        and x["duration"] <= 1800
    ]
    p6_pos.sort(key=lambda x: (_p6_pos_pri(x), _midroll_rank(x["duration"]), -x["is_modern_2025_2026"], _hkey(args.seed, "p6p", x["video_id"])))

    def _p6_neg_pri(x: Dict[str, Any]) -> int:
        lbl = x["label"]
        if lbl == "HN4_BSB_INTERACTION" and "selfpromo" in x["_cats"]:
            return 0
        if lbl == "HN4_BSB_INTERACTION":
            return 1
        if lbl in ("HN_CANDIDATE_HN1_REVIEW", "HN_CANDIDATE_HN2_DEBUNK", "HN_CANDIDATE_HN3_EXPLAINER"):
            return 2
        if x["up_mid"] in pos_only_ups:
            return 3
        return 4

    p6_neg = [x for x in pool if x["sup_tier"] == 0 and x["video_id"] not in seen_vids and x["duration"] <= 1500]
    p6_neg.sort(key=lambda x: (_p6_neg_pri(x), 0 if x["up_mid"] in pos_only_ups else 1, _midroll_rank(x["duration"]), -x["is_modern_2025_2026"], _hkey(args.seed, "p6n", x["video_id"])))

    rr_p = _round_robin_by_up(p6_pos, 3)
    rr_n = _round_robin_by_up(p6_neg, 2)
    ip = in_ = 0
    while ip < len(rr_p) or in_ < len(rr_n):
        progressed = False
        if ip < len(rr_p):
            cand_p = rr_p[ip]
            bkt_p = "V405_P6_LONG_GOLD" if cand_p["_has_long"] else ("V405_P6_MID_GOLD" if cand_p["sup_tier"] == 1 else "V405_P6_TIER2_DM")
            if _try_add(cand_p, bkt_p, up_cap=4):
                progressed = True
            ip += 1
        if in_ < len(rr_n):
            cand_n = rr_n[in_]
            is_paired = cand_n["up_mid"] in pos_only_ups
            if _try_add(cand_n, "V405_P6_NEG_RESERVE", up_cap=4, ignore_prior_up=is_paired, max_added_per_up=2):
                progressed = True
            in_ += 1
        if not progressed and cur_est_mb >= total_est_target_mb * 0.99:
            break

    # 3. Assign across 4 non-sv-isp3t VPSes proportionally to disk caps
    vps_names = list(vps_caps.keys())
    vps_target_mb = {v: vps_caps[v] * float(args.est_ratio) * 1024.0 for v in vps_names}
    vps_load_mb = {v: 0.0 for v in vps_names}
    vps_assign: Dict[str, List[Dict[str, Any]]] = {v: [] for v in vps_names}
    for rec in selected:
        est = float(rec.pop("_est_mb"))
        best_v = min(vps_names, key=lambda v: vps_load_mb[v] / max(1e-6, vps_target_mb[v]))
        vps_assign[best_v].append(rec)
        vps_load_mb[best_v] += est

    # 4. HARD 7/7 ANTI-LEAKAGE & ZERO-OVERLAP VERIFICATION!
    all_vids = [r["video_id"] for lst in vps_assign.values() for r in lst]
    assert len(all_vids) == len(set(all_vids)), "Cross-VPS duplicate BVids!"
    assert not (set(all_vids) & firewall), "Firewall leak!"
    assert not (set(all_vids) & prior_bvids), "Overlap with v400/v403_full!"
    assert not ({int(r["up_mid"]) for r in selected} & eval_ups), "Eval UP leak!"
    for r in selected:
        u = int(r["up_mid"])
        assert not (up_all_brands[u] & held_out_brands), f"Held-out brand leak on UP {u}!"
        if int(r["sup_tier"]) == 0:
            assert r["video_id"] not in bsb_blacklist, f"PU contamination on {r['video_id']}!"
    assert "sv-isp3t" not in vps_assign

    summary = {
        "total_queued_videos": len(selected),
        "est_mb_total": round(cur_est_mb, 1),
        "est_actual_gb_total": round(cur_est_mb / (1024.0 * float(args.est_ratio)), 2),
        "by_bucket": dict(Counter(r["v405_bucket"] for r in selected)),
        "by_sup_tier": dict(Counter(str(r["sup_tier"]) for r in selected)),
        "by_label": dict(Counter(r["label"] for r in selected)),
        "drop_stats": dict(drop_stats),
        "vps_plan": {
            v: {
                "cap_gb": vps_caps[v],
                "queued_videos": len(vps_assign[v]),
                "est_actual_gb": round(vps_load_mb[v] / (1024.0 * float(args.est_ratio)), 2),
            }
            for v in vps_names
        },
        "gates_7_of_7": "PASS",
    }

    def _write_pub(p: Path, txt: str) -> None:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.chmod(tmp, 0o644)
        tmp.replace(p)

    _write_pub(args.out_dir / "v405_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _write_pub(args.out_dir / "v405_all.json", json.dumps(selected, ensure_ascii=False))
    for v, lst in vps_assign.items():
        _write_pub(args.out_dir / f"v405_manifest_{v}.json", json.dumps(lst, ensure_ascii=False))
    os.chmod(args.out_dir, 0o755)
    _write_pub(ready_flag, json.dumps({"ready": True, "total_queued_videos": len(selected)}))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
