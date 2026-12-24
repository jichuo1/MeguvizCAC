#!/usr/bin/env python3
"""Enqueue surgical v4.0.5 targeted BSB-207k seeds into sv-cn2 Video Collector Hub.

Targets the 3 highest-leverage v4.0.4 blind spots from `public-skip-segments-2026-12-12.zip`,
strictly excluding all existing SQLite rows, `curated_splits_v403_full.json`, and frozen firewalls:
  1. ALL untouched `5-15s` consensus (`n_agree >= 2`) short sponsors (priority 1)
  2. Deterministic-sampled `5-15s` single-annotator (`n_agree == 1`) short sponsors (priority 2;
     cross-verified in Stage-1 via real danmaku/pinned/desc cues before media pull!)
  3. Deterministic-sampled `multi_seg` (2-3 disjoint sponsor segments) videos (priority 3)
  4. ALL untouched pure `selfpromo` non-sponsor hard negatives (priority 4; 0 sponsor rows in 207k BSB!)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_and_bsb as sb

EXTRA_FROZEN = {"BV1W9k4zgEEw"}


def _hkey(seed: int, salt: str, val: str) -> str:
    return hashlib.md5(f"{seed}:{salt}:{val}".encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Enqueue v4.0.5 targeted BSB-207k seeds into sv-cn2 hub")
    ap.add_argument("--bsb-zip", type=Path, default=Path("/srv/meguviz-video-collector/imports/public-skip-segments-2026-12-12.zip"))
    ap.add_argument("--db", type=Path, default=Path("/srv/meguviz-video-collector/video_collector.sqlite3"))
    ap.add_argument("--firewall", type=Path, default=Path("/srv/meguviz-video-collector/v400_frozen_vid_firewall.json"))
    ap.add_argument("--v403-splits", type=Path, default=Path("/srv/meguviz-video-collector/curated_splits_v403_full/curated_splits_v403_full.json"))
    ap.add_argument("--hub-url", type=str, default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", type=Path, default=Path("/srv/meguviz-video-collector/hub.token"))
    ap.add_argument("--max-short-1a", type=int, default=3200)
    ap.add_argument("--max-multi-1a", type=int, default=1800)
    ap.add_argument("--max-selfpromo", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fw: Set[str] = set(EXTRA_FROZEN)
    if args.firewall.is_file():
        fw |= set(json.loads(args.firewall.read_text(encoding="utf-8")))
    if args.v403_splits.is_file():
        cur = json.loads(args.v403_splits.read_text(encoding="utf-8"))
        for sp in ("train_vid", "cal_fit", "cal_cert", "cac_video_bench"):
            for rec in cur.get(sp, []):
                fw.add(str(rec["video_id"]))

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    existing: Set[str] = {str(r[0]) for r in con.execute("SELECT video_id FROM videos").fetchall()}
    con.close()
    blocked = fw | existing

    sp_by_vc: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    self_by_vc: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    all_sp_vids: Set[str] = set()
    full_sp_vids: Set[str] = set()
    vid_cids: Dict[str, Set[str]] = defaultdict(set)

    with zipfile.ZipFile(args.bsb_zip, "r") as zf:
        cname = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(cname) as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for r in rdr:
                vid = str(r.get("videoID") or "").strip()
                if not vid.startswith("BV"):
                    continue
                cat = str(r.get("category") or "").strip().lower()
                act = str(r.get("actionType") or "skip").strip().lower()
                cid = str(r.get("cid") or "").strip()
                if cid and cid != "0":
                    vid_cids[vid].add(cid)
                try:
                    st = float(r.get("startTime") or 0.0)
                    ed = float(r.get("endTime") or 0.0)
                except Exception:
                    continue
                dur = ed - st
                if cat == "sponsor":
                    all_sp_vids.add(vid)
                    if act == "full" or (st == 0.0 and ed == 0.0):
                        full_sp_vids.add(vid)
                        continue
                    if 5.0 <= dur <= 210.0 and st >= 5.0:
                        sp_by_vc[(vid, cid)].append((st, ed))
                elif cat == "selfpromo":
                    if 5.0 <= dur <= 90.0:
                        self_by_vc[(vid, cid)].append((st, ed))

    short_gold: List[Dict[str, Any]] = []
    short_1a: List[Dict[str, Any]] = []
    multi_1a: List[Dict[str, Any]] = []
    seen_sp: Set[str] = set()

    for (vid, cid), ivs in sp_by_vc.items():
        if vid in blocked or vid in full_sp_vids or vid in seen_sp or len(vid_cids.get(vid, ())) > 1:
            continue
        cl = sb._cluster_intervals(ivs, iou_thr=0.75, max_start_jitter=6.0, max_end_jitter=4.0)
        if not cl or len(cl) > 3:
            continue
        ag2 = [c for c in cl if c["n_agree"] >= 2]
        segs_all = [
            {
                "start": c["start"], "end": c["end"], "cat": "sponsor", "action": "skip",
                "n_agree": c["n_agree"], "s_jit": c["start_jitter"], "e_jit": c["end_jitter"], "cid": cid,
            }
            for c in (ag2 if ag2 else cl)
        ]
        durs = [float(s["end"]) - float(s["start"]) for s in segs_all]
        has_short_8_15 = any(8.0 <= d <= 15.0 for d in durs)
        has_short_5_15 = any(5.0 <= d <= 15.0 for d in durs)
        is_multi = len(segs_all) >= 2 and all(d >= 5.0 for d in durs)

        if ag2 and has_short_5_15:
            seen_sp.add(vid)
            short_gold.append({
                "video_id": vid, "seed_tier": "S0_BSB_GOLD", "priority": 1,
                "seed_source": f"v405_short_gold:{args.bsb_zip.name}",
                "seed_track": "v405_short_gold", "seed_hn_hint": "",
                "bsb_segments_json": json.dumps(segs_all, ensure_ascii=False),
            })
        elif (not ag2) and has_short_5_15:
            seen_sp.add(vid)
            short_1a.append({
                "video_id": vid, "seed_tier": "S0_BSB_GOLD", "priority": 2,
                "seed_source": f"v405_short_1a:{args.bsb_zip.name}",
                "seed_track": "v405_short_8_15" if has_short_8_15 else "v405_short_5_8",
                "seed_hn_hint": "",
                "bsb_segments_json": json.dumps(segs_all, ensure_ascii=False),
                "_prefer_8_15": 0 if has_short_8_15 else 1,
            })
        elif (not ag2) and is_multi:
            seen_sp.add(vid)
            multi_1a.append({
                "video_id": vid, "seed_tier": "S0_BSB_GOLD", "priority": 3,
                "seed_source": f"v405_multi_1a:{args.bsb_zip.name}",
                "seed_track": "v405_multi_seg", "seed_hn_hint": "",
                "bsb_segments_json": json.dumps(segs_all, ensure_ascii=False),
            })

    # Pure selfpromo non-sponsor HN4 (STRICTLY 0 sponsor rows in full 207k BSB!)
    self_items: List[Dict[str, Any]] = []
    seen_sf: Set[str] = set()
    for (vid, cid), ivs in self_by_vc.items():
        if vid in blocked or vid in all_sp_vids or vid in seen_sf or len(vid_cids.get(vid, ())) > 1:
            continue
        cl = sb._cluster_intervals(ivs, iou_thr=0.70, max_start_jitter=8.0, max_end_jitter=6.0)
        if not cl or len(cl) > 3:
            continue
        seen_sf.add(vid)
        max_ag = max(c["n_agree"] for c in cl)
        segs_sf = [
            {
                "start": c["start"], "end": c["end"], "cat": "selfpromo", "action": "skip",
                "n_agree": c["n_agree"], "s_jit": c["start_jitter"], "e_jit": c["end_jitter"], "cid": cid,
            }
            for c in cl
        ]
        self_items.append({
            "video_id": vid, "seed_tier": "H4_BSB_INTERACTION", "priority": 4,
            "seed_source": f"v405_selfpromo:{args.bsb_zip.name}",
            "seed_track": "v405_pure_selfpromo", "seed_hn_hint": "HN4_SELFPROMO",
            "bsb_segments_json": json.dumps(segs_sf, ensure_ascii=False),
            "_max_ag": max_ag,
        })

    # Deterministic, reproducible selection
    short_1a.sort(key=lambda x: (x["_prefer_8_15"], _hkey(args.seed, "s1a", x["video_id"])))
    multi_1a.sort(key=lambda x: _hkey(args.seed, "m1a", x["video_id"]))
    self_items.sort(key=lambda x: (-x["_max_ag"], _hkey(args.seed, "sf", x["video_id"])))

    sel_short_1a = short_1a[: args.max_short_1a]
    sel_multi_1a = multi_1a[: args.max_multi_1a]
    sel_self = self_items[: args.max_selfpromo]
    for lst in (sel_short_1a, sel_self):
        for x in lst:
            x.pop("_prefer_8_15", None)
            x.pop("_max_ag", None)

    to_push = short_gold + sel_short_1a + sel_multi_1a + sel_self
    # Hard anti-overlap assertions
    vids = [x["video_id"] for x in to_push]
    assert len(vids) == len(set(vids)), "Duplicate BVids in v4.0.5 seed batch!"
    assert not (set(vids) & blocked), "Leak/overlap with firewall or SQLite!"
    assert not (set(x["video_id"] for x in sel_self) & all_sp_vids), "PU contamination in selfpromo!"

    summary = {
        "selected_total": len(to_push),
        "short_gold_agree_ge2": len(short_gold),
        "short_1a_selected": len(sel_short_1a),
        "short_1a_pool": len(short_1a),
        "multi_1a_selected": len(sel_multi_1a),
        "multi_1a_pool": len(multi_1a),
        "pure_selfpromo_selected": len(sel_self),
        "pure_selfpromo_pool": len(self_items),
        "by_track": dict(Counter(x["seed_track"] for x in to_push)),
        "by_priority": dict(Counter(x["priority"] for x in to_push)),
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **summary}, indent=2, ensure_ascii=False))
        return

    token = args.token_file.read_text(encoding="utf-8").strip()
    push_res = sb.push_to_hub(args.hub_url, token, to_push, chunk_size=500)
    print(json.dumps({"push_result": push_res, **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
