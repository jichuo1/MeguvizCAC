#!/usr/bin/env python3
"""Enqueue surgical v4.0.3 Wave-2 BSB seeds into sv-cn2 Video Collector Hub.

Selects strictly NEW (not yet in SQLite, not in frozen firewall) consensus-washed BSB seeds from
`public-skip-segments-2026-12-12.zip`:
  - ALL remaining multi-annotator consensus `S0_BSB_GOLD` sponsors (priority 2)
  - Targeted `selfpromo` & `interaction+selfpromo` pure non-sponsor HN4 (priority 5)
  - Targeted `interaction` pure non-sponsor HN4 (priority 6)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_and_bsb as sb

EXTRA_FROZEN = {"BV1W9k4zgEEw"}


def _hkey(seed: int, salt: str, val: str) -> str:
    return hashlib.md5(f"{seed}:{salt}:{val}".encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Enqueue v4.0.3 Wave-2 BSB seeds into hub")
    ap.add_argument("--bsb-zip", type=Path, default=Path("/srv/meguviz-video-collector/imports/public-skip-segments-2026-12-12.zip"))
    ap.add_argument("--db", type=Path, default=Path("/srv/meguviz-video-collector/video_collector.sqlite3"))
    ap.add_argument("--firewall", type=Path, default=Path("/srv/meguviz-video-collector/v400_frozen_vid_firewall.json"))
    ap.add_argument("--hub-url", default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", type=Path, default=Path("/srv/meguviz-video-collector/hub.token"))
    ap.add_argument("--max-selfpromo", type=int, default=2650, help="Cap for selfpromo / interaction+selfpromo HN4 seeds")
    ap.add_argument("--max-interaction", type=int, default=2200, help="Cap for pure interaction HN4 seeds")
    ap.add_argument("--max-sponsor", type=int, default=2000, help="Cap for new consensus S0_BSB_GOLD seeds (0 = all)")
    ap.add_argument("--seed", type=int, default=4032)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fw = set(json.loads(args.firewall.read_text(encoding="utf-8"))) | EXTRA_FROZEN
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    in_db = {r[0] for r in con.execute("SELECT video_id FROM videos").fetchall()}
    con.close()

    items, _all_sp, wash_stats = sb.wash_bsb_snapshot(
        args.bsb_zip,
        firewall=fw,
        max_gold_sponsor=0,
        max_hn4=0,
        seed=args.seed,
    )

    new_sponsor: List[Dict[str, Any]] = []
    new_both: List[Dict[str, Any]] = []
    new_selfpromo: List[Dict[str, Any]] = []
    new_interaction: List[Dict[str, Any]] = []

    for it in items:
        vid = str(it["video_id"])
        if vid in fw or vid in in_db:
            continue
        if it["seed_tier"] == "S0_BSB_GOLD":
            it = dict(it)
            it["priority"] = 2
            it["seed_source"] = "v403_w2_bsb_gold"
            new_sponsor.append(it)
        elif it["seed_tier"] == "H4_BSB_INTERACTION":
            segs = json.loads(it.get("bsb_segments_json") or "[]")
            cats = {str(s.get("cat") or "").lower() for s in segs}
            it = dict(it)
            it["seed_source"] = "v403_w2_bsb_hn4"
            if "selfpromo" in cats and "interaction" in cats:
                it["priority"] = 4
                new_both.append(it)
            elif "selfpromo" in cats:
                it["priority"] = 5
                new_selfpromo.append(it)
            elif "interaction" in cats:
                it["priority"] = 6
                new_interaction.append(it)

    new_sponsor.sort(key=lambda x: _hkey(args.seed, "sp", x["video_id"]))
    new_both.sort(key=lambda x: _hkey(args.seed, "both", x["video_id"]))
    new_selfpromo.sort(key=lambda x: _hkey(args.seed, "self", x["video_id"]))
    new_interaction.sort(key=lambda x: _hkey(args.seed, "inter", x["video_id"]))

    sel_sp = new_sponsor[: args.max_sponsor] if args.max_sponsor > 0 else new_sponsor
    sel_self = (new_both + new_selfpromo)[: args.max_selfpromo]
    sel_inter = new_interaction[: args.max_interaction]

    to_push = sel_sp + sel_self + sel_inter
    # Hard deduplication & firewall assertion
    vids = [x["video_id"] for x in to_push]
    assert len(vids) == len(set(vids)), "Duplicate video_id in Wave-2 seed batch!"
    assert not (set(vids) & fw), "Firewall leak in Wave-2 seed batch!"
    assert not (set(vids) & in_db), "Already-in-DB video in Wave-2 seed batch!"

    plan_summary = {
        "wash_stats": wash_stats,
        "selected_total": len(to_push),
        "selected_sponsor_gold": len(sel_sp),
        "selected_hn4_selfpromo_or_both": len(sel_self),
        "selected_hn4_interaction": len(sel_inter),
        "by_tier": dict(Counter(x["seed_tier"] for x in to_push)),
        "by_priority": dict(Counter(x["priority"] for x in to_push)),
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan_summary}, indent=2, ensure_ascii=False))
        return

    token = args.token_file.read_text(encoding="utf-8").strip()
    push_res = sb.push_to_hub(args.hub_url, token, to_push, chunk_size=500)
    print(json.dumps({"push_result": push_res, **plan_summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
