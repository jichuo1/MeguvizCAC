#!/usr/bin/env python3
"""Seed video_collector from existing Meguviz pure-text DBs + BSB Legacy Importer + Fresh 2026 Discovery."""
from __future__ import annotations

import argparse
import csv
import gzip
import http.cookiejar
import io
import json
import random
import re
import sqlite3
import statistics
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

PIN_STRONG_PAT = re.compile(
    r"(?:领券|优惠券|下单|同款|到手|满减|旗舰店|百亿补贴|直降|立减|蓝链|tb\.cn|jd\.com|b23\.tv|活动价|报暗号|🛒|天猫|京东|淘宝|拼多多|券后|专属价|购买链接|好物|自营)",
    re.I,
)
HN1_PAT = re.compile(r"(?:自费|无广|无恰|实测|横评|测评|开箱|评测|对比)")
HN2_PAT = re.compile(r"(?:避雷|拔草|打假|智商税|踩坑|吐槽|劝退|翻车|骗局|真相)")
HN3_PAT = re.compile(r"(?:科普|原理|拆解|财报|发布会|历史|商业|营销|为什么|解析|深度)")
PII_PATTERNS = (
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[邮箱]"),
    (re.compile(r"(?<!\d)(?:\+?86[ -]?)?1[3-9]\d(?:[ -]?\d{4}){2}(?!\d)"), "[手机号]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[证件号]"),
    (re.compile(r"\bUID\s*[:：]?\s*\d+", re.I), "[账号标识]"),
)


def redact_pii(text: str) -> str:
    for pat, repl in PII_PATTERNS:
        text = pat.sub(repl, text)
    return text


def detect_hn_hint(title: str, track: str = "") -> str:
    if HN2_PAT.search(title):
        return "HN2_DEBUNK"
    if HN1_PAT.search(title):
        return "HN1_REVIEW"
    if track == "modern_q4_brand_tech_hn" or HN3_PAT.search(title):
        return "HN3_EXPLAINER"
    return ""


def push_to_hub(hub_url: str, token: str, items: List[Dict[str, Any]], chunk_size: int = 1000) -> Dict[str, int]:
    totals = {"inserted": 0, "updated_bsb": 0, "blocked_firewall": 0, "skipped_dup": 0}
    for i in range(0, len(items), chunk_size):
        chunk = items[i : i + chunk_size]
        blob = json.dumps({"items": chunk}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{hub_url.rstrip('/')}/enqueue",
            data=blob,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode("utf-8"))
        for k in totals:
            totals[k] += int(res.get(k, 0))
    return totals


def mine_central_corpus(duckdb_path: Path, hub_state_path: Path) -> List[Dict[str, Any]]:
    import duckdb

    con = duckdb.connect(str(duckdb_path), read_only=True)
    # Aggregate pinned comments per video
    pin_rows = con.execute(
        """
        SELECT cm.video_id, STRING_AGG(SUBSTR(c.text, 1, 220), ' || ') AS pin_txt
        FROM comment_meta_v320 cm
        JOIN comments c ON cm.comment_id = c.comment_id
        WHERE cm.is_pinned = 1
        GROUP BY cm.video_id
        """
    ).fetchall()
    pin_map = {r[0]: redact_pii(r[1] or "") for r in pin_rows}

    vrows = con.execute(
        """
        SELECT video_id, COALESCE(video_title,''), COALESCE(pubdate,0), COALESCE(track,''), COALESCE(matched_tags,'')
        FROM videos_meta
        WHERE video_id LIKE 'BV%'
        """
    ).fetchall()
    con.close()

    items: Dict[str, Dict[str, Any]] = {}
    for vid, title, pubdate, track, tags in vrows:
        pin_txt = pin_map.get(vid, "")
        has_pin = 1 if vid in pin_map else 0
        pin_promo = 1 if (pin_txt and PIN_STRONG_PAT.search(pin_txt)) else 0
        hn_hint = detect_hn_hint(title, track)
        is_modern = int(pubdate or 0) >= 1704067200  # >= 2024-01-01

        if pin_promo and is_modern:
            tier, prio = "S1_PINNED_SPONSOR_MODERN", 10
        elif pin_promo:
            tier, prio = "S1B_PINNED_SPONSOR_LEGACY", 15
        elif track in ("modern_q3_merchant_funnel", "modern_q3_ai_course_promo", "modern_promo_brand_q134"):
            tier, prio = "S2_PROMO_TRACK", 20
        elif hn_hint == "HN1_REVIEW" and is_modern:
            tier, prio = "H1_REVIEW_HN", 30
        elif hn_hint == "HN2_DEBUNK" and is_modern:
            tier, prio = "H2_DEBUNK_HN", 32
        elif track == "modern_q4_brand_tech_hn" or (hn_hint == "HN3_EXPLAINER" and is_modern):
            tier, prio = "H3_EXPLAINER_HN", 35
        elif is_modern:
            tier, prio = "S3_MODERN_GENERAL", 40
        elif hn_hint:
            tier, prio = f"H_LEGACY_{hn_hint}", 65
        else:
            tier, prio = "P_PRE2022_CONTROL", 80

        items[vid] = {
            "video_id": vid,
            "seed_tier": tier,
            "priority": prio,
            "seed_source": "central_corpus_duckdb",
            "seed_track": track,
            "seed_partition": tags[:60],
            "seed_title": title[:240],
            "seed_pubdate": int(pubdate or 0),
            "seed_has_pinned": has_pin,
            "seed_pinned_promo": pin_promo,
            "seed_pinned_snippet": pin_txt[:220],
            "seed_hn_hint": hn_hint,
        }

    # Also mine extra discovered BVids in hub_state.sqlite3:video_registry
    if hub_state_path.is_file():
        scon = sqlite3.connect(f"file:{hub_state_path}?mode=ro", uri=True)
        for vid, dom, trk, title, pubdate in scon.execute(
            "SELECT video_id, COALESCE(domain,''), COALESCE(track,''), COALESCE(video_title,''), COALESCE(pubdate,0) FROM video_registry WHERE video_id LIKE 'BV%'"
        ):
            if vid in items:
                continue
            hn_hint = detect_hn_hint(title, trk)
            is_modern = int(pubdate or 0) >= 1704067200
            if trk in ("modern_q3_merchant_funnel", "modern_q3_ai_course_promo", "modern_promo_brand_q134"):
                tier, prio = "S2_PROMO_TRACK", 22
            elif is_modern:
                tier, prio = "S3_MODERN_GENERAL", 45
            else:
                tier, prio = "P_PRE2022_REGISTRY", 85
            items[vid] = {
                "video_id": vid,
                "seed_tier": tier,
                "priority": prio,
                "seed_source": "hub_video_registry",
                "seed_track": trk,
                "seed_partition": dom[:60],
                "seed_title": (title or "")[:240],
                "seed_pubdate": int(pubdate or 0),
                "seed_has_pinned": 0,
                "seed_pinned_promo": 0,
                "seed_pinned_snippet": "",
                "seed_hn_hint": hn_hint,
            }
        scon.close()

    return list(items.values())


def load_local_seeds_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        vid = r["video_id"]
        title = r.get("title") or ""
        pin_promo = int(r.get("has_pinned_promo") or 0)
        hn_hint = detect_hn_hint(title)
        if pin_promo:
            tier, prio = "S1_LOCAL_PINNED_PROMO", 12
        elif int(r.get("has_promo") or 0):
            tier, prio = "S2_LOCAL_PROMO", 24
        elif hn_hint:
            tier, prio = f"H_LOCAL_{hn_hint}", 34
        else:
            tier, prio = "S3_LOCAL_DB", 55
        out.append({
            "video_id": vid,
            "seed_tier": tier,
            "priority": prio,
            "seed_source": "local_master_db_parquet",
            "seed_track": "local_master_db",
            "seed_partition": str(r.get("partition") or "")[:60],
            "seed_title": title[:240],
            "seed_pubdate": int(r.get("pubdate") or 0),
            "seed_has_pinned": int(r.get("has_pinned") or 0),
            "seed_pinned_promo": pin_promo,
            "seed_pinned_snippet": redact_pii(str(r.get("pinned_snippet") or ""))[:220],
            "seed_hn_hint": hn_hint,
        })
    return out


def parse_bsb_rows(path: Path) -> Iterable[Dict[str, Any]]:
    suf = "".join(path.suffixes).lower()
    if suf.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.endswith("/")]
            assert csv_names, f"No CSV found inside {path}"
            with zf.open(csv_names[0]) as f:
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
                for row in reader:
                    yield dict(row)
    elif suf.endswith(".sqlite") or suf.endswith(".db") or suf.endswith(".sqlite3"):
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        tbls = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        tbl = next((t for t in tbls if "sponsor" in t.lower()), tbls[0])
        for row in con.execute(f"SELECT * FROM {tbl}"):
            yield dict(row)
        con.close()
    elif suf.endswith(".jsonl") or suf.endswith(".jsonl.gz"):
        op = gzip.open if suf.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        op = gzip.open if suf.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield dict(row)


def _cluster_intervals(
    intervals: List[Tuple[float, float]],
    iou_thr: float = 0.75,
    max_start_jitter: float = 6.0,
    max_end_jitter: float = 4.0,
) -> List[Dict[str, Any]]:
    """Connected-component clustering of overlapping crowdsourced intervals into canonical median segments."""
    n = len(intervals)
    if n == 0:
        return []
    visited = [False] * n
    clusters: List[Dict[str, Any]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp = [i]
        visited[i] = True
        q = [i]
        while q:
            u = q.pop()
            s1, e1 = intervals[u]
            for v in range(n):
                if visited[v]:
                    continue
                s2, e2 = intervals[v]
                inter = max(0.0, min(e1, e2) - max(s1, s2))
                union = max(e1, e2) - min(s1, s2)
                iou = inter / union if union > 0 else 0.0
                if iou >= iou_thr and abs(s1 - s2) <= max_start_jitter and abs(e1 - e2) <= max_end_jitter:
                    visited[v] = True
                    comp.append(v)
                    q.append(v)
        starts = [intervals[k][0] for k in comp]
        ends = [intervals[k][1] for k in comp]
        clusters.append({
            "start": round(statistics.median(starts), 2),
            "end": round(statistics.median(ends), 2),
            "n_agree": len(comp),
            "start_jitter": round(max(starts) - min(starts), 2),
            "end_jitter": round(max(ends) - min(ends), 2),
        })
    clusters.sort(key=lambda c: c["start"])
    return clusters


def wash_bsb_snapshot(
    path: Path,
    firewall: Optional[set] = None,
    max_gold_sponsor: int = 5000,
    max_hn4: int = 1500,
    seed: int = 20261216,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """High-precision BSB snapshot washer supporting BOTH full-schema and 5-column public snapshots.

    Returns:
      (curated_enqueue_items, all_bsb_sponsor_bvids_for_pu_blacklist, audit_stats)
    """
    fw = firewall or set()
    raw_rows = list(parse_bsb_rows(path))
    has_vote_cols = bool(raw_rows) and ("votes" in raw_rows[0] or "locked" in raw_rows[0])

    all_sponsor_vids: set[str] = set()
    sponsor_by_vc: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    hn4_by_vc: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    vid_cids: Dict[str, set] = defaultdict(set)
    full_sponsor_vids: set[str] = set()

    stats: Dict[str, Any] = {
        "raw_rows": len(raw_rows),
        "schema_mode": "full_with_votes" if has_vote_cols else "public_5col_consensus",
        "blocked_firewall_rows": 0,
        "dropped_hidden_or_vote": 0,
        "dropped_dur_or_start": 0,
    }

    for r in raw_rows:
        vid = str(r.get("videoID") or r.get("video_id") or r.get("bvid") or "").strip()
        if not vid.startswith("BV"):
            continue
        cat = str(r.get("category") or "").strip().lower()
        if cat == "sponsor":
            all_sponsor_vids.add(vid)
        if vid in fw:
            stats["blocked_firewall_rows"] += 1
            continue

        if has_vote_cols:
            hidden = int(r.get("hidden") or 0)
            shadow = int(r.get("shadowHidden") or 0)
            inc_votes = int(r.get("incorrectVotes") or 0)
            locked = int(r.get("locked") or 0)
            votes = int(r.get("votes") or 0)
            views = int(r.get("views") or 0)
            if hidden != 0 or shadow != 0 or inc_votes > 0 or not (locked == 1 or (votes >= 2 and views >= 10)):
                stats["dropped_hidden_or_vote"] += 1
                continue

        act = str(r.get("actionType") or "skip").strip().lower()
        cid = str(r.get("cid") or "").strip()
        try:
            st = float(r.get("startTime") or 0.0)
            ed = float(r.get("endTime") or 0.0)
        except Exception:
            continue
        dur = ed - st

        if cat == "sponsor" and (act == "full" or (st == 0.0 and ed == 0.0)):
            full_sponsor_vids.add(vid)
            continue

        if cid and cid != "0":
            vid_cids[vid].add(cid)

        if cat == "sponsor":
            # Core oral sponsor quality filter: 8s..210s and >=5s pre-ad context
            if dur < 8.0 or dur > 210.0 or st < 5.0:
                stats["dropped_dur_or_start"] += 1
                continue
            sponsor_by_vc[(vid, cid)].append((st, ed))
        elif cat in ("interaction", "selfpromo"):
            if cat == "interaction" and not (3.0 <= dur <= 45.0):
                stats["dropped_dur_or_start"] += 1
                continue
            if cat == "selfpromo" and not (5.0 <= dur <= 90.0):
                stats["dropped_dur_or_start"] += 1
                continue
            hn4_by_vc[(vid, cid, cat)].append((st, ed))

    # Build GOLD multi-annotator consensus sponsor candidates (IoU >= 0.75, n_agree >= 2)
    gold_tier_a: List[Dict[str, Any]] = []  # Ultra-tight: n_agree >= 3 OR (n_agree == 2 & start_jitter<=3s & end_jitter<=2s)
    gold_tier_b: List[Dict[str, Any]] = []  # Clean consensus: n_agree >= 2 & start_jitter<=6s & end_jitter<=4s
    seen_sp_vids: set[str] = set()

    for (vid, cid), ivs in sponsor_by_vc.items():
        if vid in full_sponsor_vids or vid in seen_sp_vids:
            continue
        # Prefer single-P videos to avoid multi-P cid ambiguity
        if len(vid_cids.get(vid, ())) > 1:
            continue
        if not has_vote_cols and len(ivs) < 2:
            continue
        clusters = _cluster_intervals(ivs, iou_thr=0.75, max_start_jitter=6.0, max_end_jitter=4.0)
        agreed = [c for c in clusters if c["n_agree"] >= (1 if has_vote_cols else 2)]
        if not agreed:
            continue
        # Reject chaotic videos with >3 disjoint sponsor segments
        if len(agreed) > 3:
            continue
        segs_out = [
            {
                "start": c["start"], "end": c["end"], "cat": "sponsor", "action": "skip",
                "n_agree": c["n_agree"], "s_jit": c["start_jitter"], "e_jit": c["end_jitter"], "cid": cid,
            }
            for c in agreed
        ]
        max_agree = max(c["n_agree"] for c in agreed)
        worst_sj = max(c["start_jitter"] for c in agreed)
        worst_ej = max(c["end_jitter"] for c in agreed)
        seen_sp_vids.add(vid)
        item = {
            "video_id": vid,
            "seed_tier": "S0_BSB_GOLD",
            "priority": 1 if (max_agree >= 3 or (worst_sj <= 2.0 and worst_ej <= 1.5)) else 2,
            "seed_source": f"bsb_gold:{path.name}",
            "seed_track": "bsb_gold_consensus",
            "seed_hn_hint": "",
            "bsb_segments_json": json.dumps(segs_out, ensure_ascii=False),
            "bsb_full_sponsor": 0,
        }
        if max_agree >= 3 or (worst_sj <= 3.0 and worst_ej <= 2.0):
            gold_tier_a.append(item)
        else:
            gold_tier_b.append(item)

    rng = random.Random(seed)
    gold_tier_a.sort(key=lambda x: x["video_id"])
    gold_tier_b.sort(key=lambda x: x["video_id"])
    rng.shuffle(gold_tier_a)
    rng.shuffle(gold_tier_b)

    if max_gold_sponsor > 0:
        selected_gold = (gold_tier_a + gold_tier_b)[:max_gold_sponsor]
    else:
        selected_gold = gold_tier_a + gold_tier_b

    # Build GOLD HN-4 candidates (strictly ZERO sponsor rows on videoID across entire CSV!)
    hn4_multi: List[Dict[str, Any]] = []
    hn4_single: List[Dict[str, Any]] = []
    hn4_by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (vid, cid, cat), ivs in hn4_by_vc.items():
        if vid in all_sponsor_vids or vid in full_sponsor_vids or len(vid_cids.get(vid, ())) > 1:
            continue
        clusters = _cluster_intervals(ivs, iou_thr=0.65, max_start_jitter=6.0, max_end_jitter=5.0)
        for c in clusters:
            hn4_by_vid[vid].append({
                "start": c["start"], "end": c["end"], "cat": cat, "action": "skip",
                "n_agree": c["n_agree"], "cid": cid,
            })
    for vid, segs in sorted(hn4_by_vid.items()):
        max_ag = max(s["n_agree"] for s in segs)
        item = {
            "video_id": vid,
            "seed_tier": "H4_BSB_INTERACTION",
            "priority": 6 if max_ag >= 2 else 8,
            "seed_source": f"bsb_hn4:{path.name}",
            "seed_track": "bsb_hn4_interaction",
            "seed_hn_hint": "HN4_INTERACTION",
            "bsb_segments_json": json.dumps(segs[:4], ensure_ascii=False),
            "bsb_full_sponsor": 0,
        }
        if max_ag >= 2:
            hn4_multi.append(item)
        else:
            hn4_single.append(item)

    rng.shuffle(hn4_multi)
    rng.shuffle(hn4_single)
    if max_hn4 > 0:
        selected_hn4 = (hn4_multi + hn4_single)[:max_hn4]
    else:
        selected_hn4 = hn4_multi + hn4_single

    stats.update({
        "all_sponsor_bvids": len(all_sponsor_vids),
        "gold_tier_a_pool": len(gold_tier_a),
        "gold_tier_b_pool": len(gold_tier_b),
        "selected_gold_sponsor": len(selected_gold),
        "hn4_multi_pool": len(hn4_multi),
        "hn4_single_pool": len(hn4_single),
        "selected_hn4": len(selected_hn4),
    })
    print(f"[bsb-wash] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return selected_gold + selected_hn4, sorted(all_sponsor_vids), stats


def clean_pu_false_negatives(db_path: Path, sponsor_bvids: List[str], blacklist_out: Optional[Path] = None) -> Dict[str, int]:
    """Remove BSB-known sponsor BVids from ALL negative candidates (HN-1/2/3 + CLEAN_CONTROL + P_PRE2022) in SQLite."""
    sp_set = set(sponsor_bvids)
    if blacklist_out is not None:
        blacklist_out.write_text(json.dumps(sorted(sp_set)), encoding="utf-8")
    con = sqlite3.connect(str(db_path), timeout=20)
    rows = con.execute(
        """
        SELECT video_id, seed_tier, seed_hn_hint, triage_label FROM videos
        WHERE seed_hn_hint != ''
           OR triage_label LIKE 'HN_CANDIDATE_%'
           OR triage_label = 'CLEAN_CONTROL_CANDIDATE'
           OR seed_tier LIKE 'P_%'
        """
    ).fetchall()
    hits = [r for r in rows if r[0] in sp_set]
    cleaned = 0
    for vid, tier, hint, triage in hits:
        new_triage = (
            "SPONSOR_BSB_BLACKLIST_RECLASSIFIED"
            if (triage.startswith("HN_CANDIDATE_") or triage == "CLEAN_CONTROL_CANDIDATE")
            else triage
        )
        con.execute(
            """
            UPDATE videos
            SET seed_hn_hint='',
                triage_label=?,
                seed_tier=CASE WHEN seed_tier LIKE 'H%' OR seed_tier LIKE 'P_%' THEN 'S1_PU_RECLASSIFIED_BSB' ELSE seed_tier END
            WHERE video_id=?
            """,
            (new_triage, vid),
        )
        cleaned += 1
    con.commit()
    con.close()
    res = {"checked_hn_rows": len(rows), "pu_false_negatives_cleaned": cleaned, "blacklist_size": len(sp_set)}
    print(f"[pu-clean] {res}", flush=True)
    return res


FRESH_2026_QUERIES = [
    ("S1_FRESH_SPONSOR", 18, "", [
        "除螨仪 养猫", "洗地机 实测 推荐", "扫地机器人 实测", "降噪耳机 推荐 2026",
        "人体工学椅 推荐", "电动牙刷 推荐", "投影仪 推荐 性价比", "护眼台灯 推荐",
        "空气炸锅 测评", "猫粮 推荐 测评", "筋膜枪 推荐", "床垫 推荐 避坑",
        "AI 效率 工具 教程", "学习机 推荐", "咖啡机 推荐 家用", "吹风机 推荐 对比",
    ]),
    ("H1_FRESH_REVIEW", 28, "HN1_REVIEW", [
        "自费开箱 无广 实测", "自费购买 横评 对比", "纯自费 测评 真实体验",
        "无广 自费 数码 评测", "自费 买回来 测一遍",
    ]),
    ("H2_FRESH_DEBUNK", 29, "HN2_DEBUNK", [
        "智商税 避雷 拔草", "打假 测评 翻车", "别买 劝退 真实踩坑", "曝光 避坑 拆解",
    ]),
    ("H3_FRESH_EXPLAINER", 33, "HN3_EXPLAINER", [
        "硬核科普 原理 拆解", "商业模式 财报 分析", "发布会 深度 解析", "品牌 发展史 商业",
    ]),
]


def discover_fresh_2026(hub_url: str, token: str, pages_per_term: int = 3) -> Dict[str, int]:
    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.open(urllib.request.Request("https://www.bilibili.com/", headers={"User-Agent": ua}), timeout=10).read(512)

    found: Dict[str, Dict[str, Any]] = {}
    for tier, prio, hn_hint, terms in FRESH_2026_QUERIES:
        for term in terms:
            for page in range(1, pages_per_term + 1):
                q = urllib.parse.urlencode({
                    "search_type": "video", "keyword": term, "order": "totalrank", "page": page, "page_size": 30,
                })
                url = f"https://api.bilibili.com/x/web-interface/search/type?{q}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": ua, "Referer": "https://search.bilibili.com/"})
                    with op.open(req, timeout=12) as r:
                        d = json.loads(r.read().decode("utf-8", errors="replace"))
                    if int(d.get("code", -1)) != 0:
                        time.sleep(3)
                        continue
                    for v in (d.get("data") or {}).get("result") or []:
                        bvid = str(v.get("bvid") or "").strip()
                        if not bvid.startswith("BV") or bvid in found:
                            continue
                        pub = int(v.get("pubdate") or 0)
                        if pub < 1704067200:  # >= 2024
                            continue
                        title = re.sub(r"<[^>]+>", "", str(v.get("title") or ""))
                        found[bvid] = {
                            "video_id": bvid,
                            "seed_tier": tier,
                            "priority": prio,
                            "seed_source": "fresh_2026_search",
                            "seed_track": term,
                            "seed_partition": str(v.get("typename") or ""),
                            "seed_title": title[:240],
                            "seed_pubdate": pub,
                            "seed_has_pinned": 0,
                            "seed_pinned_promo": 0,
                            "seed_hn_hint": hn_hint or detect_hn_hint(title),
                        }
                except Exception:
                    time.sleep(2)
                time.sleep(1.3)
    print(f"[fresh-2026] discovered {len(found)} unique >=2024 BVids", flush=True)
    return push_to_hub(hub_url, token, list(found.values()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-url", default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", default="/srv/meguviz-video-collector/hub.token")
    ap.add_argument("--firewall", default="/srv/meguviz-video-collector/v400_frozen_vid_firewall.json")
    ap.add_argument("--mine-central", action="store_true")
    ap.add_argument("--central-duckdb", default="/srv/meguviz-hub/central_corpus.duckdb")
    ap.add_argument("--hub-sqlite", default="/srv/meguviz-hub/hub_state.sqlite3")
    ap.add_argument("--local-seeds", default="")
    ap.add_argument("--import-bsb", default="")
    ap.add_argument("--bsb-max-gold", type=int, default=5000)
    ap.add_argument("--bsb-max-hn4", type=int, default=1500)
    ap.add_argument("--bsb-seed", type=int, default=20261216)
    ap.add_argument("--pu-clean-db", default="")
    ap.add_argument("--pu-blacklist-out", default="/srv/meguviz-video-collector/bsb_sponsor_blacklist_207k.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--discover-fresh", action="store_true")
    ap.add_argument("--fresh-pages", type=int, default=2)
    args = ap.parse_args()

    fw = set()
    fw_p = Path(args.firewall)
    if fw_p.is_file():
        fw = set(json.loads(fw_p.read_text(encoding="utf-8")))

    token = "" if args.dry_run else Path(args.token_file).read_text(encoding="utf-8").strip()
    if args.mine_central:
        items = mine_central_corpus(Path(args.central_duckdb), Path(args.hub_sqlite))
        print(f"[seed] mined {len(items)} videos from central_corpus + video_registry", flush=True)
        if not args.dry_run:
            print("[seed] central enqueue result:", push_to_hub(args.hub_url, token, items), flush=True)
    if args.local_seeds:
        items = load_local_seeds_jsonl(Path(args.local_seeds))
        print(f"[seed] loaded {len(items)} videos from local seeds", flush=True)
        if not args.dry_run:
            print("[seed] local enqueue result:", push_to_hub(args.hub_url, token, items), flush=True)
    if args.import_bsb:
        items, all_sp, stats = wash_bsb_snapshot(
            Path(args.import_bsb),
            firewall=fw,
            max_gold_sponsor=args.bsb_max_gold,
            max_hn4=args.bsb_max_hn4,
            seed=args.bsb_seed,
        )
        if not args.dry_run:
            print("[bsb] enqueue result:", push_to_hub(args.hub_url, token, items), flush=True)
            if args.pu_clean_db:
                clean_pu_false_negatives(
                    Path(args.pu_clean_db),
                    all_sp,
                    blacklist_out=Path(args.pu_blacklist_out) if args.pu_blacklist_out else None,
                )
    if args.discover_fresh and not args.dry_run:
        print("[fresh] enqueue result:", discover_fresh_2026(args.hub_url, token, args.fresh_pages), flush=True)


if __name__ == "__main__":
    main()
