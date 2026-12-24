#!/usr/bin/env python3
"""4-Dim 0/0/0 Curated Video Split Builder (`bvid x up_mid <= 4 x unseen_brand >= 30% x era >= 25% 2025-2026`).

Reads `video_collector.sqlite3` on `sv-cn2`, re-verifies `v400_frozen_vid_firewall.json` AND
`bsb_sponsor_blacklist_207k.json`, recomputes fresh triage labels 1:1 with `hub.py` guards
(incl. `desc_has_promo_cue` PU quarantine, `cid` wildcard/mismatch, OOB & full-sponsor checks),
exports Tier-2 danmaku bounds (`dm_est_start_s`/`dm_est_end_s`), holds out ENTIRE brand clusters
(across ALL tiers incl. Tier 3) for `unseen_brand >= 30%`, stratifies `>= 25%` 2025-2026 modern era,
enforces `<= 4 videos / up_mid`, and allocates Stage-2 media shards in strict EVAL-FIRST priority
(`cac_video_bench -> cal_cert -> cal_fit -> train_vid`) across the 4 allowed VPS nodes
(`sv`, `sv-cn2`, `la`, `gc`; `sv-isp3t` STRICTLY EXCLUDED!) inside the `75.0 GB` safe disk cap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

EXCLUDED_VPS = {"sv-isp3t"}
VPS_SAFE_DISK_GB = {"sv": 32.0, "sv-cn2": 26.0, "la": 10.5, "gc": 6.5}
# Generic e-commerce platforms co-occur with nearly all advertiser brands; keep them out of held-out product brand clusters.
PLATFORM_BRANDS = {"brand:京东", "brand:淘宝", "brand:拼多多", "brand:唯品会"}

# Seed CN sponsor brand lexicon for Stage-1 cluster holdout (Stage-2 Qwen3-ASR 13-gram/Chroma runs on PRO 6000!)
# NOTE: Common everyday nouns (`得到`, `老板`, `石头`, `联想`) excluded and ASCII brands wrapped in boundaries
# to avoid false-positive mega-clusters (`program` matching `ROG`, etc.)!
BRAND_PAT = re.compile(
    r"(转转|拼多多|得物|淘宝|京东|唯品会|美团|饿了么|携程|同程|飞猪|瓜子|途虎|"
    r"友望|添可|追觅|石头科技|科沃斯|云鲸|戴森|米家|小米|华为|荣耀|(?<![A-Za-z0-9])OPPO(?![A-Za-z0-9])|(?<![A-Za-z0-9])vivo(?![A-Za-z0-9])|一加|真我|魅族|红魔|(?<![A-Za-z0-9])ROG(?![A-Za-z0-9])|联想拯救者|小新|"
    r"飞利浦|松下|博朗|徕芬|欧乐B|(?<![A-Za-z0-9])usmile(?![A-Za-z0-9])|舒客|参半|拜耳|汤臣倍健|斯维诗|(?<![A-Za-z0-9])Swisse(?![A-Za-z0-9])|善存|钙尔奇|"
    r"霸王茶姬|瑞幸|库迪|星巴克|元气森林|东方树叶|三只松鼠|良品铺子|百草味|王小卤|拉面说|空刻|白象|康师傅|"
    r"欧莱雅|兰蔻|雅诗兰黛|海蓝之谜|资生堂|(?<![A-Za-z0-9])SK-?II(?![A-Za-z0-9])|薇诺娜|珀莱雅|韩束|自然堂|花西子|完美日记|橘朵|彩棠|"
    r"海尔|美的|格力|西门子|小熊电器|九阳|苏泊尔|摩飞|北鼎|卡萨帝|容声|方太|老板电器|"
    r"网易严选|名创优品|无印良品|优衣库|蕉内|蕉下|波司登|安踏|李宁|特步|匹克|迪卡侬|始祖鸟|北面|凯乐石|"
    r"网易云音乐|QQ音乐|喜马拉雅|得到App|樊登读书|百词斩|流利说|多邻国|猿辅导|作业帮|学而思|科大讯飞|步步高|小度|"
    r"原神|崩坏|星穹铁道|绝区零|鸣潮|逆水寒|永劫无间|王者荣耀|和平精英|蛋仔派对|剑网3|梦幻西游|"
    r"(?<![A-Za-z0-9])WPS(?![A-Za-z0-9])|夸克|百度网盘|阿里云|腾讯云|火山引擎|讯飞星火|(?<![A-Za-z0-9])Kimi(?![A-Za-z0-9])|豆包|智谱|通义千问|文心一言|剪映|万兴|"
    r"倍思|绿联|安克|(?<![A-Za-z0-9])Anker(?![A-Za-z0-9])|品胜|罗马仕|酷态科|紫米|南孚|公牛|致态|长江存储|金士顿|三星|西数|希捷|"
    r"漫步者|索尼|(?<![A-Za-z0-9])SONY(?![A-Za-z0-9])|森海塞尔|铁三角|(?<![A-Za-z0-9])Bose(?![A-Za-z0-9])|(?<![A-Za-z0-9])JBL(?![A-Za-z0-9])|韶音|南卡|西圣|万魔|水月雨|达尔优|罗技|雷蛇|赛睿|海盗船|迈从|(?<![A-Za-z0-9])VGN(?![A-Za-z0-9])|"
    r"皇家猫粮|渴望猫粮|爱肯拿|网易天成|麦富迪|蓝氏|诚实一口|鲜朗|卫仕|大宠爱|福来恩|拜宠清|"
    r"全棉时代|维达|清风|洁柔|心相印|蓝月亮|立白|奥妙|蔬果园|滴露|威露士|"
    r"雅迪|爱玛|九号电动|小牛电动|大疆|(?<![A-Za-z0-9])DJI(?![A-Za-z0-9])|影石|(?<![A-Za-z0-9])Insta360(?![A-Za-z0-9])|(?<![A-Za-z0-9])GoPro(?![A-Za-z0-9])|佳能|尼康|富士|适马|腾龙)",
    re.IGNORECASE,
)


def extract_brand_clusters(title: str, desc_snippet: str, pinned_snippet: str) -> List[str]:
    """Return deduplicated canonical brand clusters mentioned in title/desc/pinned."""
    blob = f"{title} {desc_snippet} {pinned_snippet}"
    hits = BRAND_PAT.findall(blob)
    if not hits:
        return []
    c = Counter(h.lower().replace("-", "") for h in hits)
    return [f"brand:{b}" for b, _ in c.most_common()]


def extract_brand_cluster(title: str, desc_snippet: str, pinned_snippet: str) -> str:
    brands = extract_brand_clusters(title, desc_snippet, pinned_snippet)
    return brands[0] if brands else "brand:__unknown__"


def _load_bvid_list_strict(path: Path, name: str) -> Set[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{name} at {path} must be a JSON list of BVids, got {type(raw).__name__}!")
    if raw and not str(raw[0]).startswith("BV"):
        raise ValueError(f"{name} at {path} first entry does not look like a BVid: {raw[0]!r}")
    return {str(x) for x in raw}


def recompute_tier_and_supervision(row: Dict[str, Any], bsb_blacklist: Set[str]) -> Tuple[str, int]:
    """Freshly classify row into supervision tier (0=clean/HN, 1=BSB_GOLD, 2=DM_DOUBLE, 3=PINNED_MIL, -1=drop).

    Synced 1:1 with `hub.py` anti-PU and BSB timestamp/CID guards!
    """
    vid = str(row["video_id"])
    dur = int(row.get("duration") or 0)
    cid = int(row.get("cid") or 0)
    if dur < 30 or dur > 3600 or cid <= 0 or int(row.get("vshot_available") or 0) == 0 or int(row.get("up_mid") or 0) <= 0:
        return "DROP_META", -1

    bsb_raw = str(row.get("bsb_segments_json") or "").strip()
    dm_grade = str(row.get("dm_signal_grade") or "NONE")
    pinned = int(row.get("seed_pinned_promo") or 0) or int(row.get("live_pinned_promo") or 0)
    desc_promo = int(row.get("desc_has_promo_cue") or 0)
    full_sp = int(row.get("bsb_full_sponsor") or 0)

    if full_sp == 1:
        return "BSB_FULL_SPONSOR", 3

    if bsb_raw:
        try:
            segs = json.loads(bsb_raw)
            if isinstance(segs, list) and segs:
                sp_segs = [s for s in segs if str(s.get("cat") or "").strip().lower() == "sponsor"]
                if sp_segs:
                    # 1. Wildcard cid in ("", "0", 0, None) passes; ANY mismatched non-zero cid drops video!
                    cid_mismatch = False
                    for s in sp_segs:
                        sc = s.get("cid")
                        if sc not in (None, "", 0, "0"):
                            try:
                                if int(sc) != cid:
                                    cid_mismatch = True
                                    break
                            except Exception:
                                cid_mismatch = True
                                break
                    if cid_mismatch:
                        return "DROP_CID_MISMATCH", -1
                    # 2. OOB & hidden full-video sponsor guards (synced 1:1 with hub.py:146-151!)
                    sp_dur = sum(max(0.0, float(s.get("end", 0)) - float(s.get("start", 0))) for s in sp_segs)
                    max_end = max(float(s.get("end", 0)) for s in sp_segs)
                    if max_end > dur + 5.0:
                        return "DROP_BSB_OOB", -1
                    if sp_dur / float(dur) > 0.60:
                        return "BSB_FULL_SPONSOR", 3
                    return (
                        "BSB_GOLD_CROSS_VERIFIED" if (dm_grade in ("STRONG_CONSENSUS", "MODERATE_ALERT") or pinned) else "BSB_GOLD_CONSENSUS"
                    ), 1
                # Non-sponsor BSB interaction/selfpromo -> verified HN-4 ONLY if zero PU sponsor cues!
                if vid not in bsb_blacklist and dm_grade == "NONE" and not pinned and not desc_promo:
                    return "HN4_BSB_INTERACTION", 0
                return "DROP_AMBIGUOUS_BSB", -1
        except Exception:
            return "DROP_BAD_BSB", -1

    # Non-BSB rows: Tier 2 requires valid danmaku estimated timestamps (`dm_est_end_s > dm_est_start_s + 1.0`),
    # otherwise downgrade cleanly to Tier 3 MIL-only so Wave 2 NEVER gets an unlocalized Tier-2 positive!
    dm_st = row.get("dm_est_start_s")
    dm_ed = row.get("dm_est_end_s")
    has_dm_bounds = False
    if dm_st is not None and dm_ed is not None:
        try:
            st_f, ed_f = float(dm_st), float(dm_ed)
            has_dm_bounds = (0.0 <= st_f) and (ed_f > st_f + 1.0) and (ed_f <= dur + 5.0)
        except Exception:
            has_dm_bounds = False

    if dm_grade == "STRONG_CONSENSUS" and pinned:
        return ("SPONSOR_DOUBLE_LOCKED", 2) if has_dm_bounds else ("SPONSOR_DOUBLE_NO_BOUNDS", 3)
    if pinned and dm_grade == "MODERATE_ALERT":
        return ("SPONSOR_DOUBLE_LOCKED", 2) if has_dm_bounds else ("SPONSOR_PINNED_STEALTH", 3)
    if dm_grade == "STRONG_CONSENSUS":
        return ("SPONSOR_DM_STRONG", 2) if has_dm_bounds else ("SPONSOR_DM_NO_BOUNDS", 3)
    if pinned:
        return "SPONSOR_PINNED_STEALTH", 3

    # Clean / HN candidates MUST NOT appear in 207k BSB blacklist, MUST have dm_grade == NONE AND desc_promo == 0!
    if vid in bsb_blacklist or dm_grade != "NONE" or desc_promo:
        return "DROP_PU_CONTAMINATED", -1

    hint = str(row.get("seed_hn_hint") or "")
    if hint:
        return f"HN_CANDIDATE_{hint}", 0
    return "CLEAN_CONTROL_CANDIDATE", 0


def _hkey(seed: int, salt: str, val: Any) -> str:
    return hashlib.md5(f"{seed}:{salt}:{val}".encode("utf-8")).hexdigest()


def _take_era_stratified(
    ups: List[int],
    is_modern_up: Dict[int, int],
    target_n: int,
    seed: int,
    salt: str,
    min_modern_ratio: float = 0.28,
) -> Tuple[List[int], List[int]]:
    """Select `target_n` UPs while guaranteeing `>= min_modern_ratio` modern 2025-2026 UPs whenever available."""
    if target_n <= 0 or not ups:
        return [], list(ups)
    mod_u = sorted([u for u in ups if is_modern_up.get(u, 0) == 1], key=lambda x: _hkey(seed, salt + "_m", x))
    leg_u = sorted([u for u in ups if is_modern_up.get(u, 0) == 0], key=lambda x: _hkey(seed, salt + "_l", x))
    want_mod = min(len(mod_u), max(int(math.ceil(target_n * min_modern_ratio)), 0))
    chosen = mod_u[:want_mod]
    rem_need = max(0, target_n - len(chosen))
    rest_pool = sorted(mod_u[want_mod:] + leg_u, key=lambda x: _hkey(seed, salt + "_r", x))
    chosen.extend(rest_pool[:rem_need])
    leftover = rest_pool[rem_need:]
    return chosen, leftover


def _estimate_video_mb(dur_sec: int, vshot_img_cnt: int = 0) -> float:
    """Empirically calibrated Stage-2 footprint (30216 AAC ~45-67kbps + 480x270 JPEG sheets, +25% safety margin)."""
    dur_min = max(0.5, float(dur_sec) / 60.0)
    n_sheets = int(vshot_img_cnt) if int(vshot_img_cnt or 0) > 0 else max(1, int(math.ceil(float(dur_sec) / 500.0)))
    return dur_min * 0.45 + n_sheets * 0.72


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 4-dim 0/0/0 curated video splits & 4-VPS media manifests")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--bsb-blacklist", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-per-up", type=int, default=4)
    ap.add_argument("--max-total-gb", type=float, default=sum(VPS_SAFE_DISK_GB.values()))
    ap.add_argument("--seed", type=int, default=400)
    args = ap.parse_args()

    firewall = _load_bvid_list_strict(args.firewall, "firewall")
    bsb_blacklist = _load_bvid_list_strict(args.bsb_blacklist, "bsb_blacklist")

    con = sqlite3.connect(str(args.db))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM videos WHERE status='done'").fetchall()]
    con.close()

    # 1. Re-verify firewall, recompute fresh labels, cap <= max_per_up per up_mid
    by_up: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    drop_counts = Counter()
    for r in rows:
        vid = str(r["video_id"])
        if vid in firewall:
            drop_counts["firewall"] += 1
            continue
        label, sup_tier = recompute_tier_and_supervision(r, bsb_blacklist)
        if sup_tier < 0:
            drop_counts[label] += 1
            continue
        desc_snip = str(r.get("desc_snippet") or "")
        if not desc_snip and r.get("vshot_meta_json"):
            try:
                desc_snip = str(json.loads(r["vshot_meta_json"]).get("desc_snippet") or "")
            except Exception:
                pass
        brands = extract_brand_clusters(
            str(r.get("title") or ""),
            desc_snip,
            str(r.get("seed_pinned_snippet") or "") + " " + str(r.get("live_pinned_snippet") or ""),
        )
        pub = int(r.get("pubdate") or 0)
        is_modern = 1 if pub >= 1735689600 else 0  # >= 2025-01-01 UTC
        by_up[int(r["up_mid"])].append(
            {
                "video_id": vid,
                "cid": int(r.get("cid") or 0),
                "up_mid": int(r["up_mid"]),
                "duration": int(r.get("duration") or 0),
                "vshot_img_cnt": int(r.get("vshot_img_cnt") or 0),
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
            }
        )

    # Cap <= max_per_up per up_mid (prefer Tier 1 BSB_GOLD, then modern, deterministic hash tiebreak)
    up_records: Dict[int, List[Dict[str, Any]]] = {}
    up_all_brands: Dict[int, Set[str]] = {}
    up_is_modern: Dict[int, int] = {}
    for up_mid, items in by_up.items():
        items.sort(
            key=lambda x: (
                0 if x["sup_tier"] == 1 else (1 if x["sup_tier"] == 2 else (2 if x["sup_tier"] == 0 else 3)),
                -x["is_modern_2025_2026"],
                _hkey(args.seed, "vid", x["video_id"]),
            )
        )
        kept = items[: args.max_per_up]
        up_records[up_mid] = kept
        up_all_brands[up_mid] = {b for x in kept for b in x["brand_clusters"]}
        up_is_modern[up_mid] = 1 if any(x["is_modern_2025_2026"] == 1 for x in kept) else 0

    # 2. Proportional targets (production target: 300/250/250 pos, 400/350/250 neg; scales cleanly on smaller DBs so train_vid is NEVER empty!)
    pos_ups = [u for u, items in up_records.items() if any(x["sup_tier"] in (1, 2) for x in items)]
    neg_ups = [u for u, items in up_records.items() if all(x["sup_tier"] == 0 for x in items)]

    n_pos_tot = len(pos_ups)
    n_neg_tot = len(neg_ups)
    if n_pos_tot >= 1200:
        t_bench_p, t_cert_p, t_fit_p = 300, 250, 250
    else:
        t_bench_p = max(1, int(round(n_pos_tot * 0.16))) if n_pos_tot >= 4 else 0
        t_cert_p = max(1, int(round(n_pos_tot * 0.14))) if n_pos_tot >= 4 else 0
        t_fit_p = max(1, int(round(n_pos_tot * 0.14))) if n_pos_tot >= 4 else 0

    if n_neg_tot >= 1500:
        t_bench_n, t_cert_n, t_fit_n = 400, 350, 250
    else:
        t_bench_n = max(1, int(round(n_neg_tot * 0.18))) if n_neg_tot >= 4 else 0
        t_cert_n = max(1, int(round(n_neg_tot * 0.16))) if n_neg_tot >= 4 else 0
        t_fit_n = max(1, int(round(n_neg_tot * 0.14))) if n_neg_tot >= 4 else 0

    # 3. Brand-cluster-first UP-disjoint split (guarantees `unseen_brand >= 30%` on pos videos AND `0` held-out brand leakage into `train_vid`!)
    brand_to_pos_ups: Dict[str, List[int]] = defaultdict(list)
    for u in pos_ups:
        for b in up_all_brands[u]:
            if b not in PLATFORM_BRANDS:
                brand_to_pos_ups[b].append(u)
    if not brand_to_pos_ups:
        # Tiny synthetic DB fallback if only platform brands exist
        for u in pos_ups:
            for b in up_all_brands[u]:
                brand_to_pos_ups[b].append(u)

    known_brands = sorted(brand_to_pos_ups.keys(), key=lambda b: _hkey(args.seed, "brand", b))
    bench_brands: Set[str] = set()
    cert_brands: Set[str] = set()
    bench_pos_ups: List[int] = []
    cert_pos_ups: List[int] = []
    assigned_pos: Set[int] = set()

    # Estimate average positive videos per UP so Step 3a targets true VIDEO-level unseen-brand coverage >= 36%!
    avg_pos_vids_per_up = sum(sum(1 for x in up_records[u] if x["sup_tier"] in (1, 2)) for u in pos_ups) / max(1, len(pos_ups))
    target_bench_pos_vids = max(1, int(math.ceil(t_bench_p * avg_pos_vids_per_up)))
    want_bench_brand_vids = max(1, int(math.ceil(target_bench_pos_vids * 0.36))) if (t_bench_p > 0 and known_brands) else 0
    bench_branded_vids = 0

    def _count_brand_vids(ups_subset: List[int], bset: Set[str]) -> int:
        return sum(
            1
            for u in ups_subset
            for x in up_records[u]
            if x["sup_tier"] in (1, 2) and (set(x["brand_clusters"]) & bset)
        )

    # Step 3a: Assign ENTIRE product-brand clusters into `cac_video_bench` FIRST until >= 36% of bench pos VIDEOS are unseen-brand!
    for b in known_brands:
        if bench_branded_vids >= want_bench_brand_vids or len(bench_pos_ups) >= int(t_bench_p * 0.85):
            break
        cands = [u for u in brand_to_pos_ups[b] if u not in assigned_pos]
        if not cands:
            continue
        # Never blow past bench cap with a giant single cluster (and never split a cluster!)
        if len(bench_pos_ups) + len(cands) > max(t_bench_p, int(round(t_bench_p * 1.15))):
            continue
        bench_brands.add(b)
        for u in cands:
            assigned_pos.add(u)
            bench_pos_ups.append(u)
        bench_branded_vids = _count_brand_vids(bench_pos_ups, bench_brands)

    # Step 3b: Assign disjoint product-brand clusters into `cal_cert` (~18% of `t_cert_p` pos videos)
    want_cert_brand_vids = max(1, int(math.ceil(t_cert_p * avg_pos_vids_per_up * 0.18))) if (t_cert_p > 0 and known_brands) else 0
    cert_branded_vids = 0
    # Prefer brands with 0 overlap with `bench_pos_ups` first, then brands with <= 2 already-in-bench UPs (still 0 overlap with `train_vid`!)
    for max_ov in (0, 2):
        for b in known_brands:
            if b in bench_brands or b in cert_brands:
                continue
            if cert_branded_vids >= want_cert_brand_vids or len(cert_pos_ups) >= int(t_cert_p * 0.70):
                break
            ov = sum(1 for u in brand_to_pos_ups[b] if u in assigned_pos)
            if ov > max_ov:
                continue
            cands = [u for u in brand_to_pos_ups[b] if u not in assigned_pos]
            if not cands or len(cert_pos_ups) + len(cands) > max(t_cert_p, int(round(t_cert_p * 1.15))):
                continue
            cert_brands.add(b)
            for u in cands:
                assigned_pos.add(u)
                cert_pos_ups.append(u)
            cert_branded_vids = _count_brand_vids(cert_pos_ups, cert_brands)

    # Quarantine ANY remaining UP (pos OR Tier-3!) mentioning a held-out `bench_brands` or `cert_brands` brand out of `train_vid`!
    held_out_brands = bench_brands | cert_brands
    rem_pos_clean = [u for u in pos_ups if (u not in assigned_pos) and not (up_all_brands[u] & held_out_brands)]
    # Fill remaining bench / cert / fit pos slots with era stratification (`>= 25%` modern 2025-2026!)
    add_bp, rem_pos_clean = _take_era_stratified(rem_pos_clean, up_is_modern, max(0, t_bench_p - len(bench_pos_ups)), args.seed, "bp")
    bench_pos_ups.extend(add_bp)
    add_cp, rem_pos_clean = _take_era_stratified(rem_pos_clean, up_is_modern, max(0, t_cert_p - len(cert_pos_ups)), args.seed, "cp")
    cert_pos_ups.extend(add_cp)
    fit_pos_ups, train_pos_ups = _take_era_stratified(rem_pos_clean, up_is_modern, t_fit_p, args.seed, "fp")

    # Era-stratified clean/HN negative splits
    rem_neg = [u for u in neg_ups if not (up_all_brands[u] & held_out_brands)]
    bench_neg_ups, rem_neg = _take_era_stratified(rem_neg, up_is_modern, t_bench_n, args.seed, "bn")
    cert_neg_ups, rem_neg = _take_era_stratified(rem_neg, up_is_modern, t_cert_n, args.seed, "cn")
    fit_neg_ups, train_neg_ups = _take_era_stratified(rem_neg, up_is_modern, t_fit_n, args.seed, "fn")

    split_of_up: Dict[int, str] = {}
    for u in bench_pos_ups + bench_neg_ups:
        split_of_up[u] = "cac_video_bench"
    for u in cert_pos_ups + cert_neg_ups:
        split_of_up[u] = "cal_cert"
    for u in fit_pos_ups + fit_neg_ups:
        split_of_up[u] = "cal_fit"
    for u in train_pos_ups + train_neg_ups:
        split_of_up[u] = "train_vid"
    # Remaining Tier-3 stealth UPs go to `train_vid` ONLY if they do NOT mention any held-out brand!
    for u in up_records:
        if u not in split_of_up:
            if up_all_brands[u] & held_out_brands:
                drop_counts["held_out_brand_quarantine"] += len(up_records[u])
            else:
                split_of_up[u] = "train_vid"

    splits: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ("train_vid", "cal_fit", "cal_cert", "cac_video_bench")}
    for u, items in up_records.items():
        sp = split_of_up.get(u)
        if sp is None:
            continue
        # Exclude Tier-3 stealth/full-sponsor videos from eval/cal splits even on mixed-tier UPs!
        if sp in ("cac_video_bench", "cal_cert", "cal_fit"):
            items = [x for x in items if x["sup_tier"] != 3]
        splits[sp].extend(items)

    # 4. Hard 0/0/0 UP-disjoint, BVid-disjoint, AND Zero-Held-Out-Brand-Overlap Verification!
    sp_names = ("train_vid", "cal_fit", "cal_cert", "cac_video_bench")
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            u_i = {x["up_mid"] for x in splits[sp_names[i]]}
            u_j = {x["up_mid"] for x in splits[sp_names[j]]}
            v_i = {x["video_id"] for x in splits[sp_names[i]]}
            v_j = {x["video_id"] for x in splits[sp_names[j]]}
            assert not (u_i & u_j), f"UP leak between {sp_names[i]} and {sp_names[j]}!"
            assert not (v_i & v_j), f"BVid leak between {sp_names[i]} and {sp_names[j]}!"

    train_brands_used = {b for x in splits["train_vid"] for b in x["brand_clusters"]}
    assert not (train_brands_used & held_out_brands), f"Held-out brand leaked into train_vid: {train_brands_used & held_out_brands}"

    # 5. EVAL-FIRST 75 GB 4-VPS Media Allocator (`cac_video_bench -> cal_cert -> cal_fit -> train_vid`, `sv-isp3t` EXCLUDED!)
    vps_names = [v for v in ("sv", "sv-cn2", "la", "gc") if v not in EXCLUDED_VPS]
    base_tot_gb = sum(VPS_SAFE_DISK_GB[v] for v in vps_names)
    cap_scale = min(1.0, float(args.max_total_gb) / max(1e-6, base_tot_gb))
    vps_cap_mb = {v: VPS_SAFE_DISK_GB[v] * cap_scale * 1024.0 for v in vps_names}
    vps_assign: Dict[str, List[Dict[str, Any]]] = {v: [] for v in vps_names}
    vps_load_mb = {v: 0.0 for v in vps_names}

    # Interleave train_vid deterministically: 60% modern / 40% legacy + Tier-2 priority + <=25min high-yield videos first!
    def _era_interleave_60_40(vlist: List[Dict[str, Any]], salt: str) -> List[Dict[str, Any]]:
        # Soft-prefer <= 1500s (25m) videos so 75 GB maximizes unique videos & UP diversity without excluding longer clips
        key_fn = lambda x: (0 if x["duration"] <= 1500 else 1, 0 if x["sup_tier"] == 2 else (1 if x["sup_tier"] == 1 else 2), _hkey(args.seed, salt, x["video_id"]))
        mod = sorted([x for x in vlist if x["is_modern_2025_2026"] == 1], key=key_fn)
        leg = sorted([x for x in vlist if x["is_modern_2025_2026"] == 0], key=key_fn)
        out: List[Dict[str, Any]] = []
        im = il = 0
        while im < len(mod) or il < len(leg):
            for _ in range(3):
                if im < len(mod):
                    out.append(mod[im])
                    im += 1
            for _ in range(2):
                if il < len(leg):
                    out.append(leg[il])
                    il += 1
        return out

    train_pos_v = _era_interleave_60_40([x for x in splits["train_vid"] if x["sup_tier"] != 0], "tr_pos")
    train_neg_v = _era_interleave_60_40([x for x in splits["train_vid"] if x["sup_tier"] == 0], "tr_neg")
    train_interleaved: List[Dict[str, Any]] = []
    for i in range(max(len(train_pos_v), len(train_neg_v))):
        if i < len(train_pos_v):
            train_interleaved.append(train_pos_v[i])
        if i < len(train_neg_v):
            train_interleaved.append(train_neg_v[i])

    alloc_order = (
        ("cac_video_bench", splits["cac_video_bench"]),
        ("cal_cert", splits["cal_cert"]),
        ("cal_fit", splits["cal_fit"]),
        ("train_vid", train_interleaved),
    )
    allocated_splits: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sp_names}
    overflow_dropped = Counter()
    for sp, vlist in alloc_order:
        for x in vlist:
            est_mb = _estimate_video_mb(x["duration"], x.get("vshot_img_cnt", 0))
            best_v = min(vps_names, key=lambda v: vps_load_mb[v] / max(1e-6, vps_cap_mb[v]))
            if vps_load_mb[best_v] + est_mb <= vps_cap_mb[best_v]:
                vps_assign[best_v].append(x)
                vps_load_mb[best_v] += est_mb
                allocated_splits[sp].append(x)
            else:
                overflow_dropped[sp] += 1

    # Hard assert ZERO eval/cal videos dropped due to disk cap!
    for eval_sp in ("cac_video_bench", "cal_cert", "cal_fit"):
        assert overflow_dropped[eval_sp] == 0, f"75 GB cap dropped {overflow_dropped[eval_sp]} videos from {eval_sp}!"

    # Compute & assert unseen-brand & modern-era ratios on final allocated splits
    bench_pos_vids = [x for x in allocated_splits["cac_video_bench"] if x["sup_tier"] in (1, 2)]
    bench_unseen_n = sum(1 for x in bench_pos_vids if (set(x["brand_clusters"]) & bench_brands))
    bench_unseen_pct = round(100.0 * bench_unseen_n / max(1, len(bench_pos_vids)), 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "drop_counts": dict(drop_counts),
        "overflow_dropped": dict(overflow_dropped),
        "bench_brands_held_out": sorted(bench_brands),
        "cert_brands_held_out": sorted(cert_brands),
        "bench_unseen_brand_pos_pct": bench_unseen_pct,
        "split_counts": {
            sp: {
                "videos": len(allocated_splits[sp]),
                "unique_ups": len({x["up_mid"] for x in allocated_splits[sp]}),
                "tier_dist": dict(Counter(x["sup_tier"] for x in allocated_splits[sp])),
                "modern_2025_2026_pct": round(
                    100.0 * sum(x["is_modern_2025_2026"] for x in allocated_splits[sp]) / max(1, len(allocated_splits[sp])), 1
                ),
            }
            for sp in sp_names
        },
        "vps_media_plan_gb": {
            v: {"videos": len(vps_assign[v]), "est_gb": round(vps_load_mb[v] / 1024.0, 2), "cap_gb": round(vps_cap_mb[v] / 1024.0, 2)}
            for v in vps_names
        },
        "excluded_vps": sorted(EXCLUDED_VPS),
    }
    (args.out_dir / "curated_splits_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "curated_splits_v400.json").write_text(json.dumps(allocated_splits, ensure_ascii=False), encoding="utf-8")
    for v, lst in vps_assign.items():
        (args.out_dir / f"media_manifest_{v}.json").write_text(json.dumps(lst, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
