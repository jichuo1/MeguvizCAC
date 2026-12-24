#!/usr/bin/env python3
"""2026 Bilibili Sponsor & Airborne-Coordinate Danmaku Parser.

Extracts sponsor alert density and airborne jump target timestamps from Bilibili
XML danmaku, handling BOTH classic jump syntax (02:51, 空降) AND 2026 anti-filter
slang (神秘代码251, 252工程, →九下, 向右11下, 警觉, 要素察觉, 有连招, 盲猜).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

ALERT_PAT = re.compile(
    r"(?:恰饭|商单|金主|广子|广告|赞助|软广|硬广|恰米|恰烂钱|开饭|饭点了|加餐|带货|"
    r"防不胜防|猝不及防|图穷匕见|丝滑|小连招|有连招|连招要来|神转折|"
    r"警觉|要素察觉|要素警觉|有杀气|盲猜|想起.{0,6}事|先走了|先撤|告辞|煤气没关|"
    r"指挥部|欢迎回来|空降|精准空降|降落|课代表|跳哪里|跳哪|跳过|快进|置顶|蓝链|领券)",
    re.IGNORECASE,
)

# Format A: explicit MM:SS / M:SS / M分SS (e.g. 02:51, 2:51, 2分51, 2.51)
COLON_TS_PAT = re.compile(r"(?<!\d)(\d{1,2})\s*[:：分]\s*([0-5]\d)(?!\d)")

# Format B: 2026 no-colon 3-4 digit code (e.g. 神秘代码251, 252工程, 空降251, 251见, 跳251)
NOCOLON_CTX_PAT = re.compile(
    r"(?:代码|工程|空降|降落|跳到|跳|指挥部|课代表|坐标|通道|传送|飞往|直接|拉到|拖到|终点|结束|回来|精准|盲猜|错误|版本|编号|房间|路|号)\s*[:：#]?\s*(\d{3,4})(?!\d)"
    r"|(?<!\d)(\d{3,4})\s*(?:工程|代码|错误|见|回来|结束|安全|起飞|降落|空降|指挥部|感谢|冲|走起)"
)
BARE_34_PAT = re.compile(r"^\s*(\d{3,4})\s*[!！。.~～?？]*\s*$")

# Format C: Right-arrow / step jumps (Bilibili default -> key = +5s per press)
# e.g. →九下, 向右11下, 右滑8下, 按右10次, 右9, ⏩8
CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
ARROW_JUMP_PAT = re.compile(
    r"(?:→|->|➡|👉|⏩|向右|右滑|按右|右按|右移|右点|右敲|右击|往右|点右|右键|右)\s*([0-9]{1,2}|[一二两俩三四五六七八九十]{1,3})\s*(?:下|次|步|连|回)?"
)


def parse_cn_or_int(tok: str) -> Optional[int]:
    tok = tok.strip()
    if tok.isdigit():
        return int(tok)
    if not tok:
        return None
    if len(tok) == 1 and tok in CN_NUM_MAP:
        return CN_NUM_MAP[tok]
    if "十" in tok:
        parts = tok.split("十", 1)
        tens = CN_NUM_MAP.get(parts[0], 1) if parts[0] else 1
        ones = CN_NUM_MAP.get(parts[1], 0) if parts[1] else 0
        return tens * 10 + ones
    return None


def decode_nocolon_mmss(code: str) -> Optional[int]:
    if not code.isdigit() or len(code) not in (3, 4):
        return None
    sec = int(code[-2:])
    mins = int(code[:-2])
    if sec >= 60 or mins > 90:
        return None
    # Filter obvious years like 2024/2025/2026/1999
    v = int(code)
    if 1900 <= v <= 2039:
        return None
    return mins * 60 + sec


def decompress_danmaku_xml(raw: bytes) -> str:
    if not raw:
        return ""
    if raw[:2] != b"<?" and b"<i" not in raw[:64]:
        for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS, 16 + zlib.MAX_WBITS):
            try:
                raw = zlib.decompress(raw, wbits)
                break
            except Exception:
                continue
    return raw.decode("utf-8", errors="replace")


def parse_danmaku_xml(raw: bytes) -> List[Tuple[float, str]]:
    text = decompress_danmaku_xml(raw)
    if not text or "<d " not in text:
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    out: List[Tuple[float, str]] = []
    for elem in root.findall("d"):
        p = elem.attrib.get("p", "")
        parts = p.split(",")
        if not parts:
            continue
        try:
            t = float(parts[0])
        except ValueError:
            continue
        s = (elem.text or "").strip()
        if s:
            out.append((t, s))
    out.sort(key=lambda x: x[0])
    return out


def analyze_danmaku_sponsor(
    dms: List[Tuple[float, str]],
    duration: int,
) -> Dict[str, Any]:
    """Analyze danmaku list [(time_s, text), ...] for sponsor alerts & jump targets."""
    dur = max(1, int(duration or 0))
    alert_hits: List[Tuple[float, str]] = []
    # (dm_time_s, target_end_s, method, text)
    targets: List[Tuple[float, float, str, str]] = []
    bare_candidates: List[Tuple[float, float, str]] = []

    for t, txt in dms:
        if t < 0 or (dur > 10 and t > dur + 5):
            continue
        is_alert = bool(ALERT_PAT.search(txt))
        if is_alert:
            alert_hits.append((t, txt))

        matched_target = False
        # 1. Explicit MM:SS
        for m in COLON_TS_PAT.finditer(txt):
            mm, ss = int(m.group(1)), int(m.group(2))
            tgt = mm * 60 + ss
            if t + 12 <= tgt <= dur + 3 and (tgt - t) <= 240:
                targets.append((t, float(tgt), "colon", txt))
                matched_target = True

        # 2. Contextual no-colon 3-4 digit code (神秘代码251 / 252工程)
        if not matched_target:
            for m in NOCOLON_CTX_PAT.finditer(txt):
                code = m.group(1) or m.group(2)
                tgt = decode_nocolon_mmss(code)
                if tgt is not None and t + 12 <= tgt <= dur + 3 and (tgt - t) <= 240:
                    targets.append((t, float(tgt), "nocolon_ctx", txt))
                    matched_target = True

        # 3. Right-arrow step jumps (→九下 / 向右11下)
        if not matched_target:
            m_arr = ARROW_JUMP_PAT.search(txt)
            if m_arr:
                steps = parse_cn_or_int(m_arr.group(1))
                if steps is not None and 3 <= steps <= 45:
                    tgt = min(float(dur), t + steps * 5.0)
                    if tgt >= t + 15:
                        targets.append((t, float(tgt), "arrow_5s", txt))
                        matched_target = True

        # 4. Bare 3-4 digit code (e.g. just "251") — only promoted if repeated or near alert
        if not matched_target:
            m_bare = BARE_34_PAT.match(txt)
            if m_bare:
                tgt = decode_nocolon_mmss(m_bare.group(1))
                if tgt is not None and t + 12 <= tgt <= dur + 3 and (tgt - t) <= 240:
                    bare_candidates.append((t, float(tgt), txt))

    # Promote bare numeric codes if repeated >=2 times OR within 15s of an alert hit
    if bare_candidates:
        bare_bins = Counter(int(round(x[1] / 3.0)) for x in bare_candidates)
        alert_times = [x[0] for x in alert_hits]
        for t, tgt, txt in bare_candidates:
            b = int(round(tgt / 3.0))
            near_alert = any(abs(t - at) <= 15.0 for at in alert_times)
            if bare_bins[b] >= 2 or near_alert:
                targets.append((t, tgt, "bare_code", txt))

    # Cluster airborne targets within +-5s window (weighted: colon/nocolon=1.0, arrow=0.75, bare=0.6)
    method_w = {"colon": 1.0, "nocolon_ctx": 1.0, "arrow_5s": 0.75, "bare_code": 0.6}
    best_cluster: List[Tuple[float, float, str, str]] = []
    best_score = 0.0
    for _, center_tgt, _, _ in targets:
        cl = [x for x in targets if abs(x[1] - center_tgt) <= 5.0]
        sc = sum(method_w.get(x[2], 0.5) for x in cl)
        if sc > best_score:
            best_score = sc
            best_cluster = cl

    est_start_s: Optional[float] = None
    est_end_s: Optional[float] = None
    cluster_cnt = len(best_cluster)
    supporting_alerts = 0

    if best_cluster:
        # Prefer exact timestamp targets (colon/nocolon/bare) for end estimate over arrow estimates
        exact_ends = sorted(x[1] for x in best_cluster if x[2] != "arrow_5s")
        all_ends = sorted(x[1] for x in best_cluster)
        ends_use = exact_ends if exact_ends else all_ends
        est_end_s = round(ends_use[len(ends_use) // 2], 1)

        # Find start candidates: alerts & jump cues in [est_end_s - 180, est_end_s - 12]
        start_times = sorted(
            [x[0] for x in best_cluster if est_end_s - 180 <= x[0] <= est_end_s - 12]
            + [x[0] for x in alert_hits if est_end_s - 180 <= x[0] <= est_end_s - 12]
        )
        supporting_alerts = sum(1 for x in alert_hits if est_end_s - 180 <= x[0] <= est_end_s - 5)
        if start_times:
            # 20th percentile captures the onset of the segue/ad rather than mid-ad reactions
            idx = max(0, int(len(start_times) * 0.20))
            est_start_s = round(start_times[idx], 1)

    # Fallback: dense alert burst without explicit jump coordinates
    best_burst_cnt = 0
    burst_start: Optional[float] = None
    if alert_hits:
        atimes = [x[0] for x in alert_hits]
        j = 0
        for i in range(len(atimes)):
            while j < len(atimes) and atimes[j] - atimes[i] <= 35.0:
                j += 1
            if (j - i) > best_burst_cnt:
                best_burst_cnt = j - i
                burst_start = round(atimes[i], 1)

    if est_start_s is None and best_burst_cnt >= 3:
        est_start_s = burst_start

    # Compute signal grade & confidence
    if cluster_cnt >= 3 or (cluster_cnt >= 2 and supporting_alerts >= 3) or (best_score >= 2.5):
        grade = "STRONG_CONSENSUS"
        conf = min(0.99, 0.72 + 0.05 * cluster_cnt + 0.02 * min(10, supporting_alerts))
    elif (cluster_cnt >= 1 and supporting_alerts >= 2) or best_burst_cnt >= 4:
        grade = "MODERATE_ALERT"
        conf = min(0.75, 0.40 + 0.08 * cluster_cnt + 0.04 * min(8, best_burst_cnt))
    elif cluster_cnt >= 1 or best_burst_cnt >= 2:
        grade = "WEAK_SIGNAL"
        conf = 0.22
    else:
        grade = "NONE"
        conf = 0.0

    # Keep compact redacted sample of top 25 evidence danmaku (no user hashes)
    ev_rows: List[Dict[str, Any]] = []
    seen_ev = set()
    for t, tgt, mth, txt in best_cluster[:15]:
        k = (round(t, 1), txt[:40])
        if k not in seen_ev:
            seen_ev.add(k)
            ev_rows.append({"t": round(t, 1), "tgt": round(tgt, 1), "kind": mth, "text": txt[:60]})
    for t, txt in alert_hits[:15]:
        k = (round(t, 1), txt[:40])
        if k not in seen_ev:
            seen_ev.add(k)
            ev_rows.append({"t": round(t, 1), "kind": "alert", "text": txt[:60]})

    return {
        "dm_total": len(dms),
        "dm_alert_cnt": len(alert_hits),
        "dm_airborne_cnt": len(targets),
        "dm_cluster_cnt": cluster_cnt,
        "dm_burst_cnt": best_burst_cnt,
        "dm_est_start_s": est_start_s,
        "dm_est_end_s": est_end_s,
        "dm_confidence": round(conf, 4),
        "dm_signal_grade": grade,
        "dm_evidence": ev_rows[:25],
    }
