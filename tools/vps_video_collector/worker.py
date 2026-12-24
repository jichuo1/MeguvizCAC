#!/usr/bin/env python3
"""Polite Distributed Bilibili Video Metadata + Danmaku + Videoshot Worker.

Pure Python stdlib (zero pip dependencies), runs across all fleet VPS nodes
via loopback SSH tunnel to sv-cn2:18899.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import platform
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from danmaku_sponsor_parser import analyze_danmaku_sponsor, parse_danmaku_xml

UA_LIST = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]

LINK_PAT = re.compile(r"(?:https?://|b23\.tv|tb\.cn|jd\.com|u\.jd\.com|pinduoduo)", re.I)
DESC_PROMO_PAT = re.compile(
    r"(?:领券|优惠券|下单|同款|到手|满减|旗舰店|百亿补贴|直降|立减|蓝链|tb\.cn|jd\.com|活动价|报暗号|🛒|天猫|京东|淘宝|拼多多|券后|专属价|购买链接|好物|自营|合作|商单|推广)",
    re.I,
)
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


def sys_stats() -> Dict[str, float]:
    st = os.statvfs("/")
    disk_free_gb = round(st.f_bavail * st.f_frsize / (1024**3), 2)
    mem_avail_mb = 0.0
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable:"):
                mem_avail_mb = round(int(line.split()[1]) / 1024.0, 1)
                break
    except Exception:
        pass
    return {"disk_free_gb": disk_free_gb, "mem_avail_mb": mem_avail_mb}


class BiliClient:
    def __init__(self) -> None:
        self.ua = random.choice(UA_LIST)
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.last_warm_ts = 0.0

    def warm_cookies(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self.last_warm_ts) < 2400:
            return
        try:
            req = urllib.request.Request(
                "https://www.bilibili.com/",
                headers={"User-Agent": self.ua, "Accept-Language": "zh-CN,zh;q=0.9"},
            )
            with self.opener.open(req, timeout=10) as r:
                r.read(1024)
            self.last_warm_ts = now
        except Exception:
            pass

    def get_bytes(self, url: str, referer: str = "https://www.bilibili.com/", timeout: int = 12) -> bytes:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.ua,
                "Referer": referer,
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        with self.opener.open(req, timeout=timeout) as r:
            return r.read()

    def get_json(self, url: str, referer: str = "https://www.bilibili.com/", timeout: int = 12) -> Dict[str, Any]:
        raw = self.get_bytes(url, referer=referer, timeout=timeout)
        return json.loads(raw.decode("utf-8", errors="replace"))


class HubClient:
    def __init__(self, hub_url: str, token: str):
        self.hub_url = hub_url.rstrip("/")
        self.token = token

    def post(self, path: str, obj: Dict[str, Any], timeout: int = 20) -> Dict[str, Any]:
        blob = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.hub_url}{path}",
            data=blob,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))


def collect_one_video(bili: BiliClient, item: Dict[str, Any], sub_delay: float = 0.25) -> Dict[str, Any]:
    bvid = item["video_id"]
    ref = f"https://www.bilibili.com/video/{bvid}/"
    bili.warm_cookies()

    # 1. Video metadata (/x/web-interface/view)
    v = bili.get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}", referer=ref)
    code = int(v.get("code", -1))
    if code in (-404, 62002, 62004, 62012, -403):
        return {"video_id": bvid, "status": "gone", "error": f"view_code={code}"}
    if code in (-412, -509, -799):
        raise urllib.error.HTTPError("", 412, f"bili_code={code}", {}, None)
    if code != 0 or not isinstance(v.get("data"), dict):
        return {"video_id": bvid, "status": "retry", "error": f"view_code={code}"}

    vd = v["data"]
    aid = int(vd.get("aid") or 0)
    cid = int(vd.get("cid") or 0)
    up_mid = int((vd.get("owner") or {}).get("mid") or 0)
    title = str(vd.get("title") or "").strip()
    tname = str(vd.get("tname") or "").strip()
    tid = int(vd.get("tid") or 0)
    pubdate = int(vd.get("pubdate") or 0)
    duration = int(vd.get("duration") or 0)
    pages_cnt = len(vd.get("pages") or []) or 1
    stat = vd.get("stat") or {}
    desc = str(vd.get("desc") or "")

    rec: Dict[str, Any] = {
        "video_id": bvid,
        "status": "done",
        "aid": aid,
        "cid": cid,
        "up_mid": up_mid,
        "title": title,
        "tname": tname,
        "tid": tid,
        "pubdate": pubdate,
        "duration": duration,
        "pages_cnt": pages_cnt,
        "view_cnt": int(stat.get("view") or 0),
        "dm_cnt_stat": int(stat.get("danmaku") or 0),
        "reply_cnt": int(stat.get("reply") or 0),
        "like_cnt": int(stat.get("like") or 0),
        "coin_cnt": int(stat.get("coin") or 0),
        "desc_len": len(desc),
        "desc_has_link": 1 if LINK_PAT.search(desc) else 0,
        "desc_has_promo_cue": 1 if DESC_PROMO_PAT.search(desc) else 0,
        "desc_snippet": redact_pii(desc)[:400],
        "vshot_available": 0,
        "vshot_img_cnt": 0,
        "vshot_cell_w": 0,
        "vshot_cell_h": 0,
        "vshot_idx_cnt": 0,
        "vshot_meta": {},
        "live_pinned_promo": 0,
        "live_pinned_snippet": "",
    }

    # 2. Danmaku XML (comment.bilibili.com/{cid}.xml)
    time.sleep(sub_delay * random.uniform(0.8, 1.3))
    dm_res = {
        "dm_total": 0, "dm_alert_cnt": 0, "dm_airborne_cnt": 0,
        "dm_cluster_cnt": 0, "dm_burst_cnt": 0, "dm_est_start_s": None,
        "dm_est_end_s": None, "dm_confidence": 0.0, "dm_signal_grade": "NONE",
        "dm_evidence": [],
    }
    if cid > 0:
        try:
            raw_dm = bili.get_bytes(f"https://comment.bilibili.com/{cid}.xml", referer=ref, timeout=12)
            dms = parse_danmaku_xml(raw_dm)
            dm_res = analyze_danmaku_sponsor(dms, duration)
        except urllib.error.HTTPError as e:
            if e.code in (412, 429):
                raise
        except Exception:
            pass
    rec.update(dm_res)

    # 3. Videoshot storyboard metadata (/x/player/videoshot?bvid=...&index=1)
    time.sleep(sub_delay * random.uniform(0.8, 1.3))
    try:
        vs = bili.get_json(f"https://api.bilibili.com/x/player/videoshot?bvid={bvid}&index=1", referer=ref, timeout=10)
        if int(vs.get("code", -1)) == 0 and isinstance(vs.get("data"), dict):
            vsd = vs["data"]
            imgs = vsd.get("image") or []
            idxs = vsd.get("index") or []
            if imgs:
                rec["vshot_available"] = 1
                rec["vshot_img_cnt"] = len(imgs)
                rec["vshot_cell_w"] = int(vsd.get("img_x_size") or 0)
                rec["vshot_cell_h"] = int(vsd.get("img_y_size") or 0)
                rec["vshot_idx_cnt"] = len(idxs)
                rec["vshot_meta"] = {
                    "x_len": int(vsd.get("img_x_len") or 10),
                    "y_len": int(vsd.get("img_y_len") or 10),
                    "images": list(imgs),
                    "index": list(idxs),
                    "desc_snippet": rec["desc_snippet"],
                }
    except urllib.error.HTTPError as e:
        if e.code in (412, 429):
            raise
    except Exception:
        pass

    # 4. Optional live pinned comment probe ONLY when seed has no pinned-comment info yet
    if int(item.get("seed_has_pinned") or 0) == 0 and aid > 0 and rec["reply_cnt"] > 0:
        time.sleep(sub_delay * random.uniform(0.8, 1.3))
        try:
            rp = bili.get_json(
                f"https://api.bilibili.com/x/v2/reply?type=1&oid={aid}&pn=1&ps=3&sort=2",
                referer=ref, timeout=10,
            )
            if int(rp.get("code", -1)) == 0 and isinstance(rp.get("data"), dict):
                up_top = (rp["data"].get("upper") or {}).get("top")
                if isinstance(up_top, dict):
                    msg = str((up_top.get("content") or {}).get("message") or "").strip()
                    if msg:
                        rec["live_pinned_snippet"] = redact_pii(msg)[:220]
                        if DESC_PROMO_PAT.search(msg):
                            rec["live_pinned_promo"] = 1
        except Exception:
            pass

    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--hub-url", default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--delay-sec", type=float, default=1.2)
    ap.add_argument("--sub-delay-sec", type=float, default=0.22)
    args = ap.parse_args()

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    hostname = platform.node()
    hub = HubClient(args.hub_url, token)
    bili = BiliClient()
    backoff = 15.0

    print(f"[{args.worker_id}] starting worker -> {args.hub_url} (delay={args.delay_sec}s)", flush=True)
    while True:
        try:
            lease = hub.post("/lease", {"worker_id": args.worker_id, "hostname": hostname, "batch_size": args.batch_size})
            items = lease.get("items") or []
        except Exception as e:
            print(f"[{args.worker_id}] hub lease error: {e}; sleep 15s", flush=True)
            time.sleep(15)
            continue

        if not items:
            # Idle heartbeat every 30s
            try:
                st = sys_stats()
                hub.post("/report", {"worker_id": args.worker_id, "hostname": hostname, "results": [], "note": "idle_queue_empty", **st})
            except Exception:
                pass
            time.sleep(30)
            continue

        batch_out: List[Dict[str, Any]] = []
        rate_limited = False
        for it in items:
            try:
                res = collect_one_video(bili, it, sub_delay=args.sub_delay_sec)
                batch_out.append(res)
                backoff = 15.0
            except urllib.error.HTTPError as e:
                if e.code in (412, 429):
                    print(f"[{args.worker_id}] HTTP {e.code} rate limit on {it['video_id']}; backing off {backoff:.0f}s", flush=True)
                    batch_out.append({"video_id": it["video_id"], "status": "retry", "error": f"http_{e.code}"})
                    rate_limited = True
                    break
                batch_out.append({"video_id": it["video_id"], "status": "retry", "error": f"http_{e.code}"})
            except Exception as e:
                batch_out.append({"video_id": it["video_id"], "status": "retry", "error": str(e)[:120]})

            time.sleep(args.delay_sec * random.uniform(0.8, 1.35))

        # Return any unattempted leased items cleanly to pending on rate limit
        if rate_limited and len(batch_out) < len(items):
            done_vids = {r["video_id"] for r in batch_out}
            for it in items:
                if it["video_id"] not in done_vids:
                    batch_out.append({"video_id": it["video_id"], "status": "retry", "error": "batch_aborted_412"})

        try:
            st = sys_stats()
            rep = hub.post("/report", {
                "worker_id": args.worker_id,
                "hostname": hostname,
                "results": batch_out,
                "note": "rate_limited" if rate_limited else "running",
                **st,
            })
            print(f"[{args.worker_id}] reported {len(batch_out)} -> {rep}", flush=True)
        except Exception as e:
            print(f"[{args.worker_id}] hub report error: {e}", flush=True)

        if rate_limited:
            time.sleep(backoff)
            backoff = min(240.0, backoff * 1.8)
            bili.warm_cookies(force=True)


if __name__ == "__main__":
    main()
