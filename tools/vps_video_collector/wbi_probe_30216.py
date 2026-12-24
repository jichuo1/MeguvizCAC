#!/usr/bin/env python3
"""60-Second Anonymous WBI DASH `30216` Audio-Only Live Probe (GO-2 Pre-Flight Gate).

Pure stdlib Python 3. Tests whether a VPS node can fetch anonymous Bilibili DASH `30216`
audio-only streams (`<= 140 kbps`, ZERO `platform=html5` / `durl` combined MP4 fallback!)
using dynamic WBI signing (`/x/web-interface/nav`) + `buvid3/buvid4` (`/x/frontend/finger/spi`
injected directly into `CookieJar` so warmed `b_nut` cookies are preserved!) and preferring
`upos-*` CDN hosts over `mcdn`.
"""
from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


class WbiBiliClient:
    def __init__(self) -> None:
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.mixin_key: str = ""
        self.buvid3: str = ""
        self.buvid4: str = ""

    def _set_bili_cookie(self, name: str, value: str) -> None:
        if not value:
            return
        ck = http.cookiejar.Cookie(
            version=0,
            name=name,
            value=value,
            port=None,
            port_specified=False,
            domain=".bilibili.com",
            domain_specified=True,
            domain_initial_dot=True,
            path="/",
            path_specified=True,
            secure=False,
            expires=None,
            discard=True,
            comment=None,
            comment_url=None,
            rest={},
            rfc2109=False,
        )
        self.cj.set_cookie(ck)

    def _req(
        self,
        url: str,
        referer: str = "https://www.bilibili.com/",
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: int = 12,
    ) -> bytes:
        hdrs = {
            "User-Agent": UA,
            "Referer": referer,
            "Origin": "https://www.bilibili.com",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(url, headers=hdrs)
        with self.opener.open(req, timeout=timeout) as resp:
            return resp.read()

    def _req_capped(
        self,
        url: str,
        max_bytes: int,
        referer: str = "https://www.bilibili.com/",
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: int = 45,
    ) -> Tuple[Optional[bytes], bool]:
        """Stream-read up to `max_bytes + 1`; returns `(None, True)` immediately on oversize without buffering."""
        hdrs = {
            "User-Agent": UA,
            "Referer": referer,
            "Origin": "https://www.bilibili.com",
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(url, headers=hdrs)
        with self.opener.open(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                try:
                    if int(cl) > max_bytes:
                        return None, True
                except ValueError:
                    pass
            buf = bytearray()
            while True:
                chunk = resp.read(min(131072, max_bytes + 1 - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    return None, True
            return bytes(buf), False

    def _req_dash_range_capped(
        self,
        url: str,
        max_bytes: int,
        referer: str = "https://www.bilibili.com/",
        chunk_bytes: int = 16 * 1024 * 1024,
        timeout: int = 30,
    ) -> Tuple[Optional[bytes], bool]:
        """Fetch Bilibili DASH `.m4s` via bounded `Range: bytes=pos-end` chunks (required by both akamaized & upos CDNs).

        Immediately aborts and returns `(None, True)` on chunk 0 if `Content-Range` total length exceeds `max_bytes`.
        Falls back cleanly if a server ignores `Range` and returns a complete HTTP 200 body.
        """
        buf = bytearray()
        pos = 0
        total: Optional[int] = None
        while total is None or pos < total:
            end = min(total - 1, pos + chunk_bytes - 1) if total is not None else (pos + chunk_bytes - 1)
            hdrs = {
                "User-Agent": UA,
                "Referer": referer,
                "Origin": "https://www.bilibili.com",
                "Accept": "*/*",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                "Range": f"bytes={pos}-{end}",
            }
            req = urllib.request.Request(url, headers=hdrs)
            with self.opener.open(req, timeout=timeout) as resp:
                cr = resp.headers.get("Content-Range") or ""
                m = re.search(r"bytes\s+(\d+)-(\d+)/(\d+)", cr)
                if m:
                    total = int(m.group(3))
                    if total > max_bytes:
                        return None, True
                elif pos == 0:
                    cl = resp.headers.get("Content-Length")
                    if cl is not None:
                        try:
                            if int(cl) > max_bytes:
                                return None, True
                        except ValueError:
                            pass
                got = 0
                while True:
                    part = resp.read(min(131072, max_bytes + 1 - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
                    got += len(part)
                    if len(buf) > max_bytes:
                        return None, True
                pos += got
                if got == 0 or total is None:
                    break
        return bytes(buf), False

    def warm(self) -> None:
        # 1. Warm main page cookie (`b_nut`, etc.)
        try:
            self._req("https://www.bilibili.com/", timeout=10)
        except Exception:
            pass
        # 2. Fetch buvid3 / buvid4 and inject into CookieJar (preserves all other CookieJar cookies!)
        try:
            spi = json.loads(self._req("https://api.bilibili.com/x/frontend/finger/spi", timeout=10).decode("utf-8"))
            if int(spi.get("code", -1)) == 0:
                d = spi.get("data") or {}
                self.buvid3 = str(d.get("b_3") or "")
                self.buvid4 = str(d.get("b_4") or "")
                self._set_bili_cookie("buvid3", self.buvid3)
                self._set_bili_cookie("buvid4", self.buvid4)
        except Exception:
            pass
        # 3. Fetch WBI img_key & sub_key
        nav = json.loads(self._req("https://api.bilibili.com/x/web-interface/nav", timeout=10).decode("utf-8"))
        wbi = (nav.get("data") or {}).get("wbi_img") or {}
        img_key = str(wbi.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
        sub_key = str(wbi.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]
        orig = img_key + sub_key
        assert len(orig) >= 64, f"WBI key fetch failed: len={len(orig)}"
        self.mixin_key = "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]

    def sign_wbi(self, params: Dict[str, Any]) -> str:
        p = {k: "".join(c for c in str(v) if c not in "!'()*") for k, v in params.items()}
        p["wts"] = str(int(time.time()))
        query = urllib.parse.urlencode(sorted(p.items()))
        w_rid = hashlib.md5((query + self.mixin_key).encode("utf-8")).hexdigest()
        return f"{query}&w_rid={w_rid}"

    def fetch_dash_audio_30216(self, bvid: str, cid: int, max_kbps: int = 140) -> Dict[str, Any]:
        qs = self.sign_wbi({"bvid": bvid, "cid": cid, "fnval": 16, "fnver": 0, "fourk": 0, "qn": 32})
        url = f"https://api.bilibili.com/x/player/wbi/playurl?{qs}"
        ref = f"https://www.bilibili.com/video/{bvid}/"
        try:
            raw = self._req(url, referer=ref, timeout=12)
            obj = json.loads(raw.decode("utf-8"))
        except Exception as e:
            return {"ok": False, "err": f"playurl_req_err:{type(e).__name__}:{e}"}
        if int(obj.get("code", -1)) != 0:
            return {"ok": False, "err": f"api_code={obj.get('code')} msg={obj.get('message')}"}
        dash = (obj.get("data") or {}).get("dash") or {}
        audios = dash.get("audio") or []
        if not audios:
            return {"ok": False, "err": "no_dash_audio"}

        audios_sorted = sorted(
            audios, key=lambda a: (0 if int(a.get("id") or 0) == 30216 else 1, int(a.get("bandwidth") or 9999999))
        )
        pick = audios_sorted[0]
        bw_kbps = round(int(pick.get("bandwidth") or 0) / 1000.0, 1)
        if bw_kbps > max_kbps:
            return {"ok": False, "err": f"bw_exceeded:{bw_kbps}kbps", "audio_id": pick.get("id")}

        urls: List[str] = []
        for k in ("baseUrl", "base_url"):
            if pick.get(k):
                urls.append(str(pick[k]))
        for k in ("backupUrl", "backup_url"):
            for u in (pick.get(k) or []):
                if u:
                    urls.append(str(u))

        def _url_rank(u: str) -> Tuple[int, int]:
            host = urllib.parse.urlparse(u).netloc.lower()
            is_mcdn = 1 if ("mcdn" in host or "szbdyd" in host or "bilivideo.cn" in host) else 0
            is_upos = 0 if "upos-" in host else 1
            return (is_mcdn, is_upos)

        urls = sorted(dict.fromkeys(urls), key=_url_rank)
        last_err = ""
        for u in urls[:4]:
            host = urllib.parse.urlparse(u).netloc
            try:
                t0 = time.perf_counter()
                chunk = self._req(u, referer=ref, extra_headers={"Range": "bytes=0-65535"}, timeout=10)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if len(chunk) >= 4096 and (b"ftyp" in chunk[:64] or b"moof" in chunk[:512] or b"sidx" in chunk[:512]):
                    return {
                        "ok": True,
                        "audio_id": int(pick.get("id") or 0),
                        "bw_kbps": bw_kbps,
                        "host": host,
                        "probe_bytes": len(chunk),
                        "latency_ms": dt_ms,
                    }
                last_err = f"bad_magic_or_len({len(chunk)})@{host}"
            except Exception as e:
                last_err = f"{type(e).__name__}:{e}@{host}"
        return {"ok": False, "err": last_err or "all_urls_failed", "audio_id": int(pick.get("id") or 0), "bw_kbps": bw_kbps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-json", required=True, help="JSON list of [bvid, cid] pairs")
    ap.add_argument("--delay", type=float, default=0.5)
    args = ap.parse_args()
    pairs = json.loads(args.pairs_json)
    cli = WbiBiliClient()
    cli.warm()
    ok_n = 0
    results = []
    for bvid, cid in pairs:
        try:
            res = cli.fetch_dash_audio_30216(bvid, int(cid))
        except Exception as e:
            res = {"ok": False, "err": f"exc:{type(e).__name__}:{e}"}
        res["bvid"] = bvid
        if res.get("ok"):
            ok_n += 1
        results.append(res)
        time.sleep(args.delay)
    out = {
        "n_tested": len(pairs),
        "n_ok": ok_n,
        "yield_pct": round(100.0 * ok_n / max(1, len(pairs)), 1),
        "sample_ok": [r for r in results if r.get("ok")][:3],
        "sample_fail": [r for r in results if not r.get("ok")][:5],
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
