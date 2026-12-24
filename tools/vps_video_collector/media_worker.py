#!/usr/bin/env python3
"""Stage-2 Distributed Selective Media Fetcher (`30216` DASH AAC + Full `480x270` `videoshot` WebDataset `.tar` Shards).

Pure stdlib Python 3 (runs identically on `sv-cn2`, `sv`, `la`, `gc`; `sv-isp3t` STRICTLY EXCLUDED).
Hardened Crash-Safe & Anti-Corruption Design:
  - Atomic shard commit: `done_bvids.txt` is flushed+fsynced ONLY AFTER `tf.close()` + `fsync` + `cur_tmp.rename(final_p)`!
  - Monotonic shard indexing: `max(existing_indices) + 1` + `assert not final_p.exists()` (NEVER overwrites prior shards!).
  - Strict disk headroom guard (`>= 2 GiB` OS free space) + corrupt-tar protection (tar write failure aborts cleanly without promoting `.tar.tmp`!).
  - Streaming 64 MiB audio cap (`break` on oversize, zero 4x redundant downloads!) + MP4/M4S magic check + JPEG magic check + per-sheet retry!
  - Bilibili JSON risk-control code detection (`-352`, `-412`, `-509`, `-799`, `-403`) -> backoff + guarded re-warm!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import platform
import random
import re
import shutil
import signal
import tarfile
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from wbi_probe_30216 import WbiBiliClient

RISK_API_CODES = {-352, -412, -509, -799, -403}
MIN_OS_FREE_BYTES = 2 * (1024 ** 3)  # 2 GiB mandatory OS headroom!


def _is_valid_mp4_m4s(data: bytes) -> bool:
    return len(data) >= 4096 and (b"ftyp" in data[:64] or b"moof" in data[:512] or b"sidx" in data[:512])


def _is_valid_jpeg(data: bytes) -> bool:
    return len(data) >= 128 and data[:2] == b"\xff\xd8"


def fetch_full_videoshot(cli: WbiBiliClient, bvid: str, cid: int) -> Tuple[Dict[str, Any], List[Tuple[str, bytes]], int]:
    """Fetch full videoshot metadata & all 480x270 JPEG sheets with magic validation & per-sheet retry."""
    ref = f"https://www.bilibili.com/video/{bvid}/"
    url = f"https://api.bilibili.com/x/player/videoshot?bvid={bvid}&cid={cid}&index=1"
    raw = cli._req(url, referer=ref, timeout=12)
    obj = json.loads(raw.decode("utf-8"))
    code = int(obj.get("code", -1))
    if code != 0 or not isinstance(obj.get("data"), dict):
        return {}, [], code
    d = obj["data"]
    imgs = list(d.get("image") or [])
    idxs = list(d.get("index") or [])
    x_len = max(1, int(d.get("img_x_len") or 10))
    y_len = max(1, int(d.get("img_y_len") or 10))
    if not imgs or not idxs:
        return {}, [], 0
    # Clamp index length to actual grid capacity so out-of-bounds cell indices never occur!
    max_cells = len(imgs) * x_len * y_len
    if len(idxs) > max_cells:
        idxs = idxs[:max_cells]
    meta = {
        "img_x_len": x_len,
        "img_y_len": y_len,
        "img_x_size": int(d.get("img_x_size") or 480),
        "img_y_size": int(d.get("img_y_size") or 270),
        "index": idxs,
        "n_sheets": len(imgs),
    }
    sheets: List[Tuple[str, bytes]] = []
    for i, u in enumerate(imgs):
        full_u = ("https:" + u) if str(u).startswith("//") else str(u)
        data: Optional[bytes] = None
        for attempt in range(2):
            try:
                cand = cli._req(full_u, referer=ref, timeout=15)
                if _is_valid_jpeg(cand):
                    data = cand
                    break
            except Exception:
                pass
            if attempt == 0:
                time.sleep(0.5)
        if data is None:
            return {}, [], 0
        sheets.append((f"{bvid}.vshot_{i:03d}.jpg", data))
    return meta, sheets, 0


def fetch_full_audio_30216(
    cli: WbiBiliClient,
    bvid: str,
    cid: int,
    max_kbps: int = 140,
    max_bytes: int = 64 * 1024 * 1024,
) -> Tuple[Optional[bytes], Dict[str, Any]]:
    qs = cli.sign_wbi({"bvid": bvid, "cid": cid, "fnval": 16, "fnver": 0, "fourk": 0, "qn": 32})
    url = f"https://api.bilibili.com/x/player/wbi/playurl?{qs}"
    ref = f"https://www.bilibili.com/video/{bvid}/"
    obj = json.loads(cli._req(url, referer=ref, timeout=12).decode("utf-8"))
    code = int(obj.get("code", -1))
    if code != 0:
        return None, {"err": f"playurl_code={code}", "api_code": code}
    audios = ((obj.get("data") or {}).get("dash") or {}).get("audio") or []
    if not audios:
        return None, {"err": "no_dash_audio", "api_code": 0}

    audios_sorted = sorted(
        audios, key=lambda a: (0 if int(a.get("id") or 0) == 30216 else 1, int(a.get("bandwidth") or 9999999))
    )
    pick = audios_sorted[0]
    bw_kbps = round(int(pick.get("bandwidth") or 0) / 1000.0, 1)
    if bw_kbps > max_kbps:
        return None, {"err": f"bw_exceeded:{bw_kbps}kbps", "api_code": 0}

    urls: List[str] = []
    for k in ("baseUrl", "base_url"):
        if pick.get(k):
            urls.append(str(pick[k]))
    for k in ("backupUrl", "backup_url"):
        for u in (pick.get(k) or []):
            if u:
                urls.append(str(u))

    def _rank(u: str) -> Tuple[int, int, int]:
        h = urllib.parse.urlparse(u).netloc.lower()
        is_mcdn = 1 if ("mcdn" in h or "szbdyd" in h or "bilivideo.cn" in h) else 0
        is_akam = 0 if ("akamaized.net" in h or "mirrorakam" in h) else 1
        is_upos = 0 if "upos-" in h else 1
        return (is_mcdn, is_akam, is_upos)

    urls = sorted(dict.fromkeys(urls), key=_rank)
    last_err = ""
    for u in urls[:4]:
        host = urllib.parse.urlparse(u).netloc
        try:
            data, oversized = cli._req_dash_range_capped(u, max_bytes=max_bytes, referer=ref, timeout=25)
            if oversized:
                return None, {"err": f"oversize>{max_bytes}B@{host}", "api_code": 0}
            if data is not None and _is_valid_mp4_m4s(data):
                return data, {"audio_id": int(pick.get("id") or 0), "bw_kbps": bw_kbps, "host": host, "bytes": len(data)}
            last_err = f"bad_magic_or_len({0 if data is None else len(data)})@{host}"
        except Exception as e:
            last_err = f"{type(e).__name__}:{e}@{host}"
    return None, {"err": last_err or "all_cdn_failed", "api_code": 0}


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mtime = int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def next_shard_index(out_dir: Path, vps_name: str) -> int:
    """Monotonically allocate next shard index (`max(existing) + 1`) so moved/pruned shards NEVER collide!"""
    pat = re.compile(rf"^{re.escape(vps_name)}_shard_(\d+)\.tar$")
    max_idx = -1
    for p in out_dir.glob(f"{vps_name}_shard_*.tar"):
        m = pat.match(p.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def commit_shard_atomically(
    tf: tarfile.TarFile,
    cur_tmp: Path,
    final_p: Path,
    pending_done: List[str],
    done_file: Path,
) -> int:
    """Close & fsync tar, atomically rename `.tar.tmp -> .tar`, THEN append+fsync `pending_done` to `done_bvids.txt`!"""
    tf.close()
    if final_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing shard: {final_p}")
    with open(cur_tmp, "rb+") as fh:
        fh.flush()
        os.fsync(fh.fileno())
    cur_tmp.rename(final_p)
    sz = final_p.stat().st_size
    if pending_done:
        with done_file.open("a", encoding="utf-8") as df:
            for bv in pending_done:
                df.write(bv + "\n")
            df.flush()
            os.fsync(df.fileno())
    return sz


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 WebDataset .tar media fetcher (30216 AAC + 480x270 videoshot)")
    ap.add_argument("--manifest", type=Path, required=True, help="Per-VPS media_manifest_<vps>.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output shard directory")
    ap.add_argument("--vps-name", required=True)
    ap.add_argument("--max-gb", type=float, required=True, help="Hard storage cap in GB (strictly leaves >=2 GiB OS headroom)")
    ap.add_argument("--shard-mb", type=int, default=384, help="Target uncompressed .tar shard size in MB")
    ap.add_argument("--delay-sec", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=2, help="Gentle concurrent network fetch workers (tar writes stay single-threaded)")
    ap.add_argument("--max-videos", type=int, default=0, help="Optional cap for testing (0 = all)")
    args = ap.parse_args()

    if "sv-isp3t" in args.vps_name.strip().lower() or "isp3t" in platform.node().lower():
        raise SystemExit("ABORT: sv-isp3t is permanently excluded from video collection!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_file = args.out_dir / "done_bvids.txt"
    done_set: Set[str] = set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()
    items: List[Dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.max_videos > 0:
        items = items[: args.max_videos]

    shard_idx = next_shard_index(args.out_dir, args.vps_name)
    shards_written = 0
    shard_target_bytes = args.shard_mb * 1024 * 1024
    max_total_bytes = int(args.max_gb * (1024 ** 3))
    used_bytes = sum(p.stat().st_size for p in args.out_dir.glob("*.tar"))

    cur_tmp = args.out_dir / f".{args.vps_name}_shard_{shard_idx:04d}.tar.tmp"
    tf = tarfile.open(str(cur_tmp), "w")
    cur_bytes = 0
    pending_done: List[str] = []
    tar_corrupt = False
    ok_n = fail_n = 0

    stop_ev = threading.Event()

    def _handle_stop(signum: int, _frame: Any) -> None:
        if not stop_ev.is_set():
            print(f"[media-worker:{args.vps_name}] Received signal {signum}; flushing current shard cleanly...", flush=True)
            stop_ev.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    backoff_lock = threading.Lock()
    backoff_until = 0.0
    tl = threading.local()

    def _get_cli() -> WbiBiliClient:
        cli = getattr(tl, "cli", None)
        last_warm = float(getattr(tl, "last_warm", 0.0))
        if cli is None:
            cli = WbiBiliClient()
            tl.cli = cli
            last_warm = 0.0
        if time.time() - last_warm > 3600.0:
            try:
                cli.warm()
                tl.last_warm = time.time()
            except Exception as exc:
                print(f"[media-worker:{args.vps_name}] re-warm failed: {type(exc).__name__}:{exc}", flush=True)
        return cli

    def _trigger_backoff(sec: float = 25.0) -> None:
        nonlocal backoff_until
        with backoff_lock:
            backoff_until = max(backoff_until, time.time() + sec)
        tl.last_warm = 0.0

    def _wait_backoff() -> None:
        while not stop_ev.is_set():
            with backoff_lock:
                rem = backoff_until - time.time()
            if rem <= 0:
                break
            time.sleep(min(1.0, rem))

    def _fetch_one(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bytes], Dict[str, Any], Dict[str, Any], List[Tuple[str, bytes]], str]:
        """Pure network fetch (isolated from local tar writes!)."""
        bvid = str(it["video_id"])
        cid = int(it["cid"])
        if stop_ev.is_set():
            return it, None, {}, {}, [], "stopped"
        _wait_backoff()
        if stop_ev.is_set():
            return it, None, {}, {}, [], "stopped"
        cli = _get_cli()
        try:
            aud_bytes, aud_meta = fetch_full_audio_30216(cli, bvid, cid)
            if aud_bytes is None:
                api_code = int(aud_meta.get("api_code") or 0)
                if api_code in RISK_API_CODES:
                    _trigger_backoff(25.0)
                time.sleep(args.delay_sec)
                return it, None, aud_meta, {}, [], str(aud_meta.get("err") or "no_audio")
            vs_meta, sheets, vs_code = fetch_full_videoshot(cli, bvid, cid)
            if not sheets:
                if vs_code in RISK_API_CODES:
                    _trigger_backoff(25.0)
                    return it, None, {}, {}, [], f"vshot_risk_code={vs_code}"
                time.sleep(args.delay_sec)
                return it, None, {}, {}, [], "no_videoshot"
            time.sleep(args.delay_sec * random.uniform(0.8, 1.3))
            return it, aud_bytes, aud_meta, vs_meta, sheets, ""
        except urllib.error.HTTPError as e:
            if e.code in (412, 429):
                _trigger_backoff(25.0)
            return it, None, {}, {}, [], f"HTTPError:{e.code}"
        except Exception as e:
            time.sleep(args.delay_sec)
            return it, None, {}, {}, [], f"{type(e).__name__}:{e}"

    def _rotate_shard() -> None:
        nonlocal tf, cur_tmp, shard_idx, shards_written, cur_bytes, used_bytes, pending_done
        if cur_bytes > 0:
            final_p = args.out_dir / f"{args.vps_name}_shard_{shard_idx:04d}.tar"
            used_bytes += commit_shard_atomically(tf, cur_tmp, final_p, pending_done, done_file)
            pending_done = []
            shard_idx += 1
            shards_written += 1
        else:
            tf.close()
            if cur_tmp.exists():
                cur_tmp.unlink()
        cur_tmp = args.out_dir / f".{args.vps_name}_shard_{shard_idx:04d}.tar.tmp"
        tf = tarfile.open(str(cur_tmp), "w")
        cur_bytes = 0

    def _consume_result(res: Tuple[Dict[str, Any], Optional[bytes], Dict[str, Any], Dict[str, Any], List[Tuple[str, bytes]], str]) -> bool:
        """Write one completed item into `.tar.tmp` on main thread. Returns False when cap/headroom reached."""
        nonlocal ok_n, fail_n, cur_bytes, tar_corrupt
        it, aud_bytes, aud_meta, vs_meta, sheets, err = res
        bvid = str(it["video_id"])
        if err == "stopped":
            return False
        if aud_bytes is None or not sheets:
            fail_n += 1
            if fail_n <= 10 or fail_n % 25 == 0:
                print(f"[media-worker:{args.vps_name}] skip {bvid}: {err}", flush=True)
            return True

        # Check disk limits BEFORE writing!
        if used_bytes + cur_bytes >= max_total_bytes:
            print(f"[media-worker:{args.vps_name}] Reached --max-gb={args.max_gb} GB cap cleanly; stopping.", flush=True)
            stop_ev.set()
            return False
        if shutil.disk_usage(str(args.out_dir)).free < MIN_OS_FREE_BYTES:
            print(f"[media-worker:{args.vps_name}] OS free disk < 2 GiB headroom; stopping cleanly.", flush=True)
            stop_ev.set()
            return False

        # Local tar write (NEVER swallow ENOSPC / corrupt tar!)
        try:
            meta_rec = dict(it)
            meta_rec["audio_meta"] = aud_meta
            meta_rec["vshot_meta"] = vs_meta
            meta_bytes = json.dumps(meta_rec, ensure_ascii=False).encode("utf-8")

            _add_bytes_to_tar(tf, f"{bvid}.meta.json", meta_bytes)
            _add_bytes_to_tar(tf, f"{bvid}.audio.m4s", aud_bytes)
            cur_bytes += len(meta_bytes) + len(aud_bytes)
            for sname, sbytes in sheets:
                _add_bytes_to_tar(tf, sname, sbytes)
                cur_bytes += len(sbytes)
        except OSError as e:
            tar_corrupt = True
            stop_ev.set()
            print(f"[FATAL][media-worker:{args.vps_name}] tar write failed ({e}); discarding corrupt .tar.tmp!", flush=True)
            raise

        pending_done.append(bvid)
        done_set.add(bvid)
        ok_n += 1
        if cur_bytes >= shard_target_bytes:
            _rotate_shard()
        if ok_n % 25 == 0:
            print(
                f"[media-worker:{args.vps_name}] ok={ok_n} fail={fail_n} used_gb={(used_bytes + cur_bytes)/(1024**3):.2f}/{args.max_gb}",
                flush=True,
            )
        return True

    pending_items = [it for it in items if str(it["video_id"]) not in done_set and int(it["cid"]) > 0]
    n_workers = max(1, min(int(args.concurrency), 4))

    try:
        if n_workers == 1:
            for it in pending_items:
                if stop_ev.is_set():
                    break
                if used_bytes + cur_bytes >= max_total_bytes:
                    print(f"[media-worker:{args.vps_name}] Reached --max-gb={args.max_gb} GB cap cleanly; stopping.", flush=True)
                    break
                if shutil.disk_usage(str(args.out_dir)).free < MIN_OS_FREE_BYTES:
                    print(f"[media-worker:{args.vps_name}] OS free disk < 2 GiB headroom; stopping cleanly.", flush=True)
                    break
                if not _consume_result(_fetch_one(it)):
                    break
        else:
            max_in_flight = n_workers * 2
            it_iter = iter(pending_items)
            in_flight: Set[concurrent.futures.Future] = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                # Prime bounded queue (keeps peak RAM <= ~100 MB even on 1GB VPS!)
                while len(in_flight) < max_in_flight and not stop_ev.is_set():
                    if used_bytes + cur_bytes >= max_total_bytes or shutil.disk_usage(str(args.out_dir)).free < MIN_OS_FREE_BYTES:
                        stop_ev.set()
                        break
                    nxt = next(it_iter, None)
                    if nxt is None:
                        break
                    in_flight.add(pool.submit(_fetch_one, nxt))

                while in_flight:
                    done_futs, in_flight = concurrent.futures.wait(
                        in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_futs:
                        keep_going = _consume_result(fut.result())
                        if not keep_going:
                            stop_ev.set()
                    while len(in_flight) < max_in_flight and not stop_ev.is_set():
                        if used_bytes + cur_bytes >= max_total_bytes:
                            print(f"[media-worker:{args.vps_name}] Reached --max-gb={args.max_gb} GB cap cleanly; stopping.", flush=True)
                            stop_ev.set()
                            break
                        if shutil.disk_usage(str(args.out_dir)).free < MIN_OS_FREE_BYTES:
                            print(f"[media-worker:{args.vps_name}] OS free disk < 2 GiB headroom; stopping cleanly.", flush=True)
                            stop_ev.set()
                            break
                        nxt = next(it_iter, None)
                        if nxt is None:
                            break
                        in_flight.add(pool.submit(_fetch_one, nxt))
    finally:
        if tar_corrupt:
            try:
                tf.close()
            except Exception:
                pass
            if cur_tmp.exists():
                cur_tmp.unlink()
        elif cur_bytes > 0:
            final_p = args.out_dir / f"{args.vps_name}_shard_{shard_idx:04d}.tar"
            used_bytes += commit_shard_atomically(tf, cur_tmp, final_p, pending_done, done_file)
            shards_written += 1
        else:
            tf.close()
            if cur_tmp.exists():
                cur_tmp.unlink()

    print(
        json.dumps(
            {
                "vps": args.vps_name,
                "ok": ok_n,
                "fail": fail_n,
                "shards_written": shards_written,
                "next_shard_idx": shard_idx + (1 if (not tar_corrupt and cur_bytes > 0) else 0),
                "used_gb": round(used_bytes / (1024 ** 3), 3),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
