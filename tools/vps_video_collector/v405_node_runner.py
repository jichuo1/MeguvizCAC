#!/usr/bin/env python3
"""Automated MeguvizCAC v4.0.5 Targeted Wave-1 Chained Orchestrator (sv-cn2, sv, la, gc; sv-isp3t EXCLUDED!).

Lifecycle per node (crash-safe & idempotent):
  Phase 1: Run Stage-1 `worker.py` against `http://127.0.0.1:18899` until Hub reports `pending==0`
           AND `leased==0` for 2 consecutive 30s checks, then cleanly stop `worker.py`.
  Phase 2: On hub (`--is-hub`, sv-cn2): invoke `build_v405_wave1_manifests.py` (writes `READY.flag`).
           On remote workers (`sv`, `la`, `gc`): poll authenticated `GET /v405-manifest/v405_manifest_<host>.json`
           over the existing loopback SSH tunnel until ready.
  Phase 3: Execute `media_worker.py` into `/opt/meguviz_collector/v405_shards` respecting safe disk `--max-gb`.
           On exit 0, write `V405_WAVE1_DONE.flag` and exit cleanly!
"""
from __future__ import annotations

import argparse
import json
import platform
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent


def _log(vps: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}][v405:{vps}] {msg}", flush=True)


def _hub_get(hub_url: str, token: str, path: str, timeout: int = 15) -> tuple[int, bytes]:
    req = urllib.request.Request(
        f"{hub_url.rstrip('/')}{path}",
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v4.0.5 Targeted Wave-1 Chained Node Runner")
    ap.add_argument("--vps-name", type=str, required=True, choices=["sv-cn2", "sv", "la", "gc"])
    ap.add_argument("--hub-url", type=str, default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", type=Path, default=Path("/opt/meguviz-video-collector/hub.token"))
    ap.add_argument("--max-gb", type=float, required=True)
    ap.add_argument("--shard-mb", type=int, default=384)
    ap.add_argument("--delay-sec", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--stage1-delay-sec", type=float, default=1.3)
    ap.add_argument("--is-hub", action="store_true")
    args = ap.parse_args()

    if "isp3t" in platform.node().lower():
        raise SystemExit("FORBIDDEN HOST: sv-isp3t is permanently excluded from data collection!")

    out_dir = Path("/opt/meguviz_collector/v405_shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / "V405_WAVE1_DONE.flag"
    if done_flag.is_file():
        _log(args.vps_name, f"Already complete ({done_flag} exists); exiting 0.")
        return

    token = args.token_file.read_text(encoding="utf-8").strip()
    manifest_local = Path(f"/opt/meguviz_collector/v405_manifest_{args.vps_name}.json")
    active_child: Optional[subprocess.Popen] = None
    stop_requested = False

    def _on_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        _log(args.vps_name, f"Received signal {signum}; terminating child cleanly...")
        if active_child is not None and active_child.poll() is None:
            active_child.terminate()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    # Phase 1: Stage-1 metadata crawling until queue drains (skip if manifest already fetched!)
    if not manifest_local.is_file():
        _log(args.vps_name, f"Phase 1: starting Stage-1 worker.py (delay={args.stage1_delay_sec}s)...")
        worker_cmd = [
            sys.executable, str(SCRIPT_DIR / "worker.py"),
            "--worker-id", f"worker-{args.vps_name}",
            "--hub-url", args.hub_url,
            "--token-file", str(args.token_file),
            "--batch-size", "12",
            "--delay-sec", str(args.stage1_delay_sec),
        ]
        active_child = subprocess.Popen(worker_cmd)
        empty_streak = 0
        poll_i = 0
        try:
            while not stop_requested:
                if active_child.poll() is not None:
                    _log(args.vps_name, f"worker.py exited (rc={active_child.returncode}); restarting in 10s...")
                    time.sleep(10)
                    if stop_requested:
                        break
                    active_child = subprocess.Popen(worker_cmd)
                try:
                    code, body = _hub_get(args.hub_url, token, "/status", timeout=15)
                    if code == 200:
                        st = json.loads(body.decode("utf-8"))
                        by_st = st.get("by_status") or {}
                        pend = int(st.get("actionable_pending", by_st.get("pending", 0)))
                        leased = int(by_st.get("leased", 0))
                        done_n = int(by_st.get("done", 0))
                        if poll_i % 6 == 0:
                            _log(args.vps_name, f"Stage-1 hub status: pending={pend} leased={leased} done={done_n}")
                        if pend == 0 and leased == 0:
                            empty_streak += 1
                            if empty_streak >= 2:
                                _log(args.vps_name, "Stage-1 drained (2 consecutive checks)! Stopping worker.py...")
                                break
                        else:
                            empty_streak = 0
                except Exception as exc:
                    _log(args.vps_name, f"Hub /status error: {exc}; retrying...")
                poll_i += 1
                time.sleep(30)
        finally:
            if active_child is not None and active_child.poll() is None:
                active_child.terminate()
                try:
                    active_child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    active_child.kill()
            active_child = None
        if stop_requested:
            return

    # Phase 2: Build (on sv-cn2) or fetch (on sv/la/gc) strictly 0/0/0 leak-free v4.0.5 manifest
    if not manifest_local.is_file():
        if args.is_hub:
            _log(args.vps_name, "Phase 2 (hub): running build_v405_wave1_manifests.py ...")
            r = subprocess.run([sys.executable, str(SCRIPT_DIR / "build_v405_wave1_manifests.py")], check=False)
            if r.returncode != 0:
                raise SystemExit(f"build_v405_wave1_manifests.py failed with rc={r.returncode}")
            src_m = Path(f"/srv/meguviz-video-collector/curated_splits_v405/v405_manifest_{args.vps_name}.json")
            raw_m = src_m.read_bytes()
            arr_m = json.loads(raw_m.decode("utf-8"))
            if not isinstance(arr_m, list) or not arr_m:
                raise SystemExit(f"Hub manifest {src_m} is empty or invalid!")
            tmp_m = manifest_local.with_suffix(".json.tmp")
            tmp_m.write_bytes(raw_m)
            tmp_m.replace(manifest_local)
            _log(args.vps_name, f"Copied hub manifest atomically ({len(arr_m)} videos, {len(raw_m)//1024} KB)")
        else:
            _log(args.vps_name, "Phase 2 (worker): polling /v405-manifest/ until sv-cn2 READY.flag...")
            mpath = f"/v405-manifest/v405_manifest_{args.vps_name}.json"
            fetch_i = 0
            while not stop_requested:
                try:
                    code, body = _hub_get(args.hub_url, token, mpath, timeout=30)
                    if code == 200 and body:
                        arr = json.loads(body.decode("utf-8"))
                        if isinstance(arr, list) and arr:
                            tmp = manifest_local.with_suffix(".json.tmp")
                            tmp.write_bytes(body)
                            tmp.replace(manifest_local)
                            _log(args.vps_name, f"Fetched {mpath} ({len(arr)} videos, {len(body)//1024} KB)")
                            break
                        _log(args.vps_name, f"Fetched empty manifest from {mpath}; waiting 25s...")
                    elif fetch_i % 6 == 0:
                        _log(args.vps_name, f"Waiting for {mpath} (HTTP {code})...")
                except Exception as exc:
                    _log(args.vps_name, f"Manifest fetch error: {exc}; waiting 25s...")
                fetch_i += 1
                time.sleep(25)
            if stop_requested:
                return

    # Phase 3: Stage-2 media pull
    _log(args.vps_name, f"Phase 3: launching media_worker.py -> {out_dir} (max_gb={args.max_gb})...")
    media_cmd = [
        sys.executable, str(SCRIPT_DIR / "media_worker.py"),
        "--manifest", str(manifest_local),
        "--out-dir", str(out_dir),
        "--vps-name", f"v405_{args.vps_name}",
        "--max-gb", str(args.max_gb),
        "--shard-mb", str(args.shard_mb),
        "--delay-sec", str(args.delay_sec),
        "--concurrency", str(args.concurrency),
    ]
    active_child = subprocess.Popen(media_cmd)
    rc = active_child.wait()
    active_child = None
    if rc != 0:
        raise SystemExit(f"v405 media_worker exited with rc={rc}")

    done_flag.write_text(
        json.dumps({"vps": args.vps_name, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
        encoding="utf-8",
    )
    _log(args.vps_name, "v4.0.5 Wave-1 complete! Wrote V405_WAVE1_DONE.flag and exiting 0.")


if __name__ == "__main__":
    main()
