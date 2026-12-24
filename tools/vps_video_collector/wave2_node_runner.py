#!/usr/bin/env python3
"""Automated Post-Wave-1 Wave-2 Chained Orchestrator (runs on sv-cn2, sv, la, gc; sv-isp3t EXCLUDED!).

Lifecycle per node (100% crash-safe & idempotent; ZERO per-IP overlap with Wave-1!):
  Phase 1: Wait until local `meguviz-v403-media-worker.service` (Wave-1) is NO LONGER active.
  Phase 2: Run Stage-1 `worker.py` against `http://127.0.0.1:18899` until Hub reports `pending==0`
           AND `leased==0` for 2 consecutive checks (60s quiet confirmation), then cleanly stop `worker.py`.
  Phase 3: On hub (`--is-hub`, sv-cn2): invoke `build_v403_wave2_manifests.py` (writes `READY.flag`).
           On remote workers (`sv`, `la`, `gc`): poll authenticated `GET /wave2-manifest/v403_w2_manifest_<host>.json`
           over the existing loopback SSH tunnel until ready.
  Phase 4: Launch Stage-2 `media_worker.py` into `/opt/meguviz_collector/v403_wave2_shards` with safe `--max-gb`.
           On exit 0, write `WAVE2_DONE.flag` and exit cleanly!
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

SCRIPT_DIR = Path("/opt/meguviz-video-collector")


def _log(tag: str, msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    print(f"[{ts}Z][wave2-chain:{tag}] {msg}", flush=True)


def _is_service_active(unit: str) -> bool:
    r = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True)
    return r.stdout.strip() == "active"


def _hub_get(hub_url: str, token: str, path: str, timeout: int = 20) -> tuple[int, bytes]:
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
    ap = argparse.ArgumentParser(description="Post-Wave-1 automated Wave-2 Stage-1 -> Stage-2 runner")
    ap.add_argument("--vps-name", required=True, choices=["sv-cn2", "sv", "la", "gc"])
    ap.add_argument("--hub-url", default="http://127.0.0.1:18899")
    ap.add_argument("--token-file", type=Path, required=True)
    ap.add_argument("--max-gb", type=float, required=True)
    ap.add_argument("--shard-mb", type=int, default=384)
    ap.add_argument("--delay-sec", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--stage1-delay-sec", type=float, default=1.3)
    ap.add_argument("--is-hub", action="store_true")
    args = ap.parse_args()

    if "sv-isp3t" in args.vps_name.lower() or "isp3t" in platform.node().lower():
        raise SystemExit("ABORT: sv-isp3t is permanently excluded!")

    out_dir = Path("/opt/meguviz_collector/v403_wave2_shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / "WAVE2_DONE.flag"
    if done_flag.is_file():
        _log(args.vps_name, f"{done_flag} already exists; Wave-2 complete, exiting 0.")
        return

    stop_requested = False
    active_child: Optional[subprocess.Popen] = None

    def _on_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        _log(args.vps_name, f"Received signal {signum}; forwarding SIGTERM to child...")
        if active_child is not None and active_child.poll() is None:
            try:
                active_child.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    token = args.token_file.read_text(encoding="utf-8").strip()

    # Phase 1: Wait strictly until local Wave-1 media worker exits (ZERO per-IP rate-limit overlap!)
    _log(args.vps_name, "Phase 1: Checking local Wave-1 service (meguviz-v403-media-worker.service)...")
    waited_log = 0
    while not stop_requested and _is_service_active("meguviz-v403-media-worker.service"):
        if waited_log % 15 == 0:
            _log(args.vps_name, "Wave-1 still active on this node; sleeping until Wave-1 completes...")
        waited_log += 1
        time.sleep(20)
    if stop_requested:
        return
    _log(args.vps_name, "Phase 1 complete: Wave-1 is inactive on this node.")

    # Phase 2: Run Stage-1 metadata worker until Hub queue drains (`pending == 0` AND `leased == 0` x2)
    manifest_local = Path(f"/opt/meguviz_collector/v403_w2_manifest_{args.vps_name}.json")
    if not manifest_local.is_file():
        _log(args.vps_name, "Phase 2: Checking Hub queue & launching Stage-1 worker.py until drained...")
        worker_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "worker.py"),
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
                    _log(args.vps_name, f"worker.py exited early (rc={active_child.returncode}); restarting in 10s...")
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
                            _log(args.vps_name, f"Hub queue empty check {empty_streak}/2")
                            if empty_streak >= 2:
                                break
                        else:
                            empty_streak = 0
                    else:
                        _log(args.vps_name, f"Hub /status HTTP {code}; retrying...")
                except Exception as exc:
                    _log(args.vps_name, f"Hub /status error: {exc}; retrying...")

                poll_i += 1
                time.sleep(30)
        finally:
            if active_child is not None and active_child.poll() is None:
                _log(args.vps_name, "Stopping Stage-1 worker.py cleanly...")
                active_child.terminate()
                try:
                    active_child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    active_child.kill()
                    active_child.wait(timeout=10)
            active_child = None

        if stop_requested:
            return
        _log(args.vps_name, "Phase 2 complete: Stage-1 metadata queue fully drained.")

    # Phase 3: Build (on sv-cn2) or fetch (on sv/la/gc) Wave-2 manifest
    if not manifest_local.is_file():
        if args.is_hub:
            _log(args.vps_name, "Phase 3 (Hub): Running build_v403_wave2_manifests.py...")
            r = subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "build_v403_wave2_manifests.py")],
                check=False,
            )
            if r.returncode != 0:
                raise SystemExit(f"build_v403_wave2_manifests.py failed with rc={r.returncode}")
            src_mf = Path(f"/srv/meguviz-video-collector/curated_splits_v403_wave2/v403_w2_manifest_{args.vps_name}.json")
            manifest_local.write_bytes(src_mf.read_bytes())
        else:
            _log(args.vps_name, f"Phase 3 (Worker): Polling Hub for v403_w2_manifest_{args.vps_name}.json...")
            poll_j = 0
            while not stop_requested:
                try:
                    code, body = _hub_get(args.hub_url, token, f"/wave2-manifest/v403_w2_manifest_{args.vps_name}.json", timeout=30)
                    if code == 200 and len(body) > 2:
                        arr = json.loads(body.decode("utf-8"))
                        tmp_mf = manifest_local.with_suffix(".json.tmp")
                        tmp_mf.write_bytes(body)
                        tmp_mf.replace(manifest_local)
                        _log(args.vps_name, f"Fetched Wave-2 manifest ({len(arr)} videos, {len(body)//1024} KB).")
                        break
                    if poll_j % 6 == 0:
                        _log(args.vps_name, f"Wave-2 manifest not ready yet (HTTP {code}); waiting 25s...")
                except Exception as exc:
                    _log(args.vps_name, f"Manifest fetch error: {exc}; waiting 25s...")
                poll_j += 1
                time.sleep(25)
            if stop_requested:
                return

    # Phase 4: Launch Stage-2 Wave-2 media_worker.py into /opt/meguviz_collector/v403_wave2_shards
    _log(args.vps_name, f"Phase 4: Launching Stage-2 Wave-2 media_worker.py (max_gb={args.max_gb})...")
    media_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "media_worker.py"),
        "--manifest", str(manifest_local),
        "--out-dir", str(out_dir),
        "--vps-name", f"v403w2_{args.vps_name}",
        "--max-gb", str(args.max_gb),
        "--shard-mb", str(args.shard_mb),
        "--delay-sec", str(args.delay_sec),
        "--concurrency", str(args.concurrency),
    ]
    active_child = subprocess.Popen(media_cmd)
    rc = active_child.wait()
    active_child = None
    if rc != 0:
        raise SystemExit(f"Wave-2 media_worker exited with rc={rc}")

    done_flag.write_text(json.dumps({"vps": args.vps_name, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")
    _log(args.vps_name, "Wave-2 complete! Wrote WAVE2_DONE.flag and exiting 0.")


if __name__ == "__main__":
    main()
