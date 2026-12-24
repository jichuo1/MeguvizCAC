#!/usr/bin/env python3
"""Deploy & launch MeguvizCAC v4.0.5 Targeted BSB-207k Collector across 4 non-sv-isp3t VPSes.

Strictly excludes `sv-isp3t` via hard assertion.
Steps:
  1. Push updated `hub.py`, `enqueue_v405_targeted_seeds.py`, `build_v405_wave1_manifests.py`,
     and `v405_node_runner.py` to `/opt/meguviz-video-collector/` on sv-cn2, sv, la, gc.
  2. Start `meguviz-video-hub.service` on sv-cn2 (verify `/health`), start `meguviz-video-tunnel.service`
     on sv, la, gc (verify loopback tunnel to 18899).
  3. Enqueue surgical `v4.0.5` targeted BSB-207k seeds (`<=15s` short ads + `multi_seg` + pure `selfpromo`)
     into sv-cn2 Hub.
  4. Install & start `meguviz-v405-wave1-chain.service` across all 4 VPSes!
"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent

HOSTS = {
    "sv-cn2": {
        "max_gb": 22.0,
        "shard_mb": 384,
        "delay_sec": 1.0,
        "concurrency": 3,
        "token_file": "/srv/meguviz-video-collector/hub.token",
        "is_hub": True,
    },
    "sv": {
        "max_gb": 26.0,
        "shard_mb": 384,
        "delay_sec": 1.0,
        "concurrency": 3,
        "token_file": "/etc/meguviz-video/hub.token",
        "is_hub": False,
    },
    "la": {
        "max_gb": 9.0,
        "shard_mb": 256,
        "delay_sec": 1.0,
        "concurrency": 2,
        "token_file": "/etc/meguviz-video/hub.token",
        "is_hub": False,
    },
    "gc": {
        "max_gb": 5.5,
        "shard_mb": 256,
        "delay_sec": 1.2,
        "concurrency": 2,
        "token_file": "/etc/meguviz-video/hub.token",
        "is_hub": False,
    },
}

assert "sv-isp3t" not in HOSTS, "ABORT: sv-isp3t is permanently excluded!"


def ssh_run(name: str, remote_cmd: str, stdin_bytes: bytes | None = None, timeout: int = 60) -> str:
    """Execute remote command via SSH host alias configured in ~/.ssh/config (no hardcoded IPs/keys)."""
    assert name in HOSTS and name != "sv-isp3t"
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10",
        name,
        remote_cmd,
    ]
    r = subprocess.run(cmd, input=stdin_bytes, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(
            f"[{name}] rc={r.returncode}\nSTDOUT={r.stdout.decode('utf-8','replace')}\nSTDERR={r.stderr.decode('utf-8','replace')}"
        )
    return r.stdout.decode("utf-8", "replace")


def main() -> None:
    # 1. Push LF-normalized scripts to all 4 VPSes
    print("=== [1/4] Syncing v4.0.5 collector scripts to 4 VPSes (sv-isp3t EXCLUDED) ===")
    files_hub = ["hub.py", "enqueue_v405_targeted_seeds.py", "build_v405_wave1_manifests.py", "v405_node_runner.py"]
    files_wrk = ["v405_node_runner.py"]

    def push_one(h: str) -> str:
        flist = files_hub if HOSTS[h]["is_hub"] else files_wrk
        for fn in flist:
            data = (TOOLS_DIR / fn).read_bytes().replace(b"\r\n", b"\n")
            ssh_run(
                h,
                f"cat > /opt/meguviz-video-collector/{fn} && chmod 755 /opt/meguviz-video-collector/{fn}",
                stdin_bytes=data,
            )
        return f"[{h}] synced {len(flist)} files"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(push_one, HOSTS.keys()):
            print(" ", res)

    # 2. Restart Hub on sv-cn2 and start SSH tunnels on sv/la/gc
    print("\n=== [2/4] Starting Hub on sv-cn2 & SSH tunnels on sv/la/gc ===")
    out_hub = ssh_run(
        "sv-cn2",
        "systemctl restart meguviz-video-hub.service && sleep 2 && systemctl is-active meguviz-video-hub.service && curl -sf http://127.0.0.1:18899/health",
    )
    print("  [sv-cn2 hub]", out_hub.strip().replace("\n", " | "))

    def start_tunnel(h: str) -> str:
        out = ssh_run(
            h,
            "systemctl restart meguviz-video-tunnel.service && sleep 2 && systemctl is-active meguviz-video-tunnel.service && curl -sf http://127.0.0.1:18899/health",
        )
        return f"[{h} tunnel] {out.strip().replace(chr(10), ' | ')}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(start_tunnel, [h for h in HOSTS if not HOSTS[h]["is_hub"]]):
            print(" ", res)

    # 3. Enqueue surgical v4.0.5 targeted seeds into sv-cn2 Hub (idempotent: skip if already queued!)
    print("\n=== [3/4] Checking / Enqueuing surgical v4.0.5 BSB-207k targeted seeds on sv-cn2 ===")
    pre_st = json.loads(
        ssh_run("sv-cn2", 'TOK=$(cat /srv/meguviz-video-collector/hub.token) && curl -sf -H "Authorization: Bearer $TOK" http://127.0.0.1:18899/status')
    )
    cur_pend = int(pre_st.get("actionable_pending", (pre_st.get("by_status") or {}).get("pending", 0)))
    if cur_pend > 0:
        print(f"  [idempotent] Hub already has actionable_pending={cur_pend}; skipping duplicate enqueue.")
    else:
        enq_out = ssh_run(
            "sv-cn2",
            "/usr/bin/python3 /opt/meguviz-video-collector/enqueue_v405_targeted_seeds.py",
            timeout=120,
        )
        print(enq_out.strip())

    # 4. Install & launch meguviz-v405-wave1-chain.service on all 4 VPSes
    print("\n=== [4/4] Installing & launching meguviz-v405-wave1-chain.service on 4 VPSes ===")

    def launch_one(h: str) -> str:
        cfg = HOSTS[h]
        is_hub_flag = " --is-hub" if cfg["is_hub"] else ""
        unit = f"""[Unit]
Description=MeguvizCAC v4.0.5 Targeted BSB-207k Auto-Chained Collector ({h})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/meguviz-video-collector
ExecStart=/usr/bin/python3 /opt/meguviz-video-collector/v405_node_runner.py --vps-name {h} --hub-url http://127.0.0.1:18899 --token-file {cfg['token_file']} --max-gb {cfg['max_gb']} --shard-mb {cfg['shard_mb']} --delay-sec {cfg['delay_sec']} --concurrency {cfg['concurrency']} --stage1-delay-sec 1.3{is_hub_flag}
TimeoutStopSec=60
Restart=on-failure
RestartSec=20
Nice=10
StandardOutput=append:/var/log/meguviz-v405-wave1-chain.log
StandardError=append:/var/log/meguviz-v405-wave1-chain.log

[Install]
WantedBy=multi-user.target
"""
        cmd = (
            "cat > /etc/systemd/system/meguviz-v405-wave1-chain.service && "
            "systemctl daemon-reload && "
            "systemctl reset-failed meguviz-v405-wave1-chain.service 2>/dev/null || true; "
            "systemctl enable --now meguviz-v405-wave1-chain.service && "
            "systemctl restart meguviz-v405-wave1-chain.service && "
            "sleep 2 && "
            "echo -n 'state=' && systemctl is-active meguviz-v405-wave1-chain.service && "
            "systemctl show -p MainPID --value meguviz-v405-wave1-chain.service"
        )
        out = ssh_run(h, cmd, stdin_bytes=unit.encode("utf-8"))
        return f"[{h}] {out.strip().replace(chr(10), ' | ')}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(launch_one, HOSTS.keys()):
            print(" ", res)

    # 5. Quick 5-second live verify on Hub /status
    st_raw = ssh_run(
        "sv-cn2",
        "sleep 5 && TOK=$(cat /srv/meguviz-video-collector/hub.token) && curl -sf -H \"Authorization: Bearer $TOK\" http://127.0.0.1:18899/status",
    )
    st = json.loads(st_raw)
    print("\n=== [LIVE HUB STATUS] ===")
    print(json.dumps({k: st.get(k) for k in ("by_status", "actionable_pending", "active_workers")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
