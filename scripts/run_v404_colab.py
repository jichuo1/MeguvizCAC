#!/usr/bin/env python3
"""MeguvizCAC-Omni v4.0.4-FINAL Foreground Colab A100 40G Resumable 3-Session Master Runner.

Run via:
  colab exec -s v404-a100 --timeout 14400 --env V404_SESSION=s1 -f scripts/run_v404_colab.py
  colab exec -s v404-a100 --timeout 14400 --env V404_SESSION=s2 -f scripts/run_v404_colab.py
  colab exec -s v404-a100 --timeout 14400 --env V404_SESSION=s3 -f scripts/run_v404_colab.py
  colab exec -s v404-a100 --timeout 14400 --env V404_SESSION=bench --env V404_CHAMPION_ARM=arm_a -f scripts/run_v404_colab.py

Sessions (each <= 3.08h with >= 55m margin under Colab 4h timeout; atomic Drive ckpts every 350 steps!):
  - `s1` (~185m): Step 0a-0d (18/18 preflight + K=1/P1b smoke) + Arm A0 (A0a vs A0b, 24m) + Arm A (K=1, av_145_w8, 146m) + cal_cert eval
  - `s2` (~162m, 49m if killed@600): Step 0a-0d + Arm B1 (P1a K=2, av_145_w8, parallel fork from Arm A!) + Bootstrap vs Arm A
  - `s3` (~181m): Step 0a-0d + Arm B2 (P1b no-FiLM64, av_145_w8_p1b, parallel fork from Arm A!) + Bootstrap + 1x Champion `cac_video_bench`
  - `bench` (~20m): 1x Champion `cac_video_bench` single-decode V0+V1 + 32-vid ORT + Live lat/RSS on `V404_CHAMPION_ARM`

Operational Contracts:
  - 15s daemon heartbeat thread (`flush=True`) -> ZERO 30s WebSocket disconnects.
  - NEVER unmount Drive between arms inside a session; flush & unmount ONLY once at session exit when `run_ok=True`!
  - Pure `shutil.copyfile` DriveFS writes (ZERO `cp -a`, ZERO pre-delete `rm -rf`).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Paths & Session Selection
# ---------------------------------------------------------------------------
SESSION = os.environ.get("V404_SESSION", "s1").strip().lower()
CHAMPION_OVERRIDE = os.environ.get("V404_CHAMPION_ARM", "").strip().lower()

DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive/MeguvizOmni_Data")
V403_DRIVE_DIR = DRIVE_ROOT / "deliverables_v403"
DELIV_DRIVE_DIR = DRIVE_ROOT / "deliverables_v404"

LOCAL_REPO = pathlib.Path("/content/repo")
LOCAL_SHARDS = pathlib.Path("/content/shards")
LOCAL_ASSETS = pathlib.Path("/content/assets")
LOCAL_WORK = pathlib.Path("/content/work_v404")
CODE_TAR_TMP = pathlib.Path("/tmp/v404_code_bundle.tar.gz")
LOG_FILE = LOCAL_WORK / f"train_v404_{SESSION}.log"

STAGE_STATE = {"stage": f"init:{SESSION}", "t0": time.monotonic()}
STOP_HB = threading.Event()


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    line = f"[{ts}Z] {msg}"
    print(line, flush=True)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _heartbeat_loop() -> None:
    while not STOP_HB.wait(15.0):
        el = int(time.monotonic() - STAGE_STATE["t0"])
        mm, ss = divmod(el, 60)
        try:
            free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
        except Exception:
            free_gb = -1.0
        ram_str = "?"
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                mi = {}
                for ln in f:
                    parts = ln.split()
                    if len(parts) >= 2:
                        mi[parts[0].rstrip(":")] = int(parts[1])
                if "MemAvailable" in mi and "MemTotal" in mi:
                    ram_str = f"{mi['MemAvailable']/1048576:.1f}/{mi['MemTotal']/1048576:.1f}GiB"
        except Exception:
            pass
        gpu_str = "?"
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4,
            )
            if r.returncode == 0 and r.stdout.strip():
                u, mu, mt = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
                gpu_str = f"util={u}% vram={mu}/{mt}MiB"
        except Exception:
            pass
        print(f"[hb +{mm:02d}m{ss:02d}s] stage={STAGE_STATE['stage']} | {gpu_str} | ram_avail={ram_str} | disk_free={free_gb:.1f}GiB", flush=True)


def _run_stream(cmd: List[str], env: Optional[Dict[str, str]] = None, cwd: Optional[pathlib.Path] = None) -> None:
    _log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _safe_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    """DriveFS-safe copy using pure shutil.copyfile (NEVER cp -a, NEVER pre-delete!)."""
    if not src.exists():
        return
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.rglob("*"):
            rel = p.relative_to(src)
            dp = dst / rel
            if p.is_dir():
                dp.mkdir(parents=True, exist_ok=True)
            else:
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(p), str(dp))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(src), str(dst))


def _drivefs_cache_gb() -> float:
    total = 0
    for cdir in (pathlib.Path("/root/.cache/drivefs"), pathlib.Path("/root/.config/Google/DriveFS")):
        if not cdir.exists():
            continue
        for root, _, files in os.walk(cdir):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    return total / (1024 ** 3)


def _remount_drive_clean() -> None:
    if os.environ.get("V404_ALLOW_REMOUNT", "0") != "1":
        _log("[DriveFS-Guard] Skipping interactive drive.mount inside non-TTY colab exec (set V404_ALLOW_REMOUNT=1 to enable).")
        return
    from google.colab import drive
    _log("[DriveFS-Guard] Unmounting DriveFS to evict read cache ...")
    drive.flush_and_unmount()
    for cpath in pathlib.Path("/root/.config/Google/DriveFS").glob("**/content_cache"):
        if cpath.is_dir():
            shutil.rmtree(cpath, ignore_errors=True)
    _log("[DriveFS-Guard] Re-mounting /content/drive ...")
    drive.mount("/content/drive", force_remount=True)


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _offline_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["AV_LOG_LEVEL"] = "quiet"
    return env


def step0a_env_and_code() -> None:
    STAGE_STATE["stage"] = f"{SESSION}:0a_env_setup"
    _log(f"=== [Step 0a] Environment, Hardware, Disk & Dependency Verification (session={SESSION}) ===")
    if os.name != "nt":
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(65536, hard) if hard > 0 else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        soft2, hard2 = resource.getrlimit(resource.RLIMIT_NOFILE)
        _log(f"RLIMIT_NOFILE: soft={soft2}, hard={hard2}, CPUs={os.cpu_count()}")

    _run_stream(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
    _log(f"/content disk free = {free_gb:.1f} GiB")
    assert free_gb >= 120.0 or len(list(LOCAL_SHARDS.glob("*.tar"))) >= 234, f"Insufficient /content disk: {free_gb:.1f} GiB!"
    assert DRIVE_ROOT.is_dir(), f"Google Drive not mounted at {DRIVE_ROOT}!"

    if CODE_TAR_TMP.is_file():
        if LOCAL_REPO.exists():
            shutil.rmtree(LOCAL_REPO)
        LOCAL_REPO.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(CODE_TAR_TMP), "r:gz") as tf:
            tf.extractall(str(LOCAL_REPO))
        _log(f"Extracted {CODE_TAR_TMP} ({CODE_TAR_TMP.stat().st_size/1024:.1f} KiB) -> {LOCAL_REPO}")
    assert (LOCAL_REPO / "meguviz_cac" / "preflight_audit_v404_omni.py").is_file(), f"Missing v4.0.4 repo code in {LOCAL_REPO}!"

    need_install = []
    for mod, pkg in (("av", "av"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("scipy", "scipy"), ("PIL", "pillow")):
        if importlib.util.find_spec(mod) is None:
            need_install.append(pkg)
    if need_install:
        _log(f"Installing missing packages: {need_install}")
        _run_stream([sys.executable, "-m", "pip", "install", "-q", *need_install])

    if importlib.util.find_spec("kernels") is not None:
        _log("Uninstalling `kernels` per L18 offline lock ...")
        _run_stream([sys.executable, "-m", "pip", "uninstall", "-y", "kernels"])

    import av, onnx, onnxruntime as ort, scipy, PIL, torch  # noqa: F401
    assert importlib.util.find_spec("kernels") is None
    assert shutil.which("ffmpeg") is not None and torch.cuda.is_available()
    gname = torch.cuda.get_device_name(0)
    gvram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    _log(f"Verified GPU={gname} ({gvram:.1f} GiB), torch={torch.__version__}, av={av.__version__}, onnx={onnx.__version__}, ort={ort.__version__}, L18=CLEAN")


def step0b_stage_shards_and_assets() -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    STAGE_STATE["stage"] = f"{SESSION}:0b_stage_shards"
    _log("=== [Step 0b] Staging 234 Shards (99.15 GiB) + Manifests + v4.0.3 Master -> Local NVMe ===")
    LOCAL_SHARDS.mkdir(parents=True, exist_ok=True)
    LOCAL_ASSETS.mkdir(parents=True, exist_ok=True)

    _safe_copy(DRIVE_ROOT / "manifests", LOCAL_ASSETS / "manifests")
    v403_local = LOCAL_ASSETS / "v403_master"
    v403_local.mkdir(parents=True, exist_ok=True)
    v403_master = v403_local / "post_soup_fp16_master.pt"
    v403_eval_json = v403_local / "eval_v403_comprehensive.json"
    if not v403_master.is_file():
        assert (V403_DRIVE_DIR / "post_soup_fp16_master.pt").is_file(), f"Missing v4.0.3 warm-start master on Drive: {V403_DRIVE_DIR}"
        _safe_copy(V403_DRIVE_DIR / "post_soup_fp16_master.pt", v403_master)
    if (V403_DRIVE_DIR / "eval_v403_comprehensive.json").is_file() and not v403_eval_json.is_file():
        _safe_copy(V403_DRIVE_DIR / "eval_v403_comprehensive.json", v403_eval_json)

    mcn_json = LOCAL_ASSETS / "manifests" / "mcn_purged_bvids_v403.json"
    assert mcn_json.is_file(), f"Missing MCN firewall manifest: {mcn_json}"

    manifest_p = LOCAL_ASSETS / "manifests" / "UPLOAD_MANIFEST_MD5.jsonl"
    assert manifest_p.is_file(), f"Missing {manifest_p}!"
    expected_shards: List[Tuple[str, pathlib.Path, int, str]] = []
    for ln in manifest_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        rel = str(rec["rel_path"]).replace("\\", "/")
        if rel.startswith(("shards_v400/", "shards_v403_w1/", "shards_v403_w2/")) and rel.endswith(".tar"):
            expected_shards.append((os.path.basename(rel), DRIVE_ROOT / rel, int(rec["size"]), str(rec["md5"]).lower()))
    assert len(expected_shards) == 234, f"Expected 234 tar shards, found {len(expected_shards)}"

    todo = [it for it in expected_shards if not ((LOCAL_SHARDS / it[0]).is_file() and (LOCAL_SHARDS / it[0]).stat().st_size == it[2])]
    _log(f"Shards manifest=234, already_staged={234 - len(todo)}, remaining={len(todo)}")

    def _copy_one(item: Tuple[str, pathlib.Path, int, str]) -> Tuple[str, int]:
        fname, src, exp_sz, exp_md5 = item
        dst = LOCAL_SHARDS / fname
        part = LOCAL_SHARDS / f".{fname}.part"
        for attempt in range(1, 4):
            try:
                h = hashlib.md5()
                got = 0
                with open(src, "rb") as fin, open(part, "wb") as fout:
                    while True:
                        buf = fin.read(8 * 1024 * 1024)
                        if not buf:
                            break
                        fout.write(buf)
                        h.update(buf)
                        got += len(buf)
                if got != exp_sz or h.hexdigest().lower() != exp_md5:
                    raise RuntimeError(f"verify fail {fname}: sz={got}/{exp_sz} md5={h.hexdigest().lower()}/{exp_md5}")
                os.replace(str(part), str(dst))
                return fname, got
            except Exception as exc:
                if part.exists():
                    part.unlink()
                if attempt == 3:
                    raise RuntimeError(f"Failed staging {fname}: {exc}") from exc
                time.sleep(2 * attempt)
        raise RuntimeError("unreachable")

    t_st = time.monotonic()
    copied_n = 0
    copied_bytes = 0
    for w_i in range(0, len(todo), 16):
        chunk = todo[w_i : w_i + 16]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for f in concurrent.futures.as_completed([pool.submit(_copy_one, it) for it in chunk]):
                _, sz = f.result()
                copied_n += 1
                copied_bytes += sz
        mbps = (copied_bytes / (1024 * 1024)) / max(time.monotonic() - t_st, 1e-3)
        free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
        dfs_gb = _drivefs_cache_gb()
        _log(f"  [stage] {234 - len(todo) + copied_n}/234 ({copied_bytes/(1024**3):.2f} GiB, {mbps:.1f} MB/s) | free={free_gb:.1f} GiB | dfs={dfs_gb:.1f} GiB")
        if free_gb < 45.0 and dfs_gb > 20.0 and (w_i + 16) < len(todo):
            try:
                _remount_drive_clean()
            except Exception as exc:
                _log(f"  [WARN] DriveFS remount skipped: {exc}")

    assert len(list(LOCAL_SHARDS.glob("*.tar"))) == 234
    free_after = shutil.disk_usage("/content").free / (1024 ** 3)
    if free_after < 50.0 and _drivefs_cache_gb() > 20.0:
        try:
            _remount_drive_clean()
            free_after = shutil.disk_usage("/content").free / (1024 ** 3)
        except Exception as exc:
            _log(f"  [WARN] Post-stage DriveFS remount skipped: {exc}")
    _log(f"=== [Step 0b PASS] 234/234 shards MD5-verified on NVMe! free={free_after:.1f} GiB ===")
    assert free_after >= 35.0
    return mcn_json, v403_master, v403_eval_json


def step0d_preflight_and_smoke(mcn_json: pathlib.Path, v403_master: pathlib.Path) -> None:
    STAGE_STATE["stage"] = f"{SESSION}:0d_preflight_smoke"
    _log("=== [Step 0d] 18/18 v4.0.4 Pre-Flight Audit Gate + Dual K=1 / P1b Smoke Test ===")
    env = _offline_env()
    splits_p = LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"
    _run_stream(
        [
            sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "preflight_audit_v404_omni.py"),
            "--warmstart-ckpt", str(v403_master),
            "--splits-json", str(splits_p),
            "--shards-dir", str(LOCAL_SHARDS),
            "--mcn-purged-json", str(mcn_json),
        ],
        env=env, cwd=LOCAL_REPO,
    )
    for tag_sm, extra_flags in (("k1", ["--loop-k", "1"]), ("p1b", ["--loop-k", "2", "--use-p1b"])):
        smoke_dir = pathlib.Path(f"/tmp/v404_smoke_{tag_sm}")
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        _run_stream(
            [
                sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
                "--stage", "wave2-e2e", "--v404-mode", "--arm-name", f"smoke_{tag_sm}",
                "--work-dir", str(smoke_dir), "--smoke-test", *extra_flags,
            ],
            env=env, cwd=LOCAL_REPO,
        )
        shutil.rmtree(smoke_dir, ignore_errors=True)
    _log("=== [Step 0d PASS] 18/18 Pre-Flight + Dual K=1 & P1b Smoke Tests PASSED! ===")


def _run_arm_a0(mcn_json: pathlib.Path, v403_master: pathlib.Path, v403_eval_json: pathlib.Path) -> None:
    STAGE_STATE["stage"] = "s1:arm_a0_diag"
    drive_a0 = DELIV_DRIVE_DIR / "arm_a0"
    if (drive_a0 / "a0_diag_report.json").is_file():
        _log(f"[Arm A0] Reusing existing Drive report: {drive_a0 / 'a0_diag_report.json'}")
        return
    _log("=== [Arm A0] Zero-Retrain Diagnostic (`av_145_w8`: A0a old cfg vs A0b 18-grid) ===")
    local_a0 = LOCAL_WORK / "arm_a0"
    local_a0.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
        "--stage", "wave2-e2e", "--v404-mode", "--arm-name", "arm_a0",
        "--a0-diag-only", "--plan-name", "av_145_w8",
        "--work-dir", str(local_a0),
        "--shards-dir", str(LOCAL_SHARDS),
        "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
        "--mcn-purged-json", str(mcn_json),
        "--warmstart-ckpt", str(v403_master),
        "--milestone-dir", str(drive_a0),
        "--save-timelines-dir", str(local_a0 / "timelines"),
        "--batch-size", "48", "--num-workers", "8",
    ]
    if v403_eval_json.is_file():
        cmd.extend(["--a0-old-cfg-json", str(v403_eval_json)])
    _run_stream(cmd, env=_offline_env(), cwd=LOCAL_REPO)
    _safe_copy(local_a0 / "timelines", drive_a0 / "timelines")
    _log("=== [Arm A0 PASS] Mirrored a0_diag_report.json & timelines to Drive! ===")


def _run_training_arm(
    arm_name: str,
    loop_k: int,
    use_p1b: bool,
    plan_name: str,
    warmstart_ckpt: pathlib.Path,
    v403_teacher_ckpt: pathlib.Path,
    mcn_json: pathlib.Path,
    bootstrap_ref_dir: Optional[pathlib.Path] = None,
    kill_switch_ref_json: Optional[pathlib.Path] = None,
) -> Tuple[Optional[pathlib.Path], Optional[pathlib.Path]]:
    STAGE_STATE["stage"] = f"{SESSION}:{arm_name}_train"
    local_arm = LOCAL_WORK / arm_name
    local_arm.mkdir(parents=True, exist_ok=True)
    drive_arm = DELIV_DRIVE_DIR / arm_name
    drive_arm.mkdir(parents=True, exist_ok=True)

    _log(f"=== [{arm_name}] Training (`loop_k={loop_k}`, `p1b={use_p1b}`, `plan={plan_name}`, warmstart={warmstart_ckpt.name}) ===")
    cmd = [
        sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
        "--stage", "wave2-e2e", "--v404-mode",
        "--arm-name", arm_name,
        "--loop-k", str(loop_k),
        "--plan-name", plan_name,
        "--work-dir", str(local_arm),
        "--shards-dir", str(LOCAL_SHARDS),
        "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
        "--mcn-purged-json", str(mcn_json),
        "--warmstart-ckpt", str(warmstart_ckpt),
        "--v403-teacher-ckpt", str(v403_teacher_ckpt),
        "--milestone-dir", str(drive_arm),
        "--save-timelines-dir", str(local_arm / "timelines"),
        "--skip-inline-cal-cert",
        "--batch-size", "64", "--num-workers", "10", "--win-sec", "60",
    ]
    if use_p1b:
        cmd.append("--use-p1b")
    if kill_switch_ref_json is not None and kill_switch_ref_json.is_file():
        cmd.extend(["--kill-switch-ref-json", str(kill_switch_ref_json)])

    # Automatic crash-recovery resume from Drive (Soup master takes priority over mid-run resume ckpt!)
    drive_soup = drive_arm / "post_soup_fp16_master.pt"
    drive_rck = drive_arm / f"{arm_name}_resume_ckpt.pt"
    if drive_soup.is_file():
        local_soup = local_arm / "post_soup_fp16_master.pt"
        shutil.copyfile(str(drive_soup), str(local_soup))
        cmd.extend(["--resume-from-soup", str(local_soup)])
        _log(f"[{arm_name}] Resuming from Drive Soup master: {drive_soup}")
    elif drive_rck.is_file():
        local_rck = local_arm / f"{arm_name}_resume_ckpt.pt"
        shutil.copyfile(str(drive_rck), str(local_rck))
        cmd.extend(["--resume-from-ckpt", str(local_rck)])
        _log(f"[{arm_name}] Resuming from mid-run Drive checkpoint: {drive_rck}")

    _run_stream(cmd, env=_offline_env(), cwd=LOCAL_REPO)

    sum_p = local_arm / "wave2_summary.json"
    assert sum_p.is_file(), f"Missing {sum_p}"
    sum_j = json.loads(sum_p.read_text(encoding="utf-8"))
    if sum_j.get("killed_at_600"):
        _log(f"=== [{arm_name}] EARLY-ABORTED AT STEP 600: {sum_j.get('kill_reason')} (skipping QAT/Eval!) ===")
        _safe_copy(sum_p, drive_arm / sum_p.name)
        return None, None

    zips = sorted((local_arm / "release_pack1_omni_av").glob("meguviz_omni_av_*.zip"))
    assert zips, f"Missing shipped ZIP for {arm_name}!"
    ship_zip = zips[0]

    # Single-Decode `cal_cert` Eval (`--skip-bench` -> Champion-only bench discipline!) + Bootstrap vs Ref!
    STAGE_STATE["stage"] = f"{SESSION}:{arm_name}_eval_cert"
    eval_json = local_arm / f"eval_v404_{arm_name}_cal_cert.json"
    tl_dir = local_arm / "timelines"
    eval_cmd = [
        sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "eval_v404_comprehensive.py"),
        "--zip-path", str(ship_zip),
        "--shards-dir", str(LOCAL_SHARDS),
        "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
        "--out-json", str(eval_json),
        "--gpu-batch-size", "48", "--num-workers", "8", "--n-ort-vids", "16", "--stride-sec", "15",
        "--skip-bench",
        "--save-cert-npz-dir", str(tl_dir),
    ]
    if bootstrap_ref_dir is not None and (bootstrap_ref_dir / "cert_evt_meta.json").is_file():
        eval_cmd.extend(["--bootstrap-ref-dir", str(bootstrap_ref_dir)])
    _run_stream(eval_cmd, env=_offline_env(), cwd=LOCAL_REPO)

    # Mirror ALL deliverables + timelines + SHA256SUMS.txt to Drive arm dir (NEVER unmount mid-session!)
    for fn in ("post_soup_fp16_master.pt", "post_qat_fp16_master.pt", "wave2_summary.json", eval_json.name):
        if (local_arm / fn).is_file():
            _safe_copy(local_arm / fn, drive_arm / fn)
    _safe_copy(local_arm / "release_pack1_omni_av", drive_arm / "release_pack1_omni_av")
    _safe_copy(tl_dir, drive_arm / "timelines")

    sha_lines: List[str] = []
    for p in [
        *sorted((drive_arm / "release_pack1_omni_av").glob("meguviz_omni_av_*.zip")),
        drive_arm / "post_soup_fp16_master.pt",
        drive_arm / "post_qat_fp16_master.pt",
        drive_arm / "wave2_summary.json",
        drive_arm / eval_json.name,
    ]:
        if p.is_file():
            rel = str(p.relative_to(drive_arm)).replace("\\", "/")
            sha_lines.append(f"{_sha256_file(p)}  {rel}")
    sha_txt = "\n".join(sha_lines) + "\n"
    (local_arm / "SHA256SUMS.txt").write_text(sha_txt, encoding="utf-8")
    _safe_copy(local_arm / "SHA256SUMS.txt", drive_arm / "SHA256SUMS.txt")
    _log(f"=== [{arm_name} PASS] ZIP={ship_zip.name} ({ship_zip.stat().st_size/(1024*1024):.4f} MiB) mirrored -> {drive_arm} ===")
    return ship_zip, eval_json


def _select_champion_arm() -> str:
    if CHAMPION_OVERRIDE in ("arm_a", "arm_b1", "arm_b2"):
        return CHAMPION_OVERRIDE
    champ = "arm_a"
    for cand in ("arm_b1", "arm_b2"):
        ej = DELIV_DRIVE_DIR / cand / f"eval_v404_{cand}_cal_cert.json"
        if not ej.is_file():
            continue
        rep = json.loads(ej.read_text(encoding="utf-8"))
        bs = rep.get("bootstrap_vs_ref") or {}
        vod_ok = bool((bs.get("vod_av") or {}).get("promoted"))
        live_ok = bool((bs.get("live_0_0") or {}).get("promoted"))
        if vod_ok or live_ok:
            champ = cand
    return champ


def _run_champion_bench(champ_arm: str) -> None:
    STAGE_STATE["stage"] = f"{SESSION}:champion_bench_{champ_arm}"
    drive_arm = DELIV_DRIVE_DIR / champ_arm
    zips = sorted((drive_arm / "release_pack1_omni_av").glob("meguviz_omni_av_*.zip"))
    assert zips, f"Missing shipped ZIP for Champion `{champ_arm}` under {drive_arm}"
    local_zip = LOCAL_WORK / f"champion_{champ_arm}.zip"
    shutil.copyfile(str(zips[0]), str(local_zip))
    out_json = LOCAL_WORK / f"eval_v404_CHAMPION_{champ_arm}_bench.json"
    _log(f"=== [CHAMPION BENCH] Running 1x Single-Decode V0+V1 `cac_video_bench` + 32-Vid ORT + Live Lat on `{champ_arm}` ===")
    _run_stream(
        [
            sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "eval_v404_comprehensive.py"),
            "--zip-path", str(local_zip),
            "--shards-dir", str(LOCAL_SHARDS),
            "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
            "--out-json", str(out_json),
            "--gpu-batch-size", "48", "--num-workers", "8", "--n-ort-vids", "32", "--stride-sec", "15",
            "--bench-only",
        ],
        env=_offline_env(), cwd=LOCAL_REPO,
    )
    _safe_copy(out_json, DELIV_DRIVE_DIR / out_json.name)
    _log(f"=== [CHAMPION BENCH PASS] Persisted -> {DELIV_DRIVE_DIR / out_json.name} ===")


def main() -> None:
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    hb = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb.start()
    run_ok = False
    try:
        step0a_env_and_code()
        mcn_json, v403_master, v403_eval_json = step0b_stage_shards_and_assets()
        if SESSION != "bench":
            step0d_preflight_and_smoke(mcn_json, v403_master)

        if SESSION == "s1":
            _run_arm_a0(mcn_json, v403_master, v403_eval_json)
            _run_training_arm(
                arm_name="arm_a", loop_k=1, use_p1b=False, plan_name="av_145_w8",
                warmstart_ckpt=v403_master, v403_teacher_ckpt=v403_master, mcn_json=mcn_json,
            )
        elif SESSION == "s2":
            arm_a_soup = DELIV_DRIVE_DIR / "arm_a" / "post_soup_fp16_master.pt"
            assert arm_a_soup.is_file(), f"Session 2 requires Arm A post-Soup master: {arm_a_soup}"
            local_a_soup = LOCAL_ASSETS / "arm_a_post_soup_fp16_master.pt"
            shutil.copyfile(str(arm_a_soup), str(local_a_soup))
            _run_training_arm(
                arm_name="arm_b1", loop_k=2, use_p1b=False, plan_name="av_145_w8",
                warmstart_ckpt=local_a_soup, v403_teacher_ckpt=v403_master, mcn_json=mcn_json,
                bootstrap_ref_dir=(DELIV_DRIVE_DIR / "arm_a" / "timelines"),
                kill_switch_ref_json=(DELIV_DRIVE_DIR / "arm_a" / "wave2_summary.json"),
            )
        elif SESSION == "s3":
            arm_a_soup = DELIV_DRIVE_DIR / "arm_a" / "post_soup_fp16_master.pt"
            assert arm_a_soup.is_file(), f"Session 3 requires Arm A post-Soup master: {arm_a_soup}"
            local_a_soup = LOCAL_ASSETS / "arm_a_post_soup_fp16_master.pt"
            shutil.copyfile(str(arm_a_soup), str(local_a_soup))
            # Compare B2 against winner of {Arm A, Arm B1}!
            ref_arm = "arm_a"
            b1_eval = DELIV_DRIVE_DIR / "arm_b1" / "eval_v404_arm_b1_cal_cert.json"
            if b1_eval.is_file():
                b1_j = json.loads(b1_eval.read_text(encoding="utf-8"))
                bs = b1_j.get("bootstrap_vs_ref") or {}
                if bool((bs.get("vod_av") or {}).get("promoted")) or bool((bs.get("live_0_0") or {}).get("promoted")):
                    ref_arm = "arm_b1"
            _run_training_arm(
                arm_name="arm_b2", loop_k=2, use_p1b=True, plan_name="av_145_w8_p1b",
                warmstart_ckpt=local_a_soup, v403_teacher_ckpt=v403_master, mcn_json=mcn_json,
                bootstrap_ref_dir=(DELIV_DRIVE_DIR / ref_arm / "timelines"),
                kill_switch_ref_json=(DELIV_DRIVE_DIR / "arm_a" / "wave2_summary.json"),
            )
            if os.environ.get("V404_SKIP_BENCH_IN_S3", "0") != "1":
                champ = _select_champion_arm()
                _log(f"[s3] Selected overall Champion = `{champ}` -> launching 1x cac_video_bench!")
                _run_champion_bench(champ)
            else:
                _log("[s3] V404_SKIP_BENCH_IN_S3=1 -> Arm B2 complete! Deferring 1x cac_video_bench to explicit V404_SESSION=bench.")
        elif SESSION == "bench":
            champ = _select_champion_arm()
            _run_champion_bench(champ)
        else:
            raise ValueError(f"Unknown V404_SESSION={SESSION!r} (expected s1/s2/s3/bench)")
        run_ok = True
    finally:
        STOP_HB.set()
        try:
            DELIV_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
            if LOG_FILE.is_file():
                _safe_copy(LOG_FILE, DELIV_DRIVE_DIR / LOG_FILE.name)
            if run_ok:
                os.sync()
                subprocess.run(["sync"], check=False)
                unmount_default = "1" if SESSION in ("s3", "bench") else "0"
                do_unmount = os.environ.get("V404_UNMOUNT_ON_EXIT", unmount_default) == "1"
                if do_unmount:
                    from google.colab import drive
                    _log(f"Session `{SESSION}` COMPLETE -> calling drive.flush_and_unmount() ...")
                    t_f = time.monotonic()
                    drive.flush_and_unmount()
                    print(f"=== [v4.0.4 SESSION `{SESSION}` COMPLETE & DRIVE FLUSHED in {time.monotonic() - t_f:.1f}s] ===", flush=True)
                else:
                    time.sleep(8.0)
                    os.sync()
                    print(f"=== [v4.0.4 SESSION `{SESSION}` COMPLETE & SYNCED (Drive kept mounted for next session)] ===", flush=True)
        except Exception as exc:
            print(f"[WARN] finalize error: {exc}", flush=True)


if __name__ == "__main__":
    main()
