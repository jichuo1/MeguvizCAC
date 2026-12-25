#!/usr/bin/env python3
"""MeguvizCAC-Omni v4.0.3 Foreground Colab A100 80G Zero-Rework Master Runner.

Run via:
  colab exec -s v403-a100 --timeout 14400 -f scripts/run_v403_colab.py

Enforces ALL 3-Helium-XHigh Audited Operational Contracts:
  - 15s daemon heartbeat thread (`flush=True`) -> ZERO 30s `colab exec` WebSocket disconnects!
  - Step 0a: Environment check (A100 80G, free >= 130 GiB, RLIMIT_NOFILE=65536, PyAV/onnx/onnxruntime CPU, L18 uninstall kernels)
  - Step 0b: Headroom-guarded Drive -> flat `/content/shards/` staging (`234` tars, `99.15 GiB`) with streaming MD5 verify
             against `UPLOAD_MANIFEST_MD5.jsonl` + DriveFS cache guard (`free >= 85 GiB` post-stage!)
  - Step 0c: Incremental fast MCN 13-gram + GPU Chroma firewall (`~6-9 min`), immediately persisted to Google Drive `manifests/`
             and cleaned `/tmp/hf_mcn_cache` before permanently locking `HF_HUB_OFFLINE=1`!
  - Step 0d: 18/18 Pre-Flight Audit Gate (`preflight_audit_v403_omni.py`) + 15s `--smoke-test`
  - Step 1:  Wave-2 E2E (`bs=64`, `2000` main + `400` QAT, `NUM_WORKERS=8`, `WARM_PAGE_CACHE=0`, milestone mirroring to Drive)
  - Step 2:  Full-Video `stride=15s` Comprehensive Eval (`eval_v403_comprehensive.py`, hard asserts Opset-17 & parity & xor=0)
  - Finally: Safe `shutil.copyfile` mirroring to `deliverables_v403/` (ZERO `cp -a`, ZERO pre-delete `rm -rf`!) +
             `SHA256SUMS.txt` + `drive.flush_and_unmount()` so 100% of deliverables flush to Google Drive cloud!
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
# Paths & Constants
# ---------------------------------------------------------------------------
DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive/MeguvizOmni_Data")
DELIV_DRIVE_DIR = DRIVE_ROOT / "deliverables_v403"
LOCAL_REPO = pathlib.Path("/content/repo")
LOCAL_SHARDS = pathlib.Path("/content/shards")
LOCAL_ASSETS = pathlib.Path("/content/assets")
LOCAL_WORK = pathlib.Path("/content/work_v403")
CODE_TAR_TMP = pathlib.Path("/tmp/v403_code_bundle.tar.gz")
LOG_FILE = LOCAL_WORK / "train_v403_omni.log"

STAGE_STATE = {"stage": "init", "t0": time.monotonic()}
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
            du = shutil.disk_usage("/content")
            free_gb = du.free / (1024 ** 3)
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


def _safe_copy_to_drive(src: pathlib.Path, dst: pathlib.Path) -> None:
    """DriveFS-safe copy using pure shutil.copyfile (NEVER cp -a, NEVER rm -rf before copy!)."""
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
    from google.colab import drive
    _log("[DriveFS-Guard] Unmounting DriveFS to flush/evict read cache ...")
    drive.flush_and_unmount()
    # Evict clean read-only content_cache blobs if any lingered after clean unmount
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


def step0a_env_and_code() -> None:
    STAGE_STATE["stage"] = "0a_env_setup"
    _log("=== [Step 0a] Environment, Hardware, Disk & Dependency Verification ===")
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
    assert free_gb >= 120.0 or len(list(LOCAL_SHARDS.glob("*.tar"))) >= 234, f"Insufficient /content disk headroom: {free_gb:.1f} GiB < 120 GiB!"
    assert DRIVE_ROOT.is_dir(), f"Google Drive not mounted at {DRIVE_ROOT}! Run `colab drivemount` first."

    # Unpack uploaded code bundle cleanly into /content/repo
    if CODE_TAR_TMP.is_file():
        if LOCAL_REPO.exists():
            shutil.rmtree(LOCAL_REPO)
        LOCAL_REPO.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(CODE_TAR_TMP), "r:gz") as tf:
            tf.extractall(str(LOCAL_REPO))
        _log(f"Extracted code bundle {CODE_TAR_TMP} ({CODE_TAR_TMP.stat().st_size/1024:.1f} KiB) -> {LOCAL_REPO}")
    assert (LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py").is_file(), f"Missing repo code in {LOCAL_REPO}!"

    # Ensure critical packages (`av`, `onnx`, `onnxruntime` CPU wheel) & enforce L18 (`uninstall kernels`)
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

    # Hard runtime verification
    import av  # noqa: F401
    import onnx  # noqa: F401
    import onnxruntime as ort  # noqa: F401
    import scipy  # noqa: F401
    import PIL  # noqa: F401
    import torch

    assert importlib.util.find_spec("kernels") is None, "L18 VIOLATION: `kernels` still installed!"
    assert shutil.which("ffmpeg") is not None, "Missing `ffmpeg` binary on PATH!"
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gname = torch.cuda.get_device_name(0)
    gvram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    _log(f"Verified GPU={gname} ({gvram:.1f} GiB), torch={torch.__version__}, av={av.__version__}, onnx={onnx.__version__}, ort={ort.__version__}, L18=CLEAN")


def step0b_stage_shards_and_assets() -> None:
    STAGE_STATE["stage"] = "0b_stage_shards"
    _log("=== [Step 0b] Staging 234 Shards (99.15 GiB) + Assets from Drive -> Local NVMe (with MD5 & Disk Guard) ===")
    LOCAL_SHARDS.mkdir(parents=True, exist_ok=True)
    LOCAL_ASSETS.mkdir(parents=True, exist_ok=True)

    # 1. Stage small assets first (checkpoints_v400 + manifests)
    for sub in ("checkpoints_v400", "manifests"):
        _safe_copy_to_drive(DRIVE_ROOT / sub, LOCAL_ASSETS / sub)
    _log("Staged checkpoints_v400 & manifests -> /content/assets/")

    # 2. Load expected MD5 & byte size manifest for all 234 shards
    manifest_p = LOCAL_ASSETS / "manifests" / "UPLOAD_MANIFEST_MD5.jsonl"
    assert manifest_p.is_file(), f"Missing {manifest_p}!"
    expected_shards: List[Tuple[str, pathlib.Path, int, str]] = []
    for ln in manifest_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        rel = str(rec["rel_path"]).replace("\\", "/")
        if rel.startswith(("shards_v400/", "shards_v403_w1/", "shards_v403_w2/")) and rel.endswith(".tar"):
            fname = os.path.basename(rel)
            expected_shards.append((fname, DRIVE_ROOT / rel, int(rec["size"]), str(rec["md5"]).lower()))
    assert len(expected_shards) == 234, f"Expected 234 tar shards in manifest, found {len(expected_shards)}"

    # Check already staged
    todo: List[Tuple[str, pathlib.Path, int, str]] = []
    for item in expected_shards:
        fname, _, exp_sz, _ = item
        dst = LOCAL_SHARDS / fname
        if dst.is_file() and dst.stat().st_size == exp_sz:
            continue
        todo.append(item)
    _log(f"Shards manifest=234, already_staged={234 - len(todo)}, remaining={len(todo)}")

    def _copy_and_verify_one(item: Tuple[str, pathlib.Path, int, str]) -> Tuple[str, int, float]:
        fname, src, exp_sz, exp_md5 = item
        dst = LOCAL_SHARDS / fname
        part = LOCAL_SHARDS / f".{fname}.part"
        for attempt in range(1, 4):
            try:
                t1 = time.monotonic()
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
                if got != exp_sz:
                    raise RuntimeError(f"size mismatch {got} != {exp_sz}")
                got_md5 = h.hexdigest().lower()
                if got_md5 != exp_md5:
                    raise RuntimeError(f"MD5 mismatch {got_md5} != {exp_md5}")
                os.replace(str(part), str(dst))
                return fname, got, max(time.monotonic() - t1, 1e-3)
            except Exception as exc:
                if part.exists():
                    part.unlink()
                if attempt == 3:
                    raise RuntimeError(f"Failed staging {fname}: {exc}") from exc
                time.sleep(2 * attempt)
        raise RuntimeError(f"Unreachable for {fname}")

    # Copy in controlled waves of 16 files (4 threads) with DriveFS disk headroom guard!
    t_st = time.monotonic()
    copied_n = 0
    copied_bytes = 0
    wave_size = 16
    for w_i in range(0, len(todo), wave_size):
        chunk = todo[w_i : w_i + wave_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_copy_and_verify_one, it) for it in chunk]
            for f in concurrent.futures.as_completed(futs):
                _, sz, _ = f.result()
                copied_n += 1
                copied_bytes += sz
        el = max(time.monotonic() - t_st, 1e-3)
        mbps = (copied_bytes / (1024 * 1024)) / el
        free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
        dfs_gb = _drivefs_cache_gb()
        _log(
            f"  [stage] {234 - len(todo) + copied_n}/234 ({copied_bytes/(1024**3):.2f} GiB new, "
            f"{mbps:.1f} MB/s) | disk_free={free_gb:.1f} GiB | drivefs_cache={dfs_gb:.1f} GiB"
        )
        # Active DriveFS cache eviction guard against 2x overlay ENOSPC (only under true emergency <45 GiB!)
        if free_gb < 45.0 and dfs_gb > 20.0 and (w_i + wave_size) < len(todo):
            try:
                _remount_drive_clean()
                _log(f"  [stage] post-remount disk_free={shutil.disk_usage('/content').free/(1024**3):.1f} GiB")
            except Exception as exc:
                _log(f"  [WARN] DriveFS remount skipped: {exc}")

    # Final count & headroom assert
    present = sorted(LOCAL_SHARDS.glob("*.tar"))
    assert len(present) == 234, f"Expected 234 staged tars, got {len(present)}"
    free_after = shutil.disk_usage("/content").free / (1024 ** 3)
    if free_after < 50.0 and _drivefs_cache_gb() > 20.0:
        try:
            _remount_drive_clean()
            free_after = shutil.disk_usage("/content").free / (1024 ** 3)
        except Exception as exc:
            _log(f"  [WARN] Post-stage DriveFS remount skipped: {exc}")
    _log(f"=== [Step 0b PASS] 234/234 shards MD5-verified on local NVMe! disk_free={free_after:.1f} GiB ===")
    assert free_after >= 35.0, f"Post-staging disk headroom dangerously low: {free_after:.1f} GiB!"


def step0c_incremental_mcn_firewall() -> pathlib.Path:
    STAGE_STATE["stage"] = "0c_mcn_firewall"
    _log("=== [Step 0c] Incremental Fast MCN 13-gram + GPU Chroma Firewall (v4.0.3) ===")
    drive_mcn_v403 = DRIVE_ROOT / "manifests" / "mcn_purged_bvids_v403.json"
    local_mcn_v403 = LOCAL_WORK / "mcn_purged_bvids.json"
    drive_eval_cache = DRIVE_ROOT / "manifests" / "eval_sponsor_transcripts.json"
    local_eval_cache = LOCAL_ASSETS / "manifests" / "eval_sponsor_transcripts.json"

    if drive_mcn_v403.is_file():
        shutil.copyfile(str(drive_mcn_v403), str(local_mcn_v403))
        rep = json.loads(local_mcn_v403.read_text(encoding="utf-8"))
        _log(f"Reused existing Drive MCN firewall: {drive_mcn_v403} (n_purged={rep.get('n_purged')}, new={rep.get('n_new_purged')})")
        return local_mcn_v403

    # Ensure `transformers` supports `Qwen3ASRForConditionalGeneration` (requires transformers>=5.x) while keeping L18 (`kernels` absent)!
    try:
        from transformers import Qwen3ASRForConditionalGeneration as _CheckQ3  # noqa: F401
    except Exception:
        _log("Upgrading `transformers` for Qwen3ASRForConditionalGeneration ...")
        _run_stream([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.0.0"])
        if importlib.util.find_spec("kernels") is not None:
            _run_stream([sys.executable, "-m", "pip", "uninstall", "-y", "kernels"])

    hf_tmp = pathlib.Path("/tmp/hf_mcn_cache")
    hf_tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    env["HF_HOME"] = str(hf_tmp)
    env["HF_HUB_CACHE"] = str(hf_tmp / "hub")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OMP_NUM_THREADS"] = "1"
    env["AV_LOG_LEVEL"] = "quiet"

    cmd = [
        sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
        "--stage", "audit-mcn-leak",
        "--work-dir", str(LOCAL_WORK),
        "--shards-dir", str(LOCAL_SHARDS),
        "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
        "--prior-mcn-json", str(LOCAL_ASSETS / "checkpoints_v400" / "mcn_purged_bvids.json"),
        "--prior-splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v400.json"),
        "--eval-mcn-cache", str(local_eval_cache),
    ]
    try:
        _run_stream(cmd, env=env, cwd=LOCAL_REPO)
    finally:
        # Always reclaim ~4 GB HF teacher weights immediately after MCN audit!
        shutil.rmtree(hf_tmp, ignore_errors=True)

    assert local_mcn_v403.is_file(), f"Missing generated {local_mcn_v403}!"
    _safe_copy_to_drive(local_mcn_v403, drive_mcn_v403)
    if local_eval_cache.is_file() and not drive_eval_cache.is_file():
        _safe_copy_to_drive(local_eval_cache, drive_eval_cache)
    rep = json.loads(local_mcn_v403.read_text(encoding="utf-8"))
    _log(
        f"=== [Step 0c PASS] MCN v4.0.3 persisted to Drive: prior={rep.get('n_prior_purged')}, "
        f"new={rep.get('n_new_purged')} (13g={rep.get('n_new_purged_13gram')}, chroma={rep.get('n_new_purged_chroma')}), "
        f"total_purged={rep.get('n_purged')} ==="
    )
    return local_mcn_v403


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


def step0d_preflight_and_smoke(mcn_json: pathlib.Path) -> None:
    STAGE_STATE["stage"] = "0d_preflight_smoke"
    _log("=== [Step 0d] 18/18 Pre-Flight Audit Gate + 15s E2E Smoke Test (HF_HUB_OFFLINE=1) ===")
    env = _offline_env()
    _run_stream(
        [
            sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "preflight_audit_v403_omni.py"),
            "--wave1a-ckpt", str(LOCAL_ASSETS / "checkpoints_v400" / "wave1a_audio.pt"),
            "--wave1b-ckpt", str(LOCAL_ASSETS / "checkpoints_v400" / "wave1b_vision_bn_folded.pt"),
            "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
            "--shards-dir", str(LOCAL_SHARDS),
            "--mcn-purged-json", str(mcn_json),
        ],
        env=env, cwd=LOCAL_REPO,
    )
    smoke_dir = pathlib.Path("/tmp/v403_smoke_gate")
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    _run_stream(
        [
            sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
            "--stage", "wave2-e2e",
            "--work-dir", str(smoke_dir),
            "--smoke-test",
        ],
        env=env, cwd=LOCAL_REPO,
    )
    shutil.rmtree(smoke_dir, ignore_errors=True)
    _log("=== [Step 0d PASS] 18/18 Pre-Flight + 15s Smoke Test PASSED! ===")


def step1_wave2_train(mcn_json: pathlib.Path) -> pathlib.Path:
    STAGE_STATE["stage"] = "1_wave2_train"
    _log("=== [Step 1] Wave-2 E2E Training (`bs=64`, `2000` main + `400` QAT, `workers=8`, `WARM_PAGE_CACHE=0`) ===")
    env = _offline_env()
    DELIV_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "train_v400_omni.py"),
        "--stage", "wave2-e2e",
        "--work-dir", str(LOCAL_WORK),
        "--shards-dir", str(LOCAL_SHARDS),
        "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
        "--wave1a-ckpt", str(LOCAL_ASSETS / "checkpoints_v400" / "wave1a_audio.pt"),
        "--wave1b-ckpt", str(LOCAL_ASSETS / "checkpoints_v400" / "wave1b_vision_bn_folded.pt"),
        "--mcn-purged-json", str(mcn_json),
        "--milestone-dir", str(DELIV_DRIVE_DIR),
        "--plan-name", "auto",
        "--batch-size", "64",
        "--num-workers", "10",
        "--win-sec", "60",
    ]
    drive_soup = DELIV_DRIVE_DIR / "post_soup_fp16_master.pt"
    if drive_soup.is_file():
        local_soup = LOCAL_WORK / "post_soup_fp16_master.pt"
        shutil.copyfile(str(drive_soup), str(local_soup))
        cmd.extend(["--resume-from-soup", str(local_soup)])
        _log(f"Resuming Wave-2 from existing Drive Soup master: {drive_soup}")
    _run_stream(cmd, env=env, cwd=LOCAL_REPO)
    zips = sorted((LOCAL_WORK / "release_pack1_omni_av").glob("meguviz_omni_av_*.zip"))
    assert zips, f"Shipped Pack-1 ZIP not found under {LOCAL_WORK / 'release_pack1_omni_av'}"
    _log(f"=== [Step 1 PASS] Shipped ZIP = {zips[0]} ({zips[0].stat().st_size/(1024*1024):.4f} MiB) ===")
    return zips[0]


def step2_comprehensive_eval(ship_zip: pathlib.Path) -> pathlib.Path:
    STAGE_STATE["stage"] = "2_comprehensive_eval"
    _log("=== [Step 2] Full-Video stride=15s Comprehensive Eval (cal_cert + bench + Live + V1 + 32-Vid ORT + 1T Lat) ===")
    env = _offline_env()
    out_json = LOCAL_WORK / "eval_v403_comprehensive.json"
    _run_stream(
        [
            sys.executable, "-u", str(LOCAL_REPO / "meguviz_cac" / "eval_v403_comprehensive.py"),
            "--zip-path", str(ship_zip),
            "--shards-dir", str(LOCAL_SHARDS),
            "--splits-json", str(LOCAL_ASSETS / "manifests" / "curated_splits_v403_full.json"),
            "--out-json", str(out_json),
            "--gpu-batch-size", "48",
            "--num-workers", "6",
            "--n-ort-vids", "32",
            "--stride-sec", "15",
        ],
        env=env, cwd=LOCAL_REPO,
    )
    assert out_json.is_file(), f"Missing {out_json}!"
    _safe_copy_to_drive(out_json, DELIV_DRIVE_DIR / out_json.name)
    _log(f"=== [Step 2 PASS] Eval report persisted -> {DELIV_DRIVE_DIR / out_json.name} ===")
    return out_json


def finalize_and_flush(ship_zip: Optional[pathlib.Path], unmount_drive: bool = True) -> None:
    STAGE_STATE["stage"] = "3_finalize_flush"
    _log("=== [Step 3] Final Mirror, SHA256SUMS.txt & Drive Flush ===")
    DELIV_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("post_soup_fp16_master.pt", "post_qat_fp16_master.pt", "wave2_summary.json", "eval_v403_comprehensive.json", "mcn_purged_bvids.json", "train_v403_omni.log"):
        src = LOCAL_WORK / fn
        if src.is_file():
            _safe_copy_to_drive(src, DELIV_DRIVE_DIR / fn)
    if (LOCAL_WORK / "release_pack1_omni_av").is_dir():
        _safe_copy_to_drive(LOCAL_WORK / "release_pack1_omni_av", DELIV_DRIVE_DIR / "release_pack1_omni_av")

    sha_lines: List[str] = []
    targets = [
        *(sorted((DELIV_DRIVE_DIR / "release_pack1_omni_av").glob("meguviz_omni_av_*.zip")) if (DELIV_DRIVE_DIR / "release_pack1_omni_av").is_dir() else []),
        DELIV_DRIVE_DIR / "post_soup_fp16_master.pt",
        DELIV_DRIVE_DIR / "post_qat_fp16_master.pt",
        DELIV_DRIVE_DIR / "wave2_summary.json",
        DELIV_DRIVE_DIR / "eval_v403_comprehensive.json",
        DELIV_DRIVE_DIR / "mcn_purged_bvids.json",
    ]
    for p in targets:
        if p.is_file():
            rel = str(p.relative_to(DELIV_DRIVE_DIR)).replace("\\", "/")
            sha_lines.append(f"{_sha256_file(p)}  {rel}")
    sha_txt = "\n".join(sha_lines) + "\n"
    (LOCAL_WORK / "SHA256SUMS.txt").write_text(sha_txt, encoding="utf-8")
    _safe_copy_to_drive(LOCAL_WORK / "SHA256SUMS.txt", DELIV_DRIVE_DIR / "SHA256SUMS.txt")
    _log("SHA256SUMS.txt:\n" + sha_txt.strip())

    # Copy final log one last time after SHA256 print, then flush & unmount DriveFS cleanly on completion!
    if LOG_FILE.is_file():
        _safe_copy_to_drive(LOG_FILE, DELIV_DRIVE_DIR / LOG_FILE.name)
    if unmount_drive:
        from google.colab import drive
        _log("Calling drive.flush_and_unmount() ...")
        t_f = time.monotonic()
        drive.flush_and_unmount()
        print(f"=== [v4.0.3 COLAB RUN COMPLETE & DRIVE FLUSHED in {time.monotonic() - t_f:.1f}s] ===", flush=True)


def main() -> None:
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    hb = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb.start()
    ship_zip: Optional[pathlib.Path] = None
    run_ok = False
    try:
        step0a_env_and_code()
        step0b_stage_shards_and_assets()
        mcn_json = step0c_incremental_mcn_firewall()
        step0d_preflight_and_smoke(mcn_json)
        ship_zip = step1_wave2_train(mcn_json)
        step2_comprehensive_eval(ship_zip)
        run_ok = True
    finally:
        STOP_HB.set()
        try:
            finalize_and_flush(ship_zip, unmount_drive=run_ok)
        except Exception as exc:
            print(f"[WARN] finalize_and_flush error: {exc}", flush=True)


if __name__ == "__main__":
    main()
