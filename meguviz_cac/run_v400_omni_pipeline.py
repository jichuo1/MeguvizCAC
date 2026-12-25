"""CompShare RTX PRO 6000 Blackwell (96GB, sm_120) Sequential 2-Wave Orchestrator for MeguvizCAC-Omni v4.0.

Enforces ALL Neon XHigh Red-Team Compute & Safety Contracts:
  - STRICTLY SEQUENTIAL: Pre-stage (NVMe mmap) -> Wave 1a Audio -> rm cache -> Wave 1b Vision (+ fuse_bn) -> Wave 2 E2E!
  - HARD NO-GO on concurrent dual-process Wave 1, dynamic FP8, and custom Rust bridge rebuilds.
  - Runs `<15s` Remote Pre-Flight Gate BEFORE formal extraction/training (NVMe >= 120 GB, sm_120 SDPA, L18 offline lock).
  - Crash-safe stage checkpoints + completion sentinel (`RUN_COMPLETE.json`) for immediate CompShare `instance stop` (L24).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent


def run_remote_preflight(work_dir: Path, min_nvme_gb: float = 120.0, smoke_only: bool = False) -> Dict[str, Any]:
    """<15s Remote GPU/NVMe/Offline-Lock Pre-Flight Gate (GO-5 / AQ-4)."""
    import torch

    report: Dict[str, Any] = {"ts": time.time(), "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report["gpu_name"] = props.name
        report["sm"] = f"sm_{props.major}{props.minor}"
        report["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        # Quick BF16 SDPA check
        q = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.isfinite(out).all(), "CUDA BF16 SDPA returned non-finite!"
        report["bf16_sdpa_ok"] = True

    work_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(str(work_dir))
    free_gb = round(disk.free / (1024 ** 3), 2)
    report["nvme_free_gb"] = free_gb
    if (not smoke_only) and free_gb < min_nvme_gb:
        raise RuntimeError(f"Insufficient NVMe free space at {work_dir}: {free_gb} GB < {min_nvme_gb} GB")

    # Run automated <5s Omni-CAC v4.0 preflight audit gate!
    cmd = [sys.executable, str(ROOT / "meguviz_cac" / "preflight_audit_v400_omni.py")]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"preflight_audit_v400_omni.py FAILED:\n{res.stdout}\n{res.stderr}")
    report["preflight_audit_v400"] = "PASS"
    return report


def _run_stage(cmd: List[str], label: str) -> float:
    t0 = time.perf_counter()
    print(f"\n>>> [Omni-v4.0 Orchestrator] START {label}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"[Omni-v4.0 Orchestrator] Stage {label} FAILED with exit={res.returncode}")
    dt = time.perf_counter() - t0
    print(f"<<< [Omni-v4.0 Orchestrator] DONE {label} in {dt:.1f}s", flush=True)
    return dt


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC-Omni v4.0 Sequential PRO 6000 Orchestrator")
    ap.add_argument("--work-dir", type=Path, required=True, help="NVMe work dir (NEVER /dev/shm!)")
    ap.add_argument("--shards-dir", type=Path, default=None, help="Staged WebDataset .tar shard dir")
    ap.add_argument("--splits-json", type=Path, default=None, help="curated_splits_v400.json path")
    ap.add_argument("--musan-npy", type=Path, default=None, help="Optional 16kHz FP16 MUSAN noise bank .npy")
    ap.add_argument("--qwen3-asr-dir", type=str, default="Qwen/Qwen3-ASR-1.7B-hf")
    ap.add_argument("--firered-vad-dir", type=Path, default=None)
    ap.add_argument("--siglip2-dir", type=str, default="google/siglip2-so400m-patch16-naflex")
    ap.add_argument("--plan-name", type=str, default="auto", choices=["auto", "av_105_u4", "av_112_u4", "av_120_u4"])
    ap.add_argument("--min-nvme-gb", type=float, default=120.0)
    ap.add_argument("--win-sec", type=int, default=60)
    ap.add_argument("--batch-size-w1a", type=int, default=16)
    ap.add_argument("--batch-size-w1b", type=int, default=32)
    ap.add_argument("--batch-size-w2", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else min(8, os.cpu_count() or 4)))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--qat-steps", type=int, default=None)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-mcn-audit", action="store_true")
    ap.add_argument("--keep-teacher-cache", action="store_true", help="Do not delete Wave-1a NVMe teacher cache after gate")
    ap.add_argument("--mock-teachers", action="store_true", help="Use local mock teachers for real-tar E2E verification")
    ap.add_argument("--smoke-test", action="store_true", help="Run <15s end-to-end synthetic smoke verification")
    args = ap.parse_args()

    t_all = time.perf_counter()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale completion sentinel before running so a crash can NEVER masquerade as COMPLETE!
    stale_sentinel = work_dir / "RUN_COMPLETE.json"
    if stale_sentinel.exists():
        stale_sentinel.unlink()

    pf = run_remote_preflight(work_dir, min_nvme_gb=args.min_nvme_gb, smoke_only=(args.smoke_test or args.mock_teachers))
    (work_dir / "preflight_report.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")

    train_py = str(ROOT / "meguviz_cac" / "train_v400_omni.py")
    timings: Dict[str, float] = {}

    if args.smoke_test:
        timings["smoke_all"] = _run_stage(
            [sys.executable, train_py, "--stage", "all", "--work-dir", str(work_dir), "--plan-name", args.plan_name, "--smoke-test"],
            "SMOKE-ALL (Wave 1a -> Wave 1b + BN-Fold -> Wave 2 + Soup + QAT + LARDO + EVT + Export)",
        )
    else:
        assert args.shards_dir is not None and args.shards_dir.exists(), "Formal run requires --shards-dir!"
        common_extra: List[str] = ["--shards-dir", str(args.shards_dir)]
        if args.splits_json is not None:
            common_extra.extend(["--splits-json", str(args.splits_json)])
        if args.mock_teachers:
            common_extra.append("--mock-teachers")

        # STRICT ANTI-LEAKAGE ORDER: Stage-2 MCN Audit runs BEFORE teacher extraction / Wave 1a / Wave 1b / Wave 2!
        if (not args.skip_mcn_audit) and args.splits_json is not None and not (work_dir / "mcn_purged_bvids.json").exists():
            timings["stage2_mcn_audit"] = _run_stage(
                [sys.executable, train_py, "--stage", "audit-mcn-leak", "--work-dir", str(work_dir), "--qwen3-asr-dir", args.qwen3_asr_dir, *common_extra],
                "Stage-2 Post-ASR 13-gram + Chroma MCN Leak Firewall (PRE-WAVE-1!)",
            )

        # Crash-resume sentinels (P1-1 / P1-3): NEVER re-run extraction or Wave 1a if `wave1a_audio.pt` already exists
        # (even after `--auto-clean-cache` deleted `teacher_bank/`!) and NEVER re-run Wave 1b if `wave1b_vision_bn_folded.pt` exists!
        w1a_done = (work_dir / "wave1a_audio.pt").is_file()
        w1b_done = (work_dir / "wave1b_vision_bn_folded.pt").is_file()

        if (not w1a_done) and (not args.skip_extract) and not (work_dir / "teacher_bank" / "index.json").exists():
            ext_cmd = [
                sys.executable, train_py, "--stage", "extract-teachers", "--work-dir", str(work_dir),
                "--qwen3-asr-dir", args.qwen3_asr_dir, *common_extra,
            ]
            if args.firered_vad_dir is not None:
                ext_cmd.extend(["--firered-vad-dir", str(args.firered_vad_dir)])
            timings["prestage_extract"] = _run_stage(
                ext_cmd,
                "Pre-Stage (Qwen3-ASR-1.7B AuT 26:25 -> 512-d PCA NVMe + FireRedVAD)",
            )

        if not w1a_done:
            w1a_cmd = [
                sys.executable, train_py, "--stage", "wave1a-audio",
                "--work-dir", str(work_dir), "--shards-dir", str(args.shards_dir),
                "--batch-size", str(args.batch_size_w1a), "--num-workers", str(args.num_workers),
            ]
            if args.max_steps is not None:
                w1a_cmd.extend(["--max-steps", str(args.max_steps)])
            if args.musan_npy is not None:
                w1a_cmd.extend(["--musan-npy", str(args.musan_npy)])
            if not args.keep_teacher_cache:
                w1a_cmd.append("--auto-clean-cache")
            timings["wave1a_audio"] = _run_stage(w1a_cmd, "Wave 1a (Audio Pure BF16)")
        else:
            print(">>> [Omni-v4.0 Orchestrator] RESUME-SKIP Pre-Stage & Wave 1a (wave1a_audio.pt exists)", flush=True)

        if not w1b_done:
            w1b_cmd = [
                sys.executable, train_py, "--stage", "wave1b-vision",
                "--work-dir", str(work_dir), "--siglip2-dir", args.siglip2_dir,
                "--batch-size", str(args.batch_size_w1b), "--num-workers", str(args.num_workers),
                *common_extra,
            ]
            if args.max_steps is not None:
                w1b_cmd.extend(["--max-steps", str(args.max_steps)])
            timings["wave1b_vision"] = _run_stage(
                w1b_cmd,
                "Wave 1b (Vision + Online SigLIP 2 NaFlex + Mixed-Res BN Recal + L8 BN Fold)",
            )
        else:
            print(">>> [Omni-v4.0 Orchestrator] RESUME-SKIP Wave 1b (wave1b_vision_bn_folded.pt exists)", flush=True)

        w2_cmd = [
            sys.executable, train_py, "--stage", "wave2-e2e",
            "--work-dir", str(work_dir), "--plan-name", args.plan_name,
            "--shards-dir", str(args.shards_dir),
            "--batch-size", str(args.batch_size_w2), "--win-sec", str(args.win_sec),
            "--num-workers", str(args.num_workers),
        ]
        if args.max_steps is not None:
            w2_cmd.extend(["--max-steps", str(args.max_steps)])
        if args.qat_steps is not None:
            w2_cmd.extend(["--qat-steps", str(args.qat_steps)])
        if args.splits_json is not None:
            w2_cmd.extend(["--splits-json", str(args.splits_json)])
        if args.musan_npy is not None:
            w2_cmd.extend(["--musan-npy", str(args.musan_npy)])
        timings["wave2_e2e"] = _run_stage(w2_cmd, "Wave 2 (Scheme A E2E + BN-Free Soup + 3-Tier LARDO + Pure-BF16 STE-QAT + EVT + Export)")

    sentinel = {
        "status": "COMPLETE",
        "smoke_test": bool(args.smoke_test),
        "plan_name": args.plan_name,
        "total_sec": round(time.perf_counter() - t_all, 2),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "preflight": pf,
    }
    (work_dir / "RUN_COMPLETE.json").write_text(json.dumps(sentinel, indent=2), encoding="utf-8")
    print(f"\n=== [Omni-v4.0 Orchestrator] COMPLETE in {sentinel['total_sec']:.2f}s (ready for verify & instance stop!) ===")


if __name__ == "__main__":
    main()
