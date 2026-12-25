"""MeguvizCAC v3.2.0 Declarative Pipeline Orchestrator & L35 Idempotent Receipt Runner.

Replaces fragile ad-hoc bash scripts with a single declarative `recipe.json` workflow:
  - Hardware auto-profiling via `tensorleap_backbone.recommend_v320_hw_profile()`
    (AutoDL RTX PRO 6000 96GB Blackwell -> `micro_bs=256, grad_accum=1, mine_bs=512,
     pauc_bank_cap=32768, backbone=bf16`; 48G -> `128x2`; 16-24G -> `64x4`).
  - L35 atomic stage receipts (`stage_<id>.done.json` via `.tmp -> os.replace`) with
    recipe SHA-256 + stage command hash so interrupted runs resume idempotently without
    re-running verified stages or overwriting executing scripts.
  - Built-in `--dump-default-recipes <dir>` emitting ready-to-run `wave1_ablation_recipe.json`
    and `wave2_flagship_recipe.json` aligned to `v320_blueprint.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tensorleap_backbone import recommend_v320_hw_profile
from .v320_spec import (
    BOOTABLE_FILE_ALLOWLIST_V320,
    BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
    MAX_BOOTABLE_ZIP_MIB,
    V320_ARCH_NAME,
)


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_stage_receipt_atomic(
    receipt_path: Path,
    stage_id: str,
    stage_hash: str,
    status: str = "DONE",
    metrics: Optional[Dict[str, Any]] = None,
    artifacts: Optional[List[str]] = None,
    elapsed_s: float = 0.0,
) -> Dict[str, Any]:
    """L35 atomic receipt write (`tmp -> os.replace`) preventing corrupt or stale markers."""
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "MEGUVIZ_V320_STAGE_RECEIPT_L35",
        "stage_id": stage_id,
        "stage_hash": stage_hash,
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(float(elapsed_s), 2),
        "metrics": metrics or {},
        "artifacts": artifacts or [],
    }
    tmp = receipt_path.with_suffix(receipt_path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_path)
    return payload


def read_valid_stage_receipt(receipt_path: Path, expected_stage_hash: str) -> Optional[Dict[str, Any]]:
    """Return parsed receipt ONLY if `status == 'DONE'` and `stage_hash` matches current recipe."""
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("status") != "DONE":
        return None
    if data.get("stage_hash") != expected_stage_hash:
        return None
    # Verify all declared artifacts exist
    for art in data.get("artifacts", []):
        if not Path(art).exists():
            return None
    return data


def resolve_stage_command(
    cmd_template: List[str],
    vars_map: Dict[str, str],
) -> List[str]:
    out: List[str] = []
    for tok in cmd_template:
        val = str(tok)
        for k, v in vars_map.items():
            val = val.replace("{" + k + "}", str(v))
        out.append(val)
    return out


def build_default_wave1_recipe() -> Dict[str, Any]:
    """Wave 1 Fast Architecture & Paradigm Ablation Recipe (~45m on RTX PRO 6000)."""
    return {
        "schema": "MEGUVIZ_V320_RECIPE_V1",
        "wave": "wave1_ablation",
        "arch": V320_ARCH_NAME,
        "target_zip_mib": MAX_BOOTABLE_ZIP_MIB,
        "non_mgvz_overhead_mib": BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
        "allowlist": list(BOOTABLE_FILE_ALLOWLIST_V320),
        "stages": [
            {
                "id": "01_preflight_14gates",
                "cmd": ["{python}", "meguviz_cac/preflight_audit_v320_full.py"],
                "expected_artifacts": [],
            },
            {
                "id": "02_data_gate",
                "cmd": [
                    "{python}", "-m", "meguviz_cac.v320_data_gate",
                    "--train-jsonl", "{train_jsonl}",
                    "--cal-jsonl", "{cal_jsonl}",
                    "--cal-q3-patch", "{cal_q3_patch}",
                    "--out-dir", "{work_dir}/data_gated",
                ],
                "expected_artifacts": ["{work_dir}/data_gated/v320_data_gate_report.json"],
            },
            {
                "id": "03_wave1_ablation_s2b",
                "cmd": [
                    "{python}", "-m", "meguviz_cac.train_v230_prism_hybrid",
                    "--arch", V320_ARCH_NAME,
                    "--tag", "v3.2.0-Wave1-Ablation",
                    "--data-dir", "{data_dir}",
                    "--train-file", "{train_file}",
                    "--cal-file", "{cal_file}",
                    "--cf-file", "{cf_file}",
                    "--teacher-assets-dir", "{assets_dir}",
                    "--bridge-caches", "{bridge_caches}",
                    "--out-dir", "{work_dir}/wave1_ablation",
                    "--tensorleap-backbone", "{hw_backbone}",
                    "--tensorleap-tail-bf16",
                    "--batch-size", "{hw_micro_bs}",
                    "--grad-accum", "{hw_grad_accum}",
                    "--mine-bs", "{hw_mine_bs}",
                    "--v320-sampler",
                    "--pareto-sel",
                    "--e1-in-cool",
                    "--pure-fp16-qat",
                    "--pauc-w", "0.28",
                    "--rank-kd-w", "0.22",
                    "--pr-pauc-w", "0.24",
                    "--pr-rkd-w", "0.20",
                    "--pr-hn-cap-w", "0.08",
                    "--hu-logit-cap-w", "0.06",
                    "--pauc-bank-w", "0.22",
                    "--pauc-bank-cap", "{hw_pauc_bank_cap}",
                    "--multi-ema", "0.992,0.996,0.9985",
                    "--jepa-aux-w", "0.18",
                    "--q-noise-kappa", "0.30",
                    "--qat-sam-rho", "0.02",
                    "--l37-max-q3-gap", "0.75",
                    "--s2b-steps", "2400",
                    "--s2c-steps", "600",
                    "--qat-steps", "600",
                    "--eval-every", "400",
                ],
                "expected_artifacts": ["{work_dir}/wave1_ablation/v3.2.0-Wave1-Ablation_fp16_master.pt"],
            },
        ],
    }


def build_default_wave2_recipe() -> Dict[str, Any]:
    """Wave 2 Single-King Flagship Recipe (1 Base + 4 Basin Specialists -> L36 -> Block-Soup+TIES -> Wave0B -> Meta-V2.5)."""
    return {
        "schema": "MEGUVIZ_V320_RECIPE_V1",
        "wave": "wave2_flagship",
        "arch": V320_ARCH_NAME,
        "target_zip_mib": MAX_BOOTABLE_ZIP_MIB,
        "non_mgvz_overhead_mib": BOOTABLE_ZIP_NON_MGVZ_OVERHEAD_MIB,
        "allowlist": list(BOOTABLE_FILE_ALLOWLIST_V320),
        "stages": [
            {
                "id": "01_preflight_14gates",
                "cmd": ["{python}", "meguviz_cac/preflight_audit_v320_full.py"],
                "expected_artifacts": [],
            },
            {
                "id": "02_data_gate",
                "cmd": [
                    "{python}", "-m", "meguviz_cac.v320_data_gate",
                    "--train-jsonl", "{train_jsonl}",
                    "--cal-jsonl", "{cal_jsonl}",
                    "--cal-q3-patch", "{cal_q3_patch}",
                    "--out-dir", "{work_dir}/data_gated",
                ],
                "expected_artifacts": ["{work_dir}/data_gated/v320_data_gate_report.json"],
            },
            {
                "id": "03_base_v320_train",
                "cmd": [
                    "{python}", "-m", "meguviz_cac.train_v230_prism_hybrid",
                    "--arch", V320_ARCH_NAME,
                    "--tag", "v3.2.0-Base",
                    "--data-dir", "{data_dir}",
                    "--train-file", "{train_file}",
                    "--cal-file", "{cal_file}",
                    "--cf-file", "{cf_file}",
                    "--teacher-assets-dir", "{assets_dir}",
                    "--bridge-caches", "{bridge_caches}",
                    "--out-dir", "{work_dir}/base",
                    "--tensorleap-backbone", "{hw_backbone}",
                    "--tensorleap-tail-bf16",
                    "--batch-size", "{hw_micro_bs}",
                    "--grad-accum", "{hw_grad_accum}",
                    "--mine-bs", "{hw_mine_bs}",
                    "--v320-sampler",
                    "--pareto-sel",
                    "--e1-in-cool",
                    "--pure-fp16-qat",
                    "--mine-hard-errors",
                    "--pauc-w", "0.30",
                    "--rank-kd-w", "0.24",
                    "--pr-pauc-w", "0.28",
                    "--pr-rkd-w", "0.22",
                    "--pr-hn-cap-w", "0.08",
                    "--hu-logit-cap-w", "0.06",
                    "--pauc-bank-w", "0.24",
                    "--pauc-bank-cap", "{hw_pauc_bank_cap}",
                    "--multi-ema", "0.992,0.996,0.9985",
                    "--jepa-aux-w", "0.20",
                    "--q-noise-kappa", "0.35",
                    "--qat-sam-rho", "0.025",
                    "--l37-max-q3-gap", "0.75",
                    "--s2b-steps", "5200",
                    "--s2c-steps", "1200",
                    "--qat-steps", "1000",
                    "--eval-every", "400",
                ],
                "expected_artifacts": ["{work_dir}/base/v3.2.0-Base_fp16_master.pt"],
            },
        ],
    }


def run_recipe(
    recipe_path: Path,
    work_dir: Path,
    vars_override: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    hw = recommend_v320_hw_profile()
    vars_map: Dict[str, str] = {
        "python": sys.executable,
        "work_dir": str(work_dir),
        "hw_tier": str(hw.get("tier", "cpu")),
        "hw_backbone": str(hw.get("backbone", "off")),
        "hw_micro_bs": str(hw.get("micro_bs", 32)),
        "hw_grad_accum": str(hw.get("grad_accum", 8)),
        "hw_mine_bs": str(hw.get("mine_bs", 128)),
        "hw_pauc_bank_cap": str(hw.get("pauc_bank_cap", 16384)),
        "data_dir": "exports/v320_final_train_pack_20261214",
        "train_file": "v320_master_train_512k_clean.jsonl.gz",
        "cal_file": "v320_cal_vidguard_30k_clean.jsonl.gz",
        "cf_file": "v320_cf_pairs_21k_clean.jsonl.gz",
        "assets_dir": "/root/autodl-tmp/v310_work/assets",
        "bridge_caches": "/root/autodl-tmp/v310_work/bridges_v320/qwen3_4b_v320_oof.npz",
        "train_jsonl": "exports/v320_final_train_pack_20261214/v320_master_train_512k_clean.jsonl.gz",
        "cal_jsonl": "exports/v320_final_train_pack_20261214/v320_cal_vidguard_30k_clean.jsonl.gz",
        "cal_q3_patch": "exports/v320_cal_q3_audit_20261211/v320_cal_q3_audit_patch.json",
    }
    if vars_override:
        vars_map.update(vars_override)

    receipt_dir = work_dir / "receipts"
    summary_stages: List[Dict[str, Any]] = []

    for st in recipe.get("stages", []):
        sid = str(st["id"])
        cmd = resolve_stage_command(st["cmd"], vars_map)
        exp_arts = resolve_stage_command(st.get("expected_artifacts", []), vars_map)
        shash = _sha256_obj({"id": sid, "cmd": cmd, "arch": recipe.get("arch")})
        rpath = receipt_dir / f"stage_{sid}.done.json"

        existing = None if force else read_valid_stage_receipt(rpath, shash)
        if existing is not None:
            print(f"[L35 SKIP] {sid} already DONE (hash={shash[:10]})", flush=True)
            summary_stages.append({"id": sid, "action": "skipped_receipt_hit", "hash": shash[:12]})
            continue

        print(f"[RUN] {sid} | hw={hw.get('tier')} | cmd={' '.join(cmd)}", flush=True)
        if dry_run:
            summary_stages.append({"id": sid, "action": "dry_run", "cmd": cmd, "hash": shash[:12]})
            continue

        t0 = time.time()
        proc = subprocess.run(cmd, check=False)
        dt = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Stage {sid} failed with exit code {proc.returncode} after {dt:.1f}s")
        for art in exp_arts:
            if not Path(art).exists():
                raise RuntimeError(f"Stage {sid} exited 0 but missing expected artifact: {art}")
        write_stage_receipt_atomic(rpath, sid, shash, status="DONE", artifacts=exp_arts, elapsed_s=dt)
        summary_stages.append({"id": sid, "action": "executed", "elapsed_s": round(dt, 2), "hash": shash[:12]})

    return {"wave": recipe.get("wave"), "hw_profile": hw, "stages": summary_stages}


def main() -> None:
    ap = argparse.ArgumentParser(description="MeguvizCAC v3.2.0 Declarative Pipeline Orchestrator (L35)")
    ap.add_argument("--recipe", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("scratch/v320_work"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dump-default-recipes", type=Path, default=None)
    ap.add_argument("--var", action="append", default=[], help="KEY=VALUE overrides")
    args = ap.parse_args()

    if args.dump_default_recipes is not None:
        args.dump_default_recipes.mkdir(parents=True, exist_ok=True)
        w1 = args.dump_default_recipes / "wave1_ablation_recipe.json"
        w2 = args.dump_default_recipes / "wave2_flagship_recipe.json"
        w1.write_text(json.dumps(build_default_wave1_recipe(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        w2.write_text(json.dumps(build_default_wave2_recipe(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[RECIPES WRITTEN] {w1} & {w2}", flush=True)
        return

    assert args.recipe is not None, "Pass --recipe <path> or --dump-default-recipes <dir>"
    vmap: Dict[str, str] = {}
    for item in args.var:
        if "=" in item:
            k, v = item.split("=", 1)
            vmap[k.strip()] = v.strip()
    rep = run_recipe(args.recipe, args.work_dir, vars_override=vmap, dry_run=args.dry_run, force=args.force)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
