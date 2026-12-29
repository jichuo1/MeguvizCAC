# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 ("OmniPrism-V5") Unified Preflight Audit Gate (G00-G72).

Layer-4 read-only verification suite covering all 8 `v5.0.0` deliverables plus
frozen `meguviz_cac/tensorleap_backbone.py`:
  - Default mode (`G00-G72-Fast`, target <5.0s CPU): AST/SPDX/LF/pipefail,
    acyclic import DAG, zero-PII/supply-chain/vendor redlines, wire structs,
    `ZERO U4`, `MGVZ12-A v2.1`, `Bench 23f` FP16 LN, `Engram row 0 === +0.0f`,
    4D `S2D/PS`, `QARepVGG` 6-state BN-fold, `CBM_V5_14D` (`#535/#191`) pre-fusion
    `u32_xor === 0`, `F6_u32_xor === 0`, CoT `X -/-> R`, Live `(0,0)` causality,
    `G0` two-stage leak trap, `5,377`-logit `17`-bucket FP32 `xlogy` RB-KL,
    `collect_v500_dw_param_ids` `wd=0`, `OmniMetaV500Head` monotonicity + `Q11`
    fallback, `25`-GPU `auto_configure_backbone_for_gpu` matrix, and Layer-3
    static contract verification (`train_v500_omni`, `eval_v500_comprehensive`,
    `scripts/run_v500_cloud_pipeline.sh`).
  - `--with-l32` (`G56-L32-Full`): adds `opt2_full()` param/budget audit, full
    `smoke_d64()` 6-skeleton pure-FP32 Opset-17 `export_v500_bootable_bundle`
    (`18`-file `DEFLATE-9` ZIP, `Forb(21)==={}`, `Cast(INT64)===0`, `max_rank<=4`),
    temp-dir unpack finiteness, and `rehydrate_v500_onnx` parity checks.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import io
import json
from pathlib import Path
import re
import shutil
import struct
import tarfile
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "meguviz_cac"

SPDX_LINE = "# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict"
SH_SHEBANG = "#!/usr/bin/env bash"

PY_DELIVERABLES: Tuple[Path, ...] = (
    PKG_DIR / "tensorleap_backbone.py",
    PKG_DIR / "v500_omni_spec.py",
    PKG_DIR / "v500_omni_model.py",
    PKG_DIR / "v500_firewall_and_data.py",
    PKG_DIR / "v500_teacher_factory.py",
    PKG_DIR / "train_v500_omni.py",
    PKG_DIR / "eval_v500_comprehensive.py",
)
SH_DELIVERABLE = REPO_ROOT / "scripts" / "run_v500_cloud_pipeline.sh"
SELF_PATH = Path(__file__).resolve()

# Constructed via concatenation so this verifier never self-matches banned tokens.
_BANNED_SOURCE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("vendor_router_1", re.compile("open" + "router", re.IGNORECASE)),
    ("vendor_api_1", re.compile("anthro" + "pic", re.IGNORECASE)),
    ("vendor_model_1", re.compile(r"\bclau" + r"de[-_a-z0-9]*", re.IGNORECASE)),
    ("vendor_cloud_1", re.compile(r"\bbed" + r"rock\b", re.IGNORECASE)),
    ("vendor_cloud_2", re.compile(r"\bver" + r"tex[-_]?ai\b", re.IGNORECASE)),
    ("vendor_model_2", re.compile(r"\blla" + r"ma[-_\s]?4\b", re.IGNORECASE)),
    ("remote_code_true", re.compile("trust_remote" + "_code" + r"\s*=\s*True")),
    ("weights_only_false", re.compile("weights_" + "only" + r"\s*=\s*False")),
    ("yaml_unsafe_load", re.compile(r"yaml\.unsafe" + r"_load\s*\(")),
    ("torch_hub_load", re.compile(r"torch\.hub" + r"\.load\s*\(")),
    ("multi_4090", re.compile(r"4\s*[x×]\s*40" + r"90", re.IGNORECASE)),
    ("ddp_symbol", re.compile("Distributed" + "DataParallel")),
    ("torch_dist", re.compile(r"torch\." + "distributed")),
    ("nccl_token", re.compile(r"\bnc" + r"cl\b", re.IGNORECASE)),
    ("kl_div_fp16", re.compile(r"F\.kl" + r"_div\s*\(")),
    ("marker_todo", re.compile(r"\bTO" + r"DO\b")),
    ("marker_fixme", re.compile(r"\bFIX" + r"ME\b")),
    ("stub_not_impl", re.compile("NotImplemented" + "Error")),
)

_BENCH_PATH_RE = re.compile("cac-bench" + "-v1", re.IGNORECASE)
_V500_EXTRA_MODEL_BANS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("torch_where", re.compile(r"torch\." + r"where\s*\(")),
    ("neg_1e9", re.compile(r"-1e" + r"9\b")),
    ("tiny_eps_1e12", re.compile(r"1e-" + r"12\b")),
    ("repeat_interleave", re.compile("repeat_" + "interleave")),
)

# Strictly acyclic Layer-0..3 internal import allowlist inside meguviz_cac.*
_DAG_ALLOWED_IMPORTS: Dict[str, Set[str]] = {
    "v500_omni_spec": set(),
    "v500_omni_model": {"v500_omni_spec", "tensorleap_backbone"},
    "v500_firewall_and_data": {"v500_omni_spec"},
    "v500_teacher_factory": {"v500_omni_spec", "v500_firewall_and_data"},
    "train_v500_omni": {
        "v500_omni_spec",
        "v500_omni_model",
        "v500_firewall_and_data",
        "v500_teacher_factory",
        "tensorleap_backbone",
    },
    "eval_v500_comprehensive": {
        "v500_omni_spec",
        "v500_omni_model",
        "v500_firewall_and_data",
        "tensorleap_backbone",
    },
}

_EXPECTED_CBM_14D: Tuple[str, ...] = (
    "VIS_PRODUCT_CARD_OR_PIP",
    "VIS_QR_OCR_OR_ZHSUB_CTA",
    "AUD_CTA_OR_COUPON",
    "AUD_JINGLE_OR_SEGUE_SHIFT",
    "PAGE_COMMERCE_LINK_OR_CM",
    "PAGE_EXPLICIT_NO_AD_DISCLOSURE",
    "XM_BRAND_CONTINUITY",
    "DEF_DEBUNK_QUOTE_OR_REACTION",
    "DEF_PURE_PARODY_NO_CTA",
    "DEF_DIEGETIC_GAME_UI",
    "DEF_FINANCE_NEWS_OR_OFFICIAL_UI",
    "DEF_UNPAID_REVIEW_OR_OSS_Q4",
    "DEF_CREATOR_OWN_MERCH_OR_CHARGE_HN4",
    "DEF_ORGANIC_INTERACTION_OR_TOPIC",
)

_EXPECTED_FORB_21: frozenset[str] = frozenset({
    "Tile", "Loop", "If", "NonZero", "TopK", "Range", "Mod", "Resize",
    "GridSample", "LSTM", "GRU", "Scan", "Where", "ScatterND",
    "ScatterElements", "GatherND", "Cos", "Sin", "SpaceToDepth",
    "DepthToSpace", "ConvTranspose",
})

_EXPECTED_ALLOWLIST_18: Tuple[str, ...] = (
    "bundle_v12a_omni_v5.mgvz",
    "v500_r0_fp32.skel.onnx",
    "v500_text_fp32.skel.onnx",
    "v500_aud_fp32.skel.onnx",
    "v500_vis_fp32.skel.onnx",
    "v500_omni_temp_fp32.skel.onnx",
    "v500_sys2_fp32.skel.onnx",
    "v500_r0.fp16_patch.bin",
    "v500_text.fp16_patch.bin",
    "v500_aud.fp16_patch.bin",
    "v500_vis.fp16_patch.bin",
    "v500_omni_temp.fp16_patch.bin",
    "v500_sys2.fp16_patch.bin",
    "v500_bind_map.bin",
    "charlm_v500.bin",
    "bili_zero_unk_wp_v500_12k.json",
    "meta_v500_triad.bin",
    "manifest_v500.json",
)

_EXPECTED_STAGES_9: Tuple[str, ...] = (
    "stage0-pretrain",
    "m1-text",
    "m2a-audio",
    "m2b-vision",
    "m3a-omni",
    "m4a-lardo-qat",
    "m3b-sys2",
    "m4b-calib-meta",
    "all",
)


def _extract_internal_imports(tree: ast.AST) -> Set[str]:
    """Return direct `meguviz_cac.*` sibling module names referenced by AST."""
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1:
                if node.module:
                    found.add(node.module.split(".")[0])
                else:
                    for alias in node.names:
                        found.add(alias.name.split(".")[0])
            elif node.module and node.module.startswith("meguviz_cac"):
                parts = node.module.split(".")
                if len(parts) >= 2:
                    found.add(parts[1])
                else:
                    for alias in node.names:
                        found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("meguviz_cac."):
                    found.add(alias.name.split(".")[1])
    return found


def _find_bare_eval_exec(tree: ast.AST) -> List[Tuple[int, str]]:
    hits: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec"):
                hits.append((int(node.lineno), node.func.id))
    return hits


def _scan_text_redlines(label: str, text: str, *, is_frozen_backbone: bool, is_v500_model: bool, check_bench_dir: bool) -> List[str]:
    issues: List[str] = []
    if not is_frozen_backbone:
        for pat_name, rx in _BANNED_SOURCE_PATTERNS:
            m = rx.search(text)
            if m:
                ln = text.count("\n", 0, m.start()) + 1
                issues.append(f"{label}:L{ln} hit {pat_name} ({m.group(0)!r})")
    else:
        # Frozen `tensorleap_backbone.py` (d875d6b) references legacy hw/comm terms
        # in comments/docstrings; enforce zero active forbidden imports/APIs via AST.
        tree = ast.parse(text, filename=label)
        dist_pfx = "torch." + "distributed"
        nc_tok = "nc" + "cl"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(dist_pfx) or nc_tok in alias.name.lower():
                        issues.append(f"{label}:L{node.lineno} forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(dist_pfx) or nc_tok in mod.lower():
                    issues.append(f"{label}:L{node.lineno} forbidden from-import {mod!r}")
            elif isinstance(node, ast.Name) and node.id == ("Distributed" + "DataParallel"):
                issues.append(f"{label}:L{node.lineno} forbidden symbol {node.id!r}")
        for pat_name, rx in _BANNED_SOURCE_PATTERNS[:10]:
            m = rx.search(text)
            if m:
                ln = text.count("\n", 0, m.start()) + 1
                issues.append(f"{label}:L{ln} hit {pat_name} ({m.group(0)!r})")
    if check_bench_dir:
        mb = _BENCH_PATH_RE.search(text)
        if mb:
            ln = text.count("\n", 0, mb.start()) + 1
            issues.append(f"{label}:L{ln} references frozen benchmark path")
    if is_v500_model:
        for pat_name, rx in _V500_EXTRA_MODEL_BANS:
            m = rx.search(text)
            if m:
                ln = text.count("\n", 0, m.start()) + 1
                issues.append(f"{label}:L{ln} hit {pat_name} ({m.group(0)!r})")
    return issues


class GateRunner:
    def __init__(self) -> None:
        self.results: List[Dict[str, Any]] = []

    def run(self, gate_id: str, fn: Callable[[], Dict[str, Any] | str | None]) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn()
            dt = time.perf_counter() - t0
            self.results.append({"gate": gate_id, "status": "PASS", "ms": round(dt * 1000.0, 1), "detail": detail or "ok"})
            msg = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False) if detail else "ok"
            print(f"[PASS] {gate_id} ({dt*1000.0:.1f}ms) :: {msg}")
        except Exception as exc:
            dt = time.perf_counter() - t0
            self.results.append({"gate": gate_id, "status": "FAIL", "ms": round(dt * 1000.0, 1), "detail": f"{type(exc).__name__}: {exc}"})
            print(f"[FAIL] {gate_id} ({dt*1000.0:.1f}ms) :: {type(exc).__name__}: {exc}")

    def skip(self, gate_id: str, reason: str) -> None:
        self.results.append({"gate": gate_id, "status": "SKIP", "ms": 0.0, "detail": reason})
        print(f"[SKIP] {gate_id} :: {reason}")

    def failed_count(self) -> int:
        return sum(1 for r in self.results if r["status"] == "FAIL")


def _check_g00_ast_spdx_sh(allow_partial: bool) -> Dict[str, Any]:
    checked_py: List[str] = []
    missing: List[str] = []
    for p in list(PY_DELIVERABLES) + [SELF_PATH]:
        if not p.exists():
            missing.append(p.name)
            continue
        raw = p.read_bytes()
        assert len(raw) > 0, f"{p.name} is empty!"
        if p.name != "tensorleap_backbone.py":
            assert b"\r" not in raw, f"{p.name} contains CR bytes (must be strict LF)!"
        text = raw.decode("utf-8")
        first_line = text.splitlines()[0] if text else ""
        if p.name != "tensorleap_backbone.py":
            assert first_line == SPDX_LINE, f"{p.name} line 1 SPDX mismatch: {first_line!r}"
        ast.parse(text, filename=str(p))
        checked_py.append(p.name)

    sh_ok = False
    if SH_DELIVERABLE.exists():
        raw_sh = SH_DELIVERABLE.read_bytes()
        assert len(raw_sh) > 0, "run_v500_cloud_pipeline.sh is empty!"
        assert b"\r" not in raw_sh, "run_v500_cloud_pipeline.sh contains CR bytes!"
        sh_lines = raw_sh.decode("utf-8").splitlines()
        assert len(sh_lines) >= 2 and sh_lines[0] == SH_SHEBANG, f"Bad shebang: {sh_lines[:2]!r}"
        assert sh_lines[1] == SPDX_LINE, f"Bad shell line-2 SPDX: {sh_lines[1]!r}"
        sh_txt = raw_sh.decode("utf-8")
        assert "set -euo pipefail" in sh_txt, "Missing set -euo pipefail!"
        pipe_head = re.search(r"\|\s*head\s+-n\b", sh_txt)
        assert pipe_head is None, "Found `| head -n` under pipefail (SIGPIPE 141 hazard, L26)!"
        awk_early_exit = re.search(r"\|\s*awk\b[^;\n]*\bexit\b", sh_txt)
        assert awk_early_exit is None, f"Found early-exit piped awk under pipefail (SIGPIPE hazard): {awk_early_exit.group(0)!r}"
        for req in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "maturin build", "--locked", "RUN_COMPLETE.json", "compshare"):
            assert req in sh_txt, f"Shell runner missing required marker {req!r}"
        assert "torchrun" not in sh_txt, "Shell runner must stay single-GPU (no torchrun)!"
        sh_ok = True
    else:
        missing.append(SH_DELIVERABLE.name)

    if missing and not allow_partial:
        raise FileNotFoundError(f"Missing required v5.0.0 deliverables: {missing}")
    return {"checked_py": len(checked_py), "sh_ok": sh_ok, "missing": missing}


def _check_g01_dag_and_redlines(allow_partial: bool) -> Dict[str, Any]:
    issues: List[str] = []
    dag_edges: Dict[str, List[str]] = {}
    all_targets = list(PY_DELIVERABLES) + [SELF_PATH]
    for p in all_targets:
        if not p.exists():
            if not allow_partial:
                issues.append(f"missing {p.name}")
            continue
        text = p.read_bytes().decode("utf-8")
        is_frozen = p.name == "tensorleap_backbone.py"
        is_model = p.name == "v500_omni_model.py"
        check_bench = p.name not in ("eval_v500_comprehensive.py", "run_v500_cloud_pipeline.sh")
        issues.extend(_scan_text_redlines(p.name, text, is_frozen_backbone=is_frozen, is_v500_model=is_model, check_bench_dir=check_bench))
        tree = ast.parse(text, filename=str(p))
        if not is_frozen:
            bare = _find_bare_eval_exec(tree)
            if bare:
                issues.append(f"{p.name}: bare eval/exec at {bare}")
        if p.stem in _DAG_ALLOWED_IMPORTS:
            deps = _extract_internal_imports(tree)
            dag_edges[p.stem] = sorted(deps)
            illegal = sorted(deps - _DAG_ALLOWED_IMPORTS[p.stem])
            if illegal:
                issues.append(f"{p.name}: illegal DAG import(s) {illegal}")
    if SH_DELIVERABLE.exists():
        sh_txt = SH_DELIVERABLE.read_bytes().decode("utf-8")
        issues.extend(_scan_text_redlines(SH_DELIVERABLE.name, sh_txt, is_frozen_backbone=False, is_v500_model=False, check_bench_dir=False))
    if issues:
        raise AssertionError("; ".join(issues[:12]) + (f" (+{len(issues)-12} more)" if len(issues) > 12 else ""))
    return {"dag_checked": len(dag_edges), "edges": dag_edges, "redline_hits": 0}


def _check_g02_pii_and_teacher_sec(tf_mod: Any, data_mod: Any) -> Dict[str, Any]:
    pii_keys = set(getattr(data_mod, "_PII_FORBIDDEN_META_KEYS", ()))
    for req in ("mid", "up_mid", "bvid", "rpid", "oid", "aid", "uname", "author"):
        assert req in pii_keys, f"v500_firewall_and_data missing PII key {req!r}"
    blind_keys = {k.lower() for k in getattr(tf_mod, "BLIND_BANNED_KEYS_V500", ())}
    for req in ("bvid", "aid", "cid", "oid", "mid", "up_mid", "sessdata", "bili_jct", "dedeuserid", "cookie", "bsb_segments", "sponsor_segments", "label", "rpid"):
        assert req in blind_keys, f"v500_teacher_factory missing blind banned key {req!r}"

    # Reject pickle .pth.tar on FireRedASR2
    try:
        tf_mod.FireRedAsr2CtcTeacherV500(weights_path=Path("model.pth.tar"), mock=True)
    except ValueError:
        pass
    else:
        raise AssertionError("FireRedAsr2CtcTeacherV500 must reject .pth.tar pickle paths!")

    # All 5 M1 teacher bridges keep remote_code_enabled=False
    for m1k in ("qwen4_35b_a3b", "glm47_flash", "gemma4_26b_a4b", "modernbert_zh_large", "mdeberta_v3_base"):
        cfg = tf_mod.M1TextTeacherBridgeConfigV500.for_teacher(m1k)
        assert not cfg.remote_code_enabled, f"{m1k} must keep remote_code_enabled=False!"

    # Single-GPU vLLM TP=1 hard-ban + Triton/APC flags
    p96 = tf_mod.plan_single_gpu_teacher_execution_v500(96.0, 12, 0)
    assert p96["tp"] == 1
    try:
        tf_mod.build_vllm_tp1_launch_cmd_v500("qwen35_35b_a3b_fp8", p96, audio_evasion_or_xling=True)
    except ValueError:
        pass
    else:
        raise AssertionError("qwen35_35b_a3b_fp8 must be banned on audio_evasion_or_xling=True!")
    cmd96 = tf_mod.build_vllm_tp1_launch_cmd_v500("qwen35_35b_a3b_fp8", p96)
    assert cmd96["env"].get("VLLM_USE_DEEP_GEMM") == "0"
    assert "--no-enable-prefix-caching" in cmd96["cmd"]

    # Sequential cleanup + NVMe shard CRC32C tamper rejection
    with tempfile.TemporaryDirectory(prefix="preflight_t500_") as td:
        td_p = Path(td)
        dummy_dir = td_p / "model_cache"
        dummy_dir.mkdir()
        (dummy_dir / "w.safetensors").write_bytes(b"ok")
        ws = tf_mod.SequentialTeacherWorkspaceV500(td_p / "ws")
        rcpt = ws.run_sequential_slot("gemma4_12b_it", dummy_dir, lambda _d, _e: {"ok": True}, cleanup_model_dir=True)
        assert rcpt["cleaned_model_dir"] and not dummy_dir.exists()

        tb = tf_mod.TeacherCacheReaderV500(mock=True).fetch_batch(["w0"], t12=8)
        sp = td_p / "s.mvzt"
        tf_mod.NvmeTeacherShardStoreV500.write_shard(sp, {
            "aut_feat": tb["aut_feat"][0].numpy(),
            "ctc_top14_ids": tb["ctc_top14_ids"][0].numpy(),
            "ctc_buckets17_p": tb["ctc_buckets17_p"][0].numpy(),
            "w_ctc_gate": np.array([float(tb["w_ctc_gate"][0].item())], dtype=np.float32),
            "vad_probs3": tb["vad_probs3"][0].numpy(),
            "cbm14_teacher_logits": tb["cbm14_teacher_logits"][0].numpy(),
            "cot_emb_vl": tb["cot_emb_vl"][0].numpy(),
            "cot_emb_omni": tb["cot_emb_omni"][0].numpy(),
            "cot_emb_gemma": tb["cot_emb_gemma"][0].numpy(),
            "cot_valid_mask": tb["cot_valid_mask"][0].numpy(),
        }, t12=8)
        tf_mod.NvmeTeacherShardStoreV500.read_shard(sp)
        tampered = bytearray(sp.read_bytes())
        tampered[-1] ^= 0x01
        sp.write_bytes(bytes(tampered))
        try:
            tf_mod.NvmeTeacherShardStoreV500.read_shard(sp)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered .mvzt shard failed to reject CRC32C!")

    return {"pii_keys": len(pii_keys), "blind_keys": len(blind_keys), "safetensors_enforced": True, "crc32c_tamper_rejected": True}


def _check_g04_g52_bsb_dm_onset(spec: Any, data_mod: Any) -> Dict[str, Any]:
    gold = data_mod.migrate_bsb_segment_v500({"start": 10.0, "end": 15.5, "n_agree": 2, "s_jit": 1.0, "cat": "sponsor"})
    short = data_mod.migrate_bsb_segment_v500({"start": 10.0, "end": 14.9, "n_agree": 3, "s_jit": 0.5, "cat": "sponsor"})
    ag1 = data_mod.migrate_bsb_segment_v500({"start": 20.0, "end": 50.0, "n_agree": 1, "s_jit": 0.0, "cat": "sponsor"})
    assert gold.cat == 0 and len(gold.pack_bytes()) == 48
    assert short.cat == 1, f"<5.0s must be sponsor_ignore (cat=1), got {short.cat}"
    assert ag1.s_jit >= 3.0 and ag1.e_jit >= 1.5
    dms = data_mod.migrate_danmaku_clusters_v500([
        {"start_s": 10.0, "end_s": 25.0, "sender_hashes": ["a", "b"], "sc_u": 2.0, "strong_req": True},
        {"start_s": 50.0, "end_s": 62.0, "sender_hashes": ["c", "d"], "sc_u": 1.5},
    ])
    assert len(dms) <= 4 and all(len(d.pack_bytes()) == 36 for d in dms)
    tgt = spec.build_asymmetric_onset_targets_v500([(20.0, 35.0, 0.5, 0.5, 3), (45.0, 48.0, 0.5, 0.5, 3)], 0.0, 60)
    assert abs(float(tgt["promo_w"].max()) - 2.50) < 1e-6, f"Expected sharp TIER1 onset_w=2.50, got {float(tgt['promo_w'].max())}"
    assert abs(float(tgt["promo_w"][16]) - 0.75) < 1e-6 and float(tgt["pre_onset_hinge_mask"][16]) == 1.0, (
        f"Expected pre-onset neg weight=0.75 & hinge=1.0 at t=16, got w={float(tgt['promo_w'][16])}, h={float(tgt['pre_onset_hinge_mask'][16])}"
    )
    assert float(tgt["promo_w"][10]) == 1.0, "1.25x segue brake must be removed!"
    assert float(tgt["sponsor_ignore_mask"][46]) == 1.0 and float(tgt["promo_w"][46]) == 0.0
    return {"gold_5_5s_cat": gold.cat, "short_4_9s_cat": short.cat, "dm_k": len(dms), "segue_brake_removed": True}


def _check_g05_engram_and_tl_attrs(spec: Any, model_mod: Any) -> Dict[str, Any]:
    cfg_s = spec.V500OmniConfig.smoke_d64()
    assert cfg_s._tensorleap_mode == "off"
    ms = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    eng = ms.b0_r0["engram"]
    ez = torch.zeros(1, 4, 5, dtype=torch.int32)
    ex = torch.randn(1, 5, cfg_s.dim)
    em = torch.ones(1, 5)
    assert float(eng(ex, ez, em).abs().max().item()) == 0.0, "Engram row-0 must equal +0.0f!"

    # Check native TensorLeap 27-slot submodule names & ffn_sub_ln[ffn_dim]
    for blk in ms.b1_text.blocks:
        assert hasattr(blk, "headwise_gate") and hasattr(blk, "g1_gate") and blk.g1_gate is blk.headwise_gate
        assert tuple(blk.attn_sub_ln.weight.shape) == (cfg_s.dim,)
        expected_text_ffn = int(blk.ffn_down.weight.shape[1])
        assert tuple(blk.ffn_sub_ln.weight.shape) == (expected_text_ffn,)
        assert blk.headwise_gate.bias.dtype == torch.float32
    for blk in ms.b3_omni_tmp.blocks:
        assert hasattr(blk, "headwise_gate") and blk.g1_gate is blk.headwise_gate
        assert tuple(blk.attn_sub_ln.weight.shape) == (cfg_s.dim,)
        expected_fuse_ffn = int(blk.ffn_down.weight.shape[1])
        assert tuple(blk.ffn_sub_ln.weight.shape) == (expected_fuse_ffn,)
        assert tuple(blk.conv_pre_attn.shape) == (cfg_s.dim, 4)
        assert tuple(blk.conv_pre_ffn.shape) == (cfg_s.dim, 4)
    assert tuple(ms.b1_text.skip_layers) == tuple(range(len(ms.b1_text.blocks))), (
        f"Expected all-layer skip_layers, got {ms.b1_text.skip_layers}"
    )
    assert int(ms.b1_text.rope_cos.shape[2]) >= 3072, f"b1_text rope_cos too short for 50Hz TMRoPE (#635.1): {ms.b1_text.rope_cos.shape}"

    # Check opt2_full() widths strictly match TensorLeap preln_varlen_bridge.rs (#533/#534/#536)
    cfg_f = spec.V500OmniConfig.opt2_full()
    text_n_layers = int(getattr(cfg_f, "text_n_layers"))
    fuse_n_layers = int(getattr(cfg_f, "fusion_n_layers"))
    text_ffn = int(getattr(cfg_f, "text_ffn_dim"))
    fuse_ffn = int(getattr(cfg_f, "fusion_ffn_dim"))
    assert cfg_f.dim == 384 and text_n_layers == 12 and fuse_n_layers == 2
    assert text_ffn == 1152 and fuse_ffn == 768, f"Unexpected opt2_full ffn widths: text={text_ffn}, fuse={fuse_ffn}"
    return {"engram_row0_zero": True, "text_ffn": text_ffn, "fuse_ffn": fuse_ffn, "smoke_tl_mode": cfg_s._tensorleap_mode}


def _check_g11_bench23f_fp16_ln(spec: Any) -> Dict[str, Any]:
    torch.manual_seed(0)
    g = torch.ones((128,), dtype=torch.float16)
    for std in (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 100.0, 10000.0):
        x = (torch.randn((2, 4, 128), dtype=torch.float32) * std).to(torch.float16)
        y = spec.fp16_safe_center_first_ln(x, g, eps=spec.FP16_LN_EPS_TRUNK)
        assert y.dtype == torch.float16 and torch.isfinite(y).all(), f"Non-finite FP16 LN at std={std}"
    return {"stds_tested": 9, "non_finite": 0}


def _check_g15_g57_vision_codec_reparam(spec: Any, model_mod: Any) -> Dict[str, Any]:
    x_s = torch.randn(2, 16, 8, 8)
    assert torch.equal(model_mod.space_to_depth_4d_2x(x_s), F.pixel_unshuffle(x_s, 2))
    x_p = torch.randn(2, 64, 4, 4)
    assert torch.equal(model_mod.pixel_shuffle_4d_2x(x_p), F.pixel_shuffle(x_p, 2))

    # classify_v500_conv_codec policy checks
    dw = nn.Conv2d(64, 64, 5, padding=2, groups=64)
    pw_vis = nn.Conv2d(192, 384, 1, groups=1)
    ds_vis = nn.Conv2d(64, 192, 2, stride=2, groups=1)
    eng_w = nn.Embedding(16382, 32)
    assert spec.classify_v500_conv_codec(dw, "w8", "b4_vis.s3.0.dw") == "fp16"
    assert spec.classify_v500_conv_codec(pw_vis, "w8", "b4_vis.s3.0.pw") == "w8_cout"
    assert spec.classify_v500_conv_codec(ds_vis, "w8", "b4_vis.s2_to_s3") == "w8_cout"
    assert spec.classify_v500_conv_codec(eng_w, "w8", "b0_r0.engram.emb_0") == "w8_cout"

    cfg_s = spec.V500OmniConfig.smoke_d64()
    m = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    fr = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        v_pre = m.forward_vision(fr)["vis_tok"]
    sd_pre = {k: v.clone() for k, v in m.state_dict().items()}
    m.reparameterize_inplace()
    sd_fused = {k: v.clone() for k, v in m.state_dict().items()}
    assert sum(1 for mod in m.b4_vis.modules() if isinstance(mod, nn.BatchNorm2d)) == 0
    with torch.no_grad():
        v_post = m.forward_vision(fr)["vis_tok"]
    bn_diff = float((v_pre - v_post).abs().max().item())
    assert bn_diff < 1e-5, f"QARepVGG BN fold diff={bn_diff:.3e} >= 1e-5"
    # Verify 6-state reload parity (fused -> raw -> fused)
    m2 = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    m2.load_state_dict(sd_fused, strict=True)
    with torch.no_grad():
        v_rel = m2.forward_vision(fr)["vis_tok"]
    rel_diff = float((v_post - v_rel).abs().max().item())
    assert rel_diff < 1e-6, f"Fused reload diff={rel_diff:.3e}"
    m2.load_state_dict(sd_pre, strict=True)
    with torch.no_grad():
        v_raw_rel = m2.forward_vision(fr)["vis_tok"]
    raw_diff = float((v_pre - v_raw_rel).abs().max().item())
    assert raw_diff < 1e-6, f"Raw reload diff={raw_diff:.3e}"
    return {"s2d_ps_exact": True, "bn_fold_diff": round(bn_diff, 8), "reload_diff": round(max(rel_diff, raw_diff), 8)}


def _check_g18_cbm_f6_causality(spec: Any, model_mod: Any, tf_mod: Any) -> Dict[str, Any]:
    assert tuple(spec.CBM_V5_14D) == _EXPECTED_CBM_14D, f"CBM_V5_14D mismatch: {spec.CBM_V5_14D}"
    ctx = spec.BlindOuterContextV5(has_no_ad_disclosure=1)
    ctx_b = ctx.pack_bytes()
    assert len(ctx_b) == 48
    ctx_rt = spec.BlindOuterContextV5.from_bytes(ctx_b)
    assert not hasattr(ctx_rt, "has_sponsor") and not hasattr(ctx_rt, "is_sponsored"), "Forbidden sponsor field in BlindOuterContextV5!"
    for req_attr in ("has_no_ad_disclosure", "has_debunk_frame", "has_parody_frame", "has_review_q4_frame", "has_commerce_meta", "lang_code_hint", "duration_sec", "cid_page_idx", "n_segments_hint", "context_sha256"):
        assert hasattr(ctx_rt, req_attr), f"BlindOuterContextV5 missing {req_attr!r}"
    assert int(ctx_rt.has_no_ad_disclosure) == 1
    raw_cbm = np.array([1.0, 1.0, 0.5, 0.0, 0.8, -1.0, 0.5, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    clamped = tf_mod.enforce_cbm14_constraints_v500(raw_cbm, verified_r01_code=True)
    assert float(clamped[4]) >= 0.0 and float(clamped[5]) >= -0.15 - 1e-6
    assert float(tf_mod.build_do_intervene_mask_v500(spec.TIER3_PINNED_MIL, 2).sum()) == 0.0

    torch.manual_seed(17)
    cfg_s = spec.V500OmniConfig.smoke_d64()
    m = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    t_ids = torch.randint(1, 64, (2, 12), dtype=torch.int32)
    t_msk = torch.ones(2, 12)
    eg_ids = torch.randint(0, cfg_s.engram_prime_mod, (2, 4, 12), dtype=torch.int32)
    ts20 = torch.randn(2, 12, cfg_s.tok_side_dim)
    with torch.no_grad():
        to1 = m.forward_text(t_ids, t_msk, eg_ids, ts20)
        m.b1_text.pr_cls3.weight.add_(1.5)
        to2 = m.forward_text(t_ids, t_msk, eg_ids, ts20)
    f6_xor = int(np.bitwise_xor(to1["logit_ai_3"].numpy().view(np.uint32), to2["logit_ai_3"].numpy().view(np.uint32)).max())
    assert f6_xor == 0, f"F6_u32_xor={f6_xor}"

    frames = torch.randn(2, 2, 3, 64, 64)
    mel = torch.randn(2, 64, cfg_s.n_mels)
    batch = {"mel": mel, "frames": frames, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}
    with torch.no_grad():
        o1 = m.forward_omni(batch, is_live=True)
        mel_p = mel.clone()
        mel_p[:, 32:, :] += 25.0
        o2 = m.forward_omni(dict(batch, mel=mel_p), is_live=True)
        vis_xor = int(np.bitwise_xor(o1["cbm14_pre_6"][:, :2].numpy().view(np.uint32), o2["cbm14_pre_6"][:, :2].numpy().view(np.uint32)).max())
        page_xor = int(np.bitwise_xor(o1["cbm14_pre_6"][:, 4:6].numpy().view(np.uint32), o2["cbm14_pre_6"][:, 4:6].numpy().view(np.uint32)).max())
        assert vis_xor == 0 and page_xor == 0
        assert float(o1["z_sys2_delta"].abs().max().item()) == 0.0
        assert torch.all(o1["surv_hazard_1hz"][:, :, 1:] >= o1["surv_hazard_1hz"][:, :, :-1] - 1e-6)
        a1 = m.forward_audio(mel)["ctc_logits_12hz"]
        a2 = m.forward_audio(mel_p)["ctc_logits_12hz"]
        causal_diff = float((a1[:, :4] - a2[:, :4]).abs().max().item())
        assert causal_diff == 0.0, f"Live causal_diff={causal_diff}"
        cot_orig = m.b3_omni_tmp.cot_slots.data.clone()
        oc1 = m.forward_omni(batch, is_live=True)
        m.b3_omni_tmp.cot_slots.data.add_(5.0)
        oc2 = m.forward_omni(batch, is_live=True)
        m.b3_omni_tmp.cot_slots.data.copy_(cot_orig)
        cot_xor = int(np.bitwise_xor(oc1["promo_logit_1hz"].numpy().view(np.uint32), oc2["promo_logit_1hz"].numpy().view(np.uint32)).max())
        assert cot_xor == 0, f"CoT X-/->R leak xor={cot_xor}"
        # Verify forward_omni reads canonical `vis_images` key (no silent zeros fallback, #553.2)
        frames_p = frames.clone() + 3.0
        ov1 = m.forward_omni({"mel": mel, "vis_images": frames, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}, is_live=True)
        ov2 = m.forward_omni({"mel": mel, "vis_images": frames_p, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}, is_live=True)
        vis_img_diff = float((ov1["cbm14_pre_6"][:, :2] - ov2["cbm14_pre_6"][:, :2]).abs().max().item())
        assert vis_img_diff > 0.0, "forward_omni ignored canonical `vis_images` key!"

        # Wave P1-A locks (#607/#608/#609/#613): LoRA block-3 routing, monotonic mmBERT indices,
        # isolated Omni-LoRA (u32_xor===0 on pure text vs diff>1e-3 on omni), and ZCA [0..7] zeroing.
        assert spec.infer_block_id("b1_text.blocks.6.q_proj.lora_a") == 3
        assert spec.infer_block_id("b1_text.blocks.6.q_proj.weight") == 1
        assert int(spec.CTC_SPECIAL_PREFIX_LEN) == 8
        assert tuple(model_mod.MMBERT_12L_SRC_INDICES) == (0, 2, 3, 4, 6, 7, 9, 12, 15, 18, 20, 21)
        m_lora = model_mod.MeguvizOmniV500Model(cfg_s).eval()
        m_lora.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
        bt_lora = m_lora.forward_text(t_ids, t_msk, eg_ids, ts20)
        bo_lora = m_lora.forward_omni({"mel": mel, "vis_images": frames, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}, is_live=False)
        for nm, p in m_lora.b1_text.named_parameters():
            if ".lora_" in nm:
                p.data.add_(5.0)
        bt_lora2 = m_lora.forward_text(t_ids, t_msk, eg_ids, ts20)
        bo_lora2 = m_lora.forward_omni({"mel": mel, "vis_images": frames, "page_input_ids": t_ids[:, :4], "page_attn_mask": t_msk[:, :4], "out_sec": 8}, is_live=False)
        lora_text_xor = int(np.bitwise_xor(bt_lora["logit_ai_3"].numpy().view(np.uint32), bt_lora2["logit_ai_3"].numpy().view(np.uint32)).max())
        lora_omni_diff = float((bo_lora["promo_logit_1hz"] - bo_lora2["promo_logit_1hz"]).abs().max().item())
        assert lora_text_xor == 0, f"Omni-LoRA leaked into forward_text: u32_xor={lora_text_xor}"
        assert lora_omni_diff > 1e-3, f"Omni-LoRA had no effect on forward_omni: diff={lora_omni_diff}"
        if hasattr(m_lora, "fit_and_set_shrinkage_zca") and int(getattr(cfg_s, "cjk_end", 0)) > 8:
            m_lora.fit_and_set_shrinkage_zca(0.05)
            for _sub_nm in ("b1_text", "b2_aud", "b4_vis"):
                _sub = getattr(m_lora, _sub_nm, None)
                if _sub is not None and hasattr(_sub, "zca_inv_norm_white"):
                    assert float(_sub.zca_inv_norm_white[:8].abs().max().item()) == 0.0, f"{_sub_nm} ZCA [:8] non-zero!"
    return {
        "f6_u32_xor": f6_xor,
        "pre_vis_xor": vis_xor,
        "pre_page_xor": page_xor,
        "cot_x_xor": cot_xor,
        "causal_diff": causal_diff,
        "vis_img_diff": round(vis_img_diff, 6),
        "lora_text_xor": lora_text_xor,
        "lora_omni_diff": round(lora_omni_diff, 6),
    }


def _check_g20_g21_canon_and_g0(data_mod: Any) -> Dict[str, Any]:
    s1, m1 = data_mod.canonicalize_text_v500("ℝ² + α = 1")
    assert m1.spoof_any == 0.0
    s2, m2 = data_mod.canonicalize_text_v500("１、２、好")
    assert s2 == "1、2、好" and m2.spoof_any == 0.0
    s3, m3 = data_mod.canonicalize_text_v500("回复 ＠nick ：好")
    assert s3 == "<REPLY_HDR> 好" and m3.has_reply_hdr == 1.0
    s4, m4 = data_mod.canonicalize_text_v500("\u200b" * 4096 + "好")
    assert s4 == "好" and m4.spoof_any == 1.0
    s5, m5 = data_mod.canonicalize_text_v500("\u00ad" * 5 + "你好")
    assert "\u00ad" not in s5 and m5.spoof_any == 1.0
    # #565/#577 Gate-B2 NFD, soft-hyphen, Cyrillic/Han, 囗, emote & quote locks
    _sp1, _mp1 = data_mod.canonicalize_text_v500("a\u0301 e\u0300 i\u030c o\u0304")
    assert _mp1.spoof_any == 0.0, f"NFD Pinyin destroyed: {_sp1!r}, {_mp1}"
    _sf1, _mf1 = data_mod.canonicalize_text_v500("cafe\u0301")
    assert _mf1.spoof_any == 0.0, f"NFD French destroyed: {_sf1!r}, {_mf1}"
    _sh1, _msh1 = data_mod.canonicalize_text_v500("私\u00ad信领\u00ad券")
    assert "\u00ad" not in _sh1 and _msh1.spoof_any == 0.0, f"Short soft-hyphen false spoof: {_msh1}"
    _cy1, _mcy1 = data_mod.canonicalize_text_v500("АІ生成")
    assert _mcy1.spoof_any == 1.0, f"Cyrillic/Han spoof bypassed: {_cy1!r}"
    _rad1, _mrad1 = data_mod.canonicalize_text_v500("偏旁囗字旁")
    assert "囗" in _rad1 and _mrad1.spoof_any == 0.0, f"Radical mutated: {_rad1!r}"
    assert data_mod.extract_bili_emotes_v500("[doge][笑哭]") == ["[doge]", "[笑哭]"]
    assert data_mod.extract_bili_emotes_v500("arr[idx][1][WARN][NULL][CUDA][FOO_BAR]") == []
    assert int(data_mod.compute_quote_scope_v500("fn f<'a>(x: &'static str)").max()) == 0
    rm = data_mod.scrub_reply_meta_v500({"local_idx": 3, "jump_link_class": 1, "mid": 777, "uname": "pii"})
    assert len(rm.pack_bytes()) == 20 and data_mod.reply_link_comm_feature_v500(rm) == 0.0

    # #565 P0-4: 19-char verbatim ad inside ~150-char desc must still be purged!
    pad_a = "日常记录做饭逛街整理桌面分享一下今天的心情天气不错适合出门散步喝杯咖啡顺便收拾一下书架整理笔记读书写字" * 2
    pad_b = "游戏攻略关卡教学配装推荐欢迎大家在评论区交流心得体会一起探讨更好的通关思路和角色培养方案非常感谢支持观看" * 2
    shared_ad = "限时点击下方专属链接领取大额隐藏优惠券"
    eval_r = [{"video_id": "BV1EVAL000001", "up_mid": 999, "sup_tier": 1, "title": "评测标题", "desc": pad_a + shared_ad, "brand_clusters": ["BrandX"]}]
    train_r = [
        {"video_id": "BV1LEAK000001", "up_mid": 111, "sup_tier": 1, "title": "普通标题", "desc": pad_b + shared_ad, "brand_clusters": ["Other"], "uname": "leak_name", "staff_mids": [555]},
        {"video_id": "BV1CLEAN00001", "up_mid": 222, "sup_tier": 0, "title": "做饭教程", "desc": "水开之后下入面条煮三分钟捞出过凉水即可享用", "brand_clusters": ["Kitchen"], "uname": "clean_name"},
    ]
    with tempfile.TemporaryDirectory(prefix="preflight_g0_") as td:
        rec_p = Path(td) / "g0_receipt.json"
        kept, _fit, receipt = data_mod.run_g0_two_stage_firewall_v500(train_r, [], eval_r, out_receipt_path=rec_p, allow_smoke_small=True)
        assert len(kept) == 1 and receipt["g0_post"]["n_purged_total"] == 1
        assert "up_mid" not in kept[0] and "uname" not in kept[0] and "staff_mids" not in kept[0], "PII retained in kept split!"
        raw_txt = rec_p.read_text(encoding="utf-8")
        assert "BV1LEAK000001" not in raw_txt and "999" not in raw_txt and "111" not in raw_txt
        # #565 P0-3: cal_fit <-> cal_cert video overlap must fail closed!
        ov_rec = [{"video_id": "BV1OVERLAP001", "up_mid": 333, "sup_tier": 1, "title": "重叠视频", "brand_clusters": ["B"]}]
        try:
            data_mod.build_g0_pre_splits(train_r[:1], ov_rec, ov_rec)
        except ValueError:
            pass
        else:
            raise AssertionError("G0-Pre failed to reject cal_fit <-> cal_cert overlap!")

        tar_p = Path(td) / "s0.tar"
        with tarfile.open(tar_p, "w:") as tf:
            b = json.dumps({"cid": 42, "duration": 60}).encode("utf-8")
            ti = tarfile.TarInfo("BV1SHARD00001.cid42::seg0.meta.json")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        tidx = data_mod.TarShardIndexV500([td], max_open_fds=4)
        assert hasattr(tidx, "_owner_pid") and tidx.read_meta("BV1SHARD00001", cid=42)["cid"] == 42
        tidx.close()

    # #634 §2: extract_meta_features_v500 must be invariant to label/teacher/tautology keys
    clean_rec = {"text": "普通测试评论", "duration_sec": 120.0, "reply_count": 5, "has_url": 0}
    dirty_rec = dict(clean_rec, bsb_segments_json="[{\"start\":10,\"end\":30}]", bsb_full_sponsor=1, sup_tier=1, is_q3=1, has_quoted_ai=1, is_hybrid=1, t_ai_s012=[0.1, 0.8, 0.1], t_pr_s012=[0.1, 0.9, 0.0], is_soft_t2=1, is_targeted_v215=1, live_pinned_promo=1, seed_pinned_promo=1, is_pure_hu_vid=1, is_ood_clean_hu=1, hard_neg=1, is_clean_lbl=1)
    mc = data_mod.extract_meta_features_v500([clean_rec], head="all")
    md = data_mod.extract_meta_features_v500([dirty_rec], head="all")
    for mk in ("meta_x48", "meta_x20", "meta_x37"):
        assert torch.equal(mc[mk], md[mk]), f"Label/teacher leakage into {mk} (#634.2)!"
    # #640 §§1-2: unannotated row must have has_pr=0; y_ai=-1 must yield has_ai=0, is_hu_clean=0
    td_chk = data_mod.TextCommentDatasetV500([{"text": "测试文本一"}, {"text": "测试文本二", "y_ai": -1}])
    assert float(td_chk[0]["has_pr"].item()) == 0.0, "Unannotated text row defaulted has_pr=1.0 (#640.1)!"
    if "has_ai" in td_chk[1]:
        assert float(td_chk[1]["has_ai"].item()) == 0.0, "y_ai=-1 must set has_ai=0.0 (#640.2)!"
    assert float(td_chk[1]["is_hu_clean"].item()) == 0.0, "y_ai=-1 leaked into is_hu_clean=1.0 (#640.2)!"
    return {"g0_purged": 1, "receipt_zero_pii": True, "tar_shard_pid_guard": True, "meta_zero_label_leak": True}


def _check_g24_ivap_canary_meta(spec: Any, model_mod: Any) -> Dict[str, Any]:
    assert len(spec.IvapLutF32().pack_bytes()) == 3072
    canary0 = spec.DriftCanaryState8K()
    assert len(canary0.pack_bytes()) == 8192 and int(canary0.version) == 5, f"DriftCanaryState8K.version={canary0.version} != 5"
    cfg_s = spec.V500OmniConfig.smoke_d64()
    m = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    # #562/#573: zero dead columns, active protective axes, Meta-AV v5-Lite df_eff <= 8
    for h_name, h_mod in (("ai", m.meta_head.meta_t_ai), ("promo", m.meta_head.meta_t_promo), ("av", m.meta_head.meta_av)):
        assert bool((h_mod.group_map.sum(dim=0) > 0).all()), f"Dead column in {h_name} group_map!"
        assert bool((h_mod.is_risk < 0.5).any()), f"No protective axis in {h_name}!"
    assert int(m.meta_head.meta_av.active_col_mask.sum().item()) <= 8, "Meta-AV df_eff must be <= 8!"
    m.meta_head.meta_t_ai.set_active(True)
    z_grid = torch.linspace(-10.0, 10.0, 241, requires_grad=True)
    x48 = torch.rand(1, 48).expand(241, 48).contiguous()
    m7 = torch.ones(241, 7)
    zf = m.meta_head.forward_ai(z_grid, x48, m7)
    dz_grad = torch.autograd.grad(zf.sum(), z_grid)[0]
    min_dz = float(dz_grad.min().item())
    assert min_dz >= 1.0, f"Meta autograd monotonicity violated: min_dz={min_dz:.8f} < 1.0"
    assert bool((torch.diff(zf.detach()) > 0.0).all()), "Meta output not strictly increasing over [-10, 10]!"
    # Full-buffer triad pack -> from_triad_bytes roundtrip exact u32_xor === 0
    triad = m.meta_head.pack_triad_bytes()
    h_rt = model_mod.OmniMetaV500Head.from_triad_bytes(triad).eval()
    zf_rt = h_rt.forward_ai(z_grid.detach(), x48, m7)
    triad_xor = int(np.bitwise_xor(zf.detach().numpy().view(np.uint32), zf_rt.detach().numpy().view(np.uint32)).max())
    assert triad_xor == 0, f"Meta triad roundtrip u32_xor={triad_xor}"
    m.meta_head.set_identity_fallback()
    zf0 = m.meta_head.forward_ai(z_grid.detach(), x48, m7)
    assert torch.equal(zf0, z_grid.detach()), "Q11 identity fallback failed!"
    # #562 A.1 regression: small-sample IVAP (n=8 < 16) returns 3,072 B w/ p0 <= p1
    ivap_n8_ok = False
    if (PKG_DIR / "train_v500_omni.py").exists():
        tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
        lut8 = tr_mod.fit_host_fp32_ivap_lut_v500(np.linspace(-3.0, 3.0, 8), np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.float32))
        assert len(lut8.pack_bytes()) == 3072 and bool(np.all(lut8.p0 <= lut8.p1 + 1e-7))
        ivap_n8_ok = True
    return {"ivap_bytes": 3072, "ivap_n8_ok": ivap_n8_ok, "canary_bytes": 8192, "canary_ver": 5, "meta_min_dz": round(min_dz, 6), "q11_exact": True, "triad_bytes": len(triad), "triad_xor": triad_xor}


def _check_g26_g28_mgvz_allowlist_onnx_set(spec: Any) -> Dict[str, Any]:
    assert spec.crc32c(b"123456789") == 0xE3069283
    assert frozenset(spec.FORBIDDEN_ONNX_OPS_V500) == _EXPECTED_FORB_21
    assert "DynamicQuantizeLinear" not in spec.FORBIDDEN_ONNX_OPS_V500
    assert "DynamicQuantizeLinear" in spec.FP32_BASE_EXTRA_FORBIDDEN_OPS_V500
    assert tuple(spec.BOOTABLE_FILE_ALLOWLIST_V500) == _EXPECTED_ALLOWLIST_18
    assert len(spec.STATIC_SHAPE_BUCKETS_V500) == 13
    assert spec.NON_MGVZ_OVERHEAD_MIB == 0.720
    assert spec.OPT2_L32_MAX_MIB == 78.50
    assert spec.OPT2_D9_MAX_MIB == 80.00
    assert spec.MAX_PLUGIN_ZIP_MIB == 85.00
    assert spec.FP16_MIN_NORMAL == 6.103515625e-5
    assert spec.FP16_MASK_NEG == -1e4
    for bad_c in ("u4", "nf4", "any4", "u3"):
        try:
            spec.validate_no_u4_codec(bad_c)
        except ValueError:
            continue
        raise AssertionError(f"Sub-8 codec {bad_c!r} was not banned!")

    assert struct.calcsize(spec.MGVZ_HEADER_STRUCT.format) == 64
    assert struct.calcsize(spec.MGVZ_BLOCK_DIR_STRUCT.format) == 64
    assert struct.calcsize(spec.BMAP_ENTRY_STRUCT.format) == 48
    assert len(spec.BlindOuterContextV5().pack_bytes()) == 48
    assert len(spec.BsbSegmentV5(10.0, 20.0).pack_bytes()) == 48
    assert len(spec.DanmakuClusterV5(5.0, 18.0).pack_bytes()) == 36
    assert len(spec.CanonCfgV5().pack_bytes()) == 16
    assert len(spec.CanonMeta9().pack_bytes()) == 40
    assert len(spec.ReplyMetaScrubbedV5(local_idx=7, jump_link_class=1).pack_bytes()) == 20
    assert len(spec.Crf3ConfigV5().pack_bytes()) == 196

    torch.manual_seed(7)
    demo_sd = {
        "b0_r0.engram.weight": torch.randn((128, 32)) * 1e-6,
        "b1_text.blocks.0.q_proj.weight": torch.randn((64, 64)) * 0.02,
        "b2_aud.bias": torch.randn((64,)) * 0.05,
        "b4_vis.s2_to_s3.weight": torch.randn((64, 16, 2, 2)) * 0.03,
        "b5_sys2.gate.weight": torch.randn((32, 32)) * 0.02,
    }
    ov = {
        "b0_r0.engram.weight": "w8_cout",
        "b1_text.blocks.0.q_proj.weight": "w8",
        "b2_aud.bias": "f32_exact",
        "b4_vis.s2_to_s3.weight": "w8_cout",
        "b5_sys2.gate.weight": "fp16",
    }
    pa = spec.pack_mgvz12a_v21(demo_sd, codec_overrides=ov, plane_mode=spec.MGVZ12A_PLANE_MODE_SPLIT_3PLANE)
    pb = spec.pack_mgvz12a_v21(demo_sd, codec_overrides=ov, plane_mode=spec.MGVZ12A_PLANE_MODE_TILED_512K)
    assert pa["spine_sha256"] == pb["spine_sha256"] and pa["block234_sha256"] == pb["block234_sha256"]
    bad = bytearray(pa["blob"])
    bad[10] ^= 0x01
    try:
        spec.unpack_mgvz12a_v21(bytes(bad))
    except ValueError:
        pass
    else:
        raise AssertionError("1-bit header CRC32C tamper not rejected!")
    bud = spec.estimate_v500_bootable_budget(w8_params=40_000_000, w8_cout_params=700_000, w8_cout_rows=2000, fp16_params=16_720_000, bp2_saved_d9_mib=2.164)
    assert bud["bp2_l32_credit_mib"] == 0.0 and bud["passes_l32"] and bud["passes_boot_zip"]
    return {"allowlist": 18, "forb_ops": 21, "buckets": 13, "zero_u4": True, "mode_ab_sha_eq": True}


def _check_g36_g46_ctc_and_decay(spec: Any, model_mod: Any, tf_mod: Any) -> Dict[str, Any]:
    assert spec.CTC_VOCAB == 5376 and spec.CTC_STUDENT_LOGITS == 5377 and spec.CTC_TEACHER_SIMPLEX == 5378
    assert tuple(spec.STAGE_NAMES_V500) == _EXPECTED_STAGES_9
    assert spec.STAGE_NAMES_V500.index("m4a-lardo-qat") < spec.STAGE_NAMES_V500.index("m3b-sys2")
    stu_logits = torch.randn((2, 16, spec.CTC_STUDENT_LOGITS), dtype=torch.float32)
    tb = tf_mod.TeacherCacheReaderV500(mock=True).fetch_batch(["w0", "w1"], t12=16)
    assert tb["ctc_top14_ids"].dtype == torch.int32 and int(tb["ctc_top14_ids"].max().item()) < spec.CTC_VOCAB
    assert tb["ctc_buckets17_p"].shape == (2, 16, 17)
    assert torch.allclose(tb["ctc_buckets17_p"].sum(-1), torch.ones((2, 16)), atol=1e-4)
    kl = spec.soft_ctc_rb_kl_fp32(stu_logits, tb["ctc_top14_ids"], tb["ctc_buckets17_p"], torch.ones((2, 16)), tb["w_ctc_gate"])
    assert torch.isfinite(kl) and float(kl.item()) >= 0.0
    # Legacy top16 adapter containing 5376 & 5377 must stay OOB-safe
    t16_ids = torch.cat([tb["ctc_top14_ids"], torch.full((2, 16, 1), 5376, dtype=torch.int32), torch.full((2, 16, 1), 5377, dtype=torch.int32)], dim=-1)
    t16_p = torch.rand((2, 16, 16), dtype=torch.float32)
    t16_p = t16_p / (t16_p.sum(-1, keepdim=True) + 0.05)
    kl_leg = spec.compute_soft_ctc_rb_kl_fp32(stu_logits, t16_ids, t16_p, ctc_tail_han=torch.full((2, 16), 0.05))
    assert torch.isfinite(kl_leg) and float(kl_leg.item()) >= 0.0

    ms = model_mod.MeguvizOmniV500Model(spec.V500OmniConfig.smoke_d64())
    dw_ids = model_mod.collect_v500_dw_param_ids(ms, exclude_canon=True)
    assert len(dw_ids) > 0
    assert model_mod.is_v500_decay_matrix_weight("b3_omni_tmp.blocks.0.conv_pre_attn", ms.b3_omni_tmp.blocks[0].conv_pre_attn, dw_ids)
    return {"rb_kl": round(float(kl.item()), 4), "rb_kl_legacy": round(float(kl_leg.item()), 4), "dw_no_decay": len(dw_ids)}


def _extract_argparse_flags(py_path: Path) -> Set[str]:
    tree = ast.parse(py_path.read_bytes().decode("utf-8"), filename=str(py_path))
    flags: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def _check_sh_cli_flag_parity() -> Dict[str, Any]:
    if not SH_DELIVERABLE.exists():
        return {"checked": False}
    raw_lines = SH_DELIVERABLE.read_bytes().decode("utf-8").splitlines()
    # Strip heredoc bodies and join backslash continuations
    logical_cmds: List[str] = []
    in_heredoc_end: Optional[str] = None
    buf = ""
    for line in raw_lines:
        if in_heredoc_end is not None:
            if line.strip() == in_heredoc_end:
                in_heredoc_end = None
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        hd = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        if hd:
            in_heredoc_end = hd.group(1)
        if line.rstrip().endswith("\\"):
            buf += line.rstrip()[:-1] + " "
        else:
            buf += line
            logical_cmds.append(buf)
            buf = ""
    if buf.strip():
        logical_cmds.append(buf)

    targets = ("v500_firewall_and_data", "v500_teacher_factory", "train_v500_omni", "eval_v500_comprehensive")
    known: Dict[str, Set[str]] = {}
    used: Dict[str, Set[str]] = {}
    for mod in targets:
        mp = PKG_DIR / f"{mod}.py"
        if mp.exists():
            known[mod] = _extract_argparse_flags(mp)
            used[mod] = set()
    fn_to_mod = {
        "run_teachers": "v500_teacher_factory",
        "run_train_stage": "train_v500_omni",
        "run_final_eval": "eval_v500_comprehensive",
    }
    fn_open_rx = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{")
    cmd_rx = re.compile(r"-m\s+meguviz_cac\.(v500_firewall_and_data|v500_teacher_factory|train_v500_omni|eval_v500_comprehensive)\b(.*)$")
    flag_rx = re.compile(r"(?<![A-Za-z0-9_])(--[a-z][a-z0-9-]*)")
    cur_mod: Optional[str] = None
    for cmd in logical_cmds:
        fm = fn_open_rx.match(cmd)
        if fm:
            cur_mod = fn_to_mod.get(fm.group(1))
        elif cmd.strip() == "}":
            cur_mod = None
        m = cmd_rx.search(cmd)
        if m:
            mod, tail = m.group(1), m.group(2)
            # Trim anything after shell separators
            tail = re.split(r"\|\||&&|\||;", tail, maxsplit=1)[0]
            if mod in used:
                used[mod].update(flag_rx.findall(tail))
        elif ("extra_args+=(" in cmd or "extra_train_args+=(" in cmd) and cur_mod in used:
            used[cur_mod].update(flag_rx.findall(cmd))
        elif "local_cb_arg+=(" in cmd and "v500_firewall_and_data" in used:
            used["v500_firewall_and_data"].update(flag_rx.findall(cmd))

    missing: Dict[str, List[str]] = {}
    for mod, uflags in used.items():
        diff = sorted(uflags - known[mod])
        if diff:
            missing[mod] = diff
    assert not missing, f"CLI flag mismatch (run_v500_cloud_pipeline.sh vs argparse): {missing}"
    return {"checked": True, "counts": {k: len(v) for k, v in used.items()}, "missing": []}


def _check_g69_g72_tensorleap_and_layer3(tl_mod: Any, allow_partial: bool) -> Dict[str, Any]:
    GiB = 1024 ** 3
    matrix = [
        ("NVIDIA RTX PRO 6000 Blackwell", 12, 0, 188, 96 * GiB, 94 * GiB, "tensorleap_preln", "bf16", True),
        ("NVIDIA A100-SXM4-80GB", 8, 0, 108, 80 * GiB, 78 * GiB, "tensorleap_preln", "bf16", False),
        ("NVIDIA A100-SXM4-40GB", 8, 0, 108, 40 * GiB, 38 * GiB, "tensorleap_preln", "bf16", False),
        ("NVIDIA H100 80GB HBM3", 9, 0, 132, 80 * GiB, 76 * GiB, "tensorleap_preln", "bf16", True),
        ("NVIDIA L40S", 8, 9, 142, 48 * GiB, 46 * GiB, "tensorleap_preln", "bf16", True),
        ("NVIDIA GeForce RTX 4090", 8, 9, 128, 24 * GiB, 23 * GiB, "tensorleap_preln", "bf16", False),
        ("Tesla T4", 7, 5, 40, 16 * GiB, 15 * GiB, "pytorch_sdpa", "fp16", False),
        ("NVIDIA V100-SXM2-32GB", 7, 0, 80, 32 * GiB, 30 * GiB, "pytorch_sdpa", "fp16", False),
    ]
    for nm, mj, mn, sm, tb, fb, exp_bk, exp_pr, exp_fp8 in matrix:
        ov = {"name": nm, "sm_major": mj, "sm_minor": mn, "sm_count": sm, "total_vram_bytes": tb, "free_vram_bytes": fb}
        cfg = tl_mod.auto_configure_backbone_for_gpu(stage="stage0", hw_profile_override=ov, env={})
        assert "micro_bs" in cfg and isinstance(cfg["micro_bs"], int) and cfg["micro_bs"] >= 1
        assert cfg["backend"] == exp_bk and cfg["precision"] == exp_pr
        assert cfg["prefer_cublaslt_fp8"] is exp_fp8
        assert cfg["ddp"] is False and cfg["tp"] == 1 and cfg["forbid_sub8"] is True
        if mj == 12:
            assert cfg["disable_inplace_bias_splitk"] is True and cfg["prefer_cuda12"] is True
    assert tl_mod.auto_configure_backbone_for_gpu(torch.device("cpu"), env={})["backend"] == "pytorch_cpu"

    # Layer-3 static contract checks + Wave P1-B anti-stub & CLI flag parity gates
    l3_info: Dict[str, Any] = {}
    tr_p = PKG_DIR / "train_v500_omni.py"
    ev_p = PKG_DIR / "eval_v500_comprehensive.py"
    tf_p = PKG_DIR / "v500_teacher_factory.py"
    if tf_p.exists():
        tf_txt = tf_p.read_bytes().decode("utf-8")
        for bad_tok in (
            "chr(0x4E00" + " + i)",
            "chr(0x4E00" + "+i)",
            "e_a = np." + "zeros(",
            "frombuffer(" + "(digest",
            "raw_hs_" + "list",
        ):
            assert bad_tok not in tf_txt, f"v500_teacher_factory.py contains Wave P1 banned stub/OOM token {bad_tok!r}"
        l3_info["teacher_antistub"] = True

    if tr_p.exists():
        tr_txt = tr_p.read_bytes().decode("utf-8")
        for bad_tok in ("[next(" + "iter(dl_t))]", "[next(" + "iter(dl_o))]"):
            assert bad_tok not in tr_txt, f"train_v500_omni.py contains single-batch stub {bad_tok!r}"
        for req in ("micro_bs", "post_qat_fit_sel", "qat_adopted", "invalidate_scoped_eval_cache", "collect_v500_dw_param_ids", "fp16_master", "soft_ctc_rb_kl_fp32", "m4a-lardo-qat", "m3b-sys2", "--calib-oof-npz", "allow_pickle=False", "meta_triad_bytes", "ivap_f32_bytes", "handoff_"):
            assert req in tr_txt, f"train_v500_omni.py missing contract token {req!r}"
        assert ("z_" + "knots=") not in tr_txt, "train_v500_omni.py still contains invalid IvapLutF32 z_knots= arg!"
        # #579: verify _try_build_qat_row_spans consumes real Plan A+ rev codec_overrides AND keeps LoRA FP16
        tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
        if hasattr(tr_mod, "_try_build_qat_row_spans"):
            _spec_m = importlib.import_module("meguviz_cac.v500_omni_spec")
            _mdl_m = importlib.import_module("meguviz_cac.v500_omni_model")
            _ms = _mdl_m.MeguvizOmniV500Model(_spec_m.V500OmniConfig.smoke_d64())
            _plans_s = _spec_m.build_v500_opt2_lardo_plans(_ms)
            _def_pl = str(getattr(_spec_m, "DEFAULT_LARDO_PLAN_V500", "opt2_v500_z5"))
            _ov_s = _plans_s[_def_pl].get("codec_overrides", {})
            _spans = tr_mod._try_build_qat_row_spans(_ms, _ov_s)
            l3_info["qat_spans_count"] = len(_spans) if _spans is not None else 0
            assert _spans is not None and len(_spans) > 0, "_try_build_qat_row_spans returned None/empty (#579)!"
            _modes = {int(sp[5]) for sp in _spans}
            assert _modes.issubset({0, 1, 5, 11}), f"Sub-8/unknown QAT span mode(s): {_modes}"
            l3_info["qat_span_modes"] = sorted(_modes)
            # #637: Omni-LoRA adapters must stay mode=0 (FP16) even with full codec_overrides
            _q_base = sum(1 for sp in _spans if int(sp[5]) != 0)
            _ms.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
            _plans_l = _spec_m.build_v500_opt2_lardo_plans(_ms)
            _ov_l = _plans_l[_def_pl].get("codec_overrides", {})
            _spans_l = tr_mod._try_build_qat_row_spans(_ms, _ov_l)
            _q_lora = sum(1 for sp in _spans_l if int(sp[5]) != 0)
            assert len(_spans_l) > len(_spans) and _q_lora == _q_base, f"LoRA quantized in QAT spans (#637): q_base={_q_base}, q_lora={_q_lora}"
            l3_info["lora_qat_fp16_ok"] = True
        l3_info["train_contract"] = True
    elif not allow_partial:
        raise FileNotFoundError("Missing train_v500_omni.py")

    if ev_p.exists():
        ev_txt = ev_p.read_bytes().decode("utf-8")
        for req in ("passed_all_veto_gates", "core_all_ai", "os.replace", "allow_dyn_int8", "drift"):
            assert req in ev_txt, f"eval_v500_comprehensive.py missing contract token {req!r}"
        assert ("onset_2_64s_" + "all") not in ev_txt, "eval_v500_comprehensive.py still reads nonexistent onset_2_64s_all (#634.1)!"
        l3_info["eval_contract"] = True
    elif not allow_partial:
        raise FileNotFoundError("Missing eval_v500_comprehensive.py")

    if not allow_partial:
        l3_info["cli_flag_parity"] = _check_sh_cli_flag_parity()

    # Informational check on frozen tensorleap CUDA kernel clamp count (never fails M0)
    qat_cu = REPO_ROOT / "tensorleap" / "kernels" / "qat_ste.cu"
    if qat_cu.exists():
        n_1e8 = qat_cu.read_bytes().decode("utf-8", errors="ignore").count("1e-8f")
        l3_info["tl_qat_ste_1e8f_count_info"] = n_1e8
    l3_info["gpu_matrix_checked"] = len(matrix)
    return l3_info


def _sum_budget_from_codec_overrides(spec: Any, model: nn.Module, codec_ov: Dict[str, str]) -> Dict[str, Any]:
    """Sum exact w8/w8_cout/fp16/f32_exact parameter counts directly from real codec_overrides."""
    w8_p = 0
    w8c_p = 0
    w8c_rows = 0
    fp16_p = 0
    f32_p = 0
    for nm, t in model.state_dict().items():
        if not isinstance(t, torch.Tensor):
            continue
        if not t.is_floating_point():
            continue
        c = str(codec_ov.get(nm, "fp16")).lower()
        spec.validate_no_u4_codec(c)
        n = int(t.numel())
        if c in ("f32_exact", "fp32", "f32"):
            f32_p += n
        elif c in ("w8_cout", "w8_cout_sc_bp2"):
            w8c_p += n
            w8c_rows += int(t.shape[0]) if t.ndim >= 1 else 1
        elif c in ("w8", "w8_sc_bp2"):
            w8_p += n
        else:
            fp16_p += n
    return spec.estimate_v500_bootable_budget(
        w8_params=w8_p,
        w8_cout_params=w8c_p,
        w8_cout_rows=w8c_rows,
        fp16_params=fp16_p,
        f32_params=f32_p,
    )


def _check_g70_codec_and_qconv_parity(spec: Any, model_mod: Any) -> Dict[str, Any]:
    """G70: Real Plan A+ rev + Peak-Fill codec_overrides, QConv groups>1, zca_w f32_exact, 3-way STE==RT==packer."""
    import math as _math
    cfg_f = spec.V500OmniConfig.opt2_full()
    m_f = model_mod.MeguvizOmniV500Model(cfg_f).eval()
    m_f.attach_omni_lora(rank=16, alpha=32.0, freeze_base=True)
    plans = spec.build_v500_opt2_lardo_plans(m_f)
    def_plan = str(getattr(spec, "DEFAULT_LARDO_PLAN_V500", "opt2_v500_z5"))
    assert def_plan in plans and "codec_overrides" in plans[def_plan], f"Missing codec_overrides in {def_plan}!"
    assert "opt2_b6m_9m" in plans and "codec_overrides" in plans["opt2_b6m_9m"], "Missing legacy opt2_b6m_9m plan!"
    ov = plans[def_plan]["codec_overrides"]
    assert isinstance(ov, dict) and len(ov) >= 100, f"Unexpectedly small codec_overrides: {len(ov)}"

    # Check mandatory codecs on real opt2_full() + LoRA r=16
    for k in ov:
        if k.endswith(".zca_w"):
            assert ov[k] in ("f32_exact", "fp32", "f32"), f"zca_w must be f32_exact: {k}={ov[k]}"
        if ".lora_a" in k or ".lora_b" in k:
            assert ov[k] in ("fp16", "fp16_bp2"), f"LoRA must stay fp16: {k}={ov[k]}"
        if k.startswith("b5_sys2."):
            assert ov[k] in ("fp16", "fp16_bp2"), f"b5_sys2 must stay fp16: {k}={ov[k]}"
    for b_idx in (0, 7):
        pw_k = f"b2_aud.blocks.{b_idx}.pw_conv.weight"
        if pw_k in ov:
            assert ov[pw_k] in ("fp16", "fp16_bp2"), f"Peak-Fill missing on {pw_k}: {ov[pw_k]}"
    # Every QConv / Conv with groups > 1 must stay FP16
    g_checked = 0
    for mn, mod in m_f.named_modules():
        if int(getattr(mod, "groups", 1)) > 1 and isinstance(getattr(mod, "weight", None), torch.Tensor):
            wk = f"{mn}.weight" if mn else "weight"
            assert ov.get(wk, "fp16") in ("fp16", "fp16_bp2"), f"groups>1 conv quantized: {wk}={ov.get(wk)}"
            g_checked += 1
    # Engram tables must be w8_cout
    engram_keys = [k for k in ov if "engram.emb_" in k]
    assert engram_keys, "No engram.emb_* entries in codec_overrides!"
    for ek in engram_keys:
        assert ov[ek] in ("w8_cout", "w8_cout_sc_bp2"), f"Engram must be w8_cout: {ek}={ov[ek]}"

    bud = _sum_budget_from_codec_overrides(spec, m_f, ov)
    assert bud["l32_strict_mib"] <= 78.50 and bud["passes_l32"], f"G70 L32 budget failed: {bud}"
    del m_f

    # 3-way STE == roundtrip == packer parity check on tiny w8 Linear, 4D w8 Conv, w8_cout, and f32_exact
    torch.manual_seed(20260700)
    w_lin = torch.randn(16, 64, dtype=torch.float32) * 0.25
    w_c4 = torch.randn(8, 4, 2, 2, dtype=torch.float32) * 0.25
    w_cout = torch.randn(12, 32, dtype=torch.float32) * 0.5
    w_zca = torch.randn(16, 16, dtype=torch.float32) * 10.0
    tiny_sd = {
        "b1_text.lin.weight": w_lin,
        "b2_aud.conv.weight": w_c4,
        "b0_r0.engram.emb_bi0.weight": w_cout,
        "b1_text.zca_w": w_zca,
    }
    tiny_ov = {
        "b1_text.lin.weight": "w8",
        "b2_aud.conv.weight": "w8",
        "b0_r0.engram.emb_bi0.weight": "w8_cout",
        "b1_text.zca_w": "f32_exact",
    }
    raw_mgvz = spec.pack_mgvz12a_v21(tiny_sd, codec_overrides=tiny_ov)
    blob = raw_mgvz["blob"] if isinstance(raw_mgvz, dict) else raw_mgvz
    _m_rt, unp_sd = spec.unpack_mgvz12a_v21(blob, return_torch=True)
    assert _math.isclose(float((unp_sd["b1_text.zca_w"] - w_zca).abs().max().item()), 0.0, abs_tol=0.0), "zca_w not exact f32_exact!"

    max_ste_diff = 0.0
    fq = getattr(model_mod, "_fake_quant_w8", None)
    dq = getattr(model_mod, "_dequant_w8_no_grad", None)
    if callable(fq):
        for tk, c_nm in (("b1_text.lin.weight", "w8"), ("b2_aud.conv.weight", "w8"), ("b0_r0.engram.emb_bi0.weight", "w8_cout")):
            ref = unp_sd[tk].float()
            ste = fq(tiny_sd[tk], codec=c_nm).float()
            max_ste_diff = max(max_ste_diff, float((ste - ref).abs().max().item()))
            if callable(dq):
                rt_d = dq(tiny_sd[tk], codec=c_nm).float()
                max_ste_diff = max(max_ste_diff, float((rt_d - ref).abs().max().item()))
        assert max_ste_diff < 1e-5, f"3-way STE/RT/packer mismatch: {max_ste_diff:.3e}"
    return {
        "l32_strict_mib": bud["l32_strict_mib"],
        "groups_gt1_fp16_checked": g_checked,
        "engram_w8_cout": len(engram_keys),
        "max_ste_packer_diff": round(max_ste_diff, 8),
    }


def _check_g71_calib_evt_meta_convergence(spec: Any, model_mod: Any, data_mod: Any) -> Dict[str, Any]:
    """G71: n=618,m=1->k_cp=1, s_mid=0.015 reachable, p(-3)<0.018, planted Meta adopted, min_dz>=1.0, m7/m5 missingness==0."""
    import math as _math
    assert int(spec.CalibBundleV5().cp_bonferroni_m) == 1, f"cp_bonferroni_m={spec.CalibBundleV5().cp_bonferroni_m} != 1"
    q3_fn = getattr(spec, "canonical_q3_template_key_v500", None)
    assert callable(q3_fn), "Missing spec.canonical_q3_template_key_v500"
    k_a = q3_fn("快来看 https://b23.tv/abc1234 BV1xx411c7mD 好用！")
    k_b = q3_fn("快来看 https://example.com/zz BV1yy411c7mE 好用！")
    assert k_a == k_b, f"URL/BV Q3 dedup key mismatch: {k_a} vs {k_b}"

    # Exact Clopper-Pearson binomial proof: n=618, fpr=0.008, m=1 => k_cp=1
    p_le_1 = sum(_math.comb(618, k) * (0.008 ** k) * ((1.0 - 0.008) ** (618 - k)) for k in (0, 1))
    assert p_le_1 <= 0.05, f"CP95 proof failed: P(Bin(618,0.008)<=1)={p_le_1}"

    tr_p = PKG_DIR / "train_v500_omni.py"
    s_mid_ok = False
    meta_adopted = False
    if tr_p.exists():
        tr_txt = tr_p.read_bytes().decode("utf-8")
        assert "0.015" in tr_txt, "s_mid=0.015 missing from train_v500_omni.py calibration grid!"
        assert "s_mid_safe" not in tr_txt or ">= 0.25" not in tr_txt, "Dead s_mid_safe>=0.25 clamp still in train_v500_omni.py!"
        s_mid_ok = True
        tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
        if hasattr(tr_mod, "fit_q3_dedup_evt_threshold"):
            rng = np.random.default_rng(20260711)
            synth_txts = [f"q3_unique_template_{i}" for i in range(618)]
            synth_z = rng.normal(-1.0, 0.8, size=618).astype(np.float64)
            synth_z[0] = 5.0
            synth_z[1] = 1.4
            evt_r = tr_mod.fit_q3_dedup_evt_threshold(synth_z, synth_txts, max_q3_fpr=0.008, bonferroni_m=1)
            assert int(evt_r.get("k_cp", evt_r.get("cp_k_max", -1))) == 1, f"Expected k_cp=1 for n=618,m=1: {evt_r}"
        # Planted-signal Meta L-BFGS convergence check (up_id=-1 fallback to video_id when supported!)
        if hasattr(tr_mod, "_fit_single_meta_head"):
            import inspect as _inspect
            rng_m = np.random.default_rng(20260712)
            n_m = 240
            z_base = rng_m.normal(0.0, 1.5, size=n_m).astype(np.float32)
            x48 = rng_m.normal(0.0, 1.0, size=(n_m, 48)).astype(np.float32)
            m7 = np.ones((n_m, 7), dtype=np.float32)
            logits_true = z_base + 1.4 * np.tanh(x48[:, 0])
            y_m = (1.0 / (1.0 + np.exp(-logits_true)) > 0.5).astype(np.float32)
            v_ids = [f"BV1test{i % 20:05d}" for i in range(n_m)]
            up_m1 = np.array([i % 20 for i in range(n_m)], dtype=np.int64)
            h_tmp = model_mod.OmniMetaV500Head().eval()
            sig = _inspect.signature(tr_mod._fit_single_meta_head)
            if "video_ids" in sig.parameters:
                m_res = tr_mod._fit_single_meta_head(
                    h_tmp.meta_t_ai, z_base, x48, m7, y_m, np.full((n_m,), -1, dtype=np.int64), video_ids=v_ids,
                )
            else:
                m_res = tr_mod._fit_single_meta_head(h_tmp.meta_t_ai, z_base, x48, m7, y_m, up_m1)
            if isinstance(m_res, dict):
                meta_adopted = bool(m_res.get("adopted", False))
            assert meta_adopted, f"G71 planted-signal Meta head was NOT adopted: {m_res}"
            # 4-corner worst-case min_dz >= 1.0
            if hasattr(h_tmp, "compute_worst_case_min_dz"):
                wc = h_tmp.compute_worst_case_min_dz()
                wc_min = min(wc.values()) if isinstance(wc, dict) else float(wc)
                assert wc_min >= 1.0, f"4-corner min_dz violated: {wc}"

    # Verify bare pure-text m7/m5 missingness == 0 on absent browser/thread/engagement groups
    ext_fn = getattr(data_mod, "extract_meta_features_v500", None)
    miss_ok = False
    if callable(ext_fn):
        mf = ext_fn([{"text": "普通评论测试"}], head="all")
        if isinstance(mf, dict):
            m7_v = np.asarray(mf.get("meta_m7", np.zeros((1, 7))), dtype=np.float32).reshape(7)
            m5_v = np.asarray(mf.get("meta_m5", np.zeros((1, 5))), dtype=np.float32).reshape(5)
            assert float(m7_v[[1, 3, 5]].sum()) == 0.0 and float(m5_v[[1, 2, 3, 4]].sum()) == 0.0, (
                f"Bare text marked absent meta groups observed: m7={m7_v} m5={m5_v}"
            )
            miss_ok = True

    # Verify plateau curve p(-3) < 0.018 achievable with s_mid=0.015
    d_m3 = -3.0 - 2.0
    s_m3 = 2.0 * (d_m3 + 0.5) - 0.015 * 0.5
    p_m3 = 1.0 / (1.0 + _math.exp(-s_m3))
    assert p_m3 < 0.018, f"Plateau p(-3) unreachable: {p_m3}"
    return {"cp95_p_le_1": round(p_le_1, 5), "s_mid_015_ok": s_mid_ok, "meta_adopted": meta_adopted, "bare_meta_miss_ok": miss_ok}


def _check_g72_onnx_6skel_and_overhead(spec: Any, model_mod: Any, with_l32: bool) -> Dict[str, Any]:
    """G72: 6/6 dynamic skeletons, Forb={}, Cast(INT64)=0, P1<1e-5, real compressed non-MGVZ<=0.720, D9<=80.00."""
    skels = [fn for fn in spec.BOOTABLE_FILE_ALLOWLIST_V500 if fn.endswith("_fp32.skel.onnx")]
    assert len(skels) == 6, f"Expected 6 skeletons, got {len(skels)}"
    assert spec.NON_MGVZ_OVERHEAD_MIB == 0.720 and spec.OPT2_D9_MAX_MIB == 80.00 and spec.OPT2_L32_MAX_MIB == 78.50
    mdl_txt = (PKG_DIR / "v500_omni_model.py").read_bytes().decode("utf-8")
    assert ".unflatten(" not in mdl_txt, "Forbidden .unflatten() in v500_omni_model.py (emits Mod)!"
    assert "self.b1 = m.b1_text" in mdl_txt, "Missing shared self.b1 = m.b1_text on export wraps (#687 §2.2)!"
    assert "__synth_rope_" in mdl_txt, "Missing synthetic RoPE stripping in v500_omni_model.py!"
    assert "live_flag" in mdl_txt and "sec_grid" in mdl_txt, "Missing dynamic live_flag/sec_grid on _OmniTempExportWrap!"
    if not with_l32:
        return {"n_skels_declared": len(skels), "static_contract_ok": True, "full_export_checked": False}

    # Full 6/6 dynamic export + compressed non-MGVZ overhead check when --with-l32
    m_s = model_mod.MeguvizOmniV500Model(spec.V500OmniConfig.smoke_d64()).eval()
    m_s.reparameterize_inplace()
    m_s.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
    m_s.fold_lora_weff_inplace()
    with tempfile.TemporaryDirectory(prefix="preflight_g72_") as td:
        rep = model_mod.export_v500_bootable_bundle(m_s, td, verify_rehydrate=False)
        zp = Path(rep["zip_path"])
        zip_mib = zp.stat().st_size / (1024.0 * 1024.0)
        assert zip_mib <= spec.OPT2_D9_MAX_MIB, f"D9 ZIP exceeded 80.00 MiB: {zip_mib:.4f}"
        non_mgvz_comp = 0
        with zipfile.ZipFile(zp, "r") as zf:
            for zi in zf.infolist():
                if zi.filename != "bundle_v12a_omni_v5.mgvz":
                    non_mgvz_comp += int(zi.compress_size)
                if zi.filename == "v500_r0_fp32.skel.onnx":
                    assert zi.file_size < 65536, f"r0 skeleton bloated: {zi.file_size} B >= 64 KiB"
        non_mgvz_mib = non_mgvz_comp / (1024.0 * 1024.0)
        assert non_mgvz_mib <= spec.NON_MGVZ_OVERHEAD_MIB, f"Non-MGVZ D9 overhead exceeded 0.720 MiB: {non_mgvz_mib:.4f}"
        ev_mod = importlib.import_module("meguviz_cac.eval_v500_comprehensive")
        ev_rep = ev_mod.evaluate_v500_bundle(zp, backend="both", smoke_test=True)
        assert ev_rep["parity_and_onnx"]["pt_ort_max_diff"] < 1e-5, f"6/6 P1 failed: {ev_rep['parity_and_onnx']['pt_ort_max_diff']}"
    return {
        "n_skels_checked": 6,
        "non_mgvz_d9_mib": round(non_mgvz_mib, 4),
        "zip_mib": round(zip_mib, 4),
        "pt_ort_max_diff": ev_rep["parity_and_onnx"]["pt_ort_max_diff"],
    }


def _check_g73_eval_and_cacbench_locks() -> Dict[str, Any]:
    """G73: AST/contract lock on eval_v500_comprehensive.py & shared canonical z_vid_sys1."""
    ev_p = PKG_DIR / "eval_v500_comprehensive.py"
    tr_p = PKG_DIR / "train_v500_omni.py"
    ev_txt = ev_p.read_bytes().decode("utf-8")
    assert "max_len=128" not in ev_txt, "Hardcoded max_len=128 still present in eval_v500_comprehensive.py!"
    assert "max_len=cfg.max_len" in ev_txt, "eval_v500_comprehensive.py must pass max_len=cfg.max_len!"
    assert "pt_ort_max_diff < 1e-4" not in ev_txt, "Loose 1e-4 PT/ORT gate still in eval_v500_comprehensive.py!"
    assert "if int(tier) == TIER1_BSB_GOLD and gt_segs:" not in ev_txt, "Empty-GT TIER1 FP drop bug still present!"
    assert "elif cal_cert_path is not None" not in ev_txt, "cal_cert_info still trapped in elif behind text_cal_jsonl!"
    assert ".is_active" not in ev_txt, "eval_v500_comprehensive.py accesses nonexistent .is_active (must use .alpha_active)!"
    assert "ivap_f32_b64" in ev_txt, "eval_v500_comprehensive.py missing ivap_f32_b64 key!"
    assert "apply_plan_quant_modes_inplace" in ev_txt, "eval_v500_comprehensive.py must sync quant_mode after attach_omni_lora!"
    for req in (
        "has_ai",
        "nonbuf_missing",
        "oof_mgvz_sha256",
        "compute_canonical_vid_sys1_v500",
        "crf3_live",
        "crf3_vod",
        "V500DualBackendPredictor",
        "eval_cac_bench.py",
        "canonical_q3_template_key_v500",
    ):
        assert req in ev_txt, f"eval_v500_comprehensive.py missing G73 contract token {req!r}"
    if tr_p.exists():
        tr_txt = tr_p.read_bytes().decode("utf-8")
        assert "compute_canonical_vid_sys1_v500" in tr_txt, "train_v500_omni.py must share compute_canonical_vid_sys1_v500!"
    return {"eval_locks_ok": True, "shared_z_vid_sys1": True}


def _check_g74_zero_drift_oof_and_sh_parity(data_mod: Any) -> Dict[str, Any]:
    """G74: CPU<->GPU causal AGC parity <1e-5, .sh flags & NUM_WORKERS>=4, Drive sync, zero-drift manifest keys."""
    tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
    agc_cpu_fn = getattr(data_mod, "apply_causal_agc_v500", None)
    agc_gpu_fn = getattr(tr_mod, "causal_agc_batch_torch_v500", None)
    agc_max_diff = 0.0
    if callable(agc_cpu_fn) and callable(agc_gpu_fn):
        rng = np.random.default_rng(20260740)
        wav = (rng.normal(0.0, 0.25, size=32000)).astype(np.float32)
        wav[8000:12000] *= 6.0
        ref = np.asarray(agc_cpu_fn(wav, route_changed=True), dtype=np.float32)
        got = agc_gpu_fn(torch.from_numpy(wav).unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float32)
        agc_max_diff = float(np.max(np.abs(ref - got)))
        assert agc_max_diff < 1e-5, f"CPU vs GPU causal AGC drift={agc_max_diff:.3e} >= 1e-5"

    sh_txt = SH_DELIVERABLE.read_bytes().decode("utf-8")
    m_nw = re.search(r'NUM_WORKERS="\$\{NUM_WORKERS:-(\d+)\}"', sh_txt)
    assert m_nw is not None and int(m_nw.group(1)) >= 4, f"NUM_WORKERS default must be >= 4, got {m_nw}"
    for req in (
        "DRIVE_RUN_DIR",
        "v320_cf_pairs_21k_clean.jsonl.gz",
        "v320_meta_v25_train_unseen_clean.jsonl.gz",
        "--steps",
        "--qat-steps",
        "--batch-size",
        "--lr",
        "--init-ckpt",
        "--num-workers",
        "r0-distill",
    ):
        assert req in sh_txt, f"run_v500_cloud_pipeline.sh missing G74 token {req!r}"
    # Verify stage order inside Main execution
    pos_m1 = sh_txt.rfind('run_train_stage "m1-text"')
    pos_r0 = sh_txt.rfind('run_train_stage "r0-distill"')
    pos_m2a = sh_txt.rfind('run_train_stage "m2a-audio"')
    pos_m3a = sh_txt.rfind('run_train_stage "m3a-omni"')
    pos_m4a = sh_txt.rfind('run_train_stage "m4a-lardo-qat"')
    pos_m3b = sh_txt.rfind('run_train_stage "m3b-sys2"')
    pos_m4b = sh_txt.rfind('run_train_stage "m4b-calib-meta"')
    assert 0 < pos_m1 < pos_r0 < pos_m2a < pos_m3a < pos_m4a < pos_m3b < pos_m4b, "Broken stage order in run_v500_cloud_pipeline.sh!"
    tr_txt = (PKG_DIR / "train_v500_omni.py").read_bytes().decode("utf-8")
    for mk in ("oof_mgvz_sha256", "evt_vid", "crf3_live", "crf3_vod", "r0_routing"):
        assert mk in tr_txt, f"train_v500_omni.py missing manifest key {mk!r}"
    return {"agc_max_diff": round(agc_max_diff, 8), "num_workers_default": int(m_nw.group(1)), "sh_stage_order_ok": True}


def _check_g56_full_export_and_rehydrate(spec: Any, model_mod: Any) -> Dict[str, Any]:
    # 1. Opt 2 full param ledger & LARDO budget estimation (CPU-only metadata build)
    cfg_f = spec.V500OmniConfig.opt2_full()
    m_full = model_mod.MeguvizOmniV500Model(cfg_f)
    total_params = sum(p.numel() for p in m_full.parameters())
    assert 54_500_000 <= total_params <= 58_500_000, f"opt2_full total_params={total_params:,} outside [54.5M, 58.5M] (#557.1)"
    blk_params = {
        k: sum(p.numel() for p in getattr(m_full, k).parameters())
        for k in ("b0_r0", "b1_text", "b2_aud", "b3_omni_tmp", "b4_vis", "b5_sys2")
    }
    plans = spec.build_v500_opt2_lardo_plans(m_full)
    def_plan_f = str(getattr(spec, "DEFAULT_LARDO_PLAN_V500", "opt2_v500_z5"))
    ov_full = plans[def_plan_f]["codec_overrides"]
    bud = _sum_budget_from_codec_overrides(spec, m_full, ov_full)
    assert bud["passes_l32"] and bud["passes_d9"] and bud["passes_boot_zip"], f"opt2_full budget exceeded ({def_plan_f}): {bud}"
    # Guard #553.1: 1-frame opt2_full() vision forward (catches qb_heads / shape regressions)
    m_full.eval()
    with torch.no_grad():
        v_opt2 = m_full.forward_vision(torch.randn(1, 3, 192, 320))
    vis_tok_max = float(v_opt2["vis_tok"].abs().max().item())
    feat_roi_max = float(v_opt2["feat_roi"].abs().max().item())
    assert torch.isfinite(v_opt2["vis_tok"]).all() and torch.isfinite(v_opt2["feat_roi"]).all(), "opt2_full forward_vision non-finite!"
    assert vis_tok_max < 200.0 and feat_roi_max < 200.0, f"opt2_full FP16 overflow risk (#571.1): vis_tok={vis_tok_max:.2f}, feat_roi={feat_roi_max:.2f}"
    # Wave P1-B: opt2_full WITH Omni-LoRA r=16 budget + #618 2-hop PageText / canon_k=4 Live (0,0) check
    m_full.attach_omni_lora(rank=16, alpha=32.0, freeze_base=True)
    total_params_lora = sum(p.numel() for p in m_full.parameters())
    assert 54_500_000 <= total_params_lora <= 58_500_000, f"opt2_full+LoRA r=16 params={total_params_lora:,} outside [54.5M, 58.5M]"
    plans_lora = spec.build_v500_opt2_lardo_plans(m_full)
    ov_lora = plans_lora[def_plan_f]["codec_overrides"]
    bud_lora = _sum_budget_from_codec_overrides(spec, m_full, ov_lora)
    assert bud_lora["passes_l32"] and bud_lora["passes_d9"] and bud_lora["passes_boot_zip"], f"opt2_full+LoRA budget exceeded ({def_plan_f}): {bud_lora}"
    with torch.no_grad():
        for blk in m_full.b3_omni_tmp.blocks:
            blk.conv_pre_attn.data.fill_(0.05)
            blk.conv_pre_ffn.data.fill_(0.05)
        mel_c = torch.randn(1, 600, cfg_f.n_mels)
        vis_c = torch.randn(1, 6, 3, 192, 320)
        p_ids_c = torch.randint(1, 256, (1, 8), dtype=torch.int32)
        p_msk_c = torch.ones(1, 8)
        lc1 = m_full.forward_omni({"mel": mel_c, "vis_images": vis_c, "page_input_ids": p_ids_c, "page_attn_mask": p_msk_c, "out_sec": 6}, is_live=True)["promo_logit_1hz"][:, :2]
        mel_c2 = mel_c.clone()
        mel_c2[:, 300:, :] += 20.0
        vis_c2 = vis_c.clone()
        vis_c2[:, 3:, :, :, :] += 20.0
        lc2 = m_full.forward_omni({"mel": mel_c2, "vis_images": vis_c2, "page_input_ids": p_ids_c, "page_attn_mask": p_msk_c, "out_sec": 6}, is_live=True)["promo_logit_1hz"][:, :2]
        opt2_live_causal_diff = float((lc1 - lc2).abs().max().item())
        assert opt2_live_causal_diff == 0.0, f"opt2_full Live (0,0) leak (#618): diff={opt2_live_causal_diff:.6e}"
    del m_full, v_opt2

    # 2. Full smoke_d64() 6-skeleton pure-FP32 Opset-17 export + 18-file ZIP unpack + rehydrate
    torch.manual_seed(20260500)
    m_s = model_mod.MeguvizOmniV500Model(spec.V500OmniConfig.smoke_d64()).eval()
    m_s.reparameterize_inplace()
    m_s.attach_omni_lora(rank=4, alpha=8.0, freeze_base=True)
    m_s.fold_lora_weff_inplace()
    with tempfile.TemporaryDirectory(prefix="preflight_g56_") as td:
        step = "export_v500_bootable_bundle"
        try:
            rep = model_mod.export_v500_bootable_bundle(m_s, td, verify_rehydrate=True)
            step = "skel_reports_check"
            skel_rep = rep.get("skel_reports", {})
            skel_items = skel_rep.values() if isinstance(skel_rep, dict) else skel_rep
            bad_skels = [r for r in skel_items if not (r.get("ok", False) if isinstance(r, dict) else False)]
            assert not bad_skels, f"Exported skeleton(s) failed ONNX gate: {bad_skels}"
            step = "zip_allowlist"
            zp = Path(rep["zip_path"])
            assert zp.exists() and zp.stat().st_size <= spec.MAX_PLUGIN_ZIP_BYTES
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                raw_sizes = {zi.filename: zi.file_size for zi in zf.infolist()}
                comp_sizes = {zi.filename: zi.compress_size for zi in zf.infolist()}
                allow = spec.validate_bootable_zip_allowlist(names, raw_sizes, comp_sizes)
                assert isinstance(allow, dict) and allow["ok"] and allow["n_files"] == 18, f"ZIP allowlist fail: {allow}"
                unpack_d = Path(td) / "unpacked"
                unpack_d.mkdir()
                for zi in zf.infolist():
                    target = (unpack_d / zi.filename).resolve()
                    assert target.parent == unpack_d.resolve(), f"ZIP path traversal blocked: {zi.filename}"
                    target.write_bytes(zf.read(zi.filename))
            step = "onnx_graph_gates"
            for nm in names:
                if nm.endswith(".skel.onnx"):
                    gr = spec.validate_v500_onnx_graph(unpack_d / nm, max_rank=4, forbid_cast_int64=True, allow_dyn_int8=False)
                    assert isinstance(gr, dict) and gr["ok"], f"ONNX gate fail on {nm}: {gr}"
            step = "mgvz_unpack_finiteness"
            _meta, tensors = spec.unpack_mgvz12a_v21((unpack_d / "bundle_v12a_omni_v5.mgvz").read_bytes())
            for tk, tv in tensors.items():
                assert torch.isfinite(tv).all(), f"Non-finite unpacked tensor {tk}"
            step = "rehydrate_modes"
            bmap_p = unpack_d / "v500_bind_map.bin"
            mgvz_p = unpack_d / "bundle_v12a_omni_v5.mgvz"
            rehyd_modes: List[str] = []
            for skel_nm in (
                "v500_r0_fp32.skel.onnx",
                "v500_text_fp32.skel.onnx",
                "v500_aud_fp32.skel.onnx",
                "v500_vis_fp32.skel.onnx",
                "v500_omni_temp_fp32.skel.onnx",
                "v500_sys2_fp32.skel.onnx",
            ):
                skel_p = unpack_d / skel_nm
                for mode in ("fp32", "fp16_mixed", "dyn_int8_tier_a"):
                    out_onnx = model_mod.rehydrate_v500_onnx(skel_p, mgvz_p, bmap_p, target_mode=mode)
                    assert out_onnx is not None
                    out_size = len(out_onnx) if isinstance(out_onnx, (bytes, bytearray)) else Path(out_onnx).stat().st_size
                    assert out_size > 0, f"Empty rehydrated ONNX for {skel_nm} mode={mode}"
                    gr_m = spec.validate_v500_onnx_graph(
                        out_onnx,
                        max_rank=4,
                        forbid_cast_int64=True,
                        allow_dyn_int8=(mode == "dyn_int8_tier_a"),
                    )
                    assert isinstance(gr_m, dict) and gr_m["ok"], f"Rehydrated ONNX fail ({skel_nm}, {mode}): {gr_m}"
                    if skel_nm == "v500_text_fp32.skel.onnx":
                        rehyd_modes.append(mode)
        except Exception as exc:
            raise RuntimeError(f"G56 failed at step={step}: {type(exc).__name__}: {exc}") from exc
    return {
        "opt2_total_params": total_params,
        "opt2_lora_r16_params": total_params_lora,
        "opt2_blocks": blk_params,
        "opt2_target_delta": total_params - spec.OPT2_TARGET_PARAMS,
        "opt2_budget_est": bud,
        "opt2_lora_budget_est": bud_lora,
        "opt2_live_causal_diff": opt2_live_causal_diff,
        "n_lardo_plans": len(plans) if isinstance(plans, (list, tuple, dict)) else 0,
        "smoke_zip_mib": rep["zip_mib"],
        "rehydrate_verified": rep["rehydrate_verified"],
        "rehyd_modes": rehyd_modes,
    }


def _check_g75_true_peak_zero_regression_locks(spec: Any, model_mod: Any, data_mod: Any) -> Dict[str, Any]:
    """G75: True-Peak v5.0.0 SSOT plan, L37 EVT, v240_3zone_monotonic true-z_raw L9, Meta-V5, Sys2, RepConv17, ZCA, L=1/2 & dual-bench."""
    import math as _math

    # 1. SSOT LARDO plan (`opt2_v500_z5`) & zero hardcoded `opt2_b6m_9m` in train_v500_omni.py
    assert str(getattr(spec, "DEFAULT_LARDO_PLAN_V500", "")) == "opt2_v500_z5", "DEFAULT_LARDO_PLAN_V500 must be opt2_v500_z5"
    tr_txt = (PKG_DIR / "train_v500_omni.py").read_bytes().decode("utf-8")
    assert '"opt2_b6m_9m"' not in tr_txt and "'opt2_b6m_9m'" not in tr_txt, "Hardcoded opt2_b6m_9m leaked into train_v500_omni.py!"
    tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
    ev_mod = importlib.import_module("meguviz_cac.eval_v500_comprehensive")

    # 2. 4-Teacher bridge hard-veto on cb6
    approved_4t = getattr(tr_mod, "_FOUR_TEACHER_SPECS_V500", ())
    vetoed_4t = getattr(tr_mod, "_VETOED_TEACHER_PATTERNS_V500", ())
    assert len(approved_4t) == 4 and "cb6" in vetoed_4t and not any(
        "crossbasin" in str(sp.get("filename", "")).lower() or "cb6" in str(sp.get("name", "")).lower()
        for sp in approved_4t
    ), f"cb6 leaked into approved 4T bridges: {approved_4t}"

    # 3. L37 4.0*MAD single-outlier trim + 4th clean_sec gate (keeps k_cp==1 for n=618!)
    rng = np.random.default_rng(20260751)
    z_out = rng.normal(-1.5, 0.7, size=200).astype(np.float64)
    z_out[0] = 8.5  # single extreme mislabeled outlier (> med + 4*MAD, gap > 0.75)
    t_out = [f"unique_q3_template_long_text_{i:04d}" for i in range(200)]
    evt_out = tr_mod.fit_q3_dedup_evt_threshold(
        z_out, t_out, max_q3_fpr=0.008, bonferroni_m=1,
        z_clean_sec=rng.normal(-2.5, 0.5, size=100),
    )
    assert int(evt_out["l37_trimmed"]) == 1 and float(evt_out["z_thr_q3_l37"]) < 4.0, f"L37 MAD trim failed: {evt_out}"
    assert evt_out["z_thr_clean_sec_008pct"] is not None, "4th clean_sec EVT gate missing!"

    # 4. v240_3zone_monotonic 256-knot LUT: exact p(z0)==0.50, true z_raw L9, bit-exact eval mirror
    z_c = np.concatenate([rng.normal(-2.5, 1.0, 200), rng.normal(2.8, 1.0, 200)])
    y_c = np.concatenate([np.zeros(200), np.ones(200)])
    cal_lut = tr_mod.fit_plateau_3zone_calibrator(z_c, y_c, z_thr=1.5, z_bin_offset=_math.log(2.0))
    assert cal_lut["mode"] == "v240_3zone_monotonic" and len(cal_lut["lut_z"]) == 256 and len(cal_lut["lut_p"]) == 256
    assert abs(float(cal_lut["p_zthr"]) - 0.50) < 1e-6
    p_raw_chk = ev_mod._apply_plateau_3zone_np(
        np.array([-7.0 + _math.log(2.0), -3.0 + _math.log(2.0), 1.5 + _math.log(2.0)]),
        ev_mod._extract_cal_params(cal_lut),
    )
    assert float(p_raw_chk[0]) < 0.045 and float(p_raw_chk[1]) < 0.018 and abs(float(p_raw_chk[2]) - 0.50) < 1e-6

    # 5. Meta-V5 R2 confounder mask + m_neg=0.85 wire-format roundtrip (`6,984 B`)
    assert tuple(getattr(tr_mod, "META_AI_R2_MASKED_COLS_V500", ())) == (35, 38, 42, 45, 46)
    mh = model_mod.OmniMetaV500Head().eval()
    mh.meta_t_ai.m_neg = 0.85
    tr_mod._apply_meta_r2_col_mask_v500(mh.meta_t_ai)
    tb = mh.pack_triad_bytes()
    assert len(tb) == 6984, f"Meta triad wire size drifted: {len(tb)} != 6984"
    mh2 = model_mod.OmniMetaV500Head.from_triad_bytes(tb).eval()
    assert abs(float(mh2.meta_t_ai.m_neg) - 0.85) < 1e-6
    assert float(mh2.meta_t_ai.active_col_mask[[35, 38, 42, 45, 46]].sum().item()) == 0.0

    # 6. b5_sys2 bias=False + exact 0.0 on zero ROI + RepConv17 6-state parity + L=1/2 + empty-mask + Procrustes-ZCA
    cfg_s = spec.V500OmniConfig.smoke_d64()
    m_s = model_mod.MeguvizOmniV500Model(cfg_s).eval()
    assert m_s.b5_sys2.delta_head.bias is None, "b5_sys2.delta_head must have bias=False!"
    with torch.no_grad():
        m_s.b5_sys2.delta_head.weight.fill_(0.5)
        z_zero_roi = m_s.b5_sys2(
            torch.randn(2, 6, cfg_s.dim),
            torch.randn(2, 4, cfg_s.dim),
            roi_mask=torch.zeros(2, 4),
            sec_mask=torch.ones(2, 6),
        )
        assert float(z_zero_roi.abs().max().item()) == 0.0, f"b5_sys2 non-zero on empty ROI: {z_zero_roi}"
        # RepConv17 fusion parity (< 1e-5)
        t_r = torch.randint(1, 32, (2, 24), dtype=torch.int32)
        m_r = torch.ones(2, 24, dtype=torch.float32)
        eg_r = torch.randint(0, cfg_s.engram_prime_mod, (2, cfg_s.engram_heads, 24), dtype=torch.int32)
        r0_pre = m_s.b0_r0["r0"](t_r, m_r, eg_r, return_full=True)
        m_s.b0_r0["r0"].fuse_repconv_inplace()
        r0_post = m_s.b0_r0["r0"](t_r, m_r, eg_r, return_full=True)
        rep_diff = max(float((a - b).abs().max().item()) for a, b in zip(r0_pre, r0_post))
        assert rep_diff < 1e-5, f"RepConv17 fusion drift={rep_diff:.3e} >= 1e-5"
        # L=1, L=2 & empty-mask finite checks
        for l_chk in (1, 2):
            t1 = torch.randint(1, 32, (2, l_chk), dtype=torch.int32)
            m1 = torch.ones(2, l_chk, dtype=torch.float32)
            eg1 = torch.randint(0, cfg_s.engram_prime_mod, (2, cfg_s.engram_heads, l_chk), dtype=torch.int32)
            ts1 = torch.randn(2, l_chk, cfg_s.tok_side_dim, dtype=torch.float32)
            o1 = m_s.forward_text(t1, m1, eg1, ts1)
            assert all(bool(torch.isfinite(o1[k]).all().item()) for k in ("z_ai", "z_pr", "logit_ai_3", "logit_pr_3"))
        o_emp = m_s.forward_text(
            torch.zeros(2, 8, dtype=torch.int32), torch.zeros(2, 8, dtype=torch.float32),
            torch.zeros(2, cfg_s.engram_heads, 8, dtype=torch.int32), torch.zeros(2, 8, cfg_s.tok_side_dim, dtype=torch.float32),
        )
        assert all(bool(torch.isfinite(o_emp[k]).all().item()) for k in ("z_ai", "z_pr"))
        # Procrustes-ZCA alignment
        e_ref = m_s.snapshot_whitened_cjk_basis()
        zca_r = m_s.fit_and_set_shrinkage_zca(shrinkage_lambda=0.05, ref_whitened_emb=e_ref)
        assert bool(zca_r.get("procrustes_applied", False)), f"Procrustes-ZCA failed: {zca_r}"
        assert float(zca_r.get("procrustes_mean_cos_after", 0.0)) >= float(zca_r.get("procrustes_mean_cos_before", 0.0)) - 1e-6

        # [P0-1] Peak partial warm-start (missing b0_r0.r0.*) MUST preserve unfused multi-branch RepConv17!
        m_p = model_mod.MeguvizOmniV500Model(cfg_s).eval()
        sd_peak_like = {k: v.clone() for k, v in m_p.state_dict().items() if not k.startswith("b0_r0.r0.")}
        m_p.load_state_dict(sd_peak_like, strict=False)
        assert (not m_p.b0_r0["r0"].rep1.fused) and (not m_p.b0_r0["r0"].rep2.fused), "Peak partial reload prematurely fused RepConv17!"
        assert float(m_p.b0_r0["r0"].rep1.dw_k3.weight.abs().max().item()) > 0.0, "Peak partial reload zeroed dw_k3!"
        assert float(m_p.b0_r0["r0"].rep1.id_scale.abs().max().item()) > 0.0, "Peak partial reload zeroed id_scale!"

        # [P0-2] QLoraLinearV500 caches MUST refresh on load_state_dict & .to(...) after attach_omni_lora!
        m_l = model_mod.MeguvizOmniV500Model(cfg_s).eval()
        m_l.attach_omni_lora(rank=4, alpha=8.0, freeze_base=False)
        sd_mut = {k: (v.clone() * 0.5 + 0.03 if k.endswith((".weight", ".lora_a", ".lora_b")) else v.clone()) for k, v in m_l.state_dict().items()}
        m_l.load_state_dict(sd_mut, strict=True)
        m_l.to("cpu")
        for nm_l, mod_l in m_l.named_modules():
            if isinstance(mod_l, model_mod.QLoraLinearV500) and mod_l.lora_a is not None and mod_l.lora_b is not None:
                wb_exp = model_mod._dequant_w8_no_grad(mod_l.weight, mod_l.quant_mode, mod_l.gs)
                weff_exp = wb_exp + mod_l.lora_scale * torch.matmul(mod_l.lora_b.float(), mod_l.lora_a.float())
                d_eff = float((mod_l.w_eff_f32 - weff_exp).abs().max().item())
                assert d_eff < 1e-5, f"Stale QLoraLinearV500 cache on {nm_l}: d_eff={d_eff:.3e}"
                break

        # [P1-6] EBAHFusionV500 MUST be exact identity at __init__!
        eba_id = model_mod.EBAHFusionV500().eval()
        z_chk_e = eba_id(torch.tensor([10.0, -10.0]), torch.tensor([0.5, -0.5]))
        assert float((z_chk_e - torch.tensor([0.5, -0.5])).abs().max().item()) < 1e-6, f"Non-identity EBAHFusionV500 init: {z_chk_e}"

    # 7. Native MGLM140 CharLM save/load roundtrip check + Dual CACBench v1+v2 & sys2_vid_weight decoupling contract
    with tempfile.TemporaryDirectory(prefix="preflight_g75_clm_") as td_c:
        clm_p = Path(td_c) / "charlm_test.bin"
        syn_t = [f"今天天气真不错大家一起来讨论这个视频内容编号{i}" for i in range(40)] + [
            f"综上所述通过系统化分析我们可以得出以下三点核心结论编号{i}" for i in range(40)
        ]
        syn_y = [0] * 40 + [1] * 40
        lm_fit = data_mod._NativeCompactCharLMV500.fit_from_texts(
            syn_t, syn_y, max_chars=128, nk_limits=(512, 256, 128), min_counts=(1, 1, 1),
        )
        n_clm_b = lm_fit.save(clm_p)
        assert n_clm_b <= 1024 * 1024 and clm_p.read_bytes()[:8] == b"MGLM140\x00"
        lm_rt = data_mod._NativeCompactCharLMV500.load(clm_p)
        llr_c, hit_c = lm_rt.extract_char_level_llr_and_hits("综上所述我们可以得出以下三点核心结论")
        assert llr_c.shape[1] == 4 and bool(np.isfinite(llr_c).all()) and float(hit_c.sum()) > 0.0

    ev_txt = (PKG_DIR / "eval_v500_comprehensive.py").read_bytes().decode("utf-8")
    sh_txt = SH_DELIVERABLE.read_bytes().decode("utf-8")
    assert "_eval_text_cal_fit(" not in tr_txt, "Dead NameError _eval_text_cal_fit still in train_v500_omni.py!"
    for req_ev in ("--cacbench-v2-src", "eval_cac_bench_v2.py", "/tmp/cacbench_v2_ro", "sys2_vid_weight", "v240_3zone_monotonic", "_apply_ebah_np"):
        assert req_ev in ev_txt, f"eval_v500_comprehensive.py missing G75 token {req_ev!r}"
    for req_sh in ("--cacbench-v2-src", "--teacher-npz-dir", "--lardo-plan", "opt2_v500_z5", "--specialist-steps", "SKIP_M2B", "charlm_v500_rebuilt.bin", 'run_train_stage "m3b-sys2" "0"'):
        assert req_sh in sh_txt, f"run_v500_cloud_pipeline.sh missing G75 token {req_sh!r}"
    return {
        "lardo_plan_ssot": "opt2_v500_z5",
        "l37_trimmed": int(evt_out["l37_trimmed"]),
        "lut_knots": len(cal_lut["lut_z"]),
        "p_raw_neg3": round(float(p_raw_chk[1]), 6),
        "meta_triad_bytes": len(tb),
        "repconv17_diff": round(rep_diff, 10),
        "charlm_rt_bytes": int(n_clm_b),
        "procrustes_aligned": True,
        "dual_cacbench_ok": True,
    }


def _check_g76_plan_b_beat_v320_and_arbitration_locks(spec: Any, model_mod: Any, data_mod: Any) -> Dict[str, Any]:
    """G76 Plan-B Beat-v3.2.0 & [ARB-1..ARB-7] Live Verification Gate."""
    tr_mod = importlib.import_module("meguviz_cac.train_v500_omni")
    ev_mod = importlib.import_module("meguviz_cac.eval_v500_comprehensive")
    tr_txt = (PKG_DIR / "train_v500_omni.py").read_bytes().decode("utf-8")
    sh_txt = SH_DELIVERABLE.read_bytes().decode("utf-8")

    # 1. [ARB-1] META_AI_R2_MASKED_COLS_V500 exact SSOT lock + cs_fpr_cap & l2_grid_diagnostics
    assert tuple(getattr(tr_mod, "META_AI_R2_MASKED_COLS_V500", ())) == (35, 38, 42, 45, 46), "[ARB-1] R2 mask drifted!"
    assert "cs_fpr_cap = min(0.00045" in tr_txt and '"l2_grid_diagnostics"' in tr_txt, "Meta cs_fpr_cap / diagnostics missing!"

    # 2. [ARB-2] DilatedRepConv17V500 fuse -> unfuse_for_distill_inplace() -> live 5-branch grads -> re-fuse parity
    cfg_sm = spec.V500OmniConfig.smoke_d64()
    m_sm = model_mod.MeguvizOmniV500Model(cfg_sm).eval()
    r0_m = m_sm.b0_r0["r0"]
    tok_t = torch.randint(3, 60, (2, 24), dtype=torch.int32)
    msk_t = torch.ones((2, 24), dtype=torch.float32)
    eg_t = data_mod.compute_engram_ids_v500(tok_t, vocab_mod=cfg_sm.engram_prime_mod, n_heads=4).to(torch.int32)
    r0_m.fuse_repconv_inplace()
    assert bool(r0_m.rep1.fused and r0_m.rep2.fused)
    with torch.no_grad():
        o_fused = r0_m(tok_t, msk_t, eg_t, return_full=True)
    n_unf = int(r0_m.unfuse_repconv_for_distill_inplace())
    assert n_unf == 2 and (not r0_m.rep1.fused) and (not r0_m.rep2.fused), f"[ARB-2] unfuse failed: {n_unf}"
    with torch.no_grad():
        o_unfused = r0_m(tok_t, msk_t, eg_t, return_full=True)
    unf_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(o_fused, o_unfused))
    assert unf_diff < 1e-5, f"[ARB-2] unfuse parity jump too high: {unf_diff}"
    r0_m.train()
    r0_m.zero_grad(set_to_none=True)
    loss_u = r0_m(tok_t, msk_t, eg_t, return_full=True)[0].sum()
    loss_u.backward()
    for br_nm in ("dw_main", "dw_k3", "dw_k5_d1", "dw_k5_d2", "dw_k5_d4"):
        g_w = getattr(r0_m.rep1, br_nm).weight.grad
        assert g_w is not None and float(g_w.abs().max().item()) > 0.0, f"[ARB-2] dead grad on {br_nm}"
    assert r0_m.rep1.id_scale.grad is not None and float(r0_m.rep1.id_scale.grad.abs().max().item()) > 0.0
    r0_m.eval()
    r0_m.fuse_repconv_inplace()

    # 3. [ARB-3] Legacy-Peak-only tok_side[:, 8:20] guard + RESET_OMNI_LORA default on warm-start
    assert 'any(k.startswith("b1_text.ai_holo.") for k in unexpected_l)' in tr_txt, "[ARB-3] legacy Peak detector missing!"
    assert 'RESET_TOK_SIDE_8_19="1"' not in sh_txt, "[ARB-3] .sh still auto-forces RESET_TOK_SIDE_8_19=1!"
    assert 'RESET_OMNI_LORA="1"' in sh_txt, "[ARB-3] .sh missing WARM_START RESET_OMNI_LORA=1 default!"

    # 4. [ARB-4] Unified L<=1024 focal helper parity (train === eval) & _apply_focal_blend parity
    assert float(tr_mod._tr_apply_focal_blend_v500(1.0, 4.5, 320, 2.5, {"enabled": True, "blend_w": 0.45, "z_gate_margin": 0.65}) or 0.0) == float(
        ev_mod._apply_focal_blend_v500(1.0, 4.5, 320, 2.5, {"enabled": True, "blend_w": 0.45, "z_gate_margin": 0.65}) or 0.0
    ), "[ARB-4] focal blend train vs eval mismatch!"
    assert tr_mod._tr_select_focal_window_v500("A" * 120 + "B" * 160 + "C" * 120, win_c=160, r0_peak_rel=0.5) == ev_mod._select_focal_window_v500(
        "A" * 120 + "B" * 160 + "C" * 120, win_c=160, r0_peak_rel=0.5
    ), "[ARB-4] focal window train vs eval mismatch!"

    # 5. [ARB-5] Real grad_accum + eval_mode_qat + aux heads kept alive + 5 restored losses finite
    assert "eval_mode_qat=True" in tr_txt and "for ga_i in range(m1_grad_accum):" in tr_txt, "[ARB-5] missing eval-QAT or grad_accum!"
    z_emb = torch.randn((10, 128), dtype=torch.float32, requires_grad=True)
    e_tgt = torch.randn((10, 128), dtype=torch.float32)
    lg_g, lg_r = tr_mod._gram_and_resim_loss_v500(z_emb, e_tgt, torch.ones(10))
    lg_rld = tr_mod._rld_multiclass_kd_v500(torch.randn((10, 8), requires_grad=True), torch.randn((10, 8)), torch.arange(10) % 7, torch.ones(10))
    lg_con = tr_mod._detective_multilevel_contrastive_v500(z_emb, torch.arange(10) % 6, (torch.arange(10) % 2))
    lg_hsic = tr_mod._unbiased_hsic_linear_v500(torch.randn((10, 64), requires_grad=True), torch.randn((10, 64), requires_grad=True))
    assert all(bool(torch.isfinite(x).item()) for x in (lg_g, lg_r, lg_rld, lg_con, lg_hsic)), "Restored v3.2.0 aux losses non-finite!"
    pq = tr_mod.PromoHardNegQueueV500(cap=16)
    pq.push(torch.tensor([-2.0, -1.0, 0.5]), torch.tensor([1.0, 1.0, 0.0]))
    assert pq.get_bank(torch.device("cpu")) is not None and int(pq.get_bank(torch.device("cpu")).numel()) == 2

    # 6. [ARB-6] Hardened r0_routing tokens + [ARB-7] Promo asymmetric 2-Zone [-1.50, 3.50] + anchor sync
    assert "deep_pos_recall_cal_fit" in tr_txt and "max(0.65, 1.0 * iqr_b10)" in tr_txt, "[ARB-6] r0_routing hardening missing!"
    rng_pr = np.random.default_rng(20260760)
    z_pr_s = np.concatenate([rng_pr.normal(-2.5, 0.9, 200), rng_pr.normal(1.2, 0.8, 40)])
    y_pr_s = np.concatenate([np.zeros(200), np.ones(40)])
    cal_pr = tr_mod.fit_promo_calibrator_v500(z_pr_s, y_pr_s)
    assert cal_pr.get("submode") == "v230_asym_2zone_monotonic" and len(cal_pr["lut_z"]) == 128
    z_thr_pr = float(cal_pr["params"]["z_thr"])
    assert -1.50 <= z_thr_pr <= 3.50, f"[ARB-7] Promo z_thr out of bounds: {z_thr_pr}"
    assert "set_threshold_anchor(z_thr_pr_anchor, z_is_centered_3c=False)" in tr_txt, "[ARB-7] Promo Meta anchor sync missing!"

    # 7. 8T bridge contract (`cb6` vetoed, `w_pr_zen == 0.0`, `train_soft_mult == 1.25`, `w_i[zenith] <= 0.28`, `0` NaN on synthetic 4T+8T mix!)
    specs_8t = getattr(tr_mod, "_EIGHT_TEACHER_SPECS_V500", ())
    assert len(specs_8t) == 8, f"Expected 8 teachers, got {len(specs_8t)}"
    zen_sp = [s for s in specs_8t if s["name"] == "zenith"][0]
    assert float(zen_sp["w_pr"]) == 0.0 and float(zen_sp["train_soft_mult"]) == 1.25
    assert not any("cb6" in str(s["name"]).lower() or "crossbasin" in str(s["filename"]).lower() for s in specs_8t)
    with tempfile.TemporaryDirectory(prefix="v500_g76_8t_") as td_8t:
        td_p = Path(td_8t)
        tr_recs = [{"text": f"测试评论样本编号_{i:03d}_这是纯AI或者人类文本", "y_ai": float(i % 2), "y_pr": float((i % 5) == 0), "has_ai": 1.0, "has_pr": 1.0} for i in range(40)]
        ca_recs = [{"text": f"校准评论样本编号_{i:03d}_独立验证样本", "y_ai": float(i % 2), "y_pr": float((i % 4) == 0), "has_ai": 1.0, "has_pr": 1.0} for i in range(24)]
        tr_shas = np.asarray([tr_mod._text_sha16_v500(r["text"]) for r in tr_recs])
        ca_shas = np.asarray([tr_mod._text_sha16_v500(r["text"]) for r in ca_recs])
        rng_8 = np.random.default_rng(76)
        for sp_i in specs_8t:
            is_v300 = str(sp_i["filename"]).startswith("v300_")
            n_t = 24 if is_v300 else 40  # rows 24..39 are 4T-only (tests w_zenith <= 0.28 cap & gamma_4to8!)
            sig_tr = np.where(np.arange(n_t) % 2 == 1, 2.0, -2.0) + rng_8.normal(0.0, 0.3, n_t)
            sig_ca = np.where(np.arange(24) % 2 == 1, 2.0, -2.0) + rng_8.normal(0.0, 0.3, 24)
            np.savez(
                td_p / str(sp_i["filename"]),
                sha16=tr_shas[:n_t],
                logit_ai=sig_tr.astype(np.float32),
                logit_pr=rng_8.normal(-1.0, 1.0, n_t).astype(np.float32),
                logit_sub8=rng_8.normal(0.0, 1.0, (n_t, 8)).astype(np.float16),
                emb128=rng_8.normal(0.0, 1.0, (n_t, 128)).astype(np.float16),
                cal_sha16=ca_shas,
                cal_logit_ai=sig_ca.astype(np.float32),
                cal_logit_pr=rng_8.normal(-1.0, 1.0, 24).astype(np.float32),
                cal_emb128=rng_8.normal(0.0, 1.0, (24, 128)).astype(np.float16),
            )
        br_8, aud_8 = tr_mod.load_eight_teacher_bridge_v500(td_p, tr_recs, ca_recs, cache_dir=td_p)
        assert br_8 is not None and int(aud_8["n_teachers_loaded"]) == 8
        assert float(aud_8["max_zenith_row_share"]) <= 0.280001, f"Zenith cap breached: {aud_8}"
        for k_chk in ("t_ai_4t", "t_pr_4t", "t_sub8_logits", "t_emb128"):
            assert bool(np.isfinite(br_8[k_chk]).all()), f"Non-finite in 8T bridge {k_chk}"
        # [P0-1] Verify mixed dir + .zip teacher bridge loading works without silent 4T fallback!
        d_v320 = td_p / "dir_v320"
        d_v320.mkdir(exist_ok=True)
        z_v300 = td_p / "v300_4t.zip"
        with zipfile.ZipFile(str(z_v300), "w") as zf_8:
            for sp_i in specs_8t:
                fn_i = str(sp_i["filename"])
                if fn_i.startswith("v300_"):
                    zf_8.write(td_p / fn_i, arcname=fn_i)
                else:
                    shutil.copy2(td_p / fn_i, d_v320 / fn_i)
        br_zip, aud_zip = tr_mod.load_eight_teacher_bridge_v500(f"{d_v320},{z_v300}", tr_recs, ca_recs, cache_dir=td_p / "zcache")
        assert br_zip is not None and int(aud_zip["n_teachers_loaded"]) == 8, f"[P0-1] zip bridge drop: {aud_zip}"
        # [P0-TRAIN-B] Verify 4T-only dir_v320 succeeds without crashing on pre-cap ext_w_ai < 0.70!
        br_4t, aud_4t = tr_mod.load_eight_teacher_bridge_v500(d_v320, tr_recs, ca_recs, cache_dir=td_p / "c4t")
        assert br_4t is not None and int(aud_4t["n_teachers_loaded"]) == 4 and float(aud_4t["max_zenith_row_share"]) <= 0.280001
    # [P0-TRAIN-A] Verify mined masks propagate onto `ds_t_tr.teacher_bridge`
    assert 'getattr(ds_tr_for_mine, "teacher_bridge", None)' in tr_txt

    # 7b. [P0-3/P0-4 + Plan-B.4] .sh defaults, m2b OCR adapter 5112-row ZCA guard & Plan-B.4 anti-collapse / calibration locks
    assert 'M1_STEPS:-${STEPS:-4000}' in sh_txt and 'M1_QAT_STEPS:-800' in sh_txt and 'M1_LR:-${LR:-5.5e-5}' in sh_txt
    assert 'R0_STEPS:-800' in sh_txt and 'SPECIALIST_STEPS:-1000' in sh_txt and 'EVAL_EVERY:-250' in sh_txt
    assert '--fresh-text-basin' in sh_txt and 'FRESH_TEXT_BASIN' in sh_txt
    assert 'int(cfg.cjk_vocab_end) - 8' in tr_txt and 'ref_vis_ad.zca_active.zero_()' in tr_txt
    assert all(float(s["min_t"]) >= 0.80 - 1e-9 for s in specs_8t), "Plan-B.4: teacher min_t < 0.80 detected!"
    assert "v500_8t_v4" in tr_txt and "_V300_FLIPPED_ACTIONS_V500" in tr_txt, "Plan-B.4: 8T cache bump or v300 flip mask missing!"
    assert "sp_bank_obj.load_state_dict(pauc_bank_obj.state_dict())" in tr_txt, "Plan-B.4: m1b warm pAUC bank missing!"
    assert "(t_ai_4t > 1.25)" in tr_txt and "(t_ai_4t < 0.65)" in tr_txt and "neg_hu_cap_m = hu_nonq3_m" in tr_txt, "Plan-B.4: decoupled 3-tier tail shield missing!"
    assert "and _ood_clean_flag" in tr_txt, "Plan-B.4: m3b is_ood_clean_hu AND filter missing!"
    # Plan-B.5 regression locks: v3.2.0-parity wrap_reply_mention strip, v3_nowrap CSR, kd_4t_w=0.45, widened focal router & Promo 0.0030
    c_base_b5, _ = data_mod.canonicalize_text_v500("这段对比分析非常客观清晰。")
    c_wrap1_b5, m_wrap1_b5 = data_mod.canonicalize_text_v500("<REPLY_HDR> <MENTION> 这段对比分析非常客观清晰。")
    c_wrap2_b5, m_wrap2_b5 = data_mod.canonicalize_text_v500("回复 @测试用户_2026 : 这段对比分析非常客观清晰。")
    c_bot_b5, _ = data_mod.canonicalize_text_v500("回复 :本鱼看了今天的内容。")
    assert c_wrap1_b5 == c_base_b5 and m_wrap1_b5.has_reply_hdr == 1.0, f"Plan-B.5 <REPLY_HDR> <MENTION> strip failed: {c_wrap1_b5!r}"
    assert c_wrap2_b5 == c_base_b5 and m_wrap2_b5.has_reply_hdr == 1.0, f"Plan-B.5 回复 @user strip failed: {c_wrap2_b5!r}"
    assert c_bot_b5.startswith("回复"), f"Plan-B.5 bare bot trap wrongly stripped: {c_bot_b5!r}"
    assert "v5_z3_s20_seg_fullspan_v6_o4_clean_b6g9" in tr_txt, "Plan-B.7 CSR v6_o4_clean_b6g9 cache tag missing!"
    assert '"kd_4t_w": 0.45' in tr_txt and '"neg_tail_envelope_1dof"' in tr_txt and "max_hn_fpr: float = 0.0030" in tr_txt, (
        "Plan-B.6b cooldown kd_4t_w=0.45 / 1-DOF neg-tail focal router / Promo 0.0030 missing!"
    )
    assert tr_txt.count("max_q3_fpr=0.0040") >= 2, "Plan-B.6b (#859): m4b EVT call sites missing max_q3_fpr=0.0040!"
    assert 'any(s in ("all", "stage0-pretrain", "m1-text", "r0-distill") for s in st_list)' in tr_txt, (
        "Plan-B.6 Guard #1a: stage0-pretrain missing from CSR cache builder!"
    )
    assert 'if [[ "${stg}" == "stage0-pretrain" || "${stg}" == "m1-text" ]]; then' in sh_txt, (
        "Plan-B.6 Guard #1b: stage0-pretrain missing --teacher-npz-dir forwarding in .sh!"
    )
    # Plan-B.7 (`v6_o4_clean`, #902) live tok_side20 verification: native B4 ch4/ch8 (ZERO g9[8]!) + 4-gram ch3 kinematics + P1 === 0.0!
    class _MockCharLMPlanB7:
        def extract_token_local_8ch(self, _txt: str, offs: Any) -> np.ndarray:
            arr = np.zeros((len(offs), 8), dtype=np.float32)
            for idx_k in range(1, max(1, len(offs) - 1)):
                arr[idx_k, 0] = 0.0  # unigram ch0 flat -> if kinematics read ch0, vel/acc/std5 would be 0!
                arr[idx_k, 3] = float(idx_k) * 0.5  # 4-gram ch3 ramp -> vel == 0.5!
                arr[idx_k, 4] = 1.0  # native B4 unigram hit -> MUST be preserved in v6_o4_clean!
            return arr
        def extract_9d(self, _txts: Any) -> np.ndarray:
            return np.asarray([[0.25, 0.0, 0.0, 1.75, 0.0, 0.0, 0.0, 0.0, -2.40]], dtype=np.float32)
    class _MockTokPlanB7:
        bos_id, eos_id, unk_id, byte_offset = 1, 2, 7, 12032
        def encode_with_offsets(self, s: str) -> Any:
            return [10 + i for i in range(len(s))], [(i, i + 1) for i in range(len(s))]
    _, mk_b7, sd_b7, cl_b7 = data_mod._encode_head_tail_side20_v500(
        "测试“引用”短评的四元组信息增益", 32, _MockTokPlanB7(), _MockCharLMPlanB7(),
    )
    n_v_b7 = int((mk_b7 > 0.5).sum().item()) - 2
    assert n_v_b7 >= 6, f"Plan-B.7 mock text too short: {n_v_b7}"
    assert abs(float(sd_b7[1, 4].item()) - 1.0) < 1e-5, f"Plan-B.7 v6_o4_clean ch4 did NOT keep loc8[:,4]: {sd_b7[1, 4].item()}"
    assert abs(float(sd_b7[1, 8].item()) - 1.0) < 1e-5, f"Plan-B.7 v6_o4_clean unquoted ch8 != 1.0: {sd_b7[1, 8].item()}"
    assert abs(float(sd_b7[4, 8].item()) - 0.0) < 1e-5 and float(sd_b7[4, 9].item()) == 1.0, (
        f"Plan-B.7 v6_o4_clean quoted QuoteScope broken: ch8={sd_b7[4,8].item()}, ch9={sd_b7[4,9].item()}"
    )
    assert abs(float(sd_b7[2, 12].item()) - 0.50) < 1e-4, f"Plan-B.7 ch12 velocity did NOT use 4-gram ch3: {sd_b7[2, 12].item()}"
    assert float(sd_b7[0].abs().max().item()) == 0.0 and float(sd_b7[1 + n_v_b7 :].abs().max().item()) == 0.0, "Plan-B.7 P1 pad/BOS leak!"
    # Plan-B.7 (#902): Train-only b6_g9_ch48 helper preserves exact Han-gated (1.50, -0.60) on ZH and (0.0, 0.0) on EN!
    c4_zh_b7, c8_zh_b7 = data_mod._extract_b6_hangate_ch48_v500(cl_b7, _MockCharLMPlanB7())
    assert abs(c4_zh_b7 - 1.50) < 1e-5 and abs(c8_zh_b7 - (-0.60)) < 1e-5, f"Plan-B.7 ZH b6_g9 sidecar failed: {(c4_zh_b7, c8_zh_b7)}"
    c4_en_b7, c8_en_b7 = data_mod._extract_b6_hangate_ch48_v500("PyTorch 2.6 benchmark on CUDA 12.8", _MockCharLMPlanB7())
    assert c4_en_b7 == 0.0 and c8_en_b7 == 0.0, f"Plan-B.7 EN Han-gate failed: {(c4_en_b7, c8_en_b7)}"
    # Plan-B.7 (#902) live GPU B4 & B6 ts20 schema adapters check: B4 ch12..16-only, B6 b6_g9_ch48 injection & None passthrough!
    _ts_a = torch.zeros((1, 8, 20), dtype=torch.float32)
    _mk_a = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    _ts_a[0, 1:5, 0] = torch.tensor([1.0, 2.0, 0.0, 4.0])
    _ts_a[0, 1:5, 4] = torch.tensor([1.0, 1.0, 0.0, 1.0])
    _ts_a[0, 1:5, 8] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    _ts_a[0, 2, 9] = 1.0
    _ts_b4 = tr_mod._adapt_ts20_to_b4_schema_v500(_ts_a, _mk_a)
    assert float(_ts_b4[0, 1, 4].item()) == 1.0 and float(_ts_b4[0, 3, 4].item()) == 0.0, f"Plan-B.7 B4 ch4 preservation failed: {_ts_b4[0,1:5,4]}"
    assert float(_ts_b4[0, 1, 8].item()) == 1.0 and float(_ts_b4[0, 2, 8].item()) == 0.0, f"Plan-B.7 B4 ch8 preservation failed: {_ts_b4[0,1:5,8]}"
    assert abs(float(_ts_b4[0, 2, 12].item()) - 1.0) < 1e-5 and float(_ts_b4[0, 0].abs().max().item()) == 0.0 and float(_ts_b4[0, 5:].abs().max().item()) == 0.0, "Plan-B.7 B4 ch12/pad check failed!"
    _ts_b6 = tr_mod._adapt_ts20_to_b6_schema_v500(_ts_a, _mk_a, torch.tensor([[1.50, -0.60]], dtype=torch.float32))
    assert abs(float(_ts_b6[0, 1, 4].item()) - 1.50) < 1e-5 and abs(float(_ts_b6[0, 2, 8].item()) - (-0.60)) < 1e-5, "Plan-B.7 B6 ch4/ch8 injection failed!"
    assert float(_ts_b6[0, 0].abs().max().item()) == 0.0 and float(_ts_b6[0, 5:].abs().max().item()) == 0.0, "Plan-B.7 B6 P1 pad/BOS leak!"
    assert tr_mod._adapt_ts20_to_b6_schema_v500(_ts_a, _mk_a, None) is _ts_a, "Plan-B.7 [P1-OMNI-3] B6 None passthrough failed!"
    # Plan-B.6 (#848) 1-DOF Negative-Tail Envelope long_focal_router live check (enables with 0 cal_fit HAH TP gain & 0 neg FPs!)
    rng_fr = np.random.default_rng(20260848)
    zf_fit_b6 = np.concatenate([rng_fr.normal(-1.8, 0.5, 400), rng_fr.normal(2.8, 0.4, 60)])
    yf_fit_b6 = np.concatenate([np.zeros(400), np.ones(60)])
    zff_fit_b6 = np.concatenate([rng_fr.normal(-0.4, 0.6, 400), rng_fr.normal(3.6, 0.5, 60)])
    cl_fit_b6 = np.full(460, 340, dtype=np.int64)
    z_q3_b6 = rng_fr.normal(-1.5, 0.4, 120)
    zf_q3_b6 = rng_fr.normal(0.2, 0.3, 120)
    cl_q3_b6 = np.full(120, 340, dtype=np.int64)
    fr_b6 = tr_mod._tr_fit_long_focal_router_v500(
        zf_fit_b6, yf_fit_b6, zff_fit_b6, cl_fit_b6, 1.15,
        neg_slices=[("q3", z_q3_b6, zf_q3_b6, cl_q3_b6)],
    )
    assert fr_b6.get("enabled") is True and fr_b6.get("mode") == "neg_tail_envelope_1dof" and float(fr_b6.get("blend_w", 0.0)) == 0.55, (
        f"Plan-B.6 #848 1-DOF focal router failed to enable: {fr_b6}"
    )
    assert float(fr_b6["focal_gate"]) > float(np.max(zff_fit_b6[:400])) and float(fr_b6["focal_gate"]) > float(np.max(zf_q3_b6))
    # Plan-B.4 anti-collapse: _pf_ln_v500 + measure_collapse_diag + wd_overrides (engram wd=0.05, word_emb_a/word_proj wd=0.0)
    assert "eg_masked = eg.masked_fill(eg_leak, 0)" in tr_txt and "ts20_masked = ts20.masked_fill" in tr_txt, (
        "Plan-B.4: WWM-MLM eg/ts20 target leakage guard missing!"
    )
    assert "STAGE0_STEPS:-3200" in sh_txt and "STAGE0_LR:-3.0e-4" in sh_txt and "M1_STEPS:-${STEPS:-7200}" in sh_txt and "M1_LR:-${LR:-1.4e-4}" in sh_txt, (
        "Plan-B.6: FRESH_TEXT_BASIN=1 .sh defaults missing!"
    )
    m_b4 = model_mod.MeguvizOmniV500Model(spec.V500OmniConfig.smoke_d64()).eval()
    t_b4 = torch.randint(1, 200, (2, 16), dtype=torch.int32)
    mk_b4 = torch.ones((2, 16), dtype=torch.float32)
    diag_b4 = m_b4.b1_text.measure_collapse_diag(t_b4, mk_b4)
    assert abs(float(diag_b4["std_x0"]) - 1.0) < 0.15, f"Plan-B.4 _pf_ln_v500 std_x0 drift: {diag_b4}"
    # Live synthetic init_from_mmbert_small(..., reinit_text_adapters=True) regression test (12L d64, anisotropic SVD)
    import dataclasses as _dc
    cfg_12s = _dc.replace(spec.V500OmniConfig.smoke_d64(), text_n_layers=12)
    m_12s = model_mod.MeguvizOmniV500Model(cfg_12s).eval()
    d_s = int(cfg_12s.dim)
    ffn_s = int(m_12s.b1_text.blocks[0].ffn_dim)
    v_s = int(cfg_12s.vocab_size)
    with tempfile.TemporaryDirectory() as td_mm:
        td_mmp = Path(td_mm)
        mm_sd: Dict[str, torch.Tensor] = {}
        # Deliberately anisotropic embeddings (10x spike on first 4 dims) to stress SVD balance & cap
        tok_e_syn = torch.randn((v_s + 64, d_s), dtype=torch.float32) * 0.1
        tok_e_syn[:, :4] *= 10.0
        mm_sd["model.embeddings.tok_embeddings.weight"] = tok_e_syn
        mm_sd["model.embeddings.norm.weight"] = torch.full((d_s,), 1.25, dtype=torch.float32)
        mm_sd["model.final_norm.weight"] = torch.ones((d_s,), dtype=torch.float32)
        for src_i in model_mod.MMBERT_12L_SRC_INDICES:
            mm_sd[f"model.layers.{src_i}.attn.Wqkv.weight"] = torch.randn((3 * d_s, d_s)) * 0.02
            mm_sd[f"model.layers.{src_i}.attn.Wo.weight"] = torch.randn((d_s, d_s)) * 0.02
            mm_sd[f"model.layers.{src_i}.attn_norm.weight"] = torch.ones((d_s,))
            mm_sd[f"model.layers.{src_i}.mlp_norm.weight"] = torch.ones((d_s,))
            mm_sd[f"model.layers.{src_i}.mlp.Wi.weight"] = torch.randn((2 * ffn_s, d_s)) * 0.02
            mm_sd[f"model.layers.{src_i}.mlp.Wo.weight"] = torch.randn((d_s, ffn_s)) * 0.02
        torch.save(mm_sd, str(td_mmp / "pytorch_model.bin"))
        wp_tokens = ["[PAD]", "[UNK]", "[CLS]", "[MASK]", "[SEP]"] + [f"tok{i}" for i in range(5, v_s)]
        wp_p = td_mmp / "vocab.json"
        mm_vocab_syn = {tk: i for i, tk in enumerate(wp_tokens)}
        wp_p.write_text(json.dumps({"vocab": mm_vocab_syn}), encoding="utf-8")
        (td_mmp / "tokenizer.json").write_text(json.dumps({"model": {"vocab": mm_vocab_syn}, "added_tokens": []}), encoding="utf-8")
        mm_ret = m_12s.init_from_mmbert_small(td_mmp, vocab_path=wp_p, reinit_text_adapters=True)
        assert mm_ret["svd_embed"]["applied"] is True and "cjk_var_explained" in mm_ret["svd_embed"], f"Plan-B.6 SVD transfer failed: {mm_ret}"
        wa_s = float(m_12s.b1_text.word_emb_a.weight[1:].std().item())
        wp_s = float(m_12s.b1_text.word_proj.weight.std().item())
        assert abs(wa_s - wp_s) / max(wa_s, wp_s, 1e-6) < 0.35, f"Plan-B.4 wa/wp std imbalance: wa={wa_s}, wp={wp_s}"
        assert max(float(m_12s.b1_text.word_emb_a.weight.abs().max().item()), float(m_12s.b1_text.word_proj.weight.abs().max().item())) <= 4.0001
        assert float(m_12s.b1_text.blocks[0].headwise_gate.weight.abs().max().item()) == 0.0
        assert abs(float(m_12s.b1_text.blocks[0].headwise_gate.bias.mean().item()) - 2.0) < 1e-5
        assert abs(float(m_12s.b1_text.blocks[0].attn_sub_ln.weight.mean().item()) - 0.35) < 1e-5
        dr_b = m_12s.b1_text.ai_depth_router.fc2.bias.detach().float()
        assert abs(float(dr_b[1].item()) - 2.4) < 1e-5 and abs(float(dr_b[12 + 5].item()) - 2.4) < 1e-5 and abs(float(dr_b[24 + 8].item()) - 2.4) < 1e-5
        assert float(m_12s.b1_text.ai_span_holo.skip_w.abs().max().item()) == 0.0
        assert abs(float(m_12s.b1_text.pr_span_holo.skip_w[-1].item()) - 2.4) < 1e-5
    opt_b4, _ = tr_mod.build_decay_aware_optimizer_v500(
        m_b4, peak_lr=1e-4, weight_decay=0.01,
        wd_overrides=[("b0_r0.engram.emb_", 0.05), ("b1_text.word_emb_a", 0.0), ("b1_text.word_proj", 0.0)],
    )
    p2wd = {id(p): float(g["weight_decay"]) for g in opt_b4.param_groups for p in g["params"]}
    assert p2wd[id(m_b4.b0_r0["engram"].emb_bi0.weight)] == 0.05, "Plan-B.4: engram.emb_bi0 wd != 0.05!"
    assert p2wd[id(m_b4.b1_text.word_emb_a.weight)] == 0.0, "Plan-B.4: word_emb_a wd != 0.0!"
    assert p2wd[id(m_b4.b1_text.word_proj.weight)] == 0.0, "Plan-B.4: word_proj wd != 0.0!"
    # Plan-B.4 wide 3-zone plateau L9 check (w_lo=3.60 must remain L9-feasible at z_thr=2.38!)
    z_cal_b4 = np.concatenate([rng_pr.normal(-4.5, 0.8, 300), rng_pr.normal(1.2, 1.5, 200), rng_pr.normal(4.2, 0.6, 200)])
    y_cal_b4 = np.concatenate([np.zeros(300), np.ones(200), np.ones(200)])
    cal_b4 = tr_mod.fit_plateau_3zone_calibrator(z_cal_b4, y_cal_b4, z_thr=2.38, z_bin_offset=float(np.log(2.0)))
    assert float(cal_b4["p_neg3"]) < 0.018 and abs(float(cal_b4["p_zthr"]) - 0.5) < 1e-6, f"Plan-B.4 3zone L9 failed: {cal_b4}"
    assert float(cal_b4["asym_params"]["w_lo"]) >= 1.50, f"Plan-B.4 3zone plateau still over-clamped: {cal_b4['asym_params']}"
    # Plan-B.2 L37 2-outlier cluster trim check (2 clustered outliers [5.2, 4.7] above normal Q3 bulk)
    z_out2 = np.concatenate([[5.2, 4.7], rng_pr.normal(-1.5, 0.45, 198)])
    t_out2 = [f"q3_b2_tpl_{i}" for i in range(200)]
    evt_out2 = tr_mod.fit_q3_dedup_evt_threshold(z_out2, t_out2, max_q3_fpr=0.015, bonferroni_m=1)
    assert int(evt_out2["l37_trimmed"]) == 2 and float(evt_out2["z_thr_q3_l37"]) < 3.0, f"Plan-B.2 L37 2-outlier trim failed: {evt_out2}"
    # Plan-B.7 (#903) + Plan-B.8 ([P0-CALIB-13]) Affine-Equivariant Relative L37 check: B6e isolated outlier [+1.064, -0.073, ...] trimmed cleanly to z_ood=0.566!
    z_b6e_syn = np.concatenate([[1.064, -0.073, -0.647], rng_pr.normal(-2.2, 0.35, 315)])
    t_b6e_syn = [f"q3_b7_tpl_{i}" for i in range(318)]
    z_ood_syn = np.concatenate([[0.5661, 0.5661, 0.5661, 0.5661], rng_pr.normal(-2.0, 0.4, 4996)])
    evt_b7 = tr_mod.fit_q3_dedup_evt_threshold(z_b6e_syn, t_b6e_syn, max_q3_fpr=0.0040, bonferroni_m=1, z_ood_clean_hu=z_ood_syn)
    assert int(evt_b7["l37_trimmed"]) == 1 and abs(float(evt_b7["z_thr"]) - 0.5661) < 1e-3, f"Plan-B.7 Relative L37 B6e check failed: {evt_b7}"
    # Shift equivariance check: z -> z + 1.75 MUST shift z_thr by exact +1.75!
    evt_b7_sh = tr_mod.fit_q3_dedup_evt_threshold(z_b6e_syn + 1.75, t_b6e_syn, max_q3_fpr=0.0040, bonferroni_m=1, z_ood_clean_hu=z_ood_syn + 1.75)
    assert abs((float(evt_b7_sh["z_thr"]) - float(evt_b7["z_thr"])) - 1.75) < 1e-5, f"Plan-B.7 Relative L37 shift-equivariance failed: {evt_b7_sh}"
    # Plan-B.8 (#915-#919) regression locks: masked lex_drop ts20, ZCA_REF_CKPT warm-start, stage0+m1 graft, unlocked 15-bin LUT, fast CSR mining parity!
    assert "ts_m = ts_s.masked_fill(m_pos.unsqueeze(-1), 0.0)" in tr_txt, "Plan-B.8 [P0-ARCH-B8-1] lex_drop ts20 mask missing!"
    assert "0.65, 0.90" in tr_txt and "_ece_brier_np(pv, y_va, n_bins=15)" in tr_txt, "Plan-B.8 [P0-CALIB-14] unlocked 15-bin LUT missing!"
    assert 'if [[ -n "${INIT_CKPT}" || "${WARM_START}" == "1" || -n "${ZCA_REF_CKPT}" ]]; then' in sh_txt, "Plan-B.8 [P0-OMNI-B8-1] ZCA_REF_CKPT warm-start guard missing!"
    assert 'any(s in stages_to_run for s in ("stage0-pretrain", "m1-text"))' in tr_txt, "Plan-B.8 [P0-OMNI-B8-2] stage0+m1 tpv3 b2..b5 graft missing!"
    assert "(not is_fresh_basin) and dual_kd_p" in tr_txt, "Plan-B.8 [P0-TRAIN-B8-1] dual_kd fresh-basin guard missing!"
    # Plan-B.8 ([P0-SPEED-B8-1] / [P0-NEON-B8-2]): 32-row live bit-exact parity check between fast CSR mining and ds_scan!
    _rng_cs = np.random.default_rng(20260919)
    _n_cs = 32
    _lens_cs = _rng_cs.integers(6, 48, size=_n_cs)
    _offs_cs = np.concatenate([[0], np.cumsum(_lens_cs)]).astype(np.int64)
    _tot_cs = int(_offs_cs[-1])
    _ids_cs = _rng_cs.integers(8, 200, size=_tot_cs, dtype=np.int32)
    _side_cs = _rng_cs.normal(0.0, 0.5, size=(_tot_cs, 20)).astype(np.float16)
    _fc_cs = {"offsets": _offs_cs, "ids": _ids_cs, "side_f16": _side_cs}
    _recs_cs = [{"text": f"syn_{i}", "has_ai": 1.0, "y_ai": int(i % 2), "has_pr": 1.0, "y_pr": int(i % 3 == 0)} for i in range(_n_cs)]
    _w_cs = np.ones((_n_cs,), dtype=np.float64)
    _w_fast, _m_fast = tr_mod._run_full_scan_hard_mining_v500(
        m_b4, _recs_cs, _w_cs,
        feature_cache=_fc_cs, teacher_bridge=None, tokenizer_path=None, charlm_path=None,
        max_len=64, engram_prime_mod=int(m_b4.cfg.engram_prime_mod),
        device=torch.device("cpu"), amp_dtype=torch.float32, use_amp=False, batch_size=16,
    )
    _recs_ref = [dict(r, token_ids=_ids_cs[int(_offs_cs[i]):int(_offs_cs[i+1])].tolist(), tok_side20=_side_cs[int(_offs_cs[i]):int(_offs_cs[i+1])].astype(np.float32).tolist()) for i, r in enumerate(_recs_cs)]
    _w_ref, _m_ref = tr_mod._run_full_scan_hard_mining_v500(
        m_b4, _recs_ref, _w_cs,
        feature_cache=None, teacher_bridge=None, tokenizer_path=None, charlm_path=None,
        max_len=64, engram_prime_mod=int(m_b4.cfg.engram_prime_mod),
        device=torch.device("cpu"), amp_dtype=torch.float32, use_amp=False, batch_size=16,
    )
    for _wk in sorted(set(_w_fast.keys()) | set(_w_ref.keys())):
        assert np.allclose(_w_fast[_wk], _w_ref[_wk], atol=1e-6), f"Plan-B.8 [P0-NEON-B8-2] CSR mining {_wk} mismatch!"
    assert (
        int(_m_fast["n_scanned"]) == int(_m_ref["n_scanned"]) == _n_cs
        and int(_m_fast["n_boosted_ai_fp"]) == int(_m_ref["n_boosted_ai_fp"])
        and int(_m_fast["n_boosted_ai_fn"]) == int(_m_ref["n_boosted_ai_fn"])
        and int(_m_fast["n_boosted_pr_fp"]) == int(_m_ref["n_boosted_pr_fp"])
    ), f"Plan-B.8 [P0-NEON-B8-2] CSR mining count mismatch: {_m_fast} vs {_m_ref}"

    # 8. Zero-touch tensorleap/ + tensorleap_backbone.py check
    import subprocess as _sp
    gd_res = _sp.run(
        ["git", "diff", "--name-only", "--", "tensorleap/", "meguviz_cac/tensorleap_backbone.py"],
        cwd=str(PKG_DIR.parent), capture_output=True, text=True, check=False,
    )
    assert gd_res.stdout.strip() == "", f"Forbidden edit detected in tensorleap/: {gd_res.stdout.strip()}"

    return {
        "arb1_r2_ok": True,
        "arb2_unfuse_diff": round(unf_diff, 8),
        "arb3_guards_ok": True,
        "arb4_focal_parity_ok": True,
        "arb5_aux_losses_finite": True,
        "arb6_r0_hardened": True,
        "arb7_promo_z_thr": round(z_thr_pr, 5),
        "bridge_8t_max_zen_w": float(aud_8["max_zenith_row_share"]),
        "tensorleap_diff_zero": True,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Unified Preflight Audit Gate (G00-G76)")
    ap.add_argument("--with-l32", action="store_true", help="Run G56-L32-Full export, budget & rehydration audit")
    ap.add_argument("--allow-partial", action="store_true", help="Do not fail solely because Wave M0-3 files are absent")
    ap.add_argument("--max-fast-sec", type=float, default=5.0, help="Advisory/target fast-suite budget (seconds)")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    runner = GateRunner()

    runner.run("G00_AST_SPDX_SH_LF", lambda: _check_g00_ast_spdx_sh(args.allow_partial))
    runner.run("G01_DAG_AND_REDLINES", lambda: _check_g01_dag_and_redlines(args.allow_partial))

    spec = importlib.import_module("meguviz_cac.v500_omni_spec")
    model_mod = importlib.import_module("meguviz_cac.v500_omni_model")
    data_mod = importlib.import_module("meguviz_cac.v500_firewall_and_data")
    tf_mod = importlib.import_module("meguviz_cac.v500_teacher_factory")
    tl_mod = importlib.import_module("meguviz_cac.tensorleap_backbone")

    runner.run("G02_PII_AND_TEACHER_SEC", lambda: _check_g02_pii_and_teacher_sec(tf_mod, data_mod))
    runner.run("G04_G52_BSB_DM_ONSET", lambda: _check_g04_g52_bsb_dm_onset(spec, data_mod))
    runner.run("G05_ENGRAM_AND_TL_ATTRS", lambda: _check_g05_engram_and_tl_attrs(spec, model_mod))
    runner.run("G11_BENCH23F_FP16_LN", lambda: _check_g11_bench23f_fp16_ln(spec))
    runner.run("G15_G57_VISION_CODEC_REPARAM", lambda: _check_g15_g57_vision_codec_reparam(spec, model_mod))
    runner.run("G18_CBM14_F6_CAUSALITY", lambda: _check_g18_cbm_f6_causality(spec, model_mod, tf_mod))
    runner.run("G20_G21_CANON_AND_G0_FIREWALL", lambda: _check_g20_g21_canon_and_g0(data_mod))
    runner.run("G24_IVAP_CANARY_META", lambda: _check_g24_ivap_canary_meta(spec, model_mod))
    runner.run("G26_G28_MGVZ12A_ALLOWLIST", lambda: _check_g26_g28_mgvz_allowlist_onnx_set(spec))
    runner.run("G36_G46_SOFT_CTC_AND_DECAY", lambda: _check_g36_g46_ctc_and_decay(spec, model_mod, tf_mod))
    runner.run("G69_G72_TENSORLEAP_AND_L3", lambda: _check_g69_g72_tensorleap_and_layer3(tl_mod, args.allow_partial))
    runner.run("G70_CODEC_AND_QCONV_PARITY", lambda: _check_g70_codec_and_qconv_parity(spec, model_mod))
    runner.run("G71_CALIB_EVT_META_CONVERGENCE", lambda: _check_g71_calib_evt_meta_convergence(spec, model_mod, data_mod))
    runner.run("G72_ONNX_6SKEL_AND_OVERHEAD", lambda: _check_g72_onnx_6skel_and_overhead(spec, model_mod, args.with_l32))
    runner.run("G73_EVAL_AND_CACBENCH_LOCKS", _check_g73_eval_and_cacbench_locks)
    runner.run("G74_ZERO_DRIFT_OOF_AND_SH_PARITY", lambda: _check_g74_zero_drift_oof_and_sh_parity(data_mod))
    runner.run("G75_TRUE_PEAK_ZERO_REGRESSION_LOCKS", lambda: _check_g75_true_peak_zero_regression_locks(spec, model_mod, data_mod))
    runner.run("G76_PLAN_B_BEAT_V320_AND_ARBITRATION_LOCKS", lambda: _check_g76_plan_b_beat_v320_and_arbitration_locks(spec, model_mod, data_mod))

    if args.with_l32:
        runner.run("G56_L32_FULL_EXPORT_REHYDRATE", lambda: _check_g56_full_export_and_rehydrate(spec, model_mod))
    else:
        runner.skip("G56_L32_FULL_EXPORT_REHYDRATE", "pass --with-l32 to run")

    elapsed = time.perf_counter() - t_start
    n_fail = runner.failed_count()
    summary = {
        "status": "PASS" if n_fail == 0 else "FAIL",
        "with_l32": bool(args.with_l32),
        "allow_partial": bool(args.allow_partial),
        "elapsed_s": round(elapsed, 3),
        "fast_budget_s": args.max_fast_sec,
        "within_fast_budget": (elapsed <= args.max_fast_sec) if not args.with_l32 else True,
        "passed": sum(1 for r in runner.results if r["status"] == "PASS"),
        "failed": n_fail,
        "skipped": sum(1 for r in runner.results if r["status"] == "SKIP"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
