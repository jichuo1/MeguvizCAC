---
name: meguviz-training-preflight
description: >-
  Runbook for preparing, auditing, packaging, and launching MeguvizCAC training,
  teacher-bridge, calibration, Soup/LARDO, and Meta-fusion waves without GPU rework.
  Use whenever drafting a new version/wave plan, modifying training/calibration/export
  code, or preparing remote Colab / CompShare multi-GPU runs in MeguvizModel.
---

# MeguvizCAC Training Preflight & Zero-Rework Runbook

## 1. Pre-Plan Fact Audit (Before Writing Any Plan)
1. Read `docs/training-preflight-manual.md` in full and walk through Chapters 9–11 (Q1–Q18 & L1–L24).
2. Verify all architectural assumptions directly via `read_file` (e.g., `ARCH_PRESETS_V230`, `v230_onnx_engine.py`, `train_v230_bridge.py`, `meguviz_native/src/lib.rs`) — never assume `max_len`, LoRA support, or parameter names from memory.
3. Audit exact training and calibration slice counts (`v230_master_train.jsonl.gz` and `v230_cal_vidguard.jsonl.gz` ONLY — never touch `cac-bench-v1/`) to verify slice sizes before adding sampling weights or routing parameters. Never multi-parameter-tune on calibration slices with `< 50` positives.
4. For any teacher `>= 3B`, calculate exact VRAM (confirm `peft` LoRA if full-param exceeds GPU VRAM) and realistic wall-clock time before scheduling.

## 2. Code & Guardrail Invariants to Verify Before Packaging
- **Reparam & State-Dict Lifecycle**: `_load_from_state_dict` inspects incoming `state_dict[prefix + ...]` directly (PyTorch loads parent before child modules). Warm-start explicitly logs `preserved_*=True` and whitelists `missing_keys`.
- **Multi-Stage Consistency**: Every CLI loss weight (`--promo-w`, LR ratios, `L2-SP` incl. `tok_side + engram`) propagates consistently across `Stage 2b`, `Stage 2c`, and `Stage 3a QAT`. Online hard-mining sets `--min-save-step` so `step=0` never blocks saving a mined checkpoint; linear Soup is strictly restricted to same-basin checkpoints.
- **No Dead Gradients / Silent Fallbacks**: E1 augmentations keep `>= 85–90%` post-canonicalization non-identity rate; grid searches (LARDO / Calibrator / Meta) have explicit safe identity/budget fallbacks and compute final metrics directly by forward-passing the exported artifact.
- **Backend & FFI Parity**: Any router/post-processing enabled in ONNX (`long_focal_router`, etc.) is mirrored identically in CUDA eval, uses smooth boundary ramps to protect E1, and verifies UTF-8 char vs byte indexing on Chinese text.

## 3. Single-ZIP Packaging & Drive Transfer (Anti-Rate-Limit)
1. Run `ast.parse` on all modified `.py` files locally (zero torch compute).
2. Convert all `.sh` launcher scripts from `CRLF` to `LF`.
3. Bundle ALL `.py` patches, `preflight_audit_*.py`, and `.sh` launchers into ONE patch ZIP so Google Drive updates consume only **1 single `gdrive mutate update` call** (avoiding `403 rateLimitExceeded`). Space multi-file downloads by `>= 300ms`.

## 4. Remote Colab Execution & Shipping Verification
1. Every remote shell script MUST run in the **foreground** and begin with **Step 0**:
   - Assert `_meguviz_rs`, `onnxruntime`, and GPU status.
   - Execute `preflight_audit_*.py` (`100% PASS` required).
   - On new engines/pipelines, run a `10s` full-pipeline `--smoke-test` covering export + 16-row CUDA/ONNX check before formal training.
2. When building the final bootable ZIP, use an **explicit file allowlist** (including exact `*.skel.onnx` and Meta ONNX/JSON filenames), assert exact file count and `DEFLATE -9 <= 9.50 MiB`, and verify temp-dir extraction + `unpack_mgvz12_state_dict` finiteness + Meta `drift0 === 0.0`.

## 5. Multi-GPU, Large-MoE, DDP & v3.0.0 Shipping Invariants (L11–L24)
- **Preserve PostDeep-R0 & True Post-QAT Metrics**: Same-basin warm-start & Soup MUST consume `*_fp16_master.pt` (pure FP16 post-Stage3b pre-quant, NOT `*_fp16_preqat.pt`). QAT adoption gates MUST check persisted `post_qat_fit_sel` + `qat_adopted` (never pre-QAT shootout scores). Focal router tie-breaking MUST strictly keep the largest/safest margin unless `new_ai_tp` strictly increases.
- **Exact Bootable ZIP Overhead & Capacity Fill**: Keep `est_boot = mgvz_zip_mib + 0.325` (real 8-file overhead `~0.3125 MiB` + safety buffer) and 1:1 synced LARDO plans (including `Top5W8 / Top6W8`) between `train_v230_prism_hybrid.py` and `soup_and_lardo_v230.py`.
- **Race-Free Parallel Ship & Accurate Summaries**: Guard shared `/tmp/cacbench_ro` copies with existence check + atomic `.tmp.$$ -> mv`. Verify summary JSON keys against real `cacbench_*.json` (`passed_all_veto_gates`, `core_all_ai`, etc.) and `wait` parallel ship groups independently so 1 failing basin never discards a passing champion.
- **Transformers 5.x Offline Lock & Model-Specific Rules**: Triple-lock offline (`use_kernels=False`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, uninstall `kernels`). Use glob patterns for ModelScope `ignore_file_pattern`. Force `eager` attn for `Gemma2`, FP32+`eager`+slow-tok for `mDeBERTa-v3`, only filter CUDA LoRA leaves when `hf_device_map` is genuinely active, and for CPU-PLE MoEs (`Qwen4-35B-A3B`) build an explicit balanced layer `dmap` + CPU-materialize PLE + strip `accelerate` offload hook.
- **Safe DDP & Remote Ops**: Align DDP samplers to `world_size * grad_accum`, bind all head outputs with zero `ddp_anchor`, re-wrap DDP after Phase 1→2 unfreeze, shard OOF scoring `[rank::world_size]`, run a 20s DDP smoke with fallback before full training. Always normalize `CRLF->LF` via read-into-memory first (never simultaneous open-rb/open-wb truncation), never overwrite an actively executing `.sh` script, clean `/dev/shm` model caches right after merge, and **immediately stop rented GPU instances** once deliverables are downloaded and verified locally.
