---
description: MeguvizCAC project-wide engineering guardrails covering pre-plan preflight audits, zero-local-compute discipline, anti-leakage redlines, and release gates.
---

# MeguvizCAC Project Rules

## 1. Mandatory Pre-Plan Preflight Discipline
- Before drafting ANY training, post-training, teacher-bridge, calibration, quantization, or fusion plan, MUST read `docs/training-preflight-manual.md` and audit all 18 checklist items (`Q1–Q18`, incl. `L1–L24`) against the real codebase and dataset metadata (never rely on memory for `max_len`, codecs, slice counts, CACBench JSON keys, or LoRA/DDP support).
- Never waste GPU hours on repetitive micro-patchwork tweaks. Every formal training wave must deliver a substantive improvement and pass an automated `<5s` Pre-Flight Audit Gate plus a `10s` end-to-end `--smoke-test` BEFORE spending formal GPU time.
- When preparing or executing any training/release wave, activate the `meguviz-training-preflight` skill.

## 2. Compute & Hardware Acceleration Policy
- **Zero Heavy Local Compute**: Never run training, inference, full eval, recalibration, or Meta head fitting on the user's local CPU or GPU unless the user explicitly asks for a light local check. Keep local commands limited to code edits, `ast.parse`, light zip/metadata checks, and `gdrive` transfers.
- **Remote Cloud GPU Execution (Colab / CompShare)**: Run Colab jobs strictly in the **foreground** of notebook cells (never detached background processes that idle-disconnect); on rented GPU instances (e.g., CompShare 4×4090), use durable jobs, never overwrite an actively executing `.sh` script, clean `/dev/shm` caches right after each bridge merge, and **immediately stop the instance** once deliverables are downloaded and verified locally. Always verify and enable full acceleration: Rust `_meguviz_rs`, `TF32`, `SDPA` (except `Gemma2`/`mDeBERTa` which require `eager`), `FusedAdamW`, `AsyncRustPrefetch`, `GPU-EMA`, and high batch size (`bs=128` on A100/4090-48G).

## 3. Zero-Cheating & Zero-Leakage Redlines (Absolute Veto)
- Enforce strict `0/0/0` video-disjoint splits across training data, all teachers/bridges, `cal_fit`/`cal_cert`, Meta datasets, and `CACBench v1.0`.
- **Never** read, print, sample, or inspect raw comment texts from `cac-bench-v1/`.
- **Never** select checkpoints, Soup weights, LARDO codecs, calibration LUTs, or router thresholds on `CACBench v1.0` — strictly use `cal_fit` / `cal_cert`.
- **Never** modify frozen directories (`cac-bench-v1/`, frozen baseline releases). Always evaluate against a read-only copy (`/tmp/cacbench_ro`).

## 4. Immutable Shipping & Release Gates
- Real `DEFLATE -9` complete bootable ZIP MUST be `<= 9.50 MiB` (LARDO budget estimator MUST include real non-`.mgvz` overhead `+0.325 MiB` for 8-file Meta bundles), built from an explicit file allowlist (no loose wildcards) and verified by temp-dir unpack + full tensor finiteness check.
- `3/3` Release Veto Gates PASS on BOTH CUDA and ONNX; pure FP32 Opset-17 (`Forb={}`), `P1 < 1e-5`, `F6_u32_xor === 0`, and `Meta` zero-drift gates `=== 0.0` (verified directly on the exported ONNX model, never reused from search-loop variables). Same-basin derivation & Soup MUST use post-Stage3b `*_fp16_master.pt`, QAT gates MUST use true `post_qat_fit_sel`, and parallel `/tmp/cacbench_ro` copies MUST be atomic.
