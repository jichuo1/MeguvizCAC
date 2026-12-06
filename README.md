# MeguvizCAC

**MeguvizCAC** (Meguviz Comment AI Classifier) is a compact, zero-PII, edge-deployable Chinese Bilibili comment **AI-generation & Sponsored-Promo dual-task detector** designed for on-device ONNX Runtime execution (`<= 9.50 MiB` complete bootable package) and seamless integration with [Bilibili Innocent Lab (BIL)](https://github.com/jichuo1/Bilibili_Innocent_Lab).

---

## Latest Official Release: `v2.5.0-ApexPrism-Zenith`

> **Release Node**: [`v2.5.0`](https://github.com/jichuo1/MeguvizCAC/releases/tag/v2.5.0) — the first and flagship certified release of the `MeguvizCAC 2.x` generation.
>
> **Bootable Package**: `meguvizcac-v2.5.0-ApexPrism-Zenith-bootable-v12.zip` (`9,613,550 bytes` = **`9.17 / 9.50 MiB`** `DEFLATE -9`, explicit 8-file allowlist, pure FP32 Opset-17 ONNX, `SHA-256: 05e235fd1caf8bfa8f2c86e46fca75badb6c34f4c11a730be030374839a4007d`).

### Architecture Highlights (`prism_electra_hybrid_tok12_engram_r0seam_12l_256_v240`)
- **Hybrid Pretrained Backbone**: 12-layer `H=256` ELECTRA-initialized hybrid encoder (`max_len=512`), 4-layer depthwise short-conv adapters (`k=7`), `TokSide12` subword-boundary cues, `Engram` lexical memory, and `R0StarRepASP` character n-gram fastpath with Zero-FN dual-task SCRC/IUT early-exit routing.
- **SpanMIL & Strict F6 Orthogonal Isolation**: Multi-scale span convolution (`k=7, 15`), gated-attention MIL, damped Noisy-OR, and bit-exact orthogonal AI vs. Promo subspaces (`F6_u32_xor === 0`).
- **LARDO Multi-Codec Packing (`MGVZ12`)**: `eh_attnW8_u4` protects **100% of 12-layer Attention `Q/K/V/O`**, `word_emb_a`, `L0`, `L11`, and heads in `W8` while packing mid-layer FFNs in `U4` (`9.17 MiB` real `DEFLATE -9` complete bootable ZIP).
- **Plateau 3-Zone Calibration & `Meta-V2.3` Cohort Fusion**: Strictly monotonic human-tail-safe calibration (`p(-3) < 0.015`) that unlocks full-page `Meta-V2.3` cohort-raid fusion (`10.9 KiB` ONNX, zero PII, exact `0.0` masked zero-drift).
- **Zero-Leakage & Multi-Family Distillation**: Distilled from a strict `0/0/0` video-disjoint 28B multi-family OOF super-teacher array (`Gemma2-9B + Qwen3-8B + GLM4-9B` + encoder bridges) and certified on read-only `CACBench v1.0`.

---

## Certified Benchmarks (`CACBench v1.0`, Dual-Backend)

| Metric | CUDA Backend | ONNX Backend (FP32 Opset-17) | Release Gate |
|---|---:|---:|---|
| **`CACScore_v1`** | **`92.62`** | **`92.66`** (`ONNX >= CUDA`) | `>= 92.60` |
| **Release Veto Gates** | **PASS (`3/3`)** | **PASS (`3/3`)** | `3/3` PASS |
| `B1` Pre-LLM 500 FPR (`@0.50`) | `0 / 500` (`0.00%`) | **`0 / 500` (`0.00%`)** | `<= 0.20%` |
| `B3` OOD 10,000 FPR (`@0.50`) | `1 / 10,000` (`0.01%`) | **`0 / 10,000` (`0.00%`)** | `<= 0.05%` |
| `C-Q3` Human Promo AI FPR (`@0.50`) | `0 / 81` (`0.00%`) | **`0 / 81` (`0.00%`)** | `<= 1.00%` |
| `C-Q4` Brand Hard-Neg FPR (`@0.50`) | `0 / 107` (`0.00%`) | **`0 / 107` (`0.00%`)** | `0` FP |
| `D2` Clean Video Guard FPR (`@0.50`) | `0 / 4,495` (`0.00%`) | **`0 / 4,495` (`0.00%`)** | `0` FP |
| Core `ROC-AUC` / `PR-AUC` | `0.98048` / `0.98475` | `0.98044` / `0.98469` | — |
| Core `R@1% FPR` / `ECE` / `Brier` | `89.17%` / `0.1185` / `0.0833` | `89.32%` / `0.1189` / `0.0836` | — |
| `A1` Stealth AI / `A2` Persona Leak `R@1%` | `90.56%` / `99.30%` | `90.56%` / `99.30%` | — |
| `A3` Long Hybrid `R@1%` / `ROC-AUC` | `76.88%` / `0.9793` | `77.50%` / `0.9789` | — |
| `PromoBench v2` Promo `PR-AUC` | `0.9838` | `0.9835` | — |
| `Dim D` Full-Page Text `ROC` / `R@1%` | `0.9685` / `85.79%` | `0.9685` / `85.79%` | — |
| `E1` Perturbation Stability / Flip Rate | `0.9910` / `0.95%` | **`0.9911` / `0.95%`** | — |
| Compute (64-token, 2×MACs) / Latency | `1370.6 MFLOPs` / `0.31 ms` | `1370.6 MFLOPs` / `4.24 ms` | — |

### `Meta-V2.3` Whole-Page Cohort Fusion (Unseen OOD Videos, `n = 12,125`)
- **Status**: Unlocked (`fallback_zero_used = False`, `Forb = 0`, `ORT vs PyTorch max diff = 4.77e-7`, `drift0 = (0.0, 0.0, 0.0)`).
- **OOD Gains**: `ROC-AUC 0.9450 -> 0.9907 (+0.0457)`, `PR-AUC 0.7552 -> 0.8424 (+0.0872)`, `Recall@95%P 53.21% -> 69.87%`, `Recall@98%P 44.87% -> 66.67% (+21.80%)`, `sh24_pr 0.6981 -> 0.8282`.
- **Clean-Section Guard (`11,461` pure human rows)**: `fp50 = 1 -> 1`, `fp15 = 55 -> 19` (`-65%` low-score false alerts).

---

## Bootable Package Structure (`8/8` Explicit Allowlist)

Every official `v2.5.0` release ZIP is verified via temp-dir unpack, full tensor finiteness audit (`315/315`), and pure FP32 Opset-17 operator audit (`Tile = Loop = If = NonZero = TopK = Range = 0`):

```text
meguvizcac-v2.5.0-ApexPrism-Zenith-bootable-v12.zip (9.17 MiB)
├── bundle_v12_prism_hybrid.mgvz      # MGVZ12 W8/U4/FP16 packed model weights
├── v230_r0_fp32.skel.onnx            # R0 fastpath FP32 Opset-17 skeleton graph
├── v230_deep_fp32.skel.onnx          # 12L ApexPrism deep FP32 Opset-17 skeleton graph
├── bili_zero_unk_wp_v210.json        # Zero-[UNK] WordPiece + byte-fallback tokenizer
├── charlm_v180.bin                   # Compact character language model sidecar
├── manifest.json                     # Calibration LUTs, Zero-FN R0 routing & metadata
├── v212_meta_v22_fusion.onnx         # Meta-V2.3 cohort-raid fusion ONNX (10.9 KiB)
└── meta_v22_fusion_head_v212.json    # Meta-V2.3 zero-PII fusion weights & audit receipt
```

---

## Bilibili Innocent Lab (`BIL`) Classifier Metadata

This repository provides a root [`bil_models.json`](bil_models.json) following the BIL `comment-model-profile-spec.md` (`schemaVersion: 1`) so the BIL model manager automatically fetches model titles, descriptions, paired `CACBench v1.0` detection/FPR metrics, and hardware-independent 64-token `mflops` directly from:

```text
https://raw.githubusercontent.com/jichuo1/MeguvizCAC/HEAD/bil_models.json
```

Model archives are published on [GitHub Releases](https://github.com/jichuo1/MeguvizCAC/releases) with `meguvizcac-*.zip` naming and verified SHA-256 digests.

---

## Repository Layout

- `bil_models.json` — BIL classifier catalog & benchmark metadata (`schemaVersion: 1`)
- `meguviz_cac/` — Core `v2.5.0` ApexPrism architecture (`v230_prism_hybrid.py`), FP32 ONNX engine & MGVZ12 unpacker (`v230_onnx_engine.py`), training/calibration/QAT pipeline (`train_v230_prism_hybrid.py`), teacher bridges (`train_v230_bridge.py`), and `Meta-V2.3` cohort fusion (`train_v212_meta_v22_head.py`)
- `docs/rubric-v3.0-master.md` — Authoritative MeguvizCAC Rubric v3.0 Master Standard (three-track AI / Promo-Spam / Uncertain adjudication rules & teacher System Prompt)
- `docs/training-preflight-manual.md` — Authoritative 15-point Pre-Flight Audit Manual, `v2.4.0–v2.5.0` empirical lessons (`L1–L10`), and `v3.0.0` anti-regression guardrails & `94.0+` architecture/data blueprint
- `PROGRESS.md` — Release history and milestone summary
- `AGENTS.md` — Project-wide engineering guardrails (zero-leakage, zero-local-compute, and immutable release gates)
