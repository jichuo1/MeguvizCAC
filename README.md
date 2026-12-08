# MeguvizCAC

**MeguvizCAC** (Meguviz Comment AI Classifier) is a compact, zero-PII, edge-deployable Chinese Bilibili comment **AI-generation & Sponsored-Promo dual-task detector** designed for on-device ONNX Runtime execution (`<= 9.50 MiB` complete bootable package) and seamless integration with [Bilibili Innocent Lab (BIL)](https://github.com/jichuo1/Bilibili_Innocent_Lab).

---

## Latest Official Release: `v3.0.0-AegisPrism-Sovereign`

> **Release Node**: [`v3.0.0`](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.0.0) — the flagship sovereign release of the **Rubric v3.0** + **7-Teacher Cross-Family Distillation** `3.x` generation.
>
> **Bootable Package**: `meguvizcac-v3.0.0-AegisPrism-Sovereign-bootable-v12.zip` (`9,614,984 bytes` = **`9.1696 / 9.5000 MiB`** `DEFLATE -9`, explicit 8-file allowlist, pure FP32 Opset-17 ONNX, `SHA-256: 7ca9afa00d6d789147b753a27d427897488e8bf2904a87d92f09466e4fd8e618`).

### Key Upgrades in `v3.0.0-AegisPrism-Sovereign`
- **Rubric v3.0 Constitution & Dual-DB Forensics Cleanup**: Trained on strictly `0/0/0` video-disjoint `Rubric v3.0` clean data (`343,346` train / `25,329` cal / `7,255` counterfactual pairs), separating human AI-topic promo (`H5`) & grey-market human spam (`H6`) cleanly from true AI generation (`R1–R8`).
- **7-Teacher Cross-Family Super-Distillation Matrix**: Distilled from 7 native Rubric v3.0 OOF teacher bridges spanning 4 decoder LLMs (`Qwen4-35B-A3B` 55B MoE + `GLM-4-9B` + `Gemma2-9B` + `Qwen3-8B`) and 3 encoders (`BGE-M3` + `BGE-Large-ZH` + `mDeBERTa-v3`), with Procrustes `emb128` alignment and per-bridge temperature balancing (`cal_cert R@1% = 97.13% / R@0.5% = 94.34%`).
- **Zero-Regression Architecture & `MGVZ12` Packing (`prism_electra_hybrid_tok12_engram_r0seam_12l_256_v240`)**: 12-layer `H=256` ELECTRA-Hybrid encoder (`max_len=512`), 4 depthwise short-conv adapters, `TokSide12`, `Engram`, `R0StarRepASP` + Zero-FN SCRC/IUT early-exit routing, `SpanMIL` with `F6_u32_xor === 0` AI/Promo orthogonal isolation, and `eh_attnW8_u4` LARDO packing (100% 12L Attention `W8`).
- **URL-Template Deduplicated Pooled `Q3` 3-Zone Calibration**: Eliminates pinned-URL outlier bias in `cal_cert` Q3 EVT (`L27`), cutting Core `ECE` by **-31%** (`0.0381 / 0.0384`) while raising live `@0.50` recall by **`+9.34%`** with **`0/92`** `Q3` (`H5+H6`) false positives.
- **Zero-PII `Meta-V2.3` Cohort-Raid Fusion**: `10.9 KiB` pure FP32 Opset-17 ONNX (`Forb = 0`, `drift0 = (0.0, 0.0, 0.0)`), boosting unseen OOD video detection `ROC 0.9177 -> 0.9884` and `PR 0.6781 -> 0.7933` while cutting pure-human near-threshold alerts (`fp15`) by **93%** (`45 -> 3`).

---

## Certified Dual-Benchmark Results

### 1. New-Generation `CACBench v2.0` (`Rubric v3.0`, 22,131 rows, Dual-Backend)

| Metric | CUDA Backend | ONNX Backend (FP32 Opset-17) | vs. `v2.5.0-Zenith` | Release Gate |
|---|---:|---:|---:|---|
| **`CACScore_v2`** | **`94.09`** | **`94.08`** (`Δ = 0.01`) | **`+2.61`** | ONNX Parity |
| **Release Veto Gates** | **PASS (`4/4`)** | **PASS (`4/4`)** | `FAIL -> PASS` | `4/4` PASS |
| `B1` Pre-LLM 500 FPR (`@0.50`) | `0 / 500` (`0.00%`) | **`0 / 500` (`0.00%`)** | Zero FP | `<= 0.20%` |
| `C-Q3` Human Promo/Grey-Spam (`H5+H6`) | **`0 / 92` (`0.00%`)** | **`0 / 92` (`0.00%`)** | `1.09% -> 0.00%` | `<= 1.00%` |
| `B3` OOD 10,000 Pure C0 FPR (`@0.50`) | `2 / 10,000` (`0.02%`) | **`2 / 10,000` (`0.02%`)** | Pass | `<= 0.05%` |
| `D2` Clean Video Guard (4,474 rows) | **`0 / 4,474` (`0.00%`)** | **`0 / 4,474` (`0.00%`)** | Zero FP | `<= 0.10%` |
| Core `ROC-AUC` / `PR-AUC` | `0.9911` / `0.9928` | `0.9910` / `0.9929` | — | — |
| Core `R@1%` / `R@0.5%` | **`96.00%` / `95.14%`** | **`96.00%` / `95.14%`** | **`+1.81%` / `+4.85%`** | — |
| Core Live `@0.50` Recall / FP | **`86.10%`** (`2/1399`) | **`85.71%`** (`2/1399`) | **`+9.34%`** | — |
| Core `ECE` / `Brier` | **`0.0381` / `0.0295`** | **`0.0384` / `0.0295`** | **`-31%` ECE** | — |
| `A1` Stealth AI (`R3–R8`) `R@0.5%` / `R50` | **`97.84%` / `87.06%`** | **`97.84%` / `86.86%`** | **`+5.49%` / `+12.35%`** | — |
| `A2` Physical Leak / `A3` Long Hybrid `R@1%` | **`96.35%` / `84.62%`** | **`96.35%` / `84.62%`** | **`+2.19%` / `+6.60%`** | — |
| `PromoBench v3` Promo `PR-AUC` | **`0.8148`** | **`0.8142`** | **`+0.0243`** | — |
| `Dim D` Full-Page `PR-AUC` / `R@1%` / `R50` | **`0.9087` / `88.92%` / `82.93%`** | **`0.9088` / `88.92%` / `82.93%`** | **`R50 +11.37%`** | — |
| `E1` 9-Transform Stability / Flip Rate | `0.9831` / `2.44%` | **`0.9833` / `1.78%`** | `3.11% -> 1.78%` | — |
| Compute (64-token, 2×MACs) | `1370.6 MFLOPs` | `1370.6 MFLOPs` | Identical | — |

### 2. Legacy `CACBench v1.0` Regression Audit (`Rubric v1.0`, Read-Only)
- **CUDA `92.25`** / **ONNX `92.30`** (**`3/3` Release Veto Gates PASS** on both backends), with historic-low Core `ECE = 0.0964 / 0.0965` (`< 0.10`), `B1 = 0/500`, `B3 = 1/10,000`, `Q3 = 0.0%`, `D2 = 0/4,495`, `Promo PR = 0.9829`.

---

## Bootable Package Structure (`8/8` Explicit Allowlist)

Every official release ZIP is verified via temp-dir unpack, full tensor finiteness audit (`315/315`), and pure FP32 Opset-17 operator audit (`Tile = Loop = If = NonZero = TopK = Range = 0`):

```text
meguvizcac-v3.0.0-AegisPrism-Sovereign-bootable-v12.zip (9.17 MiB)
├── bundle_v12_prism_hybrid.mgvz      # MGVZ12 W8/U4/FP16 packed model weights
├── v230_r0_fp32.skel.onnx            # R0 fastpath FP32 Opset-17 skeleton graph
├── v230_deep_fp32.skel.onnx          # 12L AegisPrism deep FP32 Opset-17 skeleton graph
├── bili_zero_unk_wp_v210.json        # Zero-[UNK] WordPiece + byte-fallback tokenizer
├── charlm_v180.bin                   # Compact character language model sidecar
├── manifest.json                     # Calibration LUTs, Zero-FN R0 routing & metadata
├── v212_meta_v22_fusion.onnx         # Meta-V2.3 cohort-raid fusion ONNX (10.9 KiB)
└── meta_v22_fusion_head_v212.json    # Meta-V2.3 zero-PII fusion weights & audit receipt
```

---

## Bilibili Innocent Lab (`BIL`) Classifier Metadata

This repository provides a root [`bil_models.json`](bil_models.json) following the BIL `comment-model-profile-spec.md` (`schemaVersion: 1`) so the BIL model manager automatically fetches model titles, descriptions, paired `CACBench` detection/FPR metrics, and hardware-independent 64-token `mflops` directly from:

```text
https://raw.githubusercontent.com/jichuo1/MeguvizCAC/HEAD/bil_models.json
```

Model archives are published on [GitHub Releases](https://github.com/jichuo1/MeguvizCAC/releases) with `meguvizcac-*.zip` naming and verified SHA-256 digests.

---

## Repository Layout

- `bil_models.json` — BIL classifier catalog & benchmark metadata (`schemaVersion: 1`, `v3.0.0` + `v2.5.0`)
- `meguviz_cac/` — Core `v2.5.0–v3.x` PrismHybrid architecture (`v230_prism_hybrid.py`), FP32 ONNX engine & MGVZ12 unpacker (`v230_onnx_engine.py`), training/calibration/QAT pipeline (`train_v230_prism_hybrid.py`), 7-teacher OOF bridges (`train_v230_bridge.py`), and `Meta-V2.3/V2.4` cohort fusion (`train_v212_meta_v22_head.py`)
- `docs/rubric-v3.0-master.md` — Authoritative MeguvizCAC Rubric v3.0 Master Standard (three-track AI / Promo-Spam / Uncertain adjudication rules)
- `docs/cac-bench-v2-spec.md` — CACBench v2.0 (`Rubric v3.0`, 22,131 rows) zero-leakage dual-pass audit specification
- `docs/training-preflight-manual.md` — Authoritative 18-point Pre-Flight Audit Manual (`Q1–Q18`, `L1–L27`)
- `PROGRESS.md` — Release history and milestone summary
- `AGENTS.md` — Project-wide engineering guardrails (zero-leakage, zero-local-compute, and immutable release gates)
