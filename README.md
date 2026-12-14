# MeguvizCAC

**MeguvizCAC** (Meguviz Comment AI Classifier) is a compact, zero-PII, edge-deployable Chinese Bilibili comment **AI-generation & Sponsored-Promo dual-task detector** designed for on-device ONNX Runtime execution (`<= 9.50 MiB` complete bootable package) and seamless integration with [Bilibili Innocent Lab (BIL)](https://github.com/jichuo1/Bilibili_Innocent_Lab).

---

## Latest Official Release: `v3.2.0-AegisPrism-Zenith-Crown`

> **Release Node**: [`v3.2.0`](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0) — the all-time dual-benchmark #1 single-king flagship of the **Rubric v3.0** `3.x` generation (**`CACBench v2.0 = 94.39 / 94.38`** & **`CACBench v1.0 = 92.41 / 92.43`** across CUDA & ONNX).
>
> **Bootable Package**: `meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip` (`9,711,168 bytes` = **`9.2613 / 9.5000 MiB`** `DEFLATE -9`, explicit 8-file allowlist, pure FP32 Opset-17 ONNX, `SHA-256: 7435368179994f8b39bbcded4e0b8c3c9a74a2d98329c0f5d4fca6d6d76ae48c`).

### Key Upgrades in `v3.2.0-AegisPrism-Zenith-Crown`
- **512K Clean Rubric v3.0 Expansion & Dual-Pass Forensics**: Trained on strictly `0/0/0` video-disjoint clean data (`512,616` train / `30,752` cal / `21,328` counterfactual pairs), expanding long-form human comments, human-assisted hybrids, and Promo Q1–Q4 quadrants while enforcing strict `L37` Q3 outlier-safe EVT calibration.
- **8-Teacher Super-Consensus + External Promo Isolation**: Distilled from 7 external LLM/Encoder OOF teachers (`GLM-4-9B` + `Gemma2-9B` + `Qwen4-35B-A3B` + `Qwen3-8B` + `BGE-M3` + `BGE-Large-ZH` + `mDeBERTa-v3`) plus cross-specialist `v320_zenith_teacher` (`cal_cert ROC = 0.99722 / R@1% = 97.17%`), keeping Promo distillation strictly external-only (`cal_cert PR = 96.55%`, driving `PromoBench v3 PR` to a record **`0.8786`**).
- **Next-Gen `v3.2.0` Architecture (`prism_electra_hybrid_v320_12l_256`) & Wave 0B Compression**: Upgrades the `12L-256` ELECTRA-Hybrid backbone (`1×` latency, `1372.3 MFLOPs`) with `TokSide20`, `DepthRouter`, `HoloCadence1DStream`, `Block-JEPA` seam surprise, `RichPromo` span head (`F6_u32_xor === 0`), **Wave 0B activation-RMS group clipping + sequential exact DC bias compensation**, and **Pure-FP16 STE-QAT + SAM** (`post_qat_fit_sel = 0.90867`, `eh_embU4_attnTop3W8_U4`).
- **Zero-PII `Meta-V2.5 (meta40)` Cohort-Raid Fusion**: `11.0 KiB` pure FP32 Opset-17 ONNX (`Forb = 0`, `drift0 = (0.0, 0.0, 0.0)`, `256-row GPU-vs-ONNX max_abs_diff = 0.000000`), lifting unseen OOD video (`78,008` rows) `ROC 0.9209 -> 0.9743` and `PR 0.5474 -> 0.6219` while cutting pure-human near-threshold alerts (`fp15` on `61,678` rows) by **92.0%** (`564 -> 45`).

---

## Certified Dual-Benchmark Results

### 1. New-Generation `CACBench v2.0` (`Rubric v3.0`, 22,131 rows, Dual-Backend)

| Metric | CUDA Backend | ONNX Backend (FP32 Opset-17) | vs. `v3.0.0-Sovereign` (ONNX) | Release Gate |
|---|---:|---:|---:|---|
| **`CACScore_v2`** | **`94.39`** | **`94.38`** (`Δ = 0.01`) | **`+0.30` (#1 All-Time)** | ONNX Parity |
| **Release Veto Gates** | **PASS (`4/4`)** | **PASS (`4/4`)** | `4/4` PASS | `4/4` PASS |
| `B1` Pre-LLM 500 FPR (`@0.50`) | **`0 / 500` (`0.00%`)** | **`0 / 500` (`0.00%`)** | Zero FP | `<= 0.20%` |
| `C-Q3` Human Promo/Grey-Spam (`H5+H6`) | **`0 / 92` (`0.00%`)** | **`0 / 92` (`0.00%`)** | Zero FP | `<= 1.00%` |
| `B3` OOD 10,000 Pure C0 FPR (`@0.50`) | **`1 / 10,000` (`0.01%`)** | **`1 / 10,000` (`0.01%`)** | `-50%` FP (`2 -> 1`) | `<= 0.05%` |
| `D2` Clean Video Guard (4,474 rows) | **`0 / 4,474` (`0.00%`)** | **`0 / 4,474` (`0.00%`)** | Zero FP | `<= 0.10%` |
| Core `ROC-AUC` / `PR-AUC` | **`0.9958` / `0.9952`** | **`0.9957` / `0.9952`** | **`+0.0047` / `+0.0023`** | — |
| Core `R@1%` / `R@0.5%` | `96.00%` / `94.29%` | **`96.19%`** / `94.29%` | `R@1% +0.19%` | — |
| Core Live `@0.50` Recall / FP | **`83.52%`** (`3/1399`) | **`83.52%`** (`3/1399`) | `0.21%` FPR | — |
| Core `ECE` / `Brier` | **`0.0435` / `0.0309`** | `0.0455` / `0.0312` | Tight calibration | — |
| `A1` Stealth AI (`R3–R8`) `ROC` / `R@1%` | **`0.9973` / `98.24%`** | **`0.9973` / `98.24%`** | High parity | — |
| `A2` Physical Leak / `A3` Long Hybrid `R@1%` | `96.35%` / **`85.71%`** | **`96.59%` / `85.71%`** | **`+0.24%` / `+1.09%`** | — |
| `A3` Long Hybrid `ROC-AUC` / `len > 300 R@0.5%` | **`98.61%` / `88.1%`** | **`98.62%` / `88.1%`** | **`+3.87%` / `+9.5%`** | — |
| `PromoBench v3` Promo `PR-AUC` | **`0.8785`** | **`0.8786`** | **`+0.0644` (#1 All-Time)** | — |
| `Dim D` Full-Page `ROC-AUC` / `R@1%` | **`0.9798`** / `86.38%` | **`0.9794`** / `86.53%` | **`ROC +0.0086`** | — |
| `E1` 9-Transform Stability / Flip Rate | `0.9863` / `2.67%` | **`0.9866`** / `2.44%` | **`+0.0033`** | — |
| Compute (64-token, 2×MACs) & ONNX Latency | `1372.3 MFLOPs` | `9.34 ms` (`B3: 3.43 ms`) | `1×` compute | — |

### 2. Legacy `CACBench v1.0` Regression Audit (`Rubric v1.0`, Read-Only)
- **CUDA `92.41`** / **ONNX `92.43`** (**#1 All-Time on BOTH backends**, **`3/3` Release Veto Gates PASS**), with **Zero-FP across all 4 ONNX clean suites** (`B1 = 0/500`, `B3 = 0/10,000`, `Q3 = 0.0%`, `D2 = 0/4,495`), record `Core R@1% = 87.91%`, `R@0.5% = 81.01%` (`+1.18%` vs `v3.0.0`), `Promo PR = 0.9805`, and `E1 = 0.9939`.

---

## Bootable Package Structure (`8/8` Explicit Allowlist)

Every official release ZIP is verified via temp-dir unpack, full tensor finiteness audit (`383/383`), and pure FP32 Opset-17 operator audit (`Tile = Loop = If = NonZero = TopK = Range = 0`):

```text
meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip (9.26 MiB)
├── bundle_v12_prism_hybrid.mgvz      # MGVZ12 W8/U4/FP16 packed model weights (Wave 0B)
├── v230_r0_fp32.skel.onnx            # R0 fastpath FP32 Opset-17 skeleton graph
├── v230_deep_fp32.skel.onnx          # 12L AegisPrism v3.2.0 deep FP32 Opset-17 skeleton graph
├── bili_zero_unk_wp_v210.json        # Zero-[UNK] WordPiece + byte-fallback tokenizer
├── charlm_v180.bin                   # Compact character language model sidecar
├── manifest.json                     # Calibration LUTs, Zero-FN R0 routing & metadata
├── v212_meta_v22_fusion.onnx         # Meta-V2.5 (meta40) cohort-raid fusion ONNX (11.0 KiB)
└── meta_v22_fusion_head_v212.json    # Meta-V2.5 zero-PII fusion weights & audit receipt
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

- `bil_models.json` — BIL classifier catalog & benchmark metadata (`schemaVersion: 1`, `v3.2.0` + `v3.0.0` + `v2.5.0`)
- `meguviz_cac/` — Core `v2.5.0–v3.2.0` PrismHybrid architecture (`v230_prism_hybrid.py`), FP32 ONNX engine & MGVZ12 unpacker (`v230_onnx_engine.py`), training/calibration/Wave-0B/QAT pipeline (`train_v230_prism_hybrid.py`), 7-teacher OOF bridges (`train_v230_bridge.py`), and `Meta-V2.3–V2.5` cohort fusion (`train_v212_meta_v22_head.py`)
- `docs/rubric-v3.0-master.md` — Authoritative MeguvizCAC Rubric v3.0 Master Standard (three-track AI / Promo-Spam / Uncertain adjudication rules)
- `docs/cac-bench-v2-spec.md` — CACBench v2.0 (`Rubric v3.0`, 22,131 rows) zero-leakage dual-pass audit specification
- `docs/training-preflight-manual.md` — Authoritative 18-point Pre-Flight Audit Manual (`Q1–Q18`, `L1–L37`)
- `PROGRESS.md` — Release history and milestone summary
- `AGENTS.md` — Project-wide engineering guardrails (zero-leakage, zero-local-compute, and immutable release gates)
