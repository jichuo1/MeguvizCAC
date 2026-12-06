# MeguvizCAC Progress Log

## Release `v2.5.0-ApexPrism-Zenith` — Official First Release Node [RELEASED]
- **Architecture**: `prism_electra_hybrid_tok12_engram_r0seam_12l_256_v240` (`12L-256` ELECTRA-Hybrid + 4 Conv Adapters + `TokSide12` + `Engram` + `R0StarRepASP` + `SpanMIL` + `F6` orthogonal isolation + `Meta-V2.3`).
- **Distillation & Data Hygiene**: Strict `0/0/0` video-disjoint splits across all training data, 28B three-family OOF super-teachers (`Gemma2-9B + Qwen3-8B + GLM4-9B`), encoder bridges, `cal_fit`/`cal_cert`, Meta datasets, and read-only `CACBench v1.0`.
- **Post-Training & Calibration Breakthroughs**:
  - Decoupled `hu_nonq3` in `TopPush` (`l_pauc`) and `l_hu_tail` to protect Core HU Top-1% ranking without Q3 crowd-out (`L1`/`L2`).
  - Plateau 3-Zone monotonic calibration with strict human-tail probability guard (`p(-3) < 0.018`) and isolated-outlier-safe `cal_fit ∪ cal_cert` Q3 threshold estimation (`L5`/`L9`).
  - Zero-FN dual-task SCRC/IUT R0 early-exit policy eliminating CUDA→ONNX drift (`L6`: ONNX `92.66 >` CUDA `92.62`).
  - `eh_attnW8_u4` LARDO packing protecting 100% of 12-layer Attention `Q/K/V/O` in `W8` (`9.1682 / 9.5000 MiB` real `DEFLATE -9` complete 8-file bootable ZIP).
- **Certified Dual-Backend `CACBench v1.0` Results**:
  - **ONNX `92.66` / CUDA `92.62`**, **`3/3` Release Veto Gates PASS** on both backends.
  - **ONNX Zero-FP Clean Suites (`0 / 15,183`)**: `B1 = 0/500`, `B3 = 0/10,000`, `Q3 = 0/81`, `Q4 = 0/107`, `D2 = 0/4,495`.
  - **Core / Task Metrics (ONNX)**: `ROC = 0.9804`, `PR = 0.9847`, `R@1% = 89.32%`, `ECE = 0.1189`, `A1 = 90.56%`, `A2 = 99.30%`, `A3 R@1% = 77.50% (ROC 0.9789)`, `Promo PR = 0.9835`, `Dim D ROC = 0.9685`, `E1 = 0.9911 (flip 0.95%)`, `1370.6 MFLOPs` (64-token).
  - **`Meta-V2.3` Cohort Fusion Unlocked (`fallback_zero_used = False`)**: Unseen OOD `ROC 0.9450 -> 0.9907`, `PR 0.7552 -> 0.8424`, `R@98%P 44.87% -> 66.67% (+21.80%)`, pure human `fp15 55 -> 19`, `drift0 = (0.0, 0.0, 0.0)`.
- **Repository & GitHub Release Cleanup**:
  - Removed legacy `v0.1–v0.4` draft/prerelease nodes and obsolete `v0.3–v1.4` planning docs.
  - Published `v2.5.0` (`meguvizcac-v2.5.0-ApexPrism-Zenith-bootable-v12.zip`) as the clean baseline release node with root `bil_models.json` metadata for Bilibili Innocent Lab (`BIL`).

---

## Next Milestone: `v3.0.0` (`94.0–95.5+` Target) [PLANNED]
All `v2.4.0–v2.5.0` empirical lessons (`L1–L10`) and mandatory anti-regression baselines are locked in [`docs/training-preflight-manual.md`](docs/training-preflight-manual.md):
- **Data Expansion (Primary Lever)**: Video-disjoint expansion of scarce slices (`Q3` human promo `1,870 -> 6,000+`, `Human-Assisted` `547 -> 4,000+`, `Script-Plugin-Bot` `3,064 -> 8,000+`, long hybrid `300–800` chars) + independent calibration label denoising.
- **Backbone & Capacity**: Preserve `ELECTRA prior + TokSide12 + Engram + R0-Seam + SpanMIL + F6` while closing the ~3% student-vs-28B-teacher capacity gap with word-emb NF4 + top-layers/all-Attention W8 LARDO (`eh_embNF4_attnTop4W8_U4`) or wider pretrained backbones.
- **Mandatory Gates**: `<5s` Pre-Flight Audit + `10s --smoke-test` + strict `v2.5.0` regression floors (CUDA/ONNX `>= 92.72`, `Meta-V2.3` unlocked `OOD ROC >= 0.990`, `3/3` Veto PASS).
