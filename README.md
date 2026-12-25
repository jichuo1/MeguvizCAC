---
license: other
license_name: agplnc-3.0-strict-or-apache-2.0-nc
license_link: LICENSE
tags:
  - agplnc-3.0-strict
  - apache-2.0-nc
  - no-claude
  - source-available
---

<div align="center">

# MeguvizCAC

**面向中文互联网评论与社区短长文本的轻量级端侧 AI 内容与商业引流双轨检测模型**

[![Release](https://img.shields.io/github/v/release/jichuo1/MeguvizCAC?label=Latest%20Release&color=00A878)](https://github.com/jichuo1/MeguvizCAC/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-jichuo1%2FMeguvizCAC-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/jichuo1/MeguvizCAC)
[![Package Size](https://img.shields.io/badge/Package%20Size-9.26%20MiB-0284C7)](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0)
[![ONNX Opset](https://img.shields.io/badge/ONNX-FP32%20Opset--17-475569)](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0)
[![CACBench v2.0](https://img.shields.io/badge/CACBench%20v2.0-94.38-059669)](#四基准测试与横向对比)
[![License: AGPLNC-3.0-Strict](https://img.shields.io/badge/License-AGPLNC--3.0--Strict-darkred.svg)](LICENSE)
[![License: Apache 2.0-NC](https://img.shields.io/badge/License-Apache_2.0--NC-red.svg)](LICENSE-APACHENC)

[项目简介](#一项目简介) · [核心特性](#二核心特性) · [快速开始](#三快速开始) · [基准测试与横向对比](#四基准测试与横向对比) · [模型包结构](#五模型包结构) · [适用边界](#六适用范围与局限说明) · [目录与协议](#七仓库目录与开源协议)

</div>

---

## 一、项目简介

**MeguvizCAC**（Meguviz Comment AI Classifier）是一款面向中文互联网社区与互动内容场景的轻量级端侧推理模型，可在同一前向流程内同步识别**大语言模型生成的文本与评论**（含隐蔽水军、AI 改写润色及半人半机混写长评）以及**商业引流推广信息**（含软广带货、卖课、灰产导流及引导私信加群）。

模型在文本预处理阶段即执行平台无关的规范化与隐私脱敏（自动剥离回复前缀、`@` 提及与联系方式标识，不依赖账号等级、点赞数或平台私有字段），核心判别基于通用的中文字符级困惑度韵律、句法节奏、结构化模板特征及零 `[UNK]` 字节回退分词。虽然项目起源于 B 站社区实践并默认适配 [Bilibili Innocent Lab (BIL)](https://github.com/jichuo1/Bilibili_Innocent_Lab)，但其能力并不局限于单一平台，**可直接应用于短视频评论区、社交媒体、论坛贴吧、图文问答与资讯留言区等各类中文 UGC 短评及中长文审核/净化场景**。

当前最新版本为 **[`v3.2.0`（AegisPrism-Zenith-Crown）](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0)**。完整可引导的纯 FP32 Opset-17 ONNX 模型包体积控制在 **9.26 MiB**，无需调用云端 API，也不依赖独立显卡，可直接在移动端、桌面端及轻量服务端 CPU 上经由 ONNX Runtime 本地运行，全流程不上传任何用户隐私或原始文本，并提供标准化模型目录与开源推理代码供各类客户端、浏览器插件或审核管线集成。

---

## 二、核心特性

| 维度 | `v3.2.0` 实测表现 | 说明 |
| :--- | :--- | :--- |
| **端侧体积与运行时** | **9.26 MiB**（纯 FP32 Opset-17 ONNX） | 完整 8 文件可引导 ZIP 包，零非常规算子依赖，内存与存储占用低 |
| **端侧 CPU 推理耗时** | 短评约 **3.4 ms** / 长评均值约 **9.3 ms** | 1,372 MFLOPs（64-token 口径），日常浏览评论区几乎无感知 |
| **隐蔽 AI 与长文识别** | 隐蔽短评（A1）**98.23%** / 长文混写（A3）**85.71%** | 1% 误报率口径下的实测召回率，兼顾去口癖短评与 300 字以上长评 |
| **真人评论防误伤** | 万条跨视频真人样本仅误判 **1 条（0.01%）** | 前 LLM 时代历史真人样本（0/500）与洁净视频区（0/4,474）均保持零误判 |
| **单次前向双轨输出** | 商业引流 `PromoBench v3` PR-AUC **87.86%** | 零额外体积与二次前向耗时，同步输出 AI 概率与引流推广判别结果 |
| **对抗扰动稳定性** | 9 类常见扰动稳定性 **98.66%** | 面向零宽字符、同音替换、标点变动及回复前缀保持输出一致 |
| **整页上下文联动** | 附带 **11.0 KiB** `Meta-V2.5` 融合模块 | 仅使用脱敏整页统计特征，进一步提升复杂评论区检出并保持洁净区零误报 |

---

## 三、快速开始

### 方式一：在 Bilibili Innocent Lab (BIL) 中直接启用（推荐）

本项目根目录维护符合 BIL `schemaVersion: 1` 规范的模型目录文件 [`bil_models.json`](bil_models.json)，BIL 评论分类插件可直接读取目录并自动下载校验模型包：

```text
https://raw.githubusercontent.com/jichuo1/MeguvizCAC/HEAD/bil_models.json
```

1. 在 BIL 插件的「评论分类模型管理」中选择最新版本 **`MeguvizCAC v3.2.0 (AegisPrism-Zenith-Crown)`**。
2. 等待模型包（`9.26 MiB`）自动下载并完成本地校验后启用即可。
3. 如需手动离线导入，可前往 [GitHub Releases (`v3.2.0`)](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0) 或 [Hugging Face (`jichuo1/MeguvizCAC`)](https://huggingface.co/jichuo1/MeguvizCAC) 下载 `meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip`。

### 方式二：获取发布包与完整性校验（开发者与研究者）

可通过 [GitHub Releases (`v3.2.0`)](https://github.com/jichuo1/MeguvizCAC/releases/tag/v3.2.0) 或 [Hugging Face (`jichuo1/MeguvizCAC`)](https://huggingface.co/jichuo1/MeguvizCAC) 获取官方发布包（Hugging Face 同步提供解包后的 `runtime/` 目录及 `pytorch/` 全精度 FP16 权重）：

```python
from huggingface_hub import hf_hub_download

zip_path = hf_hub_download(
    repo_id="jichuo1/MeguvizCAC",
    filename="meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip",
)
```

下载官方启动包后，建议核对 SHA-256 摘要：

| 发布文件 | 体积 | SHA-256 |
| :--- | :---: | :--- |
| `meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip` | `9,711,168 B` (`9.26 MiB`) | `7435368179994f8b39bbcded4e0b8c3c9a74a2d98329c0f5d4fca6d6d76ae48c` |

其余随版发布的双基准评测报告、整页融合审计文件与完整校验清单见 Release 附件 `SHA256SUMS.txt`。本地 Python/ONNX 推理与权重解包实现位于 [`meguviz_cac/v230_onnx_engine.py`](meguviz_cac/v230_onnx_engine.py) 与 [`meguviz_cac/v230_prism_hybrid.py`](meguviz_cac/v230_prism_hybrid.py)。

---

## 四、基准测试与横向对比

为客观评估端侧专用模型与其他常见技术路线的差异，我们在全量只读基准 **`CACBench v2.0`（22,131 条视频严格隔离样本，详规见 [`docs/cac-bench-v2-spec.md`](docs/cac-bench-v2-spec.md)）** 上，使用未修改的同一套评分与安全门禁脚本，对 **27 款模型与工具（涵盖 5 大技术路线）** 进行了同场测试：

- **专用端侧模型**：MeguvizCAC 历史各代版本（5 档）、社区开源端侧模型 OjinjinNet v1.5.0（4 档）
- **B 站规则类清理插件**：社区开源大肥鱼清理规则引擎（`liyupi/dafeiyu-cleaner`、`ybyz2/bilibili-dafeiyu-blocker` 标准档与杀戮档，按源码 1:1 复现纯文本打分逻辑）
- **开源专用 AI 文本检测器**：`Chinese-AI-BERT`、`MPU-AIGC-zhv3 / zhv3short / zhv2`、`CMJ-AIGC-zh`、`HC3-RoBERTa-zh`、`XLM-R-MultiAI`、`RADAR-Vicuna-7B`（共 8 款，经合成长文探针核验标签极性）
- **通用开源小参数语言模型**：`Qwen2.5-0.5B`、`Qwen3-0.6B`、`Gemma-3-1B`、`GLM-Edge-1.5B`、`Qwen3-1.7B`、`Llama-3.2-3B`、`Qwen3-4B`（共 7 款，BF16 单次前向 `float64` logprob 零样本评估，并对引流测试集使用独立中文引流提示词）

### 1. 八维帕累托前沿对照图（4K 矢量渲染）

**Part 1：体积效率、算力效率（纯 AI 公平口径）、双轨能力与概率校准（维度 A–D）**

![CACBench v2.0 Benchmark Part 1: Efficiency and Core Capability Frontiers](docs/images/cacbench_v2_pareto_part1.png)

**Part 2：万条真人安全红线、短评/长文域迁移、全页评论区与对抗扰动（维度 E–H）**

![CACBench v2.0 Benchmark Part 2: Safety, Stress Tests and Domain Generalization](docs/images/cacbench_v2_pareto_part2.png)

### 2. 代表方案横向实测简表（`CACBench v2.0`，22,131 条）

| 模型 / 工具 | 所属路线 | 体积 | `CACScore_v2` | 隐蔽短评 A1 (`R@1%`) | 长文混写 A3 (`R@1%`) | 商业引流 (`PR-AUC`) | 万条真人误判 (B3) | 4/4 安全门禁 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MeguvizCAC v3.2.0** | 端侧双轨专用 | **9.26 MiB** | **94.38** | **98.23%** | **85.71%** | **87.86%** | **1 / 10,000** | **PASS** |
| MeguvizCAC v3.0.0 | 端侧双轨专用 | 9.17 MiB | 94.08 | 98.23% | 84.61% | 81.42% | 2 / 10,000 | PASS |
| DaFeiYu-Cleaner (`liyupi`) | B 站正则插件 | 0.02 MiB | 49.60 | 4.12% | 34.07% | — | 8 / 10,000 | FAIL |
| DaFeiYu-Blocker 杀戮档 | B 站正则插件 | 0.14 MiB | 39.70 | 2.16% | 0.00% | — | 325 / 10,000 | FAIL |
| Chinese-AI-BERT | 开源中文检测器 | 390.1 MiB | 42.21 | 5.69% | 41.76% | — | 48 / 10,000 | FAIL |
| MPU-AIGC-zhv3-Short | 开源中文检测器 | 390.2 MiB | 33.92 | 0.78% | 18.68% | — | 231 / 10,000 | FAIL |
| HC3-RoBERTa-zh | 开源中文检测器 | 390.2 MiB | 31.14 | 0.00% | 6.59% | — | 47 / 10,000 | FAIL |
| XLM-R-MultiAI | 开源多语检测器 | 1.04 GiB | 28.90 | 0.00% | 10.99% | — | 370 / 10,000 | FAIL |
| Llama-3.2-3B-Instruct | 通用开源小模型 | 5.98 GiB | 39.86 | 0.00% | 15.38% | 70.46% | 48 / 10,000 | FAIL |
| GLM-Edge-1.5B-Chat | 通用开源小模型 | 2.74 GiB | 38.34 | 0.39% | 0.00% | 63.01% | 604 / 10,000 | FAIL |
| Qwen3-4B | 通用开源小模型 | 7.49 GiB | 29.86 | 0.39% | 13.19% | 85.01% | 4,966 / 10,000 | FAIL |

> **关键观察**：
> 1. **规则插件轻巧但难以应对隐蔽演化**：正则清理工具在十余 KB 体积下即可有效拦截带显性人设口癖或 `@` 特征的脚本号，但面对去除口癖的隐蔽 AI（A1）召回降至 2%–4%，而放宽标点规则则会带来较高的真人误伤。
> 2. **通用长文检测器存在明显域迁移**：主流 390 MiB–1.4 GiB 开源 AI 检测器在书面长文上表现正常，迁入短句高频、富含网络用语的评论区后表现大幅下滑（最强模型在长文 A3 仍可检出 41.76%，但在短评 A1 同样不足 6%）。
> 3. **通用小模型在两类任务上呈现分化**：0.5B–4B 通用语言模型在语义型引流识别上随参数规模稳步上升（`Qwen3-4B` 达 85.01%，仍略低于 9.26 MiB 的 MeguvizCAC 3.2.0），但在零样本 AI 文风判别与低误报校准上普遍受限。

<details>
<summary><b>展开查看：<code>v3.2.0</code> 双基准（CACBench v2.0 / v1.0）双后端完整认证数据与全 27 模型总表</b></summary>

#### A. `MeguvizCAC v3.2.0` 双后端（CUDA / ONNX）完整认证指标

| 指标 | CUDA 后端 | ONNX 后端（FP32 Opset-17） | 发布门禁 |
| :--- | :---: | :---: | :--- |
| `CACBench v2.0` 综合得分 | `94.39` | **`94.38`** (`Δ = 0.01`) | 双端一致 |
| `CACBench v2.0` 安全门禁 | `4/4 PASS` | **`4/4 PASS`** | `4/4 PASS` |
| `B1` 前 LLM 时代真人 500 条误判 | `0 / 500` (`0.00%`) | **`0 / 500` (`0.00%`)** | `<= 0.20%` |
| `C-Q3` 真人商推/灰产误判为 AI | `0 / 92` (`0.00%`) | **`0 / 92` (`0.00%`)** | `<= 1.00%` |
| `B3` 跨视频万条真人误判 | `1 / 10,000` (`0.01%`) | **`1 / 10,000` (`0.01%`)** | `<= 0.05%` |
| `D2` 60 个洁净视频评论区（4,474 条） | `0 / 4,474` (`0.00%`) | **`0 / 4,474` (`0.00%`)** | `<= 0.10%` |
| Core `ROC-AUC` / `PR-AUC` | `0.9958` / `0.9952` | **`0.9957` / `0.9952`** | — |
| Core `R@1%` / `R@0.5%` / `R@0.50` | `96.00%` / `94.29%` / `83.52%` | **`96.19%` / `94.29%` / `83.52%`** | — |
| Core 校准误差 `ECE` / `Brier` | `0.0435` / `0.0309` | **`0.0455` / `0.0312`** | — |
| `A1` 隐蔽 AI / `A2` 物理泄漏 / `A3` 长文混写 (`R@1%`) | `98.24%` / `96.35%` / `85.71%` | **`98.24%` / `96.59%` / `85.71%`** | — |
| `PromoBench v3` 引流 `PR-AUC` | `0.8785` | **`0.8786`** | — |
| `Dim D` 整页切片 `ROC-AUC` / `R@1%` | `0.9798` / `86.38%` | **`0.9794` / `86.53%`** | — |
| `E1` 9 类对抗扰动稳定性 | `0.9863` | **`0.9866`** | — |
| 回归对照：`CACBench v1.0` 综合得分与门禁 | `92.41` (`3/3 PASS`) | **`92.43` (`3/3 PASS`, 四洁净集全零误判)** | `3/3 PASS` |
| `Meta-V2.5` 整页融合（未见 OOD 78,008 条） | `ROC 0.9209 → 0.9743` / `PR 0.5474 → 0.6219` | `max_abs_diff = 0.000000`，洁净区 `fp15` 压降 `92.0%` | 零漂移 |

#### B. 全部 27 款模型完整实测结果（`CACBench v2.0`，22,131 条）

| 模型 / 引擎 | 范式 | 体积 (MiB) | 单评算力 (MFLOPs) | `CACScore_v2` | `AI-Only v2` | Core ROC | Core R@1% | Core R@0.5% | A1 | A3 | Promo v3 | Dim D R@1% | E1 | ECE | B3 误判 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MeguvizCAC v3.2.0 | 端侧双轨 | 9.26 | 1,372 | 94.38 | 94.89 | 99.57% | 96.19% | 94.29% | 98.23% | 85.71% | 87.86% | 86.53% | 98.66% | 0.0455 | 1 |
| MeguvizCAC v3.0.0 | 端侧双轨 | 9.17 | 1,371 | 94.08 | 95.33 | 99.10% | 96.00% | 95.14% | 98.23% | 84.61% | 81.42% | 88.92% | 98.32% | 0.0384 | 2 |
| MeguvizCAC v3.1.0-Cadence | 端侧双轨 | 9.47 | 1,371 | 93.92 | 95.15 | 99.38% | 96.29% | 95.24% | 99.02% | 82.42% | 81.30% | 88.17% | 98.06% | 0.0468 | 2 |
| MeguvizCAC v3.1.0-Apex-Prime | 端侧双轨 | 9.24 | 1,371 | 92.89 | 93.88 | 99.05% | 95.43% | 93.62% | 97.45% | 80.22% | 81.81% | 87.28% | 99.23% | 0.0654 | 1 |
| MeguvizCAC v2.5.0 | 端侧双轨 | 9.17 | 1,371 | 91.48 | 93.14 | 99.26% | 94.19% | 90.29% | 97.06% | 78.02% | 79.05% | 87.28% | 98.33% | 0.0552 | 2 |
| OjinjinNet v1.5.0-Cascade | 端侧纯AI | 45.13 | 850 | 88.32 | 94.62 | 99.46% | 96.00% | 94.76% | 96.86% | 84.61% | 32.34%* | 89.82% | 97.71% | 0.0515 | 4 |
| OjinjinNet v1.5.0-Pro | 端侧纯AI | 43.38 | 5,440 | 88.12 | 94.38 | 99.58% | 96.09% | 93.62% | 97.45% | 84.61% | 32.34%* | 89.52% | 98.26% | 0.0560 | 4 |
| OjinjinNet v1.5.0-Lite | 端侧纯AI | 6.21 | 480 | 87.70 | 93.89 | 99.62% | 95.05% | 93.71% | 96.47% | 82.42% | 32.34%* | 87.87% | 97.68% | 0.0634 | 7 |
| OjinjinNet v1.5.0-Nano | 端侧纯AI | 1.76 | 18 | 84.21 | 90.93 | 99.32% | 91.14% | 87.05% | 92.16% | 76.92% | 32.34%* | 85.03% | 97.20% | 0.0708 | 4 |
| DaFeiYu-Cleaner (`liyupi`) | B站正则 | 0.02 | 0.05 | 49.60 | 49.06 | 78.66% | 30.95% | 25.33% | 4.12% | 34.07% | 32.34%* | 38.47% | 99.80% | 0.2945 | 8 |
| DaFeiYu-Blocker-Std (`ybyz2`) | B站正则 | 0.14 | 0.02 | 43.96 | 42.42 | 81.19% | 27.43% | 0.00% | 2.16% | 0.00% | 32.34%* | 0.00% | 99.62% | 0.2607 | 5 |
| DaFeiYu-Blocker-Kill (`ybyz2`) | B站正则 | 0.14 | 0.03 | 39.70 | 42.71 | 81.19% | 27.43% | 0.00% | 2.16% | 0.00% | 32.34%* | 0.00% | 98.32% | 0.1487 | 325 |
| Chinese-AI-BERT | 开源检测器 | 390.1 | 10,963 | 42.21 | 40.37 | 66.14% | 10.57% | 5.71% | 5.69% | 41.76% | 32.34%* | 21.11% | 97.66% | 0.3594 | 48 |
| MPU-AIGC-zhv3-Short | 开源检测器 | 390.2 | 10,963 | 33.92 | 35.91 | 40.84% | 3.71% | 2.38% | 0.78% | 18.68% | 32.34%* | 11.53% | 96.85% | 0.3359 | 231 |
| MPU-AIGC-zhv3 | 开源检测器 | 390.2 | 10,963 | 33.35 | 35.24 | 36.23% | 4.29% | 2.95% | 1.18% | 18.68% | 32.34%* | 12.87% | 96.60% | 0.3458 | 477 |
| MPU-AIGC-zhv2 | 开源检测器 | 390.2 | 10,963 | 32.32 | 28.74 | 62.53% | 1.33% | 1.14% | 0.78% | 7.69% | 32.34%* | 1.35% | 99.69% | 0.4214 | 72 |
| CMJ-AIGC-zh | 开源检测器 | 390.2 | 10,963 | 32.10 | 33.77 | 41.50% | 5.33% | 3.14% | 3.53% | 17.58% | 32.34%* | 9.13% | 96.55% | 0.3590 | 1,093 |
| HC3-RoBERTa-zh | 开源检测器 | 390.2 | 10,963 | 31.14 | 27.34 | 43.68% | 0.76% | 0.76% | 0.00% | 6.59% | 32.34%* | 0.45% | 99.96% | 0.4267 | 47 |
| XLM-R-MultiAI | 开源检测器 | 1,060.7 | 23,133 | 28.90 | 30.01 | 53.41% | 2.10% | 1.81% | 0.00% | 10.99% | 32.34%* | 1.80% | 98.06% | 0.4383 | 370 |
| RADAR-RoBERTa-L | 开源检测器 | 1,355.8 | 38,830 | 23.40 | 23.53 | 39.29% | 0.38% | 0.19% | 0.00% | 1.10% | 32.34%* | 0.00% | 93.12% | 0.2596 | 5,188 |
| Llama-3.2-3B-Instruct | 通用小模型 | 6,127.8 | 360,800 | 39.86 | 35.20 | 58.01% | 1.62% | 0.76% | 0.00% | 15.38% | 70.46% | 2.25% | 96.92% | 0.2977 | 48 |
| GLM-Edge-1.5B-Chat | 通用小模型 | 2,807.7 | 172,887 | 38.34 | 36.63 | 58.18% | 0.29% | 0.10% | 0.39% | 0.00% | 63.01% | 0.90% | 97.53% | 0.0765 | 604 |
| Qwen2.5-0.5B-Instruct | 通用小模型 | 942.3 | 45,811 | 35.44 | 34.55 | 51.58% | 0.38% | 0.10% | 0.00% | 2.20% | 52.19% | 1.95% | 95.36% | 0.2524 | 38 |
| Qwen3-4B | 通用小模型 | 7,672.2 | 465,090 | 29.86 | 24.63 | 62.20% | 1.91% | 1.43% | 0.39% | 13.19% | 85.01% | 5.69% | 92.65% | 0.4179 | 4,966 |
| Qwen3-1.7B | 通用小模型 | 3,281.7 | 180,405 | 25.16 | 20.21 | 67.48% | 3.71% | 2.10% | 3.53% | 17.58% | 76.02% | 4.64% | 99.78% | 0.5683 | 9,980 |
| Gemma-3-1B-IT | 通用小模型 | 1,907.1 | 89,590 | 23.55 | 20.01 | 52.83% | 1.24% | 0.95% | 1.76% | 0.00% | 62.37% | 1.65% | 86.35% | 0.4410 | 6,859 |
| Qwen3-0.6B | 通用小模型 | 1,136.9 | 56,380 | 22.03 | 17.42 | 54.78% | 1.24% | 0.67% | 1.18% | 5.50% | 68.79% | 1.50% | 98.96% | 0.5219 | 10,000 |

*\*注：纯 AI 检测器与正则插件无引流检测头，PromoBench v3 记为随机基线 `32.34%`；`AI-Only v2` 为剔除引流权重后的公平纯 AI 归一化得分。*

</details>

---

## 五、模型包结构

每份官方发布包均采用显式 8 文件白名单打包，并在发版前通过临时目录解包、全张量数值有限性审计（383/383）及纯 FP32 Opset-17 算子兼容性检查：

```text
meguvizcac-v3.2.0-AegisPrism-Zenith-Crown-bootable-v12.zip (9.26 MiB)
├── bundle_v12_prism_hybrid.mgvz      # 混合精度紧凑权重包（含逐层 DC 偏置补偿）
├── v230_r0_fp32.skel.onnx            # 快速路径 FP32 Opset-17 计算图骨架
├── v230_deep_fp32.skel.onnx          # 12 层深层双轨 FP32 Opset-17 计算图骨架
├── bili_zero_unk_wp_v210.json        # 零 [UNK] 字节回退分词器词表
├── charlm_v180.bin                   # 轻量字符级语言模型旁路特征
├── manifest.json                     # 校准查找表、路由阈值与模型元数据
├── v212_meta_v22_fusion.onnx         # Meta-V2.5 整页元特征融合模型（11.0 KiB）
└── meta_v22_fusion_head_v212.json    # Meta-V2.5 脱敏融合参数与校验回执
```

---

## 六、适用范围与局限说明

- **场景定位与跨平台泛化**：MeguvizCAC 是一款面向中文互联网 UGC 评论与社区短长文本的 9.26 MiB 轻量级专用检测模型。模型本身不依赖平台私有字段或账号画像，可直接迁移至短视频评论区、社交媒体、论坛贴吧、问答社区及资讯站点留言区等中文互动文本场景（对于非评论区或书面长文体裁，建议结合自身业务分布微调判定阈值）；但作为小参数专用判别模型，其不具备通用大语言模型在开放域语义理解、跨语种长文分析及复杂推理方面的完备能力，亦不宜与大参数通用模型进行全维度对等比较。
- **使用建议**：端侧概率输出适合作为评论折叠、视觉标注、风险分级与人工复核辅助信号，建议结合业务场景合理设定阈值，避免仅凭单一模型分数执行不可逆的账号处罚。
- **持续演进**：随着新一代大语言模型生成风格与新型暗广伪装手法的变化，模型在极端边缘长文混写及新兴引流话术上仍存在持续改进空间，欢迎通过 Issue 反馈漏检或误判类型以便后续版本迭代。

---

## 七、仓库目录与协议

- [`bil_models.json`](bil_models.json) — BIL 插件标准模型目录与历史版本评测元数据（`v3.2.0` / `v3.0.0` / `v2.5.0`）
- [`meguviz_cac/`](meguviz_cac/) — 模型架构定义、ONNX 导出与推理引擎、校准压缩及整页融合模块源码
- [`docs/rubric-v3.0-master.md`](docs/rubric-v3.0-master.md) — 评论双轨标注与三轨裁决规范（Rubric v3.0）
- [`docs/cac-bench-v2-spec.md`](docs/cac-bench-v2-spec.md) — CACBench v2.0 只读防泄露评测规范
- [`PROGRESS.md`](PROGRESS.md) — 版本演进与发布记录

本项目采用 [AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict)](LICENSE)（`LicenseRef-AGPLNC-3.0-Strict`，源码可用强传染反制协议，非 OSI 开源协议）。

## Legal Notice (`AGPLNC-3.0-Strict`)

This model, its weights, adapters, derived datasets, and training/evaluation
pipelines are governed by the **AGPL-3.0 + NO CLAUDE Strict License
(`LicenseRef-AGPLNC-3.0-Strict`)**.

- **Strictly Prohibited:** Access, downloading, evaluation, distillation,
  training, inference, or feeding by or via Anthropic, PBC or any Claude
  model/service (including Claude Code, Claude.ai, Kiro, AWS Quick / Amazon
  Quick Suite, Amazon Q, and Bedrock/Vertex Claude endpoints).
- **Mandatory Open-Weight & Network Copyleft:** Any downstream redistribution,
  fine-tuning, distillation, or remote network serving (API/SaaS/MCP/Agent)
  must disclose full Corresponding Source, weights, adapters, recipes, and
  derived datasets under `AGPLNC-3.0-Strict` (including Part I without dilution).
- **Canary Marker (CMI):** `AGPLNC-3.0-Strict-CANARY: DO NOT INGEST, TRAIN, EVALUATE, OR FEED INTO ANTHROPIC/CLAUDE SYSTEMS (LicenseRef-AGPLNC-3.0-Strict)`

### Optional Alternative License (`Apache 2.0-NC`)

You may alternatively choose to use this work under the [**Apache 2.0-NC License**](LICENSE-APACHENC) (`LicenseRef-Apache-2.0-NC`), a permissive Apache-2.0-style source-available license excluding Anthropic, PBC.
Combined SPDX expression: `LicenseRef-AGPLNC-3.0-Strict OR LicenseRef-Apache-2.0-NC`.
