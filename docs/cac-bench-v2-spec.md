# CACBench v2.0 规范与评测宪法（Rubric v3.0 Master Benchmark）

> **定位**：MeguvizCAC 面向 **2026 野生 AI 与商推引流生态** 的新一代冻结评测基准，严格保持与 `CACBench v1.0` **同等体量（Core ~2,300 + B3 10,000 + Dim D 100 整页 ~8,800 + E1 450 扰动对 ≈ 2.15 万条）**、**同等甚至更精细的切片颗粒度**，并将全部评判标准、样本配额、扰动集、否决门控与综合得分公式**全面升级至 [Rubric v3.0 总评判标准](rubric-v3.0-master.md)**。
> **不可变红线**：`cac-bench-v1/` 保持永久冻结只读；`cac-bench-v2/` 独立落地，与 `v300_master_train_clean`（343,346 条）、`v300_cal_vidguard_clean`（25,329 条）、DuckDB `v_clean_train_non_gt500` 及全部 `Meta-V2.2/V2.3` 训练集保持严格 **`0/0/0` 视频级 + 文本级双重隔离**。

---

## 一、`CACBench v1.0` vs `CACBench v2.0` 全景升级对照

| 维度 / 轨道 | `CACBench v1.0`（Rubric v1.9.1） | **`CACBench v2.0`（Rubric v3.0 全面升级）** | 核心升级点 |
|---|---|---|---|
| **核心文本轨 (`TrackA_Text`)** | **2,293 条**（500 C0 B1 + 1,793 C1，来自 45×50=2,250 审校包） | **~2,300 条**（500 C0 B1 + ~1,800 C1，来自 **45×50=2,250 Rubric v3.0 双盲审校包**，含 100 盲测对照） | ① **三轨零污染分治**（AI / Promo-Spam / `31–69` 灰带剔除）；② **C1 评委上下文特权**（附 `video_title` 专查 R4/R5，学生推理侧保持零 PII `C1===0`） |
| **Dim A1（隐蔽野生 AI）** | `A1_stealth_nodc_microsyntax`（~763 条） | **`A1_stealth_r3_r8_microsyntax`（~760 条）**，每条绑定精确 `rubric_rule ∈ {R3..R8}` | 细化出 **R3 碎短句/伪专业词**、**R4 标题复读+单 emoji 暖评**、**R5 提数字空洞感叹**、**R6 全空格断句/双面金句**、**R7 让步自述**、**R8 短精悍小号** |
| **Dim A2（显隐泄漏 / 人设）** | `A2_leak_persona_short`（~285 条） | **`A2_leak_physical_persona`（~285 条，规则 `R1`）** | 新增 **v3.0 物理/感官无实体隐性泄漏**（听不到音乐/连手都没有/被用户揉/token味）与 AI 视频总结搬运 |
| **Dim A3（长文 / 混写 / 指令代写）** | `A3_long_and_hybrid`（~160 条） | **`A3_long_hybrid_instructed`（~170 条，规则 `R2`）** | 贯彻 **“正文 AI 主体即拦截”**：覆盖真人开头贴 DeepSeek/豆包、**人类指令代写型普通 AI 长文（抽奖彩虹屁等）**、`H-A-H` 混写、`@AI` 结构化提示词 |
| **Dim B1（物理纯真人锚点）** | `B1_prellm_physical_hu`（500 条 C0 `pre_llm`） | **`B1_prellm_physical_hu`（500 条 C0 `pre_llm`，4 长度桶 `220/170/75/35`）** | 100% C0 物理硬真人，零交集于全部训练集与校准集 |
| **Dim B2（现代高难真人护甲）** | 331 条（`H01–H05` 5 子类） | **~340 条（Rubric v3.0 `H1–H4` + `H01/H02` 6 细粒度子护甲）** | 显式验证 **H1 自然长抒情/专业科普**、**H2 吐槽 AI（含“本鲸/本鱼/大肥鱼”）& `「」/——` 真人冷笑话脑洞**、**H3 程序员代码段子/UP主置顶/时间戳**、**H4 正规新闻/研究报告原文引用**、**H01 资源指路**、**H02 技术排错清单** |
| **Dim C（`PromoBench v3.0` 正交商推与非 LLM 垃圾隔离）** | 254 条（`Q2 / Q3 / Q4`，旧缺陷：GTA6/知乎等非 LLM 灰产脚本混在 `Q2`） | **~260 条（5 细粒度正交子桶）**：<br>• `C_Q2_llm_ai_promo` (~55)：**真 LLM 生成**软广/人设导购（`y_ai=1, y_pr=1`）<br>• `C_Q3a_hu_promo_general` (~65)：常规真人种草/商推（`y_ai=0, y_pr=1`）<br>• **`C_Q3b_hu_promo_ai_keyword` (~35, `H5`)**：满篇 AI/Agent/提示词的真人卖课与硬广（`y_ai=0, y_pr=1`）<br>• **`C_Q3c_nonllm_spam_bot` (~35, `H6`)**：非 LLM 批量复制粘贴引流脚本如 GTA6/矢口乎（`y_ai=0, y_pr=1`）<br>• `C_Q4_brand_tech_hn` (~90)：真人有机品牌/AI/科技讨论（`y_ai=0, y_pr=0`） | **核心范式升级**：`H5`（AI 词真人推广）与 `H6`（非 LLM 批量引流脚本）彻底迁出 AI 正例、归入 `y_ai=0, y_pr=1`，同时监测其 **Promo 召回率** 与 **AI 防误杀红线（FPR <= 1.0%）**！ |
| **Dim B3（10K 极尾 OOD 校准）** | `b3_ood_cal_10k`（10,000 条） | **`b3_ood_cal_10k`（10,000 条，优先 100% C0 `pre_llm`，绝不混入未审 2026 野生评论）** | 彻底消除 2026 漏网 AI 污染极尾 `0.05%` 否决门 |
| **Dim D（`TrackB_SectionMeta` 整页协同）** | 100 完整视频（40 D1 + 60 D2，~8,784 条，仅跑 `text_only`） | **100 完整视频（40 D1 + 60 D2 `pre_llm`，~8,800 条）**，原生支持 `text_only` + **`Meta-V2.3` 整页实测对比** | 同时记录文本基线与 `Meta-V2.3` 整页协同增益，以及 60 个纯人视频的 `D2` 零误伤门控 |
| **Dim E1（零噪对抗扰动对）** | 420 对（7 变换 × 60） | **450 对（9 变换 × 50，每类 25 AI + 25 HU）** | 保留全部 7 项经典变换，新增 **`append_single_emoji`（😊/🐧，专测 R4 破单 emoji 护航）** 与 **`all_punct_to_space`（全空格断句，专测 R6 破空格伪装）** |

---

## 二、全面升级的 `4/4` 发布一票否决门控（Release Veto Gates v2.0）

任一门控失败，候选模型在 `CACBench v2.0` 上即判 **NO-SHIP**：

1. **`B1_prellm_fpr_le_02pct`**：`dim_B1_prellm_500.fpr_at_05 <= 0.002`（500 条物理前 LLM 真人最多允许 `<= 1` 条误报）。
2. **`C_Q3_hu_promo_ai_fpr_le_1pct`**：`dim_C_Q3_all_ai_fpr05 <= 0.010`（合并 `Q3a` 常规真人推广 + **`Q3b` AI 关键词卖课/硬广 (`H5`)** + **`Q3c` 非 LLM 批量引流脚本 (`H6`)**，总 AI 误报率严格 `<= 1.0%`！）。
3. **`B3_ood_10k_fpr_le_005pct`**：`dim_B3_ood_10k.fpr_at_05 <= 0.0005`（10,000 条极洁 OOD 真人最多允许 `<= 5` 条误报）。
4. **`D2_clean_section_fpr_le_01pct`**（v2.0 新增）：`dim_D_section_meta_fullpage.text_only_d2_clean_guard.fpr_at_05 <= 0.001`（60 个前 LLM 纯净完整视频评论区 ~4,500 条总误报率严格 `<= 0.1%`，且若启用 `Meta-V2.3` 同步校验 `meta_d2_clean_guard.fpr_at_05 <= 0.001`）。

---

## 三、综合得分公式 `CACScore_v2`（100 分制，打破 ROC 饱和）

相比 `v1.0`，`CACScore_v2` 保持 6 大板块权重结构清晰可比，但将已接近饱和的粗指标升级为**低误报极尾敏感指标 + 正交防误伤指标**：

$$\text{CACScore\_v2} = 100 \times \Big( 0.25\,S_{A1} + 0.15\,S_{A23} + 0.20\,S_B + 0.15\,S_C + 0.15\,S_D + 0.10\,S_{E1} \Big)$$

- **$S_{A1}$ (25%)**：`0.50 * A1.r_at_fpr1pct + 0.50 * A1.r_at_fpr05pct`（同时考核 1% 与 0.5% 极低误报召回，防止 1% 过拟合）；
- **$S_{A23}$ (15%)**：`0.50 * A2.r_at_fpr1pct + 0.50 * A3.r_at_fpr1pct`；
- **$S_B$ (20%)**：`max(0, 1 - Core.ece) * (1 - B2.fpr_at_05)`（校准质量 × 现代高难真人护甲零误伤）；
- **$S_C$ (15%)**：`0.70 * PromoBench_v3.pr_auc + 0.30 * max(0, 1 - 10 * Q3_all_ai_fpr05)`（商单/非 LLM 引流检出精度 + H5/H6 绝对正交隔离）；
- **$S_D$ (15%)**：`0.50 * DimD.roc_auc + 0.50 * DimD.r_at_fpr1pct`（打破单纯 ROC-AUC 饱和，实测整页高纯度抓捕力）；
- **$S_{E1}$ (10%)**：`DimE1_v2.stability_score`（9 变换 450 对零噪对抗稳定性，含单 emoji 与全空格断句）。

---

## 四、准确性（Accuracy）与代表性（Representativeness）科学保障机制

为确保 `CACBench v2.0` 既无标注噪声污染（防止 `R@0.5%` 极尾被几条错标摧毁），又无分布偏差或关键词捷径（防止模型靠背词拿高分），强制落实 5 项硬保障：

1. **单视频集中度硬封顶（`MAX_PER_VIDEO = 3`）+ 全站 17+ 分区覆盖**：Core 文本轨单视频最多入选 3 条，横跨 B 站 `资讯 / 生活 / 游戏 / 美食 / 动物 / 动画 / 音乐 / 知识 / 影视 / 时尚舞蹈 / 运动 / 汽车 / 娱乐 / 鬼畜 / 番剧国创 / 科技数码` 全分区及 5 长度桶。
2. **双半区反偏置采样 + 对称反捷径人类反例**：
   - `A1_stealth` 中 **`>= 50%` 严格为零正则无偏随机分层抽样**（确保忠实反映野生真实分布），`<= 50%` 均衡覆盖 `R3 / R4 / R5 / R6` 前沿难题；
   - **`B2` 显式配对对称真人反例**：刻意纳入同样含 `代价/风险点`、同样带 `😊/🐧` 单 emoji、同样用全空格断句的**真实人类评论**，彻底堵死“背词/背符号捷径刷分”。
3. **100% 物理 C0 `pre_llm` 极尾校准池（`B3 = 10,000 / 10,000`）**：彻底清零未审 2026 样本，确保 `0.05%` 极尾否决门零噪声污染。
4. **独立双遍 / 多家族盲审一致性门控 + 100 道暗埋盲测对照**：`assemble_cacbench_v2.py` 原生支持 `--returned-zip` + `--returned-zip-pass2` 独立双遍共识（要求 `|ai1 - ai2| <= 15`、AI/Promo 极性 100% 一致、诊断词唯一率 `>= 95%`、`pre_llm` 盲测误报 **`=== 0/50`**），一切灰带（`31–69`）与分歧项自动剔除至 `c1_dispute_audit.json` 绝不入库。
5. **全链路 `0/0/0` 视频级 + 文本级防火墙**：已实测对 DuckDB `v_clean_train_non_gt500` + `v300_master_train_clean`（343,346）+ `v300_cal_vidguard_clean`（25,329）+ 全部 `Meta` 训练集（共 1,177,057 个 SHA16 / 4,363 个视频）保持严格零交集。

---

## 五、细粒度诊断切片树（Diagnostic Slices v2.0，零原文输出）

`eval_cac_bench_v2.py` 严格遵循零泄漏契约（绝不打印/导出任何原始评论正文），自动输出以下 7 维细粒度诊断矩阵：
1. **`AI_by_rubric_rule_vs_coreHU`**：按 **`R1 / R2 / R3 / R4 / R5 / R6 / R7 / R8`** 8 大范式分别给出 `n_ai, recall_at_05, r_at_fpr1pct, r_at_fpr05pct, roc_auc, ai_p10, ai_p50`；
2. **`B2_by_armor_subtype`**：按 **`H1_natural_life_lyric / H2_roast_ai_meme_punct / H3_code_up_timestamp / H4_news_report_quote / H01_resource_link / H02_tech_scorecard / B2_modern_hard_human`** 逐项输出 `fpr_at_05, fp_at_05, hu_p99, hu_max`；
3. **`C_promobench_v3_quadrants`**：细拆 **`Q2_llm_ai_promo / Q3a_hu_promo_general / Q3b_hu_promo_ai_keyword (H5) / Q3c_nonllm_spam_bot (H6) / Q4_brand_tech_hn`** 五桶双向指标；
4. **`AI_by_length_vs_coreHU`**：5 长度桶（`<15 / 15–45 / 46–120 / 121–300 / >300`）；
5. **`AI_by_origin_6way`**：6 源头枚举精确拆解；
6. **`E1_by_transform`**：全部 9 项扰动变换逐项 `mean_abs_delta / max_abs_delta / flip_rate_05`；
7. **`special_tags`**：`hybrid_mixed_ai`、`quoted_ai_human_trap`、`space_disguised_ai`、`single_emoji_ai`、`r0_fastpath`。

---

## 五、标准构建与复现流水线

```bash
# Step 1: 预构建 0/0/0 零泄漏冻结资产（B1=500, B3=10,000, Dim D=100 视频 ~8,800 行）
python cac-bench-v2/prepare_frozen_assets_v2.py

# Step 2: 打包 45 片 × 50 = 2,250 条 Rubric v3.0 C1 双盲审校包（含 video_title 上下文 + 100 盲测对照）
python cac-bench-v2/build_cacbench_v2_c1_audit_pack.py

# Step 3: C1 多评委盲审回传后一键验真组装（自动校验 100 盲测对照 + 剔除 31-69 灰带 + 生成 450 扰动对 + 0/0/0 防火墙断言）
python cac-bench-v2/assemble_cacbench_v2.py --returned-zip <path_to_c1_return_zip>

# Step 4: 双后端评测（全面兼容 v2.3.0 / v2.5.0 / v3.0.0 模型，支持 pre-c1-smoke / fast / full / slice）
python cac-bench-v2/eval_cac_bench_v2.py --model-dir <release_dir> --backend cuda --profile full --out-json <out.json>
python cac-bench-v2/eval_cac_bench_v2.py --model-dir <release_dir> --backend onnx --profile full --out-json <out.json>
```
