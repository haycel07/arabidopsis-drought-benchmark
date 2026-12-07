# 拟南芥干旱转录组跨研究泛化边界、模拟胁迫可迁移性与防泄漏方法学审计

> **Research Protocol & Pre-Registered Execution Roadmap (Dry-Lab Only)**  
> 版本：v1.3 | 2026-12-07（v1.1–v1.2.2 数据接触前冻结；v1.3 后置探索增补见修订记录）  
> 基准蓝本：`F:\Experiments\arabidopsis-drought\backups\Arabidopsis_Drought_Research_Guide_v1.0_backup.md`  
> 项目目录：`E:\Projects\arabidopsis-drought` | 大文件与缓存目录：`F:\Experiments\arabidopsis-drought`

---

## 修订记录（Pre-Analysis Protocol Changelog）

- **v1.0 (2026-11-27)**：原始多转录组整合与机器学习筛选拟南芥干旱响应基因方案。
- **v1.1 (2026-11-27，未接触任何表达结果前修订)**：
  1. **定位升级（路径 1，无湿实验）**：鉴于 2025–2026 年已有拟南芥多胁迫 Meta+ML 论文发表（*Nature Communications* 2025；*Plant Physiology* 2026 VanBuren et al.；*Scientific Reports* 2026 含 RT-qPCR），本项目不再仅以“新筛一组干旱基因”为卖点，而是聚焦**纯计算与方法学增量**：
     - **主线 A（生物学-实验范式鸿沟）**：系统量化**真实土壤控水干旱（Authentic Soil Drought）**与**体外渗透/激素模拟（PEG、甘露醇、ABA）**在效应量一致性、异质性及跨范式预测迁移能力上的真实衰减；
     - **主线 B（方法学防泄漏审计）**：在同一组公开队列上，头对头量化文献常见错误做法（样本级随机交叉验证、全数据集 DEG/Meta 预筛后再交叉验证）相对于**严格研究级嵌套验证（Nested Leave-One-Study-Out, LOSO）+ 预冻结外部独立队列**的性能虚高幅度与特征稳定性崩塌程度；
     - **主线 C（稳健转录特征）**：在不依赖湿实验因果主张的前提下，输出经跨研究效应量、LOSO 稳定性、外部队列与非干旱特异性挑战四重过滤的**高置信土壤干旱转录特征集（Transcriptional Signatures / Candidate Genes）**。
  2. **范围明确**：全程不纳入或规划湿实验（RT-qPCR / 突变体表型），文中结论严格限定为转录关联、跨研究预测泛化与方法学证据等级。
- **v1.2 (2026-11-27，未运行任何差异表达或机器学习模型前修订)**：
  1. **T03 定量路线务实偏离（透明记录）**：因本机 WSL2 Ubuntu 磁盘镜像缺失且 Docker 未启，本阶段不从数百 GB 原始 FASTQ 现跑 Linux `Salmon`，改为**严格审核过的 GEO 原始未归一化整数基因计数表（Raw Integer Counts，逐研究验真，严禁 TPM/FPKM/归一化表进入差异分析）**，统一汇总至唯一 TAIR10 AGI 基因编号（`AT\dG\d+`），在**各独立研究内部运行 `PyDESeq2`**（避免跨流程直接拼接原始计数），并在跨研究机器学习中使用**共同 AGI 基因交集上的单样本 `log2(CPM+1)` 与单样本秩变换（Within-Sample Rank）**比较泛化能力。该路线作为受限环境下的可复现计算基准，文中将如实披露为方法学限制并在讨论部分对比统一 FASTQ 重定量的潜在影响。
  2. **预冻结 16 项研究 / 17 组 Col-0 野生型对比清单（`config/split_manifest.tsv`）**：
     - `soil_discovery`（6 项独立研究，52 样本）：`GSE134945`、`GSE181083`（昼夜时间点配对 `~ timepoint + condition`）、`GSE196602`、`GSE201379`（5d 渐进干旱）、`GSE206890`、`GSE220276`（Bulk1 蛭石 30% SWC）；
     - `soil_external`（2 项 2025–2026 后置独立外部研究，18 样本，完全不在 VanBuren 2026 中）：`GSE222529`（环境 CO2 叶片干旱）、`GSE248433`（6d 地上部干旱）；
     - `mimic_aba`（3 项独立研究，18 样本）：`GSE135607`、`GSE225062`、`GSE236189`；
     - `mimic_mannitol`（3 项独立研究，18 样本）：`GSE60870`、`GSE306047`、`GSE339443`；
     - `paired_plate_sensitivity`（1 项同 SuperSeries `GSE220278` 配对敏感性对照，8 样本）：`GSE289042`（与 `GSE220276` 同研究组，严禁跨训练/测试混用，仅用于同实验室土壤 vs 低水平板对比）；
     - `challenge_non_drought`（3 组对比 / 2 项独立研究，22 样本）：`GSE339580`（200 mM NaCl 盐胁迫 + 39°C 热胁迫）、`GSE311803`（31°C 根尖热适应）。
- **v1.2.1 (2026-11-27，T03 计数整数校验阶段修订，仍未接触任何差异表达或模型结果)**：
  1. T03 严格计数校验检出 `GSE289042_raw_counts.txt.gz` 含 96,933 个非整数 HOMER 多重比对分摊计数（如 `53.5`），按协议铁律拒绝静默取整，将 `GSE289042` 记入 `results/qc/qc_exclusions.tsv` 排除；
  2. 以同研究同 SuperSeries（`GSE220278` / `SG_GSE220276`）中已验证为纯整数原始计数的 `GSE220276_Bulk3`（`GSE220276_Bulk3_RAW_Counts.txt.gz`：`Bulk3_well-watered time 0` 3 重复 vs `Bulk3_Stress_25%` 3 重复，低水平板）替换 `paired_plate_sensitivity` 臂（总计 18 组对比、134 个 Col-0 野生型样本，100% 满足纯整数或显式记录的 RSEM `expected_count` 校验）。
- **v1.2.2 (2026-11-27，T04 小样本自由度统计透明修订，未接触任何机器学习或外部验证模型结果)**：
  1. T04 实测在 $k=6$ 项发现研究下，未修正 Knapp-Hartung $t_5$ 检验对 16,765 个基因做 BH-FDR 后无基因达到 `padj_knha < 0.05`（最小名义 `pval_knha = 2.16e-5`），系小自由度 $t$ 分布重尾所致；而标准 REML Wald $z$ 检验经 BH 校正后检出 330 个显著基因（110 个满足 `padj_reml < 0.05 & |beta| >= 0.5 & direction_concordance >= 0.75`）。
  2. 为兼顾统计透明性与后续可分析性，T04 所有 Meta 表**并列报告 `pval_reml / padj_reml`（REML Wald）与 `pval_knha / padj_knha`（Knapp-Hartung 保守敏感性）**，如实汇报 `padj_knha < 0.05` 为 0 的现象，并以 `padj_reml < 0.05 & |beta| >= 0.5 & direction_concordance >= 0.75` 作为高置信土壤干旱 Meta 基因集合执行 LOSO 敏感性与跨范式方向一致率计算（绝不隐匿 KH 检验结果）。
- **v1.3 (2026-12-06/07，v4 Resource Article 投稿期后置探索与校准扩展 — 明确标记为接触发现集与外部集后的验证/校准增补)**：
  1. 在既有冻结 18 组对比 / 134 样本数据集上新增纯计算资源分析（均基于同一冻结计数矩阵，未修改任何样本划分或纳入标准）：(a) 土壤→模拟胁迫二维迁移几何与精确测量背景下的 `g:Profiler` 通路解剖（`21_v4_novelty_experiments.py`）；(b) 两级极性审计（Tier-1 显著性门控 `CMPAS` + Tier-2 去 10 个经典标志物后的非经典全基因组相关性核验与 10-标志物/`f+` 阈值敏感性）；(c) 零 `NaN` 小-*k* Knapp–Hartung 效能图谱（`21b_polish_e2_e3.py`）；(d) 19,890 表达基因的精确可加方差分解（`m4_additive_mean_variance_decomp.tsv`）、匹配特征数（*p*=6/9/20/100）+ 200 次表达匹配随机 6 基因对照（`m6`）、12 子集留一研究挑战稳定性（`e5d`）、1,000 次昼夜区组置换（`e5f`）、`Soil3_TimeMatched` 时间匹配敏感性（`e5b`）、类别患病率不平衡压力测试（`cCDRI`/`k-TSP-15`/`k-TSP-25` vs `LF-MedCal`）以及真实 18 折留一对比与 15/16 独立研究组 PERMANOVA 敏感性（`c2_true_18fold_loo_permanova.tsv`）。
  2. 软件包升级为 `drought-audit` v2.2.0（新增 `non_canonical_polarity_audit`、`select_study_balanced_ktsp`、`predict_ktsp`、`contrastive_cdri` 与 5 项单元测试），并配套发布 32 页 `Supplementary_Tables_v4.xlsx`、`CITATION.cff`、`LICENSE` 与 `LICENSE_DATA.md`（CC BY 4.0）。

---

## 0. 项目摘要与英文拟题

**英文拟题（候选）：**  
*Evaluating cross-study transferability and methodological leakage in Arabidopsis thaliana drought transcriptomics: authentic soil water deficit versus osmotic and ABA mimics*

**核心产出：**
1. 可审计的拟南芥干旱与模拟胁迫公开 RNA-seq 元数据与研究筛选清单（严格区分真实土壤干旱 vs PEG/甘露醇/ABA 模拟）；
2. 统一参考基因组（TAIR10 / Araport11）与定量流程产出的研究内 DESeq2 效应量与随机效应 Meta 分析结果；
3. **方法学审计基准**：样本级随机切分 / 全数据预筛（Leaky） vs 严格研究级嵌套 LOSO（Leak-Free）的性能虚高与基因选择稳定性量化对比；
4. **跨范式迁移矩阵**：`Soil → Soil`、`Mimic → Soil`、`Soil → Mimic`、`Soil → Non-drought (Salt/Heat/Cold)` 的泛化性能与特异性边界；
5. 带证据分层（Tier A / B / C）的稳健土壤干旱转录特征基因表及完整可复现代码仓库。

---

## 1. 科学问题与研究假设

### 1.1 科学问题
- **Q1（跨研究一致性）**：在严格控制基因型（Col-0）、组织（叶片/莲座叶）与真实土壤干旱处理的独立 RNA-seq 研究中，哪些基因表现出方向一致、效应稳健的转录响应？
- **Q2（范式迁移鸿沟）**：体外模拟胁迫（PEG、甘露醇、ABA）的转录响应与真实土壤干旱的效应量相关性如何？在模拟胁迫上训练的分类器迁移到真实土壤干旱队列时，泛化性能是否显著衰减（以及反向迁移表现）？
- **Q3（方法学泄漏审计）**：相对于严格研究级嵌套 LOSO 验证，文献中常见的「全数据预筛 DEG/Meta 后交叉验证」或「样本级随机切分」会导致多大程度的 AUC / Balanced Accuracy 虚高以及候选基因稳定性失真？
- **Q4（特异性与稳健特征）**：在严格无泄漏约束下筛出的紧凑土壤干旱特征集，能否在完全未见的独立土壤干旱研究上维持有效识别，并多大程度上区分于盐/热/冷等广谱非生物胁迫？

### 1.2 预设研究范围

| 维度 | 主发现与验证队列（Authentic Soil Drought） | 对比与挑战队列（Mimics & Specificity） |
|---|---|---|
| 物种与基因型 | *Arabidopsis thaliana*，主分析仅限野生型 Col-0 | 同左（野生型 Col-0） |
| 数据类型 | bulk RNA-seq（统一 Salmon + tximport 定量） | bulk RNA-seq（同流程定量）；芯片/scRNA 仅作辅助 |
| 组织 | 叶片 / 莲座叶（记录发育期）；幼苗/整株单独分层 | 叶片 / 莲座叶或幼苗（明确标注组织分层） |
| 处理范式 | 真实土壤控水 / 停止浇水（soil drying / water withholding） | 体外模拟组：PEG、甘露醇、脱水、ABA；特异性组：盐、热、冷 |
| 对照要求 | 同研究、同基因型、同组织、时间匹配的正常供水对照 | 同左 |
| 重复数要求 | 主分析每组 ≥3 独立生物学重复（2 重复仅限敏感性分析） | 同左 |
| 终点主张 | 转录响应、跨研究预测泛化与方法学基准（不宣称因果耐旱功能） | 同左 |

---

## 2. 核心规则（铁律，禁止违反）

1. **真实性铁律**：所有 GEO/SRA/BioProject/DOI、样本数、统计值与指标必须通过真实检索与实测计算得到，严禁虚构或将计划写为结果。
2. **防泄漏铁律**：所有依赖标签或样本分布的步骤（DEG/Meta 预筛、低表达过滤、标准化、特征选择、类别权重、超参搜索、分类阈值）在正式无泄漏流程中必须严格封装在对应训练折内部；外部独立研究在看其表现前完成冻结，仅做一次性最终评估。
3. **独立性铁律**：同一独立研究（同一 BioProject 或共享对照的多 GSE）的所有样本必须归入同一验证分组（`study_id`）；技术重复合并为单一生物学样本，禁止把多个 SRR 当作独立重复。
4. **统计规范铁律**：禁止将 TPM/FPKM 四舍五入伪造为 DESeq2 counts；DESeq2 在各独立研究内运行，向 `metafor` 传入未收缩的 `log2FoldChange` 与 `lfcSE`（`REML + knha`）。
5. **诚实汇报铁律**：完整保留并报告阴性结果、研究间异质性（`I²`、`τ²`）及逐研究指标；任何对本协议的偏离必须在本文件顶部记录时间、原因及是否已接触验证集。

---

## 3. 阶段划分与交付验收（T01–T08）

| 阶段 | 核心任务 | 必须产出与验收门槛 |
|---|---|---|
| **T01** | 检索 GEO/SRA/Dryad(VanBuren 2026)/PubMed，逐研究查重、区分真实干旱 vs 模拟胁迫 | `scripts/01_search_metadata.py`、`metadata/studies.tsv`、`metadata/search_log.tsv`、`literature/literature_review.md`、`logs/handoff_T01.yaml` |
| **T02** | 解析 GSM/SRR 样本级元数据、建立主对比并预冻结 Discovery / External / Mimic / Challenge 划分 | `metadata/samples.tsv`、`metadata/contrasts.tsv`、`metadata/exclusion_log.tsv`、`config/split_manifest.tsv` |
| **T03** | 构建 TAIR10/Araport11 Salmon 索引，流式下载并统一定量 + QC（单样本完即清 FASTQ 省磁盘） | `workflow/`、`results/qc/`、`F:\Experiments\arabidopsis-drought\data\quant`、汇总计数与 TPM 矩阵 |
| **T04** | 研究内 DESeq2 差异分析 + 随机效应 Meta 分析（Soil vs Mimic 分层）+ LOSO 敏感性 | `results/deg/`、`results/meta/`（含效应量、FDR、I²、方向一致率与跨范式相关性） |
| **T05** | 方法学审计实验（Leaky vs Leak-Free 嵌套 LOSO）+ 跨范式迁移矩阵 + 特征稳定性统计 | `results/ml/`（逐折样本预测、性能虚高对比表、特征选择频率） |
| **T06** | 冻结最终土壤干旱模型，执行预冻结外部独立验证 + 盐/热/冷特异性挑战 | `results/validation/`（冻结模型清单、外部 ROC/PR、挑战响应表） |
| **T07** | GO/KEGG/GSEA（正确背景集）+ 候选基因证据分层（Tier A/B/C）+ 与 VanBuren 2026 / 阳性参照对照 | `results/enrichment/`、`results/candidates/evidence_table.tsv` |
| **T08** | 自动化论文级制图、统计审计核查、IMRaD 初稿撰写与可复现打包 | `figures/`、`manuscript/`、完整审计清单勾选记录 |

---

## 4. 存储与环境规范

- **E 盘（正式代码与交付物）**：`E:\Projects\arabidopsis-drought`（受 Git 管理；严禁提交原始 FASTQ 或超大中间文件）。
- **F 盘（大文件、缓存与回滚备份）**：`F:\Experiments\arabidopsis-drought`（原始/清洗 FASTQ、临时缓存、回滚备份）。
- **执行环境**：
  - T01–T02 元数据检索与审计：Windows 原生 Python 3.14；
  - T03–T04 RNA-seq 定量与 R/DESeq2/metafor：WSL2 Ubuntu（conda/mamba 环境锁定于 `envs/`）；
  - T05–T08 机器学习、统计绘图与成稿：Python (`scikit-learn`, `pandas`, `scipy`, `matplotlib`) + R。
