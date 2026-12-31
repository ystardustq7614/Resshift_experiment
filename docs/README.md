# 文档导航

E006 当前任务见[根 TASK](../TASK.md)，协作约束见[根 AGENTS](../AGENTS.md)。E001 见[历史记录](RESEARCH_MAINLINE.md)。

| 材料 | 状态与用途 |
|---|---|
| [E006 动态配噪与波包重组](E006_DYNAMIC_TRAINING_PLAN_ZH.md) | 审阅稿。包含优先方案 C、消融、预算和验收 |
| [v2a 与真实数据说明](E004_DATASETS_ZH.md) | 数据来源、划分、字段和局限 |
| [E004 训练验证与选模](E004_TRAINING_VALIDATION_ZH.md) | 迁入的静态训练、验证和恢复协议 |
| [EXPERIMENT_WORKFLOW](EXPERIMENT_WORKFLOW.md) | 当前协作步骤、派单/返回模板、失败处理及未来实验阶段 |
| [E001 实验定义](experiments/E001/README.md)、[结果复核](experiments/E001/result_verification_20261118_run01/README.md)、[14档直观对比](../visualization/e001_alpha_comparison_20261118/README.md) | E001 历史实验与验收 |
| [WORKFLOW_LESSONS](WORKFLOW_LESSONS.md)、[CHANGELOG](../CHANGELOG.md) | 有证据的问题与改进；实际改动及验证状态，分别维护 |
| [改造计划](workspace_workflow_refactor_plan_20261117.md)、[准备报告](workspace_workflow_execution_preparation_20261117.md) | 保留讨论/准备阶段快照；当前实施授权与进度由 TASK 维护 |
| [执行证据](workspace_workflow_refactor_evidence_20261117_execution/) | 本次唯一保护、迁移、测试与交接证据目录 |
| [整合记录](integration_20261115/README.md) | 历史整合和保护证据；原测试与数值结论不代表本次回归 |
| [研究汇报材料](report_materials_20261114/) | 当前研究材料；本次只补目录说明，不改正文/图/结果 |
| [旧批次分析](das_prediction_analysis_20261031/) | 历史评估快照，不能替代当前六档扫描 |
| [噪声分析计划](dataset_noise_analysis_plan_20261114.md) | 历史条件解释计划，有产物，当前不继续扩展 |

讨论计划、准备报告和旧任务保留原阶段文字与旧路径；旧文件位置按执行证据中的 migration_manifest.json 追溯，不将历史根脚本链接冒充当前入口。内层 [DATASET_AUDIT_TASK](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/DATASET_AUDIT_TASK.md) 标为“历史任务，有返修交付，本次未逐项重验”，不因发现任务书重新执行。

## 功能目录覆盖

本表由主 agent 统一维护。每个维护源码目录有自身 README；无维护源码的资源/结果目录可按下表明确覆盖。当前 rg 可见树为 35 份 README（含 offline 的 README.txt），不声称遍历了全部 ignored 资产。

| 目录 | 说明位置与角色 | 覆盖方式 |
|---|---|---|
| 根 | [README](../README.md)，总导航及主要入口 | 自身；data/、outputs/、runs/ 资产由根说明，若新增维护脚本须补局部说明 |
| scripts/ | [README](../scripts/README.md)，四类模块入口导航 | 自身 |
| scripts/training/ | [README](../scripts/training/README.md)，训练与恢复 | 自身 |
| scripts/preparation/ | [README](../scripts/preparation/README.md)，对照和sample0准备 | 自身 |
| scripts/inference/ | [README](../scripts/inference/README.md)，评估和批量调度 | 自身 |
| scripts/analysis/ | [README](../scripts/analysis/README.md)，保存结果分析 | 自身 |
| data_io/ | [README](../data_io/README.md)，只读配对数据模块 | 自身，不是数组目录 |
| models/、configs/、tests/ | [模型](../models/README.md)、[配置](../configs/README.md)、[测试](../tests/README.md) | 各有自身说明 |
| visualization/ | [README](../visualization/README.md)，图库和结果模式 | 自身；无独立脚本的生成目录及原有sample0/sample6/no_title资源由明确模式覆盖 |
| visualization/scripts/、tests/ | [脚本](../visualization/scripts/README.md)、[测试](../visualization/tests/README.md) | 各有自身说明 |
| 四个独立noise_only脚本目录 | [global_and_tail](../visualization/noise_only_global_and_tail_20261112/README.md)、[local_comparisons](../visualization/noise_only_local_comparisons_20261112/README.md)、[wavefields_1s](../visualization/noise_only_wavefields_1s_128ch_20261112/README.md)、[wavefields_after6s](../visualization/noise_only_wavefields_after6s_20261112/README.md) | 各有自身说明；内部生成资源由对应说明覆盖 |
| visualization/paper_figure_references/、waveforms/ | [参考图](../visualization/paper_figure_references/README.md)、[波形](../visualization/paper_figure_references/waveforms/README.md) | 复用两份现有说明 |
| docs/ | [本文](README.md)，文档状态和覆盖索引 | 自身；docs/figures/ 仅图像资源，由本表覆盖 |
| docs/experiments/、E001/ | [E001](experiments/E001/README.md)，当前实验定义及阶段交接入口 | E001自身；experiments为实验记录容器 |
| docs/das_prediction_analysis_20261031/ | [README](das_prediction_analysis_20261031/README.md)，历史统计源码及结果 | 自身 |
| docs/integration_20261115/ | [README](integration_20261115/README.md)，历史整合与写出边界 | 自身，不改旧验证JSON/CSV |
| docs/report_materials_20261114/ | [README](report_materials_20261114/README.md)，当前汇报材料 | 自身；recovery_locations、figures_recovery 及 region_labels 纯结果由其覆盖 |
| DAS_Semisynthetic_Test/ 及内层 | [外层](../DAS_Semisynthetic_Test/README.md)、[数据项目](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/README.md) | 各有自身说明；正式 dataset/ 只读，由内层说明，不新增文件 |
| 内层 scripts/、tests/ | [脚本](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/README.md)、[测试](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/tests/README.md) | 各有自身说明；outputs 为历史产物 |
| 内层 environment/、examples/ | [环境](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/environment/README.md)、[样例](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/examples/README.md) | 各有自身说明，与正式数组地位区分 |
| draft/、scripts/ | [草稿](../draft/README.md)、[生成脚本](../draft/scripts/README.md) | 各有自身说明；fonts/ 字体资源由上级覆盖 |
| 261023_Leizheng_resshift/、models/ | [保留实现](../261023_Leizheng_resshift/README.md)、[模型](../261023_Leizheng_resshift/models/README.md) | 各有自身说明；无可见测试源码的 tests/ 由上级覆盖，不编造入口 |
| matplotlib_offline_py310_linux/ | [README.txt](../matplotlib_offline_py310_linux/README.txt)，离线依赖 | 复用；wheels/ 第三方资源由上级覆盖 |
| figures/、backups/ | 根导航及本表 | 纯图像/原件角色；原件只读保留，不批量新增或改写说明 |

.git/、IDE 与缓存目录排除，不属于功能目录。新执行证据目录保存本任务产物，由 TASK/交接链接，不是新的维护源码入口。
