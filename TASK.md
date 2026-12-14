# 当前任务 · E005

比较全场 MSE、主体加权和主体加弱波包加权在 DAS 半合成 v2a 上的差异，重点观察低 SNR 弱波包的误差和幅值保留，并检查全场、强波包、后续窗和背景的变化。

| 项目 | 当前状态 |
| --- | --- |
| 分支与工作区 | `codex/exp/e005/code`，独立 worktree `E:/VS project/261023_Yuqing_Resshift_e005` |
| Git 基线 | `b746bcb504528cd983b190fff15d0cc0d08d9bb6`。该提交之后的 E004 适配来自 E004 工作树的逐文件副本 |
| 本阶段 | 已完成 v2a 训练集区域标注（`outputs/experiments/E005/regions_v1/`）、区域加权损失实现、A/B/C 三组配置与本地验收（根回归 75 项中 73 通过、2 跳过，Group A 与 E004 基线逐位一致）。服务器双卡试跑、正式训练与评估待授权启动 |
| 下一阶段入口 | [执行手册](docs/E005_REGION_WEIGHTED_EXECUTION_ZH.md) · [研究方案](docs/E005_REGION_WEIGHTED_PLAN_ZH.md) · [本地验收报告](outputs/experiments/E005/local_acceptance_20261214/acceptance_report.md) |
| 输出根目录 | `outputs/experiments/E005/`。提交或跨机交接时单独同步数据和产物并核验哈希 |

E004 数据读取、训练配置、训练验证、推理评分及相关测试随本次迁移进入 E005。Swin U-Net、扩散实现和波包生成参考沿用 Git 基线。正式实验按执行手册固定输入、方法和验收。根 TASK 与变更记录由主 agent 独占。

只读原始数据位于 `E:/VS project/261023_Yuqing_Resshift_expertiment/DAS-Data/`，使用其中的 `das_semisynthetic_v2a` 和 `real_denoising_test_marked`。E004 的首轮模型与报告在 `E:/VS project/261023_Yuqing_Resshift_e004`，仅作为已有结果参考。见 [v2a 与真实数据说明](docs/E004_DATASETS_ZH.md)和 [E004 波包分析报告](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/analysis_run01_20261204/report.md>)。
