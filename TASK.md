# 当前任务

任务编号：WF-20261117；阶段：已完成，改造及相关记录纳入本地提交。用户于 2026-11-17 授权开始执行工作区目录与协作流程改造，于 2026-11-18 追加本地提交授权。

工作区 E:/VS project/261023_Yuqing_Resshift_expertiment；分支 codex/recovery-boundary-integration；起始 HEAD b6c906c61d2179f33b6f48bd81e552bd0f3ff72a。原 6 份修改和 4 个未跟踪目录已独立提交为 18fe7ce，本轮改造、讨论计划及准备报告另行提交。实施阶段未暂存或提交；后续按追加授权整理本地提交，不切分支、创建 worktree、推送或执行服务器任务。

目标：完成文档职责分工、指定 11 个根文件归位、必要导入/路径/测试适配及功能目录说明。研究条件遵循 [研究定义](docs/RESEARCH_MAINLINE.md)；不改模型、指标公式、seed 顺序或数据归一化，不加载正式 checkpoint、运行训练或 GPU 推理。

必读：[AGENTS](AGENTS.md)、[计划](docs/workspace_workflow_refactor_plan_20261117.md)、[准备报告](docs/workspace_workflow_execution_preparation_20261117.md)、[协作流程](docs/EXPERIMENT_WORKFLOW.md)及涉及目录的 AGENTS/README。计划和准备报告保留阶段性原文，当前实施范围以本任务及最新用户指令为准。

## 分工与写入责任

| 包 | 负责人 | 允许写入及状态 |
|---|---|---|
| M0 保护 | 主 agent | 新 backups/workspace_refactor_20261117_execution/ 及唯一新证据目录；原字节保护、基线测试完成 |
| M1/M5 公共入口与复核 | 主 agent | 根 AGENTS/README/TASK/CHANGELOG，docs/README、EXPERIMENT_WORKFLOW、WORKFLOW_LESSONS，integration README 必要入口说明；完成，不改研究材料 |
| M2 源码迁移 | script_migration_preparation | 准备报告第 3 节 11 文件的旧/新路径、必要包标记及列明 4 个辅助脚本；完成，不写 tests 或公共文档 |
| M3 测试 | 主 agent | 准备报告第 3 节列明 7 个 tests 文件；导入/mock及最小来源解析/模块调度用例完成，根34项与绘图9项通过 |
| M4A/B 核心、数据和保留实现说明 | docs_workflow_preparation | 准备报告第 5.2 节 M4A 的 9 份及 M4B 的 8 份 README 完成；已按稳定接口复核 |
| M4C 图与历史说明 | validation_provenance_preparation | 准备报告第 5.2 节 M4C 的 11 份 README 完成；不写 integration README，不改图/CSV/JSON/研究文案 |

公共日志和索引只有主 agent 写。执行者按文件交接，不以共享目录为由改别人的文件。以上实际角色可串行接手，身份变化先更新本表。

## 验收、预算与停止

验收：模块导入和九入口 --help，根/绘图相关单元测试及现有玩具 CPU 15 步回归，mock 两 runner 的模块/cwd/失败停止/拒覆盖，严格源码解析，原材料和 61 份历史元数据保护核对，README 覆盖/链接及流程场景走查。命令见准备报告第 7 节。

计算仅限相关 CPU/toy 检查，不重算全量正式数组。每包完成即返回命令、退出码、实际受测文件指纹及未验证项。连续两轮同类失败无新证据停止重复并交主 agent；发现需改模型、正式资产、研究判据或外部权限时停止扩大。

证据唯一位置：[执行证据目录](docs/workspace_workflow_refactor_evidence_20261117_execution/)。其中 protection_snapshot.json 是本次保护清单；后续迁移、验证及验收报告放在同目录。独立历史 metric 源码 hash 未定位，保留准备报告第 4 节的缺口，不篡改旧 JSON 或据此自动重跑。

## 验收与交接

唯一完整结果：[acceptance.md](docs/workspace_workflow_refactor_evidence_20261117_execution/acceptance.md)。九模块 help、data_io 导入和 torchrun 模块选项检查通过；21个可见源码目录都有 README，维护文档314个本地引用有效。61份历史元数据及25份无需适配的原有材料 hash 不变；另两份原文件只做约定增量修改，原字节副本已保护。

剩余限制：独立历史 metric hash 未定位；未执行正式训练/推理、真实多卡、服务器命令或全量数组复核。后续研究需另立实际任务，不自动建立消融分支或重启旧审计。当前无实施阻塞，不需要继续本轮改造。
