# 已核实问题与流程改进

这里只记录有证据的事件；普通改动见[CHANGELOG](../CHANGELOG.md)，操作步骤见[WORKFLOW](EXPERIMENT_WORKFLOW.md)。本次交接及完整验证仅存[执行证据目录](workspace_workflow_refactor_evidence_20261117_execution/)。

## L001 · 2026-10-25 历史审计：计数与校验需要来自实际输入

关联任务：历史 DATASET_AUDIT_TASK；类型：实现及验收。任务书 §0.2 记录：以小数组替代读取后，错误 shape 未被拒绝，36 个元素被计成 3,145,728；缺目录也曾被当作零样例而不报错。该证据来自[历史返修任务](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/DATASET_AUDIT_TASK.md)，不是本次复现。

影响：错误输入可能获得误导性的扫描量或通过状态。历史交付的 integrity.json 为 PASSED，validation.md 记录 15/15；相应失败用例保留在[审计测试](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/tests/test_audit_dataset.py)。本次不逐项重验，也不扩大为所有历史缺陷已完全排除。

改进：校验 shape/元数据及必需文件，扫描量由实际数组属性计算；失败、跳过、发现和成功分别登记。预防措施落在数据项目 scripts/tests README 的验证说明，以及 WORKFLOW 的失败分类和真实完整性约束。状态：历史有返修交付，本次仅登记证据；人员归因未确定。

## L002 · 2026-11 历史分析：运行完成与结论有效分开

关联任务：weak_signal_controls 与全36样本扫描；类型：分析状态管理。旧 outputs/weak_signal_controls_20261112/analysis_20261112.json 明确记录 invalidated、conclusions_valid=false；其 invalidation_reason 要求完成全部36样本、六档推理及完整性检查。后续 all36 analysis_20261113/analysis.json 单独记录 completed 与 conclusions_valid=true。

影响：仅凭 run.json 或旧汇总，无法替代独立分析有效性。证据及当前使用边界见[研究定义](RESEARCH_MAINLINE.md)和[历史任务复核](integration_20261115/analysis_task_audit.md)。没有证据据此判断曾由谁错误发布或解释结果。

改进：WORKFLOW 的验收步骤分别登记运行、产物和分析有效性；导航保留旧失效标记并指向独立有效分析。状态：已明确使用规则；本次未重算正式结果。

## L003 · 2026-11-17 溯源准备：独立脚本 hash 缺少路径

关联任务：PREP-20261117 / WF-20261117；类型：证据链缺口。全量 analysis.json 的 metric_computation_script_sha256 为 b8cc89ed15a168f7c30fa71b7304781cb473e4fb8c19c38510d927c3c4871996，未记录对应路径。在准备报告列明的当前源码、既有归档及已查 Git 候选中未匹配；尚未遍历全部外部备份。详见[准备报告第4节](workspace_workflow_execution_preparation_20261117.md)。

影响：不能宣称全部历史源码版本齐全；带路径的来源核对并不覆盖该独立字段。此缺口不是本次迁移产生，也不足以单独判定历史数值无效。

改进：本次迁移清单同时记录旧/新路径、hash 与原件位置；WORKFLOW 要求保存匹配旧字节并按 hash 严格选择。不得改旧字段或接受不同代码冒充原件。状态：未定位，保留缺口；完整搜源是独立后续任务，不自动触发正式重算。
