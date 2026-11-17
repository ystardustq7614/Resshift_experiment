# WF-20261117 验收与交接

日期：2026-11-17（北京时间）。状态：**完成，本地未提交**。

基线与实际工作版本：codex/recovery-boundary-integration，HEAD b6c906c61d2179f33b6f48bd81e552bd0f3ff72a 加本次未提交工作树。没有切分支、创建 worktree、暂存、提交、推送或改动旧工作区。用户授权为本地目录及协作流程改造；没有据此运行正式实验。

后续状态（2026-11-18）：用户追加本地提交授权；原有研究文案及图件修订独立保存为 18fe7ce，本轮改造及本条状态纳入包含本文的本地提交。下文及 JSON/日志保留实施验收时的工作版本与状态；当前状态见 [TASK](../../TASK.md) 和 [CHANGELOG](../../CHANGELOG.md)，未推送。

这是唯一完整实施报告；[TASK](../../TASK.md)、[CHANGELOG](../../CHANGELOG.md)及目录说明链接此处或本证据目录，不再另存相同子报告。[计划](../workspace_workflow_refactor_plan_20261117.md)及[准备报告](../workspace_workflow_execution_preparation_20261117.md)保留各自阶段快照。

## 结果与文件责任

| 包/工作版本 | 状态、交付与主复核 |
|---|---|
| M0 / v1，主 agent | 完成。原11份源码、原27份材料存入新保护目录；旧setup evaluator按已核对Git对象的CRLF字节单独保存；61份历史元数据建hash快照。迁移前根31项/绘图9项通过 |
| M1/M5 / v1，主 agent | 完成。根AGENTS/README/TASK/CHANGELOG、docs导航/WORKFLOW/LESSONS、integration README的必要入口说明；职责去重、旧任务状态和场景走查完成 |
| M2 / v1，script_migration_preparation | 完成。11文件归位、5个新增空包标记、4ROOT、2runner模块启动、4辅助文件。主agent复核CLI参数AST、函数差异、源码diff及严格来源解析；未改数值逻辑 |
| M3 / v1，主 agent | 完成。7个测试文件适配；补2项来源解析测试与1项full runner调度测试，增强既有sample0调度断言。根34项/绘图9项通过 |
| M4A/B / v1，docs_workflow_preparation | 完成。17份README，16新增、1份增量；核查实际维护文件及159个本地链接。主agent纳入全体文档链接与源码目录覆盖检查 |
| M4C / v1，validation_provenance_preparation | 完成。11份README，9新增、2份增量；37个本地链接及相关源码文件覆盖静态检查通过。未改图或历史结果 |

必读与写入范围均按 TASK、准备报告及适用 AGENTS 派发；公共日志和索引由主 agent 独占。源码/测试分工串行交接，两文档包只写各自README，未争写公共文件或另开用户对话。

## 迁移与行为保护

精确旧新路径、原/新hash及原件位置见[migration_manifest.json](migration_manifest.json)，源码最小差异见[source_migration.diff](source_migration.diff)。新入口位于 scripts/{training,preparation,inference,analysis}；复用数据模块位于 data_io。11个旧根路径均已不存在，没有转发副本；Git未暂存状态中的旧路径D和新目录??代表本次有意迁移，不是未保护的丢失。

- 所有CLI add_argument AST保持一致。trainer、evaluator、dataset和control指标的函数体未改；其余函数差异仅准备示例命令、runner启动路径/模块及analyzer源码位置解析。
- 两runner保留原参数及顺序、cwd=仓库根、失败停止、拒绝覆盖和完整性检查。mock用临时toy文件/广播数组验证固定shape和调度路径，子进程不实际执行。
- evaluator、control analyzer、dataset和包标记仅移动不改字节；没有据迁移预判全部hash变化。新运行源码清单指实际实现，历史来源按原hash定位。
- saved_source_path只对.py增加显式新位置/归档候选；输入数组变化不能靠旧归档掩盖。11路径的原hash/新hash解析22项，历史7个路径/hash对、6种内容及setup evaluator匹配均通过，见[source_provenance_checks.json](source_provenance_checks.json)。
- [保护快照](protection_snapshot.json)中的61份历史JSON/CSV/manifest全数未变。原27份材料中的25份无需适配，当前hash保持；root README保留原用户内容并增量更新导航/命令，恢复定位脚本仅两处约定替换，其余原有修改逐字节保留。全部38份保护副本hash正确。
- 原始数组、正式checkpoint、模型/配置实现、历史run/analysis JSON、setup_manifest、旧CSV/图和旧源码归档没有写入。未用旧verify_integration.main重算648组或写回历史产物。

本次保护目录是 backups/workspace_refactor_20261117_execution/，旧完整备份和weak_signal目录保持原样。恢复应先在新位置核对所需字节，不对当前工作区硬重置。

## 实际验证

以下命令从仓库根使用 E:/CondaData/envs_dirs/pytorch/python.exe；完整输出就在本目录。测试受测字节由validation.json记录，HEAD本身不包含这些未提交迁移。

| 检查 | 命令及结果 | 日志 |
|---|---|---|
| 迁移前根套件 | python -B -X utf8 -m unittest discover -s tests -v；31项，exit0 | [baseline_root_tests.log](baseline_root_tests.log) |
| 迁移前绘图套件 | python -B -X utf8 -m unittest discover -s visualization/tests -v；9项，exit0 | [baseline_visualization_tests.log](baseline_visualization_tests.log) |
| 迁移后根套件 | 同根套件命令；34项，exit0，包含临时玩具checkpoint的CPU 15步采样回归 | [migrated_root_tests.log](migrated_root_tests.log) |
| 迁移后绘图套件 | 同绘图命令；9项，exit0 | [migrated_visualization_tests.log](migrated_visualization_tests.log) |
| 模块启动 | 九个新命令逐一 python -B -X utf8 -m 模块 --help；全部exit0 | [entrypoint_checks.json](entrypoint_checks.json)及help_*.log |
| 数据导入 | python -B -X utf8 -c 'from data_io.das_dataset import PairDataset'；exit0 | entrypoint_checks.json |
| 多卡入口语法 | python -B -X utf8 -m torch.distributed.run --help；exit0，确认--module选项；未启动worker | [torchrun_help.log](torchrun_help.log) |
| 文档 | 38份维护Markdown的314个本地引用有效；交接本文另17个引用有效；21个可见Python源码目录均有自身README；当前可见README共34份含TXT | [document_checks.json](document_checks.json) |
| 范围/空白 | 指定改动文件git diff --check，exit0；新文档另作静态链接/空白核查 | validation.json |

历史55项测试记录保留原样，本次43项=34根+9绘图；没有改数据审计实现，因此未为目录迁移重跑其15项。九入口help和来源自检不是额外单元测试数量。CLI参数、默认资产根及旧源码对应关系经静态检查，未据help通过承诺真实训练/推理可用。

## 文档、流程与复盘验收

[docs/README](../README.md)维护功能覆盖及资源排除：dataset只读；纯生成结果、字体、wheel和图由明确上级覆盖；.git、IDE和缓存不列功能目录。保留实现tests无可见测试源码，未编造测试命令。ignored资产全树未逐文件审计；若新增维护脚本，需补局部README。

流程场景走查结果：

- 发现旧审计任务：索引为历史有交付、本次未逐项重验，不自动执行。
- 两人要写同配置：先指定单一负责人再串行，不双写；公共TASK/CHANGELOG本次已主agent独占。
- 两轮同类失败无新证据：返回分类及证据，由主agent重审任务；真实完整性断言不得放松。
- 分析产生新假设：进入候选任务，不自行训练；应用阈值仍未确认。
- 受测版与实际运行版不同：按影响重新验证；run完成、产物完整、分析有效分开登记。
- 旧源码路径移除：按迁移清单和预期hash选保护原件；默认资产不得落入scripts。
- 同一问题需日志/复盘：CHANGELOG记改动，LESSONS记证据/修正/预防，完整交接只保存本文。

LESSONS只纳入可核实历史审计、分析状态管理及已有来源缺口，不把假想协作风险或分歧写成用户错误。未来消融code/test/analysis及可选run仅写入流程，本次未创建分支或实验任务。

## 偏差、问题与未验证项

没有范围扩大或遗留测试失败。M0首次表格读取范围过宽，在写入前遇到FileNotFoundError；限定到准备报告附录后通过，未写错文件。M4文案一度把full准备写成六档，复核实际MIDDLE_ALPHAS后修正为四个中间档加复用两端点。普通调试未扩成归责复盘。

独立历史metric hash b8cc89ed15a168f7c30fa71b7304781cb473e4fb8c19c38510d927c3c4871996仍未定位；这是既有证据缺口，未改旧字段或宣称全部源码齐全，也未据此使历史分析失效。详见准备报告及[LESSONS L003](../WORKFLOW_LESSONS.md)。

未验证：正式训练/推理、真实多卡、服务器外部启动、正式数组/权重当前hash、全量结果数值复核、ignored资产全树、旧图精确重现和跨平台字体。没有为本次目录改造启动这些工作。

## 交接

本轮范围已完成，无阻塞；当前所有变更保留在原本地分支且未提交。后续使用模块入口与局部README，实际实验另立TASK并确认窗口/应用判据/预算；不自动推送、建立阶段分支或重启历史任务。需要提交或服务器运行时以对应用户指令为准。
