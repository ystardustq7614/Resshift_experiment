# E001 返修后独立复验

2026-11-18；结论：**T01～T04 已通过复验；完整验收仍未通过，R01～R02 退回 code。**

当前分支 `codex/exp/e001/test`，HEAD `2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`。从 code 返修工作区无损切回 test，未提交或推送。受测字节与 [code 返修指纹](code_rework_evidence_20261118/hashes.json) 的 10 份文件全部一致；原独立验收文件未改。新证据仅存于 [test_recheck_evidence_20261118/](test_recheck_evidence_20261118/)，旧交接和日志保持原样。

## 执行结果

仓库根、`E:/CondaData/envs_dirs/pytorch/python.exe -B -X utf8`：

| 命令参数 | 结果 |
|---|---|
| `-m scripts.inference.run_recovery_boundary --help` | 退出 0 |
| `-m scripts.analysis.analyze_recovery_boundary --help` | 退出 0 |
| `-m unittest discover -s tests -p test_*recovery_boundary.py -v` | 5 项通过，退出 0 |
| `-m unittest discover -s tests -p test_analyze_noise_amplitude_sweep.py -v` | 1 项通过，退出 0 |
| `-m unittest discover -s tests -p test_e001_acceptance.py -v` | 原 7 项全部通过，退出 0 |
| `-m unittest discover -s tests -p test_e001_recheck.py -v` | 3 项：1 通过、2 FAIL，退出 1 |

原验收与 CLI 见 [verification.log](test_recheck_evidence_20261118/verification.log) 和 [commands.json](test_recheck_evidence_20261118/commands.json)；新增集成验收见 [integration.log](test_recheck_evidence_20261118/integration.log) 和 [integration_command.json](test_recheck_evidence_20261118/integration_command.json)。测试子进程退出码独立记录，采集器成功不代表测试通过。

原四项失败对应的预算快照、目标对应、异常收尾、失效历史门禁均已通过。静态确认动态 HEAD、四数组与命令/退出码、来源指纹及独立分析状态记录已加入。新增成功项真实调用 runner 与 analyzer（仅替换 evaluator 进程和临时数据根），确认自动收尾、analysis.json 指纹和 27 行合并产物闭环，未 mock 掉最终分析。

## 仍需修复

### R01：历史来源指纹只记录，没有核对运行时版本

- 复现：先完成一次 runner → analysis；run.json 已固定历史 CSV 指纹；随后只修改历史 CSV 一行的投影增益，保持所有主键和行数；再次独立分析。
- 实际：未抛错，读取变化后的历史表并产生 `conclusions_valid=true`，把新指纹记入分析；原 run.json 的 `historical_sources.conditions_csv_sha256` 未参与比对。
- 位置：`scripts/analysis/analyze_recovery_boundary.py:611` 读取历史表，`:699` 重新计算指纹但不对照运行记录。旧分析 JSON 同样没有与 run.json 固定指纹比较。
- 影响：同一次运行前后可能产生不同历史指标的有效汇总，来源无法固定。历史文件无需删除、改状态即可触发；未声称当前正式历史表已损坏。
- 最小修复：对 runner 已记录的历史 CSV/分析 JSON 指纹与实际文件进行一致性检查，失败则拒绝标有效；明确自包含旧夹具没有该字段时的约定，不通过更新旧记录绕过校验。
- 测试：`test_analysis_rejects_changed_historical_metrics`，真实链路复现，断言 FAIL。

### R02：仅校验行数，重复键会掩盖缺失样本

- 复现：完整生成一档 9 行指标；把其中一行替换为另一行，保持总行数 9，并在 run.json 中记录对应的真实新指标 hash；再次独立分析。
- 实际：行数/hash 检查均通过，`merge_metrics` 用字典覆盖重复 `(alpha,region,sample_index)`，合并表从 27 行降为 26 行，仍写 `conclusions_valid=true`。
- 位置：`scripts/analysis/analyze_recovery_boundary.py:640` 只检查行数，`:650` 合并；`merge_metrics` 在 `:183`～`:190` 覆盖重复键。
- 影响：样本窗口缺失却获得有效结论，分母与逐样本跨越结果不完整。测试更新 hash 用于表达“生产端合法记录了一个不完整表”，不是模拟绕过已经存在的完整性约束。
- 最小修复：合并前逐档校验主键唯一及精确覆盖预期 alpha、窗口名、0～N−1；对历史六档执行对应检查，合并后核对完整覆盖。保持字典合并逻辑也可以，但不可先去重后把缺行当有效。
- 依据：CODE_PLAN §5 P4 明确要求 `(6+K)×36×3` 行、主键唯一、每个原索引×窗口有记录；属于原定 V5 验收。
- 测试：`test_analysis_requires_complete_unique_sample_keys`，真实链路复现，断言 FAIL。

## 范围与交接

新增 `tests/test_e001_recheck.py` 与本轮证据、交接，维护 TASK、CHANGELOG、tests/实验/文档导航。未修改生产代码、配置、原测试或旧证据。两项失败保留，不标 expectedFailure，不为通过测试放松校验。相同失败未重复尝试。

当前研究与计算条件不变，停止进入 run/analysis，交 code 负责人修复 R01～R02 后单向交回 test 复验。未加载正式 checkpoint、准备正式数组、运行 GPU 推理、整仓测试或视觉验收。小型 fixture 不代表正式模型效果。
