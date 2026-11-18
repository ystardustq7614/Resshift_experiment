# E001 独立 test 阶段交接

2026-11-18；结论：**未通过，生产问题退回 code 阶段**。本轮测试工作完成，尚不具备进入 run 的条件。

分支 `codex/exp/e001/test`，从 `codex/exp/e001/code` 携带未提交交付创建；HEAD 仍为共同基线 `2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`。未提交、推送。实际受测实现由 [input_manifest.json](test_evidence/input_manifest.json) 的逐文件 SHA-256 标识，不能仅用 HEAD 代表新增实现。

## 验证结果

唯一完整证据目录：[test_evidence/](test_evidence/)。命令均使用 `E:/CondaData/envs_dirs/pytorch/python.exe -B -X utf8`，在仓库根执行。

| 命令参数 | 结果 | 证据 |
|---|---|---|
| `-m scripts.inference.run_recovery_boundary --help` | 退出 0 | [baseline.log](test_evidence/baseline.log) |
| `-m scripts.analysis.analyze_recovery_boundary --help` | 退出 0 | 同上 |
| `-m unittest discover -s tests -p test_*recovery_boundary.py -v` | 原 5 项通过，退出 0 | 同上 |
| `-m unittest discover -s tests -p test_analyze_noise_amplitude_sweep.py -v` | 1 项通过，退出 0 | 同上 |
| `-m unittest discover -s tests -p test_e001_acceptance.py -v` | 7 项：3 通过、3 FAIL、1 ERROR，退出 1 | [independent.log](test_evidence/independent.log) |

命令的结构化参数和退出码另见 [baseline_commands.json](test_evidence/baseline_commands.json)、[independent_command.json](test_evidence/independent_command.json)。日志采集器正常退出不代表其测试子进程通过；子进程退出码已单独保存。

独立通过项：V3 实际执行全部八档、顺序与去重；假时钟分别推进推理和指标计算，验证完整周期纳入预算；V5 差异化窗口得到不同的已知相对 L2，验证零能量和跨越后回落的相邻端点。沿用原 V1/V2/V4 自检，不修改其夹具和断言。

## 已复现问题及 code 修复交接

| 问题 | 复现与实际结果 | 原定契约及修复落点 |
|---|---|---|
| T01 预算覆盖值未记录 | `test_v3_budget_override_recorded`：配置 240 分钟，调用覆盖为 200；返回快照仍为 240，断言 FAIL | CODE_PLAN §6 要求实际覆盖值进入配置快照；runner 的预算读取与最终记录 |
| T02 保存目标与准备数据不一致仍被接受 | `test_v3_saved_target_must_match_prepared`：mock evaluator 正常输出四数组与 JSON，但保存 target 加 1；runner 完成八档并记 completed，断言 FAIL | CODE_PLAN §4 P2.3、§5 P3 要求核验保存输入/目标对应关系，再计算指标及登记完成；runner 当前改读准备数组而未验证保存目标 |
| T03 指标异常绕过失败收尾 | `test_v4_invalid_prediction_records_failure_and_finalizes`：首档 prediction 时间长度由 8 改为 7；Shape mismatch ValueError 直接逸出，测试 ERROR，未返回 failed 记录 | CODE_PLAN §6 要求指标计算失败停队列并收尾；runner:445 之后的核验、指标计算及写出在 subprocess try/except 外 |
| T04 独立分析接受失效历史 | `test_v5_independent_analysis_rejects_invalid_history`：历史分析标为 invalidated/false，旧指标表完整；独立分析未拒绝并生成 valid 结论，assertRaises FAIL | CODE_PLAN §5 要求取旧独立分析有效状态并记录路径/hash；analyzer:589 仅解析路径，未读取有效状态 |

所有复现仅使用临时目录、dummy checkpoint 字节和 mock evaluator，未加载权重。调度夹具使用三个小样本与三个同名缩小窗口，实际指标和候选算法未被替换；这验证契约，不验证正式模型数值。

静态补充：runner:530 将 git_commit 硬编码为冻结基线；后续提交会记录错误实际 HEAD。P2 要求的每档完整命令、四数组指纹及独立分析状态记录也尚不完整。此处为静态发现，不计作新增执行失败数量。

## 变更、限制与下一负责人

新增独立测试 `tests/test_e001_acceptance.py`；维护 TASK、CHANGELOG、tests README 和实验 README；新增本交接与 test_evidence。原 code_handoff、code_evidence、生产代码、配置及原测试均未改。[result.json](test_evidence/result.json) 记录原受测文件指纹一致与新增测试指纹。

本轮失败测试保留为真实失败，未使用 expectedFailure 或放松完整性要求。未穷举原计划所有排列；已有四个契约问题足以判定当前实现未通过，未重复尝试相同失败。未跑整仓测试、正式输入准备、真实 checkpoint/GPU 推理或视觉验收。

下一负责人为 code 实现负责人：在 code 阶段处理 T01～T04 和上述明确记录契约；修复后交回实际文件指纹与结果，test 阶段按影响复验。本阶段不暗改生产实现，不自行切回 code 或进入 run/analysis；旧代码阶段自检通过记录保留原历史含义。
