# E001 R01～R02 修复后独立验收

2026-11-18；结论：**通过本轮 CPU/mock 独立验收。原 T01～T04 与 R01～R02 均已通过复验，本次未发现新的阻塞项。**

分支 `codex/exp/e001/test`，HEAD `2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`，改动未提交。实际受测字节以 [input_manifest.json](test_r01_r02_evidence_20261118/input_manifest.json) 的配置、生产模块和测试文件 SHA-256 为准；测试期间与结束后再次核对一致。旧 code/test 交接和失败证据均保留原样，本记录更新当前验收结论。

## 验证与证据

仓库根使用 `E:/CondaData/envs_dirs/pytorch/python.exe -B -X utf8`：

| 命令参数 | 结果 |
|---|---|
| `-m scripts.inference.run_recovery_boundary --help` | 退出 0 |
| `-m scripts.analysis.analyze_recovery_boundary --help` | 退出 0 |
| `-m unittest discover -s tests -p test_*recovery_boundary.py -v` | 5 项通过，退出 0 |
| `-m unittest discover -s tests -p test_analyze_noise_amplitude_sweep.py -v` | 1 项通过，退出 0 |
| `-m unittest discover -s tests -p test_e001_acceptance.py -v` | 7 项通过，退出 0 |
| `-m unittest discover -s tests -p test_e001_recheck.py -v` | 3 项通过，退出 0 |

合计 16 项测试全部通过。完整日志：[verification.log](test_r01_r02_evidence_20261118/verification.log)；命令和真实子进程退出码：[commands.json](test_r01_r02_evidence_20261118/commands.json)。无失败被 expectedFailure/skip 隐藏。

额外只读检查正式历史条件表：648 行精确覆盖六档×三窗口×36 原索引，无重复、缺失或额外主键；旧独立分析状态仍为 completed / conclusions_valid=true。见 [historical_schema_check.log](test_r01_r02_evidence_20261118/historical_schema_check.log)。未重扫原始数组、预测或 checkpoint。

## 修复核对

- R01：`run_analysis` 对照 run.json 中 `historical_sources` 的历史分析 JSON/条件 CSV 指纹，缺字段或不匹配均拒绝；历史 run.json 有指纹时也核对。原“真实调度后修改历史表”的独立复现现已通过，拒绝变化来源。
- R02：`validate_metrics_primary_keys` 检查精确的 alpha、region、sample_index 集合与唯一性；历史表、新档位及最终合并分别校验。`merge_metrics` 不再覆盖重复键；完整性检查先于创建分析输出目录。原“行数/hash正确但重复/缺失键”的独立复现现已通过。
- 正常流程：真实 runner→analyzer 收尾仍通过，自动分析有效状态、27 行小夹具产物与 analysis.json 指纹一致。
- 影响复验：原 V5 自检夹具已补齐完整历史窗口/样本行及来源 hash，保留并新增篡改/重复主键拒绝检查；两份独立 acceptance/recheck 测试文件相对上一轮均未变化，原断言没有放松。

本次只检查实现、运行验收及维护记录，未修改生产源码、配置或测试。新增本交接和唯一证据目录，更新 TASK、CHANGELOG 和导航，格式检查另见 [format_check.log](test_r01_r02_evidence_20261118/format_check.log)。

## 交接与限制

本轮 test 验收完成，当前停留 test 分支；后续按实验流程交接实际受测字节。没有启动正式输入准备、GPU 推理、训练、整仓测试或视觉验收，没有提交或推送。本结论限于所列契约与 CPU/mock 检查，不替代正式运行完成/产物有效性或恢复边界的研究结论。
