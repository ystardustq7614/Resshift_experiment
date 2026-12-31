# 保存结果分析

本目录只分析已有数组与元数据，不加载 checkpoint 模型做推理；仍会读取大量保存数组、计算指标并写产物。恢复判据由[研究定义](../../docs/RESEARCH_MAINLINE.md)维护。

| 文件 | 职责、依赖与写出 |
|---|---|
| [analyze_control_results.py](analyze_control_results.py) | 读取 clean_only/noise_only/noisy_baseline 三组36样本结果；计算 `signal_metrics`、`noise_metrics` 与来源 hash，写 `--output` JSON；指标函数由扫描分析复用 |
| [analyze_noise_amplitude_sweep.py](analyze_noise_amplitude_sweep.py) | sample0 六档结果的全场/局部指标、逐道表、图与报告；复用 evaluator SSIM、control 指标、prepare digest 和 result_paths；核对运行/准备及 evaluator 历史 hash |
| [analyze_full_noise_amplitude_sweep.py](analyze_full_noise_amplitude_sweep.py) | 全36×六档的逐样本/区域指标、聚合、趋势、图和报告；复用 sample0 指标；读取旧 sample0 分析中的方法文案、`_math` 和 renderer，以 Node 渲染报告 |
| [analyze_recovery_boundary.py](analyze_recovery_boundary.py) | E001 专用分析器；提供逐档指标切窗计算供 runner 调用；独立 CLI 合并旧六档与新档位，导出 `per_sample.csv`、`summary.csv`、`crossing_intervals.csv`、趋势图及 `report.md` |
| [score_e004.py](score_e004.py) | E004 校验评分包装入口；`synthetic` 强制要求并核对 `SHA256SUMS.csv`（含 `load_score_synthetic.py`、`metrics.py`、`family_metadata.json` 等运行依赖）、评估产物、manifest/families 真值构造及 `sample_mapping` 后调用 v2a `load_score_synthetic.py` 并导出含 `pair_id`/`family_id`/`target_snr_db` 的 `verified_scores.jsonl` 与 `scoring_summary.json`；`real` 核对 `inference_metadata.json` 完成状态、输入/预测 SHA-256、`SHA256SUMS.csv`（含 `load_score_real.py`、`metrics.py`、`attention_marks.json`、`cut_*.npz`）及逐行重建的原始上下文后再调用 `load_score_real.py score` |
| [verify_e004_controls.py](verify_e004_controls.py) | E004 噪声强度与信号位置对照独立全量数据验收器：不调用 `prepare_e004_controls` 构造函数，直接重读只读 v2a 源文件与磁盘数组，逐家族逐条件核对 96 家族、1728 逻辑记录、基线精确相等、固定背景噪声、SNR 与窗口截断并输出 `verification/` 报告 |
| [score_e004_controls.py](score_e004_controls.py) | E004 对照预测验收与评分入口：核对 `predictions/inference_metadata.json` 与全部 64 条 FP32 预测身份后，复用 v2a `metrics.py` 计算 `main`/`front`/`following_common`/`common_window`/`full_record` 逐样本与配对比较表 |
| [__init__.py](__init__.py) | 无副作用包标记 |

从仓库根目录查看参数：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_control_results --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_noise_amplitude_sweep --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_full_noise_amplitude_sweep --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_recovery_boundary --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.score_e004 --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.verify_e004_controls --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.score_e004_controls --help
```

control 使用 `--results`、`--output`；两个 sweep 使用 `--results`、`--output-dir`。默认均指向原 `outputs/...20261112/20261113` 历史位置，不能直接运行默认分析作为目录验收。显式选择新的输出文件/目录；已有目标会拒绝。control 默认路径、用户传入相对路径按当前工作目录解释，两个 sweep 的默认 ROOT 按仓库定位。

旧纯噪声汇总已 invalidated，其去除率不再作为有效结论；该历史分析器的存在不恢复其旧结论。当前证据应核查全36独立 analysis 的 completed 和 conclusions_valid，不把 run 完成当分析有效。ΔSNR 只表示相对输入收益；相对L2≥1只作数学参照，不是应用阈值。

历史元数据路径通过 [result_paths.py](../../visualization/scripts/result_paths.py) 解析，源码必须命中预期 hash 的实现或原件，当前输入变化不能靠归档绕过。迁移不重写旧 JSON、hash 或 setup_manifest。full analyzer 依赖旧报告资产，不能将它描述成无前置条件的通用报告工具。

依赖 NumPy/PyTorch/Matplotlib，full 报告还需 Node 与既有渲染资源。完整分析会扫描保存预测并产图，不属于轻量检查；本轮只由主 agent 运行指标单测等相关验证，结果见[执行证据](../../docs/workspace_workflow_refactor_evidence_20261117_execution/)，没有重算全量正式结果。改指标或导入需检查[tests](../../tests/README.md)、恢复定位/汇报绘图辅助和整合来源读取；本任务禁止改指标公式或扩大研究条件。
