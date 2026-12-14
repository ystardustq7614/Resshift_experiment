# 根测试套件

本目录使用标准库 unittest，验证命令模块、指标、来源解析和绘图辅助；[AGENTS.md](AGENTS.md)要求保留真实约束。各测试使用临时数组/输出、toy 模型或 mock，不把正式 checkpoint 或 GPU 推理当迁移验收。

| 文件 | 覆盖职责 |
|---|---|
| [test_e001_recheck.py](test_e001_recheck.py) | E001 V5 真实 runner→analysis 闭环、历史来源固定指纹和完整唯一主键；修复后全部通过，见[最新验收](../docs/experiments/E001/test_r01_r02_handoff.md) |
| [test_e001_acceptance.py](test_e001_acceptance.py) | E001 独立契约验收：八档去重、完整周期预算、预算快照、输出对应、异常收尾、历史有效性和差异化切窗；当前全部通过，见[最新验收](../docs/experiments/E001/test_r01_r02_handoff.md) |
| [test_run_recovery_boundary.py](test_run_recovery_boundary.py) | E001 输入准备（V1）、调度契约/参数/队列与时间预算（V3）、子进程超时与异常停机（V4） |
| [test_analyze_recovery_boundary.py](test_analyze_recovery_boundary.py) | E001 候选打分与排序/探查8（V2）、小型已知波形切窗指标/合并/区间表与全分析闭环（V5） |
| [test_evaluate_das.py](test_evaluate_das.py) | 独立指标公式、零能量与非法输入、全局/逐样本聚合、可视化尺度/方向、临时 toy checkpoint 的 CPU 完整15步及保存数组/CLI、拒覆盖和全局/局部样本一致性 |
| [test_prepare_control_inputs.py](test_prepare_control_inputs.py) | 对照输入的尺度、精度、源文件保护及拒覆盖/拒写源目录 |
| [test_run_noise_amplitude_inference.py](test_run_noise_amplitude_inference.py) | 使用 sample0 扫描准备构造夹具；检查损坏输入拒绝、模块调度/cwd、失败停止与拒覆盖 |
| [test_full_noise_amplitude_inference.py](test_full_noise_amplitude_inference.py) | 全36准备的顺序/尺度/hash/拒覆盖，以及 mock full runner 启动与失败停止 |
| [test_analyze_noise_amplitude_sweep.py](test_analyze_noise_amplitude_sweep.py) | 缩放、正交波形、零值边界的恢复指标 |
| [test_analyze_full_noise_amplitude_sweep.py](test_analyze_full_noise_amplitude_sweep.py) | 样本等权聚合、样本标准差、无穷 SNR |
| [test_result_paths.py](test_result_paths.py) | 两旧工作区到当前根的路径映射；按预期 hash 选当前/迁移实现或保护原件；缺失/变化报错，归档不能掩盖当前数组变化 |
| [test_prediction_waveforms.py](test_prediction_waveforms.py) | 指定道、原始时间窗口、绝对误差与错误参数 |
| [test_signal_decomposition.py](test_signal_decomposition.py) | 有符号分解、相邻道顺序及跨列色阶 |
| [test_fk_spectrum.py](test_fk_spectrum.py) | 行波频率/有符号波数、幅值比、零输入及非法参数 |

从仓库根目录运行：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -v
```

依赖 NumPy、PyTorch、Matplotlib、模型组件 timm 等实际导入依赖；toy CPU 采样及绘图会比纯公式测试慢，测试产物由临时目录管理。某些用例启动 CLI 子进程，但不加载正式权重。绘图独立套件见 [visualization/tests](../visualization/tests/README.md)；内层数据审计套件见[数据测试](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/tests/README.md)，后者未受此次迁移影响，不默认重跑。

本轮结果由主 agent 在[唯一执行证据目录](../docs/workspace_workflow_refactor_evidence_20261117_execution/)验收，本文不写变化中的用例数量，也不将历史55项当本次通过。代码变更后按受影响范围复验，不沿用另一版本的测试结论。修改入口导入/CLI 时同步检查字符串 mock 路径、子进程模块、工作目录及断言；生产问题退回实现负责人，不放宽源码 hash 或输入完整性以通过测试。
