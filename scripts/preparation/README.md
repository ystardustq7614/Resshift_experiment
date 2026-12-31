# 对照和噪声扫描输入准备

两个命令读取正式 `test_x.npy`、`test_y.npy`，不改原数组；[__init__.py](__init__.py) 仅作包标记。

| 文件 | 行为与调用方 |
|---|---|
| [prepare_control_inputs.py](prepare_control_inputs.py) | 全测试集 clean_only：输入/目标均为 Y；noise_only：输入为 float32(X)−float32(Y)、目标为 0。写两组 NPY 和 `preparation.json`；`digest` 被其他准备/运行/分析脚本复用 |
| [prepare_noise_amplitude_inputs.py](prepare_noise_amplitude_inputs.py) | 固定原 sample 0，构造六档 Y+αN 与同一 Y，输出 float32 NPY、`preparation.json`；供 sample0 runner 使用 |
| [prepare_e004_controls.py](prepare_e004_controls.py) | 基于 v2a 测试集 96 家族 15 dB 基线构造 6 条件 × 3 延后（16 输入 + 3 目标 + 1728 逻辑行清单 + seed `20261206` 固定抽样 4 家族 `preview_inputs`），先写入临时目录并调用 `verify_e004_controls` 全量验收通过后原子发布 |

从仓库根目录查看参数：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.preparation.prepare_control_inputs --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.preparation.prepare_e004_controls --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.preparation.prepare_noise_amplitude_inputs --help
```

两者均用 `--data-dir` 指定原数组目录，默认 `DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset`。`--output-dir` 默认分别为 `data/weak_signal_controls`、`data/noise_amplitude_sweep`；这些历史位置可能已存在，新任务必须另选不存在的目录，输出不能位于源数据目录内。相对参数按仓库根工作目录解释。

来源 shape/dtype/有限性、原文件 hash、样本顺序及写出结果均有检查；不逐道/逐图归一化、不裁幅。sample0 固定六档来自其配对原噪声的幅值倍数，不能解释成跨样本统一噪声强度。全36扫描准备函数保留在 [run_full_noise_amplitude_inference.py](../inference/run_full_noise_amplitude_inference.py)，本轮不另造准备副本或改样本含义。

依赖 NumPy，准备会扫描输入、计算 hash 并写新数组，磁盘与时间随样本量增长；查看 `--help` 不等于执行准备。测试覆盖见[tests](../../tests/README.md)，本轮实际验证由主 agent 统一记录于[执行证据](../../docs/workspace_workflow_refactor_evidence_20261117_execution/)，未重建正式输入。修改这些文件需同步核查 runner 的元数据约定、来源 hash 和对应 prepare 测试。
