# 数据审计与条件分析脚本

本目录属于[内层数据包](../README.md)，保留其原入口位置；仓库级 ResShift 训练/推理入口见[根 README](../../../README.md)。以下文件均受本目录 [AGENTS.md](AGENTS.md) 约束。

| 文件 | 职责、调用与输入输出 |
|---|---|
| [audit_dataset.py](audit_dataset.py) | `DatasetAuditor`：读取正式数组、NPZ、manifest/config，写完整性 JSON、主题 CSV、报告和抽样图；由 tests 调用，默认输出指向已有 `outputs/dataset_audit_revised/` |
| [check_snr_baseline.py](check_snr_baseline.py) | 全场/单道及时间能量分组 SNR；读取三分区 x/y，写新目录中的 CSV/JSON；为局部分析提供 `snr` 和写表函数 |
| [check_local_snr.py](check_local_snr.py) | 8 道×256/512 点完整平铺，以所属样本全场功率为参照分解局部 SNR；写窗口表、汇总及图，供噪声分析复用 |
| [analyze_noise_characteristics.py](analyze_noise_characteristics.py) | 调用上述局部指标及三个 `noise_*` 模块；核对既有来源，读取正式数组，写新的统计、图、报告与 validation；`--pilot` 仅取三个指定样本 |
| [noise_spectral.py](noise_spectral.py) | 时间分布、Welch/局部/时间段谱辅助计算，由噪声分析调用；有 `self_check`，无正式全量分析 CLI |
| [noise_spatial.py](noise_spatial.py) | 固定 128×4096 噪声的通道相关、延迟及 F-K 辅助计算，由噪声分析调用，无独立业务 CLI |
| [noise_report.py](noise_report.py) | 从已写统计生成图和报告，并更新该结果目录 validation，由噪声分析调用；不是只读查看器 |
| [verify_noise_characteristics.py](verify_noise_characteristics.py) | 独立核验指定噪声结果及输入；需 `--results-dir` 与不存在的 `--output-json`，会读取正式数组，写新验收 JSON |
| [train_semisup_stage2.py](train_semisup_stage2.py) | 独立轻量 residual U-Net 配对基线；读本包 x/y，写 checkpoint、history、metrics；不是 ResShift，自动选可用 CUDA，smoke test 也有前向与写出 |
| [prepare_semisup_stage1.py](prepare_semisup_stage1.py) | 原生成链路参考：inventory、segment 和真实 MAT 噪声库在此精简包不齐，不能在本包重建完整数据 |
| [audit_semisup_realism.py](audit_semisup_realism.py) | 复用 stage1 的 synthetic-real 纹理/F-K 审查参考；需要缺失的真实数据及 `--label`，当前未完整复现 |

从仓库根目录运行轻量检查的命令如下，仅列用法，本轮未执行：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/audit_dataset.py --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/analyze_noise_characteristics.py --self-check
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/verify_noise_characteristics.py --self-check
```

文件入口使相邻辅助模块可导入；不要将内层 `scripts/` 当成仓库级 `scripts` 包替换。默认根由源码位置定位内层数据包；用户传入的相对路径按当前工作目录解释。审计可显式用 `--package-root`、`--data-root`、`--examples-dir`；SNR/噪声入口使用 `--root`。具体参数以各文件参数解析为准。

全量审计/条件分析会读全部正式样本并产生大量表图，独立验收也会复算数据；不是目录整理的轻量验收。未来被明确指派时先选择不存在的新输出位置。禁止用 `--overwrite` 覆盖历史审计；轻量基线会创建或使用输出目录并写同名产物，不能以换命令为由使用旧 baseline 目录。当前任务不运行这些入口。

核心依赖为 NumPy；训练需 PyTorch，谱/空间分析需 SciPy，绘图需 Matplotlib，噪声报告还用 pandas。历史环境见 [environment](../environment/README.md)。数据差值按足够精度计算，保持原尺度。噪声特征只解释恢复边界，不自行扩展分析主线；判据见[研究定义](../../../docs/RESEARCH_MAINLINE.md)。

改审计逻辑同步检查[回归测试](../tests/README.md)；改噪声计算同步核查其调用模块、自检、来源指纹和独立验收，不能重写历史 JSON 迁就新代码。`DATASET_AUDIT_TASK.md` 是历史返修任务，已有交付但本次未逐项重验。
