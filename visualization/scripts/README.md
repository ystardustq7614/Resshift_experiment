# 可视化与恢复定位脚本

本目录保留绘图入口和少量已有数值分析入口；指定根脚本的归位不搬迁本目录。图的批次与结果目录见[上级 README](../README.md)，研究口径见[研究定义](../../docs/RESEARCH_MAINLINE.md)。从仓库根目录运行 `python visualization/scripts/<文件名>.py`，以脚本方式保留本目录现有兄弟模块导入；不要假定所有绘图脚本都支持模块入口。

| 维护文件 | 职责、输入与输出 |
| --- | --- |
| `visualize_examples.py` | 从内层数据项目 `examples/*.npz` 读取数据集样例，绘制三联热图或 `--waveform` 波形；提供色阶/波形辅助函数，供扫描图复用 |
| `visualize_das.py` | 从 `--results` JSON 及保存数组绘制预测对比；无 results 时用 `--data-dir --split` 预览配对数据。支持样本、窗口、色阶参数；提供纯噪声图使用的 `comparison_figure` |
| `plot_prediction_waveforms.py` | 从评估保存数组绘制全部样本的中心道全时长和1–2秒波形，输出两组窗口图库 |
| `plot_selected_prediction_waveforms.py` | 复用上一文件波形函数，按 `CASES` 绘制六组指定局部波形 |
| `plot_signal_decomposition.py` | 读取同次评估的输入/真值/预测，绘制七组 `N=X-Y`、`E=P-Y` 与相邻通道图；辅助函数供独立纯噪声局部图调用 |
| `plot_fk_spectrum.py` | 从 `--data-dir` 的单个配对样本计算加窗二维 Fourier 幅度谱；`--sample-rate` 必填，无物理道间距时使用 cycles/channel |
| `plot_noise_sweep_triptychs.py` | 读取 `--results-dir/run.json` 的六档保存预测，`load_region` 供扫描图、恢复定位和汇报图共用；绘制预测/真值/有符号误差 |
| `plot_noise_sweep_denoising.py` | 复用六档读取及色阶，绘制输入/预测并记录同窗 ΔSNR；ΔSNR 只作辅助指标 |
| `result_paths.py` | 无 CLI。`saved_path` 映射旧 worktree 路径，`saved_source_path` 按记录 SHA-256 选择实现或受保护源码原件；不得以归档数组掩盖当前输入变化 |
| `analyze_recovery_locations.py` | 对保存的36样本×6档做256/512点时间平铺和8道分组，写逐样本/汇总 CSV、图、NPZ 与 analysis JSON；属于探索性定位 |
| `prepare_recovery_report_figures.py` | 用已保存扫描结果和分析 CSV 生成汇报图、局部指标及 `figure_manifest.json`；不运行模型 |

除路径辅助模块外，依赖现有 NumPy/Matplotlib 环境；恢复定位和汇报图复用 `scripts.analysis.analyze_control_results` 的指标函数，保存评估的上游入口为 `scripts.inference.evaluate_das`，用法分别由对应 scripts 子目录说明维护。常规绘图入口用 `--output-dir`，拒绝覆盖已有输出目录，生成 PNG/PDF 及元数据，部分入口另有 HTML 图库。必须从 `--help` 或对应源码确认参数，不能把旧结果目录再次作为输出。

两项分析的写出方式不同：`analyze_recovery_locations.py` 没有输出 CLI，`OUTPUT` 固定为 `docs/report_materials_20261114/recovery_locations_20261115`，会写回已有 CSV/JSON/图；不可直接用于只读验收。`prepare_recovery_report_figures.py` 有 `--results-dir`、`--output-dir`，默认输出已有汇报目录，执行前应显式指定新的不存在目录。两者均会扫描保存结果，成本高于单图；目录整理不需要启动它们。

最小入口检查示例（从仓库根目录，命令仅供使用，本 README 编写时未执行）：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/scripts/plot_noise_sweep_triptychs.py --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s visualization/tests -v
```

测试职责见[测试说明](../tests/README.md)；预测波形、分解、F-K 和 evaluator 的联合回归位于根 `tests/`。改共用函数时同步检查实际调用方、这两处测试及上级用法。历史 run/analysis JSON、原数组与已有图不随入口调整重写。
