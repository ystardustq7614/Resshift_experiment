# 草稿生成脚本

从仓库根目录运行以下脚本；输入均是已有样例或评估数组，不加载模型。使用现有 NumPy/Matplotlib 环境，保存高分辨率 PNG 的 CPU/内存成本取决于图尺寸。图、图注文案和字体目录由[上级 README](../README.md)覆盖；脚本不会自动同步所有历史图注。

| 文件或完整命名组 | 输入、职责与参数 |
| --- | --- |
| `plot_sample_01_full_seismic.py`、`plot_sample_01_zoom_seismic.py`、`plot_sample_01_waveform_two_rows.py` | 内层数据项目 `examples/sample_01_arrays.npz`，分别为全场波场、局部波场和两行波形；位置参数为新的 PNG 路径 |
| `plot_test_0000_four_panel.py`、`plot_test_0000_four_panel_seismic.py`、`plot_test_0000_six_panel.py` | 原始配对 test 数组、`outputs/das_4gpu_test` 保存预测及已有对比图元数据；样本0的不同布局/配色，位置参数为新的 PNG 路径 |
| `plot_test_0005_wavefields.py` | `outputs/das_4gpu_test_gpu7` 保存评估，样本5全场四联及2–3秒三联；位置参数为输出目录，检查两张目标 PNG 不存在 |
| `plot_test_0005_ch064_waveform_two_rows.py` | 同一 gpu7 评估的样本5、通道64；位置参数为新 PNG，`--full` 切换全时长 |
| `plot_das_resshift_test_local.py`、`plot_das_resshift_two_rows.py`、`plot_das_resshift_reverse_top.py`、`plot_das_resshift_output_top.py`、`plot_das_resshift_detached.py`、`plot_das_resshift_direction_spans.py` | 原理示意布局变体，内嵌 gpu7 保存评估的局部波场；位置参数为新 PNG。这些文件在顶层解析参数并绘图，不作为无副作用模块导入 |

原理示意依赖 `draft/fonts/InstrumentSans-Regular.ttf`、`InstrumentSans-Bold.ttf` 和 Windows `C:\Windows\Fonts\msyh.ttc`、`msyhbd.ttc`；`InstrumentSans-OFL.txt` 为随附字体许可，跨平台字体可用性尚未验证。不同历史脚本保留自己的误差符号/色阶约定，例如 `plot_test_0005_wavefields.py` 局部残差为 `clean-prediction`，不能把它的图例直接当作当前统一 `P-Y` 分析输出。

最小用法示例（本轮未执行，输出必须不存在）：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 draft/scripts/plot_sample_01_full_seismic.py draft/sample_01_full_seismic_new.png
```

本目录没有独立测试套件；文档核对以文件、参数和来源静态阅读为准。要验证新样式，应先检查现有输出保护及输入批次，再按实际授权生成新图；不因目录说明改动重跑历史脚本。修改草稿要核对对应 caption、上级索引和实际数据来源，不连带重写正式结果。
