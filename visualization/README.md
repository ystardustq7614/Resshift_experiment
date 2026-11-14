# DAS 数据集样例可视化

这里集中保存绘图脚本和六档 SNR（-3、0、3、6、10、15 dB）的图像结果。

| 路径 | 内容 |
| --- | --- |
| `scripts/visualize_examples.py` | 复用 dev 绘图风格的样例绘图脚本 |
| `tests/test_visualize_examples.py` | 色阶、数组方向及局部窗口检查 |
| `das_examples_full_0-10.24s_128channels/` | 0–10.24 秒、全部128通道的三联图 |
| `das_examples_zoom_1-2s_128channels/` | 1–2 秒、全部128通道的局部三联图 |
| `das_examples_waveform_channel64_full_0-10.24s/` | 0–10.24 秒、中心通道索引64的波形叠加图 |
| `das_examples_waveform_channel64_zoom_1-2s/` | 1–2 秒、中心通道索引64的局部波形叠加图 |

每组结果包含6张PNG、6份PDF、`index.html` 图库及绘图/验证元数据。
三联图依次为合成干净信号、含噪观测、背景噪声 `x-y`。
数据来源为 `DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/examples/` 中的原始混合尺度NPZ；不重新归一化。

局部窗口为 `[1,2)` 秒，400 Hz 下对应原数组 `[:,400:800]`，显示全部128通道、400个时间采样点；坐标仍为原始时间。
colorbar、RdBu_r、P99.5、插值及布局沿用 dev。
与 dev 一样，色阶按当前显示窗口计算，clean/noisy 共用色阶，噪声使用独立色阶；全图和局部图的数值上限可能不同。

波形图叠加蓝色含噪输入 `x`、红色合成真值 `y` 和灰色虚线残差 `x-y`。
中心通道按从0开始的索引取 `128//2=64`（第65个数组通道），采样间隔为2.5 ms。
曲线保留原始幅值，不归一化、不裁幅、不滤波；纵轴不标为归一化幅值。
全图与局部图分别按实际振幅设置对称纵轴，原有三联热图的colorbar和绘图函数不变。

在项目根目录执行，输出目录必须不存在（重跑请换新的目录名）：

```powershell
python visualization/scripts/visualize_examples.py --output-dir visualization/das_examples_full_0-10.24s_128channels
python visualization/scripts/visualize_examples.py --time-seconds 1 2 --output-dir visualization/das_examples_zoom_1-2s_128channels
python visualization/scripts/visualize_examples.py --waveform --output-dir visualization/das_examples_waveform_channel64_full_0-10.24s
python visualization/scripts/visualize_examples.py --waveform --time-seconds 1 2 --output-dir visualization/das_examples_waveform_channel64_zoom_1-2s
python -m unittest discover -s visualization/tests -p 'test_visualize_examples.py' -v
```

## 六档噪声结果对比

`scripts/plot_noise_sweep_triptychs.py` 读取噪声幅值扫描的 `run.json`，按
`α=0、0.125、0.25、0.5、0.75、1` 从上到下展示结果；三列依次为
Prediction、Ground truth、Error = Prediction − Ground truth。
默认选取 `test[5]`、`[2,3)` 秒、全部 128 道，不重新运行推理。

配色沿用 `draft/scripts/plot_test_0005_wavefields.py` 的 `preview_seismic` 蓝–浅灰–红色带，
其余沿用 `visualize_examples.py` 的 P99.5、TwoSlopeNorm、nearest 插值和320 DPI。
预测和真值跨行共用色阶，有符号误差使用 RdBu_r 蓝–白–红配色、独立且跨行统一的对称色阶。
误差仍为 Prediction − Ground truth，色条保留负值、零和正值刻度。
P99.5 之外的值仅在颜色显示上饱和，数量记录在 `plot_metadata.json` 中。
输出 PNG、PDF 和来源元数据，输出目录必须不存在。

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' visualization/scripts/plot_noise_sweep_triptychs.py --results-dir 'E:/VS project/261023_Yuqing_Resshift_weak_signal/outputs/noise_amplitude_sweep_all36_20261113' --output-dir visualization/noise_sweep_test0005_2-3s_128channels
```

通过 `--sample-index 5 --time-seconds 2 3 --channels 0 128` 更换区域，
样本和通道从 0 编号，通道与时间区间均为左闭右开；更换区域时请使用新的输出目录。

```powershell
python -m unittest discover -s visualization/tests -p 'test_plot_noise_sweep_triptychs.py' -v
```

## 六档噪声去噪前后对比

`scripts/plot_noise_sweep_denoising.py` 复用上述扫描数据读取和蓝–浅灰–红配色，
两列依次为含噪输入与预测，六行按α递增，共用一个P99.5对称色阶。
默认使用test[5]、0–10.24 s、全部128道，右侧标注该样本全场的ΔSNR。
使用`--time-seconds 2 3`绘制2–3 s局部图，保留原始时间坐标，右侧ΔSNR按显示窗口重新计算。
α=0无输入噪声，ΔSNR不定义；负值如实显示。ΔSNR为相对于输入的净误差收益，
不能解释为纯噪声去除率或信号恢复准确度。

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' visualization/scripts/plot_noise_sweep_denoising.py --results-dir 'E:/VS project/261023_Yuqing_Resshift_weak_signal/outputs/noise_amplitude_sweep_all36_20261113' --output-dir visualization/noise_sweep_test0005_denoising_full_0-10.24s_128channels
```

通过`--sample-index`更换测试样本；输出PNG、PDF及来源/色阶/ΔSNR元数据，输出目录必须不存在。
