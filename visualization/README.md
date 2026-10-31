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
