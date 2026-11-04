# 已有服务器去噪图与绘图脚本

原有服务器图已归档；另补充全部测试样本的单通道波形图。

| 路径 | 原有内容 |
| --- | --- |
| `scripts/visualize_das.py` | 原项目根目录的绘图脚本，内容不变 |
| `scripts/plot_prediction_waveforms.py` | 绘制模型预测、真值及绝对误差的中心通道波形 |
| `scripts/plot_selected_prediction_waveforms.py` | 按指定测试样本、通道和窗口绘制六组局部波形 |
| `scripts/plot_signal_decomposition.py` | 七组信号分解及相邻通道对照，残差保留正负号 |
| `das_4gpu_test_full_denoising_comparison/` | das_4gpu_test 的36组全时长六面板对比图，error 使用独立 magma 绝对误差色阶 |
| `das_4gpu_test_gpu7_full_denoising_comparison/` | das_4gpu_test_gpu7 的36组全时长去噪对比图 |
| `das_4gpu_test_gpu7_full_and_zoom_1.0-2.2s_denoising_comparison/` | 同一批36个样本的全图及1.0–2.2秒局部去噪对比图，共72组 |
| `das_4gpu_test_gpu7_waveforms_channel64/full_0-10.24s_prediction_truth_absolute_error/` | 全部36个测试样本，中心通道64，完整4096个时间点 |
| `das_4gpu_test_gpu7_waveforms_channel64/zoom_1-2s_prediction_truth_absolute_error/` | 同一批36个测试样本，中心通道64，1–2秒的400个时间点 |
| `das_4gpu_test_gpu7_selected_waveforms_6cases/` | 六组指定局部波形，文件名包含优先级、测试样本、通道和采样点范围 |
| `das_4gpu_test_gpu7_signal_decomposition_and_neighbors_7cases/` | A1–A3、B1–B3、C1，共7张信号分解/相邻通道图 |

每组均有PNG和PDF，保留全部128通道。`das_4gpu_test_full_denoising_comparison/` 保留原六面板；其余两组服务器对比图为输入、模型预测、真值及绝对误差的四联对比。
完整图覆盖4096个时间采样点；原有局部图使用400 Hz、采样点 `[400,880)`，对应 `[1.0,2.2)` 秒。
未重画目录的 `plot_metadata.json` 原样保留，其中的服务器绝对路径为历史生成记录。

打开 [全部图库](index.html) 查看。评估JSON和NPY仍在原 `outputs/` 目录；本次未移动或修改源数据。
初次移动前后逐文件SHA-256核对一致，记录见 `reorganization.json`；该记录描述归档时状态。

2026-10-31 重画 `das_4gpu_test_full_denoising_comparison/` 全部36组PNG/PDF：保留六面板、全时长采样点轴和原信号色阶，仅将error改为 `abs(prediction-ground_truth)`，采用参考图库相同的 `magma`、独立 `[0,P99.5]` 色阶及0/半值/上限刻度。未重新推理或修改评估数组，标题指标沿用原评估JSON。原图备份、重画脚本及校验记录位于 `../backups/das_error_colorbar_20261031/`，目标目录的 `plot_metadata.json` 记录更新后的来源和逐图色阶。

今后绘图使用 `python visualization/scripts/visualize_das.py`，参数与原脚本一致。
输出目录必须不存在，重新绘制时需指定新的目录。

## 单通道波形

每个测试样本各有两张图（全时长和1–2秒局部），分别保存PNG/PDF，共72张PNG和72份PDF。
三条曲线为蓝色 `Model prediction`、红色 `Ground truth`、灰色虚线 `Error |prediction-truth|`。
通道64为从0开始的索引，即数组第65个通道；128通道数据使用 `128//2=64`。
采样率沿用正式数据声明的400 Hz；1–2秒窗口为 `[400,800)`，时间轴保留原始位置。
使用已有评估保存的预测及真值，保持评估数据幅值，不重新归一化、不滤波、不裁幅，也不重跑模型。
绝对误差在绘图时以float64计算，始终非负；两种窗口分别按实际振幅设置对称纵轴。
所有样本的来源、索引、窗口及源文件SHA-256核对记录保存在波形目录的 `plot_metadata.json`。

在项目根目录执行，重跑时更换输出目录：

```powershell
python visualization/scripts/plot_prediction_waveforms.py --results outputs/das_4gpu_test_gpu7/evaluation_results.json --output-dir visualization/das_4gpu_test_gpu7_waveforms_channel64
python -m unittest discover -s tests -p test_prediction_waveforms.py -v
```

## 六组指定局部波形

| 优先级 | 测试样本（0起） | 通道（0起） | 时间窗口（秒） | 采样点（左闭右开） |
| --- | --- | --- | --- | --- |
| 1 | 0 | 64 | 1.50–2.00 | `[600,800)` |
| 2 | 6 | 28 | 2.75–3.25 | `[1100,1300)` |
| 3 | 12 | 90 | 2.00–2.50 | `[800,1000)` |
| 4 | 7 | 100 | 1.25–1.75 | `[500,700)` |
| 5 | 0 | 64 | 8.00–9.00 | `[3200,3600)` |
| 6 | 5 | 64 | 2.25–2.75 | `[900,1100)` |

输出6张PNG和6份PDF，配套 `index.html` 与 `plot_metadata.json`；分析目的按用户提供的表格记录于图库和元数据。
仅截取指定通道和窗口，沿用原有波形函数，不修改既有图片和源评估数据。

```powershell
python visualization/scripts/plot_selected_prediction_waveforms.py --results outputs/das_4gpu_test_gpu7/evaluation_results.json --output-dir visualization/das_4gpu_test_gpu7_selected_waveforms_6cases
```

## 七组有符号残差信号分解及相邻通道图

统一使用同一次 `outputs/das_4gpu_test_gpu7/` 评估保存的 `inputs`、`targets`、`predictions`。
`X` 为noisy输入，`Y` 为clean真值，`P` 为预测，`N=X-Y`，**`E=P-Y` 保留正负号，未取绝对值**。
减法在读取原数组后以float64计算，不重新归一化、不滤波、不平滑。

| 图片 | 测试样本 | 通道（0起） | 秒 | 时间采样点（左闭右开） |
| --- | --- | --- | --- | --- |
| A1 | 6 | 28 | 2.50–3.50 | `[1000,1400)` |
| A2 | 12 | 90 | 1.75–2.75 | `[700,1100)` |
| A3 | 7 | 100 | 1.00–2.00 | `[400,800)` |
| B1 | 6 | 26、27、28、29、30 | 2.50–3.50 | `[1000,1400)` |
| B2 | 12 | 88、89、90、91、92 | 1.75–2.75 | `[700,1100)` |
| B3 | 7 | 98、99、100、101、102 | 1.00–2.00 | `[400,800)` |
| C1 | 0 | 64 | 8.00–9.00 | `[3200,3600)` |

A/C为三行、共用时间轴：`X/Y`、`P/Y`、`N/E`。各行独立纵轴范围，行内两条曲线共用一个纵轴。
B为五行两列，按通道从上到下排列；左列 `P/Y`，右列 `N/E`，每列五行统一纵轴范围。
每个面板均有零线；噪声N为灰色实线，残差E为紫色虚线。数据保持评估幅值。

重点观察A1的2.85–3.05秒；A2的2.00–2.08、2.23–2.33、2.37–2.44秒；A3的1.38–1.45、1.58–1.63秒。
C1可同时查看第二行弱信号保留程度及第三行残差与输入噪声的对应，图本身不预设因果结论。
输出7张PNG和7份PDF，以及图库和逐图窗口、纵轴范围、源文件SHA-256记录。

```powershell
python visualization/scripts/plot_signal_decomposition.py --results outputs/das_4gpu_test_gpu7/evaluation_results.json --output-dir visualization/das_4gpu_test_gpu7_signal_decomposition_and_neighbors_7cases
python -m unittest discover -s tests -p test_signal_decomposition.py -v
```
