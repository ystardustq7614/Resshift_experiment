# 已有服务器去噪图与绘图脚本

原有四联图仅移动归档，不改变图像内容；另补充全部测试样本的单通道波形图。

| 路径 | 原有内容 |
| --- | --- |
| `scripts/visualize_das.py` | 原项目根目录的绘图脚本，内容不变 |
| `scripts/plot_prediction_waveforms.py` | 绘制模型预测、真值及绝对误差的中心通道波形 |
| `das_4gpu_test_full_denoising_comparison/` | das_4gpu_test 的36组全时长去噪对比图 |
| `das_4gpu_test_gpu7_full_denoising_comparison/` | das_4gpu_test_gpu7 的36组全时长去噪对比图 |
| `das_4gpu_test_gpu7_full_and_zoom_1.0-2.2s_denoising_comparison/` | 同一批36个样本的全图及1.0–2.2秒局部去噪对比图，共72组 |
| `das_4gpu_test_gpu7_waveforms_channel64/full_0-10.24s_prediction_truth_absolute_error/` | 全部36个测试样本，中心通道64，完整4096个时间点 |
| `das_4gpu_test_gpu7_waveforms_channel64/zoom_1-2s_prediction_truth_absolute_error/` | 同一批36个测试样本，中心通道64，1–2秒的400个时间点 |

每组均有PNG和PDF；图像内容为输入、模型预测、真值及绝对误差的四联对比，保留全部128通道。
完整图覆盖4096个时间采样点；原有局部图使用400 Hz、采样点 `[400,880)`，对应 `[1.0,2.2)` 秒。
每个目录原有的 `plot_metadata.json` 原样保留，其中的服务器绝对路径为历史生成记录。

打开 [全部图库](index.html) 查看。评估JSON和NPY仍在原 `outputs/` 目录；本次未移动或修改源数据。
移动前后逐文件SHA-256核对一致，记录见 `reorganization.json`。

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
