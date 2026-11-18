**唯一研究主线：模型在什么噪声程度上恢复不了真实信号？** 图表用于说明具体噪声条件下的波形、幅值恢复和失败区间；相对L2≥1仅作数学参照，ΔSNR增长不能证明恢复能力提高。当前证据与限制见[研究定义](../docs/RESEARCH_MAINLINE.md)，汇报见[当前文案](../docs/report_materials_20261114/汇报文案.md)。

# DAS 数据集样例可视化

这里集中保存绘图脚本和六档 SNR（-3、0、3、6、10、15 dB）的数据集样例图，以及后文列出的预测、噪声扫描和纯噪声对照图。数据集样例 SNR 与预测扫描的 α 是两套不同条件。

## 当前导航与目录覆盖

[脚本职责及写出边界](scripts/README.md)、[绘图测试](tests/README.md)维护详细用法；本页保留既有图表说明。当前任务见[根 TASK](../TASK.md)，研究结论只以[研究定义](../docs/RESEARCH_MAINLINE.md)及其来源为准。绘图读取保存数组，通常只用 CPU、NumPy、Matplotlib；批量 PDF/PNG 输出仍有时间和磁盘成本，不需要重跑模型。

| 目录或明确模式 | 角色及说明位置 |
| --- | --- |
| [e001_alpha_comparison_20261118/](e001_alpha_comparison_20261118/README.md) | 旧六档与新增八档共14档恢复对比；四指标中位数/IQR与逐档数学参照计数，含源码和QA |
| `scripts/`、`tests/` | 分别由其本目录 README 说明维护源码及验证 |
| `noise_only_global_and_tail_20261112/`、`noise_only_local_comparisons_20261112/`、`noise_only_wavefields_1s_128ch_20261112/`、`noise_only_wavefields_after6s_20261112/` | 各有独立脚本和 README；生成图、图库及元数据由对应说明覆盖 |
| `das_examples_*/` | 六档数据集样例的热图/波形结果，具体布局见下文；本页覆盖这些纯结果目录 |
| `das_4gpu_test*_denoising_comparison/`、`das_4gpu_test_gpu7_waveforms_channel64/` 及其两个窗口子目录、`das_4gpu_test_gpu7_selected_waveforms_6cases/`、`das_4gpu_test_gpu7_signal_decomposition_and_neighbors_7cases/` | 保存评估的历史绘图结果，按下文文件职责覆盖，不代表新推理 |
| `noise_sweep_test0005_*/` | test[5] 六档扫描图及配色变体；PNG/PDF、`index.html`、`plot_metadata.json` 由本页统一覆盖 |
| `fk_train0000_preview/` | 训练样本0的 F-K 预览资源，见下文 |
| `noise_only_sample0_1-2s_simplified_20261115/`（含 `no_title/`）、`noise_only_sample6_7-8s_simplified_20261115/`（含 `error_title/`） | 原有简化波场/波形图及来源元数据；没有独立维护脚本，由本页覆盖，保留既有未提交材料 |
| `paper_figure_references/` 及 `waveforms/` | 论文参考资源，复用各自 README |

纯结果目录中的 PNG/PDF 是展示产物，HTML 是图库，JSON 是生成时的来源、窗口、色阶或校验记录；不能把历史校验当成本次通过。根 `index.html` 与 `reorganization.json` 保留历史图库/整理记录。缓存不属于功能目录。历史元数据中的服务器或旧 worktree 路径保留原样，当前扫描读取通过 `scripts/result_paths.py` 定位主工作区；新命令优先传本工作区 `outputs/` 路径。

以下已有命令按其所述批次保留；重绘必须换成新输出位置。2026-11-17 的目录说明改动没有运行这些命令，也没有重画已有图片。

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
& 'E:/CondaData/envs_dirs/pytorch/python.exe' visualization/scripts/plot_noise_sweep_triptychs.py --results-dir outputs/noise_amplitude_sweep_all36_20261113 --output-dir visualization/noise_sweep_test0005_2-3s_128channels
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
& 'E:/CondaData/envs_dirs/pytorch/python.exe' visualization/scripts/plot_noise_sweep_denoising.py --results-dir outputs/noise_amplitude_sweep_all36_20261113 --output-dir visualization/noise_sweep_test0005_denoising_full_0-10.24s_128channels
```

通过`--sample-index`更换测试样本；输出PNG、PDF及来源/色阶/ΔSNR元数据，输出目录必须不存在。

## 整合保留的服务器分支说明

以下保留原服务器代码分支的用法与历史图表说明；研究主线和当前判据以根AGENTS.md及docs/RESEARCH_MAINLINE.md为准。

# 已有服务器去噪图与绘图脚本

原有服务器图已归档；另补充全部测试样本的单通道波形图。

| 路径 | 原有内容 |
| --- | --- |
| `scripts/visualize_das.py` | 原项目根目录的绘图脚本，内容不变 |
| `scripts/plot_prediction_waveforms.py` | 绘制模型预测、真值及绝对误差的中心通道波形 |
| `scripts/plot_selected_prediction_waveforms.py` | 按指定测试样本、通道和窗口绘制六组局部波形 |
| `scripts/plot_signal_decomposition.py` | 七组信号分解及相邻通道对照，残差保留正负号 |
| `scripts/plot_fk_spectrum.py` | 单个数据集样本的 clean、noisy、噪声 F-K 幅度谱，共用 dB 色阶 |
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

## F-K 谱单样本预览

读取正式配对 NPY 的完整 `[channel,time]` 样本，不需要模型预测。每通道去时间均值后，
在通道和时间两个方向加 Hann 窗以减少边缘泄漏，再用 NumPy `rfft2` 计算二维幅度谱。
空间轴仅做 `fftshift`，保留正负波数；时间轴展示非负频率。
幅度除以窗权重总和，三个面板共用完整三组谱的最大幅度为参考，显示 `20*log10(A/A_ref)`，默认色阶为 `[-60,0] dB`。
这是相对 Fourier 幅度谱，不是经物理标定的功率谱密度；原数组不修改，也不逐图独立归一化。

采样率沿用数据集声明的 400 Hz；通道物理间距未知，波数单位为 `cycles/channel`。
NumPy 正向变换约定下，`cos(2π(f*t-k*c))` 在 `(-k,+f)` 处出现谱峰，不据此直接标注物理传播方向。
参考 [NumPy rfft2](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft2.html)。
以下仅画训练集样本0的一张三联图；`--max-frequency 50` 只限制显示范围，计算仍使用全部4096点和128通道。
省略该参数则显示至 Nyquist 频率。输出320 DPI PNG、PDF与记录源样本哈希、FFT参数和公共参考值的元数据。

```powershell
python visualization/scripts/plot_fk_spectrum.py --data-dir DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/dataset --split train --index 0 --sample-rate 400 --max-frequency 50 --output-dir visualization/fk_train0000_preview
python -m unittest discover -s tests -p test_fk_spectrum.py -v
```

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
