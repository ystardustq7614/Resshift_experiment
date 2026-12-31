# 已有测试样本的到时调整

所列历次预测、图表和复现命令均对应 E004 工作区。E006 保留测试和绘图入口。

**状态：72条本机FP32预测、108行main指标及36张324面板图已完成验收。** [当前图库](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_test_arrival_20261209/figures/index.html>)；完整证据见文末运行报告。

本实验使用原四家族 `test_0024/test_0036/test_0072/test_0080` 的六档测试观测（−3/0/3/6/10/15 dB），直接取存储配对 `X/Y`。背景为 float64 的 `X−Y`，只将 `Y` 非循环右移 0/320/480 点，然后与固定背景相加并存为 float32。零延迟精确复制原输入和目标。每个样本保持自身存储尺度，不另算归一化，不用独立噪声重构。

运行目录为 `outputs/experiments/E004/test_arrival_local_20261209/`。72条观测分为18批，每批固定四家族顺序；首批15dB、零延迟包含在72条内。推理使用run_01/last.pt、CUDA、FP32、完整15步、seed20261027、不裁幅。每批重置seed、批内顺序推进随机流。旧服务器预测不用于本次交付。

```powershell
$py='E:/CondaData/envs_dirs/pytorch/python.exe'
# 仅在新目录准备一次，已有目录拒绝覆盖：
& $py -B -X utf8 -m scripts.inference.run_e004_test_arrival prepare
# 按身份核对并跳过已完成批次，继续余下推理：
& $py -u -B -X utf8 -m scripts.inference.run_e004_test_arrival run
# 独立切片复验数据、核对72条预测并生成108行main指标和72行配对变化：
& $py -B -X utf8 -m scripts.inference.run_e004_test_arrival score
$env:E004_QA_PYTHON='E:/Anaconda3/python.exe'
& $py -B -X utf8 visualization/e004_test_arrival_20261209/plot_test_arrival.py
& $py -B -X utf8 visualization/e004_test_arrival_20261209/plot_test_arrival.py --verify-only
& $py -B -X utf8 -m unittest discover -s tests -p test_e004_test_arrival.py -v
```

图面问题是：同一main波形在三个到时的恢复与误差如何变化。每个main、每档SNR一张图，共36张、324面板，三列为三个延迟，三行为Clean、Prediction、Clean−Prediction。第一行确认对应目标相同，第二行显示恢复，第三行定位误差；结果不预设位置一致性。

沿用Python现有到时图的三行三列波场版式：main外接矩形跟随信号移动，保留128道、实际记录时间，双波包使用总干净目标，无边界线。300dpi、3240×2160 PNG，QA PDF另存。每图三个到时共享干净目标绝对振幅q99.5色阶，差值共用三份差值绝对振幅q99.5独立色阶；不同SNR各用自身尺度，跨图颜色不代表相同振幅。清单保存面板指纹、色阶、饱和比例及图片身份。

图面验收包含严格1.5pt对齐、文字边界、PDF严格遮挡、实际字体及PNG/PDF身份检查；本次为300dpi阅读图，不额外要求SVG/TIFF或投稿宽度。指标使用精确main掩码，图片矩形内含掩码外像素。背景固定时信号会遇到不同局部背景，需结合实测SNR解释。结果范围为四家族。

执行与最终验收入口：[运行报告](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/test_arrival_local_20261209/report.md>)。
