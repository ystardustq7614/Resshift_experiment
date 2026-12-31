# E004 噪声强度与信号位置对照可视化

所列图表、运行验收和复现命令均对应 E004 工作区。E006 保留复用所需的绘图脚本。

## 同一波包不同到时的 main 局部图（2026-12-08）

[到时局部图库](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_arrival_figures/index.html>) · [图注与色阶](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_arrival_figures/captions.md>) · [逐列选区清单](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_arrival_figures/manifest.json>)。

- 四家族共6个原始main选区，每个选区覆盖15/20/25/30 dB和Clean input五条件，共30张、270面板。
- 每图三列为Delay 0.0/0.8/1.2 s，三行为Clean、Prediction、Clean−Prediction。main窗口随波包移动，各列显示实际记录时间；不是固定时间窗口比较。
- 保留128道、总干净目标及原存储尺度；按main掩码最小时间外接矩形裁剪，包含掩码外像素。沿用最新SNR横向图的无边界线样式。
- 同波包五条件、三到时共享两套色阶：Clean/Prediction用干净裁剪区绝对振幅q99.5，差值用15份差值合并绝对振幅q99.5。不同波包或不同色条不能直接比较颜色。
- 10.8×7.2英寸、300dpi、3240×2160像素；主图为PNG，QA PDF单独保存；来源、选区、掩码、面板指纹和图片身份均记录并核验，生成拒绝覆盖。
- 只平移信号，背景固定，含噪恢复变化受局部背景影响；仅可视化已有预测，不重新评分。

```powershell
$env:E004_QA_PYTHON='E:/Anaconda3/python.exe'
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_main_arrival_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206
# 已有图只复验：
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_main_arrival_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206 --verify-only
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p test_e004_main_arrival_controls.py -v
```

唯一验收记录：[main_arrival_acceptance_20261208](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/main_arrival_acceptance_20261208/report.md>)。

## main 区域横向 Clean／Prediction／Clean−Prediction 图（2026-12-08）

最新无边界横向图库：[main_figures_horizontal_no_boundary/index.html](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_figures_horizontal_no_boundary/index.html>)，
[图注与色阶](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_figures_horizontal_no_boundary/captions.md>)。原[带边界横向版](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/main_figures_horizontal/index.html>)保留。沿用四家族原位置的6个main选区、108面板：

- 六列从左至右：Noise、15 dB、20 dB、25 dB、30 dB、Clean input；标签表示输入条件。
- 三行从上至下：Clean、Prediction、Clean−Prediction。仍以干净目标为参照，Noise列第一行是零目标。
- 保持每个面板的数组、原时间轴、128道、main掩码及两套色阶数值；横向图内不叠加main边界线，区域含义由图外文字说明。
- 16.2×7.2英寸、300dpi、4860×2160像素。顶部条件标题为黑色粗体，左侧标数据类型，a–r按行编号；差值行独立色阶。
- 清单记录layout、row_titles、column_titles及display_panels的条件/显示行列/数据类型/数组指纹。verify-only自动识别布局，兼容无layout字段的旧纵向清单。
- `--horizontal`默认生成无边界版到main_figures_horizontal_no_boundary；不带此参数的生成命令仍为纵向。新目录拒绝覆盖，旧图与历史验收证据保留。

```powershell
$env:E004_QA_PYTHON='E:/Anaconda3/python.exe'
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_body_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206 --horizontal
# 从指定目录的清单自动识别横向布局：
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_body_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206 --output-dir visualization/e004_controls_20261206/main_figures_horizontal_no_boundary --verify-only
```

无边界版验收见[main_no_boundary_acceptance_20261208](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/main_no_boundary_acceptance_20261208/report.md>)；带边界版历史验收见[main_horizontal_acceptance_20261208](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/main_horizontal_acceptance_20261208/report.md>)。

## main 区域原纵向图（保留）

独立入口为 [plot_body_controls.py](plot_body_controls.py)，图库为 [body_figures/index.html](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/body_figures/index.html>)，
详细图注与色阶见 [body_figures/captions.md](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/e004_controls_20261206/body_figures/captions.md>)。本入口不改旧版24图或原运行状态。

- 固定四家族、原位置：两个单波包及两个双波包，每个原始 `main` 掩码单独一张，共6张、108面板。
- 六行依次为 Noise、15 dB、20 dB、25 dB、30 dB、Clean input，标签表示模型输入条件。
- 三列为 Clean、Prediction、Clean−Prediction。纯噪声行的干净目标为零，其余行使用同一总干净目标；双波包不替换为单独成分。
- 裁剪main掩码的最小时间外接矩形，保留128道及原时间轴，橙线标出Clean/Prediction中的真实main边界。
- Clean/Prediction共用该干净裁剪区的绝对振幅q99.5；差值独立使用六行合并的绝对值q99.5。每图跨行固定，两个色条明确范围；不同列或波包的颜色深浅不代表相同幅值。
- float64计算差值，仅作显示限幅，不修改数组。300dpi、9×10.8英寸PNG；QA PDF及报告位于新输出目录的qa中。
- 来源、目标/预测索引、裁剪、掩码、面板数组指纹、色阶、饱和比例、PNG/PDF身份均写入新清单；生成拒绝覆盖。

```powershell
$env:E004_QA_PYTHON='E:/Anaconda3/python.exe'
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_body_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206
# 已有交付只复验，不重新生成：
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/e004_controls_20261206/plot_body_controls.py --run-dir outputs/experiments/E004/control_snr_position_20261206 --verify-only
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p test_e004_body_controls.py -v
```

正式复核证据统一保存在 [body_controls_acceptance_20261208](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/body_controls_acceptance_20261208/report.md>)。

本目录保存 `E004` 噪声强度与信号位置对照的 24 张对比图生成与校验脚本（[plot_controls.py](plot_controls.py)）。

## 图面规范与目录结构

- 依赖已通过预测验收的 `outputs/experiments/E004/control_snr_position_20261206/`（`preview_inputs/`、`predictions/`、`inputs/snr15_delay0000_inputs.npy`、`random_selection.json`）。
- 三列固定顺序：`Input`、`Prediction`、`Difference`，标题均为黑色加粗；差值为 `float64(Input) - float64(Prediction)`。图内仅保留短标题、条件、坐标与面板号，完整说明置于外部图注。
- 色阶规则：每个随机家族（共 4 个）全部 6 张图共用单一对称限幅 `[-L, L]`，其中 `L = q99.5(|full snr15_delay0000 input|)`，配色 `preview_seismic`；严格对齐门禁（`tolerance_pt=1.5`、`require_panel_labels=True`、`strict=True`）缺失即报错，不静默跳过。
- 输出布局（300 dpi PNG-only，每个叶子目录仅 1 张 PNG）：
  - `figures/group1/<family_id>/comparison.png`（4 张，6 行：`15/20/25/30 dB / Clean / Noise`）
  - `figures/group2/<family_id>/<condition_id>/comparison.png`（20 张，3 行：`0.0 / 0.8 / 1.2 s`，条件为 4 档 SNR 与 `clean_only`；`noise_only` 三位置共用，仅在第一组展示）
  - `figures/index.html`、`figures/captions.md`、`figures/manifest.json` 与 `qa/*.alignment.json`
- 每张 PNG 的 SHA-256 与像素尺寸同时写入条件清单、对齐 QA 和遮挡 QA，验证器拒绝图片互换、像素改写或 QA 身份不一致。
- 最终检查包含文字互相重合、文字越界及色条/标题/坐标遮挡波场；渲染边界框检查与严格 PDF 遮挡检查均须通过。QA PDF 仅保存在 `qa/`，主图交付仍为 PNG。最终由多个只读 agent 并行审查，再由主 agent 验收。

## 复现命令（需先完成 64 条 FP32 推理与预测验收）

```powershell
$py = 'E:/CondaData/envs_dirs/pytorch/python.exe'
$env:E004_QA_PYTHON = 'E:/Anaconda3/python.exe' # 本机已有 PyMuPDF 1.28.0；只用于 PDF QA
$controlRun = 'outputs/experiments/E004/control_snr_position_20261206'
& $py -B -X utf8 visualization/e004_controls_20261206/plot_controls.py --run-dir $controlRun --output-dir visualization/e004_controls_20261206/figures
```
