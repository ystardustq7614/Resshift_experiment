**唯一研究主线：模型在什么噪声程度上恢复不了真实信号？** 图表用于说明具体噪声条件下的波形、幅值恢复和失败区间；相对L2≥1仅作数学参照，ΔSNR增长不能证明恢复能力提高。当前证据与限制见[研究定义](../docs/RESEARCH_MAINLINE.md)，汇报见[当前文案](../docs/report_materials_20261114/汇报文案.md)。

# 绘图草稿

本目录是图形样式和原理示意的保留工作区，既有图不代表当前确认实验。脚本清单、输入批次、字体依赖及命令见 [scripts/README.md](scripts/README.md)；运行前按根 TASK 确认本次是否指派重绘。2026-11-17 本轮只补说明，未重绘或复算。

目录覆盖：`sample_01*.png` 与对应 `*_caption.md` 为数据集样例草稿；`test_0000*.png`、`test_0005*.png` 与 `*_caption*.md` 为保存评估的样式/局部对照；`das_resshift*.png`、`das_resshift*.md` 为原理示意、设计文案和布局变体。各图与文案保留原批次，不把未找到独立生成入口的图推断为可由某脚本精确再现。`fonts/` 的字体资源由本说明及 scripts README 覆盖；没有独立执行入口。历史命令中的 `_reprint` 也可能已存在，使用时再选新的输出名。

| 图 | 脚本 |
| --- | --- |
| [样本 01 全时段三联图](sample_01_full_seismic.png) | [plot_sample_01_full_seismic.py](scripts/plot_sample_01_full_seismic.py) |

**DAS 半合成样本 01 的全时段波场。** A 为带有斜向波前的合成信号，C 为取自实测记录的背景噪声。两者叠加得到 B 中的含噪观测。

沿用 1–2 s 局部图的蓝–浅灰–红配色和右侧色条布局。A、B 共用振幅色阶，C 使用独立色阶。两组色阶分别在全时段按原幅值绝对值的 P99.5 计算。

```powershell
python draft/scripts/plot_sample_01_full_seismic.py draft/sample_01_full_seismic_reprint.png
```

## 整合保留的服务器分支说明

以下保留原服务器代码分支的用法与历史图表说明；研究主线和当前判据以根AGENTS.md及docs/RESEARCH_MAINLINE.md为准。

# 绘图草稿

每张草稿与对应的独立绘图脚本一起保存。图放在本目录，脚本放在 `scripts/`。草稿样式在对应脚本中迭代。

| 草稿 | 脚本 | 说明 |
| --- | --- | --- |
| [样本 01 中心道波形 · 两行](sample_01_waveform_two_rows.png) | [plot_sample_01_waveform_two_rows.py](scripts/plot_sample_01_waveform_two_rows.py) | 上排叠画含噪与干净波形，下排单独展示背景噪声。[图注](sample_01_waveform_two_rows_caption.md) |
| [样本 01 局部三联图 · 1–2 s](sample_01_zoom_seismic.png) | [plot_sample_01_zoom_seismic.py](scripts/plot_sample_01_zoom_seismic.py) | A/B 共用振幅色阶，C 使用独立色阶。[图注](sample_01_zoom_seismic_caption.md) |
| [测试样本 0 四联图 · 高对比配色](test_0000_four_panel_seismic.png) | [plot_test_0000_four_panel_seismic.py](scripts/plot_test_0000_four_panel_seismic.py) | A–C 采用旧预览的蓝–浅灰–红配色，D 使用 `magma`。[图注与指标](test_0000_four_panel_caption.md) |
| [测试样本 0 四联图](test_0000_four_panel.png) | [plot_test_0000_four_panel.py](scripts/plot_test_0000_four_panel.py) | [图注、指标与数据来源](test_0000_four_panel_caption.md) |
| [测试样本 0 六联图](test_0000_six_panel.png) | [plot_test_0000_six_panel.py](scripts/plot_test_0000_six_panel.py) | [图注、指标与数据来源](test_0000_six_panel_caption.md) |

在项目根目录用现有 NumPy 和 Matplotlib 环境运行，输出指定为新的 PNG 路径。

```powershell
python draft/scripts/plot_sample_01_waveform_two_rows.py draft/sample_01_waveform_two_rows_reprint.png
python draft/scripts/plot_sample_01_zoom_seismic.py draft/sample_01_zoom_seismic_reprint.png
python draft/scripts/plot_test_0000_four_panel_seismic.py draft/test_0000_four_panel_seismic_reprint.png
python draft/scripts/plot_test_0000_four_panel.py draft/test_0000_four_panel_reprint.png
python draft/scripts/plot_test_0000_six_panel.py draft/test_0000_six_panel_reprint.png
```
