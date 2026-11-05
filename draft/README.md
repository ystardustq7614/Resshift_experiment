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
