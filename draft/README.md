# 绘图草稿

| 图 | 脚本 |
| --- | --- |
| [样本 01 全时段三联图](sample_01_full_seismic.png) | [plot_sample_01_full_seismic.py](scripts/plot_sample_01_full_seismic.py) |

**DAS 半合成样本 01 的全时段波场。** A 为带有斜向波前的合成信号，C 为取自实测记录的背景噪声。两者叠加得到 B 中的含噪观测。

沿用 1–2 s 局部图的蓝–浅灰–红配色和右侧色条布局。A、B 共用振幅色阶，C 使用独立色阶。两组色阶分别在全时段按原幅值绝对值的 P99.5 计算。

```powershell
python draft/scripts/plot_sample_01_full_seismic.py draft/sample_01_full_seismic_reprint.png
```
