# ResShift 原理图 · 独立方向标注版

图片：`das_resshift_principle_detached.png`；独立脚本：`scripts/plot_das_resshift_detached.py`。数据及绘图规范沿用 [局部案例](das_resshift_principle_test_local.md)，旧版本均保留。

预测图移至 x3 正上方，与 x3 使用垂直虚线连接。去掉预测图与真值图之间的虚线以及原有的橙色折线路径。

正向、反向过程箭头独立放在全部示意图上方，不与预测图、状态图、初始化或残差线相接。正向箭头左端延伸至无噪声波场所在列；反向向左、正向向右。输入 X 至 x15 的加噪初始化仍使用与反向相同的橙色。

本版按“两条方向线均在示意图上方”理解位置要求，正向线的延长以覆盖到无噪声波场列为准。数据、模型预测和局部残差没有变化，未重新运行模型。x3 等中间状态仍是正向公式构造的示意，虚线表示对应的恢复关系。

文字边界、重叠及原有数据检查通过，并人工检查了最终导出图。

```powershell
python draft/scripts/plot_das_resshift_detached.py draft/das_resshift_detached_reprint.png
```
