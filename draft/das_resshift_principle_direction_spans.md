# ResShift 原理图 · 上下全宽方向标注版

图片：`das_resshift_principle_direction_spans.png`；独立绘图代码：`scripts/plot_das_resshift_direction_spans.py`。

按最新澄清调整：反向箭头位于全部示意图上方，正向箭头位于全部示意图下方；两者均独立悬空，不与任何节点或其他连线相接。箭头左右端严格对齐整组图片的左右边界，涵盖纯净波场、预测、扩散状态、含噪输入和局部残差。反向向左，正向向右。

预测图保持在 x3 正上方，并以虚线连接。数据、局部窗口、色阶、残差和预测结果沿用 [局部案例说明](das_resshift_principle_test_local.md)，没有重新运行模型。

运行时已检查箭头跨度与所有图像边界相等、箭头分别位于所有图像的上方与下方，以及文字边界和重叠；人工检查了最终图片。旧版图片与代码均保留。

```powershell
python draft/scripts/plot_das_resshift_direction_spans.py draft/das_resshift_direction_spans_reprint.png
```
