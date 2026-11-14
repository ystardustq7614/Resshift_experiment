# ResShift 原理图 · 输出置顶版

图片：`das_resshift_principle_output_top.png`；独立绘图脚本：`scripts/plot_das_resshift_output_top.py`。

基于 [上方反向过程微调版](das_resshift_principle_reverse_top.md)，将真实去噪输出移至左上方，真值仍在原位置。x3 左侧引出的橙色折线向上连接输出，并与顶部反向过程连线衔接；真值对照虚线调整至左侧。加噪初始化仍为相同橙色，输入与输出没有直接连线。数据、残差和计算均未改变。

原版图片、代码及两行版全部保留。现有数据和文字边界、重叠检查通过，并检查了最终导出图。未重新运行模型；中间扩散状态仍为公式构造示意。

```powershell
python draft/scripts/plot_das_resshift_output_top.py draft/das_resshift_output_top_reprint.png
```
