# ResShift 原理图 · 上方反向过程微调版

图片：`das_resshift_principle_reverse_top.png`；独立绘图脚本：`scripts/plot_das_resshift_reverse_top.py`。基于已保存的 [上一版](das_resshift_principle_test_local.md) 修改；上一版图片、代码及两行版均保留。

本版将反向过程置于状态序列上方，橙色箭头由 x15 指向 x3；输入 X 的加噪初始化连线和标签统一为相同橙色。x3 从左侧引出折线箭头，指向左下真实去噪输出；删除输入 X 到输出的直接连线。正向过程移至下方，以青色箭头表示。

数据、局部窗口、残差、色阶及状态构造沿用基线。x3、x9、x15 为正向公式构造的原理示意，输出为已有真实模型预测；x3 至输出的连线表示继续反向恢复，不表示从该示意 x3 重新运行过模型。未重新运行推理。

运行时指定新 PNG 路径，已有文件不会覆盖：

```powershell
python draft/scripts/plot_das_resshift_reverse_top.py draft/das_resshift_reverse_top_reprint.png
```

验证：原有数据及随机量断言通过，文字边界及重叠检查通过；人工检查了箭头方向、颜色和输出连线。
