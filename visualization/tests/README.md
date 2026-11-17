# 绘图单元测试

本目录用合成小数组验证绘图契约，不读取正式 checkpoint、不重跑推理，也不判断应用恢复失败阈值。上游实现及写出边界见[脚本 README](../scripts/README.md)。

| 文件 | 验证内容 |
| --- | --- |
| `test_visualize_examples.py` | 数据集样例的数组方向、共享色阶、原时间窗口、中心道与原幅值 |
| `test_plot_noise_sweep_triptychs.py` | 六档顺序、有符号误差、预测/真值及误差各自共享色阶、裁窗坐标和输入不变 |
| `test_plot_noise_sweep_denoising.py` | 输入/预测配对、共享色阶、坐标及 ΔSNR 的正负、零噪声等边界 |

从仓库根目录运行，使用现有 NumPy/Matplotlib 环境及 CPU；测试创建内存图并关闭，不生成正式图库：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s visualization/tests -v
```

更多预测波形、信号分解、F-K、评估玩具模型测试在根 `tests/`，不能把本目录通过当作全部图表已验证。历史测试数量及通过记录属于对应版本；本 README 编写时未运行测试，实际本轮证据由根 TASK 链接。变更绘图坐标、色阶、误差定义或兄弟模块导入时同步核对本目录；缓存不作为维护文件。
