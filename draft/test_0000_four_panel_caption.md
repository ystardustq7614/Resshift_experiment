# DAS 测试样本 0 四联图草稿

图中展示测试样本 0 的全部 128 道和 4096 个时间采样点。时间轴按数据集声明的 400 Hz 换算。预测使用训练更新数为 1620 的 checkpoint，经完整 15 步采样得到。

A 为干净真值 `y`，B 为含噪输入 `x`，C 为去噪预测 `p`，D 为绝对误差 `|p - y|`。A–C 共用 ±0.751465 的振幅色阶。D 使用 0 至 0.273631 的独立色阶。

| 面板 | RMSE | Relative L2 | SSIM |
| --- | ---: | ---: | ---: |
| B. Noisy | 0.2412 | 1.6940 | 0.2980 |
| C. Denoised | 0.0603 | 0.4235 | 0.8802 |

[六联草稿](test_0000_six_panel.png) · [评测记录](../outputs/das_4gpu_test/evaluation_results.json) · [DAS-N2N 排版参考](https://arxiv.org/pdf/2304.08120#page=7)
