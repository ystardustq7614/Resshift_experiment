# 去噪对比图排版参考

以下 PNG 从公开论文原页截取，保留面板标注和原图注。PDF 页码从 1 开始。

| 本地图版 | 出处 | 可参考的做法 |
| --- | --- | --- |
| [01 MRI 重建与误差图](01_cvpr2023_mri_fig4.png) | Feng 等，CVPR 2023，图 4，PDF 第 7 页。[原论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Feng_Learning_Federated_Visual_Prompt_in_Null_Space_for_MRI_Reconstruction_CVPR_2023_paper.pdf#page=7) | 列顶只写一次方法名。重建图与误差图逐列对齐，PSNR/SSIM 放在对应面板下，误差使用独立色条。 |
| [02 Masked Image Training 去噪](02_cvpr2023_masked_denoising_fig8.png) | Chen 等，CVPR 2023，图 8，PDF 第 6 页。[原论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Masked_Image_Training_for_Generalizable_Deep_Image_Denoising_CVPR_2023_paper.pdf#page=6) | 左侧原图标出放大范围，右侧同一区域对比。面板下只放方法名或噪声条件，图下统一说明实验。 |
| [03 Restormer 去噪](03_cvpr2022_restormer_fig6.png) | Zamir 等，CVPR 2022，图 6，PDF 第 7 页。[原论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Zamir_Restormer_Efficient_Transformer_for_High-Resolution_Image_Restoration_CVPR_2022_paper.pdf#page=7) | 方法名与单项 PSNR 放在面板下方。每行对应哪种去噪任务由图注说明。 |
| [04 DAS-N2N 时空热图](04_gji_das_n2n_fig3.png) | Lapins 等，Geophysical Journal International，2024，图 3。[期刊页](https://doi.org/10.1093/gji/ggad460) · [图版来源 PDF 第 7 页](https://arxiv.org/pdf/2304.08120#page=7) | 面板以 A–E 和方法名区分，保留时间和通道坐标，共用一根振幅色条，事件时间写在图注里。 |

对照项目六联图，可用 `(a) Clean`、`(b) True noise`、`(c) Noisy`、`(d) Denoised`、`(e) Removed`、`(f) Absolute error` 做面板短标签。采样步数、样本编号及公式集中放进图注，三项完整指标放表格。若图片用于快速对比，可在 Noisy 和 Denoised 下各保留一项 RMSE。
