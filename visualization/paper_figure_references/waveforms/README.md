# 单道波形排版参考

| 图版 | 出处 | 排版 |
| --- | --- | --- |
| [合成含噪语音](01_neurips2020_speech_fig_s1.png) | Xu 等，*Listening to Sounds of Silence for Speech Denoising*，NeurIPS 2020，补充图 S1。[原图页](https://www.cs.columbia.edu/cg/listen_to_the_silence/paper.pdf#page=18) | 干净参考和不同 SNR 的输入各占一行。同一横向位置对应同一时刻，左边用短标签注明混合条件。 |
| [ECG/PPG 波形补全](02_neurips2022_pulseimpute_fig1.png) | Xu 等，*PulseImpute*，NeurIPS 2022 Datasets and Benchmarks，图 1。[原图页](https://arxiv.org/pdf/2212.07514#page=3) · [会议论文页](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ac01e21bb14609416760f790dd8966ae-Abstract.html) | 方法逐行排列，真值用浅灰线，补全值用蓝线。各行复用底部时间轴和图例。 |
| [DAS 单道波形与频谱](03_gji_das_n2n_fig5.png) | Lapins 等，*DAS-N2N*，GJI 2024，图 5。[原图页](https://arxiv.org/pdf/2304.08120#page=9) | 同一通道的原始和处理结果分面，使用相同时间范围。虚线定位同一时刻，通道编号放在图注。 |

对照项目的样本 01，若重点是展示半合成数据构成，可用三行对齐的 Clean、Background noise、Noisy，让读者沿同一时刻看清 `x = y + n`。可在全时段上标出 1–2 s，再用同一窗口看振荡细节。幅值需要直接比较时，各成分采用相同纵轴范围。
