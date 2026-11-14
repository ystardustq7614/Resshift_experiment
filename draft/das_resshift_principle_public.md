# ResShift 原理图 · 公开示例版

对应图片：`das_resshift_principle_public.png`。沿用 [静序设计理念](das_resshift_design.md)；本版只保留原理图，移除了下方独立的模型输入输出框。

## 公开参考与使用方式

采用 [PyLops 官方 Synthetic seismic 教程](https://pylops.readthedocs.io/en/latest/gallery/plot_seismicevents.html) 的二维线性地震事件示例作为参考，按其公开参数重新计算波场，不裁切或复制网页图片，不读取本项目任何训练或测试数组。

事件关系参考 [linear2d 官方说明](https://pylops.readthedocs.io/en/latest/api/generated/pylops.utils.seismicevents.linear2d.html)：到时为 t_i(x) = t0_i + sin(theta_i) x / v。本图以解析 Ricker 子波计算连续到时，因而不是 PyLops 离散插值输出的逐点复现。

- 空间：201 点，间隔 2 m，范围 −200 至 200 m。
- 时间：501 点，间隔 0.004 s，范围 0 至 2 s。
- 子波：20 Hz Ricker。
- 速度：1500 m/s。
- 三个事件的 t0：[0.2, 0.7, 1.6] s；角度：[40, 0, −60] 度；幅值：[1.0, 0.6, −2.0]。
- 示意含噪观测 X：在纯净示例 Y 上另加标准差为 0.25 的独立高斯噪声。这不是官方教程提供的实测记录。

## 扩散与图示约定

扩散状态按当前实验的 15 步指数调度构造，power=0.3、kappa=2、min_noise_level=0.04、sqrt(eta_T)=0.99。使用逐步独立的高斯增量构造一条正向马尔可夫链，显示 x0、x3、x9、x15。固定随机种子为 20261108。

图中 X−Y 为观测残差；ε 是额外的扩散高斯扰动。右侧 X 通过“加噪初始化”箭头连接终态，反向过程始终以 X 为条件。x_T≈X+kappa sqrt(eta_T) ε 表达终点分布的近似，不表示同一个噪声实现在各时间步反复使用。

全部五张波场图共用 RdBu_r 对称显示范围 [−2, 2]，对应公开教程的参考振幅范围；超出范围的数值仅在显示时饱和，原始计算不裁剪。横轴为空间，纵轴为时间并向下增加。本图仅作原理说明，不表示本模型在该公开示例上的预测或测试表现。

ResShift 原理参考：[Yue et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/2ac2eac5098dba08208807b65c5851cc-Paper-Conference.pdf)。
