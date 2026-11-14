# 噪声分析指标说明与计算方式

本说明对应本次实际执行的代码和参数。字段名可在结果 CSV、NPZ 或 `results.json` 中查找。

## 1. 数据、符号与计算区域

含噪输入记为 $X$，合成真值记为 $Y$，噪声定义为：

$$
N_{c,t}=X_{c,t}-Y_{c,t}.
$$

实现时先将 $X$、$Y$ 转为 `float64`，再做减法；$N$ 包含存储量化的影响。

用 $\mathrm{U}$ 表示“数据集归一化幅值”这一单位。幅值指标的单位为 $\mathrm{U}$，均方功率为 $\mathrm{U}^2$，PSD 为 $\mathrm{U}^2/\mathrm{Hz}$；这些数值没有物理幅值标定。manifest 的 `normalization` 是交付时声明的共用归一化因子，本轮保留其值，不用它重新缩放数据。

| 区域 | 参与统计的数据 | 作用 |
|---|---|---|
| 完整样本 $F$ | $128$ 道 $\times\,4096$ 点，全部元素 | 描述一个样本的整体情况 |
| 完整单道 | 一道的全部 4096 点 | 描述道间差异 |
| 局部窗口 $w$ | $8$ 道 $\times\,256$ 点或 $8$ 道 $\times\,512$ 点 | 与已有局部 SNR 一一对应 |
| 滑动时间窗 | 每道 256 点，步长 128 点 | 显示时间变化 |

采样率按数据声明取 $f_s=400\,\mathrm{Hz}$，采样间隔为 $\Delta t=1/f_s=0.0025\,\mathrm{s}$。完整样本时长为 $4096/400=10.24\,\mathrm{s}$；首末采样点的时间差为 $4095/400=10.2375\,\mathrm{s}$。局部窗口时长分别为 $0.64\,\mathrm{s}$、$1.28\,\mathrm{s}$，完整铺满样本，无重叠、填充或尾段丢弃。索引从 0 开始，区间采用左闭右开的 $[a,b)$。

除相关分析和 FK 中明确说明的去均值，以及频谱估计中的加窗外，本轮保留原始存储幅值，不滤波、不逐道或逐窗口归一化。各模块的预处理分别记录，不能将它们的能量口径混用。

## 2. 时域指标

设一个统计区域有 $M$ 个噪声元素，展平后为 $n_1,\ldots,n_M$。下列指标分别在完整样本、完整单道和局部窗口内计算。

| 指标及字段 | 计算方式 | 含义与阅读方法 |
|---|---|---|
| 均值 `noise_mean` | $\mu=\frac{1}{M}\sum_{i=1}^{M}n_i$ | 区域的有符号平均偏置，单位 $\mathrm{U}$；正负值可能相互抵消 |
| 标准差 `noise_std` | $\sigma=\sqrt{\frac{1}{M}\sum_{i=1}^{M}(n_i-\mu)^2}$ | 围绕均值的波动强度，单位 $\mathrm{U}$；使用 `ddof=0` |
| 均方根 `noise_rms` | $\operatorname{RMS}=\sqrt{\frac{1}{M}\sum_{i=1}^{M}n_i^2}$ | 包含均值分量的整体幅值强度，单位 $\mathrm{U}$ |
| 有符号极值 `noise_min`、`noise_max` | $\min_i n_i$、$\max_i n_i$ | 分别保留最负和最正的振幅 |
| 绝对峰值 `noise_abs_peak` | $\max_i\lvert n_i\rvert$ | 最大单点幅值，单位 $\mathrm{U}$；对单点极端值敏感 |
| 绝对振幅分位数 `noise_abs_p50/p95/p99/p99_5/p99_9` | 对 $\lvert n_i\rvert$ 排序，取 $q\in\{0.5,0.95,0.99,0.995,0.999\}$ 的分位数 | 描述分布主体与尾部，单位 $\mathrm{U}$；P99 表示约 99% 的绝对振幅位于该值以下或等于该值 |
| 超额峰度 `noise_excess_kurtosis` | $\kappa_{\mathrm{ex}}=\frac{\frac{1}{M}\sum_{i=1}^{M}(n_i-\mu)^4}{\sigma^4}-3$ | 无量纲；高斯总体的理论值为 0，较大的正值表示相对更重的尾部，可能受少量大值或区域内强度不均匀影响 |

RMS 和标准差满足：

$$
\operatorname{RMS}^2=\sigma^2+\mu^2.
$$

均值接近 0 时，两者接近；有明显偏置时，RMS 会更大。

分位数采用 NumPy 的 `method="linear"`。对升序数组 $a_0,\ldots,a_{M-1}$，令：

$$
h=(M-1)q,\qquad j=\lfloor h\rfloor,\qquad g=h-j.
$$

当 $0\le q<1$ 时，在相邻排序值之间插值：

$$
Q_q=(1-g)a_j+g\,a_{j+1}.
$$

若 $j=M-1$，直接取 $a_{M-1}$；端点 $q=0$、$q=1$ 分别取最小值和最大值。[NumPy quantile 定义](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)

峰度使用经验中心矩，对应 SciPy 的 `fisher=True, bias=True`，未做有限样本无偏修正。方差为 0 时峰度未定义，记录空值和 `noise_constant=true`。峰度本身不用于判定数据损坏，也不能证明噪声服从某种分布。[SciPy kurtosis 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html)

振幅直方图统计每个 bin 内的元素数。有符号和绝对振幅分别统计，全部样本使用共同边界，包含全部有限元素；纵轴取对数只影响显示。分位数分布图中的“样本 P99”是各样本分别计算的 P99，不是将全部元素合并后的一个 P99。

## 3. 真值功率、SNR 与区域分组

对任一区域 $R$，令 $\lvert R\rvert$ 为区域内的采样元素数。信号与噪声平均功率定义为：

$$
\begin{aligned}
P_Y(R)&=\frac{1}{\lvert R\rvert}\sum_{(c,t)\in R}Y_{c,t}^{\,2},\\
P_N(R)&=\frac{1}{\lvert R\rvert}\sum_{(c,t)\in R}(X_{c,t}-Y_{c,t})^2.
\end{aligned}
$$

$$
\operatorname{RMS}_Y(R)=\sqrt{P_Y(R)},\qquad
\operatorname{RMS}_N(R)=\sqrt{P_N(R)}.
$$

$$
\begin{aligned}
\operatorname{SNR}(R)
&=10\log_{10}\frac{P_Y(R)}{P_N(R)}\\
&=20\log_{10}\frac{\operatorname{RMS}_Y(R)}
{\operatorname{RMS}_N(R)}.
\end{aligned}
$$

| 字段 | 含义 |
|---|---|
| `signal_power`、`noise_power` | 当前局部窗口的信号、噪声平均功率，单位 $\mathrm{U}^2$ |
| `signal_rms`、`noise_rms` | 当前窗口的信号、噪声 RMS，单位 $\mathrm{U}$ |
| `full_signal_power`、`full_noise_power` | 当前窗口所属完整样本的平均功率参照，单位 $\mathrm{U}^2$ |
| `local_snr_db`、`full_snr_db` | 当前窗口或所属完整样本的 SNR，单位 dB |
| `low_truth_power` | $P_Y(w)<P_Y(F)$；真值平均功率低于所属完整样本时为 true |
| `delta_signal_db` | $\Delta_Y=10\log_{10}\frac{P_Y(w)}{P_Y(F)}$ |
| `delta_noise_db` | $\Delta_N=10\log_{10}\frac{P_N(w)}{P_N(F)}$ |
| `delta_snr_db` | $\operatorname{SNR}(w)-\operatorname{SNR}(F)=\Delta_Y-\Delta_N$ |

0 dB 表示区域内信号和噪声能量相等；−10 dB 表示信号能量为噪声的 1/10，信号 RMS 约为噪声的 0.316 倍。SNR 先合并同一区域的能量再取对数，不平均逐点 SNR 或逐道 dB。

功率分解类别以同一个完整样本为参照。令 $\varepsilon=10^{-10}\,\mathrm{dB}$：

| `category` | 条件 | 含义 |
|---|---|---|
| `signal_lower` | $\Delta_Y-\Delta_N<-\varepsilon$，且 $\Delta_Y<0,\ \Delta_N\le0$ | 真值功率降低更多，噪声没有高于整幅参照 |
| `noise_higher` | $\Delta_Y-\Delta_N<-\varepsilon$，且 $\Delta_Y\ge0,\ \Delta_N>0$ | 噪声功率增加更多，真值没有低于整幅参照 |
| `both` | $\Delta_Y-\Delta_N<-\varepsilon$，且 $\Delta_Y<0,\ \Delta_N>0$ | 真值功率降低，同时噪声功率增加 |
| `not_worse` | $\Delta_Y-\Delta_N\ge-\varepsilon$ | 局部 SNR 未低于整幅 SNR；其绝对值仍可能小于 0 dB |

`low_truth_power` 与以上类别分别保存。`signal_lower` 不是所有低真值窗口的总称；某些低真值窗口还会属于 `both` 或 `not_worse`。它们都是样本内部的相对比较，不能直接用来比较不同样本的物理幅值。

本批数据的实测窗口没有零信号或零噪声功率。边界约定仍保留：仅信号为零时 SNR 为负无穷，仅噪声为零时为正无穷，两者皆零时未定义，分别用 `zero_signal`、`zero_noise`、`zero_both` 标识；非有限 dB 在 CSV 中留空，不加 epsilon。

## 4. PSD、频谱质心与频带指标

### 4.1 PSD 如何计算

PSD 表示不同频率上的功率密度，单位 $\mathrm{U}^2/\mathrm{Hz}$。完整单道使用 Welch 估计：

1. 将 4096 点分成长度 $L=1024$、步长 512 的 7 个片段，起点为 $0,512,\ldots,3072$。
2. 每段乘周期 Hann 窗 $w[n]=\frac12-\frac12\cos(2\pi n/L)$，不去均值或趋势。
3. 对加窗片段计算 FFT，得到 $A[k]$。单边周期图为下式，其中 DC 和 Nyquist 的 $\alpha_k=1$，其余正频率 $\alpha_k=2$。
4. 对同一道的 7 个周期图取算术平均，得到该道 PSD。
5. 对样本内 128 道的 PSD 取算术平均，得到样本 PSD；样本级频谱指标由这条平均 PSD 计算。

$$
S[k]=\frac{\alpha_k\,\lvert A[k]\rvert^2}
{f_s\displaystyle\sum_{n=0}^{L-1}w[n]^2}.
$$

固定参数为 `fs=400, nperseg=1024, noverlap=512, nfft=1024, detrend=False, scaling="density", average="mean"`，窗显式生成后传入。频率 bin 为 0 至 200 Hz，间隔 $\Delta f=400/1024=0.390625\,\mathrm{Hz}$。bin 间隔不等于任意两个频率都能被实际分辨的最小间距，窗函数也会影响谱峰宽度。[SciPy Welch 参数与密度定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)

### 4.2 频域字段

以下公式中的 $S_k=S(f_k)$ 是相应单道、样本或局部窗口的线性 PSD，$\langle\cdot\rangle$ 表示按与 PSD 相同顺序进行的平均。

| 指标及字段 | 计算方式 | 含义与单位 |
|---|---|---|
| PSD 总功率 `psd_power` | $P_{\mathrm{PSD}}=\Delta f\sum_k S_k$ | 该谱估计的功率积分，单位 $\mathrm{U}^2$ |
| 窗加权时域功率 `psd_weighted_time_power` | $P_{\mathrm{win}}=\left\langle\frac{\sum_n(N[n]w[n])^2}{\sum_n w[n]^2}\right\rangle$ | 用于核验 PSD 积分，单位 $\mathrm{U}^2$ |
| 与原功率之差 `psd_minus_raw_power` | $P_{\mathrm{PSD}}-\frac1M\sum_{i=1}^{M}n_i^2$ | 显示分段加窗估计与原始均方功率的差异，单位 $\mathrm{U}^2$ |
| 非 DC 频谱质心 `spectral_centroid_hz` | $\bar f=\frac{\sum_{k:f_k>0}f_kS_k}{\sum_{k:f_k>0}S_k}$，含 200 Hz bin | 功率加权的平均频率，单位 Hz；不是最大谱峰所在频率 |
| DC bin 占比 `psd_dc_fraction` | $\eta_{\mathrm{DC}}=\frac{S_0\Delta f}{P_{\mathrm{PSD}}}$ | 0 Hz bin 在总谱功率中的份额，无量纲 |
| 频带功率 `band_a_b_power` | $P_{\mathcal B}=\Delta f\sum_{k:f_k\in\mathcal B}S_k$ | 指定频带 $\mathcal B$ 的功率，单位 $\mathrm{U}^2$ |
| 频带占比 `band_a_b_fraction` | $\eta_{\mathcal B}=P_{\mathcal B}/P_{\mathrm{PSD}}$ | 指定频带占总谱功率的份额，无量纲；乘 100 后为百分比 |

频带为 $[0,1)$、$[1,5)$、$[5,20)$、$[20,40)$、$[40,100)$、$[100,200]\,\mathrm{Hz}$，按 bin 中心归属。各带无重复，共同覆盖全部单边谱，所以频带功率之和应等于 `psd_power`。DC bin 位于 $[0,1)$ 频带内。

原分析项目中的“频带能量”在本轮用频带功率及其占比描述。`band_*_power` 是 PSD 积分得到的均方量，不是时间域平方和，也没有换算为物理能量；比较时应保留这个口径。

DC 占比是加窗谱中 0 Hz bin 的占比，不能直接写成 $\mu^2/\operatorname{RMS}^2$。同样，Welch 的功率积分应与对应的窗加权时域功率核对；它与未加窗 $\operatorname{RMS}^2$ 可能不同，这种差异本身不表示计算错误。

`psd_zero_power` 标记总谱功率为 0，此时 DC 占比和频带占比留空；`psd_no_positive_frequency_power` 标记正频率功率和为 0，此时频谱质心留空。

### 4.3 局部频谱与 dB 图

局部 8×256、8×512 窗口分别使用 256 点、512 点周期 Hann 周期图：先对窗口内每道计算单边 PSD，再平均 8 道。两种谱的 bin 间隔分别为 1.5625 Hz、0.78125 Hz。不将不连续的低真值区域拼接成新波形。

PSD 图显示：

$$
S_{\mathrm{dB}}(f)=10\log_{10}
\frac{S(f)}{1\,\mathrm{U}^2/\mathrm{Hz}}.
$$

标签为 `dB re 1 unit²/Hz`。零功率不转为有限 dB；保存的数值数组仍是线性 PSD。跨样本中位数和分位区间、低真值分组的中位谱，都先在线性 PSD 上计算，再转 dB。

样本 PSD 的中位曲线，在每个频率上分别对样本取中位数；局部 PSD 对照图在每个频率上分别对该组窗口取中位数。它们不是某一个代表样本或代表窗口的完整频谱。

## 5. 空间相关与带时延互相关

### 5.1 零时延 Pearson 相关

对完整单道噪声先去时间均值，记 $a_t=N_i[t]-\overline{N_i}$、$b_t=N_j[t]-\overline{N_j}$。相关矩阵 `correlation` 的元素为：

$$
\rho_{ij}=
\frac{\displaystyle\sum_{t=0}^{4095}a_tb_t}
{\displaystyle\sqrt{\sum_{t=0}^{4095}a_t^2}
\sqrt{\sum_{t=0}^{4095}b_t^2}}.
$$

相关系数无量纲，理论范围为 −1 至 1。接近 1 表示同步同相变化，接近 −1 表示同步反相变化；接近 0 表示零时延的线性关系较弱，不代表两个通道独立。RMS 用来描述强度，相关系数用来描述去均值后的波形关系。

| 字段 | 计算方式 |
|---|---|
| `correlation_median/p25/p75/p05/p95` | 对间隔 $d$ 的所有有效通道对 $(i,i+d)$，取有符号相关系数 $\rho_{i,i+d}$ 的相应分位数 |
| `abs_correlation_median` | 对上述通道对的 $\lvert\rho_{i,i+d}\rvert$ 取中位数 |
| `spatial_adjacent_abs_corr_median` | 每个样本 $d=1$ 时的绝对相关中位数；报告中的 split 汇总再对样本取中位数 |
| `spatial_constant_channels` | 完整记录上方差为 0 的通道数量 |
| `valid_count`、`total_count` | 该间隔的有效通道对数和全部通道对数；后者为 $128-d$ |

零时延间隔为 1、2、4、8、16、32、64 道。常数通道的相关系数未定义，矩阵相应位置为 NaN，CSV 留空并保留状态；有效通道的对角线应在数值容差内为 1。

### 5.2 带时延相关峰

对间隔 1、2、4、8、16 道的通道对，搜索整数时延 $\ell\in[-128,128]$。令 $\mathcal T_\ell$ 为两个下标都有效的位置集合：

$$
\mathcal T_\ell=
\{t:0\le t<4096,\ 0\le t+\ell<4096\}.
$$

$$
r_{ab}(\ell)=
\frac{\displaystyle\sum_{t\in\mathcal T_\ell}a_tb_{t+\ell}}
{\displaystyle\sqrt{\sum_{t=0}^{4095}a_t^2}
\sqrt{\sum_{t=0}^{4095}b_t^2}}.
$$

分母固定为两个完整去均值记录的范数，边界不循环回卷，也不在每个截短重叠区重新计算 Pearson 相关系数。时间延迟为 $\tau=\ell/400\,\mathrm{s}$，搜索范围为 $\pm0.32\,\mathrm{s}$。

| 字段 | 含义 |
|---|---|
| `signed_peak` | 在 $\lvert r_{ab}(\ell)\rvert$ 最大位置保存的有符号相关值 |
| `lag_samples`、`lag_s` | 所选峰值的采样点延迟与秒数；正值表示 b 的对应变化比 a 更晚 |
| `tie_count` | 在当前浮点计算结果中，绝对相关精确等于最大值的位置数 |
| `at_search_boundary` | 峰值是否位于 −128 或 +128 点；为 true 时，搜索范围外仍可能存在更大的峰 |
| `valid`、`status` | 是否有可计算的通道对；常数通道标记 `constant_channel` |

并列峰先选 $\lvert\ell\rvert$ 最小者，再选 $\ell$ 最小者。lag 只描述当前数组顺序下的延迟，不直接换算地理传播方向或 $\mathrm{m/s}$。

## 6. FK 结构指标

### 6.1 变换及坐标

先对每道去时间均值，再乘空间和时间两个方向的周期 Hann 窗。对得到的 $128\times4096$ 波场做二维 FFT，保存空间轴移位后的平方幅值：

$$
B_{q,k}=
\left\lvert
\mathcal F_{\mathrm{2D}}
\left\{
\left(N_{c,t}-\overline N_c\right)
w_c^{(\mathrm{space})}w_t^{(\mathrm{time})}
\right\}_{q,k}
\right\rvert^2.
$$

$B_{q,k}$ 对应 `fk_power`，$q$、$k$ 分别是空间波数和时间频率的 bin 索引。

时间轴只保存 0 至 200 Hz 的非负频率，但功率不对正频率翻倍；空间轴保留完整正负波数。前向 FFT 未除以元素数，因此 `fk_power` 是该变换约定下的 FFT 平方幅值，不是前述按 Hz 归一化的 PSD 或原始平均功率。

| 坐标 | 计算方式 | 单位及间隔 |
|---|---|---|
| `fk_frequencies_hz` | `rfftfreq(4096, d=1/400)` | Hz，间隔 $\Delta f=400/4096=0.09765625\,\mathrm{Hz}$ |
| `fk_wavenumbers_cycles_per_channel` | `fftshift(fftfreq(128, d=1))` | cycles/channel，间隔 $\Delta k=1/128=0.0078125\,\mathrm{cycles/channel}$ |

通道物理间距缺失，正负波数只表示数学方向。它们不能直接命名为某个实际地理方向，或据此给出物理传播速度。

### 6.2 功率分布指标

分别在 `all` 对应的 $0<f<200\,\mathrm{Hz}$ 和 `5_20` 对应的 $5\le f<20\,\mathrm{Hz}$ 范围计算。设该范围含 $K$ 个二维谱点，功率为 $B_j$，则：

$$
E=\sum_{j=1}^{K}B_j,\qquad p_j=\frac{B_j}{E}.
$$

$K$ 包含该频带内的全部空间波数点，包括零波数和空间 Nyquist 点。下表中的 $E_+$、$E_-$、$E_0$、$E_{\mathrm{Nyq}}$ 分别为正波数、负波数、零波数和空间 Nyquist 点的功率和。

| 字段后缀，前缀为 `fk_all_` 或 `fk_5_20_` | 公式 | 含义 |
|---|---|---|
| `entropy` | $H=-\frac{\sum_{j=1}^{K}p_j\ln p_j}{\ln K}$，约定 $0\ln0=0$ | 归一化谱熵，无量纲；接近 0 表示功率集中在少量谱点，接近 1 表示分布更均匀 |
| `top1pct_fraction` | $C_{1\%}=\sum_{j=1}^{\lceil0.01K\rceil}p_{(j)}$，$p_{(j)}$ 按降序排列 | 功率最大的约 1% 谱点承载了多少份额；越大表示越集中 |
| `positive_fraction` | $E_+/E$ | 波数 $k>0$ 的功率份额 |
| `negative_fraction` | $E_-/E$ | 波数 $k<0$ 且排除空间 Nyquist 点的功率份额 |
| `zero_fraction` | $E_0/E$ | 波数 $k=0$ 的功率份额 |
| `nyquist_fraction` | $E_{\mathrm{Nyq}}/E$ | 空间 Nyquist 点 $k=-0.5$ 的功率份额 |
| `directional_balance` | $D=\frac{E_+-E_-}{E_++E_-}$ | 范围为 −1 至 1；正值偏正波数，负值偏负波数，0 表示两侧总功率相等 |

四种波数份额相加应为 1。空间 Nyquist 点在偶数长度 FFT 中保存为 −0.5，单独列出，不纳入负方向。时间 DC 和时间 Nyquist 不参与上述两个频率范围。

方向平衡的分母只包括正、负方向功率；四种份额的分母是该频带全部功率。方向平衡接近 0 仍可能包含两侧相抵的结构，不能据此认定没有相干噪声。谱熵也同时受频率分布和空间分布影响，不单独证明存在或不存在传播波。

总功率为 0 时结构指标未定义，`status=zero_power`；正负方向功率和为 0 时方向平衡未定义，`direction_status=undefined`。FK 图显示：

$$
B_{\mathrm{dB}}(q,k)=10\log_{10}
\frac{B_{q,k}}{\max_{q',k'}B_{q',k'}}.
$$

该图只比较谱形，不能按不同图的颜色比较噪声绝对强度。

## 7. 时间变化指标

每道 4096 点记录使用 256 点窗、128 点步长，共 31 个滑动窗口。令 $r=0,\ldots,30$，起点为 $s_r=128r$，终点为 $s_r+256$。起止点和中心时间分别保存为 `sliding_start_sample`、`sliding_stop_sample`、`sliding_center_s`。中心时间为：

$$
t_r=\frac{s_r+128}{400}\,\mathrm{s},
$$

取值从 $0.32\,\mathrm{s}$ 到 $9.92\,\mathrm{s}$。

| 字段或报告指标 | 计算方式 | 含义 |
|---|---|---|
| `sliding_rms[c,r]` | $\operatorname{RMS}_{c,r}=\sqrt{\frac1{256}\sum_{n=0}^{255}N_{c,s_r+n}^{\,2}}$ | 每道每个滑动窗口的未加窗 RMS，单位 $\mathrm{U}$ |
| `time_psd[c,r,f]` | 对该道该窗计算周期 Hann 单边周期图，`nfft=256, detrend=False, scaling=density` | 时变频谱，单位 $\mathrm{U}^2/\mathrm{Hz}$，无边界补齐 |
| `time_psd_channel_median[r,f]` | $\widetilde S_{r,k}=\operatorname{median}_c S_{c,r,k}$ | 显示跨道较普遍的谱形；代表通道索引 64 的时频图另行保留 |
| `time_power_channel_p05/p25/p75/p95[r]` | 先计算 $P_{c,r}=\Delta f\sum_k S_{c,r,k}$，再对 128 道功率取分位数 | 描述同一时间窗的道间功率差异，单位 $\mathrm{U}^2$ |
| 报告中的滑动 RMS 最大/中位比 | $A_{\mathrm{RMS}}=\frac{\max_{c,r}\operatorname{RMS}_{c,r}}{\operatorname{median}_{c,r}\operatorname{RMS}_{c,r}}$，再按 split 汇总 | 无量纲；同时包含道间和时间差异，不是单独的时间平稳性检验 |

`time_power_channel_*` 不是先对 PSD 取分位数再积分的结果。这两种运算的顺序不同。滑动 RMS 使用原始均方值，时变 PSD 功率使用 Hann 窗加权值，也应分开阅读。

`block_noise_rms_256/512`、`block_truth_power_256/512`、`block_snr_db_256/512` 是无重叠 8 道局部网格的指标，分别对应局部噪声 RMS、真值平均功率和 SNR。它们与上述重叠的单道滑动网格分开保存。

## 8. 数量、占比与跨样本汇总

| 字段或标记 | 计算方式及分母 |
|---|---|
| `n_windows` | 当前 split、窗口尺寸、真值分组及功率分解类别共同选中的窗口数 |
| `n_samples` | 其中至少有一个窗口的样本数，以 `(split,local_index)` 联合去重 |
| `n_total_samples_processed` | 当前 split 或全量范围内已处理的全部样本数，包含没有该类窗口的样本 |
| `n_below0`、`n_below_minus10` | 当前组内 SNR 严格小于 0、−10 dB 的窗口数 |
| `below0_fraction`、`below_minus10_fraction` | 上述计数除以当前组的 `n_windows`；空组时占比未定义 |
| `area_fraction` | 每个样本内该真值分组的窗口数，除以该样本该尺寸的全部窗口数 256 或 128 |
| `sample_area_fraction_*` | 每样本先计算当前真值分组和 category 联合选区占整幅的面积比例，再在当前 split 的全部样本上取分位数；无该选区的样本贡献 0 |
| `*_n_finite` | 对应指标参与分位数计算的有限值数量 |
| `*_min/p05/p25/p50/p75/p95/max` | 对当前汇总组中的该项指标取最小值、5%、25%、50%、75%、95% 分位数和最大值 |

两种尺寸分别统计。窗口等面积且无重叠，所以某一尺寸内窗口数占比等于该网格下的时空面积占比。两种网格来自同一批数据，不能合并当作两批独立观测。

对当前分组的窗口集合 $\mathcal W_G$，阈值为 $\tau$ 时，低 SNR 占比为：

$$
p_G(\tau)=
\frac{\#\{w\in\mathcal W_G:\operatorname{SNR}(w)<\tau\}}
{\#\mathcal W_G},
\qquad \tau\in\{0,-10\}\,\mathrm{dB}.
$$

例如训练集 $8\times256$ 的低真值组有 44,871 个窗口，其中 33,119 个满足 $\operatorname{SNR}<0\,\mathrm{dB}$，所以该组内部占比为 $\frac{33119}{44871}\approx73.81\%$。使用全部训练窗口作分母时，则是 $\frac{34436}{61440}\approx56.05\%$。两个数回答的问题不同。

`noise_abs_p99_p50` 表示“各窗口绝对振幅 P99 的中位数”，不表示全部噪声元素合并后的 P99。样本指标先逐样本计算，再按 split 汇总；“相邻道绝对相关的样本中位数”等两层统计，也不能与把全部通道对合并后直接取中位数混用。

报告中的区间均为数据分布分位区间，不是置信区间。各窗口存在相关性，本轮不进行独立样本显著性推断。

## 9. 验证指标与状态

| 验证字段或方法 | 计算方式 | 应如何阅读 |
|---|---|---|
| `baseline_power_max_relative_error` | 当前窗口功率与旧基线之差的绝对值，除以正的参照功率，再取最大值 | 无量纲，用于确认接续的是同一口径 |
| `baseline_snr_max_abs_error_db` | 当前 SNR/分解项与旧基线对应值的最大绝对差 | 单位 dB |
| `coarse_fine_power_max_relative_error` | 512 点窗口功率与对应两个 256 点窗口功率平均值比较 | 只合并线性功率，不平均 SNR 的 dB 值 |
| `*_psd_weighted_time_max_abs_error` | PSD 积分与对应窗加权时域功率的最大绝对差 | 单位 $\mathrm{U}^2$，用于谱能量守恒检查 |
| `*_psd_band_partition_max_abs_error` | 频带功率之和与 PSD 总功率的最大绝对差 | 单位 $\mathrm{U}^2$，用于频带分区检查 |
| `correlation_symmetry_max_abs_error`、`correlation_diagonal_max_abs_error`、`correlation_range_excess` | 检查相关矩阵对称、有效对角线为 1，以及超出理论范围的数值量 | 浮点计算允许很小的舍入差异，不人为裁剪参与计算的数值 |
| `lag_direct_max_abs_error` | FFT 计算的归一化相关与独立有效切片点积的最大绝对差 | 无量纲，检查 lag 符号和非循环边界 |
| `fk_parseval_abs_error`、`fk_parseval_relative_error` | 对照窗加权时域总能量与由 FFT 功率恢复的总能量；相对值再除以时域总能量 | 恢复时正时间频率加倍，DC/Nyquist 不加倍，再除以 $128\times4096$；零时域能量时实现将相对误差记为 0，结构指标仍为未定义 |
| SHA-256、文件字节数 | 对输入、脚本和产物留档，并在执行前后或验收时比较 | 用于检查文件一致性，不是噪声强度或数据真实性指标 |

数学上未定义的字段在 CSV/JSON 中保存为空值，在 NPZ 中保留 NaN 并通过对应状态标记说明；它们不参与有限值中位数。原始输入出现 NaN/Inf 属于输入错误，会停止执行。

## 10. 到哪里查数据和实现

| 文件 | 内容 |
|---|---|
| `sample_metrics.csv`、`channel_metrics.csv` | 样本和完整单道时域指标；样本表另含 FK 等指标 |
| `window_metrics.csv` | 两种窗口的时域、局部频谱、SNR、分组及位置 |
| `spectral_metrics.csv` | 完整单道和样本的 PSD 派生指标 |
| `spatial_metrics.csv` | `zero_lag` 间隔汇总及 `lag_pair` 通道对结果 |
| `group_summary.csv`、`sample_region_summary.csv` | 分组描述统计和每样本区域占比 |
| `sample_summary.csv` | 各样本指标在 split 内的分布汇总 |
| `arrays/{split}_{index:03d}.npz` | PSD、相关矩阵、FK 线性功率、两种局部网格和时变数据 |
| `histogram.npz` | 全量振幅直方图边界、计数及各 split 的计数 |
| `source/noise_spectral.py` | 时域、Welch、局部周期图和滑动谱实现 |
| `source/noise_spatial.py` | Pearson、带时延相关和 FK 实现 |
| `source/analyze_noise_characteristics.py` | 输入检查、SNR 对照、分组、汇总和保存 |
| `source/noise_report.py` | 曲线分位数、分组绘图和报告的汇总顺序 |

同一个字段出现在不同表中时，先确认其统计区域。完整样本、单道、局部窗口的数值可以使用同一公式，但参与计算的元素与汇总权重不同。
