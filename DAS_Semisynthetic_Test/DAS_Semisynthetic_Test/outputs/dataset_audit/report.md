# 数据集全量审计报告 (Dataset Comprehensive Audit Report)

> **审计执行状态**：`通过 (PASSED)`  
> **审计时间**：`2026-10-24 15:53:45` | **执行耗时**：`31.13 s` | **随机种子**：`20261024`  
> **工作环境**：`Windows-10-10.0.19045-SP0` | `Python 3.13.11` | `NumPy 2.4.2` | `Matplotlib 3.10.8`

---

## 1. 核心成果一：完整性结果 (Integrity Audit)

本次审计对数据包内的所有数据文件实施了**逐文件物理结构校验**与**逐元素全量数值扫描**（非抽样）。

### 1.1 扫描覆盖率与统计汇总

- **发现数据包文件总数**：`24` 个（覆盖 `dataset/`、`examples/`、`scripts/`、`environment/`、`outputs/` 及文档）。
- **正式数据数组文件**：`6` 个 NPY 文件（`train_x`, `train_y`, `val_x`, `val_y`, `test_x`, `test_y`），成功读取率 **100%**。
- **补充样例文件**：`6` 个 NPZ 文件（`sample_01` 至 `sample_06`），每个均完整解压并通过 ZIP CRC32 校验，解压成功率 **100%**。
- **扫描样本对总数**：`312` 对（`train`: 240, `val`: 36, `test`: 36），单数组样本总计 `624` 个。
- **实际扫描元素总数**：`336,592,896` 个浮点元素（正式数据 327,155,712 元素 + 样例 9,437,184 元素），覆盖率 **100.0%**。
- **非有限值计数 (NaN / +Inf / -Inf)**：全量元素中 **0 个 NaN**，**0 个 +Inf**，**0 个 -Inf**（100% 数值有限）。
- **全零样本 / 恒定样本**：**0 个**（未发现任何常数或全零样本）。
- **全零通道 / 恒定通道**：**0 个**（未发现任何单通道静音或死通道）。
- **完全重复样本**：**0 个**（跨 split 与 split 内部均无字节级或数值级完全相同样本）。

### 1.2 物理存储与文件头结构审计

根据 NPY 标准格式规范，读取文件头魔数、主次版本号、字典头长度，并基于 `shape * itemsize` 独立推算文件预期长度：

| 文件相对路径 | 实际大小 (Bytes) | NPY 版本 | Header 偏移 | 存储排列 | 实际 Shape | Dtype | 推算文件长度 | 长度匹配状态 |
|---|---:|:---:|---:|:---:|:---:|:---:|---:|:---:|
| `dataset/test_x.npy` | 37,748,864 | 1.0 | 128 B | C (row-major) | `(36, 128, 4096)` | `float16` | 37,748,864 B | ✅ 精确一致 |
| `dataset/test_y.npy` | 37,748,864 | 1.0 | 128 B | C (row-major) | `(36, 128, 4096)` | `float16` | 37,748,864 B | ✅ 精确一致 |
| `dataset/train_x.npy` | 251,658,368 | 1.0 | 128 B | C (row-major) | `(240, 128, 4096)` | `float16` | 251,658,368 B | ✅ 精确一致 |
| `dataset/train_y.npy` | 251,658,368 | 1.0 | 128 B | C (row-major) | `(240, 128, 4096)` | `float16` | 251,658,368 B | ✅ 精确一致 |
| `dataset/val_x.npy` | 37,748,864 | 1.0 | 128 B | C (row-major) | `(36, 128, 4096)` | `float16` | 37,748,864 B | ✅ 精确一致 |
| `dataset/val_y.npy` | 37,748,864 | 1.0 | 128 B | C (row-major) | `(36, 128, 4096)` | `float16` | 37,748,864 B | ✅ 精确一致 |

> [!NOTE] 结论
> 所有 6 个正式 NPY 文件均采用标准 NPY 1.0 格式、小端序、C 连续（row-major）排列，文件头长度均为 128 字节，数据载荷紧随其后，**不存在任何额外尾部字节或文件截断**。

### 1.3 NPZ 补充样例物理与数学关系审计

对 `examples/` 下 6 个 NPZ 文件逐一解压读取，验证安全加载（`allow_pickle=False`）与混合物理关系：

| 样例文件 | 压缩包 CRC 校验 | 包含成员 | 采样率声明 | 数据类型 | 形状 | $x = y + n$ 最大绝对误差 | 验证状态 |
|---|:---:|:---:|:---:|:---:|:---:|---:|:---:|
| `examples/sample_01_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |
| `examples/sample_02_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |
| `examples/sample_03_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |
| `examples/sample_04_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |
| `examples/sample_05_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |
| `examples/sample_06_arrays.npz` | ✅ 通过 (None) | `y,n,x,fs_hz,metadata_json` | `400.0 Hz` | `float32` | `(128, 4096)` | `0.000000e+00` | ✅ 精确恒等 |

> [!NOTE] 样例与正式数据的尺度差异
> 补充样例保持了原始生成时的未归一化物理浮点数值（float32，`fs_hz=400.0`），且 $x = y + n$ 精确到 $0.0$ 误差。正式数据 `dataset/*.npy` 则是已经过 $q_{99.5}(|x|)$ 除法缩放后的 float16 数组。

---

## 2. 核心成果二：基本信息表与物理量/单位表 (Dataset Specification)

严格遵守规范，对每个属性标注获取方式（直接读取 / 代码元数据声明 / 间接计算 / 无法确定），并提供依据与公式。

### 2.1 数据集综合基本信息表

| 属性类别 | 属性名称 | 实测值 | 声明值 | 物理/表示单位 | 获取方式 | 证据来源与计算公式 | 验证状态 |
|---|---|---|---|---|---|---|:---:|
| **数据量** | train 样本数 | `240` | `240` | 样本对 (pairs) | 直接读取 | `train_x.npy` 第 0 维，`config.json` | ✅ 一致 |
| **数据量** | val 样本数 | `36` | `36` | 样本对 (pairs) | 直接读取 | `val_x.npy` 第 0 维，`config.json` | ✅ 一致 |
| **数据量** | test 样本数 | `36` | `36` | 样本对 (pairs) | 直接读取 | `test_x.npy` 第 0 维，`config.json` | ✅ 一致 |
| **数据量** | 总样本对数 | `312` | `312` | 样本对 (pairs) | 间接计算 | $N_{train} + N_{val} + N_{test}$ | ✅ 一致 |
| **数据量** | 实际扫描总元素数 | `327,155,712` | - | 元素数 (elements) | 间接计算 | $312 \times 2 \times 128 \times 4096$ | ✅ 完整 |
| **数据量** | 磁盘占用总字节数 | `326,989,952` | - | 字节 (Bytes, ~311.8 MB) | 直接读取 | 6 个 NPY 文件大小累计求和 | ✅ 完整 |
| **网格** | 空间通道数 ($N_{ch}$) | `128` | `128` | 通道 (channels) | 直接读取 | 数组第 1 维 `shape[1]`，所有样本恒定 | ✅ 一致 |
| **网格** | 时间采样点数 ($N_t$) | `4096` | `4096` | 采样点 (samples) | 直接读取 | 数组第 2 维 `shape[2]`，所有样本恒定 | ✅ 一致 |
| **网格** | 离散网格尺寸 | `128 × 4096` | `128 × 4096` | 网格点 | 直接读取 | 单样本二维切片大小 | ✅ 一致 |
| **网格** | 物理通道间距 ($dx$) | 未知 | 无 | 米 ($m$) | **无法确定** | 代码注明缺少间距，未提供测线几何 | ⚠️ 未知 |
| **Shape** | 磁盘存储 Shape | `[N, 128, 4096]` | `[N, 128, 4096]` | `[sample, ch, time]` | 直接读取 | NPY 文件头声明与代码读取接口 | ✅ 一致 |
| **Shape** | 模型输入 Shape | - | `[B, 1, 128, 4096]` | `[B, C, H, W]` | 代码声明 | `train_semisup_stage2.py` 第 38 行添加特征通道维 | ✅ 确认 |
| **数据类型** | 存储精度与字节序 | `float16`, little-endian | `float16` | 16-bit 浮点数 | 直接读取 | NPY Header `descr: '<f2'` | ✅ 一致 |
| **时间轴** | 采样频率 ($f_s$) | `400.0` | `400.0` | 赫兹 (Hz) | 元数据/代码声明 | `examples/*.npz` 中 `fs_hz`，脚本中 `FS=400.0` | ⚠️ 声明 |
| **时间轴** | 采样间隔 ($\Delta t$) | `0.0025` | `2.5` | 秒 ($s$) / 毫秒 ($ms$) | 间接计算 | $\Delta t = 1 / f_s$ | ✅ 确认 |
| **时间轴** | 窗口物理总时长 | `10.24` | `10.24` | 秒 ($s$) | 间接计算 | $T_{window} = N_t / f_s = 4096 / 400.0$ | ✅ 确认 |
| **时间轴** | 首末点时间跨度 | `10.2375` | - | 秒 ($s$) | 间接计算 | $T_{span} = (N_t - 1) / f_s = 4095 / 400.0$ | ✅ 确认 |
| **时间轴** | 绝对时间原点 ($t_0$) | 未知 | 未提供 | UTC 时间戳 | **无法确定** | 数据为截取片段，缺少绝对时钟标定 | ⚠️ 未知 |
| **空间轴** | 通道表示方式 | `0 到 127` | `0 到 127` | 通道相对索引 | 直接读取 | 数组离散空间下标 | ✅ 一致 |
| **空间轴** | 起始通道在测线桩号 | 声明为 141 | 141 | 原始测线道号 | 代码声明 | `prepare_semisup_stage1.py` 中 `START_CHN=141` | ⚠️ 声明 |
| **空间轴** | 测线物理覆盖范围 | 未知 | 无 | 米 ($m$) | **无法确定** | $dx$ 未知，无法计算 $(N_{ch}-1) \times dx$ | ⚠️ 未知 |
| **幅值** | 原始数据物理单位 | 未知 | 无 | 应变/应变率/计数 | **无法确定** | 缺少标定曲线与仪器量纲记录 | ⚠️ 未知 |
| **幅值** | 归一化后幅值单位 | 无量纲相对幅值 | 相对量 | 无量纲 (normalized) | 直接读取 | 数值已除以各样本分位数 | ✅ 一致 |
| **幅值** | 归一化计算公式 | $q_{99.5}(\|x_{orig}\|)$ | $q_{99.5}(\|x_{orig}\|)$ | 除数因子 | 间接计算/实测 | 实测各样本 $P_{99.5}(\|x\|) = 1.000$ | ✅ 吻合 |
| **幅值** | 归一化除数分布 | `[116.99, 4494.98]` | - | 原始数值尺度 | 直接读取 | `manifest.csv` 中 `normalization` 字段 | ✅ 完整 |
| **幅值** | 残差定义 | $n_{est} = x - y$ | $n = x - y$ | 无量纲相对幅值 | 间接计算 | 线性减法计算，实测 RMS 均值 0.201 | ✅ 确认 |

### 2.2 物理量与单位明细核查表

| 物理/统计对象 | 实测取值/范围 | 声明值 | 明确单位 | 证据来源与获取方式 | 约束与核查结论 |
|---|---|---|:---:|---|---|
| **原始波形幅值** | 缺少原始数组 | - | **未知** (待标定) | **无法确定**：包内仅含归一化后 NPY 和除数，无原始 MAT 标定表 | 严禁凭 DAS 名称猜测为应变或应变率，必须标为“未知”。 |
| **归一化幅值** | 实测均值 `0.000`, RMS `0.231` | - | **无量纲** (normalized) | 直接读取：全量 312 样本扫描计算 | 每个样本幅值均满足约 99.5% 的数据点分布在 `[-1.0, +1.0]` 内。 |
| **时间** | 离散点 0..4095，时间 0..10.24 | 10.24 | **秒 ($s$)** / **点** | 间接计算：依赖 $f_s=400$ Hz 声明 | 严格区分窗口长度 $10.24 s$ 与首末点跨度 $10.2375 s$。 |
| **采样频率** | `400.0` | `400.0` | **赫兹 (Hz)** | 代码/NPZ 声明：`fs_hz` | 属于元数据与代码声明，无法从二进制纯波形本身逆向反推。 |
| **空间坐标** | 索引 `0` 至 `127` | `128 channels` | **通道索引 (channel index)** | 直接读取：数组离散维度 | 严禁编造米制坐标；物理距离不可知。 |
| **视速度斜率 (moveout)** | `[-0.006200, +0.006200]` | - | **秒/道 (s/channel)** | 直接读取：`manifest.csv` 字段 | 仅在通道间距确知时才可换算为 $m/s$；当前保留为 $s/ch$。 |
| **信噪比 (SNR)** | 目标 `{-3, 0, 3, 6, 10, 15}` | 同左 | **分贝 (dB)** | 直接读取：`manifest.csv` 目标与实测字段 | 实测 SNR 与目标 SNR 偏差 $< 10^{-6}$ dB，在加噪时严格控制。 |
| **震相类别 (phase)** | `single` (156) / `P-S` (156) | 各 50% | **无量纲 (分类标签)** | 直接读取：`manifest.csv` 字段 | 类别各占正好 50%，无任何缺失或非法字符。 |
| **P-S 到时差** | `[1.002, 3.993]` (P-S 样本) | `1.0–4.0` | **秒 ($s$)** | 直接读取：`manifest.csv` 字段 | single 模式下 100% 合理留空；P-S 模式下 100% 存在有效数值。 |
| **合成中心频率** | `[7.068, 14.000]` | `5–20` | **赫兹 (Hz)** | 直接读取：`manifest.csv` 字段 | 为合成波形的中心调制频率，非单点瞬时傅氏谱峰。 |

### 2.3 元数据字段全量审计明细

全量 312 行元数据字段逐项完整性检查：

| 字段名称 | 数据类型 | 描述说明 | 声明单位 | 总行数 | 缺失行数 | 合理留空 | 异常缺失 | 缺失率 (适用行) |
|---|---|---|:---:|---:|---:|---:|---:|---:|
| `split` | `string (categorical)` | Dataset split (train, val, test) | `dimensionless` | 312 | 0 | 0 | 0 | `0.00%` |
| `local_index` | `int64` | Index within the split array (0-based) | `index` | 312 | 0 | 0 | 0 | `0.00%` |
| `global_index` | `int64` | Global sample index across all splits (0-311) | `index` | 312 | 0 | 0 | 0 | `0.00%` |
| `target_snr_db` | `float64` | Prescribed target SNR level (-3, 0, 3, 6, 10, 15) | `dB` | 312 | 0 | 0 | 0 | `0.00%` |
| `measured_snr_db` | `float64` | Achieved SNR computed during synthesis with signal mask | `dB` | 312 | 0 | 0 | 0 | `0.00%` |
| `phase_mode` | `string (categorical)` | Phase synthesis mode (single or P-S) | `dimensionless` | 312 | 0 | 0 | 0 | `0.00%` |
| `p_s_interval_s` | `float64 (optional)` | P-S arrival time difference in seconds; not applicable to single phase | `s` | 312 | 156 | 156 | 0 | `0.00%` |
| `moveout_s_per_channel` | `string (float list)` | Waveform moveout slope(s) per channel; semicolon-separated for P-S | `s/channel` | 312 | 0 | 0 | 0 | `0.00%` |
| `frequency_hz` | `string (float list)` | Phase synthesis frequency peak(s); semicolon-separated for P-S | `Hz` | 312 | 0 | 0 | 0 | `0.00%` |
| `normalization` | `float64` | Scale divisor = q99.5(|x_original|) used to normalize both x and y | `raw waveform amplitude (uncalibrated)` | 312 | 0 | 0 | 0 | `0.00%` |
| `noise_cut_ids` | `string (int list)` | Semicolon-separated cut IDs of spliced pre-event noise records | `cut_id (integer list)` | 312 | 0 | 0 | 0 | `0.00%` |
| `noise_seam_samples` | `string (int list)` | Time sample indices of noise crossfade seams | `sample index` | 312 | 0 | 0 | 0 | `0.00%` |
| `noise_boundary_difference_percentile` | `float64` | Max boundary difference percentile across seams (QC metric) | `ratio / percentile` | 312 | 0 | 0 | 0 | `0.00%` |
| `noise_adjacent_corr_increase` | `float64` | Max adjacent channel correlation increase at seams (QC metric) | `correlation difference` | 312 | 0 | 0 | 0 | `0.00%` |

### 2.4 数据集划分与 Holdout 约束核查

- **划分样本数**：`train` 240 对，`val` 36 对，`test` 36 对，完全符合 `config.json` 声明。
- **保留切片 (Holdout Cuts)**：`config.json` 声明的保留 ID 为 `[294, 296, 332]`。
- **切片泄漏排查**：经全量比对，`manifest.csv` 中所有 split 样本的 `noise_cut_ids` **均未包含任何保留切片 ID**，零泄漏。
- **跨 Split 切片交叉排查**：`train` (56 个切片)、`val` (12 个切片)、`test` (12 个切片) 的切片集合**完全互斥（两两交集为空）**，且与 `config.json` 的 `noise_cut_ids_by_split` 100% 精确一致。

---

## 3. 核心成果三：可复现的分层随机样本图 (Representative Sample Plots)

所有样本均从正式数据集 `dataset/` 中抽取，使用固定种子 `SEED = 20261024`，抽样规则先于绘图确定，严格保证可复现性。

### 3.1 抽样规则与选取样本清单

- **6 个主样本**：按 6 档 SNR 梯级各抽取 1 个，兼顾 `train` (2个)、`val` (2个)、`test` (2个) 以及 `single` (3个)、`P-S` (3个)。
- **3 个补充样本**：丰富覆盖，确保每个 split 内部均同时具备 `single` 与 `P-S` 样本（达到每个 split 恰好 3 个样本，共 9 个）。

| 序号 | 抽样层级 | 全局索引 | Split | Local 索引 | 目标 SNR | 震相模式 | Moveout (s/ch) | 归一化除数 | 对称色标范围 $v_{max}$ | 样本图像文件 |
|:---:|:---:|---:|:---:|---:|---:|:---:|:---:|---:|---:|:---:|
| 1 | `primary` | `#222` | `train` | `222` | `-3.0 dB` | `single` | `+0.003800` | 128.25 | `[-1.000, +1.000]` | [`sample_01_glob_222_train_snr_-3db.png`](figures/sample_01_glob_222_train_snr_-3db.png) |
| 2 | `primary` | `#247` | `val` | `7` | `+0.0 dB` | `P-S` | `-0.004550;+0.003750` | 153.42 | `[-1.000, +1.000]` | [`sample_02_glob_247_val_snr_+0db.png`](figures/sample_02_glob_247_val_snr_+0db.png) |
| 3 | `primary` | `#308` | `test` | `32` | `+3.0 dB` | `single` | `+0.006200` | 281.36 | `[-1.000, +1.000]` | [`sample_03_glob_308_test_snr_+3db.png`](figures/sample_03_glob_308_test_snr_+3db.png) |
| 4 | `primary` | `#27` | `train` | `27` | `+6.0 dB` | `P-S` | `-0.002750;+0.005050` | 315.30 | `[-1.000, +1.000]` | [`sample_04_glob_027_train_snr_+6db.png`](figures/sample_04_glob_027_train_snr_+6db.png) |
| 5 | `primary` | `#256` | `val` | `16` | `+10.0 dB` | `single` | `+0.004700` | 463.42 | `[-1.000, +1.000]` | [`sample_05_glob_256_val_snr_+10db.png`](figures/sample_05_glob_256_val_snr_+10db.png) |
| 6 | `primary` | `#311` | `test` | `35` | `+15.0 dB` | `P-S` | `-0.004700;+0.003800` | 744.01 | `[-1.000, +1.000]` | [`sample_06_glob_311_test_snr_+15db.png`](figures/sample_06_glob_311_test_snr_+15db.png) |
| 7 | `supplementary` | `#10` | `train` | `10` | `+10.0 dB` | `single` | `+0.003750` | 389.19 | `[-1.000, +1.000]` | [`sample_07_glob_010_train_snr_+10db.png`](figures/sample_07_glob_010_train_snr_+10db.png) |
| 8 | `supplementary` | `#249` | `val` | `9` | `+6.0 dB` | `P-S` | `-0.005050;+0.002750` | 311.90 | `[-1.000, +1.000]` | [`sample_08_glob_249_val_snr_+6db.png`](figures/sample_08_glob_249_val_snr_+6db.png) |
| 9 | `supplementary` | `#300` | `test` | `24` | `-3.0 dB` | `single` | `+0.003500` | 139.68 | `[-1.000, +1.000]` | [`sample_09_glob_300_test_snr_-3db.png`](figures/sample_09_glob_300_test_snr_-3db.png) |

### 3.2 绘图规范说明

1. **单样本 4 图组合**：
   - **图 1**：含噪输入 $x$ 完整时空切片（`128 × 4096`）；
   - **图 2**：合成真值 $y$ 完整时空切片；
   - **图 3**：计算残差 $x - y$ 时空切片；
   - **图 4**：中间通道（第 64 道）的时序波形对比（$x$, $y$, $x-y$ 叠合显示）。
2. **色标一致性**：前三幅热图共用完全相同的对称色标 `[-vmax, vmax]`，其中 $v_{max} = P_{99.5}(|x|) \approx 1.0$；公开裁剪比例约为 0.5%，避免个别离群噪点破坏整体可视对比度。
3. **坐标轴规范**：横轴严格采用物理时间 `Time (s)`（基于 400 Hz 声明），纵轴严格采用离散 `Channel index`（0–127，因物理间距未知，不虚构米制距离）。
4. **总览矩阵**：全部 9 个代表样本已整合成高分辨率总览图 [`figures/overview.png`](figures/overview.png)。

---

## 4. 核心成果四：明确的未知项清单摘要 (Summary of Unknowns)

（完整详细版参见专用报告：[`unknowns.md`](unknowns.md)）

| 未知项 | 当前证据 | 为何无法确定 | 影响范围 | 建议补充的材料 |
|---|---|---|---|---|
| **1. 原始波形幅值单位** | 声明 `q99.5` 归一化除数 | 缺少仪器标定响应表和原始物理单位说明 | 幅值仅具相对无量纲意义，无法换算为物理应变 | 原始采集硬件说明书或标定系数表 |
| **2. 通道物理间距与米制尺度** | 离散 128 道，代码注释明确缺少间距 | 未提供光纤几何坐标与通道间距 $dx$ | 只能使用通道索引，无法计算真实视速度 ($m/s$) | 测线通道间距（如 1m/5m）与测线布设图 |
| **3. 采样频率硬件级验证** | 代码声明 `FS=400.0`，NPZ 存 `fs_hz` | NPY 本身无时间戳，无硬件时钟日志 | 窗口时长 10.24 s 严格依赖该声明 | 硬件采样参数导出单或带绝对时间戳的原件 |
| **4. 正式 NPY 生成代码追溯** | 包含 Stage 1 样例与 Stage 2 训练脚本 | 缺少生成 Stage 2 批量 NPY 的离线脚本与 MAT 噪声库 | 无法从零重放生成正式数据 | 生成 `dataset/*.npy` 的批量处理脚本留档 |
| **5. 原始交付密码学一致性** | 本次留存 SHA-256 | 发件方未附带原始校验和文本 | 无法证明未被外生修改 | 原始发件校验和清单 |

---

## 5. 审计复现指南 (Reproduction Guide)

本次审计产出的所有数据、指标、表格和图片均可通过单条命令 100% 独立复现：

```powershell
# 进入数据包根目录
cd 'E:\VS project\261023_Yuqing_Resshift_expertiment\DAS_Semisynthetic_Test\DAS_Semisynthetic_Test'

# 使用环境中的 Python 解释器独立执行全量审计脚本
& 'E:\CondaData\envs_dirs\resshift_env\python.exe' scripts\audit_dataset.py `
  --data-root dataset `
  --examples-dir examples `
  --output-dir outputs\dataset_audit `
  --seed 20261024 `
  --overwrite
```

### 产物结构索引

```text
outputs/dataset_audit/
├── report.md               # [核心] 本全量审计主报告
├── unknowns.md             # [核心] 明确的未知项清单与所需材料
├── integrity.json          # [机器可读] 审计结果、覆盖率统计与退出码
├── files.csv               # [数据] 文件清单、NPY Header结构与 SHA-256
├── samples.csv             # [数据] 312 个样本的全量逐样本高精统计
├── metadata_fields.csv     # [数据] manifest 14 个元数据字段完整性统计
├── selected_samples.csv    # [抽样] 9 个分层代表样本抽样元数据与原因
└── figures/                # [可视化] 代表性样本诊断热图与波形对比
    ├── overview.png        # 9 样本对比总览矩阵大图
    └── sample_01_*.png ... # 单样本高精度诊断图（共 9 张）
```
