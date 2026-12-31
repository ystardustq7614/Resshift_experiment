# DAS 半合成数据集 v2a 可视化套件

本分支仅迁入共用绘图函数 `common.py` 和包标记。以下完整图库与复现命令对应 E004 工作区。

面向 `E:/VS project/261023_Yuqing_Resshift_expertiment/DAS-Data/das_semisynthetic_v2a`（400 Hz、128 道 × 4096 点、`float32`）的只读数据集可视化脚本、单图单目录图库与外部图注。

## 图面与说明约定

- **图内极简配文**：所有图片去除 `fig.suptitle`、`fig.text` 与图内指标/参数堆砌，仅保留小写面板序号（`a`、`b`、`c`…）与简短坐标/子图标签（`Clean`、`Noisy`、`Noise`、`Channel`、`Time (s)` 等），由 `common.verify_minimal_text` 强制检查。
- **图外完整说明**：样本身份、频率/倾角/中心时间、噪声束与 `seams`、归一化系数 `q99.5`、`noise_scale`、评价窗口范围、实测 RMS 比及解读全部放在 [figures/captions.md](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/v2a_dataset/figures/captions.md>)、各批次 `manifest.json` 及 [figures/index.html](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/v2a_dataset/figures/index.html>)。
- **PNG-only 与对齐门禁**：仅导出 300 dpi `.png`（每个叶子目录严格 1 张图，无 `.pdf`/`.svg`），有符号波场图统一采用高对比度 `preview_seismic`（`#00004d → #0000ff → #f2f2f2 → #ff0000 → #800000`）双斜率对称色阶，二维 F–K dB 谱沿用 `magma`；全部 49 张图均通过 `require_matplotlib_panel_alignment(strict=True, require_panel_labels=True)`（`qa/<batch>/*.alignment.json`）。

## 入口与目录结构

| 目录或入口 | 用途 | 批次数 / PNG 数 |
|---|---|---:|
| [figures/index.html](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/v2a_dataset/figures/index.html>) | 49 张图总览导航图库（含图外中文图注与 QA 链接） | 总览（49 PNG） |
| [figures/captions.md](<E:/VS project/261023_Yuqing_Resshift_e004/visualization/v2a_dataset/figures/captions.md>) | 全部 49 张图的图外详细说明与参数表 | 全量图注 |
| [common.py](common.py) | 只读 v2a 数据读取、极简样式、`verify_minimal_text` 与对齐门禁封装 | 共享底层 |
| `scripts/plot_split_distributions.py` | 划分规模与噪声束复用、波包参数分布、名义 vs 实测 RMS 比、`q99.5` 与幅值极值 | 4 PNG |
| `scripts/plot_wavefields.py` | 典型 1/2 波包、正/负传播方向、高/中/低频及异常 RMS 比三联波场（条件尺度） | 9 PNG |
| `scripts/plot_snr_ladder.py` | 同家族 −3..15 dB 六档含噪波场与第 64 道中心波形演化（原尺度） | 5 PNG |
| `scripts/plot_windows_components.py` | `Front`/`Main`/`Following`/`snr_support` 掩码解剖与 `packet_clean` 分量分解 | 5 PNG |
| `scripts/plot_spectra.py` | 二维 F–K 幅度谱（0–60 Hz）与 128 道平均 Welch PSD（1–60 Hz） | 6 PNG |
| `scripts/plot_noise_structure.py` | `val`/`test` 实测背景噪声束对比及 128 点 `cos/sin` 交叉渐变 `seams` 检验 | 4 PNG |
| `scripts/plot_train_local_wavefields.py` | 训练集代表样本主到达局部三联波场与第 64 道全长波形叠加对照（条件尺度） | 5 PNG |
| `scripts/plot_multiscale_triptychs.py` | 四尺度时间窗堆叠三联图：训练集对照（Clean/Noisy/Noise）及 E004 测试预测对照（Clean/Prediction/Clean−prediction） | 6 PNG |
| `scripts/plot_fk_comparisons.py` | 多行 F–K 对比矩阵：train 跨样本（1/2 波包）及 test 同家族六档 SNR 物理原尺度演化 | 5 PNG |
| `scripts/build_gallery_and_captions.py` | 从 9 个 `manifest.json` 与 49 份 QA JSON 自动汇总生成 `captions.md` 与 `index.html` | 汇总脚本 |

## 复现与测试

从仓库根目录运行（数据源路径可通过环境变量 `DAS_V2A_DATA_ROOT` 覆盖）：

```powershell
$py = 'E:/CondaData/envs_dirs/pytorch/python.exe'
& $py -B -X utf8 -m unittest discover -s visualization/v2a_dataset/tests -v
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_split_distributions.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_wavefields.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_snr_ladder.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_windows_components.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_spectra.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_noise_structure.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_train_local_wavefields.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_multiscale_triptychs.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/plot_fk_comparisons.py
& $py -B -X utf8 visualization/v2a_dataset/scripts/build_gallery_and_captions.py
```
