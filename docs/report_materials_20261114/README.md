# 恢复边界汇报材料

当前正文入口为 [汇报文案](汇报文案.md)，研究定义、判据和证据限制以 [RESEARCH_MAINLINE](../RESEARCH_MAINLINE.md)为准。本文只导航材料与生成来源，不重复维护结论和页数要求。文件名日期表示材料批次；本轮目录说明未改正文、图、CSV、JSON 或原有未提交成果。

| 文件/目录 | 内容及生成关系 |
| --- | --- |
| `汇报文案.md` | 当前汇报正文，保留用户已有修改 |
| `test36_summary_metrics.csv`、`figure_region_metrics.csv` | 历史全36样本汇总与选图区域指标 |
| `denoising_benefit_metrics.csv` | 辅助去噪收益材料；ΔSNR 不能定义恢复边界 |
| `verification.json` | 上述历史汇总、局部指标和来源检查记录，含旧 worktree 路径；不是本轮重新验证 |
| `recovery_locations_20261115/` | `analyze_recovery_locations.py` 的时间平铺/通道分组定位：`time_per_sample.csv`、`time_summary.csv`、`channel_time_summary.csv`、`noise_level_recovery_summary.csv`、`analysis.json`、PNG/PDF 及可能的 `window_metrics.npz`，由本页覆盖 |
| `recovery_locations_20261115/region_labels_20261115/` | 原有带区域标注的恢复图 PNG/PDF 与 `verification.json`；纯结果子目录，由本页覆盖，不宣称本轮生成 |
| `figures_recovery_20261115/` | `prepare_recovery_report_figures.py` 的 `01_`–`07_` 汇报图 PNG/PDF、`sample6_ch64_metrics.csv` 与 `figure_manifest.json`；由本页覆盖，具体已有格式以实际文件为准 |

两项维护源码位于 [visualization/scripts](../../visualization/scripts/README.md)，数据来自主工作区 `outputs/noise_amplitude_sweep_all36_20261113` 与其分析 CSV。历史路径由集中解析器处理，原元数据不全局替换。定位得到的末段属于探索性结果；不能仅凭文件存在称为预先锁定窗口的确认实验。

本目录没有独立运行入口。汇报图脚本接受新的 `--output-dir`；定位脚本目前没有输出 CLI，默认写回这里的固定子目录，不可为验收文档而执行。两者只用保存结果和 CPU，但可能扫描36样本×6档，目录整理不需要承担这一计算。需要重新生成时按根 TASK 单独安排新输出及来源记录。当前说明只做文件、调用和写出方式静态核对；未重验历史数值或图片版式。
