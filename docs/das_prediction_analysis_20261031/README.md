# 2026-10-31 预测分析及后续汇总

这里保留 `outputs/das_4gpu_test_gpu7` 保存评估的历史分析，包含后续 2026-11-10 指标汇总；不是当前六档恢复边界实验入口。当前研究定义见 [RESEARCH_MAINLINE](../RESEARCH_MAINLINE.md)。

| 文件 | 职责与状态 |
| --- | --- |
| `reproduce_statistics.py` | 从保存的36样本输入/真值/预测计算全场、局部和分块统计，并检查数据清单；普通执行会直接覆盖本目录 `statistics.json` |
| `compute_reporting_metrics_20261110.py` | 复用上一文件的 `metrics`，计算逐道 CC、峰值误差及样本均值/标准差；默认写 `reporting_metrics_20261110.json`，已有输出拒绝覆盖，支持 `--output` |
| `statistics.json`、`reporting_metrics_20261110.json` | 对应历史计算及来源 hash；本轮保留原字节，未重新计算 |
| `report.md`、`report.pdf`、`diagnosis.png` | 当时的分析文案与展示材料，保留原批次及术语，不替代当前研究定义 |

脚本使用现有 Python/NumPy 和 CPU；正常执行会读完整保存数组，不能作为轻量只读验收。两者均提供 `--self-check`，只使用小型合成输入并在正式读取/写出前返回。从仓库根目录运行以下最小检查（本轮未执行）：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 docs/das_prediction_analysis_20261031/reproduce_statistics.py --self-check
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 docs/das_prediction_analysis_20261031/compute_reporting_metrics_20261110.py --self-check
```

`reproduce_statistics.py --repo-root` 改的是输入根，不会改变 `statistics.json` 的固定写出位置。后续真需重算须单独安排新输出方案，不能直接覆盖历史材料。修改指标辅助函数时同时检查两个脚本及对应报告口径；本目录无另一个测试套件，也不在此次整理中改指标公式。
