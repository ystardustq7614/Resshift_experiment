# 半合成数据项目导航

实际数据包位于 [DAS_Semisynthetic_Test/](DAS_Semisynthetic_Test/README.md)。外层只提供导航和 [AGENTS.md](AGENTS.md)，没有独立运行入口。

| 内层路径 | 职责与说明 |
|---|---|
| `dataset/` | 正式只读 NPY、manifest 与配置；约定见内层 README，不在数组目录新增说明 |
| [examples/](DAS_Semisynthetic_Test/examples/README.md) | 六组原混合尺度 NPZ，与正式 NPY 分开使用 |
| [scripts/](DAS_Semisynthetic_Test/scripts/README.md) | 数据审计、条件分析、独立验收及保留的基线/生成参考代码 |
| [tests/](DAS_Semisynthetic_Test/tests/README.md) | 临时小数据包的审计回归 |
| [environment/](DAS_Semisynthetic_Test/environment/README.md) | 原环境清单，不自动安装或升级 |
| `outputs/` | 历史审计、smoke test、SNR 和噪声条件产物，由内层 README 覆盖 |

当前研究定义见 [RESEARCH_MAINLINE.md](../docs/RESEARCH_MAINLINE.md)，本轮任务见 [TASK.md](../TASK.md)。旧审计任务书有历史交付记录，本次未逐项重验，不因发现旧任务而重启全量审计。当前主 ResShift 入口由[根 README](../README.md)导航，与内层轻量基线区分。

本轮只静态核查说明与源码，未扫描正式数组或运行内层训练、分析、审计。
