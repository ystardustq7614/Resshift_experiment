# 历史环境清单

| 文件 | 用途 |
|---|---|
| [conda_stage2_explicit.txt](conda_stage2_explicit.txt) | 原 stage2 Conda 精确包与构建来源清单 |
| [conda_stage2_pip_freeze.txt](conda_stage2_pip_freeze.txt) | 同批 pip 包版本快照 |
| [AGENTS.md](AGENTS.md) | 本目录协作约束 |

两份清单是环境来源材料，没有执行入口、输入数组或生成结果；由[数据脚本](../scripts/README.md)的依赖说明引用。它们不代表当前机器已安装完全相同的环境，也不保证跨平台可直接复建。

本机当前任务使用 `E:/CondaData/envs_dirs/pytorch/python.exe`，来源见[根 AGENTS](../../../AGENTS.md)。本轮仅核对文件与调用关系，未创建环境、安装/升级依赖或验证这些历史清单。未来复建应另用明确命名的环境，核对操作系统与包来源，不覆盖当前实验环境；实际环境验证保存在对应任务的唯一证据位置。
