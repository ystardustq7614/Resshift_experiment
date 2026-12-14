# ResShift 命令入口

从仓库根目录使用 `python -m scripts.<功能>.<模块>`。模块导入、仓库资产位置和用户参数路径分开处理；用户传入相对路径按当前工作目录解释，不直接执行子目录文件来猜测包路径。

| 目录 | 入口及上下游 |
|---|---|
| [training/](training/README.md) | `train_das`：配对数据与配置 → 有限步训练、checkpoint 和运行记录 |
| [preparation/](preparation/README.md) | `prepare_control_inputs`、`prepare_noise_amplitude_inputs`：正式只读测试数组 → 独立对照/扫描输入 |
| [inference/](inference/README.md) | `evaluate_das`、历史 runner 及 E001 专用 `run_recovery_boundary`：可信 checkpoint 与输入 → 预测数组、评估 JSON 和日志 |
| [analysis/](analysis/README.md) | 历史 analyzer 及 E001 专用 `analyze_recovery_boundary`：已有预测与元数据 → 窗口指标、跨越区间、图和报告；不启动模型推理 |

[__init__.py](__init__.py) 和各子包 `__init__.py` 仅标记包，无初始化计算。复用数据模块位于 [data_io](../data_io/README.md)，网络实现位于 [models](../models/README.md)，配置和测试分别见 [configs](../configs/README.md)、[tests](../tests/README.md)。嵌套[数据项目脚本](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/README.md)保留独立职责。

当前维护入口不留根目录同名转发副本。旧 JSON、日志与 setup_manifest 中的原路径是历史证据，不做全局替换；旧源码按预期 hash 由 [result_paths.py](../visualization/scripts/result_paths.py) 定位原件。新运行必须用新的输出位置，不能覆盖旧结果。

本轮实际启动/回归状态由主 agent 在[唯一执行证据目录](../docs/workspace_workflow_refactor_evidence_20261117_execution/)验收，本文只描述静态接口。没有为目录迁移运行正式训练、正式 checkpoint 推理或真实多卡。任务及约束见 [TASK](../TASK.md)、[AGENTS](../AGENTS.md)；研究判据只在[研究定义](../docs/RESEARCH_MAINLINE.md)维护。
