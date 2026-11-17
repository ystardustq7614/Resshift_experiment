# ResShift 配置

[das_swin.json](das_swin.json) 是本目录唯一配置；[AGENTS.md](AGENTS.md)为目录约束。配置由 [train_das](../scripts/training/train_das.py) 读取并严格校验，由评估入口与可信 checkpoint 中的 model/diffusion 配置比对。配置文件本身不运行计算、不读取数组或输出结果。

| 区块 | 内容与使用边界 |
|---|---|
| `model` | 128×4096 单通道条件 UNet/Swin、通道/残差/注意力、窗口与 checkpointing 等结构参数 |
| `diffusion` | 15步、sf=1、非latent、日程与预测形式；评估要求完整15步并与 checkpoint 一致 |
| `training` | seed、micro batch/累积、优化器、学习率、epochs 和梯度裁剪等；有限执行步数由训练 CLI 的必需 `--smoke-test` 指定 |

从仓库根通过 `--config configs/das_swin.json` 传给训练入口；相对路径依赖当前工作目录。评估可省略 `--config` 使用 checkpoint 内配置，或传原配置/`resolved_config.json` 进行一致性校验。运行参数和实际输出在相应运行记录维护，不在 README 另复制完整配置快照。

查看真实参数见[训练](../scripts/training/README.md)和[评估](../scripts/inference/README.md)的 `--help`。本轮仅静态核查配置、校验器和调用关系；实际入口检查见[执行证据](../docs/workspace_workflow_refactor_evidence_20261117_execution/)，未修改配置、重训或验证新消融。本文件不是应用可用性阈值或实验授权；研究条件见[研究定义](../docs/RESEARCH_MAINLINE.md)。未来修改配置需同步检查校验器、模型构造、恢复与 checkpoint 一致性，不通过删除校验迁就实验。
