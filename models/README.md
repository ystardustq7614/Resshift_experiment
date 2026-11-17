# 当前模型与扩散实现

本目录由[训练](../scripts/training/train_das.py)和[评估](../scripts/inference/evaluate_das.py)实际导入；[AGENTS.md](AGENTS.md)约束模型和研究职责。[保留实现](../261023_Leizheng_resshift/README.md)独立留存，本次不合并或同步两套源码。

| 文件 | 职责与主要依赖 |
|---|---|
| [unet.py](unet.py) | UNetModelSwin、残差/注意力和上下采样；调用 swin_transformer、basic_ops、fp16_util |
| [swin_transformer.py](swin_transformer.py) | 窗口划分、窗口注意力与 Swin 层，供 UNet 使用，依赖 timm |
| [script_util.py](script_util.py) | 构造扩散对象，调用 gaussian_diffusion、respace |
| [gaussian_diffusion.py](gaussian_diffusion.py) | 噪声日程、训练损失和采样过程 |
| [respace.py](respace.py) | timestep 选择及重映射 |
| [resample.py](resample.py) | 均匀/损失感知训练 timestep 采样器 |
| [losses.py](losses.py) | KL、Gaussian 似然等辅助函数 |
| [basic_ops.py](basic_ops.py) | 卷积、归一化、EMA、timestep embedding 等基础运算 |
| [fp16_util.py](fp16_util.py) | 精度转换、主参数和梯度辅助 |
| [solvers.py](solvers.py) | 梯度相关重建/修补求解辅助 |
| [__init__.py](__init__.py) | 无副作用包标记 |

模块接收入口提供的张量、timestep 和配置，返回预测/损失/采样张量；没有本目录独立 CLI 或默认文件输出。数据读取、可信 checkpoint 加载和产物保存属于入口职责。核心依赖 PyTorch、NumPy、timm；显存/计算量随模型配置和输入尺寸变化，不能以玩具测试估计正式训练资源。

当前任务只迁移命令入口，未修改此处模型或指标公式，也未加载正式权重验证模型。主 agent 集中运行的现有 toy CPU 15步回归及其他相关检查见[执行证据](../docs/workspace_workflow_refactor_evidence_20261117_execution/)。未来改模型需同步核查[配置](../configs/README.md)、训练/评估的严格一致性要求、checkpoint 兼容性与[测试](../tests/README.md)，不能为入口通过顺带改网络或 seed 行为。
