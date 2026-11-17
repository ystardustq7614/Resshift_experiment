# 保留的模型模块

本目录由[保留代码说明](../README.md)覆盖使用边界；[AGENTS.md](AGENTS.md)中的研究约束继续适用。当前主训练/评估调用根 [models/](../../models/README.md)，本目录不提供独立 CLI。

| 文件 | 职责 |
|---|---|
| [unet.py](unet.py) | UNet 与 Swin 相关网络、注意力和上下采样模块 |
| [swin_transformer.py](swin_transformer.py) | 窗口划分、窗口注意力及 Swin 基础模块，供网络使用 |
| [script_util.py](script_util.py) | 构造扩散过程，调用 gaussian_diffusion 与 respace |
| [gaussian_diffusion.py](gaussian_diffusion.py) | 扩散日程、训练损失及采样过程 |
| [respace.py](respace.py) | timestep 选择与重映射的扩散包装 |
| [resample.py](resample.py) | 训练 timestep 的均匀/损失感知采样器 |
| [losses.py](losses.py) | KL 和离散 Gaussian 似然辅助计算 |
| [basic_ops.py](basic_ops.py) | 卷积、归一化、EMA、timestep embedding 等公共运算 |
| [fp16_util.py](fp16_util.py) | 精度转换、主参数及梯度辅助 |
| [solvers.py](solvers.py) | 梯度相关重建/修补辅助求解 |
| [__init__.py](__init__.py) | 无副作用包标记 |

输入输出为调用者提供的张量、配置和计算结果，不在本目录读取正式数组或默认保存结果。依赖以实际文件导入为准，核心为 PyTorch、NumPy 及网络组件依赖；单次计算内存由张量尺寸和模型配置决定。没有为此保留副本编造运行命令或新增测试。

本轮仅静态核查文件和当前根入口导入关系，未运行或比较两套实现。修改这里时先明确实际调用方及所属实验，不自动同步根 models，也不以根入口测试通过代表此副本受测。缓存不属于源码。
