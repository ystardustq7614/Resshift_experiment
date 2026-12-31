# 只读配对数据模块

[das_dataset.py](das_dataset.py) 提供 `PairDataset(data_dir, split='train', expected_hw=None)` 与 `VALID_SPLITS`；[__init__.py](__init__.py) 只标记包。调用方为[训练入口](../scripts/training/train_das.py)，不是原始数组存放目录，也没有独立 CLI。

`PairDataset` 以 `allow_pickle=False`、只读 mmap 打开 `<split>_x.npy`、`<split>_y.npy`，限制 train/val/test、`float16` 或 `float32`、匹配且非空的三维 shape，并可检查 expected_hw。每次取样复制成 float32、增加通道维，返回 `noisy`、`clean`、`local_index`；张量形状为 `[1,H,W]`，不重新归一化或裁幅。取样时检查有限性，构造对象不等于已扫描全部样本。

输入路径由调用者明确传入；相对路径按当前工作目录解释。模块没有默认数据根、写出行为或 checkpoint 依赖，依赖 NumPy 与 PyTorch。mmap 减少一次性读入开销，但每个取样仍有 float32 复制和张量成本；不能把模块导入当数据完整性验证。

从仓库根进行无数组读取的导入检查：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -c 'from data_io.das_dataset import PairDataset'
```

本轮实际导入与相关回归由主 agent 在[执行证据](../docs/workspace_workflow_refactor_evidence_20261117_execution/)验收，没有为说明重扫正式数据。修改返回键、dtype/shape 或边界行为时同步检查训练调用方及数据身份/恢复校验；正式数组位置与尺度约定见[数据项目](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/README.md)，不放宽其只读约束。
