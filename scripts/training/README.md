# 有限步训练与恢复

[train_das.py](train_das.py) 是本目录唯一命令入口，[__init__.py](__init__.py) 仅作包标记。入口调用 [PairDataset](../../data_io/das_dataset.py)、根 [models](../../models/README.md) 与[配置](../../configs/README.md)，不调用保留目录的模型副本。

从仓库根目录查看参数：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.training.train_das --help
```

实际训练必须显式传 `--config`、`--data-dir`、`--output-dir`、正整数 `--smoke-test`；此处 smoke 参数是优化更新步数，执行会训练并写文件。`--device` 为 `cpu` 或默认 `cuda`。新训练输出目录必须为新目录；恢复使用 `--resume`，要求该输出目录自身的 `checkpoints/last.pt`，并检查配置、数据身份、优化器及来源记录，不可借恢复复用无关结果目录。

多卡启动形式为 `torchrun --standalone --nproc-per-node=<进程数> --module scripts.training.train_das <同一组训练参数>`。这是入口形式说明，本轮未启动真实多卡；训练卡数、内存和时长需由实际任务验证，不能由目录归位推断。

输入是配对 float16 NPY 与训练 JSON；读取后转为独立 float32 张量，保持存储尺度。配置经过严格校验，不能为消融或启动成功直接放松约束。输出包含 resolved config、checkpoint、日志及 `smoke_result.json`，其中 completed/aborted 与实际有限步状态对应；checkpoint 内保留 trainer/data 指纹。源码归位导致的新指纹不能回写旧运行。

核心依赖为 PyTorch、NumPy 和模型所需 timm；正式 128×4096 网络的计算与内存成本较高。本轮仅允许主 agent 集中执行相关 CPU/toy 验证；实际验收见[执行证据](../../docs/workspace_workflow_refactor_evidence_20261117_execution/)，未运行正式训练或恢复。修改此入口需同步检查配置约束、数据模块、恢复元数据、命令说明和相关测试；研究条件由[研究定义](../../docs/RESEARCH_MAINLINE.md)及当前任务控制。
