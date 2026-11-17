# 数据审计回归测试

[test_audit_dataset.py](test_audit_dataset.py) 是本目录唯一测试源码；[AGENTS.md](AGENTS.md) 规定研究与完整性边界。测试通过相邻 `scripts/` 导入 `DatasetAuditor`，使用 `TemporaryDirectory` 构造 8×32 等小型数据包，不修改正式 `dataset/`。

覆盖正常计数、必需文件/目录缺失、NPY 截断、NPZ 损坏、shape/ndim/config 不一致、非法元数据与缺失映射、NaN/Inf、独立 x/y/n 形状及混合容差、来源交叉/holdout、缺字段、单个配对缺失后继续扫描、额外数值成员等路径。故障夹具的 `AUDIT FAILED` 可为预期输出，应以 unittest 最终状态判断。

从仓库根目录运行：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/tests -p 'test_audit_dataset.py' -v
```

测试使用 CPU 和临时磁盘产物，需 NumPy 及审计绘图依赖 Matplotlib。它不是正式数据的全量完整性证明，也不测试 ResShift。历史 [validation.md](../outputs/dataset_audit_revised/validation.md) 记 15 项通过；本轮文档整理未重跑此套件，未逐项重验历史任务。

修改 [audit_dataset.py](../scripts/audit_dataset.py) 后同步维护真实失败场景及实际扫描计数断言；不得为了通过而放宽数据完整性约束。缓存目录不属于维护源码，无需另设说明。
