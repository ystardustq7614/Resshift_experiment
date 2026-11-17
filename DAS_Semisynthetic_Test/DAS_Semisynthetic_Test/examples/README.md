# NPZ 样例

`sample_01_arrays.npz` 至 `sample_06_arrays.npz` 是六组只读样例，覆盖交付声明的 −3、0、3、6、10、15 dB；[AGENTS.md](AGENTS.md) 为本目录约束。每个 NPZ 含 `x`、`y`、独立 `n`、`fs_hz`、`metadata_json`。具体 shape、dtype、元数据和误差必须以实际读取及来源记录为准。

样例保持生成时的原混合尺度；正式 [dataset 约定](../README.md)是归一化 float16 NPY。不能未经来源对应和尺度换算将二者直接作幅值比较，也不能逐图或逐道重新归一化后比较恢复幅值。`x≈y+n` 使用声明的浮点容差，不将 float32 零误差表述成实数精确恒等。

本目录没有生成入口或自身输出。上游生成参考在 [prepare_semisup_stage1.py](../scripts/prepare_semisup_stage1.py)，当前精简包缺少其完整原始输入；读取者包括 [audit_dataset.py](../scripts/audit_dataset.py) 与[样例可视化](../../../visualization/README.md)。绘图从仓库根运行，将结果写到 `visualization/` 下不存在的新目录，不向本目录写图或说明之外的产物。

轻量读取需 NumPy，审计/绘图另需 Matplotlib；命令和验证方式由上述入口说明维护。本轮仅核查文件名及读取代码，未解压 NPZ、重新核验内容或重画样例；历史审计见 [dataset_audit_revised](../outputs/dataset_audit_revised/report.md)。
