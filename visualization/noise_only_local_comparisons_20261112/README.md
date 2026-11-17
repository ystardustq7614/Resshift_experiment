# 纯噪声对照：六组局部波形

`plot_noise_only_local.py` 读取 `--results` 指向的已保存纯噪声评估，默认主工作区 `outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json`；复用 `visualization/scripts/plot_signal_decomposition.py` 的取道和叠图函数。输入真值必须为零，分别展示噪声输入和预测，保持原幅值与原时间坐标，不重新推理。

`CASES` 固定 W1–W6：样本/通道/采样窗依次为 `0/64/[600,800)`、`6/28/[1100,1300)`、`12/90/[800,1000)`、`7/100/[500,700)`、`0/64/[3200,3600)`、`5/64/[900,1100)`。`W*_test????_ch???_samples*-*.{png,pdf}`、`index.html`、`plot_metadata.json` 为历史图、图库和来源记录，由本说明覆盖。`no_title_W5_20261115/` 中的 PNG/PDF 和 metadata 是原有无标题变体，也由本页覆盖，不保证当前固定入口能直接精确重建该变体。

最小自检从仓库根目录运行，现有 NumPy/Matplotlib、CPU 和合成小数组即可：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/noise_only_local_comparisons_20261112/plot_noise_only_local.py --self-check
```

本轮未执行该命令。普通执行支持 `--results`，输出固定为脚本所在目录，无 `--output-dir`，已有目标拒绝覆盖；不要直接重跑已有结果。重绘另列新输出任务，保留本脚本原有修改和变体材料。改叠图函数需检查本入口及根 `test_signal_decomposition.py`。纯噪声图只辅助解释噪声抑制，不代替混合输入恢复指标，也不沿用已失效旧汇总的去除率。
