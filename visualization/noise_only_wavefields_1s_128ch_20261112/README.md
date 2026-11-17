# 纯噪声对照：六组一秒全道波场

`plot_noise_only_wavefields.py` 从 `--results` 指向的保存评估读取输入、全零真值及预测，默认 `outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json`。复用 `visualization/scripts/visualize_das.py` 的 `comparison_figure`，当前布局显示 Input、Prediction、`|Prediction|`，不将其当作混合输入中的纯残留噪声。

`CASES` W1–W6 的样本/起点为 `0/400`、`6/1000`、`12/700`、`7/400`、`0/3200`、`5/800`，每窗400点、全部128道，400 Hz。`W*_test????_channels000-127_samples*-*.{png,pdf}`、`index.html`、`plot_metadata.json` 为已有图、图库和生成来源，由本说明覆盖；历史图是否与当前布局一致须看各自元数据，不能凭源码更新推断已经重画。

从仓库根目录运行最小合成自检，使用现有 NumPy/Matplotlib 和 CPU，不读取正式评估：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/noise_only_wavefields_1s_128ch_20261112/plot_noise_only_wavefields.py --self-check
```

本轮未执行或重绘。普通运行输出固定在脚本所在目录，无 `--output-dir`，已有目标拒绝覆盖；输入可用 `--results` 指定。重绘应另列新输出任务，保留原有源码修改和结果。改公共比较图函数时检查本入口、其他纯噪声波场入口和根 evaluator 绘图测试。纯噪声抑制不能直接证明弱信号在混合输入中得到恢复，当前判据引用[研究定义](../../docs/RESEARCH_MAINLINE.md)。
