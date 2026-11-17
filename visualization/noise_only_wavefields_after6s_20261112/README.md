# 纯噪声对照：六秒后的全道波场

`plot_noise_only_wavefields_after6s.py` 读取保存的纯噪声评估 JSON 及输入、全零真值、预测，默认主工作区 `outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json`，支持 `--results`。复用 `visualization/scripts/visualize_das.py` 的比较图函数；每图为输入、预测、零真值及绝对误差，保持原幅值。

`CASES` 的 T01–T12 覆盖样本6、12、24各自的6–7、7–8、8–9、9–10秒，全部128道，每窗400点。`T??_test????_channels000-127_samples*-*.{png,pdf}` 为已有图，`index.html` 为图库，`plot_metadata.json` 记录生成时的来源、窗口、色阶和校验；这些资源由本说明覆盖。

从仓库根目录运行以下最小合成自检，使用现有 NumPy/Matplotlib 和 CPU，不加载正式评估：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/noise_only_wavefields_after6s_20261112/plot_noise_only_wavefields_after6s.py --self-check
```

本轮未执行自检或重绘。普通执行把图、JSON、HTML 写到脚本所在目录，无 `--output-dir`，已有目标拒绝覆盖；重绘必须另列新输出任务，不能直接覆写历史目录。共用绘图函数改变时检查其他纯噪声入口和根 evaluator 的绘图测试。该对照用于解释噪声抑制，不能替代混合输入的同窗恢复指标；不引用已标 invalidated 的旧汇总去除率。
