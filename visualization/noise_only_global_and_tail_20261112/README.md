# 纯噪声对照：全场与末段波场

`plot_noise_only_global_and_tail.py` 读取主工作区 `outputs/weak_signal_controls_20261112/noise_only/evaluation_results.json` 及其保存输入、全零真值、预测数组，复用 `visualization/scripts/visualize_das.py` 的 `comparison_figure`。样本索引为3、9、15、21、27、33；每个样本展示全4096点及 `[2400,2800)`、`[2800,3200)`、`[3200,3600)`、`[3600,4000)` 四个一秒窗口，保留全部128道。

本目录 `test????_global_samples0-4096.{png,pdf}`、`test????_tail_samples*-*.{png,pdf}` 为生成图；`index.html` 为图库，`plot_metadata.json` 为当时的来源、窗口、色阶和校验记录，统一由本说明覆盖。纯噪声对照只能辅助解释抑制行为，不能证明混合输入的真实信号被恢复；旧 invalidated 汇总不能作为当前去除率引用。

从仓库根目录，使用现有 NumPy/Matplotlib 环境及 CPU，最小自检只处理合成小数组、不加载正式评估：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 visualization/noise_only_global_and_tail_20261112/plot_noise_only_global_and_tail.py --self-check
```

本轮未执行自检或重绘。普通运行会读取保存评估并在脚本所在目录生成图/JSON/HTML；没有 `--results` 或 `--output-dir` 参数，已有目标拒绝覆盖。不要在此历史目录直接重跑；重绘另列任务，先解决新输出位置。改共用绘图函数时同步核对本脚本和根 evaluator/绘图测试，不能为验证说明启动正式推理。
