# 评估与扫描调度

| 文件 | 输入、行为与产物 |
|---|---|
| [evaluate_das.py](evaluate_das.py) | 单进程按 test 原顺序逐样本评估；读可信 checkpoint 与 test_x/y，调用根 models；写评估 JSON 及同 stem 的 inputs/targets/predictions/absolute_errors NPY |
| [run_noise_amplitude_inference.py](run_noise_amplitude_inference.py) | 读 sample0 `preparation.json`、六档数组和 checkpoint；校验后按固定顺序逐个启动 evaluator，写 `run.json`、各档结果与 inference.log；失败即停并登记状态 |
| [run_full_noise_amplitude_inference.py](run_full_noise_amplitude_inference.py) | `prepare` 构造全36样本四个中间档输入；`run` 校验既有端点/历史来源和 sample0 对照，复用两端点并执行中间档，组成六档结果；写独立准备/结果目录，完成推理后仍等待新分析 |
| [run_recovery_boundary.py](run_recovery_boundary.py) | E001 专用入口；`prepare` 一次性生成必跑与追加全部 8 档 float32 输入；`run` 受控调度 evaluate_das，监控上午时间预算，逐档切窗计算指标，动态打分追加候选并在结束时触发自动分析 |
| [__init__.py](__init__.py) | 无副作用包标记 |

从仓库根目录查看参数：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.evaluate_das --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_noise_amplitude_inference --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_full_noise_amplitude_inference --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary --help
```

evaluator 参数为 `--checkpoint`、可选 `--config`、`--data-dir`、`--output`、`--device`、`--precision`、`--seed`、`--ssim-data-range`、`--clip-denoised`。数据默认指向用户目录 `~/datasets/das-v1/dataset`，不是本仓库正式数据位置；实际任务应明确给输入和新输出。默认 checkpoint/输出为相对 cwd 的历史 runs/outputs 路径，在约定的仓库根工作目录运行时才落在仓库下；用户传入的相对路径同样按 cwd 解释。只加载自己生成且可信的 checkpoint；配置的 model/diffusion 必须匹配权重，限定完整15步、sf=1、非latent。默认不截幅，BF16 需要支持它的 CUDA；CPU 用 fp32。WORLD_SIZE 必须为1，不用多进程 torchrun 评估。

sample0 runner 用 `--data-dir` 指准备目录，默认 `data/noise_amplitude_sweep`；full runner 用 `--data-dir` 指正式源数组、`--prepared-dir` 指准备目录，默认分别为仓库数据路径与 `data/noise_amplitude_sweep_all36`。两者均有 `--output-dir`、`--checkpoint`。runner 的 ROOT 固定仓库根，子进程使用当前 Python 的 `-m scripts.inference.evaluate_das` 且 `cwd=ROOT`；记录实际 evaluator 实现 hash，不指向转发文件。

两 runner 固定六档、seed、BF16/CUDA 和15步，不能用它们做 CPU 启动测试；full runner 还依赖现存 checkpoint_validation、旧对照来源账本、端点评估和 sample0 结果，并非任意新数据通用调度器。各默认位置属于历史资产，实际运行需明确新输出，不能直接执行默认命令覆盖旧结果；evaluator 拒绝覆盖 JSON 或任何同名导出数组，runner 拒绝已有输出目录。

依赖 PyTorch/NumPy/timm。正式推理会加载大型 checkpoint、分配网络显存并写多份全场数组，不用于目录整理验收。主 agent 使用临时 toy checkpoint 的 CPU 回归与 mock runner 验收，状态统一见[执行证据](../../docs/workspace_workflow_refactor_evidence_20261117_execution/)；本轮没有正式 checkpoint 或 GPU 推理。`run.json` 的完成状态不代替独立分析有效性。修改入口时同步检查准备 manifest、相关测试、[analyzer](../analysis/README.md)、绘图读取及来源解析，不能变动 seed 顺序或数值口径。
