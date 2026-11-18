# E001 正式推理前准备交接

2026-11-18；状态：**准备完成并核验，尚未启动正式推理**。run_id：`20261118_run01`。

分支：`codex/exp/e001/run`，从通过独立 test 的工作现场无损创建；HEAD：`2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`，无提交/推送。代码仍为未提交工作字节，实际版本以 [preflight.json](preflight.json) 的源码/配置指纹标识，不能只依赖 HEAD。

## 已完成

- 使用原 `run_recovery_boundary prepare`，在 `data/experiments/E001/20261118_run01/` 生成 8 档 × 36 样本的正式输入。每档保存 float32 input/target `[36,128,4096]`，共 16 个 NPY，约 1.125 GiB。
- 档位为 `0.375、0.625、1.5、2、3、4、6、8`；准备顺序不代表推理顺序。后续必跑顺序仍为 `2 → 0.625 → 4 → 0.375`，其余按原配置自适应选择，最多八档。
- 独立逐样本检查全部 288 个构造结果：`S=float32(Y)`、`N=float32(X)-S`、`Xα=S+float32(α)*N`；真值与原始索引0～35保持一致，未重归一化或裁幅。shape/dtype、有限性、各档文件 SHA-256 及 SSIM data_range=5.70703125 均通过。
- 原始 test_x/test_y 字节与历史六档来源一致、准备前后 hash 一致；checkpoint SHA-256 与配置、历史 run 和既有验证记录一致，epoch107/step1620，15步；本次未加载 checkpoint。
- 历史独立分析 completed / conclusions_valid=true；历史条件表648行满足六档×三窗×36样本精确唯一主键。
- 当前源码、配置和测试与上一轮16项通过验收的指纹一致，未重复执行无变更测试。Python、PyTorch/CUDA、依赖版本和关键模型源码指纹均已保存。
- 检查时 RTX 5050 GPU 利用率0%，可用显存7419 MiB，未见 Python 推理进程；CUDA/BF16 可用。磁盘可用约350.8 GiB，足够预留后续最多约2.25 GiB的预测四数组。
- 后续输出 `outputs/experiments/E001/20261118_run01/` 保持不存在，满足拒覆盖条件。未创建预测数组或运行 run 子命令。

完整来源、环境、各档核验及指纹：[preflight.json](preflight.json)；GPU快照：[gpu_status.txt](gpu_status.txt)；准备命令/退出码：[prepare_command.json](prepare_command.json)；原始准备日志：[prepare.log](prepare.log)。输入准备元数据保存在正式输入根目录的 preparation.json，完整来源不另抄第二份。

## 启动命令

在仓库根 `E:/VS project/261023_Yuqing_Resshift_expertiment` 中执行。命令原文另见 [launch_command.txt](launch_command.txt)。本轮仅交付命令，尚未执行：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary run --config docs/experiments/E001/run_preparation_20261118/e001_recovery_boundary.json --prepared-dir data/experiments/E001/20261118_run01 --output-dir outputs/experiments/E001/20261118_run01 --budget-minutes 240
```

该命令使用本目录已保存且与受测原配置字节一致的配置。固定 CUDA/BF16、15步、seed20261027、不截幅；总预算240分钟，预留45分钟分析，启动后自行计算实际截止时间。完成档位自动进行三窗口分析；错误/超时停止队列，保留失败产物，不自动重试。

## 开跑与交接边界

正式启动前再次确认 GPU 未被新任务占用、源码/配置未偏离 preflight 指纹、预留输出路径仍不存在；调度器会重验输入/checkpoint/历史来源指纹。保留当前目录与所有旧证据，失败后不复用已有输出目录。

本次未改生产实现、测试或研究条件，未提交、推送、加载真实模型或执行正式 GPU 推理。正式显存峰值、完整周期耗时及新增 α 的模型输出尚未验证；以之后实际 run.json 和独立 analysis.json 为准，不能以准备完成代替推理完成或恢复结论。
