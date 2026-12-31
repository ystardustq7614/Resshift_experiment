# E004 训练中验证、最佳模型与服务器运行

本次补齐验证与选模闭环。`configs/das_swin.json` 的 `model`、`diffusion`、`training` 参数保持原值，仅增加 `validation.interval_epochs=20`。当前仍为随机初始化、300 epoch、AdamW、原学习率日程、原 micro batch/梯度累积和梯度裁剪。此功能不包含早停或自动调学习率。

## 验证与选模规则

- 每完成 20 个 epoch，对整个 `val_x.npy` / `val_y.npy` 验证；第 300 轮结束强制验证。若总 epoch 改为非 20 的倍数，也会验证最后一轮。有限步试跑只在已完成的计划验证轮触发验证，轮内停止不会保存部分轮 checkpoint。
- 使用当前模型、`eval()`、`torch.inference_mode()`、FP32、完整 15 步采样，`clip_denoised=False`，保持数据存储尺度。不写出验证预测大数组。
- 主指标为 `relative_l2_mean_per_sample`，即每条观测 `||P-Y||₂/||Y||₂` 的算术平均，越低越好。当前 v2a 的 48 个家族各有相同六档 SNR，因此与“家族内六档平均，再对家族平均”等价。逐样本相对 L₂、全局 RMSE、全局相对 L₂及分 SNR 汇总同时记录。区域及弱波包分析继续使用现有离线评分和分析入口。
- 第一轮有效验证建立 best；之后仅严格改善才覆盖，分数相同保留较早模型。零能量真值、NaN/Inf、重复或遗漏样本均报错，不悄悄改变选模样本。
- 各卡按 `local_index = rank, rank + world_size, ...` 分摊观测，使用原始模型进行无梯度推理，不用会补齐样本的分布式 sampler。汇总后按原索引排序，每条观测恰好一次。
- 每条观测固定使用 `(training.seed + local_index) % 2**63`，每次验证重新设置；退出验证时恢复训练模式及 Python、NumPy、CPU/当前 CUDA 随机状态。训练的独立 `rank_generator` 不参与验证。
- 只从验证集选模，训练过程不读取测试集。验证样本身份、数组/manifest/校验清单哈希和验证实现源码哈希随运行保存；v2a 的数组和家族真值构造复用现有校验器检查。

`best.pt` 表示已验证的检查点中主指标最佳者。每 20 轮验证不会穷举所有轮次，也不保证真实记录上的每项指标同时最佳。

## 输出与恢复

| 路径 | 内容与用途 |
|---|---|
| `checkpoints/last.pt` | 每个完整 epoch 的训练恢复点，包含模型、优化器、进度、各卡 RNG、验证集身份、最佳分数及最近一次完整验证结果 |
| `checkpoints/best.pt` | 最佳轮已提交 `last.pt` 的完整字节副本，可直接由现有评估／真实推理入口加载；训练续跑仍从 `last.pt` 恢复 |
| `training_log.jsonl` | 既有逐更新训练 loss、学习率和梯度范数日志 |
| `validation_log.jsonl` | 每次验证一行：零起始 epoch、global_step、总体与分 SNR 指标、耗时、采样设置、是否改善及历史 best |
| `validation/epoch_0020_step_000600.json` 等 | 每次验证的逐观测指标、家族/SNR 身份、汇总与输入指纹；文件名 epoch 从 1 起，JSON 内 epoch 沿用训练代码从 0 起 |
| `resolved_config.json` / `smoke_result.json` | 实际配置、验证输入身份以及本次结束时的选模状态；`completed` 表示达到请求的更新上限，不等于完成 300 epoch |

写出顺序为：验证成功 → 原子保存 `last.pt` → 原子发布 `best.pt`（若改善）→ 验证报告和日志。若 best 发布时中断，恢复时可由对应轮的 `last.pt` 修复；已提交的验证结果可重新发布，日志不会重复追加同一步。JSONL 最后一行被中断截断时只修复该尾部，中部损坏会拒绝恢复。

启用验证的运行允许 `--resume .../last.pt --smoke-test <已保存 global_step>`，只修复发布产物、不增加更新或重做验证。因此即使最后第 9000 步已保存、best/日志发布时失败，也可以用累计目标 9000 恢复完成。旧无验证运行的恢复上限规则保持原样。

若最佳轮早于当前 `last.pt`，恢复会检查 `best.pt` 的 SHA-256；最佳文件缺失或损坏时拒绝继续，因为当前末轮无法重建更早的最佳权重。恢复同时要求验证协议、验证数据与实现哈希一致，并沿用既有训练配置、卡数、精度和训练数据约束。

旧版无 `validation` 的 JSON 配置仍可使用，也仍可恢复同类旧 checkpoint。恢复旧运行应使用当时保存的原配置；不能直接改用新增 `validation` 的配置续跑并追认此前的 best。原 run_01 已完成 9000 步且未保留各轮权重，本次功能用于新的训练运行。

## 服务器执行

以下命令在 Linux 服务器项目根、既有训练环境中执行。将 `DAS_DATA_DIR` 改为服务器真实路径；它指向同时包含 `train_*` 和 `val_*` 的 `data/`，上级保留原 manifest、校验清单和 families。原始数据只读。输出目录必须不存在，已存在时换新名称。

```bash
export DAS_DATA_DIR=/data2/user/zyq/datasets/das_semisynthetic_v2a/data
python -m unittest discover -s tests -p test_training_validation.py -v
```

先做双卡完整一轮训练加全量验证。试跑只将验证间隔设为 1，训练超参数保持一致；生成的 JSON 拒绝覆盖已有文件。240 个训练样本、双卡、micro batch=1、累积=4 时，每轮 30 次更新。

```bash
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path('configs/das_swin.json').read_text(encoding='utf-8'))
cfg['validation']['interval_epochs'] = 1
with Path('configs/das_swin_validation_smoke.json').open('x', encoding='utf-8') as f:
    json.dump(cfg, f, indent=2)
PY

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin_validation_smoke.json \
  --data-dir "$DAS_DATA_DIR" \
  --output-dir outputs/experiments/E004/validation_smoke \
  --device cuda --smoke-test 30
```

确认 `last.pt`、`best.pt`、一行验证日志和对应逐观测报告已生成，指标有限且样本数为 288。再在同一试跑目录恢复至累计 60 步，检查日志有两次验证、最佳分数不会变差，并确认程序正常退出：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin_validation_smoke.json \
  --data-dir "$DAS_DATA_DIR" \
  --output-dir outputs/experiments/E004/validation_smoke \
  --device cuda --smoke-test 60 \
  --resume outputs/experiments/E004/validation_smoke/checkpoints/last.pt
```

试跑通过后，用正式间隔配置和全新目录从头训练。下面 `run_02` 仅为命名示例，不代表已启动或已有结果。

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin.json \
  --data-dir "$DAS_DATA_DIR" \
  --output-dir outputs/experiments/E004/run_02 \
  --device cuda --smoke-test 9000
```

正式运行中断时沿用该命令，额外传 `--resume outputs/experiments/E004/run_02/checkpoints/last.pt`；9000 仍为累计目标。正式运行不要接着试跑目录恢复，因为验证间隔不同。

选模冻结后，半合成测试使用明确的 `best.pt` 路径；真实推理也将既有 `predict_das` 命令的 `--checkpoint` 指向该文件。结果写入新目录。

```bash
python -m scripts.inference.evaluate_das \
  --checkpoint outputs/experiments/E004/run_02/checkpoints/best.pt \
  --data-dir "$DAS_DATA_DIR" --split test \
  --output outputs/experiments/E004/run_02_eval_best/test/evaluation_results.json \
  --device cuda --precision fp32 --seed 20261027
```

既有独立评估 CLI 使用单条顺序 RNG 流；训练中验证采用逐观测重置的 RNG。两者的 15 步、精度和裁幅规则一致，但验证分数不应要求逐点相同。若要复算训练中记录的验证分数，在单卡调用同一验证协议：

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import os
import torch
from scripts.inference.evaluate_das import load_trusted_model_and_diffusion
from scripts.training.validation import prepare_validation, run_validation
device = torch.device('cuda:0')
model, diffusion, model_cfg, _, cfg, _ = load_trusted_model_and_diffusion(
    'outputs/experiments/E004/run_02/checkpoints/best.pt', None, device)
dataset, _, entries = prepare_validation(os.environ['DAS_DATA_DIR'], tuple(model_cfg['input_size']))
result = run_validation(model, diffusion, dataset, entries, device, cfg['training']['seed'])
print(result['metrics'])
PY
```

## 计算开销与验收边界

按原单卡独立评估约 45.3 分钟/288 条估算，15 次验证对应约 11.3 小时串行评估开销。现在各卡分摊采样，且不计算 SSIM、不落盘预测数组，实际耗时需以上述服务器试跑为准。FP32 验证会与已有训练模型和优化器共同占用显存，目标 GPU 上必须实测，不暗降精度。

启用验证的进程组超时为 7200 秒，以覆盖启动校验、验证负载差异和 checkpoint 发布；无验证的旧模式仍为 60 秒。验证错误收集后各 rank 一致退出，硬件或进程崩溃仍受 torchrun 和通信超时约束。完整训练 checkpoint 约 1.4 GB，last、best 和原子写临时文件应至少预留约 5 GiB 空间，另计其他产物。

本地环境实际为 Python 3.13.11、PyTorch 2.10.0+cu130。根测试 64 项中 63 通过、1 跳过；新增 8 项中 7 通过，包括 CPU 小模型真实15步训练/验证/续跑/推理，以及小模型 CUDA 随机状态恢复。双进程测试因当前构建报 `makeDeviceForHostname(): unsupported gloo device` 而跳过，其含义是本机无法创建 Gloo 通信设备。该测试在可用后端上仍会实际执行，不以单进程结果代替多卡验收。

真实 v2a 全量初始化检查通过：288 条、48 家族、六档，校验清单、manifest 和家族真值构造均通过；新旧 model/diffusion/training 配置一致。验收汇总与文件指纹见 [acceptance.json](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/training_validation_20261206/acceptance.json>)，原始日志和预检 JSON 位于同目录。本机小模型结果不能替代 Linux/NCCL、正式尺寸 FP32 验证显存及服务器耗时验收；本次没有启动新正式训练。
