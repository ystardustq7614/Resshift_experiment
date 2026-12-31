# 当前任务 · E006

E006 专用于动态配噪、Clean 恒等训练、单包重组和频谱消融。目标是改善 DAS 弱波包、高频及后续段恢复，减少高 SNR 后到弱包退化，并在真实 698、422 上观察保形和背景压制。

- 工作分支为 `codex/exp/e006/code`，从 E004 的 Git 基线 `b746bcb` 建立。现阶段为建分支和迁移已存在的训练、评测代码与方案。
- 只有一次训练预算时优先 C。完整消融为 A、B、B75、C、Dᵧ、Dₙ。采样、预算、试跑、指标和验收以方案为准。[E006 实验方案](docs/E006_DYNAMIC_TRAINING_PLAN_ZH.md)
- 训练使用 v2a train 的 240 份原尺度家族数据及 14 个噪声束。固定 val/test 只用于验证与评测。真实记录只在模型冻结后评测。[数据说明](docs/E004_DATASETS_ZH.md)
- E004 原工作区提供只读基线和冻结对照。主比较使用训练 9000 步的 `run_01/last.pt`。E006 首轮从头训练，独立记录验证选出的 `best.pt)。[E004 历史分析](<E:/VS project/261023_Yuqing_Resshift_e004/outputs/experiments/E004/analysis_run01_20261204/report.md>)
- E006 实验新产物写入 `outputs/experiments/E006/<run_id>/`。迁入的历史对照入口仍校验 E004 基线权重身份，复核旧对照时使用显式外部输入、权重和全新输出目录。

## 实施顺序

1. **已完成（本机回归与 CPU 预检验收通过）**：实现训练专用动态数据集 [dynamic_das_dataset.py](data_io/dynamic_das_dataset.py)、配置 [das_swin_dynamic_C.json](configs/das_swin_dynamic_C.json) / [das_swin_dynamic_C_smoke.json](configs/das_swin_dynamic_C_smoke.json)、训练接入 [train_das.py](scripts/training/train_das.py)、CPU 预检 CLI [preflight_e006_dynamic.py](scripts/preparation/preflight_e006_dynamic.py) 与回归测试 [test_e006_dynamic_training.py](tests/test_e006_dynamic_training.py)。
   - 真实 v2a 完整 300 轮 + SHA-256 CPU 预检证据见 [preflight_summary.md](outputs/experiments/E006/preflight_C_20261214/preflight_summary.md)（`overall_passed=true`，`schedule_sha256=c039e4a678afdcb8...`）。
   - 口径备案：v2a 120 个单包中有 6 个低频单包（`f < 8.57 Hz`，`3/f > 0.35 s`：`train_0052/0062/0074/0096/0100/0104`）在原位即存在极左缘 2–30 点（`< 4×10⁻⁷` 能量）落在原 `snr_support` 左界之外；移位支持区检查采用“非空 + 覆盖全部 128 道参考到时 + 100% 保留原始 `snr_support ∩ est_mask`（零裁剪丢失）”，不修改原始 `snr_support` 且已全部纳入边界独立复算。
2. **待执行（服务器阶段）**：在 Linux/NCCL 双卡跑完整一轮（30 步）及断点恢复（60 步）试跑（使用 `configs/das_swin_dynamic_C_smoke.json`）。
3. **待执行**：试跑通过后按方案运行正式 9000 步训练（`configs/das_swin_dynamic_C.json`），冻结权重、输入清单和推理设置，完成半合成与真实评测，再记录通过项和剩余限制。

当前已完成本机实施、回归测试、真实 v2a 300 轮 CPU 预检与独立代码审计，尚未上服务器训练或提交推送。
