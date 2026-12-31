# DAS 弱波包配对推理

使用已有的 `das_semisynthetic_v2a.zip` 和固定的 ResShift-v2a 权重。仅准备验证输入，模型由原推理代码运行。请先回传 **16 条试跑预测**，暂不批量推理。

## 1　准备试跑

需要 64 位 Python 3.9+ 和 NumPy。在解压后的本工具目录执行。以下假定原数据 ZIP 位于上一级，也可将 `--source` 换为数据 ZIP 的实际路径，或解压后直接含 `config.json` 和 `families/` 的目录。

```bash
python -B prepare_inputs.py --source "../das_semisynthetic_v2a.zip" --out pilot_inputs
python -B verify_inputs.py --inputs pilot_inputs
```

两条命令都显示 `PASS inputs: pilot [16, 128, 4096]` 才开始。输出目录必须新建在源数据目录外。请勿用表格软件改存 CSV。校验失败时停止并回传报错，不使用不完整目录。

## 2　输入及推理

- `inputs.npy` 为 float32，维度为 [样本, 道, 时间]，400 Hz。按 `input_index.csv` 的零基 `input_row` 读取，按原顺序保存。试跑使用 val_0025、val_0040 各 −3、15 dB 两档，每个 case_id 四行。
- 同一 case_id 使用相同的背景噪声 n。A = 强包 + 弱包 + n，B = 强包 + n，C = 弱包 + n，D = n。四行均已除以同一个 normalization 值 q，**不要再次归一化、逐道缩放或另做滤波**。仅输入数组进入模型。若现有权重的输入尺度与此不符，请先反馈。
- 固定 checkpoint、采样器、步数及原推理设置。首轮只用 `seed_1`。同组四行以及同一家族的不同噪声条件共用该列种子，复用初始噪声和每个随机采样步骤的噪声。可逐行重置全部采样随机源，或预生成同一套噪声供四行复用。仅在整个 batch 开始前设置一次种子无法保证配对。确定性推理注明 deterministic。
- 返回原尺度预测时，对归一化预测按行乘 q 一次。若保留归一化预测，注明 normalized。不要对齐、拟合增益、拼接或平均重复结果。

## 3　回传

1. `predictions_seed01.npy`，float32，形状和顺序与输入一致。使用其他重复时，按 seed_2、seed_3 分别保存。
2. 原样附上 `input_index.csv`、`receipt.json`。若有缺行或失败，请列出 sample_id 和原因，不补零。
3. `run.json` 或同等记录，写明 checkpoint 名和 SHA256、推理配置与代码版本、采样器和步数、种子列及随机数复用方式、额外编码和裁幅、预测尺度 original 或 normalized、异常情况。无需发送模型权重。

可选文件检查，仅检查预测的形状、类型和有限值。请同时记录命令打印的预测 SHA256。

```bash
python -B verify_inputs.py --inputs pilot_inputs --predictions predictions_seed01.npy
```

## 4　后续批次

收到继续通知后，仅在 `prepare_inputs.py` 命令后加 `--stage 批次名`，每批更换 `--out`。校验时相应更换 `--inputs`。跨批用 `sample_id` 对应样本，`input_row` 仅在当前批次内有效。试跑可复用时用 main-rest 补齐，模型或推理设置改变时用 main 重跑。main 与 main-rest 二选一。

| --stage | 行数 | 内容 |
|---|---:|---|
| pilot（默认） | 16 | 首次试跑 |
| main-rest | 560 | 原始六档扣除试跑 |
| main | 576 | 全部原始六档，含试跑 |
| extra | 480 | 弱包局部 −6、0、6 dB 及 0 dB 换背景 |

工具内 `manifest.csv` 每行对应一组四输入。original 的 snr_db 指 A 的原构造支撑区 SNR，四行沿用 A 的 q。local 和 swap 的 snr_db 指弱包主窗内的弱包对噪声之比，四行沿用目标家族原 +15 dB 的 q。实际行序、尺度与种子以各批的 `input_index.csv` 为准。
