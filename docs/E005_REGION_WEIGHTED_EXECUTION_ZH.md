# E005 执行手册 · DAS 波包标注与区域加权训练

在 `codex/exp/e005/code` 实现一个只依赖 v2a 几何掩码的区域加权实验。A、B、C 分别回答全场训练的基线表现、主体加权的收益，以及加重名义弱包主体后是否还有收益。当前交接阶段为方案与迁移。收到实现任务后可生成标注、完成本地测试和交付服务器命令。实际占用服务器、正式训练和推理各按当次授权执行。

## 任务范围与交付

| 工作包 | 唯一写入范围 | 交付 |
|---|---|---|
| 数据标注 | `scripts/preparation/prepare_e005_regions.py`、标注专项测试、`outputs/experiments/E005/regions_v1/` | 只读核验 v2a，逐点复验三类窗，发布训练索引与掩码 |
| 训练和恢复 | `scripts/training/train_das.py`、必要时 `data_io/das_dataset.py`、`configs/`、训练专项测试 | 可选区域损失，三个可运行配置，兼容原入口、RNG、分布式和恢复 |
| 评估 | `scripts/analysis/` 中 E005 汇总入口、其专项测试和独立评估目录 | 复用 E004 推理/评分，生成关联至 checkpoint 的家族配对表和报告 |
| 集成和验收 | 主 agent 独占公共 `TASK.md`、`CHANGELOG.md` 和交接索引 | 复核来源、实现和现场测试，交付单一验收报告 |

训练接口与标注格式是两个工作包的公共契约。并行只在写入不重叠时执行，采用同一格式后再联调。现有模型入口已返回带梯度的 `pred_zstart`，区域损失可放在训练循环与现有批次归约之间，优先复用该入口。现有脚本和参数见[训练入口](../scripts/training/train_das.py)、[扩散训练损失](../models/gaussian_diffusion.py#L529)、[配对数据读取](../data_io/das_dataset.py)和[旧验证协议](E004_TRAINING_VALIDATION_ZH.md)。

## 输入与产物身份

- 本机 Python 为 `E:/CondaData/envs_dirs/pytorch/python.exe`。v2a 包根为 `E:/VS project/261023_Yuqing_Resshift_expertiment/DAS-Data/das_semisynthetic_v2a`，训练参数 `--data-dir` 指其 `data/`。服务器使用实测可访问的同一数据包和同内容校验清单。包根须有 `config.json`、`family_metadata.json`、`manifest.csv`、`SHA256SUMS.csv` 与 `families/`，按清单校验构造与评分所需的输入。
- 半合成沿用划分和存储尺度。训练 240 对，验证 48 个家族 × 六档 = 288 对，测试 96 个家族 × 六档 = 576 对。输入尺寸为 128 道 × 4096 点，采样率 400 Hz。真实包位于主集成工作区的 `DAS-Data/real_denoising_test_marked/`，外部只读，用于最后的结构诊断。详见[数据说明](E004_DATASETS_ZH.md)。
- 训练标签绑定原 v2a 的 `dataset_id`、训练 x/y、`manifest.csv`、家族元数据与源清单 SHA-256。记录规则版本、生成源码 SHA-256、Python/NumPy 版本及每个标签文件的 SHA-256。以清单中的 `split + local_index` 对应训练数组行，再核对 `pair_id` 与 `family_id`，禁止用文件名排序推断行序。训练索引必须精确覆盖 0–239，每个训练家族和配对恰好一次。
- 原始数组、归一化、家族元数据和已有 E004 权重/报告保留原状态。将新标注和每组每个种子的训练、评估、验证及报告写入各自 E005 新目录。生成工具先在同盘临时目录写入并完整校验，再发布新目录。遇到已存在目标、校验不符或部分产物时退出，输出错误证据。

## 重建掩码

逐个家族、逐个波包取元数据的 `centers`、`slopes`、`frequencies` 及 `waveform_seeds`，保持原波包顺序。以下是精确已验证的计算顺序，采用 float64 计算时间与边界。前三次 RNG 调用即使不使用返回值也要保留。

```python
rng = np.random.RandomState(waveform_seed)
rng.uniform(0.65, 1.35, 12)
rng.rand()
rng.normal(size=4096)
channel = np.arange(128)
c = channel - 63.5
jitter = np.interp(channel, np.linspace(0, 127, 10), rng.normal(0, 0.010, 10))
curvature = rng.uniform(-2.5e-6, 2.5e-6)
arrival = (center + slope * c + curvature * c**2 + jitter)[:, None]
t = np.arange(4096) / 400
half_width = 3 / carrier_frequency
main = (t >= arrival - half_width) & (t <= arrival + half_width)
front = main & (t <= arrival)
following = t > arrival + half_width
```

- 全量复验验证和测试集原 `main/front/following`。按家族、波包和掩码用 `np.array_equal` 比较，并报告掩码元素的差异个数。门槛是 144 个家族、216 个波包、三类均零差异。此处只核对数据构造，禁止读取测试预测来调整实验条件。依据见[原逐道到时代码](../DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/scripts/prepare_semisup_stage1.py#L329)和 v2a `config.json` 的窗口定义。
- 训练标签发布 240 个家族、360 个波包。每个家族一个 `<family_id>.npz`，三个布尔掩码均为 `[packet, 128, 4096]`，另有 `index.csv`、身份清单和校验报告。单包索引 `weak_position` 为空，双包为 0 或 1。沿用元数据所指的**名义弱包**，别根据总波形或名义比例猜测实际强弱。标签中无需存储已存在的全场目标。
- 查全部 120 个双波包家族的主体交集为零，360 个主体逐道无空窗、起止均在记录之内。检查 `front ⊆ main`、`following` 从该包主体结束后一采样点连续到记录末，逐道窗口与时间轴、点数、数据类型严格对应。训练用 `main`，另两类留作同规则验收。背景参考或全局 `snr_support` 的区域身份与这些掩码无关。

## 训练契约

逐样本计算 `e = (pred_zstart.float() - clean.float()).square()`。对 B/C 只允许当前 `predict_type=xstart`、`sf=1`、`latent_flag=false`、`weighted_mse=false` 的 v2a 配置，直接采用已有模型输出与总干净目标。布尔掩码按随样本提供的局部索引读取，不作为模型输入。计算误差、区域求和与除法使用 FP32；归约输出每样本一个标量，沿用训练循环的样本数归一化、梯度累积、裁剪与 DDP。

| 组别 | 单样本损失 |
|---|---|
| A | 旧实现返回的全场 MSE，原路径和运算顺序保留 |
| B | `0.90 * full + 0.10 * body` |
| C 单包 | 与 B 一致 |
| C 双包 | `0.85 * full + 0.10 * body + 0.05 * weak` |

`full` 是整幅误差均值。先对每个主体窗内的误差取平均，再对 1 或 2 个波包等权平均得到 `body`。`weak` 是名义弱包主窗内的误差均值，双包 C 额外加入该项。三项都以同一总干净目标计算。禁止将逐包窗口拼成大窗口后按像素数统一平均、把弱包侧另换尺度、使用信号能量倒数放大训练损失，或把现有扩散 `weighted_mse` 开关用于空间标注权重。

建议实现最小的显式接口，例如新增配置组 `region_loss.mode = "main" | "main_weak"`，标注目录用 `--region-label-dir` 指定。默认 A 不加配置组、不要求标签、调用原路径。资源路径与需要写入 checkpoint 的内容身份分开。B/C 开训前验证全部有效标签且各 rank 所见标签身份一致。训练配置、掩码哈希、标注协议版本必须随 checkpoint、实际配置与日志保存。续跑从该组本身的 `last.pt` 恢复，拒绝跨组、损坏标签、哈希不匹配或改变数据、模式及权重的恢复。旧 checkpoint 继续按其原配置读取。新日志可保存各项有限的未加权统计和有效样本数，尤其要区分 C 双包的 `weak` 样本数。

## 验收与服务器试跑

1. 数据单测覆盖固定种子、边界含等号的窗、单/双包和错误索引连接。用独立实现或手算重核一批边界，用原 v2a 逐点比较全部验证和测试掩码，检查训练行索引和完整性。人为交换标签映射、移除文件或篡改数组，应在训练更新以前拒绝。
2. 数值单测用不同窗长和不同像素误差构造可手算的单/双包，独立核算三组值及掩码内外梯度，覆盖 batch 中两种样本并存、C 单包等同 B、空窗和非有限输入拒绝。小模型实际执行训练、验证、保存、恢复和推理，核对 A 对迁移基线的更新轨迹及 RNG 一致，B/C 同组续跑与不中断结果一致。复跑 `test_e004_adaptation.py` 与 `test_training_validation.py`。本机 Gloo 若无法创建通信设备，记录跳过及原因，服务器 NCCL 的结论应由实测给出。
3. 收到服务器试跑授权后，用目标 Linux/NCCL、两张卡、正式尺寸 128×4096，按[现有服务器用法](E004_TRAINING_VALIDATION_ZH.md#服务器执行)跑 A/B/C 各自独立目录。冒烟配置仅把验证间隔改为 1，使用 `torchrun --standalone --nproc-per-node=2 --module scripts.training.train_das`，指定各组配置、原包 `data/`、标签目录（仅区域组）、`--device cuda --smoke-test 30`。每组完成 30 次更新和 288 条验证，并用相同目录与 `--resume <该组>/checkpoints/last.pt --smoke-test 60` 验续跑。
4. 核对每卡批次/样本数、梯度、损失、显存、实际精度、通信与验证耗时，检查 checkpoint、选模日志及发布恢复。正式配置恢复 20 epoch 验证间隔，使用新的训练目录。正式命令继续用同一 `torchrun` 入口，为参数传入 `--config <组配置> --data-dir <v2a的data目录> --output-dir <本组新目录> --device cuda --smoke-test 9000`，B/C 另传通过验收的标签目录。`--smoke-test` 在现有入口是必填的累计更新上限，9000 对应本预算的完整训练。遇到身份、掩码、分布式失败同步、恢复完整性或显存/耗时不满足预算时停在该阶段，留下复现命令与日志。连续两轮同类失败且没有新证据时停止重试，不降低校验门槛。

## 对照协议与报告

- 首轮三组从头训练，配对使用 `training.seed=20261027`。冻结同一代码、原始 x/y、配对顺序、数据加载、初始化/随机流、设备与卡数、BF16 训练、现有优化器和学习率计划。默认 300 epoch、两卡、micro batch 1、累积 4，共 9000 次更新。追加种子时三组一起配对，分别保留所有运行与种子内差值。历史 E004 `last.pt` 只作为外部参照。
- 主比较使用共同 9000 步的 `last.pt`。各组 `best.pt` 作辅助，同用 288 条验证观测平均相对 L₂、严格改善才更新、并列取较早轮次。训练内验证保持 FP32、15 步、不裁幅、逐观测固定种子 `(training.seed + local_index) % 2**63`，每 20 轮及最后一轮执行。离线评估统一使用现有入口的有序随机流、FP32、15 步、`--seed 20261027`，不传 `--clip-denoised`；两种 RNG 协议分别记录，不要求分数互相复现。
- 先用验证集核对目标与候选权重。若试验权重调整，记录候选、预算和取舍，冻结 A/B/C、评分脚本、checkpoint 和推理设置后才进行正式测试。对各组运行 [evaluate_das](../scripts/inference/evaluate_das.py)，再以 `python -m scripts.analysis.score_e004 synthetic --eval-json <evaluation_results.json> --package-dir <v2a包根> --output-dir <新评分目录>` 评分。输出原始逐样本表和总表，核对输入、预测、实际 checkpoint、样本顺序和尺度。
- 预声明主要弱包观察为 −3/0 dB 的弱包相对 L₂。用包内既有诊断在弱包主窗扣除已知另一干净分量，分四个连续 32 道块计算并等权合并。每个双包家族分别计算 −3 和 0 dB 的 C−B 差值，再等权平均这两档并在家族间报告中位数、四分位数和改善数/总数。值为负表示相对 L₂ 下降。同时报告每档差值和投影增益相对 1 的偏差。增益提高但超调时照实报告。
- B−A 的主体比较按同一观测先对波包主窗等权平均，再在同一 SNR 下按家族配对。C−B 判断额外弱包加权的影响，C−A 可报告总体变化。六档分别列出，按名义强弱比档和噪声来源束检查效果。报告全场相对 L₂、强包主体、前缘/后续和干净输入误差。半合成背景辅助指标取 `snr_support` 外区域相对总干净真值的 RMSE，逐道广播同一时间掩码。该区域可以含微弱干净分量，纯噪声效果另由零目标对照评估。名义比例仅分层，val/test 的实际分量强弱可另列敏感性结果。
- 同一噪声来源束和同一家族多档 SNR 存在依赖。按家族等权汇总，同时列测试 3 个来源束内的配对效果，以描述性统计呈现，并保留所有家族配对。单训练种子的结果限于该次训练，不能当作对初始化稳定性的验证。禁止把 SNR 档、通道组或所有像素当作独立重复。
- 固定归一化和顺序检查纯噪声输出/输入 RMS，以及干净输入误差。可用 v2a `paired_controls` 生成输入、包内评分脚本按 `--control noise-only` 或 `--control clean-only` 评分。若需控制计算量，先在验证期冻结共同子集及理由，三组共享，报告对照覆盖范围。真实记录在测试协议冻结后单独检查，按包内 `load_score_real.py prepare --output <新准备目录>` 取得事件和背景上下文，经 [predict_das](../scripts/inference/predict_das.py) 对 `event_inputs.npy` 和 `background_inputs.npy` 推理，再用 [score_e004 real](../scripts/analysis/score_e004.py) 的 `--metadata <inference_metadata.json> --index <input_index.json> --package-dir <真实包根> --output-dir <新评分目录>` 校验和评分。四条标注记录报告主体/核心的幅值、相关性和频带比，八条记录保留背景参考变化。基准为含噪输入，结论限于相对变化。
- 验收报告分别给出**运行是否有效**与**假设是否得到支持**。低 SNR 相对 L₂ 的改善须结合投影增益和其他区域变化解释。出现明显局部收益与背景/强包退化并存时列出得失，避免仅凭一项指标宣布整体更好。若需将“明显退化”转为数值门槛，只用验证结果确定容忍范围，并在打开测试预测前记录。

回传需包含实际执行命令、代码身份、输入和输出指纹、检查状态、误差汇总及图表路径、未验证项和失败证据。用唯一报告链接详细日志。没有运行的阶段用“待执行”，一轮冒烟成功不等于正式结果有效。
