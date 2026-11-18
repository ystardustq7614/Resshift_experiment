# E001 代码修改与验收计划

状态：待执行。本文供用户交给其他 agent 实施；本次只准备计划，不修改运行代码、不准备正式输入、不启动推理。

## 1. 目标与完成标准

在 `codex/exp/e001/code` 实现一个 E001 专用入口：提前准备新增 α 输入，在上午时间预算内按顺序推理、逐档计算固定窗口指标，并自动选择追加档位，最后导出可直接开展结果分析的表和图。

实验条件以 [E001 定义](README.md)为准；本计划只落实实现和验收。完成后必须交付：

1. 可运行的 `prepare`、`run` 和独立 `analyze` 命令，示例见第8节。
2. 真实 evaluator 的模块调度，固定现有推理设置；运行到预算边界会停止新任务，截止时结束未完成推理。
3. 每个完成档位的指标文件，以及合并旧六档后的曲线和逐样本跨越区间。
4. 第7节所列必要验收的命令、退出码和受测文件指纹。代码交付时通过CPU/mock验收即可，不以正式GPU运行作为代码验收条件。

## 2. 接手现场与职责

- 工作目录：`E:/VS project/261023_Yuqing_Resshift_expertiment`；共同基线：`2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`。
- 接手前核对当前分支、HEAD、`git status`。当前已存在的未提交文档包括根 `README.md`、`TASK.md`、`CHANGELOG.md`、`docs/README.md` 和本 E001 目录，保留它们，不重置为基线版本。
- 用户将本文交给执行 agent 并要求执行后，该 agent 担任本任务主 agent，独占 TASK、CHANGELOG 和相关文档入口；从本文范围直接实现与验收。本次计划起草不启动实施，也不自动派遣其他 agent。
- 实施开始时将[根 TASK](../../../TASK.md)更新为 code 实现中，引用本文允许写入范围。完成 code 与最小自检后返回交接，不自行创建 test/run/analysis 分支、提交、推送或运行正式实验。

## 3. 最小改动范围

只新增两个生产模块和一份运行配置，不抽公共框架，不修改旧实验入口。

| 文件 | 操作与职责 |
|---|---|
| `configs/e001_recovery_boundary.json` | 新增；存放输入/权重/历史结果路径、E001固定条件、窗口、队列与预算；这是实际执行的唯一配置来源 |
| `scripts/inference/run_recovery_boundary.py` | 新增；含 prepare/run 子命令，负责输入准备、子进程、时间预算、逐档记录和追加选择 |
| `scripts/analysis/analyze_recovery_boundary.py` | 新增；提供逐档指标和跨越区间函数供 runner 调用，另有最终分析CLI；不反向导入 runner |
| `tests/test_run_recovery_boundary.py` | 新增；覆盖输入构造、追加选择、调度与时间控制的必要场景 |
| `tests/test_analyze_recovery_boundary.py` | 新增；覆盖窗口适配、旧新结果合并与区间输出的必要场景 |
| `configs/README.md`、`scripts/README.md`、`scripts/inference/README.md`、`scripts/analysis/README.md`、`tests/README.md` | 仅补新配置/命令/测试职责，修正“唯一配置”“两个runner”等受本次新增影响的描述 |
| 根 `TASK.md`、`CHANGELOG.md`；`docs/experiments/E001/README.md`、`code_handoff.md`、`code_evidence/` | 主 agent 维护阶段、交付与唯一验收证据；定义只补配置链接和实现状态，不另改研究条件 |

不修改 `models/`、训练代码、`evaluate_das.py`、旧 prepare/runner/analyzer、指标公式、`result_paths.py`、已有测试内容或历史报告；不增加依赖、CI、通用配置校验框架、任务系统或恢复机制。确有范围外阻塞时返回具体复现与最小修正范围。

已核对的复用入口：

| 现有代码 | 使用方式与原因 |
|---|---|
| [evaluate_das.py](../../../scripts/inference/evaluate_das.py) | 原样作为子进程入口，保留完整15步和原RNG顺序，不复制推理循环 |
| [prepare_control_inputs.py::digest](../../../scripts/preparation/prepare_control_inputs.py) | 复用文件SHA-256，不再写另一套hash工具 |
| [run_full_noise_amplitude_inference.py::save_record](../../../scripts/inference/run_full_noise_amplitude_inference.py) | 可直接复用原子更新JSON；其 prepare 的mmap/逐样本模式可沿用，但不复制整套历史端点与sample0绑定逻辑 |
| [analyze_control_results.py::signal_metrics](../../../scripts/analysis/analyze_control_results.py) | 复用CC、投影增益和相对L2等指标；调用前统一float64，不执行该模块main |
| [result_paths.py::saved_path](../../../visualization/scripts/result_paths.py) | 需要读取旧元数据路径时映射旧工作区，不重写旧JSON |

旧 full runner 固定四个中间档并绑定旧端点；旧 full analyzer 固定六档且依赖旧报告渲染资源。因此新增 E001 薄入口，不把旧入口改成通用工具。新增窗口指标不额外计算SSIM；原 evaluator 自带的SSIM计算保持不变。

## 4. 输入准备与运行契约

### P1：prepare，在实验日上午前完成

- 配置包含 E001 定义中的数据路径、checkpoint、原索引、固定推理条件、三个窗口及必跑/追加队列；不要把运行配置当成 evaluator 的 model/diffusion 配置传入。
- 一次准备必跑与追加候选的全部八档输入，每档保留原索引顺序，写独立 float32 `test_x.npy`、`test_y.npy`。复用现有只读mmap和逐样本写出方式；构造公式、精度、尺度遵循实验定义。
- 在新 `data/experiments/E001/<run_id>/` 写 `preparation.json`，记录实际配置、来源路径/hash、准备源码hash、shape/dtype、各档路径/hash、完整原索引和全量真值的SSIM data_range。
- 保留源数组只读、有限值/同形状检查、新输出拒覆盖及输出不在源目录内的既有保护。仅当各档准备完成后将 preparation 标记为 completed。
- 不为了代码验收生成正式输入；用临时小数据检查构造。正式八档准备数组与最多八档输出合计约3.4 GiB，实际开跑前确认输出盘有空间即可，不开发磁盘管理功能。

### P2：run，上午直接执行

1. 启动时一次核对准备状态和必要来源指纹，读旧有效分析的 completed/conclusions_valid 状态，确认旧六档指标可复用。取旧 `run.json` 中记录的checkpoint和原始输入hash核对共同来源；不重验所有历史预测，不执行旧分析入口。配置和准备记录一致后使用独立输出目录。
2. 对每档执行 `sys.executable -X utf8 -B -u -m scripts.inference.evaluate_das`，`cwd` 为仓库根；显式传 checkpoint、该档输入、独立输出、CUDA/BF16、seed和统一SSIM data_range；不传 `--clip-denoised`。每档独立启动，保留0～35连续RNG流。
3. 写每档 `inference.log`。子进程成功且最终JSON为completed、输出shape与有限性及目标/输入对应关系核对后，再计算窗口指标、写 `metrics.csv`，最后将该档登记为completed。只在这一步后允许参与追加排序。
4. 每档保留 evaluator 自带的四组NPY与JSON；run.json记录命令、退出状态、完整档位周期耗时、输出hash和指标文件hash。完整周期包含启动、推理、落盘、核对及快速指标计算，不能只用evaluator内部耗时估预算。
5. 第6节的队列停止后，调用同一分析模块汇总已完成档位。失败或超时后的部分数组保留，后续分析只取completed档位。

`run.json` 至少区分运行中、正常结束、失败；正常结束另记 `stop_reason`（候选用完/预算不足/档位上限），失败另记报错或超时。保存已完成清单、未执行清单、每次追加的理由、开始/截止时刻、配置快照、HEAD与关键源码/输入/checkpoint指纹。分析状态单独登记，不用推理完成状态代替分析完成。

不做断点续跑、自动重试、自动缩尺寸/减步数/换精度、并发GPU任务或额外基线推理。

## 5. 逐档指标与可分析产物

### P3：快速指标与区间函数

- 对实际保存的 input/target/prediction，按配置切 full/tail/last；完整波场推理后切窗，不裁窗送模型。转float64后调用 `signal_metrics`；同窗输入SNR和噪声RMS由保存输入减真值计算。
- 旧六档直接读取[现有同窗CSV](../../integration_20261115/recovery_window_conditions.csv)，旧独立分析的有效状态取[analysis.json](../../../outputs/noise_amplitude_sweep_all36_20261113/analysis_20261113/analysis.json)。记录CSV和分析JSON的路径/hash，不反复扫描旧预测。
- 新指标按旧CSV核心列输出：alpha、region、sample_index、窗口起止、input_snr_db、input_noise_rms、truth_rms、zero_lag_cc_mean_trace、projection_gain、relative_l2、relative_l2_ge1；新增指标保留CC有效道数。旧文件没有的信息不补造。
- 零真值能量的相对指标记空，CC无定义按现有函数处理；α=0的无噪声输入SNR沿用字符串 `+inf`。JSON不写非标准NaN/Infinity。
- 用 `(alpha,region,sample_index)` 合并旧新行，按数值α排序。对α=0未越界且能量有效的样本窗口，记录相邻已测点从 `<1` 到 `>=1` 的区间；α=0越界单独记录基线失真。
- 若先越界后回落，标记nonmonotonic，保留全部相邻转换；不强行压成一个临界α，且该样本窗口退出中点优先级计数。未跨越的窗口保留当前最大已测α和对应输入SNR。

### P4：独立分析CLI与收尾

只分析run.json中completed且有已完成指标文件的档位，复用上述同一套函数，不再写第二份指标或区间逻辑。输出到新的 `analysis/` 目录，至少包含：

| 产物 | 可验证的内容 |
|---|---|
| `per_sample.csv` | 旧六档与K个完成新增档位合并，共 `(6+K)×36×3` 行；主键唯一，α数值排序 |
| `summary.csv` | 每档×窗口的CC/增益/L2/输入SNR中位数、有效分母、参照越界数、α=0基线数及新增越界数，共 `(6+K)×3` 行 |
| `crossing_intervals.csv` | 每个原索引×窗口均有记录，含基线失真、相邻跨越、回落或截至最大档未跨越状态；多个转换可有多行，保留端点α与同窗输入SNR |
| `metric_curves.png` | 三个窗口各显示CC、投影增益、相对L2随α的变化，标出L2数学参照线；曲线按真实α间距绘制 |
| `input_snr_curves.png` | 三个窗口的输入SNR与α关系，α=0的 `+inf` 单独标注、不作为有限值绘点 |
| `analysis.json`、`report.md` | 实际已测/未测档位、停止原因、来源/代码hash与分析状态；报告直接说明区域、指标变化、已缩小的区间和下一步改进目标 |

`analysis.json` 显式记录 `status` 与 `conclusions_valid`；对实际completed档位的来源、指标和产物检查完成后才标记分析有效。因预算跳过的候选列入未测清单，正常收尾可生成有效分析；不要求跑满八档才允许分析，也不把故障档的部分输出计入完成结果。

报告不套用旧六档固定文案，不增加方法论免责声明，不将调度用数学参照改名为应用失败阈值。图使用Matplotlib即可，不导出Word/PDF/HTML，不批量重画全部波场或额外做频谱分析。

## 6. 追加档位与时间规则：按此实现

原定义预留的运行细节在本计划固定如下，不交给现场临时判断。

### 追加选择

1. 先按定义的四档必跑顺序执行；时间规则对必跑档同样生效，禁止为了凑齐队列越过截止时间。
2. 四档完成后，尚未运行的1.5/3/6分别对应相邻端点区间 `(1,2]`、`(2,4]`、`(4,8]`。端点均已测时才可成为候选。
3. 每个候选的score为full和tail中，α=0未越界、没有回落、且在对应端点从 `<1` 到 `>=1` 的有效 `(sample_index,region)` 对数。score大者先执行；并列时α较小者先执行；score为0不补该中点。此计数只排序计算任务。
4. 没有正score中点时，若8尚未执行且full或tail仍存在α=0未越界、无回落、α=4仍 `<1` 的窗口，则执行8向上探查；之后重算中点候选。否则结束，记 `no_candidates`。
5. 每完成一档重算，已测α不再入队；新增总数至多八档。last已由两个必跑中点加密，本轮追加优先级只用full/tail，不继续添加新的低α候选。

### 时间与停止

- 总预算和45分钟收尾预留取配置；允许run命令用一个 `--budget-minutes` 覆盖总预算，写入实际配置快照，不额外增加多套时间开关。
- 在run启动时用 `time.monotonic()` 开始计时，前置检查计入总预算。设推理截止时刻为 `开始+总预算−收尾预留`；人类可读的实际时刻另记。
- 下一档估时：尚无新档位完成时取22分钟；之后取 `max(22分钟, 1.25×此前最大完整档位周期耗时)`。估时包含P2所述整档开销。
- 只有 `当前时刻+估时 <= 推理截止时刻` 才启动下一档；否则结束队列并记 `budget_exhausted`。
- 给 `subprocess.run` 传入距离推理截止时刻的剩余秒数作为timeout；超过则停止该子进程、将该档记为timed_out，保留日志与部分数组，停止队列进入收尾。子进程非零退出、输出非有限或指标计算失败也停止，不尝试下一档。
- 收尾只汇总已完成档位；run状态与analysis状态分别写入。脚本不睡眠等待预算耗尽，也不启动任何额外GPU计算。

## 7. 必要验收与测试边界

只为本次新增逻辑编写下表对应的最小检查，集中在两份新测试文件；复用已有指标测试，不再重写一套指标公式测试。不设覆盖率或测试数量目标。

| 编号 | 场景与验收结果 | 必要性 |
|---|---|---|
| V1 | 临时输入构造0.375和2两档：float32公式逐元素一致、原索引不变、源文件字节不变；同一输出重用被拒绝且原件不变 | 核心加噪操作与数据保护 |
| V2 | 用手工可核对的指标行检查候选score、并列顺序、扩8、已测去重；α=0越界与回落窗口不进入中点计数 | 新增自适应调度必须符合第6节 |
| V3 | mock evaluator、假时钟：核对模块/cwd/固定推理参数与四档先后顺序；完整周期进入预算；不足时不开下一档，最多八档 | 核心运行接口与上午预算 |
| V4 | 在V3同一夹具中模拟子进程报错及timeout：各自只执行到故障档，保存状态，后续未启动、部分结果不参与汇总 | 对应明确的停止和截止要求 |
| V5 | 小型已知波形与旧新CSV夹具跑通指标→合并→区间→最终产物：窗口切片正确、行数/主键/端点正确；零能量、α=0基线、回落按第5节记录，图非空且数据来自对应表 | 新分析适配与交付物闭环 |

V1～V5为验收场景，不要求每个场景拆出大量测试函数。用标准库unittest/mock、临时目录和假时钟，不加载正式checkpoint，不睡眠计时，不为验收运行正式推理。mock仅替换I/O/进程/时钟边界，不替换待验证的公式、候选选择或状态更新。

**不得擅自增加防御性测试。** 除上述必要场景外，不扩展畸形JSON/任意非法参数组合、恶意路径/符号链接/并发锁、磁盘满/权限矩阵、随机模糊测试、跨平台矩阵、整仓审计或昂贵重跑；不为了通过mock放宽真实来源与完整性要求。若实现中出现具体新缺陷，仅为该复现补最小回归，并在交接说明关联需求、复现和影响，不以“更稳健”为由扩充测试清单。

## 8. 命令与阶段交付

代码验收命令；执行 agent 应实际运行并记录退出码：

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_recovery_boundary --help
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_*recovery_boundary.py' -v
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_analyze_noise_amplitude_sweep.py' -v
git diff --check
```

前四项验证新入口和复用指标；未修改的模型、训练、绘图和历史调度测试不要求整仓重跑。若实际改动触及它们，应先核对范围，再按影响补检查。

以下为后续正式阶段的命令接口示例，代码执行 agent 只写入交接，不实际运行；`morning01` 使用前须确认目录不存在：

```powershell
# 上午前准备；run_id由用户选定，示例仅示接口。
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary prepare --config configs/e001_recovery_boundary.json --output-dir data/experiments/E001/morning01
# 上午运行；收尾直接产生该目录下的新analysis/。
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary run --config configs/e001_recovery_boundary.json --prepared-dir data/experiments/E001/morning01 --output-dir outputs/experiments/E001/morning01 --budget-minutes 240
# 分析阶段独立使用；另选新目录，拒绝覆盖自动收尾结果。
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_recovery_boundary --results outputs/experiments/E001/morning01 --output-dir outputs/experiments/E001/morning01/analysis_review01
```

唯一代码交接记录放 `docs/experiments/E001/code_handoff.md`，完整测试日志和实际受测源码/配置/测试文件SHA-256放 `code_evidence/`。交接记录给出：完成目标、实际文件、命令/退出码、验收场景对应关系、运行示例、具体剩余工作；版本用真实HEAD和文件指纹，不伪造提交或GPU验证。TASK链接此记录，CHANGELOG只概述实际改动。

code交付即停。test阶段接手检查实际版本后，再按[协作流程](../../EXPERIMENT_WORKFLOW.md)单向交接到可选run及analysis；不把本轮CPU/mock验收写成正式实验完成。
