# 改动记录

## 2026-12-14 · E006 · 方案 C 动态数据集、训练接入、预检与本机验收

改动及影响：
- 新增 [dynamic_das_dataset.py](data_io/dynamic_das_dataset.py)（SHA-256 `cb2a562f...`）：实现 v2a train 240 家族只读核验、C 组 300 轮确定性排表（60 原单 / 60 原双 / 120 重组双包、180 常规 / 36 高 SNR / 24 Clean、14 束 6×16+8×15 束内无放回、9 轮拉丁方频带覆盖与 20 轮双交叉表审计、非循环平移与保护窗/能量/支持点拒绝及同频带交换）、float64 重组配噪与 float32 回算校验及幂等 `DynamicTrainDataset`。
- 更新 [train_das.py](scripts/training/train_das.py)（SHA-256 `429441ba...`）：新增可选顶级 `dynamic` 配置严格校验（要求 `num_workers=0`）、动态数据身份与断点恢复全字段/代码摘要核对、轮次 `plan_hash` 与双卡分片一致性同步、累积窗口数据异常跨卡同步退出，以及恢复时 `training_log.jsonl` 尾部修复与未提交步数记录；完全保留静态 `PairDataset` 路径与旧恢复兼容。
- 新增 [das_swin_dynamic_C.json](configs/das_swin_dynamic_C.json)、[das_swin_dynamic_C_smoke.json](configs/das_swin_dynamic_C_smoke.json)、CPU 预检 CLI [preflight_e006_dynamic.py](scripts/preparation/preflight_e006_dynamic.py) 及回归测试 [test_e006_dynamic_training.py](tests/test_e006_dynamic_training.py)。
- 口径备案：真实 v2a 的 6 个 `f < 8.57 Hz` 低频单包在原位即存在 `3/f > 0.35 s` 极左缘未覆盖，移位检查要求覆盖全部 128 道参考到时且 100% 保留原始 `snr_support ∩ est_mask`（零裁剪丢失），不改原始 `snr_support`。

验证状态与证据链接：
- 新增测试 `test_e006_dynamic_training.py` 9/9 通过；全量 `tests/` 90 项中 84 通过、1 因 Windows Gloo 跳过、5 项既有 E004 图表 QA 因本机未装 PyMuPDF 报错（E006 与全部训练/评估/指标回归零失败）。
- 真实 v2a 完整 300 轮 + SHA-256 CPU 预检 8/8 通过（耗时 149.41 s，960+24 条独立复算最大 SNR 误差 `5.91e-8 dB`、`|q99.5-1|=4.47e-8`、张量最大绝对差 `0.0`，总拒绝率 0.404%，20 轮交叉表零空格），唯一证据见 [preflight_C_20261214](outputs/experiments/E006/preflight_C_20261214/preflight_summary.md)。
- 独立只读代码审计 0 项阻断缺陷；`git diff --check` 通过。尚未在 Linux/NCCL 双卡执行试跑或正式训练；提交：未提交。

## 2026-12-14 · E006 分支与实验方案

从 `b746bcb` 建立 `codex/exp/e006/code`，迁入 E004 的 v2a 训练、验证、推理、评分和对照实现及对应测试。E006 方案和任务入口沿用 E004 的历史证据，后续结果写入 `outputs/experiments/E006/`。[当前任务](TASK.md) · [实验方案](docs/E006_DYNAMIC_TRAINING_PLAN_ZH.md)

以 SHA-256 核对迁移代码、配置及 E004 基线权重，在新工作区核验 48 个验证家族的 288 条观测和方案链接。相关回归 44 项通过，1 项因本机 Gloo 后端无法创建设备而跳过。本阶段的迁移存放在 E006 本地工作区。

## 2026-11-17 · WF-20261117 · 保护与协作入口

已保存拟迁移的 11 份源码及原有材料字节，记录历史元数据保护清单；建立 TASK、WORKFLOW 和文档导航，根 AGENTS 增加核心协作入口。

验证：开工 38 项 hash 与准备快照一致；原件复制后核对通过，迁移前根31项和绘图9项测试通过。证据见[执行证据目录](docs/workspace_workflow_refactor_evidence_20261117_execution/)。提交：未提交。

## 2026-11-17 · WF-20261117 · 根脚本归位与功能说明

11个根文件迁入 scripts 各功能包及 data_io，调用方、子进程模块启动、路径、测试和严格历史源码解析同步适配；根目录不留转发副本，旧根脚本命令需改用模块入口。保留原模型、指标、seed与归一化口径。

补齐局部 README 并维护统一覆盖索引；建立有事件证据的 LESSONS，旧任务与结果标明历史状态。CHANGELOG/TASK及完整交接由主 agent 单独维护。

验证：根34项及绘图9项通过，九模块 help、数据导入和 torchrun 模块选项检查通过；61份历史元数据保持原字节，原有修改受保护。完整证据与限制见[验收交接](docs/workspace_workflow_refactor_evidence_20261117_execution/acceptance.md)，关联问题见[LESSONS](docs/WORKFLOW_LESSONS.md)。提交：未提交。

## 2026-11-18 · WF-20261117 · 独立复核与本地提交

三个只读 subagent 分别复核源码迁移、文档流程和测试验收，未发现需要修复的具体问题；重新运行根34项、绘图9项、九模块 help、数据导入及 torchrun 模块选项检查，全部通过。提交前核对22份受测源码/测试指纹与61份历史元数据，均与验收记录一致。

按用户追加授权，将开工前已有的研究文案及图件修订独立保存为 18fe7ce；本轮目录与流程改造、计划和准备报告纳入包含本记录的本地提交。原验收日志与指纹保留当时工作版本，不改写成提交后的测试记录。未推送，未运行正式实验；限制仍见[验收交接](docs/workspace_workflow_refactor_evidence_20261117_execution/acceptance.md)。

## 2026-11-18 · E001 · 实验分支与定义初始化

从共同基线 `2a2e6bdeaeded645295bbe182c3e4cfec19fe71d` 创建并切换到 `codex/exp/e001/code`；建立[实验定义](docs/experiments/E001/README.md)，将当前TASK切换至E001，补文档入口。α＞1扩展与边界补点共用本实验，后续阶段分支在交接时创建。

本次仅分支和文档初始化，未改运行源码或历史资产，未启动推理。验收：分支/基线和原集成分支指向一致，变更仅5份文档、暂存区为空，84个本地引用与diff格式检查通过，实验资产路径存在；提交：未提交。

## 2026-11-18 · E001 · 代码修改与验收计划

新增[CODE_PLAN](docs/experiments/E001/CODE_PLAN.md)，明确两份专用生产模块、一份配置及相关说明/最小测试的实施范围，固定追加选择、时间截止、分析产物和交接要求。必要验收逐项对应实际功能，不擅自增加防御性测试；TASK与文档入口更新为计划待执行。

本次仅写计划；99个本地引用与格式检查通过，52份运行源码/配置/测试文件hash未变，分支/基线与空暂存状态不变。未执行计划中的未来代码验收命令、正式输入准备或推理。提交：未提交。

## 2026-11-18 · E001 · 代码实施与必要验收

按 CODE_PLAN 第 3 节最小修改范围实施：
1. 新增运行配置 `configs/e001_recovery_boundary.json`，声明 36 样本输入、last.pt 路径、BF16/15步/seed=20261027/clip_denoised=False 固定推理条件、full/tail/last 窗口、必跑与追加队列及 240 分钟预算控制。
2. 新增生产模块 `scripts/inference/run_recovery_boundary.py`（含 prepare 与 run 子命令，负责输入安全准备、evaluate_das 调度、预算硬控制、逐档切窗计算与动态候选打分）与 `scripts/analysis/analyze_recovery_boundary.py`（提供指标/区间核心函数及独立分析 CLI，合并旧六档与新档位，导出 per_sample/summary/crossing_intervals CSV、趋势图与报告）。
3. 新增最小自检测试 `tests/test_run_recovery_boundary.py` 与 `tests/test_analyze_recovery_boundary.py`，完整覆盖 V1～V5 场景。
4. 局部更新各说明文档；维护 TASK、CHANGELOG 及交付文档。

验收：执行 CODE_PLAN 规定的 5 项验收命令全部通过（退出码 0），覆盖 V1～V5 及既有指标回归；`git diff --check` 无格式空白冲突。完整测试日志与受测文件 SHA-256 存入 [code_evidence/](docs/experiments/E001/code_evidence/)，文件级交接记录见 [code_handoff.md](docs/experiments/E001/code_handoff.md)。未启动正式 GPU 推理；提交：未提交。

## 2026-11-18 · E001 · 独立 test 验收未通过

按用户授权创建 `codex/exp/e001/test`，保留未提交的 code 交付与旧证据；新增 `tests/test_e001_acceptance.py`，补原计划明确要求的调度、预算、切窗和来源/异常契约验收。未修改生产代码、配置或原测试。

两个 CLI help、原 E001 5 项及既有指标 1 项通过；独立 7 项中 3 项通过、3 项断言失败、1 项异常（退出 1）。复现预算快照、输出目标对应、指标异常收尾及历史分析有效性四项问题，退回 code，未进入正式运行。唯一证据见 [test_evidence/](docs/experiments/E001/test_evidence/)，结论与修复交接见 [test_handoff.md](docs/experiments/E001/test_handoff.md)。提交：未提交。

## 2026-11-18 · E001 · code 阶段返修（T01–T04 与 P2 记录契约）

按用户指令由 `codex/exp/e001/test` 无损切回同 commit 的 `codex/exp/e001/code`，针对 [test_handoff.md](docs/experiments/E001/test_handoff.md) 修复全部 4 项阻断缺陷及 2 项静态记录缺口：
1. `scripts/inference/run_recovery_boundary.py`：预算覆盖值写入 `effective_config` 配置快照（T01）；校验 evaluator 实际保存的四组 NPY 存在性、形状、有限性及输入/目标与准备数据一致性并用保存数组算指标（T02）；将输出核验与指标计算纳入异常处理并规范落盘 `failed` 状态与 `run.json`（T03）；改为无 subprocess 读取真实 `.git/HEAD`（S01）；补齐 P2 每档命令/退出码/四数组指纹、硬截止时刻、来源/权重指纹及独立 `analysis` 状态回写（S02），JSON 写出启用 `allow_nan=False`。
2. `scripts/analysis/analyze_recovery_boundary.py`：强制校验历史 `analysis.json` 为 `completed` 且 `conclusions_valid=true`、强制校验历史条件 CSV 存在并在 `analysis.json` 记录路径与 SHA-256（T04）；强制对照 `run.json` 的 `historical_sources` 原始指纹拦截篡改的历史来源；新增 `validate_metrics_primary_keys` 并在 `merge_metrics` 禁止重复键覆盖，对历史表、单档表及合并表逐一校验 `(alpha, region, sample_index)` 完整唯一主键；增加有限性检查与 `allow_nan=False`。
3. 同步更新 `tests/test_run_recovery_boundary.py` 与 `tests/test_analyze_recovery_boundary.py` 自检夹具及对应契约/回归检查（含历史指标表指纹漂移与同总行数重复/缺失主键拦截）；未修改 `tests/test_e001_acceptance.py`、`configs/e001_recovery_boundary.json` 及既有 `code_evidence/`、`test_evidence/`。

验证：两个 CLI help、code 自检 5 项、既有指标回归 1 项、未改动的独立验收 7 项及 `git diff --check` 全部退出 0。完整证据见 [code_rework_evidence_20261118/](docs/experiments/E001/code_rework_evidence_20261118/)，返修交接见 [code_rework_handoff.md](docs/experiments/E001/code_rework_handoff.md)。待交回 `test` 阶段复验，未启动 GPU 推理；提交：未提交。

## 2026-11-18 · E001 · code 返修后独立复验

按最新用户指令无损切回 test 分支；受测指纹与 code_rework 交付一致，原 T01～T04 的 7 项独立验收全部通过。新增 `tests/test_e001_recheck.py`，真实调用调度与最终分析，补原计划 V5 来源/完整主键检查；三项中闭环通过，历史指纹漂移及重复/缺失主键两项失败，退回 code。

合计 16 项测试 14 通过、2 失败，两个 CLI help 通过。未改生产实现、配置、原测试或历史证据；未提交、推送、准备正式输入或运行 GPU。唯一证据见 [test_recheck_evidence_20261118/](docs/experiments/E001/test_recheck_evidence_20261118/)，详细修复交接见 [test_recheck_handoff.md](docs/experiments/E001/test_recheck_handoff.md)。

## 2026-11-18 · E001 · R01～R02 修复后独立验收通过

核对当前来源指纹固定与完整主键检查实现，复跑两个 CLI 和 16 项相关 CPU/mock 测试全部通过；正式历史条件表 648 行也通过精确主键校验。本次未改生产源码、配置或测试。新增[本轮验收交接](docs/experiments/E001/test_r01_r02_handoff.md)与[唯一证据](docs/experiments/E001/test_r01_r02_evidence_20261118/)，旧失败与返修记录保留，任务和导航更新为 test 已通过。未提交、推送或运行正式实验。

## 2026-11-18 · E001 · 正式推理前准备完成

按用户授权从 test 无损创建 `codex/exp/e001/run`，复用原 prepare 在 `data/experiments/E001/20261118_run01/` 生成八档×36样本 float32 正式输入。全部288个构造、16个数组hash、原索引/尺度、来源与checkpoint历史一致性独立核验通过；代码指纹仍匹配上一轮受测字节。

冻结配置、记录环境/GPU/来源并整理启动命令，预留输出目录尚未创建；原始数据、权重、生产源码、测试与旧证据未改。唯一证据和交接见 [run_preparation_20261118/](docs/experiments/E001/run_preparation_20261118/README.md)。未加载真实模型、启动GPU推理、提交或推送。

## 2026-11-18 · E001 · 正式 GPU 推理完成并核验通过（`20261118_run01`）

按用户 `/goal` 授权，在 `codex/exp/e001/run` 依据冻结配置与已准备输入运行 `run_recovery_boundary run`（240 分钟预算，BF16、15 步、seed20261027、clip_denoised=False），并由只读监控 subagent 全程跟踪。全部 8 档新增 α（`2.0 → 0.625 → 4.0 → 0.375 → 3.0 → 1.5 → 8.0 → 6.0`）于 12:41–14:52 顺序完成（总耗时 131.1 分钟，`status: completed`，`stop_reason: max_total_alphas_reached`），自动生成 `outputs/experiments/E001/20261118_run01/analysis/`（`status: completed`, `conclusions_valid: true`）。

独立核验：8 档 × 7 文件共 56 份输出 SHA-256 与 `run.json` 全部一致，`analysis.json` SHA-256 匹配回写记录，`per_sample.csv`（1512 行）与 `crossing_intervals.csv`（108 行）主键与覆盖完整；9 份受测代码/配置/测试及原始数据、权重与历史分析零漂移，GPU 已释放。唯一核验证据见 [run_evidence_20261118_run01/](docs/experiments/E001/run_evidence_20261118_run01/)，运行交接见 [run_handoff_20261118_run01.md](docs/experiments/E001/run_handoff_20261118_run01.md)。未提交、未推送。

## 2026-11-18 · E001 · 正式推理结果全量独立复核通过

按用户追加检查要求新增 [result_verification_20261118_run01/](docs/experiments/E001/result_verification_20261118_run01/README.md)，全量核验56份输出hash与保存数组关系，以独立公式复算864条新增窗口指标及evaluator RMSE/L2，并核对1512行合并、42行汇总和108条跨越记录，均通过。更新TASK和文档入口，未改生产源码、配置、测试或正式/历史产物，未重跑GPU或进入其他实验。SSIM与全量视觉验收未重做；命令、结果和限制见新核验交接。提交：未提交。

## 2026-11-18 · E001 · 旧六档与新增八档直观对比

按用户授权进入analysis分支，新增 [14档对比图目录](visualization/e001_alpha_comparison_20261118/README.md)，含可复现脚本、42组来源数据、四指标中位数/四分位带总览和数学参照计数图，导出PNG/PDF/SVG。区分旧六档/新增八档、三个窗口和干净输入基线，保留全36样本。1512行主键与聚合assert通过；渲染对齐、PDF字体与碰撞审计通过，期刊格式静态WARN按屏幕汇报用途人工记录。更新TASK与导航；未改正式产物、运行源码或研究条件，未重跑推理。提交：未提交。

## 2026-11-18 · E001 · 恢复边界初步报告

整理 14 档实测结果，记录三个时间窗口的跨越区间、干净输入基线和同窗指标。已核对源表指纹、报告数值和链接。[恢复边界初步报告](docs/experiments/E001/preliminary_report_20261118.md)

## 2026-11-18 · E001 · 确定全零基线判据

按用户决定，将未优于全零输出的样本窗口记为恢复失败，持平也计入。更新研究定义和报告，逐行复核 1,512 条相对 L₂ 与分组计数。[研究定义](docs/RESEARCH_MAINLINE.md) · [更新后的报告](docs/experiments/E001/preliminary_report_20261118.md)
