# 当前任务

任务编号 E001，当前阶段为 analysis。[恢复边界初步报告](docs/experiments/E001/preliminary_report_20261118.md)已交付。正式运行 `20261118_run01` 于 2026-11-18 12:41 启动，14:52 完成全部 8 档推理及自动分析（退出码 0），结果已独立核验。

工作区：`E:/VS project/261023_Yuqing_Resshift_expertiment`；分支：`codex/exp/e001/analysis`；共同冻结基线与 HEAD：`2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`（未提交、未推送）。

## 范围与负责人

唯一写入负责人：主 agent（运行期间另派只读监控 subagent 全程巡检并已正常下线）。

- 正式输出：`outputs/experiments/E001/20261118_run01/`（含 `run.json`、8 档预测与 `metrics.csv`、以及自动生成的 `analysis/`）
- 唯一运行核验证据：[run_evidence_20261118_run01/](docs/experiments/E001/run_evidence_20261118_run01/)
- 运行交接报告：[run_handoff_20261118_run01.md](docs/experiments/E001/run_handoff_20261118_run01.md)

本次未修改任何生产源码、配置、测试、原始数组、checkpoint 或历史产物，未提交或推送。

## 本轮结果

- 全部 8 档新增 α（执行顺序 `2.0 → 0.625 → 4.0 → 0.375 → 3.0 → 1.5 → 8.0 → 6.0`）均退出码 0，`run.json` 为 `status: "completed"`、`stop_reason: "max_total_alphas_reached"`、`unexecuted_alphas: []`，总耗时 `7867.33 s`（131.1 分钟，早于 195 分钟推理硬截止）。
- 8 档 × 7 文件共 56 份输出文件重算 SHA-256 与 `run.json` 零失配；`analysis/analysis.json` 为 `status: "completed"`、`conclusions_valid: true`，与 `run.json` 回写 SHA-256 一致；`per_sample.csv` 精确 1512 行且主键唯一完备；`crossing_intervals.csv` 完整覆盖 108 个样本窗口。
- 9 份受测代码/配置/测试文件零漂移；原始数组、权重与历史结果字节不变；GPU 已完全释放。

以上为run阶段历史交接。用户随后指派合并旧新α对比，已进入analysis，见下方当前追加任务；不提交或启动其他实验。

## 用户追加的结果独立复核

2026-11-18 按用户“推理跑完了，检查核实推理结果”完成全量复核：56份输出hash匹配，八档保存数组的全量公式/目标/误差对应关系通过；独立公式复算864条新增窗口指标与288条evaluator逐样本RMSE/L2一致；1512行合并表、42行summary及108个样本窗口跨越记录一致。当前无需因核验重跑。新证据与限制见 [结果独立复核](docs/experiments/E001/result_verification_20261118_run01/README.md)，保留旧运行核验证据，不改正式产物。当前仍停留run分支，未自行进入analysis或重跑推理。

## 14 档 α 直观对比

2026-11-18 用户授权把新增八档与旧六档放在一起对比。阶段：analysis；已从 run 无损创建 `codex/exp/e001/analysis`，基线不变。主 agent 为唯一写入负责人。

复用已核验的1512行逐样本指标和42行汇总，新增 `visualization/e001_alpha_comparison_20261118/` 的绘图脚本、来源数据、PNG/PDF、QA和说明，维护TASK、CHANGELOG、实验/可视化/文档导航。主要图回答全场、后段、末段如何随噪声幅值退化；区分旧六档和新八档，保留中位数、四分位范围、36样本分母和干净基线，不把数学参照称为应用失败阈值。

不修改推理/分析生产实现或正式产物，不重跑模型，不提交或推送。新图通过来源、聚合自检、渲染对齐和PDF/视觉检查后交付。

### 14档对比交付

两张对比图（四指标中位数/IQR总览、每档数学参照计数）及PNG/PDF/SVG、42组来源数据和QA已交付，见 [对比图交接](visualization/e001_alpha_comparison_20261118/README.md)。1512行全样本保留；聚合自检、四面板对齐、PDF文字与碰撞检查通过。明确旧/新档、36样本分母、无限SNR与末段2个基线失真。未修改生产源码、正式数组/结果或旧报告，未重跑推理、提交或推送；当前范围交付即停。

## 恢复边界初步报告

按用户确定的全零基线更新研究定义及报告。真值能量为正的样本窗口在相对 L₂≥1 时记为恢复失败。已复核 14 档共 1,512 行结果，报告分窗口列出失败数、最早观测到的新增失败区间和同窗输入 SNR。[报告正文](docs/experiments/E001/preliminary_report_20261118.md)
