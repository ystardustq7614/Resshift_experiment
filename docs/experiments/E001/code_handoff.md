# E001 代码阶段交接记录

- 任务编号：`E001`
- 阶段：`code`
- 交付日期：2026-11-18
- 分支：`codex/exp/e001/code`
- 共同冻结基线 Commit：`2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`
- 工作区目录：`E:/VS project/261023_Yuqing_Resshift_expertiment`
- 执行环境：`E:/CondaData/envs_dirs/pytorch/python.exe`
- 唯一执行证据目录：[code_evidence/](code_evidence/)

---

## 1. 完成目标与实施范围

依据 [CODE_PLAN](CODE_PLAN.md) 第 3 节最小修改范围要求，本阶段为 E001（α＞1 扩展与边界区间补点）实现了专用的运行配置、数据准备与自适应调度入口、快速切窗与跨越区间分析模块，并编写了覆盖 V1～V5 必要验收场景的独立 CPU/mock 测试。

### 实际变动文件清单

#### 新增生产与测试文件（共 5 份）
1. `configs/e001_recovery_boundary.json`：E001 专用运行与调度配置，声明输入源、checkpoint、固定推理条件、full/tail/last 三窗口切片、必跑（4档）与候选追加（4档）队列及 240 分钟预算控制。
2. `scripts/inference/run_recovery_boundary.py`：包含 `prepare` 与 `run` 子命令，负责输入批量安全生成、evaluate_das 调度、时间预算与单调时钟硬控制、逐档切窗计算与动态候选打分追加。
3. `scripts/analysis/analyze_recovery_boundary.py`：提供切窗指标计算与动态打分核心函数，提供独立分析 CLI，合并旧六档与新档位，导出 `per_sample.csv`、`summary.csv`、`crossing_intervals.csv`、指标曲线图与中文 `report.md`。
4. `tests/test_run_recovery_boundary.py`：覆盖 V1、V3、V4 的调度与输入测试。
5. `tests/test_analyze_recovery_boundary.py`：覆盖 V2、V5 的指标、候选打分与独立分析闭环测试。

#### 更新说明与交接文档
1. `configs/README.md`：补充 `e001_recovery_boundary.json` 职责，修正“唯一配置”表述。
2. `scripts/README.md`：补充 E001 runner 与 analyzer 的职责。
3. `scripts/inference/README.md`：补充 `run_recovery_boundary` 职责与 CLI 查看方式。
4. `scripts/analysis/README.md`：补充 `analyze_recovery_boundary` 职责与 CLI 查看方式。
5. `tests/README.md`：补充两个新增测试文件的覆盖职责。
6. `TASK.md`：更新当前阶段为 code 已完成并链接本交接文档。
7. `CHANGELOG.md`：记录本阶段实际修改。
8. `docs/experiments/E001/README.md`：更新代码实现状态。
9. `docs/experiments/E001/code_evidence/`：存放受测文件 SHA-256 清单及完整测试输出日志。

---

## 2. 受测源码与配置 SHA-256 指纹

完整指纹记录于 [code_evidence/hashes.json](code_evidence/hashes.json)：

| 文件路径 | SHA-256 |
|---|---|
| `configs/e001_recovery_boundary.json` | `b8789cd714c85015e515281e826cf0a485e11f0aebfb0318a53f62371b64e710` |
| `scripts/inference/run_recovery_boundary.py` | `4f391feb109e63c183746d01ddebddc0ffab9381f7ebf91dde3680ed02b2e444` |
| `scripts/analysis/analyze_recovery_boundary.py` | `1709224cabed7911e99250c34d821d9490b40c8655fbe7038cad5b2a11b66d15` |
| `tests/test_run_recovery_boundary.py` | `18b808d0146f1378c8ecdedf4e73c8e63e433e9d5b33822434e906da29cdba7f` |
| `tests/test_analyze_recovery_boundary.py` | `593cd2378cc3bcd8dae84a7a13fb432b3137adeb17a8447b8b97d09819b2a2ee` |

---

## 3. 验收命令、退出码与场景映射

按 CODE_PLAN 第 8 节要求执行的 5 项代码验收命令全部通过，完整原始日志保存在 [code_evidence/test_execution.log](code_evidence/test_execution.log)：

| 验收命令 | 退出码 | 映射验收场景 | 验证内容概述 |
|---|---|---|---|
| `& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary --help` | 0 | 运行入口 | 成功输出 CLI 帮助，包含 `prepare` 和 `run` 两大子命令及其必填/可选参数。 |
| `& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_recovery_boundary --help` | 0 | 分析入口 | 成功输出 CLI 帮助，支持 `--results`、`--output-dir` 与可选 `--config`。 |
| `& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_*recovery_boundary.py' -v` | 0 | **V1, V2, V3, V4, V5** | 运行 5 项针对性验收测试，全部 OK（耗时约 2.7 秒）：<br>• **V1**：验证 float32 输入公式精确一致、源数组未被修改、输出防覆盖生效；<br>• **V2**：验证候选打分（剔除基线失真与回落）、并列较小 α 优先、向上探查 8 触发；<br>• **V3**：验证与真实 evaluate_das 的参数契约（传入 JSON 文件路径而非目录、按 JSON 字段读取 predictions 数组）、与旧六档 `run.json` 的原始数组/checkpoint SHA-256 共同来源对齐拦截、固定推理参数（BF16/seed/无clip-denoised）、必跑顺序，以及假时钟模拟预算不足时的 budget_exhausted 优雅停机；<br>• **V4**：分别模拟子进程 timeout 与非零退出（CalledProcessError），验证队列立即在故障档安全停机、状态精准记录为 timed_out/failed、未完成档位不混入后续分析；<br>• **V5**：小波形端到端切窗指标、合并旧数据、区间导出、分析有效性严格门禁（缺失 `metrics.csv` 报 FileNotFoundError、内容被篡改保持行数不变触发 `run.json` SHA-256 校验报 ValueError、行数不符报 ValueError）、Matplotlib 图表非空及正常闭环。 |
| `& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_analyze_noise_amplitude_sweep.py' -v` | 0 | 既有指标复用回归 | 验证已有指标公式回归正常，无行为破坏。 |
| `git diff --check` | 0 | 格式与空白检查 | 工作区无空白冲突、无悬挂空白字符。 |

---

## 4. 后续阶段运行命令接口示例

后续阶段由接手 agent 在对应阶段分支执行，本阶段代码 agent 严守停机边界，不执行正式推理：

```powershell
# 1. 实验日上午前准备输入（run_id 由用户指定，如 morning01，使用前确认目录不存在）
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary prepare --config configs/e001_recovery_boundary.json --output-dir data/experiments/E001/morning01

# 2. 实验日上午运行推理（自动受限在 240 分钟预算内，收尾自动产生 analysis/ 产物）
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.inference.run_recovery_boundary run --config configs/e001_recovery_boundary.json --prepared-dir data/experiments/E001/morning01 --output-dir outputs/experiments/E001/morning01 --budget-minutes 240

# 3. 结果分析阶段独立复核（输出到新目录，不覆盖自动收尾结果）
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m scripts.analysis.analyze_recovery_boundary --results outputs/experiments/E001/morning01 --output-dir outputs/experiments/E001/morning01/analysis_review01
```

---

## 5. 具体剩余工作与阶段流转说明

1. **当前阶段停机交付**：`code` 阶段工作已全部交付并通过必要 CPU/mock 自检。
2. **后续阶段顺序**：`code` → `test` → `可选 run` → `analysis`。
3. **下一步行动**：
   - 待用户审核并确认本阶段交付；
   - 准备进入 `test` 阶段时，按规范创建阶段分支 `codex/exp/e001/test`，由测试负责人执行独立测试检查；
   - 经测试验收后，在用户授权下进入 `run` 阶段启动正式输入准备与 GPU 推理；
   - 本阶段不私自创建下游分支，不提交 git，不推送远程仓库。
