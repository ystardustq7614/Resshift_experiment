# 工作区目录与协作流程改造：执行准备

日期：2026-11-17（北京时间）  
任务：PREP-20261117；工作稿 v1；状态：**准备完成，未实施迁移或生效规则改造**。

已启动并完成 3 个只读 subagent 调查，由主 agent 复核后合并为本文。当前可以按下列任务包交接执行；真正移动脚本前必须先通过源码保护门槛。本文是唯一保存的准备报告，不再另存相同子报告、交接总结或测试记录。

## 1. 授权、开工状态与本次边界

用户已授权新对话、多 subagent 和执行准备。原计划开头及第 10 节关于此前未授权启动 agent 的文字属于旧阶段；本次准备按最新授权执行，不重复索要许可。这项授权没有扩大为完整迁移、创建全部规则文件或运行实验。

必读输入：[根 AGENTS](../AGENTS.md)、[完整计划](workspace_workflow_refactor_plan_20261117.md)、[研究定义](RESEARCH_MAINLINE.md)，以及涉及目录的下级 AGENTS。主 agent 读取了 docs、tests、visualization/scripts、docs/integration 的适用约束；子任务分别补读其调查范围的下级说明。

| 项目 | 实测状态 |
|---|---|
| 工作区 | E:/VS project/261023_Yuqing_Resshift_expertiment |
| 分支 | codex/recovery-boundary-integration |
| HEAD | b6c906c61d2179f33b6f48bd81e552bd0f3ff72a |
| 已暂存内容 | 开工时 git diff --cached --stat 无输出 |
| 原有已跟踪修改 | 6 个文件，见附录 A |
| 原有未跟踪目录 | 4 个，共 20 个文件，见附录 A |
| 讨论阶段新增 | docs/workspace_workflow_refactor_plan_20261117.md，独立于上述原有工作 |
| 当前准备新增 | 仅本文；同名文件开工前不存在 |
| Python | E:/CondaData/envs_dirs/pytorch/python.exe 已确认存在；未据此宣称依赖或测试通过 |

四个原有未跟踪目录：

- docs/report_materials_20261114/recovery_locations_20261115/region_labels_20261115/
- visualization/noise_only_local_comparisons_20261112/no_title_W5_20261115/
- visualization/noise_only_sample0_1-2s_simplified_20261115/
- visualization/noise_only_sample6_7-8s_simplified_20261115/

本次未暂存、提交、推送、重置、清理、删除、切换分支或创建 worktree；未写入 TASK、CHANGELOG、WORKFLOW、LESSONS；未移动脚本。原 weak_signal 工作区及历史分支保持原样。未改 Codex 记忆或工具全局设置。

唯一研究主线仍是恢复边界；相对 L2≥1 仅为数学诊断参照，应用阈值及群体达标率待确认。本准备不需要也不代替确认这些阈值；不改变模型、损失、指标、seed 顺序、归一化或正式结果。

## 2. Subagent 任务包与复核结论

三者均以本节相同 HEAD 加开工时未提交内容为实际工作版本；写入范围均为空，不再创建子 agent 或用户可见新对话。共同停止条件：发现需要改正式资产、研究条件或扩大迁移范围时登记；连续两轮同类失败且无新证据时停止重复尝试，带证据交主 agent 判断。

### PREP-S1 / v1：脚本迁移准备

- **状态、目标及输入：**完成只读准备。核查计划 5.3 的 11 文件及调用链；必读第 1 节材料、根脚本、tests、visualization/scripts、integration 复核及维护命令。
- **只读范围及交付标准：**源码、调用方、测试/mock 和运行说明；交付可直接实施的路径/导入/启动适配表，见第 3、6 节。
- **结论及证据：**11 文件可按原计划归位，必须连带 4 处 ROOT、2 个 runner、7 个测试文件及 4 个辅助脚本；未发现必须改变数值逻辑的依据。证据为第 3 节文件和行号。
- **主 agent 复核：**核查 runner 子进程、sample0 analyzer 历史 evaluator 校验、result_paths 解析器、测试 mock 和 README 维护命令；接受有界迁移清单。evaluator 可以原字节移动，不能预判迁移必然改变全部 hash。
- **建议改动范围：**M2 的生产源码与 M3 的测试分离，由单一负责人串行交接。
- **实际检查/未验证：**Git 状态、rg 静态搜索、源码读取；未运行模块、--help、测试、训练或推理。未核查服务器外部调用。
- **偏差、问题及已尝试方法：**无写入或范围偏差；长输出曾被显示截断，已分段补读，不以截断内容推断完成。
- **交接：**第 3 节作为迁移清单；第 4 节源码保护先于 M2。

### PREP-S2 / v1：目录与协作文档准备

- **状态、目标及输入：**完成只读准备。核查 README、AGENTS、旧任务状态和文档分工；必读第 1 节材料及涉及目录说明、审计交付和历史索引。
- **只读范围及交付标准：**功能目录清单、旧任务/结果元数据、对应测试源码；交付文件责任、目录覆盖候选及有证据的复盘候选，见第 5、6 节。
- **结论及证据：**rg 可见树有 8 份 README（7 个 .md、1 个 .txt）；AGENTS 不能代替局部用法说明。这不是包含 ignored 资产/备份的全树总数。保留实现 tests 当前仅 AGENTS 与缓存，不编造测试入口。
- **主 agent 复核：**重列 8 份 README，读取旧审计任务开头、integrity.json 的 PASSED 和 integration/analysis_task_audit；接受“历史有交付、本次未逐项重验”的状态，不自动重启任务。
- **建议改动范围：**M1 公共入口归主 agent；M4A/B/C 的局部 README 可以互不重叠地并行；M5 统一收口 LESSONS 和日志。
- **实际检查/未验证：**Git、rg、目录枚举、Python -B 只读扫描及文档/JSON/测试静态读取；未跑审计、绘图、集成复核或测试，未遍历全部 ignored 资产。
- **偏差、问题及已尝试方法：**无写入。一次猜测的 verification.json 不存在，已改读真实 validation.json；未把不存在文件当证据。
- **交接：**覆盖与历史状态见第 5 节；文档命令待迁移接口及回归稳定后定稿。

### PREP-S3 / v1：验证与溯源准备

- **状态、目标及输入：**完成只读准备。核查历史源码/hash、result_paths、备份及最小回归；必读第 1 节材料、历史 run/analysis JSON、setup_manifest、测试和源码原件。
- **只读范围及交付标准：**小型 JSON/源码与 Git 对象，不加载正式数组/checkpoint；交付严格来源保护方法和最小 CPU 验收。
- **结论及证据：**outputs 下 25 份 JSON 中，带路径记录及 sample0 evaluator/runner 字段形成 7 个唯一“路径＋hash”对、6 种源码内容，均有当前或既有归档匹配；独立 metric_computation_script_sha256 有既有缺口，见第 4 节。数组及权重 hash 未重算。
- **主 agent 复核：**独立确认 25 份 JSON 的数量、当前 11 源码 hash、3 份旧归档 hash、setup evaluator Git 字节来源，以及独立 metric hash 字段和 verify_integration 的写出行为。7 对提取汇总来自 S3；没有扩大成对所有历史元数据字段的完整认证。
- **建议改动范围：**M0 保护原字节，M2 独占 result_paths，M3 独占 tests；消除 S1/S3 对解析器和测试建议的所有权重叠。
- **实际检查/未验证：**元数据解析、静态代码、当前/归档/外部备份的小型源码 hash、Git blob LF/CRLF 核对；未运行测试、正式资产计算或完整外部备份审计。
- **偏差、问题及已尝试方法：**无写入。Windows 下一次 rg 通配参数失败，改用目录加 -g 后完成；独立 metric hash 在已查候选未找到，已停止继续扩展搜索并登记。
- **交接：**第 4 节保护门槛、第 7 节验收；历史 55 项通过不计为本次测试。

## 3. 精确迁移与调用适配清单

以下是未来实施范围，当前未移动。行号以开工文件为准，实施后需重新定位。

| 旧路径 | 目标路径 | 必要适配 |
|---|---|---|
| train_das.py | scripts/training/train_das.py | :23 PairDataset 改为 data_io.das_dataset；:18–21 的 CURRENT_DIR/sys.path 注入改由模块入口承担；:95–102 实际 trainer 自身 hash 语义保留 |
| evaluate_das.py | scripts/inference/evaluate_das.py | models 导入可原样保留；:101–120 默认 checkpoint/output 的 cwd 语义及用户目录 data-dir 约定保持；可原字节移动 |
| prepare_control_inputs.py | scripts/preparation/prepare_control_inputs.py | :63 新生成元数据的示例命令改模块入口；:70–71 cwd 相对默认值保持，旧 JSON 不动 |
| prepare_noise_amplitude_inputs.py | scripts/preparation/prepare_noise_amplitude_inputs.py | :8 digest 导入；:76 generator 自身 hash 保持；:85–86 cwd 默认值不改 |
| run_noise_amplitude_inference.py | scripts/inference/run_noise_amplitude_inference.py | :12 digest 导入；:15 ROOT；:56 evaluator 实现位置；:73–84 子进程模块命令及 cwd |
| run_full_noise_amplitude_inference.py | scripts/inference/run_full_noise_amplitude_inference.py | :12–13 digest/SEED；:16 ROOT；:139 evaluator 实现位置；:159–170 子进程；ROOT 还控制端点、ledger 和默认资产 |
| analyze_control_results.py | scripts/analysis/analyze_control_results.py | 无根模块导入；:53–54 cwd 默认路径及 :113 自身 hash 保留；不运行默认 main 写旧分析 |
| analyze_noise_amplitude_sweep.py | scripts/analysis/analyze_noise_amplitude_sweep.py | :14–17 包导入；:20 ROOT；:172–173 区分当前源码清单与按历史 hash 解析 evaluator；:274–275 默认输出保持 |
| analyze_full_noise_amplitude_sweep.py | scripts/analysis/analyze_full_noise_amplitude_sweep.py | :12–14 包导入；:17 ROOT；:187–190 历史来源校验与当前源码清单；:279 Node 报告渲染不属于 evaluator 启动 |
| das_dataset.py | data_io/das_dataset.py | trainer 调用适配，数据读取、类型和验证不变 |
| __init__.py | scripts/__init__.py | 现仅包标记注释，无初始化副作用；另补 4 个 scripts 子包和 data_io 的空 __init__.py |

四处 ROOT 均应由新位置直接取 Path(__file__).resolve().parents[2]。不把用户参数路径、仓库资产根、当前源码位置混成一种路径；不新增通用路径框架。

内部调用边：trainer → dataset；noise preparation → control preparation.digest；两 runner → digest；full runner → sample0 runner.SEED；sample0 analysis → control metrics/evaluator SSIM/digest/sample0 ALPHAS 与 SEED；full analysis → sample0 analysis 统计函数/evaluator SSIM/digest。保持函数归属，不另造同功能副本。

两 runner 的启动前缀统一为：

~~~text
[sys.executable, "-X", "utf8", "-B", "-u",
 "-m", "scripts.inference.evaluate_das", ...原参数...]
~~~

cwd 固定仓库根。hash 针对实际 evaluator 实现文件，不针对模块名或包标记。保留失败停止、拒绝覆盖、15 步及配置一致性检查。

### 必须同步的辅助文件与测试

| 文件 | 范围 |
|---|---|
| visualization/scripts/analyze_recovery_locations.py:138–139 | control analysis 包导入；保留开工时用户修改，不新增 sys.path 猜测逻辑 |
| visualization/scripts/prepare_recovery_report_figures.py:103–104 | 同一导入适配，不扩展绘图重构 |
| visualization/scripts/result_paths.py:18–33 | digest 导入；显式旧/新源码与受保护原件候选，严格按记录 hash 选择 |
| docs/integration_20261115/verify_integration.py:12,41 | 包导入及既有严格解析；不执行默认入口 |
| tests/test_prepare_control_inputs.py:7 | 导入 |
| tests/test_run_noise_amplitude_inference.py:10–11,32,38 | 导入、字符串 mock，并补模块/cwd 断言 |
| tests/test_full_noise_amplitude_inference.py:7–8 | 导入；补 run 调度的最小 mock，现仅测 prepare |
| tests/test_analyze_noise_amplitude_sweep.py:5 | 导入 |
| tests/test_analyze_full_noise_amplitude_sweep.py:3 | 导入 |
| tests/test_result_paths.py:6 | digest 导入及迁移解析边界用例 |
| tests/test_evaluate_das.py:15,280,379 | evaluator 导入与 create_gaussian_diffusion/torch.load 字符串 mock |

mock 改为真实新包路径，如 scripts.inference.run_noise_amplitude_inference.subprocess.run、scripts.inference.evaluate_das.create_gaussian_diffusion、scripts.inference.evaluate_das.torch.load。test_evaluate_das 中 argv[0] 的旧文件名只是显示名，不是子进程。

根 README :57、65、82 的训练/恢复命令，:69 多卡命令，:89 文件位置及 :99 评估命令需更新。多卡目标为 torchrun 原选项加 --module scripts.training.train_das，保留原参数，不实跑多卡。:187 unittest discover 无需因脚本迁移改变。

visualization/scripts/visualize_das.py:125 仅错误提示提及旧文件名，不是加载调用；本批不要求为此改动额外文件，可由功能 README 说明。未发现其他仓库内维护 shell/PowerShell/batch 启动文件需更新；服务器外部调用未核查。保留实现和历史日志、JSON 不全局替换。

## 4. 源码与旧结果保护门槛

### 4.1 已有来源与缺口

历史 6 种源码内容中，当前 evaluator、sample0 runner、control metrics 的 hash 分别见附录 B；既有归档根为 backups/integration_20261115/original_261023_Yuqing_Resshift_weak_signal/：

| 旧源码内容 | 既有归档文件 | SHA-256 |
|---|---|---|
| all36 runner | run_full_noise_amplitude_inference.py | feae1baf5db7fccbd0534bc8cceadff8bf0926bdb60e5d84fd6ed3065fccbc9e |
| all36 analysis | analyze_full_noise_amplitude_sweep.py | ef76f5b56750ba48b321ce82396874a23cc8e9ea7a33fc71838e45cd9d5aa6be |
| sample0 analysis | analyze_noise_amplitude_sweep.py | 86aaf7cb3440db6aaf26042c0f9801b095828645d0e029ee94305c7cbde108ba |

当前 11 份源码在上述 integration 源码归档中均无同 hash 副本；不能因此宣称外部完整备份或 Git 中也没有。迁移前逐文件选择同 hash 原件，缺少才保存当前字节。最低必须保护仍由根文件满足的 evaluator、sample0 runner、control metrics；为完整回退，M0 应为全部 11 文件登记可验证字节来源。只复制缺少的必要小源码，不复制数组。

setup_manifest.json 记录的 evaluator hash 为 e03abe5eeee935770c6e4535555dbd8318a24633034093f49be9c44c9ee2a2ad。Git 对象 cca9c8bc8d403e87a2cb7817eb85883a96a8e80a:evaluate_das.py 转为 CRLF 后精确匹配；主 agent 已只读复核，尚未写出恢复文件。M0 登记此可重建来源；如需实体原件，写入新的受保护归档并再次核对字节 hash。Git LF blob hash 不能冒充 Windows 工作文件 hash。setup_manifest 原内容与位置不改。

**既有未定位项：**outputs/noise_amplitude_sweep_all36_20261113/analysis_20261113/analysis.json:24516 的独立 metric_computation_script_sha256 为 b8cc89ed15a168f7c30fa71b7304781cb473e4fb8c19c38510d927c3c4871996，无对应路径。当前根 11 文件、既有 integration 源码归档及该 analyzer 已查 Git 历史 LF/CRLF 候选未匹配；未遍历所有外部备份源码。现有两个 analyzer 未引用此字段。保留这一缺口，不改字段，不宣布历史分析因此失效，也不把带路径的来源核对写成“全部历史版本已齐全”。完整源码溯源认证需单独补证，不阻塞当前准备或有界迁移本身。

### 4.2 M0/M2 的保护方法

1. 重核分支、HEAD、git status 和附录 A/B，记录实施时新出现的用户改动；不得仅按 HEAD 恢复文件。
2. 在新的 backups/workspace_refactor_20261117_<唯一后缀>/ 保存缺失的小源码原字节，既有同 hash 原件直接复用。先核对目录不存在，再创建；不覆盖旧归档。当前阶段未创建此目录。
3. 迁移清单唯一保存旧路径、目标路径、原 hash、新 hash、原件位置和匹配状态。放入新的 docs/workspace_workflow_refactor_evidence_20261117_<唯一后缀>/；该证据目录是未来写入候选，当前未创建。
4. M2 的 saved_source_path 显式支持本次 11 路径映射及新归档候选，仍严格要求预期 hash 相等；当前新位置只有相同字节才能满足旧记录。源码回退只适用于 .py；当前输入数组变化必须拒绝，不能从归档取旧数组掩盖。
5. 旧 outputs run/analysis JSON、setup_manifest、integration 的 CSV/JSON、旧源码原件迁移前后做字节 hash 比较，结果只写新证据目录；不改旧 hash 迁就新代码。
6. 不直接运行 verify_integration.py：:103–104 写两份旧 CSV，:113 写 recovery_verification.json。若后续确需小范围保存数组复核，应单独约定少数样本/窗口及新输出位置；本次不调用 main，不重算 648 组。
7. 完成一批后核对范围 diff，保留原修改。失败时先判断实现、测试前提、环境、产物或任务条件，禁止靠兼容分支/删断言变绿。

正式数组、checkpoint、本轮前所有预测及历史元数据均不属于允许修改内容；路径调整不触发重跑正式推理。

## 5. README 覆盖、旧任务状态与文档主记录

### 5.1 文档主记录位置

| 文件 | 唯一职责与维护者 |
|---|---|
| 根 AGENTS.md | 主 agent；核心约束及必读入口，保留现有研究约束，不放完整模板 |
| 根 TASK.md | 主 agent；当前目标、阶段、基线、范围、分工、验收与停止条件，不复制冻结实验配置 |
| docs/EXPERIMENT_WORKFLOW.md | 主 agent；详细流程、任务包/返回/交接/日志模板及未来分支同步规则 |
| 根 CHANGELOG.md | 主 agent 独占；实际改动、影响、验证状态及证据链接；不写未来计划或虚构版本 |
| 根 README.md | 主 agent；总导航、主要入口，保留原有修改 |
| docs/README.md | 主 agent；当前/历史文档状态、目录覆盖索引 |
| 各功能 README | 指定文档执行者；本目录文件职责、调用、输入输出、工作目录、成本和用法 |
| docs/WORKFLOW_LESSONS.md | 主 agent 在收口时维护；有事件证据的问题、修正、影响与预防，不将分歧写成用户错误 |
| 本文及未来验收证据目录 | 准备/交接与完整验证证据只保存一份，其他文档链接，不复制整套报告 |

未来 CHANGELOG 的具体条目候选：M1 完成后记“建立任务与协作入口”；M2/M3 验收后记“11 个根文件归位及调用适配”；M4/M5 后记“功能说明覆盖与历史状态登记”。每条只在实际完成后落盘，标真实验证状态、未提交或真实提交号；准备报告不冒充这些改造已完成。

未来消融仍按 code/test/analysis 三个必需阶段和可选 run 设计；本次不创建阶段分支、worktree、实验卡或服务器任务。

### 5.2 局部 README 的精确候选

| 责任包 | 新增/完善文件；均指该目录下 README.md |
|---|---|
| M4A 核心 | scripts/、scripts/training/、scripts/preparation/、scripts/inference/、scripts/analysis/、data_io/；models/、configs/、tests/ |
| M4B 数据及保留代码 | DAS_Semisynthetic_Test/；其内层项目现有 README；内层 scripts/、tests/、environment/、examples/；261023_Leizheng_resshift/ 及 models/ |
| M4C 图与历史材料 | visualization/ 现有 README；visualization/scripts/、visualization/tests/；draft/ 现有 README 及 draft/scripts/；docs/das_prediction_analysis_20261031/、docs/report_materials_20261114/；下列四个独立绘图脚本目录 |

四个独立绘图脚本目录：visualization/noise_only_global_and_tail_20261112/、noise_only_local_comparisons_20261112/、noise_only_wavefields_1s_128ch_20261112/、noise_only_wavefields_after6s_20261112/（后三者同属 visualization/）。

主 agent 另维护 docs/integration_20261115/README.md 的必要入口/写出提醒；历史验证结论不重写。docs/das_prediction_analysis_20261031/ 有 reproduce_statistics.py 与 compute_reporting_metrics_20261110.py，说明其历史批次和写出行为。根 train/evaluate 实际调用根 models；保留实现独立说明，不认定两套实现相同。保留实现 tests 无可见测试源码，由其上级明确覆盖。

直接复用 visualization/paper_figure_references/ 及 waveforms/ 两份现有 README；matplotlib_offline_py310_linux/ 复用 README.txt。每份局部说明逐项或按明确命名模式覆盖维护文件，不为无入口资源编造命令。

### 5.3 可由上级明确覆盖或排除

- 正式内层 dataset/ 只读，由内层项目 README 说明，不往数组目录新增说明。
- data/、outputs/、runs/ 的可见维护源码扫描未见独立脚本，由根 README 说明资产/来源；ignored 全树未审计，若发现维护脚本再登记局部说明。
- figures/、docs/figures/、report_materials 下 recovery_locations_20261115/、figures_recovery_20261115/ 及 region_labels_20261115/：由其上级 README 明确覆盖资源和结果。
- visualization 下无独立脚本的生成目录，以及上述四脚本目录中的结果子目录，使用明确目录/模式表覆盖，包括原有未跟踪 sample0/sample6/no_title 材料。
- draft/fonts/、matplotlib_offline_py310_linux/wheels/ 由上级覆盖；backups/ 及历史原件只登记角色，不批量改写。
- .git/、.vscode/、__pycache__/ 不属于功能目录。

此表是核实后的首批覆盖候选，不能代替实施结束时按实际文件核对 docs/README 覆盖表。

### 5.4 旧任务与复盘候选

| 材料 | 建议状态与证据 | 后续动作 |
|---|---|---|
| 内层 DATASET_AUDIT_TASK.md | 历史任务，有返修交付记录，本次未逐项重验；outputs/dataset_audit_revised/integrity.json:1–33 为 2026-10-25 PASSED，validation.md:9–19 记历史 15/15，test_audit_dataset.py:229–418 有失败场景 | 不重启。可按任务书 §0.2 的具体读入/计数/元数据问题建立 LESSONS 候选，关联实际测试和 scripts/tests README；不沿用“工业级鲁棒性”概括或无依据归责 |
| docs/dataset_noise_analysis_plan_20261114.md | 历史条件解释计划，有产物；noise_characteristics_20261114/validation.json 记录 accepted；integration/analysis_task_audit 一致 | 当前不扩展噪声统计，不复算历史输入 |
| weak_signal_controls 旧 analysis_20261112.json | 旧汇总 invalidated；all36 独立 analysis_20261113/analysis.json 为 completed 且 conclusions_valid=true | 可记录状态管理事件，运行完成与分析有效分别登记；不能推断曾由谁错误发布 |
| integration README/analysis_task_audit 的正文最多 5 页，与当前研究定义的 3 页 | 存量口径漂移，未核实完整事件链 | 新导航链接当前权威材料，历史值按历史状态处理；本次不改研究文案，不扩成完整归责复盘 |
| 双写文件、盲目重试、放松断言、分支同步失误 | 本调查无可核实事件链 | 只作规则/风险提醒，不伪造已经发生的问题 |

## 6. 后续可直接派发的任务包及顺序

下表是未来实施任务，不是本次已执行事项。共同必读第 1 节、本文相关章节和适用下级 AGENTS。预算仅静态检查、临时 toy/CPU 和必要小范围只读验证；禁正式 checkpoint、GPU 训练/推理、历史产物覆盖及未经授权 Git 操作。每包按第 2 节同一格式返回；范围外发现先登记，不顺带修复。

| 编号/单一负责人 | 目标、允许写入的精确范围 | 依赖、交付标准与停止条件 |
|---|---|---|
| M0 / 溯源执行者 | 重核开工状态；仅新唯一源码归档及新证据目录内的迁移清单/保护快照，不写旧文件 | 首先执行；全部 11 文件有可核对原字节来源，历史运行所需 7 路径/hash 对能定位。原件缺失或当前状态变化先交主 agent，不自行覆盖或切分支 |
| M1 / 主 agent | 根 AGENTS、README、TASK、CHANGELOG；docs/README、EXPERIMENT_WORKFLOW | M0 后；当前任务唯一、文档职责清楚。新命令未验收时明确待生效。规则不改变研究判据；提交不在本任务授权内 |
| M2 / 源码执行者 | 第 3 节 11 文件旧/新位置、必要包标记，4 个辅助脚本；独占 result_paths.py | M0 保护通过后串行迁移；M1 至少已锁定任务和写入责任。交付导入、ROOT、模块子进程与来源解析，范围内 diff 无公式/seed 变化、无根转发副本。需改模型/约束/资产即停止扩大并交接 |
| M3 / 测试执行者 | 第 3 节列明的 7 个 tests 文件；新增用例优先放回这 7 文件，不另建重复框架；日志仅写新证据目录 | M2 交接口稳定后接手，生产实现问题退回 M2。通过第 7 节回归；缺真实资产时改临时 toy/打桩，不能调用正式端点。连续两轮同类失败无新证据停止重复 |
| M4A / 文档执行者 A | 第 5.2 节 M4A 的 9 份 README | 可以先读，最终写入/定稿等 M2/M3 的真实接口与结果；不改配置或测试源码，命令未测即标未测 |
| M4B / 文档执行者 B | 第 5.2 节 M4B 的 8 份 README | M1 职责固定后可与代码调查并行；不改审计任务、数据、结果或保留实现源码，未知状态如实保留 |
| M4C / 文档执行者 C | 第 5.2 节 M4C 的 11 份 README | 与 M4A/B 写入互斥，可并行；新入口说明最终等待 M3。发现需改图、CSV/JSON或研究文案时只登记 |
| M5 / 主 agent | 公共文件收口、docs/WORKFLOW_LESSONS、integration README 必要说明、唯一证据目录中的验收/交接记录 | 各包交付后；核对覆盖/链接/状态，CHANGELOG 只记真实完成改动并链接唯一证据。用计划第 10 节场景走查，不为演练启动实验 |

上述人数表示角色，可以同一执行者串行承担；不要求同时启动七个 agent。公共 TASK、CHANGELOG、docs 覆盖索引和共享交接记录只有主 agent 写；M0 不改 result_paths 或 tests，M2 不争写测试，M3 不暗改生产代码。

依赖顺序：M0 → M1 → M2 → M3 → M4A/C 定稿 → M5。M4B 可在 M1 后与 M2/M3 并行，M4A/C 可先只读整理。任一生产修正使受测内容改变时按影响补相关验证；不能把旧通过结论沿用到新字节版本。

## 7. 最小充分验收与未运行项

**本次实际完成：**Git 状态/索引摘要、适用规则与完整计划读取、rg 调用/README/测试搜索、源码和 JSON 静态核对、小型源码字节 SHA-256、Git 历史字节核对。主 agent 落盘前复核附录 A 的 27 份原材料及附录 B 的 11 份源码，38/38 与开工 hash 相同。本次源码 hash 自检通过不等于测试通过。

**已有历史证据：**docs/integration_20261115/test_results.json 记 55 项（31 根测试＋9 绘图＋15 数据审计）通过；这是旧工作版本记录，本次未重跑，不承诺当前数量仍为 55。历史 JSON 的 completed/conclusions_valid 亦为所读状态，没有重算验证其全部数值。

**落盘后复核：**38/38 项保护文件及源码 hash 再次一致；本文结构自检通过，3 个本地引用有效，TASK/CHANGELOG/WORKFLOW/LESSONS 仍未创建。分支、HEAD 和空暂存状态不变，git status 相比开工仅新增本文。该检查是准备文档验收，不是迁移回归。

### 7.1 未来实施前后命令

以下命令为后续验收，**本次未执行**。均从仓库根目录运行；M0 先在旧布局记录现有根/绘图测试起始状态，M3 在新布局复验。使用 -B 避免源码目录生成 pycache；临时测试产物由现有 TemporaryDirectory 管理。

~~~powershell
Set-Location -LiteralPath 'E:/VS project/261023_Yuqing_Resshift_expertiment'
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s tests -v
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m unittest discover -s visualization/tests -v
~~~

测试日志写入 M0 建立的新证据目录，记录实际退出码、命令、受测文件指纹和限制。根套件包含现有临时玩具模型 CPU 15 步回归，测试加载的只是临时 toy checkpoint。未改数据审计实现时不为迁移默认重跑其历史 15 项套件。

M2 完成后逐项检查九个新命令 --help，并用 import 覆盖 data_io；当前根布局尚不支持这些目标模块：

~~~powershell
$modules = @(
  'scripts.training.train_das',
  'scripts.inference.evaluate_das',
  'scripts.preparation.prepare_control_inputs',
  'scripts.preparation.prepare_noise_amplitude_inputs',
  'scripts.inference.run_noise_amplitude_inference',
  'scripts.inference.run_full_noise_amplitude_inference',
  'scripts.analysis.analyze_control_results',
  'scripts.analysis.analyze_noise_amplitude_sweep',
  'scripts.analysis.analyze_full_noise_amplitude_sweep'
)
foreach ($module in $modules) {
  & 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -m $module --help
  if ($LASTEXITCODE -ne 0) { throw "Module help failed: $module" }
}
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -B -X utf8 -c 'from data_io.das_dataset import PairDataset'
if ($LASTEXITCODE -ne 0) { throw 'data_io import failed' }
~~~

静态检查显示 train/evaluate 的参数解析先于 checkpoint 加载；--help 不能代替 ROOT/default 检查。启动检查不传正式 checkpoint，不运行 analyzer 默认 main。多卡仅核对 torchrun --module 语法和参数，未验证真实多卡运行。

### 7.2 必补最小用例与人工验收

- 两 runner：mock 子进程，精确断言模块前缀、cwd、参数及顺序，失败即停、拒绝覆盖；full runner 的 endpoint/ledger 用临时 toy 文件与必要打桩，不借正式数组构造夹具。
- 来源解析：同 hash 新位置可用；已改新实现不能冒充历史 hash；正确旧原件可命中；缺失时报错；当前 .npy 变化不能由归档绕过。复用 test_result_paths 已有边界用例，只补迁移缺口。
- 保留现有 prepare 的样本顺序、float32、尺度、原输入不变与拒绝覆盖；复用现有 CPU evaluator 的采样/指标/产物回归，不再添加重复大测试。
- 人工 diff 对照参数、默认资产位置、公式、seed 调用顺序、输出名和原有修改；局部 README 按实际维护文件和明确资源模式验收，检查链接及旧任务状态。
- 对照迁移前保护快照核验旧 JSON/CSV/manifest/源码原件不变；核对根无同名转发副本；依计划第 10 节走查旧任务、争写、连续失败、版本漂移、分析有效性等场景。
- 不直接跑历史复核/绘图/分析入口来验收说明文件；需要小范围保存数组检查时再提供预定窗口和新输出位置。本次未运行任何相关单元测试或 --help。

## 8. 真正阻塞项与交接

**本次准备无阻塞，已交付。**正式迁移的前置门槛是 M0 的原字节保护及重新核对现场状态；本准备阶段未创建归档，因此该门槛尚未完成。

独立 b8cc89ed… metric hash 是已有证据缺口；限制“全部历史源码齐全”的说法，当前不要求为此无限扩展搜源。服务器外部启动、ignored 全树、正式数组/权重当前完整性、正式运行与多卡均未验证；不以其为本轮准备完成条件。应用阈值未确认不阻塞目录准备，但继续约束研究结论。

主 agent 接手实施时首先重读本节与 M0，再按文件所有权派单；本文不授权自动执行后续完整改造。用户若指派实施，可直接使用 M0–M5，无需再次设计任务边界。偏离范围、原件不匹配或连续失败必须带证据返回，不改验收条件迁就已发生的操作。

## 附录 A：开工时原有材料字节快照

下列 27 项仅包含 6 份原有修改、4 个未跟踪目录内 20 份文件和讨论计划。不是全仓库或正式数据完整性清单；原有工作归属不计入本次成果。路径相对工作区，SHA-256 为工作文件原字节。

| 路径 | 字节数 | SHA-256 |
|---|---:|---|
| docs/report_materials_20261114/recovery_locations_20261115/region_labels_20261115/noise_level_recovery.pdf | 61814 | 091050a46031d03dbc85bf521b74a0f3f64e833d0b46ff7eb1d092a1d110cbd4 |
| docs/report_materials_20261114/recovery_locations_20261115/region_labels_20261115/noise_level_recovery.png | 330001 | 84ab2befe2fbb845a0113f0d974fa451a8ee4a8742e9d243857f3f0b09c22f28 |
| docs/report_materials_20261114/recovery_locations_20261115/region_labels_20261115/verification.json | 1018 | d0bec22c154f173a7443aedb72541dfd34c6cb487a909664a5f35a89325a07a6 |
| visualization/noise_only_local_comparisons_20261112/no_title_W5_20261115/plot_metadata.json | 1992 | 5e2cb69acb749f1cbdb442c81f828f02785f15683c35d22553e54bb8a254a7cc |
| visualization/noise_only_local_comparisons_20261112/no_title_W5_20261115/sample0_ch64_8-9s.pdf | 20459 | 91b7063f6df162cecfe8d73a9cd8944a94b989cf10c342c5bbeb6d8809fef22e |
| visualization/noise_only_local_comparisons_20261112/no_title_W5_20261115/sample0_ch64_8-9s.png | 531454 | 664e681c3a4ed4a725fd1acdf8d47cc239f4e8809559d2956d85fa5ce9016a79 |
| visualization/noise_only_sample0_1-2s_simplified_20261115/no_title/plot_metadata.json | 2448 | a32bd7f9edbbeb91ee9025dce85572760c8fa13b99b55915dbdba3c21dd79544 |
| visualization/noise_only_sample0_1-2s_simplified_20261115/no_title/sample0_1-2s.pdf | 251505 | 7f117b4dfaafd51aaf6584a3a16b24e3666bc94d87ed871185b7889822fd296a |
| visualization/noise_only_sample0_1-2s_simplified_20261115/no_title/sample0_1-2s.png | 614475 | 6216e14b1f5460416e917656564c4d6302a25c7a4eb67561351afd37ef5a0005 |
| visualization/noise_only_sample0_1-2s_simplified_20261115/plot_metadata.json | 2030 | 55e280c3bb8bf95ff2f336f7afc97cba0c7c974ebe6a6a5b15439e0362ab7d94 |
| visualization/noise_only_sample0_1-2s_simplified_20261115/sample0_1-2s.pdf | 251003 | 8616ff02754d5cc43fb3d49ec6f6d4231406db24c7a07cc4fed5024a573f2493 |
| visualization/noise_only_sample0_1-2s_simplified_20261115/sample0_1-2s.png | 627640 | ace68c9dda315fb4a969f790435fd7cfd79797ffac1d3e73a123c77306d8f6b4 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/error_title/plot_metadata.json | 1912 | b7a041bb3f7a256d015e3f44ee6a12f62673373d2b6cc55ab2b5306435b2b07e |
| visualization/noise_only_sample6_7-8s_simplified_20261115/error_title/sample6_7-8s_wavefield.pdf | 235501 | 6b94fd140e26d2a1d2455ca50e158fcb35efc749e8cf3d981930e31f57913a10 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/error_title/sample6_7-8s_wavefield.png | 589214 | 7c9fd660b33ce0f336a5882cef0b36d876bd942e0460a5602d074241746d86e6 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/plot_metadata.json | 3263 | 8ff63c97053d944d9d8aab22a17150e3a3a91697d26218af6789578735d0e8e6 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/sample6_7-8s_wavefield.pdf | 235303 | d6f3b6013883d10eb6a89094399b339f36f427397adca0b245582f7ba1c6c9c2 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/sample6_7-8s_wavefield.png | 591617 | 55383b51ebd6ce6b0f56218d4540f1aebd55e7ee3b73fb31a5fce2a50bf6aef6 |
| visualization/noise_only_sample6_7-8s_simplified_20261115/sample6_ch64_7-8s_waveform.pdf | 21136 | 48e30bf740a7bc0126d96f5411a4de87e1b13206c3fab0afe4e678944f9b978f |
| visualization/noise_only_sample6_7-8s_simplified_20261115/sample6_ch64_7-8s_waveform.png | 425168 | 3ac28883f284af661b0c3591c46ae4d1297a228593bd14554d6644bee5ba4bde |
| docs/report_materials_20261114/汇报文案.md | 33374 | 0b6fffcd0929b583d4f2950f869f4b6ab72f71472a58c205396744679b44f5e9 |
| docs/RESEARCH_MAINLINE.md | 6202 | cada8b07b88ccdc2ece4e87060f29b00717114921b2365d4d53e44866181f6fb |
| docs/workspace_workflow_refactor_plan_20261117.md | 37833 | d95b922988f9a6b15371db56ab914caa770c4d45132fa31a3746a7059f9c5078 |
| README.md | 17025 | 7b7127200dbe781f49d2d8de9b4c1da43c1e15b10c19a59f27a75e7c7ea36120 |
| visualization/noise_only_local_comparisons_20261112/plot_noise_only_local.py | 6918 | 013cb761f9d5c3c66e93ae31a225feba65968d610f96a8aa508e23f97e9c2c5f |
| visualization/noise_only_wavefields_1s_128ch_20261112/plot_noise_only_wavefields.py | 7099 | 666e6b1f0bc160c0d74d9913285ab8b39786c7d9b0cb1316a72fa4012f849984 |
| visualization/scripts/analyze_recovery_locations.py | 16183 | bdaf95b3af7174af1e9a29bcd5a008448570a2d75119e8b5da3a56962a8cdb38 |

## 附录 B：11 份当前源码迁移基线

迁移后 hash 尚不存在，必须由实际实施者填写到唯一迁移清单；本表不编造迁移后验证。

| 旧路径 | 目标路径 | 原 SHA-256 |
|---|---|---|
| train_das.py | scripts/training/train_das.py | a4c934f7b2c091feeeb21cbc629bf5dcef9f7d2d057a52633f075ef94f22ef4e |
| evaluate_das.py | scripts/inference/evaluate_das.py | 385974fb6f32671fe41d1694863c6be6e5db0c508cbcc2eb9ed4b18c8e555c33 |
| prepare_control_inputs.py | scripts/preparation/prepare_control_inputs.py | 8bc23929e4bdc9dd6c75fd103f5d1f72a48c8ea01c7ba0bab52095c1f25811f4 |
| prepare_noise_amplitude_inputs.py | scripts/preparation/prepare_noise_amplitude_inputs.py | ea00cec15ea8f942779255ca51731f2305b35cdb6fb330f314cc0fdcbf183dcc |
| run_noise_amplitude_inference.py | scripts/inference/run_noise_amplitude_inference.py | 4fa90bfbd5770cba02e311b9e1810010ae47c9f169bb5e82ea616c75011cb000 |
| run_full_noise_amplitude_inference.py | scripts/inference/run_full_noise_amplitude_inference.py | 1120ae678d63a3c6ef13e37a8cc2fc09c30f19198e1d8caf4a9d128c92eea46d |
| analyze_control_results.py | scripts/analysis/analyze_control_results.py | 621219913a9a2f4fe60f8d787c33fdc35757c682ea44a0ca778d05767aad5811 |
| analyze_noise_amplitude_sweep.py | scripts/analysis/analyze_noise_amplitude_sweep.py | e72666968260fc7d22e0429b1b9e2071c1cfd299b85216d95099160395b04211 |
| analyze_full_noise_amplitude_sweep.py | scripts/analysis/analyze_full_noise_amplitude_sweep.py | 857877fa30c9146c3c49d0a017b32f64b0ae1b0b862f5f6b4bba542ccaf4bf52 |
| das_dataset.py | data_io/das_dataset.py | 5a697b70a99ce173c9d0c05ecfaf5267922781f6d32964899227da2f6970329b |
| __init__.py | scripts/__init__.py | b6cec7e87b92d88279df8043d77104d035ea15d329b3b64a7133f3e093b4d519 |

