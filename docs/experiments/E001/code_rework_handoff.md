# E001 code 阶段返修交接记录（针对 T01～T04 与 P2 记录契约）

- 任务编号：`E001`
- 阶段：`code`（返修轮次，承接 [test_handoff.md](test_handoff.md) 退回项）
- 日期：2026-11-18
- 工作区：`E:/VS project/261023_Yuqing_Resshift_expertiment`
- 分支：`codex/exp/e001/code`（由同 commit `codex/exp/e001/test` 无损切回，保留全部未提交交付与历史证据）
- 共同冻结基线与当前 HEAD：`2a2e6bdeaeded645295bbe182c3e4cfec19fe71d`（未提交、未推送）
- 唯一返修证据目录：[code_rework_evidence_20261118/](code_rework_evidence_20261118/)

---

## 1. 状态与结论

- **状态**：完成（待 `test` 阶段按新文件指纹独立复验）。
- **结论**：[test_handoff.md](test_handoff.md) 中复现的 T01～T04 四项生产缺陷及两项静态记录缺口（S01～S02）均已修复。在不修改 `tests/test_e001_acceptance.py` 与受保护原件的前提下，全部 6 项验证命令（2 个 CLI `--help`、原 E001 5 项测试、既有指标 1 项回归、独立验收 7 项、`git diff --check`）均退出码 0。

---

## 2. 改动及影响

### 生产代码修改（2 份）
1. `scripts/inference/run_recovery_boundary.py`
   - **T01（预算覆盖写入快照）**：在 `run_scheduler` 中深拷贝配置为 `effective_config`，当传入 `--budget-minutes` 时校验正值并覆盖写入 `effective_config["budget"]["total_budget_minutes"]`，使中间及最终 `run.json` 快照如实记录生效预算（不改原配置文件）。
   - **T02（四组保存数组完整校验与指标来源）**：新增 `_resolve_eval_artifact_path` 与 `_validate_and_load_case_outputs`，校验 `evaluation_results.json` 的 `status == "completed"` 及 `inputs_path`、`targets_path`、`predictions_path`、`absolute_errors_path` 全部存在、shape 一致、数值全部有限、`absolute_errors >= 0`，且保存的 `inputs`/`targets` 与准备目录 `test_x.npy`/`test_y.npy` 逐元素一致；使用实际保存的 `inputs`/`targets`/`predictions` 计算窗口指标。
   - **T03（异常收尾）**：将输出校验、指标计算与 `metrics.csv` 落盘纳入逐档异常处理；发生 `TimeoutExpired`、`CalledProcessError` 或校验/指标异常时，将该档记为 `timed_out`/`failed` 并保留命令与错误详情，设 `run_status="failed"`、立即停止队列并落盘最终 `run.json`，无完成档时不触发分析。
   - **S01（动态 HEAD）**：新增无 `subprocess` 依赖的 `get_git_head(REPO_ROOT)`，直接解析 `.git/HEAD`（兼容 worktree 与 `packed-refs`），替代硬编码 commit，且不干扰测试对 `subprocess.run` 的 mock。
   - **S02（P2 完整元数据与独立分析状态）**：每档记录 `command`、`cwd`、`exit_code`、`cycle_duration_seconds` 及四组 NPY + `evaluation_results.json` + `metrics.csv` + `inference.log` 的 SHA-256；顶层与中间 `run.json` 补齐 `deadline_time`、`prepared_dir`、`preparation_json_sha256`、`source_sha256`、`checkpoint_path`、`checkpoint_sha256`、`historical_sources` 及独立 `analysis` 状态（触发自动分析后回写分析状态、`conclusions_valid` 与 `analysis.json` SHA-256）；加载存在的历史条件 CSV 时同步校验主键完整性；`save_json_atomic` 启用 `allow_nan=False`。
2. `scripts/analysis/analyze_recovery_boundary.py`
   - **T04（历史分析有效性门禁与溯源）**：在创建输出目录前强制核验 `hist_analysis_path` 存在且满足 `status == "completed"` 与 `conclusions_valid is True`（否则抛 `ValueError`），同时强制核验 `cond_csv_path` 存在；在 `analysis.json` 写出 `historical_sources`（含两文件真实路径、SHA-256 及状态）并在 `source_and_code_sha256` 登记两者 SHA-256；`analysis.json` 写出启用 `allow_nan=False`。
   - **历史来源指纹固定（对照 `run.json`）**：强制要求 `run.json` 包含 `historical_sources`（含非空 `conditions_csv_sha256` 与 `analysis_json_sha256`，若登记 `run_json_sha256` 亦一并核对），并逐一与磁盘实际文件 SHA-256 严格比对；历史指标表或历史元数据变更后直接抛 `ValueError` 拒绝生成有效结论。
   - **主键完整性检查**：新增 `validate_metrics_primary_keys`，并在 `merge_metrics` 中禁止任何重复 `(alpha, region, sample_index)` 主键覆盖；在创建输出目录前分别对历史条件表、每档完成 `metrics.csv` 以及合并后全表校验 `(alpha, region, sample_index)` 的精确唯一完备性（重复、缺失或非预期主键均直接抛 `ValueError`，同时禁止完成档位 `alpha` 重复或与历史 `alpha` 重叠）。
   - **补充保护**：`compute_window_metrics_for_arrays` 入口增加 `np.isfinite` 检查，拒绝非有限数组进入指标。

### code 阶段自检测试同步（2 份）
3. `tests/test_run_recovery_boundary.py`：更新原有 V3/V4 mock evaluator 夹具，按真实 `evaluate_das.py` 契约完整写出四组 NPY 及 JSON 字段（不放宽真实校验），并在 V3 中补充核验动态 `git_commit`、`deadline_time`、`checkpoint_sha256`、四组输出文件指纹、命令/退出码及独立 `analysis` 状态。
4. `tests/test_analyze_recovery_boundary.py`：补全 V5 夹具中 `alpha=0` 的三窗口历史数据与自包含临时 `dummy_hist_analysis.json`，在 `run.json` 中登记 `historical_sources` 指纹，核验 `historical_sources` SHA-256 记录，并补充失效历史分析、历史指标表篡改、单档/历史表保持行数不变但主键重复缺失均被 `ValueError` 拒绝且不生成输出目录的最小回归检查。

### 明确未改动文件（保护核验见 [hashes.json](code_rework_evidence_20261118/hashes.json)）
- `tests/test_e001_acceptance.py`（SHA-256 保持 `f693f7ad...`，断言一字节未改）
- `configs/e001_recovery_boundary.json`（SHA-256 保持 `b8789cd7...`）
- `scripts/inference/evaluate_das.py`、`tests/test_analyze_noise_amplitude_sweep.py`
- 原历史记录与证据：`docs/experiments/E001/code_handoff.md`、`code_evidence/`、`test_handoff.md`、`test_evidence/`

---

## 3. 验证证据与实际文件指纹

完整日志见 [verification.log](code_rework_evidence_20261118/verification.log)，结构化命令退出码见 [commands.json](code_rework_evidence_20261118/commands.json)，完整文件 SHA-256 见 [hashes.json](code_rework_evidence_20261118/hashes.json)。

| 验证命令（仓库根，`E:/CondaData/envs_dirs/pytorch/python.exe -B -X utf8`） | 退出码 | 结果 |
|---|---|---|
| `-m scripts.inference.run_recovery_boundary --help` | 0 | 通过 |
| `-m scripts.analysis.analyze_recovery_boundary --help` | 0 | 通过 |
| `-m unittest discover -s tests -p test_*recovery_boundary.py -v` | 0 | 5 项全部 OK |
| `-m unittest discover -s tests -p test_analyze_noise_amplitude_sweep.py -v` | 0 | 1 项 OK |
| `-m unittest discover -s tests -p test_e001_acceptance.py -v` | 0 | 7 项全部 OK（原 3 FAIL + 1 ERROR 均已修复） |
| `git diff --check` | 0 | 无空白/冲突错误 |

### 更新后的关键文件 SHA-256
| 文件路径 | 更新后 SHA-256 | 状态 |
|---|---|---|
| `scripts/inference/run_recovery_boundary.py` | `754d914817505eaee025acb0f44d85fa133e7030861fb692ea45fdf9eaf0f4cd` | 已返修 |
| `scripts/analysis/analyze_recovery_boundary.py` | `423ae5ef7347f080bb6f36f6437af2ac73ceafdee657a31526638415d66718da` | 已返修 |
| `tests/test_run_recovery_boundary.py` | `5cd9cd8000843313d017cee92b39860dd544cacea3b633176fc6a83f943f791f` | 夹具与契约同步 |
| `tests/test_analyze_recovery_boundary.py` | `6231136993c5ef0e6e4f9cafcc9a4be2fcf25c736fb8f9c5b4711a363c37722e` | 夹具与回归同步 |
| `configs/e001_recovery_boundary.json` | `b8789cd714c85015e515281e826cf0a485e11f0aebfb0318a53f62371b64e710` | 未变 |
| `tests/test_e001_acceptance.py` | `f693f7ad1df9437cde0dbd66f80a3126c27ad94ed41752513fa3b6c63548589e` | 未变 |

---

## 4. 未验证项、限制与交接

- **未验证项与限制**：本轮仍仅执行 CPU/mock/临时夹具验收，未准备正式 E001 输入、未加载真实 `last.pt` checkpoint、未运行 GPU 推理、未运行整仓测试；改动尚未 `git commit` 或推送。
- **交接与下一步**：单向交回 `test` 阶段（`codex/exp/e001/test`）按上述更新后文件 SHA-256 独立复验（记录新一轮测试证据，不改写旧 `test_evidence/`）；仅在独立复验通过并获用户明确授权后，方可进入 `run`/`analysis` 阶段。
