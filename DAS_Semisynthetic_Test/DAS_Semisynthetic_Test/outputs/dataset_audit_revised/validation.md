# 可复用读取与检查逻辑针对性回归验证报告 (Validation Report)

依据《数据集审计返修与交付任务书》第 5.5 节要求，针对上轮只读审查发现的代码逻辑漏洞，本轮编写了独立的回归测试套件 [`tests/test_audit_dataset.py`](../tests/test_audit_dataset.py)。测试基于标准库 `unittest`，采用小型动态合成数据包在隔离的临时目录中运行，**严禁且未曾改动、截断或污染真实数据集**。

---

## 1. 回归验证执行概况

- **测试套件文件**：`tests/test_audit_dataset.py`
- **执行命令**：
  ```powershell
  & 'E:\CondaData\envs_dirs\resshift_env\python.exe' -m unittest -v DAS_Semisynthetic_Test/DAS_Semisynthetic_Test/tests/test_audit_dataset.py
  ```
- **解释器环境**：`E:\CondaData\envs_dirs\resshift_env\python.exe` (`Python 3.13.11`)
- **执行耗时**：`15.449 秒`
- **测试统计**：
  - **总用例数**：`15` 个
  - **通过用例数 (Passed)**：`15` 个
  - **失败用例数 (Failed)**：`0` 个
  - **跳过/未执行用例数 (Skipped)**：`0` 个
  - **总体状态**：`OK (100% Passed)`

---

## 2. 覆盖场景与关键案例验证记录

| 场景序号 | 测试方法名称 | 注入缺陷 / 验证边界条件 | 预期判定 | 实际测试输出与断言结果 | 状态 |
|:---:|---|---|---|---|:---:|
| **1** | `test_case1_valid_dataset` | 小型完整合法数据包（网格 `8×32`，样本数 `train:4, val:2, test:2`，NPZ样例2个） | 正常读取，实际元素数严格基于动态 shape 计算（而非写死 128×4096） | `exit_code=0`，硬错误 0 个，精确扫描 5,632 元素（正式4096 + 样例1536） | ✅ 通过 |
| **2a** | `test_case2_missing_mandatory_file` | 缺失必需正式文件（删除 `train_y.npy`） | 捕获缺失错误，记录路径，剩余存在的文件继续扫描，不崩溃 | `exit_code=1`，捕获 `Mandatory formal file missing: dataset/train_y.npy` | ✅ 通过 |
| **2b** | `test_case2_missing_examples_dir` | 缺失样例目录（删除 `examples/`） | 判定为硬错误，不误报通过 | `exit_code=1`，捕获 `Mandatory examples directory missing` | ✅ 通过 |
| **3a** | `test_case3_truncated_npy` | NPY 文件末尾截断 10 字节（Header 与实际文件长度不符） | 识别文件头与载荷长度不符，标记 `ERROR_HEADER_MISMATCH` | `exit_code=1`，捕获 `Length mismatch: actual 2166 vs expected 2176` | ✅ 通过 |
| **3b** | `test_case3_corrupted_npz` | NPZ 内部 ZIP 压缩块注入损坏字节 | ZIP CRC32 校验失败并报告成员名称 | `exit_code=1`，捕获 `CRC failure on zip member: x.npy` | ✅ 通过 |
| **4** | `test_case4_shape_and_ndim_errors` | formal `val_y` 宽度减半 (shape不符)；`test_x` 降为2D (ndim错误)；`train` 网格通道变为10 (与config网格不符) | 分别精准定位具体维度与网格不匹配，且绘图安全跳过异常切片 | `exit_code=1`，分别捕获 `shape mismatch`、`ndim mismatch`、`grid shape mismatch` | ✅ 通过 |
| **5** | `test_case5_metadata_validity` | `normalization = -10.0` (非正)；`phase_mode = INVALID` (非法)；single 下包含到时差；P-S 缺少到时差；manifest 缺失样本行 | 逐字段语义类型与有限性校验，缺失映射明确报警（禁止静默补值） | `exit_code=1`，捕获负归一化、非法模式、P-S异常、以及 `missing from manifest.csv` | ✅ 通过 |
| **6** | `test_case6_non_finite_values` | 在 formal `train_x` 注入 `NaN`，在 `val_y` 注入 `+Inf`，在样例 NPZ 注入 `NaN` | 精确区分并累计非有限值，状态标记为 FAILED | `exit_code=1`，`formal_nan_count > 0`，`formal_posinf_count > 0`，`npz_nan_count > 0` | ✅ 通过 |
| **7a** | `test_case7a_npz_shape_mismatch` | 独立测试 NPZ 内部 `n` 数组宽度不符（`(8, 16)` vs `(8, 32)`） | 明确报出 shape 不匹配错误，不被后续混合计算掩盖 | `exit_code=1`，捕获 `Shape mismatch between x (8, 32), y (8, 32), n (8, 16)` | ✅ 通过 |
| **7b** | `test_case7b_npz_mixture_tolerance` | 独立测试在 shape 完全匹配的前提下，`x - (y + n)` 误差人为加大到 0.5（超过 float32 容差） | 明确报出超出容差混合误差，无伴随 shape 报错（解耦验证） | `exit_code=1`，捕获 `Mixture relation x = y + n exceeds float32 tolerance: max_abs_diff=0.5` | ✅ 通过 |
| **8** | `test_case8_split_overlap_and_holdout_leakage` | manifest 中 `val` 与 `train` 共享噪声切片 ID；`test` 使用保留切片 ID `901` | 独立集合交集检测，精准报错切片交叉与泄漏 | `exit_code=1`，捕获 `Split overlap detected` 与 `Holdout leakage detected` | ✅ 通过 |
| **9** | `test_case9_missing_manifest_column` | `manifest.csv` 缺失整列 `frequency_hz` | 字段结构层校验捕获缺失列，转为规范失败记录，杜绝 `KeyError` 崩溃 | `exit_code=1`，捕获 `Manifest missing required column(s): ['frequency_hz']` | ✅ 通过 |
| **10** | `test_case10_bad_snr_metadata` | `target_snr_db` 被篡改写为非法字符串 `'bad_snr'` | 校验阶段拦截记录错误，下游分层抽样与绘图安全过滤非法行，交付产物完整写出，无 `ValueError` 中断 | `exit_code=1`，捕获 `target_snr_db non-finite/invalid 'bad_snr'`，`report.md` 成功生成 | ✅ 通过 |
| **11** | `test_case11_single_array_scanning_when_partner_missing` | 缺失 `train_y.npy`，但在仍存在的 `train_x.npy` 中注入 `NaN` | 单数组扫描与配对检查完全解耦，`train_x.npy` 被正常读取，其中的 NaN 被准确检出并累计 | `exit_code=1`，`formal_nan_count > 0`，捕获 `train x sample [0] contains NaN` | ✅ 通过 |
| **12** | `test_case12_npz_extra_numerical_member_nan` | NPZ 样例增加额外数值数组成员 `extra_z.npy` 并注入 `NaN` | 真正遍历 NPZ 内部所有数值成员进行数组级扫描与元素累计，检出未知数值成员中的非有限值 | `exit_code=1`，`npz_nan_count > 0`，捕获 `Member 'extra_z' contains NaN` | ✅ 通过 |

---

## 3. 全量实测执行与复现命令

在上述 15 项回归测试全部通过后，针对真实数据集执行了全量复测：

```powershell
cd 'E:\VS project\261023_Yuqing_Resshift_expertiment\DAS_Semisynthetic_Test\DAS_Semisynthetic_Test'

& 'E:\CondaData\envs_dirs\resshift_env\python.exe' scripts\audit_dataset.py `
  --package-root . `
  --data-root dataset `
  --examples-dir examples `
  --output-dir outputs\dataset_audit_revised `
  --seed 20261024 `
  --overwrite
```

- **全量复测退出码**：`0 (PASSED)`
- **全量扫描元素数**：`336,592,896 个`（正式数据 327,155,712 元素 + 样例 9,437,184 元素）
- **非有限值计数**：formal NaN/Inf: 0，NPZ NaN/Inf: 0。
- **验证结论**：可复用数据读取、结构解析、元数据深层语义校验、元素精算与错误捕获逻辑已完全修复并具备工业级鲁棒性。
