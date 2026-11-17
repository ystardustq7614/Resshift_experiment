# 两个工作区的本地整合记录

**唯一研究主线：模型在什么噪声程度上恢复不了真实信号？**

主入口：`E:/VS project/261023_Yuqing_Resshift_expertiment`，集成分支：`codex/recovery-boundary-integration`。原`261023_Yuqing_Resshift_weak_signal`目录和原研究分支保留。必要本地提交与合并已获用户授权；不推送、不发布、不删除原目录，不启动正式训练或重跑正式权重推理。

本文主体是 2026-11-15 整合时的历史记录。2026-11-17 的脚本归位与本次验证另见[当前任务](../../TASK.md)及[改造证据](../workspace_workflow_refactor_evidence_20261117_execution/)；旧 JSON/CSV、源码 hash 和下列历史验收记录保留原样，不作为新版本已验证的替代。

## 整合了什么

- dataset工作区：正式数据、数据审计与噪声条件分析、绘图脚本、现有图和汇报材料。
- weak_signal工作区：完整已提交代码树（包含sparse checkout未检出的文件）、工作区中的评估改动、对照/噪声扫描脚本及测试、准备好的输入、epoch107/step1620 checkpoint、保存的预测与分析。
- 两边原有提交历史均保留。两条历史没有共同祖先，因此先建立本地保护提交，以手动文件并集构造合并树；Git合并记录只提供父提交关系，文件并集另有逐项清单和校验。
- `.gitignore`合并两边规则；根README采用运行代码说明并增加当前入口；draft和visualization说明保留双方内容。不同缓存及文档的双方原件放在`backups/integration_20261115/`。没有静默覆盖未解决的代码冲突。补入来源分支最新说明时的两处文档冲突，保留主目录现行说明并归档对方版本，记录见[说明提交合并](documentation_tip_merges.json)。
- 原本因公共本地exclude排除的3个数据审计说明/脚本/测试，在集成分支显式纳入；其他分支的代码树保持原样。模型及新生成的大数组沿用忽略规则，不由Git提交代替文件备份；原历史中已追踪的数组保留其追踪状态。

## 恢复与文件保护

完整备份：`E:/VS project/resshift_merge_backup_20261115_042153`。

备份包含两个目录的全部文件、公共Git目录、worktree元数据、index、sparse配置、未提交差异、分支/远端/标签/stash记录，以及通过验证的`all_refs.bundle`。`manifest.json`记录每个备份文件的SHA-256及字节数，状态为verified。备份与原目录保留；恢复时先在新目录核验，不在现有工作区硬重置。

[文件保护清单](original_file_preservation.json)逐项覆盖整合前1436个非Git工作文件：1392个在主目录保持原字节，44个原版本因有意编辑或缓存变化另存归档。所有1436份原字节均可在主目录或其归档中找到。旧AGENTS原件另存为`AGENTS.original.md`，避免归档旧指令覆盖当前主线。

[文件并集清单](file_union.json)记录来自weak_signal的1098份提交/工作文件及处理方式；[保护与目录覆盖汇总](preservation_and_coverage.json)提供计数。完整备份还包括未在此计数内的Git内部文件和历史对象。

## 分支与目录覆盖

[目录覆盖表](directory_coverage.csv)记录两个工作区每个相关目录采用的说明及继承关系：experiment有123个AGENTS，覆盖179个目录；weak_signal有77个AGENTS，覆盖81个目录。归档子目录及公式渲染资源继承上级说明；Git内部、缓存与IDE环境目录不当作研究源码目录。

[分支覆盖表](branch_coverage.csv)逐项列出8个本地分支：`codex/recovery-boundary-integration`、`codex/weak-signal-diagnosis`、`dev`、`local-training`、`main`、`server-code`、`test/code`、`test/dataset`。非集成分支仅补充研究说明，逐个验证非说明文件的blob和mode不变。另见[6个未检出分支的原提交/说明提交对照](branch_documentation_updates.json)。各分支每个目录的说明位置见[分支目录覆盖表](branch_directory_coverage.csv)。远端跟踪引用、标签和stash不改动；文档提交尚未推送。

## 路径与运行

另以`.gitattributes`将PDF声明为binary，避免Windows换行转换；[二进制校验](binary_preservation.json)确认714个已追踪二进制文件（含326份PDF）的暂存blob与工作文件原始字节一致。

历史JSON和其哈希保持原样，不批量重写溯源记录。`visualization/scripts/result_paths.py`集中将两个旧worktree根路径映射到当前仓库根目录；已接入幅值扫描分析、局部波场读取和全量扫描的旧对照复用；历史代码哈希按SHA-256选择归档原件，当前输入数据变更仍会拒绝，当前恢复分析/汇报绘图默认使用主目录的outputs。

正式数据、checkpoint、扫描准备数据与六档评估数组均在主目录。主线复核的实际文件读取全部落在主目录，不依赖旧weak_signal目录提供数组。[旧对照复用预检](inference_reuse_preflight.json)已通过，子进程在启动前拦截，没有开展新推理。服务器绝对路径与旧命令仍作为历史记录保留；重新运行历史训练/推理命令时需使用当前目录的明确参数和新的输出目录。

以下为历史复核命令，会读取保存数组并重算 648 组指标，**写回本目录两份 CSV 和 recovery_verification.json**。目录迁移验收不直接执行此入口；需要复核时另行指定新输出位置和范围。

```powershell
& 'E:/CondaData/envs_dirs/pytorch/python.exe' -X utf8 docs/integration_20261115/verify_integration.py
```

该复核检查15项扫描来源哈希和checkpoint哈希，逐样本复算六档、三个窗口的648组指标，与原全场/原尾段及最新末段CSV比较；原数组用只读mmap读取，保持原幅值。

## 验证与研究结论

- 55项相关测试通过：运行/指标/扫描/路径31项、绘图9项、数据审计15项。测试中的故障夹具会输出`AUDIT FAILED`，它们是验证错误检测的预期输入；测试套件最终为OK。包含一个玩具模型的CPU采样回归测试，没有重跑正式checkpoint。
- [历史分析来源核对](historical_analysis_sources.json)：原分析记录的36项来源及代码哈希全部匹配当前文件或归档原件。
- [恢复证据验证](recovery_verification.json)：16项保护哈希、648组保存数组复算、18组汇总均通过。
- [逐样本同窗条件](recovery_window_conditions.csv)与[恢复证据汇总](recovery_boundary_evidence.csv)同时给出α、输入SNR、噪声RMS、真值RMS、CC、增益、相对L2及数学参照计数。
- [最终整合验证](verification.json)记录分支、文件保护、说明覆盖与工作区状态；当前材料和任务的取舍见[任务复核表](analysis_task_audit.md)；详细研究定义见[RESEARCH_MAINLINE.md](../RESEARCH_MAINLINE.md)。

末段8.96–10.24 s的同窗输入SNR中位数，在α=0.5、0.75、1分别为−17.28、−20.80、−23.30 dB，对应相对L2≥1计数15/36、21/36、23/36。这些中位数描述一组不同配对，不是统一失败SNR。全场六档仍为0/36越过数学参照；实际应用恢复失败阈值与群体达标率尚待用户确定。

本次没有测试α>1、没有候选区间补点或多seed确认，也没有重新制作PPT文件。当前汇报正文最多5页，已改为恢复边界主线；辅助去噪收益保留在备查。
