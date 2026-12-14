# ResShift E005 协作说明

E005 研究在 v2a 训练集补齐波包区域标注后，主体和弱波包加权是否改善 DAS 去噪。当前任务、权限和实验阶段见 [TASK.md](TASK.md)，正式执行只以 [E005 执行手册](docs/E005_REGION_WEIGHTED_EXECUTION_ZH.md) 和用户最新授权为准。E004 和 E001 材料保留为历史参考。

- E004 工作区、原始数据包、真实记录和既有 checkpoint 与预测只读。使用原输入与目标的共用归一化尺度。涉及数组差值时，先转为 float32 或 float64。
- 本机 Python 为 `E:/CondaData/envs_dirs/pytorch/python.exe`。新增结果写入 `outputs/experiments/E005/` 下的独立目录，保留配置、样本标识、输入与产物哈希。
- 同一文件同一时间只由一个负责人写入。主 agent 维护 TASK、CHANGELOG 和交接索引。出现两轮同类失败且没有新证据时，返回失败证据，保留完整性约束。
- 当前阶段授权为建分支、迁移必要文件和交付方案。实现、正式训练和推理按后续指派启动。提交、推送和服务器操作按具体授权执行。
- 默认使用简体中文。操作与验收流程见 [EXPERIMENT_WORKFLOW.md](docs/EXPERIMENT_WORKFLOW.md)。
