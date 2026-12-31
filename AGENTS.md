# ResShift E006 协作说明

先读 [TASK.md](TASK.md) 确定本次范围，再按需读目录说明。[实验方案](docs/E006_DYNAMIC_TRAINING_PLAN_ZH.md)定义 E006 的条件、对照、预算和验收。E004 是本系列实验的历史基线，E001 是既有恢复边界实验。

- 默认用简体中文，保留工作区已有改动。提交、推送、发布及删除依具体授权执行。
- v2a 及真实数据包仍位于主集成工作区 `E:/VS project/261023_Yuqing_Resshift_expertiment/DAS-Data`，历史 E004 结果和权重位于 `E:/VS project/261023_Yuqing_Resshift_e004`。原数据、基线产物及旧元数据只读，沿用各自尺度，差值计算前转为 float32 或 float64。P−Y 包含失真、残余噪声和伪影。
- E006 新产物写入 `outputs/experiments/E006/<run_id>/`，记录真实输入、权重、协议和来源哈希。历史对照入口的包路径、基线权重和输出目录按任务显式传入。
- 本机 Python 为 `E:/CondaData/envs_dirs/pytorch/python.exe`。正式尺寸训练和 FP32 验证使用目标服务器，试跑通过后再开正式训练。
- 同一文件同一时间只有一个写入负责人。主 agent 维护 TASK、CHANGELOG 和交接索引。连续两轮同类失败且没有新证据时复核假设和失败类别，保留必要的完整性验证。[协作流程](docs/EXPERIMENT_WORKFLOW.md)
