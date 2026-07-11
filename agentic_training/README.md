# Agentic Training

本目录是项目唯一的 Agent 训练主线，覆盖协议定义、harness、SFT 冷启动、Online TCD、Agentic RL 和独立评估。

## 入口

- [TECHNICAL_PLAN.md](TECHNICAL_PLAN.md)：完整技术方案和阶段验收标准。
- [SFT1_DATASET_REPORT.md](SFT1_DATASET_REPORT.md)：首批真实短轨迹的数据分布、质量审计和使用方法。
- [prompts/system_prompt.md](prompts/system_prompt.md)：固定系统协议。
- [schemas/action.schema.json](schemas/action.schema.json)：模型单轮输出协议。
- [schemas/summary.schema.json](schemas/summary.schema.json)：压缩工作记忆。
- [schemas/observation.schema.json](schemas/observation.schema.json)：环境观测。
- [schemas/source_context.schema.json](schemas/source_context.schema.json)：主动读取的源码上下文。
- [schemas/training_sample.schema.json](schemas/training_sample.schema.json)：局部训练样本。
- [harness/README.md](harness/README.md)：执行环境实现边界。
- [evaluation/README.md](evaluation/README.md)：可信评估与奖励边界。

## 当前状态

当前已完成 v1.3 协议、五动作数据生成运行时和首批 SFT-1 数据：60 道任务、60 条完整任务轨迹、720 条真实微轨迹、4,140 条局部样本，其中训练/验证/测试为 3,726 / 207 / 207（90% / 5% / 5%）。模型可见纯题目位于 `data/sft1/problems.jsonl`，evaluator-only 索引位于 `data/sft1/evaluation/`，可训练版本见 `data/sft1/messages/`。
