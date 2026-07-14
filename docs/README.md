# Documents

- [`probe_guided_replay_tuning.md`](probe_guided_replay_tuning.md)：PGRT 技术报告，说明如何用低成本 Probe、稀疏 rollout 和有界回放控制训练预算。
- [`adaptive_constraint_distillation.md`](adaptive_constraint_distillation.md)：ACD 技术报告，说明如何通过因果验证、教师纠正和字段级蒸馏内化临时约束。
- `reference/`：早期架构与 TCD 研究草稿，只用于追溯思想来源。
- 当前系统契约、实现状态和实验入口见 [`../agentic_training/README.md`](../agentic_training/README.md)。
- 统一 Agent Runtime、命令沙箱和恢复 CLI 见 [`../agentic_training/harness/README.md`](../agentic_training/harness/README.md)。
- 完整历史数据、训练参数、失败记录和后续安排见 [`../agentic_training/TRAINING_LOG.md`](../agentic_training/TRAINING_LOG.md)。

两份技术报告描述研究方案，不代表相关控制器已经全部实现。动作协议和训练配置应以代码、Schema、当前 README 和训练日志为准；`reference/` 中的旧标签与旧 TCD 格式不是当前事实来源。
