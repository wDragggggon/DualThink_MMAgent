# Documents

- [`probe_guided_replay_tuning.md`](probe_guided_replay_tuning.md)：当前 PGRT 技术方案，已同步自然语言输入、四动作协议和新 Harness 边界。
- [`tiered_policy_optimization.md`](tiered_policy_optimization.md)：TierPO 层级条件策略优化方案，使用动态能力层、基础/拔高双标尺和同层 Advantage 实现因材施教式 Agentic RL。
- [`adaptive_constraint_distillation.md`](adaptive_constraint_distillation.md)：早期 ACD 研究方案，保留作后续约束蒸馏参考，不代表当前训练入口。
- `reference/`：早期架构与 TCD 研究草稿，只用于追溯思想来源。
- 当前系统契约、实现状态和实验入口见 [`../agentic_training/README.md`](../agentic_training/README.md)。
- 统一 Agent Runtime、命令沙箱和恢复 CLI 见 [`../agentic_training/harness/README.md`](../agentic_training/harness/README.md)。
- 从零重启后的训练记录和后续安排见 [`../agentic_training/TRAINING_LOG.md`](../agentic_training/TRAINING_LOG.md)。

动作协议和训练配置以代码、Schema、当前 README 和训练日志为准；`adaptive_constraint_distillation.md` 与 `reference/` 中的旧格式不是当前事实来源。
