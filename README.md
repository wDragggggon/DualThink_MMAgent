# DualThink MMAgent

本项目用于训练一个面向中文数学建模、机器学习和可量化代码任务的 4B Coding Agent。当前训练方法由 **PGRT（Probe-Guided Replay Tuning）** 与 **ACD（Adaptive Constraint Distillation）** 组成：先进行一次协议预热，再用短能力探针、稀疏真实回放、有界重采样和经过验证的教师约束进行低成本能力修正。

## 当前结构

```text
DualThink_MMAgent/
  agentic_training/          PGRT / ACD / Agentic RL 主线
  data/local_automl_or_tasks 60 道公开测试 + 私有 benchmark 基础任务
  tools/data_generation/     基础任务重建工具
  tools/jsonl_viewer/         离线 JSONL 嵌套可视化工具
  docs/reference/            早期研究草稿，仅作参考
```

Agent 每轮接收稳定任务前缀、压缩工作记忆和最新环境观测，并从五个动作中选择一个：

```text
code / read / edit / run / report
```

- `code`：创建不存在的新文件。
- `read`：按需读取与当前错误或决策直接相关的文本文件。
- `edit`：负责已有代码的所有修改，包括完整重写和局部替换。
- `run`：执行数据分析、训练、优化、诊断或自验证代码。
- `report`：在证据充分后生成最终报告并结束轨迹。

完整方法、实现思考、历史实验结论和目录说明见 [agentic_training/README.md](agentic_training/README.md)。

学生 rollout、教师修正版重放和 Benchmark 统一使用 [agentic_training/harness/](agentic_training/harness/README.md) 的 Agent Runtime；旧流水线不再各自实现命令执行、Schema 校验、Memory 或状态机。
