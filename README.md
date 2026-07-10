# DualThink MMAgent

本项目用于训练一个面向中文表格机器学习与运筹优化任务的 4B Coding Agent。当前主线采用外部 harness 驱动的长程状态循环，而不是旧的标签式一次性代码生成或 RuleBank prompt 优化。

## 当前结构

```text
DualThink_MMAgent/
  agentic_training/          新版 Agentic SFT / Online TCD / RL 主线
  data/local_automl_or_tasks 60 道公开测试 + 私有 benchmark 基础任务
  tools/data_generation/    基础任务重建工具
  tools/jsonl_viewer/        离线 JSONL 嵌套可视化工具
  docs/reference/           早期研究草稿，仅作参考
```

新版 Agent 每轮只接收稳定任务前缀、压缩工作记忆和最新环境观测，并从四个动作中选择一个：

```text
code / edit / run / report
```

- `code`：创建不存在的新文件。
- `edit`：负责已有代码的所有修改，包括完整重写和局部替换。
- `run`：执行数据分析、训练、优化、诊断或自验证代码。
- `report`：在证据充分后生成最终报告并结束轨迹。

完整方案见 [agentic_training/TECHNICAL_PLAN.md](agentic_training/TECHNICAL_PLAN.md)。
