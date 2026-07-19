# DualThink MMAgent

本项目用于训练一个面向中文数学建模、机器学习和可量化 Python 任务的 4B Coding Agent。2026-07-15 起训练路线从 Base 模型重新开始：先完成一次自然语言 Agent 协议预热，再使用 **PGRT（Probe-Guided Replay Tuning）** 根据真实能力缺口分配后续训练数据。

## 当前结构

```text
DualThink_MMAgent/
  agentic_training/          公开题库、协议、Harness、TRACE、PGRT 与训练记录
  data/local_automl_or_tasks 早期 60 道种子任务来源
  tools/problem_expansion/   组合式题库生成、扩展和审计工具
  tools/jsonl_viewer/         离线 JSONL 嵌套可视化工具
  docs/reference/            早期研究草稿，仅作参考
```

Agent 每轮接收自然语言任务、Harness 维护的压缩进度和最新环境反馈，并从四个动作中选择一个：

```text
write / read / run / finish
```

- `write`：创建或完整覆盖一个工作文件。
- `read`：按需读取与当前决策直接相关的文本文件。
- `run`：执行数据分析、训练、优化、诊断或自验证代码。
- `finish`：在公开产物检查通过后生成最终报告并结束轨迹。

完整方法、实现思考、历史实验结论和目录说明见 [agentic_training/README.md](agentic_training/README.md)。

所有 rollout 统一使用 [agentic_training/harness/](agentic_training/harness/README.md) 的 Agent Runtime；轨迹评估和 PGRT 回放信号统一使用 [TRACE](agentic_training/evaluation/README.md)。旧训练数据、checkpoint 和分散执行器已退出当前路线。

PGRT 的五折控制面位于 [agentic_training/pgrt/](agentic_training/pgrt/README.md)：450 个 Adaptive Probe 实例分为 5 折，每折根据 TRACE 的真实错误生成短训练块，并用原错误复测和 16 题 Regression Guard 决定是否接受 checkpoint。默认配置关闭正式训练，可先完整灰度数据与状态流程。
