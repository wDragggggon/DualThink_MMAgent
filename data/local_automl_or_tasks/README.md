# 本地化 AutoML + 运筹优化 Benchmark

本目录保留 60 道中文合成任务，作为新版 Agentic 训练和评测的初始任务池。每类 12 道：

- `predict_then_optimize`：预测后决策。
- `tabular_ml`：表格机器学习。
- `combinatorial_optimization`：组合优化与运筹优化。
- `routing_network`：图论、网络与路径规划。
- `scheduling_resource`：调度、排程与资源分配。

每道题只有两部分：

```text
problems/LAO_001/
  test/
    test.json       公开题面、目标、约束和交付要求
    data/*.csv      模型可见数据
  benchmark/
    benchmark.json  私有评分配置
    private/*       私有标签或真值
```

运行 Agent 时只能把 `test/` 挂载进任务工作区；`benchmark/` 由独立评估进程读取，不能进入模型输入、summary、obs 或自验证脚本。

总清单见 `MANIFEST.json` 和 `MANIFEST.csv`。数据重建工具位于 `tools/data_generation/`。
