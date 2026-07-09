# 本地化 AutoML + 运筹优化 Agent 训练题集

本目录包含 60 道中文数学建模/机器学习题。数据为合成数据，但字段结构、噪声、缺失值和约束设计尽量贴近真实表格建模与运筹优化流程。

每道题的推荐盲测入口：

- `test/test.json`：给模型看的公开题面，不包含推荐方法和隐藏标签。
- `test/data/*.csv`：给模型看的公开数据。
- `benchmark/benchmark.json`：给测评器使用的评分配置。
- `benchmark/private/*`：隐藏标签或隐藏真实需求，仅用于测评。

旧版生成文件仍保留：

- `problem.json`：教学/生成用题面，包含更多提示，不建议直接用于能力测试。
- `data/*.csv`：原始生成数据。

类别分布：

- `predict_then_optimize`：预测后决策类，12 道。
- `tabular_ml`：表格机器学习类，12 道。
- `combinatorial_optimization`：组合优化 / 运筹优化，12 道。
- `routing_network`：图论 / 网络 / 路径规划类，12 道。
- `scheduling_resource`：调度 / 排程 / 资源分配类，12 道。

推荐测评流程：

1. 只把某道题的 `test/` 目录暴露给模型。
2. 要求模型在 `submission/` 中生成 `test.json` 指定的结果文件。
3. 测评器读取 `benchmark/benchmark.json` 和 `benchmark/private/*`。
4. 校验格式、约束、预测指标和优化目标。

旧版总清单见 `TASK_MANIFEST.json` 和 `TASK_MANIFEST.csv`。
## 盲测结构

每道题现在同时包含两套文件：

- `test/`：给模型看的公开题面和公开数据，不包含推荐方法和隐藏标签。
- `benchmark/`：给测评器使用的私有评分配置、隐藏标签或隐藏真实需求。

模型测试时建议只暴露 `test/test.json` 和 `test/data/*.csv`。`problem.json` 是旧版教学/生成用题面，包含更多提示，不建议直接用于能力测试。

典型结构：

```text
problems/LAO_001/
  test/
    test.json
    data/*.csv
  benchmark/
    benchmark.json
    private/*
  problem.json
  data/*.csv
```

总清单见 `TEST_BENCHMARK_MANIFEST.json`。
