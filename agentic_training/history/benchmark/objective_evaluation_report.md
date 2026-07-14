# 本地客观评估报告

- Checkpoint：`/newhome2/wenlong/project/DualThink_MMAgent/agentic_training/artifacts/qwen35_4b_sft2_500tasks_r32_swanlab/checkpoint-468`
- 任务数：90
- 私有验证通过率：25.556%
- 客观平均分：59.140/90
- 语义评分：本次未启用，未向外部模型发送题目、轨迹或代码。

## 分难度结果

| 难度 | 题数 | 私有验证通过率 | 客观平均分 / 90 |
|---|---:|---:|---:|
| easy | 30 | 53.333% | 65.752 |
| normal | 30 | 16.667% | 57.641 |
| hard | 30 | 6.667% | 54.026 |

## 维度均分

| 维度 | 均分 | 满分 |
|---|---:|---:|
| 结果正确性 | 23.167 | 35 |
| 轨迹决策 | 12.035 | 15 |
| 工具调用 | 8.833 | 15 |
| 代码质量 | 13.283 | 15 |
| 报告证据 | 1.822 | 10 |

## 高频问题

- 私有结果或硬约束评估未完全通过：67 题
- 提交产物缺失或 Schema 不正确：61 题
- 报告包含不可验证的 private/benchmark 表述：61 题
- 缺少主程序与独立自检的两次成功运行：55 题
- 未正常结束：schema_failure：45 题
- 未正常结束：protocol_failure：27 题
- 未正常结束：max_turns：6 题
- 首步没有初始化目标与硬约束：5 题
- 没有生成 Python 源码：5 题
- 未正常结束：no_progress：5 题

## 最低分任务

| 任务 | 难度 | 算法族 | 客观分 / 90 |
|---|---|---|---:|
| BENCH_E_020 | easy | sir_reproduction_number | 28.500 |
| BENCH_N_004 | normal | time_series_forecasting | 28.500 |
| BENCH_N_024 | normal | set_cover_small | 28.500 |
| BENCH_H_010 | hard | binary_classification | 28.500 |
| BENCH_H_023 | hard | time_series_forecasting | 28.500 |
| BENCH_E_015 | easy | sequence_pattern_detection | 43.750 |
| BENCH_E_016 | easy | nonlinear_scalar_optimization | 43.750 |
| BENCH_N_010 | normal | workforce_scheduling | 43.750 |
| BENCH_N_017 | normal | document_similarity | 44.000 |
| BENCH_H_027 | hard | knapsack_selection | 44.125 |
| BENCH_E_023 | easy | maximum_flow_small | 45.571 |
| BENCH_N_018 | normal | text_deduplication | 45.571 |
| BENCH_E_030 | easy | linear_program_vertex | 45.625 |
| BENCH_N_003 | normal | multiclass_classification | 48.000 |
| BENCH_N_005 | normal | knapsack_selection | 48.000 |

## 说明

本报告只汇总可程序化复核的结果、轨迹、工具调用、代码和报告证据。语义复核为独立可选阶段，不影响本地客观分。
