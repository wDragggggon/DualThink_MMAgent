# GPT-5.6 Luna 教师修正报告

## 执行概况

- 监控开始：2026-07-12T15:29:25+08:00
- 教师阶段结束：2026-07-12T20:44:41+08:00
- 公开题目总数：500
- 已审校：500
- 生成可重放轨迹：492
- 最终质量门禁通过：374
- 学生原始完成：19
- 经教师修正后新增通过：356
- 已重放轨迹通过率：76.02%

教师只接收公开题目、学生动作和真实环境观测；verifier、隐藏答案和 benchmark 未发送给外部模型。所有教师动作均在本地干净工作区重放，报告中的通过结果来自本地质量门禁。

## 修正行为

- 新增 `read/edit/run` 修复闭环：15
- 补全最终 `report`：356
- 平均成功 run 增量：1.45
- 平均轨迹步数变化：-1.61

| Action | 学生优选轨迹 | 教师通过轨迹 |
|---|---:|---:|
| code | 1122 | 1050 |
| edit | 830 | 195 |
| read | 1118 | 195 |
| report | 20 | 374 |
| run | 1754 | 1259 |

## 调用与格式稳定性

- 教师总尝试：1023
- 教师调用错误：82
- Schema 错误：68
- 本地重放尝试：873

- `json_parse`：80
- `other`：2

## 任务族结果

| 任务族 | 已审校 | 已重放 | 通过 |
|---|---:|---:|---:|
| assignment_matching | 10 | 10 | 8 |
| bayes_diagnostic | 10 | 10 | 10 |
| bin_packing_ffd | 10 | 10 | 4 |
| binary_classification | 10 | 10 | 10 |
| bisection_root | 10 | 10 | 9 |
| coin_change_dynamic_programming | 10 | 10 | 10 |
| cycle_graph_coloring | 10 | 10 | 10 |
| dc_circuit_analysis | 10 | 10 | 6 |
| document_similarity | 10 | 10 | 10 |
| facility_location | 10 | 9 | 6 |
| finite_difference_derivative | 10 | 10 | 9 |
| forecast_inventory | 10 | 10 | 9 |
| heat_conduction | 10 | 10 | 9 |
| jobshop_scheduling | 10 | 10 | 9 |
| keyword_frequency | 10 | 10 | 2 |
| knapsack_selection | 10 | 10 | 7 |
| linear_program_vertex | 10 | 10 | 1 |
| linear_system_solving | 10 | 9 | 9 |
| logistic_population | 10 | 10 | 9 |
| markov_stationary | 10 | 10 | 8 |
| maximum_flow_small | 10 | 10 | 5 |
| minimum_spanning_tree | 10 | 10 | 9 |
| multiclass_classification | 10 | 10 | 10 |
| nearest_centroid_clustering | 10 | 10 | 7 |
| nonlinear_scalar_optimization | 10 | 10 | 10 |
| numerical_integration | 10 | 10 | 8 |
| outlier_zscore | 10 | 10 | 10 |
| pca_variance | 10 | 10 | 8 |
| polynomial_evaluation | 10 | 10 | 10 |
| probability_expectation | 10 | 10 | 9 |
| production_planning | 10 | 10 | 9 |
| projectile_motion | 10 | 10 | 6 |
| queueing_mm1 | 10 | 9 | 7 |
| robust_scenario_optimization | 10 | 9 | 7 |
| sentiment_lexicon | 10 | 10 | 0 |
| sequence_pattern_detection | 10 | 10 | 9 |
| set_cover_small | 10 | 10 | 8 |
| shortest_path_network | 10 | 9 | 1 |
| signal_moving_average | 10 | 10 | 7 |
| sir_reproduction_number | 10 | 10 | 8 |
| tabular_regression | 10 | 10 | 10 |
| text_deduplication | 10 | 10 | 10 |
| text_topic_classification | 10 | 10 | 5 |
| time_series_forecasting | 10 | 10 | 10 |
| transportation_flow | 10 | 10 | 9 |
| traveling_salesman_exact | 10 | 10 | 6 |
| two_asset_portfolio | 10 | 10 | 8 |
| vehicle_routing | 10 | 8 | 1 |
| workforce_scheduling | 10 | 10 | 5 |
| zero_sum_game_2x2 | 10 | 9 | 7 |

## 结论

Luna 的价值以“原始未完成轨迹被修正并通过本地门禁”的数量衡量，而不是以教师文本自评衡量。只有结构合法、真实执行成功、输出齐全、硬约束与隔离 verifier 均通过的轨迹才进入后续 SFT 数据构建。
