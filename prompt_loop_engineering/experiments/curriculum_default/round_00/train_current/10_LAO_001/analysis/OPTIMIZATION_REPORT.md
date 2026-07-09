# Loop Engineering 优化过程报告

生成时间：2026-07-03 21:58:13

## 本轮结论

- 最终是否通过：False
- 综合分数：42.75 / 100
- 最终错误：missing submission/order_plan.csv

## 分项得分

- execution: 0.75
- output_contract: 17.0
- hard_constraints: 25.0
- metric_quality: 0.0
- iteration_efficiency: 0.0

## 失败模式

- optimization: 代码能运行，但最终提交违反硬约束。

## 老师观察

- 本轮共执行 8 个学生修复步骤。
- 最终代码 returncode=1。
- 最终 evaluator 未通过。
- 主要失败模式：代码能运行，但最终提交违反硬约束。

## 候选通用规则

- `auto_hard_constraint_violation` [通过防作弊检查]：提交前必须运行通用可行性校验；若硬约束失败，应自动缩减或保守化决策变量，直到硬约束满足，再写出提交文件。
  通用性说明：硬约束失败通常使优化结果不可用。

## 下一轮建议

- 优先启用覆盖输出契约、非空保底、硬约束自检、最小修改反馈的通用规则。
- 保持规则通用，不写入任何当前任务专属字段公式、实体名或隐藏评测信息。
- 比较下一轮综合分数，而不是只看单个预测指标。
