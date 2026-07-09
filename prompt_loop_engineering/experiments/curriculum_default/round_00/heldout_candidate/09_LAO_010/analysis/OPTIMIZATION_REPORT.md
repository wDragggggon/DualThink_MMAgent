# Loop Engineering 优化过程报告

生成时间：2026-07-04 00:06:54

## 本轮结论

- 最终是否通过：False
- 综合分数：34.0 / 100
- 最终错误：missing submission/forecast.csv; missing submission/order_plan.csv

## 分项得分

- execution: 0.0
- output_contract: 9.0
- hard_constraints: 25.0
- metric_quality: 0.0
- iteration_efficiency: 0.0

## 失败模式

- optimization: 代码能运行，但最终提交违反硬约束。
- data_engineering: 特征工程、列名或数据类型处理不稳定。
- execution: 生成代码语法错误或被长输出截断。

## 老师观察

- 本轮共执行 8 个学生修复步骤。
- 最终代码 returncode=1。
- 最终 evaluator 未通过。
- 主要失败模式：代码能运行，但最终提交违反硬约束。、特征工程、列名或数据类型处理不稳定。、生成代码语法错误或被长输出截断。

## 候选通用规则

- 本轮没有新增候选规则，可能是规则库已覆盖这些失败模式。

## 下一轮建议

- 优先启用覆盖输出契约、非空保底、硬约束自检、最小修改反馈的通用规则。
- 保持规则通用，不写入任何当前任务专属字段公式、实体名或隐藏评测信息。
- 比较下一轮综合分数，而不是只看单个预测指标。
