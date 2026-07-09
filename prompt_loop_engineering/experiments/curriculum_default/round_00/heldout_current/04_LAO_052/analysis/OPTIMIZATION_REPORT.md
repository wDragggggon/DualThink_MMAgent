# Loop Engineering 优化过程报告

生成时间：2026-07-03 22:58:09

## 本轮结论

- 最终是否通过：False
- 综合分数：55.5 / 100
- 最终错误：machine availability violation for ('J04_020', 'O3'); machine availability violation for ('J04_005', 'O2'); machine availability violation for ('J04_005', 'O3'); machine availability violation for ('J04_004', 'O2'); machine availability violation for ('J04_004', 'O3'); machine availability violation for ('J04_004', 'O4'); machine availability violation for ('J04_010', 'O1'); machine availability violation for ('J04_010', 'O2'); machine availability violation for ('J04_010', 'O3'); machine availability violation for ('J04_012', 'O1'); machine availability violation for ('J04_012', 'O2'); machine availability violation for ('J04_012', 'O3'); machine availability violation for ('J04_007', 'O1'); machine availability violation for ('J04_007', 'O2'); machine availability violation for ('J04_007', 'O3'); machine availability violation for ('J04_018', 'O1'); machine availability violation for ('J04_018', 'O2'); machine availability violation for ('J04_006', 'O1'); machine availability violation for ('J04_006', 'O2'); machine availability violation for ('J04_006', 'O3'); machine availability violation for ('J04_006', 'O4'); job sequence violation for J04_001; job sequence violation for J04_002; job sequence violation for J04_003; job sequence violation for J04_004; job sequence violation for J04_005; job sequence violation for J04_006; job sequence violation for J04_007; job sequence violation for J04_009; job sequence violation for J04_010; job sequence violation for J04_011; job sequence violation for J04_012; job sequence violation for J04_013; job sequence violation for J04_014; job sequence violation for J04_015; job sequence violation for J04_017; job sequence violation for J04_019; job sequence violation for J04_020; setup time violations: 36

## 分项得分

- execution: 1.5
- output_contract: 25.0
- hard_constraints: 25.0
- metric_quality: 0.0
- iteration_efficiency: 4.0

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
