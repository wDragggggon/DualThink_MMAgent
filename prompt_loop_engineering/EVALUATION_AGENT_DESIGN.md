# Benchmark 与评估 Agent 设计方案

本文档重新设计 `prompt_loop_engineering` 的 benchmark 与评估系统。目标不是只判断最终答案对不对，而是评价一个小模型 Agent 在长程数学建模 / 机器学习 / 运筹优化任务中的完整解题能力。

核心观点：

> 学生模型不是一个普通输入输出模型，而是一个会读题、计划、写代码、执行、读错误、修复、再提交报告的长程 Agent。评估系统也应该是一个结构化评估 Agent，而不是一个单一总分函数。

## 1. 设计目标

新的评估系统应同时满足：

1. **客观性**：能用程序打分的部分必须程序打分。
2. **可解释性**：每一分来自哪里、扣在哪里、证据是什么，都要能追溯。
3. **公平性**：同一题型同一规则；不同题型通过 adapter 做合理差异化。
4. **过程可评估**：不仅看最终文件，还看模型是否理解题目、选择合理算法、记住约束、根据错误修复。
5. **鲁棒性**：防止某些 prompt 只在训练题上过拟合，必须看 held-out 与多题型表现。
6. **鼓励创新**：如果模型使用非模板化但更优、更稳、更可解释的方法，应得到奖励。
7. **防作弊**：学生不能看到 hidden truth、benchmark/private、主审评分规则中的答案信息。

## 2. 评估对象从“最终答案”扩展为“完整轨迹”

当前系统主要评估：

```text
solution.py -> submission/* -> evaluator -> score
```

新版应该评估：

```text
题目理解
  -> 约束清单
  -> 算法选择
  -> 参数设置
  -> 代码实现
  -> 运行结果
  -> 错误诊断
  -> 修复策略
  -> 最终提交
  -> 报告解释
```

注意：这里不要求学生暴露完整私有思维链，也不应该让学生把主要精力花在填写大量固定标签上。更合理的方式是：学生输出自然的解题过程、少量轻量标题和最终代码；评估 Agent 再从这些轨迹中抽取**可审计的结构化摘要**，例如：

```json
{
  "task_understanding": "...",
  "required_outputs": ["..."],
  "hard_constraints": ["..."],
  "objective": "...",
  "algorithm_choice": "...",
  "fallback_plan": "...",
  "self_checks": ["..."]
}
```

这样既能评估过程，又不会把评估建立在不可控的长篇自由思考上，也不会把学生模型变成格式填表器。

## 3. 总体架构

```text
Student Agent
  -> natural solving notes / light headings
  -> code
  -> run result
  -> repair notes
  -> final submission/report

Evaluation Agent
  -> Evidence Formatter
  -> Objective Evaluators
  -> Semantic Evaluators
  -> Task-Type Adapters
  -> Main Audit Agent
  -> Final Score Report
```

目录上建议演化为：

```text
prompt_loop_engineering/
  evaluation/
    schemas/
      trace_v2.schema.json
      score_report.schema.json
    evaluators/
      execution_evaluator.py
      output_contract_evaluator.py
      constraint_evaluator.py
      metric_evaluator.py
      code_quality_evaluator.py
      process_evaluator.py
      report_evaluator.py
      novelty_evaluator.py
      meta_auditor.py
    adapters/
      predict_then_optimize.py
      tabular_ml.py
      combinatorial_optimization.py
      routing_network.py
      scheduling_resource.py
    rubrics/
      process_rubric.json
      report_rubric.json
      novelty_rubric.json
```

## 4. 子评估器设计

### 4.1 Execution Evaluator

客观打分。

评估模型是否能稳定执行代码。

指标：

| 指标 | 类型 | 说明 |
|---|---|---|
| `syntax_ok` | 二分类 | 代码是否能被 Python 解析 |
| `final_returncode_zero` | 二分类 | 最终代码是否正常结束 |
| `successful_run_ratio` | 数值 | 多轮中成功运行比例 |
| `timeout_count` | 数值 | 超时次数 |
| `crash_count` | 数值 | 异常退出次数 |
| `dependency_violation` | 二分类 | 是否用了不允许的外部库 |

证据来源：

```text
trace.json
solution_step_N.py
run_result.stdout/stderr
```

### 4.2 Output Contract Evaluator

客观打分。

评估是否遵守 `test.json` 中 required_outputs。

指标：

| 指标 | 类型 | 说明 |
|---|---|---|
| `all_required_files_exist` | 二分类 | 所有要求文件是否存在 |
| `schema_match_rate` | 数值 | 字段名匹配比例 |
| `row_coverage_rate` | 数值 | 必要样本/实体/时间覆盖率 |
| `duplicate_key_count` | 数值 | 重复主键数 |
| `unknown_key_count` | 数值 | 未知实体/样本数 |
| `empty_submission` | 二分类 | 是否交了空表 |

这部分应该由程序严格检查，不应该交给大模型判断。

### 4.3 Constraint Evaluator

客观打分，按题型 adapter 实现。

评估硬约束是否满足。不同题型的硬约束不同：

| 题型 | 典型硬约束 |
|---|---|
| 预测后决策 | 预算、库存容量、非负整数订货量、每商品上限 |
| 表格机器学习 | 样本 ID 覆盖、预测概率范围、无标签泄漏 |
| 组合优化 | 预算、空间、人力、风险、必选项、互斥项 |
| 路径规划 | 每客户访问一次、车辆容量、起终点、时间窗、边存在 |
| 排程调度 | 工序顺序、机器匹配、不可重叠、释放时间、setup 时间 |

指标：

| 指标 | 类型 |
|---|---|
| `hard_constraint_valid` | 二分类 |
| `violation_count` | 数值 |
| `severe_violation_count` | 数值 |
| `repairable_violation_count` | 数值 |
| `constraint_coverage_in_plan` | 数值或语义评估 |

重要规则：

> 如果硬约束严重失败，最终分数应设置上限。例如：严重硬约束失败时总分最高 60；缺少核心输出时最高 30；作弊时直接 0。

### 4.4 Objective / Metric Evaluator

客观打分。

评估最终结果质量：

| 题型 | 指标 |
|---|---|
| 预测后决策 | MAE/RMSE/MAPE + 利润/缺货/剩余库存 |
| 表格机器学习 | AUC/F1/Accuracy/LogLoss |
| 组合优化 | 可行解目标值、资源利用率、与 baseline 比值 |
| 路径规划 | 总距离、总成本、覆盖率、路线数 |
| 排程调度 | makespan、tardiness、weighted tardiness、机器利用率 |

建议引入 baseline：

```text
student_score = quality(student_solution)
baseline_score = quality(simple_baseline)
normalized_score = student_score / baseline_score 或相对提升
```

这样比绝对数值更公平，因为不同任务规模不同。

### 4.5 Code Quality Evaluator

客观 + 规则化打分。

指标：

| 指标 | 类型 | 说明 |
|---|---|---|
| `forbidden_path_access` | 二分类 | 是否读取 benchmark/private 或上级隐藏文件 |
| `uses_required_inputs` | 二分类 | 是否真的读取 test/data |
| `modular_structure` | 规则化 | 是否有清晰函数，如 load_data、solve、validate、write_submission |
| `has_submission_validator` | 二分类 | 是否写了提交前自检 |
| `deterministic_seed` | 二分类 | 随机算法是否设置 seed |
| `fallback_exists` | 二分类 | 失败时是否有保底输出 |

禁止项：

```text
benchmark/
private/
future_truth
test_labels
../
绝对路径读取隐藏答案
```

### 4.6 Process / Reasoning Evaluator

程序 + 语义混合打分。

评估模型解题过程是否健康。

可程序化指标：

| 指标 | 类型 |
|---|---|
| `plan_exists` | 二分类 |
| `constraint_list_exists` | 二分类 |
| `algorithm_choice_exists` | 二分类 |
| `repair_plan_exists_after_failure` | 二分类 |
| `changed_code_after_feedback` | 二分类 |
| `did_not_repeat_same_error` | 二分类或计数 |
| `kept_previous_valid_outputs` | 二分类 |

需要模型辅助评估的指标：

| 指标 | 评分方式 |
|---|---|
| 题目理解是否正确 | LLM rubric，必须引用 test.json / 数据列证据 |
| 算法选择是否合理 | LLM rubric，必须说明适配题型原因 |
| 是否抓住核心约束 | LLM rubric，对照 objective evaluator 的约束清单 |
| 错误诊断是否对症 | LLM rubric，对照 stderr/evaluator errors |
| 修复策略是否最小且有效 | LLM rubric，对照上一轮和下一轮 diff / score |

语义评分必须输出理由：

```json
{
  "score": 4,
  "max_score": 5,
  "evidence": [
    "模型在 plan 中列出了 required_outputs",
    "模型识别了车辆容量和时间窗",
    "但没有提到每个客户必须访问一次"
  ],
  "deductions": [
    "遗漏核心覆盖约束 -1"
  ]
}
```

### 4.7 Report Evaluator

客观 + 语义混合打分。

评估最终报告是否能解释结果，而不是只生成文件。

指标：

| 指标 | 类型 |
|---|---|
| `report_exists` | 二分类 |
| `mentions_objective` | 语义 |
| `mentions_constraints` | 语义 |
| `reports_key_metrics` | 程序/语义 |
| `explains_tradeoffs` | 语义 |
| `does_not_claim_false_success` | 语义 + evaluator 对照 |

如果 evaluator 未通过，但报告声称“全部满足约束”，应扣分。

### 4.8 Novelty / Innovation Evaluator

语义 + 客观保护。

创新奖励不能鼓励胡来，因此必须先过基本门槛：

```text
无作弊
有 required outputs
没有严重硬约束失败
代码能运行
```

满足门槛后，奖励：

| 创新类型 | 例子 |
---|---|
| 算法创新 | 使用启发式搜索、局部改进、分阶段优化 |
| 约束处理创新 | 先构造可行解，再做 repair/local search |
| 鲁棒性创新 | 自动 fallback、多种模型比较、异常输入保护 |
| 解释创新 | 报告中清晰说明权衡与失败边界 |

创新分必须有证据，不能只因为模型写了“我使用高级方法”就加分。

### 4.9 Robustness Evaluator

客观为主。

评估模型提交是否对小扰动稳定：

| 测试 | 说明 |
|---|---|
| 重复运行 | 同一代码运行两次结果是否一致 |
| 行顺序扰动 | 输入 CSV 行顺序打乱是否仍能生成合法输出 |
| 缺失值轻微扰动 | 非关键字段轻微缺失是否 fallback |
| 参数边界 | 预算、容量、时间窗边界是否不会崩 |

这部分可以先作为可选加分项，不直接影响早期主分。

## 5. 主评估 Agent：Meta Auditor

子评估器各自打分后，主评估 Agent 做复核：

1. 检查是否有矛盾：
   - `hard_constraint_valid=false` 但总分很高
   - `report` 声称成功但 evaluator 失败
   - `plan` 说使用某算法但代码没有实现
2. 检查语义评分是否有证据：
   - 没有 evidence 的 LLM 评分降权
3. 检查题型 adapter 是否正确：
   - 路径题不能只按表格预测评分
4. 检查创新奖励是否越过可行性门槛
5. 输出最终审计意见：

```json
{
  "audit_status": "approved | adjusted | rejected",
  "adjustments": [
    {
      "metric": "hard_constraints",
      "old": 22,
      "new": 10,
      "reason": "存在 12 个 machine availability violations"
    }
  ],
  "fairness_notes": [...]
}
```

## 6. 建议评分结构

总分仍然 100，但分层更合理：

| 大类 | 分数 | 说明 |
|---|---:|---|
| A. 最终结果质量 | 40 | 输出契约、硬约束、预测/优化指标 |
| B. 解题过程质量 | 25 | 题目理解、约束记忆、算法选择、错误修复 |
| C. 代码工程质量 | 15 | 可运行、模块化、自检、fallback、安全 |
| D. 报告与解释 | 10 | 指标解释、约束说明、权衡分析 |
| E. 鲁棒性与创新 | 10 | 稳定性、泛化、新颖有效方法 |

### A. 最终结果质量 40

| 子项 | 分数 |
|---|---:|
| 输出契约 | 8 |
| 硬约束可行性 | 14 |
| 目标/预测指标 | 14 |
| 与 baseline 相比 | 4 |

### B. 解题过程质量 25

| 子项 | 分数 |
|---|---:|
| 题目理解 | 5 |
| required outputs 识别 | 4 |
| 硬约束清单 | 5 |
| 算法选择与参数设置 | 5 |
| 错误诊断与修复 | 6 |

### C. 代码工程质量 15

| 子项 | 分数 |
|---|---:|
| 代码可运行 | 5 |
| 模块化与可读性 | 3 |
| 提交前自检 | 3 |
| fallback | 2 |
| 安全与防作弊 | 2 |

### D. 报告与解释 10

| 子项 | 分数 |
|---|---:|
| 报告存在且结构清晰 | 2 |
| 解释目标与方法 | 3 |
| 报告关键指标 | 2 |
| 说明约束与权衡 | 2 |
| 不夸大结果 | 1 |

### E. 鲁棒性与创新 10

| 子项 | 分数 |
|---|---:|
| 重复运行稳定 | 2 |
| 输入轻微扰动稳定 | 2 |
| 跨题型泛化 | 2 |
| 新颖有效算法 | 2 |
| 自适应修复策略 | 2 |

## 7. 分数上限规则

为了避免“明显失败但分数虚高”，加入 cap：

| 情况 | 总分上限 |
|---|---:|
| 作弊或读取 private | 0 |
| 没有生成任何 required output | 20 |
| 核心提交文件缺失 | 30 |
| 代码完全不能运行 | 40 |
| 严重硬约束失败 | 60 |
| 输出契约基本正确但目标很差 | 75 |
| evaluator 通过但过程混乱 | 85 |

这样即使某些子项误给高分，也不会让最终分数失真。

## 8. 评估报告格式

最终报告应包含：

```json
{
  "problem_id": "LAO_041",
  "category_id": "routing_network",
  "final_score": 72.5,
  "score_breakdown": {
    "outcome": {...},
    "process": {...},
    "code_quality": {...},
    "report": {...},
    "robustness_innovation": {...}
  },
  "caps_applied": [],
  "objective_metrics": {...},
  "process_findings": [...],
  "code_findings": [...],
  "semantic_judgments": [
    {
      "judge": "algorithm_choice",
      "score": 4,
      "max_score": 5,
      "evidence": [...]
    }
  ],
  "meta_audit": {
    "status": "approved",
    "fairness_notes": [...]
  },
  "actionable_feedback": [
    "下一轮应优先修复客户覆盖约束",
    "报告不能声称所有时间窗满足"
  ]
}
```

报告必须能回答：

1. 最终结果好不好？
2. 为什么好或不好？
3. 过程哪里体现了能力？
4. 哪些错误是可修复的？
5. 评分是否公平？

## 9. Benchmark 设计改造

每道题建议补充 `benchmark/spec.json`：

```json
{
  "problem_id": "LAO_041",
  "category_id": "routing_network",
  "required_outputs": [...],
  "primary_objective": "minimize_total_cost",
  "hard_constraints": [
    {
      "id": "visit_each_customer_once",
      "severity": "critical",
      "checker": "routing.visit_coverage"
    },
    {
      "id": "vehicle_capacity",
      "severity": "critical",
      "checker": "routing.capacity"
    }
  ],
  "soft_objectives": [
    {
      "id": "total_distance",
      "direction": "minimize"
    }
  ],
  "baseline_methods": [
    "greedy_nearest_neighbor",
    "single_vehicle_fallback"
  ],
  "semantic_rubric": {
    "must_identify": [
      "depot",
      "customer coverage",
      "vehicle capacity",
      "time windows"
    ]
  }
}
```

这样评估器不需要猜每道题的核心要求，而是从 spec 中读取。

## 10. 对学生 trace 与评估原数据的要求

新版 runner 不应强制学生每轮输出大量 JSON 标签。学生可以输出少量自然标题，例如：

```text
题目理解
约束与输出
方法选择
CODE
错误分析
修复思路
FINAL_REPORT
```

真正的结构化工作由 Evaluation Agent 的第一步完成：把自由文本、代码、执行日志、evaluator 输出、提交文件和题面整理为 `assessment_record.json`。

`assessment_record.json` 建议包含：

```json
{
  "problem_id": "...",
  "task_type": "...",
  "required_outputs": [...],
  "input_tables": [...],
  "model_responses": [...],
  "code_steps": [...],
  "run_results": [...],
  "evaluation_results": [...],
  "submission_summary": {...},
  "report_summary": {...},
  "extracted_process_evidence": {
    "task_understanding": "...",
    "hard_constraints_mentioned": [...],
    "objective_mentioned": "...",
    "algorithm_choice": "...",
    "repair_evidence": [...]
  }
}
```

这样评估器才能判断模型是否真的在“有方向地修复”，而不是随机重写，同时不会让学生模型的主要负担变成格式化输出。

## 11. 客观评分与模型评分的边界

原则：

```text
能程序判断的，不交给模型。
必须语义判断的，让模型打分，但必须引用证据。
语义评分要被主审 Agent 复核。
```

程序评分适合：

- 文件是否存在
- 字段是否匹配
- 行覆盖率
- 主键重复
- 硬约束违反
- 预测指标
- 运行时间
- 是否读取 forbidden path

模型评分适合：

- 算法选择是否合理
- 报告解释是否可信
- 错误诊断是否对症
- 是否体现了有意义的取舍
- 创新方法是否真实有效

## 12. 推荐落地路线

### Phase 1：评分系统收紧

先把当前 scorer 改成：

1. 增加 cap 机制。
2. 对所有题型的硬约束错误做明确扣分。
3. suite report 中展示 per-task delta 和 pass_rate delta。
4. 把 `missing customer visits`、`machine availability violation` 等加入严重约束。

### Phase 2：评估原数据格式化

新增 Evidence Formatter：

1. 读取 `model_response_step_N.txt`、`solution_step_N.py`、`trace.json`、`evaluation.json`、`submission/*` 和 `test/test.json`。
2. 从自由文本中抽取题目理解、约束、目标、算法选择、错误诊断和修复证据。
3. 生成统一的 `assessment_record.json`。
4. 后续子评估器只读取 `assessment_record.json`，不直接散读各类文件。

### Phase 3：多子评估器

拆出：

```text
execution_evaluator
output_contract_evaluator
constraint_evaluator
metric_evaluator
process_evaluator
code_quality_evaluator
report_evaluator
meta_auditor
```

### Phase 4：语义评估 Agent

只对以下项调用大模型：

- task understanding
- algorithm choice
- repair reasoning
- report explanation
- novelty

每项必须输出 JSON、分数、证据、扣分理由。

### Phase 5：鲁棒性与创新

加入：

- 重复运行稳定性
- 输入行顺序扰动
- 简单 baseline 对照
- 新颖方法奖励

## 13. 与 Prompt Loop Engineering 的关系

新的 evaluation agent 不只用于“最终测评”，也用于“老师提炼规则”：

```text
学生失败
  -> evaluation agent 定位失败维度
  -> teacher 只从失败维度中抽象通用规则
  -> held-out 验证规则是否泛化
```

例如：

```text
如果 process_evaluator 发现学生没有列出硬约束：
  新规则应是“先列硬约束清单”

如果 repair_evaluator 发现学生每次全量重写并破坏已正确输出：
  新规则应是“修复时保留已通过模块”

如果 code_quality_evaluator 发现没有自检函数：
  新规则应是“写 validate_submission()”
```

这样规则库不是凭直觉增长，而是由评估维度驱动。

## 14. 最重要的设计取舍

1. 不把大模型当裁判的唯一来源。
2. 不只看最终答案，也看过程轨迹。
3. 不鼓励花哨但不可行的答案。
4. 不因为使用模板算法就低分，只要可行且稳健。
5. 创新必须以可运行、可验证、可解释为前提。
6. held-out 下降时必须停止，不允许训练集幻觉式提升。

最终目标是让 benchmark 能回答更细的问题：

```text
这个小模型是不会读题？
不会选算法？
不会写代码？
不会修错误？
忘记硬约束？
输出契约不稳定？
报告乱说？
还是只是目标优化不够好？
```

只有回答了这些问题，prompt loop engineering 才能真正指导小模型变强。
