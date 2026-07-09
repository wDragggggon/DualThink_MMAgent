# Evaluation Agent TODO

## Phase 1：评估原数据格式化器

目标：先不要急着让大模型打分，也不要要求学生输出大量固定标签。第一步先把一次学生运行产生的杂乱材料整理成统一的 `assessment_record.json`，作为后续所有评估器的输入。

## 1. 新增脚本

```text
prompt_loop_engineering/evaluation/build_assessment_record.py
```

建议命令：

```bash
python3 prompt_loop_engineering/evaluation/build_assessment_record.py \
  --run-dir prompt_loop_engineering/experiments/curriculum_default/round_00/train_current/01_LAO_041/run \
  --analysis-dir prompt_loop_engineering/experiments/curriculum_default/round_00/train_current/01_LAO_041/analysis \
  --out prompt_loop_engineering/experiments/curriculum_default/round_00/train_current/01_LAO_041/assessment_record.json
```

## 2. 输入文件

从 `run-dir` 读取：

- `test/test.json`
- `test/data/*.csv`
- `model_response_step_N.txt`
- `solution_step_N.py`
- `solution.py`
- `trace.json`
- `evaluation.json`
- `submission/*.csv`
- `submission/report.md`

从 `analysis-dir` 可选读取：

- `score.json`
- `analysis.json`
- `OPTIMIZATION_REPORT.md`

## 3. 输出结构

`assessment_record.json` 至少包含：

```json
{
  "metadata": {
    "problem_id": "",
    "category_id": "",
    "run_dir": "",
    "analysis_dir": ""
  },
  "task": {
    "required_outputs": [],
    "input_tables": [],
    "input_table_schemas": {}
  },
  "student_trace": {
    "step_count": 0,
    "responses": [],
    "code_steps": [],
    "run_results": [],
    "eval_results": []
  },
  "submission": {
    "files": [],
    "schemas": {},
    "row_counts": {},
    "report_excerpt": ""
  },
  "objective_evaluation": {
    "valid": false,
    "errors": [],
    "metrics": {}
  },
  "code_static_scan": {
    "forbidden_path_hits": [],
    "has_validate_function": false,
    "has_fallback_logic": false,
    "imports": []
  },
  "process_evidence": {
    "raw_reasoning_excerpt": "",
    "mentions_required_outputs": false,
    "mentions_constraints": [],
    "mentions_objective": false,
    "mentions_algorithm_choice": false,
    "mentions_repair_strategy": false
  }
}
```

## 4. 客观抽取规则

优先用程序做这些事：

- 从 `test.json` 读取 required outputs。
- 从 CSV 读取列名、行数、样例。
- 从 `trace.json` 读取每步 returncode、stderr、eval errors。
- 从 `evaluation.json` 读取最终 valid、errors、metrics。
- 从 `solution_step_N.py` 静态扫描 import、路径访问、是否出现 `validate` / `check` / `fallback` 等函数名。
- 从 `submission/*.csv` 读取字段、行数、空表、重复列。

## 5. 轻量语义抽取

第一版可以先不用 LLM，只做关键词/正则级别的 evidence extraction：

- required output / 输出文件 / submission
- constraint / hard constraint / 约束 / feasible / 可行
- objective / optimize / minimize / maximize / 目标
- repair / fix / error / failed / 修复 / 错误
- fallback / default / 保底

等结构跑通后，再替换为大模型抽取器。

## 6. 验收标准

对任意一个已有任务运行目录，脚本应满足：

- 即使缺少某些文件，也能生成 `assessment_record.json`。
- 不读取 `benchmark/private`。
- 输出 JSON 可被后续 evaluator 直接读取。
- 对同一 run 目录重复运行结果稳定。
- 输出中有足够证据支持后续打分。

## 7. 下一步

完成 `assessment_record.json` 后，再写这些子评估器：

1. `execution_evaluator.py`
2. `output_contract_evaluator.py`
3. `constraint_evaluator.py`
4. `metric_evaluator.py`
5. `code_quality_evaluator.py`

这些子评估器先全部基于 `assessment_record.json` 工作，不直接读取分散文件。
