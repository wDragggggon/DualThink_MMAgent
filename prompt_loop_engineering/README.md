# Prompt Loop Engineering 系统

这个目录实现一个“老师-学生”式的本地化 AutoML / 运筹优化 Agent 训练框架。

- 学生：本地 4B 模型，例如 Qwen3.5-4B。
- 老师：Codex / GPT-5.5，负责观察执行轨迹、总结通用技能、维护 prompt 规则库。
- 裁判：benchmark evaluator，只负责打分和暴露错误，不把隐藏答案交给学生。

核心原则：老师只能沉淀通用解题技能，不能把某一道题的字段公式、业务答案、私有 benchmark 信息写进学生 prompt。

如果想按代码结构理解整个系统如何运行，先看 `IMPLEMENTATION_DETAILS.md`；如果想看设计原则和实验协议，看 `SYSTEM_DESIGN.md`；如果想看新版 benchmark 与评估 Agent 的设计，看 `EVALUATION_AGENT_DESIGN.md`。

## 评估 Agent 的新方向

学生模型不应该把主要精力花在输出大量固定标签上。更合理的方式是：学生可以输出自然的解题过程、少量轻量标题和最终代码；评估 Agent 负责从运行轨迹中抽取结构化证据，再做分维度评价。

新版评估系统的第一步不是直接让大模型打分，而是先把原始材料格式化为统一评估记录：

```text
model_response_step_N.txt
solution_step_N.py
trace.json
evaluation.json
submission/*.csv
submission/report.md
test/test.json
test/data/*.csv preview
  -> assessment_record.json
```

然后不同子评估器读取 `assessment_record.json`，分别评价执行、输出契约、硬约束、指标质量、代码质量、解题过程、报告解释、创新性和鲁棒性。

实现建议分 6 步：

1. **评估原数据格式化器**：读取现有 run 目录，抽取题目信息、模型回复、代码、执行结果、evaluator 错误、提交文件摘要，生成 `assessment_record.json`。
2. **客观子评估器**：先实现 execution、output_contract、constraint、metric、code_safety，这些尽量不用大模型。
3. **评分上限与严重错误机制**：加入 cheating、缺核心文件、代码不可运行、严重硬约束失败等 cap。
4. **过程评估器**：由大模型或规则从自由文本中判断题目理解、算法选择、约束记忆、错误诊断、修复是否对症；必须输出证据和扣分理由。
5. **主审复核 Agent**：检查子评估器之间是否矛盾，防止“硬约束失败但总分很高”。
6. **鲁棒性与创新评估**：加入重复运行、输入扰动、baseline 对比和创新奖励。

第一步 TODO：

```text
新增 prompt_loop_engineering/evaluation/build_assessment_record.py

输入：
  --run-dir experiments/<exp>/round_00/<suite>/<task>/run
  --analysis-dir experiments/<exp>/round_00/<suite>/<task>/analysis

输出：
  assessment_record.json

必须包含：
  problem_id/category_id
  required_outputs
  input_tables_schema
  model_responses metadata
  extracted_code metadata
  run_result per step
  evaluation errors/metrics
  submission_files summary
  report summary
  forbidden_path_scan result
```

完成这个 TODO 后，再开始写各个子评估器会顺很多。

## 目录结构

```text
prompt_loop_engineering/
  README.md
  SYSTEM_DESIGN.md
  EVALUATION_AGENT_DESIGN.md
  config/default.json
  prompts/base_student_prompt.md
  prompts/rule_bank.json
  evaluation/TODO.md
  scripts/prompt_loop_analysis.py
  experiments/.gitkeep
```

## 基本用法

对某次学生运行结果进行评分、分析并生成报告：

```bash
python3 prompt_loop_engineering/scripts/prompt_loop_analysis.py analyze \
  --trace runs/qwen_loop_lao001_validation/trace.json \
  --evaluation runs/qwen_loop_lao001_validation/evaluation.json \
  --rule-bank prompt_loop_engineering/prompts/rule_bank.json \
  --out-dir prompt_loop_engineering/experiments/lao001_current
```

生成给学生使用的通用 prompt 规则附录：

```bash
python3 prompt_loop_engineering/scripts/prompt_loop_analysis.py compile-prompt \
  --rule-bank prompt_loop_engineering/prompts/rule_bank.json \
  --out prompt_loop_engineering/experiments/student_prompt_addendum.md
```

用规则库直接运行一轮学生模型：

```bash
env CUDA_VISIBLE_DEVICES=0 \
  PATH=/home/wenlong/miniforge3-clean/envs/swift-vllm/bin:/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH=/home/wenlong/miniforge3-clean/envs/swift-vllm/lib \
  MPLCONFIGDIR=/tmp/matplotlib-swift-vllm \
  /home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python \
  prompt_loop_engineering/scripts/run_student_iteration.py \
  --problem-dir data/local_automl_or_tasks/problems/LAO_001 \
  --work-dir runs/prompt_loop_engineering_student_lao001 \
  --rule-bank prompt_loop_engineering/prompts/rule_bank.json \
  --overwrite
```

## 迭代流程

1. 用当前规则库生成学生 prompt。
2. 运行学生模型，让它生成代码并执行。
3. benchmark evaluator 给出 execution / output / metric / constraint 结果。
4. 老师分析 trace，只提炼通用失败模式和通用修复规则。
5. 通过防作弊过滤后，把规则加入 `rule_bank.json`。
6. 重新运行学生模型，比较综合分数是否提高。

## 有限预算大轮实验

默认协议：

1. 每个大轮随机选 10 道训练题和 10 道 held-out 题；同一大轮内两组题不重叠。
2. Round 0 用当前规则库跑训练题。
3. 老师从训练题失败中新增不超过 3 条通用规则。
4. 用候选规则库重跑同一批训练题。
5. 分别用旧规则库和候选规则库跑 held-out。
6. 如果训练集分数下降，早停并拒绝候选规则。
7. 如果 held-out 没提升，早停并拒绝候选规则。
8. 最多跑 6 个大轮。

先做 dry-run，确认抽题和命令：

```bash
python3 prompt_loop_engineering/scripts/run_curriculum.py \
  --experiment-name curriculum_dry_run \
  --dry-run
```

正式运行：

```bash
python3 prompt_loop_engineering/scripts/run_curriculum.py \
  --experiment-name curriculum_rounds_default
```

如果只想先小规模冒烟：

```bash
python3 prompt_loop_engineering/scripts/run_curriculum.py \
  --experiment-name curriculum_smoke \
  --train-size 2 \
  --heldout-size 2 \
  --max-rounds 1 \
  --max-steps 3
```

如果需要所有大轮使用同一组 train/held-out 做确定性对照，可加 `--fixed-split`。

## 当前实现状态

这里实现了离线分析、规则管理、学生运行器和有限预算大轮编排器。GPU 推理仍复用项目已有的 `data/run_qwen_loop_eval.py` 中的 vLLM 与 evaluator 组件，避免重复维护两套底层 harness。
