# Prompt Loop Engineering Curriculum Report

生成时间：2026-07-05 01:49:42

## 配置

- seed: 20260702
- max_rounds: 1
- train_size: 1
- heldout_size: 1
- max_new_rules: 3
- train_regression_tolerance: 0.0
- heldout_min_delta: 0.0

## 任务划分

- 默认每个大轮重新随机抽取 train 与 held-out；同一大轮内二者不重叠。
- fixed_split: False

## 大轮结果

### Round 0
- train_tasks: LAO_041
- heldout_tasks: LAO_059
- train_current_avg: 0.0
- train_candidate_avg: 0.0
- heldout_current_avg: None
- heldout_candidate_avg: None
- accepted: False
- stop_reason: no_new_general_rules
- added_rules: none

## 最终状态

- stopped: True
- stop_reason: no_new_general_rules
- final_rule_bank: /newhome2/wenlong/project/DualThink_MMAgent/prompt_loop_engineering/experiments/rename_check/rule_bank_round0.json
