# Loop Engineering Curriculum Report

生成时间：2026-07-04 00:11:39

## 配置

- seed: 20260702
- max_rounds: 6
- train_size: 10
- heldout_size: 10
- max_new_rules: 3
- train_regression_tolerance: 0.0
- heldout_min_delta: 0.0

## 任务划分

- 默认每个大轮重新随机抽取 train 与 held-out；同一大轮内二者不重叠。
- fixed_split: False

## 大轮结果

### Round 0
- train_tasks: LAO_041, LAO_059, LAO_050, LAO_039, LAO_029, LAO_055, LAO_049, LAO_016, LAO_030, LAO_001
- heldout_tasks: LAO_027, LAO_028, LAO_006, LAO_052, LAO_042, LAO_058, LAO_045, LAO_018, LAO_010, LAO_043
- train_current_avg: 54.589
- train_candidate_avg: 60.214
- heldout_current_avg: 65.781
- heldout_candidate_avg: 61.092
- accepted: False
- stop_reason: heldout_score_did_not_improve
- added_rules: auto_hard_constraint_violation, auto_syntax_or_truncation, auto_feature_mismatch

## 最终状态

- stopped: True
- stop_reason: heldout_score_did_not_improve
- final_rule_bank: /newhome2/wenlong/project/DualThink_MMAgent/loop_engineering/experiments/curriculum_default/rule_bank_round0.json
