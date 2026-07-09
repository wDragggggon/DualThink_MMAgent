# Prompt Loop Engineering 代码结构与运行细节

这份文档解释当前 `prompt_loop_engineering/` 是如何从代码层面运行的。它不是概念介绍，而是帮助你在项目里定位：入口在哪里、每个脚本做什么、一次实验会生成哪些文件、如何判断运行到了哪一步。

## 1. 总体结构

```text
prompt_loop_engineering/
  README.md                         # 快速用法
  SYSTEM_DESIGN.md                  # 系统设计、角色、评分、防作弊原则
  IMPLEMENTATION_DETAILS.md         # 本文档：代码级运行说明
  prompts/
    base_student_prompt.md          # 学生模型的基础通用 prompt
    rule_bank.json                  # 当前通用规则库
  scripts/
    run_curriculum.py               # 大轮实验入口：抽题、跑 train/held-out、早停
    run_student_iteration.py        # 单题学生循环：prompt -> 生成代码 -> 执行 -> 反馈
    prompt_loop_analysis.py             # 老师分析器：评分、失败模式、候选规则、报告
  experiments/
    <experiment_name>/              # 每次实验的全部产物
```

外部依赖的核心文件：

```text
data/local_automl_or_tasks/
  TASK_MANIFEST.json                # 任务总清单
  problems/LAO_xxx/
    test/test.json                  # 学生可见题面
    test/data/*.csv                 # 学生可见公开数据
    benchmark/benchmark.json        # evaluator 需要的评测配置
    benchmark/private/*             # 学生不可见，evaluator 可见

data/run_qwen_loop_eval.py          # 底层 vLLM 调用、代码执行、五类 evaluator
```

## 2. 三个核心角色对应哪些代码

| 角色 | 代码位置 | 主要职责 |
|---|---|---|
| 学生 Student | `run_student_iteration.py` + Qwen 4B | 看 `test/`，生成 Python 解题代码，接收错误反馈后自修复 |
| 老师 Teacher | `prompt_loop_analysis.py` | 看 trace/evaluation，总结失败模式，提出通用规则 |
| 裁判 Evaluator | `data/run_qwen_loop_eval.py` | 检查输出文件、约束、预测/优化指标，不参与 prompt 生成 |
| 课程调度器 Curriculum | `run_curriculum.py` | 抽题、跑多题、多轮、比较 train/held-out、早停 |

一个关键原则是：学生只看公开 `test/`；老师可以看 evaluator 的错误和指标；私有答案只被 evaluator 用来算分，不进入学生 prompt。

## 3. 从命令开始发生了什么

你运行的命令类似：

```bash
python3 prompt_loop_engineering/scripts/run_curriculum.py \
  --experiment-name curriculum_smoke_real \
  --train-size 2 \
  --heldout-size 2 \
  --max-rounds 1 \
  --max-steps 3 \
  --fixed-split
```

主入口是：

```text
run_curriculum.py
  -> main()
  -> run_curriculum(args)
```

`run_curriculum(args)` 会做这些事：

1. 解析项目根目录路径，确保你从项目根目录或 `prompt_loop_engineering/scripts` 目录启动都能找到文件。
2. 创建实验目录：`prompt_loop_engineering/experiments/<experiment_name>/`。
3. 复制初始规则库为：`rule_bank_round0.json`。
4. 根据 `TASK_MANIFEST.json` 随机抽取 train 和 held-out 任务。
5. 用当前规则库跑训练题 `train_current`。
6. 老师分析训练题失败，最多新增 3 条通用规则，形成 `rule_bank_candidate.json`。
7. 用候选规则重跑同一批训练题 `train_candidate`。
8. 如果训练集不下降，再跑 held-out 的旧规则和候选规则对比。
9. 如果 held-out 提升，接受候选规则；否则早停。
10. 写入 `state.json` 和 `CURRICULUM_REPORT.md`。

## 4. 抽题逻辑

抽题在 `run_curriculum.py` 的 `select_tasks()` 中完成。

输入：

- `TASK_MANIFEST.json`
- `--categories`
- `--train-size`
- `--heldout-size`
- `--seed`

输出：

```json
{
  "seed": 20260702,
  "categories": ["predict_then_optimize", "..."],
  "train": [
    {
      "problem_id": "LAO_041",
      "category_id": "routing_network",
      "problem_dir": ".../data/local_automl_or_tasks/problems/LAO_041"
    }
  ],
  "heldout": [...]
}
```

这个结果会写到：

```text
experiments/<experiment_name>/round_00/selected_tasks.json
```

如果使用 `--fixed-split`，每个大轮使用同一个 seed，所以 train/held-out 固定。否则每个大轮使用 `seed + round_idx`，降低对固定 held-out 的过拟合风险。

## 5. 单题学生循环怎么跑

课程调度器跑某一道题时，会调用：

```text
run_student_iteration.py
```

它的核心流程是：

```text
prepare_workdir()
  -> 把 problem/test 复制到当前运行目录 run/test

build_prompt()
  -> 读取 base_student_prompt.md
  -> 读取 rule_bank.json 中 status=active 的规则
  -> 读取 run/test/test.json
  -> 生成 test/data/*.csv 的预览
  -> 拼成学生模型看到的完整 prompt

for step in 1..max_steps:
  -> vLLM 调用 Qwen 4B 生成回复
  -> 从回复里提取 ```python 代码块
  -> 保存 model_response_step_N.txt
  -> 保存 solution_step_N.py 和 solution.py
  -> 执行 solution.py
  -> evaluator 检查 submission/
  -> 保存 trace.json 和 evaluation.json
  -> 如果通过，停止
  -> 如果失败，把 run_result + eval_result 拼成反馈，进入下一步
```

这里的“loop”主要体现在：

```text
生成代码 -> 执行代码 -> 评测错误 -> 把错误反馈给模型 -> 再生成修复版代码
```

这就是一个 ReAct 风格的代码执行反馈循环。

## 6. 学生运行目录怎么看

以当前实验中的 `LAO_041` 为例：

```text
experiments/curriculum_smoke_real/
  round_00/
    train_current/
      01_LAO_041/
        student.log
        run/
          test/
            test.json
            data/*.csv
          model_response_step_1.txt
          model_response_step_2.txt
          model_response_step_3.txt
          solution_step_1.py
          solution_step_2.py
          solution_step_3.py
          solution.py
          submission/
            routes.csv
            report.md
          trace.json
          evaluation.json
        analysis/
          score.json
          evaluation.json
          analysis.json
          OPTIMIZATION_REPORT.md
```

每个文件的含义：

| 文件 | 含义 |
|---|---|
| `student.log` | 调用学生 runner 的 stdout/stderr 总日志 |
| `run/test/` | 从原始任务复制出来的学生可见输入 |
| `model_response_step_N.txt` | 第 N 次模型原始回复 |
| `solution_step_N.py` | 第 N 次提取出的代码 |
| `solution.py` | 当前最后一次代码 |
| `submission/*` | 学生代码生成的提交结果 |
| `trace.json` | 每一步生成、执行、评测的结构化轨迹 |
| `evaluation.json` | 最终 evaluator 结果 |
| `analysis/score.json` | 老师给这道题打的综合分 |
| `analysis/analysis.json` | 老师匹配到的失败模式和候选规则 |
| `analysis/OPTIMIZATION_REPORT.md` | 单题优化过程报告 |

## 7. Evaluator 在哪里工作

底层 evaluator 在：

```text
data/run_qwen_loop_eval.py
```

当前支持五类任务：

| category_id | 输出文件示例 | evaluator 检查什么 |
|---|---|---|
| `predict_then_optimize` | `forecast.csv`, `order_plan.csv` | 预测覆盖、MAE/RMSE/MAPE、预算/库存约束、利润 |
| `tabular_ml` | `predictions.csv` | 样本覆盖、概率范围、AUC/F1/Accuracy/LogLoss |
| `combinatorial_optimization` | `selection.csv` | 0/1 选择、预算/劳动力/空间/风险/覆盖约束、目标值 |
| `routing_network` | `routes.csv` | 客户覆盖、路径合法性、容量、时间窗、路线成本 |
| `scheduling_resource` | `schedule.csv` | 工序覆盖、机器合法性、释放时间、顺序、重叠、setup、拖期 |

注意：evaluator 可以读取 `benchmark/private`，但学生代码不能读取。这个隔离是 benchmark 可信度的核心。

## 8. 老师分析器怎么生成规则

老师分析器在：

```text
prompt_loop_engineering/scripts/prompt_loop_analysis.py
```

它不调用大模型，而是当前先用规则化逻辑做离线分析：

1. 读取 `trace.json` 和 `evaluation.json`。
2. 调用 `compute_score()` 计算 100 分制综合分。
3. 调用 `analyze_failures()` 匹配失败模式。
4. 如果失败模式对应的通用规则还不在规则库，就提出候选规则。
5. 用 `TASK_SPECIFIC_BLOCKLIST` 做防作弊检查。
6. 生成 `OPTIMIZATION_REPORT.md`。

当前失败模式包括：

| 失败模式 | 会新增的通用规则方向 |
|---|---|
| 输出为空或行覆盖不足 | 必须从公开输入推断完整行覆盖，保底输出不能空 |
| 硬约束违反 | 提交前做可行性校验，失败时保守修复 |
| 特征不一致 | 训练和预测共用特征工程函数，只保留数值列 |
| 语法错误或截断 | 代码短而完整，报告简洁，避免复杂字符串 |
| 反馈后回退 | 保留上一轮正确部分，只最小修改失败模块 |

这些规则是通用的，不包含某一道题的答案、字段公式或私有数据。

## 9. 多题汇总与候选规则

每个 suite 跑完后会生成：

```text
train_current/suite_results.json
```

它包含：

- 每道题的分数
- 每道题的 evaluator 结果
- 每道题的失败模式
- suite 平均分、通过率、分类别平均分

然后 `aggregate_candidate_rule_bank()` 会汇总所有训练题提出的候选规则：

1. 过滤防作弊不通过的规则。
2. 过滤已经存在的规则。
3. 按出现次数 `support_count`、优先级排序。
4. 最多取 `--max-new-rules` 条。
5. 写入：

```text
round_00/rule_bank_candidate.json
round_00/candidate_rule_meta.json
```

例如你的 smoke 实验里，训练题提出了：

```text
auto_hard_constraint_violation
auto_syntax_or_truncation
```

这说明学生在训练题上暴露了“硬约束处理”和“代码生成完整性”问题。

## 10. 什么时候会早停

`run_curriculum.py` 的早停条件有三类：

| stop_reason | 含义 |
|---|---|
| `no_new_general_rules` | 训练题没有产生新的通用规则 |
| `train_score_regressed_after_rules` | 加规则后，同一批训练题平均分下降 |
| `heldout_score_did_not_improve` | 加规则后，held-out 平均分没有提升 |

候选规则只有同时满足以下条件才会被接受：

```text
train_candidate_avg >= train_current_avg
heldout_candidate_avg > heldout_current_avg
```

接受后，候选规则库会复制为：

```text
rule_bank_round1.json
```

下一大轮再以它为当前规则库继续。

## 11. 如何判断一次实验是否完整结束

完整结束时，实验根目录应该有：

```text
state.json
CURRICULUM_REPORT.md
```

并且 `state.json` 里：

```json
{
  "rounds": [
    {
      "round": 0,
      "train_current": {...},
      "train_candidate": {...},
      "heldout_current": {...},
      "heldout_candidate": {...},
      "accepted": true,
      "stop_reason": ""
    }
  ]
}
```

如果 `state.json` 里的 `rounds` 还是空，但 `round_00/train_current/.../analysis/` 已经存在，说明运行进行到中途后被打断了。比如：

- 正在跑 `train_candidate`
- 正在跑 held-out
- 手动停止
- vLLM/显存/超时导致进程退出

这种中间态不是数据损坏，只是课程大轮还没完成。可以用 `--skip-existing` 继续复用已经跑完的 analysis：

```bash
python3 prompt_loop_engineering/scripts/run_curriculum.py \
  --experiment-name curriculum_smoke_real \
  --train-size 2 \
  --heldout-size 2 \
  --max-rounds 1 \
  --max-steps 3 \
  --fixed-split \
  --skip-existing
```

## 12. 一次运行的完整数据流

```text
TASK_MANIFEST.json
  -> select_tasks()
  -> round_00/selected_tasks.json

prompts/base_student_prompt.md
prompts/rule_bank.json
problem/test/test.json
problem/test/data/*.csv
  -> build_prompt()
  -> Qwen 4B via vLLM
  -> model_response_step_N.txt
  -> solution_step_N.py

solution_step_N.py
  -> run_solution()
  -> submission/*.csv / report.md
  -> evaluator
  -> evaluation.json
  -> feedback_text
  -> 下一步生成

trace.json + evaluation.json
  -> prompt_loop_analysis.py
  -> score.json
  -> analysis.json
  -> OPTIMIZATION_REPORT.md

多道题 analysis.json
  -> aggregate_candidate_rule_bank()
  -> rule_bank_candidate.json
  -> train_candidate / heldout 对比
  -> 接受或早停
```

## 13. 你应该重点关注哪些文件

调试单题模型行为时看：

```text
run/model_response_step_N.txt
run/solution_step_N.py
run/trace.json
run/evaluation.json
analysis/OPTIMIZATION_REPORT.md
```

调试一批题整体表现时看：

```text
train_current/suite_results.json
train_candidate/suite_results.json
heldout_current/suite_results.json
heldout_candidate/suite_results.json
```

看规则是否被新增时看：

```text
round_00/candidate_rule_meta.json
round_00/rule_bank_candidate.json
rule_bank_round1.json
```

看整个实验是否成功时看：

```text
state.json
CURRICULUM_REPORT.md
```

## 14. 当前实现的价值点

从工程角度看，这个系统的工作量不是“写了一个 prompt”，而是把小模型解题过程拆成可观察、可验证、可迭代的闭环：

1. 有公开输入和私有评测的 benchmark 结构。
2. 有学生模型代码生成和执行反馈循环。
3. 有五类任务 evaluator，能检查真实输出而不是只看文本回答。
4. 有老师分析器，把失败转成通用规则。
5. 有 train/held-out 对照和早停，避免把某几道题的经验硬塞进 prompt。
6. 有完整实验产物，可以复盘每一步为什么失败、为什么加规则、规则是否泛化。

这就是这个 prompt loop engineering 项目的核心。
