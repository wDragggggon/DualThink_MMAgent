# TRACE

TRACE（Trajectory Root-Cause and Agent Capability Evaluation）是面向 Agent 模型的轨迹评估器。它不仅判断任务是否通过，还从真实动作、环境反馈、代码和产物中恢复失败链，区分模型、Runtime、任务和基础设施问题。

## 设计边界

- 确定性评估默认在本地完成，不需要教师模型，也不读取私有 verifier。
- 可选语义 Judge 只补充任务理解、策略和语义根因，不覆盖客观质量门。
- TRACE 在 rollout 结束后评估，不在正式 Benchmark 中替学生模型修改答案。
- 独立评估保留完整报告；PGRT 使用单独模式，只消费三字段教师归因。

## 单条评估

Visual Agent 和标准 Runtime 会话可以直接按会话目录评估：

```bash
python3 -m agentic_training.evaluation evaluate \
  --session-dir runs/visual_agent/sessions/<session_id>
```

默认输出到 `<session_dir>/trace/`：

```text
TRACE_EVALUATION.json   # 完整机器可读评估
TRACE_REPORT.md         # 中文诊断报告
replay_signal.json      # 独立评估的兼容路由信号
```

也可以显式传入任意轨迹：

```bash
python3 -m agentic_training.evaluation evaluate \
  --trajectory path/to/trajectory.json \
  --workspace path/to/workspace \
  --problem path/to/test.json \
  --output-dir path/to/evaluation
```

`--workspace` 和 `--problem` 可省略；省略后仍能评估协议、动作、运行错误、重复动作和 Quality Gate，但代码、报告与题面相关证据会减少。

## 批量评估

```bash
python3 -m agentic_training.evaluation batch \
  --root runs/visual_agent/sessions \
  --output-dir runs/trace_evaluation
```

批量模式递归查找 `trajectory.json`，为每条轨迹生成独立报告，并额外输出：

```text
TRACE_BATCH_SUMMARY.json
TRACE_BATCH_REPORT.md
SKILL_BUCKET_DISTRIBUTION.json  # 独立确定性路由统计
```

对 PGRT Fold 评估时传入 Harness 的运行清单，TRACE 会把 Fold、checkpoint、模型和源题库哈希写入统计结果：

```bash
python3 -m agentic_training.evaluation batch \
  --root runs/pgrt/cycle_001/fold_01/sessions \
  --run-manifest runs/pgrt/cycle_001/fold_01/sessions/RUN_MANIFEST.json \
  --output-dir runs/pgrt/cycle_001/fold_01/trace
```

## 可选语义 Judge

默认不调用任何模型。使用本地或已经授权的 OpenAI 兼容服务时：

```bash
python3 -m agentic_training.evaluation evaluate \
  --session-dir runs/visual_agent/sessions/<session_id> \
  --judge-base-url http://127.0.0.1:8012/v1 \
  --judge-model evaluator-model
```

语义 Judge 接收公开题面、压缩轨迹、代码摘录和客观证据。不要把未授权的私有数据、隐藏答案或 verifier 内容放入 `--problem` 或工作区。

## PGRT 模式

PGRT 不消费独立评估的旧 `replay_signal`。它让 TRACE 汇总客观证据，再由教师在七类模型技能中做最终主因归类：`protocol`、`understanding`、`strategy`、`implementation`、`workflow`、`debugging`、`completion`。

稳定接口只有三个字段：

```json
{
  "skill": "strategy",
  "error": "局部贪心无法满足全局容量约束。",
  "priority": "high"
}
```

教师不输出 confidence、critical_turn 或 correction_goal。单条模式只能产生 `pending`；批量模式按 Fold 中该技能错误占全部可用轨迹的比例覆盖为 `low/medium/high`。正常成功为 `none/low`，污染数据为 `none/exclude`。

```bash
python3 -m agentic_training.evaluation pgrt-batch \
  --root runs/pgrt/cycle_001/fold_01/sessions \
  --output-dir runs/pgrt/cycle_001/fold_01/trace \
  --teacher-base-url http://127.0.0.1:8012/v1 \
  --teacher-model teacher-model \
  --teacher-concurrency 6 \
  --priority-medium-rate 0.05 \
  --priority-high-rate 0.15
```

每条轨迹得到 `TRACE_EVIDENCE.json` 与 `PGRT_SIGNAL.json`，Fold 根目录得到：

- `PGRT_SKILL_DISTRIBUTION.json`：按 90 条 Fold 轨迹校准后的技能频率与优先级；
- `PGRT_REPAIR_MANIFEST.json`：当前 Fold 的真实失败题，只用于 LoRA 后原错误复测，禁止进入 SFT。

生成器拒绝 `pending`。若采样器需要数值权重，应在内部映射优先级，接口中不再维护第二套 `weight`。PGRT 模式由教师完成七技能主因归类；独立 TRACE 的确定性评分和 `replay_signal` 仍保留给单独评估使用，二者不混用。
