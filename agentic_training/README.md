# Agentic Training

本目录从 2026-07-15 起重新建立训练主线。目标是训练一个 4B 中文 Coding Agent，使其能够接收自然语言题目和文件路径，在本地 Harness 中逐步完成可量化的 Python 任务。

更早的 SFT checkpoint、旧监督样本、分散运行日志和旧评估流水线不再作为当前训练起点。当前只保留 Protocol Warm-up V1 的 `checkpoint-250`、清洁训练数据、低重叠公开题目、统一 Agent Runtime 和可复现的生成与审计工具。

## 当前协议

模型每轮接收自然语言形式的：

```text
首轮：题目 + 文件说明 + 目标约束
后续：此前原始 reason + 当前文件状态 + 最近一次环境反馈
```

模型输出：

```json
{
  "reason": "结合当前输入给出专业判断、必要推理和动作依据",
  "action": {}
}
```

动作固定为 `write/read/run/finish`。`reason` 不套固定句数或表面模板，由模型依据问题难度、已知证据和当前阻塞自然决定推理深度，只保留真正影响动作选择的信息。后续轮次原样保留此前每轮 `reason`，不启用摘要或压缩；运行时另行维护仅含当前文件及结果的 `run_state`，并只临时提供最新一次 Observation。模型专注于任务理解、算法实现和下一步决策；运行时负责 Schema 校验、数据预览、命令隔离、文件登记、公开产物结构检查和恢复。

## 目录

```text
agentic_training/
├── README.md
├── TRAINING_LOG.md
├── configs/
│   └── default.json
├── harness/                 # 唯一 Agent Runtime 与测试
├── evaluation/              # TRACE 轨迹评估、根因诊断与 PGRT 信号
├── pgrt/                    # 五折 PGRT 控制面、数据混合、Guard 与训练保护
├── benchmarks/
│   └── capability_v1/       # 150 道三档独立能力题
├── problems/                # 600 道组合式公开题目及审计报告
│   ├── tasks/TASK_0001...TASK_0600/test/
│   ├── problems.jsonl
│   ├── manifest.json
│   ├── EXPANSION_AUDIT.json
│   └── EXPANSION_AUDIT.md
├── prompts/
│   └── system_prompt.md
├── reports/                 # 可提交的训练报告与曲线
├── schemas/
│   ├── action.schema.json
│   ├── observation.schema.json
│   ├── summary.schema.json
│   └── training_sample.schema.json
└── scripts/                 # 后续训练入口，当前不保存旧流水线
```

仓库级可复用题库工具位于 `tools/problem_expansion/`。

运行产生的 checkpoint、训练集、会话和监控日志以后分别写入 Git 忽略的 `agentic_training/artifacts/`、`agentic_training/data/`、`runs/` 和 `swanlog/`，不作为源码目录的一部分。

## 题库状态

当前题库由组合式生成工具重新构建，共 600 道题：

- 15 个方向、150 个算法或任务子族，每个子族 4 个组合变体。
- 组合轴为算法/任务子族、兼容应用场景、数据结构和目标/约束；不是只替换标题名词。
- 宽表、关系拆分、长表、JSON 载荷各 150 题；20 个应用场景均有覆盖。
- 570/30 按任务划分为训练集和验证集，不在此阶段生成测试集。
- 训练集覆盖全部 150 个子族；验证题来自训练已覆盖的子族，并分层覆盖全部方向、数据结构和目标类型。
- 原 60 个种子任务族全部保留；不保留旧答案、轨迹、隐藏校验器或训练焦点字段。
- 题面只包含任务所需的公开输入、字段、方程或算法配置、约束和输出契约。
- 自动审计组合签名、污染词、文件完整性、数据载荷重复和跨子族 4-gram 重叠。

当前审计结论：600 个组合全部唯一，原 60 个种子子族覆盖率 60/60，无完全重复题面、无重复数据载荷；跨子族最高字符 4-gram Jaccard 为 0.7860，p95 为 0.4664。完整数字见 `problems/EXPANSION_AUDIT.md`。

Protocol Warm-up 后使用 `benchmarks/capability_v1/` 做独立能力探测。该题库共 150 道，覆盖全部 150 个子族，简单/普通/困难各 50 道；难度元数据不进入模型题面。它与 600 道训练题没有重复组合、完全相同题面或重复公开数据，完整目录与审计见 `benchmarks/capability_v1/TASK_CATALOG.md` 和 `benchmarks/capability_v1/AUDIT.md`。

## TRACE 评估 Agent

`evaluation/` 提供 TRACE（Trajectory Root-Cause and Agent Capability Evaluation）。它在 rollout 结束后结合真实动作、环境反馈、代码、报告和 Quality Gate，输出分维度客观评分、失败链、模型/Runtime 责任归因和中文报告。默认评估完全在本地执行，不依赖外部教师模型；可选语义 Judge 只补充任务理解和策略判断，不覆盖确定性证据。

单条会话评估：

```bash
python3 -m agentic_training.evaluation evaluate \
  --session-dir runs/visual_agent/sessions/<session_id>
```

批量评估：

```bash
python3 -m agentic_training.evaluation batch \
  --root runs/visual_agent/sessions \
  --output-dir runs/trace_evaluation
```

TRACE 的独立模式保留完整评分与精简 `replay_signal.json`。PGRT 使用单独的教师归因模式，只传递 `skill/error/priority` 三字段，并生成禁止进入训练的原失败复测清单。详细接口见 [evaluation/README.md](evaluation/README.md)。

重建与审计：

```bash
python3 tools/problem_expansion/generate_problem_bank.py \
  --output-root agentic_training/problems \
  --count 600 \
  --seed 20260715 \
  --overwrite

python3 tools/problem_expansion/audit_problem_bank.py \
  --root agentic_training/problems \
  --expected-count 600 \
  --min-directions 15 \
  --min-families 150
```

## 新训练路线

1. **Protocol Warm-up**：只建立自然语言输入到合法动作 JSON 的稳定映射，以及最小的 `write -> run -> finish` 和错误后的 `read -> write -> run` 状态转换。
2. **Warm-up Probe**：在隔离的新题上测量格式、动作选择、核心求解、轻量修复和证据结束能力。
3. **Probe-Guided Replay Tuning**：只针对最早关键失败状态构建小批回放数据，按训练块更新，不再反复重建大规模完整轨迹。
4. **Agentic RL**：协议和基础求解稳定后，再针对可执行结果、约束满足和任务收益训练长程策略。

Protocol Warm-up 不以训练复杂自检器为目标。模型只需理解 Harness 返回的公开检查结果并据此继续或结束，避免把 4B 容量分散到“既求解又重新实现裁判”的任务上。

实现与恢复说明见 [harness/README.md](harness/README.md)，方法设计见 [../docs/probe_guided_replay_tuning.md](../docs/probe_guided_replay_tuning.md)。

PGRT V1 使用 450 题、5 折各 90 题的 Adaptive Probe；每折生成 150 至 300 条不同实例的短轨迹，并按 Assistant 输出 Token 混入 25% 历史正确回放。训练后只重跑原失败题和 16 道 Regression Guard，不另设同族泛化集。独立环境和灰度入口见 [pgrt/README.md](pgrt/README.md)。

## 最新训练结果

Protocol Warm-up V1 已于 2026-07-17 完成。Qwen3.5-4B 使用双卡 BF16 LoRA 训练 2 epoch、250 step，最终验证 loss 为 0.6832，验证 Token Accuracy 为 84.90%。本机仅保留最终 `checkpoint-250` 及复现实验所需日志；完整数据、参数、曲线和结论见 [`reports/PROTOCOL_WARMUP_V1_TRAINING_REPORT.md`](reports/PROTOCOL_WARMUP_V1_TRAINING_REPORT.md)。
