# 自适应约束蒸馏技术报告

> Adaptive Constraint Distillation（ACD）
> 面向 4B Agent 的教师-验证器闭环策略内化方法
> 状态：设计方案，尚未完成代码实现
> 日期：2026-07-14

## 摘要

固定长 Prompt 可以改善模型在特定任务上的表现，但对于 4B 等小型模型，规则数量、规则之间的依赖以及上下文长度会持续占用有限的理解和推理容量。部分规则只在少数状态下适用，长期将全部规则放入 system prompt，不仅增加推理成本，也可能造成规则遗漏、冲突和对显式提示的依赖。

自适应约束蒸馏（Adaptive Constraint Distillation，ACD）通过学生模型的真实在线轨迹发现能力缺口，由客观 verifier 判断错误及修正是否成立，由教师模型在最早关键失败状态上提出一条极简、状态相关的指导约束，并通过同状态对照重放检验该约束是否具有实际作用。通过验证的纠正动作随后被蒸馏到学生模型中；当学生在不携带约束的 bare prompt 下稳定掌握对应策略后，显式约束逐步减弱并退出推理上下文。

ACD 只尝试内化需要模型判断的指导性策略，例如算法选择、错误定位、修改方向、验证意识和证据判断。JSON Schema、工具协议、安全限制、文件权限、资源上限和报告门禁等确定性规则始终由 Harness 与 verifier 保证，不依赖模型记忆。

## 1. 名称与方法边界

### 1.1 推荐名称

本方法的总名称为：

> **自适应约束蒸馏（Adaptive Constraint Distillation，ACD）**

使用“蒸馏”是合理的，因为系统中存在明确的教师模型，教师在学生真实访问的状态上提供策略纠正，学生通过训练吸收教师在约束条件下表现出的能力。这里蒸馏的是行为策略，而不仅是教师生成文本的表面风格。

“自适应约束内化微调”可以作为不使用教师 logits 时的具体实现名称：

> **自适应约束内化微调（Adaptive Constraint Internalization Fine-Tuning，ACI-FT）**

为避免混淆，本报告采用以下分层命名：

| 名称 | 教师信号 | 训练目标 | 定位 |
|---|---|---|---|
| ACD | 不限定 | 总体方法框架 | 推荐主名称 |
| ACI-FT / ACD-SFT | 教师纠正文本 | 字段级 masked SFT，可选 DPO | 第一版可落地实现 |
| ACD-OPD | 教师 token 分布 | 学生轨迹上的 reverse-KL | 严格的 on-policy distillation 实现 |
| ACD-RL | Verifier reward + 约束策略 | Agentic RL | 后续扩展 |

如果教师只返回文本，第一版属于序列级教师蒸馏或内化微调，不应声称已经实现逐 token OPD。如果教师与学生 tokenizer 兼容，并能返回 logits，才使用 ACD-OPD 名称。

### 1.2 与原 TCD 的关系

原 Tag-Constrained Distillation 通过 `<qthink: ...>` 等带约束标签逐步强化并退火行为。迁移到 Schema Agent 后，XML Tag 不再是方法核心：

- 输出 Action Schema 始终固定。
- 临时约束不写入字段名，也不修改 required 字段。
- 约束作为教师的 privileged context 或 assisted rollout 的短提示存在。
- 训练目标始终是正式 Schema 的合法实例。
- 退火的是外部指导文本，不是输出协议。

因此，ACD 是 TCD 思想在 Schema Agent 上的重新定义：从“标签内约束”转为“状态相关策略约束”。

## 2. 问题定义

给定任务输入 `x`、学生策略 `pi_theta`、教师策略 `pi_teacher`、环境 `E` 和验证器 `V`，学生首先在不携带动态约束的条件下产生真实轨迹：

```text
tau ~ pi_theta(. | x)
```

验证器对轨迹、环境状态和产物进行评估：

```text
z = V(x, tau, E)
```

教师根据学生轨迹和可公开的验证证据，定位最早关键错误 `e`，提出极简约束 `c` 和纠正输出 `y*`：

```text
(e, c, y*) = Teacher(x, tau, public(z))
```

候选约束必须在相同失败状态上进行 bare/guided 对照重放。只有当客观 verifier 证明约束提高了正确行为概率，约束和纠正样本才进入后续流程。

最终目标不是让学生永久依赖 `c`，而是使其在不包含 `c` 时也能产生教师约束下的正确行为：

```text
pi_theta(y | x) ~= pi_teacher(y | x, c, public(z))
```

这里的“内化”仅指可观测行为策略进入模型参数，不声称能够直接观察或证明模型内部形成了某种特定思维过程。

## 3. 设计原则

### 3.1 固定协议，动态策略

Action Schema、工具参数和 Observation Schema 在训练与部署期间保持一致。动态约束只能影响模型如何判断和选择动作，不能改变动作协议。

### 3.2 Verifier 拥有事实裁决权

教师可以解释、归因和建议，但不能宣布代码已经正确、约束已经满足或任务已经完成。所有接受结论必须来自可重放 verifier。

### 3.3 规则必须极简

ACD 的目标是减少 Prompt 负担，不建立新的复杂规则语言：

- 每个最早关键错误最多产生一条候选规则。
- 每轮最多向模型展示两条规则。
- 每条模型可见规则建议不超过 30 个汉字。
- 全部可见动态约束建议不超过 64 个汉字。
- 不向模型展示规则 ID、统计量、分类标签或验证器名称。
- 语义重复规则必须合并；低收益规则必须删除。

### 3.4 训练行为，不训练规则复述

模型输出中不增加 `constraints_used`、`rule_id`、`error_type` 等字段。规则文本不进入训练目标，训练只覆盖经过验证的正确 `think`、`action` 和必要的 `memory_update`。

### 3.5 只内化指导性策略

适合内化的内容包括：

- 根据任务结构选择算法方向。
- 根据真实 observation 判断下一步。
- 根据 traceback 和源码选择最小修改方向。
- 修改后执行最小复跑。
- 区分“运行成功”和“任务验证通过”。
- 在证据不足时继续验证而不是提前报告。

不应依赖模型内化的内容包括：

- JSON Schema 合法性硬保证。
- 工具白名单、文件权限和路径隔离。
- 命令超时、显存和 CPU 限制。
- 私有数据与 Benchmark 隔离。
- report 动作的确定性前置条件。
- 可程序化的预算、容量、整数和流守恒检查。

## 4. 系统角色

### 4.1 学生模型

学生负责产生真实 on-policy 轨迹，并最终在 bare prompt 下完成任务。学生不会看到私有 verifier、隐藏答案或教师内部诊断记录。

### 4.2 教师模型

教师只处理程序无法可靠判断的高价值问题：

- 找到最早导致后续偏离的关键决策。
- 判断算法或修复方向是否合理。
- 提出一条短、具体、可执行的候选约束。
- 给出学生容量范围内的一步或短续段纠正。

教师不得覆盖 verifier 结论，也不得使用隐藏答案生成训练目标。

### 4.3 Harness

Harness 负责执行动作、管理工作区、返回真实 observation、维护状态机和实施硬门禁。任何工具返回内容均不计算为学生输出 loss。

### 4.4 Verifier

Verifier 负责结构、状态转换、执行、产物和任务结果验证，并生成完整审计记录。教师只看到经过脱敏的公开结论。

### 4.5 ACD 控制器

控制器以训练块为单位串联 rollout、验证、教师诊断、规则对照实验、数据构建、Swift 训练、bare 评估和规则退火。第一版采用低频外部控制器，不修改 Swift 训练器内部的数据加载流程。

## 5. Verifier 与可追溯证据

### 5.1 验证层级

| 层级 | 检查内容 | 是否可向教师公开 |
|---|---|---:|
| Schema | JSON 解析、required、enum、参数类型 | 是 |
| Protocol | 动作前置条件和状态转换 | 是 |
| Execution | exit code、stdout、stderr、超时 | 是 |
| Public Contract | 产物、字段、覆盖、有限值、公开约束 | 是 |
| Private Evaluator | 隐藏答案、私有指标、隔离结果 | 仅脱敏结论 |

当失败只来自私有 evaluator 时，系统不得向教师暴露答案或细粒度差异。控制器只允许返回经过审查的粗粒度结论，或者在同算法族的全新诊断任务上重现抽象失败后再生成训练数据。

### 5.2 审计记录

每次 bare rollout、guided rollout、教师纠正和重放都生成独立记录：

```json
{
  "trace_id": "cycle_02_task_031_rollout_01",
  "parent_trace_id": null,
  "state_hash": "sha256:...",
  "checkpoint": "checkpoint-468",
  "seed": 42,
  "rule_ids": [],
  "verifier_version": "git:d5c58b4",
  "task_manifest_hash": "sha256:...",
  "action_hash": "sha256:...",
  "artifact_hashes": {},
  "checks": {
    "schema": true,
    "protocol": true,
    "execution": true,
    "public_contract": true,
    "private_evaluator": false
  },
  "passed": false
}
```

审计记录采用追加写入。教师输出不能修改历史 verifier 记录；修正后重放必须生成新的 `trace_id` 并引用原始失败记录。

## 6. 极简约束库

### 6.1 内部表示

规则库内部只保留触发、提示和检查所需的最少信息：

```json
{
  "id": "repair_read_first",
  "when": "run_failed && source_context_missing",
  "hint": "执行失败后先读取相关源码，再修改。",
  "check": "repair_transition_v1"
}
```

`id`、`when` 和 `check` 仅供控制器使用。模型实际看到的内容只有：

```text
执行失败后先读取相关源码，再修改。
```

### 6.2 生命周期

规则只有四种内部状态：

```text
candidate -> active -> weak -> retired
```

- `candidate`：教师提出但尚未通过对照重放。
- `active`：已经证明对当前学生有效，可用于 assisted rollout 或教师 privileged context。
- `weak`：模型 bare 能力接近目标，只保留更短提示。
- `retired`：不再进入 Prompt，仅保留为回归 Probe。

这些状态不会展示给模型。

### 6.3 容量控制

- 活跃规则总数建议不超过 24 条。
- 单个状态最多匹配两条规则。
- 每个训练块最多新增四条 active 规则。
- 连续两个训练块没有被触发或没有验证收益的规则自动退休。
- 归档规则可以保留审计信息，但不得重新组成长 Prompt。

## 7. 候选规则的因果验证

### 7.1 同状态对照重放

对于候选规则 `c`，在相同 checkpoint、相同状态快照和同一组采样种子上比较：

```text
A: pi_theta(. | state)
B: pi_theta(. | state, c)
```

使用 verifier 得分定义规则的经验效果：

```text
Delta(c) = mean[V(B)] - mean[V(A)]
```

### 7.2 第一版接收门槛

候选规则满足以下条件后才能激活：

- 至少在三个独立失败状态上测试。
- 至少两个状态获得客观改善。
- 不引入新的 Schema、协议、安全或数据泄漏错误。
- 纠正动作能够在干净工作区重放。
- 推广为通用规则前，至少覆盖三个基础任务或两个算法族。

规则无效时，控制器优先将其改写得更短、更具体；再次失败则删除，不允许教师通过增加长解释绕过验证。

## 8. ACD 在线训练循环

```text
当前学生 checkpoint
        |
        v
Bare rollout：学生不携带动态规则
        |
        v
Verifier：记录客观结果和证据链
        |
        v
提取每条失败轨迹的最早关键错误
        |
        v
教师提出一条短约束和纠正动作
        |
        v
同状态 Bare / Guided 对照重放
        |
        +---- 无客观改善 ----> 删除或缩短规则
        |
        v
修正续段在干净工作区完整重放
        |
        +---- 验证失败 ------> 不进入训练集
        |
        v
使用 bare 输入构建 verified correction
        |
        v
Swift 训练一个低学习率块
        |
        v
Bare Probe + Bare 完整 rollout
        |
        v
按能力桶退火或退休规则
```

### 8.1 两条 Rollout 流

ACD 必须同时保留：

| 流 | 动态规则 | 用途 |
|---|---:|---|
| Bare rollout | 无 | 真实能力评估、发现学生状态、OPD 采样 |
| Assisted rollout | 有 | 验证规则可理解性、生成恢复轨迹 |

不能只运行 assisted rollout，否则无法区分参数内化和 Prompt 依赖。

### 8.2 最早关键错误

一条轨迹只把最早造成后续偏离的决策作为主要纠正点。后续重复动作、达到最大轮数和缺失报告通常是连锁后果，不重复生成同类规则和监督样本。

## 9. 训练数据协议

建议为每个纠正状态保存：

```json
{
  "sample_id": "...",
  "bare_input": {},
  "student_output": {},
  "error_evidence": {},
  "candidate_rule_id": "repair_read_first",
  "teacher_output": {},
  "replay_trace_id": "...",
  "accepted": true,
  "loss_scope": ["think.plan", "action"]
}
```

用于 Swift 训练的 `messages` 只包含固定 system prompt、`bare_input` 和通过验证的 `teacher_output`。候选规则、教师分析、error type、私有 verifier 和 `loss_scope` 元数据不进入模型可见内容。

## 10. Loss 设计

### 10.1 ACI-FT / ACD-SFT

对于通过验证的纠正目标 `y*`，采用字段级加权交叉熵：

```text
L_ACI-FT = sum_t m_t * w_t * [-log pi_theta(y*_t | x, y*_<t)]
```

其中 `x` 是不携带动态约束的 bare 输入，`m_t` 控制 token 是否参与训练，`w_t` 控制字段权重。

推荐初始映射：

| 错误 | 计算 Loss 的字段 |
|---|---|
| Schema 不合法 | 完整 Assistant 输出 |
| 动作选择错误 | `think.plan + action` |
| 算法或代码方向错误 | `think.plan + think.config + action` |
| 修复方向错误 | `think.plan + action` |
| 记忆漂移 | `memory_update` |
| 过早 report | `think.plan + action + memory_update.state` |

推荐字段权重：

```text
action          1.0
think           0.5
memory_update   0.2
未纠正字段       0.0
```

动态规则文本、教师诊断、用户输入、环境 observation 和工具返回 token 的 loss 始终为零。

为保持完整 JSON 协议，训练混合中保留约 15% 的稳定全输出 Schema replay。字段级 loss 负责纠正策略，全输出 replay 负责防止结构退化。

### 10.2 ACD-OPD

当教师能够提供与学生 tokenizer 对齐的 token 分布时，让学生在 bare state 上产生轨迹，教师在相同学生 prefix 上额外接收极简约束和公开验证证据：

```text
L_ACD-OPD = E_y~pi_theta(.|x) [
  sum_t m_t * KL(
    pi_theta(. | x, y_<t)
    ||
    pi_teacher(. | x, c, public(z), y_<t)
  )
]
```

第一版 ACD-OPD 只使用二值字段 mask。若实验表明不同字段需要连续权重，再扩展 Swift GKD Trainer，不在 MVP 中同时引入多项训练器改造。

### 10.3 可选偏好训练

原学生错误输出可以作为 `rejected`，通过 verifier 的教师纠正作为 `chosen`。只有当两者来自相同真实状态且差异能够归因时，才进入 DPO；不能把任意教师长答案与学生短答案组成偏好对。

## 11. Swift 4.3.1 落地方案

### 11.1 第一阶段：ACI-FT

第一阶段复用当前 Swift SFT、LoRA、双卡 DDP 和训练脚本，仅新增外部 ACD 控制器及自定义 loss scale。

建议目录：

```text
agentic_training/acd/
├── README.md
├── configs/acd_v1.json
├── rules/rule_bank.json
├── scripts/run_cycle.py
├── scripts/build_training_data.py
├── scripts/verify_and_record.py
├── scripts/train_acd_lora.sh
├── plugins/acd_loss_scale.py
└── data/cycles/
```

`acd_loss_scale.py` 继承 Swift `LossScale`，使用 JSON 解析结果定位 `think`、`action` 和 `memory_update` 的字符区间，再映射为 token loss 权重。包含大于 1 的权重时需要设置 `--is_binary_loss_scale false`；当前建议最大权重为 1，以减少第一版实现风险。

训练从当前有效 LoRA Adapter 继续，建议：

```text
learning_rate: 5e-6 ~ 1e-5
训练块: 300 ~ 500 steps
有效 global batch: 16
每块最多: 1 epoch
gradient clipping: 1.0
```

训练数据默认混合：

| 来源 | 比例 |
|---|---:|
| 稳定历史 replay | 55% |
| 当前 verified correction | 30% |
| 当前学生成功的 bare rollout | 15% |

每个训练块将实际抽样结果物化为 `mixed_train.jsonl`，并保存来源索引、随机种子、规则版本和 verifier 版本。

### 11.2 第二阶段：ACD-OPD

教师和学生 tokenizer 兼容且教师能够提供 logits 后，使用 Swift GKD：

```bash
swift rlhf \
  --rlhf_type gkd \
  --model /path/to/Qwen3.5-4B \
  --adapters /path/to/current-adapter \
  --teacher_model /path/to/compatible-teacher \
  --dataset /path/to/acd_opd_train.jsonl \
  --lmbda 1 \
  --beta 1 \
  --tuner_type lora
```

`--lmbda 1` 使用学生 on-policy 轨迹，`--beta 1` 对应 reverse-KL 配置。若教师来自只返回文本的远程 API，则继续使用 ACI-FT，不将其描述为 logits OPD。

## 12. 与当前仓库的集成

当前仓库已经具备以下可复用能力：

- `schemas/action.schema.json`：固定 Agent 输出协议。
- `sft2_pipeline/scripts/teacher_repair.py`：教师审校、修正和干净工作区重放。
- `sft2_pipeline/scripts/evaluate_workspace.py`：私有任务 evaluator。
- `benchmark_v1/`：隔离 Benchmark 和客观评分。
- `scripts/swift_sft_qwen35_compat.py`：Qwen3.5 + Swift 训练入口。
- `sft2_pipeline/scripts/monitor_teacher.py`：教师调用和重放状态统计。

需要修改的核心行为是：当前数据构建会把规则文件整体追加到 system prompt。ACD 中不再向所有学生样本拼接完整规则；规则只进入教师 privileged context、同状态因果实验和少量 assisted rollout。最终训练样本始终使用固定 bare system prompt。

## 13. 推荐训练块配置

第一版每个 ACD cycle 建议：

```text
64 个任务
每题 2 条 bare rollout
每条失败轨迹提取 1 个最早关键错误
每个 cycle 最多产生 8 条候选规则
每条规则至少测试 3 个独立状态
每个 cycle 最多激活 4 条规则
训练 300-500 steps
训练后运行 100-150 条 bare Probe
训练后运行 20-30 道 bare 完整任务
```

默认最多运行 3 至 4 个 cycle。若 held-out 连续两个 cycle 提升不足 1 个百分点，或者任何核心能力回退超过 2 个百分点，则停止当前阶段并审查规则或数据归因。

## 14. 内化与退火指标

定义：

```text
assisted_score = 带规则时的 verifier 得分
bare_score = 不带规则时的 verifier 得分
dependency_gap = assisted_score - bare_score
```

规则进入退火的推荐条件：

- 对应 bare Probe 连续两个 cycle 不低于 90%。
- `dependency_gap` 不超过 3 个百分点。
- held-out 算法族没有明显回退。
- Schema 和 Action 协议合法率没有下降。

退火顺序：

```text
strong hint -> shorter hint -> no hint -> regression probe only
```

真正的内化证据是 bare score 上升并接近 assisted score，而不是模型能够复述规则。

## 15. 核心评估指标

| 维度 | 指标 |
|---|---|
| 协议 | JSON 合法率、Action 合法率、非法参数率 |
| 规则 | 候选通过率、A/B 改善率、平均可见规则长度 |
| 内化 | bare score、assisted score、dependency gap |
| 决策 | 算法方向正确率、最早关键错误修复率 |
| 工具 | 错误后有效修改率、修改后立即复跑率 |
| 结果 | 产物完整率、公开 verifier、私有 verifier 通过率 |
| 证据 | premature report 率、报告与真实记录一致率 |
| 稳定性 | OOD 保留率、旧能力回退、每 cycle 提升 |

所有进入训练集的纠正样本必须达到 100% 可追溯：能够从训练样本追到教师纠正、重放轨迹、verifier 版本、任务版本和原始学生失败状态。

## 16. 对照实验

至少保留以下实验组：

| 实验组 | 作用 |
|---|---|
| 固定长 Prompt + SFT | 当前基线 |
| 无规则的 verified correction SFT | 判断动态规则本身是否必要 |
| ACD without A/B gate | 判断因果规则验证的作用 |
| ACD without field mask | 判断字段级 loss 的作用 |
| 完整 ACI-FT | 第一版主方法 |
| ACD-OPD | 有 logits 后与 ACI-FT 对比 |

主结论必须基于完全 bare 的 held-out rollout，不能使用带规则成绩作为最终 Agent 能力结果。

## 17. 主要风险与控制

### 17.1 教师规则只有语言合理性

控制方式：同状态 A/B 重放，只有 verifier 证明有效才接收。

### 17.2 规则库重新膨胀

控制方式：规则长度、单状态数量、活跃总数和每 cycle 新增数均设硬上限；无收益规则自动退休。

### 17.3 模型学习复述规则

控制方式：规则和诊断不进入输出，采用字段级 loss，只训练 verified action 和必要状态更新。

### 17.4 私有 verifier 泄漏

控制方式：教师只接收脱敏公开证据；私有 evaluator 保留最终否决权，不返回隐藏目标或数值差异。

### 17.5 教师能力远超 4B

控制方式：教师每次只纠正一步或短续段，代码和算法必须能够在当前环境重放；拒绝不可执行的长篇理想答案。

### 17.6 学生依赖 assisted prompt

控制方式：每个 cycle 始终保留 bare rollout；训练输入使用 bare state；退火只依据 bare held-out 指标。

## 18. 在总体训练路线中的位置

```text
Protocol Warm-up SFT
        |
        v
PGRT：诊断能力缺口并稳定基础协议
        |
        v
ACD：把高价值指导策略从 Prompt 蒸馏到参数
        |
        v
Reasoning RL：强化可验证推理和算法结果
        |
        v
Agentic RL：在真实环境中优化长程动作策略
```

PGRT（当前仓库称 PRT，详见 [`probe_guided_replay_tuning.md`](probe_guided_replay_tuning.md)）回答“模型当前缺什么”，ACD 回答“怎样用最少外部规则把该能力教进去”，Reasoning RL 和 Agentic RL 则进一步使用结果奖励优化模型可能超越教师文本模仿的策略。

## 19. 第一版实现顺序

1. 固化固定 bare system prompt，不再向全部学生样本追加完整规则文件。
2. 为现有 replay 和 evaluator 增加带哈希的 `verification_record.jsonl`。
3. 教师审校改为每条失败轨迹只返回一个最早关键错误、一条短规则和一个纠正续段。
4. 实现同状态 bare/guided 对照重放和规则接收门槛。
5. 构造 `bare input + verified corrected output` 的 ACI-FT 数据。
6. 实现 Swift JSON 字段级 `LossScale` 并完成小规模过拟合测试。
7. 运行第一个 64 任务 cycle，检查审计完整性和 bare 指标。
8. 完成 3 至 4 个低学习率训练块及退火实验。
9. 教师 logits 条件具备后，再迁移到 Swift GKD 的 ACD-OPD。

## 20. 参考资料

1. Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. 2024.
2. Lu and Thinking Machines Lab. *On-Policy Distillation*. 2025. <https://thinkingmachines.ai/blog/on-policy-distillation/>
3. Ye et al. *On-Policy Context Distillation for Language Models*. 2026. <https://arxiv.org/abs/2602.12275>
4. Ross et al. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. 2011.
5. ModelScope. *ms-swift GKD and On-Policy Distillation Documentation*. <https://swift.readthedocs.io/en/v4.3/Instruction/GKD.html>
6. ModelScope. *ms-swift Custom Loss Scale Documentation*. <https://swift.readthedocs.io/en/v4.2/Customization/Architecture.html#loss-scale>
