# PGRT + ACD Agentic Training

完整实验时间线、数据版本、训练参数、失败记录和后续安排见 [`TRAINING_LOG.md`](TRAINING_LOG.md)。

本目录用于训练一个能够在本地环境中分析问题、编写代码、执行程序、修复错误、验证约束并提交报告的 4B Coding Agent。当前后训练路线由 **PGRT（Probe-Guided Replay Tuning，探针引导回放调优）** 和 **ACD（Adaptive Constraint Distillation，自适应约束蒸馏）** 组成。

完整路线分为四个阶段：

1. **Protocol Warm-up**：只执行一次的协议预热 SFT，使基础模型进入可运行的 Agent 状态空间。
2. **PGRT**：用低成本能力探针诊断薄弱点，少量运行完整轨迹，从真实失败中抽取关键状态，并通过有界重采样继续调优。
3. **ACD**：只在高价值且无法由程序直接判定的状态上，用经过因果验证的教师约束生成纠正样本，再把辅助策略蒸馏为裸提示能力。
4. **Reasoning RL / Agentic RL**：在稳定协议、修复和约束能力之上学习更长程的策略与任务奖励。

这个设计取代不断扩张的 `SFT-1 / SFT-2 / SFT-3 / ...` 目录和全量 turn 级数据循环。阶段编号只描述历史实验，不再作为未来方法的组织方式。仓库早期文档将 PGRT 简写为 `PRT`；为避免与已有 Portable Reward Tuning 缩写冲突，当前文档统一使用 `PGRT`，现有脚本名称暂不做无意义迁移。

## 1. 为什么采用 PGRT 与 ACD

### 1.1 一次静态冷启动的数据比例无法预先确定

协议格式、动作选择、代码生成、错误修复、约束验证和报告生成的学习速度不同。训练前无法可靠判断每类数据应该占多少；固定比例通常来自经验，而不是当前学生模型的真实能力缺口。

### 1.2 直接用 Base 模型 rollout 会得到被截断的错误分布

Agent 能力存在门控关系：

```text
合法输出
  -> 合法动作
  -> 环境执行
  -> 核心求解
  -> 错误修复
  -> 约束验证
  -> 证据化报告
```

如果 Base 模型首先失败在 JSON 或动作协议，后面的调试、建模和验证能力就无法被观测。此时统计到的不是完整能力分布，而是被最早阻塞点截断后的分布。因此需要先用最小协议数据把模型送入可执行状态，再诊断更深层错误。

### 1.3 完整 SFT Loop 的成本过高

每轮对数百道任务运行长轨迹、调用教师逐 turn 审校、重放验证、重新构建全量数据集并启动下一轮训练，会把主要工程成本放在维护数据生产 Agent，而不是改进学生模型。

PGRT 不取消真实 rollout，而是把它变成稀疏外层检查：大部分能力通过单步或双步 Probe 评估，只有少量任务运行完整轨迹；一条失败轨迹通常只提取一个最早关键失败状态。

### 1.4 固定 Prompt 规则也会产生新的依赖

把每次失败总结成越来越长的 Prompt，短期内可能提高辅助运行分数，但会增加上下文成本，并让模型依赖外部提示。ACD 因此不把规则永久写进 System Prompt，而是先在相同状态上做裸运行与辅助运行的 A/B 对照，只保留确实能改善恢复且不引入协议、安全或泄漏问题的短约束，再用裸输入与教师纠正输出进行蒸馏。最终能力必须在不显示规则的裸运行上验证。

## 2. 方法定义

### 2.1 Protocol Warm-up

协议预热的目标不是教会模型掌握大量算法，而是建立最小可运行策略：

- 稳定输出一个合法 JSON 对象。
- 根据当前状态选择 `code`、`read`、`edit`、`run` 或 `report`。
- 能从 `problem + current_summary + latest_obs` 判断下一步。
- 创建文件后执行，执行失败后读取相关源码并修改，修改后立即复跑。
- 只有在存在成功执行和验证证据时生成报告。
- 不虚构 stdout、stderr、文件或评估结果。

预热数据以单步和相邻双步样本为主。建议初始分布如下：

| 能力 | 比例 | 目的 |
|---|---:|---|
| JSON 与 Action Schema | 20% | 建立稳定输出契约 |
| 动作状态转换 | 25% | 学会 `code -> run -> edit -> run` 等基础迁移 |
| 环境观测理解 | 15% | 根据真实 stdout/stderr 和文件读取结果决策 |
| 简单代码与执行 | 20% | 形成最小可运行代码能力 |
| 最小修复闭环 | 10% | 建立修改后复跑纪律 |
| 验证与证据报告 | 10% | 避免无证据结束和报告幻觉 |

预热只训练一次。达到以下门槛后不再继续堆叠格式数据：

- JSON Schema 合法率不低于 98%。
- Action 协议合法率不低于 97%。
- 简单状态转换准确率不低于 90%。
- 输入 Token 被 mask，只对 Assistant 输出计算 Loss。

### 2.2 Probe

Probe 是带确定性或半确定性评分的小型状态题，不要求完成整道建模任务。每条 Probe 只测一个主要能力，输入仍保持真实部署格式。

| 能力桶 | Probe 示例 | 首选评分方式 |
|---|---|---|
| `schema` | 给定状态输出合法动作 JSON | JSON Schema |
| `transition` | 文件创建成功后选择下一动作 | 状态机断言 |
| `core_solving` | 给定小问题选择算法或补全短代码 | 单元测试/参考性质 |
| `repair` | 给定 traceback 与源码选择并完成修复 | 修改后最小复跑 |
| `constraints` | 检查结果是否满足容量、预算、整数等约束 | 确定性 verifier |
| `evidence` | 判断当前证据是否允许生成报告 | 轨迹证据规则 |

Probe 不应演变成新的大型 Benchmark。每个能力桶维护约 20 至 50 个短样本，每次诊断轮抽取其中一部分，并定期替换题面和数据，避免记忆固定答案。

### 2.3 Sparse Replay

完整 rollout 只用于发现单步 Probe 无法暴露的错误累积。推荐每训练 0.5 至 1 个 epoch，或者每个 300 至 500 step 训练块后，分层抽取 20 至 30 道任务运行真实 Harness。

一条失败轨迹只提取**最早导致后续偏离的关键状态**。例如：

```text
Turn 1  正确创建数据画像脚本
Turn 2  正确运行并获得字段
Turn 3  错误地再次画像
Turn 4  继续重复画像
Turn 5  max_turns
```

训练数据只保留 Turn 3 的纠正目标：根据已有数据证据进入核心求解。Turn 4 和 Turn 5 是连锁后果，不重复计数，也不重复生成训练样本。

代码报错同理。一个有效的 repair 样本应包含：

- 报错前的压缩 summary。
- 原始 `cmd / exit_code / stdout / stderr`。
- 与错误相关的当前源码。
- 一个最小且真实可重放的 `edit`。
- 修改后的最小复跑结果。

### 2.4 Replay 数据混合

PGRT 不在每轮重建全部训练数据，而是维护三个来源：

| 来源 | 默认比例 | 作用 |
|---|---:|---|
| 稳定历史样本 | 55% | 防止遗忘已经掌握的协议和通用能力 |
| 当前薄弱能力桶 | 30% | 根据 Probe 缺口进行针对性训练 |
| 新关键失败状态 | 15% | 贴近当前学生模型的真实状态分布 |

比例不是错误频率的直接复制。某一类错误出现 60%，不代表下一块训练数据也应有 60%。建议使用以下优先级：

```text
priority_i = gap_i * blocking_i * severity_i * confidence_i * novelty_i
```

- `gap`：目标通过率与当前通过率之差。
- `blocking`：该错误是否阻止模型进入后续阶段。
- `severity`：对最终任务正确性的影响。
- `confidence`：客观评估器或教师归因的可信度。
- `novelty`：与 replay buffer 中已有样本的差异。

每个能力桶的采样比例应限制在初始权重的 `0.5x` 至 `2.0x`，单桶不超过 35%。有界调整可以避免短期错误统计把训练分布推向单一模式。

相邻训练块中，任一能力桶的权重变化不超过 10 个百分点。若核心能力回退超过 2 个百分点，应停止当前配比而不是继续加码。

### 2.5 三类 Probe 的边界

PGRT 将探针拆为三套互不混用的集合：

| Probe 集 | 用途 | 是否进入训练 |
|---|---|---:|
| Diagnostic Probe | 定位当前能力缺口、触发稀疏回放 | 可以 |
| Held-out Probe | 调权、选 checkpoint、早停 | 不可以 |
| Regression Probe | 检查已学能力是否退化 | 只使用历史稳定样本 |

最终 Benchmark 永远不参与训练控制。完整 rollout 每 1 至 2 个训练块进行一次，只抽取最早关键失败状态，避免把同一根因产生的后续错误重复计权。

### 2.6 ACD：把临时约束蒸馏为裸提示能力

ACD 不是新的 Action Schema，也不恢复旧版 `<THINK>`、`<CODE>` 等 XML 标签。模型的 JSON Action/Observation 契约保持不变；临时约束只存在于教师辅助 rollout 或离线审校上下文中，不能成为模型输出字段。

第一版采用 **ACI-FT / ACD-SFT**：教师给出文本纠正，本地 Harness 重放验证后，用“裸状态输入 + 已验证纠正输出”训练学生。只有教师能提供与学生 tokenizer 对齐、并基于学生前缀计算的 logits 时，才进入 ACD-OPD；基于 verifier 奖励的 ACD-RL 放在更后阶段。

ACD 只处理需要模型判断的策略，例如算法选择、错误根因、最小修改方向、修改后复跑纪律、运行成功与任务完成的区别、报告证据是否充分。JSON Schema、工具白名单、权限、资源限制、私有数据隔离和可计算硬约束仍由 Harness 决定。

候选约束采用严格预算：每个最早关键错误最多产生一条候选；单个状态最多展示两条、总计不超过 64 个中文字符；一个周期最多激活 4 条，总活跃规则不超过 24 条。候选必须在至少 3 个独立失败状态上做同 checkpoint、同状态、同种子的裸运行/辅助运行对照，其中至少 2 个状态改善且不能新增协议、安全或泄漏错误。

训练时优先做字段级 Loss Mask：Schema 错误监督完整输出；动作错误监督 `think.plan + action`；算法或代码方向错误监督 `think.plan + think.config + action`；记忆漂移只监督 `memory_update`。建议初始权重为 `action=1.0`、`think=0.5`、`memory_update=0.2`，并保留约 15% 完整输出 Schema 回放。输入、环境观测、工具结果、教师诊断和临时规则全部不计算 Loss。

## 3. 模型、Harness 与教师的职责

### 3.1 模型负责决策

模型只负责无法由运行时确定的内容：

- 当前应采取哪个动作。
- 应创建或修改什么代码。
- 如何根据真实结果调整算法或参数。
- 当前结果是否足以进入验证或报告阶段。

模型单轮输出包含：

```json
{
  "think": {
    "plan": "当前判断和下一步计划",
    "config": "本动作涉及的算法、参数或运行配置"
  },
  "action": {
    "type": "code | read | edit | run | report"
  },
  "memory_update": {
    "state": "本轮应追加到 summary 的增量状态",
    "files": []
  }
}
```

### 3.2 Harness 负责确定性事实

以下内容不值得消耗大量 SFT 容量，应由 Harness 保证：

- JSON Schema 解析和 Action 枚举。
- 命令执行、资源上限和超时。
- stdout/stderr 原样返回。
- 文件创建、修改和存在性记录。
- Summary 的步骤编号与文件表合并。
- 输出文件名、字段、类型、空值和基本完整性检查。
- 可程序化的预算、容量、整数、流守恒等硬约束。

Harness 不应替模型选择算法，也不应把私有答案或 verifier 结果写入模型上下文。

### 3.3 教师只处理高价值歧义

教师模型不逐 turn 重写完整轨迹，只处理程序无法客观判断的失败：

- 找到最早关键错误。
- 判断推理或算法方向是否偏离。
- 给出 4B 学生能够学习的一步或两步纠正。
- 标注纠错置信度和是否值得进入 replay buffer。

教师不得把学生轨迹替换成远超学生容量的长代码，也不得接触隐藏答案、私有 verifier 或最终 Benchmark 数据。教师输出必须经过本地重放；不能重放的修正不进入训练集。

## 4. 训练控制循环

PGRT 采用低频外部控制器，不在一个 Swift Trainer 内热修改 Dataloader。

```text
Protocol Warm-up SFT（一次）
        |
        v
训练块 k：固定采样混合，训练 300-500 step
        |
        v
运行 100-150 条短 Probe
        |
        +--> 客观评分各能力桶
        |
        v
抽取 20-30 道任务做完整 rollout（低频）
        |
        +--> 每条失败轨迹最多抽取一个关键状态
        |
        v
更新有界采样权重并加入 replay buffer
        |
        v
训练块 k+1
```

推荐默认最多 3 至 4 个训练块。每个训练块保存 `mixed_train.jsonl`、`mixture.json`、`probe_result.json`、`sparse_rollout_manifest.json`、`replay_additions.jsonl` 和 `checkpoint_ref.json`，使数据选择和 checkpoint 能完整追溯。满足任一条件即停止：

- 固定 held-out 综合分数连续两次提升不足 1 个百分点。
- 训练 Probe 提升但 held-out 不提升。
- 任一核心能力回退超过 2 个百分点。
- 新错误中低频长尾占比超过 70%。
- 达到预先设定的协议、修复、约束和任务完成率门槛。

PGRT 首先回答“当前缺什么、下一批监督 Token 投在哪里”。对仍然高频、阻塞且依赖语义判断的失败，再启动 ACD：裸运行定位关键错误，教师生成一条候选约束，辅助运行验证约束有效性，本地重放教师纠正，随后用裸输入做字段级蒸馏。ACD 的停止依据不是模型能否复述规则，而是裸运行分数提高、辅助与裸运行差距缩小。

PGRT 与 ACD 收敛后再进入 Reasoning RL 或 Agentic RL，让长程策略通过更贴近部署的在线交互继续学习。SFT 不承担全部长程优化责任。

## 5. Swift 4.3.1 落地方式

当前 `swift-vllm` 环境包含：

- `ms-swift 4.3.1`
- `transformers 5.12.1`
- `torch 2.11.0+cu129`

Swift 继续负责 LoRA、双卡 DDP、输出 Loss mask、Checkpoint、SwanLab 和固定数据混合。PGRT 只新增一层轻量控制器：

1. `run_probes.py`：调用当前 LoRA 模型完成短 Probe。
2. `score_probes.py`：计算各能力桶通过率和置信度。
3. `run_sparse_rollout.py`：低频运行完整任务。
4. `extract_critical_states.py`：提取最早关键失败状态。
5. `build_mixture.py`：根据有界权重生成下一训练块 JSONL。
6. `run_pgrt.py`：串联训练、Probe、稀疏 rollout、早停和状态恢复。

第一版建议每个训练块从上一轮 LoRA Adapter 继续，重置优化器并使用 `5e-6` 至 `1e-5` 的较低学习率。这样比在 DDP 训练过程中热更新 Sampler 更容易复现和恢复。若后续实验证明优化器重置明显影响效果，再实现自定义 Swift Trainer 以保留优化器状态。

Swift 支持多个数据文件和静态 `--interleave_prob`，但为了审计和复现，PGRT 默认把每轮实际抽中的样本物化为 `mixed_train.jsonl`，并保存对应的 `mixture.json`、随机种子和来源索引。

ACD-SFT 第一版可通过 Swift 自定义 `LossScale` 实现字段级 Token 权重：先解析 Assistant JSON 的字符区间，再映射到 tokenizer span。严格 ACD-OPD 只有在具备兼容教师 logits 时才使用 Swift GKD；只有教师文本时不能把普通蒸馏误称为在线策略蒸馏。

## 6. 数据与评估隔离

数据必须按基础任务或算法族划分，不能按单条 turn 随机划分。同一问题的所有状态、修复和增广只能出现在一个 split 中。

使用四套相互隔离的数据：

| 数据集 | 用途 | 是否产生训练数据 |
|---|---|---:|
| Diagnostic/Probe Pool | 诊断能力缺口和提取关键失败 | 是 |
| Held-out Validation | 调权、选 checkpoint 和早停 | 否 |
| Regression Probe | 防止已掌握能力回退 | 仅历史稳定样本 |
| Final Benchmark | 最终能力报告 | 否，永久隔离 |

最终 Benchmark 不参与教师审校、训练比例调整、Prompt 修改或 replay 构建。只能把 Benchmark 暴露出的抽象失败类型迁移到全新题目，不能把原题、答案、代码或 verifier 变成训练数据。

## 7. 评估指标

PGRT 与 ACD 不使用单一 Loss 或逐 Token Accuracy 判断 Agent 能力。最小指标集包括：

| 层级 | 指标 |
|---|---|
| 协议 | JSON 合法率、Action 合法率、非法字段率 |
| 进展 | 进入核心求解比例、平均有效阶段深度、重复动作率 |
| 工具 | 命令执行成功率、错误后有效修改率、修改后复跑率 |
| 结果 | 必需产物完整率、任务 verifier 通过率 |
| 约束 | 硬约束通过率、可行但低质量结果比例 |
| 证据 | 报告与 stdout/stderr、文件和验证记录的一致率 |
| 蒸馏 | 裸运行分数、辅助运行分数、依赖差 `assisted - bare`、规则退役率 |

建议将协议指标设置为门槛，而不是与任务得分简单平均。例如 JSON 不合法的轨迹直接记录为协议失败；任务结果得分仍单独报告，避免 Harness 问题被误认为算法问题。

## 8. 已完成实验与结论

历史实验完成了协议 SFT、广分布 SFT、90 题分级 Benchmark 和教师纠错数据流水线。它们不再以多套文档保留，核心结论统一记录如下。

### 8.1 协议预热

- 60 个基础任务生成了 60 条完整轨迹、720 条微轨迹和 1,380 条局部监督样本。
- 最终训练、验证、测试样本为 1,242 / 69 / 69，按基础任务隔离划分。
- 训练使用 BF16、LoRA rank 32、双 RTX 4090 和 Assistant-only Loss。
- 预热能够建立基本 JSON/Action 输出，但静态任务模板不足以覆盖长程状态分布。

### 8.2 广分布训练

- 任务扩展到 500 道、约 50 个算法与问题族。
- 通过学生真实 rollout、教师审校和本地 verifier 生成训练数据。
- 当前保留的主要学生 checkpoint 是 `checkpoint-468`。

### 8.3 90 题独立评估

- Benchmark 由简单、普通、困难各 30 题组成。难度依据完成任务所需的认知与执行链划分，不按题目文字长度或数据行数划分。
- 简单题以单一公式、规则计算和直接数据变换为主；普通题包含模型选择、特征处理、图算法、动态规划或基础优化；困难题至少包含多阶段决策、组合搜索、资源耦合、严格最优性或鲁棒情景中的两项。
- 总分由结果正确性 35、轨迹决策 15、工具调用 15、代码质量 15、报告证据 10、语义审查 10 组成。客观程序先评分，语义教师不接触隐藏答案和私有 verifier。
- 总分：64.706 / 100。
- 私有通过率：25.556%（23/90）。
- 任务完成终态：7.778%（7/90）。
- 简单、普通、困难题平均分分别为 72.569、63.274、58.274。

主要优势是确定性小任务、真实数据画像和部分可追溯调试。主要失败模式是：

1. 大量任务停在数据画像，没有进入核心求解和交付。
2. 读到 traceback 后没有形成“修改关键代码并立即最小复跑”的闭环。
3. 复杂优化任务遗漏约束，或只验证程序运行而未验证可行性和目标质量。
4. 报告声称的结论与真实执行证据不一致。
5. Harness 的终态协议与任务实质完成存在少量错位，需要把协议失败与结果失败分开统计。

这些结果直接推动了 PGRT：不再用一轮全量 SFT 试图同时修复所有问题，而是用短 Probe 量化能力缺口，用少量真实 rollout 检查多步累积，只训练当前最有价值的关键状态。

原始客观报告和最终综合报告分别保存在 `history/benchmark/objective_evaluation_report.md` 与 `history/benchmark/final_evaluation_report.md`，完整任务轨迹和评分记录仍保存在 `benchmark_v1/runs/`。

### 8.4 定向教师纠错数据

- SFT3 使用 `checkpoint-468` 对 600 道全新任务执行真实 rollout，每题保留最长且最有训练价值的轨迹。
- 学生终态分布为：Schema 失败 255、协议失败 207、完成 84、无进展 50、记忆失败 1、达到最大轮数 3。
- GPT-5.6 Luna 只接收公开题面、学生动作和真实 stdout/stderr；修正版必须通过本地重放才能保留。
- 该流水线在目录整理时仍在运行，因此 `sft3_targeted/` 暂时保持原路径。完成后只保留任务数据、学生真实轨迹、教师审校、通过的修正轨迹和最终数据集，并归入 PGRT replay 历史。

SFT1/SFT2 的训练参数、压缩日志、SwanLab/TensorBoard 本地记录和原始报告统一保存在 `history/`。旧 checkpoint 已删除，只保留 `checkpoints/current/`。

其中，SFT2 教师审校的原始进度与修正报告保存在 `history/sft2/reports/`，学生 rollout、教师回复、重放验证及数据构建中间记录保存在 `history/sft2/data/`。这些内容仅用于复盘和审计，不再作为当前流水线的默认输入。

### 8.5 SFT3 自适应修复

`accepted=False` 不等于教师完全没有修正。候选轨迹必须同时通过协议检查、公开产物检查和本地私有 verifier；因此误拒、题面缺失、教师输出 Schema 错误和真实算法错误需要分开处理。SFT3 的恢复顺序固定为：

1. 修复可确定的公开任务缺陷，例如缺失的公开词典。
2. 使用当前 Harness 本地重放已有候选，先回收因评估器缺陷产生的误拒。
3. 尚无可执行修正版的任务先交给 GPT-5.6 Luna 补齐；已有修正版但算法、约束或协议验证失败的任务再升级到 GPT-5.6 Terra。
4. 每次教师修正后重新真实执行；只有质量门通过的轨迹进入最终数据集。
5. 默认最多 3 个分层轮次，连续 2 轮没有新增通过任务即早停；剩余任务进入隔离清单，不以降低门槛或整体降低题目难度换取表面上的全量接收。

后台入口为 `sft3_targeted/scripts/adaptive_repair_loop.sh`。实时日志写入 `sft3_targeted/logs/adaptive_repair.log`，聚合状态写入 `sft3_targeted/reports/ADAPTIVE_REPAIR_STATUS.md`。旧入口 `retry_teacher_and_build.sh` 已转发到同一流程，并通过文件锁避免重复执行。

## 9. 精简后的目录约定

```text
agentic_training/
├── README.md                 # 唯一总览与技术文档
├── configs/                  # 训练、PGRT 与 ACD 控制参数
├── data/
│   ├── warmup/               # 一次协议预热的最终 train/valid/test
│   └── replay/               # 去重后的稳定回放池
├── history/                  # 压缩训练日志、轨迹、报告和历史结论
├── harness/                  # 唯一 Agent Runtime、命令沙箱、状态存储与 CLI
├── prompts/                  # 模型协议和教师提示，不作为说明文档
├── schemas/                  # Action、Observation、Summary 等机器契约
├── scripts/                  # 数据校验、Swift 训练和后续 PGRT/ACD 控制器
├── benchmark_v1/             # 隔离评估数据与执行器
├── checkpoints/current/      # 当前有效 checkpoint，Git 忽略
├── sft2_pipeline/            # SFT3 暂时依赖的兼容脚本，历史数据已归档
├── sft3_targeted/            # 仍在运行的教师纠错数据流水线，完成后归档
└── work/                     # rollout、日志和中间数据，Git 忽略
```

主目录只保留最终训练输入、机器契约、可复现脚本、独立 Benchmark 和当前有效 checkpoint。具有研究与审计价值的历史训练日志、真实 rollout、教师回复和评估报告进入 `history/`；缓存、重复导出、失效 checkpoint、`__pycache__` 和重复 Markdown 删除。

所有在线执行统一经过 [`harness/`](harness/README.md) 的 `AgentSession`。学生 rollout、教师修正版重放和 Benchmark 不再分别实现 Action 执行、Summary 更新或报告门禁。Runtime 默认使用 bubblewrap 禁网沙箱，统一校验 Action、Observation、Summary，使用原子状态、追加式 journal 和动作前工作区快照支持异常恢复。旧的 `sft2_pipeline/scripts/sft_runtime.py` 已删除；`sft2_pipeline/` 只保留数据生产兼容入口。

`sft2_pipeline/` 当前仅作为活动中 SFT3 的代码兼容层保留，体积约 240 KB；其 190 MB 历史数据已经移入 `history/sft2/data/`。SFT3 完成后可将这层兼容代码一并归档，再把通过审计的 SFT3 样本并入 `data/replay/`。

## 10. 实现状态与下一步顺序

当前已经具备统一 Agent Runtime、JSON Schema、Protocol Warm-up、SFT3 回放种子、真实 rollout、教师纠正、本地重放 verifier、独立 Benchmark 和 Swift LoRA 训练能力。当前 SFT3 是固定配比的定向 SFT 基线，可以视为 PGRT 的前置原型，但还不是完整 PGRT；正式 Probe 池、权重更新器、混合数据物化器、训练块控制器和 ACD 因果门控均尚未实现。

下一步按以下顺序推进：

1. 完成 SFT3 并在固定 Benchmark 上形成固定混合 SFT 基线。
2. 建立六个能力桶及每桶 20 至 50 个 Diagnostic、Held-out 和 Regression Probe。
3. 实现客观 Probe 评分、有界采样权重和 `mixed_train.jsonl` 构造。
4. 每 1 至 2 个训练块运行 20 至 30 题完整 rollout，只抽取最早关键失败状态。
5. 在 held-out 上做固定混合 SFT、仅探针调权、仅失败回放、无稳定回放、无权重边界和完整 PGRT 的消融。
6. PGRT 稳定后实现 ACD-SFT：候选约束生成、同状态 A/B 验证、教师修正重放和字段级 Loss Mask。
7. 比较“仅 PGRT”与“PGRT + ACD”的裸运行能力、依赖差和长程任务完成率。
8. 最后进入 Reasoning RL 与 Agentic RL；只有满足教师 logits 条件时才研究 ACD-OPD。

PGRT 的核心是用最小诊断成本回答“当前模型真正缺什么，以及下一批监督 Token 投到哪里最有价值”。ACD 的核心是回答“哪条教师约束确实能改变策略，以及如何在不保留外部提示依赖的情况下把它内化”。

两份完整设计报告位于 [`../docs/probe_guided_replay_tuning.md`](../docs/probe_guided_replay_tuning.md) 和 [`../docs/adaptive_constraint_distillation.md`](../docs/adaptive_constraint_distillation.md)。
