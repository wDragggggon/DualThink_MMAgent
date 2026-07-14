# 探针引导回放调优技术报告

> Probe-Guided Replay Tuning（PGRT）
> 历史仓库名称：Probe-Replay Tuning（PRT）
> 面向 4B Agent 的能力诊断、稀疏回放与训练预算分配方法
> 状态：部分基础设施已存在，PGRT 控制器尚未完成
> 日期：2026-07-14

## 摘要

Agent 模型的协议遵循、状态理解、代码生成、错误修复、约束建模和证据报告具有不同的学习速度，并且存在明显的前置依赖。如果模型首先失败在 JSON 或动作协议，后续算法选择、调试和验证能力就无法通过完整 rollout 被可靠观测。使用固定数据比例反复进行全量 SFT，既不能保证训练预算投入当前真正薄弱的能力，也会产生大量重复轨迹和教师审校成本。

探针引导回放调优通过一组短小、可客观评分、贴近部署输入格式的能力 Probe，低成本估计学生模型的能力缺口；再用少量完整 rollout 发现 Probe 无法覆盖的长程错误累积，并从失败轨迹中提取最早关键状态。控制器根据能力缺口、阻塞程度、错误严重性、评估可信度和样本新颖性，有界调整下一训练块的 replay 混合，而不是持续重建全部数据或简单复制错误频率。

该方法不是新的 token-level 优化损失，也不是强化学习算法。它是位于 Swift SFT、蒸馏和后续 RL 之外的低频训练控制器，负责回答两个问题：当前模型真正缺什么，以及下一批监督 token 应该投到哪里。

## 1. 名称评估

### 1.1 Probe-Replay Tuning 的优点

`Probe-Replay Tuning` 能够直接表达方法的两个核心操作：

- `Probe`：用短能力题定位当前学生的能力缺口。
- `Replay`：重用稳定历史样本和真实失败状态进行针对性调优。
- `Tuning`：以多个低学习率训练块持续更新模型。

中文“探针回放调优”简洁、准确，也没有把方法夸大为新的基础优化算法。作为仓库内部工程名称，PRT 可以继续使用。

### 1.2 当前名称的问题

第一，`PRT` 缩写已经被 Portable Reward Tuning 使用。该方法发表于 2025 年，与本项目的方法内容不同，但在模型后训练语境中容易造成检索、引用和实验表格歧义。

第二，`Probe-Replay` 是并列结构，没有明确表达 replay 混合是由 Probe 结果驱动的。当前设计真正的关键不是“既有 Probe 又有 Replay”，而是“Probe 决定 Replay 训练预算如何分配”。

第三，当前 `agentic_training/README.md` 同时用 PRT 指整条训练路线，又把第二阶段命名为 Probe-Replay Tuning，容易形成“PRT 包含 PRT”的递归表述。

第四，`Replay` 在强化学习中通常指 transition replay buffer，而本方法回放的是经过验证的 SFT 状态窗口、历史稳定样本和关键失败状态。技术文档必须明确两者的区别。

### 1.3 推荐名称

对外技术报告和后续论文建议使用：

> **探针引导回放调优（Probe-Guided Replay Tuning，PGRT）**

“Guided”明确表示 Probe 不是独立评估环节，而是训练数据选择和采样权重的控制信号。公开使用 PGRT 也能减少与 Portable Reward Tuning 的直接缩写冲突。

命名迁移建议：

| 使用范围 | 推荐写法 |
|---|---|
| 历史仓库兼容 | PRT（Probe-Replay Tuning） |
| 新技术文档 | PGRT（Probe-Guided Replay Tuning，原 PRT） |
| 论文或公开实验 | 使用完整英文名，并在首次出现时解释与 PRT 的关系 |
| 代码迁移 | 等控制器首次实现时统一重命名，不只修改文档字符串 |

本报告以下统一使用 PGRT。

## 2. 方法边界

### 2.1 PGRT 是什么

PGRT 是一个块级训练控制器和数据课程策略：

- 使用 Probe 估计不同能力桶的当前缺口。
- 使用稀疏完整 rollout 检查多步误差累积。
- 从真实失败中提取最早关键状态。
- 调整稳定 replay、薄弱能力样本和新失败样本的比例。
- 启动下一 Swift 训练块并根据 held-out 结果早停。

### 2.2 PGRT 不是什么

PGRT 不是：

- GRPO、PPO、DPO 或 GKD 的替代损失。
- 把所有历史轨迹无限加入 replay buffer。
- 根据错误次数机械放大某类数据。
- 用 Probe 训练分数代替完整 Agent 任务成功率。
- 每个训练 step 都动态修改 Dataloader 的在线算法。
- 最终 Benchmark 驱动的数据生产循环。

### 2.3 与 Protocol Warm-up 的边界

建议将训练路线明确写为：

```text
Stage 0: Protocol Warm-up
        |
        v
Stage 1: Probe-Guided Replay Tuning
```

Protocol Warm-up 是 PGRT 的前置条件，不是 PGRT 控制循环的一部分。它只执行一次，把模型送入最低限度的可执行 Agent 状态空间。PGRT 从第一个可诊断 checkpoint 开始，负责后续能力分配和持续调优。

## 3. 设计动机

### 3.1 Agent 能力存在门控关系

```text
合法 JSON
  -> 合法 Action
  -> 环境能够执行
  -> 进入核心求解
  -> 发现并修复错误
  -> 验证任务约束
  -> 基于证据报告
```

如果模型卡在靠前的门，完整 rollout 只能观察到前置错误，无法判断后续能力是否存在。因此，基础协议先通过一次预热建立，之后再通过分能力 Probe 测量更深层缺口。

### 3.2 固定数据比例会快速失效

假设训练前将 `schema/repair/constraints` 分别设置为固定比例。经过一个训练块后，Schema 可能已经基本稳定，而 repair 仍然薄弱。继续使用原比例会浪费监督 token，并可能因重复格式样本压制算法和修复数据。

PGRT 不是追求一次猜中完美比例，而是定期测量、有限调整并保留稳定 replay。

### 3.3 完整 rollout 不适合作为高频诊断器

完整 Agent rollout 成本高、错误具有连锁性，且不同失败路径难以直接比较。短 Probe 可以用较低成本回答单一问题；完整 rollout 只用于检查短 Probe 无法发现的长程分布偏移和错误累积。

## 4. Protocol Warm-up

### 4.1 目标

预热只建立最小可运行协议：

- 输出合法 Action JSON。
- 根据当前状态选择一个动作。
- 理解真实 stdout/stderr。
- 创建文件后执行。
- 执行失败后读取、修改并复跑。
- 没有验证证据时不报告完成。

### 4.2 退出条件

建议门槛：

```text
JSON Schema 合法率 >= 98%
Action 协议合法率 >= 97%
简单状态转换准确率 >= 90%
```

达到门槛后停止堆叠格式样本，进入 PGRT。预热数据不是后续每个训练块的主体，只作为稳定 replay 的一部分防止协议遗忘。

## 5. Probe 设计

### 5.1 定义

Probe 是只测一个主要能力、输入格式与部署一致、具有确定性或半确定性评分器的短状态题。它不是缩短版 Benchmark，也不要求完成整道复杂任务。

### 5.2 能力桶

| 能力桶 | 主要问题 | 评分来源 |
|---|---|---|
| `schema` | 是否产生合法 Action JSON | JSON Schema |
| `transition` | 当前状态应该采取什么动作 | 状态机断言 |
| `core_solving` | 算法方向或短代码是否正确 | 单元测试、参考性质 |
| `repair` | 是否根据错误完成最小修复 | 修改后重放 |
| `constraints` | 是否满足公开硬约束 | 确定性 verifier |
| `evidence` | 当前证据是否允许 report | 轨迹证据规则 |

第一版保持六个能力桶，不继续细分标签。若一个 Probe 同时测试多个能力，应拆分或明确唯一主评分目标。

### 5.3 Probe 质量要求

- 每个 Probe 只改变一个主要判断因素。
- 使用正式 `problem/current_summary/latest_obs/source_context` 输入格式。
- 尽量采用程序评分，教师只处理语义歧义。
- 题面、字段名和数值定期替换，避免背诵固定答案。
- 同一基础任务及其所有 Probe 只能属于一个 split。
- Probe 失败应能够映射到可训练的能力桶，而不是只给总分。

### 5.4 Probe 池

每个能力桶建议维护 20 至 50 个短样本，并区分：

| 子集 | 用途 | 是否进入训练数据 |
|---|---|---:|
| Diagnostic Probe | 估计缺口、产生候选纠正 | 可以 |
| Held-out Probe | 调权、早停、验证泛化 | 不可以 |
| Regression Probe | 已掌握能力的回归检查 | 只使用已有稳定样本 |

Probe 通过率必须同时报告样本数和置信度，不能用少量样本的短期波动直接大幅改变训练分布。

## 6. 稀疏完整回放

### 6.1 运行频率

建议每个 300 至 500 step 训练块后运行 100 至 150 条短 Probe；每一至两个训练块分层抽取 20 至 30 道任务执行完整 rollout。

### 6.2 最早关键状态

一条失败轨迹通常只提取最早造成后续偏离的状态：

```text
Turn 1  创建画像脚本
Turn 2  成功获得真实字段
Turn 3  错误地再次画像       <- 训练这一状态
Turn 4  继续重复画像
Turn 5  达到最大轮数
```

Turn 4 和 Turn 5 是连锁后果，不重复进入 replay。这样可以降低重复监督，并提高错误归因可信度。

### 6.3 有效修复回放

有效 repair 样本至少包含：

- 失败前的压缩 summary。
- 原始命令、exit code、stdout 和 stderr。
- 与错误相关的当前源码。
- 一个最小且真实的修改动作。
- 修改后的最小复跑结果。
- Verifier 对修复结果的可追溯记录。

没有执行和重放证据的教师建议不进入 replay buffer。

## 7. 能力缺口与采样优先级

### 7.1 缺口

对能力桶 `i` 定义：

```text
gap_i = max(0, target_i - heldout_score_i)
```

若样本数过少或置信区间过宽，应降低该能力桶的调整幅度，而不是把不确定性误认为真实缺口。

### 7.2 优先级

沿用当前设计：

```text
priority_i = gap_i
           * blocking_i
           * severity_i
           * confidence_i
           * novelty_i
```

- `gap`：目标通过率与当前 held-out 表现的差距。
- `blocking`：该能力是否阻止后续阶段被观测或执行。
- `severity`：失败对最终任务完成的影响。
- `confidence`：程序评分或教师归因的可信程度。
- `novelty`：与 replay 中已有状态的差异。

优先级只用于能力桶之间的预算分配，不直接作为单条样本 loss 权重。

### 7.3 有界调整

为避免小样本噪声使训练分布震荡：

- 每个能力桶在初始权重的 `0.5x` 至 `2.0x` 内调整。
- 单个能力桶不超过训练块的 35%。
- 单个 cycle 的权重变化建议不超过 10 个百分点。
- 任一旧能力回退超过 2 个百分点时暂停继续放大新桶。

## 8. Replay 数据混合

推荐初始比例：

| 来源 | 比例 | 作用 |
|---|---:|---|
| 稳定历史样本 | 55% | 保持协议和已掌握能力 |
| 当前薄弱能力桶 | 30% | 响应 Probe 缺口 |
| 新关键失败状态 | 15% | 贴近学生当前状态分布 |

这三个比例是初始值，不是固定真理。PGRT 调整的是桶内与桶间抽样，但始终保留稳定历史 replay，避免新一轮定向训练造成灾难性遗忘。

### 8.1 Replay 不是错误频率复制

如果 60% 的失败轨迹都停在 Schema，不代表下一训练块应使用 60% Schema 数据。高频错误可能来自同一个阻塞点，也可能已经被少量高质量样本修复。采样比例需要结合 held-out gap、阻塞程度和新颖性。

### 8.2 去重

Replay 样本至少按以下信息去重：

```text
normalized_state_hash
action_type
error_signature
target_capability
source_task_family
```

同一轨迹的连续后果不能被当作多个独立能力缺口。

## 9. PGRT 控制循环

```text
完成一次 Protocol Warm-up
        |
        v
物化训练块 k 的 mixed_train.jsonl
        |
        v
Swift LoRA 训练 300-500 steps
        |
        v
运行 Diagnostic + Held-out Probe
        |
        v
计算能力桶 gap、置信度和回退
        |
        v
低频运行 20-30 道完整 rollout
        |
        v
每条失败轨迹提取一个最早关键状态
        |
        v
客观纠正或教师纠正，并真实重放
        |
        v
更新 replay buffer 和有界采样权重
        |
        v
生成训练块 k+1
```

### 9.1 伪代码

```text
checkpoint = protocol_warmup()
weights = initial_mixture()

for block in 1..max_blocks:
    trainset = materialize_mix(replay, weights, seed=block)
    checkpoint = swift_train(checkpoint, trainset)

    probe_result = run_and_score_probes(checkpoint)
    rollout_result = sparse_rollout_if_due(checkpoint)
    critical_states = extract_earliest_failures(rollout_result)
    verified_corrections = correct_and_replay(critical_states)

    replay.add(verified_corrections)
    weights = bounded_update(probe_result, replay)

    if should_stop(probe_result, heldout_history):
        break
```

## 10. 教师与 Verifier

### 10.1 不需要教师的部分

以下问题优先由程序解决：

- JSON 和 Action Schema。
- 状态转换合法性。
- 命令是否执行成功。
- 产物是否存在、字段是否正确。
- 可程序化硬约束。
- 修改后是否完成最小复跑。

### 10.2 需要教师的部分

教师只接收高价值歧义状态：

- 算法方向是否偏离任务结构。
- 错误的根因而不是表面 traceback。
- 当前修改是否解决最早关键问题。
- 一步或两步纠正是否适合 4B 学生学习。

教师输出必须通过本地重放，不能仅凭文本合理性进入训练集。

### 10.3 与 ACD 的关系

PGRT 和自适应约束蒸馏（ACD）解决不同问题：

| 方法 | 核心问题 | 输出 |
|---|---|---|
| PGRT | 当前缺什么、训练预算投到哪里 | 能力权重、关键失败状态、训练混合 |
| ACD | 教师指导怎样成为可验证且可退火的监督 | 极简约束、纠正动作、内化样本 |

PGRT 可以独立使用客观纠正样本；当关键失败需要教师策略指导时，ACD 作为 replay 生产模块接入。实验上应先建立 PGRT 基线，再增加 ACD，以区分“更好的数据分配”和“教师约束内化”各自的贡献。

## 11. 数据与评估隔离

使用三套严格隔离的数据：

| 数据集 | 用途 | 是否产生训练数据 |
|---|---|---:|
| Diagnostic/Probe Pool | 发现能力缺口和构造纠正 | 是 |
| Held-out Validation | 调权、选 checkpoint、早停 | 否 |
| Final Benchmark | 最终能力报告 | 永久否 |

最终 Benchmark 不参与：

- Probe 权重更新。
- Prompt 或规则修改。
- replay 样本生成。
- 教师审校。
- checkpoint 选择。

Benchmark 暴露的抽象失败类型只能在全新任务上重新构造，不能把原题、答案、轨迹或 verifier 变成训练数据。

## 12. Swift 4.3.1 落地

### 12.1 控制器文件

建议实现：

```text
agentic_training/pgrt/
├── README.md
├── configs/pgrt_v1.json
├── probes/
├── scripts/run_probes.py
├── scripts/score_probes.py
├── scripts/run_sparse_rollout.py
├── scripts/extract_critical_states.py
├── scripts/build_mixture.py
├── scripts/run_pgrt.py
└── data/block_state.json
```

为兼容当前仓库，第一版也可以先保留 `run_prt.py` 文件名，在控制器稳定后统一迁移；不要同时维护 PRT 和 PGRT 两套实现。

### 12.2 Swift 职责

Swift 继续负责：

- LoRA 和双卡 DDP。
- Assistant-only loss mask。
- Checkpoint 和训练恢复。
- SwanLab/TensorBoard 记录。
- 固定 `mixed_train.jsonl` 的训练。

PGRT 控制器在 Swift 进程外负责测量和物化下一训练块，不在 DDP 训练过程中热修改 Sampler。

### 12.3 推荐训练参数

从上一块 LoRA Adapter 继续：

```text
learning_rate: 5e-6 ~ 1e-5
training block: 300 ~ 500 steps
effective global batch: 16
max blocks: 3 ~ 4
max_grad_norm: 1.0
```

每个训练块保存：

```text
mixed_train.jsonl
mixture.json
probe_result.json
sparse_rollout_manifest.json
replay_additions.jsonl
checkpoint_ref.json
```

## 13. 当前实现状态

截至本报告日期，仓库中已经存在：

- 固定 Agent Schema 和 system prompt。
- Protocol Warm-up 数据与 Swift LoRA 训练脚本。
- 广分布稳定 replay seed。
- 学生真实 rollout、教师审校和干净工作区重放代码。
- 私有 verifier 和独立 Benchmark。
- 历史 SFT、Benchmark 和教师修复结果。

尚未存在或尚未形成完整闭环：

- `run_probes.py`。
- `score_probes.py`。
- 六个能力桶的正式 Probe 池。
- 有界权重更新器。
- `mixed_train.jsonl` 物化器。
- PGRT 训练块控制器和状态恢复。
- PGRT 相对固定混合 SFT 的 held-out 对照实验。

因此，PGRT 当前是有历史证据支撑的设计方案，而不是已经完成并验证的方法实现。技术报告、实验记录和 README 必须保留这一状态差异。

## 14. 停止条件

满足任一条件时停止 PGRT：

- Held-out 综合分数连续两次提升不足 1 个百分点。
- Diagnostic Probe 提升但 held-out 不提升。
- 任一核心能力回退超过 2 个百分点。
- 新失败中低频长尾超过 70%，继续定向 replay 收益有限。
- 达到预设协议、修复、约束和任务完成率门槛。
- Replay 新增样本高度重复，novelty 持续低于门槛。

停止 PGRT 不等于模型已经具备完整长程 Agent 能力。之后可以进入 ACD、Reasoning RL 和 Agentic RL。

## 15. 核心指标

| 层级 | 指标 |
|---|---|
| Probe | 各能力桶通过率、置信区间、样本覆盖 |
| 协议 | JSON 合法率、Action 合法率 |
| 进展 | 核心求解进入率、平均有效阶段深度 |
| 修复 | 最早关键错误识别率、有效修改率、复跑率 |
| Replay | 新颖性、重复率、来源比例、样本利用率 |
| 结果 | 产物完整率、公开和私有 verifier 通过率 |
| 稳定性 | 旧能力回退、held-out 提升、块间波动 |
| 成本 | 每个提升点所需 rollout、教师调用和训练 token |

PGRT 的核心收益应同时表现为更高 held-out 能力和更低数据生产成本，不能只报告训练 Probe 分数。

## 16. 对照实验

| 实验组 | 目的 |
|---|---|
| 固定混合 SFT | 当前基线 |
| 仅 Probe 调权，无完整 rollout | 判断稀疏轨迹检查的作用 |
| 仅失败 replay，无 Probe 调权 | 判断 Probe 诊断的作用 |
| PGRT 无稳定历史 replay | 判断遗忘风险 |
| PGRT 无有界权重 | 判断训练分布震荡 |
| 完整 PGRT | 主方法 |
| PGRT + ACD | 判断教师约束内化的增益 |

所有主结果使用按基础任务或算法族隔离的 held-out 数据，并至少报告三个随机种子或明确说明单次运行限制。

## 17. 主要风险与控制

### 17.1 Probe 过拟合

控制：题面和数值轮换，Diagnostic/Held-out 分离，完整 rollout 验证迁移。

### 17.2 能力桶划分过细

控制：第一版只保留六个桶；一个桶没有稳定评分器时不继续拆分。

### 17.3 高频错误支配训练

控制：使用 gap 和 blocking 等优先级，不复制错误频率；单桶上限 35%。

### 17.4 Replay 导致遗忘或模板化

控制：保留 55% 稳定历史样本，按任务族去重，持续测量 held-out 回退。

### 17.5 教师修正不可执行

控制：所有纠正必须在干净工作区重放；不能重放的样本不进入训练集。

### 17.6 把 PGRT 误写成已实现算法

控制：在控制器、Probe 池和对照实验完成前，文档状态保持“设计/部分基础设施”。

## 18. 总体训练路线

```text
Protocol Warm-up
        |
        v
PGRT：诊断能力缺口、分配监督预算、建立稳定策略基础
        |
        v
ACD：将高价值教师指导从上下文蒸馏到参数
        |
        v
Reasoning RL：强化短程可验证推理与算法结果
        |
        v
Agentic RL：优化真实环境中的长程动作策略
```

PGRT 的价值不在于无限循环 SFT，而在于以最低诊断成本持续校准训练数据分布。当 Probe 已无法发现稳定的大能力缺口、稀疏 rollout 主要剩余长程策略问题时，应及时停止 PGRT，转入更适合的蒸馏或 RL 阶段。

## 19. 第一版实现顺序

1. 固化六个能力桶定义和统一 Probe Schema。
2. 每桶实现 20 个可客观评分的最小 Probe。
3. 实现 `run_probes.py` 和 `score_probes.py`。
4. 在当前 checkpoint 上建立第一份能力画像。
5. 实现有界权重更新与 `mixed_train.jsonl` 物化。
6. 完成一个 300 至 500 step Swift 训练块。
7. 运行 held-out Probe 和 20 至 30 道完整 rollout。
8. 实现最早关键状态提取和 verified replay 入库。
9. 连续运行 3 至 4 个训练块并执行早停。
10. 与固定混合 SFT 做 held-out 和成本对照。
11. PGRT 基线成立后接入 ACD，避免同时改变数据分配和教师算法而无法归因。

## 20. 参考资料

1. Chijiwa et al. *Portable Reward Tuning: Towards Reusable Fine-Tuning across Different Pretrained Models*. 2025. <https://arxiv.org/abs/2502.12776>
2. Ross et al. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. 2011. <https://arxiv.org/abs/1011.0686>
3. Schaul et al. *Prioritized Experience Replay*. 2016. <https://arxiv.org/abs/1511.05952>
4. Jiang et al. *Prioritized Level Replay*. 2021. <https://proceedings.mlr.press/v139/jiang21b.html>
5. Kotha and Liang. *Replaying Pre-Training Data Improves Fine-Tuning*. 2026. <https://arxiv.org/abs/2603.04964>
