# TierPO：层级条件策略优化

> 英文名：Tier-Conditioned Policy Optimization
> 简称：TierPO
> 中文名：层级条件策略优化
> 直观解释：面向 Agentic RL 的“因材施教”式策略优化
> 状态：探索性算法设计，尚未经过完整实验验证

## 摘要

标准 GRPO、DAPO 或多奖励 RL 通常为同一问题采样一组 rollout，将格式、正确性、约束、质量和效率等指标加权为一个标量，再在整组回答之间计算相对优势。这种做法默认所有回答处于相近能力阶段，也默认同一套奖励对所有回答都有同样的教学价值。

Agent 轨迹并不满足这一假设。Schema 非法、动作合法但没有推进、程序已运行但不可行、结果正确、结果达到强基线，是性质不同的学习阶段。低阶段回答同时面对正确性、最优性和效率奖励，往往得不到清晰方向；高阶段回答持续获得基础格式奖励，也难以进一步拔高。平均奖励可能上升，但各项能力都只学到一点。

TierPO 先依据确定性证据判断每条轨迹达到的能力层级，再启用该层对应的基础目标、拔高目标和同层比较。低层回答只学习跨过下一道关键门槛；高层回答与其他高质量回答竞争目标值、鲁棒性和执行成本。层级不是模型或任务的永久标签，而是当前策略、当前任务和当前 rollout 的动态状态。

TierPO 包含四个核心机制：

1. **不可补偿的层级门槛**：高层核心能力不能被低层辅助指标抵消。
2. **层级条件奖励**：不同层只激活与当前学习阶段有关的指标。
3. **基础/拔高双标尺**：每层同时保留可学习信号和区分上限。
4. **同层局部 Advantage**：跨层鼓励阶段跃迁，同层促进精细竞争。

## 1. 名称选择

推荐使用 **TierPO**，正式全称为 **Tier-Conditioned Policy Optimization**。

- `Tier` 表示由客观门槛定义的能力层，而不是主观成绩标签。
- `Conditioned` 表示奖励、比较对象和学习难度都以当前层级为条件。
- `Policy Optimization` 表示它可以建立在 GRPO、DAPO、RLOO、REINFORCE++ 等底层目标之上。

不建议只写 `TPO`，因为缩写过短且已有多种含义；`TierPO` 更容易识别。也不建议改成 `FPO` 或 FrontierPO：近期已有多项 frontier-guided curriculum 与 policy optimization 工作，容易与“学习前沿采样”混淆。`CPO`、`APO`、`SPO` 也分别与 constrained、adaptive 和 stratified 等大量既有方法重叠。

`TCPO` 虽然是 Tier-Conditioned Policy Optimization 的自然首字母缩写，但已经被 EMNLP 2025 的 Thought-Centric Preference Optimization 使用。仓库内部可以把 `tcpo` 作为模块名，但对外方法名仍建议使用 `TierPO`，避免论文检索、代码仓库和实验表格发生歧义。

TierPO 的核心不只是课程采样，也不是简单分段奖励，因此“层级条件策略优化”比“前沿策略优化”更准确。

## 2. 研究假设

TierPO 验证以下假设：

> 当同一问题的 rollout 分布在不同完成阶段时，使用动态能力层级、阶段条件奖励和同层局部比较，能否比二值奖励或平坦多指标奖励更高效地提升小模型 Agent？

需要分别回答：

1. 低层回答是否更容易跨入下一层；
2. 正确回答是否继续提高质量，而不是停留在“能完成”；
3. 是否减少格式进步掩盖核心求解不变的假提升；
4. 是否降低全错、全对或奖励同值造成的零梯度组；
5. 是否在 held-out 任务族上保持收益；
6. 收益究竟来自层级顺序、层内奖励，还是任务采样。

## 3. “分班”类比的边界

TierPO 可以类比学校的因材施教，但不能把 rollout 当成具有永久身份的学生。

- 同一个模型在不同任务上可能处于不同 Tier。
- 同一个任务随策略更新会从困难区进入学习区，再进入熟练区。
- 同一个 rollout 只能反映当次策略行为，不能永久决定后续采样。
- 分层应按固定窗口更新，不能随单个 batch 高频抖动。

因此 TierPO 是**动态能力路由**：根据当前证据，把训练信号路由到最需要改进的能力，而不是静态地把模型拆成多个班级或多个独立策略。

## 4. 能力层级

第一版保持五层，避免标签过细：

| Tier | 客观状态 | 下一关键门槛 | 本层拔高方向 |
|---|---|---|---|
| T0 | Action Schema 或协议不合法 | 生成合法、可执行的动作 | 减少冗余字段和协议抖动 |
| T1 | 动作合法，但没有形成核心求解或必要产物 | 选择能推进任务的动作，进入核心实现 | 减少无效 read/run 和重复动作 |
| T2 | 已运行核心程序或产生结果，但结果错误、缺失或违反约束 | 完整、可行、满足公开硬约束 | 减少违反量、残差和修复轮数 |
| T3 | 结果正确、完整并满足公开硬约束 | 达到任务质量基线 | 提高误差、目标值、稳定性和鲁棒性 |
| T4 | 正确结果达到预设质量基线 | 保持正确性的同时进一步优化 | 与强基线竞争质量、成本和轨迹效率 |

层级由确定性证据决定：Schema、Harness 事件、声明式公开硬约束、任务族 verifier 和可复现指标。文风、报告长度或主观“像不像正确答案”不能决定 Tier。

层级必须满足不可补偿性：

```text
T3 的普通正确解 > T2 中格式漂亮但不可行的解
T2 中接近可行的解 > T1 中报告完整但未生成结果的解
```

## 5. 每层的基础与拔高双标尺

每层只启用两个局部分数：

- `b_t`：基础分，衡量是否接近下一道关键门槛；
- `h_t`：拔高分，衡量该层内部的高质量差异。

示例：

| Tier | 基础分 `b_t` | 拔高分 `h_t` |
|---|---|---|
| T0 | JSON 可解析比例、必需字段完整度 | 单次稳定通过协议、无额外字段 |
| T1 | 是否产生新证据、是否建立核心脚本 | 有效动作比例、到达核心求解的步数 |
| T2 | 主键覆盖、约束满足比例、违反量 | 残差、可行裕度、最小修复轮数 |
| T3 | 正确性和质量基线完成度 | 目标函数、验证误差、稳定性 |
| T4 | 保持强基线和硬约束 | 相对强基线收益、token 和工具成本 |

局部质量不使用平坦加权。先判断基础门槛是否通过，再启用拔高信号：

\[
q_i = b_i + \mathbb{1}[b_i \ge \tau_t]\lambda_t h_i
\]

其中 `τ_t` 是本层基础门槛，`λ_t` 是拔高权重。基础尚未通过时，困难指标不能补偿基础失败；基础通过后，拔高指标才参与同层竞争。

无法可靠计算的指标应为空，而不是为了制造方差编造分数。若一层没有任何可验证局部差异，该层只保留层级跃迁信号。

## 6. 动态奖励难度

每个任务族和 Tier 维护基础门槛近期通过率的指数滑动平均：

\[
p_{f,t} \leftarrow (1-\eta)p_{f,t} + \eta \bar{g}_{f,t}
\]

拔高权重根据掌握度平滑变化：

\[
\lambda_{f,t}=\operatorname{clip}\left(
\frac{p_{f,t}-p_{low}}{p_{high}-p_{low}},0,1
\right)
\]

建议初始使用 `p_low=0.3`、`p_high=0.8`。

```text
基础普遍不会       -> 主要优化 b_t
基础开始出现分化   -> b_t 与 h_t 同时提供信号
基础普遍掌握       -> 主要进行 h_t 的同层竞争
```

掌握度和奖励权重每 100 至 200 个 optimizer step 更新一次，并在一个窗口内冻结。不能根据当前 batch 临时选择最容易制造方差的指标，否则奖励会非平稳并容易被利用。

## 7. TierPO v0：标量奖励插件

为了低成本验证层级是否有价值，v0 不修改优势估计：

\[
R_i=T_i+\alpha\tilde q_i, \qquad 0<\alpha<1
\]

`q` 归一化到 `[0,1]`，建议 `α=0.2`。这样相邻 Tier 的全局顺序不会被层内质量推翻。

v0 优点：

- 只需自定义 reward function；
- 可以直接复用 GRPO/DAPO 训练器；
- 易于与二值奖励和平坦加权奖励比较。

v0 局限：

- 整组归一化仍会让跨层方差淹没同层细节；
- 某个 Tier 只有一个样本时没有真正的同层竞争；
- 本质上仍是一个标量奖励，只完成了 TierPO 的一半。

## 8. TierPO v1：分层 Advantage

完整版本将跨层跃迁与同层竞争拆开：

\[
A_i=A_{tier,i}+\beta_{T_i}A_{local,i}
\]

### 8.1 跨层 Advantage

`A_tier` 只依据 Tier 计算，鼓励回答跨过关键门槛。可以使用组内层级 rank 或 leave-one-out tier baseline。

### 8.2 同层 Advantage

只在同一 rollout group 的同 Tier 样本之间标准化局部质量：

\[
A_{local,i}=\frac{q_i-\mu(q\mid T_i)}
{\sigma(q\mid T_i)+\epsilon}
\]

同 Tier 样本少于 2 条，或局部质量没有可靠方差时，令 `A_local=0`，不能强造排序。

局部 Advantage 应裁剪到有界区间，例如 `[-1,1]`；`β_t` 初始可取 `0.1–0.25`，确保跨层跃迁仍是主信号。

### 8.3 为什么不能只做多奖励归一化

即使分别归一化格式、正确性、约束和质量奖励，再加权求和，所有回答仍共享同一目标集合。TierPO 的不同之处是：

- 低层回答的高难指标根本不激活；
- 高层回答的基础指标只作为门槛，不再持续占据梯度；
- 局部 baseline 只来自同层回答；
- 奖励难度随掌握度而变化。

## 9. 全错、全对与孤立层

### 9.1 全错组

如果所有回答停留在 T2，但约束违反量不同，可以使用 `b_t` 形成可验证差异。如果全部停在 T0/T1 且没有可靠进展证据，应将该任务路由到 PGRT、教师修正或 verified replay，而不是在 RL 中选出一个“相对没那么错”的答案强行奖励。

### 9.2 全对组

如果全部达到 T3/T4，则只比较误差、目标值、鲁棒性和轨迹成本。若成功解之间没有可靠差异，跳过该组比使用文风奖励更科学。

### 9.3 同 Tier 只有一个回答

该回答只使用 `A_tier`。不要跨任务随意比较原始目标值，因为不同任务的误差和成本尺度不可直接比较。任务族历史统计只能用于采样和奖励权重，不应未经校准地替代同题 baseline。

## 10. 任务采样

每个任务族维护当前策略的成功率：

```text
困难区：p < 0.2
学习区：0.2 <= p <= 0.8
熟练区：p > 0.8
```

MVP 建议采样比例：

```text
困难区 20% / 学习区 65% / 熟练区 15%
```

学习区最容易产生有区分度的 rollout group，是主要梯度来源。困难区用于扩展边界，但连续全错的题应进入 replay/SFT 支路；熟练区用于防遗忘并优化成功解质量。

TierPO 的任务采样与层级奖励职责不同：采样决定“教什么题”，层级条件奖励决定“当前回答应该学什么”。实验中必须分别消融。

## 11. 框架无关架构

TierPO 核心不能写死在某个训练框架里。建议建立：

```text
agentic_training/rl/tierpo/
├── types.py              # TierEvidence、TierScore、AdvantageResult
├── scorer.py             # 从 Harness 证据确定 tier/b_t/h_t
├── reward.py             # v0 标量奖励
├── advantage.py          # v1 分层 Advantage
├── curriculum.py         # EMA 掌握度、奖励难度和任务采样
├── state_store.py        # 可恢复的窗口统计
├── metrics.py            # 跃迁率、局部方差、零梯度组等日志
├── adapters/
│   ├── swift.py
│   ├── trl.py
│   └── verl.py
└── configs/tierpo_v0.yaml
```

框架无关输入输出：

```python
evidence = HarnessEvidence(
    task_id=...,
    task_family=...,
    terminal_status=...,
    schema_passed=...,
    successful_runs=...,
    public_constraints=...,
    quality_metrics=...,
    action_count=...,
    token_count=...,
)

score = scorer.evaluate(evidence)
# score.tier
# score.base_score
# score.stretch_score
# score.local_quality
# score.evidence
```

Harness 只返回公开、可复现证据。隐藏答案、私有 verifier 源码和检查细节不进入下一轮模型输入；训练侧只读取落盘的评分结果。

## 12. 与当前 Harness 的连接

```text
同一 task_id 采样 G 个独立 episode
        ↓
SessionEnvironment.reset / step
        ↓
write / read / run / finish
        ↓
DockerBackend 或 BubblewrapBackend
        ↓
trajectory + quality_gate + artifact_checks
        ↓
TierPOScorer
        ↓
tier / b_t / h_t / evidence
        ↓
reward 或 hierarchical advantage
```

当前 Harness 已能稳定提供：

- Action Schema 与终止状态；
- 是否进入核心执行；
- 必需文件、字段、非空和有限数；
- 主键覆盖与唯一性；
- 数值类型、范围、列间关系和简单聚合约束；
- 轨迹长度、动作数和修复次数。

正式 TierPO 仍需为首批任务族增加少量确定性质量指标，例如残差、预测误差、目标值或相对基线差距。不要一次为 150 个子族实现复杂 verifier；先选 4–6 个容易客观验证的子族。

## 13. 框架落地比较

### 13.1 ms-swift：当前项目首选

ms-swift 已支持多轮 `MultiTurnScheduler`、`rollout_infos`、自定义 reward、LoRA、vLLM server 和 response loss mask。Harness 可以封装成 scheduler，完整轨迹评分通过 `rollout_infos` 传给 reward function。

- TierPO v0：只需 scheduler、reward 和 sampler 插件。
- TierPO v1：第一版使用单个组感知 reward 插件直接计算零均值的 `A_tier + βA_local`，并设置 `scale_rewards=none`，避免 Trainer 再按组标准差缩放。训练器仍会执行组均值中心化，但预计算 Advantage 已为零均值，因此数值保持不变；必须用固定小 batch 单元测试锁住这一行为。
- 优点：当前环境和训练脚本已经使用 swift，迁移成本最低。
- 优点：多轮 Scheduler 可以原样承接模型直接输出动作 JSON 的协议，并为环境反馈设置 response loss mask。
- 风险：这种实现把预计算 Advantage 通过 reward 接口送入 Trainer，语义上是适配层；核心公式必须保留在框架无关模块，且固定 ms-swift 版本。

参考：[ms-swift Multi-turn Training](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/GRPO/DeveloperGuide/multi_turn.md)

### 13.2 Hugging Face TRL：标准工具型 Agent 的轻量备选

TRL 的 `GRPOTrainer` 支持自定义同步/异步 reward、`trainer_state`、PEFT、工具、`rollout_func` 和实验性的 `environment_factory`。它是普通 Python Trainer 结构，适合子类化后替换 group reward/advantage 计算。

- TierPO v0/v1：自定义 reward 可以访问整组 completions 和 `trainer_state`，适合实现动态课程；`scale_rewards=none` 时仍做组均值中心化，但不除以组标准差。
- Harness：标准 tool-call 协议可直接通过 `environment_factory`；本项目的原生动作 JSON 协议则需要自定义 `rollout_func`。
- 优点：Trainer 代码易读、PEFT 与独立 vLLM server 配置直接。
- 风险：自定义 rollout 和环境接口仍在快速演进；为保留现有 Harness 协议而增加的 logprob、history 和 loss-mask 适配工作高于 ms-swift。

参考：[TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)、[TRL OpenEnv](https://huggingface.co/docs/trl/openenv)

### 13.3 veRL：验证有效后的规模化实现

veRL 提供多轮 rollout、工具接口和分布式 Reward Loop，更适合将 TierPO advantage、reward manager 和异步环境做成训练系统组件。

- TierPO v0/v1：都能实现，v1 的 advantage 介入比纯插件框架自然。
- 优点：训练、rollout、reward 资源解耦，便于扩展到多节点。
- 风险：工程和资源配置明显更重，不适合作为双 4090 的第一版。

参考：[veRL Multi-turn Rollout](https://verl.readthedocs.io/en/v0.4.x/sglang_multiturn/multiturn.html)、[veRL Reward Loop](https://verl.readthedocs.io/en/latest/advance/reward_loop.html)

### 13.4 slime：适合复杂异步 Agentic RL，不适合当前 MVP

slime 支持自定义生成函数、完整多轮工具/沙箱循环、自定义 reward 和数据缓冲，Agent 轨迹可以作为数据生成工作流接入。

- 优点：对长尾异步 Agent rollout 和复杂生成逻辑很灵活。
- 风险：Megatron + SGLang 栈更重，双卡 4B 的研究初版没有必要承担这部分复杂度。

参考：[slime Multi-turn Adaptation](https://github.com/THUDM/slime/blob/main/docs/en/get_started/quick_start.md)

### 13.5 推荐路线

```text
当前项目 v0/v1 首版：ms-swift + 单个组感知 TierPO reward/advantage 适配器
需要原生注册自定义 Advantage：迁移到 veRL
改用标准 tool-call Agent 协议：可选择 TRL
大规模异步 Agent 工作负载：再考虑 slime
```

这条路线不会把核心算法锁死在 swift，同时避免一开始为两张 4090 引入过重的分布式系统。

当前项目即使直接实现完整的分层 Advantage v1，也首选 **ms-swift**：现有模型协议、Harness、多轮上下文和 loss mask 都能原样复用。TierPO 核心先输出组内零均值 Advantage，由唯一的 reward 插件返回，并关闭标准差缩放；严禁再叠加其他 reward function。若该适配方式验证有效、后续需要把 Advantage 作为训练器的一等算法组件，再迁移到 veRL 的注册式 advantage estimator。

## 14. 双 4090 的 MVP

第一阶段只选择 4–6 个确定性强的任务族：

```text
数值求根/线性方程：残差可计算
表格预测：公开验证切分可计算
最短路/最大流：可行性和目标值可计算
背包/集合覆盖：约束和目标值可计算
小规模调度：互斥、先后和 makespan 可计算
```

建议配置：

| 参数 | 建议 |
|---|---|
| 模型 | Protocol Warm-up/PGRT 后的 4B checkpoint |
| 训练 | LoRA rank 16 |
| GPU 0 | Trainer |
| GPU 1 | vLLM 或 SGLang rollout server |
| Group size | v0 先 4；v1 尽量 6–8 |
| 最大轮数 | 6–8 |
| 学习率 | `5e-7` 至 `1e-6` |
| KL | `0.01` 起步 |
| reward scaling | v0 用 `none`；v1 使用自定义 advantage，避免再次组内缩放 |
| Smoke test | 20–50 optimizer steps |
| 第一轮 | 100–300 optimizer steps |
| 掌握度窗口 | 100–200 steps 更新一次 |

v1 需要更多同层样本，`G=4` 时常出现某个 Tier 只有一个回答。显存不足时，不要用跨任务未校准分数代替同层比较；可以分两次生成同题 rollout，再合并为一个逻辑 group。

## 15. 实现步骤

### 阶段 A：离线评分验证

1. 对现有 checkpoint rollout 运行 `TierPOScorer`；
2. 人工抽查 tier、基础分、拔高分和证据；
3. 统计每层样本量、局部方差和孤立层比例；
4. 不训练模型，先验证奖励是否符合直觉。

### 阶段 B：TierPO v0

1. 接入 ms-swift 自定义 reward；
2. 只使用 `R=Tier+αq`；
3. 与二值奖励和平坦多指标奖励对照；
4. 运行 20–50 step smoke test，再运行 100–300 step。

### 阶段 C：TierPO v1

1. 在框架无关模块中实现 hierarchical advantage，并通过 ms-swift 单一 reward 插件返回组内零均值结果；
2. 增加基础/拔高动态权重；
3. 设置 `scale_rewards=none`，用合成 group 单元测试验证 Trainer 没有改变预期 Advantage；
4. 固定任务和 token 预算，与 v0 严格比较；
5. v1 有稳定收益后再考虑 veRL 原生 advantage estimator 和规模化。

## 16. 最小对照实验

| 实验 | 奖励/优势 | 研究目的 |
|---|---|---|
| A | 正确/错误二值奖励 | 标准基线 |
| B | 多指标平坦加权 | 检验能力混杂问题 |
| C | `Tier + αq` | 验证不可补偿层级 |
| D | 分层 Advantage，固定 `λ` | 验证同层竞争 |
| E | 分层 Advantage，动态 `λ` | 验证因材施教式难度调整 |

所有实验保持相同初始 checkpoint、任务、随机种子、rollout 数、token/step 预算、Harness、采样温度和底层 policy loss。

第一轮建议：

```text
训练任务：30–50 道，4–6 个任务子族
同族验证：10–20 道新题
邻族泛化：10–20 道未训练相邻子族
随机种子：至少 2 个
```

## 17. 关键指标

不能只报告平均 reward。至少记录：

```text
Action Schema 合法率
T0→T1、T1→T2、T2→T3、T3→T4 转化率
各 Tier 占比和停留时间
各 Tier 基础/拔高分均值与方差
同层样本不足比例
零方差 group 比例
完整任务成功率
T3/T4 条件下的平均质量
有效动作数、工具调用数和 token 数
KL、entropy、clip ratio、梯度范数
同族 held-out 和相邻子族成绩
```

TierPO 有效至少需要同时满足：

1. T2→T3 转化提高；
2. T3/T4 条件质量不下降；
3. T0/T1 比例不反弹；
4. held-out 和相邻任务族存在收益；
5. 不是依靠更长轨迹或更多工具调用换取表面提升；
6. 动态双标尺优于固定层内奖励，而不只是训练更久。

## 18. 风险与停止条件

主要风险：

- Tier 判定错误会把训练信号路由到错误目标；
- 任务族 verifier 尺度不一致会污染局部质量；
- Tier 高频变化导致非平稳；
- 低层局部奖励可能被 reward hacking；
- 高层效率奖励可能诱导模型省略必要步骤；
- 同层样本过少导致 v1 退化为纯 tier reward。

停止或回滚条件：

```text
Schema 合法率明显下降
完整成功率连续两个评估窗口下降
T3/T4 质量下降而平均 reward 上升
零方差或孤立 Tier 组持续过高
KL、clip ratio 或梯度范数持续异常
出现通过局部指标规避核心约束的行为
```

## 19. 当前结论

TierPO 不应被定义为“给不同分数设置不同权重”，而应定义为：

> 根据轨迹当前达到的能力层级，动态选择下一学习门槛、同层比较对象和奖励难度，并以跨层跃迁与同层竞争共同优化策略。

`Tier + αq` 适合作为低成本 v0，但不能代表完整方法。真正体现“因材施教”的 TierPO v1，必须包含层级条件奖励、基础/拔高双标尺、同层局部 Advantage 和低频动态掌握度更新。
