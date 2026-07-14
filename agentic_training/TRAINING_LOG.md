# DualThink MMAgent 训练日志

> 更新时间：2026-07-15
> 当前状态：SFT3 定向 LoRA 正在两张 RTX 4090 上训练
> 当前学生模型：Qwen3.5-4B + LoRA
> 当前方法主线：PGRT（Probe-Guided Replay Tuning）+ ACD（Adaptive Constraint Distillation）

本文记录项目从最初的数据探索，到 Agent 协议设计、SFT1 协议冷启动、SFT2 广分布训练、独立 Benchmark、SFT3 定向数据构建和当前训练的完整过程。它不仅记录成功结果，也记录被放弃的设计、失败训练和由此得到的工程结论。

## 1. 项目目标

项目最初想解决的问题是：能否让一个本地 4B 模型不仅回答数学建模问题，还能像 Coding Agent 一样在真实环境中完成长程任务。

目标 Agent 需要具备以下闭环能力：

1. 理解中文问题、数据文件和硬约束。
2. 根据当前状态决定下一步，而不是一次性生成整份答案。
3. 编写 Python 代码并让 Harness 执行。
4. 根据真实 stdout/stderr 定位错误。
5. 读取相关源码、修改代码并最小化复跑。
6. 检查输出 Schema、数据完整性、硬约束和结果质量。
7. 只基于真实执行证据生成最终报告。

最终系统不是单独的语言模型，而是：

```text
4B 学生模型
  + 动作协议
  + 本地 Harness
  + 工作摘要 Memory
  + 数据与私有评估隔离
  + 后续 PGRT / ACD / Reasoning RL / Agentic RL
```

## 2. 总体时间线

| 阶段 | 时间 | 主要产物 | 核心结论 |
|---|---|---|---|
| 竞赛题探索 | Git 建库前 | MMBench 文本题筛选、中文化、方法分类 | 竞赛题过于开放，缺少可执行数据和确定性评分，不适合直接训练 4B Agent |
| 本地任务集 | 2026-07-09 | 60 道 LAO 中文合成任务 | 必须把模型可见题面与私有评估数据分离 |
| Agent 协议收敛 | 2026-07-09 至 07-11 | JSON Action、Observation、Summary Schema | 模型负责决策，Harness 负责确定性事实和上下文管理 |
| SFT1 协议冷启动 | 2026-07-11 | 1,380 条短轨迹样本 | 协议可以学会，但小规模模板数据不足以代表真实 Agent 能力 |
| SFT2 广分布训练 | 2026-07-12 至 07-13 | 500 题、50 族、4,160 样本、checkpoint-468 | 真实 rollout + 教师修正 + 本地重放可显著扩展能力分布 |
| 独立 Benchmark | 2026-07-13 至 07-14 | 90 题分级评估与六维报告 | 主要瓶颈是核心求解推进、修复闭环、复杂约束和证据化报告 |
| 方法重构 | 2026-07-14 至 07-15 | PGRT 与 ACD 技术方案 | 不再无限执行全量 SFT Loop，改为一次预热、探针引导回放、约束蒸馏和后续 RL |
| SFT3 定向数据 | 2026-07-14 | 600 题、548 条通过轨迹、4,500 样本 | 用学生真实失败分布构建训练数据，但严格隔离原 Benchmark |
| SFT3 当前训练 | 2026-07-15 | 双卡 LoRA，目标 508 step | 使用更低学习率继续训练，完成后必须以 rollout 指标而非单一 loss 判断效果 |

## 3. 阶段零：从竞赛题到可执行任务

### 3.1 最初的数据方向

项目最初研究了 `usail-hkust/LLM-MM-Agent` 中的 MMBench 数学建模题，并做过以下处理：

- 下载数据并跳过图片、多模态题，只保留纯文本题。
- 从英文原文重新生成中文题面。
- 按线性规划、整数规划、预测、图论、调度等方法分类。
- 过滤没有数据、没有具体参数、无法直接运行代码的开放题。
- 进一步聚焦组合优化、预测后决策、表格机器学习、图与路径、调度资源分配五类。

### 3.2 为什么没有继续直接使用竞赛题

筛选后仍发现大量竞赛题存在以下问题：

- 题目要求“建立一个合理模型”，但没有唯一可验证答案。
- 数据附件缺失或依赖外部背景知识。
- 同一道题包含多个松散子问题。
- 评价依赖论文质量，而不是程序化指标。
- 对 4B 模型而言，题目跨度过大，不利于建立稳定的动作闭环。

因此项目做了第一次关键转向：不把公开竞赛题直接当训练集，而是构建有公开输入、隐藏答案、明确输出契约和可重复评分的本地任务。

早期 MMBench 派生数据后来从活动目录清理，不再进入当前训练数据。当前训练主线使用的是本项目生成并执行验证的中文合成任务。

## 4. 阶段一：60 道本地 AutoML + 运筹优化任务

### 4.1 数据结构

初始任务集位于 `data/local_automl_or_tasks/`，共 60 道中文任务，每类 12 道：

| 类别 | 数量 |
|---|---:|
| 预测后决策 | 12 |
| 表格机器学习 | 12 |
| 组合优化 | 12 |
| 图论、网络与路径 | 12 |
| 调度、排程与资源分配 | 12 |

每道题都采用公开测试区和私有评估区分离：

```text
problems/LAO_xxx/
├── test/
│   ├── test.json          # 模型可见题面
│   └── data/*.csv         # 模型可见输入
└── benchmark/
    ├── benchmark.json     # 评估配置
    └── private/*          # 隐藏真值或约束参考
```

这些数据是由项目脚本按固定随机种子合成的，不是从真实企业或竞赛中下载的数据。它们的作用是建立可控、可复现的 Agent 训练与评估环境。

### 4.2 得到的结论

这一阶段建立了三个后续一直保留的原则：

1. 模型只能看到 `test/`，不能知道私有 Benchmark 的存在和内容。
2. 题目必须明确输入文件、字段、约束和输出文件。
3. 训练任务和评估器必须分离，不能把隐藏答案或 verifier 结果放入模型上下文。

## 5. 阶段二：从标签式推理到 JSON Agent 协议

### 5.1 被放弃的早期格式

最初计划使用：

```text
<qthink> -> <dthink> -> <code> -> <verify> -> <report>
```

随后发现这种格式存在明显问题：

- `qthink` 与 `dthink` 职责重叠。
- `verify` 如果只输出文字，不能真正验证代码和约束。
- 长代码会让单轮输出过重，不适合 4B 模型。
- 标签格式难以让 Harness 严格解析动作参数。
- 模型为了满足标签而输出大量形式化文字，反而削弱当前决策能力。

因此最终转为单轮一个 JSON Action 的 ReAct 风格协议。

### 5.2 当前动作集合

最终只保留五个必要动作：

| Action | 职责 |
|---|---|
| `code` | 创建不存在的新文件 |
| `read` | 仅在错误修复阶段读取相关源码 |
| `edit` | 根据失败 obs 和完整源码重写已有文件 |
| `run` | 执行命令，由 Harness 控制资源和超时 |
| `report` | 在主程序与自检均有成功证据后生成报告 |

没有单独保留 `inspect` 和 `verify`：

- 数据检查通过创建短小诊断代码并 `run` 完成。
- 验证通过创建自检代码并 `run` 完成。
- 源码读取只在报错修复时使用 `read`，避免常规轮次重复注入长源码。

### 5.3 单轮模型输入

```json
{
  "problem": {},
  "current_summary": {},
  "latest_obs": {},
  "source_context": {}
}
```

- `problem`：固定题面，可利用前缀缓存。
- `current_summary`：压缩的长期工作记忆。
- `latest_obs`：最近一次非读取动作的真实环境结果。
- `source_context`：仅在错误后主动读取源码成功时出现。

第一轮 `current_summary` 和 `latest_obs` 都是 `null`。模型需要在第一轮自行提炼 `goal` 和 `hard_constraints`。

### 5.4 Summary 设计

```json
{
  "goal": "最终目标",
  "hard_constraints": ["不能遗忘的硬约束"],
  "state": "带步骤编号的压缩进展",
  "files": [
    {
      "path": "solve.py",
      "description": "读取公开输入、求解并生成规定提交文件的主程序"
    }
  ]
}
```

模型只输出增量 `memory_update`，Harness 负责：

- 添加步骤编号。
- 合并近期状态。
- 登记模型声明的新建或修改文件。
- 保留文件用途描述。
- 压缩 stdout/stderr 的核心结果，但不伪造环境事实。

### 5.5 Observation 设计

环境观测被收敛为三个通用字段：

```json
{
  "action": "run",
  "ok": false,
  "results": {
    "cmd": "python solve.py",
    "exit_code": 1,
    "stdout": "原始文本",
    "stderr": "原始 traceback"
  }
}
```

没有再增加错误类型、错误摘要、source excerpt 等特异化标签。原因是这些信息会重复 stderr，并把 Harness 变成难以维护的规则系统。

### 5.6 模型与 Harness 的边界

模型负责：

- 选择动作。
- 选择算法与参数。
- 编写或修改代码。
- 根据真实结果决定是否继续修复、验证或报告。

Harness 负责：

- JSON Schema 校验。
- 文件和命令执行。
- 资源、超时和工作目录。
- 原样返回 stdout/stderr。
- Summary 合并和文件表维护。
- 可程序化的输出 Schema 与硬约束检查。

这一边界成为后续 SFT、TCD 和 Agentic RL 的统一接口。

## 6. 阶段三：SFT1 协议冷启动

### 6.1 训练目标

SFT1 的目标不是让 4B 模型掌握所有算法，而是让它进入可执行 Agent 状态空间：

- 稳定输出合法 JSON。
- 每轮只选择一个动作。
- 理解 `problem + summary + obs`。
- 学会基础的 `code -> run`。
- 失败后执行 `read -> edit -> run`。
- 有证据后才能 `report`。

### 6.2 数据构建

SFT1 使用前述 60 道 LAO 任务，真实执行生成：

| 数据 | 数量 |
|---|---:|
| 完整任务轨迹 | 60 |
| 微轨迹 | 720 |
| 单步或双步监督样本 | 1,380 |
| Train | 1,242 |
| Valid | 69 |
| Test | 69 |

按动作划分：

| Action | 样本数 |
|---|---:|
| `code` | 300 |
| `read` | 360 |
| `edit` | 360 |
| `run` | 300 |
| `report` | 60 |

数据按基础任务隔离划分，同一题的状态不会跨 train/valid/test。

### 6.3 数据质量与 Token

- Assistant 精确输出唯一率：95.65%。
- 归一化输出唯一率：91.96%。
- Valid/Test 与 Train 精确输出重合：0。
- 完整序列平均：2,394.52 token。
- 完整序列 P95：3,717.05 token。
- 完整序列最大：4,127 token。
- Assistant 目标平均：557.84 token。
- 全部样本均未超过 4,352 token 上限。

Loss mask 审计：

- 检查训练样本：1,242。
- 所有 system/user 前缀 token 均为 `-100`。
- 监督输出 token：687,279。
- 监督 token 占完整输入的 23.17%。
- 结论：训练只对 Assistant 输出计算 token-level cross-entropy loss。

### 6.4 训练尝试与失败记录

基础模型统一为：

```text
/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B
```

主要尝试如下：

| Run | 结果 | 结论 |
|---|---|---|
| `sft1_lora_r32_bs1` | 运行到 step 45 后结束 | 首次验证双卡 LoRA 与输出 mask，token acc 很快升高，但不能代表整条输出正确 |
| `sft1_lora_r32_bs2` | 启动后 OOM | 每卡 batch 2 在 4,096 长度下需要额外分配 5.09 GiB，4090 余量不足 |
| `sft1_lora_r32_swanlab` | 运行到 step 85 | 接入 SwanLab，继续观察到 token acc 接近 1，但发现固定格式 token 会抬高该指标 |
| `sft1_v2_r32_swanlab` | 运行到 step 15 | 切换 sequence acc 后指标更严格，同时暴露数据分布与训练速度问题 |
| `sft1_diverse_r32_swanlab` | 完成 234/234 step | 使用重建后的多样化 SFT1 数据，成为正式协议预热实验 |

SFT1 正式训练参数：

| 参数 | 值 |
|---|---|
| LoRA rank / alpha | 32 / 64 |
| LoRA dropout | 0.05 |
| 精度 | BF16 |
| GPU | 2 x RTX 4090 |
| 每卡 batch | 1 |
| 梯度累积 | 8 |
| 有效全局 batch | 16 |
| 最大长度 | 4,352 |
| 学习率 | 1e-4 |
| Epoch | 3 |
| 准确率 | Sequence-level |

正式训练结果：

- 总 step：234。
- 总耗时：约 2 小时 29 分钟。
- 最后训练 loss：0.00156。
- 最后训练 seq acc：0.7375。
- 最优验证 loss：0.0043956，出现在 step 150 附近。
- 对应验证 seq acc：0.4857。
- 最终验证 loss：0.0048724。
- 最终验证 seq acc：0.5000。

后续选择 step 150 附近的 SFT1 checkpoint 作为 SFT2 的协议预热起点。

### 6.5 SFT1 结论

正面结果：

- 模型能学习稳定的 JSON 与 Action 格式。
- Assistant-only loss 工作正常。
- 基础动作状态转换能够快速收敛。

局限：

- 60 道题和五类模板太窄。
- 极低 loss 和较高 seq acc 主要说明模型掌握了模板化协议，不等于具备广泛解题能力。
- token acc 容易被 JSON 标点、固定字段和常见代码片段抬高。
- sequence acc 对长代码又过于严格，因此两者都不能代替真实 rollout。

## 7. 阶段四：SFT2 广分布学生 Rollout 与教师纠错

### 7.1 为什么需要 SFT2

Base 模型直接 rollout 时，错误会集中在最早的 JSON 格式门槛，无法观察后面的核心求解、调试和验证能力。SFT1 先完成协议预热后，再由学生模型真实 rollout，才能得到更接近部署状态的错误分布。

### 7.2 500 道问题库

SFT2 把任务扩展到：

- 500 道中文题。
- 50 个算法与问题族。
- 每族 10 道变体。
- Train 450 题，Valid 50 题。
- 唯一标题 500。
- 输入 Schema 签名 48。
- 公开与私有数据泄漏 0。

任务覆盖：

- 表格回归、二分类、多分类、时间序列。
- 预测后库存决策。
- 背包、指派、运输流、设施选址、VRP。
- Job-shop、人员排班、生产规划、鲁棒优化。
- 线性方程、多项式、数值积分、求根、有限差分。
- 抛体、热传导、电路、排队、SIR、Logistic 增长。
- 聚类、PCA、异常检测。
- 文本分类、情感词典、关键词、相似度、去重。
- 最短路、最大流、最小生成树、集合覆盖、TSP 等。

### 7.3 学生 Rollout 与教师职责

每道题让 SFT1 学生真实运行多条轨迹，保留更长、包含更多真实状态和修复价值的候选。随后使用 GPT-5.6 Luna 做教师审校。

教师只接收：

- 公开题面。
- 学生 Action。
- 学生生成的公开代码。
- 真实 stdout/stderr。

教师不接收：

- 私有 verifier。
- 隐藏答案。
- Benchmark 私有数据。

教师输出必须在本地干净工作区重放，通过结构、产物、硬约束和隔离 verifier 后才能进入训练集。

### 7.4 教师纠错结果

| 指标 | 结果 |
|---|---:|
| 审校任务 | 500 / 500 |
| 生成可重放轨迹 | 492 |
| 最终通过质量门 | 374 |
| 学生原始完成 | 19 |
| 教师新增通过 | 356 |
| 已重放轨迹通过率 | 76.02% |
| 教师总尝试 | 1,023 |
| 教师调用错误 | 82 |
| Schema 错误 | 68 |
| 本地重放尝试 | 873 |

教师最主要的贡献不是替学生写更复杂的算法，而是补全真实可执行闭环，尤其是：

- 从错误状态进入 read/edit/run。
- 补全缺失的最终 report。
- 删除无效重复步骤。
- 让修正动作通过本地重放，而不是相信教师自评。

### 7.5 SFT2 最终数据集

| 数据 | 数量 |
|---|---:|
| 总样本 | 4,160 |
| 单步样本 | 3,069 |
| 双步样本 | 1,091 |
| Train | 3,738 |
| Valid | 422 |
| 超长候选过滤 | 40 |
| 过滤前最长 | 8,865 token |
| 训练长度上限 | 4,352 token |

数据动作中保留了真实的 `run -> read -> edit -> run` 和 `run -> report` 等局部状态转换，不把全部长轨迹强行拼成一条训练样本。

### 7.6 SFT2 训练

SFT2 从 SFT1 协议 checkpoint 继续训练：

| 参数 | 值 |
|---|---|
| 初始 Adapter | SFT1 cold-start step 150 |
| 最终 Adapter rank / alpha | 32 / 64 |
| 每卡 batch | 1 |
| 梯度累积 | 8 |
| 有效全局 batch | 16 |
| 最大长度 | 4,352 |
| 学习率 | 2e-5 |
| Epoch | 2 |
| 总 step | 468 |
| 总耗时 | 约 15 小时 55 分钟 |

结果：

- 最后训练 loss：约 0.48975。
- 最终验证 loss：0.56327。
- 验证 seq acc：0。
- 当前有效 checkpoint：`agentic_training/checkpoints/current/`，对应 checkpoint-468。

SFT2 loss 明显高于 SFT1，不表示模型退化。SFT2 的题型、代码、错误状态和输出长度远比 SFT1 多样；sequence acc 要求每个监督 token 全部正确，长 JSON 和代码几乎不可能逐 token 完全匹配。

## 8. 阶段五：90 题独立 Benchmark

### 8.1 评估设计

Benchmark 共 90 题：

| 难度 | 数量 | 定义 |
|---|---:|---|
| 简单 | 30 | 单一公式、直接扫描、规则计算或短动态规划 |
| 普通 | 30 | 特征处理、模型选择、图算法、动态规划或基础优化 |
| 困难 | 30 | 至少包含多阶段决策、组合搜索、资源耦合、严格最优性或鲁棒情景中的两项 |

总分由六个维度组成：

| 维度 | 分值 |
|---|---:|
| 结果正确性 | 35 |
| 轨迹决策 | 15 |
| 工具调用 | 15 |
| 代码质量 | 15 |
| 报告与证据 | 10 |
| 语义审查 | 10 |

客观程序先评分。语义教师只读取公开题面、学生轨迹、代码摘要和客观评分，不读取隐藏答案与私有 verifier。

### 8.2 checkpoint-468 结果

| 指标 | 结果 |
|---|---:|
| 综合分 | 64.706 / 100 |
| 客观分 | 59.140 / 90 |
| 语义分 | 5.566 / 10 |
| 私有通过 | 23 / 90，25.556% |
| Harness completed | 7 / 90，7.778% |

按难度：

| 难度 | 综合均分 | 私有通过率 |
|---|---:|---:|
| 简单 | 72.569 | 53.333% |
| 普通 | 63.274 | 16.667% |
| 困难 | 58.274 | 6.667% |

终态分布：

- `completed`：7。
- `schema_failure`：45。
- `protocol_failure`：27。
- `max_turns`：6。
- `no_progress`：5。

### 8.3 模型已经具备的能力

- 在文本去重、找零动态规划、PCA、序列检测等确定性任务上可以接近完整闭环。
- 能使用等价且简洁的方法，例如平方距离、解析根、Unicode 标点类别。
- 多数任务有先读取真实输入、核验字段、缺失和主键的习惯。
- 部分任务能够根据 traceback 修改代码并成功重跑。

### 8.4 四类主要失败

1. **停在数据画像。** 已经知道字段，却没有进入核心求解、生成提交和验证。
2. **修复闭环薄弱。** 读取错误后没有修改根因，或者修改后没有立即复跑。
3. **复杂约束不足。** 程序能运行，但遗漏容量、互斥、流守恒、完整候选或最优性。
4. **报告与证据脱节。** 报告声称通过验证，但轨迹中没有成功执行证据。

另有 Harness 风险：部分私有结果已经通过的任务仍被标记为协议失败，因此终态协议与任务正确性必须分开报告。

### 8.5 由评估得到的训练方向

Benchmark 没有直接变成训练集。只抽象出失败类型，并要求在全新题目上构造相同能力需求：

- Schema 与动作状态转换。
- 数据画像后进入核心求解。
- 真实报错定位与修复闭环。
- 约束建模、可行性和最优性检查。
- 报告与执行证据一致性。
- 广分布的完整闭环。

## 9. 阶段六：从多轮 SFT 转向 PGRT 与 ACD

### 9.1 对前两轮 SFT 的反思

项目最初不断执行 SFT1、SFT2、SFT3。后来明确：真正可复用的方法不应该是无限增加 `SFT-k`，而应把训练分成：

1. 一次 Protocol Warm-up。
2. 小规模 Probe 诊断。
3. 稀疏真实 rollout。
4. 关键失败状态回放。
5. 有界的数据配比调整。

该方法最初命名为 **PRT（Probe-Replay Tuning）**。结合后续技术梳理，当前统一改称 **PGRT（Probe-Guided Replay Tuning）**：名称直接表达 Probe 对 Replay 数据预算的引导作用，也避免与已有 Portable Reward Tuning 的缩写冲突。历史文件中的 `PRT` 不做机械重命名，但后续论文、报告和控制器均使用 PGRT。

### 9.2 为什么预热仍有必要

Base 模型的失败分布会被最早的格式错误截断：

```text
合法 JSON
  -> 合法动作
  -> 环境执行
  -> 核心求解
  -> 错误修复
  -> 约束验证
  -> 证据化报告
```

如果模型连第一层都过不了，就无法观察后面真正需要训练的能力。因此 SFT1 不是多余训练，而是让模型进入可诊断状态。SFT2 则可以理解为第一轮较重、尚未由正式 Probe 控制的回放实验。

### 9.3 PGRT 的控制方式

- 每 300 至 500 step 作为一个训练块。
- 每块后执行 100 至 150 条短 Probe。
- 每 1 至 2 个块运行 20 至 30 道完整任务。
- 每条失败轨迹最多抽取一个最早关键错误状态。
- Replay 混合默认：稳定历史 55%、当前薄弱桶 30%、新关键失败 15%。
- 单能力桶不超过 35%。
- 每轮单桶权重变化不超过 10 个百分点，核心能力回退超过 2 个百分点立即停止。
- Held-out 连续两轮提升不足 1 个百分点则停止。

Probe 被拆成三套：Diagnostic Probe 可触发训练数据；Held-out Probe 只用于调权和早停；Regression Probe 用于检查已经学会的能力是否回退。最终 Benchmark 永久隔离，不能驱动配比、教师修正或 Prompt 更新。

PGRT 是训练块外部的数据课程控制器，不是新的 Token Loss，也不是 RL 算法。Swift 继续负责 LoRA、DDP、Checkpoint 和日志；外部控制器负责运行探针、低频 rollout、提取最早关键状态、物化 `mixed_train.jsonl` 和决定是否早停。

### 9.4 为什么还需要 ACD

PGRT 能回答“当前模型缺什么”，但教师在修复高价值语义错误时仍会总结出算法选择、错误根因、最小修改和证据判断等短约束。如果把这些内容不断追加到 System Prompt，模型会越来越依赖外部规则，且上下文成本持续增加。

**ACD（Adaptive Constraint Distillation）** 用来解决这层问题。它不增加 Action 类型，也不恢复旧版 `<THINK>`、`<CODE>` 等标签。当前 JSON Schema 保持不变，临时约束只用于教师辅助 rollout 和离线审校，最终训练样本仍然是“裸状态输入 + 本地重放通过的教师纠正输出”。

ACD 的约束边界是：

- 需要模型判断的算法选择、根因定位、最小修复方向、复跑纪律和报告证据可以成为候选约束。
- JSON Schema、权限、工具白名单、资源限制、私有数据隔离和可计算硬约束继续由 Harness 保证。
- 每个最早关键错误最多生成一条候选，一个状态最多显示两条，规则文本保持短小。
- 候选必须在相同 checkpoint、状态和随机种子上比较 bare rollout 与 assisted rollout。
- 至少在 3 个独立失败状态测试、其中 2 个改善，且不新增协议、安全或泄漏问题，才允许进入蒸馏。
- 最终能力只看不带规则的 bare score；`assisted_score - bare_score` 是规则依赖差，不是能力提升本身。

第一版实现是 ACD-SFT，也可称 ACI-FT：教师给文本纠正，本地 verifier 重放后进行字段级监督。Schema 错误监督完整 Assistant 输出；动作错误主要监督 `think.plan + action`；算法与代码方向错误监督 `think.plan + think.config + action`；记忆错误只监督 `memory_update`。推荐初始权重为 `action=1.0`、`think=0.5`、`memory_update=0.2`，并保留约 15% 完整输出 Schema 样本。

只有教师提供与学生 tokenizer 兼容、并基于学生前缀计算的 logits 时，才可进一步研究 ACD-OPD。只有教师文本的普通 SFT 不应被称为在线策略蒸馏。

### 9.5 两者的关系与当前实现状态

完整路线是：

```text
Protocol Warm-up
  -> PGRT：诊断缺口并分配回放预算
  -> ACD：验证并内化高价值临时约束
  -> Reasoning RL / Agentic RL：优化长程策略和任务奖励
```

截至 2026-07-15，仓库已经具备 Warm-up、SFT3 回放种子、真实 rollout、教师修正、本地重放 verifier、独立 Benchmark 和 Swift LoRA 训练。SFT3 使用人工设定的固定能力比例，可以看作 PGRT 的历史原型和固定混合基线，但正式 Probe 池、权重更新器、训练块控制器、ACD 因果门控和字段级 LossScale 尚未实现。技术报告描述的是下一阶段方案，不能当成已经完成的实验结果。

## 10. 阶段七：SFT3 定向数据构建

SFT3 是历史阶段名。从方法上看，它是第一次严格按 Benchmark 抽象失败类型构造的定向 Replay 数据。

### 10.1 新问题库

- 全新任务：600。
- 算法与问题族：60。
- Train/Valid/Test 任务：540 / 30 / 30。
- 算法族划分：54 / 3 / 3。
- 唯一标题、任务要求和数据实例：600 / 600 / 600。
- 输入 Schema：57。
- 与 Benchmark 公开题面重合：0。

### 10.2 checkpoint-468 学生真实 Rollout

| 终态 | 数量 |
|---|---:|
| `schema_failure` | 255 |
| `protocol_failure` | 207 |
| `completed` | 84 |
| `no_progress` | 50 |
| `memory_failure` | 1 |
| `max_turns` | 3 |

原始无效 Schema 尝试共 742 次，说明即使经过 SFT2，格式与状态机仍然是阻断后续能力的重要问题。

### 10.3 教师修复与本地重放

初始教师使用 GPT-5.6 Luna 完成 600 题审校；复杂算法、约束和已有候选验证失败的任务在定向修复阶段升级给 GPT-5.6 Terra。对外只发送公开题面、学生动作、代码和公开运行结果。

最终：

- 审校：600 / 600。
- 本地重放通过：548 / 600，91.33%。
- 冻结轨迹事件：5,318。
- 剩余 52 题未通过，不降低质量门强行接收。
- 所有冻结轨迹保存 SHA256，防止训练前被后台修复任务继续修改。

冻结轨迹按能力焦点：

| 能力桶 | 轨迹数 |
|---|---:|
| Schema 与动作转换 | 90 |
| 画像进入求解 | 77 |
| 错误修复闭环 | 112 |
| 约束与最优性 | 108 |
| 报告证据 | 56 |
| 广分布完整闭环 | 105 |

### 10.4 最终 4,500 条训练样本

| 能力桶 | 数量 | 比例 |
|---|---:|---:|
| JSON Schema 与动作状态转换 | 675 | 15% |
| 数据画像后进入核心求解 | 675 | 15% |
| 真实报错定位与修复闭环 | 900 | 20% |
| 约束、可行性和最优性 | 900 | 20% |
| 报告与执行证据一致性 | 450 | 10% |
| 广分布正确样本与完整闭环 | 900 | 20% |

样本结构：

- 单步：3,375。
- 双步：1,125。
- Train：4,050。
- Valid：225。
- Test：225。
- 超长候选过滤：0。
- 精确 Assistant 输出重复率：26.97%。
- 精确 Plan 重复率：27.11%。

重复率高于 SFT1，主要来自 JSON 协议、通用状态转换和相同动作骨架。质量审计已通过，但后续需要用 held-out rollout 判断是否造成新的模板化过拟合。

## 11. 阶段八：当前 SFT3 双卡 LoRA 训练

### 11.1 启动状态

训练于 2026-07-15 在 `screen` 后台启动：

```text
screen session: sft3_lora
run name: qwen35_4b_sft3_targeted_from468_dual4090
```

训练从 `agentic_training/checkpoints/current/` 的 checkpoint-468 Adapter 继续，不从 Base 模型重新开始。

### 11.2 参数

| 参数 | 当前值 |
|---|---|
| 基础模型 | Qwen3.5-4B |
| LoRA rank / alpha | 32 / 64 |
| LoRA dropout | 0.05 |
| GPU | 2 x RTX 4090 24 GB |
| 精度 | BF16 |
| 每卡 batch | 1 |
| 梯度累积 | 8 |
| 有效全局 batch | 16 |
| 最大长度 | 4,352 |
| 学习率 | 1e-5 |
| Scheduler | Cosine |
| Warmup ratio | 0.03 |
| Epoch | 2 |
| 预计总 step | 508 |
| Eval / Save | 每 100 step |
| 监控 | SwanLab + TensorBoard |

### 11.3 Loss 和 Accuracy

当前 loss 是 Assistant-only 的 token-level cross-entropy：

- system/user token 被标为 `-100`，不参与 loss。
- 只对 Assistant JSON 输出计算反向传播。

日志中的 `seq_acc` 是 sequence-level exact match：

- 一条样本所有监督 token 都预测正确才记为 1。
- 任意一个 token 错误，该样本记为 0。
- 它不影响 loss，只是严格的训练观察指标。

长 JSON 和代码下 `seq_acc=0` 在早期完全正常。主要观察 loss、eval loss 和训练后的真实 rollout 指标。

### 11.4 启动阶段指标

截至本文初次写入时：

| Step | Loss | Grad norm | 显存记录 |
|---:|---:|---:|---:|
| 1 | 0.5180 | 1.0332 | 13.39 GiB |
| 5 | 0.5458 | 1.2132 | 14.75 GiB |
| 10 | 0.5724 | 1.0816 | 15.26 GiB |
| 15 | 0.5659 | 0.8045 | 15.26 GiB |
| 20 | 0.5507 | 1.0346 | 15.26 GiB |

当前刚结束 warmup，不能根据前 20 step 判断收敛趋势。初步速度约 39 秒/step，预计剩余约 5 小时 20 分钟，实际时间取决于每批序列长度和评估阶段。

### 11.5 为什么保持每卡 batch 1

SFT1 已真实测试每卡 batch 2、梯度累积 4：

- 在 4,096 长度下触发 CUDA OOM。
- 单卡当时已经使用约 19.40 GiB。
- 还需要额外分配 5.09 GiB。

SFT3 最大长度进一步提高到 4,352，因此当前训练保持 batch 1。若未来再次测试 batch 2，应先跑 20 至 30 step 压力测试，并把梯度累积从 8 降到 4，保持有效全局 batch 16。

### 11.6 Agent Runtime 统一（2026-07-15）

此前学生 rollout、教师修正版重放和 Benchmark 各自维护了一套近似状态机。虽然动作格式相同，但协议判断、Summary 更新、报告门禁和命令执行细节可能漂移；旧执行器还使用裸 `shell=True`，缺少可靠的文件系统隔离与中断恢复。

本次把公共逻辑统一到 `agentic_training/harness/`：

- `AgentSession` 成为训练 rollout、教师 replay 和 Benchmark 的唯一执行入口。
- Action、Observation、Summary 三个 Schema 由同一注册器校验，执行器另行校验内层 action 命令。
- 生产命令默认进入 bubblewrap：公开输入只读、项目目录隐藏、网络隔离，并限制 wall time、CPU、内存、文件大小、工作区大小、文件描述符和输出长度；无法启动沙箱时 fail-closed。
- Summary 保持有界，只存步骤化核心状态与文件说明；最新 stdout/stderr 留在 Observation，不重复扩散到长期记忆。
- 每轮先保存可变工作区、再记录 intent；动作完成后记录 result、原子保存 state 并删除快照。进程中断时必须显式执行 `recover --discard-pending`，Runtime 会先回滚未提交文件，再按 journal 重建状态。
- 会话文件锁阻止同一任务被多个 worker 同时推进；陈旧轮次生成的模型输出会被拒绝。
- 最终报告必须建立在“主程序成功生成必需产物 + 后续独立自检成功”的证据链上。

验证包括 8 个 Runtime 行为测试，以及两条现有流水线兼容测试：SFT3 真题的学生 `code -> run` smoke rollout 成功；一条 10 轮已验收教师轨迹经新 Runtime 重放后，公开门禁和私有 verifier 均通过。宿主机 bubblewrap `doctor` 也已通过工作区写入、项目与 `/proc` 隔离检查；若工作区含 `test/`，还会实际尝试写入并确认公开输入只读。单元测试使用明确标记为不安全的 `process` 后端，它不会成为生产回退路径。

## 12. 当前阶段的总体结论

### 12.1 已确认有效的设计

1. **协议预热有必要。** 它让模型越过格式门槛，暴露更深层的 Agent 错误。
2. **真实 rollout 比静态教师模板更重要。** 训练数据必须包含学生真正会到达的状态。
3. **教师修正必须本地重放。** 教师文本自评不能作为 accepted 标准。
4. **模型与 Harness 要分工。** 决策交给模型，执行和确定性事实交给 Harness。
5. **短样本适合 SFT。** 单步和相邻双步比把整条长轨迹塞进一条样本更稳定。
6. **评估必须多维。** Loss、token acc 或 seq acc 都不能代表 Agent 是否真正完成任务。
7. **报告必须绑定证据。** 没有成功 run、自检和文件证据时不能结束任务。
8. **训练配比应由诊断驱动。** 固定比例适合建立基线，但下一轮预算应由隔离 Probe 和稀疏 rollout 的真实缺口决定。
9. **教师约束必须验证后再蒸馏。** 能提升 assisted rollout 不代表已经内化，最终只承认 bare rollout 的提高。
10. **确定性约束不应占用模型容量。** Schema、权限、资源和可计算硬约束由 Harness 保证；ACD 只处理模型判断型策略。

### 12.2 仍未解决的问题

- JSON 和状态机在广分布任务上仍不够稳定。
- 模型容易在画像后停止，没有进入核心求解。
- 复杂约束和最优性验证能力不足。
- 修改后最小复跑的纪律不稳定。
- Summary 压缩和长程记忆仍需要在 ACD 与后续 Reasoning RL/Agentic RL 中继续训练。
- SFT3 数据有约 27% 精确模板重复，需要观察泛化而不是只看训练 loss。
- Benchmark v1 已经用于抽象失败类型，今后更适合作为回归集；最终论文式无偏结论应增加一个全新的 Benchmark v2。
- 还没有正式验证 PGRT 是否优于固定混合 SFT，也没有完成 Probe 池、权重更新器和训练块控制器。
- ACD 的同状态因果门控、字段级 LossScale 和依赖差退役机制仍停留在技术设计阶段。

## 13. 后续安排

### 13.1 SFT3 训练完成后

1. 检查训练和验证 loss 是否稳定，确认没有 OOM、NaN 或梯度异常。
2. 比较 step 100、200、300、400 和 final checkpoint，而不是默认选择最后一步。
3. 在 SFT3 held-out test 上评估 JSON、Action 和局部状态转换。
4. 在 Benchmark v1 上做回归评估，重点比较四类失败是否下降。
5. 保存完整训练参数、SwanLab 链接、checkpoint 和评估报告。

重点指标：

| 层级 | 指标 |
|---|---|
| 协议 | JSON 合法率、Action 合法率、非法字段率 |
| 推进 | 进入核心求解比例、重复画像率、平均有效阶段深度 |
| 修复 | 错误后读取正确源码率、有效 edit 率、修改后复跑率 |
| 结果 | 输出文件完整率、私有 verifier 通过率 |
| 约束 | 硬约束通过率、可行但低质量比例 |
| 证据 | report 与 stdout/stderr、文件和验证记录一致率 |

### 13.2 实现 PGRT，而不是全量 SFT4

如果 SFT3 仍有明显缺口，不再复制一次 600 题全量教师循环，而是实现 PGRT：

- 六个能力桶各维护 20 至 50 个短 Probe，并拆分 Diagnostic、Held-out 和 Regression 三套用途。
- 只对薄弱桶提高 replay 权重，单桶限制在初始权重的 `0.5x` 至 `2.0x`，且不超过 35%。
- 每 1 至 2 个训练块运行 20 至 30 道完整任务，用于检查单步探针无法发现的错误累积。
- 每条失败轨迹只保留最早关键失败状态。
- 最多执行 3 至 4 个训练块并严格早停。
- 保存每块的混合数据、权重、探针结果、回放清单、checkpoint 和随机种子。

至少完成以下消融：固定混合 SFT、仅探针调权、仅失败回放、无稳定回放、无权重边界、完整 PGRT。只有 held-out 与完整 rollout 同时改善，才能说明控制器有效。

### 13.3 在 PGRT 后实现 ACD-SFT

只对 PGRT 后仍然高频、阻塞且依赖语义判断的失败启用 ACD：

1. 从 bare rollout 中提取最早关键错误。
2. 教师为该状态生成一条短候选约束和纠正动作。
3. 在同 checkpoint、同状态和同种子下比较 bare 与 assisted rollout。
4. 候选至少在 3 个独立状态测试，其中 2 个改善且没有新增协议、安全或泄漏错误。
5. 本地重放教师纠正，构造不含规则文本的裸输入训练样本。
6. 用字段级 Loss Mask 训练 300 至 500 step，再以 bare score 和依赖差评估是否内化。
7. bare score 连续两轮达到目标且依赖差不超过 3 个百分点时，约束进入弱化或退役。

优先实现 ACD-SFT。ACD-OPD 只有在教师 logits 与学生 tokenizer、词表和前缀严格兼容时才进入实验。

### 13.4 Reasoning RL 与 Agentic RL

PGRT 与 ACD 达到协议、修复和约束门槛后，进入在线强化学习阶段：

- PGRT/ACD 继续提供高价值状态、回放种子和经验证教师纠正，不再无限增长静态 Prompt。
- Agentic RL 使用最终任务奖励、约束奖励、工具效率和证据一致性奖励。
- Harness 继续维护 Summary、环境观测、文件系统和私有评估隔离。
- 模型学习长程动作策略，而不是继续依靠静态 SFT 记忆完整解法。

## 14. 关键文件索引

| 内容 | 路径 |
|---|---|
| 当前技术总览 | `agentic_training/README.md` |
| 当前训练日志 | `agentic_training/TRAINING_LOG.md` |
| PGRT 技术报告 | `docs/probe_guided_replay_tuning.md` |
| ACD 技术报告 | `docs/adaptive_constraint_distillation.md` |
| Agent System Prompt | `agentic_training/prompts/system_prompt.md` |
| Action Schema | `agentic_training/schemas/action.schema.json` |
| Observation Schema | `agentic_training/schemas/observation.schema.json` |
| Summary Schema | `agentic_training/schemas/summary.schema.json` |
| 统一 Agent Runtime | `agentic_training/harness/` |
| Runtime 使用与恢复 | `agentic_training/harness/README.md` |
| SFT1 历史数据与审计 | `agentic_training/history/sft1/` |
| SFT2 历史数据与报告 | `agentic_training/history/sft2/` |
| checkpoint-468 | `agentic_training/checkpoints/current/` |
| 90 题 Benchmark | `agentic_training/benchmark_v1/` |
| Benchmark 综合报告 | `agentic_training/history/benchmark/final_evaluation_report.md` |
| SFT3 质量审计 | `agentic_training/sft3_targeted/data/QUALITY_AUDIT.md` |
| SFT3 数据报告 | `agentic_training/sft3_targeted/data/dataset/DATASET_REPORT.md` |
| SFT3 冻结轨迹清单 | `agentic_training/sft3_targeted/data/FROZEN_ACCEPTED.json` |
| SFT3 训练脚本 | `agentic_training/sft3_targeted/scripts/train_sft3_lora.sh` |
| SFT3 当前指标 | `agentic_training/artifacts/qwen35_4b_sft3_targeted_from468_dual4090/logging.jsonl` |

## 15. 复现与监控命令

查看当前训练：

```bash
screen -r sft3_lora
```

保持训练并退出 screen：按 `Ctrl+A`，再按 `D`。

查看训练日志：

```bash
tail -f agentic_training/sft3_targeted/logs/train_sft3_lora.log
```

查看结构化指标：

```bash
tail -f agentic_training/artifacts/qwen35_4b_sft3_targeted_from468_dual4090/logging.jsonl
```

查看双卡状态：

```bash
nvidia-smi
```

重新审计 SFT3 数据：

```bash
python3 agentic_training/sft3_targeted/scripts/audit.py
```

## 16. 一句话总结

项目从“让 4B 模型回答数学建模题”逐步收敛为“让 4B 模型在严格协议、真实执行、压缩记忆和私有评估隔离下完成可验证的长程 Coding Agent 任务”。当前 SFT3 是针对 checkpoint-468 失败分布构建的固定混合基线；下一步不再无边界扩张 SFT，而是用 PGRT 诊断能力缺口和分配回放预算，用 ACD 验证并内化高价值教师约束，最后进入 Reasoning RL 与 Agentic RL。
