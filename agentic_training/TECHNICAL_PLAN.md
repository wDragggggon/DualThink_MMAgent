# 4B 数学建模 Agentic 训练技术方案

版本：v1.3

## 1. 目标与边界

目标模型为本地 4B 语言模型。它接收中文数学建模或机器学习任务，通过多轮代码交互完成数据分析、建模、优化、修复、自验证和报告生成。

本方案训练的是状态决策能力：模型根据当前任务、压缩记忆和最新环境反馈选择下一步动作。模型不负责进程隔离、真实文件状态、日志保存和最终可信评分，这些由 harness 与独立 benchmark 完成。

v1 明确不使用：

- RuleBank 或按题添加的方法提示。
- `<qthink>/<dthink>/<code>/<verify>` 等阶段标签。
- 一次输出整道题的长代码与报告。
- 把完整历史、完整数据或完整日志永久放入上下文。
- 由模型自己的自检结果决定最终奖励。

## 2. 总体架构

```text
Task loader
  -> Context builder
  -> 4B policy model
  -> JSON action parser
  -> Action executor
  -> Workspace / sandbox
  -> Observation builder
  -> Summary manager
  -> next turn

Independent benchmark
  -> final score / process score / RL reward
```

每轮只调用策略模型一次：

```text
input_t  = system_prompt + problem + current_summary_t + latest_obs_t + [source_context_t]
output_t = think + action + memory_update
```

## 3. 上下文与 Memory

### 3.1 固定前缀

`system_prompt + problem` 在同一任务轨迹中保持不变。部署时优先使用 prefix cache 或连续会话 KV cache；缓存只是性能优化，harness 必须始终能够重建完整逻辑输入。

### 3.2 动态输入

第一轮动态输入固定为空状态：

```json
{
  "current_summary": null,
  "latest_obs": null
}
```

两个 `null` 分别表示模型尚未建立工作记忆、环境尚未执行 action。source_context 是错误修复阶段的可选字段，常规轮次直接省略，不使用 null 占位。

从第二轮开始，每轮只更新：

- `current_summary`：压缩后的长期工作状态。
- `latest_obs`：最近一次真实动作结果。
- `source_context`：仅失败后 read 返回的源码；read 不覆盖导致修改的 latest_obs。

summary 固定为四个字段：

```json
{
  "goal": "最终目标",
  "hard_constraints": ["始终不能遗忘的约束"],
  "state": "当前已确认进展和下一步方向",
  "files": [
    {
      "path": "solve.py",
      "description": "读取题目数据、建立基线模型并生成提交文件的主解题脚本"
    }
  ]
}
```

- `goal` 与 `hard_constraints` 由模型第一轮从 problem 中提炼，并随第一次 `memory_update` 建立；harness 检查遗漏和冲突，后续不允许随意覆盖。
- `state` 是有界滚动摘要，保留近期已确认进展、当前关键问题、下一步方向、动作成败及 stdout/stderr 是否返回；不复制任何 stdout/stderr 内容，也不复制完整事件历史。
- 模型在创建或修改文件时提供 `files.path/description`；harness 只在真实文件变化发生后登记路径，不保存额外 status。
- 完整代码、数据、stdout、stderr 和事件历史保存在外部存储。

### 3.3 三层记忆

```text
工作记忆：current_summary，每轮可见
瞬时观测：latest_obs，保留最近非读取动作的关键结果
源码上下文：source_context，只来自模型主动 read
长期存储：workspace + events.jsonl
```

KV cache 不等于长期记忆。被 summary 替换掉的旧代码不会继续存在于模型语义上下文中。

## 4. 五动作协议

### 4.1 code：创建新文件

`code` 只能创建当前不存在的文件：

```json
{
  "type": "code",
  "path": "solve.py",
  "content": "<完整文件内容>"
}
```

适用场景：

- 首次创建 `solve.py`。
- 创建 `.agent/profile_data.py` 读取和压缩数据特征。
- 创建 `.agent/check_solution.py` 检查输出与硬约束。
- 创建新的辅助模块。

目标路径已经存在时，harness 必须拒绝并返回 `FILE_ALREADY_EXISTS`。已有文件的任何修改必须使用 `edit`。

### 4.2 read：读取待检查源码

```json
{
  "type": "read",
  "paths": ["solve.py"]
}
```

read 仅在 latest_obs.ok=false 后读取 1 至 3 个源代码或文本文件，模型可见的 source_context 只返回 path 和原始 content。它用于错误修改前取证，不代替 CSV/Excel 的程序化数据分析。

### 4.3 edit：修改已有文件

```json
{
  "type": "edit",
  "path": "solve.py",
  "content": "<修改后的完整文件>"
}
```

edit 的执行规则：

- 目标文件必须存在于当前 source_context，模型不能凭 summary 猜源码。
- content 是修改后的完整文件；当前 SFT 脚本不超过百行，优先降低 4B 学习 diff 语法的负担。
- 模型结合保留的 latest_obs 和源码判断修改，而不是把错误类型直接映射为固定 replace。
- harness 可在内部检查 read 后文件是否被外部修改，但不把 hash 或修改器内部元数据放进模型上下文。

修改闭环：

```text
错误/质量 obs -> 根据 summary.files.description 选择文件 -> read -> edit -> run
```

### 4.4 run：执行环境交互

```json
{
  "type": "run",
  "cmd": "python solve.py"
}
```

`run` 统一承担：

- 执行数据画像脚本。
- 训练预测模型和运行优化算法。
- 执行主解题脚本。
- 执行模型生成的自验证脚本。
- 执行数据或产物诊断程序。

harness 向模型返回命令、退出码和截断后的原始 stdout/stderr，不自动附加源码。实际文件变化只供 harness 内部更新 summary；超时由任务配置控制，完整日志写入事件目录。

### 4.5 动作相关 Observation

环境只统一外层信封：

```json
{
  "action": "run",
  "ok": false,
  "results": {
    "cmd": "python solve.py",
    "exit_code": 1,
    "stderr": "完整 traceback"
  }
}
```

obs schema 固定 `action/ok/results` 外壳。results 只允许适用的 cmd、exit_code、原始 stdout 和原始 stderr，不生成 error_type、error_text、hash、字节数或结构化源码摘录。read 的 path/content 另行路由到 source_context，不覆盖原 latest_obs。

### 4.6 report：终止轨迹

```json
{
  "type": "report",
  "path": "submission/report.md",
  "content": "<基于已有证据的最终报告>"
}
```

只有存在成功执行证据、要求产物已生成且模型已经运行过自检代码时才允许 `report`。harness 写入报告后终止正常轨迹；最终是否正确由私有 benchmark 决定。

## 5. 为什么没有 inspect 和 verify

表格数据由模型生成诊断代码，再通过 run 获取有界输出；待修改源码由 read 获取。这里没有通用 inspect，因为数据分析和源码读取是两种不同需求。

自验证同样是普通代码能力：模型使用 `code` 创建检查脚本，必要时使用 `edit` 修改，再使用 `run` 执行。这样可以针对不同问题生成不同约束检查，而不要求一个通用 harness 脚本理解所有算法。

自验证不是可信评分器。私有 benchmark 与模型工作区隔离，模型生成的检查脚本不能读取或修改 benchmark。

## 6. 单轮输出

模型输出统一为：

```json
{
  "think": {
    "plan": "根据 summary 和 obs 做出的简短决策。",
    "config": "本动作需要的算法、参数或运行配置。"
  },
  "action": {},
  "memory_update": {
    "goal": "仅首轮必填",
    "hard_constraints": ["仅首轮必填"],
    "state": "应写入 summary 的本轮增量状态。",
    "files": [
      {"path": "solve.py", "description": "读取题目数据并生成提交文件的主解题脚本"}
    ]
  }
}
```

`think` 是短决策依据，不训练冗长 CoT。`config` 应写实际算法、参数、文件范围或命令配置。首轮 `memory_update` 建立 summary，后续只提供增量；没有文件新建或修改时 files 必须为空。harness 只能在动作真实执行后合并，并以环境事实覆盖模型的错误声明。

## 7. Harness 回合

1. 加载模型可见 `test/test.json`，令 summary/obs 为 null，省略 source_context。
2. 构造固定前缀与动态字段；只在错误读取后加入 source_context。
3. 调用模型一次并解析 JSON。
4. 校验动作 schema、路径、权限和状态前置条件。
5. 在隔离工作区执行动作。
6. 保存完整事件和产物变化；依据模型预声明 description 与真实文件变化更新 summary.files。
7. read 结果路由到 source_context，其他动作结果路由到 latest_obs。
8. 首轮基于模型 memory_update 和真实结果建立 summary，后续增量更新。
9. 达到 report、最大轮数、严重安全错误或连续无进展阈值时结束。

建议初始限制：

- 最大 20 个动作回合。
- 单次 run 默认 120 秒，任务可配置上限 300 秒。
- stdout/stderr 各保留末尾 8,000 字符。
- 模型只写工作区和 `submission/`，输入数据只读。
- 禁止网络；模型工作区只挂载纯题目与公开输入，evaluator 数据独立保存。

## 8. 新数据格式

一条 SFT 样本监督一个状态下的下一个动作：

```json
{
  "sample_id": "LAO_001_traj_02_turn_04",
  "task_id": "LAO_001",
  "trajectory_id": "LAO_001_traj_02",
  "turn_id": 4,
  "input": {
    "problem": {},
    "current_summary": null,
    "latest_obs": null
  },
  "output": {
    "think": {},
    "action": {},
    "memory_update": {}
  },
  "metadata": {
    "action_type": "edit",
    "source": "teacher",
    "outcome": "expected_success"
  }
}
```

系统 prompt 由训练器注入，不进入 `input`。训练、验证和测试按 `task_id` 切分，同一题的变体和轨迹不能跨集合。

## 9. SFT-1 冷启动

先用现有 60 题跑通协议，不立即扩展 1000 个模板题。

### 9.1 第一批数据

- 按任务固定切分 54/3/3，对应训练/验证/测试 90%/5%/5%；三个题的 held-out 集无法各自覆盖全部五类，类别分配保持确定且尽量分散。
- 每道训练题生成多个可复现轨迹，包括成功、运行报错、字段错误、算法重写、局部修复、约束自检和报告。
- 先构建约 2,000 至 3,000 条高质量局部动作，验证格式和行为。
- 协议稳定后扩展到至少 300 个真正不同的任务，再达到约 8,000 至 12,000 条动作样本。

建议动作比例范围：

- `code`：20% 至 25%。
- `read` 与 `edit` 成对覆盖常见修复和调参场景。
- `edit`：20% 至 30%。
- `run`：20% 至 30%，覆盖数据分析、主程序和自验证。
- `report`：5% 至 10%。

比例用于防止动作缺失，不应为了凑比例复制样本。

### 9.2 冷启动训练重点

- 合法 JSON 和正确动作选择。
- `code` 与 `edit` 的状态边界。
- 根据真实 stderr、summary 文件描述和主动读取的源码完成修复。
- 不把运行成功等同于任务完成。
- 主动编写自验证代码检查硬约束。
- 只有证据充分时才能 report。

## 10. Online TCD

SFT-1 后让 student 在真实 harness 中 rollout。教师读取相同状态、student 动作和真实环境结果，只纠正当前决策及后续 continuation，不生成 RuleBank。

优先收集：

- 选错动作。
- code 覆盖已有文件。
- edit 未先 read、覆盖无关逻辑或没有依据原始 obs。
- 忽略 stderr、重复运行无变化代码。
- 遗忘硬约束或提前 report。
- 自验证覆盖不足。

教师修正数据与原始高质量 SFT 混合，避免模型只学习错误分布。每轮都在固定 held-out 任务上评估；训练分提高但 held-out 下降时停止本轮蒸馏并审查数据。

## 11. Agentic RL

Online TCD 稳定后再进入在线 RL。reward 只能依赖环境和外部 evaluator：

```text
R = final_quality
  + constraint_satisfaction
  + execution_progress
  + action_validity
  + self_check_agreement
  - invalid_action
  - repeated_no_progress
  - unnecessary_turns
  - safety_violation
```

原则：

- 最终任务质量和硬约束占主要权重。
- 格式奖励只保证可执行，不能压过任务结果。
- 模型自验证的“通过”不直接给分；只根据它与私有 evaluator 的一致性给少量过程奖励。
- 对创新算法按真实目标函数和约束结果评分，不按是否匹配参考方法评分。
- 训练时保留完整轨迹，评估时同时报告最终能力、过程能力和效率。

先离线回放验证 reward，再用小规模在线 GRPO 类训练，确认没有 reward hacking 后扩大任务和 rollout 数量。

## 12. 独立评估

评估分为三层：

1. 协议层：JSON、动作合法性、路径安全、code/edit 边界。
2. 过程层：是否利用 obs 修复、是否保持硬约束、是否产生进展、是否做过自检、动作效率。
3. 结果层：私有预测指标、目标函数、约束违反、文件正确性和报告事实一致性。

主分以结果层为主，过程层用于诊断和少量 shaping。评估器不能读取模型隐藏思维，只评价显式短 think、动作、环境证据和最终产物。

## 13. 实施阶段

### Phase 0：协议与最小 harness

- 实现五动作 parser/executor。
- 实现 summary/obs/source_context 路由和事件日志。
- 实现工作区隔离与私有 benchmark 隔离。
- 用人工轨迹完成动作单元测试。

验收：五类动作全部可执行；错误均形成结构化 obs；read 后 edit 能获得对应源码；20 轮循环可稳定终止。

### Phase 1：SFT-1

- 构造 2K 至 3K 高质量局部样本。
- 训练格式、动作边界、错误修复和自验证习惯。
- 在题目级 held-out 集上验证。

验收：JSON 合法率至少 99%，动作合法率至少 98%，基础任务完成率显著高于原始模型。

### Phase 2：Online TCD

- 运行 student rollout。
- 教师针对真实错误生成 corrected next action。
- 迭代训练并监控泛化。

验收：held-out 完成率、约束满足率和修复成功率持续提高，重复动作率下降。

### Phase 3：Agentic RL

- 固化私有 evaluator 和 reward 审计。
- 小规模 RL smoke test。
- 扩大任务、轨迹和训练步数。

验收：最终质量提高且无明显 reward hacking；创新可行解不会因方法不同被扣分。

## 14. 当前下一步

1. 按 schema 实现最小 action parser 和本地 workspace。
2. 为 60 题实现统一 benchmark 调度入口。
3. 人工构造每个动作至少 20 个成功/失败协议测试。
4. 用原始 4B 跑 5 道 smoke rollout，确认模型能根据通用错误 obs 和文件描述选择 read，并在获得源码后完成 edit。
5. 再开始生成首批 SFT-1 轨迹。
