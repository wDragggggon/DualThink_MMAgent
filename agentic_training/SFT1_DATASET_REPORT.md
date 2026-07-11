# SFT-1 数据集报告

## 目标

首批数据用于冷启动五项能力：稳定输出 JSON、从空状态建立 summary、先检查公开数据、根据 obs 选择并读取相关源码、修改后继续执行验证。它不要求 4B 模型在 SFT 阶段掌握复杂竞赛算法。

## 规模

```text
基础任务                  60
完整任务轨迹               60
真实微轨迹               720
规范 next-action 样本  4,140
训练 / 验证 / 测试     3,726 / 207 / 207
单条收录微段最大步骤       2
```

动作分布：

```text
code      900
read    1,080
edit    1,080
run       900
report    180
```

五类任务各 12 道，按任务固定切分 54/3/3，对应 90%/5%/5%，同一题的轨迹不会跨集合。由于 valid/test 各只有 3 题，它们无法分别覆盖全部五类；held-out 类别采用确定性分散分配。

## 状态闭环

所有完整任务轨迹与微轨迹第一轮均为：

```json
{
  "current_summary": null,
  "latest_obs": null
}
```

第一轮 teacher 从 problem 提炼 goal/hard_constraints，并创建只读数据画像脚本。后续 summary 来自模型 memory_update 与真实执行事实的合并。

模型可见 problem 已移除所有 evaluator/private 提示；纯题目集中保存在 `problems.jsonl`，评测配置单独保存在 `evaluation/benchmark_refs.jsonl`，后者不进入 messages。

常规输入只有 problem、summary 和 obs，不携带空 source_context。源码修改固定采用：

```text
错误或质量 obs
  -> 根据 summary.files.description 选择相关文件
  -> read 获取当前完整源码
  -> 下一轮同时保留原 latest_obs 与 source_context
  -> edit 输出修改后的完整文件
  -> 后续 run 验证
```

3,060 条常规样本不含 source_context；1,080 条带源码的样本全部是失败 obs 后的 edit。每个 edit 都包含对应文件的 source_context。edit 不再使用 changes/find/replace，也不要求 4B 学习 diff 语法。

## 轨迹场景

每道题包含 12 个微场景：schema/质量画像、两种简单 baseline、输入路径错误、输出路径错误、占位实现修复、创建自检、修复自检、两种参数调整和最终报告。

`trajectories.jsonl` 只保留每题的 `final_report` 完整链路，且最后一个动作必须是 report；`micro_trajectories.jsonl` 保存全部局部场景。微轨迹完成只表示局部教学目标完成，不能解释为整题完成。

所有修改与调参场景都先真实产生运行错误，再执行 `read -> edit`。成功流程不会为了提供源码而额外 read；用于监督的目标动作全部经过执行器。

## Memory 文件描述

模型输出的 `memory_update.files` 不是路径字符串，而是：

```json
{
  "path": "solve.py",
  "description": "读取题目数据、建立基线模型并生成提交文件的主解题脚本"
}
```

只有本轮会新建或修改文件时，`memory_update.files` 才非空；run/read 动作为空数组。创建主脚本时，模型提前声明脚本未来生成的提交文件及用途；harness 根据真实文件变化把路径登记进 summary。summary.files 只保留 path/description，不再增加 status。

## 观测协议

所有动作统一使用 `action/ok/results`。results 只含适用的 cmd、exit_code、原始 stdout 和原始 stderr；不再暴露 error_type、error_text、hash、字节数、files_changed 或 source_excerpt。summary 只记录动作成败和 `stdout/stderr 已返回`，不复制其中的内容。文件变化仍由 harness 内部追踪，用于更新 summary，但不会进入模型上下文。

## 难度与长度

- teacher code/edit 文件最短 17 行、最长 79 行、平均 48.20 行。
- 完整序列 token：median 1,992.5，p95 3,523，max 3,919。
- Assistant 生成目标：median 341，p95 1,035，max 1,115。
- 没有样本超过 32K 上下文或 8K 输出上限。

详见 `data/sft1/token_stats/TOKEN_DISTRIBUTION.md`。

## 文件选择

- 训练：`data/sft1/messages/train.jsonl`
- checkpoint 选择：`data/sft1/messages/valid.jsonl`
- 最终评估：`data/sft1/messages/test.jsonl`
- 完整任务审计：`data/sft1/trajectories.jsonl`
- 局部场景审计：`data/sft1/micro_trajectories.jsonl`
- 二次加工：`data/sft1/samples.jsonl`

训练时只对 assistant token 计算 loss，不监督 system/user token，也不要把不同微轨迹拼成伪造长对话。

## 验证

```bash
python3 agentic_training/scripts/validate_sft1.py
```

当前 4,140 条样本全部通过 schema；54/3/3 个任务切分互斥；60 条完整轨迹均以 report 结束，720 条微轨迹均从 null summary/null obs 开始且不含源码字段；每个 edit 输入都包含目标文件源码且对应失败 obs；模型可见题目不含 evaluator 关键词；run/read 的 files 均为空；失败原因只保存在 results.stderr；滚动 state 使用 `[步骤 N]` 标记，只保存动作状态与 stdout/stderr 是否返回。

## 局限

完整文件 edit 适合当前不超过百行的脚本，也最利于 4B 冷启动。未来出现数百行以上文件时，可在 harness 增加分段 read 和行区间 edit，但不应在 SFT-1 同时引入多套修改语法。长程能力仍需通过真实 student rollout、Online TCD 和 Agentic RL 继续训练。
