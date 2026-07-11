# SFT-1 Executed Short Trajectories

本目录包含从 60 道公开任务中真实执行得到的完整轨迹和局部训练片段。

- 任务数：60
- 完整任务轨迹：60
- 原始微轨迹：720
- SFT 样本：4140
- 单条微轨迹监督步骤最多：2
- 训练/验证/测试：3726 / 207 / 207

文件：

- `trajectories.jsonl`：每题一条从空状态到自检与 report 的完整审计轨迹。
- `micro_trajectories.jsonl`：用于局部动作监督的 720 条场景轨迹，不保证完成整题。
- `samples.jsonl`：符合项目 schema 的规范 next-action 样本。
- `splits/*.jsonl`：按 task_id 隔离的规范样本。
- `messages/*.jsonl`：可直接用于 chat/messages SFT 的三角色格式。
- `by_action/*.jsonl`：按 code/read/edit/run/report 切分。

`messages` 中 user 常规只包含 `problem/current_summary/latest_obs`，错误修复 edit 轮次才额外包含 `source_context`；assistant 只包含 `think/action/memory_update`。真实轨迹首轮 summary/obs 为 `null`，且没有源码字段。

任务与评测严格分离：`problems.jsonl` 是模型可见的纯题目；`evaluation/benchmark_refs.jsonl` 只供 evaluator 使用，不能进入训练消息或推理上下文。

训练时只使用 `messages/train.jsonl` 更新参数，用 `messages/valid.jsonl` 选择 checkpoint，`messages/test.jsonl` 只做最终评估。应对 system/user token 关闭 loss，只监督 assistant token；不要把相邻样本拼成伪造的长对话。

重新生成：

```bash
python3 agentic_training/scripts/build_sft1.py --workers 4 --augmentations 3
```
