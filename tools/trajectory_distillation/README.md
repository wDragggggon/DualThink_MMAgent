# Trajectory Distillation

该工具链将不可变的 GPT-5.4 raw rollout 转换为清洁、可重放、适合4B Protocol Warm-up的数据。处理层次为：

```text
raw trajectory
→ cleaned TaskSpec
→ action replay
→ GPT-5.4 reason refinement
→ replay verification
→ fresh rollout for rejected tasks
→ turn-level SFT samples
```

`replay_clean_actions.py` 先尝试复用原动作，并比较原序列、删除无效 finish、删除机械首个 read 等变体。只有在新版题面、数据和 Harness 上仍能完整执行的轨迹才进入下一阶段；其余任务进入重新 rollout 队列。raw目录不会被覆盖。

```bash
python3 tools/trajectory_distillation/replay_clean_actions.py \
  --sandbox process \
  --allow-unsafe-process \
  --concurrency 8
```

`refine_replayed_reasons.py` 对已通过动作重放的每条轨迹调用一次 GPT-5.4，只重写 `reason`，随后使用相同动作再次重放。语言精炼后不能完整通过的任务同样转入 fresh rollout。最终数据不包含 `state_delta`；每个状态窗口都原样携带此前轮次的 reason，并只携带最近一次 Observation。

```bash
python3 tools/trajectory_distillation/refine_replayed_reasons.py \
  --sandbox process \
  --allow-unsafe-process \
  --concurrency 6
```

完整自动流程由 `run_protocol_rebuild.py` 串联。它等待本地重放完成，运行 GPT-5.4 精炼，只对失败集合重新 rollout，最后生成 `agentic_training/data/protocol_warmup_v1/`。

确定性重建和独立审计：

```bash
python tools/trajectory_distillation/build_protocol_dataset.py --overwrite
python tools/trajectory_distillation/audit_protocol_dataset.py
```

审计覆盖 Action 与训练样本 Schema、逐轮原始 reason 时序、单轮 Observation、中文最终报告、train/valid 任务隔离，以及 `samples/` 与 `messages/` 的逐条一致性。
