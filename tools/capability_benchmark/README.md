# Tiered Capability Problem Bank

该工具生成一套独立于训练题的 150 道分层能力题，用于 Protocol Warm-up 后的真实 Harness rollout。

## 设计

- 覆盖 15 个方向和全部 150 个算法或任务子族，每个子族恰好 1 题。
- 简单、普通、困难各 50 题，每一档都覆盖全部 15 个方向。
- 简单题偏向直接数据关系、单一目标和标准算法。
- 普通题增加数据表示、噪声、边界处理或次级质量指标。
- 困难题集中在全局搜索、耦合约束、动态系统和多阶段决策，并要求误差界、可行性或稳定性证据。
- 使用训练集中该子族未出现过的应用场景与组合，并重新生成公开数据。
- 难度、任务子族和目标模型规模只存在于内部 `manifest.json`，不会进入模型可见题面。
- 当前只生成题目、公开输入和结构化产物契约，不生成答案、教师轨迹或私有语义评分。

“几B、约 20B、上百B”是待真实 rollout 校准的目标能力带，不是仅凭参数量即可保证的成功率。首次评测后应依据各档完成率、最早失败位置和任务收益调整个别题目的归档。

## 生成

在仓库根目录执行：

```bash
python -m tools.capability_benchmark.generate_tiered_bank \
  --output-root agentic_training/benchmarks/capability_v1 \
  --training-root agentic_training/problems \
  --seed 20260718 \
  --overwrite
```

单独审计：

```bash
python -m tools.capability_benchmark.audit_tiered_bank \
  --root agentic_training/benchmarks/capability_v1 \
  --training-root agentic_training/problems
```

运行测试：

```bash
python -m unittest discover -s tools/capability_benchmark/tests -v
```

## 输出

```text
agentic_training/benchmarks/capability_v1/
├── manifest.json       # 内部难度、方向、子族和能力带
├── problems.jsonl      # 轻量任务索引
├── TASK_CATALOG.md     # 150 题中文目录
├── AUDIT.json          # 机器可读审计
├── AUDIT.md            # 中文审计报告
└── tasks/CAP_0001/
    ├── test/test.json
    ├── test/data/*.csv
    └── runtime/artifact_checks.json
```

题目编号为固定种子打乱后的 `CAP_0001...CAP_0150`，不编码难度；难度只保存在离线清单和 manifest 中。
