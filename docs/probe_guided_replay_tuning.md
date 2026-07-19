# 探针引导回放调优

> Probe-Guided Replay Tuning（PGRT）

## 算法定位

PGRT 是 Protocol Warm-up 之后的自适应监督调优循环。它不改变 SFT 损失函数，也不等同于强化学习；它用当前 checkpoint 在新任务上的真实失败，决定下一小块 LoRA 数据需要补哪些模型能力。

```text
Protocol Warm-up -> PGRT -> ACD -> TCPO
```

- Protocol Warm-up 学习 `reason + action` 协议、基本工具使用和完整求解方向。
- PGRT 从真实错误分布调整监督数据供给，补当前模型最常见的能力缺口。
- ACD 面向状态判断、策略选择和约束推理的进一步蒸馏。
- TCPO 在奖励信号可靠后优化不同能力层级的策略。

PGRT 使用 Adaptive Probe，不使用 Frozen Benchmark。Probe 允许形成开发反馈，但原题不能变成 SFT；Frozen Benchmark 始终隔离，只用于最终公平比较。

## 原理

### 五折自适应探针

Probe 覆盖 15 个方向、150 个算法或任务子族。每个子族生成 3 个在数据、Schema、场景或目标约束上不同的实例，共 450 题。

利用 `C(5,3)=10`，一个方向的 10 个子族分别对应一种“三折出现组合”：每个子族的 3 个实例进入 5 折中的 3 折。由此得到：

- 5 个顺序 Fold，每折 90 题；
- 每折覆盖全部 15 个方向，每个方向 6 个子族；
- 每个实例只出现一次，每个子族跨 3 折被观察；
- 每折训练后模型会变化，因此它是顺序自适应探针，不是估计静态模型均值的交叉验证。

### 模型技能归因

TRACE 在 PGRT 模式中汇总真实轨迹、环境反馈、代码和产物证据，再由教师选择一个最早因果错误。技能只包含七个互斥的模型能力：

| Skill | 模型能力 |
|---|---|
| `protocol` | 生成合法 JSON、动作类型和动作参数 |
| `understanding` | 理解题目、字段、文件内容和环境反馈，识别缺少的信息 |
| `strategy` | 选择满足目标与约束的算法、目标函数或建模方式 |
| `implementation` | 将策略实现为可解析、可执行且处理边界条件的代码 |
| `workflow` | 根据已有证据推进有效动作，避免重复、停滞或提前结束 |
| `debugging` | 根据真实 stderr 定位错误、修改并复跑 |
| `completion` | 基于真实结果补齐产物、中文报告和结束动作 |

教师对单条轨迹只输出：

```json
{
  "skill": "strategy",
  "error": "局部贪心不能同时满足全局容量约束。",
  "priority": "pending"
}
```

Fold 完成后，TRACE 用该技能错误数除以 90 条可用轨迹，统一覆盖优先级：`<5%=low`、`5%-15%=medium`、`>=15%=high`。正确轨迹为 `skill=none, priority=low`；污染或不可用轨迹为 `skill=none, priority=exclude`。生成器只接受完成频率校准的信号。

### 定向回放

当前 Fold 的失败题是错误母本和训练后修复检查，不直接进入监督集。生成器根据 `skill + error + priority` 在另一题库上创建不同实例，并产生 150 至 300 条真实单步或双步样本，默认 225 条。

问题生成和解题采用异步生产消费：GPT-5.6 生成不同实例，GPT-5.4 完整解题；若真实执行失败或公开约束未通过，由 GPT-5.6 修正后重新执行。无论教师文字是否看似正确，只有同时满足以下条件才能抽取短轨迹：

```text
不同于 Probe 原题
AND 完整教师轨迹真实执行
AND Harness 质量门通过
AND 公开约束与产物检查通过
AND 最多抽取一个动作或两个连续动作
AND 私有技能和错误描述未进入模型上下文
```

`debugging` 样本必须来自新实例上的真实“运行失败 -> 修改 -> 成功复跑”，不得伪造 traceback。生成后的定向样本按 Assistant 输出 Token 计量占 75%，历史广分布正确样本占 25%；不按样本条数近似，也不为每折建立 SFT 验证 split。

### 训练后判定

每折短 LoRA 后只运行两类检查：

1. **原错误修复集**：重跑当前 Fold 中真实失败的题，检查原错误是否消失；这些题始终禁止进入 SFT。
2. **Regression Guard**：另行冻结 20 道代表题并拆成 5 个 4 题 mini-fold。训练 Fold A 后跳过 guard A，只运行 B-E，共 16 题；其他 Fold 同理。

不再额外构建“同族新实例泛化集”。下一 Adaptive Fold 的 90 个新实例本身承担新分布检验，避免重复评估成本。目标错误明显改善且 Guard 无显著回退时接受 checkpoint；否则调整配额或回滚。

## 落地

独立环境位于 `agentic_training/pgrt/`，配置默认关闭正式训练。一个 Fold 的执行顺序为：

```text
1. 当前 checkpoint rollout 90 题
2. TRACE + 教师归因 skill/error
3. 按 Fold 频率校准 priority
4. 生成不同实例和 150-300 条正确短轨迹
5. Harness 重放、污染和重复审计
6. 按输出 Token 混合 75% 定向 + 25% 历史
7. 短 LoRA 续训
8. 重跑原失败题
9. 运行其他四个 Guard mini-fold，共 16 题
10. 接受或回滚 checkpoint
```

初始化与非训练灰度测试：

```bash
python3 -m agentic_training.pgrt.controller init \
  --root runs/pgrt/cycle_001 \
  --config agentic_training/pgrt/configs/cycle_v1.json

python3 -m agentic_training.pgrt.gray_test --overwrite
```

Probe 题库与五折：

```bash
python3 tools/problem_expansion/generate_problem_bank.py \
  --output-root runs/pgrt/cycle_001/adaptive_probe \
  --count 450 --seed 20260720 --overwrite

python3 tools/problem_expansion/generate_probe_folds.py \
  --problem-root runs/pgrt/cycle_001/adaptive_probe \
  --folds 5 --strategy pgrt_incidence --role adaptive_probe
```

TRACE PGRT 模式：

```bash
python3 -m agentic_training.evaluation pgrt-batch \
  --root runs/pgrt/cycle_001/fold_01/rollout \
  --output-dir runs/pgrt/cycle_001/fold_01/trace \
  --teacher-base-url http://127.0.0.1:8012/v1 \
  --teacher-model teacher --teacher-concurrency 6
```

它生成 `PGRT_SKILL_DISTRIBUTION.json`、逐题 `PGRT_SIGNAL.json` 和只用于复测的 `PGRT_REPAIR_MANIFEST.json`。生成器随后在新 seed 题库上建立私有计划、完整执行教师答案，并分别保存模型可见短轨迹和私有技能索引。

训练块使用目标模型 tokenizer 统计 Assistant 输出 Token。正式训练必须同时显式打开配置中的 `formal_training_enabled` 和环境变量 `PGRT_EXECUTE_TRAINING=1`；默认脚本只进行 dry-run。

## 作用

PGRT 把“下一轮继续训什么”从人工猜测变为当前模型真实错误驱动的低成本闭环：

1. **对症供给**：样本配额来自当前 Fold 的真实技能错误频率。
2. **保持广度**：每轮保留 25% 历史正确输出 Token，降低短块训练遗忘。
3. **控制成本**：教师只做三字段归因，监督只保留 1 至 2 个真实动作，回归检查固定为 16 题。
4. **保证证据**：教师答案必须由同一 Runtime 执行并通过公开门禁，不能用文字声明正确。
5. **隔离评估**：Adaptive Probe 原题不进训练，Frozen Benchmark 不进入循环。

PGRT 的目标是提升协议稳定后的 4B Agent 端到端成功率和能力覆盖，不保证突破模型容量上限，也不替代 ACD 的推理蒸馏或 TCPO 的策略优化。
