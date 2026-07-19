# Compositional Problem Expansion

`problem_expansion` 将少量种子题族扩展为可复现、可审计的中文公开题库。它生成题目和公开输入数据，并在题库根目录生成私有的轨迹场景计划；它不生成答案，也不会把轨迹要求或评测信息写入模型可见题面。

## Default Bank

默认生成 600 题：

- 15 个方向，每个方向 10 个算法或任务子族，共 150 个子族；
- 每个子族 4 个变体，共 600 个唯一组合；
- 组合轴为 `算法/任务子族 × 兼容场景 × 数据结构 × 目标/约束`；
- 四种数据结构分别为宽表、关系拆分、长表和 JSON 载荷；
- 按任务分层划分为 570 个训练题和 30 个验证题，不生成测试集；
- 训练集覆盖全部 150 个子族，验证题来自训练已覆盖的子族，并平衡方向、数据结构、目标类型和场景；
- 生成后自动检查文件完整性、组合唯一性、种子题族保留、污染词、数据载荷重复和跨子族文本重叠。

`--count` 可设为 150 到 21,760。600 是当前训练基线；继续放大时，生成器会在各子族之间轮转采样尚未使用的兼容组合。

覆盖方向包括数学计算、统计与概率、表格机器学习、时间序列、自然语言处理、图论与网络、组合优化、调度与资源分配、仿真、物理建模、微分方程与控制、信号处理、计算几何、规划决策、离散算法与序列。

## Usage

在仓库根目录运行：

```bash
python3 tools/problem_expansion/generate_problem_bank.py \
  --output-root agentic_training/problems \
  --count 600 \
  --seed 20260715 \
  --overwrite
```

生成器先写入同级临时目录。只有完整审计通过后才替换正式输出目录；失败的构建会保留在临时目录供排查。

单独重新审计：

```bash
python3 tools/problem_expansion/audit_problem_bank.py \
  --root agentic_training/problems \
  --expected-count 600 \
  --min-directions 15 \
  --min-families 150
```

运行测试：

```bash
python3 -m unittest discover -s tools/problem_expansion/tests -v
```

## Outputs

```text
agentic_training/problems/
├── manifest.json             # 内部组合元数据、划分和来源映射
├── problems.jsonl            # 每题一行的轻量索引
├── trajectory_plan.jsonl     # 私有轨迹生成计划，不进入模型上下文
├── TRAJECTORY_PLAN_SUMMARY.json
├── EXPANSION_AUDIT.json      # 机器可读审计结果
├── EXPANSION_AUDIT.md        # 人类可读审计报告
└── tasks/TASK_0001/
    └── test/
        ├── test.json          # 只含模型可见题面
        └── data/*.csv         # 只含模型可见公开数据
```

模型可见的 `test.json` 不包含训练划分、教师信息、隐藏答案、评测器或组合生成元数据。内部元数据只保存在题库根目录的 `manifest.json`。
任务族的关键配置会被写成自然语言技术约定，完整参数同时保存在 `config.csv`；题面不会直接嵌入转义 JSON 对象。

## Trajectory Scenarios

轨迹场景计划用于控制后续教师 rollout 或 PGRT 数据构建的能力重点，不规定固定动作序列：

| 场景 | 训练重点 |
|---|---|
| `direct_code` | 题面充分时直接实现、运行和交付 |
| `structure_read` | 输入编码或多表关系确实影响实现时进行必要读取 |
| `analysis_probe` | 先运行短分析程序，用完整数据统计支持算法选择 |
| `constraint_code` | 显式维护公开可行性约束和量化指标 |
| `evidence_report` | 只依据真实运行和公开检查撰写中文报告 |

所有静态场景都要求 `synthetic_failure=false`。代码纠错、协议恢复和产物修复场景只能由 TRACE 的真实失败信号产生，不允许为凑比例而伪造 traceback。

对已有题库重新生成默认计划：

```bash
python3 tools/problem_expansion/generate_trajectory_plan.py \
  --problem-root agentic_training/problems
```

针对性选择 100 个需要短分析程序的训练任务：

```bash
python3 tools/problem_expansion/generate_trajectory_plan.py \
  --problem-root agentic_training/problems \
  --scenario analysis_probe \
  --split train \
  --count 100 \
  --output-name trajectory_plan_probe.jsonl
```

`generate_trajectory_plan.py --scenario trace` 只保留为独立 TRACE 调试兼容入口。正式 PGRT 使用下文的三字段教师信号与新实例计划，避免把确定性规则路由误当作最终技能归因。

## PGRT Probe 与新实例回放

将 450 个新实例冻结为 5 个顺序 Adaptive Fold：

```bash
python3 tools/problem_expansion/generate_problem_bank.py \
  --output-root agentic_training/probes/pgrt_cycle_001 \
  --count 450 --seed 20260720 --overwrite

python3 tools/problem_expansion/generate_probe_folds.py \
  --problem-root agentic_training/probes/pgrt_cycle_001 \
  --folds 5 \
  --strategy pgrt_incidence \
  --role adaptive_probe
```

`pgrt_incidence` 要求 15 方向、每方向 10 个子族、每族 3 个实例。它利用 10 种三折组合把 450 题分为 5 个 90 题 Fold：每折覆盖全部方向，每个子族跨三个 Fold 出现但每个具体实例只出现一次。`probe_folds.json` 保存源 `manifest.json` 的 SHA-256、每折任务 ID 和分布；Harness 会拒绝题库漂移。

在另一个新 seed 题库上，根据校准后的 TRACE 错误比例生成私有回放目标：

```bash
python3 tools/problem_expansion/generate_replay_plan.py \
  --problem-root agentic_training/replay_tasks/pgrt_cycle_001_fold_01 \
  --skill-distribution runs/pgrt/cycle_001/fold_01/trace/PGRT_SKILL_DISTRIBUTION.json \
  --count 120
```

`pgrt_replay_plan.json` 在私有 `signal` 中只保存 `skill/error/priority`，并记录最多两步的生成策略。任务数量按真实错误比例分配，并均衡方向、算法族和数据结构，不使用额外 `weight`。

运行教师并抽取真实单步或双步轨迹：

```bash
python3 tools/problem_expansion/generate_pgrt_data.py \
  --problem-root agentic_training/replay_tasks/pgrt_cycle_001_fold_01 \
  --plan agentic_training/replay_tasks/pgrt_cycle_001_fold_01/pgrt_replay_plan.json \
  --output-root runs/pgrt/cycle_001/fold_01/generated \
  --teacher-base-url http://127.0.0.1:8012/v1 \
  --teacher-model teacher-model \
  --system-prompt agentic_training/prompts/system_prompt.md \
  --concurrency 6
```

工具并发执行完整教师轨迹，只有 Harness 质量门通过的轨迹才会被抽取。`debugging` 必须包含真实失败后的修改与成功复跑，否则进入拒绝文件。训练可见数据采用标准 `messages`，私有技能索引单独保存，防止 PGRT 调度信息进入模型上下文。每 Fold 生成 150 至 300 条定向执行样本；Probe 原失败题只用于训练后复测，不进入这里。

## Extension

新增子族时修改 `catalog.py`，并在 `generate_problem_bank.py` 的 `FAMILY_SETTINGS` 中补充可执行的公开定义。目录校验要求子族 ID 全局唯一、每个方向至少有四个兼容场景，并且目录与公开配置一一对应。
