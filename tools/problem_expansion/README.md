# Compositional Problem Expansion

`problem_expansion` 将少量种子题族扩展为可复现、可审计的中文公开题库。它生成题目和公开输入数据，不生成答案、求解轨迹或评测私有数据。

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
├── EXPANSION_AUDIT.json      # 机器可读审计结果
├── EXPANSION_AUDIT.md        # 人类可读审计报告
└── tasks/TASK_0001/
    └── test/
        ├── test.json          # 只含模型可见题面
        └── data/*.csv         # 只含模型可见公开数据
```

模型可见的 `test.json` 不包含训练划分、教师信息、隐藏答案、评测器或组合生成元数据。内部元数据只保存在题库根目录的 `manifest.json`。
任务族的关键配置会被写成自然语言技术约定，完整参数同时保存在 `config.csv`；题面不会直接嵌入转义 JSON 对象。

## Extension

新增子族时修改 `catalog.py`，并在 `generate_problem_bank.py` 的 `FAMILY_SETTINGS` 中补充可执行的公开定义。目录校验要求子族 ID 全局唯一、每个方向至少有四个兼容场景，并且目录与公开配置一一对应。
