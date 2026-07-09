# Online TCD SFT-1 冷启动数据集

本目录用于构建第一阶段 SFT 冷启动数据。目标不是训练模型一次性完成整道题，而是训练它在阶段性状态下做出正确的下一步动作。

核心格式：

```text
输入 = problem + 已有步骤摘要 + 最新观测
输出 = 当前阶段的下一步动作
```

输出标签包括：

- `<qthink>`：1-2 句状态判断和下一步意图。
- `<dthink>`：只包含 `plan` 和 `config`。`plan` 说明下一步做什么；`config` 用简洁自然语言描述算法配置、参数大小和代码运行配置。
- `<code>`：可执行 Python 代码，只读取 `test/data`，写入 `submission`。
- `<verify>`：分点检查上一步代码结果、解题目标、输出文件、字段、指标偏差和硬约束。
- `<report>`：基于已有执行证据生成最终报告。

## 数据来源

源数据为：

```text
data/local_automl_or_tasks/
```

该目录包含 60 道中文本地 AutoML + 运筹优化题，每类 12 道：

- `predict_then_optimize`：预测后决策类
- `tabular_ml`：表格机器学习类
- `combinatorial_optimization`：组合优化 / 运筹优化
- `routing_network`：图论 / 网络 / 路径规划类
- `scheduling_resource`：调度 / 排程 / 资源分配类

本数据集会将 60 道题扩展为 1000 个虚拟问题变体。扩展问题不复制 CSV 文件，而是保留到源问题目录的引用。

扩展时不会只复制原题面。生成脚本会在每个大类内组合不同的：

- 业务场景，例如医院耗材库、冷链仓库、信用评分、展会展位选择、校园快递、机器人工作站等。
- 建模目标，例如需求预测与补货、风险评分、0-1 组合选择、车辆路径、资源约束排程等。
- 方法方向，例如随机森林、滚动均值、梯度提升、0-1 规划思想、局部搜索、最近邻、2-opt、EDD/SPT 排程等。
- 验证重点，例如字段对齐、非负整数、预算/容量、时间窗、机器互斥、提前报告等。

注意：SFT-1 冷启动阶段优先保证代码可运行，因此 `<code>` 样本仍使用类别级稳健基线作为安全锚；算法多样性主要体现在题面、`method_hint` 和 `<dthink>` 的 `plan/config` 中。后续 SFT-2 / OPD 可以基于真实 rollout 再扩展更多代码算法变体。

## 产物

运行生成脚本后会得到：

```text
data/online_tcd_sft1/
  MANIFEST.json
  README.md
  expanded_problems.jsonl
  sft1_samples.jsonl
  prompts/
    sft1_stage_prompt.md
  scripts/
    build_online_tcd_sft1.py
  splits/
    train.jsonl
    valid.jsonl
    test.jsonl
  by_stage/
    *.jsonl
  by_category/
    *.jsonl
  tag_subsets/
    *.jsonl
```

其中：

- `expanded_problems.jsonl`：1000 个扩展问题，每条包含源题 ID、类别、题面、数据 schema、输出要求和约束。
- `sft1_samples.jsonl`：8000 条阶段性 next-action 样本。
- `splits/*.jsonl`：按扩展问题 ID 切分，避免同一扩展问题的不同阶段同时出现在训练和验证中。
- `by_stage/*.jsonl`：按阶段切分，便于单独训练 schema 检查、代码生成、验证、修复或报告。
- `by_category/*.jsonl`：按五类任务切分，便于做类别均衡采样或单类消融。
- `tag_subsets/*.jsonl`：按能力标签切分，包含 `code_action`、`verify_action`、`repair_action` 等。

## 每个问题的 8 个阶段

每个扩展问题生成 8 条局部样本：

1. `task_understanding`：理解任务、识别约束和输出。
2. `data_schema_code`：生成读取数据 schema 的代码。
3. `preprocess_code`：生成数据读取、清洗和预处理代码。
4. `model_or_optimize_code`：生成完整可运行基线代码。
5. `verify_success`：在执行成功后进行验证。
6. `repair_runtime_error`：根据运行报错做局部修复。
7. `repair_format_or_constraint`：根据格式或硬约束失败做修复。
8. `final_report`：基于验证证据生成报告。

## 生成命令

在项目根目录运行：

```bash
python3 data/online_tcd_sft1/scripts/build_online_tcd_sft1.py
```

默认生成：

- 1000 个扩展问题
- 8000 条 SFT-1 样本
- 90% / 5% / 5% 的 train / valid / test 切分

也可以指定数量：

```bash
python3 data/online_tcd_sft1/scripts/build_online_tcd_sft1.py \
  --problem-count 1000 \
  --output-root data/online_tcd_sft1
```

## 推荐冷启动混合比例

如果先做最小 SFT-1，可从以下子集采样：

```text
code_action: 60%
repair_action: 15%
verify_action: 10%
reasoning_qthink_dthink: 10%
report_action: 5%
```

如果模型格式已经稳定，可以提高 `code_action` 和 `repair_action`；如果模型经常提前报告，则提高 `verify_action`。

## 训练定位

这批数据适合 SFT-1 冷启动：

- 训练模型稳定识别阶段任务。
- 训练模型输出轻量 `<qthink>` / `<dthink>`。
- 重点训练 `<code>` 的可执行性、文件读写、字段检查。
- 训练 `<verify>` 不把“代码无报错”等同于“任务完成”。
- 训练常见错误修复，如列名错误、类别变量未编码、输出字段缺失、硬约束违规。

它不适合直接当作最终 Agentic RL 数据，也不等价于完整多轮轨迹数据。后续可以基于实际 student rollout，用 online TCD 生成 corrected continuation，再进入 OPD / SFT-2 / RL。
