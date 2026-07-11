# Generated Training Data

本目录用于本地生成新版轨迹数据，除本说明外默认不提交大文件。

当前已生成 `sft1/`：60 道任务、60 条完整任务轨迹、720 条真实微轨迹和 4,140 条局部 next-action 样本。每条收录微段最多两步，所有 teacher 动作均经过真实执行器。

`sft1/problems.jsonl` 是模型可见纯题目，`sft1/evaluation/benchmark_refs.jsonl` 是 evaluator-only 配置。两者不能在训练或推理时混合加载。

计划结构：

```text
data/
  sft1/       高质量局部 next-action 样本与 messages 导出
  rollouts/   student 原始环境轨迹
  tcd/        教师 corrected continuation
  rl/         RL rollout 与 reward 分解
  splits/     按 task_id 固定的训练、验证、测试划分
```

所有样本必须符合 `../schemas/training_sample.schema.json`。旧标签式 8K 数据不会复制到这里。

## Token 长度统计

使用目标模型自身的 chat template 和 tokenizer 统计 `messages/*.jsonl`：

```bash
/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python \
  agentic_training/scripts/analyze_token_distribution.py
```

结果写入 `sft1/token_stats/`：

- `TOKEN_DISTRIBUTION.md`：可直接阅读的分位数、长度区间和动作分布报告。
- `token_stats.json`：便于程序消费的完整统计。
- `sample_token_lengths.csv`：逐样本长度，用于定位异常长样本。

如更换模型，使用 `--tokenizer /path/to/tokenizer`；如更换训练长度限制，使用
`--context-limit` 和 `--output-limit`。不要用字符数或其他模型的 tokenizer 代替最终训练模型估算。
