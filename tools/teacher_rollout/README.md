# GPT-5.4 Harness Rollout

该工具让 GPT-5.4 通过 `agentic_training/harness/` 逐轮解决公开题目。模型每轮只生成一个动作 JSON，所有文件写入、读取、运行和完成门禁都由 Harness 执行。

本工具输出的是带完整调用证据和失败尝试的 raw trajectory。`completed` 只表示轨迹通过当前 Harness 的协议与公开产物门禁，不代表它已经适合作为 4B 的直接 SFT 样本，也不代表隐藏正确性或全局最优性已经得到证明。正式训练前需要独立的轨迹审校与蒸馏阶段。

特性：

- 多任务并发；
- Codex 模型调用失败自动重试；
- Schema 错误在状态不变的情况下请求模型纠正；
- 完整任务失败后从新会话重试，并把上次失败摘要提供给下一次尝试；
- `--max-attempts 0` 表示持续重试，直到全部题目通过公开质量门禁；
- 每个任务、尝试和模型调用均独立落盘，可中断后恢复；
- `LIVE_PROGRESS.md` 和 `status.json` 持续更新。

示例：

```bash
python3 tools/teacher_rollout/gpt54_harness_rollout.py \
  --run-root runs/gpt54_problem_solving \
  --model gpt-5.4 \
  --reasoning-effort medium \
  --concurrency 6 \
  --sandbox process \
  --allow-unsafe-process \
  --max-attempts 0
```

优先使用 `bubblewrap`。若计算节点不允许创建网络命名空间，可显式切换到 `process`；该模式仍有超时和资源限制，但不能提供同等级别的系统调用隔离，因此必须同时传入 `--allow-unsafe-process`。

正式轨迹位于 `runs/gpt54_problem_solving/trajectories/`。只有 Harness `quality_gate.passed=true` 的轨迹才会进入该目录。

后台执行全部 600 题：

```bash
screen -dmS gpt54_solve bash tools/teacher_rollout/run_gpt54_all.sh
```

实时进度查看：

```bash
watch -n 5 cat runs/gpt54_problem_solving/LIVE_PROGRESS.md
```
