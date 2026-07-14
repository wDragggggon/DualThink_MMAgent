# Agent Runtime Harness

`agentic_training/harness/` 是项目唯一的 Agent 执行路径。学生 rollout、教师修正版重放和 Benchmark 均应调用这里的 `AgentSession`，不再各自维护状态机。

## 核心边界

- `schemas.py`：统一校验 Action、Observation、Summary 三个公开 Schema。
- `runtime.py`：协议状态机、报告门禁、轮次控制和轨迹导出。
- `executor.py`：执行 `code/read/edit/run/report` 并返回统一 Observation。
- `sandbox.py`：默认使用 bubblewrap 隔离命令，禁网并限制时间、内存、文件大小和输出长度。
- `memory.py`：维护有界 Summary；原始 stdout/stderr 只进入最新 Observation，不无限复制到记忆。
- `state.py`：原子状态文件、追加式 journal 和动作前工作区快照，支持中断回滚。
- `workspace.py`：只复制公开 `test/`，阻止路径穿越和修改公开输入。
- `gates.py`：要求主程序生成产物、后续独立自检成功，才能写最终报告。

生产环境默认 fail-closed：找不到或无法启动 bubblewrap 时，命令不会退化为裸进程执行。`process` 后端只供受信任的本地测试使用，CLI 必须显式增加 `--allow-unsafe-process`。

## 标准 CLI

在仓库根目录运行：

```bash
python -m agentic_training.harness doctor \
  --workspace /path/to/existing/workspace

python -m agentic_training.harness init \
  --task-dir /path/to/task \
  --session-dir runs/example

python -m agentic_training.harness input \
  --session-dir runs/example

python -m agentic_training.harness step \
  --session-dir runs/example \
  --output next_action.json

python -m agentic_training.harness show \
  --session-dir runs/example
```

若进程在动作执行期间中断，普通 `open/input/step` 会拒绝继续。检查会话目录后，显式回滚未提交动作：

```bash
python -m agentic_training.harness recover \
  --session-dir runs/example \
  --discard-pending
```

完整的 OpenAI-compatible rollout：

```bash
python -m agentic_training.harness rollout \
  --task-dir /path/to/task \
  --session-dir runs/example \
  --base-url http://127.0.0.1:8000/v1 \
  --model student-model \
  --system-prompt agentic_training/prompts/system_prompt.md
```

## 状态文件

每个会话目录包含：

- `workspace/`：模型可见的公开输入与工作文件。
- `runtime_state.json`：最近一次原子提交的状态快照。
- `runtime_journal.jsonl`：动作 intent/result/abort 追加日志。
- `.pending_workspace/`：仅在动作事务进行中存在的回滚快照。

运行测试：

```bash
python -m unittest discover -s agentic_training/harness/tests -v
```
