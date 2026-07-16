# Agent Runtime

`agentic_training/harness/` 是项目唯一的 Agent 执行入口。它把自然语言任务转换为有状态的多轮交互，并负责模型不应承担的机械工作：Schema 校验、命令隔离、状态压缩、文件登记、公开产物检查和中断恢复。

## 职责边界

模型负责：

- 根据当前任务、进度和最新反馈选择一个下一动作。
- 编写或覆盖工作文件。
- 读取必要源码并根据真实错误修改。
- 执行程序，在已有证据后生成最终报告。

Harness 负责：

- 将 `test/test.json` 渲染成自然语言任务，而不是向模型暴露内部状态 JSON。
- 校验 Action、Observation、Summary 三个 Schema。
- 维护有界状态和文件用途表，模型只提供可选的 `state_delta`。
- 在只读公开输入的工作区内执行命令，默认使用 bubblewrap 禁网隔离。
- 每次成功运行后检查规定产物是否存在、CSV 字段是否正确、数据是否为空以及数值是否有限。
- 使用原子状态快照、追加日志和动作前备份恢复中断会话。

Harness 不替模型求解算法，也不判断隐藏答案或全局最优性。

## Environment 接口

训练、回放和部署统一使用 `Environment` 的五个方法：

```python
from pathlib import Path

from agentic_training.harness import SessionEnvironment

env = SessionEnvironment(
    Path("agentic_training/problems/tasks/TASK_0001"),
    Path("runs/TASK_0001"),
)
observation = env.reset()
transition = env.step(model_output)
trajectory = env.trajectory()
env.close()
```

- `reset()`：创建干净 episode，返回第一轮自然语言输入。
- `observe()`：无副作用地读取当前输入和终止状态。
- `step()`：校验并执行一个模型输出，返回环境结果、文件变化和下一轮输入。
- `trajectory()`：返回已提交的公开轨迹与质量门禁。
- `close()`：释放后端资源；当前本地后端按动作释放，未来远程后端可在此归还租约。

所有返回值均可直接 JSON 序列化，因此后续可以在不改变模型协议的情况下，将本地实现替换为 gRPC、Ray 或队列驱动的远程 Environment Worker。

## 模型协议

每轮输入是一段自然语言，由以下部分按需组成：

```text
任务 + 可用文件 + 字段说明 + 硬约束 + 输出要求
当前压缩进度 + 工作文件
最新 stdout/stderr
必要时读取的相关源码
```

模型只输出一个 JSON：

```json
{
  "reason": "当前状态 -> 目标差距 -> 动作选择 -> 选择依据与预期反馈",
  "action": {
    "type": "run",
    "cmd": "python solve.py"
  },
  "state_delta": "后续仍有用的新事实，没有则为空字符串"
}
```

`reason` 采用自适应长度，不设置固定句数，但语义顺序固定为“当前状态 → 目标差距 → 动作选择 → 选择依据与预期反馈”。简单的确定性转换可以直接说明依据；算法选择、约束冲突、运行错误和质量取舍应展开到足以支持决策。它不应只是“下一步运行脚本”一类动作复述。长期记忆仍由 `state_delta` 承担，因此 Harness 不会把整段推理在后续轮次反复累积。

动作只有四种：

| 动作 | 参数 | 用途 |
|---|---|---|
| `write` | `path/content/description` | 创建或完整覆盖文件 |
| `read` | `paths` | 读取最多三个必要文本文件 |
| `run` | `cmd` | 执行分析、求解或验证命令 |
| `finish` | `path/content` | 公开产物检查通过后写报告并结束 |

`write` 同时承担新建和修改，避免让 4B 模型学习两套高度相似的代码写入协议。`finish` 只做轻量完成门禁，不要求模型额外实现一套独立裁判。

## 执行后端

`ActionExecutor` 通过统一 `ExecutionBackend` 运行 `run` 动作：

| Backend | 用途 | 隔离强度 |
|---|---|---|
| `BubblewrapBackend` | 单机生产与快速 rollout | Linux namespace、默认禁网 |
| `DockerBackend` | PGRT、ACD、Agentic RL 和正式评估 | 临时容器、只读根文件系统、默认禁网 |
| `ProcessBackend` | 可信本地调试与单元测试 | 无文件系统和网络隔离 |

DockerBackend 每次 `run` 创建一个临时容器，宿主工作区在动作间持久化。容器只有 `/workspace` 可写，`/workspace/test` 使用更具体的只读挂载；容器还会移除 Linux capabilities，启用 `no-new-privileges`，限制内存、CPU、进程数、文件大小和命令时间。镜像不会在运行时自动拉取。

先在仓库根目录构建固定镜像：

```bash
docker build \
  -t dualthink-agent-runtime:py310 \
  -f agentic_training/harness/docker/Dockerfile \
  .
```

检查 Docker 后端：

```bash
python -m agentic_training.harness doctor \
  --workspace /path/to/workspace \
  --sandbox docker \
  --docker-image dualthink-agent-runtime:py310
```

不要向容器挂载 Docker Socket、SSH key、模型 API key、私有 verifier 或 Benchmark 隐藏数据。

## CLI

在仓库根目录运行：

```bash
# 检查 Schema 和生产沙箱
python -m agentic_training.harness doctor --workspace /path/to/workspace

# 创建会话
python -m agentic_training.harness init \
  --task-dir agentic_training/problems/tasks/TASK_001 \
  --session-dir runs/task_001 \
  --sandbox docker

# 查看下一轮自然语言输入
python -m agentic_training.harness input --session-dir runs/task_001

# 执行一个模型动作
python -m agentic_training.harness step \
  --session-dir runs/task_001 \
  --output next_action.json

# 查看状态与轨迹
python -m agentic_training.harness show --session-dir runs/task_001
```

连接 OpenAI-compatible 推理服务执行完整 rollout：

```bash
python -m agentic_training.harness rollout \
  --task-dir agentic_training/problems/tasks/TASK_001 \
  --session-dir runs/task_001 \
  --base-url http://127.0.0.1:8000/v1 \
  --model student-model \
  --system-prompt agentic_training/prompts/system_prompt.md
```

若动作执行期间进程中断，普通 `open/input/step` 会拒绝继续。确认接受回滚后执行：

```bash
python -m agentic_training.harness recover \
  --session-dir runs/task_001 \
  --discard-pending
```

## 会话文件

- `workspace/`：公开输入和模型工作文件。
- `runtime_state.json`：最近一次原子提交的状态。
- `runtime_journal.jsonl`：动作 intent/result/abort 日志。
- `.pending_workspace/`：只在动作事务期间存在的恢复快照。

运行测试：

```bash
python -m unittest discover -s agentic_training/harness/tests -v
```
