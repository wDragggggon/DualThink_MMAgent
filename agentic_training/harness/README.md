# Agent Runtime

`agentic_training/harness/` 是项目唯一的 Agent 执行入口。它把自然语言任务转换为有状态的多轮交互，并负责模型不应承担的机械工作：Schema 校验、命令隔离、上下文组装、文件登记、公开产物检查和中断恢复。

## 职责边界

模型负责：

- 根据当前任务、进度和最新反馈选择一个下一动作。
- 编写或覆盖工作文件。
- 读取必要源码并根据真实错误修改。
- 执行程序，在已有证据后生成最终报告。

Harness 负责：

- 先读取 `test/test.json` 并渲染成自然语言任务；工作区只复制声明的 `test/data/` 公开输入，不向模型暴露题面元数据文件。
- 校验 Action、Observation、Summary 三个 Schema。
- 原样保存已执行轮次的 `reason`，并确定性维护当前文件及其最近结果。
- 每轮只向下一轮提供最新一次 Observation，不重复累积旧 stdout/stderr。
- 在只读公开输入的工作区内执行命令，默认使用 bubblewrap 禁网隔离。
- 每次成功运行后检查规定产物是否存在、CSV 字段是否正确、数据是否为空以及数值是否有限。
- 读取工作区外的声明式检查契约，验证主键覆盖与唯一性、数值类型和范围、列间关系及简单聚合约束。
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
首轮：任务 + 可用文件 + 硬约束 + 输出要求
后续轮：Summary(reason_history + run_state) + 最新 Observation
```

第一轮不显示空 Summary 或空 Observation。`reason_history` 按真实轮次原样累计，不截断、不改写，也不做模型摘要；`run_state` 只记录当前工作文件、用途和最近结果。Observation 只保留一轮：新动作产生反馈后，上一条反馈即被替换。字段字典仍可保存在任务元数据中，模型可以通过 `read` 获得数据结构与少量样例，生成的 Python 程序直接读取完整文件。

模型只输出一个 JSON：

```json
{
  "reason": "当前状态 -> 目标差距 -> 动作选择 -> 选择依据与预期反馈",
  "action": {
    "type": "run",
    "cmd": "python solve.py"
  }
}
```

`reason` 使用自然的决策推理，保留真正影响动作选择的事实与依据，不要求固定标签或句数。它会作为下一轮 `reason_history` 的一项原样返回，因此模型可以看到自己此前的工作判断；执行事实仍以 Observation 和 `run_state` 为准，历史理由不能覆盖真实环境结果。

动作只有四种：

| 动作 | 参数 | 用途 |
|---|---|---|
| `write` | `path/content/description` | 创建或完整覆盖文件 |
| `read` | `paths` | 读取最多三个必要文件；数据返回结构化预览，源码返回有界全文 |
| `run` | `cmd` | 执行分析、求解或验证命令 |
| `finish` | `path/content` | 公开产物检查通过后写报告并结束 |

`write` 同时承担新建和修改，避免让 4B 模型学习两套高度相似的代码写入协议。`finish` 只做轻量完成门禁，不要求模型额外实现一套独立裁判。

每道题可以在 `runtime/artifact_checks.json` 声明公开可机械验证的硬约束。该文件不会复制到模型工作区，也不会注入模型上下文；Harness 在成功 `run` 后执行检查，并只把简短失败事实反馈给模型。当前支持复合主键覆盖与唯一性、数值/整数上下界、允许值、同一行列间比较、`sum/min/max/count` 聚合比较，以及 JSON 单元格中的递归有限数检查。它不包含隐藏答案，也不判断算法最优性。

`read` 由 Harness 执行，不要求模型生成读取代码。`config.csv` 这类小型契约文件返回全文；CSV/TSV/JSONL 数据只返回行数、字段和前 3 条样例，并明确剩余行数；Python、Markdown 等工作源码在总字符预算内返回全文。读取结果作为一次 Observation 提供，下一动作完成后不再重复注入。这样模型可以理解结构和修复代码，同时不会把整份数据塞入上下文。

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

PGRT 对冻结的 Probe Fold 执行并发 rollout：

```bash
python -m agentic_training.harness batch-rollout \
  --problem-root agentic_training/probes/pgrt_cycle_001 \
  --fold-manifest agentic_training/probes/pgrt_cycle_001/probe_folds.json \
  --fold-id fold_01 \
  --session-root runs/pgrt/cycle_001/fold_01/sessions \
  --base-url http://127.0.0.1:8000/v1 \
  --model student-model \
  --checkpoint-ref checkpoint_0 \
  --system-prompt agentic_training/prompts/system_prompt.md \
  --concurrency 6 \
  --sandbox docker
```

批量入口先校验题库清单哈希，再为每个任务创建独立会话。已有 `trajectory.json` 默认复用，适合中断续跑；`--overwrite` 才会重跑。`RUN_MANIFEST.json` 区分任务质量失败与基础设施失败，并记录 Fold、模型和 checkpoint 来源。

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
