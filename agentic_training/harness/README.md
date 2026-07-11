# Harness 实现边界

最小 harness 包含 context、protocol、memory、workspace、observation、trace、loop，以及 `code/read/edit/run/report` 五个 executor。

## 首轮与记忆

首轮输入为 `problem + current_summary=null + latest_obs=null`。模型在第一次 `memory_update` 中提炼 `goal` 和 `hard_constraints`；harness 执行动作后才建立 summary。

`summary.state` 是带步骤号的有界滚动状态。每个步骤合并模型给出的增量 state、动作成败以及是否返回 stdout/stderr；不复制、截断或改写 stdout/stderr 内容。原始内容只留在 latest_obs 和 trace。

`summary.files` 每项只有 `path/description`。模型在 `code/edit/report` 动作中提前声明本轮新建或修改的文件；若新脚本运行后会生成提交文件，也应在创建脚本时声明其路径和用途。harness 根据真实文件变化决定何时把这些文件登记到 summary，模型不能自行声明文件已经存在。

## Observation

模型可见观测固定为：

```json
{
  "action": "run",
  "ok": false,
  "results": {
    "cmd": "python solve.py",
    "exit_code": 1,
    "stdout": "原始标准输出",
    "stderr": "原始 traceback"
  }
}
```

`results` 只允许 `cmd/exit_code/stdout/stderr`，按动作需要出现。code、edit、read、report 的直接结果也通过 stdout/stderr 原文表达，不暴露 hash、字节数、内部文件快照或错误分类标签。

executor 内部仍记录真实文件变化和 read 结果，用于维护 summary 与 source_context；这些内部元数据在序列化训练轨迹前移除。

## 错误修改

```text
run 或自检失败
  -> 根据 latest_obs 与 summary.files.description 选择文件
  -> read(paths)
  -> harness 把 path/content 放入 source_context，同时保留原失败 latest_obs
  -> edit(path, 完整 content)
  -> run 重新验证
```

read 只读取少量源码或文本，不负责数据画像。CSV/Excel 分析由模型创建诊断代码再 run，避免把大表直接放进上下文。

## 动作约束

- `code(path, content)`：只创建不存在的新文件。
- `read(paths)`：错误修复时读取 1 至 3 个文本文件。
- `edit(path, content)`：修改已读取的现有文件，content 为修改后的完整文件。
- `run(cmd)`：资源、超时、网络与 shell 权限由 harness 控制。
- `report(path, content)`：只有主程序、提交产物和自检均有成功证据时接受。

题目与 evaluator 数据必须分目录保存，评测数据不能挂载进模型工作区。所有环境事实来自 executor，不能直接相信 think 或 memory_update。
