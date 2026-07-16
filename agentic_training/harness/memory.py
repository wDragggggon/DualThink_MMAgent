"""Natural-language model input and bounded Harness-owned working state."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .schemas import REGISTRY


def initial_summary() -> dict[str, Any]:
    return {"step": 0, "state": "尚未执行动作。", "files": []}


def observation_core(observation: dict[str, Any]) -> str:
    label = "成功" if observation["ok"] else "失败"
    results = observation.get("results", {})
    channels = [name for name in ("stdout", "stderr") if results.get(name)]
    return f"{label}，返回 {'/'.join(channels)}" if channels else label


def append_bounded_state(current: str, segment: str, max_chars: int = 2800) -> str:
    lines = [] if not current or current == "尚未执行动作。" else current.splitlines()
    lines.append(segment)
    while len("\n".join(lines)) > max_chars and len(lines) > 2:
        lines.pop(0)
    return "\n".join(lines)[-max_chars:]


def _action_label(action: dict[str, Any]) -> str:
    action_type = action["type"]
    if action_type in {"write", "finish"}:
        return f"{action_type} {action['path']}"
    if action_type == "read":
        return f"read {', '.join(action['paths'])}"
    return f"run {action['cmd']}"


def _problem_descriptions(problem: dict[str, Any]) -> dict[str, str]:
    return {
        item["path"]: item.get("description", "题目要求的提交产物")
        for item in problem.get("required_outputs", [])
    }


def update_summary(
    summary: dict[str, Any] | None,
    output: dict[str, Any],
    observation: dict[str, Any],
    files_changed: list[str],
    step: int,
    problem: dict[str, Any],
    workspace: Path | None = None,
) -> dict[str, Any]:
    REGISTRY.validate_action(output)
    REGISTRY.validate_observation(observation)
    updated = copy.deepcopy(summary or initial_summary())
    REGISTRY.validate_summary(updated)

    note = output["state_delta"].strip()
    segment = f"[步骤 {step}] {_action_label(output['action'])}：{observation_core(observation)}。"
    if note:
        segment += f" 关键进展：{note}"
    updated["step"] = step
    updated["state"] = append_bounded_state(updated["state"], segment)

    registry = {item["path"]: item for item in updated["files"]}
    descriptions = _problem_descriptions(problem)
    action = output["action"]
    if action["type"] == "write":
        descriptions[action["path"]] = action["description"]
    if action["type"] == "finish":
        descriptions[action["path"]] = descriptions.get(action["path"], "最终任务报告")
    for relative in sorted(files_changed):
        if relative.startswith("test/") or "__pycache__" in relative:
            continue
        if workspace is not None and not (workspace / relative).exists():
            registry.pop(relative, None)
            continue
        registry[relative] = {
            "path": relative,
            "description": descriptions.get(
                relative,
                registry.get(relative, {}).get("description", "运行过程中生成的工作文件"),
            ),
        }
    updated["files"] = [registry[key] for key in sorted(registry)]
    REGISTRY.validate_summary(updated)
    return updated


def _list_section(title: str, items: list[str], empty: str = "无") -> list[str]:
    return [title, *(f"- {item}" for item in items)] if items else [title, f"- {empty}"]


def render_problem(problem: dict[str, Any]) -> str:
    lines = [
        "# 任务",
        f"标题：{problem.get('title', problem.get('problem_id', '未命名任务'))}",
    ]
    if problem.get("background"):
        lines.append(f"背景：{problem['background']}")
    lines.append(f"要求：{problem.get('task', '')}")
    lines.extend(_list_section(
        "\n## 可用文件",
        [f"{item['path']}：{item.get('description', '')}" for item in problem.get("input_files", [])],
    ))
    dictionary = problem.get("data_dictionary", {})
    lines.extend(_list_section(
        "\n## 数据字段",
        [f"{key}：{value}" for key, value in dictionary.items()],
    ))
    lines.extend(_list_section("\n## 硬约束", list(problem.get("constraints", []))))
    outputs = []
    for item in problem.get("required_outputs", []):
        fields = f"；字段：{', '.join(item.get('fields', []))}" if item.get("fields") else ""
        outputs.append(f"{item['path']}{fields}；{item.get('description', '')}")
    lines.extend(_list_section("\n## 输出要求", outputs))
    return "\n".join(lines)


def render_observation(observation: dict[str, Any] | None) -> str:
    if observation is None:
        return "# 最新环境反馈\n尚未执行动作。"
    results = observation.get("results", {})
    lines = [
        "# 最新环境反馈",
        f"动作：{observation['action']}",
        f"状态：{'成功' if observation['ok'] else '失败'}",
    ]
    if "cmd" in results:
        lines.append(f"命令：{results['cmd']}")
    if "exit_code" in results:
        lines.append(f"退出码：{results['exit_code']}")
    if results.get("stdout"):
        lines.extend(["stdout:", results["stdout"]])
    if results.get("stderr"):
        lines.extend(["stderr:", results["stderr"]])
    return "\n".join(lines)


def model_input(
    problem: dict[str, Any],
    summary: dict[str, Any] | None,
    latest_obs: dict[str, Any] | None,
    source_context: dict[str, Any] | None,
) -> str:
    state = summary or initial_summary()
    files = [f"{item['path']}：{item['description']}" for item in state["files"]]
    sections = [
        render_problem(problem),
        "\n# 当前进度\n" + state["state"],
        "\n" + "\n".join(_list_section("# 工作文件", files)),
        "\n" + render_observation(latest_obs),
    ]
    if source_context is not None:
        source_lines = ["\n# 已读取的相关文件"]
        for item in source_context.get("files", []):
            source_lines.extend([f"\n## {item['path']}", "```", item["content"], "```"])
        sections.append("\n".join(source_lines))
    sections.append("\n请根据以上当前状态，只输出一个符合协议的下一动作 JSON。")
    return "\n".join(sections)


def trajectory_score(trajectory: dict[str, Any]) -> tuple[int, int, int, int]:
    events = trajectory.get("events", [])
    completed = int(trajectory.get("terminal_status") == "completed")
    successful_runs = sum(
        event.get("environment_result", {}).get("ok", False)
        and event.get("output", {}).get("action", {}).get("type") == "run"
        for event in events
    )
    unique_files = len({
        path
        for event in events
        for path in event.get("files_changed", [])
        if not path.startswith("test/")
    })
    quality_pass = int(trajectory.get("quality_gate", {}).get("passed", False))
    return completed, quality_pass, len(events), successful_runs + unique_files
