"""Natural-language model input and deterministic runtime context."""

from __future__ import annotations

import copy
import json
import shlex
from pathlib import Path
from typing import Any

from .schemas import REGISTRY


def initial_summary() -> dict[str, Any]:
    return {"reason_history": [], "run_state": []}


def compact_command(command: str, max_chars: int = 160) -> str:
    """Keep state readable without replaying inline programs or long arguments."""
    one_line = " ".join(command.split())
    if "\n" not in command and len(one_line) <= max_chars:
        return one_line
    parts = one_line.split()
    if not parts:
        return "复杂命令（详情已省略）"
    if parts[0] in {"python", "python3"} and len(parts) > 1:
        candidate = parts[1]
        if candidate.endswith(".py") and not candidate.startswith("-"):
            return f"{parts[0]} {candidate}（其余参数已省略）"
    return f"{parts[0]}（复杂命令详情已省略）"


def _problem_descriptions(problem: dict[str, Any]) -> dict[str, str]:
    return {
        item["path"]: item.get("description", "题目要求的提交产物")
        for item in problem.get("required_outputs", [])
    }


def _run_target(command: str) -> str | None:
    """Return a directly executed workspace script when the command is simple."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    if not parts:
        return None
    executable = Path(parts[0]).name
    if executable in {"python", "python3", "bash", "sh"} and len(parts) > 1:
        candidate = parts[1]
    elif parts[0].startswith("./"):
        candidate = parts[0][2:]
    else:
        return None
    if candidate.startswith("-") or Path(candidate).is_absolute() or ".." in Path(candidate).parts:
        return None
    return candidate


def _run_result(observation: dict[str, Any]) -> str:
    if not observation["ok"]:
        return "执行失败"
    stdout = observation.get("results", {}).get("stdout", "")
    if "输出结构检查未通过" in stdout or "声明式公开硬约束检查未通过" in stdout:
        return "执行成功，输出检查未通过"
    if "输出结构检查通过" in stdout and "声明式公开硬约束检查通过" in stdout:
        return "执行成功，输出检查通过"
    return "执行成功"


def update_summary(
    summary: dict[str, Any] | None,
    output: dict[str, Any],
    observation: dict[str, Any],
    files_changed: list[str],
    problem: dict[str, Any],
    workspace: Path | None = None,
) -> dict[str, Any]:
    REGISTRY.validate_action(output)
    REGISTRY.validate_observation(observation)
    updated = copy.deepcopy(summary or initial_summary())
    REGISTRY.validate_summary(updated)

    updated["reason_history"].append(output["reason"])

    registry = {item["path"]: item for item in updated["run_state"]}
    descriptions = _problem_descriptions(problem)
    action = output["action"]
    if action["type"] == "write":
        descriptions[action["path"]] = action["description"]
    if action["type"] == "finish":
        descriptions[action["path"]] = descriptions.get(action["path"], "最终任务报告")

    if action["type"] in {"write", "finish"} and observation["ok"]:
        relative = action["path"]
        if workspace is None or (workspace / relative).exists():
            registry[relative] = {
                "path": relative,
                "description": descriptions[relative],
                "result": "写入成功" if action["type"] == "write" else "最终报告写入成功",
            }

    if action["type"] == "run":
        target = _run_target(action["cmd"])
        if target and target in registry:
            registry[target]["result"] = _run_result(observation)

    generated_result = "运行生成"
    if action["type"] == "run":
        run_result = _run_result(observation)
        if "输出检查通过" in run_result:
            generated_result = "运行生成，输出检查通过"
        elif "输出检查未通过" in run_result:
            generated_result = "运行生成，输出检查未通过"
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
            "result": (
                "写入成功" if action["type"] == "write"
                else "最终报告写入成功" if action["type"] == "finish"
                else generated_result
            ),
        }
    if workspace is not None:
        for relative in list(registry):
            if not (workspace / relative).exists():
                registry.pop(relative)
    updated["run_state"] = [registry[key] for key in sorted(registry)]
    REGISTRY.validate_summary(updated)
    return updated


def _list_section(title: str, items: list[str], empty: str = "无") -> list[str]:
    return [title, *(f"- {item}" for item in items)] if items else [title, f"- {empty}"]


def render_problem(problem: dict[str, Any]) -> str:
    problem_text = problem.get("problem") or problem.get("background") or "请处理给定任务。"
    goal = problem.get("goal") or problem.get("task", "")
    requirements = list(problem.get("requirements", problem.get("constraints", [])))
    lines = ["# 问题", problem_text, "\n# 输入"]
    lines.extend(_list_section(
        "## 可用文件",
        [f"{item['path']}：{item.get('description', '')}" for item in problem.get("input_files", [])],
    ))
    dictionary = problem.get("data_dictionary", {})
    if dictionary:
        lines.extend(_list_section(
            "\n## 字段说明",
            [f"{name}：{description}" for name, description in dictionary.items()],
        ))
    parameter_dictionary = problem.get("parameter_dictionary", {})
    if parameter_dictionary:
        lines.extend(_list_section(
            "\n## 参数说明",
            [f"{name}：{description}" for name, description in parameter_dictionary.items()],
        ))
    lines.extend(["\n# 目标", goal, "\n# 要求"])
    lines.extend(_list_section("## 约束", requirements))
    outputs = []
    for item in problem.get("required_outputs", []):
        fields = f"；字段：{', '.join(item.get('fields', []))}" if item.get("fields") else ""
        outputs.append(f"{item['path']}{fields}；{item.get('description', '')}")
    lines.extend(_list_section("\n## 输出", outputs))
    return "\n".join(lines)


def render_observation(observation: dict[str, Any] | None) -> str:
    if observation is None:
        return ""
    results = observation.get("results", {})
    lines = [
        "# Observation",
        f"动作：{observation['action']}",
        f"状态：{'成功' if observation['ok'] else '失败'}",
    ]
    if "cmd" in results:
        lines.append(f"命令：{compact_command(results['cmd'])}")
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
) -> str:
    state = summary or initial_summary()
    sections = [render_problem(problem)]
    if state["reason_history"] or state["run_state"]:
        sections.append(
            "\n# Summary\n"
            + json.dumps(state, ensure_ascii=False, indent=2)
        )
    if latest_obs is not None:
        sections.append("\n" + render_observation(latest_obs))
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
