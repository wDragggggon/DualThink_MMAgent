"""Bounded working-memory updates for long-running Agent sessions."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .errors import MemoryStateError
from .schemas import REGISTRY


def observation_core(observation: dict[str, Any]) -> str:
    label = "成功" if observation["ok"] else "失败"
    results = observation.get("results", {})
    channels = [name for name in ("stdout", "stderr") if results.get(name)]
    return f"{label}；返回 {'/'.join(channels)}" if channels else label


def append_bounded_state(current: str, segment: str, max_chars: int = 2800) -> str:
    joined = f"{current}\n{segment}".strip() if current else segment
    if len(joined) <= max_chars:
        return joined
    lines = joined.splitlines()
    while len("\n".join(lines)) > max_chars and len(lines) > 2:
        lines.pop(0)
    return "\n".join(lines)[-max_chars:]


def update_summary(
    summary: dict[str, Any] | None,
    output: dict[str, Any],
    observation: dict[str, Any],
    files_changed: list[str],
    descriptions: dict[str, str],
    step: int,
    workspace: Path | None = None,
) -> dict[str, Any]:
    REGISTRY.validate_action(output)
    REGISTRY.validate_observation(observation)
    memory = output["memory_update"]
    if summary is None:
        if not memory.get("goal") or "hard_constraints" not in memory:
            raise MemoryStateError("first output must initialize goal and hard_constraints")
        updated: dict[str, Any] = {
            "goal": memory["goal"],
            "hard_constraints": list(memory["hard_constraints"]),
            "state": "",
            "files": [],
        }
    else:
        REGISTRY.validate_summary(summary)
        updated = copy.deepcopy(summary)
    segment = (
        f"[步骤 {step}] {memory['state']} 环境结果："
        f"{output['action']['type']} {observation_core(observation)}。"
    )
    updated["state"] = append_bounded_state(updated["state"], segment)
    registry = {item["path"]: item for item in updated["files"]}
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
                registry.get(relative, {}).get("description", "模型运行产生的重要工作文件"),
            ),
        }
    updated["files"] = [registry[key] for key in sorted(registry)]
    REGISTRY.validate_summary(updated)
    return updated


def model_input(
    problem: dict[str, Any],
    summary: dict[str, Any] | None,
    latest_obs: dict[str, Any] | None,
    source_context: dict[str, Any] | None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "problem": copy.deepcopy(problem),
        "current_summary": copy.deepcopy(summary),
        "latest_obs": copy.deepcopy(latest_obs),
    }
    if source_context is not None:
        value["source_context"] = copy.deepcopy(source_context)
    return value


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
