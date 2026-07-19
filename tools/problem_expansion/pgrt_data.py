"""Generate short PGRT supervision from real teacher rollouts."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agentic_training.harness.client import OpenAICompatibleClient
from agentic_training.harness.config import RuntimeConfig
from agentic_training.harness.rollout import run_model_session


PRIVATE_TEACHER_GUIDANCE = """

你正在生成可真实执行的高质量示范。请完整解决当前公开任务，并重点避免下面指出的能力错误。该说明仅用于提高示范质量，禁止在 reason、代码、报告或产物中提到本说明、技能分类、优先级、训练、评估、TRACE 或 PGRT。

需要避免的错误：{error}
对应能力要求：{guidance}
"""

SKILL_GUIDANCE = {
    "protocol": "每轮输出严格符合动作 JSON Schema，并使参数与动作语义一致。",
    "understanding": "准确理解题面、字段关系和公开参数，只在必要时读取或分析数据。",
    "strategy": "在实现前选择能满足目标与公开约束的正确方法。",
    "implementation": "把方法正确实现为可解析、可执行且覆盖边界情况的代码。",
    "workflow": "根据现有证据选择有效下一动作，避免重复、停滞或跳过必要执行。",
    "debugging": "若真实运行失败，依据 stderr 最小修复并立即复跑。",
    "completion": "以真实运行和公开检查为依据，补齐产物并写中文最终报告。",
}

FORBIDDEN_VISIBLE_TERMS = (
    "TRACE",
    "PGRT",
    "技能桶",
    "错误桶",
    "训练优先级",
    "教师归因",
)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _action_type(event: dict[str, Any]) -> str:
    return str(event.get("output", {}).get("action", {}).get("type", ""))


def _run_ok(event: dict[str, Any]) -> bool:
    return _action_type(event) == "run" and bool(event.get("environment_result", {}).get("ok"))


def _run_failed(event: dict[str, Any]) -> bool:
    return _action_type(event) == "run" and not bool(event.get("environment_result", {}).get("ok"))


def _pair_ending_in_run(events: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    for index in range(1, len(events)):
        if _run_ok(events[index]) and _action_type(events[index - 1]) in {"read", "write"}:
            return events[index - 1:index + 1]
    return None


def select_short_events(
    trajectory: dict[str, Any],
    skill: str,
) -> list[dict[str, Any]]:
    """Select one or two real turns that demonstrate the requested skill."""
    if not trajectory.get("quality_gate", {}).get("passed"):
        raise ValueError("teacher trajectory did not pass the Harness quality gate")
    events = list(trajectory.get("events", []))
    if not events:
        raise ValueError("teacher trajectory has no events")

    if skill == "protocol":
        selected = events[:1]
    elif skill == "understanding":
        selected = next(
            ([event] for event in events if _action_type(event) == "read"),
            events[:1],
        )
    elif skill in {"strategy", "implementation"}:
        selected = next(
            ([event] for event in events if _action_type(event) == "write"),
            events[:1],
        )
    elif skill == "workflow":
        selected = _pair_ending_in_run(events) or events[:1]
    elif skill == "debugging":
        selected = None
        for failed_index, event in enumerate(events):
            if not _run_failed(event):
                continue
            for repair_index in range(failed_index + 1, len(events) - 1):
                if (
                    _action_type(events[repair_index]) == "write"
                    and _run_ok(events[repair_index + 1])
                ):
                    selected = events[repair_index:repair_index + 2]
                    break
            if selected:
                break
        if selected is None:
            raise ValueError("debugging sample lacks a real failure-repair-rerun chain")
    elif skill == "completion":
        selected = None
        for index in range(1, len(events)):
            if _action_type(events[index]) == "finish" and _run_ok(events[index - 1]):
                selected = events[index - 1:index + 1]
                break
        if selected is None:
            raise ValueError("completion sample lacks adjacent successful run and finish")
    else:
        raise ValueError(f"unsupported PGRT skill: {skill}")

    if not 1 <= len(selected) <= 2:
        raise RuntimeError("short trajectory selection exceeded the one/two-turn policy")
    visible = json.dumps(selected, ensure_ascii=False)
    leaked = [term for term in FORBIDDEN_VISIBLE_TERMS if term.lower() in visible.lower()]
    if leaked:
        raise ValueError(f"private generation metadata leaked into trajectory: {leaked}")
    return selected


def generate_pgrt_data(
    *,
    problem_root: Path,
    plan_path: Path,
    output_root: Path,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    runtime_config: RuntimeConfig,
    concurrency: int = 6,
    temperature: float = 0.1,
    top_p: float = 0.9,
    max_tokens: int = 3072,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run teacher episodes concurrently, then extract clean short supervision."""
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    problem_root = problem_root.resolve()
    output_root = output_root.resolve()
    plan = _read_object(plan_path.resolve())
    if plan.get("role") != "pgrt_replay_generation":
        raise ValueError("plan is not a PGRT replay-generation plan")
    plans = plan.get("plans")
    if not isinstance(plans, list) or not plans:
        raise ValueError("PGRT plan contains no tasks")
    output_root.mkdir(parents=True, exist_ok=True)

    def run_one(item: dict[str, Any]) -> dict[str, Any]:
        task_id = str(item["task_id"])
        signal = item.get("signal", {})
        skill = str(signal.get("skill", ""))
        if skill not in SKILL_GUIDANCE:
            raise ValueError(f"unsupported skill in plan: {skill}")
        error = str(signal.get("error", "")).strip()
        if not error:
            raise ValueError(f"missing observed error for {task_id}")
        session_dir = output_root / "sessions" / task_id
        trajectory_path = session_dir / "trajectory.json"
        if trajectory_path.is_file() and not overwrite:
            trajectory = _read_object(trajectory_path)
            source = "reused"
        else:
            client = OpenAICompatibleClient(base_url, model, api_key)
            private_prompt = system_prompt + PRIVATE_TEACHER_GUIDANCE.format(
                error=error,
                guidance=SKILL_GUIDANCE[skill],
            )
            trajectory = run_model_session(
                task_dir=problem_root / "tasks" / task_id,
                session_dir=session_dir,
                client=client,
                system_prompt=private_prompt,
                config=runtime_config,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                overwrite=overwrite,
            )
            source = "executed"
        selected = select_short_events(trajectory, skill)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for event in selected:
            messages.extend([
                {"role": "user", "content": str(event.get("input", ""))},
                {
                    "role": "assistant",
                    "content": json.dumps(event.get("output", {}), ensure_ascii=False),
                },
            ])
        return {
            "sample": {
                "sample_id": f"{task_id}_{skill}",
                "task_id": task_id,
                "trajectory_id": str(trajectory.get("trajectory_id", task_id)),
                "messages": messages,
            },
            "private": {
                "sample_id": f"{task_id}_{skill}",
                "signal": signal,
                "selected_turns": [event.get("turn_id") for event in selected],
                "source": source,
            },
        }

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run_one, item): str(item["task_id"]) for item in plans}
        for future in as_completed(futures):
            task_id = futures[future]
            try:
                accepted.append(future.result())
            except Exception as exc:
                rejected.append({"task_id": task_id, "error": str(exc)[:1000]})
    accepted.sort(key=lambda item: item["sample"]["sample_id"])
    rejected.sort(key=lambda item: item["task_id"])

    sample_path = output_root / "pgrt_short_trajectories.jsonl"
    index_path = output_root / "pgrt_private_index.jsonl"
    rejected_path = output_root / "pgrt_rejected.jsonl"
    sample_path.write_text(
        "".join(json.dumps(item["sample"], ensure_ascii=False) + "\n" for item in accepted),
        encoding="utf-8",
    )
    index_path.write_text(
        "".join(json.dumps(item["private"], ensure_ascii=False) + "\n" for item in accepted),
        encoding="utf-8",
    )
    rejected_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rejected),
        encoding="utf-8",
    )
    status = {
        "mode": "pgrt",
        "planned": len(plans),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "sample_file": str(sample_path),
        "private_index": str(index_path),
        "rejected_file": str(rejected_path),
    }
    (output_root / "PGRT_GENERATION_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return status
