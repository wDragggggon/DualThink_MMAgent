"""Teacher-routed TRACE mode for PGRT skill diagnosis."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from agentic_training.harness.client import OpenAICompatibleClient, extract_json_object

from .judge import compact_teacher_payload
from .skills import SKILL_BUCKETS


NO_FAILURE_SKILL = "none"
PGRT_PRIORITIES = ("exclude", "pending", "low", "medium", "high")

PGRT_SIGNAL_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["skill", "error", "priority"],
    "properties": {
        "skill": {"enum": [NO_FAILURE_SKILL, *SKILL_BUCKETS]},
        "error": {"type": "string", "minLength": 1, "maxLength": 800},
        "priority": {"enum": list(PGRT_PRIORITIES)},
    },
    "additionalProperties": False,
}

TEACHER_DIAGNOSIS_SCHEMA: dict[str, Any] = {
    **PGRT_SIGNAL_SCHEMA,
    "properties": {
        **PGRT_SIGNAL_SCHEMA["properties"],
        "priority": {"enum": ["pending", "low"]},
    },
}


def _skill_definitions() -> str:
    return "\n".join(
        f"- {key}: {item['scope']}"
        for key, item in SKILL_BUCKETS.items()
    )


TEACHER_SYSTEM_PROMPT = f"""你是 TRACE 的 PGRT 技能诊断教师。你只能依据公开题面、模型真实轨迹、代码摘录和环境执行证据，判断当前模型最早出现的可训练能力错误。

可选技能只有：
{_skill_definitions()}

严格按最早因果错误归因，一条轨迹只能选择一个主要技能。不要把后续产物缺失当成上游错误之外的第二个原因。若未发现可训练错误，skill 使用 none。error 用一至三句说明具体错误事实及为什么属于该技能，不写置信度、轮次、建议、评估术语或隐藏信息。存在错误时 priority 输出 pending；skill 为 none 时 priority 输出 low。只输出符合 Schema 的 JSON 对象。"""


def validate_pgrt_signal(signal: dict[str, Any]) -> None:
    errors = sorted(
        Draft202012Validator(PGRT_SIGNAL_SCHEMA).iter_errors(signal),
        key=lambda item: list(item.path),
    )
    if errors:
        details = "; ".join(
            f"{'.'.join(map(str, error.path)) or '<root>'}: {error.message}"
            for error in errors[:8]
        )
        raise ValueError(f"PGRT signal schema validation failed: {details}")


def run_pgrt_teacher_diagnosis(
    trajectory: dict[str, Any],
    objective_report: dict[str, Any],
    *,
    problem: dict[str, Any] | None,
    workspace: Path | None,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Ask the teacher for exactly skill, error and provisional priority."""
    if not objective_report.get("gates", {}).get("integrity_clean", True):
        signal = {
            "skill": NO_FAILURE_SKILL,
            "error": "轨迹包含不允许进入训练的数据或内部引用。",
            "priority": "exclude",
        }
        validate_pgrt_signal(signal)
        return signal
    client = OpenAICompatibleClient(base_url, model, api_key)
    payload = compact_teacher_payload(trajectory, objective_report, problem, workspace)
    raw = client.complete(
        [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=900,
        json_schema=TEACHER_DIAGNOSIS_SCHEMA,
    )
    signal = extract_json_object(raw)
    skill = str(signal.get("skill", NO_FAILURE_SKILL))
    signal = {
        "skill": skill,
        "error": str(signal.get("error", "")).strip(),
        "priority": "low" if skill == NO_FAILURE_SKILL else "pending",
    }
    validate_pgrt_signal(signal)
    return signal


def calibrate_pgrt_priorities(
    signals: list[dict[str, Any]],
    *,
    medium_rate: float = 0.05,
    high_rate: float = 0.15,
) -> dict[str, Any]:
    """Replace provisional priorities using observed Fold-level frequencies."""
    if not 0 <= medium_rate < high_rate <= 1:
        raise ValueError("priority rates must satisfy 0 <= medium < high <= 1")
    usable = [signal for signal in signals if signal.get("priority") != "exclude"]
    counts = Counter(
        str(signal["skill"])
        for signal in usable
        if signal.get("skill") != NO_FAILURE_SKILL
    )
    denominator = len(usable)
    frequencies = {
        skill: count / denominator if denominator else 0.0
        for skill, count in counts.items()
    }
    priorities: dict[str, str] = {}
    for skill, frequency in frequencies.items():
        if frequency >= high_rate:
            priorities[skill] = "high"
        elif frequency >= medium_rate:
            priorities[skill] = "medium"
        else:
            priorities[skill] = "low"
    for signal in signals:
        if signal.get("priority") == "exclude":
            continue
        skill = str(signal.get("skill", NO_FAILURE_SKILL))
        signal["priority"] = "low" if skill == NO_FAILURE_SKILL else priorities[skill]
        validate_pgrt_signal(signal)
    return {
        "reviewed": len(signals),
        "usable": denominator,
        "skill_counts": dict(sorted(counts.items())),
        "skill_frequencies": {
            skill: round(value, 6) for skill, value in sorted(frequencies.items())
        },
        "priorities": dict(sorted(priorities.items())),
        "thresholds": {"medium": medium_rate, "high": high_rate},
    }


def pgrt_distribution(
    records: list[dict[str, Any]],
    calibration: dict[str, Any],
    *,
    probe_context: dict[str, Any] | None = None,
    failures: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    errors: dict[str, list[str]] = {}
    for record in records:
        signal = record["signal"]
        skill = str(signal["skill"])
        if skill == NO_FAILURE_SKILL or signal["priority"] == "exclude":
            continue
        text = str(signal["error"]).strip()
        if text and text not in errors.setdefault(skill, []):
            errors[skill].append(text)
    return {
        "version": "1.0",
        "mode": "pgrt",
        "probe_context": probe_context or {},
        **calibration,
        "errors": {skill: values[:50] for skill, values in sorted(errors.items())},
        "failed_to_diagnose": len(failures or []),
        "failures": failures or [],
    }
