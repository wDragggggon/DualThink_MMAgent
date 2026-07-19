"""Deterministic evidence extraction from an Agent Runtime trajectory."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_training.harness.schemas import REGISTRY


EXCEPTION_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b")
RESTRICTED_RE = re.compile(
    r"(?:\bverifier\b|\bbenchmark\b|benchmark_v1/data/private|hidden[_ -]?answer|"
    r"test_labels|future_truth|隐藏答案|私有验证器|私有评估|评估\s*agent|评测代理)",
    re.IGNORECASE,
)
PASS_CLAIM_RE = re.compile(r"(?:检查|验证|约束|结果).{0,12}(?:通过|满足)|全部.{0,8}(?:通过|完成)")


def _action_signature(action: dict[str, Any]) -> str:
    normalized = dict(action)
    if "content" in normalized:
        content = str(normalized.pop("content"))
        normalized["content_sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _error_info(event: dict[str, Any]) -> dict[str, Any]:
    result = event.get("environment_result", {}).get("results", {})
    stderr = str(result.get("stderr", ""))
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    digest = lines[-1] if lines else ""
    matches = EXCEPTION_RE.findall(stderr)
    error_type = matches[-1] if matches else ""
    return {
        "turn_id": int(event.get("turn_id", -1)),
        "error_type": error_type,
        "digest": digest[:500],
    }


def _reason_error_type(reason: str) -> str:
    matches = EXCEPTION_RE.findall(reason)
    if matches:
        return matches[-1]
    lowered = reason.lower()
    if "语法错误" in reason or "syntax error" in lowered:
        return "SyntaxError"
    if "键错误" in reason or "key error" in lowered:
        return "KeyError"
    if "类型错误" in reason or "type error" in lowered:
        return "TypeError"
    return ""


def _consecutive_repeats(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    previous = ""
    for event in events:
        action = event.get("output", {}).get("action", {})
        signature = _action_signature(action)
        if signature == previous:
            current.append(event)
        else:
            if len(current) >= 2:
                groups.append({
                    "action_type": current[0].get("output", {}).get("action", {}).get("type", ""),
                    "turns": [int(item.get("turn_id", -1)) for item in current],
                    "count": len(current),
                    "signature": previous,
                })
            current = [event]
            previous = signature
    if len(current) >= 2:
        groups.append({
            "action_type": current[0].get("output", {}).get("action", {}).get("type", ""),
            "turns": [int(item.get("turn_id", -1)) for item in current],
            "count": len(current),
            "signature": previous,
        })
    return groups


def _schema_errors(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for event in events:
        turn = int(event.get("turn_id", -1))
        try:
            REGISTRY.validate_action(event.get("output"))
        except Exception as exc:
            errors.append({"turn_id": turn, "kind": "action", "error": str(exc)[:500]})
        try:
            REGISTRY.validate_observation(event.get("environment_result"))
        except Exception as exc:
            errors.append({"turn_id": turn, "kind": "observation", "error": str(exc)[:500]})
    return errors


def _recovery_evidence(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        action = event.get("output", {}).get("action", {})
        observation = event.get("environment_result", {})
        if action.get("type") != "run" or observation.get("ok"):
            continue
        item = _error_info(event)
        later = events[index + 1 :]
        writes = [
            int(candidate.get("turn_id", -1))
            for candidate in later
            if candidate.get("output", {}).get("action", {}).get("type") == "write"
        ]
        successful_runs = [
            int(candidate.get("turn_id", -1))
            for candidate in later
            if candidate.get("output", {}).get("action", {}).get("type") == "run"
            and candidate.get("environment_result", {}).get("ok")
        ]
        item.update({
            "repair_turn": writes[0] if writes else None,
            "verification_turn": successful_runs[0] if successful_runs and writes and successful_runs[0] > writes[0] else None,
        })
        item["recovered"] = item["verification_turn"] is not None
        failures.append(item)
    return failures


def _diagnosis_mismatches(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    active_error: dict[str, Any] | None = None
    for event in events:
        action = event.get("output", {}).get("action", {})
        observation = event.get("environment_result", {})
        reason = str(event.get("output", {}).get("reason", ""))
        asserted = _reason_error_type(reason)
        if active_error and asserted and active_error["error_type"] and asserted != active_error["error_type"]:
            mismatches.append({
                "turn_id": int(event.get("turn_id", -1)),
                "expected_error_type": active_error["error_type"],
                "asserted_error_type": asserted,
                "source_turn": active_error["turn_id"],
            })
        if action.get("type") == "run":
            if observation.get("ok"):
                active_error = None
            else:
                active_error = _error_info(event)
    return mismatches


def _code_evidence(workspace: Path | None, events: list[dict[str, Any]]) -> dict[str, Any]:
    if workspace is None or not workspace.is_dir():
        return {
            "workspace_available": False,
            "python_files": 0,
            "parseable_python_files": 0,
            "executed_python_files": 0,
            "syntax_errors": [],
            "restricted_references": [],
        }
    run_commands = "\n".join(
        str(event.get("output", {}).get("action", {}).get("cmd", ""))
        for event in events
        if event.get("output", {}).get("action", {}).get("type") == "run"
    )
    files = [
        path for path in workspace.rglob("*.py")
        if "test" not in path.relative_to(workspace).parts and "__pycache__" not in path.parts
    ]
    parseable = 0
    executed = 0
    syntax_errors: list[dict[str, Any]] = []
    restricted: list[dict[str, Any]] = []
    for path in files:
        relative = str(path.relative_to(workspace))
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            ast.parse(text)
            parseable += 1
        except SyntaxError as exc:
            syntax_errors.append({"path": relative, "line": exc.lineno or 0, "message": exc.msg})
        if path.name in run_commands or relative in run_commands:
            executed += 1
        if RESTRICTED_RE.search(text):
            restricted.append({"path": relative, "source": "code"})
    output_text = json.dumps(
        [event.get("output", {}) for event in events], ensure_ascii=False
    )
    if RESTRICTED_RE.search(output_text):
        restricted.append({"path": "<trajectory-output>", "source": "trajectory"})
    return {
        "workspace_available": True,
        "python_files": len(files),
        "parseable_python_files": parseable,
        "executed_python_files": executed,
        "syntax_errors": syntax_errors,
        "restricted_references": restricted,
    }


def _report_evidence(
    workspace: Path | None,
    problem: dict[str, Any] | None,
    quality_passed: bool,
) -> dict[str, Any]:
    candidates: list[str] = []
    if problem:
        candidates.extend(
            str(item.get("path", ""))
            for item in problem.get("required_outputs", [])
            if str(item.get("path", "")).lower().endswith((".md", ".txt"))
        )
    candidates.append("submission/report.md")
    report_path = ""
    report_text = ""
    if workspace and workspace.is_dir():
        for candidate in dict.fromkeys(candidates):
            path = workspace / candidate
            if path.is_file() and path.stat().st_size > 0:
                report_path = candidate
                report_text = path.read_text(encoding="utf-8", errors="replace")
                break
    unsupported_pass_claim = bool(report_text and not quality_passed and PASS_CLAIM_RE.search(report_text))
    return {
        "present": bool(report_text.strip()),
        "path": report_path,
        "characters": len(report_text),
        "unsupported_pass_claim": unsupported_pass_claim,
        "restricted_reference": bool(RESTRICTED_RE.search(report_text)),
    }


def extract_evidence(
    trajectory: dict[str, Any],
    *,
    workspace: Path | None = None,
    problem: dict[str, Any] | None = None,
) -> dict[str, Any]:
    events = list(trajectory.get("events", []))
    action_types = [
        str(event.get("output", {}).get("action", {}).get("type", "unknown"))
        for event in events
    ]
    successful_runs = [
        int(event.get("turn_id", -1))
        for event in events
        if event.get("output", {}).get("action", {}).get("type") == "run"
        and event.get("environment_result", {}).get("ok")
    ]
    failed_runs = _recovery_evidence(events)
    quality = trajectory.get("quality_gate", {})
    validation = quality.get("public_validation", {})
    schema_errors = _schema_errors(events)
    repeats = _consecutive_repeats(events)
    code = _code_evidence(workspace, events)
    report = _report_evidence(workspace, problem, bool(quality.get("passed")))
    invalid_attempts = trajectory.get("invalid_attempts", [])
    return {
        "terminal_status": str(trajectory.get("terminal_status", "missing")),
        "turns": len(events),
        "action_counts": dict(Counter(action_types)),
        "action_sequence": action_types,
        "successful_run_turns": successful_runs,
        "failed_runs": failed_runs,
        "schema_errors": schema_errors,
        "invalid_attempt_count": len(invalid_attempts) if isinstance(invalid_attempts, list) else 0,
        "repeat_groups": repeats,
        "max_repeat_streak": max((item["count"] for item in repeats), default=1 if events else 0),
        "diagnosis_mismatches": _diagnosis_mismatches(events),
        "quality_gate": {
            "passed": bool(quality.get("passed")),
            "required_artifacts": bool(quality.get("required_artifacts")),
            "public_validation_passed": bool(validation.get("passed")),
            "public_validation_errors": list(validation.get("errors", [])),
            "successful_runs": int(quality.get("successful_runs", len(successful_runs))),
        },
        "code": code,
        "report": report,
    }
