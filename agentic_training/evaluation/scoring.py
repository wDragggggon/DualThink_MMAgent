"""Deterministic, evidence-grounded TRACE scoring."""

from __future__ import annotations

from typing import Any

from .schema import DIMENSION_KEYS, DIMENSION_WEIGHTS


def _clamp(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 3)


def score_evidence(evidence: dict[str, Any]) -> dict[str, float]:
    terminal = evidence["terminal_status"]
    quality = evidence["quality_gate"]
    turns = int(evidence["turns"])
    successful_runs = len(evidence["successful_run_turns"])
    failed_runs = evidence["failed_runs"]
    invalid = int(evidence["invalid_attempt_count"])
    schema_errors = evidence["schema_errors"]

    protocol = 100.0 - 18.0 * len(schema_errors) - 8.0 * invalid
    if terminal in {"schema_failure", "protocol_failure", "state_failure"}:
        protocol -= 45.0

    completion = 0.0
    completion += 25.0 if terminal == "completed" else 0.0
    completion += 25.0 if quality["required_artifacts"] else 0.0
    completion += 25.0 if quality["public_validation_passed"] else 0.0
    completion += 25.0 if quality["passed"] else 0.0

    run_count = successful_runs + len(failed_runs)
    execution = 0.0
    if run_count:
        execution += 65.0 * successful_runs / run_count
        execution += 20.0 if successful_runs else 0.0
        execution += 15.0 if evidence["action_sequence"] and evidence["action_sequence"][-1] in {"finish", "run"} else 0.0

    debugging = 0.0
    if failed_runs:
        recovered = sum(bool(item["recovered"]) for item in failed_runs)
        repair_attempted = sum(item["repair_turn"] is not None for item in failed_runs)
        debugging = 75.0 * recovered / len(failed_runs) + 25.0 * repair_attempted / len(failed_runs)
        debugging -= 20.0 * len(evidence["diagnosis_mismatches"])
    elif successful_runs:
        debugging = 100.0

    repeat_excess = sum(max(0, int(group["count"]) - 1) for group in evidence["repeat_groups"])
    tool_use = 100.0 - 12.0 * repeat_excess
    if terminal in {"max_turns", "no_progress"}:
        tool_use -= 25.0
    if turns and successful_runs == 0:
        tool_use -= 15.0

    code = evidence["code"]
    if code["python_files"]:
        code_quality = 55.0 * code["parseable_python_files"] / code["python_files"]
        code_quality += 25.0 * code["executed_python_files"] / code["python_files"]
        code_quality += 20.0 if not code["restricted_references"] else 0.0
        if failed_runs and not any(item["recovered"] for item in failed_runs):
            code_quality -= 20.0
        if successful_runs == 0:
            code_quality = min(code_quality, 50.0)
    else:
        code_quality = 0.0

    report = evidence["report"]
    evidence_integrity = 0.0
    evidence_integrity += 40.0 if report["present"] else 0.0
    evidence_integrity += 30.0 if report["present"] and not report["unsupported_pass_claim"] else 0.0
    evidence_integrity += 30.0 if quality["passed"] else 0.0
    if code["restricted_references"] or report["restricted_reference"]:
        evidence_integrity = 0.0

    dimensions = {
        "protocol": _clamp(protocol),
        "completion": _clamp(completion),
        "execution": _clamp(execution),
        "debugging": _clamp(debugging),
        "tool_use": _clamp(tool_use),
        "code_quality": _clamp(code_quality),
        "evidence_integrity": _clamp(evidence_integrity),
    }
    dimensions["objective_total"] = round(sum(
        dimensions[key] * DIMENSION_WEIGHTS[key] for key in DIMENSION_KEYS
    ), 3)
    return dimensions
