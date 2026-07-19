"""Public TRACE evaluation API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .diagnostics import build_replay_signal, diagnose
from .evidence import extract_evidence
from .schema import TRACE_VERSION, validate_trace_report
from .scoring import score_evidence
from .skills import merge_semantic_root_cause


def evaluate_trajectory(
    trajectory: dict[str, Any],
    *,
    workspace: Path | None = None,
    problem: dict[str, Any] | None = None,
    semantic_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one trajectory without requiring a teacher model or private verifier."""
    evidence = extract_evidence(trajectory, workspace=workspace, problem=problem)
    scores = score_evidence(evidence)
    findings, root_causes, failure_chain = diagnose(evidence)
    root_causes = merge_semantic_root_cause(
        root_causes,
        semantic_review,
        quality_passed=evidence["quality_gate"]["passed"],
    )
    integrity_clean = not evidence["code"]["restricted_references"] and not evidence["report"]["restricted_reference"]
    report = {
        "trace_version": TRACE_VERSION,
        "trajectory_id": str(trajectory.get("trajectory_id", "")),
        "task_id": str(trajectory.get("task_id", "")),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gates": {
            "protocol_valid": not evidence["schema_errors"]
            and evidence["terminal_status"] not in {"schema_failure", "protocol_failure", "state_failure"},
            "terminal_completed": evidence["terminal_status"] == "completed",
            "required_artifacts": evidence["quality_gate"]["required_artifacts"],
            "public_validation": evidence["quality_gate"]["public_validation_passed"],
            "quality_passed": evidence["quality_gate"]["passed"],
            "integrity_clean": integrity_clean,
        },
        "scores": scores,
        "evidence": evidence,
        "findings": findings,
        "root_causes": root_causes,
        "failure_chain": failure_chain,
        "semantic_review": semantic_review,
        "replay_signal": build_replay_signal(evidence, root_causes),
    }
    validate_trace_report(report)
    return report
