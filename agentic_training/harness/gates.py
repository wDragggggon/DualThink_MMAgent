"""Deterministic public completion gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def required_artifacts_exist(workspace: Path, problem: dict[str, Any], include_report: bool = False) -> bool:
    for spec in problem.get("required_outputs", []):
        path = workspace / spec["path"]
        if not include_report and path.suffix.lower() == ".md":
            continue
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def report_preconditions(
    events: list[dict[str, Any]],
    workspace: Path,
    problem: dict[str, Any],
    report_action: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    required_outputs = {
        spec["path"]
        for spec in problem.get("required_outputs", [])
        if Path(spec["path"]).suffix.lower() != ".md"
    }
    report_paths = {
        spec["path"]
        for spec in problem.get("required_outputs", [])
        if Path(spec["path"]).suffix.lower() == ".md"
    }
    if report_action is not None and report_paths and report_action.get("path") not in report_paths:
        return False, "report path must match a required markdown output"
    if not required_artifacts_exist(workspace, problem):
        return False, "required non-report artifacts are missing or empty"
    output_runs, successful_runs = [], []
    for index, event in enumerate(events):
        if event["output"]["action"]["type"] != "run" or not event["environment_result"]["ok"]:
            continue
        successful_runs.append(index)
        if required_outputs.intersection(event.get("files_changed", [])):
            output_runs.append(index)
    if not output_runs:
        return False, "report requires a successful main run that generated required artifacts"
    if not any(index > output_runs[-1] for index in successful_runs):
        return False, "report requires a successful independent self-check after artifact generation"
    return True, ""
