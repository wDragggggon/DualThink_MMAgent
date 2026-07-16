"""Deterministic checks for public task artifacts and finish actions."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


def _non_report_outputs(problem: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item for item in problem.get("required_outputs", [])
        if Path(item["path"]).suffix.lower() != ".md"
    ]


def required_artifacts_exist(workspace: Path, problem: dict[str, Any], include_report: bool = False) -> bool:
    for spec in problem.get("required_outputs", []):
        path = workspace / spec["path"]
        if not include_report and path.suffix.lower() == ".md":
            continue
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def validate_public_artifacts(workspace: Path, problem: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    checked: list[str] = []
    for spec in _non_report_outputs(problem):
        relative = spec["path"]
        path = workspace / relative
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"缺少或为空：{relative}")
            continue
        checked.append(relative)
        if path.suffix.lower() != ".csv":
            continue
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(f"无法读取 {relative}：{exc}")
            continue
        required_fields = list(spec.get("fields", []))
        if required_fields and reader.fieldnames != required_fields:
            errors.append(
                f"{relative} 字段应为 {required_fields}，实际为 {reader.fieldnames or []}"
            )
        if not rows:
            errors.append(f"{relative} 没有数据行")
            continue
        for row_number, row in enumerate(rows, start=2):
            for field, raw in row.items():
                if raw is None or raw.strip() == "":
                    errors.append(f"{relative} 第 {row_number} 行字段 {field} 为空")
                    break
                try:
                    number = float(raw)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    errors.append(f"{relative} 第 {row_number} 行字段 {field} 不是有限数")
                    break
            if errors and errors[-1].startswith(f"{relative} 第 {row_number} 行"):
                break
    return {"passed": not errors, "checked": checked, "errors": errors}


def public_validation_text(result: dict[str, Any]) -> str:
    if result["passed"]:
        names = "、".join(result["checked"]) or "无非报告产物"
        return f"公开产物检查通过：{names} 的文件、字段、非空性和有限数值检查均通过。"
    return "公开产物检查未通过：" + "；".join(result["errors"][:8])


def finish_preconditions(
    events: list[dict[str, Any]],
    workspace: Path,
    problem: dict[str, Any],
    finish_action: dict[str, Any],
) -> tuple[bool, str]:
    report_paths = {
        spec["path"]
        for spec in problem.get("required_outputs", [])
        if Path(spec["path"]).suffix.lower() == ".md"
    }
    if report_paths and finish_action.get("path") not in report_paths:
        return False, "finish 路径必须与题目要求的报告路径一致"
    validation = validate_public_artifacts(workspace, problem)
    if not validation["passed"]:
        return False, public_validation_text(validation)
    required_outputs = {item["path"] for item in _non_report_outputs(problem)}
    generated = any(
        event["output"]["action"]["type"] == "run"
        and event["environment_result"]["ok"]
        and required_outputs.intersection(event.get("files_changed", []))
        for event in events
    )
    if required_outputs and not generated:
        return False, "finish 前需要一次成功运行生成题目要求的产物"
    return True, ""
