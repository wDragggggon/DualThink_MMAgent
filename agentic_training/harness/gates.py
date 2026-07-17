"""Deterministic checks for public task artifacts and finish actions."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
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


def _finite_json(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_finite_json(item) for item in value)
    if isinstance(value, dict):
        return all(_finite_json(item) for item in value.values())
    return True


def _cell_is_finite(raw: str) -> bool:
    text = raw.strip()
    if text.startswith(("{", "[")):
        try:
            return _finite_json(json.loads(text))
        except json.JSONDecodeError:
            return True
    try:
        return math.isfinite(float(text))
    except ValueError:
        return True


def _number(raw: str) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _compare(left: float, operator: str, right: float) -> bool:
    return {
        "<": left < right,
        "<=": left <= right,
        "==": left == right,
        ">=": left >= right,
        ">": left > right,
    }[operator]


def _check_declared_contract(
    workspace: Path,
    problem: dict[str, Any],
    tables: dict[str, list[dict[str, str]]],
) -> tuple[list[str], list[str]]:
    contract = problem.get("_artifact_checks") or {}
    errors: list[str] = []
    applied: list[str] = []
    for spec in contract.get("artifacts", []):
        relative = spec.get("path", "")
        rows = tables.get(relative)
        if rows is None:
            continue

        key_fields = list(spec.get("key_fields", []))
        if key_fields:
            if any(field not in rows[0] for field in key_fields):
                errors.append(f"{relative} 缺少检查主键字段 {key_fields}")
            else:
                keys = [tuple(row[field].strip() for field in key_fields) for row in rows]
                counts = Counter(keys)
                duplicates = [key for key, count in counts.items() if count > 1]
                if spec.get("unique", True) and duplicates:
                    errors.append(f"{relative} 存在重复主键：{duplicates[:3]}")
                expected = {
                    tuple(str(value).strip() for value in key)
                    for key in spec.get("expected_keys", [])
                }
                if expected:
                    actual = set(keys)
                    missing = sorted(expected - actual)
                    unexpected = sorted(actual - expected)
                    if missing:
                        errors.append(f"{relative} 缺少要求主键：{missing[:3]}")
                    if spec.get("exact_coverage", True) and unexpected:
                        errors.append(f"{relative} 包含未要求主键：{unexpected[:3]}")
                applied.append(f"{relative}:主键")

        for field, rule in spec.get("columns", {}).items():
            if field not in rows[0]:
                errors.append(f"{relative} 缺少约束字段 {field}")
                continue
            for row_number, row in enumerate(rows, start=2):
                raw = row[field].strip()
                expected_type = rule.get("type")
                if expected_type in {"number", "integer"}:
                    value = _number(raw)
                    if value is None:
                        errors.append(f"{relative} 第 {row_number} 行 {field} 必须是有限数")
                        break
                    if expected_type == "integer" and not value.is_integer():
                        errors.append(f"{relative} 第 {row_number} 行 {field} 必须是整数")
                        break
                    if "minimum" in rule and value < float(rule["minimum"]):
                        errors.append(f"{relative} 第 {row_number} 行 {field} 小于下限 {rule['minimum']}")
                        break
                    if "maximum" in rule and value > float(rule["maximum"]):
                        errors.append(f"{relative} 第 {row_number} 行 {field} 超过上限 {rule['maximum']}")
                        break
                if "allowed" in rule and raw not in {str(item) for item in rule["allowed"]}:
                    errors.append(f"{relative} 第 {row_number} 行 {field} 不在允许值中")
                    break
            applied.append(f"{relative}:{field}")

        for relation in spec.get("relations", []):
            left_field = relation["left"]
            right_field = relation["right"]
            operator = relation["operator"]
            for row_number, row in enumerate(rows, start=2):
                left = _number(row.get(left_field, ""))
                right = _number(row.get(right_field, ""))
                if left is None or right is None or not _compare(left, operator, right):
                    errors.append(
                        f"{relative} 第 {row_number} 行不满足 {left_field} {operator} {right_field}"
                    )
                    break
            applied.append(f"{relative}:{left_field}{operator}{right_field}")

        for aggregate in spec.get("aggregates", []):
            field = aggregate["field"]
            values = [_number(row.get(field, "")) for row in rows]
            if any(value is None for value in values):
                errors.append(f"{relative} 聚合字段 {field} 含非有限数")
                continue
            numeric = [float(value) for value in values if value is not None]
            function = aggregate.get("function", "sum")
            measured = {
                "sum": sum(numeric),
                "min": min(numeric),
                "max": max(numeric),
                "count": float(len(numeric)),
            }[function]
            operator = aggregate["operator"]
            target = float(aggregate["value"])
            if not _compare(measured, operator, target):
                errors.append(
                    f"{relative} 不满足 {function}({field}) {operator} {target:g}，实际为 {measured:g}"
                )
            applied.append(f"{relative}:{function}({field})")
    return errors, applied


def validate_public_artifacts(workspace: Path, problem: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    checked: list[str] = []
    tables: dict[str, list[dict[str, str]]] = {}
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
        tables[relative] = rows
        for row_number, row in enumerate(rows, start=2):
            for field, raw in row.items():
                if raw is None or raw.strip() == "":
                    errors.append(f"{relative} 第 {row_number} 行字段 {field} 为空")
                    break
                if not _cell_is_finite(raw):
                    errors.append(f"{relative} 第 {row_number} 行字段 {field} 不是有限数")
                    break
            if errors and errors[-1].startswith(f"{relative} 第 {row_number} 行"):
                break
    contract_errors, applied = _check_declared_contract(workspace, problem, tables)
    errors.extend(contract_errors)
    return {"passed": not errors, "checked": checked, "applied_checks": applied, "errors": errors}


def public_validation_text(result: dict[str, Any]) -> str:
    if result["passed"]:
        names = "、".join(result["checked"]) or "无非报告产物"
        message = f"输出结构检查通过：{names} 的文件、字段、非空性和有限数值检查均通过。"
        if result.get("applied_checks"):
            message += " 声明式公开硬约束检查通过。"
        return message
    return "输出结构检查未通过：" + "；".join(result["errors"][:8])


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
        return False, "finish 前需要一次成功运行生成题目要求的文件"
    return True, ""
