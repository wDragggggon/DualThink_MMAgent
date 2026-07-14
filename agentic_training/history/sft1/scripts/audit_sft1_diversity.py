#!/usr/bin/env python3
"""Audit SFT-1 balance, duplication, template diversity, and split leakage."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "agentic_training/data/sft1"


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_text(text: str, *, task_id: str, title: str) -> str:
    text = text.replace(title, "<TITLE>").replace(task_id, "<TASK>")
    text = re.sub(r"LAO_\d+", "<TASK>", text)
    text = re.sub(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?", "<NUM>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_value(value: Any, *, task_id: str, title: str) -> Any:
    if isinstance(value, str):
        return normalize_text(value, task_id=task_id, title=title)
    if isinstance(value, list):
        return [normalize_value(item, task_id=task_id, title=title) for item in value]
    if isinstance(value, dict):
        return {
            key: normalize_value(item, task_id=task_id, title=title)
            for key, item in sorted(value.items())
        }
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "<NUM>"
    return value


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def rate_unique(values: Iterable[str]) -> Dict[str, Any]:
    rows = list(values)
    unique = len(set(rows))
    return {
        "samples": len(rows),
        "unique": unique,
        "unique_rate": round(unique / len(rows), 6) if rows else 0.0,
        "duplicate_rate": round(1 - unique / len(rows), 6) if rows else 0.0,
    }


def build_report(samples: list[Dict[str, Any]]) -> Dict[str, Any]:
    prepared = []
    for sample in samples:
        output = sample["output"]
        problem = sample["input"]["problem"]
        task_id = sample["task_id"]
        title = problem["title"]
        normalized = normalize_value(output, task_id=task_id, title=title)
        normalized_plan = normalize_text(output["think"]["plan"], task_id=task_id, title=title)
        normalized_action = normalize_value(output["action"], task_id=task_id, title=title)
        prepared.append({
            "split": sample["metadata"]["split"],
            "category": sample["input"]["problem"].get("category_id", sample.get("category", "unknown")),
            "action": sample["metadata"]["action_type"],
            "scenario": sample["metadata"]["scenario"],
            "task_id": task_id,
            "exact": canonical(output),
            "normalized": canonical(normalized),
            "normalized_plan": normalized_plan,
            "normalized_action": canonical(normalized_action),
        })

    # category_id is stored on the trajectory metadata, not inside model-visible problems.
    task_categories = {}
    manifest_path = PROJECT_ROOT / "data/local_automl_or_tasks/MANIFEST.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        task_categories = {row["problem_id"]: row["category_id"] for row in manifest["problems"]}
        for row in prepared:
            row["category"] = task_categories.get(row["task_id"], row["category"])

    split_counts = Counter(row["split"] for row in prepared)
    action_counts = Counter(row["action"] for row in prepared)
    category_counts = Counter(row["category"] for row in prepared)
    scenario_counts = Counter(row["scenario"] for row in prepared)

    by_action = {}
    for action in sorted(action_counts):
        rows = [row for row in prepared if row["action"] == action]
        by_action[action] = {
            "count": len(rows),
            "exact_output": rate_unique(row["exact"] for row in rows),
            "normalized_output": rate_unique(row["normalized"] for row in rows),
            "normalized_plan": rate_unique(row["normalized_plan"] for row in rows),
            "normalized_action_payload": rate_unique(row["normalized_action"] for row in rows),
        }

    by_category = {}
    for category in sorted(category_counts):
        rows = [row for row in prepared if row["category"] == category]
        by_category[category] = {
            "count": len(rows),
            "actions": dict(sorted(Counter(row["action"] for row in rows).items())),
            "scenarios": dict(sorted(Counter(row["scenario"] for row in rows).items())),
            "normalized_output": rate_unique(row["normalized"] for row in rows),
        }

    split_outputs = {
        split: {
            "exact": [row["exact"] for row in prepared if row["split"] == split],
            "normalized": [row["normalized"] for row in prepared if row["split"] == split],
        }
        for split in ("train", "valid", "test")
    }
    train_exact = set(split_outputs["train"]["exact"])
    train_normalized = set(split_outputs["train"]["normalized"])
    overlap = {}
    for split in ("valid", "test"):
        exact = split_outputs[split]["exact"]
        normalized = split_outputs[split]["normalized"]
        overlap[split] = {
            "exact_with_train": round(sum(value in train_exact for value in exact) / len(exact), 6) if exact else 0.0,
            "normalized_with_train": (
                round(sum(value in train_normalized for value in normalized) / len(normalized), 6)
                if normalized
                else 0.0
            ),
        }

    report = {
        "sample_count": len(prepared),
        "task_count": len({row["task_id"] for row in prepared}),
        "split_counts": dict(sorted(split_counts.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "overall": {
            "exact_output": rate_unique(row["exact"] for row in prepared),
            "normalized_output": rate_unique(row["normalized"] for row in prepared),
            "normalized_plan": rate_unique(row["normalized_plan"] for row in prepared),
            "normalized_action_payload": rate_unique(row["normalized_action"] for row in prepared),
        },
        "by_action": by_action,
        "by_category": by_category,
        "split_overlap": overlap,
    }
    gates = {
        "overall_normalized_output_unique_rate>=0.80": (
            report["overall"]["normalized_output"]["unique_rate"] >= 0.80
        ),
        "overall_normalized_plan_unique_rate>=0.80": (
            report["overall"]["normalized_plan"]["unique_rate"] >= 0.80
        ),
        "each_category_normalized_output_unique_rate>=0.80": all(
            row["normalized_output"]["unique_rate"] >= 0.80
            for row in report["by_category"].values()
        ),
        "code_normalized_action_payload_unique_rate>=0.75": (
            report["by_action"]["code"]["normalized_action_payload"]["unique_rate"] >= 0.75
        ),
        "valid_test_exact_overlap_with_train==0": all(
            row["exact_with_train"] == 0 for row in report["split_overlap"].values()
        ),
        "valid_test_normalized_overlap_with_train==0": all(
            row["normalized_with_train"] == 0 for row in report["split_overlap"].values()
        ),
    }
    report["quality_gates"] = gates
    report["status"] = "passed" if all(gates.values()) else "failed"
    return report


def markdown_report(report: Dict[str, Any]) -> str:
    overall = report["overall"]
    lines = [
        "# SFT-1 多样性审计",
        "",
        f"- 样本：{report['sample_count']}",
        f"- 任务：{report['task_count']}",
        f"- 精确输出唯一率：{overall['exact_output']['unique_rate']:.2%}",
        f"- 去除任务编号/标题/数值后的输出唯一率：{overall['normalized_output']['unique_rate']:.2%}",
        f"- 归一化 plan 唯一率：{overall['normalized_plan']['unique_rate']:.2%}",
        f"- 归一化 action payload 唯一率：{overall['normalized_action_payload']['unique_rate']:.2%}",
        f"- 质量门槛：{report['status']}",
        "",
        "## 动作分布",
        "",
        "| Action | 数量 | 精确输出唯一率 | 归一化输出唯一率 | Plan 唯一率 | Action payload 唯一率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for action, row in report["by_action"].items():
        lines.append(
            f"| {action} | {row['count']} | {row['exact_output']['unique_rate']:.2%} | "
            f"{row['normalized_output']['unique_rate']:.2%} | {row['normalized_plan']['unique_rate']:.2%} | "
            f"{row['normalized_action_payload']['unique_rate']:.2%} |"
        )
    lines.extend([
        "",
        "## 跨集合重合",
        "",
        "| Split | 与 train 精确重合 | 与 train 归一化重合 |",
        "|---|---:|---:|",
    ])
    for split, row in report["split_overlap"].items():
        lines.append(f"| {split} | {row['exact_with_train']:.2%} | {row['normalized_with_train']:.2%} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    samples = read_jsonl(args.data_root / "samples.jsonl")
    report = build_report(samples)
    output_dir = args.output_dir or args.data_root / "audits"
    write_json(output_dir / "diversity_audit.json", report)
    (output_dir / "DIVERSITY_AUDIT.md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
