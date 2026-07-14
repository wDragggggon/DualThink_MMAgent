#!/usr/bin/env python3
"""Audit SFT3 problem diversity, isolation, split integrity, and final samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
DATA_ROOT = PIPELINE_ROOT / "data"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

from common import ACTION_SCHEMA, read_json, read_jsonl, write_json  # noqa: E402


EXPECTED_FOCUS = {
    "schema_action_transition": 675,
    "profile_to_solver": 675,
    "error_repair_loop": 900,
    "constraints_optimality": 900,
    "evidence_report": 450,
    "broad_closed_loop": 900,
}


def canonical_text(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duplicate_rate(values: list[str]) -> float:
    return 1.0 - len(set(values)) / len(values) if values else 0.0


def audit_problems(data_root: Path) -> Dict[str, Any]:
    manifest = read_json(data_root / "MANIFEST.json")
    errors: list[str] = []
    titles: list[str] = []
    tasks: list[str] = []
    schemas: set[tuple[Any, ...]] = set()
    data_hashes: set[str] = set()
    family_splits: Dict[str, set[str]] = defaultdict(set)
    task_ids: set[str] = set()
    benchmark_public = PROJECT_ROOT / "agentic_training/benchmark_v1/data/public/problems.jsonl"
    benchmark_signatures = {
        canonical_text(row.get("title", "") + row.get("task", ""))
        for row in read_jsonl(benchmark_public)
    } if benchmark_public.is_file() else set()
    overlaps = 0

    for meta in manifest["tasks"]:
        task_id = meta["task_id"]
        root = data_root / "tasks" / task_id
        problem = read_json(root / "test/test.json")
        task_ids.add(task_id)
        titles.append(problem["title"])
        tasks.append(problem["task"])
        family_splits[meta["family"]].add(meta["split"])
        public_text = json.dumps(problem, ensure_ascii=False).lower()
        if "benchmark" in public_text or "private/" in public_text or "training_focus" in problem:
            errors.append(f"public_metadata_leak:{task_id}")
        if canonical_text(problem["title"] + problem["task"]) in benchmark_signatures:
            overlaps += 1
            errors.append(f"benchmark_problem_overlap:{task_id}")
        signature = []
        hashes = []
        for spec in problem["input_files"]:
            path = root / spec["path"]
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"missing_public_input:{task_id}:{spec['path']}")
                continue
            with path.open(encoding="utf-8", newline="") as stream:
                header = tuple(next(csv.reader(stream), []))
            signature.append((Path(spec["path"]).name, header))
            hashes.append(file_hash(path))
        schemas.add(tuple(signature))
        data_hashes.add(hashlib.sha256("".join(hashes).encode()).hexdigest())
        if not (root / "verifier/verifier.json").is_file():
            errors.append(f"missing_local_verifier:{task_id}")

    if manifest["task_count"] != 600 or manifest["family_count"] != 60:
        errors.append("unexpected_problem_bank_size")
    if manifest["split_counts"] != {"train": 540, "valid": 30, "test": 30}:
        errors.append("unexpected_task_split")
    if manifest["focus_counts"] != {
        "schema_action_transition": 90,
        "profile_to_solver": 90,
        "error_repair_loop": 120,
        "constraints_optimality": 120,
        "evidence_report": 60,
        "broad_closed_loop": 120,
    }:
        errors.append("unexpected_task_focus_distribution")
    if any(len(splits) != 1 for splits in family_splits.values()):
        errors.append("algorithm_family_split_leak")
    if len(task_ids) != 600:
        errors.append("duplicate_task_id")
    if len(set(titles)) != 600 or len(set(tasks)) < 500:
        errors.append("insufficient_problem_text_diversity")
    if len(data_hashes) < 590:
        errors.append("insufficient_data_instance_diversity")

    return {
        "task_count": manifest["task_count"],
        "family_count": manifest["family_count"],
        "split_counts": manifest["split_counts"],
        "family_split_counts": manifest["family_split_counts"],
        "focus_counts": manifest["focus_counts"],
        "unique_titles": len(set(titles)),
        "unique_task_requirements": len(set(tasks)),
        "unique_input_schemas": len(schemas),
        "unique_data_instances": len(data_hashes),
        "benchmark_problem_overlaps": overlaps,
        "errors": errors,
        "status": "passed" if not errors else "failed",
    }


def audit_dataset(data_root: Path) -> Dict[str, Any]:
    dataset_root = data_root / "dataset"
    if not (dataset_root / "MANIFEST.json").is_file():
        return {"status": "not_built"}
    manifest = read_json(dataset_root / "MANIFEST.json")
    samples = read_jsonl(dataset_root / "samples.jsonl")
    action_validator = Draft202012Validator(ACTION_SCHEMA)
    errors: list[str] = []
    split_tasks: Dict[str, set[str]] = defaultdict(set)
    split_families: Dict[str, set[str]] = defaultdict(set)
    assistant_outputs: list[str] = []
    plans: list[str] = []

    if len(samples) != 4500 or manifest["sample_count"] != 4500:
        errors.append("unexpected_sample_count")
    if manifest["split_counts"] != {"train": 4050, "valid": 225, "test": 225}:
        errors.append("unexpected_sample_split")
    if manifest["focus_counts"] != EXPECTED_FOCUS:
        errors.append("unexpected_sample_focus_distribution")
    if len({row["sample_id"] for row in samples}) != len(samples):
        errors.append("duplicate_sample_id")

    for sample in samples:
        split = sample["metadata"]["split"]
        split_tasks[split].add(sample["task_id"])
        split_families[split].add(sample["metadata"]["family"])
        if sample["window_size"] not in {1, 2}:
            errors.append(f"bad_window:{sample['sample_id']}")
        for event in sample["events"]:
            output = event["output"]
            failures = sorted(action_validator.iter_errors(output), key=lambda item: list(item.path))
            if failures:
                errors.append(f"schema:{sample['sample_id']}:{failures[0].message}")
            assistant_outputs.append(json.dumps(output, ensure_ascii=False, sort_keys=True))
            plans.append(output["think"]["plan"])
            visible = json.dumps(event["input"], ensure_ascii=False).lower()
            if "benchmark" in visible or "private/" in visible or "training_focus" in visible:
                errors.append(f"input_leak:{sample['sample_id']}")
    for left, right in itertools.combinations(("train", "valid", "test"), 2):
        if split_tasks[left] & split_tasks[right]:
            errors.append(f"task_split_leak:{left}:{right}")
        if split_families[left] & split_families[right]:
            errors.append(f"family_split_leak:{left}:{right}")

    output_duplication = duplicate_rate(assistant_outputs)
    plan_duplication = duplicate_rate(plans)
    if output_duplication > 0.65 or plan_duplication > 0.70:
        errors.append("excessive_exact_content_duplication")

    return {
        "sample_count": len(samples),
        "split_counts": manifest["split_counts"],
        "focus_counts": manifest["focus_counts"],
        "single_step_count": manifest["single_step_count"],
        "two_step_count": manifest["two_step_count"],
        "task_counts": {split: len(values) for split, values in split_tasks.items()},
        "family_counts": {split: len(values) for split, values in split_families.items()},
        "exact_assistant_output_duplicate_rate": output_duplication,
        "exact_plan_duplicate_rate": plan_duplication,
        "errors": errors[:200],
        "status": "passed" if not errors else "failed",
    }


def markdown_report(problem: Dict[str, Any], dataset: Dict[str, Any]) -> str:
    lines = [
        "# SFT3 Targeted 质量审计",
        "",
        "## 题库",
        "",
        f"- 状态：{problem['status']}",
        f"- 任务 / 算法族：{problem['task_count']} / {problem['family_count']}",
        f"- 划分：{problem['split_counts']}",
        f"- 算法族划分：{problem['family_split_counts']}",
        f"- 唯一标题 / 任务要求 / 数据实例：{problem['unique_titles']} / {problem['unique_task_requirements']} / {problem['unique_data_instances']}",
        f"- 输入 schema 数：{problem['unique_input_schemas']}",
        f"- 与 Benchmark 公开题面重合：{problem['benchmark_problem_overlaps']}",
        f"- 错误：{problem['errors']}",
        "",
        "## 训练样本",
        "",
        f"- 状态：{dataset['status']}",
    ]
    if dataset["status"] != "not_built":
        lines.extend([
            f"- 样本：{dataset['sample_count']}",
            f"- 划分：{dataset['split_counts']}",
            f"- 六类分布：{dataset['focus_counts']}",
            f"- 单步 / 双步：{dataset['single_step_count']} / {dataset['two_step_count']}",
            f"- 精确 assistant 输出重复率：{dataset['exact_assistant_output_duplicate_rate']:.2%}",
            f"- 精确 plan 重复率：{dataset['exact_plan_duplicate_rate']:.2%}",
            f"- 错误：{dataset['errors']}",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--require-dataset", action="store_true")
    args = parser.parse_args()
    problem = audit_problems(args.data_root)
    dataset = audit_dataset(args.data_root)
    if args.require_dataset and dataset["status"] == "not_built":
        dataset = {"status": "failed", "errors": ["dataset_not_built"]}
    report = {"problem_bank": problem, "dataset": dataset}
    write_json(args.data_root / "QUALITY_AUDIT.json", report)
    (args.data_root / "QUALITY_AUDIT.md").write_text(markdown_report(problem, dataset), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if problem["status"] == "passed" and dataset["status"] in {"passed", "not_built"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
