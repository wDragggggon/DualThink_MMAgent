#!/usr/bin/env python3
"""Validate the SFT-2 problem bank, corrected traces, and final messages."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

from jsonschema import Draft202012Validator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentic_training.harness import ACTION_SCHEMA  # noqa: E402
from common import DATA_ROOT, read_json, read_jsonl, write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--allow-small", action="store_true")
    args = parser.parse_args()
    manifest = read_json(args.data_root / "MANIFEST.json")
    assert manifest["task_count"] == 500
    assert manifest["family_count"] == 50
    assert manifest["split_counts"] == {"train": 450, "valid": 50}
    family_tasks = Counter(row["family"] for row in manifest["tasks"])
    assert set(family_tasks.values()) == {10}

    task_meta = {row["task_id"]: row for row in manifest["tasks"]}
    action_validator = Draft202012Validator(ACTION_SCHEMA)
    corrected = []
    rejected = []
    for path in sorted((args.data_root / "corrected_trajectories").glob("*.json")):
        row = read_json(path)
        if not row.get("quality_gate", {}).get("passed"):
            # Early replay failures may terminate before a task_id is copied
            # into the replay record; the filename remains authoritative.
            rejected.append(row.get("task_id", path.stem))
            continue
        corrected.append(row)
        assert row["terminal_status"] == "completed"
        assert row["events"][-1]["output"]["action"]["type"] == "report"
        assert row["events"][-1]["environment_result"]["ok"] is True
        for event in row["events"]:
            action_validator.validate(event["output"])
            assert set(event["environment_result"]) == {"action", "ok", "results"}
            assert set(event["environment_result"]["results"]) <= {"cmd", "exit_code", "stdout", "stderr"}
            text = json.dumps(event["input"], ensure_ascii=False).lower()
            assert "benchmark" not in text and "private/" not in text

    dataset_manifest = read_json(args.data_root / "dataset/MANIFEST.json")
    if not args.allow_small:
        assert 4000 <= dataset_manifest["sample_count"] <= 8000
    samples = read_jsonl(args.data_root / "dataset/samples.jsonl")
    assert len(samples) == dataset_manifest["sample_count"]
    assert len({row["sample_id"] for row in samples}) == len(samples)
    assert all(row["window_size"] in {1, 2} for row in samples)
    split_tasks: Dict[str, set[str]] = defaultdict(set)
    role_patterns = Counter()
    for split in ("train", "valid"):
        rows = read_jsonl(args.data_root / f"dataset/messages/{split}.jsonl")
        for row in rows:
            roles = tuple(item["role"] for item in row["messages"])
            assert roles in {("system", "user", "assistant"), ("system", "user", "assistant", "user", "assistant")}
            role_patterns[roles] += 1
            split_tasks[split].add(row["task_id"])
            for item in row["messages"]:
                if item["role"] == "assistant":
                    action_validator.validate(json.loads(item["content"]))
    assert not split_tasks["train"] & split_tasks["valid"]

    report = {
        "problem_tasks": manifest["task_count"],
        "families": manifest["family_count"],
        "accepted_corrected_trajectories": len(corrected),
        "rejected_corrected_trajectories": len(rejected),
        "dataset_samples": len(samples),
        "split_counts": dataset_manifest["split_counts"],
        "role_patterns": {"/".join(key): value for key, value in role_patterns.items()},
        "status": "passed",
    }
    write_json(args.data_root / "dataset/QUALITY_REPORT.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
