#!/usr/bin/env python3
"""Validate generated SFT-1 trajectories, samples, messages, and splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

from jsonschema import Draft202012Validator, RefResolver

from audit_sft1_diversity import build_report as build_diversity_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "agentic_training/data/sft1"
SCHEMA_ROOT = PROJECT_ROOT / "agentic_training/schemas"


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    schema_path = (SCHEMA_ROOT / "training_sample.schema.json").resolve()
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(
        schema,
        resolver=RefResolver(schema_path.as_uri(), schema),
    )
    action_schema = json.loads((SCHEMA_ROOT / "action.schema.json").read_text(encoding="utf-8"))
    action_validator = Draft202012Validator(action_schema)
    observation_schema = json.loads((SCHEMA_ROOT / "observation.schema.json").read_text(encoding="utf-8"))
    observation_validator = Draft202012Validator(observation_schema)

    full_trajectories = read_jsonl(args.data_root / "trajectories.jsonl")
    trajectories = read_jsonl(args.data_root / "micro_trajectories.jsonl")
    samples = read_jsonl(args.data_root / "samples.jsonl")
    assert len(full_trajectories) == len({row["task_id"] for row in full_trajectories})
    assert all(row["trajectory_scope"] == "full_task" for row in full_trajectories)
    assert all(row["task_completed"] is True for row in full_trajectories)
    assert all(row["scenario"] == "final_report" for row in full_trajectories)
    assert all(
        (row["setup_events"] + row["steps"])[-1]["output"]["action"]["type"] == "report"
        for row in full_trajectories
    )
    assert len({row["trajectory_id"] for row in trajectories}) == len(trajectories)
    assert len({row["sample_id"] for row in samples}) == len(samples)
    assert max(len(row["steps"]) for row in trajectories) <= 2
    assert all(
        step["environment_result"]["ok"] is True
        for trajectory in trajectories
        for step in trajectory["steps"]
    )
    for trajectory in trajectories:
        history = trajectory["setup_events"] + trajectory["steps"]
        first = history[0]
        assert first["input"]["current_summary"] is None
        assert first["input"]["latest_obs"] is None
        assert "source_context" not in first["input"]
        assert "goal" in first["output"]["memory_update"]
        assert "hard_constraints" in first["output"]["memory_update"]
        for event in history:
            observation_validator.validate(event["environment_result"])
            action = event["output"]["action"]
            assert event["environment_result"]["action"] == action["type"]
            current_summary = event["input"].get("current_summary")
            if current_summary is not None:
                assert all(set(item) == {"path", "description"} for item in current_summary["files"])
                state = current_summary["state"]
                assert "stdout:" not in state
                assert "stderr:" not in state
                assert "Traceback" not in state
            if action["type"] in {"read", "run"}:
                assert event["output"]["memory_update"]["files"] == []
            if action["type"] == "edit":
                source = event["input"].get("source_context")
                assert source is not None
                assert action["path"] in {item["path"] for item in source["files"]}
                assert event["input"]["latest_obs"]["ok"] is False
            elif action["type"] != "read":
                assert "source_context" not in event["input"]
            if action["type"] == "read":
                assert event["input"]["latest_obs"]["ok"] is False
                assert "source_context" not in event["input"]
            results = event["environment_result"]["results"]
            assert set(results) <= {"cmd", "exit_code", "stdout", "stderr"}
            if not event["environment_result"]["ok"]:
                assert results.get("stderr")

    split_tasks: Dict[str, set[str]] = defaultdict(set)
    actions: Counter[str] = Counter()
    for sample in samples:
        validator.validate(sample)
        action = sample["output"]["action"]
        if action["type"] == "run":
            assert set(action) == {"type", "cmd"}
        if action["type"] == "edit":
            assert set(action) == {"type", "path", "content"}
        if action["type"] == "read":
            assert set(action) == {"type", "paths"}
        split_tasks[sample["metadata"]["split"]].add(sample["task_id"])
        actions[sample["metadata"]["action_type"]] += 1
    assert not split_tasks["train"] & split_tasks["valid"]
    assert not split_tasks["train"] & split_tasks["test"]
    assert not split_tasks["valid"] & split_tasks["test"]

    message_counts = {}
    assistant_outputs: Dict[str, list[str]] = {}
    for split in ("train", "valid", "test"):
        rows = read_jsonl(args.data_root / "messages" / f"{split}.jsonl")
        for row in rows:
            messages = row["messages"]
            assert [item["role"] for item in messages] == ["system", "user", "assistant"]
            user = json.loads(messages[1]["content"])
            assistant = json.loads(messages[2]["content"])
            assert set(user) in (
                {"problem", "current_summary", "latest_obs"},
                {"problem", "current_summary", "latest_obs", "source_context"},
            )
            assert "benchmark" not in messages[0]["content"].lower()
            assert "benchmark" not in json.dumps(user, ensure_ascii=False).lower()
            assert "private" not in json.dumps(user, ensure_ascii=False).lower()
            action_validator.validate(assistant)
        message_counts[split] = len(rows)
        assistant_outputs[split] = [row["messages"][2]["content"] for row in rows]

    train_output_set = set(assistant_outputs["train"])
    duplicate_rates = {
        split: round(1 - len(set(values)) / len(values), 6) if values else 0.0
        for split, values in assistant_outputs.items()
    }
    overlap_rates = {
        split: (
            round(sum(value in train_output_set for value in assistant_outputs[split]) / len(assistant_outputs[split]), 6)
            if assistant_outputs[split]
            else 0.0
        )
        for split in ("valid", "test")
    }
    assert duplicate_rates["train"] <= 0.10, duplicate_rates
    assert overlap_rates == {"valid": 0.0, "test": 0.0}, overlap_rates

    problems = read_jsonl(args.data_root / "problems.jsonl")
    benchmarks = read_jsonl(args.data_root / "evaluation/benchmark_refs.jsonl")
    assert len(problems) == len(benchmarks) == len({row["task_id"] for row in samples})
    assert all("benchmark" not in json.dumps(row, ensure_ascii=False).lower() for row in problems)
    assert all("benchmark" in row for row in benchmarks)

    diversity = build_diversity_report(samples)
    assert diversity["status"] == "passed", diversity["quality_gates"]

    result = {
        "full_trajectory_count": len(full_trajectories),
        "micro_trajectory_count": len(trajectories),
        "sample_count": len(samples),
        "max_steps": max(len(row["steps"]) for row in trajectories),
        "split_task_counts": {key: len(value) for key, value in sorted(split_tasks.items())},
        "message_counts": message_counts,
        "action_counts": dict(actions),
        "assistant_exact_duplicate_rate": duplicate_rates,
        "assistant_output_overlap_with_train": overlap_rates,
        "diversity_quality_gates": diversity["quality_gates"],
        "status": "passed",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
