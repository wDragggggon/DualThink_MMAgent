#!/usr/bin/env python3
"""Audit packaged Protocol Warm-up samples and their temporal context."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentic_training.harness.schemas import REGISTRY
from tools.trajectory_distillation.build_protocol_dataset import (
    find_internal_terms,
    needs_chinese_report,
    report_headings_are_chinese,
)


OLD_CONTEXT_HEADERS = (
    "# 当前进度",
    "# 工作文件",
    "# 最新环境反馈",
    "# 已读取的相关文件",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summary_from_input(text: str) -> dict[str, Any] | None:
    marker = "# Summary\n"
    if marker not in text:
        return None
    payload = text.split(marker, 1)[1].split("\n\n# Observation", 1)[0]
    return json.loads(payload)


def training_validator(schema_root: Path) -> Draft202012Validator:
    schema = json.loads((schema_root / "training_sample.schema.json").read_text(encoding="utf-8"))
    action = json.loads((schema_root / "action.schema.json").read_text(encoding="utf-8"))
    schema["properties"]["output"] = action
    schema["$defs"] = action["$defs"]
    return Draft202012Validator(schema)


def audit(root: Path, system_prompt_path: Path) -> dict[str, Any]:
    system_prompt = system_prompt_path.read_text(encoding="utf-8")
    if find_internal_terms(system_prompt):
        raise ValueError("system prompt contains internal pipeline terms")
    if "state_delta" in system_prompt:
        raise ValueError("system prompt still contains state_delta")

    validator = training_validator(REPO_ROOT / "agentic_training/schemas")
    samples_by_split = {
        split: read_jsonl(root / "samples" / f"{split}.jsonl")
        for split in ("train", "valid")
    }
    messages_by_split = {
        split: read_jsonl(root / "messages" / f"{split}.jsonl")
        for split in ("train", "valid")
    }
    task_splits: dict[str, set[str]] = defaultdict(set)
    samples_by_task: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    sample_ids: set[str] = set()
    action_counts = Counter()
    history_items: list[int] = []
    history_chars: list[int] = []
    input_chars: list[int] = []

    for split, samples in samples_by_split.items():
        messages = messages_by_split[split]
        if len(samples) != len(messages):
            raise ValueError(f"sample/message count mismatch in {split}")
        message_by_id = {item["sample_id"]: item for item in messages}
        if len(message_by_id) != len(messages):
            raise ValueError(f"duplicate message sample_id in {split}")

        for sample in samples:
            errors = sorted(validator.iter_errors(sample), key=lambda error: list(error.path))
            if errors:
                raise ValueError(f"invalid sample {sample.get('sample_id')}: {errors[0].message}")
            sample_id = sample["sample_id"]
            if sample_id in sample_ids:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            sample_ids.add(sample_id)
            if set(sample["output"]) != {"reason", "action"}:
                raise ValueError(f"unexpected output fields: {sample_id}")
            REGISTRY.validate_action(sample["output"])
            if sample["metadata"]["split"] != split:
                raise ValueError(f"split mismatch: {sample_id}")
            task_splits[sample["task_id"]].add(split)
            samples_by_task[sample["task_id"]][sample["turn_id"]] = sample
            action_counts[sample["output"]["action"]["type"]] += 1
            input_chars.append(len(sample["input"]))

            serialized = json.dumps(sample, ensure_ascii=False)
            if "state_delta" in serialized:
                raise ValueError(f"state_delta leaked into {sample_id}")
            terms = find_internal_terms(sample["input"] + "\n" + json.dumps(sample["output"], ensure_ascii=False))
            if terms:
                raise ValueError(f"internal terms in {sample_id}: {terms}")
            if any(header in sample["input"] for header in OLD_CONTEXT_HEADERS):
                raise ValueError(f"legacy context header in {sample_id}")

            turn_id = sample["turn_id"]
            summary = summary_from_input(sample["input"])
            observation_count = sample["input"].count("# Observation")
            if turn_id == 0:
                if summary is not None or observation_count:
                    raise ValueError(f"turn zero contains dynamic context: {sample_id}")
            else:
                if summary is None or observation_count != 1:
                    raise ValueError(f"missing or repeated dynamic context: {sample_id}")
                REGISTRY.validate_summary(summary)
                if len(summary["reason_history"]) != turn_id:
                    raise ValueError(
                        f"reason history length mismatch in {sample_id}: "
                        f"{len(summary['reason_history'])} != {turn_id}"
                    )
                history_items.append(len(summary["reason_history"]))
                history_chars.append(sum(len(reason) for reason in summary["reason_history"]))

            message = message_by_id.get(sample_id)
            if message is None:
                raise ValueError(f"missing messages record: {sample_id}")
            expected_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sample["input"]},
                {"role": "assistant", "content": json.dumps(sample["output"], ensure_ascii=False)},
            ]
            if message["messages"] != expected_messages:
                raise ValueError(f"sample/messages payload mismatch: {sample_id}")

            action = sample["output"]["action"]
            if action["type"] == "finish":
                content = action["content"]
                if needs_chinese_report(content) or not report_headings_are_chinese(content):
                    raise ValueError(f"non-Chinese final report: {sample_id}")

    leaking_tasks = {task_id: splits for task_id, splits in task_splits.items() if len(splits) != 1}
    if leaking_tasks:
        raise ValueError(f"tasks cross data splits: {leaking_tasks}")

    for task_id, turns in samples_by_task.items():
        for turn_id, sample in turns.items():
            if turn_id == 0:
                continue
            history = summary_from_input(sample["input"])["reason_history"]
            for prior_turn, prior_sample in turns.items():
                if prior_turn < turn_id and history[prior_turn] != prior_sample["output"]["reason"]:
                    raise ValueError(
                        f"raw reason mismatch: {task_id} turn {prior_turn} -> {turn_id}"
                    )

    return {
        "tasks": len(task_splits),
        "samples": sum(len(items) for items in samples_by_split.values()),
        "samples_by_split": {split: len(items) for split, items in samples_by_split.items()},
        "actions": dict(action_counts),
        "max_input_chars": max(input_chars, default=0),
        "max_reason_history_items": max(history_items, default=0),
        "mean_reason_history_chars": statistics.mean(history_chars) if history_chars else 0,
        "max_reason_history_chars": max(history_chars, default=0),
        "state_delta_occurrences": 0,
        "legacy_context_occurrences": 0,
        "internal_term_occurrences": 0,
        "split_leakage_tasks": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("agentic_training/data/protocol_warmup_v1"))
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=Path("agentic_training/prompts/system_prompt.md"),
    )
    args = parser.parse_args()
    result = audit(args.root, args.system_prompt)
    lines = [
        "# Protocol Warm-up 数据审计", "",
        f"- 任务数：{result['tasks']}",
        f"- 样本数：{result['samples']}，划分：{result['samples_by_split']}",
        f"- 动作分布：{result['actions']}",
        f"- 最大输入字符数：{result['max_input_chars']}",
        f"- 最大 reason_history 轮数：{result['max_reason_history_items']}",
        f"- reason_history 字符数 mean/max：{result['mean_reason_history_chars']:.1f} / {result['max_reason_history_chars']}",
        f"- state_delta 残留：{result['state_delta_occurrences']}",
        f"- 旧上下文章节残留：{result['legacy_context_occurrences']}",
        f"- 内部生产链路词残留：{result['internal_term_occurrences']}",
        f"- 跨划分任务泄漏：{result['split_leakage_tasks']}", "",
        "结论：Action Schema、逐轮 reason 时序、临时 Observation、train/valid 隔离、中文最终报告和 messages/samples 一致性检查全部通过。",
    ]
    (args.root / "AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
