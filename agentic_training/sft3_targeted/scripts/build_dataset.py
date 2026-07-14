#!/usr/bin/env python3
"""Build quota-controlled one-step and two-step SFT3 samples."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
DATA_ROOT = PIPELINE_ROOT / "data"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

from common import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402


FOCUS_WEIGHTS = {
    "schema_action_transition": 0.15,
    "profile_to_solver": 0.15,
    "error_repair_loop": 0.20,
    "constraints_optimality": 0.20,
    "evidence_report": 0.10,
    "broad_closed_loop": 0.20,
}

DEFAULT_MATRIX = {
    "train": {
        "schema_action_transition": 608,
        "profile_to_solver": 607,
        "error_repair_loop": 810,
        "constraints_optimality": 810,
        "evidence_report": 405,
        "broad_closed_loop": 810,
    },
    "valid": {
        "schema_action_transition": 34,
        "profile_to_solver": 34,
        "error_repair_loop": 45,
        "constraints_optimality": 45,
        "evidence_report": 22,
        "broad_closed_loop": 45,
    },
    "test": {
        "schema_action_transition": 33,
        "profile_to_solver": 34,
        "error_repair_loop": 45,
        "constraints_optimality": 45,
        "evidence_report": 23,
        "broad_closed_loop": 45,
    },
}


def system_prompt() -> str:
    base = (PROJECT_ROOT / "agentic_training/prompts/system_prompt.md").read_text(encoding="utf-8").strip()
    addendum = (PIPELINE_ROOT / "prompts/student_addendum.md").read_text(encoding="utf-8").strip()
    return base + "\n\n" + addendum


def make_sample(
    trajectory: Dict[str, Any],
    meta: Dict[str, Any],
    start: int,
    width: int,
) -> Dict[str, Any]:
    events = trajectory["events"][start : start + width]
    action_types = "->".join(event["output"]["action"]["type"] for event in events)
    return {
        "sample_id": f"{meta['task_id']}_turn_{start:02d}" + (f"_{start + 1:02d}" if width == 2 else ""),
        "task_id": meta["task_id"],
        "trajectory_id": trajectory["trajectory_id"],
        "window_size": width,
        "events": events,
        "metadata": {
            "split": meta["split"],
            "family": meta["family"],
            "training_focus": meta["training_focus"],
            "action_type": action_types,
            "source": "checkpoint468_real_rollout_luna_corrected_replay",
        },
    }


def as_messages(sample: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    messages = [{"role": "system", "content": prompt}]
    for event in sample["events"]:
        messages.append({"role": "user", "content": json.dumps(event["input"], ensure_ascii=False)})
        messages.append({"role": "assistant", "content": json.dumps(event["output"], ensure_ascii=False)})
    return {
        "sample_id": sample["sample_id"],
        "task_id": sample["task_id"],
        "messages": messages,
        "metadata": sample["metadata"],
    }


def token_counter(model_path: str):
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)

        def count(messages: list[Dict[str, str]]) -> int:
            try:
                return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
            except Exception:
                return sum(len(tokenizer.encode(item["content"], add_special_tokens=False)) + 4 for item in messages)

        return count, "model_tokenizer"
    except Exception:
        return lambda messages: sum(max(1, len(item["content"]) // 2) + 4 for item in messages), "character_fallback"


def select_cell(
    singles: list[Dict[str, Any]],
    pairs: list[Dict[str, Any]],
    quota: int,
    two_step_ratio: float,
    rng: random.Random,
) -> list[Dict[str, Any]]:
    rng.shuffle(singles)
    rng.shuffle(pairs)
    wanted_pairs = round(quota * two_step_ratio)
    wanted_singles = quota - wanted_pairs
    selected = singles[:wanted_singles] + pairs[:wanted_pairs]
    used = {row["sample_id"] for row in selected}
    if len(selected) < quota:
        remainder = [row for row in singles[wanted_singles:] + pairs[wanted_pairs:] if row["sample_id"] not in used]
        rng.shuffle(remainder)
        selected.extend(remainder[: quota - len(selected)])
    if len(selected) < quota:
        raise RuntimeError(f"candidate shortage: need={quota}, available={len(selected)}")
    return selected


def write_report(manifest: Dict[str, Any], path: Path) -> None:
    lines = [
        "# SFT3 Targeted 数据集报告",
        "",
        f"- 样本总数：{manifest['sample_count']}",
        f"- 单步 / 双步：{manifest['single_step_count']} / {manifest['two_step_count']}",
        f"- Luna 本地重放通过轨迹：{manifest['accepted_trajectory_count']}",
        f"- checkpoint-468 原始终止状态：{manifest['student_terminal_counts']}",
        f"- 原始无效 schema 尝试：{manifest['student_invalid_attempt_count']}",
        f"- Token 统计方式：{manifest['token_counter']}",
        f"- 超长候选过滤：{manifest['overlength_removed']}",
        "",
        "## 六类分布",
        "",
    ]
    for focus, count in manifest["focus_counts"].items():
        lines.append(f"- `{focus}`：{count} ({count / manifest['sample_count']:.1%})")
    lines.extend(["", "## 数据划分", ""])
    for split, count in manifest["split_counts"].items():
        lines.append(f"- `{split}`：{count}")
    lines.extend(["", "样本按任务和算法族划分，同一任务的全部步骤只存在于一个 split。教师输入不包含隔离 verifier、隐藏答案或 Benchmark 数据。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--target-samples", type=int, default=4500)
    parser.add_argument("--two-step-ratio", type=float, default=0.25)
    parser.add_argument("--max-sequence-tokens", type=int, default=4352)
    parser.add_argument("--model-path", default="/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B")
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()
    if args.target_samples != 4500:
        raise ValueError("the audited quota matrix currently requires --target-samples 4500")

    manifest = read_json(args.data_root / "MANIFEST.json")
    task_meta = {row["task_id"]: row for row in manifest["tasks"]}
    prompt = system_prompt()
    count_tokens, counter_name = token_counter(args.model_path)
    candidates: Dict[tuple[str, str, int], list[Dict[str, Any]]] = defaultdict(list)
    accepted = 0
    overlength = 0
    corrected_failure_runs = 0

    for path in sorted((args.data_root / "corrected_trajectories").glob("*.json")):
        trajectory = read_json(path)
        if not trajectory.get("quality_gate", {}).get("passed"):
            continue
        accepted += 1
        meta = task_meta[trajectory["task_id"]]
        corrected_failure_runs += sum(
            event["output"]["action"]["type"] == "run" and not event["environment_result"]["ok"]
            for event in trajectory["events"]
        )
        for start in range(len(trajectory["events"])):
            for width in (1, 2):
                if start + width > len(trajectory["events"]):
                    continue
                sample = make_sample(trajectory, meta, start, width)
                messages = as_messages(sample, prompt)["messages"]
                tokens = count_tokens(messages)
                sample["metadata"]["token_count"] = tokens
                if tokens > args.max_sequence_tokens:
                    overlength += 1
                    continue
                candidates[(meta["split"], meta["training_focus"], width)].append(sample)

    rng = random.Random(args.seed)
    selected: list[Dict[str, Any]] = []
    availability: Dict[str, int] = {}
    for split, focus_quotas in DEFAULT_MATRIX.items():
        for focus, quota in focus_quotas.items():
            singles = candidates[(split, focus, 1)]
            pairs = candidates[(split, focus, 2)]
            availability[f"{split}/{focus}/single"] = len(singles)
            availability[f"{split}/{focus}/pair"] = len(pairs)
            selected.extend(select_cell(singles, pairs, quota, args.two_step_ratio, rng))

    selected.sort(key=lambda row: (row["metadata"]["split"], row["task_id"], row["sample_id"]))
    output_root = args.data_root / "dataset"
    write_jsonl(output_root / "samples.jsonl", selected)
    for split in ("train", "valid", "test"):
        rows = [as_messages(row, prompt) for row in selected if row["metadata"]["split"] == split]
        write_jsonl(output_root / "messages" / f"{split}.jsonl", rows)

    student_terminal = Counter()
    student_invalid_attempts = 0
    for path in (args.data_root / "selected_rollouts").glob("*.json"):
        row = read_json(path)
        student_terminal[row.get("terminal_status", "unknown")] += 1
        student_invalid_attempts += len(row.get("invalid_attempts", []))
    result = {
        "sample_count": len(selected),
        "single_step_count": sum(row["window_size"] == 1 for row in selected),
        "two_step_count": sum(row["window_size"] == 2 for row in selected),
        "split_counts": dict(Counter(row["metadata"]["split"] for row in selected)),
        "focus_counts": dict(Counter(row["metadata"]["training_focus"] for row in selected)),
        "family_counts": dict(Counter(row["metadata"]["family"] for row in selected)),
        "action_counts": dict(Counter(row["metadata"]["action_type"] for row in selected)),
        "accepted_trajectory_count": accepted,
        "corrected_real_failure_runs": corrected_failure_runs,
        "student_terminal_counts": dict(student_terminal),
        "student_invalid_attempt_count": student_invalid_attempts,
        "token_counter": counter_name,
        "max_sequence_tokens": args.max_sequence_tokens,
        "overlength_removed": overlength,
        "candidate_availability": availability,
        "source": "checkpoint-468 real rollout followed by GPT-5.6 Luna correction and local replay",
    }
    write_json(output_root / "MANIFEST.json", result)
    write_report(result, output_root / "DATASET_REPORT.md")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
