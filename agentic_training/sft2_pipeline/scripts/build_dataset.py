#!/usr/bin/env python3
"""Export accepted corrected trajectories as one-step and two-step SFT messages."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from common import DATA_ROOT, PIPELINE_ROOT, read_json, system_prompt, write_json, write_jsonl


def full_system_prompt(rules_path: Path) -> str:
    base = system_prompt()
    if rules_path.is_file():
        rules = rules_path.read_text(encoding="utf-8").strip()
        if rules:
            return base + "\n\n" + rules
    return base


def message_row(sample: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    events = sample["events"]
    messages = [{"role": "system", "content": prompt}]
    for event in events:
        messages.append({"role": "user", "content": json.dumps(event["input"], ensure_ascii=False)})
        messages.append({"role": "assistant", "content": json.dumps(event["output"], ensure_ascii=False)})
    return {"sample_id": sample["sample_id"], "task_id": sample["task_id"], "messages": messages, "metadata": sample["metadata"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected-root", type=Path, default=DATA_ROOT / "corrected_trajectories")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT / "dataset")
    parser.add_argument("--rules", type=Path, default=DATA_ROOT / "rules/prompt_addendum.md")
    parser.add_argument("--two-step-ratio", type=float, default=0.2)
    parser.add_argument("--min-samples", type=int, default=4200)
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-small", action="store_true")
    args = parser.parse_args()
    manifest = read_json(DATA_ROOT / "MANIFEST.json")
    task_meta = {row["task_id"]: row for row in manifest["tasks"]}
    rng = random.Random(args.seed)
    singles, pair_candidates = [], []

    for path in sorted(args.corrected_root.glob("*.json")):
        trajectory = read_json(path)
        if not trajectory.get("quality_gate", {}).get("passed"):
            continue
        task_id = trajectory["task_id"]
        meta = task_meta[task_id]
        events = trajectory["events"]
        for index, event in enumerate(events):
            singles.append({
                "sample_id": f"{task_id}_turn_{index:02d}",
                "task_id": task_id,
                "trajectory_id": trajectory["trajectory_id"],
                "window_size": 1,
                "events": [event],
                "metadata": {"split": meta["split"], "family": meta["family"], "action_type": event["output"]["action"]["type"], "source": "teacher_corrected_replay"},
            })
            if index + 1 < len(events):
                pair_candidates.append({
                    "sample_id": f"{task_id}_turn_{index:02d}_{index+1:02d}",
                    "task_id": task_id,
                    "trajectory_id": trajectory["trajectory_id"],
                    "window_size": 2,
                    "events": [event, events[index + 1]],
                    "metadata": {"split": meta["split"], "family": meta["family"], "action_type": f"{event['output']['action']['type']}->{events[index+1]['output']['action']['type']}", "source": "teacher_corrected_replay"},
                })

    desired_pairs = min(
        len(pair_candidates),
        max(round(len(singles) * args.two_step_ratio), max(0, args.min_samples - len(singles))),
    )
    rng.shuffle(pair_candidates)
    samples = singles + pair_candidates[:desired_pairs]
    if len(samples) > args.max_samples:
        # Keep every one-step state before optional two-step windows.
        room = max(0, args.max_samples - len(singles))
        samples = singles[: args.max_samples] + pair_candidates[:room] if len(singles) <= args.max_samples else singles[: args.max_samples]
    samples.sort(key=lambda row: (row["metadata"]["split"], row["task_id"], row["sample_id"]))
    if len(samples) < args.min_samples and not args.allow_small:
        raise RuntimeError(f"only {len(samples)} samples passed; require at least {args.min_samples}")

    prompt = full_system_prompt(args.rules)
    write_jsonl(args.output_root / "samples.jsonl", samples)
    counts = Counter()
    for split in ("train", "valid"):
        split_samples = [row for row in samples if row["metadata"]["split"] == split]
        rows = [message_row(row, prompt) for row in split_samples]
        write_jsonl(args.output_root / "messages" / f"{split}.jsonl", rows)
        counts[split] = len(rows)
    write_json(args.output_root / "MANIFEST.json", {
        "sample_count": len(samples),
        "single_step_count": sum(row["window_size"] == 1 for row in samples),
        "two_step_count": sum(row["window_size"] == 2 for row in samples),
        "split_counts": dict(counts),
        "family_counts": dict(Counter(row["metadata"]["family"] for row in samples)),
        "action_counts": dict(Counter(row["metadata"]["action_type"] for row in samples)),
        "rules_path": str(args.rules),
    })
    print(json.dumps(read_json(args.output_root / "MANIFEST.json"), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
