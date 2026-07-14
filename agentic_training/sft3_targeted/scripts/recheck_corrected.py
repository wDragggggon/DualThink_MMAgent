#!/usr/bin/env python3
"""Replay failed teacher trajectories after harness or public-task fixes."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
DATA_ROOT = PIPELINE_ROOT / "data"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

import teacher_repair as base  # noqa: E402
from common import load_config, read_json, write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PIPELINE_ROOT / "configs/default.json")
    parser.add_argument("--all", action="store_true", help="deprecated: all trajectories are replayed by default")
    parser.add_argument("--failed-only", action="store_true", help="skip trajectories that already pass")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append", help="only replay the selected task; may be repeated")
    args = parser.parse_args()
    timeout = int(load_config(args.config)["run_timeout_sec"])
    paths = sorted((DATA_ROOT / "corrected_trajectories").glob("SFT3_*.json"))
    selected = set(args.task_id or [])
    checked = newly_accepted = still_failed = 0

    for path in paths:
        if selected and path.stem not in selected:
            continue
        old = read_json(path)
        if old.get("quality_gate", {}).get("passed") and args.failed_only:
            continue
        if args.limit is not None and checked >= args.limit:
            break
        outputs = [event["output"] for event in old.get("events", []) if "output" in event]
        if not outputs:
            continue
        task_dir = DATA_ROOT / "tasks" / path.stem
        replay = base.replay_outputs(task_dir, outputs, timeout)
        replay["teacher_review_path"] = old.get("teacher_review_path", str(DATA_ROOT / "teacher_reviews" / path.name))
        replay["student_trace_path"] = old.get("student_trace_path", str(DATA_ROOT / "selected_rollouts" / path.name))
        write_json(path, replay)

        review_path = DATA_ROOT / "teacher_reviews" / path.name
        if review_path.is_file():
            review = read_json(review_path)
            review["accepted"] = bool(replay.get("quality_gate", {}).get("passed"))
            review.setdefault("local_rechecks", []).append({
                "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                "terminal_status": replay.get("terminal_status"),
                "quality_gate": replay.get("quality_gate", {}),
            })
            write_json(review_path, review)
        checked += 1
        if replay.get("quality_gate", {}).get("passed"):
            newly_accepted += 1
        else:
            still_failed += 1

    print(json.dumps({"checked": checked, "newly_accepted": newly_accepted, "still_failed": still_failed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
