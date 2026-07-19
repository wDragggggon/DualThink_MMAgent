#!/usr/bin/env python3
"""Create a fresh-instance PGRT replay plan from a TRACE skill distribution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .replay_plan import write_replay_plan
else:  # Support `python tools/problem_expansion/generate_replay_plan.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.problem_expansion.replay_plan import write_replay_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["pgrt"], default="pgrt")
    parser.add_argument("--skill-distribution", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = write_replay_plan(
        args.problem_root,
        args.skill_distribution,
        output=args.output,
        count=args.count,
        seed=args.seed,
    )
    print(json.dumps({
        "task_count": plan["task_count"],
        "allocation": plan["allocation"],
        "priority_counts": plan["priority_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
