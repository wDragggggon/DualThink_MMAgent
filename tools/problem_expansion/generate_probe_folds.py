#!/usr/bin/env python3
"""Partition a generated problem pool into disjoint adaptive probe folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .probe_folds import write_probe_fold_manifest
except ImportError:
    from probe_folds import write_probe_fold_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--strategy",
        choices=("balanced", "pgrt_incidence"),
        default="balanced",
    )
    parser.add_argument(
        "--role",
        choices=("adaptive_probe", "heldout_dev"),
        default="adaptive_probe",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = write_probe_fold_manifest(
        args.problem_root,
        output=args.output,
        fold_count=args.folds,
        seed=args.seed,
        role=args.role,
        strategy=args.strategy,
    )
    print(json.dumps({
        "role": manifest["role"],
        "task_count": manifest["task_count"],
        "fold_count": manifest["fold_count"],
        "strategy": manifest["strategy"],
        "fold_sizes": [fold["task_count"] for fold in manifest["folds"]],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
