#!/usr/bin/env python3
"""Generate private trajectory scenarios for warm-up or TRACE-guided replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .trajectory_scenarios import write_trajectory_plan
except ImportError:  # Support direct script execution.
    from trajectory_scenarios import write_trajectory_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem-root",
        type=Path,
        default=Path("agentic_training/problems"),
        help="Problem bank containing manifest.json.",
    )
    parser.add_argument(
        "--trace-root",
        type=Path,
        help="Optional root containing TRACE_EVALUATION.json reports.",
    )
    parser.add_argument(
        "--scenario",
        choices=[
            "direct_code",
            "structure_read",
            "analysis_probe",
            "constraint_code",
            "evidence_report",
            "trace",
        ],
        help="Generate only one applicable scenario; trace uses observed failures only.",
    )
    parser.add_argument("--count", type=int, help="Maximum number of trajectory plans.")
    parser.add_argument("--split", choices=["train", "valid"])
    parser.add_argument("--output-name", default="trajectory_plan.jsonl")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.problem_root.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing problem manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("problems")
    if not isinstance(entries, list):
        raise ValueError("manifest problems must be an array")
    summary = write_trajectory_plan(
        root,
        entries,
        int(manifest.get("seed", 0)),
        trace_root=args.trace_root.resolve() if args.trace_root else None,
        requested_scenario=args.scenario,
        count=args.count,
        split=args.split,
        output_name=args.output_name,
    )
    print(json.dumps({"problem_root": str(root), **summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
