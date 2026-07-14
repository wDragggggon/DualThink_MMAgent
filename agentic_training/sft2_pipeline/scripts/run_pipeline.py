#!/usr/bin/env python3
"""Resume-safe stage orchestrator for the SFT-2 data pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import PIPELINE_ROOT


SCRIPTS = PIPELINE_ROOT / "scripts"


def run(name: str, arguments: list[str]) -> None:
    command = [sys.executable, str(SCRIPTS / name), *arguments]
    print("[pipeline]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-stage", choices=["problems", "rollout", "teacher", "rules", "dataset", "validate"], default="problems")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--one-per-family", action="store_true")
    parser.add_argument("--rollouts-per-task", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--rollout-concurrency", type=int, default=8)
    parser.add_argument("--teacher-concurrency", type=int, default=3)
    parser.add_argument("--teacher-backend", choices=["codex", "openai", "structural"], default="codex")
    parser.add_argument("--teacher-model", default="")
    parser.add_argument("--teacher-base-url", default="http://127.0.0.1:9000/v1")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-small", action="store_true")
    args = parser.parse_args()
    order = ["problems", "rollout", "teacher", "rules", "dataset", "validate"]
    start = order.index(args.from_stage)
    common_limit = ["--limit", str(args.limit)] if args.limit else []
    overwrite = ["--overwrite"] if args.overwrite else []
    if start <= 0:
        run("generate_problem_bank.py", ["--force"] if args.overwrite else [])
    if start <= 1:
        family_sample = ["--one-per-family"] if args.one_per_family else []
        run("rollout_student.py", ["--rollouts-per-task", str(args.rollouts_per_task), "--max-turns", str(args.max_turns), "--concurrency", str(args.rollout_concurrency), *common_limit, *family_sample, *overwrite])
    if start <= 2:
        teacher_args = ["--backend", args.teacher_backend, "--model", args.teacher_model, "--base-url", args.teacher_base_url, "--concurrency", str(args.teacher_concurrency), *common_limit, *overwrite]
        run("teacher_repair.py", teacher_args)
    if start <= 3:
        rule_backend = args.teacher_backend if args.teacher_backend in {"codex", "openai"} else "deterministic"
        run("extract_rules.py", ["--backend", rule_backend, "--model", args.teacher_model, "--base-url", args.teacher_base_url])
    if start <= 4:
        run("build_dataset.py", ["--allow-small"] if args.allow_small else [])
    if start <= 5:
        run("validate_dataset.py", ["--allow-small"] if args.allow_small else [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
