#!/usr/bin/env python3
"""Run concurrent teacher rollouts and extract one/two-turn PGRT data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__:
    from .pgrt_data import generate_pgrt_data
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.problem_expansion.pgrt_data import generate_pgrt_data

from agentic_training.harness.config import RuntimeConfig, SandboxConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--teacher-base-url", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--teacher-api-key", default="EMPTY")
    parser.add_argument("--system-prompt", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--sandbox", choices=["bubblewrap", "docker", "process"], default="bubblewrap")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sandbox = replace(
        SandboxConfig.from_env(timeout_sec=args.timeout),
        backend=args.sandbox,
    )
    status = generate_pgrt_data(
        problem_root=args.problem_root,
        plan_path=args.plan,
        output_root=args.output_root,
        base_url=args.teacher_base_url,
        model=args.teacher_model,
        api_key=args.teacher_api_key,
        system_prompt=args.system_prompt.read_text(encoding="utf-8"),
        runtime_config=RuntimeConfig(
            max_turns=args.max_turns,
            sandbox=sandbox,
        ),
        concurrency=args.concurrency,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        overwrite=args.overwrite,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 1 if status["rejected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
