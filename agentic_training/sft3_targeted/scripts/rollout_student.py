#!/usr/bin/env python3
"""Run checkpoint-468 on SFT3 tasks with the existing real harness."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

import rollout_student as base  # noqa: E402


def sft3_system_prompt() -> str:
    prompt = (PROJECT_ROOT / "agentic_training/prompts/system_prompt.md").read_text(encoding="utf-8").strip()
    addendum = (PIPELINE_ROOT / "prompts/student_addendum.md").read_text(encoding="utf-8").strip()
    return prompt + "\n\n" + addendum


def add_default(flag: str, value: Path) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, str(value)])


def main() -> int:
    data = PIPELINE_ROOT / "data"
    add_default("--tasks-root", data / "tasks")
    add_default("--raw-root", data / "raw_rollouts")
    add_default("--selected-root", data / "selected_rollouts")
    add_default("--config", PIPELINE_ROOT / "configs/default.json")
    base.system_prompt = sft3_system_prompt
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
