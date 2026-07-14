#!/usr/bin/env python3
"""Ask GPT-5.6 Terra to audit aggregate results and write the final report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"
sys.path.insert(0, str(ROOT / "agentic_training/sft2_pipeline/scripts"))
from common import CodexClient, read_json, read_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    args = parser.parse_args()
    summary = read_json(args.run_root / "EVALUATION_SUMMARY.json")
    scores = read_jsonl(args.run_root / "task_scores.jsonl")
    public_rows = [{
        "task_id": row["task_id"], "difficulty": row["difficulty"], "family": row["family"],
        "private_passed": row["private_passed"], "dimensions": row["dimensions"],
        "semantic": row["semantic"], "final_total": row["final_total"], "findings": row["findings"],
    } for row in scores]
    instruction = (BENCH_ROOT / "prompts/final_report.md").read_text(encoding="utf-8")
    client = CodexClient(args.model, reasoning_effort=args.reasoning_effort)
    report = client.complete([
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps({"summary": summary, "public_task_scores": public_rows}, ensure_ascii=False)},
    ])
    output = args.run_root / "FINAL_EVALUATION_REPORT.md"
    output.write_text(report.strip() + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
