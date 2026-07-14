#!/usr/bin/env python3
"""Verify that SFT labels mask system/user input and supervise assistant output only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from swift.model import get_model_processor
from swift.template import get_template


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "agentic_training/data/sft1/messages/train.jsonl"
DEFAULT_MODEL = Path("/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples.")
    parser.add_argument("--max-length", type=int, default=4352)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    _, processor = get_model_processor(str(args.model), load_model=False)
    template = get_template(
        processor,
        template_type="qwen3_5",
        max_length=args.max_length,
        loss_scale="default",
        add_non_thinking_prefix=False,
    )
    template.set_mode("train")

    rows = []
    with args.data.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if args.max_samples and index >= args.max_samples:
                break
            record = json.loads(line)
            encoded = template.encode({"messages": record["messages"]})
            labels = encoded["labels"]
            supervised = [position for position, label in enumerate(labels) if label != -100]
            if not supervised:
                raise RuntimeError(f"sample {index} contains no supervised output tokens")
            first = supervised[0]
            if any(label != -100 for label in labels[:first]):
                raise RuntimeError(f"sample {index} has unmasked tokens before assistant output")
            rows.append({
                "total": len(labels),
                "masked": sum(label == -100 for label in labels),
                "supervised": len(supervised),
                "first_supervised": first,
            })

    report: Dict[str, Any] = {
        "samples_checked": len(rows),
        "loss_scale": "default",
        "input_labels": -100,
        "all_prefix_input_tokens_masked": True,
        "total_tokens": sum(row["total"] for row in rows),
        "masked_input_tokens": sum(row["masked"] for row in rows),
        "supervised_output_tokens": sum(row["supervised"] for row in rows),
        "supervised_ratio": round(
            sum(row["supervised"] for row in rows) / sum(row["total"] for row in rows), 6
        ),
        "min_first_supervised_index": min(row["first_supervised"] for row in rows),
        "max_first_supervised_index": max(row["first_supervised"] for row in rows),
        "status": "passed",
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
