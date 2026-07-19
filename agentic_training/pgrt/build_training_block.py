#!/usr/bin/env python3
"""Create one PGRT LoRA block with 75/25 output-token replay mixing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_block import write_training_block


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targeted", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="目标模型 tokenizer 路径；正式数据禁止使用字符数近似",
    )
    parser.add_argument("--history-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = write_training_block(
        args.targeted,
        args.history,
        args.output,
        args.manifest,
        model_path=args.model_path,
        replay_fraction=args.history_fraction,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
