#!/usr/bin/env python3
"""Select the checkpoint with the lowest finite eval_loss."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    candidates = []
    for checkpoint in args.output_dir.glob("checkpoint-*"):
        state = checkpoint / "trainer_state.json"
        adapter = checkpoint / "adapter_model.safetensors"
        if not state.is_file() or not adapter.is_file():
            continue
        history = json.loads(state.read_text(encoding="utf-8")).get("log_history", [])
        losses = [float(row["eval_loss"]) for row in history if "eval_loss" in row and math.isfinite(float(row["eval_loss"]))]
        if losses:
            candidates.append((min(losses), int(checkpoint.name.split("-")[-1]), checkpoint.resolve()))
    if not candidates:
        if (args.output_dir / "adapter_model.safetensors").is_file():
            print(args.output_dir.resolve())
            return 0
        raise SystemExit("no evaluated checkpoint found")
    print(min(candidates, key=lambda item: (item[0], -item[1]))[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

