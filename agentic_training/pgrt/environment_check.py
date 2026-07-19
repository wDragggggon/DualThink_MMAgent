#!/usr/bin/env python3
"""Validate a PGRT host without starting vLLM or training."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def check_environment(config_path: Path, *, require_gpus: bool = False) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    paths = {
        "base_model": Path(config["base_model"]),
        "protocol_checkpoint": root / config["protocol_checkpoint"],
        "swift_python": Path("/home/wenlong/miniforge3-clean/envs/swift-vllm/bin/python"),
        "system_prompt": root / "agentic_training/prompts/system_prompt.md",
    }
    checks = {name: path.exists() for name, path in paths.items()}
    gpu_count = 0
    gpu_error = ""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            env={**os.environ, "LC_ALL": "C"},
        )
        if result.returncode == 0:
            gpu_count = len([line for line in result.stdout.splitlines() if line.strip()])
        else:
            gpu_error = result.stderr.strip() or result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        gpu_error = str(exc)
    checks["two_gpus"] = gpu_count >= 2
    passed = all(value for key, value in checks.items() if key != "two_gpus")
    if require_gpus:
        passed = passed and checks["two_gpus"]
    return {
        "passed": passed,
        "formal_training_enabled": bool(config.get("formal_training_enabled")),
        "checks": checks,
        "gpu_count": gpu_count,
        "gpu_error": gpu_error,
        "resolved_paths": {name: str(path) for name, path in paths.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--require-gpus", action="store_true")
    args = parser.parse_args(argv)
    report = check_environment(args.config, require_gpus=args.require_gpus)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
