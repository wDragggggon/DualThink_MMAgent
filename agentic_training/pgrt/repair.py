"""Convert TRACE failures into a Harness-compatible repair-check fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_repair_fold(
    repair_manifest: dict[str, Any],
    probe_manifest: dict[str, Any],
    *,
    fold_id: str,
) -> dict[str, Any]:
    selected = next(
        (item for item in probe_manifest.get("folds", []) if item.get("fold_id") == fold_id),
        None,
    )
    if not isinstance(selected, dict):
        raise ValueError(f"unknown adaptive probe fold: {fold_id}")
    allowed = {str(item) for item in selected.get("task_ids", [])}
    failed = [
        str(item.get("task_id"))
        for item in repair_manifest.get("tasks", [])
        if str(item.get("task_id")) in allowed
    ]
    if len(failed) != len(set(failed)):
        raise ValueError("repair manifest contains duplicate task ids")
    return {
        "version": "1.0",
        "role": "pgrt_original_failure_repair_check",
        "source_manifest": probe_manifest.get("source_manifest", "manifest.json"),
        "source_manifest_sha256": probe_manifest.get("source_manifest_sha256"),
        "task_count": len(failed),
        "training_use": "forbidden",
        "folds": [{
            "fold_id": "repair_failures",
            "task_count": len(failed),
            "task_ids": sorted(failed),
        }],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-manifest", type=Path, required=True)
    parser.add_argument("--probe-manifest", type=Path, required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    repair = json.loads(args.repair_manifest.read_text(encoding="utf-8"))
    probe = json.loads(args.probe_manifest.read_text(encoding="utf-8"))
    value = build_repair_fold(repair, probe, fold_id=args.fold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
