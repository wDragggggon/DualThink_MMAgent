"""Build the fixed 20-task Regression Guard used by PGRT."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _stable_number(*parts: object) -> int:
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def build_guard_manifest(
    source: dict[str, Any],
    *,
    source_sha256: str,
    adaptive_probe_sha256: str,
    total_tasks: int = 20,
    fold_count: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Select a compact direction-balanced guard and split it into five mini-folds."""
    if total_tasks != 20 or fold_count != 5:
        raise ValueError("PGRT V1 Regression Guard requires 20 tasks in five folds")
    if source_sha256 == adaptive_probe_sha256:
        raise ValueError("Regression Guard must come from a different problem-bank instance")
    entries = source.get("problems")
    if not isinstance(entries, list) or len(entries) < total_tasks:
        raise ValueError("guard source does not contain enough tasks")

    selected: list[dict[str, Any]] = []
    remaining = list(entries)
    direction_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    schema_counts: Counter[str] = Counter()
    while len(selected) < total_tasks:
        remaining.sort(key=lambda item: (
            direction_counts[str(item.get("direction"))],
            family_counts[str(item.get("family"))],
            schema_counts[str(item.get("schema"))],
            _stable_number(seed, item.get("problem_id"), "guard"),
        ))
        chosen = remaining.pop(0)
        selected.append(chosen)
        direction_counts[str(chosen.get("direction"))] += 1
        family_counts[str(chosen.get("family"))] += 1
        schema_counts[str(chosen.get("schema"))] += 1

    folds: list[list[str]] = [[] for _ in range(fold_count)]
    fold_directions = [Counter() for _ in range(fold_count)]
    for item in sorted(selected, key=lambda value: (
        str(value.get("direction")),
        _stable_number(seed, value.get("problem_id"), "guard_fold"),
    )):
        direction = str(item.get("direction"))
        index = min(
            range(fold_count),
            key=lambda candidate: (
                len(folds[candidate]),
                fold_directions[candidate][direction],
                _stable_number(seed, item.get("problem_id"), candidate),
            ),
        )
        folds[index].append(str(item["problem_id"]))
        fold_directions[index][direction] += 1
    if [len(fold) for fold in folds] != [4] * 5:
        raise RuntimeError("Regression Guard mini-folds are not exactly balanced")

    records = []
    for index, task_ids in enumerate(folds, start=1):
        records.append({
            "fold_id": f"guard_{index:02d}",
            "task_count": len(task_ids),
            "task_ids": sorted(task_ids),
        })
    return {
        "version": "1.0",
        "role": "regression_guard",
        "source_manifest": "manifest.json",
        "source_manifest_sha256": source_sha256,
        "adaptive_probe_manifest_sha256": adaptive_probe_sha256,
        "task_count": total_tasks,
        "fold_count": fold_count,
        "tasks_per_round": 16,
        "selection_rule": "训练当前 Fold 后跳过同编号 guard mini-fold，只运行其余四折。",
        "folds": records,
    }


def write_guard_manifest(
    problem_root: Path,
    adaptive_probe_manifest: Path,
    output: Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    source_path = problem_root.resolve() / "manifest.json"
    source_raw = source_path.read_bytes()
    adaptive_raw = adaptive_probe_manifest.resolve().read_bytes()
    source = json.loads(source_raw)
    value = build_guard_manifest(
        source,
        source_sha256=hashlib.sha256(source_raw).hexdigest(),
        adaptive_probe_sha256=hashlib.sha256(adaptive_raw).hexdigest(),
        seed=seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem-root", type=Path, required=True)
    parser.add_argument("--adaptive-probe-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260720)
    args = parser.parse_args(argv)
    value = write_guard_manifest(
        args.problem_root,
        args.adaptive_probe_manifest,
        args.output,
        seed=args.seed,
    )
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
