#!/usr/bin/env python3
"""Validate benchmark separation, coverage, uniqueness and executable metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BENCH_ROOT / "data")
    args = parser.parse_args()
    manifest = load(args.data_root / "MANIFEST.json")
    errors: list[str] = []
    counts = Counter(row["difficulty"] for row in manifest["tasks"])
    if counts != Counter({"easy": 30, "normal": 30, "hard": 30}):
        errors.append(f"difficulty_counts:{dict(counts)}")
    diversity = defaultdict(set)
    hashes = []
    for row in manifest["tasks"]:
        task_id = row["task_id"]
        public = args.data_root / row["public_path"]
        private = args.data_root / row["private_path"]
        problem_path = public / "test/test.json"
        verifier_path = private / "verifier/verifier.json"
        if not problem_path.is_file() or not verifier_path.is_file():
            errors.append(f"missing_task_files:{task_id}")
            continue
        problem = load(problem_path)
        serialized = json.dumps(problem, ensure_ascii=False).lower()
        if any(token in serialized for token in ("verifier/private", "benchmark_refs", "hidden answer")):
            errors.append(f"private_leak_in_problem:{task_id}")
        if (public / "verifier").exists():
            errors.append(f"private_directory_in_public:{task_id}")
        if not list((public / "test/data").glob("*.csv")):
            errors.append(f"missing_public_data:{task_id}")
        verifier_record = load(verifier_path)
        private_csv = list((private / "verifier/private").glob("*.csv"))
        constraint_evaluator = bool(verifier_record.get("verifier", {}).get("hard_checks"))
        if not private_csv and not constraint_evaluator:
            errors.append(f"missing_truth_or_constraint_evaluator:{task_id}")
        actual_hash = tree_hash(public / "test")
        if actual_hash != row["public_hash"]:
            errors.append(f"hash_mismatch:{task_id}")
        hashes.append(actual_hash)
        diversity[row["difficulty"]].add(row["family"])
    if len(hashes) != len(set(hashes)):
        errors.append("duplicate_public_task_hash")
    minimum = {"easy": 25, "normal": 25, "hard": 15}
    for level, expected in minimum.items():
        if len(diversity[level]) < expected:
            errors.append(f"insufficient_family_diversity:{level}:{len(diversity[level])}")
    report = {
        "status": "passed" if not errors else "failed",
        "task_count": len(manifest["tasks"]),
        "difficulty_counts": dict(counts),
        "family_diversity": {key: len(value) for key, value in diversity.items()},
        "unique_public_hashes": len(set(hashes)),
        "errors": errors,
    }
    output = BENCH_ROOT / "BENCHMARK_VALIDATION.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
