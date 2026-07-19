"""Deterministic, disjoint fold manifests for adaptive PGRT probes."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _stable_number(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def assign_probe_folds(
    entries: list[dict[str, Any]],
    fold_count: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Partition tasks once while balancing direction, schema and objective."""
    if not 2 <= fold_count <= 10:
        raise ValueError("fold_count must be between 2 and 10")
    if len(entries) < fold_count:
        raise ValueError("probe pool must contain at least one task per fold")
    task_ids = [str(item.get("problem_id", "")) for item in entries]
    if not all(task_ids) or len(task_ids) != len(set(task_ids)):
        raise ValueError("probe entries must have unique non-empty problem_id values")

    folds: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
    direction_counts = [Counter() for _ in range(fold_count)]
    schema_counts = [Counter() for _ in range(fold_count)]
    objective_counts = [Counter() for _ in range(fold_count)]
    ordered = sorted(
        entries,
        key=lambda item: (
            str(item.get("direction", "")),
            _stable_number(seed, item.get("problem_id"), "probe_order"),
        ),
    )
    for entry in ordered:
        direction = str(entry.get("direction", "unknown"))
        schema = str(entry.get("schema", "unknown"))
        objective = str(entry.get("objective", "unknown"))
        fold_index = min(
            range(fold_count),
            key=lambda index: (
                direction_counts[index][direction],
                len(folds[index]),
                schema_counts[index][schema],
                objective_counts[index][objective],
                _stable_number(seed, entry["problem_id"], index, "probe_fold"),
            ),
        )
        folds[fold_index].append(entry)
        direction_counts[fold_index][direction] += 1
        schema_counts[fold_index][schema] += 1
        objective_counts[fold_index][objective] += 1
    return folds


def assign_pgrt_incidence_folds(
    entries: list[dict[str, Any]],
    *,
    fold_count: int = 5,
    variants_per_family: int = 3,
    seed: int = 0,
) -> list[list[dict[str, Any]]]:
    """Build the exact 150-family, three-of-five PGRT incidence design."""
    if fold_count != 5 or variants_per_family != 3:
        raise ValueError("PGRT incidence design requires five folds and three variants per family")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    direction_families: dict[str, set[str]] = defaultdict(set)
    task_ids: list[str] = []
    for entry in entries:
        task_id = str(entry.get("problem_id", ""))
        direction = str(entry.get("direction", ""))
        family = str(entry.get("family", ""))
        if not task_id or not direction or not family:
            raise ValueError("PGRT entries require problem_id, direction and family")
        task_ids.append(task_id)
        grouped[(direction, family)].append(entry)
        direction_families[direction].add(family)
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("PGRT entries must have unique problem_id values")
    invalid_variants = {
        f"{direction}/{family}": len(items)
        for (direction, family), items in grouped.items()
        if len(items) != variants_per_family
    }
    if invalid_variants:
        raise ValueError(f"each PGRT family must have three variants: {invalid_variants}")
    invalid_directions = {
        direction: len(families)
        for direction, families in direction_families.items()
        if len(families) != 10
    }
    if invalid_directions:
        raise ValueError(f"each PGRT direction must have ten families: {invalid_directions}")

    combinations = list(itertools.combinations(range(fold_count), variants_per_family))
    if len(combinations) != 10:
        raise RuntimeError("unexpected three-of-five incidence combination count")
    folds: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
    for direction in sorted(direction_families):
        families = sorted(
            direction_families[direction],
            key=lambda family: (_stable_number(seed, direction, family, "family"), family),
        )
        ordered_combinations = sorted(
            combinations,
            key=lambda value: (_stable_number(seed, direction, value, "combination"), value),
        )
        for family, fold_indices in zip(families, ordered_combinations):
            variants = sorted(
                grouped[(direction, family)],
                key=lambda item: (
                    int(item.get("variant_rank", 0)),
                    _stable_number(seed, item["problem_id"], "variant"),
                ),
            )
            for entry, fold_index in zip(variants, fold_indices):
                folds[fold_index].append(entry)

    expected_per_fold = len(direction_families) * 6
    if any(len(fold) != expected_per_fold for fold in folds):
        raise RuntimeError("PGRT incidence folds are not exactly balanced")
    assigned = [str(item["problem_id"]) for fold in folds for item in fold]
    if len(assigned) != len(task_ids) or set(assigned) != set(task_ids):
        raise RuntimeError("PGRT incidence folds are not disjoint and exhaustive")
    return folds


def build_probe_fold_manifest(
    problem_root: Path,
    *,
    fold_count: int = 4,
    seed: int | None = None,
    role: str = "adaptive_probe",
    strategy: str = "balanced",
) -> dict[str, Any]:
    problem_root = problem_root.resolve()
    manifest_path = problem_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing problem manifest: {manifest_path}")
    raw = manifest_path.read_bytes()
    source = json.loads(raw)
    entries = source.get("problems")
    if not isinstance(entries, list):
        raise ValueError("manifest problems must be an array")
    actual_seed = int(source.get("seed", 0) if seed is None else seed)
    if strategy == "balanced":
        folds = assign_probe_folds(entries, fold_count, actual_seed)
    elif strategy == "pgrt_incidence":
        folds = assign_pgrt_incidence_folds(
            entries,
            fold_count=fold_count,
            variants_per_family=3,
            seed=actual_seed,
        )
    else:
        raise ValueError(f"unknown probe fold strategy: {strategy}")

    fold_records = []
    for index, fold in enumerate(folds, start=1):
        fold_records.append({
            "fold_id": f"fold_{index:02d}",
            "task_count": len(fold),
            "task_ids": sorted(str(item["problem_id"]) for item in fold),
            "distribution": {
                "directions": dict(sorted(Counter(item.get("direction") for item in fold).items())),
                "families": dict(sorted(Counter(item.get("family") for item in fold).items())),
                "schemas": dict(sorted(Counter(item.get("schema") for item in fold).items())),
                "objectives": dict(sorted(Counter(item.get("objective") for item in fold).items())),
            },
        })

    assigned = [task_id for fold in fold_records for task_id in fold["task_ids"]]
    if len(assigned) != len(set(assigned)) or set(assigned) != {
        str(item["problem_id"]) for item in entries
    }:
        raise RuntimeError("probe folds are not disjoint and exhaustive")
    return {
        "version": "1.0",
        "role": role,
        "strategy": strategy,
        "seed": actual_seed,
        "fold_count": fold_count,
        "task_count": len(entries),
        "source_manifest": "manifest.json",
        "source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "folds": fold_records,
    }


def write_probe_fold_manifest(
    problem_root: Path,
    *,
    output: Path | None = None,
    fold_count: int = 4,
    seed: int | None = None,
    role: str = "adaptive_probe",
    strategy: str = "balanced",
) -> dict[str, Any]:
    manifest = build_probe_fold_manifest(
        problem_root,
        fold_count=fold_count,
        seed=seed,
        role=role,
        strategy=strategy,
    )
    output = output or problem_root / "probe_folds.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
