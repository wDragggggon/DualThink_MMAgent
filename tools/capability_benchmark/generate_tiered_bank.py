#!/usr/bin/env python3
"""Generate a 150-task, three-level capability problem bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from tools.problem_expansion.catalog import validate_catalog
from tools.problem_expansion.generate_problem_bank import (
    all_families,
    build_problem,
    family_combinations,
    stable_seed,
    validate_public_configuration,
)

from .audit_tiered_bank import audit_tiered_bank, write_report
from .difficulty_catalog import (
    CAPABILITY_BANDS,
    DIFFICULTY_LABELS,
    HARD_REQUIREMENTS,
    NORMAL_REQUIREMENT,
    OBJECTIVE_IDS,
    SCHEMA_IDS,
    family_difficulty_map,
)


DEFAULT_OUTPUT = Path("agentic_training/benchmarks/capability_v1")
DEFAULT_TRAINING_ROOT = Path("agentic_training/problems")
DEFAULT_SEED = 20260718


def combination_signature(family: str, item: dict[str, Any]) -> str:
    source = f"{family}|{item['scene'][0]}|{item['schema'][0]}|{item['objective'][0]}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def training_signatures(training_root: Path) -> set[str]:
    path = training_root / "manifest.json"
    if not path.is_file():
        return set()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        entry.get("combination_signature")
        for entry in manifest.get("problems", [])
    }


def training_scenes(training_root: Path) -> dict[str, set[str]]:
    path = training_root / "manifest.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, set[str]] = {}
    for entry in manifest.get("problems", []):
        result.setdefault(entry["family"], set()).add(entry["scene"])
    return result


def choose_combination(
    family: dict[str, Any],
    difficulty: str,
    seed: int,
    forbidden_signatures: set[str],
    forbidden_scenes: set[str],
    desired_schema: str,
    desired_objective: str,
) -> dict[str, Any]:
    combinations = family_combinations(family, seed)
    for rank, combination in enumerate(combinations[4:], start=4):
        if combination["schema"][0] != desired_schema:
            continue
        if combination["objective"][0] != desired_objective:
            continue
        if combination["scene"][0] in forbidden_scenes:
            continue
        if combination_signature(family["family"], combination) in forbidden_signatures:
            continue
        item = dict(family)
        item.update(combination)
        item["variant_rank"] = rank
        item["split"] = "capability"
        return item
    raise ValueError(f"no independent combination found for {family['family']} ({difficulty})")


def balanced_axis_plan(
    families: list[dict[str, Any]],
    family_levels: dict[str, str],
    values: tuple[str, ...],
    seed: int,
    axis_name: str,
) -> dict[str, str]:
    plan: dict[str, str] = {}
    for difficulty in ("easy", "normal", "hard"):
        level_families = [
            family for family in families
            if family_levels[family["family"]] == difficulty
        ]
        assignments = [values[index % len(values)] for index in range(len(level_families))]
        random.Random(stable_seed(seed, difficulty, axis_name)).shuffle(assignments)
        for family, value in zip(level_families, assignments):
            plan[family["family"]] = value
    return plan


def replace_config_values(task_dir: Path, updates: dict[str, Any]) -> None:
    if not updates:
        return
    path = task_dir / "test" / "data" / "config.csv"
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["parameter"] in updates:
            value = updates[row["parameter"]]
            row["value"] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["parameter", "value"])
        writer.writeheader()
        writer.writerows(rows)


def diversify_fixed_configuration(task_dir: Path, problem_id: str, family: str, seed: int) -> None:
    """Make fixed-parameter families independent from the training bank."""
    rng = random.Random(stable_seed(seed, problem_id, family, "public_config"))
    updates: dict[str, Any] = {}
    if family == "markov_stationary":
        matrix = []
        for _ in range(3):
            raw = [rng.uniform(0.15, 0.85) for _ in range(3)]
            total = sum(raw)
            matrix.append([round(value / total, 6) for value in raw])
        # Preserve an exact row sum after decimal rounding.
        for row in matrix:
            row[-1] = round(1.0 - row[0] - row[1], 6)
        updates["transition_matrix"] = matrix
    elif family == "zero_sum_game_2x2":
        updates["payoff_matrix"] = [
            [rng.randint(-5, 8), rng.randint(-5, 8)],
            [rng.randint(-5, 8), rng.randint(-5, 8)],
        ]
    elif family == "two_asset_portfolio":
        variance_a = round(rng.uniform(0.012, 0.035), 6)
        variance_b = round(rng.uniform(0.035, 0.075), 6)
        covariance = round(rng.uniform(0.002, min(variance_a, variance_b) * 0.45), 6)
        updates.update({
            "expected_returns": [round(rng.uniform(0.035, 0.075), 6), round(rng.uniform(0.08, 0.15), 6)],
            "covariance": [[variance_a, covariance], [covariance, variance_b]],
            "risk_aversion": round(rng.uniform(1.2, 3.5), 4),
        })
    replace_config_values(task_dir, updates)


def add_public_burden(task_dir: Path, direction: str, difficulty: str) -> None:
    path = task_dir / "test" / "test.json"
    problem = json.loads(path.read_text(encoding="utf-8"))
    additions: list[str] = []
    if difficulty == "normal":
        additions.append(NORMAL_REQUIREMENT)
    elif difficulty == "hard":
        additions.extend([NORMAL_REQUIREMENT, HARD_REQUIREMENTS[direction]])
    if additions:
        problem["constraints"] = [*problem["constraints"], *additions]
        problem["requirements"] = [*problem["requirements"], *additions]
    path.write_text(json.dumps(problem, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_manifest(root: Path, entries: list[dict[str, Any]], seed: int) -> None:
    difficulty_counts = Counter(entry["difficulty"] for entry in entries)
    manifest = {
        "version": "1.0",
        "generator": "tools/capability_benchmark/generate_tiered_bank.py",
        "seed": seed,
        "problem_count": len(entries),
        "direction_count": len({entry["direction"] for entry in entries}),
        "family_count": len({entry["family"] for entry in entries}),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "difficulty_labels": DIFFICULTY_LABELS,
        "capability_bands": CAPABILITY_BANDS,
        "contains_answers": False,
        "contains_private_verifiers": False,
        "problems": entries,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (root / "problems.jsonl").open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def write_task_catalog(root: Path, entries: list[dict[str, Any]]) -> None:
    lines = [
        "# 150 道分层能力题目录",
        "",
        "本目录按内部难度标签展示题目分布。难度与任务子族信息不会写入模型可见的 `test.json`。",
        "",
    ]
    for difficulty in ("easy", "normal", "hard"):
        lines.extend([
            f"## {DIFFICULTY_LABELS[difficulty]}",
            "",
            "| 题目 | 方向 | 任务子族 | 场景 | 数据结构 |",
            "|---|---|---|---|---|",
        ])
        for entry in entries:
            if entry["difficulty"] != difficulty:
                continue
            lines.append(
                f"| `{entry['problem_id']}` | {entry['direction_name']} | "
                f"{entry['family_label']} | {entry['scene_name']} | {entry['schema_name']} |"
            )
        lines.append("")
    (root / "TASK_CATALOG.md").write_text("\n".join(lines), encoding="utf-8")


def generate(
    output_root: Path,
    *,
    training_root: Path,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    validate_catalog()
    validate_public_configuration()
    family_levels = family_difficulty_map()
    families = all_families()
    catalog_ids = {family["family"] for family in families}
    if set(family_levels) != catalog_ids:
        missing = sorted(catalog_ids - set(family_levels))
        extra = sorted(set(family_levels) - catalog_ids)
        raise ValueError(f"difficulty catalog mismatch; missing={missing}, extra={extra}")
    counts = Counter(family_levels.values())
    if counts != Counter({"easy": 50, "normal": 50, "hard": 50}):
        raise ValueError(f"difficulty catalog is not 50/50/50: {dict(counts)}")

    output_root = output_root.resolve()
    training_root = training_root.resolve()
    staging = output_root.parent / f".{output_root.name}.build-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    forbidden = training_signatures(training_root)
    seen_training_scenes = training_scenes(training_root)
    family_order = {family["family"]: family["global_family_index"] for family in families}
    schema_plan = balanced_axis_plan(families, family_levels, SCHEMA_IDS, seed, "schema")
    objective_plan = balanced_axis_plan(families, family_levels, OBJECTIVE_IDS, seed, "objective")

    try:
        selected = []
        for family in families:
            difficulty = family_levels[family["family"]]
            item = choose_combination(
                family,
                difficulty,
                seed,
                forbidden,
                seen_training_scenes.get(family["family"], set()),
                schema_plan[family["family"]],
                objective_plan[family["family"]],
            )
            item["difficulty"] = difficulty
            selected.append(item)
        selected.sort(key=lambda item: family_order[item["family"]])
        random.Random(stable_seed(seed, "opaque_problem_order")).shuffle(selected)

        entries = []
        for index, item in enumerate(selected, start=1):
            difficulty = item["difficulty"]
            problem_id = f"CAP_{index:04d}"
            task_dir = staging / "tasks" / problem_id
            _, entry = build_problem(task_dir, problem_id, item, seed)
            diversify_fixed_configuration(task_dir, problem_id, item["family"], seed)
            add_public_burden(task_dir, item["direction"], difficulty)
            entry["difficulty"] = difficulty
            entry["difficulty_name"] = DIFFICULTY_LABELS[difficulty]
            entry["capability_target"] = CAPABILITY_BANDS[difficulty]["target"]
            entry["source_training_overlap_allowed"] = False
            entries.append(entry)

        write_manifest(staging, entries, seed)
        write_task_catalog(staging, entries)
        report = audit_tiered_bank(staging, training_root=training_root)
        write_report(staging, report)
        if report["status"] != "passed":
            raise RuntimeError(f"tiered bank failed audit: {staging / 'AUDIT.md'}")
        if output_root.exists():
            if not overwrite:
                raise FileExistsError(f"output exists; pass --overwrite: {output_root}")
            shutil.rmtree(output_root)
        staging.rename(output_root)
        return report
    except Exception:
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = generate(
        args.output_root,
        training_root=args.training_root,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": report["status"],
        "output_root": str(args.output_root.resolve()),
        "problem_count": report["problem_count"],
        "difficulty_counts": report["difficulty_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
