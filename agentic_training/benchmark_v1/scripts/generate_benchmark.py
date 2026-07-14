#!/usr/bin/env python3
"""Generate an isolated 90-task benchmark from independently seeded task families."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"
SFT2_SCRIPTS = ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

import generate_problem_bank as source  # noqa: E402


EASY = [
    "polynomial_evaluation", "linear_system_solving", "projectile_motion", "heat_conduction",
    "dc_circuit_analysis", "signal_moving_average", "outlier_zscore", "nearest_centroid_clustering",
    "pca_variance", "text_topic_classification", "sentiment_lexicon", "keyword_frequency",
    "document_similarity", "text_deduplication", "sequence_pattern_detection", "nonlinear_scalar_optimization",
    "coin_change_dynamic_programming", "queueing_mm1", "probability_expectation", "sir_reproduction_number",
    "logistic_population", "cycle_graph_coloring", "maximum_flow_small", "minimum_spanning_tree",
    "markov_stationary", "bayes_diagnostic", "numerical_integration", "bisection_root",
    "finite_difference_derivative", "linear_program_vertex",
]

NORMAL = [
    "tabular_regression", "binary_classification", "multiclass_classification", "time_series_forecasting",
    "knapsack_selection", "assignment_matching", "transportation_flow", "shortest_path_network",
    "jobshop_scheduling", "workforce_scheduling", "production_planning", "outlier_zscore",
    "nearest_centroid_clustering", "pca_variance", "text_topic_classification", "keyword_frequency",
    "document_similarity", "text_deduplication", "sequence_pattern_detection", "linear_program_vertex",
    "coin_change_dynamic_programming", "maximum_flow_small", "minimum_spanning_tree", "set_cover_small",
    "bin_packing_ffd", "two_asset_portfolio", "markov_stationary", "numerical_integration",
    "linear_system_solving", "dc_circuit_analysis",
]

HARD_BASE = [
    "forecast_inventory", "facility_location", "vehicle_routing", "jobshop_scheduling",
    "workforce_scheduling", "production_planning", "robust_scenario_optimization",
    "time_series_forecasting", "tabular_regression", "binary_classification",
    "multiclass_classification", "knapsack_selection", "assignment_matching",
    "transportation_flow", "shortest_path_network",
]

LEVEL_META = {
    "easy": {"expected_turns": [4, 8], "description": "单一标准算法或直接计算，约束耦合较弱。"},
    "normal": {"expected_turns": [6, 12], "description": "需要算法选择、验证或处理中等复杂数据与约束。"},
    "hard": {"expected_turns": [8, 18], "description": "多阶段、组合搜索或多约束耦合，需要严格自检。"},
}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def public_hash(test_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(test_dir.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(test_dir)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=BENCH_ROOT / "data")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output_root.exists() and args.force:
        shutil.rmtree(args.output_root)
    public_root = args.output_root / "public/tasks"
    private_root = args.output_root / "private/tasks"
    public_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    generators = dict(source.GENERATORS)

    specifications: list[tuple[str, str, int]] = []
    specifications.extend(("easy", family, 3) for family in EASY)
    specifications.extend(("normal", family, 11) for family in NORMAL)
    specifications.extend(("hard", family, 14) for family in HARD_BASE)
    specifications.extend(("hard", family, 19) for family in HARD_BASE)

    counters = {"easy": 0, "normal": 0, "hard": 0}
    manifest, problems, verifier_refs = [], [], []
    for global_index, (level, family, variant) in enumerate(specifications, 1):
        counters[level] += 1
        task_id = f"BENCH_{level[0].upper()}_{counters[level]:03d}"
        staging = args.output_root / ".staging" / task_id
        if staging.exists():
            shutil.rmtree(staging)
        rng = random.Random(args.seed + global_index * 1009 + variant * 97)
        problem, verifier = generators[family](staging, task_id, variant, rng)
        write_json(staging / "test/test.json", problem)
        verifier_record = {"task_id": task_id, "family": family, "difficulty": level, "verifier": verifier}
        write_json(staging / "verifier/verifier.json", verifier_record)

        public_task = public_root / task_id
        private_task = private_root / task_id
        shutil.copytree(staging / "test", public_task / "test")
        shutil.copytree(staging / "verifier", private_task / "verifier")
        digest = public_hash(public_task / "test")
        row = {
            "task_id": task_id,
            "difficulty": level,
            "family": family,
            "family_name": source.FAMILY_NAMES[family],
            "variant": variant,
            "expected_turns": LEVEL_META[level]["expected_turns"],
            "public_hash": digest,
            "public_path": f"public/tasks/{task_id}",
            "private_path": f"private/tasks/{task_id}",
        }
        manifest.append(row)
        problems.append({**problem, "task_family": family})
        verifier_refs.append(verifier_record)
        shutil.rmtree(staging)

    staging_root = args.output_root / ".staging"
    if staging_root.exists():
        staging_root.rmdir()
    write_json(args.output_root / "MANIFEST.json", {
        "version": "1.0",
        "seed": args.seed,
        "task_count": len(manifest),
        "difficulty_counts": {level: sum(row["difficulty"] == level for row in manifest) for level in LEVEL_META},
        "difficulty_standard": LEVEL_META,
        "tasks": manifest,
    })
    write_jsonl(args.output_root / "public/problems.jsonl", problems)
    write_jsonl(args.output_root / "private/verifier_refs.jsonl", verifier_refs)
    print(json.dumps({"tasks": len(manifest), "levels": counters, "output": str(args.output_root)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

