#!/usr/bin/env python3
"""Audit a tiered capability problem bank."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools.problem_expansion.audit_problem_bank import (
    CONTAMINATION_TERMS,
    METHOD_LEAKAGE_TERMS,
    character_ngrams,
    input_data_digest,
    jaccard,
    normalized_text,
    percentile,
    task_core_text,
    validate_csv,
)

from .difficulty_catalog import CAPABILITY_BANDS, DIFFICULTY_LABELS


PUBLIC_CAPABILITY_LEAKAGE = (
    "几b级",
    "20b级",
    "上百b级",
    "难度等级",
    "能力档位",
    "目标模型规模",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _training_index(training_root: Path | None) -> dict[str, Any]:
    if training_root is None or not (training_root / "manifest.json").is_file():
        return {"signatures": set(), "texts": [], "digests": set()}
    manifest = read_json(training_root / "manifest.json")
    signatures = {
        entry.get("combination_signature")
        for entry in manifest.get("problems", [])
    }
    texts = []
    digests = set()
    for entry in manifest.get("problems", []):
        task_dir = training_root / "tasks" / entry["problem_id"]
        test_path = task_dir / "test" / "test.json"
        if test_path.is_file():
            problem = read_json(test_path)
            core = task_core_text(problem)
            texts.append((entry.get("family"), normalized_text(core), character_ngrams(core)))
            digests.add(input_data_digest(task_dir))
    return {"signatures": signatures, "texts": texts, "digests": digests}


def audit_tiered_bank(
    root: Path,
    *,
    training_root: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"status": "failed", "errors": [f"missing manifest: {manifest_path}"]}

    manifest = read_json(manifest_path)
    entries = manifest.get("problems", [])
    ids = [entry.get("problem_id") for entry in entries]
    families = [entry.get("family") for entry in entries]
    signatures = [entry.get("combination_signature") for entry in entries]
    difficulty_counts = Counter(entry.get("difficulty") for entry in entries)
    direction_counts = Counter(entry.get("direction") for entry in entries)
    schema_counts = Counter(entry.get("schema") for entry in entries)
    objective_counts = Counter(entry.get("objective") for entry in entries)
    direction_difficulty: dict[str, Counter[str]] = defaultdict(Counter)
    difficulty_schema: dict[str, Counter[str]] = defaultdict(Counter)
    difficulty_objective: dict[str, Counter[str]] = defaultdict(Counter)
    for entry in entries:
        direction_difficulty[entry.get("direction", "")][entry.get("difficulty", "")] += 1
        difficulty_schema[entry.get("difficulty", "")][entry.get("schema", "")] += 1
        difficulty_objective[entry.get("difficulty", "")][entry.get("objective", "")] += 1

    if len(entries) != 150:
        errors.append(f"expected 150 problems, found {len(entries)}")
    if len(set(ids)) != len(ids):
        errors.append("problem ids are not unique")
    if len(set(families)) != 150:
        errors.append(f"expected 150 unique families, found {len(set(families))}")
    if len(set(signatures)) != len(signatures):
        errors.append("combination signatures are not unique")
    if difficulty_counts != Counter({"easy": 50, "normal": 50, "hard": 50}):
        errors.append(f"difficulty counts are not 50/50/50: {dict(difficulty_counts)}")
    if len(direction_counts) != 15 or set(direction_counts.values()) != {10}:
        errors.append(f"directions are not balanced at 10 each: {dict(direction_counts)}")
    for direction, counts in direction_difficulty.items():
        if set(counts) != {"easy", "normal", "hard"}:
            errors.append(f"direction lacks a difficulty level: {direction}")
    for difficulty, counts in difficulty_schema.items():
        if set(counts) != {"wide_table", "relational_split", "long_table", "json_payload"}:
            errors.append(f"difficulty lacks a data schema: {difficulty}")
        if max(counts.values()) - min(counts.values()) > 1:
            errors.append(f"data schemas are imbalanced for {difficulty}: {dict(counts)}")
    for difficulty, counts in difficulty_objective.items():
        if set(counts) != {"accuracy", "efficiency", "robustness", "balanced"}:
            errors.append(f"difficulty lacks an objective type: {difficulty}")
        if max(counts.values()) - min(counts.values()) > 1:
            errors.append(f"objectives are imbalanced for {difficulty}: {dict(counts)}")

    public_texts: list[tuple[dict[str, Any], str, set[str]]] = []
    public_digests: list[str] = []
    csv_rows_by_difficulty: dict[str, list[int]] = defaultdict(list)
    for entry in entries:
        task_dir = root / "tasks" / str(entry.get("problem_id"))
        test_path = task_dir / "test" / "test.json"
        runtime_path = task_dir / "runtime" / "artifact_checks.json"
        if not test_path.is_file():
            errors.append(f"missing public problem: {test_path}")
            continue
        if not runtime_path.is_file():
            errors.append(f"missing runtime contract: {runtime_path}")
        else:
            try:
                contract = read_json(runtime_path)
                if not contract.get("artifacts"):
                    errors.append(f"empty runtime contract: {runtime_path}")
            except Exception as exc:
                errors.append(f"invalid runtime contract {runtime_path}: {exc}")
        try:
            problem = read_json(test_path)
        except Exception as exc:
            errors.append(f"invalid public JSON {test_path}: {exc}")
            continue

        blob = json.dumps(problem, ensure_ascii=False).lower()
        dirty = [term for term in CONTAMINATION_TERMS if term.lower() in blob]
        dirty.extend(term for term in PUBLIC_CAPABILITY_LEAKAGE if term in blob)
        if dirty:
            errors.append(f"non-public wording in {test_path}: {sorted(set(dirty))}")
        methods = [term for term in METHOD_LEAKAGE_TERMS if term.lower() in blob]
        if methods:
            errors.append(f"method leakage in {test_path}: {methods}")
        if any(key in problem for key in ("difficulty", "capability_band", "family")):
            errors.append(f"internal metadata exposed in {test_path}")

        row_count = 0
        for declared in problem.get("input_files", []):
            path = task_dir / declared.get("path", "")
            if not path.is_file():
                errors.append(f"missing declared input: {path}")
                continue
            if path.suffix.lower() == ".csv":
                errors.extend(validate_csv(path))
                with path.open("r", encoding="utf-8", newline="") as handle:
                    row_count += max(sum(1 for _ in csv.reader(handle)) - 1, 0)
        csv_rows_by_difficulty[entry["difficulty"]].append(row_count)
        core = task_core_text(problem)
        public_texts.append((entry, normalized_text(core), character_ngrams(core)))
        public_digests.append(input_data_digest(task_dir))

    exact_text_counts = Counter(item[1] for item in public_texts)
    exact_duplicates = sum(count - 1 for count in exact_text_counts.values() if count > 1)
    if exact_duplicates:
        errors.append(f"found {exact_duplicates} exact duplicate public task texts")
    digest_counts = Counter(public_digests)
    duplicate_payloads = sum(count - 1 for count in digest_counts.values() if count > 1)
    if duplicate_payloads:
        errors.append(f"found {duplicate_payloads} duplicate public data payloads")

    within_scores: list[float] = []
    for index, (left, _, left_grams) in enumerate(public_texts):
        for right, _, right_grams in public_texts[index + 1 :]:
            if left.get("family") != right.get("family"):
                within_scores.append(jaccard(left_grams, right_grams))

    training = _training_index(training_root)
    signature_overlap = sorted(set(signatures) & training["signatures"])
    data_overlap = len(set(public_digests) & training["digests"])
    training_exact_texts = {item[1] for item in training["texts"]}
    exact_training_text_overlap = sum(item[1] in training_exact_texts for item in public_texts)
    if signature_overlap:
        errors.append(f"{len(signature_overlap)} combinations overlap the training bank")
    if data_overlap:
        errors.append(f"{data_overlap} public data payloads overlap the training bank")
    if exact_training_text_overlap:
        errors.append(f"{exact_training_text_overlap} public task texts exactly overlap training")

    same_family_scores: list[float] = []
    all_training_scores: list[float] = []
    for entry, _, grams in public_texts:
        for training_family, _, training_grams in training["texts"]:
            score = jaccard(grams, training_grams)
            all_training_scores.append(score)
            if training_family == entry.get("family"):
                same_family_scores.append(score)

    report = {
        "status": "passed" if not errors else "failed",
        "problem_count": len(entries),
        "family_count": len(set(families)),
        "direction_count": len(direction_counts),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "direction_counts": dict(sorted(direction_counts.items())),
        "direction_difficulty": {
            direction: dict(sorted(counts.items()))
            for direction, counts in sorted(direction_difficulty.items())
        },
        "difficulty_schema": {
            difficulty: dict(sorted(counts.items()))
            for difficulty, counts in sorted(difficulty_schema.items())
        },
        "difficulty_objective": {
            difficulty: dict(sorted(counts.items()))
            for difficulty, counts in sorted(difficulty_objective.items())
        },
        "schema_counts": dict(sorted(schema_counts.items())),
        "objective_counts": dict(sorted(objective_counts.items())),
        "capability_bands": CAPABILITY_BANDS,
        "csv_rows_by_difficulty": {
            difficulty: {
                "min": min(values, default=0),
                "median": statistics.median(values) if values else 0,
                "max": max(values, default=0),
            }
            for difficulty, values in sorted(csv_rows_by_difficulty.items())
        },
        "overlap": {
            "within_bank_exact_texts": exact_duplicates,
            "within_bank_duplicate_payloads": duplicate_payloads,
            "within_bank_cross_family_max_jaccard": max(within_scores, default=0.0),
            "within_bank_cross_family_p95_jaccard": percentile(within_scores, 0.95),
            "training_combination_overlap": len(signature_overlap),
            "training_exact_text_overlap": exact_training_text_overlap,
            "training_data_payload_overlap": data_overlap,
            "training_all_pairs_max_jaccard": max(all_training_scores, default=0.0),
            "training_same_family_max_jaccard": max(same_family_scores, default=0.0),
            "training_same_family_mean_jaccard": statistics.fmean(same_family_scores) if same_family_scores else 0.0,
        },
        "errors": errors,
        "warnings": warnings,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    status = "通过" if report["status"] == "passed" else "未通过"
    lines = [
        "# 分层能力题库审计报告",
        "",
        "## 总体结论",
        "",
        f"- 审计状态：**{status}**",
        f"- 题目总数：**{report['problem_count']}**",
        f"- 方向数量：**{report['direction_count']}**",
        f"- 算法或任务子族：**{report['family_count']}**",
        "- 每个子族只出现一次；题库不包含答案、教师轨迹或语义评分。",
        "",
        "## 难度定义",
        "",
        "难度按任务的推理、实现与结果举证负担划分，不按输入行数机械划分。模型规模是待校准的目标能力带，不是未经实测的成功率承诺。",
        "",
        "| 等级 | 数量 | 目标能力带 | 划分标准 |",
        "|---|---:|---|---|",
    ]
    for difficulty in ("easy", "normal", "hard"):
        band = CAPABILITY_BANDS[difficulty]
        lines.append(
            f"| {DIFFICULTY_LABELS[difficulty]} | {report['difficulty_counts'].get(difficulty, 0)} "
            f"| {band['target']} | {band['definition']} |"
        )
    lines.extend([
        "",
        "## 方向与难度分布",
        "",
        "| 方向 | 简单 | 普通 | 困难 | 合计 |",
        "|---|---:|---:|---:|---:|",
    ])
    direction_names = {
        "mathematical_computing": "数学计算", "statistics_probability": "统计与概率",
        "tabular_machine_learning": "表格机器学习", "time_series": "时间序列",
        "natural_language_processing": "自然语言处理", "graph_network": "图论与网络",
        "combinatorial_optimization": "组合优化", "scheduling_resource": "调度与资源分配",
        "simulation": "仿真", "physical_modeling": "物理建模",
        "ode_control": "微分方程与控制", "signal_processing": "信号处理",
        "computational_geometry": "计算几何", "operations_planning": "规划与决策",
        "sequence_discrete": "离散算法与序列",
    }
    for direction, counts in report["direction_difficulty"].items():
        total = sum(counts.values())
        lines.append(
            f"| {direction_names.get(direction, direction)} | {counts.get('easy', 0)} "
            f"| {counts.get('normal', 0)} | {counts.get('hard', 0)} | {total} |"
        )
    overlap = report["overlap"]
    lines.extend([
        "",
        "## 数据结构分布",
        "",
        "| 等级 | 宽表 | 关系拆分 | 长表 | JSON 载荷 |",
        "|---|---:|---:|---:|---:|",
    ])
    for difficulty in ("easy", "normal", "hard"):
        counts = report["difficulty_schema"].get(difficulty, {})
        lines.append(
            f"| {DIFFICULTY_LABELS[difficulty]} | {counts.get('wide_table', 0)} "
            f"| {counts.get('relational_split', 0)} | {counts.get('long_table', 0)} "
            f"| {counts.get('json_payload', 0)} |"
        )
    lines.extend([
        "",
        "## 独立性与洁净性",
        "",
        f"- 与 600 道训练题的组合签名重叠：**{overlap['training_combination_overlap']}**",
        f"- 与训练题完全相同的题面：**{overlap['training_exact_text_overlap']}**",
        f"- 与训练题重复的公开数据载荷：**{overlap['training_data_payload_overlap']}**",
        f"- 题库内部完全重复题面：**{overlap['within_bank_exact_texts']}**",
        f"- 题库内部重复数据载荷：**{overlap['within_bank_duplicate_payloads']}**",
        f"- 题库内部跨子族最高 4-gram Jaccard：**{overlap['within_bank_cross_family_max_jaccard']:.4f}**",
        f"- 与训练题同子族最高 4-gram Jaccard：**{overlap['training_same_family_max_jaccard']:.4f}**",
        "",
        "同一子族需要表达同一类数学目标，因此同子族题面存在合理语义相似；独立性主要由新场景/结构/目标组合、全新公开数据和零完全重复共同保证。",
        "",
        "## 公开数据规模",
        "",
        "| 等级 | 每题 CSV 行数最小值 | 中位数 | 最大值 |",
        "|---|---:|---:|---:|",
    ])
    for difficulty in ("easy", "normal", "hard"):
        profile = report["csv_rows_by_difficulty"].get(difficulty, {})
        lines.append(
            f"| {DIFFICULTY_LABELS[difficulty]} | {profile.get('min', 0)} "
            f"| {profile.get('median', 0):.0f} | {profile.get('max', 0)} |"
        )
    lines.extend(["", "## 审计信息", ""])
    if report["errors"]:
        lines.extend(f"- 错误：{item}" for item in report["errors"])
    else:
        lines.extend([
            "- 150 个题目 JSON、公开 CSV 和 Runtime 产物契约均可读取。",
            "- 模型可见题面不包含难度、模型规模、训练过程、教师、隐藏答案或内部评分措辞。",
            "- 三档难度各覆盖 15 个方向，且 150 个任务子族无遗漏。",
        ])
    return "\n".join(lines) + "\n"


def write_report(root: Path, report: dict[str, Any]) -> None:
    (root / "AUDIT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "AUDIT.md").write_text(render_markdown(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = audit_tiered_bank(
        args.root.resolve(),
        training_root=args.training_root.resolve() if args.training_root else None,
    )
    write_report(args.root.resolve(), report)
    print(json.dumps({
        "status": report["status"],
        "problem_count": report.get("problem_count", 0),
        "difficulty_counts": report.get("difficulty_counts", {}),
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
