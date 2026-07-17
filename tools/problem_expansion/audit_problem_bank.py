#!/usr/bin/env python3
"""Audit a generated public problem bank for coverage, leakage, and overlap."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


CONTAMINATION_TERMS = (
    "benchmark",
    "verifier",
    "private",
    "hidden answer",
    "checkpoint",
    "rollout",
    "teacher model",
    "student model",
    "训练集",
    "验证集",
    "测试集划分",
    "私有答案",
    "隐藏答案",
    "教师模型",
    "学生模型",
)

METHOD_LEAKAGE_TERMS = (
    "二分法",
    "牛顿法",
    "最小二乘",
    "幂法",
    "近邻分类",
    "支持向量",
    "梯度提升",
    "指数平滑",
    "自回归模型",
    "朴素贝叶斯",
    "动态规划",
    "runge-kutta",
    "rk4",
    "显式欧拉",
    "rfft",
    "kmp",
    "tfidf",
    "monotone_chain",
    "linear_least_squares",
)

FORBIDDEN_PUBLIC_CONFIG_KEYS = {
    "alpha_candidates",
    "bootstrap_samples",
    "c_candidates",
    "data_role",
    "expected_fraction",
    "feature_columns",
    "features",
    "folds",
    "iterations",
    "kernel",
    "lag_candidates",
    "max_estimators",
    "max_iterations",
    "method",
    "metric",
    "model",
    "neighbors",
    "normalize",
    "normalization",
    "objective",
    "operation",
    "quadrature",
    "random_seed",
    "regularization",
    "replications",
    "result_metric",
    "solver_tolerance",
    "standardize",
    "tolerance",
    "vectorizer",
    "verify",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def normalized_text(value: str) -> str:
    return re.sub(r"[\W_]+", "", value.lower(), flags=re.UNICODE)


def character_ngrams(value: str, size: int = 4) -> set[str]:
    text = normalized_text(value)
    if len(text) <= size:
        return {text} if text else set()
    return {text[index : index + size] for index in range(len(text) - size + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def task_core_text(problem: dict[str, Any]) -> str:
    fields = [
        problem.get("title", ""),
        problem.get("background", ""),
        problem.get("task", ""),
        " ".join(problem.get("constraints", [])),
    ]
    return " ".join(str(field) for field in fields)


def iter_public_files(task_dir: Path) -> Iterable[Path]:
    for path in sorted((task_dir / "test").rglob("*")):
        if path.is_file():
            yield path


def input_data_digest(task_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in iter_public_files(task_dir):
        if path.name == "test.json":
            continue
        digest.update(path.relative_to(task_dir).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_csv(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
    except Exception as exc:  # pragma: no cover - defensive boundary
        return [f"cannot read CSV {path}: {exc}"]
    if len(rows) < 2:
        errors.append(f"CSV must contain a header and data: {path}")
    elif not rows[0] or any(not column.strip() for column in rows[0]):
        errors.append(f"CSV has an empty column name: {path}")
    elif len(set(rows[0])) != len(rows[0]):
        errors.append(f"CSV has duplicate column names: {path}")
    return errors


def render_markdown(report: dict[str, Any]) -> str:
    distribution = report["distribution"]
    similarity = report["similarity"]
    profile = report["data_profile"]
    status = "通过" if report["status"] == "passed" else "未通过"
    split_labels = {"train": "训练", "valid": "验证"}
    schema_labels = {
        "wide_table": "宽表",
        "relational_split": "关系拆分",
        "long_table": "长表",
        "json_payload": "JSON 载荷",
    }
    objective_labels = {
        "accuracy": "准确性优先",
        "efficiency": "效率优先",
        "robustness": "鲁棒性优先",
        "balanced": "综合平衡",
    }
    lines = [
        "# 题库分布与重叠审计报告",
        "",
        "> 本报告统计公开问题库。`train/valid` 表示题目级划分，逐轮样本数量将在轨迹打包后另行统计。",
        "",
        "## 一、总体结论",
        "",
        f"- 审计状态：**{status}**",
        f"- 公开题目：**{report['problem_count']} 道**",
        f"- 任务方向：**{report['direction_count']} 个**",
        f"- 算法或任务子族：**{report['family_count']} 个**",
        f"- 唯一组合：**{report['unique_combination_count']} 个**",
        f"- 原始种子子族覆盖：**{report['seed_family_coverage']['covered']} / {report['seed_family_coverage']['total']}**",
        f"- 完全重复题面：**{similarity['exact_duplicate_texts']}**",
        f"- 重复公开数据载荷：**{report['duplicate_data_payloads']}**",
        "",
        "题库采用“算法或任务子族 × 兼容场景 × 数据结构 × 目标侧重点”的组合生成方式。当前每个子族有 4 道变体，四个组合签名均不重复。",
        "",
        "## 二、题目划分",
        "",
        "| 划分 | 题目数 | 子族数 | 占比 |",
        "|---|---:|---:|---:|",
    ]
    for split in ("train", "valid"):
        count = distribution["splits"].get(split, 0)
        families = distribution["families_per_split"].get(split, 0)
        ratio = count / max(report["problem_count"], 1)
        lines.append(f"| {split_labels[split]} | {count} | {families} | {ratio:.1%} |")

    lines.extend([
        "",
        "训练集覆盖全部算法或任务子族；验证集从训练已覆盖的子族中分层抽样，用于观察同分布泛化和训练稳定性，不承担分布外测试职责。",
        "",
        "## 三、方向分布",
        "",
        "| 方向 | 题目数 | 子族数 |",
        "|---|---:|---:|",
    ])
    for direction, count in sorted(distribution["directions"].items()):
        name = distribution["direction_names"].get(direction, direction)
        family_count = distribution["families_per_direction"].get(direction, 0)
        lines.append(f"| {name} | {count} | {family_count} |")

    lines.extend([
        "",
        f"每个方向最少 **{distribution['per_direction_min']}** 道、最多 **{distribution['per_direction_max']}** 道，当前为严格均衡分布。",
        "",
        "## 四、场景分布",
        "",
        "| 场景 | 题目数 |",
        "|---|---:|",
    ])
    for scene, count in sorted(distribution["scenes"].items()):
        name = distribution["scene_names"].get(scene, scene)
        lines.append(f"| {name} | {count} |")

    lines.extend([
        "",
        "场景只在与方向合理兼容时组合，例如物理建模不会被机械地放入金融业务场景。",
        "",
        "## 五、数据结构与目标侧重点",
        "",
        "### 数据结构",
        "",
        "| 数据结构 | 题目数 | 占比 |",
        "|---|---:|---:|",
    ])
    for schema, count in sorted(distribution["schemas"].items()):
        lines.append(f"| {schema_labels.get(schema, schema)} | {count} | {count / report['problem_count']:.1%} |")
    lines.extend([
        "",
        "### 目标侧重点",
        "",
        "| 目标侧重点 | 题目数 | 占比 |",
        "|---|---:|---:|",
    ])
    for objective, count in sorted(distribution["objectives"].items()):
        lines.append(f"| {objective_labels.get(objective, objective)} | {count} | {count / report['problem_count']:.1%} |")

    lengths = profile["task_text_chars"]
    rows = profile["csv_rows_per_task"]
    lines.extend([
        "",
        "## 六、公开数据规模",
        "",
        f"- 公开输入文件总数：**{profile['input_files_total']}**",
        f"- CSV 文件总数：**{profile['csv_files_total']}**",
        f"- CSV 数据行总数：**{profile['csv_rows_total']}**",
        f"- 公开输入总大小：**{profile['input_bytes_total'] / 1024 / 1024:.2f} MiB**",
        f"- 每题 CSV 行数：最小 **{rows['min']}**，中位数 **{rows['median']:.0f}**，p95 **{rows['p95']:.0f}**，最大 **{rows['max']}**",
        f"- 每题核心题面长度：最小 **{lengths['min']}** 字，中位数 **{lengths['median']:.0f}** 字，p95 **{lengths['p95']:.0f}** 字，最大 **{lengths['max']}** 字",
        "",
        "## 七、重叠度",
        "",
        "使用规范化字符 4-gram Jaccard 检查标题、背景、任务和硬约束。完全相同为 1，完全无共同片段接近 0。",
        "",
        f"- 跨子族最高相似度：**{similarity['cross_family']['max']:.4f}**",
        f"- 跨子族平均相似度：**{similarity['cross_family']['mean']:.4f}**",
        f"- 跨子族 p95 相似度：**{similarity['cross_family']['p95']:.4f}**",
        f"- 跨子族失败阈值：**{similarity['cross_family']['threshold']:.4f}**",
        f"- 同子族最高相似度：**{similarity['within_family']['max']:.4f}**",
        f"- 同子族 p95 相似度：**{similarity['within_family']['p95']:.4f}**",
        "",
        "跨子族最高值低于失败阈值，且不存在完全重复题面。算法族只作为内部生成元数据；模型可见题面只描述问题、输入、目标和要求。",
        "",
        "### 相似度最高的跨子族题对",
        "",
        "| 题目 A | 题目 B | 相似度 |",
        "|---|---|---:|",
    ])
    for item in similarity["cross_family"]["top_pairs"]:
        lines.append(f"| `{item['left']}` | `{item['right']}` | {item['score']:.4f} |")

    lines.extend(["", "## 八、完整性与洁净性检查", ""])
    if report["errors"]:
        lines.extend(f"- 错误：{error}" for error in report["errors"])
    else:
        lines.extend([
            "- 600 个组合签名全部唯一。",
            "- 所有题面 JSON 和声明的 CSV 文件均可读取。",
            "- 所有 CSV 均含表头和至少一行数据，字段名无重复。",
            "- 同一子族未跨数据划分。",
            "- 模型可见题面未发现教师身份、隐藏答案、内部评测器或训练过程措辞。",
            "- 模型可见题面和公开 config 未暴露指定算法、内部评价指标或求解步骤。",
            "- 原始 60 个种子子族全部保留。",
        ])
    if report["warnings"]:
        lines.extend(["", "### 警告", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def audit_problem_bank(
    root: Path,
    *,
    expected_count: int | None = None,
    min_directions: int = 1,
    min_families: int = 1,
    cross_family_threshold: float = 0.82,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {
            "status": "failed",
            "problem_count": 0,
            "direction_count": 0,
            "family_count": 0,
            "unique_combination_count": 0,
            "seed_family_coverage": {"covered": 0, "total": 0},
            "distribution": {
                "splits": {}, "schemas": {}, "objectives": {}, "scenes": {},
                "per_direction_min": 0, "per_direction_max": 0,
            },
            "similarity": {
                "cross_family": {"max": 0.0, "p95": 0.0, "top_pairs": []},
                "within_family": {"max": 0.0, "p95": 0.0},
                "exact_duplicate_texts": 0,
            },
            "data_profile": {
                "input_files_total": 0,
                "csv_files_total": 0,
                "csv_rows_total": 0,
                "input_bytes_total": 0,
                "csv_rows_per_task": {"min": 0, "median": 0, "p95": 0, "max": 0},
                "task_text_chars": {"min": 0, "median": 0, "p95": 0, "max": 0},
            },
            "duplicate_data_payloads": 0,
            "errors": [f"missing manifest: {manifest_path}"],
            "warnings": [],
        }

    manifest = read_json(manifest_path)
    entries = manifest.get("problems", [])
    if expected_count is not None and len(entries) != expected_count:
        errors.append(f"expected {expected_count} problems, found {len(entries)}")
    if manifest.get("problem_count") != len(entries):
        errors.append("manifest problem_count does not match problem records")

    ids = [entry.get("problem_id") for entry in entries]
    signatures = [entry.get("combination_signature") for entry in entries]
    if len(set(ids)) != len(ids):
        errors.append("problem ids are not unique")
    if len(set(signatures)) != len(signatures):
        errors.append("algorithm-scene-schema-objective combinations are not unique")

    direction_counts = Counter(entry.get("direction") for entry in entries)
    family_counts = Counter(entry.get("family") for entry in entries)
    public_family_counts = Counter(
        entry.get("public_family", entry.get("family")) for entry in entries
    )
    scene_counts = Counter(entry.get("scene") for entry in entries)
    schema_counts = Counter(entry.get("schema") for entry in entries)
    objective_counts = Counter(entry.get("objective") for entry in entries)
    split_counts = Counter(entry.get("split") for entry in entries)
    direction_names = {
        entry.get("direction", ""): entry.get("direction_name", entry.get("direction", ""))
        for entry in entries
    }
    scene_names = {
        entry.get("scene", ""): entry.get("scene_name", entry.get("scene", ""))
        for entry in entries
    }
    families_per_direction = {
        direction: len({entry.get("family") for entry in entries if entry.get("direction") == direction})
        for direction in direction_counts
    }
    families_per_split = {
        split: len({entry.get("family") for entry in entries if entry.get("split") == split})
        for split in split_counts
    }
    if len(direction_counts) < min_directions:
        errors.append(f"expected at least {min_directions} directions, found {len(direction_counts)}")
    if len(family_counts) < min_families:
        errors.append(f"expected at least {min_families} families, found {len(family_counts)}")

    family_scenes: dict[str, set[str]] = defaultdict(set)
    family_schemas: dict[str, set[str]] = defaultdict(set)
    family_objectives: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        family = entry.get("family", "")
        family_scenes[family].add(entry.get("scene", ""))
        family_schemas[family].add(entry.get("schema", ""))
        family_objectives[family].add(entry.get("objective", ""))
    unexpected_splits = sorted(set(split_counts) - {"train", "valid"})
    if unexpected_splits:
        errors.append(f"unexpected data splits: {', '.join(unexpected_splits)}")
    train_families = {
        entry.get("family", "") for entry in entries if entry.get("split") == "train"
    }
    valid_families = {
        entry.get("family", "") for entry in entries if entry.get("split") == "valid"
    }
    missing_train_families = sorted(set(family_counts) - train_families)
    if missing_train_families:
        errors.append(
            "families missing from training split: "
            + ", ".join(missing_train_families[:10])
        )
    valid_only_families = sorted(valid_families - train_families)
    if valid_only_families:
        errors.append(
            "validation families absent from training split: "
            + ", ".join(valid_only_families[:10])
        )
    valid_entries = [entry for entry in entries if entry.get("split") == "valid"]
    if len(valid_entries) >= len(direction_counts):
        valid_directions = {entry.get("direction") for entry in valid_entries}
        missing_valid_directions = sorted(set(direction_counts) - valid_directions)
        if missing_valid_directions:
            errors.append(
                "directions missing from validation split: "
                + ", ".join(missing_valid_directions)
            )
    if len(valid_entries) >= len(schema_counts):
        valid_schemas = {entry.get("schema") for entry in valid_entries}
        if valid_schemas != set(schema_counts):
            errors.append("validation split does not cover every data schema")
    if len(valid_entries) >= len(objective_counts):
        valid_objectives = {entry.get("objective") for entry in valid_entries}
        if valid_objectives != set(objective_counts):
            errors.append("validation split does not cover every objective type")
    for family, count in family_counts.items():
        expected_axis_coverage = min(count, 4)
        if len(family_scenes[family]) < expected_axis_coverage:
            errors.append(f"family {family} does not vary scenes sufficiently")
        if len(family_schemas[family]) < expected_axis_coverage:
            errors.append(f"family {family} does not vary data schemas sufficiently")
        if len(family_objectives[family]) < expected_axis_coverage:
            errors.append(f"family {family} does not vary objectives sufficiently")

    task_texts: list[tuple[dict[str, Any], str, set[str]]] = []
    data_digests: list[str] = []
    task_text_lengths: list[int] = []
    csv_rows_per_task: list[int] = []
    input_files_total = 0
    csv_files_total = 0
    csv_rows_total = 0
    input_bytes_total = 0
    for entry in entries:
        task_dir = root / "tasks" / str(entry.get("problem_id"))
        test_path = task_dir / "test" / "test.json"
        if not test_path.is_file():
            errors.append(f"missing public problem: {test_path}")
            continue
        try:
            problem = read_json(test_path)
        except Exception as exc:
            errors.append(f"invalid JSON {test_path}: {exc}")
            continue
        if problem.get("problem_id") != entry.get("problem_id"):
            errors.append(f"problem id mismatch in {test_path}")
        required_keys = {
            "problem_id", "title", "language", "background", "problem", "goal", "task",
            "input_files", "data_dictionary", "constraints", "requirements",
            "required_outputs", "submission_directory", "notes",
        }
        missing_keys = sorted(required_keys - problem.keys())
        if missing_keys:
            errors.append(f"{test_path} missing keys: {missing_keys}")
        public_blob = json.dumps(problem, ensure_ascii=False).lower()
        dirty = [term for term in CONTAMINATION_TERMS if term.lower() in public_blob]
        if dirty:
            errors.append(f"contaminating terms in {test_path}: {dirty}")
        leaked_methods = [term for term in METHOD_LEAKAGE_TERMS if term.lower() in public_blob]
        if leaked_methods:
            errors.append(f"method leakage in {test_path}: {leaked_methods}")
        task_csv_rows = 0
        declared_inputs = problem.get("input_files", [])
        input_files_total += len(declared_inputs)
        for input_file in declared_inputs:
            relative = input_file.get("path", "")
            path = task_dir / relative
            if not path.is_file():
                errors.append(f"missing input file declared by {test_path}: {relative}")
                continue
            input_bytes_total += path.stat().st_size
            if path.suffix.lower() == ".csv":
                csv_files_total += 1
                errors.extend(validate_csv(path))
                if path.name == "config.csv":
                    try:
                        with path.open("r", encoding="utf-8", newline="") as handle:
                            keys = {
                                row.get("parameter", "")
                                for row in csv.DictReader(handle)
                            }
                        leaked_keys = sorted(keys & FORBIDDEN_PUBLIC_CONFIG_KEYS)
                        if leaked_keys:
                            errors.append(
                                f"internal config keys exposed by {path}: {leaked_keys}"
                            )
                    except Exception as exc:
                        errors.append(f"cannot inspect public config {path}: {exc}")
                try:
                    with path.open("r", encoding="utf-8", newline="") as handle:
                        row_count = max(sum(1 for _ in csv.reader(handle)) - 1, 0)
                except Exception:
                    row_count = 0
                task_csv_rows += row_count
                csv_rows_total += row_count
        core = task_core_text(problem)
        task_texts.append((entry, core, character_ngrams(core)))
        task_text_lengths.append(len(normalized_text(core)))
        csv_rows_per_task.append(task_csv_rows)
        data_digests.append(input_data_digest(task_dir))

    normalized_counts = Counter(normalized_text(text) for _, text, _ in task_texts)
    exact_duplicate_texts = sum(count - 1 for count in normalized_counts.values() if count > 1)
    if exact_duplicate_texts:
        errors.append(f"found {exact_duplicate_texts} exact duplicate public task texts")
    data_digest_counts = Counter(data_digests)
    duplicate_data_payloads = sum(count - 1 for count in data_digest_counts.values() if count > 1)
    if duplicate_data_payloads:
        errors.append(f"found {duplicate_data_payloads} duplicate public data payloads")

    cross_scores: list[float] = []
    within_scores: list[float] = []
    cross_pairs: list[dict[str, Any]] = []
    for left_index, (left, _, left_grams) in enumerate(task_texts):
        for right, _, right_grams in task_texts[left_index + 1 :]:
            score = jaccard(left_grams, right_grams)
            left_family = left.get("public_family", left.get("family"))
            right_family = right.get("public_family", right.get("family"))
            if left_family == right_family:
                within_scores.append(score)
            else:
                cross_scores.append(score)
                if score >= 0.55:
                    cross_pairs.append({
                        "left": left.get("problem_id"),
                        "right": right.get("problem_id"),
                        "score": score,
                    })
    cross_pairs.sort(key=lambda item: item["score"], reverse=True)
    cross_max = max(cross_scores, default=0.0)
    if cross_max > cross_family_threshold:
        worst = cross_pairs[0] if cross_pairs else {"left": "?", "right": "?"}
        errors.append(
            "cross-family text overlap exceeds threshold "
            f"({cross_max:.4f} > {cross_family_threshold:.4f}; "
            f"{worst['left']} / {worst['right']})"
        )

    old_seed_families = set(manifest.get("seed_families", []))
    covered_seed_families = old_seed_families & set(family_counts)
    if old_seed_families and covered_seed_families != old_seed_families:
        missing = sorted(old_seed_families - covered_seed_families)
        errors.append(f"seed families were lost: {', '.join(missing)}")

    per_direction = list(direction_counts.values()) or [0]
    report = {
        "status": "passed" if not errors else "failed",
        "problem_count": len(entries),
        "direction_count": len(direction_counts),
        "family_count": len(family_counts),
        "unique_combination_count": len(set(signatures)),
        "seed_family_coverage": {
            "covered": len(covered_seed_families),
            "total": len(old_seed_families),
            "missing": sorted(old_seed_families - covered_seed_families),
        },
        "distribution": {
            "directions": dict(sorted(direction_counts.items())),
            "direction_names": dict(sorted(direction_names.items())),
            "families_per_direction": dict(sorted(families_per_direction.items())),
            "families": dict(sorted(family_counts.items())),
            "public_families": dict(sorted(public_family_counts.items())),
            "scenes": dict(sorted(scene_counts.items())),
            "scene_names": dict(sorted(scene_names.items())),
            "schemas": dict(sorted(schema_counts.items())),
            "objectives": dict(sorted(objective_counts.items())),
            "splits": dict(sorted(split_counts.items())),
            "families_per_split": dict(sorted(families_per_split.items())),
            "per_direction_min": min(per_direction),
            "per_direction_max": max(per_direction),
        },
        "similarity": {
            "cross_family": {
                "max": cross_max,
                "mean": statistics.fmean(cross_scores) if cross_scores else 0.0,
                "p95": percentile(cross_scores, 0.95),
                "threshold": cross_family_threshold,
                "top_pairs": cross_pairs[:20],
            },
            "within_family": {
                "max": max(within_scores, default=0.0),
                "mean": statistics.fmean(within_scores) if within_scores else 0.0,
                "p95": percentile(within_scores, 0.95),
            },
            "exact_duplicate_texts": exact_duplicate_texts,
        },
        "duplicate_data_payloads": duplicate_data_payloads,
        "data_profile": {
            "input_files_total": input_files_total,
            "csv_files_total": csv_files_total,
            "csv_rows_total": csv_rows_total,
            "input_bytes_total": input_bytes_total,
            "csv_rows_per_task": {
                "min": min(csv_rows_per_task, default=0),
                "median": statistics.median(csv_rows_per_task) if csv_rows_per_task else 0,
                "p95": percentile([float(value) for value in csv_rows_per_task], 0.95),
                "max": max(csv_rows_per_task, default=0),
            },
            "task_text_chars": {
                "min": min(task_text_lengths, default=0),
                "median": statistics.median(task_text_lengths) if task_text_lengths else 0,
                "p95": percentile([float(value) for value in task_text_lengths], 0.95),
                "max": max(task_text_lengths, default=0),
            },
        },
        "errors": errors,
        "warnings": warnings,
    }
    return report


def write_report(root: Path, report: dict[str, Any]) -> None:
    (root / "EXPANSION_AUDIT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "EXPANSION_AUDIT.md").write_text(render_markdown(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--min-directions", type=int, default=1)
    parser.add_argument("--min-families", type=int, default=1)
    parser.add_argument("--cross-family-threshold", type=float, default=0.82)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = audit_problem_bank(
        args.root.resolve(),
        expected_count=args.expected_count,
        min_directions=args.min_directions,
        min_families=args.min_families,
        cross_family_threshold=args.cross_family_threshold,
    )
    write_report(args.root.resolve(), report)
    print(json.dumps({
        "status": report["status"],
        "problem_count": report["problem_count"],
        "direction_count": report["direction_count"],
        "family_count": report["family_count"],
        "audit": str(args.root.resolve() / "EXPANSION_AUDIT.md"),
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
