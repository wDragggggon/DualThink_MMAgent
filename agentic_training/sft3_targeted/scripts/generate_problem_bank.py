#!/usr/bin/env python3
"""Generate 600 new executable tasks across 60 algorithm families."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft3_targeted"
DATA_ROOT = PIPELINE_ROOT / "data"
SFT2_SCRIPTS = PROJECT_ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))


def load_sft2_generator() -> Any:
    path = SFT2_SCRIPTS / "generate_problem_bank.py"
    spec = importlib.util.spec_from_file_location("sft2_problem_bank", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SFT2 = load_sft2_generator()

NEW_FAMILY_NAMES = {
    "least_squares_line": "最小二乘直线拟合",
    "newton_monotone_root": "单调方程牛顿求根",
    "runge_kutta_ode": "常微分方程 RK4 积分",
    "series_parallel_reliability": "串并联系统可靠度",
    "edit_distance": "文本编辑距离",
    "cosine_text_retrieval": "余弦相似度文本检索",
    "interval_scheduling": "区间调度",
    "weighted_interval_scheduling": "带权区间调度",
    "bipartite_matching_small": "小规模二分图匹配",
    "resource_allocation_dp": "资源分配动态规划",
}

FAMILY_NAMES = {**SFT2.FAMILY_NAMES, **NEW_FAMILY_NAMES}
OLD_GENERATORS = list(SFT2.GENERATORS)
NEW_FAMILIES = list(NEW_FAMILY_NAMES)
ALL_FAMILIES = [family for family, _ in OLD_GENERATORS] + NEW_FAMILIES

VALID_FAMILIES = {"least_squares_line", "interval_scheduling", "edit_distance"}
TEST_FAMILIES = {"runge_kutta_ode", "weighted_interval_scheduling", "cosine_text_retrieval"}

FOCUS_NAMES = {
    "schema_action_transition": "JSON Schema 与动作状态转换",
    "profile_to_solver": "数据画像后进入核心求解",
    "error_repair_loop": "真实报错定位与修复闭环",
    "constraints_optimality": "约束建模、可行性和最优性检查",
    "evidence_report": "报告与执行证据一致性",
    "broad_closed_loop": "广分布正确样本与完整闭环",
}

FOCUS_QUOTAS = {
    "train": {
        "schema_action_transition": 81,
        "profile_to_solver": 81,
        "error_repair_loop": 108,
        "constraints_optimality": 108,
        "evidence_report": 54,
        "broad_closed_loop": 108,
    },
    "valid": {
        "schema_action_transition": 5,
        "profile_to_solver": 4,
        "error_repair_loop": 6,
        "constraints_optimality": 6,
        "evidence_report": 3,
        "broad_closed_loop": 6,
    },
    "test": {
        "schema_action_transition": 4,
        "profile_to_solver": 5,
        "error_repair_loop": 6,
        "constraints_optimality": 6,
        "evidence_report": 3,
        "broad_closed_loop": 6,
    },
}

PROFILE_FAMILIES = {
    "tabular_regression", "binary_classification", "multiclass_classification",
    "time_series_forecasting", "forecast_inventory", "outlier_zscore",
    "nearest_centroid_clustering", "pca_variance", "text_topic_classification",
    "sentiment_lexicon", "keyword_frequency", "document_similarity",
    "text_deduplication", "cosine_text_retrieval", "least_squares_line",
}

CONSTRAINT_FAMILIES = {
    "forecast_inventory", "knapsack_selection", "assignment_matching",
    "transportation_flow", "facility_location", "shortest_path_network",
    "vehicle_routing", "jobshop_scheduling", "workforce_scheduling",
    "production_planning", "robust_scenario_optimization", "linear_program_vertex",
    "coin_change_dynamic_programming", "cycle_graph_coloring", "maximum_flow_small",
    "minimum_spanning_tree", "set_cover_small", "bin_packing_ffd",
    "traveling_salesman_exact", "interval_scheduling",
    "weighted_interval_scheduling", "bipartite_matching_small", "resource_allocation_dp",
}

INSTANCE_CLAUSES = [
    "本实例含少量缺失或边界值，预处理必须对训练和求解阶段保持一致。",
    "本实例要求主键完整覆盖，输出顺序可以不同但不得遗漏或重复。",
    "本实例规模较小，应优先选择结果可复核的直接算法。",
    "本实例包含并列或临界情况，必须遵守题面给出的确定性规则。",
    "本实例需要同时说明计算结果和可直接验证的约束检查。",
    "本实例的公开表格是唯一数据来源，不得凭字段名称猜测数值。",
    "本实例要求数值输出有限，并在报告中说明所用精度。",
    "本实例强调可复现性，随机算法必须固定种子并给出配置。",
    "本实例应先形成可运行基线，再根据真实结果完成独立自检。",
    "本实例的报告只能引用脚本实际输出的指标与检查结果。",
]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, fields: list[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def split_for_family(family: str) -> str:
    if family in VALID_FAMILIES:
        return "valid"
    if family in TEST_FAMILIES:
        return "test"
    return "train"


def levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def cosine(query: str, document: str) -> float:
    q = Counter(query.lower().split())
    d = Counter(document.lower().split())
    dot = sum(value * d.get(token, 0) for token, value in q.items())
    q_norm = math.sqrt(sum(value * value for value in q.values()))
    d_norm = math.sqrt(sum(value * value for value in d.values()))
    return dot / (q_norm * d_norm) if q_norm and d_norm else 0.0


def max_matching(edges: list[tuple[int, int]], left_count: int) -> int:
    adjacency = {left: [] for left in range(left_count)}
    for left, right in edges:
        adjacency[left].append(right)
    match: Dict[int, int] = {}

    def visit(left: int, seen: set[int]) -> bool:
        for right in adjacency[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in match or visit(match[right], seen):
                match[right] = left
                return True
        return False

    return sum(visit(left, set()) for left in range(left_count))


def new_generic_task(
    root: Path,
    task_id: str,
    family: str,
    variant: int,
    rng: random.Random,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    cases: list[Dict[str, Any]] = []
    answers: list[Dict[str, Any]] = []
    exact_fields: list[str] = []
    for row_index in range(32):
        case: Dict[str, Any] = {"case_id": f"C{row_index + 1:03d}"}
        answer: Dict[str, Any] = {"case_id": case["case_id"]}
        if family == "least_squares_line":
            xs = [rng.uniform(-8, 8) for _ in range(6)]
            slope = rng.uniform(-4, 5)
            intercept = rng.uniform(-10, 10)
            ys = [slope * x + intercept + rng.gauss(0, 0.3) for x in xs]
            case.update({f"x{i+1}": value for i, value in enumerate(xs)})
            case.update({f"y{i+1}": value for i, value in enumerate(ys)})
            x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
            fitted = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sum((x - x_mean) ** 2 for x in xs)
            answer.update(slope=fitted, intercept=y_mean - fitted * x_mean)
        elif family == "newton_monotone_root":
            a, b = rng.uniform(0.3, 5.0), rng.uniform(-30, 30)
            x = 0.0
            for _ in range(80):
                x -= (x ** 3 + a * x - b) / (3 * x * x + a)
            case.update(a=a, b=b, initial=0.0)
            answer["root"] = x
        elif family == "runge_kutta_ode":
            rate, forcing = rng.uniform(-0.8, 0.5), rng.uniform(-2, 3)
            y, step, count = rng.uniform(0.5, 8), rng.choice([0.02, 0.05, 0.1]), rng.randint(10, 60)
            case.update(rate=rate, forcing=forcing, initial_y=y, step=step, steps=count)
            for _ in range(count):
                f = lambda value: rate * value + forcing
                k1 = f(y)
                k2 = f(y + step * k1 / 2)
                k3 = f(y + step * k2 / 2)
                k4 = f(y + step * k3)
                y += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            answer["final_y"] = y
        elif family == "series_parallel_reliability":
            p = [rng.uniform(0.75, 0.995) for _ in range(4)]
            case.update({f"p{i+1}": value for i, value in enumerate(p)})
            parallel_a = 1 - (1 - p[0]) * (1 - p[1])
            parallel_b = 1 - (1 - p[2]) * (1 - p[3])
            answer["system_reliability"] = parallel_a * parallel_b
        elif family == "edit_distance":
            alphabet = "abcdef"
            left = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 11)))
            right = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 11)))
            case.update(text_a=left, text_b=right)
            answer["distance"] = levenshtein(left, right)
            exact_fields = ["distance"]
        elif family == "cosine_text_retrieval":
            words = ["data", "model", "graph", "route", "stock", "risk", "energy", "signal", "text", "cost"]
            query = " ".join(rng.sample(words, 3))
            documents = [" ".join(rng.choices(words, k=8)) for _ in range(3)]
            scores = [cosine(query, document) for document in documents]
            best = max(range(3), key=lambda index: (scores[index], -index))
            case.update(query=query, doc_a=documents[0], doc_b=documents[1], doc_c=documents[2])
            answer.update(best_document=["A", "B", "C"][best], cosine_score=scores[best])
            exact_fields = ["best_document"]
        elif family == "interval_scheduling":
            intervals = []
            for _ in range(14):
                start = rng.randint(0, 40)
                intervals.append((start, start + rng.randint(1, 9)))
            selected, end = 0, -1
            for start, finish in sorted(intervals, key=lambda item: (item[1], item[0])):
                if start >= end:
                    selected += 1
                    end = finish
            case["intervals"] = "|".join(f"{start}-{end}" for start, end in intervals)
            answer["max_count"] = selected
            exact_fields = ["max_count"]
        elif family == "weighted_interval_scheduling":
            intervals = []
            for _ in range(12):
                start = rng.randint(0, 35)
                intervals.append((start, start + rng.randint(1, 8), rng.randint(2, 25)))
            ordered = sorted(intervals, key=lambda item: item[1])
            dp = [0]
            for i, (start, _, weight) in enumerate(ordered):
                compatible = max((j for j in range(i) if ordered[j][1] <= start), default=-1)
                dp.append(max(dp[-1], weight + dp[compatible + 1]))
            case["intervals"] = "|".join(f"{start}-{end}-{weight}" for start, end, weight in intervals)
            answer["max_value"] = dp[-1]
            exact_fields = ["max_value"]
        elif family == "bipartite_matching_small":
            edges = [(left, right) for left in range(6) for right in range(6) if rng.random() < 0.38]
            if not edges:
                edges = [(0, 0)]
            case.update(left_count=6, right_count=6, edges="|".join(f"L{a}-R{b}" for a, b in edges))
            answer["max_matching"] = max_matching(edges, 6)
            exact_fields = ["max_matching"]
        elif family == "resource_allocation_dp":
            budget = rng.randint(30, 70)
            costs = [rng.randint(3, 18) for _ in range(12)]
            values = [rng.randint(4, 35) for _ in costs]
            dp = [0] * (budget + 1)
            for cost, value in zip(costs, values):
                for capacity in range(budget, cost - 1, -1):
                    dp[capacity] = max(dp[capacity], dp[capacity - cost] + value)
            case.update(budget=budget, costs="|".join(map(str, costs)), values="|".join(map(str, values)))
            answer["max_value"] = dp[-1]
            exact_fields = ["max_value"]
        else:
            raise ValueError(f"unknown family: {family}")
        cases.append(case)
        answers.append(answer)

    fields = list(cases[0])
    answer_fields = list(answers[0])
    write_csv(root / "test/data/cases.csv", fields, cases)
    write_csv(root / "verifier/private/answers.csv", answer_fields, answers)
    scenario = SFT2.SCENARIOS[variant]
    tasks = {
        "least_squares_line": "对每行六个二维观测点拟合普通最小二乘直线，输出斜率和截距。",
        "newton_monotone_root": "用稳定的数值迭代求解单调方程 x^3+a*x-b=0 的实根。",
        "runge_kutta_ode": "使用经典四阶 Runge-Kutta 方法积分 dy/dt=rate*y+forcing，输出指定步数后的 y。",
        "series_parallel_reliability": "两个并联子系统串联，每个子系统含两个独立部件，计算系统可靠度。",
        "edit_distance": "计算两段字符串的 Levenshtein 编辑距离，插入、删除和替换代价均为 1。",
        "cosine_text_retrieval": "按小写空格分词的词频向量计算余弦相似度，返回最相关文档及分数；并列选 A、B、C 中靠前者。",
        "interval_scheduling": "选择最多数量的互不重叠区间，区间结束时刻可以紧接下一区间开始时刻。",
        "weighted_interval_scheduling": "选择总权重最大的互不重叠区间集合。",
        "bipartite_matching_small": "根据公开边集合计算小规模二分图的最大匹配数量。",
        "resource_allocation_dp": "每个项目最多选择一次，在整数预算内最大化总价值。",
    }
    problem = {
        "problem_id": task_id,
        "title": f"{scenario}：{NEW_FAMILY_NAMES[family]} {variant + 1}",
        "language": "zh-CN",
        "background": f"{scenario}需要对一批独立案例进行可复现的批量计算。",
        "task": tasks[family],
        "input_files": [{"path": "test/data/cases.csv", "description": "每行是一组独立公开输入，case_id 为案例主键。"}],
        "data_dictionary": {key: ("案例主键。" if key == "case_id" else "算法输入字段。") for key in fields},
        "constraints": ["必须完整覆盖所有 case_id 且不得重复。", "所有数值结果必须为有限数，并遵守题目给出的并列规则。"],
        "required_outputs": [
            {"path": "submission/answers.csv", "fields": answer_fields, "description": "逐案例算法结果。"},
            {"path": "submission/report.md", "description": "说明算法、参数、精度和自检证据。"},
        ],
        "submission_directory": "submission",
        "notes": ["所有结果必须由代码生成，文件名和字段名必须严格符合 required_outputs。"],
    }
    verifier = {
        "metric": "answer_match",
        "truth": "private/answers.csv",
        "tolerance": 1e-5,
        "fields": answer_fields,
        "exact_fields": exact_fields,
    }
    return problem, verifier


def make_focus_assignment(tasks: list[Dict[str, Any]], seed: int) -> Dict[str, str]:
    rng = random.Random(seed)
    assignment: Dict[str, str] = {}
    for split, quotas in FOCUS_QUOTAS.items():
        available = [row for row in tasks if row["split"] == split]
        rng.shuffle(available)

        def take(focus: str, count: int, compatible: set[str] | None = None) -> None:
            candidates = [row for row in available if row["task_id"] not in assignment and (compatible is None or row["family"] in compatible)]
            if len(candidates) < count:
                candidates.extend(row for row in available if row["task_id"] not in assignment and row not in candidates)
            for row in candidates[:count]:
                assignment[row["task_id"]] = focus

        take("constraints_optimality", quotas["constraints_optimality"], CONSTRAINT_FAMILIES)
        take("profile_to_solver", quotas["profile_to_solver"], PROFILE_FAMILIES)
        for focus in ("schema_action_transition", "error_repair_loop", "evidence_report", "broad_closed_loop"):
            take(focus, quotas[focus])
    if len(assignment) != len(tasks):
        raise RuntimeError(f"focus assignment incomplete: {len(assignment)}/{len(tasks)}")
    return assignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    tasks_root = args.output_root / "tasks"
    if tasks_root.exists() and args.force:
        shutil.rmtree(tasks_root)
    tasks_root.mkdir(parents=True, exist_ok=True)

    generator_by_family = dict(OLD_GENERATORS)
    metadata: list[Dict[str, Any]] = []
    problems: list[Dict[str, Any]] = []
    verifier_refs: list[Dict[str, Any]] = []
    task_number = 1
    for family_index, family in enumerate(ALL_FAMILIES):
        for variant in range(10):
            task_id = f"SFT3_{task_number:03d}"
            task_root = tasks_root / task_id
            if task_root.exists():
                shutil.rmtree(task_root)
            rng = random.Random(args.seed + family_index * 1009 + variant * 17)
            if family in generator_by_family:
                problem, verifier = generator_by_family[family](task_root, task_id, variant + 10, rng)
            else:
                problem, verifier = new_generic_task(task_root, task_id, family, variant, rng)
            problem["background"] = problem["background"].rstrip("。") + f"，数据实例编号为 {variant + 1}。"
            problem["task"] = problem["task"].rstrip("。") + "。" + INSTANCE_CLAUSES[variant]
            split = split_for_family(family)
            row = {
                "task_id": task_id,
                "family": family,
                "family_name": FAMILY_NAMES[family],
                "variant": variant + 1,
                "split": split,
                "test_path": f"tasks/{task_id}/test/test.json",
            }
            metadata.append(row)
            write_json(task_root / "test/test.json", problem)
            verifier_record = {"task_id": task_id, "family": family, "split": split, "verifier": verifier}
            write_json(task_root / "verifier/verifier.json", verifier_record)
            problems.append({**problem, "task_family": family, "split": split})
            verifier_refs.append(verifier_record)
            task_number += 1

    focus_assignment = make_focus_assignment(metadata, args.seed + 91)
    for row in metadata:
        row["training_focus"] = focus_assignment[row["task_id"]]
        row["training_focus_name"] = FOCUS_NAMES[row["training_focus"]]
    for problem in problems:
        task_id = problem["problem_id"]
        problem["training_focus"] = focus_assignment[task_id]

    split_counts = Counter(row["split"] for row in metadata)
    family_split_counts = Counter((row["split"], row["family"]) for row in metadata)
    focus_counts = Counter(row["training_focus"] for row in metadata)
    manifest = {
        "task_count": len(metadata),
        "family_count": len(ALL_FAMILIES),
        "tasks_per_family": 10,
        "split_counts": dict(split_counts),
        "family_split_counts": {split: len({family for current, family in family_split_counts if current == split}) for split in ("train", "valid", "test")},
        "focus_counts": dict(focus_counts),
        "focus_names": FOCUS_NAMES,
        "families": FAMILY_NAMES,
        "valid_families": sorted(VALID_FAMILIES),
        "test_families": sorted(TEST_FAMILIES),
        "tasks": metadata,
    }
    write_jsonl(args.output_root / "problems.jsonl", problems)
    write_jsonl(args.output_root / "verification/verifier_refs.jsonl", verifier_refs)
    write_json(args.output_root / "MANIFEST.json", manifest)
    print(json.dumps({key: manifest[key] for key in ("task_count", "family_count", "split_counts", "family_split_counts", "focus_counts")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
