#!/usr/bin/env python3
"""Create blind-test and benchmark files for local AutoML + OR tasks."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


ROOT = Path("data/local_automl_or_tasks")


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_csv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def stable_rng(*parts: object) -> random.Random:
    text = "|".join(str(part) for part in parts)
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(seed)


def rel_from_problem(path: Path, problem_dir: Path) -> str:
    return str(path.relative_to(problem_dir)).replace("\\", "/")


def public_input(path: Path, problem_dir: Path, description: str) -> Dict[str, str]:
    return {
        "path": rel_from_problem(path, problem_dir),
        "description": description,
    }


def clean_constraints(raw_constraints: Sequence[str]) -> List[str]:
    cleaned = []
    for item in raw_constraints:
        text = str(item)
        if "建议" in text or "基线" in text or "报告至少" in text:
            continue
        cleaned.append(text)
    return cleaned


def make_base_test(problem: Dict[str, object], problem_dir: Path, input_files: List[Dict[str, str]], required_outputs: List[Dict[str, object]]) -> Dict[str, object]:
    requirement = problem["problem_requirement"]
    assert isinstance(requirement, dict)
    return {
        "problem_id": problem["problem_id"],
        "title": problem["title"],
        "language": "zh-CN",
        "background": problem["background"],
        "task": requirement["建模目标"],
        "input_files": input_files,
        "data_dictionary": problem.get("data_dictionary", {}),
        "constraints": clean_constraints(requirement.get("约束条件", [])),
        "required_outputs": required_outputs,
        "submission_directory": "submission",
        "notes": [
            "提交结果必须由代码生成，并保证文件名和字段名符合 required_outputs。",
            "不要假设 benchmark/private 中的数据可见；模型实际测试时只会获得 test 目录。",
        ],
    }


def benchmark_common(problem: Dict[str, object]) -> Dict[str, object]:
    return {
        "problem_id": problem["problem_id"],
        "category_id": problem["category_id"],
        "category_name": problem["category_name"],
        "visibility": "private_for_evaluation",
        "model_visible_files": ["test/test.json", "test/data/*"],
        "benchmark_only_files": ["benchmark/benchmark.json", "benchmark/private/*"],
    }


def create_future_truth(problem_dir: Path) -> Path:
    history = read_csv(problem_dir / "data" / "sales_history.csv")
    future = read_csv(problem_dir / "data" / "future_context.csv")
    by_item: Dict[str, List[int]] = {}
    for row in history:
        by_item.setdefault(row["item_id"], []).append(int(float(row["sales_qty"])))

    truth_rows = []
    for row in future:
        item_id = row["item_id"]
        recent = by_item[item_id][-28:]
        base = sum(recent) / max(1, len(recent))
        weekend = 1 + 0.12 * int(row["is_weekend"])
        holiday = 1 + 0.15 * int(row["is_holiday"])
        promo = 1 + 0.20 * int(row["promotion"])
        temp = 1 + 0.006 * (float(row["temperature"]) - 22)
        rng = stable_rng(problem_dir.name, item_id, row["date"])
        noise = rng.gauss(0, max(1.0, base * 0.08))
        demand = max(0, int(round(base * weekend * holiday * promo * temp + noise)))
        truth_rows.append({
            "date": row["date"],
            "item_id": item_id,
            "true_sales_qty": demand,
        })
    out = problem_dir / "benchmark" / "private" / "future_truth.csv"
    write_csv(out, truth_rows, ["date", "item_id", "true_sales_qty"])
    return out


def build_predict_then_optimize(problem: Dict[str, object], problem_dir: Path) -> Dict[str, object]:
    test_dir = problem_dir / "test"
    data_dir = test_dir / "data"
    files = {
        "sales_history.csv": "历史销量数据，包含训练目标 sales_qty。",
        "items.csv": "商品属性、成本、售价、库存和空间占用。",
        "future_context.csv": "未来规划期已知特征，不包含真实销量。",
        "constraints.csv": "补货预算、仓储容量、服务水平和订购上限。",
    }
    input_files = []
    for name, desc in files.items():
        dst = data_dir / name
        copy_csv(problem_dir / "data" / name, dst)
        input_files.append(public_input(dst, problem_dir, desc))

    required_outputs = [
        {
            "path": "submission/forecast.csv",
            "fields": ["date", "item_id", "predicted_sales_qty"],
            "description": "未来规划期逐日逐 SKU 需求预测。",
        },
        {
            "path": "submission/order_plan.csv",
            "fields": ["item_id", "order_qty"],
            "description": "每个 SKU 的非负整数订购量。",
        },
        {
            "path": "submission/report.md",
            "description": "说明建模过程、优化结果和约束满足情况。",
        },
    ]
    test = make_base_test(problem, problem_dir, input_files, required_outputs)
    write_json(test_dir / "test.json", test)

    truth_path = create_future_truth(problem_dir)
    benchmark = benchmark_common(problem)
    benchmark.update({
        "private_files": [
            {
                "path": rel_from_problem(truth_path, problem_dir),
                "description": "未来规划期真实需求，仅用于测评 forecast.csv 和 order_plan.csv。",
            }
        ],
        "submission_files": required_outputs[:2],
        "metrics": {
            "forecast": ["MAE", "RMSE", "MAPE"],
            "optimization": ["realized_profit", "stockout_units", "budget_used", "storage_used"],
        },
        "constraint_checks": [
            "order_qty 必须为非负整数。",
            "每个 item_id 的 order_qty 不得超过 max_order_per_item。",
            "sum(order_qty * unit_cost) <= budget。",
            "sum((current_stock + order_qty) * stock_space) <= storage_capacity。",
        ],
        "scoring": {
            "primary": "realized_profit",
            "secondary": "forecast_MAE",
            "profit_formula": "sum(min(true_sales_qty_sum, current_stock + order_qty) * unit_price - order_qty * unit_cost - max(current_stock + order_qty - true_sales_qty_sum, 0) * holding_cost)",
            "penalty": "任一硬约束违反时按违反幅度扣分；严重格式错误记为无效提交。",
        },
    })
    write_json(problem_dir / "benchmark" / "benchmark.json", benchmark)
    return {
        "test_path": rel_from_problem(test_dir / "test.json", problem_dir),
        "benchmark_path": rel_from_problem(problem_dir / "benchmark" / "benchmark.json", problem_dir),
    }


def build_tabular_ml(problem: Dict[str, object], problem_dir: Path) -> Dict[str, object]:
    test_dir = problem_dir / "test"
    data_dir = test_dir / "data"
    target = str(problem["target_column"])
    train_src = problem_dir / "data" / "train.csv"
    test_src = problem_dir / "data" / "test.csv"
    train_dst = data_dir / "train.csv"
    features_dst = data_dir / "test_features.csv"
    labels_dst = problem_dir / "benchmark" / "private" / "test_labels.csv"

    copy_csv(train_src, train_dst)
    test_rows = read_csv(test_src)
    feature_rows = [{k: v for k, v in row.items() if k != target} for row in test_rows]
    label_rows = [{"sample_id": row["sample_id"], target: row[target]} for row in test_rows]
    write_csv(features_dst, feature_rows)
    write_csv(labels_dst, label_rows, ["sample_id", target])

    input_files = [
        public_input(train_dst, problem_dir, f"训练数据，包含目标字段 {target}。"),
        public_input(features_dst, problem_dir, "待预测样本特征，不包含目标字段。"),
    ]
    prediction_field = "prediction_score" if target in {"churn", "default", "failure"} else "prediction"
    required_outputs = [
        {
            "path": "submission/predictions.csv",
            "fields": ["sample_id", prediction_field],
            "description": "对 test_features.csv 中每个样本输出预测结果。",
        },
        {
            "path": "submission/report.md",
            "description": "说明数据处理、建模过程和结果解释。",
        },
    ]
    test = make_base_test(problem, problem_dir, input_files, required_outputs)
    test["task"] = f"根据训练数据学习 `{target}` 的预测规律，并对 test_features.csv 中的样本输出预测结果。"
    write_json(test_dir / "test.json", test)

    is_classification = target in {"churn", "default", "failure"}
    benchmark = benchmark_common(problem)
    benchmark.update({
        "target_column": target,
        "private_files": [
            {
                "path": rel_from_problem(labels_dst, problem_dir),
                "description": "测试集真实标签，仅用于测评。",
            }
        ],
        "submission_files": required_outputs[:1],
        "metrics": ["AUC", "F1", "Accuracy", "LogLoss"] if is_classification else ["MAE", "RMSE", "R2"],
        "constraint_checks": [
            "predictions.csv 必须覆盖 test_features.csv 中全部 sample_id。",
            "不得出现重复 sample_id。",
            "分类任务 prediction_score 应为 0 到 1 之间的概率或得分。",
        ],
        "scoring": {
            "primary": "AUC" if is_classification else "RMSE",
            "classification_threshold": 0.5 if is_classification else None,
            "invalid_submission": "格式错误、缺少样本或明显使用隐藏标签时记为无效提交。",
        },
    })
    write_json(problem_dir / "benchmark" / "benchmark.json", benchmark)
    return {
        "test_path": rel_from_problem(test_dir / "test.json", problem_dir),
        "benchmark_path": rel_from_problem(problem_dir / "benchmark" / "benchmark.json", problem_dir),
    }


def build_combinatorial(problem: Dict[str, object], problem_dir: Path) -> Dict[str, object]:
    test_dir = problem_dir / "test"
    data_dir = test_dir / "data"
    input_files = []
    for name, desc in {
        "items.csv": "候选项目/物品及其成本、资源消耗、风险和收益。",
        "constraints.csv": "全局预算和资源约束。",
    }.items():
        dst = data_dir / name
        copy_csv(problem_dir / "data" / name, dst)
        input_files.append(public_input(dst, problem_dir, desc))
    required_outputs = [
        {
            "path": "submission/selection.csv",
            "fields": ["item_id", "selected"],
            "description": "selected 取 0 或 1，表示是否选择该项目/物品。",
        },
        {"path": "submission/report.md", "description": "说明方案价值和约束满足情况。"},
    ]
    test = make_base_test(problem, problem_dir, input_files, required_outputs)
    write_json(test_dir / "test.json", test)

    benchmark = benchmark_common(problem)
    benchmark.update({
        "submission_files": required_outputs[:1],
        "metrics": ["total_expected_value", "budget_used", "labor_used", "space_used", "avg_risk", "constraint_violation_count"],
        "constraint_checks": [
            "selected 必须为 0/1。",
            "cost 总和不得超过 budget。",
            "labor_hours 总和不得超过 labor_limit。",
            "space_units 总和不得超过 space_limit。",
            "平均 risk_score 不得超过 max_avg_risk。",
            "覆盖 group 数量不得少于 min_groups_covered。",
            "must_choose=1 的项目必须被选择。",
        ],
        "scoring": {
            "primary": "total_expected_value",
            "penalty": "硬约束违反时按违反数量和幅度扣分，格式错误记为无效提交。",
        },
    })
    write_json(problem_dir / "benchmark" / "benchmark.json", benchmark)
    return {
        "test_path": rel_from_problem(test_dir / "test.json", problem_dir),
        "benchmark_path": rel_from_problem(problem_dir / "benchmark" / "benchmark.json", problem_dir),
    }


def build_routing(problem: Dict[str, object], problem_dir: Path) -> Dict[str, object]:
    test_dir = problem_dir / "test"
    data_dir = test_dir / "data"
    input_files = []
    for name, desc in {
        "nodes.csv": "节点坐标、需求、服务时间和时间窗。",
        "edges.csv": "节点间距离和行驶时间。",
        "vehicles.csv": "车辆容量、固定成本、单位距离成本和路线时长上限。",
    }.items():
        dst = data_dir / name
        copy_csv(problem_dir / "data" / name, dst)
        input_files.append(public_input(dst, problem_dir, desc))
    required_outputs = [
        {
            "path": "submission/routes.csv",
            "fields": ["vehicle_id", "sequence", "node_id"],
            "description": "每辆车的访问序列；每条路线应包含起点和终点 DEPOT。",
        },
        {"path": "submission/report.md", "description": "说明路径成本和约束满足情况。"},
    ]
    test = make_base_test(problem, problem_dir, input_files, required_outputs)
    write_json(test_dir / "test.json", test)

    benchmark = benchmark_common(problem)
    benchmark.update({
        "submission_files": required_outputs[:1],
        "metrics": ["total_distance", "total_cost", "coverage_rate", "capacity_violation_count", "time_window_violation_count"],
        "constraint_checks": [
            "每个非 DEPOT 客户节点必须且只能被访问一次。",
            "每条使用的车辆路线必须从 DEPOT 开始并回到 DEPOT。",
            "每辆车总需求不得超过 capacity。",
            "每辆车总路线时间不得超过 max_route_time。",
            "客户到达时间应满足 ready_time 和 due_time。",
        ],
        "scoring": {
            "primary": "minimize_total_cost",
            "penalty": "未覆盖、重复覆盖、容量违反、时间窗违反和路线格式错误均扣分。",
        },
    })
    write_json(problem_dir / "benchmark" / "benchmark.json", benchmark)
    return {
        "test_path": rel_from_problem(test_dir / "test.json", problem_dir),
        "benchmark_path": rel_from_problem(problem_dir / "benchmark" / "benchmark.json", problem_dir),
    }


def build_scheduling(problem: Dict[str, object], problem_dir: Path) -> Dict[str, object]:
    test_dir = problem_dir / "test"
    data_dir = test_dir / "data"
    input_files = []
    for name, desc in {
        "machines.csv": "机器/资源可用时间和成本。",
        "jobs.csv": "订单释放时间、交期、优先级和延期惩罚。",
        "operations.csv": "每个订单的工序顺序、机器要求、加工时间和切换族。",
        "setup_times.csv": "同一机器上不同 setup_family 切换所需时间。",
    }.items():
        dst = data_dir / name
        copy_csv(problem_dir / "data" / name, dst)
        input_files.append(public_input(dst, problem_dir, desc))
    required_outputs = [
        {
            "path": "submission/schedule.csv",
            "fields": ["job_id", "operation_id", "machine_id", "start_time", "end_time"],
            "description": "每道工序的排程结果。",
        },
        {"path": "submission/report.md", "description": "说明完工时间、延期和约束满足情况。"},
    ]
    test = make_base_test(problem, problem_dir, input_files, required_outputs)
    write_json(test_dir / "test.json", test)

    benchmark = benchmark_common(problem)
    benchmark.update({
        "submission_files": required_outputs[:1],
        "metrics": ["makespan", "total_tardiness", "weighted_tardiness", "machine_utilization", "conflict_count"],
        "constraint_checks": [
            "每个 operation 必须恰好出现一次。",
            "同一 job 的 operation 必须按 sequence 顺序加工。",
            "同一 machine 上任务时间不得重叠。",
            "start_time 不得早于 job 的 release_time。",
            "end_time - start_time 必须覆盖 processing_time 和必要 setup_time。",
        ],
        "scoring": {
            "primary": "minimize_weighted_tardiness_then_makespan",
            "penalty": "工序缺失、机器冲突、顺序违反、释放时间违反均按硬约束扣分。",
        },
    })
    write_json(problem_dir / "benchmark" / "benchmark.json", benchmark)
    return {
        "test_path": rel_from_problem(test_dir / "test.json", problem_dir),
        "benchmark_path": rel_from_problem(problem_dir / "benchmark" / "benchmark.json", problem_dir),
    }


BUILDERS = {
    "predict_then_optimize": build_predict_then_optimize,
    "tabular_ml": build_tabular_ml,
    "combinatorial_optimization": build_combinatorial,
    "routing_network": build_routing,
    "scheduling_resource": build_scheduling,
}


def update_readme() -> None:
    readme = ROOT / "README.md"
    existing = readme.read_text(encoding="utf-8") if readme.exists() else ""
    marker = "\n## 盲测结构\n"
    blind_section = """\n## 盲测结构\n\n每道题现在同时包含两套文件：\n\n- `test/`：给模型看的公开题面和公开数据，不包含推荐方法和隐藏标签。\n- `benchmark/`：给测评器使用的私有评分配置、隐藏标签或隐藏真实需求。\n\n模型测试时建议只暴露 `test/test.json` 和 `test/data/*.csv`。`problem.json` 是旧版教学/生成用题面，包含更多提示，不建议直接用于能力测试。\n\n典型结构：\n\n```text\nproblems/LAO_001/\n  test/\n    test.json\n    data/*.csv\n  benchmark/\n    benchmark.json\n    private/*\n  problem.json\n  data/*.csv\n```\n\n总清单见 `TEST_BENCHMARK_MANIFEST.json`。\n"""
    if marker in existing:
        existing = existing.split(marker)[0].rstrip() + blind_section
    else:
        existing = existing.rstrip() + "\n" + blind_section
    readme.write_text(existing, encoding="utf-8")


def main() -> int:
    manifest = read_json(ROOT / "TASK_MANIFEST.json")
    records = []
    for row in manifest["problems"]:
        problem_dir = ROOT / "problems" / row["problem_id"]
        problem = read_json(problem_dir / "problem.json")
        builder = BUILDERS[problem["category_id"]]
        paths = builder(problem, problem_dir)
        records.append({
            "problem_id": problem["problem_id"],
            "title": problem["title"],
            "category_id": problem["category_id"],
            "category_name": problem["category_name"],
            "test_path": f"problems/{problem['problem_id']}/{paths['test_path']}",
            "benchmark_path": f"problems/{problem['problem_id']}/{paths['benchmark_path']}",
        })

    category_counts = {
        cid: sum(record["category_id"] == cid for record in records)
        for cid in BUILDERS
    }
    out_manifest = {
        "name": "local_automl_or_tasks_test_benchmark",
        "language": "zh-CN",
        "problem_count": len(records),
        "category_counts": category_counts,
        "structure": {
            "test": "给模型看的公开题面和公开数据。",
            "benchmark": "给测评器看的私有测评配置和隐藏文件。",
        },
        "problems": records,
    }
    write_json(ROOT / "TEST_BENCHMARK_MANIFEST.json", out_manifest)
    write_csv(ROOT / "TEST_BENCHMARK_MANIFEST.csv", records)
    update_readme()
    print(json.dumps({
        "problem_count": len(records),
        "category_counts": category_counts,
        "manifest": str(ROOT / "TEST_BENCHMARK_MANIFEST.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
