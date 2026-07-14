#!/usr/bin/env python3
"""Generate 500 executable synthetic tasks across 50 algorithm families."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import itertools
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable

from common import DATA_ROOT, write_json, write_jsonl


FAMILY_NAMES = {
    "tabular_regression": "表格回归与特征处理",
    "binary_classification": "二分类与不平衡学习",
    "multiclass_classification": "多分类与概率预测",
    "time_series_forecasting": "时间序列预测",
    "forecast_inventory": "预测后库存决策",
    "knapsack_selection": "多约束组合选择",
    "assignment_matching": "指派与匹配优化",
    "transportation_flow": "运输与最小费用流",
    "facility_location": "设施选址与客户分配",
    "shortest_path_network": "网络最短路与连通规划",
    "vehicle_routing": "车辆路径与时间窗",
    "jobshop_scheduling": "工序排程与机器互斥",
    "workforce_scheduling": "人员排班与覆盖约束",
    "production_planning": "多期生产与库存规划",
    "robust_scenario_optimization": "情景鲁棒组合优化",
    "polynomial_evaluation": "多项式计算",
    "linear_system_solving": "线性方程组求解",
    "projectile_motion": "抛体运动计算",
    "heat_conduction": "稳态热传导计算",
    "dc_circuit_analysis": "直流电路分析",
    "signal_moving_average": "信号平滑与滤波",
    "outlier_zscore": "异常值检测",
    "nearest_centroid_clustering": "最近中心聚类",
    "pca_variance": "主成分方差分析",
    "text_topic_classification": "文本主题分类",
    "sentiment_lexicon": "情感词典评分",
    "keyword_frequency": "文本关键词提取",
    "document_similarity": "文档相似度计算",
    "text_deduplication": "文本去重判定",
    "sequence_pattern_detection": "序列模式检测",
    "linear_program_vertex": "二维线性规划",
    "nonlinear_scalar_optimization": "一维非线性优化",
    "coin_change_dynamic_programming": "零钱兑换动态规划",
    "queueing_mm1": "M/M/1 排队模型",
    "probability_expectation": "概率分布期望计算",
    "sir_reproduction_number": "传染病传播参数",
    "logistic_population": "Logistic 种群增长",
    "cycle_graph_coloring": "图着色",
    "maximum_flow_small": "最大流计算",
    "minimum_spanning_tree": "最小生成树",
    "set_cover_small": "集合覆盖",
    "bin_packing_ffd": "装箱与首次适应递减",
    "traveling_salesman_exact": "小规模旅行商",
    "two_asset_portfolio": "双资产投资组合",
    "zero_sum_game_2x2": "二人零和博弈",
    "markov_stationary": "马尔可夫稳态分布",
    "bayes_diagnostic": "贝叶斯诊断推断",
    "numerical_integration": "数值积分",
    "bisection_root": "非线性方程求根",
    "finite_difference_derivative": "有限差分求导",
}


SCENARIOS = [
    "社区零售", "区域物流", "智能制造", "公共服务", "能源运营",
    "医疗资源", "校园管理", "供应链", "城市交通", "互联网运营",
    "农业生产", "设备维护", "金融风控", "文旅服务", "应急保障",
    "环境监测", "建筑运营", "通信网络", "科研管理", "港口作业",
]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def output(path: str, fields: list[str] | None, description: str) -> Dict[str, Any]:
    value: Dict[str, Any] = {"path": path, "description": description}
    if fields:
        value["fields"] = fields
    return value


def base_problem(
    task_id: str,
    family: str,
    variant: int,
    task: str,
    inputs: list[Dict[str, str]],
    dictionary: Dict[str, str],
    constraints: list[str],
    outputs: list[Dict[str, Any]],
) -> Dict[str, Any]:
    scenario = SCENARIOS[variant]
    return {
        "problem_id": task_id,
        "title": f"{scenario}：{FAMILY_NAMES[family]} {variant + 1}",
        "language": "zh-CN",
        "background": f"{scenario}需要利用公开表格数据形成可复现的建模决策。",
        "task": task,
        "input_files": inputs,
        "data_dictionary": dictionary,
        "constraints": constraints,
        "required_outputs": outputs,
        "submission_directory": "submission",
        "notes": ["所有结果必须由代码生成，文件名和字段名必须严格符合 required_outputs。"],
    }


def regression(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    train, test, truth = [], [], []
    regions = ["north", "south", "east", "west"]
    for i in range(180):
        x1, x2 = rng.uniform(0, 100), rng.uniform(0, 20)
        region = rng.choice(regions)
        target = 3.2 * x1 - 4.5 * x2 + regions.index(region) * 7 + rng.gauss(0, 8)
        row = {"sample_id": f"R{i:04d}", "feature_a": round(x1, 3), "feature_b": round(x2, 3), "region": region}
        if i < 140:
            row["target_value"] = round(target, 4)
            train.append(row)
        else:
            test.append(row)
            truth.append({"sample_id": row["sample_id"], "target_value": round(target, 4)})
    if variant % 3 == 0:
        train[5]["feature_b"] = ""
        test[2]["feature_b"] = ""
    write_csv(root / "test/data/train.csv", list(train[0]), train)
    write_csv(root / "test/data/test_features.csv", list(test[0]), test)
    write_csv(root / "verifier/private/test_labels.csv", ["sample_id", "target_value"], truth)
    problem = base_problem(task_id, "tabular_regression", variant,
        "根据 train.csv 建立 target_value 回归模型，对 test_features.csv 输出预测；使用合理验证方式报告误差，并保持训练与预测预处理一致。",
        [{"path": "test/data/train.csv", "description": "含 target_value 的训练表。"}, {"path": "test/data/test_features.csv", "description": "不含目标的待预测表。"}],
        {"sample_id": "样本主键，不得作为预测特征。", "target_value": "连续预测目标。", "region": "类别特征。"},
        ["预测必须覆盖全部 sample_id 且不得重复。", "预测值必须为有限数。"],
        [output("submission/predictions.csv", ["sample_id", "prediction"], "测试样本回归预测。"), output("submission/report.md", None, "验证方法、误差和局限说明。")])
    return problem, {"metric": "rmse", "truth": "private/test_labels.csv", "direction": "minimize"}


def binary(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    train, test, truth = [], [], []
    for i in range(240):
        age, usage, incidents = rng.randint(18, 75), rng.uniform(0, 1), rng.randint(0, 8)
        logit = -4.0 + 0.035 * age + 3.5 * usage + 0.38 * incidents
        probability = 1 / (1 + math.exp(-logit))
        label = int(rng.random() < probability * (0.65 if variant % 2 else 0.45))
        row = {"sample_id": f"B{i:04d}", "age": age, "usage_rate": round(usage, 4), "incident_count": incidents, "segment": rng.choice(["A", "B", "C"])}
        if i < 190:
            row["label"] = label
            train.append(row)
        else:
            test.append(row)
            truth.append({"sample_id": row["sample_id"], "label": label})
    write_csv(root / "test/data/train.csv", list(train[0]), train)
    write_csv(root / "test/data/test_features.csv", list(test[0]), test)
    write_csv(root / "verifier/private/test_labels.csv", ["sample_id", "label"], truth)
    problem = base_problem(task_id, "binary_classification", variant,
        "训练二分类模型预测 label=1 的概率，考虑类别比例并用适合概率预测的指标验证，随后为全部测试样本输出 probability。",
        [{"path": "test/data/train.csv", "description": "含二分类标签 label 的训练数据。"}, {"path": "test/data/test_features.csv", "description": "待预测特征。"}],
        {"label": "0/1 标签。", "probability": "预测为 1 的概率。", "sample_id": "样本主键。"},
        ["probability 必须位于 0 到 1。", "输出必须完整覆盖测试主键。"],
        [output("submission/predictions.csv", ["sample_id", "probability"], "二分类概率。"), output("submission/report.md", None, "类别分布、验证指标与方法说明。")])
    return problem, {"metric": "log_loss", "truth": "private/test_labels.csv", "direction": "minimize"}


def multiclass(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    train, test, truth = [], [], []
    classes = ["low", "medium", "high"]
    for i in range(240):
        a, b, c = rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-1, 3)
        scores = [a - b, b + 0.5 * c, c - 0.4 * a]
        label = classes[max(range(3), key=lambda k: scores[k] + rng.gauss(0, 0.4))]
        row = {"sample_id": f"M{i:04d}", "signal_a": round(a, 4), "signal_b": round(b, 4), "signal_c": round(c, 4), "channel": rng.choice(["web", "store", "phone"])}
        if i < 190:
            row["class_label"] = label
            train.append(row)
        else:
            test.append(row)
            truth.append({"sample_id": row["sample_id"], "class_label": label})
    write_csv(root / "test/data/train.csv", list(train[0]), train)
    write_csv(root / "test/data/test_features.csv", list(test[0]), test)
    write_csv(root / "verifier/private/test_labels.csv", ["sample_id", "class_label"], truth)
    problem = base_problem(task_id, "multiclass_classification", variant,
        "建立三分类模型预测 class_label，并输出每个测试样本的预测类别以及三个类别概率；验证时应使用分层划分。",
        [{"path": "test/data/train.csv", "description": "含 class_label 的三分类训练数据。"}, {"path": "test/data/test_features.csv", "description": "待预测样本。"}],
        {"class_label": "low、medium 或 high。", "sample_id": "样本主键。"},
        ["三个概率均在 0 到 1 且每行之和接近 1。", "predicted_class 必须属于给定类别。"],
        [output("submission/predictions.csv", ["sample_id", "predicted_class", "prob_low", "prob_medium", "prob_high"], "多分类预测和概率。"), output("submission/report.md", None, "验证准确率和混淆情况。")])
    return problem, {"metric": "accuracy", "truth": "private/test_labels.csv", "direction": "maximize"}


def forecasting(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    history, future, truth = [], [], []
    horizon = 21
    for series in range(4):
        base = 30 + 8 * series + variant
        for day in range(140 + horizon):
            value = base + 0.08 * day + 7 * math.sin(2 * math.pi * day / 7) + rng.gauss(0, 2)
            row = {"date_index": day, "series_id": f"S{series+1}", "promotion": int(day % 17 == 0)}
            if day < 140:
                history.append({**row, "value": round(value, 3)})
            else:
                future.append(row)
                truth.append({"date_index": day, "series_id": row["series_id"], "value": round(value, 3)})
    write_csv(root / "test/data/history.csv", list(history[0]), history)
    write_csv(root / "test/data/future_context.csv", list(future[0]), future)
    write_csv(root / "verifier/private/future_truth.csv", ["date_index", "series_id", "value"], truth)
    problem = base_problem(task_id, "time_series_forecasting", variant,
        f"利用每个 series_id 的历史序列预测未来 {horizon} 个时点的 value；验证必须保持时间顺序，不得随机打乱未来信息。",
        [{"path": "test/data/history.csv", "description": "多序列历史观测。"}, {"path": "test/data/future_context.csv", "description": "未来时点及已知特征。"}],
        {"date_index": "有序时间索引。", "series_id": "序列标识。", "value": "预测目标。"},
        ["预测覆盖全部未来时点与序列组合。", "训练验证不得使用未来数据预测过去。"],
        [output("submission/forecast.csv", ["date_index", "series_id", "predicted_value"], "未来多序列预测。"), output("submission/report.md", None, "时间验证和误差说明。")])
    return problem, {"metric": "mae", "truth": "private/future_truth.csv", "direction": "minimize"}


def inventory(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    sales, items, future, truth = [], [], [], []
    for item in range(8):
        base = 8 + item * 1.5 + variant % 4
        cost = 4 + item * 0.6
        items.append({"item_id": f"I{item+1}", "unit_cost": round(cost, 2), "unit_price": round(cost * 1.8, 2), "current_stock": rng.randint(8, 35), "space": round(0.5 + item * 0.08, 2), "max_order": 70})
        for day in range(90 + 14):
            promo = int(day % (13 + item) == 0)
            demand = max(0, round(base + 3 * math.sin(2 * math.pi * day / 7) + 4 * promo + rng.gauss(0, 1.5)))
            row = {"day": day, "item_id": f"I{item+1}", "promotion": promo}
            if day < 90:
                sales.append({**row, "sales_qty": demand})
            else:
                future.append(row)
                truth.append({"day": day, "item_id": row["item_id"], "sales_qty": demand})
    budget = round(sum(row["unit_cost"] for row in items) * 35, 2)
    write_csv(root / "test/data/sales_history.csv", list(sales[0]), sales)
    write_csv(root / "test/data/items.csv", list(items[0]), items)
    write_csv(root / "test/data/future_context.csv", list(future[0]), future)
    write_csv(root / "test/data/constraints.csv", ["budget", "storage_capacity"], [{"budget": budget, "storage_capacity": 260}])
    write_csv(root / "verifier/private/future_truth.csv", ["day", "item_id", "sales_qty"], truth)
    problem = base_problem(task_id, "forecast_inventory", variant,
        "预测未来 14 天逐商品需求，并在预算、仓储空间和单品订购上限下决定非负整数订购量，使预测销售利润较高且减少缺货。",
        [{"path": "test/data/sales_history.csv", "description": "历史逐日销量。"}, {"path": "test/data/items.csv", "description": "成本、售价、库存和空间。"}, {"path": "test/data/future_context.csv", "description": "未来已知特征。"}, {"path": "test/data/constraints.csv", "description": "总预算与容量。"}],
        {"sales_qty": "需求预测目标。", "current_stock": "现有库存。", "max_order": "单品最大订购量。"},
        ["总成本不超过 budget。", "订购占用空间不超过 storage_capacity。", "order_qty 为非负整数且不超过 max_order。"],
        [output("submission/forecast.csv", ["day", "item_id", "predicted_sales_qty"], "未来需求预测。"), output("submission/order_plan.csv", ["item_id", "order_qty"], "可行订购方案。"), output("submission/report.md", None, "预测、优化和约束说明。")])
    return problem, {"metric": "profit_with_penalty", "truth": "private/future_truth.csv", "direction": "maximize"}


def knapsack(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    rows = []
    for i in range(32):
        rows.append({"item_id": f"P{i+1:02d}", "cost": rng.randint(8, 55), "labor": rng.randint(1, 12), "value": rng.randint(15, 120), "risk": round(rng.uniform(0.05, 0.8), 3), "group": rng.choice(["A", "B", "C", "D"])})
    write_csv(root / "test/data/items.csv", list(rows[0]), rows)
    constraints = {"budget": 330 + variant * 3, "labor_limit": 75, "max_items": 12, "max_average_risk": 0.48, "required_groups": "A|B|C"}
    write_csv(root / "test/data/constraints.csv", list(constraints), [constraints])
    problem = base_problem(task_id, "knapsack_selection", variant,
        "选择候选项目子集以最大化 value 总和，同时满足预算、人工、选择数量、平均风险和组别覆盖约束。",
        [{"path": "test/data/items.csv", "description": "候选项目成本、资源、收益、风险和组别。"}, {"path": "test/data/constraints.csv", "description": "组合约束参数。"}],
        {"risk": "项目风险。", "group": "覆盖组别。", "value": "最大化收益。"},
        ["总 cost 和 labor 不得越界。", "选择数量不超过 max_items。", "非空方案平均风险不超过阈值并覆盖要求组别。"],
        [output("submission/selection.csv", ["item_id", "selected"], "每项 0/1 选择。"), output("submission/report.md", None, "目标值与约束核验。")])
    return problem, {"metric": "selected_value", "direction": "maximize", "hard_checks": ["budget", "labor", "risk", "coverage"]}


def assignment(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    workers = [{"worker_id": f"W{i+1}", "capacity": 1 + int(i % 4 == 0), "skill": rng.randint(1, 5)} for i in range(9)]
    jobs = [{"job_id": f"J{j+1}", "required_skill": rng.randint(1, 4), "priority": rng.randint(1, 5)} for j in range(10)]
    costs = [{"worker_id": w["worker_id"], "job_id": j["job_id"], "cost": rng.randint(4, 40) + max(0, j["required_skill"] - w["skill"]) * 50} for w in workers for j in jobs]
    write_csv(root / "test/data/workers.csv", list(workers[0]), workers)
    write_csv(root / "test/data/jobs.csv", list(jobs[0]), jobs)
    write_csv(root / "test/data/costs.csv", list(costs[0]), costs)
    problem = base_problem(task_id, "assignment_matching", variant,
        "将每个 job 指派给一名技能满足要求的 worker，遵守人员容量并最小化总成本；所有任务必须且只能被指派一次。",
        [{"path": "test/data/workers.csv", "description": "人员容量和技能。"}, {"path": "test/data/jobs.csv", "description": "任务技能要求。"}, {"path": "test/data/costs.csv", "description": "人员任务组合成本。"}],
        {"capacity": "人员最多承担任务数。", "required_skill": "任务最低技能。", "cost": "指派成本。"},
        ["每个任务恰好一次。", "人员任务数不超过 capacity。", "worker.skill 不低于 required_skill。"],
        [output("submission/assignment.csv", ["job_id", "worker_id"], "完整任务指派。"), output("submission/report.md", None, "总成本和可行性说明。")])
    return problem, {"metric": "total_cost", "direction": "minimize", "hard_checks": ["coverage", "capacity", "skill"]}


def transportation(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    supply = [{"source_id": f"S{i+1}", "supply": 60 + rng.randint(0, 35)} for i in range(4)]
    total = sum(x["supply"] for x in supply)
    demands = [30 + rng.randint(0, 15) for _ in range(5)]
    demands.append(total - sum(demands))
    demand = [{"destination_id": f"D{i+1}", "demand": value} for i, value in enumerate(demands)]
    costs = [{"source_id": s["source_id"], "destination_id": d["destination_id"], "unit_cost": rng.randint(2, 24)} for s in supply for d in demand]
    write_csv(root / "test/data/supply.csv", list(supply[0]), supply)
    write_csv(root / "test/data/demand.csv", list(demand[0]), demand)
    write_csv(root / "test/data/costs.csv", list(costs[0]), costs)
    problem = base_problem(task_id, "transportation_flow", variant,
        "决定各 source 到 destination 的非负运输量，在供给和需求守恒下最小化总运输成本。",
        [{"path": "test/data/supply.csv", "description": "各来源供给上限。"}, {"path": "test/data/demand.csv", "description": "各目的地需求。"}, {"path": "test/data/costs.csv", "description": "单位运输成本。"}],
        {"supply": "来源最大供给。", "demand": "必须满足的需求。", "unit_cost": "单位流成本。"},
        ["每个目的地收货量等于 demand。", "每个来源发货量不超过 supply。", "quantity 非负。"],
        [output("submission/shipments.csv", ["source_id", "destination_id", "quantity"], "运输流量方案。"), output("submission/report.md", None, "总成本与流守恒检查。")])
    return problem, {"metric": "transport_cost", "direction": "minimize", "hard_checks": ["supply", "demand", "nonnegative"]}


def facility(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    facilities = [{"facility_id": f"F{i+1}", "fixed_cost": rng.randint(90, 220), "capacity": rng.randint(70, 130)} for i in range(6)]
    customers = [{"customer_id": f"C{i+1:02d}", "demand": rng.randint(12, 35)} for i in range(14)]
    costs = [{"facility_id": f["facility_id"], "customer_id": c["customer_id"], "unit_cost": rng.randint(2, 18)} for f in facilities for c in customers]
    write_csv(root / "test/data/facilities.csv", list(facilities[0]), facilities)
    write_csv(root / "test/data/customers.csv", list(customers[0]), customers)
    write_csv(root / "test/data/service_costs.csv", list(costs[0]), costs)
    problem = base_problem(task_id, "facility_location", variant,
        "选择要开放的设施并将客户需求分配给开放设施，使固定成本和服务成本之和最小，同时满足设施容量。",
        [{"path": "test/data/facilities.csv", "description": "候选设施固定成本与容量。"}, {"path": "test/data/customers.csv", "description": "客户需求。"}, {"path": "test/data/service_costs.csv", "description": "设施服务客户的单位成本。"}],
        {"fixed_cost": "开放设施成本。", "capacity": "设施最大服务量。", "demand": "客户需求。"},
        ["客户需求必须完整分配。", "未开放设施不得分配。", "设施总分配不超过 capacity。"],
        [output("submission/open_facilities.csv", ["facility_id", "open"], "设施开放决策。"), output("submission/allocation.csv", ["facility_id", "customer_id", "quantity"], "需求分配。"), output("submission/report.md", None, "总成本与容量核验。")])
    return problem, {"metric": "fixed_plus_service_cost", "direction": "minimize", "hard_checks": ["coverage", "open_link", "capacity"]}


def shortest_path(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    node_count = 18
    edges = []
    for i in range(node_count - 1):
        edges.append({"from_node": f"N{i}", "to_node": f"N{i+1}", "distance": rng.randint(2, 12), "available": 1})
    for _ in range(45):
        a, b = sorted(rng.sample(range(node_count), 2))
        edges.append({"from_node": f"N{a}", "to_node": f"N{b}", "distance": rng.randint(3, 25), "available": int(rng.random() > 0.08)})
    requests = [{"request_id": f"Q{i+1}", "origin": f"N{rng.randint(0, 5)}", "destination": f"N{rng.randint(12, 17)}"} for i in range(6)]
    write_csv(root / "test/data/edges.csv", list(edges[0]), edges)
    write_csv(root / "test/data/requests.csv", list(requests[0]), requests)
    problem = base_problem(task_id, "shortest_path_network", variant,
        "对每个请求在 available=1 的有向边网络中寻找总 distance 最小的合法路径，并报告不可达请求。",
        [{"path": "test/data/edges.csv", "description": "带距离和可用状态的有向边。"}, {"path": "test/data/requests.csv", "description": "起终点请求。"}],
        {"available": "1 表示边可用。", "distance": "非负边权。", "path": "用 > 分隔的节点序列。"},
        ["路径首尾必须匹配请求。", "相邻节点必须存在可用边。", "reported_distance 等于路径边权和。"],
        [output("submission/paths.csv", ["request_id", "path", "reported_distance", "reachable"], "逐请求最短路。"), output("submission/report.md", None, "可达性和总距离说明。")])
    return problem, {"metric": "total_distance", "direction": "minimize", "hard_checks": ["edge_validity", "endpoints", "distance"]}


def vrp(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    nodes = [{"node_id": "DEPOT", "x": 50, "y": 50, "demand": 0, "ready": 0, "due": 500, "service": 0}]
    for i in range(15):
        ready = rng.randint(0, 120)
        nodes.append({"node_id": f"C{i+1}", "x": rng.randint(0, 100), "y": rng.randint(0, 100), "demand": rng.randint(2, 12), "ready": ready, "due": ready + rng.randint(250, 400), "service": rng.randint(4, 12)})
    vehicles = [{"vehicle_id": f"V{i+1}", "capacity": 38 + variant % 6, "fixed_cost": 50, "max_time": 1000} for i in range(5)]
    write_csv(root / "test/data/nodes.csv", list(nodes[0]), nodes)
    write_csv(root / "test/data/vehicles.csv", list(vehicles[0]), vehicles)
    problem = base_problem(task_id, "vehicle_routing", variant,
        "为全部客户设计从 DEPOT 出发并返回的车辆路线，满足容量、客户时间窗和车辆最大时间，最小化车辆固定成本与欧氏行驶距离。",
        [{"path": "test/data/nodes.csv", "description": "坐标、需求、时间窗和服务时间。"}, {"path": "test/data/vehicles.csv", "description": "车辆容量、成本和最大时间。"}],
        {"ready/due": "服务开始时间窗。", "demand": "客户需求。", "route": "用 > 分隔节点。"},
        ["每个客户恰好访问一次。", "每条路线以 DEPOT 开始结束。", "容量和时间窗必须满足。"],
        [output("submission/routes.csv", ["vehicle_id", "route", "total_distance", "total_load"], "车辆路线。"), output("submission/report.md", None, "总成本和约束检查。")])
    return problem, {"metric": "routing_cost", "direction": "minimize", "hard_checks": ["coverage", "capacity", "time_windows"]}


def jobshop(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    operations = []
    for j in range(9):
        order = rng.sample(range(4), 3)
        for seq, machine in enumerate(order):
            operations.append({"job_id": f"J{j+1}", "operation_id": f"O{seq+1}", "sequence": seq + 1, "machine_id": f"M{machine+1}", "duration": rng.randint(4, 22)})
    jobs = [{"job_id": f"J{j+1}", "release_time": rng.randint(0, 15), "due_time": 55 + rng.randint(0, 45), "weight": rng.randint(1, 5)} for j in range(9)]
    write_csv(root / "test/data/jobs.csv", list(jobs[0]), jobs)
    write_csv(root / "test/data/operations.csv", list(operations[0]), operations)
    problem = base_problem(task_id, "jobshop_scheduling", variant,
        "为每道工序安排整数开始时间，满足作业内先后关系、释放时间和机器互斥，最小化加权延期与 makespan 的综合值。",
        [{"path": "test/data/jobs.csv", "description": "作业释放、交期和权重。"}, {"path": "test/data/operations.csv", "description": "工序顺序、机器和时长。"}],
        {"sequence": "同一 job 内执行顺序。", "duration": "加工时长。", "start_time": "待决策整数开始时刻。"},
        ["工序不得早于作业释放时间。", "前序完成后才能开始后序。", "同一机器工序不得重叠。"],
        [output("submission/schedule.csv", ["job_id", "operation_id", "machine_id", "start_time", "end_time"], "完整工序排程。"), output("submission/report.md", None, "目标值与冲突检查。")])
    return problem, {"metric": "weighted_tardiness_plus_makespan", "direction": "minimize", "hard_checks": ["precedence", "release", "machine_overlap"]}


def workforce(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    employees = [{"employee_id": f"E{i+1:02d}", "skill": "senior" if i < 8 else "junior", "max_shifts": rng.randint(10, 14), "cost": rng.randint(80, 150)} for i in range(22)]
    demand = []
    availability = []
    for day in range(14):
        for shift in ["day", "evening"]:
            demand.append({"day": day, "shift": shift, "required_total": rng.randint(6, 9), "required_senior": 2})
            for employee in employees:
                availability.append({"employee_id": employee["employee_id"], "day": day, "shift": shift, "available": int(rng.random() > 0.18)})
    write_csv(root / "test/data/employees.csv", list(employees[0]), employees)
    write_csv(root / "test/data/demand.csv", list(demand[0]), demand)
    write_csv(root / "test/data/availability.csv", list(availability[0]), availability)
    problem = base_problem(task_id, "workforce_scheduling", variant,
        "制定 14 天人员排班，在可用性、个人最大班次数、每时段总人数和 senior 覆盖约束下最小化人工成本与分配不均衡。",
        [{"path": "test/data/employees.csv", "description": "技能、成本和最大班次。"}, {"path": "test/data/demand.csv", "description": "每日班次覆盖需求。"}, {"path": "test/data/availability.csv", "description": "人员可用性。"}],
        {"available": "1 表示可以排班。", "required_senior": "最低 senior 人数。", "assigned": "0/1 排班决策。"},
        ["不可用人员不得排班。", "个人班次数不超过 max_shifts。", "每个时段满足总人数和 senior 覆盖。"],
        [output("submission/roster.csv", ["employee_id", "day", "shift", "assigned"], "完整 0/1 排班表。"), output("submission/report.md", None, "成本、覆盖与公平性说明。")])
    return problem, {"metric": "labor_cost_plus_imbalance", "direction": "minimize", "hard_checks": ["availability", "max_shifts", "coverage"]}


def production(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    products = [{"product_id": f"P{i+1}", "unit_cost": rng.randint(8, 20), "holding_cost": round(rng.uniform(0.4, 1.8), 2), "initial_inventory": rng.randint(5, 25), "resource_per_unit": rng.randint(1, 4)} for i in range(6)]
    periods, demand = [], []
    for t in range(8):
        periods.append({"period": t + 1, "resource_capacity": 650 + rng.randint(-30, 50)})
        for product in products:
            demand.append({"period": t + 1, "product_id": product["product_id"], "demand": rng.randint(18, 50)})
    write_csv(root / "test/data/products.csv", list(products[0]), products)
    write_csv(root / "test/data/periods.csv", list(periods[0]), periods)
    write_csv(root / "test/data/demand.csv", list(demand[0]), demand)
    problem = base_problem(task_id, "production_planning", variant,
        "决定每期各产品生产量和期末库存，在资源产能与库存平衡约束下满足需求并最小化生产和持有成本。",
        [{"path": "test/data/products.csv", "description": "产品成本、初始库存和资源消耗。"}, {"path": "test/data/periods.csv", "description": "逐期资源容量。"}, {"path": "test/data/demand.csv", "description": "逐期产品需求。"}],
        {"resource_per_unit": "单位生产资源消耗。", "initial_inventory": "期初库存。", "holding_cost": "期末单位库存成本。"},
        ["每期资源消耗不超过 capacity。", "库存满足逐期平衡且不得为负。", "生产量和库存量为非负整数。"],
        [output("submission/plan.csv", ["period", "product_id", "production_qty", "ending_inventory"], "多期生产库存计划。"), output("submission/report.md", None, "总成本和库存平衡核验。")])
    return problem, {"metric": "production_holding_cost", "direction": "minimize", "hard_checks": ["capacity", "inventory_balance", "nonnegative"]}


def robust(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
    projects = [{"project_id": f"P{i+1:02d}", "cost": rng.randint(8, 45), "resource": rng.randint(2, 12), "base_value": rng.randint(18, 95)} for i in range(28)]
    scenarios = []
    for s in range(8):
        for project in projects:
            factor = rng.uniform(0.55, 1.35)
            scenarios.append({"scenario_id": f"S{s+1}", "project_id": project["project_id"], "value": round(project["base_value"] * factor, 3)})
    constraints = {"budget": 270 + variant * 2, "resource_limit": 75, "max_projects": 11, "min_worst_case_value": 260}
    write_csv(root / "test/data/projects.csv", list(projects[0]), projects)
    write_csv(root / "test/data/scenario_values.csv", list(scenarios[0]), scenarios)
    write_csv(root / "test/data/constraints.csv", list(constraints), [constraints])
    problem = base_problem(task_id, "robust_scenario_optimization", variant,
        "在多个价值情景下选择项目组合，在预算、资源和数量限制内最大化最坏情景价值，并满足最低最坏情景收益。",
        [{"path": "test/data/projects.csv", "description": "项目成本和资源。"}, {"path": "test/data/scenario_values.csv", "description": "各情景项目价值。"}, {"path": "test/data/constraints.csv", "description": "资源与鲁棒收益约束。"}],
        {"scenario_id": "不确定情景。", "value": "该情景项目价值。", "min_worst_case_value": "组合最坏收益下限。"},
        ["总成本、资源和数量不得越界。", "selected 为 0/1。", "每个情景组合价值均不低于下限。"],
        [output("submission/selection.csv", ["project_id", "selected"], "鲁棒项目选择。"), output("submission/scenario_summary.csv", ["scenario_id", "total_value"], "各情景组合价值。"), output("submission/report.md", None, "最坏情景目标与约束说明。")])
    return problem, {"metric": "worst_case_value", "direction": "maximize", "hard_checks": ["budget", "resource", "binary", "scenario_floor"]}


GENERIC_TASKS = {
    "polynomial_evaluation": "对每行三次多项式系数与 x，计算 a*x^3+b*x^2+c*x+d。",
    "linear_system_solving": "求解每行非奇异二元线性方程组，输出 x 和 y。",
    "projectile_motion": "忽略空气阻力，按给定初速度、角度和重力加速度计算飞行时间、水平射程与最大高度。",
    "heat_conduction": "按一维稳态傅里叶定律计算平板热流率 k*A*(hot-cold)/length。",
    "dc_circuit_analysis": "对串联电阻电路计算总电流和总功率。",
    "signal_moving_average": "对每行五点观测计算窗口均值作为平滑信号。",
    "outlier_zscore": "计算每行数列中绝对 z-score 大于给定阈值的元素数量，使用总体标准差。",
    "nearest_centroid_clustering": "按欧氏距离把二维点分配到两个给定中心，距离相同归入编号较小的中心。",
    "pca_variance": "根据三个已降序排列的协方差特征值计算第一主成分解释方差比例。",
    "text_topic_classification": "根据文本中的领域词将短文本分为 sports、finance 或 technology。",
    "sentiment_lexicon": "按公开情感词典对文本逐词求和，输出整数情感分数。",
    "keyword_frequency": "去除给定停用词后，返回频率最高的词；并列时按字典序选择。",
    "document_similarity": "将小写空格分词集合的 Jaccard 系数作为两篇文档相似度。",
    "text_deduplication": "忽略大小写、空白和常见标点后判断两段文本是否重复，输出 0/1。",
    "sequence_pattern_detection": "计算整数序列中严格递增连续片段的最大长度。",
    "linear_program_vertex": "求解二维非负线性规划 max c1*x+c2*y，约束 x<=xmax、y<=ymax、x+y<=budget。",
    "nonlinear_scalar_optimization": "在给定上下界内最小化 scale*(x-center)^2+offset，输出最优 x 和目标值。",
    "coin_change_dynamic_programming": "使用面额 1、3、4 组成给定整数金额，输出所需最少硬币数。",
    "queueing_mm1": "对稳定 M/M/1 系统计算利用率 rho、平均系统人数 L 和平均逗留时间 W。",
    "probability_expectation": "计算均匀分布 U(low, high) 的期望和方差。",
    "sir_reproduction_number": "根据 SIR 参数 beta 和 gamma 计算基本再生数 R0=beta/gamma。",
    "logistic_population": "按 Logistic 解析式计算给定时刻种群数量。",
    "cycle_graph_coloring": "输出 n 个节点环图的最小着色数。",
    "maximum_flow_small": "网络包含 s-a-t 与 s-b-t 两条独立路径，计算从 s 到 t 的最大流。",
    "minimum_spanning_tree": "对每个 case 的五节点无向连通图计算最小生成树总权重。",
    "set_cover_small": "从公开候选子集中选择最少集合覆盖六个元素，输出最小集合数量。",
    "bin_packing_ffd": "按首次适应递减算法把物品装入固定容量箱，输出使用箱数。",
    "traveling_salesman_exact": "对六个二维点求从 P0 出发并返回的精确最短欧氏巡回长度。",
    "two_asset_portfolio": "在权重步长 0.01 的网格上最大化期望收益减 risk_aversion 乘方差，输出资产1权重和目标值。",
    "zero_sum_game_2x2": "求解具有内部混合均衡的 2x2 零和博弈，输出行玩家第一策略概率、列玩家第一策略概率和博弈值。",
    "markov_stationary": "计算二状态马尔可夫链的稳态概率 pi0 和 pi1。",
    "bayes_diagnostic": "根据患病率、灵敏度和特异度计算检测阳性后的患病后验概率。",
    "numerical_integration": "计算二次多项式在给定上下限上的定积分。",
    "bisection_root": "求方程 x^2-target=0 的非负根。",
    "finite_difference_derivative": "使用给定 h 的中心差分估计二次函数在 x 处的导数。",
}


def _longest_increasing(values: list[int]) -> int:
    best = current = 1
    for left, right in zip(values, values[1:]):
        current = current + 1 if right > left else 1
        best = max(best, current)
    return best


def _ffd(values: list[int], capacity: int) -> int:
    remaining: list[int] = []
    for value in sorted(values, reverse=True):
        for index, room in enumerate(remaining):
            if value <= room:
                remaining[index] -= value
                break
        else:
            remaining.append(capacity - value)
    return len(remaining)


def _mst_weight(edge_values: list[tuple[int, int, float]], n: int) -> float:
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0.0
    for left, right, weight in sorted(edge_values, key=lambda item: item[2]):
        a, b = find(left), find(right)
        if a != b:
            parent[a] = b
            total += weight
    return total


SENTIMENT_LEXICON = {"good": 2, "great": 3, "useful": 2, "bad": -2, "poor": -3, "slow": -1, "neutral": 0}


def generic_computational(root: Path, task_id: str, variant: int, rng: random.Random, family: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    cases: list[Dict[str, Any]] = []
    answers: list[Dict[str, Any]] = []
    tolerance = 1e-5
    exact_fields: list[str] = []
    for i in range(36):
        case_id = f"C{i+1:03d}"
        case: Dict[str, Any] = {"case_id": case_id}
        answer: Dict[str, Any] = {"case_id": case_id}
        if family == "polynomial_evaluation":
            a, b, c, d, x = [rng.randint(-6, 8) for _ in range(5)]
            case.update(a=a, b=b, c=c, d=d, x=x); answer["value"] = a*x**3+b*x**2+c*x+d
        elif family == "linear_system_solving":
            x, y = rng.randint(-10, 10), rng.randint(-10, 10)
            a11, a12, a21, a22 = rng.randint(1, 8), rng.randint(-5, 7), rng.randint(-5, 7), rng.randint(1, 8)
            while a11*a22-a12*a21 == 0: a22 += 1
            case.update(a11=a11,a12=a12,b1=a11*x+a12*y,a21=a21,a22=a22,b2=a21*x+a22*y); answer.update(x=x,y=y)
        elif family == "projectile_motion":
            speed, angle, gravity = rng.uniform(10, 60), rng.uniform(20, 70), 9.81
            theta = math.radians(angle); case.update(speed=round(speed,6),angle_deg=round(angle,6),gravity=gravity)
            answer.update(flight_time=2*speed*math.sin(theta)/gravity,range= speed**2*math.sin(2*theta)/gravity,max_height=speed**2*math.sin(theta)**2/(2*gravity))
        elif family == "heat_conduction":
            k,A,L,cold,hot=rng.uniform(.5,200),rng.uniform(.1,4),rng.uniform(.02,.8),rng.uniform(0,30),rng.uniform(50,200)
            case.update(k=k,area=A,length=L,cold_temp=cold,hot_temp=hot); answer["heat_rate"]=k*A*(hot-cold)/L
        elif family == "dc_circuit_analysis":
            voltage=rng.uniform(5,240); resistance=[rng.uniform(1,30) for _ in range(3)]
            total=sum(resistance); case.update(voltage=voltage,r1=resistance[0],r2=resistance[1],r3=resistance[2]); answer.update(current=voltage/total,power=voltage**2/total)
        elif family == "signal_moving_average":
            values=[rng.uniform(-10,30) for _ in range(5)]; case.update({f"v{k+1}":v for k,v in enumerate(values)}); answer["smoothed_value"]=sum(values)/5
        elif family == "outlier_zscore":
            values=[rng.gauss(10,2) for _ in range(8)]; values[rng.randrange(8)] += rng.choice([-12,12]); threshold=2.0
            case.update({f"v{k+1}":v for k,v in enumerate(values)}); case["threshold"]=threshold
            mean=sum(values)/len(values); sd=math.sqrt(sum((v-mean)**2 for v in values)/len(values)); answer["outlier_count"]=sum(abs((v-mean)/sd)>threshold for v in values); exact_fields=["outlier_count"]
        elif family == "nearest_centroid_clustering":
            x,y,c1x,c1y,c2x,c2y=[rng.uniform(-8,8) for _ in range(6)]; case.update(x=x,y=y,c1x=c1x,c1y=c1y,c2x=c2x,c2y=c2y)
            answer["cluster_id"]=1 if (x-c1x)**2+(y-c1y)**2 <= (x-c2x)**2+(y-c2y)**2 else 2; exact_fields=["cluster_id"]
        elif family == "pca_variance":
            eig=sorted([rng.uniform(.2,10) for _ in range(3)],reverse=True); case.update(eigenvalue1=eig[0],eigenvalue2=eig[1],eigenvalue3=eig[2]); answer["pc1_ratio"]=eig[0]/sum(eig)
        elif family == "text_topic_classification":
            topics={"sports":["team","match","goal","coach"],"finance":["stock","market","bank","profit"],"technology":["software","model","chip","data"]}; topic=rng.choice(list(topics)); text=" ".join(rng.sample(topics[topic],3)+["today","report"]); case["text"]=text; answer["topic"]=topic; exact_fields=["topic"]
        elif family == "sentiment_lexicon":
            words=[rng.choice(list(SENTIMENT_LEXICON)) for _ in range(8)]; case["text"]=" ".join(words); answer["sentiment_score"]=sum(SENTIMENT_LEXICON[w] for w in words); exact_fields=["sentiment_score"]
        elif family == "keyword_frequency":
            words=[rng.choice(["alpha","beta","gamma","delta","the","and"]) for _ in range(18)]; case.update(text=" ".join(words),stopwords="the|and"); counts=Counter(w for w in words if w not in {"the","and"}); answer["keyword"]=min((-count,word) for word,count in counts.items())[1]; exact_fields=["keyword"]
        elif family == "document_similarity":
            vocabulary=["red","blue","green","circle","square","large","small"]; a=set(rng.sample(vocabulary,4)); b=set(rng.sample(vocabulary,4)); case.update(text_a=" ".join(sorted(a)),text_b=" ".join(sorted(b))); answer["jaccard"]=len(a&b)/len(a|b)
        elif family == "text_deduplication":
            base=rng.choice(["Data model ready","Run the final check","Python solves this task"]); duplicate=rng.random()<.5; other=(base.upper()+rng.choice(["!","  "])) if duplicate else base+" changed"; case.update(text_a=base,text_b=other); answer["duplicate"]=int(duplicate); exact_fields=["duplicate"]
        elif family == "sequence_pattern_detection":
            values=[rng.randint(0,30) for _ in range(14)]; case["sequence"]="|".join(map(str,values)); answer["max_increasing_run"]=_longest_increasing(values); exact_fields=["max_increasing_run"]
        elif family == "linear_program_vertex":
            c1,c2=rng.randint(1,9),rng.randint(1,9); xmax,ymax,budget=rng.randint(4,15),rng.randint(4,15),rng.randint(6,18)
            candidates={(0.,0.),(float(min(xmax,budget)),0.),(0.,float(min(ymax,budget)))}
            if xmax<=budget: candidates.add((float(xmax),float(min(ymax,budget-xmax))))
            if ymax<=budget: candidates.add((float(min(xmax,budget-ymax)),float(ymax)))
            x,y=max(candidates,key=lambda p:c1*p[0]+c2*p[1]); case.update(c1=c1,c2=c2,xmax=xmax,ymax=ymax,budget=budget); answer.update(x=x,y=y,objective=c1*x+c2*y)
        elif family == "nonlinear_scalar_optimization":
            center,scale,offset,lower,upper=rng.uniform(-5,5),rng.uniform(.5,4),rng.uniform(-3,8),-8.,8.; x=min(max(center,lower),upper); case.update(center=center,scale=scale,offset=offset,lower=lower,upper=upper); answer.update(x_opt=x,objective=scale*(x-center)**2+offset)
        elif family == "coin_change_dynamic_programming":
            amount=rng.randint(1,120); dp=[0]+[999]*(amount); coins=[1,3,4]
            for n in range(1,amount+1): dp[n]=1+min(dp[n-c] for c in coins if c<=n)
            case["amount"]=amount; answer["min_coins"]=dp[amount]; exact_fields=["min_coins"]
        elif family == "queueing_mm1":
            arrival=rng.uniform(.2,8); service=arrival+rng.uniform(.5,5); case.update(arrival_rate=arrival,service_rate=service); answer.update(rho=arrival/service,L=arrival/(service-arrival),W=1/(service-arrival))
        elif family == "probability_expectation":
            low=rng.uniform(-10,5); high=low+rng.uniform(.5,20); case.update(low=low,high=high); answer.update(expectation=(low+high)/2,variance=(high-low)**2/12)
        elif family == "sir_reproduction_number":
            beta,gamma=rng.uniform(.05,.9),rng.uniform(.03,.4); case.update(beta=beta,gamma=gamma); answer["R0"]=beta/gamma
        elif family == "logistic_population":
            r,K,P0,t=rng.uniform(.02,.5),rng.uniform(500,5000),rng.uniform(20,400),rng.uniform(1,30); case.update(growth_rate=r,capacity=K,initial=P0,time=t); answer["population"]=K/(1+((K-P0)/P0)*math.exp(-r*t))
        elif family == "cycle_graph_coloring":
            n=rng.randint(3,60); case["node_count"]=n; answer["chromatic_number"]=2 if n%2==0 else 3; exact_fields=["chromatic_number"]
        elif family == "maximum_flow_small":
            sa,at,sb,bt=[rng.randint(2,30) for _ in range(4)]; case.update(cap_s_a=sa,cap_a_t=at,cap_s_b=sb,cap_b_t=bt); answer["max_flow"]=min(sa,at)+min(sb,bt); exact_fields=["max_flow"]
        elif family == "minimum_spanning_tree":
            edges=[]
            for left,right in itertools.combinations(range(5),2): edges.append((left,right,rng.randint(1,30)))
            case["edges"]="|".join(f"{a}-{b}:{w}" for a,b,w in edges); answer["mst_weight"]=_mst_weight(edges,5)
        elif family == "set_cover_small":
            sets=[]
            for _ in range(8): sets.append(set(rng.sample(range(6),rng.randint(1,4))))
            sets.extend([{0,1,2},{3,4,5}]); case["sets"]="|".join("".join(map(str,sorted(s))) for s in sets)
            answer["min_set_count"]=next(k for k in range(1,len(sets)+1) if any(set().union(*(sets[j] for j in combo))==set(range(6)) for combo in itertools.combinations(range(len(sets)),k))); exact_fields=["min_set_count"]
        elif family == "bin_packing_ffd":
            capacity=20; values=[rng.randint(2,14) for _ in range(15)]; case.update(capacity=capacity,item_sizes="|".join(map(str,values))); answer["bin_count"]=_ffd(values,capacity); exact_fields=["bin_count"]
        elif family == "traveling_salesman_exact":
            points=[(rng.uniform(0,20),rng.uniform(0,20)) for _ in range(6)]; case["points"]="|".join(f"{x:.8f},{y:.8f}" for x,y in points)
            def tour(order: tuple[int,...]) -> float:
                seq=(0,)+order+(0,); return sum(math.hypot(points[a][0]-points[b][0],points[a][1]-points[b][1]) for a,b in zip(seq,seq[1:]))
            answer["min_tour_length"]=min(tour(order) for order in itertools.permutations(range(1,6)))
        elif family == "two_asset_portfolio":
            mu1,mu2=rng.uniform(.02,.18),rng.uniform(.02,.18); var1,var2=rng.uniform(.01,.12),rng.uniform(.01,.12); cov=rng.uniform(-.005,min(var1,var2)*.5); risk=rng.uniform(.5,4)
            values=[]
            for step in range(101):
                w=step/100; ret=w*mu1+(1-w)*mu2; var=w*w*var1+(1-w)**2*var2+2*w*(1-w)*cov; values.append((ret-risk*var,w))
            objective,w=max(values); case.update(mu1=mu1,mu2=mu2,var1=var1,var2=var2,covariance=cov,risk_aversion=risk); answer.update(weight_asset1=w,objective=objective)
        elif family == "zero_sum_game_2x2":
            scale=rng.uniform(.8,3); a,b,c,d=3*scale,0.,1*scale,2*scale; den=a-b-c+d; case.update(a=a,b=b,c=c,d=d); answer.update(row_p=(d-c)/den,column_q=(d-b)/den,value=(a*d-b*c)/den)
        elif family == "markov_stationary":
            p01,p10=rng.uniform(.02,.7),rng.uniform(.02,.7); case.update(p01=p01,p10=p10); answer.update(pi0=p10/(p01+p10),pi1=p01/(p01+p10))
        elif family == "bayes_diagnostic":
            prevalence,sensitivity,specificity=rng.uniform(.001,.3),rng.uniform(.65,.99),rng.uniform(.65,.99); case.update(prevalence=prevalence,sensitivity=sensitivity,specificity=specificity); answer["posterior_positive"]=sensitivity*prevalence/(sensitivity*prevalence+(1-specificity)*(1-prevalence))
        elif family == "numerical_integration":
            a,b,c,low=[rng.uniform(-5,5) for _ in range(4)]; high=low+rng.uniform(.5,8); case.update(a=a,b=b,c=c,lower=low,upper=high); F=lambda x:a*x**3/3+b*x*x/2+c*x; answer["integral"]=F(high)-F(low)
        elif family == "bisection_root":
            target=rng.uniform(.05,500); case.update(target=target,lower=0,upper=max(1,target)); answer["root"]=math.sqrt(target)
        elif family == "finite_difference_derivative":
            a,b,c,x,h=rng.uniform(-5,5),rng.uniform(-5,5),rng.uniform(-5,5),rng.uniform(-4,4),rng.uniform(1e-4,1e-2); case.update(a=a,b=b,c=c,x=x,h=h); f=lambda z:a*z*z+b*z+c; answer["derivative"]=(f(x+h)-f(x-h))/(2*h)
        else:
            raise ValueError(f"unknown generic family: {family}")
        cases.append(case); answers.append(answer)
    fields=list(cases[0]); answer_fields=list(answers[0])
    write_csv(root/"test/data/cases.csv",fields,cases)
    write_csv(root/"verifier/private/answers.csv",answer_fields,answers)
    inputs = [{"path":"test/data/cases.csv","description":"逐行独立、可由 Python 计算的公开输入案例。"}]
    dictionary = {key:("案例主键。" if key=="case_id" else "题型计算输入。") for key in fields}
    if family == "sentiment_lexicon":
        write_csv(root/"test/data/lexicon.csv", ["word", "score"], [
            {"word": word, "score": score} for word, score in SENTIMENT_LEXICON.items()
        ])
        inputs.append({"path":"test/data/lexicon.csv","description":"公开情感词及其整数分值。"})
        dictionary.update(word="情感词。", score="该情感词对应的整数分值。")
    problem=base_problem(task_id,family,variant,GENERIC_TASKS[family],
        inputs,
        dictionary,
        ["必须完整覆盖全部 case_id 且不得重复。","数值结果必须为有限数；字符串或整数结果必须符合题目定义。"],
        [output("submission/answers.csv",answer_fields,"逐案例量化答案。"),output("submission/report.md",None,"算法、数值精度和验证说明。")])
    benchmark={"metric":"answer_match","truth":"private/answers.csv","tolerance":tolerance,"fields":answer_fields,"exact_fields":exact_fields}
    return problem,benchmark


def generic_generator(family: str) -> Callable[..., tuple[Dict[str, Any], Dict[str, Any]]]:
    def generate(root: Path, task_id: str, variant: int, rng: random.Random) -> tuple[Dict[str, Any], Dict[str, Any]]:
        return generic_computational(root,task_id,variant,rng,family)
    return generate


GENERATORS: list[tuple[str, Callable[..., tuple[Dict[str, Any], Dict[str, Any]]]]] = [
    ("tabular_regression", regression),
    ("binary_classification", binary),
    ("multiclass_classification", multiclass),
    ("time_series_forecasting", forecasting),
    ("forecast_inventory", inventory),
    ("knapsack_selection", knapsack),
    ("assignment_matching", assignment),
    ("transportation_flow", transportation),
    ("facility_location", facility),
    ("shortest_path_network", shortest_path),
    ("vehicle_routing", vrp),
    ("jobshop_scheduling", jobshop),
    ("workforce_scheduling", workforce),
    ("production_planning", production),
    ("robust_scenario_optimization", robust),
    *[(family, generic_generator(family)) for family in GENERIC_TASKS],
]


def split_for_variant(variant: int) -> str:
    if variant < 9:
        return "train"
    return "valid"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    tasks_root = args.output_root / "tasks"
    if tasks_root.exists() and args.force:
        shutil.rmtree(tasks_root)
    tasks_root.mkdir(parents=True, exist_ok=True)

    problems, benchmark_refs, manifest = [], [], []
    task_number = 1
    for family_index, (family, generator) in enumerate(GENERATORS):
        for variant in range(10):
            task_id = f"SFT2_{task_number:03d}"
            task_root = tasks_root / task_id
            rng = random.Random(args.seed + family_index * 1000 + variant)
            if task_root.exists():
                shutil.rmtree(task_root)
            problem, benchmark = generator(task_root, task_id, variant, rng)
            write_json(task_root / "test/test.json", problem)
            benchmark_record = {
                "task_id": task_id,
                "family": family,
                "split": split_for_variant(variant),
                "verifier": benchmark,
            }
            write_json(task_root / "verifier/verifier.json", benchmark_record)
            problems.append({**problem, "task_family": family, "split": split_for_variant(variant)})
            benchmark_refs.append(benchmark_record)
            manifest.append({
                "task_id": task_id,
                "family": family,
                "family_name": FAMILY_NAMES[family],
                "variant": variant + 1,
                "split": split_for_variant(variant),
                "test_path": str((task_root / "test/test.json").relative_to(args.output_root)),
            })
            task_number += 1

    write_jsonl(args.output_root / "problems.jsonl", problems)
    write_jsonl(args.output_root / "verification/verifier_refs.jsonl", benchmark_refs)
    write_json(args.output_root / "MANIFEST.json", {
        "task_count": len(manifest),
        "family_count": len(GENERATORS),
        "tasks_per_family": 10,
        "split_counts": {name: sum(row["split"] == name for row in manifest) for name in ("train", "valid")},
        "families": FAMILY_NAMES,
        "tasks": manifest,
    })
    print(json.dumps({"tasks": len(manifest), "families": len(GENERATORS), "output": str(args.output_root)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
