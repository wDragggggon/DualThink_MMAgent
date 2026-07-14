#!/usr/bin/env python3
"""Generate Chinese AutoML + OR modeling tasks with local CSV data.

The generated dataset is synthetic but intentionally shaped like practical
tabular business problems. Each task contains a Chinese problem statement and
CSV files that are directly usable by an Agent pipeline.
"""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


ROOT = Path("data/local_automl_or_tasks")
RNG = random.Random(20260702)


CATEGORIES = {
    "predict_then_optimize": {
        "name": "预测后决策类",
        "count": 12,
        "methods": ["特征工程", "时间序列回归", "LightGBM/XGBoost", "库存优化", "线性规划"],
        "metrics": ["MAE", "RMSE", "MAPE", "总利润", "缺货率", "预算利用率"],
    },
    "tabular_ml": {
        "name": "表格机器学习类",
        "count": 12,
        "methods": ["数据清洗", "特征工程", "交叉验证", "回归/分类模型", "模型解释"],
        "metrics": ["AUC", "F1", "Accuracy", "MAE", "RMSE", "交叉验证分数"],
    },
    "combinatorial_optimization": {
        "name": "组合优化 / 运筹优化",
        "count": 12,
        "methods": ["整数规划", "0-1规划", "贪心启发式", "局部搜索", "约束检查"],
        "metrics": ["目标函数值", "约束违反数", "预算利用率", "可行性"],
    },
    "routing_network": {
        "name": "图论 / 网络 / 路径规划类",
        "count": 12,
        "methods": ["最短路", "最小生成树", "车辆路径规划", "局部搜索", "OR-Tools"],
        "metrics": ["总距离", "总成本", "容量违反数", "时间窗违反数", "覆盖率"],
    },
    "scheduling_resource": {
        "name": "调度 / 排程 / 资源分配类",
        "count": 12,
        "methods": ["约束规划", "整数规划", "启发式排程", "局部搜索", "甘特图分析"],
        "metrics": ["完工时间", "总延误", "冲突数", "设备利用率", "可行性"],
    },
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Dict[str, object]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def money(value: float) -> float:
    return round(value, 2)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def make_problem_record(
    problem_id: str,
    title: str,
    category_id: str,
    background: str,
    modeling_goal: str,
    data_files: List[Dict[str, object]],
    constraints: List[str],
    required_outputs: List[str],
    data_dictionary: Dict[str, str],
    target_column: str | None = None,
    split_policy: str | None = None,
) -> Dict[str, object]:
    category = CATEGORIES[category_id]
    return {
        "problem_id": problem_id,
        "title": title,
        "language": "zh-CN",
        "category_id": category_id,
        "category_name": category["name"],
        "background": background,
        "problem_requirement": {
            "建模目标": modeling_goal,
            "数据清洗要求": [
                "检查缺失值、异常值、重复记录和明显不合理的数值。",
                "保留可复现实验流程，说明被删除或修正的数据比例。",
            ],
            "特征工程要求": [
                "构造与业务目标相关的聚合、比例、时间或交互特征。",
                "避免使用目标泄漏字段；训练、验证、测试划分必须清晰。",
            ],
            "约束条件": constraints,
            "代码运行要求": [
                "读取本题 data 目录下的 CSV 文件。",
                "输出模型训练、优化求解和结果验证的完整代码。",
                "结果表必须能够由代码重新生成。",
            ],
            "结果说明要求": [
                "解释关键特征、模型效果、优化方案和约束满足情况。",
                "给出至少一个基线方案，并比较改进幅度。",
            ],
        },
        "dataset_files": data_files,
        "data_dictionary": data_dictionary,
        "target_column": target_column,
        "split_policy": split_policy,
        "suggested_methods": category["methods"],
        "evaluation_metrics": category["metrics"],
    }


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def gen_predict_then_optimize(problem_id: str, idx: int, task_dir: Path) -> Dict[str, object]:
    contexts = [
        ("便利店补货", "门店需要根据历史销量预测未来 14 天需求，并在预算和货架容量限制下制定补货计划。"),
        ("生鲜订购", "生鲜商品存在损耗，运营团队希望预测需求后决定每日订购量。"),
        ("仓库安全库存", "区域仓库需要预测下周各 SKU 出库量，并设置安全库存。"),
        ("促销备货", "即将进行促销活动，需要预测促销期销量并安排备货。"),
        ("校园超市补货", "校园超市需要结合周末与节假日波动预测需求并控制货架占用。"),
        ("药店库存规划", "连锁药店需要预测常用药品需求，在资金和储存容量内减少缺货。"),
        ("餐饮原料采购", "餐饮门店需要根据客流和促销信息预测原料消耗，避免浪费与断供。"),
        ("电商前置仓备货", "前置仓需要预测区域订单量，在仓容限制下安排多品类补货。"),
        ("汽配库存补充", "维修网点需要预测零部件使用量，在高持有成本下制定订购计划。"),
        ("酒店布草库存", "酒店需要根据入住波动预测布草消耗并安排安全库存。"),
        ("季节性服装备货", "服装门店需要结合季节和折扣预测销量，控制滞销库存。"),
        ("社区团购集单", "社区团购站点需要预测次日订单并在采购预算内确定集单数量。"),
    ]
    title_prefix, background = contexts[idx % len(contexts)]
    n_items = 18 + idx % 5
    n_days = 120
    start = date(2025, 1, 1)

    items = []
    history = []
    future = []
    for item_idx in range(n_items):
        item_id = f"SKU{idx + 1:02d}_{item_idx + 1:03d}"
        category = ["饮料", "零食", "日用品", "生鲜", "冷冻"][item_idx % 5]
        unit_cost = money(RNG.uniform(3.0, 42.0))
        unit_price = money(unit_cost * RNG.uniform(1.18, 1.95))
        holding_cost = money(RNG.uniform(0.03, 0.25) * unit_cost)
        stock_space = round(RNG.uniform(0.3, 2.4), 2)
        shelf_life = RNG.randint(2, 30) if category in {"生鲜", "冷冻"} else RNG.randint(20, 180)
        base = RNG.uniform(8, 55)
        trend = RNG.uniform(-0.03, 0.08)
        items.append({
            "item_id": item_id,
            "category": category,
            "unit_cost": unit_cost,
            "unit_price": unit_price,
            "holding_cost": holding_cost,
            "stock_space": stock_space,
            "shelf_life_days": shelf_life,
            "current_stock": RNG.randint(5, 100),
            "min_display_stock": RNG.randint(2, 12),
        })
        for day in range(n_days):
            dt = start + timedelta(days=day)
            weekday = dt.weekday()
            promo = 1 if RNG.random() < (0.12 + 0.08 * (weekday >= 5)) else 0
            holiday = 1 if day in {0, 1, 2, 30, 31, 60, 90} else 0
            temperature = round(18 + 10 * math.sin(day / 18) + RNG.gauss(0, 2.2), 1)
            demand = base * (1 + 0.15 * (weekday >= 5)) * (1 + 0.22 * promo) * (1 + 0.18 * holiday)
            demand += trend * day + 0.12 * temperature + RNG.gauss(0, 4)
            history.append({
                "date": dt.isoformat(),
                "item_id": item_id,
                "weekday": weekday,
                "is_weekend": int(weekday >= 5),
                "is_holiday": holiday,
                "promotion": promo,
                "temperature": temperature,
                "sales_qty": max(0, int(round(demand))),
            })
        for day in range(n_days, n_days + 14):
            dt = start + timedelta(days=day)
            weekday = dt.weekday()
            future.append({
                "date": dt.isoformat(),
                "item_id": item_id,
                "weekday": weekday,
                "is_weekend": int(weekday >= 5),
                "is_holiday": 1 if day in {120, 121} else 0,
                "promotion": 1 if RNG.random() < 0.18 else 0,
                "temperature": round(18 + 10 * math.sin(day / 18) + RNG.gauss(0, 2.2), 1),
            })

    budget = int(sum(row["unit_cost"] * row["current_stock"] for row in items) * RNG.uniform(1.8, 2.8))
    capacity = round(sum(row["stock_space"] * (row["current_stock"] + 20) for row in items) * RNG.uniform(0.75, 0.95), 1)
    constraints_rows = [{
        "budget": budget,
        "storage_capacity": capacity,
        "service_level_target": round(RNG.uniform(0.88, 0.96), 2),
        "max_order_per_item": 180 + idx * 3,
        "planning_horizon_days": 14,
    }]

    history_path = task_dir / "data" / "sales_history.csv"
    items_path = task_dir / "data" / "items.csv"
    future_path = task_dir / "data" / "future_context.csv"
    constraints_path = task_dir / "data" / "constraints.csv"
    write_csv(history_path, history)
    write_csv(items_path, items)
    write_csv(future_path, future)
    write_csv(constraints_path, constraints_rows)

    return make_problem_record(
        problem_id,
        f"{title_prefix}：销量预测与补货优化 {idx + 1}",
        "predict_then_optimize",
        background,
        "基于历史销量训练需求预测模型，预测未来 14 天每个 SKU 的需求量；在预算、库容和单品订购上限约束下，决定各 SKU 的订购数量，使预期利润最大且缺货风险尽可能低。",
        [
            {"path": relative(history_path), "description": "历史日销量与影响因素，sales_qty 为训练目标。"},
            {"path": relative(items_path), "description": "商品成本、售价、库存、空间占用和保质期。"},
            {"path": relative(future_path), "description": "未来 14 天已知日历、促销和温度特征。"},
            {"path": relative(constraints_path), "description": "预算、库容、服务水平和订购上限。"},
        ],
        [
            "总订购成本不得超过 budget。",
            "补货后占用空间不得超过 storage_capacity。",
            "每个 SKU 的订购量必须为非负整数，且不超过 max_order_per_item。",
            "建议使用预测需求的分位数或安全库存思想控制缺货风险。",
        ],
        [
            "输出未来 14 天每个 SKU 的需求预测。",
            "输出每个 SKU 的订购量、预期销售量、预期利润和缺货量。",
            "验证预算、库容、单品上限和服务水平是否满足。",
        ],
        {
            "sales_qty": "历史实际销量，预测目标。",
            "promotion": "是否促销，1 表示促销。",
            "current_stock": "当前库存。",
            "stock_space": "单件商品占用仓储空间。",
            "service_level_target": "目标服务水平。",
        },
        target_column="sales_qty",
        split_policy="按日期划分训练集和验证集，禁止随机打乱造成时间泄漏。",
    )


def gen_tabular_ml(problem_id: str, idx: int, task_dir: Path) -> Dict[str, object]:
    contexts = [
        ("客户流失预测", "平台希望识别未来可能流失的客户，用于制定精细化运营策略。", "classification", "churn"),
        ("贷款违约识别", "风控团队需要根据申请人与历史行为特征识别高风险申请。", "classification", "default"),
        ("设备故障预测", "运维团队希望提前识别未来一周可能故障的设备。", "classification", "failure"),
        ("房源租金估计", "运营团队需要估计房源合理租金，用于辅助定价。", "regression", "rent_price"),
        ("交易欺诈识别", "支付平台需要根据账户与行为特征识别高风险交易。", "classification", "fraud"),
        ("营销转化预测", "营销团队需要预测客户是否会响应当前活动。", "classification", "conversion"),
        ("患者再入院预测", "医疗运营团队希望识别短期内可能再次入院的患者。", "classification", "readmission"),
        ("订单取消预测", "履约团队需要提前识别可能取消的订单。", "classification", "cancellation"),
        ("产品缺陷识别", "质检团队需要根据生产记录判断产品是否存在缺陷。", "classification", "defect"),
        ("配送时长估计", "物流团队需要估计订单从出库到送达所需时间。", "regression", "delivery_minutes"),
        ("建筑能耗预测", "能源管理团队需要预测建筑下一周期的能源消耗。", "regression", "energy_usage"),
        ("客户价值估计", "运营团队需要估计客户未来周期的贡献价值。", "regression", "customer_value"),
    ]
    title_prefix, background, ml_type, target = contexts[idx % len(contexts)]
    n = 650 + 35 * idx
    rows = []
    for i in range(n):
        age = RNG.randint(18, 72)
        tenure = RNG.randint(0, 96)
        income = max(2000, int(RNG.gauss(9500, 4300)))
        usage = max(0, round(RNG.gauss(45, 18), 2))
        complaints = max(0, int(RNG.gauss(1.2, 1.4)))
        late_payments = max(0, int(RNG.gauss(0.8, 1.2)))
        region = ["north", "east", "south", "west", "central"][i % 5]
        plan_level = ["basic", "standard", "premium"][RNG.randrange(3)]
        missing_flag = 1 if RNG.random() < 0.04 else 0
        income_value = "" if missing_flag and RNG.random() < 0.5 else income
        if ml_type == "classification":
            z = (
                -1.3
                + 0.04 * complaints
                + 0.035 * late_payments
                - 0.018 * tenure
                - 0.000035 * income
                + 0.018 * (age > 55)
                - 0.012 * usage
                + (0.35 if plan_level == "basic" else -0.2 if plan_level == "premium" else 0)
                + RNG.gauss(0, 0.45)
            )
            prob = 1 / (1 + math.exp(-z))
            y = int(RNG.random() < prob)
        else:
            location_effect = {"north": 300, "east": 550, "south": 180, "west": 260, "central": 100}[region]
            area = max(20, round(RNG.gauss(72, 28), 1))
            rooms = max(1, min(5, int(area // 25) + RNG.randint(0, 1)))
            subway_dist = max(0.1, round(RNG.expovariate(1 / 2.2), 2))
            y = money(850 + 58 * area + 420 * rooms - 180 * subway_dist + location_effect + RNG.gauss(0, 450))
            usage = area
            complaints = rooms
            late_payments = round(subway_dist, 2)
        rows.append({
            "sample_id": f"S{idx + 1:02d}_{i + 1:05d}",
            "age": age,
            "tenure_months": tenure,
            "monthly_income": income_value,
            "usage_score_or_area": usage,
            "complaints_or_rooms": complaints,
            "late_payments_or_subway_km": late_payments,
            "region": region,
            "plan_level": plan_level,
            "has_missing_income": missing_flag,
            target: y,
        })

    train_rows = rows[: int(n * 0.8)]
    test_rows = rows[int(n * 0.8):]
    train_path = task_dir / "data" / "train.csv"
    test_path = task_dir / "data" / "test.csv"
    write_csv(train_path, train_rows)
    write_csv(test_path, test_rows)

    metric = "AUC 和 F1" if ml_type == "classification" else "MAE 和 RMSE"
    return make_problem_record(
        problem_id,
        f"{title_prefix}：表格特征建模 {idx + 1}",
        "tabular_ml",
        background,
        f"基于训练数据构建表格机器学习模型，预测字段 `{target}`；完成缺失值处理、类别变量编码、特征选择和模型评估，并在测试集上输出预测结果。核心评价指标为 {metric}。",
        [
            {"path": relative(train_path), "description": "训练数据，包含目标字段。"},
            {"path": relative(test_path), "description": "测试数据，也保留目标字段用于本地验证。"},
        ],
        [
            "训练和测试处理流程必须一致。",
            "不得使用 sample_id 作为直接预测特征。",
            "需要报告至少一个简单基线模型与一个改进模型。",
        ],
        [
            "输出清洗后的特征列表和缺失值处理方式。",
            "输出交叉验证结果、测试集指标和预测文件。",
            "解释最重要的 5 个特征及其可能含义。",
        ],
        {
            target: "预测目标字段。",
            "monthly_income": "月收入，部分样本故意设置缺失。",
            "region": "地区类别变量。",
            "plan_level": "客户套餐或等级类别。",
            "usage_score_or_area": "不同场景下表示使用活跃度或面积。",
        },
        target_column=target,
        split_policy="train.csv 用于训练和交叉验证，test.csv 用于最终验证。",
    )


def gen_combinatorial(problem_id: str, idx: int, task_dir: Path) -> Dict[str, object]:
    contexts = [
        ("项目组合选择", "团队需要在预算、人力和风险限制下选择最值得执行的一组项目。"),
        ("广告投放组合", "运营部门需要从多个投放方案中选择组合，以最大化预期转化收益。"),
        ("设备采购组合", "工厂需要在预算和空间限制下采购设备，提高产能。"),
        ("公益物资装箱", "仓库需要选择物资装入车辆，使救援效益最大。"),
        ("研发课题立项", "研究部门需要在经费和人员限制下选择课题组合。"),
        ("门店选址组合", "零售企业需要从候选地点中选择一组新门店。"),
        ("课程资源配置", "学院需要在教师工时和教室容量内选择课程方案。"),
        ("云服务实例采购", "技术团队需要在预算和容量需求下选择云资源实例。"),
        ("供应商组合选择", "采购部门需要平衡成本、风险与覆盖品类选择供应商。"),
        ("投资标的筛选", "投资团队需要在资金和风险限制下选择资产组合。"),
        ("应急项目排序", "管理部门需要选择能够覆盖关键区域的应急项目。"),
        ("展会活动组合", "市场团队需要在预算和人力内选择活动以最大化预期影响。"),
    ]
    title_prefix, background = contexts[idx % len(contexts)]
    n = 38 + idx
    rows = []
    for i in range(n):
        cost = RNG.randint(8, 110)
        labor = RNG.randint(1, 16)
        space = RNG.randint(1, 12)
        risk = round(RNG.uniform(0.05, 0.55), 2)
        value = int(cost * RNG.uniform(1.2, 3.6) + labor * RNG.uniform(4, 15) - risk * 30)
        group = ["A", "B", "C", "D"][i % 4]
        rows.append({
            "item_id": f"ITEM{idx + 1:02d}_{i + 1:03d}",
            "group": group,
            "cost": cost,
            "labor_hours": labor,
            "space_units": space,
            "risk_score": risk,
            "expected_value": value,
            "must_choose": 1 if i == 0 and idx % 3 == 0 else 0,
        })

    budgets = [{
        "budget": int(sum(r["cost"] for r in rows) * RNG.uniform(0.28, 0.38)),
        "labor_limit": int(sum(r["labor_hours"] for r in rows) * RNG.uniform(0.30, 0.42)),
        "space_limit": int(sum(r["space_units"] for r in rows) * RNG.uniform(0.30, 0.42)),
        "max_avg_risk": round(RNG.uniform(0.25, 0.38), 2),
        "min_groups_covered": 3,
        "max_items_selected": RNG.randint(10, 18),
    }]
    items_path = task_dir / "data" / "items.csv"
    constraints_path = task_dir / "data" / "constraints.csv"
    write_csv(items_path, rows)
    write_csv(constraints_path, budgets)

    return make_problem_record(
        problem_id,
        f"{title_prefix}：0-1组合优化 {idx + 1}",
        "combinatorial_optimization",
        background,
        "从候选项目/物品中选择一个子集，使 expected_value 总和最大，同时满足预算、人力、空间、平均风险、覆盖组别和最多选择数量等约束。",
        [
            {"path": relative(items_path), "description": "候选项目/物品及其成本、资源消耗、风险和收益。"},
            {"path": relative(constraints_path), "description": "全局预算和资源约束。"},
        ],
        [
            "cost 总和不得超过 budget。",
            "labor_hours 总和不得超过 labor_limit。",
            "space_units 总和不得超过 space_limit。",
            "被选项目的平均 risk_score 不得超过 max_avg_risk。",
            "至少覆盖 min_groups_covered 个不同 group。",
            "must_choose=1 的项目必须被选。",
        ],
        [
            "输出每个 item_id 是否被选择。",
            "输出目标函数值、资源使用量和所有约束的满足情况。",
            "至少给出一个贪心基线和一个优化/局部搜索方案。",
        ],
        {
            "expected_value": "选择该项目带来的预期收益或效益。",
            "cost": "预算消耗。",
            "labor_hours": "人力工时消耗。",
            "risk_score": "风险分数，越高风险越大。",
            "must_choose": "是否强制选择。",
        },
    )


def gen_routing(problem_id: str, idx: int, task_dir: Path) -> Dict[str, object]:
    contexts = [
        ("城市配送路径", "配送中心需要为多个客户点安排车辆路径。"),
        ("巡检路线规划", "运维团队需要从基地出发完成站点巡检。"),
        ("冷链运输安排", "冷链车辆需要在时间窗内完成门店配送。"),
        ("应急物资分发", "救援中心需要覆盖多个需求点并控制总路程。"),
        ("快递末端配送", "快递站需要为多个社区安排车辆访问顺序。"),
        ("医疗样本转运", "检验中心需要在时限内完成样本收集与转运。"),
        ("校车接送规划", "学校需要安排车辆覆盖学生站点并控制载客量。"),
        ("垃圾清运路线", "环卫中心需要安排车辆依次服务多个收集点。"),
        ("移动充电服务", "服务车辆需要访问多个低电量设备并返回基地。"),
        ("图书馆配送", "中心馆需要向多个分馆配送图书并控制车辆容量。"),
        ("灾后道路巡查", "巡查队需要在时间窗内覆盖多个受损路段节点。"),
        ("社区餐食配送", "餐食配送车辆需要按承诺时段服务多个社区。"),
    ]
    title_prefix, background = contexts[idx % len(contexts)]
    n_customers = 18 + idx % 7
    depot_x, depot_y = 50.0, 50.0
    nodes = [{
        "node_id": "DEPOT",
        "x": depot_x,
        "y": depot_y,
        "demand": 0,
        "service_time": 0,
        "ready_time": 0,
        "due_time": 480,
    }]
    for i in range(n_customers):
        x = round(RNG.uniform(5, 95), 2)
        y = round(RNG.uniform(5, 95), 2)
        ready = RNG.randint(0, 240)
        nodes.append({
            "node_id": f"C{idx + 1:02d}_{i + 1:03d}",
            "x": x,
            "y": y,
            "demand": RNG.randint(1, 12),
            "service_time": RNG.randint(5, 20),
            "ready_time": ready,
            "due_time": ready + RNG.randint(90, 220),
        })
    vehicles = []
    for k in range(3 + idx % 3):
        vehicles.append({
            "vehicle_id": f"V{k + 1}",
            "capacity": RNG.randint(35, 55),
            "fixed_cost": RNG.randint(80, 180),
            "cost_per_distance": round(RNG.uniform(1.0, 2.4), 2),
            "max_route_time": RNG.randint(300, 480),
        })
    edges = []
    for a in nodes:
        for b in nodes:
            if a["node_id"] == b["node_id"]:
                continue
            dist = math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))
            travel = round(dist * RNG.uniform(1.05, 1.35), 2)
            edges.append({
                "from_node": a["node_id"],
                "to_node": b["node_id"],
                "distance": round(dist, 2),
                "travel_time": travel,
            })

    nodes_path = task_dir / "data" / "nodes.csv"
    edges_path = task_dir / "data" / "edges.csv"
    vehicles_path = task_dir / "data" / "vehicles.csv"
    write_csv(nodes_path, nodes)
    write_csv(edges_path, edges)
    write_csv(vehicles_path, vehicles)

    return make_problem_record(
        problem_id,
        f"{title_prefix}：车辆路径与网络优化 {idx + 1}",
        "routing_network",
        background,
        "以 DEPOT 为起终点，为所有客户点设计车辆路径；在车辆容量、客户时间窗和最大路线时间约束下，最小化固定车辆成本与行驶成本之和。",
        [
            {"path": relative(nodes_path), "description": "配送/巡检节点，包含坐标、需求、服务时间和时间窗。"},
            {"path": relative(edges_path), "description": "节点间距离和行驶时间。"},
            {"path": relative(vehicles_path), "description": "车辆容量、固定成本、单位距离成本和路线时长上限。"},
        ],
        [
            "每个客户节点必须且只能被服务一次。",
            "每条路径必须从 DEPOT 出发并回到 DEPOT。",
            "单车服务需求总量不得超过 capacity。",
            "到达客户的时间应位于 ready_time 与 due_time 之间；若违反需计入惩罚。",
            "每辆车总路线时间不得超过 max_route_time。",
        ],
        [
            "输出每辆车的节点访问顺序。",
            "输出总距离、总成本、容量违反数、时间窗违反数和覆盖率。",
            "至少比较最近邻基线与改进启发式/优化方法。",
        ],
        {
            "demand": "客户需求量。",
            "service_time": "在客户点服务耗时。",
            "ready_time": "最早可服务时间，单位为分钟。",
            "due_time": "最晚可服务时间，单位为分钟。",
            "travel_time": "边的行驶时间，单位为分钟。",
        },
    )


def gen_scheduling(problem_id: str, idx: int, task_dir: Path) -> Dict[str, object]:
    contexts = [
        ("工厂订单排程", "生产车间需要安排订单在多台机器上的加工顺序。"),
        ("维修任务排班", "维修中心需要把任务分配给不同技能的工位。"),
        ("实验室设备预约", "实验室需要安排样品在多台设备上的检测顺序。"),
        ("客服班次排程", "服务团队需要根据需求安排员工班次。"),
        ("印刷工序排程", "印刷车间需要安排不同材质订单经过多道设备工序。"),
        ("手术室任务安排", "医院需要在资源可用时间内安排多阶段手术任务。"),
        ("云计算作业调度", "计算平台需要把多阶段作业安排到有限计算资源。"),
        ("物流分拣排程", "分拣中心需要安排批次在不同设备上的处理顺序。"),
        ("轨道检修计划", "维护部门需要在有限设备窗口内安排检修工序。"),
        ("食品加工批次", "加工厂需要考虑产品切换时间安排生产批次。"),
        ("影视渲染任务", "渲染农场需要安排镜头任务使用不同计算节点。"),
        ("检测认证排程", "认证中心需要安排样品经过多类检测设备。"),
    ]
    title_prefix, background = contexts[idx % len(contexts)]
    n_jobs = 18 + idx % 6
    n_machines = 4 + idx % 3
    machines = []
    for m in range(n_machines):
        machines.append({
            "machine_id": f"M{m + 1}",
            "available_from": 0,
            "available_to": 600 + RNG.randint(0, 180),
            "hourly_cost": RNG.randint(60, 160),
        })
    jobs = []
    operations = []
    for j in range(n_jobs):
        due = RNG.randint(180, 760)
        priority = RNG.randint(1, 5)
        release = RNG.randint(0, 120)
        jobs.append({
            "job_id": f"J{idx + 1:02d}_{j + 1:03d}",
            "release_time": release,
            "due_time": due,
            "priority": priority,
            "late_penalty_per_min": priority * RNG.randint(2, 8),
        })
        route_len = RNG.randint(2, min(4, n_machines))
        route = RNG.sample([m["machine_id"] for m in machines], route_len)
        for seq, machine_id in enumerate(route, start=1):
            operations.append({
                "job_id": f"J{idx + 1:02d}_{j + 1:03d}",
                "operation_id": f"O{seq}",
                "sequence": seq,
                "machine_id": machine_id,
                "processing_time": RNG.randint(15, 95),
                "setup_family": ["A", "B", "C"][RNG.randrange(3)],
            })
    setup_rows = []
    for m in machines:
        for from_family in ["A", "B", "C"]:
            for to_family in ["A", "B", "C"]:
                setup_rows.append({
                    "machine_id": m["machine_id"],
                    "from_family": from_family,
                    "to_family": to_family,
                    "setup_time": 0 if from_family == to_family else RNG.randint(4, 18),
                })

    machines_path = task_dir / "data" / "machines.csv"
    jobs_path = task_dir / "data" / "jobs.csv"
    operations_path = task_dir / "data" / "operations.csv"
    setup_path = task_dir / "data" / "setup_times.csv"
    write_csv(machines_path, machines)
    write_csv(jobs_path, jobs)
    write_csv(operations_path, operations)
    write_csv(setup_path, setup_rows)

    return make_problem_record(
        problem_id,
        f"{title_prefix}：资源约束排程 {idx + 1}",
        "scheduling_resource",
        background,
        "为所有 job 的 operation 安排开始时间和机器加工顺序，满足工序先后关系、机器互斥和释放时间约束，最小化加权延期与完工时间的综合目标。",
        [
            {"path": relative(machines_path), "description": "机器/资源可用时间和成本。"},
            {"path": relative(jobs_path), "description": "订单释放时间、交期、优先级和延期惩罚。"},
            {"path": relative(operations_path), "description": "每个订单的工序顺序、机器要求、加工时间和切换族。"},
            {"path": relative(setup_path), "description": "同一机器上不同 setup_family 切换所需时间。"},
        ],
        [
            "同一 job 的 operation 必须按 sequence 顺序加工。",
            "同一 machine 任意时刻最多加工一个 operation。",
            "operation 开始时间不得早于所属 job 的 release_time。",
            "同一机器相邻任务若 setup_family 不同，需要加入 setup_time。",
            "建议目标函数同时考虑 makespan 和加权总延期。",
        ],
        [
            "输出每个 operation 的开始时间、结束时间和机器顺序。",
            "输出 makespan、总延期、加权延期、机器利用率和冲突数。",
            "生成可复现的排程校验代码。",
        ],
        {
            "release_time": "订单最早可开始时间，单位分钟。",
            "due_time": "订单交期，单位分钟。",
            "processing_time": "工序加工时长，单位分钟。",
            "setup_family": "切换时间所属类别。",
            "late_penalty_per_min": "每延迟一分钟的惩罚权重。",
        },
    )


GENERATORS = [
    ("predict_then_optimize", gen_predict_then_optimize),
    ("tabular_ml", gen_tabular_ml),
    ("combinatorial_optimization", gen_combinatorial),
    ("routing_network", gen_routing),
    ("scheduling_resource", gen_scheduling),
]


def build_readme(records: Sequence[Dict[str, object]]) -> str:
    counts = {
        category_id: sum(r["category_id"] == category_id for r in records)
        for category_id in CATEGORIES
    }
    lines = [
        "# 本地化 AutoML + 运筹优化 Agent 训练题集",
        "",
        "本目录包含 60 道中文数学建模/机器学习题。数据为合成数据，但字段结构、噪声、缺失值和约束设计尽量贴近真实表格建模与运筹优化流程。",
        "",
        "每道题包含：",
        "",
        "- `problem.json`：中文题面、目标、约束、数据字典、建议方法、验证指标。",
        "- `data/*.csv`：本题可直接读取的输入数据。",
        "",
        "类别分布：",
        "",
    ]
    for cid, meta in CATEGORIES.items():
        lines.append(f"- `{cid}`：{meta['name']}，{counts[cid]} 道。")
    lines.extend([
        "",
        "推荐 Agent 流程：",
        "",
        "1. 读取 `problem.json` 理解目标与约束。",
        "2. 加载 `data/*.csv`，完成数据质量检查。",
        "3. 自动选择预测、分类、回归或优化建模流程。",
        "4. 执行代码，输出预测/优化结果。",
        "5. 校验约束、计算指标并生成中文报告。",
        "",
        "总清单见 `TASK_MANIFEST.json` 和 `TASK_MANIFEST.csv`。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ensure_dir(ROOT)
    records: List[Dict[str, object]] = []
    manifest_rows: List[Dict[str, object]] = []
    problem_counter = 1

    for category_id, generator in GENERATORS:
        for idx in range(CATEGORIES[category_id]["count"]):
            problem_id = f"LAO_{problem_counter:03d}"
            task_dir = ROOT / "problems" / problem_id
            ensure_dir(task_dir / "data")
            record = generator(problem_id, idx, task_dir)
            problem_path = task_dir / "problem.json"
            write_json(problem_path, record)
            records.append(record)
            manifest_rows.append({
                "problem_id": problem_id,
                "title": record["title"],
                "category_id": category_id,
                "category_name": record["category_name"],
                "problem_path": relative(problem_path),
                "data_file_count": len(record["dataset_files"]),
                "target_column": record.get("target_column") or "",
            })
            problem_counter += 1

    manifest = {
        "name": "local_automl_or_tasks",
        "language": "zh-CN",
        "problem_count": len(records),
        "category_counts": {
            category_id: sum(r["category_id"] == category_id for r in records)
            for category_id in CATEGORIES
        },
        "categories": CATEGORIES,
        "problems": manifest_rows,
    }
    write_json(ROOT / "TASK_MANIFEST.json", manifest)
    write_csv(ROOT / "TASK_MANIFEST.csv", manifest_rows)
    (ROOT / "README.md").write_text(build_readme(records), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(ROOT),
        "problem_count": len(records),
        "category_counts": manifest["category_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
