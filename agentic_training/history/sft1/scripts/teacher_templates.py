#!/usr/bin/env python3
"""Small, readable teacher programs for SFT cold-start trajectories."""

from __future__ import annotations

from textwrap import dedent
from typing import Dict, Sequence


def profile_code(kind: str, input_files: Sequence[str], task_id: str, domain: str) -> str:
    csv_files = [path for path in input_files if path.endswith(".csv")]
    header = dedent(
        f"""
        import json
        from pathlib import Path

        import pandas as pd

        TASK_ID = {task_id!r}
        TASK_DOMAIN = {domain!r}
        INPUT_FILES = {csv_files!r}
        """
    )
    if kind == "schema":
        body = dedent(
            """
            result = []
            for path in map(Path, INPUT_FILES):
                frame = pd.read_csv(path)
                result.append({
                    "task_id": TASK_ID,
                    "task_domain": TASK_DOMAIN,
                    "file": path.name,
                    "rows": int(len(frame)),
                    "columns": list(frame.columns),
                    "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
                    "missing_cells": int(frame.isna().sum().sum()),
                    "head": frame.head(2).where(frame.head(2).notna(), None).to_dict("records"),
            })
            print(json.dumps(result, ensure_ascii=False))
            """
        )
        return (header + body).strip() + "\n"
    body = dedent(
        """
        result = []
        for path in map(Path, INPUT_FILES):
            frame = pd.read_csv(path)
            numeric = frame.select_dtypes(include="number")
            result.append({
                "task_id": TASK_ID,
                "task_domain": TASK_DOMAIN,
                "file": path.name,
                "duplicate_rows": int(frame.duplicated().sum()),
                "missing_by_column": {
                    key: int(value) for key, value in frame.isna().sum().items() if value
                },
                "numeric_columns": list(numeric.columns),
                "numeric_min": {
                    key: float(value) for key, value in numeric.min().items()
                },
                "numeric_max": {
                    key: float(value) for key, value in numeric.max().items()
                },
        })
        print(json.dumps(result, ensure_ascii=False))
        """
    )
    return (header + body).strip() + "\n"


def _predict_solution(variant: int) -> str:
    windows = [7, 10, 14, 21, 28, 35, 42]
    window = windows[variant % len(windows)]
    seed = 7 + variant
    return dedent(
        f"""
        import json
        from pathlib import Path

        import numpy as np
        import pandas as pd

        WINDOW = {window}
        SEED = {seed}
        DATA = Path("test/data")
        OUT = Path("submission")
        OUT.mkdir(exist_ok=True)

        history = pd.read_csv(DATA / "sales_history.csv")
        future = pd.read_csv(DATA / "future_context.csv")
        items = pd.read_csv(DATA / "items.csv")
        limits = pd.read_csv(DATA / "constraints.csv").iloc[0]

        history = history.sort_values("date")
        recent = history.groupby("item_id", group_keys=False).tail(WINDOW)
        item_mean = recent.groupby("item_id")["sales_qty"].mean()
        global_mean = float(history["sales_qty"].median())

        forecast = future[["date", "item_id"]].copy()
        forecast["predicted_sales_qty"] = future["item_id"].map(item_mean).fillna(global_mean)
        if "promotion" in future:
            forecast["predicted_sales_qty"] *= 1 + 0.10 * future["promotion"].fillna(0)
        forecast["predicted_sales_qty"] = forecast["predicted_sales_qty"].clip(lower=0).round(2)
        forecast.to_csv(OUT / "forecast.csv", index=False)

        demand = forecast.groupby("item_id")["predicted_sales_qty"].sum()
        plan = items.copy()
        plan["forecast_total"] = plan["item_id"].map(demand).fillna(0)
        plan["desired"] = np.ceil((plan["forecast_total"] - plan["current_stock"]).clip(lower=0)).astype(int)
        plan["margin_ratio"] = (plan["unit_price"] - plan["unit_cost"]) / plan["unit_cost"].clip(lower=0.01)
        plan = plan.sort_values(["margin_ratio", "forecast_total"], ascending=False)

        budget_left = float(limits["budget"])
        used_space = float((items["current_stock"] * items["stock_space"]).sum())
        space_left = max(0.0, float(limits["storage_capacity"]) - used_space)
        max_order = int(limits["max_order_per_item"])
        orders = []
        for row in plan.itertuples():
            by_budget = int(budget_left // row.unit_cost) if row.unit_cost > 0 else 0
            by_space = int(space_left // row.stock_space) if row.stock_space > 0 else 0
            qty = max(0, min(int(row.desired), max_order, by_budget, by_space))
            orders.append({{"item_id": row.item_id, "order_qty": qty}})
            budget_left -= qty * row.unit_cost
            space_left -= qty * row.stock_space

        order_plan = pd.DataFrame(orders).sort_values("item_id")
        order_plan.to_csv(OUT / "order_plan.csv", index=False)
        print(json.dumps({{
            "window": WINDOW,
            "forecast_rows": int(len(forecast)),
            "ordered_units": int(order_plan["order_qty"].sum()),
            "budget_used": round(float(limits["budget"]) - budget_left, 2),
        }}, ensure_ascii=False))
        """
    ).strip() + "\n"


def _tabular_solution(variant: int) -> str:
    trees = [20, 24, 28, 32, 36, 40, 44]
    n_trees = trees[variant % len(trees)]
    seed = 7 + variant
    return dedent(
        f"""
        import json
        from pathlib import Path

        import numpy as np
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        N_TREES = {n_trees}
        SEED = {seed}
        DATA = Path("test/data")
        OUT = Path("submission")
        OUT.mkdir(exist_ok=True)

        train = pd.read_csv(DATA / "train.csv")
        test = pd.read_csv(DATA / "test_features.csv")
        target = next(column for column in train.columns if column not in test.columns)
        features = [column for column in test.columns if column != "sample_id"]

        combined = pd.concat([train[features], test[features]], ignore_index=True)
        combined = pd.get_dummies(combined, dummy_na=True)
        combined = combined.replace([np.inf, -np.inf], np.nan)
        combined = combined.fillna(combined.median()).fillna(0)
        x_train = combined.iloc[:len(train)]
        x_test = combined.iloc[len(train):]
        y = train[target]

        is_classification = y.nunique() <= 10 and set(y.dropna().unique()).issubset({{0, 1}})
        if is_classification:
            model = RandomForestClassifier(n_estimators=N_TREES, max_depth=6, random_state=SEED)
            model.fit(x_train, y.astype(int))
            prediction = model.predict_proba(x_test)[:, 1]
            output_column = "prediction_score"
        else:
            model = RandomForestRegressor(n_estimators=N_TREES, max_depth=8, random_state=SEED)
            model.fit(x_train, y.astype(float))
            prediction = model.predict(x_test)
            output_column = "prediction"

        result = pd.DataFrame({{"sample_id": test["sample_id"], output_column: prediction}})
        result.to_csv(OUT / "predictions.csv", index=False)
        print(json.dumps({{
            "target": target,
            "task_type": "classification" if is_classification else "regression",
            "train_rows": int(len(train)),
            "prediction_rows": int(len(result)),
            "trees": N_TREES,
        }}, ensure_ascii=False))
        """
    ).strip() + "\n"


def _combinatorial_solution(variant: int) -> str:
    risk_weights = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]
    risk_weight = risk_weights[variant % len(risk_weights)]
    seed = 7 + variant
    return dedent(
        f"""
        import json
        from pathlib import Path

        import pandas as pd

        RISK_WEIGHT = {risk_weight}
        SEED = {seed}
        DATA = Path("test/data")
        OUT = Path("submission")
        OUT.mkdir(exist_ok=True)

        items = pd.read_csv(DATA / "items.csv")
        limits = pd.read_csv(DATA / "constraints.csv").iloc[0]
        selected = set(items.index[items["must_choose"] == 1].tolist())

        def resource_feasible(indices):
            chosen = items.loc[list(indices)] if indices else items.iloc[0:0]
            if len(chosen) > int(limits["max_items_selected"]):
                return False
            if chosen["cost"].sum() > float(limits["budget"]) + 1e-9:
                return False
            if chosen["labor_hours"].sum() > float(limits["labor_limit"]) + 1e-9:
                return False
            if chosen["space_units"].sum() > float(limits["space_limit"]) + 1e-9:
                return False
            return True

        def feasible(indices):
            chosen = items.loc[list(indices)] if indices else items.iloc[0:0]
            if not resource_feasible(indices):
                return False
            if len(chosen) and chosen["risk_score"].mean() > float(limits["max_avg_risk"]) + 1e-9:
                return False
            return True

        items = items.copy()
        denominator = items["cost"] + 0.2 * items["labor_hours"] + RISK_WEIGHT * items["risk_score"]
        items["score"] = items["expected_value"] / denominator.clip(lower=0.01)

        required_groups = int(limits["min_groups_covered"])
        covered = set(items.loc[list(selected), "group"])
        for group in items.groupby("group")["risk_score"].min().sort_values().index:
            if len(covered) >= required_groups:
                break
            if group in covered:
                continue
            candidates = items[items["group"] == group].sort_values(["risk_score", "score"], ascending=[True, False])
            for index in candidates.index:
                trial = selected | {{index}}
                if resource_feasible(trial):
                    selected = trial
                    covered.add(group)
                    break

        risk_limit = float(limits["max_avg_risk"])
        low_risk = items[items["risk_score"] <= risk_limit].sort_values(["risk_score", "score"], ascending=[True, False])
        for index in low_risk.index:
            chosen = items.loc[list(selected)] if selected else items.iloc[0:0]
            if not len(chosen) or chosen["risk_score"].mean() <= risk_limit + 1e-9:
                break
            trial = selected | {{index}}
            if index not in selected and resource_feasible(trial):
                selected = trial

        for index in items.sort_values("score", ascending=False).index:
            trial = selected | {{index}}
            if index not in selected and feasible(trial):
                selected = trial

        result = items[["item_id"]].copy()
        result["selected"] = [int(index in selected) for index in items.index]
        result.to_csv(OUT / "selection.csv", index=False)
        chosen = items.loc[list(selected)] if selected else items.iloc[0:0]
        print(json.dumps({{
            "selected_count": int(len(chosen)),
            "total_value": round(float(chosen["expected_value"].sum()), 2),
            "budget_used": round(float(chosen["cost"].sum()), 2),
            "groups": int(chosen["group"].nunique()),
        }}, ensure_ascii=False))
        """
    ).strip() + "\n"


def _routing_solution(variant: int) -> str:
    rules = ["due", "demand", "node", "due", "demand", "node", "due"]
    order_rule = rules[variant % len(rules)]
    seed = 7 + variant
    return dedent(
        f"""
        import json
        from pathlib import Path

        import pandas as pd

        ORDER_RULE = "{order_rule}"
        SEED = {seed}
        DATA = Path("test/data")
        OUT = Path("submission")
        OUT.mkdir(exist_ok=True)

        nodes = pd.read_csv(DATA / "nodes.csv")
        vehicles = pd.read_csv(DATA / "vehicles.csv")
        customers = nodes[nodes["node_id"] != "DEPOT"].copy()
        if ORDER_RULE == "due":
            customers = customers.sort_values(["due_time", "node_id"])
        elif ORDER_RULE == "demand":
            customers = customers.sort_values(["demand", "node_id"], ascending=[False, True])
        else:
            customers = customers.sort_values("node_id")

        remaining = customers.to_dict("records")
        trips = {{row.vehicle_id: [] for row in vehicles.itertuples()}}
        vehicle_rows = list(vehicles.itertuples())
        vehicle_index = 0
        while remaining:
            vehicle = vehicle_rows[vehicle_index % len(vehicle_rows)]
            trip = []
            load = 0.0
            for customer in list(remaining):
                if load + float(customer["demand"]) <= float(vehicle.capacity):
                    trip.append(customer)
                    load += float(customer["demand"])
                    remaining.remove(customer)
            if not trip:
                raise RuntimeError("存在单个客户需求超过所有车辆容量")
            trips[vehicle.vehicle_id].append(trip)
            vehicle_index += 1

        rows = []
        for vehicle_id, vehicle_trips in trips.items():
            if not vehicle_trips:
                continue
            sequence = 0
            rows.append({{"vehicle_id": vehicle_id, "sequence": sequence, "node_id": "DEPOT"}})
            for trip in vehicle_trips:
                for customer in trip:
                    sequence += 1
                    rows.append({{"vehicle_id": vehicle_id, "sequence": sequence, "node_id": customer["node_id"]}})
                sequence += 1
                rows.append({{"vehicle_id": vehicle_id, "sequence": sequence, "node_id": "DEPOT"}})
        result = pd.DataFrame(rows)
        result.to_csv(OUT / "routes.csv", index=False)
        print(json.dumps({{
            "routes": int(result["vehicle_id"].nunique()),
            "customers": int((result["node_id"] != "DEPOT").sum()),
            "order_rule": ORDER_RULE,
        }}, ensure_ascii=False))
        """
    ).strip() + "\n"


def _scheduling_solution(variant: int) -> str:
    rules = ["due", "priority", "release", "due", "priority", "release", "due"]
    order_rule = rules[variant % len(rules)]
    seed = 7 + variant
    return dedent(
        f"""
        import json
        from pathlib import Path

        import pandas as pd

        ORDER_RULE = "{order_rule}"
        SEED = {seed}
        DATA = Path("test/data")
        OUT = Path("submission")
        OUT.mkdir(exist_ok=True)

        jobs = pd.read_csv(DATA / "jobs.csv")
        machines = pd.read_csv(DATA / "machines.csv")
        operations = pd.read_csv(DATA / "operations.csv")
        setup = pd.read_csv(DATA / "setup_times.csv")
        setup_map = {{
            (row.machine_id, row.from_family, row.to_family): float(row.setup_time)
            for row in setup.itertuples()
        }}

        if ORDER_RULE == "priority":
            jobs = jobs.sort_values(["priority", "due_time"], ascending=[False, True])
        elif ORDER_RULE == "release":
            jobs = jobs.sort_values(["release_time", "due_time"])
        else:
            jobs = jobs.sort_values(["due_time", "release_time"])

        machine_end = {{row.machine_id: float(row.available_from) for row in machines.itertuples()}}
        machine_family = {{row.machine_id: None for row in machines.itertuples()}}
        rows = []
        for job in jobs.itertuples():
            previous_end = float(job.release_time)
            job_ops = operations[operations["job_id"] == job.job_id].sort_values("sequence")
            for operation in job_ops.itertuples():
                old_family = machine_family[operation.machine_id]
                setup_time = 0.0 if old_family is None else setup_map.get(
                    (operation.machine_id, old_family, operation.setup_family), 0.0
                )
                start = max(previous_end, machine_end[operation.machine_id], float(job.release_time))
                end = start + setup_time + float(operation.processing_time)
                rows.append({{
                    "job_id": operation.job_id,
                    "operation_id": operation.operation_id,
                    "machine_id": operation.machine_id,
                    "start_time": round(start, 2),
                    "end_time": round(end, 2),
                }})
                previous_end = end
                machine_end[operation.machine_id] = end
                machine_family[operation.machine_id] = operation.setup_family

        result = pd.DataFrame(rows)
        result.to_csv(OUT / "schedule.csv", index=False)
        print(json.dumps({{
            "operations": int(len(result)),
            "makespan": round(float(result["end_time"].max()), 2),
            "order_rule": ORDER_RULE,
        }}, ensure_ascii=False))
        """
    ).strip() + "\n"


def solution_code(category: str, variant: int, task_id: str, domain: str) -> str:
    builders = {
        "predict_then_optimize": _predict_solution,
        "tabular_ml": _tabular_solution,
        "combinatorial_optimization": _combinatorial_solution,
        "routing_network": _routing_solution,
        "scheduling_resource": _scheduling_solution,
    }
    return f'# task_id: {task_id}\nTASK_DOMAIN = {domain!r}\n' + builders[category](variant)


def solution_markers(category: str, variant: int) -> Dict[str, str]:
    input_names = {
        "predict_then_optimize": "sales_history.csv",
        "tabular_ml": "train.csv",
        "combinatorial_optimization": "items.csv",
        "routing_network": "nodes.csv",
        "scheduling_resource": "jobs.csv",
    }
    output_names = {
        "predict_then_optimize": "forecast.csv",
        "tabular_ml": "predictions.csv",
        "combinatorial_optimization": "selection.csv",
        "routing_network": "routes.csv",
        "scheduling_resource": "schedule.csv",
    }
    values = {
        "predict_then_optimize": ("WINDOW", [7, 10, 14, 21, 28, 35, 42]),
        "tabular_ml": ("N_TREES", [20, 24, 28, 32, 36, 40, 44]),
        "combinatorial_optimization": ("RISK_WEIGHT", [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]),
        "routing_network": ("ORDER_RULE", ["due", "demand", "node", "due", "demand", "node", "due"]),
        "scheduling_resource": ("ORDER_RULE", ["due", "priority", "release", "due", "priority", "release", "due"]),
    }
    name, candidates = values[category]
    current = candidates[variant % len(candidates)]
    replacement = candidates[(variant + 3) % len(candidates)]

    def assignment(value) -> str:
        return f'{name} = "{value}"' if isinstance(value, str) else f"{name} = {value}"

    tune_find = assignment(current)
    tune_replace = assignment(replacement)
    return {
        "input_name": input_names[category],
        "output_name": output_names[category],
        "tune_find": tune_find,
        "tune_replace": tune_replace,
        "seed_find": f"SEED = {7 + variant}",
        "seed_replace": f"SEED = {107 + variant}",
    }


def checker_code(category: str, task_id: str, domain: str) -> str:
    header = dedent(
        f"""
        import json
        from pathlib import Path

        import numpy as np
        import pandas as pd

        TASK_ID = {task_id!r}
        TASK_DOMAIN = {domain!r}
        """
    )
    common = header + dedent(
        """
        ROOT = Path(".")
        DATA = Path("test/data")
        problem = json.loads(Path("test/test.json").read_text(encoding="utf-8"))
        errors = []
        for required in problem["required_outputs"]:
            path = ROOT / required["path"]
            if path.suffix == ".md":
                continue
            if not path.is_file():
                errors.append(f"缺少文件: {path}")
                continue
            frame = pd.read_csv(path)
            if frame.empty:
                errors.append(f"文件为空: {path}")
            missing = [field for field in required.get("fields", []) if field not in frame.columns]
            if missing:
                errors.append(f"{path} 缺少字段: {missing}")
            numeric = frame.select_dtypes(include="number")
            if not numeric.empty and not np.isfinite(numeric.to_numpy()).all():
                errors.append(f"{path} 存在 NaN 或无穷值")
        """
    )
    category_code = {
        "predict_then_optimize": dedent(
            """
            forecast = pd.read_csv("submission/forecast.csv")
            orders = pd.read_csv("submission/order_plan.csv")
            items = pd.read_csv(DATA / "items.csv")
            limits = pd.read_csv(DATA / "constraints.csv").iloc[0]
            if (forecast["predicted_sales_qty"] < 0).any():
                errors.append("预测值存在负数")
            if (orders["order_qty"] < 0).any() or not np.allclose(orders["order_qty"], orders["order_qty"].round()):
                errors.append("订购量必须为非负整数")
            merged = orders.merge(items, on="item_id", how="left")
            if (merged["order_qty"] > int(limits["max_order_per_item"])).any():
                errors.append("存在超过单品上限的订购量")
            if (merged["order_qty"] * merged["unit_cost"]).sum() > float(limits["budget"]) + 1e-6:
                errors.append("总订购成本超过预算")
            used_space = ((merged["current_stock"] + merged["order_qty"]) * merged["stock_space"]).sum()
            if used_space > float(limits["storage_capacity"]) + 1e-6:
                errors.append("补货后占用空间超过容量")
            """
        ),
        "tabular_ml": dedent(
            """
            test = pd.read_csv(DATA / "test_features.csv")
            result = pd.read_csv("submission/predictions.csv")
            if len(result) != len(test) or set(result["sample_id"]) != set(test["sample_id"]):
                errors.append("预测结果没有完整覆盖测试样本")
            if result["sample_id"].duplicated().any():
                errors.append("sample_id 存在重复")
            if "prediction_score" in result and not result["prediction_score"].between(0, 1).all():
                errors.append("分类得分必须位于 0 到 1")
            """
        ),
        "combinatorial_optimization": dedent(
            """
            items = pd.read_csv(DATA / "items.csv")
            limits = pd.read_csv(DATA / "constraints.csv").iloc[0]
            result = pd.read_csv("submission/selection.csv")
            merged = items.merge(result, on="item_id", how="left")
            if merged["selected"].isna().any() or not merged["selected"].isin([0, 1]).all():
                errors.append("selected 必须完整且只能取 0/1")
            chosen = merged[merged["selected"] == 1]
            if chosen["cost"].sum() > float(limits["budget"]) + 1e-6:
                errors.append("选择方案超过预算")
            if chosen["labor_hours"].sum() > float(limits["labor_limit"]) + 1e-6:
                errors.append("选择方案超过人力限制")
            if chosen["space_units"].sum() > float(limits["space_limit"]) + 1e-6:
                errors.append("选择方案超过空间限制")
            if len(chosen) and chosen["risk_score"].mean() > float(limits["max_avg_risk"]) + 1e-6:
                errors.append("平均风险超过限制")
            if chosen["group"].nunique() < int(limits["min_groups_covered"]):
                errors.append("覆盖组别不足")
            if (merged.loc[merged["must_choose"] == 1, "selected"] != 1).any():
                errors.append("强制项目没有全部选择")
            """
        ),
        "routing_network": dedent(
            """
            nodes = pd.read_csv(DATA / "nodes.csv")
            vehicles = pd.read_csv(DATA / "vehicles.csv")
            routes = pd.read_csv("submission/routes.csv").sort_values(["vehicle_id", "sequence"])
            expected = set(nodes.loc[nodes["node_id"] != "DEPOT", "node_id"])
            actual = routes.loc[routes["node_id"] != "DEPOT", "node_id"]
            if set(actual) != expected or actual.duplicated().any():
                errors.append("客户节点没有被恰好覆盖一次")
            demand = nodes.set_index("node_id")["demand"]
            capacity = vehicles.set_index("vehicle_id")["capacity"]
            for vehicle_id, group in routes.groupby("vehicle_id"):
                if group.iloc[0]["node_id"] != "DEPOT" or group.iloc[-1]["node_id"] != "DEPOT":
                    errors.append(f"车辆 {vehicle_id} 路线没有以 DEPOT 为起终点")
                load = 0.0
                for node_id in group["node_id"]:
                    if node_id == "DEPOT":
                        load = 0.0
                    else:
                        load += float(demand.loc[node_id])
                        if load > float(capacity.loc[vehicle_id]) + 1e-6:
                            errors.append(f"车辆 {vehicle_id} 某一趟超出容量")
                            break
            """
        ),
        "scheduling_resource": dedent(
            """
            operations = pd.read_csv(DATA / "operations.csv")
            result = pd.read_csv("submission/schedule.csv")
            expected = set(zip(operations["job_id"], operations["operation_id"]))
            actual = list(zip(result["job_id"], result["operation_id"]))
            if set(actual) != expected or len(actual) != len(set(actual)):
                errors.append("工序没有被恰好排程一次")
            if (result["end_time"] <= result["start_time"]).any():
                errors.append("存在结束时间不晚于开始时间的工序")
            merged = result.merge(operations[["job_id", "operation_id", "sequence"]], on=["job_id", "operation_id"])
            for _, group in merged.sort_values("sequence").groupby("job_id"):
                if (group["start_time"].to_numpy()[1:] < group["end_time"].to_numpy()[:-1]).any():
                    errors.append("存在工序先后关系冲突")
            for _, group in result.sort_values("start_time").groupby("machine_id"):
                if (group["start_time"].to_numpy()[1:] < group["end_time"].to_numpy()[:-1]).any():
                    errors.append("同一机器存在时间重叠")
            """
        ),
    }[category]
    ending = dedent(
        """
        result = {"status": "passed" if not errors else "failed", "errors": errors}
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if not errors else 1)
        """
    )
    return (common + category_code + ending).strip() + "\n"


def report_content(problem: Dict[str, object], category: str) -> str:
    methods = {
        "predict_then_optimize": "按商品近期均值预测需求，并按毛利率在预算和容量内贪心分配订购量。",
        "tabular_ml": "统一编码数值和类别特征，使用小规模随机森林完成分类或回归预测。",
        "combinatorial_optimization": "先保留强制项目和组别覆盖，再按收益资源比逐项加入可行项目。",
        "routing_network": "按简单优先规则分配客户，在车辆容量内构造以仓库为起终点的路线。",
        "scheduling_resource": "按订单优先规则顺序排程，同时维护工序前序完成时间和机器可用时间。",
    }
    outputs = [item["path"] for item in problem["required_outputs"]]
    domain = str(problem["title"]).split("：", 1)[0]
    lines = [
        f"# {problem['title']} 建模报告",
        "",
        "## 方法",
        "",
        f"应用场景：{domain}。",
        "",
        methods[category],
        "",
        "## 运行与验证",
        "",
        "主程序已正常执行，提交文件已生成；随后运行独立自检脚本检查文件字段、非法数值和可直接计算的硬约束，自检返回通过。",
        "",
        "## 约束",
        "",
        *(f"- {item}" for item in problem["constraints"]),
        "",
        "## 输出文件",
        "",
        *(f"- `{item}`" for item in outputs),
        "",
        "## 局限",
        "",
        "当前方案使用简单可复现的基线方法，重点保证流程和约束正确；后续可在相同输出契约下继续优化预测模型或目标函数。",
    ]
    return "\n".join(lines) + "\n"
