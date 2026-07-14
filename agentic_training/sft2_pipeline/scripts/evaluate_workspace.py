#!/usr/bin/env python3
"""Private family-aware evaluator. Its outputs must never enter model context."""

from __future__ import annotations

import csv
import json
import math
import heapq
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict


def rows(path: Path) -> list[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite number: {value}")
    return result


def boolean(value: Any) -> int:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n"}:
        return 0
    numeric = number(value)
    if numeric not in {0, 1}:
        raise ValueError(f"not a boolean value: {value}")
    return int(numeric)


def index(values: list[Dict[str, str]], key: str) -> Dict[str, Dict[str, str]]:
    return {row[key]: row for row in values}


def shortest_distance(edges: Dict[tuple[str, str], float], origin: str, destination: str) -> float:
    graph: Dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left, right), cost in edges.items():
        graph[left].append((right, cost))
    queue = [(0.0, origin)]
    best = {origin: 0.0}
    while queue:
        distance, node = heapq.heappop(queue)
        if node == destination:
            return distance
        if distance != best.get(node):
            continue
        for target, cost in graph[node]:
            candidate = distance + cost
            if candidate < best.get(target, math.inf):
                best[target] = candidate
                heapq.heappush(queue, (candidate, target))
    return math.inf


def required_schema(task_dir: Path, workspace: Path) -> list[str]:
    problem = json.loads((task_dir / "test/test.json").read_text(encoding="utf-8"))
    errors = []
    for spec in problem["required_outputs"]:
        path = workspace / spec["path"]
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing_or_empty:{spec['path']}")
            continue
        if path.suffix == ".csv":
            data = rows(path)
            if not data:
                errors.append(f"empty_csv:{spec['path']}")
                continue
            missing = [field for field in spec.get("fields", []) if field not in data[0]]
            if missing:
                errors.append(f"missing_fields:{spec['path']}:{','.join(missing)}")
    return errors


def evaluate_ml(task_dir: Path, workspace: Path, family: str) -> tuple[list[str], Dict[str, float]]:
    errors, metrics = [], {}
    if family == "tabular_regression":
        pred = index(rows(workspace / "submission/predictions.csv"), "sample_id")
        truth = rows(task_dir / "verifier/private/test_labels.csv")
        if set(pred) != {row["sample_id"] for row in truth}:
            errors.append("prediction_id_coverage")
        else:
            mse = sum((number(pred[row["sample_id"]]["prediction"]) - number(row["target_value"])) ** 2 for row in truth) / len(truth)
            metrics["rmse"] = math.sqrt(mse)
            train = rows(task_dir / "test/data/train.csv")
            mean = sum(number(row["target_value"]) for row in train) / len(train)
            baseline = math.sqrt(sum((mean - number(row["target_value"])) ** 2 for row in truth) / len(truth))
            metrics["baseline_rmse"] = baseline
            if metrics["rmse"] > baseline * 1.05:
                errors.append("regression_worse_than_mean_baseline")
    elif family == "binary_classification":
        pred = index(rows(workspace / "submission/predictions.csv"), "sample_id")
        truth = rows(task_dir / "verifier/private/test_labels.csv")
        if set(pred) != {row["sample_id"] for row in truth}:
            errors.append("prediction_id_coverage")
        else:
            loss = 0.0
            for row in truth:
                probability = number(pred[row["sample_id"]]["probability"])
                if not 0 <= probability <= 1:
                    errors.append("probability_range")
                    break
                probability = min(max(probability, 1e-8), 1 - 1e-8)
                y = int(row["label"])
                loss -= y * math.log(probability) + (1 - y) * math.log(1 - probability)
            metrics["log_loss"] = loss / len(truth)
    elif family == "multiclass_classification":
        pred = index(rows(workspace / "submission/predictions.csv"), "sample_id")
        truth = rows(task_dir / "verifier/private/test_labels.csv")
        allowed = {"low", "medium", "high"}
        if set(pred) != {row["sample_id"] for row in truth}:
            errors.append("prediction_id_coverage")
        else:
            correct = 0
            for row in truth:
                item = pred[row["sample_id"]]
                probs = [number(item[f"prob_{name}"]) for name in ("low", "medium", "high")]
                if item["predicted_class"] not in allowed or any(not 0 <= x <= 1 for x in probs) or abs(sum(probs) - 1) > 1e-3:
                    errors.append("multiclass_probability_schema")
                    break
                correct += item["predicted_class"] == row["class_label"]
            metrics["accuracy"] = correct / len(truth)
    elif family in {"time_series_forecasting", "forecast_inventory"}:
        filename = "forecast.csv"
        pred_rows = rows(workspace / f"submission/{filename}")
        truth = rows(task_dir / "verifier/private/future_truth.csv")
        if family == "time_series_forecasting":
            key = lambda row: (row["date_index"], row["series_id"])
            pred_field, truth_field = "predicted_value", "value"
        else:
            key = lambda row: (row["day"], row["item_id"])
            pred_field, truth_field = "predicted_sales_qty", "sales_qty"
        pred = {key(row): row for row in pred_rows}
        if set(pred) != {key(row) for row in truth}:
            errors.append("forecast_key_coverage")
        else:
            metrics["mae"] = sum(abs(number(pred[key(row)][pred_field]) - number(row[truth_field])) for row in truth) / len(truth)
    return errors, metrics


def evaluate_constraints(task_dir: Path, workspace: Path, family: str) -> tuple[list[str], Dict[str, float]]:
    errors, metrics = [], {}
    data = task_dir / "test/data"
    if family == "forecast_inventory":
        items = index(rows(data / "items.csv"), "item_id")
        plan = rows(workspace / "submission/order_plan.csv")
        constraints = rows(data / "constraints.csv")[0]
        if {row["item_id"] for row in plan} != set(items): errors.append("order_item_coverage")
        cost = space = 0.0
        for row in plan:
            qty = number(row["order_qty"])
            if qty < 0 or qty != int(qty) or qty > number(items[row["item_id"]]["max_order"]): errors.append("order_bounds_integer")
            cost += qty * number(items[row["item_id"]]["unit_cost"]); space += qty * number(items[row["item_id"]]["space"])
        if cost > number(constraints["budget"]) + 1e-6: errors.append("budget")
        if space > number(constraints["storage_capacity"]) + 1e-6: errors.append("storage")
        metrics.update(cost=cost, space=space)
    elif family == "knapsack_selection":
        items = index(rows(data / "items.csv"), "item_id"); chosen = rows(workspace / "submission/selection.csv"); c = rows(data / "constraints.csv")[0]
        if {row["item_id"] for row in chosen} != set(items): errors.append("selection_coverage")
        selected = []
        for row in chosen:
            value = boolean(row["selected"])
            if value == 1: selected.append(items[row["item_id"]])
        if sum(number(x["cost"]) for x in selected) > number(c["budget"]): errors.append("budget")
        if sum(number(x["labor"]) for x in selected) > number(c["labor_limit"]): errors.append("labor")
        if len(selected) > number(c["max_items"]): errors.append("max_items")
        if selected and sum(number(x["risk"]) for x in selected) / len(selected) > number(c["max_average_risk"]): errors.append("risk")
        if not set(c["required_groups"].split("|")) <= {x["group"] for x in selected}: errors.append("group_coverage")
        metrics["value"] = sum(number(x["value"]) for x in selected)
    elif family == "assignment_matching":
        workers = index(rows(data / "workers.csv"), "worker_id"); jobs = index(rows(data / "jobs.csv"), "job_id"); assigned = rows(workspace / "submission/assignment.csv")
        if Counter(row["job_id"] for row in assigned) != Counter({key: 1 for key in jobs}): errors.append("job_exact_coverage")
        counts = Counter(row["worker_id"] for row in assigned)
        for row in assigned:
            if row["worker_id"] not in workers or row["job_id"] not in jobs: errors.append("unknown_assignment_id"); continue
            if number(workers[row["worker_id"]]["skill"]) < number(jobs[row["job_id"]]["required_skill"]): errors.append("skill")
        if any(counts[key] > number(workers[key]["capacity"]) for key in counts if key in workers): errors.append("worker_capacity")
    elif family == "transportation_flow":
        supply = index(rows(data / "supply.csv"), "source_id"); demand = index(rows(data / "demand.csv"), "destination_id"); shipments = rows(workspace / "submission/shipments.csv")
        sent, received = defaultdict(float), defaultdict(float)
        for row in shipments:
            qty = number(row["quantity"])
            if qty < 0: errors.append("negative_flow")
            sent[row["source_id"]] += qty; received[row["destination_id"]] += qty
        if any(sent[k] > number(v["supply"]) + 1e-6 for k, v in supply.items()): errors.append("supply")
        if any(abs(received[k] - number(v["demand"])) > 1e-6 for k, v in demand.items()): errors.append("demand")
    elif family == "facility_location":
        facilities = index(rows(data / "facilities.csv"), "facility_id"); customers = index(rows(data / "customers.csv"), "customer_id")
        opened = {row["facility_id"]: boolean(row["open"]) for row in rows(workspace / "submission/open_facilities.csv")}; allocation = rows(workspace / "submission/allocation.csv")
        used, served = defaultdict(float), defaultdict(float)
        for row in allocation:
            qty = number(row["quantity"]); used[row["facility_id"]] += qty; served[row["customer_id"]] += qty
            if qty < 0 or not opened.get(row["facility_id"], 0): errors.append("closed_or_negative_allocation")
        if any(used[k] > number(v["capacity"]) + 1e-6 for k, v in facilities.items()): errors.append("facility_capacity")
        if any(abs(served[k] - number(v["demand"])) > 1e-6 for k, v in customers.items()): errors.append("customer_demand")
    elif family == "shortest_path_network":
        edge_rows = [row for row in rows(data / "edges.csv") if boolean(row["available"]) == 1]
        edge = {(row["from_node"], row["to_node"]): number(row["distance"]) for row in edge_rows}
        requests = index(rows(data / "requests.csv"), "request_id"); paths = index(rows(workspace / "submission/paths.csv"), "request_id")
        if set(paths) != set(requests): errors.append("request_coverage")
        for key, request in requests.items():
            item = paths.get(key); reachable = boolean(item["reachable"]) if item else 0
            optimum = shortest_distance(edge, request["origin"], request["destination"])
            if not reachable:
                if math.isfinite(optimum): errors.append("reachable_request_marked_unreachable")
                continue
            nodes = item["path"].split(">")
            if nodes[0] != request["origin"] or nodes[-1] != request["destination"]: errors.append("path_endpoints"); continue
            if any((a, b) not in edge for a, b in zip(nodes, nodes[1:])): errors.append("invalid_edge"); continue
            distance = sum(edge[a, b] for a, b in zip(nodes, nodes[1:]))
            if abs(distance - number(item["reported_distance"])) > 1e-6: errors.append("path_distance")
            if abs(distance - optimum) > 1e-6: errors.append("path_not_shortest")
    elif family == "vehicle_routing":
        nodes = index(rows(data / "nodes.csv"), "node_id"); vehicles = index(rows(data / "vehicles.csv"), "vehicle_id"); routes = rows(workspace / "submission/routes.csv")
        visits = []
        for row in routes:
            route = row["route"].split(">")
            if len(route) < 2 or route[0] != "DEPOT" or route[-1] != "DEPOT": errors.append("route_depot")
            visits.extend(node for node in route[1:-1] if node != "DEPOT")
            load = sum(number(nodes[node]["demand"]) for node in route if node in nodes and node != "DEPOT")
            if row["vehicle_id"] not in vehicles or load > number(vehicles[row["vehicle_id"]]["capacity"]): errors.append("vehicle_capacity")
            elapsed = distance = 0.0
            for left, right in zip(route, route[1:]):
                if left not in nodes or right not in nodes:
                    errors.append("unknown_route_node"); break
                leg = math.hypot(number(nodes[left]["x"]) - number(nodes[right]["x"]), number(nodes[left]["y"]) - number(nodes[right]["y"]))
                distance += leg; elapsed += leg
                if right != "DEPOT":
                    elapsed = max(elapsed, number(nodes[right]["ready"]))
                    if elapsed > number(nodes[right]["due"]) + 1e-6: errors.append("customer_time_window")
                    elapsed += number(nodes[right]["service"])
            if row["vehicle_id"] in vehicles and elapsed > number(vehicles[row["vehicle_id"]]["max_time"]) + 1e-6: errors.append("vehicle_max_time")
            if abs(distance - number(row["total_distance"])) > 1e-3: errors.append("route_distance")
            if abs(load - number(row["total_load"])) > 1e-6: errors.append("route_load")
        customers = set(nodes) - {"DEPOT"}
        if Counter(visits) != Counter({key: 1 for key in customers}): errors.append("customer_exact_coverage")
    elif family == "jobshop_scheduling":
        source = {(row["job_id"], row["operation_id"]): row for row in rows(data / "operations.csv")}; jobs = index(rows(data / "jobs.csv"), "job_id"); schedule = rows(workspace / "submission/schedule.csv")
        if {(row["job_id"], row["operation_id"]) for row in schedule} != set(source): errors.append("operation_coverage")
        by_job, by_machine = defaultdict(list), defaultdict(list)
        for row in schedule:
            key = (row["job_id"], row["operation_id"]); start, end = number(row["start_time"]), number(row["end_time"])
            if key not in source or row["machine_id"] != source[key]["machine_id"] or abs(end - start - number(source[key]["duration"])) > 1e-6: errors.append("operation_duration_machine")
            if start < number(jobs[row["job_id"]]["release_time"]): errors.append("release_time")
            by_job[row["job_id"]].append((int(source.get(key, {}).get("sequence", 0)), start, end)); by_machine[row["machine_id"]].append((start, end))
        for ops in by_job.values():
            ops.sort()
            if any(ops[i][2] > ops[i+1][1] + 1e-6 for i in range(len(ops)-1)): errors.append("precedence")
        for ops in by_machine.values():
            ops.sort()
            if any(ops[i][1] > ops[i+1][0] + 1e-6 for i in range(len(ops)-1)): errors.append("machine_overlap")
    elif family == "workforce_scheduling":
        employees = index(rows(data / "employees.csv"), "employee_id"); demand = {(r["day"], r["shift"]): r for r in rows(data / "demand.csv")}; availability = {(r["employee_id"], r["day"], r["shift"]): boolean(r["available"]) for r in rows(data / "availability.csv")}
        roster = rows(workspace / "submission/roster.csv"); counts, senior, employee_counts = Counter(), Counter(), Counter()
        expected_keys = set(availability)
        actual_keys = [(row["employee_id"], row["day"], row["shift"]) for row in roster]
        if set(actual_keys) != expected_keys or len(actual_keys) != len(set(actual_keys)): errors.append("roster_exact_coverage")
        for row in roster:
            assigned = boolean(row["assigned"]); key = (row["employee_id"], row["day"], row["shift"])
            if assigned and not availability.get(key, 0): errors.append("availability")
            if assigned: counts[(row["day"], row["shift"])] += 1; employee_counts[row["employee_id"]] += 1; senior[(row["day"], row["shift"])] += employees[row["employee_id"]]["skill"] == "senior"
        for key, req in demand.items():
            if counts[key] < number(req["required_total"]) or senior[key] < number(req["required_senior"]): errors.append("shift_coverage")
        if any(employee_counts[k] > number(v["max_shifts"]) for k, v in employees.items()): errors.append("max_shifts")
    elif family == "production_planning":
        products = index(rows(data / "products.csv"), "product_id"); periods = index(rows(data / "periods.csv"), "period"); demand = {(r["period"], r["product_id"]): number(r["demand"]) for r in rows(data / "demand.csv")}; plan = rows(workspace / "submission/plan.csv")
        by_key = {(r["period"], r["product_id"]): r for r in plan}
        if set(by_key) != set(demand): errors.append("plan_coverage")
        previous = {key: number(value["initial_inventory"]) for key, value in products.items()}
        for period in sorted(periods, key=int):
            used = 0.0
            for product_id, product in products.items():
                item = by_key.get((period, product_id), {}); production = number(item.get("production_qty", -1)); ending = number(item.get("ending_inventory", -1))
                if production < 0 or ending < 0 or production != int(production) or ending != int(ending): errors.append("production_nonnegative_integer")
                if abs(previous[product_id] + production - demand[(period, product_id)] - ending) > 1e-6: errors.append("inventory_balance")
                previous[product_id] = ending; used += production * number(product["resource_per_unit"])
            if used > number(periods[period]["resource_capacity"]) + 1e-6: errors.append("period_capacity")
    elif family == "robust_scenario_optimization":
        projects = index(rows(data / "projects.csv"), "project_id"); selected_rows = rows(workspace / "submission/selection.csv"); c = rows(data / "constraints.csv")[0]
        selected = []
        for row in selected_rows:
            value = boolean(row["selected"])
            if value == 1: selected.append(row["project_id"])
        if set(row["project_id"] for row in selected_rows) != set(projects): errors.append("selection_coverage")
        if sum(number(projects[k]["cost"]) for k in selected) > number(c["budget"]): errors.append("budget")
        if sum(number(projects[k]["resource"]) for k in selected) > number(c["resource_limit"]): errors.append("resource")
        if len(selected) > number(c["max_projects"]): errors.append("max_projects")
        scenario_values = defaultdict(float)
        for row in rows(data / "scenario_values.csv"):
            if row["project_id"] in selected: scenario_values[row["scenario_id"]] += number(row["value"])
        if not scenario_values or min(scenario_values.values()) < number(c["min_worst_case_value"]): errors.append("worst_case_floor")
        reported = index(rows(workspace / "submission/scenario_summary.csv"), "scenario_id")
        if set(reported) != set(scenario_values): errors.append("scenario_summary_coverage")
        elif any(abs(number(reported[key]["total_value"]) - value) > 1e-3 for key, value in scenario_values.items()): errors.append("scenario_summary_value")
        metrics["worst_case_value"] = min(scenario_values.values()) if scenario_values else 0.0
    return errors, metrics


def evaluate_linear_program(task_dir: Path, workspace: Path, tolerance: float) -> tuple[list[str], Dict[str, float]]:
    cases = index(rows(task_dir / "test/data/cases.csv"), "case_id")
    prediction_rows = rows(workspace / "submission/answers.csv")
    prediction = index(prediction_rows, "case_id")
    if len(prediction_rows) != len(prediction) or set(prediction) != set(cases):
        return ["answer_case_coverage"], {}

    errors: list[str] = []
    optimal_cases = 0
    for case_id, case in cases.items():
        actual = prediction[case_id]
        x, y = number(actual["x"]), number(actual["y"])
        objective = number(actual["objective"])
        c1, c2 = number(case["c1"]), number(case["c2"])
        xmax, ymax, budget = number(case["xmax"]), number(case["ymax"]), number(case["budget"])
        scale = max(1.0, abs(objective), abs(c1 * xmax + c2 * ymax))
        allowed = tolerance * scale
        if x < -allowed or y < -allowed or x > xmax + allowed or y > ymax + allowed or x + y > budget + allowed:
            errors.append("linear_program_infeasible")
            continue
        calculated = c1 * x + c2 * y
        if abs(objective - calculated) > allowed:
            errors.append("linear_program_objective_inconsistent")
            continue

        candidates = {(0.0, 0.0), (min(xmax, budget), 0.0), (0.0, min(ymax, budget))}
        if xmax <= budget:
            candidates.add((xmax, min(ymax, budget - xmax)))
        if ymax <= budget:
            candidates.add((min(xmax, budget - ymax), ymax))
        optimum = max(c1 * px + c2 * py for px, py in candidates)
        if abs(objective - optimum) > tolerance * max(1.0, abs(optimum)):
            errors.append("linear_program_not_optimal")
        else:
            optimal_cases += 1
    return sorted(set(errors)), {"optimal_cases": float(optimal_cases), "compared_cases": float(len(cases))}


def evaluate_generic_answers(task_dir: Path, workspace: Path, family: str, benchmark: Dict[str, Any]) -> tuple[list[str], Dict[str, float]]:
    tolerance = float(benchmark.get("tolerance", 1e-5))
    if family == "linear_program_vertex":
        return evaluate_linear_program(task_dir, workspace, tolerance)

    errors: list[str] = []
    truth_rows = rows(task_dir / "verifier/private/answers.csv")
    prediction_rows = rows(workspace / "submission/answers.csv")
    truth = index(truth_rows, "case_id")
    prediction = index(prediction_rows, "case_id")
    if len(prediction_rows) != len(prediction) or set(prediction) != set(truth):
        return ["answer_case_coverage"], {}
    exact = set(benchmark.get("exact_fields", []))
    compared = 0
    for case_id, expected in truth.items():
        actual = prediction[case_id]
        for field in benchmark["fields"]:
            if field == "case_id":
                continue
            if field not in actual:
                errors.append(f"missing_answer_field:{field}")
                continue
            if field in exact:
                if str(actual[field]).strip().lower() != str(expected[field]).strip().lower():
                    errors.append(f"exact_answer_mismatch:{field}")
            else:
                target = number(expected[field]); value = number(actual[field])
                allowed = tolerance * max(1.0, abs(target))
                if abs(value - target) > allowed:
                    errors.append(f"numeric_answer_mismatch:{field}")
            compared += 1
    return errors, {"compared_values": float(compared)}


def evaluate(task_dir: Path, workspace: Path) -> Dict[str, Any]:
    benchmark_record = json.loads((task_dir / "verifier/verifier.json").read_text(encoding="utf-8"))
    family = benchmark_record["family"]
    benchmark = benchmark_record["verifier"]
    errors = required_schema(task_dir, workspace)
    metrics: Dict[str, float] = {}
    if not errors:
        try:
            if family in {"tabular_regression", "binary_classification", "multiclass_classification", "time_series_forecasting"}:
                extra, metrics = evaluate_ml(task_dir, workspace, family)
            elif benchmark.get("metric") == "answer_match":
                extra, metrics = evaluate_generic_answers(task_dir, workspace, family, benchmark)
            else:
                extra, metrics = evaluate_constraints(task_dir, workspace, family)
                if family == "forecast_inventory":
                    ml_errors, ml_metrics = evaluate_ml(task_dir, workspace, family)
                    extra.extend(ml_errors); metrics.update(ml_metrics)
            errors.extend(extra)
        except (KeyError, ValueError, OSError, csv.Error) as exc:
            errors.append(f"evaluator_exception:{type(exc).__name__}:{exc}")
    return {"passed": not errors, "family": family, "errors": sorted(set(errors)), "metrics": metrics}
