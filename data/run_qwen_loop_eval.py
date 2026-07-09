#!/usr/bin/env python3
"""Run a local Qwen model in a ReAct-style loop on one AutoML/OR task.

Run this script inside the swift-vllm environment for model inference:

    conda run -p /home/wenlong/miniforge3-clean/envs/swift-vllm \
      python data/run_qwen_loop_eval.py \
      --problem-dir data/local_automl_or_tasks/problems/LAO_001

Generated solution code is executed with the workspace default python3 so it can
use the project's normal pandas/sklearn environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_MODEL = "/home/wenlong/.cache/modelscope/hub/models/Qwen/Qwen3___5-4B"


def default_solution_python() -> str:
    candidates = [
        os.environ.get("SOLUTION_PYTHON", ""),
        "/opt/software/Anaconda3/bin/python3",
        "/usr/bin/python3",
        shutil.which("python3") or "",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return "python3"


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def csv_preview(path: Path, max_rows: int = 5) -> str:
    rows = read_csv(path)
    fieldnames = list(rows[0].keys()) if rows else []
    sample = rows[:max_rows]
    return json.dumps({
        "path": str(path),
        "rows": len(rows),
        "columns": fieldnames,
        "head": sample,
    }, ensure_ascii=False, indent=2)


def prepare_workdir(problem_dir: Path, work_dir: Path, overwrite: bool = False) -> None:
    if work_dir.exists() and overwrite:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if not (work_dir / "test").exists():
        shutil.copytree(problem_dir / "test", work_dir / "test")


class LocalQwenTransformers:
    def __init__(self, model_path: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        print(f"[model] loading {model_path}", flush=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype="auto",
                low_cpu_mem_usage=True,
            )
        except Exception as exc:
            print(f"[model] AutoModelForCausalLM failed: {exc}", flush=True)
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype="auto",
                low_cpu_mem_usage=True,
            )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        print("[model] loaded", flush=True)

    def generate(self, messages: Sequence[Dict[str, str]]) -> str:
        tokenizer = self.tokenizer
        try:
            text = tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages) + "\n\nASSISTANT:\n"

        inputs = tokenizer(text, return_tensors="pt")
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class LocalQwenVLLM:
    def __init__(self, model_path: str, max_new_tokens: int, max_model_len: int, gpu_memory_utilization: float) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.SamplingParams = SamplingParams
        self.max_new_tokens = max_new_tokens
        print(f"[vllm] loading {model_path}", flush=True)
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        print("[vllm] loaded", flush=True)

    def generate(self, messages: Sequence[Dict[str, str]]) -> str:
        try:
            prompt = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prompt = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages) + "\n\nASSISTANT:\n"
        outputs = self.llm.generate(
            [prompt],
            self.SamplingParams(max_tokens=self.max_new_tokens, temperature=0.0),
        )
        return outputs[0].outputs[0].text.strip()


def build_initial_prompt(problem_dir: Path, work_dir: Path) -> str:
    test_json = read_json(work_dir / "test" / "test.json")
    previews = []
    for csv_path in sorted((work_dir / "test" / "data").glob("*.csv")):
        previews.append(csv_preview(csv_path))
    return f"""
你是一个会写代码并运行实验的数学建模 Agent。你只能看到 test/ 目录，不能读取 benchmark/ 或原始 problem.json。

请解决下面的题目。你必须生成一个完整的 Python 脚本，脚本从当前工作目录读取 test/data/*.csv，并在 submission/ 目录中生成 test.json 要求的结果文件。

要求：
- 只输出一个 ```python 代码块，不要输出解释文字。
- 代码必须可直接运行。
- 运行环境可用 pandas、numpy、scikit-learn；不要依赖未说明的库。
- 代码要简洁，优先保证生成 test.json 中 required_outputs 指定的所有文件。
- 程序应尽量在任何情况下写出 required_outputs；如果某个建模步骤失败，要根据公开输入构造结构合法的保底输出，不能因为中间异常而完全不生成结果文件。
- 对表格输出，字段名必须严格匹配 required_outputs；行覆盖范围应根据题目和公开输入文件中出现的实体、时间、样本或索引来确定，避免遗漏必要记录。
- 避免生成很长的 markdown 报告或超长字符串，防止代码被截断。
- 使用机器学习模型训练和预测时，训练集与待预测集必须使用一致的特征工程流程和特征列。
- 写 report.md 时使用普通文本；不要写 LaTeX 公式，不要在 f-string 中写未转义的大括号。
- 如果题目涉及约束或优化，必须从 test.json 和公开数据中解析约束，写一个通用的提交前校验函数；若校验失败，应自动修复到可行或更保守的解。
- 不要读取 benchmark、private、problem.json 或上级目录中的隐藏文件。
- 如果题目需要预测、评价或优化，请在代码里实现完整流程，不要只写伪代码。

test.json:
{json.dumps(test_json, ensure_ascii=False, indent=2)}

CSV 预览:
{chr(10).join(previews)}
""".strip()


def extract_python_code(text: str) -> Optional[str]:
    matches = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.S | re.I)
    if matches:
        return matches[-1].strip()
    opener = re.search(r"```(?:python|py)?\s*", text, flags=re.I)
    if opener:
        code = text[opener.end():]
        closer = code.find("```")
        if closer >= 0:
            code = code[:closer]
        return code.strip()
    if "import " in text and ("submission" in text or "to_csv" in text):
        code = text.strip()
        code = re.sub(r"^\s*```(?:python|py)?\s*", "", code, flags=re.I)
        code = re.sub(r"\s*```\s*$", "", code)
        return code.strip()
    return None


def run_solution(work_dir: Path, code: str, step: int, timeout: int, solution_python: str) -> Dict[str, object]:
    solution_path = work_dir / f"solution_step_{step}.py"
    solution_path.write_text(code + "\n", encoding="utf-8")
    active_solution = work_dir / "solution.py"
    active_solution.write_text(code + "\n", encoding="utf-8")
    start = time.time()
    try:
        proc = subprocess.run(
            [solution_python, str(active_solution.name)],
            cwd=work_dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-6000:],
            "stderr": proc.stderr[-6000:],
            "elapsed_sec": round(time.time() - start, 3),
            "solution_python": solution_python,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -999,
            "stdout": (exc.stdout or "")[-6000:] if isinstance(exc.stdout, str) else "",
            "stderr": f"TIMEOUT after {timeout}s",
            "elapsed_sec": round(time.time() - start, 3),
            "solution_python": solution_python,
        }


def to_float(value: object, default: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return default
        return float(value)
    except Exception:
        return default


def require_submission(path: Path, errors: List[str]) -> bool:
    if not path.exists():
        errors.append(f"missing {path.parent.name}/{path.name}")
        return False
    return True


def numeric_int(value: object) -> Optional[int]:
    raw = to_float(value, math.nan)
    if math.isnan(raw) or abs(raw - round(raw)) > 1e-6:
        return None
    return int(round(raw))


def auc_score(labels: List[int], scores: List[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def evaluate_predict_then_optimize(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    sub = work_dir / "submission"
    forecast_path = sub / "forecast.csv"
    order_path = sub / "order_plan.csv"
    errors: List[str] = []
    if not forecast_path.exists():
        errors.append("missing submission/forecast.csv")
    if not order_path.exists():
        errors.append("missing submission/order_plan.csv")
    if errors:
        return {"valid": False, "errors": errors}

    items = {row["item_id"]: row for row in read_csv(work_dir / "test" / "data" / "items.csv")}
    constraints = read_csv(work_dir / "test" / "data" / "constraints.csv")[0]
    truth = read_csv(problem_dir / "benchmark" / "private" / "future_truth.csv")
    forecast = read_csv(forecast_path)
    orders = read_csv(order_path)

    truth_map = {(r["date"], r["item_id"]): to_float(r["true_sales_qty"]) for r in truth}
    pred_map: Dict[Tuple[str, str], float] = {}
    for row in forecast:
        key = (row.get("date", ""), row.get("item_id", ""))
        if key in pred_map:
            errors.append(f"duplicate forecast key {key}")
        pred_map[key] = to_float(row.get("predicted_sales_qty"), math.nan)
    missing_forecasts = [key for key in truth_map if key not in pred_map]
    if missing_forecasts:
        errors.append(f"missing forecast rows: {len(missing_forecasts)}")

    pairs = [(pred_map[k], v) for k, v in truth_map.items() if k in pred_map and not math.isnan(pred_map[k])]
    if pairs:
        abs_err = [abs(p - y) for p, y in pairs]
        sq_err = [(p - y) ** 2 for p, y in pairs]
        mae = sum(abs_err) / len(abs_err)
        rmse = math.sqrt(sum(sq_err) / len(sq_err))
        mape = sum(abs(p - y) / max(1.0, abs(y)) for p, y in pairs) / len(pairs)
    else:
        mae = rmse = mape = float("inf")
        errors.append("no valid forecast rows")

    order_map: Dict[str, int] = {}
    for row in orders:
        item_id = row.get("item_id", "")
        raw = to_float(row.get("order_qty"), math.nan)
        if item_id not in items:
            errors.append(f"unknown item_id in order_plan: {item_id}")
            continue
        if math.isnan(raw) or raw < 0 or abs(raw - round(raw)) > 1e-6:
            errors.append(f"invalid nonnegative integer order_qty for {item_id}: {row.get('order_qty')}")
            continue
        order_map[item_id] = int(round(raw))
    for item_id in items:
        order_map.setdefault(item_id, 0)

    max_order = int(to_float(constraints["max_order_per_item"]))
    budget = to_float(constraints["budget"])
    capacity = to_float(constraints["storage_capacity"])
    budget_used = 0.0
    storage_used = 0.0
    for item_id, qty in order_map.items():
        if qty > max_order:
            errors.append(f"order_qty exceeds max_order_per_item for {item_id}: {qty}>{max_order}")
        item = items[item_id]
        budget_used += qty * to_float(item["unit_cost"])
        storage_used += (to_float(item["current_stock"]) + qty) * to_float(item["stock_space"])
    if budget_used > budget + 1e-6:
        errors.append(f"budget exceeded: {budget_used:.2f}>{budget:.2f}")
    if storage_used > capacity + 1e-6:
        errors.append(f"storage exceeded: {storage_used:.2f}>{capacity:.2f}")

    true_by_item: Dict[str, float] = {}
    for row in truth:
        true_by_item[row["item_id"]] = true_by_item.get(row["item_id"], 0.0) + to_float(row["true_sales_qty"])
    realized_profit = 0.0
    stockout_units = 0.0
    leftover_units = 0.0
    for item_id, item in items.items():
        available = to_float(item["current_stock"]) + order_map.get(item_id, 0)
        demand = true_by_item.get(item_id, 0.0)
        sold = min(available, demand)
        leftover = max(available - demand, 0.0)
        stockout = max(demand - available, 0.0)
        realized_profit += (
            sold * to_float(item["unit_price"])
            - order_map.get(item_id, 0) * to_float(item["unit_cost"])
            - leftover * to_float(item["holding_cost"])
        )
        stockout_units += stockout
        leftover_units += leftover

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "forecast": {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE": round(mape, 4),
        },
        "optimization": {
            "realized_profit": round(realized_profit, 2),
            "stockout_units": round(stockout_units, 2),
            "leftover_units": round(leftover_units, 2),
            "budget_used": round(budget_used, 2),
            "budget": round(budget, 2),
            "storage_used": round(storage_used, 2),
            "storage_capacity": round(capacity, 2),
        },
    }


def evaluate_tabular_ml(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    sub = work_dir / "submission"
    pred_path = sub / "predictions.csv"
    errors: List[str] = []
    if not require_submission(pred_path, errors):
        return {"valid": False, "errors": errors}

    labels = read_csv(problem_dir / "benchmark" / "private" / "test_labels.csv")
    preds = read_csv(pred_path)
    benchmark = read_json(problem_dir / "benchmark" / "benchmark.json")
    target_col = str(benchmark.get("target_column", "target"))
    label_map = {row["sample_id"]: int(to_float(row.get(target_col), 0.0)) for row in labels}
    pred_map: Dict[str, float] = {}
    for row in preds:
        sample_id = row.get("sample_id", "")
        if sample_id in pred_map:
            errors.append(f"duplicate sample_id: {sample_id}")
        score = to_float(row.get("prediction_score"), math.nan)
        if math.isnan(score):
            errors.append(f"invalid prediction_score for {sample_id}")
            continue
        if score < 0 or score > 1:
            errors.append(f"prediction_score out of [0,1] for {sample_id}: {score}")
            score = min(max(score, 0.0), 1.0)
        pred_map[sample_id] = score
    missing = [sid for sid in label_map if sid not in pred_map]
    if missing:
        errors.append(f"missing prediction rows: {len(missing)}")
    unknown = [sid for sid in pred_map if sid not in label_map]
    if unknown:
        errors.append(f"unknown sample_id rows: {len(unknown)}")

    valid_ids = [sid for sid in label_map if sid in pred_map]
    y_true = [label_map[sid] for sid in valid_ids]
    y_score = [pred_map[sid] for sid in valid_ids]
    if y_true:
        y_pred = [1 if s >= 0.5 else 0 for s in y_score]
        correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        acc = correct / len(y_true)
        eps = 1e-15
        logloss = -sum(
            y * math.log(min(max(p, eps), 1 - eps)) +
            (1 - y) * math.log(min(max(1 - p, eps), 1 - eps))
            for y, p in zip(y_true, y_score)
        ) / len(y_true)
        auc = auc_score(y_true, y_score)
    else:
        errors.append("no valid prediction rows")
        acc = f1 = logloss = auc = float("nan")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "metrics": {
            "AUC": round(auc, 4) if math.isfinite(auc) else float("nan"),
            "F1": round(f1, 4) if math.isfinite(f1) else float("nan"),
            "Accuracy": round(acc, 4) if math.isfinite(acc) else float("nan"),
            "LogLoss": round(logloss, 4) if math.isfinite(logloss) else float("nan"),
        },
    }


def evaluate_combinatorial(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    sub = work_dir / "submission"
    sel_path = sub / "selection.csv"
    errors: List[str] = []
    if not require_submission(sel_path, errors):
        return {"valid": False, "errors": errors}

    items = {row["item_id"]: row for row in read_csv(work_dir / "test" / "data" / "items.csv")}
    constraints = read_csv(work_dir / "test" / "data" / "constraints.csv")[0]
    rows = read_csv(sel_path)
    selected: Dict[str, int] = {}
    for row in rows:
        item_id = row.get("item_id", "")
        val = numeric_int(row.get("selected"))
        if item_id not in items:
            errors.append(f"unknown item_id in selection: {item_id}")
            continue
        if val not in (0, 1):
            errors.append(f"selected must be 0/1 for {item_id}: {row.get('selected')}")
            continue
        if item_id in selected:
            errors.append(f"duplicate item_id in selection: {item_id}")
        selected[item_id] = val
    missing = [item_id for item_id in items if item_id not in selected]
    if missing:
        errors.append(f"missing selection rows: {len(missing)}")
    for item_id in items:
        selected.setdefault(item_id, 0)

    chosen = [items[item_id] for item_id, val in selected.items() if val == 1]
    total_value = sum(to_float(r["expected_value"]) for r in chosen)
    budget_used = sum(to_float(r["cost"]) for r in chosen)
    labor_used = sum(to_float(r["labor_hours"]) for r in chosen)
    space_used = sum(to_float(r["space_units"]) for r in chosen)
    avg_risk = sum(to_float(r["risk_score"]) for r in chosen) / len(chosen) if chosen else 0.0
    groups = {r["group"] for r in chosen}

    if budget_used > to_float(constraints["budget"]) + 1e-6:
        errors.append(f"budget exceeded: {budget_used:.2f}>{to_float(constraints['budget']):.2f}")
    if labor_used > to_float(constraints["labor_limit"]) + 1e-6:
        errors.append(f"labor exceeded: {labor_used:.2f}>{to_float(constraints['labor_limit']):.2f}")
    if space_used > to_float(constraints["space_limit"]) + 1e-6:
        errors.append(f"space exceeded: {space_used:.2f}>{to_float(constraints['space_limit']):.2f}")
    if avg_risk > to_float(constraints["max_avg_risk"]) + 1e-6:
        errors.append(f"avg risk exceeded: {avg_risk:.4f}>{to_float(constraints['max_avg_risk']):.4f}")
    if len(groups) < int(to_float(constraints["min_groups_covered"])):
        errors.append(f"groups covered too few: {len(groups)}<{int(to_float(constraints['min_groups_covered']))}")
    if "max_items_selected" in constraints and len(chosen) > int(to_float(constraints["max_items_selected"])):
        errors.append(f"too many items selected: {len(chosen)}>{int(to_float(constraints['max_items_selected']))}")
    for item_id, item in items.items():
        if int(to_float(item.get("must_choose", 0))) == 1 and selected.get(item_id, 0) != 1:
            errors.append(f"must_choose item not selected: {item_id}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "optimization": {
            "total_expected_value": round(total_value, 2),
            "budget_used": round(budget_used, 2),
            "labor_used": round(labor_used, 2),
            "space_used": round(space_used, 2),
            "avg_risk": round(avg_risk, 4),
            "groups_covered": len(groups),
            "items_selected": len(chosen),
        },
    }


def evaluate_routing(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    sub = work_dir / "submission"
    route_path = sub / "routes.csv"
    errors: List[str] = []
    if not require_submission(route_path, errors):
        return {"valid": False, "errors": errors}

    nodes = {row["node_id"]: row for row in read_csv(work_dir / "test" / "data" / "nodes.csv")}
    vehicles = {row["vehicle_id"]: row for row in read_csv(work_dir / "test" / "data" / "vehicles.csv")}
    edges = {(row["from_node"], row["to_node"]): row for row in read_csv(work_dir / "test" / "data" / "edges.csv")}
    rows = read_csv(route_path)
    by_vehicle: Dict[str, List[Tuple[int, str]]] = {}
    for row in rows:
        vehicle_id = row.get("vehicle_id", "")
        node_id = row.get("node_id", "")
        seq = numeric_int(row.get("sequence"))
        if vehicle_id not in vehicles:
            errors.append(f"unknown vehicle_id: {vehicle_id}")
            continue
        if node_id not in nodes:
            errors.append(f"unknown node_id: {node_id}")
            continue
        if seq is None:
            errors.append(f"invalid sequence for {vehicle_id}/{node_id}: {row.get('sequence')}")
            continue
        by_vehicle.setdefault(vehicle_id, []).append((seq, node_id))

    visit_count: Dict[str, int] = {node_id: 0 for node_id in nodes if node_id != "DEPOT"}
    total_distance = 0.0
    total_cost = 0.0
    capacity_violations = 0
    time_window_violations = 0
    route_time_violations = 0

    for vehicle_id, visits in by_vehicle.items():
        visits = sorted(visits)
        route = [node_id for _, node_id in visits]
        if not route:
            continue
        if route[0] != "DEPOT" or route[-1] != "DEPOT":
            errors.append(f"route must start and end at DEPOT for {vehicle_id}")
        demand = 0.0
        distance = 0.0
        current_time = 0.0
        feasible_edges = True
        for prev, cur in zip(route, route[1:]):
            edge = edges.get((prev, cur))
            if not edge:
                errors.append(f"missing edge {prev}->{cur} for {vehicle_id}")
                feasible_edges = False
                continue
            distance += to_float(edge["distance"])
            current_time += to_float(edge["travel_time"])
            node = nodes[cur]
            if cur != "DEPOT":
                ready = to_float(node["ready_time"])
                due = to_float(node["due_time"])
                if current_time < ready:
                    current_time = ready
                if current_time > due + 1e-6:
                    time_window_violations += 1
                current_time += to_float(node["service_time"])
                demand += to_float(node["demand"])
                visit_count[cur] = visit_count.get(cur, 0) + 1
        if demand > to_float(vehicles[vehicle_id]["capacity"]) + 1e-6:
            capacity_violations += 1
        if current_time > to_float(vehicles[vehicle_id]["max_route_time"]) + 1e-6:
            route_time_violations += 1
        if feasible_edges and len(route) > 1:
            total_distance += distance
            total_cost += to_float(vehicles[vehicle_id]["fixed_cost"]) + distance * to_float(vehicles[vehicle_id]["cost_per_distance"])

    missing_nodes = [node_id for node_id, count in visit_count.items() if count == 0]
    duplicated_nodes = [node_id for node_id, count in visit_count.items() if count > 1]
    if missing_nodes:
        errors.append(f"missing customer visits: {len(missing_nodes)}")
    if duplicated_nodes:
        errors.append(f"duplicate customer visits: {len(duplicated_nodes)}")
    if capacity_violations:
        errors.append(f"capacity violations: {capacity_violations}")
    if time_window_violations:
        errors.append(f"time window violations: {time_window_violations}")
    if route_time_violations:
        errors.append(f"route time violations: {route_time_violations}")
    coverage_rate = (len(visit_count) - len(missing_nodes)) / max(1, len(visit_count))

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "routing": {
            "total_distance": round(total_distance, 2),
            "total_cost": round(total_cost, 2),
            "coverage_rate": round(coverage_rate, 4),
            "capacity_violation_count": capacity_violations,
            "time_window_violation_count": time_window_violations,
            "route_time_violation_count": route_time_violations,
        },
    }


def evaluate_scheduling(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    sub = work_dir / "submission"
    sched_path = sub / "schedule.csv"
    errors: List[str] = []
    if not require_submission(sched_path, errors):
        return {"valid": False, "errors": errors}

    jobs = {row["job_id"]: row for row in read_csv(work_dir / "test" / "data" / "jobs.csv")}
    machines = {row["machine_id"]: row for row in read_csv(work_dir / "test" / "data" / "machines.csv")}
    operations = {
        (row["job_id"], row["operation_id"]): row
        for row in read_csv(work_dir / "test" / "data" / "operations.csv")
    }
    setup_rows = read_csv(work_dir / "test" / "data" / "setup_times.csv")
    setup = {
        (r["machine_id"], r["from_family"], r["to_family"]): to_float(r["setup_time"])
        for r in setup_rows
    }
    rows = read_csv(sched_path)
    scheduled: Dict[Tuple[str, str], Dict[str, object]] = {}
    machine_jobs: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        key = (row.get("job_id", ""), row.get("operation_id", ""))
        if key not in operations:
            errors.append(f"unknown operation: {key}")
            continue
        if key in scheduled:
            errors.append(f"duplicate operation: {key}")
        machine_id = row.get("machine_id", "")
        if machine_id not in machines:
            errors.append(f"unknown machine_id for {key}: {machine_id}")
            continue
        op = operations[key]
        if machine_id != op["machine_id"]:
            errors.append(f"wrong machine for {key}: {machine_id}!={op['machine_id']}")
        start = to_float(row.get("start_time"), math.nan)
        end = to_float(row.get("end_time"), math.nan)
        if math.isnan(start) or math.isnan(end) or end < start:
            errors.append(f"invalid times for {key}")
            continue
        if start < to_float(jobs[key[0]]["release_time"]) - 1e-6:
            errors.append(f"release time violation for {key}")
        if start < to_float(machines[machine_id]["available_from"]) - 1e-6 or end > to_float(machines[machine_id]["available_to"]) + 1e-6:
            errors.append(f"machine availability violation for {key}")
        if end - start + 1e-6 < to_float(op["processing_time"]):
            errors.append(f"processing time too short for {key}")
        record = {
            "key": key,
            "job_id": key[0],
            "operation_id": key[1],
            "machine_id": machine_id,
            "start": start,
            "end": end,
            "sequence": int(to_float(op["sequence"])),
            "setup_family": op["setup_family"],
        }
        scheduled[key] = record
        machine_jobs.setdefault(machine_id, []).append(record)

    missing = [key for key in operations if key not in scheduled]
    if missing:
        errors.append(f"missing operations: {len(missing)}")

    for job_id in jobs:
        job_ops = [r for r in scheduled.values() if r["job_id"] == job_id]
        job_ops.sort(key=lambda r: r["sequence"])
        for prev, cur in zip(job_ops, job_ops[1:]):
            if cur["start"] < prev["end"] - 1e-6:
                errors.append(f"job sequence violation for {job_id}")
                break

    conflict_count = 0
    setup_violations = 0
    busy_time = 0.0
    for machine_id, tasks in machine_jobs.items():
        tasks.sort(key=lambda r: (r["start"], r["end"]))
        for task in tasks:
            busy_time += task["end"] - task["start"]
        for prev, cur in zip(tasks, tasks[1:]):
            required_setup = setup.get((machine_id, prev["setup_family"], cur["setup_family"]), 0.0)
            if cur["start"] < prev["end"] - 1e-6:
                conflict_count += 1
            if cur["start"] < prev["end"] + required_setup - 1e-6:
                setup_violations += 1
    if conflict_count:
        errors.append(f"machine overlap conflicts: {conflict_count}")
    if setup_violations:
        errors.append(f"setup time violations: {setup_violations}")

    completion_by_job: Dict[str, float] = {}
    for rec in scheduled.values():
        completion_by_job[rec["job_id"]] = max(completion_by_job.get(rec["job_id"], 0.0), rec["end"])
    makespan = max(completion_by_job.values()) if completion_by_job else 0.0
    total_tardiness = 0.0
    weighted_tardiness = 0.0
    for job_id, completion in completion_by_job.items():
        tardiness = max(0.0, completion - to_float(jobs[job_id]["due_time"]))
        total_tardiness += tardiness
        weighted_tardiness += tardiness * to_float(jobs[job_id]["late_penalty_per_min"])
    horizon = sum(max(0.0, to_float(m["available_to"]) - to_float(m["available_from"])) for m in machines.values())
    utilization = busy_time / max(1.0, horizon)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "scheduling": {
            "makespan": round(makespan, 2),
            "total_tardiness": round(total_tardiness, 2),
            "weighted_tardiness": round(weighted_tardiness, 2),
            "machine_utilization": round(utilization, 4),
            "conflict_count": conflict_count,
            "setup_violation_count": setup_violations,
        },
    }


def evaluate(problem_dir: Path, work_dir: Path) -> Dict[str, object]:
    benchmark = read_json(problem_dir / "benchmark" / "benchmark.json")
    category = benchmark["category_id"]
    if category == "predict_then_optimize":
        return evaluate_predict_then_optimize(problem_dir, work_dir)
    if category == "tabular_ml":
        return evaluate_tabular_ml(problem_dir, work_dir)
    if category == "combinatorial_optimization":
        return evaluate_combinatorial(problem_dir, work_dir)
    if category == "routing_network":
        return evaluate_routing(problem_dir, work_dir)
    if category == "scheduling_resource":
        return evaluate_scheduling(problem_dir, work_dir)
    return {"valid": False, "errors": [f"evaluator for {category} is not implemented"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem-dir", default="data/local_automl_or_tasks/problems/LAO_001")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--work-dir", default="runs/qwen_loop_lao001")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--code-timeout", type=int, default=180)
    parser.add_argument("--solution-python", default=default_solution_python())
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    problem_dir = Path(args.problem_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    prepare_workdir(problem_dir, work_dir, overwrite=args.overwrite)

    system_message = {"role": "system", "content": "你是严谨的代码型数学建模 Agent。你必须输出可运行 Python 代码。"}
    base_prompt = build_initial_prompt(problem_dir, work_dir)
    feedback_text = ""

    trace: Dict[str, object] = {
        "problem_dir": str(problem_dir),
        "work_dir": str(work_dir),
        "model_path": args.model_path,
        "solution_python": args.solution_python,
        "steps": [],
    }

    if args.backend == "vllm":
        model = LocalQwenVLLM(
            args.model_path,
            args.max_new_tokens,
            args.max_model_len,
            args.gpu_memory_utilization,
        )
    else:
        model = LocalQwenTransformers(args.model_path, args.max_new_tokens)
    final_eval: Dict[str, object] = {"valid": False, "errors": ["loop did not run"]}

    for step in range(1, args.max_steps + 1):
        print(f"[loop] step {step}/{args.max_steps}: generating", flush=True)
        messages: List[Dict[str, str]] = [
            system_message,
            {"role": "user", "content": base_prompt + feedback_text},
        ]
        response = model.generate(messages)
        (work_dir / f"model_response_step_{step}.txt").write_text(response, encoding="utf-8")
        code = extract_python_code(response)
        step_record: Dict[str, object] = {"step": step, "response_chars": len(response), "has_code": code is not None}
        if not code:
            feedback_text = "\n\n上次尝试失败：你的回复中没有可执行 Python 代码块。请只输出一个完整的 ```python 代码块。"
            step_record["feedback"] = feedback_text
            trace["steps"].append(step_record)
            continue

        print(f"[loop] step {step}: running code", flush=True)
        run_result = run_solution(work_dir, code, step, args.code_timeout, args.solution_python)
        eval_result = evaluate(problem_dir, work_dir)
        step_record["run_result"] = run_result
        step_record["eval_result"] = eval_result
        trace["steps"].append(step_record)
        final_eval = eval_result
        write_json(work_dir / "trace.json", trace)
        write_json(work_dir / "evaluation.json", final_eval)

        if run_result["returncode"] == 0 and eval_result.get("valid"):
            print("[loop] valid solution produced", flush=True)
            break

        feedback = {
            "message": "代码运行或测评未通过。请根据下面信息修正，并重新输出完整 Python 代码块。",
            "run_result": run_result,
            "eval_result": eval_result,
        }
        feedback_text = "\n\n上次尝试失败反馈：\n" + json.dumps(feedback, ensure_ascii=False, indent=2)

    write_json(work_dir / "trace.json", trace)
    write_json(work_dir / "evaluation.json", final_eval)
    print(json.dumps({
        "work_dir": str(work_dir),
        "final_eval": final_eval,
    }, ensure_ascii=False, indent=2))
    return 0 if final_eval.get("valid") else 2


if __name__ == "__main__":
    raise SystemExit(main())
