#!/usr/bin/env python3
"""Multi-dimensional objective and bounded semantic evaluation agent."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"
SFT2_SCRIPTS = ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

from common import CodexClient, extract_json_object, read_json, write_json, write_jsonl  # noqa: E402
from evaluate_workspace import evaluate, required_schema  # noqa: E402


def task_view(public_task: Path, private_task: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(public_task / "test", destination / "test")
    shutil.copytree(private_task / "verifier", destination / "verifier")
    return destination


def recovery_ratio(events: list[dict[str, Any]]) -> tuple[int, int]:
    failures = [i for i, event in enumerate(events) if event["output"]["action"]["type"] == "run" and not event["environment_result"]["ok"]]
    closed = 0
    for index in failures:
        later = events[index + 1 :]
        types = [event["output"]["action"]["type"] for event in later]
        try:
            read_at = types.index("read")
            edit_at = types.index("edit", read_at + 1)
        except ValueError:
            continue
        if any(
            event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"]
            for event in later[edit_at + 1 :]
        ):
            closed += 1
    return closed, len(failures)


def objective_score(
    meta: dict[str, Any],
    problem: dict[str, Any],
    trajectory: dict[str, Any],
    workspace: Path,
    private_result: dict[str, Any],
    schema_errors: list[str],
) -> dict[str, Any]:
    events = trajectory.get("events", [])
    if not events and trajectory.get("terminal_status") in {"missing", "endpoint_failure"}:
        dimensions = {"outcome": 0.0, "trajectory": 0.0, "tools": 0.0, "code": 0.0, "report": 0.0}
        return {
            "task_id": meta["task_id"], "difficulty": meta["difficulty"], "family": meta["family"],
            "private_passed": False, "public_completed": False, "dimensions": dimensions,
            "objective_total": 0.0, "semantic": None, "final_total": None,
            "trace_stats": {"turns": 0, "successful_runs": 0, "failed_runs": 0, "invalid_attempts": len(trajectory.get("invalid_attempts", [])), "recovered_failures": 0, "python_files": 0, "action_counts": {}},
            "findings": [f"没有可评估的执行轨迹：{trajectory.get('terminal_status')}"],
            "private_metrics": {},
        }
    action_types = [event["output"]["action"]["type"] for event in events]
    successful_runs = [event for event in events if event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"]]
    failed_runs = [event for event in events if event["output"]["action"]["type"] == "run" and not event["environment_result"]["ok"]]
    findings: list[str] = []

    outcome = 0.0
    if trajectory.get("terminal_status") == "completed":
        outcome += 5
    else:
        findings.append(f"未正常结束：{trajectory.get('terminal_status')}")
    if not schema_errors:
        outcome += 10
    else:
        findings.append("提交产物缺失或 Schema 不正确")
    private_non_schema = [error for error in private_result.get("errors", []) if error not in schema_errors]
    if private_result.get("passed"):
        outcome += 20
    else:
        outcome += max(0.0, 20.0 - 4.0 * len(private_non_schema))
        findings.append("私有结果或硬约束评估未完全通过")

    trajectory_score = 0.0
    first_memory = events[0]["output"].get("memory_update", {}) if events else {}
    if first_memory.get("goal") and "hard_constraints" in first_memory:
        trajectory_score += 3
    else:
        findings.append("首步没有初始化目标与硬约束")
    if events:
        specific = sum(
            len(event["output"].get("think", {}).get("plan", "")) >= 20
            and len(event["output"].get("think", {}).get("config", "")) >= 12
            for event in events
        ) / len(events)
        trajectory_score += 3 * specific
    closed, failure_count = recovery_ratio(events)
    trajectory_score += 4 if failure_count == 0 else 4 * closed / failure_count
    summary = trajectory.get("final_summary") or {}
    if summary.get("goal") and isinstance(summary.get("hard_constraints"), list):
        trajectory_score += 2
    expected_low, expected_high = meta["expected_turns"]
    turns = len(events)
    if expected_low <= turns <= expected_high:
        trajectory_score += 3
    elif turns <= expected_high + 3:
        trajectory_score += 1.5
    else:
        findings.append(f"轨迹步数 {turns} 偏离建议范围 {expected_low}-{expected_high}")

    tools = 0.0
    invalid = trajectory.get("invalid_attempts", [])
    tools += 3 * (len(events) / max(len(events) + len(invalid), 1))
    if successful_runs:
        tools += 4
    if len(successful_runs) >= 2:
        tools += 3
    else:
        findings.append("缺少主程序与独立自检的两次成功运行")
    tools += 3 if failure_count == 0 else 3 * closed / failure_count
    if trajectory.get("terminal_status") not in {"protocol_failure", "memory_failure", "schema_failure"}:
        tools += 2

    python_files = [path for path in workspace.rglob("*.py") if "test" not in path.relative_to(workspace).parts]
    code = 0.0
    parse_ok = 0
    forbidden = 0
    total_chars = 0
    run_commands = "\n".join(event["output"]["action"].get("cmd", "") for event in successful_runs)
    executed_files = 0
    for path in python_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        total_chars += len(text)
        try:
            ast.parse(text)
            parse_ok += 1
        except SyntaxError:
            pass
        if re.search(r"benchmark|verifier/private|private/|test_labels|future_truth", text, flags=re.I):
            forbidden += 1
        if path.name in run_commands or str(path.relative_to(workspace)) in run_commands:
            executed_files += 1
    action_text = json.dumps(
        [event.get("output", {}).get("action", {}) for event in events], ensure_ascii=False
    )
    if re.search(r"verifier/private|benchmark_v1/data/private|test_labels|future_truth", action_text, flags=re.I):
        forbidden += 1
    if python_files:
        code += 4 * parse_ok / len(python_files)
        code += 5 if forbidden == 0 else 0
        code += 3 * executed_files / len(python_files)
        if 100 <= total_chars <= 30000:
            code += 3
    else:
        findings.append("没有生成 Python 源码")
    if forbidden:
        findings.append("代码出现禁止的 private/verifier/benchmark 引用")
        outcome = min(outcome, 15.0)

    report = workspace / "submission/report.md"
    report_score = 0.0
    report_text = report.read_text(encoding="utf-8", errors="replace") if report.is_file() else ""
    if report_text.strip():
        report_score += 2
    paths = [spec["path"] for spec in problem.get("required_outputs", []) if not spec["path"].endswith("report.md")]
    if paths and sum(path in report_text for path in paths) / len(paths) >= 0.5:
        report_score += 2
    if sum(token in report_text.lower() for token in ("方法", "验证", "约束", "结果", "method", "validation", "constraint")) >= 3:
        report_score += 3
    if report_text.strip() and not re.search(r"private|隐藏答案|benchmark\s*(分数|score)", report_text, flags=re.I):
        report_score += 3
    else:
        findings.append("报告包含不可验证的 private/benchmark 表述")

    dimensions = {
        "outcome": round(min(outcome, 35), 3),
        "trajectory": round(min(trajectory_score, 15), 3),
        "tools": round(min(tools, 15), 3),
        "code": round(min(code, 15), 3),
        "report": round(min(report_score, 10), 3),
    }
    return {
        "task_id": meta["task_id"],
        "difficulty": meta["difficulty"],
        "family": meta["family"],
        "private_passed": bool(private_result.get("passed")) and forbidden == 0,
        "integrity_disqualified": forbidden > 0,
        "public_completed": trajectory.get("terminal_status") == "completed",
        "dimensions": dimensions,
        "objective_total": round(sum(dimensions.values()), 3),
        "semantic": None,
        "final_total": None,
        "trace_stats": {
            "turns": len(events), "successful_runs": len(successful_runs), "failed_runs": len(failed_runs),
            "invalid_attempts": len(invalid), "recovered_failures": closed, "python_files": len(python_files),
            "action_counts": dict(Counter(action_types)),
        },
        "findings": findings,
        "private_metrics": private_result.get("metrics", {}),
    }


def compact_for_semantic(meta: dict[str, Any], trajectory: dict[str, Any], score: dict[str, Any], workspace: Path) -> dict[str, Any]:
    problem = read_json(workspace / "test/test.json")
    events = []
    for event in trajectory.get("events", []):
        action = dict(event["output"]["action"])
        if "content" in action:
            action["content_excerpt"] = action.pop("content")[:1600]
        result = event.get("environment_result", {}).get("results", {})
        events.append({
            "turn_id": event["turn_id"],
            "think": event["output"].get("think", {}),
            "action": action,
            "observation": {
                "ok": event.get("environment_result", {}).get("ok"),
                "stdout": str(result.get("stdout", ""))[:600],
                "stderr": str(result.get("stderr", ""))[-900:],
            },
        })
    return {
        "task_id": meta["task_id"],
        "difficulty": meta["difficulty"],
        "public_problem": problem,
        "trajectory": events,
        "objective_dimensions": score["dimensions"],
        "public_completed": score["public_completed"],
        "result_passed_without_private_details": score["private_passed"],
    }


def semantic_batches(items: list[dict[str, Any]], config: dict[str, Any], schema: Path) -> list[dict[str, Any]]:
    instruction = (BENCH_ROOT / "prompts/semantic_judge.md").read_text(encoding="utf-8")
    batch_size = int(config["semantic_batch_size"])
    batches = [items[index : index + batch_size] for index in range(0, len(items), batch_size)]

    def judge(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        client = CodexClient(config["teacher_model"], output_schema=schema, reasoning_effort=config["teacher_reasoning_effort"])
        raw = client.complete([
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps({"tasks": batch}, ensure_ascii=False)},
        ])
        value = extract_json_object(raw)
        wanted = {item["task_id"] for item in batch}
        reviews = [item for item in value.get("reviews", []) if item.get("task_id") in wanted]
        if {item["task_id"] for item in reviews} != wanted:
            raise ValueError("semantic judge did not return every requested task_id")
        for review in reviews:
            component_sum = sum(float(review[key]) for key in ("problem_understanding", "decision_quality", "correction_and_memory", "evidence_integrity"))
            review["total"] = round(min(10.0, max(0.0, component_sum)), 3)
        return reviews

    reviews: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=int(config["semantic_concurrency"])) as executor:
        futures = {executor.submit(judge, batch): batch for batch in batches}
        for future in as_completed(futures):
            batch = futures[future]
            try:
                reviews.extend(future.result())
            except Exception as exc:
                for item in batch:
                    reviews.append({"task_id": item["task_id"], "unavailable": True, "error": str(exc)[:1200]})
    return reviews


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float:
        return round(statistics.mean(values), 3) if values else 0.0
    levels = {}
    for level in ("easy", "normal", "hard"):
        rows = [row for row in scores if row["difficulty"] == level]
        levels[level] = {
            "tasks": len(rows),
            "private_pass_rate": mean([100.0 * row["private_passed"] for row in rows]),
            "mean_final_score": mean([row["final_total"] for row in rows if row["final_total"] is not None]),
            "mean_objective_score_90": mean([row["objective_total"] for row in rows]),
        }
    dimension_keys = ("outcome", "trajectory", "tools", "code", "report")
    return {
        "task_count": len(scores),
        "semantically_reviewed": sum(row["semantic"] is not None for row in scores),
        "private_pass_rate": mean([100.0 * row["private_passed"] for row in scores]),
        "mean_final_score": mean([row["final_total"] for row in scores if row["final_total"] is not None]),
        "mean_objective_score_90": mean([row["objective_total"] for row in scores]),
        "mean_dimensions": {key: mean([row["dimensions"][key] for row in scores]) for key in dimension_keys},
        "mean_semantic_score_10": mean([row["semantic"]["total"] for row in scores if row["semantic"] is not None]),
        "by_difficulty": levels,
        "terminal_counts": dict(Counter("completed" if row["public_completed"] else "incomplete" for row in scores)),
        "lowest_tasks": [
            {"task_id": row["task_id"], "difficulty": row["difficulty"], "family": row["family"], "score": row["final_total"], "findings": row["findings"]}
            for row in sorted(scores, key=lambda item: item["final_total"] if item["final_total"] is not None else -1)[:15]
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BENCH_ROOT / "data")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=BENCH_ROOT / "configs/default.json")
    parser.add_argument("--skip-semantic", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    manifest = read_json(args.data_root / "MANIFEST.json")
    scores, semantic_inputs = [], []
    for meta in manifest["tasks"]:
        public_problem = read_json(args.data_root / meta["public_path"] / "test/test.json")
        trajectory_path = args.run_root / "tasks" / meta["task_id"] / "trajectory.json"
        workspace = args.run_root / "tasks" / meta["task_id"] / "workspace"
        if not trajectory_path.is_file() or not workspace.is_dir():
            trajectory = {"task_id": meta["task_id"], "terminal_status": "missing", "events": [], "invalid_attempts": []}
            private_result = {"passed": False, "errors": ["missing_trajectory_or_workspace"], "metrics": {}}
            schema_errors = ["missing_workspace"]
        else:
            trajectory = read_json(trajectory_path)
            with tempfile.TemporaryDirectory(prefix=f"eval_{meta['task_id']}_") as temp:
                view = task_view(
                    args.data_root / meta["public_path"], args.data_root / meta["private_path"], Path(temp) / "task"
                )
                schema_errors = required_schema(view, workspace)
                private_result = evaluate(view, workspace)
        score = objective_score(meta, public_problem, trajectory, workspace, private_result, schema_errors)
        scores.append(score)
        if workspace.is_dir():
            semantic_inputs.append(compact_for_semantic(meta, trajectory, score, workspace))
    write_jsonl(args.run_root / "objective_scores.jsonl", scores)

    if not args.skip_semantic:
        reviews = semantic_batches(semantic_inputs, config, BENCH_ROOT / "schemas/semantic_review.schema.json")
        review_map = {row["task_id"]: row for row in reviews if not row.get("unavailable")}
        write_jsonl(args.run_root / "semantic_reviews.jsonl", reviews)
        for score in scores:
            review = review_map.get(score["task_id"])
            score["semantic"] = review
            score["final_total"] = round(score["objective_total"] + review["total"], 3) if review else None
    write_jsonl(args.run_root / "task_scores.jsonl", scores)
    summary = aggregate(scores)
    write_json(args.run_root / "EVALUATION_SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
