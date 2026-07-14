#!/usr/bin/env python3
"""Run one deterministic agent rollout per public benchmark task."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"
SFT2_SCRIPTS = ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(SFT2_SCRIPTS))

from common import (  # noqa: E402
    OpenAICompatibleClient,
    execute_public_action,
    extract_json_object,
    make_workspace,
    model_input,
    read_json,
    system_prompt,
    update_summary,
    validate_action_output,
    write_json,
)
from rollout_student import report_preconditions, required_artifacts_exist  # noqa: E402


def run_task(
    task_meta: dict[str, Any],
    public_root: Path,
    run_root: Path,
    client: OpenAICompatibleClient,
    config: dict[str, Any],
) -> dict[str, Any]:
    task_id = task_meta["task_id"]
    task_dir = public_root / task_id
    problem = read_json(task_dir / "test/test.json")
    task_run_root = run_root / "tasks" / task_id
    workspace = make_workspace(task_dir, task_run_root)
    summary = None
    latest_obs = None
    source_context = None
    descriptions: dict[str, str] = {}
    events: list[dict[str, Any]] = []
    invalid_attempts: list[dict[str, Any]] = []
    terminal = "max_turns"
    no_progress = 0
    max_turns = int(config["max_turns"][task_meta["difficulty"]])
    started = time.monotonic()

    for turn_id in range(max_turns):
        current_input = model_input(problem, summary, latest_obs, source_context)
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps(current_input, ensure_ascii=False)},
        ]
        output = None
        for retry in range(2):
            raw = client.complete(
                messages,
                temperature=config["temperature"] if retry == 0 else 0.0,
                top_p=config["top_p"],
                max_tokens=config["max_tokens"],
            )
            try:
                candidate = extract_json_object(raw)
                validate_action_output(candidate)
                output = candidate
                break
            except (json.JSONDecodeError, ValueError) as exc:
                invalid_attempts.append({"turn_id": turn_id, "retry": retry, "error": str(exc), "raw": raw[:4000]})
                messages.extend([
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"上一输出无法执行：{exc}。状态不变，只重新输出一个符合 schema 的 JSON 对象。"},
                ])
        if output is None:
            terminal = "schema_failure"
            break

        action = output["action"]
        protocol_error = None
        if source_context is not None and action["type"] != "edit":
            protocol_error = "source_context is present; edit is required"
        elif action["type"] == "read" and (latest_obs is None or latest_obs.get("ok", True)):
            protocol_error = "read requires a failed latest_obs"
        elif action["type"] == "edit" and action.get("path") not in {
            item["path"] for item in (source_context or {}).get("files", [])
        }:
            protocol_error = "edit target is absent from source_context"
        if protocol_error:
            invalid_attempts.append({"turn_id": turn_id, "error": protocol_error, "output": output})
            terminal = "protocol_failure"
            break

        if action["type"] == "report":
            allowed, reason = report_preconditions(events, workspace, problem)
            if not allowed:
                observation = {"action": "report", "ok": False, "results": {"stderr": f"ReportPreconditionError: {reason}"}}
                changed, read_context = [], None
            else:
                observation, changed, read_context = execute_public_action(workspace, action, config["run_timeout_sec"])
        else:
            observation, changed, read_context = execute_public_action(workspace, action, config["run_timeout_sec"])

        for item in output["memory_update"].get("files", []):
            descriptions[item["path"]] = item["description"]
        event = {
            "turn_id": turn_id,
            "input": current_input,
            "output": output,
            "environment_result": observation,
            "files_changed": changed,
        }
        events.append(event)
        try:
            summary = update_summary(summary, output, observation, changed, descriptions, turn_id + 1)
        except ValueError as exc:
            invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})
            terminal = "memory_failure"
            break

        if action["type"] == "read" and observation["ok"]:
            source_context = copy.deepcopy(read_context)
        else:
            latest_obs = copy.deepcopy(observation)
            if action["type"] == "edit":
                source_context = None
        if changed or (action["type"] == "run" and observation["ok"]):
            no_progress = 0
        else:
            no_progress += 1
        if action["type"] == "report" and observation["ok"]:
            terminal = "completed"
            break
        if no_progress >= 5:
            terminal = "no_progress"
            break

    successful_runs = sum(
        event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"]
        for event in events
    )
    trajectory = {
        "trajectory_id": f"{task_id}_benchmark",
        "task_id": task_id,
        "difficulty": task_meta["difficulty"],
        "family": task_meta["family"],
        "terminal_status": terminal,
        "public_gate": {
            "passed": terminal == "completed" and required_artifacts_exist(workspace, problem, include_report=True) and successful_runs >= 2,
            "required_artifacts": required_artifacts_exist(workspace, problem, include_report=True),
            "successful_runs": successful_runs,
        },
        "events": events,
        "invalid_attempts": invalid_attempts,
        "final_summary": summary,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "workspace": str(workspace.relative_to(run_root)),
    }
    write_json(task_run_root / "trajectory.json", trajectory)
    return trajectory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BENCH_ROOT / "data")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=BENCH_ROOT / "configs/default.json")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--concurrency", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    manifest = read_json(args.data_root / "MANIFEST.json")
    tasks = manifest["tasks"][: args.limit] if args.limit else manifest["tasks"]
    base_url = args.base_url or config["base_url"]
    model = args.model or config["served_model_name"]
    concurrency = args.concurrency or config["rollout_concurrency"]
    client = OpenAICompatibleClient(base_url, model)
    args.run_root.mkdir(parents=True, exist_ok=True)

    pending = []
    for row in tasks:
        path = args.run_root / "tasks" / row["task_id"] / "trajectory.json"
        if path.exists() and not args.overwrite:
            continue
        pending.append(row)
    print(f"[benchmark] pending={len(pending)} total={len(tasks)} concurrency={concurrency}", flush=True)
    results = []
    if concurrency <= 1:
        for index, row in enumerate(pending, 1):
            print(f"[benchmark] {index}/{len(pending)} {row['task_id']} {row['difficulty']} {row['family']}", flush=True)
            results.append(run_task(row, args.data_root / "public/tasks", args.run_root, client, config))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(run_task, row, args.data_root / "public/tasks", args.run_root, client, config): row for row in pending}
            for index, future in enumerate(as_completed(futures), 1):
                row = futures[future]
                try:
                    trajectory = future.result()
                except Exception as exc:
                    trajectory = {
                        "trajectory_id": f"{row['task_id']}_benchmark",
                        "task_id": row["task_id"],
                        "difficulty": row["difficulty"],
                        "family": row["family"],
                        "terminal_status": "endpoint_failure",
                        "events": [],
                        "invalid_attempts": [{"turn_id": 0, "error": str(exc)}],
                        "final_summary": None,
                    }
                    write_json(args.run_root / "tasks" / row["task_id"] / "trajectory.json", trajectory)
                results.append(trajectory)
                print(f"[benchmark] {index}/{len(pending)} {row['task_id']} terminal={trajectory['terminal_status']}", flush=True)
    all_trajectories = [
        read_json(args.run_root / "tasks" / row["task_id"] / "trajectory.json")
        for row in tasks
        if (args.run_root / "tasks" / row["task_id"] / "trajectory.json").exists()
    ]
    write_json(args.run_root / "ROLLOUT_SUMMARY.json", {
        "task_count": len(tasks),
        "trajectory_count": len(all_trajectories),
        "terminal_counts": {
            status: sum(item["terminal_status"] == status for item in all_trajectories)
            for status in sorted({item["terminal_status"] for item in all_trajectories})
        },
    })
    return 0 if len(all_trajectories) == len(tasks) else 2


if __name__ == "__main__":
    raise SystemExit(main())

