#!/usr/bin/env python3
"""Run the SFT-1 student through the real harness and select one trace per task."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

from common import (
    DATA_ROOT,
    OpenAICompatibleClient,
    execute_public_action,
    extract_json_object,
    load_config,
    make_workspace,
    model_input,
    read_json,
    system_prompt,
    task_dirs,
    trajectory_score,
    update_summary,
    validate_action_output,
    write_json,
)


class SmokeClient:
    """Small deterministic client for an offline executor smoke test."""

    def __init__(self) -> None:
        self.turn = 0

    def complete(self, *_: Any, **__: Any) -> str:
        if self.turn == 0:
            output = {
                "think": {"plan": "先创建只读数据画像脚本，确认公开 CSV 的字段和行数。", "config": "使用 pandas；每个文件只输出 shape 和 columns。"},
                "action": {"type": "code", "path": ".agent/profile.py", "content": "from pathlib import Path\nimport pandas as pd\nfor p in sorted(Path('test/data').glob('*.csv')):\n    d=pd.read_csv(p)\n    print(p.name, d.shape, list(d.columns))\n"},
                "memory_update": {"goal": "根据公开数据完成题目要求。", "hard_constraints": ["输出文件结构必须符合题目要求。"], "state": "创建数据画像脚本。", "files": [{"path": ".agent/profile.py", "description": "使用 pandas 输出公开 CSV 行列与字段的数据画像脚本"}]},
            }
        else:
            output = {
                "think": {"plan": "执行已经创建的数据画像脚本并读取真实结果。", "config": "cmd=python .agent/profile.py。"},
                "action": {"type": "run", "cmd": "python .agent/profile.py"},
                "memory_update": {"state": "执行数据画像脚本，下一步依据输出建模。", "files": []},
            }
        self.turn += 1
        return json.dumps(output, ensure_ascii=False)


def required_artifacts_exist(workspace: Path, problem: Dict[str, Any], include_report: bool = False) -> bool:
    for spec in problem.get("required_outputs", []):
        path = workspace / spec["path"]
        if not include_report and path.suffix.lower() == ".md":
            continue
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def report_preconditions(
    events: list[Dict[str, Any]],
    workspace: Path,
    problem: Dict[str, Any],
    report_action: Dict[str, Any] | None = None,
) -> tuple[bool, str]:
    required_outputs = {
        spec["path"]
        for spec in problem.get("required_outputs", [])
        if Path(spec["path"]).suffix.lower() != ".md"
    }
    report_paths = {
        spec["path"]
        for spec in problem.get("required_outputs", [])
        if Path(spec["path"]).suffix.lower() == ".md"
    }
    if report_action is not None and report_paths and report_action.get("path") not in report_paths:
        return False, "report path must match a required markdown output"
    if not required_artifacts_exist(workspace, problem):
        return False, "required non-report artifacts are missing or empty"

    output_runs = []
    successful_runs = []
    for index, event in enumerate(events):
        if event["output"]["action"]["type"] != "run" or not event["environment_result"]["ok"]:
            continue
        successful_runs.append(index)
        if required_outputs.intersection(event.get("files_changed", [])):
            output_runs.append(index)
    if not output_runs:
        return False, "report requires a successful main run that generated required artifacts"
    if not any(index > output_runs[-1] for index in successful_runs):
        return False, "report requires a successful independent self-check after artifact generation"
    return True, ""


def run_one(
    task_dir: Path,
    rollout_id: int,
    client: Any,
    config: Dict[str, Any],
    max_turns: int,
) -> Dict[str, Any]:
    problem = read_json(task_dir / "test/test.json")
    trajectory_id = f"{problem['problem_id']}_student_{rollout_id:02d}"
    with tempfile.TemporaryDirectory(prefix=f"{trajectory_id}_") as temp:
        workspace = make_workspace(task_dir, Path(temp))
        summary = None
        latest_obs = None
        source_context = None
        descriptions: Dict[str, str] = {}
        events, invalid_attempts = [], []
        no_progress = 0
        terminal = "max_turns"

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
                    temperature=config["temperature"] if retry == 0 else 0.1,
                    top_p=config["top_p"],
                    max_tokens=config["max_tokens"],
                )
                try:
                    candidate = extract_json_object(raw)
                    validate_action_output(candidate)
                    output = candidate
                    break
                except (json.JSONDecodeError, ValueError) as exc:
                    invalid_attempts.append({"turn_id": turn_id, "retry": retry, "raw": raw, "error": str(exc)})
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": f"上一输出无法执行：{exc}。保持当前状态不变，只重新输出一个符合 schema 的 JSON 对象。"})
            if output is None:
                terminal = "schema_failure"
                break

            action = output["action"]
            if source_context is not None and action["type"] != "edit":
                invalid_attempts.append({"turn_id": turn_id, "error": "source_context is present; edit is required", "output": output})
                terminal = "protocol_failure"
                break
            if action["type"] == "read" and (latest_obs is None or latest_obs.get("ok", True)):
                invalid_attempts.append({"turn_id": turn_id, "error": "read requires a failed latest_obs", "output": output})
                terminal = "protocol_failure"
                break
            if action["type"] == "edit":
                visible = {item["path"] for item in (source_context or {}).get("files", [])}
                if action.get("path") not in visible:
                    invalid_attempts.append({"turn_id": turn_id, "error": "edit target is absent from source_context", "output": output})
                    terminal = "protocol_failure"
                    break
            if action["type"] == "report":
                allowed, reason = report_preconditions(events, workspace, problem, action)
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

        successful_runs = sum(event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"] for event in events)
        quality_gate = {
            "passed": terminal == "completed" and required_artifacts_exist(workspace, problem, include_report=True) and successful_runs >= 2,
            "required_artifacts": required_artifacts_exist(workspace, problem, include_report=True),
            "successful_runs": successful_runs,
        }
        return {
            "trajectory_id": trajectory_id,
            "task_id": problem["problem_id"],
            "rollout_id": rollout_id,
            "terminal_status": terminal,
            "quality_gate": quality_gate,
            "events": events,
            "invalid_attempts": invalid_attempts,
            "final_summary": summary,
        }


def select_task(raw_dir: Path, selected_dir: Path, task_id: str) -> None:
    candidates = [read_json(path) for path in sorted((raw_dir / task_id).glob("rollout_*.json"))]
    if not candidates:
        return
    chosen = max(candidates, key=trajectory_score)
    write_json(selected_dir / f"{task_id}.json", {
        **chosen,
        "selection": {
            "candidate_count": len(candidates),
            "score": trajectory_score(chosen),
            "policy": "completed and quality-gated first; longest useful trace then wins",
        },
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, default=DATA_ROOT / "tasks")
    parser.add_argument("--raw-root", type=Path, default=DATA_ROOT / "raw_rollouts")
    parser.add_argument("--selected-root", type=Path, default=DATA_ROOT / "selected_rollouts")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--rollouts-per-task", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--one-per-family", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-client", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    config = load_config(args.config)
    rollouts = args.rollouts_per_task or config["rollouts_per_task"]
    max_turns = args.max_turns or config["max_turns"]
    client = SmokeClient() if args.smoke_client else OpenAICompatibleClient(
        config["student_base_url"], config["student_model_name"], api_key="EMPTY"
    )

    selected_tasks = task_dirs(args.tasks_root)
    if args.one_per_family:
        manifest = read_json(DATA_ROOT / "MANIFEST.json")
        first_ids = []
        seen = set()
        for row in manifest["tasks"]:
            if row["family"] not in seen:
                seen.add(row["family"])
                first_ids.append(row["task_id"])
        wanted = set(first_ids)
        selected_tasks = [path for path in selected_tasks if path.name in wanted]
    if args.limit:
        selected_tasks = selected_tasks[: args.limit]
    print_lock = threading.Lock()

    def process(index_and_task: tuple[int, Path]) -> str:
        index, task_dir = index_and_task
        task_id = task_dir.name
        with print_lock:
            print(f"[student] {index}/{len(selected_tasks)} {task_id}", flush=True)
        for rollout_id in range(rollouts):
            destination = args.raw_root / task_id / f"rollout_{rollout_id:02d}.json"
            if destination.exists() and not args.overwrite:
                existing = read_json(destination)
                if existing.get("terminal_status") != "endpoint_failure":
                    continue
            try:
                trajectory = run_one(task_dir, rollout_id, client, config, max_turns)
            except Exception as exc:
                trajectory = {
                    "trajectory_id": f"{task_id}_student_{rollout_id:02d}",
                    "task_id": task_id,
                    "rollout_id": rollout_id,
                    "terminal_status": "endpoint_failure",
                    "quality_gate": {
                        "passed": False,
                        "required_artifacts": False,
                        "successful_runs": 0,
                    },
                    "events": [],
                    "invalid_attempts": [{"turn_id": 0, "error": str(exc)}],
                    "final_summary": None,
                }
                with print_lock:
                    print(f"[student-error] {task_id} rollout={rollout_id}: {exc}", flush=True)
            write_json(destination, trajectory)
        select_task(args.raw_root, args.selected_root, task_id)
        return task_id

    if args.smoke_client or args.concurrency <= 1:
        for item in enumerate(selected_tasks, 1):
            process(item)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(process, item) for item in enumerate(selected_tasks, 1)]
            for future in as_completed(futures):
                future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
