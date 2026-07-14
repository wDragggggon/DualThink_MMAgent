#!/usr/bin/env python3
"""Review student traces, replay corrected actions, and preserve real observations."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

from jsonschema import Draft202012Validator

from common import (
    DATA_ROOT,
    PIPELINE_ROOT,
    ACTION_SCHEMA,
    CodexClient,
    OpenAICompatibleClient,
    execute_public_action,
    extract_json_object,
    load_config,
    make_workspace,
    model_input,
    read_json,
    task_dirs,
    update_summary,
    validate_action_output,
    write_json,
)
from rollout_student import report_preconditions, required_artifacts_exist
from evaluate_workspace import evaluate as private_evaluate


REVIEW_SCHEMA_PATH = PIPELINE_ROOT / "schemas/teacher_review.schema.json"
REVIEW_SCHEMA = read_json(REVIEW_SCHEMA_PATH)
ACTION_SCHEMA_INLINE = copy.deepcopy(ACTION_SCHEMA)
ACTION_DEFS = ACTION_SCHEMA_INLINE.pop("$defs", {})
ACTION_SCHEMA_INLINE.pop("$schema", None)
REVIEW_SCHEMA.setdefault("$defs", {}).update(ACTION_DEFS)
REVIEW_SCHEMA["properties"]["corrected_outputs"]["items"] = ACTION_SCHEMA_INLINE
REVIEW_VALIDATOR = Draft202012Validator(REVIEW_SCHEMA)


def compact_student_trace(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "trajectory_id": trajectory["trajectory_id"],
        "terminal_status": trajectory["terminal_status"],
        "quality_gate": trajectory.get("quality_gate", {}),
        "invalid_attempts": trajectory.get("invalid_attempts", []),
        "events": [
            {
                "turn_id": event["turn_id"],
                "output": event["output"],
                "environment_result": event["environment_result"],
                "files_changed": event.get("files_changed", []),
            }
            for event in trajectory.get("events", [])
        ],
    }


def teacher_messages(
    problem: Dict[str, Any],
    student: Dict[str, Any],
    prior_attempt: Dict[str, Any] | None,
) -> list[Dict[str, str]]:
    instruction = (PIPELINE_ROOT / "prompts/teacher_review.md").read_text(encoding="utf-8")
    payload: Dict[str, Any] = {
        "problem": problem,
        "student_trace": compact_student_trace(student),
        "required_output_shape": {
            "reviews": [{"turn_id": 0, "verdict": "keep|revise|drop", "reason": "..."}],
            "corrected_outputs": ["完整的 think/action/memory_update 对象，按执行顺序排列"],
            "rule_candidates": [{"rule": "...", "failure_mode": "...", "scope": "至少三个任务族"}],
            "summary": "审校总结",
        },
        "corrected_output_schema": ACTION_SCHEMA,
    }
    if prior_attempt is not None:
        payload["previous_teacher_attempt"] = prior_attempt
        payload["revision_instruction"] = "上一修正版已经由 harness 重放。请根据真实 replay 结果返回一条完整的新 corrected_outputs，不要只给差异。"
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def validate_review(review: Dict[str, Any]) -> None:
    errors = sorted(REVIEW_VALIDATOR.iter_errors(review), key=lambda error: list(error.path))
    if errors:
        raise ValueError("teacher review schema failed: " + "; ".join(error.message for error in errors[:8]))
    for output in review["corrected_outputs"]:
        validate_action_output(output)
    action_types = [output["action"]["type"] for output in review["corrected_outputs"]]
    if action_types.count("run") < 2:
        raise ValueError("teacher review protocol failed: corrected_outputs requires at least two run actions")
    if action_types[-1] != "report":
        raise ValueError("teacher review protocol failed: final corrected_outputs action must be report")


def replay_outputs(
    task_dir: Path,
    outputs: list[Dict[str, Any]],
    timeout: int,
) -> Dict[str, Any]:
    problem = read_json(task_dir / "test/test.json")
    with tempfile.TemporaryDirectory(prefix=f"teacher_{problem['problem_id']}_") as temp:
        workspace = make_workspace(task_dir, Path(temp))
        summary = None
        latest_obs = None
        source_context = None
        descriptions: Dict[str, str] = {}
        events = []
        terminal = "actions_exhausted"

        for turn_id, output in enumerate(outputs):
            current_input = model_input(problem, summary, latest_obs, source_context)
            action = output["action"]
            protocol_error = None
            if source_context is not None and action["type"] != "edit":
                protocol_error = "source_context is present; next action must edit the read file"
            elif action["type"] == "read" and (latest_obs is None or latest_obs.get("ok", True)):
                protocol_error = "read requires failed latest_obs"
            elif action["type"] == "edit" and action.get("path") not in {
                item["path"] for item in (source_context or {}).get("files", [])
            }:
                protocol_error = "edit target is absent from source_context"
            if protocol_error:
                return {
                    "terminal_status": "protocol_failure",
                    "quality_gate": {"passed": False, "reason": protocol_error},
                    "events": events,
                    "failure": {"turn_id": turn_id, "reason": protocol_error, "output": output},
                }

            if action["type"] == "report":
                allowed, reason = report_preconditions(events, workspace, problem, action)
                if not allowed:
                    observation = {"action": "report", "ok": False, "results": {"stderr": f"ReportPreconditionError: {reason}"}}
                    changed, read_context = [], None
                else:
                    observation, changed, read_context = execute_public_action(workspace, action, timeout)
            else:
                observation, changed, read_context = execute_public_action(workspace, action, timeout)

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
                return {
                    "terminal_status": "memory_failure",
                    "quality_gate": {"passed": False, "reason": str(exc)},
                    "events": events,
                    "failure": {"turn_id": turn_id, "reason": str(exc), "output": output},
                }

            if action["type"] == "read" and observation["ok"]:
                source_context = copy.deepcopy(read_context)
            else:
                latest_obs = copy.deepcopy(observation)
                if action["type"] == "edit":
                    source_context = None
            if action["type"] == "report" and observation["ok"]:
                terminal = "completed"
                break

        successful_runs = sum(event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"] for event in events)
        artifacts = required_artifacts_exist(workspace, problem, include_report=True)
        private_evaluation = private_evaluate(task_dir, workspace) if terminal == "completed" and artifacts else {
            "passed": False,
            "errors": ["public_quality_gate_failed"],
            "metrics": {},
        }
        public_pass = terminal == "completed" and artifacts and successful_runs >= 2
        gate = {
            "passed": public_pass and private_evaluation["passed"],
            "public_passed": public_pass,
            "required_artifacts": artifacts,
            "successful_runs": successful_runs,
            "private_evaluator_passed": private_evaluation["passed"],
        }
        return {
            "trajectory_id": f"{problem['problem_id']}_teacher_corrected",
            "task_id": problem["problem_id"],
            "terminal_status": terminal,
            "quality_gate": gate,
            "events": events,
            "final_summary": summary,
            "private_evaluation": private_evaluation,
        }


def structural_review(student: Dict[str, Any]) -> Dict[str, Any]:
    outputs = [event["output"] for event in student.get("events", [])]
    return {
        "reviews": [
            {"turn_id": event["turn_id"], "verdict": "keep", "reason": "结构 smoke test 保留原始学生动作。"}
            for event in student.get("events", [])
        ],
        "corrected_outputs": outputs,
        "rule_candidates": [],
        "summary": "仅执行结构重放，未调用语义教师。",
    }


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(DATA_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def existing_retry_context(review_path: Path, corrected_path: Path) -> Dict[str, Any] | None:
    if not review_path.is_file() or not corrected_path.is_file():
        return None
    review = read_json(review_path)
    replay = read_json(corrected_path)
    if replay.get("quality_gate", {}).get("passed"):
        return None
    gate = replay.get("quality_gate", {})
    public_gate = {
        key: gate[key]
        for key in ("public_passed", "required_artifacts", "successful_runs", "reason")
        if key in gate
    }
    context: Dict[str, Any] = {
        "previous_summary": (review.get("final_review") or {}).get("summary", ""),
        "public_replay": {
            "terminal_status": replay.get("terminal_status"),
            "quality_gate": public_gate,
            "failure": replay.get("failure"),
        },
        "retry_instruction": "上一候选未进入最终数据集。只依据公开题面重新推导，优先修复公开重放失败；若公开重放已完成，则独立重写核心算法并加强公开自检。",
    }
    return context


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, default=DATA_ROOT / "tasks")
    parser.add_argument("--selected-root", type=Path, default=DATA_ROOT / "selected_rollouts")
    parser.add_argument("--review-root", type=Path, default=DATA_ROOT / "teacher_reviews")
    parser.add_argument("--corrected-root", type=Path, default=DATA_ROOT / "corrected_trajectories")
    parser.add_argument("--backend", choices=["codex", "openai", "structural"], default="codex")
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--base-url", default="http://127.0.0.1:9000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-list", type=Path, help="newline-delimited task IDs to process")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.backend == "codex":
        # The teacher prompt carries the full action schema and the response is
        # validated locally. Codex structured output cannot resolve the action
        # schema's external reference in the review wrapper.
        client: Any = CodexClient(
            args.model,
            reasoning_effort=args.reasoning_effort,
        )
    elif args.backend == "openai":
        client = OpenAICompatibleClient(args.base_url, args.model, args.api_key)
    else:
        client = None

    allowed_tasks = None
    if args.task_list is not None:
        allowed_tasks = {
            line.strip()
            for line in args.task_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

    pending = []
    for task_dir in task_dirs(args.tasks_root):
        if allowed_tasks is not None and task_dir.name not in allowed_tasks:
            continue
        selected_path = args.selected_root / f"{task_dir.name}.json"
        if not selected_path.exists():
            continue
        corrected_path = args.corrected_root / f"{task_dir.name}.json"
        if corrected_path.exists() and not args.overwrite:
            existing = read_json(corrected_path)
            if existing.get("quality_gate", {}).get("passed"):
                continue
        pending.append(task_dir)
    if args.limit:
        pending = pending[: args.limit]
    print_lock = threading.Lock()

    def process(task_dir: Path) -> str:
        selected_path = args.selected_root / f"{task_dir.name}.json"
        corrected_path = args.corrected_root / f"{task_dir.name}.json"
        problem = read_json(task_dir / "test/test.json")
        student = read_json(selected_path)
        attempts = []
        prior = existing_retry_context(args.review_root / f"{task_dir.name}.json", corrected_path)
        final_review = None
        replay = None
        for revision in range(config["teacher_revision_limit"]):
            if args.backend == "structural":
                review = structural_review(student)
            else:
                try:
                    raw = client.complete(
                        teacher_messages(problem, student, prior),
                        temperature=0.1,
                        top_p=0.9,
                        max_tokens=16000,
                    )
                    review = extract_json_object(raw)
                except Exception as exc:
                    attempts.append({"revision": revision, "teacher_error": str(exc)})
                    prior = attempts[-1]
                    continue
            try:
                validate_review(review)
            except ValueError as exc:
                attempts.append({"revision": revision, "schema_error": str(exc), "review": review})
                prior = attempts[-1]
                continue
            replay = replay_outputs(task_dir, review["corrected_outputs"], config["run_timeout_sec"])
            attempts.append({"revision": revision, "review": review, "replay_status": replay["terminal_status"], "quality_gate": replay["quality_gate"]})
            final_review = review
            if replay["quality_gate"]["passed"]:
                break
            # Never reveal private evaluator details to either student or teacher.
            if replay["quality_gate"].get("public_passed") and not replay["quality_gate"].get("private_evaluator_passed"):
                break
            prior = {
                "review": review,
                "replay": {
                    "terminal_status": replay["terminal_status"],
                    "quality_gate": {
                        key: value
                        for key, value in replay["quality_gate"].items()
                        if key not in {"private_evaluator_passed", "passed"}
                    },
                    "events": replay["events"],
                    "failure": replay.get("failure"),
                },
            }
            if args.backend == "structural":
                break

        review_record = {
            "task_id": task_dir.name,
            "student_trajectory_id": student["trajectory_id"],
            "backend": args.backend,
            "attempts": attempts,
            "accepted": bool(replay and replay["quality_gate"]["passed"]),
            "final_review": final_review,
        }
        write_json(args.review_root / f"{task_dir.name}.json", review_record)
        if replay is not None:
            replay["teacher_review_path"] = display_path(args.review_root / f"{task_dir.name}.json")
            replay["student_trace_path"] = display_path(selected_path)
            write_json(corrected_path, replay)
        with print_lock:
            print(f"[teacher] {task_dir.name} accepted={review_record['accepted']}", flush=True)
        return task_dir.name

    if args.backend == "structural" or args.concurrency <= 1:
        for task_dir in pending:
            process(task_dir)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(process, task_dir) for task_dir in pending]
            for future in as_completed(futures):
                future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
