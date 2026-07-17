#!/usr/bin/env python3
"""Replay raw teacher actions against the cleaned task bank and Runtime."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentic_training.harness import AgentSession, RuntimeConfig, SandboxConfig
from agentic_training.harness.errors import HarnessError


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def variants(events: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    outputs = [copy.deepcopy(event["output"]) for event in events]
    without_bad_finish = [
        copy.deepcopy(event["output"])
        for event in events
        if not (
            event["output"]["action"]["type"] == "finish"
            and not event.get("environment_result", {}).get("ok", False)
        )
    ]
    values: list[tuple[str, list[dict[str, Any]]]] = []
    if without_bad_finish and without_bad_finish[0]["action"]["type"] == "read":
        values.append(("drop_initial_read_and_failed_finish", without_bad_finish[1:]))
    if outputs and outputs[0]["action"]["type"] == "read":
        values.append(("drop_initial_read", outputs[1:]))
    if without_bad_finish != outputs:
        values.append(("drop_failed_finish", without_bad_finish))
    values.append(("original", outputs))
    deduplicated: list[tuple[str, list[dict[str, Any]]]] = []
    seen: set[str] = set()
    for name, candidate in values:
        signature = json.dumps(candidate, ensure_ascii=False, sort_keys=True)
        if signature not in seen and candidate:
            seen.add(signature)
            deduplicated.append((name, candidate))
    return deduplicated


def replay_variant(
    *,
    task_dir: Path,
    session_dir: Path,
    outputs: list[dict[str, Any]],
    sandbox: str,
    command_timeout: int,
) -> tuple[dict[str, Any], str]:
    config = RuntimeConfig(
        max_turns=max(20, len(outputs) + 2),
        no_progress_limit=5,
        sandbox=SandboxConfig(
            backend=sandbox,
            timeout_sec=command_timeout,
            cpu_time_sec=command_timeout,
        ),
    )
    session = AgentSession.create(task_dir, session_dir, config=config, overwrite=True)
    error = ""
    try:
        for output in outputs:
            if session.state["terminal_status"] != "running":
                break
            session.step(output)
    except (HarnessError, OSError, ValueError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    trajectory = session.trajectory(trajectory_id=f"{task_dir.name}_clean_replay")
    return trajectory, error


def process_task(
    raw_path: Path,
    *,
    task_root: Path,
    output_root: Path,
    sandbox: str,
    command_timeout: int,
) -> dict[str, Any]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    task_id = raw["task_id"]
    task_dir = task_root / task_id
    task_result: dict[str, Any] = {
        "task_id": task_id,
        "source": str(raw_path),
        "accepted": False,
        "selected_strategy": "",
        "variants": [],
    }
    for strategy, outputs in variants(raw["events"]):
        session_dir = output_root / "replay_sessions" / task_id / strategy
        trajectory, error = replay_variant(
            task_dir=task_dir,
            session_dir=session_dir,
            outputs=outputs,
            sandbox=sandbox,
            command_timeout=command_timeout,
        )
        accepted = bool(
            trajectory.get("terminal_status") == "completed"
            and trajectory.get("quality_gate", {}).get("passed", False)
        )
        task_result["variants"].append({
            "strategy": strategy,
            "accepted": accepted,
            "terminal_status": trajectory.get("terminal_status"),
            "turns": len(trajectory.get("events", [])),
            "error": error,
        })
        if accepted:
            trajectory.update({
                "source_trajectory": str(raw_path),
                "distillation_stage": "action_replay",
                "replay_strategy": strategy,
            })
            atomic_json(output_root / "replayed" / f"{task_id}.json", trajectory)
            task_result["accepted"] = True
            task_result["selected_strategy"] = strategy
            break
    atomic_json(output_root / "replay_results" / f"{task_id}.json", task_result)
    return task_result


def build_report(output_root: Path, results: list[dict[str, Any]]) -> None:
    accepted = sum(item["accepted"] for item in results)
    strategies = Counter(item["selected_strategy"] for item in results if item["accepted"])
    lines = [
        "# 清洁轨迹动作重放报告",
        "",
        f"- 原始任务数：{len(results)}",
        f"- 可直接迁移：{accepted}",
        f"- 必须重新求解：{len(results) - accepted}",
        f"- 可直接迁移率：{accepted / max(len(results), 1):.1%}",
        "",
        "## 迁移策略",
        "",
    ]
    lines.extend(f"- `{name}`: {count}" for name, count in sorted(strategies.items()))
    lines.extend([
        "",
        "## 结论",
        "",
        "旧轨迹只在清洁题面和新版 Harness 中重新执行后才会被接收。"
        "删除机械式首轮 `read` 或错误 `finish` 后仍不能通过的任务，不做文本替换式修补，统一进入 GPT-5.4 重新求解队列。",
    ])
    (output_root / "REPLAY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output_root / "replayed.jsonl").open("w", encoding="utf-8") as stream:
        for item in sorted(results, key=lambda value: value["task_id"]):
            path = output_root / "replayed" / f"{item['task_id']}.json"
            if path.is_file():
                stream.write(json.dumps(json.loads(path.read_text()), ensure_ascii=False) + "\n")
    atomic_json(output_root / "replay_summary.json", {
        "tasks": len(results),
        "accepted": accepted,
        "requires_rollout": len(results) - accepted,
        "strategies": dict(strategies),
        "rerun_task_ids": sorted(item["task_id"] for item in results if not item["accepted"]),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("runs/gpt54_problem_solving"))
    parser.add_argument("--task-root", type=Path, default=Path("agentic_training/problems/tasks"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/gpt54_protocol_rebuild"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--sandbox", choices=("bubblewrap", "process"), default="bubblewrap")
    parser.add_argument("--allow-unsafe-process", action="store_true")
    parser.add_argument("--command-timeout", type=int, default=180)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.sandbox == "process" and not args.allow_unsafe_process:
        raise SystemExit("process sandbox requires --allow-unsafe-process")
    raw_paths = sorted((args.raw_root / "trajectories").glob("TASK_*.json"))
    if args.limit:
        raw_paths = raw_paths[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                process_task,
                path,
                task_root=args.task_root,
                output_root=args.output_root,
                sandbox=args.sandbox,
                command_timeout=args.command_timeout,
            ): path
            for path in raw_paths
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(f"[replay] {index}/{len(raw_paths)} {result['task_id']} accepted={result['accepted']} strategy={result['selected_strategy']}", flush=True)
    build_report(args.output_root, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
