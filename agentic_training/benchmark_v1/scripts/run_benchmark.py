#!/usr/bin/env python3
"""Run one deterministic agent rollout per public benchmark task."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = ROOT / "agentic_training/benchmark_v1"
SFT2_SCRIPTS = ROOT / "agentic_training/sft2_pipeline/scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SFT2_SCRIPTS))

from agentic_training.harness import (  # noqa: E402
    AgentSession,
    HarnessError,
    MemoryStateError,
    ProtocolError,
    RuntimeConfig,
    SandboxConfig,
    validate_action_output,
)

from common import (  # noqa: E402
    OpenAICompatibleClient,
    extract_json_object,
    read_json,
    system_prompt,
    write_json,
)


def run_task(
    task_meta: dict[str, Any],
    public_root: Path,
    run_root: Path,
    client: OpenAICompatibleClient,
    config: dict[str, Any],
) -> dict[str, Any]:
    task_id = task_meta["task_id"]
    task_dir = public_root / task_id
    task_run_root = run_root / "tasks" / task_id
    invalid_attempts: list[dict[str, Any]] = []
    max_turns = int(config["max_turns"][task_meta["difficulty"]])
    session = AgentSession.create(
        task_dir,
        task_run_root,
        config=RuntimeConfig(
            max_turns=max_turns,
            no_progress_limit=5,
            sandbox=SandboxConfig.from_env(timeout_sec=int(config["run_timeout_sec"])),
        ),
        overwrite=True,
    )
    started = time.monotonic()

    while (
        session.state["terminal_status"] == "running"
        and session.state["turn_id"] < session.config.max_turns
    ):
        turn_id = session.state["turn_id"]
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps(session.current_input(), ensure_ascii=False)},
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
            except (json.JSONDecodeError, ValueError, HarnessError) as exc:
                invalid_attempts.append({"turn_id": turn_id, "retry": retry, "error": str(exc), "raw": raw[:4000]})
                messages.extend([
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"上一输出无法执行：{exc}。状态不变，只重新输出一个符合 schema 的 JSON 对象。"},
                ])
        if output is None:
            session.mark_terminal("schema_failure", "model failed schema correction")
            break
        try:
            session.step(output)
        except ProtocolError as exc:
            invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})
            session.mark_terminal("protocol_failure", str(exc))
            break
        except MemoryStateError as exc:
            invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})
            break

    if session.state["terminal_status"] == "running":
        session.mark_terminal("max_turns", "configured turn limit reached")
    trajectory = session.trajectory(trajectory_id=f"{task_id}_benchmark")
    trajectory.update({
        "difficulty": task_meta["difficulty"],
        "family": task_meta["family"],
        "public_gate": trajectory["quality_gate"],
        "invalid_attempts": invalid_attempts,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "workspace": str(session.workspace.relative_to(run_root)),
    })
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
