#!/usr/bin/env python3
"""Run the SFT-1 student through the real harness and select one trace per task."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentic_training.harness import (  # noqa: E402
    AgentSession,
    HarnessError,
    MemoryStateError,
    ProtocolError,
    RuntimeConfig,
    SandboxConfig,
    validate_action_output,
)

from common import (
    DATA_ROOT,
    OpenAICompatibleClient,
    extract_json_object,
    load_config,
    read_json,
    system_prompt,
    task_dirs,
    trajectory_score,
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
        sandbox = SandboxConfig.from_env(timeout_sec=int(config["run_timeout_sec"]))
        if isinstance(client, SmokeClient):
            sandbox = SandboxConfig(backend="process", timeout_sec=30, cpu_time_sec=30)
        session = AgentSession.create(
            task_dir,
            Path(temp),
            config=RuntimeConfig(max_turns=max_turns, sandbox=sandbox),
            overwrite=True,
        )
        invalid_attempts = []

        while (
            session.state["terminal_status"] == "running"
            and session.state["turn_id"] < session.config.max_turns
        ):
            turn_id = session.state["turn_id"]
            current_input = session.current_input()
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
                except (json.JSONDecodeError, ValueError, HarnessError) as exc:
                    invalid_attempts.append({"turn_id": turn_id, "retry": retry, "raw": raw, "error": str(exc)})
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": f"上一输出无法执行：{exc}。保持当前状态不变，只重新输出一个符合 schema 的 JSON 对象。"})
            if output is None:
                session.mark_terminal("schema_failure", "model failed schema correction")
                break
            try:
                session.step(output)
            except ProtocolError as exc:
                invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})
                session.mark_terminal("protocol_failure", str(exc))
            except MemoryStateError as exc:
                invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})

        if session.state["terminal_status"] == "running":
            session.mark_terminal("max_turns", "configured turn limit reached")

        trajectory = session.trajectory(trajectory_id=trajectory_id)
        trajectory["rollout_id"] = rollout_id
        trajectory["invalid_attempts"] = invalid_attempts
        return trajectory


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
