#!/usr/bin/env python3
"""Solve a public problem bank with GPT-5.4 through the project Harness."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentic_training.harness.client import extract_json_object
from agentic_training.harness.config import RuntimeConfig, SandboxConfig
from agentic_training.harness.errors import HarnessError
from agentic_training.harness.runtime import AgentSession
from agentic_training.harness.schemas import REGISTRY


DEFAULT_MANIFEST = REPO_ROOT / "agentic_training/problems/manifest.json"
DEFAULT_PROMPT = REPO_ROOT / "agentic_training/prompts/system_prompt.md"
TOOL_EVENT_TYPES = {"command_execution", "mcp_tool_call", "file_change", "web_search"}


def now_text() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def parse_event_stream(text: str) -> tuple[str | None, set[str]]:
    thread_id = None
    tool_types: set[str] = set()
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            thread_id = event.get("thread_id") or thread_id
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in TOOL_EVENT_TYPES:
            tool_types.add(str(item["type"]))
    return thread_id, tool_types


@dataclass
class ModelCall:
    ok: bool
    response: str
    thread_id: str | None
    error: str
    tool_events: list[str]


@dataclass
class AttemptResult:
    problem_id: str
    attempt: int
    accepted: bool
    terminal_status: str
    turns: int
    quality_gate: dict[str, Any]
    session_dir: str
    trajectory_path: str
    error: str = ""


class CodexGPT54Client:
    def __init__(
        self,
        *,
        model: str,
        reasoning_effort: str,
        timeout_sec: int,
        call_retries: int,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_sec = timeout_sec
        self.call_retries = call_retries

    def _command(
        self,
        *,
        thread_id: str | None,
        control_dir: Path,
        output_path: Path,
    ) -> list[str]:
        config = f"model_reasoning_effort={self.reasoning_effort}"
        if thread_id:
            return [
                "codex", "exec", "resume", "--json", "--ignore-user-config",
                "--skip-git-repo-check", "-m", self.model, "-c", config,
                "-o", str(output_path), thread_id, "-",
            ]
        return [
            "codex", "exec", "--json", "--ignore-user-config",
            "--sandbox", "read-only", "--skip-git-repo-check",
            "-C", str(control_dir), "-m", self.model, "-c", config,
            "-o", str(output_path), "-",
        ]

    def complete(
        self,
        *,
        prompt: str,
        thread_id: str | None,
        call_dir: Path,
        call_name: str,
    ) -> ModelCall:
        call_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = call_dir / f"{call_name}.prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        last_error = ""
        current_thread = thread_id
        for retry in range(1, self.call_retries + 1):
            prefix = f"{call_name}.call_{retry:02d}"
            output_path = call_dir / f"{prefix}.response.txt"
            output_path.unlink(missing_ok=True)
            command = self._command(
                thread_id=current_thread,
                control_dir=call_dir,
                output_path=output_path,
            )
            started = time.time()
            try:
                result = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=self.timeout_sec,
                    check=False,
                    cwd=call_dir,
                )
            except subprocess.TimeoutExpired as exc:
                last_error = f"codex call timed out after {self.timeout_sec}s: {exc}"
                (call_dir / f"{prefix}.stderr.txt").write_text(last_error, encoding="utf-8")
                if retry < self.call_retries:
                    time.sleep(min(2 ** retry, 30))
                continue
            (call_dir / f"{prefix}.events.jsonl").write_text(result.stdout, encoding="utf-8")
            (call_dir / f"{prefix}.stderr.txt").write_text(result.stderr, encoding="utf-8")
            parsed_thread, tool_events = parse_event_stream(result.stdout)
            current_thread = parsed_thread or current_thread
            metadata = {
                "return_code": result.returncode,
                "elapsed_sec": round(time.time() - started, 3),
                "thread_id": current_thread,
                "tool_events": sorted(tool_events),
            }
            atomic_json(call_dir / f"{prefix}.meta.json", metadata)
            if result.returncode != 0:
                last_error = f"codex exited with {result.returncode}: {result.stderr[-2000:]}"
            elif tool_events:
                last_error = f"model attempted disallowed Codex tools: {sorted(tool_events)}"
            elif not output_path.is_file():
                last_error = "codex did not write the final response file"
            else:
                response = output_path.read_text(encoding="utf-8").strip()
                if response:
                    return ModelCall(True, response, current_thread, "", sorted(tool_events))
                last_error = "codex returned an empty response"
            if retry < self.call_retries:
                time.sleep(min(2 ** retry, 30))
        return ModelCall(False, "", current_thread, last_error, [])


def correction_prompt(error: Exception | str) -> str:
    return (
        "上一输出没有通过外部 Harness 的动作 Schema，当前任务状态没有变化。"
        f"错误为：{error}。不要调用 Codex 工具，不要使用 Markdown 代码块，也不要解释格式错误。"
        "只重新输出一个 JSON 对象，且只能包含 reason、action；action 必须是 write、read、run、finish 之一并包含该动作要求的全部字段。"
    )


def action_prompt(system_prompt: str, current_input: str, *, first_turn: bool, attempt_hint: str) -> str:
    prefix = system_prompt + "\n\n" if first_turn else ""
    retry = f"\n\n# 上一次完整尝试的提示\n{attempt_hint}" if attempt_hint else ""
    return (
        prefix
        + "你正在通过外部 Agent Runtime 解题。本轮禁止调用 Codex 自带工具，也不要直接访问文件系统；"
        "文件读取、写入和程序执行都必须通过你输出的单个 Harness action 完成。"
        "不要使用 Markdown 代码块，最终回复只能是动作 JSON。\n\n"
        + current_input
        + retry
    )


def obtain_action(
    client: CodexGPT54Client,
    *,
    prompt: str,
    thread_id: str | None,
    call_dir: Path,
    turn_id: int,
    schema_retries: int,
) -> tuple[dict[str, Any] | None, str | None, str]:
    current_prompt = prompt
    current_thread = thread_id
    for schema_try in range(1, schema_retries + 1):
        call = client.complete(
            prompt=current_prompt,
            thread_id=current_thread,
            call_dir=call_dir,
            call_name=f"turn_{turn_id:02d}_schema_{schema_try:02d}",
        )
        current_thread = call.thread_id or current_thread
        if not call.ok:
            return None, current_thread, call.error
        try:
            action = extract_json_object(call.response)
            REGISTRY.validate_action(action)
            return action, current_thread, ""
        except (ValueError, json.JSONDecodeError, HarnessError) as exc:
            current_prompt = correction_prompt(exc)
    return None, current_thread, f"action schema still invalid after {schema_retries} attempts"


def unjournaled_workspace_files(session: AgentSession, trajectory: dict[str, Any]) -> list[str]:
    journaled = {
        path
        for event in trajectory.get("events", [])
        for path in event.get("files_changed", [])
    }
    unexpected = []
    for path in session.workspace.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(session.workspace).as_posix()
        if relative.startswith("test/") or "__pycache__" in relative:
            continue
        if relative not in journaled:
            unexpected.append(relative)
    return sorted(unexpected)


def run_attempt(
    entry: dict[str, Any],
    *,
    attempt: int,
    run_root: Path,
    system_prompt: str,
    model: str,
    reasoning_effort: str,
    max_turns: int,
    command_timeout: int,
    model_timeout: int,
    call_retries: int,
    schema_retries: int,
    attempt_hint: str,
    sandbox_backend: str,
) -> AttemptResult:
    problem_id = entry["problem_id"]
    attempt_dir = run_root / "sessions" / problem_id / f"attempt_{attempt:03d}"
    session_dir = attempt_dir / "harness"
    calls_dir = attempt_dir / "model_calls"
    task_dir = run_root.parent.parent / "agentic_training/problems/tasks" / problem_id
    # The default run root may be outside the repository in tests.
    if not task_dir.is_dir():
        task_dir = REPO_ROOT / "agentic_training/problems/tasks" / problem_id
    config = RuntimeConfig(
        max_turns=max_turns,
        no_progress_limit=5,
        sandbox=SandboxConfig(
            backend=sandbox_backend,
            timeout_sec=command_timeout,
            cpu_time_sec=command_timeout,
        ),
    )
    session = AgentSession.create(task_dir, session_dir, config=config, overwrite=True)
    client = CodexGPT54Client(
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_sec=model_timeout,
        call_retries=call_retries,
    )
    thread_id: str | None = None
    error = ""
    while session.state["terminal_status"] == "running" and session.state["turn_id"] < max_turns:
        turn_id = session.state["turn_id"]
        prompt = action_prompt(
            system_prompt,
            session.current_input(),
            first_turn=thread_id is None,
            attempt_hint=attempt_hint if turn_id == 0 else "",
        )
        action, thread_id, error = obtain_action(
            client,
            prompt=prompt,
            thread_id=thread_id,
            call_dir=calls_dir,
            turn_id=turn_id,
            schema_retries=schema_retries,
        )
        if action is None:
            session.mark_terminal("model_call_failure", error)
            break
        atomic_json(attempt_dir / f"action_{turn_id:02d}.json", action)
        try:
            session.step(action)
        except HarnessError as exc:
            error = f"Harness rejected action: {exc}"
            session.mark_terminal("harness_failure", error)
            break
    if session.state["terminal_status"] == "running":
        session.mark_terminal("max_turns", "configured turn limit reached")
    trajectory = session.trajectory(trajectory_id=f"{problem_id}_gpt54_attempt_{attempt}")
    unexpected = unjournaled_workspace_files(session, trajectory)
    if unexpected:
        trajectory["quality_gate"]["passed"] = False
        trajectory["quality_gate"]["unjournaled_files"] = unexpected
        error = f"workspace contains files not created through Harness actions: {unexpected}"
    trajectory["model"] = model
    trajectory["reasoning_effort"] = reasoning_effort
    trajectory["attempt"] = attempt
    trajectory["codex_thread_id"] = thread_id
    trajectory_path = attempt_dir / "trajectory.json"
    atomic_json(trajectory_path, trajectory)
    accepted = bool(trajectory["quality_gate"]["passed"])
    result = AttemptResult(
        problem_id=problem_id,
        attempt=attempt,
        accepted=accepted,
        terminal_status=trajectory["terminal_status"],
        turns=len(trajectory["events"]),
        quality_gate=trajectory["quality_gate"],
        session_dir=str(session_dir),
        trajectory_path=str(trajectory_path),
        error=error or session.state.get("terminal_detail", ""),
    )
    atomic_json(attempt_dir / "result.json", asdict(result))
    return result


def progress_bar(done: int, total: int, width: int = 30) -> str:
    filled = round(width * done / total) if total else width
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def render_progress(status: dict[str, Any]) -> str:
    tasks = status["tasks"]
    counts = Counter(item["status"] for item in tasks.values())
    completed = counts.get("completed", 0)
    total = len(tasks)
    elapsed = max(time.time() - status["started_epoch"], 0.001)
    rate = completed / elapsed * 3600
    remaining = total - completed
    eta_hours = remaining / rate if rate > 0 else None
    turns = [item.get("turns", 0) for item in tasks.values() if item["status"] == "completed"]
    terminal = Counter(item.get("terminal_status", "") for item in tasks.values() if item.get("terminal_status"))
    lines = [
        "# GPT-5.4 题库解题实时进展",
        "",
        f"- 更新时间：**{now_text()}**",
        f"- 模型：`{status['model']}`，推理档位：`{status['reasoning_effort']}`",
        f"- 并发数：**{status['concurrency']}**",
        f"- 进度：`{progress_bar(completed, total)}` **{completed} / {total} ({completed / max(total, 1):.1%})**",
        f"- 正在运行：**{counts.get('running', 0)}**",
        f"- 等待或重试：**{counts.get('pending', 0) + counts.get('retrying', 0)}**",
        f"- 已达到重试上限：**{counts.get('failed', 0)}**",
        f"- 累计完整尝试：**{sum(item.get('attempts', 0) for item in tasks.values())}**",
        f"- 当前速度：**{rate:.2f} 题/小时**",
        f"- 预计剩余：**{eta_hours:.2f} 小时**" if eta_hours is not None else "- 预计剩余：等待首批任务完成后计算",
        f"- 已完成任务平均轮数：**{sum(turns) / len(turns):.2f}**" if turns else "- 已完成任务平均轮数：等待首批结果",
        "",
        "## 终止状态分布",
        "",
    ]
    if terminal:
        lines.extend(f"- `{key}`：{value}" for key, value in sorted(terminal.items()))
    else:
        lines.append("- 暂无已终止任务。")
    lines.extend(["", "## 最近事件", ""])
    for event in status.get("recent_events", [])[-20:]:
        lines.append(
            f"- {event['time']} `{event['problem_id']}`：{event['status']}，"
            f"attempt={event.get('attempt', 0)}，turns={event.get('turns', 0)}"
            + (f"，terminal={event['terminal_status']}" if event.get("terminal_status") else "")
        )
    lines.extend([
        "",
        "## 文件位置",
        "",
        "- 每次尝试：`sessions/<problem_id>/attempt_<n>/`",
        "- 已接收轨迹：`trajectories/<problem_id>.json`",
        "- 机器状态：`status.json`",
        "- 事件流：`events.jsonl`",
    ])
    return "\n".join(lines) + "\n"


def save_status(run_root: Path, status: dict[str, Any]) -> None:
    status["updated_at"] = now_text()
    atomic_json(run_root / "status.json", status)
    temporary = run_root / f".LIVE_PROGRESS.md.tmp-{os.getpid()}"
    temporary.write_text(render_progress(status), encoding="utf-8")
    temporary.replace(run_root / "LIVE_PROGRESS.md")


def build_final_report(run_root: Path, status: dict[str, Any]) -> None:
    tasks = status["tasks"]
    completed = [item for item in tasks.values() if item["status"] == "completed"]
    attempts = sum(item.get("attempts", 0) for item in tasks.values())
    turns = sum(item.get("turns", 0) for item in completed)
    lines = [
        "# GPT-5.4 公开题库解题报告",
        "",
        f"- 完成时间：{now_text()}",
        f"- 模型：`{status['model']}`",
        f"- 完成题目：{len(completed)} / {len(tasks)}",
        f"- 完整尝试次数：{attempts}",
        f"- 接收轨迹总轮数：{turns}",
        f"- 平均轮数：{turns / max(len(completed), 1):.2f}",
        "",
        "所有接收轨迹均通过 Harness 的动作 Schema、文件结构、字段、非空性、有限数值和完成证据门禁。",
    ]
    (run_root / "FINAL_ROLLOUT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (run_root / "trajectories.jsonl").open("w", encoding="utf-8") as handle:
        for problem_id in sorted(tasks):
            path = run_root / "trajectories" / f"{problem_id}.json"
            if path.is_file():
                handle.write(json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False) + "\n")


def load_entries(
    manifest_path: Path,
    splits: set[str],
    limit: int | None,
    task_list: Path | None = None,
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [entry for entry in manifest["problems"] if not splits or entry["split"] in splits]
    if task_list is not None:
        text = task_list.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            selected = {str(item) for item in json.loads(text)}
        else:
            selected = {
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            }
        entries = [entry for entry in entries if entry["problem_id"] in selected]
    return entries[:limit] if limit else entries


def run_bank(args: argparse.Namespace) -> int:
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    entries = load_entries(
        args.manifest.resolve(), set(args.split), args.limit,
        args.task_list.resolve() if args.task_list else None,
    )
    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    status_path = run_root / "status.json"
    previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() and not args.overwrite else None
    status = {
        "version": 1,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "concurrency": args.concurrency,
        "sandbox": args.sandbox,
        "started_at": previous.get("started_at", now_text()) if previous else now_text(),
        "started_epoch": previous.get("started_epoch", time.time()) if previous else time.time(),
        "updated_at": now_text(),
        "tasks": {},
        "recent_events": previous.get("recent_events", [])[-100:] if previous else [],
    }
    previous_tasks = previous.get("tasks", {}) if previous else {}
    by_id = {entry["problem_id"]: entry for entry in entries}
    pending: deque[str] = deque()
    retry_ready: dict[str, float] = {}
    for entry in entries:
        problem_id = entry["problem_id"]
        accepted_path = run_root / "trajectories" / f"{problem_id}.json"
        old = previous_tasks.get(problem_id, {})
        if accepted_path.is_file() and old.get("status") == "completed" and not args.overwrite:
            status["tasks"][problem_id] = old
            continue
        status["tasks"][problem_id] = {
            "status": "pending",
            "attempts": int(old.get("attempts", 0)) if not args.overwrite else 0,
            "turns": 0,
            "terminal_status": "",
            "last_error": "",
        }
        pending.append(problem_id)
    save_status(run_root, status)
    events_path = run_root / "events.jsonl"
    active: dict[concurrent.futures.Future[AttemptResult], str] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        while pending or active:
            made_progress = False
            queue_length = len(pending)
            for _ in range(queue_length):
                if len(active) >= args.concurrency:
                    break
                problem_id = pending.popleft()
                ready_at = retry_ready.get(problem_id, 0.0)
                if ready_at > time.time():
                    pending.append(problem_id)
                    continue
                task_state = status["tasks"][problem_id]
                attempt = task_state["attempts"] + 1
                task_state.update({"status": "running", "attempts": attempt, "started_at": now_text()})
                hint = task_state.get("last_error", "")
                future = executor.submit(
                    run_attempt,
                    by_id[problem_id],
                    attempt=attempt,
                    run_root=run_root,
                    system_prompt=system_prompt,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    max_turns=args.max_turns,
                    command_timeout=args.command_timeout,
                    model_timeout=args.model_timeout,
                    call_retries=args.call_retries,
                    schema_retries=args.schema_retries,
                    attempt_hint=hint,
                    sandbox_backend=args.sandbox,
                )
                active[future] = problem_id
                made_progress = True
            if made_progress:
                save_status(run_root, status)
            if not active:
                if pending:
                    time.sleep(2)
                continue
            done, _ = concurrent.futures.wait(
                active,
                timeout=10,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                save_status(run_root, status)
                continue
            for future in done:
                problem_id = active.pop(future)
                task_state = status["tasks"][problem_id]
                try:
                    result = future.result()
                except Exception as exc:  # Keep the queue recoverable on worker bugs.
                    result = AttemptResult(
                        problem_id=problem_id,
                        attempt=task_state["attempts"],
                        accepted=False,
                        terminal_status="worker_failure",
                        turns=0,
                        quality_gate={"passed": False},
                        session_dir="",
                        trajectory_path="",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                event = {
                    "time": now_text(),
                    "problem_id": problem_id,
                    "status": "completed" if result.accepted else "retrying",
                    "attempt": result.attempt,
                    "turns": result.turns,
                    "terminal_status": result.terminal_status,
                    "error": result.error,
                }
                append_jsonl(events_path, event)
                status["recent_events"].append(event)
                status["recent_events"] = status["recent_events"][-100:]
                task_state.update({
                    "turns": result.turns,
                    "terminal_status": result.terminal_status,
                    "last_error": result.error or f"上一尝试终止于 {result.terminal_status}",
                    "finished_at": now_text(),
                })
                if result.accepted:
                    task_state["status"] = "completed"
                    destination = run_root / "trajectories" / f"{problem_id}.json"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(result.trajectory_path, destination)
                elif args.max_attempts and result.attempt >= args.max_attempts:
                    task_state["status"] = "failed"
                else:
                    task_state["status"] = "retrying"
                    pending.append(problem_id)
                    retry_ready[problem_id] = time.time() + min(args.retry_delay * result.attempt, 120)
                save_status(run_root, status)

    build_final_report(run_root, status)
    save_status(run_root, status)
    failures = sum(item["status"] != "completed" for item in status["tasks"].values())
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default="medium")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--split", action="append", choices=("train", "valid", "test"), default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-list", type=Path, help="newline-delimited or JSON task-id list")
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--command-timeout", type=int, default=180)
    parser.add_argument("--sandbox", choices=("bubblewrap", "process"), default="bubblewrap")
    parser.add_argument("--allow-unsafe-process", action="store_true")
    parser.add_argument("--model-timeout", type=int, default=900)
    parser.add_argument("--call-retries", type=int, default=5)
    parser.add_argument("--schema-retries", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=0, help="0 means retry task attempts until accepted")
    parser.add_argument("--retry-delay", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.sandbox == "process" and not args.allow_unsafe_process:
        raise SystemExit("process sandbox requires --allow-unsafe-process")
    return run_bank(args)


if __name__ == "__main__":
    raise SystemExit(main())
