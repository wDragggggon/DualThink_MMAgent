#!/usr/bin/env python3
"""Dependency-free web console for the local Agent Runtime."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agentic_training.harness.client import OpenAICompatibleClient, extract_json_object
from agentic_training.harness.config import RuntimeConfig, SandboxConfig
from agentic_training.harness.errors import HarnessError, ProtocolError
from agentic_training.harness.runtime import AgentSession
from agentic_training.harness.schemas import ACTION_SCHEMA, REGISTRY
from agentic_training.harness.workspace import safe_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs" / "visual_agent"
DEFAULT_PROMPT = PROJECT_ROOT / "agentic_training" / "prompts" / "system_prompt.md"
SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,80}$")
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_UI_TEXT = 120_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def clipped(value: str, limit: int = MAX_UI_TEXT) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n... [界面省略 {len(value) - limit} 个字符]"


def checked_relative_path(value: Any, default: str) -> str:
    text = str(value or default).strip()
    path = Path(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"输出路径必须是工作区内的相对路径：{text!r}")
    return path.as_posix()


def clean_string_list(value: Any, *, field: str, limit: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [line.strip() for line in value.splitlines()]
    elif isinstance(value, list):
        items = [str(item).strip() for item in value]
    else:
        raise ValueError(f"{field} 必须是字符串数组")
    result = [item for item in items if item]
    if len(result) > limit:
        raise ValueError(f"{field} 最多允许 {limit} 项")
    return result


def describe_input(path: Path) -> tuple[str, dict[str, str]]:
    suffix = path.suffix.lower()
    fields: dict[str, str] = {}
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        try:
            with path.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream, delimiter=delimiter)
                header = next(reader, [])
            fields = {name: f"输入文件中的 `{name}` 字段。" for name in header if name}
            field_text = "、".join(header) if header else "未检测到表头"
            return f"公开表格输入；字段为 {field_text}。", fields
        except (OSError, UnicodeError, csv.Error):
            return "公开表格输入。", fields
    if suffix in {".json", ".jsonl", ".ndjson"}:
        return "公开 JSON 数据输入。", fields
    if suffix in {".parquet", ".npy", ".npz", ".pkl", ".pickle"}:
        return "公开二进制数据输入，需要使用对应 Python 库读取。", fields
    return "公开任务输入文件。", fields


class SessionRecord:
    def __init__(self, session_id: str, root: Path, initial: dict[str, Any] | None = None) -> None:
        self.session_id = session_id
        self.root = root
        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.state = initial or {
            "session_id": session_id,
            "revision": 0,
            "status": "queued",
            "phase": "queued",
            "terminal_status": "running",
            "terminal_detail": "",
            "turn_id": 0,
            "max_turns": 0,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "task": {},
            "model": {},
            "events": [],
            "invalid_attempts": [],
            "files": [],
            "quality_gate": {},
            "final": {},
            "error": "",
        }

    @property
    def state_path(self) -> Path:
        return self.root / "ui_state.json"

    def update(self, **changes: Any) -> None:
        with self.lock:
            self.state.update(changes)
            self.state["revision"] = int(self.state.get("revision", 0)) + 1
            self.state["updated_at"] = utc_now()
            atomic_json(self.state_path, self.state)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state, ensure_ascii=False))


class VisualAgentManager:
    def __init__(
        self,
        *,
        run_root: Path,
        base_url: str,
        model: str,
        api_key: str,
        system_prompt: Path,
        sandbox_backend: str,
        timeout: int,
        max_concurrent_sessions: int,
        allowed_input_root: Path,
    ) -> None:
        self.run_root = run_root.resolve()
        self.tasks_root = self.run_root / "tasks"
        self.sessions_root = self.run_root / "sessions"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt_path = system_prompt.resolve()
        self.system_prompt = self.system_prompt_path.read_text(encoding="utf-8")
        self.sandbox_backend = sandbox_backend
        self.timeout = timeout
        self.allowed_input_root = allowed_input_root.resolve()
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent_sessions)
        self.records: dict[str, SessionRecord] = {}
        self.records_lock = threading.RLock()
        self.tasks_root.mkdir(parents=True, exist_ok=True)
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self._load_records()

    def _load_records(self) -> None:
        for state_path in sorted(self.sessions_root.glob("*/ui_state.json")):
            try:
                value = json.loads(state_path.read_text(encoding="utf-8"))
                session_id = str(value["session_id"])
                if value.get("status") in {"queued", "running"}:
                    value.update({
                        "status": "interrupted",
                        "phase": "interrupted",
                        "error": "可视化服务重启，原会话未自动续跑；已有轨迹和工作文件仍然保留。",
                        "updated_at": utc_now(),
                    })
                self.records[session_id] = SessionRecord(session_id, state_path.parent, value)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue

    def model_health(self) -> dict[str, Any]:
        url = self.base_url + "/models"
        parsed = urllib.parse.urlparse(url)
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            else urllib.request.build_opener()
        )
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"})
        started = time.monotonic()
        try:
            with opener.open(request, timeout=2.5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            model_ids = [item.get("id", "") for item in payload.get("data", [])]
            return {
                "online": True,
                "latency_ms": round((time.monotonic() - started) * 1000),
                "models": model_ids,
            }
        except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
            return {"online": False, "latency_ms": None, "models": [], "error": str(exc)}

    def config(self) -> dict[str, Any]:
        deployment = {}
        deployment_path = self.run_root / "deployment.json"
        if deployment_path.is_file():
            try:
                deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                deployment = {}
        return {
            "model": self.model,
            "base_url": self.base_url,
            "sandbox": self.sandbox_backend,
            "allowed_input_root": str(self.allowed_input_root),
            "model_health": self.model_health(),
            "deployment": deployment,
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        with self.records_lock:
            values = [record.snapshot() for record in self.records.values()]
        values.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [
            {
                key: value
                for key, value in item.items()
                if key not in {"events", "invalid_attempts", "final"}
            }
            for item in values[:40]
        ]

    def get(self, session_id: str) -> SessionRecord:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise KeyError(session_id)
        with self.records_lock:
            if session_id not in self.records:
                raise KeyError(session_id)
            return self.records[session_id]

    def _resolve_input(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.allowed_input_root / candidate
        resolved = candidate.resolve()
        if resolved != self.allowed_input_root and self.allowed_input_root not in resolved.parents:
            raise ValueError(f"输入文件超出允许目录：{raw_path}")
        if not resolved.is_file():
            raise ValueError(f"输入文件不存在或不是普通文件：{raw_path}")
        if resolved.stat().st_size > 256 * 1024 * 1024:
            raise ValueError(f"单个输入文件不能超过 256 MiB：{raw_path}")
        return resolved

    def _build_task(self, session_id: str, payload: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        problem_text = str(payload.get("problem", "")).strip()
        goal = str(payload.get("goal", "")).strip()
        if not problem_text:
            raise ValueError("问题描述不能为空")
        if not goal:
            raise ValueError("目标不能为空")
        if len(problem_text) > 20_000 or len(goal) > 5_000:
            raise ValueError("题目信息过长")

        title = str(payload.get("title") or "交互式 Python 求解任务").strip()[:200]
        constraints = clean_string_list(payload.get("constraints"), field="约束", limit=30)
        input_paths = clean_string_list(payload.get("input_paths"), field="输入文件", limit=12)
        result_fields = clean_string_list(payload.get("result_fields"), field="结果字段", limit=30)
        result_path = checked_relative_path(payload.get("result_path"), "submission/results.csv")
        report_path = checked_relative_path(payload.get("report_path"), "submission/report.md")
        if result_path == report_path:
            raise ValueError("结果文件和报告文件不能使用同一路径")

        task_dir = self.tasks_root / session_id
        if task_dir.exists():
            shutil.rmtree(task_dir)
        data_dir = task_dir / "test" / "data"
        data_dir.mkdir(parents=True)
        input_files = []
        data_dictionary: dict[str, str] = {}
        used_names: set[str] = set()
        for index, raw_path in enumerate(input_paths, start=1):
            source = self._resolve_input(raw_path)
            name = source.name
            if name in used_names:
                name = f"{index}_{name}"
            used_names.add(name)
            target = data_dir / name
            shutil.copy2(source, target)
            description, fields = describe_input(source)
            input_files.append({"path": f"test/data/{name}", "description": description})
            data_dictionary.update(fields)

        outputs: list[dict[str, Any]] = [
            {
                "path": result_path,
                "description": "任务的结构化计算结果。",
                **({"fields": result_fields} if result_fields else {}),
            },
            {"path": report_path, "description": "中文最终报告，说明方法、运行结果与约束满足情况。"},
        ]
        problem = {
            "problem_id": f"VIS_{session_id}",
            "title": title,
            "language": "zh-CN",
            "problem": problem_text,
            "goal": goal,
            "task": goal,
            "input_files": input_files,
            "data_dictionary": data_dictionary,
            "constraints": constraints,
            "requirements": constraints,
            "required_outputs": outputs,
            "submission_directory": str(Path(result_path).parent),
            "notes": ["使用公开输入和可复现的 Python 代码完成任务。"],
        }
        (task_dir / "test" / "test.json").write_text(
            json.dumps(problem, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return task_dir, problem

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        task_dir, problem = self._build_task(session_id, payload)
        max_turns = int(payload.get("max_turns", 16))
        if max_turns < 2 or max_turns > 40:
            raise ValueError("max_turns 必须位于 2 到 40 之间")
        temperature = float(payload.get("temperature", 0.1))
        if not 0 <= temperature <= 2:
            raise ValueError("temperature 必须位于 0 到 2 之间")
        top_p = float(payload.get("top_p", 0.9))
        if not 0 < top_p <= 1:
            raise ValueError("top_p 必须位于 0 到 1 之间")

        record_root = self.sessions_root / session_id
        record = SessionRecord(session_id, record_root)
        record.update(
            max_turns=max_turns,
            task={
                "title": problem["title"],
                "problem": problem["problem"],
                "goal": problem["goal"],
                "input_files": problem["input_files"],
                "required_outputs": problem["required_outputs"],
            },
            model={"name": self.model, "base_url": self.base_url},
        )
        with self.records_lock:
            self.records[session_id] = record
        self.executor.submit(
            self._run_session,
            record,
            task_dir,
            max_turns,
            temperature,
            top_p,
            int(payload.get("max_tokens", 4096)),
        )
        return record.snapshot()

    def cancel(self, session_id: str) -> dict[str, Any]:
        record = self.get(session_id)
        record.cancel_event.set()
        record.update(phase="cancelling")
        return record.snapshot()

    def _workspace_files(self, workspace: Path) -> list[dict[str, Any]]:
        files = []
        if not workspace.is_dir():
            return files
        for path in sorted(workspace.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(workspace).as_posix()
            if relative.startswith("test/"):
                continue
            files.append({"path": relative, "bytes": path.stat().st_size})
        return files[:200]

    def _final_payload(self, session: AgentSession) -> dict[str, Any]:
        report_path = next(
            (
                item["path"]
                for item in session.problem.get("required_outputs", [])
                if Path(item["path"]).suffix.lower() == ".md"
            ),
            "submission/report.md",
        )
        result_path = next(
            (
                item["path"]
                for item in session.problem.get("required_outputs", [])
                if Path(item["path"]).suffix.lower() != ".md"
            ),
            "submission/results.csv",
        )
        final: dict[str, Any] = {"report_path": report_path, "result_path": result_path}
        report = session.workspace / report_path
        if report.is_file():
            final["report"] = clipped(report.read_text(encoding="utf-8", errors="replace"))
        result = session.workspace / result_path
        if result.is_file():
            final["result_bytes"] = result.stat().st_size
            if result.suffix.lower() == ".csv":
                try:
                    with result.open("r", encoding="utf-8", newline="") as stream:
                        reader = csv.reader(stream)
                        rows = []
                        for index, row in enumerate(reader):
                            if index >= 101:
                                break
                            rows.append(row)
                    final["table"] = rows
                    final["table_truncated"] = len(rows) >= 101
                except (OSError, UnicodeError, csv.Error):
                    final["result_preview"] = clipped(result.read_text(encoding="utf-8", errors="replace"), 20_000)
            else:
                final["result_preview"] = clipped(result.read_text(encoding="utf-8", errors="replace"), 20_000)
        return final

    def _persist_trajectory(self, session: AgentSession, invalid_attempts: list[dict[str, Any]]) -> dict[str, Any]:
        trajectory = session.trajectory(trajectory_id=f"{session.problem['problem_id']}_visual")
        trajectory["invalid_attempts"] = invalid_attempts
        atomic_json(session.store.session_dir / "trajectory.json", trajectory)
        return trajectory

    def _run_session(
        self,
        record: SessionRecord,
        task_dir: Path,
        max_turns: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> None:
        session: AgentSession | None = None
        invalid_attempts: list[dict[str, Any]] = []
        try:
            health = self.model_health()
            if not health["online"]:
                raise RuntimeError(f"模型服务不可用：{health.get('error', 'unknown error')}")
            record.update(status="running", phase="initializing")
            sandbox = SandboxConfig(
                backend=self.sandbox_backend,
                timeout_sec=self.timeout,
                cpu_time_sec=self.timeout,
            )
            config = RuntimeConfig(max_turns=max_turns, no_progress_limit=5, sandbox=sandbox)
            session = AgentSession.create(
                task_dir,
                record.root,
                config=config,
                overwrite=True,
            )
            client = OpenAICompatibleClient(self.base_url, self.model, self.api_key)
            record.update(phase="thinking", files=[])

            while session.state["terminal_status"] == "running" and session.state["turn_id"] < max_turns:
                if record.cancel_event.is_set():
                    session.mark_terminal("cancelled", "operator cancelled the visual session")
                    break
                turn_id = int(session.state["turn_id"])
                model_input = session.current_input()
                phase_started_at = utc_now()
                record.update(
                    phase="thinking",
                    phase_started_at=phase_started_at,
                    turn_id=turn_id,
                    active={
                        "turn_id": turn_id,
                        "input_chars": len(model_input),
                        "started_at": phase_started_at,
                    },
                )
                messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": model_input},
                ]
                output = None
                for retry in range(2):
                    raw = client.complete(
                        messages,
                        temperature=temperature if retry == 0 else 0.0,
                        top_p=top_p,
                        max_tokens=max(512, min(max_tokens, 8192)),
                        json_schema=ACTION_SCHEMA,
                    )
                    record.update(
                        phase="validating",
                        phase_started_at=utc_now(),
                        active={
                            "turn_id": turn_id,
                            "raw_preview": clipped(raw, 12_000),
                            "retry": retry,
                        },
                    )
                    try:
                        candidate = extract_json_object(raw)
                        REGISTRY.validate_action(candidate)
                        output = candidate
                        break
                    except (ValueError, json.JSONDecodeError, HarnessError) as exc:
                        invalid = {
                            "turn_id": turn_id,
                            "retry": retry,
                            "error": str(exc),
                            "raw": clipped(raw, 12_000),
                        }
                        invalid_attempts.append(invalid)
                        record.update(invalid_attempts=invalid_attempts)
                        messages.extend([
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": f"上一输出无法执行：{exc}。状态不变，只重新输出一个符合 schema 的 JSON 对象。",
                            },
                        ])
                if output is None:
                    session.mark_terminal("schema_failure", "model failed schema correction")
                    break

                record.update(
                    phase="executing",
                    phase_started_at=utc_now(),
                    active={"turn_id": turn_id, "reason": output["reason"], "action": output["action"]},
                )
                try:
                    event = session.step(output)
                except ProtocolError as exc:
                    invalid_attempts.append({"turn_id": turn_id, "error": str(exc), "output": output})
                    session.mark_terminal("protocol_failure", str(exc))
                    break
                events = [
                    {
                        "turn_id": item["turn_id"],
                        "output": item["output"],
                        "environment_result": item["environment_result"],
                        "files_changed": item.get("files_changed", []),
                    }
                    for item in session.events
                ]
                record.update(
                    phase="thinking" if session.state["terminal_status"] == "running" else "finalizing",
                    turn_id=int(session.state["turn_id"]),
                    terminal_status=session.state["terminal_status"],
                    events=events,
                    invalid_attempts=invalid_attempts,
                    files=self._workspace_files(session.workspace),
                    active={
                        "turn_id": event["turn_id"],
                        "reason": output["reason"],
                        "action": output["action"],
                        "observation": event["environment_result"],
                    },
                )

            if session.state["terminal_status"] == "running":
                session.mark_terminal("max_turns", "configured turn limit reached")
            trajectory = self._persist_trajectory(session, invalid_attempts)
            terminal = session.state["terminal_status"]
            record.update(
                status="completed" if terminal == "completed" else terminal,
                phase="completed" if terminal == "completed" else "stopped",
                terminal_status=terminal,
                terminal_detail=session.state.get("terminal_detail", ""),
                turn_id=int(session.state["turn_id"]),
                events=trajectory["events"],
                invalid_attempts=invalid_attempts,
                files=self._workspace_files(session.workspace),
                quality_gate=trajectory["quality_gate"],
                final=self._final_payload(session),
                active={},
            )
        except Exception as exc:  # Keep the server alive and expose the actionable failure.
            if session is not None and session.state.get("terminal_status") == "running":
                try:
                    session.mark_terminal("runtime_failure", str(exc))
                except Exception:
                    pass
            record.update(
                status="error",
                phase="error",
                terminal_status="runtime_failure",
                error=f"{type(exc).__name__}: {exc}",
                active={},
            )

    def read_workspace_file(self, session_id: str, relative: str) -> tuple[Path, str]:
        record = self.get(session_id)
        workspace = record.root / "workspace"
        target = safe_path(workspace, relative)
        if not target.is_file():
            raise FileNotFoundError(relative)
        return target, mimetypes.guess_type(target.name)[0] or "application/octet-stream"


class VisualAgentHandler(BaseHTTPRequestHandler):
    server_version = "VisualAgent/1.0"

    @property
    def manager(self) -> VisualAgentManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        message = format % args
        print(f"[{utc_now()}] {self.client_address[0]} {message}", flush=True)

    def _json(self, status: int, value: Any) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _payload(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效的 Content-Length") from exc
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("请求体为空或超过 2 MiB")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return value

    def _serve_static(self, relative: str) -> None:
        if relative in {"", "/"}:
            relative = "index.html"
        path = (STATIC_ROOT / relative.lstrip("/")).resolve()
        if STATIC_ROOT.resolve() not in path.parents or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _stream_events(self, session_id: str) -> None:
        try:
            record = self.manager.get(session_id)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "会话不存在")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        revision = -1
        try:
            while True:
                state = record.snapshot()
                current = int(state.get("revision", 0))
                if current != revision:
                    payload = json.dumps(state, ensure_ascii=False)
                    self.wfile.write(f"event: state\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    revision = current
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                if state.get("status") not in {"queued", "running"}:
                    return
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/api/config":
            self._json(HTTPStatus.OK, self.manager.config())
            return
        if path == "/api/sessions":
            self._json(HTTPStatus.OK, {"sessions": self.manager.list_sessions()})
            return
        match = re.fullmatch(r"/api/sessions/([^/]+)/events", path)
        if match:
            self._stream_events(match.group(1))
            return
        match = re.fullmatch(r"/api/sessions/([^/]+)/file", path)
        if match:
            query = urllib.parse.parse_qs(parsed.query)
            relative = query.get("path", [""])[0]
            try:
                target, content_type = self.manager.read_workspace_file(match.group(1), relative)
                body = target.read_bytes()
            except (KeyError, ValueError, FileNotFoundError, OSError) as exc:
                self._error(HTTPStatus.NOT_FOUND, str(exc))
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'inline; filename="{target.name}"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        match = re.fullmatch(r"/api/sessions/([^/]+)", path)
        if match:
            try:
                self._json(HTTPStatus.OK, self.manager.get(match.group(1)).snapshot())
            except KeyError:
                self._error(HTTPStatus.NOT_FOUND, "会话不存在")
            return
        if path == "/" or path.startswith("/static/"):
            relative = "index.html" if path == "/" else path.removeprefix("/static/")
            self._serve_static(relative)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/sessions":
                state = self.manager.create_session(self._payload())
                self._json(HTTPStatus.CREATED, state)
                return
            match = re.fullmatch(r"/api/sessions/([^/]+)/cancel", parsed.path)
            if match:
                self._json(HTTPStatus.OK, self.manager.cancel(match.group(1)))
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "会话不存在")
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))


class VisualAgentServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], manager: VisualAgentManager) -> None:
        self.manager = manager
        super().__init__(address, VisualAgentHandler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--base-url", default="http://127.0.0.1:8011/v1")
    parser.add_argument("--model", default="visual-agent-model")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--sandbox", choices=("bubblewrap", "docker", "process"), default="bubblewrap")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-concurrent-sessions", type=int, default=1)
    parser.add_argument("--allowed-input-root", type=Path, default=PROJECT_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sandbox == "process" and os.environ.get("VISUAL_AGENT_ALLOW_PROCESS") != "1":
        raise SystemExit("process sandbox requires VISUAL_AGENT_ALLOW_PROCESS=1")
    manager = VisualAgentManager(
        run_root=args.run_root,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        system_prompt=args.system_prompt,
        sandbox_backend=args.sandbox,
        timeout=max(1, args.timeout),
        max_concurrent_sessions=max(1, args.max_concurrent_sessions),
        allowed_input_root=args.allowed_input_root,
    )
    server = VisualAgentServer((args.host, args.port), manager)
    print(f"Visual Agent: http://{args.host}:{args.port}", flush=True)
    print(f"Model endpoint: {args.base_url} ({args.model})", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        manager.executor.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
