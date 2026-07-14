#!/usr/bin/env python3
"""Shared helpers for the SFT-2 rollout and correction pipeline."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable

from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft2_pipeline"
DATA_ROOT = PIPELINE_ROOT / "data"
SCHEMA_ROOT = PROJECT_ROOT / "agentic_training/schemas"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "agentic_training/prompts/system_prompt.md"
STUDENT_ADDENDUM_PATH = PIPELINE_ROOT / "prompts/student_addendum.md"

from sft_runtime import execute_action  # noqa: E402


ACTION_SCHEMA = json.loads((SCHEMA_ROOT / "action.schema.json").read_text(encoding="utf-8"))
ACTION_VALIDATOR = Draft202012Validator(ACTION_SCHEMA)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(path: Path | None = None) -> Dict[str, Any]:
    return read_json(path or PIPELINE_ROOT / "configs/default.json")


def system_prompt() -> str:
    return (
        SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        + "\n\n"
        + STUDENT_ADDENDUM_PATH.read_text(encoding="utf-8").strip()
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model output must be a JSON object")
    return value


def validate_action_output(value: Dict[str, Any]) -> None:
    errors = sorted(ACTION_VALIDATOR.iter_errors(value), key=lambda error: list(error.path))
    if errors:
        details = "; ".join(error.message for error in errors[:5])
        raise ValueError(f"action schema validation failed: {details}")


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY") -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        hostname = urllib.parse.urlparse(self.url).hostname
        self.opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if hostname in {"127.0.0.1", "localhost", "::1"}
            else urllib.request.build_opener()
        )

    def complete(
        self,
        messages: list[Dict[str, str]],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(6):
            request = urllib.request.Request(
                self.url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with self.opener.open(request, timeout=900) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"model endpoint returned HTTP {exc.code}: {detail}")
                if exc.code < 500 and exc.code != 429:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < 5:
                time.sleep(min(2 ** attempt, 16))
        else:
            raise RuntimeError(f"model endpoint failed after retries: {last_error}") from last_error
        return payload["choices"][0]["message"]["content"]


class CodexClient:
    """Run one bounded teacher call through the authenticated Codex CLI."""

    def __init__(
        self,
        model: str,
        output_schema: Path | None = None,
        reasoning_effort: str = "medium",
    ) -> None:
        self.model = model
        self.output_schema = output_schema
        self.reasoning_effort = reasoning_effort

    def complete(self, messages: list[Dict[str, str]], **_: Any) -> str:
        prompt = "\n\n".join(f"[{item['role']}]\n{item['content']}" for item in messages)
        with tempfile.TemporaryDirectory(prefix="sft2_codex_") as temp:
            output = Path(temp) / "answer.json"
            command = [
                "codex",
                "-a",
                "never",
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--output-last-message",
                str(output),
            ]
            if self.output_schema is not None:
                command.extend(["--output-schema", str(self.output_schema)])
            if self.model:
                command.extend(["--model", self.model])
            command.append("-")
            last_error = "unknown Codex failure"
            # Codex already retries transport errors internally. Keep this
            # outer retry bounded so one unavailable teacher call cannot hold
            # a worker for hours.
            for attempt in range(2):
                output.unlink(missing_ok=True)
                try:
                    completed = subprocess.run(
                        command,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        cwd=PROJECT_ROOT,
                        timeout=1800,
                        check=False,
                    )
                    if completed.returncode == 0 and output.exists():
                        return output.read_text(encoding="utf-8")
                    last_error = completed.stderr[-4000:] or completed.stdout[-4000:]
                except subprocess.TimeoutExpired as exc:
                    last_error = f"teacher timeout after {exc.timeout}s"
                if attempt < 1:
                    time.sleep(min(5 * (2 ** attempt), 60))
            raise RuntimeError(f"Codex teacher failed after retries: {last_error}")


def make_workspace(task_dir: Path, destination: Path) -> Path:
    workspace = destination / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    shutil.copytree(task_dir / "test", workspace / "test")
    return workspace


def execute_public_action(
    workspace: Path,
    action: Dict[str, Any],
    timeout: int,
) -> tuple[Dict[str, Any], list[str], Dict[str, Any] | None]:
    result = execute_action(workspace, action, run_timeout_sec=timeout)
    changed = result.pop("_files_changed", [])
    source = result.pop("_source_context", None)
    return result, list(changed), source


def observation_core(observation: Dict[str, Any]) -> str:
    label = "成功" if observation["ok"] else "失败"
    results = observation.get("results", {})
    if observation["ok"] and results.get("stdout"):
        first = results["stdout"].strip().splitlines()[0][:180]
        return f"{label}；返回 stdout（首行：{first}）"
    if not observation["ok"] and results.get("stderr"):
        last = results["stderr"].strip().splitlines()[-1][:220]
        return f"{label}；stderr 末行：{last}"
    return label


def append_bounded_state(current: str, segment: str, max_chars: int = 2800) -> str:
    joined = f"{current}\n{segment}".strip() if current else segment
    if len(joined) <= max_chars:
        return joined
    lines = joined.splitlines()
    while len("\n".join(lines)) > max_chars and len(lines) > 2:
        lines.pop(0)
    return "\n".join(lines)[-max_chars:]


def update_summary(
    summary: Dict[str, Any] | None,
    output: Dict[str, Any],
    observation: Dict[str, Any],
    files_changed: list[str],
    descriptions: Dict[str, str],
    step: int,
) -> Dict[str, Any]:
    memory = output["memory_update"]
    if summary is None:
        if not memory.get("goal") or "hard_constraints" not in memory:
            raise ValueError("first output must initialize goal and hard_constraints")
        updated: Dict[str, Any] = {
            "goal": memory["goal"],
            "hard_constraints": list(memory["hard_constraints"]),
            "state": "",
            "files": [],
        }
    else:
        updated = copy.deepcopy(summary)
    segment = (
        f"[步骤 {step}] {memory['state']} 环境结果："
        f"{output['action']['type']} {observation_core(observation)}。"
    )
    updated["state"] = append_bounded_state(updated["state"], segment)
    registry = {item["path"]: item for item in updated["files"]}
    for relative in sorted(files_changed):
        if relative.startswith("test/") or "__pycache__" in relative:
            continue
        registry[relative] = {
            "path": relative,
            "description": descriptions.get(
                relative,
                registry.get(relative, {}).get("description", "模型运行产生的重要工作文件"),
            ),
        }
    updated["files"] = [registry[key] for key in sorted(registry)]
    return updated


def model_input(
    problem: Dict[str, Any],
    summary: Dict[str, Any] | None,
    latest_obs: Dict[str, Any] | None,
    source_context: Dict[str, Any] | None,
) -> Dict[str, Any]:
    value: Dict[str, Any] = {
        "problem": copy.deepcopy(problem),
        "current_summary": copy.deepcopy(summary),
        "latest_obs": copy.deepcopy(latest_obs),
    }
    if source_context is not None:
        value["source_context"] = copy.deepcopy(source_context)
    return value


def trajectory_score(trajectory: Dict[str, Any]) -> tuple[int, int, int, int]:
    events = trajectory.get("events", [])
    completed = int(trajectory.get("terminal_status") == "completed")
    successful_runs = sum(
        event.get("environment_result", {}).get("ok", False)
        and event.get("output", {}).get("action", {}).get("type") == "run"
        for event in events
    )
    unique_files = len(
        {
            path
            for event in events
            for path in event.get("files_changed", [])
            if not path.startswith("test/")
        }
    )
    quality_pass = int(trajectory.get("quality_gate", {}).get("passed", False))
    # Among completed, quality-gated traces, prefer the longest useful reasoning path.
    return completed, quality_pass, len(events), successful_runs + unique_files


def task_dirs(root: Path, limit: int | None = None) -> list[Path]:
    result = sorted(path for path in root.iterdir() if path.is_dir() and (path / "test/test.json").is_file())
    return result[:limit] if limit else result
