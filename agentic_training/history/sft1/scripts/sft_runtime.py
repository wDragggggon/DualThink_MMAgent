#!/usr/bin/env python3
"""Trusted offline executor used only to build SFT trajectories.

The model-visible observation is deliberately small: action, ok and raw text
results. File changes and source payloads are returned as underscore-prefixed
executor metadata and removed by the trajectory builder before serialization.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict


DEFAULT_RUN_TIMEOUT_SEC = 120
OBS_TEXT_LIMIT = 8000
SOURCE_FILE_LIMIT = 20000


def _safe_path(workspace: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError("path must be a non-empty relative path")
    target = (workspace / relative).resolve()
    root = workspace.resolve()
    if target != root and root not in target.parents:
        raise ValueError("path escapes workspace")
    if "benchmark" in target.relative_to(root).parts:
        raise ValueError("path is outside the model-visible workspace")
    return target


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _snapshot(workspace: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for path in workspace.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = str(path.relative_to(workspace))
        result[relative] = _sha256_bytes(path.read_bytes())
    return result


def _changed(before: Dict[str, str], after: Dict[str, str]) -> list[str]:
    names = set(before) | set(after)
    return sorted(name for name in names if before.get(name) != after.get(name))


def _observation(
    action: str,
    ok: bool,
    *,
    cmd: str | None = None,
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
    files_changed: list[str] | None = None,
    source_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    if cmd is not None:
        results["cmd"] = cmd
    if exit_code is not None or action == "run":
        results["exit_code"] = exit_code
    if stdout:
        results["stdout"] = stdout[-OBS_TEXT_LIMIT:]
    if stderr:
        results["stderr"] = stderr[-OBS_TEXT_LIMIT:]
    observation: Dict[str, Any] = {
        "action": action,
        "ok": ok,
        "results": results,
        "_files_changed": files_changed or [],
    }
    if source_context is not None:
        observation["_source_context"] = source_context
    return observation


def execute_action(
    workspace: Path,
    action: Dict[str, Any],
    run_timeout_sec: int = DEFAULT_RUN_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Execute one teacher action and return public observation plus metadata."""
    action_type = action["type"]
    before = _snapshot(workspace)
    try:
        if action_type == "code":
            target = _safe_path(workspace, action["path"])
            if target.exists():
                return _observation(
                    "code",
                    False,
                    stderr=f"FileExistsError: {action['path']} already exists; use edit instead.",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(action["content"], encoding="utf-8")
            changed = _changed(before, _snapshot(workspace))
            return _observation(
                "code",
                True,
                stdout=f"created file: {action['path']}",
                files_changed=changed,
            )

        if action_type == "edit":
            target = _safe_path(workspace, action["path"])
            if not target.is_file():
                return _observation(
                    "edit",
                    False,
                    stderr=f"FileNotFoundError: {action['path']} does not exist; use code instead.",
                )
            target.write_text(action["content"], encoding="utf-8")
            changed = _changed(before, _snapshot(workspace))
            return _observation(
                "edit",
                True,
                stdout=f"updated file: {action['path']}",
                files_changed=changed,
            )

        if action_type == "read":
            files = []
            raw_sections = []
            for relative in action["paths"]:
                target = _safe_path(workspace, relative)
                if not target.is_file():
                    return _observation(
                        "read",
                        False,
                        stderr=f"FileNotFoundError: {relative} does not exist",
                    )
                text = target.read_text(encoding="utf-8")[:SOURCE_FILE_LIMIT]
                files.append({"path": relative, "content": text})
                raw_sections.append(f"===== {relative} =====\n{text}")
            return _observation(
                "read",
                True,
                stdout="\n".join(raw_sections),
                source_context={"files": files},
            )

        if action_type == "run":
            try:
                completed = subprocess.run(
                    action["cmd"],
                    cwd=workspace,
                    shell=True,
                    executable="/bin/bash",
                    text=True,
                    capture_output=True,
                    timeout=run_timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                changed = _changed(before, _snapshot(workspace))
                stdout = exc.stdout if isinstance(exc.stdout, str) else ""
                stderr = exc.stderr if isinstance(exc.stderr, str) else ""
                suffix = f"TimeoutError: command exceeded the harness limit of {run_timeout_sec} seconds"
                stderr = f"{stderr.rstrip()}\n{suffix}" if stderr else suffix
                return _observation(
                    "run",
                    False,
                    cmd=action["cmd"],
                    exit_code=None,
                    stdout=stdout,
                    stderr=stderr,
                    files_changed=changed,
                )

            changed = _changed(before, _snapshot(workspace))
            workspace_text = str(workspace.resolve())
            stdout = completed.stdout.replace(workspace_text, ".")
            stderr = completed.stderr.replace(workspace_text, ".")
            return _observation(
                "run",
                completed.returncode == 0,
                cmd=action["cmd"],
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                files_changed=changed,
            )

        if action_type == "report":
            target = _safe_path(workspace, action["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(action["content"], encoding="utf-8")
            changed = _changed(before, _snapshot(workspace))
            return _observation(
                "report",
                True,
                stdout=f"written file: {action['path']}",
                files_changed=changed,
            )

        raise ValueError(f"unsupported action type: {action_type}")
    except (OSError, UnicodeError, ValueError) as exc:
        return _observation(
            action_type,
            False,
            stderr=f"{type(exc).__name__}: {exc}",
        )
