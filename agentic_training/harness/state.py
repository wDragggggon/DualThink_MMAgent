"""Atomic state snapshots and an append-only execution journal."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import contextmanager
import fcntl
from pathlib import Path
from typing import Any

from .errors import RecoveryError


class SessionStore:
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir.resolve()
        self.state_path = self.session_dir / "runtime_state.json"
        self.journal_path = self.session_dir / "runtime_journal.jsonl"
        self.lock_path = self.session_dir / ".runtime.lock"
        self.backup_path = self.session_dir / ".pending_workspace"
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def _fsync_directory(self) -> None:
        descriptor = os.open(self.session_dir, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @contextmanager
    def lock(self):
        with self.lock_path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _atomic_json(self, path: Path, value: dict[str, Any]) -> None:
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        self._fsync_directory()

    def save(self, state: dict[str, Any]) -> None:
        self._atomic_json(self.state_path, state)

    def load(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            raise RecoveryError(f"runtime state is missing: {self.state_path}")
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RecoveryError(f"runtime state is corrupt: {exc}") from exc

    def append(self, record: dict[str, Any]) -> None:
        with self.journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._fsync_directory()

    def records(self) -> list[dict[str, Any]]:
        if not self.journal_path.is_file():
            return []
        try:
            return [
                json.loads(line)
                for line in self.journal_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except json.JSONDecodeError as exc:
            raise RecoveryError(f"runtime journal is corrupt: {exc}") from exc

    def committed_events(self) -> list[dict[str, Any]]:
        return [record["event"] for record in self.records() if record.get("kind") == "result"]

    def pending_intents(self) -> list[dict[str, Any]]:
        pending: dict[int, dict[str, Any]] = {}
        for record in self.records():
            turn_id = record.get("turn_id")
            if not isinstance(turn_id, int):
                continue
            if record.get("kind") == "intent":
                pending[turn_id] = record
            elif record.get("kind") in {"result", "abort"}:
                pending.pop(turn_id, None)
        return [pending[key] for key in sorted(pending)]

    def prepare_workspace(self, workspace: Path) -> None:
        """Snapshot mutable files so an interrupted action can be rolled back."""
        if self.backup_path.exists():
            shutil.rmtree(self.backup_path)
        self.backup_path.mkdir(parents=True)
        for source in workspace.iterdir():
            if source.name == "test":
                continue
            destination = self.backup_path / source.name
            if source.is_symlink():
                destination.symlink_to(os.readlink(source))
            elif source.is_dir():
                shutil.copytree(source, destination, symlinks=True)
            else:
                shutil.copy2(source, destination, follow_symlinks=False)

    def restore_workspace(self, workspace: Path) -> None:
        if not self.backup_path.is_dir():
            raise RecoveryError("pending action has no workspace rollback snapshot")
        for target in workspace.iterdir():
            if target.name == "test":
                continue
            if target.is_symlink() or target.is_file():
                target.unlink()
            else:
                shutil.rmtree(target)
        for source in self.backup_path.iterdir():
            destination = workspace / source.name
            if source.is_symlink():
                destination.symlink_to(os.readlink(source))
            elif source.is_dir():
                shutil.copytree(source, destination, symlinks=True)
            else:
                shutil.copy2(source, destination, follow_symlinks=False)

    def clear_workspace_backup(self) -> None:
        if self.backup_path.exists():
            shutil.rmtree(self.backup_path)

    def reset(self) -> None:
        self.state_path.unlink(missing_ok=True)
        self.journal_path.unlink(missing_ok=True)
        self.clear_workspace_backup()
