"""Workspace construction, path safety and file change tracking."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def make_workspace(task_dir: Path, destination: Path) -> Path:
    """Create a clean model-visible workspace containing public inputs only."""
    source = task_dir / "test"
    if not source.is_dir():
        raise FileNotFoundError(f"public task directory is missing: {source}")
    workspace = destination / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    shutil.copytree(source, workspace / "test")
    return workspace


def safe_path(workspace: Path, relative: str, *, write: bool = False) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError("path must be a non-empty relative path")
    relative_path = Path(relative)
    if ".." in relative_path.parts:
        raise ValueError("path traversal is forbidden")
    if any(part in {"benchmark", ".git", ".harness"} for part in relative_path.parts):
        raise ValueError("path is outside the model-visible workspace")
    if write and relative_path.parts and relative_path.parts[0] == "test":
        raise ValueError("public test inputs are read-only")
    root = workspace.resolve()
    target = (root / relative_path).resolve(strict=False)
    if target != root and root not in target.parents:
        raise ValueError("path escapes workspace")
    return target


def _hash_path(path: Path) -> str:
    if path.is_symlink():
        return "symlink:" + os.readlink(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(workspace: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for path in workspace.rglob("*"):
        if "__pycache__" in path.parts or (not path.is_file() and not path.is_symlink()):
            continue
        result[str(path.relative_to(workspace))] = _hash_path(path)
    return result


def changed_files(before: Dict[str, str], after: Dict[str, str]) -> list[str]:
    names = set(before) | set(after)
    return sorted(name for name in names if before.get(name) != after.get(name))


def workspace_size(workspace: Path) -> int:
    return sum(
        path.lstat().st_size
        for path in workspace.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and (not path.relative_to(workspace).parts or path.relative_to(workspace).parts[0] != "test")
    )


def escaping_symlinks(workspace: Path) -> list[str]:
    root = workspace.resolve()
    violations = []
    for path in workspace.rglob("*"):
        if not path.is_symlink():
            continue
        target = path.resolve(strict=False)
        if target != root and root not in target.parents:
            violations.append(str(path.relative_to(workspace)))
    return sorted(violations)
