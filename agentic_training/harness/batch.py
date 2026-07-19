"""Concurrent rollout of one frozen adaptive-probe fold."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .client import OpenAICompatibleClient
from .config import RuntimeConfig
from .rollout import run_model_session


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def load_probe_fold(
    problem_root: Path,
    fold_manifest_path: Path,
    fold_id: str,
) -> tuple[dict[str, Any], list[str]]:
    """Load one fold and verify that its source problem manifest is unchanged."""
    problem_root = problem_root.resolve()
    fold_manifest = _read_json(fold_manifest_path.resolve())
    source_path = problem_root / str(fold_manifest.get("source_manifest", "manifest.json"))
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    expected_digest = str(fold_manifest.get("source_manifest_sha256", ""))
    actual_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if expected_digest and actual_digest != expected_digest:
        raise ValueError("problem manifest changed after probe folds were frozen")
    selected = next(
        (item for item in fold_manifest.get("folds", []) if item.get("fold_id") == fold_id),
        None,
    )
    if not isinstance(selected, dict):
        raise ValueError(f"unknown fold_id: {fold_id}")
    task_ids = [str(item) for item in selected.get("task_ids", [])]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError(f"fold {fold_id} has empty or duplicate task ids")
    missing = [task_id for task_id in task_ids if not (problem_root / "tasks" / task_id).is_dir()]
    if missing:
        raise FileNotFoundError(f"missing task directories: {missing[:5]}")
    return fold_manifest, task_ids


def run_probe_fold(
    *,
    problem_root: Path,
    fold_manifest_path: Path,
    fold_id: str,
    session_root: Path,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    runtime_config: RuntimeConfig,
    checkpoint_ref: str = "",
    concurrency: int = 4,
    temperature: float = 0.1,
    top_p: float = 0.9,
    max_tokens: int = 3072,
    overwrite: bool = False,
) -> dict[str, Any]:
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    problem_root = problem_root.resolve()
    session_root = session_root.resolve()
    fold_manifest, task_ids = load_probe_fold(problem_root, fold_manifest_path, fold_id)
    session_root.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def run_task(task_id: str) -> dict[str, Any]:
        session_dir = session_root / task_id
        trajectory_path = session_dir / "trajectory.json"
        if trajectory_path.is_file() and not overwrite:
            trajectory = _read_json(trajectory_path)
            source = "reused"
        else:
            client = OpenAICompatibleClient(base_url, model, api_key)
            trajectory = run_model_session(
                task_dir=problem_root / "tasks" / task_id,
                session_dir=session_dir,
                client=client,
                system_prompt=system_prompt,
                config=runtime_config,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                overwrite=overwrite,
            )
            source = "executed"
        return {
            "task_id": task_id,
            "source": source,
            "terminal_status": trajectory.get("terminal_status"),
            "quality_passed": bool(trajectory.get("quality_gate", {}).get("passed")),
            "trajectory": str(trajectory_path.relative_to(session_root)),
        }

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run_task, task_id): task_id for task_id in task_ids}
        for future in as_completed(futures):
            task_id = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"task_id": task_id, "error": str(exc)[:1000]})
    results.sort(key=lambda item: item["task_id"])
    failures.sort(key=lambda item: item["task_id"])
    run_manifest = {
        "version": "1.0",
        "role": fold_manifest.get("role", "adaptive_probe"),
        "fold_id": fold_id,
        "checkpoint_ref": checkpoint_ref,
        "model": model,
        "source_fold_manifest": str(fold_manifest_path.resolve()),
        "source_manifest_sha256": fold_manifest.get("source_manifest_sha256"),
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_count": len(task_ids),
        "completed_count": len(results),
        "infrastructure_failure_count": len(failures),
        "quality_passed_count": sum(item["quality_passed"] for item in results),
        "results": results,
        "failures": failures,
    }
    temporary = session_root / ".RUN_MANIFEST.json.tmp"
    temporary.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(session_root / "RUN_MANIFEST.json")
    return run_manifest
