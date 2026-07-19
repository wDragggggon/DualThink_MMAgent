"""Recoverable file-backed state for one PGRT cycle."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STAGES = (
    "probe_pending",
    "probe_complete",
    "trace_complete",
    "data_complete",
    "train_ready",
    "trained",
    "repair_complete",
    "guard_complete",
    "accepted",
    "rejected",
)

NEXT_STAGE = {
    "probe_pending": "probe_complete",
    "probe_complete": "trace_complete",
    "trace_complete": "data_complete",
    "data_complete": "train_ready",
    "train_ready": "trained",
    "trained": "repair_complete",
    "repair_complete": "guard_complete",
    "guard_complete": "accepted",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_cycle(root: Path, config: dict[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    root = root.resolve()
    state_path = root / "cycle_state.json"
    if state_path.exists() and not overwrite:
        raise FileExistsError(state_path)
    fold_count = int(config.get("adaptive_probe", {}).get("fold_count", 5))
    if fold_count != 5:
        raise ValueError("PGRT V1 cycle requires five folds")
    root.mkdir(parents=True, exist_ok=True)
    folds = []
    for index in range(1, fold_count + 1):
        fold_id = f"fold_{index:02d}"
        fold_root = root / fold_id
        for name in ("rollout", "trace", "generated", "data", "training", "repair", "guard"):
            (fold_root / name).mkdir(parents=True, exist_ok=True)
        folds.append({"fold_id": fold_id, "stage": "probe_pending", "events": []})
    state = {
        "version": "1.0",
        "cycle_id": root.name,
        "created_at": _now(),
        "updated_at": _now(),
        "formal_training_enabled": bool(config.get("formal_training_enabled", False)),
        "current_fold": "fold_01",
        "folds": folds,
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return state


def load_cycle(root: Path) -> dict[str, Any]:
    path = root.resolve() / "cycle_state.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("cycle state root must be an object")
    return value


def record_stage(
    root: Path,
    fold_id: str,
    stage: str,
    *,
    evidence: str = "",
) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"unknown PGRT stage: {stage}")
    state = load_cycle(root)
    fold = next((item for item in state["folds"] if item["fold_id"] == fold_id), None)
    if fold is None:
        raise ValueError(f"unknown fold: {fold_id}")
    current_stage = str(fold["stage"])
    if current_stage in {"accepted", "rejected"}:
        raise ValueError(f"PGRT fold is terminal: {current_stage}")
    if stage != "rejected" and NEXT_STAGE.get(current_stage) != stage:
        raise ValueError(f"invalid PGRT transition: {current_stage} -> {stage}")
    if stage == "trained" and not state.get("formal_training_enabled"):
        raise PermissionError("formal training is disabled for this PGRT environment")
    fold["stage"] = stage
    fold["events"].append({"stage": stage, "time": _now(), "evidence": evidence})
    state["updated_at"] = _now()
    if stage == "accepted":
        current_index = next(
            index for index, item in enumerate(state["folds"])
            if item["fold_id"] == fold_id
        )
        state["current_fold"] = (
            state["folds"][current_index + 1]["fold_id"]
            if current_index + 1 < len(state["folds"])
            else None
        )
    path = root.resolve() / "cycle_state.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return state
