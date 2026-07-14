"""Persistent state machine for one Agent task."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .errors import MemoryStateError, ProtocolError, RecoveryError, SchemaValidationError
from .executor import ActionExecutor, _observation
from .gates import report_preconditions, required_artifacts_exist
from .memory import model_input, update_summary
from .schemas import REGISTRY
from .state import SessionStore
from .workspace import make_workspace


STATE_VERSION = 1


class AgentSession:
    """A recoverable task session shared by rollout, replay and evaluation."""

    def __init__(self, session_dir: Path, state: dict[str, Any]) -> None:
        self.store = SessionStore(session_dir)
        self.state = state
        self.problem = copy.deepcopy(state["problem"])
        self.workspace = Path(state["workspace"])
        self.config = RuntimeConfig.from_dict(state["config"])
        self.events = self.store.committed_events()

    @classmethod
    def create(
        cls,
        task_dir: Path,
        session_dir: Path,
        *,
        config: RuntimeConfig | None = None,
        overwrite: bool = False,
    ) -> "AgentSession":
        task_dir = task_dir.resolve()
        session_dir = session_dir.resolve()
        store = SessionStore(session_dir)
        if store.state_path.exists() and not overwrite:
            return cls.open(session_dir)
        if overwrite:
            store.reset()
            workspace_path = session_dir / "workspace"
            if workspace_path.exists():
                shutil.rmtree(workspace_path)
        problem = json.loads((task_dir / "test/test.json").read_text(encoding="utf-8"))
        workspace = make_workspace(task_dir, session_dir)
        runtime_config = config or RuntimeConfig()
        state = {
            "version": STATE_VERSION,
            "task_dir": str(task_dir),
            "workspace": str(workspace),
            "problem": problem,
            "config": runtime_config.to_dict(),
            "turn_id": 0,
            "summary": None,
            "latest_obs": None,
            "source_context": None,
            "descriptions": {},
            "no_progress": 0,
            "terminal_status": "running",
            "terminal_detail": "",
            "events_count": 0,
        }
        store.save(state)
        return cls(session_dir, state)

    @classmethod
    def open(cls, session_dir: Path) -> "AgentSession":
        store = SessionStore(session_dir)
        pending = store.pending_intents()
        if pending:
            turn_ids = ", ".join(str(item["turn_id"]) for item in pending)
            raise RecoveryError(
                f"session has an interrupted action at turn(s) {turn_ids}; "
                "inspect the workspace before using the CLI recovery command"
            )
        state = store.load()
        events = store.committed_events()
        if int(state.get("events_count", -1)) != len(events):
            state = cls._rebuild_state(state, events)
            store.save(state)
        if state.get("latest_obs") is not None:
            REGISTRY.validate_observation(state["latest_obs"])
        if state.get("summary") is not None:
            REGISTRY.validate_summary(state["summary"])
        store.clear_workspace_backup()
        return cls(session_dir, state)

    @classmethod
    def recover(cls, session_dir: Path, *, discard_pending: bool = False) -> "AgentSession":
        """Rollback an interrupted action and rebuild state from committed events."""
        store = SessionStore(session_dir)
        with store.lock():
            pending = store.pending_intents()
            if pending and not discard_pending:
                raise RecoveryError(
                    "session has an interrupted action; pass discard_pending=True only after "
                    "accepting rollback of its uncommitted workspace changes"
                )
            state = store.load()
            if pending:
                workspace = Path(state["workspace"])
                store.restore_workspace(workspace)
                for intent in pending:
                    store.append({
                        "kind": "abort",
                        "turn_id": intent["turn_id"],
                        "reason": "operator discarded interrupted action during recovery",
                    })
            rebuilt = cls._rebuild_state(state, store.committed_events())
            store.save(rebuilt)
            store.clear_workspace_backup()
        return cls.open(session_dir)

    @staticmethod
    def _rebuild_state(base: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
        state = copy.deepcopy(base)
        state.update({
            "turn_id": 0,
            "summary": None,
            "latest_obs": None,
            "source_context": None,
            "descriptions": {},
            "no_progress": 0,
            "terminal_status": "running",
            "terminal_detail": "",
            "events_count": 0,
        })
        for event in events:
            output = event["output"]
            observation = event["environment_result"]
            for item in output["memory_update"].get("files", []):
                state["descriptions"][item["path"]] = item["description"]
            try:
                state["summary"] = update_summary(
                    state["summary"], output, observation, event.get("files_changed", []),
                    state["descriptions"], event["turn_id"] + 1, Path(state["workspace"]),
                )
            except (MemoryStateError, SchemaValidationError):
                state["terminal_status"] = "memory_failure"
                break
            if output["action"]["type"] == "read" and observation["ok"]:
                state["source_context"] = event.get("read_context")
            else:
                state["latest_obs"] = copy.deepcopy(observation)
                if output["action"]["type"] == "edit":
                    state["source_context"] = None
            if event.get("files_changed") or (output["action"]["type"] == "run" and observation["ok"]):
                state["no_progress"] = 0
            else:
                state["no_progress"] += 1
            if output["action"]["type"] == "report" and observation["ok"]:
                state["terminal_status"] = "completed"
            elif state["no_progress"] >= RuntimeConfig.from_dict(state["config"]).no_progress_limit:
                state["terminal_status"] = "no_progress"
            state["turn_id"] = event["turn_id"] + 1
            state["events_count"] += 1
        return state

    def current_input(self) -> dict[str, Any]:
        return model_input(
            self.problem,
            self.state["summary"],
            self.state["latest_obs"],
            self.state["source_context"],
        )

    def _check_protocol(self, output: dict[str, Any]) -> None:
        REGISTRY.validate_action(output)
        action = output["action"]
        source_context = self.state["source_context"]
        latest_obs = self.state["latest_obs"]
        if source_context is not None and action["type"] != "edit":
            raise ProtocolError("source_context is present; edit is required")
        if action["type"] == "read" and (latest_obs is None or latest_obs.get("ok", True)):
            raise ProtocolError("read requires a failed latest_obs")
        if action["type"] == "edit" and action.get("path") not in {
            item["path"] for item in (source_context or {}).get("files", [])
        }:
            raise ProtocolError("edit target is absent from source_context")

    def step(self, output: dict[str, Any]) -> dict[str, Any]:
        expected_turn = self.state["turn_id"]
        with self.store.lock():
            pending = self.store.pending_intents()
            if pending:
                raise RecoveryError("session contains an interrupted action and must be recovered")
            persisted = self.store.load()
            if persisted["turn_id"] != expected_turn:
                raise RecoveryError(
                    f"stale model output for turn {expected_turn}; persisted turn is {persisted['turn_id']}"
                )
            self.state = persisted
            self.events = self.store.committed_events()
            return self._step_locked(output)

    def _step_locked(self, output: dict[str, Any]) -> dict[str, Any]:
        if self.state["terminal_status"] != "running":
            raise ProtocolError(f"session is already terminal: {self.state['terminal_status']}")
        if self.state["turn_id"] >= self.config.max_turns:
            self.state["terminal_status"] = "max_turns"
            self.state["terminal_detail"] = "configured turn limit reached"
            self.store.save(self.state)
            raise ProtocolError("configured turn limit reached")
        self._check_protocol(output)
        turn_id = self.state["turn_id"]
        current_input = self.current_input()
        self.store.prepare_workspace(self.workspace)
        self.store.append({"kind": "intent", "turn_id": turn_id, "output": output})
        action = output["action"]
        if action["type"] == "report":
            allowed, reason = report_preconditions(self.events, self.workspace, self.problem, action)
            if not allowed:
                observation = _observation("report", False, stderr=f"ReportPreconditionError: {reason}")
                changed, read_context = [], None
            else:
                observation, changed, read_context = ActionExecutor(self.workspace, self.config.sandbox).execute(action)
        else:
            observation, changed, read_context = ActionExecutor(self.workspace, self.config.sandbox).execute(action)
        REGISTRY.validate_observation(observation)
        stderr = observation.get("results", {}).get("stderr", "")
        if not observation["ok"] and "SandboxViolationError:" in stderr:
            self.store.restore_workspace(self.workspace)
            changed, read_context = [], None
        for item in output["memory_update"].get("files", []):
            self.state["descriptions"][item["path"]] = item["description"]
        event = {
            "turn_id": turn_id,
            "input": current_input,
            "output": copy.deepcopy(output),
            "environment_result": copy.deepcopy(observation),
            "files_changed": list(changed),
            "read_context": copy.deepcopy(read_context),
        }
        try:
            summary = update_summary(
                self.state["summary"], output, observation, changed,
                self.state["descriptions"], turn_id + 1, self.workspace,
            )
        except (MemoryStateError, SchemaValidationError) as exc:
            memory_error = exc if isinstance(exc, MemoryStateError) else MemoryStateError(str(exc))
            self.store.append({"kind": "result", "turn_id": turn_id, "event": event})
            self.events.append(event)
            self.state.update({
                "turn_id": turn_id + 1,
                "events_count": len(self.events),
                "terminal_status": "memory_failure",
                "terminal_detail": str(memory_error),
            })
            self.store.save(self.state)
            self.store.clear_workspace_backup()
            raise memory_error from exc
        self.state["summary"] = summary
        if action["type"] == "read" and observation["ok"]:
            self.state["source_context"] = copy.deepcopy(read_context)
        else:
            self.state["latest_obs"] = copy.deepcopy(observation)
            if action["type"] == "edit":
                self.state["source_context"] = None
        if changed or (action["type"] == "run" and observation["ok"]):
            self.state["no_progress"] = 0
        else:
            self.state["no_progress"] += 1
        if action["type"] == "report" and observation["ok"]:
            self.state["terminal_status"] = "completed"
        elif self.state["no_progress"] >= self.config.no_progress_limit:
            self.state["terminal_status"] = "no_progress"
        self.state["turn_id"] = turn_id + 1
        self.state["events_count"] = len(self.events) + 1
        self.store.append({"kind": "result", "turn_id": turn_id, "event": event})
        self.events.append(event)
        self.store.save(self.state)
        self.store.clear_workspace_backup()
        return event

    def mark_terminal(self, status: str, detail: str = "") -> None:
        with self.store.lock():
            persisted = self.store.load()
            if (
                persisted["events_count"] != self.state["events_count"]
                or persisted["turn_id"] != self.state["turn_id"]
            ):
                raise RecoveryError("cannot mark terminal from a stale session object")
            self.state = persisted
            self.state["terminal_status"] = status
            self.state["terminal_detail"] = detail
            self.store.save(self.state)

    def trajectory(self, *, trajectory_id: str | None = None) -> dict[str, Any]:
        successful_runs = sum(
            event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"]
            for event in self.events
        )
        public_pass = (
            self.state["terminal_status"] == "completed"
            and required_artifacts_exist(self.workspace, self.problem, include_report=True)
            and successful_runs >= 2
        )
        public_events = [
            {key: value for key, value in event.items() if key != "read_context"}
            for event in self.events
        ]
        return {
            "trajectory_id": trajectory_id or f"{self.problem.get('problem_id', 'task')}_runtime",
            "task_id": self.problem.get("problem_id", ""),
            "terminal_status": self.state["terminal_status"],
            "quality_gate": {
                "passed": public_pass,
                "required_artifacts": required_artifacts_exist(self.workspace, self.problem, include_report=True),
                "successful_runs": successful_runs,
            },
            "events": public_events,
            "final_summary": copy.deepcopy(self.state["summary"]),
        }
