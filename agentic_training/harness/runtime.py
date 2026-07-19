"""Persistent state machine for one natural-language Agent task."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .errors import ProtocolError, RecoveryError, SchemaValidationError
from .executor import ActionExecutor, _observation
from .gates import (
    finish_preconditions,
    public_validation_text,
    required_artifacts_exist,
    validate_public_artifacts,
)
from .memory import initial_summary, model_input, update_summary
from .schemas import REGISTRY
from .state import SessionStore
from .workspace import make_workspace


STATE_VERSION = 3


def _same_action(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    return previous.get("output", {}).get("action") == current


def _made_progress(
    prior_events: list[dict[str, Any]],
    action: dict[str, Any],
    observation: dict[str, Any],
    changed: list[str],
) -> bool:
    """Treat repeated observations as evidence, not perpetual progress."""
    if changed:
        return True
    if not observation["ok"]:
        return False
    if not prior_events or not _same_action(prior_events[-1], action):
        return True
    if action["type"] == "read":
        return False
    previous_observation = prior_events[-1].get("environment_result", {})
    return previous_observation != observation


def _add_repeat_hint(
    prior_events: list[dict[str, Any]],
    action: dict[str, Any],
    observation: dict[str, Any],
) -> None:
    if action["type"] != "read" or not prior_events or not _same_action(prior_events[-1], action):
        return
    stdout = observation.get("results", {}).get("stdout", "").rstrip()
    hint = (
        "重复动作提示：这些文件已在上一轮读取，本轮没有获得新的状态。"
        "请利用已有内容选择修改、运行或结束，不要再次读取相同文件。"
    )
    observation["results"]["stdout"] = f"{stdout}\n\n{hint}".strip()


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
        checks_path = task_dir / "runtime/artifact_checks.json"
        if checks_path.is_file():
            problem["_artifact_checks"] = json.loads(checks_path.read_text(encoding="utf-8"))
        workspace = make_workspace(task_dir, session_dir)
        runtime_config = config or RuntimeConfig()
        state = {
            "version": STATE_VERSION,
            "task_dir": str(task_dir),
            "workspace": str(workspace),
            "problem": problem,
            "config": runtime_config.to_dict(),
            "turn_id": 0,
            "summary": initial_summary(),
            "latest_obs": None,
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
        if state.get("version") != STATE_VERSION:
            raise RecoveryError("session uses an obsolete runtime state version; create a new session")
        events = store.committed_events()
        if int(state.get("events_count", -1)) != len(events):
            state = cls._rebuild_state(state, events)
            store.save(state)
        if state.get("latest_obs") is not None:
            REGISTRY.validate_observation(state["latest_obs"])
        REGISTRY.validate_summary(state["summary"])
        store.clear_workspace_backup()
        return cls(session_dir, state)

    @classmethod
    def recover(cls, session_dir: Path, *, discard_pending: bool = False) -> "AgentSession":
        store = SessionStore(session_dir)
        with store.lock():
            pending = store.pending_intents()
            if pending and not discard_pending:
                raise RecoveryError(
                    "session has an interrupted action; pass discard_pending=True only after "
                    "accepting rollback of its uncommitted workspace changes"
                )
            state = store.load()
            if state.get("version") != STATE_VERSION:
                raise RecoveryError("cannot recover an obsolete runtime state version")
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
            "summary": initial_summary(),
            "latest_obs": None,
            "no_progress": 0,
            "terminal_status": "running",
            "terminal_detail": "",
            "events_count": 0,
        })
        prior_events: list[dict[str, Any]] = []
        for event in events:
            output = event["output"]
            observation = event["environment_result"]
            state["summary"] = update_summary(
                state["summary"], output, observation, event.get("files_changed", []),
                state["problem"], Path(state["workspace"]),
            )
            state["latest_obs"] = copy.deepcopy(observation)
            if _made_progress(
                prior_events,
                output["action"],
                observation,
                event.get("files_changed", []),
            ):
                state["no_progress"] = 0
            else:
                state["no_progress"] += 1
            if output["action"]["type"] == "finish" and observation["ok"]:
                state["terminal_status"] = "completed"
            elif state["no_progress"] >= RuntimeConfig.from_dict(state["config"]).no_progress_limit:
                state["terminal_status"] = "no_progress"
            state["turn_id"] = event["turn_id"] + 1
            state["events_count"] += 1
            prior_events.append(event)
        return state

    def current_input(self) -> str:
        return model_input(
            self.problem,
            self.state["summary"],
            self.state["latest_obs"],
        )

    def _check_protocol(self, output: dict[str, Any]) -> None:
        REGISTRY.validate_action(output)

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
        if action["type"] == "finish":
            allowed, reason = finish_preconditions(self.events, self.workspace, self.problem, action)
            if not allowed:
                observation = _observation("finish", False, stderr=f"FinishPreconditionError: {reason}")
                changed, read_context = [], None
            else:
                observation, changed, read_context = ActionExecutor(self.workspace, self.config.sandbox).execute(action)
        else:
            observation, changed, read_context = ActionExecutor(self.workspace, self.config.sandbox).execute(action)
        if action["type"] == "run" and observation["ok"]:
            validation = validate_public_artifacts(self.workspace, self.problem)
            prior = observation["results"].get("stdout", "").rstrip()
            message = public_validation_text(validation)
            observation["results"]["stdout"] = f"{prior}\n{message}".strip()
        stderr = observation.get("results", {}).get("stderr", "")
        if not observation["ok"] and "SandboxViolationError:" in stderr:
            self.store.restore_workspace(self.workspace)
            changed, read_context = [], None
        made_progress = _made_progress(self.events, action, observation, changed)
        _add_repeat_hint(self.events, action, observation)
        REGISTRY.validate_observation(observation)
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
                self.problem, self.workspace,
            )
        except SchemaValidationError as exc:
            self.store.append({"kind": "result", "turn_id": turn_id, "event": event})
            self.events.append(event)
            self.state.update({
                "turn_id": turn_id + 1,
                "events_count": len(self.events),
                "terminal_status": "state_failure",
                "terminal_detail": str(exc),
            })
            self.store.save(self.state)
            self.store.clear_workspace_backup()
            raise
        self.state["summary"] = summary
        self.state["latest_obs"] = copy.deepcopy(observation)
        if made_progress:
            self.state["no_progress"] = 0
        else:
            self.state["no_progress"] += 1
        if action["type"] == "finish" and observation["ok"]:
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
        validation = validate_public_artifacts(self.workspace, self.problem)
        successful_runs = sum(
            event["output"]["action"]["type"] == "run" and event["environment_result"]["ok"]
            for event in self.events
        )
        public_pass = (
            self.state["terminal_status"] == "completed"
            and required_artifacts_exist(self.workspace, self.problem, include_report=True)
            and validation["passed"]
            and successful_runs >= 1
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
                "public_validation": validation,
                "successful_runs": successful_runs,
            },
            "events": public_events,
            "final_state": copy.deepcopy(self.state["summary"]),
        }
