"""Gym-like environment interface shared by rollout, replay and RL workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .runtime import AgentSession


class Environment(ABC):
    """Serializable reset/step boundary around an Agent episode."""

    @abstractmethod
    def reset(self, *, overwrite: bool = True) -> dict[str, Any]:
        """Create a fresh episode and return its first model observation."""

    @abstractmethod
    def observe(self) -> dict[str, Any]:
        """Return the current model observation without mutating the episode."""

    @abstractmethod
    def step(self, output: dict[str, Any]) -> dict[str, Any]:
        """Execute one model output and return a transition."""

    @abstractmethod
    def trajectory(self) -> dict[str, Any]:
        """Return the committed public trajectory for the episode."""

    @abstractmethod
    def close(self) -> None:
        """Release environment-owned resources."""


class SessionEnvironment(Environment):
    """Local Environment implementation backed by a recoverable AgentSession.

    The return values contain only JSON-serializable objects, so the same
    contract can later be transported over HTTP, gRPC, Ray or a queue without
    changing the policy-side protocol.
    """

    def __init__(
        self,
        task_dir: Path,
        session_dir: Path,
        *,
        config: RuntimeConfig | None = None,
    ) -> None:
        self.task_dir = task_dir.resolve()
        self.session_dir = session_dir.resolve()
        self.config = config or RuntimeConfig()
        self._session: AgentSession | None = None

    @classmethod
    def open(cls, session_dir: Path) -> "SessionEnvironment":
        session = AgentSession.open(session_dir.resolve())
        environment = cls(
            Path(session.state["task_dir"]),
            session_dir,
            config=session.config,
        )
        environment._session = session
        return environment

    @property
    def session(self) -> AgentSession:
        if self._session is None:
            raise RuntimeError("environment has not been reset")
        return self._session

    @property
    def episode_id(self) -> str:
        return self.session_dir.name

    def _observation(self) -> dict[str, Any]:
        session = self.session
        terminal_status = session.state["terminal_status"]
        return {
            "episode_id": self.episode_id,
            "turn_id": session.state["turn_id"],
            "terminal_status": terminal_status,
            "done": terminal_status != "running",
            "model_input": None if terminal_status != "running" else session.current_input(),
        }

    def reset(self, *, overwrite: bool = True) -> dict[str, Any]:
        self._session = AgentSession.create(
            self.task_dir,
            self.session_dir,
            config=self.config,
            overwrite=overwrite,
        )
        return self._observation()

    def observe(self) -> dict[str, Any]:
        return self._observation()

    def step(self, output: dict[str, Any]) -> dict[str, Any]:
        event = self.session.step(output)
        current = self._observation()
        return {
            "episode_id": self.episode_id,
            "turn_id": event["turn_id"],
            "environment_result": event["environment_result"],
            "files_changed": event["files_changed"],
            "terminal_status": current["terminal_status"],
            "done": current["done"],
            "next_model_input": current["model_input"],
        }

    def trajectory(self) -> dict[str, Any]:
        return self.session.trajectory(trajectory_id=f"{self.episode_id}_runtime")

    def close(self) -> None:
        # Current execution backends are action-scoped. Keeping close() in the
        # contract lets a future remote or pooled backend release its lease.
        self._session = None
