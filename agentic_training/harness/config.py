"""Configuration objects for the Agent Runtime."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SandboxConfig:
    """Limits applied to model-generated commands.

    ``bubblewrap`` is the production default and fails closed. ``process`` is
    intended only for tests or trusted development environments.
    """

    backend: str = "bubblewrap"
    timeout_sec: int = 120
    cpu_time_sec: int = 120
    memory_mb: int = 8192
    file_size_mb: int = 256
    workspace_size_mb: int = 512
    max_open_files: int = 256
    max_processes: int = 256
    output_chars: int = 8000
    source_chars: int = 20000
    deny_network: bool = True
    docker_image: str = "dualthink-agent-runtime:py310"
    docker_cpus: float = 2.0
    docker_tmpfs_mb: int = 256

    def __post_init__(self) -> None:
        if self.backend not in {"bubblewrap", "process", "docker"}:
            raise ValueError(f"unsupported sandbox backend: {self.backend}")
        positive = {
            "timeout_sec": self.timeout_sec,
            "cpu_time_sec": self.cpu_time_sec,
            "memory_mb": self.memory_mb,
            "file_size_mb": self.file_size_mb,
            "workspace_size_mb": self.workspace_size_mb,
            "max_open_files": self.max_open_files,
            "max_processes": self.max_processes,
            "output_chars": self.output_chars,
            "source_chars": self.source_chars,
            "docker_tmpfs_mb": self.docker_tmpfs_mb,
        }
        invalid = [name for name, value in positive.items() if int(value) <= 0]
        if invalid:
            raise ValueError(f"sandbox limits must be positive: {', '.join(invalid)}")
        if self.docker_cpus <= 0:
            raise ValueError("docker_cpus must be positive")
        if not self.docker_image.strip() or any(char.isspace() for char in self.docker_image):
            raise ValueError("docker_image must be a non-empty image reference without whitespace")

    @classmethod
    def from_env(cls, *, timeout_sec: int | None = None) -> "SandboxConfig":
        values: dict[str, Any] = {
            "backend": os.environ.get("AGENT_HARNESS_SANDBOX", "bubblewrap"),
            "docker_image": os.environ.get(
                "AGENT_HARNESS_DOCKER_IMAGE", "dualthink-agent-runtime:py310"
            ),
        }
        if timeout_sec is not None:
            values["timeout_sec"] = timeout_sec
            values["cpu_time_sec"] = max(timeout_sec, 1)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SandboxConfig":
        return cls(**value)


@dataclass(frozen=True)
class RuntimeConfig:
    max_turns: int = 20
    no_progress_limit: int = 5
    sandbox: SandboxConfig = SandboxConfig()

    def __post_init__(self) -> None:
        if self.max_turns <= 0 or self.no_progress_limit <= 0:
            raise ValueError("runtime turn limits must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": self.max_turns,
            "no_progress_limit": self.no_progress_limit,
            "sandbox": self.sandbox.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RuntimeConfig":
        return cls(
            max_turns=int(value.get("max_turns", 20)),
            no_progress_limit=int(value.get("no_progress_limit", 5)),
            sandbox=SandboxConfig.from_dict(value.get("sandbox", {})),
        )
