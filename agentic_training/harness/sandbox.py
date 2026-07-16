"""Pluggable, resource-bounded execution backends for model commands."""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from .config import SandboxConfig
from .errors import SandboxUnavailableError
from .workspace import PROJECT_ROOT


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


def _restricted_environment() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }


class ExecutionBackend(ABC):
    """Command backend used by ActionExecutor.

    Implementations are action-scoped: the workspace persists on the host,
    while every command receives a fresh process or container boundary.
    """

    def __init__(self, workspace: Path, config: SandboxConfig) -> None:
        self.workspace = workspace.resolve()
        self.config = config

    @property
    def host_environment(self) -> dict[str, str]:
        return _restricted_environment()

    @abstractmethod
    def build_command(self, command: str) -> list[str]:
        """Build argv without invoking a shell on the host."""

    def _terminate(self, process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _normalize_result(self, result: CommandResult) -> CommandResult:
        return result

    def run(self, command: str) -> CommandResult:
        argv = self.build_command(command)
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=self.workspace,
                    env=self.host_environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    start_new_session=True,
                )
            except OSError as exc:
                raise SandboxUnavailableError(f"cannot start command sandbox: {exc}") from exc
            timed_out = False
            try:
                process.wait(timeout=self.config.timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate(process)
                process.wait()
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read().decode("utf-8", errors="replace")[-self.config.output_chars:]
            stderr = stderr_file.read().decode("utf-8", errors="replace")[-self.config.output_chars:]
        if timed_out:
            suffix = f"TimeoutError: command exceeded the harness limit of {self.config.timeout_sec} seconds"
            stderr = f"{stderr.rstrip()}\n{suffix}" if stderr else suffix
            return CommandResult(None, stdout, stderr, timed_out=True)
        return self._normalize_result(CommandResult(process.returncode, stdout, stderr))

    @abstractmethod
    def probe(self) -> CommandResult:
        """Verify that the backend enforces its advertised isolation."""


class _PrlimitBackend(ExecutionBackend):
    @staticmethod
    def _current_user_threads() -> int:
        uid = os.getuid()
        total = 0
        for process in Path("/proc").glob("[0-9]*"):
            try:
                status = (process / "status").read_text(encoding="utf-8")
                uid_line = next(line for line in status.splitlines() if line.startswith("Uid:"))
                if int(uid_line.split()[1]) == uid:
                    total += sum(1 for _ in (process / "task").iterdir())
            except (OSError, StopIteration, ValueError):
                continue
        return total

    def _prlimit_prefix(self) -> list[str]:
        prlimit = shutil.which("prlimit")
        if not prlimit:
            raise SandboxUnavailableError("prlimit is required to enforce command resource limits")
        return [
            prlimit,
            f"--cpu={max(self.config.cpu_time_sec, 1)}",
            f"--as={max(self.config.memory_mb, 256) * 1024 * 1024}",
            f"--fsize={max(self.config.file_size_mb, 1) * 1024 * 1024}",
            f"--nofile={max(self.config.max_open_files, 32)}",
            f"--nproc={self._current_user_threads() + max(self.config.max_processes, 32)}",
            "--",
        ]

    def _probe_command(self) -> str:
        project_marker = shlex.quote(str(PROJECT_ROOT / "README.md"))
        return (
            "set -eu; "
            "probe=.agent_harness_probe; "
            "printf probe > \"$probe\"; rm -f \"$probe\"; "
            f"test ! -e {project_marker}; "
            "test ! -e /proc/1/environ; "
            "if [ -d test ]; then "
            "  if (printf forbidden > test/.agent_harness_probe) 2>/dev/null; then "
            "    rm -f test/.agent_harness_probe; exit 91; "
            "  fi; "
            "fi; "
            "printf harness-sandbox-ok"
        )

    def probe(self) -> CommandResult:
        return self.run(self._probe_command())


class BubblewrapBackend(_PrlimitBackend):
    """Linux namespace sandbox with the workspace as its only writable bind."""

    def build_command(self, command: str) -> list[str]:
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise SandboxUnavailableError("bubblewrap is required but was not found")
        argv = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--ro-bind", "/", "/",
            "--tmpfs", "/tmp",
            "--tmpfs", "/proc",
            "--dev", "/dev",
            "--dir", "/tmp/workspace",
            "--bind", str(self.workspace), "/tmp/workspace",
            "--tmpfs", str(PROJECT_ROOT.parent),
        ]
        home = Path.home()
        for hidden in (".ssh", ".codex", ".config", ".cache", ".aws", ".gnupg"):
            destination = home / hidden
            if destination.is_dir():
                argv.extend(["--tmpfs", str(destination)])
        for hidden_file in (".netrc", ".gitconfig"):
            destination = home / hidden_file
            if destination.is_file():
                argv.extend(["--ro-bind", "/dev/null", str(destination)])
        public_inputs = self.workspace / "test"
        if public_inputs.is_dir():
            argv.extend(["--ro-bind", str(public_inputs), "/tmp/workspace/test"])
        argv.extend([
            "--chdir", "/tmp/workspace",
            "--clearenv",
            "--setenv", "PATH", _restricted_environment()["PATH"],
            "--setenv", "HOME", "/tmp",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LANG", _restricted_environment()["LANG"],
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "OMP_NUM_THREADS", "1",
        ])
        if not self.config.deny_network:
            argv.append("--share-net")
        argv.extend(["/bin/bash", "--noprofile", "--norc", "-c", command])
        return self._prlimit_prefix() + argv

    def _normalize_result(self, result: CommandResult) -> CommandResult:
        if result.exit_code != 0 and result.stderr.lstrip().startswith("bwrap:"):
            return CommandResult(
                result.exit_code,
                result.stdout,
                "SandboxUnavailableError: " + result.stderr.strip(),
            )
        return result


class ProcessBackend(_PrlimitBackend):
    """Trusted-development fallback without filesystem or network isolation."""

    def build_command(self, command: str) -> list[str]:
        return self._prlimit_prefix() + [
            "/bin/bash", "--noprofile", "--norc", "-c", command
        ]


class DockerBackend(ExecutionBackend):
    """Run each command in a disposable, network-isolated Docker container."""

    _UNAVAILABLE_MARKERS = (
        "cannot connect to the docker daemon",
        "permission denied while trying to connect to the docker daemon",
        "error during connect",
        "no such image",
        "pull access denied",
    )

    def __init__(
        self,
        workspace: Path,
        config: SandboxConfig,
        *,
        docker_binary: str | None = None,
    ) -> None:
        super().__init__(workspace, config)
        self.docker_binary = docker_binary or shutil.which("docker") or ""
        if not self.docker_binary:
            raise SandboxUnavailableError("docker CLI is required but was not found")
        self._container_name = ""

    @property
    def host_environment(self) -> dict[str, str]:
        # These variables are consumed by the Docker client, not forwarded to
        # the untrusted container. Rootless/context-based daemons need them.
        environment = os.environ.copy()
        environment.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        return environment

    def build_command(self, command: str) -> list[str]:
        self._container_name = f"dualthink-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        memory = f"{self.config.memory_mb}m"
        file_size = self.config.file_size_mb * 1024 * 1024
        workspace_mount = f"type=bind,src={self.workspace},dst=/workspace"
        argv = [
            self.docker_binary,
            "run",
            "--rm",
            "--pull=never",
            "--name", self._container_name,
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit", str(self.config.max_processes),
            "--memory", memory,
            "--memory-swap", memory,
            "--cpus", str(self.config.docker_cpus),
            "--ulimit", f"nofile={self.config.max_open_files}:{self.config.max_open_files}",
            "--ulimit", f"fsize={file_size}:{file_size}",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,size={self.config.docker_tmpfs_mb}m",
            "--mount", workspace_mount,
            "--workdir", "/workspace",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--env", "HOME=/tmp",
            "--env", "TMPDIR=/tmp",
            "--env", "LANG=C.UTF-8",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "OMP_NUM_THREADS=1",
        ]
        argv.extend(["--network", "none" if self.config.deny_network else "bridge"])
        public_inputs = self.workspace / "test"
        if public_inputs.is_dir():
            argv.extend([
                "--mount",
                f"type=bind,src={public_inputs},dst=/workspace/test,readonly",
            ])
        argv.extend([
            self.config.docker_image,
            "/bin/bash", "--noprofile", "--norc", "-c", command,
        ])
        return argv

    def _terminate(self, process: subprocess.Popen[bytes]) -> None:
        if self._container_name:
            try:
                subprocess.run(
                    [self.docker_binary, "kill", self._container_name],
                    env=self.host_environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        super()._terminate(process)

    def _normalize_result(self, result: CommandResult) -> CommandResult:
        lowered = result.stderr.lower()
        if result.exit_code != 0 and any(marker in lowered for marker in self._UNAVAILABLE_MARKERS):
            return CommandResult(
                result.exit_code,
                result.stdout,
                "SandboxUnavailableError: " + result.stderr.strip(),
            )
        return result

    def probe(self) -> CommandResult:
        project_marker = shlex.quote(str(PROJECT_ROOT / "README.md"))
        command = (
            "set -eu; "
            "probe=.agent_harness_probe; "
            "printf probe > \"$probe\"; rm -f \"$probe\"; "
            f"test ! -e {project_marker}; "
            "test ! -e /root/.ssh; "
            "if [ -d test ]; then "
            "  if (printf forbidden > test/.agent_harness_probe) 2>/dev/null; then "
            "    rm -f test/.agent_harness_probe; exit 91; "
            "  fi; "
            "fi; "
            "printf harness-docker-ok"
        )
        return self.run(command)


def create_execution_backend(workspace: Path, config: SandboxConfig) -> ExecutionBackend:
    if config.backend == "bubblewrap":
        return BubblewrapBackend(workspace, config)
    if config.backend == "process":
        return ProcessBackend(workspace, config)
    if config.backend == "docker":
        return DockerBackend(workspace, config)
    raise SandboxUnavailableError(f"unsupported sandbox backend: {config.backend}")


class CommandSandbox:
    """Backward-compatible facade over the pluggable execution backends."""

    def __init__(self, workspace: Path, config: SandboxConfig) -> None:
        self.backend = create_execution_backend(workspace, config)

    def build_command(self, command: str) -> list[str]:
        return self.backend.build_command(command)

    def run(self, command: str) -> CommandResult:
        return self.backend.run(command)

    def probe(self) -> CommandResult:
        return self.backend.probe()
