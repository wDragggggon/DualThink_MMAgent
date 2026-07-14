"""Resource-bounded command execution for model-generated scripts."""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import tempfile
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


class CommandSandbox:
    """Execute commands in bubblewrap, with an explicit test-only fallback."""

    def __init__(self, workspace: Path, config: SandboxConfig) -> None:
        self.workspace = workspace.resolve()
        self.config = config

    @staticmethod
    def _current_user_threads() -> int:
        """Return the host-wide thread count used by Linux RLIMIT_NPROC."""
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

    def _bubblewrap_command(self, command: str) -> list[str]:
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
            "--setenv", "PATH", os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "--setenv", "HOME", "/tmp",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LANG", os.environ.get("LANG", "C.UTF-8"),
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "OMP_NUM_THREADS", "1",
        ])
        if not self.config.deny_network:
            argv.append("--share-net")
        argv.extend(["/bin/bash", "--noprofile", "--norc", "-c", command])
        return self._prlimit_prefix() + argv

    def _process_command(self, command: str) -> list[str]:
        if self.config.backend != "process":
            raise SandboxUnavailableError(f"unsupported sandbox backend: {self.config.backend}")
        return self._prlimit_prefix() + ["/bin/bash", "--noprofile", "--norc", "-c", command]

    def build_command(self, command: str) -> list[str]:
        if self.config.backend == "bubblewrap":
            return self._bubblewrap_command(command)
        return self._process_command(command)

    def run(self, command: str) -> CommandResult:
        argv = self.build_command(command)
        environment = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=self.workspace,
                    env=environment,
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
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read().decode("utf-8", errors="replace")[-self.config.output_chars:]
            stderr = stderr_file.read().decode("utf-8", errors="replace")[-self.config.output_chars:]
        if timed_out:
            suffix = f"TimeoutError: command exceeded the harness limit of {self.config.timeout_sec} seconds"
            stderr = f"{stderr.rstrip()}\n{suffix}" if stderr else suffix
            return CommandResult(None, stdout, stderr, timed_out=True)
        if self.config.backend == "bubblewrap" and process.returncode != 0 and stderr.lstrip().startswith("bwrap:"):
            stderr = "SandboxUnavailableError: " + stderr.strip()
        return CommandResult(process.returncode, stdout, stderr)

    def probe(self) -> CommandResult:
        project_marker = shlex.quote(str(PROJECT_ROOT / "README.md"))
        command = (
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
        return self.run(command)
