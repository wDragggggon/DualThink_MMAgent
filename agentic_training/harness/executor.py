"""Action execution and normalized observations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import SandboxConfig
from .sandbox import CommandSandbox
from .schemas import REGISTRY
from .workspace import changed_files, escaping_symlinks, safe_path, snapshot, workspace_size


def _observation(
    action: str,
    ok: bool,
    *,
    cmd: str | None = None,
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if cmd is not None:
        results["cmd"] = cmd
    if exit_code is not None or action == "run":
        results["exit_code"] = exit_code
    if stdout:
        results["stdout"] = stdout
    if stderr:
        results["stderr"] = stderr
    value = {"action": action, "ok": ok, "results": results}
    REGISTRY.validate_observation(value)
    return value


class ActionExecutor:
    def __init__(self, workspace: Path, sandbox: SandboxConfig | None = None) -> None:
        self.workspace = workspace.resolve()
        self.sandbox_config = sandbox or SandboxConfig.from_env()

    def execute(
        self,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], list[str], dict[str, Any] | None]:
        REGISTRY.validate_action_command(action)
        action_type = action["type"]
        before = snapshot(self.workspace)
        source_context = None
        try:
            if action_type == "code":
                target = safe_path(self.workspace, action["path"], write=True)
                if target.exists():
                    observation = _observation("code", False, stderr=f"FileExistsError: {action['path']} already exists; use edit instead.")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(action["content"], encoding="utf-8")
                    observation = _observation("code", True, stdout=f"created file: {action['path']}")
            elif action_type == "edit":
                target = safe_path(self.workspace, action["path"], write=True)
                if not target.is_file():
                    observation = _observation("edit", False, stderr=f"FileNotFoundError: {action['path']} does not exist; use code instead.")
                else:
                    target.write_text(action["content"], encoding="utf-8")
                    observation = _observation("edit", True, stdout=f"updated file: {action['path']}")
            elif action_type == "read":
                files, sections = [], []
                for relative in action["paths"]:
                    target = safe_path(self.workspace, relative)
                    if not target.is_file():
                        observation = _observation("read", False, stderr=f"FileNotFoundError: {relative} does not exist")
                        break
                    content = target.read_text(encoding="utf-8")[:self.sandbox_config.source_chars]
                    files.append({"path": relative, "content": content})
                    sections.append(f"===== {relative} =====\n{content}")
                else:
                    source_context = {"files": files}
                    observation = _observation("read", True, stdout="\n".join(sections)[-self.sandbox_config.output_chars:])
            elif action_type == "run":
                result = CommandSandbox(self.workspace, self.sandbox_config).run(action["cmd"])
                observation = _observation(
                    "run",
                    result.exit_code == 0 and not result.timed_out,
                    cmd=action["cmd"],
                    exit_code=result.exit_code,
                    stdout=result.stdout,
                    stderr=result.stderr,
                )
            elif action_type == "report":
                target = safe_path(self.workspace, action["path"], write=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(action["content"], encoding="utf-8")
                observation = _observation("report", True, stdout=f"written file: {action['path']}")
            else:
                raise ValueError(f"unsupported action type: {action_type}")
        except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
            observation = _observation(action_type, False, stderr=f"{type(exc).__name__}: {exc}")

        after = snapshot(self.workspace)
        changed = changed_files(before, after)
        violations = escaping_symlinks(self.workspace)
        if violations:
            observation = _observation(
                action_type,
                False,
                cmd=action.get("cmd"),
                exit_code=observation.get("results", {}).get("exit_code"),
                stdout=observation.get("results", {}).get("stdout", ""),
                stderr=f"SandboxViolationError: escaping symlink(s): {', '.join(violations[:5])}",
            )
        size_limit = self.sandbox_config.workspace_size_mb * 1024 * 1024
        if workspace_size(self.workspace) > size_limit:
            observation = _observation(
                action_type,
                False,
                cmd=action.get("cmd"),
                exit_code=observation.get("results", {}).get("exit_code"),
                stderr=f"SandboxViolationError: workspace exceeds {self.sandbox_config.workspace_size_mb} MiB",
            )
        REGISTRY.validate_observation(observation)
        return observation, changed, source_context
