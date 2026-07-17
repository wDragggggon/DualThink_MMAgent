"""Action execution and normalized observations."""

from __future__ import annotations

import csv
import io
import json
from itertools import islice
from pathlib import Path
from typing import Any

from .config import SandboxConfig
from .sandbox import ExecutionBackend, create_execution_backend
from .schemas import REGISTRY
from .workspace import changed_files, escaping_symlinks, safe_path, snapshot, workspace_size


DATA_PREVIEW_ROWS = 3


def _clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = f"\n... [省略 {len(text) - max_chars} 个字符] ...\n"
    available = max(0, max_chars - len(marker))
    head = int(available * 0.75)
    return text[:head] + marker + text[-(available - head):]


def _model_safe_process_text(text: str, workspace: Path) -> str:
    """Hide host/session paths while preserving the original process message."""
    if not text:
        return text
    normalized = text.replace(str(workspace), ".")
    # Docker uses a stable container path; expose the same relative-path view
    # regardless of execution backend.
    normalized = normalized.replace("/workspace/", "./")
    return normalized


def _delimited_preview(path: Path, delimiter: str, max_chars: int) -> str:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader, [])
        preview_rows: list[list[str]] = []
        missing = [0 for _ in header]
        kinds: list[set[str]] = [set() for _ in header]
        total_rows = 0
        for row in reader:
            total_rows += 1
            if len(preview_rows) < DATA_PREVIEW_ROWS:
                preview_rows.append(row)
            for index in range(len(header)):
                value = row[index].strip() if index < len(row) else ""
                if not value:
                    missing[index] += 1
                    continue
                lowered = value.lower()
                if lowered in {"true", "false"}:
                    kinds[index].add("bool")
                    continue
                try:
                    int(value)
                    kinds[index].add("int")
                    continue
                except ValueError:
                    pass
                try:
                    float(value)
                    kinds[index].add("float")
                    continue
                except ValueError:
                    pass
                if (value.startswith("[") and value.endswith("]")) or (
                    value.startswith("{") and value.endswith("}")
                ):
                    kinds[index].add("json")
                else:
                    kinds[index].add("string")
    output = io.StringIO()
    writer = csv.writer(output, delimiter=delimiter, lineterminator="\n")
    if header:
        writer.writerow(header)
    writer.writerows(preview_rows)
    fields = []
    for index, name in enumerate(header):
        inferred = "/".join(sorted(kinds[index])) or "unknown"
        fields.append(f"- {name}: type={inferred}, missing={missing[index]}")
    remaining_rows = max(0, total_rows - len(preview_rows))
    note = f"[表格摘要] rows={total_rows}, columns={len(header)}\n"
    note += "字段：\n" + ("\n".join(fields) if fields else "- 无") + "\n"
    note += f"样例：前 {len(preview_rows)} 行\n"
    if remaining_rows:
        note += f"[其余 {remaining_rows} 行未注入模型上下文；完整文件由生成的 Python 代码读取]\n"
    return _clip_text(note + output.getvalue(), max_chars)


def _jsonl_preview(path: Path, max_chars: int) -> str:
    with path.open("r", encoding="utf-8") as stream:
        preview = list(islice(stream, DATA_PREVIEW_ROWS))
        remaining = sum(1 for _ in stream)
    keys: set[str] = set()
    for line in preview:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            keys.update(str(key) for key in item)
    note = f"[JSONL 摘要] records={len(preview) + remaining}, keys={sorted(keys)}\n"
    if remaining:
        note += f"[其余 {remaining} 条未注入模型上下文；完整文件由生成的 Python 代码读取]\n"
    return _clip_text(note + "".join(preview), max_chars)


def _json_preview(path: Path, max_chars: int) -> str:
    if path.stat().st_size > 4 * 1024 * 1024:
        return f"[JSON 文件] bytes={path.stat().st_size}。文件较大，请生成短分析脚本读取结构和所需统计。"
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        sample = value[:2]
        summary = f"[JSON 摘要] root=array, length={len(value)}\n"
    elif isinstance(value, dict):
        sample = dict(list(value.items())[:8])
        summary = f"[JSON 摘要] root=object, keys={list(value)}\n"
    else:
        sample = value
        summary = f"[JSON 摘要] root={type(value).__name__}\n"
    return _clip_text(summary + json.dumps(sample, ensure_ascii=False, indent=2), max_chars)


def _read_for_model(path: Path, max_chars: int) -> str:
    suffix = path.suffix.lower()
    # Small public configuration files are part of the task contract and are
    # more useful in full. Record-oriented data is represented by a bounded
    # schema/sample preview; generated code still reads the complete file.
    if path.name == "config.csv":
        return _clip_text(path.read_text(encoding="utf-8"), max_chars)
    if suffix == ".csv":
        return _delimited_preview(path, ",", max_chars)
    if suffix == ".tsv":
        return _delimited_preview(path, "\t", max_chars)
    if suffix in {".jsonl", ".ndjson"}:
        return _jsonl_preview(path, max_chars)
    if suffix == ".json":
        return _json_preview(path, max_chars)
    if suffix in {".parquet", ".npy", ".npz", ".pkl", ".pickle"}:
        return (
            f"[二进制数据文件] path={path.name}, bytes={path.stat().st_size}。"
            "请生成短分析脚本，用对应库读取结构和当前决策需要的统计量。"
        )
    return _clip_text(path.read_text(encoding="utf-8"), max_chars)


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
    def __init__(
        self,
        workspace: Path,
        sandbox: SandboxConfig | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.sandbox_config = sandbox or SandboxConfig.from_env()
        self.backend = backend

    def execute(
        self,
        action: dict[str, Any],
    ) -> tuple[dict[str, Any], list[str], dict[str, Any] | None]:
        REGISTRY.validate_action_command(action)
        action_type = action["type"]
        before = snapshot(self.workspace)
        source_context = None
        try:
            if action_type == "write":
                target = safe_path(self.workspace, action["path"], write=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                existed = target.exists()
                target.write_text(action["content"], encoding="utf-8")
                verb = "updated" if existed else "created"
                observation = _observation("write", True, stdout=f"{verb} file: {action['path']}")
            elif action_type == "read":
                files, sections = [], []
                remaining_chars = self.sandbox_config.source_chars
                paths = action["paths"]
                for index, relative in enumerate(paths):
                    target = safe_path(self.workspace, relative)
                    if not target.is_file():
                        observation = _observation("read", False, stderr=f"FileNotFoundError: {relative} does not exist")
                        break
                    remaining_files = len(paths) - index
                    budget = max(512, remaining_chars // remaining_files)
                    content = _read_for_model(target, budget)
                    remaining_chars = max(0, remaining_chars - len(content))
                    files.append({"path": relative, "content": content})
                    sections.append(f"===== {relative} =====\n{content}")
                else:
                    source_context = {"files": files}
                    observation = _observation(
                        "read",
                        True,
                        stdout=_clip_text("\n".join(sections), self.sandbox_config.output_chars),
                    )
            elif action_type == "run":
                backend = self.backend or create_execution_backend(
                    self.workspace, self.sandbox_config
                )
                result = backend.run(action["cmd"])
                observation = _observation(
                    "run",
                    result.exit_code == 0 and not result.timed_out,
                    cmd=action["cmd"],
                    exit_code=result.exit_code,
                    stdout=_model_safe_process_text(result.stdout, self.workspace),
                    stderr=_model_safe_process_text(result.stderr, self.workspace),
                )
            elif action_type == "finish":
                target = safe_path(self.workspace, action["path"], write=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(action["content"], encoding="utf-8")
                observation = _observation("finish", True, stdout=f"written file: {action['path']}")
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
