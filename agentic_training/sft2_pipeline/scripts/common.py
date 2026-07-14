#!/usr/bin/env python3
"""Shared helpers for the SFT-2 rollout and correction pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentic_training.harness import (  # noqa: E402
    OpenAICompatibleClient,
    extract_json_object,
    trajectory_score,
)

PIPELINE_ROOT = PROJECT_ROOT / "agentic_training/sft2_pipeline"
DATA_ROOT = PIPELINE_ROOT / "data"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "agentic_training/prompts/system_prompt.md"
STUDENT_ADDENDUM_PATH = PIPELINE_ROOT / "prompts/student_addendum.md"


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(path: Path | None = None) -> Dict[str, Any]:
    return read_json(path or PIPELINE_ROOT / "configs/default.json")


def system_prompt() -> str:
    return (
        SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        + "\n\n"
        + STUDENT_ADDENDUM_PATH.read_text(encoding="utf-8").strip()
    )


class CodexClient:
    """Run one bounded teacher call through the authenticated Codex CLI."""

    def __init__(
        self,
        model: str,
        output_schema: Path | None = None,
        reasoning_effort: str = "medium",
    ) -> None:
        self.model = model
        self.output_schema = output_schema
        self.reasoning_effort = reasoning_effort

    def complete(self, messages: list[Dict[str, str]], **_: Any) -> str:
        prompt = "\n\n".join(f"[{item['role']}]\n{item['content']}" for item in messages)
        with tempfile.TemporaryDirectory(prefix="sft2_codex_") as temp:
            output = Path(temp) / "answer.json"
            command = [
                "codex",
                "-a",
                "never",
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--output-last-message",
                str(output),
            ]
            if self.output_schema is not None:
                command.extend(["--output-schema", str(self.output_schema)])
            if self.model:
                command.extend(["--model", self.model])
            command.append("-")
            last_error = "unknown Codex failure"
            # Codex already retries transport errors internally. Keep this
            # outer retry bounded so one unavailable teacher call cannot hold
            # a worker for hours.
            for attempt in range(2):
                output.unlink(missing_ok=True)
                try:
                    completed = subprocess.run(
                        command,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        cwd=PROJECT_ROOT,
                        timeout=1800,
                        check=False,
                    )
                    if completed.returncode == 0 and output.exists():
                        return output.read_text(encoding="utf-8")
                    last_error = completed.stderr[-4000:] or completed.stdout[-4000:]
                except subprocess.TimeoutExpired as exc:
                    last_error = f"teacher timeout after {exc.timeout}s"
                if attempt < 1:
                    time.sleep(min(5 * (2 ** attempt), 60))
            raise RuntimeError(f"Codex teacher failed after retries: {last_error}")


def task_dirs(root: Path, limit: int | None = None) -> list[Path]:
    result = sorted(path for path in root.iterdir() if path.is_dir() and (path / "test/test.json").is_file())
    return result[:limit] if limit else result
