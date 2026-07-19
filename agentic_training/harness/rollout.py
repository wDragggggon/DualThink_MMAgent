"""Reusable model-to-environment rollout loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .client import OpenAICompatibleClient, extract_json_object
from .config import RuntimeConfig
from .errors import HarnessError, ProtocolError
from .runtime import AgentSession
from .schemas import REGISTRY


def run_model_session(
    *,
    task_dir: Path,
    session_dir: Path,
    client: OpenAICompatibleClient,
    system_prompt: str,
    config: RuntimeConfig,
    temperature: float = 0.1,
    top_p: float = 0.9,
    max_tokens: int = 3072,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run one complete recoverable Agent episode and persist trajectory.json."""
    session = AgentSession.create(
        task_dir,
        session_dir,
        config=config,
        overwrite=overwrite,
    )
    invalid_attempts: list[dict[str, Any]] = []
    while (
        session.state["terminal_status"] == "running"
        and session.state["turn_id"] < session.config.max_turns
    ):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": session.current_input()},
        ]
        output = None
        for retry in range(2):
            raw = client.complete(
                messages,
                temperature=temperature if retry == 0 else 0.0,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            try:
                candidate = extract_json_object(raw)
                REGISTRY.validate_action(candidate)
                output = candidate
                break
            except (ValueError, json.JSONDecodeError, HarnessError) as exc:
                invalid_attempts.append({
                    "turn_id": session.state["turn_id"],
                    "retry": retry,
                    "error": str(exc),
                    "raw": raw[:4000],
                })
                messages.extend([
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"上一输出无法执行：{exc}。状态不变，只重新输出一个符合 schema 的 JSON 对象。",
                    },
                ])
        if output is None:
            session.mark_terminal("schema_failure", "model failed schema correction")
            break
        try:
            session.step(output)
        except ProtocolError as exc:
            invalid_attempts.append({
                "turn_id": session.state["turn_id"],
                "error": str(exc),
                "output": output,
            })
            session.mark_terminal("protocol_failure", str(exc))
    if session.state["terminal_status"] == "running":
        session.mark_terminal("max_turns", "configured turn limit reached")
    trajectory = session.trajectory()
    trajectory["invalid_attempts"] = invalid_attempts
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "trajectory.json").write_text(
        json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return trajectory
