"""Optional semantic TRACE judge using an OpenAI-compatible endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_training.harness.client import OpenAICompatibleClient, extract_json_object

from .schema import SEMANTIC_REVIEW_SCHEMA, validate_semantic_review


SYSTEM_PROMPT = """你是 TRACE 中的语义诊断子评估器。你只能使用公开题面、真实轨迹、代码摘录和确定性证据。

你的职责是判断任务理解、策略质量、错误诊断、约束推理和证据一致性。禁止猜测隐藏答案，禁止把没有执行证据的主张当作事实，禁止覆盖确定性质量门结论。不同于常见模板的解法只要有真实证据就不应扣分。

每个维度按 0 到 5 分评分，并给出一句引用具体轨迹事实的理由。`diagnosis` 只在证据能够支持一个主要语义根因时选择对应 bucket；证据不足时必须选择 none。`evidence_turns` 只能引用输入轨迹中的真实轮次，confidence 表示该候选归因的把握。`root_cause_adjustments` 只能补充或重新排序语义根因，不得删除确定性证据。只输出符合给定 JSON Schema 的对象。"""


def compact_teacher_payload(
    trajectory: dict[str, Any],
    objective_report: dict[str, Any],
    problem: dict[str, Any] | None,
    workspace: Path | None,
) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for event in trajectory.get("events", []):
        action = dict(event.get("output", {}).get("action", {}))
        if "content" in action:
            content = str(action.pop("content"))
            action["content_excerpt"] = content[:1800]
            action["content_truncated"] = len(content) > 1800
        results = event.get("environment_result", {}).get("results", {})
        events.append({
            "turn_id": event.get("turn_id"),
            "model_input": str(event.get("input", ""))[-1800:],
            "reason": str(event.get("output", {}).get("reason", ""))[:1200],
            "action": action,
            "observation": {
                "ok": event.get("environment_result", {}).get("ok"),
                "stdout": str(results.get("stdout", ""))[:900],
                "stderr": str(results.get("stderr", ""))[-1200:],
            },
        })
    code: list[dict[str, str]] = []
    budget = 6000
    if workspace and workspace.is_dir():
        for path in sorted(workspace.rglob("*.py")):
            if "test" in path.relative_to(workspace).parts or budget <= 0:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")[:budget]
            code.append({"path": str(path.relative_to(workspace)), "excerpt": text})
            budget -= len(text)
    return {
        "public_problem": problem or {},
        "trajectory": events,
        "code_excerpts": code,
        "objective_gates": objective_report["gates"],
        "objective_scores": objective_report["scores"],
        "objective_findings": objective_report["findings"],
        "objective_root_causes": objective_report["root_causes"],
    }


def run_semantic_judge(
    trajectory: dict[str, Any],
    objective_report: dict[str, Any],
    *,
    problem: dict[str, Any] | None,
    workspace: Path | None,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    client = OpenAICompatibleClient(base_url, model, api_key)
    payload = compact_teacher_payload(trajectory, objective_report, problem, workspace)
    raw = client.complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=2500,
        json_schema=SEMANTIC_REVIEW_SCHEMA,
    )
    review = extract_json_object(raw)
    validate_semantic_review(review)
    return review
