"""Canonical PGRT skill buckets and deterministic TRACE routes."""

from __future__ import annotations

from typing import Any


SKILL_BUCKETS: dict[str, dict[str, Any]] = {
    "protocol": {
        "name": "协议格式",
        "scope": "JSON、Action Schema 和动作参数合法性。",
        "diagnosis": "deterministic",
        "sample_type": "schema_correction",
    },
    "understanding": {
        "name": "任务与证据理解",
        "scope": "理解题目、字段、文件内容和环境反馈，并判断还缺少哪些信息。",
        "diagnosis": "teacher",
        "sample_type": "grounded_understanding",
    },
    "strategy": {
        "name": "求解策略",
        "scope": "选择合适算法、目标函数和约束建模方式。",
        "diagnosis": "teacher",
        "sample_type": "strategy_selection",
    },
    "implementation": {
        "name": "代码实现",
        "scope": "生成可解析、可执行并处理公开边界条件的代码。",
        "diagnosis": "teacher",
        "sample_type": "correct_implementation",
    },
    "workflow": {
        "name": "流程推进",
        "scope": "在正常状态下合理选择 read、write、run 和 finish，避免重复或提前结束。",
        "diagnosis": "teacher",
        "sample_type": "workflow_transition",
    },
    "debugging": {
        "name": "错误修复",
        "scope": "依据真实 stderr 定位、最小修改并复跑。",
        "diagnosis": "teacher",
        "sample_type": "repair_then_rerun",
    },
    "completion": {
        "name": "验证与完成",
        "scope": "在已有结果后完成必要验证、全部产物、证据一致的报告和 finish。",
        "diagnosis": "teacher",
        "sample_type": "validated_completion",
    },
}


# Order resolves multiple deterministic findings to one primary routing bucket.
ROOT_CAUSE_ROUTES: tuple[tuple[str, str], ...] = (
    ("protocol.schema_invalid", "protocol"),
    ("debugging.error_misdiagnosis", "debugging"),
    ("debugging.unrecovered_run_failure", "debugging"),
    ("tool.repeated_action_loop", "workflow"),
    ("code.syntax_error", "implementation"),
    ("semantic.understanding", "understanding"),
    ("semantic.strategy", "strategy"),
    ("semantic.implementation", "implementation"),
    ("semantic.workflow", "workflow"),
    ("semantic.debugging", "debugging"),
    ("semantic.completion", "completion"),
    ("artifact.public_validation_failed", "implementation"),
    ("artifact.required_output_missing", "completion"),
    ("evidence.unsupported_success_claim", "completion"),
)


def route_skill_bucket(root_cause_ids: list[str], quality_passed: bool) -> tuple[str, str]:
    """Return the primary bucket and recommended replay sample type."""
    if quality_passed:
        identifiers = set(root_cause_ids)
        for identifier, bucket in ROOT_CAUSE_ROUTES:
            if identifier.startswith("semantic.") and identifier in identifiers:
                return bucket, str(SKILL_BUCKETS[bucket]["sample_type"])
        return "clean_success", "success_replay"
    identifiers = set(root_cause_ids)
    for identifier, bucket in ROOT_CAUSE_ROUTES:
        if identifier in identifiers:
            return bucket, str(SKILL_BUCKETS[bucket]["sample_type"])
    return "other_failure", "targeted_failure_replay"


def skill_bucket_catalog() -> dict[str, dict[str, Any]]:
    return {key: dict(value) for key, value in SKILL_BUCKETS.items()}


def merge_semantic_root_cause(
    root_causes: list[dict[str, Any]],
    semantic_review: dict[str, Any] | None,
    *,
    quality_passed: bool,
) -> list[dict[str, Any]]:
    """Add one candidate semantic root cause without overriding hard evidence."""
    if not semantic_review:
        return root_causes
    diagnosis = semantic_review.get("diagnosis")
    if not isinstance(diagnosis, dict):
        return root_causes
    bucket = str(diagnosis.get("bucket", "none"))
    confidence = float(diagnosis.get("confidence", 0.0))
    minimum_confidence = 0.85 if quality_passed else 0.6
    if bucket == "none" or bucket not in SKILL_BUCKETS or confidence < minimum_confidence:
        return root_causes

    strong_deterministic = {
        "protocol.schema_invalid",
        "debugging.error_misdiagnosis",
        "debugging.unrecovered_run_failure",
        "tool.repeated_action_loop",
        "code.syntax_error",
        "integrity.restricted_reference",
        "evidence.unsupported_success_claim",
    }
    if strong_deterministic.intersection(item.get("id") for item in root_causes):
        return root_causes
    turns = sorted({
        int(turn) for turn in diagnosis.get("evidence_turns", [])
        if isinstance(turn, int) and turn >= 0
    })
    reason = str(diagnosis.get("reason", "")).strip()
    if not reason:
        return root_causes
    candidate = {
        "id": f"semantic.{bucket}",
        "owner": "model",
        "stage": bucket,
        "severity": "high",
        "summary": reason,
        "evidence_turns": turns,
        "details": "按需语义诊断候选；接受训练样本前仍需 Harness 重放验证。",
        "confidence": confidence,
        "remediation": str(SKILL_BUCKETS[bucket]["scope"]),
    }
    return [candidate, *root_causes]
