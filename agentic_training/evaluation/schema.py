"""Schemas and stable identifiers for TRACE evaluation output."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator


TRACE_VERSION = "1.3"

DIMENSION_KEYS = (
    "protocol",
    "completion",
    "execution",
    "debugging",
    "tool_use",
    "code_quality",
    "evidence_integrity",
)

DIMENSION_WEIGHTS = {
    "protocol": 0.15,
    "completion": 0.25,
    "execution": 0.15,
    "debugging": 0.15,
    "tool_use": 0.10,
    "code_quality": 0.10,
    "evidence_integrity": 0.10,
}

TRACE_REPORT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "trace_version",
        "trajectory_id",
        "task_id",
        "evaluated_at",
        "gates",
        "scores",
        "evidence",
        "findings",
        "root_causes",
        "failure_chain",
        "replay_signal",
    ],
    "properties": {
        "trace_version": {"const": TRACE_VERSION},
        "trajectory_id": {"type": "string"},
        "task_id": {"type": "string"},
        "evaluated_at": {"type": "string"},
        "gates": {
            "type": "object",
            "required": [
                "protocol_valid",
                "terminal_completed",
                "required_artifacts",
                "public_validation",
                "quality_passed",
                "integrity_clean",
            ],
            "additionalProperties": {"type": "boolean"},
        },
        "scores": {
            "type": "object",
            "required": [*DIMENSION_KEYS, "objective_total"],
            "properties": {
                **{key: {"type": "number", "minimum": 0, "maximum": 100} for key in DIMENSION_KEYS},
                "objective_total": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "additionalProperties": False,
        },
        "evidence": {"type": "object"},
        "findings": {"type": "array", "items": {"$ref": "#/$defs/finding"}},
        "root_causes": {"type": "array", "items": {"$ref": "#/$defs/rootCause"}},
        "failure_chain": {"type": "array", "items": {"type": "object"}},
        "semantic_review": {"type": ["object", "null"]},
        "replay_signal": {"$ref": "#/$defs/replaySignal"},
    },
    "additionalProperties": False,
    "$defs": {
        "finding": {
            "type": "object",
            "required": ["id", "owner", "stage", "severity", "summary", "evidence_turns"],
            "properties": {
                "id": {"type": "string"},
                "owner": {"enum": ["model", "runtime", "task", "infrastructure", "unknown"]},
                "stage": {"type": "string"},
                "severity": {"enum": ["critical", "high", "medium", "low", "info"]},
                "summary": {"type": "string"},
                "evidence_turns": {"type": "array", "items": {"type": "integer"}},
                "details": {"type": "string"},
            },
            "additionalProperties": False,
        },
        "rootCause": {
            "type": "object",
            "required": [
                "id", "owner", "stage", "severity", "summary", "evidence_turns",
                "confidence", "remediation",
            ],
            "properties": {
                "id": {"type": "string"},
                "owner": {"enum": ["model", "runtime", "task", "infrastructure", "unknown"]},
                "stage": {"type": "string"},
                "severity": {"enum": ["critical", "high", "medium", "low", "info"]},
                "summary": {"type": "string"},
                "evidence_turns": {"type": "array", "items": {"type": "integer"}},
                "details": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "remediation": {"type": "string"},
            },
            "additionalProperties": False,
        },
        "replaySignal": {
            "type": "object",
            "required": [
                "eligible",
                "bucket",
                "priority",
                "sample_type",
            ],
            "properties": {
                "eligible": {"type": "boolean"},
                "bucket": {"type": "string"},
                "priority": {"enum": ["exclude", "pending", "low", "medium", "high"]},
                "sample_type": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
}

SEMANTIC_REVIEW_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["dimensions", "diagnosis", "findings", "root_cause_adjustments", "summary"],
    "properties": {
        "dimensions": {
            "type": "object",
            "required": [
                "problem_understanding",
                "strategy_quality",
                "error_diagnosis",
                "constraint_reasoning",
                "evidence_integrity",
            ],
            "properties": {
                key: {
                    "type": "object",
                    "required": ["score", "reason"],
                    "properties": {
                        "score": {"type": "number", "minimum": 0, "maximum": 5},
                        "reason": {"type": "string"},
                    },
                    "additionalProperties": False,
                }
                for key in (
                    "problem_understanding",
                    "strategy_quality",
                    "error_diagnosis",
                    "constraint_reasoning",
                    "evidence_integrity",
                )
            },
            "additionalProperties": False,
        },
        "diagnosis": {
            "type": "object",
            "required": ["bucket", "confidence", "evidence_turns", "reason"],
            "properties": {
                "bucket": {
                    "enum": [
                        "none",
                        "understanding",
                        "strategy",
                        "implementation",
                        "workflow",
                        "debugging",
                        "completion",
                    ]
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "evidence_turns": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "maxItems": 8,
                },
                "reason": {"type": "string"},
            },
            "additionalProperties": False,
        },
        "findings": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "root_cause_adjustments": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "summary": {"type": "string"},
    },
    "additionalProperties": False,
}


def validate_trace_report(report: dict[str, Any]) -> None:
    errors = sorted(Draft202012Validator(TRACE_REPORT_SCHEMA).iter_errors(report), key=lambda e: list(e.path))
    if errors:
        details = "; ".join(
            f"{'.'.join(map(str, error.path)) or '<root>'}: {error.message}"
            for error in errors[:10]
        )
        raise ValueError(f"TRACE report schema validation failed: {details}")


def validate_semantic_review(review: dict[str, Any]) -> None:
    errors = sorted(Draft202012Validator(SEMANTIC_REVIEW_SCHEMA).iter_errors(review), key=lambda e: list(e.path))
    if errors:
        details = "; ".join(
            f"{'.'.join(map(str, error.path)) or '<root>'}: {error.message}"
            for error in errors[:10]
        )
        raise ValueError(f"semantic review schema validation failed: {details}")
