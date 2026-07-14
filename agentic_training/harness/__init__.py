"""Stable Agent Runtime public API."""

from .client import OpenAICompatibleClient, extract_json_object
from .config import RuntimeConfig, SandboxConfig
from .errors import HarnessError, MemoryStateError, ProtocolError, RecoveryError, SchemaValidationError
from .gates import report_preconditions, required_artifacts_exist
from .memory import trajectory_score
from .runtime import AgentSession
from .schemas import (
    ACTION_SCHEMA,
    OBSERVATION_SCHEMA,
    SUMMARY_SCHEMA,
    REGISTRY,
    validate_action_output,
    validate_observation,
    validate_summary,
)

__all__ = [
    "ACTION_SCHEMA", "OBSERVATION_SCHEMA", "SUMMARY_SCHEMA", "REGISTRY",
    "AgentSession", "HarnessError", "MemoryStateError",
    "OpenAICompatibleClient", "ProtocolError", "RecoveryError", "RuntimeConfig",
    "SandboxConfig", "SchemaValidationError", "extract_json_object",
    "report_preconditions", "required_artifacts_exist", "trajectory_score",
    "validate_action_output", "validate_observation", "validate_summary",
]
