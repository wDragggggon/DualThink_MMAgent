"""Single source of truth for public Agent Runtime schemas."""

from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .errors import SchemaValidationError


SCHEMA_ROOT = Path(__file__).resolve().parents[1] / "schemas"


class SchemaRegistry:
    """Load and validate Action, Observation and Summary schemas."""

    def __init__(self, schema_root: Path = SCHEMA_ROOT) -> None:
        self.schema_root = schema_root
        self.schemas = {
            name: json.loads((schema_root / f"{name}.schema.json").read_text(encoding="utf-8"))
            for name in ("action", "observation", "summary")
        }
        self.validators = {
            name: Draft202012Validator(schema)
            for name, schema in self.schemas.items()
        }
        action_schema = self.schemas["action"]
        self.action_command_validator = Draft202012Validator({
            "$schema": action_schema["$schema"],
            "oneOf": copy.deepcopy(action_schema["properties"]["action"]["oneOf"]),
            "$defs": copy.deepcopy(action_schema["$defs"]),
        })

    def validate(self, kind: str, value: Any) -> None:
        if kind not in self.validators:
            raise ValueError(f"unknown schema kind: {kind}")
        errors = sorted(self.validators[kind].iter_errors(value), key=lambda error: list(error.path))
        if errors:
            details = "; ".join(
                f"{'.'.join(map(str, error.path)) or '<root>'}: {error.message}"
                for error in errors[:8]
            )
            raise SchemaValidationError(f"{kind} schema validation failed: {details}")

    def validate_action(self, value: Any) -> None:
        self.validate("action", value)

    def validate_action_command(self, value: Any) -> None:
        errors = sorted(
            self.action_command_validator.iter_errors(value),
            key=lambda error: list(error.path),
        )
        if errors:
            details = "; ".join(
                f"{'.'.join(map(str, error.path)) or '<root>'}: {error.message}"
                for error in errors[:8]
            )
            raise SchemaValidationError(f"action command schema validation failed: {details}")

    def validate_observation(self, value: Any) -> None:
        self.validate("observation", value)

    def validate_summary(self, value: Any) -> None:
        self.validate("summary", value)


REGISTRY = SchemaRegistry()
ACTION_SCHEMA = REGISTRY.schemas["action"]
OBSERVATION_SCHEMA = REGISTRY.schemas["observation"]
SUMMARY_SCHEMA = REGISTRY.schemas["summary"]


def validate_action_output(value: Any) -> None:
    REGISTRY.validate_action(value)


def validate_observation(value: Any) -> None:
    REGISTRY.validate_observation(value)


def validate_summary(value: Any) -> None:
    REGISTRY.validate_summary(value)
