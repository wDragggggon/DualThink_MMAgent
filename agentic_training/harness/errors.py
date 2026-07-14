"""Harness-specific exceptions."""


class HarnessError(RuntimeError):
    """Base class for runtime failures."""


class SchemaValidationError(HarnessError):
    """A public runtime object does not satisfy its JSON Schema."""


class ProtocolError(HarnessError):
    """The requested action is invalid in the current runtime state."""


class SandboxUnavailableError(HarnessError):
    """The configured command sandbox cannot be started safely."""


class RecoveryError(HarnessError):
    """A persisted session cannot be resumed without intervention."""


class MemoryStateError(HarnessError):
    """The model supplied an invalid memory update."""
