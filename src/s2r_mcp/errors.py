"""Structured tool errors: a ToolError hierarchy with stable codes, shaped into a result (never a traceback)."""

from __future__ import annotations

from typing import Any

SCHEMA_ERROR = "schema_error"
NOT_FOUND = "not_found"
ALREADY_EXISTS = "already_exists"
VALIDATION_FAILED = "validation_failed"
CHECK_FAILED = "check_failed"
SIM_UNAVAILABLE = "sim_unavailable"
JOB_ERROR = "job_error"
INTERNAL_ERROR = "internal_error"

ERROR_CODES = (SCHEMA_ERROR, NOT_FOUND, ALREADY_EXISTS, VALIDATION_FAILED, CHECK_FAILED, SIM_UNAVAILABLE,
               JOB_ERROR, INTERNAL_ERROR)


class ToolError(Exception):
    """Base class. ``code`` is stable and machine-readable; ``details`` is JSON-safe extra context."""

    code = INTERNAL_ERROR

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class SchemaError(ToolError):
    code = SCHEMA_ERROR


class NotFound(ToolError):
    code = NOT_FOUND


class AlreadyExists(ToolError):
    code = ALREADY_EXISTS


class ValidationFailed(ToolError):
    code = VALIDATION_FAILED


class CheckFailed(ToolError):
    code = CHECK_FAILED


class SimUnavailable(ToolError):
    code = SIM_UNAVAILABLE


class JobError(ToolError):
    code = JOB_ERROR


class InternalError(ToolError):
    code = INTERNAL_ERROR


def from_validation_error(tool: str, exc) -> SchemaError:
    """Turn a pydantic ValidationError into a SchemaError naming each offending field path."""
    items = []
    for err in exc.errors(include_url=False, include_context=False, include_input=False):
        path = ".".join(str(part) for part in err["loc"]) or "(root)"
        items.append({"path": path, "message": err["msg"], "type": err["type"]})
    fields = ", ".join(item["path"] for item in items)
    first = items[0] if items else {"path": "(root)", "message": "invalid"}
    message = f"Invalid input for {tool}: field '{first['path']}': {first['message']}"
    if len(items) > 1:
        message += f" (invalid fields: {fields})"
    return SchemaError(message, {"errors": items})
