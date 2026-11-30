"""Tool registry: every tool is a ToolDef (name, strict input and output models, function)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base of every tool input and output model: unknown fields are rejected, NaN/inf are not numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[Any], Any]


_TOOLS: dict[str, ToolDef] = {}


def tool(name: str, description: str, input_model: type[BaseModel], output_model: type[BaseModel]):
    """Register ``fn(inputs: input_model) -> output_model | dict`` as tool ``name``."""

    def decorator(fn):
        if name in _TOOLS:
            raise ValueError(f"duplicate tool name {name!r}")
        _TOOLS[name] = ToolDef(name, description, input_model, output_model, fn)
        return fn

    return decorator


def all_tools() -> list[ToolDef]:
    """All registered tools (imports the tool modules on first use), sorted by name."""
    from s2r_mcp.cad import cad_tool  # noqa: F401
    from s2r_mcp.tools import checks, datasets, objects, preview, scenes, tasks  # noqa: F401

    return [_TOOLS[name] for name in sorted(_TOOLS)]
