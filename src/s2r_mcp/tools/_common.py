"""Shared constrained types and helpers for the tool modules."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from core.generate.errors import ConfigError
from s2r_mcp.errors import AlreadyExists, NotFound
from s2r_mcp.registry import StrictModel  # noqa: F401  (re-exported for the tool modules)

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
Number = float
Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Vec2or3 = Annotated[list[float], Field(min_length=2, max_length=3)]
Color = Annotated[list[float], Field(min_length=3, max_length=3)]


def scene_table_or_404(name: str) -> dict[str, Any]:
    """Read scene.toml of ``name`` as a dict; ConfigError for unknown scenes becomes not_found."""
    from core.scenes import writer

    try:
        return writer.read_scene_table(name)
    except ConfigError as exc:
        if "Unknown scene" in str(exc):
            raise NotFound(str(exc), {"scene": name}) from None
        raise


def require_new_scene(name: str) -> None:
    from core.scenes import writer

    if (writer.scene_folder(name)).exists():
        raise AlreadyExists(f"Scene {name!r} already exists", {"scene": name})
