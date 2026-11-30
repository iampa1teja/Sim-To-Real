"""The FastMCP app. Every tool call goes through ``S2RServer.call_tool``: validate, run, shape, log.

The lowlevel list/call handlers of FastMCP are replaced here so that (a) input and output schemas come from
the strict pydantic models, (b) validation failures and tool errors become structured error results, and
(c) no tool can skip the call log.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, ImageContent, TextContent
from mcp.types import Tool as MCPTool
from pydantic import ValidationError

from s2r_mcp import call_log, resources
from s2r_mcp.errors import InternalError, NotFound, SchemaError, ToolError, ValidationFailed, from_validation_error
from s2r_mcp.registry import ToolDef, all_tools

LOGGER = logging.getLogger("s2r_mcp")
LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
INSTRUCTIONS = ("Build SO-101 sim scenes and objects: create scenes and tables, place arms and cameras, "
                "model objects from primitives, groups, revolves, extrusions or imported meshes, and check them. "
                "Errors come back as {error: {code, message, details}}. No tool reaches a real arm.")

# Tools share process-wide state (env vars, files); run one at a time.
_TOOL_LOCK = threading.Lock()


def _error_result(error: ToolError) -> CallToolResult:
    payload = {"error": error.to_dict()}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload, indent=2))],
                          structuredContent=payload, isError=True)


def _ok_result(payload: dict[str, Any], images: list[bytes] | None = None) -> CallToolResult:
    """The JSON summary as text first, then one PNG image content per image a tool attached."""
    content: list[Any] = [TextContent(type="text", text=json.dumps(payload, indent=2))]
    content += [ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mimeType="image/png")
                for png in images or []]
    return CallToolResult(content=content, structuredContent=payload, isError=False)


def _translate(exc: Exception) -> ToolError:
    """Map an exception raised inside a tool to a ToolError (core errors become validation_failed)."""
    from core.generate.errors import ConfigError

    if isinstance(exc, ToolError):
        return exc
    if isinstance(exc, ValidationError):
        return InternalError("A tool produced an invalid result",
                             {"fields": [".".join(str(p) for p in e["loc"]) for e in exc.errors()]})
    if isinstance(exc, ConfigError):  # includes core SchemaError
        return ValidationFailed(str(exc))
    if isinstance(exc, FileNotFoundError):
        return NotFound(str(exc))
    LOGGER.exception("unexpected error in tool")
    return InternalError(f"Unexpected {type(exc).__name__}", {"hint": "see the server's stderr log"})


def _run_locked(tool: ToolDef, inputs: Any) -> tuple[dict[str, Any], list[bytes]]:
    """Run the tool; returns the JSON payload and the PNG images the output model carries (``png_images``)."""
    with _TOOL_LOCK:
        result = tool.fn(inputs)
    model = result if isinstance(result, tool.output_model) else tool.output_model.model_validate(result)
    return model.model_dump(mode="json"), list(getattr(model, "png_images", None) or [])


class S2RServer(FastMCP):
    """FastMCP with strict model-driven schemas, structured errors and a mandatory call log."""

    def __init__(self, tools: list[ToolDef] | None = None, **settings: Any) -> None:
        super().__init__("s2r", instructions=INSTRUCTIONS, **settings)
        self._s2r_tools: dict[str, ToolDef] = {t.name: t for t in (tools if tools is not None else all_tools())}
        resources.register(self)

    async def read_resource(self, uri: Any):  # type: ignore[override]
        """Read a resource (read-only) and write one call-log line for it (tool name ``resource``)."""
        start = time.perf_counter()
        try:
            contents = await super().read_resource(uri)
        except Exception as exc:
            call_log.log_call("resource", {"uri": str(uri)}, ok=False,
                              error={"code": "resource_error", "message": str(exc)},
                              duration_ms=(time.perf_counter() - start) * 1000.0)
            raise
        call_log.log_call("resource", {"uri": str(uri)}, ok=True, result={"parts": len(list(contents))},
                          duration_ms=(time.perf_counter() - start) * 1000.0)
        return contents

    async def list_tools(self) -> list[MCPTool]:
        return [MCPTool(name=t.name, description=t.description,
                        inputSchema=t.input_model.model_json_schema(),
                        outputSchema=t.output_model.model_json_schema())
                for t in self._s2r_tools.values()]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:  # type: ignore[override]
        start = time.perf_counter()
        raw_inputs = arguments if isinstance(arguments, dict) else {}
        payload: dict[str, Any] | None = None
        images: list[bytes] = []
        error: ToolError | None = None
        tool = self._s2r_tools.get(name)
        try:
            if tool is None:
                raise NotFound(f"Unknown tool {name!r}", {"tools": sorted(self._s2r_tools)})
            try:
                inputs = tool.input_model.model_validate(raw_inputs)
            except ValidationError as exc:
                raise from_validation_error(name, exc) from None
            payload, images = await asyncio.to_thread(_run_locked, tool, inputs)
        except Exception as exc:
            error = _translate(exc)
        duration_ms = (time.perf_counter() - start) * 1000.0
        call_log.log_call(name, raw_inputs, ok=error is None, result=payload,
                          error=error.to_dict() if error else None, duration_ms=duration_ms)
        return _ok_result(payload, images) if error is None and payload is not None else _error_result(
            error or SchemaError("no result"))


def build_server(host: str = LOOPBACK_HOST, port: int = DEFAULT_PORT) -> S2RServer:
    """Build the app. HTTP binds loopback only; any other host is refused."""
    if host != LOOPBACK_HOST:
        raise ValueError(f"HTTP transport binds {LOOPBACK_HOST} only; refusing host {host!r}")
    return S2RServer(host=host, port=port, log_level="WARNING")
