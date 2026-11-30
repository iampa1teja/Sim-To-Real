"""Shared helpers for the MCP tests: temp scenes/objects/log dirs and an in-memory client session."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import unittest
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from mcp.shared.memory import create_connected_server_and_client_session

from s2r_mcp.server import S2RServer

REPO = Path(__file__).resolve().parents[2]
ENV_KEYS = ("S2R_SCENES_ROOT", "S2R_OBJECTS_DIR", "S2R_MCP_LOG_DIR", "S2R_MCP_IMPORT_DIRS", "S2R_SIM_WORKER",
            "S2R_SCENE_DIR")


class McpCase(unittest.TestCase):
    """Sets temp S2R_SCENES_ROOT, S2R_OBJECTS_DIR, S2R_MCP_LOG_DIR and S2R_MCP_IMPORT_DIRS for each test."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.scenes = self.tmp / "scenes"
        self.objects = self.tmp / "objects"
        self.logs = self.tmp / "logs"
        self.imports = self.tmp / "imports"
        for folder in (self.scenes, self.objects, self.imports):
            folder.mkdir()
        saved = {key: os.environ.get(key) for key in ENV_KEYS}
        self.addCleanup(self._restore, saved)
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        os.environ.update(S2R_SCENES_ROOT=str(self.scenes), S2R_OBJECTS_DIR=str(self.objects),
                          S2R_MCP_LOG_DIR=str(self.logs), S2R_MCP_IMPORT_DIRS=str(self.imports))

    @staticmethod
    def _restore(saved: dict[str, str | None]) -> None:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def log_lines(self) -> list[dict[str, Any]]:
        path = self.logs / "mcp_calls.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Session:
    """Thin wrapper over a ClientSession: ``await s.call(tool, **args)`` -> (is_error, structured content)."""

    def __init__(self, session) -> None:
        self.raw = session

    async def call(self, tool_name: str, /, **arguments: Any) -> tuple[bool, dict[str, Any]]:
        result = await self.raw.call_tool(tool_name, arguments)
        return bool(result.isError), dict(result.structuredContent or {})

    async def ok(self, tool_name: str, /, **arguments: Any) -> dict[str, Any]:
        is_error, data = await self.call(tool_name, **arguments)
        if is_error:
            raise AssertionError(f"{tool_name} failed: {data}")
        return data


def run_session(body: Callable[[Session], Awaitable[Any]], server: S2RServer | None = None) -> Any:
    """Run ``body`` against an in-memory server/client pair."""

    async def main():
        app = server or S2RServer()
        async with create_connected_server_and_client_session(app._mcp_server) as client:
            return await body(Session(client))

    return asyncio.run(main())


@contextlib.contextmanager
def quiet():
    yield
