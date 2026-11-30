"""The real server process: stdio and Streamable HTTP clients list the tools; non-loopback hosts are refused."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from s2r_mcp.registry import all_tools
from s2r_mcp.server import build_server

REPO = Path(__file__).resolve().parents[2]
EXPECTED = sorted(t.name for t in all_tools())


def server_env(log_dir: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("S2R_")}
    env.update(PYTHONPATH=str(REPO / "src"), S2R_MCP_LOG_DIR=log_dir)
    return env


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class StdioServerTest(unittest.TestCase):
    def test_client_lists_tools_and_gets_structured_errors(self):
        with tempfile.TemporaryDirectory() as logs:
            params = StdioServerParameters(command=sys.executable, args=["-m", "s2r_mcp"], env=server_env(logs),
                                           cwd=str(REPO))

            async def main():
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = (await session.list_tools()).tools
                        bad = await session.call_tool("get_scene", {"name": "x", "bogus": 1})
                        listed = await session.call_tool("list_scenes", {})
                        return tools, bad, listed

            tools, bad, listed = asyncio.run(asyncio.wait_for(main(), 60))
            self.assertEqual(sorted(t.name for t in tools), EXPECTED)
            self.assertTrue(all(t.inputSchema and t.outputSchema for t in tools))
            self.assertTrue(bad.isError)
            self.assertEqual(bad.structuredContent["error"]["code"], "schema_error")
            self.assertNotIn("Traceback", json.dumps(bad.structuredContent))
            self.assertFalse(listed.isError)
            lines = (Path(logs) / "mcp_calls.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(x)["tool"] for x in lines], ["get_scene", "list_scenes"])


class HttpServerTest(unittest.TestCase):
    def test_streamable_http_lists_tools_on_loopback(self):
        port = free_port()
        with tempfile.TemporaryDirectory() as logs:
            proc = subprocess.Popen([sys.executable, "-m", "s2r_mcp", "--transport", "http", "--port", str(port)],
                                    env=server_env(logs), cwd=str(REPO), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            try:
                self._wait_for_port(port, proc)

                async def main():
                    async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            tools = (await session.list_tools()).tools
                            result = await session.call_tool("list_objects", {})
                            return tools, result

                tools, result = asyncio.run(asyncio.wait_for(main(), 60))
                self.assertEqual(sorted(t.name for t in tools), EXPECTED)
                self.assertFalse(result.isError)
                self._assert_bound_to_loopback_only(port)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
                proc.stderr.close()

    @staticmethod
    def _wait_for_port(port: int, proc: subprocess.Popen) -> None:
        deadline = time.time() + 30
        while time.time() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"server exited early: {proc.stderr.read()}")
            with socket.socket() as sock:
                sock.settimeout(0.2)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    return
            time.sleep(0.1)
        raise AssertionError("server did not open its port in 30 s")

    @staticmethod
    def _assert_bound_to_loopback_only(port: int) -> None:
        listeners = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True).stdout.splitlines()
        mine = [line for line in listeners if f":{port} " in line + " "]
        if mine:  # ss may be missing in a minimal image; then the check is skipped
            for line in mine:
                local = line.split()[3]
                assert local.startswith("127.0.0.1:"), local


class HostRefusalTest(unittest.TestCase):
    def test_cli_refuses_non_loopback_host(self):
        for host in ("0.0.0.0", "192.168.1.5", "localhost", "::1", "example.com"):
            with self.subTest(host=host):
                proc = subprocess.run([sys.executable, "-m", "s2r_mcp", "--transport", "http", "--host", host,
                                       "--port", str(free_port())], env=server_env(tempfile.gettempdir()),
                                      cwd=str(REPO), capture_output=True, text=True, timeout=60)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("refusing", proc.stderr)

    def test_build_server_refuses_non_loopback(self):
        for host in ("0.0.0.0", "::", "10.0.0.1"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    build_server(host=host)
        self.assertEqual(build_server().settings.host, "127.0.0.1")

    def test_bad_port_refused(self):
        proc = subprocess.run([sys.executable, "-m", "s2r_mcp", "--transport", "http", "--port", "70000"],
                              env=server_env(tempfile.gettempdir()), cwd=str(REPO), capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(proc.returncode, 2)


class RegistrationTest(unittest.TestCase):
    def test_mcp_json_registers_s2r_over_stdio(self):
        data = json.loads((REPO / ".mcp.json").read_text())
        server = data["mcpServers"]["s2r"]
        self.assertEqual(server["command"], "uv")
        self.assertEqual(server["args"], ["run", "--group", "mcp", "python", "-m", "s2r_mcp"])
        self.assertEqual(server["env"], {"PYTHONPATH": "src"})

    def test_pyproject_entries(self):
        import tomllib

        data = tomllib.loads((REPO / "pyproject.toml").read_text())
        self.assertEqual(data["project"]["scripts"]["s2r-mcp"], "s2r_mcp.__main__:main")
        self.assertIn("mcp", data["dependency-groups"])
        self.assertTrue(any(d.startswith("mcp") for d in data["dependency-groups"]["mcp"]))

    def test_gitignore_has_jobs_and_logs(self):
        lines = (REPO / ".gitignore").read_text().splitlines()
        self.assertIn("jobs/", lines)
        self.assertIn("logs/", lines)


if __name__ == "__main__":
    unittest.main()
