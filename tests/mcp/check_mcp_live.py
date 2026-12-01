"""M-1 live check (host): start the s2r MCP server over stdio and over Streamable HTTP as real subprocesses, list the
tools, send a bad input (expect a schema_error naming the fields, no traceback), refuse a non-loopback host, and read the
call log. Not collected by pytest; run:

    PYTHONPATH=src python tests/mcp/check_mcp_live.py

Exits 1 when any check fails."""
import asyncio, json, os, socket, subprocess, sys, tempfile, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = tempfile.mkdtemp()
ENV = dict(os.environ, PYTHONPATH="src", S2R_MCP_LOG_DIR=LOG)

FAILURES = []


def expect(ok, what):
    print(f"[{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


async def exercise(session, label):
    await session.initialize()
    tools = (await session.list_tools()).tools
    expect(len(tools) >= 30, f"[{label}] {len(tools)} tools listed")
    r = await session.call_tool("create_scene", {"name": "x", "kind": "not_a_kind", "bogus": 1})
    body = json.loads(r.content[0].text)
    paths = sorted(e.get("path") for e in body["error"]["details"].get("errors", []))
    expect(r.isError and body["error"]["code"] == "schema_error" and paths == ["bogus", "kind"],
           f"[{label}] bad input -> {body['error']['code']} naming {paths}")
    expect("Traceback" not in r.content[0].text, f"[{label}] no traceback in the error reply")
    r = await session.call_tool("list_scenes", {})
    expect(not r.isError, f"[{label}] list_scenes works")

async def main():
    params = StdioServerParameters(command=sys.executable, args=["-m", "s2r_mcp"], cwd=REPO, env=ENV)
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await exercise(s, "stdio")
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    proc = subprocess.Popen([sys.executable, "-m", "s2r_mcp", "--transport", "http", "--port", str(port)], cwd=REPO, env=ENV,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", port), 0.2).close(); break
            except OSError: time.sleep(0.1)
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (r, w, _):
            async with ClientSession(r, w) as s:
                await exercise(s, "http")
    finally:
        proc.terminate(); proc.wait(10)
    bad = subprocess.run([sys.executable, "-m", "s2r_mcp", "--transport", "http", "--host", "0.0.0.0"], cwd=REPO, env=ENV,
                         capture_output=True, text=True, timeout=30)
    expect(bad.returncode != 0, f"[http] --host 0.0.0.0 refused (exit {bad.returncode})")
    lines = open(os.path.join(LOG, "mcp_calls.jsonl")).read().splitlines()
    fields = sorted(json.loads(lines[0]))
    expect(len(lines) == 4 and {"time", "tool", "inputs", "ok"} <= set(fields), f"call log: {len(lines)} lines, fields {fields}")

asyncio.run(main())
print("FAILED" if FAILURES else "ALL PASS")
sys.exit(1 if FAILURES else 0)
