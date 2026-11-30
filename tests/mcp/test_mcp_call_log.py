"""Every tool call appends exactly one JSONL line with the documented fields."""

from __future__ import annotations

import datetime as dt
import json
import threading
import unittest

from mcp_testkit import McpCase, run_session

from s2r_mcp import call_log
from s2r_mcp.registry import all_tools

FIELDS = {"time", "tool", "inputs", "ok", "result", "error", "duration_ms"}


class CallLogTest(McpCase):
    def test_one_line_per_call_with_fields(self):
        async def body(s):
            await s.ok("create_scene", name="lg", kind="empty_table")
            await s.ok("list_scenes")
            await s.call("get_scene", name="ghost")  # not_found
            await s.call("get_scene", name="x", extra=1)  # schema_error
            await s.call("nope_tool")  # unknown tool

        run_session(body)
        lines = self.log_lines()
        self.assertEqual([r["tool"] for r in lines], ["create_scene", "list_scenes", "get_scene", "get_scene",
                                                      "nope_tool"])
        for record in lines:
            with self.subTest(tool=record["tool"]):
                self.assertEqual(set(record), FIELDS)
                dt.datetime.fromisoformat(record["time"])
                self.assertGreaterEqual(record["duration_ms"], 0.0)
        ok, listed, missing, schema, unknown = lines
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["inputs"], {"name": "lg", "kind": "empty_table"})
        self.assertEqual(ok["result"]["name"], "lg")
        self.assertIsNone(ok["error"])
        self.assertIn("scenes", listed["result"])
        self.assertFalse(missing["ok"])
        self.assertEqual(set(missing["error"]), {"code", "message"})
        self.assertEqual(missing["error"]["code"], "not_found")
        self.assertIsNone(missing["result"])
        self.assertEqual(schema["error"]["code"], "schema_error")
        self.assertEqual(schema["inputs"], {"name": "x", "extra": 1})
        self.assertEqual(unknown["error"]["code"], "not_found")

    def test_each_registered_tool_is_logged(self):
        names = [t.name for t in all_tools()]

        async def body(s):
            for name in names:
                await s.call(name)  # most fail with schema_error; all must still be logged

        run_session(body)
        self.assertEqual([r["tool"] for r in self.log_lines()], names)

    def test_default_dir_is_repo_logs(self):
        import os

        os.environ.pop("S2R_MCP_LOG_DIR")
        self.assertEqual(call_log.log_dir(), call_log.repo_root() / "logs")
        self.assertEqual(call_log.repo_root().name, "Isaac-Sim-to-Real")

    def test_concurrent_appends_stay_whole_lines(self):
        def worker(n):
            for i in range(50):
                call_log.log_call("t", {"n": n, "i": i, "pad": "x" * 2000}, ok=True, result={"a": 1})

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        raw = (self.logs / "mcp_calls.jsonl").read_text().splitlines()
        self.assertEqual(len(raw), 400)
        self.assertEqual(len({(json.loads(r)["inputs"]["n"], json.loads(r)["inputs"]["i"]) for r in raw}), 400)

    def test_summarize(self):
        out = call_log.summarize({"a": [1, 2], "b": "x" * 1000, "c": {"d": 1}, "e": 3})
        self.assertEqual(out["a"], "[2 items]")
        self.assertTrue(out["b"].endswith("..."))
        self.assertEqual(out["c"], "{1 keys}")
        self.assertEqual(out["e"], 3)


if __name__ == "__main__":
    unittest.main()
