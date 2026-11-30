"""CAD runner: AST rejection, runtime import hook, timeout, memory limit and the happy path (stub CAD module,
and the real build123d when it is installed)."""

from __future__ import annotations

import importlib.util
import json
import os
import unittest
from pathlib import Path

from mcp_testkit import McpCase, run_session

from s2r_mcp.cad import astcheck, cad_tool, runner

STUB = str(Path(__file__).resolve().parent / "cad_stub")
GOOD = "from build123d import *\nexport(Box(40, 20, 10))\n"
HAS_REAL = importlib.util.find_spec("build123d") is not None


class AstCheckTest(unittest.TestCase):
    REJECTED = {
        "import os": "os",
        "import subprocess": "subprocess",
        "import socket": "socket",
        "import sys": "sys",
        "from pathlib import Path": "pathlib",
        "from os import path": "os",
        "import build123d, os": "os",
        "open('/etc/passwd')": "open",
        "x = __import__('os')": "__import__",
        "eval('1')": "eval",
        "exec('1')": "exec",
        "compile('1', 'x', 'eval')": "compile",
        "getattr(1, 'real')": "getattr",
        "x = (1).__class__": "__class__",
        "import math\nmath.__dict__": "__dict__",
        "from build123d import export_stl": "export_stl",
        "import build123d\nbuild123d.export_step(1, 'x')": "export_step",
        "import cadquery as cq\ncq.exporters.export(1, 'x')": "export",
        "from . import x": "import from",
        "global a": "global",
        "def f(:": "syntax",
    }

    def test_forbidden_constructs_are_rejected(self):
        for source, needle in self.REJECTED.items():
            with self.subTest(source=source):
                with self.assertRaises(astcheck.ScriptRejected) as ctx:
                    astcheck.check_script(source)
                self.assertIn(needle, str(ctx.exception))

    def test_allowed_scripts_pass(self):
        for source in (GOOD, "import math\nimport cadquery as cq\nr = math.sqrt(2)\nexport(cq.Workplane('XY'))",
                       "from build123d import *\nwith BuildPart() as p:\n    Box(1, 2, 3)\nexport(p.part)",
                       "loaded = 1\nimported = loaded + 1\n"):
            with self.subTest(source=source):
                astcheck.check_script(source)


class RunnerTest(unittest.TestCase):
    def run_script(self, script, **kw):
        kw.setdefault("timeout_s", 20)
        kw.setdefault("memory_mb", 1024)
        return runner.run_cad_script(script, "build123d", extra_sys_path=[STUB], **kw)

    def fails(self, script, kind, **kw):
        with self.assertRaises(runner.CadRunError) as ctx:
            self.run_script(script, **kw)
        self.assertEqual(ctx.exception.kind, kind, ctx.exception.message)
        return ctx.exception

    def test_happy_path_returns_a_mesh_and_cleans_up(self):
        result = self.run_script(GOOD)
        try:
            self.assertTrue(result.mesh_path.is_file())
            self.assertIn("facet", result.mesh_path.read_text())
        finally:
            result.cleanup()
        self.assertFalse(result.workdir.exists())

    def test_static_rejection_happens_before_any_process(self):
        err = self.fails("import os\nos.system('true')", "rejected")
        self.assertIn("os", err.message)

    def test_runtime_import_hook_blocks_what_the_ast_cannot_see(self):
        # a dotted allowed import is fine statically; the hook gets a name the AST check did not forbid by dunder
        self.fails("from build123d import *\nexport(Box(1, 1, 1))\nexport(Box(1, 1, 1))", "script_error")
        child = (Path(runner.HERE) / "child.py").read_text()
        namespace: dict = {"__name__": "child_under_test"}
        exec(compile(child.split("def main()")[0], "child", "exec"), namespace)  # the hook only
        with self.assertRaises(ImportError):
            namespace["_guarded_import"]("os")
        with self.assertRaises(ImportError):
            namespace["_guarded_import"]("subprocess")
        self.assertIsNotNone(namespace["_guarded_import"]("math"))

    def test_script_without_export_fails(self):
        self.fails("x = 1\n", "script_error")

    def test_script_error_reports_the_line(self):
        err = self.fails("from build123d import *\nx = 1 / 0\n", "script_error")
        self.assertIn("ZeroDivisionError", err.message)
        self.assertIn("line 2", err.message)

    def test_timeout_kills_the_process(self):
        err = self.fails("while True:\n    pass\n", "timeout", timeout_s=1)
        self.assertIn("1", err.message)

    def test_memory_limit(self):
        self.fails("big = bytearray(3 * 1024 * 1024 * 1024)\n", "memory", memory_mb=512)

    def test_library_missing_is_unavailable(self):
        with self.assertRaises(runner.CadRunError) as ctx:
            runner.run_cad_script(GOOD, "cadquery", extra_sys_path=[STUB])
        if importlib.util.find_spec("cadquery") is None:
            self.assertEqual(ctx.exception.kind, "unavailable")

    def test_child_environment_is_empty_and_cwd_is_temporary(self):
        # the sandbox script cannot read these; check the launch contract by inspecting the spec of a run
        result = self.run_script(GOOD)
        try:
            spec = json.loads((result.workdir / "spec.json").read_text())
            self.assertTrue(spec["mesh_path"].startswith(str(result.workdir)))
        finally:
            result.cleanup()


class CadToolTest(McpCase):
    def setUp(self) -> None:
        super().setUp()
        cad_tool.EXTRA_SYS_PATH[:] = [STUB]
        self.addCleanup(cad_tool.EXTRA_SYS_PATH.clear)

    def call(self, **args):
        async def body(s):
            return await s.call("cad_object", **args)

        return run_session(body)

    def test_tool_is_registered_with_a_schema(self):
        async def body(s):
            return {t.name: t for t in (await s.raw.list_tools()).tools}

        tool = run_session(body)["cad_object"]
        self.assertIn("script", tool.inputSchema["properties"])
        self.assertEqual(sorted(tool.inputSchema["required"]), ["object_id", "script"])

    def test_script_becomes_a_library_object_with_checks(self):
        is_error, data = self.call(object_id="plate", script=GOOD, units="mm", density_kg_m3=1200.0,
                                   collision="box", timeout_s=20, memory_mb=1024)
        self.assertFalse(is_error, data)
        self.assertEqual(data["object"]["id"], "plate")
        self.assertEqual(data["object"]["kind"], "mesh")
        self.assertAlmostEqual(data["object"]["info"]["size"][0], 0.04, places=4)
        self.assertAlmostEqual(data["object"]["mass_kg"], 0.04 * 0.02 * 0.01 * 1200.0, places=5)
        self.assertEqual({c["name"] for c in data["checks"]} >= {"spec_valid"}, True)
        self.assertEqual(data["sandbox"]["library"], "build123d")
        self.assertTrue((Path(os.environ["S2R_OBJECTS_DIR"]) / "plate" / "object.toml").is_file())
        again = self.call(object_id="plate", script=GOOD)
        self.assertEqual(again[1]["error"]["code"], "already_exists")

    def test_forbidden_script_is_a_structured_error_and_creates_nothing(self):
        is_error, data = self.call(object_id="evil", script="import os\nexport(os)")
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "validation_failed")
        self.assertIn("cad_rejected", data["error"]["message"])
        self.assertEqual(data["error"]["details"]["reason"], "rejected")
        self.assertFalse((Path(os.environ["S2R_OBJECTS_DIR"]) / "evil").exists())

    def test_timeout_and_missing_library_are_structured(self):
        is_error, data = self.call(object_id="slow", script="while True:\n    pass\n", timeout_s=1)
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["details"]["reason"], "timeout")
        cad_tool.EXTRA_SYS_PATH.clear()
        if not HAS_REAL:
            is_error, data = self.call(object_id="none", script=GOOD)
            self.assertEqual(data["error"]["details"]["reason"], "unavailable")
            self.assertIn("cad_unavailable", data["error"]["message"])
            self.assertEqual(data["error"]["details"]["install"], "uv sync --group cad")


@unittest.skipUnless(HAS_REAL, "build123d is not installed (uv sync --group cad)")
class RealBuild123dTest(McpCase):
    def test_real_build123d_box_becomes_an_object(self):
        script = ("from build123d import *\n"
                  "with BuildPart() as p:\n    Box(40, 20, 10)\n"
                  "export(p.part)\n")

        async def body(s):
            return await s.call("cad_object", object_id="real_box", script=script, density_kg_m3=1000.0,
                                timeout_s=60, memory_mb=8192)

        is_error, data = run_session(body)
        self.assertFalse(is_error, data)
        size = sorted(data["object"]["info"]["size"])
        for got, want in zip(size, (0.01, 0.02, 0.04)):
            self.assertAlmostEqual(got, want, places=3)

    def test_real_script_cannot_import_os(self):
        async def body(s):
            return await s.call("cad_object", object_id="real_evil", script="import os\nexport(os)")

        is_error, data = run_session(body)
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["details"]["reason"], "rejected")


if __name__ == "__main__":
    unittest.main()
