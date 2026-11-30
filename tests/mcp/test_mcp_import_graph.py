"""M-8: s2r_mcp can never reach a real arm. Static import graph plus a runtime sys.modules check."""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
ROOTS = ("core", "sim", "cli", "s2r_mcp")

FORBIDDEN_MODULES = (
    "sim.teleop", "sim.recording", "core.scripts.real_rollout", "core.calibration.calibrate_arm",
    "core.calibration.check_calibration", "core.policy_client",
)
# Statically, real-arm code is what must be unreachable: LeRobot's robot, motor, teleoperator and camera
# packages, serial and servo SDKs, and Isaac. (lerobot.datasets is a file format, named only inside
# container-only dataset helpers; the runtime test below still forbids loading any lerobot module.)
FORBIDDEN_EXTERNAL = ("serial", "lerobot.robots", "lerobot.motors", "lerobot.teleoperators", "lerobot.cameras",
                      "feetech", "dynamixel", "scservo", "scservo_sdk", "dynamixel_sdk", "isaaclab", "isaacsim",
                      "omni", "pxr", "torch")
RUNTIME_FORBIDDEN_EXTRA = ("lerobot",)


def module_file(name: str) -> Path | None:
    """Source file of an in-repo module (package __init__ or module .py), else None."""
    if name.split(".")[0] not in ROOTS:
        return None
    base = SRC.joinpath(*name.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def imports_of(path: Path, module: str) -> set[str]:
    """Every dotted module name the file may import (including `from x import y` candidates x.y)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module or ""
            found.add(target)
            found.update(f"{target}.{alias.name}" for alias in node.names)
    return found


def prefixes(name: str):
    parts = name.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def walk_graph(starts: list[str]) -> tuple[dict[str, set[str]], set[str]]:
    """Transitive in-repo closure: ({module: its imports}, external imports seen)."""
    graph: dict[str, set[str]] = {}
    external: set[str] = set()
    todo = list(starts)
    while todo:
        module = todo.pop()
        if module in graph:
            continue
        path = module_file(module)
        if path is None:
            continue
        found = imports_of(path, module)
        graph[module] = found
        for name in found:
            if name.split(".")[0] in ROOTS:
                for prefix in prefixes(name):
                    if prefix not in graph and module_file(prefix) is not None:
                        todo.append(prefix)
            else:
                external.add(name)
    return graph, external


def all_mcp_modules() -> list[str]:
    out = []
    for path in sorted((SRC / "s2r_mcp").rglob("*.py")):
        rel = path.relative_to(SRC).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        out.append(".".join(parts))
    return out


def violates(name: str) -> str | None:
    for bad in FORBIDDEN_MODULES:
        if name == bad or name.startswith(bad + "."):
            return bad
    if name == "sim" or name.startswith("sim."):
        return "sim.*"
    for bad in FORBIDDEN_EXTERNAL:
        if name == bad or name.startswith(bad + "."):
            return bad
    return None


class StaticImportGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = all_mcp_modules()
        cls.graph, cls.external = walk_graph(cls.modules)

    def test_graph_is_not_trivial(self):
        self.assertIn("s2r_mcp.server", self.modules)
        self.assertIn("s2r_mcp.tools.checks", self.modules)
        self.assertIn("core.scenes.writer", self.graph)
        self.assertIn("core.objects.library", self.graph)
        self.assertGreater(len(self.graph), 20)

    def test_no_forbidden_module_is_reachable(self):
        for module, found in sorted(self.graph.items()):
            for name in sorted(found):
                with self.subTest(module=module, imports=name):
                    self.assertIsNone(violates(name), f"{module} imports {name}")

    def test_no_reachable_module_imports_serial_or_motor_code(self):
        for name in sorted(self.external):
            with self.subTest(external=name):
                self.assertIsNone(violates(name))

    def test_no_sim_module_in_graph(self):
        self.assertEqual([m for m in self.graph if m == "sim" or m.startswith("sim.")], [])

    def test_walker_catches_a_violation(self):
        # Self-test of the walker: a synthetic chain reaching sim.teleop must be flagged.
        self.assertEqual(violates("sim.teleop.lerobot_agent"), "sim.teleop")
        self.assertEqual(violates("lerobot.robots.so101_follower"), "lerobot.robots")
        self.assertEqual(violates("serial.tools"), "serial")
        graph, external = walk_graph(["sim.teleop.lerobot_agent"])
        self.assertTrue(graph, "walker found nothing for a real sim module")
        self.assertTrue(any(violates(name) for found in graph.values() for name in found))

    def test_server_never_imports_cli_or_policy_client(self):
        for forbidden in ("cli", "core.policy_client", "core.scripts.real_rollout"):
            self.assertNotIn(forbidden, self.graph)


class RuntimeImportTest(unittest.TestCase):
    def test_importing_server_leaves_forbidden_modules_out_of_sys_modules(self):
        code = (
            "import sys\n"
            "import s2r_mcp.server, s2r_mcp.__main__\n"
            "from s2r_mcp.registry import all_tools\n"
            "all_tools()\n"
            f"bad = {list(FORBIDDEN_MODULES) + list(FORBIDDEN_EXTERNAL) + list(RUNTIME_FORBIDDEN_EXTRA)!r} + ['sim']\n"
            "hit = sorted(m for m in sys.modules for b in bad if m == b or m.startswith(b + '.'))\n"
            "print('HIT', hit)\n"
            "sys.exit(1 if hit else 0)\n"
        )
        env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("HIT []", proc.stdout)


if __name__ == "__main__":
    unittest.main()
