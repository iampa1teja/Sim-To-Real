"""R-14: every command named in README.md runs ``--help``.

Commands are read from the fenced code blocks of README.md. A line counts when it starts with ``./s2r``, a console
script from pyproject.toml, or ``python -m <module>`` (an ``PYTHONPATH=...`` or ``uv run ...`` prefix is ignored).
Console scripts run on the host; one that imports Isaac or LeRobot at import time runs in the sim container
instead (``S2R_TEST_SIM_CONTAINER``, default ``s2r-stack-modes-worker-5``) and is skipped when that is not running.
"""
import os
import re
import shlex
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTAINER = os.environ.get("S2R_TEST_SIM_CONTAINER", "s2r-stack-modes-worker-5")
SIM_IMPORTS = ("isaaclab", "isaacsim", "omni", "pxr", "warp", "lerobot")
PREFIX = re.compile(r"^(?:[A-Z_]+=\S+\s+)*(?:uv run (?:--group \S+ )*)?")


def console_scripts():
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    return {name: target.split(":")[0] for name, target in data["project"]["scripts"].items()}


def readme_commands(text=None):
    """Unique (kind, name) pairs: ('s2r', sub | None), ('script', script) or ('module', module)."""
    text = (REPO / "README.md").read_text() if text is None else text
    scripts = console_scripts()
    found = {}
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
        for raw in block.splitlines():
            line = PREFIX.sub("", raw.strip().lstrip("$ ").strip())
            words = shlex.split(line, comments=True) if line else []
            if not words:
                continue
            if words[0] == "./s2r":
                rest = [w for w in words[1:] if w != "--dry-run"]
                found[("s2r", rest[0] if rest and not rest[0].startswith("-") else None)] = raw
            elif words[0] in scripts:
                found[("script", words[0])] = raw
            elif words[:2] == ["python", "-m"] and len(words) > 2:
                found[("module", words[2])] = raw
    return found


def run(argv, **kw):
    env = dict(os.environ, PYTHONPATH="src")
    return subprocess.run(argv, cwd=REPO, env=env, capture_output=True, text=True, timeout=180, **kw)


def help_snippet(module):
    return f"import sys; sys.argv = [{module!r}, '--help']; import runpy; runpy.run_module({module!r}, run_name='__main__')"


class ReadmeCommandsTest(unittest.TestCase):
    def test_readme_has_commands(self):
        found = readme_commands()
        self.assertTrue(any(k[0] == "s2r" for k in found))
        self.assertTrue(any(k[0] == "script" for k in found))
        self.assertIn(("module", "s2r_mcp"), found)

    def test_s2r_subcommands(self):
        from cli.paths import SIM_PROGRAMS
        for (kind, name), raw in sorted(readme_commands().items(), key=str):
            if kind != "s2r":
                continue
            with self.subTest(command=raw):
                if name is None:
                    result = run(["./s2r", "--help"])
                elif name in SIM_PROGRAMS:
                    result = run(["./s2r", "--dry-run", name, "--help"])
                    self.assertIn("docker", result.stdout)
                else:
                    result = run(["./s2r", name, "--help"])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_console_scripts(self):
        scripts = console_scripts()
        for (kind, name), raw in sorted(readme_commands().items(), key=str):
            if kind == "script":
                module = scripts[name]
            elif kind == "module":
                module = name
            else:
                continue
            with self.subTest(command=raw):
                if module == "cli.main":
                    result = run([sys.executable, "-c", help_snippet("cli")])
                else:
                    result = run([sys.executable, "-c", help_snippet(module)])
                if result.returncode != 0 and any(f"No module named '{m}" in result.stderr for m in SIM_IMPORTS):
                    result = self.in_container(module)
                self.assertEqual(result.returncode, 0, result.stderr[-800:])

    def in_container(self, module):
        try:
            up = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as error:
            self.skipTest(f"{module} needs Isaac/LeRobot and docker is unavailable: {error}")
        if CONTAINER not in up.stdout.split():
            self.skipTest(f"{module} needs Isaac/LeRobot and container {CONTAINER} is not running")
        return subprocess.run(
            ["docker", "exec", "-w", "/workspace/s2r", "-e", "PYTHONPATH=/workspace/s2r/src:/workspace/s2r",
             CONTAINER, "/usr/local/bin/s2r-entrypoint", "python", "-c", help_snippet(module)],
            capture_output=True, text=True, timeout=300)


if __name__ == "__main__":
    unittest.main()
