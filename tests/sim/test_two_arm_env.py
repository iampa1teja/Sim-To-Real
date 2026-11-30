"""Sim acceptance of the multi-arm env (R-6, R-7, R-8): runs tests/sim/check_two_arm_env.py scenarios.

Needs Isaac Sim, so it only runs inside s2r-sim:

    s2r-entrypoint python -m pytest tests/sim/test_two_arm_env.py -m sim -q

Each scenario runs in its own process because the scene and task are chosen by environment variables at import
time and one process can start Isaac only once.
"""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.sim

SCRIPT = Path(__file__).with_name("check_two_arm_env.py")
REPO = SCRIPT.parents[2]


def run_scenario(name):
    spec = importlib.util.spec_from_file_location("check_two_arm_env", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = {**os.environ, **module.scenario_environment(name),
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, str(SCRIPT), "--scenario", name], env=env, text=True,
                          capture_output=True, timeout=1800)
    line = next((ln for ln in reversed(done.stdout.splitlines()) if ln.startswith("SUMMARY ")), None)
    if line is None:
        raise AssertionError(f"scenario {name} produced no summary (exit {done.returncode}):\n{done.stdout[-3000:]}\n"
                             f"{done.stderr[-3000:]}")
    return json.loads(line[8:])


def failures(summary):
    return {k: v["detail"] for k, v in summary["checks"].items() if not v["ok"]}


@unittest.skipUnless(importlib.util.find_spec("isaaclab"), "Run inside s2r-sim")
class TwoArmEnvTests(unittest.TestCase):
    def test_two_arm_table_env(self):
        summary = run_scenario("two_arm")
        self.assertEqual(failures(summary), {})

    def test_one_arm_scene_keeps_v4_names(self):
        summary = run_scenario("rpd")
        self.assertEqual(failures(summary), {})


if __name__ == "__main__":
    unittest.main()
