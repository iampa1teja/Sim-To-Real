"""Sim acceptance of the sim worker (M-3, M-4, M-5): runs tests/sim/check_sim_worker.py.

Needs Isaac Sim, so it only runs inside s2r-sim:

    s2r-entrypoint python -m pytest tests/sim/test_sim_worker_isaac.py -m sim -q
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

SCRIPT = Path(__file__).with_name("check_sim_worker.py")
REPO = SCRIPT.parents[2]


@unittest.skipUnless(importlib.util.find_spec("isaaclab"), "Run inside s2r-sim")
class SimWorkerTests(unittest.TestCase):
    def test_worker_end_to_end(self):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, str(SCRIPT)], env=env, text=True, capture_output=True, timeout=3000)
        line = next((ln for ln in reversed(done.stdout.splitlines()) if ln.startswith("SUMMARY ")), None)
        if line is None:
            raise AssertionError(f"no summary (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        summary = json.loads(line[8:])
        failed = {k: v["detail"] for k, v in summary["checks"].items() if not v["ok"]}
        self.assertEqual(failed, {})
