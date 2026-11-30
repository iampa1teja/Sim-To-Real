"""M-8 at run time for the job code: after the runner modules, the task and dataset tools have loaded and a fake dry run
and an audit module import have happened, no sim, teleop, rollout, serial/motor, lerobot, torch or Isaac module is
loaded."""

from __future__ import annotations

import subprocess
import sys
import unittest

from mcp_jobs_testkit import JobsCase
from mcp_testkit import REPO
from test_mcp_import_graph import FORBIDDEN_EXTERNAL, FORBIDDEN_MODULES, RUNTIME_FORBIDDEN_EXTRA

CODE = """
import sys
import core.datasets.audit
from s2r_mcp import container, fake_runs, job_runner, jobs
from s2r_mcp.tools import datasets, tasks
from s2r_mcp.registry import all_tools
all_tools()
result = fake_runs.run_fake_dry_run("fx_touch", "rpd_meeting_room", sys.argv[1], 1, 0)
assert result["episodes"] == 1, result
bad = {bad!r} + ["sim"]
hit = sorted(m for m in sys.modules for b in bad if m == b or m.startswith(b + "."))
print("HIT", hit)
sys.exit(1 if hit else 0)
"""


class JobImportSafetyTest(JobsCase):
    def test_running_a_fake_dry_run_loads_no_forbidden_module(self):
        import os

        env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
        code = CODE.format(bad=list(FORBIDDEN_MODULES) + list(FORBIDDEN_EXTERNAL) + list(RUNTIME_FORBIDDEN_EXTRA))
        proc = subprocess.run([sys.executable, "-c", code, str(self.scenes / "rpd_meeting_room")], env=env,
                              capture_output=True, text=True, timeout=300, cwd=REPO)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("HIT []", proc.stdout)


if __name__ == "__main__":
    unittest.main()
