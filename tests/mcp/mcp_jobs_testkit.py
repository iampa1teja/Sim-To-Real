"""Shared setup of the job, task and dataset tool tests: temp scenes, tasks, jobs, datasets and a fake docker.

Scenes: ``fx_two_arm`` (two so101) and ``rpd_meeting_room`` (one so101; only its scene.toml is copied). Tasks live in a
temp ``S2R_TASKS_DIR``: ``fx2_handover`` (two-arm fixture), ``fx_touch`` (the one-arm primitive ``prim_touch_object``
under another name) and deliberately broken variants.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from mcp_testkit import REPO, McpCase

from s2r_mcp.jobs import JobStore, group_alive, pid_alive

FIXTURES = REPO / "tests" / "fixtures"
EXTRA_ENV = ("S2R_TASKS_DIR", "S2R_MCP_JOBS_DIR", "S2R_DATASETS", "S2R_SIM_CONTAINER", "S2R_DOCKER", "S2R_SCENE_DIR",
             "FAKE_DOCKER_DIR", "S2R_ARMS_DIR")
TWO_ARM = {"success": 2, "failure": 1, "recovery": 1}
ONE_ARM = {"success": 2, "failure": 1, "recovery": 1}

FAKE_DOCKER = """#!/bin/sh
# A stand-in for docker: records every call; "exec ... scripted_generate" is a long-running fake container process.
echo "$@" >> "$FAKE_DOCKER_DIR/calls.log"
cmd="$1"
shift
case "$cmd" in
  inspect) cat "$FAKE_DOCKER_DIR/running" 2>/dev/null || echo true; exit 0 ;;
  exec)
    while [ "$1" = "-w" ] || [ "$1" = "-e" ]; do shift; shift; done
    shift  # container name
    case "$1" in
      pkill) marker=""; for a in "$@"; do marker="$a"; done
             if [ -f "$FAKE_DOCKER_DIR/inner.pid" ]; then kill "$(cat "$FAKE_DOCKER_DIR/inner.pid")" 2>/dev/null; fi
             echo "pkill $marker" >> "$FAKE_DOCKER_DIR/stops.log"; exit 0 ;;
      pgrep) if [ -f "$FAKE_DOCKER_DIR/inner.pid" ] && kill -0 "$(cat "$FAKE_DOCKER_DIR/inner.pid")" 2>/dev/null; then exit 0; fi
             exit 1 ;;
      *) echo "$@" > "$FAKE_DOCKER_DIR/inner.cmd"
         if [ -f "$FAKE_DOCKER_DIR/quick" ]; then echo "fake scripted_generate done"; exit 0; fi
         trap 'exit 143' TERM
         setsid sleep 120 &
         echo $! > "$FAKE_DOCKER_DIR/inner.pid"
         wait ;;
    esac ;;
esac
"""


def wait_for(predicate: Callable[[], Any], timeout: float = 120.0, interval: float = 0.1, what: str = "condition") -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:g} s waiting for {what}")


class JobsCase(McpCase):
    """McpCase plus temp jobs, datasets and tasks folders, the two scenes and the task fixtures."""

    def setUp(self) -> None:
        super().setUp()
        saved = {key: os.environ.get(key) for key in EXTRA_ENV}
        self.addCleanup(self._restore, saved)
        for key in EXTRA_ENV:
            os.environ.pop(key, None)
        self.jobs_dir = self.tmp / "jobs"
        self.datasets = self.tmp / "datasets"
        self.tasks = self.tmp / "tasks"
        for folder in (self.jobs_dir, self.datasets, self.tasks):
            folder.mkdir()
        os.environ.update(S2R_MCP_JOBS_DIR=str(self.jobs_dir), S2R_DATASETS=str(self.datasets),
                          S2R_TASKS_DIR=str(self.tasks))
        shutil.copytree(FIXTURES / "scenes" / "fx_two_arm", self.scenes / "fx_two_arm")
        (self.scenes / "rpd_meeting_room").mkdir()
        shutil.copy(REPO / "scenes" / "rpd_meeting_room" / "scene.toml", self.scenes / "rpd_meeting_room" / "scene.toml")
        shutil.copytree(FIXTURES / "tasks" / "two_arm" / "fx2_handover", self.tasks / "fx2_handover")
        self.write_task("fx_touch", (REPO / "tasks" / "prim_touch_object" / "task.toml").read_text(),
                        rename=("prim_touch_object", "fx_touch"))
        self.store = JobStore()
        self.addCleanup(self._stop_jobs)

    # ------------------------------------------------------------------------------------------ helpers
    def write_task(self, name: str, text: str, rename: tuple[str, str] | None = None) -> Path:
        if rename:
            text = text.replace(f'name = "{rename[0]}"', f'name = "{rename[1]}"')
        folder = self.tasks / name
        folder.mkdir(exist_ok=True)
        (folder / "task.toml").write_text(text)
        return folder

    def task_text(self, name: str) -> str:
        return (self.tasks / name / "task.toml").read_text()

    def derive_task(self, base: str, name: str, *replacements: tuple[str, str]) -> Path:
        """Task ``name`` = task ``base`` with each ``(old, new)`` text replacement applied (each must match)."""
        text = self.task_text(base).replace(f'name = "{base}"', f'name = "{name}"')
        for old, new in replacements:
            self.assertIn(old, text, f"fixture edit {old!r} does not match {base}")
            text = text.replace(old, new)
        return self.write_task(name, text)

    def _stop_jobs(self) -> None:
        """Whatever a test left running is killed, so no runner outlives the test."""
        import signal

        for path in self.jobs_dir.glob("j*.json"):
            try:
                job = self.store.get(path.stem)
            except Exception:  # noqa: BLE001
                continue
            self._repo_cleanup = [*getattr(self, "_repo_cleanup", []), REPO / "outputs" / "jobs" / path.stem,
                                  REPO / "outputs" / "dry_runs" / path.stem]
            pgid = job.get("pgid")
            if pgid and pgid > 1 and group_alive(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for folder in getattr(self, "_repo_cleanup", []):
            shutil.rmtree(folder, ignore_errors=True)

    def repo_scratch(self, *parts: str) -> Path:
        """A folder under the repo's outputs/ (gitignored) removed at the end of the test."""
        folder = REPO / "outputs" / "_mcp_test" / uuid.uuid4().hex[:8]
        self._repo_cleanup = [*getattr(self, "_repo_cleanup", []), folder.parent / folder.name]
        folder.mkdir(parents=True, exist_ok=True)
        return folder.joinpath(*parts) if parts else folder

    def wait_state(self, job_id: str, states: tuple[str, ...], timeout: float = 180.0) -> dict[str, Any]:
        return wait_for(lambda: (j := self.store.status(job_id))["state"] in states and j, timeout,
                        what=f"job {job_id} in {states} (now {self.store.status(job_id)['state']})")

    def make_fake_docker(self) -> Path:
        folder = self.tmp / "fake_docker"
        folder.mkdir()
        script = folder / "docker"
        script.write_text(FAKE_DOCKER)
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        os.environ.update(S2R_DOCKER=str(script), FAKE_DOCKER_DIR=str(folder), S2R_SIM_CONTAINER="s2r-fake")
        return folder

    @staticmethod
    def gone(job: dict[str, Any]) -> bool:
        return not group_alive(job.get("pgid")) and not pid_alive(job.get("pid"))
