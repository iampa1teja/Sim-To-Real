"""Jobs: long work runs in a child process; one JSON file per job, no database.

``<root>/<id>.json`` holds the job (id, kind, params, state, timestamps, pid/pgid, log_path, result, error) and
``<root>/<id>.log`` its stdout and stderr. ``JobStore.start`` writes the queued file, spawns
``python -m s2r_mcp.job_runner <job file>`` in its own session (so process group id == pid) and returns at once. The
runner marks the job running, does the work and records the result. States: queued -> running -> succeeded | failed |
cancelled. Every file write is atomic (temp file + ``os.replace``); read-modify-write cycles hold an flock.

Standard library only (plus ``s2r_mcp.errors``): the MCP process never imports sim code, and neither does this module.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from s2r_mcp.call_log import repo_root
from s2r_mcp.errors import JOB_ERROR, JobError, NotFound

JOBS_DIR_ENV = "S2R_MCP_JOBS_DIR"
KINDS = ("generation", "dry_run")
STATES = ("queued", "running", "succeeded", "failed", "cancelled")
TERMINAL = ("succeeded", "failed", "cancelled")
JOB_ID_PATTERN = r"^j[0-9]{8}T[0-9]{6}-[0-9a-f]{4}$"
_JOB_ID_RE = re.compile(JOB_ID_PATTERN)
CANCEL_GRACE_S = 5.0
_PROCS: dict[int, subprocess.Popen] = {}  # runners this process started (kept so that finished ones are reaped)


def jobs_root() -> Path:
    """$S2R_MCP_JOBS_DIR, else <repo>/jobs."""
    configured = os.environ.get(JOBS_DIR_ENV)
    return Path(configured) if configured else repo_root() / "jobs"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def pid_alive(pid: int | None) -> bool:
    """True when ``pid`` is a live, non-zombie process (a runner we started is reaped first)."""
    if not pid or pid <= 0:
        return False
    proc = _PROCS.get(pid)
    if proc is not None and proc.poll() is not None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0] != "Z"
    except (OSError, IndexError):
        return True


def group_alive(pgid: int | None) -> bool:
    """True while any process of the group still runs (zombies of runners we started are reaped first)."""
    if not pgid or pgid <= 1:
        return False
    proc = _PROCS.get(pgid)
    if proc is not None:
        proc.poll()
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A group made only of zombies counts as gone.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 2 and int(fields[2]) == pgid and fields[0] != "Z":
            return True
    return False


def valid_job_id(job_id: str) -> bool:
    return bool(_JOB_ID_RE.match(job_id or ""))


class JobStore:
    """The jobs of one folder. Instances are cheap; the state lives in the files."""

    def __init__(self, root: str | os.PathLike | None = None) -> None:
        self.root = Path(root) if root is not None else jobs_root()

    # ------------------------------------------------------------------------------------------ files
    def path(self, job_id: str) -> Path:
        if not valid_job_id(job_id):
            raise NotFound(f"Unknown job {job_id!r}", {"job_id": job_id})
        return self.root / f"{job_id}.json"

    def log_path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.log"

    def work_dir(self, job_id: str) -> Path:
        """A folder for the job's own files (generated config, videos); created on demand."""
        return self.root / job_id

    @contextlib.contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def new_id(self) -> str:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        while True:
            job_id = f"j{stamp}-{secrets.token_hex(2)}"
            if not (self.root / f"{job_id}.json").exists():
                return job_id

    def get(self, job_id: str) -> dict[str, Any]:
        path = self.path(job_id)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise NotFound(f"Unknown job {job_id!r}", {"job_id": job_id}) from None
        except ValueError as exc:
            raise JobError(f"Job file {path.name} is unreadable: {exc}", {"job_id": job_id}) from None

    def update(self, job_id: str, only_from: tuple[str, ...] | None = None, **fields: Any) -> dict[str, Any] | None:
        """Merge ``fields`` into the job under the lock. With ``only_from``, only when the state is one of those
        (returns None otherwise), so a runner can never overwrite ``cancelled``."""
        with self._locked():
            job = self.get(job_id)
            if only_from is not None and job["state"] not in only_from:
                return None
            job.update(fields)
            _atomic_json(self.path(job_id), job)
            return job

    # ------------------------------------------------------------------------------------------ lifecycle
    def start(self, kind: str, params: dict[str, Any], job_id: str | None = None) -> dict[str, Any]:
        """Write the queued job, spawn its runner and return the job at once."""
        if kind not in KINDS:
            raise JobError(f"Unknown job kind {kind!r}", {"kinds": list(KINDS)})
        job_id = job_id or self.new_id()
        log = self.log_path(job_id)
        job = {"id": job_id, "kind": kind, "params": params, "state": "queued", "created_at": now_iso(),
               "started_at": None, "finished_at": None, "pid": None, "pgid": None, "log_path": str(log),
               "result": None, "error": None}
        with self._locked():
            _atomic_json(self.path(job_id), job)
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join([src, *filter(None, [env.get("PYTHONPATH")])])
        env.setdefault("PYTHONUNBUFFERED", "1")
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            with open(log, "ab") as stream:
                proc = subprocess.Popen([sys.executable, "-m", "s2r_mcp.job_runner", str(self.path(job_id))],
                                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                        cwd=str(repo_root()), env=env, start_new_session=True)
        except OSError as exc:
            self.update(job_id, state="failed", finished_at=now_iso(),
                        error={"code": JOB_ERROR, "message": f"cannot start the job runner: {exc}"})
            raise JobError(f"cannot start the job runner: {exc}", {"job_id": job_id}) from None
        _PROCS[proc.pid] = proc
        # The runner may already have written "running"; only add what it does not know.
        updated = self.update(job_id, pid=proc.pid, pgid=proc.pid)
        return updated or job

    def mark_running(self, job_id: str, pid: int) -> dict[str, Any] | None:
        """Called by the runner. None when the job is no longer queued (cancelled before it began)."""
        return self.update(job_id, only_from=("queued",), state="running", started_at=now_iso(), pid=pid,
                           pgid=os.getpgid(0))

    def finish(self, job_id: str, state: str, result: dict[str, Any] | None = None,
               error: dict[str, str] | None = None) -> dict[str, Any] | None:
        """Called by the runner. Does nothing when the job was cancelled in the meantime."""
        if state not in ("succeeded", "failed"):
            raise ValueError("a runner finishes a job as succeeded or failed")
        return self.update(job_id, only_from=("queued", "running"), state=state, finished_at=now_iso(),
                           result=result, error=error)

    def status(self, job_id: str) -> dict[str, Any]:
        """The job; a runner that died without a result turns the job into failed (code job_error)."""
        job = self.get(job_id)
        if job["state"] in ("queued", "running") and job.get("pid") and not pid_alive(job["pid"]):
            time.sleep(0.05)  # the runner may be writing its final state right now
            job = self.get(job_id)
            if job["state"] in ("queued", "running") and not pid_alive(job["pid"]):
                message = f"the job runner (pid {job['pid']}) exited without recording a result"
                done = self.update(job_id, only_from=("queued", "running"), state="failed", finished_at=now_iso(),
                                   error={"code": JOB_ERROR, "message": message})
                job = done or self.get(job_id)
        return job

    def list(self) -> list[dict[str, Any]]:
        """Every job, newest first (the id sorts by creation time)."""
        if not self.root.is_dir():
            return []
        ids = sorted((p.stem for p in self.root.glob("j*.json") if valid_job_id(p.stem)), reverse=True)
        jobs = []
        for job_id in ids:
            try:
                jobs.append(self.status(job_id))
            except (NotFound, JobError):
                continue
        return jobs

    def logs(self, job_id: str, tail_lines: int = 50) -> tuple[list[str], bool]:
        """The last ``tail_lines`` lines of the job's log and whether earlier lines were cut."""
        self.get(job_id)
        path = self.log_path(job_id)
        if not path.is_file():
            return [], False
        limit = 1 << 20
        size = path.stat().st_size
        with open(path, "rb") as stream:
            stream.seek(max(0, size - limit))
            data = stream.read()
        lines = data.decode("utf-8", errors="replace").splitlines()
        cut = size > limit
        if size > limit and lines:
            lines = lines[1:]  # the first line may be partial
        if len(lines) > tail_lines:
            lines, cut = lines[-tail_lines:], True
        return lines, cut

    def cancel(self, job_id: str, grace_s: float = CANCEL_GRACE_S) -> tuple[dict[str, Any], bool]:
        """Cancel a queued or running job: state cancelled first, then SIGTERM to the runner's process group and
        SIGKILL after ``grace_s``; container-side work is stopped too (see ``s2r_mcp.container``). Returns the job and
        whether it was cancelled by this call (False: it had already finished)."""
        job = self.status(job_id)
        if job["state"] in TERMINAL:
            return job, False
        cancelled = self.update(job_id, only_from=("queued", "running"), state="cancelled", finished_at=now_iso(),
                                error=None)
        if cancelled is None:  # finished while we looked
            return self.get(job_id), False
        pgid = job.get("pgid") or job.get("pid")
        own = {os.getpgrp(), os.getpid()}
        if pgid and pgid > 1 and pgid not in own:
            self._signal_group(pgid, signal.SIGTERM)
            deadline = time.monotonic() + grace_s
            while group_alive(pgid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if group_alive(pgid):
                self._signal_group(pgid, signal.SIGKILL)
                deadline = time.monotonic() + 5.0
                while group_alive(pgid) and time.monotonic() < deadline:
                    time.sleep(0.05)
        try:
            from s2r_mcp import container

            container.stop_job_work(job, grace_s=grace_s)
        except Exception as exc:  # noqa: BLE001 - the job is cancelled either way; the log says what failed
            with open(self.log_path(job_id), "ab") as stream:
                stream.write(f"[s2r_mcp] could not stop the container-side process: {exc}\n".encode())
        return self.get(job_id), True

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
