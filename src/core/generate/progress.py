"""Readable progress of a generation run: ``<root>/meta/generation_progress.json``, rewritten atomically.

The file is for people and for tools (the MCP server, ``tail``/``jq``). It is not part of the dataset: the audit's
content digest and the upload skip it. ``ProgressReporter.update`` rewrites it at most every ``interval_s`` seconds;
``force=True`` (every accepted episode) and ``finish`` always write.
"""

from datetime import datetime as _datetime, timezone as _timezone
from pathlib import Path as _Path
import json as _json
import os as _os
import time as _time

from core.datasets._audit_record import _atomic_text

PROGRESS_FILE = "generation_progress.json"
STATUSES = ("running", "completed", "failed", "stopped")      # stopped: a deliberate attempt limit


def progress_path(root):
    return _Path(root) / "meta" / PROGRESS_FILE


def read_progress(root):
    return _json.loads(progress_path(root).read_text(encoding="utf-8"))


def _utc(seconds):
    return _datetime.fromtimestamp(seconds, _timezone.utc).isoformat(timespec="seconds")


class ProgressReporter:
    """Writes the progress file. ``clock`` (monotonic seconds) and ``wall`` (epoch seconds) are injectable."""

    def __init__(self, root, *, task, shard, quotas, interval_s=5.0, clock=_time.monotonic, wall=_time.time):
        self.path = progress_path(root)
        self._task, self._shard, self._quotas = task, tuple(shard), {str(k): int(v) for k, v in quotas.items()}
        self._interval, self._clock, self._wall = float(interval_s), clock, wall
        self._started_wall, self._started = wall(), clock()
        self._last_write = None
        self._baseline = None
        self.writes = 0

    def _state(self, status, accepted, rejected, skipped, attempts, current, last_error):
        accepted = {k: int(v) for k, v in accepted.items()}
        done = sum(min(accepted.get(k, 0), q) for k, q in self._quotas.items())
        total = sum(self._quotas.values())
        if self._baseline is None:
            self._baseline = sum(accepted.values())      # episodes already on disk when this session began
        elapsed = self._clock() - self._started
        made = sum(accepted.values()) - self._baseline
        eta = None
        if status == "completed":
            eta = 0.0
        elif made > 0 and elapsed > 0:
            eta = round((total - done) * elapsed / made, 1)
        text = ", ".join(f"{k} {min(accepted.get(k, 0), q)}/{q}" for k, q in self._quotas.items())
        return {"v": 1, "task": self._task, "shard": list(self._shard), "status": status,
                "quotas": dict(self._quotas), "accepted": accepted,
                "rejected": {k: int(v) for k, v in rejected.items()},
                "skipped": {k: int(v) for k, v in skipped.items()},
                "attempts": int(attempts), "current_attempt": current, "episodes_done": done, "episodes_total": total,
                "started_at": _utc(self._started_wall), "updated_at": _utc(self._wall()),
                "elapsed_s": round(elapsed, 1), "eta_s": eta, "last_error": last_error,
                "summary": f"{self._task} shard {self._shard[0]}/{self._shard[1]} {status}: {text}; "
                           f"{int(attempts)} attempts, {done}/{total} episodes"}

    def _write(self, state):
        _atomic_text(self.path, _json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _os.chmod(self.path, 0o644)         # read by people and tools outside the container (mkstemp makes it 0600)
        self._last_write = self._clock()
        self.writes += 1

    def update(self, *, accepted, rejected, skipped, attempts, current=None, last_error=None, force=False):
        """Write when ``force`` or ``interval_s`` has passed since the last write."""
        if not force and self._last_write is not None and self._clock() - self._last_write < self._interval:
            return False
        self._write(self._state("running", accepted, rejected, skipped, attempts, current, last_error))
        return True

    def finish(self, status, *, accepted, rejected, skipped, attempts, current=None, last_error=None):
        if status not in STATUSES[1:]:
            raise ValueError("finish status must be completed, failed or stopped")
        self._write(self._state(status, accepted, rejected, skipped, attempts, current, last_error))
