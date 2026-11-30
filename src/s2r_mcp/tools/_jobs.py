"""Shared by the job tools: the job output model, progress lookup and the repo-relative path rules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import Field

from s2r_mcp.call_log import repo_root
from s2r_mcp.errors import ValidationFailed
from s2r_mcp.jobs import JOB_ID_PATTERN, JobStore
from s2r_mcp.registry import StrictModel

DATASETS_ENV = "S2R_DATASETS"


def datasets_root() -> Path:
    """$S2R_DATASETS, else <repo>/outputs."""
    configured = os.environ.get(DATASETS_ENV, "").strip()
    return Path(configured) if configured else repo_root() / "outputs"


def resolve_path(value: str | os.PathLike) -> Path:
    """An absolute path; a relative one is relative to the repository root (so ``outputs/x`` works)."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo_root() / path).resolve()


def under_datasets(value: str | os.PathLike, what: str = "path") -> Path:
    """``value`` resolved and required to lie under the datasets root."""
    path = resolve_path(value)
    root = datasets_root().resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValidationFailed(f"{what} {str(value)!r} is outside the datasets folder {root} "
                               f"(set S2R_DATASETS to move it)",
                               {"path": str(value), "datasets_root": str(root)}) from None
    return path


def shared_dir(store: JobStore, job_id: str) -> Path:
    """A per-job folder the sim container can see too: the job's own folder when the jobs root is inside the
    repository, else ``<repo>/outputs/jobs/<id>``."""
    folder = store.work_dir(job_id)
    try:
        folder.resolve().relative_to(repo_root().resolve())
        return folder
    except ValueError:
        return repo_root() / "outputs" / "jobs" / job_id


class ErrorOut(StrictModel):
    code: str
    message: str


class JobOut(StrictModel):
    id: str
    kind: str
    state: str
    params: dict[str, Any]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = None
    log_path: str
    result: dict[str, Any] | None = None
    error: ErrorOut | None = None
    progress: dict[str, Any] | None = Field(None, description="meta/generation_progress.json of the run, when present.")


class JobIdIn(StrictModel):
    job_id: str = Field(pattern=JOB_ID_PATTERN, description="Job id returned by the tool that started the job.")


def read_progress_file(root: str | os.PathLike) -> dict[str, Any] | None:
    path = Path(root) / "meta" / "generation_progress.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def job_progress(job: dict[str, Any]) -> dict[str, Any] | None:
    """The progress file of a generation job: of the task still running, else of the last task that has one."""
    roots = (job.get("params") or {}).get("dataset_roots") or {}
    found = [(task, read_progress_file(root)) for task, root in roots.items()]
    found = [(task, state) for task, state in found if state is not None]
    if not found:
        return None
    running = [(task, state) for task, state in found if state.get("status") == "running"]
    return (running or found)[-1][1]


def job_out(job: dict[str, Any]) -> JobOut:
    error = job.get("error")
    return JobOut(id=job["id"], kind=job["kind"], state=job["state"], params=job.get("params") or {},
                  created_at=job["created_at"], started_at=job.get("started_at"), finished_at=job.get("finished_at"),
                  pid=job.get("pid"), log_path=job.get("log_path", ""), result=job.get("result"),
                  error=ErrorOut(code=error["code"], message=error["message"]) if error else None,
                  progress=job_progress(job) if job.get("kind") == "generation" else None)


class StartedOut(StrictModel):
    job_id: str
    kind: str
    state: str
    backend: str
    log_path: str
    dataset_roots: dict[str, str] = Field(default_factory=dict)
