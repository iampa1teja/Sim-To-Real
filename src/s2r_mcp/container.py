"""Reaching the s2r-sim container from the host without importing sim code: path mapping and ``docker exec``.

The container mounts this repository at ``/workspace/s2r``. Generation on the sim backend runs the existing console
script (``scripted_generate``) through ``docker exec``. Killing a ``docker exec`` client does not stop the process it
started inside the container, so a cancelled job also runs ``pkill -f <marker>`` there; the marker is the job's own
config path, which appears in the command line of every process of the run.

Environment: ``S2R_SIM_CONTAINER`` (default ``s2r-sim``), ``S2R_DOCKER`` (default ``docker``), ``S2R_SIM_GENERATE_CMD``
(default ``scripted_generate``; ``python -m sim.generate.scripted_generate`` for an image without the console scripts).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from s2r_mcp.call_log import repo_root
from s2r_mcp.errors import ValidationFailed

CONTAINER_ENV = "S2R_SIM_CONTAINER"
DOCKER_ENV = "S2R_DOCKER"
PROGRAM_ENV = "S2R_SIM_GENERATE_CMD"
CONTAINER_REPO = "/workspace/s2r"
ENTRYPOINT = "/usr/local/bin/s2r-entrypoint"
PROGRAM = "scripted_generate"
FORWARDED_ENV = ("S2R_TASKS_DIR", "S2R_ARMS_DIR")


def container_name() -> str:
    return os.environ.get(CONTAINER_ENV, "").strip() or "s2r-sim"


def docker_bin() -> str:
    return os.environ.get(DOCKER_ENV, "").strip() or "docker"


def to_container_path(path: str | os.PathLike) -> str:
    """The path inside the container of a host path under the repository."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(repo_root().resolve())
    except ValueError:
        raise ValidationFailed(f"{path} is outside the repository, which is all the sim container can see "
                               f"({CONTAINER_REPO}); put it under {repo_root()}", {"path": str(path)}) from None
    return f"{CONTAINER_REPO}/{relative.as_posix()}" if relative.parts else CONTAINER_REPO


def to_host_path(path: str) -> Path:
    """The host path of a path under ``/workspace/s2r`` (other paths are returned unchanged)."""
    if path == CONTAINER_REPO or path.startswith(CONTAINER_REPO + "/"):
        return repo_root() / path[len(CONTAINER_REPO):].lstrip("/")
    return Path(path)


def forwarded_env() -> dict[str, str]:
    """S2R_* selection variables set on the host, with their paths mapped into the container."""
    values = {}
    for key in FORWARDED_ENV:
        value = os.environ.get(key, "").strip()
        if value:
            values[key] = to_container_path(value)
    return values


def exec_command(inner: list[str], env: dict[str, str] | None = None) -> list[str]:
    """``docker exec -w /workspace/s2r [-e K=V ...] <container> <inner...>``."""
    command = [docker_bin(), "exec", "-w", CONTAINER_REPO]
    for key, value in sorted((env or {}).items()):
        command += ["-e", f"{key}={value}"]
    return command + [container_name(), *inner]


def generation_command(container_config: str, limit_attempts: int | None, env: dict[str, str]) -> list[str]:
    """The host command that runs ``scripted_generate`` on ``container_config`` inside the container."""
    program = shlex.split(os.environ.get(PROGRAM_ENV, "").strip()) or [PROGRAM]
    inner = [ENTRYPOINT, *program, "--config_path", container_config]
    if limit_attempts:
        inner += ["--limit_attempts", str(int(limit_attempts))]
    return exec_command(inner, env)


def _run(command: list[str], timeout_s: float = 20.0) -> int:
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=timeout_s, check=False).returncode
    except (OSError, subprocess.TimeoutExpired):
        return 255


def container_running(marker: str) -> bool:
    """True while a process whose command line contains ``marker`` runs in the container."""
    return _run(exec_command(["pgrep", "-f", marker])) == 0


def stop_marker(marker: str, grace_s: float = 5.0) -> bool:
    """SIGTERM, then SIGKILL after ``grace_s``, every container process whose command line contains ``marker``.
    Returns True when none is left."""
    if not marker:
        return True
    _run(exec_command(["pkill", "-TERM", "-f", marker]))
    deadline = time.monotonic() + grace_s
    while container_running(marker) and time.monotonic() < deadline:
        time.sleep(0.2)
    if container_running(marker):
        _run(exec_command(["pkill", "-KILL", "-f", marker]))
        time.sleep(0.5)
    return not container_running(marker)


def stop_job_work(job: dict[str, Any], grace_s: float = 5.0) -> bool:
    """Stop the container-side process of a sim-backend generation job (nothing to do for other jobs)."""
    params = job.get("params") or {}
    marker = params.get("container_marker")
    if job.get("kind") != "generation" or params.get("backend") != "sim" or not marker:
        return True
    return stop_marker(str(marker), grace_s)
