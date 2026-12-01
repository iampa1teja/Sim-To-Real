"""The job runner: ``python -m s2r_mcp.job_runner <job file>``, started by ``JobStore.start`` in its own session.

It marks the job running, does the work of its kind and backend and records the result:

* generation, backend ``fake``: core generation on the CPU (``s2r_mcp.fake_runs``), no Isaac.
* generation, backend ``sim``: ``docker exec ... scripted_generate`` in the sim container, output into the job log.
* dry_run, backend ``fake``: success-kind expert episodes on the fake env.
* dry_run, backend ``sim``: one ``dry_run`` request to the sim worker over ZMQ (the app stays loaded there).

A SIGTERM (cancel) stops the container-side process too and exits; the cancelling side records the state. Nothing here
imports sim code, teleop, rollout or hardware modules.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from s2r_mcp import container
from s2r_mcp.errors import JOB_ERROR, JobError, SimUnavailable, ToolError
from s2r_mcp.jobs import JobStore


def _select_scene(params: dict[str, Any]) -> None:
    """Point core.scenes at the job's scene folder before any core module is imported."""
    if params.get("scene"):
        os.environ["S2R_SCENE"] = params["scene"]
    if params.get("scene_dir"):
        os.environ["S2R_SCENE_DIR"] = params["scene_dir"]


# ------------------------------------------------------------------------------------------------ generation
def _preflight_container() -> None:
    """The sim container must be running before a docker exec is attempted."""
    try:
        command = [container.docker_bin(), "inspect", "-f", "{{.State.Running}}", container.container_name()]
        proc = subprocess.run(command,
                              capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SimUnavailable(f"cannot run {container.docker_bin()}: {exc}") from None
    if proc.returncode != 0 or proc.stdout.strip() != "true":
        raise SimUnavailable(f"sim container {container.container_name()!r} is not running",
                             {"container": container.container_name()})


def _generation_sim(job: dict[str, Any]) -> dict[str, Any]:
    params = job["params"]
    _preflight_container()
    command = container.generation_command(params["container_config"], params.get("limit_attempts"),
                                           params.get("container_env") or {})
    print(f"[s2r_mcp] running: {' '.join(command)}", flush=True)
    started = time.monotonic()
    proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=subprocess.STDOUT, check=False)
    wall = round(time.monotonic() - started, 2)
    if proc.returncode != 0:
        message = f"scripted_generate exited with code {proc.returncode} (see the job log)"
        if proc.returncode == 137:  # SIGKILL inside the container: almost always its memory limit (OOM kill)
            message += ("; 137 = killed with SIGKILL, usually the container's out-of-memory killer: check the "
                        "container's memory limit (docker inspect -f '{{.HostConfig.Memory}}') and whether the "
                        "sim worker was running beside the generation")
        raise JobError(message, {"returncode": proc.returncode})
    datasets = {}
    for task, root in (params.get("dataset_roots") or {}).items():
        datasets[task] = {"root": root}
    return {"backend": "sim", "returncode": 0, "datasets": datasets, "wall_time_s": wall}


def _generation(job: dict[str, Any]) -> dict[str, Any]:
    params = job["params"]
    if params["backend"] == "sim":
        return _generation_sim(job)
    from s2r_mcp import fake_runs

    return fake_runs.run_fake_generation(params["config_path"], params.get("scene_dir"), params.get("limit_attempts"))


# ------------------------------------------------------------------------------------------------ dry run
def _container_path_or_none(path: str | os.PathLike | None) -> str | None:
    """The container path of a folder under the repository; None when it is elsewhere (the worker keeps its own)."""
    if not path:
        return None
    try:
        return container.to_container_path(path)
    except ToolError:
        return None


def _dry_run_sim(job: dict[str, Any]) -> dict[str, Any]:
    from s2r_mcp import fake_runs
    from s2r_mcp.sim_client import get_sim_client

    params = job["params"]
    client = get_sim_client()
    if client is None:
        raise SimUnavailable("No sim worker is connected: start `s2r sim-worker` in the s2r-sim container and set "
                             "S2R_SIM_WORKER=tcp://<host>:5590")
    video_dir = Path(params["video_dir"])
    video_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(video_dir, 0o777)  # the worker runs as another user in the container
    tasks_dir = os.environ.get("S2R_TASKS_DIR")
    scene_dir = params.get("scene_dir")
    started = time.monotonic()
    reply = client.dry_run(params["task"], params["scene"], episodes=int(params["episodes"]), seed=int(params["seed"]),
                           video=True, video_dir=container.to_container_path(video_dir),
                           tasks_dir=_container_path_or_none(tasks_dir),
                           scenes_root=_container_path_or_none(Path(scene_dir).parent if scene_dir else None))
    outcomes = []
    for item in reply["outcomes"]:
        item = dict(item)
        if item.get("video"):
            item["video"] = str(container.to_host_path(str(item["video"])))
        outcomes.append(item)
    return fake_runs.summarize_outcomes(params["task"], params["scene"], "sim", list(reply.get("stages", [])),
                                        outcomes, float(reply.get("wall_time_s", time.monotonic() - started)))


def _dry_run(job: dict[str, Any]) -> dict[str, Any]:
    params = job["params"]
    if params["backend"] == "sim":
        return _dry_run_sim(job)
    from s2r_mcp import fake_runs

    return fake_runs.run_fake_dry_run(params["task"], params["scene"], params.get("scene_dir"),
                                      int(params["episodes"]), int(params["seed"]))


HANDLERS = {"generation": _generation, "dry_run": _dry_run}


def _on_sigterm(job: dict[str, Any]):
    def handler(signum, frame):  # noqa: ARG001
        try:
            container.stop_job_work(job, grace_s=3.0)
        finally:
            os._exit(128 + signum)

    return handler


def run(job_file: str) -> int:
    path = Path(job_file)
    store = JobStore(path.parent)
    job = json.loads(path.read_text(encoding="utf-8"))
    job_id = job["id"]
    if store.mark_running(job_id, os.getpid()) is None:
        return 0  # cancelled before it began
    signal.signal(signal.SIGTERM, _on_sigterm(job))
    _select_scene(job["params"])
    print(f"[s2r_mcp] job {job_id} ({job['kind']}, backend {job['params'].get('backend')}) started, pid {os.getpid()}",
          flush=True)
    try:
        result = HANDLERS[job["kind"]](job)
    except ToolError as exc:
        print(f"[s2r_mcp] job failed: {exc.code}: {exc.message}", file=sys.stderr, flush=True)
        store.finish(job_id, "failed", error={"code": exc.code, "message": exc.message})
        return 1
    except Exception as exc:  # noqa: BLE001 - every failure becomes a recorded error
        traceback.print_exc()
        store.finish(job_id, "failed", error={"code": JOB_ERROR, "message": f"{type(exc).__name__}: {exc}"})
        return 1
    store.finish(job_id, "succeeded", result=result)
    print(f"[s2r_mcp] job {job_id} succeeded", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m s2r_mcp.job_runner <job file>", file=sys.stderr)
        return 2
    return run(args[0])


if __name__ == "__main__":
    sys.exit(main())
