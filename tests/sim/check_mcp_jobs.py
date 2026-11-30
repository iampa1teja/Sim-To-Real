"""Sim check of the MCP job tools (M-6 dry run on the sim backend, M-7 generation on the sim backend, cancel).

Run on the host (needs the mcp dependency group) with the sim worker already running in the container:

    ./s2r sim-worker --port 5591                        # or: docker exec ... s2r-entrypoint sim_worker --port 5591
    PYTHONPATH=src python tests/sim/check_mcp_jobs.py --worker tcp://127.0.0.1:5591 --container s2r-sim

It drives the real MCP tools through an in-memory client: ``dry_run_task`` (fixture task fx2_handover, 2 episodes,
backend sim, videos), ``start_generation`` (backend sim, tiny quotas + limit_attempts) polled to its end, and a second
generation that is cancelled while running (the container side is checked with ``docker top``). Work happens in
outputs/_mcp_check (gitignored): a copy of scenes/two_arm_table with the fixture home joints, its own jobs and datasets
folders. Prints ``SUMMARY {json}``; exit code 0 when the dry run returned outcomes and videos, the generation ended
succeeded or failed with a recorded reason, and the cancelled run left nothing running in the container.
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
FIXTURE_HOME = "Rotation = 0.0\nPitch = -0.5\nElbow = 0.1\nWrist_Pitch = 1.2\nWrist_Roll = 0.0\nJaw = -0.1"
TERMINAL = ("succeeded", "failed", "cancelled")


def scene_copy(root: Path) -> None:
    import re

    text = (REPO / "scenes/two_arm_table/scene.toml").read_text()
    block = re.compile(r"(\[scene\.arms\.home_joints\][^\n]*\n)(?:[A-Za-z_]+ = [^\n]*\n)+")
    folder = root / "scenes" / "two_arm_table"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.toml").write_text(block.sub(lambda m: m.group(1) + FIXTURE_HOME + "\n", text, count=1))


def container_processes(container: str) -> list[str]:
    out = subprocess.run(["docker", "top", container], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if "scripted_generate" in line]


async def main_async(args) -> dict:
    from mcp.shared.memory import create_connected_server_and_client_session

    from s2r_mcp.server import S2RServer

    summary: dict = {}
    async with create_connected_server_and_client_session(S2RServer()._mcp_server) as client:
        async def call(tool, **arguments):
            result = await client.call_tool(tool, arguments)
            return bool(result.isError), dict(result.structuredContent or {})

        async def wait(job_id, timeout):
            end = time.time() + timeout
            while time.time() < end:
                _, job = await call("job_status", job_id=job_id)
                if job["state"] in TERMINAL:
                    return job
                await asyncio.sleep(2)
            raise SystemExit(f"job {job_id} did not finish in {timeout} s")

        # ---- dry run on the sim backend
        began = time.time()
        err, started = await call("dry_run_task", task="fx2_handover", scene="two_arm_table", episodes=2,
                                  backend="sim", seed=0)
        summary["dry_run_start_s"] = round(time.time() - began, 2)
        print("dry_run_task ->", started, flush=True)
        if err:
            summary["dry_run_error"] = started
        else:
            job = await wait(started["job_id"], 900)
            result = job.get("result") or {}
            videos = result.get("videos", [])
            summary["dry_run"] = {"state": job["state"], "error": job.get("error"),
                                  "episodes": result.get("episodes"), "success_rate": result.get("success_rate"),
                                  "failed_stage_histogram": result.get("failed_stage_histogram"),
                                  "failed_arm_histogram": result.get("failed_arm_histogram"),
                                  "outcomes": [{k: o.get(k) for k in ("index", "success", "status", "reason", "failure_mode",
                                                                      "furthest_stage", "failed_stage", "failure_arm",
                                                                      "frames", "error")} for o in result.get("outcomes", [])],
                                  "wall_time_s": result.get("wall_time_s"),
                                  "videos": [{"path": v, "bytes": os.path.getsize(v) if os.path.isfile(v) else None,
                                              "ftyp": Path(v).read_bytes()[4:12] if os.path.isfile(v) else None}
                                             for v in videos]}
            print(json.dumps(summary["dry_run"], indent=1, default=str), flush=True)
        # ---- generation on the sim backend, tiny quotas + limit_attempts
        inline = {"task": "fx2_handover", "scene": "two_arm_table", "quotas": {"success": 2, "failure": 1, "recovery": 1},
                  "master_seed": 0, "cameras": True}
        began = time.time()
        err, started = await call("start_generation", config=inline, backend="sim", limit_attempts=3)
        summary["generation_start_s"] = round(time.time() - began, 2)
        print("start_generation ->", started, flush=True)
        states = []
        if err:
            summary["generation_error"] = started
        else:
            end = time.time() + 1500
            while time.time() < end:
                _, job = await call("job_status", job_id=started["job_id"])
                if not states or states[-1] != job["state"]:
                    states.append(job["state"])
                progress = job.get("progress")
                if progress:
                    print(f"[{job['state']}] {progress['summary']}", flush=True)
                if job["state"] in TERMINAL:
                    break
                await asyncio.sleep(5)
            _, logs = await call("job_logs", job_id=started["job_id"], tail=15)
            summary["generation"] = {"states_seen": states, "final": job["state"], "error": job.get("error"),
                                     "progress": (job.get("progress") or {}).get("summary"),
                                     "result": job.get("result"), "log_tail": logs.get("lines")}
            _, dataset = await call("dataset_summary", root=list(started["dataset_roots"].values())[0])
            summary["dataset_summary"] = dataset
        # ---- cancel a second, long run
        long_inline = {**inline, "quotas": {"success": 50, "failure": 0, "recovery": 0}}
        err, second = await call("start_generation", config=long_inline, backend="sim")
        if not err:
            end = time.time() + 600
            while time.time() < end and not container_processes(args.container):
                await asyncio.sleep(2)
            summary["container_before_cancel"] = container_processes(args.container)
            began = time.time()
            _, cancelled = await call("cancel_job", job_id=second["job_id"])
            summary["cancel_s"] = round(time.time() - began, 2)
            summary["cancel_state"] = cancelled.get("job", {}).get("state")
            await asyncio.sleep(2)
            summary["container_after_cancel"] = container_processes(args.container)
            _, final = await call("job_status", job_id=second["job_id"])
            summary["cancel_final_state"] = final["state"]
        else:
            summary["cancel_error"] = second
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="tcp://127.0.0.1:5591")
    parser.add_argument("--container", default="s2r-sim")
    parser.add_argument("--work", default=str(REPO / "outputs" / "_mcp_check"))
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    work = Path(args.work)
    if work.exists() and not args.keep:
        shutil.rmtree(work)
    scene_copy(work)
    os.environ.update(S2R_SIM_WORKER=args.worker, S2R_SIM_CONTAINER=args.container,
                      S2R_TASKS_DIR=str(REPO / "tests/fixtures/tasks/two_arm"), S2R_SCENES_ROOT=str(work / "scenes"),
                      S2R_DATASETS=str(work / "datasets"), S2R_MCP_JOBS_DIR=str(work / "jobs"),
                      S2R_MCP_LOG_DIR=str(work / "logs"))
    summary = asyncio.run(main_async(args))
    print("SUMMARY", json.dumps(summary, default=str))
    dry = summary.get("dry_run") or {}
    good = (dry.get("state") == "succeeded" and dry.get("outcomes") and dry.get("videos")
            and all(v["bytes"] for v in dry["videos"])
            and (summary.get("generation") or {}).get("final") in ("succeeded", "failed")
            and summary.get("cancel_final_state") == "cancelled" and not summary.get("container_after_cancel"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
