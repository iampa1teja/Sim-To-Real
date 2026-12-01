"""Jobs through the MCP tools: start returns fast, states progress, progress is visible, cancel stops the process
group, a dead runner is failed, logs tail, bad configs queue nothing, and the sim backend (a fake docker) is driven and
cancelled including its container-side process."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
import unittest
from unittest import mock

from mcp_jobs_testkit import ONE_ARM, JobsCase, wait_for
from mcp_testkit import REPO, run_session

from s2r_mcp import jobs
from s2r_mcp.jobs import JOB_ID_PATTERN, JobStore, group_alive, pid_alive

INLINE = {"task": "fx_touch", "scene": "rpd_meeting_room", "quotas": ONE_ARM, "master_seed": 1}


def call(tool, **args):
    async def body(s):
        return await s.call(tool, **args)

    return run_session(body)


def ok(tool, **args):
    is_error, data = call(tool, **args)
    assert not is_error, data
    return data


def long_config(**changes):
    return {**INLINE, "quotas": {"success": 400, "failure": 0, "recovery": 0}, **changes}


class JobLifecycleTest(JobsCase):
    def test_start_returns_within_two_seconds_and_the_job_succeeds(self):
        began = time.perf_counter()
        started = ok("start_generation", config=INLINE, backend="fake")
        elapsed = time.perf_counter() - began
        self.assertLess(elapsed, 2.0, f"start took {elapsed:.2f} s")
        self.assertRegex(started["job_id"], JOB_ID_PATTERN)
        self.assertIn(started["state"], ("queued", "running"))
        job_id = started["job_id"]
        seen = [ok("job_status", job_id=job_id)["state"]]
        while seen[-1] not in ("succeeded", "failed", "cancelled"):
            time.sleep(0.05)
            state = ok("job_status", job_id=job_id)["state"]
            if state != seen[-1]:
                seen.append(state)
            self.assertLess(len(seen), 5)
            self.assertLess(time.perf_counter() - began, 180)
        self.assertEqual(seen[-1], "succeeded", ok("job_status", job_id=job_id))
        self.assertIn("running", seen)
        order = ["queued", "running", "succeeded"]
        self.assertEqual(seen, sorted(seen, key=order.index), seen)
        done = ok("job_status", job_id=job_id)
        self.assertIsNotNone(done["started_at"])
        self.assertIsNotNone(done["finished_at"])
        self.assertIsNone(done["error"])
        dataset = done["result"]["datasets"]["fx_touch"]
        self.assertEqual(dataset["accepted"], ONE_ARM)
        self.assertEqual(done["progress"]["status"], "completed")
        self.assertTrue(os.path.isfile(os.path.join(dataset["root"], "meta", "info.json")))

    def test_a_new_job_is_queued_until_its_runner_marks_it_running(self):
        sleeper = subprocess.Popen(["sleep", "30"], start_new_session=True)
        self.addCleanup(sleeper.kill)
        with mock.patch.object(jobs.subprocess, "Popen", return_value=sleeper):
            job = self.store.start("dry_run", {"backend": "fake"})
        self.assertEqual(job["state"], "queued")
        self.assertEqual(self.store.status(job["id"])["state"], "queued")
        self.assertEqual(job["pgid"], sleeper.pid)
        cancelled, done = self.store.cancel(job["id"], grace_s=3)[0], self.store.status(job["id"])
        self.assertEqual((cancelled["state"], done["state"]), ("cancelled", "cancelled"))
        self.assertFalse(pid_alive(sleeper.pid))

    def test_progress_counts_are_visible_while_running(self):
        job_id = ok("start_generation", config=long_config())["job_id"]
        snapshot = wait_for(lambda: (s := ok("job_status", job_id=job_id)) and s["state"] == "running"
                            and s["progress"] and s["progress"]["accepted"].get("success", 0) >= 1 and s,
                            timeout=120, what="an accepted episode while running")
        progress = snapshot["progress"]
        self.assertEqual(progress["status"], "running")
        self.assertEqual(progress["quotas"]["success"], 400)
        self.assertIn("summary", progress)
        self.assertIn("eta_s", progress)
        self.assertGreaterEqual(progress["episodes_done"], 1)
        ok("cancel_job", job_id=job_id)

    def test_cancel_stops_a_long_run_and_nothing_more_is_written(self):
        job_id = ok("start_generation", config=long_config())["job_id"]
        running = wait_for(lambda: (s := ok("job_status", job_id=job_id)) and s["progress"]
                           and s["progress"]["accepted"].get("success", 0) >= 1 and s, timeout=120, what="progress")
        job = self.store.get(job_id)
        self.assertTrue(group_alive(job["pgid"]))
        progress_file = os.path.join(running["params"]["dataset_roots"]["fx_touch"], "meta", "generation_progress.json")
        began = time.perf_counter()
        cancelled = ok("cancel_job", job_id=job_id)
        self.assertTrue(cancelled["cancelled"])
        self.assertLess(time.perf_counter() - began, 15)
        self.assertEqual(cancelled["job"]["state"], "cancelled")
        self.assertIsNotNone(cancelled["job"]["finished_at"])
        self.assertTrue(self.gone(job), "the runner's process group is still alive")
        before = (os.stat(progress_file).st_mtime_ns, open(progress_file, "rb").read())
        time.sleep(1.5)
        self.assertEqual((os.stat(progress_file).st_mtime_ns, open(progress_file, "rb").read()), before)
        self.assertEqual(ok("job_status", job_id=job_id)["state"], "cancelled")
        again = ok("cancel_job", job_id=job_id)
        self.assertFalse(again["cancelled"])
        self.assertEqual(again["job"]["state"], "cancelled")

    def test_a_dead_runner_shows_as_failed(self):
        job_id = ok("start_generation", config=long_config())["job_id"]
        job = self.wait_state(job_id, ("running",))
        os.kill(job["pid"], signal.SIGKILL)
        failed = wait_for(lambda: (s := ok("job_status", job_id=job_id)) and s["state"] == "failed" and s,
                          timeout=15, what="failed after the runner died")
        self.assertEqual(failed["error"]["code"], "job_error")
        self.assertIn("exited without recording a result", failed["error"]["message"])
        self.assertIsNotNone(failed["finished_at"])

    def test_logs_tail(self):
        job_id = ok("start_generation", config=INLINE)["job_id"]
        self.wait_state(job_id, ("succeeded",))
        logs = ok("job_logs", job_id=job_id, tail=50)
        self.assertEqual(logs["state"], "succeeded")
        self.assertTrue(any(f"job {job_id}" in line and "started" in line for line in logs["lines"]), logs)
        self.assertTrue(logs["lines"][-1].endswith("succeeded"), logs["lines"][-1])
        one = ok("job_logs", job_id=job_id, tail=1)
        self.assertEqual(len(one["lines"]), 1)
        self.assertEqual(one["lines"][0], logs["lines"][-1])
        self.assertTrue(one["truncated"])

    def test_list_jobs_filters_and_orders_newest_first(self):
        first = ok("start_generation", config=INLINE)["job_id"]
        time.sleep(1.1)  # ids carry a one-second timestamp
        second = ok("dry_run_task", task="fx_touch", episodes=1)["job_id"]
        self.wait_state(first, ("succeeded",))
        self.wait_state(second, ("succeeded",))
        listing = ok("list_jobs")
        self.assertEqual([j["id"] for j in listing["jobs"]], [second, first])
        self.assertEqual(listing["total"], 2)
        self.assertEqual([j["id"] for j in ok("list_jobs", kind="generation")["jobs"]], [first])
        self.assertEqual(ok("list_jobs", state="failed")["jobs"], [])
        row = listing["jobs"][1]
        self.assertEqual((row["task"], row["backend"]), ("fx_touch", "fake"))

    def test_unknown_and_malformed_job_ids(self):
        is_error, data = call("job_status", job_id="j20000101T000000-abcd")
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "not_found")
        is_error, data = call("job_status", job_id="../etc/passwd")
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "schema_error")

    def test_a_runner_that_cannot_work_records_a_failure_with_its_reason(self):
        job_id = ok("start_generation", config=INLINE)["job_id"]
        self.wait_state(job_id, ("succeeded",))
        # a job whose config vanished before the runner read it fails with the runner's own message
        broken = self.store.start("generation", {"backend": "fake", "config_path": str(self.tmp / "gone.yaml"),
                                                 "scene": "rpd_meeting_room", "dataset_roots": {}})
        failed = self.wait_state(broken["id"], ("failed",))
        self.assertEqual(failed["error"]["code"], "job_error")
        self.assertIn("gone.yaml", failed["error"]["message"])


class StartValidationTest(JobsCase):
    def _no_job_queued(self, data):
        self.assertTrue(data["error"]["code"] in ("validation_failed", "not_found"), data)
        self.assertEqual(list(self.jobs_dir.glob("j*.json")), [])

    def test_bad_configs_return_validation_failed_and_queue_nothing(self):
        cases = {
            "unknown scene": dict(config={**INLINE, "scene": "nowhere"}),
            "unknown task": dict(config={**INLINE, "task": "no_such_task"}),
            "dst outside datasets": dict(config={**INLINE, "dst_root": str(self.tmp / "elsewhere")}),
            "bad shard": dict(config={**INLINE, "shard": "3/2"}),
            "two-arm task on a one-arm scene": dict(config={**INLINE, "task": "fx2_handover"}),
        }
        for label, args in cases.items():
            with self.subTest(label):
                is_error, data = call("start_generation", **args)
                self.assertTrue(is_error)
                self._no_job_queued(data)
                self.assertEqual(data["error"]["code"], "validation_failed", data)

    def test_a_config_file_is_validated_too(self):
        bad = self.tmp / "bad.yaml"
        bad.write_text("arm: so101\nscene: rpd_meeting_room\ntasks: [fx_touch]\nmaster_seed: 0\n")  # no quotas
        is_error, data = call("start_generation", config_path=str(bad))
        self.assertTrue(is_error)
        self._no_job_queued(data)
        is_error, data = call("start_generation", config_path=str(self.tmp / "missing.yaml"))
        self.assertEqual(data["error"]["code"], "not_found")

    def test_exactly_one_config_source(self):
        is_error, data = call("start_generation")
        self.assertEqual((is_error, data["error"]["code"]), (True, "schema_error"))
        is_error, data = call("start_generation", config=INLINE, config_path="x.yaml")
        self.assertEqual((is_error, data["error"]["code"]), (True, "schema_error"))

    def test_a_config_file_runs_with_a_dst_root_override(self):
        cfg = self.tmp / "ok.yaml"
        cfg.write_text(f"arm: so101\nscene: rpd_meeting_room\ntasks: [fx_touch]\nmaster_seed: 2\n"
                       f"quotas: {{success: 1, failure: 0, recovery: 0}}\ndst_root: {self.tmp / 'nowhere'}\n"
                       f"repo_id: local/{{task}}\ncameras: false\n")
        is_error, data = call("start_generation", config_path=str(cfg))
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "validation_failed")
        started = ok("start_generation", config_path=str(cfg), dst_root=str(self.datasets / "viafile"))
        job = self.wait_state(started["job_id"], ("succeeded",))
        self.assertEqual(job["result"]["datasets"]["fx_touch"]["accepted"]["success"], 1)
        self.assertTrue((self.datasets / "viafile" / "fx_touch" / "meta" / "info.json").is_file())

    def test_limit_attempts_stops_the_run(self):
        started = ok("start_generation", config=long_config(), limit_attempts=2)
        job = self.wait_state(started["job_id"], ("succeeded", "failed"))
        self.assertEqual(job["state"], "succeeded", job)
        self.assertTrue(job["result"]["datasets"]["fx_touch"]["stopped_by_limit"])
        progress = ok("job_status", job_id=started["job_id"])["progress"]
        self.assertEqual(progress["status"], "stopped")
        self.assertEqual(sum(progress["accepted"].values()), 2)


class SimBackendTest(JobsCase):
    """backend sim, driven through a fake docker; the dataset root must lie under the repository."""

    def setUp(self) -> None:
        super().setUp()
        self.docker = self.make_fake_docker()
        scratch = self.repo_scratch()
        os.environ["S2R_DATASETS"] = str(scratch / "datasets")
        # the container sees the repository only: scenes and tasks must live under it too
        shutil.copytree(self.scenes, scratch / "scenes")
        shutil.copytree(self.tasks, scratch / "tasks")
        os.environ.update(S2R_SCENES_ROOT=str(scratch / "scenes"), S2R_TASKS_DIR=str(scratch / "tasks"))

    def start(self, **extra):
        return ok("start_generation", config={**INLINE, "dst_root": None}, backend="sim", **extra)

    def test_the_container_command_and_a_successful_run(self):
        (self.docker / "quick").write_text("1")
        started = self.start(limit_attempts=3)
        job = self.wait_state(started["job_id"], ("succeeded", "failed"))
        self.assertEqual(job["state"], "succeeded", job)
        calls = (self.docker / "calls.log").read_text().splitlines()
        self.assertTrue(calls[0].startswith("inspect -f {{.State.Running}} s2r-fake"), calls)
        inner = (self.docker / "inner.cmd").read_text().split()
        self.assertEqual(inner[:2], ["/usr/local/bin/s2r-entrypoint", "scripted_generate"])
        self.assertEqual(inner[inner.index("--limit_attempts") + 1], "3")
        container_config = inner[inner.index("--config_path") + 1]
        self.assertTrue(container_config.startswith("/workspace/s2r/outputs/jobs/"), container_config)
        exec_line = next(c for c in calls if c.startswith("exec"))
        self.assertIn("-w /workspace/s2r", exec_line)
        self.assertIn("-e S2R_SCENE_DIR=", exec_line)
        self.assertIn("s2r-fake", exec_line)
        host_config = REPO / container_config.removeprefix("/workspace/s2r/")
        self.assertTrue(host_config.is_file(), host_config)
        text = host_config.read_text()
        self.assertIn("scene: rpd_meeting_room", text)
        # the container writes the dataset where the host reads it: dst_root is the container's view of that folder
        self.assertRegex(text, r"dst_root: /workspace/s2r/outputs/_mcp_test/[0-9a-f]{8}/datasets/fx_touch-j")
        self.assertEqual(job["params"]["dataset_roots"]["fx_touch"].replace(str(REPO), "/workspace/s2r"),
                         text.split("dst_root: ")[1].splitlines()[0] + "/fx_touch")

    def test_the_generation_program_can_be_replaced_for_an_image_without_console_scripts(self):
        (self.docker / "quick").write_text("1")
        os.environ["S2R_SIM_GENERATE_CMD"] = "python -m sim.generate.scripted_generate"
        self.addCleanup(os.environ.pop, "S2R_SIM_GENERATE_CMD", None)
        job = self.wait_state(self.start()["job_id"], ("succeeded", "failed"))
        self.assertEqual(job["state"], "succeeded", job)
        inner = (self.docker / "inner.cmd").read_text().split()
        self.assertEqual(inner[:4], ["/usr/local/bin/s2r-entrypoint", "python", "-m", "sim.generate.scripted_generate"])

    def test_cancel_stops_the_container_side_process_too(self):
        started = self.start()
        job_id = started["job_id"]
        pid_file = self.docker / "inner.pid"
        wait_for(pid_file.exists, timeout=60, what="the fake container process")
        inner = int(pid_file.read_text())
        self.assertTrue(pid_alive(inner))
        job = self.store.get(job_id)
        cancelled = ok("cancel_job", job_id=job_id)
        self.assertEqual(cancelled["job"]["state"], "cancelled")
        self.assertTrue(self.gone(job))
        wait_for(lambda: not pid_alive(inner), timeout=10, what="the container-side process to stop")
        stops = (self.docker / "stops.log").read_text()
        self.assertRegex(stops, r"pkill /workspace/s2r/outputs/jobs/j[0-9T]+-[0-9a-f]{4}/config\.yaml")

    def test_a_stopped_container_fails_the_job_with_sim_unavailable(self):
        (self.docker / "running").write_text("false")
        job = self.wait_state(self.start()["job_id"], ("failed",))
        self.assertEqual(job["error"]["code"], "sim_unavailable")
        self.assertIn("s2r-fake", job["error"]["message"])

    def test_a_failing_script_fails_the_job(self):
        wrapper = self.docker / "docker_fail"
        wrapper.write_text(f'#!/bin/sh\nif [ "$1" = "exec" ]; then echo boom >&2; exit 3; fi\nexec {self.docker}/docker "$@"\n')
        wrapper.chmod(0o755)
        os.environ["S2R_DOCKER"] = str(wrapper)
        job = self.wait_state(self.start()["job_id"], ("failed",))
        self.assertEqual(job["error"]["code"], "job_error")
        self.assertIn("code 3", job["error"]["message"])
        self.assertTrue(any("boom" in line for line in self.store.logs(job["id"], 20)[0]))

    def test_a_sigkilled_run_names_the_likely_out_of_memory_cause(self):
        wrapper = self.docker / "docker_oom"
        wrapper.write_text(f'#!/bin/sh\nif [ "$1" = "exec" ]; then exit 137; fi\nexec {self.docker}/docker "$@"\n')
        wrapper.chmod(0o755)
        os.environ["S2R_DOCKER"] = str(wrapper)
        job = self.wait_state(self.start()["job_id"], ("failed",))
        self.assertEqual(job["error"]["code"], "job_error")
        self.assertIn("code 137", job["error"]["message"])
        self.assertIn("out-of-memory", job["error"]["message"])

    def test_a_dataset_outside_the_repo_is_refused_for_the_sim_backend(self):
        os.environ["S2R_DATASETS"] = str(self.datasets)
        self.datasets.mkdir(exist_ok=True)
        is_error, data = call("start_generation", config=INLINE, backend="sim")
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "validation_failed")
        self.assertIn("outside the repository", data["error"]["message"])
        self.assertEqual(list(self.jobs_dir.glob("j*.json")), [])


class StoreUnitTest(JobsCase):
    def test_ids_are_sortable_and_unique(self):
        ids = {self.store.new_id() for _ in range(50)}
        self.assertEqual(len(ids), 50)
        self.assertTrue(all(re.match(JOB_ID_PATTERN, i) for i in ids))

    def test_writes_are_atomic_json_files(self):
        job = self.store.start("dry_run", {"backend": "fake", "task": "fx_touch", "scene": "rpd_meeting_room",
                                           "scene_dir": str(self.scenes / "rpd_meeting_room"), "episodes": 1,
                                           "seed": 0, "video_dir": str(self.tmp / "v")})
        data = json.loads((self.jobs_dir / f"{job['id']}.json").read_text())
        for key in ("id", "kind", "params", "state", "created_at", "started_at", "finished_at", "pid", "pgid",
                    "log_path", "result", "error"):
            self.assertIn(key, data)
        self.assertEqual(data["log_path"], str(self.jobs_dir / f"{job['id']}.log"))
        self.assertEqual(data["pgid"], data["pid"])
        self.wait_state(job["id"], ("succeeded", "failed"))
        self.assertEqual([p.name for p in self.jobs_dir.iterdir() if p.name.endswith(".tmp")], [])


if __name__ == "__main__":
    unittest.main()
