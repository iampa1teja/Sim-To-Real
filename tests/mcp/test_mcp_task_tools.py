"""M-6: list_tasks, get_task, validate_task (good and deliberately broken fixtures) and dry_run_task, through the
in-memory MCP client. Broken fixtures are derived from the good ones in a temp tasks folder."""

from __future__ import annotations

import os
import unittest

from fake_dry_run_worker import DryRunWorker
from fake_sim_worker import free_endpoint
from mcp_jobs_testkit import JobsCase
from mcp_testkit import REPO, run_session


def call(tool, **args):
    async def body(s):
        return await s.call(tool, **args)

    return run_session(body)


def ok(tool, **args):
    is_error, data = call(tool, **args)
    assert not is_error, data
    return data


def by_name(result):
    return {c["name"]: c for c in result["checks"]}


class ListAndGetTest(JobsCase):
    def test_list_tasks_names_the_fixtures_and_marks_a_broken_one(self):
        self.write_task("fx_broken", '[task]\nname = "fx_broken"\n')
        listing = ok("list_tasks")
        rows = {r["name"]: r for r in listing["tasks"]}
        self.assertEqual(set(rows), {"fx2_handover", "fx_touch", "fx_broken"})
        self.assertEqual(listing["tasks_dir"], str(self.tasks))
        self.assertEqual(rows["fx2_handover"]["arm_roles"], {"giver": "left", "receiver": "right"})
        self.assertEqual(rows["fx2_handover"]["stages"][0], "reach")
        self.assertEqual(rows["fx_touch"]["stages"], ["touched", "withdrawn", "success"])
        self.assertEqual(rows["fx_touch"]["kind"], "data")
        self.assertEqual(rows["fx_broken"]["kind"], "invalid")
        self.assertIn("variants", rows["fx_broken"]["error"])

    def test_get_task_reports_roles_graph_checks_expert_and_objects(self):
        task = ok("get_task", task="fx2_handover")
        self.assertEqual(task["arm_roles"], {"giver": "left", "receiver": "right"})
        self.assertEqual(task["roles"], {"target": "cube"})
        self.assertEqual(list(task["objects"]), ["cube"])
        self.assertEqual(task["objects"]["cube"]["size_m"], [0.02, 0.02, 0.02])
        self.assertEqual(task["points"], {"meeting": [-0.15, -0.2, 0.1]})
        graph = task["stage_graph"]
        self.assertEqual(graph["order"], ["reach", "grasp", "lift", "at_meeting", "receiver_ready", "handover",
                                          "released", "success"])
        nodes = {n["name"]: n for n in graph["nodes"]}
        self.assertEqual(nodes["handover"], {"name": "handover", "arm": "right", "after": ["at_meeting", "receiver_ready"]})
        self.assertEqual(nodes["reach"]["arm"], "left")
        self.assertEqual(graph["sync_points"], ["handover", "released", "success"])
        self.assertEqual(graph["parallel_groups"], [["reach", "grasp", "lift", "at_meeting", "receiver_ready"]])
        self.assertEqual(sorted(graph["arms"]), ["left", "right"])
        self.assertTrue(graph["gated"])
        self.assertIn("handover", task["checks"])
        self.assertEqual(task["checks"]["reach"]["check"], "ee_near")
        steps = task["expert"]["steps"]
        self.assertEqual(len(steps), 14)
        self.assertEqual(steps[2]["skill"], "approach")
        self.assertEqual(task["expert"]["max_steps"], 600)
        self.assertEqual([r["name"] for r in task["failure_rules"]],
                         ["never_reached", "missed_grasp", "failed_handover", "dropped"])

    def test_get_one_arm_task_has_a_chain_graph(self):
        task = ok("get_task", task="fx_touch")
        self.assertEqual(task["stage_graph"]["order"], ["touched", "withdrawn", "success"])
        self.assertFalse(task["stage_graph"]["gated"])
        self.assertEqual(task["arm_roles"], {})

    def test_unknown_task_is_not_found(self):
        for tool in ("get_task", "validate_task", "dry_run_task"):
            with self.subTest(tool=tool):
                is_error, data = call(tool, task="no_such_task")
                self.assertEqual((is_error, data["error"]["code"]), (True, "not_found"))

    def test_the_repo_tasks_all_load_through_the_tools(self):
        os.environ["S2R_TASKS_DIR"] = str(REPO / "tasks")
        rows = ok("list_tasks")["tasks"]
        self.assertGreaterEqual(len(rows), 15)
        self.assertEqual([r["name"] for r in rows if r["kind"] == "invalid"], [])
        self.assertEqual(ok("get_task", task="stack_cubes")["kind"], "modes")
        self.assertEqual(ok("get_task", task="pick_place_cube")["kind"], "python")


class ValidateTaskTest(JobsCase):
    def validate(self, task, **args):
        return ok("validate_task", task=task, **args)

    def test_a_good_two_arm_task_passes_every_check(self):
        result = self.validate("fx2_handover")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["scene"], "fx_two_arm")
        self.assertEqual([c["name"] for c in result["checks"]],
                         ["schema", "stage_graph", "scene", "roles", "expert_program", "reachability"])
        self.assertEqual({c["status"] for c in result["checks"]}, {"passed"})
        self.assertGreaterEqual(result["reachable_fraction"], 0.9)
        self.assertEqual(result["samples"], 50)
        self.assertEqual(result["failing_objects"], {})

    def test_a_good_one_arm_task_passes_on_the_one_arm_scene(self):
        result = self.validate("fx_touch", samples=10)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["scene"], "rpd_meeting_room")
        self.assertEqual(result["samples"], 10)
        self.assertEqual(result["reachable_fraction"], 1.0)

    def test_a_stage_graph_cycle_fails_by_name_and_skips_the_rest(self):
        self.derive_task("fx2_handover", "fx_cycle", ('[task.stage_graph.reach]\narm = "@giver"\nafter = []',
                                                       '[task.stage_graph.reach]\narm = "@giver"\nafter = ["success"]'))
        result = self.validate("fx_cycle")
        checks = by_name(result)
        self.assertFalse(result["ok"])
        self.assertEqual(checks["schema"]["status"], "passed")
        self.assertEqual(checks["stage_graph"]["status"], "failed")
        self.assertIn("cycle", checks["stage_graph"]["reason"])
        self.assertEqual(checks["scene"]["status"], "skipped")
        self.assertEqual(checks["reachability"]["status"], "skipped")

    def test_an_unknown_arm_role_in_the_graph_fails(self):
        self.derive_task("fx2_handover", "fx_role", ('[task.stage_graph.grasp]\narm = "@giver"',
                                                      '[task.stage_graph.grasp]\narm = "@ghost"'))
        checks = by_name(self.validate("fx_role"))
        self.assertEqual(checks["stage_graph"]["status"], "failed")
        self.assertIn("@ghost", checks["stage_graph"]["reason"])

    def test_roles_that_the_scene_cannot_resolve_fail(self):
        self.derive_task("fx2_handover", "fx_noarm", ('giver = "left"', 'giver = "middle"'))
        result = self.validate("fx_noarm", scene="fx_two_arm")
        checks = by_name(result)
        self.assertFalse(result["ok"])
        self.assertEqual(checks["roles"]["status"], "failed")
        self.assertIn("middle", checks["roles"]["reason"])
        self.assertEqual(checks["roles"]["details"]["missing"], ["middle"])
        self.assertEqual(checks["expert_program"]["status"], "skipped")

    def test_a_two_arm_task_on_a_one_arm_scene_fails_roles(self):
        checks = by_name(self.validate("fx2_handover", scene="rpd_meeting_room"))
        self.assertEqual(checks["roles"]["status"], "failed")
        self.assertIn("left", checks["roles"]["reason"])

    def test_no_scene_has_the_needed_arms(self):
        import shutil

        shutil.rmtree(self.scenes / "fx_two_arm")
        checks = by_name(self.validate("fx2_handover"))
        self.assertEqual(checks["scene"]["status"], "failed")
        self.assertIn("No scene has the arm", checks["scene"]["reason"])

    def test_a_broken_expert_program_fails_by_name(self):
        self.derive_task("fx_touch", "fx_skill", ('{ skill = "touch", target = "@target", stage = "touched" }',
                                                  '{ skill = "levitate", target = "@target", stage = "touched" }'))
        checks = by_name(self.validate("fx_skill"))
        self.assertEqual(checks["expert_program"]["status"], "failed")
        self.assertIn("levitate", checks["expert_program"]["reason"])

    def test_an_unreachable_placement_is_reported_with_the_failing_object(self):
        self.derive_task("fx_touch", "fx_far", ("region = { workspace_inset_m = 0.020 }",
                                                "region = { xy_min = [0.9, 0.9], xy_max = [1.0, 1.0] }"))
        result = self.validate("fx_far", samples=20)
        checks = by_name(result)
        self.assertFalse(result["ok"])
        self.assertEqual(checks["reachability"]["status"], "failed")
        self.assertEqual(result["reachable_fraction"], 0.0)
        self.assertEqual(result["failing_objects"], {"cube": 20})
        self.assertIn("cube", checks["reachability"]["reason"])
        self.assertIn("0/20", checks["reachability"]["reason"])
        for name in ("schema", "stage_graph", "scene", "roles", "expert_program"):
            self.assertEqual(checks[name]["status"], "passed", name)

    def test_a_schema_error_is_named_and_everything_else_is_skipped(self):
        self.write_task("fx_schema", '[task]\nname = "fx_schema"\n')
        result = self.validate("fx_schema")
        checks = by_name(result)
        self.assertEqual(checks["schema"]["status"], "failed")
        self.assertIn("variants", checks["schema"]["reason"])
        self.assertEqual({c["status"] for n, c in checks.items() if n != "schema"}, {"skipped"})
        self.assertIsNone(result["scene"])
        self.assertIsNone(result["reachable_fraction"])


class DryRunTaskTest(JobsCase):
    def finish(self, started, timeout=180.0):
        job = self.wait_state(started["job_id"], ("succeeded", "failed"), timeout)
        return job

    def test_fake_backend_reports_the_success_rate_and_outcomes(self):
        started = ok("dry_run_task", task="fx_touch", episodes=3, seed=5)
        self.assertEqual((started["kind"], started["backend"]), ("dry_run", "fake"))
        job = self.finish(started)
        self.assertEqual(job["state"], "succeeded", job)
        result = job["result"]
        self.assertEqual((result["task"], result["scene"], result["backend"]), ("fx_touch", "rpd_meeting_room", "fake"))
        self.assertEqual(result["episodes"], 3)
        self.assertEqual(result["success_rate"], 1.0)
        self.assertEqual(result["successes"], 3)
        self.assertEqual(len(result["outcomes"]), 3)
        self.assertEqual(result["failed_stage_histogram"], {})
        self.assertEqual(result["stages"], ["touched", "withdrawn", "success"])
        first = result["outcomes"][0]
        for key in ("index", "seed", "success", "status", "furthest_stage", "failed_stage", "frames", "video"):
            self.assertIn(key, first)
        self.assertEqual(first["furthest_stage"], "success")
        self.assertGreater(first["frames"], 10)
        self.assertEqual(result["videos"], [])
        again = self.finish(ok("dry_run_task", task="fx_touch", episodes=3, seed=5))
        self.assertEqual([o["seed"] for o in again["result"]["outcomes"]], [o["seed"] for o in result["outcomes"]])

    def test_fake_backend_reports_the_failed_stage_histogram(self):
        self.derive_task("fx_touch", "fx_far", ("region = { workspace_inset_m = 0.020 }",
                                                "region = { xy_min = [0.9, 0.9], xy_max = [1.0, 1.0] }"))
        job = self.finish(ok("dry_run_task", task="fx_far", episodes=3))
        self.assertEqual(job["state"], "succeeded", job)
        result = job["result"]
        self.assertEqual(result["success_rate"], 0.0)
        self.assertEqual(result["failed_stage_histogram"], {"touched": 3})
        self.assertEqual({o["failed_stage"] for o in result["outcomes"]}, {"touched"})

    def test_fake_backend_on_a_two_arm_task(self):
        job = self.finish(ok("dry_run_task", task="fx2_handover", episodes=2))
        self.assertEqual(job["state"], "succeeded", job)
        result = job["result"]
        self.assertEqual(result["scene"], "fx_two_arm")
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["successes"] + sum(result["failed_stage_histogram"].values()), 2)
        self.assertEqual(result["stages"][0], "reach")
        self.assertEqual(sum(result["failed_arm_histogram"].values()), sum(result["failed_stage_histogram"].values()))

    def test_a_task_the_scene_cannot_run_is_refused_before_a_job_is_queued(self):
        is_error, data = call("dry_run_task", task="fx2_handover", scene="rpd_meeting_room")
        self.assertEqual((is_error, data["error"]["code"]), (True, "validation_failed"))
        self.assertEqual(list(self.jobs_dir.glob("j*.json")), [])
        is_error, data = call("dry_run_task", task="fx_touch", episodes=0)
        self.assertEqual((is_error, data["error"]["code"]), (True, "schema_error"))

    def test_sim_backend_goes_through_the_worker_and_returns_the_same_shape(self):
        with DryRunWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            started = ok("dry_run_task", task="fx_touch", episodes=3, backend="sim", seed=7)
            job = self.finish(started)
            self.assertEqual(job["state"], "succeeded", job)
            request = next(c for c in worker.calls if c["op"] == "dry_run")
        result = job["result"]
        self.assertEqual((request["task"], request["scene"], request["episodes"], request["seed"], request["video"]),
                         ("fx_touch", "rpd_meeting_room", 3, 7, True))
        self.assertTrue(request["video_dir"].startswith("/workspace/s2r/outputs/"), request["video_dir"])
        self.assertEqual(result["backend"], "sim")
        self.assertEqual(result["episodes"], 3)
        self.assertEqual(result["successes"], 2)
        self.assertAlmostEqual(result["success_rate"], 0.6667, places=3)
        self.assertEqual(result["failed_stage_histogram"], {"grasp": 1})
        self.assertEqual(result["failed_arm_histogram"], {"left": 1})
        self.assertEqual(len(result["videos"]), 3)
        for path in result["videos"]:
            self.assertTrue(path.startswith(str(REPO / "outputs")), path)  # container paths map to host paths
            self.assertTrue(path.endswith(".mp4"))
        self.assertEqual(result["outcomes"][1]["failed_stage"], "grasp")
        self.assertEqual(result["wall_time_s"], 4.5)

    def test_sim_backend_without_a_worker_fails_with_sim_unavailable(self):
        for endpoint in (None, free_endpoint()):
            with self.subTest(endpoint=endpoint):
                if endpoint:
                    os.environ["S2R_SIM_WORKER"] = endpoint
                job = self.finish(ok("dry_run_task", task="fx_touch", episodes=1, backend="sim"))
                self.assertEqual(job["state"], "failed")
                self.assertEqual(job["error"]["code"], "sim_unavailable")
                self.assertIn("sim worker", job["error"]["message"])

    def test_a_worker_error_fails_the_job_with_its_code(self):
        self.derive_task("fx_touch", "ghost")
        with DryRunWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            job = self.finish(ok("dry_run_task", task="ghost", episodes=1, backend="sim"))
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["error"]["code"], "not_found")


if __name__ == "__main__":
    unittest.main()
