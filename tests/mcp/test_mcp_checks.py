"""check_object and check_scene (static part) through the MCP client."""

from __future__ import annotations

import unittest

from mcp_testkit import McpCase, run_session

CUBE = dict(id="cube", kind="primitive", material="pla", shape={"type": "box", "size": [0.03, 0.03, 0.03]})


def by_name(report):
    return {c["name"]: c for c in report["checks"]}


class CheckObjectTest(McpCase):
    def test_good_object_passes_and_settle_is_skipped(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            await s.ok("create_scene", name="t", kind="empty_table")
            return await s.ok("check_object", object_id="cube", scene="t", arm="so101")

        report = run_session(body)
        checks = by_name(report)
        self.assertTrue(report["ok"], report)
        for name in ("spec_valid", "geometry_valid", "collision_valid", "mass_positive", "fits_on_table",
                     "gripper_fit", "usd_file"):
            self.assertEqual(checks[name]["status"], "passed", checks[name])
        self.assertEqual(checks["settle"], {"name": "settle", "status": "skipped",
                                            "reason": "sim worker not connected"})

    def test_zero_size_inline_fails_with_named_reason(self):
        async def body(s):
            return await s.ok("check_object", spec={**CUBE, "id": "flat", "shape": {"type": "box",
                                                                                  "size": [0.03, 0.0, 0.03]}})

        report = run_session(body)
        self.assertFalse(report["ok"])
        failed = [c for c in report["checks"] if c["status"] == "failed"]
        self.assertEqual([c["name"] for c in failed], ["spec_valid"])
        self.assertIn("size", failed[0]["reason"])

    def test_negative_mass_inline_fails(self):
        async def body(s):
            return await s.ok("check_object", spec={**CUBE, "id": "neg", "mass_kg": -0.5})

        report = run_session(body)
        self.assertFalse(report["ok"])
        failed = by_name(report)["spec_valid"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("mass_kg", failed["reason"])

    def test_oversize_for_table_fails_fits_on_table(self):
        big = {**CUBE, "id": "slab", "shape": {"type": "box", "size": [2.0, 0.5, 0.05]}}

        async def body(s):
            await s.ok("create_scene", name="t", kind="empty_table",
                       table={"size_m": [1.2, 0.8]})
            return await s.ok("check_object", spec=big, scene="t")

        report = run_session(body)
        self.assertFalse(report["ok"])
        fit = by_name(report)["fits_on_table"]
        self.assertEqual(fit["status"], "failed")
        self.assertIn("exceeds table", fit["reason"])
        self.assertEqual(by_name(report)["geometry_valid"]["status"], "passed")

    def test_too_wide_for_gripper(self):
        wide = {**CUBE, "id": "wide", "shape": {"type": "box", "size": [0.2, 0.2, 0.05]}}

        async def body(s):
            return await s.ok("check_object", spec=wide, arm="so101")

        grip = by_name(run_session(body))["gripper_fit"]
        self.assertEqual(grip["status"], "failed")
        self.assertIn("exceeds jaw opening", grip["reason"])

    def test_source_rules_and_unknowns(self):
        async def body(s):
            both = await s.call("check_object", object_id="cube", spec=CUBE)
            neither = await s.call("check_object")
            ghost = await s.call("check_object", object_id="ghost")
            no_scene = await s.call("check_object", spec=CUBE, scene="ghost")
            no_arm = await s.call("check_object", spec=CUBE, arm="ghost_arm")
            return both, neither, ghost, no_scene, no_arm

        both, neither, ghost, no_scene, no_arm = run_session(body)
        self.assertEqual(both[1]["error"]["code"], "schema_error")
        self.assertEqual(neither[1]["error"]["code"], "schema_error")
        self.assertEqual(ghost[1]["error"]["code"], "not_found")
        self.assertEqual(no_scene[1]["error"]["code"], "not_found")
        self.assertEqual(no_arm[1]["error"]["code"], "not_found")

    def test_missing_usd_file_fails(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            (self.objects / "cube" / "usd" / "cube.usda").unlink()
            return await s.ok("check_object", object_id="cube")

        report = run_session(body)
        self.assertFalse(report["ok"])
        self.assertEqual(by_name(report)["usd_file"]["status"], "failed")

    def test_fake_sim_worker_settle(self):
        from s2r_mcp import sim_client
        from s2r_mcp.tools import checks

        class Fake:
            def settle_object(self, object_id, *, scene=None, timeout_s=10.0):
                return {"passed": False, "reason": "drifted 3 cm"}

            def settle_scene(self, scene, *, timeout_s=10.0):
                return {"passed": True, "reason": "at rest"}

        original = checks.get_sim_client
        checks.get_sim_client = lambda: Fake()
        self.addCleanup(setattr, checks, "get_sim_client", original)

        async def body(s):
            await s.ok("create_object", **CUBE)
            return await s.ok("check_object", object_id="cube")

        report = run_session(body)
        self.assertEqual(by_name(report)["settle"], {"name": "settle", "status": "failed", "reason": "drifted 3 cm"})
        self.assertFalse(report["ok"])
        self.assertIsNone(sim_client.get_sim_client())


class CheckSceneTest(McpCase):
    def _build(self, s):
        async def go():
            await s.ok("create_scene", name="lab", kind="empty_table", table={"size_m": [0.8, 1.2], "height_m": 0.75})
            await s.ok("place_arm", scene="lab", id="right", position=[-0.3, -0.15])
            await s.ok("place_arm", scene="lab", id="left", mirror_of="right")
            await s.ok("create_object", **CUBE)

        return go()

    def test_good_scene(self):
        async def body(s):
            await self._build(s)
            await s.ok("place_object", scene="lab", object_id="cube", position=[0.0, 0.0])
            return await s.ok("check_scene", scene="lab")

        report = run_session(body)
        checks = by_name(report)
        self.assertTrue(report["ok"], report)
        for name in ("arms_placed", "scene_loads", "object_checks:cube", "on_table:0:cube",
                     "workspace_overlaps_table:left", "workspace_overlaps_table:right"):
            self.assertEqual(checks[name]["status"], "passed", checks[name])
        self.assertEqual(checks["settle"]["status"], "skipped")

    def test_object_off_table_missing_object_and_no_arms(self):
        async def body(s):
            await self._build(s)
            await s.ok("place_object", scene="lab", object_id="cube", position=[0.0, 0.7])
            await s.ok("place_object", scene="lab", object_id="cube", position=[0.0, 0.0, 0.2], name="floating")
            await s.ok("create_object", **{**CUBE, "id": "temp"})
            await s.ok("place_object", scene="lab", object_id="temp", position=[0.0, 0.1])
            await s.ok("delete_object", object_id="temp")
            await s.ok("create_scene", name="empty", kind="empty_table")
            return await s.ok("check_scene", scene="lab"), await s.ok("check_scene", scene="empty")

        report, empty = run_session(body)
        checks = by_name(report)
        self.assertFalse(report["ok"])
        self.assertEqual(checks["on_table:0:cube"]["status"], "failed")
        self.assertIn("sticks out", checks["on_table:0:cube"]["reason"])
        self.assertEqual(checks["object_checks:temp"]["status"], "failed")
        self.assertIn("does not exist", checks["object_checks:temp"]["reason"])
        self.assertEqual(by_name(empty)["arms_placed"]["status"], "failed")
        self.assertFalse(empty["ok"])

    def test_workspace_off_table_fails(self):
        async def body(s):
            await s.ok("create_scene", name="far", kind="empty_table", table={"size_m": [0.4, 0.4]})
            await s.ok("place_arm", scene="far", id="main", position=[3.0, 3.0, 0.75])
            return await s.ok("check_scene", scene="far")

        report = run_session(body)
        ws = by_name(report)["workspace_overlaps_table:main"]
        self.assertEqual(ws["status"], "failed")
        self.assertFalse(report["ok"])

    def test_unknown_scene(self):
        async def body(s):
            return await s.call("check_scene", scene="ghost")

        self.assertEqual(run_session(body)[1]["error"]["code"], "not_found")


if __name__ == "__main__":
    unittest.main()
