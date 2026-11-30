"""Scene tools through the MCP client: an agent builds a two-arm table scene using only the tools."""

from __future__ import annotations

import unittest

from mcp_testkit import REPO, McpCase, run_session

from core.scenes import writer
from core.scenes.joint_names import scene_joint_names


class TwoArmSceneTest(McpCase):
    def test_agent_builds_two_arm_table(self):
        async def body(s):
            await s.ok("create_scene", name="duo", kind="empty_table", description="two arms")
            await s.ok("set_table", scene="duo", size_m=[0.8, 1.2], height_m=0.75, position=[0.0, 0.0],
                       color=[0.5, 0.5, 0.5])
            right = await s.ok("place_arm", scene="duo", id="right", position=[-0.35, -0.15])
            left = await s.ok("place_arm", scene="duo", id="left", mirror_of="right")
            camera = await s.ok("add_camera", scene="duo", key="side", position=[0.9, 0.0, 1.5],
                                target=[0.0, 0.0, 0.75], intrinsics={"focal_length": 18.0, "width": 320})
            await s.ok("add_camera", scene="duo", key="room_two", position=[0.0, 0.9, 1.5], euler_degrees=[-60, 0, 180])
            moved = await s.ok("move_camera", scene="duo", key="side", position=[1.0, 0.0, 1.6])
            check = await s.ok("check_scene", scene="duo")
            got = await s.ok("get_scene", name="duo")
            listed = await s.ok("list_scenes")
            return right, left, camera, moved, check, got, listed

        right, left, camera, moved, check, got, listed = run_session(body)
        config = writer.load_scene_at(self.scenes / "duo")
        self.assertEqual([a.id for a in config.arms], ["right", "left"])
        usd, lerobot = scene_joint_names(config)
        self.assertEqual(len(usd), 12)
        self.assertEqual(len(set(usd)), 12)
        self.assertEqual(len(set(lerobot)), 12)
        self.assertTrue(all(n.startswith(("left_", "right_")) for n in lerobot))
        self.assertEqual(right["arm"]["position"], [-0.35, -0.15, 0.75])
        self.assertAlmostEqual(left["arm"]["position"][1], 0.15)
        self.assertEqual(config.table["size_m"], [0.8, 1.2])
        self.assertEqual(config.cameras["side"]["position"], [1.0, 0.0, 1.6])
        self.assertEqual(config.cameras["side"]["focal_length"], 18.0)
        self.assertEqual(config.cameras["side"]["width"], 320)
        self.assertIn("euler_degrees", config.cameras["room_two"])
        self.assertIn("room", config.cameras)
        self.assertEqual(camera["camera"]["target"], [0.0, 0.0, 0.75])
        self.assertEqual(moved["camera"]["position"], [1.0, 0.0, 1.6])
        self.assertTrue(check["ok"], check)
        self.assertEqual(len(got["joint_names"]), 12)
        self.assertEqual([x["name"] for x in listed["scenes"]], ["duo"])
        self.assertTrue(listed["scenes"][0]["valid"])

    def test_set_table_height_moves_arms(self):
        async def body(s):
            await s.ok("create_scene", name="hh", kind="empty_table")
            await s.ok("place_arm", scene="hh", id="main", position=[0.0, -0.2])
            return await s.ok("set_table", scene="hh", height_m=0.8)

        out = run_session(body)
        self.assertEqual(out["arms_moved"], ["main"])
        config = writer.load_scene_at(self.scenes / "hh")
        self.assertAlmostEqual(config.arm("main").position[2], 0.8)

    def test_place_arm_again_replaces(self):
        async def body(s):
            await s.ok("create_scene", name="rr", kind="empty_table")
            await s.ok("place_arm", scene="rr", id="main", position=[0.0, -0.2])
            return await s.ok("place_arm", scene="rr", id="main", position=[0.1, -0.2], yaw_deg=45.0)

        out = run_session(body)
        self.assertTrue(out["replaced"])
        self.assertEqual(out["arms"], ["main"])
        self.assertEqual(out["arm"]["yaw_deg"], 45.0)

    def test_remove_arm(self):
        async def body(s):
            await s.ok("create_scene", name="ra", kind="empty_table")
            await s.ok("place_arm", scene="ra", id="right", position=[-0.3, -0.1])
            await s.ok("place_arm", scene="ra", id="left", mirror_of="right")
            blocked = await s.call("remove_arm", scene="ra", id="right")
            gone = await s.ok("remove_arm", scene="ra", id="left")
            missing = await s.call("remove_arm", scene="ra", id="left")
            return blocked, gone, missing

        blocked, gone, missing = run_session(body)
        self.assertEqual(blocked[1]["error"]["code"], "validation_failed")
        self.assertEqual(gone["arms"], ["right"])
        self.assertEqual(missing[1]["error"]["code"], "not_found")


class SceneErrorTest(McpCase):
    def test_invalid_edit_never_lands(self):
        async def body(s):
            await s.ok("create_scene", name="keep", kind="empty_table")
            await s.ok("place_arm", scene="keep", id="main", position=[0.0, -0.2])
            before = (self.scenes / "keep" / "scene.toml").read_text()
            bad_type = await s.call("place_arm", scene="keep", id="x", type="no_such_arm", position=[0, 0])
            bad_mirror = await s.call("place_arm", scene="keep", id="y", mirror_of="ghost")
            bad_joint = await s.call("place_arm", scene="keep", id="z", position=[0, 0], home_joints={"Nope": 1.0})
            return before, bad_type, bad_mirror, bad_joint

        before, bad_type, bad_mirror, bad_joint = run_session(body)
        self.assertEqual(bad_type[1]["error"]["code"], "not_found")
        self.assertEqual(bad_mirror[1]["error"]["code"], "not_found")
        self.assertEqual(bad_joint[1]["error"]["code"], "validation_failed")
        self.assertEqual((self.scenes / "keep" / "scene.toml").read_text(), before)
        self.assertEqual([p.name for p in self.scenes.iterdir()], ["keep"])  # no temp folders left

    def test_writer_rejects_invalid_table_and_leaves_file(self):
        async def body(s):
            await s.ok("create_scene", name="w", kind="empty_table")

        run_session(body)
        path = self.scenes / "w" / "scene.toml"
        before = path.read_text()
        table = writer.read_scene_table("w")
        table["scene"]["arms"] = [{"id": "a", "type": "so101"}]  # no position
        from core.generate.errors import ConfigError

        with self.assertRaises(ConfigError):
            writer.write_scene("w", table)
        self.assertEqual(path.read_text(), before)

    def test_create_existing_is_already_exists(self):
        async def body(s):
            await s.ok("create_scene", name="dup", kind="empty_table")
            return await s.call("create_scene", name="dup", kind="empty_table")

        self.assertEqual(run_session(body)[1]["error"]["code"], "already_exists")

    def test_duplicate_and_unknown_camera(self):
        async def body(s):
            await s.ok("create_scene", name="cc", kind="empty_table")
            dup = await s.call("add_camera", scene="cc", key="room", position=[1, 0, 1], target=[0, 0, 0])
            missing = await s.call("move_camera", scene="cc", key="nope", position=[1, 0, 1])
            both = await s.call("add_camera", scene="cc", key="k", position=[1, 0, 1], target=[0, 0, 0],
                                euler_degrees=[0, 0, 0])
            return dup, missing, both

        dup, missing, both = run_session(body)
        self.assertEqual(dup[1]["error"]["code"], "already_exists")
        self.assertEqual(missing[1]["error"]["code"], "not_found")
        self.assertEqual(both[1]["error"]["code"], "schema_error")

    def test_delete_scene_rules(self):
        async def body(s):
            await s.ok("create_scene", name="tmp1", kind="empty_table")
            rpd = await s.call("delete_scene", name="rpd_meeting_room")
            template = await s.call("delete_scene", name="_template")
            ok = await s.ok("delete_scene", name="tmp1")
            again = await s.call("delete_scene", name="tmp1")
            return rpd, template, ok, again

        rpd, template, ok, again = run_session(body)
        self.assertEqual(rpd[1]["error"]["code"], "validation_failed")
        self.assertIn("protected", rpd[1]["error"]["message"])
        self.assertEqual(template[1]["error"]["code"], "schema_error")  # '_' fails the name pattern
        self.assertTrue(ok["deleted"])
        self.assertEqual(again[1]["error"]["code"], "not_found")
        self.assertFalse((self.scenes / "tmp1").exists())
        self.assertTrue((REPO / "scenes" / "rpd_meeting_room" / "scene.toml").is_file())


class ScannedRoomTest(McpCase):
    ROOM = "scenes/rpd_meeting_room/usd/digital_twin_room.usda"

    def test_scanned_room_from_repo_usd(self):
        async def body(s):
            await s.ok("create_scene", name="room1", kind="scanned_room", room_usd=self.ROOM)
            await s.ok("place_arm", scene="room1", id="main", position=[0.0, 0.0, 0.75])
            return await s.ok("get_scene", name="room1")

        got = run_session(body)
        config = writer.load_scene_at(self.scenes / "room1")
        self.assertEqual(config.kind, "scanned_room")
        self.assertTrue(config.room_usd_path.resolve().samefile(REPO / self.ROOM))
        self.assertEqual(got["summary"]["kind"], "scanned_room")

    def test_room_usd_outside_repo_or_missing_is_refused(self):
        outside = self.tmp / "room.usda"
        outside.write_text("#usda 1.0\n")

        async def body(s):
            a = await s.call("create_scene", name="r2", kind="scanned_room", room_usd=str(outside))
            b = await s.call("create_scene", name="r3", kind="scanned_room", room_usd="scenes/nope/room.usda")
            c = await s.call("create_scene", name="r4", kind="scanned_room")
            d = await s.call("create_scene", name="r5", kind="empty_table", room_usd=self.ROOM)
            return a, b, c, d

        a, b, c, d = run_session(body)
        self.assertEqual(a[1]["error"]["code"], "validation_failed")
        self.assertEqual(b[1]["error"]["code"], "not_found")
        self.assertEqual(c[1]["error"]["code"], "schema_error")
        self.assertEqual(d[1]["error"]["code"], "schema_error")
        self.assertEqual(list(self.scenes.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
