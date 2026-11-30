"""A scene with ``protected = true`` can be read but never written or deleted (writer and MCP tools)."""

from __future__ import annotations

import shutil
import tomllib
import unittest

from mcp_testkit import REPO, McpCase, run_session

from core.generate.errors import ConfigError
from core.scenes import writer


class ProtectedSceneTest(McpCase):
    def _make(self, name="measured"):
        async def body(s):
            await s.ok("create_scene", name=name, kind="empty_table", table={"size_m": [0.8, 1.2], "height_m": 0.75})
            await s.ok("place_arm", scene=name, id="right", position=[-0.3, -0.15])
            await s.ok("create_object", id="cube", kind="primitive", material="pla",
                       shape={"type": "box", "size": [0.03, 0.03, 0.03]})

        run_session(body)
        table = writer.read_scene_table(name)
        table["scene"]["protected"] = True
        path = self.scenes / name / "scene.toml"
        from core.utils.toml_writer import dump_toml

        path.write_text(dump_toml(table), encoding="utf-8")
        return path

    def test_writer_refuses_write_and_delete(self):
        path = self._make()
        before = path.read_bytes()
        self.assertTrue(writer.is_protected("measured"))
        table = writer.read_scene_table("measured")
        table["scene"]["description"] = "changed"
        with self.assertRaises(ConfigError) as raised:
            writer.write_scene("measured", table)
        self.assertIn("protected", str(raised.exception))
        with self.assertRaises(ConfigError):
            writer.delete_scene_folder("measured")
        self.assertEqual(path.read_bytes(), before)

    def test_unprotected_scene_still_writes(self):
        async def body(s):
            await s.ok("create_scene", name="open", kind="empty_table")
            return await s.ok("set_table", scene="open", size_m=[0.9, 0.9])

        run_session(body)
        self.assertFalse(writer.is_protected("open"))

    def test_mcp_edit_tools_return_a_clear_error(self):
        path = self._make()
        before = path.read_bytes()

        async def body(s):
            calls = {
                "set_table": await s.call("set_table", scene="measured", height_m=0.8),
                "add_camera": await s.call("add_camera", scene="measured", key="top", position=[0, 0, 1],
                                           target=[0, 0, 0]),
                "place_arm": await s.call("place_arm", scene="measured", id="extra", position=[0.1, 0.1]),
                "remove_arm": await s.call("remove_arm", scene="measured", id="right"),
                "place_object": await s.call("place_object", scene="measured", object_id="cube",
                                             position=[0.0, 0.0]),
                "delete_scene": await s.call("delete_scene", name="measured"),
            }
            summary = await s.ok("list_scenes")
            return calls, summary

        calls, summary = run_session(body)
        for tool, (is_error, data) in calls.items():
            with self.subTest(tool=tool):
                self.assertTrue(is_error, data)
                self.assertEqual(data["error"]["code"], "validation_failed")
                self.assertIn("protected", data["error"]["message"])
        self.assertEqual(path.read_bytes(), before)
        entry = next(s for s in summary["scenes"] if s["name"] == "measured")
        self.assertTrue(entry["protected"])

    def test_reads_and_checks_still_work(self):
        self._make()

        async def body(s):
            return await s.ok("get_scene", name="measured"), await s.ok("check_scene", scene="measured")

        got, report = run_session(body)
        self.assertEqual(got["summary"]["name"], "measured")
        self.assertEqual(report["scene"], "measured")


class RealRoomIsProtectedTest(unittest.TestCase):
    def test_rpd_meeting_room_scene_toml_is_protected(self):
        with open(REPO / "scenes" / "rpd_meeting_room" / "scene.toml", "rb") as handle:
            self.assertIs(tomllib.load(handle)["scene"].get("protected"), True)

    def test_loader_keeps_the_key_in_extra(self):
        from core.scenes import load_scene

        self.assertIs(load_scene("rpd_meeting_room").extra.get("protected"), True)

    def test_mcp_refuses_to_edit_the_real_room(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(REPO / "scenes" / "rpd_meeting_room", f"{tmp}/rpd_meeting_room")
            saved = os.environ.get("S2R_SCENES_ROOT")
            os.environ["S2R_SCENES_ROOT"] = tmp
            try:
                async def body(s):
                    return await s.call("set_table", scene="rpd_meeting_room", height_m=0.8)

                is_error, data = run_session(body)
            finally:
                if saved is None:
                    os.environ.pop("S2R_SCENES_ROOT", None)
                else:
                    os.environ["S2R_SCENES_ROOT"] = saved
            self.assertTrue(is_error)
            self.assertIn("protected", data["error"]["message"])


if __name__ == "__main__":
    unittest.main()
