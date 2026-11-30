"""preview_scene and preview_object through the MCP client, against the in-process fake worker."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import unittest

from fake_sim_worker import FakeWorker, decode_png
from mcp.shared.memory import create_connected_server_and_client_session
from mcp_testkit import McpCase, run_session

from s2r_mcp import sim_client
from s2r_mcp.server import S2RServer

CUBE = dict(id="cube", kind="primitive", material="pla", shape={"type": "box", "size": [0.03, 0.03, 0.03]})


def raw_call(tool, **arguments):
    """The full CallToolResult (content list included) of one call."""

    async def main():
        async with create_connected_server_and_client_session(S2RServer()._mcp_server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(main())


class PreviewTest(McpCase):
    def _scene(self, name="lab"):
        async def body(s):
            await s.ok("create_scene", name=name, kind="empty_table", table={"size_m": [0.8, 1.2], "height_m": 0.75})
            await s.ok("place_arm", scene=name, id="right", position=[-0.3, -0.15])

        run_session(body)

    def test_preview_scene_returns_one_image_per_camera_and_a_summary(self):
        self._scene()
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            result = raw_call("preview_scene", scene="lab")
            self.assertFalse(result.isError, result)
            self.assertEqual([c.type for c in result.content], ["text", "image", "image", "image"])
            summary = json.loads(result.content[0].text)
            self.assertEqual(summary, result.structuredContent)
            self.assertEqual([i["name"] for i in summary["images"]], ["room", "left_wrist_cam", "right_wrist_cam"])
            self.assertEqual(summary["blank_cameras"], [])
            self.assertEqual(worker.calls[-1]["cameras"], "all")
            for content, info in zip(result.content[1:], summary["images"]):
                self.assertEqual(content.mimeType, "image/png")
                pixels = decode_png(base64.b64decode(content.data))
                self.assertEqual(pixels.shape, (480, 640, 3))
                self.assertAlmostEqual(float(pixels.mean()), info["mean_pixel"], places=3)
                self.assertFalse(info["blank"])

    def test_options_reach_the_worker(self):
        self._scene()
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            result = raw_call("preview_scene", scene="lab", task="pick_it", cameras=["room"], width=64, height=48)
            self.assertFalse(result.isError, result)
            self.assertEqual(worker.calls[-1], {"op": "preview", "scene": "lab", "task": "pick_it",
                                                "cameras": ["room"], "width": 64, "height": 48})
            self.assertEqual(len(result.content), 2)
            self.assertEqual(decode_png(base64.b64decode(result.content[1].data)).shape, (48, 64, 3))

    def test_blank_images_are_flagged(self):
        self._scene("blank")
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            result = raw_call("preview_scene", scene="blank")
            self.assertEqual(result.structuredContent["blank_cameras"], ["right_wrist_cam"])

    def test_no_worker_is_sim_unavailable(self):
        self._scene()

        async def body(s):
            scene = await s.call("preview_scene", scene="lab")
            await s.ok("create_object", **CUBE)
            obj = await s.call("preview_object", object_id="cube")
            return scene, obj

        for is_error, data in run_session(body):
            self.assertTrue(is_error)
            self.assertEqual(data["error"]["code"], "sim_unavailable")
            self.assertIn("S2R_SIM_WORKER", data["error"]["message"])

    def test_dead_worker_is_sim_unavailable_too(self):
        from fake_sim_worker import free_endpoint

        self._scene()
        os.environ["S2R_SIM_WORKER"] = free_endpoint()
        original = sim_client.PING_TIMEOUT_S
        sim_client.PING_TIMEOUT_S = 0.3
        self.addCleanup(setattr, sim_client, "PING_TIMEOUT_S", original)

        async def body(s):
            return await s.call("preview_scene", scene="lab")

        is_error, data = run_session(body)
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], "sim_unavailable")

    def test_unknown_scene_and_scene_without_arms(self):
        async def body(s):
            ghost = await s.call("preview_scene", scene="ghost")
            await s.ok("create_scene", name="bare", kind="empty_table")
            bare = await s.call("preview_scene", scene="bare")
            return ghost, bare

        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            ghost, bare = run_session(body)
        self.assertEqual(ghost[1]["error"]["code"], "not_found")
        self.assertEqual(bare[1]["error"]["code"], "validation_failed")
        self.assertIn("place_arm", bare[1]["error"]["message"])

    def test_preview_object_returns_views(self):
        async def body(s):
            await s.ok("create_object", **CUBE)

        run_session(body)
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            result = raw_call("preview_object", object_id="cube", views=4)
            self.assertFalse(result.isError, result)
            self.assertEqual([c.type for c in result.content], ["text"] + ["image"] * 4)
            self.assertEqual(result.structuredContent["blank_views"], [])
            self.assertEqual(decode_png(base64.b64decode(result.content[1].data)).shape, (512, 512, 3))
            self.assertEqual(worker.calls[-1], {"op": "object_views", "object": "cube", "n": 4})

    def test_preview_object_input_errors(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            ghost = await s.call("preview_object", object_id="ghost")
            many = await s.call("preview_object", object_id="cube", views=99)
            return ghost, many

        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            ghost, many = run_session(body)
        self.assertEqual(ghost[1]["error"]["code"], "not_found")
        self.assertEqual(many[1]["error"]["code"], "schema_error")

    def test_call_log_has_no_image_bytes(self):
        self._scene()
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            raw_call("preview_scene", scene="lab")
        line = [row for row in self.log_lines() if row["tool"] == "preview_scene"][-1]
        self.assertTrue(line["ok"])
        self.assertLess(len(json.dumps(line)), 5000)


if __name__ == "__main__":
    unittest.main()
