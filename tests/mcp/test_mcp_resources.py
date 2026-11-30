"""M-9: read-only s2r:// resources for scenes, objects, tasks and datasets, read through real MCP clients."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from urllib.parse import quote

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_testkit import REPO, McpCase, run_session
from pydantic import AnyUrl

CUBE = dict(id="cube", kind="primitive", material="pla", color=[0.8, 0.1, 0.1],
            shape={"type": "box", "size": [0.03, 0.03, 0.03]})


def write_dataset(root: Path, episodes: int = 3) -> None:
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes, "fps": 30, "features": {
        "action": {"names": ["a.pos", "b.pos"]}, "observation.images.room": {}}}))
    (root / "meta" / "generation_plan.json").write_text(json.dumps({"task": "t", "scene": "s"}))


class ResourcesCase(McpCase):
    def setUp(self) -> None:
        super().setUp()
        self.datasets = self.tmp / "datasets"
        write_dataset(self.datasets / "run1" / "nested", 3)
        saved = os.environ.get("S2R_DATASETS")
        os.environ["S2R_DATASETS"] = str(self.datasets)
        self.addCleanup(lambda: os.environ.pop("S2R_DATASETS", None) if saved is None
                        else os.environ.__setitem__("S2R_DATASETS", saved))

    def read(self, uri: str) -> str:
        async def body(s):
            result = await s.raw.read_resource(AnyUrl(uri))
            return result.contents[0].text

        return run_session(body)


class ResourceListingTest(ResourcesCase):
    def test_fixed_resources_and_templates_are_listed(self):
        async def body(s):
            return (await s.raw.list_resources()).resources, (await s.raw.list_resource_templates()).resourceTemplates

        resources, templates = run_session(body)
        self.assertEqual({str(r.uri) for r in resources},
                         {"s2r://scenes", "s2r://objects", "s2r://tasks", "s2r://datasets"})
        self.assertEqual({t.uriTemplate for t in templates},
                         {"s2r://scenes/{name}", "s2r://objects/{id}", "s2r://tasks/{name}",
                          "s2r://datasets/{name}"})


class ResourceReadTest(ResourcesCase):
    def test_scene_list_and_scene_text_with_summary(self):
        async def make(s):
            await s.ok("create_scene", name="duo", kind="empty_table", description="two arms")

        run_session(make)
        listing = json.loads(self.read("s2r://scenes"))
        self.assertEqual([r["uri"] for r in listing["scenes"]], ["s2r://scenes/duo"])
        scene = json.loads(self.read("s2r://scenes/duo"))
        self.assertEqual(scene["name"], "duo")
        self.assertEqual(tomllib.loads(scene["scene_toml"])["scene"]["kind"], "empty_table")
        self.assertEqual(scene["summary"]["summary"]["name"], "duo")

    def test_objects(self):
        async def make(s):
            await s.ok("create_object", **CUBE)

        run_session(make)
        listing = json.loads(self.read("s2r://objects"))
        self.assertEqual([(o["id"], o["uri"]) for o in listing["objects"]], [("cube", "s2r://objects/cube")])
        obj = json.loads(self.read("s2r://objects/cube"))
        self.assertEqual(tomllib.loads(obj["object_toml"])["object"]["id"], "cube")
        self.assertAlmostEqual(obj["info"]["info"]["size"][0], 0.03, places=3)

    def test_tasks_use_repo_task_toml(self):
        listing = json.loads(self.read("s2r://tasks"))
        names = [t["name"] for t in listing["tasks"]]
        self.assertIn("pick_place_cube", names)
        text = self.read("s2r://tasks/pick_place_cube")
        self.assertEqual(text, (REPO / "tasks" / "pick_place_cube" / "task.toml").read_text(encoding="utf-8"))
        self.assertIn("task", tomllib.loads(text))

    def test_datasets_with_a_nested_name(self):
        listing = json.loads(self.read("s2r://datasets"))
        row = listing["datasets"][0]
        self.assertEqual(row["name"], "run1/nested")
        self.assertEqual(row["uri"], "s2r://datasets/" + quote("run1/nested", safe=""))
        summary = json.loads(self.read(row["uri"]))
        self.assertEqual(summary["name"], "run1/nested")
        self.assertEqual(summary["summary"]["joint_names"], ["a.pos", "b.pos"])
        self.assertEqual(summary["summary"]["cameras"], ["room"])
        self.assertEqual(summary["summary"]["audit"]["status"], "skipped")
        self.assertFalse((self.datasets / "run1" / "nested" / "meta" / "audit_report.json").exists(),
                         "reading a dataset resource never runs or writes an audit")

    def test_unknown_names_fail_cleanly_and_are_logged(self):
        for uri in ("s2r://scenes/nope", "s2r://objects/nope", "s2r://tasks/nope", "s2r://datasets/nope",
                    "s2r://datasets/" + quote("../..", safe="")):
            with self.subTest(uri=uri):
                with self.assertRaises(Exception) as ctx:
                    self.read(uri)
                self.assertNotIn("Traceback", str(ctx.exception))

    def test_reads_are_logged_and_write_nothing(self):
        before = sorted(p for p in self.tmp.rglob("*") if p.is_file() and p.parent != self.logs)
        self.read("s2r://tasks")
        self.read("s2r://datasets")
        lines = self.log_lines()
        self.assertEqual([(x["tool"], x["inputs"]["uri"], x["ok"]) for x in lines],
                         [("resource", "s2r://tasks", True), ("resource", "s2r://datasets", True)])
        after = sorted(p for p in self.tmp.rglob("*") if p.is_file() and p.parent != self.logs)
        self.assertEqual(before, after)


class StdioResourcesTest(unittest.TestCase):
    def test_stdio_client_lists_and_reads_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            write_dataset(tmp_path / "ds" / "one", 2)
            env = {k: v for k, v in os.environ.items() if not k.startswith("S2R_")}
            env.update(PYTHONPATH=str(REPO / "src"), S2R_MCP_LOG_DIR=str(tmp_path / "logs"),
                       S2R_DATASETS=str(tmp_path / "ds"), S2R_SCENES_ROOT=str(tmp_path / "scenes"),
                       S2R_OBJECTS_DIR=str(tmp_path / "objects"))
            params = StdioServerParameters(command=sys.executable, args=["-m", "s2r_mcp"], env=env, cwd=str(REPO))

            async def main():
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_resources()
                        templates = await session.list_resource_templates()
                        datasets = await session.read_resource(AnyUrl("s2r://datasets"))
                        one = await session.read_resource(AnyUrl("s2r://datasets/one"))
                        task = await session.read_resource(AnyUrl("s2r://tasks/pick_place_cube"))
                        return listed, templates, datasets, one, task

            listed, templates, datasets, one, task = asyncio.run(asyncio.wait_for(main(), 90))
            self.assertEqual(len(listed.resources), 4)
            self.assertEqual(len(templates.resourceTemplates), 4)
            self.assertEqual(json.loads(datasets.contents[0].text)["datasets"][0]["episodes"], 2)
            self.assertEqual(json.loads(one.contents[0].text)["summary"]["episodes"], 0)
            self.assertIn("task", tomllib.loads(task.contents[0].text))


if __name__ == "__main__":
    unittest.main()
