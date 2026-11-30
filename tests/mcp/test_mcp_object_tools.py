"""Object tools through the MCP client: bowl (revolve), cube (primitive), tray (extrude), mesh import, CRUD."""

from __future__ import annotations

import unittest

import trimesh
from mcp_testkit import McpCase, run_session

from core.scenes import writer

BOWL = dict(id="bowl", kind="revolve", description="a bowl", material="ceramic", color=[0.9, 0.9, 0.8],
            origin="bottom", revolve={"profile": [[0.0, 0.0], [0.03, 0.0], [0.05, 0.03], [0.06, 0.05]],
                                      "thickness": 0.003, "segments": 32},
            collision={"approximation": "convex_decomposition", "max_parts": 8})
CUBE = dict(id="cube", kind="primitive", material="pla", color=[0.8, 0.1, 0.1],
            shape={"type": "box", "size": [0.03, 0.03, 0.03]})
TRAY = dict(id="tray", kind="extrude", material="abs", origin="bottom",
            extrude={"outline": [[-0.06, -0.04], [0.06, -0.04], [0.06, 0.04], [-0.06, 0.04]], "height": 0.02,
                     "wall": 0.003, "floor": 0.003},
            collision={"approximation": "convex_decomposition"})


class BuildObjectsTest(McpCase):
    def test_bowl_cube_tray(self):
        async def body(s):
            made = {}
            for spec in (BOWL, CUBE, TRAY):
                made[spec["id"]] = await s.ok("create_object", **spec)
            checks = {k: await s.ok("check_object", object_id=k) for k in made}
            listed = await s.ok("list_objects")
            return made, checks, listed

        made, checks, listed = run_session(body)
        for object_id, out in made.items():
            with self.subTest(object=object_id):
                self.assertGreater(out["mass_kg"], 0.0)
                self.assertTrue(out["usd_exists"])
                self.assertTrue((self.objects / object_id / "usd" / f"{object_id}.usda").is_file())
                self.assertTrue((self.objects / object_id / "object.toml").is_file())
                report = checks[object_id]
                self.assertTrue(report["ok"], report)
                by_name = {c["name"]: c for c in report["checks"]}
                for name in ("geometry_valid", "collision_valid", "mass_positive", "usd_file"):
                    self.assertEqual(by_name[name]["status"], "passed", by_name[name])
                self.assertEqual(by_name["settle"]["status"], "skipped")
        self.assertEqual(sorted(o["id"] for o in listed["objects"]), ["bowl", "cube", "tray"])
        self.assertAlmostEqual(made["cube"]["mass_kg"], 0.03 ** 3 * 1240.0, places=6)

    def test_group_object(self):
        async def body(s):
            return await s.ok("create_object", id="mug", kind="group", material="ceramic", parts=[
                {"type": "cylinder", "radius": 0.04, "height": 0.09},
                {"type": "box", "size": [0.01, 0.02, 0.06], "position": [0.05, 0.0, 0.0]}])

        out = run_session(body)
        self.assertGreater(out["mass_kg"], 0.0)

    def test_duplicate_create(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            return await s.call("create_object", **CUBE)

        self.assertEqual(run_session(body)[1]["error"]["code"], "already_exists")

    def test_invalid_geometry_is_validation_failed_naming_field(self):
        async def body(s):
            zero = await s.call("create_object", **{**CUBE, "id": "z",
                                                    "shape": {"type": "box", "size": [0, 0.02, 0.02]}})
            neg = await s.call("create_object", **{**CUBE, "id": "n", "mass_kg": -1.0})
            return zero, neg

        zero, neg = run_session(body)
        self.assertEqual(zero[1]["error"]["code"], "validation_failed")
        self.assertIn("size", zero[1]["error"]["message"])
        self.assertEqual(neg[1]["error"]["code"], "validation_failed")
        self.assertIn("mass_kg", neg[1]["error"]["message"])
        self.assertEqual(list(self.objects.iterdir()), [])


class ObjectCrudTest(McpCase):
    def test_get_info_update_delete(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            got = await s.ok("get_object", object_id="cube")
            info = await s.ok("object_info", object_id="cube")
            updated = await s.ok("update_object", object_id="cube", changes={"shape": {"size": [0.04, 0.04, 0.04]}})
            bad = await s.call("update_object", object_id="cube", changes={"shape": {"size": [0, 1, 1]}})
            missing = await s.call("get_object", object_id="ghost")
            await s.ok("create_scene", name="sc", kind="empty_table")
            await s.ok("place_arm", scene="sc", id="main", position=[0.0, -0.3])
            await s.ok("place_object", scene="sc", object_id="cube", position=[0.1, 0.0])
            deleted = await s.ok("delete_object", object_id="cube")
            gone = await s.call("object_info", object_id="cube")
            return got, info, updated, bad, missing, deleted, gone

        got, info, updated, bad, missing, deleted, gone = run_session(body)
        self.assertEqual(got["spec"]["shape"]["size"], [0.03, 0.03, 0.03])
        self.assertTrue(got["usd_exists"])
        self.assertEqual(info["info"]["size"], [0.03, 0.03, 0.03])
        self.assertAlmostEqual(updated["info"]["size"][0], 0.04)
        self.assertGreater(updated["mass_kg"], info["mass_kg"])
        self.assertEqual(bad[1]["error"]["code"], "validation_failed")
        self.assertEqual(missing[1]["error"]["code"], "not_found")
        self.assertEqual(deleted["still_placed_in"], ["sc"])
        self.assertEqual(gone[1]["error"]["code"], "not_found")
        self.assertFalse((self.objects / "cube").exists())

    def test_place_object_rests_on_table(self):
        async def body(s):
            await s.ok("create_object", **TRAY)
            await s.ok("create_object", **CUBE)
            await s.ok("create_scene", name="sc", kind="empty_table")
            await s.ok("set_table", scene="sc", height_m=0.7)
            tray = await s.ok("place_object", scene="sc", object_id="tray", position=[0.1, 0.0], yaw_deg=30.0,
                              name="t1")
            cube = await s.ok("place_object", scene="sc", object_id="cube", position=[0.0, 0.0])
            dup = await s.call("place_object", scene="sc", object_id="cube", position=[0.0, 0.1, 0.9], name="t1")
            return tray, cube, dup

        tray, cube, dup = run_session(body)
        self.assertAlmostEqual(tray["placed"]["position"][2], 0.7)  # origin = bottom
        self.assertAlmostEqual(cube["placed"]["position"][2], 0.7 + 0.015)  # origin = centre
        self.assertEqual(cube["objects_in_scene"], 2)
        self.assertEqual(dup[1]["error"]["code"], "already_exists")
        config = writer.load_scene_at(self.scenes / "sc")
        self.assertEqual([o["id"] for o in config.objects], ["tray", "cube"])
        self.assertEqual(config.objects[0]["yaw_deg"], 30.0)

    def test_place_unknown_object_or_scene(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            a = await s.call("place_object", scene="nope", object_id="cube", position=[0, 0])
            b = await s.call("place_object", scene="nope", object_id="ghost", position=[0, 0])
            return a, b

        a, b = run_session(body)
        self.assertEqual(a[1]["error"]["code"], "not_found")
        self.assertEqual(b[1]["error"]["code"], "not_found")

    def test_delete_unknown_object_is_not_found(self):
        async def body(s):
            return await s.call("delete_object", object_id="cube")

        self.assertEqual(run_session(body)[1]["error"]["code"], "not_found")


class ImportMeshTest(McpCase):
    def _stl(self, name="block.stl", size=(20.0, 30.0, 10.0)):
        path = self.imports / name
        trimesh.creation.box(extents=size).export(path)
        return path

    def test_import_mesh_with_scale_units_and_collision(self):
        self._stl()

        async def body(s):
            out = await s.ok("import_mesh", object_id="block", path="block.stl", units="mm", collision="convex_hull",
                             material="abs")
            check = await s.ok("check_object", object_id="block")
            return out, check

        out, check = run_session(body)
        self.assertEqual(out["kind"], "mesh")
        for got, want in zip(out["info"]["size"], (0.02, 0.03, 0.01)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertGreater(out["mass_kg"], 0.0)
        self.assertTrue(out["usd_exists"])
        self.assertTrue((self.objects / "block" / "mesh" / "block.stl").is_file())
        self.assertTrue(check["ok"], check)

    def test_absolute_path_inside_import_dir(self):
        path = self._stl("b2.stl", size=(0.02, 0.03, 0.01))

        async def body(s):
            return await s.ok("import_mesh", object_id="b2", path=str(path), scale=2.0, units="m")

        out = run_session(body)
        self.assertAlmostEqual(out["info"]["size"][0], 0.04, places=6)

    def test_outside_import_dir_is_refused(self):
        outside = self.tmp / "evil.stl"
        trimesh.creation.box(extents=(1, 1, 1)).export(outside)

        async def body(s):
            a = await s.call("import_mesh", object_id="evil", path=str(outside))
            b = await s.call("import_mesh", object_id="evil", path="../evil.stl")
            c = await s.call("import_mesh", object_id="evil", path="missing.stl")
            d = await s.call("import_mesh", object_id="evil", path=str(self.imports / "x.txt"))
            return a, b, c, d

        a, b, c, d = run_session(body)
        self.assertEqual(a[1]["error"]["code"], "validation_failed")
        self.assertEqual(b[1]["error"]["code"], "validation_failed")
        self.assertEqual(c[1]["error"]["code"], "not_found")
        self.assertEqual(d[1]["error"]["code"], "not_found")
        self.assertEqual(list(self.objects.iterdir()), [])

    def test_unsupported_suffix_is_validation_failed(self):
        (self.imports / "x.txt").write_text("hi")

        async def body(s):
            return await s.call("import_mesh", object_id="x", path="x.txt")

        self.assertEqual(run_session(body)[1]["error"]["code"], "validation_failed")
        self.assertEqual(list(self.objects.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
