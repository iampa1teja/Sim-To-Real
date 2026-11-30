import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from core.generate.errors import ConfigError
from core.objects.checks import object_info
from core.objects.library import import_mesh_object, load_object
from core.objects.mesh import import_mesh, load_mesh
from core.objects.shapes import build_mesh, build_parts
from core.objects.spec import parse_object

import os
from unittest import mock


def spec_of(obj, folder=None):
    return parse_object({"object": obj}, folder)


class PrimitiveShapeTests(unittest.TestCase):
    def test_box_volume_and_mass(self):
        spec = spec_of({"id": "c", "kind": "primitive", "material": "pla",
                        "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}})
        info = object_info(spec)
        self.assertAlmostEqual(info["volume_m3"], 8e-6, places=12)
        self.assertAlmostEqual(info["mass_kg"], 8e-6 * 1240.0, places=9)
        self.assertTrue(info["watertight"])

    def test_explicit_mass_wins(self):
        spec = spec_of({"id": "c", "kind": "primitive", "material": "pla", "mass_kg": 0.5,
                        "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}})
        self.assertEqual(object_info(spec)["mass_kg"], 0.5)

    def test_other_primitives(self):
        cyl = build_mesh(spec_of({"id": "c", "kind": "primitive", "density_kg_m3": 1000,
                                  "shape": {"type": "cylinder", "radius": 0.02, "height": 0.1}}))
        self.assertAlmostEqual(cyl.volume, math.pi * 0.02 ** 2 * 0.1, delta=0.01 * cyl.volume)
        sph = build_mesh(spec_of({"id": "s", "kind": "primitive", "density_kg_m3": 1000,
                                  "shape": {"type": "sphere", "radius": 0.02}}))
        self.assertAlmostEqual(sph.volume, 4 / 3 * math.pi * 0.02 ** 3, delta=0.02 * sph.volume)
        cap = build_mesh(spec_of({"id": "k", "kind": "primitive", "density_kg_m3": 1000,
                                  "shape": {"type": "capsule", "radius": 0.01, "height": 0.05}}))
        self.assertAlmostEqual(cap.bounds[1][2] - cap.bounds[0][2], 0.05, places=6)

    def test_origin_center_and_bottom(self):
        base = {"id": "c", "kind": "primitive", "density_kg_m3": 1000,
                "shape": {"type": "box", "size": [0.04, 0.02, 0.06]}}
        centre = build_mesh(spec_of(base)).bounds
        np.testing.assert_allclose(centre, [[-0.02, -0.01, -0.03], [0.02, 0.01, 0.03]], atol=1e-12)
        bottom = build_mesh(spec_of({**base, "origin": "bottom"})).bounds
        np.testing.assert_allclose(bottom, [[-0.02, -0.01, 0.0], [0.02, 0.01, 0.06]], atol=1e-12)


class GroupShapeTests(unittest.TestCase):
    def test_group_bbox_and_volume(self):
        spec = spec_of({"id": "g", "kind": "group", "density_kg_m3": 1000, "origin": "bottom", "parts": [
            {"type": "box", "size": [0.1, 0.1, 0.02]},
            {"type": "cylinder", "radius": 0.01, "height": 0.1, "position": [0, 0, 0.06]}]})
        mesh = build_mesh(spec)
        np.testing.assert_allclose(mesh.bounds[0], [-0.05, -0.05, 0.0], atol=1e-9)
        np.testing.assert_allclose(mesh.bounds[1], [0.05, 0.05, 0.12], atol=1e-9)
        info = object_info(spec)
        expected = 0.1 * 0.1 * 0.02 + math.pi * 0.01 ** 2 * 0.1
        self.assertAlmostEqual(info["volume_m3"], expected, delta=0.01 * expected)
        self.assertEqual(info["collision_parts"], 2)
        self.assertEqual(len(build_parts(spec)), 2)

    def test_rotation_swaps_extents(self):
        spec = spec_of({"id": "g", "kind": "group", "density_kg_m3": 1000, "parts": [
            {"type": "box", "size": [0.1, 0.02, 0.02], "rotation_deg": [0, 0, 90]}]})
        size = build_mesh(spec).extents
        np.testing.assert_allclose(size, [0.02, 0.1, 0.02], atol=1e-9)


class RevolveExtrudeTests(unittest.TestCase):
    def test_cup_volume_matches_analytic(self):
        spec = spec_of({"id": "cup", "kind": "revolve", "density_kg_m3": 2000,
                        "revolve": {"profile": [[0, 0], [0.03, 0], [0.03, 0.05]], "thickness": 0.003}})
        mesh = build_mesh(spec)
        analytic = math.pi * (0.03 ** 2 * 0.05 - 0.027 ** 2 * 0.047)
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(mesh.volume, analytic, delta=0.02 * analytic)

    def test_conical_bowl_volume_matches_analytic(self):
        r0, r1, h, t = 0.02, 0.05, 0.04, 0.003
        spec = spec_of({"id": "bowl", "kind": "revolve", "density_kg_m3": 2000, "origin": "bottom",
                        "revolve": {"profile": [[0, 0], [r0, 0], [r1, h]], "thickness": t}})
        mesh = build_mesh(spec)
        slope = (r1 - r0) / h
        wall_h = t * math.sqrt(1 + slope ** 2)  # horizontal wall thickness of the slanted side
        # cavity: frustum from the floor top (z = t) to the rim with inner radii r(z) - wall_h
        z0 = t
        ra, rb = r0 + slope * z0 - wall_h, r1 - wall_h
        cavity = math.pi * (h - z0) / 3 * (ra ** 2 + ra * rb + rb ** 2)
        outer = math.pi * h / 3 * (r0 ** 2 + r0 * r1 + r1 ** 2) + 0  # frustum r0 at z=0 to r1 at z=h
        # the profile starts at r0 on the floor, so the solid below is a frustum plus nothing
        analytic = outer - cavity
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(mesh.volume, analytic, delta=0.02 * analytic)
        self.assertAlmostEqual(mesh.bounds[0][2], 0.0, places=9)

    def test_solid_revolve_is_a_cylinder(self):
        spec = spec_of({"id": "d", "kind": "revolve", "density_kg_m3": 1000,
                        "revolve": {"profile": [[0.02, 0], [0.02, 0.05]]}})
        mesh = build_mesh(spec)
        self.assertAlmostEqual(mesh.volume, math.pi * 0.02 ** 2 * 0.05, delta=0.02 * mesh.volume)

    def test_tray_volume_matches_analytic(self):
        spec = spec_of({"id": "tray", "kind": "extrude", "density_kg_m3": 1000, "origin": "bottom",
                        "extrude": {"outline": [[-0.06, -0.04], [0.06, -0.04], [0.06, 0.04], [-0.06, 0.04]],
                                    "height": 0.02, "wall": 0.003, "floor": 0.003}})
        mesh = build_mesh(spec)
        analytic = 0.12 * 0.08 * 0.02 - 0.114 * 0.074 * 0.017
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(mesh.volume, analytic, delta=0.02 * analytic)
        np.testing.assert_allclose(mesh.bounds, [[-0.06, -0.04, 0.0], [0.06, 0.04, 0.02]], atol=1e-9)

    def test_solid_extrude_and_concave_outline(self):
        outline = [[0, 0], [0.1, 0], [0.1, 0.03], [0.03, 0.03], [0.03, 0.1], [0, 0.1]]  # L shape
        spec = spec_of({"id": "l", "kind": "extrude", "density_kg_m3": 1000,
                        "extrude": {"outline": outline, "height": 0.02}})
        area = 0.1 * 0.03 + 0.03 * 0.07
        self.assertAlmostEqual(build_mesh(spec).volume, area * 0.02, delta=1e-9)
        hollow = spec_of({"id": "l", "kind": "extrude", "density_kg_m3": 1000,
                          "extrude": {"outline": outline, "height": 0.02, "wall": 0.004, "floor": 0.004}})
        self.assertTrue(build_mesh(hollow).is_watertight)

    def test_wall_too_thick_is_rejected(self):
        spec = spec_of({"id": "t", "kind": "extrude", "density_kg_m3": 1000,
                        "extrude": {"outline": [[0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01]], "height": 0.02,
                                    "wall": 0.02}})
        with self.assertRaises(ConfigError):
            build_mesh(spec)


class MeshImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stl = self.root / "cube_mm.stl"
        trimesh.creation.box(extents=[20.0, 20.0, 20.0]).export(self.stl)  # 20 mm cube written in mm

    def test_load_mesh_scales_mm_to_metres(self):
        mesh = load_mesh(self.stl, 1.0, "mm")
        np.testing.assert_allclose(mesh.extents, [0.02] * 3, atol=1e-9)
        self.assertTrue(mesh.is_watertight)
        np.testing.assert_allclose(load_mesh(self.stl, 2.0, "mm").extents, [0.04] * 3, atol=1e-9)
        np.testing.assert_allclose(load_mesh(self.stl, [1, 2, 3], "mm").extents, [0.02, 0.04, 0.06], atol=1e-9)

    def test_load_mesh_errors(self):
        with self.assertRaises(ConfigError):
            load_mesh(self.root / "missing.stl")
        bad = self.root / "bad.stl"
        bad.write_text("not a mesh")
        with self.assertRaises(ConfigError):
            load_mesh(bad)
        with self.assertRaises(ConfigError):
            load_mesh(self.stl, units="inch")

    def test_import_mesh_copies_into_mesh_folder(self):
        obj_dir = self.root / "objs" / "cube_mm"
        rel = import_mesh(self.stl, obj_dir, 1.0, "mm")
        self.assertEqual(rel, "mesh/cube_mm.stl")
        self.assertTrue((obj_dir / rel).is_file())

    def test_mesh_object_through_library(self):
        with mock.patch.dict(os.environ, {"S2R_OBJECTS_DIR": str(self.root / "lib")}):
            spec = import_mesh_object("cube_mm", self.stl, scale=1.0, units="mm", material="pla")
            np.testing.assert_allclose(build_mesh(spec).extents, [0.02] * 3, atol=1e-9)
            self.assertAlmostEqual(object_info(load_object("cube_mm"))["volume_m3"], 8e-6, places=12)
            with self.assertRaises(ConfigError):
                import_mesh_object("cube_mm", self.stl, units="mm", material="pla")  # already exists
            with self.assertRaises(ConfigError):
                import_mesh_object("broken", self.root / "nope.stl", material="pla")
            self.assertFalse((self.root / "lib" / "broken").exists())

    def test_mesh_kind_needs_folder(self):
        spec = spec_of({"id": "m", "kind": "mesh", "density_kg_m3": 1000, "mesh": {"file": "mesh/m.stl"}})
        with self.assertRaises(ConfigError):
            build_mesh(spec)


if __name__ == "__main__":
    unittest.main()
