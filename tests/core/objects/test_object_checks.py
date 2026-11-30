import dataclasses
import unittest
from unittest import mock

import trimesh

from core.objects.checks import check_object, min_horizontal_width, object_info
from core.objects.shapes import BuiltPart
from core.objects.spec import parse_object

import numpy as np


def spec_of(obj, folder=None):
    return parse_object({"object": obj}, folder)


def cube(size=0.02, **over):
    return spec_of({"id": "c", "kind": "primitive", "material": "pla",
                    "shape": {"type": "box", "size": [size] * 3}, **over})


class CheckObjectTests(unittest.TestCase):
    def test_good_objects_pass(self):
        report = check_object(cube(), table_size_m=(0.2, 0.2), arm="so101")
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual([r.name for r in report.results],
                         ["geometry_valid", "collision_valid", "mass_positive", "fits_on_table", "gripper_fit"])
        self.assertTrue(all(r.passed for r in report.results))

    def test_optional_checks_skip(self):
        report = check_object(cube())
        self.assertIsNone(report.get("fits_on_table").passed)
        self.assertIsNone(report.get("gripper_fit").passed)
        self.assertEqual(report.get("gripper_fit").status, "skipped")
        self.assertTrue(report.ok)

    def test_zero_size_box_fails_geometry(self):
        spec = cube()
        bad = dataclasses.replace(spec, shape=dataclasses.replace(spec.shape, size=(0.0, 0.02, 0.02)))
        report = check_object(bad)
        self.assertFalse(report.ok)
        self.assertFalse(report.get("geometry_valid").passed)
        self.assertTrue(report.get("geometry_valid").reason)

    def test_negative_mass_fails(self):
        report = check_object(dataclasses.replace(cube(), mass_kg=-1.0))
        self.assertFalse(report.get("mass_positive").passed)
        self.assertIn("-1", report.get("mass_positive").reason)
        self.assertFalse(check_object(dataclasses.replace(cube(), mass_kg=float("nan"))).get("mass_positive").passed)

    def test_oversize_vs_table(self):
        report = check_object(cube(0.3), table_size_m=(0.2, 0.2))
        self.assertFalse(report.get("fits_on_table").passed)
        self.assertIn("exceeds table", report.get("fits_on_table").reason)
        self.assertTrue(check_object(cube(0.3), table_size_m=0.4).get("fits_on_table").passed)
        # a long object fits when the table is wide in the other direction
        long = spec_of({"id": "l", "kind": "primitive", "density_kg_m3": 900,
                        "shape": {"type": "box", "size": [0.3, 0.05, 0.02]}})
        self.assertTrue(check_object(long, table_size_m=(0.4, 0.4)).get("fits_on_table").passed)
        self.assertFalse(check_object(long, table_size_m=(0.2, 0.2)).get("fits_on_table").passed)

    def test_too_wide_for_so101_gripper(self):
        report = check_object(cube(0.06), arm="so101")
        gripper = report.get("gripper_fit")
        self.assertFalse(gripper.passed)
        self.assertIn("jaw opening", gripper.reason)
        self.assertFalse(report.ok)

    def test_gripper_uses_narrow_side(self):
        slab = spec_of({"id": "s", "kind": "primitive", "density_kg_m3": 900,
                        "shape": {"type": "box", "size": [0.2, 0.03, 0.02]}})
        self.assertTrue(check_object(slab, arm="so101").get("gripper_fit").passed)

    def test_min_width_of_rotated_square(self):
        pts = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)  # diamond: width sqrt(2)
        self.assertAlmostEqual(min_horizontal_width(pts), 2 ** 0.5, places=9)

    def test_collision_kind_rules(self):
        bowl = {"id": "b", "kind": "revolve", "density_kg_m3": 1000,
                "revolve": {"profile": [[0, 0], [0.02, 0.02]], "thickness": 0.002}}
        bad = check_object(spec_of({**bowl, "collision": {"approximation": "primitive"}}))
        self.assertFalse(bad.get("collision_valid").passed)
        self.assertIn("not allowed", bad.get("collision_valid").reason)
        self.assertTrue(check_object(spec_of({**bowl, "collision": {"approximation": "convex_decomposition"}}))
                        .get("collision_valid").passed)

    def test_decomposition_part_count_limit(self):
        group = {"id": "g", "kind": "group", "density_kg_m3": 1000,
                 "parts": [{"type": "box", "size": [0.01] * 3, "position": [0.02 * i, 0, 0]} for i in range(3)],
                 "collision": {"approximation": "convex_decomposition", "max_parts": 2}}
        report = check_object(spec_of(group))
        self.assertFalse(report.get("collision_valid").passed)
        self.assertIn("max_parts", report.get("collision_valid").reason)
        group["collision"]["max_parts"] = 3
        self.assertTrue(check_object(spec_of(group)).get("collision_valid").passed)

    def test_mesh_kind_needs_watertight_unless_hull(self):
        box = trimesh.creation.box(extents=[0.02] * 3)
        keep = np.array([abs(n[2]) < 0.5 for n in box.face_normals])  # drop top and bottom: an open tube
        tube = trimesh.Trimesh(box.vertices, box.faces[keep], process=False)
        part = BuiltPart(tube, None, np.eye(4))
        base = {"id": "open_box", "kind": "mesh", "density_kg_m3": 1000, "mesh": {"file": "mesh/tube.stl"}}
        reports = {}
        with mock.patch("core.objects.checks.build_parts", return_value=[part]), \
                mock.patch("core.objects.checks.build_mesh", return_value=tube):
            for approx in ("convex_hull", "convex_decomposition"):
                spec = parse_object({"object": {**base, "collision": {"approximation": approx}}})
                reports[approx] = check_object(spec).get("geometry_valid")
        self.assertFalse(reports["convex_decomposition"].passed)
        self.assertIn("watertight", reports["convex_decomposition"].reason)
        self.assertTrue(reports["convex_hull"].passed, reports["convex_hull"])  # hull skips the watertight rule

    def test_object_info(self):
        info = object_info(spec_of({"id": "b", "kind": "primitive", "material": "steel", "origin": "bottom",
                                    "shape": {"type": "box", "size": [0.02, 0.02, 0.04]}}))
        self.assertEqual(info["bbox_min"], [-0.01, -0.01, 0.0])
        self.assertEqual(info["bbox_max"], [0.01, 0.01, 0.04])
        self.assertAlmostEqual(info["size"][2], 0.04)
        self.assertAlmostEqual(info["center_of_mass"][2], 0.02)
        self.assertEqual(info["collision_parts"], 1)
        self.assertEqual(info["material"], "steel")
        self.assertAlmostEqual(info["mass_kg"], 0.02 * 0.02 * 0.04 * 7850.0)


if __name__ == "__main__":
    unittest.main()
