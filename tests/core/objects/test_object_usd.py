import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.objects.library import create_object, list_objects, load_object, usd_path
from core.objects.usd_writer import usd_text, write_usd
from core.objects.checks import object_info
from core.objects.spec import parse_object

REPO_EXAMPLES = ("cube_2cm", "bowl_small", "tray_small")


def spec_of(obj):
    return parse_object({"object": obj})


class UsdWriterTests(unittest.TestCase):
    def test_deterministic_bytes(self):
        spec = spec_of({"id": "b", "kind": "revolve", "material": "ceramic", "origin": "bottom",
                        "revolve": {"profile": [[0, 0], [0.01, 0], [0.02, 0.025]], "thickness": 0.002},
                        "collision": {"approximation": "convex_decomposition", "max_parts": 8}})
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "a" / "b.usda", Path(tmp) / "c" / "b.usda"
            write_usd(spec, one)
            write_usd(spec, two)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            self.assertEqual(one.read_text(), usd_text(spec))

    def test_contains_mass_and_physics_schemas(self):
        spec = spec_of({"id": "c", "kind": "primitive", "material": "pla", "mass_kg": 0.0125,
                        "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}, "physics": {"static_friction": 0.9}})
        text = usd_text(spec)
        self.assertTrue(text.startswith("#usda 1.0"))
        for needle in ('defaultPrim = "c"', "PhysicsRigidBodyAPI", "PhysicsMassAPI", "float physics:mass = 0.0125",
                       "physics:centerOfMass", "PhysicsCollisionAPI", "UsdPreviewSurface", "inputs:diffuseColor",
                       "PhysicsMaterialAPI", "float physics:staticFriction = 0.9", "physics:dynamicFriction",
                       "physics:restitution", "primvars:displayColor", 'def Cube "Collision_00"',
                       "faceVertexIndices"):
            self.assertIn(needle, text)

    def test_mass_matches_volume_times_density(self):
        spec = spec_of({"id": "c", "kind": "primitive", "material": "pla",
                        "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}})
        self.assertIn(f"float physics:mass = {8e-6 * 1240.0:.9g}", usd_text(spec))

    def test_approximation_tokens(self):
        base = {"id": "b", "kind": "revolve", "material": "ceramic",
                "revolve": {"profile": [[0, 0], [0.01, 0], [0.02, 0.025]], "thickness": 0.002}}
        expected = {"convex_hull": ("convexHull", "PhysxConvexHullCollisionAPI"),
                    "convex_decomposition": ("convexDecomposition", "PhysxConvexDecompositionCollisionAPI"),
                    "box": ("boundingCube", None), "mesh": ("none", None)}
        for approx, (token, schema) in expected.items():
            text = usd_text(spec_of({**base, "collision": {"approximation": approx}}))
            self.assertIn(f'uniform token physics:approximation = "{token}"', text, approx)
            self.assertIn("PhysicsMeshCollisionAPI", text)
            if schema:
                self.assertIn(schema, text)
        self.assertIn("physics:kinematicEnabled = true", usd_text(spec_of({**base, "collision": {"approximation": "mesh"}})))
        self.assertNotIn("kinematicEnabled", usd_text(spec_of(base)))

    def test_group_writes_one_collision_primitive_per_part(self):
        text = usd_text(spec_of({"id": "g", "kind": "group", "material": "wood", "parts": [
            {"type": "cylinder", "radius": 0.01, "height": 0.04},
            {"type": "sphere", "radius": 0.02, "position": [0, 0, 0.05]},
            {"type": "capsule", "radius": 0.01, "height": 0.05, "position": [0.05, 0, 0], "rotation_deg": [0, 90, 0]}]}))
        for needle in ('def Cylinder "Collision_00"', 'def Sphere "Collision_01"', 'def Capsule "Collision_02"'):
            self.assertIn(needle, text)
        self.assertNotIn("PhysicsMeshCollisionAPI", text)


class RepoExampleUsdTests(unittest.TestCase):
    def test_committed_usda_equals_fresh_write(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("S2R_OBJECTS_DIR", None)
            for object_id in REPO_EXAMPLES:
                with self.subTest(object_id=object_id):
                    spec = load_object(object_id)
                    committed = usd_path(object_id).read_text(encoding="utf-8")
                    self.assertEqual(committed, usd_text(spec))
                    with tempfile.TemporaryDirectory() as tmp:
                        fresh = write_usd(spec, Path(tmp) / f"{object_id}.usda")
                        self.assertEqual(fresh.read_bytes(), usd_path(object_id).read_bytes())

    def test_examples_have_expected_content(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("S2R_OBJECTS_DIR", None)
            cube, bowl, tray = (load_object(i) for i in REPO_EXAMPLES)
            self.assertEqual((cube.kind, cube.material), ("primitive", "pla"))
            self.assertEqual((bowl.kind, bowl.material), ("revolve", "ceramic"))
            self.assertIsNotNone(bowl.revolve.thickness)
            self.assertEqual((tray.kind, tray.material), ("extrude", "abs"))
            self.assertIsNotNone(tray.extrude.wall)
            self.assertAlmostEqual(object_info(cube)["volume_m3"], 8e-6, places=12)
            for spec in (cube, bowl, tray):
                self.assertTrue(object_info(spec)["watertight"], spec.id)

    def test_create_object_builds_matching_usd(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"S2R_OBJECTS_DIR": tmp}):
            spec = create_object({"object": {"id": "cube_x", "kind": "primitive", "material": "pla",
                                             "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}}})
            self.assertEqual(list_objects(), ["cube_x"])
            self.assertEqual(usd_path("cube_x").read_text(), usd_text(spec))


if __name__ == "__main__":
    unittest.main()
