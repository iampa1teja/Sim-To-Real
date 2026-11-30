import copy
import tempfile
import unittest
from pathlib import Path

from core.generate.errors import ConfigError
from core.objects.spec import ObjectSpec, parse_object
from core.objects._toml import dump_toml
import tomllib


def box_table(**over):
    obj = {"id": "cube_2cm", "kind": "primitive", "material": "pla", "color": [0.8, 0.05, 0.05],
           "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}}
    obj.update(over)
    return {"object": obj}


class ParseObjectTests(unittest.TestCase):
    def test_minimal_primitive(self):
        spec = parse_object(box_table())
        self.assertIsInstance(spec, ObjectSpec)
        self.assertEqual(spec.shape.size, (0.02, 0.02, 0.02))
        self.assertEqual(spec.collision.approximation, "primitive")
        self.assertEqual(spec.origin, "center")

    def test_bare_table_accepted(self):
        self.assertEqual(parse_object(box_table()["object"]).id, "cube_2cm")

    def test_defaults_by_kind(self):
        spec = parse_object({"object": {"id": "bowl", "kind": "revolve", "density_kg_m3": 2000,
                                        "revolve": {"profile": [[0, 0], [0.02, 0.02]]}}})
        self.assertEqual(spec.collision.approximation, "convex_hull")
        self.assertEqual(spec.revolve.segments, 48)

    def test_unknown_keys_name_the_key(self):
        for table, key in (
            (box_table(colour=[1, 1, 1]), "colour"),
            ({"object": {**box_table()["object"], "shape": {"type": "box", "size": [1, 1, 1], "bogus": 1}}}, "bogus"),
            (box_table(collision={"approximation": "box", "foo": 1}), "foo"),
            (box_table(physics={"bounce": 1}), "bounce"),
        ):
            with self.assertRaises(ConfigError) as ctx:
                parse_object(table)
            self.assertIn(key, str(ctx.exception))

    def test_bad_dimensions_name_the_key(self):
        for size in ([0.02, 0.0, 0.02], [0.02, -1, 0.02], [0.02, float("nan"), 0.02], [0.02, 0.02]):
            with self.assertRaises(ConfigError) as ctx:
                parse_object(box_table(shape={"type": "box", "size": size}))
            self.assertIn("object.shape.size", str(ctx.exception))

    def test_shape_keys_must_match_type(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_object(box_table(shape={"type": "sphere", "size": [1, 1, 1]}))
        self.assertIn("size", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(box_table(shape={"type": "cylinder", "radius": 0.01}))
        self.assertIn("height", str(ctx.exception))
        with self.assertRaises(ConfigError):
            parse_object(box_table(shape={"type": "capsule", "radius": 0.02, "height": 0.03}))

    def test_color_range(self):
        for color in ([1.2, 0, 0], [-0.1, 0, 0], [0, 0]):
            with self.assertRaises(ConfigError) as ctx:
                parse_object(box_table(color=color))
            self.assertIn("object.color", str(ctx.exception))

    def test_exactly_one_of_material_or_density(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_object(box_table(density_kg_m3=1000.0))
        self.assertIn("material", str(ctx.exception))
        table = box_table()
        del table["object"]["material"]
        with self.assertRaises(ConfigError):
            parse_object(table)
        table["object"]["density_kg_m3"] = 1000
        self.assertEqual(parse_object(table).density, 1000.0)

    def test_unknown_material_and_bad_id_and_kind(self):
        with self.assertRaises(ConfigError):
            parse_object(box_table(material="unobtainium"))
        for bad in ("Cube", "2cube", "cube-1", ""):
            with self.assertRaises(ConfigError) as ctx:
                parse_object(box_table(id=bad))
            self.assertIn("object.id", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(box_table(kind="blob"))
        self.assertIn("object.kind", str(ctx.exception))

    def test_id_must_match_folder(self):
        with self.assertRaises(ConfigError):
            parse_object(box_table(), Path("/tmp/other_name"))
        self.assertEqual(parse_object(box_table(), Path("/tmp/cube_2cm")).folder, Path("/tmp/cube_2cm"))

    def test_kind_requires_its_table_only(self):
        table = box_table()
        del table["object"]["shape"]
        with self.assertRaises(ConfigError) as ctx:
            parse_object(table)
        self.assertIn("object.shape", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(box_table(revolve={"profile": [[0, 0], [1, 1]]}))
        self.assertIn("revolve", str(ctx.exception))

    def test_revolve_profile_validation(self):
        def rev(profile, **extra):
            return {"object": {"id": "b", "kind": "revolve", "density_kg_m3": 1000,
                               "revolve": {"profile": profile, **extra}}}

        with self.assertRaises(ConfigError) as ctx:
            parse_object(rev([[0, 0], [-0.01, 0.02]]))
        self.assertIn("profile[1]", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(rev([[0, 0.02], [0.02, 0.0]]))
        self.assertIn("monotone", str(ctx.exception))
        with self.assertRaises(ConfigError):
            parse_object(rev([[0, 0]]))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(rev([[0, 0], [0.02, 0.02]], thickness=0.05))
        self.assertIn("thickness", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_object(rev([[0, 0], [0.02, 0.02]], segments=2))
        self.assertIn("segments", str(ctx.exception))

    def test_extrude_polygon_validation(self):
        def ext(outline, **extra):
            return {"object": {"id": "t", "kind": "extrude", "density_kg_m3": 1000,
                               "extrude": {"outline": outline, "height": 0.02, **extra}}}

        with self.assertRaises(ConfigError) as ctx:
            parse_object(ext([[0, 0], [1, 1], [1, 0], [0, 1]]))  # bow tie
        self.assertIn("self-intersects", str(ctx.exception))
        with self.assertRaises(ConfigError):
            parse_object(ext([[0, 0], [1, 0], [2, 0]]))  # zero area
        with self.assertRaises(ConfigError):
            parse_object(ext([[0, 0], [1, 0], [1, 1]], height=-1))
        spec = parse_object(ext([[0, 0], [0.1, 0], [0.1, 0.1]], wall=0.003))
        self.assertEqual(spec.extrude.floor, 0.003)

    def test_mesh_table_validation(self):
        def mesh(**over):
            return {"object": {"id": "m", "kind": "mesh", "density_kg_m3": 1000,
                               "mesh": {"file": "mesh/m.stl", **over}}}

        self.assertEqual(parse_object(mesh(scale=2)).mesh.scale, (2.0, 2.0, 2.0))
        for bad in ({"file": "mesh/m.fbx"}, {"file": "/abs/m.stl"}, {"file": "../m.stl"}, {"units": "cm"},
                    {"scale": 0}):
            with self.assertRaises(ConfigError):
                parse_object(mesh(**bad))

    def test_group_parts(self):
        spec = parse_object({"object": {"id": "mug", "kind": "group", "material": "ceramic", "parts": [
            {"type": "cylinder", "radius": 0.03, "height": 0.08},
            {"type": "box", "size": [0.01, 0.01, 0.05], "position": [0.04, 0, 0], "rotation_deg": [0, 0, 90]}]}})
        self.assertEqual(len(spec.parts), 2)
        self.assertEqual(spec.parts[1].position, (0.04, 0.0, 0.0))
        with self.assertRaises(ConfigError):
            parse_object({"object": {"id": "mug", "kind": "group", "material": "ceramic", "parts": []}})

    def test_physics_defaults_come_from_material(self):
        spec = parse_object(box_table(physics={"static_friction": 0.9}))
        self.assertEqual(spec.static_friction, 0.9)
        self.assertEqual(spec.dynamic_friction, 0.4)  # pla
        with self.assertRaises(ConfigError):
            parse_object(box_table(physics={"restitution": 1.5}))


class RoundTripTests(unittest.TestCase):
    def assert_round_trip(self, table):
        spec = parse_object(table)
        again = parse_object(spec.to_toml_dict())
        self.assertEqual(spec, again)
        text = dump_toml(spec.to_toml_dict())
        self.assertEqual(parse_object(tomllib.loads(text)), spec)

    def test_round_trips_every_kind(self):
        tables = [
            box_table(mass_kg=0.01, physics={"restitution": 0.1}),
            {"object": {"id": "g", "kind": "group", "density_kg_m3": 900, "origin": "bottom", "parts": [
                {"type": "sphere", "radius": 0.01}, {"type": "capsule", "radius": 0.01, "height": 0.05,
                                                     "position": [0, 0, 0.03], "rotation_deg": [10, 20, 30]}],
                "collision": {"approximation": "convex_decomposition", "max_parts": 4}}},
            {"object": {"id": "m", "kind": "mesh", "material": "wood", "mesh": {"file": "mesh/a.obj",
                                                                                "scale": [1, 2, 3], "units": "mm"}}},
            {"object": {"id": "r", "kind": "revolve", "material": "glass",
                        "revolve": {"profile": [[0, 0], [0.02, 0.01], [0.03, 0.04]], "thickness": 0.002}}},
            {"object": {"id": "e", "kind": "extrude", "material": "abs",
                        "extrude": {"outline": [[0, 0], [0.1, 0], [0.1, 0.05], [0, 0.05]], "height": 0.02,
                                    "wall": 0.003, "floor": 0.004}}},
        ]
        for table in tables:
            with self.subTest(kind=table["object"]["kind"]):
                self.assert_round_trip(copy.deepcopy(table))


if __name__ == "__main__":
    unittest.main()
