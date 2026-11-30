import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from core.generate.errors import ConfigError, SchemaError
from core.objects import library
from core.objects.library import (
    create_object,
    delete_object,
    list_objects,
    load_object,
    objects_dir,
    update_object,
)

CUBE = {"object": {"id": "cube_2cm", "description": "test cube", "kind": "primitive", "material": "pla",
                   "color": [0.8, 0.05, 0.05], "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}}}


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "objects"
        patcher = mock.patch.dict(os.environ, {"S2R_OBJECTS_DIR": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_objects_dir_follows_env_and_defaults_to_repo(self):
        self.assertEqual(objects_dir(), self.root)
        with mock.patch.dict(os.environ):
            os.environ.pop("S2R_OBJECTS_DIR")
            self.assertEqual(objects_dir().name, "objects")
            self.assertTrue(objects_dir().is_dir())

    def test_create_load_list_round_trip(self):
        spec = create_object(CUBE)
        folder = self.root / "cube_2cm"
        self.assertTrue((folder / "object.toml").is_file())
        self.assertTrue((folder / "usd" / "cube_2cm.usda").is_file())
        self.assertEqual(list_objects(), ["cube_2cm"])
        self.assertEqual(load_object("cube_2cm"), spec)
        with open(folder / "object.toml", "rb") as handle:
            self.assertEqual(tomllib.load(handle)["object"]["id"], "cube_2cm")
        self.assertEqual(list(folder.glob("**/*.tmp")), [])

    def test_create_refuses_existing_and_invalid(self):
        create_object(CUBE)
        with self.assertRaises(ConfigError):
            create_object(CUBE)
        bad = {"object": {**CUBE["object"], "id": "oops", "shape": {"type": "box", "size": [0, 1, 1]}}}
        with self.assertRaises(ConfigError):
            create_object(bad)
        self.assertFalse((self.root / "oops").exists())
        with self.assertRaises(ConfigError):
            create_object({"object": {**CUBE["object"], "id": "../escape"}})

    def test_update_deep_merges_and_rewrites_usd(self):
        create_object(CUBE)
        before = (self.root / "cube_2cm" / "usd" / "cube_2cm.usda").read_text()
        spec = update_object("cube_2cm", {"shape": {"size": [0.03, 0.03, 0.03]}, "physics": {"restitution": 0.2}})
        self.assertEqual(spec.shape.size, (0.03, 0.03, 0.03))
        self.assertEqual(spec.physics.restitution, 0.2)
        self.assertEqual(spec.material, "pla")
        self.assertEqual(load_object("cube_2cm"), spec)
        self.assertNotEqual((self.root / "cube_2cm" / "usd" / "cube_2cm.usda").read_text(), before)
        spec = update_object("cube_2cm", {"object": {"physics": {"restitution": None}}})
        self.assertIsNone(spec.physics.restitution)

    def test_update_validates_and_keeps_old_files(self):
        create_object(CUBE)
        text = (self.root / "cube_2cm" / "object.toml").read_text()
        with self.assertRaises(ConfigError):
            update_object("cube_2cm", {"shape": {"size": [-1, 1, 1]}})
        with self.assertRaises(ConfigError):
            update_object("cube_2cm", {"id": "other"})
        with self.assertRaises(ConfigError):
            update_object("missing", {"description": "x"})
        self.assertEqual((self.root / "cube_2cm" / "object.toml").read_text(), text)

    def test_delete_and_template_protection(self):
        create_object(CUBE)
        (self.root / "_template").mkdir()
        (self.root / "_template" / "object.toml").write_text("[object]\n")
        self.assertEqual(list_objects(), ["cube_2cm"])  # skips _template
        with self.assertRaises(ConfigError):
            delete_object("_template")
        self.assertTrue((self.root / "_template").is_dir())
        delete_object("cube_2cm")
        self.assertEqual(list_objects(), [])
        self.assertFalse((self.root / "cube_2cm").exists())
        with self.assertRaises(ConfigError):
            delete_object("cube_2cm")

    def test_load_errors(self):
        with self.assertRaises(ConfigError):
            load_object("nothing_here")
        (self.root / "broken").mkdir(parents=True)
        (self.root / "broken" / "object.toml").write_text("this is [not toml")
        with self.assertRaises(SchemaError):
            load_object("broken")
        (self.root / "wrongid").mkdir()
        (self.root / "wrongid" / "object.toml").write_text('[object]\nid = "other"\nkind = "primitive"\n')
        with self.assertRaises(SchemaError) as ctx:
            load_object("wrongid")
        self.assertIn("folder name", str(ctx.exception))

    def test_list_objects_empty_library(self):
        self.assertEqual(list_objects(), [])


class RepoExamplesTests(unittest.TestCase):
    def test_repo_examples_load(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("S2R_OBJECTS_DIR", None)
            ids = library.list_objects()
            for expected in ("cube_2cm", "bowl_small", "tray_small"):
                self.assertIn(expected, ids)
            self.assertNotIn("_template", ids)
            for object_id in ids:
                self.assertEqual(library.load_object(object_id).id, object_id)


if __name__ == "__main__":
    unittest.main()
