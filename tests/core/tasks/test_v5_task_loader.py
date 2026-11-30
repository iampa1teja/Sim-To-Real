"""v5 step 1A: task folders without __init__.py / env_cfg.py are built by the loader from task.toml."""

import dataclasses
import unittest
from pathlib import Path

from core.generate.errors import ConfigError
from core.generate.specs import validate_physics
from core.tasks.base import TaskSpec, available_tasks, load_task_spec
from core.tasks.generic import GenericTask
from core.tasks.loader import load_task
from core.tasks.modes import ModeTask
from support import FIXTURES_DIR, REPO_ROOT, clear_task_cache, sandbox, temp_env

FIXTURES = FIXTURES_DIR / "tasks" / "generation"
REPO_TASKS = REPO_ROOT / "tasks"


def _write(root: Path, name: str, toml: str) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text(toml)


MINIMAL = """[task]
name = "fx_v5_min"
[task.variants]
teleop = "generic"
generate = "generic"
[task.objects.cube]
size = [0.02, 0.02, 0.02]
"""


class RepoTasksLoad(unittest.TestCase):
    def test_every_task_folder_loads_with_expected_class(self):
        names = sorted(p.name for p in REPO_TASKS.iterdir() if (p / "task.toml").is_file())
        self.assertEqual(len(names), 18)
        for name in names:
            with self.subTest(task=name):
                task = load_task(name)
                if name == "pick_place_cube":
                    self.assertEqual(type(task).__name__, "PickPlaceTask")
                elif name == "stack_cubes":
                    self.assertIs(type(task), ModeTask)
                else:
                    self.assertIs(type(task), GenericTask)
                self.assertEqual(task.name, name)

    def test_boilerplate_files_are_gone(self):
        for folder in REPO_TASKS.iterdir():
            if folder.name == "pick_place_cube" or not (folder / "task.toml").is_file():
                continue
            with self.subTest(task=folder.name):
                self.assertFalse((folder / "__init__.py").exists())
                self.assertFalse((folder / "env_cfg.py").exists())

    def test_variants_are_generic_except_pick_place_cube(self):
        for name in available_tasks():
            spec = load_task_spec(name)
            for variant, target in spec.variants.items():
                with self.subTest(task=name, variant=variant):
                    if name == "pick_place_cube":
                        self.assertEqual(target, f"env_cfg:apply_{variant}")
                    else:
                        self.assertEqual(target, "generic")


class EntryPoint(unittest.TestCase):
    def test_generic_resolves_to_generic_task_cfg(self):
        spec = load_task_spec("stack_bowls")
        self.assertEqual(spec.entry_point("teleop"), "sim.envs.generic_task_cfg:apply_teleop")
        self.assertEqual(spec.entry_point("generate"), "sim.envs.generic_task_cfg:apply_generate")

    def test_relative_target_keeps_task_package_meaning(self):
        spec = load_task_spec("pick_place_cube")
        self.assertEqual(spec.entry_point("generate"), "s2r_tasks.pick_place_cube.env_cfg:apply_generate")

    def test_unknown_variant_still_raises(self):
        with self.assertRaises(KeyError):
            load_task_spec("stack_bowls").entry_point("nope")


class FolderWithOnlyToml(unittest.TestCase):
    def test_task_toml_only_folder_loads(self):
        with sandbox() as box:
            toml = (FIXTURES / "fx7_reach" / "task.toml").read_text().replace("fx7_reach", "fx_v5_min")
            _write(box.tasks, "fx_v5_min", toml)
            clear_task_cache()
            with temp_env(S2R_TASKS_DIR=box.tasks):
                task = load_task("fx_v5_min")
                self.assertIs(type(task), GenericTask)
                self.assertEqual(sorted(p.name for p in (box.tasks / "fx_v5_min").iterdir()), ["task.toml"])
                self.assertEqual(task.spec.entry_point("teleop"), "sim.envs.generic_task_cfg:apply_teleop")
        clear_task_cache()

    def test_modes_table_selects_mode_task(self):
        self.assertTrue(load_task_spec("stack_cubes").raw["modes"])
        self.assertFalse(load_task_spec("stack_two_cubes").raw.get("modes"))


class NewKeys(unittest.TestCase):
    def test_repo_values_parse(self):
        self.assertEqual(load_task_spec("stack_cubes").raw["teleop"], {"slot_colors": "palette"})
        self.assertEqual(load_task_spec("stack_two_cubes").raw["teleop"], {"slot_colors": "palette"})
        self.assertEqual(load_task_spec("stack_bowls").raw["physics"]["njmax"], 768)
        self.assertEqual(load_task_spec("prim_touch_object").raw["contact_sensors"], {"touch_fixed": {"link": "ee"}})

    def test_bowl_physics_still_validates_with_scalar(self):
        validate_physics(load_task_spec("stack_bowls"))

    def _spec_with(self, extra: str) -> TaskSpec:
        with sandbox() as box:
            _write(box.tasks, "fx_v5_bad", MINIMAL.replace("fx_v5_min", "fx_v5_bad") + extra)
            with temp_env(S2R_TASKS_DIR=box.tasks):
                return load_task_spec("fx_v5_bad")

    def test_bad_njmax_values_raise(self):
        spec = self._spec_with("[task.physics]\nnjmax = 1\n")
        for value in (0, -3, 1.5, "768", True):
            with self.subTest(value=value):
                bad = dataclasses.replace(spec, raw={**spec.raw, "physics": {"njmax": value}})
                with self.assertRaises(ConfigError):
                    validate_physics(bad)

    def test_bad_njmax_in_toml_raises_at_load(self):
        with self.assertRaises(ConfigError):
            self._spec_with("[task.physics]\nnjmax = 0\n")

    def test_unknown_physics_scalar_still_raises(self):
        spec = self._spec_with("[task.physics]\nnjmax = 8\n")
        bad = dataclasses.replace(spec, raw={**spec.raw, "physics": {"njmax": 8, "other": 3}})
        with self.assertRaises(ConfigError):
            validate_physics(bad)

    def test_bad_teleop_raises(self):
        for extra in ('[task.teleop]\nslot_colors = "rainbow"\n', '[task.teleop]\nfoo = 1\n',
                      '[task.teleop]\nslot_colors = "palette"\n'):
            with self.subTest(extra=extra):
                with self.assertRaises(ConfigError):
                    self._spec_with(extra)

    def test_bad_contact_sensors_raise(self):
        for extra in ('[task.contact_sensors.t]\nlink = 3\n', '[task.contact_sensors.t]\nlink = ""\n',
                      '[task.contact_sensors.t]\nother = "ee"\n', '[task.contact_sensors.t]\n'):
            with self.subTest(extra=extra):
                with self.assertRaises(ConfigError):
                    self._spec_with(extra)

    def test_good_contact_sensor_parses(self):
        spec = self._spec_with('[task.contact_sensors.t]\nlink = "moving_jaw"\n')
        self.assertEqual(spec.raw["contact_sensors"], {"t": {"link": "moving_jaw"}})


if __name__ == "__main__":
    unittest.main()
