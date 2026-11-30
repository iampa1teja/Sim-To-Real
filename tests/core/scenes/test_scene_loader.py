"""load_scene / load_setup / legacy conversion / R-4 (scene.toml is the only source)."""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.generate.errors import ConfigError
from core.scenes import (available_scenes, legacy_setup, load_scene, load_scene_spec, load_setup, scene_dir,
                         setup_path, _generation_table_height)
from support import FIXTURES_DIR, REPO_ROOT, copy_fixture, temp_env

GOLDEN = FIXTURES_DIR / "golden" / "rpd_meeting_room_real_setup.json"
REAL_SETUP_PY = REPO_ROOT / "src" / "sim" / "scene" / "real_setup.py"


def without_nulls(value):
    if isinstance(value, dict):
        return {k: without_nulls(v) for k, v in value.items() if v is not None}
    return value


def scene_toml(arms="", head='kind = "empty_table"', table='[scene.table]\nsize_m = [1.0, 1.0]\n'):
    return f'[scene]\nname = "t"\n{head}\n\n{table}\n{arms}\n'


GOOD_ARM = '[[scene.arms]]\nid = "main"\ntype = "so101"\nposition = [0.0, 0.0, 0.0]\n'


class RpdMeetingRoomTests(unittest.TestCase):
    def test_loads_as_one_arm_main_with_empty_prefix(self):
        config = load_scene("rpd_meeting_room")
        self.assertEqual(config.kind, "scanned_room")
        self.assertEqual([a.id for a in config.arms], ["main"])
        self.assertEqual(config.arms[0].prefix, "")
        self.assertEqual(config.arms[0].type, "so101")
        self.assertEqual(config.arms[0].table_z_m, 0.02179)
        self.assertEqual(config.env_cfg, "sim.envs.scene_env_cfg:SceneEnvCfg")

    def test_legacy_setup_equals_golden_without_nulls(self):
        golden = without_nulls(json.loads(GOLDEN.read_text()))
        self.assertEqual(legacy_setup(load_scene("rpd_meeting_room")), golden)
        self.assertEqual(load_setup("rpd_meeting_room"), golden)

    def test_load_setup_returns_a_fresh_dict_each_time(self):
        first = load_setup()
        first["robot"]["position"][0] = 99.0
        self.assertNotEqual(load_setup()["robot"]["position"][0], 99.0)

    def test_null_valued_keys_are_absent(self):
        setup = load_setup()
        self.assertNotIn("knots", setup["realsense"]["response"]["lut"])
        self.assertNotIn("cx", setup["wrist"]["response"]["vignette"])

    def test_no_real_setup_json_in_the_scene_folder(self):
        self.assertFalse((scene_dir("rpd_meeting_room") / "real_setup.json").exists())
        self.assertEqual(setup_path("rpd_meeting_room").name, "scene.toml")

    def test_generation_table_height_from_arm_instance(self):
        self.assertEqual(_generation_table_height("rpd_meeting_room", "so101"), 0.02179)
        self.assertEqual(_generation_table_height("rpd_meeting_room", "other_arm", 1.5), 1.5)

    def test_raw_scene_spec_still_available(self):
        self.assertEqual(load_scene_spec("rpd_meeting_room")["generation_mjwarp_impratio"], 10.0)


class LegacyScenesTests(unittest.TestCase):
    def test_fx_scene_json_only_loads_as_one_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy_fixture("scenes/fx_scene", tmp)
            with temp_env(S2R_SCENE_DIR=Path(tmp) / "scenes" / "fx_scene", S2R_ARM=None):
                config = load_scene()
                self.assertEqual([a.id for a in config.arms], ["main"])
                self.assertEqual(config.arms[0].type, "so101")
                self.assertEqual(config.arms[0].prefix, "")
                original = json.loads((Path(tmp) / "scenes" / "fx_scene" / "real_setup.json").read_text())
                self.assertEqual(load_setup(), original)
                self.assertIn("arms", config.extra["legacy_setup_extra"])

    def test_legacy_scene_with_robot_cameras_and_table_height(self):
        setup = {"robot": {"position": [1, 2, 3], "yaw_degrees": 10, "table_normal": [0, 0, 1],
                           "joint_positions": {"j": 0.5}},
                 "realsense": {"position": [0, 0, 1], "target": [0, 0, 0]},
                 "wrist": {"focal_length": 18.0}, "sim_joint_mapping": {"j": {"joint_min": -1, "joint_max": 1}},
                 "runtime_joint_limits": {"j": {"joint_min": -1, "joint_max": 1}}, "object_materials": {},
                 "unknown_key": {"a": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "real_setup.json").write_text(json.dumps(setup))
            (folder / "scene.toml").write_text('[scene]\nsetup = "real_setup.json"\n[scene.generation_table_z_m]\n'
                                               'so101 = 0.03\n')
            with temp_env(S2R_SCENE_DIR=folder, S2R_ARM=None):
                config = load_scene()
                self.assertEqual(config.arms[0].position, (1.0, 2.0, 3.0))
                self.assertEqual(config.arms[0].home_joints, {"j": 0.5})
                self.assertEqual(config.arms[0].table_z_m, 0.03)
                self.assertEqual(config.cameras["room"]["target"], [0, 0, 0])
                self.assertEqual(config.arms[0].wrist_camera, {"focal_length": 18.0})
                self.assertEqual(load_setup(), setup)
                self.assertEqual(_generation_table_height(None, "so101"), 0.03)

    def test_empty_folder_without_scene_toml_or_json_is_a_one_arm_scene(self):
        with tempfile.TemporaryDirectory() as tmp, temp_env(S2R_SCENE_DIR=tmp):
            self.assertEqual(len(load_scene().arms), 1)
            self.assertEqual(load_setup(), {})


class TwoArmScenesTests(unittest.TestCase):
    def check_two_arm(self, config):
        self.assertEqual([a.id for a in config.arms], ["left", "right"])
        left, right = config.arms
        self.assertEqual((left.prefix, right.prefix), ("left_", "right_"))
        centre_y = config.table.get("position", [0.0, 0.0])[1]
        self.assertAlmostEqual(left.position[1], 2 * centre_y - right.position[1])
        self.assertEqual(left.position[0], right.position[0])
        self.assertEqual(left.position[2], right.position[2])
        self.assertEqual(left.yaw_deg, right.yaw_deg)             # both face +x (mirror rule: -yaw - 2 * forward)
        self.assertEqual(left.home_joints, right.home_joints)
        self.assertNotEqual(left.position, right.position)

    def test_two_arm_table(self):
        config = load_scene("two_arm_table")
        self.assertEqual(config.kind, "empty_table")
        self.assertEqual(config.table["height_m"], 0.75)
        self.assertEqual(sorted(config.table["size_m"]), [0.8, 1.2])
        self.check_two_arm(config)
        self.assertEqual(config.arms[0].home_joints["Pitch"], -0.6109)
        self.assertIn("calibration", config.arms[0].wrist_camera)
        self.assertEqual(list(config.cameras), ["room"])

    def test_fx_two_arm_fixture(self):
        with temp_env(S2R_SCENE_DIR=FIXTURES_DIR / "scenes" / "fx_two_arm"):
            config = load_scene()
            self.check_two_arm(config)
            self.assertEqual(config.arms[0].yaw_deg, 90.0)
            self.assertEqual(config.arms[0].table_z_m, 0.01)          # explicit key on the mirrored arm wins

    def test_load_setup_on_two_arm_scene_raises(self):
        with self.assertRaises(ConfigError) as caught:
            load_setup("two_arm_table")
        self.assertIn("2 arms", str(caught.exception))
        self.assertIn("load_scene", str(caught.exception))


class ValidationTests(unittest.TestCase):
    def load_text(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "scene.toml").write_text(text)
            with temp_env(S2R_SCENE_DIR=tmp):
                return load_scene()

    def assert_error(self, text, *keys):
        with self.assertRaises(ConfigError) as caught:
            self.load_text(text)
        for key in keys:
            self.assertIn(key, str(caught.exception))

    def test_good_minimal_scene_loads(self):
        config = self.load_text(scene_toml(GOOD_ARM))
        self.assertEqual(config.arms[0].id, "main")

    def test_duplicate_id(self):
        self.assert_error(scene_toml(GOOD_ARM * 2), "id")

    def test_unknown_arm_type(self):
        self.assert_error(scene_toml(GOOD_ARM.replace("so101", "nope")), "type", "nope")

    def test_scanned_room_without_room_usd(self):
        self.assert_error(scene_toml(GOOD_ARM, head='kind = "scanned_room"'), "room_usd")

    def test_bad_vector(self):
        self.assert_error(scene_toml(GOOD_ARM.replace("[0.0, 0.0, 0.0]", "[0.0, 1.0]")), "position")

    def test_home_joint_not_in_arm_type(self):
        self.assert_error(scene_toml(GOOD_ARM + "[scene.arms.home_joints]\nBogus = 0.1\n"), "home_joints.Bogus")


class AvailableScenesTests(unittest.TestCase):
    def test_skips_underscore_templates(self):
        names = available_scenes()
        self.assertNotIn("_template", names)
        self.assertTrue((REPO_ROOT / "scenes" / "_template" / "scene.toml").is_file())
        self.assertIn("rpd_meeting_room", names)
        self.assertIn("two_arm_table", names)

    def test_custom_root_and_folders_without_scene_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, has_toml in (("a", True), ("_b", True), ("c", False)):
                (Path(tmp) / name).mkdir()
                if has_toml:
                    (Path(tmp) / name / "scene.toml").write_text("[scene]\n")
            self.assertEqual(available_scenes(tmp), ["a"])

    def test_template_scene_loads(self):
        with temp_env(S2R_SCENE_DIR=REPO_ROOT / "scenes" / "_template"):
            config = load_scene()
        self.assertEqual(config.kind, "empty_table")
        self.assertEqual(config.arms[0].id, "main")


class NoHardCodedSceneValuesTests(unittest.TestCase):
    """R-4: a scene value removed from code still loads from scene.toml."""

    def test_real_setup_py_has_no_scene_literals(self):
        source = REAL_SETUP_PY.read_text()
        self.assertNotIn("digital_twin", source)
        self.assertNotIn("real_setup.json", source)
        numbers = {node.value for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Constant) and isinstance(node.value, float)}
        for literal in (0.996801706, 0.079914694, 0.00263459):
            self.assertNotIn(literal, numbers)

    def test_room_usd_and_long_axis_come_from_the_scene_toml(self):
        text = (REPO_ROOT / "scenes" / "rpd_meeting_room" / "scene.toml").read_text()
        self.assertEqual(load_scene("rpd_meeting_room").room_usd, "usd/digital_twin.usdz")
        changed = text.replace('room_usd = "usd/digital_twin.usdz"', 'room_usd = "usd/other_room.usdz"')
        changed = changed.replace("table_long_axis = [0.996801706, 0.079914694, 0.00263459]",
                                  "table_long_axis = [0.0, 1.0, 0.0]")
        self.assertNotEqual(changed, text)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "scene.toml").write_text(changed)
            with temp_env(S2R_SCENE_DIR=tmp):
                config = load_scene()
                self.assertEqual(config.room_usd_path, Path(tmp) / "usd" / "other_room.usdz")
                self.assertEqual(config.room_camera["table_long_axis"], [0.0, 1.0, 0.0])
                self.assertNotIn("table_long_axis", load_setup()["realsense"])

    def test_scene_values_have_no_python_fallback(self):
        # An empty scene (no scene.toml, no JSON) yields no room usd: nothing is invented in code.
        with tempfile.TemporaryDirectory() as tmp, temp_env(S2R_SCENE_DIR=tmp):
            self.assertIsNone(load_scene().room_usd_path)


class ArmPassedInTests(unittest.TestCase):
    """V5 section 3: joint_limits / joint_calibration / recording_alignment take arm= and scene=."""

    def test_runtime_joint_limits(self):
        from core.arms.joint_limits import runtime_joint_limits
        default = runtime_joint_limits()
        self.assertEqual(runtime_joint_limits(arm="so101", scene="rpd_meeting_room"), default)
        self.assertEqual(set(default), {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
                                        "gripper"})

    def test_joint_calibration(self):
        from core.arms import joint_calibration as jc
        constants = jc.arm_constants("so101")
        self.assertEqual(constants.gripper_joint, "gripper")
        self.assertEqual(jc.arm_constants().follower_joints, constants.follower_joints)
        params = jc.sim_mapping_parameters(scene="rpd_meeting_room")
        self.assertEqual(set(params), {"gripper_closed_degrees", "gripper_contact_units",
                                       "wrist_roll_zero_offset_degrees"})
        source = load_setup("rpd_meeting_room")["sim_joint_mapping_source"]
        derived = jc.follower_mapping_from_calibration(source["joints"], arm="so101",
                                                       **jc.sim_mapping_parameters(source))
        self.assertEqual(derived, load_setup("rpd_meeting_room")["sim_joint_mapping"])
        self.assertEqual(jc.FOLLOWER_JOINTS, constants.follower_joints)         # lazy module constant still works

    def test_resolve_calibration_and_recording_contract(self):
        from core.arms.joint_calibration import resolve_calibration
        from core.utils.recording_alignment import recording_contract
        environ = {}
        selection = resolve_calibration(environ=environ, arm="so101", scene="rpd_meeting_room")
        self.assertEqual(selection.mapping, load_setup("rpd_meeting_room")["sim_joint_mapping"])
        self.assertTrue(selection.provenance["real_setup"]["path"].endswith("scene.toml"))
        with patch.dict(os.environ, clear=False):
            for name in ("SO101_FOLLOWER_CALIBRATION", "SO101_LEADER_CALIBRATION"):
                os.environ.pop(name, None)
            contract = recording_contract(follower_id="f", leader_id="l", arm="so101", scene="rpd_meeting_room")
        self.assertEqual(contract["synced_joints"][0], "shoulder_pan")
        self.assertEqual(contract, recording_contract(follower_id="f", leader_id="l"))


if __name__ == "__main__":
    unittest.main()
