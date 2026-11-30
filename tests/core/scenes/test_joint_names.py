"""Prefixed joint names of one- and two-arm scenes (R-5)."""

import unittest
from pathlib import Path

from core.arms.spec import load_arm_spec
from core.generate.errors import ConfigError
from core.scenes import arm_joint_names, load_scene, scene_joint_names
from core.scenes.config import build_scene_config
from support import FIXTURES_DIR, temp_env

SO101 = load_arm_spec("so101")[0]
EXPECTED_LEROBOT = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def config_with(ids, arm_type="so101"):
    arms = [{"id": i, "type": arm_type, "position": [0.0, 0.0, 0.0]} for i in ids]
    return build_scene_config({"name": "t", "kind": "empty_table", "table": {"size_m": [1, 1]}, "arms": arms},
                              Path("/x"))


class JointNamesTests(unittest.TestCase):
    def test_one_arm_names_are_unprefixed(self):
        usd, lerobot = scene_joint_names(load_scene("rpd_meeting_room"))
        self.assertEqual(usd, list(SO101["joints"]["names"]))
        self.assertEqual(lerobot, EXPECTED_LEROBOT)

    def test_two_arm_table_has_twelve_unique_prefixed_names(self):
        config = load_scene("two_arm_table")
        usd, lerobot = scene_joint_names(config)
        self.assertEqual(len(usd), 12)
        self.assertEqual(len(set(usd)), 12)
        self.assertEqual(len(set(lerobot)), 12)
        self.assertEqual(lerobot[0], "left_shoulder_pan")
        self.assertEqual(lerobot[-1], "right_gripper")
        self.assertEqual(lerobot, [p + n for p in ("left_", "right_") for n in EXPECTED_LEROBOT])
        self.assertEqual(usd[0], "left_Rotation")
        self.assertEqual(usd[-1], "right_Jaw")

    def test_fx_two_arm_fixture(self):
        with temp_env(S2R_SCENE_DIR=FIXTURES_DIR / "scenes" / "fx_two_arm"):
            usd, lerobot = scene_joint_names(load_scene())
        self.assertEqual(len(set(lerobot)), 12)
        self.assertEqual(len(set(usd)), 12)

    def test_arm_joint_names_rows(self):
        rows = arm_joint_names(load_scene("two_arm_table"))
        self.assertEqual([r[0] for r in rows], ["left", "right"])
        self.assertEqual(rows[1][2][0], "right_shoulder_pan")
        self.assertEqual(rows[0][1][5], "left_Jaw")

    def test_arm_specs_can_be_passed_in(self):
        fake = {"joints": {"names": ["a", "b"]}, "lerobot": {"names": ["x", "y"]}}
        rows = arm_joint_names(config_with(["l", "r"], "so101"),
                               arm_specs={"so101": fake})
        self.assertEqual(rows, [("l", ["l_a", "l_b"], ["l_x", "l_y"]), ("r", ["r_a", "r_b"], ["r_x", "r_y"])])

    def test_duplicate_prefixed_names_raise(self):
        # ids "a" and "a_b": "a_" + "b_c" == "a_b_" + "c"
        fake = {"joints": {"names": ["b_c", "c"]}, "lerobot": {"names": ["b_c", "c"]}}
        with self.assertRaises(ConfigError) as caught:
            scene_joint_names(config_with(["a", "a_b"]), arm_specs={"so101": fake})
        self.assertIn("duplicate", str(caught.exception))

    def test_duplicate_within_arm_spec_raises(self):
        fake = {"joints": {"names": ["a", "a"]}, "lerobot": {"names": ["x", "y"]}}
        with self.assertRaises(ConfigError):
            scene_joint_names(config_with(["only"]), arm_specs={"so101": fake})


if __name__ == "__main__":
    unittest.main()
