"""Entity, prim, term and signal names of a scene (pure Python; no Isaac)."""

import os
import unittest
from pathlib import Path
from unittest import mock

from core.scenes import load_scene
from sim.envs.scene_layout import build_layout

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def fixture_layout(name):
    with mock.patch.dict(os.environ, {"S2R_SCENE_DIR": str(FIXTURES / "scenes" / name)}):
        return build_layout(load_scene(name))


class OneArmLayoutTests(unittest.TestCase):
    def setUp(self):
        self.layout = build_layout(load_scene("rpd_meeting_room"))
        self.arm = self.layout.primary

    def test_v4_entity_and_prim_names(self):
        arm = self.arm
        self.assertFalse(self.layout.multi)
        self.assertEqual((arm.id, arm.prefix, arm.entity), ("main", "", "robot"))
        self.assertEqual(arm.prim_path, "{ENV_REGEX_NS}/Robot")
        self.assertEqual(arm.wrist_entity, "camera_wrist_cam")
        self.assertEqual(arm.wrist_prim_path, "{ENV_REGEX_NS}/Robot/gripper/wrist_cam")
        self.assertEqual(self.layout.scene_frame_entity, "robot")

    def test_v4_term_and_sensor_names(self):
        arm = self.arm
        self.assertEqual(arm.action_term, "joint_positions")
        self.assertEqual((arm.obs_joint_pos, arm.obs_joint_pos_rel, arm.obs_ee_frame_state),
                         ("joint_pos_obs", "joint_pos_rel", "ee_frame_state"))
        self.assertEqual((arm.contact_grasp, arm.contact_fixed), ("contact_grasp", "contact_fixed"))
        self.assertEqual(arm.contact_name("moving", "blue_cube"), "contact_moving_blue_cube")
        self.assertEqual(arm.contact_name("fixed", "blue_cube"), "contact_fixed_blue_cube")
        self.assertEqual(arm.task_contact_name("touch_fixed"), "contact_touch_fixed")
        self.assertEqual(arm.event_name("reset_robot_position"), "reset_robot_position")
        self.assertEqual(arm.joint_names, ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"))
        self.assertEqual(arm.prefixed_joint_names, arm.joint_names)

    def test_signals_are_per_arm_names(self):
        self.assertEqual(self.layout.signal_names, ("holding@main", "grasped@main"))

    def test_room_camera_keeps_realsense_names(self):
        room = self.layout.room_camera
        self.assertEqual((room.name, room.entity), ("realsense_rgb", "camera_realsense_rgb"))
        self.assertEqual(room.prim_path, "{ENV_REGEX_NS}/realsense_camera_rgb")
        self.assertEqual((room.depth_entity, room.depth_prim_path),
                         ("realsense_depth", "{ENV_REGEX_NS}/realsense_camera_depth"))
        self.assertEqual(self.layout.camera_entities, ("camera_realsense_rgb", "camera_wrist_cam"))

    def test_action_dim_is_six(self):
        self.assertEqual(self.layout.action_dim, 6)
        self.assertEqual(self.layout.action_terms, ("joint_positions",))


class TwoArmLayoutTests(unittest.TestCase):
    def check(self, layout):
        left, right = layout.arms
        self.assertTrue(layout.multi)
        self.assertEqual([a.id for a in layout.arms], ["left", "right"])
        self.assertEqual(layout.primary, left)
        self.assertEqual(layout.scene_frame_entity, "left_robot")
        self.assertEqual(layout.action_dim, 12)
        self.assertEqual(layout.action_terms, ("left_joint_positions", "right_joint_positions"))
        self.assertEqual((left.entity, right.entity), ("left_robot", "right_robot"))
        self.assertNotEqual(left.prim_path, right.prim_path)
        self.assertEqual(right.prim_path, "{ENV_REGEX_NS}/right_Robot")
        self.assertEqual(right.wrist_prim_path, "{ENV_REGEX_NS}/right_Robot/gripper/wrist_cam")
        self.assertEqual((right.obs_joint_pos, right.obs_joint_pos_rel, right.obs_ee_frame_state),
                         ("right_joint_pos_obs", "right_joint_pos_rel", "right_ee_frame_state"))
        self.assertEqual((left.contact_grasp, left.contact_fixed), ("left_contact_grasp", "left_contact_fixed"))
        self.assertEqual(right.contact_name("moving", "cube"), "right_contact_moving_cube")
        self.assertEqual((left.contact_arms, right.contact_arms), ("left_contact_arms", "right_contact_arms"))
        self.assertEqual(right.body_paths_expr, "{ENV_REGEX_NS}/right_Robot/.*")
        self.assertEqual(right.prefixed_joint_names[0], "right_Rotation")
        self.assertEqual(right.event_name("reset_robot_position"), "right_reset_robot_position")
        self.assertEqual(layout.signal_names,
                         ("holding@left", "grasped@left", "holding@right", "grasped@right"))
        self.assertEqual(layout.camera_entities,
                         ("camera_room", "camera_left_wrist_cam", "camera_right_wrist_cam"))
        self.assertEqual(len(layout.cameras), 3)
        self.assertEqual(layout.arm("right"), right)
        self.assertEqual(layout.arm_for_entity("left_robot"), left)
        self.assertEqual(layout.camera_for_entity("camera_right_wrist_cam").owner, "right")

    def test_two_arm_table(self):
        self.check(build_layout(load_scene("two_arm_table")))

    def test_fixture_two_arm_scene(self):
        self.check(fixture_layout("fx_two_arm"))

    def test_unknown_arm_raises(self):
        with self.assertRaises(KeyError):
            build_layout(load_scene("two_arm_table")).arm("middle")


if __name__ == "__main__":
    unittest.main()
