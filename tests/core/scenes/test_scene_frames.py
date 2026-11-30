"""Scene frame (V5 §3a): arm base transforms, frame conversions, home vector, two-arm shared region (R-8)."""

import math
import unittest

import numpy as np

from core.arms.spec import load_arm_spec
from core.scenes import ArmInstance, load_scene
from core.scenes.frames import (arm_base_transforms, arm_world_transform, from_arm_frame, home_q, tilt_rotation,
                                to_arm_frame)
from core.tasks.base import Pose
from core.tasks.sampling import in_workspace
from support import FIXTURES_DIR, temp_env

FX_SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"


class TransformTests(unittest.TestCase):
    def test_flat_arm_is_yaw_and_translation(self):
        arm = ArmInstance("a", "so101", position=(1.0, 2.0, 3.0), yaw_deg=90.0, mount_correction_m=(0.1, 0.0, -0.2))
        expected = np.array([[0, -1, 0, 1.1], [1, 0, 0, 2.0], [0, 0, 1, 2.8], [0, 0, 0, 1]], dtype=float)
        np.testing.assert_allclose(arm_world_transform(arm), expected, atol=1e-12)

    def test_tilted_normal_hand_computed(self):
        # Tilt taking +z to +y is a -90 deg turn about x: columns x -> (1,0,0), y -> (0,0,-1), z -> (0,1,0).
        np.testing.assert_allclose(tilt_rotation((0, 1, 0)), [[1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-12)
        # real_setup.robot_rotation is yaw * tilt (Gf: left factor first), i.e. tilt @ yaw for column vectors:
        # the base x axis is yawed to +y and then tilted to -z; the base z axis ends on the table normal.
        arm = ArmInstance("a", "so101", position=(1.0, 2.0, 3.0), yaw_deg=90.0, table_normal=(0.0, 1.0, 0.0),
                          mount_correction_m=(0.1, 0.0, 0.0))
        expected = np.array([[0, -1, 0, 1.1], [0, 0, 1, 2.0], [-1, 0, 0, 3.0], [0, 0, 0, 1]], dtype=float)
        np.testing.assert_allclose(arm_world_transform(arm), expected, atol=1e-12)

    def test_tilt_edge_cases(self):
        np.testing.assert_allclose(tilt_rotation((0, 0, 2)), np.eye(3), atol=1e-12)
        flipped = tilt_rotation((0, 0, -1))
        np.testing.assert_allclose(flipped @ (0, 0, 1), (0, 0, -1), atol=1e-12)
        small = tilt_rotation((-0.001159014, -0.01850508, 0.9998281))
        normal = np.array((-0.001159014, -0.01850508, 0.9998281))
        np.testing.assert_allclose(small @ (0, 0, 1), normal / np.linalg.norm(normal), atol=1e-12)
        self.assertAlmostEqual(abs(np.linalg.det(small)), 1.0)
        with self.assertRaises(ValueError):
            tilt_rotation((0, 0, 0))


class SceneFrameTests(unittest.TestCase):
    def setUp(self):
        with temp_env(S2R_SCENE_DIR=FX_SCENE):
            self.config = load_scene()
        self.transforms = arm_base_transforms(self.config)

    def test_first_arm_is_identity_and_second_is_offset(self):
        self.assertEqual(list(self.transforms), ["left", "right"])
        np.testing.assert_array_equal(self.transforms["left"], np.eye(4))
        # Both arms have yaw 90: same orientation. The right arm stands 0.3 m towards world -y, which is the
        # left base frame's -x (base x is world +y).
        np.testing.assert_allclose(self.transforms["right"][:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(self.transforms["right"][:3, 3], (-0.3, 0.0, 0.0), atol=1e-12)

    def test_one_arm_scene_is_identity(self):
        from core.scenes import build_scene_config
        from pathlib import Path
        arm = {"id": "main", "type": "so101", "position": [1, 2, 3], "yaw_deg": 33.0, "table_normal": [0.1, 0, 1]}
        config = build_scene_config({"kind": "empty_table", "table": {"size_m": [1, 1]}, "arms": [arm]}, Path("/x"))
        np.testing.assert_array_equal(arm_base_transforms(config)["main"], np.eye(4))

    def test_round_trip_for_poses_points_and_matrices(self):
        pose = Pose((0.1, -0.2, 0.3), (0.0, 0.0, math.sin(0.3), math.cos(0.3)))
        for arm_id in ("left", "right"):
            with self.subTest(arm=arm_id):
                back = to_arm_frame(self.config, arm_id, from_arm_frame(self.config, arm_id, pose))
                np.testing.assert_allclose(back.position, pose.position, atol=1e-12)
                np.testing.assert_allclose(np.abs(back.quat_xyzw), np.abs(pose.quat_xyzw), atol=1e-12)
                point = from_arm_frame(self.config, arm_id, (0.1, 0.2, 0.3))
                np.testing.assert_allclose(to_arm_frame(self.config, arm_id, point), (0.1, 0.2, 0.3), atol=1e-12)
                matrix = self.transforms[arm_id]
                np.testing.assert_allclose(to_arm_frame(self.config, arm_id, from_arm_frame(self.config, arm_id, matrix)),
                                           matrix, atol=1e-12)

    def test_right_origin_in_scene_frame_and_unknown_arm(self):
        np.testing.assert_allclose(from_arm_frame(self.config, "right", (0, 0, 0)), (-0.3, 0, 0), atol=1e-12)
        points = from_arm_frame(self.config, "right", np.zeros((4, 3)))
        self.assertEqual(points.shape, (4, 3))
        with self.assertRaises(KeyError):
            to_arm_frame(self.config, "nope", (0, 0, 0))

    def test_home_q_is_both_arms_prefixed_in_scene_order(self):
        q = home_q(self.config)
        names = load_arm_spec("so101")[0]["joints"]["names"]
        self.assertEqual(q.shape, (12,))
        home = {"Rotation": 0.0, "Pitch": -0.5, "Elbow": 0.1, "Wrist_Pitch": 1.2, "Wrist_Roll": 0.0, "Jaw": -0.1}
        expected = [home[name] for name in names]
        np.testing.assert_allclose(q, expected + expected)
        from core.scenes import scene_joint_names
        self.assertEqual(len(scene_joint_names(self.config)[0]), 12)

    def test_home_q_falls_back_to_the_arm_default_for_missing_joints(self):
        from core.scenes import build_scene_config
        from pathlib import Path
        config = build_scene_config({"kind": "empty_table", "table": {"size_m": [1, 1]},
                                     "arms": [{"id": "main", "type": "so101", "position": [0, 0, 0],
                                               "home_joints": {"Pitch": 0.25}}]}, Path("/x"))
        q = home_q(config)
        names = load_arm_spec("so101")[0]["joints"]["names"]
        self.assertEqual(q[names.index("Pitch")], 0.25)
        self.assertEqual(q[names.index("Rotation")], -0.2736)


class SharedRegionTests(unittest.TestCase):
    """Both arms face +x side by side; a region in front of them is reachable by both (handover zone)."""

    def check(self, config):
        workspace = {arm.id: load_arm_spec(arm.type)[0]["workspace"] for arm in config.arms}
        world = {arm.id: arm_world_transform(arm) for arm in config.arms}
        first = np.linalg.inv(world[config.arms[0].id])      # world -> scene frame

        def reachable_by(arm_id, world_xy):
            scene_point = (first @ np.array([world_xy[0], world_xy[1], config.arms[0].position[2], 1.0]))[:3]
            arm_xy = to_arm_frame(config, arm_id, scene_point)[:2]
            return in_workspace(arm_xy, workspace[arm_id])

        centre_y = config.table.get("position", [0.0, 0.0])[1]
        centre = (-0.15, centre_y)
        for arm in config.arms:
            self.assertTrue(reachable_by(arm.id, centre), f"{arm.id} cannot reach {centre}")
        shared = [(x, centre_y + dy) for x in np.arange(-0.2, -0.099, 0.025) for dy in np.arange(-0.04, 0.041, 0.02)
                  if all(reachable_by(arm.id, (x, centre_y + dy)) for arm in config.arms)]
        self.assertGreaterEqual(len(shared), 10)

    def test_two_arm_table(self):
        self.check(load_scene("two_arm_table"))

    def test_fx_two_arm(self):
        with temp_env(S2R_SCENE_DIR=FX_SCENE):
            self.check(load_scene())


if __name__ == "__main__":
    unittest.main()
