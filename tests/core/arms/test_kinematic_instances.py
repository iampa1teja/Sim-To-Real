"""KinematicChain with a base transform: one chain per arm instance, scene-frame fk/ik (V5 §3a, R-10)."""

import unittest

import numpy as np

from core.arms.kinematics import KinematicChain
from core.generate.errors import ConfigError, KinematicsError
from core.scenes import load_scene
from core.scenes.frames import arm_base_transforms, home_q
from support import FIXTURES_DIR, temp_env

FX_SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"


class BaseTransformTests(unittest.TestCase):
    def setUp(self):
        with temp_env(S2R_SCENE_DIR=FX_SCENE):
            self.config = load_scene()
        self.transforms = arm_base_transforms(self.config)
        self.plain = KinematicChain.from_arm("so101")
        self.left = KinematicChain.for_arm_instance(self.config, "left")
        self.right = KinematicChain.for_arm_instance(self.config, "right")
        self.q = home_q(self.config)[:6] + np.array([0.2, 0.1, -0.1, 0.1, 0.3, 0.0])

    def test_default_is_identity_and_unchanged(self):
        np.testing.assert_array_equal(self.plain.base_transform, np.eye(4))
        np.testing.assert_array_equal(self.left.base_transform, np.eye(4))     # first arm = scene frame
        np.testing.assert_array_equal(self.plain.fk(self.q), self.left.fk(self.q))

    def test_fk_is_base_transform_times_local_fk(self):
        for frame in ("tcp", "ee"):
            expected = self.transforms["right"] @ self.plain.fk(self.q, frame)
            np.testing.assert_allclose(self.right.fk(self.q, frame), expected, atol=1e-12)
        self.assertNotEqual(self.right.fk_pose(self.q).position, self.left.fk_pose(self.q).position)
        poses = self.right.link_poses(self.q)
        local = self.plain.link_poses(self.q)
        for link in local:
            np.testing.assert_allclose(poses[link], self.transforms["right"] @ local[link], atol=1e-12)

    def test_jacobian_is_in_the_scene_frame(self):
        step = 1e-6
        jac = self.right.jacobian(self.q)
        for i in range(5):
            shifted = self.q.copy()
            shifted[i] += step
            numeric = (self.right.fk(shifted)[:3, 3] - self.right.fk(self.q)[:3, 3]) / step
            np.testing.assert_allclose(jac[:3, i], numeric, atol=1e-4)

    def test_ik_reaches_a_scene_frame_target_and_fk_returns_it(self):
        target_q = self.q
        target = self.right.fk_pose(target_q)                      # a scene-frame pose the right arm can reach
        seed = home_q(self.config)[6:]
        result = self.right.ik(target, seed)
        self.assertTrue(result.success, result)
        achieved = self.right.fk_pose(result.q)
        self.assertLess(np.linalg.norm(np.subtract(achieved.position, target.position)), 2e-4)

    def test_same_target_through_the_other_arm_is_a_different_arm_frame_problem(self):
        target = self.right.fk_pose(self.q)
        in_right = np.linalg.inv(self.transforms["right"]) @ self.right.fk(self.q)
        in_left = np.linalg.inv(self.transforms["left"]) @ self.right.fk(self.q)
        np.testing.assert_allclose(in_right, self.plain.fk(self.q), atol=1e-12)
        np.testing.assert_allclose(in_left, self.transforms["right"] @ self.plain.fk(self.q), atol=1e-12)
        self.assertGreater(np.linalg.norm(in_left[:3, 3] - in_right[:3, 3]), 0.25)
        result = self.left.ik(target, home_q(self.config)[:6])
        if result.success:                                          # reachable by the left arm too: FK agrees
            self.assertLess(np.linalg.norm(np.subtract(self.left.fk_pose(result.q).position, target.position)), 5e-4)
            self.assertGreater(np.linalg.norm(result.q - self.q), 1e-3)
        else:
            self.assertGreater(result.position_error_m, 5e-4)
        # The left chain's answer for the right chain's own joint vector is the plain chain's, not the right's.
        self.assertGreater(np.linalg.norm(self.left.fk(self.q)[:3, 3] - self.right.fk(self.q)[:3, 3]), 0.25)

    def test_invalid_base_transform_and_unknown_arm(self):
        for bad in (np.eye(3), np.diag([2.0, 1.0, 1.0, 1.0]), np.full((4, 4), np.nan)):
            with self.subTest(bad=bad), self.assertRaises((ConfigError, KinematicsError)):
                KinematicChain.from_arm("so101", base_transform=bad)
        with self.assertRaises(ConfigError):
            KinematicChain.for_arm_instance(self.config, "nope")
        self.assertIsInstance(self.plain.set_base_transform(self.transforms["right"]), KinematicChain)
        np.testing.assert_allclose(self.plain.base_transform, self.transforms["right"])
        self.plain.set_base_transform(None)
        np.testing.assert_array_equal(self.plain.base_transform, np.eye(4))


if __name__ == "__main__":
    unittest.main()
