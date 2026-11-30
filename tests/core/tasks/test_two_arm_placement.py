"""R-8 acceptance: per-arm object placement and both arms at home; 1,000 sampled starts all reachable by their arm."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from core.arms.kinematics import IKWeights, KinematicChain
from core.arms.spec import load_arm_spec
from core.scenes import load_scene
from core.scenes.frames import home_q, to_arm_frame
from core.tasks.base import Pose, load_task_spec
from core.tasks.sampling import in_workspace
from support import FIXTURES_DIR, clear_task_cache, temp_env

SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"
TASKS = FIXTURES_DIR / "tasks" / "two_arm"
STARTS = 1000


class TwoArmPlacementAcceptance(unittest.TestCase):
    def test_1000_starts_are_inside_and_reachable_by_the_giver(self):

        clear_task_cache()
        with temp_env(S2R_SCENE_DIR=SCENE, S2R_TASKS_DIR=TASKS):
            config = load_scene()
            spec = load_task_spec("fx2_handover")
            workspace = load_arm_spec("so101")[0]["workspace"]
            giver = KinematicChain.for_arm_instance(config, "left")
            seed_q = home_q(config)[:6]
            approach_axis = np.asarray(load_arm_spec("so101")[0]["kinematics"]["approach_axis"], dtype=float)
            down = Rotation.align_vectors([[0, 0, -1]], [approach_axis])[0].as_quat()
            sampler_calls = []
            accepted = {}                                   # last accepted IK solution per approach position

            def reach_fn(pose, arm_id):
                """The sampler's reach check: the arm's chain reaches the grasp approach pose, tool pointing down."""
                sampler_calls.append(arm_id)
                target = Pose(pose.position, tuple(down))
                result = giver.ik(target, seed_q, weights=IKWeights(roll=0.0))
                if result.success:
                    accepted[tuple(round(v, 9) for v in pose.position)] = result.q
                return result.success

            from core.tasks.loader import load_task
            task = load_task("fx2_handover")
            reached = inside = 0
            for seed in range(STARTS):
                start = task.sample_episode_start(np.random.default_rng(seed), reach_fn=reach_fn,
                                                  home_q=tuple(home_q(config)), scene_config=config)
                cube = start.objects["cube"].pose.position
                xy = to_arm_frame(config, "left", cube)[:2]
                inside += bool(in_workspace(xy, workspace))
                approach = (cube[0], cube[1], cube[2] + 0.06)
                q = accepted.get(tuple(round(v, 9) for v in approach))
                # Independent check of the accepted solution: forward kinematics lands on the approach point.
                reached += bool(q is not None and np.linalg.norm(giver.fk(q)[:3, 3] - approach) <= 5e-4)
                self.assertEqual(start.initial_q, tuple(float(v) for v in home_q(config)))
            self.assertEqual(inside, STARTS)
            self.assertEqual(reached, STARTS)
            self.assertEqual(set(sampler_calls), {"left"})
            self.assertGreaterEqual(len(sampler_calls), STARTS)

    def test_starts_differ_per_seed_and_are_deterministic(self):
        clear_task_cache()
        with temp_env(S2R_SCENE_DIR=SCENE, S2R_TASKS_DIR=TASKS):
            from core.tasks.loader import load_task
            task = load_task("fx2_handover")
            poses = [task.sample_episode_start(np.random.default_rng(s)).objects["cube"].pose.position
                     for s in (0, 1, 0)]
            self.assertEqual(poses[0], poses[2])
            self.assertNotEqual(poses[0], poses[1])

    def test_both_arms_at_home(self):
        with temp_env(S2R_SCENE_DIR=SCENE):
            config = load_scene()
            q = home_q(config)
            self.assertEqual(q.shape, (12,))
            names = load_arm_spec("so101")[0]["joints"]["names"]
            for slot, arm in enumerate(config.arms):
                arm_q = q[6 * slot:6 * slot + 6]
                np.testing.assert_allclose(arm_q, [arm.home_joints[n] for n in names])
                chain = KinematicChain.for_arm_instance(config, arm.id)
                self.assertTrue(np.all(arm_q >= chain.lower) and np.all(arm_q <= chain.upper), arm.id)


if __name__ == "__main__":
    unittest.main()
