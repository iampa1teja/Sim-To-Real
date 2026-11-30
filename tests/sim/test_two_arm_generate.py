"""V5 R-11 / R-12 sim side, without Isaac: the two-arm generate config, the dry-run plan, the runner's wiring and the
action layout of ``IsaacSceneGenEnv`` (checked with stubs; the container smoke is ``check_two_arm_generate.py``)."""

import ast
import contextlib
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core.generate.config import load_generate_config
from core.generate.scene_run import scene_camera_names, scene_feature_names, scene_mapping
from core.scenes import load_scene
from sim.generate import scripted_generate
from support import FIXTURES_DIR, REPO_ROOT, clear_task_cache, temp_env

CONFIG = REPO_ROOT / "configs" / "generate" / "two_arm_smoke.yaml"
FIXTURE_TASKS = FIXTURES_DIR / "tasks" / "two_arm"


class ConfigTests(unittest.TestCase):
    def test_the_smoke_config_selects_the_two_arm_scene_and_task(self):
        cfg = load_generate_config(CONFIG)
        self.assertEqual((cfg.scene, cfg.tasks, cfg.cameras), ("two_arm_table", ("fx2_handover",), True))
        self.assertEqual({k: v for k, v in cfg.quotas["fx2_handover"].__dict__.items()},
                         {"success": 4, "failure": 2, "recovery": 2})
        self.assertTrue(str(cfg.dst_root).startswith("outputs/"), "generated datasets go under the gitignored outputs/")

    def test_the_scene_has_two_arms_and_names_for_twelve_joints_and_three_cameras(self):
        scene = load_scene("two_arm_table")
        names = scene_feature_names(scene)
        self.assertEqual(len(names), 12)
        self.assertEqual((names[0], names[6], names[11]), ("left_shoulder_pan.pos", "right_shoulder_pan.pos", "right_gripper.pos"))
        self.assertEqual(scene_camera_names(scene), ["room", "left_wrist_cam", "right_wrist_cam"])
        self.assertEqual(len(scene_mapping(scene).names), 12)

    def test_the_one_arm_smoke_config_is_untouched(self):
        cfg = load_generate_config(REPO_ROOT / "configs" / "generate" / "smoke.yaml")
        self.assertEqual(len(load_scene(cfg.scene).arms), 1)


class DryRunTests(unittest.TestCase):
    def test_dry_run_prints_a_plan_for_the_two_arm_scene(self):
        with temp_env(S2R_TASKS_DIR=FIXTURE_TASKS):
            clear_task_cache()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = scripted_generate.main(["--config_path", str(CONFIG), "--dry_run"])
            clear_task_cache()
        self.assertEqual(code, 0)
        plan = json.loads(out.getvalue().strip().splitlines()[-1])
        self.assertEqual(plan["task"], "fx2_handover")
        self.assertEqual(plan["quotas"], {"success": 4, "failure": 2, "recovery": 2})
        self.assertGreaterEqual(plan["non_skipped"]["success"], 4)


class WiringTests(unittest.TestCase):
    def test_the_runner_builds_the_scene_env_mapping_features_and_expert(self):
        tree = ast.parse(Path(scripted_generate.__file__).read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for needed in ("IsaacSceneGenEnv", "IsaacGenEnv", "scene_mapping", "scene_feature_names", "dataset_features",
                       "load_scene", "run_generation", "make_expert_factory", "RecorderEpisodeWriter"):
            self.assertIn(needed, names)

    def test_an_attempt_limit_is_a_stop_not_a_failure(self):
        self.assertEqual(scripted_generate._AttemptLimit.progress_status, "stopped")


def fake_resets():
    module = types.ModuleType("sim.envs.mdp.resets")
    module.as_torch = lambda x: x
    return module


class SceneEnvLayoutTests(unittest.TestCase):
    """The action vector of ``IsaacSceneGenEnv`` is the arms' action terms in scene order."""

    def make(self):
        import torch
        from sim.generate.isaac_gen_env import IsaacGenEnv, IsaacSceneGenEnv

        def arm(offset, columns, dim, joints):
            return types.SimpleNamespace(offset=offset, columns=columns, action_dim=dim, joints=slice(*joints),
                                         robot=types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.zeros(1, 6))))
        env = IsaacSceneGenEnv.__new__(IsaacSceneGenEnv)
        env._raw = types.SimpleNamespace(device="cpu")
        env._arms = [arm(0, [0, 1, 2, 3, 4, 5], 6, (0, 6)), arm(6, [5, 4, 3, 2, 1, 0], 6, (6, 12))]   # 2nd arm: permuted
        env._action_dim = 12
        return env, IsaacGenEnv, IsaacSceneGenEnv

    def test_target_tensor_places_each_arms_joints_in_its_own_columns(self):
        env, _, _ = self.make()
        with mock.patch.dict(sys.modules, {"sim.envs.mdp.resets": fake_resets()}):
            target = env._target_tensor(np.arange(12, dtype=np.float64))
        self.assertEqual(tuple(target.shape), (1, 12))
        self.assertEqual(target[0, :6].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(target[0, 6:].tolist(), [11, 10, 9, 8, 7, 6])

    def test_the_scene_env_is_an_isaac_gen_env_with_arm_ids_for_the_fingerprints(self):
        _, one, many = self.make()
        self.assertTrue(issubclass(many, one))
        for method in ("reset", "step", "observe", "render", "close", "set_object_pose"):
            self.assertTrue(callable(getattr(many, method)))

    def test_one_arm_reset_goes_through_the_shared_initial_pose_hook(self):
        _, one, many = self.make()
        self.assertIsNot(one._write_initial_q, many._write_initial_q)
        source = Path(sys.modules[one.__module__].__file__).read_text()
        self.assertIn("ids = self._write_initial_q(spec.initial_q)", source)


if __name__ == "__main__":
    unittest.main()
