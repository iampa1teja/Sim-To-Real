"""Task arm roles, arm references, per-arm placement and the per-arm held predicate (V5 §3a, R-7/R-8/R-9)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.generate.errors import ConfigError
from core.scenes import load_scene
from core.scenes.frames import arm_base_transforms
from core.tasks.base import CheckContext, ObjectSpec, StepState, load_task_spec, resolve_arm
from core.tasks.generic import PREDICATES
from core.tasks.loader import load_task
from core.tasks.sampling import in_workspace, sample_start
from support import FIXTURES_DIR, clear_task_cache, temp_env
from support.factories import make_pose

TASKS = FIXTURES_DIR / "tasks" / "two_arm"
FX_SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"


def task_toml(extra="", place_arm="@giver", roles='giver = "left"\nreceiver = "right"'):
    text = (TASKS / "fx2_handover" / "task.toml").read_text()
    text = text.replace('giver = "left"\nreceiver = "right"', roles)
    text = text.replace('arm = "@giver"                  #', f'arm = "{place_arm}"  #')
    return text + extra


class WithTasksDir(unittest.TestCase):
    def write(self, text):
        folder = Path(self._tmp.name) / "fx2_handover"
        folder.mkdir(exist_ok=True)
        (folder / "task.toml").write_text(text)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.env = temp_env(S2R_TASKS_DIR=self._tmp.name, S2R_SCENE_DIR=FX_SCENE)
        self.env.__enter__()
        self.addCleanup(self.env.__exit__, None, None, None)
        clear_task_cache()
        self.addCleanup(clear_task_cache)


class ArmRoleParsingTests(WithTasksDir):
    def test_fixture_loads_with_roles(self):
        self.write(task_toml())
        spec = load_task_spec("fx2_handover")
        self.assertEqual(spec.arm_roles, {"giver": "left", "receiver": "right"})
        self.assertEqual(spec.raw["start"]["place"]["bar"]["arm"], "@giver")

    def test_task_without_roles_has_none(self):
        with temp_env(S2R_TASKS_DIR=FIXTURES_DIR / "tasks" / "basic"):
            self.assertEqual(load_task_spec("fx_pick").arm_roles, {})

    def test_bad_roles_and_references_raise_at_load(self):
        cases = {
            "undeclared role": task_toml(place_arm="@nobody"),
            "not an arm id": task_toml(place_arm="Left Arm"),
            "role name": task_toml(roles='giver = "left"\n"bad role" = "right"'),
            "role value": task_toml(roles='giver = 3'),
            "role value id": task_toml(roles='giver = "Left"'),
        }
        for label, text in cases.items():
            with self.subTest(label):
                self.write(text)
                with self.assertRaises(ConfigError):
                    load_task_spec("fx2_handover")

    def test_literal_arm_id_and_region_default(self):
        self.write(task_toml(place_arm="right"))
        self.assertEqual(load_task_spec("fx2_handover").raw["start"]["place"]["bar"]["arm"], "right")

    def test_held_arm_must_resolve(self):
        self.write(task_toml().replace('arm = "@giver"\n\n[task.checks.receiver_holding]', 'arm = "@ghost"\n\n[task.checks.receiver_holding]'))
        with self.assertRaises(ConfigError):
            load_task("fx2_handover")

    def test_arm_key_only_on_held(self):
        self.write(task_toml().replace('check = "object_lifted"', 'check = "object_lifted"\narm = "@giver"'))
        with self.assertRaises(ConfigError):
            load_task("fx2_handover")


class ResolveArmTests(WithTasksDir):
    def setUp(self):
        super().setUp()
        self.write(task_toml())
        self.spec = load_task_spec("fx2_handover")
        self.config = load_scene()

    def test_roles_literals_and_default(self):
        self.assertEqual(resolve_arm(self.spec, "@giver", self.config), "left")
        self.assertEqual(resolve_arm(self.spec, "@receiver", self.config), "right")
        self.assertEqual(resolve_arm(self.spec, "right", self.config), "right")
        self.assertEqual(resolve_arm(self.spec, None, self.config), "left")          # first arm
        self.assertEqual(resolve_arm(self.spec, "@giver"), "left")                   # scene from the environment

    def test_unknown_role_or_arm(self):
        for ref in ("@nobody", "middle", 7):
            with self.subTest(ref=ref), self.assertRaises(ConfigError):
                resolve_arm(self.spec, ref, self.config)

    def test_no_roles_no_ref_is_the_first_arm(self):
        with temp_env(S2R_TASKS_DIR=FIXTURES_DIR / "tasks" / "basic"):
            spec = load_task_spec("fx_pick")
        self.assertEqual(resolve_arm(spec, None, self.config), "left")


class HeldPerArmTests(unittest.TestCase):
    OBJECTS = {"cube": ObjectSpec("cube", size=(0.02, 0.02, 0.02))}

    def ctx(self):
        return CheckContext(roles={"target": "cube"}, start={"cube": make_pose(0.2, 0.0, 0.01)}, goal={},
                            objects=self.OBJECTS, active=frozenset({"cube"}),
                            arm_roles={"giver": "left", "receiver": "right"})

    def state(self, signals, gripper=0.5, tcp=(5.0, 5.0, 5.0)):
        return StepState({"cube": make_pose(0.2, 0.0, 0.01)}, make_pose(*tcp), gripper, dict(signals),
                         tcp=make_pose(*tcp))

    def held(self, signals, **params):
        return PREDICATES["held"](self.state(signals), self.ctx(), {"object": "@target", **params})

    def test_per_arm_signals(self):
        signals = {"holding@right": True, "holding@left": False}
        self.assertTrue(self.held(signals, arm="right"))
        self.assertFalse(self.held(signals, arm="left"))
        self.assertTrue(self.held(signals))                               # held by any arm
        self.assertTrue(self.held(signals, arm="@receiver"))
        self.assertFalse(self.held(signals, arm="@giver"))

    def test_nobody_holds(self):
        signals = {"holding@right": False, "holding@left": False}
        self.assertFalse(self.held(signals))
        self.assertFalse(self.held(signals, arm="right"))

    def test_one_arm_behaviour_is_unchanged(self):
        self.assertFalse(self.held({}))
        self.assertTrue(self.held({"held:cube": True}))
        self.assertTrue(self.held({"grip": True}, contact_signal="grip"))
        self.assertFalse(self.held({"holding": True}))                    # the old unsuffixed key never gated held()
        near = PREDICATES["held"](self.state({}, gripper=0.02, tcp=(0.2, 0.0, 0.01)), self.ctx(), {"object": "cube"})
        self.assertTrue(near)                                             # geometric fallback still works

    def test_object_signal_beats_arm_signal(self):
        self.assertFalse(self.held({"held:cube": False, "holding@left": True}, arm="left"))


class ArmPlacementTests(WithTasksDir):
    def setUp(self):
        super().setUp()
        self.write(task_toml())
        self.spec = load_task_spec("fx2_handover")
        self.config = load_scene()

    def test_cube_is_inside_the_giver_workspace_in_the_giver_frame(self):
        from core.arms.spec import load_arm_spec
        from core.scenes.frames import to_arm_frame
        workspace = load_arm_spec("so101")[0]["workspace"]
        for seed in range(25):
            sample = sample_start(self.spec, np.random.default_rng(seed), scene_config=self.config)
            xy = to_arm_frame(self.config, "left", sample.objects["bar"].pose.position)[:2]
            self.assertTrue(in_workspace(xy, workspace), (seed, xy))

    def test_other_arm_gets_its_own_workspace(self):
        # no explicit region: the object is sampled in the receiver's own workspace
        self.write("\n".join(l for l in task_toml(place_arm="@receiver").splitlines() if not l.startswith("region = ")))
        spec = load_task_spec("fx2_handover")
        from core.scenes.frames import to_arm_frame
        sample = sample_start(spec, np.random.default_rng(3), scene_config=self.config)
        from core.arms.spec import load_arm_spec
        xy = to_arm_frame(self.config, "right", sample.objects["bar"].pose.position)[:2]
        self.assertTrue(in_workspace(xy, load_arm_spec("so101")[0]["workspace"]))
        np.testing.assert_allclose(arm_base_transforms(self.config)["left"], np.eye(4))

    def test_reach_fn_receives_the_arm_id_and_scene_config_defaults(self):
        calls = []

        def reach(pose, arm_id):
            calls.append(arm_id)
            return len(calls) % 2 == 0                                    # reject every other candidate

        sample = sample_start(self.spec, np.random.default_rng(0), reach_fn=reach)   # scene from S2R_SCENE_DIR
        self.assertTrue(calls and set(calls) == {"left"})
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(sample.objects["bar"].active)

    def test_placement_with_arm_and_old_reach_signature_for_plain_tasks(self):
        with temp_env(S2R_TASKS_DIR=FIXTURES_DIR / "tasks" / "basic"):
            spec = load_task_spec("fx_pick")
        seen = []
        sample_start(spec, np.random.default_rng(0), reach_fn=lambda pose: seen.append(pose) or True)
        self.assertTrue(seen)

    def test_same_seed_same_start(self):
        a = sample_start(self.spec, np.random.default_rng(5), scene_config=self.config)
        b = sample_start(self.spec, np.random.default_rng(5), scene_config=self.config)
        self.assertEqual(a.objects["bar"].pose, b.objects["bar"].pose)


if __name__ == "__main__":
    unittest.main()
