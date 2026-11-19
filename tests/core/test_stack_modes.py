"""Mode sampling, physical checks and clean recording for the stacking task."""

from collections import Counter
from dataclasses import replace
from itertools import combinations, permutations
import re
import unittest

from core.generate.errors import ConfigError
from core.generate.fake_env import FakeEnv
from core.generate.fingerprint import near_key, scenario_key, spec_fp
from core.generate.loop import make_expert_factory, make_spec_fn, run_episode
from core.generate.plan import attempt_seed
from core.generate.protocols import AttemptStatus, EpisodeSpec, Kind, StageProgress
from core.generate.seeds import rng_for
from core.tasks.base import CheckContext, ObjectSpec, Pose, StepState
from core.tasks.loader import load_task
from core.tasks.modes import ModeTask
from core.tasks.stack_coverage import spec_cell
from v4_support import harness as H, sandbox
from v4_support.stubs import ListWriter

TASK = "stack_cubes"
ARM = "fx_arm5l"
COLORS = ("blue", "red", "yellow")
ROLES = {"pair": ("target", "base"), "tower": ("bottom", "middle", "top"), "all": ()}


def test_nonmodal_spec_and_fingerprints_match_v4():
    task = load_task("stack_two_cubes")
    sample = make_spec_fn(task, "so101", scene="rpd_meeting_room")
    spec = sample(Kind.SUCCESS, 0, 17)
    assert (spec.attempt_index, spec.seed, spec.mode) == (0, 17, None)
    assert "mode" not in spec.to_json()
    assert scenario_key(spec) == "64e35d94b8de674f8fd080872f80ac333e0b7410cbb77780ba154c6bca6c9cf2"
    assert near_key(spec) == "128039349b92cb0c5a8e2569ee2e28480c17b1b39ff9d362ba986c681973309e"
    assert spec_fp(spec) == "924c45c773be918993f97b16e2e6f1e4fc3412f526a1fe45176f2f52a8f5e8cf"


class StackModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        box = cls.enterClassContext(sandbox())
        H.prepare_sandbox(box, (TASK,))
        cls.work = box.root
        cls.task = load_task(TASK)
        cls.rig = H.Rig(ARM)
        cls.sample = staticmethod(make_spec_fn(cls.task, ARM, scene=H.SCENE))
        cls.expert = staticmethod(make_expert_factory(cls.task, ARM))

    def spec(self, index, kind=Kind.SUCCESS):
        return self.sample(kind, index, attempt_seed(0, TASK, kind, index))

    def run_spec(self, spec):
        env = FakeEnv(self.task, self.rig.chain, self.rig.gripper)
        result, _ = run_episode(spec, self.task, env, self.expert(spec), ListWriter(), self.rig.mapping)
        return result

    def test_mode_stream_and_fingerprints(self):
        modes = self.task.spec.raw["modes"]
        weights = [table["weight"] for table in modes.values()]
        probabilities = [w / sum(weights) for w in weights]
        for index in range(80):
            spec = self.spec(index)
            expected = tuple(modes)[rng_for(spec.seed, "mode").choice(len(modes), p=probabilities)]
            self.assertEqual(spec.mode, expected)
            self.assertEqual(spec, self.spec(index))
            self.assertEqual(spec.to_json()["mode"], expected)
            self.assertEqual(EpisodeSpec.from_json(spec.to_json()), spec)
        alternate = replace(spec, mode="all" if spec.mode != "all" else "tower")
        for fingerprint in (scenario_key, near_key, spec_fp):
            self.assertNotEqual(fingerprint(alternate), fingerprint(spec))

    def test_zero_weight_keeps_mode_available_for_replay(self):
        raw = self.task.spec.raw
        modes = {name: {**table, "weight": 0} for name, table in raw["modes"].items()}
        with self.assertRaises(ConfigError):
            ModeTask(replace(self.task.spec, raw={**raw, "modes": modes}))
        modes["all"]["weight"] = 3
        selected = ModeTask(replace(self.task.spec, raw={**raw, "modes": modes}))
        sample = make_spec_fn(selected, ARM, scene=H.SCENE)
        existing = next(spec for spec in map(self.spec, range(40)) if spec.mode == "tower")
        self.assertEqual(selected.for_episode(existing).spec, self.task.for_episode(existing).spec)
        cells = {spec_cell(sample(Kind.SUCCESS, i, attempt_seed(0, TASK, Kind.SUCCESS, i)))
                 for i in range(300)}
        self.assertEqual({cell[0] for cell in cells}, {"all"})
        self.assertEqual(len(cells), 9)

    def test_cells_distinct_slots_and_role_colours(self):
        cells = set()
        expected = (
            {("pair", count, *pair) for count in (2, 3) for pair in permutations(COLORS, 2)}
            | {("tower", 3, *order) for order in permutations(COLORS)}
            | {("all", 2, *pair) for pair in combinations(COLORS, 2)}
            | {("all", 3, *order) for order in permutations(COLORS)}
        )
        for index in range(2000):
            spec = self.spec(index)
            active = {name: state.color for name, state in spec.objects.items() if state.active}
            role_slots = [spec.roles[role] for role in ROLES[spec.mode]]
            with self.subTest(index=index):
                self.assertEqual(set(spec.roles), set(ROLES[spec.mode]))
                self.assertEqual(len(role_slots), len(set(role_slots)))
                self.assertEqual(len(active), len(set(active.values())))
                named = re.findall(r"\b(?:red|blue|yellow)\b", spec.instruction)
                self.assertCountEqual(named, [active[name] for name in role_slots])
                if spec.mode == "all":
                    self.assertCountEqual(spec.goal["stack_order"], active)
            cells.add(spec_cell(spec))
        self.assertEqual(len(cells), 27)
        self.assertEqual(cells, expected)

    def test_tower_truth_table(self):
        spec = next(s for s in map(self.spec, range(300)) if s.mode == "tower")
        variant = self.task.for_episode(spec)
        ctx = CheckContext.from_spec(spec, variant.spec)
        bottom, middle, top = [spec.roles[role] for role in ROLES["tower"]]

        def stack(names):
            height = 0
            poses = {}
            for name in names:
                size_z = ctx.objects[name].size[2]
                poses[name] = Pose((0, 0, height + size_z / 2))
                height += size_z
            return poses

        proper = stack((bottom, middle, top))
        wrong = stack((bottom, top, middle))
        width = min(*ctx.objects[bottom].size[:2], *ctx.objects[middle].size[:2])
        offset = {name: (pose if name == bottom else Pose((width / 2 + 0.0001, 0, pose.position[2])))
                  for name, pose in proper.items()}
        cases = [(proper, {}, (True, True)), (wrong, {}, (False, True)),
                 (offset, {}, (False, False)), (proper, {f"held:{top}": True}, (False, False))]
        for poses, signals, expected in cases:
            checks = variant.observe_checks(StepState(poses, Pose((0, 0, 0.2)), 0.05, signals), ctx)
            self.assertEqual((checks["whole_tower"], checks["tower_any_order"]), expected)
        extra_pose = Pose((0.2, 0, 0.02))
        poses = {**proper, "extra": extra_pose}
        for size, expected in (((0.06, 0.04, 0.02), True), ((0.02, 0.02, 0.02), False)):
            extra = ObjectSpec("extra", size=size)
            context = replace(ctx, objects={**ctx.objects, "extra": extra}, active=ctx.active | {"extra"},
                              start={**ctx.start, "extra": extra_pose})
            checks = variant.observe_checks(StepState(poses, Pose((0, 0, 0.2)), 0.05, {}), context)
            self.assertEqual(checks["tower_any_order"], expected)

    def test_tower_rebuilds_lower_level_when_both_levels_are_lost(self):
        spec = next(s for s in map(self.spec, range(300)) if s.mode == "tower")
        env = FakeEnv(self.task, self.rig.chain, self.rig.gripper)
        obs = env.reset(spec)
        expert = self.expert(spec)
        expert.reset(spec, obs)
        level = self.task.for_episode(spec).stages.index("reached_2")
        progress = StageProgress(0, level, level, {"still_stacked_1": False}, "grasped_2")
        action = expert.act(obs, progress)
        self.assertTrue(action.reentered)
        self.assertEqual(action.resumed_stage, "reached_1")

    def test_nominal_expert_succeeds_in_each_mode(self):
        consumed, accepted = Counter(), Counter()
        for index in range(400):
            spec = self.spec(index)
            if consumed[spec.mode] < 50:
                consumed[spec.mode] += 1
                accepted[spec.mode] += self.run_spec(spec).status is AttemptStatus.ACCEPTED
            if all(consumed[mode] == 50 for mode in ROLES):
                break
        self.assertEqual(consumed, dict.fromkeys(ROLES, 50))
        self.assertGreaterEqual(min(accepted.values()), 45, accepted)
        self.assertEqual(set(accepted), set(ROLES))

    def test_failure_checks_label_each_perturbed_outcome(self):
        names = {"grasp_offset": "missed_grasp", "object_drop": "drop_during_transport",
                 "place_offset": "slide_off", "wrong_target": "wrong_object_stacked",
                 "object_shift": "tower_knocked_over", "stall": "stall"}
        pending = {(mode, perturbation): name for mode in ROLES for perturbation, name in names.items()}
        pending["tower", "wrong_order"] = "wrong_order"
        attempts = Counter()
        for index in range(600):
            spec = self.spec(index, Kind.FAILURE)
            key = spec.mode, "wrong_order" if "swap" in spec.perturbation.params else spec.perturbation.type
            if key not in pending or attempts[key] >= 5:
                continue
            if key == ("all", "object_shift") and spec_cell(spec)[1] != 3:
                continue
            attempts[key] += 1
            result = self.run_spec(spec)
            if result.status is AttemptStatus.ACCEPTED and result.failure_mode == pending[key]:
                self.assertFalse(result.success)
                del pending[key]
            if not pending:
                break
        self.assertEqual(pending, {})

    def test_slide_off_recovery_regrips_before_placing(self):
        pending = {"pair": "grasped", "tower": "grasped_1", "all": "grasped_1"}
        for index in range(100):
            spec = self.spec(index, Kind.RECOVERY)
            if spec.mode not in pending or spec.perturbation.type != "place_offset":
                continue
            result = self.run_spec(spec)
            self.assertIs(result.status, AttemptStatus.ACCEPTED)
            self.assertEqual((result.recovery.resumed_stage, result.recovery.retries), (pending.pop(spec.mode), 1))
            if not pending:
                break
        self.assertEqual(pending, {})

    def test_no_duplicates(self):
        result = H.run_no_duplicates_suite(self, (TASK,), work=self.work / "stack-modes-gate", arm=ARM,
                                           seed=0, max_attempt_factor=10.0)
        self.assertEqual(set(result), {TASK})
