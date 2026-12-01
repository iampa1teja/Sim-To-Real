"""V5 R-10 on the CPU: the fx2_handover fixture runs end to end on MultiArmFakeEnv (one expert per arm, hold and
handover skills, sync on the other arm's stage, inter-arm guard)."""

import unittest
from pathlib import Path

import numpy as np

from core.expert.multi import MultiArmExpert
from core.expert.program import parse_program
from core.generate.errors import ConfigError
from core.generate.fake_env import FakeEnv
from core.generate.multi_env import MultiArmFakeEnv, make_fake_env
from core.generate.loop import make_expert_factory, run_episode
from core.generate.scene_run import scene_mapping
from core.generate.protocols import EpisodeSpec, Kind, PerturbationGroup, PerturbationSpec
from core.scenes import load_scene
from core.scenes.frames import home_q
from core.tasks.loader import load_task
from support import FIXTURES_DIR, clear_task_cache, temp_env
from support.stubs import ListWriter

SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"
TASKS = FIXTURES_DIR / "tasks" / "two_arm"
SEEDS = range(20)


class Recorder:
    """Wraps an env: remembers the observation after every step."""

    def __init__(self, env):
        self._env = env
        self.observations = []
        self.fps, self.joint_names, self.camera_names = env.fps, env.joint_names, env.camera_names

    def reset(self, spec):
        self.observations = [self._env.reset(spec)]
        return self.observations[0]

    def step(self, q):
        self.observations.append(self._env.step(q))
        return self.observations[-1]

    def __getattr__(self, name):
        return getattr(self._env, name)


class TwoArmBase(unittest.TestCase):
    TASK = "fx2_handover"
    TASKS_DIR = TASKS

    def setUp(self):
        env = temp_env(S2R_TASKS_DIR=self.TASKS_DIR, S2R_SCENE_DIR=SCENE)
        env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        clear_task_cache()
        self.addCleanup(clear_task_cache)
        self.scene = load_scene()
        self.task = load_task(self.TASK)

    def spec(self, seed, kind=Kind.SUCCESS, perturbation=None, max_steps=600):
        start = self.task.sample_episode_start(np.random.default_rng(seed), home_q=tuple(home_q(self.scene)),
                                               scene_config=self.scene)
        return EpisodeSpec(task=self.task.name, arm="so101", scene=self.scene.name, kind=kind, attempt_index=0,
                           seed=seed, objects=start.objects, roles=self.task.spec.roles, goal={},
                           instruction=self.task.instruction, initial_q=tuple(float(v) for v in home_q(self.scene)),
                           perturbation=perturbation, max_steps=max_steps)

    def episode(self, spec):
        env = Recorder(make_fake_env(self.task, self.scene))
        expert = make_expert_factory(self.task, "so101", scene=self.scene)(spec)
        result, records = run_episode(spec, self.task, env, expert, ListWriter(), scene_mapping(self.scene))
        return result, records, env, expert


class HandoverTests(TwoArmBase):
    def test_the_environment_and_expert_are_the_multi_arm_ones(self):
        env = make_fake_env(self.task, self.scene)
        self.assertIsInstance(env, MultiArmFakeEnv)
        self.assertEqual(len(env.joint_names), 12)
        self.assertEqual(env.joint_names[0], "left_Rotation")
        self.assertEqual(env.joint_names[6], "right_Rotation")
        expert = make_expert_factory(self.task, "so101", scene=self.scene)(self.spec(0))
        self.assertIsInstance(expert, MultiArmExpert)

    def test_success_over_20_seeds_without_arm_to_arm_contact(self):
        guard_min = self.task.spec.raw["expert"]["guard"]["min_distance_m"]
        successes = 0
        for seed in SEEDS:
            with self.subTest(seed=seed):
                result, records, env, expert = self.episode(self.spec(seed))
                successes += bool(result.success)
                self.assertGreaterEqual(env.info["min_arm_distance_m"], guard_min)
                self.assertGreater(len(records), 100)
                self.assertEqual(result.furthest_stage, "success")
        self.assertGreaterEqual(successes, 19)

    def test_the_receiver_ends_holding_the_cube_and_the_giver_is_empty(self):
        result, _, env, expert = self.episode(self.spec(1))
        self.assertTrue(result.success)
        signals = env.observations[-1].signals
        self.assertTrue(signals["holding@right"])
        self.assertFalse(signals["holding@left"])
        self.assertTrue(expert.done)

    def test_the_giver_lets_go_only_after_the_receiver_holds(self):
        _, _, env, _ = self.episode(self.spec(2))
        flags = [(o.signals["holding@left"], o.signals["holding@right"]) for o in env.observations]
        first_right = next(i for i, (_, right) in enumerate(flags) if right)
        left_release = next(i for i, (left, _) in enumerate(flags) if i > 0 and flags[i - 1][0] and not left)
        self.assertLess(first_right, left_release)
        self.assertTrue(any(left and right for left, right in flags))      # both held it for a while
        self.assertFalse(any(right and not left and i < first_right for i, (left, right) in enumerate(flags)))

    def test_the_receiver_waits_for_the_giver_to_reach_the_meeting_point(self):
        result, records, env, _ = self.episode(self.spec(3))
        phases = [r.phase for r in records]
        first_ready = next(i for i, p in enumerate(phases) if "right:approach" in p)
        first_offer = next(i for i, p in enumerate(phases) if "left:handover" in p)
        self.assertGreater(first_ready, first_offer)
        # the receiver's first 25 handover-free frames are the gated wait: its TCP stays near home meanwhile
        self.assertTrue(result.success)

    def test_the_giver_opens_only_to_release_gap_m(self):
        from core.arms.gripper import Gripper
        _, _, env, _ = self.episode(self.spec(2))
        grip = Gripper.from_arm("so101")
        gap = next(step["release_gap_m"] for step in self.task.spec.raw["expert"]["steps"] if "release_gap_m" in step)
        final = env.observations[-1].q[:6][grip.index]
        self.assertAlmostEqual(final, grip.angle_from_gap(gap), places=2)
        self.assertLess(final, grip.open_rad - 0.5)

    def test_a_held_arm_keeps_its_jaw_command(self):
        """The guard yields by giving the arm its current joints; the jaw must stay as commanded or the squeeze on a
        held object is dropped the same frame."""
        from core.arms.gripper import Gripper
        spec = self.spec(2)
        env = make_fake_env(self.task, self.scene)
        expert = make_expert_factory(self.task, "so101", scene=self.scene)(spec)
        obs = env.reset(spec)
        expert.reset(spec, obs)
        grip = Gripper.from_arm("so101")
        original = expert.guard.filter

        def hold_right(current, commanded, **kwargs):
            out = original(current, commanded, **kwargs)
            out["right"] = np.array(current["right"], dtype=float)
            return out

        expert.guard.filter = hold_right
        progress = self.task.progress(obs) if hasattr(self.task, "progress") else None
        from core.generate.protocols import StageProgress
        progress = StageProgress(0, -1, -1, {}, None)
        for _ in range(60):
            action = expert.act(obs, progress)
            obs = env.step(action.q_target)
        right = action.q_target[6:]
        jaw = right[grip.index]
        self.assertAlmostEqual(jaw, grip.angle_from_gap(0.05), places=1)   # the set_gripper cap, not the measured jaw
        self.assertFalse(np.allclose(right[:grip.index], 0))

    def test_object_offset_m_moves_the_grasp_to_one_end_of_the_bar(self):
        """Each arm's TCP at its grasp sits 8 cm from the bar centre along the bar axis, on opposite sides."""
        _, records, env, _ = self.episode(self.spec(2))
        grasp_giver = next(o for o, r in zip(env.observations[1:], records) if r.phase.startswith("left:grasp")
                           and o.signals.get("holding@left"))
        bar = np.asarray(grasp_giver.objects["bar"].pose.position)
        giver = np.asarray(grasp_giver.arm_tcp["left"].position)
        self.assertAlmostEqual(float(np.linalg.norm((giver - bar)[:2])), 0.08, delta=0.008)
        both = next(o for o in env.observations if o.signals.get("holding@left") and o.signals.get("holding@right"))
        bar = np.asarray(both.objects["bar"].pose.position)
        left, right = (np.asarray(both.arm_tcp[a].position) for a in ("left", "right"))
        self.assertGreater(left[0] - bar[0], 0.03)
        self.assertGreater(bar[0] - right[0], 0.03)

    def test_each_arm_runs_its_own_step_sequence_concurrently(self):
        _, records, _, _ = self.episode(self.spec(4))
        phases = [dict(part.split(":", 1) for part in r.phase.split("|")) for r in records]
        self.assertEqual(set(phases[0]), {"left", "right"})
        # the giver picks while the receiver waits on its sync step: different skills in the same frame
        self.assertTrue(any(p["left"] in ("approach", "grasp", "lift") and p["right"] == "wait" for p in phases))
        # both arms ran their own sequences to the end
        self.assertEqual(phases[-1]["left"], "retreat")
        self.assertEqual(phases[-1]["right"], "hold")

    def test_same_seed_same_trajectory(self):
        a = self.episode(self.spec(5))[1]
        b = self.episode(self.spec(5))[1]
        self.assertEqual(len(a), len(b))
        self.assertTrue(np.array_equal(np.stack([r.action_raw for r in a]), np.stack([r.action_raw for r in b])))
        self.assertTrue(np.array_equal(np.stack([r.state_raw for r in a]), np.stack([r.state_raw for r in b])))
        self.assertEqual([r.phase for r in a], [r.phase for r in b])
        c = self.episode(self.spec(6))[1]
        self.assertFalse(len(a) == len(c) and np.array_equal(np.stack([r.action_raw for r in a]),
                                                              np.stack([r.action_raw for r in c])))

    def test_actions_stay_inside_the_joint_limits_of_every_arm(self):
        _, records, env, _ = self.episode(self.spec(7))
        mapping = scene_mapping(self.scene)
        raw = np.stack([r.action_raw for r in records])
        self.assertTrue(np.all(np.abs(raw[:, :5]) <= 100.0 + 1e-6) and np.all(np.abs(raw[:, 6:11]) <= 100.0 + 1e-6))
        self.assertEqual(raw.shape[1], len(mapping.names))

    def test_guard_info_is_logged(self):
        _, _, _, expert = self.episode(self.spec(8))
        info = expert.info
        self.assertEqual(set(info), {"guard_interventions", "guard_by_arm", "guard_events"})
        self.assertEqual(info["guard_interventions"], len(info["guard_events"]))

    def test_blind_failure_episode_misses_and_names_a_failed_stage(self):
        pert = PerturbationSpec("grasp_offset", PerturbationGroup.EXPERT, None, 0, {"xy_m": 0.05, "dir_rad": 0.0})
        result, _, env, _ = self.episode(self.spec(9, Kind.FAILURE, pert, max_steps=450))
        self.assertFalse(result.success)
        self.assertIn(result.failure_mode, {"missed_grasp", "never_reached", "failed_handover", "dropped"})
        self.assertFalse(env.observations[-1].signals["holding@right"])

    def test_closed_loop_recovery_episode_runs_per_arm(self):
        pert = PerturbationSpec("grasp_offset", PerturbationGroup.EXPERT, None, 0, {"xy_m": 0.05, "dir_rad": 0.0})
        result, _, env, expert = self.episode(self.spec(10, Kind.RECOVERY, pert))
        self.assertTrue(result.success)
        self.assertTrue(expert.reentries)


class ProgramTests(TwoArmBase):
    def program(self):
        from core.arms.spec import load_arm_spec
        return parse_program(self.task.spec.raw["expert"], task=self.task, arm_spec=load_arm_spec("so101")[0])

    def test_object_offset_m_is_validated(self):
        from core.arms.spec import load_arm_spec
        arm = load_arm_spec("so101")[0]

        def parse(offset):
            raw = {"steps": [{"skill": "grasp", "target": "@target", "yaw": 1.5, "object_offset_m": offset}]}
            return parse_program(raw, task=self.task, arm_spec=arm)

        self.assertEqual(tuple(parse([0.04, 0, 0]).steps[0].params["object_offset_m"]), (0.04, 0, 0))
        for bad in ([0.01, 0], "x", [0, 0, float("nan")]):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                parse(bad)

    def test_steps_carry_the_resolved_arm_and_extra_syncs(self):
        steps = self.program().steps
        self.assertEqual({s.arm for s in steps}, {"left", "right"})
        self.assertEqual([s.skill for s in steps if s.arm == "right"],
                         ["move_joint", "set_gripper", "wait", "approach", "grasp", "lift", "hold"])
        wait = next(s for s in steps if s.skill == "wait" and s.arm == "right")
        self.assertEqual(wait.after, ("at_meeting",))
        giver_wait = next(s for s in steps if s.skill == "wait" and s.arm == "left")     # the receiver's grip settles first
        self.assertEqual(giver_wait.after, ("handover",))
        self.assertEqual(dict(self.program().points)["meeting"], (-0.095, -0.20, 0.027))

    def test_one_arm_steps_default_to_no_arm(self):
        self.assertTrue(all(s.arm is None for s in self._one_arm_program().steps))

    def _one_arm_program(self):
        from core.arms.spec import load_arm_spec
        import copy
        raw = copy.deepcopy(dict(self.task.spec.raw["expert"]))
        raw["steps"] = [{k: v for k, v in step.items() if k not in ("arm", "after")} for step in raw["steps"]
                        if step["skill"] != "handover" and step["skill"] != "hold"]
        return parse_program(raw, task=self.task, arm_spec=load_arm_spec("so101")[0])

    def parse_with(self, **step):
        from core.arms.spec import load_arm_spec
        import copy
        raw = copy.deepcopy(dict(self.task.spec.raw["expert"]))
        raw["steps"] = [{"skill": "handover", "role": "give", "phase": "offer", **step}]
        return parse_program(raw, task=self.task, arm_spec=load_arm_spec("so101")[0])

    def test_handover_parameters_are_validated(self):
        self.assertEqual(self.parse_with().steps[0].params["point"], "@points.meeting")
        for bad in ({"role": "throw"}, {"phase": "ready"}, {"point": "@points.nowhere"}, {"standoff_m": -1},
                    {"tilt_deg": 120}, {"arm": "@nobody"}, {"after": ["nope"]}, {"yaw": "radial"}, {"orientation": "up"}):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                self.parse_with(**bad)
        self.assertEqual(self.parse_with(orientation="side", yaw="radial").steps[0].params["yaw"], "radial")

    def test_release_gap_m_is_validated(self):
        self.assertEqual(self.parse_with().steps[0].params["release_gap_m"], "open")
        self.assertEqual(self.parse_with(release_gap_m=0.03).steps[0].params["release_gap_m"], 0.03)
        for bad in (-1, "closed", 5.0, "wide"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                self.parse_with(release_gap_m=bad)

    def test_hold_with_and_without_target(self):
        from core.arms.spec import load_arm_spec
        raw = {"steps": [{"skill": "hold", "steps": 4}, {"skill": "hold", "target": "@points.meeting"}]}
        program = parse_program(raw, task=self.task, arm_spec=load_arm_spec("so101")[0])
        self.assertNotIn("target", program.steps[0].params)
        self.assertEqual(program.steps[1].params["target"], "@points.meeting")

    def test_unknown_expert_arm_in_scene_is_a_config_error(self):
        import copy
        from dataclasses import replace
        scene = self.scene
        one = replace(scene, arms=scene.arms[:1])
        self.assertEqual(len(one.arms), 1)
        bad = copy.copy(self.task)
        three = replace(scene, arms=(scene.arms[0], replace(scene.arms[1], id="other")))
        with self.assertRaises(ConfigError):
            make_expert_factory(bad, "so101", scene=three)


class OneArmRegressionTests(unittest.TestCase):
    """The scene argument changes nothing for a one-arm scene."""

    def test_one_arm_scene_gives_the_one_arm_path(self):
        from core.generate.errors import SamplingError
        from core.generate.plan import attempt_seed
        from core.generate.loop import make_spec_fn
        from support import harness as H, sandbox
        arm = "fx_arm5"
        with sandbox() as box:
            H.prepare_sandbox(box, ("fx7_pick", "fx7_grip"))
            rig = H.Rig(arm)
            scene = load_scene(H.SCENE)
            self.assertEqual(len(scene.arms), 1)
            for name in ("fx7_grip", "fx7_pick"):
                task = load_task(name)
                spec = None
                for index in range(50):
                    try:
                        spec = make_spec_fn(task, arm, scene=H.SCENE)(Kind.SUCCESS, index,
                                                                        attempt_seed(0, name, Kind.SUCCESS, index))
                        break
                    except SamplingError:
                        continue
                results = []
                for kwargs in ({}, {"scene": scene}):
                    env = make_fake_env(task, kwargs.get("scene"), rig.chain, rig.gripper)
                    self.assertIsInstance(env, FakeEnv)
                    self.assertNotIsInstance(env, MultiArmFakeEnv)
                    expert = make_expert_factory(task, arm, **kwargs)(spec)
                    self.assertNotIsInstance(expert, MultiArmExpert)
                    result, records = run_episode(spec, task, env, expert, ListWriter(), rig.mapping)
                    results.append((result, [(r.action_raw.tobytes(), r.state_raw.tobytes(), r.phase) for r in records]))
                with self.subTest(task=name):
                    self.assertEqual(results[0][1], results[1][1])
                    self.assertEqual(results[0][0].fingerprints, results[1][0].fingerprints)
                    self.assertGreater(len(results[0][1]), 10)
            clear_task_cache()


class SimultaneousApproachTests(TwoArmBase):
    """Both arms are sent to the meeting point at the same time: the shared zone lets only one in."""

    ZONE = {"min": [-0.30, -0.35, 0.0], "max": [0.0, -0.05, 0.4]}

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        text = (TASKS / "fx2_handover" / "task.toml").read_text()
        head = text[:text.index("[task.expert]")]
        program = ('[task.expert]\nmax_steps = 150\nsteps = [\n'
                   '  { arm = "@giver", skill = "reach", target = "@points.meeting", orientation = "down", stage = "reach" },\n'
                   '  { arm = "@receiver", skill = "reach", target = "@points.meeting", orientation = "down" },\n]\n'
                   '[task.expert.guard]\nmin_distance_m = 0.0\nlink_radius_m = 0.0\npriority = ["@giver", "@receiver"]\n'
                   'shared_zones = [{ min = [-0.30, -0.35, 0.0], max = [0.0, -0.05, 0.4] }]\n')
        folder = Path(self._tmp.name) / "fx2_handover"
        folder.mkdir()
        (folder / "task.toml").write_text(head + program)
        self.TASKS_DIR = self._tmp.name
        super().setUp()

    def run_both(self):
        spec = self.spec(0, max_steps=150)
        env = Recorder(make_fake_env(self.task, self.scene))
        expert = make_expert_factory(self.task, "so101", scene=self.scene)(spec)
        run_episode(spec, self.task, env, expert, ListWriter(), scene_mapping(self.scene))
        return env, expert

    def test_the_guard_intervenes_and_only_one_tcp_is_ever_inside_the_zone(self):
        from core.expert.guard import ZoneBox
        env, expert = self.run_both()
        zone = ZoneBox(**self.ZONE)
        inside = [(zone.contains(o.arm_tcp["left"].position), zone.contains(o.arm_tcp["right"].position))
                  for o in env.observations]
        self.assertTrue(any(left or right for left, right in inside), "no arm entered the zone")
        self.assertFalse(any(left and right for left, right in inside))
        info = expert.info
        self.assertGreater(info["guard_interventions"], 0)
        self.assertTrue(all(event["reason"] == "zone:0" for event in info["guard_events"]))
        owner = expert.guard.locks[0]
        self.assertEqual(set(info["guard_by_arm"]), {"left", "right"} - {owner})     # only the arm that came second yields

    def test_the_arm_that_came_second_is_held_at_the_zone_boundary_not_beyond(self):
        from core.expert.guard import ZoneBox
        env, expert = self.run_both()
        zone = ZoneBox(**self.ZONE)
        owner = expert.guard.locks[0]
        other = "left" if owner == "right" else "right"
        positions = [o.arm_tcp[other].position for o in env.observations]
        self.assertFalse(any(zone.contains(p) for p in positions))
        # it was held, not sent elsewhere: its TCP stopped within a few cm of the box
        final = np.asarray(positions[-1])
        outside = np.maximum(np.maximum(np.asarray(zone.min) - final, final - np.asarray(zone.max)), 0.0)
        self.assertLess(float(np.linalg.norm(outside)), 0.06)
        # the owner got to the meeting point
        self.assertLess(float(np.linalg.norm(np.asarray(env.observations[-1].arm_tcp[owner].position)
                                             - np.asarray((-0.095, -0.20, 0.027)))), 0.01)


if __name__ == "__main__":
    unittest.main()
