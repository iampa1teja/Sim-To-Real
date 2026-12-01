"""V5 R-9: the fx2_handover fixture - stage graph, parallel/sync structure and per-arm stage tracking."""

import unittest

from core.generate.errors import ConfigError
from core.tasks.base import CheckContext, StageTracker, StepState, load_task_spec
from core.tasks.loader import load_task
from core.tasks.stage_graph import StageGraph
from support import FIXTURES_DIR, clear_task_cache, temp_env
from support.factories import make_pose

TASKS = FIXTURES_DIR / "tasks" / "two_arm"
SCENE = FIXTURES_DIR / "scenes" / "fx_two_arm"
MEETING = (-0.095, -0.20, 0.027)        # the giver's TCP at the meeting point
CUBE = (-0.15, -0.2, 0.01)             # the bar's start centre (long axis along x)
GIVER_END = (CUBE[0] + 0.05, CUBE[1], 0.01)     # where the giver's jaws sit when it grasps the bar
RAISED = (CUBE[0], CUBE[1], 0.02)               # the bar lifted off the table
READY = (CUBE[0] - 0.05, CUBE[1], 0.07)         # above the receiver's end of the bar
FAR = (0.3, 0.3, 0.3)
ORDER = ("reach", "grasp", "lift", "at_meeting", "receiver_ready", "handover", "released", "success")


class HandoverBase(unittest.TestCase):
    def setUp(self):
        self.env = temp_env(S2R_TASKS_DIR=TASKS, S2R_SCENE_DIR=SCENE)
        self.env.__enter__()
        self.addCleanup(self.env.__exit__, None, None, None)
        clear_task_cache()
        self.addCleanup(clear_task_cache)
        self.task = load_task("fx2_handover")
        spec = self.task.spec
        self.ctx = CheckContext(spec.roles, {"bar": make_pose(*CUBE)}, {}, spec.objects, frozenset({"bar"}),
                                spec.arm_roles, spec.points)

    def state(self, *, cube=CUBE, left=FAR, right=FAR, hold_left=False, hold_right=False):
        arm_tcp = {"left": make_pose(*left), "right": make_pose(*right)}
        return StepState({"bar": make_pose(*cube)}, make_pose(*left), 0.02,
                         {"holding@left": hold_left, "holding@right": hold_right},
                         tcp=make_pose(*left), arm_tcp=arm_tcp)

    def step(self, tracker, **kwargs):
        state = self.state(**kwargs)
        checks = self.task.observe_checks(state, self.ctx)
        return tracker.update(checks), checks, state


class HandoverGraphTests(HandoverBase):
    def test_loads_with_graph(self):
        graph = self.task.stage_graph
        self.assertIsInstance(graph, StageGraph)
        self.assertTrue(graph.gated)
        self.assertEqual(graph.order, ORDER)
        self.assertEqual(self.task.stages, ORDER)
        self.assertEqual(graph.arms(), ("left", "right"))
        self.assertEqual(self.task.spec.points["meeting"], MEETING)

    def test_parallel_and_sync(self):
        graph = self.task.stage_graph
        for stage in ("reach", "grasp", "lift", "at_meeting"):
            self.assertTrue(graph.is_parallel("receiver_ready", stage), stage)
        self.assertFalse(graph.is_parallel("handover", "receiver_ready"))
        self.assertFalse(graph.is_parallel("handover", "at_meeting"))
        self.assertEqual(graph.parallel_groups(), (("reach", "grasp", "lift", "at_meeting", "receiver_ready"),))
        self.assertIn("handover", graph.sync_points())
        self.assertNotIn("grasp", graph.sync_points())
        self.assertEqual(graph.ready(set()), ["reach", "receiver_ready"])
        self.assertEqual(graph.after("handover"), ("at_meeting", "receiver_ready"))

    def test_meeting_point_is_inside_both_workspaces(self):
        import numpy as np
        from core.arms.spec import load_arm_spec
        from core.scenes import load_scene
        from core.scenes.frames import to_arm_frame
        from core.tasks.sampling import in_workspace
        workspace = load_arm_spec("so101")[0]["workspace"]
        config = load_scene()
        # the giver's TCP is at the meeting point, the receiver's at the other end of the bar, 10 cm further
        for arm, point in (("left", MEETING), ("right", (MEETING[0] - 0.10, MEETING[1], MEETING[2]))):
            xy = np.asarray(to_arm_frame(config, arm, list(point)))[:2]
            self.assertTrue(in_workspace(xy, workspace), arm)


class HandoverConfigErrorTests(unittest.TestCase):
    def load(self, edit):
        import tempfile
        from pathlib import Path
        text = edit((TASKS / "fx2_handover" / "task.toml").read_text())
        with tempfile.TemporaryDirectory() as tmp, temp_env(S2R_TASKS_DIR=tmp, S2R_SCENE_DIR=SCENE):
            folder = Path(tmp) / "fx2_handover"
            folder.mkdir()
            (folder / "task.toml").write_text(text)
            clear_task_cache()
            try:
                return load_task("fx2_handover")
            finally:
                clear_task_cache()

    def test_graph_and_order_both_defined(self):
        with self.assertRaises(ConfigError):
            self.load(lambda t: t + '\n[task.stages]\norder = ["reach"]\n')

    def test_hold_until_rejected_with_graph(self):
        with self.assertRaises(ConfigError):
            self.load(lambda t: t + '\n[task.stages]\nhold_until = { grasp = "lift" }\n')

    def test_stage_options_without_order_are_fine(self):
        self.assertEqual(self.load(lambda t: t + '\n[task.stages]\nsuccess_requires_stages = ["handover"]\n').stages,
                         ORDER)

    def test_unknown_point_reference(self):
        with self.assertRaises(ConfigError):
            self.load(lambda t: t.replace("@points.meeting", "@points.nowhere", 1))

    def test_bad_point_value(self):
        with self.assertRaises(ConfigError):
            load_spec = self.load(lambda t: t.replace("[-0.095, -0.20, 0.027]", "[1, 2]"))
            del load_spec

    def test_stage_without_check(self):
        with self.assertRaises(ConfigError):
            self.load(lambda t: t.replace("[task.checks.released]", "[task.checks.unused_released]"))

    def test_cycle_in_fixture(self):
        with self.assertRaises(ConfigError):
            self.load(lambda t: t.replace('after = []\n[task.stage_graph.grasp]', 'after = ["success"]\n[task.stage_graph.grasp]'))


class HandoverTrackerTests(HandoverBase):
    def test_parallel_progress_latches_per_arm(self):
        tracker = self.task.make_tracker()
        progress, _, _ = self.step(tracker, right=READY)
        self.assertEqual(tracker.furthest_by_arm, {"left": None, "right": "receiver_ready"})
        self.assertEqual(tracker.furthest_stage, "receiver_ready")
        self.assertEqual(progress.furthest_index, ORDER.index("receiver_ready"))
        self.step(tracker, right=READY, left=GIVER_END)                     # giver reaches the cube meanwhile
        self.assertEqual(tracker.furthest_by_arm, {"left": "reach", "right": "receiver_ready"})
        self.step(tracker, right=READY, left=GIVER_END, hold_left=True)
        self.assertEqual(tracker.furthest_by_arm["left"], "grasp")
        lifted = (GIVER_END[0], GIVER_END[1] - 0.03, 0.02)   # lifted, but not yet at the meeting point
        self.step(tracker, right=READY, left=lifted, hold_left=True, cube=RAISED)
        self.assertEqual(tracker.furthest_by_arm["left"], "lift")

    def test_sync_stage_waits_for_both_prerequisites(self):
        tracker = self.task.make_tracker()
        # the receiver already holds the cube and is ready, but the giver has not brought it to the meeting point
        _, checks, _ = self.step(tracker, right=READY, hold_right=True)
        self.assertTrue(checks["handover"])
        self.assertNotIn("handover", [s for s, v in tracker.flags().items() if v])
        self.assertEqual(tracker.furthest_by_arm["right"], "receiver_ready")
        # the giver does its pick and arrives
        self.step(tracker, right=READY, left=GIVER_END, hold_left=True, hold_right=True)
        lifted = MEETING
        self.step(tracker, right=READY, left=lifted, hold_left=True, cube=RAISED)
        self.assertEqual(tracker.furthest_by_arm["left"], "at_meeting")
        self.assertFalse(tracker.flags()["handover"])
        self.step(tracker, right=READY, left=lifted, hold_left=True, hold_right=True, cube=RAISED)
        self.assertTrue(tracker.flags()["handover"])
        self.assertEqual(tracker.furthest_by_arm["right"], "handover")
        self.assertEqual(tracker.furthest_stage, "handover")

    def test_receiver_not_ready_blocks_handover(self):
        tracker = self.task.make_tracker()
        lifted = MEETING
        self.step(tracker, left=GIVER_END, hold_left=True)
        self.step(tracker, left=lifted, hold_left=True, hold_right=True, cube=RAISED)   # right TCP is far away
        flags = tracker.flags()
        self.assertTrue(flags["at_meeting"])
        self.assertFalse(flags["receiver_ready"])
        self.assertFalse(flags["handover"])
        self.assertEqual(tracker.earliest_unsatisfied(), "receiver_ready")

    def test_full_run_succeeds(self):
        tracker = self.task.make_tracker()
        lifted = MEETING
        script = [dict(right=READY), dict(right=READY, left=GIVER_END), dict(right=READY, left=GIVER_END, hold_left=True),
                  dict(right=READY, left=lifted, hold_left=True, cube=RAISED),
                  dict(right=READY, left=lifted, hold_left=True, hold_right=True, cube=RAISED),
                  dict(right=READY, left=(0.0, 0.0, 0.2), hold_right=True, cube=RAISED)]
        for kwargs in script:
            _, checks, state = self.step(tracker, **kwargs)
        self.assertEqual(tracker.furthest_stage, "success")
        self.assertEqual(tracker.furthest_by_arm, {"left": "released", "right": "success"})
        outcome = self.task.outcome(tracker, checks, state)
        self.assertTrue(outcome.success)
        self.assertIsNone(outcome.failure_mode)
        self.assertIsNone(outcome.failure_arm)
        self.assertIsNone(outcome.failure_stage)

    def test_failure_names_arm_and_stage(self):
        tracker = self.task.make_tracker()
        _, checks, state = self.step(tracker, right=READY)              # giver never reaches the cube
        outcome = self.task.outcome(tracker, checks, state)
        self.assertFalse(outcome.success)
        self.assertEqual((outcome.failure_arm, outcome.failure_stage), ("left", "reach"))
        self.assertEqual(outcome.failure_mode, "never_reached")
        self.assertEqual(outcome.furthest_stage, "receiver_ready")

    def test_failure_on_receiver_side(self):
        tracker = self.task.make_tracker()
        lifted = MEETING
        self.step(tracker, left=GIVER_END, hold_left=True)
        _, checks, state = self.step(tracker, left=lifted, hold_left=True, cube=RAISED)
        outcome = self.task.outcome(tracker, checks, state)
        self.assertEqual((outcome.failure_arm, outcome.failure_stage), ("right", "receiver_ready"))
        self.assertEqual(outcome.failure_mode, "failed_handover")

    def test_rewind_from_stage(self):
        tracker = self.task.make_tracker()
        self.step(tracker, left=GIVER_END, hold_left=True)
        tracker.rewind_from("grasp")
        self.assertEqual(tracker.stage_index, ORDER.index("grasp") - 1)


class OneArmTrackerUnchangedTests(unittest.TestCase):
    def test_chain_tracker_reports_same_indices_as_before(self):
        tracker = StageTracker(("a", "b", "c"))
        self.assertFalse(tracker.graph.gated)
        tracker.update({"c": True})                                       # v4: later latch without prefix
        self.assertEqual((tracker.stage_index, tracker.furthest_index), (-1, -1))
        self.assertTrue(tracker.flags()["c"])
        tracker.update({"a": True, "b": True})
        self.assertEqual((tracker.stage_index, tracker.furthest_index), (2, 2))
        self.assertEqual(tracker.furthest_by_arm, {None: "c"})

    def test_hold_until_rejected_for_graphs(self):
        graph = StageGraph.from_tables({"a": {}, "b": {"after": ["a"]}}, check_names={"a", "b"})
        with self.assertRaises(ValueError):
            StageTracker(graph.order, {"a": "b"}, graph=graph)

    def test_spec_loads_without_graph_keys(self):
        with temp_env(S2R_TASKS_DIR=FIXTURES_DIR / "tasks" / "basic"):
            spec = load_task_spec("fx_pick")
        self.assertNotIn("stage_graph", spec.raw)
        self.assertEqual(spec.points, {})
