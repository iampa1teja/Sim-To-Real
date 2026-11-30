"""V5 R-9: StageGraph validation, topological order, parallel / sync detection, chain graphs of every task."""

import unittest

from core.generate.errors import ConfigError
from core.tasks.base import available_tasks
from core.tasks.loader import load_task
from core.tasks.stage_graph import StageGraph, StageNode
from support import FIXTURES_DIR, REPO_ROOT, clear_task_cache, temp_env

ROLES = {"giver": "left", "receiver": "right"}


def tables(**stages):
    return {name: dict(table) for name, table in stages.items()}


def graph(spec, roles=ROLES, checks=None):
    checks = set(spec) if checks is None else checks
    return StageGraph.from_tables(spec, check_names=checks, arm_roles=roles)


HANDOVER = tables(
    reach={"arm": "@giver"}, grasp={"arm": "@giver", "after": ["reach"]},
    ready={"arm": "@receiver"}, take={"arm": "@receiver", "after": ["grasp", "ready"]},
    done={"arm": "@giver", "after": ["take"]})


class ValidationTests(unittest.TestCase):
    def assertConfigError(self, spec, text, **kwargs):
        with self.assertRaises(ConfigError) as caught:
            graph(spec, **kwargs)
        self.assertIn(text, str(caught.exception))

    def test_unknown_stage_in_after(self):
        self.assertConfigError(tables(a={"arm": "@giver", "after": ["nope"]}), "stage_graph.a.after")

    def test_cycle(self):
        self.assertConfigError(tables(a={"arm": "@giver", "after": ["b"]}, b={"arm": "@giver", "after": ["a"]}), "cycle")
        self.assertConfigError(tables(a={"arm": "@giver", "after": ["a"]}), "stage_graph.a.after")

    def test_unknown_role(self):
        self.assertConfigError(tables(a={"arm": "@ghost"}), "stage_graph.a.arm")

    def test_arm_required_with_roles_optional_without(self):
        self.assertConfigError(tables(a={}), "stage_graph.a.arm is required")
        self.assertEqual(graph(tables(a={}, b={"after": ["a"]}), roles={}).order, ("a", "b"))

    def test_literal_arm_id(self):
        self.assertEqual(graph(tables(a={"arm": "left"})).arm_of("a"), "left")
        self.assertConfigError(tables(a={"arm": "Left Arm"}), "stage_graph.a.arm")

    def test_stage_without_check(self):
        self.assertConfigError(tables(a={"arm": "@giver"}, b={"arm": "@giver"}), "stage_graph.b", checks={"a"})

    def test_unknown_keys_and_bad_types(self):
        self.assertConfigError(tables(a={"arm": "@giver", "color": 1}), "stage_graph.a")
        self.assertConfigError(tables(a={"arm": "@giver", "after": "b"}), "stage_graph.a.after")
        self.assertConfigError(tables(a={"arm": "@giver", "after": [1]}), "stage_graph.a.after")
        self.assertConfigError({}, "stage_graph")
        self.assertConfigError({"a": 3}, "stage_graph.a")

    def test_duplicate_stage_in_nodes(self):
        with self.assertRaises(ConfigError):
            StageGraph([StageNode("a"), StageNode("a")])


class OrderAndQueryTests(unittest.TestCase):
    def setUp(self):
        self.g = graph(HANDOVER)

    def test_topological_order_is_stable_by_declaration(self):
        self.assertEqual(self.g.order, ("reach", "grasp", "ready", "take", "done"))

    def test_order_respects_late_declared_prerequisites(self):
        g = graph(tables(c={"arm": "@giver", "after": ["a", "b"]}, b={"arm": "@giver"}, a={"arm": "@giver"}))
        self.assertEqual(g.order, ("b", "a", "c"))

    def test_arms_and_stages_for(self):
        self.assertEqual(self.g.arms(), ("left", "right"))
        self.assertEqual(self.g.stages_for("left"), ("reach", "grasp", "done"))
        self.assertEqual(self.g.stages_for("right"), ("ready", "take"))

    def test_sync_points(self):
        self.assertEqual(self.g.sync_points(), ("take", "done"))      # done: prerequisite on another arm
        same = graph(tables(a={"arm": "@giver"}, b={"arm": "@giver", "after": ["a"]}))
        self.assertEqual(same.sync_points(), ())

    def test_parallel(self):
        self.assertTrue(self.g.is_parallel("ready", "reach"))
        self.assertTrue(self.g.is_parallel("grasp", "ready"))
        self.assertFalse(self.g.is_parallel("reach", "grasp"))
        self.assertFalse(self.g.is_parallel("take", "ready"))
        self.assertFalse(self.g.is_parallel("reach", "reach"))
        self.assertEqual(self.g.parallel_groups(), (("reach", "grasp", "ready"),))

    def test_ready(self):
        self.assertEqual(self.g.ready(set()), ["reach", "ready"])
        self.assertEqual(self.g.ready({"reach"}), ["grasp", "ready"])
        self.assertEqual(self.g.ready({"reach", "grasp"}), ["ready"])
        self.assertEqual(self.g.ready({"reach", "grasp", "ready"}), ["take"])
        self.assertEqual(self.g.ready(self.g.order), [])

    def test_sinks_and_ancestors(self):
        self.assertEqual(self.g.sinks(), ("done",))
        self.assertEqual(self.g.ancestors("take"), {"reach", "grasp", "ready"})

    def test_reached_needs_prerequisites(self):
        flags = dict.fromkeys(self.g.order, False)
        flags.update(take=True, ready=True)
        self.assertEqual(self.g.reached(flags), {"ready"})


class ChainTests(unittest.TestCase):
    def test_from_chain(self):
        g = StageGraph.from_chain(["a", "b", "c"], "main")
        self.assertEqual(g.order, ("a", "b", "c"))
        self.assertEqual(g.after("c"), ("b",))
        self.assertEqual(g.arms(), ("main",))
        self.assertEqual(g.sync_points(), ())
        self.assertEqual(g.parallel_groups(), ())
        self.assertFalse(g.gated)
        self.assertEqual(g.ready({"a"}), ["b"])

    def test_chain_without_arm(self):
        self.assertEqual(StageGraph.from_chain(["a"]).arms(), (None,))


class EveryTaskTests(unittest.TestCase):
    SOURCES = {"repo": None, "basic": FIXTURES_DIR / "tasks" / "basic",
               "generation": FIXTURES_DIR / "tasks" / "generation", "two_arm": FIXTURES_DIR / "tasks" / "two_arm"}

    def test_every_task_loads_and_chain_graphs_match_v4_order(self):
        for label, folder in self.SOURCES.items():
            with temp_env(S2R_TASKS_DIR=folder or REPO_ROOT / "tasks", S2R_SCENE_DIR=FIXTURES_DIR / "scenes" / "fx_two_arm"):
                clear_task_cache()
                names = available_tasks()
                self.assertTrue(names, label)
                for name in names:
                    with self.subTest(source=label, task=name):
                        task = load_task(name)
                        for episode in task.episode_tasks():
                            graph_ = episode.stage_graph
                            raw = episode.spec.raw
                            if "stage_graph" in raw:
                                self.assertTrue(graph_.gated)
                                continue
                            self.assertEqual(graph_.order, tuple(episode.stages))
                            self.assertEqual(graph_, StageGraph.from_chain(episode.stages))
                            if "order" in raw.get("stages", {}):
                                self.assertEqual(graph_.order, tuple(raw["stages"]["order"]))
                            self.assertEqual(len(graph_.arms()), 1)
                clear_task_cache()
