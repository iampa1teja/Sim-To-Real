"""V5 R-10: InterArmGuard on synthetic arms (proximity hold, priority, zone lock) and the guard config table."""

import unittest

import numpy as np

from core.expert.guard import InterArmGuard, ZoneBox, guard_from_config, min_arm_clearance
from core.generate.errors import ConfigError


class PointArm:
    """A fake chain whose joint vector is its position: a body link at q and a hand link 0.1 m above it."""

    q_names = ("x", "y", "z")

    def _pose(self, offset):
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(offset, dtype=float)
        return pose

    def link_poses(self, q):
        q = np.asarray(q, dtype=float)
        return {"body": self._pose(q), "hand": self._pose(q + (0, 0, 0.1))}

    def fk(self, q, frame="tcp"):
        return self._pose(np.asarray(q, dtype=float) + (0, 0, 0.1))


def guard(**kwargs):
    kwargs.setdefault("min_distance_m", 0.1)
    kwargs.setdefault("link_radius_m", 0.05)
    result = InterArmGuard(**kwargs)
    return result.bind({"a": PointArm(), "b": PointArm()}, {"a": ("hand",), "b": ("hand",)})


def q(x, y=0.0, z=0.0):
    return np.array([x, y, z], dtype=float)


class ProximityTests(unittest.TestCase):
    def test_one_arm_is_a_no_op(self):
        single = InterArmGuard().bind({"a": PointArm()})
        out = single.filter({"a": q(0)}, {"a": q(5)})
        self.assertTrue(np.array_equal(out["a"], q(5)))
        self.assertEqual(single.interventions, 0)

    def test_clear_motion_passes_unchanged(self):
        g = guard()
        out = g.filter({"a": q(0), "b": q(1)}, {"a": q(0.1), "b": q(0.9)})
        self.assertTrue(np.array_equal(out["a"], q(0.1)) and np.array_equal(out["b"], q(0.9)))
        self.assertEqual(g.interventions, 0)

    def test_lower_priority_arm_is_held_when_the_gap_would_shrink_below_the_minimum(self):
        g = guard(priority=("a", "b"))
        # centres 0.25 apart -> gap 0.15 now; b commands 0.15 apart -> gap 0.05 < 0.1
        out = g.filter({"a": q(0), "b": q(0.25)}, {"a": q(0), "b": q(0.15)})
        self.assertTrue(np.array_equal(out["b"], q(0.25)))
        self.assertTrue(np.array_equal(out["a"], q(0)))
        self.assertEqual((g.interventions, g.by_arm), (1, {"b": 1}))
        self.assertIn("proximity", g.events[0]["reason"])

    def test_priority_decides_who_yields(self):
        g = guard(priority=("b", "a"))
        out = g.filter({"a": q(0.25), "b": q(0)}, {"a": q(0.15), "b": q(0)})
        self.assertTrue(np.array_equal(out["a"], q(0.25)))
        self.assertEqual(g.by_arm, {"a": 1})

    def test_default_priority_is_scene_order(self):
        g = guard()
        g.filter({"a": q(0), "b": q(0.25)}, {"a": q(0.05), "b": q(0.2)})
        self.assertEqual(g.by_arm, {"b": 1})

    def test_both_arms_are_held_when_the_lower_one_standing_still_is_not_enough(self):
        g = guard(priority=("a", "b"))
        out = g.filter({"a": q(0), "b": q(0.25)}, {"a": q(0.12), "b": q(0.25)})
        self.assertTrue(np.array_equal(out["a"], q(0)) and np.array_equal(out["b"], q(0.25)))
        self.assertEqual(g.by_arm, {"b": 1, "a": 1})
        self.assertEqual(g.interventions, 2)

    def test_moving_apart_from_a_too_close_pose_is_allowed(self):
        g = guard()
        out = g.filter({"a": q(0), "b": q(0.12)}, {"a": q(0), "b": q(0.2)})
        self.assertTrue(np.array_equal(out["b"], q(0.2)))
        self.assertEqual(g.interventions, 0)

    def test_bodies_are_still_checked_in_a_handover(self):
        g = guard()
        out = g.filter({"a": q(0), "b": q(0.25)}, {"a": q(0), "b": q(0.15)}, handover=True)
        self.assertTrue(np.array_equal(out["b"], q(0.25)))
        self.assertEqual(g.interventions, 1)

    def test_hands_alone_do_not_trigger_in_handover_mode(self):
        class Hands(PointArm):
            def link_poses(self, q):
                return {"hand": self._pose(np.asarray(q, dtype=float))}

            def fk(self, q, frame="tcp"):
                return self._pose(q)

        g = InterArmGuard(0.1, link_radius_m=0.05).bind({"a": Hands(), "b": Hands()}, {"a": ("hand",), "b": ("hand",)})
        out = g.filter({"a": q(0), "b": q(1)}, {"a": q(0), "b": q(0.01)}, handover=True)
        self.assertTrue(np.array_equal(out["b"], q(0.01)))
        self.assertEqual(g.interventions, 0)
        out = g.filter({"a": q(0), "b": q(1)}, {"a": q(0), "b": q(0.01)}, handover=False)
        self.assertTrue(np.array_equal(out["b"], q(1)))

    def test_reset_clears_counts_and_locks(self):
        g = guard(shared_zones=[ZoneBox((0, 0, 0), (1, 1, 1))])
        g.filter({"a": q(5), "b": q(7)}, {"a": q(0.5), "b": q(7)})
        self.assertTrue(g.locks)
        g.reset()
        self.assertEqual((g.interventions, g.events, g.locks), (0, [], {}))


class ZoneTests(unittest.TestCase):
    ZONE = ZoneBox((-0.5, -0.5, -1.0), (0.5, 0.5, 1.0))        # TCPs sit 0.1 above the joint position

    def zone_guard(self):
        return guard(min_distance_m=0.0, link_radius_m=0.0, shared_zones=[self.ZONE], priority=("a", "b"))

    def test_first_arm_to_enter_owns_the_zone_and_the_other_is_held_outside(self):
        g = self.zone_guard()
        out = g.filter({"a": q(2), "b": q(-2)}, {"a": q(0.3), "b": q(-0.3)})
        self.assertTrue(np.array_equal(out["a"], q(0.3)))
        self.assertTrue(np.array_equal(out["b"], q(-2)))          # held at its current joint vector
        self.assertEqual(g.locks, {0: "a"})
        self.assertEqual(g.by_arm, {"b": 1})
        self.assertEqual(g.events[0]["reason"], "zone:0")

    def test_the_lock_is_exclusive_while_the_owner_stays_inside(self):
        g = self.zone_guard()
        g.filter({"a": q(2), "b": q(-2)}, {"a": q(0.3), "b": q(-2)})
        for _ in range(3):
            out = g.filter({"a": q(0.3), "b": q(-2)}, {"a": q(0.2), "b": q(-0.2)})
            self.assertTrue(np.array_equal(out["b"], q(-2)))
            self.assertTrue(np.array_equal(out["a"], q(0.2)))
        self.assertEqual(g.interventions, 3)

    def test_the_lock_is_released_when_the_owner_leaves_and_the_other_may_enter(self):
        g = self.zone_guard()
        g.filter({"a": q(2), "b": q(-2)}, {"a": q(0.3), "b": q(-2)})
        out = g.filter({"a": q(0.3), "b": q(-2)}, {"a": q(2), "b": q(-0.3)})      # a leaves while b wants in
        # a's TCP is still in the zone (current), so the lock holds for this step ...
        self.assertTrue(np.array_equal(out["b"], q(-2)) or g.locks == {0: "b"})
        out = g.filter({"a": q(2), "b": q(-2)}, {"a": q(2), "b": q(-0.3)})
        self.assertTrue(np.array_equal(out["b"], q(-0.3)))
        self.assertEqual(g.locks, {0: "b"})

    def test_simultaneous_entry_goes_to_the_higher_priority_arm(self):
        g = self.zone_guard()
        out = g.filter({"a": q(2), "b": q(-2)}, {"a": q(0.2), "b": q(-0.2)})
        self.assertEqual(g.locks, {0: "a"})
        self.assertTrue(np.array_equal(out["b"], q(-2)))

    def test_zones_are_not_enforced_in_a_handover(self):
        g = self.zone_guard()
        out = g.filter({"a": q(2), "b": q(-2)}, {"a": q(0.3), "b": q(-0.3)}, handover=True)
        self.assertTrue(np.array_equal(out["a"], q(0.3)) and np.array_equal(out["b"], q(-0.3)))
        self.assertEqual(g.interventions, 0)

    def test_an_arm_already_inside_may_leave(self):
        g = self.zone_guard()
        g.filter({"a": q(0.3), "b": q(-0.3)}, {"a": q(0.3), "b": q(-0.3)})     # a gets the lock first (priority)
        out = g.filter({"a": q(0.3), "b": q(-0.3)}, {"a": q(0.3), "b": q(-2)})
        self.assertTrue(np.array_equal(out["b"], q(-2)))


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        g = guard_from_config(None)
        self.assertEqual((g.min_distance_m, g.link_radius_m, g.zones, g.priority), (0.06, 0.04, (), ()))

    def test_full_table_with_roles(self):
        g = guard_from_config({"min_distance_m": 0.03, "link_radius_m": 0.02, "priority": ["@giver", "right"],
                               "shared_zones": [{"min": [0, 0, 0], "max": [1, 1, 1]}]},
                              arm_roles={"giver": "left"})
        self.assertEqual((g.min_distance_m, g.link_radius_m, g.priority), (0.03, 0.02, ("left", "right")))
        self.assertEqual(g.zones, (ZoneBox((0, 0, 0), (1, 1, 1)),))

    def test_errors(self):
        for table in ({"nope": 1}, {"min_distance_m": -1}, {"link_radius_m": "x"}, {"priority": ["@who"]},
                      {"shared_zones": [{"min": [0, 0, 0]}]}, {"shared_zones": [{"min": [1, 0, 0], "max": [0, 1, 1]}]},
                      {"shared_zones": [{"min": [0, 0], "max": [1, 1, 1]}]}, {"priority": "a"}):
            with self.subTest(table=table), self.assertRaises(ConfigError):
                guard_from_config(table)

    def test_priority_must_name_known_arms_when_bound(self):
        with self.assertRaises(ConfigError):
            InterArmGuard(priority=("zzz",)).bind({"a": PointArm(), "b": PointArm()})


if __name__ == "__main__":
    unittest.main()
