"""SceneConfig / ArmInstance validation and the mirror_of rule (R-5)."""

import math
import unittest
from pathlib import Path

from core.generate.errors import ConfigError
from core.scenes.config import ArmInstance, SceneConfig, build_scene_config

ARM = {"id": "main", "type": "so101", "position": [0.0, -0.25, 0.75], "yaw_deg": 90.0}
TABLE = {"size_m": [1.2, 0.8], "height_m": 0.75}


def scene(arms=None, **overrides):
    table = {"name": "t", "kind": "empty_table", "table": dict(TABLE), "arms": [dict(ARM)] if arms is None else arms}
    table.update(overrides)
    return table


def build(table):
    return build_scene_config(table, Path("/nonexistent/scene_dir"))


class SceneConfigTests(unittest.TestCase):
    def test_one_arm_has_empty_prefix_and_defaults(self):
        config = build(scene())
        self.assertIsInstance(config, SceneConfig)
        self.assertEqual(len(config.arms), 1)
        arm = config.arms[0]
        self.assertIsInstance(arm, ArmInstance)
        self.assertEqual((arm.id, arm.type, arm.prefix), ("main", "so101", ""))
        self.assertEqual(arm.position, (0.0, -0.25, 0.75))
        self.assertEqual(arm.table_normal, (0.0, 0.0, 1.0))
        self.assertEqual(arm.mount_correction_m, (0.0, 0.0, 0.0))
        self.assertIsNone(arm.table_z_m)
        self.assertEqual(config.env_cfg, "sim.envs.scene_env_cfg:SceneEnvCfg")

    def test_env_cfg_set_by_scene_is_kept(self):
        self.assertEqual(build(scene(env_cfg="a.b:C")).env_cfg, "a.b:C")

    def test_two_arms_get_id_prefixes(self):
        config = build(scene([dict(ARM, id="left"), dict(ARM, id="right")]))
        self.assertEqual([a.prefix for a in config.arms], ["left_", "right_"])

    def test_unknown_arm_keys_and_scene_keys_go_to_extra(self):
        config = build(scene([dict(ARM, mount_translation_source={"method": "x"})], generation_mjwarp_impratio=10.0))
        self.assertEqual(config.arms[0].extra["mount_translation_source"], {"method": "x"})
        self.assertEqual(config.extra["generation_mjwarp_impratio"], 10.0)

    def test_config_is_frozen(self):
        config = build(scene())
        with self.assertRaises(Exception):
            config.name = "other"
        with self.assertRaises(Exception):
            config.arms[0].id = "other"

    def test_scanned_room_paths(self):
        config = build(scene(kind="scanned_room", room_usd="usd/room.usdz", table={}))
        self.assertEqual(config.room_usd_path, Path("/nonexistent/scene_dir/usd/room.usdz"))
        self.assertEqual(config.room_usd_runtime_path, config.room_usd_path)

    def assert_config_error(self, table, *keys):
        with self.assertRaises(ConfigError) as caught:
            build(table)
        for key in keys:
            self.assertIn(key, str(caught.exception))

    def test_duplicate_arm_id(self):
        self.assert_config_error(scene([dict(ARM, id="a"), dict(ARM, id="a")]), "id", "not unique")

    def test_bad_arm_id(self):
        for bad in ("Left", "1arm", "a-b", "", None):
            with self.subTest(bad=bad):
                self.assert_config_error(scene([dict(ARM, id=bad)]), "id")

    def test_unknown_arm_type(self):
        self.assert_config_error(scene([dict(ARM, type="no_such_arm")]), "type", "no_such_arm")

    def test_bad_vectors(self):
        for key, bad in (("position", [0.0, 1.0]), ("position", [0.0, math.nan, 1.0]), ("position", "abc"),
                         ("table_normal", [0, 0, math.inf]), ("mount_correction_m", [0.0, 0.0, True])):
            with self.subTest(key=key, bad=bad):
                self.assert_config_error(scene([dict(ARM, **{key: bad})]), key)

    def test_missing_position(self):
        arm = {k: v for k, v in ARM.items() if k != "position"}
        self.assert_config_error(scene([arm]), "position")

    def test_scanned_room_needs_room_usd(self):
        self.assert_config_error(scene(kind="scanned_room"), "room_usd")

    def test_empty_table_needs_table(self):
        self.assert_config_error(scene(table={}), "scene.table")

    def test_unknown_kind(self):
        self.assert_config_error(scene(kind="outdoors"), "kind")

    def test_no_arms(self):
        self.assert_config_error(scene([]), "scene.arms")


class MirrorTests(unittest.TestCase):
    def test_mirror_copies_pose_mirrored_across_table_centre_y(self):
        right = dict(ARM, id="right", position=[-0.3, -0.3, 0.75], yaw_deg=25.0, home_joints={"Rotation": 0.5},
                     table_z_m=0.01)
        left = {"id": "left", "type": "so101", "mirror_of": "right"}
        config = build(scene([left, right]))                      # the mirrored arm may come first
        by_id = {a.id: a for a in config.arms}
        self.assertEqual(by_id["left"].position, (-0.3, 0.3, 0.75))
        self.assertEqual(by_id["left"].yaw_deg, 155.0)            # -25 - 2 * (-90): SO-101 forward is -y
        self.assertEqual(by_id["left"].home_joints, {"Rotation": 0.5})
        self.assertEqual(by_id["left"].table_z_m, 0.01)
        self.assertEqual(by_id["left"].prefix, "left_")
        self.assertNotIn("mirror_of", by_id["left"].extra)

    def test_mirror_yaw_rule_uses_the_workspace_bearing_centre(self):
        from core.scenes.config import forward_bearing_deg, mirror_yaw_deg
        self.assertEqual(forward_bearing_deg("so101"), -90.0)
        for yaw, expected in ((90.0, 90.0), (0.0, 180.0), (-90.0, -90.0), (180.0, 0.0), (45.0, 135.0)):
            with self.subTest(yaw=yaw):
                self.assertAlmostEqual(mirror_yaw_deg(yaw, -90.0), expected)
        self.assertEqual(mirror_yaw_deg(-30.0, 0.0), 30.0)         # forward = +x: plain negation
        self.assertEqual(mirror_yaw_deg(0.0, 0.0), 0.0)
        self.assertEqual(mirror_yaw_deg(180.0, 0.0), 180.0)        # (-180, 180]

    def test_mirror_plane_is_table_position_y(self):
        right = dict(ARM, id="right", position=[0.0, -0.1, 0.7])
        table = dict(TABLE, position=[0.0, 0.2])
        config = build(scene([right, {"id": "left", "type": "so101", "mirror_of": "right"}], table=table))
        self.assertAlmostEqual(config.arms[1].position[1], 0.5)

    def test_explicit_keys_on_mirrored_arm_win(self):
        right = dict(ARM, id="right", position=[0.0, -0.3, 0.75], yaw_deg=30.0)
        left = {"id": "left", "type": "so101", "mirror_of": "right", "yaw_deg": 7.0, "table_z_m": 0.5}
        config = build(scene([right, left]))
        self.assertEqual(config.arms[1].yaw_deg, 7.0)
        self.assertEqual(config.arms[1].table_z_m, 0.5)
        self.assertEqual(config.arms[1].position, (0.0, 0.3, 0.75))

    def test_mirror_of_unknown_or_self_or_cycle(self):
        for arms in ([dict(ARM, id="a"), {"id": "b", "type": "so101", "mirror_of": "zzz"}],
                     [dict(ARM, id="a", mirror_of="a")],
                     [{"id": "a", "type": "so101", "mirror_of": "b"}, {"id": "b", "type": "so101", "mirror_of": "a"}]):
            with self.subTest(arms=arms), self.assertRaises(ConfigError) as caught:
                build(scene(arms))
            self.assertIn("mirror_of", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
