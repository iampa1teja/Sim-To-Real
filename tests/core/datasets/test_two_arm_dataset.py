"""V5 R-11: the two-arm additions to sidecars, the lite writer and the audit (12 joints, 3 cameras)."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.datasets.audit import audit_dataset
from core.datasets.frames import LiteDatasetWriter, dataset_features
from core.datasets.task_meta import list_sidecars, read_sidecar, validate_sidecar, write_sidecar
from core.generate.errors import SchemaError
from core.generate.scene_run import scene_arm_rows, scene_feature_names
from core.scenes import load_scene
from support import FIXTURES_DIR, clear_task_cache, temp_env
from test_generation_two_arm import CAMERA_SIZE, QUOTAS, SCENE_DIR, TASK, TASKS_DIR, TwoArmBase


class FeatureTests(unittest.TestCase):
    def test_dataset_features_name_both_arms_and_every_camera(self):
        names = [f"{p}{n}.pos" for p in ("left_", "right_") for n in ("a", "b", "c")]
        features = dataset_features(names, {"room": dict(CAMERA_SIZE), "left_wrist_cam": dict(CAMERA_SIZE)})
        self.assertEqual(features["action"], {"dtype": "float32", "shape": (6,), "names": names})
        self.assertEqual(features["observation.state"], features["action"])
        self.assertEqual(features["observation.images.room"],
                         {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channels"]})
        self.assertEqual(sorted(features), ["action", "observation.images.left_wrist_cam", "observation.images.room",
                                            "observation.state"])
        self.assertEqual(list(dataset_features(names)), ["observation.state", "action"])

    def test_lite_writer_declares_cameras_only_when_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = LiteDatasetWriter(Path(tmp) / "a", fps=30, joint_names=("x", "y"))
            self.assertFalse(any(k.startswith("observation.images") for k in plain._info["features"]))
            two = LiteDatasetWriter(Path(tmp) / "b", fps=30, joint_names=("x", "y"), cameras={"room": dict(CAMERA_SIZE)})
            self.assertEqual(two._info["features"]["observation.images.room"]["shape"], [48, 64, 3])
            with self.assertRaises(ValueError):          # reopening with other cameras is a layout change
                LiteDatasetWriter(Path(tmp) / "b", fps=30, joint_names=("x", "y"))


class SidecarTests(TwoArmBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.root, _, _ = cls.run_dataset(cls, "one", quotas={"success": 1, "failure": 1, "recovery": 0})
        cls.success = read_sidecar(cls.root, next(i for i in list_sidecars(cls.root)
                                                  if read_sidecar(cls.root, i)["kind"] == "success"))
        cls.failure = read_sidecar(cls.root, next(i for i in list_sidecars(cls.root)
                                                  if read_sidecar(cls.root, i)["kind"] == "failure"))

    def broken(self, base, **changes):
        payload = copy.deepcopy(base)
        payload.update(changes)
        return payload

    def test_generated_sidecars_validate(self):
        validate_sidecar(self.success)
        validate_sidecar(self.failure)

    def test_a_one_arm_sidecar_needs_none_of_the_new_keys(self):
        plain = {k: v for k, v in self.success.items() if k not in
                 ("arms", "failure_arm", "failure_stage", "furthest_by_arm", "guard", "arm_contacts", "arm_overlap_frames", "min_arm_distance_m")}
        validate_sidecar(plain)

    def test_bad_values_are_schema_errors(self):
        arms = self.success["arms"]
        bad = {
            "empty arms": dict(arms=[]),
            "duplicate arm ids": dict(arms=[arms[0], dict(arms[1], id="left")]),
            "duplicate joint names": dict(arms=[arms[0], dict(arms[1], joint_names=arms[0]["joint_names"])]),
            "joint count mismatch": dict(arms=[arms[0]]),
            "unknown arm key": dict(arms=[dict(arms[0], extra=1), arms[1]]),
            "failure arm unknown": dict(failure_arm="middle"),
            "failure stage unknown": dict(failure_stage="nowhere"),
            "failure label on a success": dict(failure_arm="left", failure_stage="reach"),
            "furthest unknown arm": dict(furthest_by_arm={"middle": None}),
            "furthest unknown stage": dict(furthest_by_arm={"left": "nowhere"}),
            "guard keys": dict(guard={"interventions": 1}),
            "guard negative": dict(guard={"interventions": -1, "by_arm": {}}),
            "contacts negative": dict(arm_contacts=-1),
            "contacts float": dict(arm_contacts=0.5),
            "overlap negative": dict(arm_overlap_frames=-1),
            "distance string": dict(min_arm_distance_m="near"),
        }
        for name, change in bad.items():
            with self.subTest(name), self.assertRaises(SchemaError):
                validate_sidecar(self.broken(self.success, **change))

    def test_arm_contacts_and_distance_are_accepted(self):
        validate_sidecar(self.broken(self.success, arm_contacts=0, arm_overlap_frames=2, min_arm_distance_m=0.03))
        validate_sidecar(self.broken(self.success, min_arm_distance_m=None))

    def test_failure_sidecar_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_sidecar(tmp, self.failure)
            self.assertEqual(read_sidecar(tmp, self.failure["episode_index"])["failure_arm"], self.failure["failure_arm"])


class AuditLayoutTests(TwoArmBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.root, _, _ = cls.run_dataset(cls, "base", quotas={"success": 1, "failure": 1, "recovery": 0})

    def copy(self):
        dst = self.tmp / f"copy_{len(list(self.tmp.glob('copy_*')))}"
        shutil.copytree(self.root, dst)
        return dst

    def edit_info(self, root, edit):
        path = root / "meta" / "info.json"
        info = json.loads(path.read_text())
        edit(info)
        path.write_text(json.dumps(info))

    def failed(self, root):
        report = audit_dataset(root)
        return {c["name"]: c["details"] for c in report.checks if not c["passed"]}

    def test_the_two_arm_dataset_passes(self):
        self.assertEqual(self.failed(self.root), {})

    def test_a_narrower_declared_joint_count_is_rejected(self):
        root = self.copy()
        self.edit_info(root, lambda i: [i["features"][k].update(names=i["features"][k]["names"][:6], shape=[6])
                                         for k in ("action", "observation.state")])
        self.assertIn("sidecars_valid", self.failed(root))

    def test_action_and_state_must_agree(self):
        root = self.copy()
        self.edit_info(root, lambda i: i["features"]["action"].update(names=i["features"]["action"]["names"][:11]))
        self.assertIn("sidecars_valid", self.failed(root))

    def test_renamed_joints_differ_from_the_scene(self):
        root = self.copy()

        def rename(info):
            for key in ("action", "observation.state"):
                info["features"][key]["names"] = [n.replace("left_", "l_") for n in info["features"][key]["names"]]
        self.edit_info(root, rename)
        self.assertIn("sidecars_valid", self.failed(root))

    def test_a_missing_or_extra_camera_is_rejected(self):
        root = self.copy()
        self.edit_info(root, lambda i: i["features"].pop("observation.images.right_wrist_cam"))
        self.assertIn("sidecars_valid", self.failed(root))
        root = self.copy()
        self.edit_info(root, lambda i: i["features"].update({"observation.images.top": dict(i["features"]["observation.images.room"])}))
        self.assertIn("sidecars_valid", self.failed(root))

    def test_a_dataset_without_cameras_is_fine(self):
        root = self.copy()
        self.edit_info(root, lambda i: [i["features"].pop(k) for k in [k for k in i["features"] if "images" in k]])
        self.assertEqual(self.failed(root), {})

    def test_an_arms_entry_that_disagrees_with_the_features_is_rejected(self):
        root = self.copy()
        for index in list_sidecars(root):
            sc = read_sidecar(root, index)
            sc["arms"][1]["joint_names"] = list(reversed(sc["arms"][1]["joint_names"]))
            path = root / "task_meta" / f"episode_{index:06d}.json"
            path.write_text(json.dumps(sc, sort_keys=True))
        self.assertIn("sidecars_valid", self.failed(root))

    def test_the_trajectory_fingerprint_depends_on_the_arm_ids(self):
        root = self.copy()
        for index in list_sidecars(root):
            sc = read_sidecar(root, index)
            sc["arms"][0]["id"] = "first"
            if sc["failure_arm"] == "left":
                sc["failure_arm"] = "first"
            sc["furthest_by_arm"] = {("first" if k == "left" else k): v for k, v in sc["furthest_by_arm"].items()}
            sc["guard"]["by_arm"] = {}
            (root / "task_meta" / f"episode_{index:06d}.json").write_text(json.dumps(sc, sort_keys=True))
        self.assertIn("fingerprints_recomputed", self.failed(root))

    def test_a_declared_video_without_a_file_is_rejected_in_a_lerobot_dataset(self):
        root = self.copy()
        self.edit_info(root, lambda i: i.update(codebase_version="v3.0"))
        self.assertIn("sidecars_valid", self.failed(root))
        for camera in ("room", "left_wrist_cam", "right_wrist_cam"):
            folder = root / "videos" / f"observation.images.{camera}" / "chunk-000"
            folder.mkdir(parents=True)
            (folder / "file-000.mp4").write_bytes(b"\0")
        self.assertNotIn("sidecars_valid", self.failed(root))

    def test_one_arm_v4_failure_cases_are_still_rejected(self):
        root = self.copy()
        victim = list_sidecars(root)[0]
        sc = read_sidecar(root, victim)
        sc["stage"] = [0] * len(sc["stage"])             # labels that differ from the frame data
        (root / "task_meta" / f"episode_{victim:06d}.json").write_text(json.dumps(sc, sort_keys=True))
        failed = self.failed(root)
        self.assertIn("labels_match", failed)


if __name__ == "__main__":
    unittest.main()
