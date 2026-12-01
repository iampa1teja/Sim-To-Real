"""M-7 dataset tools: a small fake-backend generation (two-arm handover and a one-arm task) and then list_datasets and
dataset_summary on what it produced, plus path safety."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from mcp_jobs_testkit import JobsCase
from mcp_testkit import run_session

QUOTAS = {"success": 2, "failure": 2, "recovery": 1}
TWO_ARM = {"task": "fx2_handover", "scene": "fx_two_arm", "quotas": QUOTAS, "master_seed": 3}
ONE_ARM = {"task": "fx_touch", "scene": "rpd_meeting_room", "quotas": QUOTAS, "master_seed": 1}


def call(tool, **args):
    async def body(s):
        return await s.call(tool, **args)

    return run_session(body)


def ok(tool, **args):
    is_error, data = call(tool, **args)
    assert not is_error, data
    return data


class DatasetToolsTest(JobsCase):
    @classmethod
    def generate(cls, case, config):
        started = ok("start_generation", config=config, backend="fake")
        job = case.wait_state(started["job_id"], ("succeeded", "failed"), 300)
        case.assertEqual(job["state"], "succeeded", job)
        return Path(job["result"]["datasets"][config["task"]]["root"])

    def test_two_arm_dataset_summary(self):
        root = self.generate(self, TWO_ARM)
        summary = ok("dataset_summary", root=str(root))
        self.assertEqual(summary["task"], "fx2_handover")
        self.assertEqual(summary["scene"], "fx_two_arm")
        self.assertEqual(summary["episodes"], 5)
        self.assertEqual(summary["episodes_by_kind"], {"success": 2, "failure": 2, "recovery": 1})
        self.assertEqual(len(summary["joint_names"]), 12)
        self.assertEqual(summary["joint_names"][0], "left_shoulder_pan.pos")
        self.assertEqual(summary["joint_names"][11], "right_gripper.pos")
        self.assertEqual(summary["cameras"], ["left_wrist_cam", "right_wrist_cam", "room"])
        self.assertEqual(summary["fps"], 30)
        self.assertGreater(summary["frames"], 100)
        self.assertEqual(summary["audit"]["status"], "passed", summary["audit"])
        self.assertTrue(summary["audit"]["ran"])
        self.assertEqual(summary["audit"]["failed_checks"], [])
        # the failed episodes are labelled with a stage and the arm that failed
        self.assertTrue(summary["failure_stages"], summary)
        self.assertTrue(set(summary["failure_stages"]) <= {"reach", "grasp", "lift", "at_meeting", "receiver_ready",
                                                           "handover", "released", "success"})
        self.assertTrue(set(summary["failure_arms"]) <= {"left", "right"})
        self.assertEqual(sum(summary["failure_stages"].values()), 2)
        self.assertTrue((root / "meta" / "audit_report.json").is_file())
        again = ok("dataset_summary", root=str(root))
        self.assertEqual(again["audit"]["status"], "passed")
        self.assertFalse(again["audit"]["ran"], "a current passing audit is reused")

    def test_audit_runs_again_when_the_dataset_changed(self):
        root = self.generate(self, ONE_ARM)
        self.assertTrue(ok("dataset_summary", root=str(root))["audit"]["ran"])
        sidecar = sorted((root / "task_meta").glob("episode_*.json"))[0]
        data = json.loads(sidecar.read_text())
        data["instruction"] = data["instruction"] + " (edited)"
        sidecar.write_text(json.dumps(data))
        audit = ok("dataset_summary", root=str(root))["audit"]
        self.assertTrue(audit["ran"])
        skipped = ok("dataset_summary", root=str(root), run_audit=False)["audit"]
        self.assertIn(skipped["status"], ("passed", "failed", "skipped"))

    def test_audit_result_is_reported_when_the_dataset_folder_is_read_only(self):
        # Datasets written by the container's root user are read-only on the host: the audit still runs and its
        # result is returned; only storing the report is skipped (and said so).
        root = self.generate(self, ONE_ARM)
        meta = root / "meta"
        meta.chmod(0o555)
        try:
            audit = ok("dataset_summary", root=str(root))["audit"]
        finally:
            meta.chmod(0o755)
        self.assertEqual(audit["status"], "passed", audit)
        self.assertTrue(audit["ran"])
        self.assertIn("report not stored", audit["message"] or "")
        self.assertFalse((meta / "audit_report.json").exists())

    def test_one_arm_dataset_summary_and_listing(self):
        one = self.generate(self, ONE_ARM)
        two = self.generate(self, TWO_ARM)
        summary = ok("dataset_summary", root=str(one))
        self.assertEqual(summary["episodes"], 5)
        self.assertEqual(len(summary["joint_names"]), 6)
        self.assertEqual(summary["audit"]["status"], "passed", summary["audit"])
        self.assertEqual(summary["failure_arms"], {})
        listing = ok("list_datasets")
        self.assertEqual(listing["datasets_root"], str(self.datasets.resolve()))
        rows = {r["task"]: r for r in listing["datasets"]}
        self.assertEqual(set(rows), {"fx_touch", "fx2_handover"})
        self.assertEqual(rows["fx2_handover"]["episodes"], 5)
        self.assertEqual(rows["fx2_handover"]["root"], str(two.resolve()))
        self.assertEqual(rows["fx_touch"]["audit"], "passed")
        self.assertEqual(rows["fx2_handover"]["audit"], "none")
        self.assertEqual(rows["fx_touch"]["scene"], "rpd_meeting_room")
        only = ok("list_datasets", root=str(one.parent))
        self.assertEqual([r["task"] for r in only["datasets"]], ["fx_touch"])

    def test_paths_outside_the_datasets_folder_are_refused(self):
        for tool, args in (("dataset_summary", {"root": str(self.tmp)}), ("list_datasets", {"root": "/etc"})):
            with self.subTest(tool=tool):
                is_error, data = call(tool, **args)
                self.assertEqual((is_error, data["error"]["code"]), (True, "validation_failed"))
                self.assertIn("outside the datasets folder", data["error"]["message"])

    def test_a_folder_that_is_not_a_dataset_is_not_found(self):
        (self.datasets / "empty").mkdir()
        is_error, data = call("dataset_summary", root=str(self.datasets / "empty"))
        self.assertEqual((is_error, data["error"]["code"]), (True, "not_found"))

    def test_listing_an_empty_datasets_folder(self):
        self.assertEqual(ok("list_datasets")["datasets"], [])


if __name__ == "__main__":
    unittest.main()
