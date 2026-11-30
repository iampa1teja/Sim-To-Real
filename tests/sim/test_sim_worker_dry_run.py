"""The pure parts of the sim worker's ``dry_run`` op (frame writer, camera choice, subsampling, argument checks) and its
wiring into the worker's op table. The Isaac part runs in the container (tools/sim_checks, README of s2r_mcp)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim import worker, worker_dry_run as dry
from sim.worker_util import WorkerError


class FrameWriterTest(unittest.TestCase):
    def test_keeps_only_the_chosen_camera_and_copies_the_frames(self):
        writer = dry.FrameWriter(Path(tempfile.gettempdir()), "room")
        image = np.zeros((4, 6, 3), np.uint8)
        writer.add_frame(None, None, {"room": image, "wrist": np.ones((2, 2, 3), np.uint8)}, "t", None)
        image[:] = 9
        writer.add_frame(None, None, {"wrist": image}, "t", None)
        frames = writer.take()
        self.assertEqual(len(frames), 1)
        self.assertEqual(int(frames[0].max()), 0)
        self.assertEqual(writer.take(), [])

    def test_without_a_camera_nothing_is_kept_but_frames_count(self):
        writer = dry.FrameWriter(Path("."), None)
        writer.add_frame(None, None, {"room": np.zeros((2, 2, 3), np.uint8)}, "t", None)
        self.assertEqual(writer.count, 1)
        self.assertEqual(writer.take(), [])
        self.assertEqual((writer.episode_count(), writer.episode_lengths()), (0, []))
        with self.assertRaises(RuntimeError):
            writer.save_episode()


class HelpersTest(unittest.TestCase):
    def test_room_camera_choice(self):
        self.assertEqual(dry.pick_room_camera(["left_wrist_cam", "room", "right_wrist_cam"]), "room")
        self.assertEqual(dry.pick_room_camera(["wrist", "realsense_rgb"]), "realsense_rgb")
        self.assertEqual(dry.pick_room_camera(["wrist"]), "wrist")
        self.assertIsNone(dry.pick_room_camera([]))

    def test_subsample_keeps_first_and_last_and_the_limit(self):
        frames = [np.full((1, 1, 3), i % 256, np.uint8) for i in range(1000)]
        picked = dry.subsample(frames, 300)
        self.assertEqual(len(picked), 300)
        self.assertIs(picked[0], frames[0])
        self.assertIs(picked[-1], frames[-1])
        short = frames[:10]
        self.assertIs(dry.subsample(short, 300), short)

    def test_outcome_shape(self):
        result = SimpleNamespace(success=False, status=SimpleNamespace(value="rejected"),
                                 reason=SimpleNamespace(value="expert_failed"), failure_mode="never_grasped",
                                 furthest_stage="reach", num_frames=42)
        row = dry.episode_outcome(3, SimpleNamespace(seed=11), result, {"failure_stage": "grasp", "failure_arm": "left"},
                                  "/x/a.mp4")
        self.assertEqual(row, {"index": 3, "seed": 11, "success": False, "status": "rejected",
                               "reason": "expert_failed", "failure_mode": "never_grasped", "furthest_stage": "reach",
                               "failure_stage": "grasp", "failure_arm": "left", "frames": 42, "video": "/x/a.mp4",
                               "error": None})

    def test_bad_arguments_are_bad_requests(self):
        for kwargs in (dict(task="Bad Name", scene="s"), dict(task="t", scene="../x"), dict(task="t", scene="s", episodes=0),
                       dict(task="t", scene="s", episodes=51), dict(task="t", scene="s", seed=-1),
                       dict(task="t", scene="s", video=True, video_dir=None)):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(WorkerError) as ctx:
                    dry.dry_run(**kwargs)
                self.assertEqual(ctx.exception.code, "bad_request")


class WiringTest(unittest.TestCase):
    def test_dry_run_is_an_op_of_the_worker(self):
        self.assertIn("dry_run", worker.OP_NAMES)
        ops = worker.build_ops("cuda:0", 0.0)
        self.assertIn("dry_run", ops)
        self.assertEqual(ops["ping"]()["ops"], list(worker.OP_NAMES))

    def test_a_malformed_dry_run_request_is_answered_with_bad_request(self):
        dispatcher = worker.Dispatcher(worker._wrap_worker_errors(worker.build_ops("cuda:0", 0.0)))
        reply = dispatcher.handle({"op": "dry_run", "task": "t"})
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["error"]["code"], "bad_request")


if __name__ == "__main__":
    unittest.main()
