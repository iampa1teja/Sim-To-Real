"""The in-process fake sim worker of ``fake_sim_worker`` plus a ``dry_run`` op that returns the real result shape."""

from __future__ import annotations

from typing import Any

from fake_sim_worker import FakeWorker

from sim.worker import OpError

CONTAINER_VIDEOS = "/workspace/s2r/outputs"


def fake_dry_run_op(calls: list[dict[str, Any]]):
    def dry_run(task, scene, episodes=5, seed=0, video=True, video_dir=None, tasks_dir=None, scenes_root=None):
        calls.append({"op": "dry_run", "task": task, "scene": scene, "episodes": episodes, "seed": seed, "video": video,
                      "video_dir": video_dir, "tasks_dir": tasks_dir, "scenes_root": scenes_root})
        if task == "ghost":
            raise OpError("not_found", "unknown task 'ghost'")
        outcomes = []
        for index in range(episodes):
            ok = index % 2 == 0
            outcomes.append({"index": index, "seed": seed + index, "success": ok, "status": "accepted" if ok else
                             "rejected", "reason": None if ok else "expert_failed", "failure_mode": None if ok else
                             "never_grasped", "furthest_stage": "reach" if not ok else "success",
                             "failure_stage": None if ok else "grasp", "failure_arm": None if ok else "left",
                             "frames": 90, "video": f"{video_dir}/{task}_ep{index:02d}.mp4" if video else None,
                             "error": None})
        return {"task": task, "scene": scene, "episodes": episodes, "stages": ["reach", "grasp", "success"],
                "outcomes": outcomes, "videos": [o["video"] for o in outcomes if o["video"]], "wall_time_s": 4.5}

    return dry_run


class DryRunWorker(FakeWorker):
    """FakeWorker with ``dry_run``; ``calls`` records every request."""

    def __init__(self, delay_s: float = 0.0) -> None:
        super().__init__(delay_s)
        self.dispatcher.ops["dry_run"] = fake_dry_run_op(self.calls)
