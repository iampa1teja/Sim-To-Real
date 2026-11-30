"""The ``dry_run`` op of the sim worker: run N success-kind expert episodes of a task in the already-loaded app.

It builds the task's generate env on the scene (the same env, expert and episode loop as ``scripted_generate``), runs
``core.generate.loop.run_episode`` once per episode with a writer that keeps the room-camera frames instead of saving
a dataset, encodes one short mp4 per episode (imageio-ffmpeg) and reports the outcomes. Nothing is written to a
dataset and nothing is imported from teleop, rollout or hardware code. Isaac and sim modules are imported inside the
functions, after the worker's AppLauncher.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from sim.worker_util import WorkerError

MAX_EPISODES = 50
MAX_VIDEO_FRAMES = 300  # a few seconds: longer episodes are sampled evenly down to this many frames
VIDEO_FPS = 30
ROOM_CAMERAS = ("room", "realsense_rgb")
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class FrameWriter:
    """EpisodeWriter stand-in for ``run_episode``: keeps the frames of the camera named ``camera`` (all of them, as
    uint8 arrays) and drops everything else. ``take`` returns and clears the frames of the episode that just ran."""

    def __init__(self, root: Path, camera: str | None) -> None:
        self.root = root
        self.camera = camera
        self.frames: list[np.ndarray] = []
        self.count = 0

    def add_frame(self, action_raw, state_raw, images, task, labels) -> None:  # noqa: ARG002
        self.count += 1
        if self.camera is not None and self.camera in images:
            self.frames.append(np.array(images[self.camera], dtype=np.uint8, copy=True))

    def take(self) -> list[np.ndarray]:
        frames, self.frames, self.count = self.frames, [], 0
        return frames

    def discard_episode(self) -> None:
        self.frames, self.count = [], 0

    def episode_count(self) -> int:
        return 0

    def episode_lengths(self) -> list[int]:
        return []

    def save_episode(self) -> int:  # pragma: no cover - run_episode never saves
        raise RuntimeError("a dry run never saves episodes")

    def finalize(self) -> None:
        pass


def pick_room_camera(names) -> str | None:
    """The room camera among the env's camera names, else the first one, else None."""
    names = list(names)
    for candidate in ROOM_CAMERAS:
        if candidate in names:
            return candidate
    return names[0] if names else None


def subsample(frames: list[np.ndarray], limit: int = MAX_VIDEO_FRAMES) -> list[np.ndarray]:
    """At most ``limit`` frames, evenly spread over the episode (first and last kept)."""
    if len(frames) <= limit:
        return frames
    picks = np.linspace(0, len(frames) - 1, limit).round().astype(int)
    return [frames[i] for i in picks]


def write_mp4(path: Path, frames: list[np.ndarray], fps: int = VIDEO_FPS) -> None:
    """Encode RGB uint8 frames as an H.264 mp4 with imageio-ffmpeg."""
    import imageio_ffmpeg

    if not frames:
        raise WorkerError("sim_error", "no frames to encode")
    height, width = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    out = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                                      pix_fmt_out="yuv420p", macro_block_size=2, quality=6)
    out.send(None)
    try:
        for frame in frames:
            out.send(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        out.close()


def episode_outcome(index: int, spec, result, extras: dict[str, Any], video: str | None) -> dict[str, Any]:
    return {"index": index, "seed": int(spec.seed), "success": bool(result.success), "status": result.status.value,
            "reason": result.reason.value if result.reason else None, "failure_mode": result.failure_mode,
            "furthest_stage": result.furthest_stage, "failure_stage": extras.get("failure_stage"),
            "failure_arm": extras.get("failure_arm"), "frames": int(result.num_frames), "video": video,
            "error": extras.get("error")}


def _check_args(task: str, scene: str, episodes: int, seed: int) -> None:
    if not (isinstance(task, str) and _NAME.match(task)) or not (isinstance(scene, str) and _NAME.match(scene)):
        raise WorkerError("bad_request", "task and scene are names like 'pick_place_cube'")
    if not 1 <= int(episodes) <= MAX_EPISODES:
        raise WorkerError("bad_request", f"episodes must be in [1, {MAX_EPISODES}]")
    if int(seed) < 0:
        raise WorkerError("bad_request", "seed must be nonnegative")


def dry_run(task: str, scene: str, episodes: int = 5, seed: int = 0, video: bool = True, video_dir: str | None = None,
            tasks_dir: str | None = None, scenes_root: str | None = None, device: str = "cuda:0") -> dict[str, Any]:
    """Run ``episodes`` success-kind expert episodes; see the module docstring. Paths are container paths."""
    _check_args(task, scene, episodes, seed)
    episodes, seed = int(episodes), int(seed)
    if video and not video_dir:
        raise WorkerError("bad_request", "video=true needs video_dir")
    saved = {key: os.environ.get(key) for key in ("S2R_TASKS_DIR", "S2R_SCENES_ROOT")}
    if tasks_dir:
        os.environ["S2R_TASKS_DIR"] = str(tasks_dir)
    if scenes_root:
        os.environ["S2R_SCENES_ROOT"] = str(scenes_root)
    started = time.perf_counter()
    registered: list[str] = []
    from core.tasks import loader

    try:
        from sim.worker_scene import select_scene

        select_scene(scene)  # also drops the scene-bound sim modules, so the env below is built for this scene
        loader._loaded.pop(task, None)  # a task edited since the last request is read again
        try:
            loaded = loader.load_task(task)
        except FileNotFoundError as exc:
            raise WorkerError("not_found", str(exc)) from None
        except Exception as exc:  # noqa: BLE001
            raise WorkerError("bad_request", f"task {task!r} does not load: {exc}") from None
        outcomes, stages = _run(loaded, scene, episodes, seed, video, video_dir, device, registered)
        return {"task": task, "scene": scene, "episodes": episodes, "stages": stages, "outcomes": outcomes,
                "videos": [o["video"] for o in outcomes if o["video"]],
                "wall_time_s": round(time.perf_counter() - started, 3)}
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        loader._loaded.pop(task, None)


def _stages(task) -> list[str]:
    try:
        return list(task.stages)
    except TypeError:  # a mode task has stages per episode mode
        return list(task.episode_tasks()[0].stages)


def _run(loaded, scene_name: str, episodes: int, seed: int, video: bool, video_dir: str | None, device: str,
         registered: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    import tempfile

    import gymnasium as gym
    import torch

    import sim.envs
    from core.arms.gripper import Gripper
    from core.arms.kinematics import KinematicChain
    from core.arms.raw_mapping import RawMapping
    from core.generate.loop import make_expert_factory, make_spec_fn, run_episode
    from core.generate.plan import attempt_seed
    from core.generate.scene_run import scene_mapping
    from core.scenes import load_scene
    from sim.generate.isaac_gen_env import IsaacGenEnv, IsaacSceneGenEnv
    from sim.generate.dr_replay import discover_sim_cameras
    from sim.generate.scripted_generate import _make_env

    fps = VIDEO_FPS
    for variant in loaded.spec.all_variants():  # a stale registration would build the previous task.toml
        gym_id = loaded.gym_id(variant)
        gym.registry.pop(gym_id, None)
        registered.append(gym_id)
    sim.envs.register_envs(scene=scene_name, task=loaded.name)
    scene = load_scene(scene_name)
    arm = scene.arms[0].type
    cfg = SimpleNamespace(scene=scene_name, master_seed=seed, fps=fps, cameras=True, arm=arm)
    args = SimpleNamespace(device=device, disable_fabric=False)
    raw_env = _make_env(args, cfg, loaded)
    env = None
    try:
        cameras = discover_sim_cameras(raw_env)
        if len(scene.arms) > 1:
            mapping = scene_mapping(scene)
            env = IsaacSceneGenEnv(raw_env, loaded, scene=scene, mapping=mapping, cameras=cameras,
                                   palette_rgb=loaded.spec.palette)
        else:
            mapping = RawMapping.from_setup(arm=arm)
            env = IsaacGenEnv(raw_env, loaded, arm=arm, mapping=mapping, chain=KinematicChain.from_arm(arm),
                              gripper=Gripper.from_arm(arm), cameras=cameras, palette_rgb=loaded.spec.palette)
        experts = make_expert_factory(loaded, arm, scene=scene, motion_idle_steps=max(1, round(fps * 0.4)))
        spec_fn = make_spec_fn(loaded, arm, scene=scene_name, fps=fps)
        arms = tuple((a.id, a.type) for a in scene.arms) if len(scene.arms) > 1 else None
        camera = pick_room_camera(cameras) if video else None
        outcomes: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="s2r_dry_run_") as tmp, torch.inference_mode():
            writer = FrameWriter(Path(tmp), camera)
            for index in range(episodes):
                spec = spec_fn("success", index, attempt_seed(seed, loaded.name, "success", index))
                extras: dict[str, Any] = {}
                result, _ = run_episode(spec, loaded, env, experts(spec), writer, mapping, extras=extras, arms=arms)
                frames = writer.take()
                path = None
                if video and frames:
                    path = str(Path(video_dir) / f"{loaded.name}_{scene_name}_s{seed}_ep{index:02d}.mp4")
                    write_mp4(Path(path), subsample(frames), fps)
                outcomes.append(episode_outcome(index, spec, result, extras, path))
        return outcomes, _stages(loaded)
    finally:
        try:
            (env if env is not None else raw_env).close()
        finally:
            from isaaclab.sim import SimulationContext

            SimulationContext.clear_instance()
