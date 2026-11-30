"""Scene ops of the sim worker: build the env of a scene.toml (arms, cameras, placed objects), settle and preview.

One env at a time. Each request builds its own env and closes it, so the app stays alive between requests.
``sim.envs.scene_env_cfg`` freezes the scene at import time, so before each build the scene name is set in
``core.scenes`` and the scene-bound sim modules are dropped from ``sys.modules`` and imported again.
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any

import numpy as np

from sim.worker_util import FELL_THROUGH_M, RestDetector, WorkerError, encode_png, resolve_object_usd

SCENE_BOUND_MODULES = ("sim.envs.scene_env_cfg", "sim.scene.real_setup", "sim.scene.calibrated_camera",
                       "sim.envs.generic_task_cfg")
SETTLE_CHUNK_S = 0.1
WARMUP_STEPS = 8
_GYM_ID = "S2R-worker-scene"


def select_scene(name: str) -> None:
    """Point core.scenes and the scene-bound sim modules at scene ``name``."""
    from core.generate.errors import ConfigError
    from core.scenes import loader, scene_dir

    os.environ["S2R_SCENE"] = name
    root = os.environ.get("S2R_SCENES_ROOT")  # same override the MCP scene writer honours
    if root:
        os.environ["S2R_SCENE_DIR"] = os.path.join(root, name)
    else:
        os.environ.pop("S2R_SCENE_DIR", None)
    loader.SCENE_NAME = name
    import core.scenes as scenes_pkg

    scenes_pkg.SCENE_NAME = name
    if not (scene_dir(name) / "scene.toml").is_file():
        raise WorkerError("not_found", f"unknown scene {name!r}: no {scene_dir(name) / 'scene.toml'}")
    for module in SCENE_BOUND_MODULES:
        sys.modules.pop(module, None)
    try:
        import sim.envs  # noqa: F401  (registers nothing when S2R_TASK is empty)
        from core.scenes import load_scene

        load_scene(name)
    except ConfigError as exc:
        raise WorkerError("bad_request", f"scene {name!r} does not load: {exc}") from None


def _yaw_quat_xyzw(yaw_deg: float) -> tuple[float, float, float, float]:
    half = math.radians(yaw_deg) / 2.0
    return (0.0, 0.0, math.sin(half), math.cos(half))


class SceneRun:
    """An env of one scene, built from scene.toml (+ an optional task) with the scene's placed objects."""

    def __init__(self, scene_name: str, task: str | None = None, device: str = "cuda:0") -> None:
        import gymnasium as gym
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from isaaclab_tasks.utils import parse_env_cfg

        select_scene(scene_name)
        from core.scenes import load_scene, load_scene_spec
        from core.tasks.loader import resolve
        from sim.envs.scene_layout import build_layout

        self.name = scene_name
        self.config = load_scene(scene_name)
        self.layout = build_layout(self.config)
        entry = load_scene_spec(scene_name).get("env_cfg")
        if not entry:
            raise WorkerError("bad_request", f"scene {scene_name!r} has no env_cfg in scene.toml")

        def build_cfg():
            cfg = resolve(entry)()
            if task:
                from core.tasks.loader import load_task

                try:
                    loaded = load_task(task)
                except Exception as exc:  # noqa: BLE001
                    raise WorkerError("not_found", f"task {task!r} does not load: {exc}") from None
                resolve("sim.envs.generic_task_cfg:apply_generate")(cfg, loaded)
            self.placed = []
            for index, obj in enumerate(self.config.objects):
                usd, _ = resolve_object_usd(str(obj["id"]))
                position = tuple(float(v) for v in obj.get("position", (0.0, 0.0, 0.0)))
                attr = f"placed_{index}"
                setattr(cfg.scene, attr, RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/Placed_" + str(index),
                    spawn=sim_utils.UsdFileCfg(usd_path=str(usd)),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=position, rot=_yaw_quat_xyzw(float(obj.get("yaw_deg", 0.0))))))
                self.placed.append({"attr": attr, "id": str(obj["id"]), "name": obj.get("name"),
                                    "position": list(position)})
            return cfg

        self.placed: list[dict[str, Any]] = []
        if _GYM_ID in gym.registry:
            del gym.registry[_GYM_ID]
        gym.register(id=_GYM_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": build_cfg})
        cfg = parse_env_cfg(_GYM_ID, device=device, num_envs=1, use_fabric=True)
        self.env = gym.make(_GYM_ID, cfg=cfg)
        self._home = None

    def close(self) -> None:
        env, self.env = getattr(self, "env", None), None
        if env is not None:
            try:
                env.close()
            finally:
                from isaaclab.sim import SimulationContext

                SimulationContext.clear_instance()

    # ------------------------------------------------------------------------------------------ stepping
    def home_action(self):
        import torch

        if self._home is None:
            parts = []
            for arm in self.layout.arms:
                robot = self.env.unwrapped.scene[arm.entity]
                default = robot.data.default_joint_pos.torch[0]
                ids, _ = robot.find_joints(list(arm.joint_names), preserve_order=True)
                values = []
                for column, name in zip(ids, arm.joint_names):
                    home = arm.instance.home_joints.get(name)
                    values.append(float(default[column]) if home is None else float(home))
                parts.append(torch.tensor([values], device=self.env.unwrapped.device, dtype=torch.float32))
            self._home = torch.cat(parts, dim=-1)
        return self._home

    def reset(self) -> None:
        self.env.reset()

    def step(self, n: int = 1) -> None:
        action = self.home_action()
        for _ in range(n):
            self.env.step(action)

    def placed_state(self) -> list[dict[str, Any]]:
        scene = self.env.unwrapped.scene
        out = []
        for entry in self.placed:
            data = scene[entry["attr"]].data
            out.append({**entry, "pos": data.root_pos_w.torch[0].cpu().numpy(),
                        "lin": float(np.linalg.norm(data.root_lin_vel_w.torch[0].cpu().numpy())),
                        "ang": float(np.linalg.norm(data.root_ang_vel_w.torch[0].cpu().numpy()))})
        return out


def settle_scene(scene_name: str, max_seconds: float = 3.0, device: str = "cuda:0") -> dict[str, Any]:
    """Build the scene, step it with the arms at home, report how every placed object behaves."""
    start = time.perf_counter()
    max_seconds = float(max_seconds)
    if not (0.1 <= max_seconds <= 60.0):
        raise WorkerError("bad_request", "max_seconds must be in [0.1, 60]")
    run = None
    try:
        run = SceneRun(scene_name, device=device)
        run.reset()
        run.step(2)
        step_dt = float(run.env.unwrapped.step_dt)
        chunk = max(1, round(SETTLE_CHUNK_S / step_dt))
        detectors = [RestDetector(chunk * step_dt) for _ in run.placed]
        initial = run.placed_state()
        fell = [False] * len(initial)
        t = 0.0
        while t < max_seconds:
            run.step(chunk)
            t += chunk * step_dt
            state = run.placed_state()
            for i, item in enumerate(state):
                detectors[i].update(t, item["lin"], item["ang"])
                if item["pos"][2] < initial[i]["pos"][2] - 0.05 - FELL_THROUGH_M or not np.isfinite(item["pos"]).all():
                    fell[i] = True
            if all(d.rested_at is not None for d in detectors) or any(fell):
                break
        final = run.placed_state()
        objects, failures = [], []
        for i, item in enumerate(final):
            moved = float(np.linalg.norm(item["pos"] - np.asarray(initial[i]["pos"])))
            rested = detectors[i].rested_at is not None
            row = {"id": item["id"], "name": item["name"], "rested": rested, "fell": fell[i],
                   "placed_position": item["position"], "final_position": [float(v) for v in item["pos"]],
                   "moved_m": round(moved, 5), "settle_time_s": None if not rested else round(
                       detectors[i].rested_at, 3)}
            objects.append(row)
            if fell[i]:
                failures.append(f"{item['name'] or item['id']}: fell off or through the table")
            elif not rested:
                failures.append(f"{item['name'] or item['id']}: still moving after {t:.1f} s")
        passed = not failures
        reason = (f"{len(objects)} object(s) at rest" if objects else "no objects placed; scene steps cleanly")
        return {"scene": scene_name, "passed": passed, "reason": reason if passed else "; ".join(failures),
                "objects": objects, "sim_time_s": round(t, 3),
                "wall_time_s": round(time.perf_counter() - start, 3)}
    finally:
        if run is not None:
            run.close()


def _wanted_cameras(layout, cameras) -> list:
    available = list(layout.cameras)
    if cameras in (None, "all", ["all"]):
        return available
    keys = [cameras] if isinstance(cameras, str) else list(cameras)
    chosen = []
    for key in keys:
        match = [c for c in available if key in (c.name, c.entity, c.key)]
        if not match:
            names = sorted({c.name for c in available})
            raise WorkerError("bad_request", f"unknown camera {key!r}; the scene has {names}")
        chosen.extend(c for c in match if c not in chosen)
    return chosen


def _resize(image, width: int, height: int):
    import torch
    import torch.nn.functional as F

    if image.shape[0] == height and image.shape[1] == width:
        return image
    tensor = image.permute(2, 0, 1)[None].float()
    out = F.interpolate(tensor, size=(height, width), mode="bilinear", antialias=True, align_corners=False)
    return out[0].permute(1, 2, 0).clamp(0, 255).to(torch.uint8)


def preview(scene_name: str, task: str | None = None, cameras="all", width: int = 640, height: int = 480,
            device: str = "cuda:0") -> dict[str, Any]:
    """Build the scene, reset, render the chosen cameras (room + every wrist camera by default), PNG each."""
    start = time.perf_counter()
    width, height = int(width), int(height)
    if not (16 <= width <= 4096 and 16 <= height <= 4096):
        raise WorkerError("bad_request", "width and height must be in [16, 4096]")
    run = None
    try:
        run = SceneRun(scene_name, task=task, device=device)
        chosen = _wanted_cameras(run.layout, cameras)
        run.reset()
        run.step(WARMUP_STEPS)
        scene = run.env.unwrapped.scene
        images = []
        for camera in chosen:
            frame = scene[camera.entity].data.output["rgb"]
            frame = frame if hasattr(frame, "shape") and not hasattr(frame, "torch") else frame.torch
            rgb = _resize(frame[0, ..., :3], width, height).cpu().numpy().astype(np.uint8)
            images.append({"key": camera.key, "name": camera.name, "entity": camera.entity, "owner": camera.owner,
                           "width": width, "height": height, "mean_pixel": round(float(rgb.mean()), 3),
                           "std_pixel": round(float(rgb.std()), 3), "png": encode_png(rgb)})
        return {"scene": scene_name, "task": task, "images": images,
                "objects": [{"id": p["id"], "name": p["name"], "position": p["position"]} for p in run.placed],
                "wall_time_s": round(time.perf_counter() - start, 3)}
    finally:
        if run is not None:
            run.close()
