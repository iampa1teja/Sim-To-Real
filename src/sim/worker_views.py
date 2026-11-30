"""object_views op: spawn one object alone and render it from ``n`` cameras around it."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from sim.worker_util import WorkerError, encode_png, inspect_usd, orbit_views, resolve_object_usd

PHYSICS_DT_S = 1.0 / 120.0
MAX_VIEWS = 12


def object_views(object_ref: str, n: int = 4, width: int = 512, height: int = 512,
                 device: str = "cuda:0") -> dict[str, Any]:
    start = time.perf_counter()
    n, width, height = int(n), int(width), int(height)
    if not (1 <= n <= MAX_VIEWS) or not (16 <= width <= 2048 and 16 <= height <= 2048):
        raise WorkerError("bad_request", f"n must be in [1, {MAX_VIEWS}], width and height in [16, 2048]")
    usd, name = resolve_object_usd(object_ref)
    info = inspect_usd(usd)
    try:
        return _render(usd, name, info, n, width, height, device, start)
    finally:
        from isaaclab.sim import SimulationContext

        SimulationContext.clear_instance()


def _render(usd, name, info, n, width, height, device, start) -> dict[str, Any]:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import TiledCameraCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

    lo, hi = np.asarray(info["bbox_min"]), np.asarray(info["bbox_max"])
    size = float(np.max(hi - lo))
    start_z = -float(lo[2]) + 0.001
    centre = (0.0, 0.0, start_z + float((lo[2] + hi[2]) / 2.0))
    radius = max(2.2 * size, 0.12)
    views = orbit_views(n, radius, 0.7 * radius, centre)

    @configclass
    class ViewSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.CuboidCfg(size=(3.0, 3.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg(),
                                      visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)))
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=700.0))
        obj = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Obj", spawn=sim_utils.UsdFileCfg(usd_path=str(usd)),
                             init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, start_z)))

    renderer = IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
        antialiasing_mode="DLAA", enable_ambient_occlusion=True, enable_global_illumination=True,
        enable_dlssg=False, ambient_light_intensity=0.4))
    cfg = sim_utils.SimulationCfg(dt=PHYSICS_DT_S, device=device,
                                  physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator="implicitfast")))
    sim = SimulationContext(cfg)
    scene_cfg = ViewSceneCfg(num_envs=1, env_spacing=4.0)
    for i, view in enumerate(views):
        setattr(scene_cfg, f"cam_{i}", TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Cam_" + str(i), update_period=0.0, height=height, width=width,
            data_types=["rgb"], renderer_cfg=renderer,
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955,
                                             clipping_range=(0.01, 20.0)),
            offset=TiledCameraCfg.OffsetCfg(pos=view["position"], rot=view["rotation_xyzw"], convention="opengl")))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    for _ in range(40):
        scene.write_data_to_sim()
        sim.step()
        scene.update(PHYSICS_DT_S)
    images = []
    for i, view in enumerate(views):
        frame = scene[f"cam_{i}"].data.output["rgb"]
        frame = frame.torch if hasattr(frame, "torch") else frame
        rgb = frame[0, ..., :3].cpu().numpy().astype(np.uint8)
        images.append({"name": view["name"], "width": width, "height": height,
                       "mean_pixel": round(float(rgb.mean()), 3), "std_pixel": round(float(rgb.std()), 3),
                       "png": encode_png(rgb)})
    return {"object": name, "usd": str(usd), "bbox_min": info["bbox_min"], "bbox_max": info["bbox_max"],
            "images": images, "wall_time_s": round(time.perf_counter() - start, 3)}
