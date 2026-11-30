"""Physics settle ops of the sim worker: a single object on a flat ground, or every object placed in a scene.

Isaac imports happen inside the functions (the worker starts AppLauncher first).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from sim.worker_util import (
    FELL_THROUGH_M, RestDetector, WorkerError, classify_settle, expected_mass, inspect_usd, lowest_point_z,
    resolve_object_usd, ZERO_THICKNESS_M,
)

PHYSICS_DT_S = 1.0 / 120.0
CHUNK_STEPS = 12  # rest and fall checks every 0.1 s of simulated time
GROUND_SIZE_M = 4.0
GROUND_THICKNESS_M = 0.2


def _scene_cfg_class():
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    return sim_utils, AssetBaseCfg, RigidObjectCfg, InteractiveSceneCfg, configclass


def _teardown() -> None:
    from isaaclab.sim import SimulationContext

    SimulationContext.clear_instance()


def settle_object(object_ref: str, drop_height_m: float = 0.03, max_seconds: float = 3.0,
                  device: str = "cuda:0") -> dict[str, Any]:
    """Drop one object on a flat ground and simulate until it rests (or ``max_seconds`` of sim time pass)."""
    start = time.perf_counter()
    drop_height_m = float(drop_height_m)
    max_seconds = float(max_seconds)
    if not (0.0 <= drop_height_m <= 1.0) or not (0.1 <= max_seconds <= 60.0):
        raise WorkerError("bad_request", "drop_height_m must be in [0, 1] and max_seconds in [0.1, 60]")
    usd, name = resolve_object_usd(object_ref)
    info = inspect_usd(usd)
    expected = expected_mass(name)
    extents = [h - l for l, h in zip(info["bbox_min"], info["bbox_max"])]
    result: dict[str, Any] = {
        "object": name, "usd": str(usd), "has_collision": info["has_collision"], "bbox_min": info["bbox_min"],
        "bbox_max": info["bbox_max"], "mass_kg_expected": expected, "rested": False, "settle_time_s": None,
        "final_pose": None, "max_penetration_m": 0.0, "fell_through": False, "mass_kg_physics": None,
    }
    if not info["has_collision"] or min(extents) < ZERO_THICKNESS_M:
        if info["has_collision"]:
            result["passed"], result["reason"] = False, (
                f"zero_thickness: the bounding box is flat ({min(extents):.2g} m along one axis)")
        else:
            result["passed"], result["reason"] = classify_settle(
                has_collision=False, rested=False, fell_through=False, max_penetration_m=0.0,
                mass_physics=None, mass_expected=expected)
        result["wall_time_s"] = round(time.perf_counter() - start, 3)
        return result
    try:
        _simulate_drop(result, usd, info, drop_height_m, max_seconds, device)
    except WorkerError:
        raise
    except Exception as exc:  # noqa: BLE001 - a build/physics failure is the finding
        result["passed"] = False
        result["reason"] = f"sim_error: {type(exc).__name__}: {str(exc)[:300]}"
    finally:
        _teardown()
    result["wall_time_s"] = round(time.perf_counter() - start, 3)
    return result


def _simulate_drop(result, usd, info, drop_height_m, max_seconds, device) -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    start_z = drop_height_m - info["bbox_min"][2]

    @configclass
    class DropSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.CuboidCfg(size=(GROUND_SIZE_M, GROUND_SIZE_M, GROUND_THICKNESS_M),
                                      collision_props=sim_utils.CollisionPropertiesCfg()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -GROUND_THICKNESS_M / 2.0)))
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
        obj = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Obj", spawn=sim_utils.UsdFileCfg(usd_path=str(usd)),
                             init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, start_z)))

    cfg = sim_utils.SimulationCfg(dt=PHYSICS_DT_S, device=device,
                                  physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator="implicitfast")))
    sim = SimulationContext(cfg)
    scene = InteractiveScene(DropSceneCfg(num_envs=1, env_spacing=3.0))
    sim.reset()
    obj = scene["obj"]
    result["mass_kg_physics"] = float(obj.data.body_mass.torch.sum())
    detector = RestDetector(CHUNK_STEPS * PHYSICS_DT_S)
    worst = 0.0
    fell = False
    t = 0.0
    rested = False
    while t < max_seconds and not rested and not fell:
        for _ in range(CHUNK_STEPS):
            scene.write_data_to_sim()
            sim.step()
            scene.update(PHYSICS_DT_S)
        t += CHUNK_STEPS * PHYSICS_DT_S
        pos = obj.data.root_pos_w.torch[0].cpu().numpy()
        quat = obj.data.root_quat_w.torch[0].cpu().numpy()
        lin = float(np.linalg.norm(obj.data.root_lin_vel_w.torch[0].cpu().numpy()))
        ang = float(np.linalg.norm(obj.data.root_ang_vel_w.torch[0].cpu().numpy()))
        low = lowest_point_z(pos, quat, info["bbox_min"], info["bbox_max"])
        worst = max(worst, -low)
        fell = low < -FELL_THROUGH_M or not np.all(np.isfinite(pos))
        rested = detector.update(t, lin, ang)
    pos = [float(v) for v in obj.data.root_pos_w.torch[0].cpu().numpy()]
    quat = [float(v) for v in obj.data.root_quat_w.torch[0].cpu().numpy()]
    result.update(rested=bool(rested), settle_time_s=round(detector.rested_at if rested else t, 3),
                  final_pose={"position": pos, "quat_xyzw": quat}, max_penetration_m=round(worst, 6),
                  fell_through=bool(fell), sim_time_s=round(t, 3))
    result["passed"], result["reason"] = classify_settle(
        has_collision=True, rested=rested, fell_through=fell, max_penetration_m=worst,
        mass_physics=result["mass_kg_physics"], mass_expected=result["mass_kg_expected"])
