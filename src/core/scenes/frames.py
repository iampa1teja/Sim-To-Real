"""Scene frame: base poses of every arm instance and conversions to and from an arm's base frame.

The scene frame is the base-link frame of the first arm in ``[[scene.arms]]`` (V5 §3a), so a one-arm scene
is exactly v4 and the first arm's transform is the identity. Pure numpy/scipy; no Isaac imports.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from core.scenes.config import ArmInstance, SceneConfig
from core.tasks.base import Pose


def tilt_rotation(table_normal) -> np.ndarray:
    """Minimal rotation (3x3) taking +z to ``table_normal`` (the ``Gf.Rotation(z, normal)`` of real_setup)."""
    normal = np.asarray(table_normal, dtype=np.float64)
    length = float(np.linalg.norm(normal))
    if normal.shape != (3,) or not math.isfinite(length) or length == 0.0:
        raise ValueError(f"table_normal must be a nonzero 3-vector, got {table_normal!r}")
    normal = normal / length
    axis = np.cross((0.0, 0.0, 1.0), normal)
    sine = float(np.linalg.norm(axis))
    cosine = float(normal[2])
    if sine < 1e-12:
        return np.eye(3) if cosine > 0 else Rotation.from_rotvec((math.pi, 0.0, 0.0)).as_matrix()
    return Rotation.from_rotvec(axis / sine * math.atan2(sine, cosine)).as_matrix()


def arm_rotation(arm: ArmInstance) -> np.ndarray:
    """World rotation of an arm base: yaw about z, then the tilt onto the table normal.

    Same order as ``sim.scene.real_setup.robot_rotation``: ``yaw * tilt`` with Gf.Rotation semantics
    (the left factor is applied first), i.e. ``tilt @ yaw`` for column vectors.
    """
    yaw = Rotation.from_euler("z", arm.yaw_deg, degrees=True).as_matrix()
    return tilt_rotation(arm.table_normal) @ yaw


def arm_world_transform(arm: ArmInstance) -> np.ndarray:
    """4x4 world pose of the arm's base link (position + mount correction, yaw and tilt)."""
    matrix = np.eye(4)
    matrix[:3, :3] = arm_rotation(arm)
    matrix[:3, 3] = np.asarray(arm.position, dtype=np.float64) + np.asarray(arm.mount_correction_m, dtype=np.float64)
    return matrix


def _invert(matrix: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return result


def arm_base_transforms(config: SceneConfig) -> dict[str, np.ndarray]:
    """``{arm_id: 4x4}``: each arm's base pose in the scene frame (scene <- arm base). First arm: identity."""
    worlds = {arm.id: arm_world_transform(arm) for arm in config.arms}
    inverse_first = _invert(worlds[config.arms[0].id])
    result = {arm_id: inverse_first @ world for arm_id, world in worlds.items()}
    result[config.arms[0].id] = np.eye(4)
    return result


def _apply(matrix: np.ndarray, value: Any) -> Any:
    """Apply a 4x4 transform to a Pose, a 4x4 pose matrix, or a point / array of points (..., 3)."""
    if isinstance(value, Pose):
        pose = np.eye(4)
        x, y, z, w = value.quat_xyzw
        pose[:3, :3] = Rotation.from_quat((x, y, z, w)).as_matrix()
        pose[:3, 3] = value.position
        moved = matrix @ pose
        return Pose(tuple(float(v) for v in moved[:3, 3]),
                    tuple(float(v) for v in Rotation.from_matrix(moved[:3, :3]).as_quat()))
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (4, 4):
        return matrix @ array
    if array.shape[-1:] == (3,):
        return array @ matrix[:3, :3].T + matrix[:3, 3]
    raise ValueError(f"expected a Pose, a 4x4 matrix or 3-vector point(s), got shape {array.shape}")


def from_arm_frame(config: SceneConfig, arm_id: str, value: Any) -> Any:
    """Express a Pose / 4x4 / point given in ``arm_id``'s base frame in the scene frame."""
    return _apply(arm_base_transforms(config)[_known(config, arm_id)], value)


def to_arm_frame(config: SceneConfig, arm_id: str, value: Any) -> Any:
    """Express a Pose / 4x4 / point given in the scene frame in ``arm_id``'s base frame."""
    return _apply(_invert(arm_base_transforms(config)[_known(config, arm_id)]), value)


def _known(config: SceneConfig, arm_id: str) -> str:
    config.arm(arm_id)
    return arm_id


def home_q(config: SceneConfig, arm_specs=None) -> np.ndarray:
    """Prefixed home joint vector: every arm's ``home_joints`` in scene order, each in its arm.toml order.

    Joints missing from an arm's ``home_joints`` fall back to the arm's
    ``[arm.initial_state.joint_positions]`` (then 0.0). ``arm_specs`` maps arm type -> parsed arm spec.
    """
    from core.arms.spec import load_arm_spec

    values: list[float] = []
    for arm in config.arms:
        spec = arm_specs[arm.type] if arm_specs is not None else load_arm_spec(arm.type)[0]
        default = spec.get("initial_state", {}).get("joint_positions", {})
        for name in spec["joints"]["names"]:
            values.append(float(arm.home_joints.get(name, default.get(name, 0.0))))
    return np.asarray(values, dtype=np.float64)
