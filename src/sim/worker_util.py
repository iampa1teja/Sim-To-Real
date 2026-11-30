"""Pure helpers of the sim worker: PNG encoding, rotations, settle classification, object USD inspection.

numpy and the standard library only at module level; ``pxr`` is imported inside the USD helpers (the worker
calls them after AppLauncher).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REST_LIN_SPEED_MPS = 0.02
REST_ANG_SPEED_RAD_S = 0.15
REST_WINDOW_S = 0.3
FELL_THROUGH_M = 0.02  # the lowest point sank this far below the ground surface
PENETRATION_LIMIT_M = 0.005
MASS_TOLERANCE = 0.05
ZERO_THICKNESS_M = 1e-5


class WorkerError(Exception):
    """An op failed; ``code`` goes to the client."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def encode_png(image: np.ndarray) -> bytes:
    """PNG bytes of an HxWx3 (or 4) uint8 array. No third-party encoder needed."""
    array = np.ascontiguousarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"expected an HxWx3|4 uint8 image, got {array.dtype} {array.shape}")
    height, width, channels = array.shape
    raw = np.concatenate([np.zeros((height, 1), np.uint8), array.reshape(height, width * channels)], axis=1)

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
            + chunk(b"IEND", b""))


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_xyzw(m: np.ndarray) -> tuple[float, float, float, float]:
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = (t + 1.0) ** 0.5 * 2
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = (1.0 + m[0, 0] - m[1, 1] - m[2, 2]) ** 0.5 * 2
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = (1.0 + m[1, 1] - m[0, 0] - m[2, 2]) ** 0.5 * 2
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = (1.0 + m[2, 2] - m[0, 0] - m[1, 1]) ** 0.5 * 2
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    return tuple(float(v) for v in q)


def look_at_quat_xyzw(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    """Camera orientation (OpenGL convention: -Z forward, +Y up) looking from ``eye`` at ``target``."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    if abs(float(forward @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    return matrix_to_quat_xyzw(np.stack([right, true_up, -forward], axis=1))


def orbit_views(n: int, radius: float, height: float, centre=(0.0, 0.0, 0.0)) -> list[dict[str, Any]]:
    """``n`` camera poses spread evenly around ``centre``, all looking at it."""
    views = []
    for i in range(n):
        angle = 2.0 * np.pi * i / n + np.pi / 4.0
        eye = (centre[0] + radius * float(np.cos(angle)), centre[1] + radius * float(np.sin(angle)),
               centre[2] + height)
        views.append({"name": f"view_{i}", "position": eye, "rotation_xyzw": look_at_quat_xyzw(eye, centre)})
    return views


def lowest_point_z(root_pos, root_quat_xyzw, bbox_min, bbox_max) -> float:
    """World z of the lowest corner of the object's bounding box at the given pose."""
    corners = np.array([[x, y, z] for x in (bbox_min[0], bbox_max[0]) for y in (bbox_min[1], bbox_max[1])
                        for z in (bbox_min[2], bbox_max[2])])
    world = corners @ quat_xyzw_to_matrix(root_quat_xyzw).T + np.asarray(root_pos, dtype=float)
    return float(world[:, 2].min())


def classify_settle(*, has_collision: bool, rested: bool, fell_through: bool, max_penetration_m: float,
                    mass_physics: float | None, mass_expected: float | None) -> tuple[bool, str]:
    """(passed, reason) of one settle run; the reason names the first failure."""
    if not has_collision:
        return False, "no_collision: the object's USD has no enabled collision shape"
    if fell_through:
        return False, "fell_through: the object fell through the ground (thin or non-solid collision geometry)"
    if mass_physics is None or not mass_physics > 0.0:
        return False, f"mass_not_positive: physics mass is {mass_physics}"
    if max_penetration_m > PENETRATION_LIMIT_M:
        return False, f"penetrates_ground: sank {max_penetration_m * 1000:.1f} mm into the ground"
    if not rested:
        return False, "did_not_settle: still moving when the time ran out"
    if mass_expected is not None and mass_expected > 0.0:
        if abs(mass_physics - mass_expected) > MASS_TOLERANCE * mass_expected:
            return False, (f"mass_mismatch: physics mass {mass_physics:.5f} kg vs object.toml "
                           f"{mass_expected:.5f} kg")
    return True, "rested on the ground with collision and the expected mass"


class RestDetector:
    """Rest = linear and angular speed below the limits for REST_WINDOW_S of consecutive samples."""

    def __init__(self, dt_s: float) -> None:
        self.dt = dt_s
        self.quiet_s = 0.0
        self.rested_at: float | None = None

    def update(self, t_s: float, lin_speed: float, ang_speed: float) -> bool:
        if lin_speed < REST_LIN_SPEED_MPS and ang_speed < REST_ANG_SPEED_RAD_S:
            self.quiet_s += self.dt
            if self.quiet_s >= REST_WINDOW_S - 1e-9:
                if self.rested_at is None:
                    self.rested_at = max(0.0, t_s - self.quiet_s)
                return True
        else:
            self.quiet_s = 0.0
            self.rested_at = None
        return False


def resolve_object_usd(object_ref: str) -> tuple[Path, str]:
    """(usd path, object id or stem) of an object id or a usd path under the objects folder."""
    from core.generate.errors import ConfigError
    from core.objects import library

    if not isinstance(object_ref, str) or not object_ref:
        raise WorkerError("bad_request", "object must be an object id or a usd path under objects/")
    root = library.objects_dir().resolve()
    if "/" in object_ref or object_ref.endswith((".usd", ".usda", ".usdc", ".usdz")):
        path = Path(object_ref)
        path = (path if path.is_absolute() else root / path).resolve()
        if root != path and root not in path.parents:
            raise WorkerError("bad_request", f"usd path {object_ref!r} is outside the objects folder {root}")
        if not path.is_file():
            raise WorkerError("not_found", f"no USD file {path}")
        return path, path.stem
    try:
        path = library.usd_path(object_ref)
    except ConfigError as exc:
        raise WorkerError("bad_request", str(exc)) from None
    if not path.is_file():
        raise WorkerError("not_found", f"object {object_ref!r} has no USD file {path}")
    return path, object_ref


def expected_mass(object_id: str) -> float | None:
    """Mass of the stored object definition (from its geometry and material), or None when unavailable."""
    try:
        from core.objects import library
        from core.objects.checks import object_info

        return float(object_info(library.load_object(object_id))["mass_kg"])
    except Exception:  # noqa: BLE001 - a usd path without object.toml has no expected mass
        return None


def inspect_usd(path: Path) -> dict[str, Any]:
    """bbox of the default prim and whether any enabled collision shape exists (needs pxr)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise WorkerError("bad_request", f"cannot open USD {path}")
    prim = stage.GetDefaultPrim()
    if not prim:
        roots = [p for p in stage.GetPseudoRoot().GetChildren()]
        if not roots:
            raise WorkerError("bad_request", f"USD {path} is empty")
        prim = roots[0]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeLocalBound(prim).ComputeAlignedRange()
    lo, hi = [float(v) for v in box.GetMin()], [float(v) for v in box.GetMax()]
    has_collision = False
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            if enabled is None or bool(enabled):
                has_collision = True
                break
    return {"bbox_min": lo, "bbox_max": hi, "has_collision": has_collision,
            "is_rigid_body": prim.HasAPI(UsdPhysics.RigidBodyAPI), "default_prim": str(prim.GetPath())}
