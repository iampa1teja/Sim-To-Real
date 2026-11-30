"""Pre-use checks (geometry, collision, mass, table fit, gripper fit) and object info (no simulator)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.generate.errors import ConfigError
from core.objects.shapes import BuiltPart, build_mesh, build_parts
from core.objects.spec import ObjectSpec

#: Collision approximations that make sense per kind ("primitive" needs real primitive shapes).
ALLOWED_APPROXIMATIONS = {
    "primitive": ("primitive", "box", "convex_hull"),
    "group": ("primitive", "box", "convex_hull", "convex_decomposition"),
    "mesh": ("box", "convex_hull", "convex_decomposition", "mesh"),
    "revolve": ("box", "convex_hull", "convex_decomposition", "mesh"),
    "extrude": ("box", "convex_hull", "convex_decomposition", "mesh"),
}


@dataclass(frozen=True)
class CheckResult:
    """One named check. ``passed`` is None when the check was skipped."""

    name: str
    passed: bool | None
    reason: str

    @property
    def status(self) -> str:
        return "skipped" if self.passed is None else ("passed" if self.passed else "failed")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "status": self.status, "reason": self.reason}


@dataclass(frozen=True)
class CheckReport:
    """All check results for one object."""

    object_id: str
    results: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(r.passed for r in self.results if r.passed is not None)

    def get(self, name: str) -> CheckResult:
        for r in self.results:
            if r.name == name:
                return r
        raise KeyError(name)

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.results if r.passed is False)

    def to_dict(self) -> dict[str, Any]:
        return {"object_id": self.object_id, "ok": self.ok, "checks": [r.to_dict() for r in self.results]}


# ----------------------------------------------------------------------------------------------- info


def _volume_and_com(parts: list[BuiltPart]) -> tuple[float, np.ndarray]:
    """Volume and centre of mass; an open (non-watertight) part is measured by its convex hull."""
    solids = []
    for p in parts:
        solid = p.mesh if p.mesh.is_volume else p.mesh.convex_hull
        solids.append(solid if solid.is_volume else None)
    volumes = [abs(float(s.volume)) if s is not None else 0.0 for s in solids]
    total = sum(volumes)
    if total <= 0.0:
        return 0.0, np.asarray(np.vstack([p.mesh.bounds for p in parts]).mean(axis=0))
    com = sum(v * np.asarray(s.center_mass) for v, s in zip(volumes, solids) if s is not None) / total
    return total, np.asarray(com)


def collision_part_count(spec: ObjectSpec, parts: list[BuiltPart] | None = None) -> int:
    """Number of collision shapes (lower bound for convex_decomposition of a single mesh)."""
    approx = spec.collision.approximation
    if approx == "primitive":
        return max(1, len(spec.parts)) if spec.kind == "group" else 1
    if approx == "convex_decomposition" and spec.kind == "group":
        return len(parts) if parts is not None else len(spec.parts)
    return 1


def object_info(spec: ObjectSpec) -> dict[str, Any]:
    """Bounding box, volume, watertight, mass, centre of mass, collision part count and material."""
    parts = build_parts(spec)
    mesh = build_mesh(spec)
    volume, com = _volume_and_com(parts)
    mass = spec.mass_kg if spec.mass_kg is not None else volume * spec.density
    lo, hi = mesh.bounds
    return {
        "id": spec.id,
        "kind": spec.kind,
        "bbox_min": [float(v) for v in lo],
        "bbox_max": [float(v) for v in hi],
        "size": [float(v) for v in hi - lo],
        "volume_m3": float(volume),
        "watertight": bool(all(p.mesh.is_watertight for p in parts)),
        "mass_kg": float(mass),
        "density_kg_m3": float(spec.density),
        "center_of_mass": [float(v) for v in com],
        "collision_parts": collision_part_count(spec, parts),
        "collision": spec.collision.approximation,
        "material": spec.material,
    }


# ----------------------------------------------------------------------------------------------- checks


def min_horizontal_width(points_xy: np.ndarray) -> float:
    """Smallest width of the 2D point set over all directions (the narrowest way to grasp it)."""
    from scipy.spatial import ConvexHull

    pts = np.asarray(points_xy, dtype=float)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:  # degenerate (collinear) footprint
        extent = pts.max(axis=0) - pts.min(axis=0)
        return float(extent.min())
    best = math.inf
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        norm = float(np.hypot(*edge))
        if norm == 0.0:
            continue
        normal = np.array([-edge[1], edge[0]]) / norm
        proj = hull @ normal
        best = min(best, float(proj.max() - proj.min()))
    return best


def _jaw_opening(arm: str) -> tuple[float | None, str]:
    from core.arms.spec import load_arm_spec

    try:
        spec, _ = load_arm_spec(arm)
    except FileNotFoundError as exc:
        raise ConfigError(f"Unknown arm {arm!r}: {exc}") from exc
    gripper = spec.get("gripper", {})
    value = gripper.get("max_object_width_m")
    if isinstance(value, (int, float)) and value > 0:
        return float(value), "arm.gripper.max_object_width_m"
    table = gripper.get("opening_table")
    if table:
        return float(max(row[1] for row in table)), "arm.gripper.opening_table (max gap)"
    return None, ""


def _check_geometry(spec: ObjectSpec) -> CheckResult:
    name = "geometry_valid"
    try:
        parts = build_parts(spec)
        mesh = build_mesh(spec)
    except Exception as exc:
        return CheckResult(name, False, f"geometry could not be built: {exc}")
    verts = np.asarray(mesh.vertices)
    if len(verts) < 4 or len(mesh.faces) == 0:
        return CheckResult(name, False, f"mesh has {len(verts)} vertices and {len(mesh.faces)} faces (need >= 4 vertices)")
    if not np.isfinite(verts).all():
        return CheckResult(name, False, "mesh has non-finite vertices")
    size = mesh.bounds[1] - mesh.bounds[0]
    if (size <= 1e-9).any():
        return CheckResult(name, False, f"degenerate bounding box, size {[float(s) for s in size]}")
    if spec.kind == "mesh" and spec.collision.approximation not in ("box", "convex_hull"):
        if not all(p.mesh.is_watertight for p in parts):
            return CheckResult(name, False, "mesh is not watertight; use collision box or convex_hull or repair it")
    volume, _ = _volume_and_com(parts)
    if spec.collision.approximation != "mesh" and not volume > 0.0:
        return CheckResult(name, False, "volume is not positive (dynamic objects need a closed solid)")
    return CheckResult(name, True, f"{len(verts)} vertices, volume {volume:.6g} m^3")


def _check_collision(spec: ObjectSpec) -> CheckResult:
    name = "collision_valid"
    approx = spec.collision.approximation
    if approx not in ALLOWED_APPROXIMATIONS.get(spec.kind, ()):
        return CheckResult(name, False, f"approximation {approx!r} is not allowed for kind {spec.kind!r} "
                                        f"(allowed: {list(ALLOWED_APPROXIMATIONS.get(spec.kind, ()))})")
    try:
        count = collision_part_count(spec)
    except Exception as exc:
        return CheckResult(name, False, f"cannot count collision parts: {exc}")
    if approx == "convex_decomposition" and count > spec.collision.max_parts:
        return CheckResult(name, False, f"{count} collision parts exceed max_parts {spec.collision.max_parts}")
    return CheckResult(name, True, f"{approx}, {count} collision part(s)")


def _check_mass(spec: ObjectSpec) -> CheckResult:
    name = "mass_positive"
    try:
        mass = object_info(spec)["mass_kg"]
    except Exception as exc:
        if spec.mass_kg is not None:
            mass = spec.mass_kg
        else:
            return CheckResult(name, False, f"mass could not be computed: {exc}")
    if spec.mass_kg is not None:
        mass = spec.mass_kg
    if not math.isfinite(mass) or mass <= 0.0:
        return CheckResult(name, False, f"mass must be > 0 and finite, got {mass}")
    return CheckResult(name, True, f"mass {mass:.6g} kg")


def _footprint(spec: ObjectSpec) -> np.ndarray:
    lo, hi = build_mesh(spec).bounds
    return (hi - lo)[:2]


def _check_table(spec: ObjectSpec, table_size_m) -> CheckResult:
    name = "fits_on_table"
    if table_size_m is None:
        return CheckResult(name, None, "no table size given")
    table = (float(table_size_m),) * 2 if isinstance(table_size_m, (int, float)) else tuple(float(v) for v in table_size_m)
    try:
        foot = _footprint(spec)
    except Exception as exc:
        return CheckResult(name, False, f"footprint unavailable: {exc}")
    if (np.sort(foot) <= np.sort(np.asarray(table))[: len(foot)] + 1e-12).all():
        return CheckResult(name, True, f"footprint {foot[0]:.4g} x {foot[1]:.4g} m within table {table[0]:.4g} x {table[1]:.4g} m")
    return CheckResult(name, False, f"footprint {foot[0]:.4g} x {foot[1]:.4g} m exceeds table {table[0]:.4g} x {table[1]:.4g} m")


def _check_gripper(spec: ObjectSpec, arm: str | None) -> CheckResult:
    name = "gripper_fit"
    if arm is None:
        return CheckResult(name, None, "no arm given")
    opening, source = _jaw_opening(arm)
    if opening is None:
        return CheckResult(name, None, f"arm {arm!r} declares no jaw opening")
    try:
        width = min_horizontal_width(build_mesh(spec).vertices[:, :2])
    except Exception as exc:
        return CheckResult(name, False, f"width unavailable: {exc}")
    if width <= opening + 1e-12:
        return CheckResult(name, True, f"smallest width {width:.4g} m <= jaw opening {opening:.4g} m ({source})")
    return CheckResult(name, False, f"smallest width {width:.4g} m exceeds jaw opening {opening:.4g} m ({source})")


def check_object(spec: ObjectSpec, *, table_size_m=None, arm: str | None = None) -> CheckReport:
    """Run all simulator-free checks. ``table_size_m`` is (x, y) or a float; ``arm`` names arms/<arm>/."""
    results = (
        _check_geometry(spec),
        _check_collision(spec),
        _check_mass(spec),
        _check_table(spec, table_size_m),
        _check_gripper(spec, arm),
    )
    return CheckReport(object_id=spec.id, results=results)
