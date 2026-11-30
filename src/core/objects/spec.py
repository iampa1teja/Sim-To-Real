"""Object specs: strict parsing of ``objects/<id>/object.toml`` into frozen dataclasses (no mesh libraries)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.generate.errors import ConfigError
from core.objects.materials import (
    DEFAULT_DYNAMIC_FRICTION,
    DEFAULT_RESTITUTION,
    DEFAULT_STATIC_FRICTION,
    get_material,
)

ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
KINDS = ("primitive", "group", "mesh", "revolve", "extrude")
ORIGINS = ("center", "bottom")
SHAPE_TYPES = ("box", "cylinder", "sphere", "capsule")
APPROXIMATIONS = ("box", "convex_hull", "convex_decomposition", "mesh", "primitive")
MESH_SUFFIXES = (".obj", ".stl", ".ply", ".glb")
UNITS = ("m", "mm")
DEFAULT_MAX_PARTS = 16
DEFAULT_SEGMENTS = 48
DEFAULT_FLOOR_M = 0.003


@dataclass(frozen=True)
class ShapeSpec:
    """A primitive: box (size), cylinder/capsule (radius, height), sphere (radius). Capsule height is total."""

    type: str
    size: tuple[float, float, float] | None = None
    radius: float | None = None
    height: float | None = None


@dataclass(frozen=True)
class PartSpec:
    """One member of a group: a primitive plus a pose (rotation_deg is extrinsic XYZ Euler)."""

    shape: ShapeSpec
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class MeshSpec:
    """An imported mesh file (relative to the object folder), scaled per axis; units m or mm."""

    file: str
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    units: str = "m"


@dataclass(frozen=True)
class RevolveSpec:
    """Outer profile (r, z) in metres revolved about Z; ``thickness`` makes a hollow wall."""

    profile: tuple[tuple[float, float], ...]
    thickness: float | None = None
    segments: int = DEFAULT_SEGMENTS


@dataclass(frozen=True)
class ExtrudeSpec:
    """Closed polygon outline (x, y) extruded along Z; ``wall`` makes a hollow tray with a ``floor``."""

    outline: tuple[tuple[float, float], ...]
    height: float
    wall: float | None = None
    floor: float = DEFAULT_FLOOR_M


@dataclass(frozen=True)
class CollisionSpec:
    """Collision approximation; ``max_parts`` caps convex_decomposition hulls."""

    approximation: str = "convex_hull"
    max_parts: int = DEFAULT_MAX_PARTS


@dataclass(frozen=True)
class PhysicsSpec:
    """Optional contact overrides; None means use the material's value."""

    static_friction: float | None = None
    dynamic_friction: float | None = None
    restitution: float | None = None


@dataclass(frozen=True)
class ObjectSpec:
    """A validated object definition. ``folder`` is where relative mesh files resolve (not serialised)."""

    id: str
    kind: str
    description: str = ""
    material: str | None = None
    density_kg_m3: float | None = None
    mass_kg: float | None = None
    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    origin: str = "center"
    shape: ShapeSpec | None = None
    parts: tuple[PartSpec, ...] = ()
    mesh: MeshSpec | None = None
    revolve: RevolveSpec | None = None
    extrude: ExtrudeSpec | None = None
    collision: CollisionSpec = field(default_factory=CollisionSpec)
    physics: PhysicsSpec = field(default_factory=PhysicsSpec)
    folder: Path | None = field(default=None, compare=False, repr=False)

    @property
    def density(self) -> float:
        """Density in kg/m^3: explicit, else from the material."""
        if self.density_kg_m3 is not None:
            return self.density_kg_m3
        return get_material(self.material).density_kg_m3

    @property
    def static_friction(self) -> float:
        return _first(self.physics.static_friction, self._mat("static_friction", DEFAULT_STATIC_FRICTION))

    @property
    def dynamic_friction(self) -> float:
        return _first(self.physics.dynamic_friction, self._mat("dynamic_friction", DEFAULT_DYNAMIC_FRICTION))

    @property
    def restitution(self) -> float:
        return _first(self.physics.restitution, self._mat("restitution", DEFAULT_RESTITUTION))

    def _mat(self, attr: str, default: float) -> float:
        return getattr(get_material(self.material), attr) if self.material else default

    def to_toml_dict(self) -> dict[str, Any]:
        """Return the ``{"object": {...}}`` table that ``parse_object`` reads back to an equal spec."""
        obj: dict[str, Any] = {"id": self.id, "description": self.description, "kind": self.kind}
        if self.material is not None:
            obj["material"] = self.material
        if self.density_kg_m3 is not None:
            obj["density_kg_m3"] = self.density_kg_m3
        if self.mass_kg is not None:
            obj["mass_kg"] = self.mass_kg
        obj["color"] = list(self.color)
        obj["origin"] = self.origin
        if self.shape is not None:
            obj["shape"] = _shape_dict(self.shape)
        if self.parts:
            obj["parts"] = [
                {**_shape_dict(p.shape), "position": list(p.position), "rotation_deg": list(p.rotation_deg)}
                for p in self.parts
            ]
        if self.mesh is not None:
            obj["mesh"] = {"file": self.mesh.file, "scale": list(self.mesh.scale), "units": self.mesh.units}
        if self.revolve is not None:
            rev: dict[str, Any] = {"profile": [list(p) for p in self.revolve.profile]}
            if self.revolve.thickness is not None:
                rev["thickness"] = self.revolve.thickness
            rev["segments"] = self.revolve.segments
            obj["revolve"] = rev
        if self.extrude is not None:
            ext: dict[str, Any] = {"outline": [list(p) for p in self.extrude.outline], "height": self.extrude.height}
            if self.extrude.wall is not None:
                ext["wall"] = self.extrude.wall
                ext["floor"] = self.extrude.floor
            obj["extrude"] = ext
        coll: dict[str, Any] = {"approximation": self.collision.approximation}
        if self.collision.max_parts != DEFAULT_MAX_PARTS or self.collision.approximation == "convex_decomposition":
            coll["max_parts"] = self.collision.max_parts
        obj["collision"] = coll
        phys = {k: v for k, v in (("static_friction", self.physics.static_friction),
                                  ("dynamic_friction", self.physics.dynamic_friction),
                                  ("restitution", self.physics.restitution)) if v is not None}
        if phys:
            obj["physics"] = phys
        return {"object": obj}


def _first(value, fallback):
    return fallback if value is None else value


def _shape_dict(shape: ShapeSpec) -> dict[str, Any]:
    out: dict[str, Any] = {"type": shape.type}
    if shape.size is not None:
        out["size"] = list(shape.size)
    if shape.radius is not None:
        out["radius"] = shape.radius
    if shape.height is not None:
        out["height"] = shape.height
    return out


# ----------------------------------------------------------------------------------------------- parsing


def _num(value, where: str, *, positive: bool = False, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where} must be a finite number, got {value!r}")
    value = float(value)
    if positive and value <= 0.0:
        raise ConfigError(f"{where} must be > 0, got {value}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where} must be >= {minimum}, got {value}")
    return value


def _vec(value, n: int, where: str, *, positive: bool = False) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ConfigError(f"{where} must be a list of {n} numbers, got {value!r}")
    return tuple(_num(v, f"{where}[{i}]", positive=positive) for i, v in enumerate(value))


def _table(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a table, got {type(value).__name__}")
    return value


def _check_keys(table: dict, allowed: set[str] | tuple[str, ...], where: str) -> None:
    for key in table:
        if key not in allowed:
            raise ConfigError(f"{where}.{key}: unknown key (allowed: {sorted(allowed)})")


def _choice(value, choices: tuple[str, ...], where: str) -> str:
    if value not in choices:
        raise ConfigError(f"{where} must be one of {list(choices)}, got {value!r}")
    return value


def _parse_shape(table: dict, where: str, extra: tuple[str, ...] = ()) -> ShapeSpec:
    _check_keys(table, ("type", "size", "radius", "height") + extra, where)
    if "type" not in table:
        raise ConfigError(f"{where}.type is required")
    kind = _choice(table["type"], SHAPE_TYPES, f"{where}.type")
    needed = {"box": ("size",), "cylinder": ("radius", "height"), "sphere": ("radius",),
              "capsule": ("radius", "height")}[kind]
    for key in ("size", "radius", "height"):
        if key in needed and key not in table:
            raise ConfigError(f"{where}.{key} is required for type {kind!r}")
        if key not in needed and key in table:
            raise ConfigError(f"{where}.{key}: not valid for type {kind!r}")
    size = _vec(table["size"], 3, f"{where}.size", positive=True) if "size" in table else None
    radius = _num(table["radius"], f"{where}.radius", positive=True) if "radius" in table else None
    height = _num(table["height"], f"{where}.height", positive=True) if "height" in table else None
    if kind == "capsule" and height < 2.0 * radius:
        raise ConfigError(f"{where}.height must be >= 2 * radius for a capsule (total height), got {height}")
    return ShapeSpec(type=kind, size=size, radius=radius, height=height)


def _parse_parts(value, where: str) -> tuple[PartSpec, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty list of tables")
    parts = []
    for i, item in enumerate(value):
        w = f"{where}[{i}]"
        item = _table(item, w)
        shape = _parse_shape(item, w, extra=("position", "rotation_deg"))
        pos = _vec(item.get("position", (0, 0, 0)), 3, f"{w}.position")
        rot = _vec(item.get("rotation_deg", (0, 0, 0)), 3, f"{w}.rotation_deg")
        parts.append(PartSpec(shape=shape, position=pos, rotation_deg=rot))
    return tuple(parts)


def _parse_mesh(table: dict, where: str) -> MeshSpec:
    _check_keys(table, ("file", "scale", "units"), where)
    file = table.get("file")
    if not isinstance(file, str) or not file:
        raise ConfigError(f"{where}.file is required (a path relative to the object folder)")
    if Path(file).suffix.lower() not in MESH_SUFFIXES:
        raise ConfigError(f"{where}.file must end with one of {list(MESH_SUFFIXES)}, got {file!r}")
    if Path(file).is_absolute() or ".." in Path(file).parts:
        raise ConfigError(f"{where}.file must be relative to the object folder, got {file!r}")
    scale = table.get("scale", 1.0)
    if isinstance(scale, (list, tuple)):
        scale = _vec(scale, 3, f"{where}.scale", positive=True)
    else:
        s = _num(scale, f"{where}.scale", positive=True)
        scale = (s, s, s)
    units = _choice(table.get("units", "m"), UNITS, f"{where}.units")
    return MeshSpec(file=file, scale=scale, units=units)


def _pairs(value, where: str, minimum: int) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (list, tuple)) or len(value) < minimum:
        raise ConfigError(f"{where} must be a list of at least {minimum} [a, b] pairs")
    return tuple(_vec(p, 2, f"{where}[{i}]") for i, p in enumerate(value))


def _parse_revolve(table: dict, where: str) -> RevolveSpec:
    _check_keys(table, ("profile", "thickness", "segments"), where)
    if "profile" not in table:
        raise ConfigError(f"{where}.profile is required")
    profile = _pairs(table["profile"], f"{where}.profile", 2)
    for i, (r, z) in enumerate(profile):
        if r < 0:
            raise ConfigError(f"{where}.profile[{i}]: r must be >= 0, got {r}")
        if i and z < profile[i - 1][1]:
            raise ConfigError(f"{where}.profile[{i}]: z must be monotone non-decreasing, got {z} after {profile[i-1][1]}")
        if i and (r, z) == profile[i - 1]:
            raise ConfigError(f"{where}.profile[{i}]: repeats the previous point")
    z_span = profile[-1][1] - profile[0][1]
    if z_span <= 0:
        raise ConfigError(f"{where}.profile must rise in z (first z {profile[0][1]}, last z {profile[-1][1]})")
    thickness = None
    if "thickness" in table:
        thickness = _num(table["thickness"], f"{where}.thickness", positive=True)
        if thickness >= max(r for r, _ in profile) or thickness >= z_span:
            raise ConfigError(f"{where}.thickness {thickness} must be smaller than the profile radius and height")
    segments = table.get("segments", DEFAULT_SEGMENTS)
    if isinstance(segments, bool) or not isinstance(segments, int) or segments < 3:
        raise ConfigError(f"{where}.segments must be an integer >= 3, got {segments!r}")
    return RevolveSpec(profile=profile, thickness=thickness, segments=segments)


def _segments_cross(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def _parse_extrude(table: dict, where: str) -> ExtrudeSpec:
    _check_keys(table, ("outline", "height", "wall", "floor"), where)
    if "outline" not in table:
        raise ConfigError(f"{where}.outline is required")
    if "height" not in table:
        raise ConfigError(f"{where}.height is required")
    outline = _pairs(table["outline"], f"{where}.outline", 3)
    height = _num(table["height"], f"{where}.height", positive=True)
    n = len(outline)
    area2 = sum(outline[i][0] * outline[(i + 1) % n][1] - outline[(i + 1) % n][0] * outline[i][1] for i in range(n))
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_cross(outline[i], outline[(i + 1) % n], outline[j], outline[(j + 1) % n]):
                raise ConfigError(f"{where}.outline self-intersects (edges {i} and {j})")
    if abs(area2) < 1e-18:
        raise ConfigError(f"{where}.outline has zero area")
    wall = _num(table["wall"], f"{where}.wall", positive=True) if "wall" in table else None
    floor = _num(table.get("floor", DEFAULT_FLOOR_M), f"{where}.floor", positive=True)
    if wall is not None and floor >= height:
        raise ConfigError(f"{where}.floor {floor} must be smaller than height {height}")
    return ExtrudeSpec(outline=outline, height=height, wall=wall, floor=floor)


_KIND_TABLE = {"primitive": "shape", "group": "parts", "mesh": "mesh", "revolve": "revolve", "extrude": "extrude"}


def parse_object(table: dict, folder: Path | str | None = None) -> ObjectSpec:
    """Validate an object table (``{"object": {...}}`` or the bare table) and return an ObjectSpec."""
    table = _table(table, "object")
    if set(table) == {"object"}:
        table = table["object"]
    table = _table(table, "object")
    _check_keys(table, ("id", "description", "kind", "material", "density_kg_m3", "mass_kg", "color", "origin",
                        "shape", "parts", "mesh", "revolve", "extrude", "collision", "physics"), "object")
    for key in ("id", "kind"):
        if key not in table:
            raise ConfigError(f"object.{key} is required")
    obj_id = table["id"]
    if not isinstance(obj_id, str) or not ID_RE.match(obj_id):
        raise ConfigError(f"object.id must match [a-z][a-z0-9_]*, got {obj_id!r}")
    folder = Path(folder) if folder is not None else None
    if folder is not None and folder.name != obj_id:
        raise ConfigError(f"object.id {obj_id!r} must equal the folder name {folder.name!r}")
    kind = _choice(table["kind"], KINDS, "object.kind")
    description = table.get("description", "")
    if not isinstance(description, str):
        raise ConfigError("object.description must be a string")

    has_mat, has_density = "material" in table, "density_kg_m3" in table
    if has_mat == has_density:
        raise ConfigError("object needs exactly one of material or density_kg_m3")
    material = density = None
    if has_mat:
        material = table["material"]
        get_material(material)
    else:
        density = _num(table["density_kg_m3"], "object.density_kg_m3", positive=True)
    mass = _num(table["mass_kg"], "object.mass_kg", positive=True) if "mass_kg" in table else None

    color = _vec(table.get("color", (0.7, 0.7, 0.7)), 3, "object.color")
    if any(c < 0.0 or c > 1.0 for c in color):
        raise ConfigError(f"object.color must have components in 0..1, got {list(color)}")
    origin = _choice(table.get("origin", "center"), ORIGINS, "object.origin")

    wanted = _KIND_TABLE[kind]
    for key in _KIND_TABLE.values():
        if key != wanted and key in table:
            raise ConfigError(f"object.{key}: not valid for kind {kind!r} (it uses [object.{wanted}])")
    if wanted not in table:
        raise ConfigError(f"object.{wanted} is required for kind {kind!r}")
    shape = parts = mesh = revolve = extrude = None
    if kind == "primitive":
        shape = _parse_shape(_table(table["shape"], "object.shape"), "object.shape")
    elif kind == "group":
        parts = _parse_parts(table["parts"], "object.parts")
    elif kind == "mesh":
        mesh = _parse_mesh(_table(table["mesh"], "object.mesh"), "object.mesh")
    elif kind == "revolve":
        revolve = _parse_revolve(_table(table["revolve"], "object.revolve"), "object.revolve")
    else:
        extrude = _parse_extrude(_table(table["extrude"], "object.extrude"), "object.extrude")

    coll = _table(table.get("collision", {}), "object.collision")
    _check_keys(coll, ("approximation", "max_parts"), "object.collision")
    default_approx = "primitive" if kind in ("primitive", "group") else "convex_hull"
    approx = _choice(coll.get("approximation", default_approx), APPROXIMATIONS, "object.collision.approximation")
    max_parts = coll.get("max_parts", DEFAULT_MAX_PARTS)
    if isinstance(max_parts, bool) or not isinstance(max_parts, int) or max_parts < 1:
        raise ConfigError(f"object.collision.max_parts must be an integer >= 1, got {max_parts!r}")

    phys = _table(table.get("physics", {}), "object.physics")
    _check_keys(phys, ("static_friction", "dynamic_friction", "restitution"), "object.physics")
    static = _num(phys["static_friction"], "object.physics.static_friction", minimum=0.0) \
        if "static_friction" in phys else None
    dynamic = _num(phys["dynamic_friction"], "object.physics.dynamic_friction", minimum=0.0) \
        if "dynamic_friction" in phys else None
    rest = _num(phys["restitution"], "object.physics.restitution", minimum=0.0) if "restitution" in phys else None
    if rest is not None and rest > 1.0:
        raise ConfigError(f"object.physics.restitution must be <= 1, got {rest}")

    return ObjectSpec(
        id=obj_id, kind=kind, description=description, material=material, density_kg_m3=density, mass_kg=mass,
        color=color, origin=origin, shape=shape, parts=parts or (), mesh=mesh, revolve=revolve, extrude=extrude,
        collision=CollisionSpec(approximation=approx, max_parts=max_parts),
        physics=PhysicsSpec(static_friction=static, dynamic_friction=dynamic, restitution=rest),
        folder=folder,
    )
