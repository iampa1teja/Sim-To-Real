"""Build trimesh geometry for every object kind (primitive, group, mesh, revolve, extrude)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from trimesh import creation, transformations

from core.generate.errors import ConfigError
from core.objects import mesh as mesh_io
from core.objects.spec import ExtrudeSpec, ObjectSpec, RevolveSpec, ShapeSpec

SECTIONS = 48


@dataclass(frozen=True)
class BuiltPart:
    """A mesh in the object frame; ``shape`` and ``transform`` (canonical primitive pose) when a primitive."""

    mesh: trimesh.Trimesh
    shape: ShapeSpec | None
    transform: np.ndarray


def primitive_mesh(shape: ShapeSpec) -> trimesh.Trimesh:
    """Canonical primitive centred at the origin with its axis along Z."""
    if shape.type == "box":
        return creation.box(extents=shape.size)
    if shape.type == "cylinder":
        return creation.cylinder(radius=shape.radius, height=shape.height, sections=SECTIONS)
    if shape.type == "sphere":
        return creation.icosphere(subdivisions=3, radius=shape.radius)
    if shape.type == "capsule":
        return creation.capsule(height=shape.height - 2.0 * shape.radius, radius=shape.radius, count=[16, 16])
    raise ConfigError(f"Unknown shape type {shape.type!r}")


def _pose(position, rotation_deg) -> np.ndarray:
    rx, ry, rz = np.radians(rotation_deg)
    matrix = transformations.euler_matrix(rx, ry, rz, "sxyz")
    matrix[:3, 3] = position
    return matrix


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def _revolve(spec: RevolveSpec) -> trimesh.Trimesh:
    from shapely import affinity
    from shapely.geometry import MultiPolygon, Polygon, box

    profile = [tuple(p) for p in spec.profile]
    r_max = max(r for r, _ in profile)
    z0, z1 = profile[0][1], profile[-1][1]
    ring = list(profile)
    if ring[-1][0] > 0:
        ring.append((0.0, ring[-1][1]))
    if ring[0][0] > 0:
        ring.append((0.0, ring[0][1]))
    solid = Polygon(ring)
    if not solid.is_valid or solid.area <= 0:
        raise ConfigError("revolve.profile does not form a valid closed cross-section")
    if spec.thickness is None:
        section = solid
    else:
        # Extend the open rim upward, mirror across the axis, shrink by the wall thickness, then clip
        # the cavity to the rim plane so the top stays open.
        reach = 2.0 * (z1 - z0) + 10.0 * spec.thickness
        ext_ring = list(profile) + [(profile[-1][0], z1 + reach), (0.0, z1 + reach)]
        if ext_ring[0][0] > 0:
            ext_ring.append((0.0, ext_ring[0][1]))
        ext = Polygon(ext_ring)
        both = ext.union(affinity.scale(ext, xfact=-1.0, yfact=1.0, origin=(0, 0)))
        cavity = both.buffer(-spec.thickness, join_style=2, mitre_limit=10.0)
        cavity = cavity.intersection(box(0.0, z0 - 1.0, r_max + 1.0, z1))
        section = solid.difference(cavity)
    if isinstance(section, MultiPolygon):
        section = max(section.geoms, key=lambda g: g.area)
    if section.is_empty or section.area <= 0 or len(section.interiors):
        raise ConfigError("revolve.thickness leaves no valid wall for this profile")
    coords = np.asarray(section.exterior.coords)[:-1]
    if not section.exterior.is_ccw:
        coords = coords[::-1]
    start = int(np.lexsort((coords[:, 1], coords[:, 0]))[0])  # lowest point on the axis (or smallest r)
    coords = np.roll(coords, -start, axis=0)
    return _clean(creation.revolve(coords, sections=spec.segments))


def _ring_wall(ring: np.ndarray, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(ring)
    verts = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)])])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]
    return verts, np.asarray(faces)


def _extrude(spec: ExtrudeSpec) -> trimesh.Trimesh:
    from shapely.geometry import MultiPolygon, Polygon

    outline = Polygon(spec.outline)
    if not outline.is_valid or outline.area <= 0:
        raise ConfigError("extrude.outline is not a valid polygon")
    if spec.wall is None:
        return _clean(creation.extrude_polygon(outline, spec.height))
    cavity = outline.buffer(-spec.wall, join_style=2, mitre_limit=10.0)
    if isinstance(cavity, MultiPolygon) or cavity.is_empty or cavity.area <= 0:
        raise ConfigError(f"extrude.wall {spec.wall} leaves no cavity inside the outline")
    h, floor = spec.height, spec.floor
    pieces = []

    def planar(poly: Polygon, z: float, up: bool) -> trimesh.Trimesh:
        v2, f = creation.triangulate_polygon(poly)
        f = np.asarray(f)
        if not up:
            f = f[:, ::-1]
        return trimesh.Trimesh(np.column_stack([v2, np.full(len(v2), z)]), f, process=False)

    pieces.append(planar(outline, 0.0, False))
    pieces.append(planar(cavity, floor, True))
    pieces.append(planar(Polygon(outline.exterior.coords, [cavity.exterior.coords]), h, True))
    outer = np.asarray(outline.exterior.coords)[:-1]
    inner = np.asarray(cavity.exterior.coords)[:-1]
    for ring, z0, z1, flip in ((outer, 0.0, h, False), (inner, floor, h, True)):
        v, f = _ring_wall(ring, z0, z1)
        pieces.append(trimesh.Trimesh(v, f[:, ::-1] if flip else f, process=False))
    mesh = trimesh.util.concatenate(pieces)
    return _clean(mesh)


def _raw_parts(spec: ObjectSpec) -> list[BuiltPart]:
    eye = np.eye(4)
    if spec.kind == "primitive":
        return [BuiltPart(primitive_mesh(spec.shape), spec.shape, eye)]
    if spec.kind == "group":
        out = []
        for part in spec.parts:
            pose = _pose(part.position, part.rotation_deg)
            out.append(BuiltPart(primitive_mesh(part.shape).apply_transform(pose), part.shape, pose))
        return out
    if spec.kind == "mesh":
        if spec.folder is None:
            raise ConfigError(f"object {spec.id!r}: mesh kind needs the object folder to resolve {spec.mesh.file!r}")
        return [BuiltPart(mesh_io.load_mesh(spec.folder / spec.mesh.file, spec.mesh.scale, spec.mesh.units), None, eye)]
    if spec.kind == "revolve":
        return [BuiltPart(_revolve(spec.revolve), None, eye)]
    if spec.kind == "extrude":
        return [BuiltPart(_extrude(spec.extrude), None, eye)]
    raise ConfigError(f"Unknown object kind {spec.kind!r}")


def build_parts(spec: ObjectSpec) -> list[BuiltPart]:
    """Build the object's parts with ``spec.origin`` applied (centre or bottom, x/y centred)."""
    parts = _raw_parts(spec)
    bounds = np.vstack([p.mesh.bounds for p in parts])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    centre = (lo + hi) / 2.0
    offset = -centre
    if spec.origin == "bottom":
        offset[2] = -lo[2]
    shift = transformations.translation_matrix(offset)
    return [BuiltPart(p.mesh.copy().apply_transform(shift), p.shape, shift @ p.transform) for p in parts]


def build_mesh(spec: ObjectSpec) -> trimesh.Trimesh:
    """Build one mesh for the whole object (parts concatenated without merging vertices)."""
    parts = build_parts(spec)
    if len(parts) == 1:
        return parts[0].mesh
    return trimesh.util.concatenate([p.mesh for p in parts])
