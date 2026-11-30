"""Load, normalise and import mesh files (obj/stl/ply/glb) for kind = "mesh" objects."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import trimesh

from core.generate.errors import ConfigError
from core.objects.spec import MESH_SUFFIXES

_UNIT_TO_M = {"m": 1.0, "mm": 1e-3}


def load_mesh(path: Path | str, scale=1.0, units: str = "m") -> trimesh.Trimesh:
    """Load ``path`` as one repaired Trimesh in metres: vertices x scale x unit factor."""
    path = Path(path)
    if path.suffix.lower() not in MESH_SUFFIXES:
        raise ConfigError(f"Unsupported mesh format {path.suffix!r}; use one of {list(MESH_SUFFIXES)}")
    if units not in _UNIT_TO_M:
        raise ConfigError(f"Unknown mesh units {units!r}; use one of {list(_UNIT_TO_M)}")
    if not path.is_file():
        raise ConfigError(f"Mesh file not found: {path}")
    try:
        loaded = trimesh.load(str(path), force="mesh")
    except Exception as exc:  # trimesh raises many types for bad files
        raise ConfigError(f"Cannot read mesh {path}: {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ConfigError(f"Mesh {path} has no faces")
    mesh = loaded.copy()
    factor = np.broadcast_to(np.asarray(scale, dtype=float), (3,)) * _UNIT_TO_M[units]
    mesh.vertices = mesh.vertices * factor
    return repair_mesh(mesh)


def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Merge vertices, drop degenerate faces, fix normals/winding and fill small holes."""
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_inversion(mesh)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    return mesh


def import_mesh(src_path: Path | str, object_dir: Path | str, scale=1.0, units: str = "m") -> str:
    """Copy ``src_path`` into ``<object_dir>/mesh/`` and return its path relative to the object folder.

    The file is copied unchanged; scale and units are recorded in the spec and applied on load. The
    source is loaded once first so unreadable files are rejected before anything is written.
    """
    src = Path(src_path)
    load_mesh(src, scale, units)
    dest_dir = Path(object_dir) / "mesh"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest_dir / src.name)
    return f"mesh/{src.name}"
