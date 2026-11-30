"""The object library on disk: objects/<id>/{object.toml, mesh/, usd/<id>.usda} with CRUD helpers."""

from __future__ import annotations

import copy
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

from core.generate.errors import ConfigError, SchemaError
from core.objects import mesh as mesh_io
from core.objects._toml import dump_toml
from core.objects.spec import ID_RE, ObjectSpec, parse_object
from core.objects.usd_writer import usd_text
from core.paths import repo_dir


def objects_dir() -> Path:
    """Return the objects/ folder: $S2R_OBJECTS_DIR, else the repo's objects/."""
    configured = os.environ.get("S2R_OBJECTS_DIR")
    return Path(configured) if configured else repo_dir("objects")


def object_path(object_id: str) -> Path:
    """Folder of ``object_id`` (validates the id so ids cannot escape the library)."""
    if not isinstance(object_id, str) or not ID_RE.match(object_id):
        raise ConfigError(f"Object id must match [a-z][a-z0-9_]*, got {object_id!r}")
    return objects_dir() / object_id


def usd_path(object_id: str) -> Path:
    """Path of the generated USD of ``object_id``."""
    return object_path(object_id) / "usd" / f"{object_id}.usda"


def list_objects() -> list[str]:
    """Sorted ids of all objects (folders with an object.toml; folders starting with '_' are skipped)."""
    root = objects_dir()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "object.toml").is_file())


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"Unknown object: {path.parent.name!r} (no {path})") from None
    except tomllib.TOMLDecodeError as exc:
        raise SchemaError(f"{path}: invalid TOML: {exc}") from exc


def load_object(object_id: str) -> ObjectSpec:
    """Read and validate objects/<id>/object.toml."""
    folder = object_path(object_id)
    path = folder / "object.toml"
    try:
        return parse_object(_read_toml(path), folder)
    except ConfigError as exc:
        if isinstance(exc, SchemaError) or not path.is_file():
            raise
        raise SchemaError(f"{path}: {exc}") from exc


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _store(spec: ObjectSpec) -> None:
    """Write object.toml and usd/<id>.usda; geometry errors surface before anything is written."""
    usda = usd_text(spec)
    folder = spec.folder
    _write_text_atomic(folder / "usd" / f"{spec.id}.usda", usda)
    _write_text_atomic(folder / "object.toml", dump_toml(spec.to_toml_dict()))


def create_object(table: dict) -> ObjectSpec:
    """Validate ``table``, write objects/<id>/object.toml and build its USD. Refuses existing ids."""
    probe = parse_object(table)
    folder = object_path(probe.id)
    if folder.exists():
        raise ConfigError(f"Object {probe.id!r} already exists at {folder}")
    spec = parse_object(table, folder)
    _store(spec)
    return spec


def _deep_merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def update_object(object_id: str, changes: dict) -> ObjectSpec:
    """Deep-merge ``changes`` (``None`` deletes a key) into the object, re-validate and rewrite files."""
    folder = object_path(object_id)
    if object_id.startswith("_"):
        raise ConfigError(f"Object {object_id!r} is reserved")
    raw = _read_toml(folder / "object.toml")
    changes = changes["object"] if set(changes) == {"object"} else changes
    if "id" in changes and changes["id"] != object_id:
        raise ConfigError(f"object.id cannot be changed (got {changes['id']!r} for {object_id!r})")
    merged = {"object": _deep_merge(raw["object"], changes)}
    spec = parse_object(merged, folder)
    _store(spec)
    return spec


def delete_object(object_id: str) -> None:
    """Remove objects/<id>/ (ids starting with '_' such as the template are refused)."""
    if isinstance(object_id, str) and object_id.startswith("_"):
        raise ConfigError(f"Refusing to delete reserved object {object_id!r}")
    folder = object_path(object_id)
    if not folder.is_dir():
        raise ConfigError(f"Unknown object: {object_id!r}")
    shutil.rmtree(folder)


def import_mesh_object(object_id: str, src_mesh: Path | str, *, scale=1.0, units: str = "m",
                       material: str | None = None, density_kg_m3: float | None = None,
                       description: str = "", color=(0.7, 0.7, 0.7), origin: str = "center",
                       collision: str = "convex_hull", max_parts: int | None = None,
                       mass_kg: float | None = None, physics: dict | None = None) -> ObjectSpec:
    """Create a mesh-kind object from ``src_mesh`` (copied into mesh/); cleans up on failure."""
    folder = object_path(object_id)
    if folder.exists():
        raise ConfigError(f"Object {object_id!r} already exists at {folder}")
    try:
        rel = mesh_io.import_mesh(src_mesh, folder, scale, units)
        obj: dict[str, Any] = {
            "id": object_id, "description": description, "kind": "mesh", "color": list(color), "origin": origin,
            "mesh": {"file": rel, "scale": scale if not isinstance(scale, tuple) else list(scale), "units": units},
            "collision": {"approximation": collision},
        }
        if material is not None:
            obj["material"] = material
        if density_kg_m3 is not None:
            obj["density_kg_m3"] = density_kg_m3
        if mass_kg is not None:
            obj["mass_kg"] = mass_kg
        if max_parts is not None:
            obj["collision"]["max_parts"] = max_parts
        if physics:
            obj["physics"] = dict(physics)
        spec = parse_object({"object": obj}, folder)
        _store(spec)
        return spec
    except Exception:
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        raise
