"""Object tools (M-3): create (primitive, group, revolve, extrude), import a mesh, list, get, update, delete,
place in a scene, info. All geometry and file work is done by core.objects.library."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from core.objects import library
from core.objects.checks import object_info as compute_info
from core.scenes import writer
from s2r_mcp.call_log import repo_root
from s2r_mcp.errors import AlreadyExists, NotFound, ValidationFailed
from s2r_mcp.registry import tool
from s2r_mcp.tools._common import Color, Name, StrictModel, Vec2or3, Vec3, scene_table_or_404
from s2r_mcp.tools.scenes import _commit, _scene

IMPORT_DIRS_ENV = "S2R_MCP_IMPORT_DIRS"
Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
Approximation = Literal["primitive", "box", "convex_hull", "convex_decomposition", "mesh"]


# ----------------------------------------------------------------------------------------------- input models


class ShapeIn(StrictModel):
    type: Literal["box", "cylinder", "sphere", "capsule"]
    size: Vec3 | None = Field(None, description="box: [x, y, z] metres.")
    radius: float | None = Field(None, description="cylinder, sphere, capsule: metres.")
    height: float | None = Field(None, description="cylinder: height; capsule: TOTAL height (>= 2 * radius).")


class PartIn(ShapeIn):
    position: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_deg: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0], description="Extrinsic XYZ Euler.")


class RevolveIn(StrictModel):
    profile: list[Pair] = Field(min_length=2, description="Outer profile [r, z] pairs, z non-decreasing, r >= 0.")
    thickness: float | None = Field(None, description="Wall thickness; omit for a solid.")
    segments: int | None = Field(None, ge=3, le=512)


class ExtrudeIn(StrictModel):
    outline: list[Pair] = Field(min_length=3, description="Closed polygon [x, y], no self-intersection.")
    height: float
    wall: float | None = Field(None, description="Omit for a solid; set for a hollow tray.")
    floor: float | None = None


class CollisionIn(StrictModel):
    approximation: Approximation | None = None
    max_parts: int | None = Field(None, ge=1, le=256)


class PhysicsIn(StrictModel):
    static_friction: float | None = None
    dynamic_friction: float | None = None
    restitution: float | None = None


_KIND_SECTION = {"primitive": "shape", "group": "parts", "revolve": "revolve", "extrude": "extrude"}


class ObjectIn(StrictModel):
    id: Name
    kind: Literal["primitive", "group", "revolve", "extrude"]
    description: str = Field("", max_length=500)
    material: str | None = Field(None, description="Name from the material library (default pla if no density).")
    density_kg_m3: float | None = None
    mass_kg: float | None = Field(None, description="Explicit mass; otherwise volume x density.")
    color: Color = Field(default_factory=lambda: [0.7, 0.7, 0.7])
    origin: Literal["center", "bottom"] = "center"
    shape: ShapeIn | None = None
    parts: list[PartIn] | None = Field(None, min_length=1)
    revolve: RevolveIn | None = None
    extrude: ExtrudeIn | None = None
    collision: CollisionIn | None = None
    physics: PhysicsIn | None = None

    @model_validator(mode="after")
    def _section_matches_kind(self):
        wanted = _KIND_SECTION[self.kind]
        for section in _KIND_SECTION.values():
            present = getattr(self, section) is not None
            if section == wanted and not present:
                raise ValueError(f"'{wanted}' is required for kind '{self.kind}'")
            if section != wanted and present:
                raise ValueError(f"'{section}' is not valid for kind '{self.kind}' (it uses '{wanted}')")
        if self.material is not None and self.density_kg_m3 is not None:
            raise ValueError("give material or density_kg_m3, not both")
        return self

    def to_table(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        if "material" not in data and "density_kg_m3" not in data:
            data["material"] = "pla"
        return {"object": data}


# ----------------------------------------------------------------------------------------------- output models


class ObjectOut(StrictModel):
    id: str
    kind: str
    folder: str
    usd_path: str
    usd_exists: bool
    mass_kg: float
    info: dict[str, Any]


def _exists_or_404(object_id: str) -> None:
    if object_id not in library.list_objects():
        raise NotFound(f"Unknown object: {object_id!r}", {"object_id": object_id, "objects": library.list_objects()})


def _out(spec) -> ObjectOut:
    info = compute_info(spec)
    usd = library.usd_path(spec.id)
    return ObjectOut(id=spec.id, kind=spec.kind, folder=str(library.object_path(spec.id)), usd_path=str(usd),
                     usd_exists=usd.is_file(), mass_kg=info["mass_kg"], info=info)


def _fresh_id(object_id: str) -> None:
    if library.object_path(object_id).exists():
        raise AlreadyExists(f"Object {object_id!r} already exists", {"object_id": object_id})


# ----------------------------------------------------------------------------------------------- create / import


@tool("create_object", "Create an object from a primitive, a group of primitives, a revolved profile (bowl, cup) "
      "or an extruded outline (tray, plate). Writes object.toml and the USD.", ObjectIn, ObjectOut)
def create_object(inputs: ObjectIn) -> ObjectOut:
    _fresh_id(inputs.id)
    return _out(library.create_object(inputs.to_table()))


class ImportMeshIn(StrictModel):
    object_id: Name
    path: str = Field(min_length=1, description="Mesh file (obj, stl, ply, glb) inside an allowed import folder.")
    scale: float | Vec3 = 1.0
    units: Literal["m", "mm"] = "m"
    collision: Literal["box", "convex_hull", "convex_decomposition", "mesh"] = "convex_hull"
    max_parts: int | None = Field(None, ge=1, le=256)
    material: str | None = None
    density_kg_m3: float | None = None
    mass_kg: float | None = None
    color: Color = Field(default_factory=lambda: [0.7, 0.7, 0.7])
    origin: Literal["center", "bottom"] = "center"
    description: str = Field("", max_length=500)


def import_dirs() -> list[Path]:
    """Folders a mesh may be imported from: $S2R_MCP_IMPORT_DIRS (os.pathsep list), else <repo>/imports."""
    configured = os.environ.get(IMPORT_DIRS_ENV, "")
    dirs = [Path(p) for p in configured.split(os.pathsep) if p] or [repo_root() / "imports"]
    return [d.resolve() for d in dirs]


def _allowed_mesh(path_text: str) -> Path:
    path = Path(path_text)
    resolved = path.resolve() if path.is_absolute() else None
    allowed = import_dirs()
    if resolved is None:
        for base in allowed:
            candidate = (base / path).resolve()
            if candidate.is_file():
                resolved = candidate
                break
        else:
            resolved = (allowed[0] / path).resolve()
    if not any(resolved.is_relative_to(base) for base in allowed):
        raise ValidationFailed(f"Mesh path {path_text!r} is outside the allowed import folders",
                               {"allowed": [str(d) for d in allowed]})
    if not resolved.is_file():
        raise NotFound(f"Mesh file not found: {path_text}", {"allowed": [str(d) for d in allowed]})
    return resolved


@tool("import_mesh", "Import a mesh file as an object with scale, units and a collision approximation. The file "
      "must be inside an allowed import folder ($S2R_MCP_IMPORT_DIRS, default <repo>/imports).", ImportMeshIn,
      ObjectOut)
def import_mesh(inputs: ImportMeshIn) -> ObjectOut:
    _fresh_id(inputs.object_id)
    src = _allowed_mesh(inputs.path)
    scale = tuple(inputs.scale) if isinstance(inputs.scale, list) else inputs.scale
    material = inputs.material
    if material is None and inputs.density_kg_m3 is None:
        material = "pla"
    spec = library.import_mesh_object(
        inputs.object_id, src, scale=scale, units=inputs.units, material=material,
        density_kg_m3=inputs.density_kg_m3, description=inputs.description, color=tuple(inputs.color),
        origin=inputs.origin, collision=inputs.collision, max_parts=inputs.max_parts, mass_kg=inputs.mass_kg)
    return _out(spec)


# ----------------------------------------------------------------------------------------------- list / get


class NoInput(StrictModel):
    pass


class ObjectSummary(StrictModel):
    id: str
    kind: str = ""
    description: str = ""
    mass_kg: float | None = None
    valid: bool = True
    problem: str = ""


class ListObjectsOut(StrictModel):
    objects: list[ObjectSummary]


@tool("list_objects", "List the object library: id, kind, description, mass.", NoInput, ListObjectsOut)
def list_objects(_: NoInput) -> ListObjectsOut:
    items = []
    for object_id in library.list_objects():
        try:
            spec = library.load_object(object_id)
            items.append(ObjectSummary(id=object_id, kind=spec.kind, description=spec.description,
                                       mass_kg=compute_info(spec)["mass_kg"]))
        except Exception as exc:  # noqa: BLE001 - a broken object is reported, not hidden
            items.append(ObjectSummary(id=object_id, valid=False, problem=str(exc)))
    return ListObjectsOut(objects=items)


class ObjectIdIn(StrictModel):
    object_id: Name


class GetObjectOut(StrictModel):
    id: str
    spec: dict[str, Any]
    usd_path: str
    usd_exists: bool


@tool("get_object", "Get an object's full definition (the object.toml content) and where its USD is.",
      ObjectIdIn, GetObjectOut)
def get_object(inputs: ObjectIdIn) -> GetObjectOut:
    _exists_or_404(inputs.object_id)
    spec = library.load_object(inputs.object_id)
    usd = library.usd_path(spec.id)
    return GetObjectOut(id=spec.id, spec=spec.to_toml_dict()["object"], usd_path=str(usd), usd_exists=usd.is_file())


@tool("object_info", "Measured facts of an object: bounding box, size, volume, mass, centre of mass, watertight, "
      "collision part count.", ObjectIdIn, ObjectOut)
def object_info(inputs: ObjectIdIn) -> ObjectOut:
    _exists_or_404(inputs.object_id)
    return _out(library.load_object(inputs.object_id))


class UpdateObjectIn(StrictModel):
    object_id: Name
    changes: dict[str, Any] = Field(min_length=1, description="Deep-merged into object.toml; null deletes a key. "
                                    "The id and kind-defining section follow the object.toml schema.")


@tool("update_object", "Edit an object: merge changes into object.toml, re-validate and rebuild the USD.",
      UpdateObjectIn, ObjectOut)
def update_object(inputs: UpdateObjectIn) -> ObjectOut:
    _exists_or_404(inputs.object_id)
    return _out(library.update_object(inputs.object_id, inputs.changes))


class DeleteObjectOut(StrictModel):
    object_id: str
    deleted: bool
    still_placed_in: list[str] = Field(default_factory=list)


@tool("delete_object", "Delete an object folder. Lists scenes that still place it.", ObjectIdIn, DeleteObjectOut)
def delete_object(inputs: ObjectIdIn) -> DeleteObjectOut:
    _exists_or_404(inputs.object_id)
    placed = []
    for scene_name in writer.list_scene_names():
        try:
            objects = _scene(writer.read_scene_table(scene_name)).get("objects", [])
        except Exception:  # noqa: BLE001
            continue
        if any(o.get("id") == inputs.object_id for o in objects):
            placed.append(scene_name)
    library.delete_object(inputs.object_id)
    return DeleteObjectOut(object_id=inputs.object_id, deleted=True, still_placed_in=placed)


# ----------------------------------------------------------------------------------------------- place


class PlaceObjectIn(StrictModel):
    scene: Name
    object_id: Name
    position: Vec2or3 = Field(description="[x, y] or [x, y, z]; with [x, y] the object rests on the tabletop.")
    yaw_deg: float = 0.0
    name: Name | None = Field(None, description="Optional unique instance name.")


class PlaceObjectOut(StrictModel):
    scene: str
    placed: dict[str, Any]
    objects_in_scene: int


@tool("place_object", "Place a library object in a scene's [[scene.objects]] with position and yaw.",
      PlaceObjectIn, PlaceObjectOut)
def place_object(inputs: PlaceObjectIn) -> PlaceObjectOut:
    _exists_or_404(inputs.object_id)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    position = list(inputs.position)
    if len(position) == 2:
        height = scene.get("table", {}).get("height_m")
        if not isinstance(height, (int, float)):
            raise ValidationFailed("position needs z: the scene has no table height_m to rest the object on")
        bottom = compute_info(library.load_object(inputs.object_id))["bbox_min"][2]
        position.append(float(height) - bottom)
    objects = list(scene.get("objects", []))
    entry: dict[str, Any] = {"id": inputs.object_id, "position": position, "yaw_deg": inputs.yaw_deg}
    if inputs.name is not None:
        if any(o.get("name") == inputs.name for o in objects):
            raise AlreadyExists(f"An object named {inputs.name!r} is already placed in {inputs.scene!r}")
        entry["name"] = inputs.name
    objects.append(entry)
    scene["objects"] = objects
    _commit(inputs.scene, data, allow_no_arms=not scene.get("arms"))
    return PlaceObjectOut(scene=inputs.scene, placed=entry, objects_in_scene=len(objects))
