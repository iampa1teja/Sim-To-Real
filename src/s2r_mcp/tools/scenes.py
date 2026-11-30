"""Scene tools (M-2): list, get, create, set table, cameras, arms, delete. Edits go through write_scene."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from core.generate.errors import ConfigError
from core.scenes import writer
from s2r_mcp.call_log import repo_root
from s2r_mcp.errors import AlreadyExists, NotFound, ValidationFailed
from s2r_mcp.registry import tool
from s2r_mcp.tools._common import Color, Name, StrictModel, Vec2, Vec2or3, Vec3, scene_table_or_404, require_new_scene

PROTECTED_SCENES = ("rpd_meeting_room",)
ROOM_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
DEFAULT_TABLE = {"size_m": [1.2, 0.8], "height_m": 0.75, "position": [0.0, 0.0], "color": [0.6, 0.6, 0.6]}
DEFAULT_ROOM_CAMERA = {"position": [1.0, 0.0, 1.4], "target": [0.0, 0.0, 0.75], "focal_length": 20.0,
                       "horizontal_aperture": 21.13, "vertical_aperture": 15.85, "width": 640, "height": 480}
DEFAULT_WRIST_CAMERA = {"position": [0.005, 0.0707, -0.0002], "euler_degrees": [-25.0, -2.25, 2.15],
                        "focal_length": 18.15, "horizontal_aperture": 20.955, "vertical_aperture": 15.716,
                        "width": 640, "height": 480}
DEFAULT_VIEWER = {"eye": [1.8, -1.8, 1.85], "lookat": [0.0, 0.0, 0.8]}
DEFAULT_LIGHTING = {"intensity": 1000.0}
DEFAULT_APPEARANCE = {"robot_beige": [0.63, 0.72, 0.58], "ambient_intensity": 0.4}


# ----------------------------------------------------------------------------------------------- helpers


def _template_scene() -> dict[str, Any]:
    """The [scene] table of scenes/_template (defaults for cameras, lighting, wrist camera), or {}."""
    import tomllib

    path = repo_root() / "scenes" / "_template" / "scene.toml"
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle).get("scene", {})
    except (OSError, ValueError):
        return {}


def _default_wrist_camera() -> dict[str, Any]:
    arms = _template_scene().get("arms") or [{}]
    return copy.deepcopy(arms[0].get("wrist_camera") or DEFAULT_WRIST_CAMERA)


def _scene(table: dict[str, Any]) -> dict[str, Any]:
    return table["scene"]


def _table_height(scene: dict[str, Any]) -> float | None:
    height = scene.get("table", {}).get("height_m")
    return float(height) if isinstance(height, (int, float)) else None


def _commit(name: str, table: dict[str, Any], *, allow_no_arms: bool = False) -> None:
    try:
        writer.write_scene(name, table, allow_no_arms=allow_no_arms)
    except ConfigError as exc:
        raise ValidationFailed(f"Scene edit rejected, nothing was written: {exc}", {"scene": name}) from None


def _protected_check(name: str) -> None:
    if name.startswith("_"):
        raise ValidationFailed(f"Scene {name!r} is a reserved template", {"scene": name})
    if name in PROTECTED_SCENES or writer.is_protected(name):
        raise ValidationFailed(f"Scene {name!r} is protected (protected = true in its scene.toml) and cannot be "
                               "edited; copy it to a new scene instead", {"scene": name})


class SceneSummary(StrictModel):
    name: str
    kind: str = ""
    description: str = ""
    arms: list[str] = Field(default_factory=list)
    objects: int = 0
    protected: bool = False
    valid: bool = True
    problem: str = ""


def _summary(name: str) -> SceneSummary:
    summary = SceneSummary(name=name, protected=name in PROTECTED_SCENES or writer.is_protected(name))
    try:
        raw = _scene(writer.read_scene_table(name))
    except ConfigError as exc:
        summary.valid, summary.problem = False, str(exc)
        return summary
    summary.kind = str(raw.get("kind", ""))
    summary.description = str(raw.get("description", ""))
    summary.arms = [str(a.get("id", "")) for a in raw.get("arms", [])]
    summary.objects = len(raw.get("objects", []))
    if not summary.arms:
        summary.valid, summary.problem = False, "no arms placed yet"
        return summary
    try:
        writer.load_scene_at(writer.scene_folder(name))
    except Exception as exc:  # noqa: BLE001 - report any load problem as data
        summary.valid, summary.problem = False, str(exc)
    return summary


# ----------------------------------------------------------------------------------------------- list / get


class NoInput(StrictModel):
    pass


class ListScenesOut(StrictModel):
    scenes: list[SceneSummary]


@tool("list_scenes", "List the scenes (name, kind, arm ids, object count, whether each loads).", NoInput,
      ListScenesOut)
def list_scenes(_: NoInput) -> ListScenesOut:
    return ListScenesOut(scenes=[_summary(n) for n in writer.list_scene_names()])


class GetSceneIn(StrictModel):
    name: Name
    include_raw: bool = Field(False, description="Also return the full scene.toml content.")


class GetSceneOut(StrictModel):
    summary: SceneSummary
    table: dict[str, Any] = Field(default_factory=dict)
    arms: list[dict[str, Any]] = Field(default_factory=list)
    cameras: dict[str, Any] = Field(default_factory=dict)
    objects: list[dict[str, Any]] = Field(default_factory=list)
    room_usd: str | None = None
    joint_names: list[str] = Field(default_factory=list, description="LeRobot joint names of all arms.")
    raw: dict[str, Any] | None = None


@tool("get_scene", "Get one scene: table, arms (pose, home joints), cameras, placed objects, joint names.",
      GetSceneIn, GetSceneOut)
def get_scene(inputs: GetSceneIn) -> GetSceneOut:
    table = scene_table_or_404(inputs.name)
    raw = _scene(table)
    out = GetSceneOut(summary=_summary(inputs.name), table=raw.get("table", {}), cameras=raw.get("cameras", {}),
                      objects=raw.get("objects", []), room_usd=raw.get("room_usd"),
                      raw=table if inputs.include_raw else None)
    if raw.get("arms"):
        try:
            config = writer.load_scene_at(writer.scene_folder(inputs.name))
        except Exception:  # noqa: BLE001 - the summary already carries the problem
            out.arms = [dict(a) for a in raw["arms"]]
            return out
        from core.scenes import scene_joint_names

        out.arms = [{"id": a.id, "type": a.type, "position": list(a.position), "yaw_deg": a.yaw_deg,
                     "mount_correction_m": list(a.mount_correction_m), "home_joints": dict(a.home_joints),
                     "wrist_camera": dict(a.wrist_camera)} for a in config.arms]
        out.table = dict(config.table)
        out.joint_names = list(scene_joint_names(config)[1])
    return out


# ----------------------------------------------------------------------------------------------- create / delete


class TableIn(StrictModel):
    size_m: Vec2 | None = Field(None, description="Table size [x, y] in metres.")
    height_m: float | None = Field(None, description="Tabletop z in the world frame.")
    position: Vec2 | None = Field(None, description="Tabletop centre [x, y].")
    color: Color | None = Field(None, description="Linear RGB 0..1.")


class CreateSceneIn(StrictModel):
    name: Name
    kind: Literal["empty_table", "scanned_room"]
    description: str = Field("", max_length=500)
    table: TableIn | None = None
    room_usd: str | None = Field(None, description="scanned_room only: a USD file inside the repository.")
    room_usd_runtime: str | None = Field(None, description="scanned_room only: wrapper USD inside the repository.")

    @model_validator(mode="after")
    def _kind_fields(self):
        if self.kind == "scanned_room" and not self.room_usd:
            raise ValueError("room_usd is required when kind is 'scanned_room'")
        if self.kind == "empty_table" and (self.room_usd or self.room_usd_runtime):
            raise ValueError("room_usd is only valid when kind is 'scanned_room'")
        return self


class SceneOut(StrictModel):
    name: str
    path: str
    arms: list[str] = Field(default_factory=list)
    message: str = ""


def _repo_usd_relative(path_text: str, folder: Path) -> str:
    """``path_text`` (repo-relative or absolute) must be an existing USD file inside the repo; return it relative
    to the scene folder (that is how scene.toml stores room_usd)."""
    root = repo_root().resolve()
    candidate = Path(path_text)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValidationFailed(f"room USD must be inside the repository, got {path_text!r}", {"path": path_text})
    if resolved.suffix.lower() not in ROOM_SUFFIXES:
        raise ValidationFailed(f"room USD must be one of {list(ROOM_SUFFIXES)}, got {resolved.suffix!r}",
                               {"path": path_text})
    if not resolved.is_file():
        raise NotFound(f"room USD not found: {path_text}", {"path": path_text})
    return os.path.relpath(resolved, folder.resolve())


@tool("create_scene", "Create a scene: an empty procedural table, or a scanned room from a USD inside the repo. "
      "Arms are added afterwards with place_arm.", CreateSceneIn, SceneOut)
def create_scene(inputs: CreateSceneIn) -> SceneOut:
    require_new_scene(inputs.name)
    folder = writer.scene_folder(inputs.name)
    template = _template_scene()
    scene: dict[str, Any] = {"name": inputs.name, "description": inputs.description, "kind": inputs.kind,
                             "env_cfg": "sim.envs.scene_env_cfg:SceneEnvCfg"}
    table = dict(DEFAULT_TABLE)
    if inputs.table is not None:
        table.update(inputs.table.model_dump(exclude_none=True))
    if inputs.kind == "scanned_room":
        scene["room_usd"] = _repo_usd_relative(inputs.room_usd or "", folder)
        if inputs.room_usd_runtime:
            scene["room_usd_runtime"] = _repo_usd_relative(inputs.room_usd_runtime, folder)
        if inputs.table is not None:
            scene["table"] = table
    else:
        scene["table"] = table
    scene["cameras"] = {"room": copy.deepcopy(template.get("cameras", {}).get("room", DEFAULT_ROOM_CAMERA))}
    scene["viewer"] = copy.deepcopy(template.get("viewer", DEFAULT_VIEWER))
    scene["lighting"] = copy.deepcopy(template.get("lighting", DEFAULT_LIGHTING))
    scene["appearance"] = copy.deepcopy(template.get("appearance", DEFAULT_APPEARANCE))
    _commit(inputs.name, {"scene": scene}, allow_no_arms=True)
    return SceneOut(name=inputs.name, path=str(folder / "scene.toml"),
                    message="scene created without arms; add them with place_arm")


class DeleteSceneIn(StrictModel):
    name: Name


class DeleteSceneOut(StrictModel):
    name: str
    deleted: bool


@tool("delete_scene", "Delete a scene folder. The measured rpd_meeting_room and '_' templates are refused.",
      DeleteSceneIn, DeleteSceneOut)
def delete_scene(inputs: DeleteSceneIn) -> DeleteSceneOut:
    if inputs.name in PROTECTED_SCENES or writer.is_protected(inputs.name):
        raise ValidationFailed(f"Scene {inputs.name!r} is protected and cannot be deleted", {"scene": inputs.name})
    scene_table_or_404(inputs.name)
    writer.delete_scene_folder(inputs.name)
    return DeleteSceneOut(name=inputs.name, deleted=True)


# ----------------------------------------------------------------------------------------------- table


class SetTableIn(StrictModel):
    scene: Name
    size_m: Vec2 | None = None
    height_m: float | None = None
    position: Vec2 | None = None
    color: Color | None = None

    @model_validator(mode="after")
    def _something(self):
        if self.size_m is None and self.height_m is None and self.position is None and self.color is None:
            raise ValueError("give at least one of size_m, height_m, position, color")
        return self


class SetTableOut(StrictModel):
    scene: str
    table: dict[str, Any]
    arms_moved: list[str] = Field(default_factory=list)


@tool("set_table", "Set the table size, height, centre position or colour of a scene. Arms standing on the "
      "tabletop and objects resting on it follow a height change.", SetTableIn, SetTableOut)
def set_table(inputs: SetTableIn) -> SetTableOut:
    _protected_check(inputs.scene)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    old_height = _table_height(scene)
    table = dict(scene.get("table", {}))
    table.update(inputs.model_dump(exclude={"scene"}, exclude_none=True))
    scene["table"] = table
    moved: list[str] = []
    new_height = _table_height(scene)
    if old_height is not None and new_height is not None and new_height != old_height:
        delta = new_height - old_height
        for arm in scene.get("arms", []):
            pos = arm.get("position")
            if pos and abs(pos[2] - old_height) < 1e-9:
                arm["position"] = [pos[0], pos[1], pos[2] + delta]
                moved.append(str(arm.get("id")))
        for obj in scene.get("objects", []):
            pos = obj.get("position")
            if pos:
                obj["position"] = [pos[0], pos[1], pos[2] + delta]
    _commit(inputs.scene, data, allow_no_arms=not scene.get("arms"))
    return SetTableOut(scene=inputs.scene, table=table, arms_moved=moved)


# ----------------------------------------------------------------------------------------------- cameras


class Intrinsics(StrictModel):
    focal_length: float | None = Field(None, gt=0)
    horizontal_aperture: float | None = Field(None, gt=0)
    vertical_aperture: float | None = Field(None, gt=0)
    width: int | None = Field(None, gt=0, le=8192)
    height: int | None = Field(None, gt=0, le=8192)


class AddCameraIn(StrictModel):
    scene: Name
    key: Name
    position: Vec3
    target: Vec3 | None = Field(None, description="Look-at point. Give this or euler_degrees.")
    euler_degrees: Vec3 | None = None
    intrinsics: Intrinsics = Field(default_factory=Intrinsics)

    @model_validator(mode="after")
    def _pose(self):
        if (self.target is None) == (self.euler_degrees is None):
            raise ValueError("give exactly one of target or euler_degrees")
        return self


class MoveCameraIn(StrictModel):
    scene: Name
    key: Name
    position: Vec3 | None = None
    target: Vec3 | None = None
    euler_degrees: Vec3 | None = None
    intrinsics: Intrinsics | None = None

    @model_validator(mode="after")
    def _pose(self):
        if self.target is not None and self.euler_degrees is not None:
            raise ValueError("give at most one of target or euler_degrees")
        if all(v is None for v in (self.position, self.target, self.euler_degrees, self.intrinsics)):
            raise ValueError("give at least one of position, target, euler_degrees, intrinsics")
        return self


class CameraOut(StrictModel):
    scene: str
    key: str
    camera: dict[str, Any]


@tool("add_camera", "Add a scene camera (key, position, look-at target or euler_degrees, intrinsics).",
      AddCameraIn, CameraOut)
def add_camera(inputs: AddCameraIn) -> CameraOut:
    _protected_check(inputs.scene)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    cameras = scene.setdefault("cameras", {})
    if inputs.key in cameras:
        raise AlreadyExists(f"Camera {inputs.key!r} already exists in scene {inputs.scene!r}; use move_camera",
                            {"scene": inputs.scene, "key": inputs.key})
    camera = {**copy.deepcopy(DEFAULT_ROOM_CAMERA)}
    camera.pop("target")
    camera["position"] = inputs.position
    if inputs.target is not None:
        camera["target"] = inputs.target
    else:
        camera["euler_degrees"] = inputs.euler_degrees
    camera.update(inputs.intrinsics.model_dump(exclude_none=True))
    cameras[inputs.key] = camera
    _commit(inputs.scene, data, allow_no_arms=not scene.get("arms"))
    return CameraOut(scene=inputs.scene, key=inputs.key, camera=camera)


@tool("move_camera", "Change an existing camera's position, target/euler_degrees or intrinsics.", MoveCameraIn,
      CameraOut)
def move_camera(inputs: MoveCameraIn) -> CameraOut:
    _protected_check(inputs.scene)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    camera = scene.get("cameras", {}).get(inputs.key)
    if camera is None:
        raise NotFound(f"Camera {inputs.key!r} not in scene {inputs.scene!r}",
                       {"scene": inputs.scene, "cameras": sorted(scene.get("cameras", {}))})
    if inputs.position is not None:
        camera["position"] = inputs.position
    if inputs.target is not None:
        camera["target"] = inputs.target
        camera.pop("euler_degrees", None)
    if inputs.euler_degrees is not None:
        camera["euler_degrees"] = inputs.euler_degrees
        camera.pop("target", None)
    if inputs.intrinsics is not None:
        camera.update(inputs.intrinsics.model_dump(exclude_none=True))
    _commit(inputs.scene, data, allow_no_arms=not scene.get("arms"))
    return CameraOut(scene=inputs.scene, key=inputs.key, camera=camera)


# ----------------------------------------------------------------------------------------------- arms


class WristCameraIn(StrictModel):
    position: Vec3
    euler_degrees: Vec3
    focal_length: float = Field(gt=0)
    horizontal_aperture: float = Field(gt=0)
    vertical_aperture: float = Field(gt=0)
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)


class PlaceArmIn(StrictModel):
    scene: Name
    id: Name
    type: Name | None = Field(None, description="Arm folder under arms/; default so101 (or the mirrored arm's).")
    position: Vec2or3 | None = Field(None, description="Base origin [x, y] or [x, y, z]; z defaults to the "
                                     "tabletop height. Required unless mirror_of is given.")
    yaw_deg: float | None = Field(None, description="Default: the yaw that makes the arm face +x.")
    mount_correction_m: Vec3 | None = None
    home_joints: dict[str, float] | None = Field(None, description="USD joint name -> radians; default: the arm "
                                                 "type's initial_state.")
    wrist_camera: WristCameraIn | None = None
    mirror_of: Name | None = Field(None, description="Copy another arm's pose mirrored across the table.")

    @model_validator(mode="after")
    def _pose(self):
        if self.mirror_of is None and self.position is None:
            raise ValueError("position is required unless mirror_of is given")
        if self.mirror_of == self.id:
            raise ValueError("mirror_of must name another arm")
        return self


class PlaceArmOut(StrictModel):
    scene: str
    arm: dict[str, Any]
    replaced: bool
    arms: list[str]


def _arm_defaults(arm_type: str) -> tuple[dict[str, float], float]:
    from core.arms.spec import load_arm_spec
    from core.scenes.config import forward_bearing_deg

    try:
        spec, _ = load_arm_spec(arm_type)
    except FileNotFoundError:
        raise NotFound(f"Unknown arm type {arm_type!r}", {"type": arm_type}) from None
    home = dict(spec.get("initial_state", {}).get("joint_positions", {}))
    return home, -forward_bearing_deg(arm_type)


@tool("place_arm", "Place (or move) an arm instance by id: position, yaw, mount correction, home joints, wrist "
      "camera, or mirror_of another arm. Defaults come from arm.toml and scenes/_template.", PlaceArmIn,
      PlaceArmOut)
def place_arm(inputs: PlaceArmIn) -> PlaceArmOut:
    _protected_check(inputs.scene)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    arms: list[dict[str, Any]] = list(scene.get("arms", []))
    source = next((a for a in arms if a.get("id") == inputs.mirror_of), None) if inputs.mirror_of else None
    arm_type = inputs.type or (source.get("type") if source else None) or "so101"
    home, default_yaw = _arm_defaults(arm_type)
    arm: dict[str, Any] = {"id": inputs.id, "type": arm_type}
    if inputs.mirror_of is not None:
        if source is None:
            raise NotFound(f"mirror_of arm {inputs.mirror_of!r} is not in scene {inputs.scene!r}",
                           {"arms": [a.get("id") for a in arms]})
        arm["mirror_of"] = inputs.mirror_of
        if inputs.position is not None:
            arm["position"] = _full_position(inputs.position, scene)
        if inputs.yaw_deg is not None:
            arm["yaw_deg"] = inputs.yaw_deg
    else:
        arm["position"] = _full_position(inputs.position or [0.0, 0.0], scene)
        arm["yaw_deg"] = inputs.yaw_deg if inputs.yaw_deg is not None else default_yaw
        arm["table_normal"] = [0.0, 0.0, 1.0]
        arm["table_z_m"] = 0.0
        arm["mount_correction_m"] = inputs.mount_correction_m or [0.0, 0.0, 0.0]
        arm["home_joints"] = inputs.home_joints if inputs.home_joints is not None else home
        arm["wrist_camera"] = (inputs.wrist_camera.model_dump() if inputs.wrist_camera is not None
                               else _default_wrist_camera())
    if inputs.mirror_of is not None:
        if inputs.mount_correction_m is not None:
            arm["mount_correction_m"] = inputs.mount_correction_m
        if inputs.home_joints is not None:
            arm["home_joints"] = inputs.home_joints
        if inputs.wrist_camera is not None:
            arm["wrist_camera"] = inputs.wrist_camera.model_dump()
    replaced = any(a.get("id") == inputs.id for a in arms)
    arms = [arm if a.get("id") == inputs.id else a for a in arms]
    if not replaced:
        arms.append(arm)
    scene["arms"] = arms
    _commit(inputs.scene, data)
    config = writer.load_scene_at(writer.scene_folder(inputs.scene))
    placed = config.arm(inputs.id)
    result = {"id": placed.id, "type": placed.type, "position": list(placed.position), "yaw_deg": placed.yaw_deg,
              "mount_correction_m": list(placed.mount_correction_m), "home_joints": dict(placed.home_joints),
              "wrist_camera": dict(placed.wrist_camera)}
    return PlaceArmOut(scene=inputs.scene, arm=result, replaced=replaced, arms=[a.id for a in config.arms])


def _full_position(position: list[float], scene: dict[str, Any]) -> list[float]:
    if len(position) == 3:
        return list(position)
    height = _table_height(scene)
    if height is None:
        raise ValidationFailed("position needs z: the scene has no table height_m to default it from")
    return [position[0], position[1], height]


class RemoveArmIn(StrictModel):
    scene: Name
    id: Name


@tool("remove_arm", "Remove an arm instance from a scene (refused while another arm mirrors it).", RemoveArmIn,
      SceneOut)
def remove_arm(inputs: RemoveArmIn) -> SceneOut:
    _protected_check(inputs.scene)
    data = scene_table_or_404(inputs.scene)
    scene = _scene(data)
    arms = list(scene.get("arms", []))
    if not any(a.get("id") == inputs.id for a in arms):
        raise NotFound(f"Arm {inputs.id!r} is not in scene {inputs.scene!r}",
                       {"arms": [a.get("id") for a in arms]})
    scene["arms"] = [a for a in arms if a.get("id") != inputs.id]
    _commit(inputs.scene, data, allow_no_arms=True)
    return SceneOut(name=inputs.scene, path=str(writer.scene_folder(inputs.scene) / "scene.toml"),
                    arms=[a["id"] for a in scene["arms"]])
