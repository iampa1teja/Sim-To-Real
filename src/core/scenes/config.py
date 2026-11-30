"""Scene configuration dataclasses and validation (pure Python, no Isaac imports).

``scenes/<scene>/scene.toml`` is the single source for a scene (v5 R-4). A scene declares a list of arm
instances (R-5). ``build_scene_config`` turns the parsed ``[scene]`` table into a ``SceneConfig`` and raises
``core.generate.errors.ConfigError`` naming the offending key.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.generate.errors import ConfigError

DEFAULT_ENV_CFG = "sim.envs.scene_env_cfg:SceneEnvCfg"
SCENE_KINDS = ("scanned_room", "empty_table")
ARM_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*\Z")

# Keys of one [[scene.arms]] table that map to ArmInstance fields; every other key goes to ``extra``.
_ARM_FIELD_KEYS = ("id", "type", "position", "yaw_deg", "table_normal", "mount_correction_m", "table_z_m",
                   "home_joints", "wrist_camera", "joint_mapping", "runtime_joint_limits")
# Keys of [scene] that map to SceneConfig fields; every other key goes to ``extra``.
_SCENE_FIELD_KEYS = ("name", "kind", "description", "env_cfg", "room_usd", "room_usd_runtime", "table", "arms",
                     "cameras", "viewer", "lighting", "appearance", "object_materials", "objects")


@dataclass(frozen=True)
class ArmInstance:
    """One arm placed in a scene. ``prefix`` is "" for a one-arm scene, else ``"<id>_"``."""

    id: str
    type: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    table_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    mount_correction_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    table_z_m: float | None = None
    home_joints: Mapping[str, float] = field(default_factory=dict)
    wrist_camera: Mapping[str, Any] = field(default_factory=dict)
    joint_mapping: Mapping[str, Any] = field(default_factory=dict)
    runtime_joint_limits: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)
    prefix: str = ""


@dataclass(frozen=True)
class SceneConfig:
    """Everything a scene declares. Built by ``core.scenes.loader.load_scene``."""

    name: str
    kind: str
    description: str
    env_cfg: str
    room_usd: str | None
    room_usd_runtime: str | None
    table: Mapping[str, Any]
    arms: tuple[ArmInstance, ...]
    cameras: Mapping[str, Mapping[str, Any]]
    viewer: Mapping[str, Any]
    lighting: Mapping[str, Any]
    appearance: Mapping[str, Any]
    object_materials: Mapping[str, Any]
    objects: tuple[Mapping[str, Any], ...]
    extra: Mapping[str, Any]
    scene_dir: Path

    @property
    def room_usd_path(self) -> Path | None:
        """Absolute path of the scanned room USD, or None when the scene has none."""
        return self.scene_dir / self.room_usd if self.room_usd else None

    @property
    def room_usd_runtime_path(self) -> Path | None:
        """Absolute path of the wrapper the env spawns (falls back to the room USD itself)."""
        relative = self.room_usd_runtime or self.room_usd
        return self.scene_dir / relative if relative else None

    @property
    def room_camera(self) -> Mapping[str, Any]:
        """The ``room`` camera table (empty when the scene has none)."""
        return self.cameras.get("room", {})

    def arm(self, arm_id: str) -> ArmInstance:
        for arm in self.arms:
            if arm.id == arm_id:
                return arm
        raise KeyError(f"scene '{self.name}' has no arm '{arm_id}'; arms: {[a.id for a in self.arms]}")


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def vector3(value: Any, key: str) -> tuple[float, float, float]:
    """Validate ``value`` as 3 finite numbers; the message names ``key``."""
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or not all(_is_number(item) for item in value)):
        raise ConfigError(f"{key} must be 3 finite numbers, got {value!r}")
    return tuple(float(item) for item in value)


def _finite(value: Any, key: str) -> float:
    if not _is_number(value):
        raise ConfigError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def _table(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key} must be a table, got {type(value).__name__}")
    return copy.deepcopy(dict(value))


def forward_bearing_deg(arm_type: str) -> float:
    """Forward direction of an arm type in its base frame: the centre of ``[arm.workspace].bearing_deg``.

    0 when the arm declares no workspace (or its folder cannot be read).
    """
    from core.arms.spec import load_arm_spec

    try:
        bearing = load_arm_spec(arm_type)[0].get("workspace", {}).get("bearing_deg")
    except (OSError, KeyError, ValueError):
        return 0.0
    if not isinstance(bearing, (list, tuple)) or len(bearing) != 2 or not all(_is_number(v) for v in bearing):
        return 0.0
    return (float(bearing[0]) + float(bearing[1])) / 2.0


def mirror_yaw_deg(yaw_deg: float, forward_deg: float) -> float:
    """Yaw of the arm mirrored across the table's x-z plane: ``-yaw - 2 * forward``, in (-180, 180]."""
    value = (-yaw_deg - 2.0 * forward_deg + 180.0) % 360.0 - 180.0
    return 180.0 if value == -180.0 else value + 0.0


def _resolve_mirror(index: int, raw_arms: list[dict[str, Any]], centre_y: float, seen: tuple[int, ...] = ()
                    ) -> dict[str, Any]:
    """The arm table at ``index`` with ``mirror_of`` applied (explicit keys on the mirrored arm win)."""
    table = dict(raw_arms[index])
    source_id = table.pop("mirror_of", None)
    if source_id is None:
        return table
    if not isinstance(source_id, str):
        raise ConfigError(f"scene.arms[{index}].mirror_of must be an arm id string, got {source_id!r}")
    matches = [i for i, arm in enumerate(raw_arms) if arm.get("id") == source_id]
    if not matches or matches[0] == index:
        raise ConfigError(f"scene.arms[{index}].mirror_of '{source_id}' is not the id of another arm")
    if matches[0] in seen or index in seen:
        raise ConfigError(f"scene.arms[{index}].mirror_of '{source_id}' forms a cycle")
    base = _resolve_mirror(matches[0], raw_arms, centre_y, (*seen, index))
    mirrored = copy.deepcopy(base)
    if "position" in base:
        x, y, z = vector3(base["position"], f"scene.arms[{matches[0]}].position")
        mirrored["position"] = [x, 2.0 * centre_y - y, z]
    yaw = _finite(base.get("yaw_deg", 0.0), f"scene.arms[{matches[0]}].yaw_deg")
    arm_type = base.get("type")
    forward = forward_bearing_deg(arm_type) if isinstance(arm_type, str) else 0.0
    mirrored["yaw_deg"] = mirror_yaw_deg(yaw, forward)
    if "table_normal" in base:
        nx, ny, nz = vector3(base["table_normal"], f"scene.arms[{matches[0]}].table_normal")
        mirrored["table_normal"] = [nx, -ny if ny else 0.0, nz]
    mirrored.update(table)
    return mirrored


def _parse_arm(index: int, table: Mapping[str, Any], prefix: str, *, check_type: bool) -> ArmInstance:
    where = f"scene.arms[{index}]"
    arm_id = table.get("id")
    if not isinstance(arm_id, str) or not ARM_ID_PATTERN.match(arm_id):
        raise ConfigError(f"{where}.id must match [a-z][a-z0-9_]*, got {arm_id!r}")
    arm_type = table.get("type")
    if not isinstance(arm_type, str) or not arm_type:
        raise ConfigError(f"{where}.type must be an arm folder name, got {arm_type!r}")
    if check_type:
        from core.arms.spec import arms_dir
        if not (arms_dir() / arm_type).is_dir():
            raise ConfigError(f"{where}.type '{arm_type}' has no folder under {arms_dir()}")
    if "position" not in table:
        raise ConfigError(f"{where}.position is required (base link origin, 3 floats)")
    table_z = table.get("table_z_m")
    return ArmInstance(
        id=arm_id, type=arm_type,
        position=vector3(table["position"], f"{where}.position"),
        yaw_deg=_finite(table.get("yaw_deg", 0.0), f"{where}.yaw_deg"),
        table_normal=vector3(table.get("table_normal", (0.0, 0.0, 1.0)), f"{where}.table_normal"),
        mount_correction_m=vector3(table.get("mount_correction_m", (0.0, 0.0, 0.0)),
                                   f"{where}.mount_correction_m"),
        table_z_m=None if table_z is None else _finite(table_z, f"{where}.table_z_m"),
        home_joints={name: _finite(value, f"{where}.home_joints.{name}")
                     for name, value in _table(table.get("home_joints", {}), f"{where}.home_joints").items()},
        wrist_camera=_table(table.get("wrist_camera", {}), f"{where}.wrist_camera"),
        joint_mapping=_table(table.get("joint_mapping", {}), f"{where}.joint_mapping"),
        runtime_joint_limits=_table(table.get("runtime_joint_limits", {}), f"{where}.runtime_joint_limits"),
        extra={key: copy.deepcopy(value) for key, value in table.items() if key not in _ARM_FIELD_KEYS},
        prefix=prefix,
    )


def build_scene_config(scene: Mapping[str, Any], scene_dir: Path, *, name: str | None = None,
                       strict: bool = True) -> SceneConfig:
    """Validate a ``[scene]`` table whose ``arms`` list is already declared (or built from legacy JSON).

    ``strict`` is False for scenes converted from the legacy setup JSON: the arm folder, ``kind`` and
    ``room_usd`` requirements are then not enforced (the old scenes never declared them).
    """
    scene = dict(scene)
    raw_arms = scene.get("arms")
    if not isinstance(raw_arms, list) or not raw_arms or not all(isinstance(a, Mapping) for a in raw_arms):
        raise ConfigError("scene.arms must be a non-empty list of [[scene.arms]] tables")
    table = _table(scene.get("table", {}), "scene.table")
    centre_y = 0.0
    if "position" in table:
        position = table["position"]
        if (not isinstance(position, (list, tuple)) or len(position) < 2
                or not all(_is_number(v) for v in position[:2])):
            raise ConfigError(f"scene.table.position must be [x, y], got {position!r}")
        centre_y = float(position[1])
    raw_arms = [dict(arm) for arm in raw_arms]
    resolved = [_resolve_mirror(i, raw_arms, centre_y) for i in range(len(raw_arms))]
    ids = [arm.get("id") for arm in resolved]
    for i, arm_id in enumerate(ids):
        if arm_id in ids[:i]:
            raise ConfigError(f"scene.arms[{i}].id '{arm_id}' is not unique")
    multiple = len(resolved) > 1
    arms = tuple(_parse_arm(i, arm, f"{arm['id']}_" if multiple else "", check_type=strict)
                 for i, arm in enumerate(resolved))

    scene_name = str(scene.get("name") or name or Path(scene_dir).name)
    room_usd = scene.get("room_usd")
    kind = scene.get("kind") or ("scanned_room" if room_usd or not strict else "empty_table")
    if kind not in SCENE_KINDS:
        raise ConfigError(f"scene.kind must be one of {list(SCENE_KINDS)}, got {kind!r}")
    if strict and kind == "scanned_room" and not room_usd:
        raise ConfigError("scene.room_usd is required when scene.kind = \"scanned_room\"")
    if strict and kind == "empty_table" and not table:
        raise ConfigError("[scene.table] is required when scene.kind = \"empty_table\"")
    for key in ("room_usd", "room_usd_runtime"):
        if scene.get(key) is not None and not isinstance(scene[key], str):
            raise ConfigError(f"scene.{key} must be a path string, got {scene[key]!r}")
    cameras = _table(scene.get("cameras", {}), "scene.cameras")
    for cam_name, cam in cameras.items():
        if not isinstance(cam, Mapping):
            raise ConfigError(f"scene.cameras.{cam_name} must be a table")
    objects = scene.get("objects", [])
    if not isinstance(objects, list) or not all(isinstance(o, Mapping) for o in objects):
        raise ConfigError("scene.objects must be a list of [[scene.objects]] tables")
    return SceneConfig(
        name=scene_name, kind=kind, description=str(scene.get("description", "")),
        env_cfg=scene.get("env_cfg") or DEFAULT_ENV_CFG,
        room_usd=room_usd, room_usd_runtime=scene.get("room_usd_runtime"),
        table=table, arms=arms, cameras=cameras,
        viewer=_table(scene.get("viewer", {}), "scene.viewer"),
        lighting=_table(scene.get("lighting", {}), "scene.lighting"),
        appearance=_table(scene.get("appearance", {}), "scene.appearance"),
        object_materials=_table(scene.get("object_materials", {}), "scene.object_materials"),
        objects=tuple(copy.deepcopy(dict(o)) for o in objects),
        extra={key: copy.deepcopy(value) for key, value in scene.items() if key not in _SCENE_FIELD_KEYS},
        scene_dir=Path(scene_dir),
    )
