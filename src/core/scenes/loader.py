"""Read scenes/<name>/scene.toml into a ``SceneConfig`` (no Isaac / pxr imports).

scene.toml is the single source for a scene (v5 R-4). The legacy path still reads a scene whose scene.toml
has no ``[[scene.arms]]`` (or a folder without scene.toml) from its setup JSON and converts it to a one-arm
``SceneConfig``; ``legacy_setup`` is the inverse, so ``load_setup`` keeps returning the old dict shape.
"""

from __future__ import annotations

import copy
import json
import os
import tomllib
from pathlib import Path
from typing import Any

from core.generate.errors import ConfigError
from core.paths import repo_dir
from core.scenes.config import ArmInstance, SceneConfig, build_scene_config

# Selected scene; set S2R_SCENE before importing sim/core modules to change it.
SCENE_NAME = os.environ.get("S2R_SCENE", "rpd_meeting_room")

DEFAULT_LEGACY_SETUP = "real_setup.json"
LEGACY_ARM_ID = "main"
# Keys of the legacy room-camera table that only exist in the new schema (not part of the old JSON shape).
_ROOM_CAMERA_NEW_KEYS = ("table_long_axis",)
_ROBOT_KEYS = ("position", "mount_translation_correction_m", "yaw_degrees", "table_normal", "joint_positions")
_KNOWN_SETUP_KEYS = ("description", "robot", "realsense", "wrist", "viewer", "appearance", "lighting",
                     "object_materials", "sim_joint_mapping", "sim_joint_mapping_source",
                     "runtime_joint_limits", "runtime_joint_limits_source")


def scene_dir(name: str | None = None) -> Path:
    """scenes/<name>/, or $S2R_SCENE_DIR when set (it then wins over ``name``)."""
    configured = os.environ.get("S2R_SCENE_DIR")
    return Path(configured) if configured else repo_dir("scenes") / (name or SCENE_NAME)


def available_scenes(root: str | os.PathLike | None = None) -> list[str]:
    """Scene folder names that contain a scene.toml; folders starting with "_" are templates and skipped."""
    base = Path(root) if root is not None else repo_dir("scenes")
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "scene.toml").is_file())


def load_scene_spec(name: str | None = None) -> dict[str, Any]:
    """The raw [scene] table of scene.toml; an empty dict when the scene has no scene.toml."""
    path = scene_dir(name) / "scene.toml"
    if not path.is_file():
        return {}
    with open(path, "rb") as handle:
        return tomllib.load(handle).get("scene", {})


def _generation_table_height(scene, arm, fallback=None):
    """Tabletop height in the base frame of the first ``arm`` (arm type) of ``scene``, else ``fallback``."""
    config = load_scene(scene)
    for instance in config.arms:
        if instance.type == arm and instance.table_z_m is not None:
            return instance.table_z_m
    legacy = config.extra.get("generation_table_z_m", {})
    return legacy.get(arm, fallback) if isinstance(legacy, dict) else fallback


def _uses_arm_list(spec: dict[str, Any]) -> bool:
    return bool(spec.get("arms"))


def setup_path(name: str | None = None) -> Path:
    """The file that defines the scene: scene.toml, or the legacy setup JSON when it has no [[scene.arms]]."""
    spec = load_scene_spec(name)
    if _uses_arm_list(spec):
        return scene_dir(name) / "scene.toml"
    return scene_dir(name) / spec.get("setup", DEFAULT_LEGACY_SETUP)


def load_scene(name: str | None = None) -> SceneConfig:
    """Parse and validate scenes/<name>/scene.toml (legacy JSON scenes become one arm "main")."""
    directory = scene_dir(name)
    spec = load_scene_spec(name)
    if _uses_arm_list(spec):
        config = build_scene_config(spec, directory, name=name or directory.name)
        _check_home_joints(config)
        return config
    return _legacy_scene(name, directory, spec)


def _check_home_joints(config: SceneConfig) -> None:
    from core.arms.spec import load_arm_spec

    for index, arm in enumerate(config.arms):
        if not arm.home_joints:
            continue
        names = set(load_arm_spec(arm.type)[0]["joints"]["names"])
        for joint in arm.home_joints:
            if joint not in names:
                raise ConfigError(f"scene.arms[{index}].home_joints.{joint} is not a joint of arm type "
                                  f"'{arm.type}' (joints: {sorted(names)})")


def _legacy_scene(name: str | None, directory: Path, spec: dict[str, Any]) -> SceneConfig:
    path = directory / spec.get("setup", DEFAULT_LEGACY_SETUP)
    setup = json.loads(path.read_text()) if path.is_file() else {}
    arm_type = os.environ.get("S2R_ARM", "so101")
    robot = dict(setup.get("robot", {}))
    gen_heights = spec.get("generation_table_z_m", {})
    arm: dict[str, Any] = {
        "id": LEGACY_ARM_ID, "type": arm_type,
        "position": robot.get("position", [0.0, 0.0, 0.0]),
        "yaw_deg": robot.get("yaw_degrees", 0.0),
        "table_normal": robot.get("table_normal", [0.0, 0.0, 1.0]),
        "mount_correction_m": robot.get("mount_translation_correction_m", [0.0, 0.0, 0.0]),
        "home_joints": robot.get("joint_positions", {}),
        "wrist_camera": setup.get("wrist", {}),
        "joint_mapping": setup.get("sim_joint_mapping", {}),
        "runtime_joint_limits": setup.get("runtime_joint_limits", {}),
        "legacy_robot_keys": [key for key in _ROBOT_KEYS if key in robot],
    }
    if isinstance(gen_heights, dict) and arm_type in gen_heights:
        arm["table_z_m"] = gen_heights[arm_type]
    for key, field in (("mount_translation_source", "mount_translation_source"),
                       ("sim_joint_mapping_source", "joint_mapping_source"),
                       ("runtime_joint_limits_source", "runtime_joint_limits_source")):
        value = robot.get(key) if key == "mount_translation_source" else setup.get(key)
        if value is not None:
            arm[field] = value
    robot_extra = {k: v for k, v in robot.items() if k not in _ROBOT_KEYS and k != "mount_translation_source"}
    if robot_extra:
        arm["legacy_robot_extra"] = robot_extra
    scene = dict(spec)
    scene["arms"] = [arm]
    scene["cameras"] = {"room": setup["realsense"]} if "realsense" in setup else {}
    for key in ("viewer", "lighting", "appearance", "object_materials"):
        if key in setup:
            scene[key] = setup[key]
    if "description" in setup:
        scene["setup_description"] = setup["description"]
    leftover = {k: v for k, v in setup.items() if k not in _KNOWN_SETUP_KEYS}
    if leftover:
        scene["legacy_setup_extra"] = leftover
    scene["legacy_setup_keys"] = list(setup)
    scene.setdefault("name", name or directory.name)
    return build_scene_config(scene, directory, name=name or directory.name, strict=False)


def _drop_new_keys(camera: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in camera.items() if k not in _ROOM_CAMERA_NEW_KEYS}


def legacy_setup(config: SceneConfig) -> dict[str, Any]:
    """The old real_setup.json-shaped dict of a one-arm scene (null-valued keys never exist in scene.toml)."""
    if len(config.arms) != 1:
        raise ConfigError(f"scene '{config.name}' has {len(config.arms)} arms; use load_scene")
    arm: ArmInstance = config.arms[0]
    present = config.extra.get("legacy_setup_keys")

    def wanted(key: str, value: Any) -> bool:
        return key in present if present is not None else bool(value)

    out: dict[str, Any] = {}
    if wanted("description", config.extra.get("setup_description")):
        out["description"] = config.extra.get("setup_description", "")
    robot_keys = arm.extra.get("legacy_robot_keys", _ROBOT_KEYS)
    if present is None or "robot" in present:
        values = {
            "position": list(arm.position), "mount_translation_correction_m": list(arm.mount_correction_m),
            "yaw_degrees": arm.yaw_deg, "table_normal": list(arm.table_normal),
            "joint_positions": dict(arm.home_joints),
        }
        robot = {key: values[key] for key in _ROBOT_KEYS if key in robot_keys}
        if "mount_translation_source" in arm.extra:
            robot["mount_translation_source"] = arm.extra["mount_translation_source"]
        robot.update(arm.extra.get("legacy_robot_extra", {}))
        out["robot"] = robot
    if wanted("realsense", config.cameras.get("room")):
        out["realsense"] = _drop_new_keys(dict(config.cameras.get("room", {})))
    if wanted("wrist", arm.wrist_camera):
        out["wrist"] = dict(arm.wrist_camera)
    for key, value in (("viewer", config.viewer), ("appearance", config.appearance),
                       ("lighting", config.lighting), ("object_materials", config.object_materials),
                       ("sim_joint_mapping", arm.joint_mapping),
                       ("sim_joint_mapping_source", arm.extra.get("joint_mapping_source")),
                       ("runtime_joint_limits", arm.runtime_joint_limits),
                       ("runtime_joint_limits_source", arm.extra.get("runtime_joint_limits_source"))):
        if wanted(key, value):
            out[key] = dict(value) if value is not None else {}
    out.update(config.extra.get("legacy_setup_extra", {}))
    return copy.deepcopy(out)


def load_setup(name: str | None = None) -> dict[str, Any]:
    """Old-shape measured setup (robot pose, cameras, lighting, joint mapping and limits) of a one-arm scene."""
    return legacy_setup(load_scene(name))
