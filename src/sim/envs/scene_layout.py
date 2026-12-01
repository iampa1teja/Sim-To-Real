"""Entity, prim, term and signal names of a scene's arms and cameras (no Isaac / pxr imports).

V5 section 3a "Names": a one-arm scene (arm id ``main``, prefix "") keeps every v4 name; with N > 1 arms
every per-arm name gets the prefix ``<id>_``. ``build_layout`` derives all names from a ``SceneConfig`` and
the arm types' ``arm.toml`` (link names), so the env config, the mdp terms and the generation code agree on
them without string-building of their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.arms.spec import load_arm_spec
from core.scenes import SceneConfig

ENV_NS = "{ENV_REGEX_NS}"
# v4 names of the scanned room's camera, kept for rpd_meeting_room (its scene.toml key is "room").
LEGACY_ROOM_CAMERA = "realsense_rgb"
LEGACY_ROOM_PRIM = "realsense_camera_rgb"
LEGACY_ROOM_DEPTH_ENTITY = "realsense_depth"
LEGACY_ROOM_DEPTH_PRIM = "realsense_camera_depth"
WRIST_CAMERA = "wrist_cam"
RGB_DATA_TYPES = ("rgb", "instance_id_segmentation_fast")
WRIST_DATA_TYPES = ("rgb", "depth", "instance_id_segmentation_fast")


@dataclass(frozen=True)
class CameraLayout:
    """One camera: ``name`` is the dataset/camera name, ``entity`` the scene sensor (``camera_<name>``)."""

    key: str
    name: str
    entity: str
    prim_path: str
    data_types: tuple[str, ...]
    table: Any
    owner: str | None = None
    depth_entity: str | None = None
    depth_prim_path: str | None = None

    @property
    def is_wrist(self) -> bool:
        return self.owner is not None


@dataclass(frozen=True)
class ArmLayout:
    """Every name belonging to one arm instance."""

    id: str
    type: str
    prefix: str
    index: int
    instance: Any
    entity: str
    prim_name: str
    prim_path: str
    base_link: str
    ee_link: str
    moving_jaw_link: str
    joint_names: tuple[str, ...]
    action_term: str
    obs_joint_pos: str
    obs_joint_pos_rel: str
    obs_ee_frame_state: str
    wrist_camera: str
    wrist_entity: str
    wrist_prim_path: str
    contact_grasp: str
    contact_fixed: str
    holding_signal: str
    grasped_signal: str
    contact_arms: str = "contact_arms"

    @property
    def body_paths_expr(self) -> str:
        """Regex over every link body of this arm (Newton full-matches body labels against it)."""
        return self.prim_path + "/.*"

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)

    @property
    def prefixed_joint_names(self) -> tuple[str, ...]:
        return tuple(self.prefix + name for name in self.joint_names)

    def event_name(self, base: str) -> str:
        """Per-arm event term name: ``base`` for a one-arm scene, ``<id>_<base>`` otherwise."""
        return self.prefix + base

    def contact_name(self, side: str, asset: str) -> str:
        """Per-object jaw sensor (``side`` is "fixed" or "moving"): ``contact_<side>_<asset>`` with the prefix."""
        return f"{self.prefix}contact_{side}_{asset}"

    def task_contact_name(self, name: str) -> str:
        """Sensor of a ``[task.contact_sensors.<name>]`` entry on this arm."""
        return f"{self.prefix}contact_{name}"

    def robot_path_for(self, env_root: str) -> str:
        """Concrete prim path of this arm under an env root such as ``/World/envs/env_0``."""
        return self.prim_path.replace(ENV_NS, env_root)


@dataclass(frozen=True)
class SceneLayout:
    scene: str
    kind: str
    arms: tuple[ArmLayout, ...]
    cameras: tuple[CameraLayout, ...]

    @property
    def multi(self) -> bool:
        return len(self.arms) > 1

    @property
    def primary(self) -> ArmLayout:
        """The first arm: its base link frame is the scene frame."""
        return self.arms[0]

    @property
    def scene_frame_entity(self) -> str:
        return self.primary.entity

    @property
    def action_dim(self) -> int:
        return sum(arm.joint_count for arm in self.arms)

    @property
    def action_terms(self) -> tuple[str, ...]:
        return tuple(arm.action_term for arm in self.arms)

    @property
    def camera_entities(self) -> tuple[str, ...]:
        return tuple(camera.entity for camera in self.cameras)

    @property
    def room_camera(self) -> CameraLayout | None:
        return next((c for c in self.cameras if not c.is_wrist), None)

    @property
    def signal_names(self) -> tuple[str, ...]:
        """Per-arm held and grasped signals, in arm order."""
        return tuple(name for arm in self.arms for name in (arm.holding_signal, arm.grasped_signal))

    def arm(self, arm_id: str) -> ArmLayout:
        for arm in self.arms:
            if arm.id == arm_id:
                return arm
        raise KeyError(f"scene '{self.scene}' has no arm '{arm_id}'; arms: {[a.id for a in self.arms]}")

    def arm_for_entity(self, entity: str) -> ArmLayout:
        for arm in self.arms:
            if arm.entity == entity:
                return arm
        raise KeyError(f"no arm with entity '{entity}'; entities: {[a.entity for a in self.arms]}")

    def camera_for_entity(self, entity: str) -> CameraLayout:
        for camera in self.cameras:
            if entity in (camera.entity, camera.depth_entity):
                return camera
        raise KeyError(f"no camera with entity '{entity}'; entities: {list(self.camera_entities)}")


def _arm_layout(index: int, instance, multi: bool) -> ArmLayout:
    links = load_arm_spec(instance.type)[0]["links"]
    joints = tuple(load_arm_spec(instance.type)[0]["joints"]["names"])
    prefix = instance.prefix if multi else ""
    prim_name = f"{instance.id}_Robot" if multi else "Robot"
    prim_path = f"{ENV_NS}/{prim_name}"
    wrist = f"{prefix}{WRIST_CAMERA}"
    return ArmLayout(
        id=instance.id, type=instance.type, prefix=prefix, index=index, instance=instance,
        entity=f"{prefix}robot" if multi else "robot",
        prim_name=prim_name, prim_path=prim_path,
        base_link=links["base"], ee_link=links["ee"], moving_jaw_link=links["moving_jaw"],
        joint_names=joints,
        action_term=f"{prefix}joint_positions",
        obs_joint_pos=f"{prefix}joint_pos_obs",
        obs_joint_pos_rel=f"{prefix}joint_pos_rel",
        obs_ee_frame_state=f"{prefix}ee_frame_state",
        wrist_camera=wrist, wrist_entity=f"camera_{wrist}",
        wrist_prim_path=f"{prim_path}/{links['ee']}/{WRIST_CAMERA}",
        contact_grasp=f"{prefix}contact_grasp", contact_fixed=f"{prefix}contact_fixed",
        holding_signal=f"holding@{instance.id}", grasped_signal=f"grasped@{instance.id}",
        contact_arms=f"{prefix}contact_arms",
    )


def _scene_camera(key: str, table, kind: str) -> CameraLayout:
    explicit = table.get("entity")
    if explicit is not None:
        name = str(explicit)
    elif key == "room" and kind == "scanned_room":
        name = LEGACY_ROOM_CAMERA
    else:
        name = key
    if name == LEGACY_ROOM_CAMERA:
        prim, depth_prim, depth_entity = LEGACY_ROOM_PRIM, LEGACY_ROOM_DEPTH_PRIM, LEGACY_ROOM_DEPTH_ENTITY
    else:
        stem = name[:-4] if name.endswith("_rgb") else name
        prim, depth_prim, depth_entity = f"{name}_camera", f"{stem}_camera_depth", f"{stem}_depth"
    return CameraLayout(
        key=key, name=name, entity=f"camera_{name}", prim_path=f"{ENV_NS}/{prim}",
        data_types=RGB_DATA_TYPES, table=table,
        depth_entity=depth_entity, depth_prim_path=f"{ENV_NS}/{depth_prim}",
    )


def build_layout(scene: SceneConfig) -> SceneLayout:
    """All names of ``scene`` (see the module docstring)."""
    multi = len(scene.arms) > 1
    arms = tuple(_arm_layout(i, arm, multi) for i, arm in enumerate(scene.arms))
    cameras = [_scene_camera(key, table, scene.kind) for key, table in scene.cameras.items()]
    for arm in arms:
        cameras.append(CameraLayout(
            key=WRIST_CAMERA, name=arm.wrist_camera, entity=arm.wrist_entity, prim_path=arm.wrist_prim_path,
            data_types=WRIST_DATA_TYPES, table=arm.instance.wrist_camera, owner=arm.id,
        ))
    return SceneLayout(scene=scene.name, kind=scene.kind, arms=arms, cameras=tuple(cameras))
