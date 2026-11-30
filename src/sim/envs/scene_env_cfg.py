"""Any scene from ``scenes/$S2R_SCENE/scene.toml``: scanned room or empty table, one or more arms.

Names (entities, prims, terms) come from ``sim.envs.scene_layout``; a one-arm scene gets exactly the v4 names.
The scene data comes from ``scenes/$S2R_SCENE`` through ``sim.scene.real_setup``.

Isaac Lab 3.0 changes from v1's my_room_env_cfg:
- ``self.sim.render.*`` no longer exists. The RTX quality settings moved to each camera's
  ``renderer_cfg`` (``IsaacRtxRendererCfg.global_settings``). They are process-global, so every camera carries the same values.
- Cameras request the Isaac RTX renderer explicitly. Under Newton the default renderer can be the
  Newton warp renderer, which ignores the OpenCV lens model and the room's materials.
- ``mdp.image`` was replaced by the ``image_rgb`` class; RGB uses ``image_rgb_raw`` (no normalisation, plus the fitted colour response).
- Offsets are XYZW quaternions.
"""
import dataclasses
import os

from pxr import Gf, Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.spawners.sensors import spawn_camera
from isaaclab.utils import configclass
from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg

from sim.envs.base_env_cfg import BaseEnvCfg, BaseEventsCfg, BaseObservationsCfg, BaseSceneCfg
from sim.envs.mdp import (
    JointPositionActionCfg, apply_runtime_joint_limits, ee_frame_state, image_raw, image_rgb_raw, joint_pos,
    joint_pos_rel, randomize_robot_color, reset_joints_by_offset,
)
from sim.envs.scene_layout import ENV_NS, build_layout
from sim.scene.arm import load_arm_cfg
from sim.scene.calibrated_camera import CalibratedPinholeCameraCfg, CalibratedTiledCamera, apply_opencv_intrinsics
from sim.scene.calibrated_viewport_cfg import CalibratedKitVisualizerCfg
from sim.scene.contact_materials import CONTACT_FRICTION, bind_contact_material, contact_material, contact_properties
from sim.scene.real_setup import (
    DEFAULT_SETUP_USDZ, ROOM_USD_RUNTIME, SCENE, SETUP, apply_robot_appearance, apply_room_appearance,
    apply_room_lighting, camera_rotation, quaternion_tuple, robot_rotation,
)

LAYOUT = build_layout(SCENE)
# Share the fitted plastic color with the packaged preview robot.
ROOM_ARM_COLOR = tuple(SETUP.get("appearance", {}).get("robot_beige", (0.96, 0.96, 0.86)))
FITTED_LOOK_KEYS = ("robot_beige", "motor_charcoal", "robot_plastic_roughness", "motor_roughness",
                    "wrist_mount_yellow", "wrist_mount_roughness")
DEFAULT_AMBIENT = 0.4
TABLE_THICKNESS_M = 0.04


def _rtx_renderer() -> IsaacRtxRendererCfg:
    """v1's MyRoom render settings, now carried by the camera's RTX renderer config."""
    return IsaacRtxRendererCfg(
        class_type="sim.scene.calibrated_renderer:CalibratedRtxRenderer",
        global_settings=IsaacRtxRendererGlobalSettingsCfg(
            antialiasing_mode="DLAA",
            enable_ambient_occlusion=True,
            enable_global_illumination=True,
            enable_dlssg=False,
            ambient_light_intensity=SETUP.get("appearance", {}).get("ambient_intensity", DEFAULT_AMBIENT),
            carb_settings={"/rtx/post/histogram/enabled": False},
        ),
    )


def _euler_xyz_degrees_to_xyzw(angles) -> tuple[float, float, float, float]:
    """Extrinsic XYZ degrees -> XYZW, composed the same way as real_setup.camera_rotation."""
    x, y, z = angles
    rotation = (Gf.Rotation(Gf.Vec3d(1, 0, 0), x)
                * Gf.Rotation(Gf.Vec3d(0, 1, 0), y)
                * Gf.Rotation(Gf.Vec3d(0, 0, 1), z))
    return quaternion_tuple(rotation)


def _resolve_room_usd_path() -> str:
    """Use the scene's photo-matched room unless ROOM_USD_PATH overrides it."""
    override = os.environ.get("ROOM_USD_PATH")
    return os.path.abspath(os.path.expanduser(override)) if override else DEFAULT_SETUP_USDZ


def _spawn_room_without_embedded_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Keep the room; Isaac Lab owns the controlled robot and the cameras."""
    if cfg.usd_path == DEFAULT_SETUP_USDZ:
        # Filter at composition time; removing the embedded articulation after
        # spawning can invalidate Isaac Lab's already registered robot callbacks.
        runtime_cfg = cfg.replace(usd_path=ROOM_USD_RUNTIME)
        room = spawn_from_usd(prim_path, runtime_cfg, translation=translation, orientation=orientation, **kwargs)
    else:
        room = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
        for prim in reversed(list(Usd.PrimRange(room))):
            if prim.GetName() == "Robot" or prim.IsA(UsdGeom.Camera):
                prim.SetActive(False)
    bind_contact_material(room, lambda prim: "tabletop" in str(prim.GetPath()).lower())
    return room


def _spawn_named_camera(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_camera(
        prim_path, cfg.replace(intrinsics=None, response=None),
        translation=translation, orientation=orientation, **kwargs,
    )
    if cfg.intrinsics is not None:
        apply_opencv_intrinsics(prim, cfg.intrinsics)
    # USD identifiers use underscores; the viewport menu shows the requested labels.
    names = {"realsense_camera_rgb": "realsense_camera-rgb", "realsense_camera_depth": "realsense_camera-depth"}
    prim.SetDisplayName(names.get(prim.GetName(), prim.GetName()))
    return prim


def _camera(path, values, rotation, data_types):
    return TiledCameraCfg(
        class_type=CalibratedTiledCamera,
        prim_path=path,
        update_period=0.0,
        height=values["height"],
        width=values["width"],
        data_types=data_types,
        renderer_cfg=_rtx_renderer(),
        spawn=CalibratedPinholeCameraCfg(
            func=_spawn_named_camera,
            intrinsics=({**values["calibration"], "width": values["width"], "height": values["height"]}
                        if "calibration" in values else None),
            response=values.get("response"),
            focal_length=values["focal_length"],
            horizontal_aperture=values["horizontal_aperture"],
            vertical_aperture=values["vertical_aperture"],
            clipping_range=(0.01, 100.0),
            f_stop=0.0,
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(values["position"]), rot=rotation, convention="opengl"),
    )




def _visual_term(sensor, kind):
    return ObsTerm(
        func=image_rgb_raw if kind == "rgb" else image_raw,
        params={"sensor_cfg": SceneEntityCfg(sensor), "data_type": kind},
    )


@configclass
class SceneObservationsCfg(BaseObservationsCfg):
    @configclass
    class VisualCfg(ObsGroup):
        # Filled per camera by SceneEnvCfg: rgb_<name>, depth_<name>, instance_id_seg_<name>.
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    visual: VisualCfg = VisualCfg()


def _configure_scene_updates(env, env_ids):
    for path in ("/OmniverseKit_Front", "/OmniverseKit_Top", "/OmniverseKit_Right"):
        prim = env.sim.stage.GetPrimAtPath(path)
        if prim.IsValid():
            prim.SetActive(False)
    # Apply the same material settings as the packaged USDZ. Custom room overrides can
    # have unrelated materials and lighting.
    room = getattr(env.cfg.scene, "room", None)
    if room is not None and room.spawn.usd_path == DEFAULT_SETUP_USDZ:
        for root in env.scene.env_prim_paths:
            apply_room_appearance(env.sim.stage, root + "/Room/Room")
            apply_room_lighting(env.sim.stage, root + "/Room/Room")


def _set_real_robot_materials(env, env_ids):
    """The fitted real-arm materials on every arm of env 0 (the layout gives each arm's prim path)."""
    layout = getattr(env.cfg, "arm_layout", None) or LAYOUT
    for arm in layout.arms:
        apply_robot_appearance(env.sim.stage, arm.robot_path_for("/World/envs/env_0"), arm_color=ROOM_ARM_COLOR)


def _author_table_lights(env, env_ids):
    """Empty-table scenes: the scene's fitted rectangular light in every env (the room USD carries its own)."""
    for root in env.scene.env_prim_paths:
        env.sim.stage.DefinePrim(root + "/Lights", "Xform")
        apply_room_lighting(env.sim.stage, root + "/Lights")


def _table_scene_cfg(table):
    size_x, size_y = table["size_m"]
    top = table["height_m"]
    x, y = table.get("position", (0.0, 0.0))[:2]
    thickness = table.get("thickness_m", TABLE_THICKNESS_M)
    return AssetBaseCfg(
        prim_path=ENV_NS + "/Table",
        spawn=sim_utils.CuboidCfg(
            size=(size_x, size_y, thickness),
            collision_props=contact_properties(),
            physics_material_path="physicsMaterial",
            physics_material=contact_material(CONTACT_FRICTION),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(table.get("color", (0.6, 0.6, 0.6)))),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, top - thickness / 2.0)),
    )


@configclass
class SceneEnvCfg(BaseEnvCfg):
    """Env of ``scenes/$S2R_SCENE``: its room or table, every arm with its wrist camera, the room camera."""

    # The SceneLayout is shared, not copied: configclass would deep-copy it and string-wrap its frozen dataclasses.
    arm_layout: object = dataclasses.field(default=None, metadata={"copy": False})
    sim_joint_mapping: dict = SETUP.get("sim_joint_mapping", {})
    observations: SceneObservationsCfg = SceneObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        layout = self.arm_layout = LAYOUT
        scene = self.scene
        # Newton supplies stable contact manifolds for the triangulated tabletop;
        # MJWarp still solves the dynamics. Native MJWarp contacts let the cube
        # rock and creep here, even with nonzero friction and multi-CCD enabled.
        self.sim.physics.solver_cfg.use_mujoco_contacts = False
        self.sim.physics.solver_cfg.cone = "elliptic"
        self.sim.physics.solver_cfg.impratio = 1000.0
        self.sim.physics.solver_cfg.tolerance = 1e-8
        # Refresh moving-jaw contacts every 2.08 ms within the existing 120 Hz
        # physics tick; control and camera rendering keep their 30 Hz cadence.
        self.sim.physics.num_substeps = 4
        self.sim.physics.collision_decimation = 1

        self._add_room_or_table(scene)
        self._add_arms(scene, layout)
        self._add_cameras(scene, layout)
        self._add_terms(layout)
        self._add_events(layout)
        room = layout.room_camera
        if room is not None and SETUP.get("viewer"):
            self.sim.default_visualizer_cfg = CalibratedKitVisualizerCfg(
                camera_prim_path=room.prim_path.replace(ENV_NS, "/World/envs/env_0"),
                window_width=room.table["width"],
                window_height=room.table["height"],
                eye=tuple(SETUP["viewer"]["eye"]),
                lookat=tuple(SETUP["viewer"]["lookat"]),
            )
            self.sim.visualizer_cfgs = [self.sim.default_visualizer_cfg]

    def _add_room_or_table(self, scene):
        if SCENE.kind == "scanned_room":
            scene.room = AssetBaseCfg(
                prim_path=ENV_NS + "/Room",
                spawn=sim_utils.UsdFileCfg(func=_spawn_room_without_embedded_robot, usd_path=_resolve_room_usd_path()),
            )
            return
        scene.table = _table_scene_cfg(SCENE.table)
        lighting = SCENE.lighting
        if "length" in lighting and "position" in lighting:
            self.events.author_table_lights = EventTerm(func=_author_table_lights, mode="startup")
        else:
            scene.light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(intensity=lighting.get("intensity", 3000.0),
                                             color=tuple(lighting.get("color", (0.9, 0.9, 0.9)))),
            )

    def _add_arms(self, scene, layout):
        entities = {}
        for arm in layout.arms:
            instance = arm.instance
            robot = load_arm_cfg(arm.type).replace(prim_path=arm.prim_path)
            # Keep the scene's surveyed reference separate from the contact-fitted
            # mount correction so the table and box retain their recorded world poses.
            state = dict(
                pos=tuple(p + d for p, d in zip(instance.position, instance.mount_correction_m, strict=True)),
                rot=robot_rotation(instance),
            )
            if instance.home_joints:
                state["joint_pos"] = dict(instance.home_joints)
            robot.init_state = robot.init_state.replace(**state)
            entities[arm.entity] = robot
        if layout.multi:
            scene.robot = None
        for entity, robot in entities.items():
            setattr(scene, entity, robot)

    def _add_cameras(self, scene, layout):
        visual = self.observations.visual
        for camera in layout.cameras:
            table = camera.table
            missing = [k for k in ("width", "height", "focal_length", "horizontal_aperture", "vertical_aperture",
                                   "position") if k not in table]
            if missing:
                raise KeyError(f"scene '{SCENE.name}': camera '{camera.name}' needs {missing} in scene.toml")
            if camera.is_wrist:
                rotation = _euler_xyz_degrees_to_xyzw(table["euler_degrees"])
            else:
                rotation = camera_rotation(table)
            setattr(scene, camera.entity, _camera(camera.prim_path, table, rotation, list(camera.data_types)))
            if camera.depth_entity:
                # Separate depth sensor, aligned to RGB. It is deliberately not a camera_*
                # RGB recording entry: metric depth must not be encoded as a colour video.
                setattr(scene, camera.depth_entity, _camera(camera.depth_prim_path, table, rotation, ["depth"]))
            depth_source = camera.depth_entity or camera.entity
            setattr(visual, f"rgb_{camera.name}", _visual_term(camera.entity, "rgb"))
            setattr(visual, f"depth_{camera.name}", _visual_term(depth_source, "depth"))
            setattr(visual, f"instance_id_seg_{camera.name}",
                    _visual_term(camera.entity, "instance_id_segmentation_fast"))

    def _add_terms(self, layout):
        policy = self.observations.policy
        if layout.multi:
            policy.joint_pos_obs = policy.joint_pos_rel = policy.ee_frame_state = None
            self.actions.joint_positions = None
        for arm in layout.arms:
            joints = list(arm.joint_names)
            setattr(self.actions, arm.action_term, JointPositionActionCfg(
                asset_name=arm.entity, joint_names=joints, scale=1.0, use_default_offset=False))
            asset = {} if arm.entity == "robot" else {"params": {"asset_cfg": SceneEntityCfg(arm.entity)}}
            setattr(policy, arm.obs_joint_pos, ObsTerm(func=joint_pos, **asset))
            setattr(policy, arm.obs_joint_pos_rel, ObsTerm(func=joint_pos_rel, **asset))
            setattr(policy, arm.obs_ee_frame_state, ObsTerm(func=ee_frame_state, params={
                "robot_cfg": SceneEntityCfg(arm.entity, body_names=[arm.base_link, arm.ee_link],
                                            preserve_order=True)}))

    def _add_events(self, layout):
        events = self.events
        fitted = all(key in SCENE.appearance for key in FITTED_LOOK_KEYS)
        if layout.multi:
            events.reset_robot_position = events.reset_set_robot_visual_material = None
        for arm in layout.arms:
            setattr(events, arm.event_name("reset_robot_position"), EventTerm(
                func=reset_joints_by_offset, mode="reset",
                params={"asset_cfg": SceneEntityCfg(arm.entity, joint_names=list(arm.joint_names)),
                        "position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
            ))
            if arm.instance.runtime_joint_limits:
                setattr(events, arm.event_name("runtime_joint_limits"), EventTerm(
                    func=apply_runtime_joint_limits, mode="startup", params={"arm_id": arm.id}))
            if not fitted:
                setattr(events, arm.event_name("reset_set_robot_visual_material"), EventTerm(
                    func=randomize_robot_color, mode="reset",
                    params={"color_names": ["beige"], "asset_name": arm.entity}))
        events.configure_scene_updates = EventTerm(func=_configure_scene_updates, mode="startup")
        if fitted:
            events.set_robot_visual_material = EventTerm(func=_set_real_robot_materials, mode="startup")
            # Replaces the base env's beige colour event with the fitted real-arm materials.
            events.reset_set_robot_visual_material = EventTerm(func=_set_real_robot_materials, mode="reset")


@configclass
class RpdMeetingRoomEnvCfg(SceneEnvCfg):
    """Old name of ``SceneEnvCfg`` (imports and scene.toml files that still use it keep working)."""


def drop_unused_camera_outputs(cfg, depth=False, instance_id_seg=False):
    """Stop rendering depth / instance-id segmentation nobody consumes.

    Policy eval uses only RGB; recorders read depth and segmentation only when enabled.
    Pass the flags the caller will actually use. Lists are rebuilt, not mutated in place.
    """
    visual = cfg.observations.visual
    for camera in (cfg.arm_layout or LAYOUT).cameras:
        sensor = getattr(cfg.scene, camera.entity)
        if not depth:
            if camera.depth_entity:
                setattr(cfg.scene, camera.depth_entity, None)
            else:
                sensor.data_types = [t for t in sensor.data_types if t != "depth"]
            setattr(visual, f"depth_{camera.name}", None)
        if not instance_id_seg:
            seg = "instance_id_segmentation_fast"
            sensor.data_types = [t for t in sensor.data_types if t != seg]
            setattr(visual, f"instance_id_seg_{camera.name}", None)
