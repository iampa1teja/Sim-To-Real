"""Build the scene objects of a TOML task before Newton initializes its model."""

import os as _os

from core.arms.spec import load_arm_spec as _load_arm_spec
from core.tasks.sampling import park_positions as _park_positions


def apply_teleop(cfg, task):
    _apply(cfg, task, {name: {name: None} for name in task.spec.objects})
    _apply_njmax(cfg, task)
    if task.spec.raw.get("teleop", {}).get("slot_colors") == "palette":
        for oset in task.spec.object_sets.values():
            for name, rgb in zip(oset.slot_names(), task.spec.palette.values(), strict=True):
                getattr(cfg.scene, name).spawn.visual_material.diffuse_color = rgb


def _layout(cfg):
    """The cfg's scene layout (arm and sensor names); built from the selected scene for a cfg without one."""
    layout = getattr(cfg, "arm_layout", None)
    if layout is None:
        from core.scenes import load_scene
        from sim.envs.scene_layout import build_layout
        layout = build_layout(load_scene())
    return layout


def add_arm_contact_sensors(cfg, layout=None):
    """One sensor per arm of a multi-arm scene: all of its link bodies against all link bodies of the other arms.

    ``force_matrix_w`` then holds only arm-to-arm forces (see ``mdp.arms.arm_arm_contact``). A one-arm scene gets none.
    """
    from isaaclab.sensors import ContactSensorCfg
    layout = layout or _layout(cfg)
    if not layout.multi:
        return
    for arm in layout.arms:
        others = [other.body_paths_expr for other in layout.arms if other.id != arm.id]
        setattr(cfg.scene, arm.contact_arms, ContactSensorCfg(prim_path=arm.body_paths_expr, update_period=0.,
                                                              history_length=1, debug_vis=False,
                                                              filter_prim_paths_expr=others))
        getattr(cfg.scene, arm.entity).spawn.activate_contact_sensors = True


def _apply_njmax(cfg, task):
    njmax = task.spec.raw.get("physics", {}).get("njmax")
    if njmax is not None:
        cfg.sim.physics.solver_cfg.njmax = njmax


def _apply(cfg, task, assets):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.managers import EventTermCfg, SceneEntityCfg
    from isaaclab.sensors import ContactSensorCfg
    from sim.envs.mdp.resets import park_object
    from sim.scene.contact_materials import (GRASP_FRICTION, GRASP_ROLLING_FRICTION,
                                             contact_material, contact_properties)
    layout = _layout(cfg)
    add_arm_contact_sensors(cfg, layout)
    movable = []
    physical_assets = {asset: (task.spec.objects[name], size)
                       for name, variants in assets.items() for asset, size in variants.items()}
    for asset, position in _park_positions(physical_assets).items():
        obj, size = physical_assets[asset]
        path = "{ENV_REGEX_NS}/" + asset
        properties = dict(rigid_props=sim_utils.MujocoRigidBodyPropertiesCfg(kinematic_enabled=not obj.rigid),
                          collision_props=contact_properties(),
                          physics_material_path="physicsMaterial",
                          physics_material=contact_material(GRASP_FRICTION, rolling_friction=GRASP_ROLLING_FRICTION),
                          visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(obj.params.get("color", (.5, .5, .5)))))
        if obj.params.get("mass") is not None:
            properties["mass_props"] = sim_utils.MassPropertiesCfg(mass=obj.params["mass"])
        if size is not None and obj.usd is not None:
            native_size = obj.size or obj.params.get("size_outer")
            if native_size is None:
                from pxr import Usd, UsdGeom
                stage = Usd.Stage.Open(str(obj.usd))
                bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                native_size = bounds.ComputeLocalBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize()
            scale = tuple(new / old for new, old in zip(size, native_size))
            spawn = sim_utils.UsdFileCfg(usd_path=str(obj.usd), scale=scale, **properties)
        elif obj.size is not None:
            spawn = sim_utils.CuboidCfg(size=size or obj.size, **properties)
        else:
            spawn = sim_utils.UsdFileCfg(usd_path=str(obj.usd), **properties)
        setattr(cfg.scene, asset, RigidObjectCfg(prim_path=path, spawn=spawn,
                                               init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=(0., 0., 0., 1.))))
        setattr(cfg.events, f"park_{asset}", EventTermCfg(func=park_object, mode="reset",
                                                        params=dict(asset_cfg=SceneEntityCfg(asset), park_offset=position)))
        if obj.rigid:
            movable.append(path)
    if movable:
        # Every arm's jaws see every movable object; with several arms the fixed jaw gets a sensor too, so the
        # per-arm held signal (mdp.arms.arm_contact_signals) needs no per-object sensors.
        for arm in layout.arms:
            jaws = [(arm.contact_grasp, arm.moving_jaw_link)]
            if layout.multi:
                jaws.append((arm.contact_fixed, arm.ee_link))
            for name, link in jaws:
                setattr(cfg.scene, name, ContactSensorCfg(prim_path=arm.prim_path + "/" + link,
                                                          update_period=0., history_length=1, debug_vis=False,
                                                          filter_prim_paths_expr=movable))
            getattr(cfg.scene, arm.entity).spawn.activate_contact_sensors = True
    cfg.decimation = task.spec.raw.get("episode", {}).get("decimation", 4)
    cfg.sim.render_interval = cfg.decimation


def apply_generate(cfg, task):
    from sim.envs.mdp.objects import generation_assets

    assets = generation_assets(task.spec)
    _apply(cfg, task, assets)
    modal = bool(task.spec.raw.get("modes"))
    layout = _layout(cfg)
    if modal or task.spec.raw.get("checks", {}).get("holding", {}).get("contact_signal") == "target_held":
        target = task.spec.roles.get("target")
        for name, variants in assets.items():
            if not modal and name != target and task.spec.objects[name].params.get("set") != target:
                continue
            for asset in variants:
                for arm in layout.arms:
                    for side, link in (("fixed", arm.ee_link), ("moving", arm.moving_jaw_link)):
                        sensor = getattr(cfg.scene, arm.contact_grasp).replace(
                            prim_path=arm.prim_path + "/" + link,
                            filter_prim_paths_expr=["{ENV_REGEX_NS}/" + asset],
                        )
                        setattr(cfg.scene, arm.contact_name(side, asset), sensor)
    _apply_njmax(cfg, task)
    for name, entry in task.spec.raw.get("contact_sensors", {}).items():
        for arm in layout.arms:
            links = _load_arm_spec(arm.type)[0]["links"]
            setattr(cfg.scene, arm.task_contact_name(name), getattr(cfg.scene, arm.contact_grasp).replace(
                prim_path=arm.prim_path + "/" + links[entry["link"]]))
    cfg.terminations = None
    cfg.episode_length_s = (task.max_episode_steps + 1) * cfg.decimation * cfg.sim.dt
