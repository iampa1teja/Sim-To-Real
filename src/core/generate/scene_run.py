"""Running a multi-arm scene: the per-arm expert factory and the scene-wide raw-unit mapping (V5 R-10)."""

import math as _math

import numpy as _np

from core.arms.gripper import Gripper as _Gripper
from core.arms.kinematics import KinematicChain as _KinematicChain
from core.arms.spec import load_arm_spec as _load_arm_spec
from core.expert.guard import guard_from_config as _guard_from_config, hand_links_of as _hand_links_of
from core.expert.motion import MotionLimits as _MotionLimits
from core.expert.program import parse_program as _parse_program
from core.generate.errors import ConfigError as _ConfigError


def _scene_home(arm_instance, arm_spec, arm_joints):
    toml = {**arm_spec["initial_state"]["joint_positions"], **arm_spec["expert"].get("home_rad", {})}
    return {joint: float(arm_instance.home_joints.get(joint, toml[joint])) for joint in arm_joints}


def make_multi_expert_factory(task, scene, *, motion_idle_steps=0):
    from dataclasses import replace
    from core.expert.guard import guard_from_config
    from core.expert.multi import ArmRig, MultiArmExpert

    chains, grips, limits, specs = {}, {}, {}, {}
    for arm in scene.arms:
        specs[arm.id], _ = _load_arm_spec(arm.type)
        chains[arm.id] = _KinematicChain.for_arm_instance(scene, arm.id)
        grips[arm.id], limits[arm.id] = _Gripper.from_arm(arm.type), _MotionLimits.from_arm(arm.type)
    first, programs = scene.arms[0].id, {}
    for variant in task.episode_tasks():
        graph = variant.stage_graph
        arm_ids = {arm.id for arm in scene.arms}
        unknown = sorted({a for a in graph.arms() if a is not None and a not in arm_ids})
        if unknown:
            raise _ConfigError(f"task {task.name!r} uses arm(s) {unknown} that scene '{scene.name}' does not have")
        rigs = []
        start = 0
        for arm in scene.arms:
            spec = specs[arm.id]
            lower, upper = chains[arm.id].lower, chains[arm.id].upper
            program = _parse_program(variant.spec.raw["expert"], task=variant, arm_spec=spec, joint_limits=(lower, upper))
            steps = []
            home = _scene_home(arm, spec, spec["expert"]["arm_joints"])
            toml_home = _scene_home(replace(arm, home_joints={}), spec, spec["expert"]["arm_joints"])
            for step in program.steps:
                if (step.arm or first) != arm.id:
                    continue
                q = step.params.get("q")
                if isinstance(q, dict) or hasattr(q, "items"):
                    if {k: float(v) for k, v in q.items()} == toml_home:
                        step = replace(step, params={**step.params, "q": home})
                steps.append(step)
            if not steps:
                raise _ConfigError(f"task {task.name!r}: no expert steps for arm {arm.id!r}")
            hand = _hand_links_of(spec)
            rigs.append(ArmRig(arm.id, arm.type, chains[arm.id], grips[arm.id], limits[arm.id], lower, upper,
                               replace(program, steps=tuple(steps)), start, hand))
            start += len(chains[arm.id].q_names)
        programs[variant] = (tuple(rigs), program.steps, graph)
    guard_table = task.spec.raw.get("expert", {}).get("guard")

    def factory(spec):
        variant = task.for_episode(spec)
        rigs, steps, graph = programs[variant]
        guard = _guard_from_config(guard_table, arm_roles=variant.spec.arm_roles)
        return MultiArmExpert(rigs, graph, guard, fps=spec.fps, program_steps=steps,
                              motion_idle_steps=motion_idle_steps)

    return factory


class SceneMapping:
    """Raw dataset units for a scene: the arms' ``RawMapping`` blocks side by side (scene joint order).

    An arm without ``runtime_joint_limits`` in its scene entry is bounded by its kinematic-chain limits.
    """

    def __init__(self, parts, prefixes=None):
        self._parts = tuple(parts)
        prefixes = tuple(prefixes) if prefixes is not None else ("",) * len(self._parts)
        self._cuts, start = [], 0
        for part in self._parts:
            self._cuts.append(slice(start, start + len(part.names)))
            start += len(part.names)
        self.names = tuple(prefix + name for part, prefix in zip(self._parts, prefixes) for name in part.names)
        self.gripper_mask = _np.concatenate([part.gripper_mask for part in self._parts])

    def _apply(self, method, value):
        value = _np.asarray(value, dtype=_np.float64)
        return _np.concatenate([getattr(part, method)(value[..., cut]) for part, cut in zip(self._parts, self._cuts)], axis=-1)

    def to_radians(self, raw):
        return self._apply("to_radians", raw)

    def to_raw(self, rad):
        return self._apply("to_raw", rad)

    def clamp_radians(self, rad):
        return self._apply("clamp_radians", rad)

    @property
    def lower_rad(self):
        return _np.concatenate([part.lower_rad for part in self._parts])

    @property
    def upper_rad(self):
        return _np.concatenate([part.upper_rad for part in self._parts])


def scene_mapping(scene):
    """``SceneMapping`` of a scene (a one-arm scene gives that arm's blocks only)."""
    from core.arms.raw_mapping import RawMapping

    parts, prefixes = [], []
    for arm in scene.arms:
        spec, _ = _load_arm_spec(arm.type)
        names, joints = spec["lerobot"]["names"], spec["joints"]["names"]
        runtime = dict(arm.runtime_joint_limits)
        if not runtime:
            chain = _KinematicChain.for_arm_instance(scene, arm.id)
            runtime = {name: {"joint_min": float(_math.degrees(low)), "joint_max": float(_math.degrees(high))}
                       for name, low, high in zip(names, chain.lower, chain.upper)}
        parts.append(RawMapping.from_tables(names, arm.joint_mapping, runtime, spec["lerobot"]["gripper_joint"]))
        prefixes.append(arm.prefix)
    return SceneMapping(parts, prefixes)


FEATURE_SUFFIX = ".pos"


def scene_feature_names(scene):
    """Dataset ``action`` / ``observation.state`` names of a scene: the LeRobot name with the arm prefix and ``.pos``
    (two SO-101: ``left_shoulder_pan.pos`` ... ``right_gripper.pos``; one arm: ``shoulder_pan.pos`` as in v4)."""
    from core.scenes.joint_names import scene_joint_names

    return [name + FEATURE_SUFFIX for name in scene_joint_names(scene)[1]]


def scene_arm_rows(scene):
    """Sidecar ``arms`` entries: id, type, prefix and the arm's dataset joint names."""
    from core.scenes.joint_names import arm_joint_names

    prefixes = {arm.id: arm.prefix for arm in scene.arms}
    return [dict(id=arm_id, type=next(a.type for a in scene.arms if a.id == arm_id), prefix=prefixes[arm_id],
                 joint_names=[name + FEATURE_SUFFIX for name in lerobot])
            for arm_id, _, lerobot in arm_joint_names(scene)]


def scene_camera_names(scene):
    """Dataset camera names of a scene: the room camera(s), then each arm's wrist camera (the order of
    ``sim.envs.scene_layout.build_layout``, which a test checks; this module must not import ``sim``)."""
    names = []
    for key, table in scene.cameras.items():
        explicit = table.get("entity")
        names.append(str(explicit) if explicit is not None else
                     "realsense_rgb" if key == "room" and scene.kind == "scanned_room" else key)
    multi = len(scene.arms) > 1
    names.extend(f"{arm.prefix if multi else ''}wrist_cam" for arm in scene.arms)
    return names


def make_scene_spec_fn(task, scene, *, noise=None, weights_override=None, fps=30):
    """``(kind, index, seed) -> EpisodeSpec`` for a multi-arm scene: the joint vector is every arm's, in scene order."""
    from core.generate.specs import build_spec
    from core.scenes.frames import home_q
    from core.scenes.joint_names import scene_joint_names

    home = tuple(float(v) for v in home_q(scene))
    names = tuple(scene_joint_names(scene)[0])
    chains = [_KinematicChain.for_arm_instance(scene, arm.id) for arm in scene.arms]
    limits = (_np.concatenate([c.lower for c in chains]), _np.concatenate([c.upper for c in chains]))
    arm_type = scene.arms[0].type
    return lambda kind, index, seed: build_spec(task, kind, index, seed, arm=arm_type, scene=scene.name, home_q=home,
                                                noise=noise, weights_override=weights_override, fps=fps,
                                                joint_names=names, joint_limits=limits, scene_config=scene)
