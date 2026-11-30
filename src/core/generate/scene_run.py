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

    def __init__(self, parts):
        self._parts = tuple(parts)
        self._cuts, start = [], 0
        for part in self._parts:
            self._cuts.append(slice(start, start + len(part.names)))
            start += len(part.names)
        self.names = tuple(name for part in self._parts for name in part.names)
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

    parts = []
    for arm in scene.arms:
        spec, _ = _load_arm_spec(arm.type)
        names, joints = spec["lerobot"]["names"], spec["joints"]["names"]
        runtime = dict(arm.runtime_joint_limits)
        if not runtime:
            chain = _KinematicChain.for_arm_instance(scene, arm.id)
            runtime = {name: {"joint_min": float(_math.degrees(low)), "joint_max": float(_math.degrees(high))}
                       for name, low, high in zip(names, chain.lower, chain.upper)}
        parts.append(RawMapping.from_tables(names, arm.joint_mapping, runtime, spec["lerobot"]["gripper_joint"]))
    return SceneMapping(parts)
