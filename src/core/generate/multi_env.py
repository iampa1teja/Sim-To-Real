"""Kinematic environment for a scene with several arms (V5 R-10); the one-arm ``FakeEnv`` is in ``fake_env``."""

from dataclasses import dataclass as _dataclass, replace as _replace
import math as _math

import numpy as _np

from core.generate.errors import EnvError as _EnvError
from core.generate.fake_env import (FakeEnv, SimulatedCrash, _bottom, _dims, _local_xy, _matrix, _pose)
from core.generate.protocols import ExpertObs as _ExpertObs
from core.tasks.base import Pose as _Pose


@_dataclass(frozen=True, eq=False)
class SceneObs(_ExpertObs):
    """``ExpertObs`` of a multi-arm scene: adds every arm's TCP (scene frame) for ``StepState.arm_tcp``."""

    arm_tcp: dict | None = None
    __hash__ = None

    def step_state(self, joint_names=None):
        state = super().step_state(joint_names)
        return _replace(state, arm_tcp=dict(self.arm_tcp)) if self.arm_tcp is not None else state


class MultiArmFakeEnv(FakeEnv):
    """Kinematic environment for a scene with several arms (V5 R-10).

    ``q`` is the scene's concatenated joint vector (arms in scene order). Each arm's jaws attach to an object near
    that arm's TCP; an object held by one arm can be taken over by another (both hold it; the arm that closed last
    drives it, and the object stays with whoever still holds it when the other opens). Signals ``holding@<id>`` and
    ``grasped@<id>`` are per arm; ``holding`` / ``grasped`` mean any arm. ``info`` carries the smallest sphere gap
    between the arms: ``min_arm_distance_m`` (running minimum since reset, end-effector pairs excluded because a
    handover brings them together on purpose) and ``arm_distance_m`` (now).
    """

    def __init__(self, task, scene, *, chains=None, grippers=None, fps=30, alpha=0.5, cameras={}, push_radius_m=0.01,
                 crash_at_step=None, link_radius_m=None):
        from core.arms.gripper import Gripper
        from core.arms.kinematics import KinematicChain
        from core.arms.spec import load_arm_spec
        from core.expert.guard import ArmGeometry, hand_links_of

        self.scene = scene
        self.arm_ids = tuple(arm.id for arm in scene.arms)
        self._chains = {arm.id: (chains or {}).get(arm.id) or KinematicChain.for_arm_instance(scene, arm.id)
                        for arm in scene.arms}
        self._grips = {arm.id: (grippers or {}).get(arm.id) or Gripper.from_arm(arm.type) for arm in scene.arms}
        self._slices, start = {}, 0
        for arm in scene.arms:
            n = len(self._chains[arm.id].q_names)
            self._slices[arm.id] = slice(start, start + n)
            start += n
        self._arm_names = {arm.id: tuple(self._chains[arm.id].q_names) for arm in scene.arms}
        first = scene.arms[0].id
        super().__init__(task, self._chains[first], self._grips[first], fps=fps, alpha=alpha, cameras=cameras,
                         push_radius_m=push_radius_m, crash_at_step=crash_at_step)
        self.joint_names = tuple(f"{arm.prefix}{name}" for arm in scene.arms for name in self._arm_names[arm.id])
        if link_radius_m is None:       # the sphere model of the task's guard, so env and expert agree
            link_radius_m = (task.spec.raw.get("expert", {}).get("guard") or {}).get("link_radius_m", 0.04)
        self._geometry = {}
        for arm in scene.arms:
            self._geometry[arm.id] = ArmGeometry(arm.id, self._chains[arm.id], radius_m=link_radius_m,
                                                 hand_links=hand_links_of(load_arm_spec(arm.type)[0]))
        self.info = {}

    def _arm_q(self, arm):
        return self._q[self._slices[arm]]

    def reset(self, spec):
        if spec.held_object is not None:
            raise _EnvError("A held object at the start is not supported with several arms")
        if len(spec.initial_q) != len(self.joint_names):
            raise _EnvError("Spec has an unknown object or incorrect initial joint count")
        self._joint_count = len(self.joint_names)
        self._holders, self._driver, self._rel = {}, {}, {}
        self._min_gap = _math.inf
        return super().reset(spec)

    def _update_frames(self):
        self._tcps = {arm: self._chains[arm].fk(self._arm_q(arm), "tcp") for arm in self.arm_ids}
        self._ees = {arm: self._chains[arm].fk(self._arm_q(arm), "ee") for arm in self.arm_ids}
        first = self.arm_ids[0]
        self._tcp, self._ee = self._tcps[first], self._ees[first]

    def _gap(self, arm):
        return self._grips[arm].gap_from_angle(self._arm_q(arm)[self._grips[arm].index])

    def _attach_arm(self, arm, name):
        self._holders.setdefault(name, []).append(arm)
        self._driver[name] = arm
        self._rel[(arm, name)] = _np.linalg.inv(self._tcps[arm]) @ _matrix(self._objects[name].pose)

    def _detach_arm(self, arm, name):
        self._holders[name].remove(arm)
        self._rel.pop((arm, name), None)
        if not self._holders[name]:
            del self._holders[name], self._driver[name]
            self._drop(name)
        elif self._driver[name] == arm:
            self._driver[name] = self._holders[name][-1]
            self._rel[(self._driver[name], name)] = (_np.linalg.inv(self._tcps[self._driver[name]])
                                                    @ _matrix(self._objects[name].pose))

    def _arm_holds(self, arm):
        return [name for name, arms in self._holders.items() if arm in arms]

    def step(self, q_target):
        call = self._step_calls
        self._step_calls += 1
        if call == self._crash_at:
            raise SimulatedCrash(f"Interrupted at environment step {call}")
        q_target = _np.asarray(q_target, dtype=_np.float64)
        old_tcps, old_gaps = {a: self._tcps[a].copy() for a in self.arm_ids}, {a: self._gap(a) for a in self.arm_ids}
        for arm in self.arm_ids:
            chain, view = self._chains[arm], self._slices[arm]
            self._q[view] += self._alpha * (_np.clip(q_target[view], chain.lower, chain.upper) - self._q[view])
        for arm in self.arm_ids:                                    # a jaw cannot close through the object it holds
            grip, held = self._grips[arm], self._arm_holds(arm)
            if held:
                width = max(min(_dims(self._definitions[name])[:2]) for name in held)
                if self._gap(arm) < width:
                    self._arm_q(arm)[grip.index] = grip.angle_from_gap(float(width))
        self._update_frames()
        for name, arms in self._holders.items():
            driver = self._driver[name]
            self._objects[name] = _replace(self._objects[name], pose=_pose(self._tcps[driver] @ self._rel[(driver, name)]))
        for arm in self.arm_ids:
            grip, gap = self._grips[arm], self._gap(arm)
            if not self._arm_holds(arm) and gap < old_gaps[arm]:
                candidates = []
                for name, state in self._objects.items():
                    obj = self._definitions[name]
                    if not state.active or "inner_half_size" in obj.params:
                        continue
                    dims = _dims(obj)
                    center = _np.array(state.pose.position)
                    if _bottom(obj):
                        center[2] += dims[2]/2
                    tcp = self._tcps[arm]
                    d = tcp[:3, :3].T @ (center-tcp[:3, 3])
                    width = min(dims[:2])
                    # The jaws may also sit on a long object away from its centre: the TCP just has to be inside its box.
                    x, y, z, w = state.pose.quat_xyzw
                    yaw = _math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
                    delta = tcp[:3, 3] - center
                    local = _np.array([_math.cos(yaw)*delta[0] + _math.sin(yaw)*delta[1],
                                       -_math.sin(yaw)*delta[0] + _math.cos(yaw)*delta[1], delta[2]])
                    inside = bool(_np.all(_np.abs(local) <= dims/2 + .003))
                    if gap <= width+.004 and ((_math.hypot(*d[:2]) <= width/2 and abs(d[2]) <= dims[2]/2) or inside):
                        candidates.append((float(_np.linalg.norm(d)), name, float(width)))
                if candidates:
                    _, name, width = min(candidates)
                    self._arm_q(arm)[grip.index] = grip.angle_from_gap(width)
                    self._update_frames()
                    self._attach_arm(arm, name)
        for arm in self.arm_ids:
            for name in self._arm_holds(arm):
                if self._gap(arm) > min(_dims(self._definitions[name])[:2])+.002:
                    self._detach_arm(arm, name)
        held = set(self._holders)
        for arm in self.arm_ids:
            delta = self._tcps[arm][:2, 3]-old_tcps[arm][:2, 3]
            tcp = self._tcps[arm]
            for name, state in self._objects.items():
                obj = self._definitions[name]
                if not state.active or name in held or "inner_half_size" in obj.params:
                    continue
                dims = _dims(obj)
                bottom = state.pose.position[2] - (0 if _bottom(obj) else dims[2]/2)
                if (bottom <= tcp[2, 3] <= bottom+dims[2]
                        and _np.all(abs(_local_xy(state.pose, tcp[:2, 3])) <= dims[:2]/2+self._push_radius)):
                    p = _np.array(state.pose.position)
                    p[:2] += delta
                    self._objects[name] = _replace(state, pose=_Pose(tuple(p), state.pose.quat_xyzw))
        self._frame += 1
        return self.observe()

    def _any_held(self):
        return next(iter(self._holders), None)

    def observe(self):
        from core.expert.guard import min_arm_clearance

        self._held = self._any_held()
        self._tcp, self._ee = self._tcps[self.arm_ids[0]], self._ees[self.arm_ids[0]]
        base = super().observe()
        signals = dict(base.signals)
        success = self._task.spec.raw.get("success", {})
        for arm in self.arm_ids:
            holds = bool(self._arm_holds(arm))
            signals[f"holding@{arm}"] = signals[f"grasped@{arm}"] = holds
        lifted = any(self._objects[name].pose.position[2] - self._start_z[name] >= success.get("min_lift", .01)
                     for name in self._holders)
        signals["lifted"] = bool(lifted)
        signals["holding"] = signals["grasped"] = bool(self._holders)
        q_by_arm = {arm: self._arm_q(arm) for arm in self.arm_ids}
        gap = min_arm_clearance(self._geometry, q_by_arm, ignore_hands=True)[0]
        self._min_gap = min(self._min_gap, gap)
        self.info = dict(arm_distance_m=float(gap), min_arm_distance_m=float(self._min_gap),
                         hand_distance_m=float(min_arm_clearance(self._geometry, q_by_arm)[0]))
        arm_tcp = {arm: _pose(self._tcps[arm]) for arm in self.arm_ids}
        return SceneObs(self._frame, self._q, base.ee, base.tcp, base.gripper_gap_m, self._objects, signals, arm_tcp)

    def set_object_pose(self, name, pose):
        if name not in self._objects:
            raise _EnvError(f"Unknown object: {name}")
        self._objects[name] = _replace(self._objects[name], pose=pose)
        for arm in list(self._holders.get(name, ())):
            self._holders[name].remove(arm)
            self._rel.pop((arm, name), None)
        self._holders.pop(name, None)
        self._driver.pop(name, None)


def make_fake_env(task, scene=None, chain=None, gripper=None, **kwargs):
    """``FakeEnv`` for one arm (``chain``/``gripper``, or a one-arm scene's arm), ``MultiArmFakeEnv`` for several."""
    if scene is not None and len(scene.arms) > 1:
        return MultiArmFakeEnv(task, scene, **kwargs)
    if chain is None and scene is not None:
        from core.arms.gripper import Gripper
        from core.arms.kinematics import KinematicChain
        chain, gripper = KinematicChain.for_arm_instance(scene, scene.arms[0].id), Gripper.from_arm(scene.arms[0].type)
    return FakeEnv(task, chain, gripper, **kwargs)
