"""Scripted expert for scenes with several arms (V5 R-10).

One one-arm ``ScriptedExpert`` per arm runs on that arm's slice of the scene joint vector, with a kinematic chain
in the scene frame (so object and point targets are given in one frame for every arm). The wrapper

* gives each arm its steps (``arm`` of the program step) in program order, running concurrently;
* makes a step wait (arm held still) until the stages of *other* arms that its stage depends on are satisfied
  (``[task.stage_graph]`` ``after``, latched with all their prerequisites like the tracker does);
* passes every arm's command through the ``InterArmGuard`` and logs its interventions in ``info``.

Pure numpy; no Isaac, no torch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np

from core.expert.guard import InterArmGuard
from core.expert.machine import ScriptedExpert
from core.generate.errors import ConfigError
from core.generate.protocols import ExpertAction, ExpertObs, StageProgress


@dataclass
class ArmRig:
    """Everything one arm needs: its id, scene-frame chain, gripper, limits, per-arm program and joint slice."""

    id: str
    arm_type: str
    chain: object
    gripper: object
    limits: object
    lower: np.ndarray
    upper: np.ndarray
    program: object
    start: int
    hand_links: tuple = ()

    @property
    def size(self) -> int:
        return len(self.chain.q_names)

    @property
    def slice(self) -> slice:
        return slice(self.start, self.start + self.size)


def cross_arm_gates(graph, arm_id):
    """``{stage: (prerequisite stages of other arms)}`` for the stages of ``arm_id``."""
    return {stage: tuple(p for p in graph.after(stage) if graph.arm_of(p) != arm_id)
            for stage in graph.stages_for(arm_id)}


class MultiArmExpert:
    def __init__(self, rigs, graph, guard: InterArmGuard, *, fps, program_steps, motion_idle_steps=0, weights=None):
        self._full_steps = tuple(program_steps)
        self._rigs, self._graph, self._guard = tuple(rigs), graph, guard
        self._order = tuple(rig.id for rig in self._rigs)
        self._guard.bind({rig.id: rig.chain for rig in self._rigs}, {rig.id: rig.hand_links for rig in self._rigs})
        self._size = sum(rig.size for rig in self._rigs)
        self._own = {rig.id: graph.stages_for(rig.id) for rig in self._rigs}
        for rig in self._rigs:
            for step in rig.program.steps:
                if step.stage is not None and graph.arm_of(step.stage) not in (rig.id, None):
                    raise ConfigError(f"expert step {step.name!r} of arm {rig.id!r} has stage {step.stage!r} "
                                      f"that belongs to arm {graph.arm_of(step.stage)!r}")
        self._experts = {rig.id: ScriptedExpert(rig.program, rig.chain, rig.gripper, lower=rig.lower, upper=rig.upper,
                                                limits=rig.limits, fps=fps, stages=self._own[rig.id],
                                                weights=weights, motion_idle_steps=motion_idle_steps,
                                                gates=cross_arm_gates(graph, rig.id))
                         for rig in self._rigs}
        self._ready = False

    # protocol ---------------------------------------------------------------------------------------------

    @property
    def phase(self) -> str:
        return "|".join(f"{arm}:{self._experts[arm].phase}" for arm in self._order)

    @property
    def done(self) -> bool:
        return all(expert.done for expert in self._experts.values())

    @property
    def info(self) -> dict:
        return self._guard.info()

    @property
    def reentries(self):
        return sorted((frame, stage) for expert in self._experts.values() for frame, stage in expert.reentries)

    @property
    def guard(self) -> InterArmGuard:
        return self._guard

    def _sub_spec(self, spec, rig, perturbed):
        """The spec one arm's expert sees: its own arm type, step overrides remapped and the perturbation if it is the target."""
        local = [i for i, step in enumerate(self._full_steps) if (step.arm or self._order[0]) == rig.id]
        overrides = spec.expert_params.get("steps", {})
        remap = {str(local.index(int(i))): params for i, params in overrides.items() if int(i) in local}
        params = {**{k: v for k, v in spec.expert_params.items() if k != "steps"}, "steps": remap}
        sub = copy.copy(spec)
        object.__setattr__(sub, "arm", rig.arm_type)
        object.__setattr__(sub, "expert_params", params)
        object.__setattr__(sub, "initial_q", tuple(float(v) for v in spec.initial_q[rig.slice]))
        if not perturbed:
            object.__setattr__(sub, "perturbation", None)
        return sub

    def _sub_obs(self, rig, obs, signals):
        q = np.array(obs.q[rig.slice], dtype=float)
        return ExpertObs(obs.frame, q, rig.chain.fk_pose(q, "ee"), rig.chain.fk_pose(q, "tcp"),
                         rig.gripper.gap_from_angle(q[rig.gripper.index]), obs.objects, signals)

    def _signals(self, rig, obs):
        signals = dict(obs.signals)
        for key in ("holding", "grasped"):
            signals[key] = bool(obs.signals.get(f"{key}@{rig.id}", False))
        signals["partner_holding"] = any(bool(obs.signals.get(f"holding@{other}", False))
                                         for other in self._order if other != rig.id)
        return signals

    def reset(self, spec, obs):
        if obs.q.shape != (self._size,):
            raise ValueError("Observation joint vector does not match the scene's arms")
        graph = self._graph
        target = self._perturbed_arm(spec)
        self._ever = dict.fromkeys(graph.order, False)
        self._current = dict.fromkeys(graph.order, False)
        self._guard.reset()
        for rig in self._rigs:
            expert = self._experts[rig.id]
            expert.latched = self._current
            expert.reset(self._sub_spec(spec, rig, rig.id == target), self._sub_obs(rig, obs, self._signals(rig, obs)))
        self._q = np.array(obs.q, dtype=float)
        self._ready = True

    def _perturbed_arm(self, spec):
        pert = spec.perturbation
        if pert is None:
            return None
        ref = pert.params.get("arm") if hasattr(pert, "params") else None
        if ref is None:
            return self._order[0]
        if ref not in self._order:
            raise ConfigError(f"perturbation names unknown arm {ref!r}")
        return ref

    def _latch(self, satisfied):
        graph = self._graph
        for stage in graph.order:
            value = bool(satisfied.get(stage, False))
            parents = graph.after(stage)
            self._ever[stage] |= value and all(self._ever[p] for p in parents)
            self._current[stage] |= value and all(self._current[p] for p in parents)

    def _rewind(self, stage):
        graph = self._graph
        for name in graph.order:
            if name == stage or stage in graph.ancestors(name):
                self._current[name] = False

    def _progress(self, arm, progress):
        own = self._own[arm]
        index = -1
        for i, stage in enumerate(own):
            if not self._current[stage]:
                break
            index = i
        furthest = -1
        for i, stage in enumerate(own):
            if not self._ever[stage]:
                break
            furthest = i
        regressed = progress.regressed_stage if progress.regressed_stage in own else None
        return StageProgress(progress.frame, index, furthest, dict(progress.satisfied), regressed)

    def act(self, obs, progress):
        if not self._ready:
            raise RuntimeError("MultiArmExpert.act requires reset")
        self._latch(progress.satisfied)
        actions, current, commanded = {}, {}, {}
        for rig in self._rigs:
            sub_obs = self._sub_obs(rig, obs, self._signals(rig, obs))
            action = self._experts[rig.id].act(sub_obs, self._progress(rig.id, progress))
            actions[rig.id] = action
            current[rig.id] = np.array(obs.q[rig.slice], dtype=float)
            commanded[rig.id] = np.array(action.q_target, dtype=float)
        handover = any(self._experts[rig.id]._program.steps[self._experts[rig.id]._index].skill == "handover"
                       and not self._experts[rig.id].done for rig in self._rigs)
        allowed = self._guard.filter(current, commanded, handover=handover)
        q = np.empty(self._size)
        for rig in self._rigs:
            if not np.array_equal(allowed[rig.id], commanded[rig.id]):
                # A held arm stops moving but keeps its jaw command: resetting the jaw to the measured angle would
                # drop the squeeze on a held object (a cube in the jaws falls the frame the guard yields).
                allowed[rig.id] = np.array(allowed[rig.id], dtype=float)
                allowed[rig.id][rig.gripper.index] = commanded[rig.id][rig.gripper.index]
                self._experts[rig.id].withhold(allowed[rig.id])
            q[rig.slice] = allowed[rig.id]
        reentered = [(rig.id, actions[rig.id].resumed_stage) for rig in self._rigs if actions[rig.id].reentered]
        resumed = None
        if reentered:
            resumed = min((stage for _, stage in reentered), key=self._graph.index)
            for _, stage in reentered:
                self._rewind(stage)
        self._q = q
        return ExpertAction(q, self.phase, self.done, any(a.injected for a in actions.values()), bool(reentered),
                            resumed)
