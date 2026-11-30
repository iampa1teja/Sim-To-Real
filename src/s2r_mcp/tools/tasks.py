"""Task tools (M-6): list and read tasks, validate one against a scene, and dry-run it as a job.

``validate_task`` returns named results (like the check tools): schema, stage_graph, scene, roles, expert_program and
reachability. Reachability samples starts with the task's own sampler and IK-checks each placement (a tool pointing
down, 6 cm above the object) with the chain of the arm that works on it. ``dry_run_task`` starts a job that runs
success-kind expert episodes and reports the success rate, the failed stages and arms and, on the sim backend, a short
room-camera video per episode.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from core.generate.errors import ConfigError, GenerationError, SamplingError
from core.scenes import writer
from s2r_mcp.errors import NotFound, ValidationFailed
from s2r_mcp.fake_runs import fresh_task, scene_env
from s2r_mcp.jobs import JobStore
from s2r_mcp.registry import tool
from s2r_mcp.tools._common import Name, StrictModel
from s2r_mcp.tools._jobs import StartedOut, shared_dir

REACH_MIN_FRACTION = 0.9  # reachability passes when at least this share of sampled starts is reachable
APPROACH_HEIGHT_M = 0.06
Status = Literal["passed", "failed", "skipped"]


def _plain(value: Any) -> Any:
    """JSON-safe copy of a task table (tuples to lists, paths to strings, mappings to dicts)."""
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _task_names() -> list[str]:
    from core.tasks.base import available_tasks

    return available_tasks()


def _require_task(name: str):
    if name not in _task_names():
        raise NotFound(f"Unknown task {name!r}", {"task": name, "tasks": _task_names()})


# ---------------------------------------------------------------------------------------------- list / get
class ListTasksIn(StrictModel):
    pass


class TaskRow(StrictModel):
    name: str
    instruction: str | None = None
    kind: Literal["data", "modes", "python", "invalid"]
    arm_roles: dict[str, str] = Field(default_factory=dict)
    stages: list[str] = Field(default_factory=list)
    error: str | None = None


class ListTasksOut(StrictModel):
    tasks_dir: str
    tasks: list[TaskRow]


class GetTaskIn(StrictModel):
    task: Name


class StageNodeOut(StrictModel):
    name: str
    arm: str | None = None
    after: list[str]


class StageGraphOut(StrictModel):
    order: list[str]
    nodes: list[StageNodeOut]
    parallel_groups: list[list[str]]
    sync_points: list[str]
    arms: list[str]
    gated: bool


class GetTaskOut(StrictModel):
    name: str
    instruction: str
    kind: Literal["data", "modes", "python"]
    variants: dict[str, str]
    arm_roles: dict[str, str]
    roles: dict[str, str]
    objects: dict[str, dict[str, Any]]
    object_sets: dict[str, dict[str, Any]]
    points: dict[str, list[float]]
    stage_graph: StageGraphOut | None = None
    checks: dict[str, Any]
    expert: dict[str, Any]
    failure_rules: list[dict[str, Any]]
    perturbations: dict[str, Any]


def _task_kind(spec) -> str:
    if (spec.task_dir / "__init__.py").is_file():
        return "python"
    return "modes" if spec.raw.get("modes") else "data"


@tool("list_tasks", "List the tasks (tasks/<name>/task.toml) with their arm roles and stage order.",
      ListTasksIn, ListTasksOut)
def list_tasks(inputs: ListTasksIn) -> ListTasksOut:
    from core.tasks.base import load_task_spec, tasks_dir

    rows = []
    for name in _task_names():
        try:
            spec = load_task_spec(name)
        except Exception as exc:  # noqa: BLE001 - a broken task is listed as invalid, with its reason
            rows.append(TaskRow(name=name, kind="invalid", error=f"{type(exc).__name__}: {exc}"))
            continue
        stages: list[str] = []
        try:
            task = fresh_task(name)
            graph = (task.episode_tasks()[0] if spec.raw.get("modes") else task).stage_graph
            stages = list(graph.order)
        except Exception:  # noqa: BLE001 - get_task / validate_task name the reason
            pass
        rows.append(TaskRow(name=name, instruction=spec.instruction, kind=_task_kind(spec),
                            arm_roles=dict(spec.arm_roles), stages=stages))
    return ListTasksOut(tasks_dir=str(tasks_dir()), tasks=rows)


def _graph_out(task) -> StageGraphOut | None:
    try:
        graph = (task.episode_tasks()[0] if task.spec.raw.get("modes") else task).stage_graph
    except Exception:  # noqa: BLE001
        return None
    nodes = [StageNodeOut(name=n, arm=graph.arm_of(n), after=list(graph.after(n))) for n in graph.order]
    return StageGraphOut(order=list(graph.order), nodes=nodes,
                         parallel_groups=[list(g) for g in graph.parallel_groups()],
                         sync_points=list(graph.sync_points()), arms=[a for a in graph.arms() if a is not None],
                         gated=graph.gated)


@tool("get_task", "One task in detail: arm roles, object roles, objects, the stage graph (order, parallel groups, sync "
      "points), checks, expert program steps, failure rules and perturbations.", GetTaskIn, GetTaskOut)
def get_task(inputs: GetTaskIn) -> GetTaskOut:
    _require_task(inputs.task)
    try:
        task = fresh_task(inputs.task)
    except (ConfigError, GenerationError, ValueError, TypeError, KeyError) as exc:
        raise ValidationFailed(f"Task {inputs.task!r} does not load: {exc}", {"task": inputs.task}) from None
    spec, raw = task.spec, task.spec.raw
    objects = {name: {"size_m": _plain(obj.size), "rigid": obj.rigid, "position": _plain(obj.position),
                      "params": _plain(obj.params)} for name, obj in spec.objects.items()
               if "set" not in obj.params}
    sets = {name: {"prefix": s.prefix, "count_max": s.count_max, "slots": list(s.slot_names())}
            for name, s in spec.object_sets.items()}
    rules = [{"name": r.name, "if": list(r.if_), "unless": list(r.unless)} for r in task.failure_rules] \
        if not raw.get("modes") else _plain(raw.get("failures", {}).get("rules", []))
    expert = _plain(raw.get("expert", {}))
    return GetTaskOut(name=spec.name, instruction=spec.instruction, kind=_task_kind(spec), variants=dict(spec.variants),
                      arm_roles=dict(spec.arm_roles), roles=dict(spec.roles), objects=objects, object_sets=sets,
                      points={k: [float(v) for v in p] for k, p in spec.points.items()}, stage_graph=_graph_out(task),
                      checks=_plain(raw.get("checks", {})), expert=expert, failure_rules=rules,
                      perturbations=_plain(raw.get("perturbations", {})))


# ---------------------------------------------------------------------------------------------- scene choice
def _needed_arms(task) -> set[str]:
    needed = set()
    for variant in task.episode_tasks():
        needed |= set(variant.spec.arm_roles.values())
        try:
            needed |= {a for a in variant.stage_graph.arms() if a is not None}
        except Exception:  # noqa: BLE001 - reported by the stage_graph check
            pass
    return needed


def pick_scene(task, scene: str | None) -> tuple[str, Path]:
    """The scene name and folder: the one given, else the scene with the fewest arms that has the task's arms."""
    if scene is not None:
        folder = writer.scene_folder(scene)
        if not (folder / "scene.toml").is_file():
            raise NotFound(f"Unknown scene {scene!r}", {"scene": scene, "scenes": writer.list_scene_names()})
        return scene, folder
    needed = _needed_arms(task)
    options = []
    for name in writer.list_scene_names():
        try:
            config = writer.load_scene_at(writer.scene_folder(name))
        except Exception:  # noqa: BLE001
            continue
        ids = {a.id for a in config.arms}
        if ids and needed <= ids:
            options.append((len(ids), name))
    if not options:
        raise ValidationFailed(f"No scene has the arm(s) {sorted(needed) or ['(any)']} that task {task.name!r} needs; "
                               "give scene=...", {"task": task.name, "arms": sorted(needed)})
    name = min(options)[1]
    return name, writer.scene_folder(name)


# ---------------------------------------------------------------------------------------------- validate_task
class ValidateTaskIn(StrictModel):
    task: Name
    scene: Name | None = Field(None, description="Scene to check against; default the one with the fewest arms that "
                                                 "has the arms the task needs.")
    samples: int = Field(50, ge=1, le=500, description="Starts to sample for the reachability check.")


class TaskCheck(StrictModel):
    name: str
    status: Status
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


class ValidateTaskOut(StrictModel):
    task: str
    scene: str | None
    ok: bool
    checks: list[TaskCheck]
    reachable_fraction: float | None = None
    samples: int = 0
    failing_objects: dict[str, int] = Field(default_factory=dict)


def _align_quat_xyzw(axis, target=(0.0, 0.0, -1.0)) -> tuple[float, float, float, float]:
    """Unit quaternion (x, y, z, w) rotating ``axis`` onto ``target``."""
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    t = np.asarray(target, dtype=float)
    t /= np.linalg.norm(t)
    c = float(a @ t)
    if c < -1 + 1e-9:  # opposite: half a turn about any axis perpendicular to a
        perpendicular = np.cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0))
        perpendicular /= np.linalg.norm(perpendicular)
        return (*perpendicular, 0.0)
    v = np.cross(a, t)
    q = np.array([*v, 1.0 + c])
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


def _object_arms(task, scene) -> dict[str, str]:
    """Object (slot) name -> arm id for the placements that name an arm."""
    from core.tasks.base import resolve_arm

    table = task.spec.raw.get("start", {}).get("place", {})
    result = {}
    for name, place in table.items():
        if not isinstance(place, dict) or "arm" not in place:
            continue
        arm_id = resolve_arm(task.spec, place["arm"], scene)
        slots = task.spec.object_sets[name].slot_names() if name in task.spec.object_sets else (name,)
        result.update({slot: arm_id for slot in slots})
    return result


def _checked_objects(task, roles: dict[str, str], arm_of: dict[str, str]) -> set[str]:
    """Objects whose reach is checked: the declared ``reachable`` ones (default the target) and arm-bound placements."""
    start = task.spec.raw.get("start", {})
    refs = start.get("reachable", ["@target"] if "target" in roles else [])
    names = {roles[r[1:]] if r.startswith("@") else r for r in refs if not r.startswith("@goal.")}
    return names | set(arm_of)


def _reachability(task, scene, samples: int) -> tuple[TaskCheck, float | None, dict[str, int]]:
    from core.arms.kinematics import IKWeights, KinematicChain
    from core.arms.spec import load_arm_spec
    from core.generate.loop import make_spec_fn
    from core.generate.plan import attempt_seed
    from core.scenes.frames import home_q
    from core.tasks.base import Pose

    chains = {a.id: KinematicChain.for_arm_instance(scene, a.id) for a in scene.arms}
    home, offset, seeds, downs = home_q(scene), 0, {}, {}
    for arm in scene.arms:
        n = len(chains[arm.id].q_names)
        seeds[arm.id] = home[offset:offset + n]
        offset += n
        downs[arm.id] = _align_quat_xyzw(load_arm_spec(arm.type)[0]["kinematics"]["approach_axis"])
    arm_of = _object_arms(task, scene)
    first = scene.arms[0].id
    spec_fn = make_spec_fn(task, scene.arms[0].type, scene=scene.name, fps=30)
    reachable_samples = sampling_failed = checked_samples = 0
    failing: Counter = Counter()
    for index in range(samples):
        try:
            spec = spec_fn("success", index, attempt_seed(0, task.name, "success", index))
        except SamplingError:
            sampling_failed += 1
            failing["(sampling_failed)"] += 1
            continue
        objects = _checked_objects(task, dict(spec.roles), arm_of) & {n for n, s in spec.objects.items() if s.active}
        if not objects:
            continue
        checked_samples += 1
        ok = True
        for name in sorted(objects):
            arm_id = arm_of.get(name, first)
            x, y, z = spec.objects[name].pose.position
            target = Pose((float(x), float(y), float(z) + APPROACH_HEIGHT_M), downs[arm_id])
            if not chains[arm_id].ik(target, seeds[arm_id], weights=IKWeights(roll=0.0)).success:
                ok = False
                failing[name] += 1
        reachable_samples += ok
    if checked_samples == 0 and sampling_failed == 0:
        return (TaskCheck(name="reachability", status="skipped",
                          reason="the task declares no reachable object (start.reachable) and no arm-bound placement"),
                None, {})
    fraction = round(reachable_samples / samples, 4)
    details = {"samples": samples, "reachable": reachable_samples, "sampling_failed": sampling_failed,
               "failing_objects": dict(failing)}
    if fraction >= REACH_MIN_FRACTION:
        return (TaskCheck(name="reachability", status="passed", details=details,
                          reason=f"{reachable_samples}/{samples} sampled starts are reachable ({fraction:.0%})"),
                fraction, dict(failing))
    worst = ", ".join(f"{k} ({v}/{samples})" for k, v in failing.most_common(3))
    return (TaskCheck(name="reachability", status="failed", details=details,
                      reason=f"only {reachable_samples}/{samples} sampled starts are reachable ({fraction:.0%}, "
                             f"need {REACH_MIN_FRACTION:.0%}); unreachable: {worst}"), fraction, dict(failing))


def _unknown_skills(task) -> str:
    """`` (step 3: unknown skill 'levitate')`` for expert steps the program parser rejects without naming."""
    from core.expert.skills import SKILLS

    notes = []
    for variant in task.episode_tasks():
        for index, step in enumerate(variant.spec.raw.get("expert", {}).get("steps", [])):
            skill = step.get("skill") if isinstance(step, dict) else None
            if skill not in SKILLS:
                notes.append(f"step {index}: unknown skill {skill!r}; skills: {sorted(SKILLS)}")
    return f" ({'; '.join(notes[:3])})" if notes else ""


def validate(task_name: str, scene_name: str | None, samples: int) -> ValidateTaskOut:
    from core.tasks.base import load_task_spec

    _require_task(task_name)
    checks: list[TaskCheck] = []

    def add(name: str, status: str, reason: str, **details: Any) -> bool:
        checks.append(TaskCheck(name=name, status=status, reason=reason, details=_plain(details)))
        return status != "failed"

    def skip(*names: str, because: str) -> None:
        for name in names:
            add(name, "skipped", f"skipped: {because} failed")

    def done(scene: str | None, fraction=None, failing=None) -> ValidateTaskOut:
        return ValidateTaskOut(task=task_name, scene=scene, ok=all(c.status != "failed" for c in checks), checks=checks,
                               reachable_fraction=fraction, samples=samples if fraction is not None else 0,
                               failing_objects=failing or {})

    try:
        spec = load_task_spec(task_name)
        add("schema", "passed", f"task.toml of {task_name!r} loads")
    except Exception as exc:  # noqa: BLE001 - every load problem is a named schema failure
        add("schema", "failed", f"{type(exc).__name__}: {exc}")
        skip("stage_graph", "scene", "roles", "expert_program", "reachability", because="schema")
        return done(None)
    try:
        task = fresh_task(task_name)
        graphs = [(t.stage_graph) for t in task.episode_tasks()]
        graph = graphs[0]
        add("stage_graph", "passed", f"{len(graph.order)} stages, {len(graph.sync_points())} sync point(s), "
            f"{len(graph.parallel_groups())} parallel group(s)", order=list(graph.order),
            sync_points=list(graph.sync_points()), parallel_groups=[list(g) for g in graph.parallel_groups()])
    except Exception as exc:  # noqa: BLE001 - cycles, unknown stages, missing checks, bad arm references
        add("stage_graph", "failed", f"{type(exc).__name__}: {exc}")
        skip("scene", "roles", "expert_program", "reachability", because="stage_graph")
        return done(None)
    try:
        name, folder = pick_scene(task, scene_name)
    except ValidationFailed as exc:
        add("scene", "failed", exc.message)
        skip("roles", "expert_program", "reachability", because="scene")
        return done(None)
    with scene_env(folder):
        try:
            from core.scenes import load_scene

            scene = load_scene(name)
            add("scene", "passed", f"scene {name!r} loads with arm(s) {[a.id for a in scene.arms]}")
        except Exception as exc:  # noqa: BLE001
            add("scene", "failed", f"scene {name!r} does not load: {type(exc).__name__}: {exc}")
            skip("roles", "expert_program", "reachability", because="scene")
            return done(name)
        ids = {a.id for a in scene.arms}
        needed = _needed_arms(task)
        missing = sorted(needed - ids)
        roles_ok = add("roles", "failed" if missing else "passed",
                       f"arm(s) {missing} of the task are not in scene {name!r} (arms: {sorted(ids)})" if missing else
                       f"arm roles {dict(spec.arm_roles)} resolve to arms {sorted(needed & ids) or sorted(ids)}",
                       arm_roles=dict(spec.arm_roles), scene_arms=sorted(ids), missing=missing)
        if not roles_ok:
            skip("expert_program", "reachability", because="roles")
            return done(name)
        try:
            from core.generate.loop import make_expert_factory

            make_expert_factory(task, scene.arms[0].type, scene=scene)
            add("expert_program", "passed", "the expert program parses for every arm of the scene")
        except Exception as exc:  # noqa: BLE001
            add("expert_program", "failed", f"{type(exc).__name__}: {exc}{_unknown_skills(task)}")
        try:
            check, fraction, failing = _reachability(task, scene, samples)
            checks.append(check)
        except Exception as exc:  # noqa: BLE001 - a start that cannot be sampled at all is a reachability failure
            add("reachability", "failed", f"{type(exc).__name__}: {exc}")
            fraction, failing = None, {}
    return done(name, fraction, failing)


@tool("validate_task", "Validate a task against a scene with named results: schema, stage_graph, scene, roles "
      "(arm roles resolve to the scene's arms), expert_program (the expert steps parse) and reachability (N starts "
      "sampled, each placement IK-checked with its arm's chain; reports the reachable fraction and failing objects).",
      ValidateTaskIn, ValidateTaskOut)
def validate_task(inputs: ValidateTaskIn) -> ValidateTaskOut:
    return validate(inputs.task, inputs.scene, inputs.samples)


# ---------------------------------------------------------------------------------------------- dry_run_task
class DryRunTaskIn(StrictModel):
    task: Name
    scene: Name | None = None
    episodes: int = Field(5, ge=1, le=50)
    backend: Literal["fake", "sim"] = Field("fake", description='"fake": kinematic env on the CPU. "sim": the sim '
                                                                'worker (physics, one room-camera video per episode).')
    seed: int = Field(0, ge=0, le=2**63)


@tool("dry_run_task", "Start a job that runs N success-kind expert episodes of a task and returns its id at once. "
      "The result has the success rate, per-episode outcomes, histograms of failed stages and arms and, for backend "
      "sim, room-camera mp4 paths. Backend sim needs a sim worker (S2R_SIM_WORKER); without one the job fails with "
      "sim_unavailable.", DryRunTaskIn, StartedOut)
def dry_run_task(inputs: DryRunTaskIn) -> StartedOut:
    _require_task(inputs.task)
    try:
        task = fresh_task(inputs.task)
    except (ConfigError, GenerationError, ValueError, TypeError, KeyError) as exc:
        raise ValidationFailed(f"Task {inputs.task!r} does not load: {exc}", {"task": inputs.task}) from None
    name, folder = pick_scene(task, inputs.scene)
    with scene_env(folder):
        from core.scenes import load_scene

        ids = {a.id for a in load_scene(name).arms}
    missing = sorted(_needed_arms(task) - ids)
    if missing:
        raise ValidationFailed(f"Task {inputs.task!r} needs arm(s) {missing} that scene {name!r} does not have "
                               f"(arms: {sorted(ids)})", {"task": inputs.task, "scene": name})
    store = JobStore()
    job_id = store.new_id()
    params = {"backend": inputs.backend, "task": inputs.task, "scene": name, "scene_dir": str(folder),
              "episodes": inputs.episodes, "seed": inputs.seed, "video_dir": str(shared_dir(store, job_id) / "videos")}
    job = store.start("dry_run", params, job_id=job_id)
    return StartedOut(job_id=job["id"], kind="dry_run", state=job["state"], backend=inputs.backend,
                      log_path=job["log_path"])
