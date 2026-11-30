from __future__ import annotations

import math as _math
import os
import re as _re
import string as _string
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Mapping as _Mapping, Sequence as _Sequence
from dataclasses import dataclass, field, replace as _replace
from pathlib import Path
from types import MappingProxyType as _MappingProxyType
from typing import Any

import numpy as np

from core.generate.errors import ConfigError as _ConfigError
from core.paths import repo_dir
from core.tasks.stage_graph import StageGraph

TASK_NAME = os.environ.get("S2R_TASK", "pick_place_cube")
TASK_PACKAGE = "s2r_tasks"


def tasks_dir() -> Path:
    configured = os.environ.get("S2R_TASKS_DIR")
    return Path(configured) if configured else repo_dir("tasks")


def available_tasks() -> list[str]:
    return sorted(p.name for p in tasks_dir().iterdir() if (p / "task.toml").is_file())


def gym_id(task: str, variant: str) -> str:
    return f"S2R-{task}-{variant}"


def _target(path: Path, key: str, target: Any) -> str:
    if target == "generic":
        return target
    if not isinstance(target, str) or target.count(":") != 1:
        raise ValueError(f"{path}: {key} must be 'module:function', got {target!r}")
    return target


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def from_lists(cls, position, quat_xyzw=(0.0, 0.0, 0.0, 1.0)) -> Pose:
        return cls(tuple(float(v) for v in position), tuple(float(v) for v in quat_xyzw))


@dataclass(frozen=True)
class StepState:
    objects: dict[str, Pose]
    ee: Pose
    gripper: float
    signals: dict[str, bool] = field(default_factory=dict)
    tcp: Pose | None = None
    joints: _Mapping[str, float] | None = None
    arm_tcp: _Mapping[str, Pose] | None = None      # arm id -> TCP pose (scene frame); two-arm scenes


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    usd: Path | None = None
    size: tuple[float, float, float] | None = None
    rigid: bool = True
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_euler_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0)
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_toml(cls, name: str, table: dict[str, Any], task_dir: Path) -> ObjectSpec:
        table = dict(table)
        usd = table.pop("usd", None)
        size = table.pop("size", None)
        if usd is None and size is None:
            raise ValueError(f"Task object {name!r} needs either usd or size")
        if usd is not None and not (task_dir / usd).is_file():
            raise FileNotFoundError(f"Task object {name!r}: {task_dir / usd} does not exist")
        return cls(
            name=name,
            usd=(task_dir / usd).resolve() if usd is not None else None,
            size=tuple(float(v) for v in size) if size is not None else None,
            rigid=bool(table.pop("rigid", True)),
            position=tuple(float(v) for v in table.pop("position", (0.0, 0.0, 0.0))),
            rotation_euler_degrees=tuple(float(v) for v in table.pop("rotation_euler_degrees", (0.0, 0.0, 0.0))),
            params=table,
        )


@dataclass(frozen=True)
class ObjectSetSpec:
    name: str
    prefix: str
    count_max: int
    template: ObjectSpec

    def slot_names(self) -> tuple[str, ...]:
        return tuple(f"{self.prefix}_{i}" for i in range(self.count_max))


@dataclass(frozen=True)
class HoldoutSpec:
    colors: tuple[str, ...] = ()
    counts: tuple[int, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "colors", tuple(self.colors))
        object.__setattr__(self, "counts", tuple(self.counts))


class _Palette(_Mapping):
    def __init__(self, values):
        self._values = _MappingProxyType(dict(values))

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __getitem__(self, key):
        value = self._values[key]
        if isinstance(value, str):
            from core.scenes import load_setup
            value = load_setup()["object_materials"][value.removeprefix("from_setup:")]["color"]
        return tuple(float(c) for c in value)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    task_dir: Path
    instruction: str
    variants: dict[str, str]
    default_variant: str
    objects: dict[str, ObjectSpec]
    raw: dict[str, Any]
    object_sets: dict[str, ObjectSetSpec] = field(default_factory=dict)
    palette: _Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    holdout: HoldoutSpec = field(default_factory=HoldoutSpec)
    instruction_templates: tuple[str, ...] = field(default_factory=tuple)
    arm_roles: dict[str, str] = field(default_factory=dict)
    points: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    mode_object_set = None

    def __post_init__(self):
        if not isinstance(self.palette, _Palette):
            object.__setattr__(self, "palette", _Palette(self.palette))

    def entry_point(self, variant: str) -> str:
        if variant not in self.variants:
            raise KeyError(f"Task {self.name!r} has no variant {variant!r}; choices: {sorted(self.variants)}")
        target = self.variants[variant]
        if target == "generic":
            return f"sim.envs.generic_task_cfg:apply_{variant}"
        return f"{TASK_PACKAGE}.{self.name}.{target}"

    def all_variants(self) -> list[str]:
        return list(self.variants)


@dataclass(frozen=True)
class _ModeTaskSpec(TaskSpec):
    mode_object_set: str = field(kw_only=True)


def load_task_spec(name: str | None = None) -> TaskSpec:
    name = name or TASK_NAME
    task_dir = tasks_dir() / name
    path = task_dir / "task.toml"
    if not path.is_file():
        raise FileNotFoundError(f"No task.toml for task {name!r}; available: {available_tasks()}")
    with open(path, "rb") as handle:
        table = tomllib.load(handle).get("task", {})
    if table.get("name", name) != name:
        raise ValueError(f"{path}: [task] name = {table['name']!r} but the folder is {name!r}")

    variants = {key: _target(path, f"[task.variants] {key}", value) for key, value in table.get("variants", {}).items()}
    if not variants:
        raise ValueError(f"{path}: [task.variants] needs at least one variant (e.g. teleop)")
    default_variant = table.get("default_variant", next(iter(variants)))
    if default_variant not in variants:
        raise ValueError(f"{path}: default_variant {default_variant!r} is not in [task.variants]")

    spec = TaskSpec(
        name=name,
        task_dir=task_dir,
        instruction=table.get("instruction", name.replace("_", " ")),
        variants=variants,
        default_variant=default_variant,
        objects={key: ObjectSpec.from_toml(key, value, task_dir) for key, value in table.get("objects", {}).items()},
        raw=table,
    )
    return _load_v2(spec)


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _failure_rules(raw):
    table = raw.get("failures", {})
    if not isinstance(table, dict):
        raise _ConfigError("task.failures must be a table")
    rules = table.get("rules", [])
    if not isinstance(rules, list):
        raise _ConfigError("failure rules must be a list")
    result = []
    for rule in rules:
        if (not isinstance(rule, dict) or set(rule) - {"name", "if", "unless"}
                or not isinstance(rule.get("name"), str)
                or not _strings(rule.get("if", [])) or not _strings(rule.get("unless", []))):
            raise _ConfigError("Invalid failure rule")
        result.append(FailureRule(rule["name"], tuple(rule.get("if", ())), tuple(rule.get("unless", ()))))
    if result and (result[-1].if_ or result[-1].unless):
        raise _ConfigError("The last failure rule must be unconditional")
    return tuple(result)


def validate_njmax(value):
    if type(value) is not int or value <= 0:
        raise _ConfigError("physics.njmax must be a positive integer")
    return value


_ARM_ID = _re.compile(r"[a-z][a-z0-9_]*\Z")


def _parse_arm_roles(table):
    """``[task.arm_roles]``: role (identifier) -> arm id string."""
    roles = table.get("arm_roles", {})
    if not isinstance(roles, dict):
        raise _ConfigError("task.arm_roles must be a table of role = \"arm id\"")
    for role, arm_id in roles.items():
        if not isinstance(role, str) or not role.isidentifier():
            raise _ConfigError(f"arm role name must be an identifier: {role!r}")
        if not isinstance(arm_id, str) or not _ARM_ID.match(arm_id):
            raise _ConfigError(f"arm_roles.{role} must be an arm id string, got {arm_id!r}")
    return dict(roles)


def _parse_points(table):
    """``[task.points]``: name -> [x, y, z] in the scene frame, referenced as ``"@points.<name>"``."""
    points = table.get("points", {})
    if not isinstance(points, dict):
        raise _ConfigError("task.points must be a table of name = [x, y, z]")
    result = {}
    for name, value in points.items():
        if (not isinstance(name, str) or not name.isidentifier() or not isinstance(value, list) or len(value) != 3
                or not all(type(v) in (int, float) and _math.isfinite(v) for v in value)):
            raise _ConfigError(f"points.{name} must be three finite numbers [x, y, z] (metres, scene frame)")
        result[name] = tuple(float(v) for v in value)
    return result


def validate_arm_ref(ref, arm_roles, where="arm"):
    """An arm reference is ``"@role"`` (declared in ``[task.arm_roles]``) or a literal arm id."""
    if not isinstance(ref, str):
        raise _ConfigError(f"{where} must be \"@role\" or an arm id string, got {ref!r}")
    if ref.startswith("@"):
        if ref[1:] not in arm_roles:
            raise _ConfigError(f"{where} {ref!r} is not a role declared in [task.arm_roles] {sorted(arm_roles)}")
    elif not _ARM_ID.match(ref):
        raise _ConfigError(f"{where} {ref!r} is not an arm id")


def resolve_arm(task_spec, ref, scene_config=None):
    """Arm id for ``ref`` (``"@role"``, a literal arm id or None = the scene's first arm).

    ``scene_config`` defaults to the selected scene; the id must be one of its arms.
    """
    if scene_config is None:
        from core.scenes import load_scene
        scene_config = load_scene()
    ids = [arm.id for arm in scene_config.arms]
    if ref is None:
        return ids[0]
    validate_arm_ref(ref, task_spec.arm_roles)
    arm_id = task_spec.arm_roles[ref[1:]] if ref.startswith("@") else ref
    if arm_id not in ids:
        raise _ConfigError(f"task {task_spec.name!r}: arm {arm_id!r} (from {ref!r}) is not in scene "
                           f"'{scene_config.name}' arms {ids}")
    return arm_id


def _validate_extras(table):
    physics = table.get("physics", {})
    if isinstance(physics, dict) and "njmax" in physics:
        validate_njmax(physics["njmax"])
    teleop = table.get("teleop", {})
    if not isinstance(teleop, dict) or teleop.keys() - {"slot_colors"}:
        raise _ConfigError("task.teleop only accepts slot_colors")
    if teleop.get("slot_colors", "palette") != "palette":
        raise _ConfigError("task.teleop.slot_colors must be 'palette'")
    if "slot_colors" in teleop and not table.get("palette"):
        raise _ConfigError("task.teleop.slot_colors = 'palette' needs a [task.palette]")
    sensors = table.get("contact_sensors", {})
    if not isinstance(sensors, dict):
        raise _ConfigError("task.contact_sensors must be a table")
    for name, entry in sensors.items():
        if (not isinstance(name, str) or not name.isidentifier() or not isinstance(entry, dict)
                or entry.keys() != {"link"} or not isinstance(entry["link"], str) or not entry["link"]):
            raise _ConfigError(f"Invalid contact sensor: {name}")


def _load_v2(spec):
    from core.tasks.sampling import _validate_start

    table, objects = spec.raw, dict(spec.objects)
    try:
        sets = {}
        names = set(objects)
        set_tables = table.get("object_sets", {})
        if not isinstance(set_tables, dict) or names.intersection(set_tables):
            raise _ConfigError("Object and set names must be distinct")
        names.update(set_tables)
        for name, data in set_tables.items():
            data = dict(data)
            prefix, count = data.pop("prefix", name), data.pop("count_max", None)
            if type(count) is not int or count < 1 or not isinstance(prefix, str) or not prefix:
                raise _ConfigError("Object set needs a prefix and integer count_max >= 1")
            oset = ObjectSetSpec(name, prefix, count, ObjectSpec.from_toml(name, data, spec.task_dir))
            sets[name] = oset
            for i, slot in enumerate(oset.slot_names()):
                if slot in names:
                    raise _ConfigError(f"Object name clash: {slot}")
                names.add(slot)
                objects[slot] = _replace(oset.template, name=slot,
                                         params={**oset.template.params, "set": name, "slot": i})
        palette = {}
        for name, value in table.get("palette", {}).items():
            if isinstance(value, str) and value.startswith("from_setup:") and value.removeprefix("from_setup:"):
                palette[name] = value
            elif (isinstance(value, list) and len(value) == 3
                  and all(type(c) in (int, float) and _math.isfinite(c) and 0 <= c <= 1 for c in value)):
                palette[name] = tuple(float(c) for c in value)
            else:
                raise _ConfigError(f"Invalid palette colour: {name}")
        roles = dict(table.get("roles", {}))
        for target in roles.values():
            if not isinstance(target, str) or target not in set(spec.objects) | set(sets):
                raise _ConfigError(f"Role must name a plain object or set: {target}")
        holdout = table.get("holdout", {})
        if (not isinstance(holdout, dict) or set(holdout) - {"colors", "counts"}
                or not _strings(holdout.get("colors", []))
                or not isinstance(holdout.get("counts", []), list)
                or any(type(c) is not int for c in holdout.get("counts", []))):
            raise _ConfigError("Invalid holdout table")
        templates = ()
        if "instruction_template" in table:
            texts = table["instruction_template"].get("texts")
            if not _strings(texts) or not texts:
                raise _ConfigError("instruction_template.texts must be non-empty strings")
            allowed = {f"{role}.{part}" for role in roles for part in ("color", "name")}
            allowed.update(f"goal.{key}" for key in table.get("start", {}).get("goal", {}))
            for text in texts:
                for _, key, fmt, conversion in _string.Formatter().parse(text):
                    if key is not None and (key not in allowed or fmt or conversion):
                        raise _ConfigError(f"Invalid instruction placeholder: {key}")
            templates = tuple(texts)
        _failure_rules(table)
        _validate_extras(table)
        arm_roles = _parse_arm_roles(table)
        points = _parse_points(table)
        for name, place in table.get("start", {}).get("place", {}).items():
            if isinstance(place, dict) and "arm" in place:
                validate_arm_ref(place["arm"], arm_roles, f"start.place.{name}.arm")
        result = _replace(spec, objects=objects, object_sets=sets, palette=_Palette(palette), roles=roles,
                          arm_roles=arm_roles, points=points,
                          holdout=HoldoutSpec(tuple(holdout.get("colors", ())), tuple(holdout.get("counts", ()))),
                          instruction_templates=templates)
        _validate_start(result)
        return result
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        if isinstance(exc, _ConfigError):
            raise
        raise _ConfigError(f"{spec.task_dir}: {exc}") from exc


def load_mode_spec(spec, table, count):
    """Compile a mode/count combination using the shared task definitions."""
    if len(spec.object_sets) != 1:
        raise _ConfigError("Task modes require one shared object set")
    raw = {key: value for key, value in spec.raw.items() if key != "modes"}
    raw.update({key: value for key, value in table.items() if key not in ("weight", "count", "by_count")})
    raw.update(table.get("by_count", {}).get(str(count), {}))
    raw["start"] = {**spec.raw.get("start", {}), "count": [count, count]}
    original = {name: obj for name, obj in spec.objects.items() if "set" not in obj.params}
    return _load_v2(_ModeTaskSpec(spec.name, spec.task_dir, spec.instruction, spec.variants,
                                  spec.default_variant, original, raw, mode_object_set=next(iter(spec.object_sets))))


def _freeze_value(value):
    if isinstance(value, _Mapping):
        return _MappingProxyType({key: _freeze_value(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class CheckContext:
    roles: _Mapping[str, str]
    start: _Mapping[str, Pose]
    goal: _Mapping[str, Any]
    objects: _Mapping[str, ObjectSpec]
    active: frozenset[str]
    arm_roles: _Mapping[str, str] = field(default_factory=dict)
    points: _Mapping[str, tuple] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("roles", "start", "objects", "arm_roles", "points"):
            object.__setattr__(self, name, _MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "goal", _freeze_value(self.goal))
        object.__setattr__(self, "active", frozenset(self.active))

    @classmethod
    def from_spec(cls, spec, task_spec) -> CheckContext:
        return cls(spec.roles, {name: state.pose for name, state in spec.objects.items()}, spec.goal,
                   episode_objects(task_spec, spec), frozenset(name for name, state in spec.objects.items() if state.active),
                   getattr(task_spec, "arm_roles", {}), getattr(task_spec, "points", {}))


def episode_objects(task_spec, spec):
    """Return object definitions with the sizes drawn for this episode."""
    objects = dict(task_spec.objects)
    for name, state in spec.objects.items():
        if state.size is not None:
            objects[name] = _replace(objects[name], size=state.size)
    return objects


@dataclass(frozen=True)
class FailureRule:
    name: str
    if_: tuple[str, ...] = ()
    unless: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "if_", tuple(self.if_))
        object.__setattr__(self, "unless", tuple(self.unless))


@dataclass(frozen=True)
class Outcome:
    success: bool
    failure_mode: str | None
    furthest_stage: str | None
    failure_arm: str | None = None       # stage-graph tasks: arm of the earliest unsatisfied stage
    failure_stage: str | None = None     # stage-graph tasks: the earliest unsatisfied stage (topological order)


class StageTracker:
    def __init__(self, stages: _Sequence[str], hold_until: _Mapping[str, str] = {}, *, hold_grace_steps: int = 0,
                 latch_checks: _Sequence[str] = (), graph: StageGraph | None = None):
        if graph is None:
            graph = StageGraph.from_chain(stages)
        elif tuple(stages) != graph.order:
            raise ValueError("stages must equal the stage graph's topological order")
        self._graph = graph
        self._stages, self._hold = tuple(stages), dict(hold_until)
        if graph.gated and self._hold:
            raise ValueError("hold_until is not supported with [task.stage_graph]")
        if any(s not in self._stages or h not in self._stages for s, h in self._hold.items()):
            raise ValueError("hold_until must name known stages")
        if type(hold_grace_steps) is not int or hold_grace_steps < 0:
            raise ValueError("hold_grace_steps must be a nonnegative integer")
        self._hold_grace_steps = hold_grace_steps
        self._hold_misses = dict.fromkeys(self._stages, 0)
        self._ever = dict.fromkeys(self._stages, False)
        self._evidence = dict.fromkeys(latch_checks, False)
        self._current = dict(self._ever)
        self._frame = 0
        self.stage_index = self.furthest_index = -1
        self.regressions: list[tuple[int, str]] = []

    def update(self, checks):
        from core.generate.protocols import StageProgress

        for stage in self._stages:
            value = bool(checks.get(stage, False))
            if self._graph.gated:      # a graph stage latches only after all of its prerequisites latched
                parents = self._graph.after(stage)
                self._ever[stage] |= value and all(self._ever[p] for p in parents)
                self._current[stage] |= value and all(self._current[p] for p in parents)
                continue
            self._ever[stage] |= value
            self._current[stage] |= value
        for name in self._evidence:
            self._evidence[name] |= bool(checks.get(name, False))
        regressed = None
        for i, stage in enumerate(self._stages):
            hold = self._hold.get(stage)
            if hold is None or not self._current[stage] or checks.get(stage, False) or self._current[hold]:
                self._hold_misses[stage] = 0
                continue
            self._hold_misses[stage] += 1
            if self._hold_misses[stage] <= self._hold_grace_steps:
                continue
            self._clear_from(i)
            self.regressions.append((self._frame, stage))
            regressed = stage
            break
        self.stage_index = self._prefix(self._current)
        self.furthest_index = self._prefix(self._ever)
        result = StageProgress(self._frame, self.stage_index, self.furthest_index,
                               {key: bool(value) for key, value in checks.items()}, regressed)
        self._frame += 1
        return result

    def _prefix(self, flags):
        reached = self._graph.reached(flags)
        return max((self._graph.index(stage) for stage in reached), default=-1)

    def rewind_from(self, stage: str) -> None:
        index = self._stages.index(stage)
        if index <= self.stage_index:
            self._clear_from(index)
            self.stage_index = index - 1

    def _clear_from(self, index: int) -> None:
        for stage in self._stages[index:]:
            self._current[stage] = False
            self._hold_misses[stage] = 0

    def flags(self) -> dict[str, bool]:
        return {**self._ever, **self._evidence}

    @property
    def furthest_stage(self) -> str | None:
        return self._stages[self.furthest_index] if self.furthest_index >= 0 else None

    @property
    def graph(self) -> StageGraph:
        return self._graph

    @property
    def furthest_by_arm(self) -> dict[str | None, str | None]:
        """Arm -> last stage (topological order) of that arm that latched with all its prerequisites."""
        reached = self._graph.reached(self._ever)
        return {arm: next((s for s in reversed(self._graph.stages_for(arm)) if s in reached), None)
                for arm in self._graph.arms()}

    def earliest_unsatisfied(self) -> str | None:
        """First stage in topological order that never latched with all its prerequisites."""
        reached = self._graph.reached(self._ever)
        return next((stage for stage in self._stages if stage not in reached), None)


class Task(ABC):
    def __init__(self, spec: TaskSpec):
        self.spec = spec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def instruction(self) -> str:
        return self.spec.instruction

    def for_episode(self, spec):
        return self

    def episode_tasks(self):
        return (self,)

    @property
    def max_episode_steps(self):
        return max(task.spec.raw.get("expert", {}).get("max_steps", 600) for task in self.episode_tasks())

    def gym_id(self, variant: str | None = None) -> str:
        variant = variant or self.spec.default_variant
        self.spec.entry_point(variant)
        return gym_id(self.name, variant)

    @property
    @abstractmethod
    def stages(self) -> tuple[str, ...]:
        ...

    def sample_start(self, rng: np.random.Generator) -> dict[str, Pose]:
        from core.tasks.sampling import _uses_workspace, validate_workspace

        workspace = None
        if _uses_workspace(self.spec.raw.get("start", {})):
            from core.arms.spec import load_arm_spec
            workspace = validate_workspace(load_arm_spec()[0].get("workspace"))
        return {name: state.pose for name, state in self.sample_episode_start(rng, workspace=workspace).objects.items()
                if state.active}

    def sample_episode_start(self, rng, *, reach_fn=None, home_q=None, joint_limits=None,
                             instruction_rng=None, joint_names=None, arm_joints=None, workspace=None, tcp_fn=None,
                             scene_config=None):
        from core.tasks.sampling import sample_start
        return sample_start(self.spec, rng, reach_fn=reach_fn, home_q=home_q, joint_limits=joint_limits,
                            instruction_rng=instruction_rng, joint_names=joint_names, arm_joints=arm_joints,
                            workspace=workspace, tcp_fn=tcp_fn, scene_config=scene_config)

    def observe_checks(self, state: StepState, ctx: CheckContext) -> dict[str, bool]:
        return self.observe(state)

    def make_tracker(self) -> StageTracker:
        options = self.spec.raw.get("stages", {})
        graph = self.stage_graph
        return StageTracker(graph.order, self.hold_until, hold_grace_steps=options.get("hold_grace_steps", 0),
                            latch_checks=options.get("latch_checks", ()), graph=graph)

    @property
    def stage_graph(self) -> StageGraph:
        """The stage DAG; a v4 task is a single-arm chain over ``stages``."""
        return StageGraph.from_chain(self.stages)

    @property
    def hold_until(self) -> dict[str, str]:
        return dict(self.spec.raw.get("stages", {}).get("hold_until", {}))

    @property
    def failure_rules(self) -> tuple[FailureRule, ...]:
        return _failure_rules(self.spec.raw)

    @property
    def failure_names(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.failure_rules)

    def failure_mode(self, flags: _Mapping[str, bool], holding: bool, success: bool) -> str | None:
        if success:
            return None

        def value(name):
            return bool(holding if name == "holding" else flags.get(name, False))

        for rule in self.failure_rules:
            if all(value(name) for name in rule.if_) and not any(value(name) for name in rule.unless):
                return rule.name
        return None

    def outcome(self, tracker: StageTracker, final_checks: _Mapping[str, bool], final_state: StepState) -> Outcome:
        flags = tracker.flags()
        flags.update({key: bool(value) for key, value in final_checks.items() if key not in flags})
        holding = bool(final_checks.get("holding", final_state.signals.get("holding", False)))
        success = self.is_success(flags)
        if self.spec.raw.get("stages", {}).get("success_requires_final", True):
            success = success and bool(final_checks.get(self.stages[-1], False))
        failure_stage = failure_arm = None
        if tracker.graph.gated and not success:
            failure_stage = tracker.earliest_unsatisfied()
            failure_arm = tracker.graph.arm_of(failure_stage) if failure_stage else None
        return Outcome(success, self.failure_mode(flags, holding, success), tracker.furthest_stage,
                       failure_arm, failure_stage)

    @abstractmethod
    def observe(self, state: StepState) -> dict[str, bool]:
        ...

    def start_from_row(self, row: dict[str, Any]) -> dict[str, Pose]:
        objects = row.get("objects", {})
        missing = set(self.spec.objects) - set(objects)
        if missing:
            raise KeyError(f"Eval-set row is missing objects {sorted(missing)} for task {self.name!r}")
        return {name: Pose.from_lists(value["position"], value.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0)))
                for name, value in objects.items()}

    def is_success(self, flags: dict[str, bool]) -> bool:
        required = self.spec.raw.get("stages", {}).get("success_requires_stages", ())
        graph = self.stage_graph
        finals = graph.sinks() if graph.gated else (self.stages[-1],)
        return all(flags.get(stage, False) for stage in finals) and all(flags.get(stage, False) for stage in required)

    def furthest_stage(self, flags: dict[str, bool]) -> str | None:
        graph = self.stage_graph
        reached = graph.reached({stage: bool(flags.get(stage, False)) for stage in graph.order})
        return next((stage for stage in reversed(graph.order) if stage in reached), None)
