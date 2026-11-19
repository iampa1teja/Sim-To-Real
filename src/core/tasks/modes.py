"""Per-episode selection of TOML task modes."""

from copy import copy
from dataclasses import replace
import math

from core.generate.errors import ConfigError
from core.generate.seeds import rng_for
from core.tasks.base import Task, load_mode_spec
from core.tasks.generic import GenericTask


class ModeTask(Task):
    def __init__(self, spec):
        super().__init__(spec)
        self._modes = {}
        self._weights = []
        required = {"weight", "count", "roles", "instruction_template", "stages", "checks",
                    "expert", "perturbations", "failures"}
        overrides = required - {"weight", "count", "roles", "instruction_template"}
        maximum = next(iter(spec.object_sets.values())).count_max if len(spec.object_sets) == 1 else 0
        tables = spec.raw.get("modes")
        if not isinstance(tables, dict) or not tables:
            raise ConfigError("Expected a nonempty task.modes table")
        for name, table in tables.items():
            if not name or not isinstance(table, dict) or not required <= table.keys() <= required | {"by_count"}:
                raise ConfigError(f"Missing or unknown fields for mode {name}")
            weight, count = table["weight"], table["count"]
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ConfigError(f"Expected a finite nonnegative weight for mode {name}")
            if (not isinstance(count, list) or len(count) != 2 or any(type(n) is not int for n in count)
                    or not 1 <= count[0] <= count[1] <= maximum):
                raise ConfigError(f"Invalid object count for mode {name}")
            allowed = tuple(n for n in range(count[0], count[1] + 1) if n not in spec.holdout.counts)
            by_count = table.get("by_count", {})
            if (not allowed or not isinstance(by_count, dict) or set(by_count) - {str(n) for n in allowed}
                    or any(not isinstance(value, dict) or set(value) - overrides for value in by_count.values())):
                raise ConfigError(f"Invalid count-specific tables for mode {name}")
            self._modes[name] = {n: GenericTask(load_mode_spec(spec, table, n)) for n in allowed}
            self._weights.append(float(weight))
        total = sum(self._weights)
        if not math.isfinite(total) or total <= 0:
            raise ConfigError("Mode weights must have a finite positive sum")
        self._weights = tuple(weight / total for weight in self._weights)

    @property
    def stages(self):
        raise TypeError("Select an episode mode before reading its stages")

    def observe(self, state):
        raise TypeError("Select an episode mode before observing the task")

    def episode_tasks(self):
        return tuple(task for counts in self._modes.values() for task in counts.values())

    def select_start(self, seed, rng):
        names = tuple(self._modes)
        name = names[rng_for(seed, "mode").choice(len(names), p=self._weights)]
        tasks = tuple(self._modes[name].values())
        task = tasks[rng.integers(len(tasks))] if len(tasks) > 1 else tasks[0]
        return name, task

    def for_episode(self, spec):
        count = sum(state.active and name in self.spec.objects
                    and "set" in self.spec.objects[name].params for name, state in spec.objects.items())
        try:
            return self._modes[spec.mode][count]
        except KeyError as exc:
            raise ConfigError(f"Invalid episode mode/count: {spec.mode}/{count}") from exc

    def with_table_height(self, height):
        result = copy(self)
        result._modes = {}
        for name, variants in self._modes.items():
            result._modes[name] = {}
            for count, task in variants.items():
                placed = copy(task)
                raw = task.spec.raw
                placed.spec = replace(task.spec, raw={**raw, "start": {**raw["start"], "table_z_m": height}})
                result._modes[name][count] = placed
        return result
