"""Stage DAG of a task: which arm owns a stage and which stages must be satisfied first.

A v4 ``[task.stages].order`` is the special case of a chain on a single arm (``StageGraph.from_chain``).
No Isaac, no torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.generate.errors import ConfigError

_NODE_KEYS = {"arm", "after"}


@dataclass(frozen=True)
class StageNode:
    """One stage: the (resolved) arm id that works on it (None = unspecified, one-arm task) and its prerequisites."""
    name: str
    arm: str | None = None
    after: tuple[str, ...] = ()


class StageGraph:
    """Validated stage DAG. ``order`` is the deterministic topological order, stable by declaration order."""

    def __init__(self, nodes: Sequence[StageNode], *, gated: bool = True):
        nodes = tuple(nodes)
        names = [node.name for node in nodes]
        if len(set(names)) != len(names):
            raise ConfigError("Duplicate stages")
        known = set(names)
        for node in nodes:
            for stage in node.after:
                if stage not in known:
                    raise ConfigError(f"stage_graph.{node.name}.after names unknown stage {stage!r}")
                if stage == node.name:
                    raise ConfigError(f"stage_graph.{node.name}.after contains itself (cycle)")
        self._nodes = {node.name: node for node in nodes}
        #: True for ``[task.stage_graph]`` graphs: a stage only latches once its prerequisites have latched.
        #: False for v4 chains, whose latching semantics are kept bit-for-bit.
        self.gated = bool(gated)
        self.order = self._toposort(nodes)
        self._index = {name: i for i, name in enumerate(self.order)}
        self._ancestors: dict[str, frozenset[str]] = {}
        for name in self.order:
            found = set()
            for parent in self._nodes[name].after:
                found.add(parent)
                found |= self._ancestors[parent]
            self._ancestors[name] = frozenset(found)

    @staticmethod
    def _toposort(nodes):
        remaining = {node.name: set(node.after) for node in nodes}
        order: list[str] = []
        while remaining:
            ready = next((node.name for node in nodes if node.name in remaining and not remaining[node.name]), None)
            if ready is None:
                stuck = [node.name for node in nodes if node.name in remaining]
                raise ConfigError(f"stage_graph has a dependency cycle among {stuck}")
            order.append(ready)
            del remaining[ready]
            for pending in remaining.values():
                pending.discard(ready)
        return tuple(order)

    # construction -------------------------------------------------------------------------------------------

    @classmethod
    def from_chain(cls, order: Sequence[str], arm: str | None = None) -> StageGraph:
        """The v4 ``[task.stages].order`` as a single-arm chain."""
        order = tuple(order)
        return cls([StageNode(name, arm, (order[i - 1],) if i else ()) for i, name in enumerate(order)],
                   gated=False)

    @classmethod
    def from_tables(cls, tables, *, check_names, arm_roles: Mapping[str, str] | None = None) -> StageGraph:
        """Build from ``[task.stage_graph.<stage>]`` tables.

        ``arm`` is "@role" or an arm id (required when the task declares ``arm_roles``); ``after`` defaults to [].
        Every stage needs a ``[task.checks.<stage>]`` (``check_names``).
        """
        from core.tasks.base import validate_arm_ref

        arm_roles = dict(arm_roles or {})
        if not isinstance(tables, Mapping) or not tables:
            raise ConfigError("task.stage_graph must be a non-empty table of [task.stage_graph.<stage>] tables")
        nodes = []
        for name, table in tables.items():
            where = f"stage_graph.{name}"
            if not isinstance(name, str) or not name:
                raise ConfigError("stage_graph stage names must be non-empty strings")
            if not isinstance(table, Mapping):
                raise ConfigError(f"{where} must be a table")
            unknown = set(table) - _NODE_KEYS
            if unknown:
                raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed {sorted(_NODE_KEYS)}")
            arm = table.get("arm")
            if arm is None:
                if arm_roles:
                    raise ConfigError(f"{where}.arm is required when [task.arm_roles] is declared")
            else:
                validate_arm_ref(arm, arm_roles, f"{where}.arm")
                arm = arm_roles[arm[1:]] if arm.startswith("@") else arm
            after = table.get("after", [])
            if not isinstance(after, list) or not all(isinstance(item, str) for item in after):
                raise ConfigError(f"{where}.after must be a list of stage names")
            if len(set(after)) != len(after):
                raise ConfigError(f"{where}.after has duplicates")
            if name not in check_names:
                raise ConfigError(f"{where}: stage has no [task.checks.{name}]")
            nodes.append(StageNode(name, arm, tuple(after)))
        return cls(nodes, gated=True)

    # queries ------------------------------------------------------------------------------------------------

    def node(self, stage: str) -> StageNode:
        return self._nodes[stage]

    def index(self, stage: str) -> int:
        return self._index[stage]

    def arm_of(self, stage: str) -> str | None:
        return self._nodes[stage].arm

    def after(self, stage: str) -> tuple[str, ...]:
        return self._nodes[stage].after

    def ancestors(self, stage: str) -> frozenset[str]:
        return self._ancestors[stage]

    def sinks(self) -> tuple[str, ...]:
        """Stages nothing depends on, in topological order."""
        used = {parent for node in self._nodes.values() for parent in node.after}
        return tuple(name for name in self.order if name not in used)

    def arms(self) -> tuple[str | None, ...]:
        """Distinct arms in order of first appearance in ``order`` (None = unspecified one-arm)."""
        return tuple(dict.fromkeys(self._nodes[name].arm for name in self.order))

    def stages_for(self, arm: str | None) -> tuple[str, ...]:
        return tuple(name for name in self.order if self._nodes[name].arm == arm)

    def sync_points(self) -> tuple[str, ...]:
        """Stages whose prerequisites sit on 2+ different arms, or on an arm other than their own."""
        result = []
        for name in self.order:
            node = self._nodes[name]
            arms = {self._nodes[parent].arm for parent in node.after}
            if len(arms) >= 2 or (arms and arms != {node.arm}):
                result.append(name)
        return tuple(result)

    def is_parallel(self, a: str, b: str) -> bool:
        """True when neither stage is (transitively) a prerequisite of the other."""
        return a != b and a not in self._ancestors[b] and b not in self._ancestors[a]

    def parallel_groups(self) -> tuple[tuple[str, ...], ...]:
        """Connected components (size >= 2) of the 'is parallel' relation, each in topological order."""
        seen: set[str] = set()
        groups = []
        for start in self.order:
            if start in seen:
                continue
            group, stack = set(), [start]
            while stack:
                current = stack.pop()
                if current in group:
                    continue
                group.add(current)
                stack.extend(other for other in self.order if other not in group and self.is_parallel(current, other))
            seen |= group
            if len(group) > 1:
                groups.append(tuple(name for name in self.order if name in group))
        return tuple(groups)

    def ready(self, satisfied) -> list[str]:
        """Not-yet-satisfied stages whose prerequisites are all satisfied, in topological order."""
        satisfied = set(satisfied)
        return [name for name in self.order
                if name not in satisfied and all(parent in satisfied for parent in self._nodes[name].after)]

    def reached(self, flags: Mapping[str, bool]) -> set[str]:
        """Stages that are flagged and have every prerequisite reached (a chain: the flagged prefix)."""
        done: set[str] = set()
        for name in self.order:
            if flags[name] and all(parent in done for parent in self._nodes[name].after):
                done.add(name)
        return done

    def __eq__(self, other):
        return isinstance(other, StageGraph) and self._nodes == other._nodes and self.order == other.order

    def __hash__(self):
        return hash(tuple(self._nodes.values()))

    def __repr__(self):
        return f"StageGraph({list(self._nodes.values())!r})"
