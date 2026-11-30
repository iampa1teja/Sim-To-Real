"""Inter-arm avoidance for scripted multi-arm experts (V5 R-10).

``InterArmGuard`` sits between the per-arm experts and the environment. Before every control step it sees each
arm's current and commanded joint vector and returns the vector that may be sent:

* proximity: every arm is modelled as spheres on its link origins plus the TCP (``link_radius_m`` each, or the
  per-link ``link_radii``). The clearance of two arms is the smallest sphere surface gap over all inter-arm pairs.
  When the commanded motion would bring it below ``min_distance_m`` (and is worse than now), the lower-priority
  arm is held at its current joint vector for this step; if that is not enough the other arm is held too.
* shared zones: axis-aligned boxes in the scene frame. The first arm whose TCP enters a zone owns it until its
  TCP has left; any other arm whose TCP would enter is held at its current joint vector (the zone boundary).

During a handover the end-effector spheres of two arms must touch, so ``filter(..., handover=True)`` ignores
hand-to-hand pairs (links in ``hand_links`` and the TCP) and does not enforce zone locks.

Pure numpy; no Isaac, no torch, no arm literals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from core.generate.errors import ConfigError

DEFAULT_MIN_DISTANCE_M = 0.06
DEFAULT_LINK_RADIUS_M = 0.04
_GUARD_KEYS = {"min_distance_m", "link_radius_m", "shared_zones", "priority"}


def _vector3(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in value)):
        raise ConfigError(f"{where} must be three finite numbers")
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class ZoneBox:
    """Axis-aligned box in the scene frame."""

    min: tuple[float, float, float]
    max: tuple[float, float, float]

    def __post_init__(self):
        object.__setattr__(self, "min", _vector3(self.min, "zone min"))
        object.__setattr__(self, "max", _vector3(self.max, "zone max"))
        if any(a > b for a, b in zip(self.min, self.max)):
            raise ConfigError("shared zone min must not exceed max")

    def contains(self, point) -> bool:
        p = np.asarray(point, dtype=float)
        return bool(np.all(p >= self.min) and np.all(p <= self.max))


def hand_links_of(arm_spec) -> tuple[str, ...]:
    """Link names of the end effector (ee link and the moving jaw link when the arm declares one)."""
    links = arm_spec["links"]
    return tuple(links[key] for key in ("ee", "moving_jaw") if key in links)


class ArmGeometry:
    """Spheres of one arm: every link origin of ``chain.link_poses(q)`` plus the TCP, in the scene frame."""

    def __init__(self, arm_id, chain, *, radius_m=DEFAULT_LINK_RADIUS_M, link_radii=None, hand_links=()):
        self.arm_id, self.chain = arm_id, chain
        self.radius_m = float(radius_m)
        self.link_radii = dict(link_radii or {})
        self.hand_links = frozenset(hand_links) | {"tcp"}

    def tcp(self, q) -> np.ndarray:
        return np.array(self.chain.fk(q, "tcp")[:3, 3], dtype=float)

    def spheres(self, q):
        """List of ``(name, centre, radius, is_hand)``."""
        result = [(name, np.array(pose[:3, 3], dtype=float), self.link_radii.get(name, self.radius_m),
                   name in self.hand_links) for name, pose in self.chain.link_poses(q).items()]
        result.append(("tcp", self.tcp(q), self.link_radii.get("tcp", self.radius_m), True))
        return result


def pair_clearance(spheres_a, spheres_b, *, ignore_hands=False):
    """Smallest sphere surface gap between two arms as ``(gap, link_a, link_b)``; inf when nothing is compared."""
    best = (math.inf, None, None)
    for name_a, centre_a, radius_a, hand_a in spheres_a:
        for name_b, centre_b, radius_b, hand_b in spheres_b:
            if ignore_hands and hand_a and hand_b:
                continue
            gap = float(np.linalg.norm(centre_a - centre_b)) - radius_a - radius_b
            if gap < best[0]:
                best = (gap, name_a, name_b)
    return best


def min_arm_clearance(geometries: Mapping[str, ArmGeometry], q_by_arm, *, ignore_hands=False):
    """``(gap, arm_a, arm_b)`` of the closest arm pair (inf, None, None for fewer than two arms)."""
    ids = list(geometries)
    spheres = {arm: geometries[arm].spheres(q_by_arm[arm]) for arm in ids}
    best = (math.inf, None, None)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            gap = pair_clearance(spheres[a], spheres[b], ignore_hands=ignore_hands)[0]
            if gap < best[0]:
                best = (gap, a, b)
    return best


class InterArmGuard:
    def __init__(self, min_distance_m=DEFAULT_MIN_DISTANCE_M, shared_zones=(), priority=(), *,
                 link_radius_m=DEFAULT_LINK_RADIUS_M, link_radii=None):
        if not (isinstance(min_distance_m, (int, float)) and math.isfinite(min_distance_m) and min_distance_m >= 0):
            raise ConfigError("min_distance_m must be a nonnegative number")
        if not (isinstance(link_radius_m, (int, float)) and math.isfinite(link_radius_m) and link_radius_m >= 0):
            raise ConfigError("link_radius_m must be a nonnegative number")
        self.min_distance_m = float(min_distance_m)
        self.link_radius_m = float(link_radius_m)
        self.link_radii = dict(link_radii or {})
        self.zones = tuple(zone if isinstance(zone, ZoneBox) else ZoneBox(zone["min"], zone["max"])
                           for zone in shared_zones)
        self.priority = tuple(priority)
        self._geometry: dict[str, ArmGeometry] = {}
        self.reset()

    # setup ---------------------------------------------------------------------------------------------

    def bind(self, chains: Mapping[str, object], hand_links: Mapping[str, Sequence[str]] | None = None):
        """Attach one kinematic chain per arm (scene-frame ``link_poses`` / ``fk``); returns self."""
        hand_links = hand_links or {}
        self._geometry = {arm: ArmGeometry(arm, chain, radius_m=self.link_radius_m, link_radii=self.link_radii,
                                           hand_links=hand_links.get(arm, ()))
                          for arm, chain in chains.items()}
        unknown = [arm for arm in self.priority if arm not in self._geometry]
        if unknown:
            raise ConfigError(f"guard priority names unknown arm(s) {unknown}")
        self._order = tuple(self.priority) + tuple(arm for arm in self._geometry if arm not in self.priority)
        return self

    def reset(self):
        self.locks: dict[int, str] = {}
        self.interventions = 0
        self.events: list[dict] = []
        self.by_arm: dict[str, int] = {}
        self._step = 0

    @property
    def geometries(self) -> dict[str, ArmGeometry]:
        return dict(self._geometry)

    def info(self) -> dict:
        return dict(guard_interventions=self.interventions, guard_by_arm=dict(self.by_arm),
                    guard_events=[dict(event) for event in self.events])

    # queries -------------------------------------------------------------------------------------------

    def clearance(self, q_by_arm, *, ignore_hands=False) -> float:
        return min_arm_clearance(self._geometry, q_by_arm, ignore_hands=ignore_hands)[0]

    def _hold(self, out, current, arm, reason):
        out[arm] = np.array(current[arm], dtype=float)
        self.interventions += 1
        self.by_arm[arm] = self.by_arm.get(arm, 0) + 1
        self.events.append(dict(step=self._step, arm=arm, reason=reason))

    # the control-step filter ---------------------------------------------------------------------------

    def filter(self, current: Mapping[str, np.ndarray], commanded: Mapping[str, np.ndarray], *, handover=False):
        """Joint vectors (per arm) that may be sent this step; arms that had to yield get their ``current``."""
        if len(self._geometry) < 2:
            self._step += 1
            return {arm: np.array(q, dtype=float) for arm, q in commanded.items()}
        out = {arm: np.array(commanded[arm], dtype=float) for arm in self._order}
        held: set[str] = set()
        if not handover:
            for index, zone in enumerate(self.zones):
                owner = self.locks.get(index)
                if owner is not None and not zone.contains(self._geometry[owner].tcp(current[owner])) \
                        and not zone.contains(self._geometry[owner].tcp(out[owner])):
                    del self.locks[index]
                    owner = None
                for arm in self._order:
                    geometry = self._geometry[arm]
                    inside_now = zone.contains(geometry.tcp(current[arm]))
                    inside_next = zone.contains(geometry.tcp(out[arm]))
                    if owner is None:
                        if inside_now or inside_next:
                            owner = self.locks[index] = arm
                    elif owner != arm and inside_next and not inside_now:
                        self._hold(out, current, arm, f"zone:{index}")
                        held.add(arm)
        for _ in range(len(self._geometry)):
            gap, a, b = min_arm_clearance(self._geometry, out, ignore_hands=handover)
            if gap >= self.min_distance_m:
                break
            if gap >= min_arm_clearance(self._geometry, current, ignore_hands=handover)[0] - 1e-9:
                break
            lower, higher = (a, b) if self._order.index(a) > self._order.index(b) else (b, a)
            target = lower if lower not in held else higher
            if target in held:
                break
            self._hold(out, current, target, f"proximity:{a}/{b}")
            held.add(target)
        self._step += 1
        return out


def guard_from_config(table, *, arm_roles: Mapping[str, str] | None = None) -> InterArmGuard:
    """Build a guard from ``[task.expert.guard]`` (None / {} = defaults). Priority entries are "@role" or arm ids."""
    table = {} if table is None else table
    if not isinstance(table, Mapping) or set(table) - _GUARD_KEYS:
        raise ConfigError(f"expert.guard accepts only {sorted(_GUARD_KEYS)}")
    roles = dict(arm_roles or {})

    def arm(ref):
        if not isinstance(ref, str):
            raise ConfigError("guard priority entries must be strings")
        if ref.startswith("@"):
            if ref[1:] not in roles:
                raise ConfigError(f"guard priority {ref!r} is not a declared arm role")
            return roles[ref[1:]]
        return ref

    zones = table.get("shared_zones", [])
    if not isinstance(zones, (list, tuple)) or not all(isinstance(z, Mapping) and set(z) == {"min", "max"}
                                                       for z in zones):
        raise ConfigError("guard shared_zones must be a list of {min = [x, y, z], max = [x, y, z]} tables")
    priority = table.get("priority", [])
    if not isinstance(priority, (list, tuple)):
        raise ConfigError("guard priority must be a list")
    return InterArmGuard(table.get("min_distance_m", DEFAULT_MIN_DISTANCE_M),
                         tuple(ZoneBox(z["min"], z["max"]) for z in zones), tuple(arm(p) for p in priority),
                         link_radius_m=table.get("link_radius_m", DEFAULT_LINK_RADIUS_M))
