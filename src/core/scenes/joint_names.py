"""Joint names of a scene: each arm's arm.toml names with the arm's prefix (no Isaac imports)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.generate.errors import ConfigError
from core.scenes.config import SceneConfig


def _duplicates(names: list[str]) -> list[str]:
    seen: set[str] = set()
    return sorted({n for n in names if n in seen or seen.add(n)})


def arm_joint_names(config: SceneConfig, arm_specs: Mapping[str, Mapping[str, Any]] | None = None
                    ) -> list[tuple[str, list[str], list[str]]]:
    """``[(arm_id, usd_names, lerobot_names)]`` with the arm's prefix applied.

    ``arm_specs`` maps arm type -> parsed arm spec; by default each is read with ``load_arm_spec(type)``.
    """
    from core.arms.spec import load_arm_spec

    rows = []
    for arm in config.arms:
        spec = arm_specs[arm.type] if arm_specs is not None else load_arm_spec(arm.type)[0]
        usd = [arm.prefix + name for name in spec["joints"]["names"]]
        lerobot = [arm.prefix + name for name in spec["lerobot"]["names"]]
        if len(usd) != len(lerobot):
            raise ConfigError(f"arm type '{arm.type}': [arm.joints] names and [arm.lerobot] names differ in length")
        rows.append((arm.id, usd, lerobot))
    return rows


def scene_joint_names(config: SceneConfig, arm_specs: Mapping[str, Mapping[str, Any]] | None = None
                      ) -> tuple[list[str], list[str]]:
    """``(usd_names, lerobot_names)`` of every arm in order; raises ConfigError on a duplicate name."""
    usd: list[str] = []
    lerobot: list[str] = []
    for _, arm_usd, arm_lerobot in arm_joint_names(config, arm_specs):
        usd += arm_usd
        lerobot += arm_lerobot
    for label, names in (("USD joint", usd), ("LeRobot joint", lerobot)):
        duplicated = _duplicates(names)
        if duplicated:
            raise ConfigError(f"scene.arms: duplicate {label} names {duplicated} across arms")
    return usd, lerobot
