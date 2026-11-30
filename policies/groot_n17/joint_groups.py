"""Pure joint-name helpers for the GR00T N1.7 policy (numpy only, so client, server and tests share them).

Joint names come from the caller. One arm: unprefixed names. Several arms: ``<side>_<joint>`` with side in
SIDES (for example ``left_shoulder_pan.pos``). Inside an arm the last joint is the gripper and the others are
the arm; GR00T state/action keys are ``single_arm``/``gripper`` for one arm and ``<side>_single_arm`` /
``<side>_gripper`` for several. Vectors follow the order of the names passed in.
"""
from __future__ import annotations

import numpy as np

SIDES = ("left", "right")
ARM_KEY = "single_arm"
GRIPPER_KEY = "gripper"


def arm_groups(names: list[str]) -> dict[str, list[int]]:
    """Map side prefix ("" for one arm) to the indices of its joints, in the order given."""
    names = list(names)
    if not names:
        raise ValueError("joint names must not be empty")
    if len(set(names)) != len(names):
        raise ValueError(f"joint names must be distinct, got {names}")
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        side = next((s for s in SIDES if name.startswith(s + "_")), "")
        groups.setdefault(side, []).append(index)
    if "" in groups and len(groups) > 1:
        bad = [names[i] for i in groups[""]]
        raise ValueError(f"joint names mix prefixed and unprefixed arms: {bad}")
    for side, idx in groups.items():
        if len(idx) < 2:
            raise ValueError(f"arm {side or 'main'!r} needs an arm joint and a gripper, got {[names[i] for i in idx]}")
    return groups


def group_keys(side: str) -> tuple[str, str]:
    """GR00T (arm, gripper) key names for ``side``."""
    return (f"{side}_{ARM_KEY}", f"{side}_{GRIPPER_KEY}") if side else (ARM_KEY, GRIPPER_KEY)


def reorder_by_name(values: np.ndarray, names: list[str], expected: list[str]) -> np.ndarray:
    """Reorder the last axis of ``values`` (named ``names``) into ``expected`` order; names must match as sets."""
    values = np.asarray(values)
    names, expected = list(names), list(expected)
    if values.shape[-1] != len(names):
        raise ValueError(f"{len(names)} joint names but {values.shape[-1]} values")
    if sorted(names) != sorted(expected):
        raise ValueError(f"joint names do not match: got {sorted(names)}, expected {sorted(expected)}")
    return values[..., [names.index(n) for n in expected]]


def split_state(state: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Per-arm GR00T state arrays of shape (1, 1, n) from a flat state vector named ``names``."""
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (len(names),):
        raise ValueError(f"state must have shape ({len(names)},) for the joint names, got {state.shape}")
    out: dict[str, np.ndarray] = {}
    for side, idx in arm_groups(names).items():
        arm_key, grip_key = group_keys(side)
        out[arm_key] = state[idx[:-1]][None, None, :]
        out[grip_key] = state[idx[-1:]][None, None, :]
    return out


def join_actions(action: dict, names: list[str]) -> np.ndarray:
    """Join GR00T's per-arm (1, T, n) outputs into one (T, len(names)) float32 chunk in ``names`` order."""
    groups = arm_groups(names)
    chunk = None
    for side, idx in groups.items():
        arm_key, grip_key = group_keys(side)
        for key in (arm_key, grip_key):
            if key not in action:
                raise ValueError(f"model action is missing {key!r}; got {sorted(action)}")
        part = np.concatenate([np.asarray(action[arm_key])[0], np.asarray(action[grip_key])[0]], axis=-1)
        if part.shape[-1] != len(idx):
            raise ValueError(f"arm {side or 'main'!r}: model returned {part.shape[-1]} values for {len(idx)} joints")
        if chunk is None:
            chunk = np.zeros((part.shape[0], len(names)), dtype=np.float32)
        elif part.shape[0] != chunk.shape[0]:
            raise ValueError("arms returned chunks of different length")
        chunk[:, idx] = part
    return chunk


def split_chunk(chunk: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Split a (T, len(names)) chunk into per-arm (T, n) groups keyed by side ("" for one arm)."""
    chunk = np.asarray(chunk, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != len(names):
        raise ValueError(f"expected (T, {len(names)}) actions for the joint names, got {chunk.shape}")
    return {side: chunk[:, idx] for side, idx in arm_groups(names).items()}
