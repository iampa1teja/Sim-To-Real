"""Client side of the GR00T N1.7 policy (runs in the teleop / real-robot containers, no torch).

The server (server.py) owns GR00T's input format, so this side only picks the manifest cameras and
passes the joint state through. Wire format:
  request  = {"state": float32 (N,), optional "joint_names": [N names], "images": {camera: uint8 (H, W, 3)}, "instruction": str}
  response = {"actions": float32 (T, 6)} absolute joint targets in joint_order
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from core.policy_client.contract import ClientPolicy
from core.policy_client.discovery import PolicyManifest

def _load_joint_groups():
    path = Path(__file__).resolve().with_name("joint_groups.py")
    spec = importlib.util.spec_from_file_location("_groot_n17_joint_groups", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


joint_groups = _load_joint_groups()


class Gr00tN17ClientPolicy(ClientPolicy):
    def __init__(self, cameras: tuple[str, ...], language: bool) -> None:
        self.cameras = cameras
        self.language = language

    @classmethod
    def from_manifest(cls, manifest: PolicyManifest, options: dict[str, str]) -> "Gr00tN17ClientPolicy":
        return cls(manifest.cameras, manifest.language)

    def build_request(
        self, joint_positions: np.ndarray, images: dict[str, np.ndarray], instruction: str,
        joint_names: list[str] | None = None,
    ) -> dict[str, Any]:
        missing = [c for c in self.cameras if c not in images]
        if missing:
            raise KeyError(f"missing cameras {missing}; got {sorted(images)}")
        state = np.asarray(joint_positions, dtype=np.float32)
        request = {
            "state": state,
            "images": {c: np.asarray(images[c], dtype=np.uint8) for c in self.cameras},
            "instruction": instruction if self.language else "",
        }
        if joint_names is not None:
            joint_groups.arm_groups(list(joint_names))  # validates names
            if state.shape != (len(joint_names),):
                raise ValueError(f"state shape {state.shape} does not match {len(joint_names)} joint names")
            request["joint_names"] = list(joint_names)
        return request

    def parse_response(self, response: dict[str, Any], joint_order: list[str]) -> np.ndarray:
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != len(joint_order):
            raise ValueError(f"expected (T, {len(joint_order)}) actions, got {actions.shape}")
        joint_groups.arm_groups(joint_order)  # clear error for malformed names
        return actions

    def split_actions(self, actions: np.ndarray, joint_order: list[str]) -> dict[str, np.ndarray]:
        """Per-arm (T, n) groups keyed by side ("left"/"right"; "" for one arm)."""
        return joint_groups.split_chunk(actions, joint_order)

    def reset(self) -> None:
        """No per-episode state."""


def create(manifest: PolicyManifest, options: dict[str, str]) -> ClientPolicy:
    return Gr00tN17ClientPolicy.from_manifest(manifest, options)
