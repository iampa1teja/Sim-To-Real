"""Static checks (M-4): check_object and check_scene. The physics settle needs the sim worker and is reported
as skipped until a worker is connected (see s2r_mcp.sim_client)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from core.generate.errors import ConfigError
from core.objects import library
from core.objects.checks import CheckResult, check_object as run_object_checks, object_info
from core.objects.spec import ObjectSpec, parse_object
from core.scenes import writer
from s2r_mcp.errors import NotFound, SimUnavailable, ToolError
from s2r_mcp.registry import tool
from s2r_mcp.sim_client import get_sim_client
from s2r_mcp.tools._common import Name, StrictModel, scene_table_or_404
from s2r_mcp.tools.objects import ObjectIn

SETTLE_SKIPPED = "sim worker not connected"
MASS_TOLERANCE = 0.05  # physics mass vs the object definition
Status = Literal["passed", "failed", "skipped"]


class CheckItem(StrictModel):
    name: str
    status: Status
    reason: str


class CheckObjectIn(StrictModel):
    object_id: Name | None = Field(None, description="A stored object to check.")
    spec: ObjectIn | None = Field(None, description="Or an inline definition to check without saving it.")
    scene: Name | None = Field(None, description="Check that the object fits this scene's table.")
    arm: Name | None = Field(None, description="Arm type, or an arm id of `scene`: check the gripper opening.")

    @model_validator(mode="after")
    def _one_source(self):
        if (self.object_id is None) == (self.spec is None):
            raise ValueError("give exactly one of object_id or spec")
        return self


class CheckObjectOut(StrictModel):
    object_id: str
    ok: bool
    checks: list[CheckItem]


class CheckSceneIn(StrictModel):
    scene: Name


class CheckSceneOut(StrictModel):
    scene: str
    ok: bool
    checks: list[CheckItem]


def _item(result: CheckResult) -> CheckItem:
    return CheckItem(name=result.name, status=result.status, reason=result.reason)


def _ok(items: list[CheckItem]) -> bool:
    return all(i.status != "failed" for i in items)


def _table_geometry(scene: dict[str, Any]) -> tuple[list[float], list[float], float | None] | None:
    table = scene.get("table", {})
    size = table.get("size_m")
    if not (isinstance(size, list) and len(size) == 2):
        return None
    position = table.get("position", [0.0, 0.0])
    height = table.get("height_m")
    return [float(v) for v in size], [float(v) for v in position[:2]], float(height) if height is not None else None


def _settle_reason(result: dict[str, Any], passed: bool) -> str:
    reason = str(result.get("reason", ""))
    wall = result.get("wall_time_s")
    if passed and wall is not None:
        reason += f" (settle {result.get('settle_time_s')} s, wall {float(wall):.1f} s)"
    return reason


def _settle_item(object_id: str | None, scene: str | None, spec: ObjectSpec | None = None) -> CheckItem:
    if object_id is None:
        return CheckItem(name="settle", status="skipped",
                         reason="inline spec is not stored; settle needs a stored object")
    client = get_sim_client()
    if client is None:
        return CheckItem(name="settle", status="skipped", reason=SETTLE_SKIPPED)
    try:
        result = client.settle_object(object_id, scene=scene)
    except SimUnavailable as exc:
        return CheckItem(name="settle", status="skipped", reason=exc.message)
    except ToolError as exc:  # the worker rejected the request (e.g. the object has no USD there)
        return CheckItem(name="settle", status="failed", reason=exc.message)
    passed = bool(result.get("passed"))
    reason = _settle_reason(result, passed)
    expected = result.get("mass_kg_expected")
    if expected is None and spec is not None:
        try:
            expected = float(object_info(spec)["mass_kg"])
        except Exception:  # noqa: BLE001 - no host-side mass: only the worker's own check applies
            expected = None
    physics = result.get("mass_kg_physics")
    if passed and expected and physics is not None and abs(physics - expected) > MASS_TOLERANCE * expected:
        passed = False
        reason = f"mass_mismatch: physics mass {physics:.5f} kg vs object.toml {expected:.5f} kg"
    return CheckItem(name="settle", status="passed" if passed else "failed", reason=reason)


def _arm_type(arm: str | None, scene: dict[str, Any] | None) -> str | None:
    if arm is None:
        return None
    for entry in (scene or {}).get("arms", []):
        if entry.get("id") == arm:
            return entry.get("type", arm)
    return arm


def _static_items(spec: ObjectSpec, scene: dict[str, Any] | None, arm: str | None) -> list[CheckItem]:
    table_size = None
    table_note = "no scene given"
    if scene is not None:
        geometry = _table_geometry(scene)
        if geometry is None:
            table_note = "scene has no table size_m"
        else:
            table_size = geometry[0]
    arm_type = _arm_type(arm, scene)
    if arm_type is not None:
        from core.arms.spec import load_arm_spec

        try:
            load_arm_spec(arm_type)
        except FileNotFoundError:
            raise NotFound(f"Unknown arm {arm_type!r}", {"arm": arm_type}) from None
    items = [_item(r) for r in run_object_checks(spec, table_size_m=table_size, arm=arm_type).results]
    return [CheckItem(name=i.name, status=i.status, reason=table_note if i.name == "fits_on_table"
                      and i.status == "skipped" else i.reason) for i in items]


def _load_or_fail(object_id: str) -> tuple[ObjectSpec | None, CheckItem | None]:
    if object_id not in library.list_objects():
        raise NotFound(f"Unknown object: {object_id!r}", {"object_id": object_id, "objects": library.list_objects()})
    try:
        return library.load_object(object_id), None
    except ConfigError as exc:
        return None, CheckItem(name="spec_valid", status="failed", reason=str(exc))


@tool("check_object", "Static checks of an object (stored or inline): geometry, collision, mass > 0, fits the "
      "scene's table, gripper opening of an arm; plus the physics settle (skipped without a sim worker).",
      CheckObjectIn, CheckObjectOut)
def check_object(inputs: CheckObjectIn) -> CheckObjectOut:
    scene = _scene_raw(inputs.scene) if inputs.scene else None
    stored_id: str | None = inputs.object_id
    if inputs.object_id is not None:
        spec, failure = _load_or_fail(inputs.object_id)
        object_id = inputs.object_id
    else:
        object_id = inputs.spec.id
        try:
            spec, failure = parse_object(inputs.spec.to_table()), None
        except ConfigError as exc:
            spec, failure = None, CheckItem(name="spec_valid", status="failed", reason=str(exc))
    if spec is None:
        items = [failure]
    else:
        items = [CheckItem(name="spec_valid", status="passed", reason="object definition parses")]
        items += _static_items(spec, scene, inputs.arm)
        if stored_id is not None:
            usd = library.usd_path(stored_id)
            items.append(CheckItem(name="usd_file", status="passed" if usd.is_file() else "failed",
                                   reason=str(usd) if usd.is_file() else f"missing USD file {usd}"))
        items.append(_settle_item(stored_id, inputs.scene, spec))
    return CheckObjectOut(object_id=object_id, ok=_ok(items), checks=items)


def _scene_raw(name: str) -> dict[str, Any]:
    return scene_table_or_404(name)["scene"]


# ----------------------------------------------------------------------------------------------- scene


def _footprint_corners(spec_info: dict[str, Any], position: list[float], yaw_deg: float) -> np.ndarray:
    lo, hi = spec_info["bbox_min"], spec_info["bbox_max"]
    corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])], dtype=float)
    yaw = math.radians(yaw_deg)
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return corners @ rot.T + np.asarray(position[:2], dtype=float)


def _on_table_item(label: str, info: dict[str, Any], entry: dict[str, Any], geometry) -> CheckItem:
    name = f"on_table:{label}"
    if geometry is None:
        return CheckItem(name=name, status="skipped", reason="scene has no table size_m")
    size, centre, height = geometry
    position = entry.get("position")
    if not isinstance(position, list) or len(position) != 3:
        return CheckItem(name=name, status="failed", reason=f"object position must be 3 numbers, got {position!r}")
    corners = _footprint_corners(info, position, float(entry.get("yaw_deg", 0.0)))
    half = np.asarray(size) / 2.0
    over = np.abs(corners - np.asarray(centre)) - half
    if (over > 1e-9).any():
        return CheckItem(name=name, status="failed",
                         reason=f"footprint sticks out of the table by {float(over.max()):.4g} m")
    if height is not None:
        bottom = float(position[2]) + info["bbox_min"][2]
        if bottom < height - 0.005:
            return CheckItem(name=name, status="failed",
                             reason=f"object bottom z {bottom:.4g} m is below the tabletop {height:.4g} m")
    return CheckItem(name=name, status="passed", reason="footprint lies on the table")


def _workspace_item(entry_id: str, arm, geometry) -> CheckItem:
    from core.arms.spec import load_arm_spec

    name = f"workspace_overlaps_table:{entry_id}"
    if geometry is None:
        return CheckItem(name=name, status="skipped", reason="scene has no table size_m")
    try:
        workspace = load_arm_spec(arm.type)[0].get("workspace", {})
        r_min, r_max = workspace["r_m"]
        b_min, b_max = workspace["bearing_deg"]
    except (KeyError, ValueError, TypeError, FileNotFoundError):
        return CheckItem(name=name, status="skipped", reason=f"arm type {arm.type!r} declares no workspace")
    size, centre, _ = geometry
    radii = np.linspace(r_min, r_max, 7)
    bearings = np.radians(np.linspace(b_min, b_max, 25))
    local = np.array([[r * math.cos(b), r * math.sin(b)] for r in radii for b in bearings])
    yaw = math.radians(arm.yaw_deg)
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    world = local @ rot.T + np.asarray(arm.position[:2])
    inside = (np.abs(world - np.asarray(centre)) <= np.asarray(size) / 2.0).all(axis=1)
    fraction = float(inside.mean())
    if fraction <= 0.0:
        return CheckItem(name=name, status="failed", reason=f"workspace of arm {entry_id!r} does not touch the table")
    return CheckItem(name=name, status="passed", reason=f"{fraction:.0%} of the workspace is over the table")


@tool("check_scene", "Static checks of a scene: it loads, arms placed, every placed object exists and passes its "
      "checks and lies on the table, each arm's workspace overlaps the table; settle is skipped without a sim "
      "worker.", CheckSceneIn, CheckSceneOut)
def check_scene(inputs: CheckSceneIn) -> CheckSceneOut:
    raw = _scene_raw(inputs.scene)
    items: list[CheckItem] = []
    if not raw.get("arms"):
        items.append(CheckItem(name="arms_placed", status="failed", reason="the scene has no arms; use place_arm"))
        config = None
    else:
        items.append(CheckItem(name="arms_placed", status="passed", reason=f"{len(raw['arms'])} arm(s)"))
        try:
            config = writer.load_scene_at(writer.scene_folder(inputs.scene))
            items.append(CheckItem(name="scene_loads", status="passed", reason=f"{len(config.arms)} arm(s), "
                                                                               f"kind {config.kind}"))
        except Exception as exc:  # noqa: BLE001 - any load failure is the finding
            config = None
            items.append(CheckItem(name="scene_loads", status="failed", reason=str(exc)))
    geometry = _table_geometry(raw)
    checked: dict[str, CheckItem] = {}
    for index, entry in enumerate(raw.get("objects", [])):
        object_id = str(entry.get("id"))
        label = str(entry.get("name") or f"{index}:{object_id}")
        if object_id not in checked:
            checked[object_id] = _object_in_scene(object_id, raw, config)
        items.append(checked[object_id])
        if checked[object_id].status == "failed" and checked[object_id].reason.startswith("object does not exist"):
            continue
        spec = library.load_object(object_id) if object_id in library.list_objects() else None
        if spec is not None:
            try:
                items.append(_on_table_item(label, object_info(spec), entry, geometry))
            except Exception as exc:  # noqa: BLE001
                items.append(CheckItem(name=f"on_table:{label}", status="failed", reason=f"geometry failed: {exc}"))
    if config is not None:
        for arm in config.arms:
            items.append(_workspace_item(arm.id, arm, geometry))
    client = get_sim_client()
    if not raw.get("arms"):
        items.append(CheckItem(name="settle", status="skipped", reason="no arms placed; the scene cannot be simulated"))
    else:
        items.append(CheckItem(name="settle", status="skipped", reason=SETTLE_SKIPPED) if client is None else
                     _scene_settle(client, inputs.scene))
    return CheckSceneOut(scene=inputs.scene, ok=_ok(items), checks=items)


def _scene_settle(client, scene: str) -> CheckItem:
    try:
        result = client.settle_scene(scene)
    except SimUnavailable as exc:
        return CheckItem(name="settle", status="skipped", reason=exc.message)
    except ToolError as exc:
        return CheckItem(name="settle", status="failed", reason=exc.message)
    passed = bool(result.get("passed"))
    return CheckItem(name="settle", status="passed" if passed else "failed", reason=_settle_reason(result, passed))


def _object_in_scene(object_id: str, raw: dict[str, Any], config) -> CheckItem:
    name = f"object_checks:{object_id}"
    if object_id not in library.list_objects():
        return CheckItem(name=name, status="failed", reason=f"object does not exist in the library: {object_id!r}")
    try:
        spec = library.load_object(object_id)
    except ConfigError as exc:
        return CheckItem(name=name, status="failed", reason=f"object definition invalid: {exc}")
    arm = raw["arms"][0]["id"] if raw.get("arms") else None
    try:
        results = _static_items(spec, raw, arm)
    except NotFound as exc:
        return CheckItem(name=name, status="failed", reason=exc.message)
    usd = library.usd_path(object_id)
    failed = [f"{r.name}: {r.reason}" for r in results if r.status == "failed"]
    if not usd.is_file():
        failed.append(f"usd_file: missing {usd}")
    if failed:
        return CheckItem(name=name, status="failed", reason="; ".join(failed))
    return CheckItem(name=name, status="passed", reason="geometry, collision, mass, table fit and USD ok")
