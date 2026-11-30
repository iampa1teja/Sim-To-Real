"""The ``cad_object`` tool: a build123d or CadQuery script in the sandbox becomes a library mesh object."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from core.objects import library
from s2r_mcp.cad import runner
from s2r_mcp.errors import InternalError, ValidationFailed
from s2r_mcp.registry import tool
from s2r_mcp.tools._common import Color, Name, StrictModel, Vec3
from s2r_mcp.tools.checks import CheckItem, CheckObjectIn, check_object
from s2r_mcp.tools.objects import ObjectOut, _fresh_id, _out

#: Test hook: extra sys.path entries for the child (a stub CAD module). Empty in production.
EXTRA_SYS_PATH: list[str] = []


class CadObjectIn(StrictModel):
    object_id: Name
    script: str = Field(min_length=1, max_length=runner.MAX_SCRIPT_CHARS,
                        description="A build123d (default) or CadQuery script. Imports: build123d, cadquery, math "
                        "only. Build the part, then call export(shape) exactly once (it is provided; no file "
                        "access, no open/eval/exec/__import__, no dunder names). Modelled in mm unless units "
                        "says otherwise.")
    library: Literal["build123d", "cadquery"] = "build123d"
    units: Literal["m", "mm"] = "mm"
    scale: float | Vec3 = 1.0
    collision: Literal["box", "convex_hull", "convex_decomposition", "mesh"] = "convex_hull"
    max_parts: int | None = Field(None, ge=1, le=256)
    material: str | None = None
    density_kg_m3: float | None = None
    mass_kg: float | None = None
    color: Color = Field(default_factory=lambda: [0.7, 0.7, 0.7])
    origin: Literal["center", "bottom"] = "center"
    description: str = Field("", max_length=500)
    timeout_s: int = Field(30, ge=1, le=300, description="Wall-clock limit of the script run.")
    memory_mb: int = Field(4096, ge=256, le=16384, description="Address-space limit of the script run.")


class CadObjectOut(StrictModel):
    object: ObjectOut
    checks_ok: bool
    checks: list[CheckItem]
    sandbox: dict[str, Any]


@tool("cad_object", "Build an object from a build123d or CadQuery script run in a sandboxed child process "
      "(timeout, memory and CPU limits, no network, only build123d/cadquery/math imports, no file or process "
      "access). The script calls export(shape) once; the mesh is imported as a library object with a collision "
      "approximation and material, then the static object checks run. Needs the optional `cad` dependency group.",
      CadObjectIn, CadObjectOut)
def cad_object(inputs: CadObjectIn) -> CadObjectOut:
    _fresh_id(inputs.object_id)
    try:
        result = runner.run_cad_script(inputs.script, inputs.library, timeout_s=inputs.timeout_s,
                                       memory_mb=inputs.memory_mb, extra_sys_path=list(EXTRA_SYS_PATH))
    except runner.CadRunError as exc:
        details = {"reason": exc.kind, "object_id": inputs.object_id}
        if exc.kind == "unavailable":
            raise ValidationFailed(f"cad_unavailable: {exc.message}", {**details, "install": "uv sync --group cad"})
        if exc.kind == "crashed":
            raise InternalError(f"cad_{exc.kind}: {exc.message}", details)
        raise ValidationFailed(f"cad_{exc.kind}: {exc.message}", details) from None
    try:
        material = inputs.material
        if material is None and inputs.density_kg_m3 is None:
            material = "pla"
        scale = tuple(inputs.scale) if isinstance(inputs.scale, list) else inputs.scale
        spec = library.import_mesh_object(
            inputs.object_id, result.mesh_path, scale=scale, units=inputs.units, material=material,
            density_kg_m3=inputs.density_kg_m3, description=inputs.description, color=tuple(inputs.color),
            origin=inputs.origin, collision=inputs.collision, max_parts=inputs.max_parts, mass_kg=inputs.mass_kg)
        checked = check_object(CheckObjectIn(object_id=inputs.object_id))
        return CadObjectOut(object=_out(spec), checks_ok=checked.ok, checks=checked.checks,
                            sandbox={"library": inputs.library, "timeout_s": inputs.timeout_s,
                                     "memory_mb": inputs.memory_mb, "network_isolated": result.network_isolated})
    finally:
        result.cleanup()
