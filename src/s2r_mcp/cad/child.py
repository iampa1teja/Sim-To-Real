"""The sandboxed child: ``python -I child.py <spec.json>``. Standard library only until the CAD library loads.

Order: resource limits, AST check, import the CAD library (full imports), then exec the script with restricted
builtins whose ``__import__`` admits only build123d, cadquery and math. The script gets ``export(shape)``, which
writes the mesh to the fixed path in the spec. Result goes to ``result_path`` as JSON; exit code 0 on success.
"""

from __future__ import annotations

import builtins
import importlib
import json
import os
import resource
import sys
import traceback

SAFE_BUILTINS = (
    "abs all any bool bytearray bytes callable chr complex dict divmod enumerate filter float format frozenset hash hex int "
    "isinstance issubclass iter len list map max min next oct ord pow print range repr reversed round set slice "
    "sorted str sum tuple zip True False None Exception ValueError TypeError ArithmeticError ZeroDivisionError "
    "IndexError KeyError RuntimeError StopIteration NotImplementedError AssertionError AttributeError "
    "__build_class__").split()
ALLOWED = ("build123d", "cadquery", "math")


def _limits(spec: dict) -> None:
    mem = int(spec["memory_mb"]) * 1024 * 1024
    cpu = int(spec["timeout_s"]) + 1
    for name, value in (("RLIMIT_AS", mem), ("RLIMIT_CPU", cpu), ("RLIMIT_FSIZE", 256 * 1024 * 1024),
                        ("RLIMIT_CORE", 0), ("RLIMIT_NOFILE", 512)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError):
            pass


def _write(spec: dict, payload: dict) -> None:
    with open(spec["result_path"], "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError(f"import of '{name}' is not allowed in a CAD script")
    return builtins.__import__(name, globals, locals, fromlist, level)


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as handle:
        spec = json.load(handle)
    _limits(spec)
    for path in reversed(spec.get("extra_sys_path", [])):
        sys.path.insert(0, path)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import astcheck

        source = open(spec["script_path"], encoding="utf-8").read()
        astcheck.check_script(source)
        lib = importlib.import_module(spec["library"])
        out_path = spec["mesh_path"]
        state = {"calls": 0}

        def export(shape) -> None:
            state["calls"] += 1
            if state["calls"] > 1:
                raise RuntimeError("export(shape) may be called once")
            if spec["library"] == "build123d":
                lib.export_stl(shape, out_path)
            else:
                lib.exporters.export(shape, out_path, exportType="STL")

        safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS if hasattr(builtins, name)}
        safe["__import__"] = _guarded_import
        namespace = {"__builtins__": safe, "__name__": "cad_script", "export": export}
        exec(compile(source, "<cad script>", "exec"), namespace)  # noqa: S102 - the sandboxed script
        if state["calls"] != 1:
            raise RuntimeError("the script did not call export(shape)")
        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError("export(shape) produced no mesh")
        _write(spec, {"ok": True})
        return 0
    except MemoryError:
        _write(spec, {"ok": False, "kind": "memory", "message": "memory limit exceeded"})
        return 3
    except astcheck_error() as exc:
        _write(spec, {"ok": False, "kind": "rejected", "message": str(exc)})
        return 4
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        tb = traceback.extract_tb(exc.__traceback__)
        script_lines = [f.lineno for f in tb if f.filename == "<cad script>"]
        where = f" (script line {script_lines[-1]})" if script_lines else ""
        _write(spec, {"ok": False, "kind": "script_error", "message": f"{type(exc).__name__}: {exc}{where}"[:2000]})
        return 5


def astcheck_error():
    try:
        import astcheck

        return astcheck.ScriptRejected
    except ImportError:
        return ()


if __name__ == "__main__":
    sys.exit(main())
