"""Run a CAD script in a sandboxed child process and return the exported mesh (server side; no CAD imports).

Measures: separate ``python -I`` process (no shell, no PYTHONPATH), environment of HOME/TMPDIR only, fresh temp cwd,
new session killed as a whole on timeout, rlimits (address space, CPU, file size, open files) set in the child,
no network when ``unshare --net`` works, AST check before launch and again in the child, a restricted ``__import__``
and builtins at runtime, and a single fixed export path read back by the parent. Best effort against a careless
or confused script, not a boundary against a determined attacker.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from s2r_mcp.cad import astcheck

HERE = Path(__file__).resolve().parent
LIBRARIES = ("build123d", "cadquery")
MAX_SCRIPT_CHARS = 20000
STDERR_TAIL = 1500
_NET_ISOLATION: bool | None = None


class CadRunError(Exception):
    """A failed run; ``kind`` is one of rejected, timeout, memory, script_error, crashed, unavailable."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass
class CadResult:
    mesh_path: Path
    workdir: Path
    network_isolated: bool

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


def library_available(library: str, extra_sys_path: list[str] | None = None) -> bool:
    """True if ``library`` is installed, found without importing it."""
    return importlib.machinery.PathFinder.find_spec(library, [*(extra_sys_path or []), *sys.path]) is not None


def network_isolation_available() -> bool:
    """True if ``unshare --net`` can start a process here (cached)."""
    global _NET_ISOLATION
    if _NET_ISOLATION is None:
        exe = shutil.which("unshare")
        ok = False
        if exe:
            try:
                ok = subprocess.run([exe, "--net", "--map-root-user", "true"], capture_output=True, timeout=10,
                                    env={}).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
        _NET_ISOLATION = ok
    return _NET_ISOLATION


def run_cad_script(script: str, library: str = "build123d", *, timeout_s: int = 30, memory_mb: int = 4096,
                   extra_sys_path: list[str] | None = None) -> CadResult:
    """Run ``script`` in the sandbox; the caller owns ``CadResult.workdir`` (call ``cleanup``)."""
    if library not in LIBRARIES:
        raise CadRunError("rejected", f"library must be one of {LIBRARIES}")
    if len(script) > MAX_SCRIPT_CHARS:
        raise CadRunError("rejected", f"script is longer than {MAX_SCRIPT_CHARS} characters")
    try:
        astcheck.check_script(script)
    except astcheck.ScriptRejected as exc:
        raise CadRunError("rejected", str(exc)) from None
    if not library_available(library, extra_sys_path):
        raise CadRunError("unavailable", f"{library} is not installed (uv sync --group cad)")
    workdir = Path(tempfile.mkdtemp(prefix="s2r_cad_"))
    try:
        return _run(workdir, script, library, timeout_s, memory_mb, extra_sys_path or [])
    except BaseException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise


def _run(workdir: Path, script: str, library: str, timeout_s: int, memory_mb: int,
         extra_sys_path: list[str]) -> CadResult:
    (workdir / "script.py").write_text(script, encoding="utf-8")
    spec = {"script_path": str(workdir / "script.py"), "result_path": str(workdir / "result.json"),
            "mesh_path": str(workdir / "model.stl"), "library": library, "timeout_s": timeout_s,
            "memory_mb": memory_mb, "extra_sys_path": extra_sys_path}
    (workdir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    command = [sys.executable, "-I", str(HERE / "child.py"), str(workdir / "spec.json")]
    isolated = network_isolation_available()
    if isolated:
        command = [shutil.which("unshare"), "--net", "--map-root-user", *command]
    try:
        proc = subprocess.Popen(command, cwd=workdir, env={"HOME": str(workdir), "TMPDIR": str(workdir), "XDG_CONFIG_HOME": str(workdir)}, shell=False, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
    except OSError as exc:
        raise CadRunError("crashed", f"cannot start the sandbox: {exc}") from None
    try:
        _, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill(proc)
        raise CadRunError("timeout", f"the script ran longer than {timeout_s} s and was killed") from None
    _kill(proc)  # stray grandchildren, if any
    result = _read_json(workdir / "result.json")
    if proc.returncode == -signal.SIGXCPU or proc.returncode == -signal.SIGKILL and result is None:
        raise CadRunError("timeout", f"the script exceeded its CPU limit of {timeout_s + 1} s")
    if result is None:
        tail = (stderr or b"").decode("utf-8", "replace")[-STDERR_TAIL:]
        kind = "memory" if "MemoryError" in tail or "bad_alloc" in tail else "crashed"
        raise CadRunError(kind, f"the sandbox exited with code {proc.returncode} without a result: {tail.strip()}")
    if not result.get("ok"):
        raise CadRunError(str(result.get("kind", "script_error")), str(result.get("message", "script failed")))
    return CadResult(workdir / "model.stl", workdir, isolated)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
