"""Static check of a CAD script (stdlib only: it runs in the server and again in the child before exec).

A script may import only build123d, cadquery and math, and may not use open/eval/exec/__import__ and friends,
any dunder name or attribute, or the library's own file import/export functions (the one export path is the
``export(shape)`` function the sandbox provides).
"""

from __future__ import annotations

import ast
import re

ALLOWED_IMPORTS = ("build123d", "cadquery", "math")
FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "input", "breakpoint", "memoryview", "exit", "quit", "help", "os", "sys", "subprocess", "socket", "pathlib",
    "builtins", "importlib", "ctypes", "shutil", "io", "type", "super", "object", "dir", "classmethod",
    "staticmethod", "property"})
_IO_NAME = re.compile(r"^(export|import)(_|[A-Z]|$)")
_IO_EXACT = frozenset({"Mesher", "ImportSVG", "exporters", "importers"})


class ScriptRejected(ValueError):
    """The script uses something the sandbox does not allow; ``str(exc)`` names it with a line number."""


def _bad_io_name(name: str, *, attribute: bool) -> bool:
    if name == "export" and not attribute:
        return False  # the sandbox-provided export(shape)
    return bool(_IO_NAME.match(name)) or name in _IO_EXACT


def check_script(source: str) -> None:
    """Raise ScriptRejected for the first forbidden construct; SyntaxError becomes ScriptRejected too."""
    try:
        tree = ast.parse(source, filename="<cad script>")
    except SyntaxError as exc:
        raise ScriptRejected(f"syntax error at line {exc.lineno}: {exc.msg}") from None
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ScriptRejected(f"line {line}: import of '{alias.name}' is not allowed "
                                         f"(only {', '.join(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level or top not in ALLOWED_IMPORTS:
                raise ScriptRejected(f"line {line}: import from '{node.module}' is not allowed "
                                     f"(only {', '.join(ALLOWED_IMPORTS)})")
            for alias in node.names:
                if _bad_io_name(alias.name, attribute=True) or alias.name.startswith("_"):
                    raise ScriptRejected(f"line {line}: importing '{alias.name}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__") or _bad_io_name(node.id, attribute=False):
                raise ScriptRejected(f"line {line}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or _bad_io_name(node.attr, attribute=True) or node.attr in (
                    "gi_frame", "f_globals", "f_back", "tb_frame", "func_globals"):
                raise ScriptRejected(f"line {line}: access to attribute '{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ScriptRejected(f"line {line}: global/nonlocal is not allowed")
        elif isinstance(node, ast.arg) and node.arg.startswith("__"):
            raise ScriptRejected(f"line {line}: argument name '{node.arg}' is not allowed")
