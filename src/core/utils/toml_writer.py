"""Tiny TOML writer for object.toml and scene.toml (stdlib ``tomllib`` only reads). Floats use ``repr``."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("TOML cannot hold non-finite floats here")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"Cannot write {type(value).__name__} to TOML")


def _inline(value) -> str:
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{_key(k)} = {_inline(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_inline(v) for v in value) + "]"
    return _scalar(value)


def _key(key: str) -> str:
    return key if key and all(ch.isalnum() or ch in "_-" for ch in key) else json.dumps(key)


def _is_table_array(value) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(isinstance(v, Mapping) for v in value)


def _emit(table: Mapping, path: tuple[str, ...], lines: list[str]) -> None:
    plain = [(k, v) for k, v in table.items() if not isinstance(v, Mapping) and not _is_table_array(v)]
    nested = [(k, v) for k, v in table.items() if isinstance(v, Mapping) or _is_table_array(v)]
    if path and plain:
        lines.append("[" + ".".join(_key(p) for p in path) + "]")
    for key, value in plain:
        lines.append(f"{_key(key)} = {_inline(value)}")
    if plain:
        lines.append("")
    for key, value in nested:
        if isinstance(value, Mapping):
            _emit(value, path + (key,), lines)
        else:
            for item in value:
                lines.append("[[" + ".".join(_key(p) for p in path + (key,)) + "]]")
                for k, v in item.items():
                    lines.append(f"{_key(k)} = {_inline(v)}")
                lines.append("")


def dump_toml(data: Mapping) -> str:
    """Serialise nested mappings (tables) and lists of mappings (arrays of tables) to TOML text."""
    lines: list[str] = []
    _emit(data, (), lines)
    return "\n".join(lines).rstrip() + "\n"
