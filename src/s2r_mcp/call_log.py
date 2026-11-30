"""Call log: one JSONL line per tool call in <log dir>/mcp_calls.jsonl (one O_APPEND write per line)."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

LOG_NAME = "mcp_calls.jsonl"
_MAX_TEXT = 300


def repo_root() -> Path:
    """The repository root (src/s2r_mcp/call_log.py is two levels below it)."""
    return Path(__file__).resolve().parents[2]


def log_dir() -> Path:
    """$S2R_MCP_LOG_DIR, else <repo>/logs."""
    configured = os.environ.get("S2R_MCP_LOG_DIR")
    return Path(configured) if configured else repo_root() / "logs"


def log_path() -> Path:
    return log_dir() / LOG_NAME


def summarize(value: Any, depth: int = 0) -> Any:
    """A small JSON-safe summary of a result: scalars kept (long text cut), lists as counts."""
    if isinstance(value, dict):
        if depth >= 1:
            return f"{{{len(value)} keys}}"
        return {str(k): summarize(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return f"[{len(value)} items]"
    if isinstance(value, str):
        return value if len(value) <= _MAX_TEXT else value[:_MAX_TEXT] + "..."
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:_MAX_TEXT]


def append_line(record: dict[str, Any]) -> None:
    """Append ``record`` as one line with a single os.write on an O_APPEND descriptor (atomic across threads)."""
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def log_call(tool: str, inputs: Any, *, ok: bool, result: Any = None, error: dict[str, Any] | None = None,
             duration_ms: float = 0.0) -> None:
    """Write the log line of one call. A failing log write is reported on stderr and never fails the call."""
    record = {
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
        "tool": tool,
        "inputs": inputs,
        "ok": ok,
        "result": summarize(result) if ok else None,
        "error": {"code": error["code"], "message": error["message"]} if error else None,
        "duration_ms": round(duration_ms, 3),
    }
    try:
        append_line(record)
    except OSError as exc:
        print(f"s2r_mcp: cannot write call log: {exc}", file=sys.stderr)
