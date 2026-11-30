"""``python -m s2r_mcp [--transport stdio|http] [--port 8765]``."""

from __future__ import annotations

import argparse
import sys

from s2r_mcp.server import DEFAULT_PORT, LOOPBACK_HOST, build_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s2r_mcp", description="s2r MCP server (scene, object and check tools).")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default=LOOPBACK_HOST, help="HTTP only; must be 127.0.0.1 (anything else is refused)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port (default %(default)s)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.host != LOOPBACK_HOST:
        parser.error(f"refusing --host {args.host!r}: the HTTP transport binds {LOOPBACK_HOST} only")
    if not 0 < args.port < 65536:
        parser.error("--port must be 1..65535")
    app = build_server(args.host, args.port)
    app.run("stdio" if args.transport == "stdio" else "streamable-http")
    return 0


if __name__ == "__main__":
    sys.exit(main())
