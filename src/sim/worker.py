"""The sim worker: one long-running Isaac process that serves settle, preview and object-view requests.

Run it inside the s2r-sim container (``s2r sim-worker --port 5590``). It starts AppLauncher once (headless, cameras
enabled) and then answers a ZMQ REP socket, one request at a time. Requests and replies are msgpack maps:

    {"op": "ping"}                      -> {"ok": true, "result": {...}}
    {"op": "bogus"}                     -> {"ok": false, "error": {"code": "unknown_op", "message": "..."}}

Ops: ping, settle_object, settle_scene, preview, object_views, dry_run, shutdown. Every request builds its own env and closes it
again; the app stays alive. This module never touches teleop, a real robot, serial ports or LeRobot robots.
Isaac imports happen only after AppLauncher, inside the op functions (the protocol part is importable on the host).
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

import msgpack
import numpy as np

DEFAULT_PORT = 5590
POLL_MS = 200
OP_NAMES = ("ping", "settle_object", "settle_scene", "preview", "object_views", "dry_run", "shutdown")
BAD_REQUEST = "bad_request"
UNKNOWN_OP = "unknown_op"
SIM_ERROR = "sim_error"


class OpError(Exception):
    """An op failed with a stable code (``bad_request``, ``not_found``, ``sim_error``...)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _pack_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")


def pack(message: dict[str, Any]) -> bytes:
    return msgpack.packb(message, use_bin_type=True, default=_pack_default)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, raw=False)


class Dispatcher:
    """Maps one decoded request to one reply. ``shutdown`` sets ``stop``; every other failure becomes an error reply."""

    def __init__(self, ops: dict[str, Callable[..., Any]]) -> None:
        self.ops = dict(ops)
        self.stop = False
        self.started = time.time()
        self.served = 0

    def handle(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            return _error(BAD_REQUEST, "a request is a map with a string 'op'")
        op = request["op"]
        if op == "shutdown":
            self.stop = True
            return {"ok": True, "result": {"stopping": True}}
        fn = self.ops.get(op)
        if fn is None:
            return _error(UNKNOWN_OP, f"unknown op {op!r}; ops: {sorted(set(self.ops) | {'shutdown'})}")
        args = {k: v for k, v in request.items() if k != "op"}
        try:
            result = fn(**args)
        except OpError as exc:
            return _error(exc.code, exc.message)
        except TypeError as exc:
            if "argument" in str(exc):
                return _error(BAD_REQUEST, f"bad arguments for {op}: {exc}")
            return self._crash(op)
        except Exception as exc:  # noqa: BLE001 - the worker must survive any op
            if hasattr(exc, "code") and hasattr(exc, "message"):
                return _error(str(exc.code), str(exc.message))
            return self._crash(op)
        finally:
            self.served += 1
        return {"ok": True, "result": result}

    @staticmethod
    def _crash(op: str) -> dict[str, Any]:
        text = traceback.format_exc()
        print(f"[sim.worker] op {op} crashed:\n{text}", file=sys.stderr, flush=True)
        last = text.strip().splitlines()[-1]
        return _error(SIM_ERROR, f"{op} failed: {last[:500]}")


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


def serve(dispatcher: Dispatcher, port: int, bind: str = "0.0.0.0", ready: Callable[[int], None] | None = None) -> None:
    """Serve ``dispatcher`` on tcp://<bind>:<port> until a shutdown request. ``port`` 0 picks a free port."""
    import zmq

    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    try:
        if port == 0:
            port = socket.bind_to_random_port(f"tcp://{bind}")
        else:
            socket.bind(f"tcp://{bind}:{port}")
        if ready is not None:
            ready(port)
        while not dispatcher.stop:
            if not socket.poll(POLL_MS):
                continue
            data = socket.recv()
            try:
                reply = dispatcher.handle(unpack(data))
            except Exception as exc:  # noqa: BLE001 - undecodable bytes
                reply = _error(BAD_REQUEST, f"cannot decode the request: {type(exc).__name__}")
            socket.send(pack(reply))
    finally:
        socket.close(0)


# ------------------------------------------------------------------------------------------------ Isaac ops
def _versions() -> dict[str, str]:
    from importlib import metadata

    out = {"python": platform.python_version()}
    for package in ("isaaclab", "isaacsim", "torch", "warp-lang", "newton", "pyzmq", "msgpack"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out


def build_ops(device: str, started: float) -> dict[str, Callable[..., Any]]:
    """The op table. Op bodies import the sim modules (and with them Isaac) on first use, after AppLauncher."""

    def ping() -> dict[str, Any]:
        return {"service": "s2r-sim-worker", "uptime_s": round(time.time() - started, 1), "pid": os.getpid(),
                "versions": _versions(), "ops": list(OP_NAMES), "device": device}

    def settle_object(object: str, drop_height_m: float = 0.03, max_seconds: float = 3.0,
                      scene: str | None = None) -> dict[str, Any]:  # noqa: A002
        from sim.worker_settle import settle_object as run

        return run(object, drop_height_m=drop_height_m, max_seconds=max_seconds, device=device)

    def settle_scene(scene: str, max_seconds: float = 3.0) -> dict[str, Any]:
        from sim.worker_scene import settle_scene as run

        return run(scene, max_seconds=max_seconds, device=device)

    def preview(scene: str, task: str | None = None, cameras: Any = "all", width: int = 640,
                height: int = 480) -> dict[str, Any]:
        from sim.worker_scene import preview as run

        return run(scene, task=task, cameras=cameras, width=width, height=height, device=device)

    def object_views(object: str, n: int = 4, width: int = 512, height: int = 512) -> dict[str, Any]:  # noqa: A002
        from sim.worker_views import object_views as run

        return run(object, n=n, width=width, height=height, device=device)

    def dry_run(task: str, scene: str, episodes: int = 5, seed: int = 0, video: bool = True,
                video_dir: str | None = None, tasks_dir: str | None = None,
                scenes_root: str | None = None) -> dict[str, Any]:
        from sim.worker_dry_run import dry_run as run

        return run(task, scene, episodes=episodes, seed=seed, video=video, video_dir=video_dir, tasks_dir=tasks_dir,
                   scenes_root=scenes_root, device=device)

    return {"ping": ping, "settle_object": settle_object, "settle_scene": settle_scene, "preview": preview,
            "object_views": object_views, "dry_run": dry_run}


def _wrap_worker_errors(ops: dict[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
    """Turn the sim helpers' WorkerError into OpError (the helpers do not import this module)."""

    def wrap(fn):
        def inner(**kwargs):
            from sim.worker_util import WorkerError

            try:
                return fn(**kwargs)
            except WorkerError as exc:
                raise OpError(exc.code, exc.message) from None

        inner.__name__ = fn.__name__
        return inner

    return {name: wrap(fn) for name, fn in ops.items()}


def warm_up(ops: dict[str, Callable[..., Any]]) -> None:
    """Settle two library objects (a primitive and a mesh collider) and render one, so no request is a cold one."""
    from core.objects import library

    ids = library.list_objects()
    chosen = [i for i in ("cube_2cm", "bowl_small") if i in ids] or ids[:2]
    for object_id in chosen:
        began = time.time()
        try:
            ops["settle_object"](object=object_id)
            print(f"[sim.worker] warm-up {object_id}: {time.time() - began:.1f} s", flush=True)
        except Exception as exc:  # noqa: BLE001 - warm-up is best effort
            print(f"[sim.worker] warm-up {object_id} failed: {exc}", file=sys.stderr, flush=True)
    # The first render of a dynamic object must happen before any scene env does (see the README).
    if chosen:
        began = time.time()
        try:
            ops["object_views"](object=chosen[0], n=1, width=64, height=64)
            print(f"[sim.worker] warm-up render: {time.time() - began:.1f} s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[sim.worker] warm-up render failed: {exc}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac sim worker: settle, preview and object views over ZMQ.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--bind", default="0.0.0.0", help="Address to listen on (default all interfaces).")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip the start-up settle of two library objects (kernel compilation happens there).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # The worker serves bare scenes: no task is registered at import, and the arm is the default SO-101.
    os.environ["S2R_TASK"] = ""
    os.environ.setdefault("S2R_ARM", "so101")
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    launcher_args = parser.parse_args([])
    launcher_args.headless = True
    launcher_args.enable_cameras = True
    launcher_args.device = args.device
    app = AppLauncher(launcher_args).app
    started = time.time()
    try:
        ops = _wrap_worker_errors(build_ops(args.device, started))
        dispatcher = Dispatcher(ops)
        if not args.no_warmup:
            warm_up(ops)
        serve(dispatcher, args.port, args.bind,
              ready=lambda port: print(f"[sim.worker] READY tcp://{args.bind}:{port}", flush=True))
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
