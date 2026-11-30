"""Client of the sim worker (``src/sim/worker.py``): ZMQ REQ + msgpack. pyzmq and msgpack only, no sim imports.

``get_sim_client()`` returns a connected client when ``$S2R_SIM_WORKER`` (e.g. ``tcp://127.0.0.1:5590``) is set and the
worker answers ``ping``; otherwise None. A REQ socket is in lockstep (send, then receive), so after a timeout the
socket is closed and a new one is created for the next request.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Protocol, runtime_checkable

import msgpack
import zmq

from s2r_mcp.errors import SimUnavailable, ToolError

ENDPOINT_ENV = "S2R_SIM_WORKER"  # e.g. tcp://127.0.0.1:5590
PING_TIMEOUT_S = 3.0
DEFAULT_TIMEOUT_S = 60.0


@runtime_checkable
class SimClient(Protocol):
    """What the tools need from the sim worker. Every method returns a JSON-safe dict."""

    def settle_object(self, object_id: str, *, scene: str | None = None, timeout_s: float = 10.0) -> dict[str, Any]:
        """Drop the object for a short physics settle; report rest state, pose, mass and collision."""

    def settle_scene(self, scene: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
        """Settle every object placed in the scene."""


class ZmqSimClient:
    """REQ client. One request at a time (a lock serialises callers); every call returns the worker's ``result``."""

    def __init__(self, endpoint: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self._context = zmq.Context.instance()
        self._socket: zmq.Socket | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ transport
    def _connect(self) -> zmq.Socket:
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(self.endpoint)
        return socket

    def _drop_socket(self) -> None:
        if self._socket is not None:
            self._socket.close(0)
            self._socket = None

    def close(self) -> None:
        with self._lock:
            self._drop_socket()

    def request(self, op: str, timeout_s: float | None = None, **args: Any) -> Any:
        """Send ``{"op": op, **args}``; return ``result``. Raises SimUnavailable on timeout or a worker error."""
        wait = self.timeout_s if timeout_s is None else float(timeout_s)
        payload = msgpack.packb({"op": op, **args}, use_bin_type=True)
        with self._lock:
            if self._socket is None:
                self._socket = self._connect()
            try:
                self._socket.send(payload)
                if not self._socket.poll(int(wait * 1000)):
                    self._drop_socket()  # REQ lockstep: a socket that sent but never received is unusable
                    raise SimUnavailable(f"sim worker at {self.endpoint} did not answer {op!r} within {wait:g} s",
                                         {"endpoint": self.endpoint, "op": op, "timeout_s": wait})
                reply = msgpack.unpackb(self._socket.recv(), raw=False)
            except zmq.ZMQError as exc:
                self._drop_socket()
                raise SimUnavailable(f"sim worker at {self.endpoint} is unreachable: {exc}",
                                     {"endpoint": self.endpoint, "op": op}) from None
        if not isinstance(reply, dict) or "ok" not in reply:
            raise SimUnavailable(f"sim worker sent a malformed reply to {op!r}", {"endpoint": self.endpoint})
        if reply["ok"]:
            return reply.get("result")
        error = reply.get("error") or {}
        raise WorkerRequestError(str(error.get("message", "worker error")), str(error.get("code", "sim_error")), op)

    # ------------------------------------------------------------------------------------------ ops
    def ping(self, timeout_s: float = PING_TIMEOUT_S) -> dict[str, Any]:
        return self.request("ping", timeout_s=timeout_s)

    def settle_object(self, object_id: str, *, scene: str | None = None, timeout_s: float = 10.0,
                      drop_height_m: float = 0.03, max_seconds: float = 3.0) -> dict[str, Any]:
        args: dict[str, Any] = {"object": object_id, "drop_height_m": drop_height_m, "max_seconds": max_seconds}
        if scene:
            args["scene"] = scene
        return self.request("settle_object", timeout_s=max(timeout_s, 30.0), **args)

    def settle_scene(self, scene: str, *, timeout_s: float = 10.0, max_seconds: float = 3.0) -> dict[str, Any]:
        return self.request("settle_scene", timeout_s=max(timeout_s, 120.0), scene=scene, max_seconds=max_seconds)

    def preview(self, scene: str, *, task: str | None = None, cameras: Any = "all", width: int = 640,
                height: int = 480, timeout_s: float = 180.0) -> dict[str, Any]:
        return self.request("preview", timeout_s=timeout_s, scene=scene, task=task, cameras=cameras, width=width,
                            height=height)

    def object_views(self, object_id: str, *, n: int = 4, width: int = 512, height: int = 512,
                     timeout_s: float = 120.0) -> dict[str, Any]:
        return self.request("object_views", timeout_s=timeout_s, object=object_id, n=n, width=width, height=height)

    def dry_run(self, task: str, scene: str, *, episodes: int = 5, seed: int = 0, video: bool = True,
                video_dir: str | None = None, tasks_dir: str | None = None, scenes_root: str | None = None,
                timeout_s: float | None = None) -> dict[str, Any]:
        """Run ``episodes`` success-kind expert episodes of ``task`` in the worker (paths are container paths)."""
        args: dict[str, Any] = {"task": task, "scene": scene, "episodes": episodes, "seed": seed, "video": video}
        for key, value in (("video_dir", video_dir), ("tasks_dir", tasks_dir), ("scenes_root", scenes_root)):
            if value is not None:
                args[key] = value
        return self.request("dry_run", timeout_s=timeout_s or 300.0 + 150.0 * episodes, **args)

    def shutdown(self) -> None:
        self.request("shutdown", timeout_s=PING_TIMEOUT_S)


class WorkerRequestError(ToolError):
    """The worker answered with an error. ``bad_request`` and ``not_found`` map to the matching tool codes."""

    def __init__(self, message: str, worker_code: str, op: str) -> None:
        super().__init__(message, {"worker_code": worker_code, "op": op})
        self.worker_code = worker_code
        from s2r_mcp import errors

        self.code = {"bad_request": errors.VALIDATION_FAILED, "unknown_op": errors.VALIDATION_FAILED,
                     "not_found": errors.NOT_FOUND}.get(worker_code, errors.SIM_UNAVAILABLE)


def worker_endpoint() -> str | None:
    value = os.environ.get(ENDPOINT_ENV, "").strip()
    return value or None


def get_sim_client() -> ZmqSimClient | None:
    """A client for the worker at ``$S2R_SIM_WORKER`` when it answers ``ping``, else None."""
    endpoint = worker_endpoint()
    if endpoint is None:
        return None
    client = ZmqSimClient(endpoint)
    try:
        client.ping(timeout_s=PING_TIMEOUT_S)
    except ToolError:
        client.close()
        return None
    return client
