"""An in-process sim worker for host tests: the real ``sim.worker`` Dispatcher + ZMQ loop with fake op bodies."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import zmq

from sim.worker import Dispatcher, OpError, serve
from sim.worker_util import encode_png


def solid_png(width: int, height: int, value: int, noise: bool = True) -> tuple[bytes, float, float]:
    """PNG bytes of a (noisy) grey image plus its mean and std."""
    rng = np.random.default_rng(value)
    image = np.full((height, width, 3), value, dtype=np.uint8)
    if noise:
        image = np.clip(image.astype(int) + rng.integers(-20, 21, image.shape), 0, 255).astype(np.uint8)
    return encode_png(image), float(image.mean()), float(image.std())


def fake_ops(calls: list[dict[str, Any]]) -> dict[str, Any]:
    def record(op, **kwargs):
        calls.append({"op": op, **kwargs})

    def ping():
        return {"service": "fake", "uptime_s": 1.0, "versions": {"python": "x"}, "ops": ["ping"]}

    def settle_object(object, drop_height_m=0.03, max_seconds=3.0, scene=None):  # noqa: A002
        record("settle_object", object=object, scene=scene)
        if object == "ghost":
            raise OpError("not_found", "object 'ghost' has no USD file")
        if object == "thin":
            return {"object": object, "passed": False, "rested": False, "fell_through": True,
                    "reason": "fell_through: the object fell through the ground", "wall_time_s": 1.5,
                    "mass_kg_physics": 0.01, "mass_kg_expected": 0.01, "has_collision": True}
        if object == "heavy":  # physics mass disagrees with the definition
            return {"object": object, "passed": True, "rested": True, "settle_time_s": 0.1,
                    "reason": "rested", "wall_time_s": 0.7, "mass_kg_physics": 0.5, "mass_kg_expected": 0.01,
                    "has_collision": True}
        return {"object": object, "passed": True, "rested": True, "settle_time_s": 0.1,
                "reason": "rested on the ground with collision and the expected mass", "wall_time_s": 0.9,
                "mass_kg_physics": 0.0099, "mass_kg_expected": 0.0099, "has_collision": True}

    def settle_scene(scene, max_seconds=3.0):
        record("settle_scene", scene=scene)
        return {"scene": scene, "passed": True, "reason": "1 object(s) at rest", "wall_time_s": 2.0, "objects": []}

    def preview(scene, task=None, cameras="all", width=640, height=480):
        record("preview", scene=scene, task=task, cameras=cameras, width=width, height=height)
        names = [("room", "room", None, 40), ("left_wrist_cam", "wrist", "left", 90), ("right_wrist_cam", "wrist",
                                                                                          "right", 120)]
        if cameras not in ("all", None):
            names = [n for n in names if n[0] in cameras]
        images = []
        for name, key, owner, value in names:
            png, mean, std = solid_png(width, height, value, noise=name != "right_wrist_cam" or scene != "blank")
            images.append({"name": name, "key": key, "owner": owner, "entity": "camera_" + name, "width": width,
                           "height": height, "mean_pixel": mean, "std_pixel": std, "png": png})
        return {"scene": scene, "task": task, "images": images, "objects": [], "wall_time_s": 3.0}

    def object_views(object, n=4, width=512, height=512):  # noqa: A002
        record("object_views", object=object, n=n)
        images = []
        for i in range(n):
            png, mean, std = solid_png(width, height, 100 + i)
            images.append({"name": f"view_{i}", "width": width, "height": height, "mean_pixel": mean,
                           "std_pixel": std, "png": png})
        return {"object": object, "images": images, "wall_time_s": 1.0}

    return {"ping": ping, "settle_object": settle_object, "settle_scene": settle_scene, "preview": preview,
            "object_views": object_views}


class FakeWorker:
    """Runs ``serve`` in a thread on a free port. ``delay_s`` makes every reply late (for timeout tests)."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.dispatcher = Dispatcher(fake_ops(self.calls))
        if delay_s:
            inner = self.dispatcher.handle

            def slow(request):
                if isinstance(request, dict) and request.get("op") != "ping":
                    time.sleep(delay_s)
                return inner(request)

            self.dispatcher.handle = slow
        self.port = 0
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        serve(self.dispatcher, 0, "127.0.0.1", ready=self._on_ready)

    def _on_ready(self, port: int) -> None:
        self.port = port
        self._ready.set()

    @property
    def endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def __enter__(self) -> "FakeWorker":
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("fake worker did not start")
        return self

    def __exit__(self, *exc) -> None:
        self.dispatcher.stop = True
        self._thread.join(5)


def free_endpoint() -> str:
    """An endpoint nothing listens on."""
    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    socket.close(0)
    return f"tcp://127.0.0.1:{port}"


def decode_png(data: bytes) -> np.ndarray:
    """Decode a non-interlaced 8-bit RGB/RGBA PNG written by ``encode_png`` (filter 0 only)."""
    import struct
    import zlib

    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, width = 8, b"", 0
    height = channels = 0
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if tag == b"IHDR":
            width, height, _, color, *_ = struct.unpack(">IIBBBBB", body)
            channels = 3 if color == 2 else 4
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + width * channels)
    assert not raw[:, 0].any(), "unexpected PNG row filters"
    return raw[:, 1:].reshape(height, width, channels)
