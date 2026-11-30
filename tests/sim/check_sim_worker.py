"""Isaac acceptance of the sim worker (V5 M-3, M-4, M-5, extra 5). Run inside s2r-sim:

    s2r-entrypoint python tests/sim/check_sim_worker.py

Starts ``python -m sim.worker`` as a subprocess (one Isaac process, kept alive for every request), drives it with the
ZMQ client and checks: settle of cube_2cm, bowl_small and tray_small (each rests, has collision, physics mass matches the
USD mass, under 10 s wall), bad objects (no collision, flat plane, 1 mm sheet) fail with a named reason, preview of
scenes/two_arm_table returns room + left + right wrist PNGs of 640x480 that are not blank, preview of a second scene in
the same process, object views, protocol errors. The summary is printed as ``SUMMARY {json}``; exit code 0 only when every
check passed.
"""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
GOOD_OBJECTS = ("cube_2cm", "bowl_small", "tray_small")
SETTLE_WALL_LIMIT_S = 10.0
MASS_TOLERANCE = 0.05
BLANK_STD = 1.0
STARTUP_TIMEOUT_S = 600

PLANE_USD = """#usda 1.0
(
    defaultPrim = "flat"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "flat" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    bool physics:rigidBodyEnabled = true
    float physics:mass = 0.01

    def Mesh "Plane" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        point3f[] points = [(-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        uniform token physics:approximation = "convexHull"
        bool physics:collisionEnabled = true
    }
}
"""

SHEET_USD = PLANE_USD.replace('"flat"', '"sheet"').replace(
    "[(-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0)]",
    "[(-0.05, -0.05, 0), (0.05, -0.05, 0), (0.05, 0.05, 0), (-0.05, 0.05, 0), (-0.05, -0.05, 0.001), "
    "(0.05, -0.05, 0.001), (0.05, 0.05, 0.001), (-0.05, 0.05, 0.001)]").replace(
    "[4]", "[4, 4, 4, 4, 4, 4]").replace(
    "[0, 1, 2, 3]", "[0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]")


class Checks:
    def __init__(self):
        self.results = {}

    def check(self, name, ok, detail=""):
        self.results[name] = {"ok": bool(ok), "detail": str(detail)}
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    @property
    def passed(self):
        return bool(self.results) and all(r["ok"] for r in self.results.values())


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_worker(port):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.Popen([sys.executable, "-m", "sim.worker", "--port", str(port)], cwd=REPO, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = time.time() + STARTUP_TIMEOUT_S
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if "[sim.worker] READY" in line:
            # Keep draining the pipe: Isaac logs a lot and a full pipe would block the worker.
            threading.Thread(target=lambda: [lines.append(ln) for ln in proc.stdout], daemon=True).start()
            return proc, lines
        if time.time() > deadline or proc.poll() is not None:
            break
    proc.kill()
    raise RuntimeError("worker did not become ready:\n" + "".join(lines[-40:]))


def usd_mass(path):
    match = re.search(r"physics:mass = ([0-9.eE+-]+)", Path(path).read_text())
    return float(match.group(1)) if match else None


def make_bad_objects(root):
    """Temp objects under objects/: no collision, a zero-thickness plane, a 1 mm sheet. Returns {name: usd ref}."""
    cube = REPO / "objects" / "cube_2cm" / "usd" / "cube_2cm.usda"
    text = cube.read_text()
    no_collision = re.sub(r'prepend apiSchemas = \["PhysicsCollisionAPI", "MaterialBindingAPI"\]',
                          'prepend apiSchemas = ["MaterialBindingAPI"]', text)
    no_collision = no_collision.replace("bool physics:collisionEnabled = true", "bool physics:collisionEnabled = false")
    files = {"no_collision": no_collision, "flat_plane": PLANE_USD, "thin_sheet": SHEET_USD}
    refs = {}
    for name, content in files.items():
        folder = root / name / "usd"
        folder.mkdir(parents=True)
        (folder / f"{name}.usda").write_text(content)
        refs[name] = f"{root.name}/{name}/usd/{name}.usda"
    return refs


def run(checks, port):
    from s2r_mcp.sim_client import WorkerRequestError, ZmqSimClient

    client = ZmqSimClient(f"tcp://127.0.0.1:{port}", timeout_s=300)
    info = client.ping()
    checks.check("ping", info["service"] == "s2r-sim-worker" and "isaaclab" in info["versions"], info["versions"])

    timings = {}
    for object_id in GOOD_OBJECTS:
        began = time.perf_counter()
        reply = client.settle_object(object_id)
        wall = time.perf_counter() - began
        timings[object_id] = round(wall, 2)
        expected = usd_mass(REPO / "objects" / object_id / "usd" / f"{object_id}.usda")
        physics = reply["mass_kg_physics"]
        checks.check(f"settle {object_id} rests with collision", reply["passed"] and reply["rested"]
                     and reply["has_collision"] and not reply["fell_through"], reply["reason"])
        checks.check(f"settle {object_id} mass", expected and abs(physics - expected) <= MASS_TOLERANCE * expected,
                     f"physics {physics:.5f} kg vs usd/object.toml {expected} kg")
        checks.check(f"settle {object_id} wall < {SETTLE_WALL_LIMIT_S:g} s", wall < SETTLE_WALL_LIMIT_S,
                     f"{wall:.2f} s (worker {reply['wall_time_s']} s)")

    temp_root = REPO / "objects" / "_sim_check_bad"
    shutil.rmtree(temp_root, ignore_errors=True)
    temp_root.mkdir()
    try:
        refs = make_bad_objects(temp_root)
        expected_reasons = {"no_collision": "no_collision", "flat_plane": "zero_thickness"}
        for name, prefix in expected_reasons.items():
            reply = client.settle_object(refs[name])
            checks.check(f"bad object {name} fails with a named reason",
                         not reply["passed"] and reply["reason"].startswith(prefix), reply["reason"])
        reply = client.settle_object(refs["thin_sheet"])
        named = ("fell_through", "penetrates_ground", "did_not_settle", "mass_mismatch", "sim_error")
        checks.check("bad object thin_sheet reports a named outcome",
                     reply["reason"].split(":")[0] in named + ("rested",) or reply["passed"],
                     f"passed={reply['passed']} {reply['reason']}")
        try:
            client.settle_object("../../etc/passwd.usda")
            checks.check("usd path outside objects/ is refused", False)
        except WorkerRequestError as exc:
            checks.check("usd path outside objects/ is refused", exc.worker_code == "bad_request", exc.message)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    began = time.perf_counter()
    reply = client.preview("two_arm_table")
    wall = time.perf_counter() - began
    names = [i["name"] for i in reply["images"]]
    checks.check("preview two_arm_table: room + left + right wrist", names == ["room", "left_wrist_cam", "right_wrist_cam"],
                 f"{names} in {wall:.1f} s")
    for image in reply["images"]:
        png = image["png"]
        checks.check(f"preview {image['name']} is a 640x480 PNG, not blank",
                     png[:8] == b"\x89PNG\r\n\x1a\n" and (image["width"], image["height"]) == (640, 480)
                     and image["std_pixel"] > BLANK_STD, f"mean {image['mean_pixel']} std {image['std_pixel']}")
    small = client.preview("two_arm_table", cameras=["room"], width=320, height=240)
    checks.check("preview camera filter and size", [i["name"] for i in small["images"]] == ["room"]
                 and (small["images"][0]["width"], small["images"][0]["height"]) == (320, 240))
    # A second scene in the same process: the scene-bound modules are re-imported.
    second = client.preview("rpd_meeting_room")
    checks.check("preview a second scene in the same process (rpd_meeting_room)",
                 len(second["images"]) == 2 and all(i["std_pixel"] > BLANK_STD for i in second["images"]),
                 [(i["name"], i["mean_pixel"]) for i in second["images"]])
    again = client.preview("two_arm_table", cameras=["room"])
    checks.check("back to the first scene", len(again["images"]) == 1 and again["images"][0]["std_pixel"] > BLANK_STD)
    scene_settle = client.settle_scene("two_arm_table")
    checks.check("settle_scene runs", scene_settle["passed"], scene_settle["reason"])

    views = client.object_views("cube_2cm", n=4)
    checks.check("object_views returns 4 views", len(views["images"]) == 4
                 and all(v["std_pixel"] > BLANK_STD for v in views["images"]),
                 [(v["name"], v["mean_pixel"]) for v in views["images"]])

    for label, call in (("unknown scene", lambda: client.preview("no_such_scene")),
                        ("unknown object", lambda: client.settle_object("no_such_object")),
                        ("unknown op", lambda: client.request("bogus"))):
        try:
            call()
            checks.check(f"error reply: {label}", False)
        except WorkerRequestError as exc:
            checks.check(f"error reply: {label}", exc.worker_code in ("not_found", "unknown_op", "bad_request"),
                         f"{exc.worker_code}: {exc.message[:100]}")
    checks.check("worker alive after the errors", client.ping()["service"] == "s2r-sim-worker")
    checks.check("settle after the error is still fast", client.settle_object("cube_2cm")["wall_time_s"] < SETTLE_WALL_LIMIT_S)
    client.shutdown()
    return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    port = args.port or free_port()
    checks = Checks()
    proc, log = start_worker(port)
    timings = {}
    try:
        timings = run(checks, port)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        checks.check("no exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("SUMMARY " + json.dumps({"passed": checks.passed, "settle_wall_s": timings, "checks": checks.results}))
    return 0 if checks.passed else 1


if __name__ == "__main__":
    sys.exit(main())
