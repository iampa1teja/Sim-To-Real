"""Host tests of the sim worker's pure parts: dispatcher, op table, PNG encoder, geometry and settle rules.

No Isaac: sim.worker keeps every Isaac import inside functions, so this runs on the host CPU.
"""

import ast
import struct
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp"))

from sim import worker, worker_util  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src"


def decode(png):
    pos, idat, ihdr = 8, b"", None
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos:pos + 4])
        tag, body = png[pos + 4:pos + 8], png[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, _, color, *_ = ihdr
    channels = 3 if color == 2 else 4
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(height, 1 + width * channels)
    return raw[:, 1:].reshape(height, width, channels)


class DispatcherTest(unittest.TestCase):
    def make(self):
        def echo(value, scale=1):
            return {"value": value * scale, "arr": np.array([1.0, 2.0]), "np": np.float32(0.5)}

        def boom():
            raise RuntimeError("kaboom")

        def missing():
            raise worker.OpError("not_found", "no such thing")

        return worker.Dispatcher({"echo": echo, "boom": boom, "missing": missing})

    def test_ok_reply_and_packing_of_numpy_values(self):
        reply = self.make().handle({"op": "echo", "value": 3, "scale": 2})
        self.assertTrue(reply["ok"])
        packed = worker.unpack(worker.pack(reply))
        self.assertEqual(packed["result"]["value"], 6)
        self.assertEqual(packed["result"]["arr"], [1.0, 2.0])
        self.assertAlmostEqual(packed["result"]["np"], 0.5)

    def test_bytes_survive_the_wire(self):
        data = bytes(range(256))
        self.assertEqual(worker.unpack(worker.pack({"png": data}))["png"], data)

    def test_error_replies(self):
        d = self.make()
        cases = {"unknown_op": {"op": "nope"}, "bad_request": {"op": "echo", "wrong": 1},
                 "sim_error": {"op": "boom"}, "not_found": {"op": "missing"}}
        for code, request in cases.items():
            with self.subTest(code=code):
                reply = d.handle(request)
                self.assertFalse(reply["ok"])
                self.assertEqual(reply["error"]["code"], code)
                self.assertTrue(reply["error"]["message"])
        for junk in (None, [], {"no": "op"}, {"op": 3}):
            with self.subTest(junk=junk):
                self.assertEqual(d.handle(junk)["error"]["code"], "bad_request")

    def test_crash_does_not_leak_a_traceback(self):
        reply = self.make().handle({"op": "boom"})
        self.assertIn("kaboom", reply["error"]["message"])
        self.assertNotIn("Traceback", reply["error"]["message"])

    def test_shutdown_sets_stop(self):
        d = self.make()
        self.assertFalse(d.stop)
        self.assertTrue(d.handle({"op": "shutdown"})["ok"])
        self.assertTrue(d.stop)

    def test_op_table_covers_the_protocol(self):
        ops = worker.build_ops("cuda:0", 0.0)
        self.assertEqual(set(ops) | {"shutdown"}, set(worker.OP_NAMES))
        info = ops["ping"]()
        self.assertEqual(info["ops"], list(worker.OP_NAMES))
        self.assertIn("python", info["versions"])


class WorkerStaysClearOfHardwareTest(unittest.TestCase):
    FORBIDDEN = ("serial", "lerobot", "sim.teleop", "sim.recording", "core.scripts.real_rollout", "feetech",
                 "dynamixel", "scservo", "core.calibration", "core.policy_client")

    def test_worker_modules_import_nothing_forbidden_and_no_isaac_at_module_level(self):
        for name in ("worker", "worker_util", "worker_settle", "worker_scene", "worker_views"):
            tree = ast.parse((SRC / "sim" / f"{name}.py").read_text())
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                for module in modules:
                    with self.subTest(file=name, module=module):
                        self.assertFalse(module.startswith(self.FORBIDDEN), module)
            for node in tree.body:  # module level only
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                for module in modules:
                    with self.subTest(file=name, module=module, level="module"):
                        self.assertFalse(module.split(".")[0] in ("isaaclab", "isaacsim", "omni", "pxr", "torch",
                                                                  "warp", "gymnasium"), module)


class PngTest(unittest.TestCase):
    def test_round_trip_rgb_and_rgba(self):
        rng = np.random.default_rng(0)
        for channels in (3, 4):
            with self.subTest(channels=channels):
                image = rng.integers(0, 256, (7, 11, channels), dtype=np.uint8)
                png = worker_util.encode_png(image)
                self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
                np.testing.assert_array_equal(decode(png), image)

    def test_rejects_bad_images(self):
        for bad in (np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32), np.zeros((4, 4, 2), np.uint8)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with self.assertRaises(ValueError):
                    worker_util.encode_png(bad)


class GeometryTest(unittest.TestCase):
    def test_look_at_quaternion_points_minus_z_at_the_target(self):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            eye = rng.uniform(-1, 1, 3) + np.array([0, 0, 1.5])
            target = rng.uniform(-0.2, 0.2, 3)
            m = worker_util.quat_xyzw_to_matrix(worker_util.look_at_quat_xyzw(eye, target))
            forward = -m[:, 2]
            want = (target - eye) / np.linalg.norm(target - eye)
            with self.subTest(seed=seed):
                np.testing.assert_allclose(forward, want, atol=1e-9)
                self.assertGreater(m[2, 1], 0.0)  # +Y of the camera tilts up

    def test_orbit_views_surround_the_centre(self):
        views = worker_util.orbit_views(4, 0.3, 0.2, (0, 0, 0.01))
        self.assertEqual(len(views), 4)
        for view in views:
            eye = np.asarray(view["position"])
            self.assertAlmostEqual(float(np.hypot(eye[0], eye[1])), 0.3)
        self.assertEqual(len({tuple(np.round(v["position"], 6)) for v in views}), 4)

    def test_lowest_point_of_a_tilted_box(self):
        lo, hi = (-0.01,) * 3, (0.01,) * 3
        self.assertAlmostEqual(worker_util.lowest_point_z((0, 0, 0.01), (0, 0, 0, 1), lo, hi), 0.0)
        s = np.sin(np.pi / 8)
        tilted = worker_util.lowest_point_z((0, 0, 0.01), (s, 0, 0, np.cos(np.pi / 8)), lo, hi)  # 45 deg about x
        self.assertLess(tilted, -0.003)


class SettleRulesTest(unittest.TestCase):
    base = dict(has_collision=True, rested=True, fell_through=False, max_penetration_m=0.001,
                mass_physics=0.01, mass_expected=0.01)

    def verdict(self, **change):
        return worker_util.classify_settle(**{**self.base, **change})

    def test_each_failure_is_named(self):
        self.assertTrue(self.verdict()[0])
        cases = {"no_collision": dict(has_collision=False), "fell_through": dict(fell_through=True, rested=False),
                 "mass_not_positive": dict(mass_physics=0.0), "penetrates_ground": dict(max_penetration_m=0.02),
                 "did_not_settle": dict(rested=False), "mass_mismatch": dict(mass_physics=0.02)}
        for prefix, change in cases.items():
            with self.subTest(prefix=prefix):
                passed, reason = self.verdict(**change)
                self.assertFalse(passed)
                self.assertTrue(reason.startswith(prefix), reason)

    def test_unknown_expected_mass_skips_the_comparison(self):
        self.assertTrue(self.verdict(mass_expected=None)[0])

    def test_rest_detector_needs_a_quiet_window(self):
        d = worker_util.RestDetector(0.1)
        times = [0.1 * (i + 1) for i in range(10)]
        speeds = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        flags = [d.update(t, v, 0.0) for t, v in zip(times, speeds)]
        self.assertFalse(any(flags[:4]))
        self.assertTrue(flags[4])
        self.assertAlmostEqual(d.rested_at, 0.2, places=6)
        self.assertFalse(d.update(1.1, 1.0, 0.0))
        self.assertIsNone(d.rested_at)


class ObjectResolveTest(unittest.TestCase):
    def test_ids_paths_and_escapes(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "objects"
            (root / "box" / "usd").mkdir(parents=True)
            (root / "box" / "usd" / "box.usda").write_text("#usda 1.0\n")
            outside = Path(tmp) / "evil.usda"
            outside.write_text("#usda 1.0\n")
            saved = os.environ.get("S2R_OBJECTS_DIR")
            os.environ["S2R_OBJECTS_DIR"] = str(root)
            try:
                path, name = worker_util.resolve_object_usd("box")
                self.assertEqual((path.name, name), ("box.usda", "box"))
                path, name = worker_util.resolve_object_usd("box/usd/box.usda")
                self.assertEqual(name, "box")
                for bad, code in (("../evil.usda", "bad_request"), (str(outside), "bad_request"),
                                  ("ghost", "not_found"), ("Bad Id", "bad_request"), ("", "bad_request"),
                                  ("box/usd/missing.usda", "not_found")):
                    with self.subTest(bad=bad):
                        with self.assertRaises(worker_util.WorkerError) as raised:
                            worker_util.resolve_object_usd(bad)
                        self.assertEqual(raised.exception.code, code)
            finally:
                if saved is None:
                    os.environ.pop("S2R_OBJECTS_DIR", None)
                else:
                    os.environ["S2R_OBJECTS_DIR"] = saved


if __name__ == "__main__":
    unittest.main()
