"""ZmqSimClient against an in-process worker speaking the real protocol; settle through check_object / check_scene."""

from __future__ import annotations

import os
import time
import unittest

import msgpack
import zmq
from fake_sim_worker import FakeWorker, free_endpoint
from mcp_testkit import McpCase, run_session

from s2r_mcp import sim_client
from s2r_mcp.errors import SimUnavailable
from s2r_mcp.sim_client import WorkerRequestError, ZmqSimClient, get_sim_client

CUBE = dict(id="cube", kind="primitive", material="pla", shape={"type": "box", "size": [0.03, 0.03, 0.03]})


def by_name(report):
    return {c["name"]: c for c in report["checks"]}


class ClientProtocolTest(unittest.TestCase):
    def test_ping_and_ops_round_trip(self):
        with FakeWorker() as worker:
            client = ZmqSimClient(worker.endpoint, timeout_s=5)
            self.addCleanup(client.close)
            self.assertEqual(client.ping()["service"], "fake")
            reply = client.settle_object("cube", scene="lab")
            self.assertTrue(reply["passed"])
            self.assertEqual(worker.calls[-1], {"op": "settle_object", "object": "cube", "scene": "lab"})
            self.assertTrue(client.settle_scene("lab")["passed"])
            images = client.preview("lab", cameras=["room"], width=64, height=48)["images"]
            self.assertEqual([i["name"] for i in images], ["room"])
            self.assertIsInstance(images[0]["png"], bytes)
            self.assertEqual(len(client.object_views("cube", n=3, width=32, height=32)["images"]), 3)

    def test_worker_errors_keep_their_code(self):
        with FakeWorker() as worker:
            client = ZmqSimClient(worker.endpoint, timeout_s=5)
            self.addCleanup(client.close)
            with self.assertRaises(WorkerRequestError) as raised:
                client.settle_object("ghost")
            self.assertEqual(raised.exception.code, "not_found")
            self.assertEqual(raised.exception.details["worker_code"], "not_found")
            with self.assertRaises(WorkerRequestError) as unknown:
                client.request("bogus_op")
            self.assertEqual(unknown.exception.code, "validation_failed")
            self.assertIn("unknown op", unknown.exception.message)
            self.assertTrue(client.ping())  # the worker survived

    def test_bad_arguments_are_a_bad_request(self):
        with FakeWorker() as worker:
            client = ZmqSimClient(worker.endpoint, timeout_s=5)
            self.addCleanup(client.close)
            with self.assertRaises(WorkerRequestError) as raised:
                client.request("settle_object", nonsense=1)
            self.assertEqual(raised.exception.worker_code, "bad_request")

    def test_raw_malformed_request_gets_an_error_reply(self):
        with FakeWorker() as worker:
            context = zmq.Context.instance()
            socket = context.socket(zmq.REQ)
            self.addCleanup(socket.close, 0)
            socket.connect(worker.endpoint)
            socket.send(b"\xc1not msgpack")
            reply = msgpack.unpackb(socket.recv(), raw=False)
            self.assertFalse(reply["ok"])
            self.assertEqual(reply["error"]["code"], "bad_request")
            socket.send(msgpack.packb([1, 2, 3]))
            self.assertEqual(msgpack.unpackb(socket.recv(), raw=False)["error"]["code"], "bad_request")

    def test_timeout_recreates_the_socket(self):
        with FakeWorker(delay_s=1.0) as worker:
            client = ZmqSimClient(worker.endpoint, timeout_s=5)
            self.addCleanup(client.close)
            self.assertTrue(client.ping())
            first = client._socket
            began = time.perf_counter()
            with self.assertRaises(SimUnavailable) as raised:
                client.request("settle_scene", timeout_s=0.2, scene="lab")
            self.assertLess(time.perf_counter() - began, 0.9)
            self.assertIn("did not answer", raised.exception.message)
            self.assertIsNone(client._socket)  # REQ lockstep: the stuck socket is gone
            time.sleep(1.0)  # let the late reply go to the closed peer
            self.assertTrue(client.ping())  # a fresh socket works
            self.assertIsNot(client._socket, first)
            self.assertTrue(client.request("settle_scene", timeout_s=5, scene="lab")["passed"])

    def test_nothing_listening_times_out(self):
        client = ZmqSimClient(free_endpoint(), timeout_s=0.3)
        self.addCleanup(client.close)
        with self.assertRaises(SimUnavailable):
            client.ping(timeout_s=0.3)
        with self.assertRaises(SimUnavailable):
            client.ping(timeout_s=0.3)  # still usable after the first failure

    def test_shutdown_stops_the_worker(self):
        worker = FakeWorker()
        with worker:
            client = ZmqSimClient(worker.endpoint, timeout_s=5)
            self.addCleanup(client.close)
            client.shutdown()
            worker._thread.join(5)
            self.assertFalse(worker._thread.is_alive())


class GetSimClientTest(McpCase):
    def test_none_without_endpoint(self):
        self.assertIsNone(get_sim_client())

    def test_none_when_endpoint_is_dead(self):
        os.environ["S2R_SIM_WORKER"] = free_endpoint()
        original = sim_client.PING_TIMEOUT_S
        sim_client.PING_TIMEOUT_S = 0.3
        self.addCleanup(setattr, sim_client, "PING_TIMEOUT_S", original)
        self.assertIsNone(get_sim_client())

    def test_client_when_worker_answers(self):
        with FakeWorker() as worker:
            os.environ["S2R_SIM_WORKER"] = worker.endpoint
            client = get_sim_client()
            self.assertIsInstance(client, ZmqSimClient)
            self.addCleanup(client.close)
            self.assertIsInstance(client, sim_client.SimClient)


class SettleThroughToolsTest(McpCase):
    def _with_worker(self, worker):
        os.environ["S2R_SIM_WORKER"] = worker.endpoint

    def test_good_object_settle_passes_and_reports_wall_time(self):
        async def body(s):
            await s.ok("create_object", **CUBE)
            return await s.ok("check_object", object_id="cube")

        with FakeWorker() as worker:
            self._with_worker(worker)
            report = run_session(body)
        settle = by_name(report)["settle"]
        self.assertEqual(settle["status"], "passed", settle)
        self.assertIn("wall 0.9 s", settle["reason"])
        self.assertTrue(report["ok"], report)

    def test_fell_through_fails_with_named_reason(self):
        async def body(s):
            await s.ok("create_object", **{**CUBE, "id": "thin"})
            return await s.ok("check_object", object_id="thin")

        with FakeWorker() as worker:
            self._with_worker(worker)
            report = run_session(body)
        settle = by_name(report)["settle"]
        self.assertEqual(settle["status"], "failed")
        self.assertTrue(settle["reason"].startswith("fell_through"), settle)
        self.assertFalse(report["ok"])

    def test_mass_mismatch_fails(self):
        async def body(s):
            await s.ok("create_object", **{**CUBE, "id": "heavy"})
            return await s.ok("check_object", object_id="heavy")

        with FakeWorker() as worker:
            self._with_worker(worker)
            report = run_session(body)
        settle = by_name(report)["settle"]
        self.assertEqual(settle["status"], "failed")
        self.assertTrue(settle["reason"].startswith("mass_mismatch"), settle)

    def test_worker_rejection_is_a_failed_settle_not_a_crash(self):
        async def body(s):
            await s.ok("create_object", **{**CUBE, "id": "ghost"})
            return await s.ok("check_object", object_id="ghost")

        with FakeWorker() as worker:
            self._with_worker(worker)
            report = run_session(body)
        settle = by_name(report)["settle"]
        self.assertEqual(settle["status"], "failed")
        self.assertIn("no USD file", settle["reason"])

    def test_dead_worker_skips_with_reason(self):
        os.environ["S2R_SIM_WORKER"] = free_endpoint()
        original = sim_client.PING_TIMEOUT_S
        sim_client.PING_TIMEOUT_S = 0.3
        self.addCleanup(setattr, sim_client, "PING_TIMEOUT_S", original)

        async def body(s):
            await s.ok("create_object", **CUBE)
            return await s.ok("check_object", object_id="cube")

        settle = by_name(run_session(body))["settle"]
        self.assertEqual(settle, {"name": "settle", "status": "skipped", "reason": "sim worker not connected"})

    def test_scene_settle_uses_the_worker(self):
        async def body(s):
            await s.ok("create_scene", name="lab", kind="empty_table", table={"size_m": [0.8, 1.2], "height_m": 0.75})
            await s.ok("place_arm", scene="lab", id="right", position=[-0.3, -0.15])
            return await s.ok("check_scene", scene="lab")

        with FakeWorker() as worker:
            self._with_worker(worker)
            report = run_session(body)
            self.assertIn({"op": "settle_scene", "scene": "lab"}, worker.calls)
        settle = by_name(report)["settle"]
        self.assertEqual(settle["status"], "passed", settle)
        self.assertIn("wall 2.0 s", settle["reason"])


if __name__ == "__main__":
    unittest.main()
