import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

POLICY = Path(__file__).resolve().parents[2] / "policies" / "groot_n17"
ONE = ["j0.pos", "j1.pos", "j2.pos", "j3.pos", "j4.pos", "g.pos"]
TWO = [f"{s}_{n}" for s in ("left", "right") for n in ONE]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_server():
    stub = types.ModuleType("policy_server.contract")
    stub.ServerPolicy = type("ServerPolicy", (), {})
    saved = {k: sys.modules.get(k) for k in ("policy_server", "policy_server.contract", "joint_groups")}
    sys.modules["policy_server"] = types.ModuleType("policy_server")
    sys.modules["policy_server.contract"] = stub
    sys.path.insert(0, str(POLICY))
    try:
        return _load("_groot_server_under_test", POLICY / "server.py")
    finally:
        sys.path.remove(str(POLICY))
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class FakePolicy:
    """Echoes the state back as the action chunk (T=3), per GR00T key."""

    def get_action(self, obs):
        out = {k: np.repeat(v, 3, axis=1) + np.arange(3).reshape(1, 3, 1) for k, v in obs["state"].items()}
        return out, {}


class JointSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _load_server()
        cls.groups = _load("_jg_test", POLICY / "joint_groups.py")
        cls.client_mod = _load("_groot_client_under_test", POLICY / "client.py")

    def _client(self):
        return self.client_mod.Gr00tN17ClientPolicy(("room",), True)

    def _images(self):
        return {"room": np.zeros((4, 4, 3), np.uint8)}

    def test_six_joint_unchanged(self):
        state = np.arange(6, dtype=np.float32)
        request = self._client().build_request(state, self._images(), "go")
        self.assertEqual(set(request), {"state", "images", "instruction"})
        obs = self.server.build_observation(request)
        np.testing.assert_array_equal(obs["state"]["single_arm"], state[None, None, :5])
        np.testing.assert_array_equal(obs["state"]["gripper"], state[None, None, 5:6])
        # named path gives identical arrays and identical decoded actions
        named = self.server.build_observation(
            self._client().build_request(state, self._images(), "go", joint_names=ONE))
        for key in obs["state"]:
            np.testing.assert_array_equal(named["state"][key], obs["state"][key])
        action, _ = FakePolicy().get_action(obs)
        old = self.server.decode_action(action)
        new = self.groups.join_actions(action, ONE)
        self.assertEqual(old.dtype, new.dtype)
        np.testing.assert_array_equal(old, new)
        self.assertEqual(old.shape, (3, 6))

    def test_twelve_joint_round_trip(self):
        state = np.arange(12, dtype=np.float32)
        request = self._client().build_request(state, self._images(), "go", joint_names=TWO)
        self.assertEqual(request["joint_names"], TWO)
        obs = self.server.build_observation(request)
        self.assertEqual(set(obs["state"]), {"left_single_arm", "left_gripper", "right_single_arm", "right_gripper"})
        np.testing.assert_array_equal(obs["state"]["right_single_arm"][0, 0], state[6:11])
        action, _ = FakePolicy().get_action(obs)
        chunk = self.groups.join_actions(action, TWO)
        self.assertEqual(chunk.shape, (3, 12))
        np.testing.assert_array_equal(chunk[0], state)
        split = self._client().split_actions(chunk, TWO)
        self.assertEqual(set(split), {"left", "right"})
        self.assertEqual(split["left"].shape, (3, 6))
        np.testing.assert_array_equal(split["right"][1], state[6:] + 1)

    def test_names_order_independent(self):
        shuffled = TWO[6:] + TWO[:6]
        state = np.arange(12, dtype=np.float32)
        obs = self.server.build_observation({"state": state, "images": {}, "joint_names": shuffled})
        np.testing.assert_array_equal(obs["state"]["right_single_arm"][0, 0], state[0:5])
        np.testing.assert_array_equal(obs["state"]["left_gripper"][0, 0], state[11:12])
        out = self.groups.reorder_by_name(state, shuffled, TWO)
        np.testing.assert_array_equal(out, np.r_[state[6:], state[:6]])

    def test_mismatch_errors(self):
        client = self._client()
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.groups.reorder_by_name(np.zeros(6), ONE, ONE[:5] + ["other.pos"])
        with self.assertRaisesRegex(ValueError, "mix prefixed"):
            self.groups.arm_groups(["left_a", "left_g", "b", "c"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.groups.arm_groups(["a", "a"])
        with self.assertRaisesRegex(ValueError, "state shape"):
            client.build_request(np.zeros(6), self._images(), "", joint_names=TWO)
        with self.assertRaisesRegex(ValueError, "expected"):
            client.parse_response({"actions": np.zeros((3, 6))}, TWO)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.groups.join_actions({"single_arm": np.zeros((1, 3, 5)), "gripper": np.zeros((1, 3, 1))}, TWO)
        with self.assertRaisesRegex(ValueError, "values for"):
            self.groups.join_actions({"single_arm": np.zeros((1, 3, 4)), "gripper": np.zeros((1, 3, 1))}, ONE)


if __name__ == "__main__":
    unittest.main()
