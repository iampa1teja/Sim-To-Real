"""Async policy worker: deterministic clocks and controlled completions exercise scheduling.

RemotePolicy defaults to async playback; ``async_inference=False`` keeps the blocking client. The eval and
rollout parsers default to async and accept ``--no-async_inference``. Numpy and stdlib only: no torch, no Isaac.
"""

import ast
import argparse
import csv
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import Event, Thread, get_ident
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np

from core.policy_client.async_worker import AlignedPlayback, InferenceFault, Observation
from core.policy_client.remote_policy import RemotePolicy
from core.policy_client.smoothing import SmoothingConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeClock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeClient:
    def __init__(self):
        self.events = []
        self.requests, self.replies = Queue(), Queue()
        self.policy = SimpleNamespace(cameras=[])
        self.manifest = SimpleNamespace(name='example', cameras=[])
        self.client = SimpleNamespace(close=lambda: self.record('close'), port=1)
        self.seed_ack = True
        self.active = self.max_active = 0

    def record(self, operation):
        self.events.append((operation, get_ident()))

    def ping(self):
        self.record('ping')
        return True

    def describe(self):
        self.record('describe')
        return {'name': 'example'}

    def reset(self):
        self.record('reset')

    def call_endpoint(self, endpoint, data):
        assert endpoint == 'seed_policy'
        self.record(('seed', data['seed']))
        return data if self.seed_ack else {'seed': -1}

    def get_action(self, observation):
        self.record('get_action')
        self.active += 1
        self.max_active = max(self.active, self.max_active)
        self.requests.put(observation)
        try:
            reply = self.replies.get(timeout=5)
            if isinstance(reply, Exception):
                raise reply
            return reply
        finally:
            self.active -= 1


class AsyncCase(unittest.TestCase):
    def connected(self, **kwargs):
        clock, client = FakeClock(), FakeClient()

        def factory(*args, **kw):
            client.record('connect')
            return client

        patcher = mock.patch('core.policy_client.remote_policy.build_plugin_client', factory)
        patcher.start()
        self.addCleanup(patcher.stop)
        policy = RemotePolicy(['a.pos'], policy_name='example', action_horizon=10,
                              async_inference=True, control_dt=.1, clock=clock, **kwargs)
        policy.connect()
        policy.reset()

        def cleanup():
            client.replies.put(np.zeros((10, 1)))
            policy.close()

        self.addCleanup(cleanup)
        return policy, client, clock

    @staticmethod
    def tick(policy, state=0.):
        return policy.get_raw_action([state], {})['a.pos']

    @staticmethod
    def complete(policy, client, clock, delay, values=None):
        client.requests.get(timeout=1)
        clock.advance(delay)
        client.replies.put(np.arange(10, dtype=float)[:, None] if values is None else values)
        policy._async.pending[0].result(timeout=1)


class TestAsyncScheduling(AsyncCase):
    def test_no_steady_state_holds_when_latency_fits_playback(self):
        policy, client, clock = self.connected(refill_seconds=.4)
        pending_id = None
        due = None
        held = []
        for step in range(100):
            clock.now = step * .1
            if due is not None and clock.now + 1e-9 >= due:
                client.replies.put(np.zeros((10, 1)))
                policy._async.pending[0].result(timeout=1)
                due = None
            self.tick(policy)
            held.append(policy.last_tick.held)
            pending = policy._async.pending
            if pending is not None and pending[1].chunk_id != pending_id:
                pending_id = pending[1].chunk_id
                client.requests.get(timeout=1)
                due = clock.now + .2
        self.assertEqual(held[:2], [True, True])
        self.assertFalse(any(held[2:]))
        self.assertEqual(client.max_active, 1)

    def test_elapsed_wall_time_and_control_steps_trim_the_prefix(self):
        policy, client, clock = self.connected(refill_seconds=0)
        self.assertEqual(self.tick(policy), 0)
        self.complete(policy, client, clock, .3)
        self.assertEqual(self.tick(policy), 3)
        self.assertAlmostEqual(policy.last_tick.action_age_ms, 300)
        self.assertAlmostEqual(policy.last_tick.turnaround, .3)

    def test_step_index_also_trims_when_fake_time_does_not_advance(self):
        policy, client, clock = self.connected(refill_seconds=0)
        self.tick(policy); self.tick(policy); self.tick(policy)
        self.complete(policy, client, clock, 0)
        self.assertEqual(self.tick(policy), 3)

    def test_control_pause_expires_buffered_targets(self):
        policy, client, clock = self.connected(refill_seconds=0)
        self.tick(policy)
        self.complete(policy, client, clock, .1)
        self.assertEqual(self.tick(policy), 1)
        clock.advance(.4)
        self.assertEqual(self.tick(policy), 5)

    def test_capture_jitter_does_not_delay_the_refill_boundary(self):
        policy, client, clock = self.connected(refill_seconds=.4)
        clock.now = .0002
        self.tick(policy)
        self.complete(policy, client, clock, .2)
        self.tick(policy)
        for step in [3, 4, 5]:
            clock.now = step * .1 + .0001
            self.tick(policy)
        self.assertEqual(len(policy._async.playback.rows), 4)
        self.assertIsNotNone(policy._async.pending)
        client.requests.get(timeout=1)

    def test_pause_does_not_restart_starvation_grace(self):
        policy, client, clock = self.connected(refill_seconds=0, starvation_grace=.25)
        self.tick(policy)
        self.complete(policy, client, clock, .1)
        self.assertEqual(self.tick(policy), 1)
        clock.advance(2)
        with self.assertRaisesRegex(InferenceFault, 'starvation'):
            self.tick(policy)

    def test_starvation_holds_then_latches_fault(self):
        policy, client, clock = self.connected(starvation_grace=.25, timeout_ms=1000)
        self.assertEqual(self.tick(policy, 7.), 7)
        clock.advance(.2)
        self.assertEqual(self.tick(policy, 9.), 7)
        generation = policy._async.generation
        clock.advance(.1)
        with self.assertRaisesRegex(InferenceFault, 'starvation'):
            self.tick(policy)
        self.assertEqual(policy._async.generation, generation + 1)
        with self.assertRaisesRegex(InferenceFault, 'starvation'):
            self.tick(policy)
        self.assertEqual(policy._async.generation, generation + 1)

    def test_request_deadline_fault_is_nonblocking(self):
        policy, client, clock = self.connected(timeout_ms=200, starvation_grace=10)
        self.tick(policy)
        client.requests.get(timeout=1)
        clock.advance(.2)
        with self.assertRaisesRegex(InferenceFault, 'deadline'):
            self.tick(policy)
        self.assertEqual(client.active, 1)  # control faulted without waiting for the socket

    def test_reply_completed_after_deadline_is_rejected(self):
        policy, client, clock = self.connected(timeout_ms=200, starvation_grace=10)
        self.tick(policy)
        self.complete(policy, client, clock, .3)
        with self.assertRaisesRegex(InferenceFault, 'deadline'):
            self.tick(policy)

    def test_action_repeat_is_expanded_before_stale_trimming(self):
        policy, client, clock = self.connected(action_repeat=2, refill_seconds=0)
        self.tick(policy)
        self.complete(policy, client, clock, .3)
        self.assertEqual(self.tick(policy), 1)
        clock.advance(.1)
        self.assertEqual(self.tick(policy), 2)
        clock.advance(.1)
        self.assertEqual(self.tick(policy), 2)


class TestAsyncLifecycle(AsyncCase):
    def test_late_reply_discarded_on_cancel(self):
        policy, client, clock = self.connected()
        self.tick(policy, 7)
        generation = policy._async.generation
        policy.cancel()
        self.assertEqual(policy._async.generation, generation + 1)
        self.complete(policy, client, clock, .2, np.full((10, 1), 999.))
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            self.tick(policy)

    def test_late_reply_discarded_on_instruction_change(self):
        policy, client, clock = self.connected()
        self.tick(policy, 7)
        generation = policy._async.generation
        policy.set_instruction('new task')
        self.assertEqual(policy._async.generation, generation + 1)
        self.complete(policy, client, clock, .2, np.full((10, 1), 999.))
        self.assertEqual(self.tick(policy, 8), 7)  # retain the applied target while fresh work starts
        self.assertTrue(policy.last_tick.held)
        self.assertEqual(client.requests.get(timeout=1)['instruction'], 'new task')

    def test_assigning_lang_instruction_invalidates_like_set_instruction(self):
        policy, client, clock = self.connected()
        generation = policy._async.generation
        policy.lang_instruction = 'assigned'
        self.assertEqual(policy._async.generation, generation + 1)
        self.assertEqual(policy.lang_instruction, 'assigned')

    def test_reset_invalidates_before_waiting_for_the_old_request(self):
        policy, client, clock = self.connected()
        self.tick(policy, 7)
        client.requests.get(timeout=1)
        invalidated = Event()
        original = policy._async._invalidate

        def invalidate(*args, **kwargs):
            original(*args, **kwargs)
            invalidated.set()

        with mock.patch.object(policy._async, '_invalidate', invalidate):
            reset = Thread(target=policy.reset)
            reset.start()
            self.assertTrue(invalidated.wait(1))
            client.replies.put(np.full((10, 1), 999.))
            reset.join(timeout=1)
        self.assertFalse(reset.is_alive())
        self.assertEqual(self.tick(policy, 8), 8)
        self.assertTrue(policy.last_tick.held)

    def test_exactly_one_request_even_across_instruction_change(self):
        policy, client, clock = self.connected()
        self.tick(policy)
        client.requests.get(timeout=1)
        for _ in range(5):
            self.tick(policy)
        policy.set_instruction('fresh')
        for _ in range(5):
            self.tick(policy)
        self.assertTrue(client.requests.empty())
        self.assertEqual(client.active, 1)
        client.replies.put(np.zeros((10, 1)))
        policy._async.pending[0].result(timeout=1)
        self.tick(policy)
        self.assertEqual(client.requests.get(timeout=1)['instruction'], 'fresh')
        self.assertEqual(client.max_active, 1)

    def test_instruction_change_does_not_restart_a_stopped_policy(self):
        policy, client, clock = self.connected()
        policy.cancel()
        policy.set_instruction('fresh')
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            self.tick(policy)
        self.assertTrue(client.requests.empty())

    def test_episode_seed_ack_and_every_query_use_the_worker(self):
        policy, client, clock = self.connected(seed_per_episode=True)
        policy.reset(seed=123)
        self.tick(policy)
        client.requests.get(timeout=1)
        operations = [event[0] for event in client.events]
        self.assertEqual(operations[-3:], [('seed', 123), ('seed', 123), 'get_action'])
        client.replies.put(np.zeros((10, 1)))
        policy._async.pending[0].result(timeout=1)
        policy.close()
        owners = {owner for _, owner in client.events}
        self.assertEqual(len(owners), 1)
        self.assertNotIn(get_ident(), owners)
        self.assertEqual(operations[0], 'connect')
        self.assertEqual(client.events[-1][0], 'close')

    def test_seed_without_ack_faults(self):
        policy, client, clock = self.connected()
        client.seed_ack = False
        with self.assertRaisesRegex(InferenceFault, 'ACK'):
            policy.reset(seed=123)

    def test_client_is_not_exposed_in_async_mode(self):
        policy, client, clock = self.connected()
        with self.assertRaisesRegex(RuntimeError, 'worker thread'):
            policy.client

    def test_grasp_observes_chunk_before_process_and_receives_measured_values(self):
        policy, client, clock = self.connected()
        events = []
        grasp = SimpleNamespace(
            measured=None, gripper_index=0,
            observe_chunk=lambda actions, identity: events.append(('observe', identity)),
            process=lambda raw, sent, identity, held: (
                events.append(('process', identity, held, grasp.measured)) or sent))
        policy.grasp = policy._async.grasp = policy._async.playback.grasp = grasp
        self.tick(policy, 12)
        self.assertEqual(events, [('process', -1, True, 12.)])
        self.complete(policy, client, clock, .1)
        self.tick(policy, 13)
        self.assertEqual(events[-2:], [('observe', 0), ('process', 0, False, 13.)])
        policy.grasp = None  # fake hook deliberately has no lifecycle methods


class TestAlignedPlayback(unittest.TestCase):
    def test_blend_window_and_gripper_exclusion(self):
        options = SmoothingConfig(blend_steps=3)
        playback = AlignedPlayback(['arm', 'grip'], 10, .1, options, gripper_indices=(1,))
        obs = Observation(0, 0, 0., 0, {})
        playback.add_chunk([dict(arm=0., grip=0.)] * 10, obs, 0, 0., 0.)
        playback.action(0., 0)
        playback.add_chunk([dict(arm=9., grip=9.)] * 10,
                           replace(obs, captured_at=.1, step=1, chunk_id=1), 1, .1, 0.)
        sent = [playback.action(.1 + i * .1, 0)[1] for i in range(4)]
        np.testing.assert_allclose(sent, [[3, 9], [6, 9], [9, 9], [9, 9]])

    def test_ema_and_held_applied_target_are_preserved(self):
        playback = AlignedPlayback(['a'], 2, .1, SmoothingConfig(ema_alpha=.5))
        playback.add_chunk([dict(a=0), dict(a=10)], Observation(0, 0, 0., 0, {}), 0, 0., 0.)
        self.assertEqual(playback.action(0., 0)[1], [0])
        self.assertEqual(playback.action(.1, 0)[1], [5])
        playback.last_target = np.array([4.])  # dispatcher clamped the applied target
        self.assertEqual(playback.action(.2, 0)[1], [4])
        self.assertEqual(playback.action(.3, 0)[1], [4])

    def test_ema_leaves_the_gripper_alone_unless_asked(self):
        playback = AlignedPlayback(['arm', 'grip'], 2, .1, SmoothingConfig(ema_alpha=.5), gripper_indices=(1,))
        playback.add_chunk([dict(arm=0., grip=0.), dict(arm=10., grip=10.)],
                           Observation(0, 0, 0., 0, {}), 0, 0., 0.)
        playback.action(0., 0)
        np.testing.assert_allclose(playback.action(.1, 0)[1], [5, 10])

    def test_malformed_chunk_is_rejected(self):
        playback = AlignedPlayback(['a'], 2, .1, SmoothingConfig())
        with self.assertRaises(ValueError):
            playback.add_chunk([dict(a=float('nan'))], Observation(0, 0, 0., 0, {}), 0, 0., 0.)


class TestSyncAndAsyncSelection(unittest.TestCase):
    def test_default_is_async(self):
        policy = RemotePolicy(['a.pos'], policy_name='example')
        self.assertTrue(policy.async_inference)
        self.assertIsNotNone(policy._async)
        self.assertIsNone(policy._smoothing)
        self.assertIsNotNone(policy.last_tick)
        policy.close()

    def test_sync_is_the_old_blocking_path(self):
        policy = RemotePolicy(['a.pos'], policy_name='example', async_inference=False, action_horizon=3)
        self.assertFalse(policy.async_inference)
        self.assertIsNone(policy._async)
        self.assertIsNone(policy.last_tick)
        policy.cancel()  # no-ops in sync mode
        policy.record_applied_target({'a.pos': 1.})
        client = FakeClient()
        client.get_action = lambda observation: np.array([[1.], [2.], [3.], [4.]])
        policy._client = client
        got = [policy.get_raw_action([0.], {})['a.pos'] for _ in range(4)]
        self.assertEqual(got, [1., 2., 3., 1.])  # three executed rows, then a fresh query
        self.assertEqual(policy.inference_calls, 2)
        self.assertIs(policy.client, client)
        self.assertEqual(policy.steps_until_query, 2)

    def test_async_steps_until_query_is_zero(self):
        policy = RemotePolicy(['a.pos'], policy_name='example')
        self.assertEqual(policy.steps_until_query, 0)
        policy.close()

    def test_temporal_ensemble_is_explicitly_unsupported(self):
        with self.assertRaisesRegex(ValueError, 'temporal_ensemble.*unsupported'):
            RemotePolicy(['a.pos'], policy_name='example', async_inference=True, temporal_ensemble=1)
        RemotePolicy(['a.pos'], policy_name='example', async_inference=False, temporal_ensemble=1)

    def test_invalid_timing_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            RemotePolicy(['a.pos'], policy_name='example', refill_seconds=-1)
        with self.assertRaises(ValueError):
            RemotePolicy(['a.pos'], policy_name='example', starvation_grace=float('nan'))


def eval_namespace():
    """The Isaac-free parser pieces of sim.eval.lerobot_eval, executed from its AST (it imports Isaac lazily)."""
    tree = ast.parse((REPO_ROOT / 'src/sim/eval/lerobot_eval.py').read_text())
    wanted_assigns = {'SERVER_ONLY_KEYS', '_RENAMES', '_TOP_LEVEL'}
    wanted_defs = {'_positive_float', '_nonnegative_int', '_positive_int', '_ema_alpha', '_nonnegative_float',
                   'load_yaml_config', '_build_parser'}
    body = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in wanted_defs)
            or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in wanted_assigns)]
    namespace = dict(argparse=argparse, json=json, math=math, os=os, Path=Path)
    exec(compile(ast.Module(body, []), 'lerobot_eval_parser', 'exec'), namespace)
    return namespace


class TestEvalParsing(unittest.TestCase):
    def test_eval_defaults_to_async(self):
        args = eval_namespace()['_build_parser']().parse_args([])
        self.assertTrue(args.async_inference)
        self.assertEqual(args.refill_seconds, .5)
        self.assertEqual(args.starvation_grace, 1.)

    def test_eval_accepts_no_async_inference_and_tuning(self):
        args = eval_namespace()['_build_parser']().parse_args(
            ['--no-async_inference', '--refill_seconds', '0.25', '--starvation_grace', '2'])
        self.assertFalse(args.async_inference)
        self.assertEqual((args.refill_seconds, args.starvation_grace), (.25, 2.))
        self.assertTrue(eval_namespace()['_build_parser']().parse_args(['--async_inference']).async_inference)

    def test_eval_rejects_negative_timing(self):
        parser = eval_namespace()['_build_parser']()
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            parser.parse_args(['--refill_seconds', '-1'])

    def test_eval_yaml_async_must_be_boolean(self):
        load = eval_namespace()['load_yaml_config']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'eval.yaml'
            path.write_text('run:\n  async_inference: false\n  refill_seconds: 0.3\n')
            loaded = load(path)
            self.assertIs(loaded['async_inference'], False)
            self.assertEqual(loaded['refill_seconds'], .3)
            path.write_text('run:\n  async_inference: "false"\n')
            with self.assertRaisesRegex(ValueError, 'async_inference'):
                load(path)

    def test_eval_source_passes_the_flags_to_the_policy(self):
        source = (REPO_ROOT / 'src/sim/eval/lerobot_eval.py').read_text()
        for text in ('async_inference=args_cli.async_inference', 'refill_seconds=args_cli.refill_seconds',
                     'starvation_grace=args_cli.starvation_grace'):
            self.assertIn(text, source)


class TestRolloutParsing(unittest.TestCase):
    def test_rollout_defaults_to_async(self):
        from core.scripts.real_rollout import build_parser
        args = build_parser().parse_args(['--policy', 'p', '--lang_instruction', 'x'])
        self.assertTrue(args.async_inference)
        self.assertEqual((args.refill_seconds, args.starvation_grace), (.5, 1.))

    def test_rollout_accepts_no_async_inference(self):
        from core.scripts.real_rollout import build_parser
        args = build_parser().parse_args(['--policy', 'p', '--lang_instruction', 'x', '--no-async_inference',
                                          '--refill_seconds', '0.2', '--starvation_grace', '3'])
        self.assertFalse(args.async_inference)
        self.assertEqual((args.refill_seconds, args.starvation_grace), (.2, 3.))

    def test_rollout_first_fresh_target_is_checked_after_startup_holds(self):
        from core.scripts.real_rollout import RolloutSettings, run_episode
        info = SimpleNamespace(held=True)
        sent, applied, cancelled, calls = [], [], [], []

        def action(*_):
            calls.append(True)
            info.held = len(calls) < 3
            return {'a.pos': 0. if info.held else 80.}

        policy = SimpleNamespace(last_tick=info, get_raw_action=action,
                                 record_applied_target=applied.append, cancel=lambda: cancelled.append(True))
        robot = SimpleNamespace(get_observation=lambda: {'a.pos': 0}, send_action=sent.append)
        result = run_episode(robot, policy, ['a.pos'], {},
                             RolloutSettings(fps=10, episode_seconds=1, enable_motion=True, max_start_error=20),
                             clock=lambda: 0., sleep=lambda _: None)
        self.assertEqual(result.status, 'start_too_far')
        self.assertEqual(sent, [{'a.pos': 0.}, {'a.pos': 0.}])
        self.assertEqual(cancelled, [True])

    def test_rollout_sync_policy_is_checked_on_the_first_step(self):
        from core.scripts.real_rollout import RolloutSettings, run_episode
        policy = SimpleNamespace(get_raw_action=lambda *_: {'a.pos': 80.})
        sent = []
        robot = SimpleNamespace(get_observation=lambda: {'a.pos': 0}, send_action=sent.append)
        result = run_episode(robot, policy, ['a.pos'], {},
                             RolloutSettings(fps=10, episode_seconds=1, enable_motion=True, max_start_error=20),
                             clock=lambda: 0., sleep=lambda _: None)
        self.assertEqual((result.status, result.steps, sent), ('start_too_far', 0, []))


if __name__ == '__main__':
    unittest.main()
