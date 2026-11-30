"""V5 R-12: the generation progress file (core/generate/progress.py) and its hook in run_generation."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from core.generate.progress import PROGRESS_FILE, ProgressReporter, progress_path, read_progress
from test_generation_support import FAST, SandboxCase
from support import harness as H

QUOTAS = {"success": 4, "failure": 2, "recovery": 2}
ZERO = {"success": 0, "failure": 0, "recovery": 0}


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class ReporterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.clock = Clock()
        self.wall = Clock()
        self.reporter = ProgressReporter(self.root, task="t", shard=(1, 3), quotas=QUOTAS, interval_s=5.0,
                                         clock=self.clock, wall=self.wall)

    def update(self, accepted=ZERO, **kw):
        return self.reporter.update(accepted=accepted, rejected=ZERO, skipped=ZERO, attempts=kw.pop("attempts", 0), **kw)

    def test_the_path_is_under_meta(self):
        self.assertEqual(progress_path(self.root), self.root / "meta" / PROGRESS_FILE)
        self.assertEqual(PROGRESS_FILE, "generation_progress.json")

    def test_first_update_writes_and_later_ones_wait_for_the_interval(self):
        self.assertTrue(self.update())
        self.assertEqual(self.reporter.writes, 1)
        self.clock.now += 4.9
        self.assertFalse(self.update(attempts=1))
        self.assertEqual(self.reporter.writes, 1)
        self.clock.now += 0.2
        self.assertTrue(self.update(attempts=2))
        self.assertEqual(read_progress(self.root)["attempts"], 2)

    def test_force_writes_at_once(self):
        self.update()
        self.assertTrue(self.update(attempts=1, force=True))
        self.assertEqual(self.reporter.writes, 2)

    def test_file_content_is_readable_and_complete(self):
        self.update(accepted={"success": 1, "failure": 0, "recovery": 0}, attempts=2, current={"kind": "failure", "index": 0},
                    last_error="x", force=True)
        state = read_progress(self.root)
        for key in ("task", "shard", "status", "quotas", "accepted", "rejected", "skipped", "attempts", "current_attempt",
                    "started_at", "updated_at", "eta_s", "last_error", "summary"):
            self.assertIn(key, state)
        self.assertEqual((state["task"], state["shard"], state["status"]), ("t", [1, 3], "running"))
        self.assertEqual(state["quotas"], QUOTAS)
        self.assertEqual(state["current_attempt"], {"kind": "failure", "index": 0})
        self.assertEqual(state["last_error"], "x")
        self.assertIn("success 1/4", state["summary"])
        self.assertTrue(progress_path(self.root).read_text().endswith("\n"))
        self.assertGreater(progress_path(self.root).read_text().count("\n"), 10, "indented for people")

    def test_eta_comes_from_the_rate_of_this_session(self):
        self.update(force=True)
        self.assertIsNone(read_progress(self.root)["eta_s"])
        self.clock.now += 10
        self.update(accepted={"success": 2, "failure": 0, "recovery": 0}, force=True)     # 2 of 8 in 10 s: 30 s to go
        self.assertAlmostEqual(read_progress(self.root)["eta_s"], 30.0)

    def test_episodes_already_on_disk_do_not_inflate_the_rate(self):
        reporter = ProgressReporter(self.root, task="t", shard=(0, 1), quotas=QUOTAS, interval_s=5.0, clock=self.clock,
                                    wall=self.wall)
        reporter.update(accepted={"success": 4, "failure": 0, "recovery": 0}, rejected=ZERO, skipped=ZERO, attempts=4, force=True)
        self.clock.now += 10
        reporter.update(accepted={"success": 4, "failure": 1, "recovery": 0}, rejected=ZERO, skipped=ZERO, attempts=5, force=True)
        self.assertAlmostEqual(read_progress(self.root)["eta_s"], 3 * 10 / 1)

    def test_finish_states(self):
        self.reporter.finish("completed", accepted=QUOTAS, rejected=ZERO, skipped=ZERO, attempts=8)
        state = read_progress(self.root)
        self.assertEqual((state["status"], state["eta_s"]), ("completed", 0.0))
        self.reporter.finish("failed", accepted=ZERO, rejected=ZERO, skipped=ZERO, attempts=1, last_error="Boom: x")
        self.assertEqual((read_progress(self.root)["status"], read_progress(self.root)["last_error"]), ("failed", "Boom: x"))
        with self.assertRaises(ValueError):
            self.reporter.finish("running", accepted=ZERO, rejected=ZERO, skipped=ZERO, attempts=0)

    def test_writes_are_atomic_and_leave_no_temporary_files(self):
        for n in range(20):
            self.update(attempts=n, force=True)
            json.loads(progress_path(self.root).read_text())          # never a torn file
        self.assertEqual([p.name for p in (self.root / "meta").iterdir()], [PROGRESS_FILE])

    def test_a_failed_replace_keeps_the_previous_file(self):
        self.update(attempts=1, force=True)
        before = progress_path(self.root).read_text()
        real = os.replace

        def boom(*a, **k):
            raise OSError("disk full")

        os.replace = boom
        try:
            with self.assertRaises(OSError):
                self.update(attempts=2, force=True)
        finally:
            os.replace = real
        self.assertEqual(progress_path(self.root).read_text(), before)
        self.assertEqual([p.name for p in (self.root / "meta").iterdir()], [PROGRESS_FILE])


class LoopProgressTests(SandboxCase):
    TASKS = (FAST,)

    def counting(self):
        calls = []
        real = ProgressReporter._write

        def write(reporter, state):
            calls.append(state)
            return real(reporter, state)

        ProgressReporter._write = write
        self.addCleanup(setattr, ProgressReporter, "_write", real)
        return calls

    def test_the_progress_file_grows_during_a_run_and_ends_completed(self):
        calls = self.counting()
        cfg = self.config(quotas={"success": 2, "failure": 2, "recovery": 2})
        root, summary, _ = H.run_shard(cfg, FAST, rig=self.rig)
        self.assertGreater(len(calls), 3, "initial write, one per accepted episode, final write")
        self.assertEqual(calls[0]["status"], "running")
        self.assertEqual(calls[-1]["status"], "completed")
        self.assertEqual([c["status"] for c in calls[:-1]], ["running"] * (len(calls) - 1))
        for kind in ("success", "failure", "recovery"):
            series = [c["accepted"][kind] for c in calls]
            self.assertEqual(series, sorted(series), f"{kind}: accepted never goes down")
        attempts = [c["attempts"] for c in calls]
        self.assertEqual(attempts, sorted(attempts))
        accepted_total = [sum(c["accepted"].values()) for c in calls]
        self.assertEqual(sorted(set(accepted_total)), list(range(0, 7)), "a write at each accepted episode")
        final = read_progress(root)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["accepted"], {"success": 2, "failure": 2, "recovery": 2})
        self.assertEqual(final["attempts"], summary.attempts)
        self.assertEqual(final["episodes_done"], final["episodes_total"])
        self.assertIsNotNone(final["current_attempt"])

    def test_counts_cover_rejected_and_skipped_attempts_too(self):
        cfg = self.config(quotas={"success": 2, "failure": 2, "recovery": 2})
        root, summary, _ = H.run_shard(cfg, FAST, rig=self.rig)
        final = read_progress(root)
        self.assertEqual(sum(final["rejected"].values()), sum(summary.rejected.values()))
        self.assertEqual(sum(final["skipped"].values()), summary.skipped)
        self.assertEqual(final["attempts"], sum(final["accepted"].values()) + sum(final["rejected"].values())
                         + sum(final["skipped"].values()))

    def test_a_failing_run_ends_failed_with_the_error(self):
        cfg = self.config(quotas={"success": 1, "failure": 0, "recovery": 0}, max_attempt_factor=1.0)

        def bad(spec):
            raise RuntimeError("expert exploded")

        with self.assertRaises(RuntimeError):
            H.run_shard(cfg, FAST, rig=self.rig, expert_factory=bad)
        from core.generate.config import load_generate_config
        state = read_progress(load_generate_config(cfg).dataset_root(FAST))
        self.assertEqual(state["status"], "failed")
        self.assertIn("expert exploded", state["last_error"])

    def test_a_deliberate_stop_ends_stopped(self):
        cfg = self.config(quotas={"success": 2, "failure": 0, "recovery": 0})

        class Limit(Exception):
            progress_status = "stopped"

        def stop(spec):
            raise Limit("attempt limit")

        with self.assertRaises(Limit):
            H.run_shard(cfg, FAST, rig=self.rig, expert_factory=stop)
        from core.generate.config import load_generate_config
        state = read_progress(load_generate_config(cfg).dataset_root(FAST))
        self.assertEqual(state["status"], "stopped")

    def test_a_simulated_crash_leaves_running_behind_and_resume_completes(self):
        from core.generate.config import load_generate_config
        from core.generate.fake_env import SimulatedCrash
        cfg_path = self.config(quotas={"success": 2, "failure": 1, "recovery": 1})
        root = load_generate_config(cfg_path).dataset_root(FAST)
        with self.assertRaises(SimulatedCrash):
            self._crash_once(cfg_path)
        self.assertEqual(read_progress(root)["status"], "running")
        _, _, crashes = H.run_shard(cfg_path, FAST, rig=self.rig)
        self.assertEqual(crashes, 0)
        self.assertEqual(read_progress(root)["status"], "completed")
        self.assertEqual(read_progress(root)["accepted"], {"success": 2, "failure": 1, "recovery": 1})

    def _crash_once(self, cfg_path):
        from core.datasets.frames import MemoryWriter
        from core.generate.config import load_generate_config
        from core.generate.loop import make_expert_factory, make_spec_fn, run_generation
        cfg = load_generate_config(cfg_path)
        task = self.task(FAST)
        env = self.env(FAST, crash_at_step=10)
        writer = MemoryWriter(cfg.dataset_root(FAST), fps=30, joint_names=tuple(self.rig.chain.q_names))
        run_generation(cfg, FAST, env, writer, expert_factory=make_expert_factory(task, cfg.arm), mapping=self.rig.mapping,
                       spec_fn=make_spec_fn(task, cfg.arm, scene=cfg.scene, noise=cfg.noise, fps=cfg.fps))

    def test_progress_off_writes_nothing(self):
        from core.datasets.frames import MemoryWriter
        from core.generate.config import load_generate_config
        from core.generate.loop import make_expert_factory, make_spec_fn, run_generation
        cfg = load_generate_config(self.config(quotas={"success": 1, "failure": 0, "recovery": 0}))
        task = self.task(FAST)
        env = self.env(FAST)
        writer = MemoryWriter(cfg.dataset_root(FAST), fps=30, joint_names=tuple(self.rig.chain.q_names))
        run_generation(cfg, FAST, env, writer, expert_factory=make_expert_factory(task, cfg.arm), mapping=self.rig.mapping,
                       spec_fn=make_spec_fn(task, cfg.arm, scene=cfg.scene, noise=cfg.noise, fps=cfg.fps), progress=False)
        self.assertFalse(progress_path(cfg.dataset_root(FAST)).exists())

    def test_the_audit_and_its_digest_ignore_the_progress_file(self):
        from core.datasets.audit import audit_dataset, content_digest
        cfg = self.config(quotas={"success": 2, "failure": 0, "recovery": 0})
        root, _, _ = H.run_shard(cfg, FAST, rig=self.rig)
        before = content_digest(root)
        progress_path(root).write_text("{}")
        self.assertEqual(content_digest(root), before)
        self.assertTrue(audit_dataset(root).passed)


if __name__ == "__main__":
    unittest.main()
