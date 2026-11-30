"""V5 R-11 and R-12 on the CPU: fx2_handover in fx_two_arm, generated with MultiArmFakeEnv and LiteDatasetWriter.

success, failure and recovery episodes come out with 12 joints named left_* / right_*, the room and both wrist cameras
as features, failure labels that name an arm and a stage, no duplicates, a passing audit, a progress file that ends
completed, and a killed and resumed run equal to an uninterrupted one."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.datasets.audit import audit_dataset
from core.datasets.frames import MemoryWriter, read_frames
from core.datasets.task_meta import list_sidecars, read_sidecar
from core.generate.config import load_generate_config
from core.generate.errors import ConfigError
from core.generate.fake_env import SimulatedCrash
from core.generate.fingerprint import scenario_key, traj_fp
from core.generate.loop import make_expert_factory, make_spec_fn, run_generation
from core.generate.multi_env import MultiArmFakeEnv, make_fake_env
from core.generate.plan import KINDS, iter_plan
from core.generate.progress import read_progress
from core.generate.scene_run import scene_arm_rows, scene_camera_names, scene_feature_names, scene_mapping
from core.scenes import load_scene
from core.tasks.loader import load_task
from support import FIXTURES_DIR, clear_task_cache, temp_env

SCENE_DIR = FIXTURES_DIR / "scenes" / "fx_two_arm"
TASKS_DIR = FIXTURES_DIR / "tasks" / "two_arm"
TASK = "fx2_handover"
CAMERA_SIZE = {"height": 48, "width": 64}
QUOTAS = {"success": 2, "failure": 2, "recovery": 1}


def write_config(path, dst_root, *, quotas=QUOTAS, seed=3):
    path.write_text("".join(f"{k}: {json.dumps(v)}\n" for k, v in {
        "arm": "so101", "scene": "fx_two_arm", "tasks": [TASK], "master_seed": seed, "quotas": quotas,
        "dst_root": str(dst_root), "repo_id": "local/{task}", "fps": 30, "max_attempt_factor": 6.0,
        "max_consecutive_skips": 200, "cameras": True}.items()))
    return path


class TwoArmBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._env = temp_env(S2R_TASKS_DIR=TASKS_DIR, S2R_SCENE_DIR=SCENE_DIR)
        cls._env.__enter__()
        clear_task_cache()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.scene = load_scene("fx_two_arm")
        cls.task = load_task(TASK)

    @classmethod
    def tearDownClass(cls):
        clear_task_cache()
        cls._env.__exit__(None, None, None)
        cls._tmp.cleanup()

    def run_dataset(self, name, kills=(), seed=3, quotas=QUOTAS):
        """``run_generation`` into ``tmp/name``; every kill point crashes the run once and a fresh env/writer resumes."""
        cfg = load_generate_config(write_config(self.tmp / f"{name}.yaml", self.tmp / name, quotas=quotas, seed=seed))
        cameras = {n: dict(CAMERA_SIZE) for n in scene_camera_names(self.scene)}
        spec_fn = make_spec_fn(self.task, cfg.arm, scene=cfg.scene, noise=cfg.noise, fps=cfg.fps)
        experts = make_expert_factory(self.task, cfg.arm, scene=self.scene)
        crashes = 0
        for kill in list(kills) + [None]:
            env_crash = writer_crash = writer_episode = None
            if kill is not None:
                what, at = kill
                if what == "env":
                    env_crash = at
                elif what == "torn":
                    manifest = cfg.dataset_root(TASK) / "meta" / "generation_manifest.jsonl"
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    with open(manifest, "a", encoding="utf-8") as stream:
                        stream.write('{"v": 1, "task": "torn')
                    continue
                else:
                    writer_crash, writer_episode = what, at
            env = make_fake_env(self.task, self.scene, crash_at_step=env_crash)
            writer = MemoryWriter(cfg.dataset_root(TASK), fps=cfg.fps, joint_names=scene_feature_names(self.scene),
                                  crash=writer_crash, crash_on_episode=writer_episode, cameras=cameras)
            try:
                summary = run_generation(cfg, TASK, env, writer, expert_factory=experts, mapping=scene_mapping(self.scene),
                                         spec_fn=spec_fn, git_commit="0" * 40)
            except SimulatedCrash:
                crashes += 1
                continue
            finally:
                env.close()
            if kill is None:
                return cfg.dataset_root(TASK), summary, crashes


class TwoArmGenerationTests(TwoArmBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.root, cls.summary, _ = cls.run_dataset(cls, "straight")
        cls.sidecars = {i: read_sidecar(cls.root, i) for i in list_sidecars(cls.root)}
        cls.info = json.loads((cls.root / "meta" / "info.json").read_text())

    def test_every_kind_reaches_its_quota(self):
        counts = {k.value: v for k, v in self.summary.accepted.items()}
        self.assertEqual(counts, QUOTAS)
        self.assertEqual(sorted(sc["kind"] for sc in self.sidecars.values()), ["failure"] * 2 + ["recovery"] + ["success"] * 2)

    def test_the_environment_is_the_two_arm_one(self):
        self.assertIsInstance(make_fake_env(self.task, self.scene), MultiArmFakeEnv)

    def test_state_and_action_have_twelve_joints_named_per_arm(self):
        names = self.info["features"]["action"]["names"]
        self.assertEqual(len(names), 12)
        self.assertEqual(names, self.info["features"]["observation.state"]["names"])
        self.assertTrue(all(n.startswith("left_") for n in names[:6]))
        self.assertTrue(all(n.startswith("right_") for n in names[6:]))
        self.assertEqual(names[0], "left_shoulder_pan.pos")
        self.assertEqual(names[11], "right_gripper.pos")
        self.assertEqual(self.info["features"]["action"]["shape"], [12])
        for index, data in read_frames(self.root).items():
            self.assertEqual(data["action"].shape[1], 12, index)
            self.assertEqual(data["observation.state"].shape[1], 12, index)

    def test_three_camera_streams_room_and_one_wrist_per_arm(self):
        cameras = sorted(k for k in self.info["features"] if k.startswith("observation.images."))
        self.assertEqual(cameras, ["observation.images.left_wrist_cam", "observation.images.right_wrist_cam",
                                   "observation.images.room"])
        for key in cameras:
            self.assertEqual(self.info["features"][key]["dtype"], "video")
            self.assertEqual(self.info["features"][key]["shape"], [48, 64, 3])

    def test_sidecars_describe_the_arms(self):
        for index, sc in self.sidecars.items():
            with self.subTest(episode=index):
                self.assertEqual([a["id"] for a in sc["arms"]], ["left", "right"])
                self.assertEqual([a["prefix"] for a in sc["arms"]], ["left_", "right_"])
                self.assertEqual([a["type"] for a in sc["arms"]], ["so101", "so101"])
                self.assertEqual(sum((a["joint_names"] for a in sc["arms"]), []), self.info["features"]["action"]["names"])
                self.assertEqual(len(sc["joint_names"]), 12)
                self.assertEqual(sc["joint_names"][0], "left_Rotation")
                self.assertEqual(sc["joint_names"][6], "right_Rotation")
                self.assertEqual(set(sc["furthest_by_arm"]), {"left", "right"})
                self.assertEqual(set(sc["guard"]), {"interventions", "by_arm"})
                self.assertGreaterEqual(sc["min_arm_distance_m"], 0.0)
                self.assertEqual(scene_arm_rows(self.scene), sc["arms"])

    def test_failure_episodes_name_an_arm_and_a_stage(self):
        failures = [sc for sc in self.sidecars.values() if sc["kind"] == "failure"]
        self.assertEqual(len(failures), 2)
        for sc in failures:
            self.assertFalse(sc["success"])
            self.assertIn(sc["failure_arm"], ("left", "right"))
            self.assertIn(sc["failure_stage"], sc["stages"])
            self.assertIsNotNone(sc["failure_mode"])
            self.assertEqual(self.task.stage_graph.arm_of(sc["failure_stage"]), sc["failure_arm"])
        for sc in self.sidecars.values():
            if sc["kind"] == "success":
                self.assertTrue(sc["success"])
                self.assertIsNone(sc["failure_arm"])
                self.assertIsNone(sc["failure_stage"])

    def test_recovery_episodes_reenter_and_end_in_success(self):
        recoveries = [sc for sc in self.sidecars.values() if sc["kind"] == "recovery"]
        self.assertEqual(len(recoveries), 1)
        self.assertTrue(recoveries[0]["success"])
        self.assertIsNotNone(recoveries[0]["recovery"])

    def test_no_arm_to_arm_contact_in_any_episode(self):
        for sc in self.sidecars.values():
            self.assertGreaterEqual(sc["min_arm_distance_m"], self.task.spec.raw["expert"]["guard"]["min_distance_m"])

    def test_the_audit_passes(self):
        report = audit_dataset(self.root)
        self.assertTrue(report.passed, [c for c in report.checks if not c["passed"]])
        self.assertEqual(report.episodes, 5)

    def test_no_duplicates(self):
        frames = read_frames(self.root)
        fps = [sc["fingerprints"] for sc in self.sidecars.values()]
        for key in ("traj_fp", "episode_fp", "scenario_key"):
            self.assertEqual(len({fp[key] for fp in fps}), len(fps), key)
        actions = {frames[i]["action"].tobytes() for i in frames}
        self.assertEqual(len(actions), len(frames))
        arms = [("left", "so101"), ("right", "so101")]
        for index, sc in self.sidecars.items():
            data = frames[index]
            objects0 = {n: o["position"][0] for n, o in sc["objects"].items()}
            self.assertEqual(sc["fingerprints"]["traj_fp"],
                             traj_fp(data["action"], data["observation.state"], objects0, arms=arms))
            self.assertNotEqual(sc["fingerprints"]["traj_fp"], traj_fp(data["action"], data["observation.state"], objects0))

    def test_progress_file_is_final(self):
        state = read_progress(self.root)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["accepted"], QUOTAS)
        self.assertEqual(state["task"], TASK)
        self.assertEqual(state["attempts"], self.summary.attempts)

    def test_plan_names_the_arms(self):
        plan = json.loads((self.root / "meta" / "generation_plan.json").read_text())
        self.assertEqual(plan["scene"], "fx_two_arm")
        self.assertEqual(plan["scene_arms"], [["left", "so101"], ["right", "so101"]])


class ResumeTests(TwoArmBase):
    def test_kill_and_resume_equals_an_uninterrupted_run(self):
        quotas = {"success": 1, "failure": 1, "recovery": 1}
        straight, _, _ = self.run_dataset("a", quotas=quotas)
        resumed, _, crashes = self.run_dataset("b", quotas=quotas,
                                               kills=[("env", 120), ("after_save", 0), ("torn", None), ("before_save", 1)])
        self.assertGreaterEqual(crashes, 2)
        self.assertEqual(self.manifest(straight), self.manifest(resumed))
        fa, fb = read_frames(straight), read_frames(resumed)
        self.assertEqual(sorted(fa), sorted(fb))
        for index in fa:
            for key in ("action", "observation.state", "label.stage", "label.imitate", "label.ee_pose"):
                self.assertTrue(np.array_equal(fa[index][key], fb[index][key]), (index, key))
            self.assertEqual(read_sidecar(straight, index), read_sidecar(resumed, index))
        self.assertTrue(audit_dataset(resumed).passed)
        self.assertEqual(read_progress(resumed)["status"], "completed")

    @staticmethod
    def manifest(root):
        rows = [json.loads(line) for line in (root / "meta" / "generation_manifest.jsonl").read_text().splitlines() if line.strip()]
        return [{k: v for k, v in row.items() if k != "wall_s"} for row in rows]


class PlanTests(TwoArmBase):
    def spec_fn(self):
        return make_spec_fn(self.task, "so101", scene="fx_two_arm", fps=30)

    def test_same_config_and_seed_give_the_same_plan(self):
        arms = (("left", "so101"), ("right", "so101"))
        runs = []
        for _ in range(2):
            plan = itertools.islice(iter_plan(TASK, 7, self.spec_fn(), near_duplicates=True, arms=arms), 12)
            runs.append([(p.kind, p.index, p.seed, p.scenario_key, p.skip, p.spec.to_json() if p.spec else None) for p in plan])
        self.assertEqual(runs[0], runs[1])
        other = itertools.islice(iter_plan(TASK, 8, self.spec_fn(), near_duplicates=True, arms=arms), 12)
        self.assertNotEqual([p.scenario_key for p in other], [r[3] for r in runs[0]])

    def test_the_spec_covers_both_arms(self):
        plan = next(iter(iter_plan(TASK, 0, self.spec_fn())))
        self.assertEqual(len(plan.spec.initial_q), 12)
        self.assertEqual(plan.spec.scene, "fx_two_arm")
        self.assertEqual(plan.spec.arm, "so101")

    def test_scenario_key_includes_the_arm_ids(self):
        spec = next(iter(iter_plan(TASK, 0, self.spec_fn()))).spec
        base = scenario_key(spec)
        with_arms = scenario_key(spec, (("left", "so101"), ("right", "so101")))
        swapped = scenario_key(spec, (("a", "so101"), ("b", "so101")))
        self.assertEqual(len({base, with_arms, swapped}), 3)
        self.assertEqual(with_arms, scenario_key(spec, [["left", "so101"], ["right", "so101"]]))

    def test_names_cameras_and_mapping_agree_with_the_scene(self):
        names = scene_feature_names(self.scene)
        self.assertEqual(list(scene_mapping(self.scene).names), [n[:-4] for n in names])
        self.assertEqual(scene_camera_names(self.scene), ["room", "left_wrist_cam", "right_wrist_cam"])
        from sim.envs.scene_layout import build_layout
        self.assertEqual(scene_camera_names(self.scene), [c.name for c in build_layout(self.scene).cameras])

    def test_scene_without_the_tasks_arms_is_a_config_error(self):
        from dataclasses import replace
        one = replace(self.scene, arms=(self.scene.arms[0], replace(self.scene.arms[1], id="other")))
        with self.assertRaises(ConfigError):
            make_expert_factory(self.task, "so101", scene=one)


if __name__ == "__main__":
    unittest.main()
