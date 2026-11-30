"""CPU backends of the job runner: generation and dry runs on the kinematic fake environments (no Isaac).

These run inside the job runner process (a child of the MCP server), never in the server itself. They use the same
``run_generation`` / ``run_episode`` loop as scripted generation, with ``FakeEnv`` / ``MultiArmFakeEnv`` and
``LiteDatasetWriter`` (no pixels; cameras are declared as features only).

``scene_env`` points ``core.scenes`` at one scene folder (S2R_SCENE_DIR wins over the name there). Loading a task
fresh (``fresh_task``) bypasses the per-process task cache, so an edited ``task.toml`` is read again.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import core.datasets.frames as _frames

FAKE_CAMERA_SIZE = {"height": 48, "width": 64}
_ENV_LOCK = threading.RLock()


@contextlib.contextmanager
def scene_env(folder: str | os.PathLike | None):
    """Set S2R_SCENE_DIR to ``folder`` for the block (None leaves it alone)."""
    if folder is None:
        yield
        return
    with _ENV_LOCK:
        old = os.environ.get("S2R_SCENE_DIR")
        os.environ["S2R_SCENE_DIR"] = str(folder)
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("S2R_SCENE_DIR", None)
            else:
                os.environ["S2R_SCENE_DIR"] = old


def fresh_task(name: str):
    """The task ``name`` built from its current files (data-driven tasks), else through the normal loader."""
    from core.tasks.base import available_tasks, load_task_spec, tasks_dir
    from core.tasks.loader import load_task

    if name not in available_tasks():
        raise FileNotFoundError(f"Unknown task {name!r}; available: {available_tasks()}")
    if (tasks_dir() / name / "__init__.py").is_file():
        return load_task(name)
    from core.tasks.generic import GenericTask
    from core.tasks.modes import ModeTask

    spec = load_task_spec(name)
    return (ModeTask if spec.raw.get("modes") else GenericTask)(spec)


class AttemptLimit(Exception):
    """Raised before an attempt would exceed ``limit_attempts``; the progress file then says ``stopped``."""

    progress_status = "stopped"


def _rig(task, scene, cfg_arm: str, fps: int, noise=None, weights=None):
    """(env, expert_factory, mapping, spec_fn) of one task on one scene."""
    from core.generate.loop import make_expert_factory, make_spec_fn
    from core.generate.multi_env import make_fake_env
    from core.generate.scene_run import scene_mapping

    env = make_fake_env(task, scene, fps=fps)
    experts = make_expert_factory(task, cfg_arm, scene=scene)
    spec_fn = make_spec_fn(task, cfg_arm, scene=scene.name, noise=noise, weights_override=weights, fps=fps)
    return env, experts, scene_mapping(scene), spec_fn


def run_fake_generation(config_path: str, scene_dir: str | None, limit_attempts: int | None = None) -> dict[str, Any]:
    """Generate every task of the config on the fake env; the result lists the datasets and their counts."""
    from core.generate.config import load_generate_config
    from core.generate.loop import run_generation
    from core.generate.scene_run import scene_camera_names, scene_feature_names
    from core.scenes import load_scene

    cfg = load_generate_config(config_path)
    started = time.monotonic()
    executed = [0]
    results: dict[str, Any] = {}
    with scene_env(scene_dir):
        scene = load_scene(cfg.scene)
        for name in cfg.tasks:
            task = fresh_task(name)
            env, experts, mapping, spec_fn = _rig(task, scene, cfg.arm, cfg.fps, cfg.noise, cfg.perturbation_weights)
            cameras = {n: dict(FAKE_CAMERA_SIZE) for n in scene_camera_names(scene)} if cfg.cameras else None
            writer = _frames.LiteDatasetWriter(cfg.dataset_root(name), fps=cfg.fps,
                                                       joint_names=scene_feature_names(scene),
                                       cameras=cameras)

            def limited(spec, inner=experts):
                if limit_attempts and executed[0] >= limit_attempts:
                    raise AttemptLimit()
                executed[0] += 1
                return inner(spec)

            stopped = False
            try:
                summary = run_generation(cfg, name, env, writer, expert_factory=limited, mapping=mapping,
                                         spec_fn=spec_fn, git_commit="0" * 40, progress_interval_s=1.0)
                counts = {"accepted": {k.value: v for k, v in summary.accepted.items()},
                          "rejected": dict(summary.rejected), "skipped": summary.skipped, "attempts": summary.attempts}
            except AttemptLimit:
                from core.generate.progress import read_progress

                stopped = True
                state = read_progress(cfg.dataset_root(name))
                counts = {"accepted": state["accepted"], "rejected": state["rejected"], "skipped": state["skipped"],
                          "attempts": state["attempts"]}
            finally:
                env.close()
            results[name] = {"root": str(cfg.dataset_root(name)), "stopped_by_limit": stopped, **counts}
            if stopped:
                break
    return {"backend": "fake", "datasets": results, "wall_time_s": round(time.monotonic() - started, 2)}


# ---------------------------------------------------------------------------------------------- dry runs
def failed_stage(stages: list[str], outcome: dict[str, Any]) -> str | None:
    """The stage a failed episode did not get past: the graph's own ``failure_stage``, else the stage after the
    furthest one reached in the task's stage order."""
    if outcome.get("success"):
        return None
    if outcome.get("failure_stage"):
        return outcome["failure_stage"]
    furthest = outcome.get("furthest_stage")
    if furthest in stages:
        index = stages.index(furthest) + 1
        return stages[index] if index < len(stages) else furthest
    return stages[0] if stages else None


def summarize_outcomes(task: str, scene: str, backend: str, stages: list[str],
                       outcomes: list[dict[str, Any]], wall_time_s: float) -> dict[str, Any]:
    """The result shape of a dry run (both backends): success rate, per-episode outcomes, failed-stage and
    failed-arm histograms, video paths."""
    stage_hist: Counter = Counter()
    arm_hist: Counter = Counter()
    for item in outcomes:
        item["failed_stage"] = failed_stage(stages, item)
        if not item.get("success"):
            stage_hist[item["failed_stage"] or "unknown"] += 1
            if item.get("failure_arm"):
                arm_hist[item["failure_arm"]] += 1
    successes = sum(1 for item in outcomes if item.get("success"))
    return {"task": task, "scene": scene, "backend": backend, "episodes": len(outcomes), "successes": successes,
            "success_rate": round(successes / len(outcomes), 4) if outcomes else 0.0, "stages": list(stages),
            "outcomes": outcomes, "failed_stage_histogram": dict(stage_hist), "failed_arm_histogram": dict(arm_hist),
            "videos": [item["video"] for item in outcomes if item.get("video")],
            "wall_time_s": round(wall_time_s, 2)}


def run_fake_dry_run(task_name: str, scene_name: str, scene_dir: str | None, episodes: int,
                     seed: int) -> dict[str, Any]:
    """``episodes`` success-kind expert episodes on the fake env (no noise, no perturbation)."""
    from core.generate.loop import run_episode
    from core.generate.plan import attempt_seed
    from core.generate.scene_run import scene_feature_names
    from core.scenes import load_scene

    started = time.monotonic()
    outcomes = []
    with scene_env(scene_dir), tempfile.TemporaryDirectory(prefix="s2r_dry_run_") as tmp:
        scene = load_scene(scene_name)
        task = fresh_task(task_name)
        arm_type = scene.arms[0].type
        env, experts, mapping, spec_fn = _rig(task, scene, arm_type, 30)
        writer = _frames.LiteDatasetWriter(Path(tmp) / "scratch", fps=30,
                                                   joint_names=scene_feature_names(scene))
        arms = tuple((a.id, a.type) for a in scene.arms) if len(scene.arms) > 1 else None
        try:
            for index in range(episodes):
                spec = spec_fn("success", index, attempt_seed(seed, task_name, "success", index))
                extras: dict[str, Any] = {}
                result, _ = run_episode(spec, task, env, experts(spec), writer, mapping, extras=extras, arms=arms)
                writer.discard_episode()
                outcomes.append({"index": index, "seed": spec.seed, "success": bool(result.success),
                                 "status": result.status.value,
                                 "reason": result.reason.value if result.reason else None,
                                 "failure_mode": result.failure_mode, "furthest_stage": result.furthest_stage,
                                 "failure_stage": extras.get("failure_stage"), "failure_arm": extras.get("failure_arm"),
                                 "frames": result.num_frames, "video": None, "error": extras.get("error")})
        finally:
            env.close()
        stages = list(task.stages)
    return summarize_outcomes(task_name, scene_name, "fake", stages, outcomes, time.monotonic() - started)
