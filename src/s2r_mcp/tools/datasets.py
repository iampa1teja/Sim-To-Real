"""Dataset tools (M-7): start a generation as a job, follow it, cancel it, read its log, list and summarise datasets.

Generation runs in a child process (``s2r_mcp.job_runner``): backend ``fake`` on the CPU with the kinematic fake env,
backend ``sim`` through ``docker exec`` of the existing ``scripted_generate`` console script in the sim container.
The config is validated (``load_generate_config``, task and scene load, roles against the scene's arms) before a job
is queued; a bad config returns ``validation_failed`` and queues nothing.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from core.generate.errors import ConfigError, GenerationError
from core.scenes import writer
import core.datasets.audit as _audit_module
from s2r_mcp import container
from s2r_mcp.errors import NotFound, ValidationFailed
from s2r_mcp.fake_runs import failed_stage, fresh_task, scene_env
from s2r_mcp.jobs import JobStore
from s2r_mcp.registry import tool
from s2r_mcp.tools._common import Name, StrictModel
from s2r_mcp.tools._jobs import (JobIdIn, JobOut, StartedOut, datasets_root, job_out, resolve_path, shared_dir,
                                 under_datasets)


# ---------------------------------------------------------------------------------------------- start_generation
class Quotas(StrictModel):
    success: int = Field(ge=0, le=100000)
    failure: int = Field(0, ge=0, le=100000)
    recovery: int = Field(0, ge=0, le=100000)


class InlineConfig(StrictModel):
    task: Name
    scene: Name
    quotas: Quotas
    master_seed: int = Field(0, ge=0, le=2**63)
    shard: str = Field("0/1", pattern=r"^[0-9]+/[0-9]+$", description='"i/n": this run makes shard i of n.')
    dst_root: str | None = Field(None, description="Dataset folder (under the datasets folder; the dataset lands in "
                                                   "<dst_root>/<task>). Default outputs/<task>-<job id>.")
    cameras: bool = True


class StartGenerationIn(StrictModel):
    config_path: str | None = Field(None, description="A generation YAML (configs/generate/*.yaml).")
    config: InlineConfig | None = Field(None, description="Or an inline config: task, scene, quotas, ...")
    backend: Literal["fake", "sim"] = Field("fake", description='"fake": CPU kinematic env, no physics or pixels. '
                                                                '"sim": scripted_generate in the sim container.')
    limit_attempts: int | None = Field(None, ge=1, description="Stop after this many executed attempts.")
    dst_root: str | None = Field(None, description="Overrides dst_root of config_path.")

    @model_validator(mode="after")
    def _one_source(self):
        if (self.config_path is None) == (self.config is None):
            raise ValueError("give exactly one of config_path or config")
        return self


def _scene_folder(scene: str) -> Path:
    folder = writer.scene_folder(scene)
    if not (folder / "scene.toml").is_file():
        raise ValidationFailed(f"Unknown scene {scene!r}", {"scene": scene, "scenes": writer.list_scene_names()})
    return folder


def _config_dict(inputs: StartGenerationIn, job_id: str) -> dict[str, Any]:
    if inputs.config is not None:
        c = inputs.config
        scene_folder = _scene_folder(c.scene)
        from core.scenes.writer import load_scene_at

        arms = load_scene_at(scene_folder).arms
        if not arms:
            raise ValidationFailed(f"Scene {c.scene!r} has no arms; place one with place_arm", {"scene": c.scene})
        return {"arm": arms[0].type, "scene": c.scene, "tasks": [c.task], "master_seed": c.master_seed,
                "quotas": c.quotas.model_dump(), "shard": c.shard,
                "dst_root": c.dst_root or str(datasets_root() / f"{c.task}-{job_id}"),
                "repo_id": "local/{task}", "fps": 30, "cameras": c.cameras}
    path = resolve_path(inputs.config_path)
    if not path.is_file():
        raise NotFound(f"No such config file: {inputs.config_path}", {"config_path": inputs.config_path})
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationFailed(f"{inputs.config_path} is not readable YAML: {exc}") from None
    if not isinstance(raw, dict):
        raise ValidationFailed(f"{inputs.config_path} must hold a YAML mapping")
    return raw


def _validate_config(raw: dict[str, Any], job_id: str) -> tuple[Any, Path]:
    """The loaded GenerateConfig and scene folder; every problem is validation_failed."""
    with tempfile.TemporaryDirectory(prefix="s2r_cfg_") as tmp:
        probe = Path(tmp) / "config.yaml"
        probe.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        from core.generate.config import load_generate_config

        try:
            cfg = load_generate_config(probe)
        except (ConfigError, ValueError, TypeError, KeyError) as exc:
            raise ValidationFailed(f"Invalid generation config: {exc}") from None
    scene_folder = _scene_folder(cfg.scene)
    with scene_env(scene_folder):
        try:
            from core.scenes import load_scene

            scene = load_scene(cfg.scene)
        except (ConfigError, ValueError, KeyError) as exc:
            raise ValidationFailed(f"Scene {cfg.scene!r} does not load: {exc}") from None
        if cfg.arm not in {arm.type for arm in scene.arms}:
            raise ValidationFailed(f"arm {cfg.arm!r} is not an arm type of scene {cfg.scene!r} "
                                   f"({sorted({a.type for a in scene.arms})})")
        ids = {arm.id for arm in scene.arms}
        for name in cfg.tasks:
            try:
                task = fresh_task(name)
            except FileNotFoundError as exc:
                raise ValidationFailed(str(exc), {"task": name}) from None
            except (ConfigError, GenerationError, ValueError, TypeError, KeyError) as exc:
                raise ValidationFailed(f"Task {name!r} does not load: {exc}", {"task": name}) from None
            missing = sorted({a for t in task.episode_tasks() for a in t.spec.arm_roles.values()} - ids)
            if missing:
                raise ValidationFailed(f"Task {name!r} needs arm(s) {missing} that scene {cfg.scene!r} does not have "
                                       f"(arms: {sorted(ids)})", {"task": name, "scene": cfg.scene})
    return cfg, scene_folder


@tool("start_generation", "Start dataset generation as a job and return its id at once. Give a config file or an "
      "inline config (task, scene, quotas, master_seed, shard, dst_root, cameras). Backend fake runs on the CPU; "
      "backend sim runs scripted_generate in the sim container. Poll with job_status.",
      StartGenerationIn, StartedOut)
def start_generation(inputs: StartGenerationIn) -> StartedOut:
    store = JobStore()
    job_id = store.new_id()
    raw = _config_dict(inputs, job_id)
    if inputs.dst_root is not None:
        raw["dst_root"] = inputs.dst_root
    if "dst_root" in raw:
        raw["dst_root"] = str(under_datasets(raw["dst_root"], "dst_root"))
    cfg, scene_folder = _validate_config(raw, job_id)
    folder = shared_dir(store, job_id)
    config_file = folder / "config.yaml"
    params: dict[str, Any] = {"backend": inputs.backend, "config_path": str(config_file), "scene": cfg.scene,
                              "scene_dir": str(scene_folder), "tasks": list(cfg.tasks),
                              "limit_attempts": inputs.limit_attempts,
                              "dataset_roots": {name: str(cfg.dataset_root(name)) for name in cfg.tasks}}
    if inputs.backend == "sim":  # every path must be visible in the container; check before anything is written
        params["container_config"] = container.to_container_path(config_file)
        params["container_marker"] = params["container_config"]
        raw = {**raw, "dst_root": container.to_container_path(cfg.dst_root)}  # the container's view of the folder
        params["container_env"] = {**container.forwarded_env(),
                                   "S2R_SCENE_DIR": container.to_container_path(scene_folder)}
    folder.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    job = store.start("generation", params, job_id=job_id)
    return StartedOut(job_id=job["id"], kind="generation", state=job["state"], backend=inputs.backend,
                      log_path=job["log_path"], dataset_roots=params["dataset_roots"])


# ---------------------------------------------------------------------------------------------- job tools
class ListJobsIn(StrictModel):
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"] | None = None
    kind: Literal["generation", "dry_run"] | None = None
    limit: int = Field(20, ge=1, le=200)


class JobSummary(StrictModel):
    id: str
    kind: str
    state: str
    created_at: str
    finished_at: str | None = None
    task: str | None = None
    backend: str | None = None


class ListJobsOut(StrictModel):
    jobs: list[JobSummary]
    total: int


class CancelOut(StrictModel):
    cancelled: bool = Field(description="False when the job had already finished.")
    job: JobOut


class JobLogsIn(JobIdIn):
    tail: int = Field(50, ge=1, le=2000, description="Number of lines from the end.")


class JobLogsOut(StrictModel):
    job_id: str
    state: str
    lines: list[str]
    truncated: bool
    log_path: str


@tool("job_status", "State of a job (queued, running, succeeded, failed, cancelled) with its result or error, and "
      "for a generation the run's generation_progress.json (counts, eta, summary). A dead runner shows as failed.",
      JobIdIn, JobOut)
def job_status(inputs: JobIdIn) -> JobOut:
    return job_out(JobStore().status(inputs.job_id))


@tool("list_jobs", "List jobs, newest first, optionally filtered by state or kind.", ListJobsIn, ListJobsOut)
def list_jobs(inputs: ListJobsIn) -> ListJobsOut:
    jobs = [j for j in JobStore().list()
            if inputs.state in (None, j["state"]) and inputs.kind in (None, j["kind"])]
    rows = []
    for job in jobs[:inputs.limit]:
        params = job.get("params") or {}
        task = params.get("task") or (params.get("tasks") or [None])[0]
        rows.append(JobSummary(id=job["id"], kind=job["kind"], state=job["state"], created_at=job["created_at"],
                               finished_at=job.get("finished_at"), task=task, backend=params.get("backend")))
    return ListJobsOut(jobs=rows, total=len(jobs))


@tool("cancel_job", "Cancel a queued or running job: its whole process group is stopped (and the container-side "
      "generation process for backend sim). The state becomes cancelled.", JobIdIn, CancelOut)
def cancel_job(inputs: JobIdIn) -> CancelOut:
    job, cancelled = JobStore().cancel(inputs.job_id)
    return CancelOut(cancelled=cancelled, job=job_out(job))


@tool("job_logs", "The last lines of a job's log (stdout and stderr of its runner).", JobLogsIn, JobLogsOut)
def job_logs(inputs: JobLogsIn) -> JobLogsOut:
    store = JobStore()
    job = store.status(inputs.job_id)
    lines, truncated = store.logs(inputs.job_id, inputs.tail)
    return JobLogsOut(job_id=job["id"], state=job["state"], lines=lines, truncated=truncated,
                      log_path=job["log_path"])


# ---------------------------------------------------------------------------------------------- datasets
class ListDatasetsIn(StrictModel):
    root: str | None = Field(None, description="Folder to search (under the datasets folder). Default: all of it.")


class DatasetRow(StrictModel):
    root: str
    name: str
    episodes: int
    task: str | None = None
    scene: str | None = None
    codebase_version: str | None = None
    audit: Literal["passed", "failed", "none"] = Field(description="As stored in audit_report.json (may be stale).")


class ListDatasetsOut(StrictModel):
    datasets_root: str
    datasets: list[DatasetRow]


class DatasetSummaryIn(StrictModel):
    root: str = Field(description="A dataset folder (the one with meta/info.json) under the datasets folder.")
    run_audit: bool = Field(True, description="Run the audit when no current passing report exists.")


class AuditOut(StrictModel):
    status: Literal["passed", "failed", "error", "skipped"]
    ran: bool = Field(description="True when this call ran the audit (none was current).")
    episodes: int | None = None
    failed_checks: list[dict[str, Any]] = Field(default_factory=list)
    message: str | None = None


class DatasetSummaryOut(StrictModel):
    root: str
    task: str | None = None
    scene: str | None = None
    episodes: int
    frames: int | None = None
    fps: int | None = None
    episodes_by_kind: dict[str, int]
    failure_stages: dict[str, int] = Field(description="Failed episodes by the stage they failed at.")
    failure_arms: dict[str, int]
    joint_names: list[str]
    cameras: list[str]
    audit: AuditOut


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _plan(root: Path) -> dict[str, Any]:
    return _read_json(root / "meta" / "generation_plan.json") or {}


def _stored_audit(root: Path) -> str:
    report = _read_json(root / "meta" / "audit_report.json")
    if report is None:
        return "none"
    return "passed" if report.get("passed") is True else "failed"


def _dataset_roots(base: Path, depth: int = 4) -> list[Path]:
    found = []
    if (base / "meta" / "info.json").is_file():
        return [base]
    if depth <= 0 or not base.is_dir():
        return found
    for child in sorted(base.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            found.extend(_dataset_roots(child, depth - 1))
    return found


@tool("list_datasets", "Datasets under the datasets folder (outputs/ or $S2R_DATASETS) with their episode counts.",
      ListDatasetsIn, ListDatasetsOut)
def list_datasets(inputs: ListDatasetsIn) -> ListDatasetsOut:
    base = datasets_root().resolve()
    start = under_datasets(inputs.root, "root") if inputs.root else base
    rows = []
    for root in _dataset_roots(start):
        info = _read_json(root / "meta" / "info.json") or {}
        plan = _plan(root)
        rows.append(DatasetRow(root=str(root), name=root.relative_to(base).as_posix() if root != base else ".",
                               episodes=int(info.get("total_episodes", 0)), task=plan.get("task"),
                               scene=plan.get("scene"), codebase_version=info.get("codebase_version"),
                               audit=_stored_audit(root)))
    return ListDatasetsOut(datasets_root=str(base), datasets=rows)


def _audit(root: Path, scene_name: str | None, run: bool) -> AuditOut:
    audit_module = _audit_module
    audit_dataset, content_digest = audit_module.audit_dataset, audit_module.content_digest
    read_audit_report, write_audit_report = audit_module.read_audit_report, audit_module.write_audit_report

    try:
        report = read_audit_report(root)
        if report.content_digest == content_digest(root) and report.passed:
            return AuditOut(status="passed", ran=False, episodes=report.episodes)
    except (OSError, ValueError, GenerationError):
        pass
    if not run:
        return AuditOut(status="skipped", ran=False, message="no current passing audit report; run_audit is false")
    folder = writer.scene_folder(scene_name) if scene_name else None
    try:
        with scene_env(folder if folder is not None and (folder / "scene.toml").is_file() else None):
            report = audit_dataset(root)
    except Exception as exc:  # noqa: BLE001 - an audit that cannot run is reported, not raised
        return AuditOut(status="error", ran=True, message=f"{type(exc).__name__}: {exc}")
    message = None
    try:
        write_audit_report(root, report)
    except PermissionError as exc:  # a dataset written by the container's root user is read-only here
        message = f"audit ran; report not stored (dataset folder is read-only: {exc.filename})"
    failed = [{"name": c["name"], "details": list(c["details"])[:5]} for c in report.checks if not c["passed"]]
    return AuditOut(status="passed" if report.passed else "failed", ran=True, episodes=report.episodes,
                    failed_checks=failed, message=message)


@tool("dataset_summary", "Summarise one dataset: episodes per kind, failure stages and arms, joint names, cameras, "
      "and its audit status (the audit is run, on the CPU, when no current passing report exists).",
      DatasetSummaryIn, DatasetSummaryOut)
def dataset_summary(inputs: DatasetSummaryIn) -> DatasetSummaryOut:
    from core.datasets.task_meta import list_sidecars, read_sidecar

    root = under_datasets(inputs.root, "root")
    info = _read_json(root / "meta" / "info.json")
    if info is None:
        raise NotFound(f"No dataset at {inputs.root} (no meta/info.json)", {"root": inputs.root})
    plan = _plan(root)
    by_kind: Counter = Counter()
    stages: Counter = Counter()
    arms: Counter = Counter()
    frames = 0
    for index in list_sidecars(root):
        sc = read_sidecar(root, index)
        by_kind[sc.get("kind", "unknown")] += 1
        frames += int(sc.get("num_frames") or 0)
        if sc.get("success") is False:
            stage = failed_stage(list(sc.get("stages") or []), {"success": False, **{
                k: sc.get(k) for k in ("failure_stage", "furthest_stage")}})
            if stage:
                stages[stage] += 1
            if sc.get("failure_arm"):
                arms[sc["failure_arm"]] += 1
    features = info.get("features", {})
    names = list((features.get("action") or {}).get("names") or [])
    cameras = sorted(k[len("observation.images."):] for k in features if k.startswith("observation.images."))
    audit = _audit(root, plan.get("scene"), inputs.run_audit)
    return DatasetSummaryOut(root=str(root), task=plan.get("task"), scene=plan.get("scene"),
                             episodes=sum(by_kind.values()), frames=frames or None, fps=info.get("fps"),
                             episodes_by_kind=dict(by_kind), failure_stages=dict(stages), failure_arms=dict(arms),
                             joint_names=names, cameras=cameras, audit=audit)
