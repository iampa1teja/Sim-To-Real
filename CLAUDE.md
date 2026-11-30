# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`s2r` is an SO-101 sim-to-real platform. It uses Isaac Lab 3.0 (Newton / MJWarp) for simulation, LeRobot v0.6.1 for teleop and datasets, and plug-in policy servers (GR00T N1.7, MolmoAct2). The current work (v5, branch `v5`, spec `V5_PROMPT.md`) adds a **two-arm model**, an **object library** and an **MCP server** (`src/s2r_mcp/`) on top of v4's scripted dataset generation for 18 tasks (the `prim_*` primitives, pick/place, stacking). README.md has the layout, naming and commands. The pre-restructure code lives on branch `v1`.

## Two runtimes

- **Host (CPU only, no Isaac):** a uv venv with the `host` dependency group. All `tests/` run here.
- **`s2r-sim` container (Isaac, Python 3.11):** anything that imports `isaaclab`/`isaacsim`/`omni`/`pxr`/`warp`/`lerobot`. Host sessions cannot run sim code. The owner runs the `tools/sim_checks/check_*.py` scripts (see its README). They are not collected by pytest.

Code must stay valid on Python 3.11, so don't use 3.12+ syntax or stdlib APIs. The host venv runs 3.13.

## Commands

```bash
uv sync --group host --group mcp                                       # host deps (numpy, scipy, torch, pyarrow, pytest, ...); mcp group = MCP server
uv run --group host --group mcp pytest tests -q         # CPU suite (pin to E-cores, see Specs)
uv run --group host pytest tests/core/tasks/test_predicates.py -q -k SomeTestName   # single file / test
```

- `tests/core/test_no_duplicates.py` and `tests/core/test_generation_*.py` are the main gates for generation logic. They run the whole loop on `FakeEnv`.
- Lint config is in `.flake8` (max line 120, google docstrings). flake8 is not in the host group.

CLI (`./s2r` = `PYTHONPATH=src python3 -m cli`):

```bash
./s2r --dry-run generate --config_path configs/generate/smoke.yaml   # print the docker exec command only
./s2r envs                                                           # list arms, scenes, tasks, gym ids
./s2r build sim|serve|train|all
```

- Sim commands (`record`, `eval`, `generate`, `generate-plan`, `dr-replay`, `dataset-audit|merge|split|upload`, `arm-kinematics`, `calibrate`, ...) become `docker exec ... s2r-sim s2r-entrypoint <console_script> <args>`. Every argument after the command passes through unchanged.
- The container comes from `compose.yaml`. Add `compose.hardware.yaml` for the real leader/follower and cameras; device ports are in `.env` (copy `.env.example`).
- Policy commands (`serve`, `prepare`/`train`/`verify`, `tunnel`, `sync`) run on the host or on a remote GPU with `--host user@box --remote-root /abs/path`.

## Architecture

### Arm, scene and task are data

- `arms/<arm>/arm.toml` holds links, joints, actuators, LeRobot names, `[arm.kinematics]`, `[arm.gripper]`, `[arm.expert]` and `[arm.workspace]`. `kinematics.json` beside it is generated in the container by `s2r arm-kinematics` and committed.
- `scenes/<scene>/scene.toml` is the only source for a scene (v5): kind, table or scanned room, the `[[scene.arms]]` list (id, type, pose, mount correction, home joints, wrist camera, joint mapping, limits), room camera, lighting, appearance. `core.scenes.load_scene()` returns a `SceneConfig`; `load_setup()` returns the old `real_setup.json` dict for one-arm scenes only. A scene with no `[[scene.arms]]` still loads from its setup JSON as one arm `main`. `scenes/_template/` is the starting point.
- `tasks/<task>/` contains:
  - `task.toml`: all task behaviour and tuning values.
  - Nothing else for a data-driven task. With no `__init__.py`, `core.tasks.loader.load_task` builds `ModeTask` (when `[task.modes]` exists) or `GenericTask`. `[task.variants]` value `"generic"` means `sim.envs.generic_task_cfg:apply_<variant>`.
  - Small Isaac tweaks are data: `[task.teleop] slot_colors = "palette"`, `[task.physics] njmax = N`, `[task.contact_sensors.<name>] link = "<arm link key>"`.
  - Only `pick_place_cube` keeps `__init__.py` (`TASK`) and `env_cfg.py`; a folder that has `__init__.py` is imported as before.
- Selection uses `S2R_ARM`/`S2R_SCENE`/`S2R_TASK`, or `--arm/--scene/--task`. Tests use `S2R_ARMS_DIR`/`S2R_SCENE_DIR`/`S2R_TASKS_DIR` to point at fixtures.
- **Import-time constants** (`ARM_NAME`, `TASK_NAME`, `FOLLOWER_JOINTS`, `SETUP_PATH`) are frozen at first import. New code passes `arm=`/`name=` explicitly and reads joint names from `load_arm_spec(arm)`.
- Tasks are imported as a synthetic package by `core.tasks.loader.load_task`. The cache is keyed by name, which is why test fixture tasks use an `fx_` prefix.
- Task classes in `src/core/tasks/` and `tasks/`:
  - `Task` (`base.py`): the base class, with `StageTracker` and failure rules.
  - `GenericTask` (`generic.py`): driven by the `[task.stages]`, `[task.checks]` and `[task.failures]` tables plus a predicate registry.
  - `ModeTask` (`modes.py`): reads `[task.modes.*]` tables and picks a mode/count per episode (stacking tasks).
  - Legacy `PickPlaceTask` (`tasks/pick_place_cube`): uses contact-sensor signals.
- `sim.envs` registers `S2R-<scene>` and one `S2R-<task>-<variant>` gym id per `[task.variants]` entry. Each id builds the scene cfg first, then applies the task's variant function.
- **Newton builds the model once.** Every object a task could need (`count_max` per object set) is built up front and parked off the table. Episodes teleport and recolour the active ones.

### `src/core` vs `src/sim`

- `src/core/` never imports Isaac or LeRobot at module level. Container-only helpers in `core/datasets/{merge,streaming,upload}.py` import lazily inside functions. New core modules don't import torch.
- `src/sim/` is the thin Isaac side: envs, scene, teleop, recording, generate, eval. Sim modules that CPU tests import (`scripted_generate`, `extract_kinematics`, `dr_variants`) keep Isaac imports inside functions.
- `src/cli/paths.py` contains pure planners that return a `Plan` and never execute anything. `SIM_PROGRAMS` maps CLI names to console scripts. A new sim program needs both a `SIM_PROGRAMS` row and a `[project.scripts]` entry in `pyproject.toml`; tests check both.

### v4 generation pipeline

- **The seam is `core/generate/protocols.py`.** It defines `GenEnv`, `EpisodeWriter` and `Expert`. `core/generate/loop.py` (`run_generation`) is pure Python against these.
- **CPU and Isaac share the loop:**
  - CPU: `FakeEnv` (kinematic) and `MemoryWriter`/`LiteDatasetWriter`.
  - Isaac: `sim/generate/isaac_gen_env.py` (`IsaacGenEnv`, `RecorderEpisodeWriter`), driven by `sim/generate/scripted_generate.py`.
- **The expert is data.** `[task.expert] steps = [...]` composes skills from `core/expert/skills.py`.
  - `core/expert/machine.py` is a closed-loop state machine using damped-least-squares IK (`core/arms/kinematics.py`).
  - It outputs absolute joint targets clamped to limits, so the recorded action equals the executed action.
- **Episode kinds are success, failure and recovery.**
  - Failure means a perturbation plus a blind expert.
  - Recovery means a perturbation plus closed-loop re-entry at the earliest unsatisfied stage.
  - Labels come from the observed outcome, not the intent.
  - Per-frame `label.*` columns are written into the dataset.
- **No duplicates is a hard requirement.**
  - Seeds: `derive_seed(master_seed, task, kind, index)`, with per-purpose sub-RNGs from `rng_for`.
  - Fingerprints (`core/generate/fingerprint.py`): `scenario_key`, `traj_fp`, `appearance_fp`, `episode_fp`.
  - Every attempt is one line in the append-only `<root>/meta/generation_manifest.jsonl`. Resume reconciles against it.
  - `dataset-audit` recomputes fingerprints. Merge, upload and split refuse a dataset without a passing, current audit.
- **Sidecars:** v2 per-episode files are `<root>/task_meta/episode_NNNNNN.json` (`core/datasets/task_meta.py`). The legacy v1 `pick_place_meta/` from teleop recordings is still readable.
- **Run configs:** `configs/generate/*.yaml` holds quotas, shards (`--shard i/n`) and DR settings. `dr_replay` re-renders originals with appearance randomisation.

### Policies

`policies/<name>/` holds `policy.toml`, `client.py`, `server.py` and an optional `train/`. `client.py` runs beside the robot or sim and must not import torch. `server.py` runs in that policy's own uv venv inside the serve container. Folders starting with `_` are skipped. Create a new policy with `new_policy <name>`, which copies `_template/`. Note that `policies/README.md` references `tests/policies/test_conformance.py` and `docs/07-policy-plugins.md`, which don't exist in this branch.

## Specs and conventions

- The spec for the current work is `V5_PROMPT.md` (§3a has the binding two-arm design notes).
- **Schema pointers:** scenes `src/core/scenes/README.md`, objects `objects/README.md`, tasks (arm roles, stage graph, points) `src/core/tasks/README.md`, expert and guard `src/core/expert/README.md`, MCP tools `src/s2r_mcp/README.md`, future backend `backend/README.md`.
- **Two-arm naming:** one arm is `main` with no prefix; N arms prefix every per-arm name with `<id>_`. The scene frame is the first arm's base frame. Never hard-code `left`/`right`; read ids from the scene.
- **MCP and sim worker:** `s2r_mcp` never imports Isaac, pxr, lerobot or torch. It reaches the simulator only through `sim/worker.py` (ZMQ, `S2R_SIM_WORKER`) in the container. Its tests live in `tests/mcp/`.
- **Test pinning:** this machine's P-cores are faulty and crash long runs, so pin to the E-cores: `PYTHONPATH=src taskset -c 16-31 .venv/bin/python -m pytest <paths> -q -p no:cacheprovider`. Hardware notes and counts: `tests/V5_BASELINE.md`.
- **Gates per folder:** `src/core/expert`, `src/core/generate`: `tests/core/test_no_duplicates.py`, `tests/core/test_generation_*.py` and the no-literals test. `src/core/scenes`, `tasks/`, `scenes/`: `tests/core/scenes`, `tests/core/tasks`. `objects/`: `tests/core/objects`. `src/s2r_mcp`: `tests/mcp`. `src/cli`: `tests/sim/test_generate_cli.py`. `README.md`: `tests/test_readme_commands.py` (every command in it must run `--help`; keep it true when commands change).
- **Units, frames and quaternions** (contracts §1):
  - Lengths are in metres and angles in radians. TOML keys carry `_m`, `_deg` or `_steps`.
  - Poses are in the robot base-link frame.
  - Quaternions are **XYZW in memory, WXYZ on disk**; on-disk keys end in `_wxyz`.
  - Joint vectors follow `[arm.joints].names` order.
  - Dataset `action`/`observation.state` are raw LeRobot units (−100…100, gripper 0…100), stored as float32.
- **RNG:** use only `np.random.default_rng` via `core.generate.seeds`. Never use global `np.random` or the `random` module in new code.
- **Errors:** use the `core/generate/errors.py` hierarchy. `ConfigError` and `SchemaError` subclass `ValueError` and are raised at load time.
- **No SO-101 literals in generic code.** Joint names, `"so101"`, `"gripper"` and `"jaw"` must not appear in `src/core/expert`, `src/core/generate`, the generic sim env/generator modules and similar code. Tests enforce this, so read the names from `arm.toml`. Per-task tuning belongs in `task.toml`, not in code.
- **Tests:**
  - Write `unittest.TestCase` classes run by pytest, with no pytest fixtures, markers or hypothesis. Property tests loop over fixed seeds with `self.subTest`.
  - Test basenames must be unique across `tests/`, because there are no `__init__.py` files. `tests/core/` is grouped by topic (`arms`, `scenes`, `objects`, `tasks`, `expert`, `generate`, `datasets`). `tests/conftest.py` puts `tests/` on `sys.path` so `from support import temp_env, copy_fixture, ...` works (`tests/support/` holds the shared helpers, `tests/fakes.py` the fakes). Fixtures live under `tests/fixtures/` by kind: `arms/`, `scenes/`, `tasks/{basic,generation}/`, `datasets/`, `golden/`, `configs/`.
  - Copy fixtures from `tests/fixtures/` into a temp dir. Never mutate the real `arms/`, `tasks/` or `scenes/`.
  - Isaac-dependent tests use `skipUnless(importlib.util.find_spec("isaaclab"), ...)`. Isaac-free sim tests use AST exec or `sys.modules` stubs.
