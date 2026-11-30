# s2r_mcp: MCP server for scenes, objects, checks, tasks and datasets

A simulator-free [MCP](https://modelcontextprotocol.io) server (official `mcp` Python SDK, FastMCP API, pydantic v2).
External agents (Claude Code, other MCP clients) build SO-101 scenes and objects with it. It never imports
Isaac, pxr, lerobot or torch, and it cannot reach a real arm.

## Run

```bash
uv sync --group host --group mcp
PYTHONPATH=src python -m s2r_mcp                      # stdio (default)
PYTHONPATH=src python -m s2r_mcp --transport http --port 8765   # Streamable HTTP at http://127.0.0.1:8765/mcp
```

HTTP binds `127.0.0.1` only; any other `--host` value is refused (exit code 2). The console script `s2r-mcp`
is the same entry point.

Claude Code picks the server up from `.mcp.json` at the repo root (server `s2r`, stdio, `uv run --group mcp
python -m s2r_mcp`, `PYTHONPATH=src`).

## Tools

| Tool | What it does |
|---|---|
| `list_scenes`, `get_scene` | Scenes and one scene in detail (table, arms, cameras, objects, 12 joint names for two arms) |
| `create_scene` | New `empty_table` scene or `scanned_room` from a USD inside the repo |
| `set_table` | Table size, height, position, colour (arms and objects on the tabletop follow a height change) |
| `add_camera`, `move_camera` | Scene cameras: position, look-at target or euler degrees, intrinsics |
| `place_arm`, `remove_arm` | Arm instances: id, type, pose, mount correction, home joints, wrist camera, `mirror_of` |
| `delete_scene` | Delete a scene (`_*` templates and `rpd_meeting_room` are refused) |
| `create_object` | primitive, group, revolve or extrude object (writes `object.toml` and the USD) |
| `import_mesh` | Mesh (obj, stl, ply, glb) from an allowed import folder with scale, units, collision shape |
| `cad_object` | A build123d or CadQuery script run in a sandboxed child process becomes a mesh object (collision shape, material), then the static object checks run (see CAD scripts) |
| `list_objects`, `get_object`, `object_info` | Library listing, definition, measured bbox/volume/mass/COM |
| `update_object`, `delete_object` | Edit (re-validated) or delete an object |
| `place_object` | Add an object to a scene's `[[scene.objects]]` |
| `check_object` | geometry, collision, mass > 0, fits the scene's table, gripper opening, USD file, settle |
| `check_scene` | scene loads, arms placed, placed objects exist and pass, lie on the table, arm workspaces overlap the table, settle |
| `preview_scene` | Render the room camera and every wrist camera in the sim worker: one PNG image content per camera plus a JSON summary (needs a sim worker) |
| `preview_object` | Render one object from N cameras around it (needs a sim worker) |
| `list_tasks`, `get_task` | Tasks (`tasks/*/task.toml`): arm roles, objects, stage graph (order, parallel groups, sync points), checks, expert steps, failure rules |
| `validate_task` | Named results: schema, stage_graph, scene, roles, expert_program, reachability (see Tasks) |
| `dry_run_task` | Job: N success-kind expert episodes, success rate, failed stage and arm histograms, mp4 per episode on the sim backend |
| `start_generation` | Job: dataset generation from a config file or an inline config, backend `fake` or `sim` |
| `job_status`, `list_jobs`, `cancel_job`, `job_logs` | Follow, list, stop and read the log of a job |
| `list_datasets`, `dataset_summary` | Datasets under `outputs/` (or `$S2R_DATASETS`); episodes per kind, failure stages and arms, joints, cameras, audit |

Scene edits go through `core.scenes.writer.write_scene`: the new `scene.toml` is validated with `load_scene` on a
temp copy and only then replaces the file, so an invalid edit never lands. A scene created with `create_scene`
has no arms until `place_arm` is called.

## Resources (read-only)

Besides tools, the server lists read-only MCP resources. Nothing behind them writes a file, starts a job or runs an
audit or settle; each read is one line in the call log (tool name `resource`, input `{"uri": ...}`).

| URI | Content |
|---|---|
| `s2r://scenes`, `s2r://scenes/{name}` | scene list; one scene as JSON `{name, scene_toml, summary}` |
| `s2r://objects`, `s2r://objects/{id}` | library list; one object as JSON `{id, object_toml, info}` |
| `s2r://tasks`, `s2r://tasks/{name}` | task list; the `task.toml` text (`application/toml`) |
| `s2r://datasets`, `s2r://datasets/{name}` | dataset list (each row has its `uri`); one dataset summary with the stored audit status only. `{name}` is the path under the datasets folder with `/` written `%2F` |

## CAD scripts

`cad_object(object_id, script, library="build123d"|"cadquery", units="mm", collision, max_parts, material,
density_kg_m3, mass_kg, color, origin, description, scale, timeout_s=30, memory_mb=4096)`. The script imports only
`build123d`, `cadquery` or `math`, builds a part and calls the provided `export(shape)` once. The mesh is imported
through `core.objects.library.import_mesh_object`, then `check_object` runs; the result holds the object, `checks_ok`,
the checks and the sandbox facts. The libraries are optional: `uv sync --group cad` (build123d). Without them the
tool returns `validation_failed` with message `cad_unavailable: ...` and `details.reason == "unavailable"`. Other
failures use `details.reason`: `rejected` (AST check), `timeout`, `memory`, `script_error` (with the script line),
and `crashed` (`internal_error`).

Sandbox (`src/s2r_mcp/cad/`): the server process never imports a CAD library. The script runs in `python -I
cad/child.py` (no shell, new session killed as a whole on timeout, fresh temp directory as cwd, environment of
HOME/TMPDIR only), under `unshare --net` when available (no network), with rlimits for address space, CPU time, file
size and open files. The script is checked by AST before launch and again in the child (imports other than
build123d/cadquery/math, `open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, dunder names and attributes,
file import/export functions are rejected). At runtime the script gets restricted builtins and an `__import__` that
admits only those three modules. The only output is the fixed export path, read back by the server. This is defence
in depth against careless scripts, not a boundary against a determined attacker: do not expose the server to
untrusted clients.

## Sim worker (settle and preview)

`src/sim/worker.py` is a long-running service in the s2r-sim container. It starts Isaac once (headless, cameras on) and
answers a ZMQ REP socket with msgpack maps (`{"op": ...}` -> `{"ok": true, "result": ...}` or `{"ok": false, "error":
{"code", "message"}}`), one request at a time. Every request builds its own env and closes it; the app stays alive.

```bash
./s2r sim-worker --port 5590                 # = docker exec ... s2r-entrypoint sim_worker --port 5590
export S2R_SIM_WORKER=tcp://127.0.0.1:5590    # host side (the container uses host networking)
```

Ops: `ping`, `dry_run` (task, scene, episodes, seed, video, video_dir, tasks_dir, scenes_root: see Task tools), `settle_object` (an object id or a usd path under `objects/`; drops it on a flat ground, reports rested,
settle time, final pose, penetration, physics mass, collision), `settle_scene`, `preview`, `object_views`, `shutdown`.
The worker warms up (settles two library objects and renders one; skipping the render warm-up made the first scene env with a placed object crash Isaac with a segfault) before it prints `READY`, so the first real settle is not a cold one
(a cold first settle takes 6 to 12 s; warm ones take about 1 s; the first preview of a scene takes 10 to 45 s while
cameras and kernels initialise). A `settle` check passes when the object rests with collision and the physics mass
matches the definition (5 %); failures name the reason: `no_collision`, `zero_thickness`, `fell_through`,
`penetrates_ground`, `did_not_settle`, `mass_mismatch`. Without a worker, `settle` is `skipped: sim worker not
connected` and the preview tools return `sim_unavailable`. `S2R_SCENES_ROOT` and `S2R_OBJECTS_DIR` must point at the same
folders for the worker and the MCP server (the container mounts the repo, so repo defaults already match).

`sim_client.py` is the host side (`ZmqSimClient`: REQ socket, timeouts, the socket is re-created after a timeout because
REQ is in lockstep). It imports only pyzmq and msgpack.

## Jobs

Long work is a job. A tool that starts one (`start_generation`, `dry_run_task`) returns a job id within 2 s; the work
runs in a child process (`python -m s2r_mcp.job_runner <job file>`, own session) and the MCP process never imports sim
code. One JSON file per job in `jobs/` (`$S2R_MCP_JOBS_DIR`): `id` (sortable, `j<UTC time>-<4 hex>`), `kind`
(`generation` | `dry_run`), `params`, `state`, `created_at` / `started_at` / `finished_at`, `pid` / `pgid`, `log_path`
(`jobs/<id>.log`, stdout and stderr of the runner), `result`, `error {code, message}`. Writes are atomic (temp file +
`os.replace`) and read-modify-write cycles hold a lock; a runner never overwrites `cancelled`.

States: `queued` -> `running` -> `succeeded` | `failed` | `cancelled`.

* `job_status` also detects a dead runner: the pid is gone while the job is queued or running -> `failed`, code
  `job_error`. For a generation it adds the run's `meta/generation_progress.json` (counts per kind, attempts, eta, summary).
* `cancel_job` sets `cancelled`, sends SIGTERM to the runner's process group, SIGKILL after 5 s, and for the sim backend
  also stops the container-side process (`docker exec <container> pkill -f <job config path>`; killing a `docker exec`
  client alone leaves the process running in the container). A finished job is left alone (`cancelled: false`).
* `job_logs` returns the last N lines; `list_jobs` filters by state and kind, newest first.
* Job files stay until you delete them. A dry run's sim worker request cannot be interrupted: cancelling stops the runner
  and the result is dropped, but the worker finishes the episode it is in.

## Generation tools

`start_generation(config_path | config, backend, limit_attempts, dst_root)`. An inline config is `{task, scene, quotas
{success, failure, recovery}, master_seed, shard "i/n", dst_root, cameras}` (arm type: the scene's first arm).
The config is validated before anything is queued (`load_generate_config`, scene and task load, the task's arm roles
exist in the scene, the arm type is in the scene); a bad one returns `validation_failed` and no job exists.
`dst_root` must lie under the datasets folder (`outputs/`, or `$S2R_DATASETS`); the dataset is `<dst_root>/<task>`, and an
existing one is resumed by the generation loop (same seed, same manifest). Default `outputs/<task>-<job id>`.

* **fake**: the runner runs `core.generate.loop.run_generation` on the kinematic `FakeEnv` / `MultiArmFakeEnv` with
  `LiteDatasetWriter`. No physics, no pixels (cameras are declared as features only), but the same expert, labels,
  fingerprints, manifest, sidecars and progress file as a sim run. Seconds per episode.
* **sim**: `docker exec -w /workspace/s2r [-e S2R_SCENE_DIR=..] <container> /usr/local/bin/s2r-entrypoint scripted_generate
  --config_path <config> [--limit_attempts N]`. The container is `$S2R_SIM_CONTAINER` (default `s2r-sim`), the docker binary
  `$S2R_DOCKER`. It sees the repository only (`/workspace/s2r`), so the datasets folder, scenes folder and
  `$S2R_TASKS_DIR` must be under the repo; paths are mapped and anything outside is refused with `validation_failed`. A
  stopped container fails the job with `sim_unavailable`. Output goes to the job log.

`dataset_summary(root)` reports episodes per kind, failure stages and failing arms (from the sidecars), the joint names and
camera names of the dataset, and the audit: it reuses a current passing `meta/audit_report.json` and otherwise runs
`audit_dataset` on the CPU and writes the report. `list_datasets` lists every dataset under the datasets folder.

## Task tools

`validate_task(task, scene=None, samples=50)` returns named results (`passed` | `failed` | `skipped`, with a reason):

| Check | Fails when |
|---|---|
| `schema` | `task.toml` does not load (unknown or missing keys, bad regions, no variants, ...) |
| `stage_graph` | cycle, unknown stage in `after`, unknown arm role, a stage without a check |
| `scene` | no scene (given, or the scene with the fewest arms that has the arms the task needs) |
| `roles` | an arm of `[task.arm_roles]` or of the stage graph is not an arm of the scene |
| `expert_program` | the expert steps do not parse for the scene's arms (the message names unknown skills) |
| `reachability` | fewer than 90 % of `samples` sampled starts are reachable: each object that must be reachable (`start.reachable`, default the target, plus every placement with `arm = ...`) is IK-checked with its arm's `KinematicChain.for_arm_instance`, tool pointing down 6 cm above the object. Reports `reachable_fraction` and `failing_objects` |

A failing check skips the checks that depend on it. `dry_run_task(task, scene, episodes=5, backend, seed=0)` refuses a task
that cannot load or whose arm roles the scene lacks (no job), otherwise queues a job. Result (both backends): `task`,
`scene`, `backend`, `episodes`, `successes`, `success_rate`, `stages`, `outcomes` (one per episode: `success`, `status`,
`reason`, `failure_mode`, `furthest_stage`, `failure_stage`, `failure_arm`, `failed_stage`, `frames`, `video`),
`failed_stage_histogram`, `failed_arm_histogram`, `videos`, `wall_time_s`.

* **fake**: success-kind episodes on the kinematic env, no noise or perturbation, no videos.
* **sim**: one `dry_run` request to the sim worker over ZMQ (`S2R_SIM_WORKER`); the worker builds the task's generate env in
  its loaded app, runs the expert like scripted generation, renders the room camera and writes one mp4 per episode
  (H.264, at most 300 frames) under `<job folder>/videos/` (inside the repo; `outputs/dry_runs/<id>/` otherwise).
  Isaac is never started per call. No worker: the job fails with `sim_unavailable`.

## Protected scenes

A scene whose `[scene]` table has `protected = true` (the measured `rpd_meeting_room`) is read-only: the scene writer
refuses to write or delete it and the edit tools return `validation_failed` with the reason.

## Errors

A failing call returns `isError = true` with structured content `{"error": {"code", "message", "details"}}`, never
a stack trace. Codes: `schema_error` (input does not match the schema; `details.errors` lists each field path),
`not_found`, `already_exists`, `validation_failed` (the core validators rejected it), `check_failed`,
`sim_unavailable`, `job_error`, `internal_error`.

## Call log

Every call (success or error, including unknown tools and schema errors) appends one JSON line to
`logs/mcp_calls.jsonl` (`$S2R_MCP_LOG_DIR` overrides the folder): `time`, `tool`, `inputs`, `ok`, `result`
(a short summary), `error` (`code`, `message`), `duration_ms`. Logging lives in `S2RServer.call_tool`, the only
path to a tool, so no tool can skip it.

## Environment

| Variable | Meaning |
|---|---|
| `S2R_SCENES_ROOT` | scenes folder (default: repo `scenes/`) |
| `S2R_OBJECTS_DIR` | objects folder (default: repo `objects/`) |
| `S2R_MCP_LOG_DIR` | call log folder (default: repo `logs/`) |
| `S2R_MCP_IMPORT_DIRS` | folders `import_mesh` may read, `os.pathsep` separated (default: repo `imports/`) |
| `S2R_SIM_WORKER` | sim worker endpoint, e.g. `tcp://127.0.0.1:5590` |
| `S2R_MCP_JOBS_DIR` | job files and logs folder (default: repo `jobs/`) |
| `S2R_DATASETS` | datasets folder generation may write to and the dataset tools may read (default: repo `outputs/`) |
| `S2R_TASKS_DIR` | tasks folder (default: repo `tasks/`); forwarded to the container for the sim backend |
| `S2R_SIM_CONTAINER`, `S2R_DOCKER` | container name (default `s2r-sim`) and docker binary (default `docker`) for the sim backend |
| `S2R_SIM_GENERATE_CMD` | the generation program after the entrypoint (default `scripted_generate`; `python -m sim.generate.scripted_generate` for an image that lacks the console scripts) |

## Safety (M-8)

No tool touches teleop, recording, rollout, calibration of hardware, serial or motor code, and no `sim.*` module
is imported at all. `tests/mcp/test_mcp_import_graph.py` walks the transitive in-repo import graph of every module
under `src/s2r_mcp` and fails if it reaches `sim.*`, `core.scripts.real_rollout`,
`core.calibration.calibrate_arm`, `core.calibration.check_calibration`, `core.policy_client`, `serial`,
`lerobot`, `feetech`, `dynamixel` or `scservo`; it also imports the server in a subprocess and checks `sys.modules`.

Job tools, too, never touch real hardware: the runner modules (`job_runner`, `fake_runs`, `container`, `jobs`) are part of the
import-graph test. The sim backend reaches the container only through `docker exec` of the existing generation script, and
dry runs only through the worker's ZMQ socket.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/mcp -q -p no:cacheprovider
```
