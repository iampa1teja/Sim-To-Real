# v5 rewrite: lead prompt

This is the working spec for the v5 rewrite of `iampa1teja/Sim-To-Real`. Opus leads (plans, decides,
reviews, verifies); Sonnet `builder` and Haiku `scout` subagents do the bulk of the work; Pavan reviews.

## Decisions recorded at the start (Nov 30)

- **Base:** `v5` is cut from the local `v4-stack-modes` tip (`0518451`), which contains all of
  `origin/v4` plus four commits not yet on the remote: mixed-mode cube stacking (`stack_cubes`),
  audited dataset splits, and resumable DR replay. Pavan chose this over a bare `origin/v4`.
- **Section 4 extras:** all six approved (revolve/extrude shapes, material library, gripper-fit check,
  object-info tool, multi-view render, P1 CAD script runner).

## 0. Team and cost rules

Agent files live in `.claude/agents/` (`scout` = haiku, read-only lookups and test runs; `builder` =
sonnet, scoped implementation, tests first).

- **Haiku `scout`**: lookups, reading branch diffs, locating call sites, running pytest and reporting.
  One question per scout; start a fresh one for the next question; keep each under about 100k tokens.
- **Sonnet `builder`**: every well-scoped coding or writing task. Each brief names the requirement ID,
  the exact files it may touch, the tests to write first, and the command that proves it is done.
- **Opus (lead)**: architecture, schema design (scene/task/object TOML), the two-arm expert and guard
  design, reviewing every builder diff, and final verification. Do a task yourself only when writing
  its brief would take longer than doing it.
- Run builders in parallel only when their files don't overlap. Scouts may run in parallel freely.
- Run long commands in the background and wait to be notified; never poll in a loop.
- Re-run the gate commands yourself before every commit. A builder's report is not proof.

## 1. Ground rules (from Pavan's SRS, Nov 29)

1. Write or extend CPU tests first, then code. Keep every existing test green.
2. Keep simulator-free logic (`src/core`, `src/s2r_mcp`) separate from Isaac Lab code (`src/sim`).
3. Arms, scenes, objects and tasks are data. Never hard-code an arm count, joint count or camera name.
4. Nothing new may command the real arms.
5. No front end. No lab task definitions (Pavan writes those). A two-arm *test fixture* is fine.
6. No in-app agent: no local LLM, no planner or builder loop. External agents call the MCP tools.
7. No API keys or secrets in the repo.
8. **No git merges.** Bring code from other branches in by reading their diffs and rewriting it:
   - the async policy worker from `origin/feat/async-policy-worker`;
   - the transport benchmark from `origin/bench/zmq-vs-lerobot07`.
   Both sit on an older base; never merge or cherry-pick them wholesale.
9. If anything about structure is unclear or not covered here, stop and ask Pavan.

## 2. Decisions already made (do not reopen)

- **Layout:** keep v4's layout (`arms/ scenes/ tasks/ policies/ configs/` at the root; `src/cli`,
  `src/core`, `src/sim`) and add the folders below. Do not port the v3 restructure.
- **Tasks:** keep v4's declarative `task.toml`. Simple tasks become `task.toml` only (plus assets).
  Delete the boilerplate `__init__.py` and `env_cfg.py` from the simple tasks and the test fixtures;
  the generic loader builds them. Move their three real tweaks into `task.toml`:
  - `stack_two_cubes`: cube colours;
  - `stack_bowls`: solver `njmax = 768` under `[task.physics]`;
  - `prim_touch_object`: an extra fixed-jaw contact sensor.
  `pick_place_cube` keeps its Python, because it holds the fixed benchmark.
- **Joint names:** one-arm scenes keep unprefixed names, so existing tasks, datasets and eval sets
  don't change. Two-arm scenes use `left_*` / `right_*`. Arm ids are `left` and `right`.
- **Scene config:** `scenes/<scene>/scene.toml` becomes the only source (R-4). The values in
  `real_setup.json` move into it, and an old one-robot scene still loads as one arm.
- **Second arm:** mirrored pose until it is measured.
- **Cameras:** one room camera plus one wrist camera per arm.
- **Objects:** new library `objects/<id>/{object.toml, mesh/, usd/}`, referenced by id.
- **No text-to-3D.** Primitives, groups of primitives, mesh import, plus the approved section 4 extras.
- **MCP server:** package `src/s2r_mcp/` (never `mcp`, the SDK's name). Official `mcp` Python SDK
  (FastMCP) with pydantic v2. Transports stdio and Streamable HTTP (HTTP binds 127.0.0.1 only). Runs on
  the host in its own uv dependency group and never imports Isaac.
- **Sim work for the MCP server:** a long-running `src/sim/worker.py` in the s2r-sim container keeps
  Isaac loaded and serves settle, preview and dry-run requests over ZMQ + msgpack. Never start Isaac
  per call.
- **Jobs:** long work runs as a job. Start returns an id within 2 s. One JSON file per job under
  `jobs/`, states queued → running → succeeded | failed | cancelled. Cancel kills the process. No DB.
- **Call log:** one JSONL line per tool call in `logs/mcp_calls.jsonl`: time, tool, inputs, result or error.
- **Backend:** `backend/README.md` only, no code.
- **Cleanup:** delete `docs/`, `src/s2r.egg-info/`, `tests/test_code_explorer_*` and the seven one-off
  grasp investigation scripts in `tests/sim/`; move `check_workspace.py`, `check_teleop_runtime.py` and
  `check_contact_mount.py` to `tools/sim_checks/`; replace the tracked `.env` with `.env.example` and
  ignore `.env`.
- **Tests:** regroup by topic: `tests/core/{arms,scenes,objects,tasks,expert,generate,datasets}`,
  `tests/policy_client`, `tests/mcp`, `tests/sim`. Rename `tests/v4_support` → `tests/support`,
  `_fakes.py` → `fakes.py`, fixtures by kind. Renames only, so the count still matches. Basenames unique.
- **Untouched:** `gui/` and `sim/recording/web_gui.py`.

## 3. Target additions and changes

```
backend/README.md                       reserved, no code
objects/{README.md, _template/object.toml}
scenes/_template/scene.toml, scenes/two_arm_table/scene.toml
configs/generate/two_arm_smoke.yaml
tools/transport_bench/                  standalone, nothing imports it (P1)
tools/sim_checks/                       3 manual Isaac checks moved from tests/sim
src/core/scenes/{config,loader,joint_names}.py      replaces core/scenes.py
src/core/objects/{spec,library,shapes,mesh,checks,usd_writer,materials}.py
src/core/tasks/stage_graph.py           parallel stages, sync points, per-arm latching
src/core/expert/guard.py                InterArmGuard: min distance, shared-zone lock
src/core/generate/progress.py           progress file during a run
src/core/policy_client/async_worker.py  rewritten in; remote_policy async by default
src/sim/worker.py                       long-running Isaac service
src/sim/envs/scene_env_cfg.py           was rpd_meeting_room_env_cfg.py; any scene from scene.toml
src/s2r_mcp/{__main__,server,schemas,errors,call_log,jobs,sim_client,resources}.py, README.md
src/s2r_mcp/tools/{scenes,objects,checks,preview,tasks,datasets}.py
src/s2r_mcp/cad/                        sandboxed CAD script runner (P1, approved)
tests/mcp/                              schemas, tools, jobs, call log, import graph
```

Changed in place (two-arm support): `core/arms/kinematics.py` (base pose per arm instance);
`core/arms/{joint_limits,joint_calibration}.py` and `core/utils/recording_alignment.py` (arm passed in,
not loaded at import); `core/tasks/{base,generic,loader,sampling}.py`;
`core/expert/{program,skills,machine,motion}.py` (handover skill, one IK solver per arm);
`core/generate/{labels,loop,fake_env}.py`; `core/datasets/{frames,task_meta,audit}.py`;
`sim/envs/{__init__,base_env_cfg,generic_task_cfg}.py`, `sim/envs/mdp/{obs,resets,objects}.py`;
`sim/scene/{arm,real_setup,gripper_collisions}.py`;
`sim/generate/{scripted_generate,isaac_gen_env,object_spawner}.py`;
`sim/recording/lerobot_recorder.py`, `sim/eval/lerobot_eval.py`; `core/scripts/list_envs.py`,
`cli/main.py`; `pyproject.toml`, `compose.yaml`, `.gitignore`, `README.md`.

## 3a. Lead design notes (binding for builders)

**Frames.** Every pose crossing an interface stays in one frame, the *scene frame* = the base-link frame
of the first arm in `[[scene.arms]]`. A one-arm scene is therefore exactly v4. Each further arm has a
base pose in that frame (computed from the world poses in scene.toml); its IK solver transforms targets
into its own base frame. `table_z_m` of the first arm is the task table height.

**Names.** One arm: id `main`, prefix `""`, entities as in v4 (`robot`, `camera_wrist_cam`,
`contact_grasp`, action term `joint_positions`, obs terms `joint_pos`, `ee_frame_state`). N > 1 arms:
prefix `<id>_` on every per-arm name: entities `<id>_robot`, `camera_<id>_wrist_cam`,
`<id>_contact_grasp`, action term `<id>_joint_positions`, obs `<id>_joint_pos`, `<id>_ee_frame_state`;
joint vector `q` = arms in scene order, each in its arm.toml order, names `<id>_<usd name>`; dataset
names `<id>_<lerobot name>`. Room camera entity `camera_<key>` from `[scene.cameras.<key>]`, or the
key's `entity` value (rpd_meeting_room keeps `realsense_rgb`). Action = concatenation of the per-arm
terms in scene order (two SO-101 → 12).

**Holding.** Contact sensors on every arm's jaws. Signals are per arm: `holding@<arm id>` (and
`grasped@<arm id>`); the one-arm scene also keeps the unsuffixed v4 signal names. The `held` predicate
takes optional `arm = "<role or id>"`; without it, it means "held by any arm".

**Task schema (two-arm additions, all optional; a task without them is a one-arm v4 task).**
```toml
[task.arm_roles]                 # role -> default arm id; tasks refer to roles as "@role"
giver = "left"
receiver = "right"

[task.start.place.cube]          # existing table; new key: sample inside this arm's workspace
arm = "@giver"

[task.stage_graph.reach]         # replaces [task.stages].order when present
arm = "@giver"
after = []
[task.stage_graph.grasp]
arm = "@giver"
after = ["reach"]
[task.stage_graph.receiver_ready]
arm = "@receiver"
after = []                       # runs in parallel with reach/grasp
[task.stage_graph.handover]
arm = "@receiver"
after = ["grasp", "receiver_ready"]   # >1 prerequisite on different arms = a sync point
```
Stage checks keep using `[task.checks.<stage>]`. `core/tasks/stage_graph.py` validates the DAG (known
stages, no cycles, arms resolvable), gives a topological order (v4 `[task.stages].order` is the
special case of a chain on one arm), latches per arm, and reports the furthest stage per arm. Failure
labels name the arm and stage (`failure_arm`, `failure_stage`).

**Expert.** `[task.expert] steps` entries gain `arm = "@role"` (default: first arm). Steps for
different arms whose stages are parallel run concurrently; a step waits until all `after` stages of
its stage are satisfied (sync). One `KinematicChain` + IK per arm, each with its base pose. New skills
`hold` (keep the gripper closed at a pose) and `handover` (giver moves to a meeting pose, receiver
grasps, giver releases on the receiver's grasp, giver retreats). `core/expert/guard.py`
`InterArmGuard(min_distance_m, shared_zones)`: before a step, checks the predicted TCP/link-sphere
distance between arms; holds the lower-priority arm when below `min_distance_m`, and lets only one
arm inside a shared zone (an axis-aligned box in the scene frame) at a time; first-come lock,
released when the arm leaves. Config `[task.expert.guard]` or scene default.

## 4. Extras (all approved Nov 30)

1. Revolve and extrude object shapes (bowls, cups, trays) in `core/objects/shapes.py`, via trimesh.
2. A material library (density, friction): mass = volume × density.
3. A gripper-fit check: object width vs the jaw opening declared in `arm.toml`.
4. An object-info tool: bounding box, volume, watertight, mass, centre of mass, collision part count.
5. A multi-view object render in the preview tool.
6. (P1) A sandboxed build123d/CadQuery script runner under `src/s2r_mcp/cad/`.

## 5. Requirements and acceptance (P0 = must, P1 = if time allows)

**Rewrite (FR-R)**

| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| R-1 | P0 | v5 branch from v4 | CPU tests pass with the same count as v4 |
| R-2 | P0 | Async policy worker rewritten in and made the default client | its tests pass; eval uses it unless sync is asked for |
| R-3 | P1 | Transport benchmark as a standalone tool | runs on its own; no platform code depends on it |
| R-4 | P0 | scene.toml is the single source for a scene | a hard-coded scene value removed from code still loads from config |
| R-5 | P0 | A scene declares a list of arm instances: id, arm type, base pose, mount correction, home joints, table height | old scene gives 1 arm; new fixture gives 2 with unique joint names |
| R-6 | P0 | One articulation and one wrist camera per arm, plus the room camera; action = all arms' joints in order; observations per arm | sim smoke: 2 arms, 3 cameras, action 12; one-arm scene gives 6 |
| R-7 | P0 | Contact sensors on every arm's jaws; the held check says which arm holds | an object held by the right arm sets only the right-arm signal |
| R-8 | P0 | Per-arm resets and object placement inside the assigned arm's workspace | both arms at home; 1,000 sampled starts all reachable by their arm |
| R-9 | P0 | Task schema: arm roles, stage-to-arm mapping, parallel stages, sync points | all tasks load; two-arm fixtures load and stage tracking works |
| R-10 | P0 | Expert: one IK solver per arm, hold and handover skills, inter-arm avoidance (min distance, one arm at a time in a shared zone) | fixture handover reaches success; 0 arm-to-arm contacts in a sim smoke |
| R-11 | P0 | 12-joint state/action named left_\*/right_\*, 3 video streams, failure labels naming arm and stage | generated dataset passes the existing audit with 12 joints and 3 videos |
| R-12 | P0 | Generation works with two arms and writes readable progress | generation tests pass on the two-arm fixture; progress updates during a run |
| R-13 | P1 | GR00T client/server split actions by joint name | unit test with a fake model for 6 and 12 joints |
| R-14 | P0 | README describes the two-arm model and the commands that exist | every command in it runs --help |

**MCP server (FR-M)**

| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| M-1 | P0 | stdio + HTTP; strict input and output schemas, structured errors, logged calls | Claude Code lists the tools; wrong input returns a schema error, not a stack trace |
| M-2 | P0 | Scene tools: list, get, create (scanned room or empty table), set table size/height, add/move cameras, place each arm | an agent builds a two-arm table scene using only these tools |
| M-3 | P0 | Object tools: create from primitives or groups; import a mesh with scale and collision shape; list, get, update, delete; place in a scene | an agent models a bowl, a cube and a tray; each loads in sim with collision and mass |
| M-4 | P0 | Checks before use: valid geometry/collision, mass > 0, fits on table, short physics settle | bad objects fail with a named reason; good ones pass in under 10 s |
| M-5 | P0 | Preview: render the room and wrist cameras, return the images | the agent gets 3 images of the built scene |
| M-6 | P0 | Task tools: list, get, validate (schema, roles, stage graph, reachability), dry run as a job | a broken fixture fails validation clearly; a good task's dry run reports results |
| M-7 | P0 | Dataset tools: start generation (job id), status, list, cancel, logs, summary | start returns within 2 s; status goes queued → running → succeeded; cancel stops the run |
| M-8 | P0 | No tool can command the real arms | an import-graph test proves `s2r_mcp` never reaches teleop, rollout or serial/motor code |
| M-9 | P1 | Read-only resources for scenes, objects, tasks, datasets | an MCP client lists and reads them |

**Backend:** B-1 (P0): `backend/README.md` only.

**Non-functional:** all new logic has CPU tests with fakes, sim tests marked separately; same config
and seed give the same plan; adding an arm, scene, object or task needs config only; everything
generated or edited is validated before any sim run; every MCP call is logged; no secrets; each new
part has a short README.

## 6. Build order and gates

0. Baseline: branch, record pass/skip counts in `tests/V5_BASELINE.md`, ask section 4.
1. Cleanup and renames; task boilerplate removal; R-1.
2. Async worker (R-2); benchmark (R-3, P1).
3. Scene config and arm instances (R-4, R-5).
4. Two-arm sim env, contacts, resets (R-6 to R-8).
5. Task schema and two-arm expert (R-9, R-10).
6. Recording and generation with two arms (R-11, R-12).
7. MCP core: scene and object tools, checks, preview, sim worker, no-real-arm test (M-1 to M-5, M-8).
8. MCP task and dataset tools, jobs (M-6, M-7).
9. Backend README, P1 items, final README (B-1, R-13, M-9, R-14).

Gate after every step (run it yourself):
- `PYTHONPATH=src uv run --group host python -m pytest tests -q -m "not sim"` passes, with no fewer
  passing tests than the baseline except deliberate deletions listed in `tests/V5_BASELINE.md`.
- New tests for the step's requirement IDs exist and pass.
- `python -m compileall -q src` passes; `rg` finds no stale names from moved or deleted modules.
- Steps 4–8: run marked sim tests in s2r-sim if available; otherwise list which were not run.

On a passing gate: commit "v5 step N: <what>" (body: requirement IDs and evidence), push to `origin v5`,
continue. Stop only for a structure question or a real blocker. Finish with a table of every
requirement ID: passed, not run (why), or skipped P1, with evidence.
