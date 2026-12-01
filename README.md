# sim-to-real (s2r)

An SO-101 sim-to-real platform. Isaac Lab 3.0 (Newton / MJWarp) simulates one or two arms, LeRobot v0.6.1 handles
teleop and datasets, and policy servers (GR00T N1.7, MolmoAct2) plug in under `policies/`. The main work is scripted
dataset generation (success, failure and recovery episodes) and an MCP server that builds scenes, objects and tasks.
Specs: `V5_PROMPT.md` (current), `CLAUDE.md` (conventions). Old code is on branch `v1`.

## Layout

```
arms/<arm>/        arm.toml (links, joints, actuators, LeRobot names, kinematics, gripper, workspace), usd/
scenes/<scene>/    scene.toml: table or scanned room, [[scene.arms]], cameras, lighting
objects/<id>/      object.toml + generated usd/ (see objects/README.md)
tasks/<task>/      task.toml: stages, checks, failures, expert steps, variants
policies/<name>/   policy.toml, client.py, server.py, train/  (policies/README.md)
configs/           teleop, eval, generate (run configs), train
backend/           reserved for a shared backend; README only
tools/             sim_checks (owner-run), transport_bench, bench_transport
docker/, compose*.yaml   s2r-sim, s2r-serve, s2r-train images and containers
src/cli/           the ./s2r launcher (plans docker commands)
src/core/          no Isaac: arms, scenes, objects, tasks, expert, generate, datasets, calibration, policy_client
src/sim/           Isaac only: envs, scene, teleop, recording, generate, eval, worker
src/s2r_mcp/       MCP server (src/s2r_mcp/README.md)
tests/             CPU tests; tests/V5_BASELINE.md has the counts
```

## Data model

- **Arm** (`arms/<arm>/arm.toml`): joints, limits, LeRobot names, `[arm.workspace]`, `[arm.gripper]` (jaw opening).
- **Scene** (`scenes/<scene>/scene.toml`): the only source for a scene. `[[scene.arms]]` lists arm instances (id, type,
  base pose, mount correction, home joints, wrist camera, `mirror_of`). `[scene.cameras.<key>]` is the room camera.
  `[[scene.objects]]` places library objects.
- **Object** (`objects/<id>/object.toml`): primitive, group, revolve, extrude or mesh, with a material (mass = volume
  x density).
- **Task** (`tasks/<task>/task.toml`): `[task.stages]`/`[task.checks]`/`[task.failures]`, `[task.expert] steps`,
  `[task.variants]`. Two-arm additions, all optional: `[task.arm_roles]` (role -> arm id, used as `"@role"`),
  `[task.stage_graph.<stage>]` with `arm` and `after` (parallel stages, sync points), `[task.points]` (named
  `[x, y, z]` in the scene frame, used as `"@points.<name>"`), `[task.expert.guard]`.

Select with `S2R_ARM`, `S2R_SCENE`, `S2R_TASK` or `--arm/--scene/--task`.

## Two-arm model

- **Frame:** the scene frame is the base-link frame of the first arm in `[[scene.arms]]`. A one-arm scene is v4.
- **Names:** one arm is `main` with no prefix (`robot`, `joint_positions`, `joint_pos`). With N arms every per-arm
  name gets `<id>_` (`left_robot`, `camera_left_wrist_cam`, `left_joint_positions`; dataset joints `left_<name>`).
- **Action:** the per-arm terms concatenated in scene order (two SO-101 give 12 values; one gives 6).
- **Cameras:** one room camera plus one wrist camera per arm.
- **Holding:** contact sensors on each arm's jaws give `holding@<arm id>` and `grasped@<arm id>`. The `held`
  predicate takes `arm = "<role or id>"`; without it, any arm.
- **Inter-arm guard** (`core/expert/guard.py`): holds the lower-priority arm when two arms come closer than
  `min_distance_m`, and lets one arm at a time into a shared zone.
- **Mirror rule:** `mirror_of = "<id>"` mirrors an arm across the table's x-z plane: y flips, `yaw' = -yaw - 2 *
  forward_bearing`. Other keys are copied; explicit keys win.
- **Two-arm handover:** the fixture `fx2_handover` hands a light 20 cm bar from the left arm to the right arm, each arm gripping one end from above (`object_offset_m`, hands 16 cm apart). Arm-to-arm contact is measured in physics: each arm has a `<id>_contact_arms` sensor filtered to the other arm's bodies (sidecar `arm_contacts`; the guard's sphere model is kept as `arm_overlap_frames`). In Isaac, `tests/sim/check_two_arm_generate.py --config configs/generate/two_arm_acceptance.yaml` (10/2/2 quotas) accepted 10 of 11 success-kind attempts with 0 arm-to-arm contact frames; `tests/sim/check_arm_contact_sensor.py` is the positive control. A 2 cm cube cannot be shared by two top-down jaw pairs.

## Runtimes

- **Host** (CPU, no Isaac): `uv sync --group host --group mcp`. Tests and the MCP server run here.
- **`s2r-sim` container** (Isaac, Python 3.11): `compose.yaml`; add `compose.hardware.yaml` for the real leader,
  follower and cameras. Anything importing `isaaclab`, `lerobot`, `warp` runs here.
- **Sim worker:** a long-running process in the container that the MCP server asks for settle checks and previews
  (`./s2r sim-worker --port 5590`, then `S2R_SIM_WORKER=tcp://127.0.0.1:5590` on the host).
  Memory: the worker and a sim-backend generation are two Isaac processes; together they peak above 12 GB, so a
  container created with a 12 GB memory limit OOM-kills the generation (the job then fails with exit code 137).
  The `compose.yaml` container has no memory limit.
- **Policy images** `s2r-serve` and `s2r-train`: one uv venv per policy; run on the host or a remote GPU.

## Commands

`./s2r <command> [args]` is `PYTHONPATH=src python3 -m cli`. Sim commands become
`docker exec ... s2r-sim s2r-entrypoint <console_script> <args>`; put `--dry-run` first to print only that command.

```
./s2r envs
./s2r record --config_path configs/teleop/sim_only.yaml
./s2r spawn --object blue_cube
./s2r eval --config_path configs/eval/pick_place.yaml
./s2r rollout --help
./s2r eval-set --help
./s2r dr-replay --help
./s2r calibration-replay --help
./s2r calibration-report --help
./s2r calibrate --help
./s2r calibration-check --help
./s2r calibration-stats --help
./s2r arm-kinematics --help
./s2r sim-worker --port 5590
```

Generation, audit, split, merge (the audit must pass and be current before merge, split or upload):

```
./s2r generate-plan --config_path configs/generate/smoke.yaml
./s2r generate --config_path configs/generate/smoke.yaml
./s2r generate --config_path configs/generate/two_arm_smoke.yaml
./s2r dataset-audit --help
./s2r dataset-merge --help
./s2r dataset-split --help
./s2r dataset-upload --help
```

Policies, images and remote GPUs (`--host user@box --remote-root /abs/path`):

```
./s2r build sim
./s2r pull all
./s2r policies
./s2r serve --policy groot_n17 --checkpoint <dir> --models-dir <root>
./s2r prepare --policy groot_n17 --dataset <dir> --output <dir>
./s2r train --policy groot_n17 --dataset <dir> --output <dir>
./s2r verify --policy groot_n17 --dataset <dir> --output <dir>
./s2r tunnel --host user@box --port 5555
./s2r sync --host user@box --remote-root /abs/path
```

Console scripts (`[project.scripts]`): `s2r`, `lerobot_agent`, `spawn`, `list_envs`, `lerobot_eval`,
`make_eval_set`, `summarize_eval_sweep`, `compare_eval_results`, `dr_replay`, `calibration_replay`,
`scripted_generate`, `plan_generation`, `extract_kinematics`, `sim_worker`, `audit_dataset`, `merge_shards`,
`split_dataset`, `upload_dataset`, `real_rollout`, `calibration_report`, `check_calibration`, `calibration_stats`,
`calibrate_arm`, `s2r-mcp`, `new_policy`. Host-side ones:

```
summarize_eval_sweep --help
compare_eval_results --help
new_policy --help
audit_dataset --help
plan_generation --help
```

Inside the container (the `./s2r` commands above call these):

```
scripted_generate --help
dr_replay --help
lerobot_eval --help
sim_worker --help
```

MCP server (scenes, objects, tasks, checks, jobs, datasets; no Isaac in the process; `.mcp.json` registers it as
`s2r` for Claude Code):

```
PYTHONPATH=src python -m s2r_mcp --help
PYTHONPATH=src python -m s2r_mcp --transport http --port 8765
```

See `src/s2r_mcp/README.md` for the tools. Owner-run Isaac checks are in `tools/sim_checks/README.md`.

## Tests

CPU tests run on the host. This machine's P-cores are faulty, so pin to the E-cores:

```
PYTHONPATH=src taskset -c 16-31 .venv/bin/python -m pytest tests/core tests/sim tests/mcp tests/policy_client tests/policies tests/test_readme_commands.py -q -p no:cacheprovider
```

`tests/test_readme_commands.py` runs `--help` for every command above; scripts that import Isaac or LeRobot run in
the sim container and are skipped when it is not up. Baseline counts and hardware notes: `tests/V5_BASELINE.md`.

## Recording and evaluation

`lerobot_agent` drives the sim (and with `follower.enabled` the real follower) from the leader arm. Newton builds
its model once, so spawnable task objects are declared up front and parked off the table. `lerobot_eval` reads a
`configs/eval` YAML; keep the same eval set and its hash across checkpoints you compare. `compare_eval_results`
runs paired McNemar tests on the results JSONs.
