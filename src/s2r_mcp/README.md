# s2r_mcp: MCP server for scenes, objects and checks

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
| `list_objects`, `get_object`, `object_info` | Library listing, definition, measured bbox/volume/mass/COM |
| `update_object`, `delete_object` | Edit (re-validated) or delete an object |
| `place_object` | Add an object to a scene's `[[scene.objects]]` |
| `check_object` | geometry, collision, mass > 0, fits the scene's table, gripper opening, USD file, settle |
| `check_scene` | scene loads, arms placed, placed objects exist and pass, lie on the table, arm workspaces overlap the table, settle |
| `preview_scene` | Render the room camera and every wrist camera in the sim worker: one PNG image content per camera plus a JSON summary (needs a sim worker) |
| `preview_object` | Render one object from N cameras around it (needs a sim worker) |

Scene edits go through `core.scenes.writer.write_scene`: the new `scene.toml` is validated with `load_scene` on a
temp copy and only then replaces the file, so an invalid edit never lands. A scene created with `create_scene`
has no arms until `place_arm` is called.

## Sim worker (settle and preview)

`src/sim/worker.py` is a long-running service in the s2r-sim container. It starts Isaac once (headless, cameras on) and
answers a ZMQ REP socket with msgpack maps (`{"op": ...}` -> `{"ok": true, "result": ...}` or `{"ok": false, "error":
{"code", "message"}}`), one request at a time. Every request builds its own env and closes it; the app stays alive.

```bash
./s2r sim-worker --port 5590                 # = docker exec ... s2r-entrypoint sim_worker --port 5590
export S2R_SIM_WORKER=tcp://127.0.0.1:5590    # host side (the container uses host networking)
```

Ops: `ping`, `settle_object` (an object id or a usd path under `objects/`; drops it on a flat ground, reports rested,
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

## Safety (M-8)

No tool touches teleop, recording, rollout, calibration of hardware, serial or motor code, and no `sim.*` module
is imported at all. `tests/mcp/test_mcp_import_graph.py` walks the transitive in-repo import graph of every module
under `src/s2r_mcp` and fails if it reaches `sim.*`, `core.scripts.real_rollout`,
`core.calibration.calibrate_arm`, `core.calibration.check_calibration`, `core.policy_client`, `serial`,
`lerobot`, `feetech`, `dynamixel` or `scservo`; it also imports the server in a subprocess and checks `sys.modules`.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/mcp -q -p no:cacheprovider
```
