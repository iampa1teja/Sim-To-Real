# v5 test baseline

Recorded Nov 30 on branch `v5` at `0518451` (the `v4-stack-modes` tip, which contains `origin/v4`).

Command (host `uv` venv, Python 3.13, `host` dependency group):

```bash
PYTHONPATH=src uv run --group host python -m pytest tests -q -m "not sim" \
  --ignore=tests/test_code_explorer_indexer.py --ignore=tests/test_code_explorer_server.py
```

Result: **1043 passed, 10 skipped, 21557 subtests passed** (about 3.3 min).

| Folder | Collected |
|---|---|
| `tests/core` | 955 |
| `tests/sim` | 98 |
| `tests/policy_client` | 0 (the three files are empty) |

Without the two `--ignore` flags, collection stops with 2 errors: `tests/test_code_explorer_*.py` load
`tools/code_explorer/`, which is gitignored and absent. Those two files are deleted in step 1.

## Deliberate deletions

| Step | Removed | Tests lost | Reason |
|---|---|---|---|
| 1 | `tests/test_code_explorer_indexer.py`, `tests/test_code_explorer_server.py` | 0 passing (they never collected) | Test a gitignored tool that is not in the repo; deletion required by V5_PROMPT.md §2. |
| 1 | (renames only) `tests/core/test_v4_wpN_<x>.py` → `tests/core/<topic>/test_<x>.py`, `tests/sim/test_v4_wpN_*` → topic names, `tests/v4_support` → `tests/support`, fixtures regrouped by kind | 0 | Topic layout; collected count unchanged (1069 in tests/core + tests/sim before and after). |

## Counts after each step

| Step | Command (as above, without the --ignore flags) | Result |
|---|---|---|
| 1+2 | `PYTHONPATH=src uv run --group host python -m pytest tests -q -m "not sim"` | 1097 passed, 10 skipped (= 1043 + 16 task-loader tests + 38 async worker tests) |
| 3 | same | 1218 passed, 10 skipped |
| 4 + 5A | gate pinned to E-cores (below) | 1304 passed, 10 skipped, 0 failed |
| 6 | same | 1427 passed (without tests/mcp), 10 skipped, 0 failed |
| 8 | same | 1578 passed, 10 skipped, 0 failed |
| 9 | same, plus tests/policies and tests/test_readme_commands.py | 1610 passed, 10 skipped, 0 failed |
| 10 (R-10 sim) | same | 1615 passed, 10 skipped, 0 failed |
| final | same | 1617 passed, 10 skipped, 0 failed |

## Host hardware note (Nov 30)

This host's CPU (i9-14900K, microcode 0x133) randomly crashes Python processes on its P-cores:
segfaults inside pure-Python numpy (`np.cross`/`moveaxis`, `np.eye`), `SystemError: error return
without exception set`, `TypeError: _wrapfunc() got multiple values for argument 'out'`. It reproduced
on unchanged code (the step 2 commit), with numpy 2.5.5 and 2.4.6 on Python 3.13, and in the s2r-sim
container (Python 3.12). Pinned to the E-cores it does not happen (tests/sim: 3/3 clean pinned vs 3/3
crashes unpinned; the whole gate ran clean pinned). This matches the known Raptor Lake degradation.
From step 4 on, the gate runs per test folder pinned to the E-cores:

```bash
for d in tests/core/* tests/policy_client tests/sim tests/mcp; do
  PYTHONPATH=src taskset -c 16-31 .venv/bin/python -m pytest "$d" -q -m "not sim" -p no:cacheprovider
done
```

## Sim acceptance runs (s2r-sim, run by the lead)

R-10 two-arm handover, `tests/sim/check_two_arm_generate.py --config configs/generate/two_arm_acceptance.yaml`
(quotas success 10 / failure 2 / recovery 2), three master seeds (30 of 35 success-kind attempts accepted overall, 86%):

| master_seed | success-kind attempts accepted | accepted (s/f/r) | physics arm-arm contact frames | audit |
|---|---|---|---|---|
| 0 | 10 of 11 (91%) | 10 / 2 / 2 | 0 | passed, 12 joints, 3 videos |
| 7 | 10 of 13 (77%) | 10 / 2 / 2 | 0 | passed, 12 joints, 3 videos |
| 42 | 10 of 11 (91%) | 10 / 2 / 2 | 0 | passed, 12 joints, 3 videos |

Positive control for the contact sensor (`tests/sim/check_arm_contact_sensor.py`): 0 frames at home,
20 frames / 38 N when the arms are driven into each other.

## Final sim re-verification (Dec 1, on the final tree)

| Check (s2r-sim) | Result |
|---|---|
| `tests/sim/check_two_arm_env.py` (R-6, R-7, R-8) | 22 PASS, 0 FAIL |
| `tests/sim/check_sim_worker.py` (M-3, M-4, M-5) | 28 PASS, 0 FAIL |
| `tests/sim/check_arm_contact_sensor.py` (R-10 contact control) | 4 PASS, 0 FAIL |
| `pytest tests/sim -m sim` in the container | 3 passed |
| `tests/sim/check_mcp_jobs.py` through the MCP tools (M-6, M-7) | dry run job succeeded, 2/2 handovers, 2 videos; cancel 0.89 s, nothing left in the container |
| sim-backend generation through MCP (M-7), worker stopped | queued/running -> succeeded, 3 episodes, 12 joints, 3 cameras |
| M-1 live: stdio and Streamable HTTP | 33 tools listed on both; bad input -> schema_error naming `kind` and `bogus`, no traceback; non-loopback host refused (exit 2); one call-log line per call |

The container used here (s2r-stack-modes-worker-5) has a 12 GB memory limit: with the sim worker running
beside a generation the cgroup OOM-killed the generation once (memory.events oom_kill 1, exit 137). The
compose.yaml container has no limit; the job error now names this cause.

Full M-6/M-7 sequence with the sim worker running throughout, in the compose `s2r-sim` container (no memory
limit), `tests/sim/check_mcp_jobs.py` rc 0, no OOM kill: dry-run job succeeded (2/2 handovers, 2 videos);
generation job queued -> running -> succeeded, 3 episodes (1/1/1), 12 joints, 3 cameras, audit passed; cancel
0.85 s, nothing left in the container. M-1 live check committed as `tests/mcp/check_mcp_live.py` (10/10 PASS).

## Marked sim tests per build step (V5_PROMPT.md §6 requires steps 4–8; steps 9–12 added)

`pytest tests/sim -m sim` at each step commit, checked out in a separate worktree inside the mounted repo and run
in the compose `s2r-sim` container (Dec 1):

| Step | Commit | Result |
|---|---|---|
| 4 | fb7ecc7 | 2 passed (test_two_arm_table_env, test_one_arm_scene_keeps_v4_names) |
| 5 | 53af148 | 2 passed (same) |
| 6 | d821f7e | 3 passed (+ test_worker_end_to_end) |
| 7 | a4d3d13 | 3 passed (same) |
| 8 | 8349dbf | 3 passed (same) |
| 9 (part) | 48e66f4 | 3 passed |
| 9 | 339881a | 3 passed |
| 10 | 0ad932e | **2 passed, 1 failed**: test_two_arm_table_env (the check still looked up the fixture object as `cube`; step 10 renamed it `bar`) |
| 11 | e79e9e3 | **2 passed, 1 failed**: same stale lookup |
| 12 | 2aa10bf | 3 passed (step 12 fixed the check: object looked up from the task, R-7 uses the fx2_hold_cube fixture) |
| final | 8942800 | 3 passed (run on Dec 1 with the final checks above) |

Steps 10 and 11 shipped with a stale sim check (caught on Dec 1, fixed in step 12); no product code was wrong.

At the time each step landed, the step's container checks were also run: step 4 check_two_arm_env, step 6
check_two_arm_generate, step 7 check_sim_worker, step 8 check_mcp_jobs (results in the step commit messages).
