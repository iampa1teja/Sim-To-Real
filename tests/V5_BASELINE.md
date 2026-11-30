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
