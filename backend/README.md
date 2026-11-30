# Backend (reserved)

Nothing is implemented here. This folder reserves the place for a shared backend and records what it must
preserve. Until it exists, the MCP server (`src/s2r_mcp/`) keeps state in plain files.

## What it will replace

1. **Job store** (`src/s2r_mcp/jobs.py`). One JSON file per job at `jobs/<id>.json` (override with
   `S2R_MCP_JOBS_DIR`), plus `jobs/<id>.log` for the child's stdout and stderr. Writes are atomic
   (temp file + `os.replace`) and read-modify-write holds an flock. A job runs in its own process group.
2. **Call log** (`logs/mcp_calls.jsonl`, override with `S2R_MCP_LOG_DIR`). One line per tool call, written
   with a single `O_APPEND` write.

## Interfaces to keep

**Job record** fields: `id` (`j<YYYYMMDD>T<HHMMSS>-<4 hex>`), `kind` (`generation` or `dry_run`), `params`,
`state`, `created_at`, `started_at`, `finished_at`, `pid`, `pgid`, `log_path`, `result`, `error`.
Timestamps are UTC ISO-8601 with milliseconds.

**State machine:** `queued -> running -> succeeded | failed | cancelled`. The three end states are final.
Cancel sends a signal to the process group and escalates after a 5 s grace period. A job whose runner
died while `running` must end as `failed`, not stay `running`.

**Call-log line** fields: `time`, `tool`, `inputs`, `ok`, `result` (a short summary, null on error),
`error` (`{code, message}` or null), `duration_ms`. A failed log write must never fail the tool call.

**Datasets** stay on disk as LeRobot roots with `meta/generation_manifest.jsonl` (append-only, one line per
attempt) and `task_meta/episode_NNNNNN.json`. `dataset-audit` must pass and be current before merge,
upload or split. The backend may index datasets but must not skip this gate.

## Out of scope

- No real-arm control. Leader/follower and real cameras stay on the host with `compose.hardware.yaml`.
- No secrets in the repo: tokens, keys and passwords come from the environment or a secret store.
- No sim code in the MCP process. Isaac work stays in the `s2r-sim` container.

## Open questions for Pavan

- **Storage:** SQLite on one box, Postgres, or keep files plus an index? Where do large datasets live
  (local disk, NFS, object store)?
- **Auth:** none (localhost only), a shared token, or per-user accounts? Who may cancel or delete jobs?
- **Multi-user:** do jobs need an owner field and quotas? One GPU box or several workers pulling a queue?
- **Migration:** import existing `jobs/*.json` and `logs/mcp_calls.jsonl`, or start fresh?
- **Retention:** how long are job logs and call logs kept?
