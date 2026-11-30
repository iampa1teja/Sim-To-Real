# Sim checks

Owner-run checks; pytest does not collect them. Run from the repo root.

- `check_teleop_runtime.py`: hardware-free teleop scene check (cameras, contacts). Inside the `s2r-sim` container:
  `docker exec s2r-sim s2r-entrypoint python tools/sim_checks/check_teleop_runtime.py --output out.json [--gui] [--steps 300]`
- `check_contact_mount.py`: headless contact and mounting check. Inside the `s2r-sim` container:
  `docker exec s2r-sim s2r-entrypoint python tools/sim_checks/check_contact_mount.py --output out.json [--frames 736] [--physics-only]`
- `check_workspace.py`: is `[arm.workspace]` reachable by the scripted expert (kinematic FakeEnv, no Isaac). Runs on the host:
  `PYTHONPATH=src uv run --group host python tools/sim_checks/check_workspace.py --arm so101 --n 20`
