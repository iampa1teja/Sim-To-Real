# core/tasks

Loads `tasks/<task>/task.toml` and tracks progress through it. No Isaac, no torch.

- `loader.py`: `load_task` builds `ModeTask` when `[task.modes]` exists, else `GenericTask`. A task folder with
  `__init__.py` (only `pick_place_cube`) is imported as before.
- `base.py`: `Task`, `StageTracker`, failure rules, and `[task.points]` (name -> `[x, y, z]` in the scene frame,
  written `"@points.<name>"` elsewhere in the file).
- `generic.py`: stages, checks and failures from `[task.stages]`, `[task.checks]`, `[task.failures]`.
- `stage_graph.py`: the stage DAG for two-arm tasks.
- `modes.py`, `sampling.py`, `stack_coverage.py`: stacking modes and start sampling.

## Arm roles and the stage graph

```toml
[task.arm_roles]                 # role -> default arm id; steps say "@giver"
giver = "left"
receiver = "right"

[task.stage_graph.grasp]
arm = "@giver"
after = ["reach"]
[task.stage_graph.handover]
arm = "@receiver"
after = ["grasp", "receiver_ready"]   # prerequisites on different arms = a sync point
```

- Each stage names its arm and the stages that must be satisfied first. Stages with no dependency on each other
  run in parallel.
- `StageGraph` rejects unknown stages, cycles and unresolvable arms at load time, and gives a stable topological
  order. A v4 `[task.stages].order` is a chain on one arm.
- The tracker latches per arm and reports the furthest stage per arm. Failure labels carry `failure_arm` and
  `failure_stage`.
- A task without these tables is a one-arm v4 task.

Fixture: `tests/fixtures/tasks/two_arm/fx2_handover`. Tests: `tests/core/tasks/`.
