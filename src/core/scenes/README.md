# core/scenes

Reads and writes `scenes/<scene>/scene.toml`. No Isaac, no pxr.

- `loader.py`: `load_scene(name)` returns a `SceneConfig`. `load_setup()` returns the old `real_setup.json` dict
  for one-arm scenes. A scene with no `[[scene.arms]]` still loads from its setup JSON as one arm `main`.
- `config.py`: the dataclasses and validation. Errors are `ConfigError` (a `ValueError`) naming the key.
  `mirror_of = "<id>"` on an arm copies another arm's keys with y and yaw mirrored across the table's x-z
  plane (`yaw' = -yaw - 2 * forward_bearing`); keys written on the mirrored arm win.
- `frames.py`: the scene frame is the base-link frame of the first arm. This gives each arm's base pose in that
  frame and converts points to and from an arm's own base frame (used by the per-arm IK).
- `joint_names.py`: one arm keeps the names from `arm.toml`; with N arms every name gets `<id>_`. The joint vector
  is the arms in scene order, each in its `arm.toml` order (two SO-101: 12).
- `writer.py`: edits (used by the MCP server) validate a temp copy with `load_scene` and only then replace the
  file, so an invalid edit never lands. `S2R_SCENES_ROOT` redirects the folder.

Test fixtures: `tests/fixtures/scenes/` (`fx_scene`, `fx_two_arm`). Tests: `tests/core/scenes/`.
