# Object library

Each object is data: `objects/<id>/object.toml`, an optional `mesh/` folder (imported files) and a generated
`usd/<id>.usda`. Add one by config only, either by copying `_template/` or with `core.objects.library`:

```python
from core.objects.library import create_object
create_object({"object": {"id": "cube_2cm", "kind": "primitive", "material": "pla",
                          "shape": {"type": "box", "size": [0.02, 0.02, 0.02]}}})
```

`create_object` validates the table, writes `object.toml` atomically and builds `usd/<id>.usda`.
`update_object(id, changes)` deep-merges (a `None` value deletes a key) and rewrites both files.
`delete_object(id)` removes the folder (ids starting with `_` are refused). `import_mesh_object(...)` copies a mesh into
`mesh/` and creates a `kind = "mesh"` object. Set `S2R_OBJECTS_DIR` to use another library folder (tests do).

Folders starting with `_` (the template) are ignored by `list_objects()`.

## Schema

All lengths are metres, colour is linear RGB 0..1. Unknown keys are rejected with the key named.

| Key | Meaning |
|---|---|
| `id` | equals the folder name, `[a-z][a-z0-9_]*` |
| `kind` | `primitive`, `group`, `mesh`, `revolve` or `extrude` |
| `material` / `density_kg_m3` | exactly one: a name from the material library, or an explicit density |
| `mass_kg` | optional; otherwise mass = volume x density |
| `color`, `origin` | `origin = "center"` puts the bbox centre at 0; `"bottom"` puts bbox min z at 0 (x/y centred) |
| `[object.collision]` | `approximation` = `primitive` (default for primitive and group), `box`, `convex_hull` (default for the rest), `convex_decomposition` (`max_parts`, default 16) or `mesh` (triangle mesh, static only) |
| `[object.physics]` | optional `static_friction`, `dynamic_friction`, `restitution`; default from the material |

Kinds (one sub-table each, see `_template/object.toml`):

- `primitive`: `[object.shape]` with `type` = `box` (`size`), `cylinder` (`radius`, `height`), `sphere` (`radius`) or `capsule` (`radius`, total `height`).
- `group`: `[[object.parts]]`, each a primitive plus `position` and `rotation_deg` (extrinsic XYZ Euler).
- `mesh`: `[object.mesh]` with `file` (obj/stl/ply/glb under `mesh/`), `scale` (float or 3 floats) and `units` (`m` or `mm`).
- `revolve`: `[object.revolve]` with an outer `profile` of `[r, z]` points, `thickness` (wall; omit for a solid) and `segments`.
- `extrude`: `[object.extrude]` with a closed `outline` of `[x, y]` points, `height`, and for a hollow tray `wall` and `floor`.

Materials (`core.objects.materials.MATERIALS`): pla, abs, wood, ceramic, glass, steel, aluminium, rubber, foam, cardboard.

## Checks (`core.objects.checks.check_object`)

| Check | Fails when |
|---|---|
| `geometry_valid` | degenerate or non-finite mesh, fewer than 4 vertices, volume not positive; a mesh kind is not watertight (unless collision is `box` or `convex_hull`) |
| `collision_valid` | the approximation is not allowed for the kind (`primitive` needs primitive shapes), or the part count exceeds `max_parts` |
| `mass_positive` | mass is not finite and > 0 |
| `fits_on_table` | footprint larger than `table_size_m` (skipped without a table size) |
| `gripper_fit` | smallest horizontal width exceeds `arms/<arm>/arm.toml` `[arm.gripper] max_object_width_m` (skipped without an arm or that key) |

`object_info(spec)` returns bounding box, volume, watertight, mass, centre of mass, collision part count and material.
A short physics settle check runs in the simulator worker and is not part of these CPU checks.

Examples: `cube_2cm` (primitive box, pla), `bowl_small` (revolve with wall, ceramic), `tray_small` (hollow extrude, abs).
