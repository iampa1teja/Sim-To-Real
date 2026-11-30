"""Write an object as a text USDA (no pxr): rigid body, mass, collision, material and physics material."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from core.objects.checks import object_info
from core.objects.shapes import BuiltPart, build_parts
from core.objects.spec import ObjectSpec

#: spec approximation -> (UsdPhysics approximation token, extra PhysX schema)
APPROXIMATION_TOKENS = {
    "convex_hull": ("convexHull", "PhysxConvexHullCollisionAPI"),
    "convex_decomposition": ("convexDecomposition", "PhysxConvexDecompositionCollisionAPI"),
    "box": ("boundingCube", None),
    "mesh": ("none", None),
}


def _f(value: float) -> str:
    """Deterministic short float: rounded to 1e-9, no negative zero."""
    value = round(float(value), 9) + 0.0
    text = format(value, ".9g")
    return "0" if text in ("-0", "0.0") else text


def _vec(values) -> str:
    return "(" + ", ".join(_f(v) for v in values) + ")"


def _vec_list(rows) -> str:
    return "[" + ", ".join(_vec(r) for r in rows) + "]"


def _mesh_block(parts: list[BuiltPart], spec: ObjectSpec, indent: str, collision: bool) -> list[str]:
    import trimesh

    mesh = trimesh.util.concatenate([p.mesh for p in parts]) if len(parts) > 1 else parts[0].mesh
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    normals = np.repeat(np.asarray(mesh.face_normals), 3, axis=0)
    schemas = ["MaterialBindingAPI"]
    body = []
    if collision:
        token, physx = APPROXIMATION_TOKENS[spec.collision.approximation]
        schemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"] + ([physx] if physx else []) + schemas
        body += [
            "bool physics:collisionEnabled = true",
            f'uniform token physics:approximation = "{token}"',
        ]
        if spec.collision.approximation == "convex_decomposition":
            body.append(f"int physxConvexDecompositionCollision:maxConvexHulls = {spec.collision.max_parts}")
    lines = [f'def Mesh "Visual" (', f"    prepend apiSchemas = [{', '.join(chr(34) + s + chr(34) for s in schemas)}]", ")", "{"]
    lines += [
        f"    point3f[] points = {_vec_list(points)}",
        f"    int[] faceVertexCounts = [{', '.join(['3'] * len(faces))}]",
        f"    int[] faceVertexIndices = [{', '.join(str(int(i)) for i in faces.reshape(-1))}]",
        f"    normal3f[] normals = {_vec_list(normals)} (",
        '        interpolation = "faceVarying"',
        "    )",
        '    uniform token subdivisionScheme = "none"',
        f"    color3f[] primvars:displayColor = [{_vec(spec.color)}]",
        f"    rel material:binding = </{spec.id}/Looks/Material>",
    ]
    if collision:
        lines.append(f"    rel material:binding:physics = </{spec.id}/PhysicsMaterial> (")
        lines.append('        bindMaterialAs = "weakerThanDescendants"')
        lines.append("    )")
    lines += [f"    {b}" for b in body]
    lines.append("}")
    return [indent + line if line else line for line in lines]


def _primitive_block(index: int, part: BuiltPart, spec: ObjectSpec) -> list[str]:
    shape, matrix = part.shape, np.asarray(part.transform)
    name = f"Collision_{index:02d}"
    rot = matrix[:3, :3]
    pos = matrix[:3, 3]
    # Euler XYZ (degrees) of the pose; matches xformOp:rotateXYZ.
    sy = float(np.hypot(rot[0, 0], rot[1, 0]))
    if sy > 1e-9:
        rx, ry, rz = np.arctan2(rot[2, 1], rot[2, 2]), np.arctan2(-rot[2, 0], sy), np.arctan2(rot[1, 0], rot[0, 0])
    else:
        rx, ry, rz = np.arctan2(-rot[1, 2], rot[1, 1]), np.arctan2(-rot[2, 0], sy), 0.0
    euler = np.degrees([rx, ry, rz])
    # trimesh euler 'sxyz' (extrinsic x, y, z) corresponds to USD rotateZYX op order; use matrix-derived angles with
    # xformOpOrder translate, rotateZ, rotateY, rotateX so the composition equals R = Rz Ry Rx.
    ops = ["xformOp:translate", "xformOp:rotateZ", "xformOp:rotateY", "xformOp:rotateX"]
    xform = [f"double3 xformOp:translate = {_vec(pos)}",
             f"float xformOp:rotateZ = {_f(euler[2])}",
             f"float xformOp:rotateY = {_f(euler[1])}",
             f"float xformOp:rotateX = {_f(euler[0])}"]
    if shape.type == "box":
        usd_type = "Cube"
        geom = ["double size = 1"]
        ops.append("xformOp:scale")
        xform.append(f"float3 xformOp:scale = {_vec(shape.size)}")
    elif shape.type == "sphere":
        usd_type, geom = "Sphere", [f"double radius = {_f(shape.radius)}"]
    elif shape.type == "cylinder":
        usd_type = "Cylinder"
        geom = ['uniform token axis = "Z"', f"double height = {_f(shape.height)}", f"double radius = {_f(shape.radius)}"]
    else:
        usd_type = "Capsule"
        geom = ['uniform token axis = "Z"', f"double height = {_f(shape.height - 2.0 * shape.radius)}",
                f"double radius = {_f(shape.radius)}"]
    lines = [f'def {usd_type} "{name}" (',
             '    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]', ")", "{"]
    lines += [f"    {g}" for g in geom]
    lines.append("    bool physics:collisionEnabled = true")
    lines += [f"    {x}" for x in xform]
    lines.append(f"    uniform token[] xformOpOrder = [{', '.join(chr(34) + o + chr(34) for o in ops)}]")
    lines.append('    token visibility = "invisible"')
    lines.append(f"    rel material:binding:physics = </{spec.id}/PhysicsMaterial> (")
    lines.append('        bindMaterialAs = "weakerThanDescendants"')
    lines.append("    )")
    lines.append("}")
    return ["    " + line for line in lines]


def usd_text(spec: ObjectSpec) -> str:
    """Return the USDA text for ``spec`` (deterministic: the same spec gives the same text)."""
    parts = build_parts(spec)
    info = object_info(spec)
    primitive_collision = spec.collision.approximation == "primitive"
    static_body = spec.collision.approximation == "mesh"
    name = spec.id
    out = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{name}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        f'def Xform "{name}" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        f"    float3[] extent = [{_vec(info['bbox_min'])}, {_vec(info['bbox_max'])}]",
        "    bool physics:rigidBodyEnabled = true",
    ]
    if static_body:
        out.append("    bool physics:kinematicEnabled = true")
    out += [
        f"    float physics:mass = {_f(info['mass_kg'])}",
        f"    point3f physics:centerOfMass = {_vec(info['center_of_mass'])}",
        "",
    ]
    out += _mesh_block(parts, spec, "    ", collision=not primitive_collision)
    if primitive_collision:
        for i, part in enumerate(parts):
            out.append("")
            out += _primitive_block(i, part, spec)
    out += [
        "",
        '    def Scope "Looks"',
        "    {",
        '        def Material "Material"',
        "        {",
        f"            token outputs:surface.connect = </{name}/Looks/Material/Surface.outputs:surface>",
        "",
        '            def Shader "Surface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        f"                color3f inputs:diffuseColor = {_vec(spec.color)}",
        "                float inputs:roughness = 0.6",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "        }",
        "    }",
        "",
        '    def Material "PhysicsMaterial" (',
        '        prepend apiSchemas = ["PhysicsMaterialAPI"]',
        "    )",
        "    {",
        f"        float physics:staticFriction = {_f(spec.static_friction)}",
        f"        float physics:dynamicFriction = {_f(spec.dynamic_friction)}",
        f"        float physics:restitution = {_f(spec.restitution)}",
        "    }",
        "}",
        "",
    ]
    return "\n".join(out)


def write_usd(spec: ObjectSpec, out_path: Path | str) -> Path:
    """Write ``spec`` as a text .usda at ``out_path`` (atomically) and return the path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(usd_text(spec), encoding="utf-8")
    os.replace(tmp, out)
    return out
