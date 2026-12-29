"""Procedural signpost cartridge emitting an export_bundle (.glb + .json metadata)."""

from __future__ import annotations

import json
import math

import bmesh
import bpy
from mathutils import Matrix


def build(ctx, params):
    h = float(params["height_m"])
    signs = int(params["sign_count"])
    rng = ctx.rng()

    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=10,
        radius1=0.07,
        radius2=0.06,
        depth=h,
        matrix=Matrix.Translation((0.0, 0.0, h * 0.5)),
    )

    for idx in range(signs):
        z = h - 0.25 - idx * 0.28
        yaw = rng.uniform(-math.pi, math.pi)
        mat = (
            Matrix.Translation((0.0, 0.0, z))
            @ Matrix.Rotation(yaw, 4, "Z")
            @ Matrix.Translation((0.35, 0.0, 0.0))
            @ Matrix.Diagonal((0.75, 0.04, 0.18, 1.0))
        )
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    mesh = bpy.data.meshes.new(f"{ctx.step_id}_signpost_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(f"{ctx.step_id}_signpost", mesh)
    ctx.collection.objects.link(obj)
    ctx.set_forge_role(obj, "render_primary")

    glb_path = ctx.export_dir / f"{ctx.step_id}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=False,
    )

    meta_path = ctx.export_dir / f"{ctx.step_id}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "step_id": ctx.step_id,
                "height_m": h,
                "sign_count": signs,
                "verts": len(mesh.vertices),
                "polys": len(mesh.polygons),
                "glb": glb_path.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"glb": str(glb_path), "meta": str(meta_path)}
