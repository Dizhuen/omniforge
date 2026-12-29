"""Manifold wooden crate prop cartridge (socket: mesh, printable_cad: true)."""

from __future__ import annotations

import bmesh
import bpy
from mathutils import Matrix


def _add_box(bm, sx: float, sy: float, sz: float, center: tuple[float, float, float]) -> None:
    mat = Matrix.Translation(center) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def build(ctx, params):
    size = float(params["size_m"])
    slats = int(params["slat_count"])
    rng = ctx.rng()

    bm = bmesh.new()
    # Core inner box (closed manifold)
    core = size * 0.92
    _add_box(bm, core, core, core, (0.0, 0.0, size * 0.5))

    # 4 corner posts (slightly proud of core)
    post_w = size * 0.1
    offset = (size - post_w) * 0.5
    for sx in (-offset, offset):
        for sy in (-offset, offset):
            _add_box(bm, post_w, post_w, size, (sx, sy, size * 0.5))

    # Horizontal slats on X/Y faces
    slat_h = (size * 0.72) / max(slats, 1) * 0.75
    slat_t = size * 0.04
    for i in range(slats):
        z = size * 0.15 + (i + 0.5) * (size * 0.70 / slats)
        _add_box(bm, size, slat_t, slat_h, (0.0, offset + slat_t * 0.25, z))
        _add_box(bm, size, slat_t, slat_h, (0.0, -(offset + slat_t * 0.25), z))

    mesh = bpy.data.meshes.new(f"{ctx.step_id}_crate_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(f"{ctx.step_id}_crate", mesh)
    ctx.collection.objects.link(obj)
    ctx.set_forge_role(obj, "render_primary")

    mat = bpy.data.materials.new(name=f"{ctx.step_id}_wood_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tone = 0.04 * (rng.random() - 0.5)
        bsdf.inputs["Base Color"].default_value = (0.42 + tone, 0.26 + tone, 0.13, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
    obj.data.materials.append(mat)
    return obj
