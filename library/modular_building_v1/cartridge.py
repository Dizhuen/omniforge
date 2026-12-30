"""Parametric modular building cartridge (Tier 0 Minimal contract example)."""

from __future__ import annotations

import bmesh
import bpy
from mathutils import Matrix


def _add_box(bm, sx: float, sy: float, sz: float, center: tuple[float, float, float]) -> None:
    mat = Matrix.Translation(center) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def _link_mesh(ctx, name: str, bm, rgba: tuple[float, float, float, float], roughness: float = 0.7):
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    ctx.collection.objects.link(obj)
    ctx.set_forge_role(obj, "render_primary")

    mat = bpy.data.materials.new(name=f"{name}_mat")
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    obj.data.materials.append(mat)
    return obj


def build(ctx, params):
    floors = int(params["floors"])
    width = float(params["width_m"])
    depth = max(width * 0.75, 4.0)
    floor_h = 3.2
    total_h = floors * floor_h

    # Main masonry facade body + plinth + cornice (top of cornice = total_h + 0.35)
    bm_body = bmesh.new()
    _add_box(bm_body, width + 0.3, depth + 0.3, 0.8, (0.0, 0.0, 0.4))
    _add_box(bm_body, width, depth, total_h, (0.0, 0.0, total_h * 0.5))
    _add_box(bm_body, width + 0.5, depth + 0.5, 0.35, (0.0, 0.0, total_h + 0.175))
    _link_mesh(ctx, f"{ctx.step_id}_facade", bm_body, (0.76, 0.71, 0.64, 1.0), roughness=0.82)

    # Window bays structurally mounted on front and back walls
    bm_win = bmesh.new()
    bays = max(2, int(width // 2.4))
    spacing = width / bays
    for f in range(floors):
        z = (f + 0.55) * floor_h
        for b in range(bays):
            x = -width * 0.5 + (b + 0.5) * spacing
            _add_box(bm_win, min(1.2, spacing * 0.55), 0.12, 1.45, (x, -depth * 0.5 - 0.02, z))
            _add_box(bm_win, min(1.2, spacing * 0.55), 0.12, 1.45, (x, depth * 0.5 + 0.02, z))
    win_obj = _link_mesh(ctx, f"{ctx.step_id}_windows", bm_win, (0.14, 0.22, 0.30, 1.0), roughness=0.12)
    win_obj["forge_structural_joint"] = True

    # Roof parapet sitting flush on top of cornice (bottom = total_h + 0.35) + HVAC unit
    bm_roof = bmesh.new()
    _add_box(bm_roof, width * 0.92, depth * 0.92, 0.25, (0.0, 0.0, total_h + 0.475))
    _add_box(bm_roof, 1.6, 1.2, 0.9, (width * 0.2, depth * 0.15, total_h + 1.05))
    _link_mesh(ctx, f"{ctx.step_id}_roof", bm_roof, (0.32, 0.34, 0.36, 1.0), roughness=0.88)

    return ctx.collection
