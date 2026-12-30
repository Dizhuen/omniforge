"""Modular city district cartridge combining terrain, roads, lighting, Geometry Nodes boulevard lamps,
and true Collection Instancing kitbashing of multi-object modular buildings.
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

from omniforge_core.kernel.asset_library import kitbash_collection_from_library
from omniforge_core.kernel.geonodes import create_grid_instance_modifier


def _make_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.8):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _build_box(
    ctx,
    name: str,
    sx: float,
    sy: float,
    sz: float,
    center: tuple[float, float, float],
    mat,
    *,
    is_ground: bool = False,
):
    bm = bmesh.new()
    bmesh.ops.create_cube(
        bm,
        size=1.0,
        matrix=Matrix.Translation(center) @ Matrix.Diagonal((sx, sy, sz, 1.0)),
    )
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    ctx.collection.objects.link(obj)
    ctx.set_forge_role(obj, "render_primary")
    if is_ground:
        obj["forge_ground"] = True
    obj.data.materials.append(mat)
    return obj


def build(ctx, params):
    cols = int(params["grid_cols"])
    rows = int(params["grid_rows"])
    spacing = float(params["lot_spacing_m"])
    lib_blend = str(params["asset_library_blend"]).strip()
    asset_col_name = str(params["asset_collection_name"]).strip()
    lamp_axis = int(params["lamp_count_per_axis"])
    rng = ctx.rng()

    span_x = cols * spacing + 14.0
    span_y = rows * spacing + 14.0

    ground_mat = _make_material(f"{ctx.step_id}_ground", (0.24, 0.28, 0.22, 1.0), roughness=0.92)
    road_mat = _make_material(f"{ctx.step_id}_asphalt", (0.14, 0.15, 0.16, 1.0), roughness=0.85)
    fallback_mat = _make_material(f"{ctx.step_id}_building_fallback", (0.72, 0.67, 0.60, 1.0), roughness=0.8)
    post_mat = _make_material(f"{ctx.step_id}_lamp_post", (0.18, 0.20, 0.22, 1.0), roughness=0.45)

    # 1. Ground pad and cross-roads (explicitly tagged forge_ground=True)
    _build_box(ctx, f"{ctx.step_id}_ground", span_x, span_y, 0.4, (0.0, 0.0, -0.2), ground_mat, is_ground=True)
    _build_box(ctx, f"{ctx.step_id}_road_x", span_x, 3.6, 0.08, (0.0, 0.0, 0.04), road_mat, is_ground=True)
    _build_box(ctx, f"{ctx.step_id}_road_y", 3.6, span_y, 0.08, (0.0, 0.0, 0.04), road_mat, is_ground=True)

    # 2. Kitbash modular buildings via true Collection Instancing (zero mesh duplication)
    has_lib = bool(lib_blend) and Path(lib_blend).is_file()
    rotations = (0.0, math.pi * 0.5, math.pi, math.pi * 1.5)
    idx_rot = 0
    for r in range(rows):
        for c in range(cols):
            lx = (c - (cols - 1) * 0.5) * spacing
            ly = (r - (rows - 1) * 0.5) * spacing
            yaw = rotations[idx_rot % len(rotations)]
            idx_rot += 1
            if has_lib:
                kitbash_collection_from_library(
                    library_blend=lib_blend,
                    asset_collection_name=asset_col_name,
                    target_collection=ctx.collection,
                    location=(lx, ly, 0.0),
                    rotation_z_rad=yaw,
                    scale=1.0,
                    instance_name=f"{ctx.step_id}_bldg_r{r}_c{c}",
                    realize=False,
                    bpy_mod=bpy,
                )
            else:
                h = rng.uniform(7.5, 14.0)
                _build_box(ctx, f"{ctx.step_id}_bldg_r{r}_c{c}", 6.0, 5.0, h, (lx, ly, h * 0.5), fallback_mat)

    # 3. Geometry Nodes scatter of streetlamps along the north boulevard edge (tight non-overlapping AABB)
    proto_col = bpy.data.collections.new(f"{ctx.step_id}_gn_proto")
    bm_p = bmesh.new()
    bmesh.ops.create_cone(
        bm_p,
        cap_ends=True,
        cap_tris=False,
        segments=8,
        radius1=0.14,
        radius2=0.10,
        depth=3.6,
        matrix=Matrix.Translation((0.0, 0.0, 1.8)),
    )
    pmesh = bpy.data.meshes.new(f"{ctx.step_id}_bollard_proto_mesh")
    bm_p.to_mesh(pmesh)
    bm_p.free()
    pobj = bpy.data.objects.new(f"{ctx.step_id}_bollard_proto", pmesh)
    pobj.data.materials.append(post_mat)
    proto_col.objects.link(pobj)

    scatter_mesh = bpy.data.meshes.new(f"{ctx.step_id}_gn_lamps_mesh")
    scatter_obj = bpy.data.objects.new(f"{ctx.step_id}_gn_lamps", scatter_mesh)
    scatter_obj.location = (0.0, span_y * 0.5 - 1.2, 0.0)
    ctx.collection.objects.link(scatter_obj)
    ctx.set_forge_role(scatter_obj, "render_primary")

    create_grid_instance_modifier(
        scatter_obj,
        proto_col,
        name=f"{ctx.step_id}_LampScatter",
        size_x=max(span_x - 6.0, 6.0),
        size_y=0.01,
        vertices_x=lamp_axis,
        vertices_y=2,
        realize_instances=True,
        bpy_mod=bpy,
    )

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = scatter_obj.evaluated_get(depsgraph)
    realized_mesh = bpy.data.meshes.new_from_object(eval_obj)
    realized_mesh.name = f"{ctx.step_id}_gn_lamps_realized_mesh"
    scatter_obj.modifiers.clear()
    old_mesh = scatter_obj.data
    scatter_obj.data = realized_mesh
    bpy.data.meshes.remove(old_mesh)
    bpy.data.objects.remove(pobj, do_unlink=True)
    bpy.data.collections.remove(proto_col)

    # 4. Sun environment light
    sdata = bpy.data.lights.new(f"{ctx.step_id}_sun", type="SUN")
    sdata.energy = 3.5
    sdata.color = (1.0, 0.96, 0.90)
    sobj = bpy.data.objects.new(f"{ctx.step_id}_sun", sdata)
    sobj.rotation_euler = (math.radians(50.0), math.radians(10.0), math.radians(30.0))
    ctx.collection.objects.link(sobj)
    ctx.set_forge_role(sobj, "render_primary")

    return ctx.collection
