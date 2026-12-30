"""Street lamp collection cartridge with render_primary geometry + collision_proxy."""

from __future__ import annotations

import bmesh
import bpy
from mathutils import Matrix


def _make_mesh_obj(ctx, name: str, bm, mat=None, role: str = "render_primary"):
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    ctx.collection.objects.link(obj)
    ctx.set_forge_role(obj, role)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def build(ctx, params):
    h = float(params["height_m"])
    arm = float(params["arm_length_m"])

    metal = bpy.data.materials.new(name=f"{ctx.step_id}_iron")
    bsdf = metal.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.12, 0.14, 0.16, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.85
        bsdf.inputs["Roughness"].default_value = 0.38

    glass = bpy.data.materials.new(name=f"{ctx.step_id}_lantern_glass")
    gbsdf = glass.node_tree.nodes.get("Principled BSDF")
    if gbsdf is not None:
        gbsdf.inputs["Base Color"].default_value = (1.0, 0.92, 0.72, 1.0)
        gbsdf.inputs["Roughness"].default_value = 0.15

    # Pole + plinth + arm (arm bottom at h - 0.16)
    bm_pole = bmesh.new()
    bmesh.ops.create_cone(
        bm_pole,
        cap_ends=True,
        cap_tris=False,
        segments=12,
        radius1=0.14,
        radius2=0.06,
        depth=h,
        matrix=Matrix.Translation((0.0, 0.0, h * 0.5)),
    )
    bmesh.ops.create_cube(
        bm_pole,
        size=1.0,
        matrix=Matrix.Translation((arm * 0.5, 0.0, h - 0.12)) @ Matrix.Diagonal((arm, 0.08, 0.08, 1.0)),
    )
    _make_mesh_obj(ctx, f"{ctx.step_id}_pole", bm_pole, mat=metal, role="render_primary")

    # Lantern housing mounted flush beneath arm (top at h - 0.16)
    bm_head = bmesh.new()
    bmesh.ops.create_cone(
        bm_head,
        cap_ends=True,
        cap_tris=False,
        segments=8,
        radius1=0.18,
        radius2=0.26,
        depth=0.32,
        matrix=Matrix.Translation((arm, 0.0, h - 0.32)),
    )
    lantern_obj = _make_mesh_obj(ctx, f"{ctx.step_id}_lantern", bm_head, mat=glass, role="render_primary")
    lantern_obj["forge_structural_joint"] = True

    # Point light
    ldata = bpy.data.lights.new(f"{ctx.step_id}_light", type="POINT")
    ldata.energy = 120.0
    ldata.color = (1.0, 0.9, 0.72)
    lobj = bpy.data.objects.new(f"{ctx.step_id}_light", ldata)
    lobj.location = (arm, 0.0, h - 0.50)
    ctx.collection.objects.link(lobj)
    ctx.set_forge_role(lobj, "render_primary")

    # Collision proxy (must be hidden during render_inspect)
    bm_proxy = bmesh.new()
    bmesh.ops.create_cone(
        bm_proxy,
        cap_ends=True,
        cap_tris=False,
        segments=8,
        radius1=0.22,
        radius2=0.22,
        depth=h,
        matrix=Matrix.Translation((0.0, 0.0, h * 0.5)),
    )
    _make_mesh_obj(ctx, f"{ctx.step_id}_collision_proxy", bm_proxy, mat=None, role="collision_proxy")
    return ctx.collection
