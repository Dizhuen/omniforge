"""Blender 5.3.1 PBR material builder and real 3D heightmap Displace helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .forge import PBRMaterialPack


def _load_and_validate_image(
    path: Path,
    *,
    colorspace: str,
    pack_images: bool,
    bpy_mod,
):
    img_path = Path(path).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Texture image file not found: {img_path}")
    img = bpy_mod.data.images.load(str(img_path), check_existing=False)
    if hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = colorspace
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        bpy_mod.data.images.remove(img)
        raise RuntimeError(f"Loaded texture image has invalid size ({w}x{h}): {img_path}")
    if pack_images:
        img.pack()
    return img


def build_pbr_material_from_pack(
    name: str,
    pack: PBRMaterialPack,
    *,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    bump_distance: float = 0.02,
    alpha_cutout_path: str | Path | None = None,
    pack_images: bool = True,
    bpy_mod=None,
):
    """Build a Blender 5.3.1 Principled BSDF PBR material from a PBRMaterialPack (zero use_nodes=True)."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    mat = bpy_mod.data.materials.new(name=str(name))
    nt = mat.node_tree
    if nt is None:
        raise RuntimeError(f"Blender 5.3.1 material {name!r} has no node_tree")

    nodes = nt.nodes
    links = nt.links

    bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    output = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    if output is None:
        output = nodes.new("ShaderNodeOutputMaterial")
    if not output.inputs["Surface"].is_linked:
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    mapping.inputs["Scale"].default_value = (float(uv_scale[0]), float(uv_scale[1]), 1.0)
    links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    # Albedo (sRGB) -> Base Color
    albedo_img = _load_and_validate_image(
        pack.albedo_path,
        colorspace="sRGB",
        pack_images=pack_images,
        bpy_mod=bpy_mod,
    )
    tex_albedo = nodes.new("ShaderNodeTexImage")
    tex_albedo.name = "Albedo"
    tex_albedo.image = albedo_img
    tex_albedo.location = (-420, 300)
    links.new(mapping.outputs["Vector"], tex_albedo.inputs["Vector"])
    links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    # Roughness (Non-Color) -> Roughness
    rough_img = _load_and_validate_image(
        pack.roughness_path,
        colorspace="Non-Color",
        pack_images=pack_images,
        bpy_mod=bpy_mod,
    )
    tex_rough = nodes.new("ShaderNodeTexImage")
    tex_rough.name = "Roughness"
    tex_rough.image = rough_img
    tex_rough.location = (-420, 0)
    links.new(mapping.outputs["Vector"], tex_rough.inputs["Vector"])
    links.new(tex_rough.outputs["Color"], bsdf.inputs["Roughness"])

    # Normal (Non-Color) -> NormalMap -> Principled BSDF.Normal
    normal_img = _load_and_validate_image(
        pack.normal_path,
        colorspace="Non-Color",
        pack_images=pack_images,
        bpy_mod=bpy_mod,
    )
    tex_normal = nodes.new("ShaderNodeTexImage")
    tex_normal.name = "Normal"
    tex_normal.image = normal_img
    tex_normal.location = (-420, -300)
    links.new(mapping.outputs["Vector"], tex_normal.inputs["Vector"])

    normal_map = nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-160, -300)
    normal_map.inputs["Strength"].default_value = max(0.0, min(2.0, float(bump_distance) * 50.0)) if bump_distance > 0 else 1.0
    links.new(tex_normal.outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Optional alpha cutout card (foliage / decals / signs)
    if alpha_cutout_path is not None:
        cutout_p = Path(alpha_cutout_path).resolve()
        if cutout_p == Path(pack.albedo_path).resolve():
            links.new(tex_albedo.outputs["Alpha"], bsdf.inputs["Alpha"])
        else:
            alpha_img = _load_and_validate_image(
                cutout_p,
                colorspace="sRGB",
                pack_images=pack_images,
                bpy_mod=bpy_mod,
            )
            tex_alpha = nodes.new("ShaderNodeTexImage")
            tex_alpha.name = "AlphaCutout"
            tex_alpha.image = alpha_img
            tex_alpha.location = (-420, 580)
            links.new(mapping.outputs["Vector"], tex_alpha.inputs["Vector"])
            links.new(tex_alpha.outputs["Alpha"], bsdf.inputs["Alpha"])

    return mat


def _ensure_uv_layer(mesh) -> None:
    """Create a simple planar XY UV map if the mesh has no UV layers."""
    if len(mesh.uv_layers) > 0:
        return
    uv_layer = mesh.uv_layers.new(name="UVMap")
    verts = mesh.vertices
    if not verts:
        return
    xs = [float(v.co.x) for v in verts]
    ys = [float(v.co.y) for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    for loop in mesh.loops:
        v = verts[loop.vertex_index]
        u = (float(v.co.x) - min_x) / span_x
        w = (float(v.co.y) - min_y) / span_y
        uv_layer.data[loop.index].uv = (u, w)


def _eval_vertex_coords(obj, bpy_mod) -> np.ndarray:
    bpy_mod.context.view_layer.update()
    depsgraph = bpy_mod.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    eval_mesh = obj_eval.to_mesh()
    try:
        n = len(eval_mesh.vertices)
        coords = np.empty(n * 3, dtype=np.float32)
        eval_mesh.vertices.foreach_get("co", coords)
        return coords.reshape((n, 3))
    finally:
        obj_eval.to_mesh_clear()


def apply_heightmap_displace(
    obj,
    height_png_path: str | Path,
    *,
    strength: float = 0.05,
    mid_level: float = 0.5,
    subdiv_levels: int = 3,
    apply_modifiers: bool = False,
    bpy_mod=None,
) -> dict[str, Any]:
    """Subdivide and displace a mesh object using a packed Non-Color heightmap PNG."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
        raise TypeError(f"apply_heightmap_displace requires a MESH object, got {obj!r}")

    _ensure_uv_layer(obj.data)

    # Detect flat panel (e.g. plane) vs curved 3D volume to select Simple vs Catmull-Clark
    z_vals = [float(v.co.z) for v in obj.data.vertices]
    is_flat = (max(z_vals) - min(z_vals)) < 1e-4 if z_vals else True
    subsurf_type = "SIMPLE" if is_flat else "CATMULL_CLARK"

    subsurf = obj.modifiers.new(name="OmniForge_Subsurf", type="SUBSURF")
    subsurf.subdivision_type = subsurf_type
    subsurf.levels = int(subdiv_levels)
    subsurf.render_levels = int(subdiv_levels)

    height_img = _load_and_validate_image(
        Path(height_png_path),
        colorspace="Non-Color",
        pack_images=True,
        bpy_mod=bpy_mod,
    )
    tex = bpy_mod.data.textures.new(name=f"{obj.name}_height_tex", type="IMAGE")
    tex.image = height_img

    disp = obj.modifiers.new(name="OmniForge_Displace", type="DISPLACE")
    disp.texture = tex
    disp.texture_coords = "UV"
    disp.direction = "NORMAL"
    disp.strength = float(strength)
    disp.mid_level = float(mid_level)

    # Measure actual vertex displacement caused by DISPLACE on the subdivided mesh
    disp.show_viewport = False
    base_coords = _eval_vertex_coords(obj, bpy_mod)
    disp.show_viewport = True
    disp_coords = _eval_vertex_coords(obj, bpy_mod)

    if len(base_coords) == len(disp_coords) and len(base_coords) > 0:
        deltas = np.linalg.norm(disp_coords - base_coords, axis=1)
        max_disp = float(np.max(deltas))
        mean_disp = float(np.mean(deltas))
    else:
        max_disp = 0.0
        mean_disp = 0.0

    if apply_modifiers:
        bpy_mod.context.view_layer.update()
        depsgraph = bpy_mod.context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        baked_mesh = bpy_mod.data.meshes.new_from_object(obj_eval)
        old_mesh = obj.data
        obj.modifiers.remove(disp)
        obj.modifiers.remove(subsurf)
        obj.data = baked_mesh
        if old_mesh.users == 0:
            bpy_mod.data.meshes.remove(old_mesh)

    return {
        "object_name": obj.name,
        "subsurf_type": subsurf_type,
        "subdiv_levels": int(subdiv_levels),
        "strength": float(strength),
        "mid_level": float(mid_level),
        "vertex_count": int(len(disp_coords)),
        "max_displacement": round(max_disp, 6),
        "mean_displacement": round(mean_disp, 6),
        "applied": bool(apply_modifiers),
    }
