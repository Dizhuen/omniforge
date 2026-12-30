"""Non-destructive Cycles CPU procedural PBR baker for glTF/GLB export in Blender 5.3.1."""

from __future__ import annotations

import math
from typing import Any

from ..compat.compat_53 import purge_orphans

PROCEDURAL_NODE_TYPES = frozenset(
    {"TEX_NOISE", "TEX_VORONOI", "TEX_BRICK", "TEX_WAVE", "TEX_MUSGRAVE"}
)


def _find_principled_node(nt):
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _base_color_has_image_texture(principled) -> bool:
    bc = principled.inputs.get("Base Color")
    if bc is None or not bc.is_linked:
        return False
    for lnk in bc.links:
        if lnk.from_node.type == "TEX_IMAGE":
            return True
    return False


def material_needs_procedural_bake(mat) -> bool:
    """Return True if material uses procedural generators without a TEX_IMAGE on Base Color."""
    if mat is None:
        return False
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False
    principled = _find_principled_node(nt)
    if principled is None:
        return False
    if _base_color_has_image_texture(principled):
        return False
    return any(node.type in PROCEDURAL_NODE_TYPES for node in nt.nodes)


def ensure_non_overlapping_uv_layer(mesh, layer_name: str = "OmniForgeBakeUV") -> bool:
    """Create a clean non-overlapping per-face grid atlas UV layer using pure bmesh (no GUI context).

    Returns True if a new UV layer was created, False if the mesh already had one.
    """
    if len(mesh.uv_layers) > 0:
        return False

    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        n_faces = len(bm.faces)
        if n_faces == 0:
            return False

        uv_layer = bm.loops.layers.uv.new(layer_name)
        cols = max(1, math.ceil(math.sqrt(n_faces)))
        rows = max(1, math.ceil(n_faces / cols))
        cell_w = 1.0 / cols
        cell_h = 1.0 / rows
        pad_u = cell_w * 0.08
        pad_v = cell_h * 0.08

        for idx, face in enumerate(bm.faces):
            col = idx % cols
            row = idx // cols
            u0 = col * cell_w + pad_u
            v0 = row * cell_h + pad_v
            avail_u = max(cell_w - 2.0 * pad_u, 1e-5)
            avail_v = max(cell_h - 2.0 * pad_v, 1e-5)

            n = face.normal
            if n.length_squared < 1e-12:
                n = Vector((0.0, 0.0, 1.0))
            else:
                n = n.normalized()

            ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            u_axis = ref.cross(n).normalized()
            v_axis = n.cross(u_axis).normalized()

            coords = [(loop.vert.co.dot(u_axis), loop.vert.co.dot(v_axis)) for loop in face.loops]
            min_u = min(c[0] for c in coords)
            max_u = max(c[0] for c in coords)
            min_v = min(c[1] for c in coords)
            max_v = max(c[1] for c in coords)
            span_u = max(max_u - min_u, 1e-6)
            span_v = max(max_v - min_v, 1e-6)

            for loop, (pu, pv) in zip(face.loops, coords):
                nu = (pu - min_u) / span_u
                nv = (pv - min_v) / span_v
                loop[uv_layer].uv = (u0 + nu * avail_u, v0 + nv * avail_v)

        bm.to_mesh(mesh)
    finally:
        bm.free()

    mesh.update()
    return True


def _switch_material_to_baked_pbr(
    mat,
    diffuse_img,
    rough_img,
    *,
    metallic_val: float,
    ior_val: float,
    alpha_val: float,
) -> None:
    """Replace a procedural material's node tree with glTF-compatible Image Texture -> Principled BSDF."""
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (400, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic_val)
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(ior_val)
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = float(alpha_val)

    diff_node = nt.nodes.new("ShaderNodeTexImage")
    diff_node.location = (-260, 150)
    diff_node.image = diffuse_img
    if hasattr(diffuse_img, "colorspace_settings"):
        diffuse_img.colorspace_settings.name = "sRGB"

    rough_node = nt.nodes.new("ShaderNodeTexImage")
    rough_node.location = (-260, -150)
    rough_node.image = rough_img
    if hasattr(rough_img, "colorspace_settings"):
        rough_img.colorspace_settings.name = "Non-Color"

    nt.links.new(diff_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough_node.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])


def bake_procedural_materials_for_glb(
    bake_resolution: int = 256,
    samples: int = 8,
    bpy_mod=None,
) -> dict[str, Any]:
    """Bake procedural materials (Noise/Voronoi/Brick/Wave/Musgrave) into packed DIFFUSE + ROUGHNESS maps.

    Intended to be called on a temporary export snapshot (e.g. inside ``export_assembled_scene_glb``)
    so the primary ``.blend`` retains original procedural shaders while the exported ``.glb`` gets
    real glTF-compatible PBR image textures.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    res = max(32, int(bake_resolution))
    spp = max(1, int(samples))
    scene = bpy_mod.context.scene
    view_layer = bpy_mod.context.view_layer

    # Discover (material, mesh) pairs needing procedural bake
    mat_to_mesh: dict[str, tuple[Any, Any]] = {}
    for mesh in list(bpy_mod.data.meshes):
        if len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
            continue
        for mat in mesh.materials:
            if mat is not None and mat.name not in mat_to_mesh and material_needs_procedural_bake(mat):
                mat_to_mesh[mat.name] = (mat, mesh)

    if not mat_to_mesh:
        return {"baked_materials": [], "uv_created_meshes": [], "resolution": res, "samples": spp}

    # Save scene & selection state
    prev_engine = scene.render.engine
    prev_device = getattr(scene.cycles, "device", "CPU") if hasattr(scene, "cycles") else "CPU"
    prev_samples = int(getattr(scene.cycles, "samples", 16)) if hasattr(scene, "cycles") else 16
    prev_denoise = bool(getattr(scene.cycles, "use_denoising", False)) if hasattr(scene, "cycles") else False
    prev_bake_direct = bool(scene.render.bake.use_pass_direct)
    prev_bake_indirect = bool(scene.render.bake.use_pass_indirect)
    prev_bake_color = bool(scene.render.bake.use_pass_color)
    prev_bake_margin = int(scene.render.bake.margin)
    prev_active = view_layer.objects.active
    prev_selected = [o for o in scene.objects if o.select_get()]

    baked_materials: list[str] = []
    uv_created_meshes: list[str] = []

    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = spp
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = False

        scene.render.bake.use_pass_direct = False
        scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True
        scene.render.bake.margin = 4

        for mat_name, (mat, mesh) in mat_to_mesh.items():
            if ensure_non_overlapping_uv_layer(mesh):
                uv_created_meshes.append(mesh.name)

            # Create a temporary proxy object linked directly to scene.collection so baking works
            # even when the mesh lives only inside a Collection Instance.
            temp_obj = bpy_mod.data.objects.new(f"__omniforge_bake_proxy_{mat_name}", mesh)
            scene.collection.objects.link(temp_obj)
            try:
                for o in scene.objects:
                    o.select_set(False)
                temp_obj.hide_viewport = False
                temp_obj.hide_render = False
                temp_obj.select_set(True)
                view_layer.objects.active = temp_obj
                view_layer.update()

                nt = mat.node_tree
                principled = _find_principled_node(nt)
                metallic_inp = principled.inputs.get("Metallic") if principled is not None else None
                ior_inp = principled.inputs.get("IOR") if principled is not None else None
                alpha_inp = principled.inputs.get("Alpha") if principled is not None else None

                saved_metallic = (
                    float(metallic_inp.default_value)
                    if metallic_inp is not None and not metallic_inp.is_linked
                    else 0.0
                )
                saved_ior = (
                    float(ior_inp.default_value)
                    if ior_inp is not None and not ior_inp.is_linked
                    else 1.5
                )
                saved_alpha = (
                    float(alpha_inp.default_value)
                    if alpha_inp is not None and not alpha_inp.is_linked
                    else 1.0
                )

                diffuse_img = bpy_mod.data.images.new(
                    f"__bake_{mat_name}_basecolor",
                    width=res,
                    height=res,
                    alpha=False,
                )
                rough_img = bpy_mod.data.images.new(
                    f"__bake_{mat_name}_roughness",
                    width=res,
                    height=res,
                    alpha=False,
                )
                if hasattr(rough_img, "colorspace_settings"):
                    rough_img.colorspace_settings.name = "Non-Color"

                bake_node = nt.nodes.new("ShaderNodeTexImage")
                bake_node.name = "__omniforge_bake_target"
                for n in nt.nodes:
                    n.select = False
                bake_node.select = True
                nt.nodes.active = bake_node

                # 1. Bake DIFFUSE color-only (temporarily zero Metallic if non-zero so metals don't bake black)
                if metallic_inp is not None and not metallic_inp.is_linked and saved_metallic > 0.0:
                    metallic_inp.default_value = 0.0
                bake_node.image = diffuse_img
                bpy_mod.ops.object.bake(type="DIFFUSE")
                if metallic_inp is not None and not metallic_inp.is_linked and saved_metallic > 0.0:
                    metallic_inp.default_value = saved_metallic

                # 2. Bake ROUGHNESS
                bake_node.image = rough_img
                bpy_mod.ops.object.bake(type="ROUGHNESS")

                diffuse_img.pack()
                rough_img.pack()

                _switch_material_to_baked_pbr(
                    mat,
                    diffuse_img,
                    rough_img,
                    metallic_val=saved_metallic,
                    ior_val=saved_ior,
                    alpha_val=saved_alpha,
                )
                baked_materials.append(mat_name)
            finally:
                bpy_mod.data.objects.remove(temp_obj, do_unlink=True)
    finally:
        scene.render.engine = prev_engine
        if hasattr(scene, "cycles"):
            scene.cycles.device = prev_device
            scene.cycles.samples = prev_samples
            if hasattr(scene.cycles, "use_denoising"):
                scene.cycles.use_denoising = prev_denoise
        scene.render.bake.use_pass_direct = prev_bake_direct
        scene.render.bake.use_pass_indirect = prev_bake_indirect
        scene.render.bake.use_pass_color = prev_bake_color
        scene.render.bake.margin = prev_bake_margin

        for o in scene.objects:
            o.select_set(o in prev_selected)
        if prev_active is not None and prev_active.name in scene.objects:
            view_layer.objects.active = prev_active
        view_layer.update()
        purge_orphans(bpy_mod=bpy_mod)

    return {
        "baked_materials": baked_materials,
        "uv_created_meshes": uv_created_meshes,
        "resolution": res,
        "samples": spp,
    }
