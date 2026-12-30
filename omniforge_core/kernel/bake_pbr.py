"""Non-destructive Cycles procedural PBR baker for glTF/GLB export in Blender 5.3.1."""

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


def _assign_baked_material_to_object(orig_obj, orig_mat, target_mat, *, shared_mesh: bool) -> None:
    """Replace orig_mat with target_mat on orig_obj (OBJECT-linked if mesh data is shared)."""
    for slot in orig_obj.material_slots:
        if slot.material == orig_mat:
            if shared_mesh:
                slot.link = "OBJECT"
                slot.material = target_mat
            else:
                slot.material = target_mat


def _bake_single_object_material(
    bpy_mod,
    scene,
    view_layer,
    *,
    orig_obj,
    target_mat,
    bake_label: str,
    res: int,
) -> None:
    """Bake DIFFUSE + ROUGHNESS for target_mat on a proxy copy of orig_obj preserving matrix_world."""
    temp_obj = bpy_mod.data.objects.new(f"__omniforge_bake_proxy_{bake_label}", orig_obj.data)
    temp_obj.matrix_world = orig_obj.matrix_world.copy()
    scene.collection.objects.link(temp_obj)
    try:
        # Mirror any OBJECT-linked material slots onto temp_obj so Cycles sees target_mat
        for idx, src_slot in enumerate(orig_obj.material_slots):
            if idx < len(temp_obj.material_slots):
                dst_slot = temp_obj.material_slots[idx]
                dst_slot.link = src_slot.link
                dst_slot.material = src_slot.material

        for o in scene.objects:
            o.select_set(False)
        temp_obj.hide_viewport = False
        temp_obj.hide_render = False
        temp_obj.select_set(True)
        view_layer.objects.active = temp_obj
        view_layer.update()

        nt = target_mat.node_tree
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
            f"__bake_{bake_label}_basecolor",
            width=res,
            height=res,
            alpha=False,
        )
        rough_img = bpy_mod.data.images.new(
            f"__bake_{bake_label}_roughness",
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
            target_mat,
            diffuse_img,
            rough_img,
            metallic_val=saved_metallic,
            ior_val=saved_ior,
            alpha_val=saved_alpha,
        )
    finally:
        bpy_mod.data.objects.remove(temp_obj, do_unlink=True)


def bake_procedural_materials_for_glb(
    bake_resolution: int = 256,
    samples: int = 8,
    bpy_mod=None,
) -> dict[str, Any]:
    """Bake procedural materials (Noise/Voronoi/Brick/Wave/Musgrave) into packed DIFFUSE + ROUGHNESS maps.

    Guarantees that every mesh object sharing a procedural material gets a valid non-overlapping
    UV layer and is baked with its own ``matrix_world`` (creating per-mesh baked material copies
    when 2+ objects share a procedural material so world/object coordinates stay accurate).
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    res = max(32, int(bake_resolution))
    spp = max(1, int(samples))
    scene = bpy_mod.context.scene
    view_layer = bpy_mod.context.view_layer

    # Discover all (material -> [mesh_objects]) pairs needing procedural bake
    mat_to_objs: dict[str, tuple[Any, list[Any]]] = {}
    mesh_user_counts: dict[str, int] = {}
    for obj in list(bpy_mod.data.objects):
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        if len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
            continue
        mesh_user_counts[mesh.name] = mesh_user_counts.get(mesh.name, 0) + 1
        seen_for_obj: set[str] = set()
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen_for_obj:
                continue
            if material_needs_procedural_bake(mat):
                seen_for_obj.add(mat.name)
                if mat.name not in mat_to_objs:
                    mat_to_objs[mat.name] = (mat, [])
                mat_to_objs[mat.name][1].append(obj)

    if not mat_to_objs:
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
    uv_checked_meshes: set[str] = set()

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

        for mat_name, (orig_mat, objs) in mat_to_objs.items():
            # Guarantee UV layer on EVERY mesh using this procedural material
            for orig_obj in objs:
                mesh = orig_obj.data
                if mesh.name not in uv_checked_meshes:
                    uv_checked_meshes.add(mesh.name)
                    if ensure_non_overlapping_uv_layer(mesh):
                        uv_created_meshes.append(mesh.name)

            if len(objs) == 1:
                _bake_single_object_material(
                    bpy_mod,
                    scene,
                    view_layer,
                    orig_obj=objs[0],
                    target_mat=orig_mat,
                    bake_label=mat_name,
                    res=res,
                )
                baked_materials.append(mat_name)
            else:
                # Multiple objects share this procedural material: bake a dedicated per-object copy
                # with each object's exact matrix_world so procedural coordinates & UVs never clash.
                for idx, orig_obj in enumerate(objs):
                    per_obj_mat = orig_mat.copy()
                    per_obj_mat.name = f"{mat_name}__baked_{idx}_{orig_obj.name}"
                    shared_mesh = mesh_user_counts.get(orig_obj.data.name, 1) > 1
                    _assign_baked_material_to_object(
                        orig_obj,
                        orig_mat,
                        per_obj_mat,
                        shared_mesh=shared_mesh,
                    )
                    _bake_single_object_material(
                        bpy_mod,
                        scene,
                        view_layer,
                        orig_obj=orig_obj,
                        target_mat=per_obj_mat,
                        bake_label=per_obj_mat.name,
                        res=res,
                    )
                    baked_materials.append(per_obj_mat.name)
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
