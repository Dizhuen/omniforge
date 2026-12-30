"""Live bpy==5.3.1 tests for Phase 3A Block 3 (CC0 fetcher/normalizer) and Block 4 (render profile & PBR bake)."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bpy
import bmesh
import numpy as np
import pytest

from omniforge_core.assets import (
    AssetNormalizationError,
    PolyHavenFetcher,
    normalize_and_pack_asset_blend,
)
from omniforge_core.compat.compat_53 import save_atomic_compressed_blend
from omniforge_core.kernel.bake_pbr import ensure_non_overlapping_uv_layer
from omniforge_core.kernel.playbooks import build_default_playbook
from omniforge_core.kernel.runner import ForgeRunner
from omniforge_core.kernel.stage_gate import (
    FinalRenderProfile,
    StageGateMachine,
    export_assembled_scene_glb,
)
from omniforge_core.qa.checks import compute_object_world_aabb
from omniforge_core.qa.render_inspect import render_inspect


def _create_sample_glb(glb_path: Path) -> Path:
    """Create a real 2.0m-tall textured GLB off-origin at (3.0, -2.0, 0.5) with a packed 16x16 PNG."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("ChairMesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x = v.co.x * 0.8 + 3.0
            v.co.y = v.co.y * 0.8 - 2.0
            v.co.z = (v.co.z + 0.5) * 2.0 + 0.5  # z in [0.5, 2.5], height = 2.0m
        bm.to_mesh(mesh)
    finally:
        bm.free()

    ensure_non_overlapping_uv_layer(mesh)

    # Create a real 16x16 checkerboard PNG texture and pack it into the GLB
    tex_img = bpy.data.images.new("ChairWoodAlbedo", width=16, height=16, alpha=False)
    pixels = np.zeros((16, 16, 4), dtype=np.float32)
    for y in range(16):
        for x in range(16):
            if (x // 4 + y // 4) % 2 == 0:
                pixels[y, x] = (0.55, 0.34, 0.16, 1.0)
            else:
                pixels[y, x] = (0.35, 0.20, 0.09, 1.0)
    tex_img.pixels[:] = pixels.ravel().tolist()
    tex_img.pack()

    mat = bpy.data.materials.new("ChairWood")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = tex_img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("ChairObj", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()

    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", use_selection=False)
    assert glb_path.is_file() and glb_path.stat().st_size > 0
    return glb_path


def test_polyhaven_fetcher_offline_http_cache_manifest_and_normalize(tmp_path: Path):
    """Offline ThreadingHTTPServer Poly Haven API test: 8k guard, download, cache hit, manifest, normalize."""
    sample_glb = _create_sample_glb(tmp_path / "server_chair_1k.glb")
    glb_bytes = sample_glb.read_bytes()
    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    fake_hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x80"

    request_counter = {"count": 0}
    counter_lock = threading.Lock()
    server_holder: dict[str, str] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            with counter_lock:
                request_counter["count"] += 1
            base = server_holder["base_url"]
            if self.path == "/files/wooden_chair":
                payload = json.dumps(
                    {
                        "gltf": {
                            "1k": {
                                "glb": {
                                    "url": f"{base}/dl/wooden_chair_1k.glb",
                                    "size": len(glb_bytes),
                                }
                            }
                        }
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/dl/wooden_chair_1k.glb":
                self.send_response(200)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("Content-Length", str(len(glb_bytes)))
                self.end_headers()
                self.wfile.write(glb_bytes)
            elif self.path == "/files/oak_wood":
                payload = json.dumps(
                    {
                        "Diffuse": {"1k": {"png": {"url": f"{base}/dl/oak_diff_1k.png"}}},
                        "Roughness": {"1k": {"png": {"url": f"{base}/dl/oak_rough_1k.png"}}},
                        "nor_gl": {"1k": {"png": {"url": f"{base}/dl/oak_nor_1k.png"}}},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.startswith("/dl/oak_"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(fake_png)))
                self.end_headers()
                self.wfile.write(fake_png)
            elif self.path == "/files/studio_small":
                payload = json.dumps(
                    {"hdri": {"2k": {"hdr": {"url": f"{base}/dl/studio_2k.hdr"}}}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/dl/studio_2k.hdr":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(fake_hdr)))
                self.end_headers()
                self.wfile.write(fake_hdr)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    server_holder["base_url"] = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        fetcher = PolyHavenFetcher(tmp_path / "cache", api_base_url=server_holder["base_url"])

        # 1. Fail-closed resolution guard: 4k / 8k must raise ValueError without touching network
        with pytest.raises(ValueError, match="VM OOM guard"):
            fetcher.fetch_model("wooden_chair", resolution="8k")
        with pytest.raises(ValueError, match="VM OOM guard"):
            fetcher.fetch_hdri("studio_small", resolution="4k")
        assert request_counter["count"] == 0

        # 2. Real download + sources_manifest.json verification
        res1 = fetcher.fetch_model("wooden_chair", resolution="1k")
        assert res1["cache_hit"] is False
        assert Path(res1["primary_path"]).is_file()
        reqs_after_first = request_counter["count"]
        assert reqs_after_first == 2  # /files/wooden_chair + /dl/wooden_chair_1k.glb

        verify = fetcher.verify_manifest()
        assert verify["ok"] is True and verify["verified_count"] == 1

        # 3. Cache hit on 2nd call: HTTP request counter MUST NOT grow
        res2 = fetcher.fetch_model("wooden_chair", resolution="1k")
        assert res2["cache_hit"] is True
        assert request_counter["count"] == reqs_after_first

        # 4. Also verify fetch_texture and fetch_hdri + manifest
        tex_res = fetcher.fetch_texture("oak_wood", resolution="1k", preferred_ext="png")
        assert set(tex_res["maps"].keys()) == {"Diffuse", "Roughness", "Normal"}
        hdri_res = fetcher.fetch_hdri("studio_small", resolution="2k", preferred_ext="hdr")
        assert Path(hdri_res["primary_path"]).is_file()
        verify_all = fetcher.verify_manifest()
        assert verify_all["ok"] is True and verify_all["verified_count"] == 5

        # 5. Normalize and pack .glb into .blend with target_height_m=1.5 and min_z=0.0
        out_blend = tmp_path / "normalized_chair.blend"
        norm_meta = normalize_and_pack_asset_blend(
            res1["primary_path"],
            out_blend,
            asset_name="wooden_chair",
            target_height_m=1.5,
            bpy_mod=bpy,
        )
        assert Path(norm_meta["blend_path"]).is_file()
        assert abs(norm_meta["height_m"] - 1.5) < 1e-3
        assert abs(norm_meta["bounds_min"][2]) < 1e-4
        assert norm_meta["image_count"] >= 1, f"Expected >= 1 packed texture image, got {norm_meta}"

        # Re-open saved .blend and verify asset marking, packed image, and exact AABB
        bpy.ops.wm.open_mainfile(filepath=str(out_blend))
        packed_imgs = [img for img in bpy.data.images if img.type == "IMAGE"]
        assert len(packed_imgs) >= 1
        assert all(img.packed_file is not None and int(img.size[0]) == 16 and int(img.size[1]) == 16 for img in packed_imgs)

        col = bpy.data.collections.get("asset::wooden_chair")
        assert col is not None
        assert col.asset_data is not None
        mesh_objs = [o for o in col.all_objects if o.type == "MESH"]
        assert len(mesh_objs) >= 1
        aabb = compute_object_world_aabb(mesh_objs[0])
        assert aabb is not None
        (min_x, min_y, min_z), (max_x, max_y, max_z) = aabb
        assert abs(min_z) < 1e-4
        assert abs((min_x + max_x) * 0.5) < 1e-4
        assert abs((min_y + max_y) * 0.5) < 1e-4
        assert abs((max_z - min_z) - 1.5) < 1e-3
    finally:
        server.shutdown()
        server.server_close()


def test_normalizer_fail_closed_on_zero_size_image(tmp_path: Path):
    """Fail-closed check: any non-system 0x0 image in bpy.data.images raises AssetNormalizationError."""
    broken_src = tmp_path / "broken_tex_asset.blend"
    bpy.ops.wm.read_factory_settings(use_empty=True)

    mesh = bpy.data.meshes.new("BrokenTexMesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
    finally:
        bm.free()

    # Create a material referencing a broken 0x0 image pointing to a non-existent path
    mat = bpy.data.materials.new("BrokenTexMat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    broken_img = bpy.data.images.new("MissingTexture", width=1, height=1)
    broken_img.filepath = str(tmp_path / "does_not_exist_pink.png")
    broken_img.source = "FILE"
    broken_img.reload()
    assert tuple(broken_img.size) == (0, 0)
    tex_node.image = broken_img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("BrokenTexObj", mesh)
    bpy.context.scene.collection.objects.link(obj)
    save_atomic_compressed_blend(broken_src, bpy_mod=bpy)

    with pytest.raises(AssetNormalizationError, match="0x0|broken|pack"):
        normalize_and_pack_asset_blend(
            broken_src,
            tmp_path / "should_not_exist.blend",
            asset_name="broken_prop",
            bpy_mod=bpy,
        )


def test_polish_export_final_render_profile_and_render_inspect_restore(tmp_path: Path):
    """render_inspect restores Cycles settings; POLISH_EXPORT persists FinalRenderProfile with AUTO device."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Create a simple cube + light
    mesh = bpy.data.meshes.new("HeroCube")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("HeroCube", mesh)
    obj.location.z = 0.5
    obj["forge_role"] = "render_primary"
    scene.collection.objects.link(obj)

    # Set high-quality Cycles settings BEFORE calling render_inspect
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True

    render_inspect(
        tmp_path / "inspect_out",
        mode="hero_shot",
        engine="CYCLES",
        resolution=(128, 128),
        samples=4,
        use_denoising=False,
        bpy_mod=bpy,
    )

    # Verify render_inspect restored Cycles settings completely
    assert scene.render.engine == "CYCLES"
    assert (scene.render.resolution_x, scene.render.resolution_y) == (1280, 720)
    assert scene.cycles.samples == 96
    assert scene.cycles.use_denoising is True

    # Now test StageGateMachine POLISH_EXPORT applying FinalRenderProfile before saving .blend
    forge_dir = tmp_path / "forge_profile"
    fsm = StageGateMachine(forge_dir, playbook=build_default_playbook())
    for prev_st in ("PLAN_BUDGET", "BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING"):
        fsm.stage_statuses[prev_st] = "PASSED"

    profile = FinalRenderProfile(
        engine="CYCLES",
        resolution=(1024, 680),
        samples=64,
        use_denoising=True,
        denoising_input_passes="RGB_ALBEDO_NORMAL",
        use_adaptive_sampling=True,
        view_transform="AgX",
        look="AgX - Medium High Contrast",
        exposure=0.15,
        device_preference="AUTO",
    )
    final_blend = forge_dir / "exports" / "scene_final.blend"
    runner = ForgeRunner(forge_dir)

    # Deliberately dirty the scene with draft contact-sheet settings before POLISH_EXPORT
    scene.render.resolution_x = 256
    scene.render.resolution_y = 256
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    rec = fsm.run_stage(
        "POLISH_EXPORT",
        [],
        runner=runner,
        bpy_mod=bpy,
        save_final_blend_path=final_blend,
        final_render_profile=profile,
    )
    assert rec.ok is True
    assert final_blend.is_file()

    # Re-open saved .blend and verify persisted FinalRenderProfile
    bpy.ops.wm.open_mainfile(filepath=str(final_blend))
    reopened = bpy.context.scene
    assert reopened.render.engine == "CYCLES"
    assert reopened.cycles.device in ("CPU", "GPU")
    assert reopened.render.resolution_x == 1024
    assert reopened.render.resolution_y == 680
    assert reopened.cycles.samples == 64
    assert reopened.cycles.use_denoising is True
    assert reopened.cycles.use_adaptive_sampling is True
    assert reopened.view_settings.view_transform == "AgX"
    assert reopened.view_settings.look == "AgX - Medium High Contrast"
    assert abs(reopened.view_settings.exposure - 0.15) < 1e-4


def _build_procedural_brick_material(name: str):
    """Build an 8-node procedural shader: TexCoord -> Mapping -> TEX_BRICK + TEX_NOISE -> Mix -> Principled BSDF."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Color1"].default_value = (0.65, 0.16, 0.08, 1.0)
    brick.inputs["Color2"].default_value = (0.35, 0.09, 0.05, 1.0)
    brick.inputs["Mortar"].default_value = (0.85, 0.83, 0.78, 1.0)
    brick.inputs["Scale"].default_value = 4.0
    brick.inputs["Mortar Size"].default_value = 0.04

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 4.0

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["Factor"].default_value = 0.25

    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.inputs["To Min"].default_value = 0.35
    map_range.inputs["To Max"].default_value = 0.90

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(noise.outputs["Color"], mix_col.inputs["B"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], map_range.inputs["Value"])
    nt.links.new(map_range.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    assert len(nt.nodes) == 8
    return mat


def test_procedural_pbr_bake_non_destructive_and_glb_textured(tmp_path: Path):
    """Procedural object without UV (8-node TEX_BRICK+TEX_NOISE) bakes to textured GLB non-destructively."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Create a cube with ZERO UV layers
    mesh = bpy.data.meshes.new("BrickWallMesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=2.0)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    assert len(mesh.uv_layers) == 0

    mat = _build_procedural_brick_material("ProceduralBrickMat")
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("BrickWallObj", mesh)
    obj["forge_role"] = "render_primary"
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()

    # Export .glb with bake_procedural_pbr=True and save .blend afterwards to verify non-destructiveness
    glb_path = tmp_path / "procedural_brick_baked.glb"
    export_assembled_scene_glb(
        glb_path,
        bake_procedural_pbr=True,
        bake_resolution=256,
        bake_samples=8,
        bpy_mod=bpy,
    )
    assert glb_path.is_file() and glb_path.stat().st_size > 0

    # Verify in-memory scene & saved .blend still have original untouched procedural nodes!
    saved_blend = tmp_path / "procedural_brick_original.blend"
    save_atomic_compressed_blend(saved_blend, bpy_mod=bpy)
    bpy.ops.wm.open_mainfile(filepath=str(saved_blend))
    orig_mat = bpy.data.materials.get("ProceduralBrickMat")
    assert orig_mat is not None
    orig_node_types = {n.type for n in orig_mat.node_tree.nodes}
    assert "TEX_BRICK" in orig_node_types
    assert "TEX_NOISE" in orig_node_types
    assert "TEX_IMAGE" not in orig_node_types

    # Import exported .glb into a clean scene and inspect the baked TEX_IMAGE
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    baked_images = []
    for m in bpy.data.materials:
        if m.node_tree is None:
            continue
        for node in m.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                baked_images.append(node.image)

    assert len(baked_images) >= 1, "Expected at least one baked TEX_IMAGE in re-imported .glb"

    max_luma_std = 0.0
    for img in baked_images:
        w, h = int(img.size[0]), int(img.size[1])
        assert w > 0 and h > 0
        px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        luma = 0.2126 * px[:, :, 0] + 0.7152 * px[:, :, 1] + 0.0722 * px[:, :, 2]
        luma_std = float(np.std(luma))
        if luma_std > max_luma_std:
            max_luma_std = luma_std

    assert max_luma_std > 0.005, f"Baked texture looks flat/empty (max_luma_std={max_luma_std:.6f})"


def test_procedural_pbr_bake_multi_mesh_shared_material_and_matrix_world(tmp_path: Path):
    """2 distinct UV-less meshes sharing one procedural material (one shifted/rotated) both get UVs & baked textures."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    shared_mat = _build_procedural_brick_material("SharedBrickMat")

    # Mesh 1: cube at origin, 0 UV layers
    mesh_a = bpy.data.meshes.new("WallMesh_A")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.8)
        bm.to_mesh(mesh_a)
    finally:
        bm.free()
    assert len(mesh_a.uv_layers) == 0
    mesh_a.materials.append(shared_mat)
    obj_a = bpy.data.objects.new("WallObj_A", mesh_a)
    obj_a["forge_role"] = "render_primary"
    scene.collection.objects.link(obj_a)

    # Mesh 2: distinct prism/box shifted & rotated (matrix_world != Identity), 0 UV layers
    mesh_b = bpy.data.meshes.new("PillarMesh_B")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.6, radius2=0.5, depth=2.2)
        bm.to_mesh(mesh_b)
    finally:
        bm.free()
    assert len(mesh_b.uv_layers) == 0
    mesh_b.materials.append(shared_mat)
    obj_b = bpy.data.objects.new("PillarObj_B", mesh_b)
    obj_b.location = (4.5, -2.0, 1.1)
    obj_b.rotation_euler = (0.0, math.radians(15.0), math.radians(42.0))
    obj_b["forge_role"] = "render_primary"
    scene.collection.objects.link(obj_b)
    bpy.context.view_layer.update()

    glb_path = tmp_path / "multi_mesh_shared_brick.glb"
    export_assembled_scene_glb(
        glb_path,
        bake_procedural_pbr=True,
        bake_resolution=128,
        bake_samples=4,
        bpy_mod=bpy,
    )
    assert glb_path.is_file() and glb_path.stat().st_size > 0

    # Re-import .glb and assert BOTH meshes have non-empty UVs and textured materials with luma_std > 0.005
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    reimp_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.data is not None]
    assert len(reimp_meshes) == 2, f"Expected 2 meshes after GLB import, got {[o.name for o in reimp_meshes]}"

    for obj in reimp_meshes:
        assert len(obj.data.uv_layers) >= 1, f"Mesh {obj.name!r} has 0 UV layers after multi-mesh bake!"
        tex_imgs = []
        for slot in obj.material_slots:
            if slot.material is not None and slot.material.node_tree is not None:
                for node in slot.material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        tex_imgs.append(node.image)
        assert len(tex_imgs) >= 1, f"Mesh {obj.name!r} has no baked TEX_IMAGE after multi-mesh bake!"
        best_std = 0.0
        for img in tex_imgs:
            w, h = int(img.size[0]), int(img.size[1])
            assert w > 0 and h > 0
            px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
            luma = 0.2126 * px[:, :, 0] + 0.7152 * px[:, :, 1] + 0.0722 * px[:, :, 2]
            best_std = max(best_std, float(np.std(luma)))
        assert best_std > 0.005, f"Mesh {obj.name!r} baked texture looks flat (luma_std={best_std:.6f})"
