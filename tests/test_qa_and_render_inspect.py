"""Tests for automated QA checks (all 4 sockets) and kernel render_inspect."""

from __future__ import annotations

import json
import math
from pathlib import Path

import bmesh
import bpy

from omniforge_core.compat.compat_53 import (
    configure_compositor_file_output,
    get_compositor_node_tree,
)
from omniforge_core.qa.checks import (
    check_data_table,
    check_export_bundle,
    check_mesh_or_collection,
)
from omniforge_core.qa.render_inspect import render_inspect
from omniforge_core.sandbox.worker import write_sha256_manifest


def test_qa_detects_nan_and_non_manifold():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("forge::step::qa_bad")
    bpy.context.scene.collection.children.link(col)

    # Open plane (non-manifold)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    mesh = bpy.data.meshes.new("open_plane")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("open_plane_obj", mesh)
    obj["forge_role"] = "render_primary"
    col.objects.link(obj)

    res_ok = check_mesh_or_collection(col, socket="mesh", printable_cad=False)
    assert res_ok.passed is True

    res_cad = check_mesh_or_collection(col, socket="mesh", printable_cad=True)
    assert res_cad.passed is False
    assert any("non-manifold" in e for e in res_cad.errors)

    # Inject NaN vertex
    mesh.vertices[0].co.x = math.nan
    res_nan = check_mesh_or_collection(col, socket="mesh", printable_cad=False)
    assert res_nan.passed is False
    assert any("NaN/Inf" in e for e in res_nan.errors)


def test_qa_data_table_and_export_bundle(tmp_path: Path):
    tbl = tmp_path / "bom.json"
    tbl.write_text(json.dumps({"district": "a", "floors": 4}), encoding="utf-8")
    assert check_data_table(tbl, required_keys=("district", "floors")).passed is True
    assert check_data_table(tbl, required_keys=("missing_key",)).passed is False

    export_dir = tmp_path / "bundle"
    export_dir.mkdir()
    artifact = export_dir / "asset.txt"
    artifact.write_text("omniforge-payload", encoding="utf-8")
    manifest = write_sha256_manifest(export_dir, [artifact])

    assert check_export_bundle(export_dir, manifest).passed is True

    # Tamper artifact to verify SHA-256 detection
    artifact.write_text("tampered", encoding="utf-8")
    tampered = check_export_bundle(export_dir, manifest)
    assert tampered.passed is False
    assert any("SHA-256 mismatch" in e for e in tampered.errors)


def test_render_inspect_mutes_file_output_and_hides_helpers(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("forge::step::inspect_test")
    scene.collection.children.link(col)

    # Primary cube
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.5)
    m = bpy.data.meshes.new("cube_m")
    bm.to_mesh(m)
    bm.free()
    cube = bpy.data.objects.new("primary_cube", m)
    cube["forge_role"] = "render_primary"
    col.objects.link(cube)

    # Helper proxy that starts unhidden to prove render_inspect hides it during render
    hm = bpy.data.meshes.new("helper_m")
    bm2 = bmesh.new()
    bmesh.ops.create_cube(bm2, size=2.0)
    bm2.to_mesh(hm)
    bm2.free()
    helper = bpy.data.objects.new("helper_box", hm)
    helper["forge_role"] = "collision_proxy"
    helper.hide_render = False
    col.objects.link(helper)

    # Add CompositorNodeOutputFile pointing to a forbidden dir (must remain empty)
    forbidden_dir = tmp_path / "should_stay_empty"
    forbidden_dir.mkdir()
    tree = get_compositor_node_tree(scene, bpy_mod=bpy, create=True)
    out_node = tree.nodes.new("CompositorNodeOutputFile")
    configure_compositor_file_output(out_node, forbidden_dir, "leaked_")
    out_node.mute = False

    # Workbench hero_shot
    wb_res = render_inspect(
        tmp_path / "wb",
        mode="hero_shot",
        engine="BLENDER_WORKBENCH",
        resolution=(128, 128),
        target_collection=col,
        bpy_mod=bpy,
    )
    assert len(wb_res.image_paths) == 1
    assert wb_res.image_paths[0].is_file()
    assert wb_res.image_paths[0].stat().st_size > 0
    assert wb_res.muted_output_nodes == 1
    assert wb_res.hidden_helper_objects == 1
    assert list(forbidden_dir.iterdir()) == []
    assert out_node.mute is False  # Restored cleanly

    # Cycles CPU top_down
    cyc_res = render_inspect(
        tmp_path / "cyc",
        mode="top_down",
        engine="CYCLES",
        resolution=(96, 96),
        samples=4,
        use_denoising=False,
        target_collection=col,
        bpy_mod=bpy,
    )
    assert len(cyc_res.image_paths) == 1
    assert cyc_res.image_paths[0].is_file()
    assert cyc_res.image_paths[0].stat().st_size > 0
