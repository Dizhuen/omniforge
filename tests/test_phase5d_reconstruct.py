"""Phase 5D live bpy==5.3.1 tests for universal 2D-to-3D mathematical reconstruction."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
import pytest

from omniforge_core.geometry import (
    OrthoSilhouetteView,
    SDFMemoryGuardError,
    compute_2d_mask_sdf,
    project_relief_onto_mesh,
    reconstruct_heightfield_relief,
    reconstruct_visual_hull,
)
from omniforge_core.qa.checks import check_mesh_or_collection
from omniforge_core.textures.forge import write_png_rgba

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_volume_and_manifold(obj: bpy.types.Object) -> tuple[float, int]:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        vol = float(abs(bm.calc_volume(signed=True)))
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        return vol, non_manifold
    finally:
        bm.free()


def _make_mask_rgba(mask: np.ndarray, *, fg_rgb=(0.8, 0.8, 0.8)) -> np.ndarray:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[mask, 0] = fg_rgb[0]
    rgba[mask, 1] = fg_rgb[1]
    rgba[mask, 2] = fg_rgb[2]
    rgba[mask, 3] = 1.0
    return rgba


def _make_gaussian_height_rgba(size: int = 128, *, sigma: float = 0.25) -> np.ndarray:
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    r2 = xx * xx + yy * yy
    g = np.exp(-0.5 * r2 / (sigma * sigma)).astype(np.float32)
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[:, :, 0] = g
    rgba[:, :, 1] = g
    rgba[:, :, 2] = g
    rgba[:, :, 3] = 1.0
    return rgba


def _make_star_mask(size: int = 128, *, r_outer: float = 0.42, r_inner: float = 0.20, points: int = 5) -> np.ndarray:
    coords = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    r = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    r_bound = r_inner + (r_outer - r_inner) * 0.5 * (1.0 + np.cos(points * theta))
    return r <= r_bound


# ---------------------------------------------------------------------------
# 1. Vectorized 2D Mask SDF Accuracy & Performance
# ---------------------------------------------------------------------------


def test_compute_2d_mask_sdf_circle_accuracy_and_speed() -> None:
    size = 128
    cx, cy, radius = 64.0, 64.0, 36.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    analytic = np.hypot(xx - cx, yy - cy) - radius
    mask = analytic <= 0.0

    t0 = time.perf_counter()
    sdf = compute_2d_mask_sdf(mask, pixel_size=1.0)
    elapsed = time.perf_counter() - t0

    assert sdf.shape == (size, size)
    assert sdf.dtype == np.float32
    assert elapsed < 0.15, f"2D SDF too slow: {elapsed:.4f}s (expected < 0.15s)"

    # Verify accuracy at center, boundary band, and globally
    center_err = abs(float(sdf[int(cy), int(cx)]) - float(analytic[int(cy), int(cx)]))
    assert center_err < 1.5, f"Center SDF error={center_err:.3f}px"

    boundary = np.abs(analytic) <= 2.0
    boundary_err = float(np.max(np.abs(sdf[boundary] - analytic[boundary])))
    assert boundary_err < 1.5, f"Boundary SDF max error={boundary_err:.3f}px"

    global_err = float(np.max(np.abs(sdf - analytic)))
    assert global_err < 1.5, f"Global SDF max error={global_err:.3f}px"

    # Pixel-size scaling check
    sdf_m = compute_2d_mask_sdf(mask, pixel_size=0.01)
    assert np.allclose(sdf_m, sdf * 0.01, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Multi-View Visual Hull Carving (3-view cylinder, 2-view auto-align, guard)
# ---------------------------------------------------------------------------


def test_reconstruct_visual_hull_cylinder_auto_align_and_guards(tmp_path: Path) -> None:
    _reset_scene()
    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # 2A) 3 views: front square + side square + top circle => closed cylinder (r=0.5, h=1.0)
    sq_mask = (xx >= 24) & (xx < 104) & (yy >= 24) & (yy < 104)  # 80x80 centered
    circ_mask = np.hypot(xx - 63.5, yy - 63.5) <= 40.0  # diameter 80 centered

    front_png = write_png_rgba(tmp_path / "cyl_front.png", _make_mask_rgba(sq_mask))
    side_png = write_png_rgba(tmp_path / "cyl_side.png", _make_mask_rgba(sq_mask))
    top_png = write_png_rgba(tmp_path / "cyl_top.png", _make_mask_rgba(circ_mask))

    rep = reconstruct_visual_hull(
        [
            OrthoSilhouetteView(front_png, view_axis="-Y"),
            OrthoSilhouetteView(side_png, view_axis="+X"),
            OrthoSilhouetteView(top_png, view_axis="+Z"),
        ],
        name="HullCylinder",
        target_height_m=1.0,
        voxel_size=0.025,
        auto_align=True,
        smooth_iterations=1,
        bpy_mod=bpy,
    )
    assert rep["ok"] is True
    assert rep["view_count"] == 3
    assert rep["is_watertight_manifold"] is True
    assert rep["non_manifold_edges"] == 0
    assert rep["verts"] > 200
    assert rep["polys"] > 200

    obj = bpy.data.objects[rep["object_name"]]
    assert obj["forge_role"] == "render_primary"
    vol, nm = _mesh_volume_and_manifold(obj)
    assert nm == 0
    expected_vol = math.pi * (0.5 ** 2) * 1.0
    rel_vol_err = abs(vol - expected_vol) / expected_vol
    assert rel_vol_err <= 0.08, f"Cylinder volume {vol:.4f} vs expected {expected_vol:.4f} (err={rel_vol_err:.2%})"

    # Project mesh vertices onto XY grid and verify silhouette IoU >= 0.90 vs top circle
    n_v = len(obj.data.vertices)
    buf = np.empty(n_v * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    v_xyz = buf.reshape((n_v, 3))
    # Rasterize XY projection on a 64x64 grid covering [-0.5, 0.5]^2 via radial envelope
    grid_n = 64
    gx = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32)
    gy = np.linspace(-0.5, 0.5, grid_n, dtype=np.float32)
    gxx, gyy = np.meshgrid(gx, gy, indexing="xy")
    ref_circ = np.hypot(gxx, gyy) <= 0.5
    # Check XY containment using BVH raycast along -Z
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    proj_mask = np.zeros((grid_n, grid_n), dtype=bool)
    z_ray = Vector((0.0, 0.0, -1.0))
    for iy in range(grid_n):
        for ix in range(grid_n):
            loc, _n, _f, _d = bvh.ray_cast(Vector((float(gx[ix]), float(gy[iy]), 2.0)), z_ray, 4.0)
            if loc is not None:
                proj_mask[iy, ix] = True
    inter = int(np.count_nonzero(proj_mask & ref_circ))
    union = int(np.count_nonzero(proj_mask | ref_circ))
    iou = inter / max(union, 1)
    assert iou >= 0.90, f"Top silhouette IoU={iou:.3f} < 0.90"

    # 2B) 2 views with intentional offset & scale mismatch + auto_align=True + extract_bg=True
    _reset_scene()
    off_front = np.hypot(xx - 45.0, yy - 50.0) <= 28.0  # shifted & smaller
    off_side = np.hypot(xx - 82.0, yy - 72.0) <= 38.0   # shifted differently & larger

    # Put off_front on solid magenta background (alpha=1 everywhere) to test extract_bg=True
    rgb_bg = np.zeros((size, size, 4), dtype=np.float32)
    rgb_bg[:, :, 0] = 0.95
    rgb_bg[:, :, 1] = 0.05
    rgb_bg[:, :, 2] = 0.95
    rgb_bg[:, :, 3] = 1.0
    rgb_bg[off_front, :3] = (0.2, 0.6, 0.3)

    f2_png = write_png_rgba(tmp_path / "off_front_bg.png", rgb_bg)
    s2_png = write_png_rgba(tmp_path / "off_side.png", _make_mask_rgba(off_side))

    rep2 = reconstruct_visual_hull(
        [
            OrthoSilhouetteView(f2_png, view_axis="-Y", extract_bg=True),
            OrthoSilhouetteView(s2_png, view_axis="+X"),
        ],
        name="AutoAlignedHull",
        target_height_m=1.4,
        voxel_size=0.04,
        auto_align=True,
        smooth_iterations=1,
        bpy_mod=bpy,
    )
    assert rep2["ok"] is True
    assert rep2["is_watertight_manifold"] is True
    assert rep2["non_manifold_edges"] == 0
    z_extent = rep2["bounds_max"][2] - rep2["bounds_min"][2]
    assert abs(z_extent - 1.4) < 0.15, f"Expected aligned height ~1.4m, got {z_extent:.3f}m"

    # 2C) Fail-closed guards: max_voxels & collinear views
    with pytest.raises(SDFMemoryGuardError):
        reconstruct_visual_hull(
            [
                OrthoSilhouetteView(front_png, view_axis="-Y"),
                OrthoSilhouetteView(side_png, view_axis="+X"),
            ],
            voxel_size=0.005,
            max_voxels=5000,
            bpy_mod=bpy,
        )

    with pytest.raises(ValueError, match="collinear"):
        reconstruct_visual_hull(
            [
                OrthoSilhouetteView(front_png, view_axis="-Y"),
                OrthoSilhouetteView(front_png, view_axis="+Y"),
            ],
            bpy_mod=bpy,
        )


# ---------------------------------------------------------------------------
# 3. Watertight Heightfield Relief (Single/Double-Sided, XZ, Non-Rect Mask)
# ---------------------------------------------------------------------------


def test_reconstruct_heightfield_relief_watertight_and_masked(tmp_path: Path) -> None:
    _reset_scene()
    dome_rgba = _make_gaussian_height_rgba(128, sigma=0.30)
    dome_png = write_png_rgba(tmp_path / "dome.png", dome_rgba)

    # 3A) Single-sided XY Gaussian dome
    col_single = bpy.data.collections.new("ReliefSingleCol")
    bpy.context.scene.collection.children.link(col_single)
    rep_s = reconstruct_heightfield_relief(
        dome_png,
        name="DomeSingle",
        width_m=1.0,
        relief_depth_m=0.08,
        base_thickness_m=0.02,
        double_sided=False,
        sample_resolution=(48, 48),
        orientation="XY",
        collection=col_single,
        bpy_mod=bpy,
    )
    assert rep_s["ok"] is True
    assert rep_s["is_watertight_manifold"] is True
    assert rep_s["non_manifold_edges"] == 0
    thickness_s = rep_s["bounds_max"][2] - rep_s["bounds_min"][2]
    assert thickness_s == pytest.approx(0.10, abs=0.003)
    qa_s = check_mesh_or_collection(col_single, printable_cad=True)
    assert qa_s.passed is True, f"Single-sided relief failed printable_cad QA: {qa_s.errors}"

    # 3B) Double-sided vertical XZ Gaussian dome
    col_double = bpy.data.collections.new("ReliefDoubleCol")
    bpy.context.scene.collection.children.link(col_double)
    rep_d = reconstruct_heightfield_relief(
        dome_png,
        name="DomeDoubleXZ",
        width_m=0.8,
        relief_depth_m=0.06,
        base_thickness_m=0.02,
        double_sided=True,
        sample_resolution=(40, 40),
        smooth_passes=1,
        orientation="XZ",
        collection=col_double,
        bpy_mod=bpy,
    )
    assert rep_d["ok"] is True
    assert rep_d["is_watertight_manifold"] is True
    assert rep_d["non_manifold_edges"] == 0
    assert rep_d["orientation"] == "XZ"
    # In XZ orientation, thickness is along Y
    thickness_d = rep_d["bounds_max"][1] - rep_d["bounds_min"][1]
    assert thickness_d == pytest.approx(0.02 + 2.0 * 0.06, abs=0.004)
    qa_d = check_mesh_or_collection(col_double, printable_cad=True)
    assert qa_d.passed is True, f"Double-sided XZ relief failed printable_cad QA: {qa_d.errors}"

    # 3C) Star-shaped alpha mask (non-rectangular contour!) -> watertight manifold, empty corners, filled center
    star_mask = _make_star_mask(128, r_outer=0.42, r_inner=0.18, points=5)
    star_png = write_png_rgba(tmp_path / "star_mask.png", _make_mask_rgba(star_mask))
    col_star = bpy.data.collections.new("ReliefStarCol")
    bpy.context.scene.collection.children.link(col_star)

    rep_star = reconstruct_heightfield_relief(
        dome_png,
        name="StarRelief",
        width_m=1.0,
        relief_depth_m=0.07,
        base_thickness_m=0.02,
        double_sided=False,
        alpha_mask_path=star_png,
        sample_resolution=(64, 64),
        orientation="XY",
        collection=col_star,
        bpy_mod=bpy,
    )
    assert rep_star["ok"] is True
    assert rep_star["is_watertight_manifold"] is True
    assert rep_star["non_manifold_edges"] == 0
    assert rep_star["active_cells"] < 64 * 64 * 0.5  # corners are empty
    qa_star = check_mesh_or_collection(col_star, printable_cad=True)
    assert qa_star.passed is True, f"Star-masked relief failed printable_cad QA: {qa_star.errors}"

    # Verify center is occupied and corner (0.48, 0.48) is empty
    star_obj = bpy.data.objects[rep_star["object_name"]]
    n_v = len(star_obj.data.vertices)
    buf = np.empty(n_v * 3, dtype=np.float32)
    star_obj.data.vertices.foreach_get("co", buf)
    v_xy = buf.reshape((n_v, 3))[:, :2]
    assert np.any(np.hypot(v_xy[:, 0], v_xy[:, 1]) < 0.05), "Star center should have vertices"
    assert not np.any((np.abs(v_xy[:, 0]) > 0.44) & (np.abs(v_xy[:, 1]) > 0.44)), "Star corners must be empty"

    # 3D) max_grid_cells guard
    with pytest.raises(SDFMemoryGuardError):
        reconstruct_heightfield_relief(
            dome_png,
            sample_resolution=(256, 256),
            max_grid_cells=1024,
            bpy_mod=bpy,
        )


# ---------------------------------------------------------------------------
# 4. Orthogonal Relief Projection onto Arbitrary 3D Mesh
# ---------------------------------------------------------------------------


def test_project_relief_onto_visual_hull_mesh(tmp_path: Path) -> None:
    _reset_scene()
    size = 96
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    sq_mask = (xx >= 16) & (xx < 80) & (yy >= 16) & (yy < 80)
    circ_mask = np.hypot(xx - 47.5, yy - 47.5) <= 32.0

    front_png = write_png_rgba(tmp_path / "p_front.png", _make_mask_rgba(sq_mask))
    side_png = write_png_rgba(tmp_path / "p_side.png", _make_mask_rgba(sq_mask))
    top_png = write_png_rgba(tmp_path / "p_top.png", _make_mask_rgba(circ_mask))

    hull_rep = reconstruct_visual_hull(
        [
            OrthoSilhouetteView(front_png, view_axis="-Y"),
            OrthoSilhouetteView(side_png, view_axis="+X"),
            OrthoSilhouetteView(top_png, view_axis="+Z"),
        ],
        name="ReliefTargetHull",
        target_height_m=1.0,
        voxel_size=0.035,
        smooth_iterations=1,
        bpy_mod=bpy,
    )
    obj = bpy.data.objects[hull_rep["object_name"]]

    # Create bright Gaussian bump relief maps for front (-Y) and side (+X)
    bump_png = write_png_rgba(tmp_path / "bump.png", _make_gaussian_height_rgba(96, sigma=0.35))

    proj_rep = project_relief_onto_mesh(
        obj,
        [
            {"image_path": str(bump_png), "view_axis": "-Y", "strength_m": 0.05, "mid_level": 0.0},
            {"image_path": str(bump_png), "view_axis": "+X", "strength_m": 0.05, "mid_level": 0.0},
        ],
        normal_dot_min=0.15,
        normal_power=1.5,
        smooth_falloff=True,
        bpy_mod=bpy,
    )
    assert proj_rep["ok"] is True
    assert proj_rep["has_nan"] is False
    assert proj_rep["displaced_vertices"] > 50
    assert proj_rep["max_displacement_m"] > 0.015

    _vol, nm = _mesh_volume_and_manifold(obj)
    assert nm == 0, f"Mesh became non-manifold after relief projection: {nm} non-manifold edges"


# ---------------------------------------------------------------------------
# 5. CLI (`reconstruct-hull`, `reconstruct-relief`) & MCP Subprocess E2E
# ---------------------------------------------------------------------------


def test_cli_and_mcp_reconstruct_subprocess(tmp_path: Path) -> None:
    size = 96
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    sq_mask = (xx >= 16) & (xx < 80) & (yy >= 16) & (yy < 80)
    circ_mask = np.hypot(xx - 47.5, yy - 47.5) <= 32.0

    f_png = write_png_rgba(tmp_path / "cli_front.png", _make_mask_rgba(sq_mask))
    s_png = write_png_rgba(tmp_path / "cli_side.png", _make_mask_rgba(sq_mask))
    t_png = write_png_rgba(tmp_path / "cli_top.png", _make_mask_rgba(circ_mask))
    h_png = write_png_rgba(tmp_path / "cli_height.png", _make_gaussian_height_rgba(96, sigma=0.30))
    m_png = write_png_rgba(tmp_path / "cli_star_mask.png", _make_mask_rgba(_make_star_mask(96)))

    hull_spec = {
        "name": "CLI_VisualHull_Cylinder",
        "target_height_m": 1.0,
        "voxel_size": 0.04,
        "auto_align": True,
        "smooth_iterations": 1,
        "views": [
            {"image_path": str(f_png), "view_axis": "-Y", "alpha_threshold": 0.5, "flip_u": False},
            {"image_path": str(s_png), "view_axis": "+X", "alpha_threshold": 0.5, "flip_u": False},
            {"image_path": str(t_png), "view_axis": "+Z", "alpha_threshold": 0.5, "flip_u": False},
        ],
    }
    inline_hull_json = json.dumps(hull_spec)
    assert len(inline_hull_json.encode("utf-8")) > 300

    relief_spec = {
        "name": "CLI_StarRelief_Mesh",
        "height_image_path": str(h_png),
        "alpha_mask_path": str(m_png),
        "width_m": 1.0,
        "relief_depth_m": 0.08,
        "base_thickness_m": 0.02,
        "double_sided": False,
        "sample_resolution": [40, 40],
        "smooth_passes": 1,
        "orientation": "XY",
    }
    inline_relief_json = json.dumps(relief_spec)
    assert len(inline_relief_json.encode("utf-8")) > 300

    # 1) CLI reconstruct-hull with inline JSON > 300 bytes + GLB round-trip
    h_blend = tmp_path / "cli_hull.blend"
    h_glb = tmp_path / "cli_hull.glb"
    hp = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "reconstruct-hull",
            "--spec-json",
            inline_hull_json,
            "--out-blend",
            str(h_blend),
            "--out-glb",
            str(h_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert hp.returncode == 0, f"CLI reconstruct-hull failed: {hp.stderr}\n{hp.stdout}"
    h_res = json.loads(hp.stdout)
    assert h_res["ok"] is True
    assert h_res["is_watertight_manifold"] is True
    assert h_blend.is_file() and h_blend.stat().st_size > 0
    assert h_glb.is_file() and h_glb.stat().st_size > 0

    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(h_glb))
    imp_hull = bpy.data.objects.get("CLI_VisualHull_Cylinder")
    assert imp_hull is not None and imp_hull.type == "MESH" and len(imp_hull.data.vertices) >= h_res["verts"]

    # 2) CLI reconstruct-relief with inline JSON > 300 bytes + GLB round-trip
    r_blend = tmp_path / "cli_relief.blend"
    r_glb = tmp_path / "cli_relief.glb"
    rp = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "reconstruct-relief",
            "--spec-json",
            inline_relief_json,
            "--out-blend",
            str(r_blend),
            "--out-glb",
            str(r_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rp.returncode == 0, f"CLI reconstruct-relief failed: {rp.stderr}\n{rp.stdout}"
    r_res = json.loads(rp.stdout)
    assert r_res["ok"] is True
    assert r_res["is_watertight_manifold"] is True
    assert r_blend.is_file() and r_blend.stat().st_size > 0
    assert r_glb.is_file() and r_glb.stat().st_size > 0

    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(r_glb))
    imp_rel = bpy.data.objects.get("CLI_StarRelief_Mesh")
    assert imp_rel is not None and imp_rel.type == "MESH" and len(imp_rel.data.vertices) >= r_res["verts"]

    # 3) MCP subprocess for omniforge_reconstruct_hull & omniforge_reconstruct_relief
    mcp_h_blend = tmp_path / "mcp_hull.blend"
    mcp_r_blend = tmp_path / "mcp_relief.blend"
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_reconstruct_hull",
                "arguments": {"spec_json": hull_spec, "out_blend": str(mcp_h_blend)},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "omniforge_reconstruct_relief",
                "arguments": {"spec_json": relief_spec, "out_blend": str(mcp_r_blend)},
            },
        },
    ]
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert mcp_proc.returncode == 0, f"MCP server failed: {mcp_proc.stderr}"
    lines = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 4
    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert "omniforge_reconstruct_hull" in tool_names
    assert "omniforge_reconstruct_relief" in tool_names

    assert lines[2]["result"]["isError"] is False
    mh_payload = json.loads(lines[2]["result"]["content"][0]["text"])
    assert mh_payload["ok"] is True
    assert mh_payload["is_watertight_manifold"] is True
    assert mcp_h_blend.is_file() and mcp_h_blend.stat().st_size > 0

    assert lines[3]["result"]["isError"] is False
    mr_payload = json.loads(lines[3]["result"]["content"][0]["text"])
    assert mr_payload["ok"] is True
    assert mr_payload["is_watertight_manifold"] is True
    assert mcp_r_blend.is_file() and mcp_r_blend.stat().st_size > 0
