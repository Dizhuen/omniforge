"""Phase 5B live bpy==5.3.1 tests for the universal volumetric SDF CSG engine."""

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
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from omniforge_core.geometry import (
    DEFAULT_MAX_DEPTH,
    SDFMemoryGuardError,
    SDFValidationError,
    compute_grid_shape,
    evaluate_sdf_grid,
    extract_surface_nets_mesh,
    probe_blender_53_volume_nodes,
    remesh_objects_via_voxel_union,
    sdf_to_blender_mesh,
    validate_sdf_graph,
)
from omniforge_core.qa.checks import check_mesh_or_collection

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_volume_and_components(obj: bpy.types.Object) -> tuple[float, int, int]:
    """Return (signed_volume, non_manifold_edges, connected_components) via bmesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        vol = float(bm.calc_volume(signed=True))
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)

        visited: set[int] = set()
        components = 0
        for v in bm.verts:
            if v.index in visited:
                continue
            components += 1
            stack = [v]
            visited.add(v.index)
            while stack:
                cur = stack.pop()
                for e in cur.link_edges:
                    other = e.other_vert(cur)
                    if other.index not in visited:
                        visited.add(other.index)
                        stack.append(other)
        return vol, non_manifold, components
    finally:
        bm.free()


def _mesh_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def _vertex_coords(obj: bpy.types.Object) -> np.ndarray:
    n = len(obj.data.vertices)
    buf = np.empty(n * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    return buf.reshape((n, 3))


# ---------------------------------------------------------------------------
# 0. Probe Blender 5.3.1 Volume/Grid/SDF GeometryNodes & Schema Validation
# ---------------------------------------------------------------------------


def test_probe_blender_53_volume_nodes_and_validation() -> None:
    probe = probe_blender_53_volume_nodes(bpy)
    assert probe["blender_version"].startswith("5.3")
    assert probe["total_count"] > 0
    assert probe["has_native_sdf_grid_nodes"] is True
    assert "GeometryNodeMeshToSDFGrid" in probe["sdf_nodes"]
    assert "GeometryNodeSDFGridBoolean" in probe["sdf_nodes"]
    assert "GeometryNodeVolumeToMesh" in probe["volume_nodes"]

    # Fail-closed validation: unknown op, negative radius, depth overflow
    with pytest.raises(SDFValidationError):
        validate_sdf_graph({"op": "nonexistent_op"})
    with pytest.raises(SDFValidationError):
        validate_sdf_graph({"op": "primitive", "shape": "sphere", "radius": -1.0})
    with pytest.raises(SDFValidationError):
        validate_sdf_graph({"op": "smooth_union", "k": 0.0, "children": [
            {"op": "primitive", "shape": "sphere", "radius": 1.0},
            {"op": "primitive", "shape": "sphere", "radius": 1.0},
        ]})

    # Depth limit > 16 must fail closed
    deep: dict = {"op": "primitive", "shape": "sphere", "radius": 1.0}
    for _ in range(DEFAULT_MAX_DEPTH + 2):
        deep = {"op": "translate", "offset": [0.0, 0.0, 0.0], "child": deep}
    with pytest.raises(SDFValidationError, match="max_depth"):
        validate_sdf_graph(deep)


# ---------------------------------------------------------------------------
# 1. Primitive Accuracy & Volume (Sphere + Rounded Box + All Primitives)
# ---------------------------------------------------------------------------


def test_primitives_aabb_manifold_and_volume() -> None:
    _reset_scene()
    vs = 0.05

    # Sphere r=1.0
    sphere_rep = sdf_to_blender_mesh(
        {"op": "primitive", "shape": "sphere", "radius": 1.0},
        name="TestSphere",
        bounds_min=(-1.2, -1.2, -1.2),
        bounds_max=(1.2, 1.2, 1.2),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    assert sphere_rep["ok"] is True
    assert sphere_rep["is_watertight_manifold"] is True
    assert sphere_rep["non_manifold_edges"] == 0

    sphere_obj = bpy.data.objects[sphere_rep["object_name"]]
    coords = _vertex_coords(sphere_obj)
    assert np.all(np.isfinite(coords))

    for i in range(3):
        assert abs(sphere_rep["bounds_min"][i] - (-1.0)) <= 1.5 * vs
        assert abs(sphere_rep["bounds_max"][i] - 1.0) <= 1.5 * vs

    vol, non_manifold, comps = _mesh_volume_and_components(sphere_obj)
    assert non_manifold == 0
    assert comps == 1
    expected_vol = (4.0 / 3.0) * math.pi * (1.0 ** 3)
    rel_err = abs(vol - expected_vol) / expected_vol
    assert rel_err <= 0.03, f"Sphere volume {vol:.4f} differs from {expected_vol:.4f} by {rel_err*100:.2f}%"

    # Rounded box [2.0, 1.0, 1.5], r=0.15
    rbox_rep = sdf_to_blender_mesh(
        {"op": "primitive", "shape": "rounded_box", "size": [2.0, 1.0, 1.5], "radius": 0.15},
        name="TestRoundedBox",
        bounds_min=(-1.2, -0.7, -0.95),
        bounds_max=(1.2, 0.7, 0.95),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    assert rbox_rep["is_watertight_manifold"] is True
    assert rbox_rep["non_manifold_edges"] == 0
    rbox_obj = bpy.data.objects[rbox_rep["object_name"]]
    assert np.all(np.isfinite(_vertex_coords(rbox_obj)))
    expected_half = [1.0, 0.5, 0.75]
    for i in range(3):
        assert abs(rbox_rep["bounds_min"][i] - (-expected_half[i])) <= 1.5 * vs
        assert abs(rbox_rep["bounds_max"][i] - expected_half[i]) <= 1.5 * vs

    # Verify remaining primitives + domain transforms + plane slice build cleanly
    combo_graph = {
        "op": "intersect",
        "children": [
            {
                "op": "union",
                "children": [
                    {"op": "primitive", "shape": "cylinder", "radius": 0.35, "height": 1.2},
                    {
                        "op": "translate",
                        "offset": [0.0, 0.0, 0.6],
                        "child": {
                            "op": "primitive",
                            "shape": "capped_cone",
                            "radius_bottom": 0.4,
                            "radius_top": 0.15,
                            "height": 0.5,
                        },
                    },
                    {
                        "op": "rotate_euler",
                        "angles_deg": [90.0, 0.0, 0.0],
                        "child": {"op": "primitive", "shape": "torus", "major_radius": 0.5, "minor_radius": 0.12},
                    },
                    {
                        "op": "scale",
                        "factor": 0.8,
                        "child": {"op": "primitive", "shape": "ellipsoid", "radii": [0.6, 0.4, 0.5]},
                    },
                ],
            },
            {"op": "primitive", "shape": "plane", "normal": [0.0, 0.0, 1.0], "offset": 0.75},
        ],
    }
    combo_rep = sdf_to_blender_mesh(
        combo_graph,
        name="TestAllPrimitives",
        bounds_min=(-0.9, -0.9, -0.9),
        bounds_max=(0.9, 0.9, 0.95),
        voxel_size=0.06,
        smooth_iterations=1,
        auto_uv=True,
        bpy_mod=bpy,
    )
    assert combo_rep["is_watertight_manifold"] is True
    assert combo_rep["bounds_max"][2] <= 0.75 + 1.5 * 0.06
    combo_obj = bpy.data.objects[combo_rep["object_name"]]
    assert len(combo_obj.data.uv_layers) >= 1


# ---------------------------------------------------------------------------
# 2. True Concavities (smooth_subtract) & Hollow Shell (shell)
# ---------------------------------------------------------------------------


def test_smooth_subtract_concavity_and_hollow_shell() -> None:
    _reset_scene()
    vs = 0.05

    # smooth_subtract(box([2,2,2]), sphere(r=0.9) @ translate([0, -0.8, 0]))
    bowl_graph = {
        "op": "smooth_subtract",
        "k": 0.12,
        "children": [
            {"op": "primitive", "shape": "box", "size": [2.0, 2.0, 2.0]},
            {
                "op": "translate",
                "offset": [0.0, -0.8, 0.0],
                "child": {"op": "primitive", "shape": "sphere", "radius": 0.9},
            },
        ],
    }
    bowl_rep = sdf_to_blender_mesh(
        bowl_graph,
        name="ConcaveBowl",
        bounds_min=(-1.2, -1.2, -1.2),
        bounds_max=(1.2, 1.2, 1.2),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    assert bowl_rep["is_watertight_manifold"] is True
    bowl_obj = bpy.data.objects[bowl_rep["object_name"]]
    bvh = _mesh_bvh(bowl_obj)

    # Shoot ray straight into the cavity from y = -2.0 toward +Y along (0, y, 0)
    # Flat face of box([2,2,2]) is at y = -1.0; cavity must extend > 0.5m deeper (y > -0.5)
    loc, _norm, _idx, dist = bvh.ray_cast(Vector((0.0, -2.0, 0.0)), Vector((0.0, 1.0, 0.0)))
    assert loc is not None
    cavity_depth = float(loc.y) - (-1.0)
    assert cavity_depth > 0.5, f"Expected true concavity depth > 0.5m, got {cavity_depth:.3f}m (hit y={loc.y:.3f})"

    # Hollow shell: shell(sphere(r=1.0), thickness=0.25) -> |r - 1.0| - 0.125 = 0
    # Inner wall at r = 0.875, outer wall at r = 1.125
    shell_graph = {
        "op": "shell",
        "thickness": 0.25,
        "child": {"op": "primitive", "shape": "sphere", "radius": 1.0},
    }
    shell_rep = sdf_to_blender_mesh(
        shell_graph,
        name="HollowShell",
        bounds_min=(-1.35, -1.35, -1.35),
        bounds_max=(1.35, 1.35, 1.35),
        voxel_size=0.04,
        bpy_mod=bpy,
    )
    assert shell_rep["is_watertight_manifold"] is True
    shell_obj = bpy.data.objects[shell_rep["object_name"]]
    _vol, non_manifold, comps = _mesh_volume_and_components(shell_obj)
    assert non_manifold == 0
    assert comps == 2  # inner shell + outer shell

    shell_bvh = _mesh_bvh(shell_obj)
    rdir = Vector((1.0, 0.0, 0.0))
    hit1, _n1, _i1, d1 = shell_bvh.ray_cast(Vector((0.0, 0.0, 0.0)), rdir)
    assert hit1 is not None
    assert abs(float(d1) - 0.875) <= 1.5 * 0.04, f"Inner wall hit at r={d1:.4f}, expected ~0.875"

    hit2, _n2, _i2, _d2 = shell_bvh.ray_cast(hit1 + rdir * 1e-3, rdir)
    assert hit2 is not None
    r_outer = float(hit2.length)
    assert abs(r_outer - 1.125) <= 1.5 * 0.04, f"Outer wall hit at r={r_outer:.4f}, expected ~1.125"


# ---------------------------------------------------------------------------
# 3. Smooth Union Bridge & Mirror Symmetry
# ---------------------------------------------------------------------------


def test_smooth_union_bridge_and_mirror_symmetry() -> None:
    _reset_scene()
    vs = 0.04

    two_spheres = [
        {"op": "translate", "offset": [-0.7, 0.0, 0.0], "child": {"op": "primitive", "shape": "sphere", "radius": 0.75}},
        {"op": "translate", "offset": [0.7, 0.0, 0.0], "child": {"op": "primitive", "shape": "sphere", "radius": 0.75}},
    ]
    hard_rep = sdf_to_blender_mesh(
        {"op": "union", "children": two_spheres},
        name="HardUnion",
        bounds_min=(-1.7, -1.1, -1.1),
        bounds_max=(1.7, 1.1, 1.1),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    smooth_rep = sdf_to_blender_mesh(
        {"op": "smooth_union", "k": 0.3, "children": two_spheres},
        name="SmoothUnion",
        bounds_min=(-1.7, -1.1, -1.1),
        bounds_max=(1.7, 1.1, 1.1),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    assert smooth_rep["is_watertight_manifold"] is True
    smooth_obj = bpy.data.objects[smooth_rep["object_name"]]
    hard_obj = bpy.data.objects[hard_rep["object_name"]]

    _v, nm, comps = _mesh_volume_and_components(smooth_obj)
    assert nm == 0
    assert comps == 1

    # Measure cross-section radius near x = 0 plane
    def _midplane_radius(obj: bpy.types.Object) -> float:
        pts = _vertex_coords(obj)
        band = pts[np.abs(pts[:, 0]) <= vs * 1.5]
        assert band.shape[0] > 0
        return float(np.max(np.sqrt(band[:, 1] ** 2 + band[:, 2] ** 2)))

    r_hard = _midplane_radius(hard_obj)
    r_smooth = _midplane_radius(smooth_obj)
    assert r_smooth > r_hard + 0.05, f"Smooth bridge radius {r_smooth:.3f} not > hard union {r_hard:.3f}"

    # Mirror along X on offset capsule -> strictly symmetric across X=0
    mirrored_graph = {
        "op": "mirror",
        "axes": ["X"],
        "child": {
            "op": "primitive",
            "shape": "capsule",
            "a": [0.35, -0.2, -0.3],
            "b": [0.85, 0.25, 0.4],
            "radius": 0.22,
        },
    }
    mir_rep = sdf_to_blender_mesh(
        mirrored_graph,
        name="MirroredCapsule",
        bounds_min=(-1.3, -0.7, -0.8),
        bounds_max=(1.3, 0.7, 0.8),
        voxel_size=vs,
        bpy_mod=bpy,
    )
    assert mir_rep["is_watertight_manifold"] is True
    assert abs(mir_rep["bounds_min"][0] + mir_rep["bounds_max"][0]) < vs


# ---------------------------------------------------------------------------
# 4. 3D Field Displacement (Noise + Voronoi Determinism) & mesh_sdf Through-Hole
# ---------------------------------------------------------------------------


def test_3d_field_displacement_and_mesh_sdf_through_hole() -> None:
    _reset_scene()
    vs = 0.06

    base_sphere = {"op": "primitive", "shape": "sphere", "radius": 1.0}
    vor_a_graph = {
        "op": "displace_voronoi",
        "scale": 2.4,
        "amplitude": 0.30,
        "mode": "f2_minus_f1",
        "seed": 42,
        "child": base_sphere,
    }
    vor_b_graph = {
        "op": "displace_voronoi",
        "scale": 2.4,
        "amplitude": 0.30,
        "mode": "f2_minus_f1",
        "seed": 99,
        "child": base_sphere,
    }
    noise_graph = {
        "op": "displace_noise",
        "scale": 2.2,
        "amplitude": 0.20,
        "octaves": 3,
        "seed": 7,
        "child": base_sphere,
    }

    bounds = ((-1.4, -1.4, -1.4), (1.4, 1.4, 1.4))
    rep_a1 = sdf_to_blender_mesh(vor_a_graph, name="VorA1", bounds_min=bounds[0], bounds_max=bounds[1], voxel_size=vs, bpy_mod=bpy)
    rep_a2 = sdf_to_blender_mesh(vor_a_graph, name="VorA2", bounds_min=bounds[0], bounds_max=bounds[1], voxel_size=vs, bpy_mod=bpy)
    rep_b = sdf_to_blender_mesh(vor_b_graph, name="VorB", bounds_min=bounds[0], bounds_max=bounds[1], voxel_size=vs, bpy_mod=bpy)
    rep_n = sdf_to_blender_mesh(noise_graph, name="NoiseA", bounds_min=bounds[0], bounds_max=bounds[1], voxel_size=vs, bpy_mod=bpy)

    verts_a1 = _vertex_coords(bpy.data.objects[rep_a1["object_name"]])
    verts_a2 = _vertex_coords(bpy.data.objects[rep_a2["object_name"]])
    verts_b = _vertex_coords(bpy.data.objects[rep_b["object_name"]])
    verts_n = _vertex_coords(bpy.data.objects[rep_n["object_name"]])

    # Bit-identical determinism for same seed
    assert np.array_equal(verts_a1, verts_a2)
    # Different seed produces distinct geometry
    assert verts_a1.shape != verts_b.shape or not np.allclose(verts_a1, verts_b)

    # Significant radial displacement on both Voronoi and fBm noise
    std_vor = float(np.std(np.linalg.norm(verts_a1, axis=1)))
    std_noise = float(np.std(np.linalg.norm(verts_n, axis=1)))
    assert std_vor > 0.03, f"Voronoi radial std too small: {std_vor:.4f}"
    assert std_noise > 0.03, f"Noise radial std too small: {std_noise:.4f}"

    # mesh_sdf over an existing bmesh cube with a subtracted vertical cylinder through-hole
    src_mesh = bpy.data.meshes.new("SourceCube_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.6)
        bm.to_mesh(src_mesh)
    finally:
        bm.free()
    src_obj = bpy.data.objects.new("SourceCube", src_mesh)
    bpy.context.scene.collection.objects.link(src_obj)

    hole_graph = {
        "op": "subtract",
        "children": [
            {"op": "primitive", "shape": "mesh_sdf", "object_name": "SourceCube"},
            {"op": "primitive", "shape": "cylinder", "radius": 0.35, "height": 2.4},
        ],
    }
    hole_rep = sdf_to_blender_mesh(
        hole_graph,
        name="DrilledCube",
        bounds_min=(-1.05, -1.05, -1.05),
        bounds_max=(1.05, 1.05, 1.05),
        voxel_size=0.07,
        bpy_mod=bpy,
    )
    assert hole_rep["is_watertight_manifold"] is True
    drilled_obj = bpy.data.objects[hole_rep["object_name"]]
    drilled_bvh = _mesh_bvh(drilled_obj)

    # Ray along Z axis right through the center of the hole must miss completely
    hit_center, _, _, _ = drilled_bvh.ray_cast(Vector((0.0, 0.0, -2.0)), Vector((0.0, 0.0, 1.0)))
    assert hit_center is None, f"Expected unobstructed through-hole along Z axis, hit at {hit_center}"

    # Ray offset into solid cube wall (x=0.6) must hit the solid cube
    hit_wall, _, _, _ = drilled_bvh.ray_cast(Vector((0.6, 0.0, -2.0)), Vector((0.0, 0.0, 1.0)))
    assert hit_wall is not None


# ---------------------------------------------------------------------------
# 5. Memory Guard, ~96^3 Performance Benchmark, QA printable_cad & Voxel Union
# ---------------------------------------------------------------------------


def test_memory_guard_performance_and_printable_cad_qa() -> None:
    _reset_scene()

    # Instant fail-closed before allocation on 10x10x10 at voxel_size=0.001 (> 500k)
    t0 = time.perf_counter()
    with pytest.raises(SDFMemoryGuardError):
        compute_grid_shape((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), 0.001, max_voxels=500_000)
    assert (time.perf_counter() - t0) < 0.1

    with pytest.raises(SDFMemoryGuardError):
        evaluate_sdf_grid(
            {"op": "primitive", "shape": "sphere", "radius": 1.0},
            (-5.0, -5.0, -5.0),
            (5.0, 5.0, 5.0),
            0.001,
            max_voxels=500_000,
            bpy_mod=bpy,
        )

    # ~96^3 grid with complex CSG + twist + displace_voronoi -> must finish < 5.0s and pass printable_cad QA
    complex_graph = {
        "op": "displace_voronoi",
        "scale": 1.8,
        "amplitude": 0.08,
        "mode": "f2_minus_f1",
        "seed": 11,
        "child": {
            "op": "smooth_subtract",
            "k": 0.12,
            "children": [
                {
                    "op": "smooth_union",
                    "k": 0.2,
                    "children": [
                        {"op": "primitive", "shape": "rounded_box", "size": [1.5, 1.5, 1.5], "radius": 0.2},
                        {
                            "op": "twist",
                            "axis": "Z",
                            "rate": 0.5,
                            "child": {"op": "primitive", "shape": "capsule", "a": [-0.9, 0.0, -0.3], "b": [0.9, 0.0, 0.3], "radius": 0.32},
                        },
                    ],
                },
                {
                    "op": "translate",
                    "offset": [0.0, -0.65, 0.0],
                    "child": {"op": "primitive", "shape": "sphere", "radius": 0.55},
                },
            ],
        },
    }

    col = bpy.data.collections.new("SDF_Benchmark_Col")
    bpy.context.scene.collection.children.link(col)

    # Bounds [-1.425, 1.425] with voxel_size = 0.03 -> 96x96x96 = 884,736 voxels
    t_bench = time.perf_counter()
    rep = sdf_to_blender_mesh(
        complex_graph,
        name="BenchmarkComplexSDF",
        bounds_min=(-1.425, -1.425, -1.425),
        bounds_max=(1.425, 1.425, 1.425),
        voxel_size=0.03,
        collection=col,
        bpy_mod=bpy,
    )
    elapsed = time.perf_counter() - t_bench

    assert rep["grid_shape"] == [96, 96, 96]
    assert elapsed < 5.0, f"96^3 complex CSG + Voronoi took {elapsed:.2f}s (budget < 5.0s)"
    assert rep["is_watertight_manifold"] is True
    assert rep["non_manifold_edges"] == 0

    obj = bpy.data.objects[rep["object_name"]]
    assert np.all(np.isfinite(_vertex_coords(obj)))

    qa = check_mesh_or_collection(col, socket="mesh", printable_cad=True)
    assert qa.passed is True, f"printable_cad QA failed: {qa.errors}"

    # Verify remesh_objects_via_voxel_union merges 2 separate Blender meshes into 1 watertight mesh
    m1 = bpy.data.meshes.new("PartA_Mesh")
    m2 = bpy.data.meshes.new("PartB_Mesh")
    for m, offset in ((m1, (-0.35, 0.0, 0.0)), (m2, (0.35, 0.0, 0.0))):
        bm = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
            bm.to_mesh(m)
        finally:
            bm.free()
        o = bpy.data.objects.new(m.name.replace("_Mesh", ""), m)
        o.location = offset
        bpy.context.scene.collection.objects.link(o)

    u_rep = remesh_objects_via_voxel_union(
        [bpy.data.objects["PartA"], bpy.data.objects["PartB"]],
        voxel_size=0.05,
        name="MergedParts",
        decimate_ratio=0.75,
        bpy_mod=bpy,
    )
    assert u_rep["ok"] is True
    assert u_rep["is_watertight_manifold"] is True
    assert u_rep["verts"] > 100


# ---------------------------------------------------------------------------
# 6. CLI (`sdf-build`) & MCP (`omniforge_sdf_build`) Real Subprocess E2E
# ---------------------------------------------------------------------------


def test_cli_sdf_build_and_mcp_subprocess(tmp_path: Path) -> None:
    spec = {
        "name": "CLI_SDF_Artifact",
        "voxel_size": 0.06,
        "bounds_min": [-1.2, -1.2, -1.2],
        "bounds_max": [1.2, 1.2, 1.2],
        "smooth_iterations": 1,
        "graph": {
            "op": "smooth_subtract",
            "k": 0.1,
            "children": [
                {"op": "primitive", "shape": "rounded_box", "size": [1.6, 1.6, 1.6], "radius": 0.15},
                {"op": "primitive", "shape": "cylinder", "radius": 0.45, "height": 2.0},
            ],
        },
    }
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")

    out_blend = tmp_path / "cli_out.blend"
    out_glb = tmp_path / "cli_out.glb"

    # 1) CLI subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "sdf-build",
            "--spec-json",
            str(spec_file),
            "--out-blend",
            str(out_blend),
            "--out-glb",
            str(out_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"CLI sdf-build failed: {proc.stderr}\n{proc.stdout}"
    cli_res = json.loads(proc.stdout)
    assert cli_res["ok"] is True
    assert cli_res["object_name"] == "CLI_SDF_Artifact"
    assert cli_res["is_watertight_manifold"] is True
    assert out_blend.is_file() and out_blend.stat().st_size > 0
    assert out_glb.is_file() and out_glb.stat().st_size > 0

    # Verify GLB re-import in live bpy
    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(out_glb))
    imported_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(imported_meshes) >= 1
    assert sum(len(o.data.polygons) for o in imported_meshes) > 100

    # 2) MCP stdio JSON-RPC subprocess
    mcp_blend = tmp_path / "mcp_out.blend"
    mcp_glb = tmp_path / "mcp_out.glb"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_sdf_build",
                "arguments": {
                    "spec_json": spec,
                    "out_blend": str(mcp_blend),
                    "out_glb": str(mcp_glb),
                    "name": "MCP_SDF_Artifact",
                    "voxel_size": 0.07,
                },
            },
        },
    ]
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert mcp_proc.returncode == 0, f"MCP server failed: {mcp_proc.stderr}"
    lines = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 3

    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert "omniforge_sdf_build" in tool_names

    call_res = lines[2]["result"]
    assert call_res["isError"] is False
    payload = json.loads(call_res["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["object_name"] == "MCP_SDF_Artifact"
    assert payload["is_watertight_manifold"] is True
    assert mcp_blend.is_file() and mcp_blend.stat().st_size > 0
    assert mcp_glb.is_file() and mcp_glb.stat().st_size > 0


# ---------------------------------------------------------------------------
# 7. Phase 5B Audit Hotfix Regression Tests
# ---------------------------------------------------------------------------


def _component_signed_volumes(obj: bpy.types.Object) -> list[float]:
    """Return sorted signed volumes of each connected face component."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        visited: set[int] = set()
        vols: list[float] = []
        for f in bm.faces:
            if f.index in visited:
                continue
            stack = [f]
            visited.add(f.index)
            comp_faces = []
            while stack:
                cur = stack.pop()
                comp_faces.append(cur)
                for e in cur.edges:
                    for lf in e.link_faces:
                        if lf.index not in visited:
                            visited.add(lf.index)
                            stack.append(lf)
            sub = bmesh.new()
            try:
                vmap: dict[int, bmesh.types.BMVert] = {}
                for cf in comp_faces:
                    fverts = []
                    for v in cf.verts:
                        if v.index not in vmap:
                            vmap[v.index] = sub.verts.new(v.co)
                        fverts.append(vmap[v.index])
                    sub.faces.new(fverts)
                vols.append(float(sub.calc_volume(signed=True)))
            finally:
                sub.free()
        return sorted(vols)
    finally:
        bm.free()


def test_shell_inner_cavity_normal_orientation_default_and_recalc() -> None:
    _reset_scene()
    shell_graph = {
        "op": "shell",
        "thickness": 0.25,
        "child": {"op": "primitive", "shape": "sphere", "radius": 1.0},
    }
    # Centered shell: |r - 1.0| - 0.125 = 0 -> r_inner = 0.875, r_outer = 1.125
    expected_vol = (4.0 / 3.0) * math.pi * (1.125**3 - 0.875**3)

    for label, kwargs in (
        ("ShellDefault", {}),
        ("ShellRecalcTrue", {"recalc_normals": True}),
    ):
        rep = sdf_to_blender_mesh(
            shell_graph,
            name=label,
            bounds_min=(-1.35, -1.35, -1.35),
            bounds_max=(1.35, 1.35, 1.35),
            voxel_size=0.04,
            bpy_mod=bpy,
            **kwargs,
        )
        assert rep["is_watertight_manifold"] is True
        obj = bpy.data.objects[rep["object_name"]]
        comp_vols = _component_signed_volumes(obj)
        assert len(comp_vols) == 2, f"{label}: expected 2 components, got {len(comp_vols)}"
        inner_vol, outer_vol = comp_vols[0], comp_vols[1]
        assert inner_vol < 0.0, f"{label}: inner cavity signed volume must be < 0, got {inner_vol:.4f}"
        assert outer_vol > 0.0, f"{label}: outer shell signed volume must be > 0, got {outer_vol:.4f}"
        total_vol = inner_vol + outer_vol
        rel_err = abs(total_vol - expected_vol) / expected_vol
        assert rel_err <= 0.03, (
            f"{label}: total signed volume {total_vol:.4f} differs from analytical {expected_vol:.4f} "
            f"by {rel_err * 100:.2f}%"
        )


def test_voxel_remesh_max_voxels_guard() -> None:
    _reset_scene()
    assert "Boolean Union" not in (remesh_objects_via_voxel_union.__doc__ or "")

    # 1) sdf_to_blender_mesh with tiny voxel_remesh_size fails closed instantly
    t0 = time.perf_counter()
    with pytest.raises(SDFMemoryGuardError):
        sdf_to_blender_mesh(
            {"op": "primitive", "shape": "sphere", "radius": 1.0},
            name="GuardedRemesh",
            bounds_min=(-1.2, -1.2, -1.2),
            bounds_max=(1.2, 1.2, 1.2),
            voxel_size=0.1,
            voxel_remesh_size=0.001,
            max_voxels=500_000,
            bpy_mod=bpy,
        )
    assert (time.perf_counter() - t0) < 0.25

    # 2) remesh_objects_via_voxel_union with tiny voxel_size fails closed instantly
    m = bpy.data.meshes.new("GuardCube_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=2.0)
        bm.to_mesh(m)
    finally:
        bm.free()
    obj = bpy.data.objects.new("GuardCube", m)
    bpy.context.scene.collection.objects.link(obj)

    t1 = time.perf_counter()
    with pytest.raises(SDFMemoryGuardError):
        remesh_objects_via_voxel_union(
            [obj],
            voxel_size=0.001,
            max_voxels=500_000,
            bpy_mod=bpy,
        )
    assert (time.perf_counter() - t1) < 0.25


def test_mesh_sdf_single_bvh_cache_and_aabb_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from omniforge_core.geometry import sdf_engine

    _reset_scene()
    src_mesh = bpy.data.meshes.new("CachedCube_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.4)
        bm.to_mesh(src_mesh)
    finally:
        bm.free()
    src_obj = bpy.data.objects.new("CachedCube", src_mesh)
    bpy.context.scene.collection.objects.link(src_obj)

    build_count = 0
    orig_init = sdf_engine._MeshSDFCacheEntry.__init__

    def _counting_init(self, obj, bpy_mod):  # type: ignore[no-untyped-def]
        nonlocal build_count
        build_count += 1
        orig_init(self, obj, bpy_mod)

    monkeypatch.setattr(sdf_engine._MeshSDFCacheEntry, "__init__", _counting_init)

    graph = {
        "op": "subtract",
        "children": [
            {"op": "primitive", "shape": "mesh_sdf", "object_name": "CachedCube"},
            {"op": "primitive", "shape": "cylinder", "radius": 0.3, "height": 2.2},
        ],
    }
    # Auto-bounds (bounds_min=None, bounds_max=None) exercises both estimate_sdf_bounds AND evaluate_sdf_grid
    rep = sdf_to_blender_mesh(
        graph,
        name="CachedDrilledCube",
        voxel_size=0.07,
        recalc_normals=True,
        bpy_mod=bpy,
    )
    assert build_count == 1, f"Expected BVHTree to be built strictly once, got {build_count}"
    assert rep["is_watertight_manifold"] is True

    drilled_bvh = _mesh_bvh(bpy.data.objects[rep["object_name"]])
    hit_center, _, _, _ = drilled_bvh.ray_cast(Vector((0.0, 0.0, -2.0)), Vector((0.0, 0.0, 1.0)))
    assert hit_center is None, f"Expected unobstructed through-hole, hit at {hit_center}"
    hit_wall, _, _, _ = drilled_bvh.ray_cast(Vector((0.55, 0.0, -2.0)), Vector((0.0, 0.0, 1.0)))
    assert hit_wall is not None
