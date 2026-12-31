"""Phase 5C live bpy==5.3.1 tests for universal simulation, 3D space colonization, and field-driven surface scatter."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
import pytest
from mathutils import Vector

from omniforge_core.compat.compat_53 import save_atomic_compressed_blend
from omniforge_core.geometry import (
    SurfaceFieldFilter,
    generate_space_colonization,
    growth_to_blender_curve,
    sample_points_in_volume,
    sample_points_on_surface,
    scatter_instances_on_surface,
    simulate_rigid_body_and_freeze,
    simulate_soft_body_and_freeze,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_cube(name: str, *, size: float = 1.0, location=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), collection=None):
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.scale = scale
    col = collection if collection is not None else bpy.context.scene.collection
    col.objects.link(obj)
    return obj


def _make_icosphere(name: str, *, radius: float = 1.0, subdivisions: int = 3, location=(0.0, 0.0, 0.0), collection=None):
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    col = collection if collection is not None else bpy.context.scene.collection
    col.objects.link(obj)
    return obj


def _world_min_z(obj: bpy.types.Object) -> float:
    mw = obj.matrix_world
    return min(float((mw @ v.co).z) for v in obj.data.vertices)


def _vertex_coords(obj: bpy.types.Object) -> np.ndarray:
    n = len(obj.data.vertices)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    buf = np.empty(n * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    return buf.reshape((n, 3))


# ---------------------------------------------------------------------------
# 1. Rigid Body Simulation & Freeze
# ---------------------------------------------------------------------------


def test_rigid_body_simulation_and_freeze() -> None:
    _reset_scene()

    # Passive floor slab with top surface at z = 0.0
    floor = _make_cube("PassiveFloor", size=1.0, location=(0.0, 0.0, -0.1), scale=(12.0, 12.0, 0.2))

    # 3 active cubes starting at z = 1.5, 2.25, 3.0
    cubes = [
        _make_cube("ActiveCube_A", size=0.5, location=(-1.5, 0.0, 1.5)),
        _make_cube("ActiveCube_B", size=0.5, location=(0.0, 0.0, 2.25)),
        _make_cube("ActiveCube_C", size=0.5, location=(1.5, 0.0, 3.0)),
    ]

    res = simulate_rigid_body_and_freeze(
        cubes,
        passive_objs=[floor],
        frame_start=1,
        frame_end=45,
        gravity=(0.0, 0.0, -9.81),
        collision_shape="CONVEX_HULL",
        friction=0.6,
        restitution=0.05,
        substeps_per_frame=10,
        freeze_transforms=True,
        bpy_mod=bpy,
    )

    assert res.has_nan is False
    assert res.frozen is True
    assert res.max_displacement_m > 0.5
    assert res.mean_displacement_m > 0.5

    for cube in cubes:
        assert cube.rigid_body is None, f"{cube.name} still has rigid_body attached after freeze"
        start_z = res.start_positions[cube.name][2]
        end_z = res.end_positions[cube.name][2]
        assert end_z < start_z - 0.5, f"{cube.name} did not fall: start_z={start_z:.3f}, end_z={end_z:.3f}"
        min_z = _world_min_z(cube)
        assert min_z >= -0.05, f"{cube.name} penetrated below passive floor: min_z={min_z:.4f}"


# ---------------------------------------------------------------------------
# 2. Soft Body Simulation & Freeze
# ---------------------------------------------------------------------------


def test_soft_body_simulation_and_freeze() -> None:
    _reset_scene()

    # Subdivided grid mesh positioned above a collider sphere
    grid_mesh = bpy.data.meshes.new("SoftGrid_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0)
        bm.to_mesh(grid_mesh)
    finally:
        bm.free()
    soft_obj = bpy.data.objects.new("SoftGrid", grid_mesh)
    soft_obj.location = (0.0, 0.0, 1.2)
    bpy.context.scene.collection.objects.link(soft_obj)

    collider = _make_icosphere("SoftCollider", radius=0.6, subdivisions=2, location=(0.0, 0.0, 0.0))

    res = simulate_soft_body_and_freeze(
        soft_obj,
        frame_start=1,
        frame_end=25,
        collision_objs=[collider],
        goal_strength=0.0,
        pull=0.5,
        push=0.5,
        bend=0.5,
        damping=0.5,
        freeze_mesh=True,
        bpy_mod=bpy,
    )

    assert res.has_nan is False
    assert res.frozen is True
    assert res.max_displacement_m > 0.05
    assert res.vertex_count == len(soft_obj.data.vertices)
    assert not any(m.type == "SOFT_BODY" for m in soft_obj.modifiers)
    assert np.all(np.isfinite(_vertex_coords(soft_obj)))


# ---------------------------------------------------------------------------
# 3. 3D Space Colonization (Branching, Obstacle Avoidance, Surface Adhesion)
# ---------------------------------------------------------------------------


def test_space_colonization_branching_obstacle_and_surface_adhesion() -> None:
    _reset_scene()

    # 3A) Free 3D branching growth + Murray's Law monotonic radii + determinism + CURVE/MESH export
    attractors = sample_points_in_volume(
        (-1.5, -1.5, 0.6),
        (1.5, 1.5, 2.8),
        count=220,
        shape="ellipsoid",
        seed=42,
    )
    res_a = generate_space_colonization(
        attractors,
        roots=[(0.0, 0.0, 0.0)],
        influence_radius=1.6,
        kill_radius=0.25,
        step_size=0.14,
        max_iterations=80,
        max_nodes=1200,
        base_radius=0.09,
        tip_radius=0.01,
        radius_exponent=2.2,
        seed=42,
    )
    res_b = generate_space_colonization(
        attractors,
        roots=[(0.0, 0.0, 0.0)],
        influence_radius=1.6,
        kill_radius=0.25,
        step_size=0.14,
        max_iterations=80,
        max_nodes=1200,
        base_radius=0.09,
        tip_radius=0.01,
        radius_exponent=2.2,
        seed=42,
    )
    assert res_a.has_nan is False
    assert res_a.branch_count >= 2
    assert res_a.nodes.shape[0] > 15
    assert np.array_equal(res_a.nodes, res_b.nodes)
    assert np.array_equal(res_a.radii, res_b.radii)

    # Verify strict monotonic tapering from root to every child (Murray's Law)
    for idx in range(res_a.nodes.shape[0]):
        parent = int(res_a.parents[idx])
        if parent >= 0:
            assert res_a.radii[parent] > res_a.radii[idx], (
                f"Expected parent radius ({res_a.radii[parent]}) > child radius ({res_a.radii[idx]})"
            )

    curve_rep = growth_to_blender_curve(res_a, name="GrowthCurve", convert_to_mesh=False, bpy_mod=bpy)
    assert curve_rep["ok"] is True
    assert curve_rep["object_type"] == "CURVE"
    assert curve_rep["has_nan"] is False
    assert curve_rep["verts"] > 50
    assert bpy.data.objects[curve_rep["object_name"]]["forge_role"] == "render_primary"

    mesh_rep = growth_to_blender_curve(res_a, name="GrowthMesh", convert_to_mesh=True, bpy_mod=bpy)
    assert mesh_rep["ok"] is True
    assert mesh_rep["object_type"] == "MESH"
    assert mesh_rep["has_nan"] is False
    assert mesh_rep["polys"] > 50
    assert bpy.data.objects[mesh_rep["object_name"]]["forge_role"] == "render_primary"

    # 3B) Obstacle avoidance: cube blocking direct vertical path from (0,0,0) to (0,0,2.5)
    obstacle = _make_cube("BlockingCube", size=1.0, location=(0.0, 0.0, 1.2))
    target_cloud = sample_points_in_volume((-0.4, -0.4, 2.0), (0.4, 0.4, 2.7), count=80, shape="box", seed=7)
    res_obs = generate_space_colonization(
        target_cloud,
        roots=[(0.0, 0.0, 0.0)],
        influence_radius=2.6,
        kill_radius=0.25,
        step_size=0.14,
        max_iterations=80,
        max_nodes=800,
        obstacle_objs=[obstacle],
        obstacle_clearance=0.06,
        seed=7,
    )
    assert res_obs.has_nan is False
    assert res_obs.nodes.shape[0] > 8

    # Verify 0 segments pass through the inner core of BlockingCube ([-0.45, 0.45] x [-0.45, 0.45] x [0.75, 1.65])
    core_min = np.array([-0.45, -0.45, 0.75], dtype=np.float32)
    core_max = np.array([0.45, 0.45, 1.65], dtype=np.float32)
    for idx in range(res_obs.nodes.shape[0]):
        p = int(res_obs.parents[idx])
        if p < 0:
            continue
        a = res_obs.nodes[p]
        b = res_obs.nodes[idx]
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            pt = a * (1.0 - t) + b * t
            in_core = bool(np.all((pt >= core_min) & (pt <= core_max)))
            assert not in_core, f"Segment {p}->{idx} passed through obstacle core at {pt.tolist()}"

    # 3C) Surface adhesion: hugging a sphere of radius 1.0
    sphere = _make_icosphere("TargetSphere", radius=1.0, subdivisions=3, location=(0.0, 0.0, 0.0))
    surf_att = sample_points_on_surface([sphere], count=180, offset=0.02, seed=13)
    res_surf = generate_space_colonization(
        surf_att,
        roots=[(0.0, 0.0, -1.02)],
        influence_radius=1.2,
        kill_radius=0.22,
        step_size=0.14,
        max_iterations=70,
        max_nodes=800,
        surface_target_objs=[sphere],
        surface_adhesion=0.85,
        obstacle_clearance=0.02,
        seed=13,
    )
    assert res_surf.has_nan is False
    assert res_surf.nodes.shape[0] > 15
    radial_err = np.abs(np.linalg.norm(res_surf.nodes, axis=1) - 1.0)
    mean_dist = float(np.mean(radial_err))
    assert mean_dist < 0.15, f"Expected mean surface distance < 0.15m, got {mean_dist:.4f}m"


# ---------------------------------------------------------------------------
# 4. Field-Driven Surface Scatter (Normal Cap, Spacing, AO/Proximity, Realize & Guard)
# ---------------------------------------------------------------------------


def test_field_driven_surface_scatter() -> None:
    _reset_scene()

    # Instance collection with 2 simple template meshes
    inst_col = bpy.data.collections.new("ScatterInstances")
    bpy.context.scene.collection.children.link(inst_col)
    _make_cube("InstA", size=0.08, collection=inst_col)
    _make_icosphere("InstB", radius=0.05, subdivisions=1, collection=inst_col)

    # 4A) Sphere upper cap (min_normal_dot=0.6 around +Z) + min_spacing
    sphere = _make_icosphere("ScatterSphere", radius=1.0, subdivisions=3)
    cap_filter = SurfaceFieldFilter(normal_dir=(0.0, 0.0, 1.0), min_normal_dot=0.6)
    min_sp = 0.18
    cap_rep = scatter_instances_on_surface(
        [sphere],
        inst_col,
        count=45,
        field_filter=cap_filter,
        min_spacing=min_sp,
        seed=101,
        realize_instances=False,
        name="SphereCapScatter",
        bpy_mod=bpy,
    )
    assert cap_rep["ok"] is True
    assert cap_rep["placed_count"] >= 15
    assert cap_rep["evaluated_verts"] > 0
    assert cap_rep["evaluated_polys"] > 0

    host_obj = bpy.data.objects[cap_rep["host_object_name"]]
    pts = _vertex_coords(host_obj)
    assert pts.shape[0] == cap_rep["placed_count"]
    # 100% of placed points must lie in upper cap (z > 0.5 * r)
    assert np.all(pts[:, 2] > 0.5), f"Min Z in upper cap was {float(pts[:, 2].min()):.4f}"
    # Verify pairwise spacing >= min_spacing
    diff = pts[:, None, :] - pts[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dmat, 1e6)
    assert float(dmat.min()) >= min_sp - 1e-4

    # Realized mode check
    real_rep = scatter_instances_on_surface(
        [sphere],
        inst_col,
        count=20,
        field_filter=cap_filter,
        seed=101,
        realize_instances=True,
        name="SphereCapRealized",
        bpy_mod=bpy,
    )
    assert real_rep["ok"] is True
    assert real_rep["placed_count"] == 20
    assert real_rep["evaluated_verts"] > 0
    assert real_rep["evaluated_polys"] > 0

    # Fail-closed max_instances guard
    with pytest.raises(ValueError, match="max_instances"):
        scatter_instances_on_surface(
            [sphere],
            inst_col,
            count=501,
            max_instances=500,
            bpy_mod=bpy,
        )

    # 4B) Concave L-block: AO filter concentrates points in the concave recess; proximity filter concentrates near target
    l_floor = _make_cube("L_Floor", size=1.0, location=(1.0, 0.0, 0.0), scale=(2.0, 2.0, 0.1))
    l_wall = _make_cube("L_Wall", size=1.0, location=(0.0, 0.0, 1.0), scale=(0.1, 2.0, 2.0))

    ao_rep = scatter_instances_on_surface(
        [l_floor, l_wall],
        inst_col,
        count=40,
        field_filter=SurfaceFieldFilter(ao_max=0.75),
        seed=7,
        name="LBlock_AO_Crevice",
        bpy_mod=bpy,
    )
    assert ao_rep["ok"] is True
    assert ao_rep["placed_count"] >= 10
    ao_pts = _vertex_coords(bpy.data.objects[ao_rep["host_object_name"]])
    # Points in the concave inner corner (near x=0, z=0) should have small mean distance to the corner line x=0, z=0
    corner_dists = np.sqrt(ao_pts[:, 0] ** 2 + ao_pts[:, 2] ** 2)
    assert float(np.mean(corner_dists)) < 1.15, f"AO crevice points not concentrated near corner: mean={corner_dists.mean():.3f}"

    # Proximity filter near a target beacon at (1.5, 0.0, 0.1)
    beacon = _make_icosphere("ProxBeacon", radius=0.15, subdivisions=1, location=(1.5, 0.0, 0.1))
    prox_rep = scatter_instances_on_surface(
        [l_floor, l_wall],
        inst_col,
        count=30,
        field_filter=SurfaceFieldFilter(proximity_objs=("ProxBeacon",), proximity_max=0.55),
        seed=9,
        name="LBlock_Proximity",
        bpy_mod=bpy,
    )
    assert prox_rep["ok"] is True
    assert prox_rep["placed_count"] >= 10
    prox_pts = _vertex_coords(bpy.data.objects[prox_rep["host_object_name"]])
    beacon_center = np.array([1.5, 0.0, 0.1], dtype=np.float32)
    # Distance to beacon surface <= 0.55 => distance to beacon center <= 0.55 + 0.15 + eps
    center_dists = np.linalg.norm(prox_pts - beacon_center[None, :], axis=1)
    assert float(center_dists.max()) <= 0.72, f"Proximity point exceeded threshold: max={center_dists.max():.3f}"


# ---------------------------------------------------------------------------
# 5. CLI (`growth-build`, `scatter-build`) & MCP Subprocess E2E
# ---------------------------------------------------------------------------


def test_cli_and_mcp_growth_and_scatter_subprocess(tmp_path: Path) -> None:
    # Prepare an input .blend scene with a surface sphere and an instance collection for scatter-build
    _reset_scene()
    _make_icosphere("BaseSurface", radius=1.0, subdivisions=3)
    inst_col = bpy.data.collections.new("ScatterProtos")
    bpy.context.scene.collection.children.link(inst_col)
    _make_cube("ProtoBox", size=0.08, collection=inst_col)
    in_blend = tmp_path / "scatter_input.blend"
    save_atomic_compressed_blend(in_blend, bpy_mod=bpy)

    growth_spec = {
        "name": "CLI_Growth",
        "roots": [[0.0, 0.0, 0.0]],
        "attractor_volume": {
            "bounds_min": [-1.0, -1.0, 0.5],
            "bounds_max": [1.0, 1.0, 2.0],
            "count": 120,
            "shape": "ellipsoid",
            "seed": 5,
        },
        "influence_radius": 1.5,
        "kill_radius": 0.25,
        "step_size": 0.15,
        "max_iterations": 50,
        "convert_to_mesh": True,
        "seed": 5,
    }
    growth_spec_file = tmp_path / "growth_spec.json"
    growth_spec_file.write_text(json.dumps(growth_spec), encoding="utf-8")

    scatter_spec = {
        "name": "CLI_Scatter",
        "surface_objs": ["BaseSurface"],
        "instance_collection": "ScatterProtos",
        "count": 25,
        "min_spacing": 0.15,
        "realize_instances": True,
        "field_filter": {
            "normal_dir": [0.0, 0.0, 1.0],
            "min_normal_dot": 0.5,
        },
        "seed": 11,
    }
    scatter_spec_file = tmp_path / "scatter_spec.json"
    scatter_spec_file.write_text(json.dumps(scatter_spec), encoding="utf-8")

    # 1) CLI growth-build
    g_blend = tmp_path / "cli_growth.blend"
    g_glb = tmp_path / "cli_growth.glb"
    g_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "growth-build",
            "--spec-json",
            str(growth_spec_file),
            "--out-blend",
            str(g_blend),
            "--out-glb",
            str(g_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert g_proc.returncode == 0, f"CLI growth-build failed: {g_proc.stderr}\n{g_proc.stdout}"
    g_res = json.loads(g_proc.stdout)
    assert g_res["ok"] is True
    assert g_res["object_name"] == "CLI_Growth"
    assert g_res["branch_count"] >= 2
    assert g_blend.is_file() and g_blend.stat().st_size > 0
    assert g_glb.is_file() and g_glb.stat().st_size > 0

    # 2) CLI scatter-build
    s_blend = tmp_path / "cli_scatter.blend"
    s_glb = tmp_path / "cli_scatter.glb"
    s_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "scatter-build",
            "--spec-json",
            str(scatter_spec_file),
            "--in-blend",
            str(in_blend),
            "--out-blend",
            str(s_blend),
            "--out-glb",
            str(s_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert s_proc.returncode == 0, f"CLI scatter-build failed: {s_proc.stderr}\n{s_proc.stdout}"
    s_res = json.loads(s_proc.stdout)
    assert s_res["ok"] is True
    assert s_res["placed_count"] >= 10
    assert s_res["evaluated_verts"] > 0
    assert s_blend.is_file() and s_blend.stat().st_size > 0
    assert s_glb.is_file() and s_glb.stat().st_size > 0

    # 3) MCP subprocess for omniforge_growth_build & omniforge_scatter_build
    mcp_g_blend = tmp_path / "mcp_growth.blend"
    mcp_s_blend = tmp_path / "mcp_scatter.blend"
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_growth_build",
                "arguments": {
                    "spec_json": growth_spec,
                    "out_blend": str(mcp_g_blend),
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "omniforge_scatter_build",
                "arguments": {
                    "spec_json": scatter_spec,
                    "in_blend": str(in_blend),
                    "out_blend": str(mcp_s_blend),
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
    assert len(lines) == 4

    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert "omniforge_growth_build" in tool_names
    assert "omniforge_scatter_build" in tool_names

    assert lines[2]["result"]["isError"] is False
    g_payload = json.loads(lines[2]["result"]["content"][0]["text"])
    assert g_payload["ok"] is True
    assert mcp_g_blend.is_file() and mcp_g_blend.stat().st_size > 0

    assert lines[3]["result"]["isError"] is False
    s_payload = json.loads(lines[3]["result"]["content"][0]["text"])
    assert s_payload["ok"] is True
    assert s_payload["placed_count"] >= 10
    assert mcp_s_blend.is_file() and mcp_s_blend.stat().st_size > 0


# ---------------------------------------------------------------------------
# 6. Phase 5C Audit Regression Tests
# ---------------------------------------------------------------------------


def test_phase5c_audit_regressions_inline_json_glb_collider_offset_ao(tmp_path: Path) -> None:
    # A) Soft-body collider cleanup: OmniForgeCollision modifier removed in finally when freeze_mesh=True
    _reset_scene()
    grid_mesh = bpy.data.meshes.new("RegSoftGrid_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=0.8)
        bm.to_mesh(grid_mesh)
    finally:
        bm.free()
    soft_obj = bpy.data.objects.new("RegSoftGrid", grid_mesh)
    soft_obj.location = (0.0, 0.0, 1.0)
    bpy.context.scene.collection.objects.link(soft_obj)
    collider = _make_icosphere("RegCollider", radius=0.4, subdivisions=2, location=(0.0, 0.0, 0.0))
    assert not any(m.type == "COLLISION" for m in collider.modifiers)

    sb_res = simulate_soft_body_and_freeze(
        soft_obj,
        frame_start=1,
        frame_end=10,
        collision_objs=[collider],
        freeze_mesh=True,
        bpy_mod=bpy,
    )
    assert sb_res.frozen is True
    assert not any(m.name == "OmniForgeCollision" for m in collider.modifiers)
    assert not any(m.type == "COLLISION" for m in collider.modifiers)

    # B) growth.py surface_offset=0.0 default decoupled from obstacle_clearance
    _reset_scene()
    sphere = _make_icosphere("RegSphere", radius=1.0, subdivisions=3)
    surf_att = sample_points_on_surface([sphere], count=140, offset=0.0, seed=21)
    res_surf = generate_space_colonization(
        surf_att,
        roots=[(0.0, 0.0, -1.0)],
        influence_radius=1.2,
        kill_radius=0.22,
        step_size=0.14,
        max_iterations=45,
        max_nodes=500,
        surface_target_objs=[sphere],
        surface_adhesion=0.9,
        obstacle_clearance=0.5,  # large obstacle clearance must NOT push surface adhesion out
        seed=21,
    )
    assert res_surf.nodes.shape[0] > 10
    mean_radial_err = float(np.mean(np.abs(np.linalg.norm(res_surf.nodes, axis=1) - 1.0)))
    assert mean_radial_err < 0.12, f"surface_offset=0.0 was polluted by obstacle_clearance: err={mean_radial_err:.4f}"

    # C) scatter.py ao_radius on small 0.15 m concave L-block (auto + explicit)
    _reset_scene()
    inst_col = bpy.data.collections.new("MiniInsts")
    bpy.context.scene.collection.children.link(inst_col)
    _make_cube("MiniProto", size=0.008, collection=inst_col)
    mini_floor = _make_cube("MiniFloor", size=1.0, location=(0.075, 0.0, 0.0), scale=(0.15, 0.15, 0.01))
    mini_wall = _make_cube("MiniWall", size=1.0, location=(0.0, 0.0, 0.075), scale=(0.01, 0.15, 0.15))

    flt_auto = SurfaceFieldFilter(ao_max=0.75)
    rep_auto = scatter_instances_on_surface(
        [mini_floor, mini_wall],
        inst_col,
        count=20,
        field_filter=flt_auto,
        seed=3,
        name="MiniAO_Auto",
        bpy_mod=bpy,
    )
    assert rep_auto["ok"] is True
    assert rep_auto["placed_count"] >= 8

    flt_explicit = SurfaceFieldFilter.from_dict({"ao_max": 0.75, "ao_radius": 0.08})
    assert flt_explicit.ao_radius == pytest.approx(0.08)
    assert flt_explicit.to_dict()["ao_radius"] == pytest.approx(0.08)
    rep_exp = scatter_instances_on_surface(
        [mini_floor, mini_wall],
        inst_col,
        count=20,
        field_filter=flt_explicit,
        seed=3,
        name="MiniAO_Explicit",
        bpy_mod=bpy,
    )
    assert rep_exp["ok"] is True
    assert rep_exp["placed_count"] >= 8
    exp_pts = _vertex_coords(bpy.data.objects[rep_exp["host_object_name"]])
    corner_d = np.sqrt(exp_pts[:, 0] ** 2 + exp_pts[:, 2] ** 2)
    assert float(np.mean(corner_d)) < 0.09

    # D) CLI growth-build & scatter-build with inline JSON > 350 bytes + round-trip GLB verification
    _reset_scene()
    _make_icosphere("BaseSurface", radius=1.0, subdivisions=3)
    proto_col = bpy.data.collections.new("ScatterProtos")
    bpy.context.scene.collection.children.link(proto_col)
    _make_cube("ProtoBox", size=0.08, collection=proto_col)
    in_blend = tmp_path / "reg_scatter_input.blend"
    save_atomic_compressed_blend(in_blend, bpy_mod=bpy)

    inline_growth = json.dumps(
        {
            "name": "Inline_Long_Growth_Object",
            "roots": [[0.0, 0.0, 0.0]],
            "attractor_volume": {
                "bounds_min": [-1.0, -1.0, 0.5],
                "bounds_max": [1.0, 1.0, 2.0],
                "count": 100,
                "shape": "ellipsoid",
                "seed": 11,
            },
            "influence_radius": 1.6,
            "kill_radius": 0.25,
            "step_size": 0.16,
            "max_iterations": 40,
            "max_nodes": 500,
            "obstacle_clearance": 0.05,
            "surface_adhesion": 0.0,
            "surface_offset": 0.0,
            "convert_to_mesh": True,
            "seed": 11,
        }
    )
    assert len(inline_growth.encode("utf-8")) > 350

    g_blend = tmp_path / "inline_growth.blend"
    g_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "growth-build",
            "--spec-json",
            inline_growth,
            "--out-blend",
            str(g_blend),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert g_proc.returncode == 0, f"Inline growth-build failed: {g_proc.stderr}\n{g_proc.stdout}"
    assert json.loads(g_proc.stdout)["ok"] is True

    inline_scatter = json.dumps(
        {
            "name": "Inline_Long_Scatter_Host",
            "surface_objs": ["BaseSurface"],
            "instance_collection": "ScatterProtos",
            "count": 20,
            "min_spacing": 0.12,
            "scale_range": [0.85, 1.15],
            "align_to_normal": 1.0,
            "random_yaw": True,
            "normal_offset": 0.0,
            "realize_instances": False,
            "max_instances": 1000,
            "field_filter": {
                "normal_dir": [0.0, 0.0, 1.0],
                "min_normal_dot": 0.5,
                "max_normal_dot": 1.0,
                "noise_scale": 0.0,
                "noise_threshold": 0.0,
                "noise_seed": 0,
            },
            "seed": 17,
        }
    )
    assert len(inline_scatter.encode("utf-8")) > 350

    s_blend = tmp_path / "cli_scatter_inline.blend"
    s_glb = tmp_path / "cli_scatter.glb"
    s_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "scatter-build",
            "--spec-json",
            inline_scatter,
            "--in-blend",
            str(in_blend),
            "--out-blend",
            str(s_blend),
            "--out-glb",
            str(s_glb),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert s_proc.returncode == 0, f"Inline scatter-build failed: {s_proc.stderr}\n{s_proc.stdout}"
    s_rep = json.loads(s_proc.stdout)
    assert s_rep["ok"] is True
    assert s_rep["evaluated_verts"] > 0
    assert s_glb.is_file() and s_glb.stat().st_size > 0

    # Round-trip import cli_scatter.glb into a clean scene and verify host_obj mesh is present
    _reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(s_glb))
    imported_host = bpy.data.objects.get(s_rep["host_object_name"])
    assert imported_host is not None, (
        f"Expected {s_rep['host_object_name']!r} in imported GLB, found {[o.name for o in bpy.data.objects]}"
    )
    assert imported_host.type == "MESH"
    assert len(imported_host.data.vertices) >= s_rep["evaluated_verts"]
