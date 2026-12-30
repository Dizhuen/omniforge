"""Phase 2 & 2.5 tests: Geometry Nodes, true Collection Instancing, real 3D clipping auto-repair, and Approval Gate."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

from omniforge_core.kernel.asset_library import (
    kitbash_collection_from_library,
    mark_collection_as_asset,
    save_asset_library_blend,
)
from omniforge_core.kernel.contracts import StepContext
from omniforge_core.kernel.geonodes import create_grid_instance_modifier
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.qa.checks import SpatialQAConfig
from omniforge_core.qa.contact_sheet import build_contact_sheet
from omniforge_core.qa.render_inspect import render_inspect
from omniforge_core.qa.vlm_critic import heuristic_visual_critic

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = REPO_ROOT / "library"


def _pairwise_distances(points: list[Vector]) -> list[float]:
    dists = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dists.append((points[i] - points[j]).length)
    return dists


def test_geometry_nodes_grid_instancing_live():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    proto_col = bpy.data.collections.new("proto_col")
    bpy.context.scene.collection.children.link(proto_col)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    pm = bpy.data.meshes.new("proto_cube")
    bm.to_mesh(pm)
    bm.free()
    pobj = bpy.data.objects.new("proto_cube_obj", pm)
    proto_col.objects.link(pobj)

    host_mesh = bpy.data.meshes.new("host_mesh")
    host_obj = bpy.data.objects.new("host_obj", host_mesh)
    bpy.context.scene.collection.objects.link(host_obj)

    mod, ng = create_grid_instance_modifier(
        host_obj,
        proto_col,
        size_x=10.0,
        size_y=10.0,
        vertices_x=3,
        vertices_y=2,
        realize_instances=True,
        bpy_mod=bpy,
    )
    assert mod.type == "NODES"
    assert mod.node_group == ng

    deps = bpy.context.evaluated_depsgraph_get()
    eval_mesh = bpy.data.meshes.new_from_object(host_obj.evaluated_get(deps))
    assert len(eval_mesh.vertices) == 48
    bpy.data.meshes.remove(eval_mesh)


def test_asset_library_mark_save_and_kitbash(tmp_path: Path):
    """Verify true Collection Instancing (zero mesh duplication) and rotation-invariant multi-object placement."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("asset::multi_part_house")
    bpy.context.scene.collection.children.link(col)

    parts_spec = [
        ("part_body", (0.0, 0.0, 2.0), (4.0, 3.0, 4.0)),
        ("part_roof", (0.4, -0.3, 4.6), (4.4, 3.4, 0.8)),
        ("part_porch_lantern", (2.6, 1.3, 1.1), (0.5, 0.5, 2.2)),
    ]
    ref_centers: list[Vector] = []
    for pname, loc, scale in parts_spec:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        m = bpy.data.meshes.new(f"{pname}_mesh")
        bm.to_mesh(m)
        bm.free()
        obj = bpy.data.objects.new(pname, m)
        obj.location = loc
        obj.scale = scale
        obj["forge_role"] = "render_primary"
        col.objects.link(obj)
        ref_centers.append(Vector(loc))

    ref_dists = _pairwise_distances(ref_centers)

    mark_collection_as_asset(col, description="3-part modular house", tags=("omniforge", "building"))
    assert col.asset_data is not None
    assert "building" in [t.name for t in col.asset_data.tags]

    lib_path = save_asset_library_blend(tmp_path / "multi_assets.blend", bpy_mod=bpy)
    assert lib_path.is_file()

    # Load into fresh scene and place 4 times at 0, 90, 180, 270 degrees via Collection Instancing
    bpy.ops.wm.read_factory_settings(use_empty=True)
    step_col = bpy.data.collections.new("forge::step::kitbash_test")
    bpy.context.scene.collection.children.link(step_col)

    angles_deg = (0.0, 90.0, 180.0, 270.0)
    placements = [(0.0, 0.0, 0.0), (15.0, 0.0, 0.0), (15.0, 15.0, 0.0), (0.0, 15.0, 0.0)]
    inst_objs = []
    for deg, loc in zip(angles_deg, placements):
        placed = kitbash_collection_from_library(
            lib_path,
            "asset::multi_part_house",
            step_col,
            location=loc,
            rotation_z_rad=math.radians(deg),
            scale=1.0,
            instance_name=f"house_{int(deg)}",
            realize=False,
            bpy_mod=bpy,
        )
        assert len(placed) == 1
        inst_objs.append(placed[0])

    # (a) True instancing: unique mesh count stays strictly at 3 (not 3 * 4 = 12)
    assert len(bpy.data.meshes) == 3

    # Update view layer so matrix_world is current
    bpy.context.view_layer.update()

    # (b) Pairwise distances between child parts stay strictly invariant within 1e-4
    for inst in inst_objs:
        assert inst.type == "EMPTY"
        assert inst.instance_type == "COLLECTION"
        assert inst.instance_collection is not None
        world_centers = [
            (inst.matrix_world @ child.matrix_world).to_translation()
            for child in inst.instance_collection.all_objects
        ]
        dists = _pairwise_distances(world_centers)
        for d_ref, d_got in zip(ref_dists, dists):
            assert abs(d_ref - d_got) < 1e-4, f"Asset fell apart under rotation: {d_ref} vs {d_got}"

    # Also verify realize=True preserves exact relative geometry at 90 and 270 degrees
    for deg in (90.0, 270.0):
        realized = kitbash_collection_from_library(
            lib_path,
            "asset::multi_part_house",
            step_col,
            location=(-15.0, deg * 0.1, 0.0),
            rotation_z_rad=math.radians(deg),
            scale=1.0,
            instance_name=f"realized_{int(deg)}",
            realize=True,
            bpy_mod=bpy,
        )
        bpy.context.view_layer.update()
        assert len(realized) == 3
        r_centers = [o.matrix_world.to_translation() for o in realized]
        for d_ref, d_got in zip(ref_dists, _pairwise_distances(r_centers)):
            assert abs(d_ref - d_got) < 1e-4


def test_orbit_4view_heuristic_critic_and_contact_sheet(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("forge::step::orbit_test")
    bpy.context.scene.collection.children.link(col)

    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=1.2, radius2=0.4, depth=2.5)
    m = bpy.data.meshes.new("cone_m")
    bm.to_mesh(m)
    bm.free()
    obj = bpy.data.objects.new("cone_obj", m)
    obj["forge_role"] = "render_primary"
    col.objects.link(obj)

    res = render_inspect(
        tmp_path / "orbit",
        mode="orbit_4view",
        engine="BLENDER_WORKBENCH",
        resolution=(128, 128),
        target_collection=col,
        bpy_mod=bpy,
    )
    assert len(res.image_paths) == 4

    verdict = heuristic_visual_critic("orbit_test", res.image_paths, task_goal="Render cone from 4 angles")
    assert verdict.passed is True
    assert verdict.severity == "ok"

    sheet = build_contact_sheet(res.image_paths, tmp_path / "sheet.png", cols=2, bpy_mod=bpy)
    assert sheet.is_file()
    assert sheet.stat().st_size > 0


def _build_modular_building_asset_library(target_blend: Path) -> Path:
    """Build a real multi-object modular_building_v1 asset (facade + windows + roof + materials)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    asset_col = bpy.data.collections.new("asset::modular_building")
    bpy.context.scene.collection.children.link(asset_col)

    spec = importlib.util.spec_from_file_location(
        "modular_building_v1_mod",
        str(LIB_DIR / "modular_building_v1" / "cartridge.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ctx = StepContext(
        step_id="asset_bldg",
        owned_collection_name="asset::modular_building",
        export_dir=target_blend.parent,
        seed=7,
        _collection=asset_col,
    )
    mod.build(ctx, {"floors": 3, "width_m": 8.0})
    assert len(list(asset_col.all_objects)) == 3  # facade + windows + roof

    mark_collection_as_asset(
        asset_col,
        description="Modular 3-story building (facade + windows + roof)",
        tags=("omniforge", "building"),
    )
    return save_asset_library_blend(target_blend, bpy_mod=bpy)


def test_phase2_district_scene_with_real_clipping_repair_and_approval_gate(tmp_path: Path):
    """Assemble a modular city quarter using real multi-object modular_building_v1 instances.

    Attempt 1 uses lot_spacing_m=7.0, causing real 3D AABB clipping detected by checks.py.
    on_repair reads the real 'clipping' QA error and increases lot_spacing_m to 16.0.
    Attempt 2 passes overlap, grounding, and material QA + orbit_4view render_inspect + heuristic check.
    """
    forge_dir = tmp_path / ".forge"
    asset_lib_path = _build_modular_building_asset_library(tmp_path / "modular_assets.blend")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(
        forge_dir=forge_dir,
        python_executable=sys.executable,
        timeout_sec=90.0,
        max_rss_mib=2048.0,
    )

    repair_log: list[str] = []

    def on_repair(step: StepSpec, attempt: int, feedback: str):
        repair_log.append(feedback)
        if step.step_id == "district_quarter" and "clipping" in feedback.lower():
            repaired = dict(step.params)
            repaired["lot_spacing_m"] = 16.0
            return repaired
        return None

    final_blend = forge_dir / "district_final.blend"

    steps = [
        StepSpec(
            step_id="district_quarter",
            cartridge_dir=LIB_DIR / "district_layout_v1",
            params={
                "grid_cols": 2,
                "grid_rows": 2,
                "lot_spacing_m": 7.0,  # Physically overlaps 8.5m-wide buildings on attempt 1
                "asset_library_blend": str(asset_lib_path),
                "asset_collection_name": "asset::modular_building",
                "lamp_count_per_axis": 3,
            },
            seed=2026,
            render_inspect_mode="orbit_4view",
            render_engine="BLENDER_WORKBENCH",
            render_resolution=(192, 192),
            estimated_scene_mib=350.0,
            spatial_qa=SpatialQAConfig(
                check_overlap=True,
                overlap_epsilon=0.05,
                check_grounding=True,
                ground_z=0.0,
                ground_tolerance=0.2,
                max_penetration=0.2,
                check_materials=True,
            ),
            task_goal="Assemble 2x2 modular city quarter with roads, sun light, and Geometry Nodes lamps",
        ),
        StepSpec(
            step_id="district_bom",
            cartridge_dir=LIB_DIR / "bom_manifest_v1",
            params={"floors": 3, "width_m": 8.0, "district_name": "phase2_quarter"},
            depends_on=("district_quarter",),
            seed=2027,
            required_table_keys=("district_name", "gross_floor_area_m2", "materials"),
        ),
    ]

    reports = runner.run_dag(
        steps,
        bpy_mod=bpy,
        create_pre_snapshot=True,
        on_repair=on_repair,
        vlm_critic=heuristic_visual_critic,
        stage_name="phase2_district",
        emit_approval_gate=True,
        save_final_blend_path=final_blend,
    )

    assert len(reports) == 2
    assert reports[0].ok is True
    assert reports[0].attempts == 2
    assert len(repair_log) == 1
    assert "clipping" in repair_log[0].lower()
    assert reports[0].vlm_verdict is not None and reports[0].vlm_verdict.passed is True
    assert reports[1].ok is True
    assert final_blend.is_file() and final_blend.stat().st_size > 0

    # Verify true Collection Instancing in merged scene (4 building Empties sharing 3 building meshes)
    dist_col = bpy.data.collections.get("forge::step::district_quarter")
    assert dist_col is not None
    inst_empties = [
        o for o in dist_col.all_objects
        if o.type == "EMPTY" and o.instance_type == "COLLECTION"
    ]
    assert len(inst_empties) == 4

    # Strict leak check after retry rollback: exactly ONE asset::modular_building (no .001)
    # and exact expected unique mesh count (3 ground/roads + 3 modular_building + 1 gn_lamps = 7)
    asset_cols = [c.name for c in bpy.data.collections if c.name.startswith("asset::modular_building")]
    assert asset_cols == ["asset::modular_building"], f"Leaked asset collections: {asset_cols}"
    assert not any(".001" in c.name for c in bpy.data.collections), list(bpy.data.collections.keys())
    assert len(bpy.data.meshes) == 7, f"Expected 7 unique meshes without retry leaks, got {len(bpy.data.meshes)}: {list(bpy.data.meshes.keys())}"
    assert not any(".001" in m.name for m in bpy.data.meshes), list(bpy.data.meshes.keys())
    assert reports[0].qa_result is not None
    assert reports[0].qa_result.metrics["total_verts"] > reports[0].qa_result.metrics["unique_verts"]
    assert reports[0].qa_result.metrics["unique_mesh_count"] == 7

    gate_path = forge_dir / "approval_gate.json"
    assert gate_path.is_file()
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate["status"] == "READY_FOR_APPROVAL"
    assert gate["contact_sheet"] is not None
    assert Path(gate["contact_sheet"]).is_file()
    assert Path(gate["contact_sheet"]).stat().st_size > 0

    jm = json.loads((forge_dir / "job_manifest.json").read_text(encoding="utf-8"))
    assert jm["summary"]["gpu_offload_count"] == 1
