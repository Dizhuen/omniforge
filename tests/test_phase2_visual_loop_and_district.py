"""Phase 2 tests: Geometry Nodes, Asset Library kitbashing, VLM visual critique auto-repair loop, and Approval Gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bmesh
import bpy

from omniforge_core.kernel.asset_library import (
    kitbash_collection_from_library,
    mark_collection_as_asset,
    save_asset_library_blend,
)
from omniforge_core.kernel.geonodes import create_grid_instance_modifier
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.qa.contact_sheet import build_contact_sheet
from omniforge_core.qa.render_inspect import render_inspect
from omniforge_core.qa.vlm_critic import (
    CritiqueIssue,
    VLMCritiqueVerdict,
    heuristic_visual_critic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = REPO_ROOT / "library"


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
    # 3x2 = 6 cube instances * 8 verts = 48 verts
    assert len(eval_mesh.vertices) == 48
    bpy.data.meshes.remove(eval_mesh)


def test_asset_library_mark_save_and_kitbash(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("asset::crate_unit")
    bpy.context.scene.collection.children.link(col)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    m = bpy.data.meshes.new("crate_m")
    bm.to_mesh(m)
    bm.free()
    o = bpy.data.objects.new("crate_o", m)
    col.objects.link(o)

    mark_collection_as_asset(col, description="Reusable modular crate", tags=("omniforge", "prop"))
    assert col.asset_data is not None
    assert "prop" in [t.name for t in col.asset_data.tags]

    lib_path = save_asset_library_blend(tmp_path / "assets.blend", bpy_mod=bpy)
    assert lib_path.is_file()

    # Load into fresh scene via kitbash_collection_from_library
    bpy.ops.wm.read_factory_settings(use_empty=True)
    step_col = bpy.data.collections.new("forge::step::kitbash_test")
    bpy.context.scene.collection.children.link(step_col)

    placed = kitbash_collection_from_library(
        lib_path,
        "asset::crate_unit",
        step_col,
        location=(5.0, -2.0, 0.0),
        scale=1.5,
        instance_name="inst_a",
        bpy_mod=bpy,
    )
    assert len(placed) == 1
    assert tuple(round(v, 2) for v in placed[0].location) == (5.0, -2.0, 0.0)
    assert tuple(round(v, 2) for v in placed[0].scale) == (1.5, 1.5, 1.5)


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


def test_phase2_district_scene_with_vlm_auto_repair_and_approval_gate(tmp_path: Path):
    """Phase 2 DoD: Assemble modular city quarter (Asset Library + Geometry Nodes + lighting),
    detect visual clipping via VLM critique on attempt 1, auto-repair on attempt 2,
    and emit Approval Gate contact sheet + job_manifest.json.
    """
    forge_dir = tmp_path / ".forge"

    # Step 0: Build a reusable Asset Library .blend containing a modular building asset
    bpy.ops.wm.read_factory_settings(use_empty=True)
    asset_col = bpy.data.collections.new("asset::modular_building")
    bpy.context.scene.collection.children.link(asset_col)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(8.0, 6.0, 10.0), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, 5.0), verts=bm.verts)
    m = bpy.data.meshes.new("asset_bldg_mesh")
    bm.to_mesh(m)
    bm.free()
    bobj = bpy.data.objects.new("asset_bldg_obj", m)
    bobj["forge_role"] = "render_primary"
    asset_col.objects.link(bobj)
    mark_collection_as_asset(asset_col, description="Modular 3-story building block", tags=("omniforge", "building"))
    asset_lib_path = save_asset_library_blend(tmp_path / "modular_assets.blend", bpy_mod=bpy)

    # Clear main scene and run multi-step district assembly via ForgeRunner
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(
        forge_dir=forge_dir,
        python_executable=sys.executable,
        timeout_sec=90.0,
        max_rss_mib=2048.0,
    )

    vlm_calls = {"district_quarter": 0}

    def vlm_critic_with_clipping_repair(step_id: str, image_paths, task_goal: str) -> VLMCritiqueVerdict:
        # First verify renders are genuinely non-blank via offline pixel sanity check
        baseline = heuristic_visual_critic(step_id, image_paths, task_goal=task_goal)
        if not baseline.passed:
            return baseline

        if step_id == "district_quarter":
            vlm_calls[step_id] += 1
            if vlm_calls[step_id] == 1:
                return VLMCritiqueVerdict(
                    passed=False,
                    severity="critical",
                    summary="Buildings clip across the central road (lot_spacing_m too small).",
                    issues=(
                        CritiqueIssue(
                            category="clipping",
                            severity="critical",
                            description="Adjacent modular buildings overlap the 3.6m central road.",
                            suggested_fix="Increase lot_spacing_m from 8.0 to 16.0.",
                        ),
                    ),
                    image_paths=tuple(str(p) for p in image_paths),
                )
        return baseline

    def on_repair(step: StepSpec, attempt: int, feedback: str):
        if step.step_id == "district_quarter" and "clipping" in feedback.lower():
            repaired = dict(step.params)
            repaired["lot_spacing_m"] = 16.0
            return repaired
        return None

    steps = [
        StepSpec(
            step_id="district_quarter",
            cartridge_dir=LIB_DIR / "district_layout_v1",
            params={
                "grid_cols": 2,
                "grid_rows": 2,
                "lot_spacing_m": 8.0,  # Intentionally too tight on attempt 1
                "asset_library_blend": str(asset_lib_path),
                "asset_collection_name": "asset::modular_building",
                "lamp_count_per_axis": 2,
            },
            seed=2026,
            render_inspect_mode="orbit_4view",
            render_engine="BLENDER_WORKBENCH",
            render_resolution=(128, 128),
            estimated_scene_mib=350.0,  # Triggers gpu_host classification in job_manifest.json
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
        vlm_critic=vlm_critic_with_clipping_repair,
        stage_name="phase2_district",
        emit_approval_gate=True,
    )

    assert len(reports) == 2
    assert reports[0].ok is True
    assert reports[0].attempts == 2  # Auto-repaired after VLM critique on attempt 1
    assert reports[0].vlm_verdict is not None and reports[0].vlm_verdict.passed is True
    assert reports[1].ok is True

    # Verify Approval Gate manifest + stitched contact sheet PNG
    gate_path = forge_dir / "approval_gate.json"
    assert gate_path.is_file()
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate["status"] == "READY_FOR_APPROVAL"
    assert gate["contact_sheet"] is not None
    assert Path(gate["contact_sheet"]).is_file()
    assert Path(gate["contact_sheet"]).stat().st_size > 0

    # Verify job_manifest.json flagged the 350 MiB district step for GPU offload
    jm = json.loads((forge_dir / "job_manifest.json").read_text(encoding="utf-8"))
    assert jm["summary"]["gpu_offload_count"] == 1
