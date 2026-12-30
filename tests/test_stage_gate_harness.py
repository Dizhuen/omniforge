"""Live Blender 5.3.1 tests for Stage-Gate FSM harness, JSON playbooks, anti-slop gates, and eye_level/street_showcase."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import bpy
import pytest

from omniforge_core.kernel.asset_library import (
    mark_collection_as_asset,
    save_asset_library_blend,
)
from omniforge_core.kernel.context_builder import build_stage2_codegen_context
from omniforge_core.kernel.contracts import StepContext, load_cartridge_contract
from omniforge_core.kernel.playbooks import STAGE_ORDER, select_playbook
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.kernel.stage_gate import StageGateMachine, StageGateViolationError
from omniforge_core.qa.render_inspect import render_inspect
from omniforge_core.qa.vlm_critic import heuristic_visual_critic

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = REPO_ROOT / "library"


def _png_dimensions(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", raw[16:24])
    return int(w), int(h)


def _build_modular_building_library(target_blend: Path) -> Path:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    asset_col = bpy.data.collections.new("asset::modular_building")
    bpy.context.scene.collection.children.link(asset_col)

    spec = importlib.util.spec_from_file_location(
        "sg_modular_building_v1",
        str(LIB_DIR / "modular_building_v1" / "cartridge.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ctx = StepContext(
        step_id="sg_bldg",
        owned_collection_name="asset::modular_building",
        export_dir=target_blend.parent,
        seed=42,
        _collection=asset_col,
    )
    mod.build(ctx, {"floors": 3, "width_m": 8.0})
    mark_collection_as_asset(
        asset_col,
        description="Modular 3-story building asset",
        tags=("omniforge", "building"),
    )
    return save_asset_library_blend(target_blend, bpy_mod=bpy)


def _write_blockout_ground_cartridge(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "blockout_ground_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {"span_m": {"type": "float", "default": 46.0}},
                "output_socket": "collection",
            }
        ),
        encoding="utf-8",
    )
    (dest_dir / "cartridge.py").write_text(
        "import bmesh, bpy\n"
        "from mathutils import Matrix\n"
        "def build(ctx, params):\n"
        "    span = float(params['span_m'])\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, -0.25)) @ Matrix.Diagonal((span, span, 0.5, 1.0)))\n"
        "    m = bpy.data.meshes.new(f'{ctx.step_id}_pad_mesh')\n"
        "    bm.to_mesh(m)\n"
        "    bm.free()\n"
        "    o = bpy.data.objects.new(f'{ctx.step_id}_pad', m)\n"
        "    o['forge_ground'] = True\n"
        "    ctx.set_forge_role(o, 'render_primary')\n"
        "    ctx.collection.objects.link(o)\n"
        "    # Material intentionally omitted on BLOCKOUT (check_materials=False)\n"
        "    return ctx.collection\n",
        encoding="utf-8",
    )
    return dest_dir


def _write_sloppy_cube_cartridge(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "sloppy_single_cube_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "mesh",
            }
        ),
        encoding="utf-8",
    )
    (dest_dir / "cartridge.py").write_text(
        "import bmesh, bpy\n"
        "from mathutils import Matrix\n"
        "def build(ctx, params):\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 2.0)) @ Matrix.Diagonal((4.0, 4.0, 4.0, 1.0)))\n"
        "    m = bpy.data.meshes.new(f'{ctx.step_id}_slop_mesh')\n"
        "    bm.to_mesh(m)\n"
        "    bm.free()\n"
        "    o = bpy.data.objects.new(f'{ctx.step_id}_slop_cube', m)\n"
        "    ctx.set_forge_role(o, 'render_primary')\n"
        "    ctx.collection.objects.link(o)\n"
        "    return o\n",
        encoding="utf-8",
    )
    return dest_dir


def test_playbook_router_and_context_builder():
    """Deterministic RU/EN routing for all 3 JSON playbooks + fallback + Stage 2 context injection."""
    pb_env_ru = select_playbook("Собери модульный городской квартал с улицей и фонарями")
    assert pb_env_ru.id == "environment_modular"
    assert select_playbook("Build an urban street district exterior").id == "environment_modular"

    pb_prop = select_playbook("Сделай детализированный деревянный ящик (пропс)")
    assert pb_prop.id == "hero_prop"
    assert select_playbook("Detailed hero lantern prop").id == "hero_prop"

    pb_cad = select_playbook("Инженерный кронштейн под 3D печать")
    assert pb_cad.id == "parametric_cad"
    assert select_playbook("Watertight printable CAD bracket").id == "parametric_cad"

    pb_fallback = select_playbook("Abstract sculptural form")
    assert pb_fallback.id == "default_5stage"

    contract = load_cartridge_contract(LIB_DIR / "district_layout_v1")
    ctx = build_stage2_codegen_context(
        contract,
        active_stage="ASSEMBLY_DETAILING",
        playbook=pb_env_ru,
    )
    assert "## Active Stage-Gate & Playbook Constraints" in ctx
    assert '"playbook_id": "environment_modular"' in ctx
    assert '"active_stage": "ASSEMBLY_DETAILING"' in ctx
    assert '"min_collection_instances": 2' in ctx
    assert '"min_unique_meshes": 3' in ctx
    assert '"require_ground_plane": true' in ctx


def test_stage_gate_tool_gating_and_no_skipping(tmp_path: Path):
    """Tool-gating rejects forbidden sockets BEFORE launching any worker; skipping stages raises StageGateViolationError."""
    forge_dir = tmp_path / ".forge"
    pb = select_playbook("city district", explicit_id="environment_modular")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Attempting a mesh step during PLAN_BUDGET must fail BEFORE worker starts
    with pytest.raises(StageGateViolationError) as exc_info:
        fsm.run_stage(
            "PLAN_BUDGET",
            [StepSpec(step_id="illegal_mesh", cartridge_dir=LIB_DIR / "wooden_crate_v1")],
            runner=runner,
            bpy_mod=bpy,
        )
    assert "PLAN_BUDGET" in str(exc_info.value)
    assert "mesh" in str(exc_info.value)
    # Prove worker was NEVER invoked
    assert not (forge_dir / "tmp" / "payload_illegal_mesh.json").exists()
    assert not (forge_dir / "step_outputs" / "illegal_mesh.blend").exists()

    # 2. Attempting to jump straight from PLAN_BUDGET to LOOKDEV_LIGHTING or POLISH_EXPORT must fail
    for skipped_stage in ("BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING", "POLISH_EXPORT"):
        with pytest.raises(StageGateViolationError) as skip_exc:
            fsm.run_stage(skipped_stage, [], runner=runner, bpy_mod=bpy)
        assert "PLAN_BUDGET" in str(skip_exc.value)

    # 3. Complete PLAN_BUDGET validly -> now BLOCKOUT is unlocked, but export_bundle is forbidden in BLOCKOUT
    rec_plan = fsm.run_stage(
        "PLAN_BUDGET",
        [
            StepSpec(
                step_id="plan_budget",
                cartridge_dir=LIB_DIR / "bom_manifest_v1",
                params={"floors": 3, "width_m": 8.0, "district_name": "gate_test"},
                required_table_keys=("district_name", "gross_floor_area_m2"),
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert rec_plan.ok is True
    assert fsm.current_stage == "BLOCKOUT"

    with pytest.raises(StageGateViolationError) as blk_exc:
        fsm.run_stage(
            "BLOCKOUT",
            [StepSpec(step_id="illegal_export", cartridge_dir=LIB_DIR / "glb_export_v1")],
            runner=runner,
            bpy_mod=bpy,
        )
    assert "export_bundle" in str(blk_exc.value)
    assert not (forge_dir / "tmp" / "payload_illegal_export.json").exists()


def test_stage_gate_anti_slop_rejects_single_cube_and_accepts_modular(tmp_path: Path):
    """Anti-slop gate rejects a single monolithic cube on ASSEMBLY_DETAILING and passes modular instances."""
    forge_dir = tmp_path / ".forge"
    asset_lib = _build_modular_building_library(tmp_path / "modular_assets.blend")
    blockout_dir = _write_blockout_ground_cartridge(tmp_path / "blockout_ground")
    sloppy_dir = _write_sloppy_cube_cartridge(tmp_path / "sloppy_cube")

    pb = select_playbook("modular city district", explicit_id="environment_modular")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Stage 1: PLAN_BUDGET
    r1 = fsm.run_stage(
        "PLAN_BUDGET",
        [
            StepSpec(
                step_id="budget_plan",
                cartridge_dir=LIB_DIR / "bom_manifest_v1",
                params={"floors": 3, "width_m": 8.0, "district_name": "anti_slop_test"},
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r1.ok is True

    # Stage 2: BLOCKOUT (no material on ground pad — allowed because check_materials=False in BLOCKOUT)
    r2 = fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="ground_blockout", cartridge_dir=blockout_dir, params={"span_m": 46.0})],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r2.ok is True, r2.gate_errors

    # Stage 3 Attempt 1: Sloppy single cube (0 collection instances, < 3 unique meshes) -> MUST FAIL
    r3_slop = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="slop_attempt", cartridge_dir=sloppy_dir)],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r3_slop.ok is False
    joined = " | ".join(r3_slop.gate_errors)
    assert "min_collection_instances" in joined
    assert "min_unique_meshes" in joined
    # Scene rolled back cleanly (sloppy cube removed, stage NOT advanced)
    assert "slop_attempt_slop_cube" not in bpy.data.objects
    assert fsm.current_stage == "ASSEMBLY_DETAILING"
    assert fsm.stage_statuses["ASSEMBLY_DETAILING"] == "FAILED"

    # Stage 3 Attempt 2: Real modular instances -> MUST PASS
    r3_good = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [
            StepSpec(
                step_id="district_assembly",
                cartridge_dir=LIB_DIR / "district_layout_v1",
                params={
                    "grid_cols": 2,
                    "grid_rows": 2,
                    "lot_spacing_m": 16.0,
                    "asset_library_blend": str(asset_lib),
                    "asset_collection_name": "asset::modular_building",
                    "lamp_count_per_axis": 3,
                },
                seed=101,
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r3_good.ok is True, r3_good.gate_errors
    assert r3_good.gate_metrics["collection_instances"] == 4
    assert r3_good.gate_metrics["unique_mesh_count"] >= 3
    assert fsm.current_stage == "LOOKDEV_LIGHTING"


def test_stage_gate_e2e_five_stage_district(tmp_path: Path):
    """Full 5-stage E2E run of a modular city quarter with eye_level + street_showcase and clean final .blend."""
    forge_dir = tmp_path / ".forge"
    asset_lib = _build_modular_building_library(tmp_path / "e2e_modular_assets.blend")
    blockout_dir = _write_blockout_ground_cartridge(tmp_path / "e2e_blockout_ground")

    # Build street_lamp_v1 as a reusable Collection Asset so multi-part pole+lantern share one grounded AABB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lamp_asset_col = bpy.data.collections.new("asset::street_lamp")
    bpy.context.scene.collection.children.link(lamp_asset_col)
    lamp_spec = importlib.util.spec_from_file_location("sg_street_lamp_v1", str(LIB_DIR / "street_lamp_v1" / "cartridge.py"))
    assert lamp_spec is not None and lamp_spec.loader is not None
    lamp_mod = importlib.util.module_from_spec(lamp_spec)
    lamp_spec.loader.exec_module(lamp_mod)
    lamp_ctx = StepContext(
        step_id="sg_lamp",
        owned_collection_name="asset::street_lamp",
        export_dir=tmp_path,
        seed=43,
        _collection=lamp_asset_col,
    )
    lamp_mod.build(lamp_ctx, {"height_m": 4.2, "arm_length_m": 0.9})
    mark_collection_as_asset(lamp_asset_col, description="Modular street lamp asset", tags=("omniforge", "lamp"))
    lamp_lib = save_asset_library_blend(tmp_path / "e2e_lamp_asset.blend", bpy_mod=bpy)

    lamp_placed_dir = tmp_path / "placed_street_lamp"
    lamp_placed_dir.mkdir()
    (lamp_placed_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "placed_street_lamp_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {
                    "lamp_library_blend": {"type": "str", "default": ""},
                },
                "output_socket": "collection",
            }
        ),
        encoding="utf-8",
    )
    (lamp_placed_dir / "cartridge.py").write_text(
        "import math, bpy\n"
        "from omniforge_core.kernel.asset_library import kitbash_collection_from_library\n"
        "def build(ctx, params):\n"
        "    lib = params['lamp_library_blend']\n"
        "    placements = [(2.4, -2.4, 0.0, 0.0), (-2.4, 2.4, 0.0, math.pi)]\n"
        "    for idx, (x, y, z, yaw) in enumerate(placements):\n"
        "        kitbash_collection_from_library(\n"
        "            library_blend=lib,\n"
        "            asset_collection_name='asset::street_lamp',\n"
        "            target_collection=ctx.collection,\n"
        "            location=(x, y, z),\n"
        "            rotation_z_rad=yaw,\n"
        "            scale=1.0,\n"
        "            instance_name=f'{ctx.step_id}_lamp_{idx}',\n"
        "            realize=False,\n"
        "            bpy_mod=bpy,\n"
        "        )\n"
        "    return ctx.collection\n",
        encoding="utf-8",
    )

    pb = select_playbook("Собери мини-квартал города с домами и фонарями")
    assert pb.id == "environment_modular"
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(
        forge_dir=forge_dir,
        python_executable=sys.executable,
        timeout_sec=90.0,
        max_rss_mib=2048.0,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. PLAN_BUDGET
    rec_plan = fsm.run_stage(
        "PLAN_BUDGET",
        [
            StepSpec(
                step_id="quarter_plan",
                cartridge_dir=LIB_DIR / "bom_manifest_v1",
                params={"floors": 3, "width_m": 8.0, "district_name": "stage_gate_quarter"},
                required_table_keys=("district_name", "gross_floor_area_m2", "materials"),
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert rec_plan.ok is True, rec_plan.gate_errors

    # 2. BLOCKOUT (massing ground pad; check_materials=False)
    rec_blockout = fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="quarter_blockout", cartridge_dir=blockout_dir, params={"span_m": 46.0})],
        runner=runner,
        bpy_mod=bpy,
    )
    assert rec_blockout.ok is True, rec_blockout.gate_errors

    # Remove temporary untextured blockout collection before final modular assembly (simulating blockout replacement)
    # Actually keep a clean material on blockout pad OR replace blockout with district_layout_v1's textured ground:
    from omniforge_core.kernel.merge import remove_step_collection
    from omniforge_core.compat.compat_53 import purge_orphans

    remove_step_collection("forge::step::quarter_blockout", bpy_mod=bpy)
    purge_orphans(bpy_mod=bpy)

    # 3. ASSEMBLY_DETAILING (modular buildings + GN lamps + sidewalk street_lamp_v1)
    rec_assembly = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [
            StepSpec(
                step_id="quarter_district",
                cartridge_dir=LIB_DIR / "district_layout_v1",
                params={
                    "grid_cols": 2,
                    "grid_rows": 2,
                    "lot_spacing_m": 16.0,
                    "asset_library_blend": str(asset_lib),
                    "asset_collection_name": "asset::modular_building",
                    "lamp_count_per_axis": 3,
                },
                seed=3001,
            ),
            StepSpec(
                step_id="quarter_street_lamp",
                cartridge_dir=lamp_placed_dir,
                params={"lamp_library_blend": str(lamp_lib)},
                depends_on=("quarter_district",),
                seed=3002,
            ),
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert rec_assembly.ok is True, rec_assembly.gate_errors
    assert rec_assembly.gate_metrics["collection_instances"] == 6  # 4 buildings + 2 street lamps
    assert rec_assembly.gate_metrics["unique_mesh_count"] >= 3
    assert rec_assembly.gate_metrics["has_ground_plane"] is True

    # 4. LOOKDEV_LIGHTING (Nishita Sky world + existing SUN + check_materials=True + street_showcase + critic)
    world = bpy.data.worlds.new("QuarterSkyWorld")
    bpy.context.scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    bg_node = nt.nodes.new("ShaderNodeBackground")
    bg_node.inputs["Strength"].default_value = 0.6
    sky_node = nt.nodes.new("ShaderNodeTexSky")
    nt.links.new(sky_node.outputs["Color"], bg_node.inputs["Color"])
    nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

    rec_lookdev = fsm.run_stage(
        "LOOKDEV_LIGHTING",
        [],
        runner=runner,
        bpy_mod=bpy,
        vlm_critic=heuristic_visual_critic,
        inspect_mode="street_showcase",
        render_engine="BLENDER_WORKBENCH",
        render_resolution=(256, 256),
    )
    assert rec_lookdev.ok is True, rec_lookdev.gate_errors
    assert rec_lookdev.inspect_result is not None
    assert len(rec_lookdev.inspect_result.image_paths) == 4
    names = [p.name for p in rec_lookdev.inspect_result.image_paths]
    assert any("top_down" in n for n in names)
    assert any("eye_level" in n for n in names)
    assert any("orbit_1" in n for n in names)
    assert any("orbit_2" in n for n in names)
    assert rec_lookdev.vlm_verdict is not None and rec_lookdev.vlm_verdict.passed is True
    assert rec_lookdev.gate_metrics["light_count"] >= 1
    assert rec_lookdev.gate_metrics["world_lighting"] == "ShaderNodeTexSky"

    # Also verify standalone eye_level mode directly
    eye_res = render_inspect(
        forge_dir / "exports" / "standalone_eye_level",
        mode="eye_level",
        engine="BLENDER_WORKBENCH",
        resolution=(192, 192),
        target_collection=bpy.context.scene.collection,
        bpy_mod=bpy,
    )
    assert len(eye_res.image_paths) == 1
    assert eye_res.image_paths[0].is_file() and eye_res.image_paths[0].stat().st_size > 0

    # 5. POLISH_EXPORT (.glb export_bundle + final compressed .blend + 2x2 street_showcase Approval Gate sheet)
    final_blend = forge_dir / "stage_gate_district_final.blend"
    rec_export = fsm.run_stage(
        "POLISH_EXPORT",
        [
            StepSpec(
                step_id="quarter_glb_export",
                cartridge_dir=LIB_DIR / "glb_export_v1",
                params={"height_m": 2.6, "sign_count": 2},
                seed=3003,
            )
        ],
        runner=runner,
        bpy_mod=bpy,
        save_final_blend_path=final_blend,
        emit_approval_gate=True,
    )
    assert rec_export.ok is True, rec_export.gate_errors
    assert all(fsm.stage_statuses[s] == "PASSED" for s in STAGE_ORDER)
    assert final_blend.is_file() and final_blend.stat().st_size > 0

    # Verify GLB export bundle + SHA-256 manifest
    assert rec_export.step_reports[0].worker_result is not None
    assert rec_export.step_reports[0].worker_result.sha256_manifest_path is not None
    assert rec_export.step_reports[0].worker_result.sha256_manifest_path.is_file()

    # Verify Approval Gate JSON and 2x2 contact sheet PNG
    assert rec_export.approval_gate_path is not None and rec_export.approval_gate_path.is_file()
    gate = json.loads(rec_export.approval_gate_path.read_text(encoding="utf-8"))
    assert gate["status"] == "READY_FOR_APPROVAL"
    assert rec_export.contact_sheet_path is not None and rec_export.contact_sheet_path.is_file()
    sheet_w, sheet_h = _png_dimensions(rec_export.contact_sheet_path)
    assert sheet_w == 530 and sheet_h == 530  # 2x2 grid of 256x256 views + 6px padding
    assert rec_export.contact_sheet_path.stat().st_size > 0

    # Verify final .blend has ZERO .001 collection/mesh leaks
    bpy.ops.wm.open_mainfile(filepath=str(final_blend))
    asset_cols = [c.name for c in bpy.data.collections if c.name.startswith("asset::modular_building")]
    assert asset_cols == ["asset::modular_building"], f"Leaked asset collections: {asset_cols}"
    assert not any(".001" in c.name for c in bpy.data.collections), list(bpy.data.collections.keys())
    assert not any(".001" in m.name for m in bpy.data.meshes), list(bpy.data.meshes.keys())
