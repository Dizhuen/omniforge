"""Live Blender 5.3.1 tests for Stage-Gate FSM harness, JSON playbooks, anti-slop gates, and eye_level/street_showcase."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import bmesh
import pytest
from mathutils import Matrix

from omniforge_core.kernel.asset_library import (
    mark_collection_as_asset,
    save_asset_library_blend,
)
from omniforge_core.kernel.context_builder import build_stage2_codegen_context
from omniforge_core.kernel.contracts import StepContext, load_cartridge_contract
from omniforge_core.kernel.playbooks import STAGE_ORDER, select_playbook
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.kernel.stage_gate import (
    StageGateMachine,
    StageGateViolationError,
    _merge_spatial_qa,
)
from omniforge_core.qa.checks import (
    SpatialQAConfig,
    _iter_referenced_meshes,
    check_export_bundle,
    check_mesh_or_collection,
)
from omniforge_core.qa.render_inspect import (
    _compute_scene_bounds_detailed,
    _eye_level_view,
    render_inspect,
)
from omniforge_core.qa.vlm_critic import _decode_png_stats, heuristic_visual_critic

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


def _write_failing_cartridge(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "always_fails_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "mesh",
            }
        ),
        encoding="utf-8",
    )
    (dest_dir / "cartridge.py").write_text(
        "def build(ctx, params):\n"
        "    raise RuntimeError('Intentional step 2 failure for rollback test')\n",
        encoding="utf-8",
    )
    return dest_dir


def _write_open_nonmanifold_cartridge(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "open_box_nonmanifold_v1",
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
        "    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.5)))\n"
        "    bm.faces.ensure_lookup_table()\n"
        "    # Delete top face to create a hole with 4 non-manifold boundary edges\n"
        "    top_face = max(bm.faces, key=lambda f: f.calc_center_median().z)\n"
        "    bm.faces.remove(top_face)\n"
        "    m = bpy.data.meshes.new(f'{ctx.step_id}_open_mesh')\n"
        "    bm.to_mesh(m)\n"
        "    bm.free()\n"
        "    o = bpy.data.objects.new(f'{ctx.step_id}_open_box', m)\n"
        "    ctx.set_forge_role(o, 'render_primary')\n"
        "    ctx.collection.objects.link(o)\n"
        "    return o\n",
        encoding="utf-8",
    )
    return dest_dir


def _write_watertight_cad_cartridge(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "watertight_cad_block_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {"subdiv": {"type": "int", "default": 1}},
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
        "    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.5)))\n"
        "    cuts = int(params['subdiv'])\n"
        "    if cuts > 0:\n"
        "        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)\n"
        "    m = bpy.data.meshes.new(f'{ctx.step_id}_cad_mesh')\n"
        "    bm.to_mesh(m)\n"
        "    bm.free()\n"
        "    o = bpy.data.objects.new(f'{ctx.step_id}_cad_part', m)\n"
        "    ctx.set_forge_role(o, 'render_primary')\n"
        "    ctx.collection.objects.link(o)\n"
        "    return o\n",
        encoding="utf-8",
    )
    return dest_dir


def test_playbook_router_and_context_builder():
    """Deterministic RU/EN routing for all 3 JSON playbooks + word-boundary hygiene + Stage 2 context injection."""
    pb_env_ru = select_playbook("Собери модульный городской квартал с улицей и фонарями")
    assert pb_env_ru.id == "environment_modular"
    assert select_playbook("Build an urban street district exterior").id == "environment_modular"

    pb_prop = select_playbook("Сделай детализированный деревянный ящик (пропс)")
    assert pb_prop.id == "hero_prop"
    assert select_playbook("Detailed hero lantern prop").id == "hero_prop"
    assert select_playbook("Сделай деревянный стол").id == "hero_prop"

    # Word-boundary hygiene: 'столица' must NOT match 'стол', 'facade' must NOT match 'cad'
    assert select_playbook("Абстрактная столица будущего").id == "default_5stage"
    assert select_playbook("Abstract facade sculpture").id == "default_5stage"
    # Word-boundary hygiene for >= 5-char keywords: 'tablet' != 'table', 'chairman' != 'chair'
    assert select_playbook("Sleek modern tablet device").id == "default_5stage"
    assert select_playbook("Corporate chairman portrait").id == "default_5stage"
    assert select_playbook("Wooden table and chairs").id == "hero_prop"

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
    assert '"replaces_stages": [' in ctx


def test_merge_spatial_qa_protects_playbook_thresholds():
    """A step's SpatialQAConfig must never weaken numeric thresholds defined by the playbook."""
    policy_sqa = SpatialQAConfig(
        check_overlap=True,
        overlap_epsilon=0.05,
        check_grounding=True,
        ground_z=1.2,
        ground_tolerance=0.15,
        max_penetration=0.20,
        check_materials=True,
    )
    lax_step_sqa = SpatialQAConfig(
        check_overlap=False,
        overlap_epsilon=5.0,
        check_grounding=False,
        ground_z=0.0,
        ground_tolerance=4.0,
        max_penetration=3.0,
        check_materials=False,
    )
    merged = _merge_spatial_qa(policy_sqa, lax_step_sqa)
    assert merged is not None
    assert merged.check_overlap is True
    assert merged.check_grounding is True
    assert merged.check_materials is True
    assert merged.overlap_epsilon == pytest.approx(0.05)
    assert merged.ground_tolerance == pytest.approx(0.15)
    assert merged.max_penetration == pytest.approx(0.20)
    assert merged.ground_z == pytest.approx(1.2)

    # Stricter step thresholds tighten the effective threshold, and explicit non-zero ground_z is respected
    strict_step_sqa = SpatialQAConfig(
        check_overlap=True,
        overlap_epsilon=0.01,
        check_grounding=True,
        ground_z=2.5,
        ground_tolerance=0.05,
        max_penetration=0.10,
    )
    merged_strict = _merge_spatial_qa(policy_sqa, strict_step_sqa)
    assert merged_strict is not None
    assert merged_strict.overlap_epsilon == pytest.approx(0.01)
    assert merged_strict.ground_tolerance == pytest.approx(0.05)
    assert merged_strict.max_penetration == pytest.approx(0.10)
    assert merged_strict.ground_z == pytest.approx(2.5)


def test_checks_instance_nan_transform_second_instance():
    """NaN in the 2nd EMPTY instance's matrix_world must fail QA even when 1st instance shares the same mesh."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    asset_col = bpy.data.collections.new("asset::nan_box")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    m = bpy.data.meshes.new("nan_box_mesh")
    bm.to_mesh(m)
    bm.free()
    obj = bpy.data.objects.new("nan_box_obj", m)
    asset_col.objects.link(obj)

    scene_col = bpy.data.collections.new("test_nan_instances")
    bpy.context.scene.collection.children.link(scene_col)

    e1 = bpy.data.objects.new("inst_ok", None)
    e1.instance_type = "COLLECTION"
    e1.instance_collection = asset_col
    e1.location = (0.0, 0.0, 0.5)
    scene_col.objects.link(e1)

    e2 = bpy.data.objects.new("inst_nan", None)
    e2.instance_type = "COLLECTION"
    e2.instance_collection = asset_col
    e2.location = (float("nan"), 0.0, 0.5)
    scene_col.objects.link(e2)
    bpy.context.view_layer.update()

    qa = check_mesh_or_collection(scene_col, socket="collection")
    assert qa.passed is False
    assert any("non-finite world transform" in err for err in qa.errors), qa.errors


def test_eye_level_framing_uses_structure_bounds_and_contact_sheet(tmp_path: Path):
    """eye_level frames against non-ground structures at ground_z+1.7m, and street_showcase can save 2x2 contact sheet."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("eye_framing_test")
    bpy.context.scene.collection.children.link(col)

    # Huge 200m x 200m ground plane (top at z=0.0)
    bm_g = bmesh.new()
    bmesh.ops.create_cube(bm_g, size=1.0, matrix=Matrix.Translation((0.0, 0.0, -0.25)) @ Matrix.Diagonal((200.0, 200.0, 0.5, 1.0)))
    mg = bpy.data.meshes.new("huge_ground_mesh")
    bm_g.to_mesh(mg)
    bm_g.free()
    og = bpy.data.objects.new("huge_ground", mg)
    og["forge_ground"] = True
    col.objects.link(og)

    # Compact 12m x 12m building cluster (x,y in [-6, 6], z in [0, 8])
    for name, cx, cy in (("bldg_a", -4.0, 0.0), ("bldg_b", 4.0, 0.0)):
        bm_b = bmesh.new()
        bmesh.ops.create_cube(bm_b, size=1.0, matrix=Matrix.Translation((cx, cy, 4.0)) @ Matrix.Diagonal((4.0, 12.0, 8.0, 1.0)))
        mb = bpy.data.meshes.new(f"{name}_mesh")
        bm_b.to_mesh(mb)
        bm_b.free()
        ob = bpy.data.objects.new(name, mb)
        col.objects.link(ob)

    bpy.context.view_layer.update()
    bounds = _compute_scene_bounds_detailed(list(col.all_objects), default_ground_z=0.0)
    assert bounds.ground_z == pytest.approx(0.0, abs=1e-4)
    assert bounds.min_xyz[0] == pytest.approx(-100.0, abs=1e-3)
    assert bounds.struct_min_xyz[0] == pytest.approx(-6.0, abs=1e-3)
    assert bounds.struct_max_xyz[0] == pytest.approx(6.0, abs=1e-3)

    view_name, cam_pos, target_xyz, _ = _eye_level_view(bounds)
    assert view_name == "eye_level"
    assert cam_pos[2] == pytest.approx(1.7, abs=1e-4)
    # Camera must stand in front of facades (~ -8.5m), NOT beyond the -100m ground plane edge
    assert -15.0 < cam_pos[1] < -6.0, f"Unexpected eye_level cam_y={cam_pos[1]}"
    assert target_xyz[2] > cam_pos[2]

    res = render_inspect(
        tmp_path / "showcase_out",
        mode="street_showcase",
        engine="BLENDER_WORKBENCH",
        resolution=(128, 128),
        target_collection=None,
        ground_z=0.0,
        save_contact_sheet=True,
        bpy_mod=bpy,
    )
    assert len(res.image_paths) == 4
    assert res.contact_sheet_path is not None and res.contact_sheet_path.is_file()
    w, h = _png_dimensions(res.contact_sheet_path)
    assert w == 274 and h == 274  # 2x2 grid of 128x128 + 6px padding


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
    assert not (forge_dir / "tmp" / "payload_illegal_mesh.json").exists()
    assert not (forge_dir / "step_outputs" / "illegal_mesh.blend").exists()

    # 2. Attempting to jump straight from PLAN_BUDGET to later stages must fail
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


def test_stage_gate_multistep_rollback_on_step2_failure(tmp_path: Path):
    """When step 1 succeeds and step 2 fails within the same stage, pre_stage_snap rolls back all step 1 objects."""
    forge_dir = tmp_path / ".forge"
    blockout_dir = _write_blockout_ground_cartridge(tmp_path / "ms_ground")
    failing_dir = _write_failing_cartridge(tmp_path / "ms_fail")

    pb = select_playbook("city district", explicit_id="environment_modular")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable, max_attempts=1)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    r1 = fsm.run_stage(
        "PLAN_BUDGET",
        [
            StepSpec(
                step_id="ms_plan",
                cartridge_dir=LIB_DIR / "bom_manifest_v1",
                params={"floors": 2, "width_m": 6.0, "district_name": "rollback_test"},
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r1.ok is True

    r2 = fsm.run_stage(
        "BLOCKOUT",
        [
            StepSpec(step_id="ms_step1_pad", cartridge_dir=blockout_dir, params={"span_m": 20.0}),
            StepSpec(step_id="ms_step2_boom", cartridge_dir=failing_dir, depends_on=("ms_step1_pad",)),
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r2.ok is False
    assert fsm.stage_statuses["BLOCKOUT"] == "FAILED"
    # Step 1 succeeded inside the DAG, but step 2 failed -> full stage rollback must leave 0 objects from step 1
    assert "forge::step::ms_step1_pad" not in bpy.data.collections
    assert not any(o.name.startswith("ms_step1_pad") for o in bpy.data.objects)
    assert len(bpy.data.objects) == 0


def test_stage_gate_invalidation_on_stage_rerun(tmp_path: Path):
    """Re-running an already PASSED stage k removes later-stage collections, clears stale PNGs, and resets stages > k."""
    forge_dir = tmp_path / ".forge"
    blockout_dir = _write_blockout_ground_cartridge(tmp_path / "inv_ground")
    box_dir = _write_sloppy_cube_cartridge(tmp_path / "inv_box")
    asset_lib = _build_modular_building_library(tmp_path / "inv_assets.blend")

    pb = select_playbook("city district", explicit_id="environment_modular")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    assert fsm.run_stage(
        "PLAN_BUDGET",
        [StepSpec(step_id="inv_plan", cartridge_dir=LIB_DIR / "bom_manifest_v1", params={"district_name": "inv"})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="inv_blk", cartridge_dir=blockout_dir, params={"span_m": 46.0})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [
            StepSpec(
                step_id="inv_asm",
                cartridge_dir=LIB_DIR / "district_layout_v1",
                params={
                    "grid_cols": 2,
                    "grid_rows": 2,
                    "lot_spacing_m": 16.0,
                    "asset_library_blend": str(asset_lib),
                    "asset_collection_name": "asset::modular_building",
                    "lamp_count_per_axis": 2,
                },
                render_inspect_mode="hero_shot",
            )
        ],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.stage_statuses["ASSEMBLY_DETAILING"] == "PASSED"
    assert fsm.current_stage == "LOOKDEV_LIGHTING"
    assert "forge::step::inv_asm" in bpy.data.collections
    old_asm_pngs = list(fsm._stage_inspect_images["ASSEMBLY_DETAILING"])
    assert len(old_asm_pngs) == 1
    assert old_asm_pngs[0] in fsm._collected_inspect_images

    # Re-run BLOCKOUT (stage k=1) with a regular (non-forge_ground) mesh + ground pad:
    # stale ASSEMBLY_DETAILING collection must be removed so it causes ZERO false clipping,
    # and stale ASSEMBLY_DETAILING PNGs must be cleared from inspection history.
    r2_again = fsm.run_stage(
        "BLOCKOUT",
        [
            StepSpec(step_id="inv_blk", cartridge_dir=blockout_dir, params={"span_m": 40.0}),
            StepSpec(step_id="inv_blk_box", cartridge_dir=box_dir, depends_on=("inv_blk",)),
        ],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r2_again.ok is True, r2_again.gate_errors
    assert "forge::step::inv_asm" not in bpy.data.collections
    assert fsm._stage_collections["ASSEMBLY_DETAILING"] == []
    assert fsm._stage_inspect_images["ASSEMBLY_DETAILING"] == []
    for old_png in old_asm_pngs:
        assert old_png not in fsm._collected_inspect_images
    assert fsm.stage_statuses["BLOCKOUT"] == "PASSED"
    assert fsm.stage_statuses["ASSEMBLY_DETAILING"] == "PENDING"
    assert fsm.stage_statuses["LOOKDEV_LIGHTING"] == "PENDING"
    assert fsm.stage_statuses["POLISH_EXPORT"] == "PENDING"
    assert fsm.current_stage == "ASSEMBLY_DETAILING"

    # Jumping straight to LOOKDEV_LIGHTING must now be blocked
    with pytest.raises(StageGateViolationError) as exc_info:
        fsm.run_stage("LOOKDEV_LIGHTING", [], runner=runner, bpy_mod=bpy)
    assert "ASSEMBLY_DETAILING" in str(exc_info.value)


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
    assert "forge::step::ground_blockout" in bpy.data.collections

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
    # Scene rolled back cleanly: sloppy cube removed AND BLOCKOUT pad restored!
    assert "slop_attempt_slop_cube" not in bpy.data.objects
    assert "forge::step::ground_blockout" in bpy.data.collections
    assert fsm.current_stage == "ASSEMBLY_DETAILING"
    assert fsm.stage_statuses["ASSEMBLY_DETAILING"] == "FAILED"

    # Stage 3 Attempt 2: Real modular instances -> MUST PASS and auto-replace BLOCKOUT collection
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
    assert "forge::step::ground_blockout" not in bpy.data.collections
    assert r3_good.gate_metrics["collection_instances"] == 4
    assert r3_good.gate_metrics["unique_mesh_count"] >= 3
    assert fsm.current_stage == "LOOKDEV_LIGHTING"


def test_stage_gate_hero_prop_playbook(tmp_path: Path):
    """Live StageGateMachine test for hero_prop.json: FAIL at < 24 polys, PASS with normal prop."""
    forge_dir = tmp_path / ".forge"
    sloppy_dir = _write_sloppy_cube_cartridge(tmp_path / "hp_slop")

    pb = select_playbook("Detailed wooden crate hero prop", explicit_id="hero_prop")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    assert fsm.run_stage(
        "PLAN_BUDGET",
        [StepSpec(step_id="hp_plan", cartridge_dir=LIB_DIR / "bom_manifest_v1", params={"district_name": "crate"})],
        runner=runner,
        bpy_mod=bpy,
    ).ok

    assert fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="hp_blk", cartridge_dir=sloppy_dir)],
        runner=runner,
        bpy_mod=bpy,
    ).ok

    # ASSEMBLY_DETAILING with 6-poly cube (< 24 polys) -> MUST FAIL (auto-replaces BLOCKOUT via playbook)
    r_fail = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="hp_lowpoly", cartridge_dir=sloppy_dir)],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r_fail.ok is False
    assert any("min_polys" in e for e in r_fail.gate_errors), r_fail.gate_errors
    assert "hp_lowpoly_slop_cube" not in bpy.data.objects
    assert "forge::step::hp_blk" in bpy.data.collections

    # ASSEMBLY_DETAILING with wooden_crate_v1 (>= 24 polys) -> MUST PASS and auto-replace BLOCKOUT
    r_pass = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="hp_crate", cartridge_dir=LIB_DIR / "wooden_crate_v1", params={"size_m": 1.2, "slat_count": 4})],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r_pass.ok is True, r_pass.gate_errors
    assert "forge::step::hp_blk" not in bpy.data.collections
    assert r_pass.gate_metrics["total_polys"] >= 24
    assert fsm.current_stage == "LOOKDEV_LIGHTING"


def test_stage_gate_parametric_cad_playbook(tmp_path: Path):
    """Live StageGateMachine test for parametric_cad.json: FAIL on non-manifold mesh, PASS on watertight manifold."""
    forge_dir = tmp_path / ".forge"
    nonmanifold_dir = _write_open_nonmanifold_cartridge(tmp_path / "cad_open")
    watertight_dir = _write_watertight_cad_cartridge(tmp_path / "cad_solid")

    pb = select_playbook("Watertight printable CAD bracket", explicit_id="parametric_cad")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable, max_attempts=1)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    assert fsm.run_stage(
        "PLAN_BUDGET",
        [StepSpec(step_id="cad_plan", cartridge_dir=LIB_DIR / "bom_manifest_v1", params={"district_name": "cad_part"})],
        runner=runner,
        bpy_mod=bpy,
    ).ok

    # BLOCKOUT with non-manifold open box (has hole) -> MUST FAIL
    r_fail = fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="cad_hole", cartridge_dir=nonmanifold_dir)],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r_fail.ok is False
    assert any("non-manifold" in e for e in r_fail.gate_errors), r_fail.gate_errors
    assert "cad_hole_open_box" not in bpy.data.objects

    # BLOCKOUT with watertight manifold mesh -> MUST PASS
    r_blk = fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="cad_blk_ok", cartridge_dir=watertight_dir, params={"subdiv": 0})],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r_blk.ok is True, r_blk.gate_errors

    # ASSEMBLY_DETAILING with subdivided watertight manifold mesh (>= 12 polys) -> MUST PASS and auto-replace BLOCKOUT
    r_asm = fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="cad_asm_ok", cartridge_dir=watertight_dir, params={"subdiv": 1})],
        runner=runner,
        bpy_mod=bpy,
    )
    assert r_asm.ok is True, r_asm.gate_errors
    assert "forge::step::cad_blk_ok" not in bpy.data.collections
    assert r_asm.gate_metrics["total_polys"] >= 12
    assert fsm.current_stage == "LOOKDEV_LIGHTING"


def test_stage_gate_e2e_five_stage_district(tmp_path: Path):
    """Full 5-stage E2E run of a modular city quarter: real sky_lookdev_v1, real assembled .glb export, zero manual bpy hacks."""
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
    assert "forge::step::quarter_blockout" in bpy.data.collections

    # 3. ASSEMBLY_DETAILING (auto-replaces BLOCKOUT via playbook replaces_stages=['BLOCKOUT'])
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
    assert "forge::step::quarter_blockout" not in bpy.data.collections
    assert rec_assembly.gate_metrics["collection_instances"] == 6  # 4 buildings + 2 street lamps
    assert rec_assembly.gate_metrics["unique_mesh_count"] >= 3
    assert rec_assembly.gate_metrics["has_ground_plane"] is True

    # 4. LOOKDEV_LIGHTING via real sky_lookdev_v1 cartridge (no manual QuarterSkyWorld in test!)
    rec_lookdev = fsm.run_stage(
        "LOOKDEV_LIGHTING",
        [
            StepSpec(
                step_id="quarter_sky_lookdev",
                cartridge_dir=LIB_DIR / "sky_lookdev_v1",
                params={
                    "sun_elevation_deg": 30.0,
                    "sun_rotation_deg": 40.0,
                    "sky_strength": 0.65,
                    "key_sun_energy": 3.2,
                    "exposure": 0.15,
                },
                seed=3003,
            )
        ],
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
    assert rec_lookdev.inspect_result.contact_sheet_path is not None
    assert rec_lookdev.inspect_result.contact_sheet_path.is_file()
    names = [p.name for p in rec_lookdev.inspect_result.image_paths]
    assert any("top_down" in n for n in names)
    assert any("eye_level" in n for n in names)
    assert any("orbit_1" in n for n in names)
    assert any("orbit_2" in n for n in names)
    assert rec_lookdev.vlm_verdict is not None and rec_lookdev.vlm_verdict.passed is True
    assert rec_lookdev.gate_metrics["light_count"] >= 2  # district sun + sky_lookdev key sun
    assert rec_lookdev.gate_metrics["world_lighting"] == "ShaderNodeTexSky"
    assert bpy.context.scene.view_settings.exposure == pytest.approx(0.15, abs=1e-4)

    # 5. POLISH_EXPORT (real assembled-scene .glb export + compressed .blend + SHA-256 manifest + Approval Gate)
    final_blend = forge_dir / "stage_gate_district_final.blend"
    final_glb = forge_dir / "exports" / "stage_gate_district_final.glb"
    rec_export = fsm.run_stage(
        "POLISH_EXPORT",
        [],
        runner=runner,
        bpy_mod=bpy,
        save_final_blend_path=final_blend,
        export_scene_glb_path=final_glb,
        emit_approval_gate=True,
    )
    assert rec_export.ok is True, rec_export.gate_errors
    assert all(fsm.stage_statuses[s] == "PASSED" for s in STAGE_ORDER)
    assert final_blend.is_file() and final_blend.stat().st_size > 0
    assert rec_export.exported_glb_path == final_glb.resolve()
    assert final_glb.is_file() and final_glb.stat().st_size > 0

    # Verify SHA-256 manifest covers .blend, .glb, and PNG contact sheet and passes check_export_bundle
    assert rec_export.sha256_manifest_path is not None and rec_export.sha256_manifest_path.is_file()
    bundle_qa = check_export_bundle(rec_export.sha256_manifest_path.parent, rec_export.sha256_manifest_path)
    assert bundle_qa.passed is True, bundle_qa.errors
    manifest_keys = set(json.loads(rec_export.sha256_manifest_path.read_text(encoding="utf-8")).keys())
    assert any(k.endswith(".blend") for k in manifest_keys), manifest_keys
    assert any(k.endswith(".glb") for k in manifest_keys), manifest_keys
    assert any(k.endswith(".png") for k in manifest_keys), manifest_keys

    # Verify Approval Gate JSON and 2x2 contact sheet PNG
    assert rec_export.approval_gate_path is not None and rec_export.approval_gate_path.is_file()
    gate = json.loads(rec_export.approval_gate_path.read_text(encoding="utf-8"))
    assert gate["status"] == "READY_FOR_APPROVAL"
    assert rec_export.contact_sheet_path is not None and rec_export.contact_sheet_path.is_file()
    sheet_w, sheet_h = _png_dimensions(rec_export.contact_sheet_path)
    assert sheet_w == 530 and sheet_h == 530  # 2x2 grid of 256x256 views + 6px padding
    assert rec_export.contact_sheet_path.stat().st_size > 0

    # Verify re-imported .glb actually contains the full assembled district (buildings, lamps, ground, >500 verts, all materials)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(final_glb))
    imported_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.data is not None]
    imported_names = [o.name.lower() for o in imported_meshes]
    total_glb_verts = sum(len(o.data.vertices) for o in imported_meshes)
    assert total_glb_verts > 500, f"Expected >500 vertices in exported district GLB, got {total_glb_verts}"
    assert any("ground" in n for n in imported_names), imported_names
    assert any("bldg" in n or "facade" in n or "roof" in n or "window" in n for n in imported_names), imported_names
    assert any("lamp" in n or "pole" in n or "lantern" in n for n in imported_names), imported_names
    assert not any("collision" in n or "proxy" in n for n in imported_names), imported_names
    for ob in imported_meshes:
        assert any(m is not None for m in ob.data.materials), f"Imported GLB mesh {ob.name!r} has no material"

    # Verify final .blend has ZERO .001 collection/mesh leaks and NO stray material-less placeholder meshes
    bpy.ops.wm.open_mainfile(filepath=str(final_blend))
    asset_cols = [c.name for c in bpy.data.collections if c.name.startswith("asset::modular_building")]
    assert asset_cols == ["asset::modular_building"], f"Leaked asset collections: {asset_cols}"
    assert not any(".001" in c.name for c in bpy.data.collections), list(bpy.data.collections.keys())
    assert not any(".001" in m.name for m in bpy.data.meshes), list(bpy.data.meshes.keys())
    assert not any("signpost" in o.name.lower() for o in bpy.data.objects), list(bpy.data.objects.keys())
    for obj in bpy.context.scene.objects:
        if obj.get("forge_role", "render_primary") != "render_primary":
            continue
        for owner_name, mesh in _iter_referenced_meshes(obj):
            assert any(m is not None for m in mesh.materials), (
                f"Final .blend primary mesh {owner_name!r} ({mesh.name!r}) has no material"
            )


def test_stage_gate_lookdev_cycles_cpu_respects_scene_lighting(tmp_path: Path):
    """Live Cycles CPU LookDev test: sky_lookdev_v1 suppresses fallback sun, renders non-flat PNG using sky World."""
    forge_dir = tmp_path / ".forge"
    sloppy_dir = _write_sloppy_cube_cartridge(tmp_path / "cyc_blk")

    pb = select_playbook("Detailed wooden crate hero prop", explicit_id="hero_prop")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    assert fsm.run_stage(
        "PLAN_BUDGET",
        [StepSpec(step_id="cyc_plan", cartridge_dir=LIB_DIR / "bom_manifest_v1", params={"district_name": "cycles_ld"})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="cyc_blk", cartridge_dir=sloppy_dir)],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="cyc_crate", cartridge_dir=LIB_DIR / "wooden_crate_v1", params={"size_m": 1.2, "slat_count": 4})],
        runner=runner,
        bpy_mod=bpy,
    ).ok

    rec_lookdev = fsm.run_stage(
        "LOOKDEV_LIGHTING",
        [
            StepSpec(
                step_id="cycles_sky",
                cartridge_dir=LIB_DIR / "sky_lookdev_v1",
                params={
                    "sun_elevation_deg": 32.0,
                    "sun_rotation_deg": 45.0,
                    "sky_strength": 0.8,
                    "key_sun_energy": 3.0,
                    "exposure": 0.1,
                },
            )
        ],
        runner=runner,
        bpy_mod=bpy,
        vlm_critic=heuristic_visual_critic,
        inspect_mode="hero_shot",
        render_engine="CYCLES",
        render_resolution=(128, 128),
        render_samples=4,
    )
    assert rec_lookdev.ok is True, rec_lookdev.gate_errors
    assert rec_lookdev.inspect_result is not None
    assert rec_lookdev.inspect_result.engine == "CYCLES"
    assert rec_lookdev.inspect_result.added_fallback_light is False
    assert "__omniforge_inspect_sun" not in bpy.data.objects
    assert "__omniforge_inspect_sun" not in bpy.data.lights
    assert bpy.context.scene.world is not None
    assert bpy.context.scene.world.name == "cycles_sky_sky_world"
    assert any(n.bl_idname == "ShaderNodeTexSky" for n in bpy.context.scene.world.node_tree.nodes)
    assert rec_lookdev.gate_metrics["world_lighting"] == "ShaderNodeTexSky"

    assert len(rec_lookdev.inspect_result.image_paths) == 1
    png_path = rec_lookdev.inspect_result.image_paths[0]
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert _png_dimensions(png_path) == (128, 128)
    stats = _decode_png_stats(png_path)
    assert stats["luma_std"] >= 0.005, stats
    assert rec_lookdev.vlm_verdict is not None and rec_lookdev.vlm_verdict.passed is True

    # Verify unlit scene DOES get fallback sun automatically (and respects explicit add_fallback_light=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    m = bpy.data.meshes.new("unlit_cube_mesh")
    bm.to_mesh(m)
    bm.free()
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("unlit_cube", m))

    res_auto = render_inspect(
        tmp_path / "unlit_auto",
        mode="hero_shot",
        engine="BLENDER_WORKBENCH",
        resolution=(64, 64),
        bpy_mod=bpy,
    )
    assert res_auto.added_fallback_light is True
    assert "__omniforge_inspect_sun" not in bpy.data.objects

    res_disabled = render_inspect(
        tmp_path / "unlit_disabled",
        mode="hero_shot",
        engine="BLENDER_WORKBENCH",
        resolution=(64, 64),
        add_fallback_light=False,
        bpy_mod=bpy,
    )
    assert res_disabled.added_fallback_light is False


def test_stage_gate_polish_export_rejects_empty_export(tmp_path: Path):
    """POLISH_EXPORT must fail-closed (ok=False) when called with zero steps and no blend/glb export paths."""
    forge_dir = tmp_path / ".forge"
    watertight_dir = _write_watertight_cad_cartridge(tmp_path / "pe_solid")

    pb = select_playbook("Watertight printable CAD bracket", explicit_id="parametric_cad")
    fsm = StageGateMachine(forge_dir, playbook=pb)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    assert fsm.run_stage(
        "PLAN_BUDGET",
        [StepSpec(step_id="pe_plan", cartridge_dir=LIB_DIR / "bom_manifest_v1", params={"district_name": "pe_test"})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "BLOCKOUT",
        [StepSpec(step_id="pe_blk", cartridge_dir=watertight_dir, params={"subdiv": 0})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "ASSEMBLY_DETAILING",
        [StepSpec(step_id="pe_asm", cartridge_dir=watertight_dir, params={"subdiv": 1})],
        runner=runner,
        bpy_mod=bpy,
    ).ok
    assert fsm.run_stage(
        "LOOKDEV_LIGHTING",
        [],
        runner=runner,
        bpy_mod=bpy,
        inspect_mode="hero_shot",
        render_engine="BLENDER_WORKBENCH",
        render_resolution=(64, 64),
    ).ok

    # Empty POLISH_EXPORT -> MUST FAIL-CLOSED
    rec_empty = fsm.run_stage(
        "POLISH_EXPORT",
        [],
        runner=runner,
        bpy_mod=bpy,
        save_final_blend_path=None,
        export_scene_glb_path=None,
    )
    assert rec_empty.ok is False
    assert fsm.stage_statuses["POLISH_EXPORT"] == "FAILED"
    assert any("POLISH_EXPORT" in e for e in rec_empty.gate_errors), rec_empty.gate_errors
    assert rec_empty.approval_gate_path is None

    # Providing an actual export target succeeds
    final_blend = forge_dir / "pe_final.blend"
    rec_ok = fsm.run_stage(
        "POLISH_EXPORT",
        [],
        runner=runner,
        bpy_mod=bpy,
        save_final_blend_path=final_blend,
        export_scene_glb_path=None,
    )
    assert rec_ok.ok is True, rec_ok.gate_errors
    assert fsm.stage_statuses["POLISH_EXPORT"] == "PASSED"
    assert final_blend.is_file() and final_blend.stat().st_size > 0
