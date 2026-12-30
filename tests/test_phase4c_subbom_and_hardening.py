"""Live Phase 4C Part 1 tests on bpy==5.3.1: Recursive Sub-BOM, Anti-Recycled Critic, FINAL_LOOKDEV hardening, and Chroma Despill."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import bpy
import numpy as np
import pytest

from omniforge_core.director import (
    BOMAssetSpec,
    CameraSpec,
    DirectorGateError,
    PlacementSpec,
    SceneBlueprint,
    SceneDirector,
    StyleBible,
    load_blueprint,
    save_blueprint,
    validate_blueprint,
)
from omniforge_core.kernel.runner import StepSpec
from omniforge_core.qa.checks import SpatialQAConfig, check_mesh_or_collection
from omniforge_core.qa.render_inspect import FinalRenderProfile
from omniforge_core.qa.vlm_critic import (
    FileBackedVLMCritic,
    compute_images_sha256,
    write_vlm_verdict_file,
)
from omniforge_core.textures.forge import extract_alpha_cutout, read_png_rgba, write_png_rgba


def _write_plan_cartridge(cart_dir: Path, cid: str) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "output_socket": "data_table",
                "inputs": {},
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        f"""def build(ctx, params):
    return [{{"archetype": "{cid}", "budget": 100}}]
""",
        encoding="utf-8",
    )


def _write_box_cartridge(
    cart_dir: Path,
    cid: str,
    size_xyz: tuple[float, float, float],
    *,
    mat_name: str = "SharedMat",
    subdivide_cuts: int = 0,
    z_offset: float = 0.0,
    duplicate_mat_suffix: bool = False,
    forge_support: bool = False,
) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "output_socket": "mesh",
                "inputs": {},
            }
        ),
        encoding="utf-8",
    )
    w, d, h = size_xyz
    (cart_dir / "cartridge.py").write_text(
        f"""import bpy, bmesh

def build(ctx, params):
    col = ctx.collection
    mesh = bpy.data.meshes.new("{cid}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    if {int(subdivide_cuts)} > 0:
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts={int(subdivide_cuts)}, use_grid_fill=True)
    for v in bm.verts:
        v.co.x *= {float(w)}
        v.co.y *= {float(d)}
        v.co.z = (v.co.z + 0.5) * {float(h)} + {float(z_offset)}
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("{cid}_Obj", mesh)
    obj["forge_role"] = "render_primary"
    if {bool(forge_support)}:
        obj["forge_support"] = True

    mat = bpy.data.materials.new(name="{mat_name}")
    mat.diffuse_color = (0.45, 0.35, 0.25, 1.0)
    nt = mat.node_tree
    if nt is not None:
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.45, 0.35, 0.25, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.65
    obj.data.materials.append(mat)

    if {bool(duplicate_mat_suffix)}:
        dup_mat = mat.copy()
        dup_mat.name = "{mat_name}.001"
        obj.data.materials[0] = dup_mat

    col.objects.link(obj)
    return {{"polys": len(mesh.polygons)}}
""",
        encoding="utf-8",
    )


def _make_unique_file_critic(verdict_dir: Path, ledger_path: Path):
    critic = FileBackedVLMCritic(verdict_dir, require_image_sha256=True, history_ledger_path=ledger_path)
    calls: list[dict] = []

    def _fn(step_id: str, image_paths, task_goal: str):
        sha = compute_images_sha256(image_paths)
        calls.append({"step_id": step_id, "image_paths": [str(p) for p in image_paths], "sha": sha})
        write_vlm_verdict_file(
            verdict_dir,
            step_id=step_id,
            verdict_json={
                "passed": True,
                "severity": "ok",
                "summary": f"Approved {step_id} render {sha[:12]} ({len(image_paths)} image(s)).",
                "issues": [],
                "score": 9.1,
            },
            image_sha256=sha,
        )
        return critic(step_id, image_paths, task_goal)

    return _fn, calls


def _make_3level_cafe_blueprint(style_png: Path) -> SceneBlueprint:
    espresso = BOMAssetSpec(
        archetype_id="EspressoMachine",
        name="Hero Espresso Machine",
        tier="hero",
        target_size_xyz=(0.6, 0.5, 0.5),
        playbook_id="hero_prop",
        min_poly_count=200,
        require_macro_inspect=True,
    )
    bar_counter = BOMAssetSpec(
        archetype_id="BarCounter",
        name="Cafe Bar Counter",
        tier="hero",
        target_size_xyz=(2.4, 0.9, 1.5),
        playbook_id="hero_prop",
        children=(espresso,),
        child_placements=(
            PlacementSpec(
                instance_id="espresso_left",
                archetype_id="EspressoMachine",
                location=(-0.5, 0.0, 1.0),
                rotation_z_deg=0.0,
            ),
        ),
    )
    cafe_room = BOMAssetSpec(
        archetype_id="CafeRoom",
        name="Cafe Interior Base",
        tier="hero",
        target_size_xyz=(6.0, 5.0, 1.5),
        playbook_id="hero_prop",
        children=(bar_counter,),
        child_placements=(
            PlacementSpec(
                instance_id="main_bar",
                archetype_id="BarCounter",
                location=(0.0, 1.2, 0.0),
                rotation_z_deg=0.0,
            ),
        ),
    )
    return SceneBlueprint(
        project_id="cafe_subbom_4c",
        description="Three-level recursive Sub-BOM cafe scene",
        bounds_xy=(16.0, 14.0),
        style_bible=StyleBible(
            concept_images=(str(style_png),),
            palette_notes="Warm walnut wood, brushed brass",
            lighting_mood="Morning sunlight",
        ),
        cameras=(
            CameraSpec(
                name="HeroCafeCam",
                location=(0.0, -7.5, 3.2),
                target=(0.0, 0.5, 1.0),
                lens_mm=35.0,
                is_hero=True,
            ),
        ),
        bom=(cafe_room,),
        placements=(
            PlacementSpec(
                instance_id="cafe_main",
                archetype_id="CafeRoom",
                location=(0.0, 0.0, 0.0),
                rotation_z_deg=0.0,
            ),
        ),
    )


def test_subbom_validation_depth_cycle_and_duplicates(tmp_path: Path):
    cam = (CameraSpec(name="Cam", location=(0.0, -5.0, 2.0), target=(0.0, 0.0, 0.5)),)

    # 1. Depth > 4 (5 levels) -> ValueError
    lvl5 = BOMAssetSpec(archetype_id="L5", name="L5", tier="hero", target_size_xyz=(0.2, 0.2, 0.2))
    lvl4 = BOMAssetSpec(archetype_id="L4", name="L4", tier="hero", target_size_xyz=(0.4, 0.4, 0.4), children=(lvl5,))
    lvl3 = BOMAssetSpec(archetype_id="L3", name="L3", tier="hero", target_size_xyz=(0.8, 0.8, 0.8), children=(lvl4,))
    lvl2 = BOMAssetSpec(archetype_id="L2", name="L2", tier="hero", target_size_xyz=(1.2, 1.2, 1.2), children=(lvl3,))
    lvl1 = BOMAssetSpec(archetype_id="L1", name="L1", tier="hero", target_size_xyz=(2.0, 2.0, 2.0), children=(lvl2,))
    with pytest.raises(ValueError, match="max_depth=4"):
        SceneBlueprint(
            project_id="too_deep",
            description="depth 5",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=cam,
            bom=(lvl1,),
            placements=(PlacementSpec(instance_id="i1", archetype_id="L1", location=(0.0, 0.0, 0.0)),),
        )

    # 2. Duplicate archetype_id in nested child -> ValueError
    dup_child = BOMAssetSpec(archetype_id="SharedID", name="Child", tier="hero", target_size_xyz=(0.5, 0.5, 0.5))
    dup_parent = BOMAssetSpec(
        archetype_id="SharedID",
        name="Parent",
        tier="hero",
        target_size_xyz=(1.0, 1.0, 1.0),
        children=(dup_child,),
    )
    with pytest.raises(ValueError, match="(Cycle|Duplicate)"):
        SceneBlueprint(
            project_id="dup_nested",
            description="dup",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=cam,
            bom=(dup_parent,),
            placements=(PlacementSpec(instance_id="i1", archetype_id="SharedID", location=(0.0, 0.0, 0.0)),),
        )

    # 3. Object-graph cycle -> ValueError
    cyc_a = BOMAssetSpec(archetype_id="CycA", name="A", tier="hero", target_size_xyz=(1.0, 1.0, 1.0))
    cyc_b = BOMAssetSpec(archetype_id="CycB", name="B", tier="hero", target_size_xyz=(1.0, 1.0, 1.0), children=(cyc_a,))
    object.__setattr__(cyc_a, "children", (cyc_b,))
    with pytest.raises(ValueError, match="Cycle detected"):
        SceneBlueprint(
            project_id="cycle_test",
            description="cycle",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=cam,
            bom=(cyc_a,),
            placements=(PlacementSpec(instance_id="i1", archetype_id="CycA", location=(0.0, 0.0, 0.0)),),
        )

    # 4. child_placements referencing unknown child archetype_id -> ValueError
    valid_child = BOMAssetSpec(archetype_id="RealChild", name="Child", tier="hero", target_size_xyz=(0.5, 0.5, 0.5))
    bad_cp_parent = BOMAssetSpec(
        archetype_id="ParentX",
        name="Parent",
        tier="hero",
        target_size_xyz=(1.0, 1.0, 1.0),
        children=(valid_child,),
        child_placements=(
            PlacementSpec(instance_id="cp1", archetype_id="GhostChild", location=(0.0, 0.0, 0.0)),
        ),
    )
    with pytest.raises(ValueError, match="unknown child archetype_id"):
        SceneBlueprint(
            project_id="bad_cp",
            description="bad cp",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=cam,
            bom=(bad_cp_parent,),
            placements=(PlacementSpec(instance_id="i1", archetype_id="ParentX", location=(0.0, 0.0, 0.0)),),
        )


def test_register_blueprint_fails_closed_on_missing_concept_image(tmp_path: Path):
    bp = SceneBlueprint(
        project_id="missing_ref",
        description="Missing concept image",
        bounds_xy=(10.0, 10.0),
        style_bible=StyleBible(concept_images=(str(tmp_path / "does_not_exist.png"),)),
        cameras=(CameraSpec(name="Cam", location=(0.0, -5.0, 2.0), target=(0.0, 0.0, 0.5)),),
        bom=(BOMAssetSpec(archetype_id="Box", name="Box", tier="hero", target_size_xyz=(1.0, 1.0, 1.0)),),
        placements=(PlacementSpec(instance_id="b1", archetype_id="Box", location=(0.0, 0.0, 0.0)),),
    )
    director = SceneDirector(tmp_path / "ws_missing_ref")
    with pytest.raises(FileNotFoundError, match="StyleBible concept image not found"):
        director.register_blueprint(bp)


def test_recursive_subbom_e2e_poly_gate_macro_inspect_and_composition(tmp_path: Path):
    style_png = write_png_rgba(
        tmp_path / "style.png",
        np.full((64, 64, 4), [0.75, 0.62, 0.45, 1.0], dtype=np.float32),
    )
    bp = _make_3level_cafe_blueprint(style_png)
    saved = save_blueprint(bp, tmp_path / "cafe_bp.json")
    reloaded = load_blueprint(saved)
    assert reloaded.bom[0].children[0].children[0].min_poly_count == 200
    assert reloaded.bom[0].children[0].children[0].require_macro_inspect is True

    ws = tmp_path / "ws_subbom"
    director = SceneDirector(ws)
    critic, critic_calls = _make_unique_file_critic(
        ws / "director" / "vlm_verdicts",
        director.vlm_history_ledger_path,
    )

    director.register_blueprint(reloaded)
    assert director.get_bom_build_order() == ["EspressoMachine", "BarCounter", "CafeRoom"]

    gb = director.build_greybox(vlm_critic=critic, resolution=(96, 96), bpy_mod=bpy)
    assert gb["ok"] is True

    # Cartridges
    plan_esp = tmp_path / "carts" / "plan_esp"
    plan_bar = tmp_path / "carts" / "plan_bar"
    plan_room = tmp_path / "carts" / "plan_room"
    _write_plan_cartridge(plan_esp, "plan_esp")
    _write_plan_cartridge(plan_bar, "plan_bar")
    _write_plan_cartridge(plan_room, "plan_room")

    poor_esp = tmp_path / "carts" / "poor_esp"
    detail_esp = tmp_path / "carts" / "detail_esp"
    bar_cart = tmp_path / "carts" / "bar_cart"
    room_cart = tmp_path / "carts" / "room_cart"
    _write_box_cartridge(poor_esp, "poor_esp", (0.6, 0.5, 0.5), mat_name="BrassMat", subdivide_cuts=0)
    _write_box_cartridge(detail_esp, "detail_esp", (0.6, 0.5, 0.5), mat_name="BrassMat", subdivide_cuts=6)
    _write_box_cartridge(bar_cart, "bar_cart", (2.4, 0.9, 1.0), mat_name="WalnutMat", forge_support=True)
    _write_box_cartridge(room_cart, "room_cart", (6.0, 5.0, 0.2), mat_name="FloorMat", forge_support=True)

    # Hard build-order gate: trying to build parent before child MUST raise DirectorGateError
    with pytest.raises(DirectorGateError, match="EspressoMachine"):
        director.build_bom_asset(
            "BarCounter",
            {
                "PLAN_BUDGET": [StepSpec(step_id="pb", cartridge_dir=plan_bar)],
                "BLOCKOUT": [StepSpec(step_id="bb", cartridge_dir=bar_cart)],
            },
            vlm_critic=critic,
            resolution=(96, 96),
            bpy_mod=bpy,
        )

    with pytest.raises(DirectorGateError, match="EspressoMachine"):
        director.build_bom_asset(
            "CafeRoom",
            {
                "PLAN_BUDGET": [StepSpec(step_id="pr", cartridge_dir=plan_room)],
                "BLOCKOUT": [StepSpec(step_id="br", cartridge_dir=room_cart)],
            },
            vlm_critic=critic,
            resolution=(96, 96),
            bpy_mod=bpy,
        )

    # min_poly_count gate catches poor 6-poly box
    poor_res = director.build_bom_asset(
        "EspressoMachine",
        {
            "PLAN_BUDGET": [StepSpec(step_id="pe1", cartridge_dir=plan_esp)],
            "BLOCKOUT": [StepSpec(step_id="be1", cartridge_dir=poor_esp)],
        },
        vlm_critic=critic,
        resolution=(96, 96),
        bpy_mod=bpy,
    )
    assert poor_res["ok"] is False
    assert poor_res["poly_count"] < 200
    assert "min_poly_count" in poor_res["reason"]

    # Detailed espresso passes min_poly_count AND runs macro_crops + passes macro sheet to vlm_critic
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        esp_res = director.build_bom_asset(
            "EspressoMachine",
            {
                "PLAN_BUDGET": [StepSpec(step_id="pe2", cartridge_dir=plan_esp)],
                "BLOCKOUT": [StepSpec(step_id="be2", cartridge_dir=detail_esp)],
            },
            vlm_critic=critic,
            resolution=(96, 96),
            bpy_mod=bpy,
        )
        assert esp_res["ok"] is True, f"EspressoMachine failed: {esp_res}"
        assert esp_res["poly_count"] >= 200
        assert esp_res["macro_sheet_path"] is not None and Path(esp_res["macro_sheet_path"]).is_file()
        assert any(c["step_id"] == "bom_macro_EspressoMachine" for c in critic_calls)

        # Build BarCounter (auto-composes EspressoMachine via compose_child_bom_instances)
        bar_res = director.build_bom_asset(
            "BarCounter",
            {
                "PLAN_BUDGET": [StepSpec(step_id="pb", cartridge_dir=plan_bar)],
                "BLOCKOUT": [StepSpec(step_id="bb", cartridge_dir=bar_cart)],
            },
            vlm_critic=critic,
            resolution=(96, 96),
            bpy_mod=bpy,
        )
        assert bar_res["ok"] is True, f"BarCounter failed: {bar_res}"
        assert "espresso_left" in bar_res["composed_child_instances"]
        assert bar_res["poly_count"] >= 200

        # Build CafeRoom (auto-composes BarCounter)
        room_res = director.build_bom_asset(
            "CafeRoom",
            {
                "PLAN_BUDGET": [StepSpec(step_id="pr", cartridge_dir=plan_room)],
                "BLOCKOUT": [StepSpec(step_id="br", cartridge_dir=room_cart)],
            },
            vlm_critic=critic,
            resolution=(96, 96),
            bpy_mod=bpy,
        )
        assert room_res["ok"] is True, f"CafeRoom failed: {room_res}"
        assert "main_bar" in room_res["composed_child_instances"]
        assert director.phase_statuses["BOM_FACTORY"] == "PASSED"

        # Assemble & Finalize with explicit FinalRenderProfile resolution (160x120)
        asm_res = director.assemble_from_bom(inject_variation=True, bpy_mod=bpy)
        assert asm_res["ok"] is True, f"ASSEMBLY failed: {asm_res}"

        profile = FinalRenderProfile(engine="CYCLES", resolution=(160, 120), samples=8, device_preference="CPU")
        fin_res = director.finalize_director_scene(
            vlm_critic=critic,
            final_render_profile=profile,
            render_engine="BLENDER_WORKBENCH",
            resolution=(96, 96),
            bpy_mod=bpy,
        )
        assert fin_res["ok"] is True, f"FINAL_LOOKDEV failed: {fin_res}"
        assert fin_res["render_resolution"] == [160, 120]
        assert Path(fin_res["final_qa_report"]).is_file()
        hero_img = read_png_rgba(fin_res["image_paths"][0])
        assert hero_img.shape[:2] == (120, 160), f"Expected 160x120 hero render, got {hero_img.shape[:2]}"

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"Unexpected DeprecationWarnings: {dep_warnings}"


def test_anti_recycled_vlm_critic_blocks_copied_issues_and_summary(tmp_path: Path):
    verdict_dir = tmp_path / "verdicts"
    ledger = tmp_path / ".vlm_verdict_history.jsonl"
    critic = FileBackedVLMCritic(verdict_dir, require_image_sha256=True, history_ledger_path=ledger)

    img_a = write_png_rgba(tmp_path / "render_a.png", np.full((32, 32, 4), [0.2, 0.4, 0.6, 1.0], dtype=np.float32))
    img_b = write_png_rgba(tmp_path / "render_b.png", np.full((32, 32, 4), [0.8, 0.3, 0.2, 1.0], dtype=np.float32))
    sha_a = compute_images_sha256([img_a])
    sha_b = compute_images_sha256([img_b])
    assert sha_a != sha_b

    copied_issues = [
        {
            "category": "lighting",
            "severity": "warning",
            "description": "Slightly dark shadows near the west alley doorway.",
            "suggested_fix": "Raise fill bounce light by 15%.",
        }
    ]

    # 1. First verdict for sha_a passes and is recorded in ledger
    write_vlm_verdict_file(
        verdict_dir,
        step_id="lookdev_a",
        verdict_json={"passed": True, "severity": "warning", "summary": "Iter A acceptable.", "issues": copied_issues},
        image_sha256=sha_a,
    )
    v_a = critic("lookdev_a", [img_a], "Check A")
    assert v_a.passed is True

    # 2. Idempotency: re-reading same sha_a is NOT treated as recycled
    v_a_again = critic("lookdev_a", [img_a], "Check A")
    assert v_a_again.passed is True

    # 3. Copy-pasting same non-empty issues onto sha_b (even with extra spaces/casing) -> RECYCLED_VERDICT_DETECTED
    write_vlm_verdict_file(
        verdict_dir,
        step_id="lookdev_b",
        verdict_json={
            "passed": True,
            "severity": "warning",
            "summary": "Completely different summary for B.",
            "issues": [
                {
                    "category": "LIGHTING",
                    "severity": "warning",
                    "description": "  slightly   dark shadows near the west alley doorway. ",
                    "suggested_fix": "Raise fill bounce light by 15%.",
                }
            ],
        },
        image_sha256=sha_b,
    )
    v_b_recycled = critic("lookdev_b", [img_b], "Check B")
    assert v_b_recycled.passed is False
    assert "RECYCLED_VERDICT_DETECTED" in v_b_recycled.summary
    assert sha_a in v_b_recycled.summary

    # 4. Submitting genuinely unique issues for sha_b -> passes
    write_vlm_verdict_file(
        verdict_dir,
        step_id="lookdev_b",
        verdict_json={
            "passed": True,
            "severity": "warning",
            "summary": "Iter B inspected fresh.",
            "issues": [
                {
                    "category": "framing",
                    "severity": "info",
                    "description": "Roof ridge sits cleanly in upper third.",
                    "suggested_fix": "",
                }
            ],
        },
        image_sha256=sha_b,
    )
    v_b_fresh = critic("lookdev_b", [img_b], "Check B")
    assert v_b_fresh.passed is True

    # 5. Empty issues with verbatim copied summary across different sha -> RECYCLED_VERDICT_DETECTED
    img_c = write_png_rgba(tmp_path / "render_c.png", np.full((32, 32, 4), [0.1, 0.9, 0.3, 1.0], dtype=np.float32))
    img_d = write_png_rgba(tmp_path / "render_d.png", np.full((32, 32, 4), [0.9, 0.9, 0.1, 1.0], dtype=np.float32))
    sha_c = compute_images_sha256([img_c])
    sha_d = compute_images_sha256([img_d])
    write_vlm_verdict_file(
        verdict_dir,
        step_id="clean_c",
        verdict_json={"passed": True, "severity": "ok", "summary": "Everything looks great.", "issues": []},
        image_sha256=sha_c,
    )
    assert critic("clean_c", [img_c], "Check C").passed is True
    write_vlm_verdict_file(
        verdict_dir,
        step_id="clean_d",
        verdict_json={"passed": True, "severity": "ok", "summary": "everything   looks great.", "issues": []},
        image_sha256=sha_d,
    )
    v_d = critic("clean_d", [img_d], "Check D")
    assert v_d.passed is False
    assert "RECYCLED_VERDICT_DETECTED" in v_d.summary


def test_final_lookdev_blocks_floating_and_deduplicates_materials(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.6, 0.6, 0.6, 1.0], dtype=np.float32))
    bp = SceneBlueprint(
        project_id="lookdev_hardening",
        description="Test FINAL_LOOKDEV spatial QA and dedup",
        bounds_xy=(12.0, 12.0),
        style_bible=StyleBible(concept_images=(str(style_png),)),
        cameras=(CameraSpec(name="Cam", location=(0.0, -6.0, 2.5), target=(0.0, 0.0, 0.5)),),
        bom=(BOMAssetSpec(archetype_id="Crate", name="Crate", tier="hero", target_size_xyz=(1.0, 1.0, 1.0)),),
        placements=(PlacementSpec(instance_id="crate_1", archetype_id="Crate", location=(0.0, 0.0, 0.0)),),
    )

    plan_cart = tmp_path / "carts" / "plan"
    crate_cart = tmp_path / "carts" / "crate"
    float_cart = tmp_path / "carts" / "float_prop"
    dup_mat_cart = tmp_path / "carts" / "dup_mat_prop"
    _write_plan_cartridge(plan_cart, "plan")
    _write_box_cartridge(crate_cart, "crate", (1.0, 1.0, 1.0), mat_name="ArchWindowGlass")
    _write_box_cartridge(float_cart, "float_prop", (0.4, 0.4, 0.4), mat_name="FloatMat", z_offset=2.5)
    _write_box_cartridge(
        dup_mat_cart,
        "dup_mat_prop",
        (0.5, 0.5, 0.5),
        mat_name="ArchWindowGlass",
        z_offset=0.0,
        duplicate_mat_suffix=True,
    )

    # Case A: lookdev_steps adds floating object at z=2.5m -> FINAL_LOOKDEV fails
    ws_float = tmp_path / "ws_float"
    d_float = SceneDirector(ws_float)
    c_float, _ = _make_unique_file_critic(ws_float / "director" / "vlm_verdicts", d_float.vlm_history_ledger_path)
    d_float.register_blueprint(bp)
    assert d_float.build_greybox(vlm_critic=c_float, resolution=(96, 96), bpy_mod=bpy)["ok"] is True
    assert d_float.build_bom_asset(
        "Crate",
        {"PLAN_BUDGET": [StepSpec(step_id="p", cartridge_dir=plan_cart)], "BLOCKOUT": [StepSpec(step_id="b", cartridge_dir=crate_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    assert d_float.assemble_from_bom(bpy_mod=bpy)["ok"] is True

    res_float = d_float.finalize_director_scene(
        lookdev_steps=[StepSpec(step_id="add_floater", cartridge_dir=float_cart)],
        vlm_critic=c_float,
        resolution=(96, 96),
        bpy_mod=bpy,
    )
    assert res_float["ok"] is False
    assert res_float["status"] == "FAILED"
    assert d_float.phase_statuses["FINAL_LOOKDEV"] != "PASSED"
    assert any("floating" in err for err in res_float["errors"])
    assert Path(res_float["final_qa_report"]).is_file()

    # Case B: lookdev_steps creates .001 duplicate material (placed away from crate_1) -> deduped to 0 in blend & glb
    dup_mat_offset_cart = tmp_path / "carts" / "dup_mat_offset"
    dup_mat_offset_cart.mkdir(parents=True, exist_ok=True)
    (dup_mat_offset_cart / "cartridge.json").write_text(
        json.dumps({"id": "dup_mat_offset", "entrypoint": "cartridge.py:build", "output_socket": "mesh", "inputs": {}}),
        encoding="utf-8",
    )
    (dup_mat_offset_cart / "cartridge.py").write_text(
        """import bpy, bmesh

def _make_prop(name, x_off, mat, col):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.6)
    for v in bm.verts:
        v.co.x += x_off
        v.co.z += 0.3
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj["forge_role"] = "render_primary"
    obj.data.materials.append(mat)
    col.objects.link(obj)

def build(ctx, params):
    base_mat = bpy.data.materials.new("Mat_ArchWindowGlass")
    bsdf = next(n for n in base_mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.7, 0.85, 0.95, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.08
    dup_mat = base_mat.copy()
    dup_mat.name = "Mat_ArchWindowGlass.001"
    _make_prop("WindowPropA", 2.5, base_mat, ctx.collection)
    _make_prop("WindowPropB", -2.5, dup_mat, ctx.collection)
    return {"created": 2}
""",
        encoding="utf-8",
    )

    ws_dedup = tmp_path / "ws_dedup"
    d_dedup = SceneDirector(ws_dedup)
    c_dedup, _ = _make_unique_file_critic(ws_dedup / "director" / "vlm_verdicts", d_dedup.vlm_history_ledger_path)
    d_dedup.register_blueprint(bp)
    assert d_dedup.build_greybox(vlm_critic=c_dedup, resolution=(96, 96), bpy_mod=bpy)["ok"] is True
    assert d_dedup.build_bom_asset(
        "Crate",
        {"PLAN_BUDGET": [StepSpec(step_id="p", cartridge_dir=plan_cart)], "BLOCKOUT": [StepSpec(step_id="b", cartridge_dir=crate_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    assert d_dedup.assemble_from_bom(bpy_mod=bpy)["ok"] is True

    res_dedup = d_dedup.finalize_director_scene(
        lookdev_steps=[StepSpec(step_id="add_dup_mat", cartridge_dir=dup_mat_offset_cart)],
        vlm_critic=c_dedup,
        resolution=(96, 96),
        bpy_mod=bpy,
    )
    assert res_dedup["ok"] is True, f"Dedup finalize failed: {res_dedup}"
    assert res_dedup["duplicate_material_suffixes"] == []

    # Verify 0 .001 materials in saved final.blend
    bpy.ops.wm.open_mainfile(filepath=str(res_dedup["final_blend"]))
    blend_dups = [m.name for m in bpy.data.materials if m.name.endswith(".001")]
    assert blend_dups == [], f"Duplicate materials leaked into final.blend: {blend_dups}"

    # Verify 0 .001 materials in exported final.glb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(res_dedup["final_glb"]))
    glb_dups = [m.name for m in bpy.data.materials if m.name.endswith(".001")]
    assert glb_dups == [], f"Duplicate materials leaked into final.glb: {glb_dups}"


def test_checks_overlap_exempts_forge_support_surface():
    import bmesh

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("SupportOverlapCol")
    bpy.context.scene.collection.children.link(col)

    def _add_cube(name: str, loc: tuple[float, float, float], size: float, *, support: bool = False):
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=size)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = loc
        obj["forge_role"] = "render_primary"
        if support:
            obj["forge_support"] = True
        mat = bpy.data.materials.new(f"{name}_Mat")
        obj.data.materials.append(mat)
        col.objects.link(obj)
        return obj

    # Support table and a mug slightly touching/overlapping its top by 0.05m -> must NOT report clipping
    _add_cube("TableSupport", (0.0, 0.0, 0.5), 1.0, support=True)
    _add_cube("MugA", (0.0, 0.0, 1.05), 0.2, support=False)
    bpy.context.view_layer.update()

    qa_ok = check_mesh_or_collection(
        col,
        socket="collection",
        spatial_qa=SpatialQAConfig(check_overlap=True, overlap_epsilon=0.015),
    )
    assert qa_ok.passed is True, f"Unexpected clipping against forge_support: {qa_ok.errors}"

    # Adding a second regular mug overlapping MugA -> MUST still report clipping
    _add_cube("MugB", (0.05, 0.0, 1.05), 0.2, support=False)
    bpy.context.view_layer.update()
    qa_fail = check_mesh_or_collection(
        col,
        socket="collection",
        spatial_qa=SpatialQAConfig(check_overlap=True, overlap_epsilon=0.015),
    )
    assert qa_fail.passed is False
    assert any("clipping" in err for err in qa_fail.errors)


def test_extract_alpha_cutout_noisy_magenta_chromakey_defaults(tmp_path: Path):
    """On realistic noisy magenta (1,0,1) + Gaussian noise + 3px blur edge with strict defaults,
    residual magenta pixels on the 2px visible border must be < 2.0%."""
    rng = np.random.default_rng(42)
    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - size * 0.5) ** 2 + (yy - size * 0.5) ** 2)

    fg_rgb = np.array([0.14, 0.58, 0.18], dtype=np.float32)
    bg_rgb = np.array([1.00, 0.00, 1.00], dtype=np.float32)

    # Hard disc then 3px box blur (3 passes of 3x3 average) + Gaussian noise (std=0.03)
    cov = (dist <= 38.0).astype(np.float32)
    img = cov[:, :, None] * fg_rgb[None, None, :] + (1.0 - cov[:, :, None]) * bg_rgb[None, None, :]
    for _ in range(3):
        padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros_like(img)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += padded[1 + dy : 1 + dy + size, 1 + dx : 1 + dx + size, :]
        img = acc / 9.0
    img = np.clip(img + rng.normal(0.0, 0.03, size=img.shape).astype(np.float32), 0.0, 1.0)
    rgba = np.concatenate([img, np.ones((size, size, 1), dtype=np.float32)], axis=-1)

    src_png = write_png_rgba(tmp_path / "noisy_magenta.png", rgba)
    out_png = tmp_path / "cutout_magenta.png"

    # Strictly default arguments!
    metrics = extract_alpha_cutout(src_png, out_png)
    assert metrics["chroma_key_mode"] == "magenta"
    assert metrics["alpha_erode_px"] == 1

    cut = read_png_rgba(out_png)
    alpha = cut[:, :, 3]
    rgb = cut[:, :, :3]

    visible = alpha > 0.05
    assert int(np.sum(visible)) > 500

    # Compute 2px inner border of visible mask
    inner = visible.copy()
    for _ in range(2):
        padded = np.pad(inner, 1, mode="constant", constant_values=False)
        er = padded[1:-1, 1:-1].copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                er &= padded[1 + dy : 1 + dy + size, 1 + dx : 1 + dx + size]
        inner = er
    border_2px = visible & (~inner)
    assert int(np.sum(border_2px)) > 50

    # Magenta pixel detector: R and B clearly dominate G
    border_rgb = rgb[border_2px]
    is_magenta = (np.minimum(border_rgb[:, 0], border_rgb[:, 2]) - border_rgb[:, 1]) > 0.15
    magenta_ratio = float(np.mean(is_magenta))
    print(
        f"[MAGENTA_DESPILL] border_px={int(np.sum(border_2px))}, "
        f"magenta_border={magenta_ratio * 100:.2f}%, opaque_ratio={metrics['opaque_ratio']:.4f}"
    )
    assert magenta_ratio < 0.02, f"Residual magenta_border={magenta_ratio * 100:.2f}% >= 2.0%"
