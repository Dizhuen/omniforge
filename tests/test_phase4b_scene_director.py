"""Live Phase 4B tests on bpy==5.3.1: SceneBlueprint validation, SceneDirector gates, 5-phase mini-street E2E, CLI/MCP."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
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
)
from omniforge_core.kernel.runner import StepSpec
from omniforge_core.qa.render_inspect import FinalRenderProfile
from omniforge_core.qa.vlm_critic import (
    FileBackedVLMCritic,
    compute_images_sha256,
    write_vlm_verdict_file,
)
from omniforge_core.textures.forge import write_png_rgba


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_mini_street_blueprint(style_png: Path, ref_house_png: Path | None = None) -> SceneBlueprint:
    return SceneBlueprint(
        project_id="mini_street_4b",
        description="Cozy sunlit mini-street with two hero houses and two street lamps",
        bounds_xy=(30.0, 24.0),
        style_bible=StyleBible(
            concept_images=(str(style_png),),
            palette_notes="Warm ochre plaster, terracotta roofs, dark iron lamps",
            lighting_mood="Late afternoon golden sun",
        ),
        cameras=(
            CameraSpec(
                name="HeroStreetCam",
                location=(0.0, -14.0, 5.5),
                target=(0.0, 0.0, 2.2),
                lens_mm=35.0,
                is_hero=True,
            ),
        ),
        bom=(
            BOMAssetSpec(
                archetype_id="HeroHouse",
                name="Modular Hero House",
                tier="hero",
                target_size_xyz=(4.0, 3.6, 5.0),
                playbook_id="hero_prop",
                reference_image=str(ref_house_png) if ref_house_png is not None else None,
                notes="Two-story house with gable roof",
            ),
            BOMAssetSpec(
                archetype_id="StreetLamp",
                name="Cast Iron Street Lamp",
                tier="midground",
                target_size_xyz=(0.6, 0.6, 3.8),
                playbook_id="hero_prop",
                notes="Tall slim street lamp post with lantern head",
            ),
        ),
        placements=(
            PlacementSpec(
                instance_id="house_west",
                archetype_id="HeroHouse",
                location=(-5.5, 2.5, 0.0),
                rotation_z_deg=0.0,
                ground_support=False,
            ),
            PlacementSpec(
                instance_id="house_east",
                archetype_id="HeroHouse",
                location=(5.5, 2.5, 0.0),
                rotation_z_deg=180.0,
                scale=(1.0, 1.0, 1.08),
                ground_support=False,
            ),
            PlacementSpec(
                instance_id="lamp_west",
                archetype_id="StreetLamp",
                location=(-3.5, -2.0, 0.0),
                rotation_z_deg=0.0,
                ground_support=False,
            ),
            PlacementSpec(
                instance_id="lamp_east",
                archetype_id="StreetLamp",
                location=(3.5, -2.0, 0.0),
                rotation_z_deg=90.0,
                ground_support=False,
            ),
        ),
    )



def _write_plan_cartridge(cart_dir: Path, cid: str) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "data_table",
                "description": f"Plan budget for {cid}",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        f"""from __future__ import annotations

def build(ctx, params):
    return [{{"id": "{cid}", "budget_polys": 1200, "tier": "hero"}}]
""",
        encoding="utf-8",
    )


def _write_house_cartridge(cart_dir: Path) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "build_hero_house",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "description": "Build multi-part HeroHouse with wall body and pitched roof",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        """from __future__ import annotations
import bpy
import bmesh

def _make_mat(name, color, rough):
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = color
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = rough
    return mat

def _add_box(name, size_xyz, center_xyz, mat, col):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size_xyz[0]
        v.co.y *= size_xyz[1]
        v.co.z *= size_xyz[2]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center_xyz
    obj.data.materials.append(mat)
    obj["forge_role"] = "render_primary"
    col.objects.link(obj)
    return obj

def build(ctx, params):
    col = ctx.collection
    wall_mat = _make_mat("HousePlasterMat", (0.82, 0.72, 0.56, 1.0), 0.78)
    roof_mat = _make_mat("HouseRoofMat", (0.62, 0.24, 0.16, 1.0), 0.68)
    body = _add_box("HouseBody", (4.0, 3.6, 3.4), (0.0, 0.0, 1.7), wall_mat, col)
    roof = _add_box("HouseRoof", (4.2, 3.8, 1.6), (0.0, 0.0, 4.2), roof_mat, col)
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    roof.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.name = "HeroHouseMeshObj"
    return {"parts": 2}
""",
        encoding="utf-8",
    )


def _write_lamp_cartridge(cart_dir: Path) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "build_street_lamp",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "description": "Build multi-part StreetLamp with plinth, pole, and lantern",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        """from __future__ import annotations
import bpy
import bmesh

def _make_mat(name, color, rough, metal=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = color
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return mat

def _add_box(name, size_xyz, center_xyz, mat, col):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size_xyz[0]
        v.co.y *= size_xyz[1]
        v.co.z *= size_xyz[2]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center_xyz
    obj.data.materials.append(mat)
    obj["forge_role"] = "render_primary"
    col.objects.link(obj)
    return obj

def build(ctx, params):
    col = ctx.collection
    iron_mat = _make_mat("LampIronMat", (0.14, 0.15, 0.16, 1.0), 0.38, metal=0.85)
    glass_mat = _make_mat("LampGlassMat", (0.98, 0.88, 0.62, 1.0), 0.15, metal=0.0)
    base = _add_box("LampBase", (0.55, 0.55, 0.4), (0.0, 0.0, 0.2), iron_mat, col)
    pole = _add_box("LampPole", (0.18, 0.18, 2.8), (0.0, 0.0, 1.8), iron_mat, col)
    head = _add_box("LampHead", (0.50, 0.50, 0.6), (0.0, 0.0, 3.5), glass_mat, col)
    bpy.ops.object.select_all(action="DESELECT")
    base.select_set(True)
    pole.select_set(True)
    head.select_set(True)
    bpy.context.view_layer.objects.active = base
    bpy.ops.object.join()
    base.name = "StreetLampMeshObj"
    return {"parts": 3}
""",
        encoding="utf-8",
    )


def _make_auto_pass_file_critic(verdict_dir: Path):
    critic = FileBackedVLMCritic(verdict_dir, require_image_sha256=True)

    def _fn(step_id: str, image_paths, task_goal: str):
        sha = compute_images_sha256(image_paths)
        write_vlm_verdict_file(
            verdict_dir,
            step_id=step_id,
            verdict_json={
                "passed": True,
                "severity": "ok",
                "summary": f"Approved {step_id}: layout and silhouette match specification.",
                "issues": [],
                "score": 8.8,
            },
            image_sha256=sha,
        )
        return critic(step_id, image_paths, task_goal)

    return _fn


def test_blueprint_validation_rejects_unknown_archetype_and_duplicate_ids(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.8, 0.7, 0.5, 1.0], dtype=np.float32))
    valid_bp = _make_mini_street_blueprint(style_png)
    saved = save_blueprint(valid_bp, tmp_path / "bp.json")
    loaded = load_blueprint(saved)
    assert loaded.project_id == valid_bp.project_id
    assert len(loaded.bom) == 2
    assert len(loaded.placements) == 4

    # 1. Unknown archetype_id in placements
    with pytest.raises(ValueError, match="unknown archetype_id"):
        SceneBlueprint(
            project_id="bad_arch",
            description="bad",
            bounds_xy=(20.0, 20.0),
            style_bible=StyleBible(),
            cameras=valid_bp.cameras,
            bom=valid_bp.bom,
            placements=(
                PlacementSpec(instance_id="ghost_1", archetype_id="DoesNotExist", location=(0.0, 0.0, 0.0)),
            ),
        )

    # 2. Duplicate instance_id
    with pytest.raises(ValueError, match="Duplicate instance_id"):
        SceneBlueprint(
            project_id="bad_dup",
            description="bad",
            bounds_xy=(20.0, 20.0),
            style_bible=StyleBible(),
            cameras=valid_bp.cameras,
            bom=valid_bp.bom,
            placements=(
                PlacementSpec(instance_id="dup_1", archetype_id="HeroHouse", location=(-4.0, 0.0, 0.0)),
                PlacementSpec(instance_id="dup_1", archetype_id="StreetLamp", location=(4.0, 0.0, 0.0)),
            ),
        )

    # 3. Duplicate archetype_id
    with pytest.raises(ValueError, match="Duplicate archetype_id"):
        SceneBlueprint(
            project_id="bad_bom_dup",
            description="bad",
            bounds_xy=(20.0, 20.0),
            style_bible=StyleBible(),
            cameras=valid_bp.cameras,
            bom=(valid_bp.bom[0], valid_bp.bom[0]),
            placements=(),
        )

    # 4. Invalid tier & non-positive size
    with pytest.raises(ValueError, match="tier"):
        BOMAssetSpec(archetype_id="X", name="X", tier="ultra_hero", target_size_xyz=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="> 0"):
        BOMAssetSpec(archetype_id="X", name="X", tier="hero", target_size_xyz=(1.0, 0.0, 1.0))


def test_director_gate_order_enforcement(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.8, 0.7, 0.5, 1.0], dtype=np.float32))
    bp = _make_mini_street_blueprint(style_png)
    ws = tmp_path / "ws_gates"
    director = SceneDirector(ws)

    # Before BLUEPRINT
    with pytest.raises(DirectorGateError, match="BLUEPRINT"):
        director.build_greybox(vlm_critic=_make_auto_pass_file_critic(ws / "verdicts"), bpy_mod=bpy)

    reg = director.register_blueprint(bp)
    assert reg["ok"] is True

    # Before GREYBOX is PASSED -> build_bom_asset MUST fail
    with pytest.raises(DirectorGateError, match="GREYBOX"):
        director.build_bom_asset("HeroHouse", {}, bpy_mod=bpy)

    # Before GREYBOX is PASSED -> assemble_from_bom MUST fail
    with pytest.raises(DirectorGateError, match="GREYBOX"):
        director.assemble_from_bom(bpy_mod=bpy)

    # Approve GREYBOX, then try assemble_from_bom with incomplete BOM -> MUST fail
    critic = _make_auto_pass_file_critic(ws / "verdicts")
    gb = director.build_greybox(vlm_critic=critic, resolution=(128, 128), bpy_mod=bpy)
    assert gb["ok"] is True
    assert director.phase_statuses["GREYBOX"] == "PASSED"

    with pytest.raises(DirectorGateError, match="BOM archetype"):
        director.assemble_from_bom(bpy_mod=bpy)


def test_director_e2e_five_phase_mini_street_live(tmp_path: Path):
    style_png = write_png_rgba(
        tmp_path / "style_bible.png",
        np.full((128, 128, 4), [0.85, 0.72, 0.54, 1.0], dtype=np.float32),
    )
    house_ref = write_png_rgba(
        tmp_path / "house_ref.png",
        np.full((128, 128, 4), [0.76, 0.58, 0.42, 1.0], dtype=np.float32),
    )
    ws = tmp_path / "street_ws"
    director = SceneDirector(ws)
    bp = _make_mini_street_blueprint(style_png, ref_house_png=house_ref)
    critic = _make_auto_pass_file_critic(ws / "director" / "vlm_verdicts")

    plan_house = tmp_path / "carts" / "plan_house"
    plan_lamp = tmp_path / "carts" / "plan_lamp"
    house_cart = tmp_path / "carts" / "hero_house"
    lamp_cart = tmp_path / "carts" / "street_lamp"
    _write_plan_cartridge(plan_house, "plan_house")
    _write_plan_cartridge(plan_lamp, "plan_lamp")
    _write_house_cartridge(house_cart)
    _write_lamp_cartridge(lamp_cart)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # Phase 1: BLUEPRINT
        r1 = director.register_blueprint(bp)
        assert r1["ok"] is True
        assert r1["reference_sha256"][str(style_png)] == _sha256(style_png)

        # Phase 2: GREYBOX
        r2 = director.build_greybox(vlm_critic=critic, render_engine="BLENDER_WORKBENCH", resolution=(128, 128), bpy_mod=bpy)
        assert r2["ok"] is True
        assert Path(r2["greybox_blend"]).is_file()
        assert Path(r2["sheet_path"]).is_file()
        assert len(r2["image_paths"]) == 2  # top_down + 1 hero camera

        # Phase 3: BOM_FACTORY (both archetypes in isolated sub-workspaces)
        r3_house = director.build_bom_asset(
            "HeroHouse",
            {"PLAN_BUDGET": [StepSpec(step_id="plan_house", cartridge_dir=plan_house)], "BLOCKOUT": [StepSpec(step_id="build_house", cartridge_dir=house_cart)]},
            run_clay_inspect=True,
            vlm_critic=critic,
            resolution=(128, 128),
            bpy_mod=bpy,
        )
        assert r3_house["ok"] is True, f"r3_house failed: {r3_house}"
        assert Path(r3_house["blend_path"]).is_file()
        assert len(r3_house["clay_images"]) == 4
        assert r3_house["ab_sheet_path"] is not None and Path(r3_house["ab_sheet_path"]).is_file()
        assert director.phase_statuses["BOM_FACTORY"] == "IN_PROGRESS"

        r3_lamp = director.build_bom_asset(
            "StreetLamp",
            {"PLAN_BUDGET": [StepSpec(step_id="plan_lamp", cartridge_dir=plan_lamp)], "BLOCKOUT": [StepSpec(step_id="build_lamp", cartridge_dir=lamp_cart)]},
            run_clay_inspect=True,
            vlm_critic=critic,
            resolution=(128, 128),
            bpy_mod=bpy,
        )
        assert r3_lamp["ok"] is True, f"r3_lamp failed: {r3_lamp}"
        assert Path(r3_lamp["blend_path"]).is_file()
        assert len(r3_lamp["clay_images"]) == 4
        assert director.phase_statuses["BOM_FACTORY"] == "PASSED"

        # Phase 4: ASSEMBLY (true Collection Instancing + dedup + ObjectInfo variation + strict QA)
        r4 = director.assemble_from_bom(inject_variation=True, bpy_mod=bpy)
        assert r4["ok"] is True, f"ASSEMBLY failed: {r4}"
        assert len(r4["instances"]) == 4
        assert r4["duplicate_material_suffixes"] == []
        assert r4["variation_materials_modified"] >= 2
        assert Path(r4["assembled_blend"]).is_file()

        # Verify real EMPTY collection instances and ShaderNodeObjectInfo in memory
        inst_objs = [bpy.data.objects[name] for name in r4["instances"]]
        assert all(o.type == "EMPTY" and o.instance_type == "COLLECTION" for o in inst_objs)
        has_obj_info = any(
            any(n.bl_idname == "ShaderNodeObjectInfo" for n in m.node_tree.nodes)
            for m in bpy.data.materials
            if m.node_tree is not None
        )
        assert has_obj_info is True

        # Phase 5: FINAL_LOOKDEV
        profile = FinalRenderProfile(engine="CYCLES", resolution=(128, 128), samples=8, device_preference="CPU")
        r5 = director.finalize_director_scene(
            vlm_critic=critic,
            final_render_profile=profile,
            bake_procedural_pbr=False,
            render_engine="BLENDER_WORKBENCH",
            resolution=(128, 128),
            bpy_mod=bpy,
        )
        assert r5["ok"] is True
        assert Path(r5["final_blend"]).is_file()
        assert Path(r5["final_glb"]).is_file() and Path(r5["final_glb"]).stat().st_size > 100
        assert Path(r5["manifest_path"]).is_file()
        assert r5["ab_sheet_path"] is not None and Path(r5["ab_sheet_path"]).is_file()

        # Re-import final.glb into an empty Blender scene and verify meshes exist
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(r5["final_glb"]))
        imported_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        assert len(imported_meshes) >= 4, f"Expected >=4 meshes after GLB re-import, got {len(imported_meshes)}"

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"Unexpected DeprecationWarnings: {dep_warnings}"

    manifest = json.loads(Path(r5["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["files"]["final.blend"] == _sha256(Path(r5["final_blend"]))
    assert manifest["files"]["final.glb"] == _sha256(Path(r5["final_glb"]))

    print(
        f"[DIRECTOR_E2E] phases={director.phase_statuses} "
        f"final_blend_bytes={Path(r5['final_blend']).stat().st_size} "
        f"final_glb_bytes={Path(r5['final_glb']).stat().st_size} "
        f"imported_meshes={len(imported_meshes)}"
    )


def test_director_cli_and_mcp_subprocess(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.5, 0.5, 0.5, 1.0], dtype=np.float32))
    bp = _make_mini_street_blueprint(style_png)
    bp_json = save_blueprint(bp, tmp_path / "bp.json")
    ws_cli = tmp_path / "ws_cli"
    ws_mcp = tmp_path / "ws_mcp"

    # 1. CLI director-init & director-status
    p_init = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-init",
            "--workspace",
            str(ws_cli),
            "--blueprint-json",
            str(bp_json),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_init.returncode == 0, f"director-init failed: {p_init.stderr}\n{p_init.stdout}"
    init_data = json.loads(p_init.stdout)
    assert init_data["ok"] is True
    assert init_data["phase"] == "BLUEPRINT"

    p_stat = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-status",
            "--workspace",
            str(ws_cli),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_stat.returncode == 0, f"director-status failed: {p_stat.stderr}\n{p_stat.stdout}"
    stat_data = json.loads(p_stat.stdout)
    assert stat_data["ok"] is True
    assert stat_data["phase_statuses"]["BLUEPRINT"] == "PASSED"

    # 2. MCP omniforge_director_init & omniforge_director_status
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_director_init",
                "arguments": {"workspace": str(ws_mcp), "blueprint_json": str(bp_json)},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "omniforge_director_status",
                "arguments": {"workspace": str(ws_mcp)},
            },
        },
    ]
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert mcp_proc.returncode == 0, f"MCP subprocess failed: {mcp_proc.stderr}"
    resps = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(resps) == 4
    names = {t["name"] for t in resps[1]["result"]["tools"]}
    assert {"omniforge_director_init", "omniforge_director_status"}.issubset(names)

    init_body = json.loads(resps[2]["result"]["content"][0]["text"])
    assert init_body["ok"] is True and init_body["status"] == "PASSED"
    stat_body = json.loads(resps[3]["result"]["content"][0]["text"])
    assert stat_body["ok"] is True and stat_body["phase_statuses"]["BLUEPRINT"] == "PASSED"


def _write_box_cartridge(cart_dir: Path, cid: str, size_xyz: tuple[float, float, float], color=(0.45, 0.52, 0.60, 1.0)) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "description": f"Build box {cid} of size {size_xyz}",
            }
        ),
        encoding="utf-8",
    )
    sx, sy, sz = float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])
    r, g, b, a = (float(c) for c in color)
    (cart_dir / "cartridge.py").write_text(
        f"""from __future__ import annotations
import bpy
import bmesh

def build(ctx, params):
    col = ctx.collection
    mat = bpy.data.materials.new(name="{cid}_Mat")
    mat.diffuse_color = ({r}, {g}, {b}, {a})
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = ({r}, {g}, {b}, {a})
    bsdf.inputs["Roughness"].default_value = 0.65

    mesh = bpy.data.meshes.new("{cid}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= {sx}
        v.co.y *= {sy}
        v.co.z = (v.co.z + 0.5) * {sz}
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("{cid}_Obj", mesh)
    obj.data.materials.append(mat)
    obj["forge_role"] = "render_primary"
    col.objects.link(obj)
    return {{"size": [{sx}, {sy}, {sz}]}}
""",
        encoding="utf-8",
    )


def test_director_cli_greybox_subprocess_sha256_gate(tmp_path: Path):
    """Live subprocess test: director-greybox rejects wrong image_sha256 and passes with valid image_sha256."""
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.6, 0.55, 0.48, 1.0], dtype=np.float32))
    bp = _make_mini_street_blueprint(style_png)
    bp_json = save_blueprint(bp, tmp_path / "bp.json")
    ws = tmp_path / "ws_cli_gb"

    p_init = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-init",
            "--workspace",
            str(ws),
            "--blueprint-json",
            str(bp_json),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_init.returncode == 0, f"director-init failed: {p_init.stderr}\n{p_init.stdout}"

    # (b) Fail-closed rejection when verdict has wrong image_sha256
    wrong_verdict_path = tmp_path / "wrong_verdict.json"
    write_vlm_verdict_file(
        wrong_verdict_path,
        step_id="greybox_gate",
        verdict_json={
            "passed": True,
            "severity": "ok",
            "summary": "Forged stale verdict",
            "issues": [],
            "score": 9.5,
        },
        image_sha256="0" * 64,
    )
    p_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-greybox",
            "--workspace",
            str(ws),
            "--vlm-verdict",
            str(wrong_verdict_path),
            "--render-engine",
            "WORKBENCH",
            "--resolution",
            "128",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_bad.returncode != 0, f"Expected non-zero exit for wrong image_sha256, got 0: {p_bad.stdout}"
    bad_data = json.loads(p_bad.stdout)
    assert bad_data["ok"] is False
    assert bad_data["status"] == "FAILED"
    assert bad_data["verdict_passed"] is False
    assert "Stale VLM verdict rejected" in bad_data["verdict_summary"]

    sheet_path = Path(bad_data["sheet_path"])
    assert sheet_path.is_file()

    # (a) Valid verdict with real image_sha256 of rendered greybox_sheet.png -> PASS
    real_sha = compute_images_sha256([sheet_path])
    good_verdict_path = tmp_path / "good_verdict.json"
    write_vlm_verdict_file(
        good_verdict_path,
        step_id="greybox_gate",
        verdict_json={
            "passed": True,
            "severity": "ok",
            "summary": "Verified greybox sheet matches blueprint",
            "issues": [],
            "score": 9.0,
        },
        image_sha256=real_sha,
    )
    p_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-greybox",
            "--workspace",
            str(ws),
            "--vlm-verdict",
            str(good_verdict_path),
            "--render-engine",
            "WORKBENCH",
            "--resolution",
            "128",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_ok.returncode == 0, f"director-greybox valid verdict failed: {p_ok.stderr}\n{p_ok.stdout}"
    ok_data = json.loads(p_ok.stdout)
    assert ok_data["ok"] is True
    assert ok_data["status"] == "PASSED"
    assert ok_data["verdict_passed"] is True


def test_blueprint_rejects_empty_bom_and_empty_placements():
    cam = CameraSpec(name="MainCam", location=(0.0, -8.0, 4.0), target=(0.0, 0.0, 1.0))
    bom_item = BOMAssetSpec(archetype_id="BoxA", name="Box A", tier="hero", target_size_xyz=(1.0, 1.0, 1.0))
    placement = PlacementSpec(instance_id="box_1", archetype_id="BoxA", location=(0.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="bom"):
        SceneBlueprint(
            project_id="empty_bom",
            description="invalid",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=(cam,),
            bom=(),
            placements=(placement,),
        )

    with pytest.raises(ValueError, match="placements"):
        SceneBlueprint(
            project_id="empty_placements",
            description="invalid",
            bounds_xy=(10.0, 10.0),
            style_bible=StyleBible(),
            cameras=(cam,),
            bom=(bom_item,),
            placements=(),
        )


def test_assemble_from_bom_default_overlap_check_catches_clipping(tmp_path: Path):
    cam = CameraSpec(name="Cam", location=(0.0, -10.0, 4.0), target=(0.0, 0.0, 1.0))
    bp = SceneBlueprint(
        project_id="overlap_test",
        description="Two overlapping boxes",
        bounds_xy=(20.0, 20.0),
        style_bible=StyleBible(),
        cameras=(cam,),
        bom=(BOMAssetSpec(archetype_id="Crate", name="Crate", tier="hero", target_size_xyz=(2.0, 2.0, 2.0)),),
        placements=(
            PlacementSpec(instance_id="crate_a", archetype_id="Crate", location=(0.0, 0.0, 0.0)),
            PlacementSpec(instance_id="crate_b", archetype_id="Crate", location=(0.5, 0.0, 0.0)),
        ),
    )
    ws = tmp_path / "ws_overlap"
    director = SceneDirector(ws)
    critic = _make_auto_pass_file_critic(ws / "verdicts")
    director.register_blueprint(bp)
    assert director.build_greybox(vlm_critic=critic, resolution=(96, 96), bpy_mod=bpy)["ok"] is True

    plan_cart = tmp_path / "plan_crate"
    box_cart = tmp_path / "box_crate"
    _write_plan_cartridge(plan_cart, "plan_crate")
    _write_box_cartridge(box_cart, "build_crate", (2.0, 2.0, 2.0))

    r_bom = director.build_bom_asset(
        "Crate",
        {"PLAN_BUDGET": [StepSpec(step_id="p", cartridge_dir=plan_cart)], "BLOCKOUT": [StepSpec(step_id="b", cartridge_dir=box_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )
    assert r_bom["ok"] is True

    # Default assemble_from_bom must have check_overlap=True and catch clipping
    r_asm = director.assemble_from_bom(bpy_mod=bpy)
    assert r_asm["ok"] is False
    assert r_asm["status"] == "FAILED"
    assert any("clipping" in err for err in r_asm["errors"]), f"Expected clipping error, got {r_asm['errors']}"


def test_assemble_from_bom_ground_support_pass_and_floating_fail(tmp_path: Path):
    cam = CameraSpec(name="Cam", location=(0.0, -12.0, 5.0), target=(0.0, 0.0, 1.0))
    bom = (
        BOMAssetSpec(archetype_id="Platform", name="Platform", tier="midground", target_size_xyz=(6.0, 6.0, 1.0)),
        BOMAssetSpec(archetype_id="Crate", name="Crate", tier="hero", target_size_xyz=(1.0, 1.0, 1.0)),
    )
    plan_plat = tmp_path / "plan_plat"
    plan_crate = tmp_path / "plan_crate"
    plat_cart = tmp_path / "cart_plat"
    crate_cart = tmp_path / "cart_crate"
    _write_plan_cartridge(plan_plat, "plan_plat")
    _write_plan_cartridge(plan_crate, "plan_crate")
    _write_box_cartridge(plat_cart, "build_plat", (6.0, 6.0, 1.0), color=(0.5, 0.5, 0.5, 1.0))
    _write_box_cartridge(crate_cart, "build_crate", (1.0, 1.0, 1.0), color=(0.8, 0.4, 0.2, 1.0))

    # Case 1: Crate standing on top of Platform(ground_support=True) at z=1.0 -> PASS
    bp_pass = SceneBlueprint(
        project_id="support_pass",
        description="Crate grounded on support platform",
        bounds_xy=(20.0, 20.0),
        style_bible=StyleBible(),
        cameras=(cam,),
        bom=bom,
        placements=(
            PlacementSpec(instance_id="platform_0", archetype_id="Platform", location=(0.0, 0.0, 0.0), ground_support=True),
            PlacementSpec(instance_id="crate_on_plat", archetype_id="Crate", location=(0.0, 0.0, 1.0), ground_support=False),
        ),
    )
    ws_pass = tmp_path / "ws_support_pass"
    d_pass = SceneDirector(ws_pass)
    c_pass = _make_auto_pass_file_critic(ws_pass / "verdicts")
    d_pass.register_blueprint(bp_pass)
    assert d_pass.build_greybox(vlm_critic=c_pass, resolution=(96, 96), bpy_mod=bpy)["ok"] is True
    assert d_pass.build_bom_asset(
        "Platform",
        {"PLAN_BUDGET": [StepSpec(step_id="pp", cartridge_dir=plan_plat)], "BLOCKOUT": [StepSpec(step_id="bp", cartridge_dir=plat_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    assert d_pass.build_bom_asset(
        "Crate",
        {"PLAN_BUDGET": [StepSpec(step_id="pc", cartridge_dir=plan_crate)], "BLOCKOUT": [StepSpec(step_id="bc", cartridge_dir=crate_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    res_pass = d_pass.assemble_from_bom(bpy_mod=bpy)
    assert res_pass["ok"] is True, f"Expected grounded crate on support platform to PASS, got: {res_pass}"
    assert bool(bpy.data.objects["platform_0"].get("forge_support", False)) is True

    # Case 2: Crate floating above Platform(ground_support=True) at z=1.8 -> FAIL (floating)
    bp_fail = SceneBlueprint(
        project_id="support_fail",
        description="Crate floating above support platform",
        bounds_xy=(20.0, 20.0),
        style_bible=StyleBible(),
        cameras=(cam,),
        bom=bom,
        placements=(
            PlacementSpec(instance_id="platform_0", archetype_id="Platform", location=(0.0, 0.0, 0.0), ground_support=True),
            PlacementSpec(instance_id="crate_floating", archetype_id="Crate", location=(0.0, 0.0, 1.8), ground_support=False),
        ),
    )
    ws_fail = tmp_path / "ws_support_fail"
    d_fail = SceneDirector(ws_fail)
    c_fail = _make_auto_pass_file_critic(ws_fail / "verdicts")
    d_fail.register_blueprint(bp_fail)
    assert d_fail.build_greybox(vlm_critic=c_fail, resolution=(96, 96), bpy_mod=bpy)["ok"] is True
    assert d_fail.build_bom_asset(
        "Platform",
        {"PLAN_BUDGET": [StepSpec(step_id="pp", cartridge_dir=plan_plat)], "BLOCKOUT": [StepSpec(step_id="bp", cartridge_dir=plat_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    assert d_fail.build_bom_asset(
        "Crate",
        {"PLAN_BUDGET": [StepSpec(step_id="pc", cartridge_dir=plan_crate)], "BLOCKOUT": [StepSpec(step_id="bc", cartridge_dir=crate_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    res_fail = d_fail.assemble_from_bom(bpy_mod=bpy)
    assert res_fail["ok"] is False
    assert res_fail["status"] == "FAILED"
    assert any("floating" in err for err in res_fail["errors"]), f"Expected floating error, got {res_fail['errors']}"


def test_build_bom_asset_default_strict_size_check_rejects_oversized(tmp_path: Path):
    cam = CameraSpec(name="Cam", location=(0.0, -8.0, 4.0), target=(0.0, 0.0, 1.0))
    bp = SceneBlueprint(
        project_id="size_check_test",
        description="Oversized asset must fail default strict_size_check",
        bounds_xy=(20.0, 20.0),
        style_bible=StyleBible(),
        cameras=(cam,),
        bom=(BOMAssetSpec(archetype_id="SmallBox", name="Small Box", tier="hero", target_size_xyz=(1.0, 1.0, 1.0)),),
        placements=(PlacementSpec(instance_id="small_1", archetype_id="SmallBox", location=(0.0, 0.0, 0.0)),),
    )
    ws = tmp_path / "ws_size"
    director = SceneDirector(ws)
    critic = _make_auto_pass_file_critic(ws / "verdicts")
    director.register_blueprint(bp)
    assert director.build_greybox(vlm_critic=critic, resolution=(96, 96), bpy_mod=bpy)["ok"] is True

    plan_cart = tmp_path / "plan_small"
    huge_cart = tmp_path / "cart_huge"
    _write_plan_cartridge(plan_cart, "plan_small")
    _write_box_cartridge(huge_cart, "build_huge", (3.0, 3.0, 3.0))

    # Default strict_size_check=True must fail when actual size exceeds target_size_xyz beyond size_tolerance_ratio
    res = director.build_bom_asset(
        "SmallBox",
        {"PLAN_BUDGET": [StepSpec(step_id="p", cartridge_dir=plan_cart)], "BLOCKOUT": [StepSpec(step_id="b", cartridge_dir=huge_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )
    assert res["ok"] is False
    assert res["status"] == "FAILED"
    assert "Size mismatch" in res["reason"]
    assert len(res["size_warnings"]) == 3


def test_register_blueprint_cascade_invalidates_downstream_phases(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.8, 0.7, 0.5, 1.0], dtype=np.float32))
    bp = _make_mini_street_blueprint(style_png)
    ws = tmp_path / "ws_cascade"
    director = SceneDirector(ws)
    critic = _make_auto_pass_file_critic(ws / "verdicts")

    director.register_blueprint(bp)
    assert director.build_greybox(vlm_critic=critic, resolution=(96, 96), bpy_mod=bpy)["ok"] is True
    assert director.phase_statuses["GREYBOX"] == "PASSED"

    # Re-registering blueprint must cascade-invalidate GREYBOX..FINAL_LOOKDEV to PENDING
    director.register_blueprint(bp)
    assert director.phase_statuses["BLUEPRINT"] == "PASSED"
    for ph in ("GREYBOX", "BOM_FACTORY", "ASSEMBLY", "FINAL_LOOKDEV"):
        assert director.phase_statuses[ph] == "PENDING", f"Phase {ph} was not reset to PENDING"

    # Persisted director_state.json must also reflect the reset
    reloaded = SceneDirector(ws, resume=True)
    for ph in ("GREYBOX", "BOM_FACTORY", "ASSEMBLY", "FINAL_LOOKDEV"):
        assert reloaded.phase_statuses[ph] == "PENDING"

    with pytest.raises(DirectorGateError, match="GREYBOX"):
        director.build_bom_asset("HeroHouse", {}, bpy_mod=bpy)


def test_finalize_director_scene_rejects_tampered_style_bible_reference(tmp_path: Path):
    style_png = write_png_rgba(tmp_path / "style.png", np.full((64, 64, 4), [0.8, 0.7, 0.5, 1.0], dtype=np.float32))
    cam = CameraSpec(name="Cam", location=(0.0, -8.0, 4.0), target=(0.0, 0.0, 1.0))
    bp = SceneBlueprint(
        project_id="tamper_test",
        description="Tampered style bible image must block finalization",
        bounds_xy=(20.0, 20.0),
        style_bible=StyleBible(concept_images=(str(style_png),), lighting_mood="Warm sun"),
        cameras=(cam,),
        bom=(BOMAssetSpec(archetype_id="PropA", name="Prop A", tier="hero", target_size_xyz=(1.0, 1.0, 1.0)),),
        placements=(PlacementSpec(instance_id="prop_1", archetype_id="PropA", location=(0.0, 0.0, 0.0)),),
    )
    ws = tmp_path / "ws_tamper"
    director = SceneDirector(ws)
    critic = _make_auto_pass_file_critic(ws / "verdicts")
    director.register_blueprint(bp)
    assert director.build_greybox(vlm_critic=critic, resolution=(96, 96), bpy_mod=bpy)["ok"] is True

    plan_cart = tmp_path / "plan_a"
    box_cart = tmp_path / "box_a"
    _write_plan_cartridge(plan_cart, "plan_a")
    _write_box_cartridge(box_cart, "box_a", (1.0, 1.0, 1.0))
    assert director.build_bom_asset(
        "PropA",
        {"PLAN_BUDGET": [StepSpec(step_id="p", cartridge_dir=plan_cart)], "BLOCKOUT": [StepSpec(step_id="b", cartridge_dir=box_cart)]},
        run_clay_inspect=False,
        bpy_mod=bpy,
    )["ok"] is True
    assert director.assemble_from_bom(bpy_mod=bpy)["ok"] is True

    # Tamper with concept image bytes on disk after register_blueprint()
    write_png_rgba(style_png, np.full((64, 64, 4), [0.1, 0.2, 0.9, 1.0], dtype=np.float32))

    with pytest.raises(DirectorGateError, match="SHA-256 mismatch"):
        director.finalize_director_scene(bpy_mod=bpy)
