"""Live Phase 4A Part 2 tests on bpy==5.3.1: clay_4view, macro_crops, A/B comparison sheet, A/B auto-rollback loop, CLI/MCP."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import bpy
import bmesh
import numpy as np

from omniforge_core.compat.compat_53 import save_atomic_compressed_blend
from omniforge_core.kernel.playbooks import StageGatePolicy
from omniforge_core.kernel.refinement import run_ab_refinement_step
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.kernel.stage_gate import evaluate_stage_gates
from omniforge_core.qa.contact_sheet import build_ab_comparison_sheet
from omniforge_core.qa.render_inspect import render_inspect
from omniforge_core.qa.vlm_critic import (
    FileBackedVLMCritic,
    compute_images_sha256,
    parse_vlm_verdict_json,
    write_vlm_verdict_file,
)
from omniforge_core.textures.forge import read_png_rgba, write_png_rgba


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_three_object_scene() -> tuple[object, object, object]:
    """Build an asymmetric 3-object scene with distinct heights, colors, and poly counts."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Ground-level box with bright red material
    m1 = bpy.data.meshes.new("BasePlinthMesh")
    bm1 = bmesh.new()
    bmesh.ops.create_cube(bm1, size=1.4)
    bm1.to_mesh(m1)
    bm1.free()
    obj1 = bpy.data.objects.new("BasePlinth", m1)
    obj1.location = (0.0, 0.0, 0.7)
    red_mat = bpy.data.materials.new("HeroRedMat")
    red_mat.diffuse_color = (0.85, 0.12, 0.12, 1.0)
    bsdf = next(n for n in red_mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.85, 0.12, 0.12, 1.0)
    obj1.data.materials.append(red_mat)
    bpy.context.scene.collection.objects.link(obj1)

    # 2. High-poly UV sphere offset to +X, higher Z
    m2 = bpy.data.meshes.new("DetailOrbMesh")
    bm2 = bmesh.new()
    bmesh.ops.create_uvsphere(bm2, u_segments=24, v_segments=16, radius=0.45)
    bm2.to_mesh(m2)
    bm2.free()
    obj2 = bpy.data.objects.new("DetailOrb", m2)
    obj2.location = (1.1, 0.35, 1.85)
    bpy.context.scene.collection.objects.link(obj2)

    # 3. Tall narrow spire offset to -X, +Y
    m3 = bpy.data.meshes.new("TallSpireMesh")
    bm3 = bmesh.new()
    bmesh.ops.create_cone(bm3, cap_ends=True, cap_tris=False, segments=12, radius1=0.3, radius2=0.05, depth=2.6)
    bm3.to_mesh(m3)
    bm3.free()
    obj3 = bpy.data.objects.new("TallSpire", m3)
    obj3.location = (-0.95, 0.6, 1.9)
    bpy.context.scene.collection.objects.link(obj3)

    bpy.context.view_layer.update()
    return obj1, obj2, obj3


def test_clay_4view_is_non_destructive_and_produces_unique_views(tmp_path: Path):
    obj1, _, _ = _build_three_object_scene()
    orig_mat_name = obj1.data.materials[0].name
    assert bpy.context.scene.view_layers[0].material_override is None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = render_inspect(
            tmp_path / "clay",
            mode="clay_4view",
            engine="BLENDER_WORKBENCH",
            resolution=(192, 192),
            save_contact_sheet=True,
            bpy_mod=bpy,
        )
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"Unexpected DeprecationWarnings: {dep_warnings}"

    assert res.clay_override is True
    assert bpy.context.scene.view_layers[0].material_override is None
    assert obj1.data.materials[0].name == orig_mat_name
    assert "__omniforge_clay_mat" not in bpy.data.materials
    assert "__omniforge_clay_key" not in bpy.data.objects
    assert "__omniforge_clay_rim" not in bpy.data.objects

    assert len(res.image_paths) == 4
    hashes = set()
    for p in res.image_paths:
        assert p.is_file() and p.stat().st_size > 100
        hashes.add(_sha256(p))
    assert len(hashes) == 4, "All 4 clay_4view PNGs must have unique SHA-256 digests"
    assert res.contact_sheet_path is not None and res.contact_sheet_path.is_file()

    # Verify StageGate require_clay_inspect enforcement
    policy_clay = StageGatePolicy(
        stage="ASSEMBLY_DETAILING",
        allowed_sockets=("mesh", "collection"),
        anti_slop={"require_clay_inspect": True},
    )
    assert evaluate_stage_gates(
        "ASSEMBLY_DETAILING",
        policy_clay,
        scene=bpy.context.scene,
        inspect_result=res,
    ).passed is True

    orbit_res = render_inspect(
        tmp_path / "orbit",
        mode="orbit_4view",
        engine="BLENDER_WORKBENCH",
        resolution=(128, 128),
        bpy_mod=bpy,
    )
    gate_fail = evaluate_stage_gates(
        "ASSEMBLY_DETAILING",
        policy_clay,
        scene=bpy.context.scene,
        inspect_result=orbit_res,
    )
    assert gate_fail.passed is False
    assert any("require_clay_inspect" in e for e in gate_fail.errors)


def test_macro_crops_renders_four_unique_macros_and_contact_sheet(tmp_path: Path):
    _build_three_object_scene()

    res = render_inspect(
        tmp_path / "macro",
        mode="macro_crops",
        engine="BLENDER_WORKBENCH",
        resolution=(192, 192),
        save_contact_sheet=True,
        bpy_mod=bpy,
    )
    assert len(res.image_paths) == 4
    hashes = {_sha256(p) for p in res.image_paths}
    assert len(hashes) == 4, "All 4 macro_crops PNGs must have unique SHA-256 digests"
    assert res.contact_sheet_path is not None
    assert res.contact_sheet_path.name == "inspect_macro_crops_contact_sheet.png"
    assert res.contact_sheet_path.is_file() and res.contact_sheet_path.stat().st_size > 100


def test_build_ab_comparison_sheet_dimensions_and_vlm_schema_validation(tmp_path: Path):
    # Create synthetic PNGs of differing sizes to verify uniform-height horizontal stitching
    ref_img = write_png_rgba(tmp_path / "ref.png", np.full((60, 90, 4), [0.2, 0.4, 0.8, 1.0], dtype=np.float32))
    before_img = write_png_rgba(tmp_path / "before.png", np.full((120, 100, 4), [0.7, 0.2, 0.2, 1.0], dtype=np.float32))
    after_img = write_png_rgba(tmp_path / "after.png", np.full((120, 100, 4), [0.2, 0.7, 0.3, 1.0], dtype=np.float32))

    # 1. Two images: BEFORE | AFTER
    ab2 = build_ab_comparison_sheet(before_img, after_img, tmp_path / "ab2.png", divider_px=8)
    arr2 = read_png_rgba(ab2)
    assert arr2.shape == (120, 100 + 8 + 100, 4)

    # 2. Three images: REF | BEFORE | AFTER (ref 90x60 scaled to h=120 -> w=180)
    ab3 = build_ab_comparison_sheet(before_img, after_img, tmp_path / "ab3.png", reference_png=ref_img, divider_px=6)
    arr3 = read_png_rgba(ab3)
    assert arr3.shape == (120, 180 + 6 + 100 + 6 + 100, 4)

    # 3. Extended VLMCritiqueVerdict schema validation (valid + fail-closed invalid)
    ok_verdict = parse_vlm_verdict_json(
        json.dumps(
            {
                "passed": True,
                "severity": "ok",
                "summary": "After improves bevel sharpness over before.",
                "issues": [],
                "score": 8.7,
                "ab_winner": "after",
                "reference_image_sha256": _sha256(ref_img),
            }
        )
    )
    assert ok_verdict.passed is True
    assert ok_verdict.score == 8.7
    assert ok_verdict.ab_winner == "after"
    assert ok_verdict.reference_image_sha256 == _sha256(ref_img)

    bad_winner = parse_vlm_verdict_json(
        json.dumps(
            {
                "passed": True,
                "severity": "ok",
                "summary": "Invalid winner",
                "issues": [],
                "ab_winner": "unknown_choice",
            }
        )
    )
    assert bad_winner.passed is False
    assert bad_winner.severity == "critical"

    bad_score = parse_vlm_verdict_json(
        json.dumps(
            {
                "passed": True,
                "severity": "ok",
                "summary": "Score out of range",
                "issues": [],
                "score": 11.5,
            }
        )
    )
    assert bad_score.passed is False
    assert bad_score.severity == "critical"


def _write_vertex_edit_cartridge(cart_dir: Path, cid: str, z_scale: float) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "target_refs": ["BasePlinth"],
                "qa_profile": "existing_asset_mutation",
                "description": f"Refine BasePlinth geometry (z_scale={z_scale})",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        f"""from __future__ import annotations
import bpy

def build(ctx, params):
    obj = bpy.data.objects["BasePlinth"]
    for v in obj.data.vertices:
        v.co.z *= {z_scale}
    obj.data.update()
    return {{"scaled_z": {z_scale}}}
""",
        encoding="utf-8",
    )


def _snapshot_vertices(obj_name: str) -> list[tuple[float, float, float]]:
    obj = bpy.data.objects[obj_name]
    return [(round(float(v.co.x), 6), round(float(v.co.y), 6), round(float(v.co.z), 6)) for v in obj.data.vertices]


def test_ab_refinement_loop_rollback_on_regression_and_commit_on_improvement(tmp_path: Path):
    ref_png = write_png_rgba(tmp_path / "reference.png", np.full((128, 128, 4), [0.4, 0.5, 0.6, 1.0], dtype=np.float32))
    edit_cart = tmp_path / "refine_plinth"
    _write_vertex_edit_cartridge(edit_cart, "refine_plinth", z_scale=1.35)

    # --- Case 1: Regression (ab_winner == "before") -> MUST auto-rollback vertices identically ---
    _build_three_object_scene()
    verts_before_reg = _snapshot_vertices("BasePlinth")

    forge_reg = tmp_path / "forge_reg"
    verdict_dir_reg = forge_reg / "vlm_verdicts"
    file_critic_reg = FileBackedVLMCritic(verdict_dir_reg, require_image_sha256=True)

    def critic_regression(step_id: str, image_paths, task_goal: str):
        sha = compute_images_sha256(image_paths)
        write_vlm_verdict_file(
            verdict_dir_reg,
            step_id=step_id,
            verdict_json={
                "passed": True,
                "severity": "warning",
                "summary": "After stretched silhouette worse than before.",
                "issues": [],
                "score": 4.5,
                "ab_winner": "before",
            },
            image_sha256=sha,
        )
        return file_critic_reg(step_id, image_paths, task_goal)

    runner_reg = ForgeRunner(forge_dir=forge_reg, python_executable=sys.executable, max_attempts=1)
    res_reg = run_ab_refinement_step(
        StepSpec(step_id="ab_reg_01", cartridge_dir=edit_cart),
        runner=runner_reg,
        vlm_critic=critic_regression,
        inspect_mode="clay_4view",
        render_resolution=(128, 128),
        reference_png=ref_png,
        bpy_mod=bpy,
    )
    assert res_reg.reverted is True
    assert res_reg.ok is False
    assert "ab_regression" in res_reg.reason
    assert res_reg.ab_sheet_path is not None and res_reg.ab_sheet_path.is_file()
    assert _snapshot_vertices("BasePlinth") == verts_before_reg

    # --- Case 2: Improvement (passed=True, ab_winner="after", score=8.7) -> MUST keep changes ---
    _build_three_object_scene()
    verts_before_ok = _snapshot_vertices("BasePlinth")

    forge_ok = tmp_path / "forge_ok"
    verdict_dir_ok = forge_ok / "vlm_verdicts"
    file_critic_ok = FileBackedVLMCritic(verdict_dir_ok, require_image_sha256=True)

    def critic_improvement(step_id: str, image_paths, task_goal: str):
        sha = compute_images_sha256(image_paths)
        write_vlm_verdict_file(
            verdict_dir_ok,
            step_id=step_id,
            verdict_json={
                "passed": True,
                "severity": "ok",
                "summary": "After matches reference proportions closely.",
                "issues": [],
                "score": 8.7,
                "ab_winner": "after",
                "reference_image_sha256": _sha256(ref_png),
            },
            image_sha256=sha,
        )
        return file_critic_ok(step_id, image_paths, task_goal)

    runner_ok = ForgeRunner(forge_dir=forge_ok, python_executable=sys.executable, max_attempts=1)
    res_ok = run_ab_refinement_step(
        StepSpec(step_id="ab_ok_01", cartridge_dir=edit_cart),
        runner=runner_ok,
        vlm_critic=critic_improvement,
        inspect_mode="clay_4view",
        render_resolution=(128, 128),
        reference_png=ref_png,
        min_score=7.5,
        bpy_mod=bpy,
    )
    assert res_ok.reverted is False
    assert res_ok.ok is True
    assert res_ok.vlm_verdict is not None
    assert res_ok.vlm_verdict.score == 8.7
    assert res_ok.vlm_verdict.ab_winner == "after"
    assert res_ok.ab_sheet_path is not None and res_ok.ab_sheet_path.is_file()
    assert _snapshot_vertices("BasePlinth") != verts_before_ok


def test_mcp_and_cli_inspect_clay_macro_and_forge_pbr_subprocess(tmp_path: Path):
    _build_three_object_scene()
    ws = tmp_path / "mcp_ws"
    ws.mkdir()
    blend_file = save_atomic_compressed_blend(ws / "scene.blend", bpy_mod=bpy)
    src_tex = write_png_rgba(tmp_path / "tex.png", np.full((32, 32, 4), [0.3, 0.6, 0.2, 1.0], dtype=np.float32))

    # 1. CLI inspect-clay-macro
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "inspect-clay-macro",
            "--workspace",
            str(ws),
            "--mode",
            "macro_crops",
            "--blend",
            str(blend_file),
            "--resolution",
            "128",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli_proc.returncode == 0, f"CLI inspect-clay-macro failed: {cli_proc.stderr}\n{cli_proc.stdout}"
    cli_data = json.loads(cli_proc.stdout)
    assert cli_data["ok"] is True
    assert len(cli_data["image_paths"]) == 4
    assert Path(cli_data["contact_sheet_path"]).is_file()

    # 2. MCP server subprocess calling omniforge_inspect_clay_macro AND omniforge_forge_pbr
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "omniforge_inspect_clay_macro",
                "arguments": {
                    "workspace": str(ws),
                    "mode": "clay_4view",
                    "blend_path": str(blend_file),
                    "resolution": 128,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "omniforge_forge_pbr",
                "arguments": {
                    "image_path": str(src_tex),
                    "output_dir": str(tmp_path / "mcp_pbr_out"),
                    "mode": "pbr",
                },
            },
        },
    ]
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert mcp_proc.returncode == 0, f"MCP subprocess failed: {mcp_proc.stderr}"
    responses = [json.loads(line) for line in mcp_proc.stdout.strip().splitlines() if line.strip()]
    assert len(responses) == 4

    tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
    assert {"omniforge_inspect_clay_macro", "omniforge_forge_pbr"}.issubset(tool_names)

    clay_res = responses[2]["result"]
    assert clay_res["isError"] is False
    clay_body = json.loads(clay_res["content"][0]["text"])
    assert clay_body["ok"] is True
    assert clay_body["clay_override"] is True
    assert len(clay_body["image_paths"]) == 4

    pbr_res = responses[3]["result"]
    assert pbr_res["isError"] is False
    pbr_body = json.loads(pbr_res["content"][0]["text"])
    assert pbr_body["ok"] is True
    assert Path(pbr_body["pbr_pack"]["normal_path"]).is_file()


def test_clay_4view_differs_from_orbit_and_is_neutral_grey_on_workbench_and_cycles(tmp_path: Path):
    """Bright red cube must render visibly different and neutral grey in clay_4view on both engines."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("RedCubeMesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(mesh)
    bm.free()
    cube = bpy.data.objects.new("RedCube", mesh)
    cube.location = (0.0, 0.0, 1.0)
    cube.color = (0.95, 0.05, 0.05, 1.0)

    red_mat = bpy.data.materials.new("BrightRedMat")
    red_mat.diffuse_color = (0.95, 0.05, 0.05, 1.0)
    bsdf = next(n for n in red_mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.05, 0.05, 1.0)
    cube.data.materials.append(red_mat)
    bpy.context.scene.collection.objects.link(cube)
    bpy.context.view_layer.update()

    scene = bpy.context.scene
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "OBJECT"
    shading.single_color = (0.12, 0.34, 0.56)
    shading.show_cavity = False

    prev_light = str(shading.light)
    prev_color_type = str(shading.color_type)
    prev_single_color = tuple(float(c) for c in shading.single_color)
    prev_show_cavity = bool(shading.show_cavity)

    # Check both BLENDER_WORKBENCH and CYCLES
    for engine in ("BLENDER_WORKBENCH", "CYCLES"):
        res_color = render_inspect(
            tmp_path / f"color_{engine}",
            mode="orbit_4view",
            engine=engine,
            resolution=(128, 128),
            samples=8,
            bpy_mod=bpy,
        )
        res_clay = render_inspect(
            tmp_path / f"clay_{engine}",
            mode="clay_4view",
            engine=engine,
            resolution=(128, 128),
            samples=8,
            bpy_mod=bpy,
        )

        # Verify state restoration
        assert scene.view_layers[0].material_override is None
        assert str(shading.light) == prev_light
        assert str(shading.color_type) == prev_color_type
        assert np.allclose(tuple(shading.single_color), prev_single_color, atol=1e-4)
        assert bool(shading.show_cavity) == prev_show_cavity

        img_color = read_png_rgba(res_color.image_paths[0])[:, :, :3]
        img_clay = read_png_rgba(res_clay.image_paths[0])[:, :, :3]

        mean_abs_diff = float(np.mean(np.abs(img_color - img_clay)))
        assert mean_abs_diff > 0.05, f"{engine}: clay vs color mean_abs_diff={mean_abs_diff:.4f} <= 0.05"

        # Object pixels: strongly red in color render (R - G > 0.2)
        obj_mask = (img_color[:, :, 0] - img_color[:, :, 1]) > 0.2
        assert int(np.sum(obj_mask)) > 50, f"{engine}: expected >50 red object pixels"
        obj_clay = img_clay[obj_mask]
        mean_r = float(np.mean(obj_clay[:, 0]))
        mean_g = float(np.mean(obj_clay[:, 1]))
        mean_b = float(np.mean(obj_clay[:, 2]))
        assert abs(mean_r - mean_g) < 0.03, f"{engine}: clay not neutral grey R={mean_r:.4f}, G={mean_g:.4f}"
        assert abs(mean_r - mean_b) < 0.03, f"{engine}: clay not neutral grey R={mean_r:.4f}, B={mean_b:.4f}"
        print(f"[CLAY_METRIC] {engine}: mean_abs_diff={mean_abs_diff:.4f}, RGB=({mean_r:.4f}, {mean_g:.4f}, {mean_b:.4f}), obj_px={int(np.sum(obj_mask))}")
