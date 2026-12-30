"""Live Phase 3C tests on bpy==5.3.1: target_refs scoped edit, armature/Layered Actions, Cloth physics, and batch_map."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import bpy
import bmesh

from omniforge_core.compat.compat_53 import insert_keyframe_53, iter_action_fcurves
from omniforge_core.kernel.physics import simulate_cloth_and_freeze
from omniforge_core.kernel.playbooks import build_default_playbook, select_playbook
from omniforge_core.kernel.runner import ForgeRunner, StepSpec, run_batch_map
from omniforge_core.kernel.scoped_diff import capture_scene_digest
from omniforge_core.mcp_server import TOOL_DEFINITIONS, handle_jsonrpc_message
from omniforge_core.qa.checks import check_rig_animation, check_simulation_bake
from omniforge_core.sandbox.job_manifest import read_job_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = REPO_ROOT / "library"


def _build_chair_and_table_scene() -> None:
    """Create a live scene with HeroChair and ForeignTable at known positions."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    for name, loc in (("HeroChair", (0.0, 0.0, 0.5)), ("ForeignTable", (3.0, 0.0, 0.5))):
        mesh = bpy.data.meshes.new(f"{name}Mesh")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = loc
        bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()


def _write_edit_cartridge(cart_dir: Path, cid: str, body_code: str, target_refs: list[str]) -> None:
    cart_dir.mkdir(parents=True, exist_ok=True)
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": cid,
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "target_refs": target_refs,
                "qa_profile": "existing_asset_mutation",
                "description": f"Scoped edit cartridge {cid}",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(body_code, encoding="utf-8")


def test_target_refs_allowed_edit_unauthorized_rollback_and_noop_rejection(tmp_path: Path):
    # 1. Allowed edit on HeroChair: passes and leaves ForeignTable untouched
    _build_chair_and_table_scene()
    before = capture_scene_digest(bpy_mod=bpy)

    good_cart = tmp_path / "edit_chair_good"
    _write_edit_cartridge(
        good_cart,
        "edit_chair_good",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    assert "HeroChair" in ctx.target_refs
    chair = bpy.data.objects["HeroChair"]
    chair.location.x += 0.5
    for v in chair.data.vertices:
        v.co.z *= 1.25
    chair.data.update()
    return {"edited": "HeroChair"}
""",
        target_refs=["HeroChair"],
    )

    runner = ForgeRunner(forge_dir=tmp_path / "forge_good", python_executable=sys.executable, max_attempts=1)
    rep_good = runner.run_dag(
        [StepSpec(step_id="edit_chair_01", cartridge_dir=good_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_good.ok is True, f"Expected allowed edit to pass, got error={rep_good.error}"
    assert rep_good.qa_result is not None and rep_good.qa_result.passed is True
    assert "HeroChair" in rep_good.qa_result.metrics["mutated_targets"]

    after_good = capture_scene_digest(bpy_mod=bpy)
    assert after_good["HeroChair"] != before["HeroChair"]
    assert after_good["ForeignTable"] == before["ForeignTable"]

    # 2. Unauthorized edit: cartridge moves ForeignTable outside target_refs -> UNAUTHORIZED_MUTATION + rollback
    _build_chair_and_table_scene()
    before_unauth = capture_scene_digest(bpy_mod=bpy)

    bad_cart = tmp_path / "edit_chair_rogue"
    _write_edit_cartridge(
        bad_cart,
        "edit_chair_rogue",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    bpy.data.objects["HeroChair"].location.x += 0.5
    bpy.data.objects["ForeignTable"].location.y += 2.0
    return {"edited": "both"}
""",
        target_refs=["HeroChair"],
    )

    runner_bad = ForgeRunner(forge_dir=tmp_path / "forge_bad", python_executable=sys.executable, max_attempts=1)
    rep_bad = runner_bad.run_dag(
        [StepSpec(step_id="edit_rogue_01", cartridge_dir=bad_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_bad.ok is False
    assert "UNAUTHORIZED_MUTATION" in rep_bad.error
    assert rep_bad.rolled_back_snapshot_id is not None

    after_rollback = capture_scene_digest(bpy_mod=bpy)
    assert after_rollback["HeroChair"] == before_unauth["HeroChair"]
    assert after_rollback["ForeignTable"] == before_unauth["ForeignTable"]

    # 3. Unauthorized deletion of ForeignTable -> UNAUTHORIZED_MUTATION + rollback
    _build_chair_and_table_scene()
    del_cart = tmp_path / "edit_chair_delete_foreign"
    _write_edit_cartridge(
        del_cart,
        "edit_chair_delete_foreign",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    bpy.data.objects["HeroChair"].location.x += 0.25
    ft = bpy.data.objects["ForeignTable"]
    bpy.data.objects.remove(ft, do_unlink=True)
    return {}
""",
        target_refs=["HeroChair"],
    )
    runner_del = ForgeRunner(forge_dir=tmp_path / "forge_del", python_executable=sys.executable, max_attempts=1)
    rep_del = runner_del.run_dag(
        [StepSpec(step_id="edit_del_01", cartridge_dir=del_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_del.ok is False
    assert "UNAUTHORIZED_MUTATION" in rep_del.error
    assert "ForeignTable" in bpy.data.objects

    # 4. No-op edit: cartridge touches nothing -> NO_OP_MUTATION
    _build_chair_and_table_scene()
    noop_cart = tmp_path / "edit_chair_noop"
    _write_edit_cartridge(
        noop_cart,
        "edit_chair_noop",
        """from __future__ import annotations

def build(ctx, params):
    return {"noop": True}
""",
        target_refs=["HeroChair"],
    )
    runner_noop = ForgeRunner(forge_dir=tmp_path / "forge_noop", python_executable=sys.executable, max_attempts=1)
    rep_noop = runner_noop.run_dag(
        [StepSpec(step_id="edit_noop_01", cartridge_dir=noop_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_noop.ok is False
    assert "NO_OP_MUTATION" in rep_noop.error


def test_armature_socket_layered_actions_and_rig_animation_qa(tmp_path: Path):
    # Verify playbooks allow 'armature' on BLOCKOUT, ASSEMBLY_DETAILING, LOOKDEV_LIGHTING
    hero_pb = select_playbook("", explicit_id="hero_prop")
    def_pb = build_default_playbook()
    for pb in (hero_pb, def_pb):
        for stage in ("BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING"):
            assert "armature" in pb.policy_for(stage).allowed_sockets

    # 1. Valid 2-bone rig + 20-frame Layered Action + skinned mesh passes rig_animation QA
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("forge::step::rig_valid")
    bpy.context.scene.collection.children.link(col)

    arm_data = bpy.data.armatures.new("HeroRigData")
    arm_obj = bpy.data.objects.new("HeroRig", arm_data)
    col.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    b1 = arm_data.edit_bones.new("Root")
    b1.head = (0.0, 0.0, 0.0)
    b1.tail = (0.0, 0.0, 1.0)
    b2 = arm_data.edit_bones.new("Upper")
    b2.head = (0.0, 0.0, 1.0)
    b2.tail = (0.0, 0.0, 2.0)
    b2.parent = b1
    bpy.ops.object.mode_set(mode="OBJECT")

    pb_upper = arm_obj.pose.bones["Upper"]
    pb_upper.rotation_mode = "XYZ"
    pb_upper.rotation_euler = (0.0, 0.0, 0.0)
    act = insert_keyframe_53(
        arm_obj,
        'pose.bones["Upper"].rotation_euler',
        frame=1,
        action_name="HeroRigWalk",
        bpy_mod=bpy,
    )
    pb_upper.rotation_euler = (0.6, 0.0, 0.0)
    insert_keyframe_53(arm_obj, 'pose.bones["Upper"].rotation_euler', frame=20, bpy_mod=bpy)

    fcurves = list(iter_action_fcurves(act))
    assert len(fcurves) >= 3

    # Add a skinned mesh bound to the armature
    mesh = bpy.data.meshes.new("RiggedBodyMesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.5)
    bm.to_mesh(mesh)
    bm.free()
    body_obj = bpy.data.objects.new("RiggedBody", mesh)
    col.objects.link(body_obj)
    body_obj.parent = arm_obj
    vg = body_obj.vertex_groups.new(name="Root")
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    amod = body_obj.modifiers.new(name="Armature", type="ARMATURE")
    amod.object = arm_obj

    qa_pass = check_rig_animation(col, require_action=True, bpy_mod=bpy)
    assert qa_pass.passed is True, f"Valid rig failed QA: {qa_pass.errors}"
    assert qa_pass.metrics["total_bones"] == 2
    assert qa_pass.metrics["total_fcurves"] >= 3
    assert qa_pass.metrics["skinned_meshes"] == 1

    # 2. Empty armature (0 bones) -> FAIL
    col_empty = bpy.data.collections.new("forge::step::rig_empty")
    bpy.context.scene.collection.children.link(col_empty)
    empty_arm = bpy.data.objects.new("EmptyRig", bpy.data.armatures.new("EmptyRigData"))
    col_empty.objects.link(empty_arm)
    qa_empty = check_rig_animation(col_empty, require_action=False, bpy_mod=bpy)
    assert qa_empty.passed is False
    assert any("0 bones" in e for e in qa_empty.errors)

    # 3. Rig without Action when require_action=True -> FAIL
    col_no_act = bpy.data.collections.new("forge::step::rig_no_action")
    bpy.context.scene.collection.children.link(col_no_act)
    arm_data2 = bpy.data.armatures.new("StaticRigData")
    arm_obj2 = bpy.data.objects.new("StaticRig", arm_data2)
    col_no_act.objects.link(arm_obj2)
    bpy.context.view_layer.objects.active = arm_obj2
    bpy.ops.object.mode_set(mode="EDIT")
    sb = arm_data2.edit_bones.new("Spine")
    sb.head = (0.0, 0.0, 0.0)
    sb.tail = (0.0, 0.0, 1.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    qa_no_act = check_rig_animation(col_no_act, require_action=True, bpy_mod=bpy)
    assert qa_no_act.passed is False
    assert any("no bound Action" in e for e in qa_no_act.errors)

    # 4. Also verify end-to-end ForgeRunner execution of an 'armature' socket cartridge
    rig_cart = tmp_path / "rig_cart_v1"
    rig_cart.mkdir()
    (rig_cart / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "rig_cart_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "armature",
                "qa_profile": "rig_animation",
                "description": "Animated 2-bone rig cartridge",
            }
        ),
        encoding="utf-8",
    )
    (rig_cart / "cartridge.py").write_text(
        """from __future__ import annotations
import bpy
from omniforge_core.compat.compat_53 import insert_keyframe_53

def build(ctx, params):
    arm_data = bpy.data.armatures.new("CartRigData")
    arm_obj = bpy.data.objects.new("CartRig", arm_data)
    ctx.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    b1 = arm_data.edit_bones.new("Base")
    b1.head = (0.0, 0.0, 0.0)
    b1.tail = (0.0, 0.0, 0.8)
    b2 = arm_data.edit_bones.new("Arm")
    b2.head = (0.0, 0.0, 0.8)
    b2.tail = (0.0, 0.0, 1.6)
    b2.parent = b1
    bpy.ops.object.mode_set(mode="OBJECT")
    pb = arm_obj.pose.bones["Arm"]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0.0, 0.0, 0.0)
    insert_keyframe_53(arm_obj, 'pose.bones["Arm"].rotation_euler', frame=1, action_name="CartRigAct", bpy_mod=bpy)
    pb.rotation_euler = (0.4, 0.0, 0.0)
    insert_keyframe_53(arm_obj, 'pose.bones["Arm"].rotation_euler', frame=15, bpy_mod=bpy)
    return {"bones": 2}
""",
        encoding="utf-8",
    )
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(forge_dir=tmp_path / "forge_rig", python_executable=sys.executable, max_attempts=1)
    rep_rig = runner.run_dag(
        [StepSpec(step_id="rig_step_01", cartridge_dir=rig_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_rig.ok is True, f"Armature cartridge runner failed: {rep_rig.error}"
    assert rep_rig.qa_result is not None and rep_rig.qa_result.passed is True


def test_headless_cloth_simulation_and_simulation_bake_qa():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Collider cube centered at z=0.5 (top face at z=1.0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    collider = bpy.context.active_object
    collider.name = "ClothColliderCube"

    # Subdivided cloth plane at z=1.5
    cloth_mesh = bpy.data.meshes.new("ClothGridMesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, 1.5), verts=bm.verts)
    bm.to_mesh(cloth_mesh)
    bm.free()
    cloth_obj = bpy.data.objects.new("ClothSheet", cloth_mesh)
    bpy.context.scene.collection.objects.link(cloth_obj)

    sim_res = simulate_cloth_and_freeze(
        cloth_obj,
        frame_start=1,
        frame_end=15,
        collision_objs=[collider],
        quality=5,
        freeze_mesh=True,
        bpy_mod=bpy,
    )
    assert sim_res.has_nan is False
    assert sim_res.frozen is True
    assert sim_res.max_displacement_m > 0.05
    assert sim_res.mean_displacement_m > 0.05
    assert all(m.type != "CLOTH" for m in cloth_obj.modifiers)

    qa_pass = check_simulation_bake(sim_res.verts_start, sim_res.verts_end, min_displacement=0.05)
    assert qa_pass.passed is True, f"Valid cloth sim failed QA: {qa_pass.errors}"
    assert qa_pass.metrics["max_displacement_m"] > 0.05
    assert qa_pass.metrics["has_nan"] is False

    # Static/unmoved mesh (0 displacement) MUST fail check_simulation_bake
    qa_static = check_simulation_bake(sim_res.verts_start, sim_res.verts_start, min_displacement=1e-3)
    assert qa_static.passed is False
    assert any("negligible deformation" in e for e in qa_static.errors)


def test_batch_map_csv_cli_and_mcp(tmp_path: Path):
    variants_csv = tmp_path / "crate_variants.csv"
    variants_csv.write_text(
        "size_m,slat_count\n"
        "0.6,3\n"
        "1.0,4\n"
        "1.5,6\n",
        encoding="utf-8",
    )

    # 1. Direct Python API run_batch_map
    out_dir = tmp_path / "batch_out"
    res = run_batch_map(
        cartridge_path=LIBRARY_DIR / "wooden_crate_v1",
        variants_table_path=variants_csv,
        output_dir=out_dir,
        sample_preview_count=3,
        export_glb=True,
        step_prefix="crate",
        python_executable=sys.executable,
        bpy_mod=bpy,
    )
    assert res["ok"] is True
    assert res["total_variants"] == 3
    assert res["succeeded_count"] == 3
    assert res["failed_count"] == 0

    manifest_path = Path(res["batch_manifest_path"])
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["all_ok"] is True
    assert len(manifest["variants"]) == 3
    for i, var in enumerate(manifest["variants"]):
        assert var["step_id"] == f"crate_{i:03d}"
        assert var["ok"] is True
        assert var["qa_passed"] is True
        assert var["blend_path"] and Path(var["blend_path"]).is_file()
        assert var["blend_sha256"] and len(var["blend_sha256"]) == 64
        assert var["glb_path"] and Path(var["glb_path"]).is_file()
        assert var["glb_sha256"] and len(var["glb_sha256"]) == 64

    # Verify job_manifest.json recorded all 3 steps as parallel_dag
    jm = read_job_manifest(out_dir / ".forge")
    assert jm is not None
    assert jm["summary"]["total"] == 3
    assert jm["summary"]["parallel_dag"] == 3
    assert jm["summary"]["completed_count"] == 3

    # Verify sample contact sheet PNG on disk
    cs_path = Path(res["contact_sheet_path"])
    assert cs_path.is_file() and cs_path.stat().st_size > 100

    # 2. Verify CLI run-batch subprocess
    cli_ws = tmp_path / "cli_batch_ws"
    cli_ws.mkdir()
    cli_out = tmp_path / "cli_batch_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "run-batch",
            "--workspace",
            str(cli_ws),
            "--cartridge",
            "wooden_crate_v1",
            "--variants",
            str(variants_csv),
            "--out-dir",
            str(cli_out),
            "--sample-previews",
            "2",
            "--prefix",
            "clicrate",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"CLI run-batch failed: {proc.stderr}\n{proc.stdout}"
    cli_res = json.loads(proc.stdout)
    assert cli_res["ok"] is True
    assert cli_res["succeeded_count"] == 3
    assert Path(cli_res["contact_sheet_path"]).is_file()

    # 3. Verify 7th MCP tool omniforge_run_batch in TOOL_DEFINITIONS and JSON-RPC dispatch
    tool_names = [t["name"] for t in TOOL_DEFINITIONS]
    assert "omniforge_run_batch" in tool_names
    assert len(tool_names) == 7

    mcp_ws = tmp_path / "mcp_batch_ws"
    mcp_ws.mkdir()
    small_json = tmp_path / "small_variants.json"
    small_json.write_text(json.dumps([{"size_m": 0.8, "slat_count": 3}]), encoding="utf-8")
    rpc_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "omniforge_run_batch",
                "arguments": {
                    "workspace": str(mcp_ws),
                    "cartridge": "wooden_crate_v1",
                    "variants_table_path": str(small_json),
                    "sample_preview_count": 1,
                    "export_glb": True,
                    "step_prefix": "mcpcrate",
                },
            },
        }
    )
    assert rpc_resp is not None
    assert rpc_resp["result"]["isError"] is False
    mcp_data = json.loads(rpc_resp["result"]["content"][0]["text"])
    assert mcp_data["ok"] is True
    assert mcp_data["succeeded_count"] == 1
    assert Path(mcp_data["batch_manifest_path"]).is_file()


def _build_chair_and_table_with_materials() -> None:
    """Create a live scene with HeroChair (ChairMat) and ForeignTable (TableMat) without setting use_nodes."""
    _build_chair_and_table_scene()
    for obj_name, mat_name, color in (
        ("HeroChair", "ChairMat", (0.2, 0.4, 0.8, 1.0)),
        ("ForeignTable", "TableMat", (0.8, 0.2, 0.2, 1.0)),
    ):
        mat = bpy.data.materials.new(mat_name)
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = color
        bpy.data.objects[obj_name].data.materials.append(mat)
    bpy.context.view_layer.update()


def test_scoped_diff_tracks_modifiers_and_in_place_material_edits(tmp_path: Path):
    # 1. Unauthorized modifier (BEVEL) added to ForeignTable outside target_refs -> UNAUTHORIZED_MUTATION + rollback
    _build_chair_and_table_with_materials()
    before_mod = capture_scene_digest(bpy_mod=bpy)

    mod_cart = tmp_path / "edit_foreign_modifier"
    _write_edit_cartridge(
        mod_cart,
        "edit_foreign_modifier",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    bpy.data.objects["HeroChair"].location.x += 0.2
    ft = bpy.data.objects["ForeignTable"]
    bev = ft.modifiers.new(name="RogueBevel", type="BEVEL")
    bev.width = 0.05
    bev.segments = 3
    return {"rogue_mod": True}
""",
        target_refs=["HeroChair"],
    )
    runner_mod = ForgeRunner(forge_dir=tmp_path / "forge_mod", python_executable=sys.executable, max_attempts=1)
    rep_mod = runner_mod.run_dag(
        [StepSpec(step_id="edit_mod_01", cartridge_dir=mod_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_mod.ok is False
    assert "UNAUTHORIZED_MUTATION" in rep_mod.error
    assert rep_mod.rolled_back_snapshot_id is not None
    assert len(bpy.data.objects["ForeignTable"].modifiers) == 0
    assert capture_scene_digest(bpy_mod=bpy) == before_mod

    # 2. Unauthorized in-place Base Color edit on ForeignTable's TableMat -> UNAUTHORIZED_MUTATION + rollback
    _build_chair_and_table_with_materials()
    before_mat = capture_scene_digest(bpy_mod=bpy)

    mat_rogue_cart = tmp_path / "edit_foreign_mat_inplace"
    _write_edit_cartridge(
        mat_rogue_cart,
        "edit_foreign_mat_inplace",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    bpy.data.objects["HeroChair"].location.x += 0.2
    mat = bpy.data.objects["ForeignTable"].material_slots[0].material
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.05, 0.95, 0.1, 1.0)
    return {"rogue_mat": True}
""",
        target_refs=["HeroChair"],
    )
    runner_mat = ForgeRunner(forge_dir=tmp_path / "forge_mat_rogue", python_executable=sys.executable, max_attempts=1)
    rep_mat = runner_mat.run_dag(
        [StepSpec(step_id="edit_mat_rogue_01", cartridge_dir=mat_rogue_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_mat.ok is False
    assert "UNAUTHORIZED_MUTATION" in rep_mat.error
    assert rep_mat.rolled_back_snapshot_id is not None
    assert capture_scene_digest(bpy_mod=bpy) == before_mat

    # 3. Allowed in-place Base Color recolor on HeroChair inside target_refs -> PASS (NOT NO_OP_MUTATION)
    _build_chair_and_table_with_materials()
    before_ok = capture_scene_digest(bpy_mod=bpy)

    mat_ok_cart = tmp_path / "edit_chair_mat_inplace"
    _write_edit_cartridge(
        mat_ok_cart,
        "edit_chair_mat_inplace",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    mat = bpy.data.objects["HeroChair"].material_slots[0].material
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.9, 0.75, 0.1, 1.0)
    return {"recolored": "HeroChair"}
""",
        target_refs=["HeroChair"],
    )
    runner_ok = ForgeRunner(forge_dir=tmp_path / "forge_mat_ok", python_executable=sys.executable, max_attempts=1)
    rep_ok = runner_ok.run_dag(
        [StepSpec(step_id="edit_mat_ok_01", cartridge_dir=mat_ok_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_ok.ok is True, f"Allowed in-place material edit failed: {rep_ok.error}"
    assert rep_ok.qa_result is not None and rep_ok.qa_result.passed is True
    assert "HeroChair" in rep_ok.qa_result.metrics["mutated_targets"]

    after_ok = capture_scene_digest(bpy_mod=bpy)
    assert after_ok["HeroChair"] != before_ok["HeroChair"]
    assert after_ok["ForeignTable"] == before_ok["ForeignTable"]
    chair_bsdf = next(
        n for n in bpy.data.objects["HeroChair"].material_slots[0].material.node_tree.nodes
        if n.type == "BSDF_PRINCIPLED"
    )
    assert round(float(chair_bsdf.inputs["Base Color"].default_value[0]), 2) == 0.9


def test_scoped_edit_runs_geometry_qa_nan_rollback_and_render_inspect_vlm(tmp_path: Path):
    from omniforge_core.qa.vlm_critic import VLMCritiqueVerdict

    # 1. NaN vertex written to allowed HeroChair -> geometry QA in is_scoped_edit catches NaN and rolls back
    _build_chair_and_table_scene()
    before_nan = capture_scene_digest(bpy_mod=bpy)

    nan_cart = tmp_path / "edit_chair_nan"
    _write_edit_cartridge(
        nan_cart,
        "edit_chair_nan",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    chair = bpy.data.objects["HeroChair"]
    chair.data.vertices[0].co.z = float("nan")
    chair.data.update()
    return {"corrupted": True}
""",
        target_refs=["HeroChair"],
    )
    runner_nan = ForgeRunner(forge_dir=tmp_path / "forge_nan", python_executable=sys.executable, max_attempts=1)
    rep_nan = runner_nan.run_dag(
        [StepSpec(step_id="edit_nan_01", cartridge_dir=nan_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_nan.ok is False
    assert "NaN" in rep_nan.error
    assert rep_nan.rolled_back_snapshot_id is not None
    assert capture_scene_digest(bpy_mod=bpy) == before_nan

    # 2. Valid scoped edit with render_inspect_mode="hero_shot" + vlm_critic -> renders PNG and invokes critic
    _build_chair_and_table_with_materials()
    good_cart = tmp_path / "edit_chair_inspect"
    _write_edit_cartridge(
        good_cart,
        "edit_chair_inspect",
        """from __future__ import annotations
import bpy

def build(ctx, params):
    chair = bpy.data.objects["HeroChair"]
    chair.location.z += 0.25
    return {"lifted": True}
""",
        target_refs=["HeroChair"],
    )

    critic_calls: list[tuple[str, list[Path], str]] = []

    def _pass_critic(step_id: str, image_paths: tuple[Path, ...], goal: str) -> VLMCritiqueVerdict:
        critic_calls.append((step_id, list(image_paths), goal))
        return VLMCritiqueVerdict(passed=True, severity="PASS", summary="Scoped edit looks clean")

    runner_insp = ForgeRunner(forge_dir=tmp_path / "forge_insp", python_executable=sys.executable, max_attempts=1)
    rep_insp = runner_insp.run_dag(
        [
            StepSpec(
                step_id="edit_insp_01",
                cartridge_dir=good_cart,
                render_inspect_mode="hero_shot",
                render_resolution=(192, 192),
                task_goal="Lift HeroChair by 0.25m",
            )
        ],
        bpy_mod=bpy,
        vlm_critic=_pass_critic,
        emit_approval_gate=False,
    )[0]
    assert rep_insp.ok is True, f"Scoped edit with render_inspect failed: {rep_insp.error}"
    assert rep_insp.inspect_result is not None
    assert len(rep_insp.inspect_result.image_paths) >= 1
    assert all(p.is_file() and p.stat().st_size > 100 for p in rep_insp.inspect_result.image_paths)
    assert len(critic_calls) == 1
    assert critic_calls[0][0] == "edit_insp_01"
    assert rep_insp.vlm_verdict is not None and rep_insp.vlm_verdict.passed is True


def test_simulation_bake_runner_e2e_pass_and_fail(tmp_path: Path):
    # 1. Zero-displacement "frozen" cloth cartridge -> FAIL + rollback via ForgeRunner
    frozen_cart = tmp_path / "cloth_frozen_fail"
    frozen_cart.mkdir()
    (frozen_cart / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "cloth_frozen_fail",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "qa_profile": "simulation_bake",
                "description": "Zero-displacement cloth cartridge",
            }
        ),
        encoding="utf-8",
    )
    (frozen_cart / "cartridge.py").write_text(
        """from __future__ import annotations
import bmesh
import bpy

def build(ctx, params):
    mesh = bpy.data.meshes.new("StaticClothMesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=1.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("StaticCloth", mesh)
    ctx.collection.objects.link(obj)
    verts = [[float(v.co.x), float(v.co.y), float(v.co.z)] for v in mesh.vertices]
    return {"verts_start": verts, "verts_end": verts, "min_displacement": 0.01}
""",
        encoding="utf-8",
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner_fail = ForgeRunner(forge_dir=tmp_path / "forge_sim_fail", python_executable=sys.executable, max_attempts=1)
    rep_fail = runner_fail.run_dag(
        [StepSpec(step_id="sim_fail_01", cartridge_dir=frozen_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_fail.ok is False
    assert "negligible deformation" in rep_fail.error
    assert rep_fail.rolled_back_snapshot_id is not None
    assert "forge::step::sim_fail_01" not in bpy.data.collections

    # 2. Real headless simulate_cloth_and_freeze cartridge -> PASS via ForgeRunner
    real_cart = tmp_path / "cloth_sim_pass"
    real_cart.mkdir()
    (real_cart / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "cloth_sim_pass",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "collection",
                "qa_profile": "simulation_bake",
                "description": "Real headless cloth simulation cartridge",
            }
        ),
        encoding="utf-8",
    )
    (real_cart / "cartridge.py").write_text(
        """from __future__ import annotations
import bmesh
import bpy
from omniforge_core.kernel.physics import simulate_cloth_and_freeze

def build(ctx, params):
    col_mesh = bpy.data.meshes.new("SimColliderMesh")
    bm_c = bmesh.new()
    bmesh.ops.create_cube(bm_c, size=1.0)
    bmesh.ops.translate(bm_c, vec=(0.0, 0.0, 0.5), verts=bm_c.verts)
    bm_c.to_mesh(col_mesh)
    bm_c.free()
    collider = bpy.data.objects.new("SimCollider", col_mesh)
    ctx.collection.objects.link(collider)

    cloth_mesh = bpy.data.meshes.new("SimClothMesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=1.0)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, 1.5), verts=bm.verts)
    bm.to_mesh(cloth_mesh)
    bm.free()
    cloth_obj = bpy.data.objects.new("SimCloth", cloth_mesh)
    ctx.collection.objects.link(cloth_obj)

    return simulate_cloth_and_freeze(
        cloth_obj,
        frame_start=1,
        frame_end=15,
        collision_objs=[collider],
        quality=5,
        freeze_mesh=True,
        bpy_mod=bpy,
    )
""",
        encoding="utf-8",
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner_pass = ForgeRunner(forge_dir=tmp_path / "forge_sim_pass", python_executable=sys.executable, max_attempts=1)
    rep_pass = runner_pass.run_dag(
        [StepSpec(step_id="sim_pass_01", cartridge_dir=real_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_pass.ok is True, f"Valid cloth simulation_bake failed: {rep_pass.error}"
    assert rep_pass.qa_result is not None and rep_pass.qa_result.passed is True
    assert rep_pass.qa_result.metrics["simulation_bake"]["max_displacement_m"] > 0.05
    assert "forge::step::sim_pass_01" in bpy.data.collections


def test_armature_runner_require_action_false_and_rig_static(tmp_path: Path):
    static_rig_cart = tmp_path / "static_rig_v1"
    static_rig_cart.mkdir()
    (static_rig_cart / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "static_rig_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "armature",
                "qa_profile": "rig_animation",
                "description": "Static 2-bone armature without Action",
            }
        ),
        encoding="utf-8",
    )
    (static_rig_cart / "cartridge.py").write_text(
        """from __future__ import annotations
import bpy

def build(ctx, params):
    arm_data = bpy.data.armatures.new("StaticRigData")
    arm_obj = bpy.data.objects.new("StaticRig", arm_data)
    ctx.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    b1 = arm_data.edit_bones.new("Root")
    b1.head = (0.0, 0.0, 0.0)
    b1.tail = (0.0, 0.0, 0.8)
    b2 = arm_data.edit_bones.new("Upper")
    b2.head = (0.0, 0.0, 0.8)
    b2.tail = (0.0, 0.0, 1.5)
    b2.parent = b1
    bpy.ops.object.mode_set(mode="OBJECT")
    return {"bones": 2}
""",
        encoding="utf-8",
    )

    # 1. Default rig_animation profile requires an Action -> FAIL
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner_req = ForgeRunner(forge_dir=tmp_path / "forge_rig_req", python_executable=sys.executable, max_attempts=1)
    rep_req = runner_req.run_dag(
        [StepSpec(step_id="rig_req_01", cartridge_dir=static_rig_cart)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_req.ok is False
    assert "no bound Action" in rep_req.error

    # 2. Explicit StepSpec(require_action=False) -> PASS
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner_opt = ForgeRunner(forge_dir=tmp_path / "forge_rig_opt", python_executable=sys.executable, max_attempts=1)
    rep_opt = runner_opt.run_dag(
        [StepSpec(step_id="rig_opt_01", cartridge_dir=static_rig_cart, require_action=False)],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_opt.ok is True, f"Static rig with require_action=False failed: {rep_opt.error}"
    assert rep_opt.qa_result is not None and rep_opt.qa_result.passed is True
    assert rep_opt.qa_result.metrics["total_bones"] == 2

    # 3. qa_profile="rig_static" -> PASS without Action
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner_st = ForgeRunner(forge_dir=tmp_path / "forge_rig_static", python_executable=sys.executable, max_attempts=1)
    rep_st = runner_st.run_dag(
        [StepSpec(step_id="rig_static_01", cartridge_dir=static_rig_cart, qa_profile="rig_static")],
        bpy_mod=bpy,
        emit_approval_gate=False,
    )[0]
    assert rep_st.ok is True, f"Static rig with qa_profile='rig_static' failed: {rep_st.error}"
