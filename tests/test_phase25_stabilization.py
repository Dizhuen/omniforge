"""Phase 2.5 stabilization tests covering Blocks 1, 3, 4, 5, and 6 on live bpy==5.3.1."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy

import omniforge_core
from omniforge_core.kernel.context_builder import build_stage2_codegen_context
from omniforge_core.kernel.contracts import load_cartridge_contract
from omniforge_core.kernel.runner import ForgeRunner, StepSpec
from omniforge_core.qa.checks import SpatialQAConfig, check_mesh_or_collection
from omniforge_core.qa.vlm_critic import (
    FileBackedVLMCritic,
    OpenAICompatibleVLMCritic,
    parse_vlm_verdict_json,
    write_approval_gate,
)
from omniforge_core.sandbox.wheel_sandbox import run_in_wheel_sandbox
from omniforge_core.sandbox.worker import compute_sha256, run_cartridge_in_subprocess
from omniforge_core.ui.panel_host import JSONFileCache, update_approval_gate_decision

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = REPO_ROOT / "library"


# ---------------------------------------------------------------------------
# Block 1: Lifecycle rollback, repair loop for data_table/export_bundle, strict VM mode
# ---------------------------------------------------------------------------

def test_failed_mesh_step_rolls_back_scene_cleanly(tmp_path: Path):
    """A mesh step failing QA on all 3 attempts must leave ZERO objects/collections in the scene."""
    bad_dir = tmp_path / "nan_mesh_cartridge"
    bad_dir.mkdir()
    (bad_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "nan_mesh_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "mesh",
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "cartridge.py").write_text(
        "import math, bmesh, bpy\n"
        "def build(ctx, params):\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    m = bpy.data.meshes.new('bad_nan_m')\n"
        "    bm.to_mesh(m)\n"
        "    bm.free()\n"
        "    m.vertices[0].co.x = math.nan\n"
        "    o = bpy.data.objects.new('BAD_LEAK_OBJ', m)\n"
        "    ctx.collection.objects.link(o)\n"
        "    return o\n",
        encoding="utf-8",
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Pre-existing object that must survive rollback untouched
    pm = bpy.data.meshes.new("keep_m")
    po = bpy.data.objects.new("KEEP_ME_OBJ", pm)
    bpy.context.scene.collection.objects.link(po)

    runner = ForgeRunner(forge_dir=tmp_path / ".forge", python_executable=sys.executable)
    reports = runner.run_dag(
        [StepSpec(step_id="bad_mesh_step", cartridge_dir=bad_dir)],
        bpy_mod=bpy,
    )
    assert len(reports) == 1
    assert reports[0].ok is False
    assert reports[0].attempts == 3
    assert reports[0].rolled_back_snapshot_id is not None

    # Scene must be completely clean of the failed step's objects and collection
    assert "forge::step::bad_mesh_step" not in bpy.data.collections
    assert "BAD_LEAK_OBJ" not in bpy.data.objects
    assert "KEEP_ME_OBJ" in bpy.data.objects


def test_data_table_and_export_bundle_qa_repair_loop(tmp_path: Path):
    """Both data_table and export_bundle must invoke on_repair on QA failure and pass on retry."""
    # 1. data_table cartridge that omits required key when mode='broken'
    dt_dir = tmp_path / "repairable_table"
    dt_dir.mkdir()
    (dt_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "rep_table",
                "entrypoint": "cartridge.py:build",
                "inputs": {"mode": {"type": "str", "default": "broken"}},
                "output_socket": "data_table",
            }
        ),
        encoding="utf-8",
    )
    (dt_dir / "cartridge.py").write_text(
        "def build(ctx, params):\n"
        "    if params['mode'] == 'broken':\n"
        "        return {'wrong_key': 1}\n"
        "    return {'required_ok': True, 'count': 42}\n",
        encoding="utf-8",
    )

    # 2. export_bundle cartridge that writes empty file when mode='broken'
    eb_dir = tmp_path / "repairable_bundle"
    eb_dir.mkdir()
    (eb_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "rep_bundle",
                "entrypoint": "cartridge.py:build",
                "inputs": {"mode": {"type": "str", "default": "broken"}},
                "output_socket": "export_bundle",
            }
        ),
        encoding="utf-8",
    )
    (eb_dir / "cartridge.py").write_text(
        "def build(ctx, params):\n"
        "    out = ctx.export_dir / 'artifact.txt'\n"
        "    if params['mode'] == 'broken':\n"
        "        out.write_text('', encoding='utf-8')\n"
        "    else:\n"
        "        out.write_text('valid-export-content', encoding='utf-8')\n"
        "    return str(out)\n",
        encoding="utf-8",
    )

    repaired_steps: list[str] = []

    def on_repair(step: StepSpec, attempt: int, error_text: str):
        repaired_steps.append(f"{step.step_id}:a{attempt}:{error_text}")
        return {"mode": "fixed"}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(forge_dir=tmp_path / ".forge", python_executable=sys.executable)
    reports = runner.run_dag(
        [
            StepSpec(
                step_id="step_dt",
                cartridge_dir=dt_dir,
                params={"mode": "broken"},
                required_table_keys=("required_ok",),
            ),
            StepSpec(
                step_id="step_eb",
                cartridge_dir=eb_dir,
                params={"mode": "broken"},
                depends_on=("step_dt",),
            ),
        ],
        bpy_mod=bpy,
        on_repair=on_repair,
    )
    assert len(reports) == 2
    assert reports[0].ok is True and reports[0].attempts == 2
    assert reports[1].ok is True and reports[1].attempts == 2
    assert len(repaired_steps) == 2


def test_runner_vm_strict_mode_defers_gpu_host_step(tmp_path: Path):
    """When vm_strict_mode=True, steps classified as gpu_host are deferred instead of run locally."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(
        forge_dir=tmp_path / ".forge",
        python_executable=sys.executable,
        vm_strict_mode=True,
    )
    reports = runner.run_dag(
        [
            StepSpec(
                step_id="heavy_gpu_step",
                cartridge_dir=LIB_DIR / "modular_building_v1",
                params={"floors": 4, "width_m": 10.0},
                estimated_scene_mib=450.0,
            )
        ],
        bpy_mod=bpy,
    )
    assert len(reports) == 1
    assert reports[0].ok is False
    assert reports[0].deferred_to_gpu_host is True
    assert reports[0].attempts == 0
    assert "forge::step::heavy_gpu_step" not in bpy.data.collections


# ---------------------------------------------------------------------------
# Block 3: Spatial QA (overlap/clipping, grounding, materials)
# ---------------------------------------------------------------------------

def _make_box_obj(col, name: str, center: tuple[float, float, float], size: tuple[float, float, float], with_mat: bool = True, is_ground: bool = False):
    from mathutils import Matrix

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    m = bpy.data.meshes.new(f"{name}_m")
    bm.to_mesh(m)
    bm.free()
    o = bpy.data.objects.new(name, m)
    o.location = center
    o["forge_role"] = "render_primary"
    if is_ground:
        o["forge_ground"] = True
    if with_mat:
        mat = bpy.data.materials.new(f"{name}_mat")
        m.materials.append(mat)
    col.objects.link(o)
    return o


def test_spatial_qa_overlap_grounding_and_materials():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("forge::step::spatial_qa")
    bpy.context.scene.collection.children.link(col)

    _make_box_obj(col, "ground", (0.0, 0.0, -0.2), (30.0, 30.0, 0.4), with_mat=True, is_ground=True)
    a = _make_box_obj(col, "bldg_a", (0.0, 0.0, 1.0), (4.0, 4.0, 2.0), with_mat=True)
    b = _make_box_obj(col, "bldg_b", (2.0, 0.0, 1.0), (4.0, 4.0, 2.0), with_mat=True)
    bpy.context.view_layer.update()

    # 1. Overlap FAIL
    res_clip = check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_overlap=True))
    assert res_clip.passed is False
    assert any("clipping" in e and "bldg_a" in e and "bldg_b" in e for e in res_clip.errors)
    assert any(d["code"] == "clipping" for d in res_clip.metrics["defects"])

    # Move bldg_b clear -> Overlap PASS
    b.location.x = 6.0
    bpy.context.view_layer.update()
    assert check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_overlap=True)).passed is True

    # 2. Grounding FAIL (floating and sunken) + PASS
    b.location.z = 3.5  # min_z = 2.5 -> floating
    bpy.context.view_layer.update()
    res_float = check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_grounding=True, ground_z=0.0))
    assert res_float.passed is False
    assert any("floating" in e for e in res_float.errors)

    b.location.z = 0.0  # min_z = -1.0 -> sunken
    bpy.context.view_layer.update()
    res_sunk = check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_grounding=True, ground_z=0.0))
    assert res_sunk.passed is False
    assert any("sunken" in e for e in res_sunk.errors)

    b.location.z = 1.0  # min_z = 0.0 -> grounded
    bpy.context.view_layer.update()
    assert check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_grounding=True, ground_z=0.0)).passed is True

    # 3. Materials FAIL + PASS
    nomat = _make_box_obj(col, "bare_prop", (-8.0, 0.0, 0.5), (1.0, 1.0, 1.0), with_mat=False)
    bpy.context.view_layer.update()
    res_mat = check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_materials=True))
    assert res_mat.passed is False
    assert any("missing_material" in e and "bare_prop" in e for e in res_mat.errors)

    nomat.data.materials.append(bpy.data.materials.new("fixed_mat"))
    assert check_mesh_or_collection(col, spatial_qa=SpatialQAConfig(check_materials=True)).passed is True


# ---------------------------------------------------------------------------
# Block 4: VLM parser, OpenAICompatibleVLMCritic payload, FileBackedVLMCritic
# ---------------------------------------------------------------------------

def test_vlm_critic_parser_and_adapters(tmp_path: Path):
    # Valid PASS
    v_pass = parse_vlm_verdict_json(
        json.dumps({"passed": True, "severity": "ok", "summary": "Clean geometry.", "issues": []})
    )
    assert v_pass.passed is True and v_pass.severity == "ok"

    # Valid FAIL with issues
    v_fail = parse_vlm_verdict_json(
        json.dumps(
            {
                "passed": False,
                "severity": "critical",
                "summary": "Roof floating above walls.",
                "issues": [
                    {
                        "category": "floating",
                        "severity": "critical",
                        "description": "Gap of 0.5m under roof",
                        "suggested_fix": "Lower roof z by 0.5m",
                    }
                ],
            }
        )
    )
    assert v_fail.passed is False and len(v_fail.issues) == 1
    assert v_fail.issues[0].category == "floating"

    # JSON inside markdown ```json code fence
    fenced = '```json\n{"passed": true, "severity": "warning", "summary": "Minor shadow issue", "issues": []}\n```'
    v_fence = parse_vlm_verdict_json(fenced)
    assert v_fence.passed is True and v_fence.severity == "warning"

    # Malformed JSON -> fail-closed
    v_broken = parse_vlm_verdict_json("{not valid json")
    assert v_broken.passed is False and v_broken.severity == "critical"
    assert v_broken.issues[0].category == "vlm_parse_error"

    # Schema violation -> fail-closed
    v_schema = parse_vlm_verdict_json(json.dumps({"passed": "yes", "severity": "ok", "summary": "x"}))
    assert v_schema.passed is False and v_schema.severity == "critical"
    assert v_schema.issues[0].category == "vlm_schema_error"

    # FileBackedVLMCritic
    vfile = tmp_path / "step_x.json"
    vfile.write_text(json.dumps({"passed": True, "severity": "ok", "summary": "Approved by orchestrator", "issues": []}), encoding="utf-8")
    fb = FileBackedVLMCritic(tmp_path)
    res_fb = fb("step_x", [], "test")
    assert res_fb.passed is True

    # OpenAICompatibleVLMCritic request payload (base64 PNG encoding)
    dummy_png = tmp_path / "view.png"
    dummy_png.write_bytes(b"\x89PNG\r\n\x1a\nPAYLOAD")
    client = OpenAICompatibleVLMCritic(api_url="https://example.invalid/v1/chat/completions", api_key="k", model="vlm-test")
    req_payload = client.build_request_payload("step_x", [dummy_png], "Check layout")
    assert req_payload["model"] == "vlm-test"
    img_url = req_payload["messages"][0]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# Block 5: UI JSON cache & Approval Gate / Snapshot operators
# ---------------------------------------------------------------------------

def test_ui_json_cache_and_operators(tmp_path: Path):
    forge_dir = tmp_path / ".forge"
    gate_path = write_approval_gate(
        forge_dir,
        stage_name="ui_test_stage",
        step_summaries=[{"step_id": "s1", "ok": True, "attempts": 1}],
    )

    cache = JSONFileCache(stat_interval_sec=0.0)
    d1 = cache.get(gate_path)
    assert d1 is not None and d1["status"] == "READY_FOR_APPROVAL"
    assert cache.read_count == 1

    # Repeated read without mtime/size change must NOT re-read file
    d2 = cache.get(gate_path)
    assert d2 == d1
    assert cache.read_count == 1

    # Mutate file -> mtime/size change triggers fresh read
    update_approval_gate_decision(forge_dir, "approved")
    d3 = cache.get(gate_path)
    assert d3 is not None and d3["status"] == "approved"
    assert "decided_at" in d3
    assert cache.read_count == 2

    # Live Blender operator execution
    bpy.ops.wm.read_factory_settings(use_empty=True)
    omniforge_core.register()
    prev_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert bpy.ops.omniforge.approve_gate() == {"FINISHED"}
        assert json.loads(gate_path.read_text(encoding="utf-8"))["status"] == "approved"

        assert bpy.ops.omniforge.reject_gate() == {"FINISHED"}
        assert json.loads(gate_path.read_text(encoding="utf-8"))["status"] == "rejected"

        assert bpy.ops.omniforge.create_snapshot() == {"FINISHED"}
        assert bpy.ops.omniforge.purge_orphans() == {"FINISHED"}
        assert bpy.ops.omniforge.rollback_snapshot() == {"FINISHED"}
    finally:
        os.chdir(prev_cwd)
        omniforge_core.unregister()


# ---------------------------------------------------------------------------
# Block 6: RSS watchdog kill, bwrap --unshare-net, context_builder JSON safety, wheel_sandbox SHA-256
# ---------------------------------------------------------------------------

def test_worker_rss_watchdog_kills_memory_hog(tmp_path: Path):
    hog_dir = tmp_path / "mem_hog"
    hog_dir.mkdir()
    (hog_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "mem_hog_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "data_table",
            }
        ),
        encoding="utf-8",
    )
    (hog_dir / "cartridge.py").write_text(
        "import time\n"
        "def build(ctx, params):\n"
        "    # Allocate ~150 MiB of touched pages so VmRSS exceeds 65 MiB\n"
        "    buf = bytearray(150 * 1024 * 1024)\n"
        "    for i in range(0, len(buf), 4096):\n"
        "        buf[i] = 1\n"
        "    time.sleep(2.0)\n"
        "    return {'size': len(buf)}\n",
        encoding="utf-8",
    )

    res = run_cartridge_in_subprocess(
        step_id="hog_1",
        cartridge_dir=hog_dir,
        params={},
        forge_dir=tmp_path / ".forge",
        python_executable=sys.executable,
        timeout_sec=15.0,
        max_rss_mib=65.0,
        poll_interval_sec=0.01,
    )
    assert res.ok is False
    assert "MEMORY_LIMIT_EXCEEDED" in res.killed_reason


def test_worker_bwrap_unshare_net_live(tmp_path: Path):
    res = run_cartridge_in_subprocess(
        step_id="bwrap_bom",
        cartridge_dir=LIB_DIR / "bom_manifest_v1",
        params={"floors": 3, "width_m": 8.0, "district_name": "bwrap_zone"},
        forge_dir=tmp_path / ".forge",
        python_executable=sys.executable,
        use_bwrap=True,
    )
    assert res.ok is True, res.traceback_text
    assert res.data_table_path is not None and res.data_table_path.is_file()


def test_context_builder_preserves_valid_json_under_tight_budget():
    contract = load_cartridge_contract(LIB_DIR / "modular_building_v1")
    ctx_text = build_stage2_codegen_context(
        contract,
        scene_context={"objects": [f"obj_{i}" for i in range(300)]},
        repair_traceback="Traceback:\n" + ("X" * 3500),
        vlm_feedback="Defect:\n" + ("Y" * 1800),
        extra_snippets="Snippet:\n" + ("Z" * 2000),
        max_tokens=220,
    )
    # Extract the JSON block right after "## Tier 0 Contract" and verify it parses cleanly
    marker = "## Tier 0 Contract\n"
    assert marker in ctx_text
    after = ctx_text.split(marker, 1)[1]
    json_block = after.split("\n\n## ", 1)[0].strip()
    parsed = json.loads(json_block)
    assert parsed["id"] == "modular_building_v1"
    assert parsed["output_socket"] == "collection"


def test_wheel_sandbox_sha256_fail_closed(tmp_path: Path):
    script = tmp_path / "hash_script.py"
    script.write_text("import json; print(json.dumps({'ok': True}))\n", encoding="utf-8")
    good_sha = compute_sha256(script)

    res_ok = run_in_wheel_sandbox(
        script,
        forge_dir=tmp_path / ".forge",
        venv_python=sys.executable,
        expected_sha256=good_sha,
    )
    assert res_ok.ok is True

    # Tamper script -> fail-closed SHA256_MISMATCH
    script.write_text("import json; print(json.dumps({'ok': False}))\n", encoding="utf-8")
    res_bad = run_in_wheel_sandbox(
        script,
        forge_dir=tmp_path / ".forge",
        venv_python=sys.executable,
        expected_sha256=good_sha,
    )
    assert res_bad.ok is False
    assert "SHA256_MISMATCH" in res_bad.stderr
