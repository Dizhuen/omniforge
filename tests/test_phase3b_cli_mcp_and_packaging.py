"""Live Phase 3B tests: CLI facade, stdlib MCP server, GPU offload, platform limits, GUI panel, and extension packaging."""

from __future__ import annotations

import ctypes
import json
import os
import inspect
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import bpy
import pytest

from omniforge_core.kernel.playbooks import STAGE_ORDER
from omniforge_core.kernel.runner import ForgeRunner, StepSpec, execute_deferred_gpu_jobs
from omniforge_core.packaging import validate_blender_manifest
from omniforge_core.qa.vlm_critic import compute_images_sha256
from omniforge_core.sandbox.job_manifest import read_job_manifest
from omniforge_core.sandbox import platform_limits
from omniforge_core.sandbox.platform_limits import (
    IO_COUNTERS,
    JOBOBJECT_BASIC_LIMIT_INFORMATION,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
    WindowsJobObject,
    _configure_kernel32_api,
    _configure_psapi_api,
    get_platform_limits_backend,
    read_proc_rss_mib,
)
from omniforge_core.ui import panel_host

REPO_ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = REPO_ROOT / "library"


def _run_cli(*args: str, cwd: Path | None = None) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, "-m", "omniforge_core.cli", *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.stdout.strip(), f"CLI produced empty stdout (rc={proc.returncode}, stderr={proc.stderr})"
    return proc.returncode, json.loads(proc.stdout)


def test_cli_init_context_run_stage_status_and_approve(tmp_path: Path):
    ws = tmp_path / "cli_ws"
    ws.mkdir()

    # 1. init
    rc, init_res = _run_cli(
        "init",
        "--workspace",
        str(ws),
        "--task",
        "Сделай модульную городскую улицу с фасадами зданий и фонарями",
    )
    assert rc == 0
    assert init_res["ok"] is True
    assert init_res["playbook_id"] == "environment_modular"
    assert init_res["current_stage"] == "PLAN_BUDGET"
    assert (ws / ".forge" / "session.json").is_file()
    assert (ws / ".forge" / "stage_gate_state.json").is_file()

    # 2. context (calls build_stage1_routing_context & build_stage2_codegen_context)
    rc, ctx_res = _run_cli(
        "context",
        "--workspace",
        str(ws),
        "--stage",
        "PLAN_BUDGET",
        "--cartridge",
        "bom_manifest_v1",
    )
    assert rc == 0
    assert ctx_res["ok"] is True
    assert ctx_res["playbook_id"] == "environment_modular"
    assert "bom_manifest_v1" in ctx_res["stage1_routing_context"]
    assert ctx_res["stage2_codegen_context"] is not None
    assert "PLAN_BUDGET" in ctx_res["stage2_codegen_context"]
    assert "environment_modular" in ctx_res["stage2_codegen_context"]

    # 3. run-stage PLAN_BUDGET (PASS)
    plan_steps = tmp_path / "plan_steps.json"
    plan_steps.write_text(
        json.dumps(
            [
                {
                    "step_id": "plan_01",
                    "cartridge_dir": str(LIBRARY_DIR / "bom_manifest_v1"),
                    "params": {
                        "floors": 4,
                        "width_m": 12.0,
                        "district_name": "cli_test_street",
                    },
                    "required_table_keys": ["district_name", "footprint_m2"],
                }
            ]
        ),
        encoding="utf-8",
    )
    rc, run_res = _run_cli(
        "run-stage",
        "--workspace",
        str(ws),
        "--stage",
        "PLAN_BUDGET",
        "--steps-json",
        str(plan_steps),
    )
    assert rc == 0
    assert run_res["ok"] is True
    assert run_res["stage_statuses"]["PLAN_BUDGET"] == "PASSED"
    assert run_res["current_stage"] == "BLOCKOUT"

    # 4. run-stage tool-gating block (mesh/collection cartridge forbidden on PLAN_BUDGET)
    bad_steps = tmp_path / "bad_plan_steps.json"
    bad_steps.write_text(
        json.dumps(
            [
                {
                    "step_id": "illegal_mesh",
                    "cartridge_dir": str(LIBRARY_DIR / "street_lamp_v1"),
                    "params": {},
                }
            ]
        ),
        encoding="utf-8",
    )
    rc, bad_res = _run_cli(
        "run-stage",
        "--workspace",
        str(ws),
        "--stage",
        "PLAN_BUDGET",
        "--steps-json",
        str(bad_steps),
    )
    assert rc == 1
    assert bad_res["ok"] is False
    assert bad_res["violation"] is True
    assert bad_res["reason"].startswith("forbidden_socket:")

    # 5. approve + status
    gate_path = ws / ".forge" / "approval_gate.json"
    gate_path.write_text(
        json.dumps({"stage_name": "POLISH_EXPORT", "status": "PENDING"}),
        encoding="utf-8",
    )
    rc, app_res = _run_cli(
        "approve",
        "--workspace",
        str(ws),
        "--decision",
        "approved",
        "--note",
        "CLI verification approved",
    )
    assert rc == 0
    assert app_res["ok"] is True
    assert app_res["approval_gate"]["status"] == "approved"
    assert app_res["approval_gate"]["note"] == "CLI verification approved"

    rc, st_res = _run_cli("status", "--workspace", str(ws))
    assert rc == 0
    assert st_res["ok"] is True
    assert st_res["stage_gate_state"]["stage_statuses"]["PLAN_BUDGET"] == "PASSED"
    assert st_res["approval_gate"]["status"] == "approved"


def test_mcp_server_stdio_end_to_end_and_vlm_sha256_binding(tmp_path: Path):
    ws = tmp_path / "mcp_ws"
    ws.mkdir()

    # Prepare a real PNG file to compute a valid image_sha256 for VLM binding test
    sample_img = tmp_path / "inspect_view.png"
    sample_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    current_sha = compute_images_sha256([sample_img])
    stale_sha = "0" * 64

    proc = subprocess.Popen(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_rpc(payload: dict) -> dict | None:
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        if "id" not in payload or payload.get("method") == "notifications/initialized":
            return None
        line = proc.stdout.readline()
        assert line, f"MCP server closed stdout unexpectedly (stderr={proc.stderr.read() if proc.stderr else ''})"
        return json.loads(line)

    try:
        # 1. initialize -> notifications/initialized -> ping
        r_init = send_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init is not None
        assert r_init["result"]["protocolVersion"] == "2024-11-05"
        assert r_init["result"]["serverInfo"]["name"] == "omniforge-mcp"

        send_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

        r_ping = send_rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert r_ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

        # 2. tools/list
        r_tools = send_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert r_tools is not None
        tool_names = {t["name"] for t in r_tools["result"]["tools"]}
        expected_tools = {
            "omniforge_select_playbook",
            "omniforge_get_context",
            "omniforge_run_stage",
            "omniforge_submit_vlm_verdict",
            "omniforge_status",
            "omniforge_approve_gate",
        }
        assert expected_tools.issubset(tool_names)

        # 3. omniforge_select_playbook
        r_pb = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_select_playbook",
                    "arguments": {
                        "workspace": str(ws),
                        "task": "Build a modular city street with lamps and buildings",
                    },
                },
            }
        )
        assert r_pb is not None and r_pb["result"]["isError"] is False
        pb_data = json.loads(r_pb["result"]["content"][0]["text"])
        assert pb_data["playbook_id"] == "environment_modular"

        # 4. omniforge_get_context
        r_ctx = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_get_context",
                    "arguments": {
                        "workspace": str(ws),
                        "stage": "BLOCKOUT",
                        "cartridge": "street_lamp_v1",
                    },
                },
            }
        )
        assert r_ctx is not None and r_ctx["result"]["isError"] is False
        ctx_data = json.loads(r_ctx["result"]["content"][0]["text"])
        assert "street_lamp_v1" in ctx_data["stage1_routing_context"]
        assert "BLOCKOUT" in ctx_data["stage2_codegen_context"]

        # 5. omniforge_run_stage on PLAN_BUDGET (PASS)
        r_plan = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_run_stage",
                    "arguments": {
                        "workspace": str(ws),
                        "stage": "PLAN_BUDGET",
                        "steps": [
                            {
                                "step_id": "mcp_plan_01",
                                "cartridge_dir": "bom_manifest_v1",
                                "params": {"floors": 3, "width_m": 10.0, "district_name": "mcp_street"},
                            }
                        ],
                    },
                },
            }
        )
        assert r_plan is not None and r_plan["result"]["isError"] is False
        plan_data = json.loads(r_plan["result"]["content"][0]["text"])
        assert plan_data["ok"] is True
        assert plan_data["stage_statuses"]["PLAN_BUDGET"] == "PASSED"

        # 6. omniforge_run_stage tool-gating violation (mesh/collection on PLAN_BUDGET)
        r_block = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_run_stage",
                    "arguments": {
                        "workspace": str(ws),
                        "stage": "PLAN_BUDGET",
                        "steps": [
                            {
                                "step_id": "illegal_lamp",
                                "cartridge_dir": "street_lamp_v1",
                                "params": {},
                            }
                        ],
                    },
                },
            }
        )
        assert r_block is not None and r_block["result"]["isError"] is True
        block_data = json.loads(r_block["result"]["content"][0]["text"])
        assert block_data["violation"] is True
        assert block_data["reason"].startswith("forbidden_socket:")

        # 7. omniforge_submit_vlm_verdict: stale sha256 MUST fail, current sha256 MUST pass
        (ws / ".forge" / "vlm_state.json").write_text(
            json.dumps({"stage": "LOOKDEV_LIGHTING", "image_sha256": current_sha}),
            encoding="utf-8",
        )
        verdict_obj = {
            "passed": True,
            "severity": "ok",
            "summary": "Clean lookdev silhouette and lighting",
            "issues": [],
            "suggested_param_patch": {},
        }
        r_stale = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_submit_vlm_verdict",
                    "arguments": {
                        "workspace": str(ws),
                        "step_id": "stage_LOOKDEV_LIGHTING",
                        "verdict": verdict_obj,
                        "image_sha256": stale_sha,
                    },
                },
            }
        )
        assert r_stale is not None and r_stale["result"]["isError"] is True
        stale_data = json.loads(r_stale["result"]["content"][0]["text"])
        assert stale_data["ok"] is False
        assert "Stale" in stale_data["error"] or "mismatch" in stale_data["error"]

        r_valid = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_submit_vlm_verdict",
                    "arguments": {
                        "workspace": str(ws),
                        "step_id": "stage_LOOKDEV_LIGHTING",
                        "verdict": verdict_obj,
                        "image_sha256": current_sha,
                    },
                },
            }
        )
        assert r_valid is not None and r_valid["result"]["isError"] is False
        valid_data = json.loads(r_valid["result"]["content"][0]["text"])
        assert valid_data["ok"] is True
        assert valid_data["image_sha256"] == current_sha
        assert Path(valid_data["verdict_path"]).is_file()

        # 8. omniforge_status + omniforge_approve_gate
        (ws / ".forge" / "approval_gate.json").write_text(
            json.dumps({"stage_name": "POLISH_EXPORT", "status": "PENDING"}),
            encoding="utf-8",
        )
        r_app = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_approve_gate",
                    "arguments": {"workspace": str(ws), "decision": "approved", "note": "MCP LGTM"},
                },
            }
        )
        assert r_app is not None and r_app["result"]["isError"] is False
        app_data = json.loads(r_app["result"]["content"][0]["text"])
        assert app_data["approval_gate"]["status"] == "approved"

        r_st = send_rpc(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "omniforge_status", "arguments": {"workspace": str(ws)}},
            }
        )
        assert r_st is not None and r_st["result"]["isError"] is False
        st_data = json.loads(r_st["result"]["content"][0]["text"])
        assert st_data["stage_gate_state"]["stage_statuses"]["PLAN_BUDGET"] == "PASSED"
        assert st_data["approval_gate"]["status"] == "approved"
    finally:
        proc.stdin.close()
        proc.wait(timeout=15)
    assert proc.returncode == 0


def test_deferred_gpu_offload_and_execute_deferred(tmp_path: Path):
    ws = tmp_path / "gpu_offload_ws"
    forge_dir = ws / ".forge"
    forge_dir.mkdir(parents=True)

    # Create a real gpu_heavy cartridge producing a valid Blender mesh
    cart_dir = tmp_path / "gpu_crate_v1"
    cart_dir.mkdir()
    (cart_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "gpu_crate_v1",
                "entrypoint": "cartridge.py:build",
                "inputs": {
                    "size": {"type": "float", "min": 0.1, "max": 10.0, "default": 1.0}
                },
                "output_socket": "mesh",
                "compute_class": "gpu_heavy",
                "description": "GPU-heavy procedural crate mesh",
            }
        ),
        encoding="utf-8",
    )
    (cart_dir / "cartridge.py").write_text(
        """from __future__ import annotations
import bmesh
import bpy

def build(ctx, params):
    size = float(params.get("size", 1.0))
    mesh = bpy.data.meshes.new("GPUCrateMesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, size * 0.5), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("GPUCrate", mesh)
    ctx.collection.objects.link(obj)
    return {"poly_count": len(mesh.polygons)}
""",
        encoding="utf-8",
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    runner = ForgeRunner(forge_dir=forge_dir, python_executable=sys.executable, vm_strict_mode=True)
    step = StepSpec(
        step_id="gpu_crate_step",
        cartridge_dir=cart_dir,
        params={"size": 1.2},
        seed=7,
    )
    reports = runner.run_dag([step], bpy_mod=bpy)
    assert len(reports) == 1
    assert reports[0].deferred_to_gpu_host is True
    assert reports[0].ok is False

    manifest = read_job_manifest(forge_dir)
    assert manifest is not None
    assert len(manifest["jobs"]) == 1
    job0 = manifest["jobs"][0]
    assert job0["status"] == "deferred_to_gpu_host"
    assert job0["target_host"] == "gpu_host"
    assert Path(job0["cartridge_path"]).is_dir()
    assert job0["input_blend"] and Path(job0["input_blend"]).is_file()

    # Execute deferred GPU jobs via real CLI subprocess and verify .blend persistence on disk
    rc, cli_exec = _run_cli("execute-deferred", "--workspace", str(ws), "--device", "AUTO")
    assert rc == 0
    assert cli_exec["ok"] is True
    assert cli_exec["executed_count"] == 1
    assert cli_exec["device_info"]["device"] in ("CPU", "GPU")
    assert cli_exec["output_blend"] and Path(cli_exec["output_blend"]).is_file()

    # session.json['active_blend'] and job_manifest.json['output_blend'] must point to persisted .blend
    session_data = json.loads((forge_dir / "session.json").read_text(encoding="utf-8"))
    active_blend = Path(session_data["active_blend"])
    assert active_blend.is_file()
    assert str(active_blend) == cli_exec["output_blend"]

    updated_manifest = read_job_manifest(forge_dir)
    assert updated_manifest is not None
    assert updated_manifest["output_blend"] == str(active_blend)
    assert updated_manifest["jobs"][0]["status"] == "completed"
    assert updated_manifest["jobs"][0]["output_blend"] == str(active_blend)
    assert updated_manifest["jobs"][0]["executed_device"] == cli_exec["device_info"]["device"]

    # Open session.json['active_blend'] in a completely clean bpy session and verify merged geometry
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert "forge::step::gpu_crate_step" not in bpy.data.collections
    bpy.ops.wm.open_mainfile(filepath=str(active_blend))
    assert "forge::step::gpu_crate_step" in bpy.data.collections
    col = bpy.data.collections["forge::step::gpu_crate_step"]
    mesh_objs = [o for o in col.objects if o.type == "MESH"]
    assert len(mesh_objs) == 1
    assert mesh_objs[0].name == "GPUCrate"
    assert len(mesh_objs[0].data.polygons) == 6

    # Re-running execute-deferred (and Python API directly) should now report 0 pending jobs
    rc, cli_def2 = _run_cli("execute-deferred", "--workspace", str(ws))
    assert rc == 0
    assert cli_def2["ok"] is True
    assert cli_def2["executed_count"] == 0
    py_def = execute_deferred_gpu_jobs(ws, device_preference="AUTO", bpy_mod=bpy, python_executable=sys.executable)
    assert py_def["ok"] is True
    assert py_def["executed_count"] == 0


def test_platform_limits_linux_and_windows_job_object_structures():
    assert get_platform_limits_backend("linux") == "linux_proc_pgid"
    assert get_platform_limits_backend("win32") == "windows_job_object"
    assert get_platform_limits_backend("darwin") == "posix_basic"

    # Verify ctypes Win32 struct layouts are well-formed
    assert ctypes.sizeof(IO_COUNTERS) == 48
    assert ctypes.sizeof(JOBOBJECT_BASIC_LIMIT_INFORMATION) > 0
    assert ctypes.sizeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION) >= (
        ctypes.sizeof(JOBOBJECT_BASIC_LIMIT_INFORMATION) + ctypes.sizeof(IO_COUNTERS) + 4 * ctypes.sizeof(ctypes.c_size_t)
    )
    assert ctypes.sizeof(PROCESS_MEMORY_COUNTERS) > 0

    if sys.platform != "win32":
        with pytest.raises(RuntimeError, match="only supported on Windows"):
            WindowsJobObject(max_memory_bytes=64 * 1024 * 1024)

    if sys.platform.startswith("linux"):
        rss = read_proc_rss_mib(os.getpid())
        assert rss > 0.0

    # Cross-platform check: verify _configure_kernel32_api sets 64-bit-safe HANDLE restype and non-None argtypes
    class _StubFunc:
        def __init__(self) -> None:
            self.argtypes = None
            self.restype = None

    class _StubDll:
        def __init__(self) -> None:
            self._funcs: dict[str, _StubFunc] = {}

        def __getattr__(self, name: str) -> _StubFunc:
            fn = self._funcs.get(name)
            if fn is None:
                fn = _StubFunc()
                self._funcs[name] = fn
            return fn

    stub_k32 = _StubDll()
    _configure_kernel32_api(stub_k32)
    expected_k32_funcs = (
        "CreateJobObjectW",
        "SetInformationJobObject",
        "AssignProcessToJobObject",
        "QueryInformationJobObject",
        "OpenProcess",
        "TerminateJobObject",
        "CloseHandle",
    )
    for fname in expected_k32_funcs:
        fn = stub_k32._funcs[fname]
        assert fn.argtypes is not None and len(fn.argtypes) >= 1, f"{fname}.argtypes missing"
        assert fn.restype is not None, f"{fname}.restype missing"

    # Handle-returning Win32 APIs MUST return pointer-sized HANDLE (c_void_p, 8 bytes on 64-bit, never c_int)
    for handle_fn in ("CreateJobObjectW", "OpenProcess"):
        rtype = stub_k32._funcs[handle_fn].restype
        assert rtype is ctypes.c_void_p
        assert ctypes.sizeof(rtype) == ctypes.sizeof(ctypes.c_void_p)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            assert ctypes.sizeof(rtype) == 8 and ctypes.sizeof(rtype) != ctypes.sizeof(ctypes.c_int)

    stub_psapi = _StubDll()
    _configure_psapi_api(stub_psapi)
    assert stub_psapi._funcs["GetProcessMemoryInfo"].argtypes is not None
    assert stub_psapi._funcs["GetProcessMemoryInfo"].restype is ctypes.c_int

    # Verify source uses WinDLL("kernel32", use_last_error=True) rather than ctypes.windll.kernel32
    pl_source = inspect.getsource(platform_limits)
    assert 'WinDLL("kernel32", use_last_error=True)' in pl_source
    assert "ctypes.windll.kernel32" not in pl_source


class _RecordingLayout:
    def __init__(self, events: list[tuple[str, str]]):
        self._events = events

    def column(self, align: bool = False):
        return _RecordingLayout(self._events)

    def box(self):
        return _RecordingLayout(self._events)

    def row(self, align: bool = False):
        return _RecordingLayout(self._events)

    def label(self, text: str = "", icon: str = ""):
        self._events.append(("label", text))

    def prop(self, data, prop_name: str, text: str = ""):
        self._events.append(("prop", f"{prop_name}:{text}"))

    def operator(self, op_id: str, icon: str = ""):
        self._events.append(("operator", op_id))


def test_panel_host_register_playbook_enum_inspect_and_cached_draw(tmp_path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Add a simple mesh so inspect_scene has geometry to frame
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    blend_file = tmp_path / "gui_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_file))

    fdir = tmp_path / ".forge"
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "stage_gate_state.json").write_text(
        json.dumps(
            {
                "playbook_id": "environment_modular",
                "current_stage": "BLOCKOUT",
                "stage_statuses": {
                    "PLAN_BUDGET": "PASSED",
                    "BLOCKOUT": "PENDING",
                    "ASSEMBLY_DETAILING": "PENDING",
                    "LOOKDEV_LIGHTING": "PENDING",
                    "POLISH_EXPORT": "PENDING",
                },
            }
        ),
        encoding="utf-8",
    )
    (fdir / "approval_gate.json").write_text(
        json.dumps({"stage_name": "POLISH_EXPORT", "status": "PENDING"}),
        encoding="utf-8",
    )

    panel_host.register()
    try:
        assert hasattr(bpy.types.Scene, "omniforge_playbook_id")
        bpy.context.scene.omniforge_playbook_id = "hero_prop"
        assert bpy.context.scene.omniforge_playbook_id == "hero_prop"

        # Execute OMNIFORGE_OT_apply_playbook live in bpy 5.3.1 -> writes .forge/session.json & clears cache
        apply_res = bpy.ops.omniforge.apply_playbook()
        assert apply_res == {"FINISHED"}
        sess_path = fdir / "session.json"
        assert sess_path.is_file()
        sess_payload = json.loads(sess_path.read_text(encoding="utf-8"))
        assert sess_payload["playbook_id"] == "hero_prop"
        assert sess_payload["playbook_name"]

        # Execute OMNIFORGE_OT_inspect_scene live in bpy 5.3.1
        res = bpy.ops.omniforge.inspect_scene()
        assert res == {"FINISHED"}
        inspect_dir = fdir / "exports" / "gui_inspect"
        pngs = list(inspect_dir.glob("*.png"))
        assert len(pngs) >= 1

        # Verify draw_omniforge_panel renders 5 stages + playbook + inspect button & caches JSON reads
        panel_host._UI_JSON_CACHE.invalidate()
        before_reads = panel_host._UI_JSON_CACHE.read_count

        events1: list[tuple[str, str]] = []
        panel_host.draw_omniforge_panel(_RecordingLayout(events1), bpy.context, forge_dir=fdir)
        after_first = panel_host._UI_JSON_CACHE.read_count
        assert after_first > before_reads

        events2: list[tuple[str, str]] = []
        panel_host.draw_omniforge_panel(_RecordingLayout(events2), bpy.context, forge_dir=fdir)
        after_second = panel_host._UI_JSON_CACHE.read_count
        assert after_second == after_first, "draw_omniforge_panel must use mtime-cached JSON reads"

        labels = [val for kind, val in events1 if kind == "label"]
        ops = [val for kind, val in events1 if kind == "operator"]
        props = [val for kind, val in events1 if kind == "prop"]
        assert any("omniforge_playbook_id" in p for p in props)
        assert "omniforge.apply_playbook" in ops
        assert "omniforge.inspect_scene" in ops
        for st_name in STAGE_ORDER:
            assert any(st_name in lbl for lbl in labels), f"Missing stage {st_name} in panel labels"
    finally:
        panel_host.unregister()

    assert not hasattr(bpy.types.Scene, "omniforge_playbook_id")


def test_packaging_build_extension_zip_and_manifest_validation(tmp_path: Path):
    out_zip = tmp_path / "omniforge_extension.zip"
    rc, res = _run_cli("build-extension", "--out", str(out_zip))
    assert rc == 0
    assert res["ok"] is True
    assert res["import_verified"] is True
    assert out_zip.is_file()
    assert res["size_bytes"] > 0

    import tomllib
    import omniforge_core

    assert omniforge_core.__version__ == "1.0.0"
    assert omniforge_core.bl_info["version"] == (1, 0, 0)
    manifest_disk = tomllib.loads((REPO_ROOT / "omniforge_core" / "blender_manifest.toml").read_text(encoding="utf-8"))
    pyproject_disk = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert manifest_disk["version"] == "1.0.0"
    assert pyproject_disk["project"]["version"] == "1.0.0"
    assert res["manifest"]["version"] == "1.0.0"

    with zipfile.ZipFile(out_zip, "r") as zf:
        names_list = zf.namelist()
        names = set(names_list)
        manifest_entries = [n for n in names_list if Path(n).name == "blender_manifest.toml"]
        assert manifest_entries == ["blender_manifest.toml"], f"Duplicate/misplaced manifest: {manifest_entries}"
        assert "omniforge_core/blender_manifest.toml" not in names
        assert "__init__.py" in names
        assert any(n.startswith("omniforge_core/") for n in names)
        assert any(n.startswith("playbooks/") for n in names)
        assert any(n.startswith("library/") for n in names)
        zip_manifest = tomllib.loads(zf.read("blender_manifest.toml").decode("utf-8"))
        assert zip_manifest["version"] == "1.0.0"
        for n in names:
            parts = Path(n).parts
            assert "__pycache__" not in parts
            assert "tests" not in parts
            assert ".git" not in parts
            assert ".forge" not in parts
            assert not n.endswith(".pyc")

    # Manifest validation must reject blender_version_max
    bad_manifest = tmp_path / "bad_manifest.toml"
    bad_manifest.write_text(
        'schema_version = "1.0.0"\n'
        'id = "omniforge_core"\n'
        'version = "0.1.0"\n'
        'type = "add-on"\n'
        'blender_version_min = "5.3.0"\n'
        'blender_version_max = "5.4.0"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blender_version_max"):
        validate_blender_manifest(bad_manifest)


def test_json_file_cache_negative_caching_and_recovery(tmp_path: Path):
    cache = panel_host.JSONFileCache(stat_interval_sec=0.15)
    missing_file = tmp_path / "does_not_exist_yet.json"

    # First lookup hits stat() once and caches negative FileNotFoundError
    assert cache.get(missing_file) is None
    assert cache.stat_count == 1
    assert cache.read_count == 0

    # Subsequent lookups inside stat_interval_sec must NOT call stat() again
    for _ in range(5):
        assert cache.get(missing_file) is None
    assert cache.stat_count == 1

    # Once the file appears, invalidate() immediately picks it up
    missing_file.write_text(json.dumps({"status": "ready", "v": 1}), encoding="utf-8")
    assert cache.get(missing_file) is None  # still throttled inside interval
    assert cache.stat_count == 1

    cache.invalidate(missing_file)
    data = cache.get(missing_file)
    assert data == {"status": "ready", "v": 1}
    assert cache.stat_count == 2
    assert cache.read_count == 1

    # Also verify automatic recovery after stat_interval_sec elapses on a second missing file
    later_file = tmp_path / "appears_after_interval.json"
    assert cache.get(later_file) is None
    stats_before = cache.stat_count
    assert cache.get(later_file) is None
    assert cache.stat_count == stats_before

    later_file.write_text(json.dumps({"status": "appeared"}), encoding="utf-8")
    time.sleep(0.18)
    data2 = cache.get(later_file)
    assert data2 == {"status": "appeared"}
    assert cache.stat_count == stats_before + 1


def test_process_resource_guard_windows_attach_race(monkeypatch):
    """Cross-platform test for ProcessResourceGuard.__init__ race when child exits before Win32 attach."""
    created_jobs: list[object] = []

    class _FakeWinJob:
        def __init__(self, max_memory_bytes: int | None = None):
            self.max_memory_bytes = max_memory_bytes
            self.closed = False
            created_jobs.append(self)

        def assign_process(self, pid: int) -> None:
            raise OSError(f"OpenProcess({pid}) failed (winerror=87)")

        def close(self) -> None:
            self.closed = True

    class _FakeProc:
        def __init__(self, pid: int, returncode: int | None):
            self.pid = pid
            self._rc = returncode

        def poll(self) -> int | None:
            return self._rc

    monkeypatch.setattr(platform_limits, "get_platform_limits_backend", lambda: "windows_job_object")
    monkeypatch.setattr(platform_limits, "WindowsJobObject", _FakeWinJob)

    # 1. Fast-exited child (poll() is not None): guard must not crash, must close JobObject, and set attach_failed
    exited_proc = _FakeProc(pid=42424, returncode=0)
    guard = platform_limits.ProcessResourceGuard(exited_proc, max_rss_mib=512.0)  # type: ignore[arg-type]
    assert guard.attach_failed is True
    assert "winerror=87" in guard.attach_error
    assert guard.read_rss_mib() == 0.0
    assert created_jobs[-1].closed is True
    guard.close()

    # 2. Still-alive child (poll() is None): real OSError must NOT be swallowed, and JobObject handle must be closed
    live_proc = _FakeProc(pid=42425, returncode=None)
    with pytest.raises(OSError, match="winerror=87"):
        platform_limits.ProcessResourceGuard(live_proc, max_rss_mib=512.0)  # type: ignore[arg-type]
    assert created_jobs[-1].closed is True


def test_execute_deferred_gpu_jobs_disables_auto_run_scripts():
    """Verify execute_deferred_gpu_jobs disables auto-run scripts and passes use_scripts=False before open_mainfile."""
    src = inspect.getsource(execute_deferred_gpu_jobs)
    assert "disable_auto_run_scripts(bpy_mod)" in src
    assert "use_scripts=False" in src
