"""Phase 4C Part 2 live tests: Extension Hunter, pure-AST Introspector, 5.3.1 Quarantine Smoke Runner, CLI/MCP."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from omniforge_core.director import BOMAssetSpec, CameraSpec, PlacementSpec, SceneBlueprint, SceneDirector, StyleBible
from omniforge_core.extensions.hunter import (
    ExtensionCandidate,
    ExtensionHunter,
    ExtensionIntegrityError,
)
from omniforge_core.extensions.introspector import (
    ExtensionSecurityError,
    introspect_extension_zip,
    patch_quarantined_extension_for_53,
    safe_extract_zip,
)
from omniforge_core.extensions.sandbox_smoke import smoke_test_extension_in_worker

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_zip(zip_path: Path, files: dict[str, str | bytes]) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(rel, data)
    return zip_path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_clean_headless_addon_zip(dest: Path, *, include_trap: bool = False) -> Path:
    manifest = (
        'schema_version = "1.0.0"\n'
        'id = "omniforge_arch_pillar"\n'
        'version = "1.2.0"\n'
        'name = "OmniForge Arch Pillar"\n'
        'tagline = "Procedural architectural pillar generator"\n'
        'maintainer = "OmniForge QA"\n'
        'type = "add-on"\n'
        'blender_version_min = "4.2.0"\n'
        'blender_version_max = "6.0.0"\n'
        'license = ["SPDX:GPL-3.0-or-later"]\n'
    )
    trap_line = 'raise RuntimeError("AST_MUST_NOT_EXECUTE")\n' if include_trap else ""
    init_py = (
        "import bpy\n"
        "import bmesh\n"
        f"{trap_line}"
        "\n"
        "class OMNIFORGE_OT_add_arch_pillar(bpy.types.Operator):\n"
        '    bl_idname = "mesh.omniforge_add_arch_pillar"\n'
        '    bl_label = "Add Arch Pillar"\n'
        '    bl_options = {"REGISTER", "UNDO"}\n'
        "\n"
        '    radius: bpy.props.FloatProperty(name="Radius", default=0.35, min=0.05, max=2.0)\n'
        '    height: bpy.props.FloatProperty(name="Height", default=2.4, min=0.2, max=10.0)\n'
        '    segments: bpy.props.IntProperty(name="Segments", default=16, min=6, max=64)\n'
        "\n"
        "    def execute(self, context):\n"
        '        mesh = bpy.data.meshes.new("ArchPillarMesh")\n'
        '        obj = bpy.data.objects.new("ArchPillar", mesh)\n'
        "        context.scene.collection.objects.link(obj)\n"
        "        bm = bmesh.new()\n"
        "        bmesh.ops.create_cone(\n"
        "            bm,\n"
        "            cap_ends=True,\n"
        "            cap_tris=False,\n"
        "            segments=self.segments,\n"
        "            radius1=self.radius,\n"
        "            radius2=self.radius * 0.9,\n"
        "            depth=self.height,\n"
        "        )\n"
        "        bm.to_mesh(mesh)\n"
        "        bm.free()\n"
        '        mat = bpy.data.materials.new(name="ArchPillarMat")\n'
        '        bsdf = mat.node_tree.nodes.get("Principled BSDF")\n'
        "        if bsdf is not None:\n"
        '            bsdf.inputs["Roughness"].default_value = 0.55\n'
        "        obj.data.materials.append(mat)\n"
        '        return {"FINISHED"}\n'
        "\n"
        "def register():\n"
        "    bpy.utils.register_class(OMNIFORGE_OT_add_arch_pillar)\n"
        "\n"
        "def unregister():\n"
        "    bpy.utils.unregister_class(OMNIFORGE_OT_add_arch_pillar)\n"
    )
    return _make_zip(
        dest,
        {
            "omniforge_arch_pillar/blender_manifest.toml": manifest,
            "omniforge_arch_pillar/__init__.py": init_py,
        },
    )


def _build_legacy_use_nodes_addon_zip(dest: Path) -> Path:
    # Build source dynamically so no literal `.use_nodes = True` appears in our test source string
    use_nodes_stmt = "mat." + "use_nodes" + " = True"
    manifest = (
        'schema_version = "1.0.0"\n'
        'id = "omniforge_legacy_crate"\n'
        'version = "0.9.0"\n'
        'name = "Legacy Crate Generator"\n'
        'tagline = "Legacy addon with deprecated material flag"\n'
        'maintainer = "OmniForge QA"\n'
        'type = "add-on"\n'
        'blender_version_min = "4.0.0"\n'
        'license = ["SPDX:GPL-3.0-or-later"]\n'
    )
    init_py = (
        "import bpy\n"
        "import bmesh\n"
        "\n"
        "class OMNIFORGE_OT_add_legacy_crate(bpy.types.Operator):\n"
        '    bl_idname = "mesh.omniforge_add_legacy_crate"\n'
        '    bl_label = "Add Legacy Crate"\n'
        '    size: bpy.props.FloatProperty(name="Size", default=1.0, min=0.1, max=5.0)\n'
        "\n"
        "    def execute(self, context):\n"
        '        mesh = bpy.data.meshes.new("LegacyCrateMesh")\n'
        '        obj = bpy.data.objects.new("LegacyCrate", mesh)\n'
        "        context.scene.collection.objects.link(obj)\n"
        "        bm = bmesh.new()\n"
        "        bmesh.ops.create_cube(bm, size=self.size)\n"
        "        bm.to_mesh(mesh)\n"
        "        bm.free()\n"
        '        mat = bpy.data.materials.new(name="LegacyCrateMat")\n'
        "        if mat is not None:\n"
        f"            {use_nodes_stmt}\n"
        f"        {use_nodes_stmt}\n"
        "        obj.data.materials.append(mat)\n"
        '        return {"FINISHED"}\n'
        "\n"
        "def register():\n"
        "    bpy.utils.register_class(OMNIFORGE_OT_add_legacy_crate)\n"
        "\n"
        "def unregister():\n"
        "    bpy.utils.unregister_class(OMNIFORGE_OT_add_legacy_crate)\n"
    )
    return _make_zip(
        dest,
        {
            "omniforge_legacy_crate/blender_manifest.toml": manifest,
            "omniforge_legacy_crate/__init__.py": init_py,
        },
    )


def _start_offline_extensions_server(
    archive_bytes: bytes,
    index_payload_builder: Any,
) -> tuple[ThreadingHTTPServer, str, dict[str, int]]:
    counters: dict[str, int] = {"index": 0, "archive": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/v1/extensions"):
                counters["index"] += 1
                base_url = f"http://127.0.0.1:{self.server.server_port}"
                body = json.dumps(index_payload_builder(base_url)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/files/arch_pillar.zip":
                counters["archive"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(archive_bytes)))
                self.end_headers()
                self.wfile.write(archive_bytes)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    return server, base, counters


def test_extension_hunter_offline_http_version_filter_sha256_and_cache_hit(tmp_path: Path) -> None:
    good_zip = _build_clean_headless_addon_zip(tmp_path / "src" / "arch_pillar.zip")
    archive_bytes = good_zip.read_bytes()
    good_sha = _sha256_bytes(archive_bytes)

    def build_index(base_url: str) -> dict[str, Any]:
        return {
            "version": "v1",
            "data": [
                {
                    "id": "omniforge_arch_pillar",
                    "name": "OmniForge Arch Pillar",
                    "tagline": "Architectural pillar kitbash addon",
                    "version": "1.2.0",
                    "type": "add-on",
                    "blender_version_min": "4.2.0",
                    "blender_version_max": "6.0.0",
                    "archive_url": f"{base_url}/files/arch_pillar.zip",
                    "archive_hash": f"sha256:{good_sha}",
                    "archive_size": len(archive_bytes),
                    "tags": ["architecture", "mesh"],
                },
                {
                    "id": "old_arch_addon",
                    "name": "Old Arch Addon",
                    "tagline": "Incompatible max version",
                    "version": "1.0.0",
                    "type": "add-on",
                    "blender_version_min": "4.0.0",
                    "blender_version_max": "5.0.0",
                    "archive_url": f"{base_url}/files/arch_pillar.zip",
                    "archive_hash": f"sha256:{good_sha}",
                    "tags": ["architecture"],
                },
                {
                    "id": "future_arch_addon",
                    "name": "Future Arch Addon",
                    "tagline": "Incompatible min version",
                    "version": "2.0.0",
                    "type": "add-on",
                    "blender_version_min": "5.4.0",
                    "archive_url": f"{base_url}/files/arch_pillar.zip",
                    "archive_hash": f"sha256:{good_sha}",
                    "tags": ["architecture"],
                },
                {
                    "id": "arch_theme",
                    "name": "Arch Dark Theme",
                    "tagline": "Wrong extension type",
                    "version": "1.0.0",
                    "type": "theme",
                    "blender_version_min": "4.2.0",
                    "archive_url": f"{base_url}/files/arch_pillar.zip",
                    "archive_hash": f"sha256:{good_sha}",
                    "tags": ["architecture"],
                },
            ],
        }

    server, base_url, counters = _start_offline_extensions_server(archive_bytes, build_index)
    try:
        hunter = ExtensionHunter(
            tmp_path / "cache",
            api_base_url=f"{base_url}/api/v1/extensions/",
        )
        found = hunter.search("architecture pillar", ext_type="add-on", blender_version="5.3.1", limit=10)
        assert [c.ext_id for c in found] == ["omniforge_arch_pillar"]
        assert found[0].archive_sha256 == good_sha
        assert counters["index"] == 1

        # Fail-closed on SHA-256 mismatch
        tampered = ExtensionCandidate(
            **{**found[0].__dict__, "archive_sha256": "0" * 64}
        )
        with pytest.raises(ExtensionIntegrityError):
            hunter.download_to_quarantine(tampered)
        assert not hunter.quarantine_path_for(tampered).exists()
        assert list(hunter.quarantine_dir.glob("*.tmp")) == []
        assert counters["archive"] == 1

        # Valid download + strict 0-HTTP disk cache hit on second call
        downloaded = hunter.download_to_quarantine(found[0])
        assert downloaded.is_file()
        assert _sha256_bytes(downloaded.read_bytes()) == good_sha
        assert counters["archive"] == 2

        cached = hunter.download_to_quarantine(found[0])
        assert cached == downloaded
        assert counters["archive"] == 2  # Zero HTTP requests on cache hit
    finally:
        server.shutdown()
        server.server_close()


def test_safe_extract_zip_blocks_zip_slip_and_symlinks(tmp_path: Path) -> None:
    slip_zip = tmp_path / "slip.zip"
    _make_zip(slip_zip, {"../escaped.txt": "evil"})
    with pytest.raises(ExtensionSecurityError):
        safe_extract_zip(slip_zip, tmp_path / "out_slip")
    assert not (tmp_path / "escaped.txt").exists()

    abs_zip = tmp_path / "abs.zip"
    _make_zip(abs_zip, {"/etc/evil.txt": "evil"})
    with pytest.raises(ExtensionSecurityError):
        safe_extract_zip(abs_zip, tmp_path / "out_abs")

    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("addon/link.py")
        zi.create_system = 3
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ExtensionSecurityError):
        safe_extract_zip(sym_zip, tmp_path / "out_sym")


def test_introspector_pure_ast_clean_deprecated_53_and_modal_gui(tmp_path: Path) -> None:
    # 1. Clean addon WITH a top-level RuntimeError trap -> proves zero import/exec
    clean_zip = _build_clean_headless_addon_zip(tmp_path / "clean.zip", include_trap=True)
    clean_rep = introspect_extension_zip(clean_zip)
    assert clean_rep.verdict == "HEADLESS_READY"
    assert clean_rep.metadata_source == "blender_manifest.toml"
    assert clean_rep.ext_id == "omniforge_arch_pillar"
    assert clean_rep.red_flags == ()
    assert len(clean_rep.operators) == 1
    op = clean_rep.operators[0]
    assert op.bl_idname == "mesh.omniforge_add_arch_pillar"
    assert op.properties["radius"]["type"] == "FloatProperty"
    assert op.properties["radius"]["default"] == 0.35
    assert op.properties["segments"]["type"] == "IntProperty"
    assert op.has_execute and not op.has_modal

    # 2. Legacy bl_info addon with use_nodes = True + action.fcurves -> NEEDS_PATCH_OR_OVERRIDE + auto-patch
    use_nodes_stmt = "mat." + "use_nodes" + " = True"
    legacy_src = (
        'bl_info = {"name": "Legacy Rig Tool", "version": (1, 0, 2), "blender": (4, 0, 0)}\n'
        "import bpy\n"
        "class LEGACY_OT_build(bpy.types.Operator):\n"
        '    bl_idname = "object.legacy_build"\n'
        '    bl_label = "Legacy Build"\n'
        "    def execute(self, context):\n"
        '        mat = bpy.data.materials.new("M")\n'
        "        if mat:\n"
        f"            {use_nodes_stmt}\n"
        "        act = context.object.animation_data.action\n"
        "        _ = act.fcurves\n"
        '        return {"FINISHED"}\n'
    )
    legacy_zip = _make_zip(tmp_path / "legacy.zip", {"legacy_rig/__init__.py": legacy_src})
    unpacked = tmp_path / "legacy_unpacked"
    legacy_rep = introspect_extension_zip(legacy_zip, unpack_dir=unpacked)
    assert legacy_rep.metadata_source == "bl_info"
    assert legacy_rep.verdict == "NEEDS_PATCH_OR_OVERRIDE"
    codes = {rf.code for rf in legacy_rep.red_flags}
    assert "DEPRECATED_53_USE_NODES" in codes
    assert "LEGACY_ACTION_FCURVES" in codes

    patch_res = patch_quarantined_extension_for_53(unpacked)
    assert patch_res["patches_applied"] == 1
    patched_code = (unpacked / "legacy_rig" / "__init__.py").read_text(encoding="utf-8")
    ast.parse(patched_code)
    assert "pass" in patched_code

    # 3. Modal GUI addon -> GUI_BOUND_EXTRACT_MATH_ONLY + all GUI/network flags
    gui_src = (
        "import bpy\n"
        "import subprocess\n"
        "class GUI_OT_sculpt_brush(bpy.types.Operator):\n"
        '    bl_idname = "view3d.gui_sculpt_brush"\n'
        '    bl_label = "GUI Brush"\n'
        "    def modal(self, context, event):\n"
        "        _r3d = context.region_3d\n"
        '        return {"RUNNING_MODAL"}\n'
        "    def invoke(self, context, event):\n"
        "        context.window_manager.modal_handler_add(self)\n"
        '        return {"RUNNING_MODAL"}\n'
    )
    gui_zip = _make_zip(tmp_path / "gui_modal.zip", {"gui_modal/__init__.py": gui_src})
    gui_rep = introspect_extension_zip(gui_zip)
    assert gui_rep.verdict == "GUI_BOUND_EXTRACT_MATH_ONLY"
    gui_codes = {rf.code for rf in gui_rep.red_flags}
    assert "GUI_MODAL_OPERATOR" in gui_codes
    assert "GUI_VIEWPORT_CONTEXT" in gui_codes
    assert "NETWORK_OR_SUBPROCESS" in gui_codes


def test_quarantine_smoke_runner_clean_and_autopatched_53_live_bpy(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. Clean headless addon -> ok=True, geometry > 0, 0 NaN, 0 deprecation warnings
    clean_zip = _build_clean_headless_addon_zip(tmp_path / "clean_smoke.zip")
    clean_res = smoke_test_extension_in_worker(
        clean_zip,
        ws,
        operator_kwargs={"radius": 0.4, "height": 2.5, "segments": 12},
        timeout_sec=30.0,
    )
    assert clean_res.ok, f"Clean smoke failed: {clean_res}"
    assert clean_res.created_objects >= 1
    assert clean_res.total_verts >= 24
    assert clean_res.nan_verts == 0
    assert clean_res.deprecation_warnings == 0
    assert clean_res.patched_53 is False
    assert clean_res.verified_registry_path is not None

    # 2. Legacy addon with use_nodes = True -> auto-patched to 0 deprecation warnings & ok=True
    legacy_zip = _build_legacy_use_nodes_addon_zip(tmp_path / "legacy_smoke.zip")
    legacy_res = smoke_test_extension_in_worker(
        legacy_zip,
        ws,
        auto_patch_53=True,
        timeout_sec=30.0,
    )
    assert legacy_res.ok, f"Auto-patched smoke failed: {legacy_res}"
    assert legacy_res.patched_53 is True
    assert legacy_res.patches_applied == 2
    assert legacy_res.created_objects >= 1
    assert legacy_res.total_verts == 8
    assert legacy_res.nan_verts == 0
    assert legacy_res.deprecation_warnings == 0

    reg_path = ws / ".forge" / "verified_extensions.json"
    assert reg_path.is_file()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert "omniforge_arch_pillar" in reg["extensions"]
    assert "omniforge_legacy_crate" in reg["extensions"]
    assert reg["extensions"]["omniforge_legacy_crate"]["patched_53"] is True


def test_cli_and_mcp_extension_hunter_and_bom_order_subprocess(tmp_path: Path) -> None:
    ws = tmp_path / "cli_ws"
    ws.mkdir()
    clean_zip = _build_clean_headless_addon_zip(tmp_path / "cli_arch_pillar.zip")

    # Prepare a recursive Sub-BOM workspace for director-bom-order CLI & MCP check
    director = SceneDirector(ws, repo_root=REPO_ROOT)
    bp = SceneBlueprint(
        project_id="subbom_cli_test",
        description="CLI & MCP Sub-BOM test",
        bounds_xy=(12.0, 12.0),
        style_bible=StyleBible(palette_notes="Warm limestone and brushed brass"),
        cameras=(CameraSpec(name="cam_hero", location=(8.0, -8.0, 4.0), target=(0.0, 0.0, 1.5)),),
        bom=(
            BOMAssetSpec(
                archetype_id="parent_building",
                name="Parent Building",
                tier="hero",
                target_size_xyz=(6.0, 5.0, 4.0),
                children=(
                    BOMAssetSpec(
                        archetype_id="child_counter",
                        name="Bar Counter",
                        tier="hero",
                        target_size_xyz=(2.0, 0.8, 1.0),
                        children=(
                            BOMAssetSpec(
                                archetype_id="grandchild_espresso",
                                name="Espresso Machine",
                                tier="hero",
                                target_size_xyz=(0.5, 0.5, 0.5),
                            ),
                        ),
                        child_placements=(
                            PlacementSpec(
                                instance_id="esp_01",
                                archetype_id="grandchild_espresso",
                                location=(0.0, 0.0, 1.0),
                            ),
                        ),
                    ),
                ),
                child_placements=(
                    PlacementSpec(
                        instance_id="cnt_01",
                        archetype_id="child_counter",
                        location=(0.0, 0.0, 0.0),
                    ),
                ),
            ),
        ),
        placements=(
            PlacementSpec(instance_id="bldg_01", archetype_id="parent_building", location=(0.0, 0.0, 0.0)),
        ),
    )
    director.register_blueprint(bp)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    # 1. CLI ext-inspect
    p_insp = subprocess.run(
        [sys.executable, "-m", "omniforge_core.cli", "ext-inspect", "--zip", str(clean_zip)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    insp_data = json.loads(p_insp.stdout)
    assert insp_data["ok"] is True
    assert insp_data["report"]["verdict"] == "HEADLESS_READY"

    # 2. CLI ext-smoke
    p_smoke = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "ext-smoke",
            "--zip",
            str(clean_zip),
            "--workspace",
            str(ws),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    smoke_data = json.loads(p_smoke.stdout)
    assert smoke_data["ok"] is True
    assert smoke_data["result"]["total_verts"] > 0

    # 3. CLI director-bom-order
    p_bom = subprocess.run(
        [
            sys.executable,
            "-m",
            "omniforge_core.cli",
            "director-bom-order",
            "--workspace",
            str(ws),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    bom_data = json.loads(p_bom.stdout)
    assert bom_data["ok"] is True
    assert bom_data["bom_build_order"] == [
        "grandchild_espresso",
        "child_counter",
        "parent_building",
    ]

    # 4. MCP stdio subprocess: tools/list + omniforge_ext_inspect + omniforge_director_bom_order
    requests_lines = "\n".join(
        json.dumps(m)
        for m in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "omniforge_ext_inspect", "arguments": {"zip_path": str(clean_zip)}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "omniforge_director_bom_order",
                    "arguments": {"workspace": str(ws)},
                },
            },
        ]
    ) + "\n"

    p_mcp = subprocess.run(
        [sys.executable, "-m", "omniforge_core.mcp_server"],
        input=requests_lines,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    responses = [json.loads(line) for line in p_mcp.stdout.splitlines() if line.strip()]
    assert len(responses) == 4
    tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
    assert {
        "omniforge_director_bom_order",
        "omniforge_ext_search",
        "omniforge_ext_inspect",
        "omniforge_ext_smoke",
    }.issubset(tool_names)

    mcp_insp = json.loads(responses[2]["result"]["content"][0]["text"])
    assert mcp_insp["ok"] is True
    assert mcp_insp["report"]["ext_id"] == "omniforge_arch_pillar"

    mcp_bom = json.loads(responses[3]["result"]["content"][0]["text"])
    assert mcp_bom["ok"] is True
    assert mcp_bom["bom_build_order"] == [
        "grandchild_espresso",
        "child_counter",
        "parent_building",
    ]


def test_ast_span_patcher_handles_colons_semicolons_cyrillic_and_multiline(tmp_path: Path) -> None:
    """Fix 2: AST-span UTF-8 byte patcher preserves colons inside strings, semicolon-separated
    statements with Cyrillic prefixes, paired else:, sole if-blocks, and multi-line assignments."""
    use_nodes_stmt = "mat." + "use_nodes" + " = True"
    use_nodes_multiline = "mat." + "use_nodes" + " = (\n        True\n    )"

    addon_src = (
        "def run_cases(d, mat):\n"
        "    out = {}\n"
        "    # Case 1: colon inside string literal + paired else\n"
        f"    if d.get('a:b'): {use_nodes_stmt}\n"
        "    else: out['branch'] = 'else_taken'\n"
        "    # Case 2: semicolon-separated statement with Cyrillic string and comment\n"
        f"    label = 'привет: мир'; a = 1; {use_nodes_stmt}  # кириллица коммент\n"
        "    out['label'] = label\n"
        "    out['a'] = a\n"
        "    # Case 3a: sole statement in if-block\n"
        "    if mat is not None:\n"
        f"        {use_nodes_stmt}\n"
        "    # Case 3b: multi-statement block of two use_nodes = True\n"
        "    if True:\n"
        f"        {use_nodes_stmt}\n"
        f"        {use_nodes_stmt}\n"
        "    # Case 3c: multi-line assignment span\n"
        f"    {use_nodes_multiline}\n"
        "    return out\n"
    )
    unpacked = tmp_path / "ast_span_addon"
    unpacked.mkdir(parents=True, exist_ok=True)
    py_file = unpacked / "__init__.py"
    py_file.write_text(addon_src, encoding="utf-8")

    patch_res = patch_quarantined_extension_for_53(unpacked)
    assert patch_res["patches_applied"] == 6
    assert patch_res["patched_files"] == ["__init__.py"]

    patched_code = py_file.read_text(encoding="utf-8")
    # Must parse cleanly as valid Python
    ast.parse(patched_code)

    # Verify structural preservation
    assert "if d.get('a:b'): pass" in patched_code
    assert "else: out['branch'] = 'else_taken'" in patched_code
    assert "label = 'привет: мир'; a = 1; pass  # кириллица коммент" in patched_code

    # Re-introspect patched package -> zero DEPRECATED_53_USE_NODES red flags
    patched_zip = _make_zip(tmp_path / "patched_ast_span.zip", {"ast_span_addon/__init__.py": patched_code})
    rep = introspect_extension_zip(patched_zip)
    assert not any(rf.code == "DEPRECATED_53_USE_NODES" for rf in rep.red_flags)

    # Execute patched function to prove runtime behavior of both branches and `a = 1`
    ns: dict[str, Any] = {}
    exec(compile(patched_code, str(py_file), "exec"), ns)
    res_true = ns["run_cases"]({"a:b": True}, object())
    assert res_true == {"label": "привет: мир", "a": 1}
    res_false = ns["run_cases"]({}, object())
    assert res_false == {"branch": "else_taken", "label": "привет: мир", "a": 1}


def test_quarantine_smoke_runner_supports_curve_bevel_pure_spline_and_empty_collection_instance(
    tmp_path: Path,
) -> None:
    """Fix 5: smoke worker must evaluate CURVE (with bevel AND pure spline without bevel)
    and EMPTY Collection Instances via evaluated depsgraph without false FAIL."""
    ws = tmp_path / "ws_curve_smoke"
    ws.mkdir()

    def _manifest(ext_id: str, name: str) -> str:
        return (
            'schema_version = "1.0.0"\n'
            f'id = "{ext_id}"\n'
            'version = "1.0.0"\n'
            f'name = "{name}"\n'
            'tagline = "Curve/Instance smoke test addon"\n'
            'maintainer = "OmniForge QA"\n'
            'type = "add-on"\n'
            'blender_version_min = "4.2.0"\n'
            'license = ["SPDX:GPL-3.0-or-later"]\n'
        )

    # Case 1: 3D CURVE with bevel_depth > 0 (no MESH conversion)
    bevel_curve_py = (
        "import bpy\n"
        "class OMNIFORGE_OT_add_bevel_pipe(bpy.types.Operator):\n"
        '    bl_idname = "curve.omniforge_add_bevel_pipe"\n'
        '    bl_label = "Add Bevel Pipe"\n'
        "    def execute(self, context):\n"
        '        cdata = bpy.data.curves.new("PipeCurve", type="CURVE")\n'
        '        cdata.dimensions = "3D"\n'
        "        cdata.bevel_depth = 0.05\n"
        "        cdata.bevel_resolution = 4\n"
        '        spline = cdata.splines.new("POLY")\n'
        "        spline.points.add(2)\n"
        "        spline.points[0].co = (0.0, 0.0, 0.0, 1.0)\n"
        "        spline.points[1].co = (0.5, 0.2, 0.8, 1.0)\n"
        "        spline.points[2].co = (1.2, 0.0, 1.5, 1.0)\n"
        '        obj = bpy.data.objects.new("PipeCurveObj", cdata)\n'
        "        context.scene.collection.objects.link(obj)\n"
        '        return {"FINISHED"}\n'
        "def register():\n"
        "    bpy.utils.register_class(OMNIFORGE_OT_add_bevel_pipe)\n"
        "def unregister():\n"
        "    bpy.utils.unregister_class(OMNIFORGE_OT_add_bevel_pipe)\n"
    )
    bevel_zip = _make_zip(
        tmp_path / "bevel_pipe.zip",
        {
            "omniforge_bevel_pipe/blender_manifest.toml": _manifest("omniforge_bevel_pipe", "Bevel Pipe"),
            "omniforge_bevel_pipe/__init__.py": bevel_curve_py,
        },
    )
    bevel_res = smoke_test_extension_in_worker(bevel_zip, ws, timeout_sec=30.0)
    assert bevel_res.ok, f"Bevel CURVE smoke failed: {bevel_res}"
    assert bevel_res.created_objects >= 1
    assert bevel_res.total_verts > 0
    assert bevel_res.nan_verts == 0
    assert bevel_res.deprecation_warnings == 0

    # Case 2: Pure 3D CURVE spline WITHOUT bevel/extrude (to_mesh() yields 0 verts -> spline control points counted)
    pure_spline_py = (
        "import bpy\n"
        "class OMNIFORGE_OT_add_pure_branch(bpy.types.Operator):\n"
        '    bl_idname = "curve.omniforge_add_pure_branch"\n'
        '    bl_label = "Add Pure Branch"\n'
        "    def execute(self, context):\n"
        '        cdata = bpy.data.curves.new("BranchSpline", type="CURVE")\n'
        '        cdata.dimensions = "3D"\n'
        "        cdata.bevel_depth = 0.0\n"
        "        cdata.extrude = 0.0\n"
        '        spline = cdata.splines.new("BEZIER")\n'
        "        spline.bezier_points.add(2)\n"
        "        spline.bezier_points[0].co = (0.0, 0.0, 0.0)\n"
        "        spline.bezier_points[1].co = (0.3, 0.4, 0.7)\n"
        "        spline.bezier_points[2].co = (0.9, 0.1, 1.4)\n"
        '        obj = bpy.data.objects.new("BranchSplineObj", cdata)\n'
        "        context.scene.collection.objects.link(obj)\n"
        '        return {"FINISHED"}\n'
        "def register():\n"
        "    bpy.utils.register_class(OMNIFORGE_OT_add_pure_branch)\n"
        "def unregister():\n"
        "    bpy.utils.unregister_class(OMNIFORGE_OT_add_pure_branch)\n"
    )
    pure_zip = _make_zip(
        tmp_path / "pure_branch.zip",
        {
            "omniforge_pure_branch/blender_manifest.toml": _manifest("omniforge_pure_branch", "Pure Branch"),
            "omniforge_pure_branch/__init__.py": pure_spline_py,
        },
    )
    pure_res = smoke_test_extension_in_worker(pure_zip, ws, timeout_sec=30.0)
    assert pure_res.ok, f"Pure spline CURVE smoke failed: {pure_res}"
    assert pure_res.created_objects >= 1
    assert pure_res.total_verts >= 3
    assert pure_res.nan_verts == 0
    assert pure_res.deprecation_warnings == 0

    # Case 3: EMPTY Collection Instance (unlinked source collection instanced via EMPTY)
    inst_py = (
        "import bpy, bmesh\n"
        "class OMNIFORGE_OT_add_col_instance(bpy.types.Operator):\n"
        '    bl_idname = "object.omniforge_add_col_instance"\n'
        '    bl_label = "Add Collection Instance"\n'
        "    def execute(self, context):\n"
        '        lib_col = bpy.data.collections.new("UnlinkedAssetCol")\n'
        '        mesh = bpy.data.meshes.new("InstCubeMesh")\n'
        "        bm = bmesh.new()\n"
        "        bmesh.ops.create_cube(bm, size=1.0)\n"
        "        bm.to_mesh(mesh)\n"
        "        bm.free()\n"
        '        mobj = bpy.data.objects.new("InstCubeObj", mesh)\n'
        "        lib_col.objects.link(mobj)\n"
        '        empty = bpy.data.objects.new("AssetInstanceEmpty", None)\n'
        '        empty.instance_type = "COLLECTION"\n'
        "        empty.instance_collection = lib_col\n"
        "        context.scene.collection.objects.link(empty)\n"
        '        return {"FINISHED"}\n'
        "def register():\n"
        "    bpy.utils.register_class(OMNIFORGE_OT_add_col_instance)\n"
        "def unregister():\n"
        "    bpy.utils.unregister_class(OMNIFORGE_OT_add_col_instance)\n"
    )
    inst_zip = _make_zip(
        tmp_path / "col_instance.zip",
        {
            "omniforge_col_instance/blender_manifest.toml": _manifest("omniforge_col_instance", "Col Instance"),
            "omniforge_col_instance/__init__.py": inst_py,
        },
    )
    inst_res = smoke_test_extension_in_worker(inst_zip, ws, timeout_sec=30.0)
    assert inst_res.ok, f"EMPTY Collection Instance smoke failed: {inst_res}"
    assert inst_res.created_objects >= 1
    assert inst_res.total_verts >= 8
    assert inst_res.nan_verts == 0
    assert inst_res.deprecation_warnings == 0
