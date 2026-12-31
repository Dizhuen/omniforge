"""Pure-stdlib JSON-RPC 2.0 MCP server over stdio exposing the OmniForge CLI facade."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from . import cli

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "omniforge-mcp", "version": "1.0.0"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "omniforge_select_playbook",
        "description": "Select an OmniForge playbook for a 3D task, initialize .forge/, and return all 5 stages and policies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string", "description": "Workspace directory path"},
                "task": {"type": "string", "description": "Natural language task description (EN/RU)"},
                "playbook_id": {"type": "string", "description": "Optional explicit playbook id"},
            },
            "required": ["workspace", "task"],
        },
    },
    {
        "name": "omniforge_get_context",
        "description": "Return Stage 1 routing index and optional Stage 2 codegen context with active stage & playbook constraints.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "stage": {"type": "string"},
                "cartridge": {"type": "string", "description": "Optional cartridge id or directory path"},
            },
            "required": ["workspace", "stage"],
        },
    },
    {
        "name": "omniforge_run_stage",
        "description": "Run a Stage-Gate stage through StageGateMachine with tool-gating and anti-slop enforcement.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "stage": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of step specification objects (step_id, cartridge_dir, params, ...)",
                },
                "blend_path": {"type": "string"},
                "out_blend": {"type": "string"},
                "out_glb": {"type": "string"},
                "vlm_verdict_path": {"type": "string"},
                "render_engine": {"type": "string", "enum": ["WORKBENCH", "CYCLES"]},
                "vm_strict_mode": {"type": "boolean"},
            },
            "required": ["workspace", "stage", "steps"],
        },
    },
    {
        "name": "omniforge_submit_vlm_verdict",
        "description": "Validate VLM JSON verdict via parse_vlm_verdict_json and atomically bind it to the current attempt's image_sha256.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "step_id": {"type": "string"},
                "verdict": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "VLM verdict JSON object or string",
                },
                "image_sha256": {
                    "type": "string",
                    "description": "SHA-256 digest of the current attempt's rendered inspection image(s)",
                },
            },
            "required": ["workspace", "step_id", "verdict", "image_sha256"],
        },
    },
    {
        "name": "omniforge_status",
        "description": "Return current 5-stage FSM status, job_manifest.json, approval_gate.json, and vlm_state.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
            },
            "required": ["workspace"],
        },
    },
    {
        "name": "omniforge_approve_gate",
        "description": "Atomically approve or reject .forge/approval_gate.json with an optional note.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "decision": {"type": "string", "enum": ["approved", "rejected"]},
                "note": {"type": "string"},
            },
            "required": ["workspace", "decision"],
        },
    },
    {
        "name": "omniforge_run_batch",
        "description": "Run batch_map over a CSV or JSON variants table, executing isolated QA-checked parallel_dag builds with .blend/.glb export, batch_manifest.json, and preview contact sheet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "cartridge": {"type": "string", "description": "Cartridge id or directory path"},
                "variants_table_path": {"type": "string", "description": "Path to CSV or JSON variants table"},
                "output_dir": {"type": "string"},
                "base_params": {"type": "object"},
                "sample_preview_count": {"type": "integer", "default": 3},
                "export_glb": {"type": "boolean", "default": True},
                "step_prefix": {"type": "string", "default": "batch"},
                "render_engine": {"type": "string", "enum": ["WORKBENCH", "CYCLES"]},
            },
            "required": ["workspace", "cartridge", "variants_table_path"],
        },
    },
    {
        "name": "omniforge_forge_pbr",
        "description": "Synthesize seamless PBR maps (albedo/height/normal/roughness) and/or alpha foliage cutout PNG from a 2D image using pure numpy.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to source 2D PNG image"},
                "output_dir": {"type": "string", "description": "Output directory for generated maps"},
                "mode": {"type": "string", "enum": ["pbr", "alpha_cutout", "both"], "default": "pbr"},
                "make_tileable": {"type": "boolean", "default": True},
                "normal_strength": {"type": "number", "default": 2.0},
                "roughness_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "default": [0.25, 0.85],
                },
                "invert_roughness": {"type": "boolean", "default": False},
                "bg_color": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "threshold": {"type": "number", "default": 0.14},
                "feather": {"type": "number", "default": 0.05},
                "despill": {"type": "boolean", "default": True},
            },
            "required": ["image_path", "output_dir"],
        },
    },
    {
        "name": "omniforge_inspect_clay_macro",
        "description": "Render non-destructive clay_4view and/or automatic macro_crops inspection views and 2x2 contact sheet on a .blend scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string", "description": "Workspace directory path"},
                "mode": {"type": "string", "enum": ["clay_4view", "macro_crops", "both"], "default": "clay_4view"},
                "blend_path": {"type": "string", "description": "Optional explicit .blend file path (defaults to session active_blend)"},
                "output_dir": {"type": "string"},
                "render_engine": {"type": "string", "enum": ["WORKBENCH", "CYCLES"], "default": "WORKBENCH"},
                "resolution": {"type": "integer", "default": 384},
                "samples": {"type": "integer", "default": 16},
                "focus_objects": {"type": "array", "items": {"type": "string"}},
                "save_contact_sheet": {"type": "boolean", "default": True},
            },
            "required": ["workspace"],
        },
    },
    {
        "name": "omniforge_director_init",
        "description": "Register and validate a SceneBlueprint JSON in a SceneDirector workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "blueprint_json": {"type": "string"},
                "repo_root": {"type": "string"},
            },
            "required": ["workspace", "blueprint_json"],
        },
    },
    {
        "name": "omniforge_director_status",
        "description": "Return SceneDirector macro-phase statuses and BOM registry summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "repo_root": {"type": "string"},
            },
            "required": ["workspace"],
        },
    },
    {
        "name": "omniforge_director_bom_order",
        "description": "Return deterministic bottom-up (post-order) BOM build order for the registered SceneBlueprint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string"},
                "repo_root": {"type": "string"},
            },
            "required": ["workspace"],
        },
    },
    {
        "name": "omniforge_ext_search",
        "description": "Search Blender Extensions API v1 with Blender 5.3.1 compatibility filtering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "cache_dir": {"type": "string"},
                "api_base_url": {"type": "string"},
                "ext_type": {"type": "string"},
                "blender_version": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "omniforge_ext_inspect",
        "description": "Run pure-AST + tomllib static introspection on a quarantined Blender Extension ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "zip_path": {"type": "string"},
            },
            "required": ["zip_path"],
        },
    },
    {
        "name": "omniforge_ext_smoke",
        "description": "Run an isolated Blender 5.3.1 quarantine smoke test for a Blender Extension ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "zip_path": {"type": "string"},
                "workspace": {"type": "string"},
                "operator_idname": {"type": "string"},
                "operator_kwargs": {"type": "object"},
                "auto_patch_53": {"type": "boolean"},
                "timeout_sec": {"type": "number"},
            },
            "required": ["zip_path", "workspace"],
        },
    },
    {
        "name": "omniforge_sdf_build",
        "description": "Build a watertight Blender 5.3.1 mesh from a declarative volumetric SDF CSG JSON spec, saving .blend and optional .glb.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "SDF spec JSON object, JSON string, or path to a JSON file",
                },
                "out_blend": {"type": "string", "description": "Output .blend file path"},
                "out_glb": {"type": "string", "description": "Optional output .glb file path"},
                "name": {"type": "string", "description": "Optional object name override"},
                "voxel_size": {"type": "number", "description": "Optional voxel size override"},
                "max_voxels": {"type": "integer", "description": "Optional max_voxels memory guard override"},
            },
            "required": ["spec_json", "out_blend"],
        },
    },
    {
        "name": "omniforge_growth_build",
        "description": "Generate a 3D Space Colonization branching curve/mesh from a declarative JSON spec, saving .blend and optional .glb.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "Growth spec JSON object, JSON string, or path to a JSON file",
                },
                "out_blend": {"type": "string", "description": "Output .blend file path"},
                "in_blend": {"type": "string", "description": "Optional input .blend containing obstacle/surface meshes"},
                "out_glb": {"type": "string", "description": "Optional output .glb file path"},
            },
            "required": ["spec_json", "out_blend"],
        },
    },
    {
        "name": "omniforge_scatter_build",
        "description": "Scatter collection instances over MESH surfaces driven by scalar fields, saving .blend and optional .glb.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "Scatter spec JSON object, JSON string, or path to a JSON file",
                },
                "in_blend": {"type": "string", "description": "Input .blend containing surface meshes and instance collection"},
                "out_blend": {"type": "string", "description": "Output .blend file path"},
                "out_glb": {"type": "string", "description": "Optional output .glb file path"},
            },
            "required": ["spec_json", "in_blend", "out_blend"],
        },
    },
    {
        "name": "omniforge_reconstruct_hull",
        "description": "Reconstruct a watertight 3D mesh from >=2 orthographic 2D silhouette views via Visual Hull SDF carving.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "Visual Hull spec JSON object, JSON string, or path to a JSON file",
                },
                "out_blend": {"type": "string", "description": "Output .blend file path"},
                "out_glb": {"type": "string", "description": "Optional output .glb file path"},
            },
            "required": ["spec_json", "out_blend"],
        },
    },
    {
        "name": "omniforge_reconstruct_relief",
        "description": "Reconstruct a strictly watertight manifold 3D heightfield relief mesh from a 2D depth/height image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "Heightfield relief spec JSON object, JSON string, or path to a JSON file",
                },
                "out_blend": {"type": "string", "description": "Output .blend file path"},
                "out_glb": {"type": "string", "description": "Optional output .glb file path"},
            },
            "required": ["spec_json", "out_blend"],
        },
    },
]


def _dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "omniforge_select_playbook":
        return cli.cmd_init(
            workspace=arguments["workspace"],
            task=arguments["task"],
            playbook_id=arguments.get("playbook_id"),
        )
    if name == "omniforge_get_context":
        return cli.cmd_context(
            workspace=arguments["workspace"],
            stage=arguments["stage"],
            cartridge=arguments.get("cartridge"),
        )
    if name == "omniforge_run_stage":
        return cli.cmd_run_stage(
            workspace=arguments["workspace"],
            stage=arguments["stage"],
            steps=list(arguments.get("steps", [])),
            blend_path=arguments.get("blend_path"),
            out_blend=arguments.get("out_blend"),
            out_glb=arguments.get("out_glb"),
            vlm_verdict_path=arguments.get("vlm_verdict_path"),
            render_engine=arguments.get("render_engine", "WORKBENCH"),
            vm_strict_mode=bool(arguments.get("vm_strict_mode", False)),
        )
    if name == "omniforge_submit_vlm_verdict":
        return cli.cmd_submit_vlm_verdict(
            workspace=arguments["workspace"],
            step_id=arguments["step_id"],
            verdict_json=arguments["verdict"],
            image_sha256=arguments["image_sha256"],
        )
    if name == "omniforge_status":
        return cli.cmd_status(workspace=arguments["workspace"])
    if name == "omniforge_approve_gate":
        return cli.cmd_approve(
            workspace=arguments["workspace"],
            decision=arguments["decision"],
            note=arguments.get("note"),
        )
    if name == "omniforge_run_batch":
        return cli.cmd_run_batch(
            workspace=arguments["workspace"],
            cartridge=arguments["cartridge"],
            variants_table_path=arguments["variants_table_path"],
            output_dir=arguments.get("output_dir"),
            base_params=arguments.get("base_params"),
            sample_preview_count=int(arguments.get("sample_preview_count", 3)),
            export_glb=bool(arguments.get("export_glb", True)),
            step_prefix=str(arguments.get("step_prefix", "batch")),
            render_engine=str(arguments.get("render_engine", "WORKBENCH")),
        )
    if name == "omniforge_forge_pbr":
        rr = arguments.get("roughness_range", [0.25, 0.85])
        bg = arguments.get("bg_color")
        return cli.cmd_forge_pbr(
            image_path=arguments["image_path"],
            output_dir=arguments["output_dir"],
            mode=str(arguments.get("mode", "pbr")),
            make_tileable=bool(arguments.get("make_tileable", True)),
            normal_strength=float(arguments.get("normal_strength", 2.0)),
            roughness_range=(float(rr[0]), float(rr[1])),
            invert_roughness=bool(arguments.get("invert_roughness", False)),
            bg_color=(float(bg[0]), float(bg[1]), float(bg[2])) if bg is not None else None,
            threshold=float(arguments.get("threshold", 0.14)),
            feather=float(arguments.get("feather", 0.05)),
            despill=bool(arguments.get("despill", True)),
        )
    if name == "omniforge_inspect_clay_macro":
        res_px = int(arguments.get("resolution", 384))
        return cli.cmd_inspect_clay_macro(
            workspace=arguments["workspace"],
            mode=str(arguments.get("mode", "clay_4view")),
            blend_path=arguments.get("blend_path"),
            output_dir=arguments.get("output_dir"),
            render_engine=str(arguments.get("render_engine", "WORKBENCH")),
            resolution=(res_px, res_px),
            samples=int(arguments.get("samples", 16)),
            focus_objects=arguments.get("focus_objects"),
            save_contact_sheet=bool(arguments.get("save_contact_sheet", True)),
        )
    if name == "omniforge_director_init":
        return cli.cmd_director_init(
            workspace=arguments["workspace"],
            blueprint_json=arguments["blueprint_json"],
            repo_root=arguments.get("repo_root"),
        )
    if name == "omniforge_director_status":
        return cli.cmd_director_status(
            workspace=arguments["workspace"],
            repo_root=arguments.get("repo_root"),
        )
    if name == "omniforge_director_bom_order":
        return cli.cmd_director_bom_order(
            workspace=arguments["workspace"],
            repo_root=arguments.get("repo_root"),
        )
    if name == "omniforge_ext_search":
        return cli.cmd_ext_search(
            query=arguments["query"],
            cache_dir=arguments.get("cache_dir"),
            api_base_url=arguments.get("api_base_url"),
            ext_type=arguments.get("ext_type", "add-on"),
            blender_version=arguments.get("blender_version", "5.3.1"),
            limit=int(arguments.get("limit", 10)),
        )
    if name == "omniforge_ext_inspect":
        return cli.cmd_ext_inspect(zip_path=arguments["zip_path"])
    if name == "omniforge_ext_smoke":
        return cli.cmd_ext_smoke(
            zip_path=arguments["zip_path"],
            workspace=arguments["workspace"],
            operator_idname=arguments.get("operator_idname"),
            operator_kwargs=arguments.get("operator_kwargs"),
            auto_patch_53=bool(arguments.get("auto_patch_53", True)),
            timeout_sec=float(arguments.get("timeout_sec", 30.0)),
        )
    if name == "omniforge_sdf_build":
        return cli.cmd_sdf_build(
            spec_json=arguments["spec_json"],
            out_blend=arguments["out_blend"],
            out_glb=arguments.get("out_glb"),
            name=arguments.get("name"),
            voxel_size=float(arguments["voxel_size"]) if arguments.get("voxel_size") is not None else None,
            max_voxels=int(arguments["max_voxels"]) if arguments.get("max_voxels") is not None else None,
        )
    if name == "omniforge_growth_build":
        return cli.cmd_growth_build(
            spec_json=arguments["spec_json"],
            out_blend=arguments["out_blend"],
            in_blend=arguments.get("in_blend"),
            out_glb=arguments.get("out_glb"),
        )
    if name == "omniforge_scatter_build":
        return cli.cmd_scatter_build(
            spec_json=arguments["spec_json"],
            in_blend=arguments["in_blend"],
            out_blend=arguments["out_blend"],
            out_glb=arguments.get("out_glb"),
        )
    if name == "omniforge_reconstruct_hull":
        return cli.cmd_reconstruct_hull(
            spec_json=arguments["spec_json"],
            out_blend=arguments["out_blend"],
            out_glb=arguments.get("out_glb"),
        )
    if name == "omniforge_reconstruct_relief":
        return cli.cmd_reconstruct_relief(
            spec_json=arguments["spec_json"],
            out_blend=arguments["out_blend"],
            out_glb=arguments.get("out_glb"),
        )
    raise KeyError(f"Unknown MCP tool: {name!r}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request/notification dict and return a response dict (or None)."""
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if not isinstance(method, str):
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: missing method"},
        }

    # Notifications (no id) produce no response
    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOL_DEFINITIONS},
        }

    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' is required"},
            }
        tool_name = params["name"]
        tool_args = params.get("arguments") or {}
        if not isinstance(tool_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        try:
            result = _dispatch_tool(tool_name, tool_args)
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            err_result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_result, ensure_ascii=False)}],
                    "isError": True,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                "isError": not bool(result.get("ok", False)),
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(stdin_stream: TextIO | None = None, stdout_stream: TextIO | None = None) -> int:
    """Run line-delimited JSON-RPC 2.0 MCP server loop over stdio.

    When using the process's real stdout, duplicates fd 1 for JSON-RPC frames and redirects
    fd 1 to stderr so Blender C++ log output never corrupts the JSON-RPC stream.
    """
    in_stream = stdin_stream if stdin_stream is not None else sys.stdin
    owned_out_stream: TextIO | None = None

    if stdout_stream is not None:
        out_stream = stdout_stream
    else:
        sys.stdout.flush()
        orig_stdout_fd = os.dup(1)
        os.dup2(2, 1)
        owned_out_stream = os.fdopen(orig_stdout_fd, "w", encoding="utf-8", buffering=1)
        out_stream = owned_out_stream

    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            if not isinstance(msg, dict):
                continue

            resp = handle_jsonrpc_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        if owned_out_stream is not None:
            owned_out_stream.close()

    return 0


def main() -> int:
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
