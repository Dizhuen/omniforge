"""Unified CLI facade and reusable session API for OmniForge (Blender 5.3.1)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .assets.fetcher import PolyHavenFetcher  # noqa: F401
from .assets.normalizer import normalize_and_pack_asset_blend  # noqa: F401
from .compat.compat_53 import save_atomic_compressed_blend
from .kernel.context_builder import (
    build_stage1_routing_context,
    build_stage2_codegen_context,
)
from .kernel.contracts import load_cartridge_contract
from .kernel.playbooks import (
    DEFAULT_PLAYBOOKS_DIR,
    STAGE_ORDER,
    PlaybookSpec,
    build_default_playbook,
    select_playbook,
)
from .kernel.runner import ForgeRunner, StepSpec, execute_deferred_gpu_jobs, run_batch_map
from .kernel.stage_gate import StageGateMachine, StageGateViolationError
from .packaging import build_blender_extension_zip
from .qa.render_inspect import render_inspect
from .qa.vlm_critic import (
    FileBackedVLMCritic,
    compute_images_sha256,
    write_vlm_verdict_file,
)
from .sandbox.job_manifest import read_job_manifest
from .textures.forge import extract_alpha_cutout, synthesize_pbr_pack

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_DIR = REPO_ROOT / "library"

_ENGINE_ALIASES = {
    "WORKBENCH": "BLENDER_WORKBENCH",
    "BLENDER_WORKBENCH": "BLENDER_WORKBENCH",
    "CYCLES": "CYCLES",
    "EEVEE": "BLENDER_EEVEE",
    "BLENDER_EEVEE": "BLENDER_EEVEE",
}


def _normalize_engine(render_engine: str) -> str:
    engine = _ENGINE_ALIASES.get(str(render_engine).upper())
    if engine is None:
        raise ValueError(
            f"Unsupported render_engine {render_engine!r}; expected one of {sorted(_ENGINE_ALIASES)}"
        )
    return engine


def _forge_dir(workspace: str | Path) -> Path:
    ws = Path(workspace).resolve()
    return ws if ws.name == ".forge" else (ws / ".forge")


def _session_path(forge_dir: Path) -> Path:
    return forge_dir / "session.json"


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def _load_session_playbook(forge_dir: Path) -> tuple[dict[str, Any], PlaybookSpec]:
    session = _read_json_if_exists(_session_path(forge_dir)) or {}
    pb_id = session.get("playbook_id")
    if pb_id:
        pb = select_playbook("", explicit_id=str(pb_id), playbooks_dir=DEFAULT_PLAYBOOKS_DIR)
    else:
        pb = build_default_playbook()
    return session, pb


def _resolve_cartridge_dir(raw_ref: str, *, workspace: Path | None = None) -> Path:
    p = Path(raw_ref)
    if p.is_dir():
        return p.resolve()
    if workspace is not None:
        ws_candidate = (workspace / raw_ref).resolve()
        if ws_candidate.is_dir():
            return ws_candidate
    lib_candidate = (DEFAULT_LIBRARY_DIR / raw_ref).resolve()
    if lib_candidate.is_dir():
        return lib_candidate
    index_path = DEFAULT_LIBRARY_DIR / "index.json"
    if index_path.is_file():
        raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        entries = raw_idx.get("cartridges", raw_idx) if isinstance(raw_idx, dict) else raw_idx
        for item in entries:
            if item.get("id") == raw_ref:
                rel = item.get("path", raw_ref)
                cand = (DEFAULT_LIBRARY_DIR / rel).resolve()
                if cand.is_dir():
                    return cand
                cand2 = (REPO_ROOT / rel).resolve()
                if cand2.is_dir():
                    return cand2
    raise FileNotFoundError(f"Cartridge directory not found for {raw_ref!r}")


def cmd_init(
    workspace: str | Path,
    task: str,
    *,
    playbook_id: str | None = None,
) -> dict[str, Any]:
    """Select playbook, initialize .forge/, and persist session state."""
    fdir = _forge_dir(workspace)
    fdir.mkdir(parents=True, exist_ok=True)
    pb = select_playbook(task, explicit_id=playbook_id, playbooks_dir=DEFAULT_PLAYBOOKS_DIR)
    fsm = StageGateMachine(fdir, playbook=pb, resume=False)

    session_payload = {
        "schema_version": "1.0",
        "workspace": str(fdir.parent),
        "forge_dir": str(fdir),
        "task": task,
        "playbook_id": pb.id,
        "playbook_name": pb.name,
        "playbook_description": pb.description,
        "created_at": time.time(),
        "active_blend": None,
    }
    _write_json_atomic(_session_path(fdir), session_payload)

    return {
        "ok": True,
        "workspace": str(fdir.parent),
        "forge_dir": str(fdir),
        "playbook_id": pb.id,
        "playbook_name": pb.name,
        "playbook_description": pb.description,
        "current_stage": fsm.current_stage,
        "stages": {st: pb.policy_for(st).to_prompt_dict() for st in STAGE_ORDER},
    }


def cmd_context(
    workspace: str | Path,
    stage: str,
    *,
    cartridge: str | None = None,
    library_index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build Stage 1 routing context and optional Stage 2 codegen context from context_builder.py."""
    fdir = _forge_dir(workspace)
    session, pb = _load_session_playbook(fdir)
    if stage not in STAGE_ORDER:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGE_ORDER}")

    idx_path = Path(library_index_path).resolve() if library_index_path else (DEFAULT_LIBRARY_DIR / "index.json")
    stage1_text = build_stage1_routing_context(idx_path)

    stage2_text: str | None = None
    resolved_cartridge_id: str | None = None
    if cartridge:
        cdir = _resolve_cartridge_dir(cartridge, workspace=fdir.parent)
        contract = load_cartridge_contract(cdir)
        resolved_cartridge_id = contract.id
        stage2_text = build_stage2_codegen_context(
            contract,
            scene_context={"workspace": str(fdir.parent), "task": session.get("task", "")},
            active_stage=stage,
            playbook=pb,
        )

    return {
        "ok": True,
        "playbook_id": pb.id,
        "playbook_name": pb.name,
        "stage": stage,
        "stage_policy": pb.policy_for(stage).to_prompt_dict(),
        "stage1_routing_context": stage1_text,
        "cartridge_id": resolved_cartridge_id,
        "stage2_codegen_context": stage2_text,
    }


def _parse_steps_list(raw_steps: list[dict[str, Any]], *, workspace: Path) -> list[StepSpec]:
    specs: list[StepSpec] = []
    for item in raw_steps:
        cdir = _resolve_cartridge_dir(str(item["cartridge_dir"]), workspace=workspace)
        res_raw = item.get("render_resolution", [384, 384])
        specs.append(
            StepSpec(
                step_id=str(item["step_id"]),
                cartridge_dir=cdir,
                params=dict(item.get("params", {})),
                depends_on=tuple(str(d) for d in item.get("depends_on", ())),
                seed=int(item.get("seed", 0)),
                render_inspect_mode=item.get("render_inspect_mode"),
                render_engine=_ENGINE_ALIASES.get(
                    str(item.get("render_engine", "BLENDER_WORKBENCH")).upper(),
                    str(item.get("render_engine", "BLENDER_WORKBENCH")),
                ),
                render_resolution=(int(res_raw[0]), int(res_raw[1])),
                estimated_scene_mib=float(item.get("estimated_scene_mib", 0.0)),
                required_table_keys=tuple(str(k) for k in item.get("required_table_keys", ())),
                printable_cad_override=bool(item.get("printable_cad_override", False)),
                task_goal=str(item.get("task_goal", "")),
                target_refs=tuple(str(r) for r in item.get("target_refs", ())),
                qa_profile=item.get("qa_profile"),
            )
        )
    return specs


def cmd_run_stage(
    workspace: str | Path,
    stage: str,
    steps: list[dict[str, Any]],
    *,
    blend_path: str | Path | None = None,
    out_blend: str | Path | None = None,
    out_glb: str | Path | None = None,
    vlm_verdict_path: str | Path | None = None,
    render_engine: str = "WORKBENCH",
    vm_strict_mode: bool = False,
    bpy_mod=None,
) -> dict[str, Any]:
    """Execute one Stage-Gate stage via StageGateMachine and return structured JSON report."""
    fdir = _forge_dir(workspace)
    fdir.mkdir(parents=True, exist_ok=True)
    session, pb = _load_session_playbook(fdir)
    fsm = StageGateMachine(fdir, playbook=pb, resume=True)

    engine = _ENGINE_ALIASES.get(str(render_engine).upper())
    if engine is None:
        raise ValueError(f"Unsupported render_engine {render_engine!r}; expected WORKBENCH or CYCLES")

    step_specs = _parse_steps_list(steps, workspace=fdir.parent)

    needs_bpy = stage != "PLAN_BUDGET" or blend_path is not None or out_blend is not None or out_glb is not None
    if needs_bpy and bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    if bpy_mod is not None:
        in_blend = Path(blend_path).resolve() if blend_path else (
            Path(session["active_blend"]) if session.get("active_blend") and Path(session["active_blend"]).is_file() else None
        )
        if in_blend is not None and in_blend.is_file():
            bpy_mod.ops.wm.open_mainfile(filepath=str(in_blend))
        else:
            bpy_mod.ops.wm.read_factory_settings(use_empty=True)

    critic = None
    if vlm_verdict_path is not None:
        critic = FileBackedVLMCritic(vlm_verdict_path, require_image_sha256=False)
    elif (fdir / "vlm_verdicts").is_dir():
        verdict_files = list((fdir / "vlm_verdicts").glob("*.json"))
        if verdict_files:
            critic = FileBackedVLMCritic(fdir / "vlm_verdicts", require_image_sha256=True)

    runner = ForgeRunner(
        forge_dir=fdir,
        python_executable=sys.executable,
        vm_strict_mode=vm_strict_mode,
    )

    try:
        rec = fsm.run_stage(
            stage,
            step_specs,
            runner=runner,
            bpy_mod=bpy_mod,
            vlm_critic=critic,
            render_engine=engine,
            save_final_blend_path=out_blend if stage == "POLISH_EXPORT" else None,
            export_scene_glb_path=out_glb if stage == "POLISH_EXPORT" else None,
        )
    except StageGateViolationError as exc:
        return {
            "ok": False,
            "violation": True,
            "stage": exc.stage,
            "step_id": exc.step_id,
            "reason": exc.reason,
            "error": str(exc),
            "stage_statuses": dict(fsm.stage_statuses),
        }

    saved_blend: str | None = None
    if rec.ok and bpy_mod is not None:
        target_blend = Path(out_blend).resolve() if out_blend else (fdir / "active_scene.blend")
        save_atomic_compressed_blend(target_blend, bpy_mod=bpy_mod)
        saved_blend = str(target_blend)
        session["active_blend"] = saved_blend
        _write_json_atomic(_session_path(fdir), session)

    inspect_images = [str(p) for p in rec.inspect_result.image_paths] if rec.inspect_result else []
    image_sha256 = (
        compute_images_sha256(rec.inspect_result.image_paths)
        if rec.inspect_result and rec.inspect_result.image_paths
        else None
    )

    return {
        "ok": rec.ok,
        "violation": False,
        "stage": rec.stage,
        "playbook_id": pb.id,
        "current_stage": fsm.current_stage,
        "stage_statuses": dict(fsm.stage_statuses),
        "gate_errors": list(rec.gate_errors),
        "gate_metrics": rec.gate_metrics,
        "steps": [
            {
                "step_id": r.step_id,
                "ok": r.ok,
                "attempts": r.attempts,
                "deferred_to_gpu_host": r.deferred_to_gpu_host,
                "error": r.error or None,
                "data_table_path": str(r.worker_result.data_table_path)
                if r.worker_result and r.worker_result.data_table_path
                else None,
            }
            for r in rec.step_reports
        ],
        "inspect_images": inspect_images,
        "image_sha256": image_sha256,
        "vlm_verdict": (
            {
                "passed": rec.vlm_verdict.passed,
                "severity": rec.vlm_verdict.severity,
                "summary": rec.vlm_verdict.summary,
            }
            if rec.vlm_verdict
            else None
        ),
        "saved_blend": saved_blend,
        "exported_glb": str(rec.exported_glb_path) if rec.exported_glb_path else None,
        "approval_gate": str(rec.approval_gate_path) if rec.approval_gate_path else None,
    }


def cmd_submit_vlm_verdict(
    workspace: str | Path,
    *,
    step_id: str,
    verdict_json: str | dict[str, Any],
    image_sha256: str,
) -> dict[str, Any]:
    """Validate and atomically write a VLM verdict bound to the current render attempt's image_sha256."""
    fdir = _forge_dir(workspace)
    vlm_state = _read_json_if_exists(fdir / "vlm_state.json")
    expected_sha: str | None = None
    if vlm_state and isinstance(vlm_state, dict):
        expected_sha = vlm_state.get("image_sha256")

    try:
        dest_path, parsed = write_vlm_verdict_file(
            fdir / "vlm_verdicts",
            step_id=step_id,
            verdict_json=verdict_json,
            image_sha256=image_sha256,
            expected_image_sha256=expected_sha,
        )
    except ValueError as exc:
        return {
            "ok": False,
            "step_id": step_id,
            "error": str(exc),
            "expected_image_sha256": expected_sha,
        }

    return {
        "ok": True,
        "step_id": step_id,
        "verdict_path": str(dest_path),
        "image_sha256": image_sha256,
        "passed": parsed.passed,
        "severity": parsed.severity,
        "summary": parsed.summary,
    }


def cmd_status(workspace: str | Path) -> dict[str, Any]:
    """Return full status of the 5 stages, job_manifest.json, and approval_gate.json."""
    fdir = _forge_dir(workspace)
    return {
        "ok": True,
        "workspace": str(fdir.parent),
        "forge_dir": str(fdir),
        "session": _read_json_if_exists(_session_path(fdir)),
        "stage_gate_state": _read_json_if_exists(fdir / "stage_gate_state.json"),
        "job_manifest": read_job_manifest(fdir),
        "approval_gate": _read_json_if_exists(fdir / "approval_gate.json"),
        "vlm_state": _read_json_if_exists(fdir / "vlm_state.json"),
    }


def cmd_approve(
    workspace: str | Path,
    decision: str,
    *,
    note: str | None = None,
) -> dict[str, Any]:
    """Atomically record an approval or rejection decision in .forge/approval_gate.json."""
    if decision not in ("approved", "rejected"):
        raise ValueError(f"Invalid gate decision: {decision!r}")
    fdir = _forge_dir(workspace)
    gate_path = (fdir / "approval_gate.json").resolve()
    if not gate_path.is_file():
        raise FileNotFoundError(f"Approval gate file not found: {gate_path}")
    payload = json.loads(gate_path.read_text(encoding="utf-8"))
    payload["status"] = decision
    payload["decided_at"] = time.time()
    if note is not None:
        payload["note"] = str(note)
    _write_json_atomic(gate_path, payload)
    # Invalidate panel_host cache only if panel_host is already loaded in this process
    panel_mod = sys.modules.get("omniforge_core.ui.panel_host")
    if panel_mod is not None and hasattr(panel_mod, "_UI_JSON_CACHE"):
        panel_mod._UI_JSON_CACHE.invalidate(gate_path)
    return {
        "ok": True,
        "approval_gate": payload,
    }


def cmd_execute_deferred(
    workspace: str | Path,
    *,
    host: str = "gpu_host",
    device_preference: str = "AUTO",
    out_blend: str | Path | None = None,
) -> dict[str, Any]:
    """Execute deferred GPU jobs from .forge/job_manifest.json."""
    return execute_deferred_gpu_jobs(
        workspace,
        device_preference=device_preference,
        target_host=host,
        python_executable=sys.executable,
        out_blend_path=out_blend,
    )


def cmd_run_batch(
    workspace: str | Path,
    cartridge: str,
    variants_table_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    base_params: dict[str, Any] | None = None,
    sample_preview_count: int = 3,
    export_glb: bool = True,
    step_prefix: str = "batch",
    render_engine: str = "WORKBENCH",
) -> dict[str, Any]:
    """Run batch_map over a CSV/JSON variants table and produce batch_manifest.json + contact sheet."""
    fdir = _forge_dir(workspace)
    fdir.mkdir(parents=True, exist_ok=True)
    cdir = _resolve_cartridge_dir(cartridge, workspace=fdir.parent)
    out_dir = Path(output_dir).resolve() if output_dir else (fdir / "exports" / f"batch_{step_prefix}")
    engine = _ENGINE_ALIASES.get(str(render_engine).upper(), "BLENDER_WORKBENCH")
    return run_batch_map(
        cartridge_path=cdir,
        variants_table_path=variants_table_path,
        base_params=base_params,
        output_dir=out_dir,
        sample_preview_count=int(sample_preview_count),
        export_glb=bool(export_glb),
        step_prefix=str(step_prefix),
        forge_dir=fdir,
        python_executable=sys.executable,
        render_engine=engine,
    )


def cmd_forge_pbr(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "pbr",
    make_tileable: bool = True,
    normal_strength: float = 2.0,
    roughness_range: tuple[float, float] = (0.25, 0.85),
    invert_roughness: bool = False,
    bg_color: tuple[float, float, float] | None = None,
    threshold: float = 0.14,
    feather: float = 0.05,
    despill: bool = True,
) -> dict[str, Any]:
    """Synthesize a seamless PBR pack and/or alpha cutout from a 2D image."""
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("pbr", "alpha_cutout", "both"):
        raise ValueError(f"Unsupported forge-pbr mode {mode!r}; expected 'pbr', 'alpha_cutout', or 'both'")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "ok": True,
        "mode": mode_norm,
        "source_image": str(Path(image_path).resolve()),
        "output_dir": str(out_dir),
    }
    if mode_norm in ("pbr", "both"):
        pack = synthesize_pbr_pack(
            image_path,
            out_dir,
            make_tileable=bool(make_tileable),
            normal_strength=float(normal_strength),
            roughness_range=(float(roughness_range[0]), float(roughness_range[1])),
            invert_roughness=bool(invert_roughness),
        )
        result["pbr_pack"] = pack.to_dict()
    if mode_norm in ("alpha_cutout", "both"):
        cutout_path = out_dir / "alpha_cutout.png"
        cutout_metrics = extract_alpha_cutout(
            image_path,
            cutout_path,
            bg_color=bg_color,
            threshold=float(threshold),
            feather=float(feather),
            despill=bool(despill),
        )
        result["alpha_cutout"] = cutout_metrics
    return result


def cmd_inspect_clay_macro(
    workspace: str | Path,
    *,
    mode: str = "clay_4view",
    blend_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    render_engine: str = "WORKBENCH",
    resolution: tuple[int, int] = (384, 384),
    samples: int = 16,
    focus_objects: list[str] | None = None,
    focus_points: list[tuple[float, float, float]] | None = None,
    save_contact_sheet: bool = True,
    bpy_mod=None,
) -> dict[str, Any]:
    """Render non-destructive clay_4view and/or macro_crops inspection views on the active .blend."""
    fdir = _forge_dir(workspace)
    fdir.mkdir(parents=True, exist_ok=True)
    session = _read_json_if_exists(_session_path(fdir)) or {}

    mode_norm = str(mode).strip().lower()
    if mode_norm == "both":
        modes_arg: str | tuple[str, ...] = ("clay_4view", "macro_crops")
    elif mode_norm in ("clay_4view", "macro_crops"):
        modes_arg = mode_norm
    else:
        raise ValueError(f"Unsupported inspect-clay-macro mode {mode!r}; expected 'clay_4view', 'macro_crops', or 'both'")

    engine = _ENGINE_ALIASES.get(str(render_engine).upper())
    if engine is None:
        raise ValueError(f"Unsupported render_engine {render_engine!r}; expected WORKBENCH, CYCLES, or EEVEE")

    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    in_blend = Path(blend_path).resolve() if blend_path else (
        Path(session["active_blend"]) if session.get("active_blend") and Path(session["active_blend"]).is_file() else None
    )
    if in_blend is not None:
        if not in_blend.is_file():
            raise FileNotFoundError(f"Blend file not found: {in_blend}")
        bpy_mod.ops.wm.open_mainfile(filepath=str(in_blend))

    out_dir = Path(output_dir).resolve() if output_dir else (fdir / "exports" / f"inspect_{mode_norm}")
    res = render_inspect(
        out_dir,
        mode=modes_arg,
        engine=engine,
        resolution=(int(resolution[0]), int(resolution[1])),
        samples=int(samples),
        save_contact_sheet=bool(save_contact_sheet),
        focus_objects=focus_objects,
        focus_points=focus_points,
        bpy_mod=bpy_mod,
    )
    image_sha = compute_images_sha256(res.image_paths) if res.image_paths else None
    return {
        "ok": True,
        "mode": res.mode,
        "engine": res.engine,
        "clay_override": res.clay_override,
        "image_paths": [str(p) for p in res.image_paths],
        "image_sha256": image_sha,
        "contact_sheet_path": str(res.contact_sheet_path) if res.contact_sheet_path else None,
        "blend_path": str(in_blend) if in_blend else None,
    }



def cmd_director_init(
    workspace: str | Path,
    blueprint_json: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Register and validate a SceneBlueprint JSON in a SceneDirector workspace."""
    from .director import SceneBlueprint, SceneDirector, load_blueprint

    raw_str = str(blueprint_json)
    if raw_str.lstrip().startswith(("{", "[")):
        raw = json.loads(raw_str)
        bp = SceneBlueprint.from_dict(raw)
    else:
        bp_path = Path(raw_str)
        try:
            is_file = bp_path.is_file()
        except OSError:
            is_file = False
        if is_file:
            bp = load_blueprint(bp_path)
        else:
            raw = json.loads(raw_str)
            bp = SceneBlueprint.from_dict(raw)
    director = SceneDirector(workspace, repo_root=repo_root, resume=True)
    return director.register_blueprint(bp)


def cmd_director_greybox(
    workspace: str | Path,
    *,
    vlm_verdict_path: str | Path | None = None,
    render_engine: str = "BLENDER_WORKBENCH",
    resolution: tuple[int, int] = (384, 384),
    samples: int = 16,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build and inspect a Greybox layout scene from the registered SceneBlueprint."""
    from .director import SceneDirector
    from .qa.vlm_critic import FileBackedVLMCritic

    director = SceneDirector(workspace, repo_root=repo_root, resume=True)
    verdict_target = (
        Path(vlm_verdict_path).resolve()
        if vlm_verdict_path is not None
        else (director.director_dir / "vlm_verdicts")
    )
    critic = FileBackedVLMCritic(
        verdict_target,
        require_image_sha256=True,
        history_ledger_path=director.vlm_history_ledger_path,
    )

    return director.build_greybox(
        vlm_critic=critic,
        render_engine=_normalize_engine(render_engine),
        resolution=resolution,
        samples=samples,
    )


def cmd_director_status(
    workspace: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return SceneDirector macro-phase statuses and BOM registry summary."""
    from .director import SceneDirector

    director = SceneDirector(workspace, repo_root=repo_root, resume=True)
    return director.status()


def cmd_director_bom_order(
    workspace: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return deterministic bottom-up (post-order) BOM build order for the registered blueprint."""
    from .director import SceneDirector

    director = SceneDirector(workspace, repo_root=repo_root, resume=True)
    order = director.get_bom_build_order()
    return {
        "ok": True,
        "workspace_dir": str(director.workspace_dir),
        "bom_build_order": order,
        "count": len(order),
    }


def cmd_ext_search(
    query: str,
    *,
    cache_dir: str | Path | None = None,
    api_base_url: str | None = None,
    ext_type: str = "add-on",
    blender_version: str = "5.3.1",
    limit: int = 10,
) -> dict[str, Any]:
    """Search Blender Extensions API v1 with compatibility filtering and relevance ranking."""
    from .extensions.hunter import DEFAULT_EXTENSIONS_API_URL, ExtensionHunter

    cdir = Path(cache_dir).resolve() if cache_dir else (Path.cwd() / ".forge" / "extensions_cache")
    hunter = ExtensionHunter(
        cdir,
        api_base_url=api_base_url or DEFAULT_EXTENSIONS_API_URL,
    )
    candidates = hunter.search(
        query,
        ext_type=ext_type,
        blender_version=blender_version,
        limit=int(limit),
    )
    return {
        "ok": True,
        "query": query,
        "ext_type": ext_type,
        "blender_version": blender_version,
        "count": len(candidates),
        "candidates": [c.to_dict() for c in candidates],
    }


def cmd_ext_inspect(zip_path: str | Path) -> dict[str, Any]:
    """Run pure-AST + tomllib static introspection on a quarantined extension ZIP."""
    from .extensions.introspector import introspect_extension_zip

    report = introspect_extension_zip(zip_path)
    return {
        "ok": True,
        "report": report.to_dict(),
    }


def cmd_ext_smoke(
    zip_path: str | Path,
    workspace: str | Path,
    *,
    operator_idname: str | None = None,
    operator_kwargs: dict[str, Any] | None = None,
    auto_patch_53: bool = True,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Run isolated Blender 5.3.1 quarantine smoke test on an extension ZIP."""
    from .extensions.sandbox_smoke import smoke_test_extension_in_worker

    result = smoke_test_extension_in_worker(
        zip_path,
        workspace,
        operator_idname=operator_idname,
        operator_kwargs=operator_kwargs,
        auto_patch_53=auto_patch_53,
        timeout_sec=float(timeout_sec),
    )
    return {
        "ok": result.ok,
        "result": result.to_dict(),
    }



def cmd_sdf_build(
    spec_json: str | Path | dict[str, Any],
    out_blend: str | Path,
    *,
    out_glb: str | Path | None = None,
    name: str | None = None,
    voxel_size: float | None = None,
    max_voxels: int | None = None,
) -> dict[str, Any]:
    """Build a watertight Blender 5.3.1 mesh from a declarative SDF CSG JSON spec."""
    import bpy  # type: ignore
    from .compat.compat_53 import save_atomic_compressed_blend
    from .geometry.sdf_engine import DEFAULT_MAX_VOXELS, sdf_to_blender_mesh

    spec = dict(_load_json_spec(spec_json))

    if "graph" in spec:
        graph = spec["graph"]
        spec_meta = spec
    else:
        graph = spec
        spec_meta = {}

    obj_name = name or str(spec_meta.get("name", "SDFMesh"))
    vs = float(voxel_size) if voxel_size is not None else float(spec_meta.get("voxel_size", 0.05))
    mv = int(max_voxels) if max_voxels is not None else int(spec_meta.get("max_voxels", DEFAULT_MAX_VOXELS))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    report = sdf_to_blender_mesh(
        graph,
        name=obj_name,
        bounds_min=spec_meta.get("bounds_min"),
        bounds_max=spec_meta.get("bounds_max"),
        voxel_size=vs,
        max_voxels=mv,
        smooth_iterations=int(spec_meta.get("smooth_iterations", 0)),
        voxel_remesh_size=spec_meta.get("voxel_remesh_size"),
        decimate_ratio=spec_meta.get("decimate_ratio"),
        recalc_normals=bool(spec_meta.get("recalc_normals", False)),
        shade_smooth=bool(spec_meta.get("shade_smooth", True)),
        auto_uv=bool(spec_meta.get("auto_uv", False)),
        bpy_mod=bpy,
    )

    saved_blend = save_atomic_compressed_blend(out_blend, bpy_mod=bpy)
    report["out_blend"] = str(saved_blend)

    if out_glb is not None:
        glb_target = Path(out_glb).resolve()
        glb_target.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_target),
            export_format="GLB",
            use_selection=False,
            use_visible=True,
        )
        if not glb_target.is_file() or glb_target.stat().st_size <= 0:
            raise RuntimeError(f"GLB export failed or produced empty file: {glb_target}")
        report["out_glb"] = str(glb_target)

    return report


def _load_json_value(raw_json: str | Path | dict[str, Any] | list[Any]) -> Any:
    if isinstance(raw_json, (dict, list)):
        return raw_json
    raw_str = str(raw_json)
    if raw_str.lstrip().startswith(("{", "[")):
        return json.loads(raw_str)
    p = Path(raw_str)
    try:
        is_file = p.is_file()
    except OSError:
        is_file = False
    if is_file:
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(raw_str)


def _load_json_spec(spec_json: str | Path | dict[str, Any]) -> dict[str, Any]:
    data = _load_json_value(spec_json)
    if not isinstance(data, dict):
        raise ValueError("spec_json must be a JSON object")
    return data


def cmd_growth_build(
    spec_json: str | Path | dict[str, Any],
    out_blend: str | Path,
    *,
    in_blend: str | Path | None = None,
    out_glb: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a 3D Space Colonization branching curve/mesh from a JSON spec."""
    import bpy  # type: ignore

    from .compat.compat_53 import disable_auto_run_scripts, save_atomic_compressed_blend
    from .geometry.growth import (
        generate_space_colonization,
        growth_to_blender_curve,
        sample_points_in_volume,
        sample_points_on_surface,
    )

    spec = _load_json_spec(spec_json)
    disable_auto_run_scripts(bpy)
    if in_blend is not None:
        bpy.ops.wm.open_mainfile(filepath=str(Path(in_blend).resolve()), load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def _resolve_objs(names: list[str] | None) -> list[Any]:
        out = []
        for nm in names or ():
            obj = bpy.data.objects.get(str(nm))
            if obj is None:
                raise ValueError(f"Object {nm!r} not found in scene")
            out.append(obj)
        return out

    if "attractors" in spec and spec["attractors"] is not None:
        attractors = spec["attractors"]
    elif "attractor_volume" in spec:
        av = spec["attractor_volume"]
        attractors = sample_points_in_volume(
            av["bounds_min"],
            av["bounds_max"],
            int(av.get("count", 200)),
            shape=str(av.get("shape", "box")),
            seed=int(av.get("seed", spec.get("seed", 0))),
        )
    elif "attractor_surface" in spec:
        asurf = spec["attractor_surface"]
        s_objs = _resolve_objs(asurf.get("objects"))
        attractors = sample_points_on_surface(
            s_objs,
            int(asurf.get("count", 200)),
            offset=float(asurf.get("offset", 0.0)),
            normal_z_min=float(asurf.get("normal_z_min", -1.0)),
            seed=int(asurf.get("seed", spec.get("seed", 0))),
        )
    else:
        raise ValueError("growth-build spec requires 'attractors', 'attractor_volume', or 'attractor_surface'")

    roots = spec.get("roots")
    if not roots:
        raise ValueError("growth-build spec requires non-empty 'roots'")

    obs_objs = _resolve_objs(spec.get("obstacle_objs"))
    surf_objs = _resolve_objs(spec.get("surface_target_objs"))

    res = generate_space_colonization(
        attractors,
        roots,
        influence_radius=float(spec.get("influence_radius", 1.5)),
        kill_radius=float(spec.get("kill_radius", 0.25)),
        step_size=float(spec.get("step_size", 0.15)),
        max_iterations=int(spec.get("max_iterations", 120)),
        max_nodes=int(spec.get("max_nodes", 4000)),
        obstacle_objs=obs_objs,
        obstacle_clearance=float(spec.get("obstacle_clearance", 0.05)),
        surface_target_objs=surf_objs,
        surface_adhesion=float(spec.get("surface_adhesion", 0.0)),
        surface_offset=float(spec.get("surface_offset", 0.0)),
        tropism_vec=tuple(float(x) for x in spec.get("tropism_vec", (0.0, 0.0, 0.0))),
        tropism_weight=float(spec.get("tropism_weight", 0.0)),
        base_radius=float(spec.get("base_radius", 0.08)),
        tip_radius=float(spec.get("tip_radius", 0.01)),
        radius_exponent=float(spec.get("radius_exponent", 2.2)),
        seed=int(spec.get("seed", 0)),
    )

    report = growth_to_blender_curve(
        res,
        name=str(spec.get("name", "SpaceColonizationGraph")),
        bevel_resolution=int(spec.get("bevel_resolution", 4)),
        convert_to_mesh=bool(spec.get("convert_to_mesh", False)),
        bpy_mod=bpy,
    )

    saved_blend = save_atomic_compressed_blend(out_blend, bpy_mod=bpy)
    report["out_blend"] = str(saved_blend)

    if out_glb is not None:
        glb_target = Path(out_glb).resolve()
        glb_target.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_target),
            export_format="GLB",
            use_selection=False,
            use_visible=True,
        )
        if not glb_target.is_file() or glb_target.stat().st_size <= 0:
            raise RuntimeError(f"GLB export failed or produced empty file: {glb_target}")
        report["out_glb"] = str(glb_target)

    return report


def cmd_scatter_build(
    spec_json: str | Path | dict[str, Any],
    in_blend: str | Path,
    out_blend: str | Path,
    *,
    out_glb: str | Path | None = None,
) -> dict[str, Any]:
    """Run field-driven surface scatter on an input .blend scene and save .blend / optional .glb."""
    import bpy  # type: ignore

    from .compat.compat_53 import disable_auto_run_scripts, save_atomic_compressed_blend
    from .geometry.scatter import SurfaceFieldFilter, scatter_instances_on_surface

    spec = _load_json_spec(spec_json)
    disable_auto_run_scripts(bpy)
    bpy.ops.wm.open_mainfile(filepath=str(Path(in_blend).resolve()), load_ui=False)

    surf_names = spec.get("surface_objs") or []
    surf_objs = []
    for nm in surf_names:
        obj = bpy.data.objects.get(str(nm))
        if obj is None:
            raise ValueError(f"Surface object {nm!r} not found in {in_blend}")
        surf_objs.append(obj)

    inst_col_name = spec.get("instance_collection")
    if not inst_col_name:
        raise ValueError("scatter-build spec requires 'instance_collection'")

    flt = SurfaceFieldFilter.from_dict(spec.get("field_filter"))
    sr = spec.get("scale_range", (0.8, 1.2))
    report = scatter_instances_on_surface(
        surf_objs,
        str(inst_col_name),
        count=int(spec.get("count", 100)),
        field_filter=flt,
        min_spacing=float(spec.get("min_spacing", 0.0)),
        scale_range=(float(sr[0]), float(sr[1])),
        align_to_normal=float(spec.get("align_to_normal", 1.0)),
        random_yaw=bool(spec.get("random_yaw", True)),
        normal_offset=float(spec.get("normal_offset", 0.0)),
        seed=int(spec.get("seed", 0)),
        realize_instances=bool(spec.get("realize_instances", False)),
        max_instances=int(spec.get("max_instances", 5000)),
        name=str(spec.get("name", "FieldScatter")),
        bpy_mod=bpy,
    )

    saved_blend = save_atomic_compressed_blend(out_blend, bpy_mod=bpy)
    report["out_blend"] = str(saved_blend)

    if out_glb is not None:
        glb_target = Path(out_glb).resolve()
        glb_target.parent.mkdir(parents=True, exist_ok=True)
        host_obj = bpy.data.objects.get(report["host_object_name"])
        orig_host_name = host_obj.name if host_obj is not None else None
        tmp_obj = None
        tmp_mesh = None
        added_realize_node = None
        orig_out_socket = None
        prev_hide_viewport = False
        prev_hide_render = False
        try:
            if host_obj is not None:
                gn_mod = next((m for m in host_obj.modifiers if m.type == "NODES" and m.node_group is not None), None)
                if gn_mod is not None and not report.get("realize_instances", False):
                    ng = gn_mod.node_group
                    n_out = next((n for n in ng.nodes if n.type == "GROUP_OUTPUT"), None)
                    if n_out is not None and n_out.inputs and n_out.inputs[0].is_linked:
                        orig_link = n_out.inputs[0].links[0]
                        orig_out_socket = orig_link.from_socket
                        ng.links.remove(orig_link)
                        added_realize_node = ng.nodes.new("GeometryNodeRealizeInstances")
                        ng.links.new(orig_out_socket, added_realize_node.inputs["Geometry"])
                        ng.links.new(added_realize_node.outputs["Geometry"], n_out.inputs[0])
                        if getattr(bpy.context, "view_layer", None) is not None:
                            bpy.context.view_layer.update()

                depsgraph = bpy.context.evaluated_depsgraph_get()
                eval_host = host_obj.evaluated_get(depsgraph)
                tmp_mesh = bpy.data.meshes.new_from_object(
                    eval_host,
                    preserve_all_data_layers=True,
                    depsgraph=depsgraph,
                )
                tmp_mesh.name = f"{orig_host_name}_GLBExport_Mesh"
                host_obj.name = f"{orig_host_name}__src_tmp"
                tmp_obj = bpy.data.objects.new(str(orig_host_name), tmp_mesh)
                tmp_obj.matrix_world = host_obj.matrix_world.copy()
                bpy.context.scene.collection.objects.link(tmp_obj)
                prev_hide_viewport = bool(host_obj.hide_viewport)
                prev_hide_render = bool(host_obj.hide_render)
                host_obj.hide_viewport = True
                host_obj.hide_render = True
                if getattr(bpy.context, "view_layer", None) is not None:
                    bpy.context.view_layer.update()

            bpy.ops.export_scene.gltf(
                filepath=str(glb_target),
                export_format="GLB",
                export_apply=True,
                use_selection=False,
                use_visible=True,
            )
        finally:
            if tmp_obj is not None:
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
            if tmp_mesh is not None and tmp_mesh.users == 0:
                bpy.data.meshes.remove(tmp_mesh)
            if host_obj is not None:
                host_obj.hide_viewport = prev_hide_viewport
                host_obj.hide_render = prev_hide_render
                if orig_host_name is not None:
                    host_obj.name = orig_host_name
                if added_realize_node is not None and orig_out_socket is not None:
                    gn_mod = next((m for m in host_obj.modifiers if m.type == "NODES" and m.node_group is not None), None)
                    if gn_mod is not None:
                        ng = gn_mod.node_group
                        n_out = next((n for n in ng.nodes if n.type == "GROUP_OUTPUT"), None)
                        ng.nodes.remove(added_realize_node)
                        if n_out is not None and n_out.inputs:
                            ng.links.new(orig_out_socket, n_out.inputs[0])
            if getattr(bpy.context, "view_layer", None) is not None:
                bpy.context.view_layer.update()

        if not glb_target.is_file() or glb_target.stat().st_size <= 0:
            raise RuntimeError(f"GLB export failed or produced empty file: {glb_target}")
        report["out_glb"] = str(glb_target)

    return report


def cmd_reconstruct_hull(
    spec_json: str | Path | dict[str, Any],
    out_blend: str | Path,
    *,
    out_glb: str | Path | None = None,
) -> dict[str, Any]:
    """Reconstruct a watertight 3D mesh from multi-view 2D silhouettes (Visual Hull SDF carving)."""
    import bpy  # type: ignore

    from .compat.compat_53 import disable_auto_run_scripts, save_atomic_compressed_blend
    from .geometry.reconstruct import project_relief_onto_mesh, reconstruct_visual_hull
    from .geometry.sdf_engine import DEFAULT_MAX_VOXELS

    spec = _load_json_spec(spec_json)
    views = spec.get("views")
    if not isinstance(views, list) or len(views) < 2:
        raise ValueError("reconstruct-hull spec requires a 'views' list with at least 2 entries")

    disable_auto_run_scripts(bpy)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    report = reconstruct_visual_hull(
        views,
        name=str(spec.get("name", "VisualHull")),
        target_size_xyz=spec.get("target_size_xyz"),
        target_height_m=float(spec.get("target_height_m", 1.0)),
        voxel_size=float(spec.get("voxel_size", 0.025)),
        max_voxels=int(spec.get("max_voxels", DEFAULT_MAX_VOXELS)),
        auto_align=bool(spec.get("auto_align", True)),
        smooth_iterations=int(spec.get("smooth_iterations", 1)),
        decimate_ratio=None if spec.get("decimate_ratio") is None else float(spec["decimate_ratio"]),
        bpy_mod=bpy,
    )

    if spec.get("relief_maps"):
        obj = bpy.data.objects.get(report["object_name"])
        if obj is not None:
            proj_rep = project_relief_onto_mesh(
                obj,
                spec["relief_maps"],
                strength_m=float(spec.get("relief_strength_m", 0.04)),
                mid_level=float(spec.get("relief_mid_level", 0.5)),
                bpy_mod=bpy,
            )
            report["relief_projection"] = proj_rep

    saved_blend = save_atomic_compressed_blend(out_blend, bpy_mod=bpy)
    report["out_blend"] = str(saved_blend)

    if out_glb is not None:
        glb_target = Path(out_glb).resolve()
        glb_target.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_target),
            export_format="GLB",
            export_apply=True,
            use_selection=False,
            use_visible=True,
        )
        if not glb_target.is_file() or glb_target.stat().st_size <= 0:
            raise RuntimeError(f"GLB export failed or produced empty file: {glb_target}")
        report["out_glb"] = str(glb_target)

    return report


def cmd_reconstruct_relief(
    spec_json: str | Path | dict[str, Any],
    out_blend: str | Path,
    *,
    out_glb: str | Path | None = None,
) -> dict[str, Any]:
    """Build a watertight manifold 3D heightfield relief mesh from a 2D height/depth image."""
    import bpy  # type: ignore

    from .compat.compat_53 import disable_auto_run_scripts, save_atomic_compressed_blend
    from .geometry.reconstruct import DEFAULT_MAX_RELIEF_CELLS, reconstruct_heightfield_relief

    spec = _load_json_spec(spec_json)
    if "height_image_path" not in spec:
        raise ValueError("reconstruct-relief spec requires 'height_image_path'")

    disable_auto_run_scripts(bpy)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    sr = spec.get("sample_resolution", (128, 128))
    report = reconstruct_heightfield_relief(
        spec["height_image_path"],
        name=str(spec.get("name", "HeightfieldRelief")),
        width_m=float(spec.get("width_m", 1.0)),
        height_m=None if spec.get("height_m") is None else float(spec["height_m"]),
        relief_depth_m=float(spec.get("relief_depth_m", 0.08)),
        base_thickness_m=float(spec.get("base_thickness_m", 0.02)),
        double_sided=bool(spec.get("double_sided", False)),
        alpha_mask_path=spec.get("alpha_mask_path"),
        alpha_threshold=float(spec.get("alpha_threshold", 0.5)),
        sample_resolution=(int(sr[0]), int(sr[1])),
        max_grid_cells=int(spec.get("max_grid_cells", DEFAULT_MAX_RELIEF_CELLS)),
        normalize_height=bool(spec.get("normalize_height", True)),
        invert_height=bool(spec.get("invert_height", False)),
        smooth_passes=int(spec.get("smooth_passes", 0)),
        orientation=str(spec.get("orientation", "XY")),
        bpy_mod=bpy,
    )

    saved_blend = save_atomic_compressed_blend(out_blend, bpy_mod=bpy)
    report["out_blend"] = str(saved_blend)

    if out_glb is not None:
        glb_target = Path(out_glb).resolve()
        glb_target.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_target),
            export_format="GLB",
            export_apply=True,
            use_selection=False,
            use_visible=True,
        )
        if not glb_target.is_file() or glb_target.stat().st_size <= 0:
            raise RuntimeError(f"GLB export failed or produced empty file: {glb_target}")
        report["out_glb"] = str(glb_target)

    return report


def cmd_build_extension(
    out_zip: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build and validate the Blender Extension .zip package."""
    root = Path(repo_root).resolve() if repo_root else REPO_ROOT
    return build_blender_extension_zip(root, out_zip, verify_import=True, python_executable=sys.executable)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m omniforge_core.cli",
        description="OmniForge unified CLI facade (Blender 5.3.1)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Select playbook and initialize .forge/ session")
    p_init.add_argument("--workspace", required=True)
    p_init.add_argument("--task", required=True)
    p_init.add_argument("--playbook", default=None)

    p_ctx = sub.add_parser("context", help="Build Stage 1 / Stage 2 AI context")
    p_ctx.add_argument("--workspace", required=True)
    p_ctx.add_argument("--stage", required=True, choices=list(STAGE_ORDER))
    p_ctx.add_argument("--cartridge", default=None)

    p_run = sub.add_parser("run-stage", help="Execute a Stage-Gate stage")
    p_run.add_argument("--workspace", required=True)
    p_run.add_argument("--stage", required=True, choices=list(STAGE_ORDER))
    p_run.add_argument("--steps-json", required=True)
    p_run.add_argument("--blend", default=None)
    p_run.add_argument("--out-blend", default=None)
    p_run.add_argument("--out-glb", default=None)
    p_run.add_argument("--vlm-verdict", default=None)
    p_run.add_argument("--render-engine", default="WORKBENCH", choices=["WORKBENCH", "CYCLES", "BLENDER_WORKBENCH"])
    p_run.add_argument("--vm-strict", action="store_true")

    p_status = sub.add_parser("status", help="Show 5-stage FSM, job manifest, and approval gate status")
    p_status.add_argument("--workspace", required=True)

    p_approve = sub.add_parser("approve", help="Approve or reject .forge/approval_gate.json")
    p_approve.add_argument("--workspace", required=True)
    p_approve.add_argument("--decision", required=True, choices=["approved", "rejected"])
    p_approve.add_argument("--note", default=None)

    p_def = sub.add_parser("execute-deferred", help="Execute deferred GPU jobs from job_manifest.json")
    p_def.add_argument("--workspace", required=True)
    p_def.add_argument("--host", default="gpu_host")
    p_def.add_argument("--device", default="AUTO", choices=["AUTO", "CPU", "GPU"])
    p_def.add_argument("--out-blend", default=None)

    p_batch = sub.add_parser("run-batch", help="Run batch_map generation over a CSV/JSON variants table")
    p_batch.add_argument("--workspace", required=True)
    p_batch.add_argument("--cartridge", required=True)
    p_batch.add_argument("--variants", required=True)
    p_batch.add_argument("--out-dir", default=None)
    p_batch.add_argument("--base-params-json", default=None)
    p_batch.add_argument("--sample-previews", type=int, default=3)
    p_batch.add_argument("--no-glb", action="store_true")
    p_batch.add_argument("--prefix", default="batch")
    p_batch.add_argument("--render-engine", default="WORKBENCH", choices=["WORKBENCH", "CYCLES", "BLENDER_WORKBENCH"])

    p_pbr = sub.add_parser("forge-pbr", help="Synthesize seamless PBR maps and/or alpha cutout from a 2D image")
    p_pbr.add_argument("--image", required=True)
    p_pbr.add_argument("--out-dir", required=True)
    p_pbr.add_argument("--mode", default="pbr", choices=["pbr", "alpha_cutout", "both"])
    p_pbr.add_argument("--no-tileable", action="store_true")
    p_pbr.add_argument("--normal-strength", type=float, default=2.0)
    p_pbr.add_argument("--roughness-min", type=float, default=0.25)
    p_pbr.add_argument("--roughness-max", type=float, default=0.85)
    p_pbr.add_argument("--invert-roughness", action="store_true")
    p_pbr.add_argument("--threshold", type=float, default=0.14)
    p_pbr.add_argument("--feather", type=float, default=0.05)
    p_pbr.add_argument("--no-despill", action="store_true")

    p_cm = sub.add_parser("inspect-clay-macro", help="Render clay_4view and/or macro_crops inspection views")
    p_cm.add_argument("--workspace", required=True)
    p_cm.add_argument("--mode", default="clay_4view", choices=["clay_4view", "macro_crops", "both"])
    p_cm.add_argument("--blend", default=None)
    p_cm.add_argument("--out-dir", default=None)
    p_cm.add_argument("--render-engine", default="WORKBENCH", choices=["WORKBENCH", "CYCLES", "BLENDER_WORKBENCH"])
    p_cm.add_argument("--resolution", type=int, default=384)
    p_cm.add_argument("--samples", type=int, default=16)
    p_cm.add_argument("--focus-object", action="append", default=None)
    p_cm.add_argument("--no-contact-sheet", action="store_true")

    p_dinit = sub.add_parser("director-init", help="Register a SceneBlueprint JSON in SceneDirector")
    p_dinit.add_argument("--workspace", required=True)
    p_dinit.add_argument("--blueprint-json", required=True)
    p_dinit.add_argument("--repo-root", default=None)

    p_dgb = sub.add_parser("director-greybox", help="Build and inspect Greybox layout from registered blueprint")
    p_dgb.add_argument("--workspace", required=True)
    p_dgb.add_argument("--vlm-verdict", default=None)
    p_dgb.add_argument("--render-engine", default="WORKBENCH", choices=["WORKBENCH", "CYCLES", "BLENDER_WORKBENCH"])
    p_dgb.add_argument("--resolution", type=int, default=384)
    p_dgb.add_argument("--samples", type=int, default=16)
    p_dgb.add_argument("--repo-root", default=None)

    p_dstat = sub.add_parser("director-status", help="Show SceneDirector macro-phase status and BOM registry")
    p_dstat.add_argument("--workspace", required=True)
    p_dstat.add_argument("--repo-root", default=None)

    p_dbom = sub.add_parser("director-bom-order", help="Return bottom-up post-order BOM build order")
    p_dbom.add_argument("--workspace", required=True)
    p_dbom.add_argument("--repo-root", default=None)

    p_esearch = sub.add_parser("ext-search", help="Search Blender Extensions API v1 for 5.3.1-compatible extensions")
    p_esearch.add_argument("--query", required=True)
    p_esearch.add_argument("--cache-dir", default=None)
    p_esearch.add_argument("--api-base-url", default=None)
    p_esearch.add_argument("--ext-type", default="add-on")
    p_esearch.add_argument("--blender-version", default="5.3.1")
    p_esearch.add_argument("--limit", type=int, default=10)

    p_einsp = sub.add_parser("ext-inspect", help="Pure-AST static introspection of a Blender Extension ZIP")
    p_einsp.add_argument("--zip", required=True)

    p_esmoke = sub.add_parser("ext-smoke", help="Isolated Blender 5.3.1 quarantine smoke test for an Extension ZIP")
    p_esmoke.add_argument("--zip", required=True)
    p_esmoke.add_argument("--workspace", required=True)
    p_esmoke.add_argument("--operator", default=None)
    p_esmoke.add_argument("--operator-kwargs-json", default=None)
    p_esmoke.add_argument("--no-auto-patch-53", action="store_true")
    p_esmoke.add_argument("--timeout-sec", type=float, default=30.0)

    p_sdf = sub.add_parser("sdf-build", help="Build a mesh from a declarative volumetric SDF CSG JSON spec")
    p_sdf.add_argument("--spec-json", required=True)
    p_sdf.add_argument("--out-blend", required=True)
    p_sdf.add_argument("--out-glb", default=None)
    p_sdf.add_argument("--name", default=None)
    p_sdf.add_argument("--voxel-size", type=float, default=None)
    p_sdf.add_argument("--max-voxels", type=int, default=None)

    p_growth = sub.add_parser("growth-build", help="Build a 3D Space Colonization curve/mesh from JSON spec")
    p_growth.add_argument("--spec-json", required=True)
    p_growth.add_argument("--out-blend", required=True)
    p_growth.add_argument("--in-blend", default=None)
    p_growth.add_argument("--out-glb", default=None)

    p_scatter = sub.add_parser("scatter-build", help="Scatter instances over surface fields from JSON spec")
    p_scatter.add_argument("--spec-json", required=True)
    p_scatter.add_argument("--in-blend", required=True)
    p_scatter.add_argument("--out-blend", required=True)
    p_scatter.add_argument("--out-glb", default=None)

    p_rhull = sub.add_parser("reconstruct-hull", help="Reconstruct a watertight 3D mesh from multi-view 2D silhouettes")
    p_rhull.add_argument("--spec-json", required=True)
    p_rhull.add_argument("--out-blend", required=True)
    p_rhull.add_argument("--out-glb", default=None)

    p_rrel = sub.add_parser("reconstruct-relief", help="Reconstruct a watertight 3D relief mesh from a 2D heightmap")
    p_rrel.add_argument("--spec-json", required=True)
    p_rrel.add_argument("--out-blend", required=True)
    p_rrel.add_argument("--out-glb", default=None)

    p_ext = sub.add_parser("build-extension", help="Build and validate Blender Extension .zip")
    p_ext.add_argument("--out", required=True)
    p_ext.add_argument("--repo-root", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    sys.stdout.flush()
    orig_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    json_out = os.fdopen(orig_stdout_fd, "w", encoding="utf-8")

    try:
        if args.command == "init":
            res = cmd_init(args.workspace, args.task, playbook_id=args.playbook)
        elif args.command == "context":
            res = cmd_context(args.workspace, args.stage, cartridge=args.cartridge)
        elif args.command == "run-stage":
            steps_raw = json.loads(Path(args.steps_json).read_text(encoding="utf-8"))
            if not isinstance(steps_raw, list):
                raise ValueError("--steps-json must contain a JSON array of step specs")
            res = cmd_run_stage(
                args.workspace,
                args.stage,
                steps_raw,
                blend_path=args.blend,
                out_blend=args.out_blend,
                out_glb=args.out_glb,
                vlm_verdict_path=args.vlm_verdict,
                render_engine=args.render_engine,
                vm_strict_mode=bool(args.vm_strict),
            )
        elif args.command == "status":
            res = cmd_status(args.workspace)
        elif args.command == "approve":
            res = cmd_approve(args.workspace, args.decision, note=args.note)
        elif args.command == "execute-deferred":
            res = cmd_execute_deferred(
                args.workspace,
                host=args.host,
                device_preference=args.device,
                out_blend=args.out_blend,
            )
        elif args.command == "run-batch":
            base_params = None
            if args.base_params_json:
                base_params = _load_json_spec(args.base_params_json)
            res = cmd_run_batch(
                args.workspace,
                args.cartridge,
                args.variants,
                output_dir=args.out_dir,
                base_params=base_params,
                sample_preview_count=args.sample_previews,
                export_glb=not bool(args.no_glb),
                step_prefix=args.prefix,
                render_engine=args.render_engine,
            )
        elif args.command == "forge-pbr":
            res = cmd_forge_pbr(
                args.image,
                args.out_dir,
                mode=args.mode,
                make_tileable=not bool(args.no_tileable),
                normal_strength=args.normal_strength,
                roughness_range=(args.roughness_min, args.roughness_max),
                invert_roughness=bool(args.invert_roughness),
                threshold=args.threshold,
                feather=args.feather,
                despill=not bool(args.no_despill),
            )
        elif args.command == "inspect-clay-macro":
            res = cmd_inspect_clay_macro(
                args.workspace,
                mode=args.mode,
                blend_path=args.blend,
                output_dir=args.out_dir,
                render_engine=args.render_engine,
                resolution=(args.resolution, args.resolution),
                samples=args.samples,
                focus_objects=args.focus_object,
                save_contact_sheet=not bool(args.no_contact_sheet),
            )
        elif args.command == "director-init":
            res = cmd_director_init(args.workspace, args.blueprint_json, repo_root=args.repo_root)
        elif args.command == "director-greybox":
            res = cmd_director_greybox(
                args.workspace,
                vlm_verdict_path=args.vlm_verdict,
                render_engine=args.render_engine,
                resolution=(args.resolution, args.resolution),
                samples=args.samples,
                repo_root=args.repo_root,
            )
        elif args.command == "director-status":
            res = cmd_director_status(args.workspace, repo_root=args.repo_root)
        elif args.command == "director-bom-order":
            res = cmd_director_bom_order(args.workspace, repo_root=args.repo_root)
        elif args.command == "ext-search":
            res = cmd_ext_search(
                args.query,
                cache_dir=args.cache_dir,
                api_base_url=args.api_base_url,
                ext_type=args.ext_type,
                blender_version=args.blender_version,
                limit=args.limit,
            )
        elif args.command == "ext-inspect":
            res = cmd_ext_inspect(args.zip)
        elif args.command == "ext-smoke":
            op_kwargs = None
            if args.operator_kwargs_json:
                op_kwargs = _load_json_spec(args.operator_kwargs_json)
            res = cmd_ext_smoke(
                args.zip,
                args.workspace,
                operator_idname=args.operator,
                operator_kwargs=op_kwargs,
                auto_patch_53=not bool(args.no_auto_patch_53),
                timeout_sec=args.timeout_sec,
            )
        elif args.command == "sdf-build":
            res = cmd_sdf_build(
                args.spec_json,
                args.out_blend,
                out_glb=args.out_glb,
                name=args.name,
                voxel_size=args.voxel_size,
                max_voxels=args.max_voxels,
            )
        elif args.command == "growth-build":
            res = cmd_growth_build(
                args.spec_json,
                args.out_blend,
                in_blend=args.in_blend,
                out_glb=args.out_glb,
            )
        elif args.command == "scatter-build":
            res = cmd_scatter_build(
                args.spec_json,
                args.in_blend,
                args.out_blend,
                out_glb=args.out_glb,
            )
        elif args.command == "reconstruct-hull":
            res = cmd_reconstruct_hull(
                args.spec_json,
                args.out_blend,
                out_glb=args.out_glb,
            )
        elif args.command == "reconstruct-relief":
            res = cmd_reconstruct_relief(
                args.spec_json,
                args.out_blend,
                out_glb=args.out_glb,
            )
        elif args.command == "build-extension":
            res = cmd_build_extension(args.out, repo_root=args.repo_root)
        else:
            raise ValueError(f"Unknown command: {args.command}")
    except Exception as exc:
        err_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        json_out.write(json.dumps(err_payload, indent=2, ensure_ascii=False) + "\n")
        json_out.flush()
        return 1
    else:
        json_out.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        json_out.flush()
        return 0 if res.get("ok", False) else 1
    finally:
        json_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
