"""Deterministic 5-stage Stage-Gate FSM harness with tool-gating and mechanical anti-slop checks.

Stages (strictly sequential, no skipping):
  1. PLAN_BUDGET        -> data_table only (scene budget, module manifest)
  2. BLOCKOUT           -> mesh/collection massing (overlap + grounding, no materials required)
  3. ASSEMBLY_DETAILING -> modular assembly (overlap + grounding + playbook anti-slop gates)
  4. LOOKDEV_LIGHTING   -> materials + lighting check + full-scene render_inspect (incl. eye_level) + VLM critic
  5. POLISH_EXPORT      -> assembled-scene .glb export + compressed .blend + SHA-256 manifest + Approval Gate contact sheet
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend
from ..qa.checks import (
    QAResult,
    SpatialQAConfig,
    _iter_referenced_meshes,
    check_mesh_or_collection,
)
from ..qa.contact_sheet import build_contact_sheet
from ..qa.render_inspect import (
    FinalRenderProfile,
    RenderInspectResult,
    apply_final_render_profile,
    render_inspect,
)
from ..qa.vlm_critic import (
    VLMCriticFn,
    VLMCritiqueVerdict,
    compute_images_sha256,
    heuristic_visual_critic,
    write_approval_gate,
)
from ..sandbox.worker import write_sha256_manifest
from .bake_pbr import bake_procedural_materials_for_glb
from .contracts import CartridgeContract, load_cartridge_contract
from .materials import deduplicate_materials
from .merge import remove_step_collection
from .playbooks import PlaybookSpec, STAGE_ORDER, StageGatePolicy, build_default_playbook
from .runner import ForgeRunner, StepExecutionReport, StepSpec


class StageGateViolationError(RuntimeError):
    """Raised when an agent attempts a disallowed socket/tool or skips a required stage."""

    def __init__(self, message: str, *, stage: str, step_id: str = "", reason: str = ""):
        super().__init__(message)
        self.stage = stage
        self.step_id = step_id
        self.reason = reason or message


@dataclass
class StageExecutionRecord:
    stage: str
    ok: bool
    step_reports: list[StepExecutionReport] = field(default_factory=list)
    gate_errors: tuple[str, ...] = ()
    gate_metrics: dict[str, Any] = field(default_factory=dict)
    inspect_result: RenderInspectResult | None = None
    vlm_verdict: VLMCritiqueVerdict | None = None
    contact_sheet_path: Path | None = None
    approval_gate_path: Path | None = None
    exported_glb_path: Path | None = None
    sha256_manifest_path: Path | None = None


def export_assembled_scene_glb(
    glb_path: str | Path,
    *,
    bake_procedural_pbr: bool = False,
    bake_resolution: int = 256,
    bake_samples: int = 8,
    bpy_mod=None,
) -> Path:
    """Export the full currently assembled scene to .glb, excluding collision_proxy and helper objects.

    - Deduplicates identical `.001`-`.999` materials before export.
    - When ``bake_procedural_pbr=True``, saves a temporary pre-bake snapshot, bakes procedural
      materials (Noise/Voronoi/Brick/Wave/Musgrave) to packed DIFFUSE/ROUGHNESS maps for glTF,
      exports `.glb`, and restores the pre-bake snapshot so the in-memory scene & `.blend` remain
      completely untouched (non-destructive).
    - Handles Collection-Instanced EMPTY objects by hiding non-render roles across all
      bpy.data.objects (including inside instanced asset collections) and exporting with use_visible=True.
    """
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    target = Path(glb_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    deduplicate_materials(bpy_mod=bpy_mod)

    if bake_procedural_pbr:
        with tempfile.TemporaryDirectory(prefix="omniforge_pre_bake_") as tmp_dir:
            pre_bake_snap = save_atomic_compressed_blend(
                Path(tmp_dir) / "pre_bake_snapshot.blend",
                bpy_mod=bpy_mod,
            )
            try:
                bake_procedural_materials_for_glb(
                    bake_resolution=bake_resolution,
                    samples=bake_samples,
                    bpy_mod=bpy_mod,
                )
                for obj in list(bpy_mod.data.objects):
                    if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
                        obj.hide_viewport = True
                        obj.hide_render = True
                if getattr(bpy_mod.context, "view_layer", None) is not None:
                    bpy_mod.context.view_layer.update()
                bpy_mod.ops.export_scene.gltf(
                    filepath=str(target),
                    export_format="GLB",
                    use_selection=False,
                    use_visible=True,
                )
            finally:
                bpy_mod.ops.wm.open_mainfile(filepath=str(pre_bake_snap))
                if getattr(bpy_mod.context, "view_layer", None) is not None:
                    bpy_mod.context.view_layer.update()
    else:
        hidden_prev: list[tuple[Any, bool, bool]] = []
        for obj in list(bpy_mod.data.objects):
            if obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
                hidden_prev.append((obj, bool(obj.hide_viewport), bool(obj.hide_render)))
                obj.hide_viewport = True
                obj.hide_render = True

        try:
            if getattr(bpy_mod.context, "view_layer", None) is not None:
                bpy_mod.context.view_layer.update()
            bpy_mod.ops.export_scene.gltf(
                filepath=str(target),
                export_format="GLB",
                use_selection=False,
                use_visible=True,
            )
        finally:
            for obj, prev_vp, prev_ren in hidden_prev:
                obj.hide_viewport = prev_vp
                obj.hide_render = prev_ren
            if getattr(bpy_mod.context, "view_layer", None) is not None:
                bpy_mod.context.view_layer.update()

    if not target.is_file() or target.stat().st_size <= 0:
        raise RuntimeError(f"Assembled scene GLB export failed or produced empty file: {target}")
    return target


def _has_scene_lighting(scene, scope_objects: list[Any]) -> tuple[bool, dict[str, Any]]:
    """Verify at least one active LIGHT (energy > 0) or World Sky/Background (strength > 0)."""
    all_objs = list(scene.objects) if scene is not None else list(scope_objects)
    light_names = [
        o.name
        for o in all_objs
        if o.type == "LIGHT" and o.data is not None and float(getattr(o.data, "energy", 0.0)) > 0.0
    ]

    world_lit = False
    world_info = "none"
    world = getattr(scene, "world", None) if scene is not None else None
    if world is not None:
        nt = getattr(world, "node_tree", None)
        if nt is not None:
            for node in nt.nodes:
                if node.bl_idname == "ShaderNodeTexSky":
                    world_lit = True
                    world_info = "ShaderNodeTexSky"
                    break
                if node.bl_idname == "ShaderNodeBackground":
                    strength_inp = node.inputs.get("Strength")
                    strength = float(strength_inp.default_value) if strength_inp is not None else 0.0
                    if strength > 0.0:
                        world_lit = True
                        world_info = f"ShaderNodeBackground(strength={strength:.2f})"
        else:
            col = getattr(world, "color", None)
            if col is not None and max(float(c) for c in col) > 0.0:
                world_lit = True
                world_info = "world.color"

    ok = bool(light_names) or world_lit
    return ok, {"light_count": len(light_names), "lights": light_names, "world_lighting": world_info}


def evaluate_stage_gates(
    stage: str,
    policy: StageGatePolicy,
    *,
    collection=None,
    scene=None,
    qa_result: QAResult | None = None,
    inspect_result: RenderInspectResult | None = None,
    vlm_verdict: VLMCritiqueVerdict | None = None,
) -> QAResult:
    """Evaluate mechanical anti-slop, lighting, and visual inspection gates for a stage."""
    errors: list[str] = []
    anti_slop = policy.anti_slop or {}

    if collection is not None:
        scope_objs = list(collection.all_objects)
    elif scene is not None:
        scope_objs = list(scene.objects)
    else:
        scope_objs = []

    inst_count = sum(
        1
        for o in scope_objs
        if o.get("forge_role", "render_primary") not in ("collision_proxy", "helper")
        and o.type == "EMPTY"
        and o.instance_type == "COLLECTION"
        and o.instance_collection is not None
    )
    has_geonodes = any(
        any(m.type == "NODES" for m in getattr(o, "modifiers", ()))
        for o in scope_objs
    )
    has_ground_plane = any(bool(o.get("forge_ground", False)) for o in scope_objs)

    # Compute unique meshes and total polys consistently with checks.py recursive helper
    if qa_result is not None and "unique_mesh_count" in qa_result.metrics:
        unique_mesh_count = int(qa_result.metrics["unique_mesh_count"])
        total_polys = int(qa_result.metrics.get("total_polys", 0))
    else:
        seen_meshes: set[str] = set()
        total_polys = 0
        for o in scope_objs:
            for _, mesh in _iter_referenced_meshes(o):
                seen_meshes.add(mesh.name)
                total_polys += len(mesh.polygons)
        unique_mesh_count = len(seen_meshes)

    # 1. Anti-slop: min_collection_instances (or GN alternative)
    min_inst = int(anti_slop.get("min_collection_instances", 0))
    allow_gn = bool(anti_slop.get("allow_geonodes_alternative", True))
    if min_inst > 0:
        if inst_count < min_inst and not (allow_gn and has_geonodes):
            errors.append(
                f"anti_slop[{stage}]: min_collection_instances failed "
                f"(found {inst_count} collection instances, geonodes={has_geonodes}, required >= {min_inst}); "
                "use modular Collection Instancing or Geometry Nodes instead of a monolithic mesh"
            )

    # 2. Anti-slop: min_unique_meshes
    min_unique = int(anti_slop.get("min_unique_meshes", 0))
    if min_unique > 0 and unique_mesh_count < min_unique:
        errors.append(
            f"anti_slop[{stage}]: min_unique_meshes failed "
            f"(found {unique_mesh_count} unique meshes, required >= {min_unique})"
        )

    # 3. Anti-slop: min_polys
    min_polys = int(anti_slop.get("min_polys", 0))
    if min_polys > 0 and total_polys < min_polys:
        errors.append(
            f"anti_slop[{stage}]: min_polys failed "
            f"(found {total_polys} polys, required >= {min_polys})"
        )

    # 4. Anti-slop: require_ground_plane
    if bool(anti_slop.get("require_ground_plane", False)) and not has_ground_plane:
        errors.append(
            f"anti_slop[{stage}]: require_ground_plane failed "
            "(no object tagged with forge_ground=True)"
        )

    # 5. Lighting gate
    lighting_metrics: dict[str, Any] = {}
    if bool(anti_slop.get("require_lighting", False)):
        lit_ok, lighting_metrics = _has_scene_lighting(scene, scope_objs)
        if not lit_ok:
            errors.append(
                f"anti_slop[{stage}]: require_lighting failed "
                "(scene has no LIGHT object with energy>0 and no active World Sky/Background)"
            )

    # 6. Mandatory render_inspect gate
    if bool(anti_slop.get("require_render_inspect", False)):
        if inspect_result is None or len(inspect_result.image_paths) == 0:
            errors.append(
                f"anti_slop[{stage}]: require_render_inspect failed (no rendered inspection views produced)"
            )

    # 6b. Optional clay_4view inspection gate
    if bool(anti_slop.get("require_clay_inspect", False)):
        has_clay = (
            inspect_result is not None
            and len(inspect_result.image_paths) > 0
            and (bool(getattr(inspect_result, "clay_override", False)) or "clay_4view" in str(inspect_result.mode))
        )
        if not has_clay:
            errors.append(
                f"anti_slop[{stage}]: require_clay_inspect failed (no clay_4view inspection views produced)"
            )

    # 7. Mandatory VLM critic gate
    if bool(anti_slop.get("require_vlm_critic", False)):
        if vlm_verdict is None:
            errors.append(f"anti_slop[{stage}]: require_vlm_critic failed (no VLM critic verdict)")
        elif not vlm_verdict.passed:
            errors.append(
                f"anti_slop[{stage}]: VLM critic rejected render ({vlm_verdict.severity}: {vlm_verdict.summary})"
            )

    return QAResult(
        passed=(len(errors) == 0),
        socket="stage_gate",
        errors=tuple(errors),
        metrics={
            "stage": stage,
            "collection_instances": inst_count,
            "has_geonodes": has_geonodes,
            "unique_mesh_count": unique_mesh_count,
            "total_polys": total_polys,
            "has_ground_plane": has_ground_plane,
            **lighting_metrics,
        },
    )


def _merge_spatial_qa(policy_sqa: SpatialQAConfig | None, step_sqa: SpatialQAConfig | None) -> SpatialQAConfig | None:
    """Merge playbook and step SpatialQAConfig, never allowing a step to weaken playbook thresholds."""
    if policy_sqa is None:
        return step_sqa
    if step_sqa is None:
        return policy_sqa
    step_gz = float(step_sqa.ground_z)
    policy_gz = float(policy_sqa.ground_z)
    effective_gz = step_gz if step_gz != 0.0 else policy_gz
    return SpatialQAConfig(
        check_overlap=bool(policy_sqa.check_overlap or step_sqa.check_overlap),
        overlap_epsilon=min(float(policy_sqa.overlap_epsilon), float(step_sqa.overlap_epsilon)),
        check_internal_overlap=bool(
            policy_sqa.check_internal_overlap or step_sqa.check_internal_overlap
        ),
        check_grounding=bool(policy_sqa.check_grounding or step_sqa.check_grounding),
        ground_z=effective_gz,
        ground_tolerance=min(float(policy_sqa.ground_tolerance), float(step_sqa.ground_tolerance)),
        max_penetration=min(float(policy_sqa.max_penetration), float(step_sqa.max_penetration)),
        check_materials=bool(policy_sqa.check_materials or step_sqa.check_materials),
    )


class StageGateMachine:
    """Deterministic 5-stage FSM governing tool-gating, stage transitions, and anti-slop enforcement."""

    def __init__(
        self,
        forge_dir: str | Path,
        playbook: PlaybookSpec | None = None,
        *,
        resume: bool = False,
    ):
        self.forge_dir = Path(forge_dir).resolve()
        self.forge_dir.mkdir(parents=True, exist_ok=True)
        self.playbook: PlaybookSpec = playbook or build_default_playbook()
        self.stage_statuses: dict[str, str] = {s: "PENDING" for s in STAGE_ORDER}
        self.stage_records: dict[str, StageExecutionRecord] = {}
        self._stage_collections: dict[str, list[str]] = {s: [] for s in STAGE_ORDER}
        self._stage_inspect_images: dict[str, list[Path]] = {s: [] for s in STAGE_ORDER}
        self.current_stage: str = STAGE_ORDER[0]
        if resume:
            self._load_persisted_state()
        self._persist_state()

    def _load_persisted_state(self) -> None:
        state_path = self.forge_dir / "stage_gate_state.json"
        if not state_path.is_file():
            return
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        saved_statuses = raw.get("stage_statuses", {})
        if isinstance(saved_statuses, dict):
            for st in STAGE_ORDER:
                if st in saved_statuses:
                    self.stage_statuses[st] = str(saved_statuses[st])
        cur = raw.get("current_stage")
        if cur in STAGE_ORDER:
            self.current_stage = str(cur)
        saved_cols = raw.get("stage_collections", {})
        if isinstance(saved_cols, dict):
            for st in STAGE_ORDER:
                if isinstance(saved_cols.get(st), list):
                    self._stage_collections[st] = [str(c) for c in saved_cols[st]]
        saved_imgs = raw.get("stage_inspect_images", {})
        if isinstance(saved_imgs, dict):
            for st in STAGE_ORDER:
                if isinstance(saved_imgs.get(st), list):
                    self._stage_inspect_images[st] = [Path(p) for p in saved_imgs[st]]

    @property
    def _collected_inspect_images(self) -> list[Path]:
        """Ordered list of inspection images from all currently valid PASSED stages."""
        imgs: list[Path] = []
        for st in STAGE_ORDER:
            imgs.extend(self._stage_inspect_images[st])
        return imgs

    def _persist_state(self) -> Path:
        state_path = self.forge_dir / "stage_gate_state.json"
        payload = {
            "schema_version": "1.0",
            "playbook_id": self.playbook.id,
            "playbook_name": self.playbook.name,
            "current_stage": self.current_stage,
            "stage_order": list(STAGE_ORDER),
            "stage_statuses": dict(self.stage_statuses),
            "stage_collections": {s: list(self._stage_collections[s]) for s in STAGE_ORDER},
            "stage_inspect_images": {
                s: [str(p) for p in self._stage_inspect_images[s]] for s in STAGE_ORDER
            },
            "updated_at": time.time(),
        }
        tmp = self.forge_dir / ".stage_gate_state.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(state_path)
        return state_path

    def validate_stage_transition(self, target_stage: str) -> StageGatePolicy:
        """Enforce strict sequential progression: stage N+1 requires stage 0..N to be PASSED."""
        if target_stage not in STAGE_ORDER:
            raise StageGateViolationError(
                f"Unknown stage {target_stage!r}; expected one of {STAGE_ORDER}",
                stage=target_stage,
                reason="unknown_stage",
            )
        idx = STAGE_ORDER.index(target_stage)
        for prev_stage in STAGE_ORDER[:idx]:
            if self.stage_statuses[prev_stage] != "PASSED":
                raise StageGateViolationError(
                    f"Cannot enter stage {target_stage!r}: prerequisite stage {prev_stage!r} "
                    f"has status {self.stage_statuses[prev_stage]!r} (must be 'PASSED').",
                    stage=target_stage,
                    reason=f"prerequisite_not_passed:{prev_stage}",
                )
        return self.playbook.policy_for(target_stage)

    def validate_step_allowed(
        self,
        stage: str,
        contract: CartridgeContract,
        step_id: str = "",
    ) -> None:
        """Tool-gating: reject disallowed cartridge sockets BEFORE launching any worker."""
        policy = self.playbook.policy_for(stage)
        if contract.output_socket not in policy.allowed_sockets:
            raise StageGateViolationError(
                f"Tool-gating violation in stage {stage!r} for step {step_id!r} "
                f"(cartridge={contract.id!r}): output_socket={contract.output_socket!r} is forbidden; "
                f"allowed sockets: {list(policy.allowed_sockets)}",
                stage=stage,
                step_id=step_id,
                reason=f"forbidden_socket:{contract.output_socket}",
            )

    def run_stage(
        self,
        stage: str,
        steps: list[StepSpec],
        *,
        runner: ForgeRunner,
        bpy_mod=None,
        on_repair: Callable[[StepSpec, int, str], dict[str, Any] | None] | None = None,
        vlm_critic: VLMCriticFn | None = None,
        inspect_mode: str | tuple[str, ...] | None = None,
        render_engine: str = "BLENDER_WORKBENCH",
        render_resolution: tuple[int, int] = (256, 256),
        render_samples: int = 16,
        save_final_blend_path: str | Path | None = None,
        export_scene_glb_path: str | Path | None = None,
        clear_previous_stage_collections: bool = False,
        emit_approval_gate: bool | None = None,
        final_render_profile: FinalRenderProfile | None = None,
        bake_procedural_pbr: bool = False,
        bake_resolution: int = 256,
        bake_samples: int = 8,
    ) -> StageExecutionRecord:
        """Execute one Stage-Gate stage with pre-worker tool-gating and post-step anti-slop checks."""
        # 1. Enforce sequential stage ordering (blocks skipping stages)
        policy = self.validate_stage_transition(stage)

        # 2. Enforce tool-gating BEFORE launching any subprocess worker
        contracts: dict[str, CartridgeContract] = {}
        for step in steps:
            contract = load_cartridge_contract(step.cartridge_dir)
            self.validate_step_allowed(stage, contract, step_id=step.step_id)
            contracts[step.step_id] = contract

        # 2b. Invalidate all subsequent stages (> k) whenever stage k is (re-)executed,
        # cleaning up later-stage Blender collections and stale inspection images
        stage_idx = STAGE_ORDER.index(stage)
        removed_later_cols = False
        for later_stage in STAGE_ORDER[stage_idx + 1 :]:
            if self.stage_statuses[later_stage] != "PENDING":
                self.stage_statuses[later_stage] = "PENDING"
                self.stage_records.pop(later_stage, None)
            if bpy_mod is not None and self._stage_collections[later_stage]:
                for col_name in list(self._stage_collections[later_stage]):
                    if remove_step_collection(col_name, bpy_mod=bpy_mod):
                        removed_later_cols = True
            self._stage_collections[later_stage] = []
            self._stage_inspect_images[later_stage] = []
        self._stage_inspect_images[stage] = []
        if removed_later_cols and bpy_mod is not None:
            purge_orphans(bpy_mod=bpy_mod)
        self.current_stage = stage
        self._persist_state()

        # 3. Apply stage-mandated QA / inspect policies onto StepSpecs
        enforced_steps: list[StepSpec] = []
        effective_critic = vlm_critic
        if stage == "LOOKDEV_LIGHTING" and effective_critic is None:
            effective_critic = heuristic_visual_critic

        for step in steps:
            c = contracts[step.step_id]
            new_sqa = step.spatial_qa
            new_inspect = step.render_inspect_mode
            new_cad = step.printable_cad_override or policy.printable_cad

            if c.output_socket in ("mesh", "collection"):
                new_sqa = _merge_spatial_qa(policy.spatial_qa, step.spatial_qa)
                if stage == "BLOCKOUT" and new_sqa is not None:
                    # BLOCKOUT never requires final materials
                    new_sqa = replace(new_sqa, check_materials=False)

            enforced_steps.append(
                replace(
                    step,
                    spatial_qa=new_sqa,
                    render_inspect_mode=new_inspect,
                    printable_cad_override=new_cad,
                )
            )

        # Create pre-stage snapshot so failed steps or anti-slop gates leave the scene clean
        pre_stage_snap = None
        if bpy_mod is not None and stage in ("BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING", "POLISH_EXPORT"):
            pre_stage_snap = runner.snapshots.create_snapshot(label=f"pre_stage_{stage.lower()}", bpy_mod=bpy_mod)

        # Clear temporary collections of replaced stages (e.g. BLOCKOUT) inside the pre_stage_snap transaction
        stages_to_clear: list[str] = list(policy.replaces_stages)
        if clear_previous_stage_collections:
            for prev_st in STAGE_ORDER[:stage_idx]:
                if prev_st not in stages_to_clear:
                    stages_to_clear.append(prev_st)

        if bpy_mod is not None and stages_to_clear:
            removed_any = False
            for st_to_clear in stages_to_clear:
                for col_name in list(self._stage_collections.get(st_to_clear, [])):
                    if remove_step_collection(col_name, bpy_mod=bpy_mod):
                        removed_any = True
            if removed_any:
                purge_orphans(bpy_mod=bpy_mod)

        # 4. Run DAG steps (if any)
        step_reports: list[StepExecutionReport] = []
        stage_inspect_images: list[Path] = []
        if enforced_steps:
            step_reports = runner.run_dag(
                enforced_steps,
                bpy_mod=bpy_mod,
                create_pre_snapshot=False,
                on_repair=on_repair,
                vlm_critic=effective_critic,
                stage_name=stage.lower(),
                emit_approval_gate=False,
                save_final_blend_path=None,
            )
            for rep in step_reports:
                if rep.inspect_result is not None:
                    stage_inspect_images.extend(rep.inspect_result.image_paths)

        steps_ok = all(r.ok for r in step_reports)
        if not steps_ok:
            if pre_stage_snap is not None and bpy_mod is not None:
                runner.snapshots.rollback(pre_stage_snap.snapshot_id, bpy_mod=bpy_mod)
            errs = tuple(r.error for r in step_reports if not r.ok and r.error)
            self.stage_statuses[stage] = "FAILED"
            self._persist_state()
            rec = StageExecutionRecord(stage=stage, ok=False, step_reports=step_reports, gate_errors=errs)
            self.stage_records[stage] = rec
            return rec

        # 5. Evaluate scene-level QA, render_inspect, VLM critic, and mechanical anti-slop gates
        stage_inspect: RenderInspectResult | None = next(
            (r.inspect_result for r in reversed(step_reports) if r.inspect_result is not None),
            None,
        )
        stage_vlm: VLMCritiqueVerdict | None = next(
            (r.vlm_verdict for r in reversed(step_reports) if r.vlm_verdict is not None),
            None,
        )
        scene = bpy_mod.context.scene if bpy_mod is not None else None
        scene_qa: QAResult | None = None

        if bpy_mod is not None and stage in ("BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING"):
            # Evaluate on full scene collection so cross-stage geometry is verified together
            scene_qa = check_mesh_or_collection(
                scene.collection,
                socket="collection",
                printable_cad=policy.printable_cad,
                spatial_qa=policy.spatial_qa,
            )

            # On LOOKDEV_LIGHTING, ALWAYS run final full-scene render_inspect after all stage steps
            if stage == "LOOKDEV_LIGHTING":
                mode_to_use = inspect_mode or policy.default_inspect_mode or "orbit_4view"
                inspect_dir = self.forge_dir / "exports" / "lookdev_lighting" / "inspect"
                lookdev_gz = float(policy.spatial_qa.ground_z) if policy.spatial_qa is not None else 0.0
                stage_inspect = render_inspect(
                    inspect_dir,
                    mode=mode_to_use,
                    engine=render_engine,
                    resolution=render_resolution,
                    samples=render_samples,
                    target_collection=None,
                    ground_z=lookdev_gz,
                    save_contact_sheet=(mode_to_use == "street_showcase"),
                    bpy_mod=bpy_mod,
                )
                stage_inspect_images.extend(stage_inspect.image_paths)
                vlm_state_path = self.forge_dir / "vlm_state.json"
                vlm_state = {
                    "step_id": "lookdev_lighting",
                    "stage": stage,
                    "image_paths": [str(p) for p in stage_inspect.image_paths],
                    "image_sha256": compute_images_sha256(stage_inspect.image_paths),
                    "updated_at": time.time(),
                }
                vlm_tmp = self.forge_dir / ".vlm_state.json.tmp"
                vlm_tmp.write_text(json.dumps(vlm_state, indent=2, ensure_ascii=False), encoding="utf-8")
                vlm_tmp.replace(vlm_state_path)
                assert effective_critic is not None
                stage_vlm = effective_critic(
                    "lookdev_lighting",
                    stage_inspect.image_paths,
                    f"LOOKDEV_LIGHTING visual check ({self.playbook.id})",
                )

        gate_errors: list[str] = []
        if scene_qa is not None and not scene_qa.passed:
            gate_errors.extend(scene_qa.errors)

        gate_res = evaluate_stage_gates(
            stage,
            policy,
            collection=scene.collection if scene is not None else None,
            scene=scene,
            qa_result=scene_qa,
            inspect_result=stage_inspect,
            vlm_verdict=stage_vlm,
        )
        if not gate_res.passed:
            gate_errors.extend(gate_res.errors)

        if stage == "POLISH_EXPORT":
            has_direct_export = bpy_mod is not None and (
                save_final_blend_path is not None or export_scene_glb_path is not None
            )
            if not enforced_steps and not has_direct_export:
                gate_errors.append(
                    "POLISH_EXPORT requires at least one export artifact "
                    "(non-empty steps, save_final_blend_path, or export_scene_glb_path)"
                )

        if gate_errors:
            if pre_stage_snap is not None and bpy_mod is not None:
                runner.snapshots.rollback(pre_stage_snap.snapshot_id, bpy_mod=bpy_mod)
            self.stage_statuses[stage] = "FAILED"
            self._persist_state()
            rec = StageExecutionRecord(
                stage=stage,
                ok=False,
                step_reports=step_reports,
                gate_errors=tuple(gate_errors),
                gate_metrics=gate_res.metrics,
                inspect_result=stage_inspect,
                vlm_verdict=stage_vlm,
            )
            self.stage_records[stage] = rec
            return rec

        # 6. Stage PASSED -> record owned collections & inspect images, update FSM state, and run POLISH_EXPORT deliverables
        merged_cols = [r.merge_result.collection_name for r in step_reports if r.merge_result is not None]
        if merged_cols:
            self._stage_collections[stage] = merged_cols
        self._stage_inspect_images[stage] = list(stage_inspect_images)

        self.stage_statuses[stage] = "PASSED"
        if stage_idx + 1 < len(STAGE_ORDER):
            self.current_stage = STAGE_ORDER[stage_idx + 1]
        self._persist_state()

        saved_blend_path: Path | None = None
        exported_glb_path: Path | None = None
        sha256_manifest_path: Path | None = None

        if stage == "POLISH_EXPORT" and bpy_mod is not None:
            if final_render_profile is not None:
                apply_final_render_profile(bpy_mod.context.scene, final_render_profile)
            if save_final_blend_path is not None:
                saved_blend_path = save_atomic_compressed_blend(save_final_blend_path, bpy_mod=bpy_mod)
            if export_scene_glb_path is not None:
                exported_glb_path = export_assembled_scene_glb(
                    export_scene_glb_path,
                    bake_procedural_pbr=bake_procedural_pbr,
                    bake_resolution=bake_resolution,
                    bake_samples=bake_samples,
                    bpy_mod=bpy_mod,
                )

        contact_sheet_path: Path | None = None
        approval_gate_path: Path | None = None
        should_emit_gate = (stage == "POLISH_EXPORT") if emit_approval_gate is None else bool(emit_approval_gate)
        if should_emit_gate:
            collected_images = self._collected_inspect_images
            if collected_images and bpy_mod is not None:
                # Use the latest 4 inspection views for a crisp 2x2 Approval Gate contact sheet
                sheet_views = collected_images[-4:]
                contact_sheet_path = build_contact_sheet(
                    sheet_views,
                    self.forge_dir / "exports" / f"{self.playbook.id}_approval_sheet.png",
                    cols=2,
                    bpy_mod=bpy_mod,
                )
            summaries = [
                {
                    "stage": s,
                    "ok": self.stage_statuses[s] == "PASSED",
                    "status": self.stage_statuses[s],
                }
                for s in STAGE_ORDER
            ]
            approval_gate_path = write_approval_gate(
                self.forge_dir,
                stage_name=f"{self.playbook.id}_{stage.lower()}",
                step_summaries=summaries,
                contact_sheet_path=contact_sheet_path,
            )

        if stage == "POLISH_EXPORT":
            artifact_files: list[Path] = []
            if saved_blend_path is not None and saved_blend_path.is_file():
                artifact_files.append(saved_blend_path.resolve())
            if exported_glb_path is not None and exported_glb_path.is_file():
                artifact_files.append(exported_glb_path.resolve())
            if contact_sheet_path is not None and contact_sheet_path.is_file():
                artifact_files.append(contact_sheet_path.resolve())
            if artifact_files:
                manifest_root = Path(os.path.commonpath([str(p.parent) for p in artifact_files])).resolve()
                sha256_manifest_path = write_sha256_manifest(manifest_root, artifact_files)

        rec = StageExecutionRecord(
            stage=stage,
            ok=True,
            step_reports=step_reports,
            gate_errors=(),
            gate_metrics=gate_res.metrics,
            inspect_result=stage_inspect,
            vlm_verdict=stage_vlm,
            contact_sheet_path=contact_sheet_path,
            approval_gate_path=approval_gate_path,
            exported_glb_path=exported_glb_path,
            sha256_manifest_path=sha256_manifest_path,
        )
        self.stage_records[stage] = rec
        return rec
