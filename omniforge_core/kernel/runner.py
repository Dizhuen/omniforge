"""DAG step runner with VM concurrency discipline (max_concurrent_heavy_workers=1),
guaranteed rollback on failure, repair loop for all 4 sockets, VLM visual critique,
strict GPU-offload enforcement, and Approval Gate emission.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..compat.compat_53 import (
    detect_cycles_compute_device,
    disable_auto_run_scripts,
    purge_orphans,
    save_atomic_compressed_blend,
)
from ..qa.checks import (
    QAResult,
    SpatialQAConfig,
    check_data_table,
    check_existing_asset_mutation,
    check_export_bundle,
    check_mesh_or_collection,
    check_objects_geometry,
    check_rig_animation,
    check_simulation_bake,
)
from ..qa.contact_sheet import build_contact_sheet
from ..qa.render_inspect import RenderInspectResult, render_inspect
from ..qa.vlm_critic import (
    VLMCriticFn,
    VLMCritiqueVerdict,
    write_approval_gate,
)
from ..sandbox.job_manifest import (
    JobEntry,
    classify_job,
    read_job_manifest,
    set_job_manifest_output_blend,
    update_job_manifest_entry,
    write_job_manifest,
)
from ..sandbox.worker import (
    DEFAULT_MAX_RSS_MIB,
    DEFAULT_TIMEOUT_SEC,
    WorkerResult,
    compute_sha256,
    run_cartridge_in_subprocess,
)
from .contracts import CartridgeContract, load_cartridge_contract
from .scoped_diff import capture_scene_digest, evaluate_scoped_diff
from .merge import MergeResult, merge_step_output, remove_step_collection
from .snapshot import SnapshotManager, SnapshotRecord

MAX_CIRCUIT_BREAKER_ATTEMPTS = 3
_HEAVY_WORKER_LOCK = threading.Semaphore(1)


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    cartridge_dir: Path
    params: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    seed: int = 0
    render_inspect_mode: str | tuple[str, ...] | None = None
    render_engine: str = "BLENDER_WORKBENCH"
    render_resolution: tuple[int, int] = (384, 384)
    estimated_scene_mib: float = 0.0
    required_table_keys: tuple[str, ...] = ()
    spatial_qa: SpatialQAConfig | None = None
    printable_cad_override: bool = False
    task_goal: str = ""
    target_refs: tuple[str, ...] = ()
    qa_profile: str | None = None
    require_action: bool | None = None


@dataclass
class StepExecutionReport:
    step_id: str
    ok: bool
    attempts: int
    worker_result: WorkerResult | None = None
    qa_result: QAResult | None = None
    merge_result: MergeResult | None = None
    inspect_result: RenderInspectResult | None = None
    vlm_verdict: VLMCritiqueVerdict | None = None
    needs_user_intervention: bool = False
    deferred_to_gpu_host: bool = False
    rolled_back_snapshot_id: str | None = None
    error: str = ""


def _topological_sort(steps: list[StepSpec]) -> list[StepSpec]:
    by_id = {s.step_id: s for s in steps}
    if len(by_id) != len(steps):
        raise ValueError("Duplicate step_id detected in DAG")

    visited: dict[str, int] = {}
    order: list[StepSpec] = []

    def dfs(sid: str) -> None:
        state = visited.get(sid, 0)
        if state == 1:
            raise ValueError(f"Cycle detected in DAG involving step {sid!r}")
        if state == 2:
            return
        visited[sid] = 1
        step = by_id[sid]
        for dep in step.depends_on:
            if dep not in by_id:
                raise KeyError(f"Step {sid!r} depends on unknown step {dep!r}")
            dfs(dep)
        visited[sid] = 2
        order.append(step)

    for s in steps:
        dfs(s.step_id)
    return order


class ForgeRunner:
    """Executes a DAG of OmniForge cartridges with isolation, QA, VLM loop, and rollback."""

    def __init__(
        self,
        forge_dir: str | Path,
        *,
        python_executable: str | None = None,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_rss_mib: float = DEFAULT_MAX_RSS_MIB,
        max_attempts: int = MAX_CIRCUIT_BREAKER_ATTEMPTS,
        use_bwrap: bool = False,
        vm_strict_mode: bool = False,
    ):
        self.forge_dir = Path(forge_dir).resolve()
        self.forge_dir.mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable
        self.timeout_sec = timeout_sec
        self.max_rss_mib = max_rss_mib
        self.max_attempts = max(1, min(int(max_attempts), MAX_CIRCUIT_BREAKER_ATTEMPTS))
        self.use_bwrap = bool(use_bwrap)
        self.vm_strict_mode = bool(vm_strict_mode)
        self.snapshots = SnapshotManager(self.forge_dir)

    def run_dag(
        self,
        steps: list[StepSpec],
        *,
        bpy_mod=None,
        create_pre_snapshot: bool = False,
        on_repair: Callable[[StepSpec, int, str], dict[str, Any] | None] | None = None,
        vlm_critic: VLMCriticFn | None = None,
        stage_name: str = "stage_run",
        emit_approval_gate: bool = True,
        save_final_blend_path: str | Path | None = None,
    ) -> list[StepExecutionReport]:
        """Execute steps in topological order, strictly 1 heavy worker at a time."""
        ordered = _topological_sort(steps)
        contracts: dict[str, CartridgeContract] = {
            s.step_id: load_cartridge_contract(s.cartridge_dir) for s in ordered
        }

        job_entries_by_id: dict[str, JobEntry] = {
            s.step_id: classify_job(
                s.step_id,
                contracts[s.step_id],
                estimated_scene_mib=s.estimated_scene_mib,
                cartridge_path=s.cartridge_dir,
                params=s.params,
                seed=s.seed,
                status="planned",
            )
            for s in ordered
        }
        write_job_manifest(
            self.forge_dir,
            [job_entries_by_id[s.step_id] for s in ordered],
            max_concurrent_heavy_workers=1,
        )

        if create_pre_snapshot and bpy_mod is not None:
            self.snapshots.create_snapshot(label="pre_dag", bpy_mod=bpy_mod)

        reports: list[StepExecutionReport] = []
        scene_metadata: dict[str, Any] = {"completed_steps": []}
        all_inspect_images: list[Path] = []
        all_succeeded = True

        for step in ordered:
            job_entry = job_entries_by_id[step.step_id]
            if self.vm_strict_mode and job_entry.target_host == "gpu_host":
                deferred_blend: Path | None = None
                if bpy_mod is not None:
                    deferred_blend = save_atomic_compressed_blend(
                        self.forge_dir / "snapshots" / f"deferred_input_{step.step_id}.blend",
                        bpy_mod=bpy_mod,
                    )
                update_job_manifest_entry(
                    self.forge_dir,
                    step.step_id,
                    {
                        "status": "deferred_to_gpu_host",
                        "input_blend": str(deferred_blend) if deferred_blend is not None else None,
                    },
                )
                rep = StepExecutionReport(
                    step_id=step.step_id,
                    ok=False,
                    attempts=0,
                    needs_user_intervention=False,
                    deferred_to_gpu_host=True,
                    error=f"Deferred to gpu_host per job_manifest policy ({job_entry.reason})",
                )
                reports.append(rep)
                all_succeeded = False
                break

            contract = contracts[step.step_id]
            report = self._run_single_step(
                step,
                contract,
                scene_metadata=scene_metadata,
                bpy_mod=bpy_mod,
                on_repair=on_repair,
                vlm_critic=vlm_critic,
            )
            reports.append(report)
            if report.inspect_result is not None:
                all_inspect_images.extend(report.inspect_result.image_paths)
            if not report.ok:
                update_job_manifest_entry(
                    self.forge_dir,
                    step.step_id,
                    {"status": "failed", "error": report.error or "Step failed"},
                )
                all_succeeded = False
                break
            update_job_manifest_entry(
                self.forge_dir,
                step.step_id,
                {"status": "completed", "error": None},
            )
            scene_metadata["completed_steps"].append(step.step_id)

        if all_succeeded and save_final_blend_path is not None and bpy_mod is not None:
            save_atomic_compressed_blend(save_final_blend_path, bpy_mod=bpy_mod)

        if emit_approval_gate:
            contact_sheet_path: Path | None = None
            if all_inspect_images and bpy_mod is not None:
                contact_sheet_path = build_contact_sheet(
                    all_inspect_images,
                    self.forge_dir / "exports" / f"{stage_name}_approval_sheet.png",
                    cols=2,
                    bpy_mod=bpy_mod,
                )
            step_summaries = [
                {
                    "step_id": r.step_id,
                    "ok": r.ok,
                    "attempts": r.attempts,
                    "deferred_to_gpu_host": r.deferred_to_gpu_host,
                    "vlm_severity": r.vlm_verdict.severity if r.vlm_verdict else None,
                    "vlm_summary": r.vlm_verdict.summary if r.vlm_verdict else None,
                    "error": r.error or None,
                }
                for r in reports
            ]
            write_approval_gate(
                self.forge_dir,
                stage_name=stage_name,
                step_summaries=step_summaries,
                contact_sheet_path=contact_sheet_path,
            )

        return reports

    def _attempt_repair(
        self,
        step: StepSpec,
        attempt: int,
        error_text: str,
        params: dict[str, Any],
        on_repair: Callable[[StepSpec, int, str], dict[str, Any] | None] | None,
    ) -> dict[str, Any]:
        if attempt < self.max_attempts and on_repair is not None:
            updated = on_repair(step, attempt, error_text)
            if updated is not None:
                return dict(updated)
        return params

    def _run_single_step(
        self,
        step: StepSpec,
        contract: CartridgeContract,
        *,
        scene_metadata: dict[str, Any],
        bpy_mod=None,
        on_repair: Callable[[StepSpec, int, str], dict[str, Any] | None] | None = None,
        vlm_critic: VLMCriticFn | None = None,
    ) -> StepExecutionReport:
        params = dict(step.params)
        last_error = ""
        last_worker: WorkerResult | None = None
        last_qa: QAResult | None = None
        last_inspect: RenderInspectResult | None = None
        last_vlm: VLMCritiqueVerdict | None = None

        effective_target_refs = tuple(step.target_refs) or tuple(contract.target_refs)
        effective_qa_profile = step.qa_profile or contract.qa_profile
        is_scoped_edit = bool(effective_target_refs)

        mutates_scene = (
            contract.output_socket in ("mesh", "collection", "export_bundle", "armature")
            or is_scoped_edit
        )
        pre_step_snap: SnapshotRecord | None = None
        before_digest: dict[str, dict[str, Any]] | None = None
        if mutates_scene:
            if bpy_mod is None and (
                contract.output_socket in ("mesh", "collection", "armature") or is_scoped_edit
            ):
                import bpy as bpy_mod  # type: ignore
            if bpy_mod is not None:
                if is_scoped_edit:
                    before_digest = capture_scene_digest(bpy_mod=bpy_mod)
                pre_step_snap = self.snapshots.create_snapshot(
                    label=f"pre_step_{step.step_id}",
                    bpy_mod=bpy_mod,
                )

        owned_col_name = f"forge::step::{step.step_id}"
        rolled_back_id: str | None = None

        def _rollback_step_scene() -> str | None:
            if bpy_mod is None:
                return None
            if pre_step_snap is not None:
                self.snapshots.rollback(pre_step_snap.snapshot_id, bpy_mod=bpy_mod)
                return pre_step_snap.snapshot_id
            remove_step_collection(owned_col_name, bpy_mod=bpy_mod)
            purge_orphans(bpy_mod=bpy_mod)
            return None

        for attempt in range(1, self.max_attempts + 1):
            rolled_back_id = None
            with _HEAVY_WORKER_LOCK:
                wres = run_cartridge_in_subprocess(
                    step_id=step.step_id,
                    cartridge_dir=step.cartridge_dir,
                    params=params,
                    forge_dir=self.forge_dir,
                    seed=step.seed,
                    scene_metadata=scene_metadata,
                    python_executable=self.python_executable,
                    timeout_sec=self.timeout_sec,
                    max_rss_mib=self.max_rss_mib,
                    use_bwrap=self.use_bwrap,
                    input_blend=pre_step_snap.path if (is_scoped_edit and pre_step_snap is not None) else None,
                    target_refs=effective_target_refs,
                )
            last_worker = wres

            if not wres.ok:
                last_error = wres.error or "Worker execution failed"
                params = self._attempt_repair(
                    step, attempt, wres.traceback_text or last_error, params, on_repair
                )
                continue

            merge_res: MergeResult | None = None
            inspect_res: RenderInspectResult | None = None
            vlm_verdict: VLMCritiqueVerdict | None = None

            if is_scoped_edit:
                assert bpy_mod is not None
                assert wres.step_blend_path is not None
                assert before_digest is not None
                disable_auto_run_scripts(bpy_mod)
                bpy_mod.ops.wm.open_mainfile(
                    filepath=str(wres.step_blend_path),
                    load_ui=False,
                    use_scripts=False,
                )
                disable_auto_run_scripts(bpy_mod)
                after_digest = capture_scene_digest(bpy_mod=bpy_mod)
                owned_col = bpy_mod.data.collections.get(owned_col_name)
                allowed_new = (
                    [o.name for o in owned_col.all_objects if o.name not in before_digest]
                    if owned_col is not None
                    else []
                )
                diff_report = evaluate_scoped_diff(
                    before_digest,
                    after_digest,
                    target_refs=effective_target_refs,
                    allowed_new_objects=allowed_new,
                )
                qa_res = check_existing_asset_mutation(
                    diff_report,
                    target_refs=effective_target_refs,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    rolled_back_id = _rollback_step_scene()
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue

                # Geometric QA on mutated target objects (and any allowed new objects)
                check_names = list(dict.fromkeys([*diff_report.mutated_targets, *allowed_new]))
                target_objs = [
                    bpy_mod.data.objects[name]
                    for name in check_names
                    if name in bpy_mod.data.objects
                ]
                geom_qa = check_objects_geometry(
                    target_objs,
                    socket=contract.output_socket,
                    printable_cad=bool(contract.printable_cad or step.printable_cad_override),
                    spatial_qa=step.spatial_qa,
                )
                if not geom_qa.passed:
                    last_qa = geom_qa
                    last_error = "; ".join(geom_qa.errors)
                    rolled_back_id = _rollback_step_scene()
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue

                last_qa = QAResult(
                    passed=True,
                    socket=qa_res.socket,
                    warnings=qa_res.warnings + geom_qa.warnings,
                    metrics={**qa_res.metrics, "geometry_qa": geom_qa.metrics},
                )

                if step.render_inspect_mode:
                    inspect_dir = self.forge_dir / "exports" / step.step_id / f"inspect_a{attempt}"
                    inspect_res = render_inspect(
                        inspect_dir,
                        mode=step.render_inspect_mode,
                        engine=step.render_engine,
                        resolution=step.render_resolution,
                        target_collection=None,
                        bpy_mod=bpy_mod,
                    )
                    last_inspect = inspect_res
                    if vlm_critic is not None:
                        vlm_verdict = vlm_critic(
                            step.step_id,
                            inspect_res.image_paths,
                            step.task_goal or contract.description,
                        )
                        last_vlm = vlm_verdict
                        if not vlm_verdict.passed:
                            last_error = vlm_verdict.to_feedback_text()
                            rolled_back_id = _rollback_step_scene()
                            params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                            continue

            elif contract.output_socket == "armature":
                assert bpy_mod is not None
                assert wres.step_blend_path is not None
                merge_res = merge_step_output(
                    step_id=step.step_id,
                    step_blend_path=wres.step_blend_path,
                    owned_collection_name=wres.owned_collection,
                    link=False,
                    bpy_mod=bpy_mod,
                )
                col = bpy_mod.data.collections.get(merge_res.collection_name)
                if step.require_action is not None:
                    effective_require_action = bool(step.require_action)
                elif effective_qa_profile == "rig_static":
                    effective_require_action = False
                else:
                    effective_require_action = effective_qa_profile == "rig_animation"
                qa_res = check_rig_animation(
                    col,
                    require_action=effective_require_action,
                    bpy_mod=bpy_mod,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    rolled_back_id = _rollback_step_scene()
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue

            elif contract.output_socket in ("mesh", "collection"):
                assert bpy_mod is not None
                assert wres.step_blend_path is not None
                merge_res = merge_step_output(
                    step_id=step.step_id,
                    step_blend_path=wres.step_blend_path,
                    owned_collection_name=wres.owned_collection,
                    link=False,
                    bpy_mod=bpy_mod,
                )
                col = bpy_mod.data.collections.get(merge_res.collection_name)
                qa_res = check_mesh_or_collection(
                    col,
                    socket=contract.output_socket,
                    printable_cad=bool(contract.printable_cad or step.printable_cad_override),
                    spatial_qa=step.spatial_qa,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    rolled_back_id = _rollback_step_scene()
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue

                if effective_qa_profile == "simulation_bake":
                    sim_data: dict[str, Any] | None = None
                    sim_path_raw = wres.extra.get("sim_metrics_path")
                    if sim_path_raw and Path(str(sim_path_raw)).is_file():
                        sim_data = json.loads(Path(str(sim_path_raw)).read_text(encoding="utf-8"))
                    elif wres.export_dir is not None and (wres.export_dir / "sim_metrics.json").is_file():
                        sim_data = json.loads((wres.export_dir / "sim_metrics.json").read_text(encoding="utf-8"))
                    elif isinstance(wres.extra.get("sim_metrics"), dict):
                        sim_data = dict(wres.extra["sim_metrics"])
                    elif col is not None and "forge_sim_metrics" in col:
                        raw_prop = col["forge_sim_metrics"]
                        if isinstance(raw_prop, str):
                            sim_data = json.loads(raw_prop)
                        elif isinstance(raw_prop, dict):
                            sim_data = dict(raw_prop)

                    if sim_data is None:
                        sim_qa = QAResult(
                            passed=False,
                            socket=contract.output_socket,
                            errors=(
                                "simulation_bake QA profile requires simulation metrics "
                                "(sim_metrics.json, worker return verts_start/verts_end, or collection['forge_sim_metrics'])",
                            ),
                        )
                    elif "verts_start" in sim_data and "verts_end" in sim_data:
                        sim_qa = check_simulation_bake(
                            sim_data["verts_start"],
                            sim_data["verts_end"],
                            min_displacement=float(sim_data.get("min_displacement", 1e-3)),
                        )
                    else:
                        min_disp = float(sim_data.get("min_displacement", 1e-3))
                        max_disp = float(sim_data.get("max_displacement_m", sim_data.get("max_displacement", 0.0)))
                        has_nan = bool(sim_data.get("has_nan", False))
                        sim_errs: list[str] = []
                        if has_nan:
                            sim_errs.append("Simulation bake produced NaN/Inf vertex coordinates")
                        if not has_nan and max_disp < min_disp:
                            sim_errs.append(
                                f"Simulation bake has negligible deformation (max_displacement={max_disp:.6f}m < {min_disp}m)"
                            )
                        sim_qa = QAResult(
                            passed=(len(sim_errs) == 0),
                            socket=contract.output_socket,
                            errors=tuple(sim_errs),
                            metrics={"max_displacement_m": max_disp, "has_nan": has_nan},
                        )

                    if not sim_qa.passed:
                        last_qa = sim_qa
                        last_error = "; ".join(sim_qa.errors)
                        rolled_back_id = _rollback_step_scene()
                        params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                        continue
                    last_qa = QAResult(
                        passed=True,
                        socket=qa_res.socket,
                        warnings=qa_res.warnings + sim_qa.warnings,
                        metrics={**qa_res.metrics, "simulation_bake": sim_qa.metrics},
                    )

                if step.render_inspect_mode:
                    inspect_dir = self.forge_dir / "exports" / step.step_id / f"inspect_a{attempt}"
                    inspect_res = render_inspect(
                        inspect_dir,
                        mode=step.render_inspect_mode,
                        engine=step.render_engine,
                        resolution=step.render_resolution,
                        target_collection=col,
                        bpy_mod=bpy_mod,
                    )
                    last_inspect = inspect_res
                    if vlm_critic is not None:
                        vlm_verdict = vlm_critic(
                            step.step_id,
                            inspect_res.image_paths,
                            step.task_goal or contract.description,
                        )
                        last_vlm = vlm_verdict
                        if not vlm_verdict.passed:
                            last_error = vlm_verdict.to_feedback_text()
                            rolled_back_id = _rollback_step_scene()
                            params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                            continue

            elif contract.output_socket == "data_table":
                assert wres.data_table_path is not None
                qa_res = check_data_table(
                    wres.data_table_path,
                    required_keys=step.required_table_keys,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue

            elif contract.output_socket == "export_bundle":
                assert wres.export_dir is not None
                qa_res = check_export_bundle(
                    wres.export_dir,
                    manifest_path=wres.sha256_manifest_path,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                    continue
                if wres.step_blend_path and wres.step_blend_path.is_file() and bpy_mod is not None:
                    merge_res = merge_step_output(
                        step_id=step.step_id,
                        step_blend_path=wres.step_blend_path,
                        owned_collection_name=wres.owned_collection,
                        link=False,
                        bpy_mod=bpy_mod,
                    )
                    if step.render_inspect_mode:
                        col = bpy_mod.data.collections.get(merge_res.collection_name)
                        inspect_dir = self.forge_dir / "exports" / step.step_id / f"inspect_a{attempt}"
                        inspect_res = render_inspect(
                            inspect_dir,
                            mode=step.render_inspect_mode,
                            engine=step.render_engine,
                            resolution=step.render_resolution,
                            target_collection=col,
                            bpy_mod=bpy_mod,
                        )
                        last_inspect = inspect_res
                        if vlm_critic is not None:
                            vlm_verdict = vlm_critic(
                                step.step_id,
                                inspect_res.image_paths,
                                step.task_goal or contract.description,
                            )
                            last_vlm = vlm_verdict
                            if not vlm_verdict.passed:
                                last_error = vlm_verdict.to_feedback_text()
                                rolled_back_id = _rollback_step_scene()
                                params = self._attempt_repair(step, attempt, last_error, params, on_repair)
                                continue

            return StepExecutionReport(
                step_id=step.step_id,
                ok=True,
                attempts=attempt,
                worker_result=wres,
                qa_result=last_qa,
                merge_result=merge_res,
                inspect_result=inspect_res,
                vlm_verdict=vlm_verdict,
                needs_user_intervention=False,
            )

        # All attempts failed -> guarantee clean scene state via pre_step snapshot rollback
        if bpy_mod is not None and rolled_back_id is None:
            rolled_back_id = _rollback_step_scene()

        return StepExecutionReport(
            step_id=step.step_id,
            ok=False,
            attempts=self.max_attempts,
            worker_result=last_worker,
            qa_result=last_qa,
            inspect_result=last_inspect,
            vlm_verdict=last_vlm,
            needs_user_intervention=True,
            rolled_back_snapshot_id=rolled_back_id,
            error=last_error,
        )


def _update_session_active_blend(forge_dir: Path, active_blend: Path) -> Path:
    """Atomically update .forge/session.json['active_blend'] via temp-file replace."""
    session_path = forge_dir / "session.json"
    if session_path.is_file():
        session = json.loads(session_path.read_text(encoding="utf-8"))
        if not isinstance(session, dict):
            session = {}
    else:
        session = {
            "schema_version": "1.0",
            "workspace": str(forge_dir.parent),
            "forge_dir": str(forge_dir),
            "created_at": time.time(),
        }
    session["active_blend"] = str(active_blend.resolve())
    session["updated_at"] = time.time()
    tmp = forge_dir / ".session.json.tmp"
    tmp.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(session_path)
    return session_path


def execute_deferred_gpu_jobs(
    workspace_dir: str | Path,
    *,
    device_preference: str = "AUTO",
    bpy_mod=None,
    python_executable: str | None = None,
    target_host: str = "gpu_host",
    out_blend_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all jobs marked ``deferred_to_gpu_host`` in ``.forge/job_manifest.json``.

    Detects the best available Cycles compute device via ``detect_cycles_compute_device``
    (OPTIX/CUDA/HIP/METAL/ONEAPI with safe CPU fallback), runs each deferred step via
    ``ForgeRunner(vm_strict_mode=False)``, merges its output into the Blender scene,
    atomically persists the merged ``.blend`` to disk, updates ``.forge/session.json['active_blend']``,
    and records ``output_blend`` in ``.forge/job_manifest.json``.
    """
    ws = Path(workspace_dir).resolve()
    forge_dir = (ws / ".forge") if (ws / ".forge" / "job_manifest.json").is_file() else ws
    manifest = read_job_manifest(forge_dir)
    if manifest is None:
        return {
            "ok": True,
            "executed_count": 0,
            "device_info": {"device": "CPU", "compute_device_type": "NONE", "devices": []},
            "output_blend": None,
            "results": [],
            "message": f"No job_manifest.json found in {forge_dir}",
        }

    deferred_jobs = [
        j
        for j in manifest.get("jobs", [])
        if j.get("status") == "deferred_to_gpu_host"
        and (not target_host or j.get("target_host") == target_host)
    ]

    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    pref = str(device_preference).upper()
    if pref not in ("AUTO", "CPU", "GPU"):
        raise ValueError(f"Unsupported device_preference {device_preference!r}; expected AUTO, CPU, or GPU")

    if pref == "CPU":
        device_info = {"device": "CPU", "compute_device_type": "NONE", "devices": []}
    else:
        device_info = detect_cycles_compute_device(bpy_mod=bpy_mod, activate=True)

    if not deferred_jobs:
        return {
            "ok": True,
            "executed_count": 0,
            "device_info": device_info,
            "output_blend": manifest.get("output_blend"),
            "results": [],
            "message": "No deferred GPU jobs pending.",
        }

    exec_runner = ForgeRunner(
        forge_dir=forge_dir,
        python_executable=python_executable,
        vm_strict_mode=False,
    )

    results: list[dict[str, Any]] = []
    completed_step_ids: list[str] = []
    all_ok = True
    opened_blend: str | None = None

    for job in deferred_jobs:
        step_id = str(job["step_id"])
        cpath_str = str(job.get("cartridge_path", "")).strip()
        if not cpath_str:
            err = f"Deferred job {step_id!r} has no cartridge_path in job_manifest.json"
            update_job_manifest_entry(
                forge_dir,
                step_id,
                {
                    "status": "failed",
                    "executed_device": device_info["device"],
                    "compute_device_type": device_info["compute_device_type"],
                    "error": err,
                },
            )
            results.append({"step_id": step_id, "ok": False, "error": err})
            all_ok = False
            continue

        in_blend = job.get("input_blend")
        if in_blend and Path(in_blend).is_file() and opened_blend != str(in_blend):
            disable_auto_run_scripts(bpy_mod)
            bpy_mod.ops.wm.open_mainfile(
                filepath=str(in_blend),
                load_ui=False,
                use_scripts=False,
            )
            disable_auto_run_scripts(bpy_mod)
            opened_blend = str(in_blend)

        contract = load_cartridge_contract(cpath_str)
        step = StepSpec(
            step_id=step_id,
            cartridge_dir=Path(cpath_str),
            params=dict(job.get("params", {})),
            seed=int(job.get("seed", 0)),
            estimated_scene_mib=float(job.get("estimated_scene_mib", 0.0)),
        )
        rep = exec_runner._run_single_step(
            step,
            contract,
            scene_metadata={"completed_steps": [], "executed_on": device_info["device"]},
            bpy_mod=bpy_mod,
        )
        update_job_manifest_entry(
            forge_dir,
            step_id,
            {
                "status": "completed" if rep.ok else "failed",
                "executed_device": device_info["device"],
                "compute_device_type": device_info["compute_device_type"],
                "error": rep.error or None,
            },
        )
        results.append(
            {
                "step_id": step_id,
                "ok": rep.ok,
                "attempts": rep.attempts,
                "collection": rep.merge_result.collection_name if rep.merge_result else None,
                "error": rep.error or None,
            }
        )
        if rep.ok:
            completed_step_ids.append(step_id)
        else:
            all_ok = False

    saved_blend: Path | None = None
    if completed_step_ids:
        target_blend = (
            Path(out_blend_path).resolve()
            if out_blend_path is not None
            else (forge_dir / "deferred_gpu_output.blend").resolve()
        )
        saved_blend = save_atomic_compressed_blend(target_blend, bpy_mod=bpy_mod)
        _update_session_active_blend(forge_dir, saved_blend)
        for sid in completed_step_ids:
            update_job_manifest_entry(
                forge_dir,
                sid,
                {"output_blend": str(saved_blend)},
                output_blend=str(saved_blend),
            )
        set_job_manifest_output_blend(forge_dir, saved_blend)

    return {
        "ok": all_ok,
        "executed_count": len(results),
        "device_info": device_info,
        "output_blend": str(saved_blend) if saved_blend is not None else None,
        "results": results,
    }


def _coerce_csv_value(raw_val: str, spec_type: str) -> Any:
    text = raw_val.strip()
    if spec_type == "int":
        return int(text)
    if spec_type == "float":
        return float(text)
    if spec_type == "bool":
        low = text.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"Cannot coerce {raw_val!r} to bool")
    if spec_type in ("list", "dict"):
        return json.loads(text)
    return raw_val


def _load_variants_table(
    variants_table_path: str | Path,
    contract: CartridgeContract,
) -> list[dict[str, Any]]:
    p = Path(variants_table_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Variants table not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
            raise ValueError("JSON variants table must be a list of parameter dicts")
        return [dict(r) for r in raw]

    if suffix == ".csv":
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                coerced: dict[str, Any] = {}
                for k, v in row.items():
                    if k is None or v is None:
                        continue
                    key = k.strip()
                    if not key or v.strip() == "":
                        continue
                    if key in contract.inputs:
                        coerced[key] = _coerce_csv_value(v, contract.inputs[key].type)
                    else:
                        coerced[key] = v
                rows.append(coerced)
        return rows

    raise ValueError(f"Unsupported variants table format {suffix!r}; expected .csv or .json")


def run_batch_map(
    cartridge_path: str | Path,
    variants_table_path: str | Path,
    *,
    base_params: dict[str, Any] | None = None,
    output_dir: str | Path,
    sample_preview_count: int = 3,
    export_glb: bool = True,
    step_prefix: str = "batch",
    forge_dir: str | Path | None = None,
    python_executable: str | None = None,
    render_engine: str = "BLENDER_WORKBENCH",
    render_resolution: tuple[int, int] = (256, 256),
    bpy_mod=None,
) -> dict[str, Any]:
    """Expand a CSV/JSON variants table into N isolated parallel_dag runs with QA, GLB/blend export, and contact sheet."""
    cdir = Path(cartridge_path).resolve()
    contract = load_cartridge_contract(cdir)
    variant_rows = _load_variants_table(variants_table_path, contract)
    if not variant_rows:
        raise ValueError(f"Variants table {variants_table_path} contains 0 rows")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir = Path(forge_dir).resolve() if forge_dir is not None else (out_dir / ".forge")
    fdir.mkdir(parents=True, exist_ok=True)

    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    base = dict(base_params or {})
    steps: list[StepSpec] = []
    job_entries: list[JobEntry] = []
    for idx, row in enumerate(variant_rows):
        sid = f"{step_prefix}_{idx:03d}"
        merged_params = {**base, **row}
        steps.append(
            StepSpec(
                step_id=sid,
                cartridge_dir=cdir,
                params=merged_params,
                seed=idx,
                render_engine=render_engine,
                render_resolution=render_resolution,
            )
        )
        je = classify_job(
            sid,
            contract,
            cartridge_path=cdir,
            params=merged_params,
            seed=idx,
            status="planned",
        )
        # Batch variants are independent parallel_dag jobs in job_manifest.json
        job_entries.append(
            JobEntry(
                step_id=je.step_id,
                cartridge_id=je.cartridge_id,
                execution_mode="parallel_dag",
                compute_class=je.compute_class,
                estimated_scene_mib=je.estimated_scene_mib,
                target_host=je.target_host,
                reason=je.reason,
                cartridge_path=je.cartridge_path,
                params=je.params,
                output_socket=je.output_socket,
                seed=je.seed,
                status="planned",
            )
        )

    write_job_manifest(fdir, job_entries, max_concurrent_heavy_workers=1)

    runner = ForgeRunner(
        forge_dir=fdir,
        python_executable=python_executable,
        vm_strict_mode=False,
    )

    variants_report: list[dict[str, Any]] = []
    preview_images: list[Path] = []
    succeeded = 0
    failed = 0

    for step in steps:
        bpy_mod.ops.wm.read_factory_settings(use_empty=True)
        rep = runner._run_single_step(
            step,
            contract,
            scene_metadata={"batch_mode": True, "completed_steps": []},
            bpy_mod=bpy_mod,
        )

        blend_out: Path | None = None
        blend_sha: str | None = None
        glb_out: Path | None = None
        glb_sha: str | None = None

        if rep.ok:
            succeeded += 1
            blend_out = save_atomic_compressed_blend(out_dir / f"{step.step_id}.blend", bpy_mod=bpy_mod)
            blend_sha = compute_sha256(blend_out)

            if export_glb:
                glb_target = out_dir / f"{step.step_id}.glb"
                bpy_mod.ops.export_scene.gltf(
                    filepath=str(glb_target),
                    export_format="GLB",
                )
                if glb_target.is_file():
                    glb_out = glb_target
                    glb_sha = compute_sha256(glb_out)

            if len(preview_images) < max(0, int(sample_preview_count)):
                col = (
                    bpy_mod.data.collections.get(rep.merge_result.collection_name)
                    if rep.merge_result
                    else None
                )
                ins = render_inspect(
                    out_dir / "previews" / step.step_id,
                    mode="hero_shot",
                    engine=render_engine,
                    resolution=render_resolution,
                    target_collection=col,
                    bpy_mod=bpy_mod,
                )
                if ins.image_paths:
                    preview_images.append(ins.image_paths[0])

            update_job_manifest_entry(
                fdir,
                step.step_id,
                {"status": "completed", "output_blend": str(blend_out), "error": None},
            )
        else:
            failed += 1
            update_job_manifest_entry(
                fdir,
                step.step_id,
                {"status": "failed", "error": rep.error or "Batch variant failed"},
            )

        variants_report.append(
            {
                "step_id": step.step_id,
                "ok": rep.ok,
                "attempts": rep.attempts,
                "params": step.params,
                "qa_passed": bool(rep.qa_result.passed) if rep.qa_result else False,
                "blend_path": str(blend_out) if blend_out else None,
                "blend_sha256": blend_sha,
                "glb_path": str(glb_out) if glb_out else None,
                "glb_sha256": glb_sha,
                "error": rep.error or None,
            }
        )

    contact_sheet_path: Path | None = None
    if preview_images:
        cols = min(3, max(1, len(preview_images)))
        contact_sheet_path = build_contact_sheet(
            preview_images,
            out_dir / "batch_preview_contact_sheet.png",
            cols=cols,
            bpy_mod=bpy_mod,
        )

    all_ok = failed == 0 and succeeded == len(steps)
    manifest_payload = {
        "schema_version": "1.0",
        "generated_at": time.time(),
        "cartridge_id": contract.id,
        "cartridge_path": str(cdir),
        "variants_table_path": str(Path(variants_table_path).resolve()),
        "total_variants": len(steps),
        "succeeded_count": succeeded,
        "failed_count": failed,
        "all_ok": all_ok,
        "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path else None,
        "job_manifest_path": str(fdir / "job_manifest.json"),
        "variants": variants_report,
    }
    manifest_path = out_dir / "batch_manifest.json"
    tmp_manifest = out_dir / ".batch_manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    return {
        "ok": all_ok,
        "cartridge_id": contract.id,
        "total_variants": len(steps),
        "succeeded_count": succeeded,
        "failed_count": failed,
        "batch_manifest_path": str(manifest_path),
        "job_manifest_path": str(fdir / "job_manifest.json"),
        "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path else None,
        "variants": variants_report,
    }
