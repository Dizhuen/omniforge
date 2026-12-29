"""DAG step runner with VM concurrency discipline (max_concurrent_heavy_workers=1),
VLM visual critique loop (Circuit Breaker up to 3 attempts), and Approval Gate emission.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..qa.checks import (
    QAResult,
    check_data_table,
    check_export_bundle,
    check_mesh_or_collection,
)
from ..qa.contact_sheet import build_contact_sheet
from ..qa.render_inspect import RenderInspectResult, render_inspect
from ..qa.vlm_critic import (
    VLMCriticFn,
    VLMCritiqueVerdict,
    write_approval_gate,
)
from ..sandbox.job_manifest import JobEntry, classify_job, write_job_manifest
from ..sandbox.worker import (
    DEFAULT_MAX_RSS_MIB,
    DEFAULT_TIMEOUT_SEC,
    WorkerResult,
    run_cartridge_in_subprocess,
)
from .contracts import CartridgeContract, load_cartridge_contract
from .merge import MergeResult, merge_step_output
from .snapshot import SnapshotManager

MAX_CIRCUIT_BREAKER_ATTEMPTS = 3
_HEAVY_WORKER_LOCK = threading.Semaphore(1)


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    cartridge_dir: Path
    params: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    seed: int = 0
    render_inspect_mode: str | None = None
    render_engine: str = "BLENDER_WORKBENCH"
    render_resolution: tuple[int, int] = (384, 384)
    estimated_scene_mib: float = 0.0
    required_table_keys: tuple[str, ...] = ()
    task_goal: str = ""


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
    """Executes a DAG of OmniForge cartridges with isolation, QA, VLM loop, and append-only merge."""

    def __init__(
        self,
        forge_dir: str | Path,
        *,
        python_executable: str | None = None,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_rss_mib: float = DEFAULT_MAX_RSS_MIB,
        max_attempts: int = MAX_CIRCUIT_BREAKER_ATTEMPTS,
    ):
        self.forge_dir = Path(forge_dir).resolve()
        self.forge_dir.mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable
        self.timeout_sec = timeout_sec
        self.max_rss_mib = max_rss_mib
        self.max_attempts = max(1, min(int(max_attempts), MAX_CIRCUIT_BREAKER_ATTEMPTS))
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
    ) -> list[StepExecutionReport]:
        """Execute steps in topological order, strictly 1 heavy worker at a time."""
        ordered = _topological_sort(steps)
        contracts: dict[str, CartridgeContract] = {
            s.step_id: load_cartridge_contract(s.cartridge_dir) for s in ordered
        }

        # Write .forge/job_manifest.json up front
        job_entries: list[JobEntry] = [
            classify_job(
                s.step_id,
                contracts[s.step_id],
                estimated_scene_mib=s.estimated_scene_mib,
            )
            for s in ordered
        ]
        write_job_manifest(self.forge_dir, job_entries, max_concurrent_heavy_workers=1)

        if create_pre_snapshot and bpy_mod is not None:
            self.snapshots.create_snapshot(label="pre_dag", bpy_mod=bpy_mod)

        reports: list[StepExecutionReport] = []
        scene_metadata: dict[str, Any] = {"completed_steps": []}
        all_inspect_images: list[Path] = []

        for step in ordered:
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
                break
            scene_metadata["completed_steps"].append(step.step_id)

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

        for attempt in range(1, self.max_attempts + 1):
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
                )
            last_worker = wres

            if not wres.ok:
                last_error = wres.error or "Worker execution failed"
                if attempt < self.max_attempts and on_repair is not None:
                    updated = on_repair(step, attempt, wres.traceback_text or last_error)
                    if updated is not None:
                        params = updated
                        continue
                if attempt == self.max_attempts:
                    break
                continue

            # Run socket-specific QA + append-only merge
            merge_res: MergeResult | None = None
            inspect_res: RenderInspectResult | None = None
            vlm_verdict: VLMCritiqueVerdict | None = None

            if contract.output_socket in ("mesh", "collection"):
                if bpy_mod is None:
                    import bpy as bpy_mod  # type: ignore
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
                    printable_cad=contract.printable_cad,
                )
                last_qa = qa_res
                if not qa_res.passed:
                    last_error = "; ".join(qa_res.errors)
                    if attempt < self.max_attempts and on_repair is not None:
                        updated = on_repair(step, attempt, last_error)
                        if updated is not None:
                            params = updated
                            continue
                    if attempt == self.max_attempts:
                        break
                    continue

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
                            if attempt < self.max_attempts and on_repair is not None:
                                updated = on_repair(step, attempt, last_error)
                                if updated is not None:
                                    params = updated
                                    continue
                            if attempt == self.max_attempts:
                                break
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
                                if attempt < self.max_attempts and on_repair is not None:
                                    updated = on_repair(step, attempt, last_error)
                                    if updated is not None:
                                        params = updated
                                        continue
                                if attempt == self.max_attempts:
                                    break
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

        return StepExecutionReport(
            step_id=step.step_id,
            ok=False,
            attempts=self.max_attempts,
            worker_result=last_worker,
            qa_result=last_qa,
            inspect_result=last_inspect,
            vlm_verdict=last_vlm,
            needs_user_intervention=True,
            error=last_error,
        )
